"""Script de verificacao computacional do Capitulo 16 (vlms-multimodal).

Valida 100% dos numeros, tabelas, proposicoes (Proposicoes 16.1 e 16.2),
exemplos trabalhados (16.1 e 16.2), solucoes dos 5 exercicios e o bloco
codewalk executavel em cap16.yaml.
"""

import math
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
import yaml

GIB = float(1024 ** 3)


def perfil_vlm_7b_params() -> Dict[str, int]:
    """Contagem exata de parametros do perfil-vlm-7b."""
    # ViT SigLIP-SO400M: L_v=27, d_v=1152, H_v=16, d_ff_v=4304, P=14, N_v=729
    l_v, d_v, d_ff_v, p, n_v = 27, 1152, 4304, 14, 729
    vit_patch = 3 * p * p * d_v + d_v
    vit_pos = n_v * d_v
    vit_block = (4 * d_v * d_v + 4 * d_v) + (2 * d_v * d_ff_v + d_ff_v + d_v) + 4 * d_v
    vit_total = vit_patch + vit_pos + l_v * vit_block + 2 * d_v

    # Projetor MLP-2 (bruto e spatial merge 2x2)
    d = 4096
    proj_raw = (d_v * d + d) + (d * d + d)
    proj_merge = (4 * d_v * d + d) + (d * d + d)

    # LLM 7B (Vol. 03): L=32, d=4096, H=32, H_kv=8, d_k=128, d_ff=14336, V=128256
    l_llm, d_kv, d_ff, vocab = 32, 1024, 14336, 128256
    llm_block = (2 * d * d + 2 * d * d_kv) + (3 * d * d_ff) + 2 * d
    llm_total = 2 * vocab * d + l_llm * llm_block + d

    return {
        "vit": vit_total,
        "proj_raw": proj_raw,
        "proj_merge": proj_merge,
        "llm": llm_total,
        "vlm_raw": vit_total + proj_raw + llm_total,
        "vlm_merge": vit_total + proj_merge + llm_total,
    }


def verify_propositions() -> None:
    """Valida numericamente as Proposicoes 16.1 (mascaramento) e 16.2 (choque passo 0)."""
    # Proposicao 16.1: combinacao convexa, SNR e cos(theta)
    rng = np.random.default_rng(16)
    dim = 512
    g_resp = rng.standard_normal(dim)
    g_resp = g_resp / np.linalg.norm(g_resp)
    g_ctx = rng.standard_normal(dim)
    g_ctx = g_ctx - np.dot(g_ctx, g_resp) * g_resp
    g_ctx = g_ctx / np.linalg.norm(g_ctx)

    for n_ctx, n_resp in [(71, 20), (800, 20), (1020, 30)]:
        rho = n_resp / float(n_ctx + n_resp)
        g_full = rho * g_resp + (1.0 - rho) * g_ctx
        snr_num = (np.linalg.norm(rho * g_resp) ** 2) / (np.linalg.norm((1.0 - rho) * g_ctx) ** 2)
        snr_theo = (rho / (1.0 - rho)) ** 2
        cos_num = float(np.dot(g_full, g_resp) / (np.linalg.norm(g_full) * np.linalg.norm(g_resp)))
        cos_theo = 1.0 / math.sqrt(1.0 + ((1.0 - rho) / rho) ** 2)
        assert math.isclose(snr_num, snr_theo, rel_tol=1e-12)
        assert math.isclose(cos_num, cos_theo, rel_tol=1e-12)

    # Proposicao 16.2: E[||G_H W_p||_F^2] = d_v * sigma_p^2 * ||G_H||_F^2
    torch.manual_seed(162)
    n_v, d_v, d = 8, 32, 64
    sigma_p = math.sqrt(2.0 / (d_v + d))
    g_h = torch.randn(n_v, d)
    g_h_sq = float((g_h ** 2).sum().item())
    n_trials = 4000
    w_samples = sigma_p * torch.randn(n_trials, d, d_v)
    g_z = torch.einsum("nd,tdv->tnv", g_h, w_samples)
    mean_g_z = g_z.mean(dim=0)
    assert mean_g_z.abs().max().item() < 0.12
    emp_frob_sq = float((g_z ** 2).sum(dim=(1, 2)).mean().item())
    theo_frob_sq = d_v * (sigma_p ** 2) * g_h_sq
    assert abs(emp_frob_sq - theo_frob_sq) / theo_frob_sq < 0.02, (
        f"Empirico {emp_frob_sq} vs teorico {theo_frob_sq}"
    )


def verify_table_16_1() -> None:
    """Valida a Tabela 16.1 de parametros ativos por estagio no perfil-vlm-7b."""
    p = perfil_vlm_7b_params()
    assert p["vit"] == 412_987_248
    assert p["proj_raw"] == 21_504_000
    assert p["llm"] == 8_030_261_248
    assert p["vlm_raw"] == 8_464_752_496
    frac_s1 = p["proj_raw"] / p["vlm_raw"] * 100.0
    assert math.isclose(frac_s1, 0.2540417, rel_tol=1e-4)
    frac_proj_llm = (p["proj_raw"] + p["llm"]) / p["vlm_raw"] * 100.0
    assert math.isclose(frac_proj_llm, 95.12, abs_tol=0.05)


def verify_worked_example_16_1() -> None:
    """Valida Exemplo 16.1: SNR e desvio angular nos Erros A e B."""
    # Erro A: N_ctx = 71, N_resp = 20
    rho_a = 20.0 / 91.0
    snr_a = (20.0 / 71.0) ** 2
    cos_a = 20.0 / math.sqrt(5441.0)
    ang_a = math.degrees(math.acos(cos_a))
    assert math.isclose(rho_a, 0.2198, abs_tol=1e-4)
    assert math.isclose(snr_a, 0.0793, abs_tol=1e-4)
    assert math.isclose(cos_a, 0.2711, abs_tol=1e-4)
    assert math.isclose(ang_a, 74.27, abs_tol=0.01)

    # Erro B: N_ctx = 800, N_resp = 20
    rho_b = 20.0 / 820.0
    snr_b = (1.0 / 40.0) ** 2
    cos_b = 1.0 / math.sqrt(1601.0)
    ang_b = math.degrees(math.acos(cos_b))
    assert math.isclose(rho_b, 1.0 / 41.0, rel_tol=1e-12)
    assert math.isclose(snr_b, 0.000625, rel_tol=1e-12)
    assert math.isclose(cos_b, 0.0250, abs_tol=1e-4)
    assert math.isclose(ang_b, 88.57, abs_tol=0.01)
    assert snr_a / snr_b > 126.9


def verify_worked_example_16_2() -> None:
    """Valida Exemplo 16.2: amplitude do choque no passo 0 e memoria Estagio 1 vs 2."""
    p = perfil_vlm_7b_params()
    d_v, d = 1152.0, 4096.0
    kaiming_rms = math.sqrt(d_v * (1.0 / d_v))
    xavier_rms = math.sqrt(2.0 * d_v / (d_v + d))
    assert math.isclose(kaiming_rms, 1.0, rel_tol=1e-12)
    assert math.isclose(xavier_rms, 0.6626, abs_tol=1e-4)

    frozen_s1 = p["vit"] + p["llm"]
    assert frozen_s1 == 8_443_248_496
    m_s1 = (2 * frozen_s1 + 16 * p["proj_raw"]) / GIB
    m_s2 = (16 * p["vlm_raw"]) / GIB
    assert math.isclose(m_s1, 16.05, abs_tol=0.01)
    assert math.isclose(m_s2, 126.13, abs_tol=0.01)
    assert math.isclose(m_s2 / m_s1, 7.86, abs_tol=0.01)


def verify_ex_cap16_01() -> None:
    """Valida Exercicio 1: contagem de tokens mascarados e fracao de resposta."""
    n_v, u1, a1, u2, a2 = 729, 35, 45, 26, 65
    n_inst = u1 + u2
    n_resp = a1 + a2
    total = n_v + n_inst + n_resp
    assert n_inst == 61
    assert n_resp == 110
    assert total == 900
    assert total - 1 == 899
    assert (total - 1) - n_resp == 789
    assert math.isclose(n_resp / total, 0.1222, abs_tol=1e-4)
    assert math.isclose(n_resp / (total - 1), 0.1224, abs_tol=1e-4)
    assert math.isclose(n_resp / (n_inst + n_resp), 0.6433, abs_tol=1e-4)


def verify_ex_cap16_02() -> None:
    """Valida Exercicio 2 (fading): SNR e angulo em OCR com AnyRes (N_v=980)."""
    # Passo 1: N_ctx=40, N_resp=30
    rho_1 = 30.0 / 70.0
    snr_1 = (3.0 / 4.0) ** 2
    cos_1 = 3.0 / 5.0
    ang_1 = math.degrees(math.acos(cos_1))
    assert math.isclose(rho_1, 0.4286, abs_tol=1e-4)
    assert math.isclose(snr_1, 0.5625, rel_tol=1e-12)
    assert math.isclose(cos_1, 0.6000, rel_tol=1e-12)
    assert math.isclose(ang_1, 53.13, abs_tol=0.01)

    # Passo 2: N_ctx=1020, N_resp=30
    rho_2 = 30.0 / 1050.0
    snr_2 = (1.0 / 34.0) ** 2
    cos_2 = 1.0 / math.sqrt(1.0 + 34.0 ** 2)
    ang_2 = math.degrees(math.acos(cos_2))
    assert math.isclose(rho_2, 1.0 / 35.0, rel_tol=1e-12)
    assert math.isclose(snr_2, 1.0 / 1156.0, rel_tol=1e-12)
    assert math.isclose(cos_2, 0.0294, abs_tol=1e-4)
    assert math.isclose(ang_2, 88.32, abs_tol=0.01)
    assert math.isclose(snr_1 / snr_2, 650.25, rel_tol=1e-12)


def verify_ex_cap16_03() -> None:
    """Valida Exercicio 3 (diagnosis): alinhamento de fatias no deslocamento causal."""
    seq_len, vocab = 16, 32
    s_ini, s_fim = 10, 12
    labels = torch.full((1, seq_len), -100, dtype=torch.long)
    labels[0, s_ini : s_fim + 1] = torch.tensor([5, 8, 2])
    logits = torch.randn(1, seq_len, vocab)

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    loss_shifted = F.cross_entropy(
        shift_logits.reshape(-1, vocab), shift_labels.reshape(-1), ignore_index=-100
    )
    direct_loss = F.cross_entropy(
        logits[0, s_ini - 1 : s_fim, :], labels[0, s_ini : s_fim + 1]
    )
    assert torch.allclose(loss_shifted, direct_loss, atol=1e-6)


def verify_ex_cap16_04() -> None:
    """Valida Exercicio 4 (proof): limiar lambda_min de nao regressao linguistica."""
    def lambda_min(r_g: float, cos_phi: float) -> float:
        return (-r_g * cos_phi) / (1.0 - r_g * cos_phi)

    assert math.isclose(lambda_min(1.0, -0.25), 0.20, rel_tol=1e-12)
    assert math.isclose(lambda_min(1.0, -1.0), 0.50, rel_tol=1e-12)
    assert math.isclose(lambda_min(1.0, -1e-9), 1e-9, rel_tol=1e-6)

    # Teste vetorial explicito
    g_txt = np.array([1.0, 0.0])
    cos_phi = -0.25
    g_mm = np.array([cos_phi, math.sqrt(1.0 - cos_phi ** 2)])
    lam = 0.20
    g_mix = (1.0 - lam) * g_mm + lam * g_txt
    assert abs(float(np.dot(g_mix, g_txt))) < 1e-12
    assert float(np.dot((1.0 - 0.21) * g_mm + 0.21 * g_txt, g_txt)) > 0.0


def verify_ex_cap16_05() -> None:
    """Valida Exercicio 5 (interleaved): memoria Estagio 1 vs 2/3 com spatial merge 2x2."""
    p = perfil_vlm_7b_params()
    assert p["proj_merge"] == 35_659_776
    assert p["vlm_merge"] == 8_478_908_272
    frozen = p["vit"] + p["llm"]
    m_s1 = (2 * frozen + 16 * p["proj_merge"]) / GIB
    m_s2 = (16 * p["vlm_merge"]) / GIB
    assert math.isclose(m_s1, 16.26, abs_tol=0.01)
    assert math.isclose(m_s2, 126.35, abs_tol=0.01)
    assert math.isclose(m_s2 / m_s1, 7.77, abs_tol=0.01)

    rho_raw = 50.0 / (3645.0 + 50.0 + 50.0)
    rho_merge = 50.0 / (980.0 + 50.0 + 50.0)
    assert math.isclose(rho_raw, 0.01335, abs_tol=1e-5)
    assert math.isclose(rho_merge, 0.04630, abs_tol=1e-5)
    assert math.isclose(rho_merge / rho_raw, 3745.0 / 1080.0, rel_tol=1e-12)
    assert math.isclose(3745.0 / 1080.0, 3.47, abs_tol=0.01)


def verify_codewalk_executable() -> None:
    """Extrai e executa todos os blocos codewalk com executable=true em cap16.yaml."""
    cap_path = Path(__file__).resolve().parent.parent / "chapters" / "cap16.yaml"
    with cap_path.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    executed = 0
    for block in doc["blocks"]:
        if block.get("type") == "codewalk" and block.get("executable") is True:
            ns: Dict[str, object] = {"__name__": "__main__"}
            exec(compile(block["code"], f"<{block.get('id', 'codewalk')}>", "exec"), ns)
            executed += 1
    assert executed == 1, f"Esperado 1 codewalk executavel, encontrados {executed}"


def main() -> None:
    verify_propositions()
    verify_table_16_1()
    verify_worked_example_16_1()
    verify_worked_example_16_2()
    verify_ex_cap16_01()
    verify_ex_cap16_02()
    verify_ex_cap16_03()
    verify_ex_cap16_04()
    verify_ex_cap16_05()
    verify_codewalk_executable()
    print("ALL CAP16 VERIFICATIONS PASSED!")


if __name__ == "__main__":
    main()
