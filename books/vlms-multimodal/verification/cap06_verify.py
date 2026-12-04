"""Script de verificacao computacional do Capitulo 06 (CLIP e transferencia zero-shot).

Valida 100% da Proposicao 6.1 (reducao de variancia 1/K, cota de Jensen e contraexemplo de
inversao de argmax), exemplos trabalhados, checkpoint de inferencia, solucoes dos 5 exercicios
e o bloco codewalk executavel MicroCLIP em cap06.yaml.
"""

from pathlib import Path
import math
import subprocess
import sys
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


CHAPTER_PATH = Path(__file__).resolve().parent.parent / "chapters" / "cap06.yaml"


def _extract_executable_codewalks(yaml_path: Path) -> List[str]:
    """Extrai blocos codewalk com executable: true diretamente do YAML."""
    lines = yaml_path.read_text(encoding="utf-8").splitlines()
    codes: List[str] = []
    i = 0
    while i < len(lines):
        if lines[i].strip() in ("- type: codewalk", "type: codewalk"):
            is_exec = False
            j = i + 1
            while j < len(lines) and not lines[j].lstrip().startswith("- type:"):
                stripped = lines[j].strip()
                if stripped == "executable: true":
                    is_exec = True
                elif stripped == "code: |" and is_exec:
                    j += 1
                    code_lines: List[str] = []
                    base_indent = None
                    while j < len(lines):
                        raw = lines[j]
                        if raw.strip() == "":
                            code_lines.append("")
                            j += 1
                            continue
                        indent = len(raw) - len(raw.lstrip(" "))
                        if base_indent is None:
                            base_indent = indent
                        if indent < base_indent:
                            break
                        code_lines.append(raw[base_indent:])
                        j += 1
                    codes.append("\n".join(code_lines).rstrip() + "\n")
                    continue
                j += 1
            i = j
        else:
            i += 1
    return codes


def verify_prop_6_1() -> None:
    """Valida Proposicao 6.1: reducao de variancia 1/K, cota de alinhamento e convexidade."""
    rng = np.random.default_rng(2026)
    d = 16
    alpha = 0.8
    sigma_e = 0.6
    mu = np.zeros(d)
    mu[0] = 1.0
    u = np.zeros(d)
    u[0] = 0.6
    u[1] = 0.8

    # Gerar ruido isotropico no subespaco ortogonal com E[||eps||^2] = sigma_e^2
    n_trials = 20000
    std_coord = sigma_e / math.sqrt(d - 1)
    for K in [1, 4, 16]:
        eps = rng.normal(0.0, std_coord, size=(n_trials, K, d))
        eps[..., 0] = 0.0  # ortogonal a mu
        w_k = alpha * mu + eps
        w_tilde = w_k.mean(axis=1)
        w_bar = w_tilde / np.linalg.norm(w_tilde, axis=-1, keepdims=True)

        proj = np.sum(w_tilde * u, axis=-1)
        expected_var = (u[1] ** 2) * (std_coord ** 2) / K
        assert math.isclose(float(proj.mean()), alpha * float(np.sum(u * mu)), abs_tol=0.01)
        assert math.isclose(float(proj.var()), expected_var, rel_tol=0.06)

        jensen_lb = alpha / math.sqrt(alpha ** 2 + (sigma_e ** 2) / K)
        mean_align = float(np.sum(w_bar * mu, axis=-1).mean())
        assert mean_align >= jensen_lb - 1e-3


def verify_ex_6_1() -> None:
    """Valida Exemplo 6.1 (dimensionamento distribuido B=32768 e recorte t <= 100)."""
    B, dc, Nd = 32768, 768, 256
    b = B // Nd
    assert b == 128
    assert B * (B - 1) == 1073709056

    m_global_bytes = B * B * 4
    m_local_bytes = b * B * 4
    m_gather_bytes = B * dc * 2
    assert m_global_bytes == 4294967296
    assert math.isclose(m_global_bytes / (1024 ** 3), 4.0, rel_tol=1e-12)
    assert math.isclose(m_global_bytes / 1e9, 4.294967, abs_tol=1e-5)
    assert math.isclose(m_local_bytes / (1024 ** 2), 16.0, rel_tol=1e-12)
    assert math.isclose(m_local_bytes / 1e6, 16.777216, abs_tol=1e-5)
    assert math.isclose(m_gather_bytes / (1024 ** 2), 48.0, rel_tol=1e-12)
    assert math.isclose(m_gather_bytes / 1e6, 50.331648, abs_tol=1e-5)

    # Recorte de temperatura s=5.0 vs t_max=100
    s0 = math.log(1.0 / 0.07)
    assert math.isclose(s0, 2.659260, abs_tol=1e-5)
    t_raw = math.exp(5.0)
    t_eff = min(t_raw, 100.0)
    assert math.isclose(t_raw, 148.413159, abs_tol=1e-4)
    assert t_eff == 100.0
    r_raw = math.exp(t_raw * 0.20)
    r_eff = math.exp(t_eff * 0.20)
    assert math.isclose(r_raw, 7.7804e12, rel_tol=1e-3)
    assert math.isclose(r_eff, 4.85165e8, rel_tol=1e-3)
    assert math.isclose(r_raw / r_eff, 1.60366e4, rel_tol=1e-3)


def verify_ex_6_2() -> None:
    """Valida Exemplo 6.2 (inversao do argmax entre P_prob e P_emb)."""
    u = np.array([1.0, 0.0])
    w11 = np.array([math.cos(math.radians(30.0)), math.sin(math.radians(30.0))])
    w12 = np.array([math.cos(math.radians(-30.0)), math.sin(math.radians(-30.0))])
    w21 = np.array([math.cos(math.radians(20.0)), math.sin(math.radians(20.0))])
    w22 = np.array([math.cos(math.radians(25.0)), math.sin(math.radians(25.0))])
    t = 10.0

    def sig(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    p1_c1 = sig(t * (float(u @ w11) - float(u @ w21)))
    p2_c1 = sig(t * (float(u @ w12) - float(u @ w22)))
    p_prob_c1 = 0.5 * (p1_c1 + p2_c1)
    assert math.isclose(p1_c1, 0.323732, abs_tol=1e-5)
    assert math.isclose(p2_c1, 0.400634, abs_tol=1e-5)
    assert math.isclose(p_prob_c1, 0.362183, abs_tol=1e-5)
    assert math.isclose(1.0 - p_prob_c1, 0.637817, abs_tol=1e-5)

    w1_bar = (w11 + w12) / np.linalg.norm(w11 + w12)
    w2_bar = (w21 + w22) / np.linalg.norm(w21 + w22)
    assert np.allclose(w1_bar, [1.0, 0.0], atol=1e-9)
    assert np.allclose(w2_bar, [0.923880, 0.382683], atol=1e-5)
    p_emb_c1 = sig(t * (float(u @ w1_bar) - float(u @ w2_bar)))
    assert math.isclose(p_emb_c1, 0.681615, abs_tol=1e-5)
    assert math.isclose(1.0 - p_emb_c1, 0.318385, abs_tol=1e-5)
    assert p_prob_c1 < 0.5 and p_emb_c1 > 0.5

    # Checkpoint 1: custo de inferencia (10_000 imagens, C=1_000, K=80)
    assert 1000 * 80 == 80000
    assert 10000 * 1000 == 10 ** 7
    assert 10000 * 80000 == 8 * (10 ** 8)


def verify_ex_cap06_01() -> None:
    """Valida Exercicio 6.1 (warmup: zero-shot C=3 e recorte em t=100)."""
    cos3 = np.array([0.32, 0.25, 0.18])
    for s, exp_t_raw, exp_t_eff, exp_p in [
        (math.log(1.0 / 0.07), 14.285714, 14.285714, [0.665241, 0.244728, 0.090031]),
        (4.80, 121.510418, 100.0, [0.999088, 0.000911, 0.000001]),
    ]:
        t_raw = math.exp(s)
        t_eff = min(t_raw, 100.0)
        z = t_eff * cos3
        e = np.exp(z - z.max())
        p = e / e.sum()
        assert math.isclose(t_raw, exp_t_raw, abs_tol=1e-4)
        assert math.isclose(t_eff, exp_t_eff, abs_tol=1e-4)
        assert np.allclose(p, exp_p, atol=1e-5)


def verify_ex_cap06_02() -> None:
    """Valida Exercicio 6.2 (fading: SNR e cota de alinhamento para K=1,4,16,80)."""
    alpha, sig = 0.8, 0.6
    expected = {
        1: (1.777778, 0.800000),
        4: (7.111111, 0.936329),
        16: (28.444444, 0.982872),
        80: (142.222222, 0.996503),
    }
    for K, (exp_snr, exp_lb) in expected.items():
        snr = K * (alpha ** 2) / (sig ** 2)
        lb = alpha / math.sqrt(alpha ** 2 + (sig ** 2) / K)
        assert math.isclose(snr, exp_snr, abs_tol=1e-5)
        assert math.isclose(lb, exp_lb, abs_tol=1e-5)


def verify_ex_cap06_03() -> None:
    """Valida Exercicio 6.3 (engineering: trafego AllGather e sharded_clip_loss)."""
    Nd, dc = 256, 768
    expected_mib = {
        4096: (5.9765625, 23.90625),
        32768: (47.8125, 191.25),
        131072: (191.25, 765.0),
    }
    for B_val, (exp_one, exp_tot) in expected_mib.items():
        one = ((Nd - 1) / Nd) * B_val * dc * 2 / (1024 ** 2)
        tot = 4.0 * one
        assert math.isclose(one, exp_one, abs_tol=1e-4)
        assert math.isclose(tot, exp_tot, abs_tol=1e-4)

    def sharded_clip_loss(
        u_chunks: List[torch.Tensor], v_chunks: List[torch.Tensor], scale: float
    ) -> torch.Tensor:
        u_all = torch.cat(u_chunks, dim=0)
        v_all = torch.cat(v_chunks, dim=0)
        n_shards = len(u_chunks)
        b_local = u_chunks[0].shape[0]
        total_loss = torch.tensor(0.0, device=u_all.device)
        for rank in range(n_shards):
            targets = torch.arange(
                rank * b_local, (rank + 1) * b_local, device=u_all.device
            )
            logits_i2t = scale * (u_chunks[rank] @ v_all.T)
            logits_t2i = scale * (v_chunks[rank] @ u_all.T)
            local = 0.5 * (
                F.cross_entropy(logits_i2t, targets)
                + F.cross_entropy(logits_t2i, targets)
            )
            total_loss = total_loss + local / n_shards
        return total_loss

    torch.manual_seed(17)
    B_sim, n_sh, d_sim = 32, 4, 12
    u = F.normalize(torch.randn(B_sim, d_sim), p=2, dim=-1)
    v = F.normalize(torch.randn(B_sim, d_sim), p=2, dim=-1)
    scale = 14.2857
    logits_full = scale * (u @ v.T)
    targets_full = torch.arange(B_sim)
    loss_full = 0.5 * (
        F.cross_entropy(logits_full, targets_full)
        + F.cross_entropy(logits_full.T, targets_full)
    )
    loss_sh = sharded_clip_loss(
        list(torch.chunk(u, n_sh, dim=0)), list(torch.chunk(v, n_sh, dim=0)), scale
    )
    assert math.isclose(loss_full.item(), loss_sh.item(), abs_tol=1e-6)


def verify_ex_cap06_04() -> None:
    """Valida Exercicio 6.4 (diagnosis: Text/Image/Group Score em matriz 2x2)."""
    def eval_group(S: np.ndarray) -> Tuple[float, int, int, int]:
        c_i1 = int(S[0, 0] > S[0, 1])
        c_i2 = int(S[1, 1] > S[1, 0])
        c_t1 = int(S[0, 0] > S[1, 0])
        c_t2 = int(S[1, 1] > S[0, 1])
        iso_acc = 0.25 * (c_i1 + c_i2 + c_t1 + c_t2)
        text_score = int(c_i1 and c_i2)
        image_score = int(c_t1 and c_t2)
        group_score = int(text_score and image_score)
        return iso_acc, text_score, image_score, group_score

    S_bow = np.array([[0.83, 0.81], [0.84, 0.82]])
    S_comp = np.array([[0.86, 0.64], [0.62, 0.85]])
    assert eval_group(S_bow) == (0.5, 0, 0, 0)
    assert eval_group(S_comp) == (1.0, 1, 1, 1)
    # Checar interacao composicional
    assert math.isclose((S_bow[0, 0] + S_bow[1, 1]) - (S_bow[0, 1] + S_bow[1, 0]), 0.0, abs_tol=1e-12)
    assert math.isclose((S_comp[0, 0] + S_comp[1, 1]) - (S_comp[0, 1] + S_comp[1, 0]), 0.45, abs_tol=1e-12)


def verify_ex_cap06_05() -> None:
    """Valida Exercicio 6.5 (interleaved: FLOPs perfil-vlm-7b para codificador hibrido)."""
    Nv, dv, Lv = 729, 1152, 27
    f_lin = 24 * Nv * (dv ** 2)
    f_att = 4 * (Nv ** 2) * dv
    f_one = Lv * (f_lin + f_att)
    f_two = 2 * f_one
    assert math.isclose(f_lin / 1e9, 23.219036, abs_tol=1e-4)
    assert math.isclose(f_att / 1e9, 2.448881, abs_tol=1e-4)
    assert math.isclose(f_one / 1e9, 693.033768, abs_tol=1e-2)
    assert math.isclose(f_two / 1e9, 1386.067536, abs_tol=1e-2)
    assert math.isclose((f_lin / f_att), (6.0 * dv / Nv), rel_tol=1e-12)


def verify_codewalks() -> None:
    """Extrai e executa standalone todos os blocos codewalk executable: true de cap06.yaml."""
    codes = _extract_executable_codewalks(CHAPTER_PATH)
    assert len(codes) == 1, f"Esperado 1 codewalk executavel, encontrado {len(codes)}"
    for idx, code in enumerate(codes, 1):
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Codewalk {idx} falhou:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def main() -> None:
    verify_prop_6_1()
    verify_ex_6_1()
    verify_ex_6_2()
    verify_ex_cap06_01()
    verify_ex_cap06_02()
    verify_ex_cap06_03()
    verify_ex_cap06_04()
    verify_ex_cap06_05()
    verify_codewalks()
    print("cap06_verify.py: TODAS AS 9 VERIFICACOES PASSARAM COM SUCESSO!")


if __name__ == "__main__":
    main()
