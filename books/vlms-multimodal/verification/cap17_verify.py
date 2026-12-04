"""Script de verificacao computacional do Capitulo 17 (vlms-multimodal).

Valida 100% dos numeros, tabelas, Proposicao 17.1 (gradiente exato do CoOp via
autograd vs formula analitica), exemplos trabalhados (17.1 e 17.2), solucoes
dos 5 exercicios e o bloco codewalk executavel em cap17.yaml.
"""

import math
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

GIB = float(1024 ** 3)
MIB = float(1024 ** 2)


def perfil_vlm_7b_lora_rates() -> Dict[str, int]:
    """Contagem exata de parametros base e taxas por unidade de posto r no perfil-vlm-7b."""
    # ViT SigLIP-SO400M: L_v=27, d_v=1152, H_v=16, d_ff_v=4304, P=14, N_v=729
    l_v, d_v, d_ff_v, p, n_v = 27, 1152, 4304, 14, 729
    vit_total = (
        (3 * p * p * d_v + d_v)
        + n_v * d_v
        + l_v * ((4 * d_v * d_v + 4 * d_v) + (2 * d_v * d_ff_v + d_ff_v + d_v) + 4 * d_v)
        + 2 * d_v
    )
    # Projetor MLP-2 bruto
    d = 4096
    proj_raw = (d_v * d + d) + (d * d + d)
    # LLM 7B (Vol. 03): L=32, d=4096, H=32, H_kv=8 (d_kv=1024), d_ff=14336, V=128256
    l_llm, d_kv, d_ff, vocab = 32, 1024, 14336, 128256
    llm_total = (
        2 * vocab * d
        + l_llm * ((2 * d * d + 2 * d * d_kv) + (3 * d * d_ff) + 2 * d)
        + d
    )
    vlm_total = vit_total + proj_raw + llm_total

    lora_llm_attn_per_r = l_llm * (4 * d + 2 * (d + d_kv))
    lora_llm_ffn_per_r = l_llm * (3 * (d + d_ff))
    lora_llm_per_r = lora_llm_attn_per_r + lora_llm_ffn_per_r

    lora_vit_attn_per_r = l_v * (8 * d_v)
    lora_vit_ffn_per_r = l_v * (2 * (d_v + d_ff_v))
    lora_vit_per_r = lora_vit_attn_per_r + lora_vit_ffn_per_r

    return {
        "vit": vit_total,
        "proj": proj_raw,
        "llm": llm_total,
        "vlm": vlm_total,
        "lora_llm_attn_per_r": lora_llm_attn_per_r,
        "lora_llm_ffn_per_r": lora_llm_ffn_per_r,
        "lora_llm_per_r": lora_llm_per_r,
        "lora_vit_attn_per_r": lora_vit_attn_per_r,
        "lora_vit_ffn_per_r": lora_vit_ffn_per_r,
        "lora_vit_per_r": lora_vit_per_r,
    }


def verify_proposition_17_1_coop_gradient() -> None:
    """Confirma que a formula analitica da Proposicao 17.1 bate com torch.autograd."""
    torch.manual_seed(171)
    num_classes, n_ctx, l_c, d_t, d_c = 4, 3, 2, 12, 10
    logit_scale = 8.0
    target = 2

    # Codificador de texto nao linear congelado
    enc = nn.Sequential(nn.Linear(d_t, d_t), nn.GELU(), nn.Linear(d_t, d_c))
    for param in enc.parameters():
        param.requires_grad = False

    def encode_prompt(seq: torch.Tensor) -> torch.Tensor:
        # seq: (M + L_c, d_t) -> (d_c,)
        return enc(seq).mean(dim=0)

    v_ctx = nn.Parameter(torch.randn(n_ctx, d_t))
    class_embeds = torch.randn(num_classes, l_c, d_t)
    x_img = F.normalize(torch.randn(d_c), dim=0)

    # Gradiente via autograd
    zs = []
    ws = []
    for k in range(num_classes):
        seq_k = torch.cat([v_ctx, class_embeds[k]], dim=0)
        z_k = encode_prompt(seq_k)
        zs.append(z_k)
        ws.append(z_k / z_k.norm(p=2))
    w_mat = torch.stack(ws, dim=0)
    logits = logit_scale * (w_mat @ x_img)
    loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([target]))
    loss.backward()
    grad_auto = v_ctx.grad.detach().clone()

    # Formula fechada da Proposicao 17.1 (soma sobre k de J_{k,m}^T dL/dz_k)
    probs = F.softmax(logits.detach(), dim=0)
    grad_analytic = torch.zeros_like(v_ctx)
    for k in range(num_classes):
        z_k_det = zs[k].detach()
        w_k_det = ws[k].detach()
        z_norm = z_k_det.norm(p=2)
        coeff = logit_scale * (probs[k] - (1.0 if k == target else 0.0)) / z_norm
        dl_dz_k = coeff * (x_img - torch.dot(w_k_det, x_img) * w_k_det)

        # Calcula Jacobiana d(z_k)/d(v_ctx) via autograd.functional.jacobian
        def f_k(v_in: torch.Tensor, ck: torch.Tensor = class_embeds[k]) -> torch.Tensor:
            return encode_prompt(torch.cat([v_in, ck], dim=0))

        jac_k = torch.autograd.functional.jacobian(f_k, v_ctx.detach())  # (d_c, M, d_t)
        grad_analytic += torch.einsum("cmd,c->md", jac_k, dl_dz_k)

    assert torch.allclose(grad_auto, grad_analytic, atol=1e-5), (
        f"Max diff: {(grad_auto - grad_analytic).abs().max().item()}"
    )


def verify_worked_example_17_1() -> None:
    """Valida Exemplo 17.1: parametros e custo O(B*C) vs O(C) no CLIP ViT-B/16."""
    d_c, d_t, m_ctx, d_b = 512, 512, 16, 32
    p_coop = m_ctx * d_t
    p_metanet = (d_c * d_b + d_b) + (d_b * d_t + d_t)
    p_cocoop = p_coop + p_metanet
    assert p_coop == 8_192
    assert p_metanet == 33_312
    assert p_cocoop == 41_504

    batch_size, num_classes, n_test = 32, 1000, 50_000
    assert batch_size * num_classes == 32_000
    assert n_test * num_classes == 50_000_000

    e_i, e_t = 17.6, 2.89
    f_coop_img = e_i + (num_classes * e_t) / n_test
    f_cocoop_img = e_i + num_classes * e_t
    assert math.isclose(f_coop_img, 17.6578, abs_tol=1e-4)
    assert math.isclose(f_cocoop_img, 2907.60, abs_tol=1e-4)
    assert math.isclose(f_cocoop_img / f_coop_img, 164.66, abs_tol=0.01)
    assert math.isclose((num_classes * e_t) / f_cocoop_img * 100.0, 99.39, abs_tol=0.01)


def verify_worked_example_17_2() -> None:
    """Valida Tabela 17.2 (regimes LoRA) e Exemplo 17.2 (sensibilidade a r e r*)."""
    s = perfil_vlm_7b_lora_rates()
    assert s["lora_llm_attn_per_r"] == 851_968
    assert s["lora_llm_ffn_per_r"] == 1_769_472
    assert s["lora_llm_per_r"] == 2_621_440
    assert s["lora_vit_attn_per_r"] == 248_832
    assert s["lora_vit_ffn_per_r"] == 294_624
    assert s["lora_vit_per_r"] == 543_456

    per_r_r3 = s["lora_llm_per_r"] + s["lora_vit_per_r"]
    assert per_r_r3 == 3_164_896
    mib_per_r = 16.0 * per_r_r3 / MIB
    assert math.isclose(mib_per_r, 48.2925, abs_tol=0.01), f"mib_per_r={mib_per_r}"

    # Full FT
    mem_full = (16 * s["vlm"]) / GIB
    assert math.isclose(mem_full, 126.13, abs_tol=0.01)

    # Regime I (r=16)
    p_r1_16 = 16 * s["lora_llm_per_r"]
    mem_r1_16 = (2 * s["vlm"] + 16 * p_r1_16) / GIB
    assert p_r1_16 == 41_943_040
    assert math.isclose(p_r1_16 / s["vlm"] * 100.0, 0.496, abs_tol=0.001)
    assert math.isclose(mem_r1_16, 16.39, abs_tol=0.01)
    assert math.isclose(mem_full / mem_r1_16, 7.70, abs_tol=0.01)

    # Regime II (r=16 + full proj)
    p_r2_16 = p_r1_16 + s["proj"]
    mem_r2_16 = (2 * (s["vit"] + s["llm"]) + 16 * p_r2_16) / GIB
    assert p_r2_16 == 63_447_040
    assert math.isclose(p_r2_16 / s["vlm"] * 100.0, 0.750, abs_tol=0.001)
    assert math.isclose(mem_r2_16, 16.67, abs_tol=0.01)
    assert math.isclose(mem_full / mem_r2_16, 7.57, abs_tol=0.01)

    # Regime III (r=4, 16, 64)
    expected_r3 = {
        4: (34.16e6, 0.404, 16.24),
        16: (72.14e6, 0.852, 16.80),
        64: (224.06e6, 2.647, 19.07),
    }
    for r, (exp_p, exp_pct, exp_mem) in expected_r3.items():
        p_r3 = s["proj"] + r * per_r_r3
        mem_r3 = (2 * (s["vit"] + s["llm"]) + 16 * p_r3) / GIB
        assert abs(p_r3 - exp_p) < 1e4
        assert math.isclose(p_r3 / s["vlm"] * 100.0, exp_pct, abs_tol=0.002)
        assert math.isclose(mem_r3, exp_mem, abs_tol=0.01)

    assert math.isclose(mem_full / 16.80, 7.51, abs_tol=0.02)
    assert math.isclose(mem_full / 19.07, 6.61, abs_tol=0.02)

    # Posto critico r*
    r_star_7b = (1152 * 4096) / (1152 + 4096)
    r_star_micro = (16 * 32) / (16 + 32)
    assert math.isclose(r_star_7b, 899.12, abs_tol=0.01)
    assert math.isclose(r_star_micro, 10.67, abs_tol=0.01)
    assert 12 * (16 + 32) == 576 > 16 * 32
    assert 4 * (16 + 32) == 192 and math.isclose(192 / 512, 0.375, rel_tol=1e-12)


def verify_ex_cap17_01() -> None:
    """Valida Exercicio 1: CLIP ViT-L/14 (d=768, M=16, C=100, d_b=48)."""
    p_u = 16 * 768
    p_cs = 100 * 16 * 768
    p_meta = (768 * 48 + 48) + (48 * 768 + 768)
    p_cocoop = p_u + p_meta
    assert p_u == 12_288
    assert p_cs == 1_228_800
    assert p_meta == 74_544
    assert p_cocoop == 86_832
    assert math.isclose(p_cocoop / p_cs * 100.0, 7.07, abs_tol=0.01)


def verify_ex_cap17_02() -> None:
    """Valida Exercicio 2 (fading): catalogo C=500, N_test=10000, B=32."""
    c, n_test, b = 500, 10_000, 32
    e_i, e_t = 17.6, 2.89
    f_coop = e_i + (c * e_t) / n_test
    f_cocoop = e_i + c * e_t
    assert b * c == 16_000
    assert n_test * c == 5_000_000
    assert math.isclose(f_coop, 17.7445, abs_tol=1e-6)
    assert math.isclose(f_cocoop, 1462.60, abs_tol=1e-6)
    assert math.isclose(f_cocoop / f_coop, 82.43, abs_tol=0.01)
    assert math.isclose((c * e_t) / f_cocoop * 100.0, 98.80, abs_tol=0.01)


def verify_ex_cap17_03() -> None:
    """Valida Exercicio 3: orcamento VRAM 24 GiB e r_max sob teto de 2 GiB."""
    s = perfil_vlm_7b_lora_rates()
    per_r_r3 = s["lora_llm_per_r"] + s["lora_vit_per_r"]
    p_frozen = s["vit"] + s["llm"]
    m_base = 2 * p_frozen / GIB
    p_train_16 = s["proj"] + 16 * per_r_r3
    m_train_16 = 16 * p_train_16 / GIB
    m_tot_16 = m_base + m_train_16
    assert math.isclose(m_base, 15.7268, abs_tol=1e-4)
    assert p_train_16 == 72_142_336
    assert math.isclose(m_train_16, 1.0750, abs_tol=1e-4)
    assert math.isclose(m_tot_16, 16.80, abs_tol=0.01)
    assert math.isclose(24.0 - m_tot_16, 7.20, abs_tol=0.01)

    budget_p = (2.0 * GIB) / 16.0
    assert budget_p == 134_217_728.0
    r_max_cont = (budget_p - s["proj"]) / per_r_r3
    assert math.isclose(r_max_cont, 35.6137, abs_tol=1e-4)
    assert math.floor(r_max_cont) == 35
    assert 16 * (s["proj"] + 35 * per_r_r3) / GIB <= 2.0
    assert 16 * (s["proj"] + 36 * per_r_r3) / GIB > 2.0


def verify_ex_cap17_04() -> None:
    """Valida Exercicio 4 (proof): (A=0, B=0) trava vs (A!=0, B=0) desperta + cota r*."""
    torch.manual_seed(174)
    d_in, d_out, r = 10, 14, 3
    s_scale = 2.0
    w0 = torch.randn(d_out, d_in)
    x = torch.randn(d_in)
    g_y = torch.randn(d_out)

    # Caso degenerado A=0, B=0
    a0 = torch.zeros(r, d_in, requires_grad=True)
    b0 = torch.zeros(d_out, r, requires_grad=True)
    y0 = w0 @ x + s_scale * (b0 @ (a0 @ x))
    (y0 @ g_y).backward()
    assert torch.allclose(a0.grad, torch.zeros_like(a0))
    assert torch.allclose(b0.grad, torch.zeros_like(b0))

    # Caso assimetrico A!=0, B=0
    a1 = torch.randn(r, d_in, requires_grad=True)
    b1 = torch.zeros(d_out, r, requires_grad=True)
    y1 = w0 @ x + s_scale * (b1 @ (a1 @ x))
    assert torch.allclose(y1, w0 @ x)
    (y1 @ g_y).backward()
    assert torch.allclose(b1.grad, s_scale * torch.outer(g_y, a1.detach() @ x), atol=1e-6)
    assert torch.allclose(a1.grad, torch.zeros_like(a1), atol=1e-7)
    assert b1.grad.abs().sum().item() > 0.0

    # Cota r*
    for di, do in [(16, 32), (1152, 4096), (4096, 4096), (128, 14336)]:
        r_star = (di * do) / float(di + do)
        m = min(di, do)
        assert 0.5 * m <= r_star < m


def verify_ex_cap17_05() -> None:
    """Valida Exercicio 5 (interleaved): reranking top-k e laudos radiologicos."""
    e_i, e_t = 17.6, 2.89
    full_cocoop_400 = e_i + 400 * e_t
    assert math.isclose(full_cocoop_400, 1173.6, abs_tol=1e-6)
    assert math.isclose(full_cocoop_400 / 40.0, 29.34, abs_tol=0.01)

    k_cont = (40.0 - e_i) / e_t
    assert math.isclose(k_cont, 7.75, abs_tol=0.01)
    assert math.floor(k_cont) == 7
    assert math.isclose(e_i + 7 * e_t, 37.83, abs_tol=1e-6)
    assert e_i + 7 * e_t <= 40.0 < e_i + 8 * e_t

    rho_b = 100.0 / (729.0 + 71.0 + 100.0)
    assert math.isclose(rho_b, 1.0 / 9.0, rel_tol=1e-12)
    assert math.isclose(rho_b * 100.0, 11.11, abs_tol=0.01)


def verify_codewalk_executable() -> None:
    """Extrai e executa todos os blocos codewalk com executable=true em cap17.yaml."""
    cap_path = Path(__file__).resolve().parent.parent / "chapters" / "cap17.yaml"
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
    verify_proposition_17_1_coop_gradient()
    verify_worked_example_17_1()
    verify_worked_example_17_2()
    verify_ex_cap17_01()
    verify_ex_cap17_02()
    verify_ex_cap17_03()
    verify_ex_cap17_04()
    verify_ex_cap17_05()
    verify_codewalk_executable()
    print("ALL CAP17 VERIFICATIONS PASSED!")


if __name__ == "__main__":
    main()
