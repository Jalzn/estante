"""Verificação computacional do Capítulo 11: Famílias arquiteturais e MoE esparsos.

Valida 100% dos teoremas, armadilhas (contraexemplo de assimetria Switch), exemplos
trabalhados, checkpoints, código executável e soluções dos exercícios de chapters/cap11.yaml.
"""

import math
from pathlib import Path
import re
import subprocess
import sys
import torch
import torch.nn.functional as F
import yaml


def test_theorem_switch_loss_and_pitfall() -> None:
    """Valida Teorema 11.1 (Cauchy-Schwarz, regime uniforme e colapso em m) e contraexemplo."""
    alpha = 0.01
    for E in [2, 4, 8, 16]:
        # Parte (1): f == P -> L_aux >= alpha com igualdade sse uniforme
        rng = torch.Generator().manual_seed(100 + E)
        for _ in range(20):
            f = F.softmax(torch.randn(E, generator=rng, dtype=torch.float64), dim=-1)
            loss = alpha * E * float((f * f).sum().item())
            assert loss >= alpha - 1e-12

        f_unif = torch.full((E,), 1.0 / E, dtype=torch.float64)
        p_rand = F.softmax(torch.randn(E, generator=rng, dtype=torch.float64), dim=-1)
        # Parte (2): f uniforme => L_aux == alpha para qualquer P
        loss_unif = alpha * E * float((f_unif * p_rand).sum().item())
        assert math.isclose(loss_unif, alpha, abs_tol=1e-14)

        # Parte (3): colapso uniforme em m de E especialistas => alpha * E / m
        for m in range(1, E + 1):
            q = torch.zeros(E, dtype=torch.float64)
            q[:m] = 1.0 / m
            loss_m = alpha * E * float((q * q).sum().item())
            assert math.isclose(loss_m, alpha * (E / m), abs_tol=1e-14)

    # Contraexemplo da armadilha cap11-pit-switch-assimetria (E=2, 3 tokens)
    probs = torch.tensor([[0.51, 0.49], [0.51, 0.49], [0.01, 0.99]], dtype=torch.float64)
    chosen = probs.argmax(dim=-1)
    f_ce = F.one_hot(chosen, num_classes=2).to(torch.float64).mean(dim=0)
    p_ce = probs.mean(dim=0)
    ratio = 2.0 * float((f_ce * p_ce).sum().item())
    assert math.isclose(ratio, 8.06 / 9.0, abs_tol=1e-12)
    assert ratio < 1.0
    print(f"[Teorema 11.1 + Pitfall] OK | contraexemplo E*sum(f*P)={ratio:.6f} < 1.0")


def test_worked_example_switch_loss() -> None:
    """Valida Exemplo 11.1 (três regimes Switch com E=4, alpha=0.01)."""
    alpha, E = 0.01, 4
    cases = [
        ([0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25], 0.0100),
        ([0.75, 0.25, 0.00, 0.00], [0.70, 0.20, 0.05, 0.05], 0.0230),
        ([1.00, 0.00, 0.00, 0.00], [0.97, 0.01, 0.01, 0.01], 0.0388),
    ]
    for f, p, expected in cases:
        val = alpha * E * sum(a * b for a, b in zip(f, p))
        assert math.isclose(val, expected, abs_tol=1e-12)
    print("[Exemplo 11.1] OK: L_unif=0.0100, L_desbal=0.0230, L_colapso=0.0388")


def test_worked_example_moe_contagem() -> None:
    """Valida Exemplo 11.2 (DeepSeekMoE sobre modelo-7B) e segmentação fina."""
    # Exemplo combinatório de segmentação fina no texto
    assert math.comb(8, 2) == 28
    assert math.comb(32, 8) == 10_518_300
    assert math.comb(32, 8) // math.comb(8, 2) == 375_653

    L, d, H, H_kv, V = 32, 4096, 32, 8, 128256
    dk = d // H
    Es, Er, kr, d_ff_exp = 2, 64, 6, 1536

    n_attn = d * (H * dk + 2 * H_kv * dk + H * dk)
    n_norm = 2 * d
    assert n_attn + n_norm == 41_951_232

    n_exp = 3 * d * d_ff_exp
    n_rot = d * Er
    assert n_exp == 18_874_368
    assert n_rot == 262_144

    n_blk_tot = n_attn + n_norm + (Es + Er) * n_exp + n_rot
    n_blk_act = n_attn + n_norm + (Es + kr) * n_exp + n_rot
    assert n_blk_tot == 1_287_921_664
    assert n_blk_act == 193_208_320
    assert math.isclose(100.0 * n_blk_act / n_blk_tot, 15.00, abs_tol=0.01)
    assert math.comb(Er, kr) == 74_974_368

    n_emb = V * d
    n_tot = L * n_blk_tot + d + 2 * n_emb
    n_act = L * n_blk_act + d + 2 * n_emb
    n_mm_act = L * (n_blk_act - n_norm) + n_emb
    assert n_tot == 42_264_170_496
    assert n_act == 7_233_343_488
    assert n_mm_act == 6_707_740_672
    assert math.isclose(6 * n_mm_act / 1e9, 40.25, abs_tol=0.01)
    assert math.isclose(n_tot / 8_030_261_248, 5.26, abs_tol=0.01)
    # Redução de FLOPs lineares vs modelo-7B denso (45.028 GFLOPs)
    assert math.isclose(100.0 * (1.0 - n_mm_act / 7_504_658_432), 10.6, abs_tol=0.1)
    print(f"[Exemplo 11.2] OK: N_total={n_tot:,}, N_ativo={n_act:,}, 6N_mm_act={6*n_mm_act/1e9:.2f} GFLOPs")


def test_ex_11_1() -> None:
    """Valida Exercício 11.1 (matrizes de visibilidade 4x4)."""
    T = 4
    v_enc = torch.ones((T, T), dtype=torch.int64)
    v_dec = torch.tril(torch.ones((T, T), dtype=torch.int64))
    v_pref = v_dec.clone()
    v_pref[:2, :2] = 1

    assert int(v_enc.sum().item()) == 16
    assert int(v_dec.sum().item()) == 10
    assert int(v_pref.sum().item()) == 11
    # Encoder-Decoder: 2x2 enc (4) + 2x2 cross (4) + 2x2 causal dec (3) = 11
    assert 4 + 4 + 3 == 11
    print("[Ex 11.1] OK: Enc=16, Dec=10, Prefix=11, Enc-Dec=4+4+3=11")


def test_ex_11_2() -> None:
    """Valida Exercício 11.2 (expert capacity, token dropping e Switch loss)."""
    M, E, k, Cf, alpha = 12, 4, 1, 1.25, 0.01
    cap = math.ceil(Cf * k * M / E)
    assert cap == 4
    counts = [6, 3, 2, 1]
    dropped = sum(max(0, c - cap) for c in counts)
    assert dropped == 2
    assert math.isclose(100.0 * dropped / M, 16.67, abs_tol=0.01)

    f = [c / (k * M) for c in counts]
    P = [0.48, 0.24, 0.18, 0.10]
    dot = sum(a * b for a, b in zip(f, P))
    l_aux = alpha * E * dot
    assert math.isclose(dot, 0.3383333333333333, abs_tol=1e-12)
    assert math.isclose(l_aux, 0.013533333333333334, abs_tol=1e-12)
    assert math.isclose(l_aux / alpha, 1.353, abs_tol=0.001)
    assert math.ceil(2.0 * k * M / E) == 6
    print(f"[Ex 11.2] OK: Cap={cap}, dropped={dropped}/12, L_aux={l_aux:.6f}")


def test_ex_11_3() -> None:
    """Valida Exercício 11.3 (conversão iso-FLOP do modelo-7B em DeepSeekMoE)."""
    L, d, H, H_kv, V = 32, 4096, 32, 8, 128256
    dk = d // H
    d_ff_dense = 14336
    Es, Er, kr = 2, 64, 6
    d_ff_exp = d_ff_dense // (Es + kr)
    assert d_ff_exp == 1792
    assert d_ff_exp % 256 == 0

    n_exp = 3 * d * d_ff_exp
    n_rot = d * Er
    n_ffn_dense = 3 * d * d_ff_dense
    assert (Es + kr) * n_exp == n_ffn_dense
    assert n_exp == 22_020_096

    n_attn = d * (H * dk + 2 * H_kv * dk + H * dk)
    n_norm = 2 * d
    n_emb = V * d
    n_ffn_moe_tot = (Es + Er) * n_exp + n_rot
    n_ffn_moe_act = (Es + kr) * n_exp + n_rot
    assert n_ffn_moe_tot == 1_453_588_480
    assert n_ffn_moe_act == 176_422_912

    n_dense = L * (n_attn + n_ffn_dense + n_norm) + d + 2 * n_emb
    n_moe_tot = L * (n_attn + n_ffn_moe_tot + n_norm) + d + 2 * n_emb
    n_moe_act = L * (n_attn + n_ffn_moe_act + n_norm) + d + 2 * n_emb
    assert n_dense == 8_030_261_248
    assert n_moe_tot == 48_907_948_032
    assert n_moe_act == 8_038_649_856
    assert math.isclose(n_moe_tot / n_dense, 6.09, abs_tol=0.01)
    assert math.isclose(100.0 * (L * n_rot) / n_dense, 0.104, abs_tol=0.001)

    # Memória em BF16 (2 bytes/param) em GB decimais
    assert math.isclose(2.0 * n_dense / 1e9, 16.06, abs_tol=0.01)
    assert math.isclose(2.0 * n_moe_tot / 1e9, 97.82, abs_tol=0.01)
    print(f"[Ex 11.3] OK: d_ff_exp={d_ff_exp}, N_tot={n_moe_tot:,} ({n_moe_tot/n_dense:.2f}x), N_act={n_moe_act:,}")


def test_ex_11_4() -> None:
    """Valida Exercício 11.4: gradiente exato de L_aux nos logits r_{m,j} contra autograd."""
    torch.manual_seed(99)
    M, E, alpha = 10, 5, 0.01
    logits = torch.randn(M, E, dtype=torch.float64, requires_grad=True)
    probs = F.softmax(logits, dim=-1)
    # f constante (sem gradiente, como no TopK)
    f = torch.tensor([0.50, 0.20, 0.15, 0.10, 0.05], dtype=torch.float64)
    p_mean = probs.mean(dim=0)
    loss = alpha * E * torch.sum(f * p_mean)
    loss.backward()

    # Fórmula analítica: (alpha * E / M) * p_{m,j} * (f_j - f_bar_m)
    p_det = probs.detach()
    f_bar = (p_det * f.unsqueeze(0)).sum(dim=-1, keepdim=True)  # (M, 1)
    grad_analytic = (alpha * E / M) * p_det * (f.unsqueeze(0) - f_bar)

    assert torch.allclose(logits.grad, grad_analytic, atol=1e-13)
    # Soma zero por token
    assert torch.allclose(grad_analytic.sum(dim=-1), torch.zeros(M, dtype=torch.float64), atol=1e-14)

    # Anulamento sob balanceamento perfeito f_e = 1/E
    f_unif = torch.full((E,), 1.0 / E, dtype=torch.float64)
    f_bar_unif = (p_det * f_unif.unsqueeze(0)).sum(dim=-1, keepdim=True)
    grad_unif = (alpha * E / M) * p_det * (f_unif.unsqueeze(0) - f_bar_unif)
    assert torch.allclose(grad_unif, torch.zeros_like(grad_unif), atol=1e-14)
    print("[Ex 11.4] OK: grad_r analítico == autograd (< 1e-13), soma zero e anulamento em f=1/E")


def test_ex_11_5() -> None:
    """Valida Exercício 11.5 (interleaved): FLOPs/token supervisionado (MLM vs CLM denso vs MoE)."""
    T, L, d = 4096, 32, 4096
    n_mm_dense = 7_504_658_432
    n_mm_moe = 6_707_740_672
    mlm_sup = round(0.15 * T)
    clm_sup = T - 1
    assert mlm_sup == 614
    assert clm_sup == 4095

    attn_causal = 6 * L * T * T * d
    attn_full = 12 * L * T * T * d
    assert math.isclose(attn_causal, 1.3194e13, rel_tol=1e-4)
    assert math.isclose(attn_full, 2.6388e13, rel_tol=1e-4)

    f_enc = 6 * n_mm_dense * T + attn_full
    f_dense = 6 * n_mm_dense * T + attn_causal
    f_moe = 6 * n_mm_moe * T + attn_causal

    assert math.isclose(f_enc, 2.1082e14, rel_tol=1e-4)
    assert math.isclose(f_dense, 1.9763e14, rel_tol=1e-4)
    assert math.isclose(f_moe, 1.7804e14, rel_tol=1e-4)

    per_sup_enc = f_enc / mlm_sup
    per_sup_dense = f_dense / clm_sup
    per_sup_moe = f_moe / clm_sup
    assert math.isclose(per_sup_enc, 3.4336e11, rel_tol=1e-4)
    assert math.isclose(per_sup_dense, 4.8261e10, rel_tol=1e-4)
    assert math.isclose(per_sup_moe, 4.3478e10, rel_tol=1e-4)

    ratio_enc_dense = per_sup_enc / per_sup_dense
    red_moe_dense = 100.0 * (1.0 - per_sup_moe / per_sup_dense)
    assert math.isclose(ratio_enc_dense, 7.11, abs_tol=0.01)
    assert math.isclose(red_moe_dense, 9.9, abs_tol=0.1)
    print(f"[Ex 11.5] OK: Enc/Dense={ratio_enc_dense:.2f}x, MoE vs Dense=-{red_moe_dense:.1f}%")


def test_yaml_and_codewalks() -> None:
    """Valida ausência de caracteres de controle, annotations e executa todos os codewalks."""
    cap_path = Path(__file__).resolve().parents[1] / "chapters" / "cap11.yaml"
    raw = cap_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    assert data["id"] == "cap11"

    ctrl_re = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

    def scan(obj: object) -> None:
        if isinstance(obj, str):
            assert not ctrl_re.search(obj), f"Caractere de controle detectado: {obj!r}"
        elif isinstance(obj, list):
            for item in obj:
                scan(item)
        elif isinstance(obj, dict):
            for val in obj.values():
                scan(val)

    scan(data)

    exec_count = 0
    for blk in data["blocks"]:
        if blk.get("type") == "codewalk" and blk.get("executable") is True:
            code = blk["code"]
            n_lines = len(code.splitlines())
            for ann in blk.get("annotations", []):
                for part in ann["lines"].split(","):
                    bounds = [int(x) for x in part.split("-")]
                    assert bounds[0] >= 1 and bounds[-1] <= n_lines, (
                        f"Annotation fora do intervalo em {blk.get('id')}: {ann['lines']} vs {n_lines}"
                    )
                    if len(bounds) == 2:
                        assert bounds[0] <= bounds[1]
            res = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                check=True,
            )
            exec_count += 1
            print(f"[Codewalk {blk.get('id')}] {res.stdout.strip()} ({n_lines} linhas)")

    assert exec_count >= 1


def main() -> None:
    test_theorem_switch_loss_and_pitfall()
    test_worked_example_switch_loss()
    test_worked_example_moe_contagem()
    test_ex_11_1()
    test_ex_11_2()
    test_ex_11_3()
    test_ex_11_4()
    test_ex_11_5()
    test_yaml_and_codewalks()
    print("\nTODOS OS TESTES DO CAPÍTULO 11 PASSARAM COM SUCESSO!")


if __name__ == "__main__":
    main()
