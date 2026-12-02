"""Verificação computacional do Capítulo 14: Leis de escala neurais e alocação ótima.

Valida 100% dos teoremas, proposições, séries do gráfico IsoFLOP, exemplos trabalhados,
soluções dos 5 exercícios e integridade YAML/bibliográfica de chapters/cap14.yaml.
"""

import math
from pathlib import Path
import re
from typing import Tuple
import numpy as np
import yaml

# Parâmetros publicados por Hoffmann et al. (2022, Abordagem 3)
E_CH = 1.69
A_CH = 406.4
B_CH = 410.7
ALPHA_CH = 0.34
BETA_CH = 0.28


def loss_chinchilla(n_params: float, d_tokens: float) -> float:
    """Avalia L(N, D) = E + A/N^alpha + B/D^beta."""
    return E_CH + A_CH / (n_params ** ALPHA_CH) + B_CH / (d_tokens ** BETA_CH)


def optimal_chinchilla(compute_c: float) -> Tuple[float, float, float]:
    """Retorna (N_opt, D_opt, L_opt) pelo Teorema 14.1 sob C = 6 N D."""
    a_exp = BETA_CH / (ALPHA_CH + BETA_CH)
    b_exp = ALPHA_CH / (ALPHA_CH + BETA_CH)
    g_const = (ALPHA_CH * A_CH / (BETA_CH * B_CH)) ** (1.0 / (ALPHA_CH + BETA_CH))
    n_opt = g_const * ((compute_c / 6.0) ** a_exp)
    d_opt = (1.0 / g_const) * ((compute_c / 6.0) ** b_exp)
    return n_opt, d_opt, loss_chinchilla(n_opt, d_opt)


def test_theorem_chinchilla_lagrange() -> None:
    """Valida Teorema 14.1: constantes (a, b, G), equilíbrio marginal e unicidade convexa."""
    a_exp = BETA_CH / (ALPHA_CH + BETA_CH)
    b_exp = ALPHA_CH / (ALPHA_CH + BETA_CH)
    g_const = (ALPHA_CH * A_CH / (BETA_CH * B_CH)) ** (1.0 / (ALPHA_CH + BETA_CH))

    assert math.isclose(a_exp, 0.451613, rel_tol=1e-5)
    assert math.isclose(b_exp, 0.548387, rel_tol=1e-5)
    assert math.isclose(a_exp + b_exp, 1.0, abs_tol=1e-15)
    assert math.isclose(g_const, 1.344711, rel_tol=1e-5)

    for exp in [20, 22, 23, 24]:
        c_val = 10.0 ** exp
        n_opt, d_opt, l_opt = optimal_chinchilla(c_val)
        assert math.isclose(6.0 * n_opt * d_opt, c_val, rel_tol=1e-12)
        # Equilíbrio marginal: alpha * A * N^-alpha == beta * B * D^-beta
        lhs = ALPHA_CH * A_CH * (n_opt ** (-ALPHA_CH))
        rhs = BETA_CH * B_CH * (d_opt ** (-BETA_CH))
        assert math.isclose(lhs, rhs, rel_tol=1e-12)
        # Verifica numericamente que u = ln(N_opt) minimiza phi(u) e phi''(u) > 0
        u_opt = math.log(n_opt)
        phi_pp = (
            (ALPHA_CH ** 2) * A_CH * math.exp(-ALPHA_CH * u_opt)
            + (BETA_CH ** 2) * B_CH * ((c_val / 6.0) ** (-BETA_CH)) * math.exp(BETA_CH * u_opt)
        )
        assert phi_pp > 0.0
        for delta_u in [-0.2, 0.2]:
            n_pert = math.exp(u_opt + delta_u)
            d_pert = c_val / (6.0 * n_pert)
            assert loss_chinchilla(n_pert, d_pert) > l_opt

    print("[Teorema 14.1] Constantes Chinchilla, Lagrange e convexidade estrita OK.")


def test_chart_isocompute_curves() -> None:
    """Valida todas as séries numéricas do gráfico cap14-chart-chinchilla-pareto."""
    book_root = Path(__file__).resolve().parent.parent
    data = yaml.safe_load((book_root / "chapters" / "cap14.yaml").read_text(encoding="utf-8"))
    chart = next(b for b in data["blocks"] if b.get("id") == "cap14-chart-chinchilla-pareto")

    ratios = [float(lbl) for lbl in chart["labels"]]
    assert ratios == [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]

    expected_exps = [20, 22, 24]
    assert len(chart["series"]) == 3
    for serie, exp in zip(chart["series"], expected_exps):
        c_val = 10.0 ** exp
        for r, plotted in zip(ratios, serie["values"]):
            n_val = math.sqrt(c_val / (6.0 * r))
            d_val = r * n_val
            l_exact = round(loss_chinchilla(n_val, d_val), 3)
            assert math.isclose(plotted, l_exact, abs_tol=1e-9), (
                f"Divergência no chart C=1e{exp}, r={r}: YAML={plotted}, calc={l_exact}"
            )
    print("[Chart cap14-chart-chinchilla-pareto] Todas as 27 coordenadas conferem exatamente.")


def test_worked_example_chinchilla() -> None:
    """Valida Exemplo 14.1: alocação de C = 10^23 FLOPs (ótimo vs. r=20 vs. r=2)."""
    c_val = 1e23
    n_opt, d_opt, l_opt = optimal_chinchilla(c_val)
    assert math.isclose(n_opt / 1e9, 14.5983, rel_tol=1e-4)
    assert math.isclose(d_opt / 1e12, 1.1417, rel_tol=1e-4)
    assert math.isclose(l_opt, 2.0050, abs_tol=1e-4)

    n_20 = math.sqrt(c_val / (6.0 * 20.0))
    d_20 = 20.0 * n_20
    l_20 = loss_chinchilla(n_20, d_20)
    assert math.isclose(n_20 / 1e9, 28.8675, rel_tol=1e-4)
    assert math.isclose(d_20 / 1e9, 577.350, rel_tol=1e-4)
    assert math.isclose(l_20, 2.0119, abs_tol=1e-4)
    assert math.isclose(l_20 - l_opt, 0.0069, abs_tol=1e-4)

    n_2 = math.sqrt(c_val / (6.0 * 2.0))
    d_2 = 2.0 * n_2
    l_2 = loss_chinchilla(n_2, d_2)
    assert math.isclose(n_2 / 1e9, 91.2871, rel_tol=1e-4)
    assert math.isclose(d_2 / 1e9, 182.574, rel_tol=1e-4)
    assert math.isclose(l_2, 2.0549, abs_tol=1e-4)
    assert math.isclose(l_2 - l_opt, 0.0499, abs_tol=1e-4)
    print(f"[Exemplo 14.1] L_opt={l_opt:.4f}, L_20={l_20:.4f}, L_2={l_2:.4f} OK.")


def _solve_inference_optimal(l_target: float, d_inf: float) -> Tuple[float, float, float]:
    """Resolve a condição implícita da Proposição 14.1 por bisseção exata."""
    delta = l_target - E_CH
    n_min = (A_CH / delta) ** (1.0 / ALPHA_CH)

    def h_func(n_val: float) -> float:
        rem = delta - A_CH * (n_val ** (-ALPHA_CH))
        d_tr = (B_CH / rem) ** (1.0 / BETA_CH)
        return d_tr * ((ALPHA_CH / BETA_CH) * (A_CH * (n_val ** (-ALPHA_CH)) / rem) - 1.0)

    # Ponto N*(0) onde h(N) = 0
    n_zero = (A_CH * (ALPHA_CH + BETA_CH) / (BETA_CH * delta)) ** (1.0 / ALPHA_CH)
    if d_inf == 0.0:
        n_star = n_zero
    else:
        lo = n_min * (1.0 + 1e-12)
        hi = n_zero
        target = d_inf / 3.0
        for _ in range(120):
            mid = 0.5 * (lo + hi)
            if h_func(mid) > target:
                lo = mid
            else:
                hi = mid
        n_star = 0.5 * (lo + hi)

    d_star = (B_CH / (delta - A_CH * (n_star ** (-ALPHA_CH)))) ** (1.0 / BETA_CH)
    c_tot = 6.0 * n_star * d_star + 2.0 * n_star * d_inf
    return n_star, d_star, c_tot


def test_worked_example_inference() -> None:
    """Valida Proposição 14.1 e Exemplo 14.2: Inference-Optimal Scaling para L* = 1.95."""
    l_target = 1.95
    delta = l_target - E_CH
    n_min = (A_CH / delta) ** (1.0 / ALPHA_CH)
    assert math.isclose(n_min / 1e9, 2.478, rel_tol=1e-3)

    n0, d0, c0 = _solve_inference_optimal(l_target, 0.0)
    n10, d10, c10 = _solve_inference_optimal(l_target, 10e12)
    n100, d100, c100 = _solve_inference_optimal(l_target, 100e12)

    assert n0 > n10 > n100 > n_min
    assert (d0 / n0) < (d10 / n10) < (d100 / n100)

    assert math.isclose(n0 / 1e9, 25.671, rel_tol=1e-3)
    assert math.isclose(d0 / 1e12, 2.266, rel_tol=1e-3)
    assert math.isclose(d0 / n0, 88.3, rel_tol=1e-2)
    assert math.isclose(c0, 3.490e23, rel_tol=1e-3)

    assert math.isclose(n10 / 1e9, 12.901, rel_tol=1e-3)
    assert math.isclose(d10 / 1e12, 5.430, rel_tol=1e-3)
    assert math.isclose(d10 / n10, 420.9, rel_tol=1e-2)
    assert math.isclose(c10, 6.783e23, rel_tol=1e-3)
    c_ch_at_10t = 6.0 * n0 * d0 + 2.0 * n0 * 10e12
    assert math.isclose(c_ch_at_10t, 8.624e23, rel_tol=1e-3)

    assert math.isclose(n100 / 1e9, 7.186, rel_tol=1e-3)
    assert math.isclose(d100 / 1e12, 18.690, rel_tol=1e-3)
    assert math.isclose(c100, 2.243e24, rel_tol=1e-3)
    c_ch_at_100t = 6.0 * n0 * d0 + 2.0 * n0 * 100e12
    assert math.isclose(c_ch_at_100t, 5.483e24, rel_tol=1e-3)
    saving = 1.0 - c100 / c_ch_at_100t
    assert math.isclose(saving, 0.591, abs_tol=2e-3)
    print(f"[Exemplo 14.2] N*(100T)={n100/1e9:.2f}B, economia={saving*100:.1f}% OK.")


def test_proposition_emergent_mirage() -> None:
    """Valida Proposição 14.2: Acc(L) = e^(-L*nll) e inflexão exata em nll = 1/L."""
    seq_len = 20
    assert math.isclose(math.exp(-seq_len * 0.50), 4.54e-5, rel_tol=1e-2)
    assert math.isclose(math.exp(-seq_len * 0.30), 0.002479, rel_tol=1e-3)
    assert math.isclose(math.exp(-seq_len * 0.15), 0.049787, rel_tol=1e-3)
    assert math.isclose(math.exp(-seq_len * 0.02), 0.670320, rel_tol=1e-3)

    # Ponto de inflexão: z = L * nll = 1 => Acc = 1/e
    gamma = 0.153548
    k0 = 100.0
    u_star = math.log(seq_len * k0) / gamma
    du = 1e-4

    def acc_u(u_val: float) -> float:
        return math.exp(-seq_len * k0 * math.exp(-gamma * u_val))

    d2_num = (acc_u(u_star + du) - 2.0 * acc_u(u_star) + acc_u(u_star - du)) / (du ** 2)
    assert abs(d2_num) < 1e-6
    assert math.isclose(acc_u(u_star), math.exp(-1.0), abs_tol=1e-12)
    print("[Proposição 14.2] Curva de Gumbel e inflexão exata em NLL=1/L (Acc=1/e) OK.")


def test_ex_14_1() -> None:
    """Valida Exercício 1 (warmup): C = 10^21 FLOPs."""
    n_opt, d_opt, l_opt = optimal_chinchilla(1e21)
    assert math.isclose(n_opt / 1e9, 1.8242, rel_tol=1e-4)
    assert math.isclose(d_opt / 1e9, 91.36, rel_tol=1e-3)
    assert math.isclose(d_opt / n_opt, 50.08, rel_tol=1e-3)
    assert math.isclose(l_opt, 2.3289, abs_tol=1e-4)
    print("[Exercício 14.1] C=1e21 OK.")


def test_ex_14_2() -> None:
    """Valida Exercício 2 (fading): penalidade de desbalanceamento multiplicativo k."""
    c_val = 1e22
    n_opt, d_opt, l_opt = optimal_chinchilla(c_val)
    eps_opt = l_opt - E_CH
    a_exp = BETA_CH / (ALPHA_CH + BETA_CH)
    b_exp = ALPHA_CH / (ALPHA_CH + BETA_CH)

    for k, expected_ratio, expected_dl in [(2.0, 1.02264, 0.01016), (5.0, 1.12188, 0.05468)]:
        ratio = a_exp * (k ** (-ALPHA_CH)) + b_exp * (k ** BETA_CH)
        l_k_direct = loss_chinchilla(k * n_opt, d_opt / k)
        assert math.isclose((l_k_direct - E_CH) / eps_opt, ratio, rel_tol=1e-12)
        assert math.isclose(ratio, expected_ratio, abs_tol=1e-4)
        assert math.isclose(l_k_direct - l_opt, expected_dl, abs_tol=1e-4)
    print("[Exercício 14.2] Desbalanceamento k=2 e k=5 OK.")


def test_ex_14_3() -> None:
    """Valida Exercício 3 (application): ponto de break-even D_inf."""
    n_a, d_a, _ = _solve_inference_optimal(1.95, 0.0)
    n_b, d_b, _ = _solve_inference_optimal(1.95, 10e12)
    c_tr_a = 6.0 * n_a * d_a
    c_tr_b = 6.0 * n_b * d_b
    d_inf_eq = 3.0 * (n_b * d_b - n_a * d_a) / (n_a - n_b)

    assert math.isclose(c_tr_a, 3.4901e23, rel_tol=1e-3)
    assert math.isclose(c_tr_b, 4.2029e23, rel_tol=1e-3)
    assert math.isclose(d_inf_eq / 1e12, 2.791, rel_tol=1e-3)
    # Confere igualdade no ponto de equilíbrio
    assert math.isclose(c_tr_a + 2.0 * n_a * d_inf_eq, c_tr_b + 2.0 * n_b * d_inf_eq, rel_tol=1e-12)
    print(f"[Exercício 14.3] Break-even D_inf = {d_inf_eq/1e12:.3f}T tokens OK.")


def test_ex_14_4() -> None:
    """Valida Exercício 4 (proof): forma fechada L_opt(C) = E + K * C^(-gamma)."""
    gamma = (ALPHA_CH * BETA_CH) / (ALPHA_CH + BETA_CH)
    k_const = (
        (6.0 ** gamma)
        * (ALPHA_CH + BETA_CH)
        * (((A_CH / BETA_CH) ** BETA_CH) * ((B_CH / ALPHA_CH) ** ALPHA_CH))
        ** (1.0 / (ALPHA_CH + BETA_CH))
    )
    assert math.isclose(gamma, 0.153548, rel_tol=1e-5)
    assert math.isclose(k_const, 1071.36, rel_tol=1e-4)

    for exp in [20, 22, 24]:
        c_val = 10.0 ** exp
        _, _, l_direct = optimal_chinchilla(c_val)
        l_closed = E_CH + k_const * (c_val ** (-gamma))
        assert math.isclose(l_direct, l_closed, abs_tol=1e-12)
    print(f"[Exercício 14.4] gamma={gamma:.6f}, K={k_const:.2f} OK.")


def test_ex_14_5() -> None:
    """Valida Exercício 5 (interleaved): dobrar C e desaceleração da perplexidade."""
    gamma = (ALPHA_CH * BETA_CH) / (ALPHA_CH + BETA_CH)
    drop_frac = 1.0 - 2.0 ** (-gamma)
    assert math.isclose(drop_frac, 0.100963, abs_tol=1e-5)

    _, _, l22 = optimal_chinchilla(1e22)
    _, _, l22_2 = optimal_chinchilla(2e22)
    assert math.isclose(l22 - l22_2, 0.0453, abs_tol=1e-4)
    assert math.isclose(math.exp(l22), 8.488, abs_tol=2e-3)
    assert math.isclose(math.exp(l22_2), 8.112, abs_tol=2e-3)
    assert math.isclose(math.exp(l22_2) / math.exp(l22), 0.9557, abs_tol=2e-4)

    _, _, l24 = optimal_chinchilla(1e24)
    _, _, l24_2 = optimal_chinchilla(2e24)
    assert math.isclose(l24 - l24_2, 0.0223, abs_tol=1e-4)
    assert math.isclose(math.exp(l24), 6.761, abs_tol=2e-3)
    assert math.isclose(math.exp(l24_2), 6.612, abs_tol=2e-3)
    assert math.isclose(math.exp(l24_2) / math.exp(l24), 0.9779, abs_tol=2e-4)
    print("[Exercício 14.5] Retornos decrescentes em PPL ao dobrar C OK.")


def test_yaml_integrity() -> None:
    """Valida integridade YAML, ausência de controles ASCII, IDs e referências."""
    book_root = Path(__file__).resolve().parent.parent
    cap_path = book_root / "chapters" / "cap14.yaml"
    refs_path = book_root / "references.yaml"

    data = yaml.safe_load(cap_path.read_text(encoding="utf-8"))
    refs_data = yaml.safe_load(refs_path.read_text(encoding="utf-8"))
    valid_refs = {r["id"] for r in refs_data["references"]}

    assert data["id"] == "cap14"
    assert data["status"] == "rascunho"
    assert data["reading_time_min"] == 14

    ctrl_re = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
    cite_re = re.compile(r"@([a-zA-Z0-9_-]+)")
    seen_ids = set()

    def walk(obj: object) -> None:
        if isinstance(obj, str):
            assert not ctrl_re.search(obj), f"Controle ASCII detectado: {obj!r}"
            for key in cite_re.findall(obj):
                assert key in valid_refs, f"Chave bibliográfica inexistente: {key}"
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
        elif isinstance(obj, dict):
            if "id" in obj and isinstance(obj["id"], str) and obj.get("type"):
                bid = obj["id"]
                assert bid.startswith("cap14-"), f"ID sem prefixo cap14-: {bid}"
                assert bid not in seen_ids, f"ID duplicado: {bid}"
                seen_ids.add(bid)
            if "cite" in obj and isinstance(obj["cite"], str):
                assert obj["cite"] in valid_refs, f"cite inexistente: {obj['cite']}"
            for val in obj.values():
                walk(val)

    walk(data)
    exercises = [b for b in data["blocks"] if b.get("type") == "exercise"]
    assert [e["level"] for e in exercises] == ["warmup", "fading", "application", "proof", "interleaved"]
    assert [e["number"] for e in exercises] == [1, 2, 3, 4, 5]
    lab = next(b for b in data["blocks"] if b.get("type") == "interactive_lab")
    assert lab["id"] == "cap14-lab-scaling-laws"
    assert lab["widget"] == "scaling-laws-lab"
    assert lab["props"] == {"computeExp": 23, "tokensPerParam": 20, "inferenceTokensB": 0}
    print(f"[YAML cap14] Íntegro: {len(seen_ids)} IDs únicos, 5 exercícios, lab e citações OK.")


if __name__ == "__main__":
    test_theorem_chinchilla_lagrange()
    test_chart_isocompute_curves()
    test_worked_example_chinchilla()
    test_worked_example_inference()
    test_proposition_emergent_mirage()
    test_ex_14_1()
    test_ex_14_2()
    test_ex_14_3()
    test_ex_14_4()
    test_ex_14_5()
    test_yaml_integrity()
    print("OK: todas as verificações do Capítulo 14 passaram.")
