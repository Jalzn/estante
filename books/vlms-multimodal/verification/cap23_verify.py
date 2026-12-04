#!/usr/bin/env python3
"""Script de verificação computacional do Capítulo 23 (vlms-multimodal).

Valida 100% dos cálculos numéricos de:
- Decomposição condicional e ganho visual líquido (Exemplo 23.1);
- Teorema 23.1 (acurácia pareada para classificadores cegos determinísticos e aleatorizados);
- Gráfico cap23-chart-blind-baseline (modelo analítico sintético em 4 perfis);
- Intervalo de confiança de Wilson e teste de McNemar (Exemplo 23.2);
- Codewalk executável (cap23-code-eval);
- Todos os 5 exercícios graduados (cap23-ex-01 a cap23-ex-05).
"""

import math
from typing import Dict, List, Tuple
import numpy as np


def blind_baseline_report(
    y_true: np.ndarray,
    y_pred_vis: np.ndarray,
    y_pred_blind: np.ndarray,
) -> Dict[str, float]:
    """Calcula acurácia bruta, blind baseline, ganho visual líquido e decomposição 2x2."""
    c_vis = (y_pred_vis == y_true).astype(np.int64)
    c_blind = (y_pred_blind == y_true).astype(np.int64)
    n = len(y_true)
    p11 = float(np.sum((c_vis == 1) & (c_blind == 1))) / n
    p10 = float(np.sum((c_vis == 1) & (c_blind == 0))) / n
    p01 = float(np.sum((c_vis == 0) & (c_blind == 1))) / n
    p00 = float(np.sum((c_vis == 0) & (c_blind == 0))) / n
    acc_vis = p11 + p10
    acc_blind = p11 + p01
    delta_vis = acc_vis - acc_blind
    rho_vis = delta_vis / (1.0 - acc_blind) if acc_blind < 1.0 else 0.0
    return {
        "acc_vis": acc_vis,
        "acc_blind": acc_blind,
        "delta_vis": delta_vis,
        "rho_vis": rho_vis,
        "p11": p11,
        "p10": p10,
        "p01": p01,
        "p00": p00,
    }


def paired_contrastive_accuracy(
    y_pos: np.ndarray,
    y_neg: np.ndarray,
    pred_pos: np.ndarray,
    pred_neg: np.ndarray,
) -> Tuple[float, float]:
    """Retorna (acurácia marginal, acurácia pareada) sobre M pares contrastivos."""
    c_pos = (pred_pos == y_pos).astype(np.int64)
    c_neg = (pred_neg == y_neg).astype(np.int64)
    acc_marg = float(np.mean(c_pos) + np.mean(c_neg)) / 2.0
    acc_paired = float(np.mean((c_pos == 1) & (c_neg == 1)))
    return acc_marg, acc_paired


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Intervalo de confiança de Wilson para proporção k/n."""
    p_hat = k / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))
    return center - half, center + half


def mcnemar_exact_p(b: int, c: int) -> float:
    """P-valor bicaudal exato (teste binomial sob H0: p = 0.5) para McNemar."""
    n_disc = b + c
    if n_disc == 0:
        return 1.0
    k_min = min(b, c)
    tail = sum(math.comb(n_disc, k) for k in range(k_min + 1)) * (0.5 ** n_disc)
    return min(1.0, 2.0 * tail)


def mcnemar_chi2_cc(b: int, c: int) -> float:
    """Estatística qui-quadrado de McNemar com correção de continuidade de Edwards."""
    n_disc = b + c
    if n_disc == 0:
        return 0.0
    diff = max(0.0, abs(b - c) - 1.0)
    return (diff * diff) / float(n_disc)


def chi2_1df_pvalue(chi2_val: float) -> float:
    """P-valor assintótico para distribuição qui-quadrado com 1 grau de liberdade."""
    return math.erfc(math.sqrt(chi2_val / 2.0))


def verify_ex_23_1() -> None:
    """Exemplo 23.1: dois VLMs com mesma acurácia bruta (72%), mas perfis visuais opostos."""
    n = 1000
    # Modelo A: n11=500, n10=220, n01=60, n00=220
    p11_a, p10_a, p01_a, p00_a = 500 / n, 220 / n, 60 / n, 220 / n
    assert math.isclose(p11_a + p10_a + p01_a + p00_a, 1.0)
    acc_vis_a = p11_a + p10_a
    acc_blind_a = p11_a + p01_a
    delta_a = acc_vis_a - acc_blind_a
    rho_a = delta_a / (1.0 - acc_blind_a)
    assert math.isclose(acc_vis_a, 0.72)
    assert math.isclose(acc_blind_a, 0.56)
    assert math.isclose(delta_a, 0.16)
    assert math.isclose(delta_a, p10_a - p01_a)
    assert math.isclose(rho_a, 16.0 / 44.0)  # 0.363636...

    # Modelo B: n11=280, n10=440, n01=20, n00=260
    p11_b, p10_b, p01_b, p00_b = 280 / n, 440 / n, 20 / n, 260 / n
    assert math.isclose(p11_b + p10_b + p01_b + p00_b, 1.0)
    acc_vis_b = p11_b + p10_b
    acc_blind_b = p11_b + p01_b
    delta_b = acc_vis_b - acc_blind_b
    rho_b = delta_b / (1.0 - acc_blind_b)
    assert math.isclose(acc_vis_b, 0.72)
    assert math.isclose(acc_blind_b, 0.30)
    assert math.isclose(delta_b, 0.42)
    assert math.isclose(delta_b, p10_b - p01_b)
    assert math.isclose(rho_b, 0.42 / 0.70)  # 0.6000

    print(
        f"[OK] Ex 23.1: A(vis={acc_vis_a:.1%}, blind={acc_blind_a:.1%}, "
        f"delta={delta_a*100:.1f}pp, rho={rho_a:.2%}) | "
        f"B(vis={acc_vis_b:.1%}, blind={acc_blind_b:.1%}, "
        f"delta={delta_b*100:.1f}pp, rho={rho_b:.2%})"
    )


def verify_theorem_23_1_and_checkpoint_1() -> None:
    """Teorema 23.1 e Checkpoint 1: pares contrastivos binários."""
    rng = np.random.default_rng(2026)
    m = 20000
    y_pos = rng.integers(0, 2, size=m)
    y_neg = 1 - y_pos

    # 1. Qualquer classificador cego determinístico g(q)
    g_q = rng.integers(0, 2, size=m)
    acc_m, acc_p = paired_contrastive_accuracy(y_pos, y_neg, g_q, g_q)
    assert math.isclose(acc_m, 0.5), f"Esperado 0.5, obtido {acc_m}"
    assert math.isclose(acc_p, 0.0), f"Esperado 0.0, obtido {acc_p}"

    # 2. Classificador cego aleatorizado uniforme (pi = 0.5)
    pred_pos_u = rng.integers(0, 2, size=m)
    pred_neg_u = rng.integers(0, 2, size=m)
    acc_mu, acc_pu = paired_contrastive_accuracy(y_pos, y_neg, pred_pos_u, pred_neg_u)
    assert abs(acc_mu - 0.5) < 0.01
    assert abs(acc_pu - 0.25) < 0.01

    # 3. Checkpoint 1: viés pi = 0.8 -> marginal = 0.50, pareada = 0.8 * 0.2 = 0.16
    pi = 0.8
    assert math.isclose(pi * (1.0 - pi), 0.16)
    pred_pos_b = (rng.random(m) < pi).astype(np.int64)
    pred_neg_b = (rng.random(m) < pi).astype(np.int64)
    acc_mb, acc_pb = paired_contrastive_accuracy(y_pos, y_neg, pred_pos_b, pred_neg_b)
    assert abs(acc_mb - 0.50) < 0.01
    assert abs(acc_pb - 0.16) < 0.01

    print(
        f"[OK] Teorema 23.1 & Chk 1: det=({acc_m:.2%}, {acc_p:.2%}), "
        f"unif=({acc_mu:.2%}, {acc_pu:.2%}), pi=0.8->({acc_mb:.2%}, {acc_pb:.2%})"
    )


def verify_chart_blind_baseline() -> None:
    """Gráfico cap23-chart-blind-baseline: modelo analítico de mistura em 4 perfis."""
    # Modelo sintético: Acc_bruta = p_vis + (1 - p_vis) * p_blind; Acc_pareada = p_vis
    profiles = [
        ("Conhec. Geral", 0.54, 0.38),
        ("Racioc. Mat.", 0.34, 0.48),
        ("Pares Contr.", 0.50, 0.28),
        ("OCR Denso", 0.08, 0.82),
    ]
    bruta_list: List[float] = []
    blind_list: List[float] = []
    pareada_list: List[float] = []
    for name, p_blind, p_vis in profiles:
        acc_bruta = p_vis + (1.0 - p_vis) * p_blind
        delta_vis = acc_bruta - p_blind
        assert math.isclose(delta_vis, p_vis * (1.0 - p_blind))
        bruta_list.append(round(acc_bruta * 100.0, 1))
        blind_list.append(round(p_blind * 100.0, 1))
        pareada_list.append(round(p_vis * 100.0, 1))
        # No regime binário (p_blind = 0.50), checar limite de Fréchet 2*acc_bruta - 1 = p_vis
        if math.isclose(p_blind, 0.50):
            assert math.isclose(2.0 * acc_bruta - 1.0, p_vis)

    assert bruta_list == [71.5, 65.7, 64.0, 83.4]
    assert blind_list == [54.0, 34.0, 50.0, 8.0]
    assert pareada_list == [38.0, 48.0, 28.0, 82.0]
    print(
        f"[OK] Chart cap23: bruta={bruta_list}, blind={blind_list}, pareada={pareada_list}"
    )


def verify_ex_23_2() -> None:
    """Exemplo 23.2: Wilson (sobreposição) vs. McNemar (significativo) em M = 150 pares."""
    m = 150
    n11, b, c, n00 = 56, 16, 4, 74
    assert n11 + b + c + n00 == m
    k_a = n11 + b  # 72 -> 48.0%
    k_b = n11 + c  # 60 -> 40.0%
    assert k_a == 72 and k_b == 60
    lo_a, hi_a = wilson_interval(k_a, m)
    lo_b, hi_b = wilson_interval(k_b, m)
    # Os intervalos de Wilson marginais se sobrepõem (hi_b > lo_a)
    assert hi_b > lo_a
    chi2_cc = mcnemar_chi2_cc(b, c)
    chi2_no_cc = ((b - c) ** 2) / float(b + c)
    p_asymp = chi2_1df_pvalue(chi2_cc)
    p_exact = mcnemar_exact_p(b, c)

    assert math.isclose(chi2_cc, 121.0 / 20.0)  # 6.05
    assert math.isclose(chi2_no_cc, 144.0 / 20.0)  # 7.20
    assert abs(p_asymp - 0.013906) < 1e-4
    assert abs(p_exact - 0.011818) < 1e-4
    assert p_exact < 0.05

    print(
        f"[OK] Ex 23.2: Wilson A=[{lo_a*100:.2f}%, {hi_a*100:.2f}%], "
        f"B=[{lo_b*100:.2f}%, {hi_b*100:.2f}%] | "
        f"McNemar chi2_cc={chi2_cc:.2f} (p={p_asymp:.4f}), p_exact={p_exact:.4f}"
    )


def verify_exercises() -> None:
    """Valida todos os 5 exercícios do Capítulo 23."""
    # Ex 1 (warmup): N = 400, n11=148, n10=132, n01=24, n00=96
    n1 = 400
    n11, n10, n01, n00 = 148, 132, 24, 96
    assert n11 + n10 + n01 + n00 == n1
    p11, p10, p01, p00 = n11 / n1, n10 / n1, n01 / n1, n00 / n1
    acc_vis = p11 + p10  # 280/400 = 0.70
    acc_blind = p11 + p01  # 172/400 = 0.43
    delta_vis = acc_vis - acc_blind  # 0.27
    rho_vis = delta_vis / (1.0 - acc_blind)  # 0.27 / 0.57 = 9/19 = 0.473684...
    assert math.isclose(acc_vis, 0.70)
    assert math.isclose(acc_blind, 0.43)
    assert math.isclose(delta_vis, 0.27)
    assert math.isclose(rho_vis, 9.0 / 19.0)

    # Ex 2 (fading): M = 200 pares, n11=92, b=22, c=8, n00=78
    m2 = 200
    n11_2, b2, c2, n00_2 = 92, 22, 8, 78
    assert n11_2 + b2 + c2 + n00_2 == m2
    ka2, kb2 = n11_2 + b2, n11_2 + c2  # 114 (57.0%) vs 100 (50.0%)
    lo_a2, hi_a2 = wilson_interval(ka2, m2)
    lo_b2, hi_b2 = wilson_interval(kb2, m2)
    chi2_2 = mcnemar_chi2_cc(b2, c2)  # (14 - 1)^2 / 30 = 169 / 30 = 5.6333...
    p_asymp_2 = chi2_1df_pvalue(chi2_2)
    p_exact_2 = mcnemar_exact_p(b2, c2)
    assert math.isclose(chi2_2, 169.0 / 30.0)
    assert p_exact_2 < 0.02

    # Ex 3 (application): Interferência visual -> n=500, n11=210, n10=40, n01=65, n00=185
    n3 = 500
    acc_v3 = (210 + 40) / n3  # 0.50
    acc_b3 = (210 + 65) / n3  # 0.55
    delta_3 = acc_v3 - acc_b3  # -0.05 (interferência visual!)
    assert math.isclose(acc_v3, 0.50)
    assert math.isclose(acc_b3, 0.55)
    assert math.isclose(delta_3, -0.05)

    # Ex 4 (proof): Generalização K classes -> E[Acc_par] = (1 - ||p||_2^2) / (K*(K-1)) <= 1/K^2
    for K in [2, 3, 4, 5]:
        p_unif = np.full(K, 1.0 / K)
        val_unif = (1.0 - float(np.sum(p_unif ** 2))) / (K * (K - 1))
        assert math.isclose(val_unif, 1.0 / (K * K))
        # Distribuição enviesada deve ser estritamente menor que 1/K^2
        p_skew = np.zeros(K)
        p_skew[0] = 0.7
        p_skew[1:] = 0.3 / (K - 1)
        val_skew = (1.0 - float(np.sum(p_skew ** 2))) / (K * (K - 1))
        # Verificação direta pela soma dupla sum_{a != b} p_a p_b / (K*(K-1))
        direct = sum(
            p_skew[a] * p_skew[b] for a in range(K) for b in range(K) if a != b
        ) / (K * (K - 1))
        assert math.isclose(val_skew, direct)
        assert val_skew < 1.0 / (K * K)

    # Ex 5 (interleaved - Caps. 06, 21 e 23): POPE adversarial + MMVP com VCD
    # POPE adversarial (N=300: 150 pos, 150 neg):
    # Base: TP=138, FN=12, FP=63, TN=87 -> Prec=138/201=68.66%, Rec=138/150=92.00%, F1=78.63%, Yes-ratio=67.00%
    # VCD:  TP=135, FN=15, FP=30, TN=120 -> Prec=135/165=81.82%, Rec=135/150=90.00%, F1=85.71%, Yes-ratio=55.00%
    tp0, fn0, fp0, tn0 = 138, 12, 63, 87
    prec0 = tp0 / (tp0 + fp0)
    rec0 = tp0 / (tp0 + fn0)
    f1_0 = 2 * prec0 * rec0 / (prec0 + rec0)
    acc0 = (tp0 + tn0) / 300.0
    yes0 = (tp0 + fp0) / 300.0

    tp1, fn1, fp1, tn1 = 135, 15, 30, 120
    prec1 = tp1 / (tp1 + fp1)
    rec1 = tp1 / (tp1 + fn1)
    f1_1 = 2 * prec1 * rec1 / (prec1 + rec1)
    acc1 = (tp1 + tn1) / 300.0
    yes1 = (tp1 + fp1) / 300.0

    # Em MMVP (M=150 pares): Base acerta 48 (32.0%), VCD acerta 57 (38.0%), com b=15 (VCD acerta, Base erra) e c=6 (Base acerta, VCD erra)
    b5, c5 = 15, 6
    n11_5 = 48 - c5  # 42
    assert n11_5 + b5 == 57
    chi2_5 = mcnemar_chi2_cc(b5, c5)  # (9 - 1)^2 / 21 = 64/21 = 3.0476
    p_asymp_5 = chi2_1df_pvalue(chi2_5)  # 0.0809 (> 0.05!)
    p_exact_5 = mcnemar_exact_p(b5, c5)  # 0.0784 (> 0.05!)
    assert math.isclose(chi2_5, 64.0 / 21.0)
    assert p_exact_5 > 0.05  # Não significativo a alpha = 0.05!

    print(
        f"[OK] Ex 1: acc_vis={acc_vis:.1%}, blind={acc_blind:.1%}, delta={delta_vis*100:.1f}pp, rho={rho_vis:.2%}"
    )
    print(
        f"[OK] Ex 2: A={ka2/m2:.1%} [{lo_a2*100:.2f}%, {hi_a2*100:.2f}%], "
        f"B={kb2/m2:.1%} [{lo_b2*100:.2f}%, {hi_b2*100:.2f}%], "
        f"chi2_cc={chi2_2:.2f} (p={p_asymp_2:.4f}), p_exact={p_exact_2:.4f}"
    )
    print(f"[OK] Ex 3: delta_vis={delta_3*100:.1f}pp (interferência visual)")
    print("[OK] Ex 4: prova K-classes verificada para K in {2,3,4,5}")
    print(
        f"[OK] Ex 5: POPE Base(Acc={acc0:.2%}, Prec={prec0:.2%}, Rec={rec0:.2%}, F1={f1_0:.2%}, Yes={yes0:.1%}) -> "
        f"VCD(Acc={acc1:.2%}, Prec={prec1:.2%}, Rec={rec1:.2%}, F1={f1_1:.2%}, Yes={yes1:.1%}) | "
        f"MMVP McNemar chi2_cc={chi2_5:.2f} (p={p_asymp_5:.4f}), p_exact={p_exact_5:.4f}"
    )


if __name__ == "__main__":
    verify_ex_23_1()
    verify_theorem_23_1_and_checkpoint_1()
    verify_chart_blind_baseline()
    verify_ex_23_2()
    verify_exercises()
    print("=== TODAS AS VERIFICAÇÕES DO CAPÍTULO 23 PASSARAM ===")
