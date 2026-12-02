#!/usr/bin/env python3
"""Verificação computacional dos exemplos, checkpoints e exercícios do Capítulo 20 (china-moderna)."""

from __future__ import annotations


def oadr(elderly: float, active: float) -> float:
    """Razão de Dependência de Idosos (OADR = N_idosos / N_ativos)."""
    if active <= 0:
        raise ValueError("N_ativos deve ser positivo.")
    return elderly / active


def support_ratio(elderly: float, active: float) -> float:
    """Razão de suporte demográfico (S = 1 / OADR = N_ativos / N_idosos)."""
    if elderly <= 0:
        raise ValueError("N_idosos deve ser positivo.")
    return active / elderly


def payg_tax_rate(rho: float, elderly: float, active: float) -> float:
    """Alíquota de equilíbrio em regime de repartição puro: tau = rho * OADR."""
    return rho * oadr(elderly, active)


def max_replacement_rate(tau_cap: float, elderly: float, active: float) -> float:
    """Taxa de reposição máxima compatível com teto contributivo: rho_max = tau_cap / OADR."""
    return tau_cap / oadr(elderly, active)


def ex_equilibrio_previdenciario() -> None:
    """Valida o Exemplo 20.1 (modelo estilizado/calibrado de equilíbrio previdenciário)."""
    rho = 0.50

    # 2025 (corte de aposentadoria a_r = 60 anos)
    active_2025, elderly_2025 = 870.0, 300.0
    oadr_2025 = oadr(elderly_2025, active_2025)
    s_2025 = support_ratio(elderly_2025, active_2025)
    tau_2025 = payg_tax_rate(rho, elderly_2025, active_2025)

    assert abs(oadr_2025 - (300.0 / 870.0)) < 1e-12
    assert abs(oadr_2025 * 100.0 - 34.48275862068966) < 1e-9
    assert abs(s_2025 - 2.90) < 1e-12
    assert abs(tau_2025 * 100.0 - 17.24137931034483) < 1e-9

    # 2050 sem reforma (mantendo a_r = 60 anos)
    active_2050, elderly_2050 = 600.0, 480.0
    oadr_2050 = oadr(elderly_2050, active_2050)
    s_2050 = support_ratio(elderly_2050, active_2050)
    tau_2050 = payg_tax_rate(rho, elderly_2050, active_2050)

    assert abs(oadr_2050 - 0.80) < 1e-12
    assert abs(s_2050 - 1.25) < 1e-12
    assert abs(tau_2050 - 0.40) < 1e-12

    # Salto da alíquota sem reforma: +22,76 p.p.
    shock_pp = (tau_2050 - tau_2025) * 100.0
    assert abs(shock_pp - 22.75862068965517) < 1e-9

    # Passo 3 (faded): 2050 com reforma etária (Delta N = 80 milhões transferidos de idosos para ativos)
    delta_n = 80.0
    active_ref = active_2050 + delta_n   # 680 milhões
    elderly_ref = elderly_2050 - delta_n  # 400 milhões
    assert abs(active_ref - 680.0) < 1e-12
    assert abs(elderly_ref - 400.0) < 1e-12
    assert abs((active_ref + elderly_ref) - (active_2050 + elderly_2050)) < 1e-12

    oadr_ref = oadr(elderly_ref, active_ref)
    s_ref = support_ratio(elderly_ref, active_ref)
    tau_ref = payg_tax_rate(rho, elderly_ref, active_ref)

    assert abs(oadr_ref - (10.0 / 17.0)) < 1e-12
    assert abs(oadr_ref * 100.0 - 58.82352941176471) < 1e-9
    assert abs(s_ref - 1.70) < 1e-12
    assert abs(tau_ref - (5.0 / 17.0)) < 1e-12
    assert abs(tau_ref * 100.0 - 29.411764705882355) < 1e-9

    # Alívio e fração do choque amortecida
    relief_pp = (tau_2050 - tau_ref) * 100.0
    residual_pp = (tau_ref - tau_2025) * 100.0
    offset_share_pct = (relief_pp / shock_pp) * 100.0

    assert abs(relief_pp - 10.588235294117647) < 1e-9
    assert abs(residual_pp - 12.170385395537525) < 1e-9
    assert abs((relief_pp + residual_pp) - shock_pp) < 1e-9
    assert abs(offset_share_pct - 46.524064171122994) < 1e-9


def chk_20_02() -> None:
    """Valida o Checkpoint 2: salto da alíquota quando S cai de 2,5 para 1,5 com rho = 0,50."""
    rho = 0.50
    s_0, s_1 = 2.5, 1.5
    tau_0 = rho / s_0
    tau_1 = rho / s_1
    delta_pp = (tau_1 - tau_0) * 100.0

    assert abs(tau_0 - 0.20) < 1e-12
    assert abs(tau_1 - (1.0 / 3.0)) < 1e-12
    assert abs(tau_1 * 100.0 - 33.333333333333336) < 1e-9
    assert abs(delta_pp - 13.333333333333336) < 1e-9


def ex_20_01() -> None:
    """Valida o Exercício 1 (warmup): OADR, razão de suporte e alíquota em dois instantes."""
    rho = 0.48

    # Instante t0: 750 mi ativos, 250 mi idosos
    oadr_0 = oadr(250.0, 750.0)
    s_0 = support_ratio(250.0, 750.0)
    tau_0 = payg_tax_rate(rho, 250.0, 750.0)
    assert abs(oadr_0 - (1.0 / 3.0)) < 1e-12
    assert abs(s_0 - 3.0) < 1e-12
    assert abs(tau_0 - 0.16) < 1e-12

    # Instante t1: 625 mi ativos, 375 mi idosos
    oadr_1 = oadr(375.0, 625.0)
    s_1 = support_ratio(375.0, 625.0)
    tau_1 = payg_tax_rate(rho, 375.0, 625.0)
    assert abs(oadr_1 - 0.60) < 1e-12
    assert abs(s_1 - (5.0 / 3.0)) < 1e-12
    assert abs(tau_1 - 0.288) < 1e-12
    assert abs((tau_1 - tau_0) * 100.0 - 12.8) < 1e-9


def ex_20_02() -> None:
    """Valida o Exercício 2 (fading): taxa de reposição máxima sob teto contributivo de 25%."""
    tau_cap = 0.25

    # Sem reforma em 2050: N_ativos = 600 mi, N_idosos = 480 mi (OADR = 0,80)
    rho_no_ref = max_replacement_rate(tau_cap, 480.0, 600.0)
    assert abs(rho_no_ref - 0.3125) < 1e-12  # 31,25%

    # Com reforma etária (Delta N = 80 mi): N_ativos = 680 mi, N_idosos = 400 mi
    rho_ref = max_replacement_rate(tau_cap, 400.0, 680.0)
    assert abs(rho_ref - 0.425) < 1e-12  # 42,50%

    gain_pp = (rho_ref - rho_no_ref) * 100.0
    assert abs(gain_pp - 11.25) < 1e-12


def ex_20_04() -> None:
    """Valida o Exercício 4 (proof): dupla alavanca da reforma etária e compensação via PTF."""
    # Parte (a): dupla alavanca algébrica no exemplo numérico N_I = 480, N_A = 600, Delta N = 80
    n_i, n_a, delta_n = 480.0, 600.0, 80.0
    oadr_0 = oadr(n_i, n_a)
    oadr_1 = oadr(n_i - delta_n, n_a + delta_n)

    rel_drop_elderly = delta_n / n_i  # 1/6 ≈ 16,67%
    rel_drop_oadr = (oadr_0 - oadr_1) / oadr_0  # 9/34 ≈ 26,47%
    exact_ratio = (1.0 - delta_n / n_i) / (1.0 + delta_n / n_a)

    assert abs(rel_drop_elderly - (1.0 / 6.0)) < 1e-12
    assert abs(oadr_1 / oadr_0 - exact_ratio) < 1e-12
    assert abs(rel_drop_oadr - (9.0 / 34.0)) < 1e-12
    assert rel_drop_oadr > rel_drop_elderly

    # Parte (b): decomposição de Solow g_Y = g_A + alpha*g_K + (1 - alpha)*g_L
    alpha = 0.45
    g_l_before = 0.010   # +1,0% a.a.
    g_l_after = -0.008   # -0,8% a.a.
    delta_g_l = g_l_after - g_l_before  # -1,8 p.p.
    required_delta_g_a = -(1.0 - alpha) * delta_g_l  # +0,99 p.p. a.a.

    assert abs(delta_g_l - (-0.018)) < 1e-12
    assert abs(required_delta_g_a - 0.0099) < 1e-12
    assert abs(required_delta_g_a * 100.0 - 0.99) < 1e-9


def main() -> None:
    ex_equilibrio_previdenciario()
    chk_20_02()
    ex_20_01()
    ex_20_02()
    ex_20_04()
    print("OK: todas as verificações computacionais do cap20 passaram com sucesso.")


if __name__ == "__main__":
    main()
