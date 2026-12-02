#!/usr/bin/env python3
"""Verificação computacional dos exemplos e exercícios do Capítulo 22 (china-moderna)."""

from __future__ import annotations

import math


def annual_annuity(principal: float, rate: float, years: int) -> float:
    """Calcula a parcela anual constante (Tabela Price) em moeda do contrato."""
    factor = (rate * (1.0 + rate) ** years) / ((1.0 + rate) ** years - 1.0)
    return principal * factor


def ex_sustentabilidade_divida_bri() -> None:
    """Valida o Exemplo 22.1 (sintético/ilustrativo): ODA vs. OOF sob choque cambial."""
    principal_usd = 1000.0  # US$ 1.000 milhões (= US$ 1 bilhão)
    revenue_local = 1100.0  # 1.100 milhões de unidades monetárias locais (UML)/ano
    e0 = 10.0               # câmbio inicial: 10,0 UML/US$
    dep = 0.35              # depreciação cambial de 35%
    e1 = e0 * (1.0 + dep)   # câmbio pós-choque: 13,5 UML/US$
    assert abs(e1 - 13.5) < 1e-12

    # Modalidade A: ODA concessional (r = 2,0% a.a., n = 20 anos)
    r_a = 0.02
    n_a = 20
    a_usd_a = annual_annuity(principal_usd, r_a, n_a)
    assert abs(round(a_usd_a, 2) - 61.16) < 1e-9

    s_a0 = e0 * a_usd_a
    dscr_a0 = revenue_local / s_a0
    assert abs(round(s_a0, 2) - 611.57) < 1e-9
    assert abs(round(dscr_a0, 2) - 1.80) < 1e-9

    s_a1 = e1 * a_usd_a
    dscr_a1 = revenue_local / s_a1
    assert abs(round(s_a1, 2) - 825.62) < 1e-9
    assert abs(round(dscr_a1, 2) - 1.33) < 1e-9
    assert dscr_a1 > 1.0

    # Modalidade B: OOF comercial (r = 6,0% a.a., n = 15 anos)
    r_b = 0.06
    n_b = 15
    a_usd_b = annual_annuity(principal_usd, r_b, n_b)
    assert abs(round(a_usd_b, 2) - 102.96) < 1e-9

    s_b0 = e0 * a_usd_b
    dscr_b0 = revenue_local / s_b0
    assert abs(round(s_b0, 2) - 1029.63) < 1e-9
    assert abs(round(dscr_b0, 2) - 1.07) < 1e-9
    assert dscr_b0 > 1.0

    # Choque cambial de +35% na Modalidade B (passo faded)
    s_b1 = e1 * a_usd_b
    dscr_b1 = revenue_local / s_b1
    deficit_local_b1 = s_b1 - revenue_local
    deficit_usd_b1 = deficit_local_b1 / e1

    assert abs(round(s_b1, 2) - 1390.00) < 1e-9
    assert abs(round(dscr_b1, 2) - 0.79) < 1e-9
    assert abs(round(deficit_local_b1, 2) - 290.00) < 1e-9
    assert abs(round(deficit_usd_b1, 2) - 21.48) < 1e-9
    assert dscr_b1 < 1.0

    # Diferença no serviço total pago ao longo do contrato (em US$ milhões)
    total_paid_a = a_usd_a * n_a
    total_paid_b = a_usd_b * n_b
    assert abs(round(total_paid_a, 2) - 1223.13) < 1e-9
    assert abs(round(total_paid_b, 2) - 1544.44) < 1e-9


def ex_22_01() -> None:
    """Valida o Exercício 1 (warmup): serviço anual e DSCR de projeto energético OOF."""
    principal_usd = 500.0   # US$ 500 milhões
    r = 0.05                # 5,0% ao ano
    n = 10                  # 10 anos
    e0 = 5.0                # 5,0 UML/US$
    revenue_local = 350.0   # 350 milhões de UML/ano

    a_usd = annual_annuity(principal_usd, r, n)
    s_local = e0 * a_usd
    dscr = revenue_local / s_local

    assert abs(round(a_usd, 2) - 64.75) < 1e-9
    assert abs(round(s_local, 2) - 323.76) < 1e-9
    assert abs(round(dscr, 2) - 1.08) < 1e-9
    assert dscr > 1.0


def ex_22_02() -> None:
    """Valida o Exercício 2 (fading): depreciação cambial crítica delta* para ODA e OOF."""
    principal_usd = 1000.0
    revenue_local = 1100.0
    e0 = 10.0

    # Modalidade A (ODA)
    a_usd_a = annual_annuity(principal_usd, 0.02, 20)
    s_a0 = e0 * a_usd_a
    dscr_a0 = revenue_local / s_a0
    delta_star_a = dscr_a0 - 1.0
    e_crit_a = e0 * (1.0 + delta_star_a)

    assert abs(round(delta_star_a * 100.0, 1) - 79.9) < 1e-9
    assert abs(round(e_crit_a, 2) - 17.99) < 1e-9
    assert abs(revenue_local / (e_crit_a * a_usd_a) - 1.0) < 1e-12

    # Modalidade B (OOF)
    a_usd_b = annual_annuity(principal_usd, 0.06, 15)
    s_b0 = e0 * a_usd_b
    dscr_b0 = revenue_local / s_b0
    delta_star_b = dscr_b0 - 1.0
    e_crit_b = e0 * (1.0 + delta_star_b)

    assert abs(round(delta_star_b * 100.0, 1) - 6.8) < 1e-9
    assert abs(round(e_crit_b, 2) - 10.68) < 1e-9
    assert abs(revenue_local / (e_crit_b * a_usd_b) - 1.0) < 1e-12

    # Razão entre as margens de segurança cambial
    safety_ratio = delta_star_a / delta_star_b
    assert abs(round(safety_ratio, 1) - 11.7) < 1e-9


def ex_22_04() -> None:
    """Valida o Exercício 4 (proof): monotonicidade da anuidade em r e n e identidade delta*."""
    p = 1000.0
    rev = 1100.0
    e0 = 10.0

    # Checa que dA/dr > 0 e A(n+1) < A(n)
    a_r5_n15 = annual_annuity(p, 0.05, 15)
    a_r7_n15 = annual_annuity(p, 0.07, 15)
    a_r5_n20 = annual_annuity(p, 0.05, 20)
    assert a_r7_n15 > a_r5_n15
    assert a_r5_n20 < a_r5_n15

    # Checa identidade exata delta* = DSCR_0 - 1 para qualquer parâmetro
    for r, n in [(0.02, 20), (0.05, 12), (0.06, 15), (0.08, 10)]:
        a_usd = annual_annuity(p, r, n)
        dscr0 = rev / (e0 * a_usd)
        delta_star = dscr0 - 1.0
        e_crit = e0 * (1.0 + delta_star)
        assert math.isclose(rev / (e_crit * a_usd), 1.0, rel_tol=1e-12)


def chart_oda_oof_bri() -> None:
    """Valida a composição do portfólio oficial chinês (2000–2017) no gráfico cap22-chart-oda-oof-bri."""
    oof_pct = 81
    oda_pct = 12
    vague_pct = 7
    total = oof_pct + oda_pct + vague_pct
    assert total == 100

    oof_to_oda_ratio = oof_pct / oda_pct  # 6,75
    assert abs(oof_to_oda_ratio - 6.75) < 1e-12
    assert oof_pct > 50


def main() -> None:
    ex_sustentabilidade_divida_bri()
    ex_22_01()
    ex_22_02()
    ex_22_04()
    chart_oda_oof_bri()
    print("cap22_verify.py: todas as asserções passaram com sucesso.")


if __name__ == "__main__":
    main()
