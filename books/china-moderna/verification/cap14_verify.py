#!/usr/bin/env python3
"""Verificação computacional dos exemplos e exercícios do Capítulo 14 (china-moderna)."""

from __future__ import annotations


def vertical_fiscal_gap(e_loc: float, r_loc: float) -> float:
    """Calcula o hiato fiscal vertical local H_loc = e_loc - r_loc."""
    return e_loc - r_loc


def ex_hiato_fiscal_1994() -> None:
    """Valida o Exemplo 14.1 (modelo ilustrativo calibrado às ordens de grandeza de 1993 vs. pós-1994)."""
    # Orçamento consolidado padronizado (base ilustrativa): 1.000 bilhões de RMB
    total_budget = 1000.0

    # Cenário Pré-1994 (~1993): central 22% receita / 28% despesa; local 78% receita / 72% despesa
    r_cent_0, r_loc_0 = 0.22, 0.78
    e_cent_0, e_loc_0 = 0.28, 0.72
    assert abs((r_cent_0 + r_loc_0) - 1.0) < 1e-12
    assert abs((e_cent_0 + e_loc_0) - 1.0) < 1e-12

    h_loc_0 = vertical_fiscal_gap(e_loc_0, r_loc_0)
    assert abs(h_loc_0 - (-0.06)) < 1e-12  # -6 p.p. (superávit local antes de repasses ao centro)

    rev_loc_0 = r_loc_0 * total_budget  # 780 bi RMB
    exp_loc_0 = e_loc_0 * total_budget  # 720 bi RMB
    own_coverage_0 = rev_loc_0 / exp_loc_0
    assert abs(rev_loc_0 - 780.0) < 1e-12
    assert abs(exp_loc_0 - 720.0) < 1e-12
    assert abs(round(own_coverage_0 * 100.0, 1) - 108.3) < 1e-12  # 108,3%

    # Cenário Pós-1994: central 55% receita / 20% despesa; local 45% receita / 80% despesa
    r_cent_1, r_loc_1 = 0.55, 0.45
    e_cent_1, e_loc_1 = 0.20, 0.80
    assert abs((r_cent_1 + r_loc_1) - 1.0) < 1e-12
    assert abs((e_cent_1 + e_loc_1) - 1.0) < 1e-12

    # Salto da arrecadação central: +33 p.p.
    assert abs((r_cent_1 - r_cent_0) - 0.33) < 1e-12

    h_loc_1 = vertical_fiscal_gap(e_loc_1, r_loc_1)
    assert abs(h_loc_1 - 0.35) < 1e-12  # +35 p.p.

    rev_loc_1 = r_loc_1 * total_budget  # 450 bi RMB
    exp_loc_1 = e_loc_1 * total_budget  # 800 bi RMB
    gap_loc_1 = exp_loc_1 - rev_loc_1  # 350 bi RMB
    own_coverage_1 = rev_loc_1 / exp_loc_1
    assert abs(rev_loc_1 - 450.0) < 1e-12
    assert abs(exp_loc_1 - 800.0) < 1e-12
    assert abs(gap_loc_1 - 350.0) < 1e-12
    assert abs(own_coverage_1 - 0.5625) < 1e-12  # 56,25%

    # Passo 2: Cobertura do hiato de 350 bi RMB (60% transferências centrais, 40% land finance)
    t_cent = 0.60 * gap_loc_1  # 210 bi RMB
    l_terra = gap_loc_1 - t_cent  # 140 bi RMB
    assert abs(t_cent - 210.0) < 1e-12
    assert abs(l_terra - 140.0) < 1e-12
    assert abs((rev_loc_1 + t_cent + l_terra) - exp_loc_1) < 1e-12

    land_share_of_gap = l_terra / gap_loc_1
    land_share_of_exp = l_terra / exp_loc_1
    assert abs(land_share_of_gap - 0.40) < 1e-12  # 40,0% do hiato
    assert abs(land_share_of_exp - 0.175) < 1e-12  # 17,5% da despesa local total

    # Passo 3 (faded): Prefeitura costeira em crescimento acelerado
    e_mun = 100.0  # bi RMB
    r_mun = 50.0  # bi RMB
    t_mun = 15.0  # bi RMB
    gap_mun = e_mun - r_mun  # 50 bi RMB
    l_mun = gap_mun - t_mun  # 35 bi RMB
    assert abs(gap_mun - 50.0) < 1e-12
    assert abs(l_mun - 35.0) < 1e-12
    assert abs((l_mun / gap_mun) - 0.70) < 1e-12  # 70,0% do hiato
    assert abs((l_mun / e_mun) - 0.35) < 1e-12  # 35,0% da despesa municipal total


def ex_14_02() -> None:
    """Valida o Exercício 2 (fading): choque imobiliário sobre a prefeitura costeira."""
    e_mun = 100.0
    r_mun_0 = 50.0
    t_mun_0 = 15.0
    l_mun_0 = 35.0
    assert abs((r_mun_0 + t_mun_0 + l_mun_0) - e_mun) < 1e-12

    # Choque: queda de 40% na venda de terras e queda de 6% na receita tributária própria
    l_mun_1 = l_mun_0 * (1.0 - 0.40)  # 21,0 bi RMB
    r_mun_1 = r_mun_0 * (1.0 - 0.06)  # 47,0 bi RMB
    assert abs(l_mun_1 - 21.0) < 1e-12
    assert abs(r_mun_1 - 47.0) < 1e-12

    # Receita disponível mantendo transferências constantes em 15 bi RMB
    total_avail_1 = r_mun_1 + t_mun_0 + l_mun_1  # 83,0 bi RMB
    assert abs(total_avail_1 - 83.0) < 1e-12

    # Déficit descoberto
    unfunded_deficit = e_mun - total_avail_1  # 17,0 bi RMB (17,0% da despesa municipal)
    assert abs(unfunded_deficit - 17.0) < 1e-12
    assert abs((unfunded_deficit / e_mun) - 0.17) < 1e-12

    # Transferência necessária para fechar o orçamento sem dívida extraorçamentária
    t_mun_needed = t_mun_0 + unfunded_deficit  # 32,0 bi RMB
    assert abs(t_mun_needed - 32.0) < 1e-12
    t_increase_pct = (t_mun_needed - t_mun_0) / t_mun_0
    assert abs(round(t_increase_pct * 100.0, 1) - 113.3) < 1e-12  # +113,3%

    # Verifica decomposição da perda de 17 bi RMB: 14 bi de terras + 3 bi de tributos
    loss_land = l_mun_0 - l_mun_1
    loss_tax = r_mun_0 - r_mun_1
    assert abs(loss_land - 14.0) < 1e-12
    assert abs(loss_tax - 3.0) < 1e-12
    assert abs((loss_land + loss_tax) - unfunded_deficit) < 1e-12
    assert abs(round((loss_land / unfunded_deficit) * 100.0, 1) - 82.4) < 1e-12  # 82,4% do choque vem da terra


def main() -> None:
    ex_hiato_fiscal_1994()
    ex_14_02()
    print("cap14_verify.py: todas as asserções passaram com sucesso.")


if __name__ == "__main__":
    main()
