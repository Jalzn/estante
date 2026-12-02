#!/usr/bin/env python3
"""Verificação computacional dos exemplos e exercícios do Capítulo 05 (china-moderna)."""

from __future__ import annotations


def ex_tesoura_precos() -> None:
    """Valida o Exemplo 5.1 (sintético/ilustrativo): tesoura de preços e extração implícita."""
    q_a = 100.0          # toneladas de grãos vendidas ao Estado
    p_a_ref = 200.0      # RMB/t (preço de referência sem distorção)
    p_a_plan = 140.0     # RMB/t (preço administrado pelo Estado: -30%)

    q_i = 20.0           # unidades de bens industriais compradas pelo campo
    p_i_ref = 300.0      # RMB/un. (preço de referência)
    p_i_plan = 420.0     # RMB/un. (preço administrado: +40%)

    # Descontos e sobrepreços relativos
    assert abs((p_a_plan - p_a_ref) / p_a_ref - (-0.30)) < 1e-12
    assert abs((p_i_plan - p_i_ref) / p_i_ref - 0.40) < 1e-12

    # Lâmina agrícola e lâmina industrial
    t_a = q_a * (p_a_ref - p_a_plan)
    t_i = q_i * (p_i_plan - p_i_ref)
    t_imp = t_a + t_i

    assert abs(t_a - 6000.0) < 1e-9
    assert abs(t_i - 2400.0) < 1e-9
    assert abs(t_imp - 8400.0) < 1e-9

    # Valor da venda agrícola a preço de referência e taxa efetiva de extração
    val_a_ref = q_a * p_a_ref
    tau_eff = t_imp / val_a_ref
    assert abs(val_a_ref - 20000.0) < 1e-9
    assert abs(tau_eff - 0.42) < 1e-12

    # Termos de troca reais (toneladas de grãos por unidade industrial)
    tot_ref = p_i_ref / p_a_ref
    tot_plan = p_i_plan / p_a_plan
    purchasing_power_ratio = tot_ref / tot_plan

    assert abs(tot_ref - 1.5) < 1e-12
    assert abs(tot_plan - 3.0) < 1e-12
    assert abs(purchasing_power_ratio - 0.5) < 1e-12

    # Fluxos monetários rurais
    rev_rural = q_a * p_a_plan
    spend_ind = q_i * p_i_plan
    assert abs(rev_rural - 14000.0) < 1e-9
    assert abs(spend_ind - 8400.0) < 1e-9
    assert abs((rev_rural - spend_ind) - 5600.0) < 1e-9


def ex_05_02() -> None:
    """Valida o Exercício 2 (fading): abertura adicional da lâmina agrícola."""
    q_a = 100.0
    p_a_ref = 200.0
    p_a_plan_new = 120.0  # redução de 140 para 120 RMB/t (-40% vs. referência)

    q_i = 20.0
    p_i_ref = 300.0
    p_i_plan = 420.0

    assert abs((p_a_plan_new - p_a_ref) / p_a_ref - (-0.40)) < 1e-12

    t_a = q_a * (p_a_ref - p_a_plan_new)
    t_i = q_i * (p_i_plan - p_i_ref)
    t_imp = t_a + t_i
    val_a_ref = q_a * p_a_ref
    tau_eff = t_imp / val_a_ref

    assert abs(t_a - 8000.0) < 1e-9
    assert abs(t_i - 2400.0) < 1e-9
    assert abs(t_imp - 10400.0) < 1e-9
    assert abs(tau_eff - 0.52) < 1e-12
    assert abs((tau_eff - 0.42) - 0.10) < 1e-12  # +10 pontos percentuais

    tot_ref = p_i_ref / p_a_ref
    tot_plan_new = p_i_plan / p_a_plan_new
    pp_ratio = tot_ref / tot_plan_new
    pp_loss = 1.0 - pp_ratio

    assert abs(tot_plan_new - 3.5) < 1e-12
    assert abs(pp_ratio - (3.0 / 7.0)) < 1e-12
    assert abs(round(pp_ratio * 100.0, 1) - 42.9) < 1e-12
    assert abs(round(pp_loss * 100.0, 1) - 57.1) < 1e-12


def ex_05_04() -> None:
    """Valida a identidade algébrica do Exercício 4 (proof): razão de poder de compra real."""
    cases = [
        (100.0, 200.0, 140.0, 300.0, 420.0, 0.5),
        (100.0, 200.0, 120.0, 300.0, 420.0, 3.0 / 7.0),
        (250.0, 180.0, 135.0, 400.0, 500.0, 0.6),
    ]
    for q_a, p_a_ref, p_a_plan, p_i_ref, p_i_plan, expected_ratio in cases:
        # Quantidade industrial comprável gastando toda a receita agrícola
        q_i_ref = (q_a * p_a_ref) / p_i_ref
        q_i_plan = (q_a * p_a_plan) / p_i_plan
        lhs = q_i_plan / q_i_ref
        rhs = (p_a_plan / p_a_ref) / (p_i_plan / p_i_ref)
        assert abs(lhs - rhs) < 1e-12
        assert abs(lhs - expected_ratio) < 1e-12

    # Caso base do Exemplo 5.1 (100 t)
    q_i_ref_base = (100.0 * 200.0) / 300.0
    q_i_plan_base = (100.0 * 140.0) / 420.0
    assert abs(round(q_i_ref_base, 2) - 66.67) < 1e-9
    assert abs(round(q_i_plan_base, 2) - 33.33) < 1e-9


def main() -> None:
    ex_tesoura_precos()
    ex_05_02()
    ex_05_04()
    print("cap05_verify.py: todas as asserções passaram com sucesso.")


if __name__ == "__main__":
    main()
