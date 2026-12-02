#!/usr/bin/env python3
"""Verificação computacional dos exemplos e exercícios do Capítulo 13 (china-moderna)."""

from __future__ import annotations


def marginal_cost(q: float, c0: float = 200.0, b: float = 5.0) -> float:
    """Custo marginal linear ilustrativo: CMg(Q) = c0 + b * Q (em RMB/t)."""
    return c0 + b * q


def total_cost(q: float, fixed_cost: float = 5000.0, c0: float = 200.0, b: float = 5.0) -> float:
    """Custo total quadrático associado: C(Q) = F + c0 * Q + (b / 2) * Q^2 (em mil RMB)."""
    return fixed_cost + c0 * q + 0.5 * b * (q ** 2)


def solve_q_star(p_merc: float, c0: float = 200.0, b: float = 5.0) -> float:
    """Resolve CMg(Q*) = P_merc -> Q* = (P_merc - c0) / b."""
    return (p_merc - c0) / b


def marginal_surplus_gain(
    p_merc: float, q_plano: float, c0: float = 200.0, b: float = 5.0
) -> float:
    """Excedente marginal adicional na faixa de mercado (em mil RMB):
    Delta_Pi_marg = 0.5 * (P_merc - CMg(Q_plano)) * (Q* - Q_plano).
    """
    q_star = solve_q_star(p_merc, c0, b)
    cmg_plano = marginal_cost(q_plano, c0, b)
    assert q_star >= q_plano
    return 0.5 * (p_merc - cmg_plano) * (q_star - q_plano)


def guandao_rent(p_merc: float, p_plano: float, q_plano: float) -> float:
    """Renda potencial de arbitragem oficial (guandao) em mil RMB:
    R_guandao = (P_merc - P_plano) * Q_plano.
    """
    return (p_merc - p_plano) * q_plano


def ex_sistema_dual() -> None:
    """Valida o Exemplo 13.1 (modelo ilustrativo/sintético): sistema dual de preços e guandao."""
    c0, b = 200.0, 5.0
    q_plano = 60.0  # mil toneladas
    p_plano = 500.0  # RMB/t
    p_merc = 800.0  # RMB/t

    # Verifica que sob cota rígida sem mercado, CMg(60) = 500 = P_plano
    cmg_plano = marginal_cost(q_plano, c0, b)
    assert abs(cmg_plano - p_plano) < 1e-12

    # Passo 1: Produção ótima na margem Q* e expansão fora do plano
    q_star = solve_q_star(p_merc, c0, b)
    assert abs(q_star - 120.0) < 1e-12
    delta_q = q_star - q_plano
    assert abs(delta_q - 60.0) < 1e-12
    plan_share_t1 = q_plano / q_star
    assert abs(plan_share_t1 - 0.50) < 1e-12

    # Passo 2: Excedente marginal adicional e renda potencial guandao
    # (1 mil RMB * 1000 = 1 milhão de RMB -> dividir mil RMB por 1000 dá milhões de RMB)
    delta_pi_mil = marginal_surplus_gain(p_merc, q_plano, c0, b)
    delta_pi_mi = delta_pi_mil / 1000.0
    assert abs(delta_pi_mil - 9000.0) < 1e-12
    assert abs(delta_pi_mi - 9.0) < 1e-12

    # Confirmação independente via diferença de lucro total: Pi_dual(Q*) - Pi_plano(Q_plano)
    pi_plano_only = p_plano * q_plano - total_cost(q_plano, 5000.0, c0, b)
    pi_dual_star = (
        p_plano * q_plano
        + p_merc * (q_star - q_plano)
        - total_cost(q_star, 5000.0, c0, b)
    )
    assert abs((pi_dual_star - pi_plano_only) - delta_pi_mil) < 1e-12

    r_guandao_mil = guandao_rent(p_merc, p_plano, q_plano)
    r_guandao_mi = r_guandao_mil / 1000.0
    assert abs(r_guandao_mil - 18000.0) < 1e-12
    assert abs(r_guandao_mi - 18.0) < 1e-12

    v_merc_mi = (p_merc * q_star) / 1000.0
    assert abs(v_merc_mi - 96.0) < 1e-12
    rent_share_t1 = r_guandao_mi / v_merc_mi
    assert abs(rent_share_t1 - 0.1875) < 1e-12  # 18,75%

    # Passo 3 (faded): 5 anos depois ("crescer para fora do plano")
    q_star_t2 = 200.0  # mil toneladas (com entrada de TVEs e ganho de produtividade)
    p_plano_t2 = 680.0  # RMB/t (reajuste gradual do preço estatal)
    # Cota física congelada em 60 mil t, P_merc mantido em 800 RMB/t
    plan_share_t2 = q_plano / q_star_t2
    assert abs(plan_share_t2 - 0.30) < 1e-12  # 30,0%

    r_guandao_t2_mi = guandao_rent(p_merc, p_plano_t2, q_plano) / 1000.0
    assert abs(r_guandao_t2_mi - 7.2) < 1e-12  # 7,2 milhões de RMB
    rent_drop_pct = (r_guandao_mi - r_guandao_t2_mi) / r_guandao_mi
    assert abs(rent_drop_pct - 0.60) < 1e-12  # queda de 60,0%

    v_merc_t2_mi = (p_merc * q_star_t2) / 1000.0
    assert abs(v_merc_t2_mi - 160.0) < 1e-12
    rent_share_t2 = r_guandao_t2_mi / v_merc_t2_mi
    assert abs(rent_share_t2 - 0.045) < 1e-12  # 4,5%


def ex_13_02() -> None:
    """Valida o Exercício 2 (fading): efeito catraca (elevação da cota de 60 para 90 mil t)."""
    c0, b = 200.0, 5.0
    q_plano_old = 60.0
    q_plano_new = 90.0
    p_plano = 500.0
    p_merc = 800.0

    q_star = solve_q_star(p_merc, c0, b)
    assert abs(q_star - 120.0) < 1e-12

    cmg_90 = marginal_cost(q_plano_new, c0, b)
    assert abs(cmg_90 - 650.0) < 1e-12

    # Novo excedente marginal acima da cota (entre 90 e 120 mil t)
    delta_pi_old_mi = marginal_surplus_gain(p_merc, q_plano_old, c0, b) / 1000.0
    delta_pi_new_mi = marginal_surplus_gain(p_merc, q_plano_new, c0, b) / 1000.0
    assert abs(delta_pi_old_mi - 9.0) < 1e-12
    assert abs(delta_pi_new_mi - 2.25) < 1e-12

    surplus_drop_pct = (delta_pi_old_mi - delta_pi_new_mi) / delta_pi_old_mi
    assert abs(surplus_drop_pct - 0.75) < 1e-12  # queda de 75,0%

    # Nova renda potencial guandao
    r_guandao_new_mi = guandao_rent(p_merc, p_plano, q_plano_new) / 1000.0
    assert abs(r_guandao_new_mi - 27.0) < 1e-12
    r_guandao_old_mi = guandao_rent(p_merc, p_plano, q_plano_old) / 1000.0
    assert abs((r_guandao_new_mi - r_guandao_old_mi) / r_guandao_old_mi - 0.50) < 1e-12  # +50,0%

    v_merc_mi = (p_merc * q_star) / 1000.0
    assert abs(v_merc_mi - 96.0) < 1e-12
    rent_share_new = r_guandao_new_mi / v_merc_mi
    assert abs(rent_share_new - 0.28125) < 1e-12  # 28,125% (arred. 28,1%)

    # Impacto líquido no lucro total do produtor ao subir a cota de 60 para 90 mil t
    pi_dual_old = (
        p_plano * q_plano_old
        + p_merc * (q_star - q_plano_old)
        - total_cost(q_star, 5000.0, c0, b)
    ) / 1000.0
    pi_dual_new = (
        p_plano * q_plano_new
        + p_merc * (q_star - q_plano_new)
        - total_cost(q_star, 5000.0, c0, b)
    ) / 1000.0
    assert abs((pi_dual_old - pi_dual_new) - 9.0) < 1e-12  # transferência adicional de 9,0 milhões RMB


def ex_13_04() -> None:
    """Valida a proposição de neutralidade alocativa da cota fixa no Exercício 4 (proof)."""
    c0, b, fixed_cost = 200.0, 5.0, 5000.0
    p_merc = 800.0
    p_plano = 500.0
    q_star_expected = solve_q_star(p_merc, c0, b)

    # Verifica numericamente que o ótimo Q* não varia para qualquer cota fixa Q_plano em [0, Q*]
    for q_plano in (0.0, 30.0, 60.0, 90.0, 120.0):
        # Lucro: Pi(Q) = P_merc * Q - (P_merc - P_plano) * Q_plano - C(Q)
        # Derivada: dPi/dQ = P_merc - (c0 + b * Q) = 0 -> independente de Q_plano e P_plano
        deriv_at_star = p_merc - marginal_cost(q_star_expected, c0, b)
        assert abs(deriv_at_star) < 1e-12

        # Verifica segunda derivada negativa (máximo estrito): d2Pi/dQ2 = -b < 0
        assert -b < 0.0

        # Compara lucro no ponto ótimo com pontos vizinhos Q* +/- 1
        def profit(q: float, qp: float = q_plano) -> float:
            return p_plano * qp + p_merc * (q - qp) - total_cost(q, fixed_cost, c0, b)

        assert profit(q_star_expected) > profit(q_star_expected - 1.0)
        assert profit(q_star_expected) > profit(q_star_expected + 1.0)

        # Confirma que a diferença entre lucro livre (qp=0) e lucro dual é exatamente R_guandao
        pi_free = p_merc * q_star_expected - total_cost(q_star_expected, fixed_cost, c0, b)
        assert abs((pi_free - profit(q_star_expected)) - guandao_rent(p_merc, p_plano, q_plano)) < 1e-12

    # Contraexemplo quando a cota é endógena (efeito catraca: Q_plano = theta * Q, theta = 0,5)
    # Lucro: Pi(Q) = (theta * P_plano + (1 - theta) * P_merc) * Q - C(Q)
    # Ótimo: CMg(Q_catraca) = theta * P_plano + (1 - theta) * P_merc = 0,5*500 + 0,5*800 = 650
    theta = 0.5
    p_efetivo = theta * p_plano + (1.0 - theta) * p_merc
    assert abs(p_efetivo - 650.0) < 1e-12
    q_catraca = solve_q_star(p_efetivo, c0, b)
    assert abs(q_catraca - 90.0) < 1e-12
    assert q_catraca < q_star_expected  # queda de 25% no produto total!
    assert abs((q_star_expected - q_catraca) / q_star_expected - 0.25) < 1e-12


def main() -> None:
    ex_sistema_dual()
    ex_13_02()
    ex_13_04()
    print("cap13_verify.py: todas as asserções passaram com sucesso.")


if __name__ == "__main__":
    main()
