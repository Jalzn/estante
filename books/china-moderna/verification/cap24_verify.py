#!/usr/bin/env python3
"""Verificação computacional dos exemplos, tabelas e exercícios do Capítulo 24 (china-moderna)."""

from __future__ import annotations


def terms_of_trade(p_x: float, p_m: float) -> float:
    """Calcula o índice de termos de troca: ToT = (P_X / P_M) * 100."""
    return (p_x / p_m) * 100.0


def hhi(shares: list[float]) -> float:
    """Calcula o Índice Herfindahl-Hirschman: HHI = sum(s_j^2)."""
    assert abs(sum(shares) - 1.0) < 1e-9, f"Soma das participações deve ser 1,0 (recebido {sum(shares)})"
    return sum(s * s for s in shares)


def ex_assimetria_comercial_brasil_china() -> None:
    """Valida o Exemplo 24.1 (sintético/calibrado): assimetria setorial, HHI e choque de ToT."""
    # Ano base t=0 (US$ bilhões, modelo sintético calibrado às ordens de grandeza recentes)
    x_soja = 38.0
    x_minerio = 24.0
    x_petroleo = 20.0
    x_carnes_outros_prim = 10.0
    x_prim_0 = x_soja + x_minerio + x_petroleo + x_carnes_outros_prim
    x_man_0 = 8.0
    x_0 = x_prim_0 + x_man_0

    m_prim_0 = 2.0
    m_man_0 = 53.0
    m_0 = m_prim_0 + m_man_0

    assert abs(x_prim_0 - 92.0) < 1e-12
    assert abs(x_0 - 100.0) < 1e-12
    assert abs(m_0 - 55.0) < 1e-12

    # Passo 1: Saldos setoriais e HHI da pauta exportadora brasileira para a China
    b_prim_0 = x_prim_0 - m_prim_0
    b_man_0 = x_man_0 - m_man_0
    b_0 = x_0 - m_0

    assert abs(b_prim_0 - 90.0) < 1e-12
    assert abs(b_man_0 - (-45.0)) < 1e-12
    assert abs(b_0 - 45.0) < 1e-12
    assert abs((b_prim_0 + b_man_0) - b_0) < 1e-12

    shares_x = [
        x_soja / x_0,
        x_minerio / x_0,
        x_petroleo / x_0,
        x_carnes_outros_prim / x_0,
        x_man_0 / x_0,
    ]
    hhi_x = hhi(shares_x)
    n_eff = 1.0 / hhi_x

    assert abs(hhi_x - 0.2584) < 1e-12
    assert abs(round(n_eff, 2) - 3.87) < 1e-9

    m_man_share_pct = (m_man_0 / m_0) * 100.0
    assert abs(round(m_man_share_pct, 1) - 96.4) < 1e-9

    # Passo 2: Choque externo (preços primários -20%, manufaturas exportadas 0%, importações +5%)
    p_x_prim_1 = 80.0
    p_x_man_1 = 100.0
    p_m_1 = 105.0

    p_x_1 = (x_prim_0 / x_0) * p_x_prim_1 + (x_man_0 / x_0) * p_x_man_1
    tot_0 = terms_of_trade(100.0, 100.0)
    tot_1 = terms_of_trade(p_x_1, p_m_1)
    tot_drop_pct = ((tot_1 - tot_0) / tot_0) * 100.0

    assert abs(p_x_1 - 81.6) < 1e-12
    assert abs(round(tot_1, 2) - 77.71) < 1e-9
    assert abs(round(tot_drop_pct, 1) - (-22.3)) < 1e-9

    x_1 = x_prim_0 * (p_x_prim_1 / 100.0) + x_man_0 * (p_x_man_1 / 100.0)
    m_1 = m_0 * (p_m_1 / 100.0)
    b_1 = x_1 - m_1
    delta_b = b_1 - b_0
    delta_b_pct = (delta_b / b_0) * 100.0

    assert abs(x_1 - 81.6) < 1e-12
    assert abs(m_1 - 57.75) < 1e-12
    assert abs(b_1 - 23.85) < 1e-12
    assert abs(delta_b - (-21.15)) < 1e-12
    assert abs(delta_b_pct - (-47.0)) < 1e-9

    # Passo 3 (faded): Cenário com diversificação (+15 bi em manufaturas/processados) + IDE verde (-5 bi em M)
    x_prim_div_0 = 77.0
    x_man_div_0 = 23.0
    x_div_0 = x_prim_div_0 + x_man_div_0
    m_div_0 = 50.0
    b_div_0 = x_div_0 - m_div_0

    assert abs(x_div_0 - 100.0) < 1e-12
    assert abs(b_div_0 - 50.0) < 1e-12

    p_x_div_1 = (x_prim_div_0 / x_div_0) * p_x_prim_1 + (x_man_div_0 / x_div_0) * p_x_man_1
    tot_div_1 = terms_of_trade(p_x_div_1, p_m_1)
    assert abs(p_x_div_1 - 84.6) < 1e-12
    assert abs(round(tot_div_1, 2) - 80.57) < 1e-9

    x_div_1 = x_prim_div_0 * (p_x_prim_1 / 100.0) + x_man_div_0 * (p_x_man_1 / 100.0)
    m_div_1 = m_div_0 * (p_m_1 / 100.0)
    b_div_1 = x_div_1 - m_div_1
    delta_b_div = b_div_1 - b_div_0
    delta_b_div_pct = (delta_b_div / b_div_0) * 100.0
    surplus_gain_vs_base = b_div_1 - b_1

    assert abs(x_div_1 - 84.6) < 1e-12
    assert abs(m_div_1 - 52.5) < 1e-12
    assert abs(b_div_1 - 32.1) < 1e-12
    assert abs(delta_b_div - (-17.9)) < 1e-12
    assert abs(delta_b_div_pct - (-35.8)) < 1e-9
    assert abs(surplus_gain_vs_base - 8.25) < 1e-12


def ex_24_01() -> None:
    """Valida o Exercício 1 (warmup): variação dos termos de troca sob superciclo de commodities."""
    tot_0 = terms_of_trade(100.0, 100.0)
    # Boom: P_X sobe 35% (135), P_M cai 10% (90) pela deflação industrial chinesa
    tot_boom = terms_of_trade(135.0, 90.0)
    boom_gain_pct = ((tot_boom - tot_0) / tot_0) * 100.0

    assert abs(tot_boom - 150.0) < 1e-12
    assert abs(boom_gain_pct - 50.0) < 1e-12

    # Reversão: P_X recua para 108 (-20% frente ao pico) e P_M sobe para 99 (+10% frente ao piso)
    tot_rev = terms_of_trade(108.0, 99.0)
    rev_drop_from_peak_pct = ((tot_rev - tot_boom) / tot_boom) * 100.0

    assert abs(round(tot_rev, 2) - 109.09) < 1e-9
    assert abs(round(rev_drop_from_peak_pct, 2) - (-27.27)) < 1e-9


def ex_24_02() -> None:
    """Valida o Exercício 2 (fading): comparação de HHI e N_ef entre pauta para China e pauta para EUA."""
    # Pauta ilustrativa A (destino China, 5 grupos): 0.40, 0.25, 0.20, 0.10, 0.05
    shares_cn = [0.40, 0.25, 0.20, 0.10, 0.05]
    hhi_cn = hhi(shares_cn)
    n_eff_cn = 1.0 / hhi_cn

    assert abs(hhi_cn - 0.2750) < 1e-12
    assert abs(round(n_eff_cn, 2) - 3.64) < 1e-9

    # Pauta ilustrativa B (destino EUA, 5 grupos): 0.24, 0.22, 0.20, 0.18, 0.16
    shares_us = [0.24, 0.22, 0.20, 0.18, 0.16]
    hhi_us = hhi(shares_us)
    n_eff_us = 1.0 / hhi_us

    assert abs(hhi_us - 0.2040) < 1e-12
    assert abs(round(n_eff_us, 2) - 4.90) < 1e-9

    ratio_hhi = hhi_cn / hhi_us
    assert abs(round(ratio_hhi, 2) - 1.35) < 1e-9


def ex_24_04() -> None:
    """Valida o Exercício 4 (proof): elasticidade do saldo bilateral e condição de não deterioração manufatureira."""
    # Valores ilustrativos para verificar a identidade derivada:
    # B = p_p * q_p + p_m * q_m - M_0
    # Se p_p varia por delta_p (em fração), delta B / B = (X_prim / B) * delta_p
    x_prim = 90.0
    x_man = 10.0
    m_tot = 60.0
    b_0 = x_prim + x_man - m_tot  # 40.0
    leverage = x_prim / b_0       # 2.25

    assert abs(b_0 - 40.0) < 1e-12
    assert abs(leverage - 2.25) < 1e-12

    # Verificação com choque delta_p = -15% (-0.15)
    delta_p = -0.15
    delta_b = x_prim * delta_p
    delta_b_pct = (delta_b / b_0) * 100.0
    assert abs(delta_b - (-13.5)) < 1e-12
    assert abs(delta_b_pct - (-33.75)) < 1e-9
    assert abs(delta_b_pct - (leverage * delta_p * 100.0)) < 1e-9

    # Condição para não ampliar o déficit manufatureiro sob apreciação cambial real (delta_e < 0):
    # Se ganho de produtividade g_prod >= theta * |delta_e| (com theta = sensibilidade do custo unitário ao câmbio)
    # Exemplo numérico: apreciação real de 20% (|delta_e| = 0.20), repasse theta = 0.60 -> requer g_prod >= 12.0%
    theta = 0.60
    appreciation = 0.20
    req_prod_gain = theta * appreciation * 100.0
    assert abs(req_prod_gain - 12.0) < 1e-12


def main() -> None:
    ex_assimetria_comercial_brasil_china()
    ex_24_01()
    ex_24_02()
    ex_24_04()
    print("cap24_verify.py: todas as asserções passaram com sucesso.")


if __name__ == "__main__":
    main()
