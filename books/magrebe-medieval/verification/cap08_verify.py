#!/usr/bin/env python3
"""Verificacao computacional do Capitulo 08 (magrebe-medieval).

Valida integralmente os calculos de gestao de risco maritimo na rede da Geniza
do Cairo (diversificacao em k navios, retorno esperado, desvio-padrao, risco
invernal e divisao contratual qirad) usados em exemplos trabalhados, tabelas,
laboratorio interativo e exercicios do cap08.yaml.

Compatibilidade: Python 3.9+ (sem union types X | Y).
"""

import math
from typing import Dict, List, Tuple


def ruin_probability(p_loss: float, k_ships: int) -> float:
    """Probabilidade de perda total sob sinistros independentes: p^k."""
    return p_loss ** k_ships


def any_loss_probability(p_loss: float, k_ships: int) -> float:
    """Probabilidade de perder ao menos um navio: 1 - (1 - p)^k."""
    return 1.0 - ((1.0 - p_loss) ** k_ships)


def expected_revenue_and_std(
    capital: float, margin: float, p_loss: float, k_ships: int
) -> Tuple[float, float, float]:
    """Retorna (receita esperada, lucro esperado, desvio-padrao da receita).

    Cada um dos k navios carrega C/k e gera (1 + margin) * (C / k) se chegar
    intacto (probabilidade 1 - p_loss), ou 0 em caso de perda.
    """
    gross_multiplier = 1.0 + margin
    expected_rev = gross_multiplier * capital * (1.0 - p_loss)
    expected_profit = expected_rev - capital
    std_rev = gross_multiplier * capital * math.sqrt(p_loss * (1.0 - p_loss) / k_ships)
    return expected_rev, expected_profit, std_rev


def qirad_split(
    capital: float,
    gross_revenue: float,
    investor_share: float = 2.0 / 3.0,
) -> Tuple[float, float, float]:
    """Calcula a reparticao contratual de um qirad (comenda).

    Regra juridica classica: se houver lucro liquido (receita > capital),
    divide-se conforme a proporcao acordada; se houver prejuizo fortuito,
    a perda financeira recai sobre o investidor e o agente recebe 0.
    Retorna (lucro_liquido, retorno_liquido_investidor, ganho_agente).
    """
    net_profit = gross_revenue - capital
    if net_profit > 0.0:
        inv_gain = net_profit * investor_share
        agent_gain = net_profit * (1.0 - investor_share)
        return net_profit, inv_gain, agent_gain
    return net_profit, net_profit, 0.0


def verify_ship_diversification() -> Dict[int, Tuple[float, float, float]]:
    """Verifica a tabela de diversificacao para p = 12%, C = 900 dinares, m = 25%."""
    capital = 900.0
    margin = 0.25
    p_summer = 0.12
    results = {}  # type: Dict[int, Tuple[float, float, float]]

    for k in range(1, 6):
        p_ruin = ruin_probability(p_summer, k)
        p_any = any_loss_probability(p_summer, k)
        exp_rev, exp_profit, std_rev = expected_revenue_and_std(
            capital, margin, p_summer, k
        )
        assert math.isclose(exp_rev, 990.0, rel_tol=1e-9), "Receita esperada deve ser 990"
        assert math.isclose(exp_profit, 90.0, rel_tol=1e-9), "Lucro esperado deve ser 90"
        results[k] = (p_ruin, p_any, std_rev)

    # Checagens especificas citadas no texto e no contrato do lab (k=1 vs k=3)
    assert math.isclose(results[1][0] * 100.0, 12.0, abs_tol=1e-9)
    assert math.isclose(results[2][0] * 100.0, 1.44, abs_tol=1e-9)
    assert math.isclose(results[3][0] * 100.0, 0.1728, abs_tol=1e-9)
    assert math.isclose(results[4][0] * 100.0, 0.020736, abs_tol=1e-9)
    assert math.isclose(results[5][0] * 100.0, 0.00248832, abs_tol=1e-9)

    # Fator de reducao da probabilidade de ruina de k=1 para k=3: 1 / 0.12^2 = 69.444...
    reduction_factor = results[1][0] / results[3][0]
    assert math.isclose(reduction_factor, 1.0 / (0.12 ** 2), rel_tol=1e-9)
    assert round(reduction_factor, 1) == 69.4

    # Desvio-padrao em k=1 e k=3
    assert math.isclose(results[1][2], 1125.0 * math.sqrt(0.12 * 0.88), rel_tol=1e-12)
    assert math.isclose(results[3][2], results[1][2] / math.sqrt(3.0), rel_tol=1e-12)
    assert round(results[1][2], 2) == 365.58
    assert round(results[3][2], 2) == 211.07
    std_reduction_pct = (1.0 - results[3][2] / results[1][2]) * 100.0
    assert math.isclose(std_reduction_pct, (1.0 - 1.0 / math.sqrt(3.0)) * 100.0, rel_tol=1e-9)
    assert round(std_reduction_pct, 1) == 42.3

    # Probabilidade de perder ao menos 1 navio em k=3: 1 - 0.88^3 = 31.8528%
    assert math.isclose(results[3][1] * 100.0, 31.8528, abs_tol=1e-9)
    return results


def ex_8_1() -> None:
    """Valida o Exemplo Trabalhado 8.1 (remessa de 900 dinares em 3 navios e qirad)."""
    capital = 900.0
    margin = 0.25
    p_loss = 0.12
    k = 3

    # Passo 1: Fracionamento
    per_ship = capital / k
    assert math.isclose(per_ship, 300.0, rel_tol=1e-9)

    # Passo 2: Probabilidade de ruina total e de perda parcial
    p_ruin_1 = ruin_probability(p_loss, 1)
    p_ruin_3 = ruin_probability(p_loss, k)
    p_all_safe = (1.0 - p_loss) ** k
    p_any_loss = 1.0 - p_all_safe
    assert math.isclose(p_ruin_1, 0.12, abs_tol=1e-12)
    assert math.isclose(p_ruin_3, 0.001728, abs_tol=1e-12)
    assert math.isclose(p_all_safe, 0.681472, abs_tol=1e-12)
    assert math.isclose(p_any_loss, 0.318528, abs_tol=1e-12)

    # Passo 3: Valor esperado e desvio-padrao
    exp_rev, exp_profit, std_rev = expected_revenue_and_std(capital, margin, p_loss, k)
    assert math.isclose(exp_rev, 990.0, abs_tol=1e-9)
    assert math.isclose(exp_profit, 90.0, abs_tol=1e-9)
    assert math.isclose(exp_profit / capital * 100.0, 10.0, abs_tol=1e-9)
    assert round(std_rev, 2) == 211.07

    # Passo 4 (faded): Cenario qirad 2/3-1/3 se chegam 3/3 navios vs 2/3 navios
    rev_3 = 1.25 * 900.0
    net_3, inv_3, ag_3 = qirad_split(capital, rev_3, 2.0 / 3.0)
    assert math.isclose(rev_3, 1125.0, abs_tol=1e-9)
    assert math.isclose(net_3, 225.0, abs_tol=1e-9)
    assert math.isclose(inv_3, 150.0, abs_tol=1e-9)
    assert math.isclose(ag_3, 75.0, abs_tol=1e-9)

    rev_2 = 1.25 * 600.0
    net_2, inv_2, ag_2 = qirad_split(capital, rev_2, 2.0 / 3.0)
    assert math.isclose(rev_2, 750.0, abs_tol=1e-9)
    assert math.isclose(net_2, -150.0, abs_tol=1e-9)
    assert math.isclose(inv_2, -150.0, abs_tol=1e-9)
    assert math.isclose(ag_2, 0.0, abs_tol=1e-9)


def ex_8_exercise_1_warmup() -> None:
    """Valida Exercicio 1 (warmup): p = 15%, k = 1 vs k = 2 vs k = 4."""
    p = 0.15
    assert math.isclose(ruin_probability(p, 1) * 100.0, 15.0, abs_tol=1e-9)
    assert math.isclose(ruin_probability(p, 2) * 100.0, 2.25, abs_tol=1e-9)
    assert math.isclose(ruin_probability(p, 4) * 100.0, 0.050625, abs_tol=1e-9)
    # Com C = 600 dinares, margem = 20%: E[R] = 1.20 * 600 * 0.85 = 612 dinares (+12 dinares, +2.0%)
    exp_rev, exp_profit, std_1 = expected_revenue_and_std(600.0, 0.20, p, 1)
    _, _, std_4 = expected_revenue_and_std(600.0, 0.20, p, 4)
    assert math.isclose(exp_rev, 612.0, abs_tol=1e-9)
    assert math.isclose(exp_profit, 12.0, abs_tol=1e-9)
    assert math.isclose(std_4, std_1 / 2.0, rel_tol=1e-9)


def ex_8_exercise_2_fading() -> None:
    """Valida Exercicio 2 (fading): risco invernal (mare clausum) p = 28%, C = 900, m = 25%."""
    capital = 900.0
    margin = 0.25
    p_winter = 0.28
    k = 3

    p_ruin = ruin_probability(p_winter, k)
    exp_rev, exp_profit, std_rev = expected_revenue_and_std(
        capital, margin, p_winter, k
    )
    assert math.isclose(p_ruin * 100.0, 2.1952, abs_tol=1e-9)
    assert math.isclose(exp_rev, 810.0, abs_tol=1e-9)
    assert math.isclose(exp_profit, -90.0, abs_tol=1e-9)
    assert math.isclose(exp_profit / capital * 100.0, -10.0, abs_tol=1e-9)
    # Limiar critico p* onde lucro esperado = 0: (1 + m)(1 - p*) = 1 => p* = m / (1 + m) = 0.20
    p_break_even = margin / (1.0 + margin)
    assert math.isclose(p_break_even, 0.20, abs_tol=1e-12)
    assert math.isclose(std_rev, 1125.0 * math.sqrt(0.28 * 0.72 / 3.0), rel_tol=1e-12)
    assert round(std_rev, 2) == 291.63


def verify_timeline_durations() -> None:
    """Valida intervalos cronologicos historicos citados no cap08."""
    # Partida fatimida (973) -> Cisao hamadida (1014-1015) -> Fundacao de Bugia (1067)
    assert 1014 - 973 == 41
    assert 1067 - 1007 == 60  # Qal'at Bani Hammad (1007) -> transferencia para Bugia (1067)
    # Reinado de Buluggin ibn Ziri (972/973-984), al-Mansur (984-996), Badis (996-1016)
    assert 984 - 973 == 11
    assert 996 - 984 == 12
    assert 1016 - 996 == 20


def main() -> None:
    results = verify_ship_diversification()
    ex_8_1()
    ex_8_exercise_1_warmup()
    ex_8_exercise_2_fading()
    verify_timeline_durations()

    print("cap08_verify.py: TODAS AS ASSERCOES PASSARAM COM SUCESSO.")
    print("Tabela de diversificacao (C=900 dinares, m=25%, p=12%):")
    for k in sorted(results.keys()):
        p_ruin, p_any, std_rev = results[k]
        print(
            "  k={k}: P(ruina)={ruin:.4f}% | P(alguma perda)={any_l:.2f}% | sigma={std:.2f} dinares".format(
                k=k, ruin=p_ruin * 100.0, any_l=p_any * 100.0, std=std_rev
            )
        )


if __name__ == "__main__":
    main()
