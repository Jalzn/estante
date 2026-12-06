"""Verificação computacional dos cálculos do Capítulo 13 (cap13.yaml).

Compatível com Python 3.9+ e NumPy 2.0+.
Valida o modelo de salário real médio sob inflação inercial (dente-de-serra),
a série oficial do IPCA (IBGE) no gráfico de megainflação e os exercícios
sobre congelamentos, abonos e perda inflacionária sem acesso ao overnight.
"""

from typing import Dict, List
import numpy as np


def mean_real_wage_ratio(pi: float, periods: int) -> float:
    """Calcula w_bar / w_0 = (1/T) * sum_{k=0}^{T-1} (1 + pi)^{-k}."""
    ks = np.arange(periods, dtype=float)
    ratio_sum = float(np.mean((1.0 + pi) ** (-ks)))
    # Verifica identidade algébrica da progressão geométrica
    if pi > 0.0:
        q = 1.0 / (1.0 + pi)
        ratio_closed = (1.0 - q ** periods) / (periods * (1.0 - q))
        assert np.isclose(ratio_sum, ratio_closed, rtol=1e-12)
    return ratio_sum


def verify_chart_ipca() -> Dict[str, float]:
    """Confere consistência básica da série oficial IBGE (IPCA anual %)."""
    labels: List[str] = ["1986", "1989", "1990", "1993", "1994", "1995", "1996"]
    values: List[float] = [79.66, 1972.91, 1620.97, 2477.15, 916.43, 22.41, 9.56]
    assert len(labels) == len(values) == 7

    # Taxa mensal equivalente média em 1993 (pico de 2.477,15% a.a.)
    fator_1993 = 1.0 + 2477.15 / 100.0
    pi_mensal_equiv_1993 = 100.0 * (fator_1993 ** (1.0 / 12.0) - 1.0)
    # Razão de queda entre 1993 e 1996
    razao_1993_1996 = 2477.15 / 9.56

    assert np.isclose(pi_mensal_equiv_1993, 31.097671, rtol=1e-5)
    assert np.isclose(razao_1993_1996, 259.116109, rtol=1e-5)

    return {
        "pico_ipca_1993": 2477.15,
        "pi_mensal_equiv_1993": pi_mensal_equiv_1993,
        "razao_1993_1996": razao_1993_1996,
    }


def ex_13_1() -> Dict[str, float]:
    """Exemplo trabalhado 13.1: Dente-de-serra (pi = 10% a.m., T = 6 e T = 3) e abono de 8%."""
    pi = 0.10
    w_months_6 = [(1.0 + pi) ** (-k) for k in range(6)]
    w_min_6 = w_months_6[-1]
    w_bar_6 = mean_real_wage_ratio(pi, 6)

    # Encurtamento para reajuste trimestral (T = 3) sob mesma inflação mensal
    w_bar_3 = mean_real_wage_ratio(pi, 3)
    ganho_encurtamento_pct = 100.0 * (w_bar_3 / w_bar_6 - 1.0)

    # Passo faded: conversão pela média (T = 6) com abono de 8% (regra do Plano Cruzado)
    abono = 0.08
    w_cruzado = w_bar_6 * (1.0 + abono)
    dif_vs_pico_pct = 100.0 * (w_cruzado - 1.0)

    assert np.isclose(w_months_6[0], 1.000000, atol=1e-6)
    assert np.isclose(w_months_6[1], 0.909091, atol=1e-6)
    assert np.isclose(w_months_6[2], 0.826446, atol=1e-6)
    assert np.isclose(w_months_6[3], 0.751315, atol=1e-6)
    assert np.isclose(w_months_6[4], 0.683013, atol=1e-6)
    assert np.isclose(w_min_6, 0.620921, atol=1e-6)
    assert np.isclose(w_bar_6, 0.7984644621, rtol=1e-6)
    assert np.isclose(w_bar_3, 0.9118457300, rtol=1e-6)
    assert np.isclose(ganho_encurtamento_pct, 14.199913, rtol=1e-5)
    assert np.isclose(w_cruzado, 0.8623416191, rtol=1e-6)
    assert np.isclose(dif_vs_pico_pct, -13.765838, rtol=1e-5)

    return {
        "w_min_6_pct": 100.0 * w_min_6,
        "w_bar_6_pct": 100.0 * w_bar_6,
        "w_bar_3_pct": 100.0 * w_bar_3,
        "ganho_encurtamento_pct": ganho_encurtamento_pct,
        "w_cruzado_pct": 100.0 * w_cruzado,
        "dif_vs_pico_pct": dif_vs_pico_pct,
    }


def ex_13_2() -> Dict[str, float]:
    """Exercício 1 (warmup): Inflação mensal composta (25% a.m.) e erosão no ciclo trimestral."""
    pi = 0.25
    anual_pct = 100.0 * ((1.0 + pi) ** 12 - 1.0)
    vale_3 = (1.0 + pi) ** (-2)  # mês k=2 (3º mês do trimestre)
    media_3 = mean_real_wage_ratio(pi, 3)

    assert np.isclose(anual_pct, 1355.19152284, rtol=1e-6)
    assert np.isclose(vale_3, 0.64)
    assert np.isclose(media_3, 0.8133333333, rtol=1e-6)

    return {
        "anual_pct": anual_pct,
        "vale_3_pct": 100.0 * vale_3,
        "media_3_pct": 100.0 * media_3,
    }


def ex_13_3() -> Dict[str, float]:
    """Exercício 2 (fading): Salário real médio a 15% a.m. (T = 6) e impacto do abono de 8%."""
    pi = 0.15
    w_min_6 = (1.0 + pi) ** (-5)
    w_bar_6 = mean_real_wage_ratio(pi, 6)
    w_com_abono = w_bar_6 * 1.08
    excesso_massa_salarial_pct = 100.0 * (w_com_abono / w_bar_6 - 1.0)
    # Diferença em pontos percentuais do pico inicial (w_0 = 100)
    ganho_pp_pico = 100.0 * (w_com_abono - w_bar_6)

    assert np.isclose(w_min_6, 0.4971767353, rtol=1e-6)
    assert np.isclose(w_bar_6, 0.7253591480, rtol=1e-6)
    assert np.isclose(w_com_abono, 0.7833878798, rtol=1e-6)
    assert np.isclose(excesso_massa_salarial_pct, 8.0)
    assert np.isclose(ganho_pp_pico, 5.802873, rtol=1e-5)

    return {
        "w_min_6_pct": 100.0 * w_min_6,
        "w_bar_6_pct": 100.0 * w_bar_6,
        "w_com_abono_pct": 100.0 * w_com_abono,
        "ganho_pp_pico": ganho_pp_pico,
    }


def ex_13_4() -> Dict[str, float]:
    """Exercício 3 (proof): Checagem numérica da monotonicidade em pi e em T."""
    pis = [0.05, 0.10, 0.20, 0.30]
    ts = [1, 3, 6, 12]
    # Decrescente em pi para T fixo = 6
    vals_pi = [mean_real_wage_ratio(p, 6) for p in pis]
    assert all(vals_pi[i] > vals_pi[i + 1] for i in range(len(vals_pi) - 1))

    # Decrescente em T para pi fixo = 0,10
    vals_t = [mean_real_wage_ratio(0.10, t) for t in ts]
    assert all(vals_t[i] > vals_t[i + 1] for i in range(len(vals_t) - 1))

    # Limite quando pi -> 0 é 1
    assert np.isclose(mean_real_wage_ratio(1e-9, 6), 1.0, atol=1e-7)

    return {
        "w_bar_pi10_T1": vals_t[0],
        "w_bar_pi10_T6": vals_t[2],
        "w_bar_pi10_T12": vals_t[3],
        "w_bar_pi30_T6": vals_pi[-1],
    }


def ex_13_5() -> Dict[str, float]:
    """Exercício 5 (interleaved cap08 + cap11 + cap13): Imposto inflacionário sem acesso ao overnight (1989)."""
    # IPCA oficial de 1989: 1.972,91% a.a.
    ipca_1989 = 1972.91 / 100.0
    fator_anual = 1.0 + ipca_1989
    pi_mensal_equiv = fator_anual ** (1.0 / 12.0) - 1.0

    # Trabalhador A mantém R$ 100 equivalentes em papel-moeda por 1 mês (sem overnight)
    poder_compra_apos_1m = 100.0 / (1.0 + pi_mensal_equiv)
    perda_1m_pct = 100.0 - poder_compra_apos_1m

    # Se mantiver o mesmo valor nominal sem correção por 12 meses (1989 completo)
    poder_compra_apos_12m = 100.0 / fator_anual
    perda_12m_pct = 100.0 - poder_compra_apos_12m

    # Agente B aplica no overnight indexado (juro real = 0%): preserva 100,00% do poder de compra
    preservacao_b_pct = 100.0

    assert np.isclose(fator_anual, 20.7291)
    assert np.isclose(pi_mensal_equiv * 100.0, 28.740454, rtol=1e-5)
    assert np.isclose(poder_compra_apos_1m, 77.675662, rtol=1e-5)
    assert np.isclose(perda_1m_pct, 22.324338, rtol=1e-5)
    assert np.isclose(poder_compra_apos_12m, 4.824136, rtol=1e-5)
    assert np.isclose(perda_12m_pct, 95.175864, rtol=1e-5)

    return {
        "pi_mensal_equiv_pct": 100.0 * pi_mensal_equiv,
        "poder_compra_apos_1m": poder_compra_apos_1m,
        "perda_1m_pct": perda_1m_pct,
        "poder_compra_apos_12m": poder_compra_apos_12m,
        "perda_12m_pct": perda_12m_pct,
        "preservacao_b_pct": preservacao_b_pct,
    }


def main() -> None:
    rc = verify_chart_ipca()
    r1 = ex_13_1()
    r2 = ex_13_2()
    r3 = ex_13_3()
    r4 = ex_13_4()
    r5 = ex_13_5()
    print("[cap13_verify] OK - chart:", {k: round(v, 4) for k, v in rc.items()})
    print("[cap13_verify] OK - ex_13_1:", {k: round(v, 4) for k, v in r1.items()})
    print("[cap13_verify] OK - ex_13_2:", {k: round(v, 4) for k, v in r2.items()})
    print("[cap13_verify] OK - ex_13_3:", {k: round(v, 4) for k, v in r3.items()})
    print("[cap13_verify] OK - ex_13_4:", {k: round(v, 4) for k, v in r4.items()})
    print("[cap13_verify] OK - ex_13_5:", {k: round(v, 4) for k, v in r5.items()})


if __name__ == "__main__":
    main()
