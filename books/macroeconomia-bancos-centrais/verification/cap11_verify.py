"""Verificação computacional dos exemplos, demonstrações e exercícios do Capítulo 11.

Cobre precificação de títulos sem cupom, duração/sensibilidade preço-rendimento,
Teoria das Expectativas, taxas forward implícitas (exatas e aproximadas), prêmio a termo,
inversão da curva de juros, forward guidance (Odyssean vs. Delphic) e integração
com credibilidade (cap09) e taxa real neutra (cap10).
"""

import math
import numpy as np


def zcb_price(y, n, face=1.0):
    """Preço de título prefixado sem cupom com rendimento y (fração) e maturidade n."""
    return face / ((1.0 + y) ** n)


def zcb_yield(price, n, face=1.0):
    """Rendimento composto anual de título sem cupom dado preço, face e maturidade n."""
    return (face / price) ** (1.0 / n) - 1.0


def exact_forward_rate(y_k, k, y_k1):
    """Taxa forward implícita exata de 1 ano entre k e k+1."""
    return ((1.0 + y_k1) ** (k + 1)) / ((1.0 + y_k) ** k) - 1.0


def approx_forward_rate(y_k, k, y_k1):
    """Aproximação linear da taxa forward de 1 ano entre k e k+1."""
    return (k + 1) * y_k1 - k * y_k


def yield_from_path_exact(short_rates, tp=0.0):
    """Rendimento composto exato de n anos dado vetor de taxas curtas esperadas + tp."""
    n = len(short_rates)
    gross = 1.0
    for r in short_rates:
        gross *= (1.0 + r)
    return (gross ** (1.0 / n) - 1.0) + tp


def yield_from_path_linear(short_rates, tp=0.0):
    """Aproximação linear da Teoria das Expectativas + prêmio a termo."""
    return float(np.mean(short_rates)) + tp


def ex_11_1():
    """Exemplo 11.1: Preços sem cupom, rendimentos compostos e taxas forward numa curva invertida."""
    # Preços observados (face = 1.000): P1 = 909.09, P2 = 841.68, P3 = 793.83 (exatos a partir de 10%, 9%, 8%)
    y1, y2, y3 = 0.10, 0.09, 0.08
    p1 = zcb_price(y1, 1, 1000.0)
    p2 = zcb_price(y2, 2, 1000.0)
    p3 = zcb_price(y3, 3, 1000.0)

    assert math.isclose(p1, 909.090909090909, rel_tol=1e-12)
    assert math.isclose(p2, 841.67999326656, rel_tol=1e-12)
    assert math.isclose(p3, 793.8322410209123, rel_tol=1e-12)

    assert math.isclose(zcb_yield(p1, 1, 1000.0), 0.10, rel_tol=1e-12)
    assert math.isclose(zcb_yield(p2, 2, 1000.0), 0.09, rel_tol=1e-12)
    assert math.isclose(zcb_yield(p3, 3, 1000.0), 0.08, rel_tol=1e-12)

    # Taxas forward exatas
    f12_ex = exact_forward_rate(y1, 1, y2)
    f23_ex = exact_forward_rate(y2, 2, y3)
    assert math.isclose(f12_ex, (1.09 ** 2) / 1.10 - 1.0, rel_tol=1e-12)  # 0.080090909... (8.01%)
    assert math.isclose(f23_ex, (1.08 ** 3) / (1.09 ** 2) - 1.0, rel_tol=1e-12)  # 0.060274387... (6.03%)

    # Aproximações lineares
    f12_lin = approx_forward_rate(y1, 1, y2)
    f23_lin = approx_forward_rate(y2, 2, y3)
    assert math.isclose(f12_lin, 0.08, rel_tol=1e-12)
    assert math.isclose(f23_lin, 0.06, rel_tol=1e-12)


def ex_11_2():
    """Exemplo 11.2 (fading): Forward guidance Odyssean sobre o título de 4 anos."""
    path_before = [0.040, 0.045, 0.050, 0.055]
    path_after = [0.040, 0.040, 0.045, 0.050]
    tp4 = 0.005  # +0.50 p.p.

    y4_before_lin = yield_from_path_linear(path_before, tp4)
    y4_after_lin = yield_from_path_linear(path_after, tp4)
    assert math.isclose(y4_before_lin, 0.0525, rel_tol=1e-12)  # 4.75% + 0.50% = 5.25%
    assert math.isclose(y4_after_lin, 0.04875, rel_tol=1e-12)  # 4.375% + 0.50% = 4.875%

    y4_before_ex = yield_from_path_exact(path_before, tp4)
    y4_after_ex = yield_from_path_exact(path_after, tp4)
    # Queda de ~37.5 pb
    assert math.isclose(y4_before_ex, 0.052485083290063066, rel_tol=1e-12)
    assert math.isclose(y4_after_ex, 0.04874177715097871, rel_tol=1e-12)

    # Preço de um título de face 1.000 usando rendimentos lineares de referência (ou exatos):
    p4_before = zcb_price(y4_before_lin, 4, 1000.0)
    p4_after = zcb_price(y4_after_lin, 4, 1000.0)
    pct_gain = (p4_after - p4_before) / p4_before
    assert math.isclose(p4_before, 814.9136304234252, rel_tol=1e-12)
    assert math.isclose(p4_after, 826.6317930587317, rel_tol=1e-12)
    assert math.isclose(pct_gain, 0.014379637544187104, rel_tol=1e-12)  # +1.44%

    # Passo faded: credibilidade parcial de 50%
    # Trajetória esperada ponderada: [4.0%, 4.25%, 4.75%, 5.25%], média = 4.5625% + 0.50% = 5.0625%
    path_partial = [0.5 * a + 0.5 * b for a, b in zip(path_before, path_after)]
    y4_partial_lin = yield_from_path_linear(path_partial, tp4)
    assert math.isclose(y4_partial_lin, 0.050625, rel_tol=1e-12)
    assert math.isclose((y4_partial_lin - y4_before_lin) * 10000.0, -18.75, rel_tol=1e-12)


def ex_11_3_exercises():
    """Valida todos os 5 exercícios do Capítulo 11."""
    # Exercício 1 (warmup): títulos de 1, 2 e 5 anos a 8% -> choque paralelo para 9% (+100 pb)
    for n, expected_p0, expected_p1 in [
        (1, 1000.0 / 1.08, 1000.0 / 1.09),
        (2, 1000.0 / (1.08 ** 2), 1000.0 / (1.09 ** 2)),
        (5, 1000.0 / (1.08 ** 5), 1000.0 / (1.09 ** 5)),
    ]:
        p0 = zcb_price(0.08, n, 1000.0)
        p1 = zcb_price(0.09, n, 1000.0)
        assert math.isclose(p0, expected_p0, rel_tol=1e-12)
        assert math.isclose(p1, expected_p1, rel_tol=1e-12)

    pct_1 = (zcb_price(0.09, 1) - zcb_price(0.08, 1)) / zcb_price(0.08, 1)
    pct_2 = (zcb_price(0.09, 2) - zcb_price(0.08, 2)) / zcb_price(0.08, 2)
    pct_5 = (zcb_price(0.09, 5) - zcb_price(0.08, 5)) / zcb_price(0.08, 5)
    assert math.isclose(pct_1, 1.08 / 1.09 - 1.0, rel_tol=1e-12)          # -0.9174%
    assert math.isclose(pct_2, (1.08 / 1.09) ** 2 - 1.0, rel_tol=1e-12)   # -1.8264%
    assert math.isclose(pct_5, (1.08 / 1.09) ** 5 - 1.0, rel_tol=1e-12)   # -4.5042%
    # Aproximação via duração modificada: -n/(1+i)*Delta_i para n=5 -> -5/1.08 * 0.01 = -4.6296%
    assert math.isclose(-5.0 / 1.08 * 0.01, -0.0462962962962963, rel_tol=1e-12)

    # Exercício 2 (fading): curva i1 = 6.0%, i2 = 6.5%, i3 = 7.0%
    # Taxas forward exatas e aproximadas, e decomposição com tp2 = 0.25%, tp3 = 0.60%
    f12_ex = exact_forward_rate(0.06, 1, 0.065)
    f23_ex = exact_forward_rate(0.065, 2, 0.07)
    assert math.isclose(f12_ex, (1.065 ** 2) / 1.06 - 1.0, rel_tol=1e-12)  # 7.002358%
    assert math.isclose(f23_ex, (1.07 ** 3) / (1.065 ** 2) - 1.0, rel_tol=1e-12)  # 8.007053%
    assert math.isclose(approx_forward_rate(0.06, 1, 0.065), 0.07, rel_tol=1e-12)
    assert math.isclose(approx_forward_rate(0.065, 2, 0.07), 0.08, rel_tol=1e-12)
    # Decomposição sob aproximação linear com tp2 = 0.25% e tp3 = 0.60%:
    # i2 = 0.5*(i1 + E[i_t+1]) + tp2 -> 6.5 = 0.5*(6.0 + E[i_t+1]) + 0.25 -> E[i_t+1] = 6.50%
    e_i1 = 2.0 * (0.065 - 0.0025) - 0.06
    # i3 = (1/3)*(i1 + E[i_t+1] + E[i_t+2]) + tp3 -> 7.0 = (1/3)*(6.0 + 6.5 + E[i_t+2]) + 0.60 -> E[i_t+2] = 6.70%
    e_i2 = 3.0 * (0.070 - 0.0060) - 0.06 - e_i1
    assert math.isclose(e_i1, 0.065, rel_tol=1e-12)
    assert math.isclose(e_i2, 0.067, rel_tol=1e-12)

    # Exercício 3 (application): Spread 10a - 2a sob dois regimes de prêmio a termo
    # Expectativa de juros: 2 anos médios = 5.5%, 10 anos médios = 4.5% (expectativa de cortes de -1.0 p.p.)
    # Regime A: tp2 = 0.2%, tp10 = 1.4% -> i2 = 5.7%, i10 = 5.9% -> spread = +0.20 p.p. (NÃO inverte!)
    # Regime B: tp2 = 0.1%, tp10 = 0.3% -> i2 = 5.6%, i10 = 4.8% -> spread = -0.80 p.p. (INVERTE!)
    spread_a = (4.5 + 1.4) - (5.5 + 0.2)
    spread_b = (4.5 + 0.3) - (5.5 + 0.1)
    assert math.isclose(spread_a, 0.2, rel_tol=1e-12)
    assert math.isclose(spread_b, -0.8, rel_tol=1e-12)

    # Exercício 4 (proof): Erro de segunda ordem da aproximação log-linear ln(1+x) ~ x
    # Para i1 = 5%, i2 = 6% vs i1 = 15%, i2 = 16%
    f_low_ex = exact_forward_rate(0.05, 1, 0.06)
    f_low_lin = approx_forward_rate(0.05, 1, 0.06)
    err_low_bps = (f_low_ex - f_low_lin) * 10000.0  # +0.95 pb
    assert math.isclose(f_low_ex, (1.06 ** 2) / 1.05 - 1.0, rel_tol=1e-12)  # 7.0095238%
    assert math.isclose(err_low_bps, 0.9523809523809236, rel_tol=1e-10)

    f_hi_ex = exact_forward_rate(0.15, 1, 0.16)
    f_hi_lin = approx_forward_rate(0.15, 1, 0.16)
    err_hi_bps = (f_hi_ex - f_hi_lin) * 10000.0  # +0.87 pb
    # E para inclinação maior (i1 = 15%, i2 = 20%): erro = (1.20^2/1.15 - 1) - 0.25 = +0.2174% (+21.74 pb!)
    f_steep_ex = exact_forward_rate(0.15, 1, 0.20)
    f_steep_lin = approx_forward_rate(0.15, 1, 0.20)
    err_steep_bps = (f_steep_ex - f_steep_lin) * 10000.0
    assert math.isclose(f_hi_ex, (1.16 ** 2) / 1.15 - 1.0, rel_tol=1e-12)
    assert math.isclose(err_hi_bps, 0.8695652173913063, rel_tol=1e-10)
    assert math.isclose(err_steep_bps, ((1.20 ** 2) / 1.15 - 1.25) * 10000.0, rel_tol=1e-10)  # +21.74 pb
    # Verificar também o erro da aproximação de ln(1+x) vs x em 5% e 15%:
    assert math.isclose(0.05 - math.log(1.05), 0.001209835830567954, rel_tol=1e-12)
    assert math.isclose(0.15 - math.log(1.15), 0.010238057624841368, rel_tol=1e-12)

    # Exercício 5 (interleaved cap09/cap10/cap11):
    # Economia inicial crível: r* = 2.5%, pi* = 3.0%, tp10 = 0.7% -> i_LP = 5.5%, i10 = 6.2%
    # Perda de credibilidade (Barro-Gordon cap09): viés inflacionário +2.0 p.p. -> pi^D = 5.0%
    # Incerteza inflacionária eleva prêmio a termo em +0.8 p.p. -> tp10' = 1.5%
    # Mesmo se BC mantiver i_curto em 5.5% no ano 1, esperando-se normalização para i_LP' = 2.5 + 5.0 = 7.5% nos anos 2..10:
    # Média 10 anos = (5.5 + 9 * 7.5) / 10 = 7.30%
    # Novo i10 = 7.30% + 1.50% = 8.80% (+2.60 p.p. sobre os 6.20% iniciais!)
    i10_init = 2.5 + 3.0 + 0.7
    avg_short_new = (5.5 + 9.0 * 7.5) / 10.0
    i10_new = avg_short_new + 1.5
    assert math.isclose(i10_init, 6.2, rel_tol=1e-12)
    assert math.isclose(avg_short_new, 7.3, rel_tol=1e-12)
    assert math.isclose(i10_new, 8.8, rel_tol=1e-12)
    assert math.isclose(i10_new - i10_init, 2.6, rel_tol=1e-12)
    # Queda percentual no preço de um título zero-cupom de 10 anos:
    p10_init = zcb_price(0.062, 10, 1000.0)
    p10_new = zcb_price(0.088, 10, 1000.0)
    drop_pct = (p10_new - p10_init) / p10_init * 100.0
    assert math.isclose(p10_init, 547.9675395439101, rel_tol=1e-12)
    assert math.isclose(p10_new, 430.24025905793917, rel_tol=1e-12)
    assert math.isclose(drop_pct, -21.484352993602304, rel_tol=1e-12)


if __name__ == "__main__":
    ex_11_1()
    ex_11_2()
    ex_11_3_exercises()
    print("cap11_verify.py: todos os testes passaram com sucesso!")
