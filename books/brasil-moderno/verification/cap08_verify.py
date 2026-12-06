"""Verificacao computacional dos exemplos e exercicios do Capitulo 08.

Capitulo 08: PAEG (1964-1967): reforma fiscal, Banco Central, correcao monetaria e FGTS.
Compativel com Python 3.9+ e NumPy 2.0+.
"""

from typing import Dict, List
import math
import numpy as np


def paeg_avg_real_wage(
    w_bar_24: float,
    theta: float,
    pi_expected: float,
    pi_actual: float,
) -> float:
    """Calcula o salario real medio efetivo pela formula simplificada do PAEG.

    w_pico = w_bar_24 * (1 + theta) * (1 + 0.5 * pi_expected)
    w_medio = w_pico / (1 + 0.5 * pi_actual)
    """
    w_peak = w_bar_24 * (1.0 + theta) * (1.0 + 0.5 * pi_expected)
    return w_peak / (1.0 + 0.5 * pi_actual)


def paeg_peak_real_wage(w_bar_24: float, theta: float, pi_expected: float) -> float:
    """Calcula o salario real no pico do reajuste anual."""
    return w_bar_24 * (1.0 + theta) * (1.0 + 0.5 * pi_expected)


def ex_8_1() -> Dict[str, float]:
    """Exemplo 8.1: Compressao do salario real sob subestimacao do residuo inflacionario.

    Cenario sintetico calibrado a 1965-1966:
      - Salario real medio inicial (base dos 24 meses): w_bar = 100.0
      - Produtividade reconhecida: theta = 2.0% ao ano
      - Ano 1: pi_e = 25.0%, pi_efetiva = 45.0%
      - Ano 2: base atualizada para a media dos dois anos anteriores (100.0 e w_1),
               pi_e = 10.0%, pi_efetiva = 38.0%
    """
    w0 = 100.0
    theta = 0.02

    # Ano 1
    w1_peak = paeg_peak_real_wage(w0, theta, 0.25)
    w1_avg = paeg_avg_real_wage(w0, theta, 0.25, 0.45)
    loss_y1_pct = (w1_avg / w0 - 1.0) * 100.0

    # Ano 2: media real dos 24 meses anteriores = media de w0 (ano 0) e w1_avg (ano 1)
    w_bar_y2 = 0.5 * (w0 + w1_avg)
    w2_peak = paeg_peak_real_wage(w_bar_y2, theta, 0.10)
    w2_avg = paeg_avg_real_wage(w_bar_y2, theta, 0.10, 0.38)
    cum_loss_pct = (w2_avg / w0 - 1.0) * 100.0

    assert math.isclose(w1_peak, 114.75, abs_tol=1e-6)
    assert math.isclose(w1_avg, 93.6734693877551, abs_tol=1e-6)
    assert math.isclose(loss_y1_pct, -6.326530612244895, abs_tol=1e-6)
    assert math.isclose(w_bar_y2, 96.83673469387756, abs_tol=1e-6)
    assert math.isclose(w2_peak, 103.71214285714287, abs_tol=1e-6)
    assert math.isclose(w2_avg, 87.1530612244898, abs_tol=1e-6)
    assert math.isclose(cum_loss_pct, -12.846938775510203, abs_tol=1e-6)

    # Checagem de sanidade: se previsao fosse exata (pi_e == pi_actual), w1_avg = w0 * (1 + theta)
    w1_exact_forecast = paeg_avg_real_wage(w0, theta, 0.45, 0.45)
    assert math.isclose(w1_exact_forecast, 102.0, abs_tol=1e-9)

    return {
        "w1_peak": round(w1_peak, 2),
        "w1_avg": round(w1_avg, 2),
        "loss_y1_pct": round(loss_y1_pct, 2),
        "w_bar_y2": round(w_bar_y2, 2),
        "w2_peak": round(w2_peak, 2),
        "w2_avg": round(w2_avg, 2),
        "cum_loss_pct": round(cum_loss_pct, 2),
    }


def chk_8_1() -> Dict[str, float]:
    """Checkpoint 1: Residuo subestimado (pi_e = 15%, pi = 35%) com produtividade theta = 3%."""
    w_avg = paeg_avg_real_wage(100.0, 0.03, 0.15, 0.35)
    loss_pct = w_avg - 100.0
    assert math.isclose(w_avg, 94.23404255319149, abs_tol=1e-6)
    return {
        "w_avg": round(w_avg, 2),
        "loss_pct": round(loss_pct, 2),
    }


def ex_8_2_warmup() -> Dict[str, float]:
    """Exercicio 1 (warmup): Aplicacao direta da formula salarial (theta = 0, pi_e = 20%, pi = 40%)."""
    w_peak = paeg_peak_real_wage(100.0, 0.0, 0.20)
    w_avg = paeg_avg_real_wage(100.0, 0.0, 0.20, 0.40)
    loss_pct = (w_avg / 100.0 - 1.0) * 100.0

    assert math.isclose(w_peak, 110.0, abs_tol=1e-9)
    assert math.isclose(w_avg, 91.66666666666667, abs_tol=1e-6)
    assert math.isclose(loss_pct, -8.333333333333332, abs_tol=1e-6)

    return {
        "w_peak": round(w_peak, 2),
        "w_avg": round(w_avg, 2),
        "loss_pct": round(loss_pct, 2),
    }


def ex_8_3_fading() -> Dict[str, float]:
    """Exercicio 2 (fading): Imposto cumulativo em cascata (IVC) vs. valor adicionado (ICM).

    Cadeia produtiva sintetica em 3 etapas com valor adicionado liquido de impostos:
      Etapa 1 (materia-prima): VA1 = 100
      Etapa 2 (industria): VA2 = 100
      Etapa 3 (varejo): VA3 = 100
      Valor adicionado total sem impostos = 300.

    Regime A (IVC em cascata a aliquota nominal tau_c = 6% sobre o faturamento bruto de cada etapa):
      - Etapa 1: venda = 100 -> imposto = 6.00; preco repassado = 106.00
      - Etapa 2: base = 106.00 + 100 = 206.00 -> imposto = 12.36; preco repassado = 218.36
      - Etapa 3: base = 218.36 + 100 = 318.36 -> imposto = 19.1016; preco final = 337.4616
      - Imposto total = 37.4616; carga efetiva sobre o valor adicionado (300) = 12.49% (> 6%!)

    Regime B (ICM nao cumulativo a aliquota de 12.5% sobre o valor adicionado de cada etapa):
      - Etapa 1: 12.5% de 100 = 12.50
      - Etapa 2: 12.5% de 100 = 12.50
      - Etapa 3: 12.5% de 100 = 12.50
      - Imposto total = 37.50; carga efetiva = 12.50%, independente do numero de etapas!
    """
    vas = [100.0, 100.0, 100.0]
    tau_ivc = 0.06
    price = 0.0
    ivc_taxes: List[float] = []
    for va in vas:
        base = price + va
        tax = base * tau_ivc
        ivc_taxes.append(tax)
        price = base + tax

    ivc_total_tax = float(np.sum(ivc_taxes))
    va_total = float(np.sum(vas))
    ivc_eff_rate_pct = (ivc_total_tax / va_total) * 100.0

    tau_icm = 0.125
    icm_taxes = [va * tau_icm for va in vas]
    icm_total_tax = float(np.sum(icm_taxes))
    icm_eff_rate_pct = (icm_total_tax / va_total) * 100.0

    # Se a firma verticalizar (1 unica etapa com VA = 300):
    ivc_vertical_tax = va_total * tau_ivc
    icm_vertical_tax = va_total * tau_icm

    assert math.isclose(ivc_taxes[0], 6.0, abs_tol=1e-6)
    assert math.isclose(ivc_taxes[1], 12.36, abs_tol=1e-6)
    assert math.isclose(ivc_taxes[2], 19.1016, abs_tol=1e-6)
    assert math.isclose(ivc_total_tax, 37.4616, abs_tol=1e-6)
    assert math.isclose(price, 337.4616, abs_tol=1e-6)
    assert math.isclose(ivc_eff_rate_pct, 12.4872, abs_tol=1e-6)
    assert math.isclose(icm_total_tax, 37.50, abs_tol=1e-6)
    assert math.isclose(icm_eff_rate_pct, 12.50, abs_tol=1e-6)
    assert math.isclose(ivc_vertical_tax, 18.0, abs_tol=1e-6)
    assert math.isclose(icm_vertical_tax, 37.50, abs_tol=1e-6)

    return {
        "ivc_t1": round(ivc_taxes[0], 2),
        "ivc_t2": round(ivc_taxes[1], 2),
        "ivc_t3": round(ivc_taxes[2], 2),
        "ivc_total": round(ivc_total_tax, 2),
        "ivc_eff_pct": round(ivc_eff_rate_pct, 2),
        "icm_total": round(icm_total_tax, 2),
        "icm_eff_pct": round(icm_eff_rate_pct, 2),
        "ivc_vertical": round(ivc_vertical_tax, 2),
    }


def ex_8_4_proof() -> Dict[str, float]:
    """Exercicio 3 (proof): Produtividade minima theta_min para evitar queda do salario real medio.

    Condicao: (1 + theta) * (1 + 0.5 * pi_e) / (1 + 0.5 * pi) >= 1
    => theta_min = (1 + 0.5 * pi) / (1 + 0.5 * pi_e) - 1 = (pi - pi_e) / (2 + pi_e)
    """
    pi_e = 0.15
    pi_actual = 0.35
    theta_min = (pi_actual - pi_e) / (2.0 + pi_e)
    w_check = paeg_avg_real_wage(100.0, theta_min, pi_e, pi_actual)

    assert math.isclose(theta_min, 0.20 / 2.15, abs_tol=1e-9)
    assert math.isclose(theta_min * 100.0, 9.30232558139535, abs_tol=1e-6)
    assert math.isclose(w_check, 100.0, abs_tol=1e-9)

    return {
        "theta_min_pct": round(theta_min * 100.0, 2),
        "w_check": round(w_check, 2),
    }


def ex_8_5_interleaved() -> Dict[str, float]:
    """Exercicio 5 (interleaved com cap07): Imposto inflacionario antes e depois da ORTN + reforma fiscal.

    Antes do PAEG (cap07): deficit de 4.0% do PIB financiado integralmente por emissao monetaria
    com m = 8.5% do PIB => pi_antes/(1 + pi_antes) = 4.0 / 8.5 => pi_antes = 4.0 / 4.5 = 88.89%.
    Com o PAEG: reforma tributaria reduz o deficit para 2.2% do PIB e a colocacao de ORTN
    financia 1.2% do PIB sem emissao, restando apenas 1.0% do PIB de financiamento monetario;
    com a desinflacao, a base monetaria real m recupera-se para 9.5% do PIB.
    Logo pi_depois/(1 + pi_depois) = 1.0 / 9.5 => pi_depois = 1.0 / 8.5 = 11.76%.
    """
    d_before = 4.0
    m_before = 8.5
    ratio_before = d_before / m_before
    pi_before = ratio_before / (1.0 - ratio_before)

    d_after_total = 2.2
    ortn_financing = 1.2
    d_after_mon = d_after_total - ortn_financing
    m_after = 9.5
    ratio_after = d_after_mon / m_after
    pi_after = ratio_after / (1.0 - ratio_after)

    assert math.isclose(pi_before * 100.0, 88.88888888888889, abs_tol=1e-6)
    assert math.isclose(d_after_mon, 1.0, abs_tol=1e-9)
    assert math.isclose(pi_after * 100.0, 11.76470588235294, abs_tol=1e-6)

    return {
        "pi_before_pct": round(pi_before * 100.0, 2),
        "d_after_mon_pct_gdp": round(d_after_mon, 2),
        "pi_after_pct": round(pi_after * 100.0, 2),
    }


def main() -> None:
    r1 = ex_8_1()
    rc = chk_8_1()
    r2 = ex_8_2_warmup()
    r3 = ex_8_3_fading()
    r4 = ex_8_4_proof()
    r5 = ex_8_5_interleaved()

    print("cap08_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO")
    print("  ex_8_1:", r1)
    print("  chk_8_1:", rc)
    print("  ex_8_2_warmup:", r2)
    print("  ex_8_3_fading:", r3)
    print("  ex_8_4_proof:", r4)
    print("  ex_8_5_interleaved:", r5)


if __name__ == "__main__":
    main()
