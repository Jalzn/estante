"""Verificação computacional dos cálculos do Capítulo 04 (cap04.yaml).

Compatível com Python 3.9+ e NumPy 2.0+.
Valida o modelo macroeconômico estilizado de defesa da renda (Celso Furtado),
preços relativos de bens importados, efeito do financiamento tributário vs.
creditício e a condição algébrica de compensação do choque externo.
"""

from typing import Dict
import numpy as np


def ex_4_1() -> Dict[str, float]:
    """Exemplo trabalhado 4.1: defesa da renda, multiplicador e preços relativos."""
    a0 = 20.0
    g0 = 10.0
    x0 = 20.0
    c = 0.80
    m0 = 0.30

    k0 = 1.0 / (1.0 - c + m0)
    y0 = k0 * (a0 + g0 + x0)
    imp0 = m0 * y0
    prod_interna_0 = y0 - x0

    assert np.isclose(k0, 2.00)
    assert np.isclose(y0, 100.00)
    assert np.isclose(imp0, 30.00)
    assert np.isclose(prod_interna_0, 80.00)

    # Choque externo sem defesa da renda: queda de 50% nas exportações
    x1 = 10.0
    y1_sem = k0 * (a0 + g0 + x1)
    queda_y_sem_pct = 100.0 * (y1_sem - y0) / y0

    assert np.isclose(y1_sem, 80.00)
    assert np.isclose(queda_y_sem_pct, -20.00)

    # Preço relativo dos importados sob desvalorização cambial de 50%,
    # queda de 10% no preço externo e inflação doméstica de 5%
    ratio_e = 1.50
    ratio_p_ext = 0.90
    ratio_p_dom = 1.05
    ratio_p_rel = (ratio_e * ratio_p_ext) / ratio_p_dom
    var_p_rel_pct = 100.0 * (ratio_p_rel - 1.0)

    assert np.isclose(ratio_p_rel, 9.0 / 7.0, atol=1e-9)
    assert np.isclose(var_p_rel_pct, 28.57142857, atol=1e-6)

    # Passo faded: defesa da renda (Delta G = +4) + compressão de m0=0.30 para m1=0.24
    g1 = 14.0
    m1 = 0.24
    k1 = 1.0 / (1.0 - c + m1)
    y1_def = k1 * (a0 + g1 + x1)
    imp1 = m1 * y1_def
    prod_interna_1 = y1_def - x1
    var_prod_interna_pct = 100.0 * (prod_interna_1 - prod_interna_0) / prod_interna_0
    var_imp_pct = 100.0 * (imp1 - imp0) / imp0

    assert np.isclose(k1, 25.0 / 11.0, atol=1e-9)
    assert np.isclose(y1_def, 100.00, atol=1e-9)
    assert np.isclose(imp1, 24.00, atol=1e-9)
    assert np.isclose(prod_interna_1, 90.00, atol=1e-9)
    assert np.isclose(var_prod_interna_pct, 12.50, atol=1e-9)
    assert np.isclose(var_imp_pct, -20.00, atol=1e-9)

    return {
        "k0": k0,
        "y0": y0,
        "y1_sem": y1_sem,
        "ratio_p_rel": ratio_p_rel,
        "var_p_rel_pct": var_p_rel_pct,
        "k1": k1,
        "y1_def": y1_def,
        "imp1": imp1,
        "prod_interna_1": prod_interna_1,
        "var_prod_interna_pct": var_prod_interna_pct,
    }


def ex_4_2() -> Dict[str, float]:
    """Exercício 1 (warmup): variação do preço relativo de bens importados."""
    # Cenário A: desvalorização cambial de 60%, preços externos -15%, preços domésticos +12%
    ratio_a = (1.60 * 0.85) / 1.12
    var_a_pct = 100.0 * (ratio_a - 1.0)

    # Cenário B: desvalorização de 60%, mas inflação doméstica de 45% (erosão da proteção)
    ratio_b = (1.60 * 0.85) / 1.45
    var_b_pct = 100.0 * (ratio_b - 1.0)

    assert np.isclose(ratio_a, 1.36 / 1.12, atol=1e-9)
    assert np.isclose(var_a_pct, 21.42857143, atol=1e-5)
    assert np.isclose(ratio_b, 1.36 / 1.45, atol=1e-9)
    assert np.isclose(var_b_pct, -6.20689655, atol=1e-5)

    return {
        "ratio_a": ratio_a,
        "var_a_pct": var_a_pct,
        "ratio_b": ratio_b,
        "var_b_pct": var_b_pct,
    }


def ex_4_3() -> Dict[str, float]:
    """Exercício 2 (fading): financiamento via imposto vs. expansão creditícia líquida."""
    # Modelo com imposto lump-sum T: Y = (A0 + G - c*T + X) / (1 - c + m)
    c = 0.80
    m = 0.24
    k = 1.0 / (1.0 - c + m)

    delta_g = 6.0
    # Caso 1: 100% financiado por expansão creditícia/monetária (Delta T = 0)
    delta_y_credito = k * delta_g

    # Caso 2: 50% financiado por imposto (Delta T = 3) e 50% por crédito
    delta_t_misto = 3.0
    impulso_misto = delta_g - c * delta_t_misto
    delta_y_misto = k * impulso_misto

    # Caso 3: 100% financiado por imposto sobre renda doméstica (Delta T = 6)
    delta_t_total = 6.0
    impulso_eq = delta_g - c * delta_t_total
    delta_y_eq = k * impulso_eq

    assert np.isclose(k, 25.0 / 11.0, atol=1e-9)
    assert np.isclose(delta_y_credito, 150.0 / 11.0, atol=1e-9)  # 13,64
    assert np.isclose(impulso_misto, 3.60, atol=1e-9)
    assert np.isclose(delta_y_misto, 90.0 / 11.0, atol=1e-9)     # 8,18
    assert np.isclose(impulso_eq, 1.20, atol=1e-9)
    assert np.isclose(delta_y_eq, 30.0 / 11.0, atol=1e-9)        # 2,73

    # Razão entre efeito de financiamento integralmente tributário e puramente creditício
    razao_eq_credito = delta_y_eq / delta_y_credito
    assert np.isclose(razao_eq_credito, 1.0 - c, atol=1e-9)      # 0,20 (20%)

    return {
        "delta_y_credito": delta_y_credito,
        "delta_y_misto": delta_y_misto,
        "delta_y_eq": delta_y_eq,
        "razao_eq_credito": razao_eq_credito,
    }


def ex_4_4() -> Dict[str, float]:
    """Exercício 3 (proof): condição exata de compensação via redução de m."""
    # Queremos Y1 = Y0 com Delta G = 0 e Delta X < 0:
    # (A0 + G0 + X0 + Delta X) / (1 - c + m1) = (A0 + G0 + X0) / (1 - c + m0)
    # => Delta m = m1 - m0 = (1 - c + m0) * (Delta X / (A0 + G0 + X0)) = Delta X / Y0
    a0, g0, x0 = 20.0, 10.0, 20.0
    c, m0 = 0.80, 0.30
    y0 = (a0 + g0 + x0) / (1.0 - c + m0)

    delta_x = -10.0
    delta_m_req = delta_x / y0  # -10 / 100 = -0,10
    m1_req = m0 + delta_m_req   # 0,20

    y1_check = (a0 + g0 + x0 + delta_x) / (1.0 - c + m1_req)
    prod_dom_0 = y0 - x0
    prod_dom_1 = y1_check - (x0 + delta_x)
    delta_prod_dom = prod_dom_1 - prod_dom_0

    assert np.isclose(delta_m_req, -0.10, atol=1e-9)
    assert np.isclose(m1_req, 0.20, atol=1e-9)
    assert np.isclose(y1_check, y0, atol=1e-9)
    assert np.isclose(delta_prod_dom, -delta_x, atol=1e-9)  # +10,00

    # Checagem numérica em grade aleatória determinística de parâmetros
    rng = np.random.default_rng(1930)
    for _ in range(20):
        a_i = float(rng.uniform(10.0, 50.0))
        g_i = float(rng.uniform(5.0, 25.0))
        x_i = float(rng.uniform(10.0, 30.0))
        c_i = float(rng.uniform(0.60, 0.85))
        m_i = float(rng.uniform(0.20, 0.40))
        y_i = (a_i + g_i + x_i) / (1.0 - c_i + m_i)
        dx_i = -float(rng.uniform(0.1, 0.5)) * x_i
        dm_i = dx_i / y_i
        if m_i + dm_i > 0.0:
            y_new = (a_i + g_i + x_i + dx_i) / (1.0 - c_i + m_i + dm_i)
            assert np.isclose(y_new, y_i, atol=1e-9)

    return {
        "delta_m_req": delta_m_req,
        "m1_req": m1_req,
        "y1_check": y1_check,
        "delta_prod_dom": delta_prod_dom,
    }


def main() -> None:
    r1 = ex_4_1()
    r2 = ex_4_2()
    r3 = ex_4_3()
    r4 = ex_4_4()
    print("cap04_verify.py: todos os testes passaram com sucesso.")
    print("ex_4_1:", r1)
    print("ex_4_2:", r2)
    print("ex_4_3:", r3)
    print("ex_4_4:", r4)


if __name__ == "__main__":
    main()
