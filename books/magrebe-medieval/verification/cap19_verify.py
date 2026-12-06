#!/usr/bin/env python3
"""Verificacao computacional do Capitulo 19 (magrebe-medieval).

Valida a formula exata congelada da curva fiscal estilizada de Ibn Khaldun
(cap19-chart-curva-fiscal-khaldun e widget khaldun-asabiyya-fiscal-lab),
a Proposicao 19.1 (derivacao do ponto otimo tau* = tau_max / 2), o Exemplo
Trabalhado 19.1 e os exercicios quantitativos do cap19.yaml.

Compatibilidade: Python 3.9+ (sem union types X | Y).
"""

import math
from typing import Dict, List, Tuple


def khaldun_base_and_revenue(
    tau_pct: float, b0: float, tau_max: float
) -> Tuple[float, float]:
    """Calcula base produtiva B(tau) e receita R(tau) no modelo estilizado.

    B(tau) = b0 * max(0, 1 - tau / tau_max)
    R(tau) = (tau / 100) * B(tau)
    """
    base = b0 * max(0.0, 1.0 - (tau_pct / tau_max))
    revenue = (tau_pct / 100.0) * base
    return base, revenue


def khaldun_high_cohesion(tau_pct: float) -> Tuple[float, float]:
    """Alta coesao institucional (Geracoes 1-2): B0 = 100, tau_max = 70%."""
    return khaldun_base_and_revenue(tau_pct, b0=100.0, tau_max=70.0)


def khaldun_low_cohesion(tau_pct: float) -> Tuple[float, float]:
    """Baixa coesao / corte suntuaria (Geracoes 3-4): B0 = 75, tau_max = 50%."""
    return khaldun_base_and_revenue(tau_pct, b0=75.0, tau_max=50.0)


def verify_chart_series() -> Dict[str, List[float]]:
    """Gera e valida todos os 15 pontos (0% a 70%, passo 5%) do grafico cap19-chart-curva-fiscal-khaldun."""
    taus = [float(t) for t in range(0, 75, 5)]
    high_vals = [round(khaldun_high_cohesion(t)[1], 3) for t in taus]
    low_vals = [round(khaldun_low_cohesion(t)[1], 3) for t in taus]

    expected_high = [
        0.0,
        4.643,
        8.571,
        11.786,
        14.286,
        16.071,
        17.143,
        17.5,
        17.143,
        16.071,
        14.286,
        11.786,
        8.571,
        4.643,
        0.0,
    ]
    expected_low = [
        0.0,
        3.375,
        6.0,
        7.875,
        9.0,
        9.375,
        9.0,
        7.875,
        6.0,
        3.375,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]

    assert high_vals == expected_high, f"Mismatch high: {high_vals} != {expected_high}"
    assert low_vals == expected_low, f"Mismatch low: {low_vals} != {expected_low}"

    # Verifica picos exatos
    assert math.isclose(khaldun_high_cohesion(35.0)[1], 17.50, abs_tol=1e-12)
    assert math.isclose(khaldun_low_cohesion(25.0)[1], 9.375, abs_tol=1e-12)
    # Verifica simetria quadratica em torno do pico
    assert math.isclose(
        khaldun_high_cohesion(20.0)[1], khaldun_high_cohesion(50.0)[1], abs_tol=1e-12
    )
    assert math.isclose(
        khaldun_low_cohesion(5.0)[1], khaldun_low_cohesion(45.0)[1], abs_tol=1e-12
    )
    # Verifica colapso para zero em tau >= 50% na baixa coesao
    for t in [50.0, 55.0, 60.0, 65.0, 70.0]:
        assert khaldun_low_cohesion(t)[1] == 0.0

    return {"taus": taus, "high": high_vals, "low": low_vals}


def verify_proposition_19_1() -> None:
    """Valida a Proposicao 19.1: tau* = tau_max / 2 e R_max = (B0 * tau_max) / 400."""
    cases = [
        (100.0, 70.0, 35.0, 17.50),
        (75.0, 50.0, 25.0, 9.375),
        (80.0, 60.0, 30.0, 12.00),
    ]
    for b0, tau_max, exp_tau_star, exp_r_max in cases:
        tau_star = tau_max / 2.0
        r_max = (b0 * tau_max) / 400.0
        _, r_at_star = khaldun_base_and_revenue(tau_star, b0, tau_max)
        assert math.isclose(tau_star, exp_tau_star, abs_tol=1e-12)
        assert math.isclose(r_max, exp_r_max, abs_tol=1e-12)
        assert math.isclose(r_at_star, exp_r_max, abs_tol=1e-12)
        # Concavidade estrita: qualquer deslocamento +/- 1% reduz a receita
        _, r_left = khaldun_base_and_revenue(tau_star - 1.0, b0, tau_max)
        _, r_right = khaldun_base_and_revenue(tau_star + 1.0, b0, tau_max)
        assert r_left < r_at_star and r_right < r_at_star


def ex_19_1_paradoxo_muqaddimah() -> None:
    """Valida o Exemplo Trabalhado 19.1: paradoxo da Muqaddimah (Capitulo III, Secao 36)."""
    # Geracao 1-2 com aliquota moderada (tau = 15%, alta coesao)
    b_early, r_early = khaldun_high_cohesion(15.0)
    # Geracao 3-4 com aliquota elevada (tau = 45%, baixa coesao)
    b_late, r_late = khaldun_low_cohesion(45.0)

    assert math.isclose(b_early, 100.0 * (55.0 / 70.0), abs_tol=1e-9)
    assert round(b_early, 2) == 78.57
    assert math.isclose(r_early, 825.0 / 70.0, abs_tol=1e-9)
    assert round(r_early, 3) == 11.786

    assert math.isclose(b_late, 7.5, abs_tol=1e-9)
    assert math.isclose(r_late, 3.375, abs_tol=1e-9)

    # Razao entre receita inicial (tau=15%) e tardia (tau=45%): ~3,49 vezes maior!
    ratio = r_early / r_late
    assert round(ratio, 2) == 3.49

    # Comparacao adicional no mesmo tau = 20% (default do widget)
    b_high_20, r_high_20 = khaldun_high_cohesion(20.0)
    b_low_20, r_low_20 = khaldun_low_cohesion(20.0)
    assert round(b_high_20, 2) == 71.43
    assert round(r_high_20, 3) == 14.286
    assert math.isclose(b_low_20, 45.0, abs_tol=1e-9)
    assert math.isclose(r_low_20, 9.0, abs_tol=1e-9)


def ex_19_exercises() -> None:
    """Valida os calculos dos exercicios do Capitulo 19."""
    # Exercicio 1 (warmup): comparar tau = 10% (alta coesao) vs. tau = 40% (baixa coesao)
    _, r_high_10 = khaldun_high_cohesion(10.0)
    _, r_low_40 = khaldun_low_cohesion(40.0)
    assert round(r_high_10, 3) == 8.571
    assert math.isclose(r_low_40, 6.0, abs_tol=1e-9)
    assert r_high_10 > r_low_40
    diff_pct = ((r_high_10 / r_low_40) - 1.0) * 100.0
    assert round(diff_pct, 2) == 42.86

    # Exercicio 2 (fading): simetria fiscal na baixa coesao: qual tau < 25% gera a mesma
    # receita que tau = 45% (R = 3,375)? Resposta: tau = 5%!
    b_5, r_5 = khaldun_low_cohesion(5.0)
    b_45, r_45 = khaldun_low_cohesion(45.0)
    assert math.isclose(r_5, 3.375, abs_tol=1e-9)
    assert math.isclose(r_5, r_45, abs_tol=1e-9)
    assert math.isclose(b_5, 67.5, abs_tol=1e-9)
    assert math.isclose(b_45, 7.5, abs_tol=1e-9)
    # A base produtiva em tau = 5% e exatamente 9 vezes maior que em tau = 45%!
    assert math.isclose(b_5 / b_45, 9.0, abs_tol=1e-9)

    # Exercicio 4 (proof): sensibilidade da receita maxima a uma queda de 25% em B0 e
    # reducao de tau_max de 70% para 50% (transicao alta -> baixa coesao)
    r_max_high = (100.0 * 70.0) / 400.0
    r_max_low = (75.0 * 50.0) / 400.0
    ratio_max = r_max_low / r_max_high
    drop_max_pct = (1.0 - ratio_max) * 100.0
    # 0.75 * (50/70) = 15/28 = 0.535714... -> queda de 46,43% no teto arrecadatorio!
    assert math.isclose(ratio_max, 15.0 / 28.0, abs_tol=1e-12)
    assert round(drop_max_pct, 2) == 46.43

    # Exercicio 5 (interleaved): verificacao das duracoes historicas das 3 dinastias tripartidas
    # (ponte para cap16 e cap20)
    dur_merinidas = 1465 - 1244  # 221 anos
    dur_zianidas = 1556 - 1235   # 321 anos
    dur_hafsidas = 1574 - 1229   # 345 anos
    assert dur_merinidas == 221
    assert dur_zianidas == 321
    assert dur_hafsidas == 345
    assert dur_merinidas / 120.0 > 1.84
    assert dur_zianidas / 120.0 > 2.67
    assert dur_hafsidas / 120.0 > 2.87


def verify_all() -> List[Tuple[str, str]]:
    """Executa todas as verificacoes do Capitulo 19."""
    verify_chart_series()
    verify_proposition_19_1()
    ex_19_1_paradoxo_muqaddimah()
    ex_19_exercises()
    return [
        ("verify_chart_series", "OK (15 pontos 0%-70%, picos 17,50 em 35% e 9,375 em 25%)"),
        ("verify_proposition_19_1", "OK (tau* = tau_max/2, R_max = B0*tau_max/400)"),
        ("ex_19_1_paradoxo_muqaddimah", "OK (R_alta(15%)=11,786 vs R_baixa(45%)=3,375; razao 3,49x)"),
        ("ex_19_exercises", "OK (simetria 5%/45% com B5/B45=9x; queda teto 46,43%; duracoes 221/321/345)"),
    ]


if __name__ == "__main__":
    results = verify_all()
    for name, status in results:
        print(f"[cap19_verify] {name}: {status}")
    print("cap19_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO.")
