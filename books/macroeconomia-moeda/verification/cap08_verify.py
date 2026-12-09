from __future__ import annotations

import json
import os


def compound_constant_pct(monthly_pct: float, months: int) -> float:
    """Compõe uma taxa mensal constante por N meses e devolve a taxa acumulada em %."""
    factor = (1.0 + monthly_pct / 100.0) ** months
    return (factor - 1.0) * 100.0


def real_wage_trajectory(w_peak: float, n_months: int, pi_pct: float) -> list[float]:
    """Devolve o salário real em cada mês k = 0, ..., n-1 do ciclo de reajuste."""
    pi = pi_pct / 100.0
    return [w_peak / ((1.0 + pi) ** k) for k in range(n_months)]


def real_wage_mean_sum(w_peak: float, n_months: int, pi_pct: float) -> float:
    """Calcula o salário real médio pela soma termo a termo da Equação (8.1)."""
    traj = real_wage_trajectory(w_peak, n_months, pi_pct)
    return sum(traj) / n_months


def real_wage_mean_closed(w_peak: float, n_months: int, pi_pct: float) -> float:
    """Calcula o salário real médio pela fórmula fechada da progressão geométrica."""
    if pi_pct == 0.0:
        return w_peak
    pi = pi_pct / 100.0
    q = 1.0 / (1.0 + pi)
    return (w_peak / n_months) * (1.0 - q ** n_months) / (1.0 - q)


def verify_opening_and_prose() -> None:
    """Valida todos os números citados na abertura e na prosa do Capítulo 08."""
    # Fratura Produtiva: jun/1994 (47,43%) -> poder de compra residual e perda em 1 mês
    pi_jun94 = 47.43
    purchasing_power_1m = 1.0 / (1.0 + pi_jun94 / 100.0)
    loss_1m_pct = (1.0 - purchasing_power_1m) * 100.0
    assert abs(round(purchasing_power_1m * 100.0, 2) - 67.83) < 1e-12
    assert abs(round(loss_1m_pct, 2) - 32.17) < 1e-12  # quase um terço

    # Queda de jun/94 (47,43%) para ago/94 (1,86%)
    pi_ago94 = 1.86
    assert pi_jun94 / pi_ago94 > 25.0

    # Limiar de Cagan: 50% ao mês -> fator anual e taxa anualizada
    cagan_factor_12m = (1.50) ** 12
    cagan_annual_pct = compound_constant_pct(50.0, 12)
    assert abs(round(cagan_factor_12m, 2) - 129.75) < 1e-12
    assert abs(round(cagan_annual_pct, 2) - 12874.63) < 1e-12

    # Taxa anualizada equivalente de ago/94 (1,86%) e dez/96 (0,47%)
    annual_ago94 = compound_constant_pct(1.86, 12)
    assert abs(round(annual_ago94, 2) - 24.75) < 1e-12
    annual_dez96 = compound_constant_pct(0.47, 12)
    assert abs(round(annual_dez96, 2) - 5.79) < 1e-12

    # Caso extremo da Eq. (8.1): pi = 0% -> w_bar = w_pico
    assert abs(real_wage_mean_sum(1000.0, 4, 0.0) - 1000.0) < 1e-12
    assert abs(real_wage_mean_closed(1000.0, 4, 0.0) - 1000.0) < 1e-12

    # Cortes de zeros entre 1986 e 1993: Cruzado (10^3), Cruzado Novo (10^3),
    # Cruzeiro 1990 (1:1), Cruzeiro Real 1993 (10^3) -> 9 zeros (10^9)
    total_zero_cut = 1000 * 1000 * 1 * 1000
    assert total_zero_cut == 10 ** 9


def verify_chart_plano_real() -> None:
    """Valida a série oficial do IPCA mensal (IBGE, 1990-1996) usada no gráfico log."""
    series = [
        ("mar/90", 82.39),
        ("jun/90", 11.75),
        ("dez/91", 23.71),
        ("dez/92", 25.24),
        ("dez/93", 36.84),
        ("mar/94", 42.75),
        ("jun/94", 47.43),
        ("jul/94", 6.84),
        ("ago/94", 1.86),
        ("dez/94", 1.71),
        ("dez/95", 1.56),
        ("dez/96", 0.47),
    ]
    assert len(series) == 12
    # Todos os valores devem ser estritamente > 0 para y_scale: log
    for label, val in series:
        assert val > 0.0, f"Valor não positivo em {label}: {val}"

    by_label = dict(series)
    assert by_label["mar/90"] == 82.39  # maior IPCA mensal da série histórica
    assert by_label["jun/94"] == 47.43  # ápice pré-Real
    assert by_label["jul/94"] == 6.84
    assert by_label["ago/94"] == 1.86
    assert by_label["dez/96"] == 0.47


def verify_worked_urv() -> None:
    """Valida o worked_example cap08-ex-conversao-urv (n = 4, pi = 35%, pico = 1000 URV)."""
    w_peak = 1000.0
    n_months = 4
    pi_pct = 35.0

    traj = real_wage_trajectory(w_peak, n_months, pi_pct)
    expected_rounded = [1000.00, 740.74, 548.70, 406.44]
    for got, exp in zip(traj, expected_rounded):
        assert abs(round(got, 2) - exp) < 1e-12, f"Esperado {exp}, obtido {got}"

    # Soma dos 4 meses e média real em URV
    total_4m = sum(traj)
    assert abs(round(total_4m, 2) - 2695.88) < 1e-12

    w_mean = real_wage_mean_sum(w_peak, n_months, pi_pct)
    w_mean_closed = real_wage_mean_closed(w_peak, n_months, pi_pct)
    assert abs(w_mean - w_mean_closed) < 1e-12
    assert abs(round(w_mean, 2) - 673.97) < 1e-12

    # Fração do pico preservada na média
    mean_share_pct = (w_mean / w_peak) * 100.0
    assert abs(round(mean_share_pct, 2) - 67.40) < 1e-12

    # Passo 3 (faded): choque percentual na folha real ao converter pelo pico
    cost_shock_pct = (w_peak / w_mean - 1.0) * 100.0
    assert abs(round(cost_shock_pct, 2) - 48.37) < 1e-12


def verify_ex_01() -> float:
    """Ex 1: taxa anualizada equivalente de jun/1994 (47,43%/mês) e armadilhas."""
    pi_jun94 = 47.43
    factor_12m = (1.0 + pi_jun94 / 100.0) ** 12
    annual_pct = (factor_12m - 1.0) * 100.0

    assert abs(round(factor_12m, 2) - 105.45) < 1e-12
    assert abs(round(annual_pct, 2) - 10444.61) < 1e-12
    expected = float(round(annual_pct))
    assert expected == 10445.0

    # Trap 1: soma ingênua 12 * 47,43% = 569,16%
    trap_linear = 12 * pi_jun94
    assert abs(round(trap_linear, 2) - 569.16) < 1e-12
    # Trap 2: fator multiplicativo (1,4743)^12 = 105,45 sem subtrair 1 nem * 100
    assert abs(round(factor_12m, 2) - 105.45) < 1e-12
    # Trap 3: taxa em forma decimal (104,45) sem multiplicar por 100
    trap_decimal = factor_12m - 1.0
    assert abs(round(trap_decimal, 2) - 104.45) < 1e-12
    # Trap 4: usou limiar de Cagan (50%/mês) em vez de 47,43%/mês
    trap_cagan = round(compound_constant_pct(50.0, 12))
    assert trap_cagan == 12875

    return expected


def verify_ex_02() -> float:
    """Ex 2: salário real médio sob pi = 25%/mês, w_pico = 1200 URV (n = 3 vs. n = 6)."""
    w_peak = 1200.0
    pi_pct = 25.0

    # (a) Reajuste trimestral (n = 3)
    traj_3 = real_wage_trajectory(w_peak, 3, pi_pct)
    assert [round(v, 2) for v in traj_3] == [1200.0, 960.0, 768.0]
    w_mean_3 = real_wage_mean_sum(w_peak, 3, pi_pct)
    w_mean_3_closed = real_wage_mean_closed(w_peak, 3, pi_pct)
    assert abs(w_mean_3 - 976.0) < 1e-12
    assert abs(w_mean_3_closed - 976.0) < 1e-12

    # (b) Reajuste semestral (n = 6)
    w_mean_6 = real_wage_mean_sum(w_peak, 6, pi_pct)
    w_mean_6_closed = real_wage_mean_closed(w_peak, 6, pi_pct)
    assert abs(w_mean_6 - w_mean_6_closed) < 1e-12
    assert abs(round(w_mean_6, 2) - 737.86) < 1e-12

    # Ganho real ao encurtar n de 6 para 3 meses (mantendo o mesmo pico)
    gain_pct = (w_mean_3 / w_mean_6 - 1.0) * 100.0
    assert abs(round(gain_pct, 2) - 32.28) < 1e-12

    # Traps para item (a)
    # Trap 1: média aritmética simples entre pico (1200) e piso (768) = 984
    trap_midpoint = (traj_3[0] + traj_3[-1]) / 2.0
    assert abs(trap_midpoint - 984.0) < 1e-12
    # Trap 2: usar k = 1, 2, 3 em vez de k = 0, 1, 2 -> 780,8
    trap_shifted = sum(w_peak / (1.25 ** k) for k in (1, 2, 3)) / 3.0
    assert abs(round(trap_shifted, 2) - 780.8) < 1e-12
    # Trap 3: subtração linear de 25% por mês (1200, 900, 600) -> média 900
    trap_linear = (1200.0 + 900.0 + 600.0) / 3.0
    assert abs(trap_linear - 900.0) < 1e-12
    # Trap 4: informar a média do ciclo semestral (737,86) em vez do trimestral
    assert abs(round(w_mean_6, 2) - 737.86) < 1e-12

    return w_mean_3


def verify_ex_03() -> None:
    """Ex 3: verificação numérica de suporte ao claim_eval sobre troca de moeda/corte de zeros."""
    # Quatro trocas monetárias pré-Real (1986, 1989, 1990, 1993) cortaram 9 zeros (10^9)
    assert 1000 * 1000 * 1 * 1000 == 10 ** 9
    # Conversão final em 1.º de julho de 1994: CR$ 2.750,00 = 1 URV = R$ 1,00
    urv_final_cr = 2750.0
    assert urv_final_cr == 2750.0
    # Comparação de queda percentual do IPCA mensal (jun/94 -> ago/94)
    drop_pct = (1.0 - 1.86 / 47.43) * 100.0
    assert abs(round(drop_pct, 2) - 96.08) < 1e-12


def verify_ex_04() -> None:
    """Ex 4: efeito Olivera-Tanzi com atraso de 2 meses sob inflação de 30% ao mês."""
    pi_pct = 30.0
    lag_months = 2
    preserved_share = 1.0 / ((1.0 + pi_pct / 100.0) ** lag_months)
    preserved_pct = preserved_share * 100.0
    loss_pct = (1.0 - preserved_share) * 100.0

    assert abs(round(preserved_pct, 2) - 59.17) < 1e-12
    assert abs(round(loss_pct, 2) - 40.83) < 1e-12

    # Sanity check: com atraso de 2 meses sob 1% ao mês, perda cai para 1,97%
    preserved_low = 1.0 / ((1.0 + 0.01) ** lag_months)
    loss_low_pct = (1.0 - preserved_low) * 100.0
    assert abs(round(loss_low_pct, 2) - 1.97) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap08.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return
    parsed = json.loads(raw)
    checked = 0
    if isinstance(parsed, dict):
        for bid, entry in parsed.items():
            if bid in computed_by_block_id:
                expected = float(entry["expected"])
                got = computed_by_block_id[bid]
                assert abs(got - expected) <= 1e-9, f"{bid}: expected {expected}, got {got}"
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                got = computed_by_block_id[bid]
                assert abs(got - expected) <= 1e-9, f"{bid}: expected {expected}, got {got}"
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_opening_and_prose()
    verify_chart_plano_real()
    verify_worked_urv()
    ex01_annual = verify_ex_01()
    ex02_mean = verify_ex_02()
    verify_ex_03()
    verify_ex_04()

    validate_env_numeric_checks({
        "cap08-ex-01": ex01_annual,
        "cap08-ex-02": ex02_mean,
    })
    print("cap08_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
