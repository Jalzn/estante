from __future__ import annotations

import json
import os


def fisher_exact(i_pct: float, pi_pct: float) -> float:
    """Calcula a taxa de juros real exata em % a partir de i e pi em %."""
    i = i_pct / 100.0
    pi = pi_pct / 100.0
    return ((1.0 + i) / (1.0 + pi) - 1.0) * 100.0


def compound_pct(rates_pct: list[float]) -> float:
    """Compõe uma sequência de taxas percentuais e devolve a taxa acumulada em %."""
    factor = 1.0
    for r in rates_pct:
        factor *= 1.0 + r / 100.0
    return (factor - 1.0) * 100.0


def verify_opening_and_prose() -> None:
    """Valida todos os números citados na abertura e na prosa do Capítulo 02."""
    # Fratura Produtiva: Brasil 2021 (Selic efetiva 4,44%, IPCA 10,06%)
    r_2021_exact = fisher_exact(4.44, 10.06)
    assert abs(round(r_2021_exact, 2) - (-5.11)) < 1e-12
    assert r_2021_exact < -5.0  # encolheu mais de 5%

    # Caso extremo de composição: 10% ao mês por 12 meses
    comp_12m_10 = compound_pct([10.0] * 12)
    assert abs(round(comp_12m_10, 2) - 213.84) < 1e-12
    simple_12m_10 = 12 * 10.0
    assert abs(simple_12m_10 - 120.0) < 1e-12

    # Caso extremo de Fisher: i = 50%, pi = 40%
    r_high = fisher_exact(50.0, 40.0)
    assert abs(round(r_high, 2) - 7.14) < 1e-12
    r_high_approx = 50.0 - 40.0
    assert abs(r_high_approx - 10.0) < 1e-12
    assert abs(round(r_high_approx - r_high, 2) - 2.86) < 1e-12

    # Caso de baixa inflação: i = 5%, pi = 2%
    r_low = fisher_exact(5.0, 2.0)
    assert abs(round(r_low, 2) - 2.94) < 1e-12
    assert abs(round((5.0 - 2.0) - r_low, 2) - 0.06) < 1e-12

    # Ilusão monetária: reajuste nominal de 5% sob inflação de 8%
    real_wage_change = fisher_exact(5.0, 8.0)
    assert abs(round(real_wage_change, 2) - (-2.78)) < 1e-12

    # Deflação com juro nominal zero: i = 0%, pi = -2%
    r_deflation = fisher_exact(0.0, -2.0)
    assert abs(round(r_deflation, 2) - 2.04) < 1e-12


def verify_chart_ipca_fisher() -> None:
    """Valida a série Brasil 2012-2024 (Selic, IPCA e juro real ex-post) do gráfico."""
    years = [
        "2012", "2013", "2014", "2015", "2016", "2017", "2018",
        "2019", "2020", "2021", "2022", "2023", "2024",
    ]
    selic_pct = [
        8.48, 8.21, 10.91, 13.29, 14.03, 9.96, 6.42,
        5.95, 2.75, 4.44, 12.38, 13.03, 10.89,
    ]
    ipca_pct = [
        5.84, 5.91, 6.41, 10.67, 6.29, 2.95, 3.75,
        4.31, 4.52, 10.06, 5.79, 4.62, 4.83,
    ]
    expected_real_pct = [
        2.49, 2.17, 4.23, 2.37, 7.28, 6.81, 2.57,
        1.57, -1.69, -5.11, 6.23, 8.04, 5.78,
    ]

    assert len(years) == len(selic_pct) == len(ipca_pct) == len(expected_real_pct) == 13
    for year, i_val, pi_val, r_exp in zip(years, selic_pct, ipca_pct, expected_real_pct):
        r_calc = round(fisher_exact(i_val, pi_val), 2)
        assert abs(r_calc - r_exp) < 1e-12, (
            f"Ano {year}: esperado {r_exp}, calculado {r_calc}"
        )


def verify_worked_fisher() -> None:
    """Valida o worked_example cap02-ex-fisher-cesta (cesta, composição e Fisher)."""
    # Passo 1: cesta de Laspeyres ponderada no 1.º semestre
    weights = [0.40, 0.35, 0.25]
    assert abs(sum(weights) - 1.0) < 1e-12
    price_changes_s1 = [8.0, 4.0, 12.0]
    pi_s1 = sum(w * p for w, p in zip(weights, price_changes_s1))
    assert abs(pi_s1 - 7.6) < 1e-12
    index_s1 = 100.0 * (1.0 + pi_s1 / 100.0)
    assert abs(index_s1 - 107.6) < 1e-12

    # Passo 2: composição com 2.º semestre (+6,0%)
    pi_s2 = 6.0
    pi_year = compound_pct([pi_s1, pi_s2])
    assert abs(pi_year - 14.056) < 1e-12
    assert abs(round(pi_year, 2) - 14.06) < 1e-12
    simple_sum = pi_s1 + pi_s2
    assert abs(simple_sum - 13.6) < 1e-12

    # Passo 3 (faded): título nominal de 20,0% com inflação anual de 14,056%
    i_year = 20.0
    r_exact = fisher_exact(i_year, pi_year)
    assert abs(round(r_exact, 2) - 5.21) < 1e-12
    r_approx = i_year - pi_year
    assert abs(round(r_approx, 2) - 5.94) < 1e-12
    error_pp = r_approx - r_exact
    assert abs(round(error_pp, 2) - 0.73) < 1e-12


def verify_checkpoint_01() -> None:
    """Valida os números do checkpoint cap02-chk-fisher-inverso."""
    r_regime_a = fisher_exact(14.0, 10.0)
    r_regime_b = fisher_exact(6.0, 4.0)
    assert abs(round(r_regime_a, 2) - 3.64) < 1e-12
    assert abs(round(r_regime_b, 2) - 1.92) < 1e-12
    assert r_regime_b < r_regime_a


def verify_ex_01() -> float:
    """Ex 1: composição de 4 trimestres (2,0%, 3,0%, 1,5%, 2,5%) e armadilhas."""
    quarters = [2.0, 3.0, 1.5, 2.5]
    acc = compound_pct(quarters)
    assert abs(acc - 9.3017975) < 1e-12
    expected = round(acc, 2)
    assert abs(expected - 9.30) < 1e-12

    # Trap 1: soma linear das taxas trimestrais
    trap_sum = sum(quarters)
    assert abs(trap_sum - 9.0) < 1e-12
    # Trap 2: fator bruto (1 + pi) sem subtrair 1 nem multiplicar por 100
    trap_factor = 1.0 + acc / 100.0
    assert abs(round(trap_factor, 3) - 1.093) < 1e-12
    # Trap 3: média aritmética trimestral
    trap_avg = sum(quarters) / len(quarters)
    assert abs(trap_avg - 2.25) < 1e-12

    return expected


def verify_ex_02() -> float:
    """Ex 2: Fisher exata (i = 38%, pi = 25%) vs. aproximação linear e armadilhas."""
    i_pct = 38.0
    pi_pct = 25.0
    r_exact = fisher_exact(i_pct, pi_pct)
    assert abs(r_exact - 10.4) < 1e-12

    # Verificação algébrica alternativa: (i - pi) / (1 + pi)
    r_alt = ((i_pct - pi_pct) / (100.0 + pi_pct)) * 100.0
    assert abs(r_alt - r_exact) < 1e-12

    # Checagem reversa: (1 + r)(1 + pi) = 1 + i
    lhs = (1.0 + r_exact / 100.0) * (1.0 + pi_pct / 100.0)
    assert abs(lhs - (1.0 + i_pct / 100.0)) < 1e-12

    # Trap 1: aproximação linear i - pi = 13,0%
    trap_linear = i_pct - pi_pct
    assert abs(trap_linear - 13.0) < 1e-12
    # Trap 2: erro em p.p. da aproximação linear = 2,60 p.p.
    trap_err = trap_linear - r_exact
    assert abs(trap_err - 2.6) < 1e-12
    # Trap 3: dividir (i - pi) por (1 + i) em vez de (1 + pi) = 9,42%
    trap_wrong_denom = ((i_pct - pi_pct) / (100.0 + i_pct)) * 100.0
    assert abs(round(trap_wrong_denom, 2) - 9.42) < 1e-12
    # Trap 4: fator (1 + r) = 1,104 sem subtrair 1 nem converter em %
    trap_factor = (1.0 + i_pct / 100.0) / (1.0 + pi_pct / 100.0)
    assert abs(trap_factor - 1.104) < 1e-12

    return r_exact


def verify_ex_03() -> None:
    """Ex 3: intercalação cap01 + cap02 (choque de petróleo, PIB real, salário real e deflação)."""
    # (b) PIB nominal +8%, deflator do PIB +5% -> PIB real +2,86%
    pib_real_growth = fisher_exact(8.0, 5.0)
    assert abs(round(pib_real_growth, 2) - 2.86) < 1e-12

    # (b) Salário nominal +6%, IPCA +9% -> salário real -2,75%
    real_wage_growth = fisher_exact(6.0, 9.0)
    assert abs(round(real_wage_growth, 2) - (-2.75)) < 1e-12

    # (c) Contrato prefixado i = 4%, deflação pi = -2% -> juro real +6,12%
    r_debtor = fisher_exact(4.0, -2.0)
    assert abs(round(r_debtor, 2) - 6.12) < 1e-12

    # (c) Taxa básica nominal i = 0%, deflação pi = -2% -> juro real +2,04%
    r_policy = fisher_exact(0.0, -2.0)
    assert abs(round(r_policy, 2) - 2.04) < 1e-12


def verify_ex_04() -> None:
    """Ex 4: verificação numérica de suporte ao claim_eval sobre meta 0% vs. deflação."""
    # Com i = 0% e pi = -2%, o juro real já sobe para +2,04%
    assert abs(round(fisher_exact(0.0, -2.0), 2) - 2.04) < 1e-12
    # Com meta de inflação de 2,5% e i = 0%, o BC ainda consegue juro real de -2,44%
    r_negative_room = fisher_exact(0.0, 2.5)
    assert abs(round(r_negative_room, 2) - (-2.44)) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap02.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_chart_ipca_fisher()
    verify_worked_fisher()
    verify_checkpoint_01()
    ex01_acc = verify_ex_01()
    ex02_real = verify_ex_02()
    verify_ex_03()
    verify_ex_04()

    validate_env_numeric_checks({
        "cap02-ex-01": ex01_acc,
        "cap02-ex-02": ex02_real,
    })
    print("cap02_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
