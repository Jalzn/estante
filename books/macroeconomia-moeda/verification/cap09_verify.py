from __future__ import annotations

import json
import os


def fisher_exact(i_pct: float, pi_pct: float) -> float:
    """Calcula a taxa de juros real exata em % a partir de i e pi em %."""
    i = i_pct / 100.0
    pi = pi_pct / 100.0
    return ((1.0 + i) / (1.0 + pi) - 1.0) * 100.0


def zero_coupon_price(face: float, rate_pct: float, years: int) -> float:
    """Calcula o preço presente de um título zero-cupom: F / (1 + i)^n."""
    return face / ((1.0 + rate_pct / 100.0) ** years)


def verify_opening_and_prose() -> None:
    """Valida todos os números citados na abertura e na prosa do Capítulo 09."""
    # Expansão do balanço do Fed (WALCL): ~US$ 0,89 tri (2007) -> US$ 4,50 tri (fim de 2014)
    fed_assets_2007 = 0.89
    fed_assets_2014 = 4.50
    ratio_2014 = fed_assets_2014 / fed_assets_2007
    assert 5.0 <= ratio_2014 <= 5.1, f"Razão inesperada: {ratio_2014}"

    # Pico do balanço do Fed em abril de 2022 (~US$ 8,96 tri)
    fed_assets_2022_peak = 8.96
    assert fed_assets_2022_peak > 2.0 * fed_assets_2014 - 0.1

    # Caso ilustrativo da Eq. (9.1) no ZLB:
    # (a) i_min = 0,0%, pi^e = -2,5% -> r_ZLB = +2,56%
    r_zlb_deflation = fisher_exact(0.0, -2.5)
    assert abs(round(r_zlb_deflation, 2) - 2.56) < 1e-12
    # Lacuna em relação a um juro real desejado de -3,0%
    gap_pp = r_zlb_deflation - (-3.0)
    assert abs(round(gap_pp, 2) - 5.56) < 1e-12

    # (b) i_min = 0,0%, pi^e = +2,0% -> r_ZLB = -1,96%
    r_zlb_target = fisher_exact(0.0, 2.0)
    assert abs(round(r_zlb_target, 2) - (-1.96)) < 1e-12

    # Ciclo da Selic no Brasil (mar/2021 a ago/2022): 2,00% -> 13,75% (+11,75 p.p.)
    selic_hike = 13.75 - 2.00
    assert abs(selic_hike - 11.75) < 1e-12

    # Ciclo do Fed (mar/2022 a jul/2023): banda superior 0,25% -> 5,50% (+5,25 p.p.)
    fed_hike = 5.50 - 0.25
    assert abs(fed_hike - 5.25) < 1e-12


def verify_chart_fed_zlb() -> None:
    """Valida a série EUA 2006-2024 (Fed Funds e CPI anuais) e juros reais derivados."""
    years = [
        "2006", "2008", "2010", "2012", "2015",
        "2018", "2020", "2021", "2022", "2023", "2024",
    ]
    fed_funds_pct = [
        4.97, 1.92, 0.18, 0.14, 0.13,
        1.83, 0.38, 0.08, 1.68, 5.02, 5.14,
    ]
    cpi_pct = [
        3.2, 3.8, 1.6, 2.1, 0.1,
        2.4, 1.2, 4.7, 8.0, 4.1, 2.9,
    ]
    assert len(years) == len(fed_funds_pct) == len(cpi_pct) == 11

    # Checagem dos juros reais ex-post comentados após o gráfico
    by_year = {
        y: (ff, cpi) for y, ff, cpi in zip(years, fed_funds_pct, cpi_pct)
    }

    r_2021 = fisher_exact(*by_year["2021"])
    r_2022 = fisher_exact(*by_year["2022"])
    r_2023 = fisher_exact(*by_year["2023"])
    r_2024 = fisher_exact(*by_year["2024"])

    assert abs(round(r_2021, 2) - (-4.41)) < 1e-12
    assert abs(round(r_2022, 2) - (-5.85)) < 1e-12
    assert abs(round(r_2023, 2) - 0.88) < 1e-12
    assert abs(round(r_2024, 2) - 2.18) < 1e-12


def verify_worked_qe() -> None:
    """Valida o estudo de caso cap09-ex-qe-vs-estimulo-fiscal (QE vs. transferência fiscal)."""
    # Balanço inicial do banco comercial (US$ bi)
    reserves_0 = 50.0
    bonds_0 = 250.0
    loans_0 = 700.0
    deposits_0 = 900.0
    equity_0 = 100.0
    assets_0 = reserves_0 + bonds_0 + loans_0
    assert abs(assets_0 - 1000.0) < 1e-12
    assert abs(assets_0 - (deposits_0 + equity_0)) < 1e-12

    # Passo 1: QE de US$ 100 bi (Fed compra títulos longos do banco contra reservas)
    qe_size = 100.0
    reserves_qe = reserves_0 + qe_size
    bonds_qe = bonds_0 - qe_size
    assets_qe = reserves_qe + bonds_qe + loans_0
    assert abs(reserves_qe - 150.0) < 1e-12
    assert abs(bonds_qe - 150.0) < 1e-12
    assert abs(assets_qe - 1000.0) < 1e-12
    assert abs(deposits_0 - 900.0) < 1e-12  # depósitos das famílias inalterados

    # Passo 2: compressão da taxa de 10 anos de 4,0% para 3,5% (-0,50 p.p.)
    p_before = zero_coupon_price(100.0, 4.0, 10)
    p_after = zero_coupon_price(100.0, 3.5, 10)
    pct_gain = (p_after / p_before - 1.0) * 100.0
    assert abs(round(p_before, 2) - 67.56) < 1e-12
    assert abs(round(p_after, 2) - 70.89) < 1e-12
    assert abs(round(pct_gain, 2) - 4.94) < 1e-12

    # Passo 3 e 4 (faded): transferência fiscal direta de US$ 100 bi com PMC = 0,60
    transfer = 100.0
    mpc = 0.60
    first_round_consumption = mpc * transfer
    first_round_saving = (1.0 - mpc) * transfer
    assert abs(first_round_consumption - 60.0) < 1e-12
    assert abs(first_round_saving - 40.0) < 1e-12


def verify_ex_01() -> float:
    """Ex 1: juro real exato no ZLB (i = 0,0%, pi = -3,0%) e armadilhas."""
    i_pct = 0.0
    pi_pct = -3.0
    r_exact = fisher_exact(i_pct, pi_pct)
    expected = round(r_exact, 2)
    assert abs(expected - 3.09) < 1e-12

    # Verificação reversa: (1 + r)(1 + pi) = 1 + i
    lhs = (1.0 + r_exact / 100.0) * (1.0 + pi_pct / 100.0)
    assert abs(lhs - (1.0 + i_pct / 100.0)) < 1e-12

    # Armadilhas (traps)
    trap_sign = -3.0
    trap_linear = i_pct - pi_pct
    trap_nominal = i_pct
    trap_factor = round((1.0 + i_pct / 100.0) / (1.0 + pi_pct / 100.0), 2)
    assert abs(trap_sign - (-3.0)) < 1e-12
    assert abs(trap_linear - 3.0) < 1e-12
    assert abs(trap_nominal - 0.0) < 1e-12
    assert abs(trap_factor - 1.03) < 1e-12

    return expected


def verify_ex_02() -> float:
    """Ex 2: aperto real ex-post nos EUA entre 2022 e 2024 e armadilhas."""
    i_2022, pi_2022 = 1.68, 8.0
    i_2024, pi_2024 = 5.14, 2.9

    r_2022 = fisher_exact(i_2022, pi_2022)
    r_2024 = fisher_exact(i_2024, pi_2024)
    assert abs(round(r_2022, 2) - (-5.85)) < 1e-12
    assert abs(round(r_2024, 2) - 2.18) < 1e-12

    delta_r_exact = r_2024 - r_2022
    expected = round(delta_r_exact, 2)
    assert abs(expected - 8.03) < 1e-12
    # Coerência usando os valores arredondados a 2 casas
    assert abs(round(round(r_2024, 2) - round(r_2022, 2), 2) - 8.03) < 1e-12

    # Variação puramente nominal e queda da inflação
    delta_i = i_2024 - i_2022
    delta_pi = pi_2024 - pi_2022
    assert abs(round(delta_i, 2) - 3.46) < 1e-12
    assert abs(round(delta_pi, 2) - (-5.10)) < 1e-12

    # Armadilhas (traps)
    trap_nominal = round(delta_i, 2)
    trap_linear = round((i_2024 - pi_2024) - (i_2022 - pi_2022), 2)
    trap_sum = round(r_2024 + r_2022, 2)
    trap_inverted = round(r_2022 - r_2024, 2)
    assert abs(trap_nominal - 3.46) < 1e-12
    assert abs(trap_linear - 8.56) < 1e-12
    assert abs(trap_sum - (-3.67)) < 1e-12
    assert abs(trap_inverted - (-8.03)) < 1e-12

    return expected


def verify_ex_03() -> None:
    """Ex 3: contas-T e alavancagem em três regimes de R$ 60 bi (QE, crédito e fiscal)."""
    res_0, bonds_0, loans_0 = 40.0, 160.0, 300.0
    dep_0, pl_0 = 450.0, 50.0
    assets_0 = res_0 + bonds_0 + loans_0
    assert abs(assets_0 - 500.0) < 1e-12
    assert abs(assets_0 - (dep_0 + pl_0)) < 1e-12
    lev_0 = assets_0 / pl_0
    assert abs(lev_0 - 10.0) < 1e-12

    op = 60.0

    # (a) QE de R$ 60 bi direto com o banco
    res_a = res_0 + op
    bonds_a = bonds_0 - op
    assets_a = res_a + bonds_a + loans_0
    dep_a = dep_0
    lev_a = assets_a / pl_0
    assert abs(res_a - 100.0) < 1e-12
    assert abs(bonds_a - 100.0) < 1e-12
    assert abs(assets_a - 500.0) < 1e-12
    assert abs(dep_a - 450.0) < 1e-12
    assert abs(lev_a - 10.0) < 1e-12

    # (b) Concessão de R$ 60 bi em novos empréstimos (criação endógena de depósitos)
    loans_b = loans_0 + op
    dep_b = dep_0 + op
    assets_b = res_0 + bonds_0 + loans_b
    lev_b = assets_b / pl_0
    assert abs(loans_b - 360.0) < 1e-12
    assert abs(dep_b - 510.0) < 1e-12
    assert abs(assets_b - 560.0) < 1e-12
    assert abs(lev_b - 11.2) < 1e-12

    # (c) Transferência fiscal direta de R$ 60 bi creditada nas contas das famílias
    res_c = res_0 + op
    dep_c = dep_0 + op
    assets_c = res_c + bonds_0 + loans_0
    lev_c = assets_c / pl_0
    assert abs(assets_c - 560.0) < 1e-12
    assert abs(dep_c - 510.0) < 1e-12
    assert abs(lev_c - 11.2) < 1e-12


def verify_ex_04() -> None:
    """Ex 4: números de apoio ao claim_eval sobre QE e inflação 2021-2022."""
    # Média simples do CPI anual nas amostras 2010, 2012, 2015, 2018, 2020 (< 2%)
    cpi_post_2008 = [1.6, 2.1, 0.1, 2.4, 1.2]
    avg_post_2008 = sum(cpi_post_2008) / len(cpi_post_2008)
    assert abs(round(avg_post_2008, 2) - 1.48) < 1e-12
    assert avg_post_2008 < 2.0

    # Salto do CPI de 2020 (1,2%) para 2022 (8,0%): +6,8 p.p.
    jump_cpi = 8.0 - 1.2
    assert abs(round(jump_cpi, 1) - 6.8) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap09.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_chart_fed_zlb()
    verify_worked_qe()
    ex01_real = verify_ex_01()
    ex02_delta = verify_ex_02()
    verify_ex_03()
    verify_ex_04()

    validate_env_numeric_checks({
        "cap09-ex-01": ex01_real,
        "cap09-ex-02": ex02_delta,
    })
    print("cap09_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
