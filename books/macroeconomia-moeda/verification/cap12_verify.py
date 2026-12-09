from __future__ import annotations

import json
import os


def real_exchange_rate(e_nom: float, p_foreign: float, p_domestic: float) -> float:
    """Calcula a taxa de cambio real: varepsilon = E * (P* / P)."""
    return e_nom * (p_foreign / p_domestic)


def uip_domestic_rate(
    i_foreign_pct: float,
    e_spot: float,
    e_expected: float,
    risk_premium_pct: float,
) -> float:
    """Paridade descoberta de juros (aproximada, Eq. 12.2) em % a.a.:
    i ≈ i* + ((E^e - E) / E) * 100 + rho.
    """
    exp_depr_pct = ((e_expected - e_spot) / e_spot) * 100.0
    return i_foreign_pct + exp_depr_pct + risk_premium_pct


def uip_spot_from_rates(
    i_domestic_pct: float,
    i_foreign_pct: float,
    e_expected: float,
    risk_premium_pct: float,
) -> float:
    """Inverte a Eq. (12.2) para obter o cambio a vista E dado i, i*, rho e E^e:
    (E^e - E) / E = (i - i* - rho) / 100  =>  E = E^e / (1 + d), onde d = (i - i* - rho) / 100.
    """
    d = (i_domestic_pct - i_foreign_pct - risk_premium_pct) / 100.0
    return e_expected / (1.0 + d)


def verify_prose_and_checkpoints() -> None:
    """Valida contas da prosa (Secoes 1-4) e do checkpoint cap12-chk-cambio-real."""
    # Secao 1: exemplos numericos da identidade do balanco de pagamentos (CC + CF + dR = 0)
    cc = -40.0
    cf_deficit_reserves = 25.0
    dr_sell = -(cc + cf_deficit_reserves)  # +15 bi (venda de reservas)
    assert abs(dr_sell - 15.0) < 1e-12
    assert abs(cc + cf_deficit_reserves + dr_sell) < 1e-12

    cf_surplus_reserves = 55.0
    dr_buy = -(cc + cf_surplus_reserves)  # -15 bi (acumulo de reservas)
    assert abs(dr_buy - (-15.0)) < 1e-12
    assert abs(cc + cf_surplus_reserves + dr_buy) < 1e-12

    # Checkpoint 1 (cap12-chk-cambio-real): E fixo, pi_dom = 12%, pi_ext = 2%
    eps_ratio = 1.02 / 1.12
    pct_change = (eps_ratio - 1.0) * 100.0
    assert abs(round(eps_ratio, 4) - 0.9107) < 1e-12
    assert abs(round(pct_change, 2) - (-8.93)) < 1e-12


def verify_worked_cambio() -> None:
    """Valida o worked_example cap12-ex-cambio-real-paridade."""
    # Estado inicial (ano 0)
    e0 = 1.00
    p0 = 100.0
    p0_star = 100.0
    eps0 = real_exchange_rate(e0, p0_star, p0)
    assert abs(eps0 - 1.00) < 1e-12

    # Passo 1: E1 = 1,00 fixo, inflacao domestica 25% (P1=125), externa 3% (P1*=103)
    e1 = 1.00
    p1 = 125.0
    p1_star = 103.0
    eps1 = real_exchange_rate(e1, p1_star, p1)
    eps_change_pct = ((eps1 - eps0) / eps0) * 100.0
    assert abs(eps1 - 0.824) < 1e-12
    assert abs(eps_change_pct - (-17.6)) < 1e-12

    # Passo 2: ancora crivel (E^e = E1 = 1,00), i* = 5,0%, rho = 2,5%
    i_star = 5.0
    rho = 2.5
    i_credible = uip_domestic_rate(i_star, e1, e1, rho)
    assert abs(i_credible - 7.5) < 1e-12

    # Passo 3 (faded): mercado passa a esperar E^e = 1,15
    e_exp_attack = 1.15
    exp_depr_pct = ((e_exp_attack - e1) / e1) * 100.0
    i_attack = uip_domestic_rate(i_star, e1, e_exp_attack, rho)
    assert abs(exp_depr_pct - 15.0) < 1e-12
    assert abs(i_attack - 22.5) < 1e-12


def verify_ex_01() -> float:
    """Ex 1 (intercalado cap01 + cap12): balanco de pagamentos e reservas."""
    exports = 310.0
    imports = 260.0
    trade_balance = exports - imports
    assert abs(trade_balance - 50.0) < 1e-12

    services_income = -85.0
    current_account = trade_balance + services_income
    assert abs(current_account - (-35.0)) < 1e-12

    financial_account = 20.0
    reserves_financing = -(current_account + financial_account)
    assert abs(reserves_financing - 15.0) < 1e-12
    assert abs(current_account + financial_account + reserves_financing) < 1e-12

    # Armadilhas (traps)
    trap_trade_only = trade_balance  # 50
    assert abs(trap_trade_only - 50.0) < 1e-12
    trap_sign_error = abs(current_account)  # 35
    assert abs(trap_sign_error - 35.0) < 1e-12
    trap_add_financial = current_account + financial_account  # -15
    assert abs(trap_add_financial - (-15.0)) < 1e-12
    trap_add_abs_services = trade_balance + abs(services_income)  # 135
    assert abs(trap_add_abs_services - 135.0) < 1e-12

    return current_account


def verify_ex_02() -> float:
    """Ex 2 (intercalado cap08 + cap12): desvalorizacao real apos ancora cambial."""
    e0, p0, p0_star = 2.00, 100.0, 100.0
    e1, p1, p1_star = 2.75, 110.0, 104.0

    eps0 = real_exchange_rate(e0, p0_star, p0)
    eps1 = real_exchange_rate(e1, p1_star, p1)
    assert abs(eps0 - 2.00) < 1e-12
    assert abs(eps1 - 2.60) < 1e-12

    real_depr_pct = ((eps1 - eps0) / eps0) * 100.0
    nom_depr_pct = ((e1 - e0) / e0) * 100.0
    assert abs(real_depr_pct - 30.0) < 1e-12
    assert abs(nom_depr_pct - 37.5) < 1e-12

    # Conferencia multiplicativa do sanity_check
    factor_check = (1.0 + nom_depr_pct / 100.0) * (1.04 / 1.10)
    assert abs(factor_check - 1.30) < 1e-12

    # Armadilhas (traps)
    trap_nominal = nom_depr_pct  # 37.5
    assert abs(trap_nominal - 37.5) < 1e-12
    trap_level = eps1  # 2.6
    assert abs(trap_level - 2.6) < 1e-12
    trap_linear = nom_depr_pct - (10.0 - 4.0)  # 31.5
    assert abs(trap_linear - 31.5) < 1e-12
    eps1_inverted = e1 * (p1 / p1_star)
    trap_inverted_pct = ((eps1_inverted - eps0) / eps0) * 100.0  # 45.43...
    assert abs(round(trap_inverted_pct, 1) - 45.4) < 1e-12

    return round(real_depr_pct, 1)


def verify_ex_03() -> None:
    """Ex 3 (intercalado cap07 + cap12): estatica comparativa na paridade de juros."""
    # (a) Estado inicial
    i_star_0 = 4.0
    rho_0 = 2.0
    e_0 = 5.00
    e_exp = 5.15

    exp_depr_0 = ((e_exp - e_0) / e_0) * 100.0
    i_0 = uip_domestic_rate(i_star_0, e_0, e_exp, rho_0)
    assert abs(exp_depr_0 - 3.0) < 1e-12
    assert abs(i_0 - 9.0) < 1e-12

    # (b) Choque: i* = 5,5%, rho = 3,0%, mantendo i = 9,0% e E^e = 5,15
    i_star_1 = 5.5
    rho_1 = 3.0
    d_new_pct = i_0 - i_star_1 - rho_1
    assert abs(d_new_pct - 0.5) < 1e-12

    e_new = uip_spot_from_rates(i_0, i_star_1, e_exp, rho_1)
    assert abs(round(e_new, 4) - 5.1244) < 1e-12
    assert abs(round(e_new, 2) - 5.12) < 1e-12

    spot_depr_pct = ((e_new - e_0) / e_0) * 100.0
    assert abs(round(spot_depr_pct, 2) - 2.49) < 1e-12

    # Sanity check: recuperar i = 9,0% com E = 5,1244
    i_check = uip_domestic_rate(i_star_1, e_new, e_exp, rho_1)
    assert abs(i_check - 9.0) < 1e-12

    # (c) Manter E = 5,00 e E^e = 5,15 sob novo choque
    i_new_peg = uip_domestic_rate(i_star_1, e_0, e_exp, rho_1)
    assert abs(i_new_peg - 11.5) < 1e-12
    assert abs((i_new_peg - i_0) - 2.5) < 1e-12


def verify_ex_04() -> None:
    """Ex 4 (claim_eval cap07 + cap08 + cap12): contas de apoio sobre cambio fixo por lei."""
    # Diferencial de juros se cortar Selic para 4,0% com i*=5,0% e rho=2,5%
    i_required = uip_domestic_rate(5.0, 4.0, 4.0, 2.5)
    assert abs(i_required - 7.5) < 1e-12
    spread_cut = 4.0 - i_required
    assert abs(spread_cut - (-3.5)) < 1e-12

    # Apreciacao real anual e acumulada em 3 anos sob pi_dom=8,0% e pi_ext=2,5% com E fixo
    annual_factor = 1.025 / 1.08
    annual_apprec_pct = (annual_factor - 1.0) * 100.0
    three_yr_apprec_pct = (annual_factor**3 - 1.0) * 100.0
    assert abs(round(annual_apprec_pct, 2) - (-5.09)) < 1e-12
    assert abs(round(three_yr_apprec_pct, 2) - (-14.51)) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap12.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_prose_and_checkpoints()
    verify_worked_cambio()
    ex01_cc = verify_ex_01()
    ex02_real_depr = verify_ex_02()
    verify_ex_03()
    verify_ex_04()

    validate_env_numeric_checks({
        "cap12-ex-01": ex01_cc,
        "cap12-ex-02": ex02_real_depr,
    })
    print("cap12_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
