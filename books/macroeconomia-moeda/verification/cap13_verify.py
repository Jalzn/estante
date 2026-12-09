from __future__ import annotations

import json
import os


def classify_minsky(cash_flow: float, debt: float, interest_rate_pct: float, principal_due: float) -> str:
    """Classifica uma firma na tipologia de Minsky (hedge, especulativa ou ponzi)."""
    interest = debt * (interest_rate_pct / 100.0)
    total_service = interest + principal_due
    if cash_flow >= total_service - 1e-12:
        return "hedge"
    if cash_flow >= interest - 1e-12:
        return "especulativa"
    return "ponzi"


def critical_loss_pct(leverage: float) -> float:
    """Retorna a perda percentual critica nos ativos (1/L) que zera o patrimonio liquido."""
    return (1.0 / leverage) * 100.0


def verify_prose_and_checkpoints() -> None:
    """Valida contas da prosa e do checkpoint cap13-chk-classificacao-minsky."""
    # Checkpoint 1 (cap13-chk-classificacao-minsky):
    # Fluxo de caixa = R$ 12 mi, divida = R$ 100 mi, principal anual = R$ 10 mi
    cash_flow = 12.0
    debt = 100.0
    principal = 10.0

    # A 8%: juros = 8 mi, servico total = 18 mi -> especulativa
    interest_8 = debt * 0.08
    service_8 = interest_8 + principal
    assert abs(interest_8 - 8.0) < 1e-12
    assert abs(service_8 - 18.0) < 1e-12
    assert classify_minsky(cash_flow, debt, 8.0, principal) == "especulativa"

    # A 14%: juros = 14 mi > 12 mi -> ponzi
    interest_14 = debt * 0.14
    assert abs(interest_14 - 14.0) < 1e-12
    assert classify_minsky(cash_flow, debt, 14.0, principal) == "ponzi"

    # Secao 2 (Eq. 13.1 — deflacao de divida): P cai 25% (1,00 -> 0,75) => D_real sobe 33,3%
    d_real_factor = 1.0 / 0.75
    d_real_increase_pct = (d_real_factor - 1.0) * 100.0
    assert abs(round(d_real_factor, 3) - 1.333) < 1e-12
    assert abs(round(d_real_increase_pct, 1) - 33.3) < 1e-12


def verify_worked_minsky() -> None:
    """Valida o worked_example cap13-ex-minsky-alavancagem."""
    # Parte A: banco de investimento com L = 30
    assets = 600.0
    liabilities = 580.0
    equity = assets - liabilities
    assert abs(equity - 20.0) < 1e-12

    leverage = assets / equity
    assert abs(leverage - 30.0) < 1e-12

    crit_pct = critical_loss_pct(leverage)
    assert abs(round(crit_pct, 2) - 3.33) < 1e-12

    # Perda de 4,0% nos ativos (US$ 24 bi)
    loss_4pct = assets * 0.04
    new_assets = assets - loss_4pct
    new_equity = new_assets - liabilities
    assert abs(loss_4pct - 24.0) < 1e-12
    assert abs(new_assets - 576.0) < 1e-12
    assert abs(new_equity - (-4.0)) < 1e-12

    # Parte B: tres empresas (Alfa=20, Beta=15, Gama=6), divida=100, principal=10
    debt = 100.0
    principal = 10.0
    firms = {"Alfa": 20.0, "Beta": 15.0, "Gama": 6.0}

    # Passo 2: juros a 4,0% -> juros=4, servico total=14
    interest_4 = debt * 0.04
    service_4 = interest_4 + principal
    assert abs(interest_4 - 4.0) < 1e-12
    assert abs(service_4 - 14.0) < 1e-12
    assert classify_minsky(firms["Alfa"], debt, 4.0, principal) == "hedge"
    assert classify_minsky(firms["Beta"], debt, 4.0, principal) == "hedge"
    assert classify_minsky(firms["Gama"], debt, 4.0, principal) == "especulativa"

    # Passo 3 (faded): juros a 8,0% -> juros=8, servico total=18
    interest_8 = debt * 0.08
    service_8 = interest_8 + principal
    assert abs(interest_8 - 8.0) < 1e-12
    assert abs(service_8 - 18.0) < 1e-12
    assert classify_minsky(firms["Alfa"], debt, 8.0, principal) == "hedge"
    assert classify_minsky(firms["Beta"], debt, 8.0, principal) == "especulativa"
    assert classify_minsky(firms["Gama"], debt, 8.0, principal) == "ponzi"

    # Necessidade de rolagem de Beta e deficit de Gama a 8,0%
    beta_rollover = service_8 - firms["Beta"]
    gama_interest_deficit = interest_8 - firms["Gama"]
    gama_total_new_debt = service_8 - firms["Gama"]
    assert abs(beta_rollover - 3.0) < 1e-12
    assert abs(gama_interest_deficit - 2.0) < 1e-12
    assert abs(gama_total_new_debt - 12.0) < 1e-12


def verify_ex_01() -> float:
    """Ex 1 (intercalado cap05 + cap13): alavancagem bancaria e colchao de Basileia III."""
    assets = 250.0
    l_alfa = 25.0
    l_beta = 10.0

    # (a) Patrimonio liquido inicial e perda critica
    eq_alfa_0 = assets / l_alfa
    liab_alfa = assets - eq_alfa_0
    crit_alfa = critical_loss_pct(l_alfa)
    assert abs(eq_alfa_0 - 10.0) < 1e-12
    assert abs(liab_alfa - 240.0) < 1e-12
    assert abs(crit_alfa - 4.0) < 1e-12

    eq_beta_0 = assets / l_beta
    liab_beta = assets - eq_beta_0
    crit_beta = critical_loss_pct(l_beta)
    assert abs(eq_beta_0 - 25.0) < 1e-12
    assert abs(liab_beta - 225.0) < 1e-12
    assert abs(crit_beta - 10.0) < 1e-12

    # (b) Queda de 6,0% nos ativos
    loss = assets * 0.06
    new_assets = assets - loss
    assert abs(loss - 15.0) < 1e-12
    assert abs(new_assets - 235.0) < 1e-12

    eq_alfa_1 = eq_alfa_0 - loss
    eq_beta_1 = eq_beta_0 - loss
    assert abs(eq_alfa_1 - (-5.0)) < 1e-12
    assert abs(eq_beta_1 - 10.0) < 1e-12

    # Sanity check pela conta-T
    assert abs((new_assets - liab_alfa) - eq_alfa_1) < 1e-12
    assert abs((new_assets - liab_beta) - eq_beta_1) < 1e-12

    # Armadilhas (traps)
    trap_sign = abs(eq_alfa_1)  # 5.0
    assert abs(trap_sign - 5.0) < 1e-12
    trap_beta_or_init = eq_beta_1  # 10.0
    assert abs(trap_beta_or_init - 10.0) < 1e-12
    trap_loss_on_equity = eq_alfa_0 * (1.0 - 0.06)  # 9.4
    assert abs(trap_loss_on_equity - 9.4) < 1e-12
    trap_gross_loss = -loss  # -15.0
    assert abs(trap_gross_loss - (-15.0)) < 1e-12

    return eq_alfa_1


def verify_ex_02() -> float:
    """Ex 2 (intercalado cap06 + cap13): corrida no shadow banking e fire sale."""
    assets_0 = 120.0
    liab_0 = 114.0
    eq_0 = assets_0 - liab_0
    assert abs(eq_0 - 6.0) < 1e-12
    assert abs((assets_0 / eq_0) - 20.0) < 1e-12

    cash_needed = 40.0
    haircut = 0.20
    sale_price_ratio = 1.0 - haircut  # 0.80

    # (a) Valor contabil V a liquidar
    book_sold = cash_needed / sale_price_ratio
    assert abs(book_sold - 50.0) < 1e-12

    # (b) Prejuizo realizado e novo PL
    realized_loss = book_sold - cash_needed
    eq_1 = eq_0 - realized_loss
    assert abs(realized_loss - 10.0) < 1e-12
    assert abs(eq_1 - (-4.0)) < 1e-12

    # Sanity check pela conta-T final
    assets_1 = assets_0 - book_sold
    liab_1 = liab_0 - cash_needed
    assert abs(assets_1 - 70.0) < 1e-12
    assert abs(liab_1 - 74.0) < 1e-12
    assert abs((assets_1 - liab_1) - eq_1) < 1e-12

    # Conferencia do common_pitfall: vender US$ 48 bi rende apenas US$ 38,4 bi
    assert abs(48.0 * sale_price_ratio - 38.4) < 1e-12

    # Armadilhas (traps)
    trap_20pct_of_cash = eq_0 - (haircut * cash_needed)  # 6 - 8 = -2.0
    assert abs(trap_20pct_of_cash - (-2.0)) < 1e-12
    trap_sign = abs(eq_1)  # 4.0
    assert abs(trap_sign - 4.0) < 1e-12
    trap_only_loss = -realized_loss  # -10.0
    assert abs(trap_only_loss - (-10.0)) < 1e-12
    trap_all_assets = eq_0 - (haircut * assets_0)  # 6 - 24 = -18.0
    assert abs(trap_all_assets - (-18.0)) < 1e-12

    return eq_1


def verify_ex_03() -> None:
    """Ex 3 (variation_chain cap02 + cap12 + cap13): deflacao de divida e Minsky."""
    debt = 80.0
    principal = 8.0
    cf_0 = 15.0

    # (a) Estado inicial: i = 5,0%
    interest_0 = debt * 0.05
    service_0 = interest_0 + principal
    ratio_0 = debt / cf_0
    assert abs(interest_0 - 4.0) < 1e-12
    assert abs(service_0 - 12.0) < 1e-12
    assert abs(round(ratio_0, 2) - 5.33) < 1e-12
    assert classify_minsky(cf_0, debt, 5.0, principal) == "hedge"

    # (b) Deflacao de 25% no fluxo de caixa nominal
    cf_1 = cf_0 * 0.75
    ratio_1 = debt / cf_1
    real_burden_increase_pct = ((ratio_1 / ratio_0) - 1.0) * 100.0
    assert abs(cf_1 - 11.25) < 1e-12
    assert abs(round(ratio_1, 2) - 7.11) < 1e-12
    assert abs(round(real_burden_increase_pct, 1) - 33.3) < 1e-12
    assert abs((1.0 / 0.75) - (4.0 / 3.0)) < 1e-12
    assert classify_minsky(cf_1, debt, 5.0, principal) == "especulativa"

    # (c) Aperto de juros para 15,0% sobre a mesma divida de R$ 80 mi
    interest_2 = debt * 0.15
    interest_deficit = interest_2 - cf_1
    total_gap = (interest_2 + principal) - cf_1
    assert abs(interest_2 - 12.0) < 1e-12
    assert abs(interest_deficit - 0.75) < 1e-12
    assert abs(total_gap - 8.75) < 1e-12
    assert classify_minsky(cf_1, debt, 15.0, principal) == "ponzi"


def verify_ex_04() -> None:
    """Ex 4 (claim_eval cap06 + cap09 + cap13): contas de apoio sobre alavancagem."""
    crit_30 = critical_loss_pct(30.0)
    crit_10 = critical_loss_pct(10.0)
    assert abs(round(crit_30, 2) - 3.33) < 1e-12
    assert abs(crit_10 - 10.0) < 1e-12
    assert abs((crit_10 / crit_30) - 3.0) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap13.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_worked_minsky()
    ex01_eq_alfa = verify_ex_01()
    ex02_eq_shadow = verify_ex_02()
    verify_ex_03()
    verify_ex_04()

    validate_env_numeric_checks({
        "cap13-ex-01": ex01_eq_alfa,
        "cap13-ex-02": ex02_eq_shadow,
    })
    print("cap13_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
