from __future__ import annotations

import json
import os


def fisher_exact(i_pct: float, pi_pct: float) -> float:
    """Calcula a taxa real exata em % a partir de taxa nominal e inflação em %."""
    return ((1.0 + i_pct / 100.0) / (1.0 + pi_pct / 100.0) - 1.0) * 100.0


def verify_prose_numbers() -> None:
    """Valida todos os cálculos numéricos citados na prosa do Capítulo 05."""
    # Banco alavancado L = 12: razão de capital 1/12 ~ 8,33%
    leverage = 12.0
    cap_ratio_pct = (1.0 / leverage) * 100.0
    assert abs(round(cap_ratio_pct, 2) - 8.33) < 1e-12

    # Perda de 8,5% nos ativos com L = 12 -> 102% do patrimônio líquido destruído
    loss_pct = 8.5
    equity_hit_pct = leverage * loss_pct
    assert abs(equity_hit_pct - 102.0) < 1e-12
    remaining_assets_pct = 100.0 - loss_pct
    assert abs(remaining_assets_pct - 91.5) < 1e-12

    # Simetria de retorno na bonança: ROA 1,5% com L = 12 -> ROE 18,0%
    roa_pct = 1.5
    roe_pct = leverage * roa_pct
    assert abs(roe_pct - 18.0) < 1e-12


def verify_worked_balanco() -> None:
    """Valida todos os passos do worked_example cap05-ex-balanco-alavancagem."""
    # Passo 1: Balanço inicial do Banco Horizonte (R$ milhões)
    reserves_0 = 50.0
    bonds_0 = 100.0
    loans_0 = 250.0
    assets_0 = reserves_0 + bonds_0 + loans_0
    deposits_0 = 360.0
    equity_0 = 40.0
    assert abs(assets_0 - 400.0) < 1e-12
    assert abs(deposits_0 + equity_0 - assets_0) < 1e-12

    lev_0 = assets_0 / equity_0
    cap_0_pct = (equity_0 / assets_0) * 100.0
    assert abs(lev_0 - 10.0) < 1e-12
    assert abs(cap_0_pct - 10.0) < 1e-12

    # Passo 2: Concessão de R$ 100 milhões em novos empréstimos
    new_loans = 100.0
    loans_1 = loans_0 + new_loans
    deposits_1 = deposits_0 + new_loans
    assets_1 = reserves_0 + bonds_0 + loans_1
    equity_1 = equity_0
    assert abs(loans_1 - 350.0) < 1e-12
    assert abs(deposits_1 - 460.0) < 1e-12
    assert abs(assets_1 - 500.0) < 1e-12
    assert abs(deposits_1 + equity_1 - assets_1) < 1e-12

    lev_1 = assets_1 / equity_1
    cap_1_pct = (equity_1 / assets_1) * 100.0
    assert abs(lev_1 - 12.5) < 1e-12
    assert abs(cap_1_pct - 8.0) < 1e-12

    # Passo 3 (faded): Inadimplência de 10% sobre a carteira de empréstimos (R$ 350 milhões)
    default_rate = 0.10
    loss = default_rate * loans_1
    assert abs(loss - 35.0) < 1e-12

    loans_2 = loans_1 - loss
    assets_2 = assets_1 - loss
    deposits_2 = deposits_1
    equity_2 = assets_2 - deposits_2
    assert abs(loans_2 - 315.0) < 1e-12
    assert abs(assets_2 - 465.0) < 1e-12
    assert abs(equity_2 - 5.0) < 1e-12
    assert equity_2 > 0.0  # formalmente solvente

    lev_2 = assets_2 / equity_2
    cap_2_pct = (equity_2 / assets_2) * 100.0
    assert abs(lev_2 - 93.0) < 1e-12
    assert abs(round(cap_2_pct, 2) - 1.08) < 1e-12

    # Takeaway: perda de 35 sobre 500 = 7,0% do ativo; destruiu 35/40 = 87,5% do PL
    loss_share_assets_pct = (loss / assets_1) * 100.0
    equity_destroyed_pct = (loss / equity_1) * 100.0
    assert abs(loss_share_assets_pct - 7.0) < 1e-12
    assert abs(equity_destroyed_pct - 87.5) < 1e-12


def verify_checkpoint_02() -> float:
    """Valida o checkpoint cap05-chk-limiar-insolvencia e suas armadilhas."""
    assets_bn = 200.0
    leverage = 20.0
    equity_bn = assets_bn / leverage
    assert abs(equity_bn - 10.0) < 1e-12

    loss_threshold_pct = (1.0 / leverage) * 100.0
    assert abs(loss_threshold_pct - 5.0) < 1e-12
    assert abs((equity_bn / assets_bn) * 100.0 - 5.0) < 1e-12

    # Armadilhas
    assert abs(leverage - 20.0) < 1e-12
    assert abs(equity_bn - 10.0) < 1e-12
    assert abs((1.0 / leverage) - 0.05) < 1e-12

    return loss_threshold_pct


def verify_ex_01() -> float:
    """Ex 1: Patrimônio líquido, alavancagem e limiar de insolvência."""
    assets = 750.0
    liabilities = 690.0
    equity = assets - liabilities
    assert abs(equity - 60.0) < 1e-12

    leverage = assets / equity
    assert abs(leverage - 12.5) < 1e-12

    critical_loss_pct = (equity / assets) * 100.0
    assert abs(critical_loss_pct - 8.0) < 1e-12
    # Via alternativa: 1 / L
    assert abs((1.0 / leverage) * 100.0 - 8.0) < 1e-12
    # Sanity check: perda de 8% de 750 = 60
    assert abs(0.08 * assets - 60.0) < 1e-12
    assert abs((assets - 60.0) - liabilities) < 1e-12

    # Armadilhas
    trap_leverage = leverage
    assert abs(trap_leverage - 12.5) < 1e-12
    trap_div_liab = (equity / liabilities) * 100.0
    assert abs(round(trap_div_liab, 2) - 8.70) < 1e-12
    trap_equity_abs = equity
    assert abs(trap_equity_abs - 60.0) < 1e-12
    trap_decimal = equity / assets
    assert abs(trap_decimal - 0.08) < 1e-12

    return critical_loss_pct


def verify_ex_02() -> float:
    """Ex 2: Expansão do crédito, calote de 5% e razão de capital final."""
    reserves = 100.0
    loans_0 = 500.0
    deposits_0 = 540.0
    equity_0 = 60.0
    assets_0 = reserves + loans_0
    assert abs(assets_0 - 600.0) < 1e-12
    assert abs(deposits_0 + equity_0 - assets_0) < 1e-12
    assert abs(assets_0 / equity_0 - 10.0) < 1e-12

    # Janeiro: +200 milhões em novos empréstimos e depósitos
    loans_1 = loans_0 + 200.0
    deposits_1 = deposits_0 + 200.0
    assets_1 = reserves + loans_1
    equity_1 = equity_0
    assert abs(loans_1 - 700.0) < 1e-12
    assert abs(deposits_1 - 740.0) < 1e-12
    assert abs(assets_1 - 800.0) < 1e-12
    assert abs(round(assets_1 / equity_1, 2) - 13.33) < 1e-12
    assert abs((equity_1 / assets_1) * 100.0 - 7.50) < 1e-12

    # Junho: inadimplência de 5% sobre a carteira de empréstimos (700)
    loss = 0.05 * loans_1
    assert abs(loss - 35.0) < 1e-12
    loans_2 = loans_1 - loss
    assets_2 = reserves + loans_2
    equity_2 = equity_1 - loss
    assert abs(loans_2 - 665.0) < 1e-12
    assert abs(assets_2 - 765.0) < 1e-12
    assert abs(equity_2 - 25.0) < 1e-12
    assert abs(deposits_1 + equity_2 - assets_2) < 1e-12

    cap_ratio_final = (equity_2 / assets_2) * 100.0
    expected = round(cap_ratio_final, 2)
    assert abs(expected - 3.27) < 1e-12

    lev_2 = assets_2 / equity_2
    assert abs(lev_2 - 30.6) < 1e-12

    # Armadilhas
    # Trap 1: 5% sobre ativo total (800) -> perda 40, PL 20, Ativo 760 -> 2,63%
    trap_on_assets = ((equity_1 - 0.05 * assets_1) / (assets_1 - 0.05 * assets_1)) * 100.0
    assert abs(round(trap_on_assets, 2) - 2.63) < 1e-12
    # Trap 2: dividir PL final (25) pelo ativo antigo (800) -> 3,125%
    trap_old_denom = (equity_2 / assets_1) * 100.0
    assert abs(trap_old_denom - 3.125) < 1e-12
    # Trap 3: 5% sobre empréstimos iniciais (500) -> perda 25, PL 35, Ativo 775 -> 4,52%
    trap_old_loans = ((equity_1 - 0.05 * loans_0) / (assets_1 - 0.05 * loans_0)) * 100.0
    assert abs(round(trap_old_loans, 2) - 4.52) < 1e-12
    # Trap 4: informar alavancagem final 30,6
    assert abs(lev_2 - 30.6) < 1e-12

    return expected


def verify_ex_03() -> None:
    """Ex 3: Intercalação cap02 + cap05 (alavancagem, retorno nominal e Fisher)."""
    assets = 1000.0
    liabilities = 900.0
    equity = 100.0
    leverage = assets / equity
    assert abs(leverage - 10.0) < 1e-12

    i_assets = 10.0
    i_liab = 8.0
    interest_income = (i_assets / 100.0) * assets
    interest_expense = (i_liab / 100.0) * liabilities
    net_interest = interest_income - interest_expense
    assert abs(interest_income - 100.0) < 1e-12
    assert abs(interest_expense - 72.0) < 1e-12
    assert abs(net_interest - 28.0) < 1e-12

    roe_nom_pct = (net_interest / equity) * 100.0
    assert abs(roe_nom_pct - 28.0) < 1e-12
    # Via alternativa: i_A + (L - 1) * (i_A - i_P)
    roe_alt_pct = i_assets + (leverage - 1.0) * (i_assets - i_liab)
    assert abs(roe_alt_pct - 28.0) < 1e-12

    # (b) Fisher exata com pi = 6,0%
    pi_pct = 6.0
    r_dep = fisher_exact(i_liab, pi_pct)
    r_acion = fisher_exact(roe_nom_pct, pi_pct)
    assert abs(round(r_dep, 2) - 1.89) < 1e-12
    assert abs(round(r_acion, 2) - 20.75) < 1e-12

    # (c) Calote de R$ 35 milhões superando lucro de juros de R$ 28 milhões
    credit_loss = 35.0
    net_result = net_interest - credit_loss
    assert abs(net_result - (-7.0)) < 1e-12
    assets_end = assets + net_result
    equity_end = assets_end - liabilities
    assert abs(assets_end - 993.0) < 1e-12
    assert abs(equity_end - 93.0) < 1e-12

    equity_nom_change_pct = ((equity_end - equity) / equity) * 100.0
    assert abs(equity_nom_change_pct - (-7.0)) < 1e-12
    equity_real_change_pct = fisher_exact(equity_nom_change_pct, pi_pct)
    assert abs(round(equity_real_change_pct, 2) - (-12.26)) < 1e-12

    lev_end = assets_end / equity_end
    assert abs(round(lev_end, 2) - 10.68) < 1e-12


def verify_ex_04() -> None:
    """Ex 4: Checagem contábil de suporte ao claim_eval (PL constante e teto de Basileia)."""
    equity = 40.0
    delta_loan = 100.0
    delta_deposit = 100.0
    delta_equity = delta_loan - delta_deposit
    assert abs(delta_equity - 0.0) < 1e-12

    # Piso de Basileia de 8% impõe teto rígido de ativos ponderados
    basel_min_ratio = 0.08
    max_rwa = equity / basel_min_ratio
    assert abs(max_rwa - 500.0) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap05.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_prose_numbers()
    verify_worked_balanco()
    chk02_threshold = verify_checkpoint_02()
    ex01_threshold = verify_ex_01()
    ex02_cap_ratio = verify_ex_02()
    verify_ex_03()
    verify_ex_04()

    validate_env_numeric_checks({
        "cap05-chk-limiar-insolvencia": chk02_threshold,
        "cap05-ex-01": ex01_threshold,
        "cap05-ex-02": ex02_cap_ratio,
    })
    print("cap05_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
