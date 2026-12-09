from __future__ import annotations

import json
import os


def bond_price(face: float, rate_pct: float, years: int) -> float:
    """Calcula o preço de um título zero-cupom: P = F / (1 + i)^n."""
    i = rate_pct / 100.0
    return face / ((1.0 + i) ** years)


def fisher_exact(i_pct: float, pi_pct: float) -> float:
    """Calcula a taxa de juros real exata em % a partir de i e pi em %."""
    i = i_pct / 100.0
    pi = pi_pct / 100.0
    return ((1.0 + i) / (1.0 + pi) - 1.0) * 100.0


def verify_opening_and_prose() -> None:
    """Valida os números e casos extremos citados na prosa do Capítulo 06."""
    # Caso extremo da Eq. (6.1): F = 100, i sobe de 2% para 5%
    p_1y_2 = bond_price(100.0, 2.0, 1)
    p_1y_5 = bond_price(100.0, 5.0, 1)
    drop_1y_pct = (1.0 - p_1y_5 / p_1y_2) * 100.0
    assert abs(round(p_1y_2, 2) - 98.04) < 1e-12
    assert abs(round(p_1y_5, 2) - 95.24) < 1e-12
    assert abs(round(drop_1y_pct, 2) - 2.86) < 1e-12

    p_10y_2 = bond_price(100.0, 2.0, 10)
    p_10y_5 = bond_price(100.0, 5.0, 10)
    drop_10y_pct = (1.0 - p_10y_5 / p_10y_2) * 100.0
    assert abs(round(p_10y_2, 2) - 82.03) < 1e-12
    assert abs(round(p_10y_5, 2) - 61.39) < 1e-12
    assert abs(round(drop_10y_pct, 2) - 25.16) < 1e-12

    # Razão de sensibilidade: queda em 10 anos é quase 9x maior que em 1 ano
    sensitivity_ratio = drop_10y_pct / drop_1y_pct
    assert 8.7 < sensitivity_ratio < 8.9


def verify_chart_titulo_juros() -> None:
    """Valida a série sintética calibrada do gráfico cap06-chart-titulo-juros."""
    rates_pct = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    expected_1y = [99.01, 98.04, 97.09, 96.15, 95.24, 94.34, 93.46]
    expected_10y = [90.53, 82.03, 74.41, 67.56, 61.39, 55.84, 50.83]

    assert len(rates_pct) == len(expected_1y) == len(expected_10y) == 7
    for r, e1, e10 in zip(rates_pct, expected_1y, expected_10y):
        calc_1y = round(bond_price(100.0, r, 1), 2)
        calc_10y = round(bond_price(100.0, r, 10), 2)
        assert abs(calc_1y - e1) < 1e-12, f"1 ano @ {r}%: esperado {e1}, calculado {calc_1y}"
        assert abs(calc_10y - e10) < 1e-12, f"10 anos @ {r}%: esperado {e10}, calculado {calc_10y}"


def verify_worked_corrida() -> None:
    """Valida o worked_example cap06-ex-iliquidez-vs-insolvencia."""
    # Banco A (Banco Horizonte): Ativo = 100 (Reservas 10, Títulos 10a 20, Empréstimos 70)
    # Passivo + PL = 100 (Depósitos 90, PL 10 -> alavancagem L = 10)
    reserves = 10.0
    bonds_a_init = 20.0
    loans_a = 70.0
    deposits = 90.0
    equity_init = 10.0
    assert abs((reserves + bonds_a_init + loans_a) - (deposits + equity_init)) < 1e-12
    assert abs((reserves + bonds_a_init + loans_a) / equity_init - 10.0) < 1e-12

    # Passo 1: juros sobem de 2% para 5% em títulos zero-cupom de 10 anos
    price_factor = (1.02 / 1.05) ** 10
    loss_pct = (1.0 - price_factor) * 100.0
    assert abs(round(price_factor, 4) - 0.7484) < 1e-12
    assert abs(round(loss_pct, 2) - 25.16) < 1e-12

    bonds_a_mkt = bonds_a_init * price_factor
    loss_a = bonds_a_init - bonds_a_mkt
    assets_a_mkt = reserves + bonds_a_mkt + loans_a
    equity_a_mkt = assets_a_mkt - deposits
    assert abs(round(bonds_a_mkt, 2) - 14.97) < 1e-12
    assert abs(round(loss_a, 2) - 5.03) < 1e-12
    assert abs(round(assets_a_mkt, 2) - 94.97) < 1e-12
    assert abs(round(equity_a_mkt, 2) - 4.97) < 1e-12
    assert equity_a_mkt > 0.0  # solvente

    # Passo 2: saque súbito de 30% dos depósitos = 27 milhões
    withdrawal = 0.30 * deposits
    assert abs(withdrawal - 27.0) < 1e-12
    liquid_available = reserves + bonds_a_mkt
    cash_shortfall = withdrawal - liquid_available
    assert abs(round(liquid_available, 2) - 24.97) < 1e-12
    assert abs(round(cash_shortfall, 2) - 2.03) < 1e-12
    assert cash_shortfall > 0.0  # ilíquido apesar de solvente

    # Passo 3 (faded): Banco B com exposição concentrada (Reservas 10, Títulos 10a 50, Empréstimos 40)
    bonds_b_init = 50.0
    loans_b = 40.0
    assert abs((reserves + bonds_b_init + loans_b) - 100.0) < 1e-12

    bonds_b_mkt = bonds_b_init * price_factor
    loss_b = bonds_b_init - bonds_b_mkt
    assets_b_mkt = reserves + bonds_b_mkt + loans_b
    equity_b_mkt = assets_b_mkt - deposits
    assert abs(round(bonds_b_mkt, 2) - 37.42) < 1e-12
    assert abs(round(loss_b, 2) - 12.58) < 1e-12
    assert abs(round(assets_b_mkt, 2) - 87.42) < 1e-12
    assert abs(round(equity_b_mkt, 2) - (-2.58)) < 1e-12
    assert equity_b_mkt < 0.0  # insolvência real


def verify_checkpoint_02() -> None:
    """Valida os números do checkpoint cap06-chk-solvencia-vs-liquidez."""
    assets_init = 100.0
    deposits = 92.0
    equity_init = 8.0
    assert abs(assets_init - deposits - equity_init) < 1e-12
    shock = 11.0
    assets_after = assets_init - shock
    equity_after = assets_after - deposits
    assert abs(assets_after - 89.0) < 1e-12
    assert abs(equity_after - (-3.0)) < 1e-12
    assert equity_after < 0.0


def verify_ex_01() -> float:
    """Ex 1: título zero-cupom F = 1000, n = 5 anos, juros saltam de 4% para 8%."""
    face = 1000.0
    n = 5
    p0 = bond_price(face, 4.0, n)
    p1 = bond_price(face, 8.0, n)
    assert abs(round(p0, 2) - 821.93) < 1e-12
    assert abs(round(p1, 2) - 680.58) < 1e-12

    drop_pct = ((p0 - p1) / p0) * 100.0
    drop_pct_alt = (1.0 - (1.04 / 1.08) ** n) * 100.0
    assert abs(drop_pct - drop_pct_alt) < 1e-12
    expected = round(drop_pct, 2)
    assert abs(expected - 17.20) < 1e-12

    # Armadilhas (traps)
    trap_linear = (8.0 - 4.0) * n  # 20,0%
    assert abs(trap_linear - 20.0) < 1e-12
    trap_rate_diff = 8.0 - 4.0  # 4,0%
    assert abs(trap_rate_diff - 4.0) < 1e-12
    trap_over_face = ((p0 - p1) / face) * 100.0  # 14,13%
    assert abs(round(trap_over_face, 2) - 14.13) < 1e-12
    trap_over_p1 = ((p0 - p1) / p1) * 100.0  # 20,77%
    assert abs(round(trap_over_p1, 2) - 20.77) < 1e-12

    return expected


def verify_ex_02() -> float:
    """Ex 2 (intercalado cap05 + cap06): fire sale em corrida bancária e alavancagem."""
    reserves = 20.0
    liquid_bonds = 60.0
    loans = 120.0
    assets_init = reserves + liquid_bonds + loans
    deposits_init = 184.0
    equity_init = 16.0
    assert abs(assets_init - 200.0) < 1e-12
    assert abs(assets_init - deposits_init - equity_init) < 1e-12
    leverage_init = assets_init / equity_init
    assert abs(leverage_init - 12.5) < 1e-12

    # Saque de 120 milhões sem emprestador de última instância
    withdrawal = 120.0
    cash_needed_from_loans = withdrawal - reserves - liquid_bonds
    assert abs(cash_needed_from_loans - 40.0) < 1e-12

    # Deságio de 20% -> cada R$ 1,00 contábil gera R$ 0,80 em caixa
    discount = 0.20
    loans_sold_book = cash_needed_from_loans / (1.0 - discount)
    assert abs(loans_sold_book - 50.0) < 1e-12
    fire_sale_loss = loans_sold_book - cash_needed_from_loans
    assert abs(fire_sale_loss - 10.0) < 1e-12

    # Balanço após o pagamento dos saques
    loans_remaining = loans - loans_sold_book
    deposits_after = deposits_init - withdrawal
    equity_after = loans_remaining - deposits_after
    assert abs(loans_remaining - 70.0) < 1e-12
    assert abs(deposits_after - 64.0) < 1e-12
    assert abs(equity_after - 6.0) < 1e-12
    assert abs((equity_init - fire_sale_loss) - equity_after) < 1e-12

    # Nova alavancagem L = Ativo / PL
    leverage_after = loans_remaining / equity_after
    assert abs(round(leverage_after, 2) - 11.67) < 1e-12

    # Armadilhas (traps)
    trap_20pct_of_cash = equity_init - discount * cash_needed_from_loans  # 16 - 8 = 8,0
    assert abs(trap_20pct_of_cash - 8.0) < 1e-12
    trap_loss_only = fire_sale_loss  # 10,0
    assert abs(trap_loss_only - 10.0) < 1e-12
    trap_book_sold = loans_sold_book  # 50,0
    assert abs(trap_book_sold - 50.0) < 1e-12
    trap_all_loans_haircut = equity_init - discount * loans  # 16 - 24 = -8,0
    assert abs(trap_all_loans_haircut - (-8.0)) < 1e-12

    return equity_after


def verify_ex_03() -> None:
    """Ex 3 (intercalado cap02 + cap06): Fisher, salto nominal de juros e títulos de 10 anos."""
    # (a) Juro real ex-post inicial (i = 3%, pi = 2%) e após choque (i = 6%, pi = 7%)
    r0 = fisher_exact(3.0, 2.0)
    r1 = fisher_exact(6.0, 7.0)
    assert abs(round(r0, 2) - 0.98) < 1e-12
    assert abs(round(r1, 2) - (-0.93)) < 1e-12
    assert r1 < r0

    # (b) Queda no preço de títulos prefixados de 10 anos quando i salta de 3% para 6%
    price_factor = (1.03 / 1.06) ** 10
    drop_pct = (1.0 - price_factor) * 100.0
    assert abs(round(price_factor, 4) - 0.7504) < 1e-12
    assert abs(round(drop_pct, 2) - 24.96) < 1e-12


def verify_ex_04() -> None:
    """Ex 4: verificação quantitativa de suporte ao claim_eval (cobertura do seguro de depósitos)."""
    # Conta corporativa de US$ 10 milhões frente ao teto de US$ 250 mil do FDIC
    corporate_deposit = 10_000_000.0
    fdic_cap = 250_000.0
    uninsured_share_pct = ((corporate_deposit - fdic_cap) / corporate_deposit) * 100.0
    assert abs(uninsured_share_pct - 97.5) < 1e-12

    # Conta familiar de R$ 150 mil frente ao teto de R$ 250 mil do FGC -> 100% coberta
    household_deposit = 150_000.0
    fgc_cap = 250_000.0
    assert household_deposit <= fgc_cap


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap06.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_chart_titulo_juros()
    verify_worked_corrida()
    verify_checkpoint_02()
    ex01_drop = verify_ex_01()
    ex02_equity = verify_ex_02()
    verify_ex_03()
    verify_ex_04()

    validate_env_numeric_checks({
        "cap06-ex-01": ex01_drop,
        "cap06-ex-02": ex02_equity,
    })
    print("cap06_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
