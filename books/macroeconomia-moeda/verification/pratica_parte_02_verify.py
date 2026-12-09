from __future__ import annotations

import json
import math
import os


def monetary_base(currency_public: float, bank_reserves: float) -> float:
    """Base monetária: B = C_pub + R."""
    return currency_public + bank_reserves


def m1_aggregate(currency_public: float, demand_deposits: float) -> float:
    """Meios de pagamento restritos: M1 = C_pub + D_vista."""
    return currency_public + demand_deposits


def m2_aggregate(m1: float, time_and_savings: float) -> float:
    """Meios de pagamento amplos: M2 = M1 + D_prazo."""
    return m1 + time_and_savings


def velocity(nominal_gdp: float, money_stock: float) -> float:
    """Velocidade de circulação da moeda: V = Y_nom / M."""
    return nominal_gdp / money_stock


def leverage(assets: float, equity: float) -> float:
    """Razão de alavancagem bancária: L = Ativo / Patrimônio Líquido."""
    return assets / equity


def zero_coupon_price(face_value: float, rate: float, years: int) -> float:
    """Preço de mercado de título prefixado zero-cupom: P = F / (1 + i)^n."""
    return face_value / ((1.0 + rate) ** years)


def zero_coupon_reprice_ratio(rate_old: float, rate_new: float, years: int) -> float:
    """Razão P_1 / P_0 = ((1 + i_0) / (1 + i_1))^n para título zero-cupom."""
    return ((1.0 + rate_old) / (1.0 + rate_new)) ** years


def verify_ex_01() -> float:
    """Ex. 1: criação bancária de depósitos, agregados B, M1, M2 e velocidade V."""
    y_nom = 3000.0
    c_pub = 150.0
    reserves = 100.0
    d_vista_0 = 350.0
    d_prazo = 1400.0

    b_0 = monetary_base(c_pub, reserves)
    m1_0 = m1_aggregate(c_pub, d_vista_0)
    m2_0 = m2_aggregate(m1_0, d_prazo)
    v_0 = velocity(y_nom, m1_0)
    cash_share_0 = (c_pub / m2_0) * 100.0

    assert abs(b_0 - 250.0) < 1e-12
    assert abs(m1_0 - 500.0) < 1e-12
    assert abs(m2_0 - 1900.0) < 1e-12
    assert abs(v_0 - 6.0) < 1e-12
    assert abs(round(cash_share_0, 2) - 7.89) < 1e-12

    # Novos empréstimos de R$ 100 bi criam +R$ 100 bi em D_vista sem alterar B
    delta_loans = 100.0
    d_vista_1 = d_vista_0 + delta_loans
    b_1 = monetary_base(c_pub, reserves)
    m1_1 = m1_aggregate(c_pub, d_vista_1)
    m2_1 = m2_aggregate(m1_1, d_prazo)
    v_1 = velocity(y_nom, m1_1)
    cash_share_1 = (c_pub / m2_1) * 100.0

    assert abs(b_1 - 250.0) < 1e-12
    assert abs(m1_1 - 600.0) < 1e-12
    assert abs(m2_1 - 2000.0) < 1e-12
    assert abs(v_1 - 5.0) < 1e-12
    assert abs(cash_share_1 - 7.5) < 1e-12
    assert abs(m1_1 * v_1 - y_nom) < 1e-12

    # Traps para V_1 = 5,00 giros/ano:
    # Trap 1: mito do banco-cofre (M1 inalterado em 500 -> V = 6,00)
    assert abs(velocity(y_nom, m1_0) - 6.0) < 1e-12
    # Trap 2: somou reservas R = 100 em M1 (M1 errado = 700 -> V = 4,29)
    assert abs(round(velocity(y_nom, m1_1 + reserves), 2) - 4.29) < 1e-12
    # Trap 3: dividiu Y_nom por M2 = 2000 em vez de M1 (-> 1,50)
    assert abs(velocity(y_nom, m2_1) - 1.5) < 1e-12
    # Trap 4: inverteu para M1 / Y_nom (-> 0,20)
    assert abs(m1_1 / y_nom - 0.2) < 1e-12

    return v_1


def verify_ex_02() -> float:
    """Ex. 2: conta-T do Banco Boreal sob novo empréstimo, transferência via Pix e alavancagem."""
    r_0, bonds_0, loans_0 = 80.0, 120.0, 300.0
    dep_0, eq_0 = 450.0, 50.0
    assets_0 = r_0 + bonds_0 + loans_0
    assert abs(assets_0 - 500.0) < 1e-12
    assert abs(assets_0 - (dep_0 + eq_0)) < 1e-12
    l_0 = leverage(assets_0, eq_0)
    assert abs(l_0 - 10.0) < 1e-12

    # Etapa 1: empréstimo novo de R$ 150 mi cria depósito de R$ 150 mi
    loans_1 = loans_0 + 150.0
    dep_1 = dep_0 + 150.0
    assets_1 = r_0 + bonds_0 + loans_1
    eq_1 = assets_1 - dep_1
    l_1 = leverage(assets_1, eq_1)
    assert abs(assets_1 - 650.0) < 1e-12
    assert abs(dep_1 - 600.0) < 1e-12
    assert abs(eq_1 - 50.0) < 1e-12
    assert abs(l_1 - 13.0) < 1e-12

    # Etapa 2: cliente envia R$ 50 mi via Pix ao Banco Austral (Boreal perde R e D em 50 mi)
    pix = 50.0
    r_2 = r_0 - pix
    dep_2 = dep_1 - pix
    assets_2 = r_2 + bonds_0 + loans_1
    eq_2 = assets_2 - dep_2
    l_2 = leverage(assets_2, eq_2)
    assert abs(r_2 - 30.0) < 1e-12
    assert abs(assets_2 - 600.0) < 1e-12
    assert abs(dep_2 - 550.0) < 1e-12
    assert abs(eq_2 - 50.0) < 1e-12
    assert abs(l_2 - 12.0) < 1e-12

    # Efeito agregado no sistema bancário: Etapa 1 (+150 em M1, 0 em B); Etapa 2 (0 em B e 0 em M1)
    assert abs((dep_1 - dep_0) - 150.0) < 1e-12
    assert abs((-pix + pix) - 0.0) < 1e-12

    # Traps para L_2 = 12,0:
    assert abs(l_1 - 13.0) < 1e-12  # parou na Etapa 1 antes do Pix
    assert abs(dep_2 / eq_2 - 11.0) < 1e-12  # dividiu passivo por PL
    assert abs(l_0 - 10.0) < 1e-12  # supôs empréstimo sem expansão do balanço
    assert abs(round((eq_2 / assets_2) * 100.0, 2) - 8.33) < 1e-12  # informou razão de capital (%)

    return l_2


def verify_ex_03() -> float:
    """Ex. 3: limiar de insolvência 1/L e diagnóstico de iliquidez versus insolvência."""
    reserves, bonds, loans = 40.0, 160.0, 600.0
    assets = reserves + bonds + loans
    deposits, equity = 750.0, 50.0
    assert abs(assets - 800.0) < 1e-12
    assert abs(assets - (deposits + equity)) < 1e-12

    lev = leverage(assets, equity)
    threshold_pct = (1.0 / lev) * 100.0
    assert abs(lev - 16.0) < 1e-12
    assert abs(threshold_pct - 6.25) < 1e-12
    assert abs((equity / assets) * 100.0 - threshold_pct) < 1e-12

    # Cenário X: saque de R$ 220 mi com ativos intactos
    withdrawal = 220.0
    liquid_assets = reserves + bonds
    cash_deficit = withdrawal - liquid_assets
    assert abs(liquid_assets - 200.0) < 1e-12
    assert abs(cash_deficit - 20.0) < 1e-12
    assert equity > 0.0  # ilíquido, mas solvente

    # Cenário Y: calote irrecuperável de R$ 56 mi nos empréstimos (7,0% do ativo total)
    default_loss = 56.0
    loss_pct = (default_loss / assets) * 100.0
    assets_y = assets - default_loss
    equity_y = assets_y - deposits
    assert abs(loss_pct - 7.0) < 1e-12
    assert abs(assets_y - 744.0) < 1e-12
    assert abs(equity_y - (-6.0)) < 1e-12
    assert equity_y < 0.0  # insolvente

    # Traps para p* = 6,25%:
    assert abs(lev - 16.0) < 1e-12  # informou a alavancagem L
    assert abs(round((equity / deposits) * 100.0, 2) - 6.67) < 1e-12  # PL / Passivo
    assert abs(round((equity / loans) * 100.0, 2) - 8.33) < 1e-12  # PL / Empréstimos
    assert abs(equity - 50.0) < 1e-12  # PL em reais em vez de percentual
    assert abs((equity / assets) - 0.0625) < 1e-12  # fração decimal sem multiplicar por 100

    return threshold_pct


def verify_ex_04() -> float:
    """Ex. 4: choque de juros em títulos zero-cupom (n=6, 5% -> 10%) e fire sale de 25%."""
    reserves = 30.0
    bonds_0 = 120.0
    loans_0 = 250.0
    assets_0 = reserves + bonds_0 + loans_0
    deposits_0 = 360.0
    eq_0 = 40.0
    assert abs(assets_0 - 400.0) < 1e-12
    assert abs(leverage(assets_0, eq_0) - 10.0) < 1e-12

    i_0, i_1, years = 0.05, 0.10, 6
    ratio = zero_coupon_reprice_ratio(i_0, i_1, years)
    drop_pct = (1.0 - ratio) * 100.0
    bonds_1 = bonds_0 * ratio
    bond_loss = bonds_0 - bonds_1

    # Via alternativa: valor de face F = 120 * (1,05)^6 descontado por (1,10)^6
    face_value = bonds_0 * ((1.0 + i_0) ** years)
    bonds_1_alt = zero_coupon_price(face_value, i_1, years)
    assert abs(round(face_value, 2) - 160.81) < 1e-12
    assert abs(bonds_1_alt - bonds_1) < 1e-12

    assert abs(round(drop_pct, 2) - 24.36) < 1e-12
    assert abs(round(bonds_1, 2) - 90.77) < 1e-12
    assert abs(round(bond_loss, 2) - 29.23) < 1e-12

    assets_1 = reserves + bonds_1 + loans_0
    eq_1 = assets_1 - deposits_0
    l_1 = leverage(assets_1, eq_1)
    assert abs(round(assets_1, 2) - 370.77) < 1e-12
    assert abs(round(eq_1, 2) - 10.77) < 1e-12
    assert abs(round(l_1, 2) - 34.41) < 1e-12
    assert eq_1 > 0.0  # solvente antes da corrida

    # Corrida de R$ 165 mi sem socorro do BC; venda forçada de empréstimos com deságio de 25%
    withdrawal = 165.0
    liquid_raised = reserves + bonds_1
    cash_shortfall = withdrawal - liquid_raised
    discount = 0.25
    loans_sold_book = cash_shortfall / (1.0 - discount)
    fire_sale_loss = loans_sold_book - cash_shortfall

    loans_2 = loans_0 - loans_sold_book
    deposits_2 = deposits_0 - withdrawal
    eq_2 = loans_2 - deposits_2
    assert abs(eq_2 - (eq_1 - fire_sale_loss)) < 1e-12

    assert abs(round(liquid_raised, 2) - 120.77) < 1e-12
    assert abs(round(cash_shortfall, 2) - 44.23) < 1e-12
    assert abs(round(loans_sold_book, 2) - 58.97) < 1e-12
    assert abs(round(fire_sale_loss, 2) - 14.74) < 1e-12
    assert abs(round(loans_2, 2) - 191.03) < 1e-12
    assert abs(deposits_2 - 195.0) < 1e-12
    assert abs(round(eq_2, 2) - (-3.97)) < 1e-12
    assert eq_2 < 0.0  # insolvente após fire sale

    # Traps para PL_2 = -3,97 R$ milhões:
    assert abs(round(eq_1, 2) - 10.77) < 1e-12  # parou antes da corrida
    trap_wrong_discount = eq_1 - (cash_shortfall * discount)
    assert abs(round(trap_wrong_discount, 2) - (-0.28)) < 1e-12  # aplicou 25% direto no déficit
    assert abs(round(fire_sale_loss, 2) - 14.74) < 1e-12  # informou a perda da fire sale
    assert abs(round(eq_0 - fire_sale_loss, 2) - 25.26) < 1e-12  # omitiu a perda dos títulos

    return round(eq_2, 2)


def verify_ex_05() -> None:
    """Ex. 5: cadeia de variações sobre quitação de crédito, saque de espécie, migração e compulsório."""
    y_nom = 4800.0
    c_pub_0, r_0, d_vista_0, d_prazo_0 = 200.0, 160.0, 600.0, 2200.0
    b_0 = monetary_base(c_pub_0, r_0)
    m1_0 = m1_aggregate(c_pub_0, d_vista_0)
    m2_0 = m2_aggregate(m1_0, d_prazo_0)
    v_0 = velocity(y_nom, m1_0)
    assert abs(b_0 - 360.0) < 1e-12
    assert abs(m1_0 - 800.0) < 1e-12
    assert abs(m2_0 - 3000.0) < 1e-12
    assert abs(v_0 - 6.0) < 1e-12

    # (a) Quitação de R$ 160 bi de empréstimos usando D_vista
    d_vista_a = d_vista_0 - 160.0
    m1_a = m1_aggregate(c_pub_0, d_vista_a)
    m2_a = m2_aggregate(m1_a, d_prazo_0)
    v_a = velocity(y_nom, m1_a)
    assert abs(m1_a - 640.0) < 1e-12
    assert abs(m2_a - 2840.0) < 1e-12
    assert abs(v_a - 7.5) < 1e-12
    assert abs(((v_a - v_0) / v_0) * 100.0 - 25.0) < 1e-12

    # (b) Saque de R$ 100 bi em cédulas nos caixas (bancos convertem R em C_pub)
    c_pub_b = c_pub_0 + 100.0
    r_b = r_0 - 100.0
    d_vista_b = d_vista_0 - 100.0
    b_b = monetary_base(c_pub_b, r_b)
    m1_b = m1_aggregate(c_pub_b, d_vista_b)
    m2_b = m2_aggregate(m1_b, d_prazo_0)
    assert abs(b_b - b_0) < 1e-12
    assert abs(m1_b - m1_0) < 1e-12
    assert abs(m2_b - m2_0) < 1e-12
    assert abs(((r_b - r_0) / r_0) * 100.0 - (-62.5)) < 1e-12

    # (c) Migração instantânea de R$ 200 bi de D_vista para D_prazo
    d_vista_c = d_vista_0 - 200.0
    d_prazo_c = d_prazo_0 + 200.0
    m1_c = m1_aggregate(c_pub_0, d_vista_c)
    m2_c = m2_aggregate(m1_c, d_prazo_c)
    v_c = velocity(y_nom, m1_c)
    assert abs(m1_c - 600.0) < 1e-12
    assert abs(m2_c - 3000.0) < 1e-12
    assert abs(v_c - 8.0) < 1e-12
    assert abs(round(((v_c - v_0) / v_0) * 100.0, 2) - 33.33) < 1e-12

    # (d) Multiplicador mecânico com rr = 10% sobre injeção de R$ 40 bi de reservas
    rr = 0.10
    delta_r = 40.0
    mech_deposits = delta_r / rr
    assert abs(mech_deposits - 400.0) < 1e-12


def verify_ex_06() -> float:
    """Ex. 6: prazo dos títulos (n=2 vs n=10), teto de carteira T_max sob 4% -> 7% e recapitalização."""
    assets = 500.0
    deposits = 460.0
    equity_0 = 40.0
    bonds_0 = 200.0
    lev_0 = leverage(assets, equity_0)
    assert abs(lev_0 - 12.5) < 1e-12
    assert abs((equity_0 / assets) * 100.0 - 8.0) < 1e-12

    # (a) Queda percentual sobre os R$ 200 mi de títulos que zera o PL de R$ 40 mi
    wipeout_bond_drop_pct = (equity_0 / bonds_0) * 100.0
    assert abs(wipeout_bond_drop_pct - 20.0) < 1e-12

    # (b) Salto de juros 4,0% -> 7,0% para n = 2 e n = 10 anos
    i_0, i_1 = 0.04, 0.07
    ratio_2 = zero_coupon_reprice_ratio(i_0, i_1, 2)
    drop_2 = 1.0 - ratio_2
    loss_2 = bonds_0 * drop_2
    eq_after_2 = equity_0 - loss_2
    assert abs(round(drop_2 * 100.0, 2) - 5.53) < 1e-12
    assert abs(round(loss_2, 2) - 11.06) < 1e-12
    assert abs(round(eq_after_2, 2) - 28.94) < 1e-12

    ratio_10 = zero_coupon_reprice_ratio(i_0, i_1, 10)
    drop_10 = 1.0 - ratio_10
    loss_10 = bonds_0 * drop_10
    eq_after_10 = equity_0 - loss_10
    assert abs(round(drop_10 * 100.0, 2) - 24.75) < 1e-12
    assert abs(round(loss_10, 2) - 49.50) < 1e-12
    assert abs(round(eq_after_10, 2) - (-9.50)) < 1e-12

    # (c) Carteira máxima T_max de títulos de 10 anos que mantém PL >= 0 sob 4% -> 7%
    t_max = equity_0 / drop_10
    assert abs(round(t_max, 2) - 161.60) < 1e-12

    # Via alternativa: limite pela fração de ativos w_T <= (1 / L) / d_10
    w_t_max = (1.0 / lev_0) / drop_10
    assert abs(round(w_t_max * 100.0, 2) - 32.32) < 1e-12
    assert abs(w_t_max * assets - t_max) < 1e-9

    # (d) Recapitalização elevando PL de 40 para 50 mi (substituindo depósitos, A = 500, L = 10)
    equity_new = 50.0
    lev_new = leverage(assets, equity_new)
    assert abs(lev_new - 10.0) < 1e-12
    wipeout_new_pct = (equity_new / bonds_0) * 100.0
    eq_after_10_new = equity_new - loss_10
    t_max_new = equity_new / drop_10
    assert abs(wipeout_new_pct - 25.0) < 1e-12
    assert abs(round(eq_after_10_new, 2) - 0.50) < 1e-12
    assert abs(round(t_max_new, 2) - 202.00) < 1e-12

    # Traps para T_max = 161,60 R$ milhões:
    assert abs(round(equity_0 / 0.30, 2) - 133.33) < 1e-12  # aproximação linear 3 p.p. * 10 = 30%
    assert abs(round(equity_0 / ratio_10, 2) - 53.16) < 1e-12  # dividiu por P1/P0 em vez de 1 - P1/P0
    assert abs(round(t_max_new, 2) - 202.00) < 1e-12  # usou PL recapitalizado (50) em vez de 40
    assert abs(round(loss_10, 2) - 49.50) < 1e-12  # informou a perda sobre R$ 200 mi

    return round(t_max, 2)


def verify_ex_07() -> None:
    """Ex. 7: avaliação de tese sobre Pix, depósitos, base monetária B e crédito."""
    # Exemplo contábil 1: transferência Pix de R$ 100 mi do Banco A para o Banco B
    r_a, d_a = 150.0, 600.0
    r_b, d_b = 120.0, 500.0
    pix = 100.0
    assert abs((r_a - pix) + (r_b + pix) - (r_a + r_b)) < 1e-12
    assert abs((d_a - pix) + (d_b + pix) - (d_a + d_b)) < 1e-12

    # Exemplo contábil 2: público deposita R$ 50 mi em espécie para pagar via Pix
    c_pub_0, r_sys_0, d_sys_0 = 200.0, 270.0, 1100.0
    deposit_cash = 50.0
    c_pub_1 = c_pub_0 - deposit_cash
    r_sys_1 = r_sys_0 + deposit_cash
    d_sys_1 = d_sys_0 + deposit_cash
    assert abs(monetary_base(c_pub_1, r_sys_1) - monetary_base(c_pub_0, r_sys_0)) < 1e-12
    assert abs(m1_aggregate(c_pub_1, d_sys_1) - m1_aggregate(c_pub_0, d_sys_0)) < 1e-12


def verify_ex_08() -> None:
    """Ex. 8: construção de Banco A (solvente e líquido) e Banco B (insolvente) com mesmo L = 10."""
    assets_0, deposits_0, eq_0 = 1000.0, 900.0, 100.0
    assert abs(leverage(assets_0, eq_0) - 10.0) < 1e-12

    i_0, i_1, years = 0.03, 0.08, 10
    ratio = zero_coupon_reprice_ratio(i_0, i_1, years)
    drop = 1.0 - ratio
    assert abs(round(drop * 100.0, 2) - 37.75) < 1e-12
    critical_bonds = eq_0 / drop
    assert abs(round(critical_bonds, 2) - 264.90) < 1e-12

    run = 250.0

    # Banco A: Reservas = 200, Títulos 10a = 100, Empréstimos = 700
    r_a, b_a, loans_a = 200.0, 100.0, 700.0
    assert abs(r_a + b_a + loans_a - assets_0) < 1e-12
    b_a_1 = b_a * ratio
    loss_a = b_a - b_a_1
    eq_a_1 = eq_0 - loss_a
    liquid_a = r_a + b_a_1
    assert abs(round(b_a_1, 2) - 62.25) < 1e-12
    assert abs(round(loss_a, 2) - 37.75) < 1e-12
    assert abs(round(eq_a_1, 2) - 62.25) < 1e-12
    assert eq_a_1 > 0.0
    assert abs(round(liquid_a, 2) - 262.25) < 1e-12
    assert liquid_a >= run  # paga a corrida inteira com folga de R$ 12,25 mi

    # Banco B: Reservas = 50, Títulos 10a = 350, Empréstimos = 600
    r_b, b_b, loans_b = 50.0, 350.0, 600.0
    assert abs(r_b + b_b + loans_b - assets_0) < 1e-12
    b_b_1 = b_b * ratio
    loss_b = b_b - b_b_1
    eq_b_1 = eq_0 - loss_b
    assert abs(round(b_b_1, 2) - 217.87) < 1e-12
    assert abs(round(loss_b, 2) - 132.13) < 1e-12
    assert abs(round(eq_b_1, 2) - (-32.13)) < 1e-12
    assert eq_b_1 < 0.0  # insolvente antes mesmo do saque


def verify_ex_09() -> None:
    """Ex. 9: auditoria das 4 falhas do parecer sobre M1, Banco Delta, títulos de 8 anos e FGC."""
    # Falha 1: reservas incluídas em M1
    c_pub, r, d_vista = 200.0, 150.0, 450.0
    b_true = monetary_base(c_pub, r)
    m1_true = m1_aggregate(c_pub, d_vista)
    m1_claimed = c_pub + r + d_vista
    assert abs(b_true - 350.0) < 1e-12
    assert abs(m1_true - 650.0) < 1e-12
    assert abs(m1_claimed - 800.0) < 1e-12

    # Falha 2: empréstimo de R$ 100 mi não aumenta PL e eleva alavancagem de 10 para 12
    a_0, d_0, eq_0 = 500.0, 450.0, 50.0
    a_1, d_1, eq_1 = a_0 + 100.0, d_0 + 100.0, eq_0
    assert abs(leverage(a_0, eq_0) - 10.0) < 1e-12
    assert abs(leverage(a_1, eq_1) - 12.0) < 1e-12
    assert abs(a_1 - (d_1 + eq_1)) < 1e-12

    # Falha 3: títulos zero-cupom de 8 anos (R$ 300 mi) sob salto de 3% para 7%
    bonds = 300.0
    ratio = zero_coupon_reprice_ratio(0.03, 0.07, 8)
    drop_pct = (1.0 - ratio) * 100.0
    bonds_1 = bonds * ratio
    loss = bonds - bonds_1
    eq_after = eq_1 - loss
    assert abs(round(drop_pct, 2) - 26.27) < 1e-12
    assert abs(round(bonds_1, 2) - 221.18) < 1e-12
    assert abs(round(loss, 2) - 78.82) < 1e-12
    assert abs(round(eq_after, 2) - (-28.82)) < 1e-12
    assert eq_after < 0.0  # insolvente!

    # Falha 4: teto do FGC (R$ 250 mil) em contas de R$ 5 milhões
    fgc_cap = 0.25
    avg_account = 5.0
    covered_pct = (fgc_cap / avg_account) * 100.0
    uncovered_pct = 100.0 - covered_pct
    assert abs(covered_pct - 5.0) < 1e-12
    assert abs(uncovered_pct - 95.0) < 1e-12


def verify_ex_10() -> None:
    """Ex. 10: verificação numérica auxiliar na avaliação de tese sobre padrão-ouro e 100% de reservas."""
    # Banco fracionário com PL = 20 mi sob piso de 10% de capital (L <= 10) e reservas = 20 mi:
    # Ativo máximo = 200 mi (20 reservas + 180 empréstimos), financiado por 180 depósitos + 20 PL.
    eq = 20.0
    cap_floor = 0.10
    max_assets = eq / cap_floor
    deposits_frac = max_assets - eq
    loans_frac = max_assets - 20.0
    assert abs(max_assets - 200.0) < 1e-12
    assert abs(deposits_frac - 180.0) < 1e-12
    assert abs(loans_frac - 180.0) < 1e-12

    # Sob exigência de 100% de reservas sobre depósitos à vista (180 reservas para 180 depósitos),
    # o espaço de crédito financiado por depósitos cai a zero; apenas o PL (20 mi) pode financiar empréstimos.
    loans_100pct = eq
    credit_contraction_pct = ((loans_frac - loans_100pct) / loans_frac) * 100.0
    assert abs(round(credit_contraction_pct, 2) - 88.89) < 1e-12


def verify_ex_11() -> None:
    """Ex. 11: pacote de liquidez à Bagehot sob estresse de juros (n=5, 4% -> 9%) vs. fire sale."""
    reserves = 20.0
    bonds_0 = 160.0
    loans_0 = 420.0
    assets_0 = reserves + bonds_0 + loans_0
    deposits_0 = 550.0
    uninsured_0 = 0.60 * deposits_0
    insured_0 = 0.40 * deposits_0
    eq_0 = 50.0

    assert abs(assets_0 - 600.0) < 1e-12
    assert abs(uninsured_0 - 330.0) < 1e-12
    assert abs(insured_0 - 220.0) < 1e-12
    assert abs(leverage(assets_0, eq_0) - 12.0) < 1e-12

    # (a) Salto de juros 4% -> 9% em títulos de 5 anos
    ratio = zero_coupon_reprice_ratio(0.04, 0.09, 5)
    drop_pct = (1.0 - ratio) * 100.0
    bonds_1 = bonds_0 * ratio
    bond_loss = bonds_0 - bonds_1
    assets_1 = reserves + bonds_1 + loans_0
    eq_1 = assets_1 - deposits_0
    l_1 = leverage(assets_1, eq_1)

    assert abs(round(drop_pct, 2) - 20.93) < 1e-12
    assert abs(round(bonds_1, 2) - 126.52) < 1e-12
    assert abs(round(bond_loss, 2) - 33.48) < 1e-12
    assert abs(round(assets_1, 2) - 566.52) < 1e-12
    assert abs(round(eq_1, 2) - 16.52) < 1e-12
    assert abs(round(l_1, 2) - 34.30) < 1e-12
    assert eq_1 > 0.0

    # (b) Corrida de 60% dos depósitos corporativos descobertos (198 mi)
    withdrawal = 0.60 * uninsured_0
    liquid_available = reserves + bonds_1
    shortfall = withdrawal - liquid_available
    assert abs(withdrawal - 198.0) < 1e-12
    assert abs(round(liquid_available, 2) - 146.52) < 1e-12
    assert abs(round(shortfall, 2) - 51.48) < 1e-12

    # (c) Intervenção à Bagehot: empréstimo = shortfall, garantia com haircut de 20%
    cb_loan = shortfall
    collateral_needed = cb_loan / 0.80
    collateral_share_pct = (collateral_needed / loans_0) * 100.0
    deposits_after = deposits_0 - withdrawal
    assert abs(round(collateral_needed, 2) - 64.35) < 1e-12
    assert abs(round(collateral_share_pct, 2) - 15.32) < 1e-12
    assert abs(deposits_after - 352.0) < 1e-12
    # Conta-T pós-Bagehot fecha em Ativo = 420 = Depósitos (352) + Empréstimo BC (51,48) + PL (16,52)
    assert abs(loans_0 - (deposits_after + cb_loan + eq_1)) < 1e-9

    # (d) Sem Bagehot: fire sale com deságio de 30% sobre empréstimos
    loans_sold_fs = shortfall / 0.70
    fs_loss = loans_sold_fs - shortfall
    eq_after_fs = eq_1 - fs_loss
    assert abs(round(loans_sold_fs, 2) - 73.54) < 1e-12
    assert abs(round(fs_loss, 2) - 22.06) < 1e-12
    assert abs(round(eq_after_fs, 2) - (-5.54)) < 1e-12
    assert eq_after_fs < 0.0  # insolvente sem Bagehot

    # Via alternativa: manter títulos no balanço e tomar R$ 178 mi via garantias mistas (10% nos títulos, 20% em empréstimos)
    cb_loan_alt = withdrawal - reserves
    assert abs(cb_loan_alt - 178.0) < 1e-12
    liq_from_bonds = bonds_1 * 0.90
    liq_from_loans = cb_loan_alt - liq_from_bonds
    loans_pledged_alt = liq_from_loans / 0.80
    assets_alt = bonds_1 + loans_0
    assert abs(round(liq_from_bonds, 2) - 113.87) < 1e-12
    assert abs(round(liq_from_loans, 2) - 64.13) < 1e-12
    assert abs(round(loans_pledged_alt, 2) - 80.17) < 1e-12
    assert abs(assets_alt - (deposits_after + cb_loan_alt + eq_1)) < 1e-9


def verify_ex_12() -> None:
    """Ex. 12 (Síntese integradora): dossiê de 3 fases ligando cap04, cap05 e cap06."""
    # Fase 1 e Fase 2 (agregados macro em R$ bilhões)
    y_1, c_1, r_1, dv_1, dp_1 = 4000.0, 200.0, 160.0, 600.0, 2040.0
    b_1 = monetary_base(c_1, r_1)
    m1_1 = m1_aggregate(c_1, dv_1)
    m2_1 = m2_aggregate(m1_1, dp_1)
    v_1 = velocity(y_1, m1_1)
    cash_share_1 = (c_1 / m2_1) * 100.0

    assert abs(b_1 - 360.0) < 1e-12
    assert abs(m1_1 - 800.0) < 1e-12
    assert abs(m2_1 - 2840.0) < 1e-12
    assert abs(v_1 - 5.0) < 1e-12
    assert abs(round(cash_share_1, 2) - 7.04) < 1e-12

    y_2, c_2, r_2, dv_2, dp_2 = 4400.0, 160.0, 200.0, 840.0, 2200.0
    b_2 = monetary_base(c_2, r_2)
    m1_2 = m1_aggregate(c_2, dv_2)
    m2_2 = m2_aggregate(m1_2, dp_2)
    v_2 = velocity(y_2, m1_2)
    cash_share_2 = (c_2 / m2_2) * 100.0

    assert abs(b_2 - 360.0) < 1e-12  # B inalterada!
    assert abs(m1_2 - 1000.0) < 1e-12  # +25% em M1
    assert abs(m2_2 - 3200.0) < 1e-12
    assert abs(v_2 - 4.4) < 1e-12  # queda de 12,0% na velocidade
    assert abs(cash_share_2 - 5.0) < 1e-12
    assert abs(((m1_2 - m1_1) / m1_1) * 100.0 - 25.0) < 1e-12
    assert abs(((v_2 - v_1) / v_1) * 100.0 - (-12.0)) < 1e-12

    # Fase 3: choque de juros 3,0% -> 6,0% em títulos de 10 anos sobre Banco Sol e Banco Lua
    ratio = zero_coupon_reprice_ratio(0.03, 0.06, 10)
    drop_pct = (1.0 - ratio) * 100.0
    assert abs(round(drop_pct, 2) - 24.96) < 1e-12

    # Ambos têm Ativo = 200, Depósitos = 184 (60 segurados + 124 descobertos), PL = 16 (L = 12,5)
    dep_total, dep_ins, dep_unins, eq_init = 184.0, 60.0, 124.0, 16.0
    assert abs(dep_ins + dep_unins - dep_total) < 1e-12
    run = 0.50 * dep_unins
    assert abs(run - 62.0) < 1e-12

    # Banco Sol: R = 10, Títulos 10a = 40, Empréstimos = 150
    sol_bonds_1 = 40.0 * ratio
    sol_loss = 40.0 - sol_bonds_1
    sol_eq_1 = eq_init - sol_loss
    sol_assets_1 = 10.0 + sol_bonds_1 + 150.0
    sol_lev_1 = leverage(sol_assets_1, sol_eq_1)
    sol_liquid = 10.0 + sol_bonds_1
    sol_deficit = run - sol_liquid

    assert abs(round(sol_bonds_1, 2) - 30.02) < 1e-12
    assert abs(round(sol_loss, 2) - 9.98) < 1e-12
    assert abs(round(sol_eq_1, 2) - 6.02) < 1e-12
    assert abs(round(sol_assets_1, 2) - 190.02) < 1e-12
    assert abs(round(sol_lev_1, 2) - 31.58) < 1e-12
    assert abs(round(sol_liquid, 2) - 40.02) < 1e-12
    assert abs(round(sol_deficit, 2) - 21.98) < 1e-12
    assert sol_eq_1 > 0.0 and sol_deficit > 0.0  # ilíquido, mas solvente -> Bagehot

    # Banco Lua: R = 10, Títulos 10a = 80, Empréstimos = 110
    lua_bonds_1 = 80.0 * ratio
    lua_loss = 80.0 - lua_bonds_1
    lua_eq_1 = eq_init - lua_loss
    lua_assets_1 = 10.0 + lua_bonds_1 + 110.0

    assert abs(round(lua_bonds_1, 2) - 60.03) < 1e-12
    assert abs(round(lua_loss, 2) - 19.97) < 1e-12
    assert abs(round(lua_eq_1, 2) - (-3.97)) < 1e-12
    assert abs(round(lua_assets_1, 2) - 180.03) < 1e-12
    assert lua_eq_1 < 0.0  # insolvente -> resolução bancária ordenada

    # Via alternativa macro (MV = PY): se contágio contrai M1 em 20% e V em 15%, PY cai 32,0%
    m1_crisis = m1_2 * 0.80
    v_crisis = v_2 * 0.85
    y_nom_crisis = m1_crisis * v_crisis
    y_nom_drop_pct = ((y_nom_crisis - y_2) / y_2) * 100.0
    assert abs(m1_crisis - 800.0) < 1e-12
    assert abs(v_crisis - 3.74) < 1e-12
    assert abs(y_nom_crisis - 2992.0) < 1e-12
    assert abs(y_nom_drop_pct - (-32.0)) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-02.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return
    parsed = json.loads(raw)
    checked = 0
    if isinstance(parsed, dict):
        for bid, entry in parsed.items():
            if bid in computed_by_block_id:
                expected = float(entry["expected"])
                tol = max(1e-6, float(entry.get("tol_abs", 1e-6)))
                got = computed_by_block_id[bid]
                assert math.isclose(got, expected, abs_tol=1e-6), (
                    f"{bid}: expected {expected}, got {got} (tol_abs={tol})"
                )
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                tol = max(1e-6, float(item.get("tol_abs", 1e-6)))
                got = computed_by_block_id[bid]
                assert math.isclose(got, expected, abs_tol=1e-6), (
                    f"{bid}: expected {expected}, got {got} (tol_abs={tol})"
                )
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    ex01_v1 = verify_ex_01()
    ex02_l2 = verify_ex_02()
    ex03_threshold = verify_ex_03()
    ex04_pl2 = verify_ex_04()
    verify_ex_05()
    ex06_tmax = verify_ex_06()
    verify_ex_07()
    verify_ex_08()
    verify_ex_09()
    verify_ex_10()
    verify_ex_11()
    verify_ex_12()

    validate_env_numeric_checks({
        "pratica-parte-02-ex-01": ex01_v1,
        "pratica-parte-02-ex-02": ex02_l2,
        "pratica-parte-02-ex-03": ex03_threshold,
        "pratica-parte-02-ex-04": ex04_pl2,
        "pratica-parte-02-ex-06": ex06_tmax,
    })
    print("pratica_parte_02_verify.py: todas as 12 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
