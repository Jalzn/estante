from __future__ import annotations

import json
import os


def terms_of_trade(p_exports: float, p_imports: float) -> float:
    """Calcula o indice de termos de troca (Eq. 14.1): ToT = (P_X / P_M) * 100."""
    return (p_exports / p_imports) * 100.0


def debt_gdp_change(
    b_prev: float,
    real_rate: float,
    real_growth: float,
    primary_balance: float,
) -> float:
    """Equacao (11.1): Delta b_t = ((r - g) / (1 + g)) * b_{t-1} - s_t (em p.p. do PIB)."""
    return ((real_rate - real_growth) / (1.0 + real_growth)) * b_prev - primary_balance


def verify_prose_and_chart() -> None:
    """Valida calculos citados na prosa e na serie do grafico cap14-chart-reservas-brasil."""
    reserves_by_year = {
        "1998": 44.6,
        "2002": 37.8,
        "2006": 85.8,
        "2008": 206.8,
        "2011": 352.0,
        "2015": 368.7,
        "2020": 355.6,
        "2024": 329.7,
    }
    assert len(reserves_by_year) == 8
    assert all(val > 0.0 for val in reserves_by_year.values())

    # Multiplicador das reservas entre 2002 (37,8 bi) e 2011 (352,0 bi): ~9,3x
    mult_2002_2011 = reserves_by_year["2011"] / reserves_by_year["2002"]
    assert mult_2002_2011 > 9.0
    assert abs(round(mult_2002_2011, 1) - 9.3) < 1e-12

    # Caso neutro da Eq. (14.1): P_X e P_M sobem 20% igualmente
    assert abs(terms_of_trade(120.0, 120.0) - 100.0) < 1e-12


def verify_worked_tot() -> None:
    """Valida o worked_example cap14-ex-termos-troca-tripe."""
    # Ano 0
    tot_0 = terms_of_trade(100.0, 100.0)
    rev_0 = 20.0
    exp_0 = 18.5
    s_0 = rev_0 - exp_0
    assert abs(tot_0 - 100.0) < 1e-12
    assert abs(s_0 - 1.5) < 1e-12

    # Passo 1 — Ano 1 (boom): P_X = 140 (+40%), P_M = 110 (+10%)
    tot_1 = terms_of_trade(140.0, 110.0)
    tot_1_gain_pct = ((tot_1 - tot_0) / tot_0) * 100.0
    assert abs(round(tot_1, 2) - 127.27) < 1e-12
    assert abs(round(tot_1_gain_pct, 2) - 27.27) < 1e-12

    # Passo 2 — Resultado primario aparente vs. estrutural no Ano 1
    rev_cyclical = 2.5
    perm_exp_increase = 2.0
    rev_1 = rev_0 + rev_cyclical
    exp_1 = exp_0 + perm_exp_increase
    s_1_apparent = rev_1 - exp_1
    s_1_structural = rev_0 - exp_1
    assert abs(rev_1 - 22.5) < 1e-12
    assert abs(exp_1 - 20.5) < 1e-12
    assert abs(s_1_apparent - 2.0) < 1e-12
    assert abs(s_1_structural - (-0.5)) < 1e-12

    # Passo 3 (faded) — Reversao no Ano 2: P_X = 100, P_M = 110, receita ciclica some
    tot_2 = terms_of_trade(100.0, 110.0)
    tot_2_vs_peak_pct = ((tot_2 - tot_1) / tot_1) * 100.0
    tot_2_vs_base_pct = ((tot_2 - tot_0) / tot_0) * 100.0
    assert abs(round(tot_2, 2) - 90.91) < 1e-12
    assert abs(round(tot_2_vs_peak_pct, 2) - (-28.57)) < 1e-12
    assert abs(round(tot_2_vs_base_pct, 2) - (-9.09)) < 1e-12

    s_2 = rev_0 - exp_1
    s_deterioration = s_2 - s_1_apparent
    assert abs(s_2 - (-0.5)) < 1e-12
    assert abs(s_deterioration - (-2.5)) < 1e-12


def verify_ex_01() -> float:
    """Ex 1 (intercalado cap12 + cap14): queda nos termos de troca."""
    p_x1 = 84.0
    p_m1 = 105.0
    tot_1 = terms_of_trade(p_x1, p_m1)
    pct_change = ((tot_1 - 100.0) / 100.0) * 100.0
    assert abs(tot_1 - 80.0) < 1e-12
    assert abs(pct_change - (-20.0)) < 1e-12

    # Armadilhas (traps)
    trap_inverted = terms_of_trade(p_m1, p_x1)  # 125.0
    assert abs(trap_inverted - 125.0) < 1e-12
    trap_linear = 100.0 - 16.0 - 5.0  # 79.0
    assert abs(trap_linear - 79.0) < 1e-12
    trap_pct_change = pct_change  # -20.0
    assert abs(trap_pct_change - (-20.0)) < 1e-12
    trap_px_only = p_x1  # 84.0
    assert abs(trap_px_only - 84.0) < 1e-12

    return tot_1


def verify_ex_02() -> float:
    """Ex 2 (intercalado cap11 + cap14): reversao de commodities e dinamica da divida."""
    b_1 = 72.0
    s_1 = 0.6
    rev_cyclical = 1.8

    # (a) Resultado primario efetivo apos perda da receita ciclica
    s_2 = s_1 - rev_cyclical
    assert abs(s_2 - (-1.2)) < 1e-12

    # (b) Variacao da divida/PIB no ano 2 com r = 6%, g = 0%
    r_2 = 0.06
    g_2 = 0.00
    auto_term = ((r_2 - g_2) / (1.0 + g_2)) * b_1
    delta_b2 = debt_gdp_change(b_1, r_2, g_2, s_2)
    b_2 = b_1 + delta_b2
    assert abs(auto_term - 4.32) < 1e-12
    assert abs(delta_b2 - 5.52) < 1e-12
    assert abs(b_2 - 77.52) < 1e-12

    # Armadilhas (traps)
    trap_sign_error = auto_term - abs(s_2)  # 3.12
    assert abs(trap_sign_error - 3.12) < 1e-12
    trap_keep_s1 = debt_gdp_change(b_1, r_2, g_2, s_1)  # 3.72
    assert abs(trap_keep_s1 - 3.72) < 1e-12
    trap_auto_only = auto_term  # 4.32
    assert abs(trap_auto_only - 4.32) < 1e-12
    trap_final_stock = b_2  # 77.52
    assert abs(trap_final_stock - 77.52) < 1e-12

    return round(delta_b2, 2)


def verify_ex_03() -> None:
    """Ex 3 (variation_chain cap11 + cap12 + cap14): coerencia dos marcos empiricos."""
    # Verificacao de consistencia das faixas de juros citadas no sanity_check (2011-2012)
    periphery_yield_low = 6.0
    core_yield_high = 2.0
    spread_min_pp = periphery_yield_low - core_yield_high
    assert spread_min_pp >= 4.0


def verify_ex_04() -> None:
    """Ex 4 (claim_eval cap11 + cap12 + cap14): custo de carregamento vs. premio de risco."""
    reserves_2024 = 329.7
    sale_usd = 150.0
    remaining_reserves = reserves_2024 - sale_usd
    cut_pct = (sale_usd / reserves_2024) * 100.0
    assert abs(round(remaining_reserves, 1) - 179.7) < 1e-12
    assert abs(round(cut_pct, 2) - 45.50) < 1e-12

    # Equivalente em reais e custo de carregamento bruto sob E = 5,50 e diferencial = 6 p.p.
    fx = 5.50
    sale_brl = sale_usd * fx
    carry_spread = 0.06
    carry_cost_brl = sale_brl * carry_spread
    assert abs(sale_brl - 825.0) < 1e-12
    assert abs(carry_cost_brl - 49.5) < 1e-12

    # Impacto de +1,0 p.p. no risco pais sobre estoque de divida bruta de R$ 9.000 bi
    gross_debt_brl = 9000.0
    risk_shock = 0.01
    extra_rollover_brl = gross_debt_brl * risk_shock
    assert abs(extra_rollover_brl - 90.0) < 1e-12
    assert extra_rollover_brl > carry_cost_brl


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap14.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_prose_and_chart()
    verify_worked_tot()
    ex01_tot = verify_ex_01()
    ex02_delta_b = verify_ex_02()
    verify_ex_03()
    verify_ex_04()

    validate_env_numeric_checks({
        "cap14-ex-01": ex01_tot,
        "cap14-ex-02": ex02_delta_b,
    })
    print("cap14_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
