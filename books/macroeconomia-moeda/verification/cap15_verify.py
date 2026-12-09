from __future__ import annotations

import json
import os


def fisher_exact(i_pct: float, pi_pct: float) -> float:
    """Calcula a taxa de juros real exata (em %) pela equacao de Fisher."""
    i = i_pct / 100.0
    pi = pi_pct / 100.0
    return ((1.0 + i) / (1.0 + pi) - 1.0) * 100.0


def nominal_from_fisher(r_pct: float, pi_pct: float) -> float:
    """Calcula a taxa de juros nominal exata (em %) dados juro real e inflacao."""
    r = r_pct / 100.0
    pi = pi_pct / 100.0
    return ((1.0 + r) * (1.0 + pi) - 1.0) * 100.0


def taylor_rule(
    r_star: float,
    pi_star: float,
    pi_curr: float,
    y_gap: float = 0.0,
    phi_pi: float = 1.5,
    phi_y: float = 0.5,
) -> float:
    """Calcula a taxa basica nominal (em %) pela Regra de Taylor (Eq. 7.1)."""
    return r_star + pi_star + phi_pi * (pi_curr - pi_star) + phi_y * y_gap


def stabilizing_primary(b_prev_pct: float, r_pct: float, g_pct: float) -> float:
    """Calcula o superavit primario estabilizador s* (em % do PIB):
    s* = ((r - g) / (1 + g)) * b_{t-1}.
    """
    r = r_pct / 100.0
    g = g_pct / 100.0
    return ((r - g) / (1.0 + g)) * b_prev_pct


def step_debt_gdp(
    b_prev_pct: float, r_pct: float, g_pct: float, primary_pct: float
) -> float:
    """Atualiza a razao divida/PIB em um periodo."""
    return b_prev_pct + stabilizing_primary(b_prev_pct, r_pct, g_pct) - primary_pct


def uip_spot_from_rates(
    i_domestic_pct: float,
    i_foreign_pct: float,
    e_expected: float,
    risk_premium_pct: float,
) -> float:
    """Inverte a paridade descoberta de juros (Eq. 12.2) para obter o cambio a vista E."""
    d = (i_domestic_pct - i_foreign_pct - risk_premium_pct) / 100.0
    return e_expected / (1.0 + d)


def verify_worked_painel() -> None:
    """Valida todos os calculos do worked_example cap15-ex-auditoria-ata."""
    # Parametros do caso estilizado integrado
    pi_exp = 6.0
    r_target = 6.0
    g_real = 2.0
    b_prev = 76.0
    s_actual = 0.0

    # Passo 2: taxa nominal exata de Fisher vs. aproximacao linear
    i_exact = nominal_from_fisher(r_target, pi_exp)
    i_linear = r_target + pi_exp
    assert abs(i_exact - 12.36) < 1e-12
    assert abs(i_linear - 12.00) < 1e-12
    assert abs((i_exact - i_linear) - 0.36) < 1e-12
    # Conferencia inversa com Fisher exata
    assert abs(fisher_exact(i_exact, pi_exp) - r_target) < 1e-12

    # Passo 3: primario estabilizador s* e nova divida/PIB com s = 0%
    s_star = stabilizing_primary(b_prev, r_target, g_real)
    assert abs(round(s_star, 2) - 2.98) < 1e-12

    b_next = step_debt_gdp(b_prev, r_target, g_real, s_actual)
    assert abs(round(b_next, 2) - 78.98) < 1e-12
    assert abs(round(b_next - b_prev, 2) - 2.98) < 1e-12

    # Passo 4 (faded): Trilema e paridade de juros sob cambio flutuante
    i_foreign = 4.5
    rho = 2.5
    e_expected = 5.50
    diff_net = i_exact - i_foreign - rho
    assert abs(diff_net - 5.36) < 1e-12

    e_spot = uip_spot_from_rates(i_exact, i_foreign, e_expected, rho)
    assert abs(round(e_spot, 2) - 5.22) < 1e-12
    # Conferencia direta da paridade: i* + (E^e - E)/E + rho == i_exact
    implied_depr_pct = ((e_expected - e_spot) / e_spot) * 100.0
    assert abs((i_foreign + implied_depr_pct + rho) - i_exact) < 1e-12


def verify_ex_01() -> float:
    """Ex 1 (apply integrado: Taylor + Fisher + dinamica da divida + cambio)."""
    r_star = 4.5
    pi_star = 3.0
    pi_curr = 5.0
    y_gap = 1.0
    phi_pi = 1.5
    phi_y = 0.5
    b_prev = 82.0
    g_real = 2.5
    s_actual = 0.5

    # (a) Regra de Taylor e juro real exato
    i_taylor = taylor_rule(r_star, pi_star, pi_curr, y_gap, phi_pi, phi_y)
    assert abs(i_taylor - 11.0) < 1e-12

    r_exact = fisher_exact(i_taylor, pi_curr)
    assert abs(round(r_exact, 2) - 5.71) < 1e-12

    # (b) Superavit primario estabilizador s*
    s_star = stabilizing_primary(b_prev, r_exact, g_real)
    expected = round(s_star, 2)
    assert abs(expected - 2.57) < 1e-12

    # Conferencia direta via razao nominal/real: ((1+i)/((1+pi)*(1+g)) - 1) * b_prev
    s_star_alt = (((1.0 + i_taylor / 100.0) / ((1.0 + pi_curr / 100.0) * (1.0 + g_real / 100.0))) - 1.0) * b_prev
    assert abs(s_star_alt - s_star) < 1e-12

    # (c) Trajetoria da divida com s = 0,5%
    b_next = step_debt_gdp(b_prev, r_exact, g_real, s_actual)
    delta_b = b_next - b_prev
    assert abs(round(delta_b, 2) - 2.07) < 1e-12
    assert abs(round(b_next, 2) - 84.07) < 1e-12

    # Armadilhas (traps) do numeric_check de cap15-ex-01
    trap_fisher_linear = stabilizing_primary(b_prev, i_taylor - pi_curr, g_real)
    assert abs(round(trap_fisher_linear, 2) - 2.80) < 1e-12

    trap_no_denom = ((r_exact - g_real) / 100.0) * b_prev
    assert abs(round(trap_no_denom, 2) - 2.64) < 1e-12

    i_no_gap = taylor_rule(r_star, pi_star, pi_curr, 0.0, phi_pi, phi_y)
    r_no_gap = fisher_exact(i_no_gap, pi_curr)
    trap_no_gap = stabilizing_primary(b_prev, r_no_gap, g_real)
    assert abs(round(trap_no_gap, 2) - 2.19) < 1e-12

    trap_nominal = stabilizing_primary(b_prev, i_taylor, g_real)
    assert abs(round(trap_nominal, 2) - 6.80) < 1e-12

    trap_sign = -expected
    assert abs(trap_sign - (-2.57)) < 1e-12

    return expected


def verify_ex_02() -> None:
    """Ex 2 (claim_eval): apoio quantitativo sobre custo de segunda rodada e desancoragem."""
    # Comparacao estilizada: se um choque de oferta de +2,0 p.p. contamina pi^e (+2,0 p.p.)
    # e exige alta extra de +3,0 p.p. na taxa nominal (Principio de Taylor, phi_pi = 1,5),
    # o juro real sobe cerca de +0,94 p.p. (partindo de i=8%, pi=3% -> i=11%, pi=5%)
    r_base = fisher_exact(8.0, 3.0)
    r_unanchored = fisher_exact(11.0, 5.0)
    assert abs(round(r_base, 2) - 4.85) < 1e-12
    assert abs(round(r_unanchored, 2) - 5.71) < 1e-12
    assert abs(round(r_unanchored - r_base, 2) - 0.86) < 1e-12


def verify_ex_03() -> None:
    """Ex 3 (synthesis retomando cap00#cap00-ex-01 e cap00#cap00-ex-02):
    ordem de grandeza da alta de +2,0 p.p. na Selic sobre s* e cambio.
    """
    b_ref = 75.0
    g_ref = 2.0
    pi_ref = 4.0

    # Elevacao de Selic de 10,0% para 12,0% com pi^e = 4,0%
    r0 = fisher_exact(10.0, pi_ref)
    r1 = fisher_exact(12.0, pi_ref)
    assert abs(round(r0, 2) - 5.77) < 1e-12
    assert abs(round(r1, 2) - 7.69) < 1e-12
    assert abs(round(r1 - r0, 2) - 1.92) < 1e-12

    s0 = stabilizing_primary(b_ref, r0, g_ref)
    s1 = stabilizing_primary(b_ref, r1, g_ref)
    assert abs(round(s0, 2) - 2.77) < 1e-12
    assert abs(round(s1, 2) - 4.19) < 1e-12
    assert abs(round(s1 - s0, 2) - 1.41) < 1e-12

    # Impacto cambial sob paridade de juros (i* = 4,5%, rho = 2,5%, E^e = 5,40)
    e0 = uip_spot_from_rates(10.0, 4.5, 5.40, 2.5)
    e1 = uip_spot_from_rates(12.0, 4.5, 5.40, 2.5)
    assert abs(round(e0, 2) - 5.24) < 1e-12
    assert abs(round(e1, 2) - 5.14) < 1e-12
    assert e1 < e0


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap15.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_worked_painel()
    ex01_s_star = verify_ex_01()
    verify_ex_02()
    verify_ex_03()

    validate_env_numeric_checks({
        "cap15-ex-01": ex01_s_star,
    })
    print("cap15_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
