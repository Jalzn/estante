from __future__ import annotations

import json
import os


def stabilizing_primary(b_prev_pct: float, r_pct: float, g_pct: float) -> float:
    """Calcula o resultado primario estabilizador s* (em % do PIB):
    s* = ((r - g) / (1 + g)) * b_{t-1}.
    """
    r = r_pct / 100.0
    g = g_pct / 100.0
    return ((r - g) / (1.0 + g)) * b_prev_pct


def step_debt_gdp(
    b_prev_pct: float, r_pct: float, g_pct: float, primary_pct: float
) -> float:
    """Atualiza a razao divida/PIB em um periodo:
    b_t = b_{t-1} + ((r - g) / (1 + g)) * b_{t-1} - s_t.
    """
    delta_b = stabilizing_primary(b_prev_pct, r_pct, g_pct) - primary_pct
    return b_prev_pct + delta_b


def simulate_debt_path(
    b0_pct: float, r_pct: float, g_pct: float, primary_pct: float, years: int
) -> list[float]:
    """Simula a trajetoria da razao divida/PIB por `years` periodos."""
    path: list[float] = [b0_pct]
    b = b0_pct
    for _ in range(years):
        b = step_debt_gdp(b, r_pct, g_pct, primary_pct)
        path.append(b)
    return path


def fisher_exact(i_pct: float, pi_pct: float) -> float:
    """Calcula a taxa de juros real exata (em %) pela equacao de Fisher."""
    i = i_pct / 100.0
    pi = pi_pct / 100.0
    return ((1.0 + i) / (1.0 + pi) - 1.0) * 100.0


def taylor_rule(
    r_star: float,
    pi_star: float,
    pi_curr: float,
    y_gap: float = 0.0,
    phi_pi: float = 1.5,
    phi_y: float = 0.5,
) -> float:
    """Calcula a taxa basica nominal (em %) pela Regra de Taylor."""
    return r_star + pi_star + phi_pi * (pi_curr - pi_star) + phi_y * y_gap


def verify_prose_and_checkpoints() -> None:
    """Valida casos extremos na prosa, lab e checkpoint 1."""
    # Equacao (11.1) e (11.2): equivalencia com ((1 + r)/(1 + g)) * b - s
    for b0 in (60.0, 75.0, 80.0, 100.0):
        for r_pct in (0.5, 2.0, 6.0):
            for g_pct in (0.0, 2.0, 3.0):
                for s_pct in (-1.0, 0.0, 2.5):
                    b1_a = step_debt_gdp(b0, r_pct, g_pct, s_pct)
                    b1_b = ((1.0 + r_pct / 100.0) / (1.0 + g_pct / 100.0)) * b0 - s_pct
                    assert abs(b1_a - b1_b) < 1e-12

    # Caso extremo r = g
    assert abs(stabilizing_primary(80.0, 2.0, 2.0) - 0.0) < 1e-12
    assert abs(step_debt_gdp(80.0, 2.0, 2.0, 1.0) - 79.0) < 1e-12

    # Caso extremo r > g na prosa: b=80%, r=5%, g=2% -> s* = 2,35%
    s_rg = stabilizing_primary(80.0, 5.0, 2.0)
    assert abs(round(s_rg, 2) - 2.35) < 1e-12

    # Caso extremo r < g na prosa: b=100%, r=0,5%, g=2,0% -> s* = -1,47%
    s_lt = stabilizing_primary(100.0, 0.5, 2.0)
    assert abs(round(s_lt, 2) - (-1.47)) < 1e-12

    # Checkpoint 1 (cap11-chk-efeito-crescimento): b=80%, r=4%, g cai de 2% para 0%
    s_before = stabilizing_primary(80.0, 4.0, 2.0)
    assert abs(round(s_before, 2) - 1.57) < 1e-12
    auto_after = stabilizing_primary(80.0, 4.0, 0.0)
    assert abs(auto_after - 3.20) < 1e-12
    delta_b_chk = auto_after - s_before
    assert abs(round(delta_b_chk, 2) - 1.63) < 1e-12


def verify_lab_divida() -> None:
    """Valida a configuracao inicial e cenarios do lab cap11-lab-divida."""
    # Props iniciais: initialDebtGdp=75, realRate=6.0, realGrowth=2.0, primaryBalance=0.5
    s_star_init = stabilizing_primary(75.0, 6.0, 2.0)
    assert abs(round(s_star_init, 2) - 2.94) < 1e-12
    assert abs(round(s_star_init - 0.5, 2) - 2.44) < 1e-12

    path_init = simulate_debt_path(75.0, 6.0, 2.0, 0.5, 10)
    assert abs(round(path_init[1], 2) - 77.44) < 1e-12
    assert abs(round(path_init[5], 2) - 88.20) < 1e-12
    assert abs(round(path_init[10], 2) - 104.20) < 1e-12

    # Experimento r < g: reduzir Juro real da divida para 1,0% mantendo g=2,0% e s=0,5%
    s_star_low = stabilizing_primary(75.0, 1.0, 2.0)
    assert abs(round(s_star_low, 2) - (-0.74)) < 1e-12
    path_low = simulate_debt_path(75.0, 1.0, 2.0, 0.5, 10)
    assert abs(round(path_low[10], 2) - 63.18) < 1e-12


def verify_chart_brasil() -> None:
    """Verifica a consistencia basica dos pontos da serie DBGG Brasil (2010-2024)."""
    dbgg = {
        "2010": 51.8,
        "2012": 53.7,
        "2014": 56.3,
        "2016": 69.8,
        "2018": 75.3,
        "2020": 86.9,
        "2022": 71.7,
        "2024": 76.5,
    }
    assert len(dbgg) == 8
    # Salto 2014->2016 (quase 14 p.p.: 13,5 p.p.)
    jump_14_16 = dbgg["2016"] - dbgg["2014"]
    assert abs(jump_14_16 - 13.5) < 1e-12
    assert dbgg["2020"] == max(dbgg.values())


def verify_worked_divida() -> None:
    """Valida o worked_example cap11-ex-estabilizacao-divida."""
    b0 = 75.0
    r_pct = 6.0
    g_pct = 2.0

    # Passo 1: s* estabilizador
    s_star = stabilizing_primary(b0, r_pct, g_pct)
    assert abs(round(s_star, 2) - 2.94) < 1e-12

    # Trajetoria com s = s* (estavel em 75,00%)
    path_stable = simulate_debt_path(b0, r_pct, g_pct, s_star, 3)
    for b_t in path_stable:
        assert abs(b_t - 75.0) < 1e-12

    # Mesmo com s arredondado para 2,94%, arredondamento a 2 casas mantem 75,00%
    path_stable_round = simulate_debt_path(b0, r_pct, g_pct, 2.94, 3)
    for b_t in path_stable_round:
        assert abs(round(b_t, 2) - 75.00) < 1e-12

    # Passos 2 e 3: trajetoria com s = 0,0%
    path_zero = simulate_debt_path(b0, r_pct, g_pct, 0.0, 3)
    assert abs(round(path_zero[1], 2) - 77.94) < 1e-12
    assert abs(round(path_zero[2], 2) - 81.00) < 1e-12
    assert abs(round(path_zero[3], 2) - 84.17) < 1e-12

    # Acrescimos anuais e salto acumulado
    assert abs(round(path_zero[1] - path_zero[0], 2) - 2.94) < 1e-12
    assert abs(round(path_zero[2] - path_zero[1], 2) - 3.06) < 1e-12
    assert abs(round(path_zero[3] - path_zero[2], 2) - 3.18) < 1e-12
    assert abs(round(path_zero[3] - path_zero[0], 2) - 9.17) < 1e-12


def verify_ex_01() -> float:
    """Ex 1: primario estabilizador sob r > g (7% vs 3%) e r < g (2% vs 3%), b=90%."""
    s_a = stabilizing_primary(90.0, 7.0, 3.0)
    expected = round(s_a, 2)
    assert abs(expected - 3.50) < 1e-12

    s_b = stabilizing_primary(90.0, 2.0, 3.0)
    assert abs(round(s_b, 2) - (-0.87)) < 1e-12

    # Sanity check: aplicacao direta do fator (1+r)/(1+g)
    assert abs(((1.07 / 1.03) * 90.0 - s_a) - 90.0) < 1e-12
    assert abs(((1.02 / 1.03) * 90.0 - s_b) - 90.0) < 1e-12
    assert abs(round(s_a - s_b, 2) - 4.37) < 1e-12

    # Armadilhas (traps)
    trap_no_denom = (0.07 - 0.03) * 90.0  # 3,60%
    assert abs(round(trap_no_denom, 2) - 3.60) < 1e-12
    trap_sign = -s_a  # -3,50%
    assert abs(round(trap_sign, 2) - (-3.50)) < 1e-12
    trap_div_r = ((0.07 - 0.03) / 1.07) * 90.0  # 3,36%
    assert abs(round(trap_div_r, 2) - 3.36) < 1e-12
    trap_only_spread = 7.0 - 3.0  # 4,00%
    assert abs(trap_only_spread - 4.0) < 1e-12

    return expected


def verify_ex_02() -> float:
    """Ex 2 (intercalado cap02 + cap11): Fisher exata + dinamica da divida."""
    b0 = 80.0
    i_pct = 11.0
    pi_pct = 5.0
    g_pct = 2.0
    s1 = 1.0

    r_exact = fisher_exact(i_pct, pi_pct)
    assert abs(round(r_exact, 2) - 5.71) < 1e-12

    s_star = stabilizing_primary(b0, r_exact, g_pct)
    assert abs(round(s_star, 2) - 2.91) < 1e-12

    b1 = step_debt_gdp(b0, r_exact, g_pct, s1)
    expected = round(b1, 2)
    assert abs(expected - 81.91) < 1e-12

    # Via alternativa direta em fatores nominais
    b1_nom = (1.11 / (1.02 * 1.05)) * b0 - s1
    assert abs(b1_nom - b1) < 1e-12

    # Hiato de primario adicional
    assert abs(round(s_star - s1, 2) - 1.91) < 1e-12

    # Armadilhas (traps)
    trap_linear_fisher = step_debt_gdp(b0, i_pct - pi_pct, g_pct, s1)  # 82,14%
    assert abs(round(trap_linear_fisher, 2) - 82.14) < 1e-12
    trap_no_primary = step_debt_gdp(b0, r_exact, g_pct, 0.0)  # 82,91%
    assert abs(round(trap_no_primary, 2) - 82.91) < 1e-12
    trap_plus_primary = step_debt_gdp(b0, r_exact, g_pct, -s1)  # 83,91%
    assert abs(round(trap_plus_primary, 2) - 83.91) < 1e-12
    trap_nominal = step_debt_gdp(b0, i_pct, g_pct, s1)  # 86,06%
    assert abs(round(trap_nominal, 2) - 86.06) < 1e-12

    return expected


def verify_ex_03() -> None:
    """Ex 3 (intercalado cap07 + cap11): Regra de Taylor, premio de risco e s*."""
    b0 = 80.0
    r_star = 4.0
    pi_star = 3.0

    # (a) Equilibrio: pi = 3,0%, g = 2,0%
    i_a = taylor_rule(r_star, pi_star, 3.0, y_gap=0.0, phi_pi=1.5)
    r_a = fisher_exact(i_a, 3.0)
    s_a = stabilizing_primary(b0, r_a, 2.0)
    assert abs(i_a - 7.0) < 1e-12
    assert abs(round(r_a, 2) - 3.88) < 1e-12
    assert abs(round(s_a, 2) - 1.48) < 1e-12

    # (b) Choque inflacionario: pi = 5,0%, g = 2,0%
    i_b = taylor_rule(r_star, pi_star, 5.0, y_gap=0.0, phi_pi=1.5)
    r_b = fisher_exact(i_b, 5.0)
    s_b = stabilizing_primary(b0, r_b, 2.0)
    assert abs(i_b - 10.0) < 1e-12
    assert abs(round(r_b, 2) - 4.76) < 1e-12
    assert abs(round(s_b, 2) - 2.17) < 1e-12
    assert abs(round(s_b - s_a, 2) - 0.69) < 1e-12

    # (c) Premio de risco (+2,0 p.p. no juro real) e queda de g para 1,0%
    r_c = r_b + 2.0
    s_c = stabilizing_primary(b0, r_c, 1.0)
    assert abs(round(r_c, 2) - 6.76) < 1e-12
    assert abs(round(s_c, 2) - 4.56) < 1e-12


def verify_ex_04() -> None:
    """Ex 4 (claim_eval): contraste numerico Japao vs. economia emergente."""
    s_japan = stabilizing_primary(240.0, 0.5, 1.0)
    s_emerg = stabilizing_primary(60.0, 8.0, 1.5)
    assert abs(round(s_japan, 2) - (-1.19)) < 1e-12
    assert abs(round(s_emerg, 2) - 3.84) < 1e-12
    assert abs(round(s_emerg - s_japan, 2) - 5.03) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap11.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_lab_divida()
    verify_chart_brasil()
    verify_worked_divida()
    ex01_s_star = verify_ex_01()
    ex02_b1 = verify_ex_02()
    verify_ex_03()
    verify_ex_04()

    validate_env_numeric_checks({
        "cap11-ex-01": ex01_s_star,
        "cap11-ex-02": ex02_b1,
    })
    print("cap11_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
