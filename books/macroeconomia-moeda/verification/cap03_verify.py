from __future__ import annotations

import json
import os


def unemployment_rate(unemployed: float, labor_force: float) -> float:
    """Calcula a taxa de desemprego u = (U / L) * 100."""
    return (unemployed / labor_force) * 100.0


def participation_rate(labor_force: float, working_age_pop: float) -> float:
    """Calcula a taxa de participação (L / PIA) * 100."""
    return (labor_force / working_age_pop) * 100.0


def output_gap(real_gdp: float, potential_gdp: float) -> float:
    """Calcula o hiato do produto y_tilde = ((Y - Y*) / Y*) * 100."""
    return ((real_gdp - potential_gdp) / potential_gdp) * 100.0


def phillips_inflation(
    pi_expected: float,
    alpha: float,
    u_actual: float,
    u_natural: float,
    supply_shock: float = 0.0,
) -> float:
    """Curva de Phillips com expectativas: pi = pi^e - alpha * (u - u*) + v."""
    return pi_expected - alpha * (u_actual - u_natural) + supply_shock


def phillips_required_unemployment(
    pi_target: float,
    pi_expected: float,
    alpha: float,
    u_natural: float,
    supply_shock: float = 0.0,
) -> float:
    """Resolve u na Curva de Phillips para atingir inflação-alvo pi_target."""
    return u_natural + (pi_expected + supply_shock - pi_target) / alpha


def verify_chart_phillips_series() -> None:
    """Confere coerência dos marcos históricos EUA (1961-1982) do gráfico cap03-chart-phillips."""
    years = ["1961", "1965", "1969", "1973", "1975", "1978", "1980", "1982"]
    cpi = [1.0, 1.6, 5.5, 6.2, 9.1, 7.6, 13.5, 6.2]
    unemp = [6.7, 4.5, 3.5, 4.9, 8.5, 6.1, 7.2, 9.7]

    assert len(years) == len(cpi) == len(unemp) == 8
    # Anos 1960: desemprego cai monotonicamente enquanto inflação sobe monotonicamente
    assert unemp[0] > unemp[1] > unemp[2]
    assert cpi[0] < cpi[1] < cpi[2]
    # Estagflação 1973 -> 1975: ambas as séries sobem simultaneamente
    assert cpi[4] > cpi[3] and unemp[4] > unemp[3]
    # Pico da estagflação 1978 -> 1980: ambas sobem novamente, CPI atinge 13,5%
    assert cpi[6] == 13.5 and cpi[6] > cpi[5] and unemp[6] > unemp[5]
    # Aperto de 1982: desemprego atinge o máximo da série (9,7%) e CPI recua
    assert unemp[7] == max(unemp) == 9.7 and cpi[7] < cpi[6]


def verify_chk_desalento() -> float:
    """Checkpoint cap03-chk-desalento: queda de u por desalento sem novas vagas."""
    e0, u0 = 45.0, 5.0
    l0 = e0 + u0
    assert abs(unemployment_rate(u0, l0) - 10.0) < 1e-12

    discouraged = 2.0
    e1 = e0
    u1 = u0 - discouraged
    l1 = e1 + u1
    rate1 = unemployment_rate(u1, l1)
    assert abs(rate1 - 6.25) < 1e-12

    # Traps:
    trap_old_denom = unemployment_rate(u1, l0)
    assert abs(trap_old_denom - 6.0) < 1e-12
    assert abs(unemployment_rate(u0, l0) - 10.0) < 1e-12
    return rate1


def verify_worked_phillips() -> None:
    """Exemplo 3.1 (cap03-ex-phillips-choque): desalento + Phillips sob dois regimes."""
    # Passo 1: desalento
    e0, u0 = 46.0, 4.0
    l0 = e0 + u0
    rate0 = unemployment_rate(u0, l0)
    assert abs(rate0 - 8.0) < 1e-12

    u1_people, l1_people = 3.0, 49.0
    rate1 = unemployment_rate(u1_people, l1_people)
    assert abs(round(rate1, 2) - 6.12) < 1e-12
    drop_pp = rate0 - rate1
    assert abs(round(drop_pp, 2) - 1.88) < 1e-12

    # Passo 2: impacto do choque de oferta v1 = +3,0 p.p. com u = u* = 6,0%
    u_star = 6.0
    alpha = 0.5
    pi_star = 3.0
    v1 = 3.0
    pi1 = phillips_inflation(pi_star, alpha, u_star, u_star, v1)
    assert abs(pi1 - 6.0) < 1e-12

    # Passo 3: ano 2 com expectativas ancoradas (pi_2^e = 3,0%, v2 = 0)
    pi2_anchored = phillips_inflation(pi_star, alpha, u_star, u_star, 0.0)
    assert abs(pi2_anchored - 3.0) < 1e-12

    # Passo 4: ano 2 com expectativas desancoradas (pi_2^e = pi1 = 6,0%, v2 = 0)
    pi2_unanchored = phillips_inflation(pi1, alpha, u_star, u_star, 0.0)
    assert abs(pi2_unanchored - 6.0) < 1e-12
    u2_needed = phillips_required_unemployment(pi_star, pi1, alpha, u_star, 0.0)
    assert abs(u2_needed - 12.0) < 1e-12
    assert abs((u2_needed - u_star) - 6.0) < 1e-12


def verify_ex_01() -> float:
    """Ex. 1 (cap03-ex-01): hiato do produto, taxa de participação e desemprego sob desalento."""
    # (a) Hiato do produto
    y_star, y_obs = 800.0, 760.0
    gap = output_gap(y_obs, y_star)
    assert abs(gap - (-5.0)) < 1e-12

    # (b) Participação e desemprego iniciais
    pia = 80.0
    e0, u0 = 47.0, 3.0
    l0 = e0 + u0
    assert abs(l0 - 50.0) < 1e-12
    assert abs(participation_rate(l0, pia) - 62.5) < 1e-12
    assert abs(unemployment_rate(u0, l0) - 6.0) < 1e-12

    # (c) Demissões com parte em desalento
    e1 = e0 - 5.0
    u1 = u0 + 3.0
    l1 = e1 + u1
    assert abs(e1 - 42.0) < 1e-12
    assert abs(u1 - 6.0) < 1e-12
    assert abs(l1 - 48.0) < 1e-12
    rate1 = unemployment_rate(u1, l1)
    assert abs(rate1 - 12.5) < 1e-12
    assert abs(participation_rate(l1, pia) - 60.0) < 1e-12

    # Traps:
    assert abs(unemployment_rate(u1, l0) - 12.0) < 1e-12  # denominador antigo
    assert abs(unemployment_rate(u1 + 2.0, l0) - 16.0) < 1e-12  # incluir desalentados em U
    assert abs(unemployment_rate(3.0, l1) - 6.25) < 1e-12  # esquecer U0
    assert abs(unemployment_rate(u1, pia) - 7.5) < 1e-12  # dividir pela PIA
    return rate1


def verify_ex_02() -> float:
    """Ex. 2 (cap03-ex-02): cadeia de variação na Curva de Phillips e salário real."""
    u_star = 5.0
    alpha = 0.6
    pi_e0 = 4.0

    # (a) Estímulo de demanda com u_t = 3,0% e v_t = 0
    pi_a = phillips_inflation(pi_e0, alpha, 3.0, u_star, 0.0)
    assert abs(pi_a - 5.2) < 1e-12
    real_wage_change_pct = ((1.04 / 1.052) - 1.0) * 100.0
    assert abs(round(real_wage_change_pct, 2) - (-1.14)) < 1e-12
    assert real_wage_change_pct < 0.0

    # (b) Choque agrícola v = +2,4 p.p. com u = u* = 5,0%
    v_shock = 2.4
    pi_b_anchored = phillips_inflation(pi_e0, alpha, u_star, u_star, v_shock)
    pi_b_unanchored = phillips_inflation(pi_a, alpha, u_star, u_star, v_shock)
    assert abs(pi_b_anchored - 6.4) < 1e-12
    assert abs(pi_b_unanchored - 7.6) < 1e-12

    # (c) Taxa de desemprego necessária para manter pi = 4,0% no regime desancorado
    u_c = phillips_required_unemployment(4.0, pi_a, alpha, u_star, v_shock)
    assert abs(u_c - 11.0) < 1e-12
    # Prova real
    assert abs(phillips_inflation(pi_a, alpha, u_c, u_star, v_shock) - 4.0) < 1e-12

    # (d) Comparação com regime ancorado
    u_d_anchored = phillips_required_unemployment(4.0, pi_e0, alpha, u_star, v_shock)
    assert abs(u_d_anchored - 9.0) < 1e-12
    assert abs((u_c - u_d_anchored) - 2.0) < 1e-12

    # Traps para u_c = 11,0%:
    assert abs(u_d_anchored - 9.0) < 1e-12  # usou expectativas ancoradas
    assert abs((u_c - u_star) - 6.0) < 1e-12  # esqueceu de somar u*
    assert abs((u_star + (pi_a + v_shock - 4.0)) - 8.6) < 1e-12  # ignorou alpha = 0,6
    assert abs(phillips_required_unemployment(4.0, pi_a, alpha, u_star, -v_shock) - 3.0) < 1e-12  # errou sinal de v
    return u_c


def verify_ex_03() -> None:
    """Ex. 3 (cap03-ex-03): verificação algébrica da Curva de Phillips de longo prazo (pi = pi^e)."""
    u_star = 5.0
    alpha = 0.5
    # Curto prazo: pi^e = 3%, pi = 8% com v = 0 exige u < u*
    u_short_run = phillips_required_unemployment(8.0, 3.0, alpha, u_star, 0.0)
    assert u_short_run < u_star
    # Longo prazo: quando pi^e converge para 8%, manter pi = 8% com v = 0 devolve u = u*
    u_long_run = phillips_required_unemployment(8.0, 8.0, alpha, u_star, 0.0)
    assert abs(u_long_run - u_star) < 1e-12


def verify_ex_04() -> None:
    """Ex. 4 (cap03-ex-04): auditoria aritmética do boletim conjuntural."""
    e0, l0 = 90.0, 100.0
    u0 = l0 - e0
    assert abs(u0 - 10.0) < 1e-12
    assert abs(unemployment_rate(u0, l0) - 10.0) < 1e-12

    e1, l1 = 90.0, 96.0
    u1 = l1 - e1
    assert abs(u1 - 6.0) < 1e-12
    assert abs(unemployment_rate(u1, l1) - 6.25) < 1e-12
    assert abs((e1 - e0) - 0.0) < 1e-12
    assert abs((u1 - u0) - (l1 - l0)) < 1e-12
    assert abs((unemployment_rate(u0, l0) - unemployment_rate(u1, l1)) - 3.75) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap03.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_chart_phillips_series()
    chk_desalento = verify_chk_desalento()
    verify_worked_phillips()
    ex01_u1 = verify_ex_01()
    ex02_u_c = verify_ex_02()
    verify_ex_03()
    verify_ex_04()

    validate_env_numeric_checks({
        "cap03-chk-desalento": chk_desalento,
        "cap03-ex-01": ex01_u1,
        "cap03-ex-02": ex02_u_c,
    })
    print("cap03_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
