from __future__ import annotations

import json
import os


def fisher_exact(i_pct: float, pi_pct: float) -> float:
    """Calcula a taxa de juros real exata em % pela equacao de Fisher."""
    i = i_pct / 100.0
    pi = pi_pct / 100.0
    return ((1.0 + i) / (1.0 + pi) - 1.0) * 100.0


def verify_bcb_sgs_chart_and_prose() -> None:
    """Valida os saldos oficiais do BCB SGS (dez. 2024) e percentuais citados no texto e grafico."""
    # Saldos oficiais BCB SGS em fim de periodo (dezembro de 2024), em R$ mil:
    # Serie 1788: Base monetaria restrita
    # Serie 27789: Papel-moeda em poder do publico (PMPP)
    # Serie 27790: Depositos a vista
    # Serie 27791: M1
    # Serie 1835: Depositos de poupanca
    # Serie 27809: Titulos privados emitidos por instituicoes depositarias
    # Serie 27810: M2
    base_mil = 451_213_588.0
    pmpp_mil = 307_989_416.0
    dep_vista_mil = 369_286_093.0
    m1_mil = 677_275_508.0
    poupanca_mil = 1_036_033_826.0
    tit_priv_mil = 4_945_083_570.0
    m2_mil = 6_658_392_904.0

    # Aditividade contabil (arredondamento maximo de 1 milhar na serie oficial do BCB)
    assert abs((pmpp_mil + dep_vista_mil) - m1_mil) <= 2.0
    assert abs((m1_mil + poupanca_mil + tit_priv_mil) - m2_mil) <= 2.0

    # Conversao para R$ bilhoes e R$ trilhoes
    base_bi = base_mil / 1e6
    pmpp_bi = pmpp_mil / 1e6
    m1_bi = m1_mil / 1e6
    m2_tri = m2_mil / 1e9

    assert abs(round(base_bi, 1) - 451.2) < 1e-12
    assert abs(round(pmpp_bi, 1) - 308.0) < 1e-12
    assert abs(round(m1_bi, 1) - 677.3) < 1e-12
    assert abs(round(m2_tri, 2) - 6.66) < 1e-12

    # Valores em R$ trilhoes exibidos nas 4 barras do grafico cap04-chart-composicao-m1
    chart_trilhoes = [
        round(pmpp_mil / 1e9, 2),
        round(dep_vista_mil / 1e9, 2),
        round(poupanca_mil / 1e9, 2),
        round(tit_priv_mil / 1e9, 2),
    ]
    assert chart_trilhoes == [0.31, 0.37, 1.04, 4.95]

    # Participacoes percentuais em M1 e M2 citadas na prosa e anotacoes
    share_pmpp_m1 = (pmpp_mil / m1_mil) * 100.0
    share_dep_vista_m1 = (dep_vista_mil / m1_mil) * 100.0
    assert abs(round(share_pmpp_m1, 1) - 45.5) < 1e-12
    assert abs(round(share_dep_vista_m1, 1) - 54.5) < 1e-12

    share_pmpp_m2 = (pmpp_mil / m2_mil) * 100.0
    share_dep_vista_m2 = (dep_vista_mil / m2_mil) * 100.0
    share_poup_m2 = (poupanca_mil / m2_mil) * 100.0
    share_tit_priv_m2 = (tit_priv_mil / m2_mil) * 100.0
    share_digital_m2 = ((m2_mil - pmpp_mil) / m2_mil) * 100.0

    assert abs(round(share_pmpp_m2, 1) - 4.6) < 1e-12
    assert abs(round(share_dep_vista_m2, 1) - 5.5) < 1e-12
    assert abs(round(share_poup_m2, 1) - 15.6) < 1e-12
    assert abs(round(share_tit_priv_m2, 1) - 74.3) < 1e-12
    assert share_pmpp_m2 < 5.0
    assert share_digital_m2 > 95.0


def verify_worked_agregados() -> None:
    """Valida o worked_example cap04-ex-agregados-velocidade."""
    y_nom = 2_400.0
    c_pub_0 = 120.0
    r_0 = 80.0
    d_vista_0 = 280.0
    d_prazo_0 = 1_200.0

    # Passo 1: base monetaria e agregados iniciais
    b_0 = c_pub_0 + r_0
    m1_0 = c_pub_0 + d_vista_0
    m2_0 = m1_0 + d_prazo_0
    assert abs(b_0 - 200.0) < 1e-12
    assert abs(m1_0 - 400.0) < 1e-12
    assert abs(m2_0 - 1_600.0) < 1e-12
    assert abs((c_pub_0 / m1_0) * 100.0 - 30.0) < 1e-12
    assert abs((c_pub_0 / m2_0) * 100.0 - 7.5) < 1e-12

    # Passo 2: velocidade inicial
    v_0 = y_nom / m1_0
    assert abs(v_0 - 6.0) < 1e-12

    # Passo 3 (faded): migracao de R$ 40 bi de especie e R$ 60 bi de depositos a vista para D_prazo
    c_pub_1 = c_pub_0 - 40.0
    d_vista_1 = d_vista_0 - 60.0
    d_prazo_1 = d_prazo_0 + 100.0
    m1_1 = c_pub_1 + d_vista_1
    m2_1 = m1_1 + d_prazo_1
    v_1 = y_nom / m1_1
    v_pct_change = ((v_1 / v_0) - 1.0) * 100.0

    assert abs(c_pub_1 - 80.0) < 1e-12
    assert abs(d_vista_1 - 220.0) < 1e-12
    assert abs(d_prazo_1 - 1_300.0) < 1e-12
    assert abs(m1_1 - 300.0) < 1e-12
    assert abs(m2_1 - 1_600.0) < 1e-12
    assert abs(v_1 - 8.0) < 1e-12
    assert abs(round(v_pct_change, 2) - 33.33) < 1e-12


def verify_ex_01() -> float:
    """Ex 1: calculo de B, M1, M2 e participacao de C_pub em M2, mais traps."""
    c_pub = 180.0
    r_bank = 120.0
    d_vista = 420.0
    d_prazo = 1_800.0

    b_val = c_pub + r_bank
    m1_val = c_pub + d_vista
    m2_val = m1_val + d_prazo
    pmpp_share_m2 = (c_pub / m2_val) * 100.0

    assert abs(b_val - 300.0) < 1e-12
    assert abs(m1_val - 600.0) < 1e-12
    assert abs(m2_val - 2_400.0) < 1e-12
    assert abs(pmpp_share_m2 - 7.5) < 1e-12

    # Traps mapeadas em numeric_check
    trap_with_reserves = c_pub + d_vista + r_bank
    assert abs(trap_with_reserves - 720.0) < 1e-12
    assert abs(b_val - 300.0) < 1e-12
    assert abs(m2_val - 2_400.0) < 1e-12
    assert abs(d_vista - 420.0) < 1e-12

    return m1_val


def verify_ex_02() -> float:
    """Ex 2: equacao de trocas intercalada com composicao multiplicativa (cap02 + cap04)."""
    y_nom_1 = 2_000.0
    m1_1 = 400.0
    v_1 = y_nom_1 / m1_1
    assert abs(v_1 - 5.0) < 1e-12

    g = 0.05
    pi = 0.10
    dm = 0.20

    # (a) Composicao multiplicativa exata
    nom_factor = (1.0 + g) * (1.0 + pi)
    assert abs(nom_factor - 1.155) < 1e-12
    y_nom_2 = y_nom_1 * nom_factor
    m1_2 = m1_1 * (1.0 + dm)
    assert abs(y_nom_2 - 2_310.0) < 1e-12
    assert abs(m1_2 - 480.0) < 1e-12

    # (b) Nova velocidade exata
    v_2 = y_nom_2 / m1_2
    assert abs(v_2 - 4.8125) < 1e-12
    v_2_rounded = round(v_2, 2)
    assert abs(v_2_rounded - 4.81) < 1e-12

    # Via alternativa por razao de fatores
    v_2_alt = v_1 * nom_factor / (1.0 + dm)
    assert abs(v_2_alt - v_2) < 1e-12

    # Variacao percentual de V
    v_change_pct = ((v_2 / v_1) - 1.0) * 100.0
    assert abs(v_change_pct - (-3.75)) < 1e-12

    # Sanity check: M1_2 * V_2 == Y_nom_2
    assert abs(m1_2 * v_2 - y_nom_2) < 1e-12

    # Traps mapeadas em numeric_check
    trap_linear = (y_nom_1 * (1.0 + g + pi)) / m1_2
    assert abs(round(trap_linear, 2) - 4.79) < 1e-12
    trap_old_m1 = y_nom_2 / m1_1
    assert abs(round(trap_old_m1, 2) - 5.78) < 1e-12
    trap_old_y = y_nom_1 / m1_2
    assert abs(round(trap_old_y, 2) - 4.17) < 1e-12
    trap_inverted = m1_2 / y_nom_2
    assert abs(round(trap_inverted, 2) - 0.21) < 1e-12

    return v_2_rounded


def verify_ex_03() -> None:
    """Ex 3: intercalacao cap02 + cap04 (Fisher com i=0%, perda de funcoes e choque de V)."""
    # (a) Juro real de saldo parado (i = 0%) sob inflacao de 3% e 40%
    r_low = fisher_exact(0.0, 3.0)
    r_high = fisher_exact(0.0, 40.0)
    assert abs(round(r_low, 2) - (-2.91)) < 1e-12
    assert abs(round(r_high, 2) - (-28.57)) < 1e-12

    # (c) Reducao de 20% em M1 com Y_nom fixo -> alta exata de +25,0% em V
    v_ratio = 1.0 / 0.80
    assert abs(v_ratio - 1.25) < 1e-12
    v_increase_pct = (v_ratio - 1.0) * 100.0
    assert abs(v_increase_pct - 25.0) < 1e-12
    assert abs(0.80 * v_ratio - 1.0) < 1e-12


def verify_ex_04() -> None:
    """Ex 4: teste numerico de suporte ao claim_eval sobre MV = PY com V variavel."""
    m_ratio = 1.10
    v_ratio = 0.92
    y_ratio = 1.02
    p_ratio = (m_ratio * v_ratio) / y_ratio
    p_change_pct = (p_ratio - 1.0) * 100.0
    assert abs(round(p_ratio, 4) - 0.9922) < 1e-12
    assert abs(round(p_change_pct, 2) - (-0.78)) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap04.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_bcb_sgs_chart_and_prose()
    verify_worked_agregados()
    ex01_m1 = verify_ex_01()
    ex02_v2 = verify_ex_02()
    verify_ex_03()
    verify_ex_04()

    validate_env_numeric_checks({
        "cap04-ex-01": ex01_m1,
        "cap04-ex-02": ex02_v2,
    })
    print("cap04_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
