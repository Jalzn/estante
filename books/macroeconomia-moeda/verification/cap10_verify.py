from __future__ import annotations

import json
import os


def keynesian_multiplier(c: float, t: float, m: float = 0.0) -> float:
    """Calcula o multiplicador fiscal k = 1 / (1 - c * (1 - t) + m)."""
    denom = 1.0 - c * (1.0 - t) + m
    assert denom > 0.0, f"Denominador inválido: {denom}"
    return 1.0 / denom


def verify_prose_numbers() -> None:
    """Valida todos os cálculos numéricos citados na prosa do Capítulo 10."""
    # Exemplo contábil de resultado primário vs. nominal (R$ trilhões)
    receitas_t = 2.10
    gastos_g = 2.00
    juros_j = 0.60
    s_prim = receitas_t - gastos_g
    s_nom = s_prim - juros_j
    assert abs(round(s_prim, 2) - 0.10) < 1e-12
    assert abs(round(s_nom, 2) - (-0.50)) < 1e-12

    # Caso extremo do multiplicador na Eq. (10.3)
    assert abs(keynesian_multiplier(0.0, 0.25) - 1.0) < 1e-12

    # Estabilizadores automáticos na Seção 3: choque privado de -R$ 20 bi com c = 0,80
    delta_i = -20.0
    k_no_tax = keynesian_multiplier(0.80, 0.0)
    k_with_tax = keynesian_multiplier(0.80, 0.25)
    assert abs(k_no_tax - 5.0) < 1e-12
    assert abs(k_with_tax - 2.5) < 1e-12
    delta_y_no_tax = k_no_tax * delta_i
    delta_y_with_tax = k_with_tax * delta_i
    assert abs(delta_y_no_tax - (-100.0)) < 1e-12
    assert abs(delta_y_with_tax - (-50.0)) < 1e-12


def verify_worked_multiplicador() -> None:
    """Valida cap10-ex-multiplicador-crowding-out (ΔG = 20 bi, c = 0,8, t = 0,25)."""
    delta_g = 20.0
    c = 0.80
    t = 0.25

    # Passo 1: fração recirculada e multiplicador simples
    recirculated = c * (1.0 - t)
    k = keynesian_multiplier(c, t)
    assert abs(recirculated - 0.60) < 1e-12
    assert abs(k - 2.50) < 1e-12

    # Passo 2: recessão / ZLB (ΔI = 0)
    delta_y_rec = k * delta_g
    delta_t_rec = t * delta_y_rec
    delta_s_prim_rec = delta_t_rec - delta_g
    assert abs(delta_y_rec - 50.0) < 1e-12
    assert abs(delta_t_rec - 12.5) < 1e-12
    assert abs(delta_s_prim_rec - (-7.5)) < 1e-12

    # Passo 3: pleno emprego com crowding out (ΔI = -16 bi)
    delta_i_pleno = -16.0
    delta_a_pleno = delta_g + delta_i_pleno
    assert abs(delta_a_pleno - 4.0) < 1e-12

    # Passo 4 (faded): expansão efetiva do PIB, multiplicador efetivo e déficit primário líquido
    delta_y_pleno = k * delta_a_pleno
    k_ef_pleno = delta_y_pleno / delta_g
    delta_t_pleno = t * delta_y_pleno
    delta_s_prim_pleno = delta_t_pleno - delta_g
    assert abs(delta_y_pleno - 10.0) < 1e-12
    assert abs(k_ef_pleno - 0.50) < 1e-12
    assert abs(delta_t_pleno - 2.5) < 1e-12
    assert abs(delta_s_prim_pleno - (-17.5)) < 1e-12


def verify_chart_multiplicador_regimes() -> None:
    """Valida a série estilizada calibrada de cap10-chart-multiplicador-regimes."""
    # Parâmetros comuns da calibração estilizada: c = 0,80 e t = 0,25
    c = 0.80
    t = 0.25

    # Fórmula efetiva estilizada: k_ef = (1 - lambda_co) / (1 - c*(1 - t) + m)
    # onde lambda_co = -ΔI / ΔG representa a fração de crowding out pelo juro.
    regimes = [
        ("Pleno emprego", 0.00, 0.80, 0.50),
        ("Economia aberta", 0.40, 0.00, 1.25),
        ("Com ociosidade", 0.00, 0.30, 1.75),
        ("Recessão (ZLB)", 0.00, 0.00, 2.50),
    ]

    values: list[float] = []
    for name, m, lambda_co, expected in regimes:
        k_ef = (1.0 - lambda_co) * keynesian_multiplier(c, t, m)
        assert abs(round(k_ef, 2) - expected) < 1e-12, (
            f"Regime '{name}': esperado {expected}, obtido {k_ef}"
        )
        values.append(round(k_ef, 2))

    # Garante ordenação estritamente crescente entre os 4 regimes
    assert values == sorted(values) and len(set(values)) == 4


def verify_ex_01() -> float:
    """Ex 1: resultado primário, nominal e poupança privada via saldos setoriais."""
    t_rev = 920.0
    g_spend = 960.0
    interest_j = 140.0
    inv_i = 540.0
    net_exports = 0.0

    # (a) Resultado primário e nominal
    s_prim = t_rev - g_spend
    s_nom = s_prim - interest_j
    assert abs(s_prim - (-40.0)) < 1e-12
    assert abs(s_nom - (-180.0)) < 1e-12

    # (b) Identidade (S_priv - I) + (T - G - J) = X - M
    #     => S_priv = I - S_nom + (X - M) = I + (G + J - T) + (X - M)
    s_priv = inv_i - s_nom + net_exports
    expected = round(s_priv, 2)
    assert abs(expected - 720.0) < 1e-12

    # Checagem direta da identidade com juros J
    assert abs((s_priv - inv_i) + (t_rev - g_spend - interest_j) - net_exports) < 1e-12
    assert abs((s_priv - inv_i) + s_nom - net_exports) < 1e-12

    # Armadilhas (traps) estritamente disjuntas em torno de expected = 720.0
    trap_omitted_j = inv_i - s_prim  # 580 (omitiu J = 140, usou -S_prim = 40)
    trap_sign = inv_i + s_nom  # 360 (subtraiu 180 de I em vez de somar)
    trap_deficit_nom_pos = -s_nom  # 180 (apenas o déficit nominal positivo)
    trap_s_nom = s_nom  # -180 (apenas S_nom)
    assert abs(trap_omitted_j - 580.0) < 1e-12
    assert abs(trap_sign - 360.0) < 1e-12
    assert abs(trap_deficit_nom_pos - 180.0) < 1e-12
    assert abs(trap_s_nom - (-180.0)) < 1e-12

    return expected


def verify_ex_02() -> float:
    """Ex 2: multiplicador em economia aberta, crowding out e déficit primário líquido."""
    c = 0.75
    t = 0.20
    m = 0.20
    delta_g = 30.0
    delta_i = -15.0

    # (a) Multiplicador de economia aberta
    k_open = keynesian_multiplier(c, t, m)
    assert abs(k_open - (5.0 / 3.0)) < 1e-12
    assert abs(round(k_open, 2) - 1.67) < 1e-12

    # (b) Variação do PIB e multiplicador efetivo
    delta_a = delta_g + delta_i
    assert abs(delta_a - 15.0) < 1e-12
    delta_y = k_open * delta_a
    expected = round(delta_y, 2)
    assert abs(expected - 25.0) < 1e-12

    k_ef = delta_y / delta_g
    assert abs(k_ef - (5.0 / 6.0)) < 1e-12
    assert abs(round(k_ef, 2) - 0.83) < 1e-12

    # (c) Variação do resultado primário
    delta_t = t * delta_y
    delta_s_prim = delta_t - delta_g
    assert abs(delta_t - 5.0) < 1e-12
    assert abs(delta_s_prim - (-25.0)) < 1e-12

    # Armadilhas (traps)
    trap_no_co = k_open * delta_g  # 50,0
    k_closed = keynesian_multiplier(c, t, 0.0)
    trap_no_import = k_closed * delta_a  # 37,5
    trap_no_both = k_closed * delta_g  # 75,0
    trap_no_mult = delta_a  # 15,0
    assert abs(trap_no_co - 50.0) < 1e-12
    assert abs(trap_no_import - 37.5) < 1e-12
    assert abs(trap_no_both - 75.0) < 1e-12
    assert abs(trap_no_mult - 15.0) < 1e-12

    return expected


def verify_ex_03() -> None:
    """Ex 3: cadeia de variação sobre estabilizadores automáticos sob choque de investimento."""
    c = 0.75
    delta_i = -44.0

    # Alíquota baixa t1 = 0,20
    k_low = keynesian_multiplier(c, 0.20)
    delta_y_low = k_low * delta_i
    assert abs(k_low - 2.50) < 1e-12
    assert abs(delta_y_low - (-110.0)) < 1e-12

    # Alíquota mais alta t2 = 0,40
    k_high = keynesian_multiplier(c, 0.40)
    delta_y_high = k_high * delta_i
    assert abs(round(k_high, 2) - 1.82) < 1e-12
    assert abs(delta_y_high - (-80.0)) < 1e-12

    # Amortecimento obtido pelo estabilizador automático mais forte
    cushion = abs(delta_y_low) - abs(delta_y_high)
    assert abs(cushion - 30.0) < 1e-12


def verify_ex_04() -> None:
    """Ex 4: checagem quantitativa de apoio ao claim_eval (paradoxo do corte pró-cíclico)."""
    # Em recessão com c = 0,80 e t = 0,25 (k = 2,5), cortar ΔG = -20 bi derruba Y em -50 bi
    # e reduz arrecadação em -12,5 bi, melhorando o primário em apenas +7,5 bi (37,5% do corte).
    k = keynesian_multiplier(0.80, 0.25)
    cut_g = -20.0
    delta_y = k * cut_g
    delta_t = 0.25 * delta_y
    net_primary_gain = delta_t - cut_g
    share_saved = (net_primary_gain / abs(cut_g)) * 100.0
    assert abs(delta_y - (-50.0)) < 1e-12
    assert abs(delta_t - (-12.5)) < 1e-12
    assert abs(net_primary_gain - 7.5) < 1e-12
    assert abs(share_saved - 37.5) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap10.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_worked_multiplicador()
    verify_chart_multiplicador_regimes()
    ex01_s_priv = verify_ex_01()
    ex02_delta_y = verify_ex_02()
    verify_ex_03()
    verify_ex_04()

    validate_env_numeric_checks({
        "cap10-ex-01": ex01_s_priv,
        "cap10-ex-02": ex02_delta_y,
    })
    print("cap10_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
