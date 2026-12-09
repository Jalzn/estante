from __future__ import annotations

import json
import os


def taylor_rule(
    r_star: float,
    pi_star: float,
    pi_curr: float,
    y_gap: float,
    phi_pi: float = 1.5,
    phi_y: float = 0.5,
) -> float:
    """Calcula a taxa nominal i_t (em %) pela Regra de Taylor:
    i_t = r* + pi* + phi_pi * (pi_t - pi*) + phi_y * y_gap.
    """
    return r_star + pi_star + phi_pi * (pi_curr - pi_star) + phi_y * y_gap


def taylor_rule_equiv(
    r_star: float,
    pi_star: float,
    pi_curr: float,
    y_gap: float,
    phi_pi: float = 1.5,
    phi_y: float = 0.5,
) -> float:
    """Forma equivalente original de Taylor (1993):
    i_t = r* + pi_t + (phi_pi - 1) * (pi_t - pi*) + phi_y * y_gap.
    """
    return r_star + pi_curr + (phi_pi - 1.0) * (pi_curr - pi_star) + phi_y * y_gap


def fisher_exact(i_pct: float, pi_pct: float) -> float:
    """Calcula a taxa de juros real exata em % pela equacao de Fisher."""
    i = i_pct / 100.0
    pi = pi_pct / 100.0
    return ((1.0 + i) / (1.0 + pi) - 1.0) * 100.0


def verify_prose_and_taylor() -> None:
    """Valida a equivalencia algebrica e os casos extremos da Equacao (7.1)."""
    # Testar equivalencia das duas formas da Regra de Taylor
    for pi_curr in (2.0, 3.0, 4.0, 5.5, 7.0):
        for phi_pi in (0.6, 0.8, 1.5):
            for y_gap in (-2.0, 0.0, 1.0, 2.0):
                i_a = taylor_rule(4.5, 3.0, pi_curr, y_gap, phi_pi=phi_pi)
                i_b = taylor_rule_equiv(4.5, 3.0, pi_curr, y_gap, phi_pi=phi_pi)
                assert abs(i_a - i_b) < 1e-12

    # Caso extremo de equilibrio: r* = 4,5%, pi* = 3,0%, pi_t = 3,0%, y_gap = 0%
    i_eq = taylor_rule(4.5, 3.0, 3.0, 0.0, phi_pi=1.5)
    r_eq_exact = fisher_exact(i_eq, 3.0)
    assert abs(i_eq - 7.5) < 1e-12
    assert abs(round(r_eq_exact, 2) - 4.37) < 1e-12

    # Salto de +1,0 p.p. na inflacao (3,0% -> 4,0%) com hiato nulo
    i_strong = taylor_rule(4.5, 3.0, 4.0, 0.0, phi_pi=1.5)
    r_strong_approx = i_strong - 4.0
    r_strong_exact = fisher_exact(i_strong, 4.0)
    assert abs(i_strong - 9.0) < 1e-12
    assert abs(r_strong_approx - 5.0) < 1e-12
    assert abs(round(r_strong_exact, 2) - 4.81) < 1e-12
    assert r_strong_exact > r_eq_exact

    i_weak = taylor_rule(4.5, 3.0, 4.0, 0.0, phi_pi=0.8)
    r_weak_approx = i_weak - 4.0
    r_weak_exact = fisher_exact(i_weak, 4.0)
    assert abs(i_weak - 8.3) < 1e-12
    assert abs(r_weak_approx - 4.3) < 1e-12
    assert abs(round(r_weak_exact, 2) - 4.13) < 1e-12
    assert r_weak_exact < r_eq_exact


def verify_lab_taylor() -> None:
    """Valida a configuracao inicial e os experimentos do lab cap07-lab-taylor."""
    # Props iniciais: neutralRealRate=4.5, inflationTarget=3.0, currentInflation=5.5, outputGap=1.0, phiPi=1.5
    i_init = taylor_rule(4.5, 3.0, 5.5, 1.0, phi_pi=1.5, phi_y=0.5)
    r_init_approx = i_init - 5.5
    r_init_exact = fisher_exact(i_init, 5.5)
    assert abs(i_init - 11.75) < 1e-12
    assert abs(r_init_approx - 6.25) < 1e-12
    assert abs(round(r_init_exact, 2) - 5.92) < 1e-12
    assert r_init_exact > 4.5

    # Experimento 1: reduzir Reacao a inflacao para 0,6 mantendo demais parametros
    i_low = taylor_rule(4.5, 3.0, 5.5, 1.0, phi_pi=0.6, phi_y=0.5)
    r_low_approx = i_low - 5.5
    r_low_exact = fisher_exact(i_low, 5.5)
    assert abs(i_low - 9.5) < 1e-12
    assert abs(r_low_approx - 4.0) < 1e-12
    assert abs(round(r_low_exact, 2) - 3.79) < 1e-12
    assert r_low_exact < 4.5


def verify_worked_taylor() -> None:
    """Valida o worked_example cap07-ex-taylor-comparado."""
    r_star = 4.0
    pi_star = 3.0

    # Estado inicial: pi_0 = 3,0%, y_gap = 0,0%
    i0 = taylor_rule(r_star, pi_star, 3.0, 0.0, phi_pi=1.5)
    r0 = fisher_exact(i0, 3.0)
    assert abs(i0 - 7.0) < 1e-12
    assert abs(round(r0, 2) - 3.88) < 1e-12

    # Passo 1: choque pi_1 = 7,0%, y_gap = 0,0%, com phi_pi = 1,5 (Princípio de Taylor respeitado)
    i1_a = taylor_rule(r_star, pi_star, 7.0, 0.0, phi_pi=1.5)
    r1_a = fisher_exact(i1_a, 7.0)
    delta_r_a = r1_a - r0
    assert abs(i1_a - 13.0) < 1e-12
    assert abs(round(r1_a, 2) - 5.61) < 1e-12
    assert abs(round(delta_r_a, 2) - 1.72) < 1e-12
    assert r1_a > r_star

    # Passo 2: mesmo choque pi_1 = 7,0%, y_gap = 0,0%, com phi_pi = 0,8 (violando o Princípio de Taylor)
    i1_b = taylor_rule(r_star, pi_star, 7.0, 0.0, phi_pi=0.8)
    r1_b = fisher_exact(i1_b, 7.0)
    delta_r_b = r1_b - r0
    assert abs(i1_b - 10.2) < 1e-12
    assert abs(round(r1_b, 2) - 2.99) < 1e-12
    assert abs(round(delta_r_b, 2) - (-0.89)) < 1e-12
    assert r1_b < r_star

    # Passo 3 (faded): pi_1 = 7,0%, y_gap = +2,0%, com phi_pi = 1,5 e phi_y = 0,5
    i1_c = taylor_rule(r_star, pi_star, 7.0, 2.0, phi_pi=1.5, phi_y=0.5)
    r1_c = fisher_exact(i1_c, 7.0)
    assert abs(i1_c - 14.0) < 1e-12
    assert abs(round(r1_c, 2) - 6.54) < 1e-12


def verify_ex_01() -> float:
    """Ex 1: Regra de Taylor em desaceleracao (r*=3,5%, pi*=3,0%, pi=2,0%, y_gap=-2,0%)."""
    r_star = 3.5
    pi_star = 3.0
    pi_t = 2.0
    y_gap = -2.0
    i_t = taylor_rule(r_star, pi_star, pi_t, y_gap, phi_pi=1.5, phi_y=0.5)
    assert abs(i_t - 4.0) < 1e-12

    # Conferencia pela forma equivalente e taxa neutra nominal
    i_equiv = taylor_rule_equiv(r_star, pi_star, pi_t, y_gap, phi_pi=1.5, phi_y=0.5)
    assert abs(i_equiv - i_t) < 1e-12
    i_neutral = r_star + pi_star
    assert abs(i_neutral - 6.5) < 1e-12
    assert i_t < i_neutral

    # Armadilhas (traps)
    trap_abs_signs = i_neutral + 1.5 * abs(pi_t - pi_star) + 0.5 * abs(y_gap)  # 9,0%
    assert abs(trap_abs_signs - 9.0) < 1e-12
    trap_no_gap = i_neutral + 1.5 * (pi_t - pi_star)  # 5,0%
    assert abs(trap_no_gap - 5.0) < 1e-12
    trap_pos_gap = taylor_rule(r_star, pi_star, pi_t, +2.0, phi_pi=1.5, phi_y=0.5)  # 6,0%
    assert abs(trap_pos_gap - 6.0) < 1e-12
    trap_double_count_pi = r_star + pi_t + 1.5 * (pi_t - pi_star) + 0.5 * y_gap  # 3,0%
    assert abs(trap_double_count_pi - 3.0) < 1e-12

    return round(i_t, 2)


def verify_ex_02() -> float:
    """Ex 2 (intercalado cap02 + cap07): Taylor + Fisher exata sob erro em r*."""
    r_star_est = 4.5
    r_star_true = 6.0
    pi_star = 3.0
    pi_t = 6.0
    y_gap = 0.0

    i_t = taylor_rule(r_star_est, pi_star, pi_t, y_gap, phi_pi=1.5, phi_y=0.5)
    assert abs(i_t - 12.0) < 1e-12

    r_exact = fisher_exact(i_t, pi_t)
    expected = round(r_exact, 2)
    assert abs(expected - 5.66) < 1e-12

    # Comparacao com o juro neutro real verdadeiro (6,0%) -> politica ainda expansionista
    gap_to_true_neutral = r_exact - r_star_true
    assert abs(round(gap_to_true_neutral, 2) - (-0.34)) < 1e-12
    assert r_exact < r_star_true

    # Armadilhas (traps)
    trap_linear_fisher = i_t - pi_t  # 6,00%
    assert abs(trap_linear_fisher - 6.0) < 1e-12
    trap_nominal = i_t  # 12,00%
    assert abs(trap_nominal - 12.0) < 1e-12
    trap_divide_by_target = fisher_exact(i_t, pi_star)  # 8,74%
    assert abs(round(trap_divide_by_target, 2) - 8.74) < 1e-12
    i_wrong_phi = taylor_rule(r_star_est, pi_star, pi_t, y_gap, phi_pi=0.5, phi_y=0.5)  # 9,0%
    trap_wrong_phi = fisher_exact(i_wrong_phi, pi_t)  # 2,83%
    assert abs(round(trap_wrong_phi, 2) - 2.83) < 1e-12

    return expected


def verify_ex_03() -> None:
    """Ex 3 (intercalado cap03 + cap07): choque de oferta, Curva de Phillips e Taylor."""
    r_star = 2.0
    pi_star = 2.0
    u_star = 5.0
    alpha = 0.5
    v_shock = 3.0
    u1 = 6.0
    y_gap = -2.0

    # (a) Expectativas ancoradas: pi_e = 2,0%
    pi1_a = 2.0 - alpha * (u1 - u_star) + v_shock
    assert abs(pi1_a - 4.5) < 1e-12
    i1_a = taylor_rule(r_star, pi_star, pi1_a, y_gap, phi_pi=1.5, phi_y=0.5)
    assert abs(i1_a - 6.75) < 1e-12
    r1_a = fisher_exact(i1_a, pi1_a)
    assert abs(round(r1_a, 2) - 2.15) < 1e-12

    # (b) Expectativas desancoradas: pi_e = 4,0%
    pi1_b = 4.0 - alpha * (u1 - u_star) + v_shock
    assert abs(pi1_b - 6.5) < 1e-12
    i1_b = taylor_rule(r_star, pi_star, pi1_b, y_gap, phi_pi=1.5, phi_y=0.5)
    assert abs(i1_b - 9.75) < 1e-12
    r1_b = fisher_exact(i1_b, pi1_b)
    assert abs(round(r1_b, 2) - 3.05) < 1e-12

    # (c) Diferencas de aperto exigido pela perda de credibilidade
    assert abs((i1_b - i1_a) - 3.0) < 1e-12
    assert abs(round(r1_b - r1_a, 2) - 0.90) < 1e-12


def verify_ex_04() -> None:
    """Ex 4: contas de apoio ao claim_eval sobre juro nominal de dois digitos."""
    r_neg = fisher_exact(11.0, 12.0)
    assert abs(round(r_neg, 2) - (-0.89)) < 1e-12
    assert r_neg < 0.0

    r_below_neutral = fisher_exact(11.0, 7.0)
    assert abs(round(r_below_neutral, 2) - 3.74) < 1e-12
    assert r_below_neutral < 4.5


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap07.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_prose_and_taylor()
    verify_lab_taylor()
    verify_worked_taylor()
    ex01_rate = verify_ex_01()
    ex02_real = verify_ex_02()
    verify_ex_03()
    verify_ex_04()

    validate_env_numeric_checks({
        "cap07-ex-01": ex01_rate,
        "cap07-ex-02": ex02_real,
    })
    print("cap07_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
