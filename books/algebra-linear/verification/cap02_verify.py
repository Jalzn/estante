from __future__ import annotations

import json
import math
import os
from fractions import Fraction
from typing import Dict, List, Tuple

import numpy as np


def rref_exact(aug: List[List[Fraction]]) -> List[List[Fraction]]:
    """Calcula a forma escalonada reduzida por linhas (RREF) em aritmética exata."""
    M = [row[:] for row in aug]
    m = len(M)
    n_total = len(M[0])
    pivot_row = 0
    for col in range(n_total - 1):
        if pivot_row >= m:
            break
        sel = None
        for r in range(pivot_row, m):
            if M[r][col] != 0:
                sel = r
                break
        if sel is None:
            continue
        M[pivot_row], M[sel] = M[sel], M[pivot_row]
        piv = M[pivot_row][col]
        M[pivot_row] = [val / piv for val in M[pivot_row]]
        for r in range(m):
            if r != pivot_row and M[r][col] != 0:
                factor = M[r][col]
                M[r] = [M[r][c] - factor * M[pivot_row][c] for c in range(n_total)]
        pivot_row += 1
    return M


def gauss_solve_partial_pivoting(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resolve Ax = b por eliminação de Gauss com pivoteamento parcial."""
    U = A.astype(np.float64, copy=True)
    y = b.astype(np.float64, copy=True)
    n = U.shape[0]

    for k in range(n - 1):
        piv = k + int(np.argmax(np.abs(U[k:, k])))
        if U[piv, k] == 0.0:
            raise ValueError("Matriz singular: pivô nulo encontrado.")
        if piv != k:
            U[[k, piv]] = U[[piv, k]]
            y[[k, piv]] = y[[piv, k]]
        for i in range(k + 1, n):
            m_ik = U[i, k] / U[k, k]
            assert abs(m_ik) <= 1.0 + 1e-15
            U[i, k:] -= m_ik * U[k, k:]
            y[i] -= m_ik * y[k]

    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1 :] @ x[i + 1 :]) / U[i, i]
    return x


def gauss_solve_no_pivoting(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resolve Ax = b por eliminação de Gauss sem pivoteamento (para contraste)."""
    U = A.astype(np.float64, copy=True)
    y = b.astype(np.float64, copy=True)
    n = U.shape[0]
    for k in range(n - 1):
        for i in range(k + 1, n):
            m_ik = U[i, k] / U[k, k]
            U[i, k:] -= m_ik * U[k, k:]
            y[i] -= m_ik * y[k]
    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1 :] @ x[i + 1 :]) / U[i, i]
    return x


def round_sig(val: float, sig: int = 3) -> float:
    """Arredonda float para `sig` algarismos significativos."""
    if val == 0.0:
        return 0.0
    return round(val, sig - 1 - int(math.floor(math.log10(abs(val)))))


def verify_lab_gauss() -> None:
    """Valida o sistema 2x2 padrão do laboratório linear-system-geometry."""
    A = np.array([[2.0, -1.0], [1.0, 2.0]])
    b = np.array([3.0, 4.0])
    x = np.linalg.solve(A, b)
    assert np.allclose(x, np.array([2.0, 1.0]), atol=1e-12)
    # Visão por colunas: 2*[2, 1]^T + 1*[-1, 2]^T = [3, 4]^T
    col_comb = x[0] * A[:, 0] + x[1] * A[:, 1]
    assert np.allclose(col_comb, b, atol=1e-12)


def verify_we_malha_3x3() -> None:
    """Valida o Exemplo 2.1 (Malha de Sensores 3x3) e suas variantes livre e incompatível."""
    # Caso 1: solução única
    A = np.array(
        [
            [2.0, 1.0, -1.0],
            [-4.0, -1.0, 5.0],
            [2.0, 3.0, 4.0],
        ]
    )
    b = np.array([3.0, 1.0, 15.0])
    x = gauss_solve_partial_pivoting(A, b)
    x_ref = np.linalg.solve(A, b)
    assert np.allclose(x, np.array([2.0, 1.0, 2.0]), atol=1e-12)
    assert np.allclose(x, x_ref, atol=1e-12)

    # Verifica REF intermediária manual (sem troca de linhas):
    # L2 <- L2 + 2L1, L3 <- L3 - L1, depois L3 <- L3 - 2L2
    aug = np.column_stack([A, b]).astype(np.float64)
    aug[1] = aug[1] + 2.0 * aug[0]
    aug[2] = aug[2] - aug[0]
    aug[2] = aug[2] - 2.0 * aug[1]
    expected_ref = np.array(
        [
            [2.0, 1.0, -1.0, 3.0],
            [0.0, 1.0, 3.0, 7.0],
            [0.0, 0.0, -1.0, -2.0],
        ]
    )
    assert np.allclose(aug, expected_ref, atol=1e-12)

    # Verifica RREF exata
    rref_u = rref_exact(
        [
            [Fraction(2), Fraction(1), Fraction(-1), Fraction(3)],
            [Fraction(-4), Fraction(-1), Fraction(5), Fraction(1)],
            [Fraction(2), Fraction(3), Fraction(4), Fraction(15)],
        ]
    )
    assert rref_u == [
        [Fraction(1), Fraction(0), Fraction(0), Fraction(2)],
        [Fraction(0), Fraction(1), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(0), Fraction(1), Fraction(2)],
    ]

    # Caso 2: sensor redundante (variável livre x3)
    A_red = np.array(
        [
            [2.0, 1.0, -1.0],
            [-4.0, -1.0, 5.0],
            [2.0, 3.0, 5.0],
        ]
    )
    b_red = np.array([3.0, 1.0, 17.0])
    rref_free = rref_exact(
        [
            [Fraction(2), Fraction(1), Fraction(-1), Fraction(3)],
            [Fraction(-4), Fraction(-1), Fraction(5), Fraction(1)],
            [Fraction(2), Fraction(3), Fraction(5), Fraction(17)],
        ]
    )
    assert rref_free == [
        [Fraction(1), Fraction(0), Fraction(-2), Fraction(-2)],
        [Fraction(0), Fraction(1), Fraction(3), Fraction(7)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
    ]
    x_p = np.array([-2.0, 7.0, 0.0])
    s = np.array([2.0, -3.0, 1.0])
    assert np.allclose(A_red @ x_p, b_red, atol=1e-12)
    assert np.allclose(A_red @ s, np.zeros(3), atol=1e-12)
    for c in (-3.0, 0.0, 2.0, 5.5):
        assert np.allclose(A_red @ (x_p + c * s), b_red, atol=1e-12)

    # Caso 3: leitura contraditória (b3 = 20 -> linha [0, 0, 0 | 3])
    aug_inc = np.column_stack([A_red, np.array([3.0, 1.0, 20.0])])
    aug_inc[1] = aug_inc[1] + 2.0 * aug_inc[0]
    aug_inc[2] = aug_inc[2] - aug_inc[0]
    aug_inc[2] = aug_inc[2] - 2.0 * aug_inc[1]
    assert np.allclose(aug_inc[2], np.array([0.0, 0.0, 0.0, 3.0]), atol=1e-12)


def verify_pivoting_float64() -> None:
    """Valida o contraste sem vs. com pivoteamento parcial em float64 (1e-16 e 1e-17)."""
    # Caso eps = 1e-16: sem pivoteamento dá x1 ~= 2.220446049250313 (erro > 122%)
    eps16 = 1e-16
    A16 = np.array([[eps16, 1.0], [1.0, 1.0]], dtype=np.float64)
    b16 = np.array([1.0, 2.0], dtype=np.float64)

    eps16_f = Fraction(1, 10**16)
    x1_exact = float(Fraction(1, 1) / (1 - eps16_f))
    x2_exact = float((1 - 2 * eps16_f) / (1 - eps16_f))
    assert abs(x1_exact - 1.0) < 1e-15
    assert abs(x2_exact - 1.0) < 1e-15

    x16_no_piv = gauss_solve_no_pivoting(A16, b16)
    assert abs(x16_no_piv[0] - 2.220446049250313) < 1e-12
    assert abs(x16_no_piv[0] - x1_exact) / x1_exact > 1.22

    x16_piv = gauss_solve_partial_pivoting(A16, b16)
    x16_np = np.linalg.solve(A16, b16)
    assert np.allclose(x16_piv, np.array([1.0, 1.0]), atol=1e-15)
    assert np.allclose(x16_piv, x16_np, atol=1e-15)

    # Caso eps = 1e-17: tanto 1 - 1e17 quanto 2 - 1e17 viram -1e17 -> x1 = 0.0 (erro 100%)
    eps17 = 1e-17
    A17 = np.array([[eps17, 1.0], [1.0, 1.0]], dtype=np.float64)
    b17 = np.array([1.0, 2.0], dtype=np.float64)
    x17_no_piv = gauss_solve_no_pivoting(A17, b17)
    assert x17_no_piv[0] == 0.0
    assert x17_no_piv[1] == 1.0
    x17_piv = gauss_solve_partial_pivoting(A17, b17)
    assert np.allclose(x17_piv, np.array([1.0, 1.0]), atol=1e-15)


def verify_chk_rref() -> None:
    """Valida o Checkpoint 1 (leitura de RREF 3x5)."""
    R = np.array(
        [
            [1.0, 0.0, -2.0, 0.0],
            [0.0, 1.0, 5.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    b = np.array([4.0, -1.0, 3.0])
    x_p = np.array([4.0, -1.0, 0.0, 3.0])
    s = np.array([2.0, -5.0, 1.0, 0.0])
    assert np.allclose(R @ x_p, b, atol=1e-12)
    assert np.allclose(R @ s, np.zeros(3), atol=1e-12)


def verify_ex_01() -> float:
    """Valida Exercício 1 (sistema 3x3 de aquecimento) e suas armadilhas."""
    A = np.array(
        [
            [1.0, 2.0, -1.0],
            [2.0, 5.0, 1.0],
            [-1.0, -1.0, 5.0],
        ]
    )
    b = np.array([-1.0, 3.0, 8.0])
    x = np.linalg.solve(A, b)
    assert np.allclose(x, np.array([3.0, -1.0, 2.0]), atol=1e-12)
    rref = rref_exact(
        [
            [Fraction(1), Fraction(2), Fraction(-1), Fraction(-1)],
            [Fraction(2), Fraction(5), Fraction(1), Fraction(3)],
            [Fraction(-1), Fraction(-1), Fraction(5), Fraction(8)],
        ]
    )
    assert rref == [
        [Fraction(1), Fraction(0), Fraction(0), Fraction(3)],
        [Fraction(0), Fraction(1), Fraction(0), Fraction(-1)],
        [Fraction(0), Fraction(0), Fraction(1), Fraction(2)],
    ]
    expected = float(np.sum(x))
    assert abs(expected - 4.0) < 1e-12

    # Traps:
    # 1) Inverter sinal de x2 (x2=+1 -> x1=-1, x3=2 -> soma 2)
    trap_sign_x2 = -1.0 + 1.0 + 2.0
    assert abs(trap_sign_x2 - 2.0) < 1e-12
    # 2) Errar sinal de -x3 ao isolar x1 (x1 = -1 - 2(-1) - 2 = -1 -> soma 0)
    trap_sign_x3 = -1.0 + (-1.0) + 2.0
    assert abs(trap_sign_x3 - 0.0) < 1e-12
    # 3) Somar as entradas de b (-1 + 3 + 8 = 10)
    trap_sum_b = float(np.sum(b))
    assert abs(trap_sum_b - 10.0) < 1e-12
    return expected


def verify_ex_02() -> float:
    """Valida Exercício 2 (sistema paramétrico em k e h)."""
    # Para k != -5, solução única; para k = -5, compatível iff h = 2
    for k_val in (-4.0, 0.0, 3.0):
        A_k = np.array(
            [
                [1.0, -1.0, 2.0],
                [2.0, 1.0, 1.0],
                [-1.0, 4.0, k_val],
            ]
        )
        assert abs(np.linalg.det(A_k)) > 1e-9

    A_crit = np.array(
        [
            [1.0, -1.0, 2.0],
            [2.0, 1.0, 1.0],
            [-1.0, 4.0, -5.0],
        ]
    )
    assert abs(np.linalg.det(A_crit)) < 1e-12
    b_crit = np.array([1.0, 5.0, 2.0])
    rref = rref_exact(
        [
            [Fraction(1), Fraction(-1), Fraction(2), Fraction(1)],
            [Fraction(2), Fraction(1), Fraction(1), Fraction(5)],
            [Fraction(-1), Fraction(4), Fraction(-5), Fraction(2)],
        ]
    )
    assert rref == [
        [Fraction(1), Fraction(0), Fraction(1), Fraction(2)],
        [Fraction(0), Fraction(1), Fraction(-1), Fraction(1)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
    ]
    x_p = np.array([2.0, 1.0, 0.0])
    s = np.array([-1.0, 1.0, 1.0])
    assert np.allclose(A_crit @ x_p, b_crit, atol=1e-12)
    assert np.allclose(A_crit @ s, np.zeros(3), atol=1e-12)

    h_star = 2.0
    # Traps: -2 (erro de sinal em h-2=0), -1 (parar em h+1=0), -4 (somar +3L2 em vez de subtrair)
    assert abs((-2.0) - (-h_star)) < 1e-12
    assert abs((-1.0) - (-1.0)) < 1e-12
    assert abs((-4.0) - (-(1.0 + 3.0 * 1.0))) < 1e-12
    return h_star


def verify_ex_03() -> float:
    """Valida Exercício 3 (submalha 3x4 com variável livre x2 e restrição x1 - x2 = 11)."""
    A = np.array(
        [
            [1.0, 2.0, 1.0, -1.0],
            [2.0, 4.0, 3.0, 1.0],
            [-1.0, -2.0, 1.0, 2.0],
        ]
    )
    b = np.array([1.0, 10.0, 0.0])
    rref = rref_exact(
        [
            [Fraction(1), Fraction(2), Fraction(1), Fraction(-1), Fraction(1)],
            [Fraction(2), Fraction(4), Fraction(3), Fraction(1), Fraction(10)],
            [Fraction(-1), Fraction(-2), Fraction(1), Fraction(2), Fraction(0)],
        ]
    )
    assert rref == [
        [Fraction(1), Fraction(2), Fraction(0), Fraction(0), Fraction(5)],
        [Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(-1)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(1), Fraction(3)],
    ]
    x_p = np.array([5.0, 0.0, -1.0, 3.0])
    s = np.array([-2.0, 1.0, 0.0, 0.0])
    assert np.allclose(A @ x_p, b, atol=1e-12)
    assert np.allclose(A @ s, np.zeros(3), atol=1e-12)

    # Adicionando a restrição x1 - x2 = 11 -> sistema 4x4
    A_ext = np.vstack([A, np.array([[1.0, -1.0, 0.0, 0.0]])])
    b_ext = np.append(b, 11.0)
    x_sol = np.linalg.solve(A_ext, b_ext)
    assert np.allclose(x_sol, np.array([9.0, -2.0, -1.0, 3.0]), atol=1e-12)

    expected_x1 = float(x_sol[0])
    assert abs(expected_x1 - 9.0) < 1e-12
    # Traps: -2 (x2), 1 (5 + 2*(-2)), 5 (x_p[0] sem restrição)
    assert abs(x_sol[1] - (-2.0)) < 1e-12
    assert abs((5.0 + 2.0 * (-2.0)) - 1.0) < 1e-12
    assert abs(x_p[0] - 5.0) < 1e-12
    return expected_x1


def verify_ex_04() -> None:
    """Valida Exercício 4 (diagnóstico: atualização simultânea e 3 dígitos significativos)."""
    # Parte (a): solução verdadeira de x1 + x2 = 3, 2x1 - x2 = 0
    A_a = np.array([[1.0, 1.0], [2.0, -1.0]])
    b_a = np.array([3.0, 0.0])
    x_a = np.linalg.solve(A_a, b_a)
    assert np.allclose(x_a, np.array([1.0, 2.0]), atol=1e-12)
    # Operação sequencial válida: L1' = L1 + L2 -> [3, 0 | 3], depois L2' = L2 + L1' -> [5, -1 | 3]
    A_seq = np.array([[3.0, 0.0], [5.0, -1.0]])
    b_seq = np.array([3.0, 3.0])
    assert np.allclose(np.linalg.solve(A_seq, b_seq), x_a, atol=1e-12)

    # Parte (b): 0.0001 x1 + x2 = 1, x1 + x2 = 2 em 3 dígitos significativos
    eps = Fraction(1, 10000)
    x1_ex = float(Fraction(1, 1) / (1 - eps))
    x2_ex = float((1 - 2 * eps) / (1 - eps))
    assert abs(x1_ex - 1.000100010001) < 1e-9
    assert abs(x2_ex - 0.999899989999) < 1e-9

    # Sem pivoteamento em 3 dígitos significativos
    m_bad = round_sig(1.0 / 0.0001, 3)  # 10000.0
    a22_bad = round_sig(1.0 - round_sig(m_bad * 1.0, 3), 3)  # -10000.0
    b2_bad = round_sig(2.0 - round_sig(m_bad * 1.0, 3), 3)  # -10000.0
    x2_bad = round_sig(b2_bad / a22_bad, 3)  # 1.0
    x1_bad = round_sig(round_sig(1.0 - x2_bad, 3) / 0.0001, 3)  # 0.0
    assert x1_bad == 0.0 and x2_bad == 1.0

    # Com pivoteamento parcial em 3 dígitos significativos
    m_good = round_sig(0.0001 / 1.0, 3)  # 0.0001
    a22_good = round_sig(1.0 - round_sig(m_good * 1.0, 3), 3)  # 1.0
    b2_good = round_sig(1.0 - round_sig(m_good * 2.0, 3), 3)  # 1.0
    x2_good = round_sig(b2_good / a22_good, 3)  # 1.0
    x1_good = round_sig(round_sig(2.0 - x2_good, 3) / 1.0, 3)  # 1.0
    assert x1_good == 1.0 and x2_good == 1.0
    rel_err_good = abs(x1_good - x1_ex) / abs(x1_ex)
    assert rel_err_good < 1.1e-4


def verify_ex_05() -> None:
    """Valida Exercício 5 (intercalado cap01+cap02: claim_eval e contraexemplo de (c))."""
    # (b) Exemplo concreto 3x2 com b compatível e c incompatível
    A_b = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    b_ok = np.array([2.0, 3.0, 5.0])
    x0 = np.array([2.0, 3.0])
    assert np.allclose(A_b @ x0, b_ok, atol=1e-12)
    for lam in (-2.0, 0.0, 3.5):
        assert np.allclose(A_b @ (lam * x0), lam * b_ok, atol=1e-12)
    # Vetor incompatível c = [0, 0, 1]^T
    c_bad = np.array([0.0, 0.0, 1.0])
    lsq, *_ = np.linalg.lstsq(A_b, c_bad, rcond=None)
    assert np.linalg.norm(A_b @ lsq - c_bad) > 0.5

    # (c) Contraexemplo: A = [[1, 1], [0, 0]], b = [1, 0]^T
    A_c = np.array([[1.0, 1.0], [0.0, 0.0]])
    b_c = np.array([1.0, 0.0])
    x1 = np.array([1.0, 0.0])
    x2 = np.array([0.0, 1.0])
    assert np.allclose(A_c @ x1, b_c, atol=1e-12)
    assert np.allclose(A_c @ x2, b_c, atol=1e-12)
    # Soma x1 + x2 dá 2b != b
    assert np.allclose(A_c @ (x1 + x2), 2.0 * b_c, atol=1e-12)
    assert not np.allclose(A_c @ (x1 + x2), b_c, atol=1e-12)
    # Combinação afim alpha + beta = 1 funciona
    assert np.allclose(A_c @ (0.3 * x1 + 0.7 * x2), b_c, atol=1e-12)


def validate_env_numeric_checks(computed_by_block_id: Dict[str, float]) -> None:
    """Confere os valores de numeric_check declarados no YAML via ESTANTE_NUMERIC_CHECKS_JSON."""
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return
    parsed = json.loads(raw)
    if isinstance(parsed, dict):
        items = [{"blockId": k, **v} if isinstance(v, dict) else {"blockId": k, "expected": v} for k, v in parsed.items()]
    else:
        items = parsed
    for item in items:
        bid = item.get("blockId") or item.get("id")
        if bid in computed_by_block_id:
            expected_yaml = float(item["expected"])
            assert abs(computed_by_block_id[bid] - expected_yaml) <= 1e-9, (
                f"Divergência em {bid}: script={computed_by_block_id[bid]}, yaml={expected_yaml}"
            )


def main() -> None:
    verify_lab_gauss()
    verify_we_malha_3x3()
    verify_pivoting_float64()
    verify_chk_rref()
    ex1 = verify_ex_01()
    ex2 = verify_ex_02()
    ex3 = verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    validate_env_numeric_checks(
        {
            "cap02-ex-01": ex1,
            "cap02-ex-02": ex2,
            "cap02-ex-03": ex3,
        }
    )
    print("cap02_verify.py: todas as verificações passaram com sucesso.")


if __name__ == "__main__":
    main()
