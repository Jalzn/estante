#!/usr/bin/env python3
"""Verificacao computacional do Capitulo 18 (algebra-linear).

Valida 100% dos exemplos trabalhados, checkpoints quantitativos,
tabelas de contagem de blocos de Jordan, matrizes de transicao P,
potencias J_k(lambda)^m, sensibilidade numerica e exercicios do cap18.yaml.
Compatibilidade estrita: Python 3.9+ e NumPy 2.0+ (sem union types X | Y).
"""

import json
import math
import os
import numpy as np


def jordan_block(lam, k):
    """Constroi o bloco de Jordan J_k(lam) com superdiagonal de 1s."""
    block = np.eye(k, dtype=complex) * lam
    for i in range(k - 1):
        block[i, i + 1] = 1.0
    return block


def block_diag_list(mats):
    """Monta matriz diagonal por blocos a partir de uma lista de matrizes."""
    total = sum(m.shape[0] for m in mats)
    out = np.zeros((total, total), dtype=complex)
    offset = 0
    for m in mats:
        size = m.shape[0]
        out[offset : offset + size, offset : offset + size] = m
        offset += size
    return out


def nullity_svd(mat, tol=1e-10):
    """Calcula dim ker(mat) usando valores singulares (SVD)."""
    s = np.linalg.svd(mat, compute_uv=False)
    rank = int(np.sum(s > tol))
    return mat.shape[1] - rank


def jordan_block_counts(mat, lam, tol=1e-10):
    """Retorna (nullities, b_ge, nu) para o autovalor lam."""
    n = mat.shape[0]
    shifted = mat - lam * np.eye(n, dtype=mat.dtype)
    nullities = [0]
    power = np.eye(n, dtype=mat.dtype)
    for _ in range(1, n + 1):
        power = power @ shifted
        d_j = nullity_svd(power, tol=tol)
        nullities.append(d_j)
        if d_j == nullities[-2]:
            break
    # b_ge[j-1] = numero de blocos de tamanho >= j (j >= 1)
    b_ge = [nullities[j] - nullities[j - 1] for j in range(1, len(nullities))]
    nu = {}
    for j in range(1, len(b_ge) + 1):
        next_b = b_ge[j] if j < len(b_ge) else 0
        count = b_ge[j - 1] - next_b
        if count > 0:
            nu[j] = count
    return nullities, b_ge, nu


def verify_worked_example_18_1():
    """Exemplo 18.1: Polinomio minimo distingue A1 = J3(2)+J1(2) de A2 = J2(2)+J2(2)."""
    a1 = block_diag_list([jordan_block(2, 3), jordan_block(2, 1)]).real
    a2 = block_diag_list([jordan_block(2, 2), jordan_block(2, 2)]).real

    n1 = a1 - 2.0 * np.eye(4)
    n2 = a2 - 2.0 * np.eye(4)

    # Ambas tem mesmo polinomio caracteristico (lambda - 2)^4 e m_g(2) = 2
    assert nullity_svd(n1) == 2
    assert nullity_svd(n2) == 2

    # A1 tem m_A1(lambda) = (lambda - 2)^3
    assert np.linalg.norm(n1 @ n1) > 0.5
    assert np.allclose(n1 @ n1 @ n1, np.zeros((4, 4)))

    # A2 tem m_A2(lambda) = (lambda - 2)^2
    assert np.linalg.norm(n2) > 0.5
    assert np.allclose(n2 @ n2, np.zeros((4, 4)))

    # Passo faded: C satisfazendo C^3 = C e rotacao R_{pi/2}
    c_mat = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]])
    assert np.allclose(np.linalg.matrix_power(c_mat, 3), c_mat)

    rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    assert np.allclose(rot @ rot + np.eye(2), np.zeros((2, 2)))
    eig_rot = np.linalg.eigvals(rot)
    assert np.allclose(sorted(eig_rot, key=lambda z: z.imag), [-1j, 1j])


def verify_checkpoint_18_1():
    """Checkpoint 18.1: Mesmo p(lambda)=(lambda-3)^4 e m(lambda)=(lambda-3)^2, nao semelhantes."""
    b1 = block_diag_list([jordan_block(3, 2), jordan_block(3, 2)]).real
    b2 = block_diag_list([jordan_block(3, 2), jordan_block(3, 1), jordan_block(3, 1)]).real

    m1 = b1 - 3.0 * np.eye(4)
    m2 = b2 - 3.0 * np.eye(4)

    assert np.linalg.norm(m1) > 0 and np.allclose(m1 @ m1, 0)
    assert np.linalg.norm(m2) > 0 and np.allclose(m2 @ m2, 0)
    assert nullity_svd(m1) == 2
    assert nullity_svd(m2) == 3


def verify_worked_example_18_2():
    """Exemplo 18.2: Construcao da Forma Canonica de Jordan e da matriz P."""
    a_mat = np.array(
        [
            [2, 1, 0, 0],
            [-1, 1, 1, 1],
            [0, 1, 2, 0],
            [-1, -1, 1, 3],
        ],
        dtype=float,
    )
    n_mat = a_mat - 2.0 * np.eye(4)
    n2 = n_mat @ n_mat
    n3 = n2 @ n_mat

    expected_n = np.array(
        [
            [0, 1, 0, 0],
            [-1, -1, 1, 1],
            [0, 1, 0, 0],
            [-1, -1, 1, 1],
        ],
        dtype=float,
    )
    expected_n2 = np.array(
        [
            [-1, -1, 1, 1],
            [0, 0, 0, 0],
            [-1, -1, 1, 1],
            [0, 0, 0, 0],
        ],
        dtype=float,
    )
    assert np.allclose(n_mat, expected_n)
    assert np.allclose(n2, expected_n2)
    assert np.allclose(n3, np.zeros((4, 4)))

    nullities, b_ge, nu = jordan_block_counts(a_mat, 2.0)
    assert nullities[:4] == [0, 2, 3, 4]
    assert b_ge[:3] == [2, 1, 1]
    assert nu == {1: 1, 3: 1}

    # Cadeia de comprimento 3 gerada por v3 = e3
    v3 = np.array([0.0, 0.0, 1.0, 0.0])
    v2 = n_mat @ v3
    v1 = n_mat @ v2
    assert np.allclose(v2, [0.0, 1.0, 0.0, 1.0])
    assert np.allclose(v1, [1.0, 0.0, 1.0, 0.0])
    assert np.allclose(n_mat @ v1, np.zeros(4))

    # Autovetor independente para o bloco 1x1
    v4 = np.array([1.0, 0.0, 0.0, 1.0])
    assert np.allclose(n_mat @ v4, np.zeros(4))

    p_mat = np.column_stack([v1, v2, v3, v4])
    assert abs(np.linalg.det(p_mat) - 1.0) < 1e-12

    p_inv = np.linalg.inv(p_mat)
    expected_p_inv = np.array(
        [
            [1, 1, 0, -1],
            [0, 1, 0, 0],
            [-1, -1, 1, 1],
            [0, -1, 0, 1],
        ],
        dtype=float,
    )
    # Confere se P^{-1} bate exatamente
    j_expected = block_diag_list([jordan_block(2, 3), jordan_block(2, 1)]).real
    assert np.allclose(p_inv @ a_mat @ p_mat, j_expected)
    assert np.allclose(p_mat @ expected_p_inv, np.eye(4))


def verify_worked_example_18_3():
    """Exemplo 18.3: Formula binomial para J_3(lam)^m e crescimento transitorio."""
    lam = 0.5
    j3 = jordan_block(lam, 3).real
    n3 = j3 - lam * np.eye(3)

    for m in [1, 2, 4, 5, 10]:
        direct = np.linalg.matrix_power(j3, m)
        binom = (
            (lam ** m) * np.eye(3)
            + m * (lam ** (m - 1)) * n3
            + (math.comb(m, 2) * (lam ** (m - 2)) if m >= 2 else 0.0) * (n3 @ n3)
        )
        assert np.allclose(direct, binom, atol=1e-12)

    # Valores exatos para m = 4 e m = 10 no bloco J_3(1/2)
    j3_m4 = np.linalg.matrix_power(j3, 4)
    assert abs(j3_m4[0, 0] - 1.0 / 16.0) < 1e-12
    assert abs(j3_m4[0, 1] - 0.5) < 1e-12
    assert abs(j3_m4[0, 2] - 1.5) < 1e-12

    j3_m10 = np.linalg.matrix_power(j3, 10)
    assert abs(j3_m10[0, 0] - 1.0 / 1024.0) < 1e-12
    assert abs(j3_m10[0, 1] - 10.0 / 512.0) < 1e-12
    assert abs(j3_m10[0, 2] - 45.0 / 256.0) < 1e-12

    # Passo faded: J_3(1)^m para m = 10 -> (1, 10, 45) na primeira linha
    j3_unit_m10 = np.linalg.matrix_power(jordan_block(1.0, 3).real, 10)
    assert np.allclose(j3_unit_m10[0], [1.0, 10.0, 45.0])


def verify_checkpoint_18_2():
    """Checkpoint 18.2: Perturbacao 1e-12 em J_3(0) vs J_6(0) e perturbacao superior."""
    eps = 1e-12
    for k, expected_radius in [(3, 1e-4), (6, 1e-2)]:
        j_pert = jordan_block(0.0, k).real
        j_pert[k - 1, 0] = eps
        eigs = np.linalg.eigvals(j_pert)
        assert np.allclose(np.abs(eigs), expected_radius, rtol=1e-6)

    # Perturbacao na entrada (1, k) preserva forma triangular superior -> autovalores 0
    j_upper = jordan_block(0.0, 4).real
    j_upper[0, 3] = 1e-8
    eigs_upper = np.linalg.eigvals(j_upper)
    assert np.allclose(eigs_upper, 0.0, atol=1e-15)


def verify_checkpoint_jordan():
    """Verifica numeric_check de cap18-chk-perturbacao-jordan (|lambda| = 0.01 para k = 6)."""
    eps = 1e-12
    j6_pert = jordan_block(0.0, 6).real
    j6_pert[5, 0] = eps
    eigs_6 = np.linalg.eigvals(j6_pert)
    radius_6 = float(np.mean(np.abs(eigs_6)))
    assert abs(radius_6 - 0.01) < 1e-9

    # Valida tambem os traps (k = 3 -> 1e-4, k = 2 -> 1e-6, superior -> 0)
    j3_pert = jordan_block(0.0, 3).real
    j3_pert[2, 0] = eps
    assert np.allclose(np.abs(np.linalg.eigvals(j3_pert)), 1e-4, rtol=1e-6)

    j2_pert = jordan_block(0.0, 2).real
    j2_pert[1, 0] = eps
    assert np.allclose(np.abs(np.linalg.eigvals(j2_pert)), 1e-6, rtol=1e-6)

    # Valida contra ESTANTE_NUMERIC_CHECKS_JSON quando presente
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if raw:
        payload = json.loads(raw)
        entries = []
        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict):
                    bid = item.get("blockId") or item.get("block_id") or item.get("id")
                    if bid is not None and "expected" in item:
                        entries.append((str(bid), float(item["expected"])))
        elif isinstance(payload, dict):
            for bid, val in payload.items():
                if isinstance(val, dict) and "expected" in val:
                    entries.append((str(bid), float(val["expected"])))
                elif isinstance(val, (int, float)):
                    entries.append((str(bid), float(val)))
        for bid, yaml_expected in entries:
            if bid == "cap18-chk-perturbacao-jordan":
                assert abs(radius_6 - yaml_expected) <= 1e-9
    return radius_6


def verify_codewalk_18():
    """Valida todos os calculos e saidas numericas do codewalk do cap18."""
    a_mat = np.array(
        [
            [2, 1, 0, 0],
            [-1, 1, 1, 1],
            [0, 1, 2, 0],
            [-1, -1, 1, 3],
        ],
        dtype=float,
    )
    nullities, b_ge, nu = jordan_block_counts(a_mat, 2.0)
    assert nullities == [0, 2, 3, 4, 4]
    assert b_ge == [2, 1, 1, 0]
    assert nu == {1: 1, 3: 1}

    # Sensibilidade de J_4(0) a perturbacao 1e-8 na entrada (4, 1)
    eps = 1e-8
    j4_eps = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [eps, 0.0, 0.0, 0.0],
        ]
    )
    eigvals, eigvecs = np.linalg.eig(j4_eps)
    max_abs = float(np.max(np.abs(eigvals)))
    cond_p = float(np.linalg.cond(eigvecs))
    assert abs(max_abs - 1e-2) < 1e-12
    assert cond_p > 1e5
    return cond_p


def verify_exercise_1():
    """Exercicio 1: Contagem de formas de Jordan compativeis com p(lambda) e m(lambda)."""
    # Parte (a): p=(x-1)^3(x+2)^2, m=(x-1)^2(x+2) -> unica forma J2(1)+J1(1)+J1(-2)+J1(-2)
    j_a = block_diag_list(
        [jordan_block(1, 2), jordan_block(1, 1), jordan_block(-2, 1), jordan_block(-2, 1)]
    ).real
    _, _, nu1 = jordan_block_counts(j_a, 1.0)
    _, _, nu2 = jordan_block_counts(j_a, -2.0)
    assert nu1 == {1: 1, 2: 1}
    assert nu2 == {1: 2}
    assert nullity_svd(j_a - np.eye(5)) == 2
    assert nullity_svd(j_a + 2.0 * np.eye(5)) == 2

    # Parte (b): p=(x-1)^6, m=(x-1)^3 -> 3 particoes: (3,3), (3,2,1), (3,1,1,1)
    partitions = [(3, 3), (3, 2, 1), (3, 1, 1, 1)]
    expected_mg = [2, 3, 4]
    for part, mg in zip(partitions, expected_mg):
        mat = block_diag_list([jordan_block(1, k) for k in part]).real
        shifted = mat - np.eye(6)
        assert nullity_svd(shifted) == mg
        assert np.linalg.norm(shifted @ shifted) > 0.5
        assert np.allclose(np.linalg.matrix_power(shifted, 3), 0.0)


def verify_exercise_2():
    """Exercicio 2: Cadeia de Jordan para B 3x3 semelhante a J_3(3) e calculo de B^5."""
    b_mat = np.array([[2, 1, 0], [0, 3, 1], [1, -1, 4]], dtype=float)
    m_mat = b_mat - 3.0 * np.eye(3)
    m2 = m_mat @ m_mat
    assert np.allclose(m2 @ m_mat, np.zeros((3, 3)))
    assert nullity_svd(m_mat) == 1
    assert nullity_svd(m2) == 2

    v3 = np.array([0.0, 0.0, 1.0])
    v2 = m_mat @ v3
    v1 = m_mat @ v2
    assert np.allclose(v2, [0.0, 1.0, 1.0])
    assert np.allclose(v1, [1.0, 1.0, 0.0])

    p_mat = np.column_stack([v1, v2, v3])
    p_inv = np.array([[1, 0, 0], [-1, 1, 0], [1, -1, 1]], dtype=float)
    assert np.allclose(p_mat @ p_inv, np.eye(3))

    j3 = jordan_block(3.0, 3).real
    assert np.allclose(p_inv @ b_mat @ p_mat, j3)

    # J_3(3)^5 = [[243, 405, 270], [0, 243, 405], [0, 0, 243]]
    j3_5 = np.array([[243, 405, 270], [0, 243, 405], [0, 0, 243]], dtype=float)
    assert np.allclose(np.linalg.matrix_power(j3, 5), j3_5)

    b5_expected = np.array(
        [[108, 135, 270], [270, -27, 675], [405, -405, 648]], dtype=float
    )
    assert np.allclose(p_mat @ j3_5 @ p_inv, b5_expected)
    assert np.allclose(np.linalg.matrix_power(b_mat, 5), b5_expected)


def verify_exercise_3():
    """Exercicio 3: Semelhanca A ~ A^T via K_k e decomposicao de Jordan-Chevalley."""
    for k in [2, 3, 4]:
        jk = jordan_block(2.5, k).real
        rev = np.fliplr(np.eye(k))
        assert np.allclose(rev @ rev, np.eye(k))
        assert np.allclose(rev @ jk @ rev, jk.T)

    # Decomposicao Jordan-Chevalley para matriz 4x4 com dois autovalores distintos
    j_mix = block_diag_list([jordan_block(2, 2), jordan_block(-1, 2)]).real
    p_mat = np.array(
        [[1, 1, 0, 2], [0, 1, -1, 0], [0, 0, 1, 1], [0, 0, 0, 1]], dtype=float
    )
    p_inv = np.linalg.inv(p_mat)
    a_mix = p_mat @ j_mix @ p_inv
    d_mat = p_mat @ np.diag([2.0, 2.0, -1.0, -1.0]) @ p_inv
    n_mat = a_mix - d_mat
    assert np.allclose(d_mat @ n_mat, n_mat @ d_mat)
    assert np.allclose(n_mat @ n_mat, np.zeros((4, 4)))


def verify_exercise_4():
    """Exercicio 4: Intercalado Jordan vs. normalidade e perturbacao eps=1e-6."""
    a0 = jordan_block(1.0, 3).real
    # Nao normal: A* A != A A*
    diff_normal = a0.T @ a0 - a0 @ a0.T
    assert np.linalg.norm(diff_normal) > 1.0

    eps = 1e-6
    a_eps = a0.copy()
    a_eps[2, 0] = eps
    assert abs(np.linalg.norm(a_eps - a0, ord="fro") - eps) < 1e-18

    eigs = np.linalg.eigvals(a_eps)
    expected_eigs = np.array(
        [
            1.0 + 1e-2,
            1.0 + 1e-2 * (-0.5 + 0.5j * math.sqrt(3.0)),
            1.0 + 1e-2 * (-0.5 - 0.5j * math.sqrt(3.0)),
        ]
    )
    # Comparar conjuntos de autovalores ordenados pela parte imaginaria
    eigs_sorted = sorted(eigs, key=lambda z: (round(z.real, 6), round(z.imag, 6)))
    exp_sorted = sorted(
        expected_eigs, key=lambda z: (round(z.real, 6), round(z.imag, 6))
    )
    assert np.allclose(eigs_sorted, exp_sorted, atol=1e-12)
    assert np.allclose(np.abs(eigs - 1.0), 1e-2, rtol=1e-9)

    # Contraste com matriz normal (diagonal I_3) sob a mesma perturbacao E = eps * e3 e1^T
    b0 = np.eye(3)
    b_eps = b0 + (a_eps - a0)
    # b_eps e triangular inferior com 1s na diagonal; sob perturbacao hermitiana eps*(e3 e1^T + e1 e3^T)/2:
    h_pert = np.zeros((3, 3))
    h_pert[2, 0] = eps / math.sqrt(2.0)
    h_pert[0, 2] = eps / math.sqrt(2.0)
    assert abs(np.linalg.norm(h_pert, ord="fro") - eps) < 1e-18
    eigs_norm = np.linalg.eigvalsh(b0 + h_pert)
    max_shift_norm = float(np.max(np.abs(eigs_norm - 1.0)))
    assert max_shift_norm <= eps + 1e-18


def main():
    verify_worked_example_18_1()
    verify_checkpoint_18_1()
    verify_worked_example_18_2()
    verify_worked_example_18_3()
    verify_checkpoint_18_2()
    verify_checkpoint_jordan()
    cond_p = verify_codewalk_18()
    verify_exercise_1()
    verify_exercise_2()
    verify_exercise_3()
    verify_exercise_4()
    print("cap18_verify.py: ALL_CHECKS_PASSED")
    print("cond(P(1e-8)) para J_4(0) perturbado = {:.2e}".format(cond_p))


if __name__ == "__main__":
    main()
