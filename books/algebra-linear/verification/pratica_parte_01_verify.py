#!/usr/bin/env python3
"""Verificacao computacional do Caderno de Problemas I (algebra-linear).

Valida 100% dos 15 problemas do piloto Paper-First em
books/algebra-linear/practice/pratica-parte-01.yaml: calculos numericos,
oraculos (Ex. 1, 3, 5, 8), armadilhas (traps), contraexemplos reais e complexos,
construcoes sob restricoes e identidades estruturais (incluindo Schur e Guttman).
Compatibilidade estrita: Python 3.9+ e NumPy 2.0+ (sem union types X | Y).
"""

import json
import os
import numpy as np


def rank_svd(mat, tol=1e-10):
    """Calcula o posto numerico via valores singulares (real ou complexo)."""
    s = np.linalg.svd(mat, compute_uv=False)
    return int(np.sum(s > tol))


def verify_ex_01():
    """Ex. 1: Duas visoes de A(k)x = b em R^3 e colapso coplanar em k = 2."""
    def mat_a(k):
        return np.array(
            [
                [1.0, 2.0, 1.0],
                [2.0, 5.0, 3.0],
                [1.0, 3.0, float(k)],
            ]
        )

    b = np.array([4.0, 10.0, 7.0])

    # Parte (a): k = 3 -> solucao unica x = [1, 1, 1]^T
    a3 = mat_a(3.0)
    assert rank_svd(a3) == 3
    x3 = np.linalg.solve(a3, b)
    assert np.allclose(x3, [1.0, 1.0, 1.0])
    assert np.allclose(a3[:, 0] + a3[:, 1] + a3[:, 2], b)

    # Parte (b): k_crit = 2 -> posto 2, a3 = a2 - a1, L3 = L2 - L1
    k_crit = 2.0
    a2 = mat_a(k_crit)
    assert rank_svd(a2) == 2
    assert np.allclose(a2[:, 2], a2[:, 1] - a2[:, 0])
    assert np.allclose(a2[2], a2[1] - a2[0])

    # Inconsistencia para b = [4, 10, 7]^T em k = 2: y = [1, -1, 1]^T em ker(A(2)^T)
    y = np.array([1.0, -1.0, 1.0])
    assert np.allclose(a2.T @ y, np.zeros(3))
    assert abs(float(y @ b) - 1.0) < 1e-12

    # Traps: k = 0 (invertivel, u33 = -2), k = 1 (esquece L3 <- L3 - L2), k = 4 (soma 3+1)
    assert rank_svd(mat_a(0.0)) == 3
    assert rank_svd(mat_a(1.0)) == 3
    assert rank_svd(mat_a(4.0)) == 3
    return k_crit


def verify_ex_02():
    """Ex. 2: Claim eval - posto(AB) = min(posto(A), posto(B)) e falso (contraexemplo 2x2)."""
    a_mat = np.array([[1.0, 0.0], [0.0, 0.0]])
    b_mat = np.array([[0.0, 0.0], [0.0, 1.0]])
    assert rank_svd(a_mat) == 1
    assert rank_svd(b_mat) == 1
    ab = a_mat @ b_mat
    assert np.allclose(ab, np.zeros((2, 2)))
    assert rank_svd(ab) == 0
    assert rank_svd(ab) < min(rank_svd(a_mat), rank_svd(b_mat))

    # Tambem verifica contraexemplo nilpotente A = B = [[0, 1], [0, 0]]
    n_mat = np.array([[0.0, 1.0], [0.0, 0.0]])
    assert rank_svd(n_mat) == 1
    assert rank_svd(n_mat @ n_mat) == 0


def verify_ex_03():
    """Ex. 3: Fatoracao A = LU 3x3, Lc = b, Ux = c -> c_3 = 10, e comparacao de FLOPs."""
    a_mat = np.array(
        [
            [2.0, 1.0, -1.0],
            [-4.0, 1.0, 5.0],
            [6.0, 9.0, 8.0],
        ]
    )
    b = np.array([2.0, 2.0, 28.0])

    l_mat = np.array(
        [
            [1.0, 0.0, 0.0],
            [-2.0, 1.0, 0.0],
            [3.0, 2.0, 1.0],
        ]
    )
    u_mat = np.array(
        [
            [2.0, 1.0, -1.0],
            [0.0, 3.0, 3.0],
            [0.0, 0.0, 5.0],
        ]
    )
    assert np.allclose(l_mat @ u_mat, a_mat)

    c = np.linalg.solve(l_mat, b)
    assert np.allclose(c, [2.0, 6.0, 10.0])

    x = np.linalg.solve(u_mat, c)
    assert np.allclose(x, [2.0, 0.0, 2.0])
    assert np.allclose(a_mat @ x, b)

    # Traps
    l_trap1 = np.array([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [3.0, 2.0, 1.0]])
    assert abs(float(np.linalg.solve(l_trap1, b)[2]) - 26.0) < 1e-12
    assert abs(float(b[2] - l_mat[2, 0] * c[0]) - 22.0) < 1e-12
    assert abs(float(b[2] - l_mat[2, 0] * c[0] - l_mat[2, 1] * b[1]) - 18.0) < 1e-12
    assert abs(float(x[2]) - 2.0) < 1e-12

    # Via alternativa: eliminacao direta na matriz aumentada [A | b] -> [U | c]
    e_step1 = np.array([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [-3.0, 0.0, 1.0]])
    e_step2 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -2.0, 1.0]])
    aug = np.column_stack([a_mat, b])
    aug_mid = e_step1 @ aug
    assert np.allclose(aug_mid, [[2.0, 1.0, -1.0, 2.0], [0.0, 3.0, 3.0, 6.0], [0.0, 6.0, 11.0, 22.0]])
    aug_end = e_step2 @ aug_mid
    assert np.allclose(aug_end[:, :3], u_mat)
    assert np.allclose(aug_end[:, 3], c)

    # Insight: custo em FLOPs para n = 500, k = 20 (PA = LU vs. A^{-1})
    n, k = 500, 20
    cost_lu = (2.0 / 3.0) * (n ** 3) + k * 2.0 * (n ** 2)
    cost_inv = 2.0 * (n ** 3) + k * 2.0 * (n ** 2)
    assert cost_lu < cost_inv

    return float(c[2])


def verify_ex_04():
    """Ex. 4: Construcao de matriz 3x4 de posto 2 com nucleo prescrito e 4 subespacos."""
    v1 = np.array([1.0, -1.0, 1.0, 0.0])
    v2 = np.array([0.0, 1.0, 0.0, -1.0])
    assert rank_svd(np.column_stack([v1, v2])) == 2

    a_mat = np.array(
        [
            [1.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
        ]
    )
    m, n = a_mat.shape
    r = rank_svd(a_mat)
    assert (m, n, r) == (3, 4, 2)

    # Verifica ker(A) = span{v1, v2}
    assert np.allclose(a_mat @ v1, np.zeros(3))
    assert np.allclose(a_mat @ v2, np.zeros(3))
    assert n - r == 2

    # Verifica Im(A^T) = span{r1, r2} ortogonal a ker(A)
    r1 = np.array([1.0, 0.0, -1.0, 0.0])
    r2 = np.array([0.0, 1.0, 1.0, 1.0])
    assert rank_svd(np.column_stack([r1, r2])) == 2
    for row_vec in [r1, r2]:
        for nul_vec in [v1, v2]:
            assert abs(float(row_vec @ nul_vec)) < 1e-12

    # Verifica Im(A) = span{c1, c2} e ker(A^T) = span{y} ortogonais
    c1 = a_mat[:, 0]
    c2 = a_mat[:, 1]
    y = np.array([-1.0, -1.0, 1.0])
    assert rank_svd(np.column_stack([c1, c2])) == 2
    assert np.allclose(a_mat.T @ y, np.zeros(4))
    assert abs(float(y @ c1)) < 1e-12
    assert abs(float(y @ c2)) < 1e-12


def verify_ex_05():
    """Ex. 5: Pertinencia b = [1, 2, alpha]^T em Im(A) via ker(A^T) -> alpha = 5."""
    a_mat = np.array(
        [
            [2.0, -1.0],
            [1.0, 1.0],
            [1.0, 4.0],
        ]
    )
    assert rank_svd(a_mat) == 2

    y = np.array([1.0, -3.0, 1.0])
    assert np.allclose(a_mat.T @ y, np.zeros(2))

    alpha = -(y[0] * 1.0 + y[1] * 2.0) / y[2]
    assert abs(float(alpha) - 5.0) < 1e-12

    b = np.array([1.0, 2.0, alpha])
    x = np.array([1.0, 1.0])
    assert np.allclose(a_mat @ x, b)

    # Via alternativa: eliminacao direta em [A | b]
    # L2 <- L2 - (1/2)L1 -> [0, 3/2 | 3/2]; L3 <- L3 - (1/2)L1 -> [0, 9/2 | alpha - 1/2]
    # L3 <- L3 - 3 L2 -> [0, 0 | alpha - 5]
    e_mat = np.array(
        [
            [1.0, 0.0, 0.0],
            [-0.5, 1.0, 0.0],
            [1.0, -3.0, 1.0],
        ]
    )
    u_aug = e_mat @ np.column_stack([a_mat, b])
    assert np.allclose(u_aug[2], [0.0, 0.0, 0.0])

    # Traps: -5, -7, 0
    assert abs((-alpha) - (-5.0)) < 1e-12
    assert abs((-(1.0 * 1.0 + 3.0 * 2.0)) - (-7.0)) < 1e-12
    b_zero = np.array([1.0, 2.0, 0.0])
    assert abs(float(y @ b_zero)) == 5.0
    return float(alpha)


def verify_ex_06():
    """Ex. 6: Cadeia de variacao sobre ortogonalidade em R vs. Im(A) vs. C sem conjugacao."""
    # (a) Caso real retangular: Im(A^T) perp ker(A) e intersecao {0}
    a_real = np.array([[1.0, -1.0, 2.0], [2.0, -2.0, 5.0]])
    x_ker = np.array([1.0, 1.0, 0.0])
    w_row = a_real.T @ np.array([3.0, -2.0])
    assert np.allclose(a_real @ x_ker, np.zeros(2))
    assert abs(float(w_row @ x_ker)) < 1e-12

    # (b) Contraexemplo 2x2 real: Im(A) = ker(A) = span{e_1}
    a_nilp = np.array([[0.0, 1.0], [0.0, 0.0]])
    e1 = np.array([1.0, 0.0])
    assert np.allclose(a_nilp @ np.array([0.0, 1.0]), e1)
    assert np.allclose(a_nilp @ e1, np.zeros(2))
    assert abs(float(e1 @ e1) - 1.0) < 1e-12

    # (c) Contraexemplo minimo complexo 1x2 sem conjugacao: v = [1, i]^T em Im(A^T) cap ker(A)
    a_cplx = np.array([[1.0, 1.0j]], dtype=np.complex128)
    v_cplx = np.array([1.0, 1.0j], dtype=np.complex128)
    assert np.allclose(a_cplx.T @ np.array([1.0 + 0.0j]), v_cplx)
    assert np.allclose(a_cplx @ v_cplx, np.zeros(1, dtype=np.complex128))
    assert abs(complex(v_cplx.T @ v_cplx)) < 1e-12  # bilinear zera sem v = 0

    # (d) Restauracao com conjugada transposta A^*: v^* v = 2 > 0 e Im(A^*) perp ker(A)
    assert abs(complex(np.vdot(v_cplx, v_cplx)) - 2.0) < 1e-12
    w_herm = a_cplx.conj().T @ np.array([1.0 + 0.0j])  # [1, -i]^T
    assert abs(complex(np.vdot(w_herm, v_cplx))) < 1e-12  # <v, w_herm> = 0


def verify_ex_07():
    """Ex. 7: Auditoria de prova falsa Im(U) = Im(A) e contraexemplo 2x2 minimo."""
    a_mat = np.array([[1.0, 2.0], [3.0, 6.0]])
    e_mat = np.array([[1.0, 0.0], [-3.0, 1.0]])
    u_mat = e_mat @ a_mat
    assert np.allclose(u_mat, [[1.0, 2.0], [0.0, 0.0]])

    # Espaco-linha e nucleo preservados
    x_ker = np.array([-2.0, 1.0])
    assert np.allclose(a_mat @ x_ker, np.zeros(2))
    assert np.allclose(u_mat @ x_ker, np.zeros(2))

    # Espaco-coluna alterado: [1, 0]^T esta em Im(U), mas nao em Im(A)
    y_left = np.array([-3.0, 1.0])
    assert np.allclose(a_mat.T @ y_left, np.zeros(2))
    assert abs(float(y_left @ np.array([1.0, 0.0])) - (-3.0)) < 1e-12


def verify_ex_08():
    """Ex. 8: Familia A(t) 3x3 nos regimes LU puro, PA = LU (t=4) e singular (t=6)."""
    def mat_a(t):
        return np.array(
            [
                [1.0, 2.0, 1.0],
                [2.0, float(t), 4.0],
                [1.0, 3.0, 2.0],
            ]
        )

    # (a) Regime LU sem troca: testa t = 5 e t = 8
    for t_val in [5.0, 8.0]:
        l_mat = np.array(
            [
                [1.0, 0.0, 0.0],
                [2.0, 1.0, 0.0],
                [1.0, 1.0 / (t_val - 4.0), 1.0],
            ]
        )
        u_mat = np.array(
            [
                [1.0, 2.0, 1.0],
                [0.0, t_val - 4.0, 2.0],
                [0.0, 0.0, (t_val - 6.0) / (t_val - 4.0)],
            ]
        )
        assert np.allclose(l_mat @ u_mat, mat_a(t_val))
        assert rank_svd(mat_a(t_val)) == 3

    # (b) t = 4: pivo nulo temporario em (2,2), mas invertivel via PA = LU
    a4 = mat_a(4.0)
    assert rank_svd(a4) == 3
    p_mat = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    l4 = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 1.0]])
    u4 = np.array([[1.0, 2.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 2.0]])
    assert np.allclose(p_mat @ a4, l4 @ u4)

    # (c) t = 6: singular (posto 2), ker(A(6)) = span{[1, -1, 1]^T}, b2 = 2 b3
    t_sing = 6.0
    a6 = mat_a(t_sing)
    assert rank_svd(a6) == 2
    assert np.allclose(a6[1], 2.0 * a6[2])
    v_ker = np.array([1.0, -1.0, 1.0])
    assert np.allclose(a6 @ v_ker, np.zeros(3))
    y_left = np.array([0.0, 1.0, -2.0])
    assert np.allclose(a6.T @ y_left, np.zeros(3))

    # Traps: 4 (pivo temporario), 2 (u22 em vez de t), 0 (A(0) invertivel)
    assert rank_svd(mat_a(4.0)) == 3
    assert rank_svd(mat_a(2.0)) == 3
    assert rank_svd(mat_a(0.0)) == 3
    return t_sing


def verify_ex_09():
    """Ex. 9: Construcao ou impossibilidade em R^{3x3} para A^2 = 0 e Im(A) = ker(A)."""
    # (a) A != 0 com A^2 = 0
    a_nilp = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    assert np.linalg.norm(a_nilp) > 0.0
    assert np.allclose(a_nilp @ a_nilp, np.zeros((3, 3)))

    # (b) Simetrica real com A^2 = 0 -> ||a_j||_2^2 = (A^T A)_{jj} = 0 -> A = 0
    rng = np.random.default_rng(42)
    for _ in range(10):
        raw = rng.normal(size=(3, 3))
        sym = 0.5 * (raw + raw.T)
        if np.linalg.norm(sym) > 1e-8:
            diag_sq = np.diag(sym @ sym)
            assert np.all(diag_sq >= 0.0)
            assert float(np.sum(diag_sq)) > 0.0

    # (b) Contraexemplo complexo simetrico (nao autoadjunto): A^T = A, A != 0, A^2 = 0
    sym_c = np.array([[1.0, 1.0j], [1.0j, -1.0]], dtype=np.complex128)
    assert np.allclose(sym_c.T, sym_c)
    assert not np.allclose(sym_c.conj().T, sym_c)
    assert np.linalg.norm(sym_c) > 0.0
    assert np.allclose(sym_c @ sym_c, np.zeros((2, 2), dtype=np.complex128))

    # (c) Impossivel em dimensao impar n = 3 (2r = 3), mas possivel em n = 2
    assert 3 % 2 == 1
    a2 = np.array([[0.0, 1.0], [0.0, 0.0]])
    assert rank_svd(a2) == 1
    assert 2 - rank_svd(a2) == 1


def verify_ex_10():
    """Ex. 10: Auditoria de solucao espuria [3, 0, 1]^T e correcao via L2 <-> L3 (PA = LU)."""
    a_mat = np.array(
        [
            [1.0, 2.0, 1.0],
            [2.0, 4.0, 5.0],
            [1.0, 3.0, 2.0],
        ]
    )
    b = np.array([4.0, 11.0, 6.0])

    x_spurious = np.array([3.0, 0.0, 1.0])
    assert np.allclose(a_mat @ x_spurious, [4.0, 11.0, 5.0])
    assert abs(float((a_mat @ x_spurious)[2] - b[2])) == 1.0

    p_mat = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    l_mat = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 1.0]])
    u_mat = np.array([[1.0, 2.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 3.0]])
    assert np.allclose(p_mat @ a_mat, l_mat @ u_mat)

    c = np.linalg.solve(l_mat, p_mat @ b)
    assert np.allclose(c, [4.0, 2.0, 3.0])
    x_true = np.linalg.solve(u_mat, c)
    assert np.allclose(x_true, [1.0, 1.0, 1.0])
    assert np.allclose(a_mat @ x_true, b)


def verify_ex_11():
    """Ex. 11: Invertibilidade de A^T A sobre R vs. falha sobre C sem conjugacao."""
    # Caso real: posto(A) = n = 2 -> A^T A 2x2 invertivel e ker(A^T A) = ker(A) = {0}
    a_real = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
    assert rank_svd(a_real) == 2
    ata = a_real.T @ a_real
    assert rank_svd(ata) == 2

    # Caso real sem posto completo: ainda vale ker(A^T A) = ker(A)
    a_sing = np.array([[1.0, 2.0], [2.0, 4.0], [-1.0, -2.0]])
    x_ker = np.array([-2.0, 1.0])
    assert np.allclose(a_sing @ x_ker, np.zeros(3))
    assert np.allclose((a_sing.T @ a_sing) @ x_ker, np.zeros(2))
    assert rank_svd(a_sing.T @ a_sing) == rank_svd(a_sing) == 1

    # Contraexemplo complexo 2x1: posto(A) = 1, mas A^T A = [0]
    a_cplx = np.array([[1.0], [1.0j]], dtype=np.complex128)
    assert rank_svd(a_cplx) == 1
    assert np.allclose(a_cplx.T @ a_cplx, np.zeros((1, 1), dtype=np.complex128))
    assert rank_svd(a_cplx.T @ a_cplx) == 0

    # Restauracao com A^* A = [2] (invertivel)
    aha = a_cplx.conj().T @ a_cplx
    assert np.allclose(aha, np.array([[2.0 + 0.0j]]))
    assert rank_svd(aha) == 1


def verify_ex_12():
    """Ex. 12: Estrutura afim x_p + ker(A) e Alternativa de Fredholm finita (duas vias)."""
    a_mat = np.array(
        [
            [2.0, -1.0, 1.0],
            [1.0, 1.0, 2.0],
            [1.0, 4.0, 5.0],
        ]
    )
    assert rank_svd(a_mat) == 2
    y = np.array([1.0, -3.0, 1.0])
    assert np.allclose(a_mat.T @ y, np.zeros(3))

    # Via ortogonal: decomposicao b = b_c + b_l
    b_any = np.array([2.0, -1.0, 6.0])
    b_l = (float(y @ b_any) / float(y @ y)) * y
    b_c = b_any - b_l
    assert abs(float(b_c @ b_l)) < 1e-12
    assert abs(float(y @ b_c)) < 1e-12
    x_p, _, _, _ = np.linalg.lstsq(a_mat, b_c, rcond=None)
    assert np.allclose(a_mat @ x_p, b_c)

    x_h = np.array([-1.0, -1.0, 1.0])
    assert np.allclose(a_mat @ x_h, np.zeros(3))
    for coeff in [-2.5, 0.0, 3.5]:
        assert np.allclose(a_mat @ (x_p + coeff * x_h), b_c)

    # Via alternativa EA = R: ultima linha de E pertence a ker(A^T)
    e_mat = np.array(
        [
            [1.0 / 3.0, 1.0 / 3.0, 0.0],
            [-1.0 / 3.0, 2.0 / 3.0, 0.0],
            [1.0, -3.0, 1.0],
        ]
    )
    r_mat = e_mat @ a_mat
    assert np.allclose(r_mat, [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    assert np.allclose(e_mat[2], y)
    assert abs(float((e_mat @ b_c)[2])) < 1e-12


def verify_ex_13():
    """Ex. 13: Subaditividade do posto, posto(AB) e decomposicao em r parcelas de posto 1."""
    a_mat = np.array(
        [
            [1.0, 2.0, 3.0, 1.0],
            [2.0, 4.0, 7.0, 3.0],
            [3.0, 6.0, 10.0, 4.0],
        ]
    )
    b_mat = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    assert rank_svd(a_mat + b_mat) <= rank_svd(a_mat) + rank_svd(b_mat)

    c_prod = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, -1.0]])
    assert rank_svd(a_mat @ c_prod) <= min(rank_svd(a_mat), rank_svd(c_prod))

    # Fatoracao A = C F com r = 2 parcelas de posto 1
    assert rank_svd(a_mat) == 2
    c_piv = a_mat[:, [0, 2]]  # colunas pivo 1 e 3
    f_rref = np.array(
        [
            [1.0, 2.0, 0.0, -2.0],
            [0.0, 0.0, 1.0, 1.0],
        ]
    )
    assert np.allclose(c_piv @ f_rref, a_mat)
    term1 = np.outer(c_piv[:, 0], f_rref[0, :])
    term2 = np.outer(c_piv[:, 1], f_rref[1, :])
    assert rank_svd(term1) == 1
    assert rank_svd(term2) == 1
    assert np.allclose(term1 + term2, a_mat)


def verify_ex_14():
    """Ex. 14: Inversas unilaterais em matrizes retangulares e unicidade bilateral."""
    a_mat = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert rank_svd(a_mat) == 2

    # Tres inversas a esquerda distintas para a mesma matriz 3x2
    b1 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    b2 = np.array([[0.0, -1.0, 1.0], [0.0, 1.0, 0.0]])
    b3 = np.linalg.inv(a_mat.T @ a_mat) @ a_mat.T  # (1/3)[[2, -1, 1], [-1, 2, 1]]
    for b_left in [b1, b2, b3]:
        assert np.allclose(b_left @ a_mat, np.eye(2))
    assert not np.allclose(b1, b2)
    assert not np.allclose(b1, b3)
    assert np.allclose(b3, np.array([[2.0, -1.0, 1.0], [-1.0, 2.0, 1.0]]) / 3.0)

    # Perturbacao por linha de ker(A^T) = span{[1, 1, -1]^T}
    y = np.array([1.0, 1.0, -1.0])
    assert np.allclose(y @ a_mat, np.zeros(2))
    assert np.allclose(b2 - b1, np.array([[-1.0, -1.0, 1.0], [0.0, 0.0, 0.0]]))

    # Transposta A^T (2x3, posto 2) admite multiplas inversas a direita
    assert np.allclose(a_mat.T @ b1.T, np.eye(2))
    assert np.allclose(a_mat.T @ b2.T, np.eye(2))


def verify_ex_15():
    """Ex. 15: Eliminacao por blocos, complemento de Schur, Guttman e inversa por blocos."""
    # Caso retangular (p=2, q=2, r=3) para fatoracao e identidade de Guttman
    a_blk = np.array([[2.0, 1.0], [1.0, 3.0]])
    b_blk = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]])
    c_blk = np.array([[2.0, 1.0], [4.0, 2.0]])
    d_blk = np.array([[2.0, 1.0, 3.0], [3.0, 2.0, 5.0]])

    p, q, r = 2, 2, 3
    m_rect = np.block([[a_blk, b_blk], [c_blk, d_blk]])
    a_inv = np.linalg.inv(a_blk)
    s_rect = d_blk - c_blk @ a_inv @ b_blk

    l_blk = np.block([[np.eye(p), np.zeros((p, q))], [c_blk @ a_inv, np.eye(q)]])
    d_diag = np.block([[a_blk, np.zeros((p, r))], [np.zeros((q, p)), s_rect]])
    u_blk = np.block([[np.eye(p), a_inv @ b_blk], [np.zeros((r, p)), np.eye(r)]])
    assert np.allclose(l_blk @ d_diag @ u_blk, m_rect)

    l_blk_inv = np.block([[np.eye(p), np.zeros((p, q))], [-c_blk @ a_inv, np.eye(q)]])
    u_blk_inv = np.block([[np.eye(p), -a_inv @ b_blk], [np.zeros((r, p)), np.eye(r)]])
    assert np.allclose(l_blk_inv @ l_blk, np.eye(p + q))
    assert np.allclose(u_blk @ u_blk_inv, np.eye(p + r))
    assert np.allclose(l_blk_inv @ m_rect @ u_blk_inv, d_diag)

    # Identidade de Guttman: posto(M) = posto(A) + posto(S)
    assert rank_svd(m_rect) == rank_svd(a_blk) + rank_svd(s_rect)

    # Caso quadrado invertivel (p=2, q=2) e formula da inversa por blocos
    b_sq = np.array([[1.0, 0.0], [0.0, 2.0]])
    c_sq = np.array([[1.0, 1.0], [0.0, 1.0]])
    d_sq = np.array([[3.0, 1.0], [1.0, 4.0]])
    m_sq = np.block([[a_blk, b_sq], [c_sq, d_sq]])
    s_sq = d_sq - c_sq @ a_inv @ b_sq
    assert rank_svd(s_sq) == 2
    assert rank_svd(m_sq) == 4
    s_inv = np.linalg.inv(s_sq)

    m_inv_formula = np.block(
        [
            [a_inv + a_inv @ b_sq @ s_inv @ c_sq @ a_inv, -a_inv @ b_sq @ s_inv],
            [-s_inv @ c_sq @ a_inv, s_inv],
        ]
    )
    assert np.allclose(m_sq @ m_inv_formula, np.eye(4))
    assert np.allclose(m_inv_formula @ m_sq, np.eye(4))
    assert np.allclose(m_inv_formula, np.linalg.inv(m_sq))

    # Caso quadrado com S singular -> M singular (Guttman)
    d_sing = c_sq @ a_inv @ b_sq  # S = 0
    m_sing = np.block([[a_blk, b_sq], [c_sq, d_sing]])
    assert rank_svd(m_sing) == 2 == rank_svd(a_blk) + 0


def validate_env_numeric_checks(computed_by_block_id):
    """Valida expected do YAML contra valores computados se ESTANTE_NUMERIC_CHECKS_JSON existir."""
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return

    payload = json.loads(raw)
    entries = []
    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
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
        if bid in computed_by_block_id:
            py_val = computed_by_block_id[bid]
            assert abs(py_val - yaml_expected) <= 1e-9, (
                "Divergencia em numeric_check {}: Python={} vs YAML={}".format(
                    bid, py_val, yaml_expected
                )
            )


def main():
    val_ex_01 = verify_ex_01()
    verify_ex_02()
    val_ex_03 = verify_ex_03()
    verify_ex_04()
    val_ex_05 = verify_ex_05()
    verify_ex_06()
    verify_ex_07()
    val_ex_08 = verify_ex_08()
    verify_ex_09()
    verify_ex_10()
    verify_ex_11()
    verify_ex_12()
    verify_ex_13()
    verify_ex_14()
    verify_ex_15()

    computed = {
        "pratica-parte-01-ex-01": val_ex_01,
        "pratica-parte-01-ex-03": val_ex_03,
        "pratica-parte-01-ex-05": val_ex_05,
        "pratica-parte-01-ex-08": val_ex_08,
    }
    validate_env_numeric_checks(computed)
    print("pratica_parte_01_verify.py: ALL_CHECKS_PASSED")


if __name__ == "__main__":
    main()
