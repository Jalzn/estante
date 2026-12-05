"""Verificacao computacional das cinco implementacoes do zero do Apendice C.

Compatibilidade estrita: Python 3.9+ e NumPy 2.0+ (sem sintaxe X | Y).
"""

import math
from typing import List, Tuple
import numpy as np


# ============================================================================
# 1. Eliminacao Gaussiana PA = LU com pivoteamento parcial
# ============================================================================

def lu_partial_pivot(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula a fatoracao PA = LU com pivoteamento parcial."""
    A_arr = np.asarray(A, dtype=float)
    n, m = A_arr.shape
    if n != m:
        raise ValueError("A matriz deve ser quadrada.")
    U = A_arr.copy()
    L = np.eye(n, dtype=float)
    P = np.eye(n, dtype=float)

    for k in range(n - 1):
        pivot_rel = int(np.argmax(np.abs(U[k:, k])))
        p = k + pivot_rel
        if abs(U[p, k]) < 1e-15:
            raise ValueError("Matriz singular ou quase singular na coluna %d." % k)
        if p != k:
            U[[k, p], k:] = U[[p, k], k:]
            P[[k, p], :] = P[[p, k], :]
            if k > 0:
                L[[k, p], :k] = L[[p, k], :k]
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] = U[i, k:] - L[i, k] * U[k, k:]
            U[i, k] = 0.0
    if abs(U[n - 1, n - 1]) < 1e-15:
        raise ValueError("Matriz singular no ultimo pivo.")
    return P, L, U


def forward_substitution(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resolve Ly = b para L triangular inferior com diagonal nao nula."""
    n = L.shape[0]
    y = np.zeros(n, dtype=float)
    for i in range(n):
        y[i] = (b[i] - float(np.dot(L[i, :i], y[:i]))) / L[i, i]
    return y


def back_substitution(U: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Resolve Ux = y para U triangular superior com diagonal nao nula."""
    n = U.shape[0]
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - float(np.dot(U[i, i + 1:], x[i + 1:]))) / U[i, i]
    return x


def solve_lu(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resolve Ax = b via fatoracao PA = LU."""
    P, L, U = lu_partial_pivot(A)
    y = forward_substitution(L, P @ b)
    return back_substitution(U, y)


def verify_lab_1_lu() -> None:
    A = np.array([
        [2.0, 1.0, -1.0, 3.0],
        [-3.0, -1.0, 2.0, -1.0],
        [-2.0, 1.0, 2.0, 4.0],
        [1.0, 3.0, -2.0, 1.0],
    ], dtype=float)
    x_true = np.array([1.0, -2.0, 3.0, 0.5], dtype=float)
    b = A @ x_true

    P, L, U = lu_partial_pivot(A)
    fac_err = float(np.linalg.norm(P @ A - L @ U, ord="fro"))
    x_hat = solve_lu(A, b)
    sol_err = float(np.linalg.norm(x_hat - x_true) / np.linalg.norm(x_true))
    assert fac_err < 1e-14
    assert sol_err < 1e-14

    # Teste de necessidade de pivoteamento: pivo minusculo delta = 1e-12
    delta = 1e-12
    A_tiny = np.array([[delta, 1.0], [1.0, 1.0]], dtype=float)
    b_tiny = np.array([1.0 + delta, 2.0], dtype=float)
    # Sem pivoteamento
    m21 = A_tiny[1, 0] / A_tiny[0, 0]
    u22 = A_tiny[1, 1] - m21 * A_tiny[0, 1]
    y2 = b_tiny[1] - m21 * b_tiny[0]
    x2_nopiv = y2 / u22
    x1_nopiv = (b_tiny[0] - A_tiny[0, 1] * x2_nopiv) / A_tiny[0, 0]
    err_nopiv = float(np.linalg.norm(np.array([x1_nopiv, x2_nopiv]) - np.ones(2)))

    x_piv = solve_lu(A_tiny, b_tiny)
    err_piv = float(np.linalg.norm(x_piv - np.ones(2)))
    assert err_nopiv > 1e-5
    assert err_piv < 1e-14

    print("[LAB1 LU] ||PA - LU||_F = %.2e | erro rel x = %.2e | sem pivo = %.2e | com pivo = %.2e" % (
        fac_err, sol_err, err_nopiv, err_piv
    ))


# ============================================================================
# 2. QR por Householder vs. CGS e MGS na matriz de Lauchli
# ============================================================================

def householder_qr(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fatoracao QR reduzida (m >= n) por reflexoes de Householder."""
    R = np.asarray(A, dtype=float).copy()
    m, n = R.shape
    Q = np.eye(m, dtype=float)
    for k in range(n):
        x = R[k:, k]
        norm_x = float(np.linalg.norm(x))
        if norm_x == 0.0:
            continue
        sign = 1.0 if x[0] >= 0.0 else -1.0
        v = x.copy()
        v[0] += sign * norm_x
        v = v / float(np.linalg.norm(v))
        R[k:, k:] -= 2.0 * np.outer(v, v @ R[k:, k:])
        R[k + 1:, k] = 0.0
        Q[:, k:] -= 2.0 * np.outer(Q[:, k:] @ v, v)
    return Q[:, :n], R[:n, :]


def cgs_qr(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Gram-Schmidt Classico (CGS)."""
    A_arr = np.asarray(A, dtype=float)
    m, n = A_arr.shape
    Q = np.zeros((m, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    for j in range(n):
        v = A_arr[:, j].copy()
        for i in range(j):
            R[i, j] = float(np.dot(Q[:, i], A_arr[:, j]))
        for i in range(j):
            v -= R[i, j] * Q[:, i]
        R[j, j] = float(np.linalg.norm(v))
        Q[:, j] = v / R[j, j]
    return Q, R


def mgs_qr(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Gram-Schmidt Modificado (MGS)."""
    A_arr = np.asarray(A, dtype=float)
    m, n = A_arr.shape
    Q = np.zeros((m, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    V = A_arr.copy()
    for i in range(n):
        R[i, i] = float(np.linalg.norm(V[:, i]))
        Q[:, i] = V[:, i] / R[i, i]
        for j in range(i + 1, n):
            R[i, j] = float(np.dot(Q[:, i], V[:, j]))
            V[:, j] -= R[i, j] * Q[:, i]
    return Q, R


def verify_lab_2_qr() -> None:
    eps = 1e-7
    A = np.vstack([np.ones((1, 4), dtype=float), eps * np.eye(4, dtype=float)])
    I4 = np.eye(4, dtype=float)

    Q_cgs, R_cgs = cgs_qr(A)
    Q_mgs, R_mgs = mgs_qr(A)
    Q_hh, R_hh = householder_qr(A)

    orth_cgs = float(np.linalg.norm(Q_cgs.T @ Q_cgs - I4, ord="fro"))
    orth_mgs = float(np.linalg.norm(Q_mgs.T @ Q_mgs - I4, ord="fro"))
    orth_hh = float(np.linalg.norm(Q_hh.T @ Q_hh - I4, ord="fro"))

    res_cgs = float(np.linalg.norm(A - Q_cgs @ R_cgs, ord="fro"))
    res_mgs = float(np.linalg.norm(A - Q_mgs @ R_mgs, ord="fro"))
    res_hh = float(np.linalg.norm(A - Q_hh @ R_hh, ord="fro"))

    assert orth_hh < 1e-14
    assert res_hh < 1e-14
    assert orth_mgs < 1e-8 and orth_mgs > 1e-11
    assert orth_cgs > 1e-3

    print("[LAB2 QR eps=1e-7] orth CGS=%.2e | MGS=%.2e | HH=%.2e || res HH=%.2e" % (
        orth_cgs, orth_mgs, orth_hh, res_hh
    ))


# ============================================================================
# 3. Fatoracao de Cholesky A = R^T R
# ============================================================================

def cholesky_upper(A: np.ndarray) -> np.ndarray:
    """Calcula fator triangular superior R tal que A = R^T R para A simetrica definida positiva."""
    A_arr = np.asarray(A, dtype=float)
    n, m = A_arr.shape
    if n != m or not np.allclose(A_arr, A_arr.T, atol=1e-12):
        raise ValueError("A matriz deve ser quadrada e simetrica.")
    R = np.zeros((n, n), dtype=float)
    for i in range(n):
        diag_val = A_arr[i, i] - float(np.dot(R[:i, i], R[:i, i]))
        if diag_val <= 0.0:
            raise ValueError("Matriz nao e definida positiva (pivo <= 0 na linha %d)." % i)
        R[i, i] = math.sqrt(diag_val)
        for j in range(i + 1, n):
            R[i, j] = (A_arr[i, j] - float(np.dot(R[:i, i], R[:i, j]))) / R[i, i]
    return R


def solve_cholesky(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resolve Ax = b via A = R^T R."""
    R = cholesky_upper(A)
    y = forward_substitution(R.T, b)
    return back_substitution(R, y)


def verify_lab_3_cholesky() -> None:
    # Laplaciano discreto 1D 5x5 (tridiagonal simetrico definido positivo)
    n = 5
    A = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    R = cholesky_upper(A)
    fac_err = float(np.linalg.norm(A - R.T @ R, ord="fro"))
    ref_err = float(np.linalg.norm(R - np.linalg.cholesky(A).T, ord="fro"))
    x_true = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=float)
    b = A @ x_true
    x_hat = solve_cholesky(A, b)
    sol_err = float(np.linalg.norm(x_hat - x_true))

    assert fac_err < 1e-14
    assert ref_err < 1e-14
    assert sol_err < 1e-14

    # Certificar rejeicao de matriz indefinida
    A_indef = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=float)
    rejected = False
    try:
        cholesky_upper(A_indef)
    except ValueError:
        rejected = True
    assert rejected

    print("[LAB3 CHOLESKY] ||A - R^T R||_F = %.2e | diff NumPy = %.2e | erro x = %.2e | indefinida rejeitada = %s" % (
        fac_err, ref_err, sol_err, rejected
    ))


# ============================================================================
# 4. Algoritmo QR iterativo (deslocamento de Rayleigh) + potencia inversa
# ============================================================================

def qr_eig_symmetric(
    A: np.ndarray, tol: float = 1e-13, max_iter: int = 500
) -> Tuple[np.ndarray, int]:
    """Calcula autovalores de matriz simetrica via algoritmo QR com deslocamento de Rayleigh."""
    T = np.asarray(A, dtype=float).copy()
    n = T.shape[0]
    eigs: List[float] = []
    total_iters = 0

    for m in range(n, 1, -1):
        sub = T[:m, :m]
        for _ in range(max_iter):
            total_iters += 1
            if float(np.linalg.norm(sub[m - 1, :m - 1])) < tol:
                break
            mu = float(sub[m - 1, m - 1])
            I_m = np.eye(m, dtype=float)
            Q, R = householder_qr(sub - mu * I_m)
            sub = R @ Q + mu * I_m
        eigs.append(float(sub[m - 1, m - 1]))
        T[:m, :m] = sub
    eigs.append(float(T[0, 0]))
    return np.sort(np.array(eigs, dtype=float)), total_iters


def solve_lu_small(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resolve Ax = b por eliminacao gaussiana com pivoteamento parcial."""
    n = A.shape[0]
    M = A.astype(float).copy()
    rhs = b.astype(float).copy()
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(M[k:, k])))
        if p != k:
            M[[k, p], :] = M[[p, k], :]
            rhs[[k, p]] = rhs[[p, k]]
        for i in range(k + 1, n):
            mult = M[i, k] / M[k, k]
            M[i, k:] -= mult * M[k, k:]
            rhs[i] -= mult * rhs[k]
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = (rhs[i] - float(np.dot(M[i, i + 1:], x[i + 1:]))) / M[i, i]
    return x


def inverse_power_method(
    A: np.ndarray, mu: float, max_iter: int = 30, tol: float = 1e-13
) -> Tuple[float, np.ndarray, int]:
    """Encontra autovetor associado ao autovalor mais proximo de mu via potencia inversa."""
    n = A.shape[0]
    v = np.ones(n, dtype=float) / float(np.sqrt(n))
    M = A - mu * np.eye(n, dtype=float)
    lam = float(v @ A @ v)
    for k in range(1, max_iter + 1):
        w = solve_lu_small(M, v)
        v = w / float(np.linalg.norm(w))
        lam = float(v @ A @ v)
        if float(np.linalg.norm(A @ v - lam * v)) < tol:
            return lam, v, k
    return lam, v, max_iter


def verify_lab_4_qr_iter() -> None:
    A = np.array([
        [6.0, 2.0, 1.0, 0.5],
        [2.0, 5.0, 1.5, 0.2],
        [1.0, 1.5, 3.0, 0.8],
        [0.5, 0.2, 0.8, 1.0],
    ], dtype=float)

    eigs_qr, iters = qr_eig_symmetric(A)
    eigs_ref = np.linalg.eigvalsh(A)
    eig_err = float(np.max(np.abs(eigs_qr - eigs_ref)))
    assert eig_err < 1e-12

    # Refinar autovetor do 2o maior autovalor via potencia inversa deslocada
    target_idx = 2
    mu = float(eigs_qr[target_idx]) + 1e-3
    lam_inv, vec_inv, k_inv = inverse_power_method(A, mu)
    res_eigvec = float(np.linalg.norm(A @ vec_inv - lam_inv * vec_inv))
    assert abs(lam_inv - eigs_ref[target_idx]) < 1e-13
    assert res_eigvec < 1e-13

    print("[LAB4 QR-ITER] eigs = %s | max_err = %.2e | iters = %d" % (
        np.round(eigs_qr, 6).tolist(), eig_err, iters
    ))
    print("  Potencia inversa (mu=%.4f): lam = %.10f | ||Av - lv|| = %.2e | iters = %d" % (
        mu, lam_inv, res_eigvec, k_inv
    ))


# ============================================================================
# 5. SVD via A^T A (diagnostico pedagogico), pseudoinversa, Eckart-Young e Hilbert
# ============================================================================

def svd_via_ata(
    A: np.ndarray, rtol: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SVD economica via autodecomposicao de A^T A (apenas para fins pedagogicos)."""
    A_arr = np.asarray(A, dtype=float)
    eigvals, eigvecs = np.linalg.eigh(np.einsum("ki,kj->ij", A_arr, A_arr))
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    V_all = eigvecs[:, order]
    sigmas_all = np.sqrt(np.maximum(eigvals, 0.0))
    cutoff = rtol * float(sigmas_all[0]) if sigmas_all.size > 0 else 0.0
    r = int(np.sum(sigmas_all > cutoff))
    s = sigmas_all[:r]
    V = V_all[:, :r]
    U = (A_arr @ V) / s[np.newaxis, :]
    return U, s, V.T


def moore_penrose_pinv(A: np.ndarray, rtol: float = 1e-12) -> np.ndarray:
    """Calcula a pseudoinversa de Moore-Penrose A^+ = V Sigma^+ U^T."""
    U, s, Vt = svd_via_ata(A, rtol=rtol)
    return (Vt.T / s[np.newaxis, :]) @ U.T


def best_rank_k(A: np.ndarray, k: int) -> np.ndarray:
    """Aproximacao otima de posto k (Teorema de Eckart-Young-Mirsky)."""
    U, s, Vt = svd_via_ata(A)
    k_eff = min(k, s.size)
    return (U[:, :k_eff] * s[:k_eff]) @ Vt[:k_eff, :]


def hilbert_matrix(n: int) -> np.ndarray:
    """Constroi a matriz de Hilbert H_n de entradas 1 / (i + j + 1)."""
    idx = np.arange(n, dtype=float)
    return 1.0 / (idx[:, np.newaxis] + idx[np.newaxis, :] + 1.0)


def verify_lab_5_svd_hilbert() -> None:
    A = np.array([
        [3.0, 2.0, 2.0, 1.0],
        [2.0, 3.0, -2.0, 0.5],
        [1.0, 0.5, 4.0, -1.0],
        [-1.0, 2.0, 1.0, 3.0],
        [0.5, -1.0, 2.0, 2.0],
    ], dtype=float)

    U, s, Vt = svd_via_ata(A)
    s_ref = np.linalg.svd(A, compute_uv=False)
    rec_err = float(np.linalg.norm(A - (U * s) @ Vt, ord="fro"))
    s_err = float(np.max(np.abs(s - s_ref)))
    assert rec_err < 1e-13
    assert s_err < 1e-13

    # Pseudoinversa e as 4 identidades de Penrose
    A_pinv = moore_penrose_pinv(A)
    p1 = float(np.linalg.norm(A @ A_pinv @ A - A, ord="fro"))
    p2 = float(np.linalg.norm(A_pinv @ A @ A_pinv - A_pinv, ord="fro"))
    p3 = float(np.linalg.norm((A @ A_pinv).T - (A @ A_pinv), ord="fro"))
    p4 = float(np.linalg.norm((A_pinv @ A).T - (A_pinv @ A), ord="fro"))
    assert max(p1, p2, p3, p4) < 1e-13

    # Eckart-Young para k = 1, 2, 3
    for k in (1, 2, 3):
        Ak = best_rank_k(A, k)
        err2 = float(np.linalg.norm(A - Ak, ord=2))
        errF = float(np.linalg.norm(A - Ak, ord="fro"))
        assert abs(err2 - s[k]) < 1e-13
        assert abs(errF - math.sqrt(float(np.sum(s[k:] ** 2)))) < 1e-13

    # Teste de condicionamento de Hilbert e limite pedagogico de A^T A
    print("[LAB5 SVD] s = %s | rec_err = %.2e | max_Penrose = %.2e" % (
        np.round(s, 6).tolist(), rec_err, max(p1, p2, p3, p4)
    ))
    for k in (1, 2, 3):
        Ak = best_rank_k(A, k)
        print("  Eckart-Young k=%d: ||A-Ak||_2 = %.6f (s_%d=%.6f) | ||A-Ak||_F = %.6f" % (
            k, float(np.linalg.norm(A - Ak, ord=2)), k + 1, s[k], float(np.linalg.norm(A - Ak, ord="fro"))
        ))

    for n in (2, 4, 6, 8, 10):
        H = hilbert_matrix(n)
        s_gk = np.linalg.svd(H, compute_uv=False)
        k2 = float(s_gk[0] / s_gk[-1])
        # Comparar menor valor singular via A^T A vs Golub-Kahan
        eig_ata = np.sort(np.linalg.eigvalsh(np.einsum("ki,kj->ij", H, H)))[::-1]
        s_min_ata = math.sqrt(max(float(eig_ata[-1]), 0.0))
        rel_loss = abs(s_min_ata - float(s_gk[-1])) / float(s_gk[-1])
        print("  Hilbert H_%2d: kappa_2 = %.3e | s_min(GK) = %.3e | s_min(ATA) = %.3e | erro_rel = %.2e" % (
            n, k2, float(s_gk[-1]), s_min_ata, rel_loss
        ))
        if n == 8:
            assert rel_loss > 0.5  # A^T A colapsa completamente para H_8 (kappa ~ 1.5e10 > 1/sqrt(eps))


if __name__ == "__main__":
    verify_lab_1_lu()
    verify_lab_2_qr()
    verify_lab_3_cholesky()
    verify_lab_4_qr_iter()
    verify_lab_5_svd_hilbert()
    print("APENDICE_C_VERIFY_OK")
