"""Verificacao computacional completa do Capitulo 09
(Teoria da informacao: entropia, entropia cruzada e divergencia KL).

Executa assercoes sobre:
- Conversao nats <-> bits (1 / ln 2)
- Exemplo 9.1 (entropia binaria em P1, P2, P3 e concavidade estrita)
- Checkpoint 1 (diagnostico via Desigualdade de Gibbs)
- Exemplo 9.2 (informacao mutua para X em {-1, 0, 1}, Y = X^2)
- Laboratorio interativo kl-divergence-lab (props padrao)
- Armadilha (KL nao e metrica: assimetria e violacao triangular por fator 2)
- Codewalk executavel (cap09-code-teoria-info)
- Exercicios 1 a 5
"""

import math
import numpy as np


def entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    mask = p > 0.0
    return float(-np.sum(p[mask] * np.log(p[mask])))


def cross_entropy(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if np.any((p > 0.0) & (q <= 0.0)):
        return float(np.inf)
    mask = p > 0.0
    return float(-np.sum(p[mask] * np.log(q[mask])))


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if np.any((p > 0.0) & (q <= 0.0)):
        return float(np.inf)
    mask = p > 0.0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def mutual_information(p_xy: np.ndarray) -> float:
    p_xy = np.asarray(p_xy, dtype=float)
    p_x = np.sum(p_xy, axis=1, keepdims=True)
    p_y = np.sum(p_xy, axis=0, keepdims=True)
    p_prod = p_x @ p_y
    return kl_divergence(p_xy.ravel(), p_prod.ravel())


def verify_nats_bits() -> None:
    bits_per_nat = 1.0 / math.log(2.0)
    assert math.isclose(bits_per_nat, 1.4426950408889634, rel_tol=1e-12)
    print(f"[OK] Conversao: 1 nat = {bits_per_nat:.4f} bits")


def verify_worked_example_1() -> None:
    """Exemplo 9.1: Entropia binaria para P1=[0.5,0.5], P2=[0.9,0.1], P3=[1,0]."""
    h1 = entropy(np.array([0.5, 0.5]))
    h2 = entropy(np.array([0.9, 0.1]))
    h3 = entropy(np.array([1.0, 0.0]))

    assert math.isclose(h1, math.log(2.0), rel_tol=1e-12)
    assert math.isclose(h1, 0.6931471805599453, rel_tol=1e-12)
    assert math.isclose(h2, 0.3250829733914482, rel_tol=1e-12)
    assert math.isclose(h3, 0.0, abs_tol=1e-15)
    # Segunda derivada de h(p) = -p ln p - (1-p) ln(1-p): h''(p) = -1/(p(1-p))
    p_test = 0.5
    h_d2 = -1.0 / (p_test * (1.0 - p_test))
    assert math.isclose(h_d2, -4.0, rel_tol=1e-12)
    print(f"[OK] Exemplo 9.1: H(P1)={h1:.4f}, H(P2)={h2:.4f}, H(P3)={h3:.4f}")


def verify_checkpoint_gibbs() -> None:
    """Checkpoint 1: P=[0.5, 0.5] com relato impossivel H(P, Q) = 0.55."""
    h_p = entropy(np.array([0.5, 0.5]))
    implied_kl = 0.55 - h_p
    assert math.isclose(h_p, 0.6931471805599453, rel_tol=1e-12)
    assert math.isclose(implied_kl, -0.14314718055994528, rel_tol=1e-12)
    assert implied_kl < 0.0
    print(f"[OK] Checkpoint 1: H(P)={h_p:.4f}, KL implicada={implied_kl:.4f} < 0")


def verify_worked_example_2() -> None:
    """Exemplo 9.2: Informacao mutua para X in {-1, 0, 1} e Y = X^2."""
    # Linhas: X = -1, 0, 1; Colunas: Y = 0, 1
    p_xy = np.array([
        [0.0, 1.0 / 3.0],
        [1.0 / 3.0, 0.0],
        [0.0, 1.0 / 3.0],
    ])
    p_x = np.sum(p_xy, axis=1)
    p_y = np.sum(p_xy, axis=0)
    h_x = entropy(p_x)
    h_y = entropy(p_y)
    mi = mutual_information(p_xy)
    h_x_given_y = h_x - mi

    assert math.isclose(h_x, math.log(3.0), rel_tol=1e-12)
    assert math.isclose(h_y, -(1.0 / 3.0) * math.log(1.0 / 3.0) - (2.0 / 3.0) * math.log(2.0 / 3.0), rel_tol=1e-12)
    assert math.isclose(h_y, 0.6365141682948128, rel_tol=1e-12)
    assert math.isclose(mi, h_y, rel_tol=1e-12)
    assert math.isclose(h_x_given_y, (2.0 / 3.0) * math.log(2.0), rel_tol=1e-12)
    assert math.isclose(h_x_given_y, 0.46209812037329684, rel_tol=1e-12)
    print(f"[OK] Exemplo 9.2: H(X)={h_x:.4f}, H(Y)=I(X;Y)={mi:.4f}, H(X|Y)={h_x_given_y:.4f}")


def verify_lab_and_pitfall() -> None:
    """Lab padrao e armadilha da KL nao metrica."""
    p = np.array([0.6, 0.3, 0.1])
    q = np.array([0.34, 0.33, 0.33])
    h_p = entropy(p)
    h_pq = cross_entropy(p, q)
    kl_pq = kl_divergence(p, q)
    kl_qp = kl_divergence(q, p)

    assert math.isclose(h_p, 0.8979457248567797, rel_tol=1e-12)
    assert math.isclose(h_pq, 1.0907508466318023, rel_tol=1e-12)
    assert math.isclose(kl_pq, 0.19280512177502257, rel_tol=1e-12)
    assert math.isclose(kl_qp, 0.23233220114531133, rel_tol=1e-12)
    assert math.isclose(kl_pq, h_pq - h_p, abs_tol=1e-12)

    # Contraexemplo da desigualdade triangular
    p_tri = np.array([0.9, 0.1])
    m_tri = np.array([0.5, 0.5])
    q_tri = np.array([0.1, 0.9])
    kl_pm = kl_divergence(p_tri, m_tri)
    kl_mq = kl_divergence(m_tri, q_tri)
    kl_pq_tri = kl_divergence(p_tri, q_tri)

    assert math.isclose(kl_pm, 0.3680642071684971, rel_tol=1e-12)
    assert math.isclose(kl_mq, 0.5108256237659907, rel_tol=1e-12)
    assert math.isclose(kl_pq_tri, 1.7577796618689758, rel_tol=1e-12)
    assert math.isclose(kl_pq_tri, 2.0 * (kl_pm + kl_mq), rel_tol=1e-12)
    print(f"[OK] Lab/Pitfall: KL(P||Q)={kl_pq:.4f} != KL(Q||P)={kl_qp:.4f}, tri={kl_pq_tri:.4f} = 2*{kl_pm+kl_mq:.4f}")


def verify_ex_01() -> None:
    """Exercicio 1: P=[0.5, 0.4, 0.1] e Q=[0.25, 0.25, 0.5]."""
    p = np.array([0.5, 0.4, 0.1])
    q = np.array([0.25, 0.25, 0.5])
    h_p = entropy(p)
    h_pq = cross_entropy(p, q)
    kl_pq = kl_divergence(p, q)
    kl_qp = kl_divergence(q, p)

    assert math.isclose(h_p, 0.9433483923290391, rel_tol=1e-12)
    assert math.isclose(h_pq, 1.316979643063896, rel_tol=1e-12)
    assert math.isclose(kl_pq, 0.3736312507348568, rel_tol=1e-12)
    assert math.isclose(kl_qp, 0.51393125376563, rel_tol=1e-12)
    assert math.isclose(kl_pq, h_pq - h_p, abs_tol=1e-12)
    print(f"[OK] Ex 01: H(P)={h_p:.4f}, H(P,Q)={h_pq:.4f}, KL(P||Q)={kl_pq:.4f}, KL(Q||P)={kl_qp:.4f}")


def verify_ex_02() -> None:
    """Exercicio 2: KL entre duas gaussianas univariadas P=N(0,1), Q=N(1,4)."""
    mu1, s1 = 0.0, 1.0
    mu2, s2 = 1.0, 2.0  # sigma2^2 = 4 => sigma2 = 2
    kl_analytic = math.log(s2 / s1) + (s1 ** 2 + (mu1 - mu2) ** 2) / (2.0 * s2 ** 2) - 0.5
    assert math.isclose(kl_analytic, math.log(2.0) - 0.25, rel_tol=1e-12)
    assert math.isclose(kl_analytic, 0.4431471805599453, rel_tol=1e-12)

    # Integracao numerica por regra do trapezio em [-12, 12]
    xs = np.linspace(-12.0, 12.0, 24001)
    p_pdf = (1.0 / (math.sqrt(2.0 * math.pi) * s1)) * np.exp(-0.5 * ((xs - mu1) / s1) ** 2)
    q_pdf = (1.0 / (math.sqrt(2.0 * math.pi) * s2)) * np.exp(-0.5 * ((xs - mu2) / s2) ** 2)
    mask = p_pdf > 1e-300
    kl_num = float(np.trapezoid(p_pdf[mask] * np.log(p_pdf[mask] / q_pdf[mask]), xs[mask]))
    assert math.isclose(kl_analytic, kl_num, rel_tol=1e-6)
    print(f"[OK] Ex 02: KL(N(0,1)||N(1,4)) = {kl_analytic:.4f} (num={kl_num:.4f})")


def verify_ex_03() -> None:
    """Exercicio 3: Canal binario simetrico com X ~ Bernoulli(0.5)."""
    for eps, expected_mi in [
        (0.0, math.log(2.0)),
        (0.1, math.log(2.0) - entropy(np.array([0.1, 0.9]))),
        (0.5, 0.0),
    ]:
        p_xy = 0.5 * np.array([[1.0 - eps, eps], [eps, 1.0 - eps]])
        mi = mutual_information(p_xy)
        assert math.isclose(mi, expected_mi, abs_tol=1e-12)
    mi_01 = math.log(2.0) - entropy(np.array([0.1, 0.9]))
    assert math.isclose(mi_01, 0.3680642071684971, rel_tol=1e-12)
    print(f"[OK] Ex 03: I(X;Y) para eps=0.1 vale {mi_01:.4f} nats")


def verify_ex_04() -> None:
    """Exercicio 4: Contraexemplo pontual onde H(Y|X=x) > H(Y), embora H(Y|X) <= H(Y)."""
    # P(X=0)=0.8, P(X=1)=0.2; se X=0 => Y=0 (certo); se X=1 => Y ~ Bernoulli(0.5)
    p_xy = np.array([
        [0.8, 0.0],
        [0.1, 0.1],
    ])
    p_x = np.sum(p_xy, axis=1)
    p_y = np.sum(p_xy, axis=0)  # [0.9, 0.1]
    h_y = entropy(p_y)
    h_y_given_x0 = entropy(p_xy[0] / p_x[0])
    h_y_given_x1 = entropy(p_xy[1] / p_x[1])
    h_y_given_x = p_x[0] * h_y_given_x0 + p_x[1] * h_y_given_x1
    mi = mutual_information(p_xy)

    assert math.isclose(h_y, 0.3250829733914482, rel_tol=1e-12)
    assert math.isclose(h_y_given_x0, 0.0, abs_tol=1e-15)
    assert math.isclose(h_y_given_x1, math.log(2.0), rel_tol=1e-12)
    assert h_y_given_x1 > h_y  # pontualmente maior!
    assert math.isclose(h_y_given_x, 0.2 * math.log(2.0), rel_tol=1e-12)
    assert math.isclose(h_y_given_x, 0.13862943611198905, rel_tol=1e-12)
    assert h_y_given_x < h_y   # em media menor!
    assert math.isclose(mi, h_y - h_y_given_x, abs_tol=1e-12)
    print(f"[OK] Ex 04: H(Y)={h_y:.4f}, H(Y|X=1)={h_y_given_x1:.4f} > H(Y), H(Y|X)={h_y_given_x:.4f} < H(Y)")


def verify_ex_05() -> None:
    """Exercicio 5 (interleaved cap08): Equivalencia MLE <-> min D_KL(P_hat || Q_theta)."""
    counts = np.array([5.0, 3.0, 2.0])
    n = float(np.sum(counts))
    p_hat = counts / n  # [0.5, 0.3, 0.2]

    # Teste para um Q arbitrario
    q_test = np.array([0.4, 0.4, 0.2])
    nll_avg = float(-np.sum(counts * np.log(q_test)) / n)
    ce_val = cross_entropy(p_hat, q_test)
    h_hat = entropy(p_hat)
    kl_val = kl_divergence(p_hat, q_test)

    assert math.isclose(nll_avg, ce_val, rel_tol=1e-12)
    assert math.isclose(ce_val, h_hat + kl_val, rel_tol=1e-12)
    assert math.isclose(ce_val, 1.0549201679861442, rel_tol=1e-12)
    assert math.isclose(h_hat, 1.0296530140645737, rel_tol=1e-12)
    assert math.isclose(kl_divergence(p_hat, p_hat), 0.0, abs_tol=1e-15)
    print(f"[OK] Ex 05: p_hat={p_hat}, H(P_hat)={h_hat:.4f}, NLL==H(P_hat)+KL verificado")


if __name__ == "__main__":
    verify_nats_bits()
    verify_worked_example_1()
    verify_checkpoint_gibbs()
    verify_worked_example_2()
    verify_lab_and_pitfall()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("Todas as verificacoes do Capitulo 09 passaram com sucesso.")
