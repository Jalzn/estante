"""Script de verificacao computacional do Capitulo 01 (cap01.yaml).

Valida 100% dos calculos numericos de exemplos trabalhados, armadilhas,
checkpoints, codewalk (projecao ortogonal, Gram-Schmidt e normas) e
solucoes de exercicios usando Python 3.9+ e NumPy.
"""

from typing import Tuple
import numpy as np


def projecao_ortogonal(
    u: np.ndarray, v: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Decompoe u = u_par + u_perp ao longo da reta gerada por v."""
    norma_v2 = float(np.dot(v, v))
    if norma_v2 == 0.0:
        raise ValueError("O vetor diretor v nao pode ser nulo.")
    alpha = float(np.dot(v, u)) / norma_v2
    u_par = alpha * v
    u_perp = u - u_par
    return u_par, u_perp


def gram_schmidt_2d(
    v1: np.ndarray, v2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Ortonormaliza dois vetores linearmente independentes."""
    q1 = v1 / np.linalg.norm(v1, ord=2)
    _, v2_perp = projecao_ortogonal(v2, q1)
    norma_perp = float(np.linalg.norm(v2_perp, ord=2))
    if norma_perp <= 1e-12:
        raise ValueError("Vetores linearmente dependentes.")
    q2 = v2_perp / norma_perp
    return q1, q2


def comparar_normas(x: np.ndarray) -> Tuple[float, float, float]:
    """Calcula as normas l1, l2 e l_infinito de um vetor x."""
    l1 = float(np.linalg.norm(x, ord=1))
    l2 = float(np.linalg.norm(x, ord=2))
    linf = float(np.linalg.norm(x, ord=np.inf))
    return l1, l2, linf


def verify_pitfall_and_checkpoint_1() -> None:
    """Valida cap01-pitfall-base-contagem e cap01-chk-span-dimensao."""
    # Armadilha: 3 vetores LD em R^3
    v1 = np.array([1.0, 0.0, 1.0])
    v2 = np.array([0.0, 1.0, 1.0])
    v3 = np.array([2.0, -1.0, 1.0])
    assert np.allclose(2.0 * v1 - v2 - v3, np.zeros(3), atol=1e-12)
    assert np.linalg.matrix_rank(np.column_stack([v1, v2, v3])) == 2

    # Base nao ortogonal em R^2 com angulo de 45 graus
    e1 = np.array([1.0, 0.0])
    d1 = np.array([1.0, 1.0])
    cos_45 = float(np.dot(e1, d1) / (np.linalg.norm(e1) * np.linalg.norm(d1)))
    assert np.isclose(np.degrees(np.arccos(cos_45)), 45.0, atol=1e-12)
    assert np.linalg.matrix_rank(np.column_stack([e1, d1])) == 2

    # Checkpoint 1: dim(span(S)) = 2 e w in span(S)
    a1 = np.array([1.0, 2.0, -1.0])
    a2 = np.array([2.0, 4.0, -2.0])
    a3 = np.array([0.0, 1.0, 1.0])
    w = np.array([1.0, 3.0, 0.0])
    assert np.allclose(a2, 2.0 * a1, atol=1e-12)
    assert np.linalg.matrix_rank(np.column_stack([a1, a2, a3])) == 2
    assert np.allclose(1.0 * a1 + 1.0 * a3, w, atol=1e-12)


def verify_worked_example_1() -> None:
    """Valida Exemplo 1.1 (cap01-ex-trab-projecao)."""
    v1 = np.array([1.0, 2.0, 2.0])
    u = np.array([3.0, 0.0, 3.0])

    assert np.linalg.matrix_rank(np.column_stack([v1, u])) == 2
    assert np.isclose(np.dot(v1, v1), 9.0, atol=1e-12)
    assert np.isclose(np.linalg.norm(v1, ord=2), 3.0, atol=1e-12)
    assert np.isclose(np.dot(v1, u), 9.0, atol=1e-12)

    u_par, u_perp = projecao_ortogonal(u, v1)
    assert np.allclose(u_par, np.array([1.0, 2.0, 2.0]), atol=1e-12)
    assert np.allclose(u_perp, np.array([2.0, -2.0, 1.0]), atol=1e-12)
    assert np.isclose(np.dot(v1, u_perp), 0.0, atol=1e-12)
    assert np.isclose(np.linalg.norm(u_perp, ord=2), 3.0, atol=1e-12)
    assert np.isclose(np.dot(u, u), 18.0, atol=1e-12)
    assert np.isclose(
        np.dot(u, u), np.dot(u_par, u_par) + np.dot(u_perp, u_perp), atol=1e-12
    )

    q1, q2 = gram_schmidt_2d(v1, u)
    assert np.allclose(q1, np.array([1.0, 2.0, 2.0]) / 3.0, atol=1e-12)
    assert np.allclose(q2, np.array([2.0, -2.0, 1.0]) / 3.0, atol=1e-12)
    assert np.isclose(np.linalg.norm(q1, ord=2), 1.0, atol=1e-12)
    assert np.isclose(np.linalg.norm(q2, ord=2), 1.0, atol=1e-12)
    assert np.isclose(np.dot(q1, q2), 0.0, atol=1e-12)


def verify_worked_example_2() -> None:
    """Valida Exemplo 1.2 (cap01-ex-trab-normas-angulo)."""
    a = np.array([3.0, 0.0, 0.0, 4.0])
    b = np.array([2.0, 2.0, 2.0, 1.0])

    a_l1, a_l2, a_linf = comparar_normas(a)
    b_l1, b_l2, b_linf = comparar_normas(b)

    assert np.isclose(a_l1, 7.0, atol=1e-12)
    assert np.isclose(a_l2, 5.0, atol=1e-12)
    assert np.isclose(a_linf, 4.0, atol=1e-12)

    assert np.isclose(b_l1, 7.0, atol=1e-12)
    assert np.isclose(b_l2, np.sqrt(13.0), atol=1e-12)
    assert np.isclose(b_l2, 3.6056, atol=1e-4)
    assert np.isclose(b_linf, 2.0, atol=1e-12)

    dot_ab = float(np.dot(a, b))
    assert np.isclose(dot_ab, 10.0, atol=1e-12)
    cos_theta = dot_ab / (a_l2 * b_l2)
    assert np.isclose(cos_theta, 2.0 / np.sqrt(13.0), atol=1e-12)
    assert np.isclose(cos_theta, 0.5547, atol=1e-4)
    theta_deg = float(np.degrees(np.arccos(cos_theta)))
    assert np.isclose(theta_deg, 56.31, atol=1e-2)

    d = b.shape[0]
    assert np.isclose(np.sqrt(d) * b_l2, 2.0 * np.sqrt(13.0), atol=1e-12)
    assert np.isclose(np.sqrt(d) * b_l2, 7.2111, atol=1e-4)
    assert b_linf <= b_l2 <= b_l1 <= np.sqrt(d) * b_l2 <= d * b_linf + 1e-12


def verify_checkpoint_2() -> None:
    """Valida Checkpoint 2 (cap01-chk-normas-escala)."""
    d = 100
    e1 = np.zeros(d)
    e1[0] = 1.0
    ones = np.ones(d)

    e1_l1, e1_l2, _ = comparar_normas(e1)
    assert np.isclose(e1_l1 / e1_l2, 1.0, atol=1e-12)

    o_l1, o_l2, _ = comparar_normas(ones)
    assert np.isclose(o_l1, 100.0, atol=1e-12)
    assert np.isclose(o_l2, 10.0, atol=1e-12)
    assert np.isclose(o_l1 / o_l2, np.sqrt(d), atol=1e-12)

    s_l1, s_l2, s_linf = comparar_normas(-3.0 * ones)
    assert np.isclose(s_l1, 3.0 * o_l1, atol=1e-12)
    assert np.isclose(s_l2, 3.0 * o_l2, atol=1e-12)
    assert np.isclose(s_linf, 3.0, atol=1e-12)
    assert np.isclose(s_l1 / s_l2, o_l1 / o_l2, atol=1e-12)


def verify_codewalk() -> None:
    """Valida as assercoes e propiedades do codewalk cap01-code-vetores-projecao."""
    v1 = np.array([1.0, 2.0, 2.0])
    u = np.array([3.0, 0.0, 3.0])
    u_par, u_perp = projecao_ortogonal(u, v1)
    assert np.allclose(u_par, [1.0, 2.0, 2.0])
    assert np.allclose(u_perp, [2.0, -2.0, 1.0])
    assert np.isclose(np.dot(v1, u_perp), 0.0, atol=1e-12)
    assert np.isclose(np.dot(u, u), np.dot(u_par, u_par) + np.dot(u_perp, u_perp))
    assert abs(np.dot(u, v1)) <= np.linalg.norm(u, 2) * np.linalg.norm(v1, 2) + 1e-12

    q1, q2 = gram_schmidt_2d(v1, u)
    assert np.isclose(np.linalg.norm(q1, 2), 1.0) and np.isclose(np.linalg.norm(q2, 2), 1.0)
    assert np.isclose(np.dot(q1, q2), 0.0, atol=1e-12)

    b = np.array([2.0, 2.0, 2.0, 1.0])
    l1, l2, linf = comparar_normas(b)
    d = b.shape[0]
    assert linf <= l2 <= l1 <= np.sqrt(d) * l2 <= d * linf + 1e-12


def verify_exercise_1() -> None:
    """Valida Exercicio 1 (cap01-ex-01)."""
    u = np.array([2.0, -1.0, 2.0])
    v = np.array([1.0, 2.0, -2.0])

    u_l1, u_l2, u_linf = comparar_normas(u)
    v_l2 = float(np.linalg.norm(v, ord=2))
    dot_uv = float(np.dot(u, v))
    cos_theta = dot_uv / (u_l2 * v_l2)
    theta_deg = float(np.degrees(np.arccos(cos_theta)))

    assert np.isclose(u_l1, 5.0, atol=1e-12)
    assert np.isclose(u_l2, 3.0, atol=1e-12)
    assert np.isclose(u_linf, 2.0, atol=1e-12)
    assert np.isclose(v_l2, 3.0, atol=1e-12)
    assert np.isclose(dot_uv, -4.0, atol=1e-12)
    assert np.isclose(cos_theta, -4.0 / 9.0, atol=1e-12)
    assert np.isclose(cos_theta, -0.4444, atol=1e-4)
    assert np.isclose(theta_deg, 116.39, atol=1e-2)
    assert u_linf <= u_l2 <= u_l1 <= np.sqrt(3.0) * u_l2 <= 3.0 * u_linf + 1e-12


def verify_exercise_2() -> None:
    """Valida Exercicio 2 (cap01-ex-02)."""
    v1 = np.array([1.0, 1.0, 0.0])
    v2 = np.array([1.0, -1.0, 0.0])
    u = np.array([4.0, 2.0, 5.0])

    assert np.isclose(np.dot(v1, v2), 0.0, atol=1e-12)
    q1 = v1 / np.linalg.norm(v1, ord=2)
    q2 = v2 / np.linalg.norm(v2, ord=2)

    c1 = float(np.dot(q1, u))
    c2 = float(np.dot(q2, u))
    assert np.isclose(c1, 3.0 * np.sqrt(2.0), atol=1e-12)
    assert np.isclose(c2, np.sqrt(2.0), atol=1e-12)

    proj_u = c1 * q1 + c2 * q2
    u_perp = u - proj_u
    assert np.allclose(proj_u, np.array([4.0, 2.0, 0.0]), atol=1e-12)
    assert np.allclose(u_perp, np.array([0.0, 0.0, 5.0]), atol=1e-12)
    assert np.isclose(np.linalg.norm(u_perp, ord=2), 5.0, atol=1e-12)
    assert np.isclose(np.dot(q1, u_perp), 0.0, atol=1e-12)
    assert np.isclose(np.dot(q2, u_perp), 0.0, atol=1e-12)
    assert np.isclose(np.dot(u, u), 45.0, atol=1e-12)
    assert np.isclose(np.dot(proj_u, proj_u), 20.0, atol=1e-12)
    assert np.isclose(np.dot(u_perp, u_perp), 25.0, atol=1e-12)


def verify_exercise_3() -> None:
    """Valida Exercicio 3 (cap01-ex-03): distancia da origem a um hiperplano."""
    w = np.array([3.0, 4.0, 0.0])
    b = -10.0
    norm_w = float(np.linalg.norm(w, ord=2))
    assert np.isclose(norm_w, 5.0, atol=1e-12)

    x_star = -(b / (norm_w ** 2)) * w
    assert np.allclose(x_star, np.array([1.2, 1.6, 0.0]), atol=1e-12)
    assert np.isclose(np.dot(w, x_star) + b, 0.0, atol=1e-12)
    dist = float(np.linalg.norm(x_star, ord=2))
    assert np.isclose(dist, abs(b) / norm_w, atol=1e-12)
    assert np.isclose(dist, 2.0, atol=1e-12)

    # Verifica que qualquer outro ponto no hiperplano tem norma >= dist
    rng = np.random.default_rng(42)
    for _ in range(50):
        t = rng.normal(size=2)
        # Vetores ortogonais a w: (-4, 3, 0) e (0, 0, 1)
        x_other = x_star + t[0] * np.array([-4.0, 3.0, 0.0]) + t[1] * np.array([0.0, 0.0, 1.0])
        assert np.isclose(np.dot(w, x_other) + b, 0.0, atol=1e-12)
        assert np.linalg.norm(x_other, ord=2) >= dist - 1e-12


def verify_exercise_4() -> None:
    """Valida Exercicio 4 (cap01-ex-04): diagnostico de independencia e base."""
    v1 = np.array([1.0, 1.0, 0.0])
    v2 = np.array([1.0, 0.0, 1.0])
    v3 = np.array([0.0, 1.0, -1.0])
    v3_prime = np.array([0.0, 0.0, 1.0])

    # (A) v1 e v2 nao sao ortogonais (angulo 60 graus), mas sao LI
    cos_12 = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    assert np.isclose(np.dot(v1, v2), 1.0, atol=1e-12)
    assert np.isclose(cos_12, 0.5, atol=1e-12)
    assert np.isclose(np.degrees(np.arccos(cos_12)), 60.0, atol=1e-12)
    assert np.linalg.matrix_rank(np.column_stack([v1, v2])) == 2

    # (B) v3 = v1 - v2 -> conjunto LD de posto 2
    assert np.allclose(v1 - v2, v3, atol=1e-12)
    assert np.linalg.matrix_rank(np.column_stack([v1, v2, v3])) == 2

    # Correcao: {v1, v2, v3_prime} forma base de R^3
    B = np.column_stack([v1, v2, v3_prime])
    assert np.linalg.matrix_rank(B) == 3

    # Verifica formula explicita de coordenadas para vetores arbitrarios
    rng = np.random.default_rng(7)
    for _ in range(20):
        x = rng.normal(size=3)
        c = np.array([x[1], x[0] - x[1], x[2] - x[0] + x[1]])
        assert np.allclose(B @ c, x, atol=1e-12)


def verify_exercise_5() -> None:
    """Valida Exercicio 5 (cap01-ex-05): ortogonalidade -> LI e paralelogramo."""
    # (a) Familia ortogonal nao nula em R^4 -> LI
    Q = np.array([
        [1.0, 1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, -1.0],
    ]).T  # 3 vetores ortogonais em R^4
    gram = Q.T @ Q
    assert np.allclose(gram, np.diag(np.diag(gram)), atol=1e-12)
    assert np.linalg.matrix_rank(Q) == 3

    # (b) Identidade do paralelogramo em l2 para vetores aleatorios
    rng = np.random.default_rng(123)
    for _ in range(50):
        u = rng.normal(size=5)
        v = rng.normal(size=5)
        lhs = np.linalg.norm(u + v, ord=2) ** 2 + np.linalg.norm(u - v, ord=2) ** 2
        rhs = 2.0 * (np.linalg.norm(u, ord=2) ** 2 + np.linalg.norm(v, ord=2) ** 2)
        assert np.isclose(lhs, rhs, atol=1e-10)

    # Contraexemplo em l1
    e1 = np.array([1.0, 0.0])
    e2 = np.array([0.0, 1.0])
    lhs_l1 = np.linalg.norm(e1 + e2, ord=1) ** 2 + np.linalg.norm(e1 - e2, ord=1) ** 2
    rhs_l1 = 2.0 * (np.linalg.norm(e1, ord=1) ** 2 + np.linalg.norm(e2, ord=1) ** 2)
    assert np.isclose(lhs_l1, 8.0, atol=1e-12)
    assert np.isclose(rhs_l1, 4.0, atol=1e-12)
    assert not np.isclose(lhs_l1, rhs_l1)


def main() -> None:
    verify_pitfall_and_checkpoint_1()
    verify_worked_example_1()
    verify_worked_example_2()
    verify_checkpoint_2()
    verify_codewalk()
    verify_exercise_1()
    verify_exercise_2()
    verify_exercise_3()
    verify_exercise_4()
    verify_exercise_5()
    print("OK: todos os calculos e verificacoes do cap01 passaram com sucesso.")


if __name__ == "__main__":
    main()
