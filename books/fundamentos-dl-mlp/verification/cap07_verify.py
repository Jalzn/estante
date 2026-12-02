"""Verificacao computacional completa do Capitulo 07
(Probabilidade fundamental: variaveis aleatorias, esperanca e Bayes).

Executa assercoes sobre:
- Gancho e Exemplo 7.2 (triagem bayesiana de doenca rara + 2.o teste independente)
- Armadilha da densidade > 1 (Uniforme em [0, 0.25])
- Tabela das 4 distribuicoes (Bernoulli, Categorica, Uniforme, Gaussiana)
- Exemplo 7.1 (media e variancia da pre-ativacao de um neuronio linear)
- Checkpoint 1 (linearidade da esperanca sem independencia: Y = 1 - X)
- Checkpoint 2 (falacia da taxa-base no filtro de fraude)
- Trecho de codewalk executavel (cap07-code-prob-bayes)
- Exercicios 1 a 5
"""

import math
from typing import Tuple
import numpy as np


def verify_pitfall_density_gt_one() -> None:
    """Armadilha: densidade Uniforme(0, 0.25) vale 4 > 1, mas integra para 1."""
    a, b = 0.0, 0.25
    density = 1.0 / (b - a)
    assert math.isclose(density, 4.0, rel_tol=1e-12)
    area = density * (b - a)
    assert math.isclose(area, 1.0, rel_tol=1e-12)
    print(f"[OK] Armadilha densidade > 1: p(x) = {density:.2f} em [0, 0.25], integral = {area:.2f}")


def verify_worked_example_1() -> None:
    """Exemplo 7.1: Media e variancia da pre-ativacao de um neuronio linear (d=100)."""
    d = 100
    sigma_w2 = 1.0 / d
    sigma_x2 = 1.0
    bias = 2.0

    # Teorico: E[z] = b, Var(z) = d * sigma_w^2 * sigma_x^2
    mean_z = bias
    var_term = sigma_w2 * sigma_x2
    var_z = d * var_term
    var_z_unscaled = d * 1.0 * sigma_x2

    assert math.isclose(mean_z, 2.0, rel_tol=1e-12)
    assert math.isclose(var_term, 0.01, rel_tol=1e-12)
    assert math.isclose(var_z, 1.0, rel_tol=1e-12)
    assert math.isclose(var_z_unscaled, 100.0, rel_tol=1e-12)
    assert math.isclose(math.sqrt(var_z_unscaled), 10.0, rel_tol=1e-12)

    # Conferencia Monte Carlo
    rng = np.random.default_rng(701)
    n_sim = 100000
    w = rng.normal(0.0, math.sqrt(sigma_w2), size=(n_sim, d))
    x = rng.normal(0.0, math.sqrt(sigma_x2), size=(n_sim, d))
    z = np.sum(w * x, axis=1) + bias
    assert abs(float(np.mean(z)) - mean_z) < 0.02
    assert abs(float(np.var(z)) - var_z) < 0.03
    print(f"[OK] Exemplo 7.1: E[z]={mean_z:.2f}, Var(z)={var_z:.2f}, MC=({np.mean(z):.4f}, {np.var(z):.4f})")


def verify_checkpoint_linearity_without_indep() -> None:
    """Checkpoint 1: X ~ Bernoulli(0.5), Y = 1 - X."""
    p = 0.5
    e_x = p
    e_y = 1.0 - p
    var_x = p * (1.0 - p)
    var_y = var_x
    # X + Y = 1 sempre
    e_sum = 1.0
    var_sum = 0.0
    assert math.isclose(e_sum, e_x + e_y, rel_tol=1e-12)
    assert math.isclose(var_x, 0.25, rel_tol=1e-12)
    assert math.isclose(var_x + var_y, 0.50, rel_tol=1e-12)
    assert math.isclose(var_sum, 0.0, abs_tol=1e-12)
    print(f"[OK] Checkpoint 1: E[X+Y]={e_sum:.2f}, Var(X+Y)={var_sum:.2f} != Var(X)+Var(Y)={var_x+var_y:.2f}")


def verify_worked_example_2() -> None:
    """Exemplo 7.2: Atualizacao bayesiana em triagem de doenca rara (1 e 2 testes)."""
    prior = 0.01
    sens = 0.95  # P(+ | D)
    fpr = 0.05   # P(+ | D^c)

    evid_1 = sens * prior + fpr * (1.0 - prior)
    post_1 = (sens * prior) / evid_1

    assert math.isclose(evid_1, 0.059, rel_tol=1e-12)
    assert math.isclose(post_1, 19.0 / 118.0, rel_tol=1e-12)
    assert math.isclose(post_1, 0.16101694915254236, rel_tol=1e-12)

    # Segundo teste positivo condicionalmente independente
    evid_2 = sens * post_1 + fpr * (1.0 - post_1)
    post_2 = (sens * post_1) / evid_2
    post_2_direct = (sens ** 2 * prior) / (sens ** 2 * prior + fpr ** 2 * (1.0 - prior))

    assert math.isclose(post_2, post_2_direct, rel_tol=1e-12)
    assert math.isclose(post_2, 361.0 / 460.0, rel_tol=1e-12)
    assert math.isclose(post_2, 0.7847826086956522, rel_tol=1e-12)
    print(f"[OK] Exemplo 7.2: P(+ )={evid_1:.4f}, P(D|+)={post_1:.4f}, P(D|+,+)={post_2:.4f}")


def verify_checkpoint_base_rate_fallacy() -> None:
    """Checkpoint 2: Filtro de fraude (prevalencia 0.2%, sens 99%, fpr 1%)."""
    prior = 0.002
    sens = 0.99
    fpr = 0.01
    evid = sens * prior + fpr * (1.0 - prior)
    post = (sens * prior) / evid

    assert math.isclose(evid, 0.01196, rel_tol=1e-12)
    assert math.isclose(post, 198.0 / 1196.0, rel_tol=1e-12)
    assert math.isclose(post, 0.16555183946488294, rel_tol=1e-12)
    print(f"[OK] Checkpoint 2: P(Alerta)={evid:.5f}, P(Fraude|Alerta)={post:.4f}")


def verify_codewalk() -> None:
    """Valida a logica do codewalk cap07-code-prob-bayes."""
    def bayes_update_discrete(prior_vec: np.ndarray, likelihood_vec: np.ndarray) -> Tuple[np.ndarray, float]:
        unnorm = prior_vec * likelihood_vec
        evidence = float(np.sum(unnorm))
        return unnorm / evidence, evidence

    rng = np.random.default_rng(42)
    n_patients = 200000
    sick = rng.random(n_patients) < 0.01
    pos = np.where(sick, rng.random(n_patients) < 0.95, rng.random(n_patients) < 0.05)
    emp_post = float(np.mean(sick[pos]))

    post_exact, evid_exact = bayes_update_discrete(
        np.array([0.01, 0.99]),
        np.array([0.95, 0.05]),
    )
    assert math.isclose(evid_exact, 0.059, rel_tol=1e-12)
    assert math.isclose(float(post_exact[0]), 19.0 / 118.0, rel_tol=1e-12)
    assert abs(emp_post - float(post_exact[0])) < 0.01

    # Atualizacao sequencial de 2 testes positivos
    post_2, _ = bayes_update_discrete(post_exact, np.array([0.95, 0.05]))
    assert math.isclose(float(post_2[0]), 361.0 / 460.0, rel_tol=1e-12)
    print(f"[OK] Codewalk cap07: exato={post_exact[0]:.4f}, MC={emp_post:.4f}, 2o teste={post_2[0]:.4f}")


def verify_ex_01() -> None:
    """Exercicio 1: Categorica {0, 1, 2} e PDF triangular p(y) = 8y em [0, 0.5]."""
    vals = np.array([0.0, 1.0, 2.0])
    probs = np.array([0.2, 0.5, 0.3])
    mean_x = float(np.sum(vals * probs))
    ex2 = float(np.sum((vals ** 2) * probs))
    var_x = ex2 - mean_x ** 2

    assert math.isclose(mean_x, 1.1, rel_tol=1e-12)
    assert math.isclose(ex2, 1.7, rel_tol=1e-12)
    assert math.isclose(var_x, 0.49, rel_tol=1e-12)
    assert math.isclose(math.sqrt(var_x), 0.7, rel_tol=1e-12)

    # PDF p_Y(y) = 8y em [0, 0.5]
    # Integral_0^0.5 8y dy = [4 y^2]_0^0.5 = 1
    integral_total = 4.0 * (0.5 ** 2) - 4.0 * (0.0 ** 2)
    p_max = 8.0 * 0.5
    prob_ge_025 = 4.0 * (0.5 ** 2) - 4.0 * (0.25 ** 2)
    assert math.isclose(integral_total, 1.0, rel_tol=1e-12)
    assert math.isclose(p_max, 4.0, rel_tol=1e-12)
    assert math.isclose(prob_ge_025, 0.75, rel_tol=1e-12)
    print(f"[OK] Ex 01: E[X]={mean_x:.2f}, Var(X)={var_x:.2f}, p_max={p_max:.1f}, P(Y>=0.25)={prob_ge_025:.2f}")


def verify_ex_02() -> None:
    """Exercicio 2: Uniforme(-a, a) e escolha de a para manter Var(z) = 1."""
    d_in = 75
    # Var(W) = a^2 / 3 => d_in * a^2 / 3 = 1 => a = sqrt(3 / d_in)
    a = math.sqrt(3.0 / d_in)
    var_w = (a ** 2) / 3.0
    var_z = d_in * var_w
    assert math.isclose(a, 0.2, rel_tol=1e-12)
    assert math.isclose(var_w, 1.0 / 75.0, rel_tol=1e-12)
    assert math.isclose(var_z, 1.0, rel_tol=1e-12)
    print(f"[OK] Ex 02: d_in={d_in}, a={a:.4f}, Var(W)={var_w:.6f}, Var(z)={var_z:.2f}")


def verify_ex_03() -> None:
    """Exercicio 3: Tres moedas (0.5, 0.8, 1.0), 2 caras observadas e preditiva da 3a."""
    thetas = np.array([0.5, 0.8, 1.0])
    prior = np.array([1.0, 1.0, 1.0]) / 3.0
    lik_cc = thetas ** 2
    evid = float(np.sum(prior * lik_cc))
    post = (prior * lik_cc) / evid
    pred_c3 = float(np.sum(post * thetas))

    assert math.isclose(evid, 1.89 / 3.0, rel_tol=1e-12)
    assert math.isclose(evid, 0.63, rel_tol=1e-12)
    assert np.allclose(post, np.array([25.0, 64.0, 100.0]) / 189.0, atol=1e-12)
    assert math.isclose(pred_c3, 163.7 / 189.0, rel_tol=1e-12)
    assert math.isclose(pred_c3, 1637.0 / 1890.0, rel_tol=1e-12)
    print(f"[OK] Ex 03: evid={evid:.4f}, post={post.round(4)}, P(C3|C,C)={pred_c3:.4f}")


def verify_ex_04() -> None:
    """Exercicio 4: Var(X+Y) = Var(X)+Var(Y)+2Cov(X,Y) e maximo da variancia Bernoulli."""
    # Teste numerico com distribuicao conjunta nao independente
    rng = np.random.default_rng(704)
    x = rng.normal(1.0, 2.0, size=50000)
    y = 0.5 * x + rng.normal(0.0, 1.0, size=50000)
    lhs = float(np.var(x + y))
    cov_xy = float(np.mean((x - np.mean(x)) * (y - np.mean(y))))
    rhs = float(np.var(x) + np.var(y) + 2.0 * cov_xy)
    assert math.isclose(lhs, rhs, rel_tol=1e-12)

    # Bernoulli: p(1-p) maximizado em p = 0.5 com valor 0.25
    ps = np.linspace(0.0, 1.0, 1001)
    vars_b = ps * (1.0 - ps)
    idx_max = int(np.argmax(vars_b))
    assert math.isclose(float(ps[idx_max]), 0.5, abs_tol=1e-12)
    assert math.isclose(float(vars_b[idx_max]), 0.25, rel_tol=1e-12)
    print(f"[OK] Ex 04: identidade Var(X+Y) conferida (diff={abs(lhs-rhs):.2e}), max Var(Bern)={vars_b[idx_max]:.2f}")


def verify_ex_05() -> None:
    """Exercicio 5 (interleaved cap04): Moda e pontos de inflexao da Gaussiana."""
    mu = 2.0
    sigma = 0.5

    def pdf(x: float) -> float:
        return (1.0 / (math.sqrt(2.0 * math.pi) * sigma)) * math.exp(-0.5 * ((x - mu) / sigma) ** 2)

    def pdf_d1(x: float) -> float:
        return -((x - mu) / (sigma ** 2)) * pdf(x)

    def pdf_d2(x: float) -> float:
        return (((x - mu) ** 2 - sigma ** 2) / (sigma ** 4)) * pdf(x)

    assert math.isclose(pdf_d1(mu), 0.0, abs_tol=1e-15)
    assert pdf_d2(mu) < 0.0
    assert math.isclose(pdf_d2(mu - sigma), 0.0, abs_tol=1e-15)
    assert math.isclose(pdf_d2(mu + sigma), 0.0, abs_tol=1e-15)

    p_mode = pdf(mu)
    p_inflect = pdf(mu + sigma)
    assert math.isclose(p_mode, 1.0 / (math.sqrt(2.0 * math.pi) * 0.5), rel_tol=1e-12)
    assert math.isclose(p_mode, 0.7978845608028654, rel_tol=1e-12)
    assert math.isclose(p_inflect, p_mode * math.exp(-0.5), rel_tol=1e-12)
    assert math.isclose(p_inflect, 0.48394144903828673, rel_tol=1e-12)

    # Diferencas finitas centradas para conferir derivadas
    eps = 1e-6
    x_test = 2.3
    d1_num = (pdf(x_test + eps) - pdf(x_test - eps)) / (2.0 * eps)
    d2_num = (pdf(x_test + eps) - 2.0 * pdf(x_test) + pdf(x_test - eps)) / (eps ** 2)
    assert math.isclose(pdf_d1(x_test), d1_num, rel_tol=1e-6)
    assert math.isclose(pdf_d2(x_test), d2_num, rel_tol=1e-4)
    print(f"[OK] Ex 05: p(2)={p_mode:.4f}, p(2+-0.5)={p_inflect:.4f}, d2(inflexao)=0")


if __name__ == "__main__":
    verify_pitfall_density_gt_one()
    verify_worked_example_1()
    verify_checkpoint_linearity_without_indep()
    verify_worked_example_2()
    verify_checkpoint_base_rate_fallacy()
    verify_codewalk()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("Todas as verificacoes do Capitulo 07 passaram com sucesso.")
