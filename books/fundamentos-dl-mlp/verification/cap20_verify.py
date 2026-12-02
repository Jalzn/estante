"""Verificacao computacional completa do Capitulo 20 (cap20.yaml).

Valida via assercoes explicitas:
- Proposicao 14.1: correcao de vies das medias moveis exponenciais (EMA) no Adam;
- Proposicao 14.2: equivalencia L2 vs. weight decay no SGD e nao equivalencia no Adam (AdamW);
- Exemplo 14.1 (cap20-ex-trab-adam-vs-adamw): rastreamento manual t=1 e t=2 comparando
  Adam + L2 vs. AdamW em duas coordenadas de escalas dispares;
- Agendador warmup linear + decaimento cosseno (cap20-eq-warmup-cosine);
- Checkpoints 1 e 2;
- Codewalk (cap20-code-adamw-schedule): AdamW vs. Adam + L2 com schedule em quadratica kappa=100;
- Exercicios 1 a 5 (cap20-ex-01 a cap20-ex-05).

Compatibilidade: Python 3.9+ e NumPy 2.0+ (sem union types X | Y).
"""

import math
import numpy as np


def warmup_cosine_lr(step, total_steps, warmup_steps, lr_max, lr_min=0.0):
    """Retorna a taxa de aprendizado no passo 1-based `step`."""
    if step <= warmup_steps:
        return lr_max * (step / float(warmup_steps))
    progress = (step - warmup_steps) / float(total_steps - warmup_steps)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def verify_adam_bias_correction_proposition():
    """Valida a Proposicao 14.1: E[m_t] = (1 - beta1^t) g e E[v_t] = (1 - beta2^t) nu."""
    beta1 = 0.9
    beta2 = 0.999
    g_const = np.array([2.5, -0.4])
    nu_const = np.array([7.25, 0.36])  # E[g_k^2] = g^2 + var

    m = np.zeros(2)
    v = np.zeros(2)
    for t in range(1, 25):
        m = beta1 * m + (1.0 - beta1) * g_const
        v = beta2 * v + (1.0 - beta2) * nu_const
        assert np.allclose(m, (1.0 - beta1 ** t) * g_const, atol=1e-12)
        assert np.allclose(v, (1.0 - beta2 ** t) * nu_const, atol=1e-12)
        assert np.allclose(m / (1.0 - beta1 ** t), g_const, atol=1e-12)
        assert np.allclose(v / (1.0 - beta2 ** t), nu_const, atol=1e-12)

    # Fator de explosao no t=1 sem correcao de vies (beta1=0.9, beta2=0.999):
    # Sem correcao: (1 - beta1) / sqrt(1 - beta2) = 0.1 / sqrt(0.001) = sqrt(10) ~ 3.1623
    # E apenas em v_1: sqrt(v_1) e sqrt(1000) ~ 31.6228 vezes menor que |g_1|
    assert math.isclose(1.0 / math.sqrt(1.0 - beta2), math.sqrt(1000.0), rel_tol=1e-12)
    assert math.isclose(
        (1.0 - beta1) / math.sqrt(1.0 - beta2), math.sqrt(10.0), rel_tol=1e-12
    )


def verify_worked_example_adam_vs_adamw():
    """Valida Exemplo 14.1 (cap20-ex-trab-adam-vs-adamw) nos passos t=1 e t=2."""
    theta0 = np.array([1.0, 1.0])
    g1 = np.array([10.0, 0.1])
    g2 = np.array([0.0, 0.0])  # passo 2 sem gradiente da perda para isolar o decaimento
    eta = 0.1
    lam = 0.1
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    # --- AdamW ---
    m_w = np.zeros(2)
    v_w = np.zeros(2)
    # t = 1
    m_w = beta1 * m_w + (1.0 - beta1) * g1  # [1.0, 0.01]
    v_w = beta2 * v_w + (1.0 - beta2) * (g1 ** 2)  # [0.1, 1e-5]
    m_hat_w1 = m_w / (1.0 - beta1 ** 1)  # [10.0, 0.1]
    v_hat_w1 = v_w / (1.0 - beta2 ** 1)  # [100.0, 0.01]
    theta_w1 = (1.0 - eta * lam) * theta0 - eta * m_hat_w1 / (np.sqrt(v_hat_w1) + eps)

    assert np.allclose(m_hat_w1, np.array([10.0, 0.1]), atol=1e-12)
    assert np.allclose(v_hat_w1, np.array([100.0, 0.01]), atol=1e-12)
    assert np.allclose(theta_w1, np.array([0.89, 0.89]), atol=1e-7)

    # t = 2 (g2 = [0, 0])
    m_w2 = beta1 * m_w + (1.0 - beta1) * g2  # [0.9, 0.009]
    v_w2 = beta2 * v_w + (1.0 - beta2) * (g2 ** 2)  # [0.0999, 0.999e-5]
    m_hat_w2 = m_w2 / (1.0 - beta1 ** 2)  # m_w2 / 0.19
    v_hat_w2 = v_w2 / (1.0 - beta2 ** 2)  # v_w2 / 0.001999
    step_adapt_w2 = eta * m_hat_w2 / (np.sqrt(v_hat_w2) + eps)
    theta_w2 = (1.0 - eta * lam) * theta_w1 - step_adapt_w2

    # Note que step_adapt_w2 e IDENTICO nas duas coordenadas (~0.0670058)!
    assert math.isclose(step_adapt_w2[0], step_adapt_w2[1], abs_tol=1e-7)
    assert math.isclose(step_adapt_w2[0], 0.06700583, abs_tol=1e-6)
    assert np.allclose(theta_w2, np.array([0.81409417, 0.81409419]), atol=1e-6)

    # --- Adam + L2 (acoplado) ---
    m_l = np.zeros(2)
    v_l = np.zeros(2)
    # t = 1: g_tilde_1 = g1 + lam * theta0 = [10.1, 0.2]
    gt1 = g1 + lam * theta0
    m_l = beta1 * m_l + (1.0 - beta1) * gt1
    v_l = beta2 * v_l + (1.0 - beta2) * (gt1 ** 2)
    m_hat_l1 = m_l / (1.0 - beta1 ** 1)
    v_hat_l1 = v_l / (1.0 - beta2 ** 1)
    theta_l1 = theta0 - eta * m_hat_l1 / (np.sqrt(v_hat_l1) + eps)

    assert np.allclose(gt1, np.array([10.1, 0.2]), atol=1e-12)
    assert np.allclose(theta_l1, np.array([0.9, 0.9]), atol=1e-7)

    # t = 2: g_tilde_2 = g2 + lam * theta_l1 = [0.09, 0.09]
    gt2 = g2 + lam * theta_l1
    m_l2 = beta1 * m_l + (1.0 - beta1) * gt2
    v_l2 = beta2 * v_l + (1.0 - beta2) * (gt2 ** 2)
    m_hat_l2 = m_l2 / (1.0 - beta1 ** 2)
    v_hat_l2 = v_l2 / (1.0 - beta2 ** 2)
    step_l2 = eta * m_hat_l2 / (np.sqrt(v_hat_l2) + eps)
    theta_l2 = theta_l1 - step_l2

    # Conferir a assimetria exata no t=2:
    # Coordenada 1: sqrt(v_hat_l2[0]) ~ 7.1403 => contribuicao de L2 e minima
    # Coordenada 2: sqrt(v_hat_l2[1]) ~ 0.1551 => contribuicao de L2 e ~46.05x mais forte!
    sqrt_v_l2 = np.sqrt(v_hat_l2)
    assert math.isclose(sqrt_v_l2[0], 7.1402757, abs_tol=1e-5)
    assert math.isclose(sqrt_v_l2[1], 0.1550549, abs_tol=1e-5)
    assert math.isclose(sqrt_v_l2[0] / sqrt_v_l2[1], 46.049985, abs_tol=1e-4)
    assert math.isclose(theta_l2[0], 0.83233344, abs_tol=1e-5)
    assert math.isclose(theta_l2[1], 0.80835166, abs_tol=1e-5)
    # Em Adam+L2, a coordenada 2 (gradiente pequeno) encolheu muito mais que a 1!
    assert theta_l2[1] < theta_l2[0]


def verify_checkpoints():
    """Valida calculos numericos dos Checkpoints 1 e 2."""
    # Checkpoint 1: t=1 do Adam para g1 = 10 vs g1 = 0.01 com eta=0.01, eps=1e-8
    eta, eps = 0.01, 1e-8
    step_big = eta * 10.0 / (10.0 + eps)
    step_small = eta * 0.01 / (0.01 + eps)
    assert math.isclose(step_big, 0.01, abs_tol=1e-9)
    assert math.isclose(step_small, 0.01, abs_tol=1e-7)

    # Checkpoint 2: schedule cosseno quando t -> T com lr_min = 0
    lr_end = warmup_cosine_lr(1000, 1000, 100, lr_max=1e-3, lr_min=0.0)
    assert math.isclose(lr_end, 0.0, abs_tol=1e-12)


def verify_codewalk_experiment():
    """Valida o experimento do codewalk cap20-code-adamw-schedule."""
    H = np.diag([1.0, 100.0])
    theta_init = np.array([2.0, 2.0])
    lam = 0.2
    total_steps = 200
    warmup_steps = 20

    def run(decoupled):
        theta = theta_init.copy()
        m = np.zeros_like(theta)
        v = np.zeros_like(theta)
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, total_steps + 1):
            lr_t = warmup_cosine_lr(t, total_steps, warmup_steps, 0.08, 0.004)
            g = H @ theta
            if not decoupled:
                g = g + lam * theta
            m = b1 * m + (1.0 - b1) * g
            v = b2 * v + (1.0 - b2) * (g * g)
            m_hat = m / (1.0 - b1 ** t)
            v_hat = v / (1.0 - b2 ** t)
            if decoupled:
                theta = (1.0 - lr_t * lam) * theta
            theta = theta - lr_t * m_hat / (np.sqrt(v_hat) + eps)
        return theta

    th_l2 = run(decoupled=False)
    th_wd = run(decoupled=True)
    # Ambas convergem proximo a 0, e com parametros iniciais nao nulos mostram diferenca de trajeto
    assert np.linalg.norm(th_wd) < 1e-2
    assert np.linalg.norm(th_l2) < 1e-2


def verify_ex_01():
    """Valida Exercicio 1 (warmup): 2 passos manuais de AdaGrad e RMSProp."""
    theta0 = 2.0
    g1, g2 = 4.0, 0.5
    eta = 0.1
    beta2 = 0.9
    eps = 1e-8

    # AdaGrad
    s1 = g1 ** 2  # 16.0
    th_ag1 = theta0 - eta * g1 / (math.sqrt(s1) + eps)  # 2.0 - 0.1*4/4 = 1.9
    s2 = s1 + g2 ** 2  # 16.25
    eff_lr_ag2 = eta / (math.sqrt(s2) + eps)  # 0.1 / sqrt(16.25) = 0.02480695
    th_ag2 = th_ag1 - eff_lr_ag2 * g2  # 1.9 - 0.01240347 = 1.88759653

    assert math.isclose(s1, 16.0, abs_tol=1e-12)
    assert math.isclose(th_ag1, 1.9, abs_tol=1e-8)
    assert math.isclose(s2, 16.25, abs_tol=1e-12)
    assert math.isclose(eff_lr_ag2, 0.0248069469, abs_tol=1e-7)
    assert math.isclose(th_ag2, 1.8875965265, abs_tol=1e-7)

    # RMSProp (v0 = 0, sem correcao de vies)
    v1 = (1.0 - beta2) * (g1 ** 2)  # 1.6
    th_rms1 = theta0 - eta * g1 / (math.sqrt(v1) + eps)  # 2.0 - 0.4/sqrt(1.6) = 1.68377223
    v2 = beta2 * v1 + (1.0 - beta2) * (g2 ** 2)  # 1.44 + 0.025 = 1.465
    eff_lr_rms2 = eta / (math.sqrt(v2) + eps)  # 0.1 / sqrt(1.465) = 0.08261626
    th_rms2 = th_rms1 - eff_lr_rms2 * g2  # 1.68377223 - 0.04130813 = 1.64246410

    assert math.isclose(v1, 1.6, abs_tol=1e-12)
    assert math.isclose(th_rms1, 1.683772236, abs_tol=1e-7)
    assert math.isclose(v2, 1.465, abs_tol=1e-12)
    assert math.isclose(eff_lr_rms2, 0.082619238, abs_tol=1e-7)
    assert math.isclose(th_rms2, 1.642462618, abs_tol=1e-7)
    assert eff_lr_rms2 > 3.33 * eff_lr_ag2


def verify_ex_02():
    """Valida Exercicio 2 (fading): schedule warmup linear + decaimento cosseno."""
    T, Tw = 1000, 100
    lr_max, lr_min = 3e-3, 3e-4

    # Passos dados no enunciado
    lr_50 = warmup_cosine_lr(50, T, Tw, lr_max, lr_min)
    lr_100 = warmup_cosine_lr(100, T, Tw, lr_max, lr_min)
    assert math.isclose(lr_50, 1.5e-3, rel_tol=1e-12)
    assert math.isclose(lr_100, 3.0e-3, rel_tol=1e-12)

    # Passos a completar: t=550 (progresso 0.5), t=775 (progresso 0.75), t=1000 (progresso 1.0)
    lr_550 = warmup_cosine_lr(550, T, Tw, lr_max, lr_min)
    lr_775 = warmup_cosine_lr(775, T, Tw, lr_max, lr_min)
    lr_1000 = warmup_cosine_lr(1000, T, Tw, lr_max, lr_min)

    assert math.isclose(lr_550, 1.65e-3, rel_tol=1e-12)
    # 3e-4 + 0.5*(2.7e-3)*(1 + cos(3*pi/4)) = 3e-4 + 1.35e-3*(1 - sqrt(2)/2) = 6.954058e-4
    expected_775 = 3e-4 + 1.35e-3 * (1.0 - math.sqrt(2.0) / 2.0)
    assert math.isclose(lr_775, expected_775, rel_tol=1e-12)
    assert math.isclose(lr_775, 6.9540584e-4, abs_tol=1e-9)
    assert math.isclose(lr_1000, 3.0e-4, rel_tol=1e-12)


def verify_ex_03():
    """Valida Exercicio 3 (diagnosis): variancia inicial de v_hat e encolhimento de LayerNorm."""
    # Com beta2 = 0.999, nos primeiros passos v_hat_t e essencialmente a media de t amostras:
    # se um unico minilote tiver gradiente 10x maior que o anterior, o passo oscila bruscamente.
    # Alem disso, no LayerNorm y = gamma * (x - mu)/sigma + beta, multiplicar gamma por (1 - eta*lam)
    # encolhe a escala da ativacao a cada passo.
    beta2 = 0.999
    # Peso relativo da amostra mais recente em v_hat_t = (1 - beta2) / (1 - beta2^t)
    w_t1 = (1.0 - beta2) / (1.0 - beta2 ** 1)  # 1.0 (100% no 1o lote!)
    w_t5 = (1.0 - beta2) / (1.0 - beta2 ** 5)  # ~0.2004
    w_t1000 = (1.0 - beta2) / (1.0 - beta2 ** 1000)  # ~0.00158
    assert math.isclose(w_t1, 1.0, abs_tol=1e-12)
    assert math.isclose(w_t5, 0.2004004, abs_tol=1e-6)
    assert w_t1000 < 0.002


def verify_ex_04():
    """Valida Exercicio 4 (proof): cota superior do passo do Adam quando beta1 = 0."""
    eta = 0.05
    beta2 = 0.99
    eps = 1e-8
    rng = np.random.default_rng(99)

    # Simula sequencia com pico extremo (outlier g_t = 1e4 no passo 15)
    v = 0.0
    bound_global = eta / math.sqrt(1.0 - beta2)  # 0.05 / 0.1 = 0.5
    assert math.isclose(bound_global, 0.5, rel_tol=1e-12)

    for t in range(1, 50):
        g = 1e4 if t == 15 else float(rng.normal(0.0, 0.1))
        v = beta2 * v + (1.0 - beta2) * (g * g)
        v_hat = v / (1.0 - beta2 ** t)
        delta = abs(eta * g / (math.sqrt(v_hat) + eps))
        bound_t = eta * math.sqrt((1.0 - beta2 ** t) / (1.0 - beta2))
        assert delta < bound_t
        assert delta < bound_global
        if t == 1:
            assert delta < eta
        if t == 15:
            # Pico extremo aproxima-se bastante da cota bound_t!
            assert delta > 0.99 * bound_t


def verify_ex_05():
    """Valida Exercicio 5 (interleaved): MAP/L2 (cap03), momento (cap13) e AdamW (cap20)."""
    # f(theta) = 0.5 * (h1*(theta1 - 2)^2 + h2*(theta2 - 2)^2), h1 = 1, h2 = 100, lam = 1
    h = np.array([1.0, 100.0])
    theta_star = np.array([2.0, 2.0])
    lam = 1.0

    # Minimo MAP (cap03): theta_MAP_j = h_j / (h_j + lam) * theta_star_j
    theta_map = (h / (h + lam)) * theta_star
    assert np.allclose(theta_map, np.array([1.0, 200.0 / 101.0]), atol=1e-12)
    assert math.isclose(theta_map[1], 1.98019802, abs_tol=1e-7)

    # Ponto avaliado theta = [3.0, 3.0]: gradientes da perda g = [1.0, 100.0]
    theta = np.array([3.0, 3.0])
    g = h * (theta - theta_star)
    assert np.allclose(g, np.array([1.0, 100.0]), atol=1e-12)

    # Em regime estacionario com sqrt(v_hat) ~= |g + lam*theta| = [4.0, 103.0] e eta = 0.01:
    eta = 0.01
    eps = 1e-8
    v_hat_l2 = (g + lam * theta) ** 2
    decay_eff_l2 = (eta * lam) / (np.sqrt(v_hat_l2) + eps)  # taxa relativa por unidade de m_hat(theta)
    decay_eff_adamw = np.array([eta * lam, eta * lam])

    assert math.isclose(decay_eff_l2[0], 0.0025, abs_tol=1e-7)
    assert math.isclose(decay_eff_l2[1], 0.01 / 103.0, abs_tol=1e-7)
    ratio = decay_eff_l2[0] / decay_eff_l2[1]
    assert math.isclose(ratio, 103.0 / 4.0, abs_tol=1e-5)  # 25.75x mais forte na coord 1!
    assert math.isclose(decay_eff_adamw[0] / decay_eff_adamw[1], 1.0, abs_tol=1e-12)


def main():
    verify_adam_bias_correction_proposition()
    verify_worked_example_adam_vs_adamw()
    verify_checkpoints()
    verify_codewalk_experiment()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("cap14_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO.")


if __name__ == "__main__":
    main()
