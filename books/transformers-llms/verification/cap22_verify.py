#!/usr/bin/env python3
"""Verificação computacional completa do Capítulo 22 (Bradley-Terry e RLHF variacional).

Valida 100% dos cálculos numéricos de:
- Exemplo trabalhado 22.1 (modelo Bradley-Terry, perda NLL do Reward Model e invariância)
- Exemplo trabalhado 22.2 (política ótima fechada pi*, Z(x), KL e J(pi*) para beta=1.0 e 0.2)
- Bloco codewalk executável em NumPy (otimalidade global de pi* + simulação de reward hacking)
- Exercícios 22.1 a 22.5
"""

import math
from typing import Tuple

import numpy as np


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    mask = p > 0.0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def rlhf_closed_form(
    pi_ref: np.ndarray, rewards: np.ndarray, beta: float
) -> Tuple[np.ndarray, float, float, float, float]:
    """Retorna (pi_star, Z, expected_r, kl, objective)."""
    log_unnorm = np.log(pi_ref) + rewards / beta
    m = float(np.max(log_unnorm))
    log_z = m + math.log(float(np.sum(np.exp(log_unnorm - m))))
    z = math.exp(log_z)
    pi_star = np.exp(log_unnorm - log_z)
    exp_r = float(np.sum(pi_star * rewards))
    kl = kl_divergence(pi_star, pi_ref)
    obj = exp_r - beta * kl
    assert math.isclose(obj, beta * log_z, abs_tol=1e-10)
    return pi_star, z, exp_r, kl, obj


# ---------------------------------------------------------------------------
# Exemplos trabalhados
# ---------------------------------------------------------------------------

def test_worked_example_bt_rm() -> None:
    """Exemplo trabalhado 22.1: Bradley-Terry, NLL, gradiente e invariância a translação."""
    r1, r2, r3 = 2.1, 0.7, -0.9

    # Par 1: y1 > y2 (margem 1.4)
    delta_12 = r1 - r2
    p_12 = sigmoid(delta_12)
    nll_12 = -math.log(p_12)
    grad_rw_12 = -(1.0 - p_12)  # dL/dr(y_w) = -(1 - sigma(delta)) = -sigma(-delta)

    # Par 2: y2 > y3 (margem 1.6)
    delta_23 = r2 - r3
    p_23 = sigmoid(delta_23)
    nll_23 = -math.log(p_23)

    # Invariância sob translação c(x) = +10.0
    c = 10.0
    p_12_shift = sigmoid((r1 + c) - (r2 + c))
    assert math.isclose(p_12, p_12_shift, abs_tol=1e-15)

    # Passo faded: se o modelo erra a ordem (y_w = y3 com r=-0.9, y_l = y2 com r=0.7 -> margem -1.6)
    delta_err = r3 - r2  # -1.6
    p_err = sigmoid(delta_err)
    nll_err = -math.log(p_err)
    grad_err = -(1.0 - p_err)

    assert math.isclose(delta_12, 1.4, abs_tol=1e-12)
    assert math.isclose(p_12, 0.8021838885585817, abs_tol=1e-10)
    assert math.isclose(nll_12, 0.220417409918451, abs_tol=1e-10)
    assert math.isclose(grad_rw_12, -0.1978161114414183, abs_tol=1e-10)
    assert math.isclose(p_23, 0.8320183851339245, abs_tol=1e-10)
    assert math.isclose(nll_23, 0.18390074088833885, abs_tol=1e-10)
    assert math.isclose(p_err, 0.16798161486607552, abs_tol=1e-10)
    assert math.isclose(nll_err, 1.7839007408883387, abs_tol=1e-10)
    assert math.isclose(grad_err, -0.8320183851339245, abs_tol=1e-10)

    print(
        f"[OK] Ex 22.1 BT: P(y1>y2)={p_12:.4f}, NLL={nll_12:.4f}, grad={grad_rw_12:.4f} | "
        f"Errado (delta=-1.6): P={p_err:.4f}, NLL={nll_err:.4f}, grad={grad_err:.4f}"
    )


def test_worked_example_rlhf_closed_form() -> None:
    """Exemplo trabalhado 22.2: solução variacional fechada para beta=1.0 e beta=0.2."""
    pi_ref = np.array([0.40, 0.30, 0.20, 0.10], dtype=np.float64)
    rewards = np.array([0.5, 1.5, 2.5, -0.5], dtype=np.float64)

    pi1, z1, er1, kl1, obj1 = rlhf_closed_form(pi_ref, rewards, beta=1.0)
    pi02, z02, er02, kl02, obj02 = rlhf_closed_form(pi_ref, rewards, beta=0.2)

    er_ref = float(np.sum(pi_ref * rewards))  # 0.2 + 0.45 + 0.5 - 0.05 = 1.10
    assert math.isclose(er_ref, 1.10, abs_tol=1e-12)

    # beta = 1.0
    assert math.isclose(z1, 4.5011470875, abs_tol=1e-7)
    assert np.allclose(pi1, [0.14651565, 0.29870313, 0.54130619, 0.01347502], atol=1e-6)
    assert math.isclose(er1, 1.8678404904, abs_tol=1e-7)
    assert math.isclose(kl1, 0.3635082178, abs_tol=1e-7)
    assert math.isclose(obj1, 1.5043322726, abs_tol=1e-7)

    # beta = 0.2 (passo faded)
    assert math.isclose(z02, 54214.7512345959, abs_tol=1e-4)
    assert np.allclose(pi02, [8.9883e-05, 1.0005e-02, 9.8991e-01, 1.5141e-07], atol=1e-4)
    assert math.isclose(er02, 2.4898148874, abs_tol=1e-6)
    assert math.isclose(kl02, 1.5483661237, abs_tol=1e-6)
    assert math.isclose(obj02, 2.1801416627, abs_tol=1e-6)

    print(
        f"[OK] Ex 22.2 RLHF: E_ref[r]={er_ref:.2f} | "
        f"beta=1.0: Z={z1:.4f}, pi*={np.round(pi1, 4)}, E[r]={er1:.4f}, KL={kl1:.4f}, J={obj1:.4f} | "
        f"beta=0.2: pi*={np.round(pi02, 4)}, E[r]={er02:.4f}, KL={kl02:.4f}, J={obj02:.4f}"
    )


def test_codewalk_rlhf_and_goodhart() -> None:
    """Valida exatamente o codewalk executável em NumPy do Capítulo 22."""
    rng = np.random.default_rng(42)
    n_actions = 20

    # Política de referência realista (concentrada nas primeiras respostas, cauda nas últimas)
    logits_ref = np.linspace(2.2, -2.5, n_actions)
    pi_ref = np.exp(logits_ref - np.max(logits_ref))
    pi_ref /= pi_ref.sum()

    # Recompensa verdadeira r* vs. recompensa proxy r_phi (com erro de superotimização na cauda)
    r_true = np.array([
        0.4, 0.8, 1.3, 1.8, 2.1, 1.9, 1.4, 0.9, 0.3, -0.1,
        -0.4, -0.6, -0.8, -1.0, -1.2, -1.5, -1.8, -2.0, -2.2, -2.5,
    ], dtype=np.float64)
    # Na cauda (respostas de baixa prob em pi_ref), o proxy erra positivamente (reward hacking!)
    proxy_bias = np.zeros(n_actions, dtype=np.float64)
    proxy_bias[-4:] = np.array([3.6, 4.4, 5.1, 5.8])
    r_proxy = r_true + proxy_bias

    # (1) Verificação de otimalidade global de pi* em beta = 0.5
    beta = 0.5
    pi_star, z_val, _, _, j_star = rlhf_closed_form(pi_ref, r_proxy, beta)
    assert math.isclose(j_star, beta * math.log(z_val), abs_tol=1e-10)

    # 5000 políticas aleatórias no simplex devem obter estritamente J(pi) < J(pi*)
    random_pis = rng.dirichlet(np.ones(n_actions), size=5000)
    # Adiciona também perturbações locais bem próximas de pi*
    local_pis = np.clip(pi_star + rng.normal(0.0, 0.01, size=(1000, n_actions)), 1e-12, None)
    local_pis /= local_pis.sum(axis=1, keepdims=True)
    candidates = np.vstack([random_pis, local_pis])
    objs = np.sum(candidates * r_proxy[None, :], axis=1) - beta * np.sum(
        candidates * np.log(candidates / pi_ref[None, :]), axis=1
    )
    max_other = float(np.max(objs))
    assert max_other < j_star - 1e-6

    # (2) Varredura de beta demonstrando Lei de Goodhart / reward hacking
    betas = [5.0, 2.0, 1.0, 0.5, 0.25, 0.12, 0.05]
    proxy_vals = []
    true_vals = []
    kl_vals = []
    for b in betas:
        pi_b, _, er_proxy, kl_b, _ = rlhf_closed_form(pi_ref, r_proxy, b)
        er_true = float(np.sum(pi_b * r_true))
        proxy_vals.append(er_proxy)
        true_vals.append(er_true)
        kl_vals.append(kl_b)

    # Proxy e KL crescem estritamente à medida que beta diminui
    assert all(proxy_vals[i] < proxy_vals[i + 1] for i in range(len(betas) - 1))
    assert all(kl_vals[i] < kl_vals[i + 1] for i in range(len(betas) - 1))
    # Recompensa verdadeira sobe inicialmente (de beta=5 para um ótimo intermediário) e depois desaba em beta=0.05!
    best_idx = int(np.argmax(true_vals))
    assert 0 < best_idx < len(betas) - 1
    assert true_vals[best_idx] > true_vals[0]
    assert true_vals[-1] < true_vals[0]

    print(
        f"[OK] Codewalk 22: J(pi*)={j_star:.6f} > max(6000 outras)={max_other:.6f} | "
        f"Goodhart: beta={betas[0]} -> r_true={true_vals[0]:.3f}, "
        f"pico em beta={betas[best_idx]} -> r_true={true_vals[best_idx]:.3f} (KL={kl_vals[best_idx]:.3f}), "
        f"colapso em beta={betas[-1]} -> r_proxy={proxy_vals[-1]:.3f}, r_true={true_vals[-1]:.3f}!"
    )


# ---------------------------------------------------------------------------
# Exercícios 22.1 a 22.5
# ---------------------------------------------------------------------------

def test_ex_22_1() -> None:
    """Ex 22.1 (warmup): Bradley-Terry, perda NLL e gradiente em dois pares."""
    # Par A: r_w = 1.8, r_l = 0.3 (delta = +1.5)
    # Par B: r_w = -0.2, r_l = 0.8 (delta = -1.0)
    p_a = sigmoid(1.5)
    l_a = -math.log(p_a)
    g_a = -(1.0 - p_a)

    p_b = sigmoid(-1.0)
    l_b = -math.log(p_b)
    g_b = -(1.0 - p_b)

    l_mean = 0.5 * (l_a + l_b)
    ratio_grad = abs(g_b) / abs(g_a)

    assert math.isclose(p_a, 0.8175744761936437, abs_tol=1e-10)
    assert math.isclose(l_a, 0.2014132779827524, abs_tol=1e-10)
    assert math.isclose(g_a, -0.18242552380635635, abs_tol=1e-10)
    assert math.isclose(p_b, 0.2689414213699951, abs_tol=1e-10)
    assert math.isclose(l_b, 1.3132616875182228, abs_tol=1e-10)
    assert math.isclose(g_b, -0.7310585786300049, abs_tol=1e-10)
    assert math.isclose(l_mean, 0.7573374827504876, abs_tol=1e-10)
    assert math.isclose(ratio_grad, 4.0074358202529785, abs_tol=1e-8)
    print(
        f"[OK] Ex 22.1: L_A={l_a:.4f} (g={g_a:.4f}), L_B={l_b:.4f} (g={g_b:.4f}), "
        f"L_med={l_mean:.4f}, |g_B|/|g_A|={ratio_grad:.2f}x"
    )


def test_ex_22_2() -> None:
    """Ex 22.2 (fading): RLHF fechado em 3 respostas com beta=0.5."""
    pi_ref = np.array([0.50, 0.30, 0.20], dtype=np.float64)
    rewards = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    beta = 0.5
    pi_star, z_val, er, kl, obj = rlhf_closed_form(pi_ref, rewards, beta)

    # e^0 = 1, e^2 = 7.3890560989, e^4 = 54.5981500331
    # Z = 0.5*1 + 0.3*e^2 + 0.2*e^4 = 0.5 + 2.21671683 + 10.91963001 = 13.63634684
    assert math.isclose(z_val, 13.6363468363, abs_tol=1e-7)
    assert np.allclose(pi_star, [0.03666671, 0.16255943, 0.80077385], atol=1e-6)
    assert math.isclose(er, 1.7641071419, abs_tol=1e-7)
    assert math.isclose(kl, 0.9154754944, abs_tol=1e-7)
    assert math.isclose(obj, 1.3063693946, abs_tol=1e-7)
    assert math.isclose(beta * math.log(z_val), obj, abs_tol=1e-12)
    print(
        f"[OK] Ex 22.2: Z={z_val:.4f}, pi*={np.round(pi_star, 4)}, "
        f"E[r]={er:.4f}, KL={kl:.4f}, J={obj:.4f}"
    )


def test_ex_22_3() -> None:
    """Ex 22.3 (application): análise quantitativa de reward hacking r*(d) = 1.6d - 0.20 d^2."""
    # d = sqrt(D_KL) >= 0; r_proxy(d) = 2.0 * d; r_true(d) = 1.6 * d - 0.20 * d^2
    # Ótimo: dr*/dd = 1.6 - 0.40 d = 0 => d* = 4.0 => KL* = 16.0 nats
    d_star = 1.6 / 0.40
    kl_star = d_star ** 2
    r_true_max = 1.6 * d_star - 0.20 * (d_star ** 2)
    r_proxy_at_star = 2.0 * d_star

    # Ponto de colapso (r* volta a 0): d_zero = 1.6 / 0.20 = 8.0 => KL = 64.0 nats
    d_zero = 1.6 / 0.20
    kl_zero = d_zero ** 2
    r_proxy_at_zero = 2.0 * d_zero

    # Maximizando J_proxy(d) = 2.0 d - beta d^2 => d_opt(beta) = 2.0 / (2 beta) = 1 / beta
    # Para que o otimizador pare exatamente em d_opt(beta) = d* = 4.0: beta* = 1 / 4.0 = 0.25!
    beta_star = 1.0 / d_star

    assert math.isclose(d_star, 4.0, abs_tol=1e-12)
    assert math.isclose(kl_star, 16.0, abs_tol=1e-12)
    assert math.isclose(r_true_max, 3.2, abs_tol=1e-12)
    assert math.isclose(r_proxy_at_star, 8.0, abs_tol=1e-12)
    assert math.isclose(d_zero, 8.0, abs_tol=1e-12)
    assert math.isclose(kl_zero, 64.0, abs_tol=1e-12)
    assert math.isclose(r_proxy_at_zero, 16.0, abs_tol=1e-12)
    assert math.isclose(beta_star, 0.25, abs_tol=1e-12)
    print(
        f"[OK] Ex 22.3 Goodhart: d*={d_star:.1f} (KL*={kl_star:.1f}), r*_max={r_true_max:.2f}, "
        f"d_zero={d_zero:.1f} (KL={kl_zero:.1f}), beta*={beta_star:.2f}"
    )


def test_ex_22_4() -> None:
    """Ex 22.4 (proof): verificação das derivadas d/dbeta [beta log Z] e d/dbeta E[r]."""
    pi_ref = np.array([0.35, 0.25, 0.25, 0.15], dtype=np.float64)
    rewards = np.array([-0.5, 0.8, 1.7, 2.4], dtype=np.float64)
    beta = 0.8
    h = 1e-6

    pi_b, _, er_b, kl_b, obj_b = rlhf_closed_form(pi_ref, rewards, beta)
    var_r = float(np.sum(pi_b * (rewards - er_b) ** 2))

    _, _, er_p, _, obj_p = rlhf_closed_form(pi_ref, rewards, beta + h)
    _, _, er_m, _, obj_m = rlhf_closed_form(pi_ref, rewards, beta - h)

    d_obj_num = (obj_p - obj_m) / (2.0 * h)
    d_er_num = (er_p - er_m) / (2.0 * h)

    assert math.isclose(d_obj_num, -kl_b, abs_tol=1e-7)
    assert math.isclose(d_er_num, -var_r / (beta ** 2), abs_tol=1e-7)
    print(
        f"[OK] Ex 22.4 Derivadas: dJ/dbeta={d_obj_num:.8f} vs -KL={-kl_b:.8f} | "
        f"dE[r]/dbeta={d_er_num:.8f} vs -Var/b^2={-var_r/(beta**2):.8f}"
    )


def test_ex_22_5() -> None:
    """Ex 22.5 (interleaved): equivalência pi_ref uniforme <-> temperatura tau=beta (Cap. 17) e RM com LoRA (Cap. 21)."""
    rewards = np.array([2.0, 1.0, 0.0], dtype=np.float64)
    pi_unif = np.full(3, 1.0 / 3.0, dtype=np.float64)
    beta = 0.5

    pi_star, _, _, kl_val, _ = rlhf_closed_form(pi_unif, rewards, beta)
    # Softmax com temperatura tau = beta
    logits_scaled = rewards / beta
    p_tau = np.exp(logits_scaled - np.max(logits_scaled))
    p_tau /= p_tau.sum()
    assert np.allclose(pi_star, p_tau, atol=1e-12)

    # Identidade D_KL(p_tau || Unif) = log(3) - H(p_tau) (em nats)
    h_nats = float(-np.sum(p_tau * np.log(p_tau)))
    assert math.isclose(kl_val, math.log(3.0) - h_nats, abs_tol=1e-12)

    # Memória RM sobre modelo-7B com LoRA (all_linear, r=16) + cabeça linear escalar (d = 4096)
    lora_params = 41_943_040
    rm_head_params = 4096  # vetor w_rm in R^4096 (sem bias)
    total_trainable = lora_params + rm_head_params
    head_share_pct = 100.0 * rm_head_params / total_trainable
    assert total_trainable == 41_947_136
    assert math.isclose(head_share_pct, 0.009764671418806758, abs_tol=1e-9)

    print(
        f"[OK] Ex 22.5: max|pi*-p_tau|=0, KL={kl_val:.4f} == log(3)-H={math.log(3)-h_nats:.4f} | "
        f"RM LoRA+head={total_trainable:,} params (cabeça={head_share_pct:.5f}%)"
    )


def main() -> None:
    test_worked_example_bt_rm()
    test_worked_example_rlhf_closed_form()
    test_codewalk_rlhf_and_goodhart()
    test_ex_22_1()
    test_ex_22_2()
    test_ex_22_3()
    test_ex_22_4()
    test_ex_22_5()
    print("\nTodos os testes do Capítulo 22 passaram com sucesso!")


if __name__ == "__main__":
    main()
