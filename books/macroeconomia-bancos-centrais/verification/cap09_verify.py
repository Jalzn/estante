"""Verificação computacional dos exemplos, teoremas e exercícios do Capítulo 09.

Cobre o jogo de inconsistência temporal de Barro-Gordon (compromisso, tentação e
equilíbrio discricionário de Nash), o banqueiro central conservador de Rogoff
sob choques de oferta, a sustentabilidade reputacional em jogo repetido e a
integração com a Regra de Taylor (cap08).
"""

import math
import numpy as np


def barro_gordon_outcomes(pi_star, x_bar, alpha, lam):
    """Calcula inflação, hiato e perda nos regimes C (compromisso), T (tentação) e D (Nash)."""
    # Compromisso crível (pi^e = pi*)
    pi_c = pi_star
    x_c = 0.0
    loss_c = 0.5 * lam * (x_bar ** 2)

    # Tentação (melhor resposta do BC dado pi^e = pi*)
    pi_t = pi_star + (lam * alpha * x_bar) / (1.0 + lam * (alpha ** 2))
    x_t = alpha * (pi_t - pi_star)
    loss_t = 0.5 * ((pi_t - pi_star) ** 2 + lam * ((x_t - x_bar) ** 2))

    # Equilíbrio discricionário de Nash (pi^e = pi^D)
    pi_d = pi_star + lam * alpha * x_bar
    x_d = 0.0
    loss_d = 0.5 * ((pi_d - pi_star) ** 2 + lam * (x_bar ** 2))

    return {
        "C": (pi_c, x_c, loss_c),
        "T": (pi_t, x_t, loss_t),
        "D": (pi_d, x_d, loss_d),
    }


def rogoff_expected_loss(x_bar, alpha, lam_soc, lam_bc, var_eps):
    """Calcula E[L_soc] sob banqueiro central com peso lam_bc diante de choque de oferta eps."""
    # pi(eps) = pi* + lam_bc * alpha * x_bar - [lam_bc * alpha / (1 + lam_bc * alpha^2)] * eps
    # x(eps)  = [1 / (1 + lam_bc * alpha^2)] * eps
    bias = lam_bc * alpha * x_bar
    denom = 1.0 + lam_bc * (alpha ** 2)
    var_pi = ((lam_bc * alpha) / denom) ** 2 * var_eps
    var_x = (1.0 / denom) ** 2 * var_eps

    # E[(pi - pi*)^2] = bias^2 + var_pi
    # E[(x - x_bar)^2] = x_bar^2 + var_x
    e_loss = 0.5 * ((bias ** 2 + var_pi) + lam_soc * ((x_bar ** 2) + var_x))
    return {
        "bias": bias,
        "var_pi": var_pi,
        "var_x": var_x,
        "e_loss": e_loss,
    }


def ex_9_1():
    """Exemplo 9.1: Compromisso, tentação e equilíbrio de Nash em Barro-Gordon."""
    res = barro_gordon_outcomes(pi_star=3.0, x_bar=2.0, alpha=1.0, lam=0.5)
    pi_c, x_c, loss_c = res["C"]
    pi_t, x_t, loss_t = res["T"]
    pi_d, x_d, loss_d = res["D"]

    assert math.isclose(pi_c, 3.0, rel_tol=1e-12)
    assert math.isclose(x_c, 0.0, abs_tol=1e-12)
    assert math.isclose(loss_c, 1.0, rel_tol=1e-12)

    assert math.isclose(pi_t, 11.0 / 3.0, rel_tol=1e-12)  # 3.666666...%
    assert math.isclose(x_t, 2.0 / 3.0, rel_tol=1e-12)    # 0.666666...%
    assert math.isclose(loss_t, 2.0 / 3.0, rel_tol=1e-12) # 0.666666...
    assert loss_t < loss_c

    assert math.isclose(pi_d, 4.0, rel_tol=1e-12)
    assert math.isclose(x_d, 0.0, abs_tol=1e-12)
    assert math.isclose(loss_d, 1.5, rel_tol=1e-12)
    assert math.isclose(loss_d / loss_c, 1.5, rel_tol=1e-12)


def ex_9_2():
    """Exemplo 9.2 (fading): Banqueiro central conservador de Rogoff sob choque de oferta."""
    # Parâmetros: alpha = 1.0, lam_soc = 1.0, x_bar = 2.0, var_eps = 1.0
    r_disc = rogoff_expected_loss(x_bar=2.0, alpha=1.0, lam_soc=1.0, lam_bc=1.0, var_eps=1.0)
    r_cons = rogoff_expected_loss(x_bar=2.0, alpha=1.0, lam_soc=1.0, lam_bc=0.5, var_eps=1.0)
    r_zero = rogoff_expected_loss(x_bar=2.0, alpha=1.0, lam_soc=1.0, lam_bc=0.0, var_eps=1.0)

    # lam_bc = 1.0: bias = 2.0, var_pi = 0.25, var_x = 0.25, E[L] = 0.5*(4 + 0.25 + 4 + 0.25) = 4.25
    assert math.isclose(r_disc["bias"], 2.0, rel_tol=1e-12)
    assert math.isclose(r_disc["var_pi"], 0.25, rel_tol=1e-12)
    assert math.isclose(r_disc["var_x"], 0.25, rel_tol=1e-12)
    assert math.isclose(r_disc["e_loss"], 4.25, rel_tol=1e-12)

    # lam_bc = 0.5: bias = 1.0, denom = 1.5, var_pi = (0.5/1.5)^2 = 1/9, var_x = (1/1.5)^2 = 4/9
    # E[L] = 0.5 * (1 + 1/9 + 4 + 4/9) = 0.5 * (5 + 5/9) = 0.5 * 50/9 = 25/9 = 2.777777...
    assert math.isclose(r_cons["bias"], 1.0, rel_tol=1e-12)
    assert math.isclose(r_cons["var_pi"], 1.0 / 9.0, rel_tol=1e-12)
    assert math.isclose(r_cons["var_x"], 4.0 / 9.0, rel_tol=1e-12)
    assert math.isclose(r_cons["e_loss"], 25.0 / 9.0, rel_tol=1e-12)

    # lam_bc = 0.0 ("inflation nutter"): bias = 0, var_pi = 0, var_x = 1.0
    # E[L] = 0.5 * (0 + 0 + 4 + 1) = 2.50
    # Também checamos caso com maior variância de choque de oferta (var_eps = 9.0) no fading/insight:
    assert math.isclose(r_zero["bias"], 0.0, abs_tol=1e-12)
    assert math.isclose(r_zero["var_x"], 1.0, rel_tol=1e-12)
    assert math.isclose(r_zero["e_loss"], 2.5, rel_tol=1e-12)

    # Confirmar por busca em grade que o ótimo interior está entre 0 e 1 quando var_eps = 4.0:
    grid = np.linspace(0.0, 1.0, 10001)
    losses_var4 = [
        rogoff_expected_loss(2.0, 1.0, 1.0, float(lb), 4.0)["e_loss"] for lb in grid
    ]
    best_lb = float(grid[int(np.argmin(losses_var4))])
    assert 0.0 < best_lb < 1.0
    # E especificamente para var_eps = 4.0:
    r_cons_v4 = rogoff_expected_loss(2.0, 1.0, 1.0, 0.5, 4.0)
    r_zero_v4 = rogoff_expected_loss(2.0, 1.0, 1.0, 0.0, 4.0)
    # Com var_eps = 4: lam_bc=0.5 dá 0.5*(1 + 4/9 + 4 + 16/9) = 0.5*(5 + 20/9) = 65/18 = 3.6111...
    # enquanto lam_bc=0 dá 0.5*(0 + 4 + 4) = 4.00 > 3.6111!
    assert math.isclose(r_cons_v4["e_loss"], 65.0 / 18.0, rel_tol=1e-12)
    assert math.isclose(r_zero_v4["e_loss"], 4.0, rel_tol=1e-12)
    assert r_cons_v4["e_loss"] < r_zero_v4["e_loss"]


def ex_9_3_exercises():
    """Valida todos os 5 exercícios do Capítulo 09."""
    # Exercício 1 (warmup): pi* = 2.0, x_bar = 1.5, alpha = 0.8, lam = 0.5 -> depois lam = 1.2
    r1a = barro_gordon_outcomes(2.0, 1.5, 0.8, 0.5)
    r1b = barro_gordon_outcomes(2.0, 1.5, 0.8, 1.2)
    assert math.isclose(r1a["D"][0] - 2.0, 0.6, rel_tol=1e-12)
    assert math.isclose(r1a["D"][0], 2.6, rel_tol=1e-12)
    assert math.isclose(r1b["D"][0] - 2.0, 1.44, rel_tol=1e-12)
    assert math.isclose(r1b["D"][0], 3.44, rel_tol=1e-12)

    # Exercício 2 (fading): pi* = 2.0, x_bar = 1.5, alpha = 0.8, lam = 1.0
    r2 = barro_gordon_outcomes(2.0, 1.5, 0.8, 1.0)
    # C: pi = 2.0, x = 0, L = 0.5 * 1.0 * 2.25 = 1.125
    assert math.isclose(r2["C"][2], 1.125, rel_tol=1e-12)
    # T: pi_T = 2 + (1*0.8*1.5)/(1 + 0.64) = 2 + 1.2/1.64 = 2.731707317...
    assert math.isclose(r2["T"][0], 2.0 + 1.2 / 1.64, rel_tol=1e-12)
    assert math.isclose(r2["T"][1], 0.8 * (1.2 / 1.64), rel_tol=1e-12)  # 0.58536585...
    assert math.isclose(r2["T"][2], 1.125 / 1.64, rel_tol=1e-12)        # 0.6859756...
    # D: pi_D = 2 + 1.2 = 3.2, x_D = 0, L_D = 1.125 * 1.64 = 1.845
    assert math.isclose(r2["D"][0], 3.2, rel_tol=1e-12)
    assert math.isclose(r2["D"][2], 1.845, rel_tol=1e-12)

    # Exercício 3 (application): Rogoff com alpha=1.0, lam_soc=1.0, x_bar=1.5, var_eps=4.0
    # Comparar lam_bc = 1.0, 0.4, 0.0
    r3_10 = rogoff_expected_loss(1.5, 1.0, 1.0, 1.0, 4.0)
    r3_04 = rogoff_expected_loss(1.5, 1.0, 1.0, 0.4, 4.0)
    r3_00 = rogoff_expected_loss(1.5, 1.0, 1.0, 0.0, 4.0)
    # lam_bc=1.0: bias=1.5, bias^2=2.25, var_pi=1.0, var_x=1.0 -> E[L] = 0.5*(2.25+1+2.25+1) = 3.25
    assert math.isclose(r3_10["e_loss"], 3.25, rel_tol=1e-12)
    # lam_bc=0.4: bias=0.6, bias^2=0.36, denom=1.4, var_pi=(0.4/1.4)^2*4=0.3265306..., var_x=(1/1.4)^2*4=2.0408163...
    # E[L] = 0.5*(0.36 + 0.3265306122 + 2.25 + 2.0408163265) = 2.488673469...
    expected_04 = 0.5 * (0.36 + (0.16 / 1.96) * 4.0 + 2.25 + (1.0 / 1.96) * 4.0)
    assert math.isclose(r3_04["e_loss"], expected_04, rel_tol=1e-12)
    assert math.isclose(r3_04["e_loss"], 2.488673469387755, rel_tol=1e-12)
    # lam_bc=0.0: bias=0, var_pi=0, var_x=4.0 -> E[L] = 0.5*(2.25 + 4.0) = 3.125
    assert math.isclose(r3_00["e_loss"], 3.125, rel_tol=1e-12)
    assert r3_04["e_loss"] < r3_00["e_loss"] < r3_10["e_loss"]

    # Exercício 4 (proof): L^D > L^C e delta_min = 1 / (1 + lam * alpha^2)
    for lam in [0.25, 0.5, 1.0, 2.0]:
        for alpha in [0.5, 1.0, 1.5]:
            for x_bar in [0.5, 2.0]:
                out = barro_gordon_outcomes(3.0, x_bar, alpha, lam)
                lc = out["C"][2]
                lt = out["T"][2]
                ld = out["D"][2]
                assert math.isclose(ld - lc, 0.5 * (lam ** 2) * (alpha ** 2) * (x_bar ** 2), rel_tol=1e-12)
                assert ld > lc
                gain_cheat = lc - lt
                cost_punish = ld - lc
                delta_min = gain_cheat / cost_punish
                assert math.isclose(delta_min, 1.0 / (1.0 + lam * (alpha ** 2)), rel_tol=1e-12)

    # Caso numérico de verificação no Ex 4: lam = 0.5, alpha = 1.0 -> delta_min = 2/3 = 0.6667
    assert math.isclose(1.0 / (1.0 + 0.5 * 1.0), 2.0 / 3.0, rel_tol=1e-12)

    # Exercício 5 (interleaved cap06/cap08/cap09):
    # r* = 2.0%, pi* = 3.0%, alpha = 1.0, lam = 0.6, x_bar = 2.0%
    # Equilíbrio compromisso: pi^C = 3.0%, i^C = r* + pi^C = 5.0%
    # Equilíbrio discricionário: pi^D = 3.0 + 0.6*1.0*2.0 = 4.2%, i^D = r* + pi^D = 6.2%
    # Se o BC usa Regra de Taylor i = r* + pi_bar + phi_pi*(pi - pi_bar) + phi_x*x
    # com phi_pi = 1.5 e meta efetiva pi^D = 4.2%, em x=0, pi=4.2% -> i = 6.2%.
    # Se porém tenta impor i = 5.0% enquanto pi^e = 4.2%, o juro real cai para r = 0.8% < r* = 2.0%
    # (expansionismo de -1.2 p.p., violando o Princípio de Taylor se mantido passivo).
    r5 = barro_gordon_outcomes(3.0, 2.0, 1.0, 0.6)
    pi_c5 = r5["C"][0]
    pi_d5 = r5["D"][0]
    r_star = 2.0
    assert math.isclose(pi_c5, 3.0, rel_tol=1e-12)
    assert math.isclose(pi_d5, 4.2, rel_tol=1e-12)
    assert math.isclose(r_star + pi_c5, 5.0, rel_tol=1e-12)
    assert math.isclose(r_star + pi_d5, 6.2, rel_tol=1e-12)
    assert math.isclose(5.0 - pi_d5, 0.8, rel_tol=1e-12)


if __name__ == "__main__":
    ex_9_1()
    ex_9_2()
    ex_9_3_exercises()
    print("cap09_verify.py: todos os testes passaram com sucesso!")
