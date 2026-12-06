"""Verificacao computacional do Apendice C: Laboratorio computacional em Python e NumPy.

Implementa e testa rigorosamente os 5 simuladores apresentados no Apendice C:
  1. Modelo de Solow-Swan (estado estacionario, regra de ouro e convergencia);
  2. Modelo IS-MP-PC com Regra de Taylor (phi_pi = 1.5 estavel vs. phi_pi = 0.7 instavel);
  3. Dinamica da divida publica r - g e superavit estabilizador s*;
  4. Corrida bancaria Diamond-Dybvig (f_crit, esgotamento e pagamentos em t=2);
  5. Analise espectral e condicao de Blanchard-Kahn no modelo Novo-Keynesiano de 3 equacoes.

Compativel com Python 3.9.6 e NumPy 2.0.2 (sem sintaxe X | Y e sem pytest).
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
# 1. Simulador do modelo de Solow-Swan
# ---------------------------------------------------------------------------

def simular_solow(s_poup, alpha, delta, n, g_a, k0_frac=0.5, horizonte=60):
    """Calcula estado estacionario, regra de ouro e trajetoria discreta de Solow-Swan."""
    diluicao_cont = delta + n + g_a
    diluicao_disc = (1.0 + n) * (1.0 + g_a) - 1.0 + delta

    k_star_cont = (s_poup / diluicao_cont) ** (1.0 / (1.0 - alpha))
    y_star_cont = k_star_cont ** alpha
    k_ouro = (alpha / diluicao_cont) ** (1.0 / (1.0 - alpha))
    c_ouro = (1.0 - alpha) * (k_ouro ** alpha)
    lam_conv = (1.0 - alpha) * diluicao_cont
    meia_vida = math.log(2.0) / lam_conv

    k_star_disc = (s_poup / diluicao_disc) ** (1.0 / (1.0 - alpha))
    k_traj = np.zeros(horizonte + 1, dtype=float)
    y_traj = np.zeros(horizonte + 1, dtype=float)
    k_traj[0] = k0_frac * k_star_disc
    y_traj[0] = k_traj[0] ** alpha

    fator_cresc = (1.0 + n) * (1.0 + g_a)
    for t in range(horizonte):
        k_traj[t + 1] = (s_poup * (k_traj[t] ** alpha) + (1.0 - delta) * k_traj[t]) / fator_cresc
        y_traj[t + 1] = k_traj[t + 1] ** alpha

    return {
        "k_star_cont": k_star_cont,
        "y_star_cont": y_star_cont,
        "k_star_disc": k_star_disc,
        "k_ouro": k_ouro,
        "c_ouro": c_ouro,
        "lambda": lam_conv,
        "meia_vida": meia_vida,
        "k_traj": k_traj,
        "y_traj": y_traj,
    }


def testar_solow():
    res = simular_solow(s_poup=0.24, alpha=1.0 / 3.0, delta=0.05, n=0.01, g_a=0.02, k0_frac=0.5, horizonte=60)
    assert math.isclose(res["k_star_cont"], 3.0 ** 1.5, rel_tol=1e-12)
    assert math.isclose(res["y_star_cont"], math.sqrt(3.0), rel_tol=1e-12)
    assert res["k_ouro"] > res["k_star_cont"]
    assert res["k_traj"][0] < res["k_traj"][-1] < res["k_star_disc"]
    # Apos 60 periodos (> 4,6 meias-vidas), o hiato residual em relacao a k_star_disc e < 3%
    erro_rel = abs(res["k_traj"][-1] - res["k_star_disc"]) / res["k_star_disc"]
    assert erro_rel < 0.03
    # Convergencia monotona a partir de baixo
    assert np.all(np.diff(res["k_traj"]) > 0.0)
    return res


# ---------------------------------------------------------------------------
# 2. Simulador IS-MP-PC com Regra de Taylor
# ---------------------------------------------------------------------------

def simular_is_mp_pc(phi_pi, phi_x=0.5, sigma=1.0, kappa=0.25, r_star=0.02, pi_star=0.03,
                     choque_u0=0.02, horizonte=20):
    """Simula choque de oferta u_0 no modelo IS-MP-PC com expectativas adaptativas."""
    pi_traj = np.zeros(horizonte + 1, dtype=float)
    x_traj = np.zeros(horizonte + 1, dtype=float)
    i_traj = np.zeros(horizonte + 1, dtype=float)
    r_traj = np.zeros(horizonte + 1, dtype=float)

    pi_traj[0] = pi_star
    i_traj[0] = r_star + pi_star
    r_traj[0] = r_star

    denom = 1.0 + (kappa * (phi_pi - 1.0)) / (sigma + phi_x)
    rho_ar = 1.0 / denom

    for t in range(1, horizonte + 1):
        u_t = choque_u0 if t == 1 else 0.0
        desvio_pi = ((pi_traj[t - 1] - pi_star) + u_t) / denom
        pi_traj[t] = pi_star + desvio_pi
        x_traj[t] = -((phi_pi - 1.0) / (sigma + phi_x)) * desvio_pi
        i_traj[t] = r_star + pi_star + phi_pi * desvio_pi + phi_x * x_traj[t]
        r_traj[t] = i_traj[t] - pi_traj[t]

    return {
        "rho_ar": rho_ar,
        "pi": pi_traj,
        "x": x_traj,
        "i": i_traj,
        "r": r_traj,
    }


def testar_is_mp_pc():
    estavel = simular_is_mp_pc(phi_pi=1.5)
    instavel = simular_is_mp_pc(phi_pi=0.7)

    # Regime estavel: |rho| < 1, juro real sobe acima de r*, inflacao retorna a meta
    assert math.isclose(estavel["rho_ar"], 12.0 / 13.0, rel_tol=1e-12)
    assert estavel["r"][1] > 0.02
    assert estavel["x"][1] < 0.0
    assert abs(estavel["pi"][-1] - 0.03) < abs(estavel["pi"][1] - 0.03)
    assert abs(estavel["pi"][-1] - 0.03) < 0.005

    # Regime instavel: rho > 1, juro real cai abaixo de r*, espiral explosiva
    assert math.isclose(instavel["rho_ar"], 1.0 / 0.95, rel_tol=1e-12)
    assert instavel["r"][1] < 0.02
    assert instavel["x"][1] > 0.0
    assert (instavel["pi"][-1] - 0.03) > (instavel["pi"][1] - 0.03)
    assert (instavel["pi"][-1] - 0.03) > 0.05

    return estavel, instavel


# ---------------------------------------------------------------------------
# 3. Simulador de dinamica da divida publica (r - g) e s*
# ---------------------------------------------------------------------------

def superavit_estabilizador(b_alvo, r_real, g_real):
    """Superavit primario s* em % do PIB que mantem Delta b_t = 0."""
    return ((r_real - g_real) / (1.0 + g_real)) * b_alvo


def simular_divida(b0, r_real, g_real, s_primario, horizonte=20):
    """Simula a trajetoria exata da razao divida/PIB b_t ao longo do horizonte."""
    b_traj = np.zeros(horizonte + 1, dtype=float)
    b_traj[0] = b0
    fator = (1.0 + r_real) / (1.0 + g_real)
    for t in range(horizonte):
        b_traj[t + 1] = fator * b_traj[t] - s_primario
    return b_traj


def testar_divida():
    b0 = 0.80
    # Cenario 1: r < g com resultado primario zerado
    c_favoravel = simular_divida(b0=b0, r_real=0.02, g_real=0.03, s_primario=0.0, horizonte=20)
    assert c_favoravel[-1] < b0
    assert np.all(np.diff(c_favoravel) < 0.0)

    # Cenario 2: r > g com superavit insuficiente
    s_star = superavit_estabilizador(b_alvo=b0, r_real=0.05, g_real=0.02)
    assert math.isclose(s_star, (0.03 / 1.02) * 0.80, rel_tol=1e-12)
    c_explosivo = simular_divida(b0=b0, r_real=0.05, g_real=0.02, s_primario=0.005, horizonte=20)
    assert c_explosivo[-1] > 1.0
    assert np.all(np.diff(c_explosivo) > 0.0)

    # Cenario 3: r > g com superavit exatamente igual a s*
    c_estabilizado = simular_divida(b0=b0, r_real=0.05, g_real=0.02, s_primario=s_star, horizonte=20)
    assert np.allclose(c_estabilizado, b0, atol=1e-12)

    return {
        "s_star": s_star,
        "b20_fav": float(c_favoravel[-1]),
        "b20_exp": float(c_explosivo[-1]),
        "b20_est": float(c_estabilizado[-1]),
    }


# ---------------------------------------------------------------------------
# 4. Simulador de corrida bancaria Diamond-Dybvig
# ---------------------------------------------------------------------------

def analisar_diamond_dybvig(r_ret=1.50, c1=1.10, liq=0.80, grade_f=None):
    """Calcula f_crit, f_insolv e os pagamentos c1_efetivo e c2(f) ao longo da grade de saques."""
    if grade_f is None:
        grade_f = np.array([0.10, 0.25, 0.40, 0.50, 0.70, 0.80], dtype=float)
    else:
        grade_f = np.asarray(grade_f, dtype=float)

    f_crit = (liq * (r_ret - c1)) / (c1 * (r_ret - liq))
    f_insolv = liq / c1

    c1_efetivo = np.where(grade_f <= f_insolv, c1, liq / grade_f)
    recursos_t2 = np.maximum(0.0, r_ret * (1.0 - grade_f * c1 / liq))
    c2_vals = np.where(grade_f < 1.0, recursos_t2 / np.maximum(1.0 - grade_f, 1e-12), 0.0)

    return {
        "f_crit": f_crit,
        "f_insolv": f_insolv,
        "grade_f": grade_f,
        "c1_efetivo": c1_efetivo,
        "c2": c2_vals,
    }


def testar_diamond_dybvig():
    res = analisar_diamond_dybvig(r_ret=1.50, c1=1.10, liq=0.80)
    f_crit = res["f_crit"]
    f_insolv = res["f_insolv"]

    assert 0.0 < f_crit < f_insolv < 1.0
    assert math.isclose(f_crit, 0.40 / (1.10 * 0.875), rel_tol=1e-12)
    assert math.isclose(f_insolv, 0.80 / 1.10, rel_tol=1e-12)

    # No ponto critico exato, c2(f_crit) == c1
    ponto_crit = analisar_diamond_dybvig(r_ret=1.50, c1=1.10, liq=0.80, grade_f=[f_crit])
    assert math.isclose(float(ponto_crit["c2"][0]), 1.10, rel_tol=1e-12)

    # Para f < f_crit (indices 0,1,2 -> 0.10, 0.25, 0.40), pacientes preferem esperar (c2 > c1)
    assert np.all(res["c2"][:3] > 1.10)
    # Para f_crit < f < f_insolv (indices 3,4 -> 0.50, 0.70), ha incentivo a corrida (0 < c2 < c1)
    assert np.all((res["c2"][3:5] > 0.0) & (res["c2"][3:5] < 1.10))
    # Para f > f_insolv (indice 5 -> 0.80), banco esgota ativos em t=1 (c2 == 0 e racionamento em t=1)
    assert math.isclose(float(res["c2"][5]), 0.0, abs_tol=1e-15)
    assert math.isclose(float(res["c1_efetivo"][5]), 0.80 / 0.80, rel_tol=1e-12)

    return res


# ---------------------------------------------------------------------------
# 5. Analise espectral e condicao de Blanchard-Kahn no modelo NK (3 equacoes)
# ---------------------------------------------------------------------------

def analisar_blanchard_kahn_nk(phi_pi, phi_x, beta=0.99, sigma=1.0, kappa=0.1275):
    """Monta E_t[z_{t+1}] = M z_t do modelo NK de 3 equacoes e checa determinancia."""
    a0 = np.array(
        [[1.0 + phi_x / sigma, phi_pi / sigma], [-kappa, 1.0]],
        dtype=float,
    )
    a1 = np.array(
        [[1.0, 1.0 / sigma], [0.0, beta]],
        dtype=float,
    )
    matriz_m = np.linalg.solve(a1, a0)
    autovalores = np.linalg.eigvals(matriz_m)
    modulos = np.sort(np.abs(autovalores))
    indicador_taylor = phi_pi + ((1.0 - beta) / kappa) * phi_x
    determinado = bool(np.all(modulos > 1.0))

    return {
        "matriz_m": matriz_m,
        "autovalores": autovalores,
        "modulos": modulos,
        "indicador_taylor": indicador_taylor,
        "determinado": determinado,
    }


def testar_nk_espectral():
    r_ativo = analisar_blanchard_kahn_nk(phi_pi=1.50, phi_x=0.125)
    r_passivo = analisar_blanchard_kahn_nk(phi_pi=0.80, phi_x=0.125)
    r_comp = analisar_blanchard_kahn_nk(phi_pi=0.95, phi_x=1.00)

    assert r_ativo["determinado"] is True
    assert r_ativo["indicador_taylor"] > 1.0
    assert np.all(r_ativo["modulos"] > 1.0)

    assert r_passivo["determinado"] is False
    assert r_passivo["indicador_taylor"] < 1.0
    assert r_passivo["modulos"][0] < 1.0 < r_passivo["modulos"][1]

    # Confirma a equivalencia entre criterio analitico e autovalores numa grade 2D
    assert r_comp["determinado"] is True
    assert r_comp["indicador_taylor"] > 1.0

    for fp in (0.5, 0.9, 1.05, 1.5, 2.0):
        for fx in (0.0, 0.25, 0.5, 1.0):
            chk = analisar_blanchard_kahn_nk(phi_pi=fp, phi_x=fx)
            esperado = chk["indicador_taylor"] > 1.0
            assert chk["determinado"] == esperado

    return r_ativo, r_passivo, r_comp


if __name__ == "__main__":
    s_res = testar_solow()
    est_res, inst_res = testar_is_mp_pc()
    div_res = testar_divida()
    dd_res = testar_diamond_dybvig()
    nk_at, nk_pa, nk_co = testar_nk_espectral()

    print("apendice_c_verify.py: todos os 5 laboratorios passaram com sucesso!")
    print(f"  [1. Solow] k*_cont={s_res['k_star_cont']:.4f}, y*_cont={s_res['y_star_cont']:.4f}, "
          f"k*_disc={s_res['k_star_disc']:.4f}, k_ouro={s_res['k_ouro']:.4f}, "
          f"t_1/2={s_res['meia_vida']:.2f}, k_60={s_res['k_traj'][-1]:.4f}")
    print(f"  [2. IS-MP-PC] estavel: rho={est_res['rho_ar']:.4f}, pi_1={est_res['pi'][1]:.4%}, pi_20={est_res['pi'][-1]:.4%}; "
          f"instavel: rho={inst_res['rho_ar']:.4f}, pi_1={inst_res['pi'][1]:.4%}, pi_20={inst_res['pi'][-1]:.4%}")
    print(f"  [3. Divida] s*={div_res['s_star']:.4%}, b20_fav={div_res['b20_fav']:.4%}, "
          f"b20_exp={div_res['b20_exp']:.4%}, b20_est={div_res['b20_est']:.4%}")
    print(f"  [4. Diamond-Dybvig] f_crit={dd_res['f_crit']:.4%}, f_insolv={dd_res['f_insolv']:.4%}, "
          f"c2={np.round(dd_res['c2'], 4).tolist()}")
    print(f"  [5. NK Espectral] ativo: ind={nk_at['indicador_taylor']:.4f}, |mu|={np.round(nk_at['modulos'], 4).tolist()}; "
          f"passivo: ind={nk_pa['indicador_taylor']:.4f}, |mu|={np.round(nk_pa['modulos'], 4).tolist()}; "
          f"comp: ind={nk_co['indicador_taylor']:.4f}, |mu|={np.round(nk_co['modulos'], 4).tolist()}")
