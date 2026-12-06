"""Verificação computacional do Capítulo 18:
Crises cambiais de 1.ª, 2.ª e 3.ª geração, sudden stops, reservas e Ciclo Financeiro Global.

Compatível com Python 3.9.6+ e NumPy 2.0.2+.
"""

import math
import numpy as np


def ex_18_1_krugman_ataque():
    """Worked Example 18.1: Modelo de 1.ª geração de Krugman (instante t* e salto de reservas)."""
    M_bar = 100.0
    D0 = 60.0
    R0 = M_bar - D0
    mu = 0.10    # 10% ao ano
    alpha = 2.0  # semielasticidade de demanda por moeda (anos)
    e_bar = 5.00

    # Esgotamento ingênuo (sem ataque especulativo): D0 * exp(mu * T_naive) = M_bar
    T_naive = (1.0 / mu) * math.log(M_bar / D0)
    # Instante exato do ataque especulativo: t* = T_naive - alpha
    t_star = T_naive - alpha

    # Crédito doméstico e reservas imediatamente antes do ataque (t^{*-})
    D_t_star = D0 * math.exp(mu * t_star)
    R_attack = M_bar - D_t_star
    R_attack_formula = M_bar * (1.0 - math.exp(-alpha * mu))

    assert math.isclose(R0, 40.0, rel_tol=1e-12)
    assert math.isclose(T_naive, 5.108256237659907, rel_tol=1e-10)
    assert math.isclose(t_star, 3.108256237659907, rel_tol=1e-10)
    assert math.isclose(D_t_star, 81.87307530779818, rel_tol=1e-10)
    assert math.isclose(R_attack, 18.126924692201815, rel_tol=1e-10)
    assert math.isclose(R_attack, R_attack_formula, rel_tol=1e-12)
    assert math.isclose(R_attack / R0, 0.4531731173050454, rel_tol=1e-10)

    # Verificação da condição de taxa sombra em t = t*: ln(e_tilde) = ln(e_bar) + ln(D0/M_bar) + mu*t + alpha*mu
    ln_e_tilde_tstar = math.log(e_bar) + math.log(D0 / M_bar) + mu * t_star + alpha * mu
    e_tilde_tstar = math.exp(ln_e_tilde_tstar)
    assert math.isclose(e_tilde_tstar, e_bar, rel_tol=1e-12)

    # Taxa sombra em t = 0 (deve estar abaixo de e_bar, caso contrário o ataque ocorreria em t=0)
    e_tilde_0 = e_bar * (D0 / M_bar) * math.exp(alpha * mu)
    assert e_tilde_0 < e_bar
    assert math.isclose(e_tilde_0, 3.6642082744805105, rel_tol=1e-10)

    return {
        "T_naive": T_naive,
        "t_star": t_star,
        "D_t_star": D_t_star,
        "R_attack": R_attack,
        "e_tilde_0": e_tilde_0,
    }


def ex_18_2_balanco_dolarizado():
    """Worked Example 18.2: Impacto de depreciação cambial no patrimônio líquido (3.ª geração)."""
    ativos_brl = 1000.0
    div_dom_brl = 200.0
    div_ext_usd = 120.0
    e0 = 5.00

    # Passo 1: Balanço inicial
    div_ext_brl_0 = div_ext_usd * e0
    div_tot_0 = div_dom_brl + div_ext_brl_0
    pl_0 = ativos_brl - div_tot_0
    alav_0 = ativos_brl / pl_0
    assert math.isclose(div_ext_brl_0, 600.0, rel_tol=1e-12)
    assert math.isclose(div_tot_0, 800.0, rel_tol=1e-12)
    assert math.isclose(pl_0, 200.0, rel_tol=1e-12)
    assert math.isclose(alav_0, 5.0, rel_tol=1e-12)

    # Passo 2: Depreciação de 40% (e1 = 7.00)
    e1 = e0 * 1.40
    assert math.isclose(e1, 7.00, rel_tol=1e-12)
    div_ext_brl_1 = div_ext_usd * e1
    div_tot_1 = div_dom_brl + div_ext_brl_1
    pl_1 = ativos_brl - div_tot_1
    assert math.isclose(div_ext_brl_1, 840.0, rel_tol=1e-12)
    assert math.isclose(div_tot_1, 1040.0, rel_tol=1e-12)
    assert math.isclose(pl_1, -40.0, rel_tol=1e-12)

    # Passo 3 (faded): Câmbio crítico de insolvência (PL = 0) e fração mínima de hedge para PL1 >= 100
    e_crit = (ativos_brl - div_dom_brl) / div_ext_usd
    dep_crit = (e_crit - e0) / e0
    assert math.isclose(e_crit, 800.0 / 120.0, rel_tol=1e-12)
    assert math.isclose(e_crit, 6.666666666666667, rel_tol=1e-12)
    assert math.isclose(dep_crit, 1.0 / 3.0, rel_tol=1e-12)

    # Perda máxima aceitável no PL para manter PL1 >= 100 é 100 mi; delta_e = 2.00
    pl_target = 100.0
    max_unhedged_usd = (pl_0 - pl_target) / (e1 - e0)
    min_hedged_usd = div_ext_usd - max_unhedged_usd
    min_hedge_frac = min_hedged_usd / div_ext_usd
    assert math.isclose(max_unhedged_usd, 50.0, rel_tol=1e-12)
    assert math.isclose(min_hedged_usd, 70.0, rel_tol=1e-12)
    assert math.isclose(min_hedge_frac, 70.0 / 120.0, rel_tol=1e-12)

    # Verificação direta com 70 mi com hedge (travado em e0 = 5.00) e 50 mi expostos a e1 = 7.00
    div_ext_com_hedge = min_hedged_usd * e0 + max_unhedged_usd * e1
    pl_com_hedge = ativos_brl - div_dom_brl - div_ext_com_hedge
    assert math.isclose(pl_com_hedge, 100.0, rel_tol=1e-12)

    return {
        "pl_0": pl_0,
        "pl_1": pl_1,
        "e_crit": e_crit,
        "min_hedge_frac": min_hedge_frac,
    }


def ex_18_01_warmup_krugman():
    """Exercício 18.1 (warmup): Sensibilidade de t* no modelo de Krugman."""
    M_bar = 200.0
    D0 = 120.0
    R0 = 80.0
    mu = 0.08
    alpha = 1.5

    T_naive = (1.0 / mu) * math.log(M_bar / D0)
    t_star = T_naive - alpha
    R_attack = M_bar * (1.0 - math.exp(-alpha * mu))

    assert math.isclose(T_naive, 6.385320297074884, rel_tol=1e-10)
    assert math.isclose(t_star, 4.885320297074884, rel_tol=1e-10)
    assert math.isclose(R_attack, 22.615912656568504, rel_tol=1e-10)

    # Item (b): Se alpha dobrar para 3.0 anos
    t_star_b = T_naive - 3.0
    R_attack_b = M_bar * (1.0 - math.exp(-3.0 * mu))
    assert math.isclose(t_star_b, 3.385320297074884, rel_tol=1e-10)
    assert math.isclose(R_attack_b, 42.67442778668931, rel_tol=1e-10)

    # Item (c): Qual mu máximo evita ataque imediato (t* > 0) para alpha = 1.5?
    # t* = (1/mu)*ln(M_bar/D0) - alpha > 0  <=>  mu < ln(M_bar/D0) / alpha
    mu_max = math.log(M_bar / D0) / alpha
    assert math.isclose(mu_max, 0.3405504158439938, rel_tol=1e-10)
    return t_star, R_attack, t_star_b, R_attack_b, mu_max


def ex_18_02_fading_obstfeld():
    """Exercício 18.2 (fading): Zonas de fundamentos no modelo de 2.ª geração de Obstfeld."""
    # Perda: L = 0.5*(x + psi*de_e - psi*de)^2 + 0.5*lam*(de)^2 + C*1_{de>0}
    # Abandono ótimo: de* = [psi / (psi^2 + lam)] * (x + psi*de_e)
    # Limiar de abandono: x + psi*de_e > K_bar = sqrt(2 * C * (psi^2 + lam) / psi^2)
    psi = 1.0
    lam = 1.0
    C = 12.5

    K_bar = math.sqrt(2.0 * C * (psi ** 2 + lam) / (psi ** 2))
    assert math.isclose(K_bar, math.sqrt(50.0), rel_tol=1e-12)
    assert math.isclose(K_bar, 7.0710678118654755, rel_tol=1e-10)

    # Sob ataque com expectativa racional consistente de desvalorização:
    # de_e = de* = [psi / (psi^2 + lam)] * (x + psi*de_e)
    # => de_e * [1 - psi^2/(psi^2+lam)] = [psi/(psi^2+lam)] * x
    # => de_e = (psi / lam) * x
    # Logo x + psi*de_e = x * (1 + psi^2/lam) = 2*x (para psi=1, lam=1).
    # O equilíbrio de ataque existe se e somente se (1 + psi^2/lam)*x > K_bar
    # <=> x > K_bar / (1 + psi^2/lam) = K_bar / 2!
    x_lower = K_bar / (1.0 + (psi ** 2) / lam)
    assert math.isclose(x_lower, 3.5355339059327378, rel_tol=1e-10)

    # Classificar três economias: x_A = 2.5, x_B = 5.0, x_C = 8.0
    x_A, x_B, x_C = 2.5, 5.0, 8.0
    assert x_A < x_lower              # Fundamentos fortes (equilíbrio único: defende)
    assert x_lower < x_B < K_bar      # Zona cinzenta (equilíbrios múltiplos)
    assert x_C > K_bar                # Fundamentos fracos (colapso inevitável)

    # Verificação direta das perdas para o país B (x_B = 5.0):
    # (i) Se mercado confia (de_e = 0):
    L_fixo_conf = 0.5 * (x_B ** 2)
    de_opt_conf = (psi / (psi ** 2 + lam)) * x_B
    L_aband_conf = 0.5 * (x_B - psi * de_opt_conf) ** 2 + 0.5 * lam * (de_opt_conf ** 2) + C
    assert math.isclose(L_fixo_conf, 12.5, rel_tol=1e-12)
    assert math.isclose(L_aband_conf, 18.75, rel_tol=1e-12)
    assert L_fixo_conf < L_aband_conf  # Confirma que defende quando há confiança!

    # (ii) Se mercado ataca (de_e = (psi/lam)*x_B = 5.0):
    de_e_attack = (psi / lam) * x_B
    L_fixo_att = 0.5 * (x_B + psi * de_e_attack) ** 2
    de_opt_att = (psi / (psi ** 2 + lam)) * (x_B + psi * de_e_attack)
    assert math.isclose(de_opt_att, de_e_attack, rel_tol=1e-12)  # Expectativa racional exata!
    L_aband_att = 0.5 * (x_B + psi * de_e_attack - psi * de_opt_att) ** 2 + 0.5 * lam * (de_opt_att ** 2) + C
    assert math.isclose(L_fixo_att, 50.0, rel_tol=1e-12)
    assert math.isclose(L_aband_att, 37.5, rel_tol=1e-12)
    assert L_aband_att < L_fixo_att  # Confirma que abandona sob ataque!

    return K_bar, x_lower, L_fixo_conf, L_aband_conf, L_fixo_att, L_aband_att


def ex_18_03_guidotti_custo_reservas():
    """Exercício 18.3 (application): Regra de Guidotti-Greenspan e custo quase-fiscal."""
    pib_usd = 400.0       # US$ 400 bilhões
    div_cp_usd = 84.0     # Dívida externa de curto prazo = US$ 84 bilhões (21% do PIB)
    R_atual_usd = 60.0    # Reservas atuais = US$ 60 bilhões (15% do PIB)
    i_dom = 0.10          # 10% a.a.
    i_star = 0.04         # 4% a.a.

    # Índice de Guidotti-Greenspan atual
    gg_atual = R_atual_usd / div_cp_usd
    assert math.isclose(gg_atual, 60.0 / 84.0, rel_tol=1e-12)
    assert math.isclose(gg_atual, 0.7142857142857143, rel_tol=1e-10)

    # Acumulação adicional necessária para atingir R = D_CP (100% de cobertura) e meta de 25% do PIB (US$ 100 bi)
    delta_R_min = div_cp_usd - R_atual_usd
    R_alvo_25 = 0.25 * pib_usd
    gg_alvo = R_alvo_25 / div_cp_usd
    assert math.isclose(delta_R_min, 24.0, rel_tol=1e-12)
    assert math.isclose(R_alvo_25, 100.0, rel_tol=1e-12)
    assert math.isclose(gg_alvo, 100.0 / 84.0, rel_tol=1e-12)

    # Custo quase-fiscal anual aproximado (sem variação cambial: spread * R / PIB)
    spread = i_dom - i_star
    custo_atual_pct_pib = spread * (R_atual_usd / pib_usd)
    custo_alvo_pct_pib = spread * (R_alvo_25 / pib_usd)
    aumento_custo_pct_pib = custo_alvo_pct_pib - custo_atual_pct_pib
    aumento_custo_usd = spread * (R_alvo_25 - R_atual_usd)

    assert math.isclose(custo_atual_pct_pib, 0.009, rel_tol=1e-12)   # 0,90% do PIB
    assert math.isclose(custo_alvo_pct_pib, 0.015, rel_tol=1e-12)    # 1,50% do PIB
    assert math.isclose(aumento_custo_pct_pib, 0.006, rel_tol=1e-12) # +0,60 p.p. do PIB
    assert math.isclose(aumento_custo_usd, 2.4, rel_tol=1e-12)       # US$ 2,4 bi/ano
    return gg_atual, gg_alvo, custo_atual_pct_pib, custo_alvo_pct_pib


def ex_18_05_interleaved_fiscal_krugman():
    """Exercício 18.5 (interleaved cap14+cap17+cap18): Senhoriagem, Trilema e Krugman."""
    # Base monetária constante inicial M_bar = 10% do PIB (nominal PY = 1000 => M_bar = 100),
    # D0 = 70, R0 = 30, alpha = 2.0 anos.
    # Déficit primário monetizado = 1,2% do PIB => dD/dt = 12 => taxa inicial de expansão
    # aproximada sobre a base monetária mu_1 = 0,12 (12% a.a.).
    # (No modelo de Krugman D_t = D0 * exp(mu * t), um regime fiscal com mu1 = 0.12 vs. ajuste para mu2 = 0.06.)
    M_bar = 100.0
    D0 = 70.0
    alpha = 2.0
    mu1 = 0.12
    mu2 = 0.06

    t_star_1 = (1.0 / mu1) * math.log(M_bar / D0) - alpha
    t_star_2 = (1.0 / mu2) * math.log(M_bar / D0) - alpha
    R_att_1 = M_bar * (1.0 - math.exp(-alpha * mu1))
    R_att_2 = M_bar * (1.0 - math.exp(-alpha * mu2))
    ganho_tempo = t_star_2 - t_star_1

    assert math.isclose(t_star_1, 0.9722911994894368, rel_tol=1e-10)
    assert math.isclose(t_star_2, 3.9445823989788735, rel_tol=1e-10)
    assert math.isclose(ganho_tempo, 2.9722911994894368, rel_tol=1e-10)
    assert math.isclose(R_att_1, 21.337213893344657, rel_tol=1e-10)
    assert math.isclose(R_att_2, 11.307956328284247, rel_tol=1e-10)
    return t_star_1, t_star_2, R_att_1, R_att_2


if __name__ == "__main__":
    r1 = ex_18_1_krugman_ataque()
    r2 = ex_18_2_balanco_dolarizado()
    e1 = ex_18_01_warmup_krugman()
    e2 = ex_18_02_fading_obstfeld()
    e3 = ex_18_03_guidotti_custo_reservas()
    e5 = ex_18_05_interleaved_fiscal_krugman()
    print("cap18_verify.py: todos os asserts passaram com sucesso.")
    print("  Ex 18.1: T_naive =", round(r1["T_naive"], 3), "t* =", round(r1["t_star"], 3), "R_att =", round(r1["R_attack"], 2))
    print("  Ex 18.2: PL0 =", r2["pl_0"], "PL1 =", r2["pl_1"], "e_crit =", round(r2["e_crit"], 4), "hedge min =", round(r2["min_hedge_frac"] * 100, 2), "%")
    print("  Ex 18.02: K_bar =", round(e2[0], 4), "x_lower =", round(e2[1], 4))
    print("  Ex 18.05: t*_1 =", round(e5[0], 3), "t*_2 =", round(e5[1], 3))
