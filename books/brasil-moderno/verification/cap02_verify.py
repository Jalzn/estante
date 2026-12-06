#!/usr/bin/env python3
"""Verificacao computacional dos modelos estilizados e exercicios do Capitulo 02.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
Valida:
  - ex_2_1: Exemplo 2.1 — Queda externa do cafe, desvalorizacao cambial, estoques e multiplicador
  - ex_2_2: Exemplo 2.2 — Dilema fiscal-cambial (renda cafeeira vs. servico da divida externa)
  - ex_2_3: Exercicio 1 (warmup) — Renda cafeeira sob choque de -30% e cambio +25%
  - ex_2_4: Exercicio 2 (fading) — Efeito combinado de cambio e reducao da propensao a importar
  - ex_2_5: Exercicio 4 (proof) — Taxa de desvalorizacao compensatoria e condicao de inelasticidade
  - ex_2_6: Exercicio 5 (interleaved cap01+cap02) — Ciclo fiscal-cambial (alfandega + cafe + divida)
"""

from typing import Dict
import numpy as np


def ex_2_1() -> Dict[str, float]:
    """Exemplo 2.1: Calibrado aos parametros padrao do coffee-valorization-lab."""
    r0 = 100.0
    delta_p = 0.45    # queda de 45% no preco internacional (P1* = 0.55 P0*)
    delta_e = 0.35    # desvalorizacao cambial de 35% (e1 = 1.35 e0)
    theta = 0.30      # governo compra 30% da safra em estoques reguladores

    # 1. Sem intervencao (delta_e = 0, theta = 0)
    r_sem_interv = r0 * (1.0 - delta_p)

    # 2. Apenas desvalorizacao cambial de 35% (theta = 0)
    r_so_cambio = r0 * (1.0 + delta_e) * (1.0 - delta_p)
    queda_so_cambio_pct = (r_so_cambio / r0 - 1.0) * 100.0

    # 3. Cambio + compra publica de 30% da safra ao preco domestico de sustentacao (P_g = 0.85 do preco inicial)
    # 70% exportado ao novo preco em moeda nacional (1.35 * 0.55 = 0.7425) + 30% comprado pelo governo a 0.85
    p_g_rel = 0.85
    r_exp_parcela = (1.0 - theta) * r_so_cambio
    r_est_parcela = theta * (r0 * p_g_rel)
    r_total_taubate = r_exp_parcela + r_est_parcela
    queda_taubate_pct = (r_total_taubate / r0 - 1.0) * 100.0

    # 4. Passo faded: multiplicador interno k = 1 / (s + m), com s = 0.20 (c = 0.80)
    s = 0.20
    m0 = 0.25
    m1 = 0.15
    k0 = 1.0 / (s + m0)
    k1 = 1.0 / (s + m1)
    aumento_k_pct = (k1 / k0 - 1.0) * 100.0

    assert np.isclose(r_sem_interv, 55.0)
    assert np.isclose(r_so_cambio, 74.25)
    assert np.isclose(queda_so_cambio_pct, -25.75)
    assert np.isclose(r_exp_parcela, 51.975)
    assert np.isclose(r_est_parcela, 25.5)
    assert np.isclose(r_total_taubate, 77.475)
    assert np.isclose(queda_taubate_pct, -22.525)
    assert np.isclose(k0, 1.0 / 0.45)
    assert np.isclose(k1, 1.0 / 0.35)
    assert np.isclose(aumento_k_pct, (0.45 / 0.35 - 1.0) * 100.0)

    return {
        "r_sem_interv": r_sem_interv,
        "r_so_cambio": r_so_cambio,
        "queda_so_cambio_pct": queda_so_cambio_pct,
        "r_exp_parcela": r_exp_parcela,
        "r_est_parcela": r_est_parcela,
        "r_total_taubate": r_total_taubate,
        "queda_taubate_pct": queda_taubate_pct,
        "k0": k0,
        "k1": k1,
        "aumento_k_pct": aumento_k_pct,
    }


def ex_2_2() -> Dict[str, float]:
    """Exemplo 2.2: Dilema fiscal-cambial da divida externa em libras esterlinas."""
    # Servico anual da divida externa em libras (£ milhoes) e taxa inicial e0 (mil-reis / £)
    serv_gbp = 8.0
    e0 = 15.0        # 15 mil-reis por libra esterlina
    delta_e = 0.35   # desvalorizacao de 35%
    e1 = e0 * (1.0 + delta_e)

    # Receita federal inicial em milhares de contos (ou milhoes de mil-reis): 360
    rec_0 = 360.0
    custo_0 = serv_gbp * e0
    custo_1 = serv_gbp * e1
    peso_0_pct = (custo_0 / rec_0) * 100.0
    peso_1_rec_const_pct = (custo_1 / rec_0) * 100.0

    # Passo faded: se a receita federal cai 10% durante a crise (rec_1 = 324)
    rec_1 = rec_0 * 0.90
    peso_1_crise_pct = (custo_1 / rec_1) * 100.0
    aumento_pp_crise = peso_1_crise_pct - peso_0_pct

    assert np.isclose(e1, 20.25)
    assert np.isclose(custo_0, 120.0)
    assert np.isclose(custo_1, 162.0)
    assert np.isclose(peso_0_pct, 100.0 / 3.0)
    assert np.isclose(peso_1_rec_const_pct, 45.0)
    assert np.isclose(rec_1, 324.0)
    assert np.isclose(peso_1_crise_pct, 50.0)
    assert np.isclose(aumento_pp_crise, 50.0 - 100.0 / 3.0)

    return {
        "e1": e1,
        "custo_0": custo_0,
        "custo_1": custo_1,
        "peso_0_pct": peso_0_pct,
        "peso_1_rec_const_pct": peso_1_rec_const_pct,
        "rec_1": rec_1,
        "peso_1_crise_pct": peso_1_crise_pct,
        "aumento_pp_crise": aumento_pp_crise,
    }


def ex_2_3() -> Dict[str, float]:
    """Exercicio 1 (warmup): Choque de -30% no preco externo e desvalorizacao de 25%."""
    r0 = 200.0
    delta_p = 0.30
    delta_e = 0.25

    r_sem_cambio = r0 * (1.0 - delta_p)
    r_com_cambio = r0 * (1.0 + delta_e) * (1.0 - delta_p)
    var_pct = (r_com_cambio / r0 - 1.0) * 100.0
    perda_amortecida = r_com_cambio - r_sem_cambio

    assert np.isclose(r_sem_cambio, 140.0)
    assert np.isclose(r_com_cambio, 175.0)
    assert np.isclose(var_pct, -12.5)
    assert np.isclose(perda_amortecida, 35.0)

    return {
        "r_sem_cambio": r_sem_cambio,
        "r_com_cambio": r_com_cambio,
        "var_pct": var_pct,
        "perda_amortecida": perda_amortecida,
    }


def ex_2_4() -> Dict[str, float]:
    """Exercicio 2 (fading): Renda agregada interna com multiplicador k = 1/(s + m)."""
    r0 = 100.0
    s = 0.20
    m0 = 0.30
    k0 = 1.0 / (s + m0)
    y0 = k0 * r0

    # Cenario com choque externo de -40%, desvalorizacao de +30% e queda de m para 0.20
    delta_p = 0.40
    delta_e = 0.30
    m1 = 0.20
    r1 = r0 * (1.0 + delta_e) * (1.0 - delta_p)
    k1 = 1.0 / (s + m1)
    y1 = k1 * r1
    var_y_pct = (y1 / y0 - 1.0) * 100.0

    # Contrafactual sem mudanca no multiplicador (m = 0.30)
    y1_m_const = k0 * r1
    var_y_m_const_pct = (y1_m_const / y0 - 1.0) * 100.0

    assert np.isclose(k0, 2.0)
    assert np.isclose(y0, 200.0)
    assert np.isclose(r1, 78.0)
    assert np.isclose(k1, 2.5)
    assert np.isclose(y1, 195.0)
    assert np.isclose(var_y_pct, -2.5)
    assert np.isclose(y1_m_const, 156.0)
    assert np.isclose(var_y_m_const_pct, -22.0)

    return {
        "k0": k0,
        "y0": y0,
        "r1": r1,
        "k1": k1,
        "y1": y1,
        "var_y_pct": var_y_pct,
        "y1_m_const": y1_m_const,
        "var_y_m_const_pct": var_y_m_const_pct,
    }


def ex_2_5() -> Dict[str, float]:
    """Exercicio 4 (proof): Desvalorizacao compensatoria exata e teste de inelasticidade."""
    # Parte (a): delta_e* = delta_p / (1 - delta_p)
    for dp in [0.10, 0.25, 0.45, 0.50]:
        de_star = dp / (1.0 - dp)
        assert np.isclose((1.0 + de_star) * (1.0 - dp), 1.0)
        assert de_star > dp

    dp_ex = 0.45
    de_star_45 = dp_ex / (1.0 - dp_ex)  # 0.818181... (81.82%)

    # Parte (b): Receita em divisas R*(Q) = P*(Q) * Q com demanda isoelastica Q = A * (P*)^(-eps)
    # P*(Q) = (Q/A)^(-1/eps) => R*(Q) = A^(1/eps) * Q^(1 - 1/eps)
    # Para eps = 0.4 < 1, reduzir Q em 10% (Q1 = 0.90 Q0) eleva P* e R*!
    eps = 0.4
    q_ratio = 0.90
    p_ratio = q_ratio ** (-1.0 / eps)
    rev_ratio = p_ratio * q_ratio
    rev_gain_pct = (rev_ratio - 1.0) * 100.0

    # Caso elastico (eps = 1.5 > 1): reduzir Q em 10% reduz R*
    eps_el = 1.5
    rev_ratio_el = (q_ratio ** (-1.0 / eps_el)) * q_ratio
    assert rev_ratio > 1.0
    assert rev_ratio_el < 1.0

    return {
        "de_star_45_pct": de_star_45 * 100.0,
        "p_ratio_inelastic": p_ratio,
        "rev_ratio_inelastic": rev_ratio,
        "rev_gain_pct": rev_gain_pct,
        "rev_ratio_elastic": rev_ratio_el,
    }


def ex_2_6() -> Dict[str, float]:
    """Exercicio 5 (interleaved cap01 + cap02): Retroalimentacao fiscal-cambial."""
    # Estado inicial: receita federal T0 = 400 (omega_M = 0.65 => T_alf = 260, T_int = 140)
    # Servico da divida externa = £ 8 milhoes a e0 = 15 mil-reis/£ => D0 = 120 (30% da receita)
    t0 = 400.0
    omega_m = 0.65
    t_alf_0 = omega_m * t0
    t_int_0 = (1.0 - omega_m) * t0
    serv_gbp = 8.0
    e0 = 15.0
    d0 = serv_gbp * e0
    peso_d0_pct = (d0 / t0) * 100.0

    # Choque externo: volume de importacoes em libras M* cai 40% (M1* = 0.60 M0*)
    # Cambio desvaloriza 25% (e1 = 1.25 e0 = 18.75)
    # Base tarifaria em moeda nacional (e * M*) varia por (1.25 * 0.60) = 0.75 (-25%)
    delta_e = 0.25
    queda_m_star = 0.40
    fator_base_alf = (1.0 + delta_e) * (1.0 - queda_m_star)  # 0.75
    t_alf_1 = t_alf_0 * fator_base_alf
    t_1 = t_alf_1 + t_int_0
    delta_t_pct = (t_1 / t0 - 1.0) * 100.0

    # Novo servico da divida em mil-reis
    e1 = e0 * (1.0 + delta_e)
    d1 = serv_gbp * e1
    peso_d1_pct = (d1 / t_1) * 100.0
    margem_livre_0 = t0 - d0
    margem_livre_1 = t_1 - d1
    queda_margem_pct = (margem_livre_1 / margem_livre_0 - 1.0) * 100.0

    assert np.isclose(t_alf_0, 260.0)
    assert np.isclose(t_int_0, 140.0)
    assert np.isclose(d0, 120.0)
    assert np.isclose(peso_d0_pct, 30.0)
    assert np.isclose(fator_base_alf, 0.75)
    assert np.isclose(t_alf_1, 195.0)
    assert np.isclose(t_1, 335.0)
    assert np.isclose(delta_t_pct, -16.25)
    assert np.isclose(e1, 18.75)
    assert np.isclose(d1, 150.0)
    assert np.isclose(peso_d1_pct, (150.0 / 335.0) * 100.0)
    assert np.isclose(margem_livre_0, 280.0)
    assert np.isclose(margem_livre_1, 185.0)
    assert np.isclose(queda_margem_pct, (185.0 / 280.0 - 1.0) * 100.0)

    return {
        "t_alf_0": t_alf_0,
        "t_int_0": t_int_0,
        "d0": d0,
        "peso_d0_pct": peso_d0_pct,
        "fator_base_alf": fator_base_alf,
        "t_alf_1": t_alf_1,
        "t_1": t_1,
        "delta_t_pct": delta_t_pct,
        "e1": e1,
        "d1": d1,
        "peso_d1_pct": peso_d1_pct,
        "margem_livre_0": margem_livre_0,
        "margem_livre_1": margem_livre_1,
        "queda_margem_pct": queda_margem_pct,
    }


def main() -> None:
    results = {
        "ex_2_1": ex_2_1(),
        "ex_2_2": ex_2_2(),
        "ex_2_3": ex_2_3(),
        "ex_2_4": ex_2_4(),
        "ex_2_5": ex_2_5(),
        "ex_2_6": ex_2_6(),
    }
    for name, vals in results.items():
        print(f"[{name}] OK:")
        for k, v in vals.items():
            print(f"  {k} = {v:.4f}")


if __name__ == "__main__":
    main()
