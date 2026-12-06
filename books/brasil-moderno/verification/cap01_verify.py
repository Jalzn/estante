#!/usr/bin/env python3
"""Verificacao computacional dos modelos estilizados e exercicios do Capitulo 01.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
Valida:
  - ex_1_1: Modelo estilizado de salario de reserva e subsidio a imigracao
  - ex_1_2: Decomposicao de choque fiscal sob dependencia tarifaria alfandegaria
  - ex_1_3: Exercicio 1 (warmup) — queda de receita com w_M = 0,60 e choque de -20%
  - ex_1_4: Exercicio 2 (fading) — subsidio parcial e excedente por trabalhador
"""

from typing import Dict
import numpy as np


def ex_1_1() -> Dict[str, float]:
    """Exemplo 1.1: Salario de reserva efetivo e subsidio publico a imigracao (sintetico)."""
    # Valores anuais estilizados em unidades monetarias (u.m.)
    y_sub_imig = 420.0       # rendimento alternativo na origem
    c_mig = 180.0            # custo anualizado de viagem e instalacao
    sigma_zero = 0.0         # sem subsidio estatal
    sigma_full = 180.0       # subsidio publico cobrindo 100% do deslocamento

    w_r_sem_sub = y_sub_imig + c_mig - sigma_zero
    w_r_com_sub = y_sub_imig + c_mig - sigma_full

    # Produtividade marginal anual na lavoura cafeeira (u.m.)
    prod_cafe = 760.0
    excedente_sem_sub = prod_cafe - w_r_sem_sub
    excedente_com_sub = prod_cafe - w_r_com_sub
    ganho_excedente = excedente_com_sub - excedente_sem_sub
    ganho_pct = (ganho_excedente / excedente_sem_sub) * 100.0

    # Segmento alternativo (trabalhador rural nordestino de baixa produtividade / sem credito)
    y_sub_ne = 260.0
    c_mig_ne = 190.0         # custo elevado de deslocamento interno sem subsidio
    w_r_ne_local = y_sub_ne
    w_r_ne_sp = y_sub_ne + c_mig_ne

    assert np.isclose(w_r_sem_sub, 600.0)
    assert np.isclose(w_r_com_sub, 420.0)
    assert np.isclose(excedente_sem_sub, 160.0)
    assert np.isclose(excedente_com_sub, 340.0)
    assert np.isclose(ganho_excedente, 180.0)
    assert np.isclose(ganho_pct, 112.5)
    assert np.isclose(w_r_ne_sp, 450.0)
    assert w_r_com_sub < w_r_ne_sp < w_r_sem_sub

    return {
        "w_r_sem_sub": w_r_sem_sub,
        "w_r_com_sub": w_r_com_sub,
        "excedente_sem_sub": excedente_sem_sub,
        "excedente_com_sub": excedente_com_sub,
        "ganho_excedente": ganho_excedente,
        "ganho_pct": ganho_pct,
        "w_r_ne_local": w_r_ne_local,
        "w_r_ne_sp": w_r_ne_sp,
    }


def ex_1_2() -> Dict[str, float]:
    """Exemplo 1.2: Vulnerabilidade fiscal sob alta dependencia alfandegaria (sintetico)."""
    t_total = 1000.0
    omega_agro = 0.65
    omega_div = 0.15
    choque_imp = -0.30  # queda de 30% no valor das importacoes em moeda nacional

    # Economia agroexportadora (omega_M = 0.65)
    t_alf_agro = omega_agro * t_total
    t_int_agro = (1.0 - omega_agro) * t_total
    delta_t_agro_pct = omega_agro * choque_imp * 100.0  # -19.5%
    t_novo_agro = t_total * (1.0 + omega_agro * choque_imp)
    perda_agro = t_total - t_novo_agro

    # Aumento percentual necessario em T_int para compensar integralmente a perda alfandegaria
    comp_int_agro_pct = (perda_agro / t_int_agro) * 100.0

    # Economia com base interna diversificada (omega_M = 0.15)
    t_int_div = (1.0 - omega_div) * t_total
    delta_t_div_pct = omega_div * choque_imp * 100.0    # -4.5%
    perda_div = t_total * (-omega_div * choque_imp)
    comp_int_div_pct = (perda_div / t_int_div) * 100.0
    razao_impacto = abs(delta_t_agro_pct / delta_t_div_pct)

    assert np.isclose(t_alf_agro, 650.0)
    assert np.isclose(t_int_agro, 350.0)
    assert np.isclose(delta_t_agro_pct, -19.5)
    assert np.isclose(t_novo_agro, 805.0)
    assert np.isclose(perda_agro, 195.0)
    assert np.isclose(comp_int_agro_pct, 195.0 / 350.0 * 100.0)
    assert np.isclose(delta_t_div_pct, -4.5)
    assert np.isclose(perda_div, 45.0)
    assert np.isclose(comp_int_div_pct, 45.0 / 850.0 * 100.0)
    assert np.isclose(razao_impacto, 65.0 / 15.0)

    return {
        "t_alf_agro": t_alf_agro,
        "t_int_agro": t_int_agro,
        "delta_t_agro_pct": delta_t_agro_pct,
        "t_novo_agro": t_novo_agro,
        "perda_agro": perda_agro,
        "comp_int_agro_pct": comp_int_agro_pct,
        "delta_t_div_pct": delta_t_div_pct,
        "perda_div": perda_div,
        "comp_int_div_pct": comp_int_div_pct,
        "razao_impacto": razao_impacto,
    }


def ex_1_3() -> Dict[str, float]:
    """Exercicio 1 (warmup): Dependencia alfandegaria de 60% e choque de -20%."""
    t_alf = 300.0
    t_int = 200.0
    t_total = t_alf + t_int
    omega_m = t_alf / t_total
    choque_m = -0.20

    delta_t_pct = omega_m * choque_m * 100.0
    t_alf_novo = t_alf * (1.0 + choque_m)
    t_total_novo = t_alf_novo + t_int
    perda_abs = t_total - t_total_novo
    comp_int_pct = (perda_abs / t_int) * 100.0

    assert np.isclose(t_total, 500.0)
    assert np.isclose(omega_m, 0.60)
    assert np.isclose(delta_t_pct, -12.0)
    assert np.isclose(t_alf_novo, 240.0)
    assert np.isclose(t_total_novo, 440.0)
    assert np.isclose(perda_abs, 60.0)
    assert np.isclose(comp_int_pct, 30.0)

    return {
        "t_total": t_total,
        "omega_m": omega_m,
        "delta_t_pct": delta_t_pct,
        "t_alf_novo": t_alf_novo,
        "t_total_novo": t_total_novo,
        "perda_abs": perda_abs,
        "comp_int_pct": comp_int_pct,
    }


def ex_1_4() -> Dict[str, float]:
    """Exercicio 2 (fading): Subsidio parcial de 60% e comparacao com fechamento da fronteira."""
    y_sub_0 = 400.0
    c_mig = 150.0
    prod_cafe = 700.0

    # Cenario A: sem subsidio (sigma = 0)
    w_r_a = y_sub_0 + c_mig
    exc_a = prod_cafe - w_r_a

    # Cenario B: subsidio publico de 60% do custo de migracao (sigma = 90)
    sigma_b = 0.60 * c_mig
    w_r_b = y_sub_0 + c_mig - sigma_b
    exc_b = prod_cafe - w_r_b
    ganho_b_pct = ((exc_b - exc_a) / exc_a) * 100.0

    # Cenario C (contrafactual): acesso livre a terra eleva rendimento de subsistencia em 25%
    y_sub_livre = y_sub_0 * 1.25
    w_r_c = y_sub_livre + c_mig - sigma_b
    exc_c = prod_cafe - w_r_c

    assert np.isclose(w_r_a, 550.0)
    assert np.isclose(exc_a, 150.0)
    assert np.isclose(sigma_b, 90.0)
    assert np.isclose(w_r_b, 460.0)
    assert np.isclose(exc_b, 240.0)
    assert np.isclose(ganho_b_pct, 60.0)
    assert np.isclose(y_sub_livre, 500.0)
    assert np.isclose(w_r_c, 560.0)
    assert np.isclose(exc_c, 140.0)

    return {
        "w_r_a": w_r_a,
        "exc_a": exc_a,
        "sigma_b": sigma_b,
        "w_r_b": w_r_b,
        "exc_b": exc_b,
        "ganho_b_pct": ganho_b_pct,
        "w_r_c": w_r_c,
        "exc_c": exc_c,
    }


def main() -> None:
    results = {
        "ex_1_1": ex_1_1(),
        "ex_1_2": ex_1_2(),
        "ex_1_3": ex_1_3(),
        "ex_1_4": ex_1_4(),
    }
    for name, vals in results.items():
        print(f"[{name}] OK:")
        for k, v in vals.items():
            print(f"  {k} = {v:.4f}")


if __name__ == "__main__":
    main()
