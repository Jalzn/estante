#!/usr/bin/env python3
"""Verificação computacional dos exemplos e exercícios do Capítulo 06 (china-moderna)."""

from __future__ import annotations


def ex_distorcao_informacional() -> None:
    """Valida o Exemplo 6.1 (sintético/ilustrativo): supernotificação e requisição excessiva."""
    pop = 20000
    min_per_capita_kg = 220.0
    min_total_t = pop * min_per_capita_kg / 1000.0
    assert abs(min_total_t - 4400.0) < 1e-9

    # Ano de referência (normal)
    y_norm = 6000.0  # toneladas
    r_stat = 0.25    # taxa estatutária de requisição sobre colheita reportada
    req_norm = r_stat * y_norm
    ret_norm = y_norm - req_norm
    pc_norm = ret_norm * 1000.0 / pop

    assert abs(y_norm * 1000.0 / pop - 300.0) < 1e-9
    assert abs(req_norm - 1500.0) < 1e-9
    assert abs(ret_norm - 4500.0) < 1e-9
    assert abs(pc_norm - 225.0) < 1e-9
    assert abs((pc_norm - min_per_capita_kg) - 5.0) < 1e-9

    # Cenário Grande Salto Adiante: queda real de 20% + supernotificação de +100% sobre o real
    y_real_gs = y_norm * 0.80
    y_rep_gs = y_real_gs * 2.00
    req_gs = r_stat * y_rep_gs
    r_eff_gs = req_gs / y_real_gs
    ret_gs = y_real_gs - req_gs
    pc_gs = ret_gs * 1000.0 / pop
    deficit_kg = pc_gs - min_per_capita_kg
    deficit_pct = deficit_kg / min_per_capita_kg

    assert abs(y_real_gs - 4800.0) < 1e-9
    assert abs(y_real_gs * 1000.0 / pop - 240.0) < 1e-9
    assert abs(y_rep_gs - 9600.0) < 1e-9
    assert abs(req_gs - 2400.0) < 1e-9
    assert abs(r_eff_gs - 0.50) < 1e-12
    assert abs(ret_gs - 2400.0) < 1e-9
    assert abs(pc_gs - 120.0) < 1e-9
    assert abs(deficit_kg - (-100.0)) < 1e-9
    assert abs(round(deficit_pct * 100.0, 1) - (-45.5)) < 1e-9


def ex_06_02() -> None:
    """Valida o Exercício 2 (fading): sensibilidade da fome à supernotificação e rigidez da cota."""
    pop = 20000
    min_per_capita_kg = 220.0
    min_total_t = 4400.0
    y_real = 4800.0
    r_stat = 0.25

    # Cenário A: supernotificação moderada (+25% sobre o real -> 6.000 t)
    y_rep_mod = y_real * 1.25
    req_mod = r_stat * y_rep_mod
    r_eff_mod = req_mod / y_real
    ret_mod = y_real - req_mod
    pc_mod = ret_mod * 1000.0 / pop
    def_mod_kg = pc_mod - min_per_capita_kg
    def_mod_pct = def_mod_kg / min_per_capita_kg

    assert abs(y_rep_mod - 6000.0) < 1e-9
    assert abs(req_mod - 1500.0) < 1e-9
    assert abs(r_eff_mod - 0.3125) < 1e-12
    assert abs(ret_mod - 3300.0) < 1e-9
    assert abs(pc_mod - 165.0) < 1e-9
    assert abs(def_mod_kg - (-55.0)) < 1e-9
    assert abs(def_mod_pct - (-0.25)) < 1e-12

    # Cenário B: reporte honesto (0% de exagero -> 4.800 t), mas taxa r rígida em 25%
    req_hon = r_stat * y_real
    ret_hon = y_real - req_hon
    pc_hon = ret_hon * 1000.0 / pop
    def_hon_kg = pc_hon - min_per_capita_kg
    def_hon_pct = def_hon_kg / min_per_capita_kg

    assert abs(req_hon - 1200.0) < 1e-9
    assert abs(ret_hon - 3600.0) < 1e-9
    assert abs(pc_hon - 180.0) < 1e-9
    assert abs(def_hon_kg - (-40.0)) < 1e-9
    assert abs(round(def_hon_pct * 100.0, 1) - (-18.2)) < 1e-9

    # Requisição máxima compatível com sobrevivência (4.400 t retidas)
    req_max = y_real - min_total_t
    r_max = req_max / y_real
    assert abs(req_max - 400.0) < 1e-9
    assert abs(round(r_max * 100.0, 2) - 8.33) < 1e-9


def main() -> None:
    ex_distorcao_informacional()
    ex_06_02()
    print("cap06_verify.py: todas as asserções passaram com sucesso.")


if __name__ == "__main__":
    main()
