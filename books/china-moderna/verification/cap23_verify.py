#!/usr/bin/env python3
"""Verificação computacional dos exemplos e exercícios do Capítulo 23 (china-moderna)."""

from __future__ import annotations

import math


def compute_hhi(shares: list[float]) -> float:
    """Calcula o Índice de Herfindahl–Hirschman HHI = sum(s_k^2) para s_k em [0, 100]."""
    assert math.isclose(sum(shares), 100.0, abs_tol=1e-9), f"Soma das fatias != 100: {sum(shares)}"
    return sum(s * s for s in shares)


def effective_suppliers(hhi: float) -> float:
    """Número efetivo de fornecedores equivalentes N_ef = 10.000 / HHI."""
    return 10000.0 / hhi


def ex_hhi_chokepoint() -> None:
    """Valida o Exemplo 23.1 (sintético/ilustrativo): HHI em EUV, montagem final e terras raras."""
    # Elo A: Litografia EUV de fronteira (estilizado)
    shares_a = [96.0, 4.0]
    hhi_a = compute_hhi(shares_a)
    nef_a = effective_suppliers(hhi_a)
    assert abs(hhi_a - 9232.0) < 1e-9
    assert abs(round(nef_a, 2) - 1.08) < 1e-9

    # Elo B: Montagem e teste final de eletrônicos (estilizado)
    shares_b = [30.0, 22.0, 18.0, 12.0, 10.0, 8.0]
    hhi_b = compute_hhi(shares_b)
    nef_b = effective_suppliers(hhi_b)
    assert abs(hhi_b - 2016.0) < 1e-9
    assert abs(round(nef_b, 2) - 4.96) < 1e-9

    # Razão de concentração HHI_A / HHI_B
    ratio_ab = hhi_a / hhi_b
    assert abs(round(ratio_ab, 2) - 4.58) < 1e-9

    # Passo 4 (faded): Elo C — Refino de terras raras pesadas (estilizado)
    shares_c = [80.0, 10.0, 6.0, 4.0]
    hhi_c = compute_hhi(shares_c)
    nef_c = effective_suppliers(hhi_c)
    assert abs(hhi_c - 6552.0) < 1e-9
    assert abs(round(nef_c, 2) - 1.53) < 1e-9


def ex_23_01() -> None:
    """Valida o Exercício 1 (warmup): HHI e N_ef no elo estilizado de software EDA."""
    shares_eda = [38.0, 34.0, 18.0, 10.0]
    hhi_eda = compute_hhi(shares_eda)
    nef_eda = effective_suppliers(hhi_eda)

    assert abs(hhi_eda - 3024.0) < 1e-9
    assert abs(round(nef_eda, 2) - 3.31) < 1e-9
    assert hhi_eda > 2500.0


def ex_23_02() -> None:
    """Valida o Exercício 2 (fading): exposição comercial local estilo Autor–Dorn–Hanson."""
    # Dois setores expostos (1: têxtil/móveis; 2: eletrônicos simples) + setor 3 (serviços/local, ΔM = 0)
    # Variação das importações chinesas por trabalhador nacional no setor j (US$/trabalhador):
    # ΔM_j / L_j: setor 1 = US$ 12.000; setor 2 = US$ 8.000; setor 3 = US$ 0.
    dm_per_worker = [12000.0, 8000.0, 0.0]

    # Região X (polo manufatureiro tradicional): 25% no setor 1, 15% no setor 2, 60% no setor 3
    w_x = [0.25, 0.15, 0.60]
    assert math.isclose(sum(w_x), 1.0, abs_tol=1e-12)
    ipw_x = sum(w * d for w, d in zip(w_x, dm_per_worker))
    assert abs(ipw_x - 4200.0) < 1e-9

    # Região Y (economia diversificada em serviços): 5% no setor 1, 5% no setor 2, 90% no setor 3
    w_y = [0.05, 0.05, 0.90]
    assert math.isclose(sum(w_y), 1.0, abs_tol=1e-12)
    ipw_y = sum(w * d for w, d in zip(w_y, dm_per_worker))
    assert abs(ipw_y - 1000.0) < 1e-9

    # Razão de exposição X / Y
    assert abs(ipw_x / ipw_y - 4.2) < 1e-9


def ex_23_04() -> None:
    """Valida o Exercício 4 (proof): limites do HHI e ganho 2*s_a*s_b sob coordenação/fusão."""
    # Parte (i): verifica 10.000/N <= HHI <= 10.000 para N=4
    n = 4
    equal_shares = [25.0, 25.0, 25.0, 25.0]
    hhi_min = compute_hhi(equal_shares)
    assert abs(hhi_min - 10000.0 / n) < 1e-9
    assert abs(hhi_min - 2500.0) < 1e-9

    monopoly = [100.0, 0.0, 0.0, 0.0]
    hhi_max = compute_hhi(monopoly)
    assert abs(hhi_max - 10000.0) < 1e-9

    # Parte (ii): coordenação plurilateral (coalizão unindo três jurisdições em equipamentos)
    # Ilustração estilizada: Jurisdição A = 45%, Jurisdição B = 30%, Jurisdição C = 15%, Outros = 10%
    shares_sep = [45.0, 30.0, 15.0, 10.0]
    hhi_sep = compute_hhi(shares_sep)
    assert abs(hhi_sep - 3250.0) < 1e-9

    # Primeiro passo: A e B atuam como bloco único (75%, 15%, 10%)
    shares_ab = [75.0, 15.0, 10.0]
    hhi_ab = compute_hhi(shares_ab)
    delta_ab = hhi_ab - hhi_sep
    assert abs(delta_ab - (2.0 * 45.0 * 30.0)) < 1e-9
    assert abs(delta_ab - 2700.0) < 1e-9
    assert abs(hhi_ab - 5950.0) < 1e-9

    # Segundo passo: C adere ao bloco AB -> bloco ABC (90%, 10%)
    shares_abc = [90.0, 10.0]
    hhi_abc = compute_hhi(shares_abc)
    delta_abc = hhi_abc - hhi_ab
    assert abs(delta_abc - (2.0 * 75.0 * 15.0)) < 1e-9
    assert abs(delta_abc - 2250.0) < 1e-9
    assert abs(hhi_abc - 8200.0) < 1e-9
    assert abs(round(effective_suppliers(hhi_abc), 2) - 1.22) < 1e-9


def main() -> None:
    ex_hhi_chokepoint()
    ex_23_01()
    ex_23_02()
    ex_23_04()
    print("cap23_verify.py: todas as asserções passaram com sucesso.")


if __name__ == "__main__":
    main()
