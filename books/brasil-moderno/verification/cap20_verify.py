#!/usr/bin/env python3
"""Verificacao computacional dos modelos, exemplos e exercicios do Capitulo 20.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
Valida:
  - ex_20_1: Exemplo 20.1 — Decomposicao de Solow (1950-1980 vs. 2003-2024) e PTF necessaria com g_L = 0
  - lab_20_presets: Replicacao dos 4 presets de brazil-productivity-tfp-lab
  - ex_20_2: Exercicio 1 (warmup) — Calculo residual de g_A e participacao dos fatores
  - ex_20_3: Exercicio 2 (fading) — Efeito composto em 25 anos (2025-2050) de +1,0 p.p. na PTF
  - ex_20_4: Exercicio 3 (proof) — Verificacao numerica da decomposicao por trabalhador g_{Y/L} = g_A + alpha * g_{K/L}
"""

from typing import Dict
import numpy as np


ALPHA = 0.40
ONE_MINUS_ALPHA = 0.60
POP_GROWTH_2025_2050_PCT = 0.12


def solow_decompose(g_k: float, g_l: float, g_a: float, alpha: float = ALPHA) -> Dict[str, float]:
    """Decompoe g_Y = g_A + alpha * g_K + (1 - alpha) * g_L (em % a.a.)."""
    contrib_k = alpha * g_k
    contrib_l = (1.0 - alpha) * g_l
    g_y = g_a + contrib_k + contrib_l
    share_a = (g_a / g_y) * 100.0 if abs(g_y) > 1e-9 else 0.0
    return {
        "g_y": g_y,
        "contrib_k": contrib_k,
        "contrib_l": contrib_l,
        "contrib_a": g_a,
        "share_a_pct": share_a,
    }


def ex_20_1() -> Dict[str, float]:
    """Exemplo 20.1: 1950-1980 vs. 2003-2024 e meta g_Y = 2,5% a.a. sob g_L = 0."""
    p_50_80 = solow_decompose(g_k=7.5, g_l=3.0, g_a=2.2)
    p_03_24 = solow_decompose(g_k=2.4, g_l=1.2, g_a=0.2)

    assert np.isclose(p_50_80["contrib_k"], 3.0)
    assert np.isclose(p_50_80["contrib_l"], 1.8)
    assert np.isclose(p_50_80["g_y"], 7.0)
    assert np.isclose(p_50_80["share_a_pct"], (2.2 / 7.0) * 100.0)

    assert np.isclose(p_03_24["contrib_k"], 0.96)
    assert np.isclose(p_03_24["contrib_l"], 0.72)
    assert np.isclose(p_03_24["g_y"], 1.88)
    assert np.isclose(p_03_24["share_a_pct"], (0.2 / 1.88) * 100.0)

    # Passo faded: meta g_Y = 2,5% a.a. com g_L = 0,0% e g_K = 2,5%
    g_y_target = 2.5
    g_k_future = 2.5
    g_l_future = 0.0
    g_a_needed = g_y_target - ALPHA * g_k_future - ONE_MINUS_ALPHA * g_l_future
    multiple_vs_recent = g_a_needed / 0.2

    assert np.isclose(g_a_needed, 1.5)
    assert np.isclose(multiple_vs_recent, 7.5)

    return {
        "gy_50_80": p_50_80["g_y"],
        "share_a_50_80": p_50_80["share_a_pct"],
        "gy_03_24": p_03_24["g_y"],
        "share_a_03_24": p_03_24["share_a_pct"],
        "g_a_needed": g_a_needed,
        "multiple_vs_recent": multiple_vs_recent,
    }


def lab_20_presets() -> Dict[str, Dict[str, float]]:
    """Replica exatamente os 4 presets de brazil-productivity-tfp-lab.tsx."""
    presets = {
        "1950_1980": (7.5, 3.0, 2.2),
        "1981_2002": (2.5, 2.3, -0.4),
        "2003_2024": (2.4, 1.2, 0.2),
        "2025_2050": (2.2, -0.2, 0.3),
    }
    out = {}
    for key, (gk, gl, ga) in presets.items():
        dec = solow_decompose(gk, gl, ga)
        pc_growth = dec["g_y"] - POP_GROWTH_2025_2050_PCT
        pc_boost = dec["g_y"] + 1.0 - POP_GROWTH_2025_2050_PCT
        idx_2050 = 100.0 * ((1.0 + pc_growth / 100.0) ** 25)
        idx_2050_boost = 100.0 * ((1.0 + pc_boost / 100.0) ** 25)
        doubling = float(np.log(2.0) / np.log(1.0 + pc_growth / 100.0)) if pc_growth > 0.05 else -1.0
        out[key] = {
            "g_y": dec["g_y"],
            "pc_growth": pc_growth,
            "idx_2050": idx_2050,
            "idx_2050_boost": idx_2050_boost,
            "boost_gain_pct": ((idx_2050_boost - idx_2050) / idx_2050) * 100.0,
            "doubling_years": doubling,
        }
    return out


def ex_20_2() -> Dict[str, float]:
    """Exercicio 1 (warmup): Calculo residual de g_A para g_Y = 2,7%, g_K = 3,0%, g_L = 1,5%."""
    g_y = 2.7
    g_k = 3.0
    g_l = 1.5
    ck = ALPHA * g_k
    cl = ONE_MINUS_ALPHA * g_l
    g_a = g_y - ck - cl
    assert np.isclose(ck, 1.2)
    assert np.isclose(cl, 0.9)
    assert np.isclose(g_a, 0.6)
    return {
        "contrib_k": ck,
        "contrib_l": cl,
        "g_a": g_a,
        "share_k_pct": (ck / g_y) * 100.0,
        "share_l_pct": (cl / g_y) * 100.0,
        "share_a_pct": (g_a / g_y) * 100.0,
    }


def ex_20_3() -> Dict[str, float]:
    """Exercicio 2 (fading): Efeito composto em 25 anos (2025-2050) sob bônus encerrado."""
    # Cenario inercial: g_K = 2,2%, g_L = -0,2%, g_A = 0,3% => g_Y = 1,06%; pop = 0,12% => g_pc = 0,94%
    dec_base = solow_decompose(2.2, -0.2, 0.3)
    g_pc_base = dec_base["g_y"] - POP_GROWTH_2025_2050_PCT
    g_pc_ref = g_pc_base + 1.0  # +1,0 p.p. na PTF

    idx_base_2050 = 100.0 * ((1.0 + g_pc_base / 100.0) ** 25)
    idx_ref_2050 = 100.0 * ((1.0 + g_pc_ref / 100.0) ** 25)
    gain_pct = ((idx_ref_2050 - idx_base_2050) / idx_base_2050) * 100.0
    doubling_base = float(np.log(2.0) / np.log(1.0 + g_pc_base / 100.0))
    doubling_ref = float(np.log(2.0) / np.log(1.0 + g_pc_ref / 100.0))

    assert np.isclose(dec_base["g_y"], 1.06)
    assert np.isclose(g_pc_base, 0.94)
    assert np.isclose(g_pc_ref, 1.94)
    return {
        "g_y_base": dec_base["g_y"],
        "g_pc_base": g_pc_base,
        "g_pc_ref": g_pc_ref,
        "idx_base_2050": idx_base_2050,
        "idx_ref_2050": idx_ref_2050,
        "gain_pct": gain_pct,
        "doubling_base": doubling_base,
        "doubling_ref": doubling_ref,
    }


def ex_20_4() -> Dict[str, float]:
    """Exercicio 3 (proof): Checagem numerica da identidade de crescimento por trabalhador."""
    # Y(t) = A(t) K(t)^alpha L(t)^(1-alpha) => Y/L = A (K/L)^alpha
    g_a = 0.012
    g_k = 0.032
    g_l = 0.008
    # Taxa continua exata: g_{Y/L} = g_Y - g_L = g_A + alpha * (g_K - g_L)
    g_y = g_a + ALPHA * g_k + ONE_MINUS_ALPHA * g_l
    g_yl_lhs = g_y - g_l
    g_yl_rhs = g_a + ALPHA * (g_k - g_l)
    assert np.isclose(g_yl_lhs, g_yl_rhs)

    # Teste discreto com dt pequeno (0,001 ano)
    dt = 1e-4
    a0, k0, l0 = 1.5, 100.0, 50.0
    y0 = a0 * (k0 ** ALPHA) * (l0 ** ONE_MINUS_ALPHA)
    a1 = a0 * np.exp(g_a * dt)
    k1 = k0 * np.exp(g_k * dt)
    l1 = l0 * np.exp(g_l * dt)
    y1 = a1 * (k1 ** ALPHA) * (l1 ** ONE_MINUS_ALPHA)
    num_g_yl = float(np.log((y1 / l1) / (y0 / l0)) / dt)
    assert np.isclose(num_g_yl, g_yl_rhs, rtol=1e-6)
    return {"g_yl_pct": g_yl_rhs * 100.0, "num_g_yl_pct": num_g_yl * 100.0}


def main() -> None:
    print("=== Exemplo 20.1 ===")
    print({k: round(v, 3) for k, v in ex_20_1().items()})

    print("\n=== Presets Lab 20 ===")
    for k, v in lab_20_presets().items():
        print(k, {m: round(val, 2) for m, val in v.items()})

    print("\n=== Exercicio 1 (warmup) ===")
    print({k: round(v, 3) for k, v in ex_20_2().items()})

    print("\n=== Exercicio 2 (fading) ===")
    print({k: round(v, 2) for k, v in ex_20_3().items()})

    print("\n=== Exercicio 3 (proof) ===")
    print({k: round(v, 4) for k, v in ex_20_4().items()})
    print("\nTodos os testes de cap20_verify.py passaram com sucesso.")


if __name__ == "__main__":
    main()
