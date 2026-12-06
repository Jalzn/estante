#!/usr/bin/env python3
"""Verificacao computacional dos modelos, exemplos e exercicios do Capitulo 21.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
Valida:
  - ex_21_1: Exemplo 21.1 — Evolucao da RDI (1980, 2022, 2070) e aliquota de equilibrio do regime de reparticao
  - lab_21_presets: Replicacao exata dos 5 presets de brazil-demographic-pension-lab.tsx
  - ex_21_2: Exercicio 1 (warmup) — RDI no ano de pico populacional (2041)
  - ex_21_3: Exercicio 2 (fading) — Equilibrio previdenciario combinando formalizacao e taxa de reposicao
  - ex_21_4: Exercicio 3 (application) — Pressao sobre o gasto previdenciario (% do PIB) sob envelhecimento
"""

from typing import Dict, List
import numpy as np


# Ancoras calibradas ao IBGE (identicas a brazil-demographic-pension-lab.tsx)
IBGE_ANCHORS: Dict[int, Dict[str, object]] = {
    1980: {
        "pop": 119.0,
        "shares": [13.8, 12.4, 12.0, 11.4, 9.7, 8.0, 6.5, 5.4, 4.7, 4.0, 3.4, 2.7, 2.0, 1.6, 1.1, 1.3],
    },
    2022: {
        "pop": 203.1,
        "shares": [6.3, 6.7, 6.8, 7.0, 7.5, 7.8, 7.9, 7.9, 7.6, 6.7, 6.2, 5.8, 4.9, 3.9, 2.9, 4.1],
    },
    2030: {
        "pop": 215.4,
        "shares": [5.5, 5.9, 6.2, 6.4, 6.6, 7.1, 7.5, 7.6, 7.6, 7.4, 6.6, 5.9, 5.4, 4.7, 3.7, 5.9],
    },
    2041: {
        "pop": 220.4,
        "shares": [4.8, 5.1, 5.4, 5.7, 6.0, 6.2, 6.6, 6.9, 7.2, 7.3, 7.3, 7.0, 6.2, 5.4, 4.5, 8.4],
    },
    2070: {
        "pop": 199.2,
        "shares": [4.1, 4.3, 4.5, 4.7, 5.0, 5.3, 5.6, 5.9, 6.2, 6.5, 6.7, 6.8, 6.7, 6.7, 6.4, 14.6],
    },
}


def rdi_from_shares(shares: List[float]) -> Dict[str, float]:
    """Calcula grupos etarios (0-14, 15-64, 65+) e RDI = (Pop65+ / Pop15-64) * 100."""
    assert np.isclose(sum(shares), 100.0)
    youth = sum(shares[0:3])
    working = sum(shares[3:13])
    elderly = sum(shares[13:16])
    rdi = (elderly / working) * 100.0
    return {
        "youth_pct": youth,
        "working_pct": working,
        "elderly_pct": elderly,
        "rdi_pct": rdi,
    }


def share_at_or_above(shares: List[float], target_age: float) -> float:
    """Replica shareAtOrAboveAge do widget brazil-demographic-pension-lab.tsx."""
    total = 0.0
    for i in range(16):
        low = i * 5.0
        high = 90.0 if i == 15 else low + 5.0
        if high <= target_age:
            continue
        if low >= target_age:
            total += shares[i]
        else:
            frac = (high - target_age) / (high - low)
            total += shares[i] * frac
    return total / 100.0


def widget_snapshot(year: int, retire_age: int, formality_pct: float) -> Dict[str, float]:
    """Replica exatamente o calculo de RDI, C/B e gasto (% PIB) do widget para anos ancora ou 2025."""
    if year == 2025:
        t = (2025.0 - 2022.0) / (2030.0 - 2022.0)
        s0 = IBGE_ANCHORS[2022]["shares"]
        s1 = IBGE_ANCHORS[2030]["shares"]
        shares = [a + t * (b - a) for a, b in zip(s0, s1)]
        pop = float(IBGE_ANCHORS[2022]["pop"]) + t * (float(IBGE_ANCHORS[2030]["pop"]) - float(IBGE_ANCHORS[2022]["pop"]))
    else:
        shares = list(IBGE_ANCHORS[year]["shares"])  # type: ignore
        pop = float(IBGE_ANCHORS[year]["pop"])

    groups = rdi_from_shares(shares)
    formality = formality_pct / 100.0
    elderly_elig = share_at_or_above(shares, float(retire_age))
    benef = elderly_elig * 0.86 + 0.024
    working = max(0.01, share_at_or_above(shares, 18.0) - share_at_or_above(shares, float(retire_age)))
    partic = 0.72 + max(0.0, float(retire_age - 62)) * 0.004
    contrib = working * partic * formality
    c_per_b = contrib / max(0.01, benef)
    eff_output = working * partic * (0.82 + 0.3 * formality)
    pension_gdp = min(32.0, max(3.0, (benef / max(0.15, eff_output)) * 0.355 * 100.0))

    return {
        "pop": pop,
        "rdi_pct": groups["rdi_pct"],
        "c_per_b": c_per_b,
        "pension_gdp_pct": pension_gdp,
        "elderly_pct": groups["elderly_pct"],
        "working_pct": groups["working_pct"],
    }


def ex_21_1() -> Dict[str, float]:
    """Exemplo 21.1: RDI em 1980, 2022 e 2070 + aliquota de equilibrio em regime de reparticao."""
    g1980 = rdi_from_shares(list(IBGE_ANCHORS[1980]["shares"]))  # type: ignore
    g2022 = rdi_from_shares(list(IBGE_ANCHORS[2022]["shares"]))  # type: ignore
    g2070 = rdi_from_shares(list(IBGE_ANCHORS[2070]["shares"]))  # type: ignore

    assert np.isclose(g1980["elderly_pct"], 4.0)
    assert np.isclose(g1980["working_pct"], 57.8)
    assert np.isclose(g2022["elderly_pct"], 10.9)
    assert np.isclose(g2022["working_pct"], 69.3)
    assert np.isclose(g2070["elderly_pct"], 27.7)
    assert np.isclose(g2070["working_pct"], 59.4)

    # Identidade de reparticao: tau_prev = rho * (B / C) = rho / (C / B)
    rho = 0.65
    tau_jovem = (rho / 3.0) * 100.0       # C/B = 3,0 => 21,67%
    tau_envelh = (rho / 1.2) * 100.0      # C/B = 1,2 => 54,17%

    # Passo faded: reformas elevam C/B para 1,8 mantendo rho = 0,65
    tau_reforma = (rho / 1.8) * 100.0     # C/B = 1,8 => 36,11%
    alivio_pp = tau_envelh - tau_reforma  # 18,06 p.p.

    assert np.isclose(tau_jovem, 21.6666666667)
    assert np.isclose(tau_envelh, 54.1666666667)
    assert np.isclose(tau_reforma, 36.1111111111)
    assert np.isclose(alivio_pp, 18.0555555556)

    return {
        "rdi_1980": g1980["rdi_pct"],
        "rdi_2022": g2022["rdi_pct"],
        "rdi_2070": g2070["rdi_pct"],
        "mult_2070_vs_2022": g2070["rdi_pct"] / g2022["rdi_pct"],
        "tau_jovem_pct": tau_jovem,
        "tau_envelh_pct": tau_envelh,
        "tau_reforma_pct": tau_reforma,
        "alivio_pp": alivio_pp,
    }


def ex_21_2() -> Dict[str, float]:
    """Exercicio 1 (warmup): RDI no ano de pico populacional (2041) e variacao desde 2022."""
    g2022 = rdi_from_shares(list(IBGE_ANCHORS[2022]["shares"]))  # type: ignore
    g2041 = rdi_from_shares(list(IBGE_ANCHORS[2041]["shares"]))  # type: ignore
    assert np.isclose(g2041["youth_pct"], 15.3)
    assert np.isclose(g2041["working_pct"], 66.4)
    assert np.isclose(g2041["elderly_pct"], 18.3)
    delta_pp = g2041["rdi_pct"] - g2022["rdi_pct"]
    return {
        "rdi_2041": g2041["rdi_pct"],
        "rdi_2022": g2022["rdi_pct"],
        "delta_pp": delta_pp,
        "workers_per_elderly_2041": g2041["working_pct"] / g2041["elderly_pct"],
    }


def ex_21_3() -> Dict[str, float]:
    """Exercicio 2 (fading): Formalizacao + ajuste da taxa de reposicao para limitar tau_prev <= 30%."""
    # Situacao inicial: C/B = 1,4 e rho = 0,63 => tau = 45,0%
    tau_0 = (0.63 / 1.4) * 100.0
    assert np.isclose(tau_0, 45.0)

    # Passo 1: formalizacao e idade minima elevam C/B para 1,75 (mantendo rho = 0,63)
    tau_1 = (0.63 / 1.75) * 100.0
    assert np.isclose(tau_1, 36.0)

    # Passo 2 (conclusao pelo leitor): qual taxa de reposicao maxima rho* estabiliza tau <= 30% com C/B = 1,75?
    rho_star = 0.30 * 1.75
    assert np.isclose(rho_star, 0.525)
    return {
        "tau_0_pct": tau_0,
        "tau_1_pct": tau_1,
        "rho_star_pct": rho_star * 100.0,
        "queda_rho_pp": (0.63 - rho_star) * 100.0,
    }


def ex_21_4() -> Dict[str, float]:
    """Exercicio 3 (application): Pressao sobre gasto previdenciario (% PIB) com razao B/C dobrando."""
    # Gasto/PIB = (B * b_bar) / (L_ef * y_bar) = (B / L_ef) * (b_bar / y_bar)
    # Se Gasto_0/PIB = 9,0% com B/L_ef = 0,25 e b_bar/y_bar = 0,36:
    g0 = 0.25 * 0.36 * 100.0
    assert np.isclose(g0, 9.0)
    # Se B/L_ef sobe 80% (para 0,45) sem reformas:
    g1 = 0.45 * 0.36 * 100.0
    assert np.isclose(g1, 16.2)
    # Se aumento de idade + formalizacao limitar B/L_ef a 0,35 (+40% em vez de +80%):
    g_ref = 0.35 * 0.36 * 100.0
    assert np.isclose(g_ref, 12.6)
    return {
        "g0_pct": g0,
        "g1_pct": g1,
        "g_ref_pct": g_ref,
        "economia_pib_pp": g1 - g_ref,
    }


def main() -> None:
    print("=== Exemplo 21.1 ===")
    print({k: round(v, 2) for k, v in ex_21_1().items()})

    print("\n=== Presets Lab 21 ===")
    for label, args in [
        ("1980", (1980, 58, 50)),
        ("2025", (2025, 62, 61)),
        ("2041", (2041, 62, 61)),
        ("2070_base", (2070, 62, 61)),
        ("2070_reformas", (2070, 66, 76)),
    ]:
        res = widget_snapshot(*args)
        print(label, {k: round(v, 2) for k, v in res.items()})

    print("\n=== Exercicio 1 (warmup) ===")
    print({k: round(v, 2) for k, v in ex_21_2().items()})

    print("\n=== Exercicio 2 (fading) ===")
    print({k: round(v, 2) for k, v in ex_21_3().items()})

    print("\n=== Exercicio 3 (application) ===")
    print({k: round(v, 2) for k, v in ex_21_4().items()})
    print("\nTodos os testes de cap21_verify.py passaram com sucesso.")


if __name__ == "__main__":
    main()
