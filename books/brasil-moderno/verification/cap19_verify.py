#!/usr/bin/env python3
"""Verificacao computacional dos modelos, exemplos e exercicios do Capitulo 19.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
Valida:
  - ex_19_1: Exemplo 19.1 — Aliquota efetiva por quintil, Curva de Lorenz e Gini (pre, pos regressivo e pos reforma com cashback + IR progressivo)
  - lab_19_simulation: Replicacao exata dos 3 presets do widget brazil-inequality-tax-lab
  - ex_19_2: Exercicio 1 (warmup) — Aliquota efetiva em duas familias (D1 vs. D10)
  - ex_19_3: Exercicio 2 (fading) — Gini pela regra dos trapezios em 4 quartis (pre e pos-tributo)
  - ex_19_4: Exercicio 3 (application) — Compressao do investimento discricionario sob rigidez de 92%
"""

from typing import Dict, List, Tuple
import numpy as np


def gini_trapezoid(incomes: List[float]) -> Tuple[List[float], float]:
    """Calcula pontos acumulados da Curva de Lorenz e o indice de Gini pela regra dos trapezios."""
    arr = np.array(incomes, dtype=float)
    total = float(np.sum(arr))
    assert total > 0.0
    shares = arr / total
    n = len(shares)
    lorenz = [0.0]
    cum = 0.0
    area = 0.0
    for s in shares:
        prev = cum
        cum += float(s)
        area += (1.0 / n) * 0.5 * (prev + cum)
        lorenz.append(cum)
    gini = 1.0 - 2.0 * area
    return lorenz, float(gini)


def ex_19_1() -> Dict[str, float]:
    """Exemplo 19.1: Economia estilizada de 5 quintis sob sistema regressivo vs. reforma com cashback."""
    # Rendas medias por quintil (em unidades monetarias estilizadas, soma = 100)
    gross = [4.0, 8.0, 13.0, 21.0, 54.0]
    prop_cons = [0.96, 0.90, 0.84, 0.74, 0.48]

    # Regime A (regressivo estilizado): tau_c = 25% sobre consumo, IR/diretos moderados
    tau_c_reg = 0.25
    tau_y_reg = [0.02, 0.04, 0.06, 0.09, 0.11]
    eff_reg = [tau_c_reg * c + ty for c, ty in zip(prop_cons, tau_y_reg)]
    net_reg = [y * (1.0 - t) for y, t in zip(gross, eff_reg)]

    lorenz_pre, gini_pre = gini_trapezoid(gross)
    lorenz_reg, gini_reg = gini_trapezoid(net_reg)

    # Verifica regressividade: Q1 paga aliquota efetiva maior que Q5
    assert np.isclose(eff_reg[0], 0.260)   # 26,0%
    assert np.isclose(eff_reg[4], 0.230)   # 23,0%
    assert eff_reg[0] > eff_reg[4]
    assert gini_reg > gini_pre

    # Passo faded — Regime B (cashback 50% do tributo indireto em Q1 + IR progressivo em Q5 = 20%)
    tau_c_ref = 0.25
    cashback_q1 = 0.50
    tau_y_ref = [0.02, 0.04, 0.06, 0.09, 0.20]
    eff_ref = []
    for idx, (c, ty) in enumerate(zip(prop_cons, tau_y_ref)):
        ind_rate = tau_c_ref * c
        if idx == 0:
            ind_rate = ind_rate * (1.0 - cashback_q1)
        eff_ref.append(ind_rate + ty)
    net_ref = [y * (1.0 - t) for y, t in zip(gross, eff_ref)]
    lorenz_ref, gini_ref = gini_trapezoid(net_ref)

    assert np.isclose(eff_ref[0], 0.140)   # 14,0%
    assert np.isclose(eff_ref[4], 0.320)   # 32,0%
    assert eff_ref[4] > eff_ref[0]
    assert gini_ref < gini_pre

    # Verifica carga agregada aproximada em ambos os regimes
    load_reg = sum(y * t for y, t in zip(gross, eff_reg)) / sum(gross)
    load_ref = sum(y * t for y, t in zip(gross, eff_ref)) / sum(gross)

    return {
        "gini_pre": gini_pre,
        "gini_reg": gini_reg,
        "gini_ref": gini_ref,
        "eff_reg_q1_pct": eff_reg[0] * 100.0,
        "eff_reg_q5_pct": eff_reg[4] * 100.0,
        "eff_ref_q1_pct": eff_ref[0] * 100.0,
        "eff_ref_q5_pct": eff_ref[4] * 100.0,
        "load_reg_pct": load_reg * 100.0,
        "load_ref_pct": load_ref * 100.0,
        "lorenz_pre": lorenz_pre,
        "lorenz_reg": lorenz_reg,
        "lorenz_ref": lorenz_ref,
        "net_reg": net_reg,
        "net_ref": net_ref,
        "eff_reg": [x * 100.0 for x in eff_reg],
        "eff_ref": [x * 100.0 for x in eff_ref],
    }


def simulate_widget_preset(
    regime: str,
    indirect_share_pct: float,
    cashback_target_pct: float,
    top_ir_pct: float,
) -> Dict[str, float]:
    """Replica a logica numerica exata de brazil-inequality-tax-lab.tsx."""
    gross = [1.0, 2.1, 3.1, 4.1, 5.3, 6.7, 8.6, 11.4, 16.5, 41.2]
    cons = [0.98, 0.95, 0.92, 0.89, 0.85, 0.81, 0.76, 0.70, 0.62, 0.42]
    baskets = {
        "status_quo": [1.06, 1.04, 1.03, 1.02, 1.01, 1.0, 0.99, 0.98, 0.96, 0.93],
        "dual_vat_cashback": [0.88, 0.92, 0.96, 0.99, 1.0, 1.01, 1.02, 1.03, 1.04, 1.06],
        "progressive_ir": [0.9, 0.93, 0.96, 0.99, 1.0, 1.01, 1.02, 1.03, 1.04, 1.05],
    }
    cb_elig = [1.0, 0.85, 0.5, 0.2, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0]
    payroll_base = [0.032, 0.042, 0.054, 0.068, 0.08, 0.088, 0.094, 0.096, 0.088, 0.044]
    ir_base = [0.0, 0.0, 0.0, 0.002, 0.006, 0.014, 0.028, 0.05, 0.082, 0.12]
    base_load = 0.325

    basket = baskets[regime]
    target_ind = base_load * (indirect_share_pct / 100.0)
    weighted_cons = sum((g / 100.0) * c * b for g, c, b in zip(gross, cons, basket))
    payroll_scale = min(1.18, max(0.82, (100.0 - indirect_share_pct) / 52.0))
    top_ir = top_ir_pct / 100.0
    ir_scale = top_ir / 0.12

    net_incomes = []
    eff_rates = []
    for i in range(10):
        gross_ind = (target_ind * cons[i] * basket[i]) / weighted_cons
        cb_relief = gross_ind * 0.72 * (cashback_target_pct / 100.0) * cb_elig[i]
        net_ind = max(0.0, gross_ind - cb_relief)
        payroll = payroll_base[i] * payroll_scale
        if i == 9:
            ir = top_ir
        elif i == 8:
            ir = ir_base[i] * (0.55 + 0.45 * ir_scale)
        else:
            ir = ir_base[i] * (0.75 + 0.25 * ir_scale)
        eff = min(0.62, max(0.01, net_ind + payroll + ir))
        eff_rates.append(eff * 100.0)
        net_incomes.append(gross[i] * (1.0 - eff))

    _, gini_pre = gini_trapezoid(gross)
    _, gini_post = gini_trapezoid(net_incomes)
    return {
        "gini_pre": gini_pre,
        "gini_post": gini_post,
        "delta_pp": (gini_post - gini_pre) * 100.0,
        "d1_eff_pct": eff_rates[0],
        "d10_eff_pct": eff_rates[9],
        "agg_load_pct": sum(g * (r / 100.0) for g, r in zip(gross, eff_rates)),
    }


def ex_19_2() -> Dict[str, float]:
    """Exercicio 1 (warmup): Aliquota efetiva em duas familias (baixa vs. alta renda)."""
    tau_c = 0.28
    # Familia A: renda R$ 2.000, consome 95%, paga 0% IR e 7,5% contribuicao direta
    c_a, ty_a = 0.95, 0.075
    tau_a = tau_c * c_a + ty_a
    # Familia B: renda R$ 40.000, consome 45%, paga 13,0% tributos diretos efetivos (IR + INSS limitado ao teto)
    c_b, ty_b = 0.45, 0.130
    tau_b = tau_c * c_b + ty_b

    assert np.isclose(tau_a, 0.341)  # 34,1%
    assert np.isclose(tau_b, 0.256)  # 25,6%
    assert tau_a > tau_b
    return {
        "tau_a_pct": tau_a * 100.0,
        "tau_b_pct": tau_b * 100.0,
        "diff_pp": (tau_a - tau_b) * 100.0,
        "tax_a_brl": 2000.0 * tau_a,
        "tax_b_brl": 40000.0 * tau_b,
    }


def ex_19_3() -> Dict[str, float]:
    """Exercicio 2 (fading): Gini em 4 quartis (pre e pos tributacao regressiva)."""
    gross = [6.0, 14.0, 25.0, 55.0]
    eff = [0.30, 0.28, 0.26, 0.22]
    net = [y * (1.0 - t) for y, t in zip(gross, eff)]

    lorenz_pre, gini_pre = gini_trapezoid(gross)
    lorenz_post, gini_post = gini_trapezoid(net)

    assert np.isclose(gini_pre, 0.395)
    assert gini_post > gini_pre
    return {
        "gini_pre": gini_pre,
        "gini_post": gini_post,
        "delta_pp": (gini_post - gini_pre) * 100.0,
        "net": net,
        "lorenz_pre": lorenz_pre,
        "lorenz_post": lorenz_post,
    }


def ex_19_4() -> Dict[str, float]:
    """Exercicio 3 (application): Compressao do investimento sob rigidez de 92% e teto real zero."""
    total_0 = 100.0
    obrig_0 = 92.0
    disc_0 = 8.0
    inv_0 = 4.0
    custeio_0 = 4.0

    # Despesas obrigatorias crescem 3,5% reais; despesa total congelada em 100,0 (teto real 0%)
    obrig_1 = obrig_0 * 1.035
    disc_1 = total_0 - obrig_1
    # Supondo custeio minimo rigido mantido em 4,0, todo ajuste recai no investimento
    inv_1 = disc_1 - custeio_0
    queda_disc_pct = ((disc_1 - disc_0) / disc_0) * 100.0
    queda_inv_pct = ((inv_1 - inv_0) / inv_0) * 100.0

    assert np.isclose(obrig_1, 95.22)
    assert np.isclose(disc_1, 4.78)
    assert np.isclose(inv_1, 0.78)
    assert np.isclose(queda_disc_pct, -40.25)
    assert np.isclose(queda_inv_pct, -80.5)
    return {
        "obrig_1": obrig_1,
        "disc_1": disc_1,
        "inv_1": inv_1,
        "queda_disc_pct": queda_disc_pct,
        "queda_inv_pct": queda_inv_pct,
    }


def main() -> None:
    r1 = ex_19_1()
    print("=== Exemplo 19.1 ===")
    print("Gini pre:", round(r1["gini_pre"], 4), "Regressivo:", round(r1["gini_reg"], 4), "Reforma:", round(r1["gini_ref"], 4))
    print("Eff reg (%):", [round(x, 2) for x in r1["eff_reg"]])
    print("Net reg:", [round(x, 3) for x in r1["net_reg"]])
    print("Lorenz pre:", [round(x, 4) for x in r1["lorenz_pre"]])
    print("Lorenz reg:", [round(x, 4) for x in r1["lorenz_reg"]])
    print("Eff ref (%):", [round(x, 2) for x in r1["eff_ref"]])
    print("Net ref:", [round(x, 3) for x in r1["net_ref"]])
    print("Lorenz ref:", [round(x, 4) for x in r1["lorenz_ref"]])
    print("Load reg (%):", round(r1["load_reg_pct"], 2), "Load ref (%):", round(r1["load_ref_pct"], 2))

    print("\n=== Presets Lab 19 ===")
    for name, args in [
        ("status_quo", ("status_quo", 48, 0, 12)),
        ("dual_vat_cashback", ("dual_vat_cashback", 42, 70, 14)),
        ("progressive_ir", ("progressive_ir", 30, 60, 26)),
    ]:
        res = simulate_widget_preset(*args)
        print(name, {k: round(v, 4) for k, v in res.items()})

    print("\n=== Exercicio 1 (warmup) ===")
    print({k: round(v, 3) for k, v in ex_19_2().items()})

    print("\n=== Exercicio 2 (fading) ===")
    r3 = ex_19_3()
    print("Gini pre:", round(r3["gini_pre"], 4), "Gini post:", round(r3["gini_post"], 4), "Delta pp:", round(r3["delta_pp"], 3))
    print("Net:", [round(x, 3) for x in r3["net"]])
    print("Lorenz pre:", [round(x, 4) for x in r3["lorenz_pre"]])
    print("Lorenz post:", [round(x, 4) for x in r3["lorenz_post"]])

    print("\n=== Exercicio 3 (application) ===")
    print({k: round(v, 3) for k, v in ex_19_4().items()})
    print("\nTodos os testes de cap19_verify.py passaram com sucesso.")


if __name__ == "__main__":
    main()
