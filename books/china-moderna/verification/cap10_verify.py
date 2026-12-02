#!/usr/bin/env python3
"""Verificação computacional dos exemplos e exercícios do Capítulo 10 (china-moderna)."""

from __future__ import annotations


def score_cadre(
    g: float, e: float, d: float, w_g: float, w_e: float, w_d: float
) -> float:
    """Calcula a pontuação composta sintética do dirigente na Equação (10.1)."""
    return w_g * g + w_e * e - w_d * d


def ex_torneio_cadres() -> None:
    """Valida o Exemplo 10.1 (modelo sintético/ilustrativo): torneio entre prefeitos A e B."""
    # Perfis sintéticos (escala 0 a 100)
    g_a, e_a, d_a = 90.0, 30.0, 80.0
    g_b, e_b, d_b = 66.0, 78.0, 20.0

    # Regime 1: foco no PIB (w_g = 0,80; w_e = 0,20; w_d = 0,10)
    w_g1, w_e1, w_d1 = 0.80, 0.20, 0.10
    assert abs((w_g1 + w_e1) - 1.0) < 1e-12
    s_a1 = score_cadre(g_a, e_a, d_a, w_g1, w_e1, w_d1)
    s_b1 = score_cadre(g_b, e_b, d_b, w_g1, w_e1, w_d1)
    assert abs(s_a1 - 70.0) < 1e-12
    assert abs(s_b1 - 66.4) < 1e-12
    assert abs((s_a1 - s_b1) - 3.6) < 1e-12
    assert s_a1 > s_b1  # Prefeito A vence no Regime 1

    # Regime 2: recalibração qualidade/dívida/ambiente (w_g = 0,45; w_e = 0,55; w_d = 0,50)
    w_g2, w_e2, w_d2 = 0.45, 0.55, 0.50
    assert abs((w_g2 + w_e2) - 1.0) < 1e-12
    s_a2 = score_cadre(g_a, e_a, d_a, w_g2, w_e2, w_d2)
    s_b2 = score_cadre(g_b, e_b, d_b, w_g2, w_e2, w_d2)
    assert abs(s_a2 - 17.0) < 1e-12
    assert abs(s_b2 - 62.6) < 1e-12
    assert abs((s_b2 - s_a2) - 45.6) < 1e-12
    assert s_b2 > s_a2  # Prefeito B vence no Regime 2

    # Passo 3 (faded): limiar crítico w_d* mantendo w_g = 0,80 e w_e = 0,20
    pos_a = w_g1 * g_a + w_e1 * e_a
    pos_b = w_g1 * g_b + w_e1 * e_b
    assert abs(pos_a - 78.0) < 1e-12
    assert abs(pos_b - 68.4) < 1e-12
    w_d_star = (pos_a - pos_b) / (d_a - d_b)
    assert abs(w_d_star - 0.16) < 1e-12

    # Confirma empate exato em w_d = 0,16
    s_a_star = score_cadre(g_a, e_a, d_a, w_g1, w_e1, w_d_star)
    s_b_star = score_cadre(g_b, e_b, d_b, w_g1, w_e1, w_d_star)
    assert abs(s_a_star - 65.2) < 1e-12
    assert abs(s_b_star - 65.2) < 1e-12


def ex_10_02() -> None:
    """Valida o Exercício 2 (fading): introdução do Município C no torneio sintético."""
    g_a, e_a, d_a = 90.0, 30.0, 80.0
    g_b, e_b, d_b = 66.0, 78.0, 20.0
    g_c, e_c, d_c = 80.0, 65.0, 35.0

    # Regime 1 (w_g = 0,80; w_e = 0,20; w_d = 0,10)
    s_a1 = score_cadre(g_a, e_a, d_a, 0.80, 0.20, 0.10)
    s_b1 = score_cadre(g_b, e_b, d_b, 0.80, 0.20, 0.10)
    s_c1 = score_cadre(g_c, e_c, d_c, 0.80, 0.20, 0.10)
    assert abs(s_c1 - 73.5) < 1e-12
    assert abs((s_c1 - s_a1) - 3.5) < 1e-12
    assert s_c1 > s_a1 > s_b1

    # Regime 2 (w_g = 0,45; w_e = 0,55; w_d = 0,50)
    s_a2 = score_cadre(g_a, e_a, d_a, 0.45, 0.55, 0.50)
    s_b2 = score_cadre(g_b, e_b, d_b, 0.45, 0.55, 0.50)
    s_c2 = score_cadre(g_c, e_c, d_c, 0.45, 0.55, 0.50)
    assert abs(s_c2 - 54.25) < 1e-12
    assert abs((s_b2 - s_c2) - 8.35) < 1e-12
    assert s_b2 > s_c2 > s_a2


def ex_10_04() -> None:
    """Valida a derivação algébrica do Exercício 4 (proof): limiar crítico w_d*(w_g)."""
    g_a, e_a, d_a = 90.0, 30.0, 80.0
    g_b, e_b, d_b = 66.0, 78.0, 20.0
    dg = g_a - g_b  # 24
    de = e_a - e_b  # -48
    dd = d_a - d_b  # 60

    assert abs(dg - 24.0) < 1e-12
    assert abs(de - (-48.0)) < 1e-12
    assert abs(dd - 60.0) < 1e-12

    def w_d_star(w_g: float) -> float:
        return (w_g * dg + (1.0 - w_g) * de) / dd

    # Verificação nos dois pontos citados na solução
    assert abs(w_d_star(0.80) - 0.16) < 1e-12
    assert abs(w_d_star(0.70) - 0.04) < 1e-12

    # Inclinação dw_d* / dw_g = (dg - de) / dd = (24 - (-48)) / 60 = 72 / 60 = 1,2
    slope = (dg - de) / dd
    assert abs(slope - 1.2) < 1e-12
    assert abs((w_d_star(0.80) - w_d_star(0.70)) / 0.10 - slope) < 1e-12

    # Valor mínimo de w_g para que exista w_d* > 0: w_g > -de / (dg - de) = 48 / 72 = 2/3
    w_g_min = -de / (dg - de)
    assert abs(w_g_min - (2.0 / 3.0)) < 1e-12
    assert abs(w_d_star(w_g_min)) < 1e-12
    assert abs(round(w_g_min * 100.0, 1) - 66.7) < 1e-12

    # Confirma que em w_g = 0,65 (< 2/3) e w_d = 0, B já vence A
    s_a_zero = score_cadre(g_a, e_a, d_a, 0.65, 0.35, 0.0)
    s_b_zero = score_cadre(g_b, e_b, d_b, 0.65, 0.35, 0.0)
    assert abs(s_a_zero - 69.0) < 1e-12
    assert abs(s_b_zero - 70.2) < 1e-12
    assert s_b_zero > s_a_zero


def main() -> None:
    ex_torneio_cadres()
    ex_10_02()
    ex_10_04()
    print("cap10_verify.py: todas as asserções passaram com sucesso.")


if __name__ == "__main__":
    main()
