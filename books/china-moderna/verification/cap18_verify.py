#!/usr/bin/env python3
"""Verificação computacional dos exemplos e exercícios do Capítulo 18 (china-moderna)."""

from __future__ import annotations


def urban_hukou_consumption(
    u_hukou: float,
    delta_u: float,
    y_u: float,
    y_m: float,
    y_r: float,
    s_u: float,
    s_m: float,
    s_r: float,
) -> tuple[float, float, float]:
    """Calcula renda média, consumo médio e razão C/Yd (Eq. 18.1) para 3 grupos populacionais.

    Parâmetros:
      u_hukou: fração urbana com hukou local
      delta_u: fração urbana residente sem hukou local (u_res - u_hukou)
      y_u, y_m, y_r: rendas disponíveis per capita (mil RMB/ano)
      s_u, s_m, s_r: taxas médias de poupança de cada grupo (decimal)

    Retorna:
      (y_mean, c_mean, c_over_y)
    """
    u_res = u_hukou + delta_u
    r_share = 1.0 - u_res
    assert u_hukou >= 0.0 and delta_u >= 0.0 and r_share >= 0.0
    assert abs((u_hukou + delta_u + r_share) - 1.0) < 1e-12

    y_mean = u_hukou * y_u + delta_u * y_m + r_share * y_r
    c_mean = (
        u_hukou * (1.0 - s_u) * y_u
        + delta_u * (1.0 - s_m) * y_m
        + r_share * (1.0 - s_r) * y_r
    )
    return y_mean, c_mean, c_mean / y_mean


def ex_decomposicao_urbanizacao_hukou() -> None:
    """Valida o Exemplo 18.1 (calibrado/sintético): hiato de urbanização e reforma parcial do hukou."""
    n_total = 1410.0  # milhões de habitantes
    u_res = 0.66
    u_hukou = 0.48
    delta_u = u_res - u_hukou  # 0,18
    r_share = 1.0 - u_res      # 0,34

    assert abs(delta_u - 0.18) < 1e-12
    assert abs(r_share - 0.34) < 1e-12

    # Contingentes populacionais (milhões)
    n_u = u_hukou * n_total   # 676,8 milhões
    n_m = delta_u * n_total   # 253,8 milhões
    n_r = r_share * n_total   # 479,4 milhões
    assert abs(n_u - 676.8) < 1e-9
    assert abs(n_m - 253.8) < 1e-9
    assert abs(n_r - 479.4) < 1e-9
    assert abs((n_u + n_m + n_r) - n_total) < 1e-9

    # Parâmetros sintéticos/calibrados de renda (mil RMB) e poupança
    y_u, y_m, y_r = 52.0, 36.0, 21.0
    s_u, s_m, s_r = 0.28, 0.42, 0.25

    # Passo 1 — Linha de base
    y0, c0, ratio0 = urban_hukou_consumption(u_hukou, delta_u, y_u, y_m, y_r, s_u, s_m, s_r)
    assert abs(y0 - 38.58) < 1e-9
    assert abs(c0 - 27.0846) < 1e-9
    assert abs(ratio0 - (27.0846 / 38.58)) < 1e-12
    assert abs(ratio0 * 100.0 - 70.20373250388802) < 1e-9

    yd_total_0 = y0 * n_total  # bilhões de RMB (= 54.397,8 bi)
    c_total_0 = c0 * n_total   # bilhões de RMB (= 38.189,286 bi)
    assert abs(yd_total_0 - 54397.8) < 1e-6
    assert abs(c_total_0 - 38189.286) < 1e-6

    # Passo 2 — Reforma parcial pura de proteção social: metade dos migrantes (delta = 0,09 = 126,9 milhões)
    # reduz poupança de 42% para 28%, mantendo y_m = 36,0 mil RMB constante
    delta_int = 0.09
    n_int = delta_int * n_total
    assert abs(n_int - 126.9) < 1e-9

    dc_pure = delta_int * ((1.0 - s_u) - (1.0 - s_m)) * y_m  # 0,4536 mil RMB
    assert abs(dc_pure - 0.4536) < 1e-12
    c1 = c0 + dc_pure
    assert abs(c1 - 27.5382) < 1e-9

    c_gain_pure_bi = dc_pure * n_total  # 639,576 bilhões de RMB
    assert abs(c_gain_pure_bi - 639.576) < 1e-6

    ratio1 = c1 / y0
    assert abs(ratio1 * 100.0 - 71.37947122861586) < 1e-9
    assert abs((ratio1 - ratio0) * 100.0 - 1.1757387247278382) < 1e-9
    assert abs(((c1 - c0) / c0) * 100.0 - 1.6747524423473116) < 1e-9

    # Passo 3 (faded) — Proteção social + fechamento de metade do hiato salarial (y_m' = 44,0 mil RMB)
    y_m_new = 44.0
    dy_step3 = delta_int * (y_m_new - y_m)  # 0,72 mil RMB
    y2 = y0 + dy_step3
    assert abs(dy_step3 - 0.72) < 1e-12
    assert abs(y2 - 39.30) < 1e-9

    c_migr_before = (1.0 - s_m) * y_m      # 20,88 mil RMB
    c_migr_after = (1.0 - s_u) * y_m_new   # 31,68 mil RMB
    assert abs(c_migr_before - 20.88) < 1e-12
    assert abs(c_migr_after - 31.68) < 1e-12
    assert abs((c_migr_after - c_migr_before) - 10.80) < 1e-12

    dc_step3 = delta_int * (c_migr_after - c_migr_before)  # 0,972 mil RMB
    assert abs(dc_step3 - 0.972) < 1e-12
    c2 = c0 + dc_step3
    assert abs(c2 - 28.0566) < 1e-9

    c_gain_step3_bi = dc_step3 * n_total  # 1.370,52 bilhões de RMB
    assert abs(c_gain_step3_bi - 1370.52) < 1e-6
    assert abs(((c2 - c0) / c0) * 100.0 - 3.5887552336013825) < 1e-9
    assert abs((c2 / y2) * 100.0 - 71.39083969465649) < 1e-9


def ex_18_01() -> None:
    """Valida o Exercício 1 (warmup): evolução do hiato de urbanização entre 2000 e 2023."""
    # Dados estilizados/calibrados (milhões de habitantes)
    n_2000, u_res_2000, u_huk_2000 = 1267.0, 0.362, 0.261
    n_2023, u_res_2023, u_huk_2023 = 1410.0, 0.662, 0.483

    gap_2000 = u_res_2000 - u_huk_2000  # 10,1 p.p.
    gap_2023 = u_res_2023 - u_huk_2023  # 17,9 p.p.
    assert abs(gap_2000 - 0.101) < 1e-12
    assert abs(gap_2023 - 0.179) < 1e-12
    assert abs((gap_2023 - gap_2000) * 100.0 - 7.8) < 1e-9

    pop_gap_2000 = gap_2000 * n_2000  # 127,967 milhões (~128,0 mi)
    pop_gap_2023 = gap_2023 * n_2023  # 252,390 milhões (~252,4 mi)
    assert abs(pop_gap_2000 - 127.967) < 1e-9
    assert abs(pop_gap_2023 - 252.39) < 1e-9

    growth_pct = ((pop_gap_2023 - pop_gap_2000) / pop_gap_2000) * 100.0  # +97,23%
    assert abs(growth_pct - 97.23053600000001) < 1e-4


def ex_18_02() -> None:
    """Valida o Exercício 2 (fading): contingente mínimo para elevar o consumo em 1 trilhão de RMB."""
    n_total = 1410.0
    n_m = 0.18 * n_total  # 253,8 milhões
    y_m = 36.0
    s_m, s_u = 0.42, 0.28

    gain_per_million_bi = ((1.0 - s_u) - (1.0 - s_m)) * y_m  # 5,04 bilhões de RMB por milhão de migrantes
    assert abs(gain_per_million_bi - 5.04) < 1e-12

    target_bi = 1000.0
    n_req = target_bi / gain_per_million_bi  # 198,4127 milhões
    delta_req_pct = (n_req / n_total) * 100.0  # 14,0718% da população total
    share_of_migrants_pct = (n_req / n_m) * 100.0  # 78,1768% dos migrantes urbanos sem hukou

    assert abs(n_req - 198.4126984126984) < 1e-9
    assert abs(delta_req_pct - 14.07182258246088) < 1e-9
    assert abs(share_of_migrants_pct - 78.17679212478267) < 1e-9


def ex_18_04() -> None:
    """Valida a verificação numérica do Exercício 4 (proof): condição de expansão de consumo via reforma hukou."""
    delta = 0.05
    y_m = 40.0
    y_u_prime = 40.0
    s_m = 0.40
    s_u = 0.30

    # Composição direta antes e depois (u_hukou=0,48, delta_u=0,18, y_u=52, y_r=21, s_r=0,25)
    # Isolando a variação da coorte transferida:
    dc_formula = delta * ((1.0 - s_u) * y_u_prime - (1.0 - s_m) * y_m)
    dc_simplified = delta * (s_m - s_u) * y_m
    assert abs(dc_formula - dc_simplified) < 1e-12
    assert abs(dc_formula - 0.20) < 1e-12  # +0,20 mil RMB = +200 RMB per capita

    # Caso de borda: se s_u == s_m e y_u_prime == y_m, dc == 0
    assert abs(delta * ((1.0 - s_m) * y_m - (1.0 - s_m) * y_m)) < 1e-12


def chart_series_cap18() -> None:
    """Valida as séries quantitativas dos gráficos cap18-chart-hiato-hukou e cap18-chart-pobreza-extrema."""
    # Gráfico 1: Hiato de urbanização residente vs. hukou urbano (1980–2023)
    years_hukou = ["1980", "1990", "2000", "2010", "2015", "2020", "2023"]
    u_res = [19.4, 26.4, 36.2, 49.9, 56.1, 63.9, 66.2]
    u_hukou = [17.0, 21.0, 26.1, 34.2, 39.9, 45.4, 48.3]
    assert len(years_hukou) == len(u_res) == len(u_hukou)

    gaps = [round(r - h, 1) for r, h in zip(u_res, u_hukou)]
    expected_gaps = [2.4, 5.4, 10.1, 15.7, 16.2, 18.5, 17.9]
    assert gaps == expected_gaps
    assert abs((u_res[0] - u_hukou[0]) - 2.4) < 1e-12
    assert abs((u_res[2] - u_hukou[2]) - 10.1) < 1e-12
    assert abs((u_res[-1] - u_hukou[-1]) - 17.9) < 1e-12

    # Ambas as séries crescem estritamente no período
    assert all(u_res[i] < u_res[i + 1] for i in range(len(u_res) - 1))
    assert all(u_hukou[i] < u_hukou[i + 1] for i in range(len(u_hukou) - 1))

    # Gráfico 2: Queda da pobreza extrema (1981–2019, US$ 1,90/dia PPC 2011)
    years_pov = ["1981", "1990", "1999", "2005", "2010", "2015", "2019"]
    pov_rate = [88.1, 83.1, 58.5, 32.9, 20.6, 2.9, 0.1]
    assert len(years_pov) == len(pov_rate)
    assert all(pov_rate[i] > pov_rate[i + 1] for i in range(len(pov_rate) - 1))

    total_drop_pp = pov_rate[0] - pov_rate[-1]  # 88,0 p.p.
    phase1_drop_pp = pov_rate[0] - pov_rate[4]  # 67,5 p.p. (1981–2010)
    phase2_drop_pp = pov_rate[4] - pov_rate[-1]  # 20,5 p.p. (2010–2019)
    assert abs(total_drop_pp - 88.0) < 1e-12
    assert abs(phase1_drop_pp - 67.5) < 1e-12
    assert abs(phase2_drop_pp - 20.5) < 1e-12


def main() -> None:
    ex_decomposicao_urbanizacao_hukou()
    ex_18_01()
    ex_18_02()
    ex_18_04()
    chart_series_cap18()
    print("OK: todas as verificacoes numericas do cap18 passaram com sucesso.")


if __name__ == "__main__":
    main()
