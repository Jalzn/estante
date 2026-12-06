"""Verificação computacional dos modelos, exemplos e exercícios do Capítulo 20.

Cobre:
- Modelo canônico de Diamond–Dybvig com utilidade CRRA e custo de liquidação (L <= 1);
- Cálculo do contrato ótimo (c1*, c2*), fração crítica de corrida f_crit e insolvência f_insolv;
- Verificação da propriedade de monotonicidade df_crit/dL > 0 e equilíbrio de corrida;
- Exemplo 20.1 (equilíbrios múltiplos e matriz de pagamentos);
- Exemplo 20.2 (descasamento de taxas de juros, duração modificada e marcação a mercado);
- Exercícios 20.1, 20.2, 20.3, 20.4 e 20.5.
"""

import math
import numpy as np


def dd_crra_optimal(lam: float, R: float, L: float, gamma: float):
    """Calcula a alocação ótima (c1*, c2*) no modelo Diamond–Dybvig com CRRA."""
    assert 0.0 < lam < 1.0
    assert R > L > 0.0
    assert gamma > 1.0
    ratio = (L / R) ** (1.0 - 1.0 / gamma)
    c1 = L / (lam + (1.0 - lam) * ratio)
    c2 = ((R / L) ** (1.0 / gamma)) * c1
    return c1, c2


def dd_c2_given_f(f: float, c1: float, R: float, L: float) -> float:
    """Pagamento em t=2 para depositantes pacientes dada fração f que saca em t=1."""
    if f >= 1.0:
        return 0.0
    rem = 1.0 - (f * c1) / L
    if rem <= 0.0:
        return 0.0
    return (rem * R) / (1.0 - f)


def dd_thresholds(c1: float, R: float, L: float):
    """Retorna (f_crit, f_insolv) para contrato c1, retorno R e liquidação L."""
    f_crit = (L * (R - c1)) / (c1 * (R - L))
    f_insolv = L / c1
    return f_crit, f_insolv


def crra_utility(c: float, gamma: float) -> float:
    """Utilidade CRRA u(c) = c^(1-gamma) / (1-gamma) para gamma > 1."""
    return (c ** (1.0 - gamma)) / (1.0 - gamma)


def ex_20_1():
    """Exemplo 20.1: Diamond–Dybvig com lambda=0,25, R=1,50, L=0,80, gamma=2."""
    lam, R, L, gamma = 0.25, 1.50, 0.80, 2.0
    c1, c2 = dd_crra_optimal(lam, R, L, gamma)
    f_crit, f_insolv = dd_thresholds(c1, R, L)

    # Restrição de recursos em t=0..2: lam*c1/L + (1-lam)*c2/R == 1
    res_check = (lam * c1) / L + ((1.0 - lam) * c2) / R
    assert math.isclose(res_check, 1.0, rel_tol=1e-12)

    # Condição de primeira ordem: u'(c1) == (R/L) u'(c2)
    lhs_cpo = c1 ** (-gamma)
    rhs_cpo = (R / L) * (c2 ** (-gamma))
    assert math.isclose(lhs_cpo, rhs_cpo, rel_tol=1e-12)

    # Conferência numérica explícita
    assert math.isclose(c1, 1.002855, abs_tol=1e-5)
    assert math.isclose(c2, 1.373216, abs_tol=1e-5)
    assert math.isclose(f_crit, 0.566548, abs_tol=1e-5)
    assert math.isclose(f_insolv, 0.797723, abs_tol=1e-5)

    # Verificar que c2(f_crit) == c1
    assert math.isclose(dd_c2_given_f(f_crit, c1, R, L), c1, rel_tol=1e-12)
    # Verificar que c1 > 1 > L e c2 < R e c2 > c1
    assert L < 1.0 < c1 < c2 < R
    # Verificar ganho de bem-estar frente à autarquia
    u_bank = lam * crra_utility(c1, gamma) + (1.0 - lam) * crra_utility(c2, gamma)
    u_aut = lam * crra_utility(L, gamma) + (1.0 - lam) * crra_utility(R, gamma)
    assert u_bank > u_aut

    # Pagamento esperado em t=1 sob corrida total (f=1): probabilidade L/c1 recebe c1 -> esperado = L
    p_receber_corrida = L / c1
    expected_run_payoff = p_receber_corrida * c1
    assert math.isclose(p_receber_corrida, 0.797723, abs_tol=1e-5)
    assert math.isclose(expected_run_payoff, L, rel_tol=1e-12)

    # Cenário intermediário f = 0,50 (< f_crit) e f = 0,65 (> f_crit)
    c2_at_50 = dd_c2_given_f(0.50, c1, R, L)
    c2_at_65 = dd_c2_given_f(0.65, c1, R, L)
    assert math.isclose(c2_at_50, 1.119647, abs_tol=1e-5)
    assert c2_at_50 > c1
    assert math.isclose(c2_at_65, 0.793630, abs_tol=1e-5)
    assert c2_at_65 < c1

    print(
        f"[ex_20_1] OK: c1*={c1:.4f}, c2*={c2:.4f}, f_crit={f_crit:.4f}, "
        f"f_insolv={f_insolv:.4f}, c2(0,50)={c2_at_50:.4f}, c2(0,65)={c2_at_65:.4f}"
    )


def ex_20_2():
    """Exemplo 20.2: Descasamento de juros, duração modificada e marcação a mercado."""
    A0 = 100.0
    D0 = 92.0
    E0 = A0 - D0  # 8,0
    D_mod = 7.0
    delta_i = 0.02  # +2,0 p.p.

    delta_A_pct = -D_mod * delta_i  # -0,14 (-14%)
    delta_A = A0 * delta_A_pct      # -14,0
    A_mkt = A0 + delta_A            # 86,0
    E_mkt = A_mkt - D0              # -6,0 (insolvência econômica!)

    assert math.isclose(delta_A_pct, -0.14, abs_tol=1e-12)
    assert math.isclose(A_mkt, 86.0, abs_tol=1e-12)
    assert math.isclose(E_mkt, -6.0, abs_tol=1e-12)

    # Se 40% dos depósitos são sacados (36,8), o banco precisa vender 36,8 a valor de mercado.
    # Como cada 1,00 de valor facial vale 0,86 no mercado, o valor facial vendido é 36,8 / 0,86.
    saque = 0.40 * D0  # 36,8
    valor_facial_vendido = saque / 0.86
    perda_realizada = valor_facial_vendido - saque
    E_contabil_pos_saque = E0 - perda_realizada

    assert math.isclose(saque, 36.8, abs_tol=1e-12)
    assert math.isclose(valor_facial_vendido, 42.790698, abs_tol=1e-5)
    assert math.isclose(perda_realizada, 5.990698, abs_tol=1e-5)
    assert math.isclose(E_contabil_pos_saque, 2.009302, abs_tol=1e-5)

    # Passo faded: aumento crítico de juros que zera o patrimônio econômico (E_mkt = 0)
    delta_i_crit = E0 / (A0 * D_mod)  # 8 / 700 = 0,01142857... (1,14 p.p.)
    assert math.isclose(delta_i_crit, 8.0 / 700.0, abs_tol=1e-12)
    assert math.isclose(delta_i_crit * 100.0, 1.142857, abs_tol=1e-5)

    print(
        f"[ex_20_2] OK: A_mkt={A_mkt:.2f}, E_mkt={E_mkt:.2f}, "
        f"perda_realizada={perda_realizada:.2f}, delta_i_crit={delta_i_crit*100:.2f} p.p."
    )


def ex_20_1_exercicio():
    """Exercício 1 (warmup): banco Diamond–Dybvig com contrato fixo c1 = 1,05."""
    lam, R, L, c1 = 0.30, 1.40, 0.85, 1.05
    c2_normal = dd_c2_given_f(lam, c1, R, L)
    f_crit, f_insolv = dd_thresholds(c1, R, L)

    # Verificação manual:
    # 1 - 0,30*1,05/0,85 = 1 - 0,315/0,85 = 0,535/0,85
    # c2 = (0,535/0,85) * 1,40 / 0,70 = (0,535/0,85) * 2 = 1,07 / 0,85 = 1,2588235...
    assert math.isclose(c2_normal, 1.07 / 0.85, rel_tol=1e-12)
    assert math.isclose(c2_normal, 1.258824, abs_tol=1e-5)
    assert math.isclose(f_crit, (0.85 * 0.35) / (1.05 * 0.55), rel_tol=1e-12)
    assert math.isclose(f_crit, 0.515152, abs_tol=1e-5)
    assert math.isclose(f_insolv, 0.85 / 1.05, rel_tol=1e-12)
    assert math.isclose(f_insolv, 0.809524, abs_tol=1e-5)
    assert lam < f_crit < f_insolv < 1.0
    assert c2_normal > c1

    print(
        f"[ex_20_1_exercicio] OK: c2(lam)={c2_normal:.4f}, "
        f"f_crit={f_crit:.4f}, f_insolv={f_insolv:.4f}"
    )


def ex_20_2_exercicio():
    """Exercício 2 (fading): otimização CRRA com gamma=3, lam=0,20, R=1,60, L=0,90."""
    lam, R, L, gamma = 0.20, 1.60, 0.90, 3.0
    c1, c2 = dd_crra_optimal(lam, R, L, gamma)
    f_crit, f_insolv = dd_thresholds(c1, R, L)

    u_bank = lam * crra_utility(c1, gamma) + (1.0 - lam) * crra_utility(c2, gamma)
    u_aut = lam * crra_utility(L, gamma) + (1.0 - lam) * crra_utility(R, gamma)

    # Equivalente certo (certainty equivalent) para interpretação intuitiva
    ce_bank = ((1.0 - gamma) * u_bank) ** (1.0 / (1.0 - gamma))
    ce_aut = ((1.0 - gamma) * u_aut) ** (1.0 / (1.0 - gamma))

    assert math.isclose(c1, 1.207833, abs_tol=1e-5)
    assert math.isclose(c2, 1.463185, abs_tol=1e-5)
    assert math.isclose(f_crit, 0.417454, abs_tol=1e-5)
    assert math.isclose(f_insolv, 0.745136, abs_tol=1e-5)
    assert u_bank > u_aut
    assert math.isclose(u_bank, -0.255383, abs_tol=1e-5)
    assert math.isclose(u_aut, -0.279707, abs_tol=1e-5)
    assert math.isclose(ce_bank, 1.399230, abs_tol=1e-5)
    assert math.isclose(ce_aut, 1.337006, abs_tol=1e-5)

    print(
        f"[ex_20_2_exercicio] OK: c1*={c1:.4f}, c2*={c2:.4f}, "
        f"f_crit={f_crit:.4f}, u_bank={u_bank:.4f} > u_aut={u_aut:.4f}, "
        f"CE: {ce_bank:.4f} vs {ce_aut:.4f}"
    )


def ex_20_3_exercicio():
    """Exercício 3 (application): choque de juros + fire sale vs. emprestador de última instância."""
    A0 = 200.0
    D0 = 184.0
    E0 = A0 - D0  # 16,0
    D_mod = 5.0
    delta_i = 0.012  # +1,2 p.p. -> perda de 6,0% = 12,0 milhões
    A_mkt = A0 * (1.0 - D_mod * delta_i)  # 188,0 milhões
    E_mkt = A_mkt - D0                    # +4,0 milhões (SOLVENTE!)

    assert math.isclose(A_mkt, 188.0, abs_tol=1e-12)
    assert math.isclose(E_mkt, 4.0, abs_tol=1e-12)

    # Corrida de 50% dos depósitos = 92,0 milhões em saques.
    # Sem LOLR, venda forçada (fire sale) com deságio adicional de 6% sobre o valor de mercado:
    # cada 1,00 de valor de mercado gera apenas 0,94 em caixa.
    saque = 0.50 * D0  # 92,0
    desagio_fire_sale = 0.06
    valor_mkt_vendido = saque / (1.0 - desagio_fire_sale)  # 92 / 0,94 = 97,87234...
    perda_fire_sale = valor_mkt_vendido - saque            # 5,87234...
    E_pos_fire_sale = E_mkt - perda_fire_sale              # 4,0 - 5,87234 = -1,87234 (INSOLVENTE!)

    assert math.isclose(saque, 92.0, abs_tol=1e-12)
    assert math.isclose(valor_mkt_vendido, 97.872340, abs_tol=1e-5)
    assert math.isclose(perda_fire_sale, 5.872340, abs_tol=1e-5)
    assert math.isclose(E_pos_fire_sale, -1.872340, abs_tol=1e-5)

    # Com Emprestador de Última Instância (Regra de Bagehot):
    # O Banco Central empresta 92,0 milhões contra colateral avaliado a valor de mercado normal (188,0 disponíveis).
    # O banco evita o fire sale e preserva E_mkt = +4,0 milhões (descontado apenas o custo de juros penalizadores de curto prazo).
    cobertura_colateral = A_mkt / saque  # 188 / 92 = 2,0435x
    assert math.isclose(cobertura_colateral, 2.043478, abs_tol=1e-5)

    print(
        f"[ex_20_3_exercicio] OK: A_mkt={A_mkt:.2f}, E_mkt={E_mkt:.2f}, "
        f"perda_fire_sale={perda_fire_sale:.2f}, E_pos_fire_sale={E_pos_fire_sale:.2f}, "
        f"cobertura_colateral={cobertura_colateral:.2f}x"
    )


def ex_20_4_exercicio():
    """Exercício 4 (proof): checagem simbólica/numérica de df_crit/dL > 0."""
    # f_crit(L) = L(R - c1) / [c1(R - L)]
    # Derivada analítica em relação a L (mantendo c1 e R fixos):
    # df_crit/dL = [(R - c1)/c1] * [ (R - L) - L(-1) ] / (R - L)^2 = R(R - c1) / [c1 (R - L)^2] > 0
    R = 1.50
    c1 = 1.05
    Ls = np.linspace(0.50, 1.00, 11)
    eps = 1e-7
    for L in Ls:
        f_plus = dd_thresholds(c1, R, L + eps)[0]
        f_minus = dd_thresholds(c1, R, L - eps)[0]
        deriv_num = (f_plus - f_minus) / (2.0 * eps)
        deriv_ana = (R * (R - c1)) / (c1 * ((R - L) ** 2))
        assert math.isclose(deriv_num, deriv_ana, rel_tol=1e-6)
        assert deriv_ana > 0.0

    # Comparar f_crit em L = 0,60 vs L = 1,00 para R = 1,50, c1 = 1,05
    f_low_L = dd_thresholds(c1, R, 0.60)[0]
    f_high_L = dd_thresholds(c1, R, 1.00)[0]
    assert math.isclose(f_low_L, 0.285714, abs_tol=1e-5)
    assert math.isclose(f_high_L, 0.857143, abs_tol=1e-5)
    assert f_high_L > f_low_L

    print(
        f"[ex_20_4_exercicio] OK: df_crit/dL > 0 verificada; "
        f"f_crit(L=0,60)={f_low_L:.4f}, f_crit(L=1,00)={f_high_L:.4f}"
    )


def ex_20_5_exercicio():
    """Exercício 5 (interleaved cap02 + cap18): Contas-T do redesconto (LOLR)."""
    # Banco comercial inicial: Ativo = Reservas(10) + Títulos(40) + Empréstimos(150) = 200
    # Passivo = Depósitos(180) + Patrimônio Líquido(20) = 200
    # Saque em papel-moeda / transferência interbancária de 30 -> Reservas caem em 30 (ficaria -20 sem LOLR).
    # BC concede empréstimo de redesconto de 30 contra colateral de 40 em títulos públicos.
    reservas_0, titulos_0, emprestimos_0 = 10.0, 40.0, 150.0
    depositos_0, pl_0 = 180.0, 20.0
    assert math.isclose(reservas_0 + titulos_0 + emprestimos_0, depositos_0 + pl_0)

    saque = 30.0
    redesconto = 30.0

    # Após saque + redesconto:
    # Banco comercial: Ativo = Reservas(10 + 30 - 30 = 10) + Títulos(40, dados em garantia) + Empréstimos(150) = 200
    # Passivo = Depósitos(150) + Empréstimo do BC(30) + PL(20) = 200
    reservas_1 = reservas_0 + redesconto - saque
    depositos_1 = depositos_0 - saque
    passivo_bc_1 = redesconto
    assert math.isclose(reservas_1 + titulos_0 + emprestimos_0, depositos_1 + passivo_bc_1 + pl_0)
    assert math.isclose(reservas_1, 10.0)

    # Banco Central (variação): Ativo (+30 empréstimos de liquidez) = Passivo (+30 base monetária: papel-moeda em circulação ou reservas de outros bancos)
    delta_ativo_bc = redesconto
    delta_passivo_bc = redesconto
    assert math.isclose(delta_ativo_bc, delta_passivo_bc)

    print("[ex_20_5_exercicio] OK: Contas-T de redesconto (LOLR) fechadas com precisão exata.")


if __name__ == "__main__":
    ex_20_1()
    ex_20_2()
    ex_20_1_exercicio()
    ex_20_2_exercicio()
    ex_20_3_exercicio()
    ex_20_4_exercicio()
    ex_20_5_exercicio()
    print("Todas as verificações do cap20 passaram com sucesso!")
