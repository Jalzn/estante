"""Verificação computacional dos cálculos do Capítulo 03 (cap03.yaml).

Compatível com Python 3.9+ e NumPy 2.0+.
Valida os cenários estilizados de representatividade eleitoral sob a
Constituição de 1891 e de assimetria fiscal estadual no federalismo
oligárquico da Primeira República.
"""

from typing import Dict
import numpy as np


def ex_3_1() -> Dict[str, float]:
    """Exemplo trabalhado 3.1: base eleitoral e assimetria fiscal estadual."""
    # Parte A: Base eleitoral estilizada (ordem de grandeza do Censo de 1920)
    pop_total = 30_000_000.0
    frac_homens = 0.50
    frac_adultos_entre_homens = 0.45
    taxa_alfabetizacao_homens_adultos = 0.30
    taxa_comparecimento = 0.40

    homens = pop_total * frac_homens
    homens_adultos = homens * frac_adultos_entre_homens
    alistaveis = homens_adultos * taxa_alfabetizacao_homens_adultos
    votantes = alistaveis * taxa_comparecimento

    pct_alistaveis = 100.0 * alistaveis / pop_total
    pct_votantes = 100.0 * votantes / pop_total

    assert np.isclose(homens, 15_000_000.0)
    assert np.isclose(homens_adultos, 6_750_000.0)
    assert np.isclose(alistaveis, 2_025_000.0)
    assert np.isclose(votantes, 810_000.0)
    assert np.isclose(pct_alistaveis, 6.75)
    assert np.isclose(pct_votantes, 2.70)

    # Parte B: Assimetria fiscal estadual sob alíquota de 9% nas exportações
    aliquota_exp = 0.09
    exp_a = 400_000.0   # contos de réis
    pop_a_mil = 4_500.0  # milhares de habitantes (4,5 milhões)
    exp_b = 30_000.0    # contos de réis
    pop_b_mil = 2_500.0  # milhares de habitantes (2,5 milhões)

    rec_a = aliquota_exp * exp_a
    rec_b = aliquota_exp * exp_b
    rec_pc_a = rec_a / pop_a_mil
    rec_pc_b = rec_b / pop_b_mil
    razao_pc = rec_pc_a / rec_pc_b

    assert np.isclose(rec_a, 36_000.0)
    assert np.isclose(rec_b, 2_700.0)
    assert np.isclose(rec_pc_a, 8.00)
    assert np.isclose(rec_pc_b, 1.08)
    assert np.isclose(razao_pc, 7.4074074074, atol=1e-6)

    # Passo faded: choque de -40% nas exportações do Estado A
    queda_exp = 0.40
    exp_a_pos = exp_a * (1.0 - queda_exp)
    rec_a_pos = aliquota_exp * exp_a_pos
    rec_pc_a_pos = rec_a_pos / pop_a_mil
    perda_rec_a = rec_a - rec_a_pos
    razao_pc_pos = rec_pc_a_pos / rec_pc_b

    assert np.isclose(exp_a_pos, 240_000.0)
    assert np.isclose(rec_a_pos, 21_600.0)
    assert np.isclose(rec_pc_a_pos, 4.80)
    assert np.isclose(perda_rec_a, 14_400.0)
    assert np.isclose(razao_pc_pos, 4.4444444444, atol=1e-6)

    return {
        "alistaveis": alistaveis,
        "votantes": votantes,
        "pct_alistaveis": pct_alistaveis,
        "pct_votantes": pct_votantes,
        "rec_a": rec_a,
        "rec_b": rec_b,
        "rec_pc_a": rec_pc_a,
        "rec_pc_b": rec_pc_b,
        "razao_pc": razao_pc,
        "rec_a_pos": rec_a_pos,
        "rec_pc_a_pos": rec_pc_a_pos,
        "perda_rec_a": perda_rec_a,
        "razao_pc_pos": razao_pc_pos,
    }


def ex_3_2() -> Dict[str, float]:
    """Exercício 1 (warmup): sensibilidade da participação eleitoral à alfabetização."""
    pop_total = 30_000_000.0
    frac_homens = 0.50
    frac_adultos = 0.45
    taxa_alfab_nova = 0.60
    taxa_comp = 0.40

    alistaveis_novo = pop_total * frac_homens * frac_adultos * taxa_alfab_nova
    votantes_novo = alistaveis_novo * taxa_comp
    pct_alistaveis_novo = 100.0 * alistaveis_novo / pop_total
    pct_votantes_novo = 100.0 * votantes_novo / pop_total

    # Cenário adicional: inclusão do voto feminino com alfabetização de 30%
    alistaveis_com_mulheres = pop_total * 1.0 * frac_adultos * 0.30
    votantes_com_mulheres = alistaveis_com_mulheres * taxa_comp
    pct_votantes_com_mulheres = 100.0 * votantes_com_mulheres / pop_total

    assert np.isclose(alistaveis_novo, 4_050_000.0)
    assert np.isclose(votantes_novo, 1_620_000.0)
    assert np.isclose(pct_alistaveis_novo, 13.50)
    assert np.isclose(pct_votantes_novo, 5.40)
    assert np.isclose(alistaveis_com_mulheres, 4_050_000.0)
    assert np.isclose(votantes_com_mulheres, 1_620_000.0)
    assert np.isclose(pct_votantes_com_mulheres, 5.40)

    return {
        "alistaveis_novo": alistaveis_novo,
        "votantes_novo": votantes_novo,
        "pct_alistaveis_novo": pct_alistaveis_novo,
        "pct_votantes_novo": pct_votantes_novo,
        "pct_votantes_com_mulheres": pct_votantes_com_mulheres,
    }


def ex_3_3() -> Dict[str, float]:
    """Exercício 2 (fading): choque externo simultâneo na receita federal e estadual."""
    # Receita federal estilizada (65% dependente de imposto de importação)
    rec_fed_total_0 = 1_000_000.0
    rec_fed_imp_0 = 650_000.0
    rec_fed_outras_0 = 350_000.0

    # Receita do Estado A (75% dependente de imposto de exportação)
    rec_est_total_0 = 48_000.0
    rec_est_exp_0 = 36_000.0
    rec_est_outras_0 = 12_000.0

    # Choque de 1929-1930: -45% importações, -40% exportações, -10% demais tributos
    queda_imp = 0.45
    queda_exp = 0.40
    queda_outras = 0.10

    rec_fed_imp_1 = rec_fed_imp_0 * (1.0 - queda_imp)
    rec_fed_outras_1 = rec_fed_outras_0 * (1.0 - queda_outras)
    rec_fed_total_1 = rec_fed_imp_1 + rec_fed_outras_1
    var_pct_fed = 100.0 * (rec_fed_total_1 - rec_fed_total_0) / rec_fed_total_0

    rec_est_exp_1 = rec_est_exp_0 * (1.0 - queda_exp)
    rec_est_outras_1 = rec_est_outras_0 * (1.0 - queda_outras)
    rec_est_total_1 = rec_est_exp_1 + rec_est_outras_1
    var_pct_est = 100.0 * (rec_est_total_1 - rec_est_total_0) / rec_est_total_0

    assert np.isclose(rec_fed_imp_1, 357_500.0)
    assert np.isclose(rec_fed_outras_1, 315_000.0)
    assert np.isclose(rec_fed_total_1, 672_500.0)
    assert np.isclose(var_pct_fed, -32.75)

    assert np.isclose(rec_est_exp_1, 21_600.0)
    assert np.isclose(rec_est_outras_1, 10_800.0)
    assert np.isclose(rec_est_total_1, 32_400.0)
    assert np.isclose(var_pct_est, -32.50)

    return {
        "rec_fed_total_1": rec_fed_total_1,
        "var_pct_fed": var_pct_fed,
        "rec_est_total_1": rec_est_total_1,
        "var_pct_est": var_pct_est,
    }


def main() -> None:
    r1 = ex_3_1()
    r2 = ex_3_2()
    r3 = ex_3_3()
    print("cap03_verify.py: todos os testes passaram com sucesso.")
    print("ex_3_1:", r1)
    print("ex_3_2:", r2)
    print("ex_3_3:", r3)


if __name__ == "__main__":
    main()
