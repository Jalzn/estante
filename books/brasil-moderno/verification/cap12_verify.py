"""Verificação computacional dos cálculos do Capítulo 12 (cap12.yaml).

Compatível com Python 3.9+ e NumPy 2.0+.
Valida os cenários quantitativos de partilha federativa (FPE/FPM),
incentivos às contribuições sociais não partilhadas (COFINS/CSLL)
e quóruns constitucionais no presidencialismo de coalizão.
"""

from typing import Dict
import numpy as np


def ex_12_1() -> Dict[str, float]:
    """Exemplo trabalhado 12.1: Partilha federativa (FPE/FPM) vs. contribuições não partilhadas."""
    # Regra pós-1988 estilizada para IR e IPI (21,5% FPE + 22,5% FPM + 3,0% Fundos Regionais = 47,0%)
    fpe = 0.215
    fpm = 0.225
    fundos_reg = 0.030
    theta = fpe + fpm + fundos_reg  # 47% transferidos; União retém 53%
    retencao_uniao = 1.0 - theta

    # Meta de receita líquida adicional para a União: R$ 10,0 bilhões
    meta_liq_uniao = 10.0

    # Via A: arrecadar via impostos partilhados (IR / IPI)
    arrec_bruta_part = meta_liq_uniao / retencao_uniao
    transf_subnacionais_a = arrec_bruta_part * theta

    # Via B: arrecadar via contribuições sociais não partilhadas (COFINS / CSLL)
    arrec_bruta_contrib = meta_liq_uniao
    transf_subnacionais_b = 0.0

    # Passo faded: sobrecarga tributária bruta adicional sobre a economia e razão de esforço
    sobrecarga_bruta = arrec_bruta_part - arrec_bruta_contrib
    razao_esforco = arrec_bruta_part / arrec_bruta_contrib
    sobrecarga_pct = 100.0 * (razao_esforco - 1.0)

    assert np.isclose(theta, 0.47)
    assert np.isclose(retencao_uniao, 0.53)
    assert np.isclose(arrec_bruta_part, 18.8679245283, rtol=1e-6)
    assert np.isclose(transf_subnacionais_a, 8.8679245283, rtol=1e-6)
    assert np.isclose(arrec_bruta_contrib, 10.0)
    assert np.isclose(sobrecarga_bruta, 8.8679245283, rtol=1e-6)
    assert np.isclose(razao_esforco, 1.8867924528, rtol=1e-6)
    assert np.isclose(sobrecarga_pct, 88.6792452830, rtol=1e-6)

    return {
        "theta_pct": 100.0 * theta,
        "retencao_uniao_pct": 100.0 * retencao_uniao,
        "arrec_bruta_part": arrec_bruta_part,
        "transf_subnacionais_a": transf_subnacionais_a,
        "arrec_bruta_contrib": arrec_bruta_contrib,
        "sobrecarga_bruta": sobrecarga_bruta,
        "sobrecarga_pct": sobrecarga_pct,
    }


def ex_12_2() -> Dict[str, float]:
    """Exercício 1 (warmup): Impacto da elevação da partilha de IR/IPI sobre a União."""
    base_ir_ipi = 100.0  # R$ bilhões (cenário estilizado)
    theta_antes = 0.33   # regra pré-1988 estilizada
    theta_depois = 0.47  # regra pós-1988 (FPE + FPM + regionais)

    uniao_antes = base_ir_ipi * (1.0 - theta_antes)
    subnac_antes = base_ir_ipi * theta_antes

    uniao_depois = base_ir_ipi * (1.0 - theta_depois)
    subnac_depois = base_ir_ipi * theta_depois

    perda_uniao = uniao_antes - uniao_depois
    queda_pct_uniao = 100.0 * perda_uniao / uniao_antes
    ganho_pct_subnac = 100.0 * (subnac_depois - subnac_antes) / subnac_antes

    assert np.isclose(uniao_antes, 67.0)
    assert np.isclose(subnac_antes, 33.0)
    assert np.isclose(uniao_depois, 53.0)
    assert np.isclose(subnac_depois, 47.0)
    assert np.isclose(perda_uniao, 14.0)
    assert np.isclose(queda_pct_uniao, 20.8955223881, rtol=1e-6)
    assert np.isclose(ganho_pct_subnac, 42.4242424242, rtol=1e-6)

    return {
        "uniao_antes": uniao_antes,
        "uniao_depois": uniao_depois,
        "perda_uniao": perda_uniao,
        "queda_pct_uniao": queda_pct_uniao,
        "ganho_pct_subnac": ganho_pct_subnac,
    }


def ex_12_3() -> Dict[str, float]:
    """Exercício 2 (fading): Financiamento de +2,0% do PIB em Seguridade (puro vs. mix)."""
    theta = 0.47
    meta_pib = 2.0  # +2,0% do PIB de receita líquida federal

    # Estratégia 1: 100% via impostos partilhados
    bruto_puro = meta_pib / (1.0 - theta)
    transf_puro = bruto_puro * theta

    # Estratégia 2: mix 50% receita líquida via partilhados (1,0% PIB) + 50% via contribuições (1,0% PIB)
    bruto_mix_part = (0.5 * meta_pib) / (1.0 - theta)
    bruto_mix_contrib = 0.5 * meta_pib
    bruto_mix_total = bruto_mix_part + bruto_mix_contrib
    transf_mix = bruto_mix_part * theta

    economia_carga_bruta = bruto_puro - bruto_mix_total

    assert np.isclose(bruto_puro, 3.7735849057, rtol=1e-6)
    assert np.isclose(transf_puro, 1.7735849057, rtol=1e-6)
    assert np.isclose(bruto_mix_part, 1.8867924528, rtol=1e-6)
    assert np.isclose(bruto_mix_total, 2.8867924528, rtol=1e-6)
    assert np.isclose(transf_mix, 0.8867924528, rtol=1e-6)
    assert np.isclose(economia_carga_bruta, 0.8867924528, rtol=1e-6)

    return {
        "bruto_puro": bruto_puro,
        "transf_puro": transf_puro,
        "bruto_mix_part": bruto_mix_part,
        "bruto_mix_total": bruto_mix_total,
        "transf_mix": transf_mix,
        "economia_carga_bruta": economia_carga_bruta,
    }


def ex_12_4() -> Dict[str, float]:
    """Exercício 3 (application): Quóruns de PEC e disciplina de coalizão na Câmara e Senado."""
    camara_total = 513
    senado_total = 81

    # Quórum constitucional de 3/5 (art. 60, § 2º CF/88)
    quorum_pec_camara = int(np.ceil(3.0 * camara_total / 5.0))
    quorum_pec_senado = int(np.ceil(3.0 * senado_total / 5.0))
    maioria_abs_camara = camara_total // 2 + 1

    # Coalizão estilizada de 360 deputados: disciplina necessária para aprovar PEC sem votos da oposição
    coalizao_camara = 360
    disciplina_min_pct = 100.0 * quorum_pec_camara / coalizao_camara

    # Se o partido do presidente tem apenas 90 cadeiras (17,54% da Câmara), quantas cadeiras faltam para a PEC?
    partido_pres = 90
    frac_partido_pres = 100.0 * partido_pres / camara_total
    cadeiras_aliados_pec = quorum_pec_camara - partido_pres

    assert quorum_pec_camara == 308
    assert quorum_pec_senado == 49
    assert maioria_abs_camara == 257
    assert np.isclose(disciplina_min_pct, 85.5555555556, rtol=1e-6)
    assert np.isclose(frac_partido_pres, 17.5438596491, rtol=1e-6)
    assert cadeiras_aliados_pec == 218

    return {
        "quorum_pec_camara": float(quorum_pec_camara),
        "quorum_pec_senado": float(quorum_pec_senado),
        "maioria_abs_camara": float(maioria_abs_camara),
        "disciplina_min_pct": disciplina_min_pct,
        "frac_partido_pres": frac_partido_pres,
        "cadeiras_aliados_pec": float(cadeiras_aliados_pec),
    }


def main() -> None:
    r1 = ex_12_1()
    r2 = ex_12_2()
    r3 = ex_12_3()
    r4 = ex_12_4()
    print("[cap12_verify] OK - ex_12_1:", {k: round(v, 4) for k, v in r1.items()})
    print("[cap12_verify] OK - ex_12_2:", {k: round(v, 4) for k, v in r2.items()})
    print("[cap12_verify] OK - ex_12_3:", {k: round(v, 4) for k, v in r3.items()})
    print("[cap12_verify] OK - ex_12_4:", {k: round(v, 4) for k, v in r4.items()})


if __name__ == "__main__":
    main()
