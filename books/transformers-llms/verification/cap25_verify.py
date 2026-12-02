"""Verificação computacional do Capítulo 25: Test-Time Compute, ORM/PRM e RLVR.

Valida 100% dos teoremas (convergência binomial e multinomial de Self-Consistency e cota
de Hoeffding), gráfico declarativo cap25-chart-test-time-scaling, exemplos trabalhados,
checkpoints, soluções dos 5 exercícios, codewalk executável em Python/NumPy e integridade
YAML/bibliográfica de chapters/cap25.yaml.
"""

import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Dict, Tuple
import numpy as np
import yaml

BOOK_DIR = Path(__file__).resolve().parent.parent
CAP25_PATH = BOOK_DIR / "chapters" / "cap25.yaml"
REFS_PATH = BOOK_DIR / "references.yaml"


def sc_binary_exact(n_samples: int, p0: float) -> float:
    """Probabilidade binomial exata de vitória majoritária (N ímpar)."""
    half = n_samples // 2
    return sum(
        math.comb(n_samples, k) * (p0 ** k) * ((1.0 - p0) ** (n_samples - k))
        for k in range(half + 1, n_samples + 1)
    )


def sc_multinomial_exact(n_samples: int, p0: float, n_errors: int) -> float:
    """Probabilidade exata de pluralidade com desempate aleatório uniforme."""
    pe = (1.0 - p0) / n_errors
    total = 0.0
    for k0 in range(1, n_samples + 1):
        rem = n_samples - k0
        dp: Dict[Tuple[int, int], float] = {(0, 0): 1.0}
        for _ in range(n_errors):
            ndp: Dict[Tuple[int, int], float] = {}
            for (s, ties), val in dp.items():
                for c in range(min(k0, rem - s) + 1):
                    key = (s + c, ties + (1 if c == k0 else 0))
                    ndp[key] = ndp.get(key, 0.0) + val / math.factorial(c)
            dp = ndp
        coef = math.factorial(n_samples) / math.factorial(k0)
        prob_k0 = coef * (p0 ** k0) * (pe ** rem)
        for (s, ties), val in dp.items():
            if s == rem:
                total += prob_k0 * val / (1.0 + ties)
    return total


def bon_gaussian_exact(
    n_samples: int, p0: float, d_prime: float, n_grid: int = 12001
) -> float:
    """Taxa de acerto exata do Best-of-N com verificador Gaussiano N(d', 1) vs N(0, 1)."""
    zs = np.linspace(-10.0, 16.0, n_grid)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    erf_vec = np.vectorize(math.erf)

    phi_pos = inv_sqrt2pi * np.exp(-0.5 * (zs - d_prime) ** 2)
    cdf_pos = 0.5 * (1.0 + erf_vec((zs - d_prime) * inv_sqrt2))
    cdf_neg = 0.5 * (1.0 + erf_vec(zs * inv_sqrt2))

    acc = 0.0
    for k in range(1, n_samples + 1):
        pk = math.comb(n_samples, k) * (p0 ** k) * ((1.0 - p0) ** (n_samples - k))
        integrand = k * phi_pos * (cdf_pos ** (k - 1)) * (cdf_neg ** (n_samples - k))
        p_win = float(np.trapezoid(integrand, zs))
        acc += pk * p_win
    return acc


def test_theorem_25_1_hoeffding_bounds() -> None:
    """Valida as cotas de Hoeffding do Teorema 25.1 contra os valores exatos."""
    # Caso binário p0 > 0.5 e p0 < 0.5
    for n in [3, 9, 25, 49]:
        p_hi = sc_binary_exact(n, 0.65)
        bound_hi = 1.0 - math.exp(-2.0 * n * (0.65 - 0.5) ** 2)
        assert p_hi >= bound_hi

        p_lo = sc_binary_exact(n, 0.35)
        bound_lo = math.exp(-2.0 * n * (0.5 - 0.35) ** 2)
        assert p_lo <= bound_lo

    # Caso multinomial p0 = 0.40, 4 erros de 0.15 -> Delta = 0.25
    for n in [9, 25, 49]:
        p_exact = sc_multinomial_exact(n, 0.40, 4)
        bound = 1.0 - 4.0 * math.exp(-0.5 * n * (0.25 ** 2))
        assert p_exact >= bound
    print("[Teorema 25.1] Cotas de Hoeffding binárias e multinomiais validadas contra exatos OK.")


def test_worked_example_25_1() -> None:
    """Valida Exemplo 25.1: p0 = 0.40 no Cenário A (binário) vs Cenário B (4 erros de 0.15)."""
    # Cenário A (binário)
    assert math.isclose(sc_binary_exact(3, 0.40), 0.3520, abs_tol=1e-6)
    assert math.isclose(sc_binary_exact(5, 0.40), 0.31744, abs_tol=1e-5)
    assert math.isclose(sc_binary_exact(9, 0.40), 0.266568, abs_tol=1e-5)

    # Cenário B (multinomial: 1 certa 0.40 + 4 erros 0.15)
    assert math.isclose(sc_multinomial_exact(3, 0.40, 4), 0.4600, abs_tol=1e-6)
    assert math.isclose(sc_multinomial_exact(5, 0.40, 4), 0.5491, abs_tol=1e-4)
    assert math.isclose(sc_multinomial_exact(9, 0.40, 4), 0.664678, abs_tol=1e-5)
    print("[Exemplo 25.1] Cenário A (26.66% em N=9) vs. Cenário B (66.47% em N=9) OK.")


def test_chart_25_test_time_scaling() -> None:
    """Valida 100% dos pontos declarados no gráfico cap25-chart-test-time-scaling."""
    doc = yaml.safe_load(CAP25_PATH.read_text(encoding="utf-8"))
    chart = next(b for b in doc["blocks"] if b.get("id") == "cap25-chart-test-time-scaling")
    ns = [int(lbl) for lbl in chart["labels"]]
    assert ns == [1, 3, 5, 9, 15, 25, 49]

    p0 = 0.35
    expected_greedy = [35.0] * len(ns)
    expected_sc = [round(sc_multinomial_exact(n, p0, 5) * 100.0, 2) for n in ns]
    expected_orm = [round(bon_gaussian_exact(n, p0, 1.5) * 100.0, 2) for n in ns]
    expected_prm = [round(bon_gaussian_exact(n, p0, 2.5) * 100.0, 2) for n in ns]

    series = chart["series"]
    assert series[0]["values"] == expected_greedy
    assert series[1]["values"] == expected_sc
    assert series[2]["values"] == expected_orm
    assert series[3]["values"] == expected_prm

    # Confirma cruzamento em N = 49
    assert expected_orm[3] > expected_sc[3]  # N = 9
    assert expected_sc[-1] > expected_orm[-1]  # N = 49
    assert expected_prm[-1] > expected_sc[-1]
    print(f"[Gráfico cap25] 4 séries x 7 pontos 100% exatos (N=49: SC={expected_sc[-1]}%, ORM={expected_orm[-1]}%, PRM={expected_prm[-1]}%) OK.")


def test_worked_example_25_2() -> None:
    """Valida Exemplo 25.2: vantagens GRPO (G=4) e colapso de variância (G=8)."""
    rewards = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    mean_r = float(rewards.mean())
    std_r = float(rewards.std())
    adv = (rewards - mean_r) / std_r
    assert math.isclose(mean_r, 0.5, abs_tol=1e-12)
    assert math.isclose(std_r, 0.5, abs_tol=1e-12)
    assert np.allclose(adv, [1.0, 1.0, -1.0, -1.0], atol=1e-12)

    p_zero_small = (1.0 - 0.05) ** 8 + 0.05 ** 8
    p_sig_small = 1.0 - p_zero_small
    p_zero_strong = (1.0 - 0.35) ** 8 + 0.35 ** 8
    p_sig_strong = 1.0 - p_zero_strong

    assert math.isclose(p_zero_small * 100.0, 66.342, abs_tol=1e-2)
    assert math.isclose(p_sig_small * 100.0, 33.658, abs_tol=1e-2)
    assert math.isclose(p_zero_strong * 100.0, 3.209, abs_tol=1e-2)
    assert math.isclose(p_sig_strong * 100.0, 96.791, abs_tol=1e-2)
    assert math.isclose(p_sig_strong / p_sig_small, 2.8757, abs_tol=1e-2)

    # Também valida checkpoint p0=0.02, G=8 e G=64
    assert math.isclose(0.98 ** 8 * 100.0, 85.076, abs_tol=1e-2)
    assert math.isclose(0.98 ** 64 * 100.0, 27.441, abs_tol=1e-1)
    print("[Exemplo 25.2 & Checkpoint] Vantagens GRPO e colapso de variância OK.")


def test_exercise_25_1() -> None:
    """Valida Exercício 1 (warmup): Self-Consistency binário para p0=0.70 e p0=0.30."""
    assert math.isclose(sc_binary_exact(3, 0.70), 0.7840, abs_tol=1e-12)
    assert math.isclose(sc_binary_exact(5, 0.70), 0.83692, abs_tol=1e-12)
    assert math.isclose(sc_binary_exact(3, 0.30), 0.2160, abs_tol=1e-12)
    assert math.isclose(sc_binary_exact(5, 0.30), 0.16308, abs_tol=1e-12)
    print("[Exercício 25.1] Self-Consistency binário (0.70 vs 0.30) OK.")


def test_exercise_25_2() -> None:
    """Valida Exercício 2 (fading): Weighted Best-of-N vs Best-of-N simples vs Self-Consistency."""
    trajs = [
        ("y1", "42", [0.90, 0.85, 0.80]),
        ("y2", "42", [0.85, 0.88, 0.78]),
        ("y3", "36", [0.95, 0.90, 0.88]),
        ("y4", "24", [0.85, 0.25, 0.80]),
        ("y5", "24", [0.80, 0.30, 0.75]),
        ("y6", "24", [0.90, 0.20, 0.85]),
    ]
    prod_scores = {name: math.prod(steps) for name, _, steps in trajs}
    min_scores = {name: min(steps) for name, _, steps in trajs}

    assert math.isclose(prod_scores["y1"], 0.61200, abs_tol=1e-9)
    assert math.isclose(prod_scores["y2"], 0.58344, abs_tol=1e-9)
    assert math.isclose(prod_scores["y3"], 0.75240, abs_tol=1e-9)
    assert math.isclose(prod_scores["y4"], 0.17000, abs_tol=1e-9)
    assert math.isclose(prod_scores["y5"], 0.18000, abs_tol=1e-9)
    assert math.isclose(prod_scores["y6"], 0.15300, abs_tol=1e-9)

    # Best-of-N simples escolhe y3 ("36")
    assert max(prod_scores, key=prod_scores.get) == "y3"
    assert max(min_scores, key=min_scores.get) == "y3"

    # Weighted Best-of-N escolhe "42" em ambas as agregações
    w_prod: Dict[str, float] = {}
    w_min: Dict[str, float] = {}
    for name, ans, _ in trajs:
        w_prod[ans] = w_prod.get(ans, 0.0) + prod_scores[name]
        w_min[ans] = w_min.get(ans, 0.0) + min_scores[name]

    assert math.isclose(w_prod["42"], 1.19544, abs_tol=1e-9)
    assert math.isclose(w_prod["36"], 0.75240, abs_tol=1e-9)
    assert math.isclose(w_prod["24"], 0.50300, abs_tol=1e-9)
    assert max(w_prod, key=w_prod.get) == "42"

    assert math.isclose(w_min["42"], 1.58, abs_tol=1e-9)
    assert math.isclose(w_min["36"], 0.88, abs_tol=1e-9)
    assert math.isclose(w_min["24"], 0.75, abs_tol=1e-9)
    assert max(w_min, key=w_min.get) == "42"
    print("[Exercício 25.2] Weighted Best-of-N resgata '42' em V_prod e V_min OK.")


def test_exercise_25_3() -> None:
    """Valida Exercício 3 (application): orçamento de 16 000 tokens e cobertura probabilística."""
    budget = 16_000
    n_parallel = budget // (8 * 100)
    assert n_parallel == 20
    beam_tokens = 5 * 4 * 8 * 100
    assert beam_tokens == budget

    p0 = 0.84 ** 8
    cov = 1.0 - (1.0 - p0) ** n_parallel
    assert math.isclose(p0, 0.247876, abs_tol=1e-5)
    assert math.isclose(cov * 100.0, 99.6644, abs_tol=1e-2)
    print("[Exercício 25.3] Equivalência 16 000 tokens (N=20 vs beam M=5,B=4) e cobertura 99.66% OK.")


def test_exercise_25_4() -> None:
    """Valida Exercício 4 (proof): N_min de Hoeffding e máximo único em p0=0.5 para GRPO."""
    delta = 0.01
    m_err = 4
    margin = 0.25
    n_float = (2.0 / (margin ** 2)) * math.log(m_err / delta)
    n_min = math.ceil(n_float)
    assert math.isclose(n_float, 191.7269, abs_tol=1e-3)
    assert n_min == 192
    assert m_err * math.exp(-0.5 * n_min * (margin ** 2)) <= delta

    # Máximo único em p0 = 0.5 de S(p0) e E[sigma_hat^2]
    ps = np.linspace(0.01, 0.99, 99)
    for g in [2, 4, 8, 16]:
        s_vals = 1.0 - ps ** g - (1.0 - ps) ** g
        v_vals = ((g - 1.0) / g) * ps * (1.0 - ps)
        assert math.isclose(float(ps[np.argmax(s_vals)]), 0.5, abs_tol=1e-12)
        assert math.isclose(float(ps[np.argmax(v_vals)]), 0.5, abs_tol=1e-12)
    print("[Exercício 25.4] Hoeffding N_min=192 e máximo único em p0=0.5 OK.")


def test_exercise_25_5() -> None:
    """Valida Exercício 5 (interleaved): PagedAttention CoW + KV cache + FLOPs em Self-Consistency."""
    n_samp, t_p, t_r = 16, 2048, 512
    kv_per_tok_mib = 128.0 / 1024.0  # 0.125 MiB/token
    kv_no_cow_mib = n_samp * (t_p + t_r) * kv_per_tok_mib
    kv_cow_mib = (t_p + n_samp * t_r) * kv_per_tok_mib

    assert math.isclose(kv_no_cow_mib, 5120.0, abs_tol=1e-9)
    assert math.isclose(kv_no_cow_mib / 1024.0, 5.0, abs_tol=1e-9)
    assert math.isclose(kv_cow_mib, 1280.0, abs_tol=1e-9)
    assert math.isclose(kv_cow_mib / 1024.0, 1.25, abs_tol=1e-9)
    assert math.isclose(1.0 - kv_cow_mib / kv_no_cow_mib, 0.75, abs_tol=1e-12)

    flops_per_tok = 2.0 * 7.0e9
    prefill_1x_tf = flops_per_tok * t_p / 1e12
    decode_16x_tf = n_samp * flops_per_tok * t_r / 1e12
    tot_no_cow_tf = n_samp * prefill_1x_tf + decode_16x_tf
    tot_cow_tf = prefill_1x_tf + decode_16x_tf

    assert math.isclose(prefill_1x_tf, 28.672, abs_tol=1e-9)
    assert math.isclose(decode_16x_tf, 114.688, abs_tol=1e-9)
    assert math.isclose(tot_no_cow_tf, 573.440, abs_tol=1e-9)
    assert math.isclose(tot_cow_tf, 143.360, abs_tol=1e-9)
    assert math.isclose(1.0 - tot_cow_tf / tot_no_cow_tf, 0.75, abs_tol=1e-12)
    print("[Exercício 25.5] KV cache (5.00 -> 1.25 GiB) e FLOPs (573.44 -> 143.36 TFLOPs, -75%) OK.")


def test_codewalk_and_yaml_integrity() -> None:
    """Executa codewalk(s) executáveis de cap25.yaml e verifica IDs, controle ASCII e citações."""
    raw = CAP25_PATH.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw)
    refs_doc = yaml.safe_load(REFS_PATH.read_text(encoding="utf-8"))
    ref_ids = {entry["id"] for entry in refs_doc["references"]}

    ctrl_re = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
    seen_ids = set()
    codewalk_count = 0

    def walk(obj: object) -> None:
        nonlocal codewalk_count
        if isinstance(obj, str):
            assert not ctrl_re.search(obj), f"Caractere de controle ASCII detectado: {obj!r}"
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
        elif isinstance(obj, dict):
            if "id" in obj and isinstance(obj["id"], str) and obj.get("type") is not None:
                bid = obj["id"]
                assert bid.startswith("cap25-"), f"ID sem prefixo cap25-: {bid}"
                assert bid not in seen_ids, f"ID duplicado: {bid}"
                seen_ids.add(bid)
            if obj.get("type") == "codewalk" and obj.get("executable") is True:
                codewalk_count += 1
                res = subprocess.run(
                    [sys.executable, "-c", obj["code"]],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert res.returncode == 0, f"Codewalk falhou:\n{res.stderr}"
            if obj.get("type") == "references":
                for item in obj.get("items", []):
                    assert item["cite"] in ref_ids, f"Referência ausente: {item['cite']}"
            for k, v in obj.items():
                if k == "code":
                    continue
                if isinstance(v, str):
                    for m in re.finditer(r"\[@([^\]]+)\]", v):
                        for chunk in m.group(1).split(";"):
                            key = chunk.strip().lstrip("@").split(",")[0].strip()
                            assert key in ref_ids, f"Citação inexistente em references.yaml: {key}"
                walk(v)

    walk(doc)
    assert codewalk_count >= 1
    print(f"[Integridade cap25] {codewalk_count} codewalk(s) executável(is) OK, {len(seen_ids)} IDs únicos, 100% citações válidas.")


def main() -> None:
    test_theorem_25_1_hoeffding_bounds()
    test_worked_example_25_1()
    test_chart_25_test_time_scaling()
    test_worked_example_25_2()
    test_exercise_25_1()
    test_exercise_25_2()
    test_exercise_25_3()
    test_exercise_25_4()
    test_exercise_25_5()
    test_codewalk_and_yaml_integrity()
    print("=== TODAS AS VERIFICAÇÕES DO CAPÍTULO 25 PASSARAM COM SUCESSO! ===")


if __name__ == "__main__":
    main()
