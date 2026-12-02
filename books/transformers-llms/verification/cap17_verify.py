"""Verificação computacional do Capítulo 17: Decodificação autorregressiva e amostragem.

Valida 100% dos cálculos numéricos: espaço combinatório V^T, Teorema 17.1 (derivada exata
da entropia dH/dtau = Var(z)/tau^3 e limites assintóticos), Exemplos 17.1 e 17.2,
Checkpoint 17.2 (não comutatividade temperatura vs. top-p), codewalk executável em
Python/NumPy, soluções dos 5 exercícios e integridade YAML/bibliográfica de cap17.yaml.
"""

import math
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Optional, Tuple
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CAP17_PATH = ROOT / "chapters" / "cap17.yaml"
REFS_PATH = ROOT / "references.yaml"


def softmax_temperature(logits: np.ndarray, tau: float) -> np.ndarray:
    scaled = (logits - np.max(logits)) / tau
    exps = np.exp(scaled)
    return exps / np.sum(exps)


def shannon_entropy_nats(probs: np.ndarray) -> float:
    mask = probs > 0.0
    return float(-np.sum(probs[mask] * np.log(probs[mask])))


def entropy_derivative_exact(logits: np.ndarray, tau: float) -> float:
    p = softmax_temperature(logits, tau)
    mean_z = float(np.sum(p * logits))
    var_z = float(np.sum(p * (logits - mean_z) ** 2))
    return var_z / (tau ** 3)


def test_combinatorial_space_and_tail() -> None:
    """Valida V^T para modelo-7B (T=100) e vazamento acumulado 1 - 0.9^100."""
    log10_vt = 100.0 * math.log10(128256)
    assert math.isclose(log10_vt, 510.8078, abs_tol=1e-3)
    tail_100 = 1.0 - (0.9 ** 100)
    assert math.isclose(tail_100, 0.9999734, abs_tol=1e-5)
    print(f"[Combinatória] log10(128256^100)={log10_vt:.4f}, 1-0.9^100={tail_100:.6f} OK.")


def test_theorem_17_1_entropy_monotonicity() -> None:
    """Valida Teorema 17.1: dH/dtau = Var(z)/tau^3 > 0 e limites tau -> 0+, inf."""
    rng = np.random.default_rng(7)
    eps = 1e-6
    for _ in range(10):
        z = rng.normal(0.0, 2.0, size=12)
        prev_h = -1.0
        for tau in (0.2, 0.5, 1.0, 1.5, 3.0):
            p = softmax_temperature(z, tau)
            h_cur = shannon_entropy_nats(p)
            assert h_cur > prev_h
            prev_h = h_cur
            exact = entropy_derivative_exact(z, tau)
            num = (
                shannon_entropy_nats(softmax_temperature(z, tau + eps))
                - shannon_entropy_nats(softmax_temperature(z, tau - eps))
            ) / (2.0 * eps)
            assert abs(exact - num) < 1e-7
            assert exact > 0.0

    # Limite tau -> 0+ com máximo único (|M|=1 -> H -> 0) e com empate duplo (|M|=2 -> log 2)
    z_unique = np.array([3.0, 2.0, 1.0, 0.0])
    assert shannon_entropy_nats(softmax_temperature(z_unique, 1e-3)) < 1e-12
    z_tie = np.array([3.0, 3.0, 1.0, 0.0])
    assert math.isclose(
        shannon_entropy_nats(softmax_temperature(z_tie, 1e-3)), math.log(2.0), abs_tol=1e-9
    )
    # Limite tau -> inf (-> log V)
    assert math.isclose(
        shannon_entropy_nats(softmax_temperature(z_unique, 1e5)), math.log(4.0), abs_tol=1e-8
    )
    # Caso constante: Var = 0 e H = log V
    z_const = np.array([2.5, 2.5, 2.5, 2.5])
    assert math.isclose(entropy_derivative_exact(z_const, 0.7), 0.0, abs_tol=1e-15)
    assert math.isclose(shannon_entropy_nats(softmax_temperature(z_const, 0.7)), math.log(4.0), abs_tol=1e-12)
    print("[Teorema 17.1] Derivada exata, monotonicidade estrita e limites assintóticos OK.")


def test_worked_example_17_1() -> None:
    """Valida Exemplo 17.1: busca gulosa vs. beam search B=2 e normalização alpha."""
    p_a_eos = 0.55 * 0.50
    p_b_a = 0.45 * 0.80
    p_a_b = 0.55 * 0.30
    p_b_a_eos = p_b_a * 0.90

    assert math.isclose(p_a_eos, 0.2750, abs_tol=1e-12)
    assert math.isclose(math.log(p_a_eos), -1.2910, abs_tol=1e-4)
    assert math.isclose(p_b_a, 0.3600, abs_tol=1e-12)
    assert math.isclose(math.log(p_b_a), -1.0217, abs_tol=1e-4)
    assert math.isclose(p_a_b, 0.1650, abs_tol=1e-12)
    assert math.isclose(math.log(p_a_b), -1.8018, abs_tol=1e-4)
    assert math.isclose(p_b_a_eos, 0.3240, abs_tol=1e-12)
    assert math.isclose(math.log(p_b_a_eos), -1.1270, abs_tol=1e-4)

    s07_short = math.log(p_a_eos) / (2.0 ** 0.7)
    s07_long = math.log(p_b_a_eos) / (3.0 ** 0.7)
    assert math.isclose(s07_short, -0.7947, abs_tol=1e-4)
    assert math.isclose(s07_long, -0.5223, abs_tol=1e-4)
    assert s07_long > s07_short
    print("[Exemplo 17.1] Busca gulosa vs. beam search B=2 OK.")


def test_worked_example_17_2() -> None:
    """Valida Exemplo 17.2: 6 tokens em português, dH/dtau, top-p=0.90 vs. min-p=0.10."""
    z = np.array([4.20, 3.70, 2.60, 2.25, 1.00, -0.20], dtype=np.float64)

    # tau = 1.0
    p1 = softmax_temperature(z, 1.0)
    z_prime = float(np.sum(np.exp(z - 4.20)))
    assert math.isclose(z_prime, 2.003737, abs_tol=1e-5)
    expected_p1 = np.array([0.4991, 0.3027, 0.1008, 0.0710, 0.0203, 0.0061])
    assert np.allclose(p1, expected_p1, atol=1e-4)
    h1 = shannon_entropy_nats(p1)
    assert math.isclose(h1, 1.2381, abs_tol=1e-4)
    assert math.isclose(h1 / math.log(2.0), 1.7862, abs_tol=1e-4)
    assert math.isclose(math.exp(h1), 3.4490, abs_tol=1e-4)

    mean1 = float(np.sum(p1 * z))
    var1 = float(np.sum(p1 * (z - mean1) ** 2))
    assert math.isclose(mean1, 3.6569, abs_tol=1e-4)
    assert math.isclose(var1, 0.6356, abs_tol=1e-4)
    assert math.isclose(entropy_derivative_exact(z, 1.0), 0.6356, abs_tol=1e-4)

    # top-p = 0.90 em tau = 1.0 -> 3 tokens
    cum1 = np.cumsum(p1)
    k_tp1 = int(np.searchsorted(cum1, 0.90)) + 1
    assert k_tp1 == 3
    assert math.isclose(float(cum1[2]), 0.9025, abs_tol=1e-4)
    renorm_tp1 = p1[:3] / np.sum(p1[:3])
    assert np.allclose(renorm_tp1, np.array([0.5530, 0.3354, 0.1116]), atol=1e-4)

    # min-p = 0.10 em tau = 1.0 -> 4 tokens
    keep_mp1 = p1 >= 0.10 * p1[0]
    assert int(np.sum(keep_mp1)) == 4
    assert math.isclose(float(np.sum(p1[keep_mp1])), 0.9735, abs_tol=1e-4)
    renorm_mp1 = p1[keep_mp1] / np.sum(p1[keep_mp1])
    assert np.allclose(renorm_mp1, np.array([0.5126, 0.3109, 0.1035, 0.0729]), atol=1e-4)

    # tau = 0.5
    p05 = softmax_temperature(z, 0.5)
    expected_p05 = np.array([0.6990, 0.2571, 0.0285, 0.0141, 0.0012, 0.0001])
    assert np.allclose(p05, expected_p05, atol=1e-4)
    h05 = shannon_entropy_nats(p05)
    assert math.isclose(h05, 0.7700, abs_tol=1e-4)
    assert math.isclose(h05 / math.log(2.0), 1.1109, abs_tol=1e-4)
    assert math.isclose(math.exp(h05), 2.1598, abs_tol=1e-4)
    assert math.isclose(entropy_derivative_exact(z, 0.5), 1.3004, abs_tol=1e-4)
    assert math.isclose((h1 - h05) / h1, 0.3781, abs_tol=1e-3)

    # Ambos top-p=0.90 e min-p=0.10 mantêm 2 tokens em tau = 0.5
    assert int(np.searchsorted(np.cumsum(p05), 0.90)) + 1 == 2
    assert int(np.sum(p05 >= 0.10 * p05[0])) == 2
    renorm05 = p05[:2] / np.sum(p05[:2])
    assert np.allclose(renorm05, np.array([0.7311, 0.2689]), atol=1e-4)
    print("[Exemplo 17.2] Entropia, dH/dtau, top-p e min-p em tau=1.0 e 0.5 OK.")


def test_checkpoint_17_2_noncommutativity() -> None:
    """Valida Checkpoint 17.2: temperatura e top-p não comutam."""
    z = np.array([3.0, 2.0, 1.8, 0.0], dtype=np.float64)
    # Ordem A: tau=0.5 -> top-p=0.80
    p_a = softmax_temperature(z, 0.5)
    assert math.isclose(float(p_a[0]), 0.8140, abs_tol=1e-4)
    k_a = int(np.searchsorted(np.cumsum(p_a), 0.80)) + 1
    assert k_a == 1

    # Ordem B: top-p=0.80 em tau=1.0 -> tau=0.5 nos sobreviventes
    p_b1 = softmax_temperature(z, 1.0)
    assert np.allclose(p_b1, np.array([0.5818, 0.2140, 0.1752, 0.0290]), atol=1e-4)
    assert float(p_b1[0] + p_b1[1]) < 0.80
    k_b = int(np.searchsorted(np.cumsum(p_b1), 0.80)) + 1
    assert k_b == 3
    res_b = softmax_temperature(z[:k_b], 0.5)
    assert np.allclose(res_b, np.array([0.8156, 0.1104, 0.0740]), atol=1e-4)
    print("[Checkpoint 17.2] Não comutatividade temperatura vs. top-p OK.")


def test_ex_17_1() -> None:
    """Valida Exercício 17.1 (warmup): z = (3, 2, 1, 0) em tau=1.0 e 0.5."""
    z = np.array([3.0, 2.0, 1.0, 0.0], dtype=np.float64)
    p1 = softmax_temperature(z, 1.0)
    h1 = shannon_entropy_nats(p1)
    assert np.allclose(p1, np.array([0.643914, 0.236883, 0.087144, 0.032059]), atol=1e-5)
    assert math.isclose(h1, 0.947537, abs_tol=1e-5)
    assert math.isclose(h1 / math.log(2.0), 1.367007, abs_tol=1e-5)
    assert math.isclose(math.exp(h1), 2.5793, abs_tol=1e-4)
    assert int(np.searchsorted(np.cumsum(p1), 0.85)) + 1 == 2
    assert int(np.sum(p1 >= 0.15 * p1[0])) == 2
    assert np.allclose(p1[:2] / np.sum(p1[:2]), np.array([0.731059, 0.268941]), atol=1e-5)

    p05 = softmax_temperature(z, 0.5)
    h05 = shannon_entropy_nats(p05)
    assert np.allclose(p05, np.array([0.864955, 0.117059, 0.015842, 0.002144]), atol=1e-5)
    assert math.isclose(h05, 0.455429, abs_tol=1e-5)
    assert math.isclose(h05 / math.log(2.0), 0.657045, abs_tol=1e-5)
    assert math.isclose(math.exp(h05), 1.5768, abs_tol=1e-4)
    assert int(np.searchsorted(np.cumsum(p05), 0.85)) + 1 == 1
    assert int(np.sum(p05 >= 0.15 * p05[0])) == 1
    print("[Exercício 17.1] Warmup z=(3,2,1,0) OK.")


def test_ex_17_2() -> None:
    """Valida Exercício 17.2 (fading): inversão de vencedor e alpha* exato."""
    p_short = 0.55 * 0.50
    p_long = 0.45 * 0.80 * 0.70
    lp_s = math.log(p_short)
    lp_l = math.log(p_long)
    assert math.isclose(p_long, 0.2520, abs_tol=1e-12)
    assert math.isclose(lp_s, -1.290984, abs_tol=1e-5)
    assert math.isclose(lp_l, -1.378326, abs_tol=1e-5)

    assert lp_s > lp_l  # alpha = 0 vence a curta
    assert lp_l / (3.0 ** 0.7) > lp_s / (2.0 ** 0.7)  # alpha = 0.7 vence a longa
    assert math.isclose(lp_l / (3.0 ** 0.7), -0.6388, abs_tol=1e-4)
    assert math.isclose(lp_s / (2.0 ** 0.7), -0.7947, abs_tol=1e-4)
    assert math.isclose(lp_l / 3.0, -0.4594, abs_tol=1e-4)
    assert math.isclose(lp_s / 2.0, -0.6455, abs_tol=1e-4)

    alpha_star = math.log(lp_l / lp_s) / math.log(1.5)
    assert math.isclose(alpha_star, 0.1615, abs_tol=1e-4)
    assert math.isclose(lp_s / (2.0 ** alpha_star), -1.1543, abs_tol=1e-4)
    assert math.isclose(lp_s / (2.0 ** alpha_star), lp_l / (3.0 ** alpha_star), abs_tol=1e-12)
    print(f"[Exercício 17.2] alpha*={alpha_star:.4f} OK.")


def test_ex_17_3() -> None:
    """Valida Exercício 17.3 (engineering): máscara gramatical antes de truncamento."""
    z = np.array([5.0, 4.0, 0.5, 0.0], dtype=np.float64)
    p_unmasked = softmax_temperature(z, 1.0)
    assert np.allclose(p_unmasked, np.array([0.7216, 0.2655, 0.0080, 0.0049]), atol=1e-4)
    # Sem máscara: top-2 e min-p=0.10 retêm apenas {0, 1} -> interseção vazia com {2, 3}
    keep_minp_wrong = p_unmasked >= 0.10 * np.max(p_unmasked)
    assert list(np.where(keep_minp_wrong)[0]) == [0, 1]

    # Com máscara aditiva -inf nos índices 0, 1 primeiro:
    z_masked = np.array([-np.inf, -np.inf, 0.5, 0.0], dtype=np.float64)
    p_valid = softmax_temperature(z_masked, 1.0)
    assert math.isclose(float(p_valid[0]), 0.0, abs_tol=1e-15)
    assert math.isclose(float(p_valid[1]), 0.0, abs_tol=1e-15)
    assert math.isclose(float(p_valid[2]), 0.622459, abs_tol=1e-5)
    assert math.isclose(float(p_valid[3]), 0.377541, abs_tol=1e-5)
    assert float(p_valid[3]) >= 0.10 * float(p_valid[2])
    print("[Exercício 17.3] Contrato seguro de decodificação restrita OK.")


def test_ex_17_4() -> None:
    """Valida Exercício 17.4 (proof): KL à uniforme e equivalência logarítmica do min-p."""
    z = np.array([4.20, 3.70, 2.60, 2.25, 1.00, -0.20], dtype=np.float64)
    # Invariância por translação
    for c in (-10.5, 0.0, 42.0):
        assert np.allclose(softmax_temperature(z + c, 0.8), softmax_temperature(z, 0.8), atol=1e-14)

    # d/dtau KL(p_tau || u) = -Var(z)/tau^3
    eps = 1e-6
    for tau in (0.4, 1.0, 2.0):
        p = softmax_temperature(z, tau)
        kl = float(np.sum(p * np.log(p * len(z))))
        assert math.isclose(kl, math.log(len(z)) - shannon_entropy_nats(p), abs_tol=1e-12)
        kl_plus = math.log(len(z)) - shannon_entropy_nats(softmax_temperature(z, tau + eps))
        kl_minus = math.log(len(z)) - shannon_entropy_nats(softmax_temperature(z, tau - eps))
        dkl_num = (kl_plus - kl_minus) / (2.0 * eps)
        dkl_exact = -entropy_derivative_exact(z, tau)
        assert abs(dkl_num - dkl_exact) < 1e-7

    # Equivalência min-p <-> z_i >= z_max + tau * log(p_base)
    for tau in (0.5, 1.0, 1.5):
        p = softmax_temperature(z, tau)
        for p_base in (0.05, 0.10, 0.25, 1.0):
            mask_prob = p >= p_base * np.max(p) - 1e-15
            mask_logit = z >= np.max(z) + tau * math.log(p_base) - 1e-15
            assert np.array_equal(mask_prob, mask_logit)
    print("[Exercício 17.4] KL à uniforme e equivalência logarítmica do min-p OK.")


def test_ex_17_5() -> None:
    """Valida Exercício 17.5 (interleaved): escape de ciclo de induction head."""
    delta_z = 9.0
    v_tail = 999
    expected = {
        0.5: (0.999985, 0.000152),
        1.0: (0.890245, 0.687324),
        1.5: (0.287664, 0.999996),
    }
    for tau, (exp_p1, exp_esc) in expected.items():
        a = math.exp(delta_z / tau)
        p1 = a / (a + v_tail)
        p_esc = 1.0 - (p1 ** 10)
        assert math.isclose(p1, exp_p1, abs_tol=1e-5)
        assert math.isclose(p_esc, exp_esc, abs_tol=1e-5)
    # min-p = 0.05 em tau = 1.5 poda a cauda
    assert math.exp(-delta_z / 1.5) < 0.05
    print("[Exercício 17.5] Escape de ciclo vs. vazamento de cauda OK.")


def test_codewalk_and_yaml_integrity() -> None:
    """Executa todos os blocos codewalk executable: true e valida referências de cap17.yaml."""
    doc = yaml.safe_load(CAP17_PATH.read_text(encoding="utf-8"))
    refs_doc = yaml.safe_load(REFS_PATH.read_text(encoding="utf-8"))
    valid_refs = {entry["id"] for entry in refs_doc["references"]}

    codewalks_run = 0
    for block in doc["blocks"]:
        if block.get("type") == "codewalk" and block.get("executable"):
            res = subprocess.run(
                [sys.executable, "-c", block["code"]],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"Codewalk {block.get('id')} falhou:\n{res.stderr}"
            codewalks_run += 1
        if block.get("type") == "references":
            for item in block["items"]:
                assert item["cite"] in valid_refs, f"Referência ausente: {item['cite']}"
    assert codewalks_run >= 1
    print(f"[Codewalk & YAML] {codewalks_run} codewalk(s) executável(is) e citações de cap17.yaml OK.")


if __name__ == "__main__":
    test_combinatorial_space_and_tail()
    test_theorem_17_1_entropy_monotonicity()
    test_worked_example_17_1()
    test_worked_example_17_2()
    test_checkpoint_17_2_noncommutativity()
    test_ex_17_1()
    test_ex_17_2()
    test_ex_17_3()
    test_ex_17_4()
    test_ex_17_5()
    test_codewalk_and_yaml_integrity()
    print("\nTODOS OS TESTES DO CAPÍTULO 17 PASSARAM COM SUCESSO!")
