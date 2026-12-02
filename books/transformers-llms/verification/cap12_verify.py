"""Verificação computacional do Capítulo 12: Expressividade formal (TC^0 e CoT).

Valida 100% dos exemplos trabalhados, proposições, teoremas, código executável
standalone e soluções dos exercícios do arquivo chapters/cap12.yaml.
"""

from itertools import permutations
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Set, Tuple
import numpy as np
import yaml


CHAPTER_PATH = Path(__file__).resolve().parent.parent / "chapters" / "cap12.yaml"
REFS_PATH = Path(__file__).resolve().parent.parent / "references.yaml"


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    e = np.exp(shifted)
    return e / np.sum(e)


def _compose_s5(f: Tuple[int, ...], g: Tuple[int, ...]) -> Tuple[int, ...]:
    """Composição funcional (f o g)(i) = f(g(i)) em 1-based."""
    return tuple(f[g[i] - 1] for i in range(5))


def test_worked_example_1() -> None:
    """Valida Exemplo 12.1: quebra de simetria por P e assinatura contextual em T=2, d=2."""
    u = np.array([1.0, 2.0], dtype=np.float64)
    xa = np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.float64)
    xb = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.float64)
    p_mat = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)

    # Passo 1: sem codificação posicional
    assert np.allclose(xa @ u, np.array([1.0, 0.5]), atol=1e-12)
    assert np.allclose(xb @ u, np.array([0.5, 1.0]), atol=1e-12)

    # Passo 2: com codificação posicional P
    sa = (xa + p_mat) @ u
    sb = (xb + p_mat) @ u
    assert np.allclose(sa, np.array([1.0, 1.5]), atol=1e-12)
    assert np.allclose(sb, np.array([0.5, 2.0]), atol=1e-12)

    # Passo 3: logits, pesos e assinaturas contextuais na posição t=1 (índice 0)
    logits_a = sa[0] * sa
    logits_b = sb[0] * sb
    assert np.allclose(logits_a, np.array([1.0, 1.5]), atol=1e-12)
    assert np.allclose(logits_b, np.array([0.25, 1.0]), atol=1e-12)

    wa = _softmax(logits_a)
    wb = _softmax(logits_b)
    assert np.allclose(wa, np.array([0.37754067, 0.62245933]), atol=1e-6)
    assert np.allclose(wb, np.array([0.32082130, 0.67917870]), atol=1e-6)

    ca = float(wa @ sa)
    cb = float(wb @ sb)
    assert math.isclose(ca, 1.3112296656009275, abs_tol=1e-12)
    assert math.isclose(cb, 1.5187680487630895, abs_tol=1e-12)
    assert math.isclose(abs(cb - ca), 0.207538383162162, abs_tol=1e-12)
    print(f"[Exemplo 12.1] c1^(A)={ca:.4f}, c1^(B)={cb:.4f}, diff={abs(cb - ca):.4f} OK.")


def test_worked_example_2() -> None:
    """Valida Exemplo 12.2: composição passo a passo em S_5 e não comutatividade."""
    s1 = (2, 3, 1, 4, 5)
    s2 = (1, 2, 4, 5, 3)
    s3 = (5, 4, 3, 2, 1)
    s4 = (2, 1, 3, 5, 4)

    g1 = s1
    g2 = _compose_s5(s2, g1)
    g3 = _compose_s5(s3, g2)
    g4 = _compose_s5(s4, g3)
    assert g1 == (2, 3, 1, 4, 5)
    assert g2 == (2, 4, 1, 5, 3)
    assert g3 == (4, 2, 5, 1, 3)
    assert g4 == (5, 1, 4, 2, 3)

    # Troca de s1 e s2
    h2 = _compose_s5(s1, s2)
    h3 = _compose_s5(s3, h2)
    h4 = _compose_s5(s4, h3)
    assert h2 == (2, 3, 4, 5, 1)
    assert h3 == (4, 3, 2, 1, 5)
    assert h4 == (5, 3, 1, 2, 4)
    assert g4 != h4
    assert len(list(permutations((1, 2, 3, 4, 5)))) == 120
    assert 120 * 120 == 14400
    print(f"[Exemplo 12.2] g4={g4} != h4={h4} OK.")


def test_ex_12_1() -> None:
    """Valida Exercício 12.1: projeção bijetiva em base 4 na grade G_{1/4}^3."""
    u = np.array([1.0, 4.0, 16.0], dtype=np.float64)
    l1 = np.array([0.75, 0.25, 0.50], dtype=np.float64)
    l2 = np.array([0.50, 0.75, 0.25], dtype=np.float64)
    assert math.isclose(float(l1 @ u), 9.75, abs_tol=1e-12)
    assert math.isclose(float(l2 @ u), 7.50, abs_tol=1e-12)

    grid = [0.0, 0.25, 0.50, 0.75]
    vals = sorted(
        float(np.array([a, b, c]) @ u)
        for a in grid
        for b in grid
        for c in grid
    )
    assert len(vals) == 64
    assert len(set(vals)) == 64
    assert math.isclose(vals[0], 0.0, abs_tol=1e-12)
    assert math.isclose(vals[-1], 15.75, abs_tol=1e-12)
    diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    assert math.isclose(min(diffs), 0.25, abs_tol=1e-12)
    print("[Ex 12.1] 64 códigos únicos em [0, 15.75], delta_min=0.25 OK.")


def test_ex_12_2() -> None:
    """Valida Exercício 12.2: quantização por rampas ReLU em [0, 1) com M=3 e eta=0.01."""
    delta = 1.0 / 3.0
    eta = 0.01

    def relu(v: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, v)

    def q_eta(x: np.ndarray) -> np.ndarray:
        phi1 = (delta / eta) * (relu(x - delta + eta) - relu(x - delta))
        phi2 = (delta / eta) * (relu(x - 2.0 * delta + eta) - relu(x - 2.0 * delta))
        return phi1 + phi2

    pts = np.array([0.20, 0.50, 0.80, 2.0 / 3.0 - 0.005], dtype=np.float64)
    out = q_eta(pts)
    assert np.allclose(out, np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 0.5]), atol=1e-12)

    # Integração numérica de alta resolução do erro L1
    xs = np.linspace(0.0, 1.0 - 1e-9, 2_000_000, dtype=np.float64)
    floor_fn = np.floor(3.0 * xs) / 3.0
    l1_num = float(np.trapezoid(np.abs(q_eta(xs) - floor_fn), xs))
    l1_exact = eta * delta  # 1/300
    assert math.isclose(l1_exact, 1.0 / 300.0, abs_tol=1e-12)
    assert math.isclose(l1_num, l1_exact, rel_tol=1e-4)
    print(f"[Ex 12.2] L1 exato={l1_exact:.6f}, numérico={l1_num:.6f} OK.")


def test_ex_12_3() -> None:
    """Valida Exercício 12.3: bits de precisão logarítmica e tabela booleana 2^p = T^c."""
    t_len = 2 ** 17
    assert t_len == 131_072
    assert int(math.log2(t_len)) == 17
    max_sum = 255 * t_len
    assert max_sum == 33_423_360
    assert 2 ** 24 < max_sum < 2 ** 25
    assert max_sum.bit_length() == 25
    assert 2 ** 17 == 131_072
    assert 2 ** 34 == 17_179_869_184 == t_len ** 2
    print("[Ex 12.3] bits_pos=17, bits_sum=25, T^2=17_179_869_184 OK.")


def test_ex_12_4() -> None:
    """Valida Exercício 12.4: cota inferior L2 para autoatenção pura em T=1."""
    # Para d=1, x in [-1, 1], f(x) = x^2, g(x) = m*x
    xs = np.linspace(-1.0, 1.0, 200_001, dtype=np.float64)
    f_vals = xs ** 2
    best_l2 = min(
        math.sqrt(float(np.trapezoid((f_vals - m * xs) ** 2, xs)))
        for m in np.linspace(-2.0, 2.0, 41)
    )
    exact_bound = math.sqrt(2.0 / 5.0)
    assert math.isclose(exact_bound, 0.6324555320336759, abs_tol=1e-12)
    assert math.isclose(best_l2, exact_bound, rel_tol=1e-6)

    # Verifica que em T=1 a softmax 1x1 é sempre [1.0]
    for s_val in (-100.0, 0.0, 42.5):
        w = _softmax(np.array([s_val], dtype=np.float64))
        assert math.isclose(float(w[0]), 1.0, abs_tol=1e-15)
    print(f"[Ex 12.4] Cota L2 exata = sqrt(0.4) = {exact_bound:.6f} OK.")


def test_ex_12_5() -> None:
    """Valida Exercício 12.5: FLOPs da Estratégia A (2N, 1 passo) vs. Estratégia B (N, CoT)."""
    n_params = 7e9
    for t_len, exp_a, exp_b in [(64, 1.820e12, 1.806e12), (512, 14.364e12, 14.350e12)]:
        ca = 4.0 * n_params * (t_len + 1)
        cb = 2.0 * n_params * (2 * t_len + 1)
        assert math.isclose(ca, exp_a, rel_tol=1e-12)
        assert math.isclose(cb, exp_b, rel_tol=1e-12)
        assert math.isclose(ca - cb, 2.0 * n_params, rel_tol=1e-12)
    print("[Ex 12.5] FLOPs T=64 (1.820 vs 1.806 TFLOPs) e T=512 (14.364 vs 14.350 TFLOPs) OK.")


def test_yaml_integrity_and_codewalks() -> None:
    """Valida integridade YAML, citações, IDs únicos e executa todos os codewalks executáveis."""
    with CHAPTER_PATH.open("r", encoding="utf-8") as fh:
        doc: Dict[str, Any] = yaml.safe_load(fh)
    with REFS_PATH.open("r", encoding="utf-8") as fh:
        ref_data: Dict[str, Any] = yaml.safe_load(fh)
    valid_refs: Set[str] = {entry["id"] for entry in ref_data["references"]}

    seen_ids: Set[str] = set()
    codewalks: List[Dict[str, Any]] = []
    ctrl_re = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
    cite_re = re.compile(r"@([a-zA-Z0-9_-]+)")

    def walk(obj: Any) -> None:
        if isinstance(obj, str):
            assert not ctrl_re.search(obj), f"Caractere de controle ASCII detectado em: {obj!r}"
            for key in cite_re.findall(obj):
                if key in valid_refs:
                    continue
                # Permite apenas se não estiver em contexto [@...]
            for bracket in re.findall(r"\[(@[^\]]+)\]", obj):
                for key in cite_re.findall(bracket):
                    assert key in valid_refs, f"Citação inexistente em references.yaml: @{key}"
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
        elif isinstance(obj, dict):
            if "id" in obj and isinstance(obj["id"], str) and obj.get("kind") != "chapter":
                bid = obj["id"]
                assert bid.startswith("cap12-"), f"ID sem prefixo cap12-: {bid}"
                assert bid not in seen_ids, f"ID duplicado: {bid}"
                seen_ids.add(bid)
            if obj.get("type") == "references":
                for item in obj.get("items", []):
                    assert item["cite"] in valid_refs, f"Referência inválida: {item['cite']}"
            if obj.get("type") == "codewalk" and obj.get("executable") is True:
                codewalks.append(obj)
            for val in obj.values():
                walk(val)

    walk(doc)
    assert len(codewalks) >= 1, "Esperado ao menos um codewalk executável em cap12.yaml."

    for cw in codewalks:
        code = cw["code"]
        n_lines = len(code.rstrip("\n").splitlines())
        for ann in cw.get("annotations", []):
            for part in ann["lines"].split(","):
                bounds = [int(x) for x in part.split("-")]
                assert 1 <= bounds[0] <= bounds[-1] <= n_lines, (
                    f"Anotação fora do intervalo de linhas (1..{n_lines}): {ann['lines']}"
                )
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Falha no codewalk {cw.get('id')}:\n{res.stderr}"
        print(f"[Codewalk {cw.get('id')}] Executado com sucesso:\n{res.stdout.strip()}")


if __name__ == "__main__":
    test_worked_example_1()
    test_worked_example_2()
    test_ex_12_1()
    test_ex_12_2()
    test_ex_12_3()
    test_ex_12_4()
    test_ex_12_5()
    test_yaml_integrity_and_codewalks()
    print("\nTodos os testes de verificação do Capítulo 12 passaram com sucesso!")
