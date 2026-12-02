"""Verificação computacional do Capítulo 13: Interpretabilidade mecanística.

Valida 100% das proposições, teoremas, exemplos trabalhados, código executável
standalone em PyTorch e soluções dos exercícios do arquivo chapters/cap13.yaml.
"""

import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Set
import numpy as np
import torch
import yaml


CHAPTER_PATH = Path(__file__).resolve().parent.parent / "chapters" / "cap13.yaml"
REFS_PATH = Path(__file__).resolve().parent.parent / "references.yaml"


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    e = np.exp(shifted)
    return e / np.sum(e)


def test_prop_superposition_jl() -> None:
    """Valida Proposição 13.1: cota exponencial m = floor(exp(d * eps^2 / 4))."""
    d_7b = 4096
    m_eps_01 = int(math.floor(math.exp(d_7b * (0.1 ** 2) / 4.0)))
    assert m_eps_01 == 28_001
    m_eps_02 = math.exp(d_7b * (0.2 ** 2) / 4.0)
    assert m_eps_02 > 6.1e17

    # Verificação empírica construtiva em d=256 com eps=0.35: m = floor(exp(256*0.1225/4)) = 2540 > d
    d_small = 256
    eps = 0.35
    rng = np.random.default_rng(13)
    m_emp = 512  # 2x a dimensão
    vecs = rng.choice([-1.0, 1.0], size=(m_emp, d_small)) / math.sqrt(d_small)
    gram = np.einsum("ik,jk->ij", vecs, vecs)
    np.fill_diagonal(gram, 0.0)
    max_off = float(np.max(np.abs(gram)))
    assert max_off <= eps, f"Esperado max_off <= {eps}, obtido {max_off}"
    print(f"[Prop 13.1] d=4096 eps=0.1 -> m={m_eps_01}; empírico d=256 m=512 max|u_a^T u_b|={max_off:.4f} OK.")


def test_worked_example_1() -> None:
    """Valida Exemplo 13.1: circuito de indução em [A, B, C, A] com gamma=6.0."""
    gamma = 6.0
    logits = np.array([0.0, gamma, 0.0, 0.0], dtype=np.float64)
    probs = _softmax(logits)
    z4 = math.exp(6.0) + 3.0
    assert math.isclose(z4, 406.4287934927351, rel_tol=1e-9)
    assert math.isclose(float(probs[1]), math.exp(6.0) / z4, abs_tol=1e-12)
    assert math.isclose(round(float(probs[1]), 6), 0.992619, abs_tol=1e-12)
    assert math.isclose(float(probs[0]), 1.0 / z4, abs_tol=1e-12)
    # Coeficiente de e_A (posições 0 e 3), e_B (posição 1), e_C (posição 2)
    coef_a = float(probs[0] + probs[3])
    coef_b = float(probs[1])
    coef_c = float(probs[2])
    assert math.isclose(round(coef_a, 6), 0.004921, abs_tol=1e-12)
    assert math.isclose(round(coef_b, 6), 0.992619, abs_tol=1e-12)
    assert math.isclose(round(coef_c, 6), 0.002460, abs_tol=1e-12)
    print(f"[Exemplo 13.1] A2[4,2]={coef_b:.6f} (99.26%), e_A={coef_a:.6f}, e_C={coef_c:.6f} OK.")


def test_worked_example_2() -> None:
    """Valida Exemplo 13.2: 2 passos de GD vs. 2 camadas de atenção linear em R^2."""
    x_ctx = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    y_ctx = np.array([2.0, -1.0], dtype=np.float64)
    x_q = np.array([2.0, 3.0], dtype=np.float64)
    eta = 0.5
    n = 2

    # GD direto
    w0 = np.zeros(2, dtype=np.float64)
    grad0 = (x_ctx.T @ (x_ctx @ w0 - y_ctx)) / n
    w1 = w0 - eta * grad0
    grad1 = (x_ctx.T @ (x_ctx @ w1 - y_ctx)) / n
    w2 = w1 - eta * grad1

    assert np.allclose(grad0, np.array([-1.0, 0.5]), atol=1e-12)
    assert np.allclose(w1, np.array([0.5, -0.25]), atol=1e-12)
    assert math.isclose(float(w1 @ x_q), 0.25, abs_tol=1e-12)
    assert np.allclose(grad1, np.array([-0.75, 0.375]), atol=1e-12)
    assert np.allclose(w2, np.array([0.875, -0.4375]), atol=1e-12)
    assert math.isclose(float(w2 @ x_q), 0.4375, abs_tol=1e-12)

    # Atenção linear do Teorema 13.1
    e_mat = np.array([
        [1.0, 0.0, 2.0],
        [0.0, 1.0, -1.0],
        [2.0, 3.0, 0.0],
    ], dtype=np.float64)
    wq = np.diag([1.0, 1.0, 0.0])
    wpv = np.diag([0.0, 0.0, -eta / n])

    # Camada 1
    s1 = (e_mat @ wq.T) @ (e_mat[:n] @ wq.T).T
    e1 = e_mat + (s1 @ e_mat[:n]) @ wpv.T
    assert np.allclose(e1[:n, 2], np.array([1.5, -0.75]), atol=1e-12)
    assert math.isclose(float(-e1[2, 2]), 0.25, abs_tol=1e-12)

    # Camada 2
    s2 = (e1 @ wq.T) @ (e1[:n] @ wq.T).T
    e2 = e1 + (s2 @ e1[:n]) @ wpv.T
    assert math.isclose(float(-e2[2, 2]), 0.4375, abs_tol=1e-12)
    print("[Exemplo 13.2] Camada 1 (-e=0.25) e Camada 2 (-e=0.4375) == GD exato OK.")


def test_ex_13_1() -> None:
    """Valida Exercício 13.1: attention sink com s_{5,1}=8 e colapso ao remover <BOS>."""
    logits = np.array([8.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    p = _softmax(logits)
    u = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    out_with_bos = p @ u
    norm_with = float(np.linalg.norm(out_with_bos))
    assert math.isclose(float(p[0]), 0.998659947638337, abs_tol=1e-12)
    assert math.isclose(norm_with, 0.0013400523616629656, abs_tol=1e-12)

    # Sem <BOS>
    p_no = _softmax(logits[1:])
    out_no_bos = p_no @ u[1:]
    norm_no = float(np.linalg.norm(out_no_bos))
    assert math.isclose(norm_no, 1.0, abs_tol=1e-12)
    ratio = norm_no / norm_with
    assert math.isclose(ratio, (math.exp(8.0) + 4.0) / 4.0, rel_tol=1e-12)
    assert math.isclose(round(ratio, 2), 746.24, abs_tol=1e-12)
    print(f"[Ex 13.1] A51={p[0]:.6f}, ||dx||={norm_with:.6f} -> {norm_no:.1f} ({ratio:.2f}x) OK.")


def test_ex_13_2() -> None:
    """Valida Exercício 13.2: composição K pura (||M_K||_F=sqrt(2)) e zero composição V."""
    t_ov1 = np.array([
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [0, 1, 0, 0],
    ], dtype=np.float64)
    wk2 = np.array([
        [0, 0],
        [0, 0],
        [1, 0],
        [0, 1],
    ], dtype=np.float64)
    t_ov2 = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ], dtype=np.float64)

    m_k = wk2.T @ t_ov1
    m_v = t_ov2 @ t_ov1
    assert np.allclose(m_k, np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64), atol=1e-12)
    assert math.isclose(float(np.linalg.norm(m_k, "fro")), math.sqrt(2.0), abs_tol=1e-12)
    assert np.allclose(m_v, np.zeros((4, 4), dtype=np.float64), atol=1e-12)
    assert math.isclose(float(np.linalg.norm(m_v, "fro")), 0.0, abs_tol=1e-12)
    print("[Ex 13.2] ||M_K||_F = sqrt(2), M_V = 0 OK.")


def test_ex_13_3() -> None:
    """Valida Exercício 13.3: circuito de indução de 2-gramas [A, X, B, D, A, X] -> B."""
    seq = [0, 1, 2, 3, 0, 1]
    v_size = 4
    t_len = len(seq)
    eye_v = np.eye(v_size, dtype=np.float64)
    x0 = np.zeros((t_len, 3 * v_size), dtype=np.float64)
    for t, tok in enumerate(seq):
        x0[t, :v_size] = eye_v[tok]

    x1 = x0.copy()
    for t in range(t_len):
        if t >= 1:
            x1[t, v_size : 2 * v_size] = x0[t - 1, :v_size]
        if t >= 2:
            x1[t, 2 * v_size : 3 * v_size] = x0[t - 2, :v_size]

    gamma = 5.0
    q2 = np.concatenate([x1[:, :v_size], x1[:, v_size : 2 * v_size]], axis=1)
    k2 = np.concatenate([x1[:, v_size : 2 * v_size], x1[:, 2 * v_size : 3 * v_size]], axis=1)
    scores = gamma * (q2 @ k2.T)
    assert np.allclose(scores[-1], np.array([0.0, 0.0, 10.0, 0.0, 0.0, 0.0]), atol=1e-12)
    probs = _softmax(scores[-1])
    expected_p = math.exp(10.0) / (math.exp(10.0) + 5.0)
    assert math.isclose(float(probs[2]), expected_p, abs_tol=1e-12)
    assert math.isclose(float(probs[2]), 0.9997730519582375, abs_tol=1e-12)
    assert math.isclose(math.exp(5.0), 148.4131591025766, rel_tol=1e-9)
    print(f"[Ex 13.3] 2-gram induction A[6,3]={probs[2]:.6f} (99.98%) OK.")


def test_ex_13_4() -> None:
    """Valida Exercício 13.4: convergência espectral de L camadas ICL = GD."""
    x_mat = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    y_vec = np.array([2.0, -1.0, 1.5], dtype=np.float64)
    n = x_mat.shape[0]
    h_mat = (x_mat.T @ x_mat) / n
    eigvals = np.linalg.eigvalsh(h_mat)
    assert np.allclose(eigvals, np.array([1.0 / 3.0, 1.0]), atol=1e-12)
    eta_max = 2.0 / float(eigvals.max())
    assert math.isclose(eta_max, 2.0, abs_tol=1e-12)

    w_star = np.linalg.solve(h_mat, (x_mat.T @ y_vec) / n)
    # Verifica identidade exata w_l - w* = (I - eta H)^l (-w*) e convergência em eta=1.0
    eta = 1.0
    w = np.zeros(2, dtype=np.float64)
    for ell in range(1, 41):
        w = w - eta * (h_mat @ w - (x_mat.T @ y_vec) / n)
        rhs = np.linalg.matrix_power(np.eye(2) - eta * h_mat, ell) @ (-w_star)
        assert np.allclose(w - w_star, rhs, atol=1e-12)
    assert np.linalg.norm(w - w_star) < 1e-6

    # Verifica divergência para eta=2.1 > 2.0
    eig_div = np.linalg.eigvalsh(np.eye(2) - 2.1 * h_mat)
    assert np.max(np.abs(eig_div)) > 1.05
    print(f"[Ex 13.4] eigvals(H)=[1/3, 1], eta_max={eta_max:.1f}, convergência/divergência OK.")


def test_ex_13_5() -> None:
    """Valida Exercício 13.5: RoPE previous-token head (d_k=8, m=5) e cota de superposição."""
    dk = 8
    base = 10000.0
    thetas = np.array([base ** (-2.0 * r / dk) for r in range(dk // 2)], dtype=np.float64)

    def apply_rope(v: np.ndarray, pos: int) -> np.ndarray:
        out = np.empty_like(v, dtype=np.float64)
        for r, th in enumerate(thetas):
            c, s = math.cos(pos * th), math.sin(pos * th)
            out[2 * r] = c * v[2 * r] - s * v[2 * r + 1]
            out[2 * r + 1] = s * v[2 * r] + c * v[2 * r + 1]
        return out

    q_base = np.array([1.0, 0.0] * (dk // 2), dtype=np.float64)
    k_base = apply_rope(q_base, 1)
    m = 5
    scores = [float(np.dot(apply_rope(q_base, m), apply_rope(k_base, n_pos))) for n_pos in range(6)]
    expected = [2.2666, 1.9649, 2.5637, 3.5353, 4.0000, 3.5353]
    assert np.allclose(scores, expected, atol=1e-4)
    assert int(np.argmax(scores)) == m - 1
    assert math.isclose(scores[3], scores[5], abs_tol=1e-12)

    # Cota de superposição em d_k = 128 e 8 cabeças (1024 dims)
    m_single = math.exp(128.0 * (0.6 ** 2) / 4.0)
    assert math.isclose(m_single, 100709.985, rel_tol=1e-4)
    m_multi = math.exp(1024.0 * (0.25 ** 2) / 4.0)
    assert m_multi > 8.8e6
    print(f"[Ex 13.5] RoPE pico em n=4 (score=4.0), simetria n=3/n=5={scores[3]:.4f}, superposição OK.")


def test_yaml_integrity_and_codewalks() -> None:
    """Valida integridade YAML, citações, IDs únicos e executa todos os codewalks PyTorch."""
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
            for bracket in re.findall(r"\[(@[^\]]+)\]", obj):
                for key in cite_re.findall(bracket):
                    assert key in valid_refs, f"Citação inexistente em references.yaml: @{key}"
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
        elif isinstance(obj, dict):
            if "id" in obj and isinstance(obj["id"], str) and obj.get("kind") != "chapter":
                bid = obj["id"]
                assert bid.startswith("cap13-"), f"ID sem prefixo cap13-: {bid}"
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
    assert len(codewalks) >= 1, "Esperado ao menos um codewalk executável em cap13.yaml."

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
    assert torch.__version__ is not None
    test_prop_superposition_jl()
    test_worked_example_1()
    test_worked_example_2()
    test_ex_13_1()
    test_ex_13_2()
    test_ex_13_3()
    test_ex_13_4()
    test_ex_13_5()
    test_yaml_integrity_and_codewalks()
    print("\nTodos os testes de verificação do Capítulo 13 passaram com sucesso!")
