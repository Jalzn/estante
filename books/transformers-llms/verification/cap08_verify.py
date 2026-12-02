"""Verificação computacional do Capítulo 08: Codificação posicional, sinusoides e ALiBi.

Valida 100% dos teoremas, exemplos trabalhados, checkpoints, código executável e
soluções dos exercícios do arquivo chapters/cap08.yaml.
"""

import math
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
import torch
import torch.nn.functional as F
import yaml


def _sinusoidal_pe(m: int, d: int, base: float = 10000.0) -> np.ndarray:
    """Calcula o vetor posicional sinusoidal de Vaswani em float64."""
    assert d % 2 == 0
    thetas = np.array([base ** (-2.0 * i / d) for i in range(d // 2)], dtype=np.float64)
    out = np.empty(d, dtype=np.float64)
    out[0::2] = np.sin(m * thetas)
    out[1::2] = np.cos(m * thetas)
    return out


def _shift_matrix(delta: int, d: int, base: float = 10000.0) -> np.ndarray:
    """Constrói a matriz bloco-diagonal ortogonal T_Delta das sinusoides."""
    assert d % 2 == 0
    mat = np.zeros((d, d), dtype=np.float64)
    for i in range(d // 2):
        th = base ** (-2.0 * i / d)
        c, s = math.cos(delta * th), math.sin(delta * th)
        mat[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = np.array([[c, s], [-s, c]])
    return mat


def test_theorem_equivariance_and_causal_prefix() -> None:
    """Valida Teorema 8.1 (equivariância SDPA/MHA) e Checkpoint 8.1 (prefixo causal)."""
    torch.manual_seed(42)
    t_len, d, dk, num_heads = 6, 8, 4, 2
    x = torch.randn(t_len, d, dtype=torch.float64)
    w_q = torch.randn(d, dk, dtype=torch.float64)
    w_k = torch.randn(d, dk, dtype=torch.float64)
    w_v = torch.randn(d, dk, dtype=torch.float64)

    def sdpa(inp: torch.Tensor, causal: bool = False) -> torch.Tensor:
        q, k, v = inp @ w_q, inp @ w_k, inp @ w_v
        scores = (q @ k.T) / math.sqrt(dk)
        if causal:
            mask = torch.triu(torch.full((t_len, t_len), float("-inf"), dtype=inp.dtype), diagonal=1)
            scores = scores + mask
        return F.softmax(scores, dim=-1) @ v

    perm = torch.tensor([4, 1, 5, 0, 3, 2])
    p_mat = torch.eye(t_len, dtype=torch.float64)[perm]
    assert torch.allclose(p_mat.T @ p_mat, torch.eye(t_len, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(sdpa(p_mat @ x), p_mat @ sdpa(x), atol=1e-12)

    # MHA completa
    wq_h = [torch.randn(d, dk, dtype=torch.float64) for _ in range(num_heads)]
    wk_h = [torch.randn(d, dk, dtype=torch.float64) for _ in range(num_heads)]
    wv_h = [torch.randn(d, dk, dtype=torch.float64) for _ in range(num_heads)]
    w_o = torch.randn(num_heads * dk, d, dtype=torch.float64)

    def mha(inp: torch.Tensor) -> torch.Tensor:
        outs = []
        for h in range(num_heads):
            q, k, v = inp @ wq_h[h], inp @ wk_h[h], inp @ wv_h[h]
            outs.append(F.softmax((q @ k.T) / math.sqrt(dk), dim=-1) @ v)
        return torch.cat(outs, dim=-1) @ w_o

    assert torch.allclose(mha(p_mat @ x), p_mat @ mha(x), atol=1e-12)

    # Checkpoint 8.1: permutação exclusiva do prefixo preserva a última saída causal
    perm_pref = torch.tensor([3, 0, 4, 2, 1, 5])
    p_pref = torch.eye(t_len, dtype=torch.float64)[perm_pref]
    y_orig = sdpa(x, causal=True)
    y_perm = sdpa(p_pref @ x, causal=True)
    assert torch.allclose(y_perm[-1], y_orig[-1], atol=1e-12)
    # Máscara causal quebra equivariância global
    assert not torch.allclose(y_perm, p_pref @ y_orig, atol=1e-3)
    print("[Teorema 8.1 / Chk 8.1] Equivariância SDPA/MHA e invariância do prefixo causal OK.")


def test_worked_example_sinusoid() -> None:
    """Valida Exemplo 8.1: d=4, p_1, T_2 p_1 = p_3 e p_1^T p_3."""
    p0 = _sinusoidal_pe(0, 4)
    p1 = _sinusoidal_pe(1, 4)
    p2 = _sinusoidal_pe(2, 4)
    p3 = _sinusoidal_pe(3, 4)
    t2 = _shift_matrix(2, 4)

    assert np.allclose(p1, np.array([0.841471, 0.540302, 0.010000, 0.999950]), atol=1e-6)
    assert np.allclose(t2 @ p1, p3, atol=1e-12)
    assert np.allclose(p3, np.array([0.141120, -0.989992, 0.029996, 0.999550]), atol=1e-6)
    assert np.allclose(t2.T @ t2, np.eye(4), atol=1e-12)
    assert math.isclose(float(np.linalg.det(t2)), 1.0, abs_tol=1e-12)

    dot_13 = float(np.dot(p1, p3))
    dot_02 = float(np.dot(p0, p2))
    dot_formula = math.cos(2.0 * 1.0) + math.cos(2.0 * 0.01)
    assert math.isclose(dot_13, dot_02, abs_tol=1e-12)
    assert math.isclose(dot_13, dot_formula, abs_tol=1e-12)
    assert math.isclose(dot_13, 0.583653, abs_tol=1e-6)
    assert math.isclose(float(np.dot(p1, p1)), 2.0, abs_tol=1e-12)
    print(f"[Ex 8.1] p_1^T p_3 = {dot_13:.6f}, ||T_2 p_1 - p_3|| = {np.linalg.norm(t2 @ p1 - p3):.2e}")


def test_worked_example_alibi() -> None:
    """Valida Exemplo 8.2 e Checkpoint 8.2: distribuições ALiBi e inclinações H=8 vs H=32."""
    deltas = np.array([3.0, 2.0, 1.0, 0.0])
    raw_scores = np.array([2.0, 2.0, 2.0, 2.0])

    # h = 1 (m_1 = 0.5)
    m1 = 2.0 ** (-8.0 * 1 / 8.0)
    assert math.isclose(m1, 0.5, abs_tol=1e-12)
    s1 = raw_scores - m1 * deltas
    p1 = np.exp(s1 - s1.max())
    p1 /= p1.sum()
    assert np.allclose(p1, np.array([0.10154, 0.16741, 0.27600, 0.45505]), atol=1e-5)
    assert math.isclose(p1[3] / p1[0], math.exp(1.5), rel_tol=1e-12)
    assert math.isclose(math.exp(1.5), 4.481689, abs_tol=1e-5)

    # h = 8 (m_8 = 1/256)
    m8 = 2.0 ** (-8.0 * 8 / 8.0)
    assert math.isclose(m8, 1.0 / 256.0, abs_tol=1e-12)
    s8 = raw_scores - m8 * deltas
    p8 = np.exp(s8 - s8.max())
    p8 /= p8.sum()
    assert np.allclose(p8, np.array([0.24854, 0.24951, 0.25049, 0.25147]), atol=1e-5)
    assert math.isclose(p8[3] / p8[0], math.exp(3.0 / 256.0), rel_tol=1e-12)
    assert math.isclose(math.exp(3.0 / 256.0), 1.011788, abs_tol=1e-5)

    # Barreira needle-in-a-haystack
    assert math.isclose(m8 * 2048.0, 8.0, abs_tol=1e-12)
    assert math.isclose(m8 * 10000.0, 39.0625, abs_tol=1e-12)

    # Checkpoint 8.2: H = 32 mantém m_32 = 1/256 e aumenta m_1 para 2^(-0.25)
    m1_32 = 2.0 ** (-8.0 * 1 / 32.0)
    m32_32 = 2.0 ** (-8.0 * 32 / 32.0)
    assert math.isclose(m32_32, m8, abs_tol=1e-12)
    assert math.isclose(m1_32, 0.840896, abs_tol=1e-5)
    assert m1_32 > m1
    print(f"[Ex 8.2 / Chk 8.2] h=1: {p1.round(5)}, h=8: {p8.round(5)}, m1(H=32)={m1_32:.6f}, m32={m32_32:.8f}")


def test_ex_8_1() -> None:
    """Valida Exercício 1 (warmup): frequências e comprimentos de onda para d=64."""
    d = 64
    expected = {
        0: (1.0, 2.0 * math.pi),
        16: (0.01, 200.0 * math.pi),
        31: (10.0 ** (-31.0 / 8.0), 2.0 * math.pi * (10.0 ** (31.0 / 8.0))),
    }
    for i, (exp_th, exp_lam) in expected.items():
        th = 10000.0 ** (-2.0 * i / d)
        lam = 2.0 * math.pi / th
        assert math.isclose(th, exp_th, rel_tol=1e-12)
        assert math.isclose(lam, exp_lam, rel_tol=1e-12)
    assert math.isclose(expected[31][0], 0.00013335, abs_tol=1e-7)
    assert math.isclose(expected[31][1], 47117.24, abs_tol=1e-2)
    print("[Exercício 1] Frequências e comprimentos de onda (d=64) OK.")


def test_ex_8_2() -> None:
    """Valida Exercício 2 (fading): expansão dos 4 termos aditivos em d=2."""
    x = np.array([1.0, 0.0])
    p1 = _sinusoidal_pe(1, 2)
    p3 = _sinusoidal_pe(3, 2)
    p2 = _sinusoidal_pe(2, 2)
    p4 = _sinusoidal_pe(4, 2)

    cc = float(np.dot(x, x))
    cp = float(np.dot(x, p3))
    pc = float(np.dot(p1, x))
    pp = float(np.dot(p1, p3))
    total_13 = float(np.dot(x + p1, x + p3))
    total_24 = float(np.dot(x + p2, x + p4))

    assert math.isclose(cc, 1.0, abs_tol=1e-12)
    assert math.isclose(cp, 0.141120, abs_tol=1e-6)
    assert math.isclose(pc, 0.841471, abs_tol=1e-6)
    assert math.isclose(pp, -0.416147, abs_tol=1e-6)
    assert math.isclose(cc + cp + pc + pp, total_13, abs_tol=1e-12)
    assert math.isclose(total_13, 1.566444, abs_tol=1e-6)
    assert math.isclose(total_24, 0.736348, abs_tol=1e-6)
    assert not math.isclose(total_13, total_24, abs_tol=1e-2)
    print(f"[Exercício 2] total(1,3)={total_13:.6f}, total(2,4)={total_24:.6f}")


def test_ex_8_3() -> None:
    """Valida Exercício 3 (application): alcance efetivo Delta_1% e penalização em 16384."""
    expected_d1 = {1: 9.21034, 4: 73.68272, 8: 1178.92356}
    expected_pen = {1: 8192.0, 4: 1024.0, 8: 64.0}
    for h in [1, 4, 8]:
        mh = 2.0 ** (-8.0 * h / 8.0)
        d1 = math.log(100.0) / mh
        pen = mh * 16384.0
        assert math.isclose(d1, expected_d1[h], abs_tol=1e-4)
        assert math.isclose(pen, expected_pen[h], abs_tol=1e-12)
    print("[Exercício 3] Alcance efetivo Delta_1% e penalizações em 16 384 OK.")


def test_ex_8_4() -> None:
    """Valida Exercício 4 (proof): ortogonalidade de P e equivariância de bloco Transformer completo."""
    torch.manual_seed(99)
    t_len, d = 5, 6
    x = torch.randn(t_len, d, dtype=torch.float64)
    w_q = torch.randn(d, d, dtype=torch.float64)
    w_k = torch.randn(d, d, dtype=torch.float64)
    w_v = torch.randn(d, d, dtype=torch.float64)
    w1 = torch.randn(d, 2 * d, dtype=torch.float64)
    w2 = torch.randn(2 * d, d, dtype=torch.float64)

    def block_bidir(inp: torch.Tensor) -> torch.Tensor:
        q, k, v = inp @ w_q, inp @ w_k, inp @ w_v
        attn_out = F.softmax((q @ k.T) / math.sqrt(d), dim=-1) @ v
        h = inp + attn_out
        mlp_out = F.gelu(h @ w1) @ w2
        return h + mlp_out

    perm = torch.tensor([3, 4, 0, 2, 1])
    p_mat = torch.eye(t_len, dtype=torch.float64)[perm]
    assert torch.allclose(p_mat.T @ p_mat, torch.eye(t_len, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(p_mat @ p_mat.T, torch.eye(t_len, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(block_bidir(p_mat @ x), p_mat @ block_bidir(x), atol=1e-12)
    print("[Exercício 4] Ortogonalidade de P e equivariância do bloco bidirecional completo OK.")


def test_ex_8_5() -> None:
    """Valida Exercício 5 (interleaved): ||p_m||^2 = d/2 vs E[||x_m||^2] para sigma=0.02."""
    sigma = 0.02
    for d in [512, 4096]:
        p_vec = _sinusoidal_pe(17, d)
        norm_p_sq = float(np.dot(p_vec, p_vec))
        assert math.isclose(norm_p_sq, d / 2.0, abs_tol=1e-10)
        e_norm_x_sq = d * (sigma ** 2)
        ratio = math.sqrt(norm_p_sq / e_norm_x_sq)
        assert math.isclose(ratio, 1.0 / (math.sqrt(2.0) * sigma), rel_tol=1e-12)
        assert math.isclose(ratio, 35.355339, abs_tol=1e-5)
    assert math.isclose(512 * (sigma ** 2), 0.2048, abs_tol=1e-12)
    assert math.isclose(4096 * (sigma ** 2), 1.6384, abs_tol=1e-12)
    print("[Exercício 5] Razão ||p_m|| / sqrt(E[||x_m||^2]) = 35.36 OK.")


def test_yaml_integrity_and_codewalks() -> None:
    """Valida integridade YAML, anotações de linhas e executa todos os codewalks executáveis."""
    cap_path = Path(__file__).resolve().parent.parent / "chapters" / "cap08.yaml"
    raw = cap_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    assert data["id"] == "cap08"

    # Verifica ausência de caracteres de controle ASCII corrompidos por escape YAML
    ctrl_re = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

    def walk_strings(obj: object) -> None:
        if isinstance(obj, str):
            assert not ctrl_re.search(obj), f"Caractere de controle ASCII detectado em: {obj!r}"
        elif isinstance(obj, list):
            for item in obj:
                walk_strings(item)
        elif isinstance(obj, dict):
            for val in obj.values():
                walk_strings(val)

    walk_strings(data)

    count = 0
    for block in data["blocks"]:
        if block.get("type") == "codewalk" and block.get("executable") is True:
            code = block["code"]
            n_lines = len(code.splitlines())
            for ann in block.get("annotations", []):
                for part in ann["lines"].split(","):
                    if "-" in part:
                        a, b = map(int, part.split("-"))
                        assert 1 <= a <= b <= n_lines, f"Range inválido {part} (total {n_lines})"
                    else:
                        a = int(part)
                        assert 1 <= a <= n_lines, f"Linha inválida {a} (total {n_lines})"
            res = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"Codewalk {block.get('id')} falhou: {res.stderr}"
            count += 1
    assert count >= 1
    print(f"[YAML / Codewalks] cap08.yaml íntegro e {count} codewalk(s) executável(is) validado(s).")


if __name__ == "__main__":
    test_theorem_equivariance_and_causal_prefix()
    test_worked_example_sinusoid()
    test_worked_example_alibi()
    test_ex_8_1()
    test_ex_8_2()
    test_ex_8_3()
    test_ex_8_4()
    test_ex_8_5()
    test_yaml_integrity_and_codewalks()
    print("OK: todas as verificações do Capítulo 08 passaram.")
