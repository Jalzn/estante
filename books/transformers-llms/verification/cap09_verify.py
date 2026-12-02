"""Verificação computacional do Capítulo 09: RoPE e extensão de janelas de contexto.

Valida 100% dos teoremas, animação Manim, exemplos trabalhados, checkpoints, código
executável e soluções dos exercícios do arquivo chapters/cap09.yaml.
"""

import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Tuple
import numpy as np
import torch
import yaml


def _rope_matrix(m: int, dk: int, base: float = 10000.0) -> np.ndarray:
    """Constrói a matriz real bloco-diagonal ortogonal R_{Theta, m}."""
    assert dk % 2 == 0
    mat = np.zeros((dk, dk), dtype=np.float64)
    for r in range(dk // 2):
        th = base ** (-2.0 * r / dk)
        c, s = math.cos(m * th), math.sin(m * th)
        mat[2 * r : 2 * r + 2, 2 * r : 2 * r + 2] = np.array([[c, -s], [s, c]])
    return mat


def _apply_rope_fast(x: np.ndarray, m: int, base: float = 10000.0) -> np.ndarray:
    """Aplicação O(d_k) do RoPE por pares adjacentes."""
    dk = x.shape[-1]
    assert dk % 2 == 0
    r_idx = np.arange(dk // 2, dtype=np.float64)
    angles = m * (base ** (-2.0 * r_idx / dk))
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    xe, xo = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x, dtype=np.float64)
    out[..., 0::2] = xe * cos_a - xo * sin_a
    out[..., 1::2] = xe * sin_a + xo * cos_a
    return out


def test_manim_animation_values() -> None:
    """Valida os números exatos citados nos 3 marcos da animação rope-rotacao.mp4."""
    th0, th1 = 0.45, 0.15
    q = np.array([1.0, 0.0, 1.0, 0.0])
    k = np.array([1.0, 0.0, 1.0, 0.0])

    def rot_custom(vec: np.ndarray, pos: int) -> np.ndarray:
        out = np.empty_like(vec)
        for idx, th in enumerate([th0, th1]):
            c, s = math.cos(pos * th), math.sin(pos * th)
            x0, x1 = vec[2 * idx], vec[2 * idx + 1]
            out[2 * idx] = c * x0 - s * x1
            out[2 * idx + 1] = s * x0 + c * x1
        return out

    dot_00 = float(np.dot(rot_custom(q, 0), rot_custom(k, 0)))
    dot_14 = float(np.dot(rot_custom(q, 1), rot_custom(k, 4)))
    dot_47 = float(np.dot(rot_custom(q, 4), rot_custom(k, 7)))
    assert math.isclose(dot_00, 2.0, abs_tol=1e-12)
    assert math.isclose(dot_14, dot_47, abs_tol=1e-12)
    assert math.isclose(dot_14, math.cos(1.35) + math.cos(0.45), abs_tol=1e-12)
    assert math.isclose(round(dot_14, 2), 1.12, abs_tol=1e-12)
    print(f"[Manim rope-rotacao] (0,0)={dot_00:.2f}, (1,4)={dot_14:.6f} (~1.12), (4,7)={dot_47:.6f}")


def test_theorem_rope_and_abel() -> None:
    """Valida Teorema 9.1: dependência relativa, isometria e identidade exata de Abel."""
    rng = np.random.default_rng(123)
    dk = 32
    m_pairs = dk // 2
    q = rng.standard_normal(dk)
    k = rng.standard_normal(dk)
    m, n = 5, 19
    delta = n - m

    r_m = _rope_matrix(m, dk)
    r_n = _rope_matrix(n, dk)
    r_delta = _rope_matrix(delta, dk)

    q_m = _apply_rope_fast(q, m)
    k_n = _apply_rope_fast(k, n)
    assert np.allclose(q_m, np.einsum("ij,j->i", r_m, q), atol=1e-12)
    assert np.allclose(k_n, np.einsum("ij,j->i", r_n, k), atol=1e-12)
    # Parte (1): dependência relativa
    assert np.allclose(np.einsum("ji,jk->ik", r_m, r_n), r_delta, atol=1e-12)
    dot_direct = float(np.dot(q_m, k_n))
    dot_rel = float(np.dot(q, np.einsum("ij,j->i", r_delta, k)))
    assert math.isclose(dot_direct, dot_rel, abs_tol=1e-12)
    # Parte (2): preservação de norma
    assert math.isclose(float(np.linalg.norm(q_m)), float(np.linalg.norm(q)), abs_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(k_n)), float(np.linalg.norm(k)), abs_tol=1e-12)

    # Parte (3): identidade exata da soma de Abel e desigualdade
    thetas = np.array([10000.0 ** (-2.0 * r / dk) for r in range(m_pairs)], dtype=np.float64)
    q_c = q[0::2] + 1j * q[1::2]
    k_c = k[0::2] + 1j * k[1::2]
    h = np.conj(q_c) * k_c
    phasors = np.exp(1j * delta * thetas)
    s_partial = np.cumsum(phasors)

    h_ext = np.concatenate([h, np.array([0.0 + 0.0j])])
    abel_sum = np.sum((h_ext[:-1] - h_ext[1:]) * s_partial)
    assert math.isclose(float(np.real(abel_sum)), dot_direct, abs_tol=1e-12)
    rhs_bound = float(np.max(np.abs(h_ext[:-1] - h_ext[1:])) * np.sum(np.abs(s_partial)))
    assert abs(dot_direct) <= rhs_bound + 1e-12
    print(f"[Teorema 9.1] |dot|={abs(dot_direct):.4f} <= Abel bound={rhs_bound:.4f} OK.")


def test_worked_example_rope() -> None:
    """Valida Exemplo 9.1: d_k=4, q=(1,0,1,0), k=(0,1,1,0), (m=1, n=4) e (4, 1)."""
    q = np.array([1.0, 0.0, 1.0, 0.0])
    k = np.array([0.0, 1.0, 1.0, 0.0])
    q1 = _apply_rope_fast(q, 1)
    k4 = _apply_rope_fast(k, 4)
    q11 = _apply_rope_fast(q, 11)
    k14 = _apply_rope_fast(k, 14)

    assert np.allclose(q1, np.array([0.540302, 0.841471, 0.999950, 0.010000]), atol=1e-6)
    assert np.allclose(k4, np.array([0.756802, -0.653644, 0.999200, 0.039989]), atol=1e-6)

    dot_14 = float(np.dot(q1, k4))
    dot_11_14 = float(np.dot(q11, k14))
    dot_rel = -math.sin(3.0) + math.cos(0.03)
    dot_rev = float(np.dot(_apply_rope_fast(q, 4), _apply_rope_fast(k, 1)))
    dot_rev_formula = math.sin(3.0) + math.cos(0.03)

    assert math.isclose(dot_14, dot_rel, abs_tol=1e-12)
    assert math.isclose(dot_14, dot_11_14, abs_tol=1e-12)
    assert math.isclose(dot_14, 0.858430, abs_tol=1e-6)
    assert math.isclose(dot_rev, dot_rev_formula, abs_tol=1e-12)
    assert math.isclose(dot_rev, 1.140670, abs_tol=1e-6)
    assert math.isclose(float(np.linalg.norm(q1)), math.sqrt(2.0), abs_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(k4)), math.sqrt(2.0), abs_tol=1e-12)
    print(f"[Ex 9.1] dot(1,4)={dot_14:.6f}, dot(4,1)={dot_rev:.6f}")


def _yarn_freq_and_temp(
    dk: int, t_train: float, scale: float, base: float = 10000.0, alpha: float = 1.0, beta: float = 32.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    r_idx = np.arange(dk // 2, dtype=np.float64)
    thetas = base ** (-2.0 * r_idx / dk)
    rotations = t_train * thetas / (2.0 * math.pi)
    gamma = np.clip((rotations - alpha) / (beta - alpha), 0.0, 1.0)
    yarn_th = (1.0 - gamma) * (thetas / scale) + gamma * thetas
    sqrt_inv_t = 0.1 * math.log(scale) + 1.0
    return thetas, rotations, yarn_th, sqrt_inv_t


def test_worked_example_yarn() -> None:
    """Valida Exemplo 9.2 e Checkpoint 9.2: extensão s=8 em d_k=128 (T_train=4096)."""
    dk, base, t_train, s = 128, 10000.0, 4096.0, 8.0
    b_ntk = base * (s ** (dk / (dk - 2.0)))
    assert math.isclose(b_ntk, 82684.6226, abs_tol=1e-3)

    thetas, rotations, yarn_th, sqrt_inv_t = _yarn_freq_and_temp(dk, t_train, s, base)
    ntk_th = b_ntk ** (-2.0 * np.arange(dk // 2) / dk)
    pi_th = thetas / s

    # r = 0
    assert math.isclose(thetas[0], 1.0, abs_tol=1e-12)
    assert math.isclose(pi_th[0], 0.125, abs_tol=1e-12)
    assert math.isclose(ntk_th[0], 1.0, abs_tol=1e-12)
    assert math.isclose(yarn_th[0], 1.0, abs_tol=1e-12)
    assert math.isclose(rotations[0], 651.8986, abs_tol=1e-3)

    # r = 32
    assert math.isclose(thetas[32], 0.01, abs_tol=1e-12)
    assert math.isclose(pi_th[32], 0.00125, abs_tol=1e-12)
    assert math.isclose(ntk_th[32], 0.003478, abs_tol=1e-6)
    assert math.isclose(rotations[32], 6.5190, abs_tol=1e-4)
    assert math.isclose(yarn_th[32], 0.002808, abs_tol=1e-6)

    # r = 63: PI == NTK == YaRN
    assert math.isclose(pi_th[63], ntk_th[63], rel_tol=1e-12)
    assert math.isclose(pi_th[63], yarn_th[63], rel_tol=1e-12)
    assert math.isclose(yarn_th[63], 1.4435e-5, abs_tol=1e-9)

    # Temperatura YaRN
    inv_t = sqrt_inv_t ** 2
    assert math.isclose(sqrt_inv_t, 1.207944, abs_tol=1e-6)
    assert math.isclose(inv_t, 1.459129, abs_tol=1e-6)
    assert math.isclose(1.0 / inv_t, 0.685340, abs_tol=1e-5)

    # Checkpoint 9.2 (s = 16): r = 0 sob PI = 1/16 = 0.0625 rad (~3.58 deg)
    assert math.isclose(1.0 / 16.0, 0.0625, abs_tol=1e-12)
    assert math.isclose(math.degrees(0.0625), 3.580986, abs_tol=1e-3)
    print(f"[Ex 9.2 / Chk 9.2] b_ntk={b_ntk:.2f}, theta_32^YaRN={yarn_th[32]:.6f}, sqrt(1/t)={sqrt_inv_t:.6f}")


def test_ex_9_1() -> None:
    """Valida Exercício 1 (warmup): d_k=2, theta_0=pi/4, m=1, n=3."""
    th0 = math.pi / 4.0
    q = np.array([1.0, 0.0])
    k = np.array([1.0, 1.0])

    def rot(v: np.ndarray, phi: float) -> np.ndarray:
        c, s = math.cos(phi), math.sin(phi)
        return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

    q1 = rot(q, 1.0 * th0)
    k3 = rot(k, 3.0 * th0)
    assert np.allclose(q1, np.array([math.sqrt(2) / 2, math.sqrt(2) / 2]), atol=1e-12)
    assert np.allclose(k3, np.array([-math.sqrt(2), 0.0]), atol=1e-12)
    assert math.isclose(float(np.dot(q1, k3)), -1.0, abs_tol=1e-12)
    assert math.isclose(float(np.dot(q, rot(k, 2.0 * th0))), -1.0, abs_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(q1)), 1.0, abs_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(k3)), math.sqrt(2.0), abs_tol=1e-12)
    print("[Exercício 1] RoPE 2D manual: dot = -1.0 OK.")


def test_ex_9_2() -> None:
    """Valida Exercício 2 (fading): classificação YaRN para d_k=64, T_train=2048, s=4."""
    dk, t_train, s, base, alpha, beta = 64, 2048.0, 4.0, 10000.0, 1.0, 32.0
    r_beta = (dk / 2.0) * math.log(t_train / (2.0 * math.pi * beta)) / math.log(base)
    r_alpha = (dk / 2.0) * math.log(t_train / (2.0 * math.pi * alpha)) / math.log(base)
    assert math.isclose(r_beta, 8.0640, abs_tol=1e-4)
    assert math.isclose(r_alpha, 20.1052, abs_tol=1e-4)

    thetas, rotations, yarn_th, sqrt_inv_t = _yarn_freq_and_temp(dk, t_train, s, base, alpha, beta)
    high = int(np.sum(rotations > beta))
    mid = int(np.sum((rotations >= alpha) & (rotations <= beta)))
    low = int(np.sum(rotations < alpha))
    assert (high, mid, low) == (9, 12, 11)
    assert high + mid + low == 32

    assert math.isclose(thetas[12], 0.031623, abs_tol=1e-6)
    assert math.isclose(rotations[12], 10.3074, abs_tol=1e-4)
    assert math.isclose(yarn_th[12], 0.015026, abs_tol=1e-6)
    assert math.isclose(sqrt_inv_t, 1.138629, abs_tol=1e-6)
    print(f"[Exercício 2] YaRN d_k=64: faixas=({high},{mid},{low}), theta_12^YaRN={yarn_th[12]:.6f}")


def test_ex_9_3() -> None:
    """Valida Exercício 3 (engineering): isomorfismo adjacente <-> half-split e KV cache."""
    rng = np.random.default_rng(7)
    dk = 16
    m_pairs = dk // 2
    q = rng.standard_normal(dk)
    k = rng.standard_normal(dk)

    # Permutação Pi: [0, 2, ..., dk-2, 1, 3, ..., dk-1]
    perm = list(range(0, dk, 2)) + list(range(1, dk, 2))
    pi_mat = np.eye(dk)[perm]
    assert np.allclose(np.einsum("ji,jk->ik", pi_mat, pi_mat), np.eye(dk), atol=1e-12)

    def apply_half_split(x_half: np.ndarray, pos: int) -> np.ndarray:
        r_idx = np.arange(m_pairs, dtype=np.float64)
        ang = pos * (10000.0 ** (-2.0 * r_idx / dk))
        c, s = np.cos(ang), np.sin(ang)
        x1, x2 = x_half[:m_pairs], x_half[m_pairs:]
        return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c])

    m, n = 4, 13
    q_half = np.einsum("ij,j->i", pi_mat, q)
    k_half = np.einsum("ij,j->i", pi_mat, k)
    dot_adj = float(np.dot(_apply_rope_fast(q, m), _apply_rope_fast(k, n)))
    dot_half = float(np.dot(apply_half_split(q_half, m), apply_half_split(k_half, n)))
    assert math.isclose(dot_adj, dot_half, abs_tol=1e-12)
    # Verifica R_half = Pi R Pi^T
    r_adj = _rope_matrix(m, dk)
    r_half_mat = np.einsum("ij,jk,lk->il", pi_mat, r_adj, pi_mat)
    assert np.allclose(apply_half_split(q_half, m), np.einsum("ij,j->i", r_half_mat, q_half), atol=1e-12)
    print("[Exercício 3] Isomorfismo adjacente <-> half-split via Pi verificado.")


def test_ex_9_4() -> None:
    """Valida Exercício 4 (proof): homomorfismo SO(d_k), B(0)=M(M+1)/2 e frequência constante."""
    dk = 12
    m_pairs = dk // 2
    m, n = 7, -3
    r_m = _rope_matrix(m, dk)
    r_n = _rope_matrix(n, dk)
    r_mn = _rope_matrix(m + n, dk)
    r_neg = _rope_matrix(-m, dk)

    assert np.allclose(r_m @ r_n, r_mn, atol=1e-12)
    assert np.allclose(_rope_matrix(0, dk), np.eye(dk), atol=1e-12)
    assert np.allclose(r_m.T, r_neg, atol=1e-12)
    assert math.isclose(float(np.linalg.det(r_m)), 1.0, abs_tol=1e-12)

    # B(0) = M(M+1)/2 e colapso com frequência constante
    th0 = 0.5
    for delta in [0, 5, 17, 42]:
        s_const = np.cumsum(np.exp(1j * delta * np.full(m_pairs, th0)))
        b_const = float(np.sum(np.abs(s_const)))
        assert math.isclose(b_const, m_pairs * (m_pairs + 1) / 2.0, abs_tol=1e-12)
    print("[Exercício 4] Homomorfismo SO(d_k) e colapso sob frequência constante OK.")


def test_ex_9_5() -> None:
    """Valida Exercício 5 (interleaved): FLOPs RoPE no modelo-7B e não comutatividade na MLA."""
    d_mod, h_q, h_kv, d_head = 4096, 32, 8, 128
    rope_coords = (h_q + h_kv) * d_head
    rope_flops = 3 * rope_coords
    qkvo_flops = 2 * d_mod * (h_q * d_head + 2 * h_kv * d_head + h_q * d_head)
    frac = rope_flops / qkvo_flops

    assert rope_coords == 5120
    assert rope_flops == 15360
    assert qkvo_flops == 83_886_080
    assert math.isclose(frac, 1.831055e-4, rel_tol=1e-5)

    # Verifica numericamente que R_{Delta} não comuta com projeções arbitrárias W^Q, W^{UK}
    rng = np.random.default_rng(5)
    dk_small = 8
    w_q = rng.standard_normal((dk_small, dk_small))
    w_uk = rng.standard_normal((dk_small, dk_small))
    r_3 = _rope_matrix(3, dk_small)
    r_7 = _rope_matrix(7, dk_small)
    assert not np.allclose(w_q @ r_3 @ w_uk, w_q @ r_7 @ w_uk, atol=1e-2)
    print(f"[Exercício 5] RoPE FLOPs={rope_flops:,} / QKVO={qkvo_flops:,} ({frac*100:.4f}%) OK.")


def test_yaml_integrity_and_codewalks() -> None:
    """Valida integridade YAML, assets físicos, steps crescentes e codewalks executáveis."""
    book_root = Path(__file__).resolve().parent.parent
    cap_path = book_root / "chapters" / "cap09.yaml"
    data = yaml.safe_load(cap_path.read_text(encoding="utf-8"))
    assert data["id"] == "cap09"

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

    # Verifica existência física dos assets de animação e ordem crescente de time_s
    anim_checked = 0
    codewalk_count = 0
    for block in data["blocks"]:
        if block.get("type") == "animation" and block.get("engine") == "manim_video":
            assert (book_root / block["src"]).is_file(), f"Asset ausente: {block['src']}"
            assert (book_root / block["poster"]).is_file(), f"Poster ausente: {block['poster']}"
            times = [s["time_s"] for s in block["steps"]]
            assert times == [0.0, 4.5, 11.6], f"time_s inesperados: {times}"
            assert all(times[i] < times[i + 1] for i in range(len(times) - 1))
            anim_checked += 1
        elif block.get("type") == "codewalk" and block.get("executable") is True:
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
            codewalk_count += 1
    assert anim_checked == 1
    assert codewalk_count >= 1
    print(f"[YAML / Mídia / Codewalks] cap09.yaml íntegro, animação OK e {codewalk_count} codewalk(s) OK.")


if __name__ == "__main__":
    test_manim_animation_values()
    test_theorem_rope_and_abel()
    test_worked_example_rope()
    test_worked_example_yarn()
    test_ex_9_1()
    test_ex_9_2()
    test_ex_9_3()
    test_ex_9_4()
    test_ex_9_5()
    test_yaml_integrity_and_codewalks()
    print("OK: todas as verificações do Capítulo 09 passaram.")
