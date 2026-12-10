from __future__ import annotations

import json
import math
import os
import numpy as np
import torch


def _rot2(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _mm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiplicacao matricial exata sem falso RuntimeWarning do Accelerate no NumPy 2."""
    return np.einsum("ij,jk->ik", a, b)


def _mv(a: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Multiplicacao matriz-vetor exata sem falso RuntimeWarning do Accelerate no NumPy 2."""
    return np.einsum("ij,j->i", a, v)


def _rope1d_matrix(pos: float, dim: int, theta: float = 10000.0) -> np.ndarray:
    assert dim % 2 == 0
    R = np.zeros((dim, dim), dtype=np.float64)
    for j in range(dim // 2):
        omega = theta ** (-2.0 * j / dim)
        R[2 * j : 2 * j + 2, 2 * j : 2 * j + 2] = _rot2(pos * omega)
    return R


def _rope2d_matrix(
    y: float, x: float, d_k: int, theta: float = 10000.0
) -> np.ndarray:
    assert d_k % 4 == 0
    half = d_k // 2
    R = np.zeros((d_k, d_k), dtype=np.float64)
    R[:half, :half] = _rope1d_matrix(y, half, theta)
    R[half:, half:] = _rope1d_matrix(x, half, theta)
    return R


def _keys_bicubic(t: float, a: float = -0.5) -> float:
    x = abs(t)
    if x <= 1.0:
        return (a + 2.0) * (x**3) - (a + 3.0) * (x**2) + 1.0
    if x < 2.0:
        return a * (x**3) - 5.0 * a * (x**2) + 8.0 * a * x - 4.0 * a
    return 0.0


def _check_intervals_disjoint(
    label: str,
    expected: float,
    tol_exp: float,
    traps: list[tuple[float, float]],
) -> None:
    intervals: list[tuple[str, float, float]] = [
        ("expected", expected - tol_exp, expected + tol_exp)
    ]
    for idx, (val, tol) in enumerate(traps):
        intervals.append((f"trap[{idx}]={val}", val - tol, val + tol))
    for i in range(len(intervals)):
        name_i, lo_i, hi_i = intervals[i]
        for j in range(i + 1, len(intervals)):
            name_j, lo_j, hi_j = intervals[j]
            assert hi_i < lo_j or hi_j < lo_i, (
                f"{label}: sobreposicao entre {name_i} [{lo_i}, {hi_i}] e "
                f"{name_j} [{lo_j}, {hi_j}]"
            )


def verify_section_1_hook_and_bicubic() -> None:
    """Valida proporcoes da abertura, PE fatorada e limite exato da interpolacao bicubica."""
    # Fratura produtiva: tela 1920x1080 esmagada em 224x224
    assert abs((1920.0 / 224.0) - 8.5714285) < 1e-4
    assert abs((1080.0 / 224.0) - 4.8214285) < 1e-4

    # Nucleo cubico de Keys em inteiros: w(0) = 1, w(+-1) = w(+-2) = 0
    assert abs(_keys_bicubic(0.0) - 1.0) < 1e-12
    for k in (-2.0, -1.0, 1.0, 2.0):
        assert abs(_keys_bicubic(k)) < 1e-12

    # Limite G_1 == G_0 recupera a tabela posicional original sem distorcao
    rng = np.random.default_rng(11)
    G0, d_v = 6, 8
    E0 = rng.normal(size=(G0, G0, d_v))
    E1 = np.zeros_like(E0)
    for u in range(G0):
        ty = ((u + 0.5) / G0) * G0 - 0.5
        iy = math.floor(ty)
        dy = ty - iy
        for v in range(G0):
            tx = ((v + 0.5) / G0) * G0 - 0.5
            ix = math.floor(tx)
            dx = tx - ix
            acc = np.zeros(d_v, dtype=np.float64)
            for a in range(-1, 3):
                wy = _keys_bicubic(dy - a)
                if wy == 0.0:
                    continue
                yy = min(max(iy + a, 0), G0 - 1)
                for b in range(-1, 3):
                    wx = _keys_bicubic(dx - b)
                    if wx == 0.0:
                        continue
                    xx = min(max(ix + b, 0), G0 - 1)
                    acc += wy * wx * E0[yy, xx]
            E1[u, v] = acc
    assert np.allclose(E1, E0, atol=1e-12)

    # Prisma-8B (P = 14): 224x224 -> 448x448
    n_224 = (224 // 14) ** 2
    n_448 = (448 // 14) ** 2
    assert n_224 == 256
    assert n_448 == 1024
    assert (n_448 / n_224) == 4.0
    assert ((n_448**2) / (n_224**2)) == 16.0


def verify_section_2_dynamic_resolution_and_chart() -> None:
    """Valida AnyRes, NaViT, tabela comparativa, lab e todas as series de cap02-chart-resolucao."""
    P = 14
    S = 336
    tile_patches = (S // P) ** 2
    assert tile_patches == 576

    # Caso imediato Eq. (2.2): grade 2x2 + 1 miniatura
    anyres_2x2_raw = (2 * 2 + 1) * tile_patches
    anyres_2x2_merged = anyres_2x2_raw // 4
    assert anyres_2x2_raw == 2880
    assert anyres_2x2_merged == 720

    # Caso imediato Eq. (2.3): foto 672x448 (multiplos exatos de 2P = 28)
    align = 2 * P
    assert 672 % align == 0 and 448 % align == 0
    navit_foto_raw = (672 // P) * (448 // P)
    navit_foto_merged = navit_foto_raw // 4
    assert navit_foto_raw == 1536
    assert navit_foto_merged == 384

    # Razao de troca de P=14 para P=16 citada apos o laboratorio
    assert abs(((14.0 / 16.0) ** 2) - 0.765625) < 1e-9

    # Series do grafico cap02-chart-resolucao (224..2048 px, quadrado, arredondado a 2P = 28)
    sides = [224, 336, 448, 672, 1024, 1536, 2048]
    expected_raw = [256, 576, 1024, 2304, 5476, 12100, 21316]
    expected_merged = [64, 144, 256, 576, 1369, 3025, 5329]
    expected_fixed = [576] * len(sides)

    computed_raw: list[int] = []
    computed_merged: list[int] = []
    for side in sides:
        s_nat = max(align, round(side / align) * align)
        n_raw = (s_nat // P) ** 2
        assert n_raw % 4 == 0
        computed_raw.append(n_raw)
        computed_merged.append(n_raw // 4)

    assert computed_raw == expected_raw
    assert computed_merged == expected_merged
    assert expected_merged[3] == expected_fixed[3] == 576  # cruzamento em 672 px
    assert all(v > 0 for v in computed_raw + computed_merged + expected_fixed)

    # Folga generosa no eixo Y log (>= 3x o pico maximo)
    y_max_chart = 100000
    peak = max(computed_raw)
    assert peak == 21316
    assert y_max_chart >= 3 * peak


def verify_section_3_rope2d_and_mrope() -> None:
    """Valida Teorema 2.1 (ortogonalidade e invariancia 2D) e reducao M-RoPE -> RoPE 1D."""
    rng = np.random.default_rng(2026)
    d_k = 32
    q = rng.normal(size=(d_k,))
    k = rng.normal(size=(d_k,))

    y1, x1 = 3, 5
    y2, x2 = 8, 2
    sy, sx = 17, 29

    R1 = _rope2d_matrix(y1, x1, d_k)
    R2 = _rope2d_matrix(y2, x2, d_k)
    R_rel = _rope2d_matrix(y2 - y1, x2 - x1, d_k)

    # Ortogonalidade e preservacao de norma
    assert np.allclose(_mm(R1.T, R1), np.eye(d_k), atol=1e-12)
    assert abs(np.linalg.norm(_mv(R1, q)) - np.linalg.norm(q)) < 1e-12

    # Identidade relativa R1^T R2 = R_{(y2-y1, x2-x1)}
    assert np.allclose(_mm(R1.T, R2), R_rel, atol=1e-12)

    score_orig = float(np.dot(_mv(R1, q), _mv(R2, k)))
    score_rel = float(np.dot(q, _mv(R_rel, k)))
    score_shift = float(
        np.dot(
            _mv(_rope2d_matrix(y1 + sy, x1 + sx, d_k), q),
            _mv(_rope2d_matrix(y2 + sy, x2 + sx, d_k), k),
        )
    )
    assert abs(score_orig - score_rel) < 1e-12
    assert abs(score_orig - score_shift) < 1e-12

    # Origem (0, 0) e identidade
    assert np.allclose(_rope2d_matrix(0, 0, d_k), np.eye(d_k), atol=1e-12)

    # M-RoPE 3D com t = y = x = m reduz-se a rotacao 1D por blocos de frequencia
    m_pos = 13
    d_part = 8  # 3 blocos de 8 -> d_k = 24
    R_mrope = np.zeros((3 * d_part, 3 * d_part), dtype=np.float64)
    for b in range(3):
        R_mrope[b * d_part : (b + 1) * d_part, b * d_part : (b + 1) * d_part] = (
            _rope1d_matrix(m_pos, d_part)
        )
    assert np.allclose(_mm(R_mrope.T, R_mrope), np.eye(3 * d_part), atol=1e-12)

    # Checkpoint cap02-chk-rope2d-eixo-nulo: Delta_x = 0 -> bloco x e I_16
    R_chk_rel = _rope2d_matrix(6 - 4, 10 - 10, 32)
    assert np.allclose(R_chk_rel[16:, 16:], np.eye(16), atol=1e-12)


def verify_worked_example() -> None:
    """Valida Exemplo 2.1 (cap02-we-rope2d-4d) em R^4 nas coordenadas (2,1), (3,3) e (6,6), (7,8)."""
    d_k = 4
    q = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    k = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float64)

    assert abs(np.linalg.norm(q) - math.sqrt(2.0)) < 1e-12
    assert abs(np.linalg.norm(k) - math.sqrt(2.0)) < 1e-12

    q_rot = _rope2d_matrix(2, 1, d_k) @ q
    k_rot = _rope2d_matrix(3, 3, d_k) @ k
    assert np.allclose(
        q_rot, [math.cos(2), math.sin(2), math.cos(1), math.sin(1)], atol=1e-12
    )
    assert np.allclose(
        k_rot, [-math.sin(3), math.cos(3), math.cos(3), math.sin(3)], atol=1e-12
    )

    dot_y = float(q_rot[:2] @ k_rot[:2])
    dot_x = float(q_rot[2:] @ k_rot[2:])
    total = dot_y + dot_x
    assert abs(dot_y - (-math.sin(1.0))) < 1e-12
    assert abs(dot_x - math.cos(2.0)) < 1e-12
    assert abs(dot_y - (-0.8414709848)) < 1e-6
    assert abs(dot_x - (-0.4161468365)) < 1e-6
    assert abs(total - (-1.2576178213)) < 1e-6

    # Translacao (s_y, s_x) = (4, 5) -> (6, 6) e (7, 8)
    q_sh = _rope2d_matrix(6, 6, d_k) @ q
    k_sh = _rope2d_matrix(7, 8, d_k) @ k
    total_sh = float(q_sh @ k_sh)
    total_rel = float(q @ (_rope2d_matrix(1, 2, d_k) @ k))
    assert abs(total_sh - total) < 1e-12
    assert abs(total_rel - total) < 1e-12


def verify_codewalk_logic() -> None:
    """Executa e valida a logica do codewalk cap02-code-rope2d-grid em PyTorch."""
    torch.manual_seed(7)

    def grid_token_budgets(
        height: int, width: int, patch_size: int = 14, tile_size: int = 336
    ) -> dict[str, int]:
        rows = max(1, round(height / tile_size))
        cols = max(1, round(width / tile_size))
        anyres_raw = (rows * cols + 1) * (tile_size // patch_size) ** 2

        align = 2 * patch_size
        h_nat = max(align, round(height / align) * align)
        w_nat = max(align, round(width / align) * align)
        navit_raw = (h_nat // patch_size) * (w_nat // patch_size)
        return {
            "anyres_merged": anyres_raw // 4,
            "navit_merged": navit_raw // 4,
        }

    def precompute_rope2d(
        grid_h: int,
        grid_w: int,
        head_dim: int,
        theta: float = 10000.0,
        shift_y: int = 0,
        shift_x: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert head_dim % 4 == 0
        half = head_dim // 2
        pair_idx = torch.arange(0, half, 2, dtype=torch.float64)
        inv_freq = 1.0 / (theta ** (pair_idx / half))

        ys = torch.arange(grid_h, dtype=torch.float64) + shift_y
        xs = torch.arange(grid_w, dtype=torch.float64) + shift_x
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        ang_y = torch.outer(gy.reshape(-1), inv_freq)
        ang_x = torch.outer(gx.reshape(-1), inv_freq)
        angles = torch.cat((ang_y, ang_x), dim=-1)
        return angles.cos()[None, None, :, :], angles.sin()[None, None, :, :]

    def apply_rope2d(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x_even, x_odd = x[..., 0::2], x[..., 1::2]
        rot_even = x_even * cos - x_odd * sin
        rot_odd = x_even * sin + x_odd * cos
        return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)

    budgets = grid_token_budgets(448, 672, patch_size=14)
    assert budgets == {"anyres_merged": 432, "navit_merged": 384}

    B, h, gh, gw, d_k = 1, 4, 4, 6, 32
    N_v = gh * gw
    q = torch.randn(B, h, N_v, d_k, dtype=torch.float64)
    k = torch.randn(B, h, N_v, d_k, dtype=torch.float64)

    cos0, sin0 = precompute_rope2d(gh, gw, d_k)
    cos1, sin1 = precompute_rope2d(gh, gw, d_k, shift_y=7, shift_x=11)
    q0, k0 = apply_rope2d(q, cos0, sin0), apply_rope2d(k, cos0, sin0)
    q1, k1 = apply_rope2d(q, cos1, sin1), apply_rope2d(k, cos1, sin1)

    s0 = (q0 @ k0.transpose(-2, -1)) / (d_k**0.5)
    s1 = (q1 @ k1.transpose(-2, -1)) / (d_k**0.5)
    assert torch.allclose(s0, s1, atol=1e-12)
    assert torch.allclose(q0.norm(dim=-1), q.norm(dim=-1), atol=1e-12)
    assert torch.allclose(k0.norm(dim=-1), k.norm(dim=-1), atol=1e-12)

    # Equivalencia exata entre apply_rope2d em PyTorch e _rope2d_matrix em NumPy
    q_pt_0 = q0[0, 0, 1 * gw + 2].numpy()
    q_np_0 = _mv(_rope2d_matrix(1, 2, d_k), q[0, 0, 1 * gw + 2].numpy())
    assert np.allclose(q_pt_0, q_np_0, atol=1e-12)


def verify_ex_01() -> float:
    """Valida Exercicio 1: Documento A4 (1024x1440) em AnyRes 4x3 vs. NaViT (P=14, 2x2)."""
    P, S = 14, 336
    # (a) AnyRes 4x3 + 1 miniatura
    r, c = 4, 3
    anyres_raw = (r * c + 1) * (S // P) ** 2
    anyres_merged = anyres_raw // 4
    assert anyres_raw == 7488
    assert anyres_merged == 1872

    # (b) NaViT arredondado a 2P = 28
    align = 2 * P
    h_nat = round(1440 / align) * align  # 51 * 28 = 1428
    w_nat = round(1024 / align) * align  # 37 * 28 = 1036
    assert h_nat == 1428 and w_nat == 1036
    navit_raw = (h_nat // P) * (w_nat // P)  # 102 * 74 = 7548
    navit_merged = navit_raw // 4  # 51 * 37 = 1887
    assert navit_raw == 7548
    assert navit_merged == 1887
    assert abs(navit_merged - anyres_merged) == 15

    # Traps e disjuncoes
    trap_no_thumb = (r * c) * (S // P) ** 2 // 4  # 1728
    trap_no_merge = anyres_raw  # 7488
    trap_div2 = anyres_raw // 2  # 3744
    assert trap_no_thumb == 1728
    assert trap_no_merge == 7488
    assert trap_div2 == 3744
    _check_intervals_disjoint(
        "cap02-ex-01",
        float(anyres_merged),
        0.5,
        [(float(trap_no_thumb), 0.5), (float(trap_no_merge), 0.5), (float(trap_div2), 0.5)],
    )
    return float(anyres_merged)


def verify_ex_02() -> None:
    """Valida Exercicio 2: cadeia de variacao no RoPE-2D (translacao, troca de eixos, direcao)."""
    w0 = math.pi / 4.0
    q = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    k = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float64)

    def score_2d(y1: int, x1: int, y2: int, x2: int) -> float:
        R1 = np.zeros((4, 4), dtype=np.float64)
        R2 = np.zeros((4, 4), dtype=np.float64)
        R1[:2, :2], R1[2:, 2:] = _rot2(y1 * w0), _rot2(x1 * w0)
        R2[:2, :2], R2[2:, 2:] = _rot2(y2 * w0), _rot2(x2 * w0)
        return float((R1 @ q) @ (R2 @ k))

    # (a) (1,2) -> (2,4): dy=1, dx=2
    s_a = score_2d(1, 2, 2, 4)
    assert abs(s_a - (-math.sqrt(2.0) / 2.0)) < 1e-12

    # (b) (11,9) -> (12,11): mesma diferenca
    s_b = score_2d(11, 9, 12, 11)
    assert abs(s_b - s_a) < 1e-12

    # (c) dy=2, dx=1
    s_c = score_2d(1, 2, 3, 3)
    assert abs(s_c - (-1.0 + math.sqrt(2.0) / 2.0)) < 1e-12
    assert abs(s_c - s_a) > 0.1

    # (d) dy=-1, dx=2
    s_d = score_2d(2, 2, 1, 4)
    assert abs(s_d - (math.sqrt(2.0) / 2.0)) < 1e-12

    # Sanity check em (0, 0)
    assert abs(score_2d(5, 5, 5, 5) - float(q @ k)) < 1e-12


def verify_ex_03() -> float:
    """Valida Exercicio 3: economia quadratica do packing bloco-diagonal (448x448 + 896x896)."""
    P = 14
    n_a = (448 // P) ** 2  # 1024
    n_b = (896 // P) ** 2  # 4096
    assert n_a == 1024 and n_b == 4096

    # (a) Desperdicio linear de padding
    pad_tokens = n_b - n_a  # 3072
    total_padded_tokens = 2 * n_b  # 8192
    linear_pad_pct = 100.0 * pad_tokens / total_padded_tokens
    assert abs(linear_pad_pct - 37.5) < 1e-12

    # (b) Economia quadratica de pares de atencao
    pairs_padded = 2 * (n_b**2)  # 33_554_432
    pairs_packed = (n_a**2) + (n_b**2)  # 17_825_792
    assert pairs_padded == 33_554_432
    assert pairs_packed == 17_825_792
    saved_pct = 100.0 * (1.0 - pairs_packed / pairs_padded)  # 46.875%
    kept_pct = 100.0 * (pairs_packed / pairs_padded)  # 53.125%
    ratio_trap = 100.0 * (1.0 - n_a / n_b)  # 75.0%
    assert abs(saved_pct - 46.875) < 1e-12
    assert abs(kept_pct - 53.125) < 1e-12
    assert abs(ratio_trap - 75.0) < 1e-12

    _check_intervals_disjoint(
        "cap02-ex-03",
        saved_pct,
        0.05,
        [(linear_pad_pct, 0.05), (kept_pct, 0.05), (ratio_trap, 0.05)],
    )
    return float(saved_pct)


def verify_ex_04() -> None:
    """Valida Exercicio 4 (claim_eval): separabilidade de PE aditiva e colapso de rotacoes sobrepostas."""
    # (a) Diferenca mista em PE fatorada aditiva e sempre zero, enquanto indicador diagonal da 2
    rng = np.random.default_rng(99)
    d_v = 16
    e_row = rng.normal(size=(2, d_v))
    e_col = rng.normal(size=(2, d_v))
    u = rng.normal(size=(d_v,))

    def f(y: int, x: int) -> float:
        return float((e_row[y] + e_col[x]) @ u)

    mixed_diff = f(0, 0) - f(0, 1) - f(1, 0) + f(1, 1)
    assert abs(mixed_diff) < 1e-12

    g = np.eye(2)
    mixed_diag = g[0, 0] - g[0, 1] - g[1, 0] + g[1, 1]
    assert abs(mixed_diag - 2.0) < 1e-12

    # (b) Rotacoes sobrepostas R_y R_x = R_{y+x} colapsam (+1, -1) com (0, 0)
    d_k = 8
    q = rng.normal(size=(d_k,))
    k = rng.normal(size=(d_k,))
    R_00 = _rope1d_matrix(0, d_k) @ _rope1d_matrix(0, d_k)
    R_1m1 = _rope1d_matrix(1, d_k) @ _rope1d_matrix(-1, d_k)
    assert np.allclose(R_1m1, _rope1d_matrix(0, d_k), atol=1e-12)
    assert abs(float((R_00 @ q) @ (R_1m1 @ k)) - float((R_00 @ q) @ (R_00 @ k))) < 1e-12

    # E tambem confundem (1, 0) com (0, 1)
    R_10 = _rope1d_matrix(1, d_k) @ _rope1d_matrix(0, d_k)
    R_01 = _rope1d_matrix(0, d_k) @ _rope1d_matrix(1, d_k)
    assert np.allclose(R_10, R_01, atol=1e-12)


def verify_ex_05() -> None:
    """Valida Exercicio 5 (interleaved cap01+cap02): FLOPs no Prisma-8B para tela 1920x1080."""
    d_v, L_v, P, C = 1152, 27, 14, 3
    align = 2 * P  # 28

    # (a) Arredondamento nativo de 1920x1080 e FLOPs de patchificacao
    h_nat = round(1080 / align) * align  # 39 * 28 = 1092
    w_nat = round(1920 / align) * align  # 69 * 28 = 1932
    assert h_nat == 1092 and w_nat == 1932
    n_v = (h_nat // P) * (w_nat // P)  # 78 * 138 = 10764
    assert n_v == 10764
    assert n_v // 4 == 2691

    flops_patch = 2 * n_v * C * (P**2) * d_v
    gflops_patch = flops_patch / 1e9
    assert abs(gflops_patch - 14.582550528) < 1e-6

    # (b) FLOPs de atencao QK^T + PV (4 * L_v * N^2 * d_v)
    n_tile = (336 // P) ** 2  # 576
    views_anyres = 4 * 6 + 1  # 25
    assert views_anyres * n_tile == 14400
    flops_anyres = views_anyres * 4 * L_v * (n_tile**2) * d_v
    flops_navit = 4 * L_v * (n_v**2) * d_v
    tflops_anyres = flops_anyres / 1e12
    tflops_navit = flops_navit / 1e12
    ratio = flops_navit / flops_anyres
    assert abs(tflops_anyres - 1.0319560704) < 1e-6
    assert abs(tflops_navit - 14.415297601536) < 1e-6
    assert abs(ratio - (n_v**2) / (views_anyres * (n_tile**2))) < 1e-12
    assert abs(ratio - 13.96890625) < 1e-6


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap02.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return
    parsed = json.loads(raw)
    checked = 0
    if isinstance(parsed, dict):
        for bid, entry in parsed.items():
            if bid in computed_by_block_id:
                expected = float(entry["expected"])
                got = computed_by_block_id[bid]
                tol = max(1e-9, float(entry.get("tol_abs") or 0.0) * 0.1)
                assert abs(got - expected) <= tol, f"{bid}: expected {expected}, got {got}"
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                got = computed_by_block_id[bid]
                tol = max(1e-9, float(item.get("tol_abs") or 0.0) * 0.1)
                assert abs(got - expected) <= tol, f"{bid}: expected {expected}, got {got}"
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_section_1_hook_and_bicubic()
    verify_section_2_dynamic_resolution_and_chart()
    verify_section_3_rope2d_and_mrope()
    verify_worked_example()
    verify_codewalk_logic()
    ex01_val = verify_ex_01()
    verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    validate_env_numeric_checks(
        {
            "cap02-ex-01": ex01_val,
            "cap02-ex-03": ex03_val,
        }
    )
    print("cap02_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
