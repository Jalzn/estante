from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_TILE_SIZE = 336
BASE_REF_TOKENS = 576
MAX_ANYRES_HIGH_RES_TILES = 9
PRISMA_8B_KV_BYTES_PER_TOKEN = 2 * 32 * 8 * 128 * 2  # 131.072 B = 128 KiB
PRISMA_8B_KV_MIB_PER_TOKEN = PRISMA_8B_KV_BYTES_PER_TOKEN / (1024 * 1024)  # 0.125 MiB


def js_round(x: float) -> int:
    """Espelha Math.round(x) do JavaScript para x >= 0 (meia unidade arredonda para cima)."""
    return int(math.floor(x + 0.5))


def ratio_distortion(a: float, b: float) -> float:
    if a <= 0.0 or b <= 0.0:
        return 1.0
    return max(a / b, b / a)


def select_anyres_grid(width: int, height: int) -> tuple[int, int]:
    """Espelho exato de selectAnyResGrid em patch-resolution-lab.tsx."""
    raw_cols = max(1, min(4, js_round(width / BASE_TILE_SIZE)))
    raw_rows = max(1, min(4, js_round(height / BASE_TILE_SIZE)))
    if raw_cols * raw_rows <= MAX_ANYRES_HIGH_RES_TILES:
        return raw_cols, raw_rows

    target_aspect = width / height
    best_cols, best_rows = 1, 1
    best_dist = float("inf")
    best_area = 0
    for c in range(1, raw_cols + 1):
        for r in range(1, raw_rows + 1):
            area = c * r
            if area > MAX_ANYRES_HIGH_RES_TILES:
                continue
            dist = ratio_distortion(target_aspect, c / r)
            is_better = dist < best_dist - 1e-6
            is_tie_more_area = abs(dist - best_dist) <= 1e-6 and area > best_area
            if is_better or is_tie_more_area:
                best_dist = dist
                best_area = area
                best_cols = c
                best_rows = r
    return best_cols, best_rows


@dataclass(frozen=True)
class PatchBudget:
    width: int
    height: int
    patch_size: int
    mode: str
    merge2x2: bool
    effective_width: int
    effective_height: int
    tile_cols: int
    tile_rows: int
    tiles: int
    grid_w: int
    grid_h: int
    raw_patches: int
    tokens_after_connector: int
    aspect_distortion: float
    pixel_reduction_factor: float
    relative_attention_cost: float
    kv_cache_mib: float


def compute_patch_budget(
    width: int,
    height: int,
    patch_size: int = 14,
    mode: str = "anyres",
    merge2x2: bool = True,
) -> PatchBudget:
    """Espelho exato de computePatchBudget em patch-resolution-lab.tsx."""
    w = max(224, min(2048, width))
    h = max(224, min(2048, height))
    p = 16 if patch_size == 16 else 14
    patches_per_tile_side = BASE_TILE_SIZE // p
    input_aspect = w / h

    if mode == "resize":
        eff_w = BASE_TILE_SIZE
        eff_h = BASE_TILE_SIZE
        tile_cols, tile_rows, tiles = 1, 1, 1
        grid_w = patches_per_tile_side
        grid_h = patches_per_tile_side
        raw_patches = grid_w * grid_h
        aspect_dist = ratio_distortion(input_aspect, 1.0)
    elif mode == "anyres":
        tile_cols, tile_rows = select_anyres_grid(w, h)
        tiles = tile_cols * tile_rows + 1
        eff_w = tile_cols * BASE_TILE_SIZE
        eff_h = tile_rows * BASE_TILE_SIZE
        grid_w = tile_cols * patches_per_tile_side
        grid_h = tile_rows * patches_per_tile_side
        raw_patches = tiles * patches_per_tile_side * patches_per_tile_side
        aspect_dist = ratio_distortion(input_aspect, eff_w / eff_h)
    else:
        unit = 2 * p
        eff_w = max(unit, js_round(w / unit) * unit)
        eff_h = max(unit, js_round(h / unit) * unit)
        tile_cols, tile_rows, tiles = 1, 1, 1
        grid_w = eff_w // p
        grid_h = eff_h // p
        raw_patches = grid_w * grid_h
        aspect_dist = 1.0

    pixel_red = (w * h) / (eff_w * eff_h)
    tokens_after = math.ceil(raw_patches / 4) if merge2x2 else raw_patches
    rel_attn = (tokens_after / BASE_REF_TOKENS) ** 2
    kv_mib = tokens_after * PRISMA_8B_KV_MIB_PER_TOKEN

    return PatchBudget(
        width=w,
        height=h,
        patch_size=p,
        mode=mode,
        merge2x2=merge2x2,
        effective_width=eff_w,
        effective_height=eff_h,
        tile_cols=tile_cols,
        tile_rows=tile_rows,
        tiles=tiles,
        grid_w=grid_w,
        grid_h=grid_h,
        raw_patches=raw_patches,
        tokens_after_connector=tokens_after,
        aspect_distortion=aspect_dist,
        pixel_reduction_factor=pixel_red,
        relative_attention_cost=rel_attn,
        kv_cache_mib=kv_mib,
    )


def vit_block_flops(n_tokens: int, d_v: int, d_ff: int) -> int:
    """FLOPs de um bloco ViT pela Equacao (1.5): N*(8*d_v^2 + 4*d_v*d_ff) + 4*N^2*d_v."""
    linear = n_tokens * (8 * d_v * d_v + 4 * d_v * d_ff)
    attn = 4 * n_tokens * n_tokens * d_v
    return linear + attn


def delta_reg_pct(n0: int, r_reg: int, d_v: int) -> float:
    """Sobrecusto relativo percentual de register tokens pela Equacao (3.4) (d_ff = 4*d_v)."""
    frac = (r_reg / n0) * ((6 * d_v + 2 * n0 + r_reg) / (6 * d_v + n0))
    return 100.0 * frac


def _assert_disjoint_intervals(
    block_id: str,
    expected: float,
    tol_abs: float,
    traps: Sequence[tuple[float, float]],
) -> None:
    """Garante que [expected - tol, expected + tol] e todos os traps sao estritamente disjuntos."""
    intervals: list[tuple[str, float, float]] = [
        ("expected", expected - tol_abs, expected + tol_abs)
    ]
    for idx, (val, t_tol) in enumerate(traps):
        intervals.append((f"trap[{idx}]={val}", val - t_tol, val + t_tol))

    for i in range(len(intervals)):
        name_a, lo_a, hi_a = intervals[i]
        for j in range(i + 1, len(intervals)):
            name_b, lo_b, hi_b = intervals[j]
            overlaps = not (hi_a < lo_b or hi_b < lo_a)
            assert not overlaps, (
                f"{block_id}: intervalos sobrepostos entre {name_a} "
                f"[{lo_a}, {hi_a}] e {name_b} [{lo_b}, {hi_b}]"
            )


def verify_ex_01() -> float:
    """Ex 1: Foto padrao (672x448) AnyRes vs Nativa no patch-resolution-lab."""
    anyres = compute_patch_budget(672, 448, patch_size=14, mode="anyres", merge2x2=True)
    native = compute_patch_budget(672, 448, patch_size=14, mode="native", merge2x2=True)

    assert (anyres.tile_cols, anyres.tile_rows, anyres.tiles) == (2, 1, 3)
    assert anyres.raw_patches == 1728
    assert anyres.tokens_after_connector == 432
    assert math.isclose(anyres.kv_cache_mib, 54.0, abs_tol=1e-12)
    assert math.isclose(anyres.relative_attention_cost, 0.5625, abs_tol=1e-12)

    assert (native.grid_w, native.grid_h) == (48, 32)
    assert native.raw_patches == 1536
    assert native.tokens_after_connector == 384
    assert math.isclose(native.kv_cache_mib, 48.0, abs_tol=1e-12)
    assert math.isclose(native.relative_attention_cost, (384 / 576) ** 2, abs_tol=1e-12)

    # Traps para expected = 432 tokens
    trap_no_thumb = 2 * 576 // 4  # 288
    trap_raw = 3 * 576  # 1728
    trap_native = native.tokens_after_connector  # 384
    trap_div2 = 3 * 576 // 2  # 864
    trap_ceil_row = (2 * 2 + 1) * 576 // 4  # 720
    assert (trap_no_thumb, trap_raw, trap_native, trap_div2, trap_ceil_row) == (
        288,
        1728,
        384,
        864,
        720,
    )

    _assert_disjoint_intervals(
        "pratica-parte-01-ex-01",
        expected=432.0,
        tol_abs=0.5,
        traps=[(288.0, 0.5), (1728.0, 0.5), (384.0, 0.5), (864.0, 0.5), (720.0, 0.5)],
    )
    return float(anyres.tokens_after_connector)


def verify_ex_02() -> float:
    """Ex 2: Cadeia de variacao no Documento A4 (1024x1440) com teto de 9 tiles."""
    resize = compute_patch_budget(1024, 1440, patch_size=14, mode="resize", merge2x2=True)
    anyres_m = compute_patch_budget(1024, 1440, patch_size=14, mode="anyres", merge2x2=True)
    anyres_raw = compute_patch_budget(1024, 1440, patch_size=14, mode="anyres", merge2x2=False)
    native_m = compute_patch_budget(1024, 1440, patch_size=14, mode="native", merge2x2=True)

    # (a) Fixo 336x336
    assert resize.raw_patches == 576
    assert resize.tokens_after_connector == 144
    assert math.isclose(resize.kv_cache_mib, 18.0, abs_tol=1e-12)
    assert math.isclose(resize.pixel_reduction_factor, 1474560 / 112896, rel_tol=1e-12)
    assert math.isclose(resize.aspect_distortion, 1440 / 1024, rel_tol=1e-12)

    # (b) AnyRes com teto <= 9 recortes: grade 2x3 + 1 miniatura = 7 tiles
    assert (anyres_m.tile_cols, anyres_m.tile_rows, anyres_m.tiles) == (2, 3, 7)
    assert anyres_m.raw_patches == 4032
    assert anyres_m.tokens_after_connector == 1008
    assert math.isclose(anyres_m.kv_cache_mib, 126.0, abs_tol=1e-12)
    assert math.isclose(anyres_m.aspect_distortion, 16.0 / 15.0, rel_tol=1e-12)

    # (c) Fusao desativada (1:1)
    assert anyres_raw.tokens_after_connector == 4032
    assert math.isclose(anyres_raw.kv_cache_mib, 504.0, abs_tol=1e-12)
    assert math.isclose(
        anyres_raw.relative_attention_cost / anyres_m.relative_attention_cost,
        16.0,
        rel_tol=1e-12,
    )

    # (d) Resolucao nativa com fusao 2x2
    assert (native_m.effective_width, native_m.effective_height) == (1036, 1428)
    assert (native_m.grid_w, native_m.grid_h) == (74, 102)
    assert native_m.raw_patches == 7548
    assert native_m.tokens_after_connector == 1887
    assert math.isclose(native_m.kv_cache_mib, 235.875, abs_tol=1e-12)

    # Traps para expected = 126.0 MiB
    trap_no_thumb = 6 * 144 * PRISMA_8B_KV_MIB_PER_TOKEN  # 108.0
    trap_no_merge = anyres_raw.kv_cache_mib  # 504.0
    trap_no_cap = (3 * 4 + 1) * 144 * PRISMA_8B_KV_MIB_PER_TOKEN  # 234.0
    trap_native = native_m.kv_cache_mib  # 235.875
    trap_3x3 = (3 * 3 + 1) * 144 * PRISMA_8B_KV_MIB_PER_TOKEN  # 180.0
    assert math.isclose(trap_no_thumb, 108.0, abs_tol=1e-12)
    assert math.isclose(trap_no_merge, 504.0, abs_tol=1e-12)
    assert math.isclose(trap_no_cap, 234.0, abs_tol=1e-12)
    assert math.isclose(trap_native, 235.875, abs_tol=1e-12)
    assert math.isclose(trap_3x3, 180.0, abs_tol=1e-12)

    _assert_disjoint_intervals(
        "pratica-parte-01-ex-02",
        expected=126.0,
        tol_abs=0.05,
        traps=[(108.0, 0.05), (504.0, 0.05), (234.0, 0.05), (235.875, 0.05), (180.0, 0.05)],
    )
    return anyres_m.kv_cache_mib


def verify_ex_03() -> float:
    """Ex 3: FLOPs do codificador MAE (m=0.75) no SigLIP-SO400M (448x448, P=14, L_v=27)."""
    H, W, C, P = 448, 448, 3, 14
    d_v, d_ff, L_v = 1152, 4304, 27
    n_v = (H // P) * (W // P)
    n_vis = n_v // 4
    assert n_v == 1024 and n_vis == 256

    flops_patch_vis = 2 * n_vis * (P * P * C) * d_v
    flops_patch_full = 2 * H * W * C * d_v
    assert flops_patch_vis == 346_816_512
    assert flops_patch_full == 4 * flops_patch_vis

    block_vis = vit_block_flops(n_vis, d_v, d_ff)
    block_full = vit_block_flops(n_v, d_v, d_ff)
    assert block_vis == 8_097_103_872
    assert block_full == 36_012_294_144

    speedup_block = block_full / block_vis
    assert math.isclose(speedup_block, 4.0 * 159.0 / 143.0, rel_tol=1e-12)
    assert math.isclose(round(speedup_block, 4), 4.4476, abs_tol=1e-12)

    total_vis_gflops = (flops_patch_vis + L_v * block_vis) / 1e9
    total_full_gflops = (flops_patch_full + L_v * block_full) / 1e9
    total_vis_rounded = round(total_vis_gflops, 2)
    assert math.isclose(total_vis_rounded, 218.97, abs_tol=1e-12)
    assert math.isclose(round(total_full_gflops, 2), 973.72, abs_tol=1e-12)

    # Traps para 218.97 GFLOPs
    trap_4dv = round((flops_patch_vis + L_v * vit_block_flops(n_vis, d_v, 4 * d_v)) / 1e9, 2)
    trap_gmacs = round(total_vis_gflops / 2.0, 2)
    trap_one_block = round((flops_patch_vis + block_vis) / 1e9, 2)
    trap_full = round(total_full_gflops, 2)
    trap_no_patch = round((L_v * block_vis) / 1e9, 2)
    trap_full_patch = round((flops_patch_full + L_v * block_vis) / 1e9, 2)
    assert (
        trap_4dv,
        trap_gmacs,
        trap_one_block,
        trap_full,
        trap_no_patch,
        trap_full_patch,
    ) == (228.65, 109.48, 8.44, 973.72, 218.62, 220.01)

    _assert_disjoint_intervals(
        "pratica-parte-01-ex-03",
        expected=218.97,
        tol_abs=0.1,
        traps=[
            (228.65, 0.1),
            (109.48, 0.1),
            (8.44, 0.1),
            (973.72, 0.5),
            (218.62, 0.05),
            (220.01, 0.1),
        ],
    )
    return total_vis_rounded


def verify_ex_04() -> None:
    """Ex 4: Padding minimo em 300x400 (P=16, d_v=384), PE fatorada 2D e equivalencia Conv2d."""
    H, W, C, P, d_v = 300, 400, 3, 16, 384
    p_h = (P - (H % P)) % P
    p_w = (P - (W % P)) % P
    assert (p_h, p_w) == (4, 0)
    H_pad, W_pad = H + p_h, W + p_w
    gh, gw = H_pad // P, W_pad // P
    n_v = gh * gw
    assert (H_pad, W_pad) == (304, 400)
    assert (gh, gw, n_v) == (19, 25, 475)

    # Contagem de parametros posicionais
    pe_1d = n_v * d_v
    pe_2d_add = (gh + gw) * d_v
    pe_2d_cat = (gh + gw) * (d_v // 2)
    assert pe_1d == 182_400
    assert pe_2d_add == 16_896
    assert pe_2d_cat == 8_448
    assert math.isclose(pe_1d / pe_2d_add, 475.0 / 44.0, rel_tol=1e-12)
    assert pe_2d_add == 2 * pe_2d_cat

    # Verificacao PyTorch de equivalencia Conv2d vs F.unfold + F.linear apos padding
    torch.manual_seed(11)
    x = torch.randn(2, C, H, W)
    x_pad = F.pad(x, (0, p_w, 0, p_h))  # (left, right, top, bottom)
    assert tuple(x_pad.shape) == (2, 3, 304, 400)
    conv = nn.Conv2d(C, d_v, kernel_size=P, stride=P)
    with torch.no_grad():
        y_conv = conv(x_pad).flatten(2).transpose(1, 2)
        patches = F.unfold(x_pad, kernel_size=P, stride=P).transpose(1, 2)
        y_lin = F.linear(patches, conv.weight.flatten(1), conv.bias)
    assert tuple(y_conv.shape) == (2, 475, 384)
    assert torch.allclose(y_conv, y_lin, atol=1e-5, rtol=1e-5)


def verify_ex_05() -> None:
    """Ex 5: claim_eval comparando (448x448, P=16) vs (224x224, P=8) com C=3, d_v=768, L_v=12."""
    C, d_v, d_ff, L_v = 3, 768, 3072, 12
    # Config A: 448x448, P=16
    n_a = (448 // 16) * (448 // 16)
    params_patch_a = d_v * (16 * 16 * C + 1)
    flops_patch_a = 2 * 448 * 448 * C * d_v
    flops_blocks_a = L_v * vit_block_flops(n_a, d_v, d_ff)

    # Config B: 224x224, P=8
    n_b = (224 // 8) * (224 // 8)
    params_patch_b = d_v * (8 * 8 * C + 1)
    flops_patch_b = 2 * 224 * 224 * C * d_v
    flops_blocks_b = L_v * vit_block_flops(n_b, d_v, d_ff)

    assert n_a == n_b == 784
    assert flops_blocks_a == flops_blocks_b
    assert params_patch_a == 590_592
    assert params_patch_b == 148_224
    assert (16 * 16 * C * d_v) == 4 * (8 * 8 * C * d_v)
    assert flops_patch_a == 4 * flops_patch_b
    assert flops_patch_a == 924_844_032
    assert flops_patch_b == 231_211_008
    assert (flops_patch_a + flops_blocks_a) != (flops_patch_b + flops_blocks_b)


def apply_rope2d_vec(vec: np.ndarray, y: int, x: int, omegas: np.ndarray) -> np.ndarray:
    """Aplica RoPE-2D (Eq. 2.4) em um unico vetor de dimensao d_k = 4 * len(omegas)."""
    d_k = vec.shape[0]
    half = d_k // 2
    assert len(omegas) == d_k // 4
    out = np.empty_like(vec, dtype=np.float64)
    for axis_idx, coord in enumerate((y, x)):
        base = axis_idx * half
        for j, w in enumerate(omegas):
            phi = coord * w
            c, s = math.cos(phi), math.sin(phi)
            a, b = vec[base + 2 * j], vec[base + 2 * j + 1]
            out[base + 2 * j] = c * a - s * b
            out[base + 2 * j + 1] = s * a + c * b
    return out


def verify_ex_06() -> float:
    """Ex 6: RoPE-2D exato em d_k = 8, theta = 16, posicoes (3,2) e (5,6)."""
    d_k = 8
    theta = 16.0
    omegas = np.array([theta ** (-4.0 * j / d_k) for j in range(d_k // 4)], dtype=np.float64)
    assert np.allclose(omegas, [1.0, 0.25], atol=1e-12)

    q = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    k = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float64)

    q_rot = apply_rope2d_vec(q, 3, 2, omegas)
    k_rot = apply_rope2d_vec(k, 5, 6, omegas)
    dot_direct = float(np.dot(q_rot, k_rot))

    # Forma relativa: Delta_y = 2, Delta_x = 4
    dot_rel = -math.sin(2.0) + math.cos(0.5) + math.cos(4.0) - math.sin(1.0)
    assert math.isclose(dot_direct, dot_rel, rel_tol=1e-12, abs_tol=1e-12)

    # Translacao por (-3, +10): (0, 12) e (2, 16)
    q_sh = apply_rope2d_vec(q, 0, 12, omegas)
    k_sh = apply_rope2d_vec(k, 2, 16, omegas)
    assert math.isclose(float(np.dot(q_sh, k_sh)), dot_direct, abs_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(q_rot)), float(np.linalg.norm(q)), abs_tol=1e-12)

    # Escore escalado por 1/sqrt(d_k)
    score = dot_direct / math.sqrt(d_k)
    score_rounded = round(score, 4)

    # Caso Delta_x = 0 (ex.: (3, 2) e (5, 2))
    dot_dx0 = -math.sin(2.0) + math.cos(0.5) + 1.0 + 0.0
    assert math.isclose(
        float(np.dot(apply_rope2d_vec(q, 3, 2, omegas), apply_rope2d_vec(k, 5, 2, omegas))),
        dot_dx0,
        abs_tol=1e-12,
    )

    # Traps para score = round(dot_direct / sqrt(8), 4):
    # Trap 1: esqueceu dividir por sqrt(8)
    trap_unscaled = round(dot_direct, 4)
    # Trap 2: trocou sinal de (Delta_y, Delta_x) -> (+sin(2) + cos(0.5) + cos(4) + sin(1)) / sqrt(8)
    trap_sign = round((math.sin(2.0) + math.cos(0.5) + math.cos(4.0) + math.sin(1.0)) / math.sqrt(d_k), 4)
    # Trap 3: usou frequencia 1D theta^(-2j/d_k) -> omega_1 = 16^(-1/4) = 0.5
    omegas_1d = np.array([1.0, 0.5], dtype=np.float64)
    dot_1d_freq = float(np.dot(apply_rope2d_vec(q, 3, 2, omegas_1d), apply_rope2d_vec(k, 5, 6, omegas_1d)))
    trap_1d_freq = round(dot_1d_freq / math.sqrt(d_k), 4)
    # Trap 4: trocou eixos (Delta_y=4, Delta_x=2)
    dot_swapped = -math.sin(4.0) + math.cos(1.0) + math.cos(2.0) - math.sin(0.5)
    trap_swapped = round(dot_swapped / math.sqrt(d_k), 4)
    # Trap 5: dividiu por d_k = 8 em vez de sqrt(d_k)
    trap_div_dk = round(dot_direct / d_k, 4)

    assert math.isclose(round(dot_direct, 4), -1.5268, abs_tol=1e-12)
    assert math.isclose(score_rounded, -0.5398, abs_tol=1e-12)
    assert math.isclose(round(dot_dx0, 4), 0.9683, abs_tol=1e-12)
    assert (trap_unscaled, trap_sign, trap_1d_freq, trap_swapped, trap_div_dk) == (
        -1.5268,
        0.6982,
        -0.6830,
        0.1420,
        -0.1909,
    )

    _assert_disjoint_intervals(
        "pratica-parte-01-ex-06",
        expected=score_rounded,
        tol_abs=0.005,
        traps=[
            (trap_unscaled, 0.005),
            (trap_sign, 0.005),
            (trap_1d_freq, 0.005),
            (trap_swapped, 0.005),
            (trap_div_dk, 0.005),
        ],
    )
    return score_rounded


def verify_ex_07() -> None:
    """Ex 7: auditoria de 3 notas tecnicas (mascara causal + CLS interp, MAE full loss, DINOv2 sem no_grad)."""
    # (I) Mascara causal em grade 4x4: patch 0 enxerga 1 token (so a si mesmo); tabela com [CLS] tem 1+16=17 (nao quadrado)
    n_grid = 16
    assert int(math.isqrt(1 + n_grid)) ** 2 != (1 + n_grid)

    # (II) MAE com m=0.75: manter todos N_v na entrada perde aceleracao de 4.27x em ViT-L/14@336
    speedup_l14 = vit_block_flops(576, 1024, 4096) / vit_block_flops(144, 1024, 4096)
    assert math.isclose(round(speedup_l14, 2), 4.27, abs_tol=1e-12)

    # (III) DINOv2 sem centralizacao com tau_t = 0.04 e vies 0.2 em K = 4 prototipos
    logits = np.array([0.2, 0.0, 0.0, 0.0], dtype=np.float64)
    scaled = logits / 0.04
    probs = np.exp(scaled - np.max(scaled))
    probs /= probs.sum()
    assert probs[0] > 0.98
    assert math.isclose(round(float(probs[0]), 4), 0.9802, abs_tol=1e-12)


def verify_ex_08() -> float:
    """Ex 8: Variacao na Tela panoramica (1920x1080) no patch-resolution-lab."""
    anyres_14 = compute_patch_budget(1920, 1080, patch_size=14, mode="anyres", merge2x2=True)
    native_14 = compute_patch_budget(1920, 1080, patch_size=14, mode="native", merge2x2=True)
    native_16 = compute_patch_budget(1920, 1080, patch_size=16, mode="native", merge2x2=True)

    # (a) AnyRes P=14, teto <= 9 recortes: grade 4x2 + 1 miniatura = 9 tiles
    assert (anyres_14.tile_cols, anyres_14.tile_rows, anyres_14.tiles) == (4, 2, 9)
    assert anyres_14.raw_patches == 5184
    assert anyres_14.tokens_after_connector == 1296
    assert math.isclose(anyres_14.kv_cache_mib, 162.0, abs_tol=1e-12)
    assert math.isclose(anyres_14.relative_attention_cost, 5.0625, abs_tol=1e-12)
    assert math.isclose(anyres_14.aspect_distortion, 1.125, abs_tol=1e-12)

    # (b) Nativa P=14, fusao 2x2
    assert (native_14.effective_width, native_14.effective_height) == (1932, 1092)
    assert (native_14.grid_w, native_14.grid_h) == (138, 78)
    assert native_14.raw_patches == 10764
    assert native_14.tokens_after_connector == 2691
    assert math.isclose(native_14.kv_cache_mib, 336.375, abs_tol=1e-12)
    assert math.isclose(round(native_14.relative_attention_cost, 2), 21.83, abs_tol=1e-12)

    # (c) Nativa P=16, fusao 2x2
    assert (native_16.effective_width, native_16.effective_height) == (1920, 1088)
    assert (native_16.grid_w, native_16.grid_h) == (120, 68)
    assert native_16.raw_patches == 8160
    assert native_16.tokens_after_connector == 2040
    assert math.isclose(native_16.kv_cache_mib, 255.0, abs_tol=1e-12)
    attn_ratio_16_14 = (native_16.tokens_after_connector / native_14.tokens_after_connector) ** 2
    assert math.isclose(round(attn_ratio_16_14, 4), 0.5747, abs_tol=1e-12)

    # (d) Razao relativa de custo quadratico Nativa/AnyRes em P=14
    ratio_nat_anyres = native_14.relative_attention_cost / anyres_14.relative_attention_cost
    assert math.isclose(round(ratio_nat_anyres, 2), 4.31, abs_tol=1e-12)

    # Traps para 336.375 MiB
    trap_anyres = anyres_14.kv_cache_mib  # 162.0
    trap_no_merge = native_14.raw_patches * PRISMA_8B_KV_MIB_PER_TOKEN  # 1345.5
    trap_p16 = native_16.kv_cache_mib  # 255.0
    trap_fp32 = native_14.kv_cache_mib * 2.0  # 672.75
    assert (trap_anyres, trap_no_merge, trap_p16, trap_fp32) == (162.0, 1345.5, 255.0, 672.75)

    _assert_disjoint_intervals(
        "pratica-parte-01-ex-08",
        expected=336.375,
        tol_abs=0.05,
        traps=[(162.0, 0.05), (1345.5, 0.05), (255.0, 0.05), (672.75, 0.05)],
    )
    return native_14.kv_cache_mib


def verify_ex_09() -> None:
    """Ex 9: Mascara bloco-diagonal NaViT + register tokens (N1=6, N2=4, R=2)."""
    n1, n2, r = 6, 4, 2
    l1, l2 = n1 + r, n2 + r
    t_pack = l1 + l2
    assert (l1, l2, t_pack) == (8, 6, 14)

    pairs_packed = l1 * l1 + l2 * l2
    pairs_padded = 2 * (max(l1, l2) ** 2)
    pairs_global = t_pack * t_pack
    cross_leak = pairs_global - pairs_packed

    assert pairs_packed == 100
    assert pairs_padded == 128
    assert pairs_global == 196
    assert cross_leak == 96
    assert math.isclose((pairs_padded - pairs_packed) / pairs_padded, 28.0 / 128.0, rel_tol=1e-12)
    assert math.isclose(cross_leak / pairs_global, 96.0 / 196.0, rel_tol=1e-12)

    # Confirmacao numerica da mascara aditiva em PyTorch: zero vazamento entre imagens
    torch.manual_seed(7)
    d_v = 16
    x = torch.randn(1, t_pack, d_v)
    mask = torch.full((t_pack, t_pack), float("-inf"))
    mask[:l1, :l1] = 0.0
    mask[l1:, l1:] = 0.0
    scores = (x @ x.transpose(-2, -1)) / math.sqrt(d_v) + mask
    weights = torch.softmax(scores, dim=-1)
    assert torch.all(weights[0, :l1, l1:] == 0.0)
    assert torch.all(weights[0, l1:, :l1] == 0.0)


def verify_ex_10() -> None:
    """Ex 10: claim_eval sobre interpolacao bicubica (G1=G0) e colapso sem centralizacao no DINOv2."""
    # (a) Nucleo cubico de Keys (a = -0.5) em t = 0, +-1, +-2
    def keys_cubic(t: float, a: float = -0.5) -> float:
        at = abs(t)
        if at <= 1.0:
            return (a + 2.0) * (at ** 3) - (a + 3.0) * (at ** 2) + 1.0
        if at < 2.0:
            return a * (at ** 3) - 5.0 * a * (at ** 2) + 8.0 * a * at - 4.0 * a
        return 0.0

    assert math.isclose(keys_cubic(0.0), 1.0, abs_tol=1e-12)
    for k in (-2.0, -1.0, 1.0, 2.0):
        assert math.isclose(keys_cubic(k), 0.0, abs_tol=1e-12)

    # Confirma em PyTorch: interpolate bicubic de G0 -> G0 preserva a grade exata
    torch.manual_seed(3)
    grid = torch.randn(1, 8, 6, 6, dtype=torch.float64)
    interp = F.interpolate(grid, size=(6, 6), mode="bicubic", align_corners=False)
    assert torch.allclose(grid, interp, atol=1e-12)

    # (b) Colapso sem centralizacao em K=4 prototipos com delta = 0.2 e tau_t = 0.04
    z = np.array([0.2, 0.0, 0.0, 0.0], dtype=np.float64)
    p_t = np.exp(z / 0.04)
    p_t /= p_t.sum()
    assert math.isclose(p_t[0], math.exp(5.0) / (math.exp(5.0) + 3.0), rel_tol=1e-12)
    assert math.isclose(round(float(p_t[0]) * 100.0, 2), 98.02, abs_tol=1e-12)

    # Com centralizacao c = mean(z) = [0.2, 0, 0, 0] em lote constante -> z - c = 0 -> uniforme 1/4
    z_centered = z - z
    p_centered = np.exp(z_centered / 0.04)
    p_centered /= p_centered.sum()
    assert np.allclose(p_centered, 0.25, atol=1e-12)


def verify_ex_11() -> float:
    """Ex 11: Sobrecusto de register tokens sob MAE vs inferencia na Foto padrao (672x448)."""
    d_v = 1024
    r_reg = 4
    n_v_full = (672 // 14) * (448 // 14)  # 48 * 32 = 1536
    n_v_mae = n_v_full // 4  # 384
    n0_mae = n_v_mae + 1  # 385 (com [CLS])
    n0_full = n_v_full + 1  # 1537
    assert (n_v_full, n_v_mae, n0_mae, n0_full) == (1536, 384, 385, 1537)

    d_mae = delta_reg_pct(n0_mae, r_reg, d_v)
    d_full = delta_reg_pct(n0_full, r_reg, d_v)
    d_mae_rounded = round(d_mae, 4)
    d_full_rounded = round(d_full, 4)
    ratio = d_mae / d_full

    # Conferencia direta pela Eq. (3.2)
    direct_mae = (
        vit_block_flops(n0_mae + r_reg, d_v, 4 * d_v) / vit_block_flops(n0_mae, d_v, 4 * d_v) - 1.0
    ) * 100.0
    assert math.isclose(d_mae, direct_mae, rel_tol=1e-12)

    # Item (d): (6*d_v + 2*N0 + R) / (6*d_v + N0) > 1.50 <=> N0 > 6*d_v - 2*R = 6136
    n0_thresh = 6 * d_v - 2 * r_reg + 1  # 6137
    assert n0_thresh == 6137
    factor_below = (6 * d_v + 2 * 6136 + r_reg) / (6 * d_v + 6136)
    factor_at = (6 * d_v + 2 * 6137 + r_reg) / (6 * d_v + 6137)
    assert math.isclose(factor_below, 1.5, abs_tol=1e-12)
    assert factor_at > 1.5
    g_square = math.ceil(math.sqrt(n0_thresh - 1))  # sqrt(6136) = 78.33 -> 79
    assert g_square == 79 and g_square * g_square == 6241

    # Traps para expected = 1.1009 (%)
    trap_linear = round(100.0 * r_reg / n0_mae, 4)  # 1.0390
    trap_quad = round(100.0 * (((n0_mae + r_reg) / n0_mae) ** 2 - 1.0), 4)  # 2.0887
    trap_full = d_full_rounded  # 0.3125
    trap_frac = round(d_mae / 100.0, 4)  # 0.0110
    trap_no_cls = round(delta_reg_pct(n_v_mae, r_reg, d_v), 4)  # 1.1036
    assert math.isclose(d_mae_rounded, 1.1009, abs_tol=1e-12)
    assert math.isclose(d_full_rounded, 0.3125, abs_tol=1e-12)
    assert math.isclose(round(ratio, 4), 3.5232, abs_tol=1e-12)
    assert (trap_linear, trap_quad, trap_full, trap_frac, trap_no_cls) == (
        1.0390,
        2.0887,
        0.3125,
        0.0110,
        1.1036,
    )

    _assert_disjoint_intervals(
        "pratica-parte-01-ex-11",
        expected=d_mae_rounded,
        tol_abs=0.001,
        traps=[
            (trap_linear, 0.005),
            (trap_quad, 0.005),
            (trap_full, 0.005),
            (trap_frac, 0.002),
            (trap_no_cls, 0.001),
        ],
    )
    return d_mae_rounded


def verify_ex_12() -> None:
    """Ex 12: Auditoria das 3 propostas quebradas de RoPE-2D simplificado (d_k = 64)."""
    d_k = 64
    theta = 10_000.0

    # (I) Indice raster 1D p = y*G_w + x: em G_w=8, passo vertical Delta_y=1 da Delta_p=8;
    # em G_w=16, o mesmo passo vertical da Delta_p=16 -> quebra invariancia entre larguras distintas!
    # E um salto (y, G_w-1) -> (y+1, 0) tem Delta_p = 1 (parece vizinho horizontal imediato!)
    gw1, gw2 = 8, 16
    assert (1 * gw1 + 0) - (0 * gw1 + 0) == 8
    assert (1 * gw2 + 0) - (0 * gw2 + 0) == 16
    assert (1 * gw1 + 0) - (0 * gw1 + (gw1 - 1)) == 1

    # (II) R_y apenas em q e R_x apenas em k: depende de (y1, x2) absolutos, nao de (Delta_y, Delta_x)
    omegas = np.array([theta ** (-4.0 * j / d_k) for j in range(d_k // 4)])
    rng = np.random.default_rng(0)
    q = rng.normal(size=d_k)
    k = rng.normal(size=d_k)

    def apply_broken_ii(v: np.ndarray, coord: int, half_idx: int) -> np.ndarray:
        out = v.copy()
        half = d_k // 2
        base = half_idx * half
        for j, w in enumerate(omegas):
            phi = coord * w
            c, s = math.cos(phi), math.sin(phi)
            a, b = v[base + 2 * j], v[base + 2 * j + 1]
            out[base + 2 * j] = c * a - s * b
            out[base + 2 * j + 1] = s * a + c * b
        return out

    s_a = float(np.dot(apply_broken_ii(q, 1, 0), apply_broken_ii(k, 2, 1)))
    s_b = float(np.dot(apply_broken_ii(q, 4, 0), apply_broken_ii(k, 5, 1)))
    assert abs(s_a - s_b) > 1e-2  # invariancia translacional quebrada!

    # (III) Expoente 1D -2j/d_k em j=0..15 para d_k=64: menor frequencia trava em theta^(-15/32) ~ 10^(-1.875) = 0.0133
    # em vez de theta^(-15/16) ~ 10^(-3.75) = 0.000178 (perde ~75x de comprimento de onda maximo!)
    min_freq_correct = theta ** (-4.0 * 15 / d_k)
    min_freq_broken = theta ** (-2.0 * 15 / d_k)
    wavelength_ratio = min_freq_broken / min_freq_correct
    assert math.isclose(min_freq_correct, 10.0 ** (-3.75), rel_tol=1e-12)
    assert math.isclose(min_freq_broken, 10.0 ** (-1.875), rel_tol=1e-12)
    assert math.isclose(wavelength_ratio, 10.0 ** 1.875, rel_tol=1e-12)
    assert math.isclose(round(wavelength_ratio, 2), 74.99, abs_tol=1e-12)


def verify_ex_13() -> None:
    """Ex 13: Gradiente analitico DINOv2 via autograd, colapso sem EMA e shapes iBOT."""
    torch.manual_seed(19)
    K = 8
    tau_s, tau_t = 0.10, 0.04
    z_s = torch.randn(K, dtype=torch.float64, requires_grad=True)
    z_t = torch.randn(K, dtype=torch.float64)
    c = torch.randn(K, dtype=torch.float64)

    with torch.no_grad():
        p_t = torch.softmax((z_t - c) / tau_t, dim=-1)
    log_p_s = F.log_softmax(z_s / tau_s, dim=-1)
    loss = -(p_t * log_p_s).sum()
    loss.backward()

    with torch.no_grad():
        p_s = torch.softmax(z_s / tau_s, dim=-1)
        grad_analytic = (p_s - p_t) / tau_s
        assert z_s.grad is not None
        assert torch.allclose(z_s.grad, grad_analytic, atol=1e-12)
        # Minimo global = H(P_t) quando P_s == P_t
        h_pt = float(-(p_t * torch.log(p_t)).sum())
        assert float(loss.item()) >= h_pt - 1e-12

    # (b) Colapso quando theta_t = theta_s, c = 0, tau_t = tau_s = 0.1 e z_0 = [M, 0, ..., 0]
    for M in (2.0, 5.0):
        z0 = torch.tensor([M] + [0.0] * (K - 1), dtype=torch.float64)
        p = torch.softmax(z0 / 0.1, dim=-1)
        ent = float(-(p * torch.log(p.clamp_min(1e-300))).sum())
        if M == 5.0:
            assert ent < 1e-18

    # (c) Shapes iBOT em 224x224, P=14, 50% mascaramento, R_reg=4
    n_v = (224 // 14) ** 2
    assert n_v == 256
    n_mask = n_v // 2
    assert n_mask == 128
    seq_len_with_cls_reg = 1 + n_v + 4
    assert seq_len_with_cls_reg == 261


def verify_ex_14() -> None:
    """Ex 14: Sintese fronteira - frontend dual (SigLIP-SO400M + DINOv2-L/14+reg) em A4 + Foto."""
    # Ramo 1: SigLIP-SO400M (sem [CLS], sem registers)
    d1, dff1, L1 = 1152, 4304, 27
    # Ramo 2: DINOv2-L/14 (com [CLS] + 4 register tokens)
    d2, dff2, L2, R_reg = 1024, 4096, 24, 4
    P, C = 14, 3
    d_dual = d1 + d2
    assert d_dual == 2176

    # (a) AnyRes com teto 9 e fusao 2x2 para Documento A4 e Foto padrao
    a4_any = compute_patch_budget(1024, 1440, patch_size=P, mode="anyres", merge2x2=True)
    ft_any = compute_patch_budget(672, 448, patch_size=P, mode="anyres", merge2x2=True)
    assert (a4_any.tile_cols, a4_any.tile_rows, a4_any.tiles, a4_any.tokens_after_connector) == (2, 3, 7, 1008)
    assert (ft_any.tile_cols, ft_any.tile_rows, ft_any.tiles, ft_any.tokens_after_connector) == (2, 1, 3, 432)
    total_tokens_any = a4_any.tokens_after_connector + ft_any.tokens_after_connector
    total_kv_any_mib = a4_any.kv_cache_mib + ft_any.kv_cache_mib
    assert total_tokens_any == 1440
    assert math.isclose(total_kv_any_mib, 180.0, abs_tol=1e-12)

    # (b) FLOPs do frontend dual: AnyRes (10 tiles de 576 patches) vs NaViT packing (7548 + 1536 patches)
    # No SigLIP: N = 576 por tile; no DINOv2: N = 576 + 1 + 4 = 581 por tile
    n_tile = 576
    n_tile_dino = 576 + 1 + R_reg
    total_tiles = a4_any.tiles + ft_any.tiles  # 10 tiles
    assert total_tiles == 10

    def encoder_flops(n_patches_list: Sequence[int], d_v: int, d_ff: int, n_layers: int, extra_tokens: int) -> int:
        total = 0
        for n_p in n_patches_list:
            patch_f = 2 * n_p * (P * P * C) * d_v
            seq_f = n_layers * vit_block_flops(n_p + extra_tokens, d_v, d_ff)
            total += patch_f + seq_f
        return total

    any_siglip = encoder_flops([n_tile] * total_tiles, d1, dff1, L1, extra_tokens=0)
    any_dino = encoder_flops([n_tile] * total_tiles, d2, dff2, L2, extra_tokens=1 + R_reg)
    any_total_tflops = (any_siglip + any_dino) / 1e12

    a4_nat = compute_patch_budget(1024, 1440, patch_size=P, mode="native", merge2x2=True)
    ft_nat = compute_patch_budget(672, 448, patch_size=P, mode="native", merge2x2=True)
    assert (a4_nat.raw_patches, ft_nat.raw_patches) == (7548, 1536)
    assert a4_nat.tokens_after_connector + ft_nat.tokens_after_connector == 2271
    assert math.isclose(a4_nat.kv_cache_mib + ft_nat.kv_cache_mib, 283.875, abs_tol=1e-12)

    nat_siglip = encoder_flops([a4_nat.raw_patches, ft_nat.raw_patches], d1, dff1, L1, extra_tokens=0)
    nat_dino = encoder_flops([a4_nat.raw_patches, ft_nat.raw_patches], d2, dff2, L2, extra_tokens=1 + R_reg)
    nat_total_tflops = (nat_siglip + nat_dino) / 1e12

    # Fracao de atencao em Documento A4 nativo (7548 patches) no SigLIP e DINOv2
    a4_siglip_lin = a4_nat.raw_patches * (8 * d1 * d1 + 4 * d1 * dff1)
    a4_siglip_attn = 4 * (a4_nat.raw_patches ** 2) * d1
    a4_siglip_attn_pct = 100.0 * a4_siglip_attn / (a4_siglip_lin + a4_siglip_attn)

    n_a4_dino = a4_nat.raw_patches + 1 + R_reg
    a4_dino_lin = n_a4_dino * (8 * d2 * d2 + 4 * d2 * dff2)
    a4_dino_attn = 4 * (n_a4_dino ** 2) * d2
    a4_dino_attn_pct = 100.0 * a4_dino_attn / (a4_dino_lin + a4_dino_attn)

    ratio_tflops = nat_total_tflops / any_total_tflops
    assert math.isclose(round(any_total_tflops, 3), 9.004, abs_tol=1e-12)
    assert math.isclose(round(any_siglip / 1e12, 3), 5.156, abs_tol=1e-12)
    assert math.isclose(round(any_dino / 1e12, 3), 3.848, abs_tol=1e-12)
    assert math.isclose(round(nat_total_tflops, 3), 26.207, abs_tol=1e-12)
    assert math.isclose(round(nat_siglip / 1e12, 3), 14.862, abs_tol=1e-12)
    assert math.isclose(round(nat_dino / 1e12, 3), 11.345, abs_tol=1e-12)
    assert math.isclose(round(ratio_tflops, 2), 2.91, abs_tol=1e-12)
    assert math.isclose(round(a4_siglip_attn_pct, 2), 53.32, abs_tol=1e-12)
    assert math.isclose(round(a4_dino_attn_pct, 2), 55.14, abs_tol=1e-12)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-01.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
                assert abs(got - expected) <= 1e-9, (
                    f"{bid}: expected {expected}, got {got}"
                )
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                got = computed_by_block_id[bid]
                assert abs(got - expected) <= 1e-9, (
                    f"{bid}: expected {expected}, got {got}"
                )
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    ex01_tokens = verify_ex_01()
    ex02_kv_mib = verify_ex_02()
    ex03_gflops = verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    ex06_score = verify_ex_06()
    verify_ex_07()
    ex08_kv_mib = verify_ex_08()
    verify_ex_09()
    verify_ex_10()
    ex11_delta_pct = verify_ex_11()
    verify_ex_12()
    verify_ex_13()
    verify_ex_14()

    validate_env_numeric_checks(
        {
            "pratica-parte-01-ex-01": ex01_tokens,
            "pratica-parte-01-ex-02": ex02_kv_mib,
            "pratica-parte-01-ex-03": ex03_gflops,
            "pratica-parte-01-ex-06": ex06_score,
            "pratica-parte-01-ex-08": ex08_kv_mib,
            "pratica-parte-01-ex-11": ex11_delta_pct,
        }
    )
    print("pratica_parte_01_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
