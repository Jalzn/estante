from __future__ import annotations

import json
import math
import os
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# Constantes congeladas do Prisma-8B (cap00, cap06, cap09, cap10, cap12-cap15)
# ============================================================================

L_V = 27
D_V = 1152
D_FF_V = 4304
PATCH_P = 14
CHANS_C = 3

L_LLM = 32
D_LLM = 4096
H_LLM = 32
N_KV = 8
D_K = D_LLM // H_LLM  # 128
D_KV = N_KV * D_K     # 1024
D_FF_LLM = 14336

# Pesos matriciais ativos (cap10 Tabela 10.1)
N_VIT_PATCH = PATCH_P * PATCH_P * CHANS_C * D_V
N_VIT_BLOCKS = L_V * (4 * D_V * D_V + 2 * D_V * D_FF_V)
N_VIT_MAT = N_VIT_PATCH + N_VIT_BLOCKS  # 411_747_840
N_PROJ_MAT = 4 * D_V * D_LLM + D_LLM * D_LLM  # 35_651_584
N_LLM_MAT = L_LLM * (
    2 * D_LLM * D_LLM + 2 * D_LLM * D_KV + 3 * D_LLM * D_FF_LLM
)  # 6_979_321_856
T_STAR_PRISMA8B = N_LLM_MAT / float(2 * L_LLM * D_LLM)  # 26_624.0

# Contagens de parametros de estado AdamW (cap09, cap12)
PSI_VIT = 400_000_000
PSI_PROJ = N_PROJ_MAT  # 35_651_584
PSI_LLM = 8_000_000_000
PSI_TOT = PSI_VIT + PSI_PROJ + PSI_LLM  # 8_435_651_584

# Constantes LoRA por camada no Prisma-8B (cap12)
LORA_LLM_7LIN_PER_LAYER_R1 = (
    2 * (D_LLM + D_LLM)
    + 2 * (D_LLM + D_KV)
    + 3 * (D_LLM + D_FF_LLM)
)  # 81_920
LORA_VIT_6LIN_PER_LAYER_R1 = 4 * (D_V + D_V) + 2 * (D_V + D_FF_V)  # 20_128

# KV cache e janelas do Prisma-8B (cap15)
KV_BYTES_PER_TOKEN = 2 * L_LLM * N_KV * D_K * 2  # 131_072 B = 128 KiB
TOKENS_PER_GIB_KV = (1024 ** 3) // KV_BYTES_PER_TOKEN  # 8_192
WINDOW_32K = 32_768
WINDOW_128K = 131_072

# Limiar da ancora no widget visual-preference-lab
MDPO_WIDGET_DELTA = 0.25

GIB = 1024 ** 3
MIB = 1024 ** 2


# ============================================================================
# Funcoes auxiliares compartilhadas (cap12-cap15 e widgets)
# ============================================================================

def stable_sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def softplus(x: float) -> float:
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def compute_visual_preference(
    method: str, beta: float, prior_bias: float, image_signal: float
) -> dict[str, float]:
    """Espelho exato de computeVisualPreference em visual-preference-lab.tsx."""
    delta_resp = beta * (image_signal - prior_bias)
    delta_img = beta * image_signal
    delta_anc = beta * image_signal - MDPO_WIDGET_DELTA
    l_dpo = softplus(-delta_resp)
    l_copo = softplus(-delta_img)
    l_anc = softplus(-delta_anc)
    l_mdpo = l_dpo + l_copo + l_anc
    sens_dpo = beta * stable_sigmoid(-delta_resp)
    sens_mdpo = beta * (
        stable_sigmoid(-delta_resp)
        + stable_sigmoid(-delta_img)
        + stable_sigmoid(-delta_anc)
    )
    eff_dpo = delta_resp
    eff_mdpo = delta_resp + delta_img
    p_hal_dpo = stable_sigmoid(-eff_dpo)
    p_hal_mdpo = stable_sigmoid(-eff_mdpo)
    return {
        "response_margin": delta_resp,
        "image_margin": delta_img,
        "anchor_margin": delta_anc,
        "dpo_loss": l_dpo,
        "copo_loss": l_copo,
        "anchor_loss": l_anc,
        "mdpo_loss": l_mdpo,
        "active_loss": l_mdpo if method == "mdpo" else l_dpo,
        "dpo_sens": sens_dpo,
        "mdpo_sens": sens_mdpo,
        "sens_gain": sens_mdpo / sens_dpo,
        "dpo_eff_margin": eff_dpo,
        "mdpo_eff_margin": eff_mdpo,
        "dpo_p_hal": p_hal_dpo,
        "mdpo_p_hal": p_hal_mdpo,
        "hal_reduction": p_hal_dpo - p_hal_mdpo,
    }


def compute_video_token_budget(
    duration_sec: int, fps: float, tokens_per_frame: int, temporal_pool: int
) -> dict[str, float]:
    """Espelho exato de computeVideoTokenBudget em video-token-budget-lab.tsx."""
    frames = max(1, round(duration_sec * fps))
    eff_frames = math.ceil(frames / float(temporal_pool))
    total_tokens = eff_frames * tokens_per_frame
    kv_mib = total_tokens * 0.125
    kv_gib = kv_mib / 1024.0
    return {
        "frames": float(frames),
        "eff_frames": float(eff_frames),
        "total_tokens": float(total_tokens),
        "w32_ratio": total_tokens / float(WINDOW_32K),
        "w128_ratio": total_tokens / float(WINDOW_128K),
        "kv_mib": kv_mib,
        "kv_gib": kv_gib,
    }


def adamw_memory_gib(psi_tr: int, psi_cong: int) -> float:
    return (16 * psi_tr + 2 * psi_cong) / float(GIB)


def lora_llm_params(rank: int, layers: int = L_LLM) -> int:
    return layers * LORA_LLM_7LIN_PER_LAYER_R1 * rank


def lora_vit_params(rank: int, layers: int) -> int:
    return layers * LORA_VIT_6LIN_PER_LAYER_R1 * rank


def box_iou_giou(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float]:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    iou = inter / union
    cx1, cy1 = min(a[0], b[0]), min(a[1], b[1])
    cx2, cy2 = max(a[2], b[2]), max(a[3], b[3])
    area_c = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    giou = iou - (area_c - union) / area_c
    return iou, giou


def anls_score(pred: str, target: str, threshold: float = 0.5) -> float:
    p = " ".join(pred.lower().split())
    t = " ".join(target.lower().split())
    n, m = len(p), len(t)
    if max(n, m) == 0:
        return 1.0
    prev = list(range(m + 1))
    for i, ch_p in enumerate(p, start=1):
        curr = [i] + [0] * m
        for j, ch_t in enumerate(t, start=1):
            cost = 0 if ch_p == ch_t else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    nl = prev[m] / float(max(n, m))
    return 0.0 if nl >= threshold else 1.0 - nl


def vit_forward_flops_single(n_v: int) -> float:
    return float(2 * n_v * N_VIT_MAT + 4 * L_V * (n_v * n_v) * D_V)


def vlm_video_forward_flops(
    num_slices: int,
    n_v_per_slice: int,
    n_vid_tokens: int,
    t_txt: int,
    eta_mask: float = 1.0,
) -> dict[str, float]:
    c_vit = num_slices * vit_forward_flops_single(n_v_per_slice)
    c_proj = float(2 * N_PROJ_MAT * n_vid_tokens)
    t_tot = n_vid_tokens + t_txt
    c_llm_lin = float(2 * N_LLM_MAT * t_tot)
    c_llm_attn = float(eta_mask * 4 * L_LLM * (t_tot * t_tot) * D_LLM)
    return {
        "c_vit": c_vit,
        "c_proj": c_proj,
        "c_llm_lin": c_llm_lin,
        "c_llm_attn": c_llm_attn,
        "c_tot": c_vit + c_proj + c_llm_lin + c_llm_attn,
        "t_tot": float(t_tot),
    }


def rotate_pairs(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)


def apply_rope_1d(
    x: torch.Tensor, pos: torch.Tensor, theta: float = 10000.0
) -> torch.Tensor:
    d_k = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, d_k, 2, dtype=x.dtype) / d_k))
    angles = torch.outer(pos.to(x.dtype), inv_freq)[None, None, :, :]
    return rotate_pairs(x, angles.cos(), angles.sin())


def apply_mrope_3d_indexed(
    x: torch.Tensor,
    pos_3d: torch.Tensor,
    idx_t: Sequence[int],
    idx_y: Sequence[int],
    idx_x: Sequence[int],
    theta: float = 10000.0,
) -> torch.Tensor:
    """M-RoPE 3D suportando qualquer particao disjunta (contigua ou intercalada)."""
    d_k = x.shape[-1]
    n_pairs = d_k // 2
    assert sorted(list(idx_t) + list(idx_y) + list(idx_x)) == list(range(n_pairs))
    inv_freq = 1.0 / (theta ** (torch.arange(0, d_k, 2, dtype=x.dtype) / d_k))
    t_len = pos_3d.shape[1]
    angles = torch.zeros((t_len, n_pairs), dtype=x.dtype)
    for k in idx_t:
        angles[:, k] = pos_3d[0].to(x.dtype) * inv_freq[k]
    for k in idx_y:
        angles[:, k] = pos_3d[1].to(x.dtype) * inv_freq[k]
    for k in idx_x:
        angles[:, k] = pos_3d[2].to(x.dtype) * inv_freq[k]
    angles = angles[None, None, :, :]
    return rotate_pairs(x, angles.cos(), angles.sin())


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


# ============================================================================
# Verificacoes dos 14 exercicios da Pratica IV
# ============================================================================

def verify_ex_01() -> float:
    """Ex 1: Dialogo multi-imagem com grounding, mascara SFT e ponderacao token vs amostra."""
    # 2 imagens x 256 = 512 vis; sys=16, u1=32, u2=24 -> 72; a1=12, a2=44 (com EOS) -> 56
    t_vis = 2 * 256
    t_sys_u = 16 + 32 + 24
    t_act = 12 + 44
    t_tot = t_vis + t_sys_u + t_act
    assert (t_vis, t_sys_u, t_act, t_tot) == (512, 72, 56, 640)

    frac_sup_pct = round(100.0 * t_act / float(t_tot), 2)
    assert math.isclose(frac_sup_pct, 8.75, abs_tol=1e-12)

    # (b) Dequantizacao (180, 240, 420, 560) em 1200x1600, Q=1000
    w, h, q = 1200.0, 1600.0, 1000
    deq = [
        (180 + 0.5) / q * w,
        (240 + 0.5) / q * h,
        (420 + 0.5) / q * w,
        (560 + 0.5) / q * h,
    ]
    assert [round(v, 2) for v in deq] == [216.6, 384.8, 504.6, 896.8]
    assert math.isclose(w / (2.0 * q), 0.60, abs_tol=1e-12)
    assert math.isclose(h / (2.0 * q), 0.80, abs_tol=1e-12)

    # (c) Minilote L1=56 vs L2=4
    w_tok_1 = 56.0 / 60.0  # 93.33%
    w_tok_2 = 4.0 / 60.0   # 6.67%
    ratio_per_tok_sample = 56.0 / 4.0  # 14.0x
    assert math.isclose(round(w_tok_1 * 100.0, 2), 93.33, abs_tol=1e-12)
    assert math.isclose(round(w_tok_2 * 100.0, 2), 6.67, abs_tol=1e-12)
    assert math.isclose(ratio_per_tok_sample, 14.0, abs_tol=1e-12)

    # Traps para expected = 8.75 (%)
    trap_no_eos = round(100.0 * (t_act - 2) / float(t_tot), 2)       # 8.44
    trap_with_users = round(100.0 * (t_act + 56) / float(t_tot), 2)  # 17.50
    trap_one_img = round(100.0 * t_act / float(t_tot - 256), 2)      # 14.58
    trap_txt_only = round(100.0 * t_act / float(t_sys_u + t_act), 2) # 43.75
    assert (trap_no_eos, trap_with_users, trap_one_img, trap_txt_only) == (
        8.44,
        17.50,
        14.58,
        43.75,
    )
    _assert_disjoint_intervals(
        "pratica-parte-04-ex-01",
        expected=frac_sup_pct,
        tol_abs=0.05,
        traps=[
            (trap_no_eos, 0.05),
            (trap_with_users, 0.05),
            (trap_one_img, 0.05),
            (trap_txt_only, 0.05),
        ],
    )
    return frac_sup_pct


def verify_ex_02() -> float:
    """Ex 2: Cadeia de variacao no visual-preference-lab (presets DPO vs mDPO)."""
    # (a) Preset 1: Prior textual dominante (falha do DPO) -> beta=0.3, b=3.4, s=1.2
    p1 = compute_visual_preference("dpo", 0.3, 3.4, 1.2)
    assert math.isclose(p1["response_margin"], -0.66, abs_tol=1e-12)
    assert math.isclose(round(p1["dpo_loss"], 4), 1.0766, abs_tol=1e-4)
    assert math.isclose(round(p1["dpo_p_hal"] * 100.0, 2), 65.93, abs_tol=1e-2)

    # (b) Mesmo ponto com mDPO ativado
    assert math.isclose(p1["image_margin"], 0.36, abs_tol=1e-12)
    assert math.isclose(p1["mdpo_eff_margin"], -0.30, abs_tol=1e-12)
    assert math.isclose(round(p1["mdpo_p_hal"] * 100.0, 2), 57.44, abs_tol=1e-2)
    assert math.isclose(round(p1["hal_reduction"] * 100.0, 2), 8.48, abs_tol=1e-2)

    # (c) Preset 2: Ancora condicional ativa (mDPO) -> beta=0.3, b=2.6, s=2.4
    p2 = compute_visual_preference("mdpo", 0.3, 2.6, 2.4)
    assert math.isclose(p2["response_margin"], -0.06, abs_tol=1e-12)
    assert math.isclose(p2["image_margin"], 0.72, abs_tol=1e-12)
    assert math.isclose(p2["mdpo_eff_margin"], 0.66, abs_tol=1e-12)
    assert math.isclose(round(p2["dpo_p_hal"] * 100.0, 2), 51.50, abs_tol=1e-2)
    assert math.isclose(round(p2["mdpo_p_hal"] * 100.0, 2), 34.07, abs_tol=1e-2)
    expected = round(p2["hal_reduction"] * 100.0, 2)  # 17.43 p.p.
    assert math.isclose(expected, 17.43, abs_tol=1e-12)

    # (d) Preset 3: Imagem ambigua sob beta alto -> beta=0.55, b=2.4, s=0.2
    p3 = compute_visual_preference("mdpo", 0.55, 2.4, 0.2)
    assert math.isclose(round(p3["response_margin"], 2), -1.21, abs_tol=1e-12)
    assert math.isclose(round(p3["image_margin"], 2), 0.11, abs_tol=1e-12)
    assert math.isclose(round(p3["mdpo_eff_margin"], 2), -1.10, abs_tol=1e-12)
    assert math.isclose(round(p3["mdpo_p_hal"] * 100.0, 2), 75.03, abs_tol=1e-2)
    assert p3["mdpo_p_hal"] > 0.70

    # Traps para expected = 17.43 (p.p.)
    trap_preset1 = round(p1["hal_reduction"] * 100.0, 2)             # 8.48
    trap_mdpo_prob = round(p2["mdpo_p_hal"] * 100.0, 2)              # 34.07
    trap_dpo_prob = round(p2["dpo_p_hal"] * 100.0, 2)                # 51.50
    trap_rel_red = round(100.0 * p2["hal_reduction"] / p2["dpo_p_hal"], 2)  # 33.84
    assert (trap_preset1, trap_mdpo_prob, trap_dpo_prob, trap_rel_red) == (
        8.48,
        34.07,
        51.50,
        33.84,
    )
    _assert_disjoint_intervals(
        "pratica-parte-04-ex-02",
        expected=expected,
        tol_abs=0.05,
        traps=[
            (trap_preset1, 0.05),
            (trap_mdpo_prob, 0.05),
            (trap_dpo_prob, 0.05),
            (trap_rel_red, 0.05),
        ],
    )
    return expected


def verify_ex_03() -> None:
    """Ex 3: Claim eval — ponderacao L_amostra (F), CoPO sem degradacao (F), CE vs GIoU (V)."""
    # (a) f1=0.5, L1=4 vs f2=0.5, L2=196
    l_tot = 0.5 * 4 + 0.5 * 196  # 100.0
    w_tok_1 = (0.5 * 4) / l_tot  # 0.02 (2.0%)
    w_tok_2 = (0.5 * 196) / l_tot  # 0.98 (98.0%)
    ratio_per_tok = 196.0 / 4.0  # 49.0x
    assert math.isclose(w_tok_1, 0.02, abs_tol=1e-12)
    assert math.isclose(w_tok_2, 0.98, abs_tol=1e-12)
    assert math.isclose(ratio_per_tok, 49.0, abs_tol=1e-12)

    # (c) Caixa 100x100 deslocada (+1,+1) vs (+400,+400) em 1000x1000
    b_star = (100.0, 100.0, 200.0, 200.0)
    b_near = (101.0, 101.0, 201.0, 201.0)
    b_far = (500.0, 500.0, 600.0, 600.0)
    iou_near, giou_near = box_iou_giou(b_near, b_star)
    iou_far, giou_far = box_iou_giou(b_far, b_star)
    assert math.isclose(iou_near, 9801.0 / 10199.0, abs_tol=1e-12)
    assert math.isclose(round(giou_near, 4), 0.9608, abs_tol=1e-4)
    assert math.isclose(iou_far, 0.0, abs_tol=1e-12)
    assert math.isclose(giou_far, -0.92, abs_tol=1e-12)

    # Verificacao de entropia cruzada categorica: depende so da massa no token-alvo
    eps = 0.01
    p_near = torch.full((1000,), eps / 999.0, dtype=torch.float64)
    p_near[101] = 1.0 - eps
    p_near[100] = eps / 999.0
    p_far = torch.full((1000,), eps / 999.0, dtype=torch.float64)
    p_far[500] = 1.0 - eps
    p_far[100] = eps / 999.0
    assert math.isclose(-math.log(float(p_near[100])), -math.log(float(p_far[100])), abs_tol=1e-12)


def verify_ex_04() -> float:
    """Ex 4: RLVR/GRPO com recompensa composta GIoU + ANLS e recorte sob vantagem negativa."""
    b_star = (100.0, 200.0, 300.0, 300.0)
    y_star = "INV-4082"
    rollouts = [
        ((100.0, 200.0, 300.0, 300.0), "INV-4082"),
        ((200.0, 200.0, 400.0, 300.0), "INV-4089"),
        ((300.0, 200.0, 500.0, 300.0), "INV-4082"),
        ((500.0, 200.0, 700.0, 300.0), "TOT-9999"),
    ]
    ious, gious, anlss, rewards = [], [], [], []
    for box, text in rollouts:
        iou, giou = box_iou_giou(box, b_star)
        s_anls = anls_score(text, y_star, threshold=0.5)
        r = 0.5 * ((giou + 1.0) / 2.0) + 0.5 * s_anls
        ious.append(iou)
        gious.append(giou)
        anlss.append(s_anls)
        rewards.append(r)

    assert [round(x, 6) for x in ious] == [1.0, round(1.0 / 3.0, 6), 0.0, 0.0]
    assert [round(x, 6) for x in gious] == [1.0, round(1.0 / 3.0, 6), 0.0, round(-1.0 / 3.0, 6)]
    assert anlss == [1.0, 0.875, 1.0, 0.0]
    assert [round(x, 6) for x in rewards] == [1.0, round(37.0 / 48.0, 6), 0.75, round(1.0 / 6.0, 6)]

    mean_r = sum(rewards) / 4.0  # 43/64 = 0.671875
    var_r = sum((r - mean_r) ** 2 for r in rewards) / 4.0
    std_r = math.sqrt(var_r)
    advs = [(r - mean_r) / (std_r + 1e-8) for r in rewards]
    assert math.isclose(mean_r, 43.0 / 64.0, abs_tol=1e-12)
    assert math.isclose(round(std_r, 5), 0.30773, abs_tol=1e-5)
    assert math.isclose(sum(advs), 0.0, abs_tol=1e-9)
    assert [round(a, 4) for a in advs] == [1.0663, 0.3216, 0.2539, -1.6417]

    # (c) Token de o4 (A4 < 0) com rho=0.70, eps_clip=0.20, beta_kl=0.04, q=pi_ref/pi_theta=1.25
    rho = 0.70
    eps_clip = 0.20
    beta_kl = 0.04
    q_ratio = 1.25
    kl_tok = q_ratio - math.log(q_ratio) - 1.0  # 0.026856...
    clipped_rho = min(max(rho, 1.0 - eps_clip), 1.0 + eps_clip)  # 0.80
    surr = min(rho * advs[3], clipped_rho * advs[3])  # 0.80 * (-1.6417...) = -1.3134
    j_tok = surr - beta_kl * kl_tok  # -1.3144
    expected = round(j_tok, 4)
    assert math.isclose(round(kl_tok, 5), 0.02686, abs_tol=1e-5)
    assert math.isclose(expected, -1.3144, abs_tol=1e-12)

    # Traps para expected = -1.3144
    trap_noclip = round(rho * advs[3] - beta_kl * kl_tok, 4)  # -1.1503
    std_unb = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / 3.0)
    a4_unb = (rewards[3] - mean_r) / (std_unb + 1e-8)
    trap_unb = round(0.80 * a4_unb - beta_kl * kl_tok, 4)  # -1.1385
    r_iou = [0.5 * i + 0.5 * a for i, a in zip(ious, anlss)]
    m_iou = sum(r_iou) / 4.0
    s_iou = math.sqrt(sum((r - m_iou) ** 2 for r in r_iou) / 4.0)
    a4_iou = (r_iou[3] - m_iou) / (s_iou + 1e-8)
    trap_iou = round(0.80 * a4_iou - beta_kl * kl_tok, 4)  # -1.1818
    trap_raw_a4 = round(advs[3], 4)  # -1.6417
    trap_pos_sign = round(-j_tok, 4)  # +1.3144
    assert (trap_noclip, trap_unb, trap_iou, trap_raw_a4, trap_pos_sign) == (
        -1.1503,
        -1.1385,
        -1.1818,
        -1.6417,
        1.3144,
    )
    _assert_disjoint_intervals(
        "pratica-parte-04-ex-04",
        expected=expected,
        tol_abs=0.004,
        traps=[
            (trap_noclip, 0.004),
            (trap_unb, 0.004),
            (trap_iou, 0.004),
            (trap_raw_a4, 0.004),
            (trap_pos_sign, 0.004),
        ],
    )
    return expected


def verify_ex_05() -> None:
    """Ex 5: Cadeia de variacao HBM/prefill do SFT com LoRA ao mDPO e GRPO no Prisma-8B."""
    # (a) LoRA r=16 (7 lineares LLM) + conector pleno + LoRA r=16 (9 camadas topo ViT)
    psi_llm_lora = lora_llm_params(16)        # 41_943_040
    psi_vit_lora9 = lora_vit_params(16, 9)    # 2_898_432
    psi_tr = psi_llm_lora + PSI_PROJ + psi_vit_lora9  # 80_493_056
    psi_cong = PSI_VIT + PSI_LLM              # 8_400_000_000
    m_sft = adamw_memory_gib(psi_tr, psi_cong)
    assert psi_tr == 80_493_056
    assert math.isclose(round(m_sft, 2), 16.85, abs_tol=1e-12)

    # (b) Economia de memoria ao compartilhar W0 via disable_adapter em vez de duplicar pi_ref
    ref_copy_gib = (2 * PSI_TOT) / float(GIB)  # 15.71 GiB
    assert math.isclose(round(ref_copy_gib, 2), 15.71, abs_tol=1e-12)

    # (c) Tokens no forward de pi_theta: Nv'=256, |x|=64, |yw|=|yl|=128 -> 448 por passagem
    dpo_naive = 2 * (256 + 64 + 128)      # 896
    mdpo_naive = 3 * (256 + 64 + 128)     # 1344 (+50.0%)
    dpo_cached = (256 + 64) + 128 + 128   # 576
    mdpo_cached = dpo_cached + (256 + 64 + 128)  # 1024 (+77.78%)
    assert (dpo_naive, mdpo_naive, dpo_cached, mdpo_cached) == (896, 1344, 576, 1024)
    assert math.isclose(100.0 * (mdpo_naive / float(dpo_naive) - 1.0), 50.0, abs_tol=1e-12)
    assert math.isclose(round(100.0 * (mdpo_cached / float(dpo_cached) - 1.0), 2), 77.78, abs_tol=1e-12)

    # (d) Rede critica 8B em BF16 + AdamW FP32 no PPO vs GRPO sem critica
    ppo_critic_gib = (16 * PSI_LLM) / float(GIB)  # 119.21 GiB
    assert math.isclose(round(ppo_critic_gib, 2), 119.21, abs_tol=1e-12)
    assert m_sft + ppo_critic_gib > 136.0


def verify_ex_06() -> float:
    """Ex 6: Resolucao nativa para OCR de contrato Carta (8 pt, 300 DPI) e PatchMerger 2x2."""
    w_orig, h_orig, dpi, s_pt, rho_x = 2550, 3300, 300, 8.0, 0.50
    hx_orig = rho_x * (s_pt * dpi / 72.0)  # 50/3 = 16.6667 px
    h_min = h_orig * (8.0 / hx_orig)       # 1584.0 px
    h_ef = math.ceil(h_min / 28.0) * 28    # 57 * 28 = 1596 px
    w_ideal = h_ef * (w_orig / float(h_orig))  # 1233.27 px
    w_ef = round(w_ideal / 28.0) * 28      # 44 * 28 = 1232 px
    hx_ef = hx_orig * (h_ef / float(h_orig))  # 8.0606 px

    gh, gw = h_ef // PATCH_P, w_ef // PATCH_P  # 114, 88
    n_v = gh * gw      # 10_032
    n_v_prime = n_v // 4  # 2_508
    assert math.isclose(hx_orig, 50.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(h_min, 1584.0, abs_tol=1e-12)
    assert (h_ef, w_ef, gh, gw, n_v, n_v_prime) == (1596, 1232, 114, 88, 10_032, 2_508)
    assert math.isclose(round(hx_ef, 2), 8.06, abs_tol=1e-12)

    # (c) Erro maximo Q=1000 na imagem redimensionada e na folha original
    assert math.isclose(w_ef / 2000.0, 0.616, abs_tol=1e-12)
    assert math.isclose(h_ef / 2000.0, 0.798, abs_tol=1e-12)
    assert math.isclose(w_orig / 2000.0, 1.275, abs_tol=1e-12)
    assert math.isclose(h_orig / 2000.0, 1.650, abs_tol=1e-12)

    # Traps para expected = 2508
    trap_raw_nv = float(n_v)  # 10032
    h_down = 56 * 28  # 1568 -> hx_ef = 7.92 < 8.0
    w_down = round(h_down * (w_orig / float(h_orig)) / 28.0) * 28  # 43 * 28 = 1204
    trap_floor = float((h_down // 28) * (w_down // 28))  # 2408
    h_p16 = math.ceil(h_min / 32.0) * 32  # 50 * 32 = 1600
    w_p16 = round(h_p16 * (w_orig / float(h_orig)) / 32.0) * 32  # 39 * 32 = 1248
    trap_p16 = float((h_p16 // 32) * (w_p16 // 32))  # 1950
    h_norho = math.ceil((h_orig * (8.0 / (2.0 * hx_orig))) / 28.0) * 28  # 29 * 28 = 812
    w_norho = round(h_norho * (w_orig / float(h_orig)) / 28.0) * 28      # 22 * 28 = 616
    trap_norho = float((h_norho // 28) * (w_norho // 28))  # 638
    assert (trap_raw_nv, trap_floor, trap_p16, trap_norho) == (10032.0, 2408.0, 1950.0, 638.0)

    expected = float(n_v_prime)
    _assert_disjoint_intervals(
        "pratica-parte-04-ex-06",
        expected=expected,
        tol_abs=1.0,
        traps=[
            (trap_raw_nv, 1.0),
            (trap_floor, 1.0),
            (trap_p16, 1.0),
            (trap_norho, 1.0),
        ],
    )
    return expected


def verify_ex_07() -> None:
    """Ex 7: Critique — 3 bugs silenciosos (acumulacao SFT, ancora mDPO e GIoU com inter)."""
    # Bug 1: acumulacao mean/G com microlotes de 8 e 320 tokens ativos (razao 40x)
    l1, l2 = 8, 320
    loss_bar_1, loss_bar_2 = 2.0, 0.5
    true_tok_loss = (l1 * loss_bar_1 + l2 * loss_bar_2) / float(l1 + l2)  # 176/328 = 0.5366
    buggy_mean_of_means = 0.5 * (loss_bar_1 + loss_bar_2)                 # 1.2500
    assert math.isclose(l2 / float(l1), 40.0, abs_tol=1e-12)
    assert math.isclose(round(true_tok_loss, 4), 0.5366, abs_tol=1e-4)
    assert math.isclose(buggy_mean_of_means, 1.25, abs_tol=1e-12)

    # Bug 2: l_anc = -logsigmoid((r_w - r_l) - delta_anc) em vez de r_w - delta_anc
    r_w, r_l, delta_anc = -1.0, -5.0, 0.5
    buggy_anc = softplus(-((r_w - r_l) - delta_anc))  # softplus(-3.5) = 0.0298
    true_anc = softplus(-(r_w - delta_anc))           # softplus(+1.5) = ln(1 + e^1.5) = 1.7014
    assert math.isclose(round(buggy_anc, 4), 0.0298, abs_tol=1e-4)
    assert math.isclose(round(true_anc, 4), 1.7014, abs_tol=1e-4)

    # Bug 3: giou = iou - (area_c - inter) / area_c em vez de (area_c - union) / area_c
    # Par 1 (sobreposto sem lacuna): (0,0,200,100) vs (100,0,300,100) -> inter=10k, union=30k, C=30k
    iou1, true_giou1 = box_iou_giou((0.0, 0.0, 200.0, 100.0), (100.0, 0.0, 300.0, 100.0))
    buggy_giou1 = iou1 - (30000.0 - 10000.0) / 30000.0  # 1/3 - 2/3 = -1/3
    assert math.isclose(true_giou1, 1.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(buggy_giou1, -1.0 / 3.0, abs_tol=1e-12)
    # Par 2 (disjuntas encostadas): (0,0,200,100) vs (200,0,400,100) -> inter=0, union=40k, C=40k
    iou2, true_giou2 = box_iou_giou((0.0, 0.0, 200.0, 100.0), (200.0, 0.0, 400.0, 100.0))
    buggy_giou2 = iou2 - (40000.0 - 0.0) / 40000.0  # -1.0
    assert math.isclose(true_giou2, 0.0, abs_tol=1e-12)
    assert math.isclose(buggy_giou2, -1.0, abs_tol=1e-12)


def verify_ex_08() -> None:
    """Ex 8: Construct — indexacao M-RoPE 3D e mascara SFT em dialogo misto (imagem + video)."""
    coords: list[tuple[int, int, int]] = []
    labels_active: list[bool] = []
    # Bloco 1: 4 txt (sys+u1) -> m = 0..3
    for m in range(0, 4):
        coords.append((m, m, m))
        labels_active.append(False)
    # Bloco 2: img 1x2x3 (6 tok) a partir de m0=4 -> t=4, y in {4,5}, x in {4,5,6}; avanco=3 -> prox m0=7
    for r in range(2):
        for c in range(3):
            coords.append((4, 4 + r, 4 + c))
            labels_active.append(False)
    # Bloco 3: 3 txt (u1) -> m = 7..9
    for m in range(7, 10):
        coords.append((m, m, m))
        labels_active.append(False)
    # Bloco 4: 5 txt (a1 + EOS) -> m = 10..14
    for m in range(10, 15):
        coords.append((m, m, m))
        labels_active.append(True)
    # Bloco 5: video 3x2x2 (12 tok) a partir de m0=15 -> t in {15,16,17}, y,x in {15,16}; avanco=3 -> prox m0=18
    for dt in range(3):
        for r in range(2):
            for c in range(2):
                coords.append((15 + dt, 15 + r, 15 + c))
                labels_active.append(False)
    # Bloco 6: 2 txt (u2) -> m = 18..19
    for m in range(18, 20):
        coords.append((m, m, m))
        labels_active.append(False)
    # Bloco 7: 4 txt (a2 + EOS) -> m = 20..23
    for m in range(20, 24):
        coords.append((m, m, m))
        labels_active.append(True)

    assert len(coords) == 36
    assert coords[-1] == (23, 23, 23)
    assert 35 - 23 == 12  # indices economizados vs achatamento 1D (0..35)
    assert sum(labels_active) == 9
    assert math.isclose(sum(labels_active) / float(len(coords)), 0.25, abs_tol=1e-12)

    # (c) Caixa [500, 500, 999, 999] em Q=1000 sobre 84x56 px (W=84, H=56, super-patches 28x28)
    w_img, h_img = 84.0, 56.0
    x1 = (500 + 0.5) / 1000.0 * w_img
    y1 = (500 + 0.5) / 1000.0 * h_img
    x2 = (999 + 0.5) / 1000.0 * w_img
    y2 = (999 + 0.5) / 1000.0 * h_img
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)  # (63.0, 42.0)
    col_sp, row_sp = int(cx // 28.0), int(cy // 28.0)  # (2, 1)
    assert (row_sp, col_sp) == (1, 2)
    sp_coord = (4, 4 + row_sp, 4 + col_sp)  # (4, 5, 6)
    first_a1_coord = (10, 10, 10)
    rel = tuple(a - b for a, b in zip(first_a1_coord, sp_coord))
    assert rel == (6, 5, 4)

    # Verificacao PyTorch de reducao 1D nos blocos textuais
    torch.manual_seed(8)
    x_seq = torch.randn(1, 2, 36, 128, dtype=torch.float64)
    pos_3d = torch.tensor(coords, dtype=torch.long).T  # (3, 36)
    out_3d = apply_mrope_3d_indexed(
        x_seq, pos_3d, list(range(0, 16)), list(range(16, 40)), list(range(40, 64))
    )
    # Verifica bloco 4 (indices 13..17 na sequencia -> posicoes 10..14)
    out_1d_b4 = apply_rope_1d(x_seq[:, :, 13:18, :], torch.arange(10, 15))
    assert torch.allclose(out_3d[:, :, 13:18, :], out_1d_b4, atol=1e-12)


def verify_ex_09() -> float:
    """Ex 9: Cadeia de variacao no video-token-budget-lab + SlowFast em videoaula."""
    # (a) Preset Aula 10 min (0,5 FPS, 4x): 600s, 0.5 FPS, 256 tok, pool=4
    res_a = compute_video_token_budget(600, 0.5, 256, 4)
    assert (res_a["frames"], res_a["eff_frames"], res_a["total_tokens"]) == (300.0, 75.0, 19200.0)
    assert math.isclose(round(res_a["w32_ratio"] * 100.0, 2), 58.59, abs_tol=1e-2)
    assert math.isclose(res_a["kv_gib"], 2.34375, abs_tol=1e-12)

    # (b) Elevar N_v' para 512 e alternar para Fusao temporal 2x (Qwen2-VL)
    res_b = compute_video_token_budget(600, 0.5, 512, 2)
    assert (res_b["frames"], res_b["eff_frames"], res_b["total_tokens"]) == (300.0, 150.0, 76800.0)
    assert math.isclose(round(res_b["w32_ratio"] * 100.0, 2), 234.38, abs_tol=1e-2)
    assert math.isclose(round(res_b["w128_ratio"] * 100.0, 2), 58.59, abs_tol=1e-2)
    expected = round(res_b["kv_gib"], 3)  # 9.375 GiB
    assert math.isclose(expected, 9.375, abs_tol=1e-12)

    # (c) SlowFast explicito: alpha=10 -> 30 Slow x 512 + 270 Fast x 32 = 24_000
    n_sf = 30 * 512 + 270 * 32
    kv_sf_gib = n_sf / float(TOKENS_PER_GIB_KV)  # 2.9296875 GiB
    assert n_sf == 24_000
    assert math.isclose(round(100.0 * n_sf / float(WINDOW_32K), 2), 73.24, abs_tol=1e-2)
    assert math.isclose(round(kv_sf_gib, 2), 2.93, abs_tol=1e-2)

    # (d) Preset Acao rapida 2 min (4 FPS, 1x) vs 4x
    res_d1 = compute_video_token_budget(120, 4.0, 256, 1)
    res_d4 = compute_video_token_budget(120, 4.0, 256, 4)
    assert (res_d1["total_tokens"], res_d1["kv_gib"]) == (122880.0, 15.0)
    assert (res_d4["total_tokens"], res_d4["kv_gib"]) == (30720.0, 3.75)
    assert math.isclose(res_d1["kv_gib"] - res_d4["kv_gib"], 11.25, abs_tol=1e-12)

    # Traps para expected = 9.375 GiB
    trap_pool1 = compute_video_token_budget(600, 0.5, 512, 1)["kv_gib"]  # 18.75
    trap_pool4 = compute_video_token_budget(600, 0.5, 512, 4)["kv_gib"]  # 4.6875
    trap_dec_gb = round((76800 * KV_BYTES_PER_TOKEN) / 1e9, 3)           # 10.066
    trap_preset_a = round(res_a["kv_gib"], 4)                            # 2.3438
    assert (trap_pool1, trap_pool4, trap_dec_gb, trap_preset_a) == (
        18.75,
        4.6875,
        10.066,
        2.3438,
    )
    _assert_disjoint_intervals(
        "pratica-parte-04-ex-09",
        expected=expected,
        tol_abs=0.02,
        traps=[
            (trap_pool1, 0.05),
            (trap_pool4, 0.02),
            (trap_dec_gb, 0.05),
            (trap_preset_a, 0.02),
        ],
    )
    return expected


def verify_ex_10() -> None:
    """Ex 10: Claim eval — translacao M-RoPE + texto fixo (V), reindexacao temporal (F), GRPO k=1 (V)."""
    # (a) Teste numerico PyTorch de translacao (12, 4, 9) no video com texto fixo em m=50
    torch.manual_seed(10)
    idx_t, idx_y, idx_x = list(range(0, 16)), list(range(16, 40)), list(range(40, 64))
    q = torch.randn(1, 2, 5, 128, dtype=torch.float64)  # 4 video + 1 texto
    k = torch.randn(1, 2, 5, 128, dtype=torch.float64)
    pos_a = torch.tensor([[0, 0, 1, 1, 50], [0, 1, 0, 1, 50], [0, 0, 1, 1, 50]])
    shift = torch.tensor([[12, 12, 12, 12, 0], [4, 4, 4, 4, 0], [9, 9, 9, 9, 0]])
    pos_b = pos_a + shift
    qa = apply_mrope_3d_indexed(q, pos_a, idx_t, idx_y, idx_x)
    ka = apply_mrope_3d_indexed(k, pos_a, idx_t, idx_y, idx_x)
    qb = apply_mrope_3d_indexed(q, pos_b, idx_t, idx_y, idx_x)
    kb = apply_mrope_3d_indexed(k, pos_b, idx_t, idx_y, idx_x)
    sa = qa @ ka.transpose(-2, -1)
    sb = qb @ kb.transpose(-2, -1)
    # Bloco video-video (4x4) e invariante; bloco texto->video (linha 4, cols 0..3) muda!
    assert torch.allclose(sa[:, :, :4, :4], sb[:, :, :4, :4], atol=1e-12)
    assert float((sa[:, :, 4, :4] - sb[:, :, 4, :4]).abs().max()) > 0.5

    # (c) GRPO binario G=8: k=1 vs k=4
    for g_sz, k_hit, exp_hit, exp_miss in [
        (8, 1, math.sqrt(7.0), -1.0 / math.sqrt(7.0)),
        (8, 4, 1.0, -1.0),
    ]:
        rews = [1.0] * k_hit + [0.0] * (g_sz - k_hit)
        mr = sum(rews) / float(g_sz)
        sr = math.sqrt(sum((r - mr) ** 2 for r in rews) / float(g_sz))
        assert math.isclose((1.0 - mr) / sr, exp_hit, abs_tol=1e-12)
        assert math.isclose((0.0 - mr) / sr, exp_miss, abs_tol=1e-12)
    assert math.isclose(round(math.sqrt(7.0), 4), 2.6458, abs_tol=1e-4)
    assert math.isclose(round(-1.0 / math.sqrt(7.0), 4), -0.3780, abs_tol=1e-4)


def verify_ex_11() -> float:
    """Ex 11: Synthesis — FLOPs de forward, KV cache e memoria LoRA em video SFT no Prisma-8B."""
    # D=40s, 2 FPS -> Tf=80; Conv 3D Pt=2 -> Gt=40; 448x448 (Nv=1024 -> Nv'=256); T_txt=256
    t_f, g_t = 80, 40
    n_vid = g_t * 256  # 10_240
    t_tot = n_vid + 256  # 10_496
    assert (t_f, g_t, n_vid, t_tot) == (80, 40, 10_240, 10_496)
    assert math.isclose(round(100.0 * t_tot / T_STAR_PRISMA8B, 2), 39.42, abs_tol=1e-2)

    # (b) FLOPs forward (eta_mask = 1.0)
    f = vlm_video_forward_flops(40, 1024, n_vid, 256, eta_mask=1.0)
    assert math.isclose(round(f["c_vit"] / 1e12, 2), 38.95, abs_tol=1e-2)
    assert math.isclose(round(f["c_proj"] / 1e12, 2), 0.73, abs_tol=1e-2)
    assert math.isclose(round(f["c_llm_lin"] / 1e12, 2), 146.51, abs_tol=1e-2)
    assert math.isclose(round(f["c_llm_attn"] / 1e12, 2), 57.76, abs_tol=1e-2)
    expected = round(f["c_tot"] / 1e12, 2)  # 243.95 TFLOPs
    assert math.isclose(expected, 243.95, abs_tol=1e-12)

    # (c) KV cache (T_tot=10496) vs AdamW LoRA (r=32 LLM + proj + r=32 ViT 27 camadas)
    kv_gib = t_tot / float(TOKENS_PER_GIB_KV)  # 1.28125 GiB
    psi_tr = lora_llm_params(32) + PSI_PROJ + lora_vit_params(32, 27)  # 136_928_256
    m_adamw = adamw_memory_gib(psi_tr, PSI_VIT + PSI_LLM)  # 17.69 GiB
    assert math.isclose(kv_gib, 1.28125, abs_tol=1e-12)
    assert psi_tr == 136_928_256
    assert math.isclose(round(m_adamw, 2), 17.69, abs_tol=1e-12)

    # Traps para expected = 243.95 TFLOPs
    f_nopt = vlm_video_forward_flops(80, 1024, 20_480, 256, eta_mask=1.0)
    f_causal = vlm_video_forward_flops(40, 1024, n_vid, 256, eta_mask=0.5)
    f_globvit = vlm_video_forward_flops(1, 40 * 1024, n_vid, 256, eta_mask=1.0)
    trap_nopt = round(f_nopt["c_tot"] / 1e12, 2)         # 594.24
    trap_causal = round(f_causal["c_tot"] / 1e12, 2)     # 215.07
    trap_novit = round((f["c_tot"] - f["c_vit"]) / 1e12, 2)  # 205.00
    trap_globvit = round(f_globvit["c_tot"] / 1e12, 2)   # 447.46
    assert (trap_nopt, trap_causal, trap_novit, trap_globvit) == (
        594.24,
        215.07,
        205.00,
        447.46,
    )
    _assert_disjoint_intervals(
        "pratica-parte-04-ex-11",
        expected=expected,
        tol_abs=0.20,
        traps=[
            (trap_nopt, 0.50),
            (trap_causal, 0.15),
            (trap_novit, 0.15),
            (trap_globvit, 0.50),
        ],
    )
    return expected


def verify_ex_12() -> None:
    """Ex 12: Critique — auditoria de 4 decisoes industriais (ingestao, letterbox/ANLS, M-RoPE, GRPO)."""
    # Decisao A: 1920x1080 -> 224x224 letterbox
    scale = 224.0 / 1920.0
    h_active = 1080.0 * scale  # 126.0 px
    pad_top = (224.0 - h_active) / 2.0  # 49.0 px
    h_dig_ef = 18.0 * scale  # 2.10 px << 8 px
    assert math.isclose(h_active, 126.0, abs_tol=1e-12)
    assert math.isclose(pad_top, 49.0, abs_tol=1e-12)
    assert math.isclose(h_dig_ef, 2.10, abs_tol=1e-12)

    # Decisao B: caixa no topo [0, 108] e no centro [486, 594] sem descontar letterbox
    top_y1 = (pad_top + 0.0 * scale) / 224.0 * 1080.0   # 236.25
    top_y2 = (pad_top + 108.0 * scale) / 224.0 * 1080.0  # 297.00
    iou_top, _ = box_iou_giou((0.0, top_y1, 100.0, top_y2), (0.0, 0.0, 100.0, 108.0))
    assert math.isclose(top_y1, 236.25, abs_tol=1e-12)
    assert math.isclose(top_y2, 297.00, abs_tol=1e-12)
    assert math.isclose(iou_top, 0.0, abs_tol=1e-12)

    ctr_y1 = (pad_top + 486.0 * scale) / 224.0 * 1080.0  # 509.625
    ctr_y2 = (pad_top + 594.0 * scale) / 224.0 * 1080.0  # 570.375
    iou_ctr, _ = box_iou_giou((0.0, ctr_y1, 100.0, ctr_y2), (0.0, 486.0, 100.0, 594.0))
    assert math.isclose(iou_ctr, 0.5625, abs_tol=1e-12)
    # ANLS em "482" vs "982"
    assert math.isclose(anls_score("982", "482", threshold=0.5), 2.0 / 3.0, abs_tol=1e-12)

    # Decisao C: frequencias locais vs globais e avanco de indice
    w16_global = 10000.0 ** (-32.0 / 128.0)  # 0.1
    w40_global = 10000.0 ** (-80.0 / 128.0)  # 0.003162277...
    assert math.isclose(1.0 / w16_global, 10.0, abs_tol=1e-12)
    assert math.isclose(round(1.0 / w40_global, 1), 316.2, abs_tol=0.1)
    assert 300 * 64 - 300 == 18_900

    # Especificacao corrigida SlowFast: 300s @ 1 FPS, alpha=10 -> 30 Slow (1008x560, Nv'=720) + 270 Fast (32)
    h_corr, w_corr = 560, 1008
    h_dig_corr = 18.0 * (h_corr / 1080.0)  # 9.33 px >= 8 px
    n_alta = (h_corr // 28) * (w_corr // 28)  # 20 * 36 = 720
    n_vid_corr = 30 * n_alta + 270 * 32       # 30_240 <= 32_768
    assert math.isclose(round(h_dig_corr, 2), 9.33, abs_tol=1e-2)
    assert n_alta == 720 and n_vid_corr == 30_240
    assert WINDOW_32K - n_vid_corr == 2_528


def verify_ex_13() -> None:
    """Ex 13: Construct — limiar mDPO s > b/2, GRPO binario G_min e M-RoPE 3D intercalado."""
    # (a) Fronteira s = b/2 no mDPO: G_vis = 1 + e^(-beta*b/2) + sig(delta - beta*b/2)/sig(beta*b/2)
    beta, b, delta = 0.30, 3.0, MDPO_WIDGET_DELTA
    s = b / 2.0
    res = compute_visual_preference("mdpo", beta, b, s)
    assert math.isclose(res["mdpo_eff_margin"], 0.0, abs_tol=1e-12)
    assert math.isclose(res["mdpo_p_hal"], 0.5, abs_tol=1e-12)
    g_formula = 1.0 + math.exp(-0.5 * beta * b) + (
        stable_sigmoid(delta - 0.5 * beta * b) / stable_sigmoid(0.5 * beta * b)
    )
    assert math.isclose(res["sens_gain"], g_formula, abs_tol=1e-12)
    assert math.isclose(round(g_formula, 4), 2.3748, abs_tol=1e-4)
    assert g_formula > 1.0 + math.exp(-0.5 * beta * b)

    # (b) Menor G com P_colapso(G, 0.10) = 0.10^G + 0.90^G <= 0.25 -> G = 14
    p_col_13 = (0.10 ** 13) + (0.90 ** 13)
    p_col_14 = (0.10 ** 14) + (0.90 ** 14)
    assert p_col_13 > 0.25 and p_col_14 <= 0.25
    assert math.isclose(round(p_col_13, 4), 0.2542, abs_tol=1e-4)
    assert math.isclose(round(p_col_14, 4), 0.2288, abs_tol=1e-4)

    # (c) M-RoPE 3D intercalado vs contiguo: ambos reduzem identicamente ao RoPE 1D no texto!
    idx_t_cont = list(range(0, 16))
    idx_y_cont = list(range(16, 40))
    idx_x_cont = list(range(40, 64))

    idx_t_str = list(range(0, 64, 4))  # 16 pares: 0, 4, 8, ..., 60
    rem = [k for k in range(64) if k not in idx_t_str]  # 48 pares
    idx_y_str = rem[0::2]  # 24 pares
    idx_x_str = rem[1::2]  # 24 pares
    assert (len(idx_t_str), len(idx_y_str), len(idx_x_str)) == (16, 24, 24)

    torch.manual_seed(13)
    x_txt = torch.randn(1, 2, 12, 128, dtype=torch.float64)
    m = torch.arange(12)
    pos_txt = torch.stack((m, m, m), dim=0)
    ref_1d = apply_rope_1d(x_txt, m)
    out_cont = apply_mrope_3d_indexed(x_txt, pos_txt, idx_t_cont, idx_y_cont, idx_x_cont)
    out_str = apply_mrope_3d_indexed(x_txt, pos_txt, idx_t_str, idx_y_str, idx_x_str)
    assert torch.allclose(out_cont, ref_1d, atol=1e-12)
    assert torch.allclose(out_str, ref_1d, atol=1e-12)

    w15 = 10000.0 ** (-30.0 / 128.0)   # 0.11548 -> periodo 54.41 quadros
    w60 = 10000.0 ** (-120.0 / 128.0)  # 0.0001778 -> periodo 35_332.9 quadros
    assert math.isclose(round(w15, 5), 0.11548, abs_tol=1e-5)
    assert math.isclose(round(2.0 * math.pi / w15, 2), 54.41, abs_tol=1e-2)
    assert math.isclose(round(w60, 6), 0.000178, abs_tol=1e-6)
    assert math.isclose(round(2.0 * math.pi / w60, 1), 35332.9, abs_tol=0.1)


def verify_ex_14() -> None:
    """Ex 14: Fronteira da Parte IV — Projeto ponta a ponta (SFT, SlowFast, mDPO, GRPO, M-RoPE)."""
    # (a) Mistura SFT e memoria AdamW (LoRA r=16 LLM + conector pleno + LoRA r=16 12 camadas ViT)
    fs = [0.30, 0.25, 0.30, 0.15]
    ls = [6.0, 48.0, 160.0, 140.0]
    prods = [f * l for f, l in zip(fs, ls)]  # [1.8, 12.0, 48.0, 21.0]
    l_tot = sum(prods)  # 82.8
    w_toks = [100.0 * p / l_tot for p in prods]
    assert math.isclose(l_tot, 82.8, abs_tol=1e-12)
    assert [round(w, 2) for w in w_toks] == [2.17, 14.49, 57.97, 25.36]

    psi_tr = lora_llm_params(16) + PSI_PROJ + lora_vit_params(16, 12)  # 81_459_200
    m_adamw = adamw_memory_gib(psi_tr, PSI_VIT + PSI_LLM)  # 16.86 GiB
    headroom = 80.0 - m_adamw  # 63.14 GiB
    assert psi_tr == 81_459_200
    assert math.isclose(round(m_adamw, 2), 16.86, abs_tol=1e-12)
    assert math.isclose(round(headroom, 2), 63.14, abs_tol=1e-12)

    # (b) SlowFast em 1920x1080 (hx_orig=16, exigir >= 8) -> H_min=540 -> H_ef=560, W_ef=1008
    h_min = 1080.0 * (8.0 / 16.0)  # 540.0
    h_ef = math.ceil(h_min / 28.0) * 28  # 20 * 28 = 560
    w_ef = round((h_ef * 16.0 / 9.0) / 28.0) * 28  # 36 * 28 = 1008
    n_alta = (h_ef // 28) * (w_ef // 28)  # 720
    # 300s @ 1 FPS, alpha=12 -> 25 Slow x 720 + 275 Fast x 32 = 26_800
    n_vid = 25 * n_alta + 275 * 32  # 26_800
    rem_32k = WINDOW_32K - n_vid    # 5_968
    kv_gib = n_vid / float(TOKENS_PER_GIB_KV)  # 3.271484375 GiB
    assert (h_ef, w_ef, n_alta, n_vid, rem_32k) == (560, 1008, 720, 26_800, 5_968)
    assert math.isclose(round(kv_gib, 2), 3.27, abs_tol=1e-2)
    assert math.isclose(1920.0 / 2000.0, 0.96, abs_tol=1e-12)
    assert math.isclose(1080.0 / 2000.0, 0.54, abs_tol=1e-12)

    # (c) mDPO beta=0.20, delta=0.40, log(pi/ref) = (-1.0, -11.0, -1.0)
    r_w, r_l, r_wc = 0.20 * (-1.0), 0.20 * (-11.0), 0.20 * (-1.0)  # -0.2, -2.2, -0.2
    l_dpo = softplus(-(r_w - r_l))       # softplus(-2.0) = 0.1269
    l_copo = softplus(-(r_w - r_wc))     # ln(2) = 0.6931
    l_anc = softplus(-(r_w - 0.40))      # softplus(+0.6) = 1.0375
    l_mdpo = l_dpo + l_copo + l_anc      # 1.8576
    gain = (
        stable_sigmoid(-(r_w - r_l))
        + stable_sigmoid(-(r_w - r_wc))
        + stable_sigmoid(-(r_w - 0.40))
    ) / stable_sigmoid(-(r_w - r_l))     # 10.61x
    assert math.isclose(round(l_dpo, 4), 0.1269, abs_tol=1e-4)
    assert math.isclose(round(l_copo, 4), 0.6931, abs_tol=1e-4)
    assert math.isclose(round(l_anc, 4), 1.0375, abs_tol=1e-4)
    assert math.isclose(round(l_mdpo, 4), 1.8576, abs_tol=1e-4)
    assert math.isclose(round(gain, 2), 10.61, abs_tol=1e-2)

    # GRPO colapso sob p=0.15: G=4 vs G=8
    p_col_4 = (0.15 ** 4) + (0.85 ** 4)  # 52.25%
    p_col_8 = (0.15 ** 8) + (0.85 ** 8)  # 27.25%
    assert math.isclose(round(p_col_4 * 100.0, 2), 52.25, abs_tol=1e-2)
    assert math.isclose(round(p_col_8 * 100.0, 2), 27.25, abs_tol=1e-2)

    # (d) M-RoPE 3D e cruzamento quadratico T_tot vs T*
    # max(G_t=300, G_h'=20, G_w'=36) = 300 -> avanco de 300 posicoes (poupa 26_500 indices!)
    assert max(300, 20, 36) == 300
    assert n_vid - 300 == 26_500
    t_tot = n_vid + 512  # 27_312
    ratio_tstar = t_tot / T_STAR_PRISMA8B  # 1.0258 > 1
    assert t_tot == 27_312
    assert math.isclose(round(ratio_tstar, 4), 1.0258, abs_tol=1e-4)
    assert t_tot > T_STAR_PRISMA8B


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-04.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    verify_ex_03()
    ex04_val = verify_ex_04()
    verify_ex_05()
    ex06_val = verify_ex_06()
    verify_ex_07()
    verify_ex_08()
    ex09_val = verify_ex_09()
    verify_ex_10()
    ex11_val = verify_ex_11()
    verify_ex_12()
    verify_ex_13()
    verify_ex_14()

    validate_env_numeric_checks(
        {
            "pratica-parte-04-ex-01": ex01_val,
            "pratica-parte-04-ex-02": ex02_val,
            "pratica-parte-04-ex-04": ex04_val,
            "pratica-parte-04-ex-06": ex06_val,
            "pratica-parte-04-ex-09": ex09_val,
            "pratica-parte-04-ex-11": ex11_val,
        }
    )
    print("pratica_parte_04_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
