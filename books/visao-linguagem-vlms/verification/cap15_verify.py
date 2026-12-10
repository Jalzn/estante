from __future__ import annotations

import json
import math
import os
import torch


# Constantes congeladas do Prisma-8B (cap00, cap01, cap06, cap10)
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
BYTES_BF16 = 2
KV_BYTES_PER_TOKEN = 2 * L_LLM * N_KV * D_K * BYTES_BF16  # 131_072 B = 128 KiB
KV_KIB_PER_TOKEN = KV_BYTES_PER_TOKEN // 1024             # 128 KiB
TOKENS_PER_GIB = (1024 * 1024) // KV_KIB_PER_TOKEN        # 8192 tokens/GiB
CTX_WINDOW_32K = 32768

N_VIT_PATCH = PATCH_P * PATCH_P * CHANS_C * D_V
N_VIT_BLOCKS = L_V * (4 * D_V * D_V + 2 * D_V * D_FF_V)
N_VIT_MAT = N_VIT_PATCH + N_VIT_BLOCKS
N_PROJ_MAT = 4 * D_V * D_LLM + D_LLM * D_LLM
N_LLM_MAT = L_LLM * (2 * D_LLM * D_LLM + 2 * D_LLM * D_KV + 3 * D_LLM * D_FF_LLM)


def _check_intervals_disjoint(
    label: str,
    expected: float,
    tol_exp: float,
    traps: list[tuple[float, float]],
) -> None:
    """Garante disjuncao estrita entre [expected +- tol] e todos os traps."""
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


def apply_mrope_3d(
    x: torch.Tensor,
    pos_3d: torch.Tensor,
    sections: tuple[int, int, int] = (32, 48, 48),
    theta: float = 10000.0,
) -> torch.Tensor:
    d_k = x.shape[-1]
    assert sum(sections) == d_k and all(s % 2 == 0 for s in sections)
    pair_secs = tuple(s // 2 for s in sections)
    inv_freq = 1.0 / (theta ** (torch.arange(0, d_k, 2, dtype=x.dtype) / d_k))
    freq_t, freq_y, freq_x = inv_freq.split(pair_secs)
    ang_t = torch.outer(pos_3d[0].to(x.dtype), freq_t)
    ang_y = torch.outer(pos_3d[1].to(x.dtype), freq_y)
    ang_x = torch.outer(pos_3d[2].to(x.dtype), freq_x)
    angles = torch.cat((ang_t, ang_y, ang_x), dim=-1)[None, None, :, :]
    return rotate_pairs(x, angles.cos(), angles.sin())


def _mrope3d_matrix(
    t: float,
    y: float,
    x: float,
    sections: tuple[int, int, int],
    theta: float = 10000.0,
) -> torch.Tensor:
    d_k = sum(sections)
    R = torch.zeros((d_k, d_k), dtype=torch.float64)
    p_t, p_y, p_x = sections[0] // 2, sections[1] // 2, sections[2] // 2
    for k in range(d_k // 2):
        omega = theta ** (-2.0 * k / d_k)
        if k < p_t:
            coord = t
        elif k < p_t + p_y:
            coord = y
        else:
            coord = x
        ang = coord * omega
        c, s = math.cos(ang), math.sin(ang)
        R[2 * k, 2 * k] = c
        R[2 * k, 2 * k + 1] = -s
        R[2 * k + 1, 2 * k] = s
        R[2 * k + 1, 2 * k + 1] = c
    return R


def verify_section_1_hook_and_lab() -> None:
    """Valida Fratura Produtiva, Eq. (15.1) e presets do laboratorio video-token-budget-lab."""
    assert KV_BYTES_PER_TOKEN == 131072
    assert KV_KIB_PER_TOKEN == 128
    assert TOKENS_PER_GIB == 8192

    # Gancho: 2 min (120 s) a 30 FPS, 256 tokens/quadro, s_t = 1
    tf_hook = 120 * 30
    n_vid_hook = tf_hook * 256
    kv_gib_hook = n_vid_hook / TOKENS_PER_GIB
    assert tf_hook == 3600
    assert n_vid_hook == 921600
    assert math.isclose(kv_gib_hook, 112.5, abs_tol=1e-12)
    assert math.isclose(n_vid_hook / CTX_WINDOW_32K, 28.125, abs_tol=1e-12)

    # Limite imagem estatica (T_f = 1, s_t = 1)
    assert math.ceil(1 / 1) * 256 == 256

    # Presets do laboratorio (N_v' = 256)
    presets = [
        ("Clipe curto 1 min (1 FPS, 2x)", 60, 1.0, 2, 7680, 23.4375, 0.9375),
        ("Aula 10 min (0,5 FPS, 4x)", 600, 0.5, 4, 19200, 58.59375, 2.34375),
        ("Acao rapida 2 min (4 FPS, 1x)", 120, 4.0, 1, 122880, 375.0, 15.0),
    ]
    for name, dur, fps, st, exp_tok, exp_pct, exp_gib in presets:
        tf = int(math.floor(dur * fps))
        n_vid = math.ceil(tf / st) * 256
        pct = 100.0 * n_vid / CTX_WINDOW_32K
        gib = n_vid / TOKENS_PER_GIB
        assert n_vid == exp_tok, f"{name}: {n_vid} != {exp_tok}"
        assert math.isclose(pct, exp_pct, abs_tol=1e-9), f"{name}: {pct} != {exp_pct}"
        assert math.isclose(gib, exp_gib, abs_tol=1e-9), f"{name}: {gib} != {exp_gib}"


def verify_section_2_compression_and_checkpoint() -> None:
    """Valida Eq. (15.2) (Conv 3D + PatchMerger e SlowFast) e checkpoint 1."""
    # Conv 3D (P_t = 2) + PatchMerger 2x2 (m = 2): 8x tokens, 64x pares
    pt, m = 2, 2
    assert pt * (m**2) == 8
    assert (pt * (m**2)) ** 2 == 64

    # Exemplo imediato da Eq. (15.2): SlowFast T_f = 300, alpha = 4, N_alta = 256, N_baixa = 16
    tf = 300
    alpha = 4
    t_slow = math.ceil(tf / alpha)
    t_fast = tf - t_slow
    assert t_slow == 75 and t_fast == 225
    n_sf = t_slow * 256 + t_fast * 16
    n_full = tf * 256
    assert n_sf == 22800
    assert n_full == 76800
    savings_pct = 100.0 * (1.0 - n_sf / n_full)
    assert math.isclose(savings_pct, 70.3125, abs_tol=1e-9)

    # Checkpoint 1 (cap15-chk-espaco-vs-tempo): D = 64 s, teto 8192
    n_a = math.ceil((64 * 0.5) / 1) * 256
    n_b = math.ceil((64 * 4.0) / 2) * 64
    assert n_a == 8192 and n_b == 8192


def verify_section_3_mrope_theorem() -> None:
    """Valida Teorema cap15-thm-mrope-3d: reducao 1D, ortogonalidade e invariancia 3D."""
    torch.manual_seed(2026)
    sections = (32, 48, 48)
    d_k = sum(sections)
    assert d_k == 128

    # Origem (0, 0, 0) e identidade
    R0 = _mrope3d_matrix(0, 0, 0, sections)
    assert torch.allclose(R0, torch.eye(d_k, dtype=torch.float64), atol=1e-12)

    # Reducao exata ao RoPE 1D quando t = y = x = m
    for m_val in (0, 1, 5, 37):
        R_mrope = _mrope3d_matrix(m_val, m_val, m_val, sections)
        x_vec = torch.randn(1, 1, 1, d_k, dtype=torch.float64)
        out_1d = apply_rope_1d(x_vec, torch.tensor([m_val]))
        out_mat = (R_mrope @ x_vec.reshape(-1)).reshape(1, 1, 1, d_k)
        assert torch.allclose(out_mat, out_1d, atol=1e-12)

    # Ortogonalidade e identidade relativa R1^T R2 = R_{(dt, dy, dx)}
    t1, y1, x1 = 2, 3, 7
    t2, y2, x2 = 6, 8, 4
    st, sy, sx = 13, 19, 23
    R1 = _mrope3d_matrix(t1, y1, x1, sections)
    R2 = _mrope3d_matrix(t2, y2, x2, sections)
    R_rel = _mrope3d_matrix(t2 - t1, y2 - y1, x2 - x1, sections)

    assert torch.allclose(R1.T @ R1, torch.eye(d_k, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(R1.T @ R2, R_rel, atol=1e-12)

    q = torch.randn(d_k, dtype=torch.float64)
    k = torch.randn(d_k, dtype=torch.float64)
    s_orig = float((R1 @ q) @ (R2 @ k))
    s_rel = float(q @ (R_rel @ k))
    R1_sh = _mrope3d_matrix(t1 + st, y1 + sy, x1 + sx, sections)
    R2_sh = _mrope3d_matrix(t2 + st, y2 + sy, x2 + sx, sections)
    s_shift = float((R1_sh @ q) @ (R2_sh @ k))
    assert math.isclose(s_orig, s_rel, abs_tol=1e-12)
    assert math.isclose(s_orig, s_shift, abs_tol=1e-12)
    assert math.isclose(float((R1 @ q).norm()), float(q.norm()), abs_tol=1e-12)


def verify_worked_example() -> None:
    """Valida Exemplo 15.1 (cap15-we-orcamento-mrope): 10 min no Prisma-8B e M-RoPE 3D d_k=128."""
    D = 600
    nv_prime = 256
    t_txt = 256

    # Regime A: 0,5 FPS, 4x
    tf_a = int(D * 0.5)
    n_vid_a = (tf_a // 4) * nv_prime
    t_tot_a = n_vid_a + t_txt
    assert tf_a == 300 and n_vid_a == 19200 and t_tot_a == 19456
    assert math.isclose(100.0 * n_vid_a / CTX_WINDOW_32K, 58.59375, abs_tol=1e-9)
    assert math.isclose(100.0 * t_tot_a / CTX_WINDOW_32K, 59.375, abs_tol=1e-9)
    assert math.isclose(n_vid_a / TOKENS_PER_GIB, 2.34375, abs_tol=1e-12)
    assert math.isclose(t_tot_a / TOKENS_PER_GIB, 2.375, abs_tol=1e-12)

    # Regime B: 2 FPS, 1x
    tf_b = int(D * 2.0)
    n_vid_b = (tf_b // 1) * nv_prime
    t_tot_b = n_vid_b + t_txt
    assert tf_b == 1200 and n_vid_b == 307200 and t_tot_b == 307456
    assert n_vid_b // n_vid_a == 16
    assert math.isclose(100.0 * n_vid_b / CTX_WINDOW_32K, 937.5, abs_tol=1e-9)
    assert math.isclose(100.0 * t_tot_b / CTX_WINDOW_32K, 938.28125, abs_tol=1e-9)
    assert math.isclose(n_vid_b / TOKENS_PER_GIB, 37.5, abs_tol=1e-12)
    assert math.isclose(t_tot_b / TOKENS_PER_GIB, 37.53125, abs_tol=1e-12)

    # Passo 3: fronteiras de frequencia em d_k = 128, theta = 10000, m = 5
    d_k = 128
    theta = 10000.0
    w0 = theta ** (-2.0 * 0 / d_k)
    w16 = theta ** (-2.0 * 16 / d_k)
    w40 = theta ** (-2.0 * 40 / d_k)
    assert math.isclose(w0, 1.0, abs_tol=1e-12)
    assert math.isclose(w16, 0.1, abs_tol=1e-12)
    assert math.isclose(w40, 10.0 ** (-2.5), abs_tol=1e-12)

    assert math.isclose(math.cos(5.0 * w0), 0.2836621855, abs_tol=1e-6)
    assert math.isclose(math.sin(5.0 * w0), -0.9589242747, abs_tol=1e-6)
    assert math.isclose(math.cos(5.0 * w16), 0.8775825619, abs_tol=1e-6)
    assert math.isclose(math.sin(5.0 * w16), 0.4794255386, abs_tol=1e-6)
    assert math.isclose(math.cos(5.0 * w40), 0.9998750052, abs_tol=1e-6)
    assert math.isclose(math.sin(5.0 * w40), 0.0158107294, abs_tol=1e-6)

    # Passo 4 (faded): (2, 3, 7) e (6, 8, 7) -> (dt, dy, dx) = (4, 5, 0)
    R_rel = _mrope3d_matrix(6 - 2, 8 - 3, 7 - 7, (32, 48, 48), theta=theta)
    ang_y_k16 = 5.0 * w16
    assert math.isclose(ang_y_k16, 0.5, abs_tol=1e-12)
    assert math.isclose(float(R_rel[32, 32]), math.cos(0.5), abs_tol=1e-12)
    assert math.isclose(float(R_rel[32, 33]), -math.sin(0.5), abs_tol=1e-12)
    # Bloco x (dimensoes 80..127) e identidade I_48
    assert torch.allclose(R_rel[80:, 80:], torch.eye(48, dtype=torch.float64), atol=1e-12)


def verify_codewalk_logic() -> None:
    """Audita o codewalk cap15-code-mrope-3d em float64 e float32."""
    for dtype, atol in ((torch.float64, 1e-12), (torch.float32, 1e-5)):
        torch.manual_seed(15)
        B, h, d_k = 1, 4, 128
        sections = (32, 48, 48)

        # 1) Texto: t == y == x == m reduz identicamente ao RoPE 1D
        T_txt = 16
        x_txt = torch.randn(B, h, T_txt, d_k, dtype=dtype)
        m = torch.arange(T_txt)
        pos_txt = torch.stack((m, m, m), dim=0)
        out_1d = apply_rope_1d(x_txt, m)
        out_3d = apply_mrope_3d(x_txt, pos_txt, sections=sections)
        assert torch.allclose(out_3d, out_1d, atol=1e-6)
        assert (out_3d - out_1d).abs().max().item() <= atol

        # 2) Video: produto escalar invariante sob translacao 3D (5, 7, 11)
        gt, gh, gw = 3, 4, 4
        N_vid = gt * gh * gw
        q = torch.randn(B, h, N_vid, d_k, dtype=dtype)
        k = torch.randn(B, h, N_vid, d_k, dtype=dtype)
        tt, yy, xx = torch.meshgrid(
            torch.arange(gt), torch.arange(gh), torch.arange(gw), indexing="ij"
        )
        pos0 = torch.stack((tt.reshape(-1), yy.reshape(-1), xx.reshape(-1)), dim=0)
        pos1 = pos0 + torch.tensor([[5], [7], [11]])

        q0, k0 = apply_mrope_3d(q, pos0, sections), apply_mrope_3d(k, pos0, sections)
        q1, k1 = apply_mrope_3d(q, pos1, sections), apply_mrope_3d(k, pos1, sections)
        s0 = (q0 @ k0.transpose(-2, -1)) / (d_k**0.5)
        s1 = (q1 @ k1.transpose(-2, -1)) / (d_k**0.5)
        assert torch.allclose(s0, s1, atol=atol)
        assert torch.allclose(q0.norm(dim=-1), q.norm(dim=-1), atol=atol)
        if dtype == torch.float64:
            assert (out_3d - out_1d).abs().max().item() == 0.0
            assert (s0 - s1).abs().max().item() < 1e-12


def verify_ex_01() -> float:
    """Valida Exercicio 1 (cap15-ex-01) e disjuncao estrita do numeric_check."""
    D, fps, pt, m, P = 180, 2, 2, 2, 14
    H, W = 448, 672
    tf = D * fps
    slices = tf // pt
    nv_raw = (H // P) * (W // P)
    nv_merged = nv_raw // (m**2)
    n_vid = slices * nv_merged
    kv_gib = n_vid / TOKENS_PER_GIB

    assert tf == 360 and slices == 180
    assert nv_raw == 1536 and nv_merged == 384
    assert n_vid == 69120
    assert math.isclose(kv_gib, 8.4375, abs_tol=1e-12)

    # Traps exatos
    trap_no_pt = (tf * nv_merged) / TOKENS_PER_GIB          # 16.875
    trap_no_pm = (slices * nv_raw) / TOKENS_PER_GIB         # 33.75
    trap_decimal_gb = (n_vid * KV_BYTES_PER_TOKEN) / 1e9    # 9.05969664
    trap_no_kv2 = kv_gib / 2.0                              # 4.21875

    assert math.isclose(trap_no_pt, 16.875, abs_tol=1e-9)
    assert math.isclose(trap_no_pm, 33.75, abs_tol=1e-9)
    assert math.isclose(trap_decimal_gb, 9.05969664, abs_tol=1e-6)
    assert math.isclose(trap_no_kv2, 4.21875, abs_tol=1e-9)

    _check_intervals_disjoint(
        "cap15-ex-01",
        expected=8.4375,
        tol_exp=0.02,
        traps=[
            (16.875, 0.02),
            (33.75, 0.02),
            (9.0597, 0.05),
            (4.21875, 0.02),
        ],
    )
    # Sanity check: 8x sem compressao = 67.5 GiB
    assert math.isclose(8.0 * kv_gib, 67.5, abs_tol=1e-12)
    return kv_gib


def verify_ex_02() -> None:
    """Valida Exercicio 2 (cap15-ex-02): cadeia de variacao M-RoPE 3D em d_k = 6."""
    theta = 64.0
    sections = (2, 2, 2)
    q = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    k = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 0.0], dtype=torch.float64)

    # Frequencias exatas: 1, 1/4, 1/16
    freqs = [theta ** (-2.0 * idx / 6.0) for idx in range(3)]
    assert math.isclose(freqs[0], 1.0, abs_tol=1e-12)
    assert math.isclose(freqs[1], 0.25, abs_tol=1e-12)
    assert math.isclose(freqs[2], 0.0625, abs_tol=1e-12)

    def score_exact(t1: int, y1: int, x1: int, t2: int, y2: int, x2: int) -> float:
        R1 = _mrope3d_matrix(t1, y1, x1, sections, theta=theta)
        R2 = _mrope3d_matrix(t2, y2, x2, sections, theta=theta)
        return float((R1 @ q) @ (R2 @ k))

    def score_closed(dt: int, dy: int, dx: int) -> float:
        return -math.sin(dt) + math.cos(dy / 4.0) + math.cos(dx / 16.0)

    # (b) Texto m1=4, m2=6
    sb = score_exact(4, 4, 4, 6, 6, 6)
    assert math.isclose(sb, score_closed(2, 2, 2), abs_tol=1e-12)
    assert math.isclose(sb, 0.960483, abs_tol=1e-5)

    # Conferencia contra RoPE 1D direto
    q_1d = apply_rope_1d(q.reshape(1, 1, 1, 6), torch.tensor([4]), theta=theta)
    k_1d = apply_rope_1d(k.reshape(1, 1, 1, 6), torch.tensor([6]), theta=theta)
    assert math.isclose(float((q_1d * k_1d).sum()), sb, abs_tol=1e-12)

    # (c) Imagem estatica (10, 2, 3) e (10, 6, 11)
    sc = score_exact(10, 2, 3, 10, 6, 11)
    assert math.isclose(sc, score_closed(0, 4, 8), abs_tol=1e-12)
    assert math.isclose(sc, 1.417885, abs_tol=1e-5)

    # (d) Video com dt = 2 e translacao (+5, +7, +9)
    sd = score_exact(10, 2, 3, 12, 6, 11)
    sd_shift = score_exact(15, 9, 12, 17, 13, 20)
    assert math.isclose(sd, score_closed(2, 4, 8), abs_tol=1e-12)
    assert math.isclose(sd, 0.508587, abs_tol=1e-5)
    assert math.isclose(sd - sc, -math.sin(2.0), abs_tol=1e-12)
    assert math.isclose(sd, sd_shift, abs_tol=1e-12)

    # Sanity check em (0, 0, 0)
    assert math.isclose(score_closed(0, 0, 0), float(q @ k), abs_tol=1e-12)
    assert math.isclose(float(q @ k), 2.0, abs_tol=1e-12)


def verify_ex_03() -> None:
    """Valida Exercicio 3 (cap15-ex-03): claim_eval sobre frequencias e avanco posicional."""
    d_k, theta = 128, 10000.0
    w16_global = theta ** (-2.0 * 16 / d_k)  # 0.1
    w0_reset_y = theta ** (-2.0 * 0 / 48)    # 1.0
    w40_global = theta ** (-2.0 * 40 / d_k)  # 0.003162277...
    w0_reset_x = theta ** (-2.0 * 0 / 48)    # 1.0

    assert math.isclose(w16_global, 0.1, abs_tol=1e-12)
    assert math.isclose(w0_reset_y / w16_global, 10.0, abs_tol=1e-12)
    assert math.isclose(w0_reset_x / w40_global, 10.0**2.5, abs_tol=1e-9)

    # Segunda clausula: cubo (10, 16, 16)
    gt, gh, gw = 10, 16, 16
    assert gt * gh * gw == 2560
    assert max(gt, gh, gw) == 16
    assert gt * gh * gw - max(gt, gh, gw) == 2544


def verify_ex_04() -> float:
    """Valida Exercicio 4 (cap15-ex-04): SlowFast e disjuncao estrita do numeric_check."""
    tf, alpha = 480, 6
    t_slow = tf // alpha
    t_fast = tf - t_slow
    n_high = 256
    budget = 30080

    assert t_slow == 80 and t_fast == 400
    slow_tokens = t_slow * n_high
    rem_tokens = budget - slow_tokens
    assert slow_tokens == 20480 and rem_tokens == 9600
    assert rem_tokens % t_fast == 0
    n_low = rem_tokens // t_fast
    assert n_low == 24

    full_tokens = tf * n_high
    assert full_tokens == 122880
    r = budget / full_tokens
    red_tok = 100.0 * (1.0 - r)
    red_quad = 100.0 * (1.0 - r**2)
    assert math.isclose(red_tok, 75.5208333333, abs_tol=1e-6)
    assert math.isclose(red_quad, 94.0077039931, abs_tol=1e-6)

    # Traps
    assert math.isclose(rem_tokens / tf, 20.0, abs_tol=1e-12)
    assert math.isclose(budget / tf, 62.6666666667, abs_tol=1e-6)

    _check_intervals_disjoint(
        "cap15-ex-04",
        expected=24.0,
        tol_exp=0.5,
        traps=[
            (20.0, 0.5),
            (62.67, 0.5),
            (32.0, 0.5),
            (48.0, 0.5),
        ],
    )
    return float(n_low)


def verify_ex_05() -> None:
    """Valida Exercicio 5 (cap15-ex-05): FLOPs de video no Prisma-8B (interleaved cap10+cap06)."""
    D, fps, pt = 120, 2, 2
    tf = D * fps
    g_t = tf // pt
    nv_slice = 1024
    nvp_slice = 256
    t_txt = 256

    n_vid = g_t * nvp_slice
    t_tot = n_vid + t_txt
    t_star = N_LLM_MAT / (2.0 * L_LLM * D_LLM)
    assert tf == 240 and g_t == 120
    assert n_vid == 30720 and t_tot == 30976
    assert math.isclose(t_star, 26624.0, abs_tol=1e-12)
    assert t_tot > t_star

    # Fracao extra desprezada da Conv3d na patchificacao (~0.1645%)
    assert math.isclose(100.0 * N_VIT_PATCH / N_VIT_MAT, 0.16451234, abs_tol=1e-4)

    # FLOPs em TFLOPs
    c_vit_slice = 2.0 * N_VIT_MAT * nv_slice + 4.0 * L_V * (nv_slice**2) * D_V
    c_vit = g_t * c_vit_slice
    c_proj = 2.0 * N_PROJ_MAT * n_vid
    c_llm_lin = 2.0 * N_LLM_MAT * t_tot
    c_llm_quad = 4.0 * L_LLM * (t_tot**2) * D_LLM
    c_tot = c_vit + c_proj + c_llm_lin + c_llm_quad

    assert math.isclose(c_vit_slice / 1e12, 0.973719207936, abs_tol=1e-6)
    assert math.isclose(c_vit / 1e12, 116.85, abs_tol=0.01)
    assert math.isclose(c_proj / 1e12, 2.19, abs_tol=0.01)
    assert math.isclose(c_llm_lin / 1e12, 432.38, abs_tol=0.01)
    assert math.isclose(c_llm_quad / 1e12, 503.06, abs_tol=0.01)
    assert math.isclose(c_tot / 1e12, 1054.48, abs_tol=0.02)

    assert math.isclose(100.0 * c_vit / c_tot, 11.08, abs_tol=0.02)
    assert math.isclose(100.0 * c_proj / c_tot, 0.21, abs_tol=0.02)
    assert math.isclose(100.0 * c_llm_lin / c_tot, 41.00, abs_tol=0.02)
    assert math.isclose(100.0 * c_llm_quad / c_tot, 47.71, abs_tol=0.02)

    # Sanity check: C_LLM_quad / C_LLM_lin == T_tot / T*
    assert math.isclose(c_llm_quad / c_llm_lin, t_tot / t_star, abs_tol=1e-12)

    # Max FPS mantendo N_vid <= T* (com P_t = 2, N_v' = 256, D = 120 s)
    max_slices = int(t_star // nvp_slice)
    max_frames = max_slices * pt
    max_fps = max_frames / D
    assert max_slices == 104 and max_frames == 208
    assert math.isclose(max_fps, 26.0 / 15.0, abs_tol=1e-12)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap15.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_section_1_hook_and_lab()
    verify_section_2_compression_and_checkpoint()
    verify_section_3_mrope_theorem()
    verify_worked_example()
    verify_codewalk_logic()
    ex01_val = verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    ex04_val = verify_ex_04()
    verify_ex_05()

    validate_env_numeric_checks(
        {
            "cap15-ex-01": ex01_val,
            "cap15-ex-04": ex04_val,
        }
    )
    print("cap15_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
