from __future__ import annotations

import json
import math
import os
import numpy as np

KIB = 1024
MIB = 1024 ** 2
GIB = 1024 ** 3
TB_DEC = 1e12

# Especificações congeladas do Lumen-LM (Wave Rollup 3/4)
LUMEN_NANO = dict(L=4, d=128, h=4, n_kv=2, d_ff=384, V=512, tied=True)
LUMEN_7B = dict(L=32, d=4096, h=32, n_kv=8, d_ff=11008, V=32768, tied=False)
LUMEN_70B = dict(L=80, d=8192, h=64, n_kv=8, d_ff=28672, V=32768, tied=False)

H100_BF16_TFLOPS = 989.0
H100_HBM_BW_TBS = 3.35  # 3,35 TB/s (decimal, igual ao Cap. 10)


def matmul_f64(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Produto matricial em float64 sem avisos espúrios de BLAS em macOS Accelerate."""
    return np.einsum("ij,jk->ik", A, B, optimize=True)


def count_lumen_params(
    L: int, d: int, h: int, n_kv: int, d_ff: int, V: int, tied: bool = False
) -> dict[str, int]:
    d_k = d // h
    d_kv = n_kv * d_k
    gqa = 2 * d * d + 2 * d * d_kv
    ffn = 3 * d * d_ff
    n_lin_block = gqa + ffn
    n_lin = L * n_lin_block
    n_norm = L * 2 * d + d
    n_emb = (1 if tied else 2) * V * d
    psi = n_lin + n_norm + n_emb
    return {
        "d_k": d_k,
        "d_kv": d_kv,
        "n_lin": n_lin,
        "n_norm": n_norm,
        "n_emb": n_emb,
        "n_emb_norm": n_emb + n_norm,
        "psi": psi,
    }


def quant_sym_tensor(arr: np.ndarray, bits: int) -> np.ndarray:
    qmax = (1 << (bits - 1)) - 1
    amax = float(np.max(np.abs(arr)))
    if amax == 0.0:
        return np.zeros_like(arr)
    scale = amax / qmax
    q = np.clip(np.round(arr / scale), -qmax, qmax)
    return q * scale


def quant_affine_tensor(arr: np.ndarray, bits: int) -> tuple[np.ndarray, float, int]:
    qmax = (1 << bits) - 1
    xmin = float(np.min(arr))
    xmax = float(np.max(arr))
    scale = (xmax - xmin) / qmax
    zp = int(round(-xmin / scale))
    q = np.clip(np.round(arr / scale) + zp, 0, qmax)
    return (q - zp) * scale, scale, zp


def quant_sym_group(W: np.ndarray, bits: int, group_size: int = 32) -> np.ndarray:
    """Quantiza matriz W (d_in, d_out) simetricamente por grupos ao longo do eixo d_in."""
    d_in, d_out = W.shape
    assert d_in % group_size == 0
    qmax = (1 << (bits - 1)) - 1
    Wg = W.reshape(d_in // group_size, group_size, d_out)
    amax = np.max(np.abs(Wg), axis=1, keepdims=True)
    scale = np.where(amax > 0.0, amax / qmax, 1.0)
    q = np.clip(np.round(Wg / scale), -qmax, qmax)
    return (q * scale).reshape(d_in, d_out)


def nf4_levels() -> np.ndarray:
    """Os 16 níveis assimétricos oficiais do NF4 (Dettmers et al., 2023, Apêndice E) em [-1, 1]."""
    return np.array([
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ], dtype=np.float64)


def effective_bits(k: int, g: int, b_s: int = 16, b_z: int = 0) -> float:
    return k + (b_s + b_z) / g


def kv_bytes_per_token(L: int, n_kv: int, d_k: int, bits_per_elem: float) -> float:
    return 2.0 * L * n_kv * d_k * (bits_per_elem / 8.0)


def verify_section_1_math_and_snr() -> None:
    """Valida Eq. (18.1), Eq. (18.2) (s^2/12 e SQNR ~ 6,02k dB), Eq. (18.3) e NF4 vs INT4."""
    rng = np.random.default_rng(1801)
    for k in (4, 8):
        n_levels = 1 << k
        s = 2.0 / n_levels
        x = rng.uniform(-1.0, 1.0, size=200_000)
        q = np.clip(np.floor((x + 1.0) / s), 0, n_levels - 1)
        x_hat = -1.0 + (q + 0.5) * s
        var_emp = float(np.mean((x_hat - x) ** 2))
        var_th = (s ** 2) / 12.0
        assert abs(var_emp - var_th) / var_th < 0.02
        sqnr_db = 10.0 * math.log10((1.0 / 3.0) / var_th)
        expected_db = 20.0 * math.log10(2.0) * k
        assert abs(sqnr_db - expected_db) < 1e-12

    assert abs(20.0 * math.log10(2.0) - 6.020599913279624) < 1e-12
    assert abs(4.0 * 20.0 * math.log10(2.0) - 24.082399653118497) < 1e-12
    assert abs(8.0 * 20.0 * math.log10(2.0) - 48.16479930623699) < 1e-12
    assert abs(effective_bits(4, 128, 16, 0) - 4.125) < 1e-12
    assert abs(effective_bits(4, 128, 16, 16) - 4.25) < 1e-12
    assert abs(effective_bits(4, 128, 16, 4) - 4.15625) < 1e-12

    # Contraste NF4 vs INT4 simétrico em blocos de 64 pesos gaussianos N(0, 1)
    levels = nf4_levels()
    assert len(levels) == 16 and 0.0 in levels and levels[0] == -1.0 and levels[-1] == 1.0
    W_g = rng.normal(0.0, 1.0, size=(2000, 64))
    amax = np.max(np.abs(W_g), axis=1, keepdims=True)
    Wn = W_g / amax
    # INT4 simétrico (15 níveis)
    Wn_int4 = np.clip(np.round(Wn * 7.0), -7, 7) / 7.0
    mse_int4 = float(np.mean((W_g - Wn_int4 * amax) ** 2))
    # NF4 (16 quantis)
    idx = np.argmin(np.abs(Wn[:, :, None] - levels[None, None, :]), axis=-1)
    Wn_nf4 = levels[idx]
    mse_nf4 = float(np.mean((W_g - Wn_nf4 * amax) ** 2))
    assert mse_nf4 < 0.75 * mse_int4  # NF4 reduz o MSE em ~26,5% sobre pesos gaussianos


def verify_checkpoint_bits_grupo() -> float:
    """Valida cap18-chk-bits-grupo: INT4 afim g=64 com escala FP16 e ponto zero FP16."""
    b_ef = effective_bits(4, 64, 16, 16)
    assert abs(b_ef - 4.5) < 1e-12
    # Traps
    assert abs(effective_bits(4, 128, 16, 16) - 4.25) < 1e-12
    assert abs(effective_bits(4, 64, 16, 0) - 4.25) < 1e-12
    assert abs(effective_bits(4, 128, 16, 0) - 4.125) < 1e-12
    assert abs(effective_bits(4, 64, 16, 4) - 4.3125) < 1e-12
    assert abs(4.0 + 64.0 / 64.0 - 5.0) < 1e-12
    return b_ef


def verify_section_2_outliers_llm_int8() -> None:
    """Valida esmagamento por canal outlier e decomposição mista LLM.int8()."""
    rng = np.random.default_rng(1802)
    X = rng.normal(0.0, 0.35, size=(64, 128))
    W = rng.normal(0.0, 0.20, size=(128, 64))
    X[:, 0] = rng.uniform(80.0, 100.0, size=64) * rng.choice([-1.0, 1.0], size=64)
    X[0, 0] = 100.0

    # Fração de canais normais zerados sob INT8 e INT4 com outlier 100x
    s8 = 100.0 / 127.0
    s4 = 100.0 / 7.0
    normal_vals = X[:, 1:]
    zero_frac_i8 = float(np.mean(np.abs(normal_vals) < s8 / 2.0))
    zero_frac_i4 = float(np.mean(np.abs(normal_vals) < s4 / 2.0))
    assert zero_frac_i8 > 0.70  # >70% das ativações normais colapsam para zero em INT8
    assert zero_frac_i4 == 1.0  # 100% colapsam para zero em INT4

    # Decomposição mista LLM.int8() (tau = 6.0): separa canal 0 em FP16 e resto em INT8
    outlier_cols = np.max(np.abs(X), axis=0) > 6.0
    assert int(np.sum(outlier_cols)) == 1 and bool(outlier_cols[0])
    Y_exact = matmul_f64(X, W)
    Y_mixed = (
        matmul_f64(X[:, outlier_cols], W[outlier_cols, :])
        + matmul_f64(
            quant_sym_tensor(X[:, ~outlier_cols], 8),
            quant_sym_tensor(W[~outlier_cols, :], 8),
        )
    )
    Y_naive = matmul_f64(quant_sym_tensor(X, 8), quant_sym_tensor(W, 8))
    mse_mixed = float(np.mean((Y_exact - Y_mixed) ** 2))
    mse_naive = float(np.mean((Y_exact - Y_naive) ** 2))
    assert mse_mixed < 1e-3 * mse_naive


def verify_proposition_scale_migration() -> None:
    """Valida Proposição 18.1: identidade (X S^{-1})(S W) = X W e redução de razão de pico."""
    rng = np.random.default_rng(1803)
    X = rng.normal(0.0, 0.35, size=(32, 64))
    W = rng.normal(0.0, 0.25, size=(64, 32))
    X[:, 0] *= 100.0
    a = np.max(np.abs(X), axis=0)
    w = np.max(np.abs(W), axis=1)
    alpha = 0.5
    s = (a ** alpha) / (w ** (1.0 - alpha))
    X_s = X / s[None, :]
    W_s = W * s[:, None]
    assert float(np.max(np.abs(matmul_f64(X, W) - matmul_f64(X_s, W_s)))) < 1e-11
    a_tilde = np.max(np.abs(X_s), axis=0)
    w_tilde = np.max(np.abs(W_s), axis=1)
    geom = np.sqrt(a * w)
    assert float(np.max(np.abs(a_tilde - geom))) < 1e-12
    assert float(np.max(np.abs(w_tilde - geom))) < 1e-12


def run_quantization_sweep() -> dict[str, list[float]]:
    """Simulação verificada para cap18-chart-quantizacao-erro (MSE de XW vs. fator outlier)."""
    rng = np.random.default_rng(1818)
    n_tok, d_in, d_out, g = 64, 128, 64, 32
    X_base = rng.normal(0.0, 0.35, size=(n_tok, d_in))
    W = rng.normal(0.0, 0.20, size=(d_in, d_out))
    factors = [1.0, 5.0, 10.0, 25.0, 50.0, 100.0]

    series: dict[str, list[float]] = {
        "INT4_tensor": [],
        "INT4_grupo32": [],
        "W8A8_ingenuo": [],
        "AWQ_W4A16_g32": [],
        "SmoothQuant_W8A8": [],
        "INT8_tensor": [],
    }

    for gamma in factors:
        X = X_base.copy()
        X[:, 0] *= gamma
        Y = matmul_f64(X, W)

        # 1. INT4 por tensor (W4A16)
        Y_i4t = matmul_f64(X, quant_sym_tensor(W, 4))
        series["INT4_tensor"].append(float(np.mean((Y - Y_i4t) ** 2)))

        # 2. INT4 por grupo g=32 (W4A16)
        Y_i4g = matmul_f64(X, quant_sym_group(W, 4, g))
        series["INT4_grupo32"].append(float(np.mean((Y - Y_i4g) ** 2)))

        # 3. W8A8 ingênuo (por tensor)
        Y_w8a8 = matmul_f64(quant_sym_tensor(X, 8), quant_sym_tensor(W, 8))
        series["W8A8_ingenuo"].append(float(np.mean((Y - Y_w8a8) ** 2)))

        # 4. AWQ W4A16 (g=32, busca em grade de alpha sobre |X|_medio)
        x_mean = np.mean(np.abs(X), axis=0)
        x_norm = x_mean / np.mean(x_mean)
        best_mse = float("inf")
        for alpha in np.linspace(0.0, 1.0, 21):
            s_awq = np.maximum(x_norm ** alpha, 1e-4)
            Wq_awq = quant_sym_group(W * s_awq[:, None], 4, g)
            Y_awq = matmul_f64(X / s_awq[None, :], Wq_awq)
            mse = float(np.mean((Y - Y_awq) ** 2))
            if mse < best_mse:
                best_mse = mse
        series["AWQ_W4A16_g32"].append(best_mse)

        # 5. SmoothQuant W8A8 (alpha = 0.5)
        a = np.max(np.abs(X), axis=0)
        w = np.max(np.abs(W), axis=1)
        s_sq = (a ** 0.5) / (w ** 0.5)
        Y_sq = matmul_f64(
            quant_sym_tensor(X / s_sq[None, :], 8),
            quant_sym_tensor(W * s_sq[:, None], 8),
        )
        series["SmoothQuant_W8A8"].append(float(np.mean((Y - Y_sq) ** 2)))

        # 6. INT8 por tensor (W8A16)
        Y_i8t = matmul_f64(X, quant_sym_tensor(W, 8))
        series["INT8_tensor"].append(float(np.mean((Y - Y_i8t) ** 2)))

    return series


def verify_chart_quantizacao_erro() -> dict[str, list[float]]:
    """Confere os pontos exatos gravados em cap18-chart-quantizacao-erro."""
    s = run_quantization_sweep()
    expected = {
        "INT4_tensor": [0.01977, 0.02244, 0.03178, 0.09990, 0.3471, 1.343],
        "INT4_grupo32": [0.005969, 0.006821, 0.009348, 0.02667, 0.08802, 0.3325],
        "W8A8_ingenuo": [0.0001249, 0.0004662, 0.001756, 0.01053, 0.04051, 0.1640],
        "AWQ_W4A16_g32": [0.005884, 0.006385, 0.007342, 0.009059, 0.01283, 0.01981],
        "SmoothQuant_W8A8": [0.00007425, 0.0002221, 0.0004977, 0.001325, 0.002991, 0.007935],
        "INT8_tensor": [0.00006349, 0.00007219, 0.00009859, 0.0002812, 0.0009304, 0.003522],
    }
    for key, exp_vals in expected.items():
        got_vals = s[key]
        assert len(got_vals) == len(exp_vals)
        for g_v, e_v in zip(got_vals, exp_vals):
            assert g_v > 0.0  # requisito estrito de y_scale: log
            assert abs(g_v - e_v) / e_v < 2e-3, f"{key}: got {g_v}, exp {e_v}"

    # Razões citadas na prosa em 100x
    assert s["W8A8_ingenuo"][-1] / s["SmoothQuant_W8A8"][-1] > 20.0
    assert s["INT4_grupo32"][-1] / s["AWQ_W4A16_g32"][-1] > 16.5
    assert s["INT4_tensor"][-1] / s["AWQ_W4A16_g32"][-1] > 67.0
    assert s["W8A8_ingenuo"][-1] / s["W8A8_ingenuo"][0] > 1300.0
    return s


def verify_kv_cache_numbers() -> None:
    """Valida KV cache no Lumen-7B/70B e assimetria K por canal vs. V por token."""
    p7 = count_lumen_params(**LUMEN_7B)
    p70 = count_lumen_params(**LUMEN_70B)
    kv7_bf16 = kv_bytes_per_token(LUMEN_7B["L"], LUMEN_7B["n_kv"], p7["d_k"], 16.0)
    kv70_bf16 = kv_bytes_per_token(LUMEN_70B["L"], LUMEN_70B["n_kv"], p70["d_k"], 16.0)
    assert kv7_bf16 == 128 * KIB
    assert kv70_bf16 == 320 * KIB

    assert abs(kv7_bf16 * 8192 / GIB - 1.0) < 1e-12
    assert abs(kv70_bf16 * 8192 / GIB - 2.5) < 1e-12

    b_kv4 = effective_bits(4, 128, 16, 16)  # 4.25
    assert abs(kv7_bf16 * (b_kv4 / 16.0) / KIB - 34.0) < 1e-12
    assert abs(kv70_bf16 * (b_kv4 / 16.0) / KIB - 85.0) < 1e-12
    assert abs(16.0 / b_kv4 - 3.764705882352941) < 1e-9

    # Experimento sintético da assimetria K (outliers por canal) vs V (picos por token)
    rng = np.random.default_rng(1804)
    T_seq, d_k = 128, 128
    K = rng.normal(0.0, 0.4, size=(T_seq, d_k))
    K[:, 0] *= 30.0  # canal outlier persistente ao longo de todos os tokens
    V = rng.normal(0.0, 0.4, size=(T_seq, d_k))
    V[0, :] *= 30.0  # token com magnitude elevada (ex.: attention sink)

    def q_axis(M: np.ndarray, axis: int, bits: int = 4) -> np.ndarray:
        qmax = (1 << (bits - 1)) - 1
        s = np.max(np.abs(M), axis=axis, keepdims=True) / qmax
        return np.clip(np.round(M / s), -qmax, qmax) * s

    K_chan = q_axis(K, axis=0, bits=4)
    K_tok = q_axis(K, axis=1, bits=4)
    V_chan = q_axis(V, axis=0, bits=4)
    V_tok = q_axis(V, axis=1, bits=4)
    mse_K_per_chan = float(np.mean((K - K_chan) ** 2))
    mse_K_per_tok = float(np.mean((K - K_tok) ** 2))
    mse_V_per_chan = float(np.mean((V - V_chan) ** 2))
    mse_V_per_tok = float(np.mean((V - V_tok) ** 2))
    assert mse_K_per_chan < 0.20 * mse_K_per_tok
    assert mse_V_per_tok < 0.30 * mse_V_per_chan
    # Nas dimensões/tokens normais, o ganho supera 35x
    assert float(np.mean((K[:, 1:] - K_chan[:, 1:]) ** 2)) < 0.03 * float(np.mean((K[:, 1:] - K_tok[:, 1:]) ** 2))
    assert float(np.mean((V[1:, :] - V_tok[1:, :]) ** 2)) < 0.03 * float(np.mean((V[1:, :] - V_chan[1:, :]) ** 2))


def verify_worked_example() -> None:
    """Valida Exemplo 18.1: canal outlier 100x, SmoothQuant alpha=0,5 e Lumen-70B VRAM/TPOT."""
    a_out, a_norm, w_max = 100.0, 1.0, 0.5
    s_x_i8 = a_out / 127.0
    s_x_i4 = a_out / 7.0
    assert abs(s_x_i8 - 0.7874015748) < 1e-8
    assert abs(s_x_i8 / 2.0 - 0.3937007874) < 1e-8
    assert abs(s_x_i4 - 14.2857142857) < 1e-8
    assert s_x_i4 / 2.0 > a_norm

    s1 = (a_out ** 0.5) / (w_max ** 0.5)   # sqrt(200) ~ 14.1421356
    sj = (a_norm ** 0.5) / (w_max ** 0.5)  # sqrt(2)   ~ 1.4142136
    assert abs(s1 - math.sqrt(200.0)) < 1e-12
    assert abs(sj - math.sqrt(2.0)) < 1e-12
    a1_tilde = a_out / s1   # sqrt(50) ~ 7.0710678
    aj_tilde = a_norm / sj  # 1/sqrt(2) ~ 0.7071068
    assert abs(a1_tilde / aj_tilde - 10.0) < 1e-12
    s_x_sq = a1_tilde / 127.0
    assert abs(s_x_sq - 0.0556776993) < 1e-8
    assert abs(aj_tilde / s_x_sq - 12.7) < 1e-12

    p70 = count_lumen_params(**LUMEN_70B)
    assert p70["psi"] == 68_989_231_104
    assert p70["n_lin"] == 68_451_041_280
    assert p70["n_emb_norm"] == 538_189_824

    bf16_bytes = 2.0 * p70["psi"]
    bf16_gib = bf16_bytes / GIB
    assert abs(bf16_gib - 128.50245666503906) < 1e-9

    b_w4 = effective_bits(4, 128, 16, 0)  # 4.125
    w4_all_bytes = p70["psi"] * (b_w4 / 8.0)
    w4_all_gib = w4_all_bytes / GIB
    assert abs(w4_all_gib - 33.12953960895538) < 1e-9

    w4_mixed_bytes = p70["n_lin"] * (b_w4 / 8.0) + p70["n_emb_norm"] * 2.0
    w4_mixed_gib = w4_mixed_bytes / GIB
    assert abs(w4_mixed_gib - 33.87355041503906) < 1e-9

    tpot_bf16_ms = (bf16_bytes / (H100_HBM_BW_TBS * TB_DEC)) * 1e3
    tpot_w4_all_ms = (w4_all_bytes / (H100_HBM_BW_TBS * TB_DEC)) * 1e3
    tpot_w4_mixed_ms = (w4_mixed_bytes / (H100_HBM_BW_TBS * TB_DEC)) * 1e3
    assert abs(tpot_bf16_ms - 41.187600659) < 1e-6
    assert abs(tpot_w4_all_ms - 10.618678295) < 1e-6
    assert abs(tpot_w4_mixed_ms - 10.857148599) < 1e-6
    assert abs(bf16_bytes / w4_mixed_bytes - 3.79359277) < 1e-6


def verify_codewalk_ptq_outlier() -> None:
    """Valida a lógica exata do codewalk cap18-code-ptq-outlier em 100x."""
    s = run_quantization_sweep()
    mse_w8a8 = s["W8A8_ingenuo"][-1]
    mse_sq = s["SmoothQuant_W8A8"][-1]
    mse_i4g = s["INT4_grupo32"][-1]
    mse_awq = s["AWQ_W4A16_g32"][-1]
    assert mse_sq < mse_w8a8 / 20.0
    assert mse_awq < mse_i4g / 15.0


def verify_ex_01() -> float:
    """Ex. 1 (warmup): simétrica vs. afim em INT4 para x = [0,0; 0,6; 2,2; 10,5]."""
    x = np.array([0.0, 0.6, 2.2, 10.5], dtype=np.float64)
    x_sym = quant_sym_tensor(x, 4)
    x_aff, s_aff, z_aff = quant_affine_tensor(x, 4)
    assert abs(s_aff - 0.7) < 1e-12 and z_aff == 0
    assert np.allclose(x_sym, [0.0, 0.0, 1.5, 10.5])
    assert np.allclose(x_aff, [0.0, 0.7, 2.1, 10.5])

    mse_sym = float(np.mean((x - x_sym) ** 2))
    mse_aff = float(np.mean((x - x_aff) ** 2))
    assert abs(mse_sym - 0.2125) < 1e-12
    assert abs(mse_aff - 0.005) < 1e-12
    ratio = mse_sym / mse_aff
    assert abs(ratio - 42.5) < 1e-12

    # Traps:
    trap_inv = mse_aff / mse_sym  # 0.023529...
    trap_sqrt = math.sqrt(ratio)  # 6.5192...
    trap_s_ratio = (10.5 / 7.0) / (10.5 / 15.0)  # 15/7 ~ 2.1429
    trap_s_ratio_sq = trap_s_ratio ** 2  # 225/49 ~ 4.5918
    assert abs(trap_inv - 1.0 / 42.5) < 1e-12
    assert abs(trap_sqrt - math.sqrt(42.5)) < 1e-12
    assert abs(trap_s_ratio - 15.0 / 7.0) < 1e-12
    assert abs(trap_s_ratio_sq - 225.0 / 49.0) < 1e-12
    return ratio


def verify_ex_02() -> float:
    """Ex. 2 (fading): W4A16 afim (b_s=16, b_z=4) g=128 vs g=32 no Lumen-7B — acréscimo em MiB."""
    p7 = count_lumen_params(**LUMEN_7B)
    b_128 = effective_bits(4, 128, 16, 4)  # 4.15625
    b_32 = effective_bits(4, 32, 16, 4)    # 4.625
    delta_bits = b_32 - b_128              # 0.46875
    assert abs(b_128 - 4.15625) < 1e-12
    assert abs(b_32 - 4.625) < 1e-12
    assert abs(delta_bits - 0.46875) < 1e-12

    mem_128_gib = (p7["n_lin"] * (b_128 / 8.0) + p7["n_emb_norm"] * 2.0) / GIB
    mem_32_gib = (p7["n_lin"] * (b_32 / 8.0) + p7["n_emb_norm"] * 2.0) / GIB
    assert abs(mem_128_gib - 3.2442703247070312) < 1e-12
    assert abs(mem_32_gib - 3.5537185668945312) < 1e-12

    delta_bytes = p7["n_lin"] * (delta_bits / 8.0)
    delta_mib = delta_bytes / MIB
    assert abs(delta_mib - 316.875) < 1e-12

    # Traps:
    trap_all_psi = p7["psi"] * (delta_bits / 8.0) / MIB            # 331.889...
    trap_sym = p7["n_lin"] * ((16.0 / 32.0 - 16.0 / 128.0) / 8.0) / MIB  # 253.5
    trap_bz16 = p7["n_lin"] * ((32.0 / 32.0 - 32.0 / 128.0) / 8.0) / MIB  # 507.0
    trap_mb_dec = delta_bytes / 1e6                                 # 332.26752
    assert abs(trap_all_psi - 331.88987731933594) < 1e-9
    assert abs(trap_sym - 253.5) < 1e-12
    assert abs(trap_bz16 - 507.0) < 1e-12
    assert abs(trap_mb_dec - 332.26752) < 1e-6
    return delta_mib


def verify_ex_03() -> float:
    """Ex. 3 (application): Compensação GPTQ 2x2 exata."""
    XtX = np.array([[4.0, 3.0], [3.0, 4.0]])
    H = 2.0 * XtX
    H_inv = np.linalg.inv(H)
    w = np.array([0.6, 0.7])
    w1_hat = 1.0
    delta_2 = -((w[0] - w1_hat) / H_inv[0, 0]) * H_inv[0, 1]
    assert abs(delta_2 - (-0.3)) < 1e-12
    w2_upd = w[1] + delta_2
    assert abs(w2_upd - 0.4) < 1e-12

    w_rtn = np.round(w)  # [1, 1]
    w_gptq = np.array([w1_hat, round(w2_upd)])  # [1, 0]

    def loss_fn(w_hat: np.ndarray) -> float:
        d = w - w_hat
        return float(d.T @ XtX @ d)

    loss_rtn = loss_fn(w_rtn)
    loss_gptq = loss_fn(w_gptq)
    assert abs(loss_rtn - 1.72) < 1e-12
    assert abs(loss_gptq - 0.92) < 1e-12
    assert abs((1.0 - loss_gptq / loss_rtn) * 100.0 - 46.511627907) < 1e-6

    # Via alternativa: derivação direta de d/dw2 [(w - w_hat)^T XtX (w - w_hat)] = 0 com w1_hat = 1
    # 2 * [3*(w1 - 1) + 4*(w2 - w2_opt)] = 0 => w2_opt = w2 + (3/4)*(w1 - 1) = 0.7 + 0.75*(-0.4) = 0.4!
    w2_alt = w[1] + (XtX[0, 1] / XtX[1, 1]) * (w[0] - w1_hat)
    assert abs(w2_alt - w2_upd) < 1e-12

    # Caso isotrópico (correlação 0): delta_2 = 0
    H_iso_inv = np.linalg.inv(2.0 * np.diag([4.0, 4.0]))
    delta_iso = -((w[0] - w1_hat) / H_iso_inv[0, 0]) * H_iso_inv[0, 1]
    assert delta_iso == 0.0

    # Traps para w2_upd = 0.4:
    trap_sign = w[1] - delta_2   # 1.0 (errou sinal de delta_2)
    trap_delta = delta_2         # -0.3 (informou só delta_2)
    trap_rtn = 1.0               # manteve arredondamento RTN
    trap_no_div = w[1] - (w[0] - w1_hat) * H_inv[0, 1]  # 0.7 - (-0.4)*(-3/14) = 0.6143
    assert abs(trap_sign - 1.0) < 1e-12
    assert abs(trap_delta - (-0.3)) < 1e-12
    assert abs(trap_no_div - (0.7 - 0.4 * 3.0 / 14.0)) < 1e-12
    return w2_upd


def verify_ex_04() -> None:
    """Ex. 4 (diagnosis / claim_eval): W4A16 em prefill (T=4096) vs. decode (B=1) na H100."""
    knee = H100_BF16_TFLOPS / H100_HBM_BW_TBS  # 295.2239 FLOP/byte
    assert abs(knee - 295.223880597) < 1e-6

    # Intensidade aritmética das projeções lineares (2 FLOPs/peso/token):
    # Decode B=1: BF16 -> 2/2 = 1.0 FLOP/byte; W4A16 g=128 (4.125/8 = 0.515625 B/peso) -> 3.8788 FLOP/byte
    i_dec_bf16 = 2.0 / 2.0
    i_dec_w4 = 2.0 / (4.125 / 8.0)
    assert abs(i_dec_w4 - 3.8787878788) < 1e-6
    assert i_dec_bf16 < knee and i_dec_w4 < knee

    # Prefill T=4096 em BF16: I = 2 * 4096 / 2 = 4096 FLOP/byte >> 295.22 (compute-bound!)
    i_prefill_bf16 = 4096.0
    assert i_prefill_bf16 > 13.8 * knee

    # Cruzamento onde W4A16 (4.125 bits) atinge o joelho: B_cross = knee * (4.125/8) / 2 ~ 76.1 tokens
    b_cross_w4 = knee * (4.125 / 8.0) / 2.0
    assert abs(b_cross_w4 - 76.112406716) < 1e-6


def verify_ex_05() -> float:
    """Ex. 5 (interleaved / synthesis): Lumen-70B W4A16 + KV cache quantizado em 1x H100 (76 GiB úteis)."""
    p70 = count_lumen_params(**LUMEN_70B)
    vram_usable_gib = 76.0
    b_w4 = effective_bits(4, 128, 16, 0)  # 4.125
    w_gib = (p70["n_lin"] * (b_w4 / 8.0) + p70["n_emb_norm"] * 2.0) / GIB
    kv_budget_gib = vram_usable_gib - w_gib
    assert abs(w_gib - 33.87355041503906) < 1e-9
    assert abs(kv_budget_gib - 42.12644958496094) < 1e-9

    T = 8192
    kv_bf16_seq_gib = kv_bytes_per_token(LUMEN_70B["L"], LUMEN_70B["n_kv"], p70["d_k"], 16.0) * T / GIB
    kv_fp8_seq_gib = kv_bytes_per_token(LUMEN_70B["L"], LUMEN_70B["n_kv"], p70["d_k"], 8.0) * T / GIB
    kv_i4_seq_gib = kv_bytes_per_token(LUMEN_70B["L"], LUMEN_70B["n_kv"], p70["d_k"], 4.25) * T / GIB
    assert abs(kv_bf16_seq_gib - 2.5) < 1e-12
    assert abs(kv_fp8_seq_gib - 1.25) < 1e-12
    assert abs(kv_i4_seq_gib - 0.6640625) < 1e-12  # 680 MiB exatos!

    b_max_bf16 = int(math.floor(kv_budget_gib / kv_bf16_seq_gib))
    b_max_fp8 = int(math.floor(kv_budget_gib / kv_fp8_seq_gib))
    b_max_i4 = int(math.floor(kv_budget_gib / kv_i4_seq_gib))
    assert b_max_bf16 == 16
    assert b_max_fp8 == 33
    assert b_max_i4 == 63

    # TPOT e vazão agregada em B=63 (lendo pesos + 63 * KV INT4 por token)
    total_read_bytes = (w_gib + b_max_i4 * kv_i4_seq_gib) * GIB
    tpot_b63_ms = (total_read_bytes / (H100_HBM_BW_TBS * TB_DEC)) * 1e3
    tok_per_s = b_max_i4 / (tpot_b63_ms / 1e3)
    assert abs(tpot_b63_ms - 24.266401089) < 1e-6
    assert abs(tok_per_s - 2596.182259) < 1e-3

    # Traps para B_max em INT4 afim g=128:
    # 1. Usar 4.0 bits puros (sem overhead de escala/ponto zero): seq = 0.625 GiB -> floor(42.126/0.625) = 67
    assert int(math.floor(kv_budget_gib / 0.625)) == 67
    # 2. Usar 80 GiB inteiros em vez de 76 GiB úteis: (80 - 33.8736)/0.6640625 = 69.46 -> 69
    assert int(math.floor((80.0 - w_gib) / kv_i4_seq_gib)) == 69
    # 3. Quantizar também embeddings/normas em 4.125 bits (33.13 GiB): (76 - 33.1295)/0.6640625 = 64.56 -> 64
    w_all_gib = p70["psi"] * (b_w4 / 8.0) / GIB
    assert int(math.floor((76.0 - w_all_gib) / kv_i4_seq_gib)) == 64
    # 4. Arredondar para cima em vez de piso (ceil(63.44) = 64) ou esquecer fator 2 (K e V): 126
    assert int(math.floor(kv_budget_gib / (kv_i4_seq_gib / 2.0))) == 126
    return float(b_max_i4)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap18.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (tol <= 1e-9)."""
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
                assert abs(got - expected) <= 1e-9, f"{bid}: expected {expected}, got {got}"
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                got = computed_by_block_id[bid]
                assert abs(got - expected) <= 1e-9, f"{bid}: expected {expected}, got {got}"
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_section_1_math_and_snr()
    chk1 = verify_checkpoint_bits_grupo()
    verify_section_2_outliers_llm_int8()
    verify_proposition_scale_migration()
    verify_chart_quantizacao_erro()
    verify_kv_cache_numbers()
    verify_worked_example()
    verify_codewalk_ptq_outlier()
    ex1 = verify_ex_01()
    ex2 = verify_ex_02()
    ex3 = verify_ex_03()
    verify_ex_04()
    ex5 = verify_ex_05()

    computed = {
        "cap18-chk-bits-grupo": chk1,
        "cap18-ex-01": ex1,
        "cap18-ex-02": ex2,
        "cap18-ex-03": ex3,
        "cap18-ex-05": ex5,
    }
    validate_env_numeric_checks(computed)
    print("cap18_verify.py: todas as verificacoes passaram com sucesso.")
    for k, v in computed.items():
        print(f"  {k}: {v:.10f}")


if __name__ == "__main__":
    main()
