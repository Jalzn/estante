"""Verificação computacional do Capítulo 18: Prefill, Decode, KV Cache, Roofline e quantização.

Valida 100% dos cálculos numéricos: tabela de pesos e KV cache (modelo-7B MHA/GQA e modelo-70B),
Proposição 18.1 (intensidade aritmética, lote crítico B* e assíntota 2G/b_kv), Exemplos 18.1 e
18.2, Checkpoints 18.1 e 18.2, codewalk executável em Python/NumPy, soluções dos 5 exercícios
e integridade YAML/bibliográfica de cap18.yaml.
"""

import math
from pathlib import Path
import subprocess
import sys
from typing import Dict, Tuple
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CAP18_PATH = ROOT / "chapters" / "cap18.yaml"
REFS_PATH = ROOT / "references.yaml"

GIB = float(2 ** 30)
GB = 1e9
TFLOPS = 1e12
TBS = 1e12

F_PEAK_H100 = 989.0 * TFLOPS
B_HBM_H100 = 3.35 * TBS
B_INT4_EFF = (4.0 + 16.0 / 128.0) / 8.0  # 0.515625 B/peso


def model_param_counts(
    L: int, d: int, H: int, H_kv: int, d_k: int, d_ff: int, V: int
) -> Tuple[int, int]:
    """Retorna (N_total, N_matmul) sem weight tying e sem vieses lineares."""
    n_attn = d * (H * d_k + 2 * H_kv * d_k + H * d_k)
    n_ffn = 3 * d * d_ff
    n_norm = 2 * d
    n_total = L * (n_attn + n_ffn + n_norm) + d + 2 * V * d
    n_matmul = L * (n_attn + n_ffn) + V * d
    return n_total, n_matmul


def kv_bytes(L: int, H_kv: int, d_k: int, T: int, B: int, b_kv: float = 2.0) -> float:
    return float(2 * L * H_kv * d_k * T * B) * b_kv


def decode_roofline(
    N_mm: int, L: int, d: int, H_kv: int, d_k: int, T: int, B: int,
    b_w: float, b_kv: float, F_peak: float, B_hbm: float,
) -> Dict[str, float]:
    flops = 2.0 * B * (N_mm + 2.0 * L * d * T)
    m_kv = kv_bytes(L, H_kv, d_k, T, B, b_kv)
    d_bytes = b_w * N_mm + m_kv
    ai = flops / d_bytes
    p_eff = min(F_peak, ai * B_hbm)
    tpot_s = flops / p_eff
    return {
        "flops": flops,
        "m_kv": m_kv,
        "d_bytes": d_bytes,
        "ai": ai,
        "tpot_ms": tpot_s * 1e3,
        "tput": B / tpot_s,
    }


def test_table_7b_70b_kv_cache() -> None:
    """Valida Tabela cap18-tab-kv-7b-70b: pesos e KV cache de 7B MHA, 7B GQA-8 e 70B GQA-8."""
    # 7B MHA-32
    nt_mha, nm_mha = model_param_counts(32, 4096, 32, 32, 128, 14336, 128256)
    assert nt_mha == 8_835_567_616 and nm_mha == 8_309_964_800
    assert math.isclose((nt_mha * 2) / GIB, 16.46, abs_tol=0.01)
    assert math.isclose(kv_bytes(32, 32, 128, 1, 1, 2.0) / 1024.0, 512.0, abs_tol=1e-9)
    assert math.isclose(kv_bytes(32, 32, 128, 8192, 16, 2.0) / GIB, 64.00, abs_tol=1e-9)
    assert math.isclose(kv_bytes(32, 32, 128, 8192, 64, 2.0) / GIB, 256.00, abs_tol=1e-9)

    # 7B GQA-8
    nt_gqa, nm_gqa = model_param_counts(32, 4096, 32, 8, 128, 14336, 128256)
    assert nt_gqa == 8_030_261_248 and nm_gqa == 7_504_658_432
    assert math.isclose((nt_gqa * 2) / GIB, 14.96, abs_tol=0.01)
    assert math.isclose(kv_bytes(32, 8, 128, 1, 1, 2.0) / 1024.0, 128.0, abs_tol=1e-9)
    assert math.isclose(kv_bytes(32, 8, 128, 8192, 16, 2.0) / GIB, 16.00, abs_tol=1e-9)
    assert math.isclose(kv_bytes(32, 8, 128, 8192, 64, 2.0) / GIB, 64.00, abs_tol=1e-9)

    # 70B GQA-8
    nt_70, nm_70 = model_param_counts(80, 8192, 64, 8, 128, 28672, 128256)
    assert nt_70 == 70_553_706_496 and nm_70 == 69_501_714_432
    assert math.isclose((nt_70 * 2) / GIB, 131.42, abs_tol=0.01)
    assert math.isclose(kv_bytes(80, 8, 128, 1, 1, 2.0) / 1024.0, 320.0, abs_tol=1e-9)
    assert math.isclose(kv_bytes(80, 8, 128, 8192, 16, 2.0) / GIB, 40.00, abs_tol=1e-9)
    assert math.isclose(kv_bytes(80, 8, 128, 8192, 64, 2.0) / GIB, 160.00, abs_tol=1e-9)
    print("[Tabela 18.1] 7B MHA-32, 7B GQA-8 e 70B GQA-8 OK.")


def test_proposition_18_1_roofline_and_asymptotes() -> None:
    """Valida Proposição 18.1: I_joelho, B* e assíntota 2G/b_kv."""
    i_knee = F_PEAK_H100 / B_HBM_H100
    assert math.isclose(i_knee, 295.2239, abs_tol=1e-3)
    b_star_bf16 = (2.0 / 2.0) * i_knee
    b_star_int4 = (B_INT4_EFF / 2.0) * i_knee
    assert math.isclose(b_star_bf16, 295.22, abs_tol=0.01)
    assert math.isclose(b_star_int4, 76.11, abs_tol=0.02)

    # Verifica assíntota B -> inf, T -> inf = 2G / b_kv
    _, nm_gqa = model_param_counts(32, 4096, 32, 8, 128, 14336, 128256)
    res_inf = decode_roofline(nm_gqa, 32, 4096, 8, 128, 10_000_000_000, 100_000, 2.0, 2.0, F_PEAK_H100, B_HBM_H100)
    g_ratio = 32.0 / 8.0
    assert math.isclose(res_inf["ai"], 2.0 * g_ratio / 2.0, rel_tol=1e-4)  # 4.0 FLOPs/byte

    _, nm_mha = model_param_counts(32, 4096, 32, 32, 128, 14336, 128256)
    res_mha = decode_roofline(nm_mha, 32, 4096, 32, 128, 10_000_000_000, 100_000, 2.0, 2.0, F_PEAK_H100, B_HBM_H100)
    assert math.isclose(res_mha["ai"], 1.0, rel_tol=1e-4)  # 1.0 FLOP/byte
    print(f"[Proposição 18.1] I_joelho={i_knee:.2f}, B*_BF16={b_star_bf16:.2f}, assíntotas GQA=4.0/MHA=1.0 OK.")


def test_worked_example_18_1() -> None:
    """Valida Exemplo 18.1: prefill vs. decode (B=1, 16, 256) no modelo-7B GQA-8."""
    _, nm = model_param_counts(32, 4096, 32, 8, 128, 14336, 128256)
    tp = 2048
    # Prefill B=1, Tp=2048
    f_lin = 2.0 * tp * nm
    f_attn = 2.0 * 32 * 4096 * (tp ** 2)
    f_pre = f_lin + f_attn
    d_pre = 2.0 * nm + kv_bytes(32, 8, 128, tp, 1, 2.0)
    i_pre = f_pre / d_pre
    ttft_ms = (f_pre / F_PEAK_H100) * 1e3
    assert math.isclose(f_lin / TFLOPS, 30.7391, abs_tol=1e-3)
    assert math.isclose(f_attn / TFLOPS, 1.0995, abs_tol=1e-3)
    assert math.isclose(f_pre / TFLOPS, 31.8386, abs_tol=1e-3)
    assert math.isclose(d_pre / GB, 15.2778, abs_tol=1e-3)
    assert math.isclose(i_pre, 2083.98, abs_tol=0.1)
    assert math.isclose(ttft_ms, 32.19, abs_tol=0.02)

    # Decode B=1, 16, 256
    r1 = decode_roofline(nm, 32, 4096, 8, 128, tp, 1, 2.0, 2.0, F_PEAK_H100, B_HBM_H100)
    r16 = decode_roofline(nm, 32, 4096, 8, 128, tp, 16, 2.0, 2.0, F_PEAK_H100, B_HBM_H100)
    r256 = decode_roofline(nm, 32, 4096, 8, 128, tp, 256, 2.0, 2.0, F_PEAK_H100, B_HBM_H100)
    assert math.isclose(r1["ai"], 1.05, abs_tol=0.01)
    assert math.isclose(r1["tpot_ms"], 4.561, abs_tol=0.005)
    assert math.isclose(r1["tput"], 219.3, abs_tol=0.2)
    assert math.isclose(r16["ai"], 13.33, abs_tol=0.02)
    assert math.isclose(r16["tpot_ms"], 5.762, abs_tol=0.005)
    assert math.isclose(r16["tput"], 2776.6, abs_tol=1.0)
    assert math.isclose(r256["m_kv"] / GB, 68.719, abs_tol=0.01)
    assert math.isclose(r256["d_bytes"] / GB, 83.729, abs_tol=0.01)
    assert math.isclose(r256["ai"], 49.17, abs_tol=0.02)
    assert math.isclose(r256["tpot_ms"], 24.994, abs_tol=0.01)
    assert math.isclose(r256["tput"], 10242.6, abs_tol=5.0)
    print("[Exemplo 18.1] Prefill vs. decode (B=1, 16, 256) OK.")


def test_checkpoints_18_1_and_18_2() -> None:
    """Valida Checkpoints 18.1 (B=1->8 vs 64->512) e 18.2 (W4A16 prefill vs decode)."""
    _, nm = model_param_counts(32, 4096, 32, 8, 128, 14336, 128256)
    tp = 2048
    r1 = decode_roofline(nm, 32, 4096, 8, 128, tp, 1, 2.0, 2.0, F_PEAK_H100, B_HBM_H100)
    r8 = decode_roofline(nm, 32, 4096, 8, 128, tp, 8, 2.0, 2.0, F_PEAK_H100, B_HBM_H100)
    r64 = decode_roofline(nm, 32, 4096, 8, 128, tp, 64, 2.0, 2.0, F_PEAK_H100, B_HBM_H100)
    r512 = decode_roofline(nm, 32, 4096, 8, 128, tp, 512, 2.0, 2.0, F_PEAK_H100, B_HBM_H100)

    assert math.isclose((r8["tpot_ms"] / r1["tpot_ms"]) - 1.0, 0.123, abs_tol=0.005)
    assert math.isclose(r8["tput"] / r1["tput"], 7.12, abs_tol=0.05)
    assert math.isclose(r64["tpot_ms"], 9.61, abs_tol=0.02)
    assert math.isclose(r512["tpot_ms"], 45.51, abs_tol=0.05)
    assert math.isclose(r512["tput"] / r64["tput"], 1.69, abs_tol=0.05)

    # Checkpoint 18.2: W4A16 em B=1, T=2048
    r1_w4 = decode_roofline(nm, 32, 4096, 8, 128, tp, 1, B_INT4_EFF, 2.0, F_PEAK_H100, B_HBM_H100)
    assert math.isclose(r1["tpot_ms"] / r1_w4["tpot_ms"], 3.69, abs_tol=0.02)
    print("[Checkpoints 18.1 & 18.2] Transição de lote e W4A16 prefill vs. decode OK.")


def test_worked_example_18_2() -> None:
    """Valida Exemplo 18.2: quantização INT4 simétrica global (g=8) vs. grupo (g=4)."""
    w = np.array([0.35, -0.28, 0.42, -0.19, 0.31, -0.40, 0.22, 3.50], dtype=np.float64)
    sig_pow = float(np.mean(w ** 2))
    assert math.isclose(sig_pow, 1.6209875, abs_tol=1e-6)

    # Global (g = 8)
    s_glob = float(np.max(np.abs(w))) / 7.0
    assert math.isclose(s_glob, 0.5, abs_tol=1e-12)
    q_glob = np.clip(np.round(w / s_glob), -7, 7)
    w_glob = q_glob * s_glob
    mse_glob = float(np.mean((w - w_glob) ** 2))
    snr_glob = 10.0 * math.log10(sig_pow / mse_glob)
    assert np.array_equal(q_glob, np.array([1, -1, 1, 0, 1, -1, 0, 7]))
    assert math.isclose(mse_glob, 0.025988, abs_tol=1e-6)
    assert math.isclose(snr_glob, 17.95, abs_tol=0.01)

    # Por grupo (g = 4)
    w_grp = np.zeros_like(w)
    s1 = float(np.max(np.abs(w[:4]))) / 7.0
    s2 = float(np.max(np.abs(w[4:]))) / 7.0
    assert math.isclose(s1, 0.06, abs_tol=1e-12)
    assert math.isclose(s2, 0.50, abs_tol=1e-12)
    q1 = np.clip(np.round(w[:4] / s1), -7, 7)
    q2 = np.clip(np.round(w[4:] / s2), -7, 7)
    assert np.array_equal(q1, np.array([6, -5, 7, -3]))
    w_grp[:4] = q1 * s1
    w_grp[4:] = q2 * s2
    mse_grp = float(np.mean((w - w_grp) ** 2))
    snr_grp = 10.0 * math.log10(sig_pow / mse_grp)
    mse_g1_glob = float(np.mean((w[:4] - w_glob[:4]) ** 2))
    mse_g1_grp = float(np.mean((w[:4] - w_grp[:4]) ** 2))

    assert math.isclose(mse_g1_glob, 0.028350, abs_tol=1e-6)
    assert math.isclose(mse_g1_grp, 0.000150, abs_tol=1e-6)
    assert math.isclose(mse_g1_glob / mse_g1_grp, 189.0, abs_tol=0.1)
    assert math.isclose(mse_grp, 0.011888, abs_tol=1e-6)
    assert math.isclose(mse_glob / mse_grp, 2.19, abs_tol=0.01)
    assert math.isclose(snr_grp, 21.35, abs_tol=0.01)
    assert math.isclose(snr_grp - snr_glob, 3.40, abs_tol=0.02)
    print("[Exemplo 18.2] INT4 global vs. grupo (MSE 189x menor em G1, +3.40 dB) OK.")


def test_ex_18_1() -> None:
    """Valida Exercício 18.1 (warmup): modelo-70B BF16 vs. W4A16 em B=8, T=4096."""
    nt_70, _ = model_param_counts(80, 8192, 64, 8, 128, 28672, 128256)
    w_bf16 = (nt_70 * 2.0) / GIB
    w_int4 = (nt_70 * B_INT4_EFF) / GIB
    kv = kv_bytes(80, 8, 128, 4096, 8, 2.0) / GIB
    assert math.isclose(w_bf16, 131.42, abs_tol=0.01)
    assert math.isclose(w_int4, 33.88, abs_tol=0.01)
    assert math.isclose(kv, 10.00, abs_tol=1e-9)
    assert math.ceil((w_bf16 + kv) / 80.0) == 2
    assert math.ceil((w_int4 + kv) / 80.0) == 1
    print("[Exercício 18.1] Orçamento VRAM 70B BF16 (2 GPUs) vs. W4A16 (1 GPU) OK.")


def test_ex_18_2() -> None:
    """Valida Exercício 18.2 (fading): GPU classe A100 (312 TFLOP/s, 2.0 TB/s)."""
    i_knee = (312.0 * TFLOPS) / (2.0 * TBS)
    assert math.isclose(i_knee, 156.0, abs_tol=1e-12)
    b_bf16 = (2.0 / 2.0) * i_knee
    b_int4 = (B_INT4_EFF / 2.0) * i_knee
    assert math.isclose(b_bf16, 156.0, abs_tol=1e-12)
    assert math.isclose(b_int4, 40.21875, abs_tol=1e-6)
    assert (2.0 * 41.0 / B_INT4_EFF) > i_knee
    print("[Exercício 18.2] Lote crítico A100 BF16=156 vs. INT4=40.22 OK.")


def test_ex_18_3() -> None:
    """Valida Exercício 18.3 (application): servidor sob VRAM (70 GiB) e SLA (TPOT <= 15 ms)."""
    nt, nm = model_param_counts(32, 4096, 32, 8, 128, 14336, 128256)
    t_len = 2560
    w_gib = (nt * 2.0) / GIB
    kv_seq_gib = kv_bytes(32, 8, 128, t_len, 1, 2.0) / GIB
    b_vram = math.floor((70.0 - w_gib) / kv_seq_gib)
    assert math.isclose(kv_seq_gib, 0.3125, abs_tol=1e-12)
    assert b_vram == 176

    r1 = decode_roofline(nm, 32, 4096, 8, 128, t_len, 1, 2.0, 2.0, F_PEAK_H100, B_HBM_H100)
    r32 = decode_roofline(nm, 32, 4096, 8, 128, t_len, 32, 2.0, 2.0, F_PEAK_H100, B_HBM_H100)
    r128 = decode_roofline(nm, 32, 4096, 8, 128, t_len, 128, 2.0, 2.0, F_PEAK_H100, B_HBM_H100)
    assert math.isclose(r1["tpot_ms"], 4.581, abs_tol=0.005)
    assert math.isclose(r32["tpot_ms"], 7.686, abs_tol=0.005)
    assert math.isclose(r128["tpot_ms"], 17.301, abs_tol=0.005)

    kv_seq_bytes = kv_bytes(32, 8, 128, t_len, 1, 2.0)
    b_sla = math.floor((0.015 * B_HBM_H100 - 2.0 * nm) / kv_seq_bytes)
    assert b_sla == 105
    r105 = decode_roofline(nm, 32, 4096, 8, 128, t_len, b_sla, 2.0, 2.0, F_PEAK_H100, B_HBM_H100)
    assert r105["tpot_ms"] <= 15.0
    assert math.isclose(r105["tpot_ms"], 14.997, abs_tol=0.005)
    assert math.isclose(r105["tput"], 7001.2, abs_tol=2.0)
    print("[Exercício 18.3] Dimensionamento VRAM (176) vs. SLA 15 ms (B=105, 7001 tok/s) OK.")


def test_ex_18_4() -> None:
    """Valida Exercício 18.4 (diagnosis): W4A16 acelerando apenas 1.044x sob MHA-32 T=32768."""
    _, nm_mha = model_param_counts(32, 4096, 32, 32, 128, 14336, 128256)
    _, nm_gqa = model_param_counts(32, 4096, 32, 8, 128, 14336, 128256)
    w_bf16 = 2.0 * nm_mha
    w_int4 = B_INT4_EFF * nm_mha
    m_kv_mha = kv_bytes(32, 32, 128, 32768, 16, 2.0)
    assert math.isclose(m_kv_mha / GIB, 256.0, abs_tol=1e-9)
    d_bf16 = w_bf16 + m_kv_mha
    d_int4 = w_int4 + m_kv_mha
    speedup_w4 = d_bf16 / d_int4
    assert math.isclose(speedup_w4, 1.0442, abs_tol=1e-4)

    # Correção: W4A16 + GQA-8 + FP8 KV cache
    m_kv_fixed = kv_bytes(32, 8, 128, 32768, 16, 1.0)
    d_fixed = B_INT4_EFF * nm_gqa + m_kv_fixed
    speedup_total = d_bf16 / d_fixed
    assert math.isclose(m_kv_fixed / GIB, 32.0, abs_tol=1e-9)
    assert math.isclose(speedup_total, 7.62, abs_tol=0.02)
    print(f"[Exercício 18.4] Diagnóstico W4A16={speedup_w4:.4f}x -> combinado={speedup_total:.2f}x OK.")


def test_ex_18_5() -> None:
    """Valida Exercício 18.5 (interleaved): beam search B_beam=4 com compartilhamento de prefixo."""
    _, nm_mha = model_param_counts(32, 4096, 32, 32, 128, 14336, 128256)
    _, nm_gqa = model_param_counts(32, 4096, 32, 8, 128, 14336, 128256)
    tp, tg, b_beam = 7680, 512, 4
    t_tot = tp + tg
    toks_naive = b_beam * t_tot
    toks_shared = tp + b_beam * tg
    assert toks_naive == 32768 and toks_shared == 9728
    assert math.isclose(1.0 - toks_shared / toks_naive, 0.703125, abs_tol=1e-6)

    # MHA-32
    kv_mha_n = kv_bytes(32, 32, 128, toks_naive, 1, 2.0)
    kv_mha_s = kv_bytes(32, 32, 128, toks_shared, 1, 2.0)
    assert math.isclose(kv_mha_n / GIB, 16.00, abs_tol=1e-9)
    assert math.isclose(kv_mha_s / GIB, 4.75, abs_tol=1e-9)
    tpot_mha_n = ((2.0 * nm_mha + kv_mha_n) / B_HBM_H100) * 1e3
    tpot_mha_s = ((2.0 * nm_mha + kv_mha_s) / B_HBM_H100) * 1e3
    assert math.isclose(tpot_mha_n, 10.089, abs_tol=0.005)
    assert math.isclose(tpot_mha_s, 6.484, abs_tol=0.005)
    assert math.isclose(tpot_mha_n / tpot_mha_s, 1.556, abs_tol=0.005)

    # GQA-8
    kv_gqa_n = kv_bytes(32, 8, 128, toks_naive, 1, 2.0)
    kv_gqa_s = kv_bytes(32, 8, 128, toks_shared, 1, 2.0)
    assert math.isclose(kv_gqa_n / GIB, 4.00, abs_tol=1e-9)
    assert math.isclose(kv_gqa_s / GIB, 1.1875, abs_tol=1e-9)
    tpot_gqa_n = ((2.0 * nm_gqa + kv_gqa_n) / B_HBM_H100) * 1e3
    tpot_gqa_s = ((2.0 * nm_gqa + kv_gqa_s) / B_HBM_H100) * 1e3
    assert math.isclose(tpot_gqa_n, 5.762, abs_tol=0.005)
    assert math.isclose(tpot_gqa_s, 4.861, abs_tol=0.005)
    assert math.isclose(tpot_gqa_n / tpot_gqa_s, 1.185, abs_tol=0.005)
    print("[Exercício 18.5] Beam search com prefix sharing (MHA 1.556x, GQA 1.185x) OK.")


def test_codewalk_and_yaml_integrity() -> None:
    """Executa todos os blocos codewalk executable: true e valida referências de cap18.yaml."""
    doc = yaml.safe_load(CAP18_PATH.read_text(encoding="utf-8"))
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
    print(f"[Codewalk & YAML] {codewalks_run} codewalk(s) executável(is) e citações de cap18.yaml OK.")


if __name__ == "__main__":
    test_table_7b_70b_kv_cache()
    test_proposition_18_1_roofline_and_asymptotes()
    test_worked_example_18_1()
    test_checkpoints_18_1_and_18_2()
    test_worked_example_18_2()
    test_ex_18_1()
    test_ex_18_2()
    test_ex_18_3()
    test_ex_18_4()
    test_ex_18_5()
    test_codewalk_and_yaml_integrity()
    print("\nTODOS OS TESTES DO CAPÍTULO 18 PASSARAM COM SUCESSO!")
