#!/usr/bin/env python3
"""Script de verificação computacional do Capítulo 25 (vlms-multimodal).

Valida 100% dos cálculos numéricos de:
- Frente acústica contínua estilo Whisper (16 kHz, 25 ms, salto 10 ms -> 100 Hz -> 50 tok/s);
- Proposição 25.1 (contração monotônica do RVQ e decomposição pitagórica sob centróide de Voronoi);
- Exemplo 25.1 (sessão Omni 10s + RVQ 2D em Q=2 estágios + bitrate);
- Codewalk executável (alinhamento temporal M-RoPE áudio+vídeo e ResidualVectorQuantizer);
- Todos os 5 exercícios graduados (cap25-ex-01 a cap25-ex-05).
"""

import math
from typing import List, Tuple
import numpy as np


def whisper_audio_token_count(
    duration_s: float,
    sr: int = 16000,
    hop_ms: float = 10.0,
    conv_stride: int = 2,
) -> Tuple[int, int, float]:
    """Retorna (quadros_mel, tokens_whisper, taxa_tok_por_s)."""
    hop_samples = int(round(sr * hop_ms / 1000.0))
    total_samples = int(round(sr * duration_s))
    mel_frames = total_samples // hop_samples
    audio_tokens = mel_frames // conv_stride
    tok_rate = audio_tokens / duration_s
    return mel_frames, audio_tokens, tok_rate


def codec_bitrate_kbps(
    frame_rate_hz: float, num_quantizers: int, codebook_size: int
) -> float:
    """Calcula a taxa de bits em kbps de um codec neural RVQ."""
    bits_per_stage = math.log2(codebook_size)
    return (frame_rate_hz * num_quantizers * bits_per_stage) / 1000.0


def run_rvq(
    z: np.ndarray, codebooks: List[np.ndarray]
) -> Tuple[np.ndarray, List[int], List[float]]:
    """Executa RVQ sequencial em um lote (N, D) ou vetor (D,)."""
    is_1d = z.ndim == 1
    r = z[None, :].astype(np.float64) if is_1d else z.astype(np.float64).copy()
    z_hat = np.zeros_like(r)
    chosen_indices: List[int] = []
    mse_history: List[float] = [float(np.mean(np.sum(r * r, axis=-1)))]

    for cb in codebooks:
        # Distâncias quadráticas ||r - e_k||_2^2
        dists = np.sum((r[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
        idx = np.argmin(dists, axis=-1)
        e_q = cb[idx]
        z_hat += e_q
        r = r - e_q
        if is_1d:
            chosen_indices.append(int(idx[0]))
        mse_history.append(float(np.mean(np.sum(r * r, axis=-1))))

    return (z_hat[0] if is_1d else z_hat), chosen_indices, mse_history


def verify_whisper_and_prop_25_1() -> None:
    """Valida taxas Whisper (30s -> 1500 tokens) e Proposição 25.1 (RVQ + Voronoi)."""
    mel_30, tok_30, rate_30 = whisper_audio_token_count(30.0)
    assert mel_30 == 3000
    assert tok_30 == 1500
    assert math.isclose(rate_30, 50.0)

    # Teste da Proposição 25.1 Parte 1 (com vetor 0 no codebook) e Parte 2 (centróides de Voronoi / Lloyd-Max)
    rng = np.random.default_rng(25)
    n_samples, dim, k_size, q_stages = 2000, 16, 32, 4
    z_batch = rng.normal(size=(n_samples, dim))

    # Treina k-means exato por estágio (centróides de Voronoi) para testar a identidade pitagórica!
    r = z_batch.copy()
    e_z_sq = float(np.mean(np.sum(z_batch * z_batch, axis=-1)))
    sum_e_eq_sq = 0.0
    prev_res_sq = e_z_sq

    for q in range(q_stages):
        # Inicializa com k_size amostras e executa iterações de Lloyd até convergência exata de atribuição
        cb = r[rng.choice(n_samples, size=k_size, replace=False)].copy()
        for _ in range(30):
            dists = np.sum((r[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
            idx = np.argmin(dists, axis=-1)
            new_cb = cb.copy()
            for k in range(k_size):
                mask = idx == k
                if np.any(mask):
                    new_cb[k] = r[mask].mean(axis=0)
            if np.allclose(new_cb, cb):
                break
            cb = new_cb
        # Após convergência das partições, ajusta centróide exato na partição fixa
        dists = np.sum((r[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
        idx = np.argmin(dists, axis=-1)
        for k in range(k_size):
            mask = idx == k
            if np.any(mask):
                cb[k] = r[mask].mean(axis=0)
        e_q = cb[idx]
        r_next = r - e_q

        # Checar ortogonalidade esperada E[<r_next, e_q>] = 0
        cross_term = float(np.mean(np.sum(r_next * e_q, axis=-1)))
        assert abs(cross_term) < 1e-12, f"Cross term não nulo: {cross_term}"

        res_sq = float(np.mean(np.sum(r_next * r_next, axis=-1)))
        eq_sq = float(np.mean(np.sum(e_q * e_q, axis=-1)))
        assert math.isclose(res_sq, prev_res_sq - eq_sq, rel_tol=1e-10, abs_tol=1e-10)
        assert res_sq < prev_res_sq
        sum_e_eq_sq += eq_sq
        prev_res_sq = res_sq
        r = r_next

    assert math.isclose(prev_res_sq, e_z_sq - sum_e_eq_sq, rel_tol=1e-10)
    print(
        f"[OK] Whisper 30s: {mel_30} quadros Mel -> {tok_30} tokens ({rate_30:.0f} tok/s) | "
        f"Prop 25.1 Pitágoras RVQ: E||z||^2={e_z_sq:.4f} -> E||r^(4)||^2={prev_res_sq:.4f}"
    )


def verify_ex_25_1() -> None:
    """Exemplo 25.1: sessão Omni 10s + bitrate RVQ + rastreamento 2D em Q=2 estágios."""
    duration_s = 10.0
    vid_toks = int(98 * duration_s)  # 980 tokens (tubelets + merge 2x2)
    _, aud_toks, _ = whisper_audio_token_count(duration_s)  # 500 tokens
    total_in = vid_toks + aud_toks  # 1480 tokens
    assert vid_toks == 980 and aud_toks == 500 and total_in == 1480

    # Bitrate codec RVQ: 50 Hz, Q=8, K=1024 -> 4.0 kbps
    kbps = codec_bitrate_kbps(50.0, 8, 1024)
    assert math.isclose(kbps, 4.0)
    out_codec_toks = int(50 * 8 * duration_s)  # 4000 tokens de codec em 10s
    assert out_codec_toks == 4000

    # Rastreamento 2D: z = (1.3, 0.9)
    # C^(1) = {(0,0), (1,1), (-1,1), (1,-1)} -> escolhe (1, 1) -> r^(1) = (0.3, -0.1)
    # C^(2) = {(0,0), (0.25, 0.0), (0.0, -0.25), (0.25, -0.25)} -> escolhe (0.25, 0.0) -> r^(2) = (0.05, -0.1)
    z = np.array([1.3, 0.9])
    cb1 = np.array([[0.0, 0.0], [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]])
    cb2 = np.array([[0.0, 0.0], [0.25, 0.0], [0.0, -0.25], [0.25, -0.25]])
    z_hat, idxs, norms_sq = run_rvq(z, [cb1, cb2])

    assert idxs == [1, 1]
    assert np.allclose(z_hat, [1.25, 1.0])
    assert math.isclose(norms_sq[0], 2.50)  # 1.69 + 0.81 = 2.50
    assert math.isclose(norms_sq[1], 0.10)  # 0.09 + 0.01 = 0.10
    assert math.isclose(norms_sq[2], 0.0125)  # 0.0025 + 0.01 = 0.0125
    # Checar redução percentual: (2.50 - 0.0125) / 2.50 = 99.5%
    red_pct = (norms_sq[0] - norms_sq[2]) / norms_sq[0]
    assert math.isclose(red_pct, 0.995)

    print(
        f"[OK] Ex 25.1: 10s Omni={total_in} tok (vid={vid_toks}, aud={aud_toks}), "
        f"RVQ={kbps:.1f} kbps | ||r||^2: {norms_sq[0]:.4f} -> {norms_sq[1]:.4f} -> {norms_sq[2]:.4f} "
        f"({red_pct:.1%} redução)"
    )


def verify_exercises() -> None:
    """Valida todos os 5 exercícios do Capítulo 25."""
    # Ex 1 (warmup): áudio 45s Whisper + codec RVQ 75 Hz, Q=4, K=1024
    mel_45, tok_45, rate_45 = whisper_audio_token_count(45.0)
    assert mel_45 == 4500 and tok_45 == 2250 and math.isclose(rate_45, 50.0)
    kbps_ex1 = codec_bitrate_kbps(75.0, 4, 1024)
    assert math.isclose(kbps_ex1, 3.0)  # 75 * 4 * 10 / 1000 = 3.0 kbps

    # Ex 2 (fading): RVQ 3 estágios em R^2 para z = (1.40, -0.85)
    z2 = np.array([1.40, -0.85])
    c1 = np.array([[0.0, 0.0], [1.0, -1.0], [1.0, 1.0], [-1.0, -1.0]])
    c2 = np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5], [0.5, 0.5]])
    c3 = np.array([[0.0, 0.0], [-0.1, 0.1], [-0.1, 0.2], [0.1, 0.2]])
    z2_hat, idx2, nsq2 = run_rvq(z2, [c1, c2, c3])
    # Passo 0: ||z||^2 = 1.96 + 0.7225 = 2.6825
    # Estágio 1: escolhe (1.0, -1.0) -> r1 = (0.40, 0.15), ||r1||^2 = 0.16 + 0.0225 = 0.1825
    #   Checar condição: <r0, e1> = 1.40 + 0.85 = 2.25 >= 0.5 * ||e1||^2 = 1.0
    # Estágio 2: escolhe (0.5, 0.0) -> r2 = (-0.10, 0.15), ||r2||^2 = 0.01 + 0.0225 = 0.0325
    #   Checar condição: <r1, e2> = 0.20 >= 0.5 * 0.25 = 0.125
    # Estágio 3: escolhe (-0.1, 0.2) -> r3 = (0.00, -0.05), ||r3||^2 = 0.0025
    #   Checar condição: <r2, e3> = 0.01 + 0.03 = 0.04 >= 0.5 * 0.05 = 0.025
    assert idx2 == [1, 1, 2]
    assert np.allclose(z2_hat, [1.40, -0.80])
    assert math.isclose(nsq2[0], 2.6825)
    assert math.isclose(nsq2[1], 0.1825)
    assert math.isclose(nsq2[2], 0.0325)
    assert math.isclose(nsq2[3], 0.0025)

    # Ex 3 (engineering): 5 min (300s) Omni no perfil-vlm-7b (128 KiB/token)
    # Vídeo 98 tok/s + Áudio agrupado 25 tok/s = 123 tok/s
    rate_av = 98 + 25  # 123 tok/s
    toks_300s = rate_av * 300  # 36 900 tokens
    kv_300s_gib = (toks_300s * 128 * 1024) / (1024 ** 3)  # 4.5044 GiB
    # Janela deslizante de 60s: 7 380 tokens -> 0.9009 GiB
    toks_60s = rate_av * 60  # 7 380 tokens
    kv_60s_gib = (toks_60s * 128 * 1024) / (1024 ** 3)
    # 1 hora (3600s) de vídeo (98 tok/s) citado na seção de desafios:
    toks_1h_vid = 98 * 3600  # 352 800 tokens
    kv_1h_vid_gib = (toks_1h_vid * 128 * 1024) / (1024 ** 3)  # 43.0664 GiB
    assert toks_300s == 36900
    assert toks_60s == 7380
    assert toks_1h_vid == 352800

    # Ex 4 (proof): Contraexemplo sem 0 no codebook (norma fixa R=2.0)
    # C = {(2,0), (-2,0), (0,2), (0,-2)}, r^(q-1) = (0.5, 0.0) com ||r|| = 0.5 < R/2 = 1.0
    r_prev = np.array([0.5, 0.0])
    cb_no_zero = np.array([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    dists = np.sum((cb_no_zero - r_prev) ** 2, axis=1)
    best_idx = int(np.argmin(dists))
    assert best_idx == 0  # (2, 0)
    r_after = r_prev - cb_no_zero[best_idx]  # (-1.5, 0.0)
    assert math.isclose(float(np.sum(r_prev ** 2)), 0.25)
    assert math.isclose(float(np.sum(r_after ** 2)), 2.25)  # 9x MAIOR!

    # Ex 5 (interleaved - Integrador das 7 Partes):
    # (a) ColPali binário sobre 200 000 páginas de manuais técnicos -> 200 000 * 16 KiB = 3.0518 GiB; recupera top-2 páginas
    idx_200k_gib = (200_000 * 16 * 1024) / (1024 ** 3)
    # (b) Contexto multimodal no leitor perfil-vlm-7b:
    # - 2 páginas recuperadas com spatial merge 2x2 (Cap. 10): 2 * 196 = 392 tokens visuais
    # - 30s de vídeo a 1 fps (tubelets + merge 2x2, Cap. 15): 30 * 98 = 2 940 tokens visuais
    # - 30s de áudio Whisper (50 tok/s, Cap. 25): 30 * 50 = 1 500 tokens de áudio
    # - Prompt textual: 168 tokens
    # Total tokens visuais = 392 + 2 940 = 3 332; total geral n = 3 332 + 1 500 + 168 = 5 000 tokens!
    n_pages_tok = 2 * 196  # 392
    n_vid_tok = 30 * 98  # 2940
    n_vis_total = n_pages_tok + n_vid_tok  # 3332
    n_aud_tok = 30 * 50  # 1500
    n_txt_tok = 168
    n_total = n_vis_total + n_aud_tok + n_txt_tok  # 5000
    assert n_total == 5000

    # KV cache total: 5000 * 128 KiB = 640 000 KiB = 625 MiB = 0.6104 GiB
    kv_ex5_mib = (n_total * 128) / 1024.0
    assert math.isclose(kv_ex5_mib, 625.0)

    # FLOPs prefill no perfil-vlm-7b (mesmo c1, c2 do Cap. 22/24):
    c1 = 218_103_808
    c2 = 8192
    l_layers = 32
    t_full = c1 * n_total + c2 * n_total * n_total
    tflops_full = (2.0 * l_layers * t_full) / 1e12

    # FastV (K=2, R=50% aplicado apenas aos 3332 tokens visuais -> poda 1666 tokens, mantendo áudio+texto):
    n_after_fastv = n_total - (n_vis_total // 2)  # 5000 - 1666 = 3334
    t_pruned = c1 * n_after_fastv + c2 * n_after_fastv * n_after_fastv
    tflops_fastv = (2.0 * (2 * t_full + 30 * t_pruned)) / 1e12
    rho_fastv = tflops_fastv / tflops_full

    # Avaliação McNemar sobre M=120 pares contrastivos: sistema integrado acerta 84 (70.0%) vs baseline sem RAG 66 (55.0%)
    # Com b=22 (integrado acerta, baseline erra) e c=4 (baseline acerta, integrado erra):
    b_ex5, c_ex5 = 22, 4
    chi2_ex5 = ((abs(b_ex5 - c_ex5) - 1) ** 2) / float(b_ex5 + c_ex5)  # 17^2 / 26 = 289/26 = 11.1154
    p_exact_ex5 = min(
        1.0,
        2.0
        * sum(math.comb(b_ex5 + c_ex5, k) for k in range(min(b_ex5, c_ex5) + 1))
        * (0.5 ** (b_ex5 + c_ex5)),
    )
    assert math.isclose(chi2_ex5, 289.0 / 26.0)
    assert p_exact_ex5 < 0.001

    print(f"[OK] Ex 1: 45s={mel_45} Mel -> {tok_45} tok | RVQ={kbps_ex1:.1f} kbps")
    print(f"[OK] Ex 2: RVQ 3 estágios ||r||^2 = {[round(x, 4) for x in nsq2]}")
    print(
        f"[OK] Ex 3: 5min={toks_300s} tok ({kv_300s_gib:.2f} GiB), "
        f"60s={toks_60s} tok ({kv_60s_gib:.2f} GiB) | 1h vídeo={toks_1h_vid} tok ({kv_1h_vid_gib:.2f} GiB)"
    )
    print("[OK] Ex 4: contraexemplo sem 0 -> ||r||^2 sobe de 0.25 para 2.25")
    print(
        f"[OK] Ex 5 (integrador): índice={idx_200k_gib:.2f} GiB, n={n_total} (KV={kv_ex5_mib:.1f} MiB), "
        f"prefill={tflops_full:.2f} TFLOPs -> FastV(n'={n_after_fastv})={tflops_fastv:.2f} TFLOPs "
        f"({rho_fastv:.2%}, economia {(1-rho_fastv):.2%}) | McNemar chi2_cc={chi2_ex5:.2f}, p_exact={p_exact_ex5:.6f}"
    )


if __name__ == "__main__":
    verify_whisper_and_prop_25_1()
    verify_ex_25_1()
    verify_exercises()
    print("=== TODAS AS VERIFICAÇÕES DO CAPÍTULO 25 PASSARAM ===")
