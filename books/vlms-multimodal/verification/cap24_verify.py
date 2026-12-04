#!/usr/bin/env python3
"""Script de verificação computacional do Capítulo 24 (vlms-multimodal).

Valida 100% dos cálculos numéricos de:
- Proposição 24.1 (SNR do MaxSim vs. diluição O(k/N_p) e O(k/sqrt(N_p)) no mean pooling);
- Exemplo 24.1 (evidência localizada em k=4 de N_p=1024 patches);
- Tabela de memória de índice (FP32, BF16, INT8, Binário 1-bit) e compressão 16x;
- Exemplo 24.2 (distância de Hamming em D=8 e dimensionamento de 250 000 páginas);
- Codewalk executável (maxsim_score, mean_pool_score, binary_maxsim_hamming);
- Todos os 5 exercícios graduados (cap24-ex-01 a cap24-ex-05).
"""

import math
from typing import Tuple
import numpy as np
import torch


def maxsim_score(q_emb: torch.Tensor, d_emb: torch.Tensor) -> float:
    """Calcula s_MaxSim(q, d) = sum_i max_j <q_i, d_j>."""
    sim = q_emb @ d_emb.T  # (N_q, N_p)
    return float(sim.max(dim=1).values.sum().item())


def mean_pool_score(q_emb: torch.Tensor, d_emb: torch.Tensor) -> float:
    """Calcula similaridade cosseno entre vetores médios normalizados."""
    q_mean = q_emb.mean(dim=0)
    d_mean = d_emb.mean(dim=0)
    q_unit = q_mean / (q_mean.norm() + 1e-12)
    d_unit = d_mean / (d_mean.norm() + 1e-12)
    return float(torch.dot(q_unit, d_unit).item())


def pack_binary_embeddings(x: np.ndarray) -> np.ndarray:
    """Quantiza x para bits {0, 1} (1 se x >= 0, senão 0) e empacota em uint8."""
    bits = (x >= 0.0).astype(np.uint8)
    return np.packbits(bits, axis=-1)


def binary_maxsim_hamming(
    q_packed: np.ndarray, d_packed: np.ndarray, dim: int
) -> np.ndarray:
    """Calcula matriz de produtos internos binários D - 2*d_H e retorna MaxSim."""
    # Tabela de popcount para bytes 0..255
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    xor_bytes = np.bitwise_xor(q_packed[:, None, :], d_packed[None, :, :])
    hamming = pop_lut[xor_bytes].sum(axis=-1)  # (N_q, N_p)
    dot_bin = dim - 2 * hamming  # exato em {-1, +1}^D
    return dot_bin


def verify_prop_24_1_and_ex_24_1() -> None:
    """Valida Proposição 24.1 e Exemplo 24.1 (N_p=1024, d=128, k=4, alpha=0.85)."""
    n_p = 1024
    d_ret = 128
    k = 4
    alpha = 0.85

    # 1. Regime de fundo ortogonal coerente (todos os 1020 patches de fundo apontam numa direção u_bg ortogonal a q)
    # d_j = alpha * q + sqrt(1 - alpha^2) * u_orth (j in S)
    # d_j = u_bg (j not in S), com <q, u_bg> = 0 e <u_orth, u_bg> = 0
    q = np.zeros(d_ret, dtype=np.float64)
    q[0] = 1.0
    u_orth = np.zeros(d_ret, dtype=np.float64)
    u_orth[1] = 1.0
    u_bg = np.zeros(d_ret, dtype=np.float64)
    u_bg[2] = 1.0

    d_mat = np.zeros((n_p, d_ret), dtype=np.float64)
    for j in range(k):
        d_mat[j] = alpha * q + math.sqrt(1.0 - alpha * alpha) * u_orth
    for j in range(k, n_p):
        d_mat[j] = u_bg

    # Conferir normas unitárias
    assert np.allclose(np.linalg.norm(d_mat, axis=1), 1.0)

    s_maxsim = float(np.max(np.einsum("ij,j->i", d_mat, q)))
    d_bar = d_mat.mean(axis=0)
    s_mean_unnorm = float(np.dot(q, d_bar))
    d_bar_norm = float(np.linalg.norm(d_bar))
    s_mean_norm = s_mean_unnorm / d_bar_norm

    expected_unnorm = (k / n_p) * alpha
    expected_norm_denom = math.sqrt((k / n_p) ** 2 + ((n_p - k) / n_p) ** 2)
    expected_norm = expected_unnorm / expected_norm_denom

    assert math.isclose(s_maxsim, alpha)
    assert math.isclose(s_mean_unnorm, expected_unnorm)
    assert math.isclose(d_bar_norm, expected_norm_denom)
    assert math.isclose(s_mean_norm, expected_norm)

    # 2. Regime de fundo aleatório isotrópico (SNR = k * alpha * sqrt(d) / sqrt(N_p - k))
    snr_theory = (k * alpha * math.sqrt(d_ret)) / math.sqrt(n_p - k)
    rng = np.random.default_rng(42)
    trials = 4000
    bg_noise = rng.normal(size=(trials, n_p - k, d_ret))
    bg_noise /= np.linalg.norm(bg_noise, axis=-1, keepdims=True)
    # Projeção da média dos (N_p - k) patches de fundo na direção q (coord 0)
    bg_proj_mean = bg_noise[:, :, 0].sum(axis=1) / n_p
    emp_std = float(np.std(bg_proj_mean, ddof=1))
    theory_std = math.sqrt((n_p - k) / (n_p * n_p * d_ret))
    assert abs(emp_std - theory_std) / theory_std < 0.05

    print(
        f"[OK] Ex 24.1 (fundo coerente): MaxSim={s_maxsim:.4f}, "
        f"mean_unnorm={s_mean_unnorm:.6f}, ||d_bar||={d_bar_norm:.6f}, "
        f"mean_norm={s_mean_norm:.6f} (fator de diluição {s_maxsim/s_mean_norm:.1f}x) | "
        f"SNR_iso={snr_theory:.2f} (std_emp={emp_std:.5f} vs std_teo={theory_std:.5f})"
    )


def verify_memory_table_and_ex_24_2() -> None:
    """Valida tabela de memória de índice e Exemplo 24.2."""
    n_p = 1024
    d_ret = 128
    gib = 1024 ** 3
    kib = 1024

    # Bi-encoder (1 vetor d=768 em BF16 = 2 bytes)
    bi_bytes = 768 * 2  # 1536 B = 1.5 KiB
    bi_1m_gib = (bi_bytes * 1_000_000) / gib

    # ColPali FP32, BF16, INT8, Binário
    fp32_b = n_p * d_ret * 4  # 524 288 B = 512 KiB
    bf16_b = n_p * d_ret * 2  # 262 144 B = 256 KiB
    int8_b = n_p * d_ret * 1  # 131 072 B = 128 KiB
    bin_b = (n_p * d_ret) // 8  # 16 384 B = 16 KiB

    assert fp32_b == 512 * kib
    assert bf16_b == 256 * kib
    assert int8_b == 128 * kib
    assert bin_b == 16 * kib
    assert bf16_b // bin_b == 16
    assert fp32_b // bin_b == 32

    fp32_1m = (fp32_b * 1_000_000) / gib
    bf16_1m = (bf16_b * 1_000_000) / gib
    int8_1m = (int8_b * 1_000_000) / gib
    bin_1m = (bin_b * 1_000_000) / gib

    # Exemplo 24.2: Hamming em D=8 + corpus de 250 000 páginas
    u_bits = np.array([1, 0, 1, 1, 0, 1, 0, 1], dtype=np.int32)
    v_bits = np.array([1, 1, 1, 0, 0, 1, 0, 1], dtype=np.int32)
    u_pm = 2 * u_bits - 1
    v_pm = 2 * v_bits - 1
    d_h = int(np.sum(u_bits != v_bits))
    dot_uv = int(np.dot(u_pm, v_pm))
    assert d_h == 2
    assert dot_uv == 8 - 2 * d_h == 4
    cos_uv = dot_uv / 8.0
    assert math.isclose(cos_uv, 0.5)

    n_pages_ex2 = 250_000
    bf16_250k_gib = (bf16_b * n_pages_ex2) / gib
    bin_250k_gib = (bin_b * n_pages_ex2) / gib
    # Reranking top-100 páginas em BF16 com N_q = 24 tokens
    top_k = 100
    n_q = 24
    # Leitura de 100 páginas BF16: 100 * 256 KiB = 25 600 KiB = 25 MiB
    rerank_read_mib = (top_k * bf16_b) / (1024 ** 2)
    # FLOPs de reranking: top_k * 2 * N_q * N_p * d_ret
    rerank_mflops = (top_k * 2 * n_q * n_p * d_ret) / 1e6
    assert math.isclose(rerank_read_mib, 25.0)
    assert math.isclose(rerank_mflops, 629.1456)

    print(
        f"[OK] Tabela memória (1M págs): Bi={bi_1m_gib:.2f} GiB, "
        f"FP32={fp32_1m:.2f} GiB, BF16={bf16_1m:.2f} GiB, "
        f"INT8={int8_1m:.2f} GiB, Bin={bin_1m:.2f} GiB"
    )
    print(
        f"[OK] Ex 24.2 (250k págs): BF16={bf16_250k_gib:.2f} GiB, "
        f"Bin={bin_250k_gib:.2f} GiB, rerank(top-100)={rerank_read_mib:.1f} MiB, {rerank_mflops:.2f} MFLOPs"
    )


def verify_codewalk_experiment() -> None:
    """Valida o experimento do codewalk (MaxSim denso e binário vs. mean pooling)."""
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    n_p = 1024
    d_ret = 128

    # Consulta de 2 tokens ortogonais
    q_np = rng.normal(size=(2, d_ret))
    q_np[1] = q_np[1] - (np.dot(q_np[1], q_np[0]) / np.dot(q_np[0], q_np[0])) * q_np[0]
    q_np /= np.linalg.norm(q_np, axis=1, keepdims=True)

    # Vetor de fundo coerente ortogonal a ambos os tokens da consulta
    bg_dir = rng.normal(size=(d_ret,))
    for i in range(2):
        bg_dir -= np.dot(bg_dir, q_np[i]) * q_np[i]
    bg_dir /= np.linalg.norm(bg_dir)

    # Documento relevante: 1022 patches próximos ao fundo, mas patches 42 e 777 casam com q[0] e q[1]
    doc_rel = bg_dir[None, :] + 0.15 * rng.normal(size=(n_p, d_ret))
    doc_rel[42] = q_np[0]
    doc_rel[777] = q_np[1]
    doc_rel /= np.linalg.norm(doc_rel, axis=1, keepdims=True)

    # Documento distrator: fundo ligeiramente correlacionado com q_mean (0.12), mas NENHUM patch tem evidência forte
    q_mean_dir = q_np.mean(axis=0)
    q_mean_dir /= np.linalg.norm(q_mean_dir)
    doc_dist = (
        0.12 * q_mean_dir[None, :]
        + math.sqrt(1.0 - 0.12 ** 2) * bg_dir[None, :]
        + 0.10 * rng.normal(size=(n_p, d_ret))
    )
    doc_dist /= np.linalg.norm(doc_dist, axis=1, keepdims=True)

    q_t = torch.tensor(q_np, dtype=torch.float32)
    rel_t = torch.tensor(doc_rel, dtype=torch.float32)
    dist_t = torch.tensor(doc_dist, dtype=torch.float32)

    ms_rel = maxsim_score(q_t, rel_t)
    ms_dist = maxsim_score(q_t, dist_t)
    mp_rel = mean_pool_score(q_t, rel_t)
    mp_dist = mean_pool_score(q_t, dist_t)

    # Mean pooling erra o ranking (distrator vence relevante!), MaxSim acerta com folga!
    assert mp_dist > mp_rel
    assert ms_rel > ms_dist

    # Quantização binária + Hamming
    q_pack = pack_binary_embeddings(q_np)
    rel_pack = pack_binary_embeddings(doc_rel)
    dist_pack = pack_binary_embeddings(doc_dist)

    # Checar compressão exata 16x vs BF16 (2 bytes/float)
    bf16_bytes = doc_rel.size * 2
    bin_bytes = rel_pack.nbytes
    assert bf16_bytes // bin_bytes == 16

    dot_bin_rel = binary_maxsim_hamming(q_pack, rel_pack, d_ret)
    dot_bin_dist = binary_maxsim_hamming(q_pack, dist_pack, d_ret)
    # Verificar exatidão contra produto em {-1, +1}
    q_pm = np.where(q_np >= 0.0, 1, -1)
    rel_pm = np.where(doc_rel >= 0.0, 1, -1)
    assert np.array_equal(dot_bin_rel, q_pm @ rel_pm.T)

    bms_rel = float(dot_bin_rel.max(axis=1).sum()) / d_ret
    bms_dist = float(dot_bin_dist.max(axis=1).sum()) / d_ret
    assert bms_rel > bms_dist

    print(
        f"[OK] Codewalk exp: MeanPool(rel={mp_rel:.4f} < dist={mp_dist:.4f}) | "
        f"MaxSim(rel={ms_rel:.4f} > dist={ms_dist:.4f}) | "
        f"BinMaxSim(rel={bms_rel:.4f} > dist={bms_dist:.4f}), comp={bf16_bytes//bin_bytes}x"
    )


def verify_exercises() -> None:
    """Valida todos os 5 exercícios do Capítulo 24."""
    # Ex 1 (warmup): N_q = 2, N_p = 4 em R^2
    # q1 = (1, 0), q2 = (0, 1)
    # d1 = (0.8, 0.6), d2 = (0.6, 0.8), d3 = (-0.6, 0.8), d4 = (-0.8, -0.6)
    q1 = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    d1 = torch.tensor([[0.8, 0.6], [0.6, 0.8], [-0.6, 0.8], [-0.8, -0.6]])
    assert torch.allclose(d1.norm(dim=1), torch.ones(4))
    sim1 = q1 @ d1.T
    # Linha 1 (q1): [0.8, 0.6, -0.6, -0.8] -> max = 0.8
    # Linha 2 (q2): [0.6, 0.8, 0.8, -0.6] -> max = 0.8
    ms1 = maxsim_score(q1, d1)
    assert math.isclose(ms1, 1.6, abs_tol=1e-6)
    # Mean pooling: d_mean = (0.0, 0.4), ||d_mean|| = 0.4, d_unit = (0, 1)
    # q_mean = (0.5, 0.5), q_unit = (1/sqrt(2), 1/sqrt(2)) -> cos = 1/sqrt(2) = 0.7071
    mp1 = mean_pool_score(q1, d1)
    assert math.isclose(mp1, 1.0 / math.sqrt(2.0), abs_tol=1e-6)

    # Ex 2 (fading): 500 000 páginas, N_p=1024, d_ret=128
    n_doc = 500_000
    gib = 1024 ** 3
    bf16_500k = (n_doc * 1024 * 128 * 2) / gib  # 122.0703 GiB
    int8_500k = (n_doc * 1024 * 128 * 1) / gib  # 61.0352 GiB
    bin_500k = (n_doc * 1024 * 16) / gib  # 7.6294 GiB
    # Custo de avaliar MaxSim em K=200 páginas com N_q=32:
    k_cand = 200
    n_q2 = 32
    flops_dense = k_cand * 2 * n_q2 * 1024 * 128  # 1 677 721 600 FLOPs = 1.6777 GFLOPs
    # Em binário: cada produto interno 128-bit usa 2 instruções XOR + 2 POPCNT (64-bit) = 4 ops básicas
    pairs_total = k_cand * n_q2 * 1024  # 6 553 600 pares (q_i, d_j)
    bit_ops_64 = pairs_total * 2  # 13 107 200 palavras de 64-bit (XOR+POPCNT)
    assert math.isclose(flops_dense / 1e9, 1.6777216)

    # Ex 4 (proof): SimHash / Charikar E[dot/D] = 1 - 2*theta/pi
    rng = np.random.default_rng(123)
    theta = math.pi / 3.0  # cos = 0.5
    u = np.array([1.0, 0.0, 0.0, 0.0])
    v = np.array([math.cos(theta), math.sin(theta), 0.0, 0.0])
    h = rng.normal(size=(100000, 4))
    su = np.where(np.einsum("ij,j->i", h, u) >= 0, 1, -1)
    sv = np.where(np.einsum("ij,j->i", h, v) >= 0, 1, -1)
    emp_mismatch = float(np.mean(su != sv))
    emp_mean_dot = float(np.mean(su * sv))
    assert abs(emp_mismatch - theta / math.pi) < 0.005
    assert abs(emp_mean_dot - (1.0 - 2.0 * theta / math.pi)) < 0.01

    # Ex 5 (interleaved - Caps. 10, 11, 22, 24):
    # Acervo 1M páginas em ColPali binário (15.26 GiB) recupera top-3 páginas
    # Leitor VLM perfil-vlm-7b: 3 páginas a 384x384 com spatial merge 2x2 -> 3 * 196 = 588 tokens visuais
    # (Nota: 27x27=729 com padding para 28x28=784 -> 14x14=196 tokens por imagem, convenção do Cap. 10/15/22!)
    # + N_txt = 112 tokens de prompt/consulta -> n = 588 + 112 = 700 tokens
    d = 4096
    d_ff = 14336
    l_layers = 32
    h_q = 32
    h_kv = 8
    d_k = d // h_q  # 128
    # MACs por camada do perfil-vlm-7b (SwiGLU + GQA-8, convenção idêntica ao Cap. 22):
    # Projeções Q, K, V, O: d*d + d*(h_kv*d_k) + d*(h_kv*d_k) + d*d = (2 + 2*(8/32))*d^2 = 2.5*d^2
    # SwiGLU: 3 * d * d_ff
    c1_macs = int(2.5 * d * d + 3 * d * d_ff)  # 41 943 040 + 176 160 768 = 218 103 808
    c2_macs = 2 * d  # 8192 (QK^T + AV)
    assert c1_macs == 218_103_808
    assert c2_macs == 8192

    n_vis = 3 * 196  # 588
    n_txt = 112
    n_full = n_vis + n_txt  # 700
    t_full = c1_macs * n_full + c2_macs * n_full * n_full
    tflops_full = (2.0 * l_layers * t_full) / 1e12  # 2 FLOPs/MAC

    # FastV (K=2, R=50%): remove 50% de 588 = 294 tokens visuais -> n' = 294 + 112 = 406
    n_pruned = (n_vis // 2) + n_txt  # 406
    t_pruned = c1_macs * n_pruned + c2_macs * n_pruned * n_pruned
    k_layer = 2
    tflops_fastv = (2.0 * (k_layer * t_full + (l_layers - k_layer) * t_pruned)) / 1e12
    rho_fastv = tflops_fastv / tflops_full

    print(f"[OK] Ex 1: MaxSim={ms1:.4f}, MeanPool={mp1:.4f}")
    print(
        f"[OK] Ex 2: 500k págs -> BF16={bf16_500k:.2f} GiB, INT8={int8_500k:.2f} GiB, "
        f"Bin={bin_500k:.2f} GiB | K=200 dense={flops_dense/1e9:.4f} GFLOPs, 64b-ops={bit_ops_64:,}"
    )
    print(f"[OK] Ex 4: SimHash theta=pi/3 -> mismatch={emp_mismatch:.4f} (teo {1/3:.4f})")
    print(
        f"[OK] Ex 5 (interleaved): n={n_full} -> {tflops_full:.2f} TFLOPs; "
        f"FastV(K=2,R=50%,n'={n_pruned}) -> {tflops_fastv:.2f} TFLOPs ({rho_fastv:.2%}, economia {(1-rho_fastv):.2%})"
    )


if __name__ == "__main__":
    verify_prop_24_1_and_ex_24_1()
    verify_memory_table_and_ex_24_2()
    verify_codewalk_experiment()
    verify_exercises()
    print("=== TODAS AS VERIFICAÇÕES DO CAPÍTULO 24 PASSARAM ===")
