from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def verify_section_1_and_2_mha_equivalence() -> None:
    """Valida a equivalencia exata entre Concat(H^(i)) W_O e soma de subespacos (Eq. 5.1 e 5.2)."""
    torch.manual_seed(42)
    T, d, h = 6, 16, 4
    d_k = d // h

    X = torch.randn(T, d, dtype=torch.float64)
    W_Q = torch.randn(d, d, dtype=torch.float64) * 0.25
    W_K = torch.randn(d, d, dtype=torch.float64) * 0.25
    W_V = torch.randn(d, d, dtype=torch.float64) * 0.25
    W_O = torch.randn(d, d, dtype=torch.float64) * 0.25

    mask = torch.triu(torch.full((T, T), float("-inf"), dtype=torch.float64), diagonal=1)

    # Forma 1: concatenacao das h cabecas seguida de projecao W_O
    heads = []
    for i in range(h):
        sl = slice(i * d_k, (i + 1) * d_k)
        Q_i = X @ W_Q[:, sl]
        K_i = X @ W_K[:, sl]
        V_i = X @ W_V[:, sl]
        P_i = F.softmax((Q_i @ K_i.T) / math.sqrt(d_k) + mask, dim=-1)
        heads.append(P_i @ V_i)
    Y_concat = torch.cat(heads, dim=-1) @ W_O

    # Forma 2: soma direta de circuitos QK e OV de baixo posto no fluxo residual
    Y_sum = torch.zeros(T, d, dtype=torch.float64)
    for i in range(h):
        sl = slice(i * d_k, (i + 1) * d_k)
        W_Qi = W_Q[:, sl]
        W_Ki = W_K[:, sl]
        W_Vi = W_V[:, sl]
        W_Oi = W_O[sl, :]

        W_QKi = W_Qi @ W_Ki.T
        W_OVi = W_Vi @ W_Oi
        assert int(torch.linalg.matrix_rank(W_QKi).item()) <= d_k
        assert int(torch.linalg.matrix_rank(W_OVi).item()) <= d_k

        P_i = F.softmax((X @ W_QKi @ X.T) / math.sqrt(d_k) + mask, dim=-1)
        Y_sum = Y_sum + P_i @ X @ W_OVi

    assert torch.allclose(Y_concat, Y_sum, atol=1e-12)

    # Teste de sanidade: W_O = I_d injeta H^(i) em blocos disjuntos de coordenadas
    I_d = torch.eye(d, dtype=torch.float64)
    Y_id = torch.cat(heads, dim=-1) @ I_d
    for i in range(h):
        sl = slice(i * d_k, (i + 1) * d_k)
        assert torch.allclose(Y_id[:, sl], heads[i], atol=1e-12)

    # Caso limite h = 1 recupera atencao de cabeca unica + W_O
    Q_all = X @ W_Q
    K_all = X @ W_K
    V_all = X @ W_V
    P_single = F.softmax((Q_all @ K_all.T) / math.sqrt(d) + mask, dim=-1)
    Y_single = (P_single @ V_all) @ W_O
    assert Y_single.shape == (T, d)


def verify_checkpoint_circuitos() -> float:
    """Valida cap05-chk-posto-circuitos: razao d^2 / (2 d d_k) = h / 2 no Lumen-Nano."""
    d, h, d_k = 128, 4, 32
    assert d == h * d_k
    dense_params = d * d
    factored_params = d * d_k + d_k * d
    ratio = dense_params / factored_params
    assert dense_params == 16_384
    assert factored_params == 8_192
    assert abs(ratio - 2.0) < 1e-12
    assert abs(ratio - (h / 2.0)) < 1e-12

    # Traps:
    assert abs(dense_params / (d * d_k) - 4.0) < 1e-12  # contou apenas W_V^(1)
    assert abs(factored_params / dense_params - 0.5) < 1e-12  # inverteu a razao
    assert d_k == 32  # confundiu razao de parametros com posto maximo d_k
    return float(ratio)


def verify_section_3_table_and_accounting() -> None:
    """Valida Eq. (5.4) e toda a Tabela 5.1 para Lumen-Nano, Lumen-7B e Lumen-70B (BF16)."""
    b = 2  # BF16 = 2 bytes

    def attn_params(d: int, h: int, n_kv: int) -> int:
        d_k = d // h
        p1 = 2 * d * d + 2 * d * (n_kv * d_k)
        p2 = int(round(2 * d * d * (1.0 + n_kv / h)))
        assert p1 == p2
        return p1

    def kv_bytes_per_token(L: int, d: int, h: int, n_kv: int, bytes_per_elem: int = 2) -> int:
        d_k = d // h
        return 2 * L * n_kv * d_k * bytes_per_elem

    # Lumen-Nano: L=4, d=128, h=4, n_kv=2, d_k=32, T_max=256
    assert attn_params(128, 4, 4) == 65_536
    assert attn_params(128, 4, 2) == 49_152
    assert attn_params(128, 4, 1) == 40_960
    assert kv_bytes_per_token(4, 128, 4, 4, b) == 2_048  # 2 KiB
    assert kv_bytes_per_token(4, 128, 4, 2, b) == 1_024  # 1 KiB
    assert kv_bytes_per_token(4, 128, 4, 1, b) == 512    # 0.5 KiB

    # Lumen-7B: L=32, d=4096, h=32, n_kv=8, d_k=128, T_max=8192
    assert attn_params(4096, 32, 32) == 67_108_864
    assert attn_params(4096, 32, 8) == 41_943_040
    assert attn_params(4096, 32, 1) == 34_603_008
    assert kv_bytes_per_token(32, 4096, 32, 32, b) == 512 * 1024  # 512 KiB
    assert kv_bytes_per_token(32, 4096, 32, 8, b) == 128 * 1024   # 128 KiB (4x menor)
    assert kv_bytes_per_token(32, 4096, 32, 1, b) == 16 * 1024    # 16 KiB (32x menor)
    assert kv_bytes_per_token(32, 4096, 32, 32, b) * 8192 == 4 * 1024**3     # 4 GiB
    assert kv_bytes_per_token(32, 4096, 32, 8, b) * 8192 == 1 * 1024**3      # 1 GiB
    assert kv_bytes_per_token(32, 4096, 32, 1, b) * 8192 == 128 * 1024**2    # 128 MiB

    # Lumen-70B: L=80, d=8192, h=64, n_kv=8, d_k=128, T_max=8192
    assert attn_params(8192, 64, 64) == 268_435_456
    assert attn_params(8192, 64, 8) == 150_994_944
    assert attn_params(8192, 64, 1) == 136_314_880
    assert kv_bytes_per_token(80, 8192, 64, 64, b) == 2_560 * 1024  # 2.5 MiB
    assert kv_bytes_per_token(80, 8192, 64, 8, b) == 320 * 1024     # 320 KiB (8x menor)
    assert kv_bytes_per_token(80, 8192, 64, 1, b) == 40 * 1024      # 40 KiB (64x menor)
    assert kv_bytes_per_token(80, 8192, 64, 64, b) * 8192 == 20 * 1024**3     # 20 GiB
    assert kv_bytes_per_token(80, 8192, 64, 8, b) * 8192 == int(2.5 * 1024**3)  # 2.5 GiB
    assert kv_bytes_per_token(80, 8192, 64, 1, b) * 8192 == 320 * 1024**2     # 320 MiB


def verify_checkpoint_gqa_ratio() -> float:
    """Valida cap05-chk-gqa-param-ratio: fracao percentual P_GQA / P_MHA para h=32, n_kv=8."""
    h, n_kv = 32, 8
    remaining_pct = 100.0 * (1.0 + n_kv / h) / 2.0
    assert abs(remaining_pct - 62.5) < 1e-12

    # Traps:
    assert abs(100.0 * (n_kv / h) - 25.0) < 1e-12          # confundiu com fracao do KV
    assert abs(100.0 - remaining_pct - 37.5) < 1e-12       # calculou fracao reduzida
    assert abs(100.0 * (3.0 + n_kv / h) / 4.0 - 81.25) < 1e-12  # reduziu so K ou so V
    return float(remaining_pct)


def verify_worked_example() -> None:
    """Valida Exemplo 5.1: equivalencia soma-de-cabecas (T=2, d=4, h=2) e orcamento Lumen-7B."""
    # Parte A: T=2, d=4, h=2, d_k=2
    X = np.array([
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
    ])
    W_Q1 = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    W_K1 = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    W_V1 = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])

    W_Q2 = np.zeros((4, 2))
    W_K2 = np.zeros((4, 2))
    W_V2 = np.array([[0.0, 0.0], [0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])

    W_O1 = np.array([
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, -1.0],
    ])
    W_O2 = np.array([
        [0.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0, 0.0],
    ])
    W_O = np.vstack([W_O1, W_O2])

    def causal_softmax(scores: np.ndarray) -> np.ndarray:
        masked = scores.copy()
        masked[0, 1] = -np.inf
        shifted = masked - np.max(masked, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=-1, keepdims=True)

    d_k = 2
    S1 = (X @ W_Q1) @ (X @ W_K1).T / math.sqrt(d_k)
    P1 = causal_softmax(S1)
    p10 = 1.0 / (1.0 + math.exp(-1.0 / math.sqrt(2.0)))
    p11 = 1.0 - p10
    assert abs(p10 - 0.66976155) < 1e-6
    assert abs(p11 - 0.33023845) < 1e-6
    assert np.allclose(P1, [[1.0, 0.0], [p10, p11]], atol=1e-12)

    S2 = (X @ W_Q2) @ (X @ W_K2).T / math.sqrt(d_k)
    P2 = causal_softmax(S2)
    assert np.allclose(P2, [[1.0, 0.0], [0.5, 0.5]], atol=1e-12)

    H1 = P1 @ (X @ W_V1)
    H2 = P2 @ (X @ W_V2)
    assert np.allclose(H1, [[1.0, 0.0], [p10, p11]], atol=1e-12)
    assert np.allclose(H2, [[2.0, 0.0], [1.0, 1.0]], atol=1e-12)

    Y_concat = np.hstack([H1, H2]) @ W_O
    Y_head1 = H1 @ W_O1
    Y_head2 = H2 @ W_O2
    Y_sum = Y_head1 + Y_head2
    assert np.allclose(Y_concat, Y_sum, atol=1e-12)

    assert np.allclose(Y_head1[0], [1.0, 0.0, 1.0, 0.0])
    assert np.allclose(Y_head2[0], [0.0, 2.0, 0.0, 2.0])
    assert np.allclose(Y_sum[0], [1.0, 2.0, 1.0, 2.0])
    assert np.allclose(Y_head1[1], [p10, p11, p10, -p11])
    assert np.allclose(Y_head2[1], [1.0, 1.0, -1.0, 1.0])
    assert np.allclose(Y_sum[1], [1.66976155, 1.33023845, -0.33023845, 0.66976155], atol=1e-6)

    # Parte B: Lumen-7B (L=32, d=4096, h=32, n_kv=8, d_k=128, T=8192, BF16)
    L, d, h, n_kv, d_k_7b, T_7b, b = 32, 4096, 32, 8, 128, 8192, 2
    p_mha = 4 * d * d
    p_gqa = 2 * d * d + 2 * d * (n_kv * d_k_7b)
    assert p_mha == 67_108_864
    assert p_gqa == 41_943_040
    assert p_mha - p_gqa == 25_165_824

    kv_mha_gib = (2 * L * h * d_k_7b * b * T_7b) / (1024**3)
    kv_gqa_gib = (2 * L * n_kv * d_k_7b * b * T_7b) / (1024**3)
    assert abs(kv_mha_gib - 4.0) < 1e-12
    assert abs(kv_gqa_gib - 1.0) < 1e-12
    assert abs((kv_mha_gib - kv_gqa_gib) - 3.0) < 1e-12


def verify_codewalk_logic() -> None:
    """Espelha exatamente cap05-code-gqa-lumen-nano e valida shapes, parametros e equivalencia."""
    class GroupedQueryAttention(nn.Module):
        def __init__(self, d_model: int, n_heads: int, n_kv_heads: int) -> None:
            super().__init__()
            assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.group_size = n_heads // n_kv_heads
            self.d_k = d_model // n_heads
            self.w_q = nn.Linear(d_model, n_heads * self.d_k, bias=False)
            self.w_k = nn.Linear(d_model, n_kv_heads * self.d_k, bias=False)
            self.w_v = nn.Linear(d_model, n_kv_heads * self.d_k, bias=False)
            self.w_o = nn.Linear(n_heads * self.d_k, d_model, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, d = x.shape
            q = self.w_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
            k = self.w_k(x).view(B, T, self.n_kv_heads, self.d_k).transpose(1, 2)
            v = self.w_v(x).view(B, T, self.n_kv_heads, self.d_k).transpose(1, 2)
            k = k.repeat_interleave(self.group_size, dim=1)
            v = v.repeat_interleave(self.group_size, dim=1)

            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
            mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
            weights = F.softmax(scores + mask, dim=-1)
            out = (weights @ v).transpose(1, 2).contiguous().view(B, T, d)
            return self.w_o(out)

    def sum_of_heads_reference(attn: GroupedQueryAttention, x: torch.Tensor) -> torch.Tensor:
        _, T, _ = x.shape
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
        y_sum = torch.zeros_like(x)
        wq, wk, wv, wo = attn.w_q.weight.T, attn.w_k.weight.T, attn.w_v.weight.T, attn.w_o.weight.T
        for i in range(attn.n_heads):
            j = i // attn.group_size
            sq = slice(i * attn.d_k, (i + 1) * attn.d_k)
            skv = slice(j * attn.d_k, (j + 1) * attn.d_k)
            q_i, k_j, v_j = x @ wq[:, sq], x @ wk[:, skv], x @ wv[:, skv]
            p_i = F.softmax((q_i @ k_j.transpose(-2, -1)) / math.sqrt(attn.d_k) + mask, dim=-1)
            y_sum = y_sum + (p_i @ v_j) @ wo[sq, :]
        return y_sum

    torch.manual_seed(0)
    gqa = GroupedQueryAttention(d_model=128, n_heads=4, n_kv_heads=2)
    x = torch.randn(2, 8, 128)
    y_concat = gqa(x)
    y_sum = sum_of_heads_reference(gqa, x)
    max_diff = (y_concat - y_sum).abs().max().item()
    assert y_concat.shape == (2, 8, 128)
    assert sum(p.numel() for p in gqa.parameters()) == 49_152
    assert max_diff < 1e-6


def verify_ex_01() -> float:
    """Ex. 1 (warmup): Contabilidade de parametros e estado K,V para L=24, d=2048, h=16, n_kv=4."""
    L, d, h, n_kv, b = 24, 2048, 16, 4, 2
    d_k = d // h
    g = h // n_kv
    assert d_k == 128 and g == 4

    p_attn = 2 * d * d + 2 * d * (n_kv * d_k)
    assert p_attn == 10_485_760

    kv_bytes = 2 * L * n_kv * d_k * b
    kv_kib = kv_bytes / 1024
    assert kv_bytes == 49_152
    assert abs(kv_kib - 48.0) < 1e-12

    # Traps:
    assert abs((2 * L * h * d_k * b) / 1024 - 192.0) < 1e-12  # usou MHA (h=16)
    assert abs((L * n_kv * d_k * b) / 1024 - 24.0) < 1e-12    # esqueceu fator 2 (K e V ou BF16)
    assert abs((2 * 1 * n_kv * d_k * b) / 1024 - 2.0) < 1e-12 # calculou apenas 1 camada
    return float(kv_kib)


def verify_ex_02() -> float:
    """Ex. 2 (fading): Circuitos OV e soma de duas cabecas em T=2, d=4, h=2."""
    X = np.array([
        [1.0, 2.0, 0.0, -1.0],
        [0.0, 1.0, 1.0, 0.0],
    ])
    P1 = np.array([[1.0, 0.0], [0.25, 0.75]])
    P2 = np.array([[1.0, 0.0], [0.5, 0.5]])

    W_V1 = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    W_O1 = np.array([[3.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    W_V2 = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    W_O2 = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]])

    W_OV1 = W_V1 @ W_O1
    W_OV2 = W_V2 @ W_O2
    assert np.linalg.matrix_rank(W_OV1) == 2
    assert np.linalg.matrix_rank(W_OV2) == 2

    y1_t2 = (P1[1] @ X) @ W_OV1
    y2_t2 = (P2[1] @ X) @ W_OV2
    y_sum_t2 = y1_t2 + y2_t2

    assert np.allclose(P1[1] @ X, [0.25, 1.25, 0.75, -0.25])
    assert np.allclose(P2[1] @ X, [0.5, 1.5, 0.5, -0.5])
    assert np.allclose(y1_t2, [0.75, 1.25, 0.25, 1.25])
    assert np.allclose(y2_t2, [0.5, 0.5, -0.5, 0.5])
    assert np.allclose(y_sum_t2, [1.25, 1.75, -0.25, 1.75])

    # Verificacao via concatenacao + W_O
    H1 = P1 @ (X @ W_V1)
    H2 = P2 @ (X @ W_V2)
    W_O = np.vstack([W_O1, W_O2])
    Y_concat = np.hstack([H1, H2]) @ W_O
    assert np.allclose(Y_concat[1], y_sum_t2, atol=1e-12)

    # Traps para a 1a coordenada de y_sum_t2 (1.25):
    assert abs(y1_t2[0] - 0.75) < 1e-12  # so cabeca 1
    assert abs(y2_t2[0] - 0.5) < 1e-12   # so cabeca 2
    assert abs(H1[1, 0] - 0.25) < 1e-12  # esqueceu W_O
    assert abs(((P2[1] @ X) @ W_OV1)[0] + y2_t2[0] - 2.0) < 1e-12  # usou P2 nas duas cabecas

    return float(y_sum_t2[0])


def verify_ex_03() -> float:
    """Ex. 3 (variation_chain): Capacidade de lote do Lumen-70B em 80 GiB sob MHA, GQA e MQA."""
    L, d, h, d_k, T, b = 80, 8192, 64, 128, 8192, 2
    budget_bytes = 80 * 1024**3

    def seqs_fit(n_kv: int) -> float:
        per_seq = 2 * L * n_kv * d_k * b * T
        return budget_bytes / per_seq

    seqs_mha = seqs_fit(64)
    seqs_gqa = seqs_fit(8)
    seqs_mqa = seqs_fit(1)
    assert abs(seqs_mha - 4.0) < 1e-12
    assert abs(seqs_gqa - 32.0) < 1e-12
    assert abs(seqs_mqa - 256.0) < 1e-12

    # (d) Fracao percentual de parametros de atencao removidos (MHA -> GQA n_kv=8)
    p_mha = 4 * d * d
    p_gqa = 2 * d * d + 2 * d * (8 * d_k)
    removed_pct = 100.0 * (p_mha - p_gqa) / p_mha
    assert abs(removed_pct - 43.75) < 1e-12

    # Traps para item (b) (32 sequencias):
    assert abs(seqs_mha - 4.0) < 1e-12
    assert abs(seqs_mqa - 256.0) < 1e-12
    assert abs((budget_bytes / (L * 8 * d_k * b * T)) - 64.0) < 1e-12  # esqueceu fator 2 (K e V)
    assert abs((budget_bytes / (2 * L * 8 * d_k * 4 * T)) - 16.0) < 1e-12  # usou FP32 (b=4)
    return float(seqs_gqa)


def verify_ex_04() -> None:
    """Ex. 4 (claim_eval): Contraexemplo MQA/GQA com posto 2 vs. teto de posto 1 em cabeca unica."""
    # T=2, d=2, h=2, n_kv=1, d_k=1
    X = np.array([[1.0, 0.0], [0.0, 1.0]])
    W_K = np.array([[1.0], [-1.0]])
    W_V = np.array([[1.0], [1.0]])
    W_Q1 = np.array([[2.0], [2.0]])
    W_Q2 = np.array([[-2.0], [-2.0]])
    W_O1 = np.array([[1.0, 0.0]])
    W_O2 = np.array([[0.0, 1.0]])

    def softmax_rows(S: np.ndarray) -> np.ndarray:
        sh = S - np.max(S, axis=-1, keepdims=True)
        e = np.exp(sh)
        return e / np.sum(e, axis=-1, keepdims=True)

    # Sem mascara (ou avaliando dois tokens ja visiveis no passo t=2, ou sequencia bidirecional / dois prefixos):
    # Usando mascara causal no passo 2 com X_alt = [[1, 0], [0, 1]] e valores diferentes em cada linha:
    # Vamos usar X = [[1, 0], [0, 2]] com W_V = [[1], [1]] -> V = [[1], [2]],
    # assim na linha 0 (mascara causal): P1[0] = P2[0] = [1, 0] -> y0 = [1, 1],
    # na linha 1 (ve pos 0 e 1):
    # K = X @ W_K = [[1], [-2]]; Q1 = [[2], [4]] -> S1[1] = [4, -8]; Q2 = [[-2], [-4]] -> S2[1] = [-4, 8]
    X_c = np.array([[1.0, 0.0], [0.0, 2.0]])
    K = X_c @ W_K
    V = X_c @ W_V
    assert np.allclose(K, [[1.0], [-2.0]])
    assert np.allclose(V, [[1.0], [2.0]])

    mask = np.array([[0.0, -np.inf], [0.0, 0.0]])
    P1 = softmax_rows((X_c @ W_Q1) @ K.T + mask)
    P2 = softmax_rows((X_c @ W_Q2) @ K.T + mask)

    Y_mqa = (P1 @ V) @ W_O1 + (P2 @ V) @ W_O2
    # Y_mqa tem linha 0 = [1, 1] e linha 1 ~ [1, 2], cujo determinante e ~1 != 0 -> posto 2!
    assert np.linalg.matrix_rank(Y_mqa) == 2
    assert abs(Y_mqa[0, 0] - 1.0) < 1e-12 and abs(Y_mqa[0, 1] - 1.0) < 1e-12
    assert abs(Y_mqa[1, 0] - 1.0) < 1e-4 and abs(Y_mqa[1, 1] - 2.0) < 1e-4

    # Qualquer cabeca unica com d_k = 1 gera Y_single = (P @ V_single) @ W_O_single,
    # onde (P @ V_single) tem formato (2, 1) e W_O_single tem formato (1, 2) -> posto <= 1!
    for seed in range(5):
        rng = np.random.default_rng(seed)
        v_s = rng.standard_normal((2, 1))
        wo_s = rng.standard_normal((1, 2))
        assert np.linalg.matrix_rank(v_s @ wo_s) <= 1

    # Condicao suficiente: se P1 == P2 == P, entao (P V) W_O1 + (P V) W_O2 = (P V) (W_O1 + W_O2)
    Y_same_p = (P1 @ V) @ W_O1 + (P1 @ V) @ W_O2
    Y_fused = (P1 @ V) @ (W_O1 + W_O2)
    assert np.allclose(Y_same_p, Y_fused, atol=1e-12)
    assert np.linalg.matrix_rank(Y_fused) <= 1


def verify_ex_05() -> float:
    """Ex. 5 (interleaved cap03+cap04+cap05): Escala 1/sqrt(d_k), variancia residual e razao P_attn/P_WE."""
    L, d, h, n_kv, d_k, V = 4, 128, 4, 2, 32, 512

    # (a) Fatores de escala
    s_single = 1.0 / math.sqrt(d)
    s_multi = 1.0 / math.sqrt(d_k)
    assert abs(s_single - 0.08838835) < 1e-6
    assert abs(s_multi - 0.17677670) < 1e-6
    assert abs(s_multi / s_single - 2.0) < 1e-12

    # (b) Variancia da soma residual x^(l) + sum_{i=1}^4 H^(i) W_O^(i)
    var_x = 1.0
    var_each_head = 0.25
    var_gqa = h * var_each_head
    var_total = var_x + var_gqa
    assert abs(var_gqa - 1.0) < 1e-12
    assert abs(var_total - 2.0) < 1e-12
    assert abs(math.sqrt(var_total) - 1.41421356) < 1e-6

    # Verificacao Monte Carlo rapida da aditividade de variancia
    rng = np.random.default_rng(7)
    n_samples = 200_000
    x_mc = rng.normal(0.0, 1.0, size=n_samples)
    heads_mc = rng.normal(0.0, math.sqrt(var_each_head), size=(h, n_samples))
    y_mc = x_mc + np.sum(heads_mc, axis=0)
    assert abs(float(np.var(y_mc)) - 2.0) < 0.03

    # (c) Razao exata P_attn_total (4 camadas GQA) / P_WE (weight tying)
    p_attn_layer_gqa = 2 * d * d + 2 * d * (n_kv * d_k)
    p_attn_total_gqa = L * p_attn_layer_gqa
    p_we = V * d
    ratio = p_attn_total_gqa / p_we
    assert p_attn_layer_gqa == 49_152
    assert p_attn_total_gqa == 196_608
    assert p_we == 65_536
    assert abs(ratio - 3.0) < 1e-12

    # Traps:
    assert abs((L * 4 * d * d) / p_we - 4.0) < 1e-12      # usou MHA em vez de GQA
    assert abs(p_attn_layer_gqa / p_we - 0.75) < 1e-12    # esqueceu multiplicar por L=4 camadas
    assert abs(p_attn_total_gqa / (2 * p_we) - 1.5) < 1e-12  # sem weight tying (2|V|d)
    return float(ratio)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap05.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
                assert abs(got - expected) <= 1e-9, f"{bid}: expected {expected}, got {got}"
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_section_1_and_2_mha_equivalence()
    chk_circuitos = verify_checkpoint_circuitos()
    verify_section_3_table_and_accounting()
    chk_gqa_ratio = verify_checkpoint_gqa_ratio()
    verify_worked_example()
    verify_codewalk_logic()
    ex01_kib = verify_ex_01()
    ex02_coord = verify_ex_02()
    ex03_seqs = verify_ex_03()
    verify_ex_04()
    ex05_ratio = verify_ex_05()

    validate_env_numeric_checks({
        "cap05-chk-posto-circuitos": chk_circuitos,
        "cap05-chk-gqa-param-ratio": chk_gqa_ratio,
        "cap05-ex-01": ex01_kib,
        "cap05-ex-02": ex02_coord,
        "cap05-ex-03": ex03_seqs,
        "cap05-ex-05": ex05_ratio,
    })
    print("cap05_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
