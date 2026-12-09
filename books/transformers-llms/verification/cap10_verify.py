from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn.functional as F


def verify_section_1_floating_point_table_and_swamping() -> None:
    """Valida a Tabela 10.1 (FP32, FP16, BF16, FP8 E4M3/E5M2) e o pitfall de swamping."""
    # FP32: 1/8/23, bias 127
    fp32_eps = 2.0**-23
    fp32_min_normal = 2.0 ** (1 - 127)
    fp32_max = (2.0 - 2.0**-23) * (2.0**127)
    assert abs(fp32_eps - float(np.finfo(np.float32).eps)) < 1e-15
    assert abs(fp32_min_normal - float(np.finfo(np.float32).tiny)) < 1e-45
    assert abs(fp32_max - float(np.finfo(np.float32).max)) / fp32_max < 1e-6

    # FP16: 1/5/10, bias 15
    fp16_eps = 2.0**-10
    fp16_min_normal = 2.0 ** (1 - 15)
    fp16_max = (2.0 - 2.0**-10) * (2.0**15)
    assert fp16_max == 65504.0
    assert abs(fp16_eps - float(np.finfo(np.float16).eps)) < 1e-12
    assert abs(fp16_min_normal - float(np.finfo(np.float16).tiny)) < 1e-12
    assert fp16_max == float(np.finfo(np.float16).max)
    fp16_min_subnormal = 2.0 ** (-14 - 10)
    assert abs(fp16_min_subnormal - 5.960464477539063e-8) < 1e-15

    # BF16: 1/8/7, bias 127
    bf16_eps = 2.0**-7
    bf16_min_normal = 2.0 ** (1 - 127)
    bf16_max = (2.0 - 2.0**-7) * (2.0**127)
    assert abs(bf16_eps - 0.0078125) < 1e-15
    assert abs(bf16_eps - float(torch.finfo(torch.bfloat16).eps)) < 1e-12
    assert abs(bf16_min_normal - float(torch.finfo(torch.bfloat16).tiny)) < 1e-45
    assert abs(bf16_max - float(torch.finfo(torch.bfloat16).max)) / bf16_max < 1e-6
    assert abs(bf16_max - 3.3895313892515355e38) / bf16_max < 1e-6

    # FP8 E4M3 (IEEE/OCP sem Inf; max expoente enviesado 15 com mantissa 110 -> 1.75 * 2^8 = 448)
    e4m3_eps = 2.0**-3
    e4m3_min_normal = 2.0 ** (1 - 7)
    e4m3_max = (1.0 + 6.0 / 8.0) * (2.0 ** (15 - 7))
    assert e4m3_eps == 0.125
    assert e4m3_min_normal == 2.0**-6
    assert e4m3_max == 448.0

    # FP8 E5M2 (bias 15, expoente 31 reservado para Inf/NaN -> max expoente 30, mantissa 11 -> 1.75 * 2^15 = 57344)
    e5m2_eps = 2.0**-2
    e5m2_min_normal = 2.0 ** (1 - 15)
    e5m2_max = (1.0 + 3.0 / 4.0) * (2.0 ** (30 - 15))
    assert e5m2_eps == 0.25
    assert e5m2_min_normal == 2.0**-14
    assert e5m2_max == 57344.0

    # Sanidade da Eq. (10.1): em BF16, 1.0 + 2^-7 = 1.0078125 e 1.0 + 1e-3 arredonda para 1.0
    one_bf16 = torch.tensor(1.0, dtype=torch.bfloat16)
    next_bf16 = torch.tensor(1.0 + 2.0**-7, dtype=torch.bfloat16)
    assert float(next_bf16) == 1.0078125
    swamped = (one_bf16 - torch.tensor(1e-3, dtype=torch.bfloat16))
    assert float(swamped) == 1.0

    # Pitfall: 10_000 passos de subtracao de 1e-3 diretamente em BF16 nao alteram w = 1.0
    w_bf16 = torch.tensor(1.0, dtype=torch.bfloat16)
    step_bf16 = torch.tensor(1e-3, dtype=torch.bfloat16)
    for _ in range(100):
        w_bf16 = w_bf16 - step_bf16
    assert float(w_bf16) == 1.0


def verify_checkpoint_swamping() -> float:
    """Valida cap10-chk-swamping: ulp_BF16(2.0) = 2^-6 e limiar 1/2 ulp = 2^-7 = 0.0078125."""
    w = 2.0
    exp_w = int(math.floor(math.log2(w)))
    assert exp_w == 1
    ulp_bf16 = 2.0 ** (exp_w - 7)
    half_ulp = 0.5 * ulp_bf16
    assert ulp_bf16 == 0.015625
    assert half_ulp == 0.0078125

    # Round-to-nearest-even: 2.0 tem mantissa 0 (par), logo 2.0 + 2^-7 ainda arredonda para 2.0
    w_t = torch.tensor(2.0, dtype=torch.bfloat16)
    assert float((w_t.float() + half_ulp).to(torch.bfloat16)) == 2.0
    assert float((w_t.float() + half_ulp * 1.01).to(torch.bfloat16)) == 2.0 + ulp_bf16

    # Traps verificados:
    assert ulp_bf16 == 0.015625  # esqueceu fator 1/2
    assert 0.5 * (2.0**-7) == 0.00390625  # calculou em w = 1.0
    assert 0.5 * (2.0 ** (1 - 10)) == 0.0009765625  # usou FP16 (p=10)
    return half_ulp


def verify_section_2_roofline_and_standard_io() -> None:
    """Valida H100 SXM5 ridge point, GEMM N=4096, softmax e razao T/d_k no Lumen-7B."""
    pi_peak = 989e12  # FLOP/s (BF16 Tensor Core denso)
    beta_hbm = 3.35e12  # B/s (HBM3)
    i_star = pi_peak / beta_hbm
    assert abs(i_star - 295.2238805970149) < 1e-6

    # GEMM quadrada N x N em BF16 (b = 2 B): 2 N^3 / (3 N^2 * 2) = N / 3
    N = 4096
    i_gemm = (2 * (N**3)) / (3 * (N**2) * 2)
    assert abs(i_gemm - 4096.0 / 3.0) < 1e-9
    assert abs(i_gemm - 1365.3333333333333) < 1e-6
    assert i_gemm > i_star

    # Softmax por linha em S (T x T) em BF16: ~5 T^2 FLOPs, le S e escreve P (4 T^2 bytes)
    i_softmax = 5.0 / 4.0
    assert i_softmax == 1.25
    assert i_star / i_softmax > 230.0

    # Trafego padrao da SDPA: 4 T d_k + 4 T^2 elementos; para Lumen-7B (d_k=128, T=8192)
    T, d_k, h, b = 8192, 128, 32, 2
    ratio_sp_to_qkvo = (4 * T * T) / (4 * T * d_k)
    assert ratio_sp_to_qkvo == 64.0

    # Memoria de (S, P) em BF16 numa camada do Lumen-7B (B=1, h=32, T=8192)
    sp_bytes_layer = 2 * h * (T**2) * b
    assert sp_bytes_layer == 8 * (2**30)  # exatamente 8.0 GiB


def verify_worked_example_online_softmax() -> None:
    """Valida Exemplo 10.1: rastreamento numerico de 2 blocos B_c = 2 no online softmax."""
    s = torch.tensor([1.0, 3.0, 4.0, 2.0], dtype=torch.float64)
    V = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 1.0], [2.0, 4.0]], dtype=torch.float64)

    # Referencia global exata
    p_ref = F.softmax(s, dim=0)
    o_ref = p_ref @ V

    # Bloco 1: s1 = [1, 3], V1
    s1, V1 = s[:2], V[:2]
    m1 = float(s1.max())
    p1_tilde = torch.exp(s1 - m1)
    l1 = float(p1_tilde.sum())
    o1_tilde = p1_tilde @ V1

    assert m1 == 3.0
    assert abs(float(p1_tilde[0]) - math.exp(-2.0)) < 1e-12
    assert abs(l1 - (1.0 + math.exp(-2.0))) < 1e-12
    assert abs(l1 - 1.1353352832366128) < 1e-12
    assert abs(float(o1_tilde[0]) - 0.1353352832366128) < 1e-12
    assert abs(float(o1_tilde[1]) - 2.0) < 1e-12

    # Bloco 2: s2 = [4, 2], V2
    s2, V2 = s[2:], V[2:]
    m2_tilde = float(s2.max())
    p2_tilde = torch.exp(s2 - m2_tilde)
    l2_tilde = float(p2_tilde.sum())

    m2 = max(m1, m2_tilde)
    alpha = math.exp(m1 - m2)
    beta = math.exp(m2_tilde - m2)
    l2 = alpha * l1 + beta * l2_tilde
    o2_tilde = alpha * o1_tilde + (beta * p2_tilde) @ V2
    o_online = o2_tilde / l2

    assert m2 == 4.0
    assert abs(alpha - math.exp(-1.0)) < 1e-12
    assert beta == 1.0
    assert abs(l2 - 1.5530017927759192) < 1e-12
    assert abs(float(o2_tilde[0]) - 3.3204576348410897) < 1e-12
    assert abs(float(o2_tilde[1]) - 2.2771000152893355) < 1e-12
    assert abs(float(o_online[0]) - 2.138090020428067) < 1e-12
    assert abs(float(o_online[1]) - 1.4662571710359227) < 1e-12
    assert torch.allclose(o_online, o_ref, atol=1e-12)


def verify_section_4_chart_and_worked_example_roofline() -> None:
    """Valida o Grafico 10.1 (escala log) e o Exemplo 10.2 (Roofline + Lumen-7B T=8192)."""
    h = 32
    d_k = 128
    Ts = [512, 1024, 2048, 4096, 8192, 16384, 32768]
    expected_std_mib = [32.0, 128.0, 512.0, 2048.0, 8192.0, 32768.0, 131072.0]
    expected_flash_mib = [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0]

    for idx, T in enumerate(Ts):
        std_mib = (2 * h * (T**2) * 2) / (2**20)
        flash_mib = (h * T * 4) / (2**20)
        assert std_mib == expected_std_mib[idx]
        assert flash_mib == expected_flash_mib[idx]
        assert std_mib / flash_mib == T

    # Exemplo 10.2: Lumen-7B, T = 8192, h = 32, d_k = 128, B_r = B_c = 128 (T_r = T_c = 64)
    T = 8192
    Br = Bc = 128
    Tr = T // Br
    assert Tr == 64

    # Padrao: 4 T d_k + 4 T^2 elementos BF16 por cabeca
    std_elems_head = 4 * T * d_k + 4 * (T**2)
    std_bytes_head = std_elems_head * 2
    assert std_bytes_head == 520 * (2**20)  # 520 MiB exatos
    std_bytes_layer = h * std_bytes_head
    assert std_bytes_layer == 16640 * (2**20)  # 16 640 MiB = 16.25 GiB
    assert std_bytes_layer / (2**30) == 16.25

    # FLOPs padrao (denso 4 T^2 d_k por cabeca) e intensidade
    flops_std_head = 4 * (T**2) * d_k
    assert flops_std_head == 34_359_738_368
    i_std = flops_std_head / std_bytes_head
    assert abs(i_std - 63.01538461538461) < 1e-6

    # FlashAttention causal (outer-Q): Q (T d_k), O (T d_k), K/V nos blocos j <= i:
    # sum_{i=1}^{Tr} i * 2 * Bc * d_k = Tr(Tr+1) * Bc * d_k = (Tr + 1) * T * d_k
    flash_kv_elems_head = (Tr + 1) * T * d_k
    flash_bf16_elems_head = 2 * T * d_k + flash_kv_elems_head
    assert flash_bf16_elems_head == 67 * T * d_k
    flash_bytes_head = flash_bf16_elems_head * 2 + T * 4  # + L_i em FP32 (32 KiB)
    assert flash_bf16_elems_head * 2 == 134 * (2**20)
    assert T * 4 == 32 * (2**10)
    flash_bytes_layer = h * flash_bytes_head
    assert flash_bytes_layer == 4289 * (2**20)  # 4 289 MiB exatos (~4.188 GiB)

    traffic_reduction = std_bytes_layer / flash_bytes_layer
    assert abs(traffic_reduction - (16640.0 / 4289.0)) < 1e-12
    assert abs(traffic_reduction - 3.8796922359524365) < 1e-6

    # FLOPs efetivos nos blocos visitados (Tr(Tr+1)/2 blocos de tamanho Br x Bc):
    flops_flash_head = (Tr * (Tr + 1) // 2) * (4 * Br * Bc * d_k)
    i_flash = flops_flash_head / flash_bytes_head
    assert abs(flops_flash_head / 1e9 - 17.44830464) < 1e-6
    assert abs(i_flash - 124.15015155047797) < 1e-6

    # Memoria auxiliar: 8 192 MiB vs 1.0 MiB
    assert (2 * h * (T**2) * 2) / (h * T * 4) == 8192.0


def flash_attention_tiled(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    Br: int = 16,
    Bc: int = 16,
    causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Implementacao didatica em blocos (Br, Bc) do FlashAttention com mascara causal."""
    T, d_k = Q.shape
    scale = 1.0 / math.sqrt(d_k)
    O = torch.zeros((T, V.shape[-1]), dtype=torch.float32, device=Q.device)
    L = torch.empty((T,), dtype=torch.float32, device=Q.device)

    for i0 in range(0, T, Br):
        i1 = min(i0 + Br, T)
        Q_i = Q[i0:i1].float()
        m_i = torch.full((i1 - i0, 1), float("-inf"), dtype=torch.float32, device=Q.device)
        l_i = torch.zeros((i1 - i0, 1), dtype=torch.float32, device=Q.device)
        O_acc = torch.zeros((i1 - i0, V.shape[-1]), dtype=torch.float32, device=Q.device)

        for j0 in range(0, T, Bc):
            if causal and j0 >= i1:
                break
            j1 = min(j0 + Bc, T)
            K_j = K[j0:j1].float()
            V_j = V[j0:j1].float()

            S_ij = (Q_i @ K_j.T) * scale
            if causal and j1 > i0:
                rows = torch.arange(i0, i1, device=Q.device)[:, None]
                cols = torch.arange(j0, j1, device=Q.device)[None, :]
                S_ij = S_ij.masked_fill(cols > rows, float("-inf"))

            m_ij = S_ij.max(dim=-1, keepdim=True).values
            valid = torch.isfinite(m_ij)
            m_safe = torch.where(valid, m_ij, torch.zeros_like(m_ij))
            P_ij = torch.where(valid, torch.exp(S_ij - m_safe), torch.zeros_like(S_ij))

            m_new = torch.maximum(m_i, m_ij)
            alpha = torch.where(torch.isfinite(m_i), torch.exp(m_i - m_new), torch.zeros_like(m_i))
            beta = torch.where(valid, torch.exp(m_ij - m_new), torch.zeros_like(m_ij))

            l_i = alpha * l_i + beta * P_ij.sum(dim=-1, keepdim=True)
            O_acc = alpha * O_acc + (beta * P_ij) @ V_j
            m_i = m_new

        O[i0:i1] = O_acc / l_i
        L[i0:i1] = (m_i + torch.log(l_i)).squeeze(-1)
    return O, L


def verify_codewalk_flash_tiling() -> None:
    """Valida equivalencia numerica do codewalk (causal e nao causal, T divisivel e nao divisivel)."""
    torch.manual_seed(42)
    # Caso do codewalk: T=64, d_k=32, Br=16, Bc=16, causal=True
    Q = torch.randn(64, 32, dtype=torch.float32)
    K = torch.randn(64, 32, dtype=torch.float32)
    V = torch.randn(64, 32, dtype=torch.float32)

    O_flash, L_flash = flash_attention_tiled(Q, K, V, Br=16, Bc=16, causal=True)
    O_ref = F.scaled_dot_product_attention(
        Q.unsqueeze(0), K.unsqueeze(0), V.unsqueeze(0), is_causal=True
    ).squeeze(0)
    max_diff = float((O_flash - O_ref).abs().max())
    assert max_diff < 1e-6, f"max_diff={max_diff}"

    # Verifica tambem o vetor log-sum-exp L_i contra calculo explicito
    S_full = (Q @ K.T) / math.sqrt(32)
    mask = torch.triu(torch.ones(64, 64, dtype=torch.bool), diagonal=1)
    S_masked = S_full.masked_fill(mask, float("-inf"))
    L_ref = torch.logsumexp(S_masked, dim=-1)
    assert float((L_flash - L_ref).abs().max()) < 1e-5

    # Casos adicionais: T nao divisivel por Br/Bc, causal=True e causal=False
    for T_test, Br, Bc, causal in [(50, 16, 12, True), (37, 8, 13, False), (1, 4, 4, True)]:
        q = torch.randn(T_test, 24, dtype=torch.float32)
        k = torch.randn(T_test, 24, dtype=torch.float32)
        v = torch.randn(T_test, 24, dtype=torch.float32)
        o_f, _ = flash_attention_tiled(q, k, v, Br=Br, Bc=Bc, causal=causal)
        o_r = F.scaled_dot_product_attention(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=causal
        ).squeeze(0)
        assert float((o_f - o_r).abs().max()) < 1e-6


def verify_ex_01() -> float:
    """Ex. 1: FP16 faixa normal/max e menor S = 2^k que traz g = 1e-6 para >= 2^-14."""
    fp16_min_normal = 2.0**-14
    fp16_max = (2.0 - 2.0**-10) * (2.0**15)
    assert fp16_max == 65504.0

    g = 1e-6
    assert g < fp16_min_normal  # underflow da faixa normal em FP16
    assert g > 2.0**-126  # plenamente normal em BF16

    k = 0
    while (2**k) * g < fp16_min_normal:
        k += 1
    S = float(2**k)
    assert k == 6
    assert S == 64.0
    assert 32.0 * g < fp16_min_normal <= 64.0 * g
    return S


def verify_ex_02() -> float:
    """Ex. 2: Cadeia de variacao online softmax s=[2,0|6,4], v=[1,5|2,10] + permutacao + bloco -inf."""
    s = torch.tensor([2.0, 0.0, 6.0, 4.0], dtype=torch.float64)
    v = torch.tensor([1.0, 5.0, 2.0, 10.0], dtype=torch.float64)

    # (a) Ordem direta [2,0] depois [6,4]
    m1 = 2.0
    p1 = torch.exp(s[:2] - m1)
    l1 = float(p1.sum())
    o1_t = float(torch.dot(p1, v[:2]))

    m2_t = 6.0
    p2 = torch.exp(s[2:] - m2_t)
    l2_t = float(p2.sum())
    m2 = max(m1, m2_t)
    alpha = math.exp(m1 - m2)
    beta = math.exp(m2_t - m2)
    l2 = alpha * l1 + beta * l2_t
    o2_t = alpha * o1_t + beta * float(torch.dot(p2, v[2:]))
    o = o2_t / l2

    o_ref = float(torch.dot(F.softmax(s, dim=0), v))
    assert abs(o - o_ref) < 1e-12
    assert abs(o - 2.9270611310805106) < 1e-12

    # (b) Ordem invertida [6,4] depois [2,0]: m1' = 6, m2' = 6 -> alpha' = 1, beta' = e^-4
    m1_p = 6.0
    m2_tp = 2.0
    m2_p = max(m1_p, m2_tp)
    alpha_p = math.exp(m1_p - m2_p)
    beta_p = math.exp(m2_tp - m2_p)
    assert alpha_p == 1.0
    assert abs(beta_p - math.exp(-4.0)) < 1e-12
    p1_p = torch.exp(s[2:] - m1_p)
    p2_p = torch.exp(s[:2] - m2_tp)
    l_p = alpha_p * float(p1_p.sum()) + beta_p * float(p2_p.sum())
    o_p = (alpha_p * float(torch.dot(p1_p, v[2:])) + beta_p * float(torch.dot(p2_p, v[:2]))) / l_p
    assert abs(o_p - o) < 1e-12

    # (c) Bloco totalmente mascarado [-inf, -inf] gera NaN sem guarda
    s3 = torch.tensor([float("-inf"), float("-inf")], dtype=torch.float64)
    m3 = s3.max()
    assert torch.isnan(torch.exp(s3 - m3)).all()

    # Traps verificados:
    o_no_rescale = (o1_t + float(torch.dot(p2, v[2:]))) / l2
    o_block2_only = float(torch.dot(p2, v[2:])) / l2_t
    o_avg = float(v.mean())
    assert abs(o_no_rescale - 4.35074832897612) < 1e-6
    assert abs(o_block2_only - 2.9536233761769406) < 1e-6
    assert o_avg == 4.5

    return round(o, 4)


def verify_ex_03() -> float:
    """Ex. 3: Intensidade aritmetica de Q = X W_Q (d=4096, BF16) e cruzamento M_tok^* = 345."""
    d = 4096
    pi_peak = 989.0
    beta_hbm = 3.35
    i_star = pi_peak / beta_hbm

    def intensity(m_tok: float) -> float:
        flops = 2.0 * m_tok * d * d
        bytes_hbm = 2.0 * (m_tok * d + d * d + m_tok * d)
        return flops / bytes_hbm

    i_1 = intensity(1.0)
    i_8192 = intensity(8192.0)
    assert abs(i_1 - (4096.0 / 4098.0)) < 1e-12
    assert abs(i_8192 - 1638.4) < 1e-12
    assert i_1 < i_star < i_8192

    m_exact = (i_star * d) / (d - 2.0 * i_star)
    m_ceil = math.ceil(m_exact)
    assert abs(m_exact - 344.94907864709285) < 1e-9
    assert m_ceil == 345
    assert intensity(344.0) < i_star < intensity(345.0)

    # Traps verificados:
    assert round(i_star) == 295  # esqueceu 2 M_tok d de leitura/escrita de ativacoes
    assert math.floor(m_exact) == 344  # arredondou para baixo
    m_fp8 = math.ceil((i_star * d) / (2.0 * d - 2.0 * i_star))
    assert m_fp8 == 160  # usou FP8 (b=1) em vez de BF16 (b=2)
    return float(m_ceil)


def verify_ex_04() -> None:
    """Ex. 4 (claim_eval): Contraexemplos para omissao do fator alpha e para T << d_k com Br pequeno."""
    # Afirmacao I (falsa): s = [1 | 10], v = [1 | 1] -> exato = 1.0, sem alpha ~ 1.9998
    s1, s2 = 1.0, 10.0
    v1, v2 = 1.0, 1.0
    m1, m2 = s1, max(s1, s2)
    alpha = math.exp(m1 - m2)
    l2 = alpha * 1.0 + 1.0
    o_exact = (alpha * v1 + v2) / l2
    o_buggy = (v1 + v2) / l2
    assert abs(o_exact - 1.0) < 1e-12
    assert abs(o_buggy - (2.0 / (1.0 + math.exp(-9.0)))) < 1e-12
    assert abs(o_buggy - 1.9997532) < 1e-6

    # Afirmacao II (falsa): T = 16, d_k = 128, Br = 4 (Tr = 4) -> FlashAttention outer-Q move mais bytes que padrao
    T, d_k, Br = 16, 128, 4
    Tr = T // Br
    std_elems = 4 * T * d_k + 4 * (T**2)
    flash_elems_noncausal = 2 * T * d_k + 2 * Tr * T * d_k
    flash_elems_causal = 2 * T * d_k + (Tr + 1) * T * d_k
    assert std_elems == 9216
    assert flash_elems_noncausal == 20480
    assert flash_elems_causal == 14336
    assert flash_elems_causal > std_elems
    assert flash_elems_noncausal / std_elems > 2.2


def verify_ex_05() -> float:
    """Ex. 5 (interleaved): Lumen-7B 16*Psi, (S, P) vs L_i em L=32 camadas e swamping em w=0.5."""
    psi = 7e9
    static_bytes = 16.0 * psi
    static_gib = static_bytes / (2**30)
    assert abs(static_gib - 104.3081283569336) < 1e-6

    L_layers, h, T = 32, 32, 8192
    std_total_bytes = L_layers * (2 * h * (T**2) * 2)
    std_total_gib = std_total_bytes / (2**30)
    assert std_total_gib == 256.0

    flash_total_bytes = L_layers * (h * T * 4)
    flash_total_mib = flash_total_bytes / (2**20)
    flash_total_gib = flash_total_bytes / (2**30)
    assert flash_total_mib == 32.0
    assert flash_total_gib == 0.03125
    assert std_total_gib / flash_total_gib == 8192.0
    assert std_total_gib / static_gib > 2.45

    # (c) Swamping em w = 0.5 com delta_w = 3e-4 em BF16 vs FP32
    w = 0.5
    dw = 3e-4
    ulp_bf16 = 2.0 ** (-1 - 7)  # 2^-8 = 3.90625e-3
    half_ulp_bf16 = 0.5 * ulp_bf16  # 2^-9 ~ 1.953125e-3
    ulp_fp32 = 2.0 ** (-1 - 23)  # 2^-24 ~ 5.96e-8
    assert dw < half_ulp_bf16
    assert float((torch.tensor(w, dtype=torch.bfloat16).float() - dw).to(torch.bfloat16)) == 0.5
    assert float(torch.tensor(w, dtype=torch.float32) - dw) < 0.5
    assert dw / ulp_fp32 > 5000.0

    return std_total_gib


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap10.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_section_1_floating_point_table_and_swamping()
    chk_swamping = verify_checkpoint_swamping()
    verify_section_2_roofline_and_standard_io()
    verify_worked_example_online_softmax()
    verify_section_4_chart_and_worked_example_roofline()
    verify_codewalk_flash_tiling()
    ex01_s = verify_ex_01()
    ex02_o = verify_ex_02()
    ex03_m = verify_ex_03()
    verify_ex_04()
    ex05_gib = verify_ex_05()

    validate_env_numeric_checks({
        "cap10-chk-swamping": chk_swamping,
        "cap10-ex-01": ex01_s,
        "cap10-ex-02": ex02_o,
        "cap10-ex-03": ex03_m,
        "cap10-ex-05": ex05_gib,
    })
    print("cap10_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
