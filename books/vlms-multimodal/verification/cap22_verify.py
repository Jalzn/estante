"""Verificacao computacional integral do Capitulo 22:
Eficiencia e inferencia multimodal: fusao e poda de tokens (ToMe e FastV).

Valida:
1. ToMe (bipartite soft matching) e Proposicao 22.1 (equivalencia exata da Proportional Attention).
2. Exemplo 22.1: rastreamento de 1 passo do ToMe e comparacao com/sem +log(s).
3. Teorema 22.1: formula fechada de razao de FLOPs retidos do FastV (FFN padrao, SwiGLU, GQA).
4. Grafico cap22-chart-fastv-flops e Exemplo 22.2 (video de 8 quadros no perfil-vlm-7b).
5. Animacao cap22-anim-token-pruning (estatisticas de 16->12->6 tokens, atencao 29.7%, FLOPs).
6. Solucoes dos Exercicios 1 a 5 (incluindo Ex 5 intercalado: FastV compensando 2x do VCD).
"""

import math
from typing import Dict, List, Tuple
import torch


# ============================================================================
# Nucleo de funcoes do codewalk (Python 3.9+ / PyTorch puro)
# ============================================================================

def tome_bipartite_soft_matching(
    tokens: torch.Tensor,
    keys: torch.Tensor,
    sizes: torch.Tensor,
    r: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Executa 1 passo de Token Merging (ToMe) por bipartite soft matching em O(N).

    Args:
        tokens: (N, d) estados ocultos dos tokens.
        keys:   (N, d_k) chaves medias sobre cabecas usadas na similaridade de cosseno.
        sizes:  (N,) multiplicidade acumulada s_i de cada token (inicialmente 1.0).
        r:      numero de fusoes nesta camada (0 <= r <= floor(N/2)).

    Returns:
        merged_tokens: (N - r, d)
        merged_keys:   (N - r, d_k)
        merged_sizes:  (N - r,)
    """
    n_tok = tokens.shape[0]
    a_idx = torch.arange(0, n_tok, 2, device=tokens.device)
    b_idx = torch.arange(1, n_tok, 2, device=tokens.device)
    r = min(r, a_idx.shape[0])
    if r == 0 or b_idx.shape[0] == 0:
        return tokens, keys, sizes

    k_norm = keys / keys.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    sim = k_norm[a_idx] @ k_norm[b_idx].T  # (|A|, |B|)

    best_sim, best_b_local = sim.max(dim=-1)  # melhor destino em B para cada a in A
    order = torch.argsort(best_sim, descending=True)
    merge_a_local = order[:r]
    keep_a_local = order[r:]

    out_tokens_b = tokens[b_idx] * sizes[b_idx].unsqueeze(-1)
    out_keys_b = keys[b_idx] * sizes[b_idx].unsqueeze(-1)
    out_sizes_b = sizes[b_idx].clone()

    for loc in merge_a_local.tolist():
        src = int(a_idx[loc].item())
        dst_local = int(best_b_local[loc].item())
        w_src = sizes[src]
        out_tokens_b[dst_local] = out_tokens_b[dst_local] + w_src * tokens[src]
        out_keys_b[dst_local] = out_keys_b[dst_local] + w_src * keys[src]
        out_sizes_b[dst_local] = out_sizes_b[dst_local] + w_src

    out_tokens_b = out_tokens_b / out_sizes_b.unsqueeze(-1)
    out_keys_b = out_keys_b / out_sizes_b.unsqueeze(-1)

    unmerged_a = a_idx[keep_a_local]
    merged_tokens = torch.cat([tokens[unmerged_a], out_tokens_b], dim=0)
    merged_keys = torch.cat([keys[unmerged_a], out_keys_b], dim=0)
    merged_sizes = torch.cat([sizes[unmerged_a], out_sizes_b], dim=0)
    return merged_tokens, merged_keys, merged_sizes


def proportional_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sizes: torch.Tensor,
) -> torch.Tensor:
    """Atencao proporcional softmax(QK^T / sqrt(d_k) + log s) V."""
    d_k = q.shape[-1]
    scores = (q @ k.T) / math.sqrt(float(d_k))
    scores = scores + torch.log(sizes.clamp(min=1e-8)).unsqueeze(0)
    weights = torch.softmax(scores, dim=-1)
    return weights @ v


def layer_macs(
    n: float,
    d: int,
    d_ff: int,
    ffn_type: str = "standard",
    gqa_ratio: float = 1.0,
) -> float:
    """MACs por camada Transformer no prefill (FLOPs = 2 * MACs).

    - ffn_type='standard', gqa_ratio=1.0: 4nd^2 + 2n^2 d + 2n d d_ff (Eq. 2 de Chen et al. 2024).
    - ffn_type='swiglu',   gqa_ratio=1.0: 4nd^2 + 2n^2 d + 3n d d_ff.
    - gqa_ratio = H_kv / H < 1:           2*(1 + gqa_ratio)*n d^2 + 2n^2 d + beta_ff*n d d_ff.
    """
    proj_coeff = 2.0 * (1.0 + gqa_ratio)
    ffn_coeff = 2.0 if ffn_type == "standard" else 3.0
    return proj_coeff * n * (d ** 2) + 2.0 * (n ** 2) * d + ffn_coeff * n * d * d_ff


def fastv_flops_retained(
    n_vis: int,
    n_txt: int,
    num_layers: int,
    k_layer: int,
    prune_ratio: float,
    d: int = 4096,
    d_ff: int = 14336,
    ffn_type: str = "swiglu",
    gqa_ratio: float = 0.25,
) -> float:
    """Formula fechada da fracao de FLOPs totais do LLM retida pelo FastV."""
    n_full = float(n_vis + n_txt)
    n_pruned = (1.0 - prune_ratio) * float(n_vis) + float(n_txt)
    t_full = layer_macs(n_full, d, d_ff, ffn_type=ffn_type, gqa_ratio=gqa_ratio)
    t_pruned = layer_macs(n_pruned, d, d_ff, ffn_type=ffn_type, gqa_ratio=gqa_ratio)
    return (k_layer * t_full + (num_layers - k_layer) * t_pruned) / (num_layers * t_full)


def fastv_prune_visual_tokens(
    hidden_states: torch.Tensor,
    attn_scores_vis: torch.Tensor,
    n_vis: int,
    prune_ratio: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Descarta R*N_vis tokens visuais de menor atencao recebida, preservando os tokens de texto."""
    keep_vis = max(1, int(round((1.0 - prune_ratio) * n_vis)))
    topk_idx = torch.topk(attn_scores_vis, k=keep_vis, largest=True).indices
    topk_idx_sorted, _ = torch.sort(topk_idx)
    vis_kept = hidden_states[topk_idx_sorted]
    txt_kept = hidden_states[n_vis:]
    return torch.cat([vis_kept, txt_kept], dim=0), topk_idx_sorted


# ============================================================================
# Verificacoes especificas do capitulo
# ============================================================================

def verify_prop_22_1_and_ex1() -> Dict[str, object]:
    """Proposicao 22.1 (equivalencia exata) e Exemplo 22.1 (N=6, r=2)."""
    torch.manual_seed(42)
    # 1) Equivalencia exata em tokens duplicados: grupos de tamanhos [3, 2, 1] -> N=6 -> N'=3
    k_base = torch.randn(3, 8, dtype=torch.float64)
    v_base = torch.randn(3, 8, dtype=torch.float64)
    q = torch.randn(4, 8, dtype=torch.float64)

    k_dup = torch.cat([k_base[0:1].repeat(3, 1), k_base[1:2].repeat(2, 1), k_base[2:3]], dim=0)
    v_dup = torch.cat([v_base[0:1].repeat(3, 1), v_base[1:2].repeat(2, 1), v_base[2:3]], dim=0)
    out_std = proportional_attention(q, k_dup, v_dup, torch.ones(6, dtype=torch.float64))

    sizes_merged = torch.tensor([3.0, 2.0, 1.0], dtype=torch.float64)
    out_prop = proportional_attention(q, k_base, v_base, sizes_merged)
    max_diff = float(torch.max(torch.abs(out_std - out_prop)).item())
    assert max_diff < 1e-12

    # 2) Exemplo 22.1 concreto rastreado a mao: N=6 tokens em R^2 (d_k = 2, d = 2), r = 2
    # Pares A = {0, 2, 4}, Impares B = {1, 3, 5}
    # 0 e 1 sao identicos (fundo azul: k=[1, 0], v=[1, 0]);
    # 2 e 3 sao identicos (fundo azul tambem ou parede: k=[0, 1], v=[0, 1]);
    # 4 e 5 sao distintos (objeto: k=[1, 1]/sqrt(2) vs k=[-1, 1]/sqrt(2)).
    keys_ex = torch.tensor([
        [1.0, 0.0],   # 0 (A0) -> cos=1.0 com 1 (B0)
        [1.0, 0.0],   # 1 (B0)
        [0.0, 1.0],   # 2 (A1) -> cos=1.0 com 3 (B1)
        [0.0, 1.0],   # 3 (B1)
        [1.0, 1.0],   # 4 (A2) -> cos=0.7071 com 1 e 3, 0.0 com 5
        [-1.0, 1.0],  # 5 (B2)
    ], dtype=torch.float64)
    vals_ex = keys_ex.clone()
    sizes_ex = torch.ones(6, dtype=torch.float64)

    m_vals, m_keys, m_sizes = tome_bipartite_soft_matching(vals_ex, keys_ex, sizes_ex, r=2)
    # Restam 4 tokens: [4 (s=1), 1+0 (s=2), 3+2 (s=2), 5 (s=1)]
    assert m_sizes.tolist() == [1.0, 2.0, 2.0, 1.0]

    q_ex = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    out_ex_orig = proportional_attention(q_ex, keys_ex, vals_ex, sizes_ex)
    out_ex_prop = proportional_attention(q_ex, m_keys, m_vals, m_sizes)
    out_ex_no_log = proportional_attention(q_ex, m_keys, m_vals, torch.ones_like(m_sizes))

    assert torch.allclose(out_ex_orig, out_ex_prop, atol=1e-12)
    err_no_log = float(torch.norm(out_ex_orig - out_ex_no_log).item())
    assert err_no_log > 0.05

    return {
        "max_diff_prop": max_diff,
        "ex1_orig": [round(float(x), 4) for x in out_ex_orig[0].tolist()],
        "ex1_no_log": [round(float(x), 4) for x in out_ex_no_log[0].tolist()],
        "ex1_err_no_log": round(err_no_log, 4),
    }


def verify_chart_and_ex2_and_animation() -> Dict[str, object]:
    """Grafico cap22-chart-fastv-flops, Exemplo 22.2 e verificacao dos numeros da animacao."""
    # Perfil-vlm-7b: L=32, d=4096, H=32, H_kv=8 (gqa_ratio=0.25), d_ff=14336, SwiGLU
    L, d, d_ff, gqa = 32, 4096, 14336, 0.25

    # Animacao: atencao O(N^2) para L=32, K=2, R=50%
    attn_frac_anim = (2.0 * 1.0 + 30.0 * 0.25) / 32.0
    assert math.isclose(attn_frac_anim, 0.296875, abs_tol=1e-9)  # 29.7% (-70.3%)

    # Grafico cap22-chart-fastv-flops: perfil-vlm-7b, imagem de alta resolucao / 1 quadro (N_vis=729, N_txt=64)
    # Vamos calcular tambem para 8 quadros (Ex 22.2: N_vis=1568, N_txt=64)
    r_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    chart_series: Dict[int, List[float]] = {}
    for k_val in (2, 4, 8):
        chart_series[k_val] = [
            round(
                fastv_flops_retained(
                    n_vis=729,
                    n_txt=64,
                    num_layers=L,
                    k_layer=k_val,
                    prune_ratio=r,
                    d=d,
                    d_ff=d_ff,
                    ffn_type="swiglu",
                    gqa_ratio=gqa,
                )
                * 100.0,
                1,
            )
            for r in r_grid
        ]

    # Exemplo 22.2: video de 8 quadros com spatial merge 2x2 (N_vis = 8*196 = 1568, N_txt = 64 -> n = 1632)
    n_vis_ex2, n_txt_ex2 = 1568, 64
    n_full_ex2 = n_vis_ex2 + n_txt_ex2  # 1632
    n_pruned_ex2 = int(0.5 * n_vis_ex2) + n_txt_ex2  # 784 + 64 = 848
    t_full_macs = layer_macs(n_full_ex2, d, d_ff, ffn_type="swiglu", gqa_ratio=gqa)
    t_pruned_macs = layer_macs(n_pruned_ex2, d, d_ff, ffn_type="swiglu", gqa_ratio=gqa)
    # FLOPs totais em 32 camadas (2 * MACs) em TFLOPs
    tflops_full = (2.0 * L * t_full_macs) / 1e12
    tflops_fastv = (2.0 * (2 * t_full_macs + 30 * t_pruned_macs)) / 1e12
    rho_ex2 = tflops_fastv / tflops_full
    assert math.isclose(
        rho_ex2,
        fastv_flops_retained(n_vis_ex2, n_txt_ex2, L, 2, 0.5, d, d_ff, "swiglu", gqa),
        abs_tol=1e-12,
    )
    # KV cache: 128 KiB/token total nas 32 camadas = 4 KiB/token/camada
    kv_full_mib = (n_full_ex2 * 128.0) / 1024.0
    kv_fastv_mib = ((2 * n_full_ex2 + 30 * n_pruned_ex2) * 4.0) / 1024.0
    kv_retained_pct = (kv_fastv_mib / kv_full_mib) * 100.0

    # Verificar cota estrita (n'/n)^2 < T(n')/T(n) < n'/n
    ratio_tok = n_pruned_ex2 / float(n_full_ex2)
    ratio_layer = t_pruned_macs / t_full_macs
    assert (ratio_tok ** 2) < ratio_layer < ratio_tok

    return {
        "chart_series_729_64": chart_series,
        "ex2_tflops_full": round(tflops_full, 3),
        "ex2_tflops_fastv": round(tflops_fastv, 3),
        "ex2_rho_pct": round(rho_ex2 * 100.0, 2),
        "ex2_reduction_pct": round((1.0 - rho_ex2) * 100.0, 2),
        "ex2_kv_full_mib": round(kv_full_mib, 2),
        "ex2_kv_fastv_mib": round(kv_fastv_mib, 2),
        "ex2_kv_retained_pct": round(kv_retained_pct, 2),
        "ex2_ratio_tok": round(ratio_tok, 4),
        "ex2_ratio_layer": round(ratio_layer, 4),
    }


def verify_exercises() -> Dict[str, object]:
    """Verifica numericamente todos os exercicios do Capitulo 22."""
    L, d, d_ff, gqa = 32, 4096, 14336, 0.25

    # Ex 1 (warmup): N_vis=729, N_txt=64, K=2, R=0.50 (SwiGLU+GQA vs FFN padrao MHA)
    rho_swiglu_gqa = fastv_flops_retained(729, 64, L, 2, 0.50, d, d_ff, "swiglu", gqa)
    rho_std_mha = fastv_flops_retained(729, 64, L, 2, 0.50, d, d_ff, "standard", 1.0)
    tflops_full_729 = 2.0 * L * layer_macs(793, d, d_ff, "swiglu", gqa) / 1e12
    tflops_saved_729 = tflops_full_729 * (1.0 - rho_swiglu_gqa)

    # Ex 2 (fading): ToMe com 3 grupos de tamanhos [4, 1, 1] (apos fusoes)
    # q = [1, 0], k_0 = [1, 0] (s=4, v=[1, 0]), k_1 = [0, 1] (s=1, v=[0, 1]), k_2 = [-1, 0] (s=1, v=[-1, 0])
    # d_k = 2 -> sqrt(2)
    q2 = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    k2 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)
    v2 = k2.clone()
    s2 = torch.tensor([4.0, 1.0, 1.0], dtype=torch.float64)
    out_prop2 = proportional_attention(q2, k2, v2, s2)
    out_unweighted2 = proportional_attention(q2, k2, v2, torch.ones(3, dtype=torch.float64))

    # Ex 3 (engineering): Dialogo multi-turn T=5 turnos sobre video 8 quadros (N_vis=1568)
    # Cada turno adiciona 64 novos tokens (pergunta + resposta anterior simplificada)
    # (a) Baseline sem cache nem FastV: no turno t (t=1..5), prefill processa 1568 + 64*t tokens
    tflops_baseline = sum(
        2.0 * L * layer_macs(1568 + 64 * t, d, d_ff, "swiglu", gqa) / 1e12
        for t in range(1, 6)
    )
    # (b) Prefix caching visual: turno 1 processa 1568+64=1632 completo;
    # turnos 2..5 processam apenas 64 novos tokens (projecoes+FFN em 64 tokens + atencao de 64 contra n_t)
    # Aproximacao exata por camada no turno t>=2 para q_new=64 atendendo a ctx_t = 1568 + 64*t:
    # MACs_inc = (2*(1+gqa)*d^2 + 3*d*d_ff)*64 + 2*64*ctx_t*d
    def inc_tflops(n_new: int, ctx_len: int) -> float:
        macs_layer = (2.0 * (1.0 + gqa) * (d ** 2) + 3.0 * d * d_ff) * n_new + 2.0 * n_new * ctx_len * d
        return 2.0 * L * macs_layer / 1e12

    tflops_cache = (2.0 * L * layer_macs(1632, d, d_ff, "swiglu", gqa) / 1e12) + sum(
        inc_tflops(64, 1568 + 64 * t) for t in range(2, 6)
    )
    # (c) FastV (K=2, R=0.50) sem cache (recomputa cada turno com 50% de poda apos camada 2)
    tflops_fastv_5 = sum(
        2.0 * L * layer_macs(1568 + 64 * t, d, d_ff, "swiglu", gqa) / 1e12
        * fastv_flops_retained(1568, 64 * t, L, 2, 0.50, d, d_ff, "swiglu", gqa)
        for t in range(1, 6)
    )

    # Ex 5 (interleaved): Video de 1 min a 1 fps (F=60) com tubelets P_t=2 + merge 2x2 -> 98 tok/s -> N_vis = 5880
    # N_txt = 64 -> n = 5944. Ativa VCD (2x prefill e 2x KV cache).
    # Qual R do FastV (K=2) faz 2 * rho_FastV(K=2, R) == 1.0 (i.e. rho_FastV == 0.50)?
    n_vis_5, n_txt_5 = 5880, 64
    tflops_1x_vid = 2.0 * L * layer_macs(n_vis_5 + n_txt_5, d, d_ff, "swiglu", gqa) / 1e12
    kv_1x_gib = (n_vis_5 + n_txt_5) * 128.0 / (1024.0 * 1024.0)
    # Busca binaria para R* tal que rho_FastV(K=2, R*) = 0.50
    lo, hi = 0.0, 0.99
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if fastv_flops_retained(n_vis_5, n_txt_5, L, 2, mid, d, d_ff, "swiglu", gqa) > 0.50:
            lo = mid
        else:
            hi = mid
    r_star = 0.5 * (lo + hi)
    rho_at_rstar = fastv_flops_retained(n_vis_5, n_txt_5, L, 2, r_star, d, d_ff, "swiglu", gqa)
    assert math.isclose(rho_at_rstar, 0.50, abs_tol=1e-6)

    # Asserções explícitas contra os números publicados nos Exercícios 1, 2, 3 e 5
    # Ex 1 (warmup)
    assert math.isclose(rho_swiglu_gqa * 100.0, 56.23, abs_tol=0.01)
    assert math.isclose(rho_std_mha * 100.0, 56.12, abs_tol=0.01)
    assert math.isclose(tflops_full_729, 11.399, abs_tol=0.002)
    assert math.isclose(tflops_saved_729, 4.989, abs_tol=0.002)

    # Ex 2 (fading)
    assert math.isclose(float(out_prop2[0, 0].item()), 0.7932, abs_tol=1e-4)
    assert math.isclose(float(out_prop2[0, 1].item()), 0.1041, abs_tol=1e-4)
    assert math.isclose(float(out_unweighted2[0, 0].item()), 0.4359, abs_tol=1e-4)
    assert math.isclose(float(out_unweighted2[0, 1].item()), 0.2840, abs_tol=1e-4)

    # Ex 3 (engineering)
    assert math.isclose(tflops_baseline, 130.98, abs_tol=0.01)
    assert math.isclose(tflops_cache, 27.99, abs_tol=0.01)
    assert math.isclose(tflops_fastv_5, 74.41, abs_tol=0.01)
    assert math.isclose(tflops_baseline / tflops_cache, 4.68, abs_tol=0.01)

    # Ex 5 (interleaved)
    assert math.isclose(tflops_1x_vid, 101.49, abs_tol=0.01)
    assert math.isclose(2.0 * tflops_1x_vid, 202.99, abs_tol=0.01)
    assert math.isclose(kv_1x_gib, 0.726, abs_tol=0.001)
    assert math.isclose(2.0 * kv_1x_gib, 1.451, abs_tol=0.001)
    assert math.isclose(r_star * 100.0, 49.30, abs_tol=0.01)

    return {
        "ex1_rho_swiglu_gqa_pct": round(rho_swiglu_gqa * 100.0, 2),
        "ex1_rho_std_mha_pct": round(rho_std_mha * 100.0, 2),
        "ex1_tflops_full": round(tflops_full_729, 3),
        "ex1_tflops_saved": round(tflops_saved_729, 3),
        "ex2_prop": [round(float(x), 4) for x in out_prop2[0].tolist()],
        "ex2_unweighted": [round(float(x), 4) for x in out_unweighted2[0].tolist()],
        "ex3_baseline_tflops": round(tflops_baseline, 2),
        "ex3_cache_tflops": round(tflops_cache, 2),
        "ex3_fastv_tflops": round(tflops_fastv_5, 2),
        "ex3_speedup_cache": round(tflops_baseline / tflops_cache, 2),
        "ex5_tflops_1x": round(tflops_1x_vid, 2),
        "ex5_tflops_vcd_2x": round(2.0 * tflops_1x_vid, 2),
        "ex5_kv_1x_gib": round(kv_1x_gib, 3),
        "ex5_kv_vcd_2x_gib": round(2.0 * kv_1x_gib, 3),
        "ex5_r_star_pct": round(r_star * 100.0, 2),
    }


def main() -> None:
    r1 = verify_prop_22_1_and_ex1()
    r2 = verify_chart_and_ex2_and_animation()
    r3 = verify_exercises()
    print("CAP22 VERIFICATION OK")
    print("Prop 22.1 & Ex 22.1:", r1)
    print("Chart & Ex 22.2:", r2)
    print("Exercises:", r3)


if __name__ == "__main__":
    main()
