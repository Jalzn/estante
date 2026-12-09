from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def rmsnorm_np(x: np.ndarray, gamma: np.ndarray | None = None, eps: float = 0.0) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    out = x / rms
    if gamma is not None:
        out = out * gamma
    return out


def layernorm_np(
    x: np.ndarray,
    gamma: np.ndarray | None = None,
    beta: np.ndarray | None = None,
    eps: float = 0.0,
) -> np.ndarray:
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    out = (x - mu) / np.sqrt(var + eps)
    if gamma is not None:
        out = out * gamma
    if beta is not None:
        out = out + beta
    return out


def verify_section_1_rmsnorm_and_prenorm() -> None:
    """Valida Eq. (7.1), invariância de escala, Jacobiano da RMSNorm e Proposição 7.1."""
    # Exemplo numérico da Seção 1: x = [3, 4], d = 2, eps = 0, gamma = [1, 1]
    x = np.array([3.0, 4.0], dtype=np.float64)
    rms = math.sqrt((9.0 + 16.0) / 2.0)
    assert abs(rms - math.sqrt(12.5)) < 1e-12
    assert abs(rms - 3.5355339059) < 1e-6
    y = rmsnorm_np(x, eps=0.0)
    assert np.allclose(y, np.array([3.0 / rms, 4.0 / rms]), atol=1e-12)
    assert abs(y[0] - 0.8485281374) < 1e-6
    assert abs(y[1] - 1.1313708499) < 1e-6

    # Invariância a reescalonamento positivo c > 0 (eps = 0)
    for c in [0.25, 3.7, 100.0]:
        assert np.allclose(rmsnorm_np(c * x, eps=0.0), y, atol=1e-12)

    # Jacobiano exato da RMSNorm (passo 3 da Proposição 7.1) via PyTorch autograd
    torch.manual_seed(7)
    d = 6
    z = torch.randn(d, dtype=torch.float64, requires_grad=True)

    def rmsnorm_torch(v: torch.Tensor) -> torch.Tensor:
        return v / torch.sqrt(v.pow(2).mean())

    J_auto = torch.autograd.functional.jacobian(rmsnorm_torch, z)
    rms_z = torch.sqrt(z.pow(2).mean())
    norm2_sq = z.pow(2).sum()
    I_d = torch.eye(d, dtype=torch.float64)
    J_formula = (1.0 / rms_z) * (I_d - torch.outer(z, z) / norm2_sq)
    assert torch.allclose(J_auto, J_formula, atol=1e-12)

    # Pré-Norm vs. Pós-Norm: verificação da via identidade vs. atenuação de gradiente
    torch.manual_seed(13)
    L = 16
    d_sim = 64
    Ws = [torch.randn(d_sim, d_sim, dtype=torch.float64) * 0.05 for _ in range(L)]
    bs = [torch.randn(d_sim, dtype=torch.float64) for _ in range(L)]
    g_out = torch.randn(d_sim, dtype=torch.float64)
    g_out = g_out / g_out.norm()

    x0_pre = torch.randn(d_sim, dtype=torch.float64, requires_grad=True)
    h = x0_pre
    for W, b in zip(Ws, bs):
        hn = h / torch.sqrt(h.pow(2).mean() + 1e-6)
        h = h + (hn @ W + b)
    torch.dot(g_out, h).backward()
    assert x0_pre.grad is not None
    grad_pre = x0_pre.grad.norm().item()

    x0_post = x0_pre.detach().clone().requires_grad_(True)
    h = x0_post
    for W, b in zip(Ws, bs):
        z_l = h + (h @ W + b)
        h = z_l / torch.sqrt(z_l.pow(2).mean() + 1e-6)
    torch.dot(g_out, h).backward()
    assert x0_post.grad is not None
    grad_post = x0_post.grad.norm().item()

    assert grad_pre > grad_post * 50.0


def verify_checkpoint_rmsnorm() -> float:
    """Valida cap07-chk-rmsnorm-escala e todas as suas armadilhas."""
    x = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    gamma = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    y = rmsnorm_np(10.0 * x, gamma=gamma, eps=0.0)
    expected = float(np.linalg.norm(y))
    assert np.allclose(y, np.array([2.0, 2.0, 2.0, 2.0]), atol=1e-12)
    assert abs(expected - 4.0) < 1e-12

    # Traps:
    trap_no_inv = float(np.linalg.norm(10.0 * x * gamma))  # 40
    trap_coord = float(y[0])  # 2
    trap_unit = 1.0
    trap_ln = float(np.linalg.norm(layernorm_np(10.0 * x, gamma=gamma, eps=1e-12)))  # 0
    assert abs(trap_no_inv - 40.0) < 1e-9
    assert abs(trap_coord - 2.0) < 1e-9
    assert abs(trap_unit - 1.0) < 1e-9
    assert abs(trap_ln - 0.0) < 1e-6

    return expected


def verify_section_2_swiglu() -> None:
    """Valida Eq. (7.4) SwiGLU, propriedades de SiLU e razão 8/3d da Eq. (7.5)."""
    # SiLU(0) = 0 e SiLU'(0) = 0.5
    z = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    s = F.silu(z)
    s.backward()
    assert abs(s.item() - 0.0) < 1e-12
    assert z.grad is not None and abs(z.grad.item() - 0.5) < 1e-12

    # Comportamento assintótico: z -> -inf => 0; z >> 0 => ~z
    assert abs(F.silu(torch.tensor(-30.0, dtype=torch.float64)).item()) < 1e-10
    assert abs(F.silu(torch.tensor(30.0, dtype=torch.float64)).item() - 30.0) < 1e-10

    # Razão 8/3 d e alinhamento para Lumen-Nano, Lumen-7B e Lumen-70B
    assert abs((8.0 / 3.0) * 128 - 341.3333333) < 1e-4
    assert 384 == 6 * 64
    assert abs((8.0 / 3.0) * 4096 - 10922.6666667) < 1e-4
    assert 11008 == 43 * 256
    assert abs(11008 / 4096 - 2.6875) < 1e-12
    assert 28672 == 112 * 256 and abs(28672 / 8192 - 3.5) < 1e-12


def count_lumen_params(
    L: int, d: int, h: int, n_kv: int, d_ff: int, V: int
) -> dict[str, int]:
    d_k = d // h
    emb = V * d
    gqa = 2 * d * d + 2 * d * (n_kv * d_k)
    ffn = 3 * d * d_ff
    norm_block = 2 * d
    block = gqa + ffn + norm_block
    non_emb = L * block + d
    return {
        "emb": emb,
        "gqa": gqa,
        "ffn": ffn,
        "norm_block": norm_block,
        "block": block,
        "norm_final": d,
        "non_emb": non_emb,
        "tied": emb + non_emb,
        "untied": 2 * emb + non_emb,
    }


def verify_section_3_table_and_codewalk() -> None:
    """Valida Tabela 7.1 (Lumen-Nano, Lumen-7B, Lumen-70B) e executa o codewalk LumenNano."""
    nano = count_lumen_params(L=4, d=128, h=4, n_kv=2, d_ff=384, V=512)
    assert nano["emb"] == 65_536
    assert nano["gqa"] == 49_152
    assert nano["ffn"] == 147_456
    assert nano["norm_block"] == 256
    assert nano["block"] == 196_864
    assert nano["non_emb"] == 787_584
    assert nano["tied"] == 853_120
    assert nano["untied"] == 918_656
    assert abs(nano["ffn"] / nano["block"] * 100.0 - 74.9025) < 1e-3

    m7b = count_lumen_params(L=32, d=4096, h=32, n_kv=8, d_ff=11008, V=32768)
    assert m7b["emb"] == 134_217_728
    assert m7b["gqa"] == 41_943_040
    assert m7b["ffn"] == 135_266_304
    assert m7b["norm_block"] == 8_192
    assert m7b["block"] == 177_217_536
    assert m7b["non_emb"] == 5_670_965_248
    assert m7b["tied"] == 5_805_182_976
    assert m7b["untied"] == 5_939_400_704
    assert abs(m7b["gqa"] / m7b["block"] * 100.0 - 23.6675) < 1e-3
    assert abs(m7b["ffn"] / m7b["block"] * 100.0 - 76.3278) < 1e-3
    assert abs(m7b["norm_block"] / m7b["block"] * 100.0 - 0.004623) < 1e-4

    # Economia de GQA vs. MHA no Lumen-7B
    m7b_mha = count_lumen_params(L=32, d=4096, h=32, n_kv=32, d_ff=11008, V=32768)
    saved_gqa = m7b_mha["untied"] - m7b["untied"]
    assert saved_gqa == 805_306_368
    assert abs(m7b_mha["untied"] / 1e9 - 6.7447) < 1e-3

    # Lumen-70B
    m70b = count_lumen_params(L=80, d=8192, h=64, n_kv=8, d_ff=28672, V=32768)
    assert m70b["non_emb"] == 68_452_360_192
    assert m70b["tied"] == 68_720_795_648
    assert m70b["untied"] == 68_989_231_104
    assert abs(m70b["ffn"] / m70b["block"] * 100.0 - 82.3514) < 1e-3

    # Execução idêntica ao codewalk cap07-code-lumen-nano
    class RMSNorm(nn.Module):
        def __init__(self, d: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.gamma = nn.Parameter(torch.ones(d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return x * rms * self.gamma

    class SwiGLU(nn.Module):
        def __init__(self, d: int, d_ff: int) -> None:
            super().__init__()
            self.w_gate = nn.Linear(d, d_ff, bias=False)
            self.w_up = nn.Linear(d, d_ff, bias=False)
            self.w_down = nn.Linear(d_ff, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

    def apply_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
        B, H, T, d_k = x.shape
        freqs = base ** (-torch.arange(0, d_k, 2, device=x.device).float() / d_k)
        ang = torch.outer(torch.arange(T, device=x.device).float(), freqs)
        c, s = ang.cos()[None, None], ang.sin()[None, None]
        x_even, x_odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((x_even * c - x_odd * s, x_even * s + x_odd * c), dim=-1).flatten(-2)

    class GQAAttention(nn.Module):
        def __init__(self, d: int, h: int, n_kv: int) -> None:
            super().__init__()
            self.h, self.n_kv, self.d_k = h, n_kv, d // h
            self.w_q = nn.Linear(d, h * self.d_k, bias=False)
            self.w_k = nn.Linear(d, n_kv * self.d_k, bias=False)
            self.w_v = nn.Linear(d, n_kv * self.d_k, bias=False)
            self.w_o = nn.Linear(h * self.d_k, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, d = x.shape
            q = apply_rope(self.w_q(x).view(B, T, self.h, self.d_k).transpose(1, 2))
            k = apply_rope(self.w_k(x).view(B, T, self.n_kv, self.d_k).transpose(1, 2))
            v = self.w_v(x).view(B, T, self.n_kv, self.d_k).transpose(1, 2)
            rep = self.h // self.n_kv
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.w_o(out.transpose(1, 2).contiguous().view(B, T, d))

    class TransformerBlock(nn.Module):
        def __init__(self, d: int, h: int, n_kv: int, d_ff: int) -> None:
            super().__init__()
            self.norm1, self.attn = RMSNorm(d), GQAAttention(d, h, n_kv)
            self.norm2, self.ffn = RMSNorm(d), SwiGLU(d, d_ff)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.norm1(x))
            return x + self.ffn(self.norm2(x))

    class LumenNano(nn.Module):
        def __init__(
            self, V: int = 512, L: int = 4, d: int = 128,
            h: int = 4, n_kv: int = 2, d_ff: int = 384,
        ) -> None:
            super().__init__()
            self.w_e = nn.Embedding(V, d)
            self.blocks = nn.ModuleList([TransformerBlock(d, h, n_kv, d_ff) for _ in range(L)])
            self.norm_f = RMSNorm(d)
            for m in self.modules():
                if isinstance(m, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            x = self.w_e(ids)
            for blk in self.blocks:
                x = blk(x)
            return F.linear(self.norm_f(x), self.w_e.weight)

    torch.manual_seed(42)
    model = LumenNano()
    ids = torch.randint(0, 512, (2, 16))
    logits = model(ids)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, 512), ids[:, 1:].reshape(-1))
    n_params = sum(p.numel() for p in model.parameters())
    assert tuple(logits.shape) == (2, 16, 512)
    assert n_params == 853_120
    assert abs(loss.item() - 6.2654) < 5e-4
    assert abs(math.log(512) - 6.2383246) < 1e-5


def verify_section_4_moe_identity() -> None:
    """Valida equivalência entre softmax(TopK(xW_r, k)) e renormalização das top-k probs."""
    rng = np.random.default_rng(19)
    logits = rng.standard_normal((16, 8))
    k = 2
    for row in logits:
        # Via softmax completo + renormalização dos top-k
        p_full = np.exp(row - row.max())
        p_full /= p_full.sum()
        idx = np.argsort(row)[-k:]
        g_renorm = p_full[idx] / p_full[idx].sum()

        # Via TopK mascarado (-inf) + softmax
        masked = np.full_like(row, -np.inf)
        masked[idx] = row[idx]
        p_topk = np.exp(masked - masked[idx].max())
        p_topk /= p_topk.sum()
        assert np.allclose(g_renorm, p_topk[idx], atol=1e-12)


def verify_worked_example() -> None:
    """Valida Exemplo 7.1 (bloco Lumen-7B, MoE 8x top-2 e perda auxiliar)."""
    L, d, h, n_kv, d_ff, V = 32, 4096, 32, 8, 11008, 32768
    m7b = count_lumen_params(L=L, d=d, h=h, n_kv=n_kv, d_ff=d_ff, V=V)

    # Passo 1 e 2
    assert m7b["gqa"] + m7b["norm_block"] == 41_951_232
    assert m7b["ffn"] == 135_266_304
    assert m7b["block"] == 177_217_536
    assert m7b["untied"] == 5_939_400_704
    assert m7b["tied"] == 5_805_182_976

    # Passo 3: MoE E=8, k=2
    E, k = 8, 2
    router_block = d * E
    assert router_block == 32_768
    block_moe_tot = m7b["gqa"] + m7b["norm_block"] + router_block + E * m7b["ffn"]
    block_moe_act = m7b["gqa"] + m7b["norm_block"] + router_block + k * m7b["ffn"]
    assert block_moe_tot == 1_124_114_432
    assert block_moe_act == 312_516_608

    moe_untied_tot = 2 * m7b["emb"] + L * block_moe_tot + d
    moe_untied_act = 2 * m7b["emb"] + L * block_moe_act + d
    assert moe_untied_tot == 36_240_101_376
    assert moe_untied_act == 10_268_971_008
    assert abs(moe_untied_tot / moe_untied_act - 3.5291) < 1e-3

    # Passo 4: Perda auxiliar alpha = 0.01, E = 8, k = 2
    alpha = 0.01
    f_unif = np.full(E, 1.0 / E)
    P_unif = np.full(E, 1.0 / E)
    l_unif = alpha * E * float(np.dot(f_unif, P_unif))
    assert abs(l_unif - 0.01) < 1e-12

    f_col = np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    P_col = np.array([0.45, 0.45] + [0.10 / 6.0] * 6)
    assert abs(f_col.sum() - 1.0) < 1e-12
    assert abs(P_col.sum() - 1.0) < 1e-12
    l_col = alpha * E * float(np.dot(f_col, P_col))
    assert abs(l_col - 0.036) < 1e-12
    assert abs(l_col / l_unif - 3.6) < 1e-12

    P_full = np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    l_full = alpha * E * float(np.dot(f_col, P_full))
    assert abs(l_full - 0.04) < 1e-12


def verify_ex_01() -> float:
    """Ex. 1 (warmup): Largura SwiGLU para d = 2048 arredondada para cima a múltiplo de 256."""
    d = 2048
    exact = (8.0 / 3.0) * d
    assert abs(exact - 5461.3333333) < 1e-4
    d_ff = math.ceil(exact / 256) * 256
    assert d_ff == 5632
    assert 3 * d * d_ff == 34_603_008
    assert 8 * d * d == 33_554_432
    assert abs((3 * d * d_ff) / (8 * d * d) - 1.03125) < 1e-6

    # Traps:
    assert int(exact) == 5461
    assert (math.floor(exact / 256) * 256) == 5376
    assert 4 * d == 8192
    assert math.ceil(exact / 128) * 128 == 5504
    return float(d_ff)


def verify_ex_02() -> float:
    """Ex. 2 (fading): LayerNorm vs. RMSNorm em x = [1, 3, 3, 9] sob 5x e x + 10."""
    x = np.array([1.0, 3.0, 3.0, 9.0], dtype=np.float64)
    ln_x = layernorm_np(x, eps=0.0)
    rms_x = rmsnorm_np(x, eps=0.0)

    assert np.allclose(ln_x, np.array([-1.0, -1.0 / 3.0, -1.0 / 3.0, 5.0 / 3.0]), atol=1e-12)
    assert np.allclose(rms_x, np.array([0.2, 0.6, 0.6, 1.8]), atol=1e-12)
    assert abs(float(np.mean(rms_x ** 2)) - 1.0) < 1e-12

    # Reescalonamento 5x: ambas invariantes
    assert np.allclose(layernorm_np(5.0 * x, eps=0.0), ln_x, atol=1e-12)
    assert np.allclose(rmsnorm_np(5.0 * x, eps=0.0), rms_x, atol=1e-12)

    # Translação +10: apenas LayerNorm invariante
    x_shift = x + 10.0
    assert np.allclose(layernorm_np(x_shift, eps=0.0), ln_x, atol=1e-12)
    rms_shift = rmsnorm_np(x_shift, eps=0.0)
    assert abs(math.sqrt(np.mean(x_shift ** 2)) - math.sqrt(205.0)) < 1e-12
    assert abs(rms_shift[-1] - 19.0 / math.sqrt(205.0)) < 1e-12
    assert abs(rms_shift[-1] - 1.3270228) < 1e-5

    # Traps:
    assert abs(ln_x[-1] - 1.6666667) < 1e-5
    assert abs(x[-1] / float(np.linalg.norm(x)) - 0.9) < 1e-12
    assert abs(x[-1] / float(np.mean(x ** 2)) - 0.36) < 1e-12
    return float(rms_x[-1])


def verify_ex_03() -> None:
    """Ex. 3 (diagnosis/claim_eval): Crescimento O(sqrt(L)) da norma residual no Pré-Norm."""
    assert abs(math.sqrt(1 + 2 * 4) - 3.0) < 1e-12
    assert abs(math.sqrt(1 + 2 * 32) - 8.0622577) < 1e-5
    assert abs(math.sqrt(1 + 2 * 80) - 12.6885775) < 1e-5

    # Simulação Monte Carlo confirmando crescimento sqrt(1 + 2L)
    rng = np.random.default_rng(2026)
    L, d, trials = 32, 256, 2000
    x = rng.standard_normal((trials, d))
    for _ in range(2 * L):
        x = x + rng.standard_normal((trials, d))
    rms_emp = float(np.mean(np.sqrt(np.mean(x ** 2, axis=1))))
    assert abs(rms_emp - math.sqrt(1 + 2 * L)) < 0.1


def verify_ex_04() -> float:
    """Ex. 4 (application/construct): Cota da perda auxiliar MoE, anti-correlação e colapso E=16."""
    rng = np.random.default_rng(99)
    E, alpha = 16, 0.02

    # Verificação empírica de Cauchy-Schwarz para distribuições aleatórias no simplex
    for _ in range(200):
        P = rng.dirichlet(np.ones(E))
        l_val = alpha * E * float(np.dot(P, P))
        assert l_val >= alpha - 1e-12

    # Equilíbrio uniforme
    P_unif = np.full(E, 1.0 / E)
    l_unif = alpha * E * float(np.dot(P_unif, P_unif))
    assert abs(l_unif - alpha) < 1e-12

    # Contraexemplo anti-correlacionado sem vínculo top-k (E = 2)
    f_anti = np.array([1.0, 0.0])
    P_anti = np.array([0.0, 1.0])
    assert alpha * 2 * float(np.dot(f_anti, P_anti)) == 0.0 < alpha

    # Colapso total k = 1 em E = 16
    l_col = alpha * E * 1.0
    assert abs(l_col - 0.32) < 1e-12
    assert abs(l_col / l_unif - 16.0) < 1e-12

    # Traps:
    assert abs(alpha - 0.02) < 1e-12
    assert abs(alpha * (E / 2) - 0.16) < 1e-12
    assert abs(alpha / E - 0.00125) < 1e-12
    return float(l_col)


def verify_ex_05() -> float:
    """Ex. 5 (interleaved cap03+cap05+cap06+cap07): Auditoria completa Lumen-MoE-Nano."""
    L, d, h, n_kv, d_ff, V = 4, 128, 4, 2, 384, 512
    E, k = 4, 1
    dense = count_lumen_params(L=L, d=d, h=h, n_kv=n_kv, d_ff=d_ff, V=V)
    assert dense["tied"] == 853_120

    router_block = d * E
    assert router_block == 512
    block_tot = dense["gqa"] + dense["norm_block"] + router_block + E * dense["ffn"]
    block_act = dense["gqa"] + dense["norm_block"] + router_block + k * dense["ffn"]
    assert block_tot == 639_744
    assert block_act == 197_376

    n_tot = dense["emb"] + L * block_tot + d
    n_act = dense["emb"] + L * block_act + d
    assert n_tot == 2_624_640
    assert n_act == 855_168
    assert n_tot - dense["tied"] == 1_771_520
    assert abs(n_tot / n_act - 3.0691513) < 1e-5
    assert abs((n_act - dense["tied"]) / dense["tied"] * 100.0 - 0.24006) < 1e-4

    # Memória em BF16 (KiB)
    mem_dense_kib = (dense["tied"] * 2) / 1024.0
    mem_moe_kib = (n_tot * 2) / 1024.0
    assert abs(mem_dense_kib - 1666.25) < 1e-12
    assert abs(mem_moe_kib - 5126.25) < 1e-12

    # Traps:
    assert n_tot - L * router_block == 2_622_592  # esqueceu roteadores
    assert n_tot + dense["emb"] == 2_690_176  # untied
    assert n_act == 855_168  # ativos em vez de totais
    assert 4 * dense["tied"] == 3_412_480  # multiplicou tudo por 4
    return float(n_tot)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap07.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_section_1_rmsnorm_and_prenorm()
    chk_rmsnorm = verify_checkpoint_rmsnorm()
    verify_section_2_swiglu()
    verify_section_3_table_and_codewalk()
    verify_section_4_moe_identity()
    verify_worked_example()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    verify_ex_03()
    ex04 = verify_ex_04()
    ex05 = verify_ex_05()

    validate_env_numeric_checks({
        "cap07-chk-rmsnorm-escala": chk_rmsnorm,
        "cap07-ex-01": ex01,
        "cap07-ex-02": ex02,
        "cap07-ex-04": ex04,
        "cap07-ex-05": ex05,
    })
    print("cap07_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
