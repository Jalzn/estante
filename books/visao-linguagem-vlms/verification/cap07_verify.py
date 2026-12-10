from __future__ import annotations

import json
import math
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class ViTBlock(nn.Module):
    """Bloco ViT Pre-LN bidirecional com MLP GELU (identico ao cap01)."""

    def __init__(self, d_v: int, h_v: int, d_ff: int) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_v), nn.LayerNorm(d_v)
        self.attn = nn.MultiheadAttention(d_v, h_v, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(d_v, d_ff), nn.GELU(), nn.Linear(d_ff, d_v)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.ln1(z)
        z = z + self.attn(h, h, h, need_weights=False)[0]
        return z + self.mlp(self.ln2(z))


class PatchMerger2x2(nn.Module):
    """Agrupa patches 2x2 contiguos (4*d_v) e projeta via MLP de 2 camadas para d_llm."""

    def __init__(self, d_v: int = 96, d_llm: int = 128) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4 * d_v, d_llm), nn.GELU(), nn.Linear(d_llm, d_llm)
        )

    def forward(self, z: torch.Tensor, g: int = 4) -> torch.Tensor:
        b, _, dv = z.shape
        x = z.view(b, g // 2, 2, g // 2, 2, dv).permute(0, 1, 3, 2, 4, 5)
        return self.mlp(x.reshape(b, (g // 2) ** 2, 4 * dv))


def build_hybrid_mask(
    t_tot: int, v0: int, nv: int, hybrid: bool = True
) -> torch.Tensor:
    """Mascara aditiva (0 / -inf): causal estrita ou bidirecional em [v0, v0+nv)."""
    m = torch.triu(torch.full((t_tot, t_tot), float("-inf")), diagonal=1)
    if hybrid:
        m[v0 : v0 + nv, v0 : v0 + nv] = 0.0
    return m


class GQABlock(nn.Module):
    """Bloco Transformer decoder-only Pre-RMSNorm + GQA + SwiGLU."""

    def __init__(
        self, d: int = 128, h: int = 4, n_kv: int = 2, d_ff: int = 384
    ) -> None:
        super().__init__()
        self.h, self.n_kv, self.dk = h, n_kv, d // h
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, n_kv * self.dk, bias=False)
        self.wv = nn.Linear(d, n_kv * self.dk, bias=False)
        self.wg = nn.Linear(d, d_ff, bias=False)
        self.wu = nn.Linear(d, d_ff, bias=False)
        self.wd = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        u = self.n1(x)
        q = self.wq(u).view(b, t, self.h, self.dk).transpose(1, 2)
        k = self.wk(u).view(b, t, self.n_kv, self.dk).transpose(1, 2)
        v = self.wv(u).view(b, t, self.n_kv, self.dk).transpose(1, 2)
        rep = self.h // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.wo(out.transpose(1, 2).reshape(b, t, d))
        r = self.n2(x)
        return x + self.wd(F.silu(self.wg(r)) * self.wu(r))


class PrismaNanoVLM(nn.Module):
    """VLM autorregressivo completo Prisma-Nano (ViT + PatchMerger 2x2 + LLM GQA)."""

    def __init__(self, vocab: int = 512, d_v: int = 96, d: int = 128) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, d_v, kernel_size=16, stride=16)
        self.pos_embed = nn.Parameter(torch.zeros(1, 16, d_v))
        self.vit = nn.Sequential(*[ViTBlock(d_v, 4, 384) for _ in range(2)])
        self.vit_ln = nn.LayerNorm(d_v)
        self.merger = PatchMerger2x2(d_v, d)
        self.tok_embed = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok_embed.weight, std=0.02)
        self.llm = nn.ModuleList([GQABlock(d, 4, 2, 384) for _ in range(4)])
        self.norm_f = nn.RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.tok_embed.weight  # weight tying

    def forward(
        self,
        imgs: torch.Tensor,
        txt: torch.Tensor,
        sys_len: int = 2,
        hybrid: bool = True,
    ) -> torch.Tensor:
        z = self.patch_embed(imgs).flatten(2).transpose(1, 2) + self.pos_embed
        z_vis = self.merger(self.vit_ln(self.vit(z)))
        e_txt = self.tok_embed(txt)
        h = torch.cat([e_txt[:, :sys_len], z_vis, e_txt[:, sys_len:]], dim=1)
        mask = build_hybrid_mask(h.size(1), sys_len, z_vis.size(1), hybrid).to(h.device)
        for blk in self.llm:
            h = blk(h, mask)
        return self.lm_head(self.norm_f(h))


def mask_active_pairs(t_tot: int, nv: int) -> dict[str, float]:
    """Contagem fechada da Proposicao 7.1 (causal vs. hibrida visual)."""
    a_causal = t_tot * (t_tot + 1) // 2
    extra = nv * (nv - 1) // 2
    a_hib = a_causal + extra
    delta_rel = extra / float(a_causal)
    return {
        "a_causal": float(a_causal),
        "extra": float(extra),
        "a_hib": float(a_hib),
        "delta_rel": delta_rel,
        "causal_density": a_causal / float(t_tot * t_tot),
        "hib_density": a_hib / float(t_tot * t_tot),
    }


def prisma_nano_param_accounting() -> dict[str, int]:
    """Contabilidade fechada de parametros do Prisma-Nano ponta a ponta."""
    # ViT (identico ao cap01: H=W=64, P=16, C=3, d_v=96, d_ff_v=384, L_v=2)
    vit_patch = 96 * (16 * 16 * 3 + 1)
    vit_pos = 16 * 96
    vit_block = 4 * 96 * 96 + 2 * 96 * 384 + 384 + 9 * 96
    vit_ln_final = 2 * 96
    vit_total = vit_patch + vit_pos + 2 * vit_block + vit_ln_final

    # Conector PatchMerger 2x2: Linear(384, 128) + Linear(128, 128) com vies
    conn_l1 = 384 * 128 + 128
    conn_l2 = 128 * 128 + 128
    conn_total = conn_l1 + conn_l2

    # LLM GQA + RMSNorm + SwiGLU (L=4, d=128, h=4, n_kv=2, d_k=32, d_ff=384, |V|=512)
    d, h, n_kv, d_ff, vocab = 128, 4, 2, 384, 512
    dk = d // h
    llm_embed = vocab * d
    llm_attn = 2 * d * d + 2 * d * (n_kv * dk)
    llm_swiglu = 3 * d * d_ff
    llm_norms_block = 2 * d
    llm_block = llm_attn + llm_swiglu + llm_norms_block
    llm_norm_f = d
    # Com weight tying: lm_head compartilha pesos com tok_embed
    llm_total_tied = llm_embed + 4 * llm_block + llm_norm_f
    llm_total_untied = llm_total_tied + vocab * d

    return {
        "vit_patch": vit_patch,
        "vit_pos": vit_pos,
        "vit_block": vit_block,
        "vit_total": vit_total,
        "conn_l1": conn_l1,
        "conn_l2": conn_l2,
        "conn_total": conn_total,
        "llm_embed": llm_embed,
        "llm_attn": llm_attn,
        "llm_swiglu": llm_swiglu,
        "llm_block": llm_block,
        "llm_total_tied": llm_total_tied,
        "llm_total_untied": llm_total_untied,
        "total_tied": vit_total + conn_total + llm_total_tied,
        "total_untied": vit_total + conn_total + llm_total_untied,
    }


def verify_proposition_and_checkpoints() -> None:
    """Valida Equacoes (7.1)-(7.3), Proposicao 7.1 e checkpoints do texto."""
    # Equacao (7.1): exemplo 576 visuais + 128 texto = 704 (81.82% visual)
    assert 576 + 128 == 704
    assert math.isclose(576 / 704.0, 0.8181818, abs_tol=1e-5)

    # Proposicao 7.1: verificar formula fechada contra construcao matricial real
    for (t_tot, v0, nv) in [(12, 2, 4), (32, 4, 16), (20, 0, 8), (20, 12, 8), (10, 3, 1)]:
        m_causal = build_hybrid_mask(t_tot, v0, nv, hybrid=False)
        m_hib = build_hybrid_mask(t_tot, v0, nv, hybrid=True)
        active_causal = int((m_causal == 0.0).sum().item())
        active_hib = int((m_hib == 0.0).sum().item())
        stats = mask_active_pairs(t_tot, nv)
        assert active_causal == int(stats["a_causal"])
        assert active_hib == int(stats["a_hib"])
        assert active_hib - active_causal == int(stats["extra"])

    # Caso extremo N_v' = 1: zero pares extras
    assert mask_active_pairs(10, 1)["extra"] == 0.0
    # Caso extremo T_txt = 0 (T = N_v'): matriz totalmente cheia N_v'^2
    st_full = mask_active_pairs(16, 16)
    assert st_full["a_hib"] == 256.0
    assert math.isclose(st_full["delta_rel"], 15.0 / 17.0, rel_tol=1e-12)

    # Checkpoint 1: T_sys=4, N_v'=16, T_prompt=12 => T_tot=32
    chk1 = mask_active_pairs(32, 16)
    assert chk1["a_causal"] == 528.0
    assert chk1["extra"] == 120.0
    assert chk1["a_hib"] == 648.0
    assert math.isclose(chk1["delta_rel"], 120.0 / 528.0, rel_tol=1e-12)
    m_chk1 = build_hybrid_mask(32, v0=4, nv=16, hybrid=True)
    # Tokens de sistema (0..3) nao enxergam tokens visuais (4..19)
    assert torch.isinf(m_chk1[:4, 4:20]).all()
    # Bloco visual (4..19) totalmente bidirecional
    assert (m_chk1[4:20, 4:20] == 0.0).all()


def verify_worked_example() -> None:
    """Valida cap07-we-prisma-completo: parametros do Prisma-Nano e mascaras Nano vs 8B."""
    acc = prisma_nano_param_accounting()
    assert acc["vit_patch"] == 73_824
    assert acc["vit_pos"] == 1_536
    assert acc["vit_block"] == 111_840
    assert acc["vit_total"] == 299_232
    assert acc["conn_l1"] == 49_280
    assert acc["conn_l2"] == 16_512
    assert acc["conn_total"] == 65_792
    assert acc["llm_embed"] == 65_536
    assert acc["llm_attn"] == 49_152
    assert acc["llm_swiglu"] == 147_456
    assert acc["llm_block"] == 196_864
    assert acc["llm_total_tied"] == 853_120
    assert acc["total_tied"] == 1_218_144
    assert acc["total_untied"] == 1_283_680

    # Fracoes de parametros no Prisma-Nano
    assert math.isclose(acc["vit_total"] / acc["total_tied"], 0.245646, abs_tol=1e-4)
    assert math.isclose(acc["conn_total"] / acc["total_tied"], 0.054010, abs_tol=1e-4)
    assert math.isclose(acc["llm_total_tied"] / acc["total_tied"], 0.700344, abs_tol=1e-4)

    # Pares ativos: Nano (N_v'=4, T_txt=8 => T_tot=12)
    nano_m = mask_active_pairs(12, 4)
    assert nano_m["a_causal"] == 78.0
    assert nano_m["extra"] == 6.0
    assert nano_m["a_hib"] == 84.0
    assert math.isclose(nano_m["delta_rel"], 6.0 / 78.0, rel_tol=1e-12)
    assert math.isclose(nano_m["delta_rel"] * 100.0, 7.6923, abs_tol=1e-3)

    # Pares ativos: Prisma-8B (N_v'=576, T_txt=128 => T_tot=704)
    p8b_m = mask_active_pairs(704, 576)
    assert p8b_m["a_causal"] == 248_160.0
    assert p8b_m["extra"] == 165_600.0
    assert p8b_m["a_hib"] == 413_760.0
    assert math.isclose(p8b_m["delta_rel"], 165_600.0 / 248_160.0, rel_tol=1e-12)
    assert math.isclose(p8b_m["delta_rel"] * 100.0, 66.73114, abs_tol=1e-3)
    assert math.isclose(p8b_m["causal_density"] * 100.0, 50.0710, abs_tol=1e-3)
    assert math.isclose(p8b_m["hib_density"] * 100.0, 83.4840, abs_tol=1e-3)


def verify_codewalk_prisma_nano() -> None:
    """Executa e audita o PrismaNanoVLM do codewalk: shapes, perda mascarada, gradientes e params."""
    torch.manual_seed(7)
    model = PrismaNanoVLM()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 1_218_144

    # Verificar PatchMerger2x2 agrupamento espacial 2x2 exato
    g = 4
    grid = torch.arange(16, dtype=torch.float32).view(1, 16, 1)
    x_group = grid.view(1, g // 2, 2, g // 2, 2, 1).permute(0, 1, 3, 2, 4, 5).reshape(1, 4, 4)
    # Bloco superior esquerdo deve conter indices {0, 1, 4, 5}
    assert x_group[0, 0].tolist() == [0.0, 1.0, 4.0, 5.0]
    assert x_group[0, 1].tolist() == [2.0, 3.0, 6.0, 7.0]
    assert x_group[0, 2].tolist() == [8.0, 9.0, 12.0, 13.0]
    assert x_group[0, 3].tolist() == [10.0, 11.0, 14.0, 15.0]

    # Forward pass com B=2, imagem (2, 3, 64, 64) e texto (2, 8) -> T_tot = 12
    imgs = torch.randn(2, 3, 64, 64)
    txt = torch.randint(0, 512, (2, 8))
    logits_hib = model(imgs, txt, sys_len=2, hybrid=True)
    logits_cau = model(imgs, txt, sys_len=2, hybrid=False)
    assert logits_hib.shape == (2, 12, 512)
    assert logits_cau.shape == (2, 12, 512)

    # Os 2 tokens de sistema (posicoes 0..1) nao enxergam a imagem em nenhuma mascara
    assert torch.allclose(logits_hib[:, :2], logits_cau[:, :2], atol=1e-6)
    # Ja os tokens visuais e posteriores diferem entre mascara hibrida e causal
    assert not torch.allclose(logits_hib[:, 2:6], logits_cau[:, 2:6], atol=1e-4)

    # Perda restrita exclusivamente aos 4 tokens de resposta finais
    resp_len = 4
    labels = torch.full((2, 12), -100, dtype=torch.long)
    labels[:, -resp_len:] = txt[:, -resp_len:]
    loss = F.cross_entropy(
        logits_hib[:, :-1].reshape(-1, 512),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    assert torch.isfinite(loss) and math.isclose(loss.item(), 6.2196, abs_tol=1e-3)
    assert int((labels[:, 1:] != -100).sum().item()) == 2 * resp_len

    # Verificar que o gradiente da perda textual atravessa o LLM e alcanca o PatchEmbed no ViT
    loss.backward()
    assert model.patch_embed.weight.grad is not None
    assert torch.isfinite(model.patch_embed.weight.grad).all()
    assert float(model.patch_embed.weight.grad.abs().sum().item()) > 0.0


def verify_ex_01() -> float:
    """Valida cap07-ex-01: T_sys=16, N_v'=256, T_prompt+T_resp=128 => T_tot=400."""
    t_tot = 16 + 256 + 128
    nv = 256
    assert t_tot == 400
    st = mask_active_pairs(t_tot, nv)
    assert st["a_causal"] == 80_200.0
    assert st["extra"] == 32_640.0
    assert st["a_hib"] == 112_840.0
    pct = st["delta_rel"] * 100.0
    assert math.isclose(pct, 40.698254, abs_tol=1e-4)

    # Traps verificados
    trap_t2 = (st["extra"] / float(t_tot * t_tot)) * 100.0
    trap_no_half = ((nv * (nv - 1)) / st["a_causal"]) * 100.0
    trap_asymp = ((nv / float(t_tot)) ** 2) * 100.0
    trap_by_hib = (st["extra"] / st["a_hib"]) * 100.0
    assert math.isclose(trap_t2, 20.40, abs_tol=0.01)
    assert math.isclose(trap_no_half, 81.3965, abs_tol=0.01)
    assert math.isclose(trap_asymp, 40.96, abs_tol=0.01)
    assert math.isclose(trap_by_hib, 28.9259, abs_tol=0.01)
    return pct


def verify_ex_02() -> float:
    """Valida cap07-ex-02: MLP 1x1 vs Early Fusion continuo no Prisma-Nano."""
    acc = prisma_nano_param_accounting()
    orig = acc["total_tied"]
    assert orig == 1_218_144

    # (a) MLP 1x1: Linear(96, 128) + Linear(128, 128) com vies
    mlp_1x1 = (96 * 128 + 128) + (128 * 128 + 128)
    assert mlp_1x1 == 28_928
    total_a = acc["vit_total"] + mlp_1x1 + acc["llm_total_tied"]
    assert total_a == 1_181_280

    # (b) Early fusion continuo: Conv2d(3, 128, 16, 16) + pos_embed(1, 16, 128) + LLM
    ef_conv = 128 * (16 * 16 * 3 + 1)
    ef_pos = 16 * 128
    assert ef_conv == 98_432 and ef_pos == 2_048
    total_b = ef_conv + ef_pos + acc["llm_total_tied"]
    assert total_b == 953_600

    # Verificar instancia real em PyTorch
    ef_layer = nn.Conv2d(3, 128, kernel_size=16, stride=16)
    assert sum(p.numel() for p in ef_layer.parameters()) == ef_conv

    red_abs = orig - total_b
    assert red_abs == 264_544
    red_pct = (red_abs / float(orig)) * 100.0
    assert math.isclose(red_pct, 21.71697, abs_tol=1e-4)

    # Traps verificados
    trap_no_ef = ((acc["vit_total"] + acc["conn_total"]) / float(orig)) * 100.0
    trap_no_pos = ((orig - (ef_conv + acc["llm_total_tied"])) / float(orig)) * 100.0
    trap_div_new = (red_abs / float(total_b)) * 100.0
    trap_untied = (red_abs / float(acc["total_untied"])) * 100.0
    assert math.isclose(trap_no_ef, 29.9656, abs_tol=0.01)
    assert math.isclose(trap_no_pos, 21.8851, abs_tol=0.01)
    assert math.isclose(trap_div_new, 27.7416, abs_tol=0.01)
    assert math.isclose(trap_untied, 20.6082, abs_tol=0.01)
    return red_pct


def verify_ex_03() -> None:
    """Valida cap07-ex-03: diagnostico de labels=0 e mascara multi-imagem vazada."""
    # Bug 1: preencher posicoes visuais com 0 em vez de -100 inclui alvos falsos
    b, t_tot, nv, resp_len = 1, 12, 4, 4
    labels_bug = torch.full((b, t_tot), -100, dtype=torch.long)
    labels_bug[:, 2 : 2 + nv] = 0  # erro silencioso: prevendo token ID 0
    labels_bug[:, -resp_len:] = torch.tensor([[10, 20, 30, 40]])
    assert int((labels_bug[:, 1:] != -100).sum().item()) == nv + resp_len == 8

    labels_fix = torch.full((b, t_tot), -100, dtype=torch.long)
    labels_fix[:, -resp_len:] = torch.tensor([[10, 20, 30, 40]])
    assert int((labels_fix[:, 1:] != -100).sum().item()) == resp_len == 4

    # Bug 2: duas imagens [2,6) e [9,13) com texto intermediario em [6,9)
    t_multi = 16
    m_bug = torch.triu(torch.full((t_multi, t_multi), float("-inf")), diagonal=1)
    m_bug[2:13, 2:13] = 0.0  # erro: une as duas imagens e o texto intermediario
    # Texto intermediario (pos 6) vaza para imagem 2 (pos 9..12)
    assert (m_bug[6:9, 9:13] == 0.0).all()

    m_fix = torch.triu(torch.full((t_multi, t_multi), float("-inf")), diagonal=1)
    m_fix[2:6, 2:6] = 0.0
    m_fix[9:13, 9:13] = 0.0
    # Agora texto intermediario (pos 6..8) nao enxerga imagem 2 (pos 9..12)
    assert torch.isinf(m_fix[6:9, 9:13]).all()
    assert int((m_fix == 0.0).sum().item()) == (16 * 17 // 2) + 2 * (4 * 3 // 2) == 148


def verify_ex_04() -> None:
    """Valida cap07-ex-04: invalidacao de prefix caching sob mascara bidirecional imagem+prompt."""
    torch.manual_seed(19)
    blk = GQABlock(d=32, h=4, n_kv=2, d_ff=64).eval()
    img_toks = torch.randn(1, 4, 32)
    p1 = torch.randn(1, 3, 32)
    p2 = torch.randn(1, 3, 32)
    seq1 = torch.cat([img_toks, p1], dim=1)
    seq2 = torch.cat([img_toks, p2], dim=1)

    # Mascara hibrida restrita ao bloco visual [0, 4): estados da imagem sao identicos
    m_vis = build_hybrid_mask(7, v0=0, nv=4, hybrid=True)
    # Mascara Prefix-LM sobre imagem + pergunta [0, 7): imagem depende da pergunta
    m_all = build_hybrid_mask(7, v0=0, nv=7, hybrid=True)

    with torch.no_grad():
        out1_vis = blk(seq1, m_vis)[:, :4]
        out2_vis = blk(seq2, m_vis)[:, :4]
        out1_all = blk(seq1, m_all)[:, :4]
        out2_all = blk(seq2, m_all)[:, :4]

    assert torch.allclose(out1_vis, out2_vis, atol=1e-6)
    assert not torch.allclose(out1_all, out2_all, atol=1e-4)


def verify_ex_05() -> None:
    """Valida cap07-ex-05: multi-imagem, cota QK-Norm e FLOPs modulares vs early fusion."""
    # (a) K=4 imagens de 144 tokens vs K=1 imagem de 576 tokens (T_txt=128, T_tot=704)
    a_causal = 704 * 705 // 2
    assert a_causal == 248_160
    extra_k4 = 4 * (144 * 143 // 2)
    extra_k1 = 576 * 575 // 2
    assert extra_k4 == 41_184
    assert extra_k1 == 165_600
    assert math.isclose(extra_k4 / a_causal * 100.0, 16.5957, abs_tol=1e-3)
    assert math.isclose(extra_k1 / a_causal * 100.0, 66.7311, abs_tol=1e-3)
    assert math.isclose(extra_k1 / float(extra_k4), 4.02098, abs_tol=1e-3)

    # (b) QK-Norm invariancia a gamma e cota sqrt(d_k) ||g_q||_inf ||g_k||_inf
    torch.manual_seed(23)
    dk = 64
    q_norm = nn.RMSNorm(dk)
    k_norm = nn.RMSNorm(dk)
    q_base = torch.randn(1, dk)
    k_base = torch.randn(1, dk)
    with torch.no_grad():
        s1 = float((q_norm(q_base) @ k_norm(k_base).T).item()) / math.sqrt(dk)
        s50 = float((q_norm(50.0 * q_base) @ k_norm(50.0 * k_base).T).item()) / math.sqrt(dk)
        assert math.isclose(s1, s50, abs_tol=1e-5)
        bound = math.sqrt(dk) * float(q_norm.weight.abs().max()) * float(k_norm.weight.abs().max())
        assert abs(s1) <= bound + 1e-6

    # (c) FLOPs lineares Prisma-8B: modular (ViT + PatchMerger 2x2) vs early fusion sem compressao
    # ViT SigLIP-SO400M: L_v=27, d_v=1152, d_ff_v=4304, N_v=576
    vit_lin_per_tok = 27 * (8 * 1152 * 1152 + 4 * 1152 * 4304)
    vit_lin_total = 576 * vit_lin_per_tok
    # LLM 8B GQA + SwiGLU: L=32, d=4096, h=32, n_kv=8 (d_kv=1024), d_ff=14336
    llm_lin_per_tok = 32 * 2 * (2 * 4096 * 4096 + 2 * 4096 * 1024 + 3 * 4096 * 14336)
    modular_flops = vit_lin_total + 144 * llm_lin_per_tok
    early_flops = 576 * llm_lin_per_tok
    assert math.isclose(vit_lin_total / 1e9, 473.5532, abs_tol=0.05)
    assert math.isclose(llm_lin_per_tok / 1e9, 13.9586, abs_tol=0.01)
    assert math.isclose(modular_flops / 1e9, 2483.5979, abs_tol=0.1)
    assert math.isclose(early_flops / 1e9, 8040.1788, abs_tol=0.1)
    assert math.isclose(early_flops / float(modular_flops), 3.2373, abs_tol=0.01)


def _intervals_disjoint(a_val: float, a_tol: float, b_val: float, b_tol: float) -> bool:
    """Verifica disjuncao estrita entre [a - tol_a, a + tol_a] e [b - tol_b, b + tol_b]."""
    return abs(a_val - b_val) > (a_tol + b_tol)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Confere expected e disjuncao estrita de traps em ESTANTE_NUMERIC_CHECKS_JSON."""
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return
    parsed: Any = json.loads(raw)
    if isinstance(parsed, dict):
        items = [{"blockId": k, **v} for k, v in parsed.items() if isinstance(v, dict)]
    elif isinstance(parsed, list):
        items = parsed
    else:
        raise ValueError("Formato inesperado em ESTANTE_NUMERIC_CHECKS_JSON")

    for item in items:
        bid = item.get("blockId") or item.get("id")
        if bid not in computed_by_block_id:
            continue
        expected = float(item["expected"])
        tol = float(item.get("tol_abs") or 1e-9)
        assert abs(computed_by_block_id[bid] - expected) <= max(tol, 1e-9), (
            f"Divergencia em {bid}: calculado={computed_by_block_id[bid]} vs expected={expected}"
        )

        traps = item.get("traps") or []
        intervals: list[tuple[str, float, float]] = [("expected", expected, tol)]
        for idx, trap in enumerate(traps):
            t_val = float(trap["value"])
            t_tol = float(trap.get("tol_abs") or 1e-9)
            for prev_name, prev_val, prev_tol in intervals:
                assert _intervals_disjoint(prev_val, prev_tol, t_val, t_tol), (
                    f"Sobreposicao em {bid}: {prev_name}=({prev_val}, +-{prev_tol}) "
                    f"colide com trap[{idx}]=({t_val}, +-{t_tol})"
                )
            intervals.append((f"trap[{idx}]", t_val, t_tol))


def main() -> None:
    verify_proposition_and_checkpoints()
    verify_worked_example()
    verify_codewalk_prisma_nano()
    ex01_pct = verify_ex_01()
    ex02_pct = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    local_checks = [
        {
            "blockId": "cap07-ex-01",
            "expected": 40.70,
            "tol_abs": 0.05,
            "traps": [
                {"value": 20.40, "tol_abs": 0.05},
                {"value": 81.40, "tol_abs": 0.05},
                {"value": 40.96, "tol_abs": 0.05},
                {"value": 28.93, "tol_abs": 0.05},
            ],
        },
        {
            "blockId": "cap07-ex-02",
            "expected": 21.72,
            "tol_abs": 0.05,
            "traps": [
                {"value": 29.97, "tol_abs": 0.05},
                {"value": 21.89, "tol_abs": 0.05},
                {"value": 27.74, "tol_abs": 0.05},
                {"value": 20.61, "tol_abs": 0.05},
            ],
        },
    ]
    computed = {
        "cap07-ex-01": ex01_pct,
        "cap07-ex-02": ex02_pct,
    }
    if not os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON"):
        os.environ["ESTANTE_NUMERIC_CHECKS_JSON"] = json.dumps(local_checks)
    validate_env_numeric_checks(computed)
    print("cap07_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
