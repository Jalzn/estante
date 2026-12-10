from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """Espelho exato do PatchEmbed apresentado no codewalk do cap01."""

    def __init__(self, in_chans: int, d_v: int, patch_size: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, d_v, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.proj(x)
        return y.flatten(2).transpose(1, 2)


def unfold_linear_patch_embed(x: torch.Tensor, conv: nn.Conv2d) -> torch.Tensor:
    """Referencia explicita F.unfold + F.linear com pesos compartilhados de Conv2d."""
    p = conv.kernel_size[0]
    patches = F.unfold(x, kernel_size=p, stride=p).transpose(1, 2)
    weight_flat = conv.weight.flatten(1)
    return F.linear(patches, weight_flat, conv.bias)


class ViTBlock(nn.Module):
    """Bloco ViT Pre-LN bidirecional com MLP GELU."""

    def __init__(self, d_v: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_v)
        self.attn = nn.MultiheadAttention(d_v, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_v)
        self.mlp = nn.Sequential(nn.Linear(d_v, d_ff), nn.GELU(), nn.Linear(d_ff, d_v))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.ln1(z)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        z = z + attn_out
        return z + self.mlp(self.ln2(z))


class PrismaVisionEncoder(nn.Module):
    """Codificador visual do Prisma-Nano preservando todos os N_v patches."""

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 16,
        in_chans: int = 3,
        d_v: int = 96,
        n_heads: int = 4,
        d_ff: int = 384,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        n_patches = (img_size // patch_size) ** 2
        self.patch_embed = PatchEmbed(in_chans, d_v, patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, d_v))
        self.blocks = nn.ModuleList(
            [ViTBlock(d_v, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.ln_final = nn.LayerNorm(d_v)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.patch_embed(x) + self.pos_embed
        for blk in self.blocks:
            z = blk(z)
        return self.ln_final(z)


def vit_accounting(
    height: int,
    width: int,
    channels: int,
    patch_size: int,
    d_v: int,
    d_ff: int,
    n_layers: int,
    has_cls: bool = False,
) -> dict[str, float]:
    """Contabilidade fechada das Equacoes (1.3) e (1.5) do cap01."""
    gh = height // patch_size
    gw = width // patch_size
    n_v = gh * gw
    seq_len = n_v + (1 if has_cls else 0)

    patch_params = d_v * (patch_size * patch_size * channels + 1)
    pos_params = seq_len * d_v
    cls_params = d_v if has_cls else 0
    block_params = 4 * d_v * d_v + 2 * d_v * d_ff + d_ff + 9 * d_v
    final_ln_params = 2 * d_v
    total_params = (
        patch_params + pos_params + cls_params + n_layers * block_params + final_ln_params
    )

    patch_flops = 2 * n_v * (patch_size * patch_size * channels) * d_v
    lin_block_flops = seq_len * (8 * d_v * d_v + 4 * d_v * d_ff)
    attn_block_flops = 4 * seq_len * seq_len * d_v
    block_flops = lin_block_flops + attn_block_flops
    total_flops = patch_flops + n_layers * block_flops

    return {
        "gh": float(gh),
        "gw": float(gw),
        "n_v": float(n_v),
        "seq_len": float(seq_len),
        "patch_params": float(patch_params),
        "pos_params": float(pos_params),
        "block_params": float(block_params),
        "total_params": float(total_params),
        "patch_flops": float(patch_flops),
        "lin_block_flops": float(lin_block_flops),
        "attn_block_flops": float(attn_block_flops),
        "block_flops": float(block_flops),
        "total_flops": float(total_flops),
        "n_v_star": float(2 * d_v + d_ff),
        "attn_share_block": attn_block_flops / block_flops,
        "attn_share_total": (n_layers * attn_block_flops) / total_flops,
    }


def verify_opening_and_conv_equivalence() -> None:
    """Valida a fratura da abertura, extremos da Eq. (1.1) e Proposicao 1.1."""
    # Abertura: 224x224 pixel a pixel
    n_px = 224 * 224
    assert n_px == 50176
    entries_per_head = n_px * n_px
    assert entries_per_head == 2_517_630_976
    assert math.isclose(entries_per_head, 2.52e9, rel_tol=0.005)
    mem_12h_bf16_gib = (12 * entries_per_head * 2) / float(2**30)
    assert math.isclose(mem_12h_bf16_gib, 56.2734, abs_tol=1e-3)

    # P = 16 em 224x224
    n_v_16 = (224 // 16) ** 2
    assert n_v_16 == 196
    assert n_v_16**2 == 38416
    assert entries_per_head // (n_v_16**2) == 16**4 == 65536
    mem_12h_p16_mib = (12 * (n_v_16**2) * 2) / float(2**20)
    assert math.isclose(mem_12h_p16_mib, 0.879272, abs_tol=1e-4)

    # Checkpoint cap01-chk-patch-escala: P=16 -> P=8 em 224x224, d_v=768
    s16 = vit_accounting(224, 224, 3, 16, 768, 3072, 12)
    s8 = vit_accounting(224, 224, 3, 8, 768, 3072, 12)
    assert s8["n_v"] / s16["n_v"] == 4.0
    assert (s8["n_v"] ** 2) / (s16["n_v"] ** 2) == 16.0
    assert s8["patch_flops"] == s16["patch_flops"] == 2 * 224 * 224 * 3 * 768
    assert (768 * 16 * 16 * 3) // (768 * 8 * 8 * 3) == 4

    # Proposicao 1.1 em PyTorch com varios formatos (B, C, H, W) e P
    torch.manual_seed(42)
    for (b, c, h, w, p, d_v) in [
        (2, 3, 64, 64, 16, 96),
        (1, 3, 224, 224, 16, 64),
        (2, 3, 84, 56, 14, 48),
    ]:
        pe = PatchEmbed(c, d_v, p).double()
        x = torch.randn(b, c, h, w, dtype=torch.float64)
        y_conv = pe(x)
        y_unfold = unfold_linear_patch_embed(x, pe.proj)
        assert y_conv.shape == (b, (h // p) * (w // p), d_v)
        assert torch.allclose(y_conv, y_unfold, atol=1e-12, rtol=1e-12)
        n_pe_params = sum(param.numel() for param in pe.parameters())
        assert n_pe_params == d_v * (p * p * c + 1)


def verify_worked_example() -> None:
    """Valida cap01-we-prisma-escala e o codewalk cap01-code-prisma-vit."""
    nano = vit_accounting(64, 64, 3, 16, 96, 384, 2, has_cls=False)
    assert nano["n_v"] == 16
    assert nano["patch_params"] == 73_824
    assert nano["pos_params"] == 1_536
    assert nano["block_params"] == 111_840
    assert nano["total_params"] == 299_232
    assert nano["patch_flops"] == 2_359_296
    assert nano["lin_block_flops"] == 3_538_944
    assert nano["attn_block_flops"] == 98_304
    assert nano["total_flops"] == 9_633_792
    assert math.isclose(nano["attn_share_block"], 0.027027, abs_tol=1e-4)
    assert math.isclose(nano["attn_share_total"], 0.020408, abs_tol=1e-4)

    # Prisma-8B / SigLIP-SO400M em 384x384 (27x27 = 729 patches, 378x378 ativos)
    p8b_384 = vit_accounting(384, 384, 3, 14, 1152, 4304, 27, has_cls=False)
    assert p8b_384["gh"] == 27 and p8b_384["n_v"] == 729
    assert p8b_384["patch_params"] == 678_528
    assert p8b_384["pos_params"] == 839_808
    assert p8b_384["block_params"] == 15_239_504
    assert p8b_384["total_params"] == 412_987_248
    assert math.isclose(p8b_384["total_params"] / 1e6, 412.987, abs_tol=1e-3)
    assert p8b_384["patch_flops"] == 987_614_208
    assert math.isclose(p8b_384["lin_block_flops"] / 1e9, 22.1978, abs_tol=1e-3)
    assert math.isclose(p8b_384["attn_block_flops"] / 1e9, 2.4489, abs_tol=1e-3)
    assert math.isclose(p8b_384["block_flops"] / 1e9, 24.6467, abs_tol=1e-3)
    assert math.isclose(p8b_384["total_flops"] / 1e9, 666.4481, abs_tol=1e-3)
    assert p8b_384["n_v_star"] == 6_608
    assert math.isclose(p8b_384["attn_share_total"], 0.099213, abs_tol=1e-4)

    # Razoes Nano -> 8B
    assert math.isclose(p8b_384["total_params"] / nano["total_params"], 1380.157, abs_tol=1.0)
    assert math.isclose(p8b_384["total_flops"] / nano["total_flops"], 69178.17, abs_tol=1.0)

    # Referencia 336x336 (24x24 = 576 patches exatos)
    p8b_336 = vit_accounting(336, 336, 3, 14, 1152, 4304, 27, has_cls=False)
    assert p8b_336["n_v"] == 576
    assert math.isclose(p8b_336["total_flops"] / 1e9, 515.6118, abs_tol=1e-3)

    # Execucao exata do codewalk cap01-code-prisma-vit
    torch.manual_seed(7)
    enc = PrismaVisionEncoder().eval()
    imgs = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        z_conv = enc.patch_embed(imgs)
        z_unfold = unfold_linear_patch_embed(imgs, enc.patch_embed.proj)
        assert torch.allclose(z_conv, z_unfold, atol=1e-6, rtol=1e-5)
        feats = enc(imgs)
    n_params = sum(p.numel() for p in enc.parameters())
    assert feats.shape == (2, 16, 96)
    assert n_params == int(nano["total_params"]) == 299_232


def verify_ex_01() -> float:
    """Valida cap01-ex-01: 256x256, P=16, h_v=12 em BF16 (MiB)."""
    gh = 256 // 16
    n_v = gh * gh
    assert gh == 16 and n_v == 256
    bytes_total = 12 * (n_v**2) * 2
    mib = bytes_total / float(2**20)
    assert math.isclose(mib, 1.5, abs_tol=1e-12)

    # Traps: sem 2 bytes (0.75), FP32 (3.0), 1 cabeca (0.125), MB decimal (1.572864)
    assert math.isclose((12 * (n_v**2)) / float(2**20), 0.75, abs_tol=1e-12)
    assert math.isclose((12 * (n_v**2) * 4) / float(2**20), 3.0, abs_tol=1e-12)
    assert math.isclose(((n_v**2) * 2) / float(2**20), 0.125, abs_tol=1e-12)
    assert math.isclose(bytes_total / 1e6, 1.572864, abs_tol=1e-9)

    # Sanity check: escala (256/224)^4
    ratio = (256.0 / 224.0) ** 4
    mem_224_mib = (12 * (196**2) * 2) / float(2**20)
    assert math.isclose(mem_224_mib * ratio, mib, rel_tol=1e-12)
    return mib


def verify_ex_02() -> float:
    """Valida cap01-ex-02: ViT-Base 224x224, P=16, d_v=768, L_v=12 com [CLS]."""
    vit_b = vit_accounting(224, 224, 3, 16, 768, 3072, 12, has_cls=True)
    assert vit_b["n_v"] == 196 and vit_b["seq_len"] == 197
    assert vit_b["patch_flops"] == 231_211_008
    assert vit_b["lin_block_flops"] == 2_788_687_872
    assert vit_b["attn_block_flops"] == 119_221_248
    assert vit_b["block_flops"] == 2_907_909_120
    assert vit_b["total_flops"] == 35_126_120_448

    gflops = vit_b["total_flops"] / 1e9
    assert math.isclose(gflops, 35.126120448, abs_tol=1e-9)

    # Traps: sem [CLS] (34.9418), GMACs (17.5631), 1 camada (3.1391), sem atencao (33.6955)
    vit_b_no_cls = vit_accounting(224, 224, 3, 16, 768, 3072, 12, has_cls=False)
    assert math.isclose(vit_b_no_cls["total_flops"] / 1e9, 34.9418, abs_tol=1e-3)
    assert math.isclose(gflops / 2.0, 17.5631, abs_tol=1e-3)
    assert math.isclose((vit_b["patch_flops"] + vit_b["block_flops"]) / 1e9, 3.1391, abs_tol=1e-3)
    assert math.isclose((vit_b["patch_flops"] + 12 * vit_b["lin_block_flops"]) / 1e9, 33.6955, abs_tol=1e-3)

    # Sanity check: 197 / (197 + 4608) ~ 4.10%
    assert math.isclose(vit_b["attn_share_block"], 197.0 / (197.0 + 4608.0), rel_tol=1e-12)
    return gflops


def verify_ex_03() -> None:
    """Valida cap01-ex-03: patches sobrepostos com passo S = P/2."""
    for (h, w, p) in [(224, 224, 16), (336, 336, 14), (64, 64, 16), (16, 16, 16)]:
        s = p // 2
        gh_ov = (h - p) // s + 1
        gw_ov = (w - p) // s + 1
        assert gh_ov == 2 * (h // p) - 1
        assert gw_ov == 2 * (w // p) - 1
        n_v = (h // p) * (w // p)
        n_ov = gh_ov * gw_ov
        assert n_ov == 4 * n_v - 2 * (h // p + w // p) + 1

        conv = nn.Conv2d(3, 8, kernel_size=p, stride=s, padding=0)
        out = conv(torch.zeros(1, 3, h, w))
        assert out.shape == (1, 8, gh_ov, gw_ov)

    # Caso numerico 224x224, P=16
    n_v = 14 * 14
    n_ov = 27 * 27
    assert n_v == 196 and n_ov == 729
    assert math.isclose(n_ov / n_v, 3.719388, abs_tol=1e-4)
    assert math.isclose((n_ov / n_v) ** 2, 13.833845, abs_tol=1e-4)
    assert n_ov * n_ov == 531_441


def verify_ex_04() -> None:
    """Valida cap01-ex-04: contraexemplos de permutacao e translacao no ViT."""
    # Contraexemplo 1: permutacao intra-patch
    x_p = np.array([1.0, 0.0])
    x_p_perm = np.array([0.0, 1.0])
    e_patch = np.array([1.0, 3.0])
    assert float(x_p @ e_patch) == 1.0
    assert float(x_p_perm @ e_patch) == 3.0

    # Equivariancia estrita de blocos ViT sem pos_embed sob permutacao de patches
    torch.manual_seed(11)
    blk = ViTBlock(d_v=32, n_heads=4, d_ff=128).eval()
    z = torch.randn(1, 6, 32)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    with torch.no_grad():
        out1 = blk(z)[:, perm, :]
        out2 = blk(z[:, perm, :])
    assert torch.allclose(out1, out2, atol=1e-5)

    # Contraexemplo 2: deslocamento de 1 pixel em P=2 muda conjunto de patches
    sig = np.array([0, 1, 1, 0])
    shifted = np.array([0, 0, 1, 1])
    assert not np.array_equal(sig.reshape(2, 2), shifted.reshape(2, 2))


def verify_ex_05() -> None:
    """Valida cap01-ex-05: limiar N_v*, rho(u) = u/(1+u) e leis k^0, k^2, k^4."""
    d_v, d_ff, p = 1152, 4304, 14
    n_v_star = 2 * d_v + d_ff
    assert n_v_star == 6_608

    # Resolucao 336x336
    s336 = vit_accounting(336, 336, 3, p, d_v, d_ff, 27)
    u336 = s336["n_v"] / n_v_star
    rho336 = u336 / (1.0 + u336)
    assert s336["n_v"] == 576
    assert math.isclose(rho336, s336["attn_share_block"], rel_tol=1e-12)
    assert math.isclose(rho336, 576.0 / 7184.0, rel_tol=1e-12)
    assert math.isclose(rho336, 0.080178, abs_tol=1e-4)

    # Resolucao 1148x1148 (82 x 82 = 6724)
    assert 1148 % 14 == 0 and 1148 // 14 == 82
    s1148 = vit_accounting(1148, 1148, 3, p, d_v, d_ff, 27)
    u1148 = s1148["n_v"] / n_v_star
    rho1148 = u1148 / (1.0 + u1148)
    assert s1148["n_v"] == 6_724
    assert math.isclose(rho1148, s1148["attn_share_block"], rel_tol=1e-12)
    assert math.isclose(rho1148, 6724.0 / 13332.0, rel_tol=1e-12)
    assert math.isclose(rho1148, 0.504350, abs_tol=1e-4)

    # Leis de escala k^0, k^2, k^4 com k = 2 (P = 16 -> P = 8)
    base = vit_accounting(224, 224, 3, 16, 768, 3072, 12)
    fine = vit_accounting(224, 224, 3, 8, 768, 3072, 12)
    assert math.isclose(fine["patch_flops"] / base["patch_flops"], 1.0, rel_tol=1e-12)
    assert math.isclose(fine["lin_block_flops"] / base["lin_block_flops"], 4.0, rel_tol=1e-12)
    assert math.isclose(fine["attn_block_flops"] / base["attn_block_flops"], 16.0, rel_tol=1e-12)

    # Caso k = 14 / 4 = 3.5 em 336x336
    k = 14.0 / 4.0
    assert math.isclose(k**2, 12.25, abs_tol=1e-12)
    assert math.isclose(k**4, 150.0625, abs_tol=1e-12)
    assert (336 // 4) ** 2 == 7_056


def _intervals_disjoint(a_val: float, a_tol: float, b_val: float, b_tol: float) -> bool:
    """Verifica disjunção estrita entre [a - tol_a, a + tol_a] e [b - tol_b, b + tol_b]."""
    return abs(a_val - b_val) > (a_tol + b_tol)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Confere expected e disjunção estrita de traps em ESTANTE_NUMERIC_CHECKS_JSON."""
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

        # Checa disjunção estrita entre expected e todos os traps, e entre traps dois a dois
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
    verify_opening_and_conv_equivalence()
    verify_worked_example()
    ex01_mib = verify_ex_01()
    ex02_gflops = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    # Tambem valida disjunção localmente sobre os traps do cap01 mesmo sem env var
    local_checks = [
        {
            "blockId": "cap01-ex-01",
            "expected": 1.5,
            "tol_abs": 0.001,
            "traps": [
                {"value": 0.75, "tol_abs": 0.001},
                {"value": 3.0, "tol_abs": 0.001},
                {"value": 0.125, "tol_abs": 0.001},
                {"value": 1.572864, "tol_abs": 0.005},
            ],
        },
        {
            "blockId": "cap01-ex-02",
            "expected": 35.1261,
            "tol_abs": 0.05,
            "traps": [
                {"value": 34.9418, "tol_abs": 0.05},
                {"value": 17.5631, "tol_abs": 0.05},
                {"value": 3.1391, "tol_abs": 0.05},
                {"value": 33.6955, "tol_abs": 0.05},
            ],
        },
    ]
    computed = {
        "cap01-ex-01": ex01_mib,
        "cap01-ex-02": ex02_gflops,
    }
    if not os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON"):
        os.environ["ESTANTE_NUMERIC_CHECKS_JSON"] = json.dumps(local_checks)
    validate_env_numeric_checks(computed)
    print("cap01_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
