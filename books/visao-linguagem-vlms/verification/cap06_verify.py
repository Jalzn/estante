from __future__ import annotations

import json
import os
import numpy as np
import torch
import torch.nn as nn


def _check_intervals_disjoint(
    label: str,
    expected: float,
    tol_exp: float,
    traps: list[tuple[float, float]],
) -> None:
    intervals: list[tuple[str, float, float]] = [
        ("expected", expected - tol_exp, expected + tol_exp)
    ]
    for idx, (val, tol) in enumerate(traps):
        intervals.append((f"trap[{idx}]={val}", val - tol, val + tol))
    for i in range(len(intervals)):
        name_i, lo_i, hi_i = intervals[i]
        for j in range(i + 1, len(intervals)):
            name_j, lo_j, hi_j = intervals[j]
            assert hi_i < lo_j or hi_j < lo_i, (
                f"{label}: sobreposicao entre {name_i} [{lo_i}, {hi_i}] e "
                f"{name_j} [{lo_j}, {hi_j}]"
            )


def mlp_params(d_v: int, d: int, d_mid: int | None = None) -> int:
    """Parametros exatos de um projetor MLP de 2 camadas com vieses."""
    mid = d if d_mid is None else d_mid
    return mid * (d_v + 1) + d * (mid + 1)


def patch_merger_params(
    d_v: int, d: int, m: int = 2, d_mid: int | None = None
) -> int:
    """Parametros exatos de LayerNorm(d_v) + MLP (m^2 * d_v -> d_mid -> d) com vieses."""
    mid = d if d_mid is None else d_mid
    in_dim = (m * m) * d_v
    return 2 * d_v + mid * (in_dim + 1) + d * (mid + 1)


def perceiver_params(
    d_v: int, d_c: int, d: int, num_queries: int, num_layers: int = 1
) -> int:
    """Parametros exatos de PerceiverResampler (consultas + L_c blocos + projecao final)."""
    query_table = num_queries * d_c
    per_layer = (
        (4 * d_c + 2 * d_v)  # ln_q(d_c) + ln_kv(d_v) + ln_ffn(d_c)
        + (2 * d_c * d_c + 2 * d_v * d_c + 4 * d_c)  # MultiheadAttention Q, K, V, O com vies
        + (8 * d_c * d_c + 5 * d_c)  # FFN d_c -> 4*d_c -> d_c com vies
    )
    proj_out = d * (d_c + 1)
    return query_table + num_layers * per_layer + proj_out


def verify_section_1_mlp() -> None:
    """Valida abertura, projecao linear (LLaVA) e MLP 2 camadas (LLaVA-1.5) no Prisma-8B."""
    d_v, d, n_v = 1152, 4096, 1024
    kv_per_token_kib = 128  # 2 * 32 * 8 * 128 * 2 / 1024

    # Projecao linear (LLaVA)
    linear_params = d * (d_v + 1)
    assert linear_params == 4_722_688

    # Projetor MLP 2 camadas com d_mid = d (LLaVA-1.5 no Prisma-8B)
    p_mlp = mlp_params(d_v, d, d)
    assert p_mlp == 21_504_000
    assert abs(p_mlp / 1e6 - 21.504) < 1e-12

    # Pares de atencao e KV cache com N_v' = 1024
    pairs = n_v * n_v
    kv_mib = (n_v * kv_per_token_kib) / 1024.0
    assert pairs == 1_048_576
    assert abs(kv_mib - 128.0) < 1e-12


def verify_section_2_patchmerger() -> None:
    """Valida fusao espacial 2x2, pitfall de reshape 1D e checkpoint 1."""
    d_v, d = 1152, 4096

    # Prisma-8B com d_mid = d vs Qwen2-VL com d_mid = 4 * d_v
    p_pm_prisma = patch_merger_params(d_v, d, m=2, d_mid=d)
    p_pm_qwen = patch_merger_params(d_v, d, m=2, d_mid=4 * d_v)
    assert p_pm_prisma == 35_662_080
    assert p_pm_qwen == 40_119_040

    # Pitfall: reshape 1D agrupa 4 patches horizontais em vez de bloco 2x2
    gh, gw = 4, 4
    coords = torch.arange(gh * gw, dtype=torch.float32).view(1, gh * gw, 1)
    merged_2d = (
        coords.view(1, gh // 2, 2, gw // 2, 2, 1)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(1, (gh // 2) * (gw // 2), 4)
    )
    merged_1d_bug = coords.reshape(1, (gh * gw) // 4, 4)

    # Primeiro bloco 2x2 real deve unir (0,0)=0, (0,1)=1, (1,0)=4, (1,1)=5
    assert merged_2d[0, 0].tolist() == [0.0, 1.0, 4.0, 5.0]
    # O bug 1D une erroneamente a primeira linha inteira [0, 1, 2, 3]
    assert merged_1d_bug[0, 0].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert not torch.equal(merged_2d, merged_1d_bug)

    # Checkpoint 1: grade 48x32 (N_v = 1536) -> 24x16 (N_v' = 384), reducao 16x em pares
    n_chk = 48 * 32
    n_chk_out = n_chk // 4
    assert n_chk == 1536
    assert n_chk_out == 384
    assert (n_chk**2) // (n_chk_out**2) == 16


def verify_section_3_perceiver_qformer_table() -> None:
    """Valida complexidade do Perceiver, parametros e tabela comparativa do Prisma-8B."""
    d_v, d_c, d = 1152, 1152, 4096
    q, l_c, n_v = 64, 2, 1024

    p_perc = perceiver_params(d_v=d_v, d_c=d_c, d=d, num_queries=q, num_layers=l_c)
    assert p_perc == 36_681_472

    # FLOPs de atencao cruzada (QK^T + AV): 4 * L_c * Q * N_v * d_c
    xattn_flops_1024 = 4 * l_c * q * n_v * d_c
    xattn_flops_4096 = 4 * l_c * q * (4 * n_v) * d_c
    assert xattn_flops_1024 == 603_979_776  # ~0,604 GFLOPs
    assert xattn_flops_4096 == 4 * xattn_flops_1024  # crescimento estritamente linear em N_v

    # KV cache para Q = 64 (Perceiver) e Q = 32 (Q-Former) no Prisma-8B (128 KiB/token)
    assert (64 * 128) / 1024.0 == 8.0
    assert (32 * 128) / 1024.0 == 4.0

    # Pares de atencao visuais no LLM (N_v'^2)
    assert 1024**2 == 1_048_576
    assert 256**2 == 65_536
    assert 64**2 == 4_096
    assert 32**2 == 1_024
    assert (1024**2) // (64**2) == 256
    assert (1024**2) // (32**2) == 1024


def verify_worked_example() -> None:
    """Valida Exemplo 6.1 (cap06-we-orcamento-prisma8b) para N_v = 1024 no Prisma-8B."""
    d_v, d, n_v = 1152, 4096, 1024
    kv_kib = 128

    # 1. MLP direto (d_mid = d)
    n_mlp = n_v
    p_mlp = mlp_params(d_v, d, d)
    pairs_mlp = n_mlp**2
    kv_mlp_mib = (n_mlp * kv_kib) / 1024.0
    assert (n_mlp, p_mlp, pairs_mlp, kv_mlp_mib) == (1024, 21_504_000, 1_048_576, 128.0)

    # 2. PatchMerger 2x2 (LayerNorm(d_v) + MLP 4*d_v -> d -> d)
    n_pm = n_v // 4
    p_pm = patch_merger_params(d_v, d, m=2, d_mid=d)
    pairs_pm = n_pm**2
    kv_pm_mib = (n_pm * kv_kib) / 1024.0
    assert (n_pm, p_pm, pairs_pm, kv_pm_mib) == (256, 35_662_080, 65_536, 32.0)

    # 3. Perceiver Resampler (L_c = 2, d_c = 1152, Q = 64)
    n_perc = 64
    p_perc = perceiver_params(d_v=d_v, d_c=d_v, d=d, num_queries=n_perc, num_layers=2)
    pairs_perc = n_perc**2
    kv_perc_mib = (n_perc * kv_kib) / 1024.0
    assert (n_perc, p_perc, pairs_perc, kv_perc_mib) == (64, 36_681_472, 4_096, 8.0)

    # Razoes de reducao
    assert pairs_mlp // pairs_pm == 16
    assert pairs_mlp // pairs_perc == 256
    assert kv_mlp_mib / kv_pm_mib == 4.0
    assert kv_mlp_mib / kv_perc_mib == 16.0


def verify_codewalk_logic() -> None:
    """Executa e valida PatchMerger2x2 e PerceiverResampler do codewalk cap06-code-conectores."""

    class PatchMerger2x2(nn.Module):
        def __init__(self, d_v: int, d: int, d_mid: int | None = None) -> None:
            super().__init__()
            mid = d if d_mid is None else d_mid
            self.norm = nn.LayerNorm(d_v)
            self.mlp = nn.Sequential(
                nn.Linear(4 * d_v, mid),
                nn.GELU(),
                nn.Linear(mid, d),
            )

        def forward(self, h_v: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
            assert gh % 2 == 0 and gw % 2 == 0, "Grade deve ter lados pares"
            b, n_v, d_v = h_v.shape
            assert n_v == gh * gw
            x = self.norm(h_v).view(b, gh // 2, 2, gw // 2, 2, d_v)
            x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, (gh // 2) * (gw // 2), 4 * d_v)
            return self.mlp(x)

    class PerceiverResampler(nn.Module):
        def __init__(
            self, d_v: int, d_c: int, d: int, num_queries: int, num_heads: int = 4
        ) -> None:
            super().__init__()
            self.queries = nn.Parameter(torch.randn(1, num_queries, d_c) * 0.02)
            self.ln_q = nn.LayerNorm(d_c)
            self.ln_kv = nn.LayerNorm(d_v)
            self.attn = nn.MultiheadAttention(
                embed_dim=d_c, num_heads=num_heads, kdim=d_v, vdim=d_v, batch_first=True
            )
            self.ln_ffn = nn.LayerNorm(d_c)
            self.ffn = nn.Sequential(
                nn.Linear(d_c, 4 * d_c),
                nn.GELU(),
                nn.Linear(4 * d_c, d_c),
            )
            self.proj_out = nn.Linear(d_c, d)

        def forward(self, h_v: torch.Tensor) -> torch.Tensor:
            q = self.queries.expand(h_v.size(0), -1, -1)
            kv = self.ln_kv(h_v)
            attn_out, _ = self.attn(self.ln_q(q), kv, kv, need_weights=False)
            latents = q + attn_out
            latents = latents + self.ffn(self.ln_ffn(latents))
            return self.proj_out(latents)

    torch.manual_seed(42)
    B, gh, gw, d_v, d = 2, 4, 4, 96, 128
    h_v = torch.randn(B, gh * gw, d_v, requires_grad=True)

    merger = PatchMerger2x2(d_v=d_v, d=d)
    z_pm = merger(h_v, gh=gh, gw=gw)
    assert z_pm.shape == (B, 4, d)

    perceiver = PerceiverResampler(d_v=d_v, d_c=d_v, d=d, num_queries=6, num_heads=4)
    z_perc = perceiver(h_v)
    assert z_perc.shape == (B, 6, d)

    n_pm = sum(p.numel() for p in merger.parameters())
    n_perc = sum(p.numel() for p in perceiver.parameters())
    assert n_pm == patch_merger_params(d_v, d, m=2, d_mid=d) == 65_984
    assert n_perc == perceiver_params(d_v, d_v, d, num_queries=6, num_layers=1) == 125_024

    # Verifica tambem Perceiver com d_c != d_v (caso heterogeneo)
    perceiver_het = PerceiverResampler(d_v=96, d_c=64, d=128, num_queries=6, num_heads=4)
    z_het = perceiver_het(h_v)
    assert z_het.shape == (B, 6, 128)
    assert sum(p.numel() for p in perceiver_het.parameters()) == perceiver_params(
        d_v=96, d_c=64, d=128, num_queries=6, num_layers=1
    )

    # Fluxo de gradiente fim a fim
    loss = z_pm.sum() + z_perc.sum()
    loss.backward()
    assert h_v.grad is not None and torch.isfinite(h_v.grad).all()


def verify_ex_01() -> float:
    """Valida Exercicio 1: parametros do PatchMerger 2x2 estilo Qwen2-VL (d_v=768, d=2048, d_mid=4*d_v)."""
    d_v, d = 768, 2048
    d_mid = 4 * d_v  # 3072
    ln_params = 2 * d_v  # 1536
    fc1_params = d_mid * (4 * d_v + 1)  # 9_440_256
    fc2_params = d * (d_mid + 1)  # 6_293_504
    total = ln_params + fc1_params + fc2_params
    assert ln_params == 1_536
    assert fc1_params == 9_440_256
    assert fc2_params == 6_293_504
    assert total == 15_735_296
    assert total == patch_merger_params(d_v, d, m=2, d_mid=4 * d_v)

    expected_m = total / 1e6  # 15.735296

    # Traps
    trap_no_merge = (2 * d_v + d_v * (d_v + 1) + d * (d_v + 1)) / 1e6  # 2.167040
    trap_dmid_d = patch_merger_params(d_v, d, m=2, d_mid=d) / 1e6  # 10.491392
    trap_factor2 = (2 * d_v + (2 * d_v) * (2 * d_v + 1) + d * (2 * d_v + 1)) / 1e6  # 5.510144
    assert abs(trap_no_merge - 2.16704) < 1e-6
    assert abs(trap_dmid_d - 10.491392) < 1e-6
    assert abs(trap_factor2 - 5.510144) < 1e-6

    _check_intervals_disjoint(
        "cap06-ex-01",
        expected_m,
        0.02,
        [(trap_no_merge, 0.05), (trap_dmid_d, 0.05), (trap_factor2, 0.05)],
    )
    return expected_m


def verify_ex_02() -> None:
    """Valida Exercicio 2: cadeia de variacao no Perceiver Resampler."""
    l_c, d_c = 2, 1152
    l_llm, d = 32, 4096
    kv_kib = 128

    # (b) N_v -> 4 * N_v com Q = 64 fixo
    n1, n2, q = 1024, 4096, 64
    f_perc_1 = 4 * l_c * q * n1 * d_c
    f_perc_2 = 4 * l_c * q * n2 * d_c
    assert f_perc_2 / f_perc_1 == 4.0

    f_llm_mlp_1 = 4 * l_llm * (n1**2) * d
    f_llm_mlp_2 = 4 * l_llm * (n2**2) * d
    assert f_llm_mlp_2 / f_llm_mlp_1 == 16.0

    f_llm_perc_1 = 4 * l_llm * (q**2) * d
    f_llm_perc_2 = 4 * l_llm * (q**2) * d
    assert f_llm_perc_2 / f_llm_perc_1 == 1.0

    # (c) N_v = 2304 fixo, Q: 64 -> 256 (fator 4x)
    n_fix = 2304
    q_a, q_b = 64, 256
    assert (4 * l_c * q_b * n_fix * d_c) / (4 * l_c * q_a * n_fix * d_c) == 4.0
    assert (q_b * kv_kib) / (q_a * kv_kib) == 4.0
    assert (4 * l_llm * (q_b**2) * d) / (4 * l_llm * (q_a**2) * d) == 16.0

    # (d) Cruzamento com PatchMerger 2x2: Q = N_v / 4
    assert n_fix // 4 == 576


def verify_ex_03() -> float:
    """Valida Exercicio 3 (interleaved cap02+cap06): KV cache em AnyRes 3x2 + 1 miniatura no Prisma-8B."""
    p, s = 14, 336
    kv_kib = 128
    r, c = 3, 2
    views = r * c + 1  # 7
    tile_patches = (s // p) ** 2  # 576
    n_v = views * tile_patches  # 4032
    assert views == 7 and tile_patches == 576 and n_v == 4032

    n_pm = n_v // 4  # 1008
    n_perc = 64
    assert n_pm == 1008

    kv_mlp_mib = (n_v * kv_kib) / 1024.0  # 504.0
    kv_pm_mib = (n_pm * kv_kib) / 1024.0  # 126.0
    kv_perc_mib = (n_perc * kv_kib) / 1024.0  # 8.0
    assert kv_mlp_mib == 504.0
    assert kv_pm_mib == 126.0
    assert kv_perc_mib == 8.0

    # (b) Concorrencia em 4096 MiB (4 GiB)
    budget_mib = 4096
    assert budget_mib // int(kv_mlp_mib) == 8
    assert budget_mib // int(kv_pm_mib) == 32
    assert budget_mib // int(kv_perc_mib) == 512

    # Traps
    trap_no_thumb = ((r * c) * tile_patches // 4) * kv_kib / 1024.0  # 108.0
    trap_no_merge = kv_mlp_mib  # 504.0
    trap_div2 = (n_v // 2) * kv_kib / 1024.0  # 252.0
    trap_no_kv_factor2 = kv_pm_mib / 2.0  # 63.0
    assert (trap_no_thumb, trap_no_merge, trap_div2, trap_no_kv_factor2) == (
        108.0,
        504.0,
        252.0,
        63.0,
    )
    _check_intervals_disjoint(
        "cap06-ex-03",
        kv_pm_mib,
        0.5,
        [
            (trap_no_thumb, 0.5),
            (trap_no_merge, 0.5),
            (trap_div2, 0.5),
            (trap_no_kv_factor2, 0.5),
        ],
    )
    return kv_pm_mib


def verify_ex_04() -> None:
    """Valida Exercicio 4 (claim_eval): nucleo de dimensao 3*d_v do average pooling 2x2."""
    d_v = 8
    # Matriz linear de media espacial M: R^{4*d_v} -> R^{d_v}
    I_d = np.eye(d_v, dtype=np.float64)
    M = 0.25 * np.hstack([I_d, I_d, I_d, I_d])  # shape (d_v, 4*d_v)
    rank_m = np.linalg.matrix_rank(M)
    nullity_m = 4 * d_v - rank_m
    assert rank_m == d_v
    assert nullity_m == 3 * d_v

    # Contraexemplo explicito: dois padroes xadrez antipodais com media nula
    u = np.ones(d_v, dtype=np.float64)
    x_a = np.concatenate([u, -u, -u, u])
    x_b = np.concatenate([-u, u, u, -u])
    assert np.allclose(M @ x_a, np.zeros(d_v), atol=1e-12)
    assert np.allclose(M @ x_b, np.zeros(d_v), atol=1e-12)
    # Na concatenacao do PatchMerger, sao antipodais com norma 2*||u||_2 > 0
    assert np.allclose(x_a, -x_b, atol=1e-12)
    assert abs(np.linalg.norm(x_a) - 2.0 * np.linalg.norm(u)) < 1e-12


def verify_ex_05() -> None:
    """Valida Exercicio 5 (interleaved cap01+cap02+cap06): PatchMergerMxM em 96x96 (P=16) para m=2 e m=3."""

    class PatchMergerMxM(nn.Module):
        def __init__(self, d_v: int, d: int, m: int) -> None:
            super().__init__()
            self.m = m
            self.norm = nn.LayerNorm(d_v)
            self.mlp = nn.Sequential(
                nn.Linear((m * m) * d_v, d),
                nn.GELU(),
                nn.Linear(d, d),
            )

        def forward(self, h_v: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
            m = self.m
            assert gh % m == 0 and gw % m == 0
            b, n_v, d_v = h_v.shape
            assert n_v == gh * gw
            x = self.norm(h_v).view(b, gh // m, m, gw // m, m, d_v)
            x = x.permute(0, 1, 3, 2, 4, 5).reshape(
                b, (gh // m) * (gw // m), (m * m) * d_v
            )
            return self.mlp(x)

    H, W, P, d_v, d = 96, 96, 16, 96, 128
    gh, gw = H // P, W // P
    n_v = gh * gw
    assert (gh, gw, n_v) == (6, 6, 36)
    assert H % (2 * P) == 0 and H % (3 * P) == 0

    h_v = torch.randn(2, n_v, d_v)

    pm2 = PatchMergerMxM(d_v=d_v, d=d, m=2)
    out2 = pm2(h_v, gh, gw)
    p2 = sum(p.numel() for p in pm2.parameters())
    assert out2.shape == (2, 9, d)
    assert p2 == patch_merger_params(d_v, d, m=2, d_mid=d) == 65_984
    assert (n_v // 9) ** 2 == 16

    pm3 = PatchMergerMxM(d_v=d_v, d=d, m=3)
    out3 = pm3(h_v, gh, gw)
    p3 = sum(p.numel() for p in pm3.parameters())
    assert out3.shape == (2, 4, d)
    assert p3 == patch_merger_params(d_v, d, m=3, d_mid=d) == 127_424
    assert (n_v // 4) ** 2 == 81
    assert abs((p3 / p2) - 1.9311348205625606) < 1e-9


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap06.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
                tol = max(1e-9, float(item.get("tol_abs") or 0.0) * 0.1)
                assert abs(got - expected) <= tol, f"{bid}: expected {expected}, got {got}"
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_section_1_mlp()
    verify_section_2_patchmerger()
    verify_section_3_perceiver_qformer_table()
    verify_worked_example()
    verify_codewalk_logic()
    ex01_val = verify_ex_01()
    verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    validate_env_numeric_checks(
        {
            "cap06-ex-01": ex01_val,
            "cap06-ex-03": ex03_val,
        }
    )
    print("cap06_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
