from __future__ import annotations

import json
import math
import os
from typing import Any

import torch
import torch.nn.functional as F


# ============================================================================
# 1. Pipeline do codewalk (filtragem, deduplicacao cosseno e empacotamento)
# ============================================================================

def filter_pool(
    heights: torch.Tensor,
    widths: torch.Tensor,
    clip_scores: torch.Tensor,
    min_side: int = 224,
    max_ar: float = 3.0,
    keep_q: float = 0.5,
) -> torch.Tensor:
    """Filtra por resolucao minima, razao de aspecto e quantil superior de CLIP-score."""
    h, w = heights.float(), widths.float()
    ar = torch.maximum(h / w, w / h)
    valid = (torch.minimum(h, w) >= min_side) & (ar <= max_ar)
    valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return valid_idx
    thr = torch.quantile(clip_scores[valid_idx], 1.0 - keep_q)
    passed = valid_idx[clip_scores[valid_idx] >= thr]
    order = torch.argsort(clip_scores[passed], descending=True)
    return passed[order]


def cosine_dedup(
    embs: torch.Tensor, order: torch.Tensor, tau_dup: float = 0.92
) -> list[int]:
    """Deduplicacao gulosa por similaridade cosseno mantendo o maior CLIP-score."""
    e = F.normalize(embs.float(), dim=-1)
    kept: list[int] = []
    for idx in order.tolist():
        if not kept or float((e[kept] @ e[idx]).max().item()) < tau_dup:
            kept.append(idx)
    return kept


def pack_interleaved_doc(
    n_images: int,
    text_chunks: list[list[int]],
    nv_tok: int = 4,
    img_id: int = -1,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Empacota documento intercalado mascarando a perda em todos os tokens visuais."""
    assert len(text_chunks) == n_images + 1
    ids: list[int] = []
    labels: list[int] = []
    is_vis: list[bool] = []
    for i, chunk in enumerate(text_chunks):
        ids.extend(chunk)
        labels.extend(chunk)
        is_vis.extend([False] * len(chunk))
        if i < n_images:
            ids.extend([img_id] * nv_tok)
            labels.extend([ignore_index] * nv_tok)
            is_vis.extend([True] * nv_tok)
    return (
        torch.tensor(ids, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(is_vis, dtype=torch.bool),
    )


# ============================================================================
# 2. Funcoes analiticas de curadoria, entropia e orcamento de tokens
# ============================================================================

def normalized_entropy(probs: list[float]) -> float:
    """Entropia de Shannon normalizada em [0, 1] para C categorias."""
    total = sum(probs)
    assert math.isclose(total, 1.0, abs_tol=1e-9), f"Soma das proporcoes != 1: {total}"
    c = len(probs)
    h = -sum(p * math.log2(p) for p in probs if p > 0.0)
    return h / math.log2(c)


def supervised_fraction(alpha_txt: float, gamma: float) -> float:
    """Proposicao 8.1: fracao efetiva de tokens supervisionados sob mistura."""
    return alpha_txt + (1.0 - alpha_txt) / (1.0 + gamma)


# ============================================================================
# 3. Verificacoes de formulas, proposicao, checkpoints e worked example
# ============================================================================

def verify_formulas_and_checkpoints() -> None:
    """Valida Equacoes (8.1)-(8.3), Proposicao 8.1 e checkpoints do texto."""
    # Eq. (8.3) exemplo de pares curtos: N_v'=144, T_txt=16 => rho_sup = 10%
    rho_short = 16.0 / (144.0 + 16.0)
    assert math.isclose(rho_short, 0.10, abs_tol=1e-12)

    # Proposicao 8.1: checagem algebrica contra contagem explicita de tokens
    for alpha_txt in [0.0, 0.25, 0.50, 1.0]:
        for gamma in [0.5, 1.5, 4.0, 9.0]:
            d_tot = 100.0
            d_puro = alpha_txt * d_tot
            d_mm = (1.0 - alpha_txt) * d_tot
            d_txt_mm = d_mm / (1.0 + gamma)
            d_vis_mm = d_mm * gamma / (1.0 + gamma)
            if d_txt_mm > 0.0:
                assert math.isclose(d_vis_mm / d_txt_mm, gamma, rel_tol=1e-12)
            rho_direct = (d_puro + d_txt_mm) / d_tot
            rho_formula = supervised_fraction(alpha_txt, gamma)
            assert math.isclose(rho_direct, rho_formula, abs_tol=1e-12)

    # Checkpoint 2: N_v'=144, T_txt=36 (gamma=4), sem texto puro vs alpha_txt=0.25
    assert math.isclose(supervised_fraction(0.0, 4.0), 0.20, abs_tol=1e-12)
    assert math.isclose(supervised_fraction(0.25, 4.0), 0.40, abs_tol=1e-12)

    # Entropia nos extremos: uniforme = 1.0, degenerada = 0.0
    assert math.isclose(normalized_entropy([0.25, 0.25, 0.25, 0.25]), 1.0, abs_tol=1e-12)
    assert math.isclose(normalized_entropy([1.0, 0.0, 0.0, 0.0]), 0.0, abs_tol=1e-12)


def verify_chart_supervisao() -> None:
    """Valida todos os pontos do grafico cap08-chart-supervisao-gamma."""
    gammas = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    expected_series = {
        0.00: [66.67, 50.0, 33.33, 20.0, 14.29, 11.11, 9.09],
        0.25: [75.0, 62.5, 50.0, 40.0, 35.71, 33.33, 31.82],
        0.50: [83.33, 75.0, 66.67, 60.0, 57.14, 55.56, 54.55],
    }
    for alpha_txt, vals in expected_series.items():
        for g, expected_pct in zip(gammas, vals):
            calc_pct = supervised_fraction(alpha_txt, g) * 100.0
            assert math.isclose(calc_pct, expected_pct, abs_tol=0.01), (
                f"Divergencia no grafico (alpha={alpha_txt}, gamma={g}): "
                f"{calc_pct:.4f} vs {expected_pct}"
            )


def verify_worked_example() -> None:
    """Valida cap08-we-funil-prisma8b: funil 100M -> 18M e orcamento de 16,524B tokens."""
    n0 = 100e6
    r_res, r_seg, r_clip, r_dup = 0.80, 0.75, 0.50, 0.60
    r_ef = r_res * r_seg * r_clip * r_dup
    assert math.isclose(r_ef, 0.18, abs_tol=1e-12)

    n1 = n0 * r_ef
    assert math.isclose(n1, 18e6, abs_tol=1e-6)

    # (1) Pares web filtrados: 18M, k=1, N_v'=144, T_txt=24
    d_vis_1 = n1 * 1 * 144
    d_txt_1 = n1 * 24
    # (2) Documentos intercalados (OBELICS): 6M, k=3, N_v'=144, T_txt=368
    d_vis_2 = 6e6 * 3 * 144
    d_txt_2 = 6e6 * 368
    # (3) OCR / documentos / graficos: 4M, k=1, N_v'=576, T_txt=224
    d_vis_3 = 4e6 * 1 * 576
    d_txt_3 = 4e6 * 224
    # (4) Recaptioning denso: 5M, k=1, N_v'=144, T_txt=156
    d_vis_4 = 5e6 * 1 * 144
    d_txt_4 = 5e6 * 156
    # (5) Texto puro: 4,000B tokens textuais
    d_vis_5 = 0.0
    d_txt_5 = 4.0e9

    assert math.isclose(d_vis_1 / 1e9, 2.592, abs_tol=1e-9)
    assert math.isclose(d_txt_1 / 1e9, 0.432, abs_tol=1e-9)
    assert math.isclose(d_vis_2 / 1e9, 2.592, abs_tol=1e-9)
    assert math.isclose(d_txt_2 / 1e9, 2.208, abs_tol=1e-9)
    assert math.isclose(d_vis_3 / 1e9, 2.304, abs_tol=1e-9)
    assert math.isclose(d_txt_3 / 1e9, 0.896, abs_tol=1e-9)
    assert math.isclose(d_vis_4 / 1e9, 0.720, abs_tol=1e-9)
    assert math.isclose(d_txt_4 / 1e9, 0.780, abs_tol=1e-9)

    d_vis = d_vis_1 + d_vis_2 + d_vis_3 + d_vis_4 + d_vis_5
    d_txt = d_txt_1 + d_txt_2 + d_txt_3 + d_txt_4 + d_txt_5
    d_tot = d_vis + d_txt

    assert math.isclose(d_vis / 1e9, 8.208, abs_tol=1e-9)
    assert math.isclose(d_txt / 1e9, 8.316, abs_tol=1e-9)
    assert math.isclose(d_tot / 1e9, 16.524, abs_tol=1e-9)

    rho_sup = d_txt / d_tot
    assert math.isclose(rho_sup * 100.0, 50.326797, abs_tol=1e-4)

    # Sem texto puro (apenas categorias 1-4)
    d_txt_mm = d_txt_1 + d_txt_2 + d_txt_3 + d_txt_4
    d_tot_mm = d_vis + d_txt_mm
    assert math.isclose(d_txt_mm / 1e9, 4.316, abs_tol=1e-9)
    assert math.isclose(d_tot_mm / 1e9, 12.524, abs_tol=1e-9)
    assert math.isclose((d_txt_mm / d_tot_mm) * 100.0, 34.461833, abs_tol=1e-4)

    # Entropia normalizada das 5 fatias de tokens
    shares = [
        (d_vis_1 + d_txt_1) / d_tot,
        (d_vis_2 + d_txt_2) / d_tot,
        (d_vis_3 + d_txt_3) / d_tot,
        (d_vis_4 + d_txt_4) / d_tot,
        d_txt_5 / d_tot,
    ]
    h_norm = normalized_entropy(shares)
    assert math.isclose(h_norm, 0.962446, abs_tol=1e-4)


def verify_codewalk_pipeline() -> None:
    """Executa e audita o pipeline completo do codewalk."""
    torch.manual_seed(8)
    heights = torch.tensor([512, 384, 128, 400, 600, 512, 300, 256, 800, 448, 320, 480])
    widths = torch.tensor([512, 384, 128, 1600, 600, 512, 300, 256, 800, 448, 320, 480])
    scores = torch.tensor([0.36, 0.34, 0.40, 0.39, 0.33, 0.31, 0.29, 0.24, 0.22, 0.19, 0.15, 0.12])

    # 12 candidatos: idx 2 falha em min_side (128 < 224), idx 3 falha em max_ar (4.0 > 3.0)
    # Restam 10 validos; top 50% (quantil 0.5) retem exatamente 5 candidatos: [0, 1, 4, 5, 6]
    embs = F.normalize(torch.randn(12, 16), dim=-1)
    # Forcar idx 1 e idx 5 como quase-duplicatas de idx 0 (cosseno > 0.96)
    embs[1] = F.normalize(embs[0] + 0.05 * embs[1], dim=-1)
    embs[5] = F.normalize(embs[0] + 0.04 * embs[5], dim=-1)

    order = filter_pool(heights, widths, scores, min_side=224, max_ar=3.0, keep_q=0.5)
    assert order.tolist() == [0, 1, 4, 5, 6]
    assert float((embs[0] @ embs[1]).item()) > 0.95
    assert float((embs[0] @ embs[5]).item()) > 0.95

    kept = cosine_dedup(embs, order, tau_dup=0.92)
    assert kept == [0, 4, 6]

    ids, labels, is_vis = pack_interleaved_doc(
        n_images=2,
        text_chunks=[[11, 22, 33], [44, 55, 66, 77], [88, 99, 100]],
        nv_tok=4,
    )
    assert ids.shape == (18,) and labels.shape == (18,) and is_vis.shape == (18,)
    assert int(is_vis.sum().item()) == 8
    assert int((labels != -100).sum().item()) == 10
    assert (labels[is_vis] == -100).all()
    assert (labels[~is_vis] == ids[~is_vis]).all()
    rho = float((labels != -100).sum().item()) / float(ids.numel())
    assert math.isclose(rho * 100.0, 55.5556, abs_tol=1e-3)


# ============================================================================
# 4. Verificacoes dos 5 exercicios Paper-First
# ============================================================================

def verify_ex_01() -> float:
    """Valida cap08-ex-01: funil 250M x 0.72 x 0.80 x 0.40 x 0.65 = 37,44M."""
    n0 = 250.0  # milhoes
    r_res, r_seg, r_clip, r_dup = 0.72, 0.80, 0.40, 0.65
    r_ef = r_res * r_seg * r_clip * r_dup
    assert math.isclose(r_ef, 0.14976, abs_tol=1e-12)
    n_final = n0 * r_ef
    assert math.isclose(n_final, 37.44, abs_tol=1e-9)

    # Traps verificados
    trap_mean = n0 * ((r_res + r_seg + r_clip + r_dup) / 4.0)
    trap_no_dup = n0 * r_res * r_seg * r_clip
    trap_inv_clip = n0 * r_res * r_seg * (1.0 - r_clip) * r_dup
    trap_only_last2 = n0 * r_clip * r_dup
    assert math.isclose(trap_mean, 160.625, abs_tol=1e-6)
    assert math.isclose(trap_no_dup, 57.60, abs_tol=1e-6)
    assert math.isclose(trap_inv_clip, 56.16, abs_tol=1e-6)
    assert math.isclose(trap_only_last2, 65.00, abs_tol=1e-6)
    return n_final


def verify_ex_02() -> float:
    """Valida cap08-ex-02: AnyRes 2x2+1 (5 tiles x 144) + texto puro => 52,00%."""
    n_docs = 2.0e6
    tiles = 2 * 2 + 1
    nv_per_tile = 144
    nv_doc = tiles * nv_per_tile
    assert nv_doc == 720

    d_vis = n_docs * nv_doc
    d_txt_doc = n_docs * 180
    d_puro = 1.20e9
    d_txt = d_txt_doc + d_puro
    d_tot = d_vis + d_txt

    assert math.isclose(d_vis / 1e9, 1.44, abs_tol=1e-12)
    assert math.isclose(d_txt_doc / 1e9, 0.36, abs_tol=1e-12)
    assert math.isclose(d_txt / 1e9, 1.56, abs_tol=1e-12)
    assert math.isclose(d_tot / 1e9, 3.00, abs_tol=1e-12)

    rho_pct = (d_txt / d_tot) * 100.0
    assert math.isclose(rho_pct, 52.00, abs_tol=1e-9)

    # Traps verificados
    d_vis_no_thumb = n_docs * (4 * nv_per_tile)
    trap_no_thumb = (d_txt / (d_vis_no_thumb + d_txt)) * 100.0
    trap_no_pure = (d_txt_doc / (d_vis + d_txt_doc)) * 100.0
    trap_vis_frac = (d_vis / d_tot) * 100.0
    d_vis_no_merge = n_docs * (5 * 576)
    trap_no_merge = (d_txt / (d_vis_no_merge + d_txt)) * 100.0

    assert math.isclose(trap_no_thumb, 57.5221, abs_tol=1e-3)
    assert math.isclose(trap_no_pure, 20.00, abs_tol=1e-6)
    assert math.isclose(trap_vis_frac, 48.00, abs_tol=1e-6)
    assert math.isclose(trap_no_merge, 21.3115, abs_tol=1e-3)
    return rho_pct


def verify_ex_03() -> None:
    """Valida cap08-ex-03: dois bugs de curadoria (quantil global e dedup sem norma)."""
    web_scores = torch.tensor([0.36, 0.34, 0.32, 0.30])
    ocr_scores = torch.tensor([0.20, 0.18, 0.16, 0.14])
    all_scores = torch.cat([web_scores, ocr_scores])
    thr_global = torch.quantile(all_scores, 0.5)
    assert int((ocr_scores >= thr_global).sum().item()) == 0
    assert int((web_scores >= torch.quantile(web_scores, 0.5)).sum().item()) == 2
    assert int((ocr_scores >= torch.quantile(ocr_scores, 0.5)).sum().item()) == 2

    v1 = 1.5 * torch.tensor([1.0, 0.0])
    v2 = 1.5 * torch.tensor([math.sqrt(0.5), math.sqrt(0.5)])
    assert math.isclose(float((v1 @ v2).item()), 2.25 * math.sqrt(0.5), abs_tol=1e-5)
    assert float((v1 @ v2).item()) > 0.92
    assert math.isclose(
        float((F.normalize(v1, dim=0) @ F.normalize(v2, dim=0)).item()),
        math.sqrt(0.5),
        abs_tol=1e-6,
    )

    u1 = 0.8 * torch.tensor([0.0, 1.0])
    u2 = u1.clone()
    assert math.isclose(float((u1 @ u2).item()), 0.64, abs_tol=1e-6)
    assert math.isclose(
        float((F.normalize(u1, dim=0) @ F.normalize(u2, dim=0)).item()),
        1.0,
        abs_tol=1e-6,
    )


def verify_ex_04() -> None:
    """Valida cap08-ex-04: repeticao de epocas sob descarte 95% vs 70% em pool fixo."""
    pool = 1.28e9
    budget_seen = 1.28e9  # 1x tamanho do pool (DataComp medium/large compute budget)
    kept_70 = pool * 0.30
    kept_95 = pool * 0.05
    epochs_70 = budget_seen / kept_70
    epochs_95 = budget_seen / kept_95
    assert math.isclose(epochs_70, 10.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(epochs_95, 20.0, rel_tol=1e-12)
    assert math.isclose(epochs_95 / epochs_70, 6.0, rel_tol=1e-12)


def verify_ex_05() -> None:
    """Valida cap08-ex-05: cadeia de variacao (entropia, Proposicao 8.1 e orcamento 20B)."""
    # (a) Entropia normalizada C=4: uniforme (1.0) vs concentrada (0.79, 0.15, 0.04, 0.02)
    h_unif = normalized_entropy([0.25, 0.25, 0.25, 0.25])
    h_skew = normalized_entropy([0.79, 0.15, 0.04, 0.02])
    assert math.isclose(h_unif, 1.0, abs_tol=1e-12)
    assert math.isclose(h_skew, 0.488918, abs_tol=1e-4)

    # (b) alpha_txt minimo para rho_sup >= 0.50:
    # rho_sup = alpha + (1 - alpha)/(1 + gamma) >= 0.50
    # => alpha * (gamma / (1 + gamma)) >= 0.50 - 1/(1 + gamma) = (gamma - 1)/(2*(1 + gamma))
    # => alpha >= (gamma - 1) / (2 * gamma)
    for gamma, expected_alpha in [(4.0, 0.375), (1.5, 1.0 / 6.0)]:
        alpha_min = (gamma - 1.0) / (2.0 * gamma)
        assert math.isclose(alpha_min, expected_alpha, abs_tol=1e-12)
        assert math.isclose(supervised_fraction(alpha_min, gamma), 0.50, abs_tol=1e-12)

    # (c) Orcamento fixo D_tot = 20B tokens:
    # Cenario A: pares alt-text (gamma=6, alpha_txt=0)
    # Cenario B: balanceado (gamma=1.5, alpha_txt=0.25)
    # Cenario C: excesso texto puro (gamma=1.5, alpha_txt=0.90)
    d_tot = 20.0  # bilhoes
    rho_a = supervised_fraction(0.0, 6.0)
    rho_b = supervised_fraction(0.25, 1.5)
    rho_c = supervised_fraction(0.90, 1.5)
    d_sup_a = d_tot * rho_a
    d_sup_b = d_tot * rho_b
    d_vis_b = d_tot * (1.0 - rho_b)
    d_vis_c = d_tot * (1.0 - rho_c)
    assert math.isclose(rho_a * 100.0, 14.2857, abs_tol=1e-3)
    assert math.isclose(d_sup_a, 20.0 / 7.0, abs_tol=1e-9)  # 2.857B
    assert math.isclose(rho_b * 100.0, 55.0, abs_tol=1e-9)
    assert math.isclose(d_sup_b, 11.0, abs_tol=1e-9)
    assert math.isclose(d_sup_b / d_sup_a, 3.85, abs_tol=1e-9)
    assert math.isclose(d_vis_b, 9.0, abs_tol=1e-9)
    assert math.isclose(rho_c * 100.0, 94.0, abs_tol=1e-9)
    assert math.isclose(d_vis_c, 1.2, abs_tol=1e-9)


# ============================================================================
# 5. Validacao estrita de ESTANTE_NUMERIC_CHECKS_JSON
# ============================================================================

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
    verify_formulas_and_checkpoints()
    verify_chart_supervisao()
    verify_worked_example()
    verify_codewalk_pipeline()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    local_checks = [
        {
            "blockId": "cap08-ex-01",
            "expected": 37.44,
            "tol_abs": 0.05,
            "traps": [
                {"value": 160.63, "tol_abs": 0.05},
                {"value": 57.60, "tol_abs": 0.05},
                {"value": 56.16, "tol_abs": 0.05},
                {"value": 65.00, "tol_abs": 0.05},
            ],
        },
        {
            "blockId": "cap08-ex-02",
            "expected": 52.00,
            "tol_abs": 0.05,
            "traps": [
                {"value": 57.52, "tol_abs": 0.05},
                {"value": 20.00, "tol_abs": 0.05},
                {"value": 48.00, "tol_abs": 0.05},
                {"value": 21.31, "tol_abs": 0.05},
            ],
        },
    ]
    computed = {
        "cap08-ex-01": ex01_val,
        "cap08-ex-02": ex02_val,
    }
    if not os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON"):
        os.environ["ESTANTE_NUMERIC_CHECKS_JSON"] = json.dumps(local_checks)
    validate_env_numeric_checks(computed)
    print("cap08_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
