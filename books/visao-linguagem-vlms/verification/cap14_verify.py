from __future__ import annotations

import json
import math
import os
import torch


def quantize_box(
    boxes: torch.Tensor, width: float, height: float, q: int = 1000
) -> torch.Tensor:
    scale = torch.tensor([width, height, width, height], dtype=boxes.dtype)
    return torch.floor((boxes / scale) * q).clamp(0, q - 1).to(torch.long)


def dequantize_box(
    tokens: torch.Tensor, width: float, height: float, q: int = 1000
) -> torch.Tensor:
    scale = torch.tensor([width, height, width, height], dtype=torch.float64)
    return ((tokens.to(torch.float64) + 0.5) / q) * scale


def compute_iou_giou(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    ix1, iy1 = torch.maximum(a[:, 0], b[:, 0]), torch.maximum(a[:, 1], b[:, 1])
    ix2, iy2 = torch.minimum(a[:, 2], b[:, 2]), torch.minimum(a[:, 3], b[:, 3])
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0.0) * (a[:, 3] - a[:, 1]).clamp(min=0.0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0.0) * (b[:, 3] - b[:, 1]).clamp(min=0.0)
    union = (area_a + area_b - inter).clamp(min=1e-12)
    iou = inter / union
    cx1, cy1 = torch.minimum(a[:, 0], b[:, 0]), torch.minimum(a[:, 1], b[:, 1])
    cx2, cy2 = torch.maximum(a[:, 2], b[:, 2]), torch.maximum(a[:, 3], b[:, 3])
    area_c = ((cx2 - cx1).clamp(min=0.0) * (cy2 - cy1).clamp(min=0.0)).clamp(min=1e-12)
    giou = iou - (area_c - union) / area_c
    return iou, giou


def anls_score(pred: str, target: str, threshold: float = 0.5) -> float:
    p, t = " ".join(pred.lower().split()), " ".join(target.lower().split())
    n, m = len(p), len(t)
    if max(n, m) == 0:
        return 1.0
    prev = list(range(m + 1))
    for i, ch_p in enumerate(p, start=1):
        curr = [i] + [0] * m
        for j, ch_t in enumerate(t, start=1):
            cost = 0 if ch_p == ch_t else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    nl = prev[m] / max(n, m)
    return 0.0 if nl >= threshold else 1.0 - nl


def x_height_px(
    font_pt: float,
    dpi: float,
    h_orig: float,
    h_eff: float,
    rho_x: float = 0.5,
) -> float:
    h_orig_x = rho_x * (font_pt * dpi / 72.0)
    return h_orig_x * (h_eff / h_orig)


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


def verify_section_1_quantization() -> None:
    """Valida Eq. (14.1), extremos em W=1000, Proposicao 14.1 e invariancia a escala."""
    W, H, Q = 1000.0, 1400.0, 1000
    extremes = torch.tensor([[0.0, 0.0, 1000.0, 1400.0]], dtype=torch.float64)
    toks = quantize_box(extremes, W, H, Q)
    assert toks.tolist() == [[0, 0, 999, 999]]
    rec = dequantize_box(toks, W, H, Q)
    assert abs(float(rec[0, 0]) - 0.5) < 1e-12
    assert abs(float(rec[0, 2]) - 999.5) < 1e-12
    assert abs(float(rec[0, 1]) - 0.7) < 1e-12
    assert abs(float(rec[0, 3]) - 1399.3) < 1e-12

    # Teste exaustivo de cota de erro e invariancia a escala anisotropica
    g = torch.Generator().manual_seed(14)
    xs = torch.rand((256, 2), generator=g, dtype=torch.float64) * W
    ys = torch.rand((256, 2), generator=g, dtype=torch.float64) * H
    boxes = torch.stack(
        [
            torch.minimum(xs[:, 0], xs[:, 1]),
            torch.minimum(ys[:, 0], ys[:, 1]),
            torch.maximum(xs[:, 0], xs[:, 1]),
            torch.maximum(ys[:, 0], ys[:, 1]),
        ],
        dim=1,
    )
    q_orig = quantize_box(boxes, W, H, Q)
    rec_boxes = dequantize_box(q_orig, W, H, Q)
    err = (rec_boxes - boxes).abs()
    assert (err[:, [0, 2]] <= W / (2 * Q) + 1e-12).all()
    assert (err[:, [1, 3]] <= H / (2 * Q) + 1e-12).all()

    ax, ay = 2.5, 1.75
    scaled = boxes * torch.tensor([ax, ay, ax, ay], dtype=torch.float64)
    q_scaled = quantize_box(scaled, W * ax, H * ay, Q)
    assert torch.equal(q_orig, q_scaled)


def verify_section_2_iou_giou_and_chk1() -> None:
    """Valida Eq. (14.2), Eq. (14.3) e Checkpoint 1 (caixas adjacentes vs separadas)."""
    a1 = torch.tensor([[0.0, 0.0, 100.0, 100.0]], dtype=torch.float64)
    b1 = torch.tensor([[100.0, 0.0, 200.0, 100.0]], dtype=torch.float64)
    iou1, giou1 = compute_iou_giou(a1, b1)
    assert abs(float(iou1[0]) - 0.0) < 1e-12
    assert abs(float(giou1[0]) - 0.0) < 1e-12

    b2 = torch.tensor([[300.0, 0.0, 400.0, 100.0]], dtype=torch.float64)
    iou2, giou2 = compute_iou_giou(a1, b2)
    assert abs(float(iou2[0]) - 0.0) < 1e-12
    assert abs(float(giou2[0]) - (-0.5)) < 1e-12

    # Sobreposicao perfeita: IoU = GIoU = 1
    iou_eq, giou_eq = compute_iou_giou(a1, a1)
    assert abs(float(iou_eq[0]) - 1.0) < 1e-12
    assert abs(float(giou_eq[0]) - 1.0) < 1e-12

    # Monotonicidade ao afastar caixas disjuntas rumo a -1
    b_far = torch.tensor([[100000.0, 0.0, 100100.0, 100.0]], dtype=torch.float64)
    iou_far, giou_far = compute_iou_giou(a1, b_far)
    assert float(iou_far[0]) == 0.0
    assert -1.0 < float(giou_far[0]) < -0.99


def verify_section_3_ocr_table_anls_and_chk2() -> None:
    """Valida Eq. (14.4), Tabela cap14-tab-regimes-ocr, Eq. (14.5) e Checkpoint 2."""
    H_orig = 3508.0
    dpi = 300.0
    P = 14

    # 10 pt original e 7 pt em 336x336
    hx_10_orig = 0.5 * (10.0 * dpi / 72.0)
    assert abs(hx_10_orig - 20.8333333333) < 1e-6
    assert abs(x_height_px(10.0, dpi, H_orig, 224.0) - 1.33029266) < 1e-4
    assert abs(x_height_px(10.0, dpi, H_orig, 336.0) - 1.99543900) < 1e-4
    assert abs(x_height_px(7.0, dpi, H_orig, 336.0) - 1.39680730) < 1e-4

    # 12 pt original
    hx_12_orig = 0.5 * (12.0 * dpi / 72.0)
    assert abs(hx_12_orig - 25.0) < 1e-12

    # Series do grafico cap14-chart-xheight-ocr (H_ef = 224..1428, fontes 8/10/12 pt)
    chart_heights = [224.0, 336.0, 672.0, 1008.0, 1428.0]
    chart_expected = {
        12.0: [1.60, 2.39, 4.79, 7.18, 10.18],
        10.0: [1.33, 2.00, 3.99, 5.99, 8.48],
        8.0: [1.06, 1.60, 3.19, 4.79, 6.78],
    }
    for pt, vals in chart_expected.items():
        for h_eff, exp_val in zip(chart_heights, vals):
            got = round(x_height_px(pt, dpi, H_orig, h_eff), 2)
            assert abs(got - exp_val) < 1e-9, f"chart {pt}pt @ {h_eff}: {got} != {exp_val}"

    # Tabela cap14-tab-regimes-ocr: (H_eff, hx_10, hx_12, N_v_prime)
    regimes = [
        (224.0, 1.33, 1.60, ((224 // P) ** 2) // 4, 64),
        (336.0, 2.00, 2.39, ((336 // P) ** 2) // 4, 144),
        (1008.0, 5.99, 7.18, ((2 * 3 + 1) * (336 // P) ** 2) // 4, 1008),
        (1428.0, 8.48, 10.18, ((1036 // P) * (1428 // P)) // 4, 1887),
    ]
    for h_eff, exp_10, exp_12, n_v_prime, exp_nv in regimes:
        assert abs(round(x_height_px(10.0, dpi, H_orig, h_eff), 2) - exp_10) < 1e-9
        assert abs(round(x_height_px(12.0, dpi, H_orig, h_eff), 2) - exp_12) < 1e-9
        assert n_v_prime == exp_nv

    # Razao 1036x1428 vs 336x336
    assert abs((1428.0 / 336.0) - 4.25) < 1e-12
    assert (1036 // P) * (1428 // P) == 7548

    # Exemplos de ANLS na prosa e Pitfall
    assert abs(anls_score("1246,80", "1245,80") - (6.0 / 7.0)) < 1e-12
    assert abs(anls_score("9245,80", "1245,80") - (6.0 / 7.0)) < 1e-12
    assert anls_score("43", "42") == 0.0

    # Checkpoint 2 ("2026" -> "2025" e "2015")
    assert abs(anls_score("2025", "2026") - 0.75) < 1e-12
    assert anls_score("2015", "2026") == 0.0


def verify_worked_example() -> None:
    """Valida 100% do Exemplo 14.1 (cap14-we-grounding-ocr)."""
    W, H, Q = 1000.0, 1400.0, 1000
    assert abs(W / (2 * Q) - 0.50) < 1e-12
    assert abs(H / (2 * Q) - 0.70) < 1e-12

    box_a = torch.tensor([[650.0, 1140.0, 910.0, 1220.0]], dtype=torch.float64)
    box_b = torch.tensor([[620.0, 1120.0, 860.0, 1200.0]], dtype=torch.float64)

    # Passo 1: quantizacao e dequantizacao de B
    toks_b = quantize_box(box_b, W, H, Q)
    assert toks_b.tolist() == [[620, 800, 860, 857]]
    rec_b = dequantize_box(toks_b, W, H, Q)
    assert torch.allclose(
        rec_b,
        torch.tensor([[620.5, 1120.7, 860.5, 1200.5]], dtype=torch.float64),
        atol=1e-12,
    )
    assert abs(1200.5 - 1200.0) <= 0.70

    # Passo 2: IoU e GIoU exatos
    iou, giou = compute_iou_giou(box_a, box_b)
    assert abs(float(iou[0]) - (63.0 / 137.0)) < 1e-12
    assert abs(round(float(iou[0]), 4) - 0.4599) < 1e-12
    assert abs(float(giou[0]) - (8039.0 / 19865.0)) < 1e-12
    assert abs(round(float(giou[0]), 4) - 0.4047) < 1e-12

    # Passos 3 e 4: x-height (12 pt, A4 300 DPI) e tokens Prisma-8B (P=14, 2x2)
    hx_orig = 0.5 * (12.0 * 300.0 / 72.0)
    assert abs(hx_orig - 25.0) < 1e-12
    assert abs(round(x_height_px(12.0, 300.0, 3508.0, 336.0), 2) - 2.39) < 1e-9
    assert abs(round(x_height_px(12.0, 300.0, 3508.0, 1008.0), 2) - 7.18) < 1e-9
    assert abs(round(x_height_px(12.0, 300.0, 3508.0, 1428.0), 2) - 10.18) < 1e-9

    nv_336 = ((336 // 14) ** 2) // 4
    nv_anyres = ((2 * 3 + 1) * (336 // 14) ** 2) // 4
    nv_native = ((1036 // 14) * (1428 // 14)) // 4
    assert nv_336 == 144
    assert nv_anyres == 1008
    assert nv_native == 1887


def verify_codewalk_logic() -> None:
    """Valida exatamente o bloco executavel cap14-code-grounding-anls."""
    W, H, Q = 1000.0, 1400.0, 1000
    box_a = torch.tensor(
        [[650.0, 1140.0, 910.0, 1220.0], [200.0, 300.0, 360.0, 400.0]],
        dtype=torch.float64,
    )
    box_b = torch.tensor(
        [[620.0, 1120.0, 860.0, 1200.0], [520.0, 300.0, 680.0, 400.0]],
        dtype=torch.float64,
    )
    toks = quantize_box(box_b, W, H, Q)
    rec = dequantize_box(toks, W, H, Q)
    err = (rec - box_b).abs()
    assert (err[:, [0, 2]] <= W / (2 * Q) + 1e-12).all()
    assert (err[:, [1, 3]] <= H / (2 * Q) + 1e-12).all()
    assert torch.equal(toks, quantize_box(box_b * 2.5, W * 2.5, H * 2.5, Q))

    iou, giou = compute_iou_giou(box_a, box_b)
    assert (giou <= iou + 1e-12).all()
    assert abs(float(iou[0]) - (63.0 / 137.0)) < 1e-12
    assert abs(float(giou[0]) - (8039.0 / 19865.0)) < 1e-12
    assert abs(float(iou[1]) - 0.0) < 1e-12
    assert abs(float(giou[1]) - (-1.0 / 3.0)) < 1e-12


def verify_ex_01() -> float:
    """Valida Exercicio 1 (4K quantizacao + GIoU disjunto + numeric_check)."""
    dx_max = 3840.0 / (2.0 * 1000.0)
    dy_max = 2160.0 / (2.0 * 1000.0)
    assert abs(dx_max - 1.92) < 1e-12
    assert abs(dy_max - 1.08) < 1e-12

    a = torch.tensor([[200.0, 300.0, 360.0, 400.0]], dtype=torch.float64)
    b = torch.tensor([[520.0, 300.0, 680.0, 400.0]], dtype=torch.float64)
    iou, giou = compute_iou_giou(a, b)
    assert float(iou[0]) == 0.0
    giou_val = float(giou[0])
    assert abs(giou_val - (-1.0 / 3.0)) < 1e-12

    expected = -0.3333
    assert abs(giou_val - expected) < 0.002
    _check_intervals_disjoint(
        "cap14-ex-01",
        expected,
        0.002,
        [(0.3333, 0.002), (-0.6667, 0.002), (0.0, 0.002)],
    )
    return giou_val


def verify_ex_02() -> None:
    """Valida Exercicio 2 (cadeia de variacao ANLS)."""
    assert abs(anls_score("NF-2026-088", "NF-2026-089") - (10.0 / 11.0)) < 1e-12
    assert anls_score("93", "98") == 0.0
    s1 = anls_score("1450,0", "1.450,00")
    s2 = anls_score("1450,0", "1450,00")
    assert abs(s1 - 0.75) < 1e-12
    assert abs(s2 - (6.0 / 7.0)) < 1e-12
    assert abs(max(s1, s2) - (6.0 / 7.0)) < 1e-12

    # Comprimento minimo para 2 substituicoes terem s_ANLS > 0
    assert anls_score("abcd", "abxx") == 0.0
    assert abs(anls_score("abcde", "abcxx") - 0.6) < 1e-12


def verify_ex_03() -> None:
    """Valida Exercicio 3 (claim_eval: GIoU = IoU e escala anisotropica)."""
    # (a) Contraexemplo de caixa contida: A != B, mas GIoU == IoU == 0.25
    a_in = torch.tensor([[10.0, 10.0, 30.0, 30.0]], dtype=torch.float64)
    b_out = torch.tensor([[0.0, 0.0, 40.0, 40.0]], dtype=torch.float64)
    iou_in, giou_in = compute_iou_giou(a_in, b_out)
    assert abs(float(iou_in[0]) - 0.25) < 1e-12
    assert abs(float(giou_in[0]) - float(iou_in[0])) < 1e-12

    # (b) Invariancia anisotropica (2x, 3x) para tokens, IoU e GIoU
    W, H, Q = 1000.0, 1400.0, 1000
    a = torch.tensor([[650.0, 1140.0, 910.0, 1220.0]], dtype=torch.float64)
    b = torch.tensor([[620.0, 1120.0, 860.0, 1200.0]], dtype=torch.float64)
    scale = torch.tensor([2.0, 3.0, 2.0, 3.0], dtype=torch.float64)
    assert torch.equal(quantize_box(a, W, H, Q), quantize_box(a * scale, 2 * W, 3 * H, Q))
    iou0, giou0 = compute_iou_giou(a, b)
    iou1, giou1 = compute_iou_giou(a * scale, b * scale)
    assert abs(float(iou0[0]) - float(iou1[0])) < 1e-12
    assert abs(float(giou0[0]) - float(giou1[0])) < 1e-12


def verify_ex_04() -> float:
    """Valida Exercicio 4 (interleaved cap02+cap06+cap14: tabela 9 pt + Perceiver)."""
    H_orig, W_orig, dpi, P = 3508.0, 2480.0, 300.0, 14
    align = 2 * P  # 28

    hx_orig = 0.5 * (9.0 * dpi / 72.0)
    assert abs(hx_orig - 18.75) < 1e-12

    h_min = H_orig * (9.0 / hx_orig)
    assert abs(h_min - 1683.84) < 1e-9

    h_eff = math.ceil(h_min / align) * align
    assert h_eff == 1708
    assert x_height_px(9.0, dpi, H_orig, float(h_eff)) >= 9.0
    assert x_height_px(9.0, dpi, H_orig, float(h_eff - align)) < 9.0

    w_ideal = h_eff * (W_orig / H_orig)
    assert abs(w_ideal - 1207.4800456) < 1e-4
    w_eff = round(w_ideal / align) * align
    assert w_eff == 1204

    n_v = (w_eff // P) * (h_eff // P)
    assert n_v == 10492
    n_v_prime = n_v // 4
    assert n_v_prime == 2623

    compression = n_v / 64.0
    assert abs(compression - 163.9375) < 1e-12

    # Traps: n_v_prime/64 = 40.984375; H_eff=1680 -> W_eff=1176 -> 10080/64 = 157.5; PatchMerger=4.0
    trap_post_merger = n_v_prime / 64.0
    assert abs(trap_post_merger - 40.984375) < 1e-9
    h_down = 1680
    w_down = round((h_down * W_orig / H_orig) / align) * align
    assert w_down == 1176
    trap_floor_h = ((w_down // P) * (h_down // P)) / 64.0
    assert abs(trap_floor_h - 157.5) < 1e-12

    _check_intervals_disjoint(
        "cap14-ex-04",
        163.94,
        0.1,
        [(40.98, 0.1), (157.5, 0.1), (4.0, 0.1)],
    )
    return compression


def verify_ex_05() -> None:
    """Valida Exercicio 5 (document_reward composta verificavel)."""

    def parse_brl(s: str) -> float:
        cleaned = s.replace("R$", "").replace(" ", "").replace(".", "").replace(",", ".")
        return round(float(cleaned), 2)

    def document_reward(
        pred_box: torch.Tensor, gt_box: torch.Tensor, pred_val: str, gt_val: str
    ) -> float:
        iou, giou = compute_iou_giou(pred_box, gt_box)
        r_geo = 0.5 * (float(giou.item()) + 1.0)
        val_ok = float(parse_brl(pred_val) == parse_brl(gt_val))
        grounded = 1.0 if float(iou.item()) >= 0.5 else 0.0
        return 0.4 * r_geo + 0.6 * val_ok * grounded

    gt = torch.tensor([[200.0, 300.0, 360.0, 400.0]], dtype=torch.float64)
    disj = torch.tensor([[520.0, 300.0, 680.0, 400.0]], dtype=torch.float64)

    # Caixa disjunta (GIoU = -1/3) + valor exato: r = 0.4 * (1/3) + 0 = 2/15
    r_disj = document_reward(disj, gt, "1.245,80", "1245,80")
    assert abs(r_disj - (2.0 / 15.0)) < 1e-12

    # Caixa perfeita + valor exato: r = 1.0
    r_perfect = document_reward(gt, gt, "R$ 1.245,80", "1245,80")
    assert abs(r_perfect - 1.0) < 1e-12

    # Caixa perfeita + valor errado (9245,80 vs 1245,80): r = 0.4
    r_bad_val = document_reward(gt, gt, "9245,80", "1245,80")
    assert abs(r_bad_val - 0.4) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap14.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
                tol = max(1e-9, float(entry.get("tol_abs") or 0.0))
                assert abs(got - expected) <= tol, f"{bid}: expected {expected}, got {got}"
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                got = computed_by_block_id[bid]
                tol = max(1e-9, float(item.get("tol_abs") or 0.0))
                assert abs(got - expected) <= tol, f"{bid}: expected {expected}, got {got}"
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_section_1_quantization()
    verify_section_2_iou_giou_and_chk1()
    verify_section_3_ocr_table_anls_and_chk2()
    verify_worked_example()
    verify_codewalk_logic()
    ex01_val = verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    ex04_val = verify_ex_04()
    verify_ex_05()

    validate_env_numeric_checks(
        {
            "cap14-ex-01": ex01_val,
            "cap14-ex-04": ex04_val,
        }
    )
    print("cap14_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
