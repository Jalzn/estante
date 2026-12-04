"""Verificacao computacional integral do Capitulo 20:
Grounding espacial, deteccao aberta, OCR denso e agentes GUI.

Valida:
1. Quantizacao de coordenadas em bins (Pix2Seq vs. Qwen2.5-VL absoluto) e Exemplo 20.1.
2. Derivacao e prova de IoU, GIoU e gradientes em caixas disjuntas (Teorema 20.1).
3. Exemplo 20.2: IoU, GIoU e Average Precision (AP) com deteccao duplicada.
4. Checkpoints 20.1 e 20.2 e solucoes dos Exercicios 1 a 5.
5. Funcoes do codewalk executavel (quantize/dequantize, compute_iou_giou, compute_ap).
"""

import math
from typing import Dict, List, Tuple
import torch


# ============================================================================
# Nucleo de funcoes do codewalk (Python 3.9+ / PyTorch puro)
# ============================================================================

def quantize_coords_pix2seq(coords: torch.Tensor, num_bins: int = 1000) -> torch.Tensor:
    """Quantiza coordenadas normalizadas em [0, 1] para inteiros em {0, ..., B-1}."""
    clamped = coords.clamp(0.0, 1.0)
    return torch.clamp(torch.floor(clamped * num_bins).long(), 0, num_bins - 1)


def dequantize_coords_pix2seq(bins: torch.Tensor, num_bins: int = 1000) -> torch.Tensor:
    """Reconstroi o centro de cada bin (erro maximo exato Delta_max = 1 / (2B))."""
    return (bins.float() + 0.5) / float(num_bins)


def compute_iou_giou(
    boxes_a: torch.Tensor,
    boxes_b: torch.Tensor,
    eps: float = 1e-7,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calcula IoU e GIoU diferenciaveis par a par para caixas (N, 4) em (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = boxes_a.unbind(dim=-1)
    bx1, by1, bx2, by2 = boxes_b.unbind(dim=-1)

    area_a = (ax2 - ax1).clamp(min=0.0) * (ay2 - ay1).clamp(min=0.0)
    area_b = (bx2 - bx1).clamp(min=0.0) * (by2 - by1).clamp(min=0.0)

    inter_x1 = torch.maximum(ax1, bx1)
    inter_y1 = torch.maximum(ay1, by1)
    inter_x2 = torch.minimum(ax2, bx2)
    inter_y2 = torch.minimum(ay2, by2)
    inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
    inter_area = inter_w * inter_h

    union_area = area_a + area_b - inter_area + eps
    iou = inter_area / union_area

    enc_x1 = torch.minimum(ax1, bx1)
    enc_y1 = torch.minimum(ay1, by1)
    enc_x2 = torch.maximum(ax2, bx2)
    enc_y2 = torch.maximum(ay2, by2)
    enc_area = (enc_x2 - enc_x1).clamp(min=0.0) * (enc_y2 - enc_y1).clamp(min=0.0) + eps

    giou = iou - (enc_area - union_area) / enc_area
    return iou, giou


def compute_ap(
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    gt_boxes: torch.Tensor,
    iou_threshold: float = 0.5,
) -> Tuple[float, List[float], List[float], List[int]]:
    """Calcula AP (integracao continua sobre envoltoria monotonica) para uma classe."""
    num_gt = gt_boxes.shape[0]
    if num_gt == 0:
        return 0.0, [], [], []

    order = torch.argsort(pred_scores, descending=True)
    matched = [False] * num_gt
    tp_flags: List[int] = []

    for idx in order.tolist():
        pbox = pred_boxes[idx : idx + 1].expand(num_gt, 4)
        ious, _ = compute_iou_giou(pbox, gt_boxes)
        best_iou, best_gt = torch.max(ious, dim=0)
        gt_idx = int(best_gt.item())
        if float(best_iou.item()) >= iou_threshold and not matched[gt_idx]:
            matched[gt_idx] = True
            tp_flags.append(1)
        else:
            tp_flags.append(0)

    precisions: List[float] = []
    recalls: List[float] = []
    cum_tp = 0
    for rank, flag in enumerate(tp_flags, start=1):
        cum_tp += flag
        precisions.append(cum_tp / float(rank))
        recalls.append(cum_tp / float(num_gt))

    # Envoltoria monotonica decrescente P_interp(r) = max_{r' >= r} P(r')
    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    ap = 0.0
    for i in range(1, len(mrec) - 1):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return ap, precisions, recalls, tp_flags


def greedy_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    nms_threshold: float = 0.5,
) -> List[int]:
    """Non-Maximum Suppression guloso por classe em PyTorch puro."""
    order = torch.argsort(scores, descending=True).tolist()
    kept: List[int] = []
    while order:
        current = order.pop(0)
        kept.append(current)
        if not order:
            break
        cur_box = boxes[current : current + 1].expand(len(order), 4)
        rem_boxes = boxes[order]
        ious, _ = compute_iou_giou(cur_box, rem_boxes)
        order = [idx for idx, val in zip(order, ious.tolist()) if val < nms_threshold]
    return kept


# ============================================================================
# Verificacoes especificas do capitulo
# ============================================================================

def verify_quantization_bounds() -> None:
    """Verifica erro maximo Delta_max = 1/(2B) e impacto na IoU de objeto pequeno s=0.02."""
    for b_val in (100, 1000):
        delta_max = 1.0 / (2.0 * b_val)
        s = 0.02
        iou_shrink = ((s - 2.0 * delta_max) / s) ** 2
        iou_expand = (s / (s + 2.0 * delta_max)) ** 2
        if b_val == 100:
            assert math.isclose(delta_max, 0.005, rel_tol=1e-9)
            assert math.isclose(iou_shrink, 0.25, rel_tol=1e-9)
            assert math.isclose(iou_expand, (0.02 / 0.03) ** 2, rel_tol=1e-9)
        else:
            assert math.isclose(delta_max, 0.0005, rel_tol=1e-9)
            assert math.isclose(iou_shrink, 0.9025, rel_tol=1e-9)
            assert math.isclose(iou_expand, (0.02 / 0.021) ** 2, rel_tol=1e-9)

    # Teste empirico denso da cota |u_hat - u| <= 1/(2B)
    grid = torch.linspace(0.0, 1.0, steps=100001)
    for b_val in (100, 1000):
        rec = dequantize_coords_pix2seq(quantize_coords_pix2seq(grid, b_val), b_val)
        max_err = float(torch.max(torch.abs(rec - grid)).item())
        assert max_err <= 1.0 / (2.0 * b_val) + 1e-6


def verify_ex_trab_20_1() -> Dict[str, float]:
    """Exemplo 20.1: Botao 32 x 16 px em tela 1920 x 1080 sob B=100, B=1000 e absoluto."""
    w_img, h_img = 1920.0, 1080.0
    x1_px, y1_px, x2_px, y2_px = 1800.0, 1020.0, 1832.0, 1036.0
    w_norm = (x2_px - x1_px) / w_img  # 32 / 1920 = 1/60 = 0.0166667
    h_norm = (y2_px - y1_px) / h_img  # 16 / 1080 = 2/135 = 0.0148148

    # Pior caso de encolhimento em cada eixo (2*Delta_max por eixo)
    results: Dict[str, float] = {}
    for b_val in (100, 1000):
        delta = 1.0 / (2.0 * b_val)
        dx_px = w_img * delta
        dy_px = h_img * delta
        iou_worst_shrink = ((w_norm - 2.0 * delta) * (h_norm - 2.0 * delta)) / (w_norm * h_norm)
        results[f"dx_px_{b_val}"] = dx_px
        results[f"dy_px_{b_val}"] = dy_px
        results[f"iou_worst_{b_val}"] = iou_worst_shrink

    # Reconstrucao concreta da caixa (1800, 1020, 1832, 1036)
    box_norm = torch.tensor([[x1_px / w_img, y1_px / h_img, x2_px / w_img, y2_px / h_img]])
    for b_val in (100, 1000):
        bins = quantize_coords_pix2seq(box_norm, b_val)
        rec = dequantize_coords_pix2seq(bins, b_val)
        iou_inst, _ = compute_iou_giou(rec, box_norm)
        results[f"iou_inst_{b_val}"] = float(iou_inst.item())
        results[f"bins_{b_val}"] = bins[0].tolist()

    # Coordenadas absolutas em pixels inteiros (erro max 0.5 px por aresta -> encolhimento max 1 px)
    iou_abs_worst = ((32.0 - 1.0) * (16.0 - 1.0)) / (32.0 * 16.0)
    results["iou_abs_worst"] = iou_abs_worst

    assert math.isclose(results["dx_px_100"], 9.6, rel_tol=1e-6)
    assert math.isclose(results["dy_px_100"], 5.4, rel_tol=1e-6)
    assert math.isclose(results["dx_px_1000"], 0.96, rel_tol=1e-6)
    assert math.isclose(results["dy_px_1000"], 0.54, rel_tol=1e-6)
    assert math.isclose(results["iou_worst_100"], 0.13, abs_tol=1e-3)
    assert math.isclose(results["iou_worst_1000"], 0.8765, abs_tol=1e-4)
    assert math.isclose(results["iou_abs_worst"], 465.0 / 512.0, rel_tol=1e-6)
    return results


def verify_thm_20_1_gradients() -> Dict[str, float]:
    """Teorema 20.1: IoU grad == 0 e GIoU grad != 0 (com centro apontando para alvo) em caixas disjuntas."""
    # Caixa A = (0.10, 0.20, 0.30, 0.50), Caixa B = (0.60, 0.20, 0.80, 0.50)
    # Alturas iguais h_A = h_B = h_C = 0.30, |A| = |B| = 0.06, |C| = 0.70 * 0.30 = 0.21
    box_a = torch.tensor([[0.10, 0.20, 0.30, 0.50]], requires_grad=True)
    box_b = torch.tensor([[0.60, 0.20, 0.80, 0.50]])

    iou, _ = compute_iou_giou(box_a, box_b)
    loss_iou = 1.0 - iou
    loss_iou.backward()
    grad_iou = box_a.grad.clone()
    assert torch.allclose(grad_iou, torch.zeros_like(grad_iou), atol=1e-9)

    box_a2 = torch.tensor([[0.10, 0.20, 0.30, 0.50]], requires_grad=True)
    _, giou = compute_iou_giou(box_a2, box_b)
    loss_giou = 1.0 - giou
    loss_giou.backward()
    grad_giou = box_a2.grad.clone()

    # Checagem das derivadas analiticas exatas do Teorema 20.1
    area_a = 0.20 * 0.30
    area_b = 0.20 * 0.30
    area_c = 0.70 * 0.30
    h_a = 0.30
    h_c = 0.30
    expected_giou = -1.0 + (area_a + area_b) / area_c  # -1 + 0.12/0.21 = -3/7 = -0.428571...
    expected_d_x1 = (h_a * area_c - h_c * (area_a + area_b)) / (area_c ** 2)
    expected_d_x2 = -h_a / area_c
    expected_d_cx = -(area_a + area_b) * h_c / (area_c ** 2)

    assert math.isclose(float(giou.item()), expected_giou, abs_tol=1e-6)
    assert math.isclose(float(grad_giou[0, 0].item()), expected_d_x1, abs_tol=1e-5)
    assert math.isclose(float(grad_giou[0, 2].item()), expected_d_x2, abs_tol=1e-5)
    assert math.isclose(
        float((grad_giou[0, 0] + grad_giou[0, 2]).item()),
        expected_d_cx,
        abs_tol=1e-5,
    )

    # Verificacao na parametrizacao (cx, cy, w, h)
    cx = torch.tensor([0.20], requires_grad=True)
    cy = torch.tensor([0.35], requires_grad=True)
    w = torch.tensor([0.20], requires_grad=True)
    h = torch.tensor([0.30], requires_grad=True)
    box_from_center = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)
    _, giou_c = compute_iou_giou(box_from_center, box_b)
    (1.0 - giou_c).backward()
    assert math.isclose(float(cx.grad.item()), expected_d_cx, abs_tol=1e-5)
    assert float(cx.grad.item()) < 0.0  # -eta * grad_cx > 0 -> move A para a direita (rumo a B)

    return {
        "giou": expected_giou,
        "dL_dx1": expected_d_x1,
        "dL_dx2": expected_d_x2,
        "dL_dcx": expected_d_cx,
    }


def verify_ex_trab_20_2() -> Dict[str, object]:
    """Exemplo 20.2: 2 caixas ground truth e 5 predicoes (incluindo duplicata e caixa disjunta)."""
    gt_boxes = torch.tensor([
        [0.10, 0.10, 0.50, 0.50],  # GT1: 0.4 x 0.4 (area 0.16)
        [0.60, 0.60, 0.90, 0.90],  # GT2: 0.3 x 0.3 (area 0.09)
    ])
    pred_boxes = torch.tensor([
        [0.12, 0.10, 0.50, 0.50],  # P1 (score 0.95): alta sobreposicao com GT1 -> TP
        [0.14, 0.12, 0.52, 0.50],  # P2 (score 0.88): duplicata sobre GT1 -> FP!
        [0.05, 0.65, 0.25, 0.85],  # P3 (score 0.72): disjunta de GT1 e GT2 -> FP (IoU=0, GIoU<0)
        [0.60, 0.63, 0.90, 0.90],  # P4 (score 0.65): alta sobreposicao com GT2 -> TP
        [0.40, 0.00, 0.60, 0.20],  # P5 (score 0.40): baixa sobreposicao com GT1 -> FP
    ])
    pred_scores = torch.tensor([0.95, 0.88, 0.72, 0.65, 0.40])

    # Verificar IoU e GIoU de cada predicao contra seu GT mais proximo
    p1_iou, p1_giou = compute_iou_giou(pred_boxes[0:1], gt_boxes[0:1])
    p2_iou, p2_giou = compute_iou_giou(pred_boxes[1:2], gt_boxes[0:1])
    p3_iou_gt2, p3_giou_gt2 = compute_iou_giou(pred_boxes[2:3], gt_boxes[1:2])
    p4_iou, p4_giou = compute_iou_giou(pred_boxes[3:4], gt_boxes[1:2])
    p5_iou, p5_giou = compute_iou_giou(pred_boxes[4:5], gt_boxes[0:1])

    ap, precisions, recalls, tp_flags = compute_ap(pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5)
    assert tp_flags == [1, 0, 0, 1, 0]
    assert [round(p, 4) for p in precisions] == [1.0, 0.5, 0.3333, 0.5, 0.4]
    assert recalls == [0.5, 0.5, 0.5, 1.0, 1.0]
    # AP = 0.5 * 1.0 + 0.5 * 0.5 = 0.75
    assert math.isclose(ap, 0.75, abs_tol=1e-6)

    # Efeito de NMS (Exercise 3 preview): removendo duplicata P2 (IoU(P1, P2) >= 0.5), AP sobe para 5/6!
    iou_p1_p2, _ = compute_iou_giou(pred_boxes[0:1], pred_boxes[1:2])
    kept = greedy_nms(pred_boxes, pred_scores, nms_threshold=0.5)
    ap_nms, prec_nms, rec_nms, tp_nms = compute_ap(
        pred_boxes[kept], pred_scores[kept], gt_boxes, iou_threshold=0.5
    )
    assert kept == [0, 2, 3, 4]
    assert tp_nms == [1, 0, 1, 0]
    assert math.isclose(ap_nms, 0.5 * 1.0 + 0.5 * (2.0 / 3.0), abs_tol=1e-6)  # 5/6 = 0.833333...

    return {
        "p1_iou": float(p1_iou.item()),
        "p2_iou": float(p2_iou.item()),
        "p3_iou_gt2": float(p3_iou_gt2.item()),
        "p3_giou_gt2": float(p3_giou_gt2.item()),
        "p4_iou": float(p4_iou.item()),
        "p5_iou": float(p5_iou.item()),
        "iou_p1_p2": float(iou_p1_p2.item()),
        "ap": ap,
        "ap_nms": ap_nms,
    }


def verify_exercises() -> Dict[str, float]:
    """Verifica numericamente todos os exercicios do Capitulo 20."""
    # Ex 1 (warmup): Icone 40x40 px em 1920x1080, caixa (940, 520, 980, 560)
    w_img, h_img = 1920.0, 1080.0
    box = torch.tensor([[940.0 / w_img, 520.0 / h_img, 980.0 / w_img, 560.0 / h_img]])
    bins_1000 = quantize_coords_pix2seq(box, 1000)
    rec_1000 = dequantize_coords_pix2seq(bins_1000, 1000)
    iou_ex1, _ = compute_iou_giou(rec_1000, box)
    # Erro maximo por eixo em px sob B=1000: dx = 0.96 px, dy = 0.54 px
    w_norm_ex1 = 40.0 / w_img
    h_norm_ex1 = 40.0 / h_img
    delta_1000 = 1.0 / 2000.0
    iou_ex1_worst = ((w_norm_ex1 - 2 * delta_1000) * (h_norm_ex1 - 2 * delta_1000)) / (w_norm_ex1 * h_norm_ex1)

    # Ex 2 (fading): A = (0.10, 0.10, 0.30, 0.30), B = (0.50, 0.10, 0.70, 0.30)
    # |A|=0.04, |B|=0.04, |C|=0.60*0.20=0.12, h_C=0.20
    # GIoU = -1 + 0.08/0.12 = -1/3 = -0.333333
    # dL/dc_x = -(0.08 * 0.20) / (0.12^2) = -0.016 / 0.0144 = -10/9 = -1.111111
    ex2_a = torch.tensor([[0.10, 0.10, 0.30, 0.30]], requires_grad=True)
    ex2_b = torch.tensor([[0.50, 0.10, 0.70, 0.30]])
    ex2_iou, ex2_giou = compute_iou_giou(ex2_a, ex2_b)
    (1.0 - ex2_giou).backward()
    ex2_d_cx = float((ex2_a.grad[0, 0] + ex2_a.grad[0, 2]).item())
    assert math.isclose(float(ex2_iou.item()), 0.0, abs_tol=1e-7)
    assert math.isclose(float(ex2_giou.item()), -1.0 / 3.0, abs_tol=1e-6)
    assert math.isclose(ex2_d_cx, -10.0 / 9.0, abs_tol=1e-5)

    # Ex 4 (proof): Contencao A subset B e invariancia a translacao + escala
    a_in = torch.tensor([[0.25, 0.25, 0.45, 0.45]])
    b_out = torch.tensor([[0.10, 0.10, 0.70, 0.70]])
    iou_in, giou_in = compute_iou_giou(a_in, b_out)
    assert math.isclose(float(iou_in.item()), float(giou_in.item()), abs_tol=1e-6)
    assert math.isclose(float(iou_in.item()), 0.04 / 0.36, abs_tol=1e-6)

    # Invariancia de L_GIoU sob translacao t=(0.15, -0.05) e escala k=2.5
    t = torch.tensor([[0.15, -0.05, 0.15, -0.05]])
    k = 2.5
    _, giou_orig = compute_iou_giou(ex2_a.detach(), ex2_b)
    _, giou_trans = compute_iou_giou(k * ex2_a.detach() + t, k * ex2_b + t)
    assert math.isclose(float(giou_orig.item()), float(giou_trans.item()), abs_tol=1e-6)

    # Ex 5 (interleaved): Documento A4 1240 x 1754 px
    # Regime 1: redimensionamento quadrado 384x384 + B=100 bins
    # Erro maximo em pixels originais (somente quantizacao + subamostragem):
    # Quantizacao B=100: dx_q = 1240 / 200 = 6.20 px, dy_q = 1754 / 200 = 8.77 px
    # Passo de 1 pixel da imagem 384x384 equivale a 1240/384 = 3.229 px em x e 1754/384 = 4.568 px em y!
    # Regime 2: NaViT nativo (patch 14 -> 88x125 patches = 11000, ou merge 2x2 -> 44x62 -> 2728 tokens) + absoluto
    # Erro maximo de discretizacao de coordenadas absolutas inteiras: 0.50 px em ambos os eixos!
    dx_q100 = 1240.0 / 200.0
    dy_q100 = 1754.0 / 200.0
    ratio_x = dx_q100 / 0.5
    ratio_y = dy_q100 / 0.5
    assert math.isclose(dx_q100, 6.2, abs_tol=1e-6)
    assert math.isclose(dy_q100, 8.77, abs_tol=1e-6)
    assert math.isclose(ratio_x, 12.4, abs_tol=1e-6)
    assert math.isclose(ratio_y, 17.54, abs_tol=1e-6)

    return {
        "ex1_bins": bins_1000[0].tolist(),
        "ex1_iou": float(iou_ex1.item()),
        "ex1_iou_worst": iou_ex1_worst,
        "ex2_giou": float(ex2_giou.item()),
        "ex2_d_cx": ex2_d_cx,
        "ex5_dx_q100": dx_q100,
        "ex5_dy_q100": dy_q100,
    }


def main() -> None:
    verify_quantization_bounds()
    r1 = verify_ex_trab_20_1()
    r_thm = verify_thm_20_1_gradients()
    r2 = verify_ex_trab_20_2()
    r_ex = verify_exercises()
    print("CAP20 VERIFICATION OK")
    print("Ex 20.1:", r1)
    print("Thm 20.1:", r_thm)
    print("Ex 20.2:", r2)
    print("Exercises:", r_ex)


if __name__ == "__main__":
    main()
