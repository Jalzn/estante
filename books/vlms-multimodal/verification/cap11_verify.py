#!/usr/bin/env python3
"""Verificação computacional completa do Capítulo 11 (AnyRes e NaViT).

Valida 100% dos números na prosa, checkpoints, exemplos trabalhados,
tabela comparativa, soluções dos 5 exercícios e o codewalk executável.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import math
import subprocess
import sys
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


PATCH_SIZE = 14


def select_best_anyres_grid(
    img_w: int, img_h: int, tile_size: int = 384, max_tiles: int = 6
) -> Tuple[int, int, float, float, float, float]:
    """Retorna (gh, gw, eff_res, wasted, pad_pct, scale) pelo critério da Definição 11.1."""
    best = None
    for gh in range(1, max_tiles + 1):
        for gw in range(1, max_tiles + 1):
            if gh * gw > max_tiles:
                continue
            grid_w, grid_h = gw * tile_size, gh * tile_size
            scale = min(grid_w / img_w, grid_h / img_h)
            scaled_w, scaled_h = img_w * scale, img_h * scale
            eff_res = min(scaled_w, float(img_w)) * min(scaled_h, float(img_h))
            total_area = float(grid_w * grid_h)
            wasted = max(0.0, total_area - scaled_w * scaled_h)
            pad_pct = (wasted / total_area) * 100.0
            cand = (gh, gw, eff_res, wasted, pad_pct, scale)
            if best is None:
                best = cand
            else:
                eps = max(1.0, best[2]) * 1e-6
                better_res = eff_res > best[2] + eps
                tie_res = abs(eff_res - best[2]) <= eps
                better_pad = tie_res and (wasted < best[3] - 1.0)
                tie_pad = tie_res and (abs(wasted - best[3]) <= 1.0)
                fewer_tiles = tie_pad and (gh * gw < best[0] * best[1])
                if better_res or better_pad or fewer_tiles:
                    best = cand
    assert best is not None
    return best


def verify_prose_and_checkpoints() -> None:
    # Patologia do redimensionamento fixo (S = 384)
    S = 384
    # A4: 1200 x 1600
    a_a4 = min(S / 1200, S / 1600)
    assert math.isclose(a_a4, 0.24, rel_tol=1e-9)
    assert math.isclose(16 * a_a4, 3.84, rel_tol=1e-9)
    eff_a4 = (1200 * a_a4) * (1600 * a_a4)
    assert math.isclose(eff_a4, 110592.0, abs_tol=1e-6)
    assert math.isclose(eff_a4 / (1200 * 1600) * 100.0, 5.76, abs_tol=1e-6)
    assert math.isclose((1.0 - eff_a4 / (S * S)) * 100.0, 25.0, abs_tol=1e-6)

    # Panorâmica 21:9 (2100 x 900)
    assert math.isclose(2100 / 900, 2.3333333333, abs_tol=1e-4)
    a_pano = min(S / 2100, S / 900)
    assert math.isclose(a_pano, 384 / 2100, rel_tol=1e-9)
    eff_pano = (2100 * a_pano) * (900 * a_pano)
    assert math.isclose(eff_pano, 63195.428571, abs_tol=1e-2)
    assert math.isclose(eff_pano / (2100 * 900) * 100.0, 3.34367, abs_tol=1e-2)
    assert math.isclose((1.0 - eff_pano / (S * S)) * 100.0, 57.142857, abs_tol=1e-2)

    # Interpolação direta 1200 x 1600 no ViT (P = 14)
    nh, nw = 1600 // 14, 1200 // 14
    assert (nh, nw) == (114, 85) and nh * nw == 9690
    assert math.isclose((9690 / 729) ** 2, 176.6826, abs_tol=0.05)

    # Checkpoint 1: nota fiscal 600 x 1800
    a_nf = min(S / 600, S / 1800)
    assert math.isclose(a_nf, 16 / 75, rel_tol=1e-9)
    assert math.isclose(24 * a_nf, 5.12, rel_tol=1e-9)
    assert math.isclose(600 * a_nf, 128.0, rel_tol=1e-9)
    eff_nf = 128.0 * 384.0
    assert math.isclose(eff_nf, 49152.0, abs_tol=1e-6)
    assert math.isclose(eff_nf / (600 * 1800) * 100.0, 4.5511, abs_tol=1e-2)
    assert math.isclose((1.0 - 128.0 / 384.0) * 100.0, 66.6667, abs_tol=1e-2)


def verify_worked_example_1() -> None:
    gh, gw, eff, wasted, pad_pct, scale = select_best_anyres_grid(1200, 1600, 384, 6)
    assert (gh, gw) == (3, 2)
    assert math.isclose(scale, 0.64, rel_tol=1e-9)
    assert math.isclose(eff, 786432.0, abs_tol=1e-6)
    assert math.isclose(eff / (1200 * 1600) * 100.0, 40.96, abs_tol=1e-6)
    assert math.isclose(wasted, 98304.0, abs_tol=1e-6)
    assert math.isclose(pad_pct, 100.0 / 9.0, abs_tol=1e-6)
    assert math.isclose(eff / 110592.0, 64.0 / 9.0, abs_tol=1e-6)
    assert math.isclose(16 * scale, 10.24, rel_tol=1e-9)

    n_p = 384 // PATCH_SIZE
    n_m = math.ceil(n_p / 2)
    assert (n_p, n_m) == (27, 14)
    views = 1 + gh * gw
    assert views == 7
    assert views * n_p * n_p == 5103
    assert views * n_m * n_m == 1372


def verify_worked_example_2() -> None:
    n1 = (448 // 14) * (336 // 14)
    n2 = (224 // 14) * (672 // 14)
    n3 = (224 // 14) * (224 // 14)
    assert (n1, n2, n3) == (768, 768, 256)
    total_useful = n1 + n2 + n3
    assert total_useful == 1792

    # Lote tradicional com padding até 448 x 672 = 32 x 48 = 1536
    n_max = (448 // 14) * (672 // 14)
    assert n_max == 1536
    pad_batch = 3 * n_max - total_useful
    assert pad_batch == 2816
    assert math.isclose(pad_batch / (3 * n_max) * 100.0, 61.1111, abs_tol=1e-2)
    pairs_batch = 3 * (n_max ** 2)
    assert pairs_batch == 7077888

    # Pacote NaViT L_pack = 2048
    L_pack = 2048
    assert (L_pack - total_useful) == 256
    assert math.isclose(256 / L_pack * 100.0, 12.5, abs_tol=1e-6)
    pairs_navit_0 = n1 ** 2 + n2 ** 2 + n3 ** 2
    assert pairs_navit_0 == 1245184
    assert math.isclose(pairs_batch / pairs_navit_0, 5.6842, abs_tol=1e-2)

    # Token dropping r = 0.50
    pairs_navit_50 = (n1 // 2) ** 2 + (n2 // 2) ** 2 + (n3 // 2) ** 2
    assert pairs_navit_50 == 311296
    assert pairs_navit_0 // pairs_navit_50 == 4
    assert math.isclose(pairs_batch / pairs_navit_50, 22.7368, abs_tol=1e-2)


def verify_ex_cap11_01() -> None:
    # Captura de tela 1920 x 1080
    S = 384
    a_fix = min(S / 1920, S / 1080)
    assert math.isclose(a_fix, 0.20, rel_tol=1e-9)
    eff_fix = (1920 * a_fix) * (1080 * a_fix)
    assert math.isclose(eff_fix, 82944.0, abs_tol=1e-6)
    assert math.isclose((1.0 - eff_fix / (S * S)) * 100.0, 43.75, abs_tol=1e-6)

    gh, gw, eff, _, pad_pct, scale = select_best_anyres_grid(1920, 1080, 384, 6)
    assert (gh, gw) == (2, 3)
    assert math.isclose(scale, 0.60, rel_tol=1e-9)
    assert math.isclose(eff, 746496.0, abs_tol=1e-6)
    assert math.isclose(pad_pct, 15.625, abs_tol=1e-6)
    assert math.isclose(eff / eff_fix, 9.0, abs_tol=1e-9)


def verify_ex_cap11_02() -> None:
    # Panorâmica 2100 x 900, T_max = 6 vs T_max = 9
    gh6, gw6, eff6, _, pad6, scale6 = select_best_anyres_grid(2100, 900, 384, 6)
    assert (gh6, gw6) == (2, 3)
    assert math.isclose(scale6, 1152 / 2100, rel_tol=1e-9)
    assert math.isclose(eff6, 568758.8571, abs_tol=1e-2)
    assert math.isclose(pad6, 35.7143, abs_tol=1e-2)
    assert (1 + gh6 * gw6) * 196 == 1372

    gh9, gw9, eff9, _, pad9, scale9 = select_best_anyres_grid(2100, 900, 384, 9)
    assert (gh9, gw9) == (2, 4)
    assert math.isclose(scale9, 1536 / 2100, rel_tol=1e-9)
    assert math.isclose(eff9, 1011126.8571, abs_tol=1e-2)
    assert math.isclose(pad9, 14.2857, abs_tol=1e-2)
    assert (1 + gh9 * gw9) * 196 == 1764

    eff_fix = (2100 * (384 / 2100)) * (900 * (384 / 2100))
    assert math.isclose(eff6 / eff_fix, 9.0, abs_tol=1e-6)
    assert math.isclose(eff9 / eff_fix, 16.0, abs_tol=1e-6)

    # NaViT nativo equivalente (T_max = 6)
    max_area = 6 * 384 * 384
    navit_scale = min(1.0, math.sqrt(max_area / (2100 * 900)))
    nw = round((2100 * navit_scale) / 28) * 28
    nh = round((900 * navit_scale) / 28) * 28
    assert (nw, nh) == (1428, 616)
    assert nw * nh == 879648
    tok_navit = (nw // 28) * (nh // 28)
    assert tok_navit == 1122
    assert math.isclose((879648 / eff6 - 1.0) * 100.0, 54.66, abs_tol=0.1)
    assert math.isclose((1.0 - tok_navit / 1372) * 100.0, 18.22, abs_tol=0.1)


def verify_ex_cap11_03() -> None:
    class FactorizedPositionalEmbedding2D(nn.Module):
        def __init__(self, max_h: int, max_w: int, d_v: int) -> None:
            super().__init__()
            self.row_embed = nn.Embedding(max_h, d_v)
            self.col_embed = nn.Embedding(max_w, d_v)

        def forward(self, grids: List[Tuple[int, int]]) -> torch.Tensor:
            device = self.row_embed.weight.device
            chunks = []
            for h, w in grids:
                r = self.row_embed(torch.arange(h, device=device))
                c = self.col_embed(torch.arange(w, device=device))
                pos_2d = (r.unsqueeze(1) + c.unsqueeze(0)).reshape(h * w, -1)
                chunks.append(pos_2d)
            return torch.cat(chunks, dim=0)

    def pack_lengths_ffd(lengths: List[int], max_len: int) -> List[List[int]]:
        packs: List[List[int]] = []
        rem: List[int] = []
        for length in sorted(lengths, reverse=True):
            assert length <= max_len
            placed = False
            for idx, space in enumerate(rem):
                if length <= space:
                    packs[idx].append(length)
                    rem[idx] -= length
                    placed = True
                    break
            if not placed:
                packs.append([length])
                rem.append(max_len - length)
        return packs

    mod = FactorizedPositionalEmbedding2D(64, 64, 1152)
    n_params_fact = sum(p.numel() for p in mod.parameters())
    n_params_full = 64 * 64 * 1152
    assert n_params_fact == 147456
    assert n_params_full == 4718592
    assert n_params_full // n_params_fact == 32
    assert math.isclose((1.0 - n_params_fact / n_params_full) * 100.0, 96.875, abs_tol=1e-6)
    out = mod([(4, 6), (3, 5)])
    assert out.shape == (4 * 6 + 3 * 5, 1152)

    lengths = [768, 768, 256, 512, 384, 192, 640, 320]
    packs = pack_lengths_ffd(lengths, 1536)
    assert packs == [[768, 768], [640, 512, 384], [320, 256, 192]]
    assert sum(lengths) == 3840
    assert len(packs) == 3
    pad_ffd = (3 * 1536 - 3840) / (3 * 1536) * 100.0
    pad_trad = (8 * 768 - 3840) / (8 * 768) * 100.0
    assert math.isclose(pad_ffd, 16.6667, abs_tol=1e-2)
    assert math.isclose(pad_trad, 37.5, abs_tol=1e-6)


def verify_ex_cap11_04() -> None:
    # Anomalia A: linha de padding toda -inf gera NaN no backward
    torch.manual_seed(0)
    total_len, d_k = 6, 4
    q = torch.randn(total_len, d_k, requires_grad=True)
    k = torch.randn(total_len, d_k, requires_grad=True)
    v = torch.randn(total_len, d_k, requires_grad=True)
    bad_mask = torch.full((total_len, total_len), float("-inf"))
    bad_mask[:4, :4] = 0.0  # posições 4 e 5 são padding com linha inteira -inf
    scores = (q @ k.T) / math.sqrt(d_k) + bad_mask
    attn = F.softmax(scores, dim=-1)
    valid = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0]).unsqueeze(-1)
    out_bad = (attn @ v) * valid
    assert torch.isnan(out_bad[4:]).all().item()
    out_bad[:4].sum().backward()
    assert torch.isnan(q.grad).any().item() or torch.isnan(v.grad).any().item()

    # Anomalia B: ícone 256x256 sem limitador vs com limitador
    # Sem limitador: (2,2) dá 768x768 = 589824 e 0 padding -> 5 visões = 980 tokens
    best_bug = None
    for gh in range(1, 7):
        for gw in range(1, 7):
            if gh * gw > 6:
                continue
            grid_w, grid_h = gw * 384, gh * 384
            scale = min(grid_w / 256, grid_h / 256)
            area = (256 * scale) * (256 * scale)
            wasted = grid_w * grid_h - area
            cand = (gh, gw, area, wasted)
            if best_bug is None or (
                area > best_bug[2] + 1e-3
                or (abs(area - best_bug[2]) <= 1e-3 and wasted < best_bug[3] - 1.0)
            ):
                best_bug = cand
    assert best_bug is not None and (best_bug[0], best_bug[1]) == (2, 2)
    assert (1 + 2 * 2) * 196 == 980

    # Com limitador correto:
    gh, gw, eff, _, pad_pct, _ = select_best_anyres_grid(256, 256, 384, 6)
    assert (gh, gw) == (1, 1)
    assert math.isclose(eff, 65536.0, abs_tol=1e-6)
    assert math.isclose(pad_pct, 0.0, abs_tol=1e-6)
    assert (1 + gh * gw) * 196 == 392


def verify_ex_cap11_05() -> None:
    L_v, d_v = 27, 1152
    flops_anyres = L_v * 7 * (4 * (729 ** 2) * d_v) / 1e9
    N_navit = 78 * 58
    assert N_navit == 4524
    flops_navit = L_v * (4 * (N_navit ** 2) * d_v) / 1e9
    assert math.isclose(flops_anyres, 462.838, abs_tol=0.05)
    assert math.isclose(flops_navit, 2546.370, abs_tol=0.05)
    assert math.isclose(flops_navit / flops_anyres, 5.5016, abs_tol=0.01)

    kv_per_tok = 2 * 32 * 8 * 128 * 2
    assert kv_per_tok == 131072
    kv_anyres_mib = 1372 * kv_per_tok / (1024 ** 2)
    kv_navit_mib = 1131 * kv_per_tok / (1024 ** 2)
    assert math.isclose(kv_anyres_mib, 171.50, abs_tol=1e-6)
    assert math.isclose(kv_navit_mib, 141.375, abs_tol=1e-6)
    assert math.isclose(kv_anyres_mib / kv_navit_mib, 1.213086, abs_tol=1e-3)


def verify_executable_codewalks() -> None:
    cap_path = Path(__file__).resolve().parent.parent / "chapters" / "cap11.yaml"
    doc = yaml.safe_load(cap_path.read_text(encoding="utf-8"))
    executed = 0
    for block in doc["blocks"]:
        if block.get("type") == "codewalk" and block.get("executable") is True:
            code = block["code"]
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
                f.write(code)
                tmp_path = Path(f.name)
            try:
                res = subprocess.run(
                    [sys.executable, str(tmp_path)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                assert "OK:" in res.stdout
                executed += 1
            finally:
                tmp_path.unlink(missing_ok=True)
    assert executed == 1, f"Esperava 1 codewalk executável, encontrou {executed}"


def main() -> None:
    tests: Dict[str, object] = {
        "prose_and_checkpoints": verify_prose_and_checkpoints,
        "verify_worked_example_1": verify_worked_example_1,
        "verify_worked_example_2": verify_worked_example_2,
        "verify_ex_cap11_01": verify_ex_cap11_01,
        "verify_ex_cap11_02": verify_ex_cap11_02,
        "verify_ex_cap11_03": verify_ex_cap11_03,
        "verify_ex_cap11_04": verify_ex_cap11_04,
        "verify_ex_cap11_05": verify_ex_cap11_05,
        "verify_executable_codewalks": verify_executable_codewalks,
    }
    for name, fn in tests.items():
        fn()  # type: ignore[operator]
        print(f"[PASS] cap11::{name}")
    print("ALL CAP11 VERIFICATIONS PASSED.")


if __name__ == "__main__":
    main()
