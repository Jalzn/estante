"""Verificacao computacional completa do Capitulo 02 (vlms-multimodal).

Valida 100% dos calculos de prosa, exemplos trabalhados, checkpoint, solucoes
dos 5 exercicios (incluindo permutacao equivariante e interpolacao bicubica 2D)
e o bloco de codigo executavel extraido de cap02.yaml.
"""

import pathlib
import subprocess
import sys
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

BOOK_DIR = pathlib.Path(__file__).resolve().parent.parent
CAP02_PATH = BOOK_DIR / "chapters" / "cap02.yaml"


def vit_layer_flops(n_v: int, d_v: int) -> Tuple[int, int, int]:
    fl_lin = 24 * n_v * (d_v * d_v)
    fl_att = 4 * (n_v * n_v) * d_v
    return fl_lin, fl_att, fl_lin + fl_att


def test_worked_example_1() -> None:
    lin_384, att_384, tot_384 = vit_layer_flops(729, 1152)
    lin_756, att_756, tot_756 = vit_layer_flops(2916, 1152)
    assert lin_384 == 23_219_011_584
    assert att_384 == 2_448_880_128
    assert tot_384 == 25_667_891_712
    assert 27 * tot_384 == 693_033_076_224
    assert abs(100.0 * att_384 / tot_384 - 9.540636) < 1e-4

    assert lin_756 == 4 * lin_384 == 92_876_046_336
    assert att_756 == 16 * att_384 == 39_182_082_048
    assert tot_756 == 132_058_128_384
    assert 27 * tot_756 == 3_565_569_466_368
    assert abs(100.0 * att_756 / tot_756 - 29.670329) < 1e-4


def test_checkpoint_swin() -> None:
    n_v = 28 * 28
    m = 7
    global_pairs = n_v * n_v
    swin_pairs = (n_v // (m * m)) * ((m * m) ** 2)
    assert global_pairs == 614_656
    assert swin_pairs == 38_416
    assert global_pairs // swin_pairs == 16


def test_worked_example_2() -> None:
    r = 4
    lin_7b = (729 + r) / 729
    att_7b = ((729 + r) / 729) ** 2
    assert abs((lin_7b - 1.0) * 100.0 - 0.5486968) < 1e-3
    assert abs((att_7b - 1.0) * 100.0 - 1.1004044) < 1e-3

    lin_micro = (16 + r) / 16
    att_micro = ((16 + r) / 16) ** 2
    assert abs(lin_micro - 1.25) < 1e-12
    assert abs(att_micro - 1.5625) < 1e-12


def test_ex_2_1() -> None:
    h, w, c, p, d_v, r = 64, 96, 3, 16, 32, 4
    h_p, w_p = h // p, w // p
    n_v = h_p * w_p
    flat = c * p * p
    params = d_v * (flat + 1)
    assert (h_p, w_p) == (4, 6)
    assert n_v == 24
    assert flat == 768
    assert params == 24_608
    assert n_v + r == 28
    conv = nn.Conv2d(c, d_v, kernel_size=p, stride=p, bias=True)
    assert sum(param.numel() for param in conv.parameters()) == 24_608
    y = conv(torch.randn(2, c, h, w)).flatten(2).transpose(1, 2)
    assert tuple(y.shape) == (2, 24, 32)


def test_ex_2_2() -> None:
    n_v, d_v, m = 784, 384, 7
    att_glob = 4 * (n_v * n_v) * d_v
    att_swin = 4 * n_v * (m * m) * d_v
    assert n_v // (m * m) == 16
    assert att_glob == 944_111_616
    assert att_swin == 59_006_976
    assert att_glob == 16 * att_swin


def test_ex_2_3() -> None:
    def adapt_pos_embed(
        pos_embed: torch.Tensor, src_grid: Tuple[int, int], dst_grid: Tuple[int, int]
    ) -> torch.Tensor:
        pos_cls = pos_embed[:, :1, :]
        pos_patch = pos_embed[:, 1:, :]
        d_v = pos_embed.shape[-1]
        grid_2d = pos_patch.reshape(1, src_grid[0], src_grid[1], d_v).permute(0, 3, 1, 2)
        resized = F.interpolate(grid_2d, size=dst_grid, mode="bicubic", align_corners=False)
        pos_patch_new = resized.permute(0, 2, 3, 1).reshape(1, dst_grid[0] * dst_grid[1], d_v)
        return torch.cat([pos_cls, pos_patch_new], dim=1)

    # Identidade e preservacao de rampa 2D
    ys = torch.linspace(0.0, 1.0, 14).view(14, 1).expand(14, 14)
    xs = torch.linspace(0.0, 1.0, 14).view(1, 14).expand(14, 14)
    patch_emb = torch.zeros(1, 196, 768)
    patch_emb[0, :, 0] = ys.reshape(-1)
    patch_emb[0, :, 1] = xs.reshape(-1)
    cls_emb = torch.ones(1, 1, 768) * 3.14
    pos = torch.cat([cls_emb, patch_emb], dim=1)

    same = adapt_pos_embed(pos, (14, 14), (14, 14))
    assert (same - pos).abs().max().item() < 1e-6

    rect = adapt_pos_embed(pos, (14, 14), (28, 14))
    assert tuple(rect.shape) == (1, 393, 768)
    assert (rect[:, :1, :] - cls_emb).abs().max().item() < 1e-6
    y_grid = rect[0, 1:, 0].reshape(28, 14)
    x_grid = rect[0, 1:, 1].reshape(28, 14)
    assert torch.all(y_grid[1:, :] > y_grid[:-1, :])
    assert torch.all(x_grid[:, 1:] > x_grid[:, :-1])


def test_ex_2_4() -> None:
    torch.manual_seed(11)
    b, n_v, d_v, heads = 2, 16, 32, 4
    ln1 = nn.LayerNorm(d_v)
    attn = nn.MultiheadAttention(d_v, heads, batch_first=True)
    ln2 = nn.LayerNorm(d_v)
    mlp = nn.Sequential(nn.Linear(d_v, 4 * d_v), nn.GELU(), nn.Linear(4 * d_v, d_v))
    attn.eval()

    def block(z: torch.Tensor) -> torch.Tensor:
        h = ln1(z)
        out, _ = attn(h, h, h, need_weights=False)
        z = z + out
        return z + mlp(ln2(z))

    z = torch.randn(b, n_v, d_v)
    perm = torch.randperm(n_v)
    y_then_perm = block(z)[:, perm, :]
    perm_then_y = block(z[:, perm, :])
    assert (y_then_perm - perm_then_y).abs().max().item() < 1e-5

    pos = torch.randn(1, n_v, d_v)
    diff_with_pos = (block(z + pos)[:, perm, :] - block(z[:, perm, :] + pos)).abs().max().item()
    assert diff_with_pos > 1e-2


def test_ex_2_5() -> None:
    c = 192
    conv_params = c * c * 9
    conv_fl_224 = 2 * 224 * 224 * conv_params
    conv_fl_448 = 2 * 448 * 448 * conv_params
    assert conv_params == 331_776
    assert abs(conv_fl_224 / 1e9 - 33.294372864) < 1e-4
    assert abs((112 * conv_fl_224) / 1e9 - 3728.96976) < 1e-2
    assert conv_fl_448 == 4 * conv_fl_224

    vit_params = 12 * c * c
    lin_224, att_224, tot_224 = vit_layer_flops(196, c)
    lin_448, att_448, tot_448 = vit_layer_flops(784, c)
    assert vit_params == 442_368
    assert abs(lin_224 / 1e6 - 173.408256) < 1e-3
    assert abs(att_224 / 1e6 - 29.503488) < 1e-3
    assert abs(tot_224 / 1e6 - 202.911744) < 1e-3
    assert abs(lin_448 / 1e6 - 693.633024) < 1e-3
    assert abs(att_448 / 1e6 - 472.055808) < 1e-3
    assert abs(tot_448 / 1e6 - 1165.688832) < 1e-3
    assert abs(tot_448 / tot_224 - 5.7448071) < 1e-4
    assert att_448 == 16 * att_224


def test_executable_codewalks() -> None:
    with open(CAP02_PATH, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    codewalks = [
        b for b in doc["blocks"] if b.get("type") == "codewalk" and b.get("executable") is True
    ]
    assert len(codewalks) >= 1
    for cw in codewalks:
        proc = subprocess.run(
            [sys.executable, "-c", cw["code"]],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Falha em {cw['id']}:\n{proc.stdout}\n{proc.stderr}"


def main() -> None:
    tests = [
        test_worked_example_1,
        test_checkpoint_swin,
        test_worked_example_2,
        test_ex_2_1,
        test_ex_2_2,
        test_ex_2_3,
        test_ex_2_4,
        test_ex_2_5,
        test_executable_codewalks,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)} CAP02 VERIFICATIONS PASSED.")


if __name__ == "__main__":
    main()
