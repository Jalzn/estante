"""Verificacao computacional completa dos Capitulos 00 e 01 (vlms-multimodal).

Valida 100% dos calculos de prosa, exemplos trabalhados, grafico declarativo,
solucoes dos 5 exercicios e o bloco de codigo executavel extraido de cap01.yaml.
"""

import math
import pathlib
import subprocess
import sys
from typing import List, Tuple

import torch
import torch.nn as nn
import yaml

BOOK_DIR = pathlib.Path(__file__).resolve().parent.parent
CAP00_PATH = BOOK_DIR / "chapters" / "cap00.yaml"
CAP01_PATH = BOOK_DIR / "chapters" / "cap01.yaml"


def conv2d_out_hw(h: int, w: int, k: int, p: int, s: int) -> Tuple[int, int]:
    return (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1


def conv2d_params(c_in: int, c_out: int, k: int, bias: bool = True) -> int:
    return c_out * (c_in * k * k + (1 if bias else 0))


def conv2d_flops(
    h_in: int, w_in: int, c_in: int, c_out: int, k: int, p: int, s: int
) -> int:
    h_out, w_out = conv2d_out_hw(h_in, w_in, k, p, s)
    return 2 * h_out * w_out * c_out * c_in * (k * k)


def receptive_field_trace(layers: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    r, s = 1, 1
    trace: List[Tuple[int, int]] = []
    for k, stride in layers:
        r = r + (k - 1) * s
        s = s * stride
        trace.append((r, s))
    return trace


def test_cap00_numbers() -> None:
    hd_scalars = 1920 * 1080 * 3
    vid_1min = hd_scalars * 30 * 60
    img224 = 224 * 224 * 3
    att_pixels = img224 * img224
    assert hd_scalars == 6_220_800
    assert vid_1min == 11_197_440_000
    assert img224 == 150_528
    assert abs(att_pixels / 1e10 - 2.2658678784) < 1e-6
    assert (32 // 8) ** 2 == 16
    assert (384 // 14) == 27 and 27 * 27 == 729 and 27 * 14 == 378


def test_hook_numbers() -> None:
    d_in = 3 * 224 * 224
    d_h = 1024
    params = d_in * d_h + d_h
    mb_fp32 = params * 4 / 1e6
    assert d_in == 150_528
    assert params == 154_141_696
    assert abs(mb_fp32 - 616.566784) < 1e-6


def test_worked_example_1() -> None:
    d_in = 3 * 224 * 224
    d_h = 64
    mlp_params = d_in * d_h + d_h
    mlp_flops = 2 * d_in * d_h
    conv_params = conv2d_params(3, 64, 3, bias=True)
    conv_flops = conv2d_flops(224, 224, 3, 64, 3, 1, 1)
    assert mlp_params == 9_633_856
    assert mlp_flops == 19_267_584
    assert conv_params == 1_792
    assert conv_flops == 173_408_256
    assert conv_flops == 9 * mlp_flops
    assert abs(mlp_params / conv_params - 5376.035714) < 1e-4
    assert 64 * 224 * 224 == 3_211_264


def test_worked_example_2() -> None:
    trace = receptive_field_trace([(3, 1), (3, 2), (3, 1), (3, 2)])
    assert trace == [(3, 1), (5, 2), (9, 2), (13, 4)]
    assert math.ceil((224 - 1) / 2) == 112


def test_chart_receptive_field() -> None:
    with open(CAP01_PATH, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    charts = [b for b in doc["blocks"] if b.get("id") == "cap01-chart-campo-receptivo"]
    assert len(charts) == 1
    chart = charts[0]
    depths = [int(x) for x in chart["labels"]]
    assert depths == [1, 2, 4, 8, 12, 16, 24, 32]
    assert chart["series"][0]["values"] == [1 + 2 * d for d in depths]
    assert chart["series"][1]["values"] == [1 + 6 * d for d in depths]
    assert chart["series"][2]["values"] == [224 for _ in depths]


def test_ex_1_1() -> None:
    h_out, w_out = conv2d_out_hw(32, 32, 3, 1, 2)
    assert (h_out, w_out) == (16, 16)
    assert conv2d_params(3, 16, 3, bias=False) == 432
    assert conv2d_params(3, 16, 3, bias=True) == 448
    assert conv2d_flops(32, 32, 3, 16, 3, 1, 2) == 221_184
    conv = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=True)
    assert sum(p.numel() for p in conv.parameters()) == 448
    out = conv(torch.randn(1, 3, 32, 32))
    assert tuple(out.shape) == (1, 16, 16, 16)


def test_ex_1_2() -> None:
    trace = receptive_field_trace([(4, 4), (7, 1), (7, 1), (7, 1), (2, 2)])
    assert trace == [(4, 4), (28, 4), (52, 4), (76, 4), (80, 8)]
    assert 1 + 2 * 5 == 11


def test_ex_1_3() -> None:
    c, h, k = 256, 56, 7
    std_p = c * c * k * k
    std_fl = 2 * h * h * std_p
    dw_p = c * k * k
    pw_p = c * c
    sep_p = dw_p + pw_p
    sep_fl = 2 * h * h * sep_p
    assert std_p == 3_211_264
    assert std_fl == 20_141_047_808
    assert dw_p == 12_544 and pw_p == 65_536 and sep_p == 78_080
    assert sep_fl == 489_717_760
    assert abs(std_p / sep_p - 41.12786885) < 1e-5
    assert abs(std_p * 4 / 1e6 - 12.845056) < 1e-6
    assert abs(sep_p * 4 / 1e6 - 0.31232) < 1e-6


def test_ex_1_4() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 3, 16, 16)
    conv_zero = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, padding_mode="zeros")
    conv_circ = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, padding_mode="circular")
    with torch.no_grad():
        conv_circ.weight.copy_(conv_zero.weight)
        conv_circ.bias.copy_(conv_zero.bias)
    shift = (2, 3)
    err_zero = (
        torch.roll(conv_zero(x), shifts=shift, dims=(2, 3))
        - conv_zero(torch.roll(x, shifts=shift, dims=(2, 3)))
    ).abs().max().item()
    err_circ = (
        torch.roll(conv_circ(x), shifts=shift, dims=(2, 3))
        - conv_circ(torch.roll(x, shifts=shift, dims=(2, 3)))
    ).abs().max().item()
    assert err_zero > 0.1
    assert err_circ < 1e-6


def test_ex_1_5() -> None:
    torch.manual_seed(1)
    x = torch.randn(2, 3, 16, 16)
    net = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, padding_mode="circular"),
        nn.GELU(),
        nn.Conv2d(8, 12, kernel_size=3, stride=1, padding=1, padding_mode="circular"),
        nn.GELU(),
    )
    shift = (5, -3)
    y1 = torch.roll(net(x), shifts=shift, dims=(2, 3))
    y2 = net(torch.roll(x, shifts=shift, dims=(2, 3)))
    assert (y1 - y2).abs().max().item() < 1e-5
    gap1 = net(x).mean(dim=(2, 3))
    gap2 = net(torch.roll(x, shifts=shift, dims=(2, 3))).mean(dim=(2, 3))
    assert (gap1 - gap2).abs().max().item() < 1e-6


def test_executable_codewalks() -> None:
    with open(CAP01_PATH, "r", encoding="utf-8") as f:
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
        test_cap00_numbers,
        test_hook_numbers,
        test_worked_example_1,
        test_worked_example_2,
        test_chart_receptive_field,
        test_ex_1_1,
        test_ex_1_2,
        test_ex_1_3,
        test_ex_1_4,
        test_ex_1_5,
        test_executable_codewalks,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)} CAP01 VERIFICATIONS PASSED.")


if __name__ == "__main__":
    main()
