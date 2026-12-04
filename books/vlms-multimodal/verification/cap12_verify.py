#!/usr/bin/env python3
"""Verificação computacional completa do Capítulo 12 (2D-RoPE e M-RoPE).

Valida 100% dos números na prosa, checkpoints, exemplos trabalhados,
demonstrações (invariância relativa 2D/3D e colapso exato para RoPE 1D),
soluções dos 5 exercícios e o codewalk executável.
"""

from pathlib import Path
from typing import Dict, Tuple
import math
import subprocess
import sys
import tempfile

import torch
import yaml


def apply_rotary_pairs(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def apply_1d_rope(
    x: torch.Tensor, pos_1d: torch.Tensor, base: float = 10000.0
) -> torch.Tensor:
    d_k = x.shape[-1]
    idx = torch.arange(0, d_k, 2, device=x.device, dtype=torch.float32)
    inv_freq = base ** (-idx / d_k)
    angles = pos_1d.to(torch.float32).unsqueeze(-1) * inv_freq
    return apply_rotary_pairs(x, torch.cos(angles), torch.sin(angles))


def apply_2d_rope(
    x: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor, base: float = 10000.0
) -> torch.Tensor:
    d_k = x.shape[-1]
    half = d_k // 2
    idx = torch.arange(0, half, 2, device=x.device, dtype=torch.float32)
    omega = base ** (-idx / half)
    ang_h = rows.to(torch.float32).unsqueeze(-1) * omega
    ang_w = cols.to(torch.float32).unsqueeze(-1) * omega
    out_h = apply_rotary_pairs(x[..., :half], torch.cos(ang_h), torch.sin(ang_h))
    out_w = apply_rotary_pairs(x[..., half:], torch.cos(ang_w), torch.sin(ang_w))
    return torch.cat((out_h, out_w), dim=-1)


def apply_mrope_3d(
    x: torch.Tensor,
    pos_ids: torch.Tensor,
    sections: Tuple[int, int, int],
    base: float = 10000.0,
) -> torch.Tensor:
    d_k = x.shape[-1]
    m_t, m_h, m_w = sections
    assert m_t + m_h + m_w == d_k // 2
    idx = torch.arange(0, d_k, 2, device=x.device, dtype=torch.float32)
    theta = base ** (-idx / d_k)
    ang_t = pos_ids[0].to(torch.float32).unsqueeze(-1) * theta[:m_t]
    ang_h = pos_ids[1].to(torch.float32).unsqueeze(-1) * theta[m_t : m_t + m_h]
    ang_w = pos_ids[2].to(torch.float32).unsqueeze(-1) * theta[m_t + m_h :]
    angles = torch.cat((ang_t, ang_h, ang_w), dim=-1)
    return apply_rotary_pairs(x, torch.cos(angles), torch.sin(angles))


def verify_prose_and_checkpoints() -> None:
    # Abertura: W_p = 32, A=(1,2), B=(2,2)
    assert 1 * 32 + 2 == 34 and 2 * 32 + 2 == 66 and 66 - 34 == 32

    # Checkpoint 1: grade 6x6
    pA, pB = 1 * 6 + 2, 2 * 6 + 2
    pC, pD = 1 * 6 + 5, 2 * 6 + 0
    assert (pA, pB, pB - pA) == (8, 14, 6)
    assert (pC, pD, pD - pC) == (11, 12, 1)
    assert math.isclose(math.hypot(2 - 1, 0 - 5), math.sqrt(26), rel_tol=1e-9)
    assert math.isclose(math.sqrt(26), 5.0990195, abs_tol=1e-4)

    # Checkpoint 2: Qwen2-VL d_k=128, b=1e6, sections=(16, 24, 24)
    th40 = (1_000_000.0) ** (-2 * 40 / 128)
    assert math.isclose(th40, 10 ** (-3.75), rel_tol=1e-9)
    assert math.isclose(th40, 1.7782794e-4, rel_tol=1e-5)
    deg40 = math.degrees(th40)
    assert math.isclose(deg40, 0.0101888, abs_tol=1e-4)
    assert math.isclose(math.cos(th40), 0.999999984, abs_tol=1e-8)


def verify_worked_example_1() -> None:
    # micro-vlm-config: d_k = 8, base = 100
    q = torch.tensor([[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]])
    k = q.clone()

    # Par 1: A=(1,2), B=(2,2); Par 2: A'=(4,6), B'=(5,6)
    qA = apply_2d_rope(q, torch.tensor([1]), torch.tensor([2]), base=100.0)
    kB = apply_2d_rope(k, torch.tensor([2]), torch.tensor([2]), base=100.0)
    s_ab = (qA * kB).sum().item()

    qAp = apply_2d_rope(q, torch.tensor([4]), torch.tensor([6]), base=100.0)
    kBp = apply_2d_rope(k, torch.tensor([5]), torch.tensor([6]), base=100.0)
    s_apbp = (qAp * kBp).sum().item()

    expected_2d = math.cos(1.0) + math.cos(0.1) + 2.0
    assert math.isclose(s_ab, expected_2d, abs_tol=1e-6)
    assert math.isclose(s_apbp, expected_2d, abs_tol=1e-6)
    assert math.isclose(s_ab, 3.535306, abs_tol=1e-4)

    # RoPE 1D em W_p = 6 e W_p = 12
    q1d_6 = apply_1d_rope(q, torch.tensor([8]), base=100.0)
    k1d_6 = apply_1d_rope(k, torch.tensor([14]), base=100.0)
    s1d_6 = (q1d_6 * k1d_6).sum().item()
    assert math.isclose(s1d_6, 2.446763, abs_tol=1e-4)

    q1d_12 = apply_1d_rope(q, torch.tensor([14]), base=100.0)
    k1d_12 = apply_1d_rope(k, torch.tensor([26]), base=100.0)
    s1d_12 = (q1d_12 * k1d_12).sum().item()
    assert math.isclose(s1d_12, 1.340892, abs_tol=1e-4)


def verify_worked_example_2() -> None:
    # Prefixo 0,1,2 -> imagem 2x3 em p0=3 -> próximo texto em 6
    triples_img = [(3, 3 + r, 3 + c) for r in range(2) for c in range(3)]
    max_coord = max(max(tr) for tr in triples_img)
    assert max_coord == 5
    p_next = max_coord + 1
    assert p_next == 6
    # RoPE 1D colocaria o texto em 3 + 6 = 9
    assert 3 + 2 * 3 == 9
    # Imagem 14x14: avança 14 em vez de 196 (compressão 14x)
    assert (14 * 14) // max(14, 14) == 14


def verify_ex_cap12_01() -> None:
    Hp, Wp = 8, 12
    pA, pB = 2 * Wp + 5, 3 * Wp + 5
    pC, pD = 2 * Wp + 11, 3 * Wp + 0
    assert (pA, pB, pB - pA) == (29, 41, 12)
    assert (pC, pD, pD - pC) == (35, 36, 1)
    assert math.isclose(math.hypot(1, 11), math.sqrt(122), rel_tol=1e-9)
    assert math.isclose(math.sqrt(122), 11.04536, abs_tol=1e-3)

    # M-RoPE a partir de p0 = 10
    last_patch = (10, 10 + 7, 10 + 11)
    assert last_patch == (10, 17, 21)
    p_next_mrope = max(last_patch) + 1
    p_next_1d = 10 + Hp * Wp
    assert p_next_mrope == 22
    assert p_next_1d == 106
    assert p_next_1d - p_next_mrope == 84
    assert (Hp * Wp) / max(Hp, Wp) == 8.0


def verify_ex_cap12_02() -> None:
    q = torch.tensor([[[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]]])
    k = q.clone()
    posA = torch.tensor([[[3]], [[3]], [[3]]])
    posB = torch.tensor([[[3]], [[4]], [[5]]])
    posC = torch.tensor([[[6]], [[6]], [[6]]])

    qA = apply_mrope_3d(q, posA, (1, 1, 2), base=100.0)
    kB = apply_mrope_3d(k, posB, (1, 1, 2), base=100.0)
    kC = apply_mrope_3d(k, posC, (1, 1, 2), base=100.0)

    s_ab = (qA * kB).sum().item()
    s_ac = (qA * kC).sum().item()
    assert math.isclose(s_ab, 3.928483, abs_tol=1e-4)
    assert math.isclose(s_ac, 1.543601, abs_tol=1e-4)

    # Confirma que s_ac coincide com RoPE 1D a distância 3
    q1d = apply_1d_rope(q, torch.tensor([[3]]), base=100.0)
    k1d = apply_1d_rope(k, torch.tensor([[6]]), base=100.0)
    assert math.isclose(s_ac, (q1d * k1d).sum().item(), abs_tol=1e-6)


def verify_ex_cap12_03() -> None:
    # Verificação numérica da prova do 2D-RoPE misto e redução ao axial
    torch.manual_seed(11)
    B, L, d_k = 2, 10, 16
    m_tot = d_k // 2
    q = torch.randn(B, L, d_k)
    k = torch.randn(B, L, d_k)
    rows = torch.randn(B, L) * 5.0
    cols = torch.randn(B, L) * 5.0
    w_h = torch.randn(m_tot)
    w_w = torch.randn(m_tot)

    def apply_mixed_2d(
        x: torch.Tensor, r: torch.Tensor, c: torch.Tensor, wh: torch.Tensor, ww: torch.Tensor
    ) -> torch.Tensor:
        ang = r.unsqueeze(-1) * wh + c.unsqueeze(-1) * ww
        return apply_rotary_pairs(x, torch.cos(ang), torch.sin(ang))

    q1 = apply_mixed_2d(q, rows, cols, w_h, w_w)
    k1 = apply_mixed_2d(k, rows, cols, w_h, w_w)
    q2 = apply_mixed_2d(q, rows + 3.7, cols - 2.4, w_h, w_w)
    k2 = apply_mixed_2d(k, rows + 3.7, cols - 2.4, w_h, w_w)

    assert torch.max(torch.abs((q1 @ k1.transpose(-2, -1)) - (q2 @ k2.transpose(-2, -1)))).item() < 1e-5
    assert torch.max(torch.abs(q1.norm(dim=-1) - q.norm(dim=-1))).item() < 1e-6

    # Redução exata ao 2D-RoPE axial
    M = d_k // 4
    omega = 10000.0 ** (-torch.arange(0, d_k // 2, 2, dtype=torch.float32) / (d_k // 2))
    wh_ax = torch.cat((omega, torch.zeros(M)))
    ww_ax = torch.cat((torch.zeros(M), omega))
    q_mix_ax = apply_mixed_2d(q, rows, cols, wh_ax, ww_ax)
    q_ax = apply_2d_rope(q, rows, cols, base=10000.0)
    assert torch.max(torch.abs(q_mix_ax - q_ax)).item() < 1e-6


def verify_ex_cap12_04() -> None:
    def apply_mrope_interleaved(
        x: torch.Tensor, pos_ids: torch.Tensor, base: float = 1000000.0
    ) -> torch.Tensor:
        d_k = x.shape[-1]
        m_tot = d_k // 2
        idx = torch.arange(0, d_k, 2, device=x.device, dtype=torch.float32)
        theta = base ** (-idx / d_k)
        axis_idx = torch.arange(m_tot, device=x.device) % 3
        pos_per_pair = pos_ids[axis_idx].permute(1, 2, 0).to(torch.float32)
        angles = pos_per_pair * theta
        return apply_rotary_pairs(x, torch.cos(angles), torch.sin(angles))

    torch.manual_seed(99)
    B, L, d_k = 2, 20, 128
    q = torch.randn(B, L, d_k)
    pos_1d = torch.arange(L).unsqueeze(0).expand(B, L)
    pos_3d = pos_1d.unsqueeze(0).expand(3, B, L)
    out_inter = apply_mrope_interleaved(q, pos_3d, base=1_000_000.0)
    out_1d = apply_1d_rope(q, pos_1d, base=1_000_000.0)
    err = torch.max(torch.abs(out_inter - out_1d)).item()
    assert err < 1e-6

    th0 = 1_000_000.0 ** (-0 / 128)
    th1 = 1_000_000.0 ** (-2 / 128)
    th2 = 1_000_000.0 ** (-4 / 128)
    th40 = 1_000_000.0 ** (-80 / 128)
    assert math.isclose(th0, 1.0, rel_tol=1e-9)
    assert math.isclose(th1, 0.805842, abs_tol=1e-4)
    assert math.isclose(th2, 0.649382, abs_tol=1e-4)
    assert math.isclose(math.degrees(th2), 37.2068, abs_tol=0.05)
    assert math.isclose(th2 / th40, 3651.741, abs_tol=0.1)
    assert math.isclose(th0 / th1, 1.240938, abs_tol=1e-4)
    assert math.isclose(th0 / th40, 5623.413, abs_tol=0.5)


def verify_ex_cap12_05() -> None:
    # Pipeline A: NaViT 22 x 51 = 1122 tokens -> p_next = 51
    assert 22 * 51 == 1122
    p_next_a = max(22, 51)
    assert p_next_a == 51
    assert 1122 / p_next_a == 22.0

    # Pipeline B1: AnyRes (2,3)+1 = 7 * 196 = 1372 -> p_next = 1372
    p_next_b1 = 7 * 196
    assert p_next_b1 == 1372
    assert math.isclose(p_next_b1 / p_next_a, 26.90196, abs_tol=1e-3)

    # Pipeline B2: 7 visões 14x14 encadeadas -> 7 * 14 = 98
    p_next_b2 = 7 * 14
    assert p_next_b2 == 98
    # Razão decomposta: (1372 / 1122) * 22 = 1372 / 51
    assert math.isclose((1372 / 1122) * 22.0, p_next_b1 / p_next_a, rel_tol=1e-9)


def verify_executable_codewalks() -> None:
    cap_path = Path(__file__).resolve().parent.parent / "chapters" / "cap12.yaml"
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
        "verify_ex_cap12_01": verify_ex_cap12_01,
        "verify_ex_cap12_02": verify_ex_cap12_02,
        "verify_ex_cap12_03": verify_ex_cap12_03,
        "verify_ex_cap12_04": verify_ex_cap12_04,
        "verify_ex_cap12_05": verify_ex_cap12_05,
        "verify_executable_codewalks": verify_executable_codewalks,
    }
    for name, fn in tests.items():
        fn()  # type: ignore[operator]
        print(f"[PASS] cap12::{name}")
    print("ALL CAP12 VERIFICATIONS PASSED.")


if __name__ == "__main__":
    main()
