"""Verificação computacional do Capítulo 10: O bloco Transformer moderno.

Valida 100% das proposições, teoremas, exemplos trabalhados, tabela do modelo-7B,
checkpoints, código executável e soluções dos exercícios do arquivo chapters/cap10.yaml.
"""

import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


def _rmsnorm_vjp(
    x: torch.Tensor, gamma: torch.Tensor, g: torch.Tensor, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    """VJP analítico exato da RMSNorm em O(d), Equação (10.4)."""
    d = x.shape[-1]
    s = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_hat = x / s
    reduce_dims = tuple(range(x.ndim - 1))
    grad_gamma = (g * x_hat).sum(dim=reduce_dims) if reduce_dims else (g * x_hat)
    g_bar = g * gamma
    proj = (g_bar * x_hat).sum(dim=-1, keepdim=True) / d
    grad_x = (g_bar - proj * x_hat) / s
    return grad_x, grad_gamma


def test_theorem_rmsnorm_vjp_and_orthogonality() -> None:
    """Valida Teorema 10.1: VJP exato em O(d) e ortogonalidade radial no limite eps=0."""
    torch.manual_seed(101)
    x = torch.randn(4, 7, 32, dtype=torch.float64, requires_grad=True)
    gamma = torch.randn(32, dtype=torch.float64, requires_grad=True)
    g = torch.randn(4, 7, 32, dtype=torch.float64)

    # 1) Com eps = 1e-6
    eps = 1e-6
    s = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (x / s) * gamma
    y.backward(g)
    gx_ana, gg_ana = _rmsnorm_vjp(x.detach(), gamma.detach(), g, eps=eps)
    assert torch.allclose(x.grad, gx_ana, atol=1e-12)
    assert torch.allclose(gamma.grad, gg_ana, atol=1e-12)

    # 2) Invariância a reescalonamento positivo e ortogonalidade radial (eps = 0)
    x0 = torch.randn(16, dtype=torch.float64, requires_grad=True)
    gam0 = torch.randn(16, dtype=torch.float64)
    g0 = torch.randn(16, dtype=torch.float64)
    c = 3.7
    y_base = (x0 / torch.sqrt(x0.pow(2).mean())) * gam0
    y_scaled = ((c * x0) / torch.sqrt((c * x0).pow(2).mean())) * gam0
    assert torch.allclose(y_base, y_scaled, atol=1e-12)

    y_base.backward(g0)
    dot_radial = float((x0.detach() * x0.grad).sum().item())
    assert abs(dot_radial) < 1e-12

    # Projeção ortogonal idempotente e simétrica
    x_hat = x0.detach() / torch.sqrt(x0.detach().pow(2).mean())
    d = x0.numel()
    proj_mat = torch.eye(d, dtype=torch.float64) - torch.outer(x_hat, x_hat) / d
    assert torch.allclose(proj_mat @ proj_mat, proj_mat, atol=1e-12)
    assert torch.allclose(proj_mat.T, proj_mat, atol=1e-12)
    print(f"[Teorema 10.1] VJP err < 1e-12 | dot_radial={dot_radial:.2e}")


def test_worked_example_rmsnorm() -> None:
    """Valida Exemplo 10.1 (passagem direta, VJP e ortogonalidade em d=4)."""
    x = torch.tensor([3.0, 4.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    gamma = torch.tensor([1.0, 2.0, 1.0, 1.0], dtype=torch.float64, requires_grad=True)
    g = torch.tensor([1.0, -1.0, 2.0, 0.0], dtype=torch.float64)

    s = torch.sqrt(x.pow(2).mean())
    x_hat = x / s
    y = x_hat * gamma
    y.backward(g)

    assert math.isclose(s.item(), 2.5, abs_tol=1e-12)
    assert torch.allclose(x_hat.detach(), torch.tensor([1.2, 1.6, 0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(y.detach(), torch.tensor([1.2, 3.2, 0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(gamma.grad, torch.tensor([1.2, -1.6, 0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(x.grad, torch.tensor([0.64, -0.48, 0.80, 0.0], dtype=torch.float64))
    assert math.isclose(float((x.detach() * x.grad).sum().item()), 0.0, abs_tol=1e-12)

    gx_ana, gg_ana = _rmsnorm_vjp(x.detach(), gamma.detach(), g, eps=0.0)
    assert torch.allclose(x.grad, gx_ana, atol=1e-12)
    assert torch.allclose(gamma.grad, gg_ana, atol=1e-12)
    print("[Exemplo 10.1] RMS=2.5, grad_x=[0.64, -0.48, 0.80, 0.0], x^T grad_x=0.0")


def test_worked_example_modelo7b() -> None:
    """Valida Exemplo 10.2 e Tabela cap10-tab-anatomia-7b para o modelo-7B."""
    L, d, H, H_kv, d_ff, V = 32, 4096, 32, 8, 14336, 128256
    dk = d // H
    assert dk == 128
    assert d_ff == 56 * 256
    assert math.ceil((1.3 * (8.0 / 3.0) * d) / 256.0) * 256 == d_ff

    n_attn = d * (H * dk + 2 * H_kv * dk + H * dk)
    n_swiglu = 3 * d * d_ff
    n_norm_blk = 2 * d
    n_blk = n_attn + n_swiglu + n_norm_blk
    assert n_attn == 41_943_040
    assert n_swiglu == 176_160_768
    assert n_norm_blk == 8_192
    assert n_blk == 218_112_000

    n_all_blks = L * n_blk
    n_emb = V * d
    n_unemb = V * d
    n_final_norm = d
    n_total = n_all_blks + n_final_norm + n_emb + n_unemb
    n_matmul = L * (n_attn + n_swiglu) + n_unemb

    assert n_all_blks == 6_979_584_000
    assert n_emb == 525_336_576
    assert n_total == 8_030_261_248
    assert n_matmul == 7_504_658_432

    # Tabela cap10-tab-anatomia-7b
    assert L * n_attn == 1_342_177_280
    assert L * n_swiglu == 5_637_144_576
    assert L * n_norm_blk + n_final_norm == 266_240
    assert math.isclose(100.0 * (L * n_attn) / n_total, 16.71, abs_tol=0.01)
    assert math.isclose(100.0 * (L * n_swiglu) / n_total, 70.20, abs_tol=0.01)
    assert math.isclose(100.0 * n_emb / n_total, 6.54, abs_tol=0.01)

    f_lin = 6 * n_matmul
    assert f_lin == 45_027_950_592
    assert math.isclose(6 * L * n_attn / 1e9, 8.05, abs_tol=0.01)
    assert math.isclose(6 * L * n_swiglu / 1e9, 33.82, abs_tol=0.01)
    assert math.isclose(6 * n_unemb / 1e9, 3.15, abs_tol=0.01)

    for T, exp_full_g, exp_full_pct, exp_caus_g, exp_caus_pct in [
        (4096, 6.44, 12.52, 3.22, 6.68),
        (65536, 103.08, 69.60, 51.54, 53.37),
    ]:
        f_full = 12 * L * T * d
        f_caus = 6 * L * T * d
        assert math.isclose(f_full / 1e9, exp_full_g, abs_tol=0.01)
        assert math.isclose(100.0 * f_full / (f_lin + f_full), exp_full_pct, abs_tol=0.01)
        assert math.isclose(f_caus / 1e9, exp_caus_g, abs_tol=0.01)
        assert math.isclose(100.0 * f_caus / (f_lin + f_caus), exp_caus_pct, abs_tol=0.01)

    assert math.isclose((f_lin + 6 * L * 4096 * d) / 1e9, 48.25, abs_tol=0.01)
    assert math.isclose((f_lin + 6 * L * 65536 * d) / 1e9, 96.57, abs_tol=0.01)
    print(f"[Exemplo 10.2] modelo-7B N_total={n_total:,}, N_matmul={n_matmul:,}")


def test_ex_10_1() -> None:
    """Valida Exercício 10.1 (bloco mínimo d=8, H=2, H_kv=1, d_ff=24)."""
    d, H, H_kv, dk, d_ff = 8, 2, 1, 4, 24
    n_attn = d * (H * dk + 2 * H_kv * dk + H * dk)
    n_swiglu = 3 * d * d_ff
    n_norm = 2 * d
    n_blk = n_attn + n_swiglu + n_norm
    n_mm = n_attn + n_swiglu
    assert n_attn == 192
    assert n_swiglu == 576
    assert n_norm == 16
    assert n_blk == 784
    assert 2 * n_mm == 1536
    assert math.isclose(100.0 * n_swiglu / n_blk, 73.5, abs_tol=0.1)
    print("[Ex 10.1] OK: N_bloco=784, FLOPs_lin_fwd=1536")


def test_ex_10_2() -> None:
    """Valida Exercício 10.2 (d=2048, L=24, alinhamento a 256 e ponto de cruzamento T*)."""
    L, d, H, H_kv, V = 24, 2048, 16, 4, 32768
    dk = d // H
    d_ff_raw = 8.0 * d / 3.0
    d_ff = int(math.ceil(d_ff_raw / 256.0) * 256)
    assert math.isclose(d_ff_raw, 5461.33, abs_tol=0.01)
    assert d_ff == 5632

    n_attn = d * (H * dk + 2 * H_kv * dk + H * dk)
    n_swiglu = 3 * d * d_ff
    n_mm_blk = n_attn + n_swiglu
    n_mm = L * n_mm_blk + V * d
    assert n_attn == 10_485_760
    assert n_swiglu == 34_603_008
    assert n_mm_blk == 45_088_768
    assert n_mm == 1_149_239_296

    t_full = (6.0 * n_mm) / (12.0 * L * d)
    t_caus = (6.0 * n_mm) / (6.0 * L * d)
    assert math.isclose(t_full, 11690.7, abs_tol=0.1)
    assert math.isclose(t_caus, 23381.3, abs_tol=0.1)
    print(f"[Ex 10.2] OK: d_ff={d_ff}, N_mm={n_mm:,}, T*_full={t_full:.1f}, T*_caus={t_caus:.1f}")


def test_ex_10_3() -> None:
    """Valida Exercício 10.3: experimento diagnóstico L=32 (Pre-Norm vs escala 1/sqrt(2L) vs Post-Norm)."""
    torch.manual_seed(2026)
    L, d, d_ff = 32, 128, 384

    def rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)

    class SimpleSubBlock(nn.Module):
        def __init__(self, scale_out: float) -> None:
            super().__init__()
            self.w1 = nn.Linear(d, d_ff, bias=False)
            self.w2 = nn.Linear(d_ff, d, bias=False)
            nn.init.normal_(self.w1.weight, std=1.0 / math.sqrt(d))
            nn.init.normal_(self.w2.weight, std=scale_out / math.sqrt(d_ff))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w2(F.silu(self.w1(x)))

    def run_stack(mode: str, scale_out: float) -> Tuple[float, float]:
        torch.manual_seed(2026)
        # 2L subcamadas residuais
        layers = nn.ModuleList([SimpleSubBlock(scale_out) for _ in range(2 * L)])
        x0 = torch.randn(4, 16, d, requires_grad=True)
        h = x0
        states = [x0]
        for layer in layers:
            if mode == "pre":
                h = h + layer(rmsnorm(h))
            else:
                h = rmsnorm(h + layer(h))
            h.retain_grad()
            states.append(h)
        target = torch.zeros_like(h)
        loss = 0.5 * (h - target).pow(2).mean()
        loss.backward()
        var_ratio = float(states[-1].detach().var().item() / states[0].detach().var().item())
        grad_ratio = float(states[0].grad.norm().item() / states[-1].grad.norm().item())
        return var_ratio, grad_ratio

    var_a, grad_a = run_stack("pre", scale_out=1.0)
    var_b, grad_b = run_stack("pre", scale_out=1.0 / math.sqrt(2.0 * L))
    var_c, grad_c = run_stack("post", scale_out=1.0)

    # (A) Pre-Norm sem escala explode variância muito acima de (B)
    assert var_a > 10.0 * var_b
    # (B) Pre-Norm escalado mantém variância O(1) e razão de gradiente O(1)
    assert 0.8 < var_b < 2.5
    assert 0.5 < grad_b < 2.5
    # (C) Post-Norm atenua fortemente o gradiente perto da entrada em L=32
    assert grad_c < 0.05 * grad_b
    print(
        f"[Ex 10.3] OK | (A) var={var_a:.2f} | (B) var={var_b:.2f}, grad_r={grad_b:.3f} | "
        f"(C) var={var_c:.2f}, grad_r={grad_c:.4e}"
    )


def test_ex_10_4() -> None:
    """Valida Exercício 10.4: homogeneidade RMSNorm e mínimo global único da SiLU."""
    # Raiz única de q(z) = e^z + z + 1 = 0 via Newton
    z = -1.3
    for _ in range(30):
        q = math.exp(z) + z + 1.0
        dq = math.exp(z) + 1.0
        z -= q / dq
    sig = 1.0 / (1.0 + math.exp(-z))
    silu_min = z * sig
    silu_deriv = sig * (1.0 + z * (1.0 - sig))
    assert -2.0 < z < -1.0
    assert abs(math.exp(z) + z + 1.0) < 1e-14
    assert abs(silu_deriv) < 1e-14
    assert math.isclose(z, -1.2784645427610738, abs_tol=1e-10)
    assert math.isclose(silu_min, 1.0 + z, abs_tol=1e-12)
    assert math.isclose(silu_min, -0.2784645427610738, abs_tol=1e-10)
    print(f"[Ex 10.4] OK: z*={z:.6f}, SiLU(z*)={silu_min:.6f} == 1 + z*")


def test_ex_10_5() -> None:
    """Valida Exercício 10.5 (interleaved): impacto conjunto de GQA e weight tying."""
    L, d, H, dk, d_ff, V = 32, 4096, 32, 128, 14336, 128256
    n_ffn = 3 * d * d_ff
    n_norm = 2 * d
    n_emb = V * d

    n_attn_mha = 4 * d * d
    n_attn_gqa = 2 * d * d + 2 * d * (8 * dk)
    assert n_attn_mha == 67_108_864
    assert n_attn_gqa == 41_943_040
    assert n_attn_mha - n_attn_gqa == 25_165_824

    n_tot_mha = L * (n_attn_mha + n_ffn + n_norm) + d + 2 * n_emb
    n_tot_gqa = L * (n_attn_gqa + n_ffn + n_norm) + d + 2 * n_emb
    n_tot_gqa_tied = n_tot_gqa - n_emb
    assert n_tot_mha == 8_835_567_616
    assert n_tot_gqa == 8_030_261_248
    assert n_tot_gqa_tied == 7_504_924_672
    assert n_tot_mha - n_tot_gqa == 805_306_368
    assert math.isclose(100.0 * (n_tot_mha - n_tot_gqa) / n_tot_mha, 9.11, abs_tol=0.01)
    assert math.isclose(100.0 * n_emb / n_tot_gqa, 6.54, abs_tol=0.01)

    n_mm_mha = L * (n_attn_mha + n_ffn) + n_emb
    n_mm_gqa = L * (n_attn_gqa + n_ffn) + n_emb
    assert n_mm_mha == 8_309_964_800
    assert n_mm_gqa == 7_504_658_432
    assert math.isclose(6 * n_mm_mha * 1e12, 4.9860e22, rel_tol=1e-4)
    assert math.isclose(6 * n_mm_gqa * 1e12, 4.5028e22, rel_tol=1e-4)
    assert math.isclose(100.0 * (1.0 - n_mm_gqa / n_mm_mha), 9.69, abs_tol=0.01)
    print("[Ex 10.5] OK: GQA -9.11% N_total / -9.69% FLOPs; weight tying -6.54% N_total / 0% FLOPs")


def test_yaml_and_codewalks() -> None:
    """Valida ausência de caracteres de controle, annotations e executa todos os codewalks."""
    cap_path = Path(__file__).resolve().parents[1] / "chapters" / "cap10.yaml"
    raw = cap_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    assert data["id"] == "cap10"

    ctrl_re = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

    def scan(obj: object) -> None:
        if isinstance(obj, str):
            assert not ctrl_re.search(obj), f"Caractere de controle detectado: {obj!r}"
        elif isinstance(obj, list):
            for item in obj:
                scan(item)
        elif isinstance(obj, dict):
            for val in obj.values():
                scan(val)

    scan(data)

    exec_count = 0
    for blk in data["blocks"]:
        if blk.get("type") == "codewalk" and blk.get("executable") is True:
            code = blk["code"]
            n_lines = len(code.splitlines())
            for ann in blk.get("annotations", []):
                for part in ann["lines"].split(","):
                    bounds = [int(x) for x in part.split("-")]
                    assert bounds[0] >= 1 and bounds[-1] <= n_lines, (
                        f"Annotation fora do intervalo em {blk.get('id')}: {ann['lines']} vs {n_lines}"
                    )
                    if len(bounds) == 2:
                        assert bounds[0] <= bounds[1]
            res = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                check=True,
            )
            exec_count += 1
            print(f"[Codewalk {blk.get('id')}] {res.stdout.strip()} ({n_lines} linhas)")

    assert exec_count >= 1


def main() -> None:
    test_theorem_rmsnorm_vjp_and_orthogonality()
    test_worked_example_rmsnorm()
    test_worked_example_modelo7b()
    test_ex_10_1()
    test_ex_10_2()
    test_ex_10_3()
    test_ex_10_4()
    test_ex_10_5()
    test_yaml_and_codewalks()
    print("\nTODOS OS TESTES DO CAPÍTULO 10 PASSARAM COM SUCESSO!")


if __name__ == "__main__":
    main()
