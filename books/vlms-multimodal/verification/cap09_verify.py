"""Verificacao computacional completa do Capitulo 09 (cap09.yaml)."""

import math
import subprocess
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Parametros globais de referencia (SPEC.md)
L_7B = 32
D_7B = 4096
H_7B = 32
H_KV_7B = 8
D_K_7B = D_7B // H_7B  # 128
D_KV_7B = H_KV_7B * D_K_7B  # 1024
D_FF_7B = 14336
D_V_7B = 1152
N_V_7B = 729
BYTES_BF16 = 2
MIB = 1024 ** 2


def llm_prefill_flops(seq_len: int) -> Tuple[int, int, int]:
    """Retorna (total, linear, quadratico) em FLOPs para o LLM 7B."""
    c_lin = 4 * D_7B * (D_7B + D_KV_7B) + 6 * D_7B * D_FF_7B
    c_quad = 4 * D_7B
    lin = L_7B * seq_len * c_lin
    quad = L_7B * (seq_len ** 2) * c_quad
    return lin + quad, lin, quad


def xattn_prefill_flops(n_t: int, m_vis: int, l_x: int) -> int:
    """FLOPs das L_x camadas GATED XATTN-DENSE (Equacao 9.8)."""
    per_layer = (
        4 * n_t * (D_7B ** 2)
        + 4 * m_vis * D_7B * D_KV_7B
        + 4 * n_t * m_vis * D_7B
        + 6 * n_t * D_7B * D_FF_7B
    )
    return l_x * per_layer


def kv_bytes(num_tokens: int, num_layers: int) -> int:
    """Mem de KV cache em bytes em BF16 (Equacao 9.9)."""
    return 2 * num_layers * num_tokens * D_KV_7B * BYTES_BF16


def verify_worked_example_9_1() -> None:
    """Valida Exemplo 9.1 e Tabela cap09-tab-comparacao-conectores."""
    c_lin = 4 * D_7B * (D_7B + D_KV_7B) + 6 * D_7B * D_FF_7B
    c_quad = 4 * D_7B
    assert c_lin == 436_207_616
    assert c_quad == 16_384
    assert c_lin / c_quad == 26_624.0

    # Prefixo: S = 729 + 128 = 857
    tot_p, lin_p, quad_p = llm_prefill_flops(857)
    assert math.isclose(lin_p / 1e9, 11962.56, abs_tol=0.01)
    assert math.isclose(quad_p / 1e9, 385.06, abs_tol=0.01)
    assert math.isclose(tot_p / 1e9, 12347.62, abs_tol=0.01)
    assert math.isclose(100.0 * quad_p / tot_p, 3.12, abs_tol=0.01)

    # Flamingo: N_t = 128, L_x = 8, M = 64
    tot_t, _, _ = llm_prefill_flops(128)
    tot_x = xattn_prefill_flops(128, 64, 8)
    tot_flam = tot_t + tot_x
    assert math.isclose(tot_t / 1e9, 1795.30, abs_tol=0.01)
    assert math.isclose(tot_x / 1e9, 439.16, abs_tol=0.01)
    assert math.isclose(tot_flam / 1e9, 2234.46, abs_tol=0.01)
    assert math.isclose(tot_p / tot_flam, 5.53, abs_tol=0.01)

    # KV cache em BF16
    assert kv_bytes(1, L_7B) == 131_072  # 128 KiB
    kv_p_vis = kv_bytes(729, L_7B) / MIB
    kv_p_tot = kv_bytes(857, L_7B) / MIB
    kv_f_txt = kv_bytes(128, L_7B) / MIB
    kv_f_vis = kv_bytes(64, 8) / MIB
    kv_f_tot = kv_f_txt + kv_f_vis
    assert math.isclose(kv_p_vis, 91.125, abs_tol=1e-6)
    assert math.isclose(kv_p_tot, 107.125, abs_tol=1e-6)
    assert math.isclose(kv_f_txt, 16.0, abs_tol=1e-6)
    assert math.isclose(kv_f_vis, 2.0, abs_tol=1e-6)
    assert math.isclose(kv_f_tot, 18.0, abs_tol=1e-6)
    assert math.isclose(kv_p_tot / kv_f_tot, 5.95, abs_tol=0.01)
    assert math.isclose(kv_p_vis / kv_f_vis, 45.5625, abs_tol=1e-4)

    # Parametros das 8 camadas GATED XATTN-DENSE
    params_x_layer = 2 * D_7B * D_7B + 2 * D_7B * D_KV_7B + 3 * D_7B * D_FF_7B
    assert math.isclose(params_x_layer / 1e6, 218.10, abs_tol=0.01)
    assert math.isclose(8 * params_x_layer / 1e9, 1.745, abs_tol=0.001)

    # Checkpoint 2 (12 imagens)
    assert math.isclose(12 * kv_p_vis, 1093.5, abs_tol=1e-6)
    assert math.isclose(12 * kv_f_vis, 24.0, abs_tol=1e-6)
    print("  [OK] verify_worked_example_9_1")


def verify_ex_cap09_01() -> None:
    """Valida Exercicio 1: parametros e FLOPs dos projetores LLaVA 1.0 e 1.5."""
    # micro-vlm-config
    p_lin_u = 16 * 32 + 32
    f_lin_u = 2 * 16 * 16 * 32
    p_mlp_u = p_lin_u + (32 * 32 + 32)
    f_mlp_u = f_lin_u + 2 * 16 * 32 * 32
    assert p_lin_u == 544 and f_lin_u == 16_384
    assert p_mlp_u == 1_600 and f_mlp_u == 49_152
    assert f_mlp_u / f_lin_u == 3.0

    # perfil-vlm-7b
    p_lin_7b = D_V_7B * D_7B + D_7B
    f_lin_7b = 2 * N_V_7B * D_V_7B * D_7B
    p_mlp_7b = p_lin_7b + (D_7B * D_7B + D_7B)
    f_mlp_7b = f_lin_7b + 2 * N_V_7B * D_7B * D_7B
    assert p_lin_7b == 4_722_688
    assert f_lin_7b == 6_879_707_136
    assert p_mlp_7b == 21_504_000
    assert f_mlp_7b == 31_340_888_064
    assert math.isclose(f_mlp_7b / f_lin_7b, 41.0 / 9.0, rel_tol=1e-9)
    print("  [OK] verify_ex_cap09_01")


def verify_ex_cap09_02() -> None:
    """Valida Exercicio 2: KV cache para K=4 imagens e N_t=256."""
    kv_txt = kv_bytes(256, L_7B) / MIB
    kv_p_vis = kv_bytes(4 * 729, L_7B) / MIB
    kv_p_tot = kv_p_vis + kv_txt
    kv_f_vis = kv_bytes(4 * 64, 8) / MIB
    kv_f_tot = kv_f_vis + kv_txt
    assert math.isclose(kv_txt, 32.0, abs_tol=1e-6)
    assert math.isclose(kv_p_vis, 364.5, abs_tol=1e-6)
    assert math.isclose(kv_p_tot, 396.5, abs_tol=1e-6)
    assert math.isclose(kv_f_vis, 8.0, abs_tol=1e-6)
    assert math.isclose(kv_f_tot, 40.0, abs_tol=1e-6)
    assert math.isclose(kv_p_tot / kv_f_tot, 9.9125, abs_tol=1e-6)
    assert math.isclose((L_7B * 729) / (8 * 64), 45.5625, abs_tol=1e-6)
    print("  [OK] verify_ex_cap09_02")


def verify_ex_cap09_03() -> None:
    """Valida Exercicio 3: falhas de inicializacao (sigmoide e duplo zero)."""
    torch.manual_seed(0)
    x = torch.randn(2, 4, 8)
    c = torch.randn(2, 4, 8)
    g = torch.randn(2, 4, 8)

    # Variante A: sigmoide em alpha=0
    alpha_a = torch.tensor(0.0, requires_grad=True)
    w_o_a = nn.Parameter(torch.randn(8, 8) * 0.2)
    f_a = c @ w_o_a.t()
    y_a = x + torch.sigmoid(alpha_a) * f_a
    assert not torch.allclose(y_a, x), "Sigmoide em 0 deve violar identidade!"
    assert torch.allclose(y_a - x, 0.5 * f_a, atol=1e-6)
    (y_a * g).sum().backward()
    assert torch.allclose(alpha_a.grad, 0.25 * (g * f_a.detach()).sum(), atol=1e-6)

    # Variante B: tanh(0) + W_O = 0 -> sela estacionaria
    alpha_b = torch.tensor(0.0, requires_grad=True)
    w_o_b = nn.Parameter(torch.zeros(8, 8))
    y_b = x + torch.tanh(alpha_b) * (c @ w_o_b.t())
    assert torch.equal(y_b, x)
    (y_b * g).sum().backward()
    assert alpha_b.grad.item() == 0.0
    assert torch.equal(w_o_b.grad, torch.zeros_like(w_o_b))
    print("  [OK] verify_ex_cap09_03")


def verify_ex_cap09_04() -> None:
    """Valida Exercicio 4: gradientes simultaneos e Hessiana mista no bloco de 2 subcamadas."""
    torch.manual_seed(11)
    h = torch.randn(2, 5, 6)
    x_v = torch.randn(2, 4, 6)
    g = torch.randn(2, 5, 6)

    w1 = torch.randn(6, 6, requires_grad=True)
    w2 = torch.randn(6, 6, requires_grad=True)
    a1 = torch.tensor(0.0, requires_grad=True)
    a2 = torch.tensor(0.0, requires_grad=True)

    f1 = torch.tanh(h @ w1.t()) + x_v.mean(dim=1, keepdim=True)
    h_mid = h + torch.tanh(a1) * f1
    f2 = F.gelu(h_mid @ w2.t())
    h_out = h_mid + torch.tanh(a2) * f2
    loss = (h_out * g).sum()

    grad_a1, grad_a2 = torch.autograd.grad(loss, (a1, a2), create_graph=True)
    assert torch.allclose(grad_a1, (g * f1).sum(), atol=1e-6)
    assert torch.allclose(grad_a2, (g * f2).sum(), atol=1e-6)

    # Hessiana mista d^2 L / (d a1 d w1) via autograd sobre grad_a1
    hess_mixed = torch.autograd.grad(grad_a1, w1, retain_graph=True)[0]
    # Formula analitica: <G, dF1 / dW1> = grad de <G, F1> em relacao a w1
    expected_mixed = torch.autograd.grad((g * f1).sum(), w1)[0]
    assert torch.allclose(hess_mixed, expected_mixed, atol=1e-6)
    assert hess_mixed.abs().max().item() > 1e-3
    print("  [OK] verify_ex_cap09_04")


def verify_ex_cap09_05() -> None:
    """Valida Exercicio 5: cone visual e erro minimo sem vies vs. com vies."""
    u = np.array([[0.8, 0.6], [0.8, -0.6], [1.0, 0.0]])
    y = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])

    # Normas unitarias
    assert np.allclose(np.linalg.norm(u, axis=1), 1.0)

    # Sem vies: W*
    w_nobias_t, _, _, _ = np.linalg.lstsq(u, y, rcond=None)
    w_nobias = w_nobias_t.T
    expected_w = np.array([[0.0, 5.0 / 3.0], [25.0 / 57.0, 0.0]])
    assert np.allclose(w_nobias, expected_w, atol=1e-12)
    err_nobias = float(np.sum((u @ w_nobias.T - y) ** 2))
    assert math.isclose(err_nobias, 32.0 / 57.0, rel_tol=1e-12)

    # Com vies: erro exatamente 0
    w_aff = np.array([[0.0, 5.0 / 3.0], [5.0, 0.0]])
    b_aff = np.array([0.0, -4.0])
    pred_aff = u @ w_aff.T + b_aff
    assert np.allclose(pred_aff, y, atol=1e-12)
    print("  [OK] verify_ex_cap09_05")


def verify_codewalk_standalone() -> None:
    """Extrai e executa isoladamente todo codewalk executable: true em cap09.yaml."""
    yaml_path = Path(__file__).resolve().parent.parent / "chapters" / "cap09.yaml"
    lines = yaml_path.read_text(encoding="utf-8").splitlines()
    code_blocks = []
    i = 0
    while i < len(lines):
        if lines[i].strip() == "executable: true":
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("code: |"):
                j += 1
            j += 1
            indent = len(lines[j]) - len(lines[j].lstrip(" "))
            block = []
            while j < len(lines):
                line = lines[j]
                if line.strip() == "":
                    block.append("")
                elif len(line) - len(line.lstrip(" ")) >= indent:
                    block.append(line[indent:])
                else:
                    break
                j += 1
            code_blocks.append("\n".join(block))
            i = j
        else:
            i += 1
    assert len(code_blocks) == 1, f"Esperado 1 codewalk executavel, encontrados {len(code_blocks)}"
    res = subprocess.run([sys.executable, "-c", code_blocks[0]], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Codewalk cap09 falhou:\n{res.stderr}\n{res.stdout}"
    print(f"  [OK] verify_codewalk_standalone -> {res.stdout.strip()}")


if __name__ == "__main__":
    print("Executando verificacao completa do cap09...")
    verify_worked_example_9_1()
    verify_ex_cap09_01()
    verify_ex_cap09_02()
    verify_ex_cap09_03()
    verify_ex_cap09_04()
    verify_ex_cap09_05()
    verify_codewalk_standalone()
    print("Todos os testes do cap09 passaram com sucesso!")
