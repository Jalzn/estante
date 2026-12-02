"""Verificação computacional do Capítulo 04: Embeddings, Unembedding e Geometria.

Valida 100% dos exemplos trabalhados, checkpoints, código executável e soluções
dos exercícios do arquivo chapters/cap04.yaml.
"""

import math
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


def test_ex_weight_tying_grad() -> None:
    """Valida o Exemplo 4.1: gradiente acoplado com weight tying (V=4, d=2, T=1)."""
    e_mat = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [-1.0, 0.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    h1 = torch.tensor([1.0, 1.0], dtype=torch.float64)
    g1 = torch.tensor([0.2, -0.4], dtype=torch.float64)
    x_idx = 0
    y_idx = 2

    # Forward analítico
    z1 = e_mat @ h1  # [1, 1, 2, -1]
    assert torch.allclose(z1, torch.tensor([1.0, 1.0, 2.0, -1.0], dtype=torch.float64))

    p1 = torch.softmax(z1, dim=0)
    loss_ce = -torch.log(p1[y_idx])

    # Caminho de entrada simulado via produto interno com g1 (d(x_0^T g1)/dE_x = g1)
    x_in = e_mat[x_idx]
    loss_total = loss_ce + torch.dot(x_in, g1)
    loss_total.backward()

    # Gradientes analíticos separados
    grad_in = torch.zeros_like(e_mat)
    grad_in[x_idx] = g1

    e_y = torch.zeros(4, dtype=torch.float64)
    e_y[y_idx] = 1.0
    grad_out = torch.outer(p1 - e_y, h1)

    grad_expected = grad_in + grad_out
    assert torch.allclose(e_mat.grad, grad_expected, atol=1e-12)
    # Propriedade de soma nula das linhas de grad_out
    assert torch.allclose(grad_out.sum(dim=0), torch.zeros(2, dtype=torch.float64), atol=1e-12)

    print("[Ex 4.1] z1 =", z1.detach().numpy().round(4))
    print("[Ex 4.1] p1 =", p1.detach().numpy().round(6))
    print(f"[Ex 4.1] L_ce = {loss_ce.item():.6f}")
    print("[Ex 4.1] grad_out =\n", grad_out.detach().numpy().round(6))
    print("[Ex 4.1] grad_total =\n", grad_expected.detach().numpy().round(6))


def test_ex_modelo7b_params() -> None:
    """Valida o Exemplo 4.2: parâmetros e memória de embedding/unembedding no modelo-7B."""
    v_7b, d_7b = 128_256, 4_096
    params_one = v_7b * d_7b
    params_two = 2 * params_one
    bytes_one_bf16 = params_one * 2
    bytes_two_bf16 = params_two * 2
    mib_one = bytes_one_bf16 / (1024 ** 2)
    gib_one = bytes_one_bf16 / (1024 ** 3)
    gib_two = bytes_two_bf16 / (1024 ** 3)

    assert params_one == 525_336_576
    assert params_two == 1_050_673_152
    assert math.isclose(mib_one, 1002.0, abs_tol=1e-12)
    assert math.isclose(gib_one, 1002.0 / 1024.0, rel_tol=1e-12)

    # Modelo compacto (V=32_000, d=768)
    v_small, d_small = 32_000, 768
    params_small_one = v_small * d_small
    assert params_small_one == 24_576_000

    # Memória de logits em FP32 para B=4, T=2048 no modelo-7B
    b_size, seq_len = 4, 2_048
    logits_elems = b_size * seq_len * v_7b
    logits_bytes_fp32 = logits_elems * 4
    logits_gib_fp32 = logits_bytes_fp32 / (1024 ** 3)
    assert logits_elems == 1_050_673_152
    assert math.isclose(logits_gib_fp32, 3.9140625, rel_tol=1e-12)

    # FLOPs de unembedding por token no modelo-7B
    flops_unembed = 2 * v_7b * d_7b
    assert flops_unembed == 1_050_673_152

    print(
        f"[Ex 4.2] modelo-7B: 1 matriz={params_one:,} ({gib_one:.4f} GiB BF16), "
        f"2 matrizes={params_two:,} ({gib_two:.4f} GiB BF16), "
        f"logits(B=4,T=2048,FP32)={logits_gib_fp32:.4f} GiB"
    )
    print(f"[Ex 4.2] compacto (32k, 768): 1 matriz={params_small_one:,}")


def test_checkpoint_anisotropy() -> None:
    """Valida o Checkpoint 4.2: similaridade de cosseno sob deslocamento comum mu."""
    u1 = np.array([1.0, 0.0, 0.0])
    u2 = np.array([0.0, 1.0, 0.0])
    mu = np.array([0.0, 0.0, 2.0])
    v1 = u1 + mu
    v2 = u2 + mu
    cos_raw = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    assert math.isclose(cos_raw, 0.8, rel_tol=1e-12)
    print(f"[Chk 4.2] cos(v1, v2) = {cos_raw:.4f}")


def test_ex_4_1() -> None:
    """Valida Exercício 1 (warmup): escala sqrt(d) e custo one-hot vs. lookup."""
    d = 64
    v = 50_000
    var_entry = 1.0 / d
    e_norm_sq_raw = d * var_entry
    e_norm_sq_scaled = d * (d * var_entry)
    flops_dense = 2 * v * d

    assert math.isclose(e_norm_sq_raw, 1.0, rel_tol=1e-12)
    assert math.isclose(e_norm_sq_scaled, 64.0, rel_tol=1e-12)
    assert flops_dense == 6_400_000
    print(
        f"[Exercício 1] E[||E_v||^2]={e_norm_sq_raw:.1f}, "
        f"E[||sqrt(d) E_v||^2]={e_norm_sq_scaled:.1f}, FLOPs densos={flops_dense:,}"
    )


def test_ex_4_2() -> None:
    """Valida Exercício 2 (fading): weight tying com V=3, d=2, T=2."""
    e_mat = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 1.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    # Sequência de entrada x = [0, 0], alvos y = [1, 2]
    # Estados ocultos h_1 = [1, 0], h_2 = [0, 1]
    # Gradientes de entrada g_1 = [0.5, -0.5], g_2 = [-0.2, 0.3]
    h = [
        torch.tensor([1.0, 0.0], dtype=torch.float64),
        torch.tensor([0.0, 1.0], dtype=torch.float64),
    ]
    g = [
        torch.tensor([0.5, -0.5], dtype=torch.float64),
        torch.tensor([-0.2, 0.3], dtype=torch.float64),
    ]
    xs = [0, 0]
    ys = [1, 2]

    loss = torch.tensor(0.0, dtype=torch.float64)
    p_list = []
    grad_out_list = []
    for t in range(2):
        z_t = e_mat @ h[t]
        p_t = torch.softmax(z_t, dim=0)
        p_list.append(p_t.detach())
        loss = loss - torch.log(p_t[ys[t]]) + torch.dot(e_mat[xs[t]], g[t])
        e_y = torch.zeros(3, dtype=torch.float64)
        e_y[ys[t]] = 1.0
        grad_out_list.append(torch.outer(p_t.detach() - e_y, h[t]))

    loss.backward()

    grad_in = torch.zeros_like(e_mat)
    for t in range(2):
        grad_in[xs[t]] += g[t]
    grad_out = grad_out_list[0] + grad_out_list[1]
    grad_total = grad_in + grad_out

    assert torch.allclose(e_mat.grad, grad_total, atol=1e-12)
    assert torch.allclose(grad_out.sum(dim=0), torch.zeros(2, dtype=torch.float64), atol=1e-12)

    print("[Exercício 2] p_1 =", p_list[0].numpy().round(6))
    print("[Exercício 2] p_2 =", p_list[1].numpy().round(6))
    print("[Exercício 2] grad_out_1 =\n", grad_out_list[0].numpy().round(6))
    print("[Exercício 2] grad_out_2 =\n", grad_out_list[1].numpy().round(6))
    print("[Exercício 2] grad_in =\n", grad_in.detach().numpy().round(6))
    print("[Exercício 2] grad_total =\n", grad_total.detach().numpy().round(6))


def test_ex_4_3() -> None:
    """Valida Exercício 3 (application): anisotropia e centralização em R^3."""
    vecs = np.array(
        [
            [3.0, 1.0, 0.0],
            [3.0, -1.0, 0.0],
            [3.0, 0.0, 1.0],
            [3.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    mu = vecs.mean(axis=0)
    assert np.allclose(mu, np.array([3.0, 0.0, 0.0]))

    def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    # Brutos
    cos_12_raw = cos_sim(vecs[0], vecs[1])  # (9 - 1) / 10 = 0.80
    cos_13_raw = cos_sim(vecs[0], vecs[2])  # (9 + 0) / 10 = 0.90
    assert math.isclose(cos_12_raw, 0.8, rel_tol=1e-12)
    assert math.isclose(cos_13_raw, 0.9, rel_tol=1e-12)

    # Centralizados
    centered = vecs - mu
    cos_12_cen = cos_sim(centered[0], centered[1])  # -1.0
    cos_13_cen = cos_sim(centered[0], centered[2])  # 0.0
    assert math.isclose(cos_12_cen, -1.0, rel_tol=1e-12)
    assert math.isclose(cos_13_cen, 0.0, abs_tol=1e-12)

    print(
        f"[Exercício 3] brutos: cos(v1,v2)={cos_12_raw:.2f}, cos(v1,v3)={cos_13_raw:.2f} | "
        f"centralizados: cos(v1',v2')={cos_12_cen:.2f}, cos(v1',v3')={cos_13_cen:.2f}"
    )


def test_ex_4_4() -> None:
    """Valida Exercício 4 (diagnosis): weight decay em tokens raros no AdamW."""
    eta = 3e-4
    lam = 0.1
    steps = 10_000
    factor = (1.0 - eta * lam) ** steps
    approx_exp = math.exp(-eta * lam * steps)
    assert math.isclose(factor, 0.7408148869407397, rel_tol=1e-9)
    assert math.isclose(approx_exp, math.exp(-0.3), rel_tol=1e-12)
    # Após 50_000 passos sem aparecer:
    factor_50k = (1.0 - eta * lam) ** 50_000
    assert math.isclose(factor_50k, 0.22312513967618192, rel_tol=1e-9)
    print(
        f"[Exercício 4] K=10k: fator={factor:.4f} (exp(-0.3)={approx_exp:.4f}, queda={(1-factor)*100:.2f}%) | "
        f"K=50k: fator={factor_50k:.4f}"
    )


def test_ex_4_5() -> None:
    """Valida Exercício 5 (interleaved): vocabulário V vs. parâmetros e FLOPs de unembedding."""
    d = 4_096
    v_a, fert_a = 32_000, 1.45
    v_b, fert_b = 128_256, 1.12
    words = 1_000

    params_a = 2 * v_a * d
    params_b = 2 * v_b * d
    assert params_a == 262_144_000
    assert params_b == 1_050_673_152

    tokens_a = int(round(words * fert_a))  # 1450
    tokens_b = int(round(words * fert_b))  # 1120
    assert tokens_a == 1_450
    assert tokens_b == 1_120

    flops_a = tokens_a * 2 * v_a * d
    flops_b = tokens_b * 2 * v_b * d
    ratio_flops = flops_b / flops_a
    # Razão do termo quadrático T^2 da atenção (Cap. 05)
    ratio_t2 = (tokens_b / tokens_a) ** 2

    print(
        f"[Exercício 5] A: 2Vd={params_a:,}, T={tokens_a}, FLOPs_out={flops_a/1e9:.3f} GFLOPs | "
        f"B: 2Vd={params_b:,}, T={tokens_b}, FLOPs_out={flops_b/1e9:.3f} GFLOPs | "
        f"razão FLOPs_out={ratio_flops:.3f}x, razão T^2={ratio_t2:.4f} ({(1-ratio_t2)*100:.2f}% menor)"
    )


def test_pytorch_equivalence() -> None:
    """Valida a equivalência one-hot vs. nn.Embedding e esparsidade de gradiente."""
    torch.manual_seed(42)
    v, d = 10, 4
    emb = nn.Embedding(v, d)
    ids = torch.tensor([1, 4, 1], dtype=torch.long)

    out_lookup = emb(ids)
    one_hot = F.one_hot(ids, num_classes=v).to(emb.weight.dtype)
    out_matmul = one_hot @ emb.weight
    assert torch.allclose(out_lookup, out_matmul, atol=1e-6)

    loss = (out_lookup ** 2).sum()
    loss.backward()
    grad = emb.weight.grad
    assert grad is not None
    present = {1, 4}
    for idx in range(v):
        norm = float(grad[idx].norm().item())
        if idx in present:
            assert norm > 0.0
        else:
            assert norm == 0.0
    print("[PyTorch Eq] Equivalência one-hot vs. nn.Embedding e gradiente esparso confirmados.")


def test_codewalks_executable() -> None:
    """Extrai e executa todos os codewalks executable: true de chapters/cap04.yaml."""
    cap_path = Path(__file__).resolve().parent.parent / "chapters" / "cap04.yaml"
    data = yaml.safe_load(cap_path.read_text(encoding="utf-8"))
    count = 0
    for block in data["blocks"]:
        if block.get("type") == "codewalk" and block.get("executable") is True:
            res = subprocess.run(
                [sys.executable, "-c", block["code"]],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"Codewalk {block.get('id')} falhou: {res.stderr}"
            count += 1
    assert count >= 1
    print(f"[Codewalks] {count} bloco(s) executável(is) de cap04.yaml validado(s) com sucesso.")


if __name__ == "__main__":
    test_ex_weight_tying_grad()
    test_ex_modelo7b_params()
    test_checkpoint_anisotropy()
    test_ex_4_1()
    test_ex_4_2()
    test_ex_4_3()
    test_ex_4_4()
    test_ex_4_5()
    test_pytorch_equivalence()
    test_codewalks_executable()
    print("OK: todas as verificações do Capítulo 04 passaram.")
