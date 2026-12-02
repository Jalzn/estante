"""Verificação computacional do Capítulo 07: MQA, GQA e MLA (absorção e Decoupled RoPE).

Valida 100% dos exemplos trabalhados, gráfico chart, tabela, código executável e
soluções dos exercícios do arquivo chapters/cap07.yaml.
"""

import math
from pathlib import Path
import subprocess
import sys
import torch
import yaml


def test_chart_and_table_modelo7b() -> None:
    """Valida a série do gráfico cap07-chart-kv-cache-variantes e a tabela de variantes."""
    L, H, dk, b = 32, 32, 128, 2
    dc, dR = 512, 64

    bytes_mha = 2 * L * 32 * dk * b
    bytes_gqa8 = 2 * L * 8 * dk * b
    bytes_gqa4 = 2 * L * 4 * dk * b
    bytes_mla = L * (dc + dR) * b
    bytes_mqa = 2 * L * 1 * dk * b

    expected_kib = [
        bytes_mha / 1024.0,
        bytes_gqa8 / 1024.0,
        bytes_gqa4 / 1024.0,
        bytes_mla / 1024.0,
        bytes_mqa / 1024.0,
    ]
    assert expected_kib == [512.0, 128.0, 64.0, 36.0, 16.0]

    # Confere diretamente contra os valores declarados no bloco chart do cap07.yaml
    cap_path = Path(__file__).resolve().parent.parent / "chapters" / "cap07.yaml"
    doc = yaml.safe_load(cap_path.read_text(encoding="utf-8"))
    chart_blocks = [
        blk for blk in doc["blocks"] if blk.get("id") == "cap07-chart-kv-cache-variantes"
    ]
    assert len(chart_blocks) == 1
    assert chart_blocks[0]["series"][0]["values"] == expected_kib

    # Confere compressões e memória em 8192 tokens + B_max em 16 GiB
    assert math.isclose(bytes_mha / bytes_mla, 512.0 / 36.0, rel_tol=1e-12)
    assert math.isclose(bytes_mha / bytes_mla, 14.222222, abs_tol=1e-5)
    assert math.isclose((bytes_mha * 8192) / (1024 ** 3), 4.0, abs_tol=1e-12)
    assert math.isclose((bytes_gqa8 * 8192) / (1024 ** 3), 1.0, abs_tol=1e-12)
    assert math.isclose((bytes_gqa4 * 8192) / (1024 ** 3), 0.5, abs_tol=1e-12)
    assert math.isclose((bytes_mla * 8192) / (1024 ** 3), 0.28125, abs_tol=1e-12)
    assert math.isclose((bytes_mqa * 8192) / (1024 ** 3), 0.125, abs_tol=1e-12)
    print("[Chart & Tabela 7.1] Valores KiB/token e tabela comparativa validados.")


def test_worked_example_7_1() -> None:
    """Valida Exemplo 7.1: dupla absorção matricial na MLA (T=3, d=4, d_c=2)."""
    X = torch.tensor(
        [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    W_DKV = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float64
    )
    W_Q = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 1.0]], dtype=torch.float64
    )
    W_UK = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    W_UV = torch.tensor([[1.0, 0.0], [1.0, 2.0]], dtype=torch.float64)
    W_O = torch.tensor(
        [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, -1.0]], dtype=torch.float64
    )

    C_KV = X @ W_DKV
    K_C = C_KV @ W_UK
    V_C = C_KV @ W_UV
    q3 = X[2:3] @ W_Q

    W_Q_tilde = W_Q @ W_UK.T
    W_O_tilde = W_UV @ W_O
    q3_tilde = X[2:3] @ W_Q_tilde

    assert torch.allclose(q3, torch.tensor([[1.0, 2.0]], dtype=torch.float64))
    assert torch.allclose(q3_tilde, torch.tensor([[3.0, 2.0]], dtype=torch.float64))

    s3_exp = (q3 @ K_C.T) / math.sqrt(2.0)
    s3_abs = (q3_tilde @ C_KV.T) / math.sqrt(2.0)
    assert torch.allclose(s3_exp, s3_abs, atol=1e-12)
    assert torch.allclose(q3 @ K_C.T, torch.tensor([[6.0, 4.0, 7.0]], dtype=torch.float64))

    a3 = torch.softmax(s3_abs, dim=-1)
    u3 = a3 @ C_KV
    y3_exp = (a3 @ V_C) @ W_O
    y3_abs = u3 @ W_O_tilde

    assert torch.allclose(y3_exp, y3_abs, atol=1e-12)
    assert math.isclose(a3[0, 0].item(), 0.305695, abs_tol=1e-6)
    assert math.isclose(a3[0, 1].item(), 0.074320, abs_tol=1e-6)
    assert math.isclose(a3[0, 2].item(), 0.619985, abs_tol=1e-6)
    assert math.isclose(u3[0, 0].item(), 1.231376, abs_tol=1e-6)
    assert math.isclose(u3[0, 1].item(), 1.388609, abs_tol=1e-6)
    assert math.isclose(y3_abs[0, 0].item(), 2.619985, abs_tol=1e-6)
    assert math.isclose(y3_abs[0, 1].item(), 2.777219, abs_tol=1e-6)
    assert math.isclose(y3_abs[0, 3].item(), -2.777219, abs_tol=1e-6)
    print("[Ex Trab 7.1] Dupla absorção matricial na MLA validada.")


def test_worked_example_7_2() -> None:
    """Valida Exemplo 7.2: lote máximo B_max em 16 GiB com T=8192 no modelo-7B."""
    budget = 16 * (1024 ** 3)
    T = 8_192
    b_mha = budget // (512 * 1024 * T)
    b_gqa8 = budget // (128 * 1024 * T)
    b_mla = budget // (36 * 1024 * T)
    assert b_mha == 4
    assert b_gqa8 == 16
    assert b_mla == 56
    print(f"[Ex Trab 7.2] B_max(16 GiB, T=8192): MHA={b_mha}, GQA-8={b_gqa8}, MLA={b_mla}.")


def test_ex_7_1() -> None:
    """Valida Exercício 7.1 (warmup): KV cache em BF16 vs. FP8 para T=4096."""
    T = 4_096
    for kib, exp_bf16, exp_fp8 in [
        (512.0, 2.0, 1.0),
        (128.0, 0.5, 0.25),
        (36.0, 9.0 / 64.0, 9.0 / 128.0),
        (16.0, 1.0 / 16.0, 1.0 / 32.0),
    ]:
        gib_bf16 = (kib * T) / (1024 ** 2)
        gib_fp8 = gib_bf16 / 2.0
        assert math.isclose(gib_bf16, exp_bf16, abs_tol=1e-12)
        assert math.isclose(gib_fp8, exp_fp8, abs_tol=1e-12)
    assert math.isclose(2.0 / (9.0 / 128.0), 28.444444, abs_tol=1e-5)
    print("[Ex 7.1] KV cache BF16/FP8 para T=4096 validado.")


def test_ex_7_2() -> None:
    """Valida Exercício 7.2 (fading): uptraining MHA (H=4) -> GQA-2."""
    q_heads = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]], dtype=torch.float64
    )
    k_t1 = torch.tensor(
        [[2.0, 0.0], [0.0, 2.0], [2.0, 2.0], [2.0, 0.0]], dtype=torch.float64
    )
    k_t2 = torch.tensor(
        [[0.0, 2.0], [2.0, 0.0], [0.0, 0.0], [0.0, 2.0]], dtype=torch.float64
    )

    kg1_t1, kg1_t2 = 0.5 * (k_t1[0] + k_t1[1]), 0.5 * (k_t2[0] + k_t2[1])
    kg2_t1, kg2_t2 = 0.5 * (k_t1[2] + k_t1[3]), 0.5 * (k_t2[2] + k_t2[3])
    assert torch.allclose(kg1_t1, torch.tensor([1.0, 1.0], dtype=torch.float64))
    assert torch.allclose(kg1_t2, torch.tensor([1.0, 1.0], dtype=torch.float64))
    assert torch.allclose(kg2_t1, torch.tensor([2.0, 1.0], dtype=torch.float64))
    assert torch.allclose(kg2_t2, torch.tensor([0.0, 1.0], dtype=torch.float64))

    for h in [0, 1]:
        s_mha = torch.tensor([q_heads[h] @ k_t1[h], q_heads[h] @ k_t2[h]]) / math.sqrt(2.0)
        s_gqa = torch.tensor([q_heads[h] @ kg1_t1, q_heads[h] @ kg1_t2]) / math.sqrt(2.0)
        assert math.isclose(torch.softmax(s_mha, dim=0)[0].item(), 0.8044, abs_tol=1e-4)
        assert math.isclose(torch.softmax(s_gqa, dim=0)[0].item(), 0.5000, abs_tol=1e-12)

    for h in [2, 3]:
        s_mha = torch.tensor([q_heads[h] @ k_t1[h], q_heads[h] @ k_t2[h]]) / math.sqrt(2.0)
        s_gqa = torch.tensor([q_heads[h] @ kg2_t1, q_heads[h] @ kg2_t2]) / math.sqrt(2.0)
        assert math.isclose(torch.softmax(s_mha, dim=0)[0].item(), 0.9442, abs_tol=1e-4)
        assert math.isclose(torch.softmax(s_gqa, dim=0)[0].item(), 0.8044, abs_tol=1e-4)
    print("[Ex 7.2] Inicialização de uptraining MHA -> GQA-2 validada.")


def test_ex_7_3() -> None:
    """Valida Exercício 7.3 (engineering): parâmetros e razão de FLOPs da MLA."""
    d, H, dk, dc, dR = 4_096, 32, 128, 512, 64
    p_mha = 4 * d * d
    p_gqa8 = 2 * d * d + 2 * d * (8 * dk)
    p_mla = (
        d * (H * dk)
        + d * (H * dR)
        + d * dc
        + d * dR
        + dc * (H * dk)
        + dc * (H * dk)
        + (H * dk) * d
    )
    assert p_mha == 67_108_864
    assert p_gqa8 == 41_943_040
    assert p_mla == 48_496_640
    assert math.isclose(100.0 * p_gqa8 / p_mha, 62.50, abs_tol=1e-6)
    assert math.isclose(100.0 * p_mla / p_mha, 72.265625, abs_tol=1e-6)

    # FLOPs de decode dependentes de t (fator 4*H*t)
    naive_factor = dk * (dc + 1)  # 65_664
    absorbed_factor = dc + 0.5 * dR  # 544
    mha_factor = dk  # 128
    assert naive_factor == 65_664
    assert absorbed_factor == 544.0
    assert math.isclose(naive_factor / absorbed_factor, 120.705882, abs_tol=1e-4)
    assert math.isclose(absorbed_factor / mha_factor, 4.25, abs_tol=1e-12)
    print("[Ex 7.3] Parâmetros e FLOPs de decode da MLA validados.")


def test_ex_7_4() -> None:
    """Valida Exercício 7.4 (proof): circuitos QK/OV efetivos na MLA e seus postos."""
    torch.manual_seed(33)
    T, d, H, dk, dv, dc = 20, 16, 4, 4, 4, 6
    W_DKV = torch.randn(d, dc, dtype=torch.float64)
    W_Q = torch.randn(H, d, dk, dtype=torch.float64)
    W_UK = torch.randn(H, dc, dk, dtype=torch.float64)
    W_UV = torch.randn(H, dc, dv, dtype=torch.float64)
    W_O = torch.randn(H, dv, d, dtype=torch.float64)

    W_QK_eff = [W_Q[h] @ W_UK[h].T @ W_DKV.T for h in range(H)]
    W_OV_eff = [W_DKV @ W_UV[h] @ W_O[h] for h in range(H)]

    for h in range(H):
        assert int(torch.linalg.matrix_rank(W_QK_eff[h]).item()) <= min(dk, dc)
        assert int(torch.linalg.matrix_rank(W_OV_eff[h]).item()) == min(dv, dc)

    sum_ov = sum(W_OV_eff)
    assert int(torch.linalg.matrix_rank(sum_ov).item()) == dc
    assert dc < d

    # Verifica igualdade das saídas e posto cheio das saídas geradas com pesos A^(h) distintos
    X = torch.randn(T, d, dtype=torch.float64)
    C_KV = X @ W_DKV
    Y_abs = torch.zeros(T, d, dtype=torch.float64)
    Y_circ = torch.zeros(T, d, dtype=torch.float64)
    mask = torch.triu(torch.full((T, T), float("-inf"), dtype=torch.float64), diagonal=1)
    for h in range(H):
        s_abs = (X @ (W_Q[h] @ W_UK[h].T) @ C_KV.T) / math.sqrt(dk) + mask
        s_circ = (X @ W_QK_eff[h] @ X.T) / math.sqrt(dk) + mask
        assert torch.allclose(s_abs, s_circ, atol=1e-11)
        a_h = torch.softmax(s_abs, dim=-1)
        Y_abs = Y_abs + (a_h @ C_KV) @ (W_UV[h] @ W_O[h])
        Y_circ = Y_circ + a_h @ X @ W_OV_eff[h]
    assert torch.allclose(Y_abs, Y_circ, atol=1e-11)
    assert int(torch.linalg.matrix_rank(Y_abs).item()) == d
    print("[Ex 7.4] Circuitos QK/OV efetivos na MLA e postos validados.")


def test_ex_7_5() -> None:
    """Valida Exercício 7.5 (interleaved): orçamento integrado em português no modelo-7B."""
    V, d, L = 128_256, 4_096, 32
    B, words, fert = 8, 5_000, 1.12
    T = int(round(words * fert))
    assert T == 5_600
    assert B * T == 44_800

    emb_unemb_gib = (2 * V * d * 2) / (1024 ** 3)
    attn_mha_gib = (L * 4 * d * d * 2) / (1024 ** 3)
    kv_mha_gib = (B * T * 512) / (1024 ** 2)
    kv_gqa8_gib = (B * T * 128) / (1024 ** 2)
    kv_mla_gib = (B * T * 36) / (1024 ** 2)

    assert math.isclose(emb_unemb_gib, 1.95703125, abs_tol=1e-6)
    assert math.isclose(attn_mha_gib, 4.0, abs_tol=1e-12)
    assert math.isclose(kv_mha_gib, 21.875, abs_tol=1e-12)
    assert math.isclose(kv_gqa8_gib, 5.46875, abs_tol=1e-12)
    assert math.isclose(kv_mla_gib, 1.5380859375, abs_tol=1e-6)
    assert kv_mla_gib < emb_unemb_gib
    print(
        f"[Ex 7.5] Emb+Unemb={emb_unemb_gib:.4f} GiB, Attn32L={attn_mha_gib:.4f} GiB, "
        f"KV(MHA={kv_mha_gib:.4f}, GQA8={kv_gqa8_gib:.4f}, MLA={kv_mla_gib:.4f} GiB)."
    )


def test_codewalks_from_yaml() -> None:
    """Extrai e executa todos os codewalks com executable=True em chapters/cap07.yaml."""
    cap_path = Path(__file__).resolve().parent.parent / "chapters" / "cap07.yaml"
    doc = yaml.safe_load(cap_path.read_text(encoding="utf-8"))
    executed = 0
    for block in doc.get("blocks", []):
        if block.get("type") == "codewalk" and block.get("executable") is True:
            proc = subprocess.run(
                [sys.executable, "-c", block["code"]],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, (
                f"Codewalk {block.get('id')} falhou:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
            executed += 1
            print(f"[Codewalk {block.get('id')}] OK -> {proc.stdout.strip()}")
    assert executed >= 1, "Esperava pelo menos 1 codewalk executável em cap07.yaml"


if __name__ == "__main__":
    test_chart_and_table_modelo7b()
    test_worked_example_7_1()
    test_worked_example_7_2()
    test_ex_7_1()
    test_ex_7_2()
    test_ex_7_3()
    test_ex_7_4()
    test_ex_7_5()
    test_codewalks_from_yaml()
    print("ALL CAP07 VERIFICATION CHECKS PASSED.")
