"""Verificação computacional do Capítulo 06: MHA e decomposição de circuitos QK e OV.

Valida 100% dos exemplos trabalhados, tabela de custos, código executável e
soluções dos exercícios do arquivo chapters/cap06.yaml.
"""

import math
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
import yaml


def test_worked_example_6_1() -> None:
    """Valida Exemplo 6.1: igualdade concatenação + W_O vs. soma de circuitos QK/OV."""
    X = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    W_Q1 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    W_K1 = W_Q1.clone()
    W_V1 = W_Q1.clone()
    W_O1 = torch.tensor([[1.0, 0.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float64)

    W_Q2 = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    W_K2 = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    W_V2 = W_Q2.clone()
    W_O2 = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.5, 0.0, 0.0, 1.0]], dtype=torch.float64)

    mask = torch.triu(torch.full((3, 3), float("-inf"), dtype=torch.float64), diagonal=1)
    dk = 2.0

    A1 = torch.softmax((X @ W_Q1 @ W_K1.T @ X.T) / math.sqrt(dk) + mask, dim=-1)
    A2 = torch.softmax((X @ W_Q2 @ W_K2.T @ X.T) / math.sqrt(dk) + mask, dim=-1)
    O1 = A1 @ (X @ W_V1)
    O2 = A2 @ (X @ W_V2)

    W_O = torch.cat([W_O1, W_O2], dim=0)
    Y_concat = torch.cat([O1, O2], dim=-1) @ W_O

    Y1 = A1 @ X @ (W_V1 @ W_O1)
    Y2 = A2 @ X @ (W_V2 @ W_O2)
    Y_sum = Y1 + Y2

    assert torch.allclose(Y_concat, Y_sum, atol=1e-12)
    assert math.isclose(A1[1, 1].item(), 0.669762, abs_tol=1e-6)
    assert math.isclose(A2[1, 0].item(), 0.669762, abs_tol=1e-6)
    assert math.isclose(Y_sum[1, 0].item(), 0.495358, abs_tol=1e-6)
    assert math.isclose(Y_sum[2, 0].item(), 0.918412, abs_tol=1e-6)
    assert math.isclose(Y_sum[2, 3].item(), 0.709206, abs_tol=1e-6)
    assert int(torch.linalg.matrix_rank(W_V1 @ W_O1).item()) == 2
    assert int(torch.linalg.matrix_rank(W_V2 @ W_O2).item()) == 2
    print("[Ex Trab 6.1] Igualdade concatenação vs. circuitos QK/OV validada.")


def test_worked_example_6_2() -> None:
    """Valida Exemplo 6.2 e Tabela 6.1: parâmetros, FLOPs e T* = 2d no modelo-7B."""
    d, L = 4_096, 32
    params_layer = 4 * d * d
    params_all = L * params_layer
    assert params_layer == 67_108_864
    assert params_all == 2_147_483_648

    expected_rows = [
        (2_048, 274.878, 68.719, 343.597, 20.00),
        (8_192, 1099.512, 1099.512, 2199.023, 50.00),
        (16_384, 2199.023, 4398.047, 6597.070, 66.67),
        (32_768, 4398.047, 17592.186, 21990.233, 80.00),
    ]
    for T, exp_proj, exp_attn, exp_tot, exp_pct in expected_rows:
        proj_gf = (8 * T * d * d) / 1e9
        attn_gf = (4 * T * T * d) / 1e9
        tot_gf = proj_gf + attn_gf
        pct = 100.0 * attn_gf / tot_gf
        assert math.isclose(proj_gf, exp_proj, abs_tol=1e-3)
        assert math.isclose(attn_gf, exp_attn, abs_tol=1e-3)
        assert math.isclose(tot_gf, exp_tot, abs_tol=1e-3)
        assert math.isclose(pct, exp_pct, abs_tol=1e-2)

    t_star = 2 * d
    assert t_star == 8_192
    assert 4 * t_star * t_star * d == 8 * t_star * d * d
    print("[Ex Trab 6.2] Parâmetros, Tabela FLOPs e T* = 8192 validados.")


def test_ex_6_1() -> None:
    """Valida Exercício 6.1 (warmup): shapes e parâmetros simétricos vs. assimétricos."""
    d, H, dk, dv_sym, dv_asym = 512, 8, 64, 64, 32
    p_sym = 4 * d * d
    p_asym = d * (H * dk) + d * (H * dk) + d * (H * dv_asym) + (H * dv_asym) * d
    assert p_sym == 1_048_576
    assert p_asym == 786_432
    assert math.isclose(p_asym / p_sym, 0.75, abs_tol=1e-12)
    print(f"[Ex 6.1] p_sym={p_sym:,}, p_asym={p_asym:,} validados.")


def test_ex_6_2() -> None:
    """Valida Exercício 6.2 (fading): projeto construtivo de duas cabeças OV."""
    W_V1 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    W_O1 = torch.tensor([[0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 2.0]], dtype=torch.float64)
    W_V2 = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    W_O2 = torch.tensor([[1.0, 1.0, 0.0, 0.0], [-1.0, 1.0, 0.0, 0.0]], dtype=torch.float64)

    W_OV1 = W_V1 @ W_O1
    W_OV2 = W_V2 @ W_O2
    W_O = torch.cat([W_O1, W_O2], dim=0)

    X = torch.tensor([[1.0, 2.0, 3.0, 1.0], [0.0, 1.0, 4.0, 2.0]], dtype=torch.float64)
    A1 = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    A2 = torch.eye(2, dtype=torch.float64)

    Y_sum = A1 @ X @ W_OV1 + A2 @ X @ W_OV2
    Y_concat = torch.cat([A1 @ X @ W_V1, A2 @ X @ W_V2], dim=-1) @ W_O
    expected = torch.tensor([[2.0, 4.0, 2.0, 4.0], [2.0, 6.0, 2.0, 4.0]], dtype=torch.float64)

    assert torch.allclose(Y_sum, expected, atol=1e-12)
    assert torch.allclose(Y_concat, expected, atol=1e-12)
    assert int(torch.linalg.matrix_rank(W_OV1).item()) == 2
    assert int(torch.linalg.matrix_rank(W_OV2).item()) == 2
    assert int(torch.linalg.matrix_rank(W_OV1 + W_OV2).item()) == 4
    print("[Ex 6.2] Projeto construtivo de circuitos OV validado.")


def test_ex_6_3() -> None:
    """Valida Exercício 6.3 (engineering): bug view sem transpose, causalidade e permutação."""
    B, T, H, dk = 1, 4, 2, 2
    d = H * dk
    X = torch.tensor(
        [[[1.0, 1.0, 10.0, 10.0], [2.0, 2.0, 20.0, 20.0], [3.0, 3.0, 30.0, 30.0], [4.0, 4.0, 40.0, 40.0]]],
        dtype=torch.float64,
    )
    Q_good = X.view(B, T, H, dk).transpose(1, 2)
    Q_bad = X.view(B, H, T, dk)

    assert torch.allclose(Q_bad[0, 0, 2], torch.tensor([2.0, 2.0], dtype=torch.float64))
    assert torch.allclose(Q_bad[0, 1, 0], torch.tensor([3.0, 3.0], dtype=torch.float64))
    assert torch.allclose(Q_good[0, 0, 2], torch.tensor([3.0, 3.0], dtype=torch.float64))

    torch.manual_seed(9)
    W_Q = torch.randn(d, d, dtype=torch.float64)
    W_K = torch.randn(d, d, dtype=torch.float64)
    W_V = torch.randn(d, d, dtype=torch.float64)
    W_O = torch.randn(d, d, dtype=torch.float64)
    mask = torch.triu(torch.full((T, T), float("-inf"), dtype=torch.float64), diagonal=1)

    def mha_fn(inp: torch.Tensor, buggy: bool = False) -> torch.Tensor:
        if buggy:
            q = (inp @ W_Q).view(B, H, T, dk)
            k = (inp @ W_K).view(B, H, T, dk)
            v = (inp @ W_V).view(B, H, T, dk)
            a = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(dk) + mask, dim=-1)
            o = (a @ v).transpose(1, 2).contiguous().view(B, T, d)
            return o @ W_O
        q = (inp @ W_Q).view(B, T, H, dk).transpose(1, 2)
        k = (inp @ W_K).view(B, T, H, dk).transpose(1, 2)
        v = (inp @ W_V).view(B, T, H, dk).transpose(1, 2)
        a = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(dk) + mask, dim=-1)
        o = (a @ v).transpose(1, 2).contiguous().view(B, T, d)
        return o @ W_O

    X_pert = X.clone()
    X_pert[:, -1, :] += 100.0
    # Correto preserva causalidade estrita
    assert torch.allclose(mha_fn(X, False)[:, :-1, :], mha_fn(X_pert, False)[:, :-1, :], atol=1e-12)
    # Buggy vaza o último token (t=4) na posição anterior t=3 (índice 2)!
    leak_norm = (mha_fn(X, True)[0, 2] - mha_fn(X_pert, True)[0, 2]).norm().item()
    assert math.isclose(leak_norm, 25.3617, abs_tol=1e-3), f"Obtido {leak_norm}"
    # E perturbar t=3 (índice 2) vaza na própria posição t=1 (índice 0)!
    X_pert_mid = X.clone()
    X_pert_mid[:, 2, :] += 100.0
    leak_pos0 = (mha_fn(X, True)[0, 0] - mha_fn(X_pert_mid, True)[0, 0]).norm().item()
    assert leak_pos0 > 1.0

    # Invariância à permutação de cabeças (troca 0 <-> 1)
    perm = [2, 3, 0, 1]
    W_Qp, W_Kp, W_Vp, W_Op = W_Q[:, perm], W_K[:, perm], W_V[:, perm], W_O[perm, :]
    q_p = (X @ W_Qp).view(B, T, H, dk).transpose(1, 2)
    k_p = (X @ W_Kp).view(B, T, H, dk).transpose(1, 2)
    v_p = (X @ W_Vp).view(B, T, H, dk).transpose(1, 2)
    a_p = torch.softmax((q_p @ k_p.transpose(-2, -1)) / math.sqrt(dk) + mask, dim=-1)
    Y_p = (a_p @ v_p).transpose(1, 2).contiguous().view(B, T, d) @ W_Op
    assert torch.allclose(mha_fn(X, False), Y_p, atol=1e-12)
    print(f"[Ex 6.3] Bug de vazamento (norma={leak_norm:.2f}), causalidade e permutação validados.")


def test_ex_6_4() -> None:
    """Valida Exercício 6.4 (proof): simetrias de calibre e posto cheio de sum W_OV."""
    torch.manual_seed(15)
    T, d, H = 4, 8, 4
    dk = dv = d // H
    X = torch.randn(T, d, dtype=torch.float64)
    W_Q = torch.randn(H, d, dk, dtype=torch.float64)
    W_K = torch.randn(H, d, dk, dtype=torch.float64)
    W_V = torch.randn(H, d, dv, dtype=torch.float64)
    W_O = torch.randn(H, dv, d, dtype=torch.float64)
    mask = torch.triu(torch.full((T, T), float("-inf"), dtype=torch.float64), diagonal=1)

    def eval_mha(wq, wk, wv, wo):
        y = torch.zeros(T, d, dtype=torch.float64)
        for h in range(H):
            a = torch.softmax((X @ wq[h] @ wk[h].T @ X.T) / math.sqrt(dk) + mask, dim=-1)
            y = y + a @ X @ wv[h] @ wo[h]
        return y

    W_Qt, W_Kt, W_Vt, W_Ot = [], [], [], []
    for h in range(H):
        R = torch.randn(dk, dk, dtype=torch.float64) + 2.0 * torch.eye(dk, dtype=torch.float64)
        P = torch.randn(dv, dv, dtype=torch.float64) + 2.0 * torch.eye(dv, dtype=torch.float64)
        W_Qt.append(W_Q[h] @ R)
        W_Kt.append(W_K[h] @ torch.linalg.inv(R).T)
        W_Vt.append(W_V[h] @ P)
        W_Ot.append(torch.linalg.inv(P) @ W_O[h])

    Y_orig = eval_mha(W_Q, W_K, W_V, W_O)
    Y_gauge = eval_mha(W_Qt, W_Kt, W_Vt, W_Ot)
    assert torch.allclose(Y_orig, Y_gauge, atol=1e-11)

    # Soma dos circuitos OV = W_V_all @ W_O_all e posto cheio
    W_V_all = torch.cat([W_V[h] for h in range(H)], dim=1)
    W_O_all = torch.cat([W_O[h] for h in range(H)], dim=0)
    sum_ov = sum(W_V[h] @ W_O[h] for h in range(H))
    assert torch.allclose(sum_ov, W_V_all @ W_O_all, atol=1e-12)
    assert int(torch.linalg.matrix_rank(sum_ov).item()) == d
    print("[Ex 6.4] Simetria de calibre e posto cheio de sum W_OV validados.")


def test_ex_6_5() -> None:
    """Valida Exercício 6.5 (interleaved): gradientes analíticos da MHA vs. autograd."""
    torch.manual_seed(11)
    T, d, H, dk = 4, 6, 3, 2
    X = torch.randn(T, d, dtype=torch.float64, requires_grad=True)
    W_Q = torch.randn(H, d, dk, dtype=torch.float64)
    W_K = torch.randn(H, d, dk, dtype=torch.float64)
    W_V = torch.randn(H, d, dk, dtype=torch.float64)
    W_O = torch.randn(H, dk, d, dtype=torch.float64, requires_grad=True)
    G_Y = torch.randn(T, d, dtype=torch.float64)
    mask = torch.triu(torch.full((T, T), float("-inf"), dtype=torch.float64), diagonal=1)

    Y = torch.zeros(T, d, dtype=torch.float64)
    Os, As, Qs, Ks, Vs = [], [], [], [], []
    for h in range(H):
        Qh, Kh, Vh = X @ W_Q[h], X @ W_K[h], X @ W_V[h]
        Ah = torch.softmax((Qh @ Kh.T) / math.sqrt(dk) + mask, dim=-1)
        Oh = Ah @ Vh
        Y = Y + Oh @ W_O[h]
        Os.append(Oh.detach())
        As.append(Ah.detach())
        Qs.append(Qh.detach())
        Ks.append(Kh.detach())
        Vs.append(Vh.detach())

    (Y * G_Y).sum().backward()

    G_X_man = torch.zeros_like(X)
    G_WO_man = torch.zeros_like(W_O)
    for h in range(H):
        G_WO_man[h] = Os[h].T @ G_Y
        G_Oh = G_Y @ W_O[h].detach().T
        G_Vh = As[h].T @ G_Oh
        G_Ah = G_Oh @ Vs[h].T
        ch = (G_Ah * As[h]).sum(dim=-1, keepdim=True)
        G_Sh = As[h] * (G_Ah - ch)
        G_Qh = (G_Sh @ Ks[h]) / math.sqrt(dk)
        G_Kh = (G_Sh.T @ Qs[h]) / math.sqrt(dk)
        G_X_man = G_X_man + G_Qh @ W_Q[h].T + G_Kh @ W_K[h].T + G_Vh @ W_V[h].T

    assert torch.allclose(G_WO_man, W_O.grad, atol=1e-12)
    assert torch.allclose(G_X_man, X.grad, atol=1e-12)
    print("[Ex 6.5] Retropropagação analítica da MHA validada contra autograd.")


def test_codewalks_from_yaml() -> None:
    """Extrai e executa todos os codewalks com executable=True em chapters/cap06.yaml."""
    cap_path = Path(__file__).resolve().parent.parent / "chapters" / "cap06.yaml"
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
    assert executed >= 1, "Esperava pelo menos 1 codewalk executável em cap06.yaml"


if __name__ == "__main__":
    test_worked_example_6_1()
    test_worked_example_6_2()
    test_ex_6_1()
    test_ex_6_2()
    test_ex_6_3()
    test_ex_6_4()
    test_ex_6_5()
    test_codewalks_from_yaml()
    print("ALL CAP06 VERIFICATION CHECKS PASSED.")
