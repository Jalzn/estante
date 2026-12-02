"""Verificação computacional do Capítulo 05: SDPA, variância, máscara causal e VJP.

Valida 100% dos teoremas numéricos, exemplos trabalhados, checkpoints, código
executável e soluções dos exercícios do arquivo chapters/cap05.yaml.
"""

import math
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
import yaml


def test_theorem_variance_and_jacobian() -> None:
    """Valida empiricamente Var(q^T k) = d_k e a cota ||J||_F <= 2(1 - a_(1))."""
    rng = np.random.default_rng(2025)
    for dk in [4, 64, 512]:
        q = rng.standard_normal((20_000, dk))
        k = rng.standard_normal((20_000, dk))
        dots = (q * k).sum(axis=1)
        emp_var = float(np.var(dots))
        scaled_var = float(np.var(dots / math.sqrt(dk)))
        assert abs(emp_var - dk) / dk < 0.05, f"dk={dk}: emp_var={emp_var}"
        assert abs(scaled_var - 1.0) < 0.05, f"dk={dk}: scaled_var={scaled_var}"

    # Verifica J = diag(a) - a a^T e cota ||J||_F <= tr(J) <= 2*eps - eps^2 <= 2*eps
    for seq_len in [2, 5, 16]:
        for scale in [0.5, 2.0, 8.0]:
            s = torch.randn(seq_len, dtype=torch.float64) * scale
            s_req = s.clone().requires_grad_(True)
            a = torch.softmax(s_req, dim=0)
            jac_auto = torch.autograd.functional.jacobian(
                lambda x: torch.softmax(x, dim=0), s
            )
            a_det = a.detach()
            jac_closed = torch.diag(a_det) - torch.outer(a_det, a_det)
            assert torch.allclose(jac_auto, jac_closed, atol=1e-12)

            eps = float(1.0 - a_det.max().item())
            frob = float(torch.linalg.norm(jac_closed, ord="fro").item())
            trace_val = float(torch.trace(jac_closed).item())
            assert frob <= trace_val + 1e-12
            assert trace_val <= (2.0 * eps - eps * eps) + 1e-12

            s_sorted = torch.sort(s, descending=True).values
            gap = float((s_sorted[0] - s_sorted[1]).item())
            assert eps <= (seq_len - 1) * math.exp(-gap) + 1e-12

    print("[Teorema 5.1] Variância d_k, Jacobiana e cota 2(1-a_(1)) validados.")


def test_checkpoint_5_1() -> None:
    """Valida Checkpoint 5.1: coordenadas com variância sigma^2 = 2 -> Var(s) = 4."""
    rng = np.random.default_rng(7)
    dk = 128
    sigma = math.sqrt(2.0)
    q = rng.normal(0.0, sigma, size=(30_000, dk))
    k = rng.normal(0.0, sigma, size=(30_000, dk))
    s = (q * k).sum(axis=1) / math.sqrt(dk)
    assert abs(float(np.var(s)) - 4.0) < 0.15
    print(f"[Chk 5.1] Var(s) com sigma^2=2: {np.var(s):.4f} (esperado 4.0)")


def _ex_5_1_tensors():
    Q = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    K = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float64,
    )
    V = torch.tensor(
        [
            [2.0, 0.0],
            [0.0, 2.0],
            [1.0, 1.0],
        ],
        dtype=torch.float64,
    )
    return Q, K, V


def test_worked_example_5_1() -> None:
    """Valida Exemplo 5.1: SDPA causal manual T=3, d_k=4, d_v=2."""
    Q, K, V = _ex_5_1_tensors()
    raw = Q @ K.T
    expected_raw = torch.tensor(
        [[2.0, 1.0, 1.0], [1.0, 1.0, 2.0], [1.0, 2.0, 2.0]], dtype=torch.float64
    )
    assert torch.allclose(raw, expected_raw)

    mask = torch.triu(torch.full((3, 3), float("-inf"), dtype=torch.float64), diagonal=1)
    S = raw / 2.0 + mask
    A = torch.softmax(S, dim=-1)
    O = A @ V

    z3 = 1.0 + 2.0 * math.exp(0.5)
    expected_A = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [1.0 / z3, math.exp(0.5) / z3, math.exp(0.5) / z3],
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(A, expected_A, atol=1e-12)
    assert math.isclose(A[2, 0].item(), 0.232697, abs_tol=1e-6)
    assert math.isclose(A[2, 1].item(), 0.383652, abs_tol=1e-6)
    assert math.isclose(O[2, 0].item(), 0.849045, abs_tol=1e-6)
    assert math.isclose(O[2, 1].item(), 1.150955, abs_tol=1e-6)
    # Invariante de combinação convexa: toda linha de O soma 2
    assert torch.allclose(O.sum(dim=-1), torch.full((3,), 2.0, dtype=torch.float64), atol=1e-12)
    print("[Ex Trab 5.1] A[2] =", np.round(A[2].numpy(), 6), "O[2] =", np.round(O[2].numpy(), 6))


def test_worked_example_5_2() -> None:
    """Valida Exemplo 5.2: VJP completo sobre as matrizes do Exemplo 5.1."""
    Q0, K0, V0 = _ex_5_1_tensors()
    Q = Q0.clone().requires_grad_(True)
    K = K0.clone().requires_grad_(True)
    V = V0.clone().requires_grad_(True)
    G_O = torch.tensor([[0.0, 0.0], [1.0, -1.0], [0.5, 0.5]], dtype=torch.float64)

    mask = torch.triu(torch.full((3, 3), float("-inf"), dtype=torch.float64), diagonal=1)
    S = (Q @ K.T) / 2.0 + mask
    A = torch.softmax(S, dim=-1)
    O = A @ V
    (O * G_O).sum().backward()

    G_V = A.detach().T @ G_O
    G_A = G_O @ V.detach().T
    c = (G_A * A.detach()).sum(dim=-1, keepdim=True)
    G_S = A.detach() * (G_A - c)
    G_Q = (G_S @ K.detach()) / 2.0
    G_K = (G_S.T @ Q.detach()) / 2.0

    assert torch.allclose(G_Q, Q.grad, atol=1e-12)
    assert torch.allclose(G_K, K.grad, atol=1e-12)
    assert torch.allclose(G_V, V.grad, atol=1e-12)

    assert torch.allclose(c, torch.tensor([[0.0], [0.0], [1.0]], dtype=torch.float64), atol=1e-12)
    assert torch.allclose(
        G_S,
        torch.tensor([[0.0, 0.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64),
        atol=1e-12,
    )
    assert torch.allclose(
        G_Q[1], torch.tensor([0.0, -0.5, 0.5, 0.0], dtype=torch.float64), atol=1e-12
    )
    assert torch.allclose(
        G_K[0], torch.tensor([0.0, 0.5, 0.5, 0.0], dtype=torch.float64), atol=1e-12
    )
    assert torch.allclose(
        G_K[1], torch.tensor([0.0, -0.5, -0.5, 0.0], dtype=torch.float64), atol=1e-12
    )
    assert torch.allclose(G_S.sum(dim=-1), torch.zeros(3, dtype=torch.float64), atol=1e-12)
    print("[Ex Trab 5.2] VJP exato validado contra autograd.")


def test_ex_5_1() -> None:
    """Valida Exercício 5.1 (warmup): escalonamento e entropia para T=2, d_k=4."""
    Q = torch.tensor([[2.0, 0.0, 2.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=torch.float64)
    K = torch.tensor([[2.0, 2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    V = torch.eye(2, dtype=torch.float64)
    mask = torch.triu(torch.full((2, 2), float("-inf"), dtype=torch.float64), diagonal=1)

    A_un = torch.softmax(Q @ K.T + mask, dim=-1)
    A_sc = torch.softmax((Q @ K.T) / 2.0 + mask, dim=-1)

    h_un = float(-(A_un[1] * torch.log(A_un[1])).sum().item())
    h_sc = float(-(A_sc[1] * torch.log(A_sc[1])).sum().item())

    assert math.isclose(A_un[1, 0].item(), 0.982014, abs_tol=1e-6)
    assert math.isclose(A_un[1, 1].item(), 0.017986, abs_tol=1e-6)
    assert math.isclose(A_sc[1, 0].item(), 0.880797, abs_tol=1e-6)
    assert math.isclose(A_sc[1, 1].item(), 0.119203, abs_tol=1e-6)
    assert math.isclose(h_un, 0.090095, abs_tol=1e-6)
    assert math.isclose(h_sc, 0.365334, abs_tol=1e-6)
    assert math.isclose(A_un[1, 0].item() * A_un[1, 1].item(), 0.017663, abs_tol=1e-6)
    assert math.isclose(A_sc[1, 0].item() * A_sc[1, 1].item(), 0.104994, abs_tol=1e-6)
    assert torch.allclose(A_un @ V, A_un)
    assert torch.allclose(A_sc @ V, A_sc)
    print(f"[Ex 5.1] H_un={h_un:.6f}, H_sc={h_sc:.6f} validados.")


def test_ex_5_2() -> None:
    """Valida Exercício 5.2 (fading): completamento do VJP causal."""
    Q = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [2.0, 0.0, 2.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    K = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    V = torch.tensor([[1.0, 2.0], [3.0, 0.0], [0.0, 4.0]], dtype=torch.float64, requires_grad=True)
    G_O = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    mask = torch.triu(torch.full((3, 3), float("-inf"), dtype=torch.float64), diagonal=1)

    S = (Q @ K.T) / 2.0 + mask
    A = torch.softmax(S, dim=-1)
    O = A @ V
    (O * G_O).sum().backward()

    G_V = A.detach().T @ G_O
    G_A = G_O @ V.detach().T
    c = (G_A * A.detach()).sum(dim=-1, keepdim=True)
    G_S = A.detach() * (G_A - c)
    G_Q = (G_S @ K.detach()) / 2.0
    G_K = (G_S.T @ Q.detach()) / 2.0

    assert torch.allclose(G_Q, Q.grad, atol=1e-12)
    assert torch.allclose(G_K, K.grad, atol=1e-12)
    assert torch.allclose(G_V, V.grad, atol=1e-12)
    assert math.isclose(c[2, 0].item(), 1.390872, abs_tol=1e-6)
    assert math.isclose(G_S[2, 0].item(), -0.585114, abs_tol=1e-6)
    assert math.isclose(G_S[2, 1].item(), 1.070458, abs_tol=1e-6)
    assert math.isclose(G_S[2, 2].item(), -0.485343, abs_tol=1e-6)
    assert torch.allclose(G_S.sum(dim=-1), torch.zeros(3, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(G_Q[0], torch.zeros(4, dtype=torch.float64), atol=1e-12)
    assert math.isclose(G_Q[2, 2].item(), 0.535229, abs_tol=1e-6)
    assert torch.allclose(G_K[:, 0], G_K[:, 2], atol=1e-12)
    print("[Ex 5.2] VJP completo validado.")


def test_ex_5_3() -> None:
    """Valida Exercício 5.3 (engineering): safe_masked_softmax sem NaN e invariante."""
    def safe_masked_softmax(scores: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
        has_valid = mask_bool.any(dim=-1, keepdim=True)
        safe_scores = scores.masked_fill(~mask_bool, float("-inf"))
        safe_scores = torch.where(has_valid, safe_scores, torch.zeros_like(safe_scores))
        row_max = safe_scores.max(dim=-1, keepdim=True).values
        shifted = safe_scores - row_max
        exp_scores = torch.exp(shifted) * mask_bool.to(scores.dtype)
        denom = exp_scores.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.where(has_valid, exp_scores / denom, torch.zeros_like(scores))

    scores = torch.tensor(
        [[1.0, 2.0, 3.0], [0.5, -0.5, 4.0], [10.0, 20.0, 30.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    mask_bool = torch.tensor(
        [[True, False, False], [True, True, False], [False, False, False]],
        dtype=torch.bool,
    )
    probs = safe_masked_softmax(scores, mask_bool)
    assert not torch.isnan(probs).any()
    assert torch.allclose(probs[2], torch.zeros(3, dtype=torch.float32))
    probs.sum().backward()
    assert not torch.isnan(scores.grad).any()
    assert torch.allclose(scores.grad[2], torch.zeros(3, dtype=torch.float32))

    # Invariância a translação +1000 em float32
    s_shifted = scores.detach() + 1000.0
    probs_shifted = safe_masked_softmax(s_shifted, mask_bool)
    assert torch.allclose(probs.detach(), probs_shifted, atol=1e-6)
    print("[Ex 5.3] safe_masked_softmax sem NaN e invariante a +1000 validado.")


def test_ex_5_4() -> None:
    """Valida Exercício 5.4 (proof): propriedades espectrais da Jacobiana da softmax."""
    rng = np.random.default_rng(123)
    for seq_len in [2, 4, 12, 30]:
        for _ in range(300):
            s = rng.normal(0.0, rng.uniform(0.1, 6.0), size=seq_len)
            s -= s.max()
            a = np.exp(s)
            a /= a.sum()
            J = np.diag(a) - np.outer(a, a)
            eigs = np.linalg.eigvalsh(J)
            assert eigs[0] >= -1e-12
            assert eigs[-1] <= 0.5 + 1e-12
            eps = 1.0 - a.max()
            assert eigs[-1] <= np.trace(J) + 1e-12
            assert np.trace(J) <= (2.0 * eps - eps * eps) + 1e-12

    # Caso T=2: a1 = 0.5 e a1 = 0.99
    for a1 in [0.5, 0.99]:
        a = np.array([a1, 1.0 - a1])
        J = np.diag(a) - np.outer(a, a)
        eigs = np.linalg.eigvalsh(J)
        assert math.isclose(eigs[-1], 2.0 * a1 * (1.0 - a1), abs_tol=1e-12)
    print("[Ex 5.4] Cotas espectrais lambda_max <= 0.5 e tr(J) <= 2*eps validadas.")


def test_ex_5_5() -> None:
    """Valida Exercício 5.5 (interleaved): Embeddings + SDPA + Weight Tying + NLL."""
    E = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    idx_x = [0, 1, 2]
    idx_y = [1, 2, 3]
    X = E[idx_x]
    mask = torch.triu(torch.full((3, 3), float("-inf"), dtype=torch.float64), diagonal=1)
    S = (X @ X.T) / math.sqrt(2.0) + mask
    A = torch.softmax(S, dim=-1)
    O = A @ X
    Z = O @ E.T
    probs = torch.softmax(Z, dim=-1)
    nll_pos = -torch.log(probs[torch.arange(3), idx_y])
    loss = nll_pos.mean()
    loss.backward()

    assert math.isclose(nll_pos[0].item(), 1.917576, abs_tol=1e-6)
    assert math.isclose(nll_pos[1].item(), 1.010578, abs_tol=1e-6)
    assert math.isclose(nll_pos[2].item(), 2.276113, abs_tol=1e-6)
    assert math.isclose(loss.item(), 1.734755, abs_tol=1e-6)
    assert math.isclose(math.exp(loss.item()), 5.667542, abs_tol=1e-6)

    assert math.isclose(probs[0, 3].item(), 0.054065, abs_tol=1e-6)
    assert math.isclose(probs[1, 3].item(), 0.188049, abs_tol=1e-6)
    assert math.isclose(probs[2, 3].item(), 0.102683, abs_tol=1e-6)

    grad_e3_manual = (
        probs[0, 3] * O[0] + probs[1, 3] * O[1] + (probs[2, 3] - 1.0) * O[2]
    ) / 3.0
    assert torch.allclose(E.grad[3], grad_e3_manual.detach(), atol=1e-12)
    assert math.isclose(E.grad[3, 0].item(), -0.186129, abs_tol=1e-6)
    assert math.isclose(E.grad[3, 1].item(), -0.182869, abs_tol=1e-6)
    print(f"[Ex 5.5] NLL={loss.item():.6f}, PPL={math.exp(loss.item()):.6f}, grad_E[3]={E.grad[3].numpy().round(6)}")


def test_codewalks_from_yaml() -> None:
    """Extrai e executa todos os codewalks com executable=True em chapters/cap05.yaml."""
    cap_path = Path(__file__).resolve().parent.parent / "chapters" / "cap05.yaml"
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
    assert executed >= 1, "Esperava pelo menos 1 codewalk executável em cap05.yaml"


if __name__ == "__main__":
    test_theorem_variance_and_jacobian()
    test_checkpoint_5_1()
    test_worked_example_5_1()
    test_worked_example_5_2()
    test_ex_5_1()
    test_ex_5_2()
    test_ex_5_3()
    test_ex_5_4()
    test_ex_5_5()
    test_codewalks_from_yaml()
    print("ALL CAP05 VERIFICATION CHECKS PASSED.")
