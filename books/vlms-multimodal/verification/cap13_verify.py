"""Script de verificacao computacional do Capitulo 13 (VQ-VAE, VQGAN e FSQ).

Valida 100% dos calculos dos Exemplos 13.1 e 13.2, do Teorema 13.1,
das solucoes dos 5 exercicios e de todos os codewalks executable: true em cap13.yaml.
"""

from pathlib import Path
import math
import subprocess
import sys
from typing import List

import numpy as np
import torch
import yaml


CHAPTER_PATH = Path(__file__).resolve().parent.parent / "chapters" / "cap13.yaml"


def verify_ex_trab_13_1() -> None:
    """Valida Exemplo 13.1: Voronoi, STE, gradientes, EMA e perplexidade."""
    E = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [4.0, 4.0]], dtype=np.float64)
    Z_e = np.array([[0.2, -0.1], [0.4, 0.3], [1.8, 0.2], [-0.1, 1.7]], dtype=np.float64)
    d2 = ((Z_e[:, None, :] - E[None, :, :]) ** 2).sum(axis=-1)
    idx = d2.argmin(axis=-1)
    assert idx.tolist() == [0, 0, 1, 2]

    sq_err = d2[np.arange(4), idx]
    assert np.allclose(sq_err, [0.05, 0.25, 0.08, 0.10], atol=1e-12)
    l_cb = float(sq_err.mean())
    beta = 0.25
    l_commit = beta * l_cb
    assert math.isclose(l_cb, 0.12, rel_tol=1e-12)
    assert math.isclose(l_commit, 0.03, rel_tol=1e-12)

    # Gradiente STE single-token em z_e[0]
    g_rec_1 = np.array([0.6, -0.4], dtype=np.float64)
    grad_ze1 = g_rec_1 + 2.0 * beta * (Z_e[0] - E[idx[0]])
    assert np.allclose(grad_ze1, [0.70, -0.45], atol=1e-12)

    # Verifica com autograd PyTorch
    z1_t = torch.tensor([0.2, -0.1], dtype=torch.float64, requires_grad=True)
    e1_t = torch.tensor([0.0, 0.0], dtype=torch.float64)
    z1_q = z1_t + (e1_t - z1_t).detach()
    loss_single = (z1_q * torch.tensor([0.6, -0.4], dtype=torch.float64)).sum() + beta * (z1_t - e1_t.detach()).pow(2).sum()
    loss_single.backward()
    assert torch.allclose(z1_t.grad, torch.tensor([0.70, -0.45], dtype=torch.float64), atol=1e-12)

    # Gradientes do codebook (soma sobre atribuicoes)
    expected_grads = [[-1.2, -0.4], [0.4, -0.4], [0.2, 0.6], [0.0, 0.0]]
    for k in range(4):
        mask = idx == k
        g_k = 2.0 * (E[k] - Z_e[mask]).sum(axis=0) if mask.any() else np.zeros(2)
        assert np.allclose(g_k, expected_grads[k], atol=1e-12)

    # EMA para codigo 1 com gamma=0.9
    gamma = 0.9
    n1 = gamma * 1.0 + (1.0 - gamma) * 2.0
    m1 = gamma * np.zeros(2) + (1.0 - gamma) * (Z_e[0] + Z_e[1])
    e1_new = m1 / n1
    assert math.isclose(n1, 1.1, rel_tol=1e-12)
    assert np.allclose(m1, [0.06, 0.02], atol=1e-12)
    assert np.allclose(e1_new, [0.06 / 1.1, 0.02 / 1.1], atol=1e-12)
    assert math.isclose(e1_new[0], 0.0545, abs_tol=1e-4)
    assert math.isclose(e1_new[1], 0.0182, abs_tol=1e-4)

    # Perplexidade das contagens [2, 1, 1, 0]
    probs = np.array([0.5, 0.25, 0.25, 0.0])
    nz = probs[probs > 0]
    h_nats = float(-(nz * np.log(nz)).sum())
    ppl = math.exp(h_nats)
    assert math.isclose(h_nats, 1.5 * math.log(2.0), rel_tol=1e-12)
    assert math.isclose(ppl, 2.0 * math.sqrt(2.0), rel_tol=1e-12)
    assert math.isclose(ppl / 4.0, 0.7071, abs_tol=1e-4)


def verify_thm_13_1() -> None:
    """Valida Teorema 13.1: cardinalidade, bijecao e justeza das cotas FSQ."""
    for levels in [[4, 3], [8, 5, 5], [6, 4, 5]]:
        card = math.prod(levels)
        bases: List[int] = []
        acc = 1
        for lv in levels:
            bases.append(acc)
            acc *= lv

        # Verifica bijecao completa sobre todo o produto cartesiano
        seen = set()
        for n in range(card):
            coords = [(n // b) % lv for b, lv in zip(bases, levels)]
            rebuilt = sum(c * b for c, b in zip(coords, bases))
            assert rebuilt == n
            seen.add(tuple(coords))
        assert len(seen) == card

        # Verifica justeza (tightness) no limite m -> inf
        bound_inf = max(1.0 / (lv - 1) for lv in levels)
        bound_l2 = math.sqrt(sum(1.0 / ((lv - 1) ** 2) for lv in levels))
        m = 10000
        z_tilde = np.array([0.5 - 1.0 / (4.0 * m) for _ in levels], dtype=np.float64)
        y = np.array([2.0 * zt / (lv - 1) - 1.0 for zt, lv in zip(z_tilde, levels)], dtype=np.float64)
        z = np.arctanh(y)
        y_check = np.tanh(z)
        assert np.allclose(y_check, y, atol=1e-12)
        c = np.round(z_tilde)
        assert np.all(c == 0)
        y_hat = np.array([2.0 * ci / (lv - 1) - 1.0 for ci, lv in zip(c, levels)], dtype=np.float64)
        err_inf = float(np.max(np.abs(y_hat - y)))
        err_l2 = float(np.linalg.norm(y_hat - y))
        assert err_inf <= bound_inf and abs(bound_inf - err_inf) < 1e-4
        assert err_l2 <= bound_l2 and abs(bound_l2 - err_l2) < 1e-4


def verify_ex_trab_13_2() -> None:
    """Valida Exemplo 13.2: FSQ L=[8, 5, 5, 5] em z=[1.10, -0.45, 0.00, 2.00]."""
    levels = np.array([8, 5, 5, 5], dtype=np.float64)
    z = np.array([1.10, -0.45, 0.00, 2.00], dtype=np.float64)
    y = np.tanh(z)
    z_tilde = (levels - 1.0) / 2.0 * (y + 1.0)
    c = np.round(z_tilde).astype(int)
    y_hat = 2.0 * c / (levels - 1.0) - 1.0
    bases = np.array([1, 8, 40, 200], dtype=int)
    token_id = int((c * bases).sum())
    err_l2 = float(np.linalg.norm(y_hat - y))
    bound_l2 = math.sqrt(1.0 / 49.0 + 3.0 / 16.0)

    assert np.allclose(y, [0.8005, -0.4219, 0.0, 0.9640], atol=1e-4)
    assert np.allclose(z_tilde, [6.3017, 1.1562, 2.0, 3.9281], atol=1e-4)
    assert c.tolist() == [6, 1, 2, 4]
    assert np.allclose(y_hat, [12.0 / 7.0 - 1.0, -0.5, 0.0, 1.0], atol=1e-12)
    assert token_id == 894
    assert math.isclose(err_l2, 0.1218, abs_tol=1e-4)
    assert math.isclose(bound_l2, 0.4560, abs_tol=1e-4)
    assert err_l2 <= bound_l2


def verify_ex_cap13_01() -> None:
    """Valida Exercicio 1: contagem de tokens, bits, bpp e compressao VQGAN."""
    for res, exp_tok, exp_bits in [(256, 256, 3328), (512, 1024, 13312)]:
        ntok = (res // 16) ** 2
        bits = ntok * 13
        bpp = bits / (res * res)
        ratio = (res * res * 24) / bits
        assert ntok == exp_tok
        assert bits == exp_bits
        assert math.isclose(bpp, 13.0 / 256.0, rel_tol=1e-12)
        assert math.isclose(ratio, 6144.0 / 13.0, rel_tol=1e-12)
        assert math.isclose(ratio, 472.62, abs_tol=0.01)


def verify_ex_cap13_02() -> None:
    """Valida Exercicio 2: EMA com suavizacao de Laplace em codigo ativo e morto."""
    gamma = 0.9
    eps = 1e-5
    K = 4
    N_tot = 4.0

    # Passo t=1 para codigo 1
    n1 = gamma * 1.0 + (1.0 - gamma) * 2.0
    m1 = gamma * np.zeros(2) + (1.0 - gamma) * 2.0 * np.array([3.0, -1.0])
    n1_tilde = ((n1 + eps) / (N_tot + K * eps)) * N_tot
    e1_1 = m1 / n1_tilde
    assert math.isclose(n1, 1.1, rel_tol=1e-12)
    assert math.isclose(n1_tilde, 1.099999, abs_tol=1e-6)
    assert np.allclose(e1_1, [0.5455, -0.1818], atol=1e-4)

    # Limite t=200 para codigo ativo e morto
    n1_t = 1.0
    m1_t = np.zeros(2)
    n4_t = 1.0
    e4_0 = np.array([4.0, 4.0])
    m4_t = e4_0.copy()
    for _ in range(200):
        n1_t = gamma * n1_t + (1.0 - gamma) * 2.0
        m1_t = gamma * m1_t + (1.0 - gamma) * 2.0 * np.array([3.0, -1.0])
        n4_t = gamma * n4_t
        m4_t = gamma * m4_t
    n1_tilde_200 = ((n1_t + eps) / (N_tot + K * eps)) * N_tot
    n4_tilde_200 = ((n4_t + eps) / (N_tot + K * eps)) * N_tot
    e1_200 = m1_t / n1_tilde_200
    e4_200 = m4_t / n4_tilde_200
    assert np.allclose(e1_200, [3.0, -1.0], atol=1e-4)
    ratio_shrink = float(np.linalg.norm(e4_200) / np.linalg.norm(e4_0))
    assert math.isclose(0.9 ** 200, 7.055e-10, rel_tol=1e-3)
    assert math.isclose(ratio_shrink, 7.055e-5, rel_tol=1e-2)


def verify_ex_cap13_03() -> None:
    """Valida Exercicio 3: projeto FSQ ~16384 codigos e memoria FP32."""
    configs = [
        ([8, 8, 8, 5, 5], 12800, 0.25, 0.4315),
        ([8, 8, 8, 6, 5], 15360, 0.25, 0.4046),
        ([7, 5, 5, 5, 5, 5], 21875, 0.25, 0.5833),
    ]
    for lv, exp_card, exp_inf, exp_l2 in configs:
        card = math.prod(lv)
        b_inf = max(1.0 / (x - 1) for x in lv)
        b_l2 = math.sqrt(sum(1.0 / ((x - 1) ** 2) for x in lv))
        assert card == exp_card
        assert math.isclose(b_inf, exp_inf, rel_tol=1e-12)
        assert math.isclose(b_l2, exp_l2, abs_tol=1e-4)
    mem_mib = (16384 * 256 * 4) / (1024 ** 2)
    assert math.isclose(mem_mib, 16.0, rel_tol=1e-12)
    assert math.isclose(abs(15360 - 16384) / 16384.0, 0.0625, rel_tol=1e-12)


def verify_ex_cap13_04() -> None:
    """Valida Exercicio 4: diagnostico STE sem detach vs com detach."""
    z_e = torch.tensor([1.2, -0.7], dtype=torch.float64, requires_grad=True)
    e_k = torch.tensor([1.0, -1.0], dtype=torch.float64)

    # Sem detach: gradiente wrt z_e e exatamente zero
    z_bad = z_e + (e_k - z_e)
    (z_bad ** 2).sum().backward()
    assert torch.allclose(z_e.grad, torch.zeros_like(z_e))

    # Com detach (STE correto): gradiente wrt z_e iguala dL/dz_q = 2 * e_k
    z_e.grad = None
    z_good = z_e + (e_k - z_e).detach()
    (z_good ** 2).sum().backward()
    assert torch.allclose(z_e.grad, 2.0 * e_k)

    # Perplexidade 12.4 em K=1024 -> 1.21%
    assert math.isclose(12.4 / 1024.0, 0.012109375, abs_tol=1e-4)


def verify_ex_cap13_05() -> None:
    """Valida Exercicio 5 (intercalado): ViT continuo vs FSQ f=16 em 384x384."""
    levels = [8, 8, 8, 4, 4]
    card = math.prod(levels)
    assert card == 8192
    assert int(math.log2(card)) == 13
    bound_l2 = math.sqrt(3.0 / 49.0 + 2.0 / 9.0)
    assert math.isclose(bound_l2, math.sqrt(125.0 / 441.0), rel_tol=1e-12)
    assert math.isclose(bound_l2, 0.5324, abs_tol=1e-4)

    attn_ratio = (729.0 / 576.0) ** 2
    assert math.isclose(attn_ratio, 6561.0 / 4096.0, rel_tol=1e-12)
    assert math.isclose(attn_ratio, 1.6018, abs_tol=1e-4)

    bits_a = 729 * 1152 * 16
    bits_b = 576 * 13
    assert bits_a == 13436928
    assert bits_b == 7488
    assert math.isclose(bits_a / bits_b, 1794.46, abs_tol=0.01)


def verify_codewalks() -> None:
    """Extrai e executa todos os blocos codewalk executable: true em cap13.yaml."""
    doc = yaml.safe_load(CHAPTER_PATH.read_text(encoding="utf-8"))
    found = 0
    for block in doc["blocks"]:
        if block.get("type") == "codewalk" and block.get("executable") is True:
            found += 1
            code = block["code"]
            n_lines = len(code.splitlines())
            for ann in block.get("annotations", []):
                for part in ann["lines"].split(","):
                    bounds = [int(x) for x in part.split("-")]
                    assert all(1 <= b <= n_lines for b in bounds), (
                        f"Linha fora do intervalo em {block.get('id')}: {ann['lines']} (total={n_lines})"
                    )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                check=True,
            )
            print(f"[codewalk {block.get('id')}] {proc.stdout.strip()}")
    assert found >= 1


def main() -> None:
    verify_ex_trab_13_1()
    verify_thm_13_1()
    verify_ex_trab_13_2()
    verify_ex_cap13_01()
    verify_ex_cap13_02()
    verify_ex_cap13_03()
    verify_ex_cap13_04()
    verify_ex_cap13_05()
    verify_codewalks()
    print("cap13_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO.")


if __name__ == "__main__":
    main()
