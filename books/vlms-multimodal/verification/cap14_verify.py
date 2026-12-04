"""Script de verificacao computacional do Capitulo 14 (Early-Fusion e Transfusion).

Valida 100% dos calculos da Proposicao 14.1, dos Exemplos 14.1 e 14.2,
das solucoes dos 5 exercicios e de todos os codewalks executable: true em cap14.yaml.
"""

from pathlib import Path
import math
import subprocess
import sys

import numpy as np
import torch
import yaml


CHAPTER_PATH = Path(__file__).resolve().parent.parent / "chapters" / "cap14.yaml"


def verify_ex_trab_14_1() -> None:
    """Valida Exemplo 14.1: QK-Norm em d_k=8 e z-loss sob deriva +50."""
    d_k = 8
    q_base = np.array([1.0, -0.5, 0.5, -1.0, 0.5, 0.5, -0.5, 1.0], dtype=np.float64)
    assert math.isclose(float(np.dot(q_base, q_base)), 4.25, rel_tol=1e-12)
    q = 10.0 * q_base
    k = 10.0 * q_base
    raw_score = float(np.dot(q, k) / math.sqrt(d_k))
    rms_q = math.sqrt(float(np.mean(q ** 2)))
    assert math.isclose(float(np.linalg.norm(q)), 20.6155, abs_tol=1e-4)
    assert math.isclose(rms_q, 7.2887, abs_tol=1e-4)
    assert math.isclose(raw_score, 150.2602, abs_tol=1e-4)

    q_tilde = q / rms_q
    k_tilde = k / rms_q
    qknorm_score = float(np.dot(q_tilde, k_tilde) / math.sqrt(d_k))
    assert math.isclose(float(np.linalg.norm(q_tilde)), math.sqrt(d_k), rel_tol=1e-12)
    assert math.isclose(qknorm_score, math.sqrt(d_k), rel_tol=1e-12)
    assert math.isclose(qknorm_score, 2.8284, abs_tol=1e-4)
    assert raw_score / qknorm_score > 53.0

    # z-loss em z = [2, 1, 0, -1] e z' = z + 50
    z = np.array([2.0, 1.0, 0.0, -1.0], dtype=np.float64)
    Z_val = float(np.exp(z).sum())
    logZ = math.log(Z_val)
    ce = -z[0] + logZ
    lam = 1e-4
    lz = lam * (logZ ** 2)
    grad_sum = 2.0 * lam * logZ
    assert math.isclose(Z_val, 11.4752, abs_tol=1e-4)
    assert math.isclose(logZ, 2.4402, abs_tol=1e-4)
    assert math.isclose(ce, 0.4402, abs_tol=1e-4)
    assert math.isclose(lz, 0.000595, abs_tol=1e-6)
    assert math.isclose(grad_sum, 0.000488, abs_tol=1e-6)

    logZ_shift = logZ + 50.0
    lz_shift = lam * (logZ_shift ** 2)
    grad_sum_shift = 2.0 * lam * logZ_shift
    assert math.isclose(logZ_shift, 52.4402, abs_tol=1e-4)
    assert math.isclose(lz_shift, 0.2750, abs_tol=1e-4)
    assert math.isclose(grad_sum_shift, 0.010488, abs_tol=1e-6)
    assert math.isclose(lz_shift / lz, 462.0, abs_tol=1.0)
    assert math.isclose(grad_sum_shift / grad_sum, 21.5, abs_tol=0.1)


def verify_ex_trab_14_2() -> None:
    """Valida Exemplo 14.2: mascara hibrida Transfusion em T=10 com 2 imagens."""
    g = np.array([0, 0, 1, 1, 1, 0, 0, 0, 2, 2], dtype=int)
    T = len(g)
    M = np.zeros((T, T), dtype=bool)
    for i in range(T):
        for j in range(T):
            M[i, j] = (j <= i) or (g[i] > 0 and g[i] == g[j])
    assert int(M.sum()) == 59
    assert T * (T + 1) // 2 == 55
    # Posicao i=2 (p1) atende {0, 1, 2, 3, 4}
    assert np.where(M[2])[0].tolist() == [0, 1, 2, 3, 4]
    # Posicao i=8 (q1) atende todas as 10 posicoes
    assert np.where(M[8])[0].tolist() == list(range(10))
    # Zero vazamento da Imagem 1 para Imagem 2
    assert not M[2:5, 8:10].any()


def verify_ex_cap14_01() -> None:
    """Valida Exercicio 1: contagem de pares para T=256, n1=64, n2=64."""
    T = 256
    n_causal = T * (T + 1) // 2
    n_extras = (64 * 63) // 2 + (64 * 63) // 2
    n_hybrid = n_causal + n_extras
    n_bidir = T * T
    assert n_causal == 32896
    assert n_extras == 4032
    assert n_hybrid == 36928
    assert n_bidir == 65536
    assert math.isclose(100.0 * n_extras / n_causal, 12.26, abs_tol=0.01)
    assert math.isclose(100.0 * n_hybrid / n_bidir, 56.35, abs_tol=0.01)


def verify_ex_cap14_02() -> None:
    """Valida Exercicio 2: invariancia sob c=-20 e gradiente restaurador."""
    z = np.array([1.0, 0.0, 0.0, -1.0], dtype=np.float64)
    Z = float(np.exp(z).sum())
    logZ = math.log(Z)
    p = np.exp(z - logZ)
    ce = -math.log(p[0])
    assert math.isclose(Z, 5.0862, abs_tol=1e-4)
    assert math.isclose(logZ, 1.6265, abs_tol=1e-4)
    assert np.allclose(p, [0.5344, 0.1966, 0.1966, 0.0723], atol=1e-4)
    assert math.isclose(ce, 0.6265, abs_tol=1e-4)

    logZ_shift = logZ - 20.0
    lam = 1e-4
    grad_sum = 2.0 * lam * logZ_shift
    lz_shift = lam * (logZ_shift ** 2)
    assert math.isclose(logZ_shift, -18.3735, abs_tol=1e-4)
    assert math.isclose(grad_sum, -0.003675, abs_tol=1e-6)
    assert math.isclose(lz_shift, 0.03376, abs_tol=1e-5)

    # Confirma via PyTorch autograd
    z_t = torch.tensor(z - 20.0, dtype=torch.float64, requires_grad=True)
    log_z_t = torch.logsumexp(z_t, dim=0)
    loss_ce_t = -z_t[0] + log_z_t
    loss_z_t = lam * (log_z_t ** 2)
    (loss_ce_t + loss_z_t).backward()
    assert math.isclose(float(loss_ce_t.item()), ce, rel_tol=1e-10)
    assert math.isclose(float(z_t.grad.sum().item()), grad_sum, rel_tol=1e-10)


def verify_ex_cap14_03() -> None:
    """Valida Exercicio 3: contraexemplo Pre-Norm divergente vs QK-Norm limitado."""
    d, d_k = 4096, 128
    h_hat = np.zeros(d, dtype=np.float64)
    h_hat[:d_k] = math.sqrt(d / d_k)
    assert math.isclose(float(np.linalg.norm(h_hat)), math.sqrt(d), rel_tol=1e-12)

    for alpha in [1.0, 2.0, 10.0]:
        q = alpha * h_hat[:d_k]
        k = alpha * h_hat[:d_k]
        score_no_qk = float(np.dot(q, k) / math.sqrt(d_k))
        expected = (alpha ** 2) * d / math.sqrt(d_k)
        assert math.isclose(score_no_qk, expected, rel_tol=1e-12)

        rms_q = math.sqrt(float(np.mean(q ** 2)))
        q_tilde = q / rms_q
        k_tilde = k / rms_q
        score_qk = float(np.dot(q_tilde, k_tilde) / math.sqrt(d_k))
        assert math.isclose(score_qk, math.sqrt(d_k), rel_tol=1e-12)

    assert math.isclose(4.0 * 4096.0 / math.sqrt(128.0), 1448.15, abs_tol=0.01)
    assert math.isclose(math.sqrt(128.0), 11.31, abs_tol=0.01)


def verify_ex_cap14_04() -> None:
    """Valida Exercicio 4: diagnostico lambda_z=1.0 vs 1e-4 em z=[4, 0, 0, 0]."""
    z = np.array([4.0, 0.0, 0.0, 0.0], dtype=np.float64)
    Z = float(np.exp(z).sum())
    logZ = math.log(Z)
    p0 = math.exp(4.0) / Z
    grad_ce_0 = p0 - 1.0
    assert math.isclose(Z, 57.5982, abs_tol=1e-4)
    assert math.isclose(logZ, 4.0535, abs_tol=1e-4)
    assert math.isclose(p0, 0.9479, abs_tol=1e-4)
    assert math.isclose(grad_ce_0, -0.05209, abs_tol=1e-5)

    g_small = 2.0 * 1e-4 * logZ * p0
    g_huge = 2.0 * 1.0 * logZ * p0
    assert math.isclose(1e-4 * (logZ ** 2), 0.00164, abs_tol=1e-5)
    assert math.isclose(1.0 * (logZ ** 2), 16.4308, abs_tol=1e-4)
    assert math.isclose(g_small, 0.00077, abs_tol=1e-5)
    assert math.isclose(g_huge, 7.68473, abs_tol=1e-5)
    assert math.isclose(100.0 * g_small / abs(grad_ce_0), 1.48, abs_tol=0.02)
    assert math.isclose(g_huge / abs(grad_ce_0), 147.5, abs_tol=0.1)
    assert math.isclose(grad_ce_0 + g_huge, 7.63264, abs_tol=1e-5)


def verify_ex_cap14_05() -> None:
    """Valida Exercicio 5 (intercalado): expansao Emu3 vs cabeca continua Transfusion."""
    d = 4096
    V_txt = 128256
    K_img = 32768
    V_tot = V_txt + K_img
    assert V_tot == 161024

    delta_params = 2 * K_img * d
    assert delta_params == 268435456
    delta_mem_mib = (delta_params * 2) / (1024 ** 2)
    assert math.isclose(delta_mem_mib, 512.0, rel_tol=1e-12)

    base_flops = 2 * d * V_txt
    extra_flops = 2 * d * K_img
    assert math.isclose(base_flops / 1e9, 1.0507, abs_tol=1e-4)
    assert math.isclose(extra_flops / 1e9, 0.2684, abs_tol=1e-4)
    assert math.isclose(100.0 * extra_flops / base_flops, 25.55, abs_tol=0.01)

    # Cabeca continua Transfusion: 4096 -> 64
    tf_params = d * 64
    tf_mem_mib = (tf_params * 2) / (1024 ** 2)
    tf_flops = 2 * d * 64
    assert tf_params == 262144
    assert math.isclose(tf_mem_mib, 0.50, rel_tol=1e-12)
    assert delta_mem_mib / tf_mem_mib == 1024.0
    assert tf_flops == 524288
    assert extra_flops / tf_flops == 512.0


def verify_codewalks() -> None:
    """Extrai e executa todos os blocos codewalk executable: true em cap14.yaml."""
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
    verify_ex_trab_14_1()
    verify_ex_trab_14_2()
    verify_ex_cap14_01()
    verify_ex_cap14_02()
    verify_ex_cap14_03()
    verify_ex_cap14_04()
    verify_ex_cap14_05()
    verify_codewalks()
    print("cap14_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO.")


if __name__ == "__main__":
    main()
