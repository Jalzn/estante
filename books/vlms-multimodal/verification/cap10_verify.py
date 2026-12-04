"""Verificacao computacional completa do Capitulo 10 (cap10.yaml)."""

import math
import subprocess
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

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
    """FLOPs das L_x camadas GATED XATTN-DENSE."""
    per_layer = (
        4 * n_t * (D_7B ** 2)
        + 4 * m_vis * D_7B * D_KV_7B
        + 4 * n_t * m_vis * D_7B
        + 6 * n_t * D_7B * D_FF_7B
    )
    return l_x * per_layer


def kv_bytes(num_tokens: int, num_layers: int) -> int:
    """Memoria de KV cache em bytes em BF16."""
    return 2 * num_layers * num_tokens * D_KV_7B * BYTES_BF16


def verify_chart_and_table_10() -> None:
    """Valida todos os valores do grafico cap10-chart-tokens-flops (em TFLOPs) e da tabela comparativa (em GFLOPs)."""
    n_t = 128
    # Baseline apenas texto (linha de anotacao no grafico: 1.80 TFLOPs)
    tot_txt, _, _ = llm_prefill_flops(n_t)
    assert math.isclose(tot_txt / 1e9, 1795.3, abs_tol=0.1)
    assert round(tot_txt / 1e12, 2) == 1.80

    expected_tot_gflops = [2246.8, 4577.6, 12347.6, 16109.8]
    expected_vis_gflops = [447.2, 2756.0, 10454.5, 14183.0]
    expected_tot_tflops = [2.25, 4.58, 12.35, 16.11]
    expected_vis_tflops = [0.45, 2.76, 10.45, 14.18]
    nv_list = [32, 196, 729, 980]

    for nv, exp_tg, exp_vg, exp_tt, exp_vt in zip(
        nv_list,
        expected_tot_gflops,
        expected_vis_gflops,
        expected_tot_tflops,
        expected_vis_tflops,
    ):
        tot_s, _, _ = llm_prefill_flops(nv + n_t)
        tot_v, _, _ = llm_prefill_flops(nv)
        assert math.isclose(tot_s / 1e9, exp_tg, abs_tol=0.05), f"Mismatch total GFLOPs para nv={nv}"
        assert math.isclose(tot_v / 1e9, exp_vg, abs_tol=0.05), f"Mismatch visual GFLOPs para nv={nv}"
        assert round(tot_s / 1e12, 2) == exp_tt, f"Mismatch total TFLOPs para nv={nv}: {tot_s/1e12:.4f}"
        assert round(tot_v / 1e12, 2) == exp_vt, f"Mismatch visual TFLOPs para nv={nv}: {tot_v/1e12:.4f}"

    # Nota da tabela: Perceiver M=64 por prefixo (S=192)
    tot_perc_pref, _, _ = llm_prefill_flops(64 + n_t)
    assert math.isclose(tot_perc_pref / 1e9, 2699.4, abs_tol=0.05), f"Esperado ~2699.4, obtido {tot_perc_pref/1e9:.2f}"
    print("  [OK] verify_chart_and_table_10")


def verify_worked_example_10_1() -> None:
    """Valida Exemplo 10.1 (4 regimes + AnyRes bruto)."""
    # Passo 1: Q-Former (32 + 128 = 160)
    t160, l160, q160 = llm_prefill_flops(160)
    assert math.isclose(l160 / 1e9, 2233.38, abs_tol=0.01)
    assert math.isclose(q160 / 1e9, 13.42, abs_tol=0.01)
    assert math.isclose(t160 / 1e9, 2246.80, abs_tol=0.01)
    assert math.isclose(kv_bytes(32, L_7B) / MIB, 4.0, abs_tol=1e-6)
    assert math.isclose(kv_bytes(160, L_7B) / MIB, 20.0, abs_tol=1e-6)

    # Passo 2: Merge 2x2 (196 + 128 = 324)
    t324, l324, q324 = llm_prefill_flops(324)
    assert math.isclose(l324 / 1e9, 4522.60, abs_tol=0.01)
    assert math.isclose(q324 / 1e9, 55.04, abs_tol=0.01)
    assert math.isclose(t324 / 1e9, 4577.64, abs_tol=0.01)
    assert math.isclose(kv_bytes(196, L_7B) / MIB, 24.5, abs_tol=1e-6)
    assert math.isclose(kv_bytes(324, L_7B) / MIB, 40.5, abs_tol=1e-6)

    # Passo 3: Bruto (729 + 128 = 857)
    t857, _, _ = llm_prefill_flops(857)
    assert math.isclose(t857 / t324, 2.70, abs_tol=0.01)
    assert math.isclose(91.125 / 24.5, 3.72, abs_tol=0.01)

    # Passo 4: AnyRes+Merge (1108) vs AnyRes bruto (3773)
    t1108, l1108, q1108 = llm_prefill_flops(1108)
    t3773, l3773, q3773 = llm_prefill_flops(3773)
    assert math.isclose(l1108 / 1e9, 15466.18, abs_tol=0.01)
    assert math.isclose(q1108 / 1e9, 643.65, abs_tol=0.01)
    assert math.isclose(t1108 / 1e9, 16109.83, abs_tol=0.01)
    assert math.isclose(100.0 * q1108 / t1108, 4.00, abs_tol=0.01)
    assert math.isclose(kv_bytes(980, L_7B) / MIB, 122.5, abs_tol=1e-6)
    assert math.isclose(kv_bytes(1108, L_7B) / MIB, 138.5, abs_tol=1e-6)

    assert math.isclose(l3773 / 1e9, 52665.96, abs_tol=0.01)
    assert math.isclose(q3773 / 1e9, 7463.52, abs_tol=0.01)
    assert math.isclose(t3773 / 1e9, 60129.48, abs_tol=0.01)
    assert math.isclose(100.0 * q3773 / t3773, 12.41, abs_tol=0.01)
    assert math.isclose(kv_bytes(3645, L_7B) / MIB, 455.625, abs_tol=1e-6)
    assert math.isclose(t3773 / t1108, 3.73, abs_tol=0.01)
    assert math.isclose(q3773 / q1108, 11.60, abs_tol=0.01)
    print("  [OK] verify_worked_example_10_1")


def verify_ex_cap10_01() -> None:
    """Valida Exercicio 1: razoes de compressao em 27x27 = 729."""
    assert math.isclose(729 / 32, 22.78, abs_tol=0.01)
    assert math.isclose(100 * 32 / 729, 4.39, abs_tol=0.01)
    assert math.isclose(729 / 64, 11.39, abs_tol=0.01)
    assert math.isclose(100 * 64 / 729, 8.78, abs_tol=0.01)
    assert math.isclose(729 / 196, 3.72, abs_tol=0.01)
    assert math.isclose(100 * 196 / 729, 26.89, abs_tol=0.01)
    assert 729 / 81 == 9.0
    assert math.isclose(100 * 81 / 729, 11.11, abs_tol=0.01)
    assert 9 * D_V_7B == 10_368
    assert math.isclose(10_368 / D_7B, 2.53, abs_tol=0.01)
    print("  [OK] verify_ex_cap10_01")


def verify_ex_cap10_02() -> None:
    """Valida Exercicio 2: paradoxo parametros vs FLOPs no projetor pos-unshuffle."""
    p_bruto = (D_V_7B * D_7B + D_7B) + (D_7B * D_7B + D_7B)
    f_bruto = 2 * 729 * (D_V_7B * D_7B + D_7B * D_7B)
    p_merge = (4 * D_V_7B * D_7B + D_7B) + (D_7B * D_7B + D_7B)
    f_merge_1 = 2 * 196 * (4 * D_V_7B * D_7B)
    f_merge_2 = 2 * 196 * (D_7B * D_7B)
    f_merge = f_merge_1 + f_merge_2

    assert p_bruto == 21_504_000
    assert p_merge == 35_659_776
    assert f_merge_1 == 7_398_752_256
    assert f_merge_2 == 6_576_668_672
    assert f_merge == 13_975_420_928
    assert math.isclose(p_merge / p_bruto, 1.658, abs_tol=0.001)
    assert math.isclose(f_bruto / f_merge, 2.243, abs_tol=0.001)
    assert math.isclose((196 * 4 * D_V_7B) / (729 * D_V_7B), 784 / 729, rel_tol=1e-12)
    print("  [OK] verify_ex_cap10_02")


def verify_ex_cap10_03() -> None:
    """Valida Exercicio 3: mascaras 5x5 (M=2, N_t=3) do Q-Former."""
    m, n_t = 2, 3
    tot = m + n_t
    itc = np.zeros((tot, tot), dtype=int)
    itc[:m, :m] = 1
    itc[m:, m:] = 1
    itg = np.zeros((tot, tot), dtype=int)
    itg[:m, :m] = 1
    itg[m:, :m] = 1
    itg[m:, m:] = np.tril(np.ones((n_t, n_t), dtype=int))
    itm = np.ones((tot, tot), dtype=int)

    assert int(itc.sum()) == m * m + n_t * n_t == 13
    assert int(itg.sum()) == m * m + m * n_t + n_t * (n_t + 1) // 2 == 16
    assert int(itm.sum()) == (m + n_t) ** 2 == 25
    assert math.isclose(100.0 * 13 / 25, 52.0)
    assert math.isclose(100.0 * 16 / 25, 64.0)
    print("  [OK] verify_ex_cap10_03")


def verify_ex_cap10_04() -> None:
    """Valida Exercicio 4: nucleo 3*d_v do average pooling e base ortonormal de Haar 2x2."""
    d_v = 5
    eye = np.eye(d_v)
    a_mat = 0.25 * np.hstack([eye, eye, eye, eye])  # (d_v, 4*d_v)
    rank = np.linalg.matrix_rank(a_mat)
    nullity = 4 * d_v - rank
    assert rank == d_v and nullity == 3 * d_v

    h = 0.5 * np.array([
        [1.0, 1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0, 1.0],
    ])
    assert np.allclose(h @ h.T, np.eye(4), atol=1e-12)

    # Checar os 3*d_v vetores do nucleo e Parseval
    for m_idx in (1, 2, 3):
        for k in range(d_v):
            vec = np.kron(h[m_idx], eye[k])
            assert np.allclose(a_mat @ vec, 0.0, atol=1e-12)
            assert math.isclose(float(np.linalg.norm(vec)), 1.0, abs_tol=1e-12)

    # Identidade de Parseval num bloco aleatorio
    rng = np.random.default_rng(123)
    z = rng.standard_normal(4 * d_v)
    proj_energy = sum(
        float(np.linalg.norm(np.kron(h[m_idx : m_idx + 1], eye) @ z) ** 2)
        for m_idx in range(4)
    )
    assert math.isclose(proj_energy, float(np.linalg.norm(z) ** 2), rel_tol=1e-12)
    assert math.isclose(
        4.0 * float(np.linalg.norm(a_mat @ z) ** 2),
        float(np.linalg.norm(np.kron(h[0:1], eye) @ z) ** 2),
        rel_tol=1e-12,
    )

    # Checkpoint xadrez 2x2
    chess = np.array([[1.0, -1.0], [-1.0, 1.0]])
    assert chess.mean() == 0.0
    assert math.isclose(float(np.linalg.norm(chess)), 2.0, abs_tol=1e-12)
    print("  [OK] verify_ex_cap10_04")


def verify_ex_cap10_05() -> None:
    """Valida Exercicio 5: AnyRes 5 recortes (Prefixo bruto vs Merge 2x2 vs Flamingo)."""
    t1, _, _ = llm_prefill_flops(3773)
    t2, _, _ = llm_prefill_flops(1108)
    t_txt, _, _ = llm_prefill_flops(128)
    t_x320 = xattn_prefill_flops(128, 320, 8)
    t3 = t_txt + t_x320

    assert math.isclose(t1 / 1e9, 60129.48, abs_tol=0.01)
    assert math.isclose(t2 / 1e9, 16109.83, abs_tol=0.01)
    assert math.isclose(t_x320 / 1e9, 477.82, abs_tol=0.01)
    assert math.isclose(t3 / 1e9, 2273.11, abs_tol=0.01)

    kv1 = kv_bytes(3773, L_7B) / MIB
    kv2 = kv_bytes(1108, L_7B) / MIB
    kv3 = (kv_bytes(128, L_7B) + kv_bytes(320, 8)) / MIB
    assert math.isclose(kv1, 471.625, abs_tol=1e-6)
    assert math.isclose(kv2, 138.500, abs_tol=1e-6)
    assert math.isclose(kv3, 26.000, abs_tol=1e-6)

    assert math.isclose(t1 / t2, 3.73, abs_tol=0.01)
    assert math.isclose(kv1 / kv2, 3.41, abs_tol=0.01)
    assert math.isclose(t1 / t3, 26.45, abs_tol=0.01)
    assert math.isclose(t2 / t3, 7.09, abs_tol=0.01)
    print("  [OK] verify_ex_cap10_05")


def verify_codewalk_standalone() -> None:
    """Extrai e executa isoladamente todo codewalk executable: true em cap10.yaml."""
    yaml_path = Path(__file__).resolve().parent.parent / "chapters" / "cap10.yaml"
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
    assert res.returncode == 0, f"Codewalk cap10 falhou:\n{res.stderr}\n{res.stdout}"
    print(f"  [OK] verify_codewalk_standalone -> {res.stdout.strip()}")


if __name__ == "__main__":
    print("Executando verificacao completa do cap10...")
    verify_chart_and_table_10()
    verify_worked_example_10_1()
    verify_ex_cap10_01()
    verify_ex_cap10_02()
    verify_ex_cap10_03()
    verify_ex_cap10_04()
    verify_ex_cap10_05()
    verify_codewalk_standalone()
    print("Todos os testes do cap10 passaram com sucesso!")
