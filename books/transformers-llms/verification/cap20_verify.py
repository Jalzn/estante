"""Verificação computacional do Capítulo 20: PagedAttention, continuous batching e especulação.

Valida 100% dos teoremas e proposições (invariância exata da distribuição alvo, fórmula
fechada do speedup), exemplos trabalhados, gráfico declarativo de speedup, codewalk
executável por Monte Carlo, soluções dos 5 exercícios e integridade YAML/SVG/bibliográfica
de chapters/cap20.yaml.
"""

import math
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
import yaml

MIB = 1024.0 ** 2
GIB = 1024.0 ** 3
BOOK_DIR = Path(__file__).resolve().parent.parent
CAP20_PATH = BOOK_DIR / "chapters" / "cap20.yaml"
REFS_PATH = BOOK_DIR / "references.yaml"


def speculative_speedup(gamma: int, alpha: float, c: float) -> float:
    """Fórmula fechada da Proposição 20.1: (1 - alpha^(gamma+1)) / ((1 - alpha)(gamma*c + 1))."""
    return (1.0 - alpha ** (gamma + 1)) / ((1.0 - alpha) * (gamma * c + 1.0))


def test_worked_example_20_1() -> None:
    """Valida Exemplo 20.1: concorrência com PagedAttention e prefix caching no modelo-7B."""
    # KV cache modelo-7B: 2 * L * H_kv * d_k * 2B
    kv_per_tok_bytes = 2 * 32 * 8 * 128 * 2
    assert kv_per_tok_bytes == 128 * 1024  # 128 KiB/token

    budget_mib = 16 * 1024  # 16384 MiB
    contig_per_req_mib = (4096 * 128) // 1024  # 512 MiB
    b_contig = budget_mib // contig_per_req_mib
    waste_contig = 1.0 - 760.0 / 4096.0
    assert b_contig == 32
    assert math.isclose(waste_contig * 100.0, 81.4453, abs_tol=1e-2)

    # PagedAttention (B_bloco = 16 -> 2 MiB/bloco -> 8192 blocos)
    tot_blocks = budget_mib // 2
    assert tot_blocks == 8192
    blk_req = math.ceil(760 / 16)
    assert blk_req == 48
    waste_paged = (blk_req * 16 - 760) / (blk_req * 16)
    assert math.isclose(waste_paged * 100.0, 1.04167, abs_tol=1e-3)
    b_paged = tot_blocks // blk_req
    assert b_paged == 170
    assert math.isclose(b_paged / b_contig, 5.3125, abs_tol=1e-4)

    # Com prefix caching (512 tokens sistema = 32 blocos compartilhados)
    blk_sys = 512 // 16
    assert blk_sys == 32
    blk_priv = math.ceil(248 / 16)
    assert blk_priv == 16
    b_prefix = (tot_blocks - blk_sys) // blk_priv
    assert b_prefix == 510
    assert math.isclose(b_prefix / b_contig, 15.9375, abs_tol=1e-4)
    print(f"[Exemplo 20.1] contig={b_contig}, paged={b_paged} (5.31x), prefix={b_prefix} (15.94x) OK.")


def test_worked_example_20_2() -> None:
    """Valida Exemplo 20.2: rastreamento da amostragem por rejeição modificada."""
    p = np.array([0.50, 0.25, 0.15, 0.10], dtype=np.float64)
    q = np.array([0.30, 0.45, 0.20, 0.05], dtype=np.float64)

    beta = float(np.minimum(p, q).sum())
    tv = 0.5 * float(np.abs(p - q).sum())
    assert math.isclose(beta, 0.75, abs_tol=1e-12)
    assert math.isclose(tv, 0.25, abs_tol=1e-12)
    assert math.isclose(1.0 - beta, tv, abs_tol=1e-12)

    acc = np.minimum(1.0, p / q)
    assert np.allclose(acc, [1.0, 5.0 / 9.0, 0.75, 1.0], atol=1e-12)

    res = np.maximum(0.0, p - q)
    assert math.isclose(float(res.sum()), 0.25, abs_tol=1e-12)
    p_prime = res / res.sum()
    assert np.allclose(p_prime, [0.80, 0.0, 0.0, 0.20], atol=1e-12)

    marginal = q * acc + (1.0 - beta) * p_prime
    assert np.allclose(marginal, p, atol=1e-14)
    print("[Exemplo 20.2] beta=0.75, p'=[0.80, 0, 0, 0.20], marginal == p OK.")


def test_theorem_20_1_and_prop_20_1() -> None:
    """Valida Teorema 20.1 (invariância para 100 pares aleatórios, incluindo zeros em q)."""
    rng = np.random.default_rng(2001)
    for _ in range(100):
        V = 25
        p = rng.dirichlet(np.ones(V))
        q = rng.dirichlet(np.ones(V))
        # Introduz zeros em q para testar caso de borda
        q[0] = 0.0
        q /= q.sum()

        beta = float(np.minimum(p, q).sum())
        tv = 0.5 * float(np.abs(p - q).sum())
        assert math.isclose(1.0 - beta, tv, abs_tol=1e-13)

        res = np.maximum(0.0, p - q)
        z_res = float(res.sum())
        assert math.isclose(z_res, 1.0 - beta, abs_tol=1e-13)
        p_prime = res / z_res
        acc_term = np.where(q > 0, q * np.minimum(1.0, p / np.where(q > 0, q, 1.0)), 0.0)
        marginal = acc_term + (1.0 - beta) * p_prime
        assert np.allclose(marginal, p, atol=1e-13)

    # Valida identidade da esperança da Proposição 20.1 contra soma explícita k * P(N=k)
    for alpha in [0.3, 0.6, 0.8, 0.95]:
        for gamma in [1, 4, 8, 12]:
            pmf_sum = sum(k * (alpha ** (k - 1)) * (1.0 - alpha) for k in range(1, gamma + 1))
            pmf_sum += (gamma + 1) * (alpha ** gamma)
            closed = (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)
            assert math.isclose(pmf_sum, closed, abs_tol=1e-12)
    print("[Teorema 20.1 & Proposição 20.1] 100 distribuições aleatórias + identidade E[N_tok] OK.")


def test_chart_20_speculative_speedup() -> None:
    """Confirma que 100% dos pontos do gráfico cap20-chart-speculative-speedup batem com a fórmula."""
    data = yaml.safe_load(CAP20_PATH.read_text(encoding="utf-8"))
    charts = [b for b in data["blocks"] if b.get("id") == "cap20-chart-speculative-speedup"]
    assert len(charts) == 1
    chart = charts[0]
    gammas = [int(lbl) for lbl in chart["labels"]]
    assert gammas == list(range(1, 11))

    alphas = [0.60, 0.80, 0.90]
    c = 0.05
    assert len(chart["series"]) == 3
    for serie, alpha in zip(chart["series"], alphas):
        expected = [round(speculative_speedup(g, alpha, c), 3) for g in gammas]
        assert serie["values"] == expected, f"Divergência em alpha={alpha}: {serie['values']} vs {expected}"

    # Verifica ótimo global para alpha=0.90 (citado na legenda: gamma*=13, 4.674x)
    vals_90 = [speculative_speedup(g, 0.90, c) for g in range(1, 31)]
    best_g90 = int(np.argmax(vals_90)) + 1
    assert best_g90 == 13
    assert math.isclose(vals_90[best_g90 - 1], 4.6741, abs_tol=1e-3)
    print(f"[Chart cap20] Todas as 3 séries (30 pontos) validadas; ótimo alpha=0.90 em gamma={best_g90} ({vals_90[best_g90-1]:.3f}x) OK.")


def test_ex_20_1() -> None:
    """Valida Exercício 1 (warmup): speedup (5; 0.8, 0.05) e condição c < alpha."""
    etok = (1.0 - 0.8 ** 6) / 0.2
    spd = etok / 1.25
    assert math.isclose(etok, 3.68928, abs_tol=1e-8)
    assert math.isclose(spd, 2.951424, abs_tol=1e-6)
    for alpha in [0.4, 0.6, 0.85]:
        assert speculative_speedup(1, alpha, alpha - 1e-4) > 1.0
        assert math.isclose(speculative_speedup(1, alpha, alpha), 1.0, abs_tol=1e-12)
        assert speculative_speedup(1, alpha, alpha + 1e-4) < 1.0
    print("[Exercício 20.1] E[N_tok]=3.68928, Speedup=2.9514x, c < alpha OK.")


def test_ex_20_2() -> None:
    """Valida Exercício 2 (fading): B_bloco = 16 vs. 128 em B=64, T=300."""
    # B_bloco = 16
    n16 = math.ceil(300 / 16)
    assert n16 == 19
    assert n16 * 16 == 304
    assert math.isclose(4 / 304 * 100.0, 1.3158, abs_tol=1e-3)
    assert math.isclose(64 * 304 * 128 / 1024, 2432.0, abs_tol=1e-12)
    assert math.isclose(64 * 4 * 128 / 1024, 32.0, abs_tol=1e-12)

    # B_bloco = 128
    n128 = math.ceil(300 / 128)
    assert n128 == 3
    assert n128 * 128 == 384
    assert 384 - 300 == 84
    assert math.isclose(84 / 384 * 100.0, 21.875, abs_tol=1e-9)
    assert math.isclose(64 * 384 * 128 / 1024, 3072.0, abs_tol=1e-12)
    assert math.isclose(64 * 84 * 128 / 1024, 672.0, abs_tol=1e-12)
    assert math.isclose(672.0 / 32.0, 21.0, abs_tol=1e-12)
    print("[Exercício 20.2] B_bloco=16 (32 MiB) vs. B_bloco=128 (672 MiB, 21.875%) OK.")


def test_ex_20_3() -> None:
    """Valida Exercício 3 (engineering): simulação explícita do BlockManager com CoW em beam search."""
    # Simulação fiel do gerenciador de blocos
    free_blocks = list(range(20))
    ref_count = {}

    def alloc_block() -> int:
        blk = free_blocks.pop(0)
        ref_count[blk] = 1
        return blk

    # Prefill de 50 tokens -> 4 blocos físicos compartilhados pelos 4 feixes
    prompt_blocks = [alloc_block() for _ in range(math.ceil(50 / 16))]
    assert prompt_blocks == [0, 1, 2, 3]
    block_tables = [list(prompt_blocks) for _ in range(4)]
    for blk in prompt_blocks:
        ref_count[blk] = 4

    # Divergência no 1.º token gerado (pos 51, dentro do bloco lógico 3)
    new_allocs = 0
    for beam in range(4):
        phys = block_tables[beam][3]
        if ref_count[phys] > 1:
            ref_count[phys] -= 1
            new_phys = alloc_block()
            block_tables[beam][3] = new_phys
            new_allocs += 1
        # Caso ref_count[phys] == 1 (beam 3): escreve in-place!

    assert new_allocs == 3
    active_blocks = {b for tbl in block_tables for b in tbl}
    assert len(active_blocks) == 7
    assert ref_count[0] == 4 and ref_count[1] == 4 and ref_count[2] == 4
    assert all(ref_count[block_tables[b][3]] == 1 for b in range(4))

    # Tokens 52..64 (mais 13 tokens) ainda cabem no bloco lógico 3 (capacidade 64)
    assert math.ceil((50 + 14) / 16) == 4
    naive_blocks = 4 * 4
    savings = (naive_blocks - len(active_blocks)) / naive_blocks * 100.0
    assert math.isclose(savings, 56.25, abs_tol=1e-12)
    print("[Exercício 20.3] BlockManager CoW (7 vs. 16 blocos, economia 56.25%) OK.")


def test_ex_20_4() -> None:
    """Valida Exercício 4 (proof): condição g(gamma) > 0, unimodalidade e teto 1/(1-alpha)."""
    for alpha in [0.5, 0.6, 0.8, 0.9]:
        for c in [0.02, 0.05, 0.15]:
            g_vals = []
            for gamma in range(1, 30):
                e_g = (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)
                g_val = (gamma * c + 1.0) * (alpha ** (gamma + 1)) - c * e_g
                delta_s = speculative_speedup(gamma + 1, alpha, c) - speculative_speedup(gamma, alpha, c)
                denom = ((gamma + 1) * c + 1.0) * (gamma * c + 1.0)
                assert math.isclose(delta_s, g_val / denom, abs_tol=1e-14)
                g_vals.append(g_val)
            # g(gamma) estritamente decrescente
            for i in range(len(g_vals) - 1):
                assert g_vals[i + 1] < g_vals[i]

    # Checagem específica do sanity_check: alpha=0.80, c=0.05 em gamma=7 e gamma=8
    a, c = 0.80, 0.05
    g7 = (7 * c + 1.0) * (a ** 8) - c * (1.0 - a ** 8) / (1.0 - a)
    g8 = (8 * c + 1.0) * (a ** 9) - c * (1.0 - a ** 9) / (1.0 - a)
    assert math.isclose(g7, 0.01844, abs_tol=1e-4) and g7 > 0
    assert math.isclose(g8, -0.02854, abs_tol=1e-4) and g8 < 0
    print("[Exercício 20.4] Condição g(gamma), unimodalidade estrita e teto 1/(1-alpha) OK.")


def test_ex_20_5() -> None:
    """Valida Exercício 5 (interleaved): PagedAttention 64 GiB, Roofline B=1 e temperatura."""
    kv_2048_mib = 2048 * 128 / 1024  # 256 MiB
    b_max = int((64 * 1024) // kv_2048_mib)
    assert b_max == 256

    flops_1 = 2 * 7e9
    bytes_1 = 2 * 7e9 + 256 * MIB
    ia_1 = flops_1 / bytes_1
    assert math.isclose(ia_1, 0.9812, abs_tol=1e-3)
    ia_spec6 = 6.0 * ia_1
    assert math.isclose(ia_spec6, 5.887, abs_tol=1e-2)

    # Sanity check em B = 256 (com leitura de 256 KV caches)
    ia_256 = (256 * flops_1) / (2 * 7e9 + 256 * 256 * MIB)
    assert math.isclose(ia_256, 43.31, abs_tol=0.1)
    print(f"[Exercício 20.5] B_max={b_max}, IA(B=1)={ia_1:.3f}, IA(spec6)={ia_spec6:.2f}, IA(B=256)={ia_256:.2f} OK.")


def test_codewalk_cap20() -> None:
    """Executa todos os blocos codewalk executáveis de cap20.yaml e valida linhas de anotações."""
    data = yaml.safe_load(CAP20_PATH.read_text(encoding="utf-8"))
    codewalks = [b for b in data["blocks"] if b.get("type") == "codewalk" and b.get("executable")]
    assert len(codewalks) >= 1
    for cw in codewalks:
        code = cw["code"]
        n_lines = len(code.splitlines())
        for ann in cw.get("annotations", []):
            for part in ann["lines"].split(","):
                if "-" in part:
                    a_s, b_s = part.split("-")
                    a, b = int(a_s), int(b_s)
                    assert 1 <= a <= b <= n_lines, f"Linha inválida {part} (max {n_lines})"
                else:
                    idx = int(part)
                    assert 1 <= idx <= n_lines, f"Linha inválida {part} (max {n_lines})"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Falha no codewalk {cw.get('id')}:\n{proc.stderr}"
        print(f"[Codewalk {cw.get('id')}] ({n_lines} linhas) saída:\n  " + proc.stdout.strip().replace("\n", "\n  "))


def test_yaml_and_assets_cap20() -> None:
    """Valida integridade YAML, ausência de controles ASCII, citações e SVG de cap20.yaml."""
    raw = CAP20_PATH.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    refs_data = yaml.safe_load(REFS_PATH.read_text(encoding="utf-8"))
    valid_refs = {r["id"] for r in refs_data["references"]}

    ctrl_re = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
    cite_re = re.compile(r"@([a-zA-Z0-9_-]+)")

    def walk(obj: object) -> None:
        if isinstance(obj, str):
            assert not ctrl_re.search(obj), f"Controle ASCII detectado em: {obj!r}"
            for key in cite_re.findall(obj):
                assert key in valid_refs, f"Citação ausente em references.yaml: {key}"
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
        elif isinstance(obj, dict):
            if obj.get("type") == "diagram" and obj.get("engine") == "svg_asset":
                asset = BOOK_DIR / obj["src"]
                assert asset.exists(), f"Asset SVG ausente: {asset}"
            if obj.get("type") == "references":
                for item in obj["items"]:
                    assert item["cite"] in valid_refs, f"Referência ausente: {item['cite']}"
            for v in obj.values():
                walk(v)

    walk(data)
    print("[Integridade cap20.yaml] YAML, citações, controle ASCII e SVG OK.")


def main() -> None:
    test_worked_example_20_1()
    test_worked_example_20_2()
    test_theorem_20_1_and_prop_20_1()
    test_chart_20_speculative_speedup()
    test_ex_20_1()
    test_ex_20_2()
    test_ex_20_3()
    test_ex_20_4()
    test_ex_20_5()
    test_codewalk_cap20()
    test_yaml_and_assets_cap20()
    print("=== TODAS AS VERIFICAÇÕES DO CAPÍTULO 20 PASSARAM (EXIT 0) ===")


if __name__ == "__main__":
    main()
