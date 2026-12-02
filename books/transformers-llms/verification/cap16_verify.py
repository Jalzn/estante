"""Verificação computacional do Capítulo 16: Curadoria de dados, memória AdamW e paralelismo.

Valida 100% das proposições (MinHash/LSH, Megatron TP), orçamento de 16 B/parâmetro e
ativações, exemplos trabalhados, asset SVG, codewalk executável, soluções dos 5 exercícios
e integridade YAML/bibliográfica de chapters/cap16.yaml.
"""

import math
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
import yaml

GIB = 1024.0 ** 3


def lsh_prob(s_val: float, b_bands: int, r_rows: int) -> float:
    """Curva-S de bandas LSH: 1 - (1 - s^r)^b."""
    return 1.0 - (1.0 - (s_val ** r_rows)) ** b_bands


def test_proposition_minhash_lsh() -> None:
    """Valida Proposição 16.1: estimativa empírica do MinHash e ponto de inflexão exato."""
    rng = np.random.default_rng(1234)
    # Verifica Pr[h_min(A) = h_min(B)] = |A cap B| / |A cup B| por Monte Carlo
    a_set = set(range(0, 60))
    b_set = set(range(20, 100))
    jaccard_exact = len(a_set & b_set) / len(a_set | b_set)  # 40 / 100 = 0.40
    assert math.isclose(jaccard_exact, 0.40, abs_tol=1e-12)

    universe = 100
    trials = 20000
    a_idx = np.array(sorted(a_set))
    b_idx = np.array(sorted(b_set))
    hits = 0
    for _ in range(trials):
        perm = rng.permutation(universe)
        if perm[a_idx].min() == perm[b_idx].min():
            hits += 1
    assert abs(hits / trials - jaccard_exact) < 0.015

    # Verifica segunda derivada nula exatamente em s_infl = ((r-1)/(br-1))^(1/r)
    b_bands, r_rows = 16, 8
    s_infl = ((r_rows - 1.0) / (b_bands * r_rows - 1.0)) ** (1.0 / r_rows)
    ds = 1e-5
    d2 = (lsh_prob(s_infl + ds, b_bands, r_rows) - 2.0 * lsh_prob(s_infl, b_bands, r_rows)
          + lsh_prob(s_infl - ds, b_bands, r_rows)) / (ds ** 2)
    assert abs(d2) < 1e-4
    print(f"[Proposição 16.1] MinHash empírico={hits/trials:.4f} (exato=0.40), s_infl={s_infl:.4f} OK.")


def test_worked_example_minhash() -> None:
    """Valida Exemplo 16.1: (b=16, r=8) versus (b=32, r=4) em n=128."""
    s_star_1 = (1.0 / 16.0) ** (1.0 / 8.0)
    s_infl_1 = (7.0 / 127.0) ** (1.0 / 8.0)
    assert math.isclose(s_star_1, 1.0 / math.sqrt(2.0), abs_tol=1e-12)
    assert math.isclose(s_star_1, 0.7071, abs_tol=1e-4)
    assert math.isclose(s_infl_1, 0.6961, abs_tol=1e-4)
    assert math.isclose(lsh_prob(0.80, 16, 8), 0.947049, abs_tol=1e-4)
    assert math.isclose(lsh_prob(0.40, 16, 8), 0.010434, abs_tol=1e-4)

    s_star_2 = (1.0 / 32.0) ** (1.0 / 4.0)
    assert math.isclose(s_star_2, 0.420448, abs_tol=1e-4)
    assert lsh_prob(0.80, 32, 4) > 0.999999
    assert math.isclose(lsh_prob(0.40, 32, 4), 0.563893, abs_tol=1e-4)
    print("[Exemplo 16.1] Calibração LSH (16x8 vs. 32x4) OK.")


def test_activation_memory_modelo_7b() -> None:
    """Valida Equação (16.3) e economia de activation checkpointing no modelo-7B."""
    l_layers, d, h_q, h_kv, d_k, d_ff = 32, 4096, 32, 8, 128, 14336
    b_size, seq_t = 4, 4096
    lin_layer = b_size * seq_t * (10 * d + 4 * h_kv * d_k + 8 * d_ff)
    quad_layer = 4 * b_size * h_q * (seq_t ** 2)

    assert math.isclose(lin_layer / GIB, 2.4375, abs_tol=1e-12)
    assert math.isclose(quad_layer / GIB, 8.0000, abs_tol=1e-12)
    assert math.isclose((l_layers * lin_layer) / GIB, 78.0, abs_tol=1e-12)
    assert math.isclose((l_layers * quad_layer) / GIB, 256.0, abs_tol=1e-12)
    total_no_ckpt = (l_layers * (lin_layer + quad_layer)) / GIB
    assert math.isclose(total_no_ckpt, 334.0, abs_tol=1e-12)

    ckpt_inputs = (l_layers * 2 * b_size * seq_t * d) / GIB
    assert math.isclose(ckpt_inputs, 4.0, abs_tol=1e-12)
    total_ckpt = ckpt_inputs + (lin_layer + quad_layer) / GIB
    assert math.isclose(total_ckpt, 14.4375, abs_tol=1e-12)
    assert math.isclose(total_no_ckpt / total_ckpt, 23.134, rel_tol=1e-3)
    print(f"[Ativações modelo-7B] Sem ckpt={total_no_ckpt:.2f} GiB -> Com ckpt={total_ckpt:.2f} GiB OK.")


def test_worked_example_paralelismo() -> None:
    """Valida Exemplo 16.2: perfil 7B nominal em 4/8 GPUs e bolha PP (P=4, M=16)."""
    n_nom = 7.0e9
    assert math.isclose(16.0 * n_nom / 1e9, 112.0, abs_tol=1e-9)
    assert math.isclose(16.0 * n_nom / GIB, 104.31, abs_tol=0.01)

    # N_d = 4
    assert math.isclose((4 + 12 / 4) * n_nom / GIB, 45.63, abs_tol=0.01)
    assert math.isclose((2 + 14 / 4) * n_nom / GIB, 35.86, abs_tol=0.01)
    assert math.isclose((16 / 4) * n_nom / GIB, 26.08, abs_tol=0.01)

    # N_d = 8
    assert math.isclose((4 + 12 / 8) * n_nom / GIB, 35.86, abs_tol=0.01)
    assert math.isclose((2 + 14 / 8) * n_nom / GIB, 24.45, abs_tol=0.01)
    assert math.isclose((16 / 8) * n_nom / GIB, 13.04, abs_tol=0.01)

    # Pipeline P=4, M=16 e menor M para < 5%
    bubble = (4 - 1) / (16 + 4 - 1)
    assert math.isclose(bubble, 0.157895, abs_tol=1e-5)
    assert (3 / (57 + 3)) >= 0.05
    assert (3 / (58 + 3)) < 0.05
    assert math.isclose(3 / 61, 0.04918, abs_tol=1e-4)
    print("[Exemplo 16.2] 7B nominal em 4/8 GPUs e bolha PP (P=4, M=16, M_min=58) OK.")


def test_ex_16_1() -> None:
    """Valida Exercício 1 (warmup): modelo 70B em N_d = 64 GPUs."""
    n70 = 70.0e9
    expected = [
        (16.0, 1120.0, 1043.08),
        (4.0 + 12.0 / 64.0, 293.125, 272.99),
        (2.0 + 14.0 / 64.0, 155.3125, 144.65),
        (16.0 / 64.0, 17.5, 16.30),
    ]
    for bpp, gb_exp, gib_exp in expected:
        assert math.isclose(bpp * n70 / 1e9, gb_exp, abs_tol=1e-3)
        assert math.isclose(bpp * n70 / GIB, gib_exp, abs_tol=0.01)
    print("[Exercício 16.1] Modelo 70B em N_d=64 OK.")


def test_ex_16_2() -> None:
    """Valida Exercício 2 (fading): LSH n=100, (20, 5) vs. (10, 10)."""
    assert math.isclose((1.0 / 20.0) ** (1.0 / 5.0), 0.5493, abs_tol=1e-4)
    assert math.isclose(lsh_prob(0.50, 20, 5), 0.470051, abs_tol=1e-4)
    assert math.isclose(lsh_prob(0.80, 20, 5), 0.999644, abs_tol=1e-4)

    assert math.isclose((1.0 / 10.0) ** (1.0 / 10.0), 0.7943, abs_tol=1e-4)
    assert math.isclose(lsh_prob(0.50, 10, 10), 0.009723, abs_tol=1e-4)
    assert math.isclose(lsh_prob(0.80, 10, 10), 0.678860, abs_tol=1e-4)
    print("[Exercício 16.2] LSH n=100 (20x5 vs. 10x10) OK.")


def test_ex_16_3() -> None:
    """Valida Exercício 3 (application): modelo-7B exato (8.030B) em 8 GPUs de 80 GiB."""
    l_layers, d, h_q, h_kv, d_k, d_ff, vocab = 32, 4096, 32, 8, 128, 14336, 128256
    p_attn = 2 * d * d + 2 * d * (h_kv * d_k)
    p_ffn = 3 * d * d_ff
    p_norm = 2 * d
    n_exact = l_layers * (p_attn + p_ffn + p_norm) + 2 * vocab * d + d
    assert n_exact == 8_030_261_248

    states_z3 = (2.0 * n_exact) / GIB
    assert math.isclose(states_z3, 14.96, abs_tol=0.01)
    assert math.isclose(states_z3 + 334.0, 348.96, abs_tol=0.01)
    assert math.isclose(states_z3 + 14.4375, 29.40, abs_tol=0.01)
    print("[Exercício 16.3] Orçamento total modelo-7B exato em 8 GPUs OK.")


def test_ex_16_4() -> None:
    """Valida Exercício 4 (diagnosis): TP corrigido (coluna/coluna -> linha) em SwiGLU."""
    rng = np.random.default_rng(77)
    bt, d, d_ff, n_t = 5, 12, 24, 4
    x = rng.standard_normal((bt, d))
    wg = rng.standard_normal((d, d_ff))
    wu = rng.standard_normal((d, d_ff))
    wd = rng.standard_normal((d_ff, d))

    def silu(arr: np.ndarray) -> np.ndarray:
        return arr / (1.0 + np.exp(-arr))

    y_ref = (silu(x @ wg) * (x @ wu)) @ wd
    chunk = d_ff // n_t
    y_tp = sum(
        (silu(x @ wg[:, k * chunk : (k + 1) * chunk]) * (x @ wu[:, k * chunk : (k + 1) * chunk]))
        @ wd[k * chunk : (k + 1) * chunk, :]
        for k in range(n_t)
    )
    assert np.allclose(y_ref, y_tp, atol=1e-12)
    print("[Exercício 16.4] TP SwiGLU corrigido (1 AllReduce) OK.")


def test_ex_16_5() -> None:
    """Valida Exercício 5 (interleaved): checkpointing (8/6) + bolha PP (P=8, M=16)."""
    bubble = 7.0 / 23.0
    eff = 16.0 / 23.0
    wc_factor = (8.0 / 6.0) / eff
    assert math.isclose(bubble, 0.304348, abs_tol=1e-5)
    assert math.isclose(wc_factor, 23.0 / 12.0, abs_tol=1e-12)
    assert math.isclose(wc_factor, 1.916667, abs_tol=1e-5)

    assert (7.0 / (63 + 7)) >= 0.10
    assert (7.0 / (64 + 7)) < 0.10
    assert math.isclose(7.0 / 71.0, 0.09859, abs_tol=1e-4)
    print("[Exercício 16.5] Fator wall-clock (1.9167x) e M_min=64 OK.")


def test_yaml_assets_and_codewalks() -> None:
    """Valida integridade YAML, asset SVG físico, citações, annotations e codewalk."""
    book_root = Path(__file__).resolve().parent.parent
    cap_path = book_root / "chapters" / "cap16.yaml"
    refs_path = book_root / "references.yaml"

    data = yaml.safe_load(cap_path.read_text(encoding="utf-8"))
    refs_data = yaml.safe_load(refs_path.read_text(encoding="utf-8"))
    valid_refs = {r["id"] for r in refs_data["references"]}

    assert data["id"] == "cap16"
    assert data["status"] == "rascunho"
    assert data["reading_time_min"] == 14

    ctrl_re = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
    cite_re = re.compile(r"@([a-zA-Z0-9_-]+)")
    future_link_re = re.compile(r"\]\(cap(?:1[7-9]|2[0-9])")
    seen_ids = set()

    def walk(obj: object) -> None:
        if isinstance(obj, str):
            assert not ctrl_re.search(obj), f"Controle ASCII detectado: {obj!r}"
            assert not future_link_re.search(obj), f"Link proibido para cap17+: {obj!r}"
            for key in cite_re.findall(obj):
                assert key in valid_refs, f"Chave bibliográfica inexistente: {key}"
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
        elif isinstance(obj, dict):
            if "id" in obj and isinstance(obj["id"], str) and obj.get("type"):
                bid = obj["id"]
                assert bid.startswith("cap16-"), f"ID sem prefixo cap16-: {bid}"
                assert bid not in seen_ids, f"ID duplicado: {bid}"
                seen_ids.add(bid)
            if "cite" in obj and isinstance(obj["cite"], str):
                assert obj["cite"] in valid_refs, f"cite inexistente: {obj['cite']}"
            for val in obj.values():
                walk(val)

    walk(data)
    exercises = [b for b in data["blocks"] if b.get("type") == "exercise"]
    assert [e["level"] for e in exercises] == ["warmup", "fading", "application", "diagnosis", "interleaved"]
    assert [e["number"] for e in exercises] == [1, 2, 3, 4, 5]

    diag = next(b for b in data["blocks"] if b.get("id") == "cap16-diag-memoria-paralelismo")
    assert diag["engine"] == "svg_asset"
    assert (book_root / diag["src"]).is_file(), f"SVG ausente: {diag['src']}"

    codewalk_count = 0
    for block in data["blocks"]:
        if block.get("type") == "codewalk" and block.get("executable") is True:
            code = block["code"]
            n_lines = len(code.splitlines())
            for ann in block.get("annotations", []):
                for part in ann["lines"].split(","):
                    if "-" in part:
                        a, b = map(int, part.split("-"))
                        assert 1 <= a <= b <= n_lines, f"Range inválido {part} (total {n_lines})"
                    else:
                        a = int(part)
                        assert 1 <= a <= n_lines, f"Linha inválida {a} (total {n_lines})"
            res = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"Codewalk {block.get('id')} falhou:\n{res.stderr}"
            print(f"[Codewalk {block.get('id')}]\n{res.stdout.strip()}")
            codewalk_count += 1
    assert codewalk_count >= 1
    print(f"[YAML cap16] Íntegro: {len(seen_ids)} IDs únicos, SVG OK, 5 exercícios e {codewalk_count} codewalk(s) OK.")


if __name__ == "__main__":
    test_proposition_minhash_lsh()
    test_worked_example_minhash()
    test_activation_memory_modelo_7b()
    test_worked_example_paralelismo()
    test_ex_16_1()
    test_ex_16_2()
    test_ex_16_3()
    test_ex_16_4()
    test_ex_16_5()
    test_yaml_assets_and_codewalks()
    print("OK: todas as verificações do Capítulo 16 passaram.")
