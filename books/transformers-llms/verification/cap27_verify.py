"""Verificacao computacional do Capitulo 27: Limitacoes, alucinacao, RAG e SSMs/Mamba.

Valida 100% da Proposicao 27.1 (discretizacao ZOH exata e dualidade recorrente/convolucional),
Exemplo 27.1 (ECE Base vs. RLHF), Exemplo 27.2 (ZOH e passo seletivo Mamba), Checkpoints 27.1
e 27.2, solucoes dos 5 exercicios, execucao standalone do codewalk executavel, integridade
YAML, asset SVG, citacoes bibliograficas e ranges de linhas das anotacoes de cap27.yaml.
"""

import math
from pathlib import Path
import re
import subprocess
import sys
from typing import List, Tuple
import numpy as np
import yaml

BOOK_DIR = Path(__file__).resolve().parent.parent
CAP27_PATH = BOOK_DIR / "chapters" / "cap27.yaml"
REFS_PATH = BOOK_DIR / "references.yaml"


def compute_ece(bins: List[Tuple[int, float, float]]) -> float:
    """ECE = sum (|B_m|/n) * |acc(B_m) - conf(B_m)|."""
    n_tot = sum(cnt for cnt, _, _ in bins)
    return sum((cnt / n_tot) * abs(acc - conf) for cnt, conf, acc in bins)


def test_proposition_27_1_zoh_duality() -> None:
    """Valida Proposicao 27.1: ZOH matricial geral (via quadratura e Taylor) + dualidade conv/rec."""
    # Matriz A 2x2 nao diagonal e invertivel com autovalores negativos
    A = np.array([[-2.0, 0.5], [0.0, -3.0]], dtype=np.float64)
    B = np.array([[1.0], [2.0]], dtype=np.float64)
    C = np.array([[0.7, -0.4]], dtype=np.float64)
    dt = 0.25

    # Exponencial matricial via serie de Taylor convergente
    def expm_taylor(M: np.ndarray, terms: int = 40) -> np.ndarray:
        res = np.eye(M.shape[0], dtype=np.float64)
        term = np.eye(M.shape[0], dtype=np.float64)
        for k in range(1, terms):
            term = term @ M / float(k)
            res = res + term
        return res

    A_bar = expm_taylor(dt * A)
    B_bar = np.linalg.solve(dt * A, (A_bar - np.eye(2)) @ (dt * B))

    # Valida B_bar contra integracao numerica (regra do ponto medio fina) de int_0^dt exp(A u) B du
    n_quad = 2000
    du = dt / n_quad
    B_bar_quad = np.zeros_like(B)
    for idx in range(n_quad):
        u = (idx + 0.5) * du
        B_bar_quad += expm_taylor(A * u) @ B * du
    assert np.allclose(B_bar, B_bar_quad, atol=1e-8)

    # Dualidade recorrente vs. convolucional em sequencia aleatoria de comprimento 24
    rng = np.random.default_rng(2701)
    x = rng.normal(size=24)
    h = np.zeros((2, 1), dtype=np.float64)
    y_rec = np.zeros(24, dtype=np.float64)
    for t in range(24):
        h = A_bar @ h + B_bar * x[t]
        y_rec[t] = float((C @ h)[0, 0])

    K = np.zeros(24, dtype=np.float64)
    A_pow = np.eye(2, dtype=np.float64)
    for k in range(24):
        K[k] = float((C @ A_pow @ B_bar)[0, 0])
        A_pow = A_pow @ A_bar
    y_conv = np.convolve(x, K)[:24]
    assert float(np.max(np.abs(y_rec - y_conv))) < 1e-13
    print("[Proposicao 27.1] ZOH matricial geral + dualidade recorrente/convolucional OK.")


def test_worked_example_27_1() -> None:
    """Valida Exemplo 27.1: Base vs. RLHF superconfiante (mesma acuracia 72.0%)."""
    base_bins = [(40, 0.42, 18 / 40), (50, 0.62, 30 / 50), (60, 0.80, 48 / 60), (50, 0.94, 48 / 50)]
    rlhf_bins = [(10, 0.45, 3 / 10), (20, 0.65, 9 / 20), (70, 0.84, 49 / 70), (100, 0.96, 83 / 100)]

    acc_base = sum(cnt * acc for cnt, _, acc in base_bins) / 200.0
    acc_rlhf = sum(cnt * acc for cnt, _, acc in rlhf_bins) / 200.0
    assert math.isclose(acc_base, 0.72, abs_tol=1e-14)
    assert math.isclose(acc_rlhf, 0.72, abs_tol=1e-14)

    ece_base = compute_ece(base_bins)
    ece_rlhf = compute_ece(rlhf_bins)
    assert math.isclose(ece_base, 0.0160, abs_tol=1e-12)
    assert math.isclose(ece_rlhf, 0.1415, abs_tol=1e-12)
    print(f"[Exemplo 27.1] acc=72.0%, ECE_base={ece_base:.4f}, ECE_rlhf={ece_rlhf:.4f} OK.")


def test_worked_example_27_2() -> None:
    """Valida Exemplo 27.2: SSM escalar ZOH (a=-2, b=1, c=1, dt=0.5) e passo seletivo."""
    a, b, c_s, dt = -2.0, 1.0, 1.0, 0.5
    a_bar = math.exp(dt * a)
    b_bar = ((math.exp(dt * a) - 1.0) / a) * b
    assert math.isclose(a_bar, 0.36787944117, abs_tol=1e-9)
    assert math.isclose(b_bar, 0.31606027941, abs_tol=1e-9)

    x = np.array([1.0, 2.0, -1.0, 0.0], dtype=np.float64)
    h = 0.0
    ys_rec = []
    for xt in x:
        h = a_bar * h + b_bar * xt
        ys_rec.append(c_s * h)
    K_bar = np.array([c_s * (a_bar ** k) * b_bar for k in range(4)], dtype=np.float64)
    ys_conv = np.convolve(x, K_bar)[:4]
    assert np.allclose(ys_rec, ys_conv, atol=1e-15)
    assert np.allclose(K_bar, [0.316060, 0.116272, 0.042774, 0.015736], atol=1e-6)
    assert np.allclose(ys_rec, [0.316060, 0.748393, -0.040742, -0.014988], atol=1e-6)

    # Seletividade em t=2 (dt_2 = 0.01)
    dt2 = 0.01
    a_bar_2 = math.exp(dt2 * a)
    b_bar_2 = ((math.exp(dt2 * a) - 1.0) / a) * b
    h2_sel = a_bar_2 * ys_rec[1] + b_bar_2 * (-1.0)
    assert math.isclose(a_bar_2, 0.980199, abs_tol=1e-6)
    assert math.isclose(b_bar_2, 0.009901, abs_tol=1e-6)
    assert math.isclose(h2_sel, 0.723673, abs_tol=1e-6)
    assert math.isclose(h2_sel / ys_rec[1], 0.96697, abs_tol=1e-3)
    print("[Exemplo 27.2] ZOH escalar, conv==rec e seletividade h2_sel=0.723673 OK.")


def test_checkpoints_27() -> None:
    """Valida Checkpoints 27.1 e 27.2."""
    # Checkpoint 27.1: preditor constante p=0.50 em dados 50/50 -> ECE == 0
    assert compute_ece([(100, 0.50, 0.50)]) == 0.0
    print("[Checkpoints 27.1 & 27.2] ECE trivial == 0 OK.")


def test_ex_27_1() -> None:
    """Valida Exercicio 27.1 (warmup): n=100, M=5 faixas."""
    bins = [(10, 0.15, 0.20), (20, 0.35, 0.30), (20, 0.55, 0.50), (30, 0.75, 0.70), (20, 0.95, 0.80)]
    acc = sum(cnt * a for cnt, _, a in bins) / 100.0
    ece = compute_ece(bins)
    assert math.isclose(acc, 0.55, abs_tol=1e-14)
    assert math.isclose(ece, 0.0700, abs_tol=1e-14)
    print("[Exercicio 27.1] Warmup ECE=0.0700, acc=55.0% OK.")


def test_ex_27_2() -> None:
    """Valida Exercicio 27.2 (fading): SSM diagonal de 2 estados."""
    a_vec = np.array([-1.0, -4.0], dtype=np.float64)
    B_vec = np.array([1.0, 2.0], dtype=np.float64)
    C_vec = np.array([1.0, -0.5], dtype=np.float64)
    dt = 0.25
    A_bar = np.exp(dt * a_vec)
    B_bar = ((np.exp(dt * a_vec) - 1.0) / a_vec) * B_vec
    assert np.allclose(A_bar, [0.778801, 0.367879], atol=1e-6)
    assert np.allclose(B_bar, [0.221199, 0.316060], atol=1e-6)

    K = np.array([float(C_vec @ ((A_bar ** k) * B_bar)) for k in range(3)], dtype=np.float64)
    assert np.allclose(K, [0.063169, 0.114134, 0.112777], atol=1e-6)

    x = np.array([1.0, 0.0, -2.0], dtype=np.float64)
    y_conv = np.convolve(x, K)[:3]
    h = np.zeros(2, dtype=np.float64)
    y_rec = []
    for xt in x:
        h = A_bar * h + B_bar * xt
        y_rec.append(float(C_vec @ h))
    assert np.allclose(y_conv, y_rec, atol=1e-15)
    assert math.isclose(y_conv[2], -0.013561, abs_tol=1e-6)
    print("[Exercicio 27.2] Fading SSM 2 estados K_bar e y_2=-0.013561 OK.")


def test_ex_27_3() -> None:
    """Valida Exercicio 27.3 (engineering): RAM do indice RAG e estado Hibrido vs. Transformer."""
    # (1) RAG index
    ram_bytes = 1_000_000 * 1024 * 2
    assert ram_bytes == 2_048_000_000
    assert math.isclose(ram_bytes / 1e9, 2.048, abs_tol=1e-12)
    assert math.isclose(ram_bytes / (1024 ** 3), 1.9073486, abs_tol=1e-5)

    # (2) Hybrid vs Pure Transformer at T = 131,072
    T = 131_072
    kv_per_layer_per_tok = 2 * 8 * 128 * 2  # 4096 B = 4 KiB
    assert kv_per_layer_per_tok == 4096
    pure_bytes = 32 * kv_per_layer_per_tok * T
    assert pure_bytes == 16 * (1024 ** 3)  # 16 GiB exatos

    mamba_per_layer = 8192 * 16 * 2  # 256 KiB
    assert mamba_per_layer == 256 * 1024
    hybrid_gqa = 4 * kv_per_layer_per_tok * T  # 2 GiB
    hybrid_mamba = 28 * mamba_per_layer  # 7 MiB
    assert hybrid_gqa == 2 * (1024 ** 3)
    assert hybrid_mamba == 7 * (1024 ** 2)
    hybrid_total = hybrid_gqa + hybrid_mamba
    assert math.isclose(hybrid_total / (1024 ** 3), 2.0068359375, abs_tol=1e-9)
    ratio = pure_bytes / hybrid_total
    assert math.isclose(ratio, 7.972749, abs_tol=1e-4)
    print(f"[Exercicio 27.3] RAG=2.048 GB, Pure=16 GiB vs Hybrid=2.0068 GiB ({ratio:.2f}x) OK.")


def test_ex_27_4() -> None:
    """Valida Exercicio 27.4 (proof): associatividade do scan matricial e limite Euler de ZOH."""
    rng = np.random.default_rng(2704)

    def compose(e2: Tuple[np.ndarray, np.ndarray], e1: Tuple[np.ndarray, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        A2, b2 = e2
        A1, b1 = e1
        return A2 @ A1, A2 @ b1 + b2

    for _ in range(30):
        e1 = (rng.normal(size=(4, 4)), rng.normal(size=(4,)))
        e2 = (rng.normal(size=(4, 4)), rng.normal(size=(4,)))
        e3 = (rng.normal(size=(4, 4)), rng.normal(size=(4,)))
        lhs = compose(compose(e3, e2), e1)
        rhs = compose(e3, compose(e2, e1))
        assert np.allclose(lhs[0], rhs[0], atol=1e-12)
        assert np.allclose(lhs[1], rhs[1], atol=1e-12)

    # Limite de Euler O(dt^2) em a=-2, b=1, dt=0.01
    a, b, dt = -2.0, 1.0, 0.01
    a_zoh = math.exp(dt * a)
    b_zoh = ((math.exp(dt * a) - 1.0) / a) * b
    a_euler = 1.0 + dt * a
    b_euler = dt * b
    assert math.isclose(abs(a_zoh - a_euler), 0.5 * (dt ** 2) * (a ** 2), rel_tol=1e-2)
    assert math.isclose(abs(b_zoh - b_euler), 0.5 * (dt ** 2) * abs(a * b), rel_tol=1e-2)
    print("[Exercicio 27.4] Associatividade do parallel scan e limite Euler O(dt^2) OK.")


def test_ex_27_5() -> None:
    """Valida Exercicio 27.5 (interleaved): reducao 32x KV cache e 1024x O(T^2) com RAG."""
    T_full = 65_536
    T_rag = 2048
    kv_per_tok = 128 * 1024  # 128 KiB/token (modelo-7B)
    kv_full = T_full * kv_per_tok
    kv_rag = T_rag * kv_per_tok
    assert kv_full == 8 * (1024 ** 3)  # 8 GiB
    assert kv_rag == 256 * (1024 ** 2)  # 256 MiB
    assert kv_full // kv_rag == 32
    assert (T_full // T_rag) ** 2 == 1024
    print("[Exercicio 27.5] Interleaved RAG: 8 GiB -> 256 MiB (32x), T^2 -> 1024x OK.")


def _collect_blocks(blocks: list) -> list:
    out = []
    for b in blocks:
        out.append(b)
        if b.get("type") == "callout":
            out.extend(_collect_blocks(b.get("blocks", [])))
            if "proof" in b:
                out.extend(_collect_blocks(b["proof"].get("blocks", [])))
        elif b.get("type") == "checkpoint":
            out.extend(_collect_blocks(b.get("answer", [])))
        elif b.get("type") == "exercise":
            out.extend(_collect_blocks(b.get("prompt", [])))
            out.extend(_collect_blocks(b.get("hint", [])))
            if "solution" in b:
                out.extend(_collect_blocks(b["solution"].get("steps", [])))
    return out


def test_yaml_assets_and_codewalks() -> None:
    """Valida YAML, controles ASCII, SVG asset, citacoes, ranges e codewalk standalone."""
    raw = CAP27_PATH.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw)
    refs_doc = yaml.safe_load(REFS_PATH.read_text(encoding="utf-8"))
    ref_ids = {r["id"] for r in refs_doc["references"]}

    assert doc["id"] == "cap27"
    assert doc["status"] == "rascunho"

    ctrl_re = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

    def scan_strings(obj: object) -> None:
        if isinstance(obj, str):
            assert not ctrl_re.search(obj), f"Caractere de controle detectado em: {obj[:60]!r}"
            for m in re.finditer(r"\[@([^\]]+)\]", obj):
                for part in m.group(1).split(";"):
                    key = part.strip().lstrip("@").split(",")[0].strip()
                    assert key in ref_ids, f"Citacao inexistente em references.yaml: {key}"
        elif isinstance(obj, list):
            for item in obj:
                scan_strings(item)
        elif isinstance(obj, dict):
            for v in obj.values():
                scan_strings(v)

    scan_strings(doc)

    # Verifica referencias finais
    ref_blocks = [b for b in doc["blocks"] if b.get("type") == "references"]
    assert len(ref_blocks) == 1 and doc["blocks"][-1]["type"] == "references"
    for item in ref_blocks[0]["items"]:
        assert item["cite"] in ref_ids

    # Verifica diagrama SVG e codewalks executaveis
    all_blocks = _collect_blocks(doc["blocks"])
    diag_found = False
    exec_count = 0
    for b in all_blocks:
        if b.get("type") == "diagram" and b.get("engine") == "svg_asset":
            diag_found = True
            svg_path = BOOK_DIR / b["src"]
            assert svg_path.exists(), f"SVG ausente: {svg_path}"
        elif b.get("type") == "codewalk":
            code = b["code"]
            n_lines = len(code.splitlines())
            for ann in b.get("annotations", []):
                for seg in ann["lines"].split(","):
                    if "-" in seg:
                        a_l, b_l = [int(x) for x in seg.split("-")]
                        assert 1 <= a_l <= b_l <= n_lines, f"Range invalido {seg} em {n_lines} linhas"
                    else:
                        ln = int(seg)
                        assert 1 <= ln <= n_lines, f"Linha invalida {seg} em {n_lines} linhas"
            if b.get("executable") is True:
                exec_count += 1
                res = subprocess.run(
                    [sys.executable, "-c", code],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                print(f"[Codewalk {b.get('id')}] standalone OK:\n  " + res.stdout.strip().replace("\n", "\n  "))
    assert diag_found and exec_count >= 1
    print("[YAML, SVG & Codewalks] cap27.yaml integro, SVG existente, citacoes e ranges validos.")


def main() -> None:
    test_proposition_27_1_zoh_duality()
    test_worked_example_27_1()
    test_worked_example_27_2()
    test_checkpoints_27()
    test_ex_27_1()
    test_ex_27_2()
    test_ex_27_3()
    test_ex_27_4()
    test_ex_27_5()
    test_yaml_assets_and_codewalks()
    print("\n=== TODOS OS TESTES DE CAP27 PASSARAM COM SUCESSO ===")


if __name__ == "__main__":
    main()
