"""Verificação computacional do Capítulo 19: FlashAttention (softmax online, tiling e E/S).

Valida 100% dos teoremas (softmax online exata, complexidade de E/S HBM), exemplos
trabalhados (incluindo alinhamento com os números da animação flash-tiling.mp4),
codewalk executável em PyTorch (forward + backward), soluções dos 5 exercícios e
integridade YAML/assets/bibliográfica de chapters/cap19.yaml.
"""

import math
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
import torch
import yaml

MIB = 1024.0 ** 2
GIB = 1024.0 ** 3
BOOK_DIR = Path(__file__).resolve().parent.parent
CAP19_PATH = BOOK_DIR / "chapters" / "cap19.yaml"
REFS_PATH = BOOK_DIR / "references.yaml"


def test_theorem_19_1_online_softmax() -> None:
    """Valida Teorema 19.1: exatidão da softmax online em partição arbitrária multi-bloco."""
    rng = np.random.default_rng(1901)
    T, d = 64, 16
    S = rng.normal(0.0, 2.5, size=(8, T))
    V = rng.normal(0.0, 1.0, size=(T, d))

    # Referência global em 3 passadas
    m_ref = S.max(axis=1, keepdims=True)
    exp_ref = np.exp(S - m_ref)
    l_ref = exp_ref.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        O_ref = (exp_ref / l_ref) @ V

    # Online softmax em partições desiguais
    splits = [0, 7, 19, 31, 48, 64]
    m_cur = np.full((8, 1), -np.inf)
    l_cur = np.zeros((8, 1))
    O_cur = np.zeros((8, d))
    for a, b in zip(splits[:-1], splits[1:]):
        S_blk = S[:, a:b]
        V_blk = V[a:b, :]
        m_blk = S_blk.max(axis=1, keepdims=True)
        m_new = np.maximum(m_cur, m_blk)
        alpha = np.exp(m_cur - m_new)
        P_tilde = np.exp(S_blk - m_new)
        l_new = alpha * l_cur + P_tilde.sum(axis=1, keepdims=True)
        O_cur = (alpha * l_cur * O_cur + P_tilde @ V_blk) / l_new
        m_cur, l_cur = m_new, l_new

    assert np.allclose(m_cur, m_ref, atol=1e-14)
    assert np.allclose(l_cur, l_ref, atol=1e-13)
    assert np.allclose(O_cur, O_ref, atol=1e-13)
    print(f"[Teorema 19.1] max|O_online - O_ref|={np.max(np.abs(O_cur - O_ref)):.2e} OK.")


def test_worked_example_19_1() -> None:
    """Valida Exemplo 19.1 e alinhamento exato com a animação flash-tiling.mp4."""
    s1 = np.array([2.0, 1.5], dtype=np.float64)
    V1 = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float64)
    s2 = np.array([3.0, 2.0], dtype=np.float64)
    V2 = np.array([[2.0, 1.0], [-1.0, 0.0]], dtype=np.float64)

    m1 = float(s1.max())
    p1_tilde = np.exp(s1 - m1)
    l1 = float(p1_tilde.sum())
    o1 = (p1_tilde @ V1) / l1

    assert math.isclose(m1, 2.0, abs_tol=1e-12)
    assert math.isclose(l1, 1.60653066, abs_tol=1e-6)
    assert round(l1, 2) == 1.61  # número exibido na animação
    assert np.allclose(o1, [0.62245933, 0.75508134], atol=1e-6)

    m_new = max(m1, float(s2.max()))
    alpha = math.exp(m1 - m_new)
    p2_tilde = np.exp(s2 - m_new)
    l2_local = float(p2_tilde.sum())
    l_new = alpha * l1 + l2_local
    o_new = (alpha * l1 * o1 + p2_tilde @ V2) / l_new

    assert math.isclose(m_new, 3.0, abs_tol=1e-12)
    assert math.isclose(alpha, 0.36787944, abs_tol=1e-6)
    assert round(alpha, 2) == 0.37  # número exibido na animação
    assert math.isclose(l_new, 1.95888904, abs_tol=1e-6)
    assert round(l_new, 2) == 1.96  # número exibido na animação
    assert np.allclose(o_new, [1.02098687, 0.73830640], atol=1e-6)

    # Referência global
    s_all = np.concatenate([s1, s2])
    V_all = np.vstack([V1, V2])
    p_all = np.exp(s_all - s_all.max())
    p_all /= p_all.sum()
    o_ref = p_all @ V_all
    assert np.allclose(p_all, [0.18780004, 0.11390648, 0.51049344, 0.18780004], atol=1e-6)
    assert np.max(np.abs(o_new - o_ref)) < 1e-14
    print(f"[Exemplo 19.1] m1=2.00->3.00, l1=1.61->1.96, o_new={np.round(o_new, 6)} OK.")


def test_worked_example_19_2() -> None:
    """Valida Exemplo 19.2: tráfego HBM em T=4096 para d=128 (Br=128) e d=64 (Br=256)."""
    T = 4096
    # Perfil (a): d=128, Br=128 -> Tr=32
    d_a, Br_a = 128, 128
    Tr_a = T // Br_a
    std_a_mib = (4 * T * d_a + 4 * T * T) * 2 / MIB
    fa_nc_a_mib = (2 * T * d_a + 2 * Tr_a * T * d_a) * 2 / MIB
    fa_c_a_mib = (2 * T * d_a + (Tr_a + 1) * T * d_a) * 2 / MIB
    assert math.isclose(std_a_mib, 132.0, abs_tol=1e-12)
    assert math.isclose(fa_nc_a_mib, 66.0, abs_tol=1e-12)
    assert math.isclose(fa_c_a_mib, 35.0, abs_tol=1e-12)
    assert math.isclose(std_a_mib / fa_c_a_mib, 3.77142857, abs_tol=1e-5)
    # Checagem SRAM por SM: 4 * 128 * 128 * 2B + 128 * 128 * 4B = 192 KiB
    assert (4 * 128 * 128 * 2 + 128 * 128 * 4) == 192 * 1024

    # Perfil (b): d=64, Br=256 -> Tr=16
    d_b, Br_b = 64, 256
    Tr_b = T // Br_b
    std_b_mib = (4 * T * d_b + 4 * T * T) * 2 / MIB
    fa_nc_b_mib = (2 * T * d_b + 2 * Tr_b * T * d_b) * 2 / MIB
    fa_c_b_mib = (2 * T * d_b + (Tr_b + 1) * T * d_b) * 2 / MIB
    assert math.isclose(std_b_mib, 130.0, abs_tol=1e-12)
    assert math.isclose(fa_nc_b_mib, 17.0, abs_tol=1e-12)
    assert math.isclose(fa_c_b_mib, 9.5, abs_tol=1e-12)
    assert math.isclose(std_b_mib / fa_nc_b_mib, 7.6470588, abs_tol=1e-4)
    assert math.isclose(std_b_mib / fa_c_b_mib, 13.6842105, abs_tol=1e-4)
    print("[Exemplo 19.2] Orçamento HBM d=128 (3.77x) e d=64 (7.65x / 13.68x) OK.")


def test_ex_19_1() -> None:
    """Valida Exercício 1 (warmup): softmax online com máximo decrescente."""
    s1 = np.array([4.0, 2.0], dtype=np.float64)
    V1 = np.array([[2.0, 1.0], [0.0, 3.0]], dtype=np.float64)
    s2 = np.array([2.0, 1.0], dtype=np.float64)
    V2 = np.array([[-1.0, 2.0], [3.0, 0.0]], dtype=np.float64)

    m1 = float(s1.max())
    l1 = float(np.exp(s1 - m1).sum())
    o1 = (np.exp(s1 - m1) @ V1) / l1
    m_new = max(m1, float(s2.max()))
    alpha = math.exp(m1 - m_new)
    p2 = np.exp(s2 - m_new)
    l_new = alpha * l1 + float(p2.sum())
    o_new = (alpha * l1 * o1 + p2 @ V2) / l_new

    assert math.isclose(m1, 4.0) and math.isclose(m_new, 4.0) and math.isclose(alpha, 1.0)
    assert math.isclose(l1, 1.13533528, abs_tol=1e-6)
    assert np.allclose(o1, [1.76159416, 1.23840584], atol=1e-6)
    assert math.isclose(l_new, 1.32045763, abs_tol=1e-6)
    assert np.allclose(o_new, [1.52524842, 1.26976919], atol=1e-6)

    s_all = np.concatenate([s1, s2])
    V_all = np.vstack([V1, V2])
    p_all = np.exp(s_all - s_all.max())
    p_all /= p_all.sum()
    assert np.allclose(p_all @ V_all, o_new, atol=1e-14)
    print("[Exercício 19.1] Softmax online com máximo decrescente OK.")


def test_ex_19_2() -> None:
    """Valida Exercício 2 (fading): HBM em T=8192 no modelo-7B."""
    T, d, Br, H, L = 8192, 128, 128, 32, 32
    Tr = T // Br
    assert Tr == 64
    td_mib = (T * d * 2) / MIB
    assert math.isclose(td_mib, 2.0, abs_tol=1e-12)
    std_mib = (4 * T * d + 4 * T * T) * 2 / MIB
    fa_c_mib = (2 * T * d + (Tr + 1) * T * d) * 2 / MIB
    assert math.isclose(std_mib, 520.0, abs_tol=1e-12)
    assert math.isclose(fa_c_mib, 134.0, abs_tol=1e-12)
    assert math.isclose(std_mib / fa_c_mib, 3.880597, abs_tol=1e-5)

    tot_std_gib = std_mib * (H * L) / 1024.0
    tot_fa_gib = fa_c_mib * (H * L) / 1024.0
    assert math.isclose(tot_std_gib, 520.0, abs_tol=1e-12)
    assert math.isclose(tot_fa_gib, 134.0, abs_tol=1e-12)
    assert math.isclose(tot_std_gib - tot_fa_gib, 386.0, abs_tol=1e-12)
    print("[Exercício 19.2] T=8192 modelo-7B (520 GiB -> 134 GiB, 3.88x) OK.")


def test_ex_19_3() -> None:
    """Valida Exercício 3 (engineering): redução associativa FlashDecoding em S=4 segmentos."""
    m = np.array([1.0, 2.5, 2.0, 0.5], dtype=np.float64)
    l = np.array([1.5, 1.2, 2.0, 1.8], dtype=np.float64)
    o = np.array([2.0, -1.0, 4.0, 0.5], dtype=np.float64)

    m_global = float(m.max())
    u = np.exp(m - m_global) * l
    l_global = float(u.sum())
    o_final = float((u * o).sum() / l_global)

    assert math.isclose(m_global, 2.5)
    assert np.allclose(u, [0.33469524, 1.20000000, 1.21306132, 0.24360351], atol=1e-6)
    assert math.isclose(l_global, 2.99136007, abs_tol=1e-6)
    assert math.isclose(o_final, 1.48542362, abs_tol=1e-6)

    # Verifica equivalência com formulação compacta via L^(s) = m^(s) + log(l^(s))
    L_s = m + np.log(l)
    w = np.exp(L_s - L_s.max())
    w /= w.sum()
    o_compact = float((w * o).sum())
    assert math.isclose(o_compact, o_final, abs_tol=1e-14)
    assert math.isclose(m_global + math.log(l_global), 3.595728, abs_tol=1e-5)
    print(f"[Exercício 19.3] FlashDecoding S=4: l_global={l_global:.6f}, o_final={o_final:.6f} OK.")


def test_ex_19_4() -> None:
    """Valida Exercício 4 (proof): identidade D_i = c_i, estabilidade S_ij - L_i <= 0 e memória."""
    rng = np.random.default_rng(1904)
    T, d = 32, 16
    S = rng.normal(0.0, 3.0, size=(T, T))
    # Máscara causal
    mask = np.triu(np.full((T, T), -np.inf), k=1)
    S_m = S + mask
    V = rng.normal(0.0, 1.0, size=(T, d))
    G_O = rng.normal(0.0, 1.0, size=(T, d))

    m = S_m.max(axis=1, keepdims=True)
    l = np.exp(S_m - m).sum(axis=1, keepdims=True)
    L = m + np.log(l)
    assert np.all(l >= 1.0 - 1e-15)
    assert np.all(S_m - L <= 1e-15)

    P = np.exp(S_m - L)
    P_ref = np.exp(S_m - m) / l
    assert np.allclose(P, P_ref, atol=1e-14)

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        O = P @ V
        G_P = G_O @ V.T
    D = (G_O * O).sum(axis=1)
    c = (G_P * P).sum(axis=1)
    assert np.allclose(D, c, atol=1e-13)

    # Memória no modelo-7B (L=32, H=32, B=4, T=4096)
    mem_P_gib = 4 * 32 * 32 * (4096 ** 2) * 2 / GIB
    mem_L_gib = 4 * 32 * 32 * 4096 * 4 / GIB
    assert math.isclose(mem_P_gib, 128.0, abs_tol=1e-12)
    assert math.isclose(mem_L_gib, 0.0625, abs_tol=1e-12)
    assert math.isclose(mem_P_gib / mem_L_gib, 2048.0, abs_tol=1e-12)
    print("[Exercício 19.4] D_i = c_i, S_ij - L_i <= 0 e compressão 2048x OK.")


def test_ex_19_5() -> None:
    """Valida Exercício 5 (interleaved): ativações modelo-7B com FlashAttention + GQA."""
    ativ_lin = 78.0
    ativ_quad = 256.0
    ativ_tot = ativ_lin + ativ_quad
    ativ_flash = ativ_lin + 0.0625
    red_pct = (ativ_tot - ativ_flash) / ativ_tot * 100.0
    ratio = ativ_tot / ativ_flash
    assert math.isclose(ativ_tot, 334.0, abs_tol=1e-12)
    assert math.isclose(ativ_flash, 78.0625, abs_tol=1e-12)
    assert math.isclose(red_pct, 76.628, abs_tol=1e-2)
    assert math.isclose(ratio, 4.2786, abs_tol=1e-3)
    print(f"[Exercício 19.5] Ativações 334 -> {ativ_flash:.4f} GiB (-{red_pct:.2f}%, {ratio:.2f}x) OK.")


def test_codewalk_cap19() -> None:
    """Executa todos os blocos codewalk executáveis de cap19.yaml e valida linhas de anotações."""
    data = yaml.safe_load(CAP19_PATH.read_text(encoding="utf-8"))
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


def test_yaml_and_assets_cap19() -> None:
    """Valida integridade YAML, ausência de controles ASCII, citações e assets de cap19.yaml."""
    raw = CAP19_PATH.read_text(encoding="utf-8")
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
            if obj.get("type") == "animation":
                for field in ("src", "poster"):
                    asset = BOOK_DIR / obj[field]
                    assert asset.exists(), f"Asset ausente: {asset}"
            if obj.get("type") == "references":
                for item in obj["items"]:
                    assert item["cite"] in valid_refs, f"Referência ausente: {item['cite']}"
            for v in obj.values():
                walk(v)

    walk(data)
    print("[Integridade cap19.yaml] YAML, citações, controle ASCII e assets OK.")


def main() -> None:
    test_theorem_19_1_online_softmax()
    test_worked_example_19_1()
    test_worked_example_19_2()
    test_ex_19_1()
    test_ex_19_2()
    test_ex_19_3()
    test_ex_19_4()
    test_ex_19_5()
    test_codewalk_cap19()
    test_yaml_and_assets_cap19()
    print("=== TODAS AS VERIFICAÇÕES DO CAPÍTULO 19 PASSARAM (EXIT 0) ===")


if __name__ == "__main__":
    main()
