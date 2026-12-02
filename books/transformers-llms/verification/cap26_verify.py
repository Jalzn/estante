"""Verificacao computacional do Capitulo 26: Avaliacao cientifica de LLMs.

Valida 100% do Teorema 26.1 (UMVUE pass@k e estabilidade numerica), Exemplo 26.1,
Exemplo 26.2 (MLE de Bradley-Terry vs. Elo online), Checkpoints 26.1 e 26.2,
solucoes dos 5 exercicios, execucao standalone do codewalk executavel, integridade
YAML, citacoes bibliograficas e ranges de linhas das anotacoes de cap26.yaml.
"""

import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Dict, List, Tuple
import numpy as np
import yaml

BOOK_DIR = Path(__file__).resolve().parent.parent
CAP26_PATH = BOOK_DIR / "chapters" / "cap26.yaml"
REFS_PATH = BOOK_DIR / "references.yaml"


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    """Estimador UMVUE numericamente estavel: 1 - prod_{i=n-c+1}^n (1 - k/i)."""
    if n - c < k:
        return 1.0
    i_vals = np.arange(n - c + 1, n + 1, dtype=np.float64)
    return 1.0 - float(np.prod(1.0 - k / i_vals))


def pass_at_k_comb(n: int, c: int, k: int) -> float:
    """Forma combinatoria exata para n moderado."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def solve_bradley_terry_mle(
    W: np.ndarray, max_iter: int = 3000, tol: float = 1e-14
) -> Tuple[np.ndarray, np.ndarray]:
    """Solver MM de Bradley-Terry com restricao sum(s) = 0 e escala Elo."""
    M = W.shape[0]
    pi = np.ones(M, dtype=np.float64)
    N = W + W.T
    wins = W.sum(axis=1)
    for _ in range(max_iter):
        denom = np.zeros(M, dtype=np.float64)
        for i in range(M):
            for j in range(M):
                if i != j and N[i, j] > 0:
                    denom[i] += N[i, j] / (pi[i] + pi[j])
        pi_new = wins / denom
        pi_new /= math.exp(float(np.mean(np.log(pi_new))))
        if float(np.max(np.abs(np.log(pi_new) - np.log(pi)))) < tol:
            pi = pi_new
            break
        pi = pi_new
    s = np.log(pi)
    s -= float(np.mean(s))
    elo = (400.0 / math.log(10.0)) * s + 1000.0
    return s, elo


def test_theorem_26_1_pass_at_k() -> None:
    """Valida Teorema 26.1 (nao enviesamento exato, estabilidade e UMVUE vs. indicador I_0)."""
    for n, k in [(10, 3), (12, 4), (20, 5), (8, 1), (5, 5)]:
        for p in [0.05, 0.2, 0.3, 0.5, 0.85]:
            true_pk = 1.0 - (1.0 - p) ** k
            e_umvue = 0.0
            e_naive = 0.0
            var_umvue = 0.0
            for c in range(n + 1):
                prob = math.comb(n, c) * (p ** c) * ((1.0 - p) ** (n - c))
                u = pass_at_k_unbiased(n, c, k)
                u_comb = pass_at_k_comb(n, c, k)
                assert math.isclose(u, u_comb, abs_tol=1e-14)
                e_umvue += prob * u
                e_naive += prob * (1.0 - (1.0 - c / n) ** k)
                var_umvue += prob * ((u - true_pk) ** 2)
            assert math.isclose(e_umvue, true_pk, abs_tol=1e-14)
            # Variancia do UMVUE <= variancia do indicador elementar I_0 (Rao-Blackwell)
            var_i0 = true_pk * (1.0 - true_pk)
            assert var_umvue <= var_i0 + 1e-14
            if k >= 2:
                assert e_naive < true_pk  # Jensen estrito
            else:
                assert math.isclose(e_naive, true_pk, abs_tol=1e-14)

    # Testa estabilidade numerica para n = 500 (onde 500! estoura float64)
    val_large = pass_at_k_unbiased(500, 25, 10)
    val_large_comb = pass_at_k_comb(500, 25, 10)
    assert math.isfinite(val_large)
    assert math.isclose(val_large, val_large_comb, abs_tol=1e-13)
    print("[Teorema 26.1] UMVUE exato, Rao-Blackwell e estabilidade n=500 OK.")


def test_worked_example_26_1() -> None:
    """Valida Exemplo 26.1: n=10, k=3, p=0.3 (pontual c=3, c=8 e esperancas exatas)."""
    n, k, p = 10, 3, 0.3
    true_pk = 1.0 - (1.0 - p) ** k
    assert math.isclose(true_pk, 0.657, abs_tol=1e-15)

    # c = 3
    u_c3 = pass_at_k_unbiased(n, 3, k)
    assert math.isclose(u_c3, 17.0 / 24.0, abs_tol=1e-14)
    assert math.isclose(u_c3, 0.7083333333333334, abs_tol=1e-12)
    naive_c3 = 1.0 - (1.0 - 3 / 10) ** 3
    assert math.isclose(naive_c3, 0.657, abs_tol=1e-15)

    # c = 8 -> n - c = 2 < 3
    assert pass_at_k_unbiased(n, 8, k) == 1.0
    assert math.isclose(1.0 - (1.0 - 0.8) ** 3, 0.992, abs_tol=1e-15)

    # Esperancas exatas sobre Binomial(10, 0.3)
    e_umvue = sum(
        math.comb(n, c) * (p ** c) * ((1.0 - p) ** (n - c)) * pass_at_k_unbiased(n, c, k)
        for c in range(n + 1)
    )
    e_naive = sum(
        math.comb(n, c) * (p ** c) * ((1.0 - p) ** (n - c)) * (1.0 - (1.0 - c / n) ** k)
        for c in range(n + 1)
    )
    assert math.isclose(e_umvue, 0.657, abs_tol=1e-15)
    assert math.isclose(e_naive, 0.613740, abs_tol=1e-6)
    bias = e_naive - true_pk
    assert math.isclose(bias, -0.043260, abs_tol=1e-6)
    assert math.isclose((bias / true_pk) * 100.0, -6.58447, abs_tol=1e-2)
    print(f"[Exemplo 26.1] true={true_pk:.3f}, E[UMVUE]={e_umvue:.15f}, E[naive]={e_naive:.6f} OK.")


def test_worked_example_26_2() -> None:
    """Valida Exemplo 26.2: Arena de 4 modelos (MLE Bradley-Terry, Elo e invariancia)."""
    # 75% win rate -> 400*log10(3)
    elo_75 = 400.0 * math.log10(3.0)
    assert math.isclose(elo_75, 190.8485, abs_tol=1e-3)

    W = np.array([
        [0, 30, 35, 38],
        [10, 0, 28, 34],
        [5, 12, 0, 26],
        [2, 6, 14, 0],
    ], dtype=np.float64)
    s, elo = solve_bradley_terry_mle(W)
    assert np.allclose(s, [1.470178, 0.361870, -0.555319, -1.276729], atol=1e-5)
    assert np.allclose(elo, [1255.40, 1062.86, 903.53, 778.21], atol=1e-2)
    assert math.isclose(float(np.sum(s)), 0.0, abs_tol=1e-13)

    p_ab = 1.0 / (1.0 + math.exp(-(s[0] - s[1])))
    assert math.isclose(p_ab, 0.7518, abs_tol=1e-4)
    assert math.isclose(elo[0] - elo[1], 192.54, abs_tol=1e-2)
    print("[Exemplo 26.2] BT-MLE s, Elo e P(A>B)=0.7518 OK.")


def test_checkpoints_26() -> None:
    """Valida Checkpoints 26.1 e 26.2."""
    # Checkpoint 26.1: n=5, k=5, c=1
    assert pass_at_k_unbiased(5, 1, 5) == 1.0
    assert math.isclose(1.0 - (4.0 / 5.0) ** 5, 0.67232, abs_tol=1e-5)

    # Checkpoint 26.2: M=400, n10=22, n01=16
    M, n10, n01 = 400, 22, 16
    delta = (n10 - n01) / M
    se_paired = math.sqrt(n10 + n01 - (n10 - n01) ** 2 / M) / M
    chi2_cc = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    assert math.isclose(delta, 0.015, abs_tol=1e-12)
    assert math.isclose(se_paired, 0.01539, abs_tol=1e-4)
    assert math.isclose(chi2_cc, 25.0 / 38.0, abs_tol=1e-12)
    assert chi2_cc < 3.8415
    print("[Checkpoints 26.1 & 26.2] Jensen n=k=5 e McNemar chi2=0.658 OK.")


def test_ex_26_1() -> None:
    """Valida Exercicio 26.1 (warmup): n=8, c=2 (k=1,2,4) e c=5 (k=4)."""
    assert math.isclose(pass_at_k_unbiased(8, 2, 1), 0.25, abs_tol=1e-14)
    assert math.isclose(pass_at_k_unbiased(8, 2, 2), 13.0 / 28.0, abs_tol=1e-14)
    assert math.isclose(pass_at_k_unbiased(8, 2, 4), 11.0 / 14.0, abs_tol=1e-14)
    assert math.isclose(1.0 - 0.75 ** 2, 0.4375, abs_tol=1e-14)
    assert math.isclose(1.0 - 0.75 ** 4, 0.68359375, abs_tol=1e-12)
    assert pass_at_k_unbiased(8, 5, 4) == 1.0
    assert math.isclose(1.0 - (3.0 / 8.0) ** 4, 1.0 - 81.0 / 4096.0, abs_tol=1e-14)
    print("[Exercicio 26.1] Warmup pass@k OK.")


def test_ex_26_2() -> None:
    """Valida Exercicio 26.2 (fading): 3 modelos Bradley-Terry e transitividade."""
    s_raw = np.array([math.log(6.0), math.log(2.0), 0.0], dtype=np.float64)
    s = s_raw - float(np.mean(s_raw))
    elo = (400.0 / math.log(10.0)) * s + 1000.0
    assert np.allclose(s, [0.963457, -0.135155, -0.828302], atol=1e-5)
    assert np.allclose(elo, [1167.37, 976.52, 856.11], atol=1e-2)
    p13 = 1.0 / (1.0 + math.exp(-(s[0] - s[2])))
    assert math.isclose(p13, 6.0 / 7.0, abs_tol=1e-14)
    assert math.isclose(float(np.sum(elo)), 3000.0, abs_tol=1e-10)
    print("[Exercicio 26.2] Fading 3 modelos BT/Elo e P(1>3)=6/7 OK.")


def test_ex_26_3() -> None:
    """Valida Exercicio 26.3 (engineering): McNemar pareado vs. nao pareado + swap."""
    n11, n10, n01, n00 = 270, 34, 18, 78
    M = n11 + n10 + n01 + n00
    assert M == 400
    p_a = (n11 + n10) / M
    p_b = (n11 + n01) / M
    delta = p_a - p_b
    assert math.isclose(p_a, 0.76, abs_tol=1e-14)
    assert math.isclose(p_b, 0.72, abs_tol=1e-14)
    assert math.isclose(delta, 0.04, abs_tol=1e-14)

    se_ind = math.sqrt((p_a * (1.0 - p_a) + p_b * (1.0 - p_b)) / M)
    se_paired = math.sqrt(n10 + n01 - (n10 - n01) ** 2 / M) / M
    chi2_cc = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    assert math.isclose(se_ind, 0.03098387, abs_tol=1e-5)
    assert math.isclose(delta / se_ind, 1.29099, abs_tol=1e-3)
    assert math.isclose(se_paired, 0.01791647, abs_tol=1e-5)
    assert math.isclose(delta / se_paired, 2.23258, abs_tol=1e-3)
    assert math.isclose(chi2_cc, 225.0 / 52.0, abs_tol=1e-14)
    assert chi2_cc > 3.8415

    # Testa funcao de agregacao livre de vies de posicao
    def aggregate_swapped_judgments(forward: List[str], backward: List[str]) -> Dict[str, float]:
        wins_a = wins_b = ties = consistent = 0
        for f_v, b_v in zip(forward, backward):
            if f_v == b_v:
                consistent += 1
                if f_v == "A":
                    wins_a += 1
                elif f_v == "B":
                    wins_b += 1
                else:
                    ties += 1
            else:
                ties += 1
        n = len(forward)
        return {
            "wins_A": float(wins_a),
            "wins_B": float(wins_b),
            "ties": float(ties),
            "position_consistency_rate": consistent / n,
        }

    # Juiz 100% enviesado para posicao 1 (forward="A", backward="B") -> 0 vitorias espurias
    res_biased = aggregate_swapped_judgments(["A", "A", "A"], ["B", "B", "B"])
    assert res_biased["wins_A"] == 0.0 and res_biased["wins_B"] == 0.0
    assert res_biased["ties"] == 3.0 and res_biased["position_consistency_rate"] == 0.0
    res_mix = aggregate_swapped_judgments(["A", "B", "A", "tie"], ["A", "A", "A", "tie"])
    assert res_mix["wins_A"] == 2.0 and res_mix["ties"] == 2.0
    assert math.isclose(res_mix["position_consistency_rate"], 0.75, abs_tol=1e-12)
    print("[Exercicio 26.3] McNemar pareado (chi2=4.3269) e swap aggregator OK.")


def test_ex_26_4() -> None:
    """Valida Exercicio 26.4 (proof): Laplaciano da Hessiana negativa de Bradley-Terry."""
    W = np.array([
        [0, 30, 35, 38],
        [10, 0, 28, 34],
        [5, 12, 0, 26],
        [2, 6, 14, 0],
    ], dtype=np.float64)
    N = W + W.T
    s_hat, _ = solve_bradley_terry_mle(W)

    # Constroi -H(s_hat) analiticamente e compara com diferencas finitas centrais
    def log_lik(s_vec: np.ndarray) -> float:
        total = 0.0
        for i in range(4):
            for j in range(4):
                if i != j and W[i, j] > 0:
                    diff = s_vec[i] - s_vec[j]
                    total += W[i, j] * (-math.log1p(math.exp(-diff)))
        return total

    neg_H = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            if i != j:
                p_ij = 1.0 / (1.0 + math.exp(-(s_hat[i] - s_hat[j])))
                c_ij = N[i, j] * p_ij * (1.0 - p_ij)
                neg_H[i, i] += c_ij
                neg_H[i, j] = -c_ij

    # Checa forma quadratica v^T (-H) v == sum_{i<j} c_ij (v_i - v_j)^2 para 20 vetores
    rng = np.random.default_rng(2604)
    for _ in range(20):
        v = rng.normal(size=4)
        v -= v.mean()  # subespaco sum(v)=0
        qf = float(v @ neg_H @ v)
        expected_qf = 0.0
        for i in range(4):
            for j in range(i + 1, 4):
                p_ij = 1.0 / (1.0 + math.exp(-(s_hat[i] - s_hat[j])))
                expected_qf += N[i, j] * p_ij * (1.0 - p_ij) * ((v[i] - v[j]) ** 2)
        assert math.isclose(qf, expected_qf, abs_tol=1e-12)
        assert qf > 0.0

    # Checa autovalores: exatamente 1 zero (vetor 1) e 3 estritamente positivos
    eigvals = np.linalg.eigvalsh(neg_H)
    assert math.isclose(float(eigvals[0]), 0.0, abs_tol=1e-12)
    assert float(eigvals[1]) > 1.0

    # Checa derivada segunda numerica na diagonal (passo otimo 1e-4 para 2a ordem em float64)
    eps = 1e-4
    for k in range(4):
        e_k = np.zeros(4)
        e_k[k] = eps
        h_kk_num = (log_lik(s_hat + e_k) - 2.0 * log_lik(s_hat) + log_lik(s_hat - e_k)) / (eps ** 2)
        assert math.isclose(-h_kk_num, neg_H[k, k], rel_tol=1e-6)
    print("[Exercicio 26.4] Laplaciano -H(s), autovalores e diferencas finitas OK.")


def test_ex_26_5() -> None:
    """Valida Exercicio 26.5 (interleaved): cruzamento pass@1 vs. pass@16 em k*=3."""
    def passk_a(k: int) -> float:
        return 0.50 * (1.0 - 0.60 ** k)

    def passk_b(k: int) -> float:
        return 0.35 * (1.0 - 0.10 ** k)

    assert math.isclose(passk_a(1), 0.2000, abs_tol=1e-12)
    assert math.isclose(passk_b(1), 0.3150, abs_tol=1e-12)
    assert math.isclose(passk_a(2), 0.3200, abs_tol=1e-12)
    assert math.isclose(passk_b(2), 0.3465, abs_tol=1e-12)
    assert math.isclose(passk_a(3), 0.3920, abs_tol=1e-12)
    assert math.isclose(passk_b(3), 0.34965, abs_tol=1e-12)
    assert math.isclose(passk_a(16), 0.499859, abs_tol=1e-6)
    assert math.isclose(passk_b(16), 0.350000, abs_tol=1e-6)
    assert passk_a(2) < passk_b(2) and passk_a(3) > passk_b(3)
    print("[Exercicio 26.5] Interleaved pass@k cruzamento em k*=3 OK.")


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


def test_yaml_and_codewalks() -> None:
    """Valida YAML, controles ASCII, citacoes, anotacoes e executa codewalks standalone."""
    raw = CAP26_PATH.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw)
    refs_doc = yaml.safe_load(REFS_PATH.read_text(encoding="utf-8"))
    ref_ids = {r["id"] for r in refs_doc["references"]}

    assert doc["id"] == "cap26"
    assert doc["status"] == "rascunho"

    # Verifica ausencia de caracteres de controle ASCII (escapes YAML quebrados)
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

    # Executa todos os codewalks executable: true e valida ranges de linhas
    all_blocks = _collect_blocks(doc["blocks"])
    exec_count = 0
    for b in all_blocks:
        if b.get("type") == "codewalk":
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
    assert exec_count >= 1
    print("[YAML & Codewalks] cap26.yaml integro, citacoes e ranges validos.")


def main() -> None:
    test_theorem_26_1_pass_at_k()
    test_worked_example_26_1()
    test_worked_example_26_2()
    test_checkpoints_26()
    test_ex_26_1()
    test_ex_26_2()
    test_ex_26_3()
    test_ex_26_4()
    test_ex_26_5()
    test_yaml_and_codewalks()
    print("\n=== TODOS OS TESTES DE CAP26 PASSARAM COM SUCESSO ===")


if __name__ == "__main__":
    main()
