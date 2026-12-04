"""Script de verificacao computacional do Capitulo 07 (SigLIP).

Valida 100% dos calculos do Teorema 7.1, do grafico cap07-chart-clip-vs-siglip,
dos exemplos trabalhados 7.1 e 7.2, do checkpoint 1, das solucoes dos 5 exercicios
e de todos os codewalks executable: true em cap07.yaml.
"""

from pathlib import Path
import math
import subprocess
import sys
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


CHAPTER_PATH = Path(__file__).resolve().parent.parent / "chapters" / "cap07.yaml"


def f_init(b: float, batch_size: int) -> float:
    """Perda inicial esperada f(b) = log(1 + e^-b) + (B - 1) log(1 + e^b)."""
    t_pos = math.log1p(math.exp(-b)) if b >= 0.0 else (-b + math.log1p(math.exp(b)))
    t_neg = math.log1p(math.exp(b)) if b <= 0.0 else (b + math.log1p(math.exp(-b)))
    return t_pos + (batch_size - 1) * t_neg


def sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def verify_thm_7_1() -> None:
    """Confirma Teorema 7.1: f'(b) = B*sigma(b)-1, f''(b) = B*sigma(b)*(1-sigma(b)) > 0, b* = -log(B-1)."""
    eps = 1e-6
    for batch_size in [4, 32, 256, 1024, 8192, 32768]:
        b_star = -math.log(batch_size - 1)
        f_star = f_init(b_star, batch_size)
        f_closed = batch_size * math.log(batch_size) - (batch_size - 1) * math.log(batch_size - 1)
        assert math.isclose(f_star, f_closed, rel_tol=1e-10, abs_tol=1e-12)
        assert math.isclose(sigmoid(b_star), 1.0 / batch_size, rel_tol=1e-12)
        assert math.isclose(batch_size * sigmoid(b_star) - 1.0, 0.0, abs_tol=1e-12)

        # Checa primeira e segunda derivadas por diferencas finitas
        for b_test in [b_star, -10.0, -5.0, 0.0]:
            fp_exact = batch_size * sigmoid(b_test) - 1.0
            fp_num = (f_init(b_test + eps, batch_size) - f_init(b_test - eps, batch_size)) / (2.0 * eps)
            assert math.isclose(fp_exact, fp_num, rel_tol=1e-5, abs_tol=1e-5)

            fpp_exact = batch_size * sigmoid(b_test) * (1.0 - sigmoid(b_test))
            fp_plus = batch_size * sigmoid(b_test + eps) - 1.0
            fp_minus = batch_size * sigmoid(b_test - eps) - 1.0
            fpp_num = (fp_plus - fp_minus) / (2.0 * eps)
            assert fpp_exact > 0.0
            assert math.isclose(fpp_exact, fpp_num, rel_tol=1e-5, abs_tol=1e-6)

        # Em b = 0: f(0) = B log 2, f'(0) = (B - 2)/2
        assert math.isclose(f_init(0.0, batch_size), batch_size * math.log(2.0), rel_tol=1e-12)
        assert math.isclose(batch_size * sigmoid(0.0) - 1.0, (batch_size - 2) / 2.0, rel_tol=1e-12)

    # Checa numeros da prosa para B = 32768 e b0 = -10
    assert math.isclose(-math.log(32767), -10.3972, abs_tol=1e-4)
    assert math.isclose(f_init(-math.log(32767), 32768), 11.3972, abs_tol=1e-4)
    assert math.isclose(f_init(-10.0, 32768), 11.49, abs_tol=0.01)
    assert math.isclose(f_init(0.0, 32768), 22713.05, abs_tol=0.01)


def verify_chart_cap07() -> None:
    """Confirma todos os 24 pontos do grafico cap07-chart-clip-vs-siglip contra a Equacao (7.5)."""
    import yaml  # type: ignore

    doc = yaml.safe_load(CHAPTER_PATH.read_text(encoding="utf-8"))
    chart = next(b for b in doc["blocks"] if b.get("id") == "cap07-chart-clip-vs-siglip")
    b0_grid = [float(x) for x in chart["labels"]]
    assert b0_grid == [-14.0, -12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0]

    batch_sizes = [1024, 8192, 32768]
    assert len(chart["series"]) == 3
    for batch_size, serie in zip(batch_sizes, chart["series"]):
        expected = [math.log10(f_init(b0, batch_size)) for b0 in b0_grid]
        for val_yaml, val_exact in zip(serie["values"], expected):
            assert math.isclose(val_yaml, val_exact, abs_tol=1.5e-3), (
                f"Chart mismatch B={batch_size}: yaml={val_yaml}, exact={val_exact:.4f}"
            )


def verify_checkpoint_1() -> None:
    """Confirma numeros do checkpoint 1 (B = 32 com b0 = -10 vs b* vs b0 = 0)."""
    b_star = -math.log(31)
    assert math.isclose(b_star, -3.4340, abs_tol=1e-4)
    assert math.isclose(f_init(b_star, 32), 4.4499, abs_tol=1e-4)
    assert math.isclose(f_init(-10.0, 32), 10.0015, abs_tol=1e-3)
    assert math.isclose(32.0 * sigmoid(-10.0) - 1.0, -0.9985, abs_tol=1e-3)
    assert math.isclose(f_init(0.0, 32), 22.18, abs_tol=0.01)


def verify_ex_7_1() -> None:
    """Valida Exemplo 7.1 (rastreamento completo para B = 4, t = 2, b = 0 e b = -log 3)."""
    u = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    v = np.array([[0.8, 0.6], [-0.6, 0.8], [-0.8, -0.6], [0.6, -0.8]])
    sim = u @ v.T
    assert np.allclose(sim[0], [0.8, -0.6, -0.8, 0.6], atol=1e-12)

    z = 2.0 * np.eye(4) - 1.0
    t = 2.0

    # b = 0
    s0 = t * sim
    terms0 = np.logaddexp(0.0, -z * s0)
    loss0 = float(np.sum(terms0) / 4.0)
    sig0 = 1.0 / (1.0 + np.exp(-s0))
    grad_b0 = float(np.sum(sig0 - np.eye(4)) / 4.0)
    assert np.allclose(terms0[0], [0.1839, 0.2633, 0.1839, 1.4633], atol=1e-4)
    assert math.isclose(loss0, 2.0944, abs_tol=1e-4)
    assert np.allclose(sig0[0], [0.8320, 0.2315, 0.1680, 0.7685], atol=1e-4)
    assert math.isclose(grad_b0, 1.0000, abs_tol=1e-6)

    # b = -log 3
    b_opt = -math.log(3.0)
    s1 = t * sim + b_opt
    terms1 = np.logaddexp(0.0, -z * s1)
    loss1 = float(np.sum(terms1) / 4.0)
    sig1 = 1.0 / (1.0 + np.exp(-s1))
    grad_b1 = float(np.sum(sig1 - np.eye(4)) / 4.0)
    assert np.allclose(s1[0], [0.5014, -2.2986, -2.6986, 0.1014], atol=1e-4)
    assert np.allclose(terms1[0], [0.4736, 0.0957, 0.0651, 0.7451], atol=1e-4)
    assert math.isclose(loss1, 1.3795, abs_tol=1e-4)
    assert np.allclose(sig1[0], [0.6228, 0.0912, 0.0631, 0.5253], atol=1e-4)
    assert math.isclose(grad_b1, 0.3024, abs_tol=1e-4)
    assert math.isclose((loss0 - loss1) / loss0, 0.3413, abs_tol=1e-3)


def verify_ex_7_2() -> None:
    """Valida Exemplo 7.2 (orcamento de memoria de logits FP32)."""
    mib = 1024 ** 2
    gib = 1024 ** 3
    # B = 32768, D = 64
    b1, d1 = 32768, 64
    bl1 = b1 // d1
    assert bl1 == 512
    assert math.isclose(b1 * b1 * 4 / gib, 4.00, abs_tol=1e-12)
    assert math.isclose(bl1 * b1 * 4 / mib, 64.00, abs_tol=1e-12)
    assert math.isclose(bl1 * bl1 * 4 / mib, 1.00, abs_tol=1e-12)

    # B = 2^20 = 1048576, D = 1024
    b2, d2 = 1048576, 1024
    bl2 = b2 // d2
    assert bl2 == 1024
    assert math.isclose(b2 * b2 * 4 / gib, 4096.00, abs_tol=1e-12)
    assert math.isclose(bl2 * b2 * 4 / mib, 4096.00, abs_tol=1e-12)
    assert math.isclose(bl2 * bl2 * 4 / mib, 4.00, abs_tol=1e-12)


def verify_ex_cap07_01() -> None:
    """Valida Exercicio 1 (warmup: B = 256 e B = 16384)."""
    for batch_size, exp_bstar, exp_fstar, exp_f0, exp_ratio in [
        (256, -5.5413, 6.5432, 177.45, 27.12),
        (16384, -9.7040, 10.7040, 11356.52, 1060.96),
    ]:
        b_star = -math.log(batch_size - 1)
        f_star = f_init(b_star, batch_size)
        f0 = batch_size * math.log(2.0)
        assert math.isclose(b_star, exp_bstar, abs_tol=1e-4)
        assert math.isclose(f_star, exp_fstar, abs_tol=1e-4)
        assert math.isclose(f0, exp_f0, abs_tol=0.01)
        assert math.isclose(f0 / f_star, exp_ratio, abs_tol=0.01)


def verify_ex_cap07_02() -> None:
    """Valida Exercicio 2 (fading: gradiente em triangulo equilatero B = 3)."""
    angles = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]
    u = torch.tensor([[math.cos(a), math.sin(a)] for a in angles], dtype=torch.float64, requires_grad=True)
    v = torch.tensor([[math.cos(a), math.sin(a)] for a in angles], dtype=torch.float64)
    t = 2.0
    b = torch.tensor(-1.0, dtype=torch.float64, requires_grad=True)
    logits = t * (u @ v.T) + b
    labels = 2.0 * torch.eye(3, dtype=torch.float64) - 1.0
    loss = -F.logsigmoid(labels * logits).sum() / 3.0
    loss.backward()

    assert math.isclose(float(u.grad[0, 0].item()), -0.2588, abs_tol=1e-4)
    assert math.isclose(float(u.grad[0, 1].item()), 0.0, abs_tol=1e-12)
    assert math.isclose(float(b.grad.item()), -0.0305, abs_tol=1e-4)


def verify_ex_cap07_03() -> None:
    """Valida Exercicio 3 (engineering: streaming grads por chunk)."""
    # Execucao standalone ja testada via verify_codewalks; aqui conferimos tambem o fator 36x
    batch_size, num_devices = 24, 6
    b_loc = batch_size // num_devices
    assert b_loc == 4
    assert (batch_size * batch_size) // (b_loc * b_loc) == 36


def verify_ex_cap07_04() -> None:
    """Valida Exercicio 4 (proof: assimetria e^delta - delta - 1 em torno de b*)."""
    for delta, exp_asymp in [(-4.0, 3.0183), (4.0, 49.5982)]:
        asymp = math.exp(delta) - delta - 1.0
        assert math.isclose(asymp, exp_asymp, abs_tol=1e-4)

    batch_size = 32768
    b_star = -math.log(batch_size - 1)
    f_star = f_init(b_star, batch_size)
    assert math.isclose(f_init(b_star - 4.0, batch_size) - f_star, 3.0183, abs_tol=1e-4)
    assert math.isclose(f_init(b_star + 4.0, batch_size) - f_star, 49.5544, abs_tol=1e-4)
    # Checa convergencia em B grande
    b_huge = 10_000_000
    bs_huge = -math.log(b_huge - 1)
    for delta in [-4.0, -1.5, 0.5, 2.0, 4.0]:
        ex_val = f_init(bs_huge + delta, b_huge) - f_init(bs_huge, b_huge)
        assert math.isclose(ex_val, math.exp(delta) - delta - 1.0, rel_tol=1e-4, abs_tol=1e-4)


def verify_ex_cap07_05() -> None:
    """Valida Exercicio 5 (interleaved: SigLIP-SO400M 384x384 em D = 128)."""
    batch_size, num_devices, d_c = 32768, 128, 1152
    b_loc = batch_size // num_devices
    mib = 1024 ** 2
    assert b_loc == 256
    m_allgather = (batch_size - b_loc) * d_c * 2 / mib
    m_chunk = b_loc * d_c * 2 / mib
    assert math.isclose(m_allgather, 71.44, abs_tol=0.01)
    assert math.isclose(m_chunk, 0.56, abs_tol=0.01)
    assert math.isclose(m_allgather / m_chunk, 127.0, abs_tol=1e-12)

    m_clip = b_loc * batch_size * 4 / mib
    m_siglip = b_loc * b_loc * 4 / mib
    assert math.isclose(m_clip, 32.00, abs_tol=1e-12)
    assert math.isclose(m_siglip, 0.250, abs_tol=1e-12)
    assert math.isclose(m_clip / m_siglip, 128.0, abs_tol=1e-12)

    # Razao de patches e atencao 224 -> 384 com P = 14
    n_224 = (224 // 14) ** 2
    n_384 = (384 // 14) ** 2
    assert n_224 == 256 and n_384 == 729
    assert math.isclose(n_384 / n_224, 2.8477, abs_tol=0.01)
    assert math.isclose((n_384 / n_224) ** 2, 8.109, abs_tol=0.01)


def extract_executable_codewalks(yaml_path: Path) -> List[Tuple[str, str, List[str]]]:
    """Extrai blocos codewalk com executable: true e suas anotacoes de linhas."""
    import yaml  # type: ignore

    doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    found: List[Tuple[str, str, List[str]]] = []

    def walk(blocks: list) -> None:
        for blk in blocks:
            if not isinstance(blk, dict):
                continue
            if blk.get("type") == "codewalk" and blk.get("executable") is True:
                ann_lines = [a["lines"] for a in blk.get("annotations", [])]
                found.append((blk.get("id", "sem-id"), blk["code"], ann_lines))
            for key in ("blocks", "answer", "prompt", "hint"):
                val = blk.get(key)
                if isinstance(val, list):
                    walk(val)
            if isinstance(blk.get("proof"), dict) and isinstance(blk["proof"].get("blocks"), list):
                walk(blk["proof"]["blocks"])
            if isinstance(blk.get("solution"), dict) and isinstance(blk["solution"].get("steps"), list):
                walk(blk["solution"]["steps"])

    walk(doc.get("blocks", []))
    return found


def verify_codewalks() -> None:
    """Executa standalone todos os codewalks executable: true de cap07.yaml."""
    codewalks = extract_executable_codewalks(CHAPTER_PATH)
    assert len(codewalks) >= 2, f"Esperados >= 2 codewalks executaveis, encontrados {len(codewalks)}"
    for cw_id, code, ann_lines in codewalks:
        total_lines = len(code.rstrip("\n").splitlines())
        for spec in ann_lines:
            for part in spec.split(","):
                bounds = [int(x) for x in part.split("-")]
                assert 1 <= bounds[0] <= bounds[-1] <= total_lines, (
                    f"{cw_id}: anotacao {spec} fora de 1..{total_lines}"
                )
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{cw_id} falhou:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
        assert "OK" in res.stdout, f"{cw_id} nao imprimiu OK: {res.stdout}"


def main() -> None:
    verify_thm_7_1()
    verify_chart_cap07()
    verify_checkpoint_1()
    verify_ex_7_1()
    verify_ex_7_2()
    verify_ex_cap07_01()
    verify_ex_cap07_02()
    verify_ex_cap07_03()
    verify_ex_cap07_04()
    verify_ex_cap07_05()
    verify_codewalks()
    print("cap07_verify.py: TODAS AS VERIFICACOES PASSARAM (0 erros).")


if __name__ == "__main__":
    main()
