"""Script de verificacao computacional do Capitulo 08 (Modality Gap e Codificadores Hibridos).

Valida 100% dos calculos do Teorema 8.1, dos exemplos trabalhados 8.1 e 8.2,
das solucoes dos 5 exercicios e de todos os codewalks executable: true em cap08.yaml.
"""

from pathlib import Path
import math
import subprocess
import sys
from typing import List, Tuple

import numpy as np


CHAPTER_PATH = Path(__file__).resolve().parent.parent / "chapters" / "cap08.yaml"


def sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def infonce_s1_exact(theta: float, alpha: float, tau: float) -> Tuple[float, float, float]:
    """Retorna (L, L', L'') exatos da Equacao (8.4) para o modelo simetrico de 2 pares em S^1."""
    sin_a = math.sin(alpha)
    m1 = 2.0 * math.sin(theta - alpha) * sin_a
    m2 = -2.0 * math.sin(theta + alpha) * sin_a
    dm1 = 2.0 * math.cos(theta - alpha) * sin_a
    dm2 = -2.0 * math.cos(theta + alpha) * sin_a
    d2m1 = -2.0 * math.sin(theta - alpha) * sin_a
    d2m2 = 2.0 * math.sin(theta + alpha) * sin_a

    s1 = sigmoid(m1 / tau)
    s2 = sigmoid(m2 / tau)
    loss = 0.5 * (float(np.logaddexp(0.0, m1 / tau)) + float(np.logaddexp(0.0, m2 / tau)))
    dloss = (0.5 / tau) * (s1 * dm1 + s2 * dm2)
    d2loss = (0.5 / tau) * (
        (s1 * (1.0 - s1) / tau) * (dm1 ** 2) + s1 * d2m1
        + (s2 * (1.0 - s2) / tau) * (dm2 ** 2) + s2 * d2m2
    )
    return loss, dloss, d2loss


def verify_thm_8_1() -> None:
    """Confirma Teorema 8.1: forma fechada vs matriz 2x2, derivada numerica, alta tau e barreira em baixa tau."""
    eps = 1e-6
    for alpha_deg in [15.0, 25.0, 30.0, 45.0]:
        alpha = math.radians(alpha_deg)
        for tau in [0.07, 0.3, 1.0]:
            for th_deg in [15.0, 60.0, 120.0, 135.0, 150.0]:
                th = math.radians(th_deg)
                # Compara Equacao (8.4) contra definicao matricial direta de InfoNCE simetrica
                u = np.array([[math.cos(alpha), math.sin(alpha)], [math.cos(alpha), -math.sin(alpha)]])
                v = np.array([
                    [math.cos(th + alpha), math.sin(th + alpha)],
                    [math.cos(th - alpha), math.sin(th - alpha)],
                ])
                s_mat = (u @ v.T) / tau
                l_i2t = 0.5 * (
                    float(np.logaddexp(0.0, s_mat[0, 1] - s_mat[0, 0]))
                    + float(np.logaddexp(0.0, s_mat[1, 0] - s_mat[1, 1]))
                )
                l_t2i = 0.5 * (
                    float(np.logaddexp(0.0, s_mat[1, 0] - s_mat[0, 0]))
                    + float(np.logaddexp(0.0, s_mat[0, 1] - s_mat[1, 1]))
                )
                l_mat = 0.5 * (l_i2t + l_t2i)

                loss, dloss, d2loss = infonce_s1_exact(th, alpha, tau)
                assert math.isclose(loss, l_mat, rel_tol=1e-10, abs_tol=1e-12)

                lp, dlp, _ = infonce_s1_exact(th + eps, alpha, tau)
                lm, dlm, _ = infonce_s1_exact(th - eps, alpha, tau)
                assert math.isclose(dloss, (lp - lm) / (2.0 * eps), rel_tol=1e-5, abs_tol=1e-5)
                assert math.isclose(d2loss, (dlp - dlm) / (2.0 * eps), rel_tol=1e-3, abs_tol=1e-3)

    # Parte 2: limite de alta temperatura tau * L'(theta) -> sin^2(alpha) * sin(theta)
    alpha = math.pi / 6.0
    for th in [0.4, 1.2, 2.3]:
        _, dloss_big, _ = infonce_s1_exact(th, alpha, tau=1e4)
        expected = (math.sin(alpha) ** 2) * math.sin(th)
        assert math.isclose(1e4 * dloss_big, expected, rel_tol=1e-4)

    # Parte 3: sinais no TVI para alpha < pi/4 e tau pequeno
    for alpha_deg in [15.0, 20.0, 30.0]:
        a = math.radians(alpha_deg)
        tau = 0.02
        _, dl1, _ = infonce_s1_exact(math.pi / 2.0, a, tau)
        _, dl2, _ = infonce_s1_exact(3.0 * math.pi / 4.0, a, tau)
        _, dl3, _ = infonce_s1_exact(math.pi - a / 2.0, a, tau)
        assert dl1 > 0.0
        assert dl2 < 0.0
        assert dl3 > 0.0


def verify_ex_8_1() -> None:
    """Valida Exemplo 8.1 (alpha = 30 deg em theta = 0, 120, 135, 150 deg sob tau = 0.07 e 1.0)."""
    alpha = math.pi / 6.0
    expected_low = {
        0: (0.0008, 0.0000),
        120: (7.1433, 0.0049),
        135: (6.9117, -1.6818),
        150: (6.5325, 0.0000),
    }
    for th_deg, (exp_l, exp_dl) in expected_low.items():
        loss, dloss, d2loss = infonce_s1_exact(math.radians(th_deg), alpha, tau=0.07)
        assert math.isclose(loss, exp_l, abs_tol=1e-4)
        assert math.isclose(dloss, exp_dl, abs_tol=1e-4)
        if th_deg == 150:
            assert math.isclose(d2loss, 19.32, abs_tol=0.01)

    # Raiz exata da barreira perto de 120.04 deg
    lo, hi = math.radians(119.0), math.radians(122.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if infonce_s1_exact(mid, alpha, 0.07)[1] > 0.0:
            lo = mid
        else:
            hi = mid
    assert math.isclose(math.degrees(0.5 * (lo + hi)), 120.04, abs_tol=0.01)

    expected_high = {
        0: (0.4741, 0.0000),
        120: (0.8937, 0.1635),
        135: (0.9303, 0.1167),
        150: (0.9551, 0.0740),
    }
    for th_deg, (exp_l, exp_dl) in expected_high.items():
        loss, dloss, _ = infonce_s1_exact(math.radians(th_deg), alpha, tau=1.0)
        assert math.isclose(loss, exp_l, abs_tol=1e-4)
        assert math.isclose(dloss, exp_dl, abs_tol=1e-4)

    # Distancias em 150 deg
    d_intra = 2.0 * math.sin(alpha)
    d_inter = 2.0 * math.sin(math.radians(75.0))
    d_gap = 2.0 * math.cos(alpha) * math.sin(math.radians(75.0))
    assert math.isclose(d_intra, 1.0000, abs_tol=1e-6)
    assert math.isclose(d_inter, 1.9319, abs_tol=1e-4)
    assert math.isclose(d_gap, 1.6730, abs_tol=1e-4)
    assert d_intra < d_inter


def verify_ex_8_2() -> None:
    """Valida Exemplo 8.2 (SVA com L_sva = 16 e grades 16x16, 32x32, 48x48)."""
    q_count = 16 ** 2
    n_concat = 16 ** 2 + 32 ** 2 + 48 ** 2
    p_global = q_count * n_concat
    p_sva = q_count * (1 ** 2 + 2 ** 2 + 3 ** 2)
    assert q_count == 256
    assert n_concat == 3584
    assert p_global == 917504
    assert p_sva == 3584
    assert math.isclose(p_global / p_sva, 256.0, abs_tol=1e-12)
    assert math.isclose(n_concat / q_count, 14.0, abs_tol=1e-12)
    assert math.isclose((n_concat / q_count) ** 2, 196.0, abs_tol=1e-12)


def verify_ex_cap08_01() -> None:
    """Valida Exercicio 1 (warmup: alpha = 15 deg, theta = 48 deg)."""
    a = math.radians(15.0)
    th = math.radians(48.0)
    u1 = np.array([math.cos(a), math.sin(a)])
    u2 = np.array([math.cos(-a), math.sin(-a)])
    v1 = np.array([math.cos(th + a), math.sin(th + a)])
    v2 = np.array([math.cos(th - a), math.sin(th - a)])

    ubar = 0.5 * (u1 + u2)
    vbar = 0.5 * (v1 + v2)
    d_gap = float(np.linalg.norm(ubar - vbar))
    d_intra = float(np.linalg.norm(u1 - u2))
    d_inter = float(np.linalg.norm(u1 - v1))

    assert np.allclose(ubar, [0.9659, 0.0000], atol=1e-4)
    assert np.allclose(vbar, [0.6463, 0.7178], atol=1e-4)
    assert math.isclose(d_gap, 0.7857, abs_tol=1e-4)
    assert math.isclose(d_intra, 0.5176, abs_tol=1e-4)
    assert math.isclose(d_inter, 0.8135, abs_tol=1e-4)
    assert d_intra < d_inter
    assert math.isclose((d_inter - d_intra) / d_inter, 0.3637, abs_tol=1e-3)


def verify_ex_cap08_02() -> None:
    """Valida Exercicio 2 (fading: invariancia aditiva ortogonal em theta = 60 deg)."""
    th = math.radians(60.0)
    c2 = math.cos(th / 2.0) ** 2
    s2 = math.sin(th / 2.0) ** 2
    assert math.isclose(c2, 0.75, abs_tol=1e-12)
    assert math.isclose(s2, 0.25, abs_tol=1e-12)

    t_orig = 1.0 / 0.07
    t_new = t_orig / c2
    tau_new = 1.0 / t_new
    assert math.isclose(t_orig, 14.2857, abs_tol=1e-4)
    assert math.isclose(t_new, 19.0476, abs_tol=1e-4)
    assert math.isclose(tau_new, 0.05250, abs_tol=1e-5)

    # Checa igualdade exata das probabilidades softmax em um lote aleatorio em S^15 -> S^16
    rng = np.random.default_rng(82)
    u_sem = rng.normal(size=(8, 16))
    u_sem /= np.linalg.norm(u_sem, axis=-1, keepdims=True)
    v_sem = rng.normal(size=(8, 16))
    v_sem /= np.linalg.norm(v_sem, axis=-1, keepdims=True)

    u_gap = np.concatenate([math.cos(th / 2.0) * u_sem, np.full((8, 1), math.sin(th / 2.0))], axis=-1)
    v_gap = np.concatenate([math.cos(th / 2.0) * v_sem, np.full((8, 1), -math.sin(th / 2.0))], axis=-1)
    assert np.allclose(np.linalg.norm(u_gap, axis=-1), 1.0, atol=1e-12)
    assert np.allclose(np.linalg.norm(v_gap, axis=-1), 1.0, atol=1e-12)

    def softmax_rows(x: np.ndarray) -> np.ndarray:
        z = x - np.max(x, axis=-1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=-1, keepdims=True)

    p_orig = softmax_rows(t_orig * np.einsum("ik,jk->ij", u_sem, v_sem))
    p_gap = softmax_rows(t_new * np.einsum("ik,jk->ij", u_gap, v_gap))
    assert np.allclose(p_orig, p_gap, atol=1e-12)


def verify_ex_cap08_03() -> None:
    """Valida Exercicio 3 (application: SVA L_sva = 12 com grades 24x24, 36x36, 48x48)."""
    q_count = 12 ** 2
    n_concat = 24 ** 2 + 36 ** 2 + 48 ** 2
    p_global = q_count * n_concat
    p_sva = q_count * (2 ** 2 + 3 ** 2 + 4 ** 2)
    assert q_count == 144
    assert n_concat == 4176
    assert p_global == 601344
    assert p_sva == 4176
    assert math.isclose(p_global / p_sva, 144.0, abs_tol=1e-12)
    assert math.isclose(n_concat / q_count, 29.0, abs_tol=1e-12)


def verify_ex_cap08_04() -> None:
    """Valida Exercicio 4 (proof: alpha = pi/4 implica L'(theta) > 0 para todo theta in (0, pi) e todo tau > 0)."""
    alpha = math.pi / 4.0
    thetas = np.linspace(1e-4, math.pi - 1e-4, 10000)
    for tau in [0.005, 0.02, 0.07, 0.25, 1.0, 5.0]:
        m1 = np.sin(thetas) - np.cos(thetas)
        m2 = -(np.sin(thetas) + np.cos(thetas))
        s1 = 1.0 / (1.0 + np.exp(-np.clip(m1 / tau, -500.0, 500.0)))
        s2 = 1.0 / (1.0 + np.exp(-np.clip(m2 / tau, -500.0, 500.0)))
        val = s1 * (np.sin(thetas) + np.cos(thetas)) + s2 * (np.sin(thetas) - np.cos(thetas))
        assert float(np.min(val)) > 0.0, f"Falhou positividade em tau={tau}"

    # Checa monotonicidade estrita de g(x) = sigma(x) / x em (0, inf)
    xs = np.linspace(1e-3, 20.0, 5000)
    gx = (1.0 / (1.0 + np.exp(-xs))) / xs
    assert np.all(np.diff(gx) < 0.0)


def verify_ex_cap08_05() -> None:
    """Valida Exercicio 5 (interleaved: SigLIP preserva gap ortogonal absorvendo em t e b)."""
    th = math.radians(60.0)
    c2 = math.cos(th / 2.0) ** 2
    s2 = math.sin(th / 2.0) ** 2
    t_orig, b_orig = 10.0, -10.0
    t_new = t_orig / c2
    b_new = b_orig + t_new * s2
    assert math.isclose(t_new, 40.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(b_new, -20.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(t_new, 13.3333, abs_tol=1e-4)
    assert math.isclose(b_new, -6.6667, abs_tol=1e-4)

    # Testa identidade exata dos logits para produtos internos quaisquer
    for c_ij in [-1.0, -0.3, 0.0, 0.5, 1.0]:
        s_orig = t_orig * c_ij + b_orig
        s_gap = t_new * (c2 * c_ij - s2) + b_new
        assert math.isclose(s_orig, s_gap, abs_tol=1e-12)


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
    """Executa standalone todos os codewalks executable: true de cap08.yaml."""
    codewalks = extract_executable_codewalks(CHAPTER_PATH)
    assert len(codewalks) >= 1, "Nenhum codewalk executavel encontrado em cap08.yaml"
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
    verify_thm_8_1()
    verify_ex_8_1()
    verify_ex_8_2()
    verify_ex_cap08_01()
    verify_ex_cap08_02()
    verify_ex_cap08_03()
    verify_ex_cap08_04()
    verify_ex_cap08_05()
    verify_codewalks()
    print("cap08_verify.py: TODAS AS VERIFICACOES PASSARAM (0 erros).")


if __name__ == "__main__":
    main()
