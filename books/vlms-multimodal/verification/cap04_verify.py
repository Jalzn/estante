"""Script de verificacao computacional do Capitulo 04 (DINO e DINOv2).

Valida 100% dos calculos de EMA, centering, sharpening, derivada exata da entropia,
regularizacao KoLeo, exemplos trabalhados, solucoes dos 5 exercicios e o codewalk
executavel em cap04.yaml.
"""

from pathlib import Path
import math
import subprocess
import sys
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


CHAPTER_PATH = Path(__file__).resolve().parent.parent / "chapters" / "cap04.yaml"


def softmax_np(z: np.ndarray, tau: float = 1.0) -> np.ndarray:
    x = z / tau
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def entropy_np(p: np.ndarray) -> float:
    return float(-np.sum(p * np.log(np.clip(p, 1e-15, 1.0))))


def koleo_np(z: np.ndarray, eps: float = 1e-8) -> Tuple[List[float], float]:
    n = len(z)
    dists: List[float] = []
    for i in range(n):
        dmin = min(float(np.linalg.norm(z[i] - z[j])) for j in range(n) if j != i)
        dists.append(dmin)
    loss = float(-np.mean(np.log(np.array(dists) + eps)))
    return dists, loss


def verify_thm_4_1() -> None:
    """Confirma Teorema 4.1: ponto fixo do centering e dH/dtau = Var(z)/tau^3."""
    # Parte 1: convergencia geometrica do centering para v sob colapso constante
    v = np.array([4.0, -1.0, 0.5, 2.0])
    c = np.zeros_like(v)
    m_c = 0.9
    for step in range(1, 200):
        c = m_c * c + (1.0 - m_c) * v
        expected_err = (m_c ** step) * np.linalg.norm(-v)
        assert math.isclose(float(np.linalg.norm(c - v)), float(expected_err), rel_tol=1e-9, abs_tol=1e-12)
    p_fixed = softmax_np(v - c, tau=0.04)
    assert np.allclose(p_fixed, np.full(4, 0.25), atol=1e-6)

    # Parte 2: dH/dtau = Var_p(z) / tau^3 > 0 para vetores nao constantes
    rng = np.random.default_rng(42)
    dt = 1e-6
    for _ in range(10):
        z = rng.normal(size=6)
        for tau in [0.1, 0.2, 0.5, 1.5]:
            p = softmax_np(z, tau)
            mu = float(np.sum(p * z))
            var = float(np.sum(p * (z - mu) ** 2))
            dh_exact = var / (tau ** 3)
            dh_num = (entropy_np(softmax_np(z, tau + dt)) - entropy_np(softmax_np(z, tau - dt))) / (2.0 * dt)
            assert dh_exact > 0.0
            assert math.isclose(dh_exact, dh_num, rel_tol=1e-5, abs_tol=1e-6)


def verify_ex_4_1() -> None:
    """Valida Exemplo 4.1 (centering + sharpening em minilote B=2, K=4)."""
    z1 = np.array([5.0, 1.0, 0.2, 0.0])
    z2 = np.array([4.8, 0.0, 1.2, 0.2])
    c_star = 0.5 * (z1 + z2)
    zt1 = z1 - c_star
    zt2 = z2 - c_star

    assert np.allclose(c_star, [4.9, 0.5, 0.7, 0.1])
    assert np.allclose(zt1, [0.1, 0.5, -0.5, -0.1])
    assert np.allclose(zt2, [-0.1, -0.5, 0.5, 0.1])

    # Passo 1: sem centering, tau=0.5
    p1_raw = softmax_np(z1, 0.5)
    p2_raw = softmax_np(z2, 0.5)
    assert np.allclose(p1_raw, [0.9996, 0.0003, 0.0001, 0.0000], atol=1e-4)
    assert np.allclose(p2_raw, [0.9991, 0.0001, 0.0007, 0.0001], atol=1e-4)

    # Passo 2: com centering, tau=1.0
    p1_t1 = softmax_np(zt1, 1.0)
    assert np.allclose(p1_t1, [0.2591, 0.3865, 0.1422, 0.2121], atol=1e-4)
    assert math.isclose(entropy_np(p1_t1), 1.3236, abs_tol=1e-4)

    # Passo 3 (fading): com centering, tau=0.2
    p1_t02 = softmax_np(zt1, 0.2)
    p2_t02 = softmax_np(zt2, 0.2)
    h1_t02 = entropy_np(p1_t02)
    hm_t02 = entropy_np(0.5 * (p1_t02 + p2_t02))
    assert np.allclose(p1_t02, [0.1135, 0.8390, 0.0057, 0.0418], atol=1e-4)
    assert np.allclose(p2_t02, [0.0418, 0.0057, 0.8390, 0.1135], atol=1e-4)
    assert math.isclose(h1_t02, 0.5562, abs_tol=1e-4)
    assert math.isclose(hm_t02, 1.1250, abs_tol=1e-4)

    mu = float(np.sum(p1_t02 * zt1))
    var = float(np.sum(p1_t02 * (zt1 - mu) ** 2))
    assert math.isclose(var, 0.033063, abs_tol=1e-4)
    assert math.isclose(var / (0.2 ** 3), 4.132821, abs_tol=1e-3)


def verify_ex_4_2() -> None:
    """Valida Exemplo 4.2 (KoLeo sob espalhamento uniforme vs. colapso parcial)."""
    z_spread = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    theta = 0.05
    z_col = np.array([[1.0, 0.0], [math.cos(theta), math.sin(theta)], [-1.0, 0.0], [0.0, -1.0]])

    ds, ks = koleo_np(z_spread, eps=1e-8)
    dc, kc = koleo_np(z_col, eps=1e-8)
    assert all(math.isclose(d, math.sqrt(2.0), rel_tol=1e-9) for d in ds)
    assert math.isclose(ks, -0.5 * math.log(2.0), abs_tol=1e-6)
    assert math.isclose(ks, -0.346574, abs_tol=1e-4)
    assert math.isclose(dc[0], 0.049995, abs_tol=1e-5)
    assert math.isclose(dc[1], 0.049995, abs_tol=1e-5)
    assert math.isclose(kc, 1.324631, abs_tol=1e-4)
    assert math.isclose(kc - ks, 1.671205, abs_tol=1e-3)


def verify_ex_cap04_01() -> None:
    """Valida Exercicio 1 (meia-vida da EMA)."""
    t_996 = math.log(0.5) / math.log(0.996)
    t_999 = math.log(0.5) / math.log(0.999)
    assert math.isclose(t_996, 172.94, abs_tol=0.05)
    assert math.isclose(t_999, 692.80, abs_tol=0.05)


def verify_ex_cap04_02() -> None:
    """Valida Exercicio 2 (informacao mutua empirica I(X; K))."""
    z1 = np.array([5.0, 1.0, 0.2, 0.0])
    z2 = np.array([4.8, 0.0, 1.2, 0.2])
    c_star = 0.5 * (z1 + z2)
    zt1, zt2 = z1 - c_star, z2 - c_star

    # Regimes dados
    p1_r, p2_r = softmax_np(z1, 0.5), softmax_np(z2, 0.5)
    hc_r = 0.5 * (entropy_np(p1_r) + entropy_np(p2_r))
    hm_r = entropy_np(0.5 * (p1_r + p2_r))
    assert math.isclose(hc_r, 0.0060, abs_tol=1e-3)
    assert math.isclose(hm_r, 0.0063, abs_tol=1e-3)
    assert math.isclose(hm_r - hc_r, 0.0002, abs_tol=1e-3)

    p1_u, p2_u = softmax_np(zt1, 1.0), softmax_np(zt2, 1.0)
    hc_u = 0.5 * (entropy_np(p1_u) + entropy_np(p2_u))
    hm_u = entropy_np(0.5 * (p1_u + p2_u))
    assert math.isclose(hc_u, 1.3236, abs_tol=1e-4)
    assert math.isclose(hm_u, 1.3846, abs_tol=1e-4)
    assert math.isclose(hm_u - hc_u, 0.0610, abs_tol=1e-4)

    # Regime completado: tau=0.1
    p1_s, p2_s = softmax_np(zt1, 0.1), softmax_np(zt2, 0.1)
    hc_s = 0.5 * (entropy_np(p1_s) + entropy_np(p2_s))
    hm_s = entropy_np(0.5 * (p1_s + p2_s))
    mi_s = hm_s - hc_s
    assert np.allclose(p1_s, [0.0179, 0.9796, 0.0000, 0.0024], atol=1e-4)
    assert math.isclose(hc_s, 0.1074, abs_tol=1e-4)
    assert math.isclose(hm_s, 0.7926, abs_tol=1e-4)
    assert math.isclose(mi_s, 0.6852, abs_tol=1e-4)
    assert mi_s < math.log(2.0)


def verify_ex_cap04_03() -> None:
    """Valida Exercicio 3 (KoLeo agrupado por img_ids)."""
    def koleo_loss_grouped(z: torch.Tensor, img_ids: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        z_norm = F.normalize(z, p=2, dim=-1)
        dists = torch.cdist(z_norm, z_norm, p=2)
        same_img = img_ids.unsqueeze(1) == img_ids.unsqueeze(0)
        dists = dists.masked_fill(same_img, float("inf"))
        min_dists = dists.min(dim=-1).values
        return -torch.log(min_dists + eps).mean()

    # 2 imagens opostas com 2 recortes identicos cada
    z_ok = torch.tensor([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]])
    ids = torch.tensor([0, 0, 1, 1])
    loss_ok = koleo_loss_grouped(z_ok, ids).item()
    assert math.isclose(loss_ok, -math.log(2.0), abs_tol=1e-5)

    # Versao ingenua (diagonal apenas) explode para -log(1e-8) ~ 18.42
    loss_naive = koleo_loss_grouped(z_ok, torch.arange(4)).item()
    assert math.isclose(loss_naive, -math.log(1e-8), abs_tol=1e-2)

    # Imagens distintas colapsando a theta=0.05 rad
    th = 0.05
    z_bad = torch.tensor([
        [1.0, 0.0],
        [1.0, 0.0],
        [math.cos(th), math.sin(th)],
        [math.cos(th), math.sin(th)],
    ])
    loss_bad = koleo_loss_grouped(z_bad, ids).item()
    assert math.isclose(loss_bad, 2.9958, abs_tol=1e-3)


def verify_ex_cap04_04() -> None:
    """Valida Exercicio 4 (invariancia aditiva da softmax e gradiente repulsivo do KoLeo)."""
    z = np.array([0.4, -1.2, 2.1, 0.0])
    assert np.allclose(softmax_np(z, 0.2), softmax_np(z + 7.5, 0.2), atol=1e-12)

    zi = torch.tensor([1.0, 0.0], requires_grad=True)
    zj = torch.tensor([math.cos(0.3), math.sin(0.3)])
    ell = -torch.log(torch.norm(zi - zj, p=2))
    ell.backward()
    u = (zi - zj).detach()
    expected_grad = -u / (u.norm() ** 2)
    assert torch.allclose(zi.grad, expected_grad, atol=1e-6)
    # Produto interno de (-eta * grad) com u vale +eta > 0
    eta = 0.01
    step = -eta * zi.grad
    assert math.isclose(float(torch.dot(step, u).item()), eta, rel_tol=1e-6)


def verify_ex_cap04_05() -> None:
    """Valida Exercicio 5 (interleaved cap02 + cap03 + cap04: iBOT vs MAE em ViT-Base)."""
    l_layers, d_v = 12, 768
    n_ibot, n_mae = 196 + 4, 49

    def enc_flops(n: int) -> float:
        return l_layers * (24 * n * d_v * d_v + 4 * n * n * d_v) / 1e9

    f_ibot = enc_flops(n_ibot)
    f_mae = enc_flops(n_mae)
    ratio = f_ibot / f_mae
    assert math.isclose(f_ibot, 35.4484, abs_tol=1e-3)
    assert math.isclose(f_mae, 8.4121, abs_tol=1e-3)
    assert math.isclose(ratio, 4.2140, abs_tol=1e-3)


def extract_executable_codewalks(yaml_path: Path) -> List[Tuple[str, str, List[str]]]:
    """Extrai blocos codewalk com executable: true e suas anotacoes de linhas."""
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError("PyYAML e necessario para validar os codewalks.") from exc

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
    """Executa standalone todos os codewalks executable: true de cap04.yaml."""
    codewalks = extract_executable_codewalks(CHAPTER_PATH)
    assert len(codewalks) >= 1, "Nenhum codewalk executavel encontrado em cap04.yaml"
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
    verify_thm_4_1()
    verify_ex_4_1()
    verify_ex_4_2()
    verify_ex_cap04_01()
    verify_ex_cap04_02()
    verify_ex_cap04_03()
    verify_ex_cap04_04()
    verify_ex_cap04_05()
    verify_codewalks()
    print("cap04_verify.py: TODAS AS VERIFICACOES PASSARAM (0 erros).")


if __name__ == "__main__":
    main()
