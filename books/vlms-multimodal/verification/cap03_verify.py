"""Script de verificacao computacional do Capitulo 03 (MAE).

Valida 100% dos calculos de FLOPs, normalizacao por patch, exemplos trabalhados,
solucoes dos 5 exercicios e o bloco codewalk executavel em cap03.yaml.
"""

from pathlib import Path
import math
import subprocess
import sys
from typing import List, Tuple

import numpy as np
import torch


CHAPTER_PATH = Path(__file__).resolve().parent.parent / "chapters" / "cap03.yaml"


def block_flops(n_tokens: int, d_v: int) -> Tuple[int, int, int]:
    """Retorna (FLOPs_lineares, FLOPs_atencao, FLOPs_totais) de um bloco ViT."""
    lin = 24 * n_tokens * d_v * d_v
    attn = 4 * n_tokens * n_tokens * d_v
    return lin, attn, lin + attn


def patch_normalize(p: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, float, float]:
    """Normaliza vetor de patch pela media e variancia populacional."""
    mu = float(np.mean(p))
    var = float(np.mean((p - mu) ** 2))
    return (p - mu) / math.sqrt(var + eps), mu, var


def verify_prop_3_1() -> None:
    """Confirma a formula fechada e cotas estritas da Proposicao 3.1."""
    for d_v in [256, 768, 1024]:
        for n_v in [16, 196, 729, 3136]:
            for m in [0.5, 0.75, 0.85]:
                n_vis = n_v * (1.0 - m)
                lin_full = 24 * n_v * d_v * d_v
                attn_full = 4 * n_v * n_v * d_v
                lin_vis = 24 * n_vis * d_v * d_v
                attn_vis = 4 * n_vis * n_vis * d_v
                alpha_lin = lin_full / lin_vis
                alpha_attn = attn_full / attn_vis
                alpha_num = (lin_full + attn_full) / (lin_vis + attn_vis)
                alpha_formula = (6 * d_v + n_v) / ((1.0 - m) * (6 * d_v + (1.0 - m) * n_v))
                assert math.isclose(alpha_lin, 1.0 / (1.0 - m), rel_tol=1e-12)
                assert math.isclose(alpha_attn, 1.0 / ((1.0 - m) ** 2), rel_tol=1e-12)
                assert math.isclose(alpha_num, alpha_formula, rel_tol=1e-12)
                assert alpha_lin < alpha_num < alpha_attn


def verify_ex_3_1() -> None:
    """Valida Exemplo 3.1 (ViT-Large em 224x224 e 896x896)."""
    l_e, d_v = 24, 1024
    l_d, d_dec = 8, 512
    n_v, m = 196, 0.75
    n_vis = int((1.0 - m) * n_v)
    assert n_vis == 49

    lin_f, attn_f, tot_f = block_flops(n_v, d_v)
    lin_v, attn_v, tot_v = block_flops(n_vis, d_v)
    _, _, tot_d = block_flops(n_v, d_dec)

    f_enc_full = l_e * tot_f / 1e9
    f_enc_vis = l_e * tot_v / 1e9
    f_dec = l_d * tot_d / 1e9
    f_mae = f_enc_vis + f_dec

    assert math.isclose(l_e * lin_f / 1e9, 118.380036, abs_tol=1e-3)
    assert math.isclose(l_e * attn_f / 1e9, 3.776446, abs_tol=1e-3)
    assert math.isclose(f_enc_full, 122.156483, abs_tol=1e-3)
    assert math.isclose(l_e * lin_v / 1e9, 29.595009, abs_tol=1e-3)
    assert math.isclose(l_e * attn_v / 1e9, 0.236028, abs_tol=1e-3)
    assert math.isclose(f_enc_vis, 29.831037, abs_tol=1e-3)
    assert math.isclose(f_enc_full / f_enc_vis, 4.094946, abs_tol=1e-3)
    assert math.isclose(f_dec, 10.494411, abs_tol=1e-3)
    assert math.isclose(100.0 * f_dec / f_enc_full, 8.5910, abs_tol=1e-2)
    assert math.isclose(f_mae, 40.325448, abs_tol=1e-3)
    assert math.isclose(f_enc_full / f_mae, 3.029265, abs_tol=1e-2)

    # Passo 4 (fading): 896x896, P=16 -> N_v=3136, N_vis=784
    n_hi = (896 // 16) ** 2
    assert n_hi == 3136
    _, _, tot_hi_f = block_flops(n_hi, d_v)
    _, _, tot_hi_v = block_flops(n_hi // 4, d_v)
    alpha_hi = tot_hi_f / tot_hi_v
    assert math.isclose(alpha_hi, 9280.0 / 1732.0, rel_tol=1e-12)
    assert math.isclose(alpha_hi, 5.357968, abs_tol=1e-3)


def verify_ex_3_2() -> None:
    """Valida Exemplo 3.2 (MSE bruto vs. normalizacao por patch)."""
    p1 = np.array([0.10, 0.10, 0.20, 0.20])
    p2 = np.array([0.80, 0.80, 0.90, 0.90])
    p_const = np.array([0.15, 0.15, 0.15, 0.15])
    p_desl = np.array([0.30, 0.30, 0.40, 0.40])

    mse_const = float(np.mean((p_const - p1) ** 2))
    mse_desl = float(np.mean((p_desl - p1) ** 2))
    assert math.isclose(mse_const, 0.0025, rel_tol=1e-12)
    assert math.isclose(mse_desl, 0.0400, rel_tol=1e-12)
    assert math.isclose(mse_desl / mse_const, 16.0, rel_tol=1e-12)

    p1_n, mu1, var1 = patch_normalize(p1, eps=1e-6)
    p2_n, mu2, var2 = patch_normalize(p2, eps=1e-6)
    assert math.isclose(mu1, 0.15, abs_tol=1e-12)
    assert math.isclose(mu2, 0.85, abs_tol=1e-12)
    assert math.isclose(var1, 0.0025, abs_tol=1e-12)
    assert math.isclose(var2, 0.0025, abs_tol=1e-12)
    assert np.allclose(p1_n, p2_n, atol=1e-12)
    assert np.allclose(p1_n, np.array([-0.99980006, -0.99980006, 0.99980006, 0.99980006]), atol=1e-5)

    assert math.isclose(float(np.mean((np.zeros(4) - p1_n) ** 2)), 0.9996, abs_tol=1e-4)
    assert math.isclose(float(np.mean((np.array([-1.0, -1.0, 1.0, 1.0]) - p1_n) ** 2)), 4.0e-8, abs_tol=1e-9)
    assert math.isclose(float(np.mean((np.array([1.0, 1.0, -1.0, -1.0]) - p1_n) ** 2)), 3.9992, abs_tol=1e-4)


def verify_ex_cap03_01() -> None:
    """Valida Exercicio 1 (micro-vlm-config e perfil-vlm-7b)."""
    # (a) micro-vlm-config
    n_v_a, p_a, c = 16, 8, 3
    n_vis_a = math.floor(0.25 * n_v_a)
    assert (n_vis_a, n_v_a - n_vis_a, p_a * p_a * c) == (4, 12, 192)
    # (b) perfil-vlm-7b
    n_v_b, p_b = 729, 14
    n_vis_b = math.floor(0.25 * n_v_b)
    assert (n_vis_b, n_v_b - n_vis_b, p_b * p_b * c) == (182, 547, 588)
    assert math.isclose(547 / 729, 0.750343, abs_tol=1e-4)


def verify_ex_cap03_02() -> None:
    """Valida Exercicio 2 (MSE normalizado em patches mascarados)."""
    q1 = np.array([0.2, 0.2, 0.6, 0.6])
    q2 = np.array([0.1, 0.3, 0.5, 0.7])
    hat1 = np.array([-0.5, -0.5, 0.5, 0.5])
    hat2 = np.array([-1.0, -0.5, 0.5, 1.0])

    q1_n, m1, v1 = patch_normalize(q1, eps=1e-6)
    q2_n, m2, v2 = patch_normalize(q2, eps=1e-6)
    assert math.isclose(m1, 0.4, abs_tol=1e-12) and math.isclose(v1, 0.04, abs_tol=1e-12)
    assert math.isclose(m2, 0.4, abs_tol=1e-12) and math.isclose(v2, 0.05, abs_tol=1e-12)

    l1 = float(np.mean((hat1 - q1_n) ** 2))
    l2 = float(np.mean((hat2 - q2_n) ** 2))
    l_mae = 0.5 * (l1 + l2)
    assert math.isclose(l1, 0.249988, abs_tol=1e-4)
    assert math.isclose(l2, 0.059748, abs_tol=1e-4)
    assert math.isclose(l_mae, 0.154868, abs_tol=1e-4)


def verify_ex_cap03_03() -> None:
    """Valida Exercicio 3 (mascaramento aleatorio vs. bloco em grade 14x14)."""
    torch.manual_seed(0)

    def nearest_visible_l1(mask_2d: torch.Tensor) -> Tuple[float, float]:
        coords_m = torch.nonzero(mask_2d == 1, as_tuple=False).float()
        coords_v = torch.nonzero(mask_2d == 0, as_tuple=False).float()
        d_min = torch.cdist(coords_m, coords_v, p=1).min(dim=1).values
        return d_min.mean().item(), d_min.max().item()

    # Aleatorio uniforme m=0.75 (media sobre 100 sorteios)
    rand_means: List[float] = []
    rand_maxs: List[float] = []
    for _ in range(100):
        perm = torch.randperm(196)
        mask = torch.ones(196)
        mask[perm[:49]] = 0.0
        mn, mx = nearest_visible_l1(mask.view(14, 14))
        rand_means.append(mn)
        rand_maxs.append(mx)
    mean_rand = float(np.mean(rand_means))
    max_rand = float(np.mean(rand_maxs))
    assert 1.25 < mean_rand < 1.50, f"mean_rand inesperado: {mean_rand}"
    assert 3.0 < max_rand < 4.5, f"max_rand inesperado: {max_rand}"

    # Bloco contiguo: moldura externa com 49 visiveis (14+14+12+12=52, mascaramos 3 da borda + miolo 12x12=144 -> 147)
    mask_blk = torch.zeros(14, 14)
    mask_blk[1:13, 1:13] = 1.0
    mask_blk[0, 0:3] = 1.0
    assert int(mask_blk.sum().item()) == 147
    mean_blk, max_blk = nearest_visible_l1(mask_blk)
    assert math.isclose(mean_blk, 2.5102, abs_tol=1e-3)
    assert math.isclose(max_blk, 6.0, abs_tol=1e-6)

    # Sanity check: m=0.15 aleatorio -> distancia media ~ 1.0
    low_means: List[float] = []
    for _ in range(50):
        perm = torch.randperm(196)
        mask_low = torch.ones(196)
        mask_low[perm[:167]] = 0.0
        mn, _ = nearest_visible_l1(mask_low.view(14, 14))
        low_means.append(mn)
    assert float(np.mean(low_means)) < 1.05


def verify_ex_cap03_04() -> None:
    """Valida Exercicio 4 (invariancia afim positiva e otimo de Bayes do MSE)."""
    rng = np.random.default_rng(123)
    p = rng.normal(loc=0.5, scale=0.2, size=16)
    a, b = 3.7, -1.25
    p_aff = a * p + b
    p_n, _, _ = patch_normalize(p, eps=0.0)
    p_aff_n, _, _ = patch_normalize(p_aff, eps=0.0)
    assert np.allclose(p_n, p_aff_n, atol=1e-12)

    # Negativo (a < 0) inverte sinal
    p_neg_n, _, _ = patch_normalize(-2.0 * p + 0.5, eps=0.0)
    assert np.allclose(p_neg_n, -p_n, atol=1e-12)

    # Otimo de Bayes: distribuicao bimodal tem risco minimo na media condicional
    samples = np.vstack([
        rng.normal(loc=-1.0, scale=0.1, size=(500, 4)),
        rng.normal(loc=+1.0, scale=0.1, size=(500, 4)),
    ])
    mu_cond = samples.mean(axis=0)
    risk_opt = float(np.mean(np.sum((samples - mu_cond) ** 2, axis=1)))
    for cand in [np.ones(4), -np.ones(4), mu_cond + 0.25]:
        risk_cand = float(np.mean(np.sum((samples - cand) ** 2, axis=1)))
        assert risk_cand > risk_opt


def verify_ex_cap03_05() -> None:
    """Valida Exercicio 5 (interleaved cap02 + cap03: MAE com register tokens)."""
    n_v, r_reg, d_v = 256, 4, 768
    n_vis = n_v // 4
    assert n_vis == 64

    _, _, f_256 = block_flops(n_v, d_v)
    _, _, f_64 = block_flops(n_vis, d_v)
    _, _, f_260 = block_flops(n_v + r_reg, d_v)
    _, _, f_68 = block_flops(n_vis + r_reg, d_v)

    alpha_0 = f_256 / f_64
    alpha_r = f_260 / f_68
    overhead_pct = 100.0 * (f_68 - f_64) / f_64

    assert math.isclose(alpha_0, 4.164384, abs_tol=1e-3)
    assert math.isclose(alpha_r, 3.980526, abs_tol=1e-3)
    assert math.isclose(overhead_pct, 6.3410, abs_tol=1e-2)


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
    """Executa standalone todos os codewalks executable: true de cap03.yaml."""
    codewalks = extract_executable_codewalks(CHAPTER_PATH)
    assert len(codewalks) >= 1, "Nenhum codewalk executavel encontrado em cap03.yaml"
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
    verify_prop_3_1()
    verify_ex_3_1()
    verify_ex_3_2()
    verify_ex_cap03_01()
    verify_ex_cap03_02()
    verify_ex_cap03_03()
    verify_ex_cap03_04()
    verify_ex_cap03_05()
    verify_codewalks()
    print("cap03_verify.py: TODAS AS VERIFICACOES PASSARAM (0 erros).")


if __name__ == "__main__":
    main()
