"""Script de verificacao computacional do Capitulo 05 (InfoNCE, alinhamento e uniformidade).

Valida 100% dos teoremas (cota exata de informacao mutua e decomposicao de Wang & Isola +
gradiente), exemplos trabalhados, checkpoints numericos, solucoes dos 5 exercicios e o
bloco codewalk executavel em cap05.yaml.
"""

from pathlib import Path
import math
import subprocess
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


CHAPTER_PATH = Path(__file__).resolve().parent.parent / "chapters" / "cap05.yaml"


def _extract_executable_codewalks(yaml_path: Path) -> List[str]:
    """Extrai blocos codewalk com executable: true diretamente do YAML sem dependencias extras."""
    lines = yaml_path.read_text(encoding="utf-8").splitlines()
    codes: List[str] = []
    i = 0
    while i < len(lines):
        if lines[i].strip() in ("- type: codewalk", "type: codewalk"):
            is_exec = False
            j = i + 1
            while j < len(lines) and not lines[j].lstrip().startswith("- type:"):
                stripped = lines[j].strip()
                if stripped == "executable: true":
                    is_exec = True
                elif stripped == "code: |" and is_exec:
                    j += 1
                    code_lines: List[str] = []
                    base_indent = None
                    while j < len(lines):
                        raw = lines[j]
                        if raw.strip() == "":
                            code_lines.append("")
                            j += 1
                            continue
                        indent = len(raw) - len(raw.lstrip(" "))
                        if base_indent is None:
                            base_indent = indent
                        if indent < base_indent:
                            break
                        code_lines.append(raw[base_indent:])
                        j += 1
                    codes.append("\n".join(code_lines).rstrip() + "\n")
                    continue
                j += 1
            i = j
        else:
            i += 1
    return codes


def verify_thm_5_1() -> None:
    """Confirma Teorema 5.1 em canal discreto exato: I(X;Y) = I(X;Y_lote) + (log B - L_B*)."""
    # Canal binario simetrico com crossover eps=0.15, p(x)=[0.5, 0.5], B=3
    eps = 0.15
    p_x = np.array([0.5, 0.5])
    p_y_given_x = np.array([[1.0 - eps, eps], [eps, 1.0 - eps]])
    p_y = p_x @ p_y_given_x  # [0.5, 0.5]
    # Informacao mutua exata I(X;Y)
    h_y = -float(np.sum(p_y * np.log(p_y)))
    h_y_given_x = -(1.0 - eps) * math.log(1.0 - eps) - eps * math.log(eps)
    mi_exact = h_y - h_y_given_x

    # Enumeracao exata sobre x in {0,1}, k in {0,1,2}, y_vec in {0,1}^3 (B=3)
    B = 3
    p_xyvec_k = np.zeros((2, 2, 2, 2, B))
    for x in range(2):
        for k in range(B):
            for y0 in range(2):
                for y1 in range(2):
                    for y2 in range(2):
                        ys = (y0, y1, y2)
                        prob = p_x[x] * (1.0 / B)
                        for j in range(B):
                            prob *= p_y_given_x[x, ys[j]] if j == k else p_y[ys[j]]
                        p_xyvec_k[x, y0, y1, y2, k] = prob

    assert math.isclose(float(p_xyvec_k.sum()), 1.0, rel_tol=1e-12)

    # Verificar independencia marginal K perp Y_vec: p(y_vec | k) = prod p(y_j)
    p_yvec_k = p_xyvec_k.sum(axis=0)  # (2,2,2,B)
    for k in range(B):
        p_yvec_given_k = p_yvec_k[..., k] * B
        assert np.allclose(p_yvec_given_k, np.full((2, 2, 2), 0.125), atol=1e-12)

    # L_B* = H(K | X, Y_vec)
    p_xyvec = p_xyvec_k.sum(axis=-1, keepdims=True)
    p_k_given_xyvec = p_xyvec_k / p_xyvec
    l_star = -float(np.sum(p_xyvec_k * np.log(np.clip(p_k_given_xyvec, 1e-15, 1.0))))

    # I(X; Y_vec) exato
    p_x_m = p_xyvec[..., 0].sum(axis=(1, 2, 3), keepdims=True)
    p_yvec_m = p_xyvec[..., 0].sum(axis=0, keepdims=True)
    i_x_yvec = float(
        np.sum(
            p_xyvec[..., 0]
            * np.log(np.clip(p_xyvec[..., 0] / (p_x_m * p_yvec_m), 1e-15, None))
        )
    )

    assert i_x_yvec >= 0.0
    assert math.isclose(mi_exact, i_x_yvec + (math.log(B) - l_star), rel_tol=1e-9, abs_tol=1e-12)
    assert mi_exact >= math.log(B) - l_star

    # Conferir valores de log B no texto e no checkpoint 1
    assert math.isclose(math.log(4), 1.386294, abs_tol=1e-5)
    assert math.isclose(math.log(64), 4.158883, abs_tol=1e-5)
    assert math.isclose(math.log(256), 5.545177, abs_tol=1e-5)
    assert math.isclose(math.log(32768), 10.397208, abs_tol=1e-5)


def verify_thm_5_2() -> None:
    """Confirma Teorema 5.2: decomposicao assintotica (Wang & Isola) e gradiente exato."""
    rng = np.random.default_rng(123)
    tau = 0.25
    # Vetores em S^1 com ruido positivo pequeno e negativos uniformes
    u = np.array([1.0, 0.0])
    v_pos = np.array([math.cos(0.1), math.sin(0.1)])
    # Integral exata de uniformidade em S^1: (1/2pi) int exp(cos(t)/tau) dt = I_0(1/tau)
    grid = np.linspace(0.0, 2.0 * math.pi, 20000, endpoint=False)
    unif_exact = math.log(float(np.mean(np.exp(np.cos(grid) / tau))))
    align_term = (0.5 / tau) * float(np.sum((u - v_pos) ** 2)) - (1.0 / tau)
    assert math.isclose(align_term, -float(u @ v_pos) / tau, rel_tol=1e-12)

    # Convergencia empirica para M = 50_000 negativos
    M = 50000
    angles = rng.uniform(0.0, 2.0 * math.pi, size=M)
    neg_dots = np.cos(angles)
    l_m_minus_log_m = -(u @ v_pos) / tau + math.log(
        math.exp((u @ v_pos) / tau) / M + float(np.mean(np.exp(neg_dots / tau)))
    )
    assert math.isclose(l_m_minus_log_m, align_term + unif_exact, abs_tol=0.02)

    # Gradiente analitico vs autograd
    torch.manual_seed(0)
    u_t = F.normalize(torch.randn(10, 6), p=2, dim=-1).detach().requires_grad_(True)
    v_t = F.normalize(torch.randn(10, 6), p=2, dim=-1)
    tau_g = 0.07
    loss_i2t = F.cross_entropy((u_t @ v_t.T) / tau_g, torch.arange(10))
    loss_i2t.backward()
    p = F.softmax((u_t.detach() @ v_t.T) / tau_g, dim=-1)
    g_exact = (p @ v_t - v_t) / (10 * tau_g)
    assert torch.allclose(u_t.grad, g_exact, atol=1e-5)

    # Razao de hard negative citada na prosa: cos=0.70 vs 0.00 em tau=0.07
    assert math.isclose(math.exp(0.70 / 0.07), 22026.465795, rel_tol=1e-5)


def verify_ex_5_1() -> None:
    """Valida Exemplo 5.1 (B=4 pares ortogonais perfeitamente alinhados em S^1)."""
    U = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    S_raw = U @ U.T
    for tau, expected_l, expected_p, expected_mi in [
        (1.0, 0.626523, 0.534447, 0.759771),
        (0.1, 0.000091, 0.999909, 1.386204),
    ]:
        logits = torch.tensor(S_raw / tau, dtype=torch.float64)
        targets = torch.arange(4)
        loss = 0.5 * (
            F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)
        ).item()
        closed = 2.0 * math.log(1.0 + math.exp(-1.0 / tau))
        assert math.isclose(loss, closed, rel_tol=1e-9)
        assert math.isclose(loss, expected_l, abs_tol=1e-5)
        assert math.isclose(math.exp(-loss), expected_p, abs_tol=1e-5)
        assert math.isclose(math.log(4) - loss, expected_mi, abs_tol=1e-5)


def verify_ex_5_2() -> None:
    """Valida Exemplo 5.2 (gradiente de hard negatives em S^1, tau=0.50 vs 0.07)."""
    u1 = np.array([1.0, 0.0])
    v1 = np.array([math.cos(math.radians(15.0)), math.sin(math.radians(15.0))])
    v2 = np.array([math.cos(math.radians(-45.0)), math.sin(math.radians(-45.0))])
    v3 = np.array([-1.0, 0.0])
    V = np.stack([v1, v2, v3])
    dots = V @ u1
    assert np.allclose(dots, [0.965926, 0.707107, -1.0], atol=1e-5)

    for tau, exp_p, exp_ratio, exp_gy in [
        (0.50, [0.618990, 0.368873, 0.012137], 30.3929, -0.718890),
        (0.07, [0.975812, 0.024188, 6.20e-13], 3.9016e10, -0.333768),
    ]:
        logits = dots / tau
        e = np.exp(logits - logits.max())
        p = e / e.sum()
        grad = (-(1.0 - p[0]) * v1 + p[1] * v2 + p[2] * v3) / tau
        assert np.allclose(p, exp_p, atol=1e-5)
        assert math.isclose(p[1] / p[2], exp_ratio, rel_tol=1e-3)
        assert math.isclose(grad[1], exp_gy, abs_tol=1e-5)

    # Fracao do empuxo tangencial vindo do negativo dificil em tau=0.07
    logits = dots / 0.07
    e = np.exp(logits - logits.max())
    p = e / e.sum()
    f_pos = -(1.0 - p[0]) * v1[1] / 0.07
    f_hard = p[1] * v2[1] / 0.07
    assert math.isclose(f_pos, -0.089433, abs_tol=1e-5)
    assert math.isclose(f_hard, -0.244335, abs_tol=1e-5)
    assert math.isclose(f_hard / (f_pos + f_hard), 0.73205, abs_tol=1e-3)


def verify_ex_cap05_01() -> None:
    """Valida Exercicio 5.1 (warmup, B=2 ortogonais)."""
    for tau, exp_l, exp_mi in [
        (0.5, 0.126928, 0.566219),
        (0.1, 0.000045, 0.693102),
    ]:
        loss = math.log(1.0 + math.exp(-1.0 / tau))
        mi = math.log(2.0) - loss
        assert math.isclose(loss, exp_l, abs_tol=1e-5)
        assert math.isclose(mi, exp_mi, abs_tol=1e-5)


def verify_ex_cap05_02() -> None:
    """Valida Exercicio 5.2 (fading, triangulo equilatero B=3 com delta=10 deg)."""
    tau = 0.5
    u_ang = [0.0, 120.0, 240.0]
    v_ang = [a + 10.0 for a in u_ang]
    U = np.array([[math.cos(math.radians(a)), math.sin(math.radians(a))] for a in u_ang])
    V = np.array([[math.cos(math.radians(a)), math.sin(math.radians(a))] for a in v_ang])

    align = float(np.mean(np.sum((U - V) ** 2, axis=1)))
    assert math.isclose(align, 0.030384, abs_tol=1e-5)

    S = (U @ V.T) / tau
    neg_exps = [math.exp(S[0, 1]), math.exp(S[0, 2])]
    u_emp = math.log(0.5 * sum(neg_exps))
    assert math.isclose(u_emp, -0.940243, abs_tol=1e-5)

    l3 = F.cross_entropy(torch.tensor(S, dtype=torch.float64), torch.arange(3)).item()
    assert math.isclose(l3, 0.103429, abs_tol=1e-5)
    assert math.isclose(l3 - math.log(2.0), -0.589718, abs_tol=1e-5)
    assert math.isclose(-math.cos(math.radians(10.0)) / tau + u_emp, -2.909859, abs_tol=1e-5)


def verify_ex_cap05_03() -> None:
    """Valida Exercicio 5.3 (engineering, contrastive_health_report)."""
    @torch.no_grad()
    def contrastive_health_report(
        z_img: torch.Tensor, z_txt: torch.Tensor, tau: float
    ) -> Dict[str, float]:
        b = z_img.shape[0]
        u = F.normalize(z_img, p=2, dim=-1)
        v = F.normalize(z_txt, p=2, dim=-1)
        logits = (u @ v.T) / tau
        targets = torch.arange(b, device=u.device)
        loss = 0.5 * (
            F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)
        ).item()
        log_b = math.log(b)
        mi_bound = log_b - loss
        p = F.softmax(logits, dim=-1)
        row_entropy = -(p * (p.clamp_min(1e-12)).log()).sum(dim=-1).mean().item()
        k_hard = max(1, int(0.1 * (b - 1)))
        p_neg = p.masked_fill(torch.eye(b, dtype=torch.bool, device=u.device), 0.0)
        neg_total = p_neg.sum(dim=-1).clamp_min(1e-12)
        top_neg = torch.topk(p_neg, k=k_hard, dim=-1).values.sum(dim=-1)
        top10_neg_mass = (top_neg / neg_total).mean().item()
        return {
            "loss": loss,
            "mi_bound": mi_bound,
            "mi_saturation": mi_bound / log_b,
            "row_entropy": row_entropy,
            "top10_neg_mass": top10_neg_mass,
        }

    torch.manual_seed(7)
    b, d_c = 32, 16
    # (a) Colapso completo
    c = torch.ones(b, d_c)
    rep_col = contrastive_health_report(c, c, tau=0.07)
    assert math.isclose(rep_col["loss"], math.log(b), abs_tol=1e-5)
    assert math.isclose(rep_col["mi_saturation"], 0.0, abs_tol=1e-5)
    assert math.isclose(rep_col["row_entropy"], math.log(b), abs_tol=1e-5)
    assert math.isclose(rep_col["top10_neg_mass"], 3.0 / 31.0, abs_tol=1e-5)

    # (b) Lote alinhado bem calibrado (tau=0.07)
    base = F.normalize(torch.randn(b, d_c), p=2, dim=-1)
    noisy = F.normalize(base + 0.05 * torch.randn(b, d_c), p=2, dim=-1)
    rep_good = contrastive_health_report(base, noisy, tau=0.07)
    assert rep_good["mi_saturation"] > 0.98
    assert rep_good["row_entropy"] < 0.15
    assert rep_good["top10_neg_mass"] > 0.60

    # (c) Temperatura excessivamente alta (tau=2.0)
    rep_hi = contrastive_health_report(base, noisy, tau=2.0)
    assert rep_hi["row_entropy"] > 3.40
    assert rep_hi["mi_saturation"] < 0.15
    assert rep_hi["top10_neg_mass"] < 0.15


def verify_ex_cap05_04() -> None:
    """Valida Exercicio 5.4 (proof, projecao tangencial e crescimento da norma)."""
    torch.manual_seed(99)
    z = (2.5 * torch.randn(1, 5, dtype=torch.float64)).requires_grad_(True)
    v = F.normalize(torch.randn(4, 5, dtype=torch.float64), p=2, dim=-1)
    tau = 0.1
    u = F.normalize(z, p=2, dim=-1)
    loss_i = F.cross_entropy((u @ v.T) / tau, torch.tensor([0]))
    loss_i.backward()

    with torch.no_grad():
        r = z.norm(p=2).item()
        u_det = u.detach()[0]
        p = F.softmax((u.detach() @ v.T) / tau, dim=-1)[0]
        g_u = (p @ v - v[0]) / tau
        proj = torch.eye(5, dtype=torch.float64) - torch.outer(u_det, u_det)
        g_z_formula = (proj @ g_u) / r
        assert torch.allclose(z.grad[0], g_z_formula, atol=1e-10)
        # Ortogonalidade radial
        assert abs(float(z.detach()[0] @ z.grad[0])) < 1e-12
        # Crescimento monotonico da norma
        eta = 0.3
        z_next = z.detach()[0] - eta * z.grad[0]
        expected_sq = float(z.detach()[0].pow(2).sum() + (eta ** 2) * z.grad[0].pow(2).sum())
        assert math.isclose(float(z_next.pow(2).sum()), expected_sq, rel_tol=1e-12)
        assert float(z_next.norm()) > r


def verify_ex_cap05_05() -> None:
    """Valida Exercicio 5.5 (interleaved: KoLeo vs uniformidade + memoria ViT-B/16)."""
    ang_a = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]
    ang_b = [0.0, 45.0, 46.0, 90.0, 180.0, 270.0]

    def metrics(angles: List[float]) -> Tuple[float, float]:
        z = np.array([[math.cos(math.radians(a)), math.sin(math.radians(a))] for a in angles])
        dmins = [min(float(np.linalg.norm(z[i] - z[j])) for j in range(len(z)) if j != i) for i in range(len(z))]
        koleo = float(-np.mean(np.log(np.array(dmins))))
        sqd = [float(np.sum((z[i] - z[j]) ** 2)) for i in range(len(z)) for j in range(len(z)) if i != j]
        unif = math.log(float(np.mean(np.exp(-2.0 * np.array(sqd)))))
        return koleo, unif

    ka, ua = metrics(ang_a)
    kb, ub = metrics(ang_b)
    assert math.isclose(ka, 0.0, abs_tol=1e-9)
    assert math.isclose(ua, -2.896924, abs_tol=1e-5)
    assert math.isclose(kb, 1.326577, abs_tol=1e-5)
    assert math.isclose(ub, -1.867491, abs_tol=1e-5)

    # Memoria ViT-B/16 em bf16
    per_img = 197 * 768 * 2
    assert per_img == 302592
    m256_mib = (256 * per_img) / (1024 ** 2)
    m32768_gib = (32768 * per_img) / (1024 ** 3)
    assert math.isclose(m256_mib, 73.875, abs_tol=1e-2)
    assert math.isclose(m32768_gib, 9.234375, abs_tol=1e-2)


def verify_codewalks() -> None:
    """Extrai e executa standalone todos os blocos codewalk executable: true de cap05.yaml."""
    codes = _extract_executable_codewalks(CHAPTER_PATH)
    assert len(codes) == 1, f"Esperado 1 codewalk executavel, encontrado {len(codes)}"
    for idx, code in enumerate(codes, 1):
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Codewalk {idx} falhou:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def main() -> None:
    verify_thm_5_1()
    verify_thm_5_2()
    verify_ex_5_1()
    verify_ex_5_2()
    verify_ex_cap05_01()
    verify_ex_cap05_02()
    verify_ex_cap05_03()
    verify_ex_cap05_04()
    verify_ex_cap05_05()
    verify_codewalks()
    print("cap05_verify.py: TODAS AS 10 VERIFICACOES PASSARAM COM SUCESSO!")


if __name__ == "__main__":
    main()
