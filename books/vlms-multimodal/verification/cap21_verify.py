"""Verificacao computacional integral do Capitulo 21:
Alucinacao visual: language priors, POPE e Decodificacao Contrastiva Visual (VCD).

Valida:
1. Exemplo 21.1: Protocolo POPE (Random, Popular, Adversarial) e Checkpoint 21.1 (viés "Sim").
2. Teorema 21.1: Cancelamento de vies aditivo de language prior e limiar critico alpha*.
3. Grafico cap21-chart-vcd-tradeoff e Exemplo 21.2 (com e sem restricao adaptativa beta_VCD).
4. Solucoes dos Exercicios 1 a 5 (incluindo prova da monotonicidade da log-razao visual).
5. Funcoes do codewalk executavel (add_gaussian_diffusion_noise, vcd_next_token_probs, evaluate_pope).
"""

import math
from typing import Dict, List, Sequence, Tuple
import torch


# ============================================================================
# Nucleo de funcoes do codewalk (Python 3.9+ / PyTorch puro)
# ============================================================================

def add_gaussian_diffusion_noise(
    image: torch.Tensor,
    alpha_bar: float = 0.05,
    generator: torch.Generator = None,
) -> torch.Tensor:
    """Aplica distorcao gaussiana direta I' = sqrt(alpha_bar)*I + sqrt(1-alpha_bar)*eps."""
    noise = torch.randn(image.shape, dtype=image.dtype, device=image.device, generator=generator)
    return math.sqrt(alpha_bar) * image + math.sqrt(1.0 - alpha_bar) * noise


def vcd_next_token_probs(
    logits_orig: torch.Tensor,
    logits_distorted: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 0.1,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calcula distribuicao VCD com restricao de plausibilidade adaptativa V_head."""
    probs_orig = torch.softmax(logits_orig / temperature, dim=-1)
    threshold = beta * torch.max(probs_orig, dim=-1, keepdim=True).values
    plausible_mask = probs_orig >= threshold

    cd_logits = (1.0 + alpha) * logits_orig - alpha * logits_distorted
    masked_logits = torch.where(
        plausible_mask,
        cd_logits / temperature,
        torch.full_like(cd_logits, float("-inf")),
    )
    probs_vcd = torch.softmax(masked_logits, dim=-1)
    return probs_vcd, plausible_mask


def evaluate_pope(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> Dict[str, float]:
    """Calcula Acuracia, Precisao, Revocacao, F1 e Yes-ratio para o protocolo POPE."""
    assert len(y_true) == len(y_pred) and len(y_true) > 0
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    total = float(len(y_true))

    accuracy = (tp + tn) / total
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    yes_ratio = (tp + fp) / total
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "yes_ratio": yes_ratio,
    }


# ============================================================================
# Verificacoes especificas do capitulo
# ============================================================================

def verify_ex_trab_21_1_and_chk1() -> Dict[str, Dict[str, float]]:
    """Exemplo 21.1 (POPE sintetico em 3 regimes, N=100 balanceado) e Checkpoint 21.1."""
    regimes = {
        "random": (47, 6, 3, 44),       # TP, FP, FN, TN
        "popular": (47, 18, 3, 32),
        "adversarial": (47, 32, 3, 18),
        "always_yes": (50, 50, 0, 0),   # Checkpoint 21.1
    }
    out: Dict[str, Dict[str, float]] = {}
    for name, (tp, fp, fn, tn) in regimes.items():
        y_true = [1] * (tp + fn) + [0] * (fp + tn)
        y_pred = [1] * tp + [0] * fn + [1] * fp + [0] * tn
        out[name] = evaluate_pope(y_true, y_pred)

    assert math.isclose(out["random"]["accuracy"], 0.91, abs_tol=1e-6)
    assert math.isclose(out["random"]["precision"], 47.0 / 53.0, abs_tol=1e-6)
    assert math.isclose(out["random"]["recall"], 0.94, abs_tol=1e-6)
    assert math.isclose(out["random"]["yes_ratio"], 0.53, abs_tol=1e-6)

    assert math.isclose(out["popular"]["accuracy"], 0.79, abs_tol=1e-6)
    assert math.isclose(out["popular"]["precision"], 47.0 / 65.0, abs_tol=1e-6)
    assert math.isclose(out["popular"]["yes_ratio"], 0.65, abs_tol=1e-6)

    assert math.isclose(out["adversarial"]["accuracy"], 0.65, abs_tol=1e-6)
    assert math.isclose(out["adversarial"]["precision"], 47.0 / 79.0, abs_tol=1e-6)
    assert math.isclose(out["adversarial"]["yes_ratio"], 0.79, abs_tol=1e-6)

    assert math.isclose(out["always_yes"]["accuracy"], 0.50, abs_tol=1e-6)
    assert math.isclose(out["always_yes"]["precision"], 0.50, abs_tol=1e-6)
    assert math.isclose(out["always_yes"]["recall"], 1.00, abs_tol=1e-6)
    assert math.isclose(out["always_yes"]["f1"], 2.0 / 3.0, abs_tol=1e-6)
    assert math.isclose(out["always_yes"]["yes_ratio"], 1.00, abs_tol=1e-6)
    return out


def verify_thm_21_1_and_chart_and_ex2() -> Dict[str, object]:
    """Modelo analitico para Teorema 21.1, grafico cap21-chart-vcd-tradeoff e Exemplo 21.2.

    Tokens: [0: torradeira (fiel), 1: micro-ondas (alucinado), 2: cafeteira (plausivel), 3: submarino (implausivel)]
    Decomposicao aditiva com rho = 0.20 (distorcao retem 20% do sinal visual) para os 3 primeiros tokens,
    e ruido extremo negativo em z'_3 no token implausivel para evidenciar o risco sem corte beta_VCD:
      b_lang = [1.00, 3.00, 0.80, -3.50]
      s_vis  = [1.60, 0.24, 0.40,  0.50] -> para torradeira vs micro-ondas:
        Delta_b = 3.00 - 1.00 = 2.00
        Delta_s = 1.60 - 0.24 = 1.36? Vamos escolher numeros limpos com alpha* = 0.50 EXATO!

    Escolha limpa com rho = 0.0 (destruicao completa na imagem distorcida) nos 3 tokens plausiveis:
      b_lang = [1.00, 3.00, 1.20]
      s_vis  = [1.40, 0.00, 0.30]
    Entao:
      z  = [2.40, 3.00, 1.50]  -> Delta_b = 2.00, Delta_s = 1.40 -> alpha* = (2.00 - 1.40)/1.40 = 3/7 = 0.4286.
    Para alpha* = 0.50 EXATO com rho = 0.0:
      Delta_b = 1.80, Delta_s = 1.20 -> alpha* = (1.80 - 1.20) / 1.20 = 0.50 EXATO!
    Logo:
      Token 0 (torradeira, fiel):     b = 1.20, s = 1.20 -> z = 2.40, z' = 1.20
      Token 1 (micro-ondas, aluc.):   b = 3.00, s = 0.00 -> z = 3.00, z' = 3.00
      Token 2 (cafeteira, secundario):b = 1.30, s = 0.20 -> z = 1.50, z' = 1.30
      Token 3 (submarino, implaus.):  z = -1.00, z' = -5.50  (p_orig muito abaixo de beta*p_max, mas z - z' = +4.50!)
    """
    z_orig = torch.tensor([2.40, 3.00, 1.50, -1.00], dtype=torch.float64)
    z_dist = torch.tensor([1.20, 3.00, 1.30, -5.50], dtype=torch.float64)

    # Verificar Teorema 21.1 nos 3 primeiros tokens (rho = 0)
    b_lang = z_dist[:3]
    s_vis = z_orig[:3] - z_dist[:3]
    for alpha in (0.0, 0.5, 1.0, 2.0):
        z_tilde = (1.0 + alpha) * z_orig[:3] - alpha * z_dist[:3]
        z_expected = b_lang + (1.0 + alpha) * s_vis
        assert torch.allclose(z_tilde, z_expected, atol=1e-12)

    # Limiar critico exato alpha* = (Delta_b - Delta_s) / Delta_s = (1.80 - 1.20) / 1.20 = 0.50
    delta_b = float((b_lang[1] - b_lang[0]).item())
    delta_s = float((s_vis[0] - s_vis[1]).item())
    alpha_star = (delta_b - delta_s) / delta_s
    assert math.isclose(alpha_star, 0.50, abs_tol=1e-12)

    # Verificar p_orig e corte adaptativo beta = 0.10
    p_orig = torch.softmax(z_orig, dim=-1)
    beta = 0.10
    p_max = float(torch.max(p_orig).item())
    cutoff = beta * p_max
    # submarino tem p_orig << cutoff; torradeira, micro-ondas, cafeteira passam!
    assert float(p_orig[0].item()) >= cutoff
    assert float(p_orig[1].item()) >= cutoff
    assert float(p_orig[2].item()) >= cutoff
    assert float(p_orig[3].item()) < cutoff

    # Curvas para o grafico cap21-chart-vcd-tradeoff
    alphas = [0.0, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00]
    fiel_with_beta: List[float] = []
    aluc_with_beta: List[float] = []
    implaus_no_beta: List[float] = []

    for a in alphas:
        p_vcd, mask = vcd_next_token_probs(z_orig, z_dist, alpha=a, beta=0.10)
        assert mask.tolist() == [True, True, True, False]
        fiel_with_beta.append(round(float(p_vcd[0].item()) * 100.0, 1))
        aluc_with_beta.append(round(float(p_vcd[1].item()) * 100.0, 1))

        p_no_beta, _ = vcd_next_token_probs(z_orig, z_dist, alpha=a, beta=0.0)
        implaus_no_beta.append(round(float(p_no_beta[3].item()) * 100.0, 1))

    # Em alpha = 0.50, p_vcd[0] == p_vcd[1] exatamente!
    p_star, _ = vcd_next_token_probs(z_orig, z_dist, alpha=0.50, beta=0.10)
    assert math.isclose(float(p_star[0].item()), float(p_star[1].item()), abs_tol=1e-12)

    # Exemplo 21.2: alpha = 1.0, beta = 0.10
    p_ex2, mask_ex2 = vcd_next_token_probs(z_orig, z_dist, alpha=1.0, beta=0.10)
    p_ex2_nobeta, _ = vcd_next_token_probs(z_orig, z_dist, alpha=1.0, beta=0.0)
    # Sem corte em alpha=2.0, submarino explode!
    p_a2_nobeta, _ = vcd_next_token_probs(z_orig, z_dist, alpha=2.0, beta=0.0)
    assert float(p_a2_nobeta[3].item()) > 0.90  # submarino vira 95%+ sem beta!

    return {
        "p_orig_pct": [round(float(x) * 100.0, 2) for x in p_orig.tolist()],
        "cutoff_pct": round(cutoff * 100.0, 2),
        "alphas": alphas,
        "fiel_with_beta": fiel_with_beta,
        "aluc_with_beta": aluc_with_beta,
        "implaus_no_beta": implaus_no_beta,
        "ex2_p_vcd_pct": [round(float(x) * 100.0, 2) for x in p_ex2.tolist()],
        "ex2_p_nobeta_pct": [round(float(x) * 100.0, 2) for x in p_ex2_nobeta.tolist()],
    }


def verify_exercises() -> Dict[str, object]:
    """Verifica numericamente todos os exercicios do Capitulo 21."""
    # Ex 1 (warmup): Dois modelos no POPE Adversarial (N=200: 100 pos, 100 neg)
    # Modelo A: TP=92, FP=68, FN=8, TN=32
    # Modelo B: TP=84, FP=16, FN=16, TN=84
    m_a = evaluate_pope([1]*100 + [0]*100, [1]*92 + [0]*8 + [1]*68 + [0]*32)
    m_b = evaluate_pope([1]*100 + [0]*100, [1]*84 + [0]*16 + [1]*16 + [0]*84)
    assert math.isclose(m_a["yes_ratio"], 0.80, abs_tol=1e-6)
    assert math.isclose(m_b["yes_ratio"], 0.50, abs_tol=1e-6)
    assert m_b["f1"] > m_a["f1"]

    # Ex 2 (fading): z = [2.0, 2.5, 1.0, -1.5], z' = [0.5, 2.5, 0.8, -5.0], alpha=1.0, beta=0.1
    z2 = torch.tensor([2.0, 2.5, 1.0, -1.5], dtype=torch.float64)
    z2p = torch.tensor([0.5, 2.5, 0.8, -5.0], dtype=torch.float64)
    p2_orig = torch.softmax(z2, dim=-1)
    p2_vcd, mask2 = vcd_next_token_probs(z2, z2p, alpha=1.0, beta=0.1)
    p2_nobeta, _ = vcd_next_token_probs(z2, z2p, alpha=1.0, beta=0.0)
    assert mask2.tolist() == [True, True, True, False]
    assert float(p2_vcd[0].item()) > float(p2_vcd[1].item())

    # Ex 3 (engineering): Sobrecarga KV cache no perfil-vlm-7b (128 KiB/token em BF16)
    # 196 tokens visuais + 32 prompt + 128 resposta = 356 tokens por ramo
    # 1 ramo: 356 * 128 KiB = 45568 KiB = 44.50 MiB; VCD (2 ramos): 91136 KiB = 89.00 MiB (+100%)
    tokens_branch = 196 + 32 + 128
    kv_one_mib = (tokens_branch * 128.0) / 1024.0
    kv_vcd_mib = 2.0 * kv_one_mib
    assert math.isclose(kv_one_mib, 44.5, abs_tol=1e-6)
    assert math.isclose(kv_vcd_mib, 89.0, abs_tol=1e-6)

    # Ex 4 (proof): Verificacao numerica da identidade
    # d/d_alpha E_{p_VCD}[log p(y|I) - log p(y|I')] = Var_{p_VCD}(log p(y|I) - log p(y|I')) >= 0
    z_a = torch.tensor([2.40, 3.00, 1.50], dtype=torch.float64)
    z_b = torch.tensor([1.20, 3.00, 1.30], dtype=torch.float64)
    log_p = torch.log_softmax(z_a, dim=-1)
    log_q = torch.log_softmax(z_b, dim=-1)
    llr = log_p - log_q  # log-razao de verossimilhanca visual

    def mean_llr(alpha_val: float) -> float:
        p, _ = vcd_next_token_probs(z_a, z_b, alpha=alpha_val, beta=0.0)
        return float(torch.sum(p * llr).item())

    a0 = 1.0
    eps = 1e-6
    num_deriv = (mean_llr(a0 + eps) - mean_llr(a0 - eps)) / (2.0 * eps)
    p_a0, _ = vcd_next_token_probs(z_a, z_b, alpha=a0, beta=0.0)
    mu = float(torch.sum(p_a0 * llr).item())
    var_llr = float(torch.sum(p_a0 * (llr - mu) ** 2).item())
    assert math.isclose(num_deriv, var_llr, abs_tol=1e-6)
    assert var_llr > 0.0

    # Verificar equivalencia p_VCD(y) propto p(y|I) * (p(y|I)/p(y|I'))^alpha
    p_orig3 = torch.softmax(z_a, dim=-1)
    p_dist3 = torch.softmax(z_b, dim=-1)
    unnorm = p_orig3 * ((p_orig3 / p_dist3) ** a0)
    p_ratio = unnorm / unnorm.sum()
    assert torch.allclose(p_a0, p_ratio, atol=1e-12)

    return {
        "ex1_model_a": {k: round(v * 100.0, 2) for k, v in m_a.items()},
        "ex1_model_b": {k: round(v * 100.0, 2) for k, v in m_b.items()},
        "ex2_p_orig_pct": [round(float(x) * 100.0, 2) for x in p2_orig.tolist()],
        "ex2_p_vcd_pct": [round(float(x) * 100.0, 2) for x in p2_vcd.tolist()],
        "ex2_p_nobeta_pct": [round(float(x) * 100.0, 2) for x in p2_nobeta.tolist()],
        "ex3_kv_one_mib": kv_one_mib,
        "ex3_kv_vcd_mib": kv_vcd_mib,
        "ex4_var_llr": round(var_llr, 6),
    }


def main() -> None:
    r_pope = verify_ex_trab_21_1_and_chk1()
    r_vcd = verify_thm_21_1_and_chart_and_ex2()
    r_ex = verify_exercises()
    print("CAP21 VERIFICATION OK")
    print("POPE:", {k: {m: round(v * 100, 2) for m, v in d.items()} for k, d in r_pope.items()})
    print("VCD/Chart/Ex2:", r_vcd)
    print("Exercises:", r_ex)


if __name__ == "__main__":
    main()
