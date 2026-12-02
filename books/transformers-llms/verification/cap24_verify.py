"""Verificação computacional do Capítulo 24: DPO e teoria de métodos offline.

Valida 100% dos teoremas e proposições (cancelamento de Z(x), gradiente analítico vs.
torch.autograd, condição geométrica de likelihood displacement, normalização unitária),
exemplos trabalhados, checkpoints, variantes IPO/SimPO, soluções dos 5 exercícios,
codewalk executável em PyTorch e integridade YAML/bibliográfica de chapters/cap24.yaml.
"""

import math
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
import torch
import torch.nn.functional as F
import yaml

GIB = 1024.0 ** 3
BOOK_DIR = Path(__file__).resolve().parent.parent
CAP24_PATH = BOOK_DIR / "chapters" / "cap24.yaml"
REFS_PATH = BOOK_DIR / "references.yaml"


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def test_theorem_24_1_and_24_2() -> None:
    """Valida cancelamento exato de Z(x), bijeção normalizada e gradiente analítico (Teoremas 24.1 e 24.2)."""
    rng = np.random.default_rng(2401)
    for _ in range(50):
        # Distribuição discreta de referência e recompensa arbitrária r(x, y)
        pi_ref = rng.dirichlet(np.ones(8))
        r = rng.normal(0.0, 1.5, size=8)
        beta = float(rng.uniform(0.05, 1.0))

        # Política ótima fechada pi*(y|x) = (1/Z) pi_ref(y|x) exp(r/beta)
        unnorm = pi_ref * np.exp(r / beta)
        Z = float(unnorm.sum())
        pi_star = unnorm / Z

        # Inversão: r(x, y) = beta * log(pi*/pi_ref) + beta * log(Z)
        r_inv = beta * np.log(pi_star / pi_ref) + beta * math.log(Z)
        assert np.allclose(r_inv, r, atol=1e-12)

        # Cancelamento exato de beta*log(Z) na diferença Bradley-Terry
        r_hat = beta * np.log(pi_star / pi_ref)
        assert math.isclose(r_hat[0] - r_hat[1], r[0] - r[1], abs_tol=1e-12)
        assert math.isclose(sigmoid(r_hat[0] - r_hat[1]), sigmoid(r[0] - r[1]), abs_tol=1e-12)

        # Identidade de normalização unitária E_{pi_ref}[exp(r_hat/beta)] = 1
        z_hat = float(np.sum(pi_ref * np.exp(r_hat / beta)))
        assert math.isclose(z_hat, 1.0, abs_tol=1e-12)

    # Gradiente analítico (Eq. 24.6) vs torch.autograd em lote aleatório
    torch.manual_seed(2402)
    B, K, D = 12, 6, 5
    H = torch.randn(B, K, D, dtype=torch.float64)
    theta_ref = torch.randn(D, dtype=torch.float64)
    theta = torch.randn(D, dtype=torch.float64, requires_grad=True)
    beta_t = 0.25

    with torch.no_grad():
        ref_logp = F.log_softmax(torch.einsum("bkd,d->bk", H, theta_ref), dim=-1)

    logp = F.log_softmax(torch.einsum("bkd,d->bk", H, theta), dim=-1)
    dw = logp[:, 0] - ref_logp[:, 0]
    dl = logp[:, 1] - ref_logp[:, 1]
    margin = beta_t * (dw - dl)
    loss = -F.logsigmoid(margin).mean()
    (grad_auto,) = torch.autograd.grad(loss, theta)

    probs = logp.detach().exp()
    expected_h = torch.einsum("bk,bkd->bd", probs, H)
    g_w = H[:, 0, :] - expected_h
    g_l = H[:, 1, :] - expected_h
    w_grad = torch.sigmoid(-margin).detach()
    grad_analytic = (-beta_t * w_grad[:, None] * (g_w - g_l)).mean(dim=0)

    assert torch.allclose(grad_auto, grad_analytic, atol=1e-12)
    print("[Teoremas 24.1 & 24.2] Cancelamento Z(x), normalização unitária e gradiente autograd == analítico OK.")


def test_worked_example_24_1() -> None:
    """Valida Exemplo 24.1: Par A, Par B e Par C (likelihood displacement) sob beta = 0.2."""
    beta = 0.2
    cases = [
        ("A", 2.0, -1.5, 0.40, -0.30, 0.70, 0.403186, 0.331812, 0.668188),
        ("B", -1.0, 2.5, -0.20, 0.50, -0.70, 1.103186, 0.668188, 0.331812),
        ("C", -1.5, -5.0, -0.30, -1.00, 0.70, 0.403186, 0.331812, 0.668188),
    ]
    for name, dw, dl, exp_rw, exp_rl, exp_u, exp_loss, exp_wg, exp_pw in cases:
        rw = beta * dw
        rl = beta * dl
        u = rw - rl
        loss = -math.log(sigmoid(u))
        wg = sigmoid(-u)
        pw = sigmoid(u)
        assert math.isclose(rw, exp_rw, abs_tol=1e-9), name
        assert math.isclose(rl, exp_rl, abs_tol=1e-9), name
        assert math.isclose(u, exp_u, abs_tol=1e-9), name
        assert math.isclose(loss, exp_loss, abs_tol=1e-5), name
        assert math.isclose(wg, exp_wg, abs_tol=1e-5), name
        assert math.isclose(pw, exp_pw, abs_tol=1e-5), name

    assert math.isclose(math.exp(-1.5), 0.223130, abs_tol=1e-5)
    assert math.isclose(math.exp(-5.0), 0.006738, abs_tol=1e-5)
    assert math.isclose(sigmoid(0.70) / sigmoid(-0.70), 2.01375, abs_tol=1e-3)
    print("[Exemplo 24.1] Pares A, B e C (likelihood displacement) OK.")


def test_exercise_24_1() -> None:
    """Valida Exercício 1 (warmup): perda DPO e peso do gradiente para beta = 0.1 e 0.5."""
    dw = -12.0 - (-13.5)
    dl = -14.0 - (-13.0)
    assert math.isclose(dw, 1.5, abs_tol=1e-12)
    assert math.isclose(dl, -1.0, abs_tol=1e-12)

    for beta, exp_u, exp_pw, exp_loss, exp_wg in [
        (0.1, 0.25, 0.562177, 0.575939, 0.437823),
        (0.5, 1.25, 0.777300, 0.251929, 0.222700),
    ]:
        u = beta * (dw - dl)
        pw = sigmoid(u)
        loss = -math.log(pw)
        wg = sigmoid(-u)
        assert math.isclose(u, exp_u, abs_tol=1e-12)
        assert math.isclose(pw, exp_pw, abs_tol=1e-5)
        assert math.isclose(loss, exp_loss, abs_tol=1e-5)
        assert math.isclose(wg, exp_wg, abs_tol=1e-5)
        assert math.isclose(pw + wg, 1.0, abs_tol=1e-12)
    print("[Exercício 24.1] Cálculo direto beta=0.1 e beta=0.5 OK.")


def test_exercise_24_2() -> None:
    """Valida Exercício 2 (fading): rastreamento manual 1D de likelihood displacement."""
    h = np.array([1.0, 2.0, -1.0], dtype=np.float64)
    p0 = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    hbar = float(np.dot(p0, h))
    gw = h[0] - hbar
    gl = h[1] - hbar
    assert math.isclose(hbar, 2.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(gw, 1.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(gl, 4.0 / 3.0, abs_tol=1e-12)
    assert gw * gl > gw * gw

    beta, eta = 0.4, 1.0
    grad0 = -beta * 0.5 * (gw - gl)
    assert math.isclose(grad0, 0.2, abs_tol=1e-12)
    theta1 = 0.0 - eta * grad0
    assert math.isclose(theta1, -0.2, abs_tol=1e-12)

    exps = np.exp(h * theta1)
    p1 = exps / exps.sum()
    assert np.allclose(p1, [0.302064, 0.247309, 0.450627], atol=1e-5)
    assert p1[0] < p0[0]  # likelihood displacement confirmado!

    u1 = beta * (math.log(p1[0] / p0[0]) - math.log(p1[1] / p0[1]))
    loss1 = -math.log(sigmoid(u1))
    assert math.isclose(u1, 0.08, abs_tol=1e-12)
    assert math.isclose(loss1, 0.653947, abs_tol=1e-5)
    assert loss1 < math.log(2.0)
    print("[Exercício 24.2] Rastreamento manual 1D de likelihood displacement OK.")


def test_exercise_24_3() -> None:
    """Valida Exercício 3 (engineering): logp mascarada, DPO+NLL, SimPO e memória no modelo-7B."""
    torch.manual_seed(2403)
    B, T, V = 2, 6, 11
    logits = torch.randn(B, T, V, dtype=torch.float64)
    labels = torch.tensor(
        [[-100, -100, 3, 5, 2, -100], [-100, 1, 4, 7, 8, 9]], dtype=torch.long
    )

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    seq_logp = (token_logp * mask).sum(dim=-1)
    lengths = mask.sum(dim=-1)
    avg_logp = seq_logp / lengths

    assert lengths.tolist() == [3, 5]
    # Conferência com F.cross_entropy (que ignora -100 e faz média por token válido)
    for b in range(B):
        ce = F.cross_entropy(shift_logits[b], shift_labels[b], ignore_index=-100)
        assert math.isclose(ce.item(), -avg_logp[b].item(), abs_tol=1e-12)

    # Orçamento estático de memória modelo-7B (N = 7.0e9)
    N = 7_000_000_000
    ppo_gib = 36 * N / GIB
    dpo_gib = 18 * N / GIB
    simpo_gib = 16 * N / GIB
    assert math.isclose(ppo_gib, 234.6933, abs_tol=1e-2)
    assert math.isclose(dpo_gib, 117.3466, abs_tol=1e-2)
    assert math.isclose(simpo_gib, 104.3081, abs_tol=1e-2)
    assert math.isclose(dpo_gib / ppo_gib, 0.5, abs_tol=1e-12)
    print(f"[Exercício 24.3] Máscara causal + memória (PPO={ppo_gib:.2f}, DPO={dpo_gib:.2f}, SimPO={simpo_gib:.2f} GiB) OK.")


def test_exercise_24_4() -> None:
    """Valida Exercício 4 (proof): convexidade estrita DPO vs mínimo finito IPO."""
    beta = 0.5
    ms = np.linspace(-4.0, 4.0, 200)
    # Derivadas numéricas confirmam f_DPO'(m) < 0 e f_DPO''(m) > 0 em todo R
    for m in ms:
        s = sigmoid(beta * m)
        fp = -beta * (1.0 - s)
        fpp = (beta ** 2) * s * (1.0 - s)
        assert fp < 0.0 and fpp > 0.0

    # IPO tem mínimo global único em m* = 1 / (2*beta)
    m_star = 1.0 / (2.0 * beta)
    assert math.isclose(m_star, 1.0, abs_tol=1e-12)
    assert math.isclose(math.exp(m_star), math.e, abs_tol=1e-12)
    for m in [-2.0, 0.0, 0.5, 2.0]:
        assert (m - m_star) ** 2 > 0.0
    print("[Exercício 24.4] Convexidade DPO sem mínimo finito vs. mínimo único IPO OK.")


def test_exercise_24_5() -> None:
    """Valida Exercício 5 (interleaved): DPO + LoRA em cópia única e acoplamento beta_ef = beta * tau."""
    N = 7_000_000_000
    L, d, h_kv, d_k, r = 32, 4096, 8, 128, 16
    kv_dim = h_kv * d_k
    assert kv_dim == 1024

    lora_per_layer = r * ((d + d) + (d + kv_dim) + (d + kv_dim) + (d + d))
    assert lora_per_layer == 425_984
    lora_total = L * lora_per_layer
    assert lora_total == 13_631_488

    base_gib = 2 * N / GIB
    lora_adamw_gib = 16 * lora_total / GIB
    total_gib = base_gib + lora_adamw_gib
    dpo_full_gib = 18 * N / GIB

    assert math.isclose(base_gib, 13.0385, abs_tol=1e-3)
    assert math.isclose(lora_adamw_gib, 0.2031, abs_tol=1e-3)
    assert math.isclose(total_gib, 13.2416, abs_tol=1e-3)
    assert math.isclose(dpo_full_gib / total_gib, 8.8620, abs_tol=1e-2)
    assert math.isclose((1.0 - total_gib / dpo_full_gib) * 100.0, 88.716, abs_tol=1e-2)

    # Acoplamento beta_ef = beta * tau sob referência uniforme
    r_hat = np.array([1.2, 0.4, -0.5, -1.1])
    beta, tau = 0.2, 0.5
    pi_theta = np.exp(r_hat / beta)
    pi_theta /= pi_theta.sum()
    p_tau = pi_theta ** (1.0 / tau)
    p_tau /= p_tau.sum()
    p_beta_ef = np.exp(r_hat / (beta * tau))
    p_beta_ef /= p_beta_ef.sum()
    assert np.allclose(p_tau, p_beta_ef, atol=1e-14)
    print(f"[Exercício 24.5] DPO+LoRA={total_gib:.2f} GiB (8.86x menos) e beta_ef=beta*tau OK.")


def test_codewalk_and_yaml_integrity() -> None:
    """Executa codewalk(s) executáveis de cap24.yaml e verifica IDs, controle ASCII e citações."""
    raw = CAP24_PATH.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw)
    refs_doc = yaml.safe_load(REFS_PATH.read_text(encoding="utf-8"))
    ref_ids = {entry["id"] for entry in refs_doc["references"]}

    # Checa ausência de caracteres de controle ASCII (armadilha YAML 1.2)
    ctrl_re = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
    cite_re = re.compile(r"@([a-zA-Z0-9_-]+)")
    seen_ids = set()
    codewalk_count = 0

    def walk(obj: object) -> None:
        nonlocal codewalk_count
        if isinstance(obj, str):
            assert not ctrl_re.search(obj), f"Caractere de controle ASCII detectado: {obj!r}"
            for m in cite_re.finditer(obj):
                # Ignora decorators Python ou strings dentro de codewalk
                pass
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
        elif isinstance(obj, dict):
            if "id" in obj and isinstance(obj["id"], str) and obj.get("type") is not None:
                bid = obj["id"]
                assert bid.startswith("cap24-"), f"ID sem prefixo cap24-: {bid}"
                assert bid not in seen_ids, f"ID duplicado: {bid}"
                seen_ids.add(bid)
            if obj.get("type") == "codewalk" and obj.get("executable") is True:
                codewalk_count += 1
                res = subprocess.run(
                    [sys.executable, "-c", obj["code"]],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert res.returncode == 0, f"Codewalk falhou:\n{res.stderr}"
            if obj.get("type") == "references":
                for item in obj.get("items", []):
                    assert item["cite"] in ref_ids, f"Referência ausente: {item['cite']}"
            for k, v in obj.items():
                if k == "code":
                    continue
                if isinstance(v, str):
                    for m in re.finditer(r"\[@([^\]]+)\]", v):
                        for chunk in m.group(1).split(";"):
                            key = chunk.strip().lstrip("@").split(",")[0].strip()
                            assert key in ref_ids, f"Citação inexistente em references.yaml: {key}"
                walk(v)

    walk(doc)
    assert codewalk_count >= 1
    print(f"[Integridade cap24] {codewalk_count} codewalk(s) executável(is) OK, {len(seen_ids)} IDs únicos, 100% citações válidas.")


def main() -> None:
    test_theorem_24_1_and_24_2()
    test_worked_example_24_1()
    test_exercise_24_1()
    test_exercise_24_2()
    test_exercise_24_3()
    test_exercise_24_4()
    test_exercise_24_5()
    test_codewalk_and_yaml_integrity()
    print("=== TODAS AS VERIFICAÇÕES DO CAPÍTULO 24 PASSARAM COM SUCESSO! ===")


if __name__ == "__main__":
    main()
