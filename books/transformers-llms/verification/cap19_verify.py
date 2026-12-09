from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GIB = 1024 ** 3
LUMEN_NANO = dict(L=4, d=128, h=4, n_kv=2, d_ff=384, V=512)
LUMEN_7B = dict(L=32, d=4096, h=32, n_kv=8, d_ff=11008, V=32768)


def compute_ece_from_bins(
    counts: list[int],
    confs: list[float],
    corrects: list[int],
) -> tuple[float, list[float], list[float]]:
    """Calcula ECE exato a partir de contagens, confianças médias e acertos por bin."""
    n = sum(counts)
    assert n > 0
    accs = [c / m for c, m in zip(corrects, counts)]
    contribs = [(m / n) * abs(acc - conf) for m, acc, conf in zip(counts, accs, confs)]
    return sum(contribs), accs, contribs


def verify_section_1_ece_basics() -> None:
    """Valida casos extremos da Eq. (19.1) (ECE)."""
    # Perfeitamente calibrado -> ECE = 0
    ece_zero, _, _ = compute_ece_from_bins([50, 50], [0.6, 0.9], [30, 45])
    assert abs(ece_zero) <= 1e-12
    # Superconfiante extremo: conf = 1.0, acc = 0.5 -> ECE = 0.5
    ece_half, _, _ = compute_ece_from_bins([100], [1.0], [50])
    assert abs(ece_half - 0.5) <= 1e-12


def verify_chk_ece() -> float:
    """Valida cap19-chk-ece-calibracao (2 bins, n=100) e traps."""
    counts = [60, 40]
    confs = [0.90, 0.60]
    corrects = [42, 28]
    ece, accs, contribs = compute_ece_from_bins(counts, confs, corrects)
    assert abs(accs[0] - 0.70) <= 1e-12
    assert abs(accs[1] - 0.70) <= 1e-12
    assert abs(contribs[0] - 0.12) <= 1e-12
    assert abs(contribs[1] - 0.04) <= 1e-12
    assert abs(ece - 0.16) <= 1e-12

    # Traps:
    # 1. Cancelamento de sinal (erro global marginal |acc_global - conf_global|)
    n = sum(counts)
    acc_global = sum(corrects) / n  # 0.70
    conf_global = sum(m * c for m, c in zip(counts, confs)) / n  # 0.78
    trap_cancel = abs(acc_global - conf_global)  # 0.08
    assert abs(trap_cancel - 0.08) <= 1e-12

    # 2. Média simples sem ponderação por |B_m|/n
    trap_unweighted_mean = (abs(0.70 - 0.90) + abs(0.70 - 0.60)) / 2.0  # 0.15
    assert abs(trap_unweighted_mean - 0.15) <= 1e-12

    # 3. Soma simples dos erros absolutos
    trap_sum = abs(0.70 - 0.90) + abs(0.70 - 0.60)  # 0.30
    assert abs(trap_sum - 0.30) <= 1e-12

    return ece


def verify_section_3_welch_chart() -> None:
    """Valida a curva de interferência mínima (cota de Welch) em cap19-chart-welch-superposicao."""
    ratios = [1, 2, 4, 8, 16]
    expected = {
        4: [0.0, 0.378, 0.4472, 0.4752, 0.488],
        16: [0.0, 0.1796, 0.2182, 0.2348, 0.2425],
        128: [0.0, 0.0626, 0.0766, 0.0827, 0.0856],
    }
    for d, exp_vals in expected.items():
        got = [
            round(math.sqrt((r * d - d) / (d * (r * d - 1))), 4) if r > 1 else 0.0
            for r in ratios
        ]
        assert got == exp_vals, f"d={d}: {got} != {exp_vals}"


def verify_worked_example() -> None:
    """Valida cap19-we-ece-superposicao: ECE em 4 bins (n=200) e superposição F=3 em R^2."""
    # Parte A: ECE em 4 bins (n = 200)
    counts = [20, 40, 60, 80]
    confs = [0.55, 0.65, 0.80, 0.95]
    corrects = [10, 24, 42, 60]
    ece, accs, contribs = compute_ece_from_bins(counts, confs, corrects)

    assert sum(counts) == 200
    assert [round(a, 6) for a in accs] == [0.50, 0.60, 0.70, 0.75]
    assert [round(c, 6) for c in contribs] == [0.005, 0.010, 0.030, 0.080]
    assert abs(ece - 0.125) <= 1e-12

    acc_global = sum(corrects) / sum(counts)
    conf_global = sum(m * c for m, c in zip(counts, confs)) / sum(counts)
    assert abs(acc_global - 0.68) <= 1e-12
    assert abs(conf_global - 0.805) <= 1e-12
    assert abs((contribs[3] / ece) - 0.64) <= 1e-12

    # Parte B: F = 3 vetores unitários simétricos em R^2 (120 graus)
    W = np.array(
        [
            [1.0, -0.5, -0.5],
            [0.0, math.sqrt(3.0) / 2.0, -math.sqrt(3.0) / 2.0],
        ],
        dtype=np.float64,
    )
    # Normas unitárias
    norms = np.linalg.norm(W, axis=0)
    assert np.allclose(norms, np.ones(3), atol=1e-12)

    # Matriz de Gram W^T W: 1 na diagonal, -0.5 fora da diagonal
    G = W.T @ W
    expected_G = np.array(
        [
            [1.0, -0.5, -0.5],
            [-0.5, 1.0, -0.5],
            [-0.5, -0.5, 1.0],
        ],
        dtype=np.float64,
    )
    assert np.allclose(G, expected_G, atol=1e-12)

    # Caso 1-esparso: f = [1, 0, 0]
    f1 = np.array([1.0, 0.0, 0.0])
    x1 = W @ f1
    raw1 = W.T @ x1
    rec1 = np.maximum(0.0, raw1)
    assert np.allclose(raw1, np.array([1.0, -0.5, -0.5]), atol=1e-12)
    assert np.allclose(rec1, f1, atol=1e-12)

    # Caso 2-esparso (passo faded): f = [1, 1, 0]
    f12 = np.array([1.0, 1.0, 0.0])
    x12 = W @ f12
    raw12 = W.T @ x12
    rec12 = np.maximum(0.0, raw12)
    assert np.allclose(raw12, np.array([0.5, 0.5, -1.0]), atol=1e-12)
    assert np.allclose(rec12, np.array([0.5, 0.5, 0.0]), atol=1e-12)
    sq_err_12 = float(np.sum((f12 - rec12) ** 2))
    assert abs(sq_err_12 - 0.5) <= 1e-12


def verify_codewalk_auditoria_sae() -> None:
    """Espelho exato do codewalk executável cap19-code-auditoria-sae em PyTorch."""
    torch.manual_seed(19)

    # 1. Cálculo exato de ECE (Eq. 19.1)
    def expected_calibration_error(
        confs: torch.Tensor, correct: torch.Tensor, n_bins: int = 4
    ) -> float:
        edges = torch.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (confs > lo) & (confs <= hi) if lo > 0 else (confs >= lo) & (confs <= hi)
            if mask.any():
                w = mask.float().mean().item()
                ece += w * abs(correct[mask].float().mean().item() - confs[mask].mean().item())
        return ece

    # Validação contra os 4 bins do Exemplo 19.1 (em bins [0,0.25], ..., ou diretamente via dados do exemplo)
    confs_ex = torch.tensor([0.55] * 20 + [0.65] * 40 + [0.80] * 60 + [0.95] * 80)
    corr_ex = torch.tensor(
        [1] * 10 + [0] * 10 + [1] * 24 + [0] * 16 + [1] * 42 + [0] * 18 + [1] * 60 + [0] * 20,
        dtype=torch.float32,
    )
    # Com n_bins=10, cada confiança cai em seu próprio bin: 0.55->(0.5,0.6], 0.65->(0.6,0.7], 0.80->(0.7,0.8], 0.95->(0.9,1.0]
    ece_val = expected_calibration_error(confs_ex, corr_ex, n_bins=10)
    assert abs(ece_val - 0.125) < 1e-5, f"ECE obtido: {ece_val}"

    # 2. Logit Lens sobre o fluxo residual do Lumen-Nano (L=4, d=128, |V|=512)
    L, d, V = 4, 128, 512
    rms_final = nn.RMSNorm(d)
    W_U = nn.Parameter(torch.randn(d, V) / math.sqrt(d))
    target_id = 42
    target_dir = F.normalize(W_U[:, target_id].detach(), dim=0)

    # Fluxo residual x^(l) refinando progressivamente na direção do token alvo
    x = torch.randn(1, d) * 0.4
    entropies, target_probs = [], []
    for l in range(L + 1):
        logits = rms_final(x) @ W_U
        probs = F.softmax(logits, dim=-1)
        ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).item()
        entropies.append(ent)
        target_probs.append(probs[0, target_id].item())
        x = x + 1.2 * target_dir.unsqueeze(0)  # atualização aditiva de bloco

    assert entropies[-1] < entropies[0], "Entropia do Logit Lens deveria cair com a profundidade"
    assert target_probs[-1] > target_probs[0], "Probabilidade do alvo deveria crescer com l"
    assert target_probs[-1] > 0.5

    # 3. Mini-SAE supercompleto (d=3 -> F=6) recuperando 6 atributos esparsos (octaedro)
    d_in, F_lat = 3, 6
    W_true = torch.cat([torch.eye(d_in), -torch.eye(d_in)], dim=1)  # (3, 6)
    N_pts = 1500
    active = (torch.rand(N_pts, F_lat) < 0.18).float()
    f_true = active * torch.empty(N_pts, F_lat).uniform_(0.5, 1.5)
    X_data = f_true @ W_true.T  # (N_pts, 3)

    init_dec = F.normalize(torch.randn(d_in, F_lat), dim=0)
    W_dec = nn.Parameter(init_dec.clone())
    W_enc = nn.Parameter(init_dec.T.clone())
    b_enc = nn.Parameter(torch.zeros(F_lat))
    b_dec = nn.Parameter(torch.zeros(d_in))
    opt = torch.optim.Adam([W_enc, b_enc, W_dec, b_dec], lr=0.05)

    for _ in range(500):
        opt.zero_grad()
        f_hat = F.relu((X_data - b_dec) @ W_enc.T + b_enc)
        x_hat = f_hat @ W_dec.T + b_dec
        loss = (X_data - x_hat).pow(2).sum(dim=-1).mean() + 0.12 * f_hat.abs().sum(dim=-1).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            W_dec.data = F.normalize(W_dec.data, dim=0)

    with torch.no_grad():
        f_hat = F.relu((X_data - b_dec) @ W_enc.T + b_enc)
        x_hat = f_hat @ W_dec.T + b_dec
        mse = (X_data - x_hat).pow(2).mean().item()
        l0 = (f_hat > 1e-2).float().sum(dim=-1).mean().item()
        cos_sim = (W_true.T @ W_dec).max(dim=1).values.mean().item()

    assert mse < 0.005, f"MSE muito alto: {mse}"
    assert 0.7 < l0 < 1.3, f"L0 esperado proximo de 1, obtido: {l0}"
    assert cos_sim > 0.999, f"Alinhamento de dicionario baixo: {cos_sim}"


def verify_ex_01() -> float:
    """Ex. 1 (warmup): ECE em 3 bins (n=100) e temperature scaling."""
    counts = [30, 50, 20]
    confs = [0.60, 0.85, 0.95]
    corrects = [15, 35, 19]
    ece, accs, contribs = compute_ece_from_bins(counts, confs, corrects)
    assert [round(a, 6) for a in accs] == [0.50, 0.70, 0.95]
    assert [round(c, 6) for c in contribs] == [0.030, 0.075, 0.000]
    assert abs(ece - 0.105) <= 1e-12

    # Invariância de argmax sob temperatura tau > 0
    logits = np.array([2.4, 1.1, -0.5])
    for tau in (0.5, 1.0, 2.0, 5.0):
        probs = np.exp(logits / tau) / np.sum(np.exp(logits / tau))
        assert int(np.argmax(probs)) == int(np.argmax(logits))

    # Traps
    trap_unweighted_mean = (0.10 + 0.15 + 0.00) / 3.0  # 0.0833333333
    trap_sum = 0.10 + 0.15 + 0.00                      # 0.25
    assert abs(trap_unweighted_mean - (1.0 / 12.0)) <= 1e-12
    assert abs(trap_sum - 0.25) <= 1e-12

    return ece


def verify_ex_02() -> float:
    """Ex. 2 (fading / variation_chain): position swapping em LLM-as-a-Judge (N=200)."""
    n_total = 200
    a_ab = 130
    a_ba = 80
    n_aa = 60
    n_bb = 50

    n_ab = a_ab - n_aa  # 70 (sempre 1.ª posição)
    n_ba = a_ba - n_aa  # 20 (sempre 2.ª posição)
    assert n_ab == 70
    assert n_ba == 20
    assert n_aa + n_bb + n_ab + n_ba == n_total
    assert n_bb + n_ba == n_total - a_ab  # B em (A,B) = 70
    assert n_bb + n_ab == n_total - a_ba  # B em (B,A) = 120

    consistency = (n_aa + n_bb) / n_total  # 0.55
    n_ties = n_ab + n_ba                   # 90
    win_rate_rigorous = (n_aa + 0.5 * n_ties) / n_total  # 105/200 = 0.525
    win_rate_naive = a_ab / n_total        # 0.65
    abs_err = abs(win_rate_naive - win_rate_rigorous)    # 0.125

    assert abs(consistency - 0.55) <= 1e-12
    assert abs(win_rate_rigorous - 0.525) <= 1e-12
    assert abs(win_rate_naive - 0.65) <= 1e-12
    assert abs(abs_err - 0.125) <= 1e-12

    # Traps
    trap_naive = 0.65
    trap_no_ties = n_aa / n_total                  # 0.30
    trap_drop_ties = n_aa / (n_aa + n_bb)          # 60/110 = 0.545454545...
    assert abs(trap_naive - 0.65) <= 1e-12
    assert abs(trap_no_ties - 0.30) <= 1e-12
    assert abs(trap_drop_ties - (6.0 / 11.0)) <= 1e-12

    return win_rate_rigorous


def verify_ex_03() -> float:
    """Ex. 3 (application): alucinação na cauda longa, limiar de abstenção c* e ganho de RAG."""
    w_head, w_tail = 0.70, 0.30
    p_head, p_tail = 0.90, 0.20

    # (a) Taxa global de alucinação sem abstenção
    hall_base = w_head * (1.0 - p_head) + w_tail * (1.0 - p_tail)  # 0.07 + 0.24 = 0.31
    assert abs(hall_base - 0.31) <= 1e-12

    # (b) Limiar crítico c* = p_tail / (1 - p_tail) = 0.20 / 0.80 = 0.25
    c_star = p_tail / (1.0 - p_tail)
    assert abs(c_star - 0.25) <= 1e-12
    assert p_tail - c_star * (1.0 - p_tail) == 0.0

    # (c) RAG na cauda longa: p_rec = 0.80 (acc 0.95), falha 0.20 (acc 0.15)
    p_tail_rag = 0.80 * 0.95 + 0.20 * 0.15  # 0.76 + 0.03 = 0.79
    assert abs(p_tail_rag - 0.79) <= 1e-12
    hall_rag = w_head * (1.0 - p_head) + w_tail * (1.0 - p_tail_rag)  # 0.07 + 0.063 = 0.133
    assert abs(hall_rag - 0.133) <= 1e-12
    reduction = hall_base - hall_rag  # 0.177
    assert abs(reduction - 0.177) <= 1e-12

    # Traps para c*
    trap_inv = (1.0 - p_tail) / p_tail  # 4.0
    assert abs(trap_inv - 4.0) <= 1e-12

    return c_star


def verify_ex_04() -> None:
    """Ex. 4 (proof / claim_eval): cota de Welch para superposição e contraexemplo do Logit Lens."""
    # (a) Cota de Welch: mu >= sqrt((F - d) / (d * (F - 1)))
    def welch_bound(F_dim: int, d_dim: int) -> float:
        return math.sqrt((F_dim - d_dim) / (d_dim * (F_dim - 1)))

    assert abs(welch_bound(3, 2) - 0.5) <= 1e-12
    assert abs(welch_bound(6, 3) - (1.0 / math.sqrt(5.0))) <= 1e-12

    # Verificação empírica com 500 conjuntos aleatórios de F=6 vetores unitários em R^3
    rng = np.random.default_rng(19)
    wb = welch_bound(6, 3)
    for _ in range(500):
        W = rng.standard_normal((3, 6))
        W /= np.linalg.norm(W, axis=0, keepdims=True)
        G = W.T @ W
        np.fill_diagonal(G, 0.0)
        mu = float(np.max(np.abs(G)))
        assert mu >= wb - 1e-12

    # (b) Contraexemplo explícito para Logit Lens (rotação ortogonal 90 graus em R^2)
    W_U = np.eye(2)  # token 0 -> e1, token 1 -> e2
    u = np.array([10.0, 0.0])  # estado final que prediz token 0 com prob ~1
    R = np.array([[0.0, -1.0], [1.0, 0.0]])  # rotação 90 graus
    x_l = R @ u  # [0, 10] -> ortogonal a e1, alinhado a e2!
    logits_l = x_l @ W_U
    probs_l = np.exp(logits_l - np.max(logits_l))
    probs_l /= np.sum(probs_l)
    assert probs_l[0] < 1e-4  # Logit Lens cru dá prob ~0 ao token 0
    # Mas a camada seguinte soma (R^T - I) x_l, recuperando u perfeitamente:
    x_next = x_l + (R.T - np.eye(2)) @ x_l
    assert np.allclose(x_next, u, atol=1e-12)
    logits_next = x_next @ W_U
    probs_next = np.exp(logits_next - np.max(logits_next))
    probs_next /= np.sum(probs_next)
    assert probs_next[0] > 0.9999


def verify_ex_05() -> float:
    """Ex. 5 (interleaved / synthesis): indução em GQA e orçamento do SAE 16x no Lumen-7B."""
    d = LUMEN_7B["d"]        # 4096
    h = LUMEN_7B["h"]        # 32
    n_kv = LUMEN_7B["n_kv"]  # 8
    assert h // n_kv == 4

    F_sae = 16 * d  # 65536
    assert F_sae == 65_536
    w_enc = F_sae * d
    w_dec = d * F_sae
    b_enc = F_sae
    b_dec = d
    total_params = w_enc + w_dec + b_enc + b_dec
    assert w_enc == 268_435_456
    assert total_params == 536_940_544

    bf16_bytes = 2 * total_params
    bf16_gib = bf16_bytes / GIB
    assert bf16_bytes == 1_073_881_088
    assert abs(bf16_gib - 1.0001296997070312) <= 1e-12

    # Traps
    trap_no_bias = 2 * d * F_sae            # 536_870_912
    trap_one_mat = d * F_sae                # 268_435_456
    trap_tied = d * F_sae + F_sae + d       # 268_505_088
    assert trap_no_bias == 536_870_912
    assert trap_one_mat == 268_435_456
    assert trap_tied == 268_505_088

    return float(total_params)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap19.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (tol <= 1e-9)."""
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return
    parsed = json.loads(raw)
    checked = 0
    if isinstance(parsed, dict):
        for bid, entry in parsed.items():
            if bid in computed_by_block_id:
                expected = float(entry["expected"])
                got = computed_by_block_id[bid]
                assert abs(got - expected) <= 1e-9, f"{bid}: expected {expected}, got {got}"
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                got = computed_by_block_id[bid]
                assert abs(got - expected) <= 1e-9, f"{bid}: expected {expected}, got {got}"
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_section_1_ece_basics()
    chk_ece = verify_chk_ece()
    verify_section_3_welch_chart()
    verify_worked_example()
    verify_codewalk_auditoria_sae()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    ex03 = verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()

    computed = {
        "cap19-chk-ece-calibracao": chk_ece,
        "cap19-ex-01": ex01,
        "cap19-ex-02": ex02,
        "cap19-ex-03": ex03,
        "cap19-ex-05": ex05,
    }
    validate_env_numeric_checks(computed)
    print("cap19_verify.py: todas as verificacoes passaram com sucesso.")
    for k, v in computed.items():
        print(f"  {k}: {v:.12f}")


if __name__ == "__main__":
    main()
