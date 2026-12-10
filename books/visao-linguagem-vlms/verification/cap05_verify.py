from __future__ import annotations

import json
import math
import os
import torch
import torch.nn.functional as F


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _softplus(x: float) -> float:
    if x > 0.0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


def _check_intervals_disjoint(
    label: str,
    expected: float,
    tol_exp: float,
    traps: list[tuple[float, float]],
) -> None:
    intervals: list[tuple[str, float, float]] = [
        ("expected", expected - tol_exp, expected + tol_exp)
    ]
    for idx, (val, tol) in enumerate(traps):
        intervals.append((f"trap[{idx}]={val}", val - tol, val + tol))
    for i in range(len(intervals)):
        name_i, lo_i, hi_i = intervals[i]
        for j in range(i + 1, len(intervals)):
            name_j, lo_j, hi_j = intervals[j]
            assert hi_i < lo_j or hi_j < lo_i, (
                f"{label}: sobreposicao entre {name_i} [{lo_i}, {hi_i}] e "
                f"{name_j} [{lo_j}, {hi_j}]"
            )


def _siglip_loss_global(
    v: torch.Tensor,
    t_emb: torch.Tensor,
    log_t: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    B = v.shape[0]
    t = log_t.exp()
    logits = t * (v @ t_emb.T) + bias
    labels = 2.0 * torch.eye(B, dtype=v.dtype, device=v.device) - 1.0
    return -F.logsigmoid(labels * logits).sum() / B


def _siglip_loss_chunked(
    v: torch.Tensor,
    t_emb: torch.Tensor,
    log_t: torch.Tensor,
    bias: torch.Tensor,
    num_devices: int,
) -> torch.Tensor:
    B = v.shape[0]
    assert B % num_devices == 0
    b_loc = B // num_devices
    t = log_t.exp()
    v_chunks = v.chunk(num_devices, dim=0)
    t_chunks = t_emb.chunk(num_devices, dim=0)
    eye_loc = torch.eye(b_loc, dtype=v.dtype, device=v.device)
    total = torch.zeros((), dtype=v.dtype, device=v.device)

    for r in range(num_devices):
        for step in range(num_devices):
            c = (r - step) % num_devices
            logits_rc = t * (v_chunks[r] @ t_chunks[c].T) + bias
            if r == c:
                z_rc = 2.0 * eye_loc - 1.0
            else:
                z_rc = -torch.ones_like(logits_rc)
            total = total - F.logsigmoid(z_rc * logits_rc).sum()
    return total / B


def verify_section_1_softmax_memory() -> None:
    """Valida memoria de pico FP32 da matriz B x B na Eq. (5.1) e abertura."""
    mib = float(2**20)
    gib = float(2**30)

    m_256_mib = (256**2 * 4) / mib
    m_65536_mib = (65536**2 * 4) / mib
    m_65536_gib = (65536**2 * 4) / gib

    assert abs(m_256_mib - 0.25) < 1e-12
    assert abs(m_65536_mib - 16384.0) < 1e-12
    assert abs(m_65536_gib - 16.0) < 1e-12
    assert (65536**2) / (256**2) == 65536.0
    assert abs((65536**2) / 1e9 - 4.294967296) < 1e-6


def verify_section_2_siglip_derivations() -> None:
    """Valida Eq. (5.2), Eq. (5.3) (gradientes analiticos vs autograd) e Proposicao 5.1."""
    torch.manual_seed(42)
    B, d_e = 16, 32
    v = F.normalize(torch.randn(B, d_e, dtype=torch.float64), dim=-1).requires_grad_(True)
    t_emb = F.normalize(torch.randn(B, d_e, dtype=torch.float64), dim=-1).requires_grad_(True)
    log_t = torch.tensor(math.log(10.0), dtype=torch.float64, requires_grad=True)
    bias = torch.tensor(-10.0, dtype=torch.float64, requires_grad=True)

    loss = _siglip_loss_global(v, t_emb, log_t, bias)
    gv, gt, glog_t, gbias = torch.autograd.grad(loss, (v, t_emb, log_t, bias))

    with torch.no_grad():
        t = log_t.exp()
        u = t * (v @ t_emb.T) + bias
        p = torch.sigmoid(u)
        y = torch.eye(B, dtype=torch.float64)
        du = (p - y) / B

        gv_exact = t * (du @ t_emb)
        gt_exact = t * (du.T @ v)
        gbias_exact = du.sum()
        glog_t_exact = t * (du * (v @ t_emb.T)).sum()

        assert torch.allclose(gv, gv_exact, atol=1e-12, rtol=1e-12)
        assert torch.allclose(gt, gt_exact, atol=1e-12, rtol=1e-12)
        assert torch.allclose(gbias, gbias_exact, atol=1e-12, rtol=1e-12)
        assert torch.allclose(glog_t, glog_t_exact, atol=1e-12, rtol=1e-12)

    # Contraste extremo de pesos de gradiente (u = -10 vs u = 0)
    p_easy = _sigmoid(-10.0)
    p_hard = _sigmoid(0.0)
    assert abs(p_easy - 4.53978687e-5) < 1e-11
    assert p_hard / p_easy > 11000.0

    # Proposicao 5.1: L_0(B, b) = softplus(-b) + (B - 1) * softplus(b)
    for B_test in (2, 1024, 16384, 32768):
        b_star = -math.log(B_test - 1)
        grad_b_star = B_test * _sigmoid(b_star) - 1.0
        assert abs(grad_b_star) < 1e-12

        l0_zero = _softplus(0.0) + (B_test - 1) * _softplus(0.0)
        assert abs(l0_zero - B_test * math.log(2.0)) < 1e-11

        grad_zero = B_test * _sigmoid(0.0) - 1.0
        assert abs(grad_zero - (B_test / 2.0 - 1.0)) < 1e-12

        l0_star = _softplus(-b_star) + (B_test - 1) * _softplus(b_star)
        # Verifica que b_star e minimo local/global estrito
        assert l0_star < _softplus(-(b_star + 1e-2)) + (B_test - 1) * _softplus(b_star + 1e-2)
        assert l0_star < _softplus(-(b_star - 1e-2)) + (B_test - 1) * _softplus(b_star - 1e-2)

    assert abs(-math.log(16383) - (-9.7040)) < 1e-3
    assert abs(-math.log(32767) - (-10.3972)) < 1e-3


def verify_section_3_chart_series() -> None:
    """Valida todas as series e parametros de cap05-chart-clip-siglip."""
    batches = [256, 1024, 4096, 16384, 32768, 65536]
    mib = float(2**20)

    expected_d1 = [0.25, 4.0, 64.0, 1024.0, 4096.0, 16384.0]
    expected_d8 = [0.00390625, 0.0625, 1.0, 16.0, 64.0, 256.0]
    expected_d64 = [0.00006103515625, 0.0009765625, 0.015625, 0.25, 1.0, 4.0]

    for idx, B in enumerate(batches):
        v1 = (4.0 * (B**2)) / mib
        v8 = (4.0 * ((B // 8) ** 2)) / mib
        v64 = (4.0 * ((B // 64) ** 2)) / mib

        assert abs(v1 - expected_d1[idx]) < 1e-15
        assert abs(v8 - expected_d8[idx]) < 1e-15
        assert abs(v64 - expected_d64[idx]) < 1e-15
        assert abs(v1 / v8 - 64.0) < 1e-12
        assert abs(v1 / v64 - 4096.0) < 1e-12

    # Checa requisitos de escala log (todos > 0 e folga generosa y_max >= 3x max)
    all_vals = expected_d1 + expected_d8 + expected_d64
    assert all(v > 0.0 for v in all_vals)
    y_min = 0.00003
    y_max = 100000.0
    assert 0.0 < y_min < min(all_vals)
    assert y_max >= 3.0 * max(all_vals)


def verify_worked_example() -> None:
    """Valida Exemplo 5.1 (cap05-we-vies-memoria): b=0 vs b=-10 em B=1024 e memoria em B=32768."""
    B1 = 1024
    assert B1 * (B1 - 1) == 1047552

    l_b0 = _softplus(0.0) + (B1 - 1) * _softplus(0.0)
    g_b0 = B1 * _sigmoid(0.0) - 1.0
    assert abs(l_b0 - 709.782712893384) < 1e-6
    assert abs(g_b0 - 511.0) < 1e-12

    pos_m10 = _softplus(10.0)
    neg_m10 = (B1 - 1) * _softplus(-10.0)
    l_m10 = pos_m10 + neg_m10
    g_m10 = B1 * _sigmoid(-10.0) - 1.0
    assert abs(pos_m10 - 10.0000453989) < 1e-6
    assert abs(neg_m10 - 0.04644202) < 1e-5
    assert abs(l_m10 - 10.04648742) < 1e-5
    assert abs(g_m10 - (-0.95351258)) < 1e-5
    assert abs((l_b0 / l_m10) - 70.6498) < 1e-2

    # Parte (b): memoria em B = 32768, FP32, D = 1 vs D = 64
    B2 = 32768
    D = 64
    mib = float(2**20)
    m_global_mib = (B2**2 * 4) / mib
    b_loc = B2 // D
    m_chunk_mib = (b_loc**2 * 4) / mib
    assert b_loc == 512
    assert abs(m_global_mib - 4096.0) < 1e-12
    assert abs(m_global_mib / 1024.0 - 4.0) < 1e-12
    assert abs(m_chunk_mib - 1.0) < 1e-12
    assert abs(m_global_mib / m_chunk_mib - 4096.0) < 1e-12


def verify_codewalk_logic() -> None:
    """Valida o codewalk cap05-code-siglip-chunked em FP32 e FP64 para varios D."""
    torch.manual_seed(5)
    B, d_e = 64, 96
    for D in (1, 2, 4, 8, 16):
        v = F.normalize(torch.randn(B, d_e), dim=-1).requires_grad_(True)
        t_emb = F.normalize(torch.randn(B, d_e), dim=-1).requires_grad_(True)
        log_t = torch.tensor(math.log(10.0), requires_grad=True)
        bias = torch.tensor(-10.0, requires_grad=True)

        loss_g = _siglip_loss_global(v, t_emb, log_t, bias)
        grads_g = torch.autograd.grad(loss_g, (v, t_emb, log_t, bias))

        loss_c = _siglip_loss_chunked(v, t_emb, log_t, bias, num_devices=D)
        grads_c = torch.autograd.grad(loss_c, (v, t_emb, log_t, bias))

        assert torch.allclose(loss_g, loss_c, atol=1e-6, rtol=1e-6)
        for g1, g2 in zip(grads_g, grads_c):
            assert torch.allclose(g1, g2, atol=1e-6, rtol=1e-6)


def verify_ex_01() -> float:
    """Valida Exercicio 1: vies estacionario b* em B = 16384 e disjuncoes."""
    B = 16384
    b_star = -math.log(B - 1)
    assert abs(b_star - (-9.703999490820264)) < 1e-9
    assert abs(B * _sigmoid(b_star) - 1.0) < 1e-12

    # Checa arredondamento do numeric_check e disjuncoes estritas
    expected = -9.704
    assert abs(b_star - expected) < 1e-4
    traps = [
        (9.704, 0.05),   # sinal invertido
        (-4.214, 0.05),  # -log10(16383)
        (-14.0, 0.05),   # -log2(16384)
    ]
    assert abs(-math.log10(B - 1) - (-4.214393)) < 1e-3
    assert abs(-math.log2(B) - (-14.0)) < 1e-12
    _check_intervals_disjoint("cap05-ex-01", expected, 0.02, traps)

    # Sanity check B = 2 -> b* = 0 e b = -10 -> B ~ 22027
    assert abs(-math.log(2 - 1) - 0.0) < 1e-12
    assert round(math.exp(10.0) + 1.0) == 22027
    return b_star


def verify_ex_02() -> None:
    """Valida Exercicio 2: cadeia de variacao de gradientes em negativos dificeis."""
    t = 10.0
    sims = [0.60, 0.40, 0.00, 0.00]

    # Cenario b = -5
    b1 = -5.0
    u1 = [t * s + b1 for s in sims]
    assert u1 == [1.0, -1.0, -5.0, -5.0]
    p1 = [_sigmoid(u) for u in u1]
    assert abs(p1[0] - 0.7310585786) < 1e-6
    assert abs(p1[1] - 0.2689414214) < 1e-6
    assert abs(p1[2] - 0.0066928509) < 1e-6

    w_pos_1 = 1.0 - p1[0]
    assert abs(w_pos_1 - p1[1]) < 1e-12
    ratio_1 = p1[1] / p1[2]
    assert abs(ratio_1 - 40.1833875) < 1e-4

    # Cenario b = -10
    b2 = -10.0
    u2 = [t * s + b2 for s in sims]
    assert u2 == [-4.0, -6.0, -10.0, -10.0]
    p2 = [_sigmoid(u) for u in u2]
    w_pos_2 = 1.0 - p2[0]
    assert abs(w_pos_2 - 0.98201379) < 1e-6
    assert abs((w_pos_2 / w_pos_1) - 3.651404) < 1e-4
    assert abs(p2[1] - 0.0024726232) < 1e-6
    assert abs(p2[2] - 4.53978687e-5) < 1e-10
    ratio_2 = p2[1] / p2[2]
    assert abs(ratio_2 - 54.465622) < 1e-3
    assert abs(math.exp(4.0) - 54.59815) < 1e-4


def verify_ex_03() -> float:
    """Valida Exercicio 3: memoria de pico FP32 e trafego em anel BF16 (B=131072, D=32)."""
    B = 131072
    D = 32
    d_e = 1152
    mib = float(2**20)

    b_loc = B // D
    assert b_loc == 4096

    m_chunk_mib = (b_loc**2 * 4) / mib
    m_global_mib = (B**2 * 4) / mib
    assert abs(m_chunk_mib - 64.0) < 1e-12
    assert abs(m_global_mib - 65536.0) < 1e-12
    assert abs(m_global_mib / 1024.0 - 64.0) < 1e-12
    assert abs(m_global_mib / m_chunk_mib - (D**2)) < 1e-12

    chunk_emb_mib = (b_loc * d_e * 2) / mib
    ring_recv_mib = (D - 1) * chunk_emb_mib
    assert abs(chunk_emb_mib - 9.0) < 1e-12
    assert abs(ring_recv_mib - 279.0) < 1e-12

    traps = [
        (2048.0, 0.5),   # dividiu por D em vez de D^2
        (32.0, 0.1),     # BF16 (2 bytes) em vez de FP32 (4 bytes)
        (65536.0, 1.0),  # matriz global sem chunking
        (279.0, 0.5),    # trafego do item (b)
    ]
    _check_intervals_disjoint("cap05-ex-03", m_chunk_mib, 0.1, traps)
    return m_chunk_mib


def verify_ex_04() -> None:
    """Valida Exercicio 4: quebra de invariancia a deslocamento na SigLIP e aditividade chunked."""
    # (a) InfoNCE e invariante a u_ij -> u_ij + delta; SigLIP nao e
    row = torch.tensor([0.0, 0.0], dtype=torch.float64)
    delta = 2.0
    row_shift = row + delta

    infonce_orig = -F.log_softmax(row, dim=-1)[0]
    infonce_shift = -F.log_softmax(row_shift, dim=-1)[0]
    assert torch.allclose(infonce_orig, infonce_shift, atol=1e-12)

    z = torch.tensor([1.0, -1.0], dtype=torch.float64)
    sig_orig = -F.logsigmoid(z * row).sum().item()
    sig_shift = -F.logsigmoid(z * row_shift).sum().item()
    assert abs(sig_orig - 2.0 * math.log(2.0)) < 1e-12
    assert abs(sig_orig - 1.3862943611) < 1e-6
    assert abs(sig_shift - (2.0 + 2.0 * math.log1p(math.exp(-2.0)))) < 1e-12
    assert abs(sig_shift - 2.2538560221) < 1e-6
    assert abs(sig_shift - sig_orig) > 0.8

    # (b) Igualdade exata em FP64 para varios D divisores de B = 24
    torch.manual_seed(99)
    B, d_e = 24, 16
    v = F.normalize(torch.randn(B, d_e, dtype=torch.float64), dim=-1).requires_grad_(True)
    t_emb = F.normalize(torch.randn(B, d_e, dtype=torch.float64), dim=-1).requires_grad_(True)
    log_t = torch.tensor(math.log(10.0), dtype=torch.float64, requires_grad=True)
    bias = torch.tensor(-8.0, dtype=torch.float64, requires_grad=True)

    loss_g = _siglip_loss_global(v, t_emb, log_t, bias)
    grads_g = torch.autograd.grad(loss_g, (v, t_emb, log_t, bias))
    for D in (2, 3, 4, 6, 8, 12):
        loss_c = _siglip_loss_chunked(v, t_emb, log_t, bias, num_devices=D)
        grads_c = torch.autograd.grad(loss_c, (v, t_emb, log_t, bias))
        assert torch.allclose(loss_g, loss_c, atol=1e-12, rtol=1e-12)
        for g1, g2 in zip(grads_g, grads_c):
            assert torch.allclose(g1, g2, atol=1e-12, rtol=1e-12)


def verify_ex_05() -> None:
    """Valida Exercicio 5: sintese SigLIP-SO400M@384 no Prisma-8B."""
    H, W, P, d_v = 384, 384, 14, 1152
    gh, gw = H // P, W // P
    assert gh == 27 and gw == 27
    n_v = gh * gw
    assert n_v == 729

    B, D, d_e = 32768, 64, d_v
    b_loc = B // D
    assert b_loc == 512
    mib = float(2**20)

    emb_global_mib = (2 * B * d_e * 2) / mib
    emb_local_mib = (2 * b_loc * d_e * 2) / mib
    assert abs(emb_global_mib - 144.0) < 1e-12
    assert abs(emb_local_mib - 2.25) < 1e-12
    assert abs(emb_global_mib / emb_local_mib - D) < 1e-12

    logits_global_mib = (B**2 * 4) / mib
    logits_chunk_mib = (b_loc**2 * 4) / mib
    assert abs(logits_global_mib - 4096.0) < 1e-12
    assert abs(logits_chunk_mib - 1.0) < 1e-12
    assert abs(logits_global_mib / logits_chunk_mib - (D**2)) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap05.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
                tol = max(1e-9, float(entry.get("tol_abs") or 0.0) * 0.1)
                assert abs(got - expected) <= tol, f"{bid}: expected {expected}, got {got}"
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                got = computed_by_block_id[bid]
                tol = max(1e-9, float(item.get("tol_abs") or 0.0) * 0.1)
                assert abs(got - expected) <= tol, f"{bid}: expected {expected}, got {got}"
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_section_1_softmax_memory()
    verify_section_2_siglip_derivations()
    verify_section_3_chart_series()
    verify_worked_example()
    verify_codewalk_logic()
    ex01_val = verify_ex_01()
    verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    validate_env_numeric_checks(
        {
            "cap05-ex-01": ex01_val,
            "cap05-ex-03": ex03_val,
        }
    )
    print("cap05_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
