from __future__ import annotations

import json
import math
import os
import numpy as np
from scipy.optimize import minimize_scalar

# Coeficientes publicados na Abordagem 3 de Hoffmann et al. (2022)
E_CH = 1.69
A_CH = 406.4
B_CH = 410.7
ALPHA_CH = 0.34
BETA_CH = 0.28

MIB = 1024 ** 2
GIB = 1024 ** 3
TIB = 1024 ** 4


def count_lumen_params(
    L: int, d: int, h: int, n_kv: int, d_ff: int, V: int
) -> dict[str, int]:
    d_k = d // h
    emb = V * d
    gqa = 2 * d * d + 2 * d * (n_kv * d_k)
    ffn = 3 * d * d_ff
    norm_block = 2 * d
    n_lin_block = gqa + ffn
    block = n_lin_block + norm_block
    non_emb = L * block + d
    return {
        "emb": emb,
        "gqa": gqa,
        "ffn": ffn,
        "n_lin_block": n_lin_block,
        "norm_block": norm_block,
        "block": block,
        "non_emb": non_emb,
        "tied": emb + non_emb,
        "untied": 2 * emb + non_emb,
    }


def chinchilla_loss(N: float, D: float) -> float:
    return E_CH + A_CH / (N ** ALPHA_CH) + B_CH / (D ** BETA_CH)


def chinchilla_opt(C: float) -> tuple[float, float, float, float, float, float]:
    a = BETA_CH / (ALPHA_CH + BETA_CH)
    b = ALPHA_CH / (ALPHA_CH + BETA_CH)
    G = ((ALPHA_CH * A_CH) / (BETA_CH * B_CH)) ** (1.0 / (ALPHA_CH + BETA_CH))
    N_opt = G * ((C / 6.0) ** a)
    D_opt = (1.0 / G) * ((C / 6.0) ** b)
    L_opt = chinchilla_loss(N_opt, D_opt)
    return N_opt, D_opt, L_opt, a, b, G


def verify_section_1_flops_and_attention() -> None:
    """Valida Eq. (9.1), impacto de W_U, Eq. (9.2) e pontos de cruzamento T*."""
    nano = count_lumen_params(L=4, d=128, h=4, n_kv=2, d_ff=384, V=512)
    m7b = count_lumen_params(L=32, d=4096, h=32, n_kv=8, d_ff=11008, V=32768)
    m70b = count_lumen_params(L=80, d=8192, h=64, n_kv=8, d_ff=28672, V=32768)

    # Impacto relativo de W_U sobre N_nao_emb
    assert abs((nano["emb"] / nano["non_emb"]) * 100.0 - 8.321144) < 1e-3
    assert abs((m7b["emb"] / m7b["non_emb"]) * 100.0 - 2.366753) < 1e-3
    assert abs((m70b["emb"] / m70b["non_emb"]) * 100.0 - 0.392149) < 1e-3

    # Lumen-7B: N_lin_block = 177_209_344, T*_dense = 21_632, T*_causal = 43_264
    assert m7b["n_lin_block"] == 177_209_344
    t_dense_7b = m7b["n_lin_block"] / (2 * 4096)
    t_causal_7b = m7b["n_lin_block"] / 4096
    assert abs(t_dense_7b - 21632.0) < 1e-12
    assert abs(t_causal_7b - 43264.0) < 1e-12

    # Fracao de FLOPs da atencao em T_max = 8192 no Lumen-7B
    f_lin_7b = 6 * m7b["n_lin_block"]
    f_attn_dense_7b = 12 * 4096 * 8192
    f_attn_causal_7b = 6 * 4096 * 8192
    assert abs(f_attn_dense_7b / (f_lin_7b + f_attn_dense_7b) * 100.0 - 27.4678) < 1e-3
    assert abs(f_attn_causal_7b / (f_lin_7b + f_attn_causal_7b) * 100.0 - 15.9204) < 1e-3

    # Lumen-70B: T*_dense = 52_224, T*_causal = 104_448
    t_dense_70b = m70b["n_lin_block"] / (2 * 8192)
    t_causal_70b = m70b["n_lin_block"] / 8192
    assert abs(t_dense_70b - 52224.0) < 1e-12
    assert abs(t_causal_70b - 104448.0) < 1e-12


def verify_checkpoint_crossover() -> float:
    """Valida cap09-chk-cruzamento-flops e todas as suas armadilhas."""
    nano = count_lumen_params(L=4, d=128, h=4, n_kv=2, d_ff=384, V=512)
    assert nano["n_lin_block"] == 196_608
    expected = nano["n_lin_block"] / (2 * 128)
    assert abs(expected - 768.0) < 1e-12

    # Em T_max = 256, atencao densa = 25% exatos do bloco
    f_lin = 6 * nano["n_lin_block"]
    f_attn = 12 * 128 * 256
    assert abs(f_attn / (f_lin + f_attn) - 0.25) < 1e-12

    # Traps:
    trap_causal = nano["n_lin_block"] / 128  # 1536
    trap_half = expected / 2.0               # 384
    trap_with_norm = nano["block"] / (2 * 128)  # 769
    assert abs(trap_causal - 1536.0) < 1e-12
    assert abs(trap_half - 384.0) < 1e-12
    assert abs(trap_with_norm - 769.0) < 1e-12
    return float(expected)


def verify_section_2_memory_and_table() -> None:
    """Valida Eq. (9.3) e Tabela cap09-tab-lumen-orcamento."""
    nano = count_lumen_params(L=4, d=128, h=4, n_kv=2, d_ff=384, V=512)
    m7b = count_lumen_params(L=32, d=4096, h=32, n_kv=8, d_ff=11008, V=32768)
    m70b = count_lumen_params(L=80, d=8192, h=64, n_kv=8, d_ff=28672, V=32768)

    # Diferenca GiB vs GB: 7.374%
    assert abs((GIB / 1e9 - 1.0) * 100.0 - 7.3741824) < 1e-4

    # Lumen-Nano (tied = 853_120)
    psi_nano = nano["tied"]
    assert psi_nano == 853_120
    assert abs((2 * psi_nano) / MIB - 1.627197) < 1e-3
    assert abs((12 * psi_nano) / MIB - 9.763184) < 1e-3
    assert abs((16 * psi_nano) / MIB - 13.017578) < 1e-3

    # Lumen-7B (untied = 5_939_400_704)
    psi_7b = m7b["untied"]
    assert psi_7b == 5_939_400_704
    assert abs((2 * psi_7b) / GIB - 11.0630) < 1e-3
    assert abs((12 * psi_7b) / GIB - 66.3780) < 1e-3
    assert abs((16 * psi_7b) / GIB - 88.5040) < 1e-3
    assert abs((16 * psi_7b) / 1e9 - 95.0304) < 1e-3
    assert (16 * psi_7b) / GIB > 80.0

    # Lumen-70B (untied = 68_989_231_104)
    psi_70b = m70b["untied"]
    assert psi_70b == 68_989_231_104
    assert abs((2 * psi_70b) / GIB - 128.5025) < 1e-3
    assert abs((12 * psi_70b) / GIB - 771.0147) < 1e-3
    assert abs((16 * psi_70b) / GIB - 1028.0197) < 1e-3
    assert abs((16 * psi_70b) / TIB - 1.003925) < 1e-3
    assert math.ceil(((16 * psi_70b) / GIB) / 80.0) == 13


def verify_section_3_scaling_chart_and_lab() -> None:
    """Valida Teorema 9.1 (Lagrange vs otimizacao numerica), grafico e resumo do lab."""
    # Teto de capacidade do Lumen-7B (D -> inf)
    l_min_7b = E_CH + A_CH / (5_670_965_248 ** ALPHA_CH)
    assert abs(l_min_7b - 1.886205) < 1e-4

    # Conferencia da solucao de Lagrange contra minimizacao numerica direta em 1D
    for exp in [19, 21, 22, 23]:
        C = 10.0 ** exp
        N_opt, D_opt, L_opt, a, b, G = chinchilla_opt(C)
        assert abs(a + b - 1.0) < 1e-12
        assert abs(a - 0.4516129) < 1e-6
        assert abs(b - 0.5483871) < 1e-6
        assert abs(G - 1.344711) < 1e-5
        assert abs(6.0 * N_opt * D_opt - C) / C < 1e-12

        res = minimize_scalar(
            lambda log_n: chinchilla_loss(math.exp(log_n), C / (6.0 * math.exp(log_n))),
            bounds=(math.log(1e6), math.log(1e13)),
            method="bounded",
        )
        assert res.success
        assert abs(math.exp(res.x) - N_opt) / N_opt < 1e-5
        assert abs(res.fun - L_opt) < 1e-9

    # Chinchilla (70B, 1.4T) vs Gopher (280B, 300B) e otimo da Abordagem 3 em C=5.76e23
    N_c, D_c, L_c, _, _, _ = chinchilla_opt(5.76e23)
    assert abs(N_c / 1e9 - 32.190) < 1e-2
    assert abs(D_c / 1e12 - 2.982) < 1e-2
    assert abs(L_c - 1.9307) < 1e-3
    L_chin = chinchilla_loss(70e9, 1.4e12)
    L_gopher = chinchilla_loss(280e9, 300e9)
    assert abs(L_chin - 1.9366) < 1e-3
    assert abs(L_chin - L_c - 0.0059) < 5e-4
    assert abs(L_gopher - 1.9933) < 1e-3

    # Conferencia ponto a ponto dos 27 valores de cap09-chart-chinchilla
    Ns_chart = [3e7, 1e8, 3e8, 1e9, 3e9, 1e10, 3e10, 1e11, 3e11]
    expected_chart = {
        1e19: [1.5688, 1.3385, 1.3004, 1.4290, 1.7058, 2.2102, 2.8975, 3.9770, 5.3598],
        1e21: [1.2770, 0.9298, 0.7444, 0.6500, 0.6463, 0.7260, 0.8787, 1.1489, 1.5131],
        1e23: [1.1966, 0.8172, 0.5912, 0.4355, 0.3545, 0.3172, 0.3227, 0.3700, 0.4536],
    }
    for C, series in expected_chart.items():
        for N, val in zip(Ns_chart, series):
            calc = chinchilla_loss(N, C / (6.0 * N)) - E_CH
            assert calc > 0.0
            assert abs(calc - val) < 1e-4, f"C={C}, N={N}: calc={calc}, yaml={val}"

    # Conferencia do fallback_summary do lab cap09-lab-scaling (C=1e23, D/N=20 vs D/N=2)
    C_lab = 1e23
    N_r20 = math.sqrt(C_lab / (6.0 * 20.0))
    N_r2 = math.sqrt(C_lab / (6.0 * 2.0))
    assert abs(N_r2 / N_r20 - math.sqrt(10.0)) < 1e-12
    assert abs(N_r20 / 1e9 - 28.8675) < 1e-3
    assert abs(N_r2 / 1e9 - 91.2871) < 1e-3
    assert abs((16.0 * N_r20) / GIB - 430.156) < 0.1
    assert abs((16.0 * N_r2) / GIB - 1360.273) < 0.1
    assert chinchilla_loss(N_r2, 2.0 * N_r2) > chinchilla_loss(N_r20, 20.0 * N_r20)


def verify_section_4_overtraining() -> None:
    """Valida o exemplo de overtraining do Lumen-7B frente ao otimo de C = 1e23."""
    C0 = 1e23
    N2, D2, L0, _, _, _ = chinchilla_opt(C0)
    assert abs(N2 / 1e9 - 14.5983) < 1e-3
    assert abs(D2 / 1e12 - 1.1417) < 1e-3
    assert abs(L0 - 2.00501) < 1e-4

    N1 = 5_670_965_248.0
    rem = (L0 - E_CH) - A_CH / (N1 ** ALPHA_CH)
    D1 = (B_CH / rem) ** (1.0 / BETA_CH)
    assert abs(chinchilla_loss(N1, D1) - L0) < 1e-12
    assert abs(D1 / 1e12 - 4.3469) < 1e-3
    assert abs(D1 / N1 - 766.52) < 0.1
    assert abs((6.0 * N1 * D1) / C0 - 1.4790) < 1e-3
    assert abs(N2 / N1 - 2.5742) < 1e-3

    D_inf_star = 3.0 * (N1 * D1 - N2 * D2) / (N2 - N1)
    assert abs(D_inf_star / 1e12 - 2.6830) < 1e-3
    # Empate exato de custo total em D_inf_star
    assert abs((6.0 * N1 * D1 + 2.0 * N1 * D_inf_star) - (6.0 * N2 * D2 + 2.0 * N2 * D_inf_star)) < 1e6


def verify_worked_example() -> None:
    """Valida Exemplo 9.1 (cap09-we-planejamento-1e22)."""
    C = 1e22
    N_opt, D_opt, L_opt, a, b, G = chinchilla_opt(C)
    assert abs(a - 0.451613) < 1e-5
    assert abs(b - 0.548387) < 1e-5
    assert abs(G - 1.344711) < 1e-5
    assert abs(N_opt / 1e9 - 5.160472) < 1e-4
    assert abs(D_opt / 1e9 - 322.9678) < 1e-3
    assert abs(D_opt / N_opt - 62.585) < 1e-2

    term_n = A_CH / (N_opt ** ALPHA_CH)
    term_d = B_CH / (D_opt ** BETA_CH)
    assert abs(term_n - 0.20260) < 1e-4
    assert abs(term_d - 0.24601) < 1e-4
    assert abs(L_opt - 2.13861) < 1e-4
    assert abs(math.exp(L_opt) - 8.4874) < 1e-3

    mem_bytes = 16.0 * N_opt
    mem_gib = mem_bytes / GIB
    assert abs(mem_bytes / 1e9 - 82.5676) < 1e-3
    assert abs(mem_gib - 76.897) < 1e-2
    assert abs(80.0 - mem_gib - 3.103) < 1e-2

    eff_flops_s = 256 * 989e12 * 0.40
    assert abs(eff_flops_s / 1e15 - 101.2736) < 1e-4
    secs = C / eff_flops_s
    hours = secs / 3600.0
    days = secs / 86400.0
    assert abs(secs - 98742.416) < 1e-2
    assert abs(hours - 27.4284) < 1e-3
    assert abs(days - 1.14285) < 1e-3


def verify_codewalk() -> None:
    """Executa e verifica o mesmo algoritmo do codewalk cap09-code-calculadora-escala."""
    def block_flops_per_token(
        d: int, h: int, n_kv: int, d_ff: int, T: int, causal_opt: bool = False
    ) -> tuple[int, int, float]:
        d_k = d // h
        n_lin = (2 * d * d + 2 * d * (n_kv * d_k)) + 3 * d * d_ff
        flops_lin = 6 * n_lin
        flops_attn = (6 if causal_opt else 12) * d * T
        t_cross = n_lin / (d if causal_opt else 2 * d)
        return flops_lin, flops_attn, t_cross

    def static_training_memory_gib(psi: int, grad_fp32: bool = False) -> float:
        bytes_per_param = 18 if grad_fp32 else 16
        return (bytes_per_param * psi) / GIB

    f_lin, f_attn, t_star = block_flops_per_token(4096, 32, 8, 11008, 8192)
    attn_share = f_attn / (f_lin + f_attn)
    mem_7b_gib = static_training_memory_gib(5_939_400_704)
    N_opt, D_opt, L_opt, _, _, _ = chinchilla_opt(1e22)
    rho = 2.0
    L_rho = chinchilla_loss(rho * N_opt, D_opt / rho)
    ratio_excess = (L_rho - E_CH) / (L_opt - E_CH)

    assert abs(t_star - 21632.0) < 1e-9
    assert abs(attn_share - 0.27467811) < 1e-6
    assert abs(mem_7b_gib - 88.503967) < 1e-5
    assert abs(N_opt / 1e9 - 5.160472) < 1e-4
    assert abs(ratio_excess - 1.022642) < 1e-5


def verify_ex_01() -> float:
    """Ex. 1 (warmup): 6ND e horas em 64 GPUs a 1000 TFLOP/s com MFU=50% para Lumen-7B em 20N."""
    N = 5_670_965_248
    D = 20 * N
    assert D == 113_419_304_960
    C = 6 * N * D
    assert abs(C - 3.85918159e21) / C < 1e-7
    eff = 64 * 1000e12 * 0.50
    secs = C / eff
    hours = secs / 3600.0
    assert abs(secs - 120599.425665) < 1e-3
    assert abs(hours - 33.4998404625) < 1e-9

    # Traps
    assert abs((C / (64 * 1000e12)) / 3600.0 - 16.7499202313) < 1e-8
    assert abs(((2 * N * D) / eff) / 3600.0 - 11.1666134875) < 1e-8
    N_untied = 5_939_400_704
    assert abs(((6 * N_untied * 20 * N_untied) / eff) / 3600.0 - 36.7463340861) < 1e-8
    assert abs((hours / 24.0) - 1.3958266859) < 1e-8
    return hours


def verify_ex_02() -> float:
    """Ex. 2 (fading): Memoria 16*Psi vs 18*Psi e minimo de GPUs para Lumen-70B."""
    psi = 68_989_231_104
    one_psi_gib = psi / GIB
    assert abs(one_psi_gib - 64.25123) < 1e-4
    m16 = 16.0 * one_psi_gib
    m18 = 18.0 * one_psi_gib
    assert abs(m16 - 1028.0197) < 1e-3
    assert abs(m18 - 1156.5221) < 1e-3
    gpus = math.ceil(m18 / 60.0)
    assert gpus == 20
    assert 19 * 60.0 < m18 < 20 * 60.0
    assert abs(20 * 60.0 - m18 - 43.4779) < 1e-3

    # Traps
    assert math.ceil(m18 / 80.0) == 15
    assert math.ceil(m16 / 60.0) == 18
    assert math.ceil(m16 / 80.0) == 13
    assert math.floor(m18 / 60.0) == 19
    return float(gpus)


def verify_ex_03() -> float:
    """Ex. 3 (variation_chain): N_lin_bloco = 10.5 d^2, T*_denso = 5.25 d, d = 4096."""
    d = 4096
    n_gqa = 2 * d * d + 2 * d * (d // 4)
    n_ffn = int(round(3 * d * (8.0 / 3.0) * d))
    n_lin = n_gqa + n_ffn
    assert n_gqa == int(2.5 * d * d)
    assert n_ffn == 8 * d * d
    assert n_lin == int(10.5 * d * d) == 176_160_768
    t_dense = n_lin / (2 * d)
    t_causal = n_lin / d
    assert abs(t_dense - 21504.0) < 1e-12
    assert abs(t_causal - 43008.0) < 1e-12
    assert 21632 - int(t_dense) == 128

    # Traps
    assert abs(t_causal - 43008.0) < 1e-12
    assert abs((12 * d * d) / (2 * d) - 24576.0) < 1e-12
    return float(t_dense)


def verify_ex_04() -> None:
    """Ex. 4 (claim_eval): Razao universal da bacia iso-FLOP R(rho) = a*rho^(-alpha) + b*rho^(beta)."""
    a = BETA_CH / (ALPHA_CH + BETA_CH)
    b = ALPHA_CH / (ALPHA_CH + BETA_CH)

    def R(rho: float) -> float:
        return a * (rho ** (-ALPHA_CH)) + b * (rho ** BETA_CH)

    assert abs(R(1.0) - 1.0) < 1e-12
    assert abs(R(2.0) - 1.022642) < 1e-5
    assert abs(R(0.5) - 1.023279) < 1e-5
    assert abs(R(10.0) - 1.251357) < 1e-5
    assert R(2.0) != R(0.5)

    # Independencia de C, A, B e desigualdade AM-GM (>= 1 para todo rho > 0)
    rng = np.random.default_rng(2026)
    for C in [1e19, 1e21, 1e24]:
        N_opt, D_opt, L_opt, _, _, _ = chinchilla_opt(C)
        for rho in rng.uniform(0.1, 12.0, size=25):
            r_num = (chinchilla_loss(rho * N_opt, D_opt / rho) - E_CH) / (L_opt - E_CH)
            assert abs(r_num - R(float(rho))) < 1e-12
            assert r_num >= 1.0 - 1e-12

    # Curvatura em delta = ln(rho) = 0 e igual a alpha*beta
    delta = 1e-4
    second_deriv = (R(math.exp(delta)) - 2.0 * R(1.0) + R(math.exp(-delta))) / (delta ** 2)
    assert abs(second_deriv - (ALPHA_CH * BETA_CH)) < 1e-5


def verify_ex_05() -> float:
    """Ex. 5 (interleaved cap01+cap07+cap08+cap09): Overtraining e break-even no Lumen-7B."""
    C0 = 5e22
    N_opt, D_opt, L0, _, _, _ = chinchilla_opt(C0)
    ppl0 = math.exp(L0)
    assert abs(N_opt / 1e9 - 10.6746) < 1e-3
    assert abs(D_opt / 1e9 - 780.67) < 0.05
    assert abs(L0 - 2.04039) < 1e-4
    assert abs(ppl0 - 7.6936) < 1e-3

    N7 = 5_670_965_248.0
    term_cap_7b = A_CH / (N7 ** ALPHA_CH)
    assert abs(term_cap_7b - 0.19621) < 1e-4
    rem = (L0 - E_CH) - term_cap_7b
    assert abs(rem - 0.15418) < 1e-4
    D_over = (B_CH / rem) ** (1.0 / BETA_CH)
    assert abs(chinchilla_loss(N7, D_over) - L0) < 1e-12
    assert abs(D_over / 1e12 - 1.71358) < 1e-4
    assert abs(D_over / N7 - 302.167) < 0.05

    C_over = 6.0 * N7 * D_over
    inc_pct = (C_over / C0 - 1.0) * 100.0
    assert abs(C_over / 1e22 - 5.8306) < 1e-3
    assert abs(inc_pct - 16.612) < 0.05

    D_inf_T = (3.0 * (N7 * D_over - N_opt * D_opt) / (N_opt - N7)) / 1e12
    assert abs(D_inf_T - 0.8299776042) < 1e-9

    # Sanity check: empate exato em 6.772e22 FLOPs
    D_inf = D_inf_T * 1e12
    tot_opt = C0 + 2.0 * N_opt * D_inf
    tot_7b = C_over + 2.0 * N7 * D_inf
    assert abs(tot_opt - tot_7b) / tot_opt < 1e-12
    assert abs(tot_opt / 1e22 - 6.7719) < 1e-3

    # Traps
    assert abs(D_inf_T / 3.0 - 0.2766592014) < 1e-8
    assert abs(D_inf_T * 2.0 - 1.6599552085) < 1e-8
    assert abs(D_over / 1e12 - 1.7135790737) < 1e-8
    return D_inf_T


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap09.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_section_1_flops_and_attention()
    chk_cross = verify_checkpoint_crossover()
    verify_section_2_memory_and_table()
    verify_section_3_scaling_chart_and_lab()
    verify_section_4_overtraining()
    verify_worked_example()
    verify_codewalk()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    ex03 = verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()

    validate_env_numeric_checks({
        "cap09-chk-cruzamento-flops": chk_cross,
        "cap09-ex-01": ex01,
        "cap09-ex-02": ex02,
        "cap09-ex-03": ex03,
        "cap09-ex-05": ex05,
    })
    print("cap09_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
