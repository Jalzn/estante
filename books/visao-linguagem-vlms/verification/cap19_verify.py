from __future__ import annotations

import json
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


# Constantes congeladas do Prisma-8B (cap00)
L_LLM = 32
D_LLM = 4096
N_KV = 8
D_K = 128
BYTES_BF16 = 2
KV_BYTES_PER_TOKEN = 2 * L_LLM * N_KV * D_K * BYTES_BF16  # 131_072 B = 128 KiB
KV_KIB_PER_TOKEN = KV_BYTES_PER_TOKEN // 1024


def _check_intervals_disjoint(
    label: str,
    expected: float,
    tol_exp: float,
    traps: list[tuple[float, float]],
) -> None:
    """Garante disjuncao estrita entre [expected +- tol] e todos os traps."""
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


class VectorQuantizerST(nn.Module):
    def __init__(self, num_codes: int = 64, dim: int = 32, beta: float = 0.25) -> None:
        super().__init__()
        self.beta = beta
        self.codebook = nn.Embedding(num_codes, dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / num_codes, 1.0 / num_codes)

    def forward(
        self, z_e: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = z_e.reshape(-1, z_e.shape[-1])
        dist = torch.cdist(flat, self.codebook.weight).pow(2)
        indices = dist.argmin(dim=-1).view(z_e.shape[:-1])
        z_q = self.codebook(indices)
        loss_cb = F.mse_loss(z_q, z_e.detach())
        loss_commit = F.mse_loss(z_e, z_q.detach())
        z_q_st = z_e + (z_q - z_e).detach()
        return z_q_st, loss_cb + self.beta * loss_commit, indices


def build_transfusion_mask(t_tot: int, v0: int, n_img: int) -> torch.Tensor:
    mask = torch.full((t_tot, t_tot), float("-inf"))
    mask = torch.triu(mask, diagonal=1)
    mask[v0 : v0 + n_img, v0 : v0 + n_img] = 0.0
    return mask


class MiniTransfusion(nn.Module):
    def __init__(self, vocab: int = 128, d_z: int = 16, d: int = 64) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d)
        self.img_in = nn.Linear(d_z, d)
        self.time_mlp = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.vel_head = nn.Linear(d, d_z)

    def forward_step(
        self, txt: torch.Tensor, x1: torch.Tensor, lam: float = 5.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n_txt, n_img = txt.size(0), txt.size(1), x1.size(1)
        x0 = torch.randn_like(x1)
        t = torch.rand(b, 1, 1, device=x1.device)
        x_t, u_t = (1.0 - t) * x0 + t * x1, x1 - x0
        h_img = self.img_in(x_t) + self.time_mlp(t)
        h = torch.cat([self.tok_emb(txt), h_img], dim=1)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        mask = build_transfusion_mask(n_txt + n_img, n_txt, n_img).to(h.device)
        out = h + self.proj(F.scaled_dot_product_attention(q, k, v, attn_mask=mask))
        logits = self.lm_head(out[:, : n_txt - 1])
        loss_lm = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), txt[:, 1:].reshape(-1)
        )
        v_pred = self.vel_head(out[:, n_txt:])
        loss_fm = F.mse_loss(v_pred, u_t)
        return loss_lm + lam * loss_fm, loss_lm, loss_fm


def verify_section_1_vqvae_and_fsq() -> None:
    """Valida Eq. (19.1), FSQ e vocabulario do Chameleon."""
    # Chameleon: 512x512, f=16, K_cb=8192, vocab total 65536
    H, W, f, k_cb = 512, 512, 16, 8192
    n_q = (H // f) * (W // f)
    bits_tok = int(math.log2(k_cb))
    assert n_q == 1024 and bits_tok == 13
    assert 57344 + k_cb == 65536

    # Extremo K_cb = 1 -> 0 bits
    assert n_q * math.log2(1) == 0.0

    # Exemplo FSQ: 5 canais com niveis [8, 6, 5, 5, 5] -> 6000 ou [8, 5, 5, 5] -> 1000
    levels = [8, 6, 5, 5, 5]
    prod = 1
    for lv in levels:
        prod *= lv
    assert prod == 6000

    # Proposicao STE: valor forward exato e jacobiano identidade
    z_e = torch.tensor([1.2, -0.7, 0.4], requires_grad=True)
    z_q = torch.tensor([1.0, -1.0, 0.5])
    z_q_st = z_e + (z_q - z_e).detach()
    assert torch.allclose(z_q_st, z_q, atol=1e-12)
    z_q_st.retain_grad()
    g_out = torch.tensor([2.5, -1.3, 0.8])
    (z_q_st * g_out).sum().backward()
    assert torch.allclose(z_e.grad, g_out, atol=1e-7)
    assert torch.allclose(z_e.grad, z_q_st.grad, atol=1e-7)


def verify_worked_example() -> None:
    """Valida Exemplo 19.1 (cap19-we-vq-flow): VQ-VAE Chameleon + Flow Matching + Euler."""
    # Parte (a): VQ-VAE 512x512 RGB (24 bpp), f=16, K_cb=8192
    H, W, f, k_cb = 512, 512, 16, 8192
    raw_bpp = 24
    pixels = H * W
    raw_bits = pixels * raw_bpp
    n_q = (H // f) * (W // f)
    bits_per_tok = int(math.log2(k_cb))
    r_img = n_q * bits_per_tok
    bpp = r_img / pixels
    ratio = raw_bits / r_img

    assert pixels == 262144
    assert raw_bits == 6291456
    assert raw_bits // 8 == 786432  # 768 KiB
    assert (raw_bits // 8) // 1024 == 768
    assert n_q == 1024
    assert bits_per_tok == 13
    assert r_img == 13312
    assert r_img // 8 == 1664
    assert math.isclose(bpp, 13.0 / 256.0, abs_tol=1e-12)
    assert math.isclose(bpp, 0.05078125, abs_tol=1e-12)
    assert math.isclose(ratio, 6144.0 / 13.0, abs_tol=1e-12)
    assert math.isclose(ratio, 472.6153846154, abs_tol=1e-6)

    # Parte (b): Flow Matching escalar x0=-1.0, x1=2.0, t=0.25, v_theta=2.4, dt=0.25
    x0, x1, t, v_pred, dt = -1.0, 2.0, 0.25, 2.4, 0.25
    x_t = (1.0 - t) * x0 + t * x1
    u_t = x1 - x0
    loss_fm = (v_pred - u_t) ** 2
    x_next = x_t + dt * v_pred
    x_exact_next = (1.0 - (t + dt)) * x0 + (t + dt) * x1
    err_next = x_next - x_exact_next

    assert math.isclose(x_t, -0.25, abs_tol=1e-12)
    assert math.isclose(u_t, 3.0, abs_tol=1e-12)
    assert math.isclose(loss_fm, 0.36, abs_tol=1e-12)
    assert math.isclose(x_next, 0.35, abs_tol=1e-12)
    assert math.isclose(x_exact_next, 0.50, abs_tol=1e-12)
    assert math.isclose(err_next, -0.15, abs_tol=1e-12)

    # Passo 4 (faded): L_unif com L_LM=1.80, lam=5; passo exato dt=0.75
    l_lm, lam = 1.80, 5.0
    l_unif = l_lm + lam * loss_fm
    x_oracle_1 = x_t + 0.75 * u_t
    assert math.isclose(l_unif, 3.60, abs_tol=1e-12)
    assert math.isclose(x_oracle_1, x1, abs_tol=1e-12)


def verify_codewalk_logic() -> None:
    """Audita o codewalk cap19-code-vq-transfusion: STE exato e passo Transfusion."""
    torch.manual_seed(19)
    vq = VectorQuantizerST(num_codes=64, dim=32, beta=0.25)
    z_e = torch.randn(2, 16, 32, requires_grad=True)
    z_q_st, loss_vq, idx = vq(z_e)
    z_q_st.retain_grad()
    loss_rec = (z_q_st.pow(2)).mean()
    loss_rec.backward()
    assert z_e.grad is not None and z_q_st.grad is not None
    assert torch.allclose(z_e.grad, z_q_st.grad, atol=1e-7)
    assert idx.shape == (2, 16)

    # Passo conjunto Transfusion (mesma sequencia RNG do codewalk)
    model = MiniTransfusion(vocab=128, d_z=16, d=64)
    loss_u, loss_lm, loss_fm = model.forward_step(
        torch.randint(0, 128, (2, 6)), torch.randn(2, 4, 16), lam=5.0
    )
    loss_u.backward()
    assert model.tok_emb.weight.grad is not None
    assert model.img_in.weight.grad is not None
    assert model.vel_head.weight.grad is not None
    assert model.lm_head.weight.grad is not None
    assert torch.isfinite(loss_u) and loss_u.item() > 0.0
    print(
        f"Codewalk check: L_unif={loss_u.item():.4f} "
        f"(LM={loss_lm.item():.4f}, FM={loss_fm.item():.4f})"
    )

    # Verificacoes adicionais fora da sequencia principal do codewalk
    vq.zero_grad()
    z_e2 = torch.randn(2, 16, 32, requires_grad=True)
    z_q_st2, loss_vq2, _ = vq(z_e2)
    (z_q_st2.pow(2).mean() + loss_vq2).backward()
    assert vq.codebook.weight.grad is not None
    assert vq.codebook.weight.grad.abs().sum().item() > 0.0

    mask = build_transfusion_mask(t_tot=10, v0=6, n_img=4)
    assert torch.isinf(mask[0, 1]) and torch.isinf(mask[5, 6])
    assert torch.all(mask[6:10, 6:10] == 0.0)
    assert torch.all(mask[6:10, 0:6] == 0.0)


def verify_ex_01() -> float:
    """Valida Exercicio 1 (cap19-ex-01): VQ-VAE 1024x1024, f=16, K_cb=16384."""
    H, W, f, k_cb = 1024, 1024, 16, 16384
    raw_bpp = 24
    pixels = H * W
    n_q = (H // f) * (W // f)
    bits_tok = int(math.log2(k_cb))
    r_img = n_q * bits_tok
    bpp = r_img / pixels
    ratio = raw_bpp / bpp

    assert pixels == 1048576
    assert n_q == 4096
    assert bits_tok == 14
    assert r_img == 57344
    assert math.isclose(bpp, 14.0 / 256.0, abs_tol=1e-12)
    assert math.isclose(bpp, 0.0546875, abs_tol=1e-12)
    assert math.isclose(ratio, 3072.0 / 7.0, abs_tol=1e-12)
    assert math.isclose(ratio, 438.8571428571, abs_tol=1e-6)

    # Traps
    trap_f1 = bits_tok / f                       # 0.875
    trap_k8192 = 13.0 / (f * f)                  # 0.05078125
    trap_per_channel = bits_tok / (3 * f * f)    # 0.0182291667
    trap_bytes_pp = bpp / 8.0                    # 0.0068359375

    _check_intervals_disjoint(
        "cap19-ex-01",
        expected=0.0546875,
        tol_exp=0.0005,
        traps=[
            (trap_f1, 0.005),
            (trap_k8192, 0.0005),
            (trap_per_channel, 0.0005),
            (trap_bytes_pp, 0.0005),
        ],
    )
    return bpp


def verify_ex_02() -> float:
    """Valida Exercicio 2 (cap19-ex-02): Flow Matching 2D, passo de Euler e perda Transfusion."""
    x1 = [3.0, -1.0]
    x0 = [-1.0, 3.0]
    t = 0.4
    dt = 0.6
    v_pred = [3.5, -3.0]
    l_lm = 2.15
    lam = 5.0

    x_t = [(1.0 - t) * a + t * b for a, b in zip(x0, x1)]
    u_t = [b - a for a, b in zip(x0, x1)]
    diff = [vp - ut for vp, ut in zip(v_pred, u_t)]
    loss_fm = sum(d * d for d in diff)
    l_unif = l_lm + lam * loss_fm
    x_euler = [xt + dt * vp for xt, vp in zip(x_t, v_pred)]
    err_euler = [xe - x1i for xe, x1i in zip(x_euler, x1)]

    assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(x_t, [0.6, 1.4]))
    assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(u_t, [4.0, -4.0]))
    assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(diff, [-0.5, 1.0]))
    assert math.isclose(loss_fm, 1.25, abs_tol=1e-12)
    assert math.isclose(l_unif, 8.40, abs_tol=1e-12)
    assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(x_euler, [2.7, -0.4]))
    assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(err_euler, [-0.3, 0.6]))

    # Sanity check: erro final = dt * (v_pred - u_t)
    assert all(
        math.isclose(e, dt * d, abs_tol=1e-12) for e, d in zip(err_euler, diff)
    )

    # Traps
    trap_no_lam = l_lm + loss_fm                      # 3.40
    trap_mse_mean = l_lm + lam * (loss_fm / 2.0)      # 5.275
    trap_l2_norm = l_lm + lam * math.sqrt(loss_fm)    # 7.7401699...
    loss_fm_inv = sum((vp - (-ut)) ** 2 for vp, ut in zip(v_pred, u_t))
    trap_inv_vel = l_lm + lam * loss_fm_inv           # 528.40

    assert math.isclose(trap_no_lam, 3.40, abs_tol=1e-12)
    assert math.isclose(trap_mse_mean, 5.275, abs_tol=1e-12)
    assert math.isclose(trap_l2_norm, 7.7401699437, abs_tol=1e-6)
    assert math.isclose(trap_inv_vel, 528.40, abs_tol=1e-12)

    _check_intervals_disjoint(
        "cap19-ex-02",
        expected=8.40,
        tol_exp=0.02,
        traps=[
            (3.40, 0.02),
            (5.275, 0.02),
            (7.74, 0.02),
            (528.40, 0.05),
        ],
    )
    return l_unif


def verify_ex_03() -> None:
    """Valida Exercicio 3 (cap19-ex-03): claim_eval sobre reconstrucao vs semantica e compromisso STE."""
    # Contraexemplo numerico para (b): sem compromisso, ||z_e|| pode crescer por fator 10
    # mantendo o mesmo codigo mais proximo se estiver no mesmo cone de Voronoi, invalidando z_q ~= z_e.
    codebook = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    z_near = torch.tensor([1.1, 0.0])
    z_far = torch.tensor([100.0, 0.0])
    idx_near = int(torch.cdist(z_near[None], codebook).argmin().item())
    idx_far = int(torch.cdist(z_far[None], codebook).argmin().item())
    assert idx_near == 0 and idx_far == 0
    assert float((z_far - codebook[0]).norm()) == 99.0


def verify_ex_04() -> None:
    """Valida Exercicio 4 (cap19-ex-04): cadeia de variacao Transfusion (pares hibridos e patch p)."""
    # (a) 1 imagem: T_txt1=32, N_q=256, T_txt2=64 -> T_tot=352
    t_tot_1 = 32 + 256 + 64
    assert t_tot_1 == 352
    a_causal_1 = t_tot_1 * (t_tot_1 + 1) // 2
    extra_1 = 256 * 255 // 2
    a_hib_1 = a_causal_1 + extra_1
    delta_1 = 100.0 * extra_1 / a_causal_1
    assert a_causal_1 == 62128
    assert extra_1 == 32640
    assert a_hib_1 == 94768
    assert math.isclose(delta_1, 52.5366984290, abs_tol=1e-6)

    # (b) 2 imagens: 32 + 256 + 16 + 256 + 64 = 624
    t_tot_2 = 32 + 256 + 16 + 256 + 64
    assert t_tot_2 == 624
    a_causal_2 = t_tot_2 * (t_tot_2 + 1) // 2
    extra_2 = 2 * (256 * 255 // 2)
    a_hib_2 = a_causal_2 + extra_2
    delta_2 = 100.0 * extra_2 / a_causal_2
    assert a_causal_2 == 195000
    assert extra_2 == 65280
    assert a_hib_2 == 260280
    assert math.isclose(delta_2, 33.4769230769, abs_tol=1e-6)

    # Conferencia por construcao explicita da mascara
    m1 = build_transfusion_mask(t_tot_1, 32, 256)
    assert int((m1 == 0.0).sum().item()) == a_hib_1

    # (d) p=2 -> p=1 em mapa latente 32x32: N_q 256 -> 1024 (4x), pares internos 16x
    nq_p2 = (32 // 2) * (32 // 2)
    nq_p1 = (32 // 1) * (32 // 1)
    assert nq_p2 == 256 and nq_p1 == 1024
    assert (nq_p1 * nq_p1) // (nq_p2 * nq_p2) == 16
    assert nq_p1 * (nq_p1 - 1) // 2 == 523776


def verify_ex_05() -> None:
    """Valida Exercicio 5 (cap19-ex-05): projeto arquitetural unificado Prisma-8B + M-RoPE + KV cache."""
    # Grade latente 16x16 = 256 patches; prefixo de texto T_pre = 100 (posicoes 0..99)
    # Imagem ocupa grade 16x16 com t=100, y in [100..115], x in [100..115] -> max coord = 115 -> proximo texto = 116
    t_pre = 100
    grid = 16
    n_img = grid * grid
    assert n_img == 256
    next_txt_pos = t_pre + grid
    assert next_txt_pos == 116
    # KV cache do bloco de imagem (256 tokens no Prisma-8B = 32 MiB)
    kv_img_mib = (n_img * KV_KIB_PER_TOKEN) / 1024.0
    assert math.isclose(kv_img_mib, 32.0, abs_tol=1e-12)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap19.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_section_1_vqvae_and_fsq()
    verify_worked_example()
    verify_codewalk_logic()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    validate_env_numeric_checks(
        {
            "cap19-ex-01": ex01_val,
            "cap19-ex-02": ex02_val,
        }
    )
    print("cap19_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
