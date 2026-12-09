"""Script espelho de verificação computacional — Apêndice B (Arquitetura Completa do Lumen-LM).

Valida:
1. Tabela oficial de escalonamento (Lumen-Nano -> Lumen-7B -> Lumen-70B): parâmetros exatos,
   memória BF16 e 16*Psi, KV cache, arranjos 3D (ZeRO-2 / 3D+ZeRO-1) e inferência W4A16.
2. Extração e execução direta do codewalk integrado `apendice-b-code-lumen-nano-completo`
   (<= 85 linhas, 853.120 parâmetros, queda de perda em 5 passos AdamW, paridade KV < 1e-5).
3. Execução real dos 6 testes unitários (sanity checks) descritos no Guia de Depuração:
   (1) perda inicial ~ ln|V|, (2) vazamento causal por gradiente, (3) invariância de RoPE,
   (4) paridade do KV cache (e regressão com is_causal=True em T=1),
   (5) sobreajuste de 1 lote e (6) norma de gradiente finita com fluxo até W_E.
"""
from __future__ import annotations

import io
import math
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

KIB = 1024
MIB = 1024 ** 2
GIB = 1024 ** 3
H100_HBM_BYTES_PER_S = 3.35e12

APPENDIX_YAML = Path(__file__).resolve().parent.parent / "appendices" / "apendice-b.yaml"


def _extract_codewalk_from_yaml(yaml_path: Path, target_id: str) -> str:
    """Extrai o bloco literal `code: |` associado a `id: <target_id>` sem depender de PyYAML."""
    lines = yaml_path.read_text(encoding="utf-8").splitlines()
    found_id = False
    code_indent: int | None = None
    code_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not found_id:
            if stripped == f"id: {target_id}":
                found_id = True
            continue

        if code_indent is None:
            if stripped == "code: |":
                code_indent = -1
            continue

        if code_indent == -1:
            if stripped == "":
                code_lines.append("")
                continue
            code_indent = len(line) - len(line.lstrip(" "))
            code_lines.append(line[code_indent:])
            continue

        if stripped == "":
            code_lines.append("")
            continue

        cur_indent = len(line) - len(line.lstrip(" "))
        if cur_indent < code_indent:
            break
        code_lines.append(line[code_indent:])

    while code_lines and code_lines[-1] == "":
        code_lines.pop()

    assert code_lines, f"Codewalk '{target_id}' não encontrado em {yaml_path}"
    return "\n".join(code_lines)


def verify_scaling_table() -> None:
    """Audita todos os números da Tabela Oficial de Escalonamento (Lumen-Nano / 7B / 70B)."""
    specs = [
        {
            "name": "Lumen-Nano",
            "L": 4,
            "d": 128,
            "h": 4,
            "n_kv": 2,
            "d_ff": 384,
            "V": 512,
            "T_max": 256,
            "tied": True,
            "exp_block": 196_864,
            "exp_non_emb": 787_584,
            "exp_psi": 853_120,
            "exp_bf16_mib": 1.63,
            "exp_train16_mib": 13.02,
            "exp_kv_tok_kib": 1.00,
            "exp_kv_tmax_kib": 256.0,
            "exp_w4_mib": 0.51,
            "exp_fp32_mib": 3.25,
            "exp_sigma_res": 7.071068e-3,
        },
        {
            "name": "Lumen-7B",
            "L": 32,
            "d": 4096,
            "h": 32,
            "n_kv": 8,
            "d_ff": 11008,
            "V": 32768,
            "T_max": 8192,
            "tied": False,
            "exp_block": 177_217_536,
            "exp_non_emb": 5_670_965_248,
            "exp_psi": 5_939_400_704,
            "exp_bf16_gib": 11.06,
            "exp_train16_gib": 88.50,
            "exp_kv_tok_kib": 128.0,
            "exp_kv_tmax_gib": 1.00,
            "exp_w4_gib": 3.22,
            "exp_sigma_res": 2.50e-3,
        },
        {
            "name": "Lumen-70B",
            "L": 80,
            "d": 8192,
            "h": 64,
            "n_kv": 8,
            "d_ff": 28672,
            "V": 32768,
            "T_max": 8192,
            "tied": False,
            "exp_block": 855_654_400,
            "exp_non_emb": 68_452_360_192,
            "exp_psi": 68_989_231_104,
            "exp_bf16_gib": 128.50,
            "exp_train16_gib": 1028.02,
            "exp_kv_tok_kib": 320.0,
            "exp_kv_tmax_gib": 2.50,
            "exp_w4_gib": 33.87,
            "exp_sigma_res": 1.581139e-3,
        },
    ]

    for s in specs:
        L, d, h, n_kv, d_ff, V, T_max = (
            s["L"], s["d"], s["h"], s["n_kv"], s["d_ff"], s["V"], s["T_max"]
        )
        d_k = d // h
        assert d_k * h == d
        n_gqa = 2 * d * d + 2 * d * (n_kv * d_k)
        n_ffn = 3 * d * d_ff
        n_blk = n_gqa + n_ffn + 2 * d
        n_non_emb = L * n_blk + d
        n_emb = V * d if s["tied"] else 2 * V * d
        psi = n_non_emb + n_emb
        psi_lin = L * (n_gqa + n_ffn)
        psi_emb_norm = psi - psi_lin

        assert n_blk == s["exp_block"], f"{s['name']}: block={n_blk}"
        assert n_non_emb == s["exp_non_emb"], f"{s['name']}: non_emb={n_non_emb}"
        assert psi == s["exp_psi"], f"{s['name']}: psi={psi}"

        sigma_res = 0.02 / math.sqrt(2 * L)
        assert abs(sigma_res - s["exp_sigma_res"]) < 1e-6

        kv_tok_b = 2 * L * n_kv * d_k * 2
        assert abs(kv_tok_b / KIB - s["exp_kv_tok_kib"]) < 1e-9

        # W4A16 simétrico g=128 (4.125 bits por peso linear) + BF16 embeddings/normas
        w4_bytes = (4.125 / 8.0) * psi_lin + 2.0 * psi_emb_norm

        if s["name"] == "Lumen-Nano":
            assert round(2 * psi / MIB, 2) == s["exp_bf16_mib"]
            assert round(16 * psi / MIB, 2) == s["exp_train16_mib"]
            assert abs((kv_tok_b * T_max) / KIB - s["exp_kv_tmax_kib"]) < 1e-9
            assert round(w4_bytes / MIB, 2) == s["exp_w4_mib"]
            assert round(4 * psi / MIB, 2) == s["exp_fp32_mib"]
        else:
            assert round(2 * psi / GIB, 2) == s["exp_bf16_gib"]
            assert round(16 * psi / GIB, 2) == s["exp_train16_gib"]
            assert abs((kv_tok_b * T_max) / GIB - s["exp_kv_tmax_gib"]) < 1e-9
            assert round(w4_bytes / GIB, 2) == s["exp_w4_gib"]

    # Verificação das configurações de treinamento distribuído 3D e piso TPOT 4-bit
    psi_7b = 5_939_400_704
    zero2_7b_gib = (2 * psi_7b + 14 * psi_7b / 8) / GIB
    assert round(zero2_7b_gib, 2) == 20.74

    psi_70b = 68_989_231_104
    psi_lin_70b = 68_451_041_280
    psi_emb_norm_70b = psi_70b - psi_lin_70b
    mem_3d_z1_70b_gib = (4 * psi_70b / (8 * 4) + 12 * psi_70b / (8 * 4 * 2)) / GIB
    assert round(mem_3d_z1_70b_gib, 2) == 20.08

    w4_70b_bytes = (4.125 / 8.0) * psi_lin_70b + 2.0 * psi_emb_norm_70b
    tpot_70b_w4_ms = (w4_70b_bytes / H100_HBM_BYTES_PER_S) * 1e3
    assert round(tpot_70b_w4_ms, 2) == 10.86

    # Razões arquiteturais citadas na tabela
    assert np.isclose(384 / 128, 3.00, atol=1e-6)
    assert np.isclose(11008 / 4096, 2.6875, atol=1e-6)
    assert np.isclose(28672 / 8192, 3.50, atol=1e-6)


def verify_codewalk_lumen_nano() -> dict[str, Any]:
    """Extrai e executa o codewalk do Apêndice B verificando <= 85 linhas e saídas exatas."""
    code = _extract_codewalk_from_yaml(APPENDIX_YAML, "apendice-b-code-lumen-nano-completo")
    n_lines = len(code.splitlines())
    assert n_lines <= 85, f"Codewalk excede 85 linhas: {n_lines}"

    ns: dict[str, Any] = {}
    buf = io.StringIO()
    with redirect_stdout(buf):
        exec(compile(code, "apendice-b-code-lumen-nano-completo", "exec"), ns)

    out = buf.getvalue().strip()
    assert ns["n_params"] == 853_120, f"n_params={ns['n_params']}"
    assert len(ns["losses"]) == 5
    assert ns["losses"][-1] < ns["losses"][0]
    assert ns["max_diff"] < 1e-5
    assert "params=853120" in out
    assert f"loss0={ns['losses'][0]:.4f}" in out
    assert abs(ns["losses"][0] - 6.3317) < 1e-3
    assert abs(ns["losses"][-1] - 4.3996) < 1e-3
    return ns


def verify_six_sanity_checks(ns: dict[str, Any]) -> None:
    """Executa os 6 sanity checks de implementação sobre o LumenNano do Apêndice B."""
    LumenNano = ns["LumenNano"]
    apply_rope = ns["apply_rope"]
    sample_top_p = ns["sample_top_p"]

    # Teste 1: Perda inicial próxima de ln|V|
    torch.manual_seed(101)
    model = LumenNano()
    V = 512
    ids = torch.randint(0, V, (4, 32))
    logits, _ = model(ids)
    loss0 = F.cross_entropy(logits[:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1)).item()
    ln_v = math.log(V)
    assert abs(loss0 - ln_v) < 0.25, f"loss0={loss0:.4f}, ln(V)={ln_v:.4f}"

    # Teste 2: Vazamento causal por gradiente (gradiente de z_t em relação a x_s, s > t, deve ser 0)
    model.eval()
    x_emb = model.w_e(ids[:1, :12]).detach().clone().requires_grad_(True)
    h = x_emb
    for blk in model.blocks:
        h, _ = blk(h, None)
    out_logits = F.linear(model.norm_f(h), model.w_e.weight)
    t_probe = 5
    out_logits[0, t_probe].sum().backward()
    grad_emb = x_emb.grad[0]
    future_leak = grad_emb[t_probe + 1 :].abs().max().item()
    past_signal = grad_emb[: t_probe + 1].abs().max().item()
    assert future_leak == 0.0, f"Vazamento causal detectado: {future_leak}"
    assert past_signal > 0.0, "Gradiente passado nulo"

    # Teste 3: Invariância relativa e preservação de norma do RoPE sob translação
    torch.manual_seed(202)
    q = torch.randn(1, 4, 1, 32)
    k = torch.randn(1, 4, 1, 32)
    m, n, delta = 7, 3, 19
    qm = apply_rope(q, offset=m)
    kn = apply_rope(k, offset=n)
    qm_d = apply_rope(q, offset=m + delta)
    kn_d = apply_rope(k, offset=n + delta)
    dot_orig = (qm * kn).sum(dim=-1)
    dot_shift = (qm_d * kn_d).sum(dim=-1)
    assert (dot_orig - dot_shift).abs().max().item() < 1e-5
    assert (qm.norm(dim=-1) - q.norm(dim=-1)).abs().max().item() < 1e-5

    # Teste 4: Paridade do KV cache (prefill + decode vs. forward completo) e detecção de bug
    torch.manual_seed(303)
    prompt = torch.randint(0, V, (1, 8))
    with torch.no_grad():
        logits_c, cache = model(prompt)
        seq = prompt.clone()
        max_kv_diff = 0.0
        for _ in range(6):
            nxt = sample_top_p(logits_c[:, -1, :], tau=0.8, top_p=0.9)
            seq = torch.cat([seq, nxt], dim=1)
            logits_c, cache = model(nxt, cache)
            logits_full, _ = model(seq)
            diff = (logits_c[:, -1, :] - logits_full[:, -1, :]).abs().max().item()
            max_kv_diff = max(max_kv_diff, diff)
    assert max_kv_diff < 1e-5, f"Divergência KV cache: {max_kv_diff}"

    # Contracheque negativo do pitfall: forçar is_causal=True em T=1 corrompe a atenção
    blk0 = model.blocks[0].attn
    with torch.no_grad():
        x_seq = model.w_e(seq)
        out_full, _ = blk0(x_seq, None)
        _, kv_pref = blk0(x_seq[:, :-1, :], None)
        x_last = x_seq[:, -1:, :]
        off = kv_pref[0].size(2)
        q1 = apply_rope(blk0.w_q(x_last).view(1, 1, blk0.h, blk0.d_k).transpose(1, 2), off)
        k1 = apply_rope(blk0.w_k(x_last).view(1, 1, blk0.n_kv, blk0.d_k).transpose(1, 2), off)
        v1 = blk0.w_v(x_last).view(1, 1, blk0.n_kv, blk0.d_k).transpose(1, 2)
        k_all = torch.cat([kv_pref[0], k1], dim=2).repeat_interleave(blk0.rep, 1)
        v_all = torch.cat([kv_pref[1], v1], dim=2).repeat_interleave(blk0.rep, 1)
        buggy = F.scaled_dot_product_attention(q1, k_all, v_all, is_causal=True)
        buggy_out = blk0.w_o(buggy.transpose(1, 2).contiguous().view(1, 1, 128))
        bug_err = (buggy_out[:, -1, :] - out_full[:, -1, :]).abs().max().item()
        assert bug_err > 1e-4 and bug_err > 100 * max(max_kv_diff, 1e-7), (
            f"Pitfall is_causal=True em T=1 deveria divergir (err={bug_err}, kv_diff={max_kv_diff})"
        )

    # Teste 5 e Teste 6: Sobreajuste de 1 minilote (< 0.1 nat) e norma de gradiente finita + fluxo W_E
    torch.manual_seed(404)
    model_tr = LumenNano()
    batch = torch.randint(0, V, (2, 16))
    opt = torch.optim.AdamW(model_tr.parameters(), lr=5e-3, weight_decay=0.0)
    first_loss = None
    last_loss = None
    for step in range(40):
        opt.zero_grad()
        lg, _ = model_tr(batch)
        loss = F.cross_entropy(lg[:, :-1].reshape(-1, V), batch[:, 1:].reshape(-1))
        loss.backward()
        if step == 0:
            first_loss = loss.item()
            for name, p in model_tr.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Grad inválido em {name}"
            assert model_tr.w_e.weight.grad.norm().item() > 0.0
            torch.nn.utils.clip_grad_norm_(model_tr.parameters(), 1.0)
            post_norm = math.sqrt(sum(p.grad.pow(2).sum().item() for p in model_tr.parameters()))
            assert post_norm <= 1.0 + 1e-5, f"Norma pós-recorte excedeu 1.0: {post_norm}"
        else:
            torch.nn.utils.clip_grad_norm_(model_tr.parameters(), 1.0)
        opt.step()
        last_loss = loss.item()

    assert first_loss is not None and last_loss is not None
    assert last_loss < 0.1, f"Single-batch overfit falhou: {first_loss:.4f} -> {last_loss:.4f}"


def main() -> None:
    verify_scaling_table()
    ns = verify_codewalk_lumen_nano()
    verify_six_sanity_checks(ns)
    print(
        "[OK] apendice_b_verify.py: tabela de escalonamento, codewalk Lumen-Nano "
        "(853.120 params, 5 passos AdamW, paridade KV < 1e-5) e 6 sanity checks aprovados."
    )


if __name__ == "__main__":
    main()
