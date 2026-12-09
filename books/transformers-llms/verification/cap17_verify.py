from __future__ import annotations

import json
import math
import os
import numpy as np

KIB = 1024
MIB = 1024 ** 2
GIB = 1024 ** 3

# Especificação congelada do Lumen-7B (Wave Rollup 2 + cap05/cap09/cap15/cap16)
LUMEN_7B = dict(L=32, d=4096, h=32, n_kv=8, d_k=128, d_ff=11008, V=32768)
KV_BYTES_PER_TOKEN_7B = (
    2 * LUMEN_7B["L"] * LUMEN_7B["n_kv"] * LUMEN_7B["d_k"] * 2
)  # 2 (K,V) * L * n_kv * d_k * b(BF16=2)


def static_batch_efficiency(lengths: list[int]) -> tuple[float, int]:
    """Retorna (fração útil eta, slots desperdiçados) sob static batching."""
    b = len(lengths)
    t_max = max(lengths)
    useful = sum(lengths)
    total = b * t_max
    return useful / total, total - useful


def paged_blocks(seq_len: int, block_size: int) -> tuple[int, int]:
    """Retorna (blocos alocados, tokens desperdiçados na última página)."""
    n_blocks = math.ceil(seq_len / block_size)
    waste = n_blocks * block_size - seq_len
    return n_blocks, waste


def speculative_exact_components(
    p: np.ndarray, q: np.ndarray
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Calcula (beta, tv, p_res, p_out) para o teorema de equivalência exata."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    assert abs(float(p.sum()) - 1.0) <= 1e-12
    assert abs(float(q.sum()) - 1.0) <= 1e-12
    acc_vec = np.minimum(p, q)
    beta = float(acc_vec.sum())
    tv = 0.5 * float(np.abs(p - q).sum())
    assert abs((1.0 - beta) - tv) <= 1e-12
    diff_pos = np.maximum(0.0, p - q)
    if 1.0 - beta > 0.0:
        assert abs(float(diff_pos.sum()) - (1.0 - beta)) <= 1e-12
        p_res = diff_pos / (1.0 - beta)
    else:
        p_res = np.zeros_like(p)
    p_out = acc_vec + (1.0 - beta) * p_res
    assert np.allclose(p_out, p, atol=1e-14)
    return beta, tv, p_res, p_out


def expected_tokens_speculative(alpha: float, gamma: int) -> float:
    """E[#tokens] = (1 - alpha^(gamma+1)) / (1 - alpha) para alpha < 1."""
    if abs(1.0 - alpha) <= 1e-15:
        return float(gamma + 1)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def speedup_speculative(alpha: float, gamma: int, c: float) -> float:
    """Speedup líquido S(alpha, gamma, c) = E[#tokens] / (gamma * c + 1)."""
    return expected_tokens_speculative(alpha, gamma) / (gamma * c + 1.0)


def verify_section_1_batching() -> None:
    """Valida contabilidade de KV cache do Lumen-7B e exemplo de straggler na Seção 1."""
    assert KV_BYTES_PER_TOKEN_7B == 128 * KIB
    assert 8192 * KV_BYTES_PER_TOKEN_7B == 1 * GIB

    # Exemplo de sanidade na Seção 1: 7 requisições de 64 tokens + 1 straggler de 1024
    eta, wasted = static_batch_efficiency([64] * 7 + [1024])
    assert abs(eta - 1472 / 8192) <= 1e-15
    assert abs(eta * 100.0 - 17.96875) <= 1e-12
    assert wasted == 6720
    assert abs((wasted / 8192) * 100.0 - 82.03125) <= 1e-12

    # Chunked prefill: orçamento C_iter = 512, B_dec = 32 -> 480 tokens de prefill por iteração
    c_iter = 512
    b_dec = 32
    prefill_budget = c_iter - b_dec
    assert prefill_budget == 480
    assert math.ceil(4096 / prefill_budget) == 9


def verify_section_2_paged_and_checkpoint() -> float:
    """Valida PagedAttention, bloco de 2 MiB, caso T=1025 e cap17-chk-paged-cow."""
    block_size = 16
    block_bytes = block_size * KV_BYTES_PER_TOKEN_7B
    assert block_bytes == 2 * MIB

    # Pool de 64 GiB livres na GPU de 80 GiB
    pool_gib = 64
    total_blocks = (pool_gib * GIB) // block_bytes
    assert total_blocks == 32768
    assert total_blocks * block_size == 524288

    # Teste de sanidade Eq. (17.2): T = 1025, B_bloco = 16
    n_blk, waste = paged_blocks(1025, block_size)
    assert n_blk == 65
    assert waste == 15
    waste_pct = 100.0 * waste / (n_blk * block_size)
    assert abs(waste_pct - (1500.0 / 1040.0)) <= 1e-12
    assert abs(waste_pct - 1.4423076923076923) <= 1e-12

    # Checkpoint 1 (cap17-chk-paged-cow): N=8 ramos, T_sys=1024, T_gen=256, B_bloco=16
    n_branches = 8
    t_sys = 1024
    t_gen = 256
    prefix_blocks, w_sys = paged_blocks(t_sys, block_size)
    suffix_blocks_each, w_gen = paged_blocks(t_gen, block_size)
    assert w_sys == 0 and w_gen == 0
    assert prefix_blocks == 64
    assert suffix_blocks_each == 16
    total_cow_blocks = prefix_blocks + n_branches * suffix_blocks_each
    assert total_cow_blocks == 192
    total_cow_mib = total_cow_blocks * (block_bytes / MIB)
    assert abs(total_cow_mib - 384.0) <= 1e-12

    # Sem compartilhamento
    no_share_blocks = n_branches * (prefix_blocks + suffix_blocks_each)
    no_share_mib = no_share_blocks * (block_bytes / MIB)
    assert abs(no_share_mib - 1280.0) <= 1e-12
    assert abs((no_share_mib - total_cow_mib) / no_share_mib - 0.70) <= 1e-12

    # Traps do checkpoint 1
    trap_no_share = no_share_mib                       # 1280 MiB
    trap_only_suffix = n_branches * suffix_blocks_each * 2.0  # 256 MiB
    trap_blocks = float(total_cow_blocks)              # 192 blocos
    trap_kib = total_cow_mib * 1024.0                  # 393216 KiB
    assert trap_no_share == 1280.0
    assert trap_only_suffix == 256.0
    assert trap_blocks == 192.0
    assert trap_kib == 393216.0

    return total_cow_mib


def verify_section_3_speculative_and_checkpoint() -> float:
    """Valida Teorema da Equivalência Exata, teste de sanidade de speedup e cap17-chk-especulativa-residual."""
    # Teste de sanidade do speedup na prosa: alpha = 0.8, gamma = 4, c = 0.05
    et = expected_tokens_speculative(0.8, 4)
    sp = speedup_speculative(0.8, 4, 0.05)
    assert abs(et - 3.3616) <= 1e-12
    assert abs(sp - (3.3616 / 1.20)) <= 1e-12
    assert abs(sp - 2.8013333333333335) <= 1e-12

    # Extremos alpha = 0 e alpha -> 1
    assert abs(expected_tokens_speculative(0.0, 4) - 1.0) <= 1e-15
    assert abs(speedup_speculative(0.0, 4, 0.05) - (1.0 / 1.20)) <= 1e-15
    assert abs(expected_tokens_speculative(1.0, 4) - 5.0) <= 1e-15

    # Validação exata do teorema em 200 pares aleatórios de distribuições
    rng = np.random.default_rng(17)
    for _ in range(200):
        p = rng.dirichlet(np.ones(7))
        q = rng.dirichlet(np.ones(7))
        speculative_exact_components(p, q)

    # Checkpoint 2 (cap17-chk-especulativa-residual):
    # p = (0.45, 0.35, 0.20), q = (0.15, 0.65, 0.20)
    p_chk = np.array([0.45, 0.35, 0.20])
    q_chk = np.array([0.15, 0.65, 0.20])
    beta, tv, p_res, _ = speculative_exact_components(p_chk, q_chk)
    assert abs(beta - 0.70) <= 1e-12
    assert abs(tv - 0.30) <= 1e-12
    assert np.allclose(p_res, np.array([1.0, 0.0, 0.0]), atol=1e-14)

    # Traps do checkpoint 2
    assert abs(tv - 0.30) <= 1e-12          # 1 - beta = TV(p, q)
    assert abs(float(p_chk[0]) - 0.45) <= 1e-12
    assert abs(float(q_chk[1]) - 0.65) <= 1e-12

    return beta


def verify_worked_example() -> None:
    """Valida cap17-we-serving-completo: PagedAttention, distribuição residual e speedup."""
    # Passo 1: Lumen-7B, 64 GiB livres, T_max = 8192, T_real = 1000, B_bloco = 16
    pool_gib = 64
    t_max = 8192
    t_real = 1000
    block_size = 16

    # Contíguo
    contig_per_seq_gib = (t_max * KV_BYTES_PER_TOKEN_7B) / GIB
    assert abs(contig_per_seq_gib - 1.0) <= 1e-15
    max_contig_reqs = int(pool_gib // contig_per_seq_gib)
    assert max_contig_reqs == 64
    useful_mib = (t_real * KV_BYTES_PER_TOKEN_7B) / MIB
    assert abs(useful_mib - 125.0) <= 1e-12
    contig_waste_pct = 100.0 * (t_max - t_real) / t_max
    assert abs(contig_waste_pct - 87.79296875) <= 1e-12

    # PagedAttention
    n_blk, waste_toks = paged_blocks(t_real, block_size)
    assert n_blk == 63
    assert waste_toks == 8
    paged_mib = n_blk * 2.0
    assert abs(paged_mib - 126.0) <= 1e-12
    paged_waste_pct = 100.0 * waste_toks / (n_blk * block_size)
    assert abs(paged_waste_pct - (800.0 / 1008.0)) <= 1e-12
    assert abs(paged_waste_pct - 0.7936507936507936) <= 1e-12
    total_pool_blocks = (pool_gib * GIB) // (block_size * KV_BYTES_PER_TOKEN_7B)
    max_paged_reqs = total_pool_blocks // n_blk
    assert max_paged_reqs == 520
    assert abs(max_paged_reqs / max_contig_reqs - 8.125) <= 1e-12

    # Passo 2: p = (0.50, 0.30, 0.20), q = (0.20, 0.20, 0.60)
    p = np.array([0.50, 0.30, 0.20])
    q = np.array([0.20, 0.20, 0.60])
    beta, tv, p_res, p_out = speculative_exact_components(p, q)
    assert abs(beta - 0.60) <= 1e-12
    assert abs(tv - 0.40) <= 1e-12
    assert np.allclose(p_res, np.array([0.75, 0.25, 0.0]), atol=1e-14)
    assert np.allclose(p_out, p, atol=1e-14)

    # Passo 3 (faded): alpha = 0.75, gamma = 5, c = 0.04
    alpha, gamma, c = 0.75, 5, 0.04
    et = expected_tokens_speculative(alpha, gamma)
    sp = speedup_speculative(alpha, gamma, c)
    assert abs(alpha ** 6 - 0.177978515625) <= 1e-12
    assert abs(et - 3.2880859375) <= 1e-12
    assert abs(sp - (3.2880859375 / 1.20)) <= 1e-12
    assert abs(sp - 2.7400716145833335) <= 1e-12


def verify_codewalk_serving() -> None:
    """Reproduz e testa o codewalk cap17-code-serving-sim (PagedKVPool CoW + especulação N=200000)."""
    class PagedKVPool:
        def __init__(self, num_blocks: int, block_size: int) -> None:
            self.block_size = block_size
            self.free = list(range(num_blocks - 1, -1, -1))
            self.ref: dict[int, int] = {}
            self.tables: dict[str, list[int]] = {}
            self.lengths: dict[str, int] = {}

        def _alloc(self) -> int:
            blk = self.free.pop()
            self.ref[blk] = 1
            return blk

        def create(self, sid: str, n_tokens: int) -> None:
            n_blk = (n_tokens + self.block_size - 1) // self.block_size
            self.tables[sid] = [self._alloc() for _ in range(n_blk)]
            self.lengths[sid] = n_tokens

        def fork(self, src: str, dst: str) -> None:
            self.tables[dst] = list(self.tables[src])
            self.lengths[dst] = self.lengths[src]
            for blk in self.tables[dst]:
                self.ref[blk] += 1

        def append_token(self, sid: str) -> bool:
            pos = self.lengths[sid]
            cow_triggered = False
            if pos % self.block_size == 0:
                self.tables[sid].append(self._alloc())
            else:
                last = self.tables[sid][-1]
                if self.ref[last] > 1:
                    self.ref[last] -= 1
                    self.tables[sid][-1] = self._alloc()
                    cow_triggered = True
            self.lengths[sid] = pos + 1
            return cow_triggered

    pool = PagedKVPool(num_blocks=64, block_size=16)
    pool.create("req_a", n_tokens=20)          # 2 blocos físicos: [0, 1] (4 slots ocupados no 2.º)
    pool.fork("req_a", "req_b")                # compartilha os 2 blocos (ref_count = 2)
    assert pool.tables["req_a"] == pool.tables["req_b"]
    assert all(pool.ref[b] == 2 for b in pool.tables["req_a"])
    used_before = len(pool.ref)
    assert used_before == 2

    cow = pool.append_token("req_b")           # dispara CoW apenas no último bloco
    assert cow is True
    assert pool.tables["req_a"][0] == pool.tables["req_b"][0]
    assert pool.tables["req_a"][1] != pool.tables["req_b"][1]
    assert pool.ref[pool.tables["req_a"][0]] == 2
    assert pool.ref[pool.tables["req_a"][1]] == 1
    assert pool.ref[pool.tables["req_b"][1]] == 1
    assert len(pool.ref) == 3

    # Simulação Monte Carlo da decodificação especulativa (N = 200_000)
    rng = np.random.default_rng(42)
    p = np.array([0.50, 0.30, 0.20])
    q = np.array([0.20, 0.20, 0.60])
    n = 200_000
    draft = rng.choice(len(p), size=n, p=q)
    u = rng.random(n)
    accept_prob = np.minimum(1.0, p[draft] / q[draft])
    accepted = u <= accept_prob
    residual = np.maximum(0.0, p - q)
    residual /= residual.sum()
    resampled = rng.choice(len(p), size=n, p=residual)
    out = np.where(accepted, draft, resampled)

    emp_p = np.bincount(out, minlength=len(p)) / n
    tv_err = 0.5 * float(np.abs(emp_p - p).sum())
    emp_beta = float(accepted.mean())
    exact_beta = float(np.minimum(p, q).sum())

    assert tv_err < 0.005, f"TV error too large: {tv_err}"
    assert abs(emp_beta - exact_beta) < 0.005, f"Beta mismatch: {emp_beta} vs {exact_beta}"


def verify_ex_01() -> float:
    """Ex. 1 (warmup): static batching com B=8, sete em 128 e um straggler em 1024."""
    eta, wasted = static_batch_efficiency([128] * 7 + [1024])
    eta_pct = eta * 100.0
    assert abs(eta_pct - 23.4375) <= 1e-12
    assert wasted == 6272
    assert abs((wasted / 8192) * 100.0 - 76.5625) <= 1e-12
    return eta_pct


def verify_ex_02() -> float:
    """Ex. 2 (fading / variation_chain): B_bloco = 16 vs 64 em 100 sequências de T=520."""
    n_seqs = 100
    t_len = 520

    # (a) B_bloco = 16 -> 2 MiB/bloco
    b16, w16 = paged_blocks(t_len, 16)
    assert b16 == 33 and w16 == 8
    mib16_per_seq = b16 * 2.0
    mib16_total = n_seqs * mib16_per_seq
    waste16_pct = 100.0 * w16 / (b16 * 16)
    assert abs(mib16_total - 6600.0) <= 1e-12
    assert abs(waste16_pct - (800.0 / 528.0)) <= 1e-12
    assert abs(waste16_pct - 1.5151515151515151) <= 1e-12

    # (b) B_bloco = 64 -> 8 MiB/bloco
    b64, w64 = paged_blocks(t_len, 64)
    assert b64 == 9 and w64 == 56
    mib64_total = n_seqs * b64 * 8.0
    waste64_pct = 100.0 * w64 / (b64 * 64)
    assert abs(mib64_total - 7200.0) <= 1e-12
    assert abs(waste64_pct - (5600.0 / 576.0)) <= 1e-12
    assert abs(waste64_pct - 9.722222222222221) <= 1e-12

    # Memória útil exata (trap 6500 MiB)
    useful_total_mib = n_seqs * (t_len * KV_BYTES_PER_TOKEN_7B / MIB)
    assert abs(useful_total_mib - 6500.0) <= 1e-12

    return mib16_total


def verify_ex_03() -> float:
    """Ex. 3 (application): escolha ótima de gamma em alpha=0.70, c=0.10 e caso pesado c=0.50."""
    alpha = 0.70
    c = 0.10
    speedups = {g: speedup_speculative(alpha, g, c) for g in range(1, 7)}
    best_gamma = max(speedups, key=lambda g: speedups[g])
    assert best_gamma == 4
    best_s = speedups[4]

    assert abs(speedups[1] - 1.5454545454545454) <= 1e-12
    assert abs(speedups[2] - 1.825) <= 1e-12
    assert abs(speedups[3] - 1.9484615384615385) <= 1e-12
    assert abs(best_s - 1.9807857142857143) <= 1e-12
    assert abs(speedups[5] - 1.96078) <= 1e-12
    assert abs(speedups[6] - 1.911761875) <= 1e-12

    # (c) rascunho pesado c = 0.50, gamma = 4 -> desacelera (< 1)
    s_heavy = speedup_speculative(alpha, 4, 0.50)
    assert abs(s_heavy - (2.7731 / 3.0)) <= 1e-12
    assert s_heavy < 1.0

    # Trap: esqueceu divisor (gamma*c + 1) -> E[#tokens] = 2.7731
    assert abs(expected_tokens_speculative(alpha, 4) - 2.7731) <= 1e-12

    return best_s


def verify_ex_04() -> None:
    """Ex. 4 (proof / claim_eval): reamostragem ingênua em p falha; beta=1 iff p=q."""
    # (a) Contraexemplo mínimo em 2 tokens: p = (0.8, 0.2), q = (0.2, 0.8)
    p = np.array([0.8, 0.2])
    q = np.array([0.2, 0.8])
    acc = np.minimum(p, q)
    beta = float(acc.sum())
    assert abs(beta - 0.4) <= 1e-12
    p_naive = acc + (1.0 - beta) * p
    assert np.allclose(p_naive, np.array([0.68, 0.32]), atol=1e-14)
    assert abs(p_naive[0] - p[0]) > 0.1  # viola equivalência!

    # (b) Invariância a permutação e beta = 1 <=> p = q
    rng = np.random.default_rng(1704)
    p5 = rng.dirichlet(np.ones(5))
    q5 = rng.dirichlet(np.ones(5))
    perm = np.array([3, 0, 4, 1, 2])
    beta_orig = float(np.minimum(p5, q5).sum())
    beta_perm = float(np.minimum(p5[perm], q5[perm]).sum())
    assert abs(beta_orig - beta_perm) <= 1e-15
    assert beta_orig < 1.0
    assert abs(float(np.minimum(p5, p5).sum()) - 1.0) <= 1e-15


def verify_ex_05() -> float:
    """Ex. 5 (interleaved / synthesis): best-of-16 no Lumen-7B sob PagedAttention CoW."""
    pool_gib = 64
    block_size = 16
    block_mib = 2.0
    n_branches = 16
    t_sys = 2048
    t_gen = 512
    t_max = 4096

    # (i) Contíguo ingênuo: N * T_max
    contig_req_mib = n_branches * (t_max * KV_BYTES_PER_TOKEN_7B / MIB)
    assert abs(contig_req_mib - 8192.0) <= 1e-12
    max_contig = int((pool_gib * 1024) // contig_req_mib)
    assert max_contig == 8

    # (ii) PagedAttention + prefixo compartilhado CoW
    sys_blocks, w_sys = paged_blocks(t_sys, block_size)
    gen_blocks, w_gen = paged_blocks(t_gen, block_size)
    assert w_sys == 0 and w_gen == 0
    assert sys_blocks == 128 and gen_blocks == 32
    req_blocks = sys_blocks + n_branches * gen_blocks
    assert req_blocks == 640
    req_mib = req_blocks * block_mib
    assert abs(req_mib - 1280.0) <= 1e-12
    assert abs(contig_req_mib / req_mib - 6.4) <= 1e-12
    assert abs((1.0 - req_mib / contig_req_mib) * 100.0 - 84.375) <= 1e-12

    pool_blocks = (pool_gib * GIB) // (block_size * KV_BYTES_PER_TOKEN_7B)
    assert pool_blocks == 32768
    exact_ratio = pool_blocks / req_blocks
    assert abs(exact_ratio - 51.2) <= 1e-12
    max_reqs = pool_blocks // req_blocks
    assert max_reqs == 51
    assert max_reqs * req_blocks == 32640
    assert abs((max_reqs * req_mib) / 1024.0 - 63.75) <= 1e-12

    # Trap: PagedAttention sem compartilhamento de prefixo
    no_share_blocks = n_branches * (sys_blocks + gen_blocks)
    assert no_share_blocks == 2560  # 5120 MiB = 5 GiB
    assert pool_blocks // no_share_blocks == 12

    return float(max_reqs)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap17.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (tol <= 1e-9)."""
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
    verify_section_1_batching()
    chk_paged = verify_section_2_paged_and_checkpoint()
    chk_spec = verify_section_3_speculative_and_checkpoint()
    verify_worked_example()
    verify_codewalk_serving()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    ex03 = verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()

    computed = {
        "cap17-chk-paged-cow": chk_paged,
        "cap17-chk-especulativa-residual": chk_spec,
        "cap17-ex-01": ex01,
        "cap17-ex-02": ex02,
        "cap17-ex-03": ex03,
        "cap17-ex-05": ex05,
    }
    validate_env_numeric_checks(computed)
    print("cap17_verify.py: todas as verificacoes passaram com sucesso.")
    for k, v in computed.items():
        print(f"  {k}: {v:.12f}")


if __name__ == "__main__":
    main()
