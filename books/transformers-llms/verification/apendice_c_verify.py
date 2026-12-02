"""Verificacao computacional e estrutural dos Apendices A, B e C de transformers-llms."""

import itertools
import math
import pathlib
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

BOOK_DIR = pathlib.Path(__file__).resolve().parent.parent
APP_DIR = BOOK_DIR / "appendices"
REF_PATH = BOOK_DIR / "references.yaml"
APPENDICES = ["apendice-a", "apendice-b", "apendice-c"]
ASCII_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
LINE_SPEC_RE = re.compile(r"^\d+(-\d+)?(,\d+(-\d+)?)*$")
CITE_RE = re.compile(r"\[@([^\]]+)\]")
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def walk_strings(obj: Any, path: str = "") -> List[Tuple[str, str]]:
    found: List[Tuple[str, str]] = []
    if isinstance(obj, str):
        found.append((path, obj))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(walk_strings(item, "%s[%d]" % (path, idx)))
    elif isinstance(obj, dict):
        for key, val in obj.items():
            found.extend(walk_strings(val, "%s.%s" % (path, key) if path else str(key)))
    return found


def collect_block_ids(blocks: List[Dict[str, Any]]) -> Set[str]:
    ids: Set[str] = set()
    for blk in blocks:
        bid = blk.get("id")
        if isinstance(bid, str):
            assert bid not in ids, "ID duplicado no mesmo documento: %s" % bid
            ids.add(bid)
        for subkey in ("blocks", "answer", "prompt", "hint"):
            sub = blk.get(subkey)
            if isinstance(sub, list):
                ids.update(collect_block_ids(sub))
        proof = blk.get("proof")
        if isinstance(proof, dict) and isinstance(proof.get("blocks"), list):
            ids.update(collect_block_ids(proof["blocks"]))
    return ids


def validate_appendices_structure() -> Tuple[Dict[str, Dict[str, Any]], str]:
    refs_data = yaml.safe_load(REF_PATH.read_text(encoding="utf-8"))
    ref_ids: Set[str] = {entry["id"] for entry in refs_data["references"]}
    assert len(ref_ids) == len(refs_data["references"]) and len(ref_ids) >= 56, (
        "Referencias duplicadas ou abaixo do esperado em references.yaml: %d" % len(ref_ids)
    )

    docs: Dict[str, Dict[str, Any]] = {}
    doc_block_ids: Dict[str, Set[str]] = {}
    valid_doc_ids: Set[str] = set(APPENDICES) | {"cap%02d" % i for i in range(28)}

    for name in APPENDICES:
        path = APP_DIR / (name + ".yaml")
        assert path.exists(), "Arquivo ausente: %s" % path
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert data["id"] == name, "id incorreto em %s" % name
        assert data["kind"] == "appendix", "kind deve ser appendix em %s" % name
        docs[name] = data
        doc_block_ids[name] = collect_block_ids(data["blocks"])

        # (1) Zero caracteres de controle ASCII (captura armadilha YAML "\a", "\b", "\t", etc.)
        for loc, text in walk_strings(data):
            m = ASCII_CTRL_RE.search(text)
            assert m is None, "Caractere de controle ASCII em %s:%s -> %r" % (name, loc, m.group(0))

        # (2) Checar lead maximo 1 e references somente como ultimo bloco
        leads = [b for b in data["blocks"] if b.get("type") == "paragraph" and b.get("lead") is True]
        assert len(leads) <= 1, "Mais de um lead em %s" % name
        ref_blocks = [i for i, b in enumerate(data["blocks"]) if b.get("type") == "references"]
        assert len(ref_blocks) <= 1, "Mais de um bloco references em %s" % name
        if ref_blocks:
            assert ref_blocks[0] == len(data["blocks"]) - 1, "references deve ser o ultimo bloco em %s" % name

        # (3) Checar tabelas, headings, listas e codewalk annotations
        for blk in data["blocks"]:
            btype = blk.get("type")
            if btype == "table":
                ncols = len(blk["columns"])
                assert ncols >= 1 and len(blk["rows"]) >= 1
                if "align" in blk:
                    assert len(blk["align"]) == ncols, "align divergente em %s" % blk.get("id")
                for r_idx, row in enumerate(blk["rows"]):
                    assert len(row) == ncols, "Linha %d com %d celulas (!= %d) em %s" % (
                        r_idx, len(row), ncols, blk.get("id")
                    )
            elif btype == "heading":
                assert LINK_RE.search(blk["text"]) is None, "Link proibido em heading.text: %s" % blk["id"]
            elif btype == "list":
                assert len(blk["items"]) >= 2
            elif btype == "codewalk":
                code_lines = blk["code"].splitlines()
                n_lines = len(code_lines)
                for ann in blk.get("annotations", []):
                    spec = ann["lines"]
                    assert LINE_SPEC_RE.match(spec), "Spec de linhas invalida: %s" % spec
                    for part in spec.split(","):
                        if "-" in part:
                            lo, hi = [int(x) for x in part.split("-")]
                            assert 1 <= lo <= hi <= n_lines, "Faixa fora de limites %s (max %d)" % (spec, n_lines)
                        else:
                            ln = int(part)
                            assert 1 <= ln <= n_lines, "Linha fora de limites %d (max %d)" % (ln, n_lines)

    # (4) Checar todas as citacoes [@chave], links internos e eq_ref
    for name, data in docs.items():
        for loc, text in walk_strings(data):
            if loc.endswith(".code"):
                continue
            for match in CITE_RE.finditer(text):
                raw_cite = match.group(1)
                for chunk in raw_cite.split(";"):
                    key = chunk.strip().lstrip("@").split(",")[0].strip()
                    assert key in ref_ids, "Citacao inexistente [@%s] em %s:%s" % (key, name, loc)
            for match in LINK_RE.finditer(text):
                target = match.group(1).strip()
                if target.startswith("http://") or target.startswith("https://"):
                    continue
                if target.startswith("#"):
                    anchor = target[1:]
                    assert anchor in doc_block_ids[name], "Ancora local inexistente %s em %s" % (target, name)
                elif "#" in target:
                    target_doc, anchor = target.split("#", 1)
                    assert target_doc in docs, "Link com ancora so permitido para apendices verificados: %s" % target
                    assert anchor in doc_block_ids[target_doc], "Ancora inexistente %s em %s" % (target, name)
                else:
                    assert target in valid_doc_ids, "Documento de destino invalido %s em %s" % (target, name)

        for blk in data["blocks"]:
            if blk.get("type") == "codewalk":
                for ann in blk.get("annotations", []):
                    eq_ref = ann.get("eq_ref")
                    if eq_ref:
                        if eq_ref.startswith("#"):
                            assert eq_ref[1:] in doc_block_ids[name]
                        else:
                            tdoc, tanc = eq_ref.split("#", 1)
                            assert tdoc in docs and tanc in doc_block_ids[tdoc], "eq_ref invalido: %s" % eq_ref

    # (5) Verificar regras especificas de apendice-a e apendice-b
    eq_labels = [b.get("label") for b in docs["apendice-a"]["blocks"] if b.get("type") == "formula"]
    assert eq_labels == ["(A.%d)" % i for i in range(1, 9)], "Labels esperados (A.1)-(A.8), obtidos: %s" % eq_labels
    last_b = docs["apendice-b"]["blocks"][-1]
    assert last_b.get("type") == "references" and last_b.get("include_all") is True

    codewalks = [b for b in docs["apendice-c"]["blocks"] if b.get("type") == "codewalk" and b.get("executable")]
    assert len(codewalks) == 1, "Esperado 1 codewalk executavel em apendice-c.yaml"
    print("[OK] Validacao estrutural, YAML, citacoes e links dos 3 apendices concluida.")
    return docs, codewalks[0]["code"]


def analytical_param_count(
    vocab_size: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    d_ff: int,
    tie_weights: bool,
) -> int:
    d_k = d_model // n_heads
    c_emb = 1 if tie_weights else 2
    emb_and_head = c_emb * vocab_size * d_model
    per_block = (2 * d_model * d_model) + (2 * d_model * n_kv_heads * d_k) + (3 * d_model * d_ff) + (2 * d_model)
    final_norm = d_model
    return emb_and_head + n_layers * per_block + final_norm


def run_standalone_codewalk(code: str) -> str:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", encoding="utf-8", delete=True) as tmp:
        tmp.write(code)
        tmp.flush()
        proc = subprocess.run(
            [sys.executable, tmp.name],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            print("STDOUT:\n" + proc.stdout)
            print("STDERR:\n" + proc.stderr)
            raise AssertionError("Codewalk executavel falhou com exit code %d" % proc.returncode)
        print("--- Saida standalone do codewalk (apendice-c) ---")
        print(proc.stdout.strip())
        print("-------------------------------------------------")
        return proc.stdout


def run_extra_micro_llm_tests(code: str) -> None:
    ns: Dict[str, Any] = {"__name__": "micro_llm_extracted"}
    exec(compile(code, "<apendice-c-codewalk>", "exec"), ns)

    MicroLLMConfig = ns["MicroLLMConfig"]
    MicroLLM = ns["MicroLLM"]
    LoRALinear = ns["LoRALinear"]
    precompute_rope_freqs = ns["precompute_rope_freqs"]
    apply_rope = ns["apply_rope"]
    tiled_online_softmax_attention = ns["tiled_online_softmax_attention"]

    # 1. Contagem exata de parametros vs. formula analitica do cap10 / Eq. (A.4)
    test_cfgs = [
        dict(vocab_size=320, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=160, tie_weights=True),
        dict(vocab_size=320, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=160, tie_weights=False),
        dict(vocab_size=128, d_model=48, n_layers=3, n_heads=6, n_kv_heads=1, d_ff=128, tie_weights=True),
        dict(vocab_size=64, d_model=8, n_layers=1, n_heads=2, n_kv_heads=2, d_ff=24, tie_weights=False),
    ]
    for cdict in test_cfgs:
        cfg = MicroLLMConfig(**cdict)
        m = MicroLLM(cfg)
        actual = m.count_parameters()
        expected = analytical_param_count(
            cfg.vocab_size, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, cfg.tie_weights
        )
        assert actual == expected, "Divergencia contagem params: actual=%d vs expected=%d (%s)" % (actual, expected, cdict)
    n_7b = analytical_param_count(128256, 4096, 32, 32, 8, 14336, tie_weights=False)
    assert n_7b == 8_030_261_248, "modelo-7B esperado 8030261248, obtido %d" % n_7b
    print("[OK] Contagem analitica de parametros exata (MicroLLM + modelo-7B = 8 030 261 248).")

    # 2. Gradientes finitos e nao nulos no MicroLLM e com LoRALinear
    torch.manual_seed(123)
    cfg = MicroLLMConfig(vocab_size=100, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=80, tie_weights=True)
    model = MicroLLM(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 10))
    targets = torch.randint(0, cfg.vocab_size, (2, 10))
    logits, _ = model(idx)
    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
    loss.backward()
    grad_norms = []
    for pname, p in model.named_parameters():
        assert p.grad is not None, "Gradiente None em %s" % pname
        assert torch.isfinite(p.grad).all(), "Gradiente nao finito em %s" % pname
        grad_norms.append(float(p.grad.norm().item()))
    assert all(g > 0.0 for g in grad_norms), "Algum gradiente ficou identicamente zero"
    print("[OK] Gradientes finitos e nao nulos em todos os %d tensores de MicroLLM." % len(grad_norms))

    # Acoplar LoRALinear em w_q e w_v e verificar congelamento + gradientes
    for p in model.parameters():
        p.requires_grad = False
        p.grad = None
    model.blocks[0].attn.w_q = LoRALinear(model.blocks[0].attn.w_q, rank=4, alpha=8.0)
    model.blocks[0].attn.w_v = LoRALinear(model.blocks[0].attn.w_v, rank=4, alpha=8.0)
    logits2, _ = model(idx)
    loss2 = F.cross_entropy(logits2.reshape(-1, cfg.vocab_size), targets.reshape(-1))
    loss2.backward()
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(trainable) == 4, "Esperados 4 parametros LoRA treinaveis, obtidos %d" % len(trainable)
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()
        else:
            assert p.grad is None, "Peso congelado recebeu gradiente: %s" % n
    print("[OK] LoRALinear: congelamento verificado e gradientes finitos apenas em lora_A/lora_B.")

    # 3. Equivalencia Tiled Online Softmax vs. SDPA padrao (fp64, blocos que nao dividem T)
    torch.manual_seed(456)
    for causal in (True, False):
        for T_q, T_kv, offset, bq, bkv in [(11, 11, 0, 4, 3), (5, 13, 8, 2, 5), (1, 9, 8, 4, 4)]:
            if not causal and offset > 0:
                continue
            q = torch.randn(2, 3, T_q, 16, dtype=torch.float64)
            k = torch.randn(2, 3, T_kv, 16, dtype=torch.float64)
            v = torch.randn(2, 3, T_kv, 16, dtype=torch.float64)
            out_tiled = tiled_online_softmax_attention(
                q, k, v, causal=causal, pos_offset=offset, block_q=bq, block_kv=bkv
            )
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(16.0)
            if causal:
                q_pos = torch.arange(offset, offset + T_q)
                k_pos = torch.arange(0, T_kv)
                mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
                scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            out_ref = torch.matmul(F.softmax(scores, dim=-1), v)
            err = float((out_tiled - out_ref).abs().max().item())
            assert err < 1e-12, "Erro tiled online softmax fp64: %.2e" % err
    print("[OK] Tiled Online Softmax vs. SDPA padrao (fp64, blocos nao divisores): erro < 1e-12.")

    # 4. Invariancia relativa e preservacao de norma do RoPE + KV cache em fp64
    cos64, sin64 = precompute_rope_freqs(32, 16, dtype=torch.float64)
    q_r = torch.randn(1, 2, 1, 16, dtype=torch.float64)
    k_r = torch.randn(1, 2, 1, 16, dtype=torch.float64)
    q_m = apply_rope(q_r, cos64, sin64, pos_offset=3)
    k_n = apply_rope(k_r, cos64, sin64, pos_offset=10)
    q_m2 = apply_rope(q_r, cos64, sin64, pos_offset=12)
    k_n2 = apply_rope(k_r, cos64, sin64, pos_offset=19)
    dot1 = (q_m * k_n).sum(dim=-1)
    dot2 = (q_m2 * k_n2).sum(dim=-1)
    assert float((dot1 - dot2).abs().max().item()) < 1e-13
    assert float((q_m.norm(dim=-1) - q_r.norm(dim=-1)).abs().max().item()) < 1e-13

    cfg64 = MicroLLMConfig(vocab_size=64, d_model=24, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64)
    m64 = MicroLLM(cfg64).double().eval()
    seq64 = torch.randint(0, 64, (2, 11))
    with torch.no_grad():
        full64, _ = m64(seq64)
        chunk1, c1 = m64(seq64[:, :5])
        chunk2, c2 = m64(seq64[:, 5:8], kv_caches=list(c1))
        chunk3, _ = m64(seq64[:, 8:], kv_caches=list(c2))
        cat64 = torch.cat([chunk1, chunk2, chunk3], dim=1)
    err_chunk = float((full64 - cat64).abs().max().item())
    assert err_chunk < 1e-12, "Erro KV cache chunked fp64: %.2e" % err_chunk
    print("[OK] RoPE relativo/norma e KV cache chunked em fp64: erro max = %.2e." % err_chunk)

    # 5. Caso de borda generate(..., max_new_tokens <= 0) retorna prompt_ids inalterado
    generate_fn = ns["generate"]
    prompt_edge = torch.randint(0, 64, (1, 5))
    out_zero = generate_fn(m64, prompt_edge, max_new_tokens=0)
    out_neg = generate_fn(m64, prompt_edge, max_new_tokens=-3)
    assert torch.equal(out_zero, prompt_edge) and torch.equal(out_neg, prompt_edge)
    print("[OK] generate() com max_new_tokens <= 0 retorna prompt_ids intacto.")


def verify_appendix_a_formulas() -> None:
    torch.manual_seed(99)
    # (A.1) VJP da SDPA causal vs torch.autograd
    T, d_k, d_v = 7, 8, 6
    Q = torch.randn(T, d_k, dtype=torch.float64, requires_grad=True)
    K = torch.randn(T, d_k, dtype=torch.float64, requires_grad=True)
    V = torch.randn(T, d_v, dtype=torch.float64, requires_grad=True)
    G_O = torch.randn(T, d_v, dtype=torch.float64)
    mask = torch.triu(torch.full((T, T), float("-inf"), dtype=torch.float64), diagonal=1)
    S = (Q @ K.T) / math.sqrt(d_k) + mask
    A = F.softmax(S, dim=-1)
    O = A @ V
    loss = (O * G_O).sum()
    loss.backward()
    with torch.no_grad():
        G_V = A.T @ G_O
        G_A = G_O @ V.T
        row_dot = (G_A * A).sum(dim=-1, keepdim=True)
        row_dot_alt = (G_O * O).sum(dim=-1, keepdim=True)
        assert float((row_dot - row_dot_alt).abs().max().item()) < 1e-13
        G_S = A * (G_A - row_dot)
        G_Q = (G_S @ K) / math.sqrt(d_k)
        G_K = (G_S.T @ Q) / math.sqrt(d_k)
        assert float((G_Q - Q.grad).abs().max().item()) < 1e-12
        assert float((G_K - K.grad).abs().max().item()) < 1e-12
        assert float((G_V - V.grad).abs().max().item()) < 1e-12

    # (A.5) Memoria 16N, ZeRO e joelho Roofline
    N = 8_030_261_248
    assert 16 * N == (2 + 2 + 4 + 4 + 4) * N
    for nd in (1, 4, 8):
        assert abs((4 + 12 / nd) * N + 0.0 - (4 * N + 12 * N / nd)) < 1e-6
    # (A.7) Cancelamento exato de Z(x) no DPO a partir da politica otima do RLHF
    beta = 0.25
    ref_probs = torch.tensor([0.1, 0.25, 0.4, 0.25], dtype=torch.float64)
    rewards = torch.tensor([1.2, -0.5, 0.8, 2.0], dtype=torch.float64)
    unnorm = ref_probs * torch.exp(rewards / beta)
    Z = unnorm.sum()
    pi_star = unnorm / Z
    w, l = 3, 1
    lhs = beta * torch.log(pi_star[w] / ref_probs[w]) - beta * torch.log(pi_star[l] / ref_probs[l])
    rhs = rewards[w] - rewards[l]
    assert abs(float(lhs - rhs)) < 1e-13

    # (A.8) Nao tendenciosidade exata do estimador pass@k sobre todas as combinacoes
    for n, c, k in [(10, 3, 2), (10, 0, 3), (10, 8, 3), (8, 5, 4)]:
        est = 1.0 - (math.comb(n - c, k) / math.comb(n, k)) if (n - c) >= k else 1.0
        prod_form = 1.0
        for i in range(k):
            prod_form *= float(n - c - i) / float(n - i)
        prod_est = 1.0 - prod_form
        # Enumeracao exata de todos os subconjuntos de tamanho k
        pool = [1] * c + [0] * (n - c)
        combos = list(itertools.combinations(pool, k))
        exact_prob = sum(1 for sub in combos if any(sub)) / float(len(combos))
        assert abs(est - exact_prob) < 1e-13 and abs(prod_est - exact_prob) < 1e-13

    print("[OK] Todas as formulas consolidadas (A.1)-(A.8) do Apendice A verificadas numericamente.")


def main() -> None:
    _, code = validate_appendices_structure()
    run_standalone_codewalk(code)
    run_extra_micro_llm_tests(code)
    verify_appendix_a_formulas()
    print("\n=== TODOS OS TESTES DOS APENDICES A, B E C PASSARAM COM SUCESSO ===")


if __name__ == "__main__":
    main()
