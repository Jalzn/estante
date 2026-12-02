"""Verificação computacional do Capítulo 15: Estabilidade numérica, precisão mista e muP.

Valida 100% dos formatos IEEE 754, gráfico cap15-chart-precisao-numerica, exemplos trabalhados,
codewalk executável em PyTorch (swamping BF16 e estabilidade muP vs. SP), soluções dos
5 exercícios e integridade YAML/bibliográfica de chapters/cap15.yaml.
"""

import math
from pathlib import Path
import re
import subprocess
import sys
import torch
import yaml


def test_ieee754_and_chart() -> None:
    """Valida tabela IEEE 754 e barras do gráfico cap15-chart-precisao-numerica."""
    specs = {
        "FP32": (1, 8, 23, 127, (2.0 - 2.0 ** -23) * (2.0 ** 127), 2.0 ** -126, 2.0 ** -23),
        "BF16": (1, 8, 7, 127, (2.0 - 2.0 ** -7) * (2.0 ** 127), 2.0 ** -126, 2.0 ** -7),
        "FP16": (1, 5, 10, 15, (2.0 - 2.0 ** -10) * (2.0 ** 15), 2.0 ** -14, 2.0 ** -10),
        "FP8 (E4M3)": (1, 4, 3, 7, (1.0 + 6.0 / 8.0) * (2.0 ** 8), 2.0 ** -6, 2.0 ** -3),
    }
    assert math.isclose(specs["FP32"][4], 3.4028235e38, rel_tol=1e-5)
    assert math.isclose(specs["BF16"][4], 3.3895314e38, rel_tol=1e-5)
    assert math.isclose(specs["FP16"][4], 65504.0, abs_tol=1e-9)
    assert math.isclose(specs["FP8 (E4M3)"][4], 448.0, abs_tol=1e-9)
    assert math.isclose(specs["FP16"][5], 6.103515625e-5, rel_tol=1e-6)
    assert math.isclose(specs["BF16"][6], 7.8125e-3, abs_tol=1e-12)
    assert math.isclose(specs["FP8 (E4M3)"][6], 0.125, abs_tol=1e-12)

    book_root = Path(__file__).resolve().parent.parent
    data = yaml.safe_load((book_root / "chapters" / "cap15.yaml").read_text(encoding="utf-8"))
    chart = next(b for b in data["blocks"] if b.get("id") == "cap15-chart-precisao-numerica")
    assert chart["labels"] == ["FP32", "BF16", "FP16", "FP8 (E4M3)"]
    assert chart["series"][0]["values"] == [1, 1, 1, 1]
    assert chart["series"][1]["values"] == [8, 8, 5, 4]
    assert chart["series"][2]["values"] == [23, 7, 10, 3]
    for i, fmt in enumerate(chart["labels"]):
        s_b, e_b, m_b = specs[fmt][0], specs[fmt][1], specs[fmt][2]
        assert chart["series"][0]["values"][i] == s_b
        assert chart["series"][1]["values"][i] == e_b
        assert chart["series"][2]["values"][i] == m_b
    print("[IEEE 754 & Chart] Especificações e gráfico de bits conferem exatamente.")


def test_worked_example_swamping() -> None:
    """Valida Exemplo 15.1: swamping em BF16 puro vs. peso mestre FP32."""
    assert math.isclose(2.0 ** -7, 0.0078125, abs_tol=1e-12)
    assert math.isclose(2.0 ** -8, 0.00390625, abs_tol=1e-12)
    assert math.isclose(2.0 ** -24, 5.960464e-8, rel_tol=1e-5)
    assert math.isclose(2.0 ** -10, 9.765625e-4, rel_tol=1e-5)

    w_bf16 = torch.tensor(1.0, dtype=torch.bfloat16)
    w_master = torch.tensor(1.0, dtype=torch.float32)
    for _ in range(1000):
        w_bf16 = (w_bf16 - torch.tensor(1e-4, dtype=torch.bfloat16)).to(torch.bfloat16)
        w_master = w_master - 1e-4
    assert w_bf16.item() == 1.0
    assert math.isclose(w_master.item(), 0.9, abs_tol=1e-4)
    assert math.isclose(w_master.to(torch.bfloat16).item(), 0.8984375, abs_tol=1e-6)
    print("[Exemplo 15.1] Swamping em BF16 e acumulação em FP32 OK.")


def test_worked_example_mup() -> None:
    """Valida Exemplo 15.2: transferência zero-shot de d0=256 para d=4096 (AdamW)."""
    d0, d = 256, 4096
    s = d / d0
    eta0 = 3.0e-3
    sigma0 = 1.0 / math.sqrt(d0)
    assert s == 16.0
    assert math.isclose(sigma0, 0.0625, abs_tol=1e-12)
    assert math.isclose(eta0 / s, 1.875e-4, abs_tol=1e-12)
    assert math.isclose(sigma0 / math.sqrt(s), 0.015625, abs_tol=1e-12)
    assert math.isclose(sigma0 / s, 3.90625e-3, abs_tol=1e-12)
    print("[Exemplo 15.2] Transferência muP d0=256 -> d=4096 OK.")


def test_ex_15_1() -> None:
    """Valida Exercício 1 (warmup): ULP em w=0.5 e subnormal g=2e-6 em FP16."""
    assert math.isclose(2.0 ** -8, 0.00390625, abs_tol=1e-12)
    assert math.isclose(2.0 ** -9, 1.953125e-3, abs_tol=1e-12)
    assert math.isclose(2.0 ** -11, 4.8828125e-4, abs_tol=1e-12)
    assert math.isclose(2.0 ** -12, 2.44140625e-4, abs_tol=1e-12)

    g = 2.0e-6
    g_fp16 = torch.tensor(g, dtype=torch.float16).item()
    assert math.isclose(g_fp16, 34.0 * (2.0 ** -24), rel_tol=1e-6)
    rel_err = abs(g_fp16 - g) / g
    assert math.isclose(rel_err, 0.01328, abs_tol=2e-4)

    s_scale = 1024.0
    g_unscaled = torch.tensor(g * s_scale, dtype=torch.float16).item() / s_scale
    rel_err_scaled = abs(g_unscaled - g) / g
    assert rel_err_scaled < 3e-4
    print("[Exercício 15.1] ULP(0.5) e subnormal FP16 com/sem loss scaling OK.")


def test_ex_15_2() -> None:
    """Valida Exercício 2 (fading): z-loss e gradiente restaurador."""
    lam = 1e-4
    z0 = torch.tensor([0.0, 2.0, 0.0], dtype=torch.float64, requires_grad=True)
    z1 = torch.tensor([10.0, 12.0, 10.0], dtype=torch.float64, requires_grad=True)

    p0 = torch.softmax(z0, dim=0)
    p1 = torch.softmax(z1, dim=0)
    assert torch.allclose(p0, p1, atol=1e-12)

    logz0 = torch.logsumexp(z0, dim=0)
    logz1 = torch.logsumexp(z1, dim=0)
    assert math.isclose(logz0.item(), 2.239545, abs_tol=1e-5)
    assert math.isclose(logz1.item(), 12.239545, abs_tol=1e-5)

    lz0 = lam * (logz0 ** 2)
    lz1 = lam * (logz1 ** 2)
    assert math.isclose(lz0.item(), 5.01556e-4, rel_tol=1e-4)
    assert math.isclose(lz1.item(), 1.49806e-2, rel_tol=1e-4)
    assert math.isclose(lz1.item() / lz0.item(), 29.868, rel_tol=1e-3)

    lz0.backward()
    lz1.backward()
    assert torch.allclose(z0.grad, 2.0 * lam * logz0.detach() * p0.detach(), atol=1e-12)
    assert torch.allclose(z1.grad, 2.0 * lam * logz1.detach() * p1.detach(), atol=1e-12)
    assert math.isclose(z0.grad.sum().item(), 2.0 * lam * logz0.item(), abs_tol=1e-12)
    assert math.isclose(z1.grad.sum().item(), 2.0 * lam * logz1.item(), abs_tol=1e-12)
    print("[Exercício 15.2] z-loss e gradiente exato OK.")


def test_ex_15_3() -> None:
    """Valida Exercício 3 (engineering): transferência muP (s=8) e integral WSD vs. cosseno."""
    s = 4096 / 512
    assert s == 8.0
    eta0 = 2.0e-3
    assert math.isclose(eta0 / s, 2.5e-4, abs_tol=1e-12)

    wsd_avg = 0.5 * 0.02 + 1.0 * 0.83 + 0.5 * 0.15
    cos_avg = 0.5 * 0.02 + 0.5 * 0.98
    assert math.isclose(wsd_avg, 0.915, abs_tol=1e-12)
    assert math.isclose(cos_avg, 0.500, abs_tol=1e-12)
    assert math.isclose(wsd_avg / cos_avg, 1.83, abs_tol=1e-12)
    print("[Exercício 15.3] Plano muP + WSD vs. cosseno OK.")


def test_ex_15_4() -> None:
    """Valida Exercício 4 (proof): limitante de QK-Norm e piso de entropia H_min."""
    torch.manual_seed(0)
    for dk in [4, 16, 64, 128]:
        q = torch.randn(50, dk, dtype=torch.float64)
        k = torch.randn(50, dk, dtype=torch.float64)
        q_norm = q / q.pow(2).mean(dim=-1, keepdim=True).sqrt()
        k_norm = k / k.pow(2).mean(dim=-1, keepdim=True).sqrt()
        assert torch.allclose(q_norm.norm(dim=-1), torch.full((50,), math.sqrt(dk), dtype=torch.float64))
        scores = (q_norm * k_norm).sum(dim=-1) / math.sqrt(dk)
        assert float(scores.abs().max()) <= math.sqrt(dk) + 1e-12

    m_bound = 2.0
    t_keys = 4
    p_max = 1.0 / (1.0 + (t_keys - 1) * math.exp(-2.0 * m_bound))
    p_other = (1.0 - p_max) / (t_keys - 1)
    h_min = -(p_max * math.log(p_max) + (t_keys - 1) * p_other * math.log(p_other))
    assert math.isclose(p_max, 0.94791, abs_tol=1e-4)
    assert math.isclose(p_other, 0.01736, abs_tol=1e-4)
    assert math.isclose(h_min, 0.26183, abs_tol=1e-4)
    print("[Exercício 15.4] Cauchy-Schwarz em QK-Norm e H_min OK.")


def test_ex_15_5() -> None:
    """Valida Exercício 5 (interleaved): escala 1/d_k vs. 1/sqrt(d_k) após correlação."""
    for dk in [64, 256, 1024]:
        q = torch.ones(dk, dtype=torch.float64)
        k = torch.ones(dk, dtype=torch.float64)
        score_sqrt = float(torch.dot(q, k) / math.sqrt(dk))
        score_mup = float(torch.dot(q, k) / dk)
        assert math.isclose(score_sqrt, math.sqrt(dk), abs_tol=1e-12)
        assert math.isclose(score_mup, 1.0, abs_tol=1e-12)
    print("[Exercício 15.5] Escala 1/d_k em atenção sob muP OK.")


def test_yaml_and_codewalks() -> None:
    """Valida integridade YAML, citações, annotations.lines e execução dos codewalks."""
    book_root = Path(__file__).resolve().parent.parent
    cap_path = book_root / "chapters" / "cap15.yaml"
    refs_path = book_root / "references.yaml"

    data = yaml.safe_load(cap_path.read_text(encoding="utf-8"))
    refs_data = yaml.safe_load(refs_path.read_text(encoding="utf-8"))
    valid_refs = {r["id"] for r in refs_data["references"]}

    assert data["id"] == "cap15"
    assert data["status"] == "rascunho"
    assert data["reading_time_min"] == 14

    ctrl_re = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
    cite_re = re.compile(r"@([a-zA-Z0-9_-]+)")
    seen_ids = set()

    def walk(obj: object) -> None:
        if isinstance(obj, str):
            assert not ctrl_re.search(obj), f"Controle ASCII detectado: {obj!r}"
            for key in cite_re.findall(obj):
                assert key in valid_refs, f"Chave bibliográfica inexistente: {key}"
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
        elif isinstance(obj, dict):
            if "id" in obj and isinstance(obj["id"], str) and obj.get("type"):
                bid = obj["id"]
                assert bid.startswith("cap15-"), f"ID sem prefixo cap15-: {bid}"
                assert bid not in seen_ids, f"ID duplicado: {bid}"
                seen_ids.add(bid)
            if "cite" in obj and isinstance(obj["cite"], str):
                assert obj["cite"] in valid_refs, f"cite inexistente: {obj['cite']}"
            for val in obj.values():
                walk(val)

    walk(data)
    exercises = [b for b in data["blocks"] if b.get("type") == "exercise"]
    assert [e["level"] for e in exercises] == ["warmup", "fading", "engineering", "proof", "interleaved"]
    assert [e["number"] for e in exercises] == [1, 2, 3, 4, 5]

    codewalk_count = 0
    for block in data["blocks"]:
        if block.get("type") == "codewalk" and block.get("executable") is True:
            code = block["code"]
            n_lines = len(code.splitlines())
            for ann in block.get("annotations", []):
                for part in ann["lines"].split(","):
                    if "-" in part:
                        a, b = map(int, part.split("-"))
                        assert 1 <= a <= b <= n_lines, f"Range inválido {part} (total {n_lines})"
                    else:
                        a = int(part)
                        assert 1 <= a <= n_lines, f"Linha inválida {a} (total {n_lines})"
            res = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"Codewalk {block.get('id')} falhou:\n{res.stderr}"
            print(f"[Codewalk {block.get('id')}]\n{res.stdout.strip()}")
            codewalk_count += 1
    assert codewalk_count >= 1
    print(f"[YAML cap15] Íntegro: {len(seen_ids)} IDs únicos, 5 exercícios e {codewalk_count} codewalk(s) OK.")


if __name__ == "__main__":
    test_ieee754_and_chart()
    test_worked_example_swamping()
    test_worked_example_mup()
    test_ex_15_1()
    test_ex_15_2()
    test_ex_15_3()
    test_ex_15_4()
    test_ex_15_5()
    test_yaml_and_codewalks()
    print("OK: todas as verificações do Capítulo 15 passaram.")
