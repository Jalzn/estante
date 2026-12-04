"""Script de verificacao computacional do Capitulo 15 (Compreensao de Video).

Valida 100% dos calculos da Proposicao 15.1, do grafico cap15-chart-video-kv,
da tabela comparativa, dos Exemplos 15.1 e 15.2, dos checkpoints,
das solucoes dos 5 exercicios e de todos os codewalks executable: true em cap15.yaml.
"""

from pathlib import Path
import math
import subprocess
import sys

import torch
import yaml


CHAPTER_PATH = Path(__file__).resolve().parent.parent / "chapters" / "cap15.yaml"

# Constantes exatas do perfil-vlm-7b
LAYERS = 32
D_MODEL = 4096
H_Q = 32
H_KV = 8
D_K = 128
D_KV = H_KV * D_K  # 1024
D_FF = 14336
BYTES_BF16 = 2
KV_BYTES_PER_TOK = 2 * LAYERS * H_KV * D_K * BYTES_BF16  # 131072 B = 128 KiB
LIN_FLOPS_PER_TOK = LAYERS * (4 * D_MODEL * D_MODEL + 4 * D_MODEL * D_KV + 6 * D_MODEL * D_FF)
N_STAR = 2 * D_MODEL + 2 * D_KV + 3 * D_FF


def kv_gib(n_tokens: float) -> float:
    return (n_tokens * KV_BYTES_PER_TOK) / (1024.0 ** 3)


def prefill_tflops(n_tokens: float) -> tuple:
    lin = (n_tokens * LIN_FLOPS_PER_TOK) / 1e12
    attn = (2.0 * LAYERS * (n_tokens ** 2) * D_MODEL) / 1e12
    return lin, attn, lin + attn


def verify_constants_and_chart() -> None:
    """Valida m_KV, N*, tabela comparativa e os 21 pontos do grafico cap15-chart-video-kv."""
    assert KV_BYTES_PER_TOK == 131072
    assert KV_BYTES_PER_TOK / 1024.0 == 128.0
    assert (1024 ** 3) // KV_BYTES_PER_TOK == 8192
    assert LIN_FLOPS_PER_TOK == 13958643712
    assert N_STAR == 53248

    doc = yaml.safe_load(CHAPTER_PATH.read_text(encoding="utf-8"))
    chart = next(b for b in doc["blocks"] if b.get("id") == "cap15-chart-video-kv")
    assert "y_unit" not in chart, "y_unit deve estar omitido para evitar corte no eixo Y"
    mins = [1, 5, 10, 15, 20, 25, 30]
    assert chart["labels"] == [f"{m} min" for m in mins]
    rates = [729, 196, 98]
    assert len(chart["series"]) == 3
    for rate, serie in zip(rates, chart["series"]):
        expected = [round(kv_gib(60 * m * rate), 2) for m in mins]
        assert serie["values"] == expected, (
            f"Mismatch chart rate={rate}: yaml={serie['values']}, expected={expected}"
        )

    # Tabela 30 min com pooling 4x4 (24.5 tok/s -> 44100 tokens -> 5.38 GiB)
    assert int(30 * 60 * 24.5) == 44100
    assert math.isclose(kv_gib(44100), 5.3833, abs_tol=1e-3)


def verify_ex_trab_15_1() -> None:
    """Valida Exemplo 15.1: M-RoPE em segundos fisicos (0.5 fps vs 2 fps)."""
    t0 = 10
    r_base = 2.0
    pt = 2
    # 0.5 fps -> F'=2
    t_slow = [t0 + math.floor((k * pt / 0.5) * r_base) for k in range(2)]
    assert t_slow == [10, 18]
    # 2.0 fps -> F'=6
    t_fast = [t0 + math.floor((k * pt / 2.0) * r_base) for k in range(6)]
    assert t_fast == [10, 12, 14, 16, 18, 20]
    # Evento em tau = 4.0 s: k=1 (lento) e k=4 (rapido) tem ambos t=18
    assert t_slow[1] == 18 and t_fast[4] == 18
    # Proxima posicao de texto com H_m = W_m = 14
    max_spatial = t0 + 14 - 1
    assert max(max(t_slow), max_spatial) + 1 == 24
    assert max(max(t_fast), max_spatial) + 1 == 24


def verify_ex_trab_15_2() -> None:
    """Valida Exemplo 15.2: orcamento completo de 10 min a 1 fps no perfil-vlm-7b."""
    n_raw, n_merge, n_tub = 600 * 729, 600 * 196, 600 * 98
    assert (n_raw, n_merge, n_tub) == (437400, 117600, 58800)

    assert math.isclose(kv_gib(n_raw), 53.39, abs_tol=0.01)
    assert math.isclose(kv_gib(n_merge), 14.36, abs_tol=0.01)
    assert math.isclose(kv_gib(n_tub), 7.18, abs_tol=0.01)

    lin_r, attn_r, tot_r = prefill_tflops(n_raw)
    lin_m, attn_m, tot_m = prefill_tflops(n_merge)
    lin_t, attn_t, tot_t = prefill_tflops(n_tub)

    assert math.isclose(lin_r, 6105.51, abs_tol=0.02)
    assert math.isclose(attn_r, 50153.07, abs_tol=0.02)
    assert math.isclose(tot_r, 56258.58, abs_tol=0.02)

    assert math.isclose(lin_m, 1641.54, abs_tol=0.02)
    assert math.isclose(attn_m, 3625.39, abs_tol=0.02)
    assert math.isclose(tot_m, 5266.93, abs_tol=0.02)

    assert math.isclose(lin_t, 820.77, abs_tol=0.02)
    assert math.isclose(attn_t, 906.35, abs_tol=0.02)
    assert math.isclose(tot_t, 1727.12, abs_tol=0.02)

    assert math.isclose(attn_r / attn_t, 55.34, abs_tol=0.01)
    assert math.isclose(tot_r / tot_t, 32.57, abs_tol=0.01)


def verify_ex_cap15_01() -> None:
    """Valida Exercicio 1: 8 min a 2 fps com tubelets + merge."""
    F = 8 * 60 * 2
    F_p = F // 2
    N = F_p * 196
    assert (F, F_p, N) == (960, 480, 94080)
    assert math.isclose(kv_gib(N), 11.4844, abs_tol=1e-4)


def verify_ex_cap15_02() -> None:
    """Valida Exercicio 2: cruzamento N* em minutos para cada regime."""
    assert math.isclose(N_STAR / (60.0 * 729.0), 1.22, abs_tol=0.01)
    assert math.isclose(N_STAR / (60.0 * 196.0), 4.53, abs_tol=0.01)
    assert math.isclose(N_STAR / (60.0 * 98.0), 9.06, abs_tol=0.01)
    assert N_STAR // 2 == 26624
    assert math.isclose((N_STAR / 2.0) / (60.0 * 98.0), 4.53, abs_tol=0.01)


def verify_ex_cap15_03() -> None:
    """Valida Exercicio 3: projeto SlowFast para 60 min em 56 GiB de KV cache."""
    n_max = 56 * 8192
    assert n_max == 458752
    n_slow = int(3600 * 0.1) * 196
    n_fast = int(3600 * 1.0 // 2) * 49
    n_tot = n_slow + n_fast
    assert (n_slow, n_fast, n_tot) == (70560, 88200, 158760)
    assert n_tot <= n_max
    mem = kv_gib(n_tot)
    margin = 56.0 - mem
    assert math.isclose(mem, 19.38, abs_tol=0.01)
    assert math.isclose(margin, 36.62, abs_tol=0.01)
    # Comparacao com 98 tok/s uniforme
    assert 3600 * 98 == 352800
    assert math.isclose(kv_gib(352800), 43.07, abs_tol=0.01)
    assert math.isclose(352800 / n_tot, 2.22, abs_tol=0.01)


def verify_ex_cap15_04() -> None:
    """Valida Exercicio 4: desalinhamento M-RoPE e colisao em 8 fps."""
    pt = 2
    dur = 20.0
    assert int(dur * 0.5 / pt) == 5
    assert int(dur * 2.0 / pt) == 20
    assert int(dur * 4.0 / pt) == 40
    # M-RoPE absoluto (r_base=2)
    assert math.floor(dur * 2.0) == 40
    # Colisao em 8 fps com r_base=2: k=0 e k=1 mapeiam ambos para 0
    t_8fps = [math.floor((k * pt / 8.0) * 2.0) for k in range(4)]
    assert t_8fps == [0, 0, 1, 1]


def verify_ex_cap15_05() -> None:
    """Valida Exercicio 5 (intercalado): modular continuo vs early-fusion discreto (5 min, 2 fps)."""
    F = 5 * 60 * 2
    assert F == 600
    n_a = (F // 2) * 196
    n_b = (F // 4) * (48 * 48)
    assert (n_a, n_b) == (58800, 345600)
    assert math.isclose(kv_gib(n_a), 7.18, abs_tol=0.01)
    assert math.isclose(kv_gib(n_b), 42.1875, abs_tol=1e-4)
    ratio = n_b / n_a
    assert math.isclose(ratio, 288.0 / 49.0, rel_tol=1e-12)
    assert math.isclose(ratio, 5.88, abs_tol=0.01)
    assert math.isclose(ratio ** 2, 34.55, abs_tol=0.01)


def verify_codewalks() -> None:
    """Extrai e executa todos os blocos codewalk executable: true em cap15.yaml."""
    doc = yaml.safe_load(CHAPTER_PATH.read_text(encoding="utf-8"))
    found = 0
    for block in doc["blocks"]:
        if block.get("type") == "codewalk" and block.get("executable") is True:
            found += 1
            code = block["code"]
            n_lines = len(code.splitlines())
            for ann in block.get("annotations", []):
                for part in ann["lines"].split(","):
                    bounds = [int(x) for x in part.split("-")]
                    assert all(1 <= b <= n_lines for b in bounds), (
                        f"Linha fora do intervalo em {block.get('id')}: {ann['lines']} (total={n_lines})"
                    )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                check=True,
            )
            print(f"[codewalk {block.get('id')}] {proc.stdout.strip()}")
    assert found >= 1


def main() -> None:
    verify_constants_and_chart()
    verify_ex_trab_15_1()
    verify_ex_trab_15_2()
    verify_ex_cap15_01()
    verify_ex_cap15_02()
    verify_ex_cap15_03()
    verify_ex_cap15_04()
    verify_ex_cap15_05()
    verify_codewalks()
    print("cap15_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO.")


if __name__ == "__main__":
    main()
