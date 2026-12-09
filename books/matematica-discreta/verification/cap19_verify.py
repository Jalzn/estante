from __future__ import annotations

import json
import os
from collections import deque
from fractions import Fraction


def edmonds_karp(
    capacidades: dict[str, dict[str, int]],
    s: str,
    t: str,
) -> tuple[int, set[str], set[str], int, list[tuple[list[str], int]], dict[str, dict[str, int]]]:
    """Executa Edmonds-Karp (BFS em G_f) com ordenação determinística de vizinhos.

    Retorna (fluxo_max, corte_S, corte_T, iteracoes, historico_caminhos, fluxo_por_aresta).
    """
    nos: set[str] = {s, t}
    for u, viz in capacidades.items():
        nos.add(u)
        for v in viz:
            nos.add(v)

    residual: dict[str, dict[str, int]] = {u: {} for u in nos}
    fluxo: dict[str, dict[str, int]] = {u: {} for u in nos}
    for u, viz in capacidades.items():
        for v, cap in viz.items():
            residual[u][v] = residual[u].get(v, 0) + cap
            residual[v].setdefault(u, 0)
            fluxo[u][v] = 0

    fluxo_max = 0
    iteracoes = 0
    historico: list[tuple[list[str], int]] = []

    while True:
        pai: dict[str, str | None] = {s: None}
        fila: deque[str] = deque([s])
        while fila and t not in pai:
            u = fila.popleft()
            for v in sorted(residual[u]):
                if v not in pai and residual[u][v] > 0:
                    pai[v] = u
                    fila.append(v)
        if t not in pai:
            break

        caminho: list[str] = []
        v = t
        gargalo = 10**18
        while v != s:
            u = pai[v]
            assert u is not None
            caminho.append(v)
            gargalo = min(gargalo, residual[u][v])
            v = u
        caminho.append(s)
        caminho.reverse()

        for u, w in zip(caminho, caminho[1:]):
            residual[u][w] -= gargalo
            residual[w][u] = residual[w].get(u, 0) + gargalo
            if w in capacidades.get(u, {}):
                fluxo[u][w] += gargalo
            else:
                fluxo[w][u] -= gargalo

        fluxo_max += gargalo
        iteracoes += 1
        historico.append((caminho, gargalo))

    corte_S = set(pai.keys())
    corte_T = nos - corte_S
    return fluxo_max, corte_S, corte_T, iteracoes, historico, fluxo


def capacidade_corte(
    capacidades: dict[str, dict[str, int]],
    corte_S: set[str],
    corte_T: set[str],
) -> int:
    """Calcula c(S, T) somando apenas capacidades das arestas que saem de S para T."""
    total = 0
    for u in corte_S:
        for v, cap in capacidades.get(u, {}).items():
            if v in corte_T:
                total += cap
    return total


def fluxo_liquido_corte(
    fluxo: dict[str, dict[str, int]],
    corte_S: set[str],
    corte_T: set[str],
) -> int:
    """Calcula f(S, T) = soma(S -> T) - soma(T -> S)."""
    ida = 0
    volta = 0
    for u, viz in fluxo.items():
        for v, val in viz.items():
            if u in corte_S and v in corte_T:
                ida += val
            elif u in corte_T and v in corte_S:
                volta += val
    return ida - volta


def verificar_conservacao(
    capacidades: dict[str, dict[str, int]],
    fluxo: dict[str, dict[str, int]],
    s: str,
    t: str,
) -> int:
    """Valida 0 <= f(u,v) <= c(u,v), conservação nos nós intermediários e retorna |f|."""
    nos: set[str] = {s, t}
    for u, viz in capacidades.items():
        nos.add(u)
        for v, cap in viz.items():
            nos.add(v)
            val = fluxo.get(u, {}).get(v, 0)
            assert 0 <= val <= cap, f"Violação de capacidade em ({u},{v}): {val} fora de [0, {cap}]"

    for v in nos - {s, t}:
        entrada = sum(fluxo.get(u, {}).get(v, 0) for u in nos)
        saida = sum(fluxo.get(v, {}).get(w, 0) for w in nos)
        assert entrada == saida, f"Conservação violada em {v}: entra {entrada}, sai {saida}"

    valor_s = sum(fluxo.get(s, {}).get(v, 0) for v in nos) - sum(fluxo.get(v, {}).get(s, 0) for v in nos)
    valor_t = sum(fluxo.get(u, {}).get(t, 0) for u in nos) - sum(fluxo.get(t, {}).get(u, 0) for u in nos)
    assert valor_s == valor_t
    return valor_s


def rede_diamante(cap_c: int) -> dict[str, dict[str, int]]:
    """Constrói a rede diamante patológica de 4 nós com aresta central de capacidade 1."""
    return {
        "s": {"u": cap_c, "v": cap_c},
        "u": {"v": 1, "t": cap_c},
        "v": {"t": cap_c},
        "t": {},
    }


def verify_motivacao_e_diamante() -> None:
    """Verifica a rede mínima de 4 nós com travamento sem aresta reversa e a rede diamante."""
    # Rede mínima de 4 nós usada na prosa para motivar a aresta reversa
    rede_min = {
        "s": {"u": 3, "v": 2},
        "u": {"v": 2, "t": 2},
        "v": {"t": 3},
        "t": {},
    }
    # Fluxo subótimo bloqueado sem arestas reversas: |f| = 4
    f_sub = {
        "s": {"u": 3, "v": 1},
        "u": {"v": 2, "t": 1},
        "v": {"t": 3},
        "t": {},
    }
    assert verificar_conservacao(rede_min, f_sub, "s", "t") == 4
    # Fluxo ótimo com aresta reversa (v, u)
    fmax, cs, ct, _, _, f_opt = edmonds_karp(rede_min, "s", "t")
    assert fmax == 5
    assert verificar_conservacao(rede_min, f_opt, "s", "t") == 5
    assert capacidade_corte(rede_min, cs, ct) == 5

    # Rede diamante patológica: Edmonds-Karp termina em 2 iterações para C = 10^6
    cap_big = 1_000_000
    g_big = rede_diamante(cap_big)
    fmax_d, cs_d, ct_d, iters_d, _, f_d = edmonds_karp(g_big, "s", "t")
    assert fmax_d == 2 * cap_big
    assert iters_d == 2
    assert capacidade_corte(g_big, cs_d, ct_d) == 2 * cap_big
    assert verificar_conservacao(g_big, f_d, "s", "t") == 2 * cap_big


def verify_chart_data() -> None:
    """Verifica todos os pontos do gráfico cap19-chart-complexidade-discreta (y_scale: log)."""
    exps = [1, 2, 3, 4, 5, 6]
    cs_vals = [10**e for e in exps]
    ff_ingenua_yaml = [20, 200, 2000, 20000, 200000, 2000000]
    ek_bfs_yaml = [2, 2, 2, 2, 2, 2]

    for idx, cap_c in enumerate(cs_vals):
        # Ford-Fulkerson alternando pela aresta central (u, v) de capacidade 1 leva 2*C iterações
        assert 2 * cap_c == ff_ingenua_yaml[idx]
        # Edmonds-Karp via BFS leva sempre exatamente 2 iterações
        g = rede_diamante(cap_c)
        fmax, cs, ct, iters, _, _ = edmonds_karp(g, "s", "t")
        assert fmax == 2 * cap_c
        assert capacidade_corte(g, cs, ct) == 2 * cap_c
        assert iters == ek_bfs_yaml[idx] == 2
        # Exigência do schema para y_scale: log
        assert ff_ingenua_yaml[idx] > 0 and ek_bfs_yaml[idx] > 0

    # Simulação explícita de Ford-Fulkerson alternando para C = 10 e C = 100
    for cap_c in (10, 100):
        f_su = f_sv = f_uv = f_ut = f_vt = 0
        steps = 0
        while f_su + f_sv < 2 * cap_c:
            if steps % 2 == 0:
                # Caminho s -> u -> v -> t (gargalo 1)
                assert cap_c - f_su >= 1 and 1 - f_uv >= 1 and cap_c - f_vt >= 1
                f_su += 1
                f_uv += 1
                f_vt += 1
            else:
                # Caminho s -> v -> u -> t usando reversa (v, u) (gargalo 1)
                assert cap_c - f_sv >= 1 and f_uv >= 1 and cap_c - f_ut >= 1
                f_sv += 1
                f_uv -= 1
                f_ut += 1
            steps += 1
        assert steps == 2 * cap_c
        assert f_su == cap_c and f_sv == cap_c and f_uv == 0 and f_ut == cap_c and f_vt == cap_c


def verify_chk_corte_direcao() -> float:
    """Checkpoint 1: capacidade do corte S = {s, a, c}, T = {b, t} com aresta de retorno (b, c)."""
    rede = {
        "s": {"a": 8, "b": 5},
        "a": {"b": 4},
        "b": {"c": 6, "t": 7},
        "c": {"t": 3},
        "t": {},
    }
    corte_S = {"s", "a", "c"}
    corte_T = {"b", "t"}
    cap = capacidade_corte(rede, corte_S, corte_T)
    assert cap == 5 + 4 + 3 == 12
    # Verificar armadilhas
    assert cap + 6 == 18  # somar aresta (b, c) de T para S
    assert cap - 6 == 6   # subtrair aresta (b, c) de T para S
    assert 5 + 4 == 9     # esquecer aresta (c, t)
    # Conferir fluxo máximo da rede para consistência (entra em b no máximo 5 + 4 = 9)
    fmax, cs, ct, _, _, _ = edmonds_karp(rede, "s", "t")
    assert fmax == 9 and capacidade_corte(rede, cs, ct) == 9 and fmax <= cap
    return float(cap)


def verify_we_edmonds_karp_reversa() -> None:
    """Exemplo 19.1: Edmonds-Karp em 6 nós usando aresta reversa (b, a) no Passo 4."""
    rede = {
        "s": {"a": 6, "c": 5},
        "a": {"b": 4, "c": 5, "d": 5},
        "b": {"t": 6},
        "c": {"b": 3},
        "d": {"t": 3},
        "t": {},
    }
    fmax, cs, ct, iters, historico, fluxo = edmonds_karp(rede, "s", "t")
    assert fmax == 9
    assert iters == 4
    assert historico == [
        (["s", "a", "b", "t"], 4),
        (["s", "a", "d", "t"], 2),
        (["s", "c", "b", "t"], 2),
        (["s", "c", "b", "a", "d", "t"], 1),
    ]
    assert cs == {"s", "c"}
    assert ct == {"a", "b", "d", "t"}
    assert capacidade_corte(rede, cs, ct) == 9
    assert fluxo_liquido_corte(fluxo, cs, ct) == 9
    assert verificar_conservacao(rede, fluxo, "s", "t") == 9
    # Conferir que o fluxo final em (a, b) caiu de 4 para 3 pelo cancelamento
    assert fluxo["a"]["b"] == 3
    assert fluxo["a"]["c"] == 0


def verify_we_hall_fluxo() -> None:
    """Exemplo 19.2: redução de emparelhamento bipartido 4x4 a rede de fluxo e violador de Hall."""
    inf_cap = 10
    rede = {
        "s": {"u1": 1, "u2": 1, "u3": 1, "u4": 1},
        "u1": {"w1": inf_cap, "w2": inf_cap},
        "u2": {"w1": inf_cap, "w2": inf_cap},
        "u3": {"w1": inf_cap, "w2": inf_cap},
        "u4": {"w2": inf_cap, "w3": inf_cap, "w4": inf_cap},
        "w1": {"t": 1},
        "w2": {"t": 1},
        "w3": {"t": 1},
        "w4": {"t": 1},
        "t": {},
    }
    fmax, cs, ct, _, _, fluxo = edmonds_karp(rede, "s", "t")
    assert fmax == 3
    assert cs == {"s", "u1", "u2", "u3", "w1", "w2"}
    assert ct == {"u4", "w3", "w4", "t"}
    assert capacidade_corte(rede, cs, ct) == 3
    assert verificar_conservacao(rede, fluxo, "s", "t") == 3
    # Certificado violador de Hall: A = S ∩ U = {u1, u2, u3}, N(A) = {w1, w2}
    conjunto_a = cs & {"u1", "u2", "u3", "u4"}
    viz_a = {w for u in conjunto_a for w in rede[u]}
    assert conjunto_a == {"u1", "u2", "u3"}
    assert viz_a == {"w1", "w2"}
    assert len(conjunto_a) == 3 > 2 == len(viz_a)

    # Passo faded: adicionando (u3, w4), surge emparelhamento completo de tamanho 4
    rede_corrigida = {u: dict(viz) for u, viz in rede.items()}
    rede_corrigida["u3"]["w4"] = inf_cap
    fmax2, cs2, ct2, _, _, _ = edmonds_karp(rede_corrigida, "s", "t")
    assert fmax2 == 4 and capacidade_corte(rede_corrigida, cs2, ct2) == 4


def verify_codewalk_and_racionais() -> None:
    """Verifica a instância de Menger do codewalk e o variante bem fundado para capacidades racionais."""
    # Instância de Menger usada no codewalk (3 caminhos aresta-disjuntos)
    rede_menger = {
        "s": {"a": 1, "b": 1, "c": 1},
        "a": {"d": 1, "b": 1},
        "b": {"e": 1, "t": 1},
        "c": {"e": 1, "d": 1},
        "d": {"t": 1},
        "e": {"t": 1},
        "t": {},
    }
    fmax, cs, ct, _, _, fluxo = edmonds_karp(rede_menger, "s", "t")
    assert fmax == 3
    assert capacidade_corte(rede_menger, cs, ct) == 3
    assert verificar_conservacao(rede_menger, fluxo, "s", "t") == 3

    # Teste do Checkpoint 2: capacidades racionais multiplicadas por MMC D dos denominadores
    caps_rac = [Fraction(1, 2), Fraction(2, 3), Fraction(3, 4)]
    d_mmc = 12
    caps_int = [c * d_mmc for c in caps_rac]
    assert all(c.denominator == 1 for c in caps_int)


def verify_ex_01() -> float:
    """Ex. 1 (warmup): conservação de fluxo, |f| = 9 e fluxo líquido f(S, T) = 9 <= 12 = c(S, T)."""
    caps = {
        "s": {"p": 6, "q": 5},
        "p": {"r": 7},
        "q": {"p": 3, "r": 4, "t": 3},
        "r": {"t": 8},
        "t": {},
    }
    fluxo = {
        "s": {"p": 4, "q": 5},
        "p": {"r": 6},
        "q": {"p": 2, "r": 1, "t": 2},
        "r": {"t": 7},
        "t": {},
    }
    val_f = verificar_conservacao(caps, fluxo, "s", "t")
    assert val_f == 9
    corte_S = {"s", "p"}
    corte_T = {"q", "r", "t"}
    assert fluxo_liquido_corte(fluxo, corte_S, corte_T) == 9
    assert capacidade_corte(caps, corte_S, corte_T) == 12
    # Fluxo máximo real da rede é 11 (ex.: 6 via s->p->r->t, 2 via s->q->r->t, 3 via s->q->t)
    fmax, cs, ct, _, _, _ = edmonds_karp(caps, "s", "t")
    assert fmax == 11 and capacidade_corte(caps, cs, ct) == 11
    # Armadilhas
    assert 5 + 6 == 11       # somou S -> T sem subtrair f(q, p) = 2
    assert 5 + 7 == 12       # informou c(S, T) em vez de |f|
    assert 11 + 2 == 13      # somou f(q, p) em vez de subtrair
    return float(val_f)


def verify_ex_02() -> float:
    """Ex. 2 (fading): Edmonds-Karp em 6 nós com aresta reversa (v2, v1) -> |f*| = 12."""
    rede = {
        "s": {"v1": 8, "v3": 6},
        "v1": {"v2": 5, "v4": 6},
        "v2": {"t": 8},
        "v3": {"v2": 5},
        "v4": {"t": 4},
        "t": {},
    }
    fmax, cs, ct, iters, historico, fluxo = edmonds_karp(rede, "s", "t")
    assert fmax == 12
    assert iters == 4
    assert historico == [
        (["s", "v1", "v2", "t"], 5),
        (["s", "v1", "v4", "t"], 3),
        (["s", "v3", "v2", "t"], 3),
        (["s", "v3", "v2", "v1", "v4", "t"], 1),
    ]
    assert cs == {"s", "v1", "v2", "v3", "v4"}
    assert ct == {"t"}
    assert capacidade_corte(rede, cs, ct) == 12
    assert verificar_conservacao(rede, fluxo, "s", "t") == 12
    assert fluxo["v1"]["v2"] == 4  # reduzido de 5 para 4 via reversa (v2, v1)
    # Armadilhas
    assert 5 + 3 + 3 == 11  # parou antes de usar a aresta reversa (v2, v1)
    assert 8 + 6 == 14      # somou c(s, v1) + c(s, v3) sem checar gargalos de saída
    return float(fmax)


def verify_ex_03() -> float:
    """Ex. 3 (variation_chain): Menger aresta-disjunto e reforço de enlace fora vs. dentro do corte."""
    rede_unit = {
        "s": {"a1": 1, "a2": 1, "a3": 1},
        "a1": {"b1": 1},
        "a2": {"a1": 1, "a3": 1},
        "a3": {"b3": 1},
        "b1": {"b2": 1, "t": 1},
        "b2": {"t": 1},
        "b3": {"b2": 1, "t": 1},
        "t": {},
    }
    fmax, cs, ct, _, _, fluxo = edmonds_karp(rede_unit, "s", "t")
    assert fmax == 2
    assert cs == {"s", "a1", "a2", "a3"}
    assert ct == {"b1", "b2", "b3", "t"}
    assert capacidade_corte(rede_unit, cs, ct) == 2
    assert verificar_conservacao(rede_unit, fluxo, "s", "t") == 2

    # (b) Cada enlace com 10 Gbps: fluxo base = 20 Gbps
    rede_10 = {u: {v: cap * 10 for v, cap in viz.items()} for u, viz in rede_unit.items()}
    fmax_10, _, _, _, _, _ = edmonds_karp(rede_10, "s", "t")
    assert fmax_10 == 20

    # Dobrar (s, a2) para 20 Gbps (fora do corte mínimo): fluxo segue 20 Gbps
    rede_fora = {u: dict(viz) for u, viz in rede_10.items()}
    rede_fora["s"]["a2"] = 20
    fmax_fora, _, _, _, _, _ = edmonds_karp(rede_fora, "s", "t")
    assert fmax_fora == 20

    # Dobrar (a1, b1) para 20 Gbps (no único corte mínimo): fluxo sobe para 30 Gbps
    rede_dentro = {u: dict(viz) for u, viz in rede_10.items()}
    rede_dentro["a1"]["b1"] = 20
    fmax_dentro, cs_d, ct_d, _, _, _ = edmonds_karp(rede_dentro, "s", "t")
    assert fmax_dentro == 30 and capacidade_corte(rede_dentro, cs_d, ct_d) == 30
    return float(fmax)


def verify_ex_04() -> None:
    """Ex. 4 (claim_eval): contraexemplos para (a) e (b) e verificação de (c)."""
    # (a) Falsa: capacidades inteiras admitem fluxo máximo fracionário (1/2)
    caps_a = {
        "s": {"u": 1, "v": 1},
        "u": {"w": 1},
        "v": {"w": 1},
        "w": {"t": 1},
        "t": {},
    }
    fmax_a, cs_a, ct_a, _, _, _ = edmonds_karp(caps_a, "s", "t")
    assert fmax_a == 1 and capacidade_corte(caps_a, cs_a, ct_a) == 1
    f_frac = {
        ("s", "u"): Fraction(1, 2),
        ("s", "v"): Fraction(1, 2),
        ("u", "w"): Fraction(1, 2),
        ("v", "w"): Fraction(1, 2),
        ("w", "t"): Fraction(1, 1),
    }
    assert f_frac[("s", "u")] + f_frac[("s", "v")] == 1
    assert f_frac[("s", "u")] == f_frac[("u", "w")]
    assert f_frac[("s", "v")] == f_frac[("v", "w")]
    assert f_frac[("u", "w")] + f_frac[("v", "w")] == f_frac[("w", "t")]

    # (b) Falsa: somar k = 2 a todas as arestas troca o corte mínimo
    caps_b = {
        "s": {"a": 5},
        "a": {"b": 2, "c": 2},
        "b": {"t": 10},
        "c": {"t": 10},
        "t": {},
    }
    s1, t1 = {"s"}, {"a", "b", "c", "t"}
    s2, t2 = {"s", "a"}, {"b", "c", "t"}
    assert capacidade_corte(caps_b, s1, t1) == 5
    assert capacidade_corte(caps_b, s2, t2) == 4
    fmax_b, cs_b, ct_b, _, _, _ = edmonds_karp(caps_b, "s", "t")
    assert fmax_b == 4 and cs_b == s2

    caps_b_shift = {u: {v: cap + 2 for v, cap in viz.items()} for u, viz in caps_b.items()}
    assert capacidade_corte(caps_b_shift, s1, t1) == 7
    assert capacidade_corte(caps_b_shift, s2, t2) == 8
    fmax_b2, cs_b2, ct_b2, _, _, _ = edmonds_karp(caps_b_shift, "s", "t")
    assert fmax_b2 == 7 and cs_b2 == s1 and capacidade_corte(caps_b_shift, cs_b2, ct_b2) == 7

    # (c) Verdadeira: multiplicar todas as capacidades por alpha = 3 escala |f*| e preserva corte mínimo
    alpha = 3
    caps_b_scaled = {u: {v: cap * alpha for v, cap in viz.items()} for u, viz in caps_b.items()}
    fmax_sc, cs_sc, ct_sc, _, _, _ = edmonds_karp(caps_b_scaled, "s", "t")
    assert fmax_sc == alpha * fmax_b == 12
    assert cs_sc == s2 and capacidade_corte(caps_b_scaled, cs_sc, ct_sc) == 12


def verify_ex_05() -> float:
    """Ex. 5 (interleaved / critique): instância bipartida 5x5 onde todo u_i tem grau >= 2, mas |f*| = 4."""
    inf_cap = 10
    rede = {
        "s": {"u1": 1, "u2": 1, "u3": 1, "u4": 1, "u5": 1},
        "u1": {"w1": inf_cap, "w2": inf_cap},
        "u2": {"w1": inf_cap, "w2": inf_cap},
        "u3": {"w1": inf_cap, "w2": inf_cap},
        "u4": {"w2": inf_cap, "w3": inf_cap, "w4": inf_cap},
        "u5": {"w4": inf_cap, "w5": inf_cap},
        "w1": {"t": 1},
        "w2": {"t": 1},
        "w3": {"t": 1},
        "w4": {"t": 1},
        "w5": {"t": 1},
        "t": {},
    }
    # Conferir que todo u_i tem grau >= 2
    for u in ("u1", "u2", "u3", "u4", "u5"):
        assert len(rede[u]) >= 2

    fmax, cs, ct, _, _, fluxo = edmonds_karp(rede, "s", "t")
    assert fmax == 4
    assert cs == {"s", "u1", "u2", "u3", "w1", "w2"}
    assert ct == {"u4", "u5", "w3", "w4", "w5", "t"}
    assert capacidade_corte(rede, cs, ct) == 4
    assert verificar_conservacao(rede, fluxo, "s", "t") == 4

    # Violador de Hall: A = {u1, u2, u3}, N(A) = {w1, w2}
    conjunto_a = cs & {"u1", "u2", "u3", "u4", "u5"}
    viz_a = {w for u in conjunto_a for w in rede[u]}
    assert conjunto_a == {"u1", "u2", "u3"}
    assert viz_a == {"w1", "w2"}
    assert len(conjunto_a) == 3 > 2 == len(viz_a)
    return float(fmax)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap19.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_motivacao_e_diamante()
    verify_chart_data()
    chk_val = verify_chk_corte_direcao()
    verify_we_edmonds_karp_reversa()
    verify_we_hall_fluxo()
    verify_codewalk_and_racionais()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    ex05_val = verify_ex_05()

    validate_env_numeric_checks({
        "cap19-chk-corte-direcao": chk_val,
        "cap19-ex-01": ex01_val,
        "cap19-ex-02": ex02_val,
        "cap19-ex-03": ex03_val,
        "cap19-ex-05": ex05_val,
    })
    print("cap19_verify.py: todas as verificacoes de cap19 passaram com sucesso.")


if __name__ == "__main__":
    main()
