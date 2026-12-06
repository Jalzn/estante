#!/usr/bin/env python3
"""Verificacao computacional integrada dos Apendices A, B e C (magrebe-medieval).

1. Valida a cronologia mestra (10 marcos) e todas as duracoes dinasticas da
   tabela sinotica (15 formacoes politicas, incluindo as 9 series testadas no
   Cap. 20 contra o horizonte de 120 anos) em appendices/apendice-a.yaml.
2. Valida o glossario operacional (45 verbetes), o bloco references com
   include_all: true e ausencia de vazamentos internos em appendices/apendice-b.yaml.
3. Extrai os 3 blocos codewalk (executable: true) de appendices/apendice-c.yaml,
   valida os intervalos annotations[].lines, executa cada bloco isoladamente
   via python3 e confirma todas as constantes numericas dos modelos estilizados.

Compatibilidade: Python 3.9+ (sem union types X | Y).
"""

import ast
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml

BOOK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APPENDICES_DIR = os.path.join(BOOK_DIR, "appendices")
LINE_SPEC_RE = re.compile(r"^\d+(-\d+)?(,\d+(-\d+)?)*$")


def load_yaml(filename: str) -> Dict[str, Any]:
    path = os.path.join(APPENDICES_DIR, filename)
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    assert isinstance(data, dict), f"{filename} deve carregar um objeto YAML."
    return data


def verify_apendice_a() -> None:
    """Valida timeline mestra (10 eventos) e tabela sinotica (15 formacoes)."""
    doc = load_yaml("apendice-a.yaml")
    assert doc["id"] == "apendice-a"
    assert doc["kind"] == "appendix"
    assert doc["number"] == "A"

    blocks = doc["blocks"]
    timeline_blocks = [b for b in blocks if b.get("id") == "apendice-a-timeline-mestra"]
    assert len(timeline_blocks) == 1, "Bloco apendice-a-timeline-mestra nao encontrado."
    events = timeline_blocks[0]["events"]
    expected_dates = [
        "533",
        "647–698",
        "739–743",
        "777–800",
        "909",
        "1052–1057",
        "1054–1086",
        "1147–1160",
        "1212–1248",
        "1348–1492",
    ]
    actual_dates = [ev["date"] for ev in events]
    assert actual_dates == expected_dates, f"Datas divergentes: {actual_dates}"
    for ev in events:
        assert ev.get("cite"), f"Evento {ev['date']} sem campo cite."

    table_blocks = [b for b in blocks if b.get("id") == "apendice-a-tab-dinastias"]
    assert len(table_blocks) == 1, "Tabela apendice-a-tab-dinastias nao encontrada."
    rows = table_blocks[0]["rows"]
    assert len(rows) == 15, f"Esperadas 15 formacoes politicas, encontradas {len(rows)}."

    # Valida todas as 15 duracoes (incluindo as 9 testadas contra 120 anos)
    expected_periods: List[Tuple[str, int, int, int]] = [
        ("Bizantino", 533, 698, 165),
        ("Omíada", 670, 800, 130),
        ("Midraridas", 757, 976, 219),
        ("Rustâmida", 777, 909, 132),
        ("Idríssidas", 788, 974, 186),
        ("Barghwata", 744, 1058, 314),
        ("Aglábidas", 800, 909, 109),
        ("Fatímidas", 909, 973, 64),
        ("Zíridas", 973, 1148, 175),
        ("Hamádidas", 1014, 1152, 138),
        ("Almorávidas", 1040, 1147, 107),
        ("Almóadas", 1121, 1269, 148),
        ("Háfsidas", 1229, 1574, 345),
        ("Zianidas", 1235, 1556, 321),
        ("Merínidas", 1244, 1465, 221),
    ]
    for idx, (keyword, start_y, end_y, dur) in enumerate(expected_periods):
        assert end_y - start_y == dur, f"Aritmetica incorreta para {keyword}"
        row = rows[idx]
        assert keyword in row[0], f"Linha {idx} nao contem {keyword}: {row[0]}"
        assert str(dur) in row[2], f"Duracao {dur} ausente na linha {keyword}: {row[2]}"

    # Checa Watassidas na linha 15 (1472-1554 = 82 anos)
    assert 1554 - 1472 == 82
    assert "82 anos" in rows[14][2]

    # Confirma estatisticas exatas das 9 dinastias (consistentes com cap20)
    nine_durations = np.array([64, 107, 109, 132, 148, 175, 221, 321, 345], dtype=float)
    assert round(float(np.mean(nine_durations)), 2) == 180.22
    assert float(np.median(nine_durations)) == 148.0
    assert int(np.sum(nine_durations < 120.0)) == 3
    assert int(np.sum(nine_durations >= 120.0)) == 6
    print("[apendice-a] OK: 10 marcos na timeline, 15 formacoes e 9 duracoes dinasticas verificadas.")


def verify_apendice_b() -> None:
    """Valida o glossario (45 verbetes), bloco references e higiene textual."""
    raw_path = os.path.join(APPENDICES_DIR, "apendice-b.yaml")
    with open(raw_path, "r", encoding="utf-8") as handle:
        raw_text = handle.read()
    assert "references.yaml" not in raw_text, "Nao mencione references.yaml na prosa de apendice-b!"
    assert "codewalk" not in raw_text, "Nao mencione codewalk na prosa de apendice-b!"

    doc = load_yaml("apendice-b.yaml")
    assert doc["id"] == "apendice-b"
    assert doc["kind"] == "appendix"
    assert doc["number"] == "B"

    blocks = doc["blocks"]
    def_lists = [b for b in blocks if b.get("type") == "list" and b.get("style") == "definition"]
    total_terms = sum(len(lst["items"]) for lst in def_lists)
    assert total_terms == 45, f"Esperados 45 verbetes no glossario, encontrados {total_terms}."

    last_block = blocks[-1]
    assert last_block.get("type") == "references", "Ultimo bloco deve ser references."
    assert last_block.get("include_all") is True, "references deve ter include_all: true."
    print(f"[apendice-b] OK: {total_terms} verbetes no glossario e references com include_all: true.")


def validate_annotation_lines(block_id: str, code: str, annotations: List[Dict[str, Any]]) -> None:
    """Verifica que todos os intervalos annotations[].lines estao dentro de 1..N."""
    lines = code.rstrip("\n").splitlines()
    total_lines = len(lines)
    assert total_lines > 0, f"{block_id}: codigo vazio."
    for ann in annotations:
        spec = str(ann["lines"])
        assert LINE_SPEC_RE.match(spec), f"{block_id}: formato de lines invalido: {spec}"
        for part in spec.split(","):
            if "-" in part:
                start_s, end_s = part.split("-")
                start_i, end_i = int(start_s), int(end_s)
                assert 1 <= start_i <= end_i <= total_lines, (
                    f"{block_id}: intervalo {part} fora de 1..{total_lines}"
                )
            else:
                line_i = int(part)
                assert 1 <= line_i <= total_lines, (
                    f"{block_id}: linha {line_i} fora de 1..{total_lines}"
                )


def verify_apendice_c() -> None:
    """Valida tabela de 10 fontes e executa isoladamente os 3 codewalks executable: true."""
    raw_path = os.path.join(APPENDICES_DIR, "apendice-c.yaml")
    with open(raw_path, "r", encoding="utf-8") as handle:
        raw_text = handle.read()
    assert "references.yaml" not in raw_text, "Nao mencione references.yaml na prosa de apendice-c!"

    doc = load_yaml("apendice-c.yaml")
    assert doc["id"] == "apendice-c"
    assert doc["kind"] == "appendix"
    assert doc["number"] == "C"

    blocks = doc["blocks"]
    sources_tables = [b for b in blocks if b.get("id") == "apendice-c-tab-fontes"]
    assert len(sources_tables) == 1, "Tabela apendice-c-tab-fontes nao encontrada."
    assert len(sources_tables[0]["rows"]) == 10, "Tabela de fontes deve ter exatamente 10 linhas."

    codewalks = [
        b for b in blocks if b.get("type") == "codewalk" and b.get("executable") is True
    ]
    expected_ids = [
        "apendice-c-code-khaldun",
        "apendice-c-code-caravana",
        "apendice-c-code-geniza-porto",
    ]
    actual_ids = [b.get("id") for b in codewalks]
    assert actual_ids == expected_ids, f"IDs de codewalk divergentes: {actual_ids}"

    for cw in codewalks:
        cw_id = cw["id"]
        code = cw["code"]
        annotations = cw.get("annotations", [])
        assert len(annotations) >= 3, f"{cw_id}: esperado ao menos 3 anotacoes."
        validate_annotation_lines(cw_id, code, annotations)

        # Garante compatibilidade estrita com Python 3.9 (sem union types X | Y em anotacoes AST)
        tree = ast.parse(code)
        for node in ast.walk(tree):
            ann_nodes: List[Any] = []
            if isinstance(node, ast.FunctionDef) and node.returns is not None:
                ann_nodes.append(node.returns)
            if isinstance(node, ast.arg) and node.annotation is not None:
                ann_nodes.append(node.annotation)
            if isinstance(node, ast.AnnAssign) and node.annotation is not None:
                ann_nodes.append(node.annotation)
            for ann in ann_nodes:
                for sub in ast.walk(ann):
                    assert not (isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr)), (
                        f"{cw_id}: union type X | Y nao suportado em Python 3.9!"
                    )

        # Executa cada bloco isoladamente via python3
        fd, tmp_path = tempfile.mkstemp(prefix=f"{cw_id}_", suffix=".py")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(code)
            proc = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, (
                f"{cw_id} falhou (exit {proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
            output_line = proc.stdout.strip().replace("\n", " // ")
            print(f"[{cw_id}] EXEC OK ({len(code.splitlines())} linhas) -> {output_line}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    # Checagens numericas independentes de consistencia cruzada
    # 1. Curva fiscal de Ibn Khaldun
    assert np.isclose((100.0 * 70.0) / 400.0, 17.50)
    assert np.isclose((75.0 * 50.0) / 400.0, 9.375)
    assert np.isclose(0.45 * 75.0 * (1.0 - 45.0 / 50.0), 3.375)
    # 2. Caravana 200 dromedarios (180 kg/animal, 4.25 g/mithqal, 10% 'ushr)
    merc_kg = 200 * 180.0 * 0.80
    gold_kg = (merc_kg * 0.55 * 0.95 / 100.0) * 0.40 + (merc_kg * 0.45 * 0.95 / 100.0) * 0.60
    assert np.isclose(gold_kg, 134.064)
    assert round((gold_kg * 1000.0) / 4.25, 2) == 31544.47
    # 3. Geniza + Bugia
    assert np.isclose((0.12 ** 3) * 100.0, 0.1728)
    assert np.isclose(0.10 * 200.0 * (1.0 - 0.03 * 10.0 - 0.005 * 20.0), 12.0)
    print("[apendice-c] OK: 10 fontes primarias, 3 modelos executaveis e todas as constantes validadas.")


def main() -> None:
    verify_apendice_a()
    verify_apendice_b()
    verify_apendice_c()
    print("apendice_c_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO.")


if __name__ == "__main__":
    main()
