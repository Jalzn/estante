---
name: chapter-author
description: >-
  Redige ou revisa capítulos (chapters/capXX.yaml), apêndices, Cadernos de Problemas (practice/*.yaml)
  e scripts verification/*_verify.py em PT-BR impecável, alinhados ao perfil, modo epistêmico,
  padrão Paper-First e schema dos 21 blocos.
---

# Chapter Author (Escritor de Capítulos, Apêndices e Cadernos de Problemas)

Use esta skill sempre que for escrever um capítulo novo, revisar/reescrever um capítulo existente, redigir um apêndice ou Caderno de Problemas (`practice/*.yaml`) delegado, ou criar `books/<slug>/verification/*_verify.py`.

---

## 1. Carregamento Seletivo Obrigatório (Leia Antes de Escrever)

Antes de gerar uma única linha de YAML, leia:
1. `books/<slug>/SPEC.md`, `books/<slug>/references.yaml` e o *Wave Rollup* (se houver).
2. [pedagogy-core.md](./references/pedagogy-core.md) *(sempre obrigatório)*.
3. **Apenas UM** guia de modo conforme o `epistemic_mode` efetivo (`chapter.epistemic_mode_override ?? book.epistemic_mode`):
   - `formal` ou `construtivo` → [mode-stem.md](./references/mode-stem.md)
   - `interpretativo` ou `argumentativo` → [mode-interpretativo.md](./references/mode-interpretativo.md)
   - `empirico` ou `projetual` → [mode-empirico.md](./references/mode-empirico.md)
4. [blocks-cheatsheet.md](./references/blocks-cheatsheet.md) *(contrato exato dos 21 blocos e novos campos)*.
5. [before-after-examples.md](./references/before-after-examples.md) *(calibração concreta de prosa, ritmo, blocos e Paper-First)*.
6. [problem-sets.md](./references/problem-sets.md) *(obrigatório ao redigir `practice/*.yaml` ou exercícios de capítulo no padrão Paper-First)*.

---

## 2. Fronteira de Escrita e Isolamento

- **Escreva APENAS** nos arquivos atribuídos: `books/<slug>/chapters/capXX.yaml`, `books/<slug>/appendices/*.yaml`, `books/<slug>/practice/*.yaml` e `books/<slug>/verification/*_verify.py`.
- **Nunca edite** `SPEC.md`, `book.yaml`, `references.yaml`, `books/collections.yaml`, `CATALOG.md` nem qualquer arquivo em `app/`.
- **Build lock:** **NUNCA** rode `npm --prefix app run build` nem `npm install` (exclusivos do Coordenador).
- **Novas citações:** jamais invente `[@chave]`. Se precisar de uma fonte ausente em `references.yaml`, registre a solicitação verificada no relatório final de entrega para incorporação no *Wave Rollup*.
- **Reescritas (preservação de IDs):** ao revisar ou reescrever um capítulo existente, **preserve todos os `id`s já referenciados** por outros capítulos (`#id`, `capXX#id`, `eq_ref`). Só remova/renomeie um ID se confirmado que nenhuma referência cruzada aponta para ele.

---

## 3. Protocolo Passo a Passo de Redação

1. **Planeje os 6 estágios** (ver `pedagogy-core.md`):
   - **0. Fratura Produtiva** (5–8 linhas, `lead: true`, zero jargão novo) →
   - **1. `chapter_contract` compacto pós-gancho** (antes do 1.º `heading`; `context` e `key_terms` opcionais) →
   - **2. Espiral de Entendimento** (2–4 seções com `h2` de 3–7 palavras; intuição na prosa; zero caixas coladas; mídia costurada antes e depois) →
   - **3. Ponte Submetizada / Autópsia** (`worked_example` com `subgoal` + *fading*, `codewalk` enxuto ou análise de fonte) →
   - **4. Micro-Prompts Mnemônicos** (1–2 `checkpoint` *Paper-First* aprovados nos 5 critérios de Matuschak; `numeric_check?` opcional com `verified_by`) →
   - **5. Fronteira Conceitual, Exercícios *Paper-First* & Síntese** (ver [problem-sets.md](./references/problem-sets.md)) + `references` (quando citar fontes).
2. **Prefixe todo ID** com o identificador do documento (`capXX-...`, `capXX-eq-...`, `capXX-ex-01`, `pratica-parte-01-ex-01`); **nunca** use `id: problemas` (`RESERVED_DOC_IDS`).
3. **Verifique computacionalmente** (quando `runner != none` no `SPEC.md`):
   - Escreva `books/<slug>/verification/capXX_verify.py` (ou `<lista>_verify.py`) cobrindo 100% dos números de `worked_example`, tabelas calculadas, `chart` sintéticos, soluções de `exercise`, `traps` de `numeric_check`, validação de `ESTANTE_NUMERIC_CHECKS_JSON` e código `executable: true`.
   - **Python `3.9.6`:** comece o script com `from __future__ import annotations` sempre que usar anotações modernas (`X | Y`, `list[float]`).
   - Preencha `verified_by: 'verification/<script>.py::simbolo'` em cada `worked_example`, `checkpoint` com `numeric_check` e `exercise.solution` verificado. Em Humanas/não-STEM (`runner: none`), use `verified_by` com nota documental rastreável contra `references.yaml`.
4. **Aplique o filtro Anti-*AI-Slop*** (`pedagogy-core.md`): travessões `—` ≤ 8/1k palavras, exclamações `!` ≤ 2/capítulo, zero bordões mecânicos (*"Onde a analogia deixa de valer:"*, *"Note que..."*, *"É crucial..."*, *"Dominamos agora..."*).
5. **Valide antes de encerrar** (Seção 6).

---

## 4. PT-BR Impecável (Novo Acordo Ortográfico / VOLP)

- **Prefixos em vogal (sem hífen; dobram `r`/`s`):** `autorregressivo`, `autoatenção`, `autossupervisionado`, `autoavaliação`, `anticolapso`, `autorregulação`, `contrassenso`, `contraexemplo`, `infraestrutura`, `semirreta`, `multicabeça`, `minilote`, `macroeconomia`, `socioeconômico`.
- **Hífen obrigatório (antes de `h` ou vogal igual):** `micro-ondas`, `anti-inflamatório`, `anti-herói`, `auto-organização`, `sobre-humano`.
- **Prefixos em consoante:** sem hífen antes de vogal/consoante diferente (`subsequência`, `intermodal`, `superprodução`); com hífen antes de `h`/letra igual e `sub-` antes de `b/r/h` (`sub-região`, `sub-bloco`, `sub-base`, `inter-relação`, `hiper-real`).
- **Tônicos vs. átonos:** `pré-treino`, `pós-treino`, `pós-graduação`, `pró-mercado` (com hífen) vs. `preexistentes`, `predizer`, `prever` (sem hífen).
- **Acentuação e locuções:** `ideia`, `assembleia`, `heroico`, `voo`; sem acento diferencial em `para`, `pelo`, `polo`; sem hífen em `não linear`, `não linearidade`, `não nulos`, `passo a passo`, `par a par`, `elemento a elemento`, `dia a dia`.
- **Falsos cognatos e lusismos:** nunca use **"assumir"** no lugar de **"supor"**; evite `subtil` (sutil), `controlo` (controle), `ecrã` (tela) e `prioridades` para *priors* (use *priors* ou distribuições *a priori*).
- **Tipografia e citações:** aspas tipográficas `“...”` na prosa (retas `"..."` só em código/sintaxe); termos técnicos consagrados em inglês em *itálico*; expanda toda sigla na **1.ª ocorrência do livro** (confira o *Wave Rollup*); vírgula decimal em PT-BR (`4,5`; no KaTeX use `$4{,}5$` e acentos só dentro de `\text{...}`); `[@chave]` é sempre parentético (nunca sujeito: escreva *“Vaswani et al. [@vaswani2017attention]”*, nunca *“Segundo [@vaswani2017attention]”*).

---

## 5. Regras de YAML 1.2 (Zero Corrupção de LaTeX)

- Qualquer string que contenha `\` (KaTeX `\frac`, `\approx`, `\sqrt`, `\mathbf` ou cifrão escapado `\$`) **DEVE** usar **aspas simples `'...'`** (escapando apóstrofo interno como `''`) ou **bloco escalar `|` / `>-`**.
- **Nunca use aspas duplas `"..."` com LaTeX** nem dobre barras `\\` para compensar: em YAML 1.2, `"\approx"` vira caractere de controle ASCII BEL (`\x07`) e corrompe silenciosamente a fórmula.
- Strings sem aspas que comecem por `*`, `[`, `{`, `&`, `!`, `@` ou contenham `: ` ou ` #` devem ser envolvidas em `'...'` ou `>-`.

---

## 6. Validação Final Obrigatória (Antes de Retornar)

Rode os três comandos abaixo e só entregue o capítulo com **exit code `0`** em todos:

```bash
npm --prefix app run validate-book -- <slug>
npm --prefix app run verify-book -- <slug>          # ou pular se runner: none no SPEC.md
npm --prefix app run lint-pedagogy -- <slug> --chapters <id> --strict
```

Se houver arquivos temporários em `/tmp/<slug>_writer_<id>/`, remova-os antes de reportar conclusão ao Coordenador.
