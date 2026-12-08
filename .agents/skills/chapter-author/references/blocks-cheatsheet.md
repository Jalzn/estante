# Cheatsheet dos 21 Blocos Atômicos e Schema YAML (`blocks-cheatsheet.md`)

> Referência rápida e exata contra `app/src/schema/blocks.ts`. Todos os objetos usam Zod `.strict()`: **campos não listados falham em `validate-book`**.

---

## Metadados de Livro e Documento

- **`book.yaml`:** `slug`, `volume`, `domain`, `title`, `subtitle`, `description`, `language`, `profile` (`introdutorio | pratico | academico`), `epistemic_mode?` (`formal | construtivo | interpretativo | empirico | argumentativo | projetual`), `status` (`planejado | em_producao | revisado | publicado`), `version`, `tags` (min 1), `prerequisites`, `related_books?`, `collection?`, `collection_order?`, `theme` (`cover_bg`, `cover_ink`, `cover_accent`, `accent_light`, `accent_dark`, `cover_image?`, `cover_svg?` — exige ao menos um dos dois), `parts` (min 1; cada parte aceita `id`, `number`, `title`, `chapters` e `practice?` apontando para uma lista em `practice/*.yaml`), `problem_sets?` (`kebab-case[]` apontando para listas de problemas de nível de livro em `practice/*.yaml`), `appendices?`.
- **Cabeçalho de `chapters/*.yaml`, `appendices/*.yaml` e `practice/*.yaml`:** `id` (`kebab-case`, igual ao nome do arquivo), `kind` (`chapter | appendix | practice`), `number`, `title`, `summary`, `status` (`rascunho | revisado`), `reading_time_min?`, `practice_time_min?`, `covers_chapters?` (`kebab-case[]`, min 1), `profile_override?` (`introdutorio | pratico | academico | null`), `epistemic_mode_override?` (`formal | construtivo | interpretativo | empirico | argumentativo | projetual | null`), `blocks` (min 1).

---

## Whitelist de `SubBlock` (9 Tipos)

Blocos compostos (`callout.blocks`, `callout.proof.blocks`, `checkpoint.answer`, `exercise.prompt`, `exercise.hint`, `exercise.hints[].blocks`, `exercise.solution.steps`, `exercise.solution.alternative_approach.steps`, `worked_example.steps[].blocks`) aceitam **exclusivamente estes 9 tipos**:
`paragraph` *(com `lead: true` proibido)*, `list`, `formula`, `codewalk`, `table`, `diagram`, `quote`, `figure` e `chart`.

---

## Microssintaxe `InlineText` (7 Construções em Ordem de Precedência)

1. **`` `código` ``** — literal (protege `$`, `[` e `*` no interior).
2. **`$KaTeX$`** — matemática inline Pandoc (sem espaço após `$` inicial nem antes do `$` final; sem dígito logo após `$` final).
3. **`\$`** — cifrão literal escapado fora de código/math (`US\$ 100`, `R\$ 50`).
4. **`[@chave]`** — citação verificada em `references.yaml`, com localizador opcional (`[@chave, p. 42]`) e múltiplas chaves (`[@k1; @k2, § 3]`).
5. **`[texto](destino)`** — link interno (`<docId>`, `#<id>`, `<docId>#<id>`) ou URL `https://...` (**proibido** dentro de `heading.text`).
6. **`**negrito**`** — ênfase estrutural forte.
7. **`*itálico*`** — termos estrangeiros consagrados, ênfase leve ou títulos de obras.

> **Proibido em `InlineText`:** HTML cru (`<tag>`), Markdown de bloco no início da linha (`# `, `- `, `1. `, `> `, ```` ``` ````, `$$`, `---`, `|...|`), quebras de parágrafo (`\n\n`) e caracteres de controle ASCII (evite aspas duplas em YAML com `\`).

---

## Catálogo Canônico dos 21 Blocos (`BlockSchema`)

### `paragraph`
- **Campos:** `type: "paragraph"`, `text` (`InlineText`), `lead?` (`boolean`).
- **Regras:** no máximo **1** `lead: true` por documento (sempre no nível raiz; proibido em `SubBlock`).

### `heading`
- **Campos:** `type: "heading"`, `id` (`kebab-case`, obrig.), `level` (`2 | 3`), `text` (`InlineText` sem links).
- **Regras:** `level: 2` alimenta o `MarginMiniToc` (alvo: 3–7 palavras).

### `list`
- **Campos:** `type: "list"`, `style` (`"bullet" | "numbered" | "definition"`), `items` (`{title?: InlineText, text: InlineText}[]`, min 2).
- **Regras:** em `style: "definition"`, `title` é o termo definido (`<dl>`).

### `formula`
- **Campos:** `type: "formula"`, `id?`, `numbered?` (`boolean`, padrão `true` se `id` presente), `label?`, `latex` (KaTeX display puro, sem `$$`, use `|` ou `'...'`), `intuition?` (`InlineText`, tradução geométrica/operacional em 1 frase), `annotations?` (`{symbol: string, meaning: InlineText}[]`).
- **Regras:** `annotations[].symbol` é KaTeX inline cru (sem `$`).

### `codewalk`
- **Campos:** `type: "codewalk"`, `id?`, `title`, `language` (Shiki ou `"pseudocode"`), `executable` (`boolean`), `code` (bloco `|`), `annotations?` (`{lines, note, shape?, eq_ref?}[]`).
- **Regras:** `lines` casa `^\d+(-\d+)?(,\d+(-\d+)?)*$` (1-based, dentro do total de linhas); `eq_ref` segue `#<id>` ou `<docId>#<id>`.

### `table`
- **Campos:** `type: "table"`, `id?`, `caption`, `variant?` (`"data" | "comparison"`), `row_headers?` (`boolean`), `columns` (`InlineText[]`, min 1), `align?` (`("left" | "center" | "right")[]`), `rows` (`InlineText[][]`, min 1; permite célula vazia), `source?` (`InlineText`).
- **Regras:** toda linha em `rows` e `align` (se presente) deve ter exatamente `columns.length` itens.

### `diagram`
- **Campos comuns:** `type: "diagram"`, `id?`, `title`, `engine`, `credit?`, `caption`, `alt`.
- **União por `engine`:**
  - `"mermaid"`: exige `source`.
  - `"svg_asset"`: exige `src` (`assets/diagrams/...svg`), aceita `src_dark?`.
  - `"image_asset"`: exige `src` (`assets/images/...`), aceita `src_dark?`, `theme_mode?` (`"frame" | "invert" | "none"`).
  - `"react_component"`: exige `component` (registrado), aceita `props?`.

### `quote`
- **Campos:** `type: "quote"`, `id?`, `variant?` (`"epigraph" | "primary_source"`), `text` (`InlineText`), `attribution` (`InlineText`), `cite?` (chave em `references.yaml`), `source_meta?` (`InlineText`), `original_text?` (`string`), `original_lang?` (`string`), `sourcing_note?` (`InlineText`).
- **Regras:** use `variant: "primary_source"` + `source_meta` + `sourcing_note` em exegese documental; marque cortes com `[...]` e traduções próprias com `[tradução nossa]`.

### `divider`
- **Campos:** `type: "divider"`, `label?` (`string`).

### `chapter_contract`
- **Campos:** `type: "chapter_contract"`, `context?` (`InlineText`, opcional), `prerequisites` (`InlineText[]`), `objectives` (`InlineText[]`, min 1), `key_terms?` (`{term: InlineText, role: InlineText}[]`, opcional).
- **Regras:** em `kind: "chapter"`, obrigatório **antes do 1.º `heading`** (recomendado pós-gancho, logo após a Fratura Produtiva `lead: true`); em `kind: "appendix"` e `kind: "practice"`, opcional.

### `callout`
- **Campos:** `type: "callout"`, `variant` (`"intuition" | "pitfall" | "note" | "definition" | "theorem" | "proposition"`), `id?`, `title`, `blocks` (`SubBlock[]`, min 1), `proof?` (`{idea?: InlineText, collapsible?: boolean, blocks: SubBlock[]}`).
- **Regras:** `id` é **obrigatório** em `definition`, `theorem` e `proposition`; `proof` só é permitido em `theorem` e `proposition`; `proof.idea` exibe o mapa da prova antes dos passos.

### `worked_example`
- **Campos:** `type: "worked_example"`, `id?`, `kind?` (`"worked_example" | "source_analysis" | "case_study" | "argument_analysis" | "design_critique"`), `title`, `setup`, `steps` (min 1), `takeaway?`, `verified_by?`.
- **Cada item de `steps[]`:** `label`, `subgoal?` (`string`), `text` (`InlineText`), `formula?` (KaTeX display sem `$$`), `blocks?` (`SubBlock[]`), `faded?` (`boolean`), `prompt?` (`InlineText`, **obrigatório** quando `faded: true`).

### `checkpoint`
- **Campos:** `type: "checkpoint"`, `id` (obrig.), `title`, `prompt`, `answer` (`SubBlock[]`, min 1; recolhida por padrão), `numeric_check?` (`NumericCheck`), `verified_by?`.
- **Regras:** quando `numeric_check` está presente, `verified_by` é **obrigatório**.

### `interactive_lab`
- **Campos:** `type: "interactive_lab"`, `id` (obrig.), `title`, `widget` (registrado no `WidgetRegistry`), `props?` (validado pelo schema do widget), `predict_prompt` (obrig.), `instructions?`, `fallback_summary` (obrig.).

### `animation`
- **Campos comuns:** `type: "animation"`, `id?`, `title`, `engine`, `caption`, `alt`, `steps?` (`{time_s?, label, note}[]`).
- **União por `engine`:**
  - `"manim_video"`: exige `src` e `poster` (aceita `src_dark?`, `poster_dark?`); `steps[].time_s` é obrigatório e estritamente crescente.
  - `"react_animation"`: exige `component` (registrado), aceita `props?`, `poster?`, `poster_dark?`; `steps[].time_s` opcional.

### `exercise`
- **Campos:** `type: "exercise"`, `id` (obrig.), `number?` (obrig. e sequencial `1, 2, 3...` se `level != "guiding"`; proibido em `"guiding"`), `level?` (`"warmup" | "fading" | "application" | "engineering" | "diagnosis" | "proof" | "interleaved" | "guiding"`), `archetype?` (`"apply" | "variation_chain" | "claim_eval" | "construct" | "critique" | "synthesis"`), `difficulty?` (`1 | 2 | 3 | 4 | 5`), `paper_time_min?` (`1..180`), `title`, `prompt` (`SubBlock[]`, min 1), `source_chapters?` (`kebab-case[]`, min 1), `hint?` (`SubBlock[]`, min 1), `hints?` (`{role?: "orientation" | "tool" | "key_idea", blocks: SubBlock[]}[]`, 1–3 camadas progressivas), `numeric_check?` (`NumericCheck`), `solution?` (`{verdict?, strategy, steps: SubBlock[], audit_points? (2–5), common_pitfall?, alternative_approach?: {title, steps: SubBlock[]}, sanity_check?, insight?, verified_by?}`).
- **Regras:**
  - Exige ao menos um entre `level` ou `archetype`.
  - Em `level: "guiding"`, `number`, `hint`, `hints`, `solution`, `difficulty`, `archetype`, `paper_time_min`, `source_chapters` e `numeric_check` são **proibidos**.
  - Nos demais exercícios (`level != "guiding"`), `number`, `solution` e exatamente um entre `hint` **ou** `hints` (mutuamente exclusivos) são obrigatórios.
  - Contradição `level: "warmup"` com `difficulty >= 3` é **proibida**.
  - Quando `numeric_check` está presente, `solution.verified_by` é **obrigatório**.
  - Quando `archetype: "claim_eval"`, `solution.verdict` é **obrigatório**.
  - Em `pratico`/`academico`, `sanity_check` e `insight` são obrigatórios exceto em `"warmup"`.
- **Oráculo Numérico opcional (`numeric_check`, sub-schema `.strict()`):** `{expected, tol_abs?, tol_rel?, unit?, placeholder?, traps?: {value, tol_abs?, tol_rel?, feedback}[] (máx. 6)}`.

### `references`
- **Campos:** `type: "references"`, `title?`, `include_all?` (`boolean`, só em `kind: "appendix"`), `items?` (`{cite, context?}[]`).
- **Regras:** no máximo 1 por documento, **sempre como último bloco**; em `kind: "chapter"`, `items` (min 1) e `items[].context` são obrigatórios.

### `figure`
- **Campos:** `type: "figure"`, `id?`, `title?`, `src` (sob `assets/`), `src_dark?`, `theme_mode?` (`"none" | "frame" | "invert"`), `kind?` (`"photo" | "archival" | "map" | "illustration"`), `layout?` (`"inline" | "wide" | "split"`), `body?` (**obrig.** se `layout: "split"`), `hotspots?` (`{x, y, label, note}[]`, 1–12, `0 <= x, y <= 100`), `caption`, `alt`, `year?`, `credit?`, `license?`.
- **Honestidade visual:** `photo`, `archival` e `map` nunca podem ser gerados por IA.

### `gallery`
- **Campos:** `type: "gallery"`, `id?`, `title?`, `mode` (`"grid" | "carousel" | "compare"`), `columns?` (`2 | 3`), `items` (`{src, src_dark?, label?, caption, alt, credit?}[]`, 2–12), `caption?`.
- **Regras:** `mode: "compare"` exige **exatamente 2** itens.

### `timeline`
- **Campos:** `type: "timeline"`, `id?`, `title?`, `events` (`{date, title, summary, details?, tag?, cite?}[]`, 2–30), `caption?`.
- **Regras:** todo `events[].cite` deve existir em `references.yaml`.

### `chart`
- **Campos:** `type: "chart"`, `id?`, `title`, `kind` (`"line" | "bar" | "area"`), `x_label?`, `y_label?`, `y_unit?`, `y_min?`, `y_max?`, `y_scale?` (`"linear" | "log"`), `labels` (`string[]`, min 2), `series` (`{name, values: (number | null)[], style?: "solid" | "dashed" | "dotted"}[]`, 1–6), `annotations?` (`{axis: "x" | "y", at: number | string, label}[]`, 1–8), `caption`, `alt`, `source?`.
- **Regras:** `series[i].values.length === labels.length`; `y_min < y_max`; **`y_scale: "log"` é proibido em `kind: "bar"` e exige todo valor não nulo (e `y_min`, se definido) estritamente `> 0`**.

---

## Mini-Esqueleto YAML Limpo (Pós-Gancho + Novos Campos)

```yaml
id: cap02
kind: chapter
number: "02"
title: 'Atenção escalonada e variância dos *scores*'
summary: 'Por que dividimos o produto interno por $\sqrt{d_k}$ para evitar saturação da *softmax*.'
status: rascunho
profile_override: null
epistemic_mode_override: null
blocks:
  - type: paragraph
    lead: true
    text: 'Dobre a largura de um vetor de consultas de $64$ para $512$ dimensões sem mudar nada na fórmula da *softmax*, e o treino paralisa na primeira iteração. Os gradientes somem quase a zero antes mesmo de o modelo ver a segunda frase.'

  - type: chapter_contract
    prerequisites:
      - 'Produto interno e *softmax* ([Capítulo 01](cap01)).'
    objectives:
      - 'Derivar como a variância dos *scores* escala com $d_k$.'
      - 'Aplicar o fator $1/\sqrt{d_k}$ e verificar a estabilidade em Python.'

  - type: heading
    id: cap02-escala-scores
    level: 2
    text: 'Por que os *scores* explodem com $d_k$'

  - type: formula
    id: cap02-eq-sdpa
    label: "(2.1)"
    latex: |
      \operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V})
      = \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}
    intuition: 'Dividir por $\sqrt{d_k}$ devolve o desvio-padrão dos produtos internos para a ordem de $1$, mantendo a *softmax* sensível.'
    annotations:
      - symbol: '\sqrt{d_k}'
        meaning: 'Fator de escala que compensa o crescimento da variância com a dimensão da cabeça.'

  - type: worked_example
    id: cap02-we-escala
    kind: worked_example
    title: 'Exemplo 2.1: Efeito da escala em $d_k = 64$'
    setup: 'Suponha entradas i.i.d. com média $0$ e variância $1$ em $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{64}$.'
    verified_by: 'verification/cap02_verify.py::verify_ex_2_1'
    steps:
      - label: 'Passo 1 — Variância bruta'
        subgoal: 'Medir dispersão dos scores'
        text: 'A soma de $64$ produtos independentes tem variância $64$ e desvio-padrão $8$.'
      - label: 'Passo 2 — Normalizar pela raiz'
        subgoal: 'Aplicar fator de escala'
        faded: true
        prompt: 'Qual é a variância de $\mathbf{q}^\top \mathbf{k} / \sqrt{64}$?'
        text: 'Dividir por $\sqrt{64} = 8$ divide a variância por $64$, restaurando $\operatorname{Var} = 1$.'

  - type: checkpoint
    id: cap02-chk-dk-grande
    title: 'Previsão sem o fator de escala'
    prompt: 'Se um vetor de *scores* passa de $[1, 0]$ para $[10, 0]$, o gradiente da *softmax* cresce ou cai? Justifique em 1 frase.'
    answer:
      - type: paragraph
        text: 'Cai drasticamente: $p_1$ aproxima-se de $1$ ($0{,}99995$) e $p_1(1-p_1) \approx 4{,}5 \times 10^{-5}$. Critério: acertou se ligou saturação da probabilidade ao produto $p(1-p) \to 0$.'

  - type: exercise
    id: cap02-ex-01
    number: 1
    level: warmup
    title: 'Variância para $d_k = 256$'
    prompt:
      - type: paragraph
        text: 'Calcule o desvio-padrão de $\mathbf{q}^\top \mathbf{k}$ sem escala quando $d_k = 256$ e entradas têm variância $1$.'
    hint:
      - type: paragraph
        text: 'Use a aditividade da variância para $256$ termos independentes e tome a raiz quadrada.'
    solution:
      strategy: 'Somar as variâncias unitárias independentes e extrair a raiz.'
      steps:
        - type: paragraph
          text: '$\operatorname{Var}(\mathbf{q}^\top \mathbf{k}) = 256 \cdot 1 = 256$, logo $\sigma = \sqrt{256} = 16$.'
      verified_by: 'verification/cap02_verify.py::verify_ex_01'

  - type: references
    title: "Leituras e referências"
    items:
      - cite: vaswani2017attention
        context: 'Introduz a atenção por produto interno escalonado por $1/\sqrt{d_k}$.'
```
