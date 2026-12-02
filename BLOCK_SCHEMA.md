# Especificação do Schema de Blocos Tipados (`BLOCK_SCHEMA.md`)

> **Contrato estrutural único** entre os agentes escritores (que produzem arquivos YAML), o validador automático (**Zod**) e o renderizador web (**React + TypeScript + Vite**).
>
> Este documento define a estrutura de pastas de cada livro (além das coletâneas em `books/collections.yaml`), os schemas de nível de livro e documento, a microssintaxe inline permitida, o catálogo fechado dos **21 blocos atômicos estilo Notion** e as regras determinísticas de validação.

---

## 1. Estrutura de Arquivos de um Livro

Cada livro vive de forma 100% autocontida dentro de `books/<slug>/`, enquanto o arquivo opcional `books/collections.yaml` organiza coletâneas temáticas na Estante:

```text
books/
├── collections.yaml           # (Opcional) Coletâneas/trilhas temáticas da Estante
└── <slug>/
    ├── SPEC.md                # Projeto aprovado do livro (Fase 0)
    ├── book.yaml              # Fonte única de verdade (SSOT): metadados, paleta, capa e índice
    ├── references.yaml        # Bibliografia verificada do livro (fonte única de [@chaves])
    ├── chapters/
    │   ├── cap00.yaml         # Abertura / mapa da jornada
    │   ├── cap01.yaml         # Capítulos atômicos (6–15 min de leitura cada)
    │   └── ...
    ├── appendices/
    │   ├── apendice-a.yaml    # Ex.: Notação, Glossário, Bibliografia Completa
    │   └── ...
    ├── verification/          # (Opcional) Scripts de checagem numérica e testes (ex.: cap02_verify.py)
    └── assets/
        ├── cover.jpg          # Capa ilustrada full-bleed 3:4 recomendada (theme.cover_image, sem texto)
        ├── cover.svg          # Arte vetorial da capa 3D na Estante (theme.cover_svg, fallback opcional)
        ├── diagrams/          # SVGs estáticos temáticos (diagram.engine: svg_asset)
        ├── images/            # Imagens (.png, .webp, .jpg, .svg): fotos, arquivo, mapas, ilustrações (figure/gallery/diagram)
        └── animations/        # Vídeos Manim (.mp4/.webm) + pôsteres estáticos (.png/.webp)
```

---

## 2. Schemas de Nível de Livro (`book.yaml` e `references.yaml`)

### 2.1 `book.yaml`

`books/<slug>/book.yaml` é a **fonte única de verdade (SSOT)** lida pela Estante React para listar volumes, compor capas, montar a navegação lateral e validar a integridade do livro.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `slug` | `string` (kebab-case) | Sim | Identificador único do livro; deve coincidir exatamente com o nome da pasta `books/<slug>/`. |
| `volume` | `string` | Sim | Número editorial do volume na Estante (ex.: `"01"`, `"02"`). |
| `domain` | `string` | Sim | Área principal do conhecimento (ex.: `"Inteligência Artificial"`, `"Economia"`, `"História"`). |
| `title` | `string` | Sim | Título principal exibido na capa e nos metadados. |
| `subtitle` | `string` | Sim | Subtítulo descritivo do escopo do livro. |
| `description` | `string` | Sim | Sinopse concisa exibida na vitrine da Estante. |
| `language` | `string` | Sim | Código BCP-47 do idioma principal (ex.: `"pt-BR"`). |
| `profile` | `"introdutorio" \| "pratico" \| "academico"` | Sim | Perfil padrão de profundidade, rigor e tom do livro (ver [STYLE_GUIDE.md](STYLE_GUIDE.md)). |
| `status` | `"planejado" \| "em_producao" \| "revisado" \| "publicado"` | Sim | Estágio editorial do volume. `revisado` e `publicado` exigem todos os capítulos com `status: revisado`. |
| `version` | `string` | Sim | Versão semântica ou editorial (ex.: `"0.1"`, `"1.0"`). |
| `tags` | `string[]` | Sim | Etiquetas temáticas para busca e filtragem na Estante (mínimo 1 item). |
| `prerequisites` | `InlineText[]` | Sim | Pré-requisitos recomendados para o leitor; pode ser `[]` quando não houver pré-requisitos. |
| `related_books` | `string[]` | Não | Lista opcional de `slug`s de outros volumes relacionados na biblioteca. |
| `collection` | `string` (`kebab-case`) | Não | `slug` opcional de uma coletânea cadastrada em `books/collections.yaml` (ex.: `"inteligencia-artificial"`). |
| `collection_order` | `number` (int ≥ 1) | Não | Ordem sugerida do volume dentro da coletânea (quando omitida, ordena-se por `volume`). |
| `theme` | `object` | Sim | Identidade cromática e capa do volume (detalhado abaixo). |
| `theme.cover_bg` | `string` (`#RRGGBB`) | Sim | Cor de fundo da capa 3D na Estante (`^#[0-9a-fA-F]{6}$`). |
| `theme.cover_ink` | `string` (`#RRGGBB`) | Sim | Cor principal do texto da capa (`^#[0-9a-fA-F]{6}$`). |
| `theme.cover_accent` | `string` (`#RRGGBB`) | Sim | Cor de destaque tipográfico da capa (`^#[0-9a-fA-F]{6}$`). |
| `theme.accent_light` | `string` (`#RRGGBB`) | Sim | Cor de acento do leitor nos temas Claro e Sépia (`^#[0-9a-fA-F]{6}$`). |
| `theme.accent_dark` | `string` (`#RRGGBB`) | Sim | Cor de acento do leitor no tema Escuro (`^#[0-9a-fA-F]{6}$`). |
| `theme.cover_image` | `string` | Condicional | Caminho relativo de capa ilustrada *full-bleed* 3:4 sob `assets/` (`.jpg`, `.png` ou `.webp`, gerada via `image-generator` **sem texto embutido**). Exige-se `cover_image` e/ou `cover_svg`. |
| `theme.cover_svg` | `string` | Condicional | Caminho relativo de arte vetorial SVG sob `assets/` (ex.: `"assets/cover.svg"`). Opcional quando `theme.cover_image` é fornecida. |
| `parts` | `{id: string, number: string, title: string, chapters: string[]}[]` | Sim | Agrupamento ordenado dos capítulos em Partes (mínimo 1 parte). Cada entrada em `chapters` deve existir em `chapters/<id>.yaml`. |
| `appendices` | `string[]` | Não | Lista ordenada contendo **apenas os IDs** dos apêndices (ex.: `["apendice-a"]`), correspondentes a `appendices/<id>.yaml`. Título e rótulo vivem exclusivamente no cabeçalho de cada apêndice, sem duplicação. |

```yaml
slug: transformers-llms
volume: "01"
domain: "Inteligência Artificial"
collection: inteligencia-artificial
collection_order: 2
title: "Transformers e Grandes Modelos de Linguagem"
subtitle: "Da tokenização ao alinhamento, passo a passo"
description: "Uma jornada completa da intuição geométrica à implementação dos mecanismos que movem os LLMs modernos."
language: "pt-BR"
profile: academico            # introdutorio | pratico | academico
status: em_producao           # planejado | em_producao | revisado | publicado
version: "0.1"
tags: ["IA", "LLMs", "Deep Learning"]
prerequisites:
  - "Álgebra linear básica (vetores, matrizes, produto interno)"
  - "Cálculo diferencial e noções de probabilidade"
related_books:
  - algebra-linear-visual
theme:
  cover_bg: "#214c42"         # Cor da capa 3D na Estante
  cover_ink: "#e7edce"        # Cor principal do texto na capa
  cover_accent: "#cfdda7"     # Destaque em itálico na capa
  accent_light: "#214c42"     # Cor de acento do leitor no tema Claro/Sépia
  accent_dark: "#8ec3b0"      # Cor de acento do leitor no tema Escuro
  cover_image: "assets/cover.jpg"   # Recomendado (3:4 full-bleed sem texto)
  cover_svg: "assets/cover.svg"     # Fallback vetorial opcional
parts:
  - id: parte-1
    number: "Parte I"
    title: "Do texto aos vetores"
    chapters:
      - cap00
      - cap01
      - cap02
appendices:
  - apendice-a
```

### 2.1.1 `books/collections.yaml` (Coletâneas da Biblioteca — Opcional)

Arquivo central opcional na raiz de `books/` que define coletâneas/trilhas temáticas (ex.: *Inteligência Artificial*, *História & Sociedade*). Cada livro vincula-se a uma coletânea declarando `collection: <slug>` (e opcionalmente `collection_order`) em seu `book.yaml`. Todos os `slug`s em `collections[]` devem ser únicos e em `kebab-case`.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `collections` | `CollectionItem[]` | Sim | Lista de coletâneas cadastradas na Estante. |
| `slug` | `string` (`kebab-case`) | Sim | Identificador único da coletânea (referenciado por `book.yaml.collection`). |
| `title` | `string` | Sim | Título editorial da coletânea exibido na vitrine e em `/coletaneas/:slug`. |
| `subtitle` | `string` | Não | Subtítulo curto opcional da trilha temática. |
| `description` | `string` | Sim | Descrição do arco editorial da coletânea. |
| `order` | `number` (int ≥ 1) | Não | Ordem de exibição da coletânea na Estante. |
| `accent_light` | `string` (`#RRGGBB`) | Não | Cor de acento opcional da coletânea nos temas Claro e Sépia. |
| `accent_dark` | `string` (`#RRGGBB`) | Não | Cor de acento opcional da coletânea no tema Escuro. |

```yaml
collections:
  - slug: inteligencia-artificial
    title: "Inteligência Artificial & Modelos Modernos"
    subtitle: "Dos fundamentos matemáticos aos sistemas multimodais."
    description: "Trilha progressiva cobrindo probabilidade, redes neurais, Transformers e VLMs."
    order: 1
    accent_light: "#1b365d"
    accent_dark: "#8eb7f2"
```

---

### 2.2 `references.yaml`

Bibliografia verificada do livro, projetada para livros de qualquer domínio — suportando tanto fontes acadêmicas quanto livros técnicos, documentações oficiais, fontes primárias históricas, *datasets* e páginas web.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `references` | `ReferenceEntry[]` | Sim | Lista de entradas bibliográficas do livro. |
| `id` | `string` | Sim | Chave única de citação sem espaços (ex.: `vaswani2017attention`, `smith1776wealth`). |
| `type` | `"paper" \| "book" \| "docs" \| "primary_source" \| "dataset" \| "web"` | Não | Categoria da fonte para formatação bibliográfica adaptada. |
| `authors` | `string` | Sim | Autores, instituição, editora ou responsável pela fonte. |
| `year` | `number \| string` | Sim | Ano numérico (`2017`) ou marcador textual para fontes históricas/vivas (`"c. 300 a.C."`, `"s.d."`). |
| `title` | `string` | Sim | Título oficial da obra, artigo, documentação ou documento primário. |
| `venue` | `string` | Não | Conferência, periódico, editora, acervo ou plataforma de publicação. |
| `edition` | `string` | Não | Edição, volume ou revisão específica (ex.: `"2.ª ed."`, `"Vol. I"`). |
| `url` | `string` | Não | URL verificada (`https://...` ou `http://...`). |
| `accessed` | `string` | Não | Data de acesso no formato ISO (`YYYY-MM-DD`), recomendada para `docs`, `dataset` e `web`. |
| `note` | `string` | Não | Nota editorial breve explicando a relevância da fonte no livro. |

```yaml
references:
  - id: vaswani2017attention
    type: paper
    authors: "Ashish Vaswani, Noam Shazeer, Niki Parmar et al."
    year: 2017
    title: "Attention Is All You Need"
    venue: "Advances in Neural Information Processing Systems (NeurIPS)"
    url: "https://arxiv.org/abs/1706.03762"
    note: "Artigo original da arquitetura Transformer e da atenção escalonada."
  - id: smith1776wealth
    type: primary_source
    authors: "Adam Smith"
    year: 1776
    title: "An Inquiry into the Nature and Causes of the Wealth of Nations"
    venue: "W. Strahan and T. Cadell, Londres"
    edition: "1.ª ed."
    note: "Exemplo de fonte primária não acadêmica suportada em livros de Economia e História."
```

---

## 3. Cabeçalho de Capítulo e Apêndice (`chapters/*.yaml` e `appendices/*.yaml`)

Todo arquivo de capítulo ou apêndice possui metadados no topo e um array `blocks` contendo **exclusivamente** blocos válidos do catálogo da Seção 5.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `id` | `string` (kebab-case) | Sim | Identificador único no livro (`docId`); deve coincidir com o nome do arquivo sem `.yaml` (ex.: `cap01`, `apendice-a`). |
| `kind` | `"chapter" \| "appendix"` | Sim | Distingue capítulos da narrativa principal de apêndices de consulta. Em `kind: appendix`, `chapter_contract` é opcional. |
| `number` | `string` | Sim | Rótulo ordinal curto: `"00"`, `"01"`, `"02"` para capítulos; `"A"`, `"B"` para apêndices. |
| `title` | `InlineText` | Sim | Título exibido no `<h1>` da página e no índice (aceita matemática inline como `$d_k$`; o app remove marcações inline ao gerar `<title>` HTML e metatags). |
| `summary` | `InlineText` | Sim | Resumo de 1–2 frases exibido em cartões e pré-visualizações (com remoção de marcações inline em metatags HTML). |
| `status` | `"rascunho" \| "revisado"` | Sim | Estado editorial do documento. Livros em `revisado` ou `publicado` exigem todos os documentos em `revisado`. |
| `reading_time_min` | `number` | Não | Tempo estimado de leitura em minutos (inteiro positivo). Opcional: calculado automaticamente no build; se informado manualmente e divergir mais de 30% do valor calculado, o validador emite aviso. |
| `profile_override` | `"introdutorio" \| "pratico" \| "academico" \| null` | Não | Sobrescreve `book.yaml.profile` apenas neste documento (em Zod: `.nullable().optional()`). |
| `blocks` | `Block[]` | Sim | Sequência ordenada de blocos atômicos do catálogo da Seção 5 (mínimo 1 bloco). |

```yaml
id: cap01
kind: chapter                 # chapter | appendix
number: "01"
title: "Do texto aos tokens"
summary: "Como BPE, WordPiece e Unigram transformam texto bruto em sequências de inteiros."
status: revisado              # rascunho | revisado
reading_time_min: 10          # Opcional: calculado ou conferido automaticamente no build
profile_override: null        # Opcional: introdutorio | pratico | academico | null
blocks:
  - type: chapter_contract
    context: "No Capítulo 00 mapeamos a arquitetura completa de um LLM. Começamos agora pela porta de entrada: converter texto em números."
    prerequisites:
      - "Noção básica de strings e tabelas de busca (dicionários)."
    objectives:
      - "Comparar tokenização por caractere, palavra e subpalavra."
      - "Executar à mão três fusões do algoritmo BPE."
```

---

## 4. Microssintaxe Inline Permitida (`InlineText`) e Segurança YAML

Este schema segue o modelo **Notion 100% atômico**: a estrutura do documento vive nos blocos YAML, e campos `InlineText` carregam apenas prosa contínua com formatação leve.

### 4.1 As 6 construções inline permitidas e precedência de parse

O parser de `InlineText` avalia as construções exatamente nesta ordem de precedência (da mais alta para a mais baixa):

1. **`` `código` ``** — identificadores, *shapes* (`(B, T, d)`), comandos ou valores literais. Seu interior é literal (não interpreta `$`, `[` nem `*`).
2. **`$KaTeX$`** — matemática inline compatível com KaTeX (ex.: `$\mathbf{Q}\mathbf{K}^\top / \sqrt{d_k}$`), usando delimitação estilo Pandoc: o `$` de abertura **não** pode ser seguido imediatamente de espaço, e o `$` de fechamento **não** pode ser precedido de espaço nem seguido imediatamente de dígito. Para escrever um cifrão literal (valores monetários ou variáveis de shell), escape com `\$` (ex.: `US\$ 100`, `R\$ 50`).
3. **`[texto](destino)` e `[@chave]`** —
   - Link interno (`<docId>`, `#<id>`, `<docId>#<id>`, incluindo apêndices como `apendice-a#notacao`) ou URL externa `https://...` / `http://...`. **Proibido** dentro de `heading.text` (evita tags `<a>` aninhadas no sumário lateral/TOC).
   - Citação validada contra `references.yaml`, com suporte a localizador opcional (`[@vaswani2017attention, p. 4]`, `[@smith1776wealth, liv. I, cap. 1]`) e múltiplas chaves separadas por ponto e vírgula (`[@chave1; @chave2, § 3.2]`).
4. **`**negrito**` e `*itálico*`** — `**negrito**` para ênfase estrutural forte; `*itálico*` para termos estrangeiros consagrados (*attention sink*), ênfase leve ou títulos de obras.

### 4.2 Proibições em `InlineText`

É estritamente **PROIBIDO** dentro de qualquer campo `InlineText`:

- **Markdown de nível de bloco ancorado no início da linha (`^`)**: títulos (`^#{1,6}\s`), listas (`^[-*+]\s`, `^\d+\.\s`), citações (`^>\s`), cercas de código (``^``` ``), tabelas (`^\|.*\|$`) e réguas (`^---+$`). A ancoragem em `^` garante que expressões inline legítimas como `"x - y"` ou `"3.14"` nunca gerem falso positivo.
- **Quebras de parágrafo (`\n\n`)**: cada parágrafo deve ser seu próprio bloco `paragraph`.
- **Tags HTML cruas**: `<tag>`, `<br>`, `<div>`, `<span>`, `<img>`, `<script>` etc.
- **Equações em bloco `$$...$$`**: use sempre o bloco dedicado `formula`.

### 4.3 Armadilha de Aspas Duplas em YAML 1.2 (Regra Obrigatória)

> **REGRA INVIOLÁVEL DE ESCRITA YAML:** qualquer string contendo barras invertidas `\` (como comandos KaTeX `\sqrt`, `\approx`, `\frac`, `\mathbf`, `\in`, ou cifrão escapado `\$`) **DEVE** usar **aspas simples (`'...'`, escapando apóstrofo interno como `''`)** ou **blocos escalares literais (`|` ou `>-`)** — **NUNCA aspas duplas (`"..."`)**.

Em YAML 1.2, strings entre aspas duplas interpretam sequências de escape estilo C:

- `"\sqrt{d_k}"` **quebra o parser YAML** com erro de escape inválido (`\s` não é escape válido em YAML).
- `"\approx"` e `"\alpha"` **corrompem silenciosamente a string**: `\a` vira o caractere de controle ASCII BEL (`\x07`), transformando a fórmula em `\x07pprox` sem gerar erro de sintaxe YAML! O mesmo ocorre com `\b` (backspace `\x08`), `\f` (form feed `\x0c`), `\n`, `\r`, `\t` e `\v`.

Além disso, evite escalares sem aspas (*plain scalars*) quando a string iniciar com `*` (alias YAML), `[` ou `{` (coleção *flow*), `&`, `!`, `@`, ou quando contiver `: ` (dois-pontos seguido de espaço) ou ` #` (início de comentário): envolva o texto em aspas simples `'...'` ou use bloco dobrado `>-`.

---

## 5. Catálogo Oficial dos 21 Blocos Atômicos

> **Definição formal de `SubBlock` (whitelist exclusiva — exatamente 7 blocos):** blocos compostos (`callout`, `checkpoint`, `exercise`) aceitam **exclusivamente** os **7 blocos** a seguir como conteúdo interno:
> `paragraph` *(com `lead: true` proibido)*, `list`, `formula`, `codewalk`, `table`, `diagram` e `quote`.
> Qualquer outro tipo de bloco dentro de `SubBlock` (incluindo os blocos editoriais `figure`, `gallery`, `timeline` e `chart`, bem como aninhamento recursivo de `callout`, `checkpoint` ou `exercise`) é rejeitado pelo validador.

### Grupo A — Estrutura e Fluxo Narrativo (5 blocos)

#### 1. `chapter_contract` *(Obrigatório como 1.º bloco de todo `kind: chapter`; opcional em `kind: appendix`)*
Implementa o Organizador Prévio (Ausubel) + Pré-Treino (Mayer).

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"chapter_contract"` | Sim | Tipo do bloco. |
| `context` | `InlineText` | Sim | 1–2 frases conectando o capítulo anterior ao problema atual. |
| `prerequisites` | `InlineText[]` | Sim | Lista explícita do que o leitor já precisa saber (pode ser `["Nenhum pré-requisito técnico prévio."]`). |
| `objectives` | `InlineText[]` | Sim | 2 a 4 capacidades verificáveis que o leitor terá ao final. |
| `key_terms` | `{term: InlineText, role: InlineText}[]` | Cond.* | 3 a 5 peças/símbolos novos apresentados antes da combinação. *Obrigatório* nos perfis `pratico` e `academico`; opcional em `introdutorio`. |

#### 2. `heading`
Gera automaticamente o sumário lateral da página (TOC) e âncoras de link.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"heading"` | Sim | Tipo do bloco. |
| `id` | `string` (kebab-case) | Sim | Âncora única no documento (ex.: `cap02-por-que-dividir-por-raiz-dk`). |
| `level` | `2 \| 3` | Sim | `2` para seção principal (`<h2>`); `3` para subseção (`<h3>`). (`<h1>` pertence apenas ao `title` do documento.) |
| `text` | `InlineText` | Sim | Título informativo da seção (**proibido** conter links `[texto](destino)`). |

#### 3. `paragraph`
Unidade básica de prosa (alvo: 3–6 linhas, ~50–95 palavras).

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"paragraph"` | Sim | Tipo do bloco. |
| `text` | `InlineText` | Sim | Texto do parágrafo (sem quebras de bloco `\n\n`). |
| `lead` | `boolean` | Não | Se `true`, estiliza como parágrafo de abertura (`.lead`). Permitido no máximo 1 vez por documento e **proibido** dentro de `SubBlock`. |

#### 4. `list`
Lista ordenada, não ordenada ou de definições, com suporte opcional a rótulo em negrito por item.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"list"` | Sim | Tipo do bloco. |
| `style` | `"bullet" \| "numbered" \| "definition"` | Sim | Estilo visual da lista (`"definition"` renderiza `<dl>` estruturado, ideal para glossários e tabelas de notação em apêndices). |
| `items` | `{title?: InlineText, text: InlineText}[]` | Sim | Mínimo 2 itens. Em `style: "definition"`, `title` representa o termo definido (recomendado em todos os itens). |

#### 5. `divider`
Separador sutil de ritmo narrativo entre grandes transições dentro de uma seção.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"divider"` | Sim | Tipo do bloco. |
| `label` | `string` | Não | Rótulo discreto opcional (ex.: `"Da intuição à matemática"`). |

---

### Grupo B — Ênfase, Rigor Conceitual e Dados (4 blocos)

#### 6. `callout`
Caixa semântica unificada para intuições, armadilhas e blocos formais.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"callout"` | Sim | Tipo do bloco. |
| `variant` | `"intuition" \| "pitfall" \| "note" \| "definition" \| "theorem" \| "proposition"` | Sim | Define cor semântica, ícone e autonumeração com **contadores independentes por variante por capítulo** para `definition`, `theorem` e `proposition` (ex.: Definição 2.1, Teorema 2.1, Proposição 2.1). |
| `id` | `string` (kebab-case) | Cond.* | *Obrigatório* quando `variant` for `definition`, `theorem` ou `proposition` (ex.: `cap02-thm-rope-invariancia`); opcional nas demais variantes. |
| `title` | `InlineText` | Sim | Título curto e descritivo da caixa. |
| `blocks` | `SubBlock[]` | Sim | Conteúdo interno em blocos da whitelist `SubBlock` (mínimo 1 bloco). |
| `proof` | `{collapsible?: boolean, blocks: SubBlock[]}` | Não | Demonstração associada — permitida **somente** em `variant: "theorem" \| "proposition"`. Default de `collapsible`: `true` em `introdutorio` e `pratico`; `false` em `academico`. |

#### 7. `quote`
Citação destacada de fonte primária ou princípio marcante.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"quote"` | Sim | Tipo do bloco. |
| `text` | `InlineText` | Sim | Trecho citado. |
| `attribution` | `InlineText` | Sim | Autor e obra da citação (ex.: `Aristóteles, *Ética a Nicômaco*`). |
| `cite` | `string` | Não | Chave em `references.yaml`, se aplicável. |

#### 8. `formula`
Equação em destaque (KaTeX) com anotações integradas (zero *split-attention*).

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"formula"` | Sim | Tipo do bloco. |
| `id` | `string` (kebab-case) | Não | Âncora para referência cruzada (ex.: `cap02-eq-sdpa`). Quando presente, ativa autonumeração por padrão. |
| `numbered` | `boolean` | Não | Controle explícito da numeração à direita (padrão: `true` quando `id` estiver presente; `false` quando omitido). |
| `label` | `string` | Não | Rótulo manual exibido à direita (ex.: `"(2.1)"`); se omitido com numeração ativa, é autonumerado pelo app. |
| `latex` | `string` | Sim | Expressão KaTeX display pura (sem `$$`), escrita em bloco literal `|` ou aspas simples. |
| `annotations` | `{symbol: string, meaning: InlineText}[]` | Não | Legenda compacta exibida logo abaixo da equação. `symbol` é **KaTeX inline cru** (sem delimitadores `$`, validado pelo parser KaTeX). |

#### 9. `table`
Tabela responsiva editorial com rolagem segura em telas estreitas.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"table"` | Sim | Tipo do bloco. |
| `id` | `string` (kebab-case) | Não | Âncora opcional. |
| `caption` | `InlineText` | Sim | Título explicativo exibido acima da tabela. |
| `columns` | `InlineText[]` | Sim | Cabeçalhos das colunas (mínimo 1 coluna). |
| `align` | `("left" \| "center" \| "right")[]` | Não | Alinhamento por coluna; se presente, deve ter exatamente `columns.length` elementos. |
| `rows` | `InlineText[][]` | Sim | Linhas de dados (mínimo 1 linha; cada linha com exatamente `columns.length` células). |

---

### Grupo C — Pedagogia Ativa e Código (3 blocos)

#### 10. `worked_example`
Exemplo trabalhado passo a passo *just-in-time*, com suporte nativo a ***backward fading*** (Renkl & Atkinson).

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"worked_example"` | Sim | Tipo do bloco. |
| `id` | `string` (kebab-case) | Não | Âncora opcional. |
| `title` | `InlineText` | Sim | Título concreto (ex.: `"Exemplo 1.1: Três fusões de BPE em português"`). |
| `setup` | `InlineText` | Sim | Dados iniciais do problema pequeno. |
| `steps` | `{label: string, text: InlineText, formula?: string, faded?: boolean, prompt?: InlineText}[]` | Sim | Passos numerados (mínimo 1). `formula` é **KaTeX display puro** (sem `$$`). Quando `faded: true`, `prompt` torna-se **obrigatório**: o React exibe `prompt` e oculta `text`/`formula` atrás de `"Conferir passo"`. |
| `takeaway` | `InlineText` | Não | Conclusão de 1–2 frases destacando a lição do cálculo. |
| `verified_by` | `string` | Não | Referência ao script/função que validou computacionalmente os números (ex.: `"verification/cap02_verify.py::ex_2_1"`). |

#### 11. `checkpoint`
Micropausa interativa de **recuperação ativa e autoexplicação** no meio do capítulo.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"checkpoint"` | Sim | Tipo do bloco. |
| `id` | `string` (kebab-case) | Sim | Identificador único no documento (ex.: `cap02-chk-por-que-nao-rope-em-v`). |
| `title` | `InlineText` | Sim | Rótulo curto da pergunta. |
| `prompt` | `InlineText` | Sim | Pergunta direta de previsão ou "por quê?" que o leitor responde mentalmente antes de abrir. |
| `answer` | `SubBlock[]` | Sim | Conferência concisa (renderizada recolhida em `<details>` com botão `"Conferir resposta"`). |

#### 12. `codewalk`
Bloco de código didático (highlight via **Shiki**) com anotações vinculadas às linhas, *shapes* e equações.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"codewalk"` | Sim | Tipo do bloco. |
| `id` | `string` (kebab-case) | Não | Âncora opcional. |
| `title` | `InlineText` | Sim | O que este trecho faz. |
| `language` | `string` | Sim | Linguagem suportada pelo Shiki (ex.: `python`, `rust`, `cpp`, `cuda`, `ts`, `sql`) ou `"pseudocode"` (que faz fallback para `text` no Shiki). |
| `executable` | `boolean` | Sim | `true` se for código real testável; `false` se for pseudocódigo didático. |
| `code` | `string` | Sim | Código limpo em bloco literal YAML (`|`). |
| `annotations` | `{lines: string, note: InlineText, shape?: string, eq_ref?: string}[]` | Não | Notas ancoradas a linhas 1-based (`lines` valida contra `^\d+(-\d+)?(,\d+(-\d+)?)*$` dentro do total de linhas de `code`, ex.: `"4-6"`, `"2,8-10"`); `eq_ref` aceita `#<id>` ou `<docId>#<id>`. |

---

### Grupo D — Mídia Viva e Interatividade (3 blocos)

#### 13. `diagram`
Diagrama declarativo, vetorial, raster ou componente React (sempre adaptado aos temas Claro, Sépia e Escuro).

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"diagram"` | Sim | Tipo do bloco. |
| `id` | `string` (kebab-case) | Não | Âncora opcional. |
| `title` | `InlineText` | Sim | Título do diagrama ou figura. |
| `engine` | `"mermaid" \| "svg_asset" \| "image_asset" \| "react_component"` | Sim | Discriminador do motor de renderização. |
| `source` | `string` | Cond.* | Código Mermaid (obrigatório quando `engine: "mermaid"`). |
| `src` | `string` | Cond.* | Caminho relativo sob `assets/`: obrigatório em `assets/diagrams/...` (`.svg`) para `engine: "svg_asset"`, ou em `assets/images/...` (`.png`, `.webp`, `.jpg`) para `engine: "image_asset"`. |
| `src_dark` | `string` | Não | Caminho alternativo opcional para o tema Escuro (em `assets/diagrams/...` ou `assets/images/...`, usado com `svg_asset` ou `image_asset`). |
| `theme_mode` | `"frame" \| "invert" \| "none"` | Não | Tratamento cromático em Sépia/Escuro para `engine: "image_asset"` (padrão: `"frame"` — aplica moldura neutra; `"invert"` para gráficos lineares fundo-branco; `"none"` sem ajuste). |
| `component` | `string` | Cond.* | Nome registrado no catálogo de diagramas React (obrigatório quando `engine: "react_component"`). |
| `props` | `Record<string, unknown>` | Não | Props tipadas passadas ao `react_component`. |
| `credit` | `InlineText` | Não | Fonte, autoria e licença da imagem/diagrama (obrigatória para mídia de terceiros conforme [STYLE_GUIDE.md](STYLE_GUIDE.md)). |
| `caption` | `InlineText` | Sim | Legenda contextual concisa. |
| `alt` | `string` | Sim | Descrição acessível completa para leitores de tela. |

#### 14. `interactive_lab`
Laboratório interativo estilo *Distill.pub* (widget React registrado com controles manipuláveis).

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"interactive_lab"` | Sim | Tipo do bloco. |
| `id` | `string` (kebab-case) | Sim | Identificador único do lab no documento. |
| `title` | `InlineText` | Sim | Nome do experimento interativo. |
| `widget` | `string` | Sim | ID do componente registrado no `WidgetRegistry` do app React (ex.: `"rope-rotation-2d"`, `"softmax-temperature"`). |
| `props` | `Record<string, unknown>` | Não | Estado inicial e parâmetros validados pelo schema específico do widget. |
| `predict_prompt` | `InlineText` | Sim | Pergunta obrigatória de **previsão antes de mexer nos controles** (evita interação passiva). |
| `instructions` | `InlineText` | Não | 1–2 frases orientando o que observar ao variar os parâmetros. |
| `fallback_summary` | `string` | Sim | Resumo textual do comportamento do lab (acessibilidade e modo de impressão). |

#### 15. `animation`
Animação contínua controlada por etapas, modelada como **união discriminada** pelo campo `engine`.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"animation"` | Sim | Tipo do bloco. |
| `id` | `string` (kebab-case) | Não | Âncora opcional. |
| `title` | `InlineText` | Sim | Título da animação. |
| `engine` | `"manim_video" \| "react_animation"` | Sim | Discriminador da união (`manim_video` exige `src` + `poster`; `react_animation` exige `component`). |
| `src` | `string` | Cond.* | *Obrigatório* quando `engine: "manim_video"`. Caminho em `assets/animations/...` (`.mp4`/`.webm`). |
| `src_dark` | `string` | Não | Variante opcional do vídeo para o tema Escuro (`engine: "manim_video"`). |
| `poster` | `string` | Cond.* | *Obrigatório* quando `engine: "manim_video"` (caminho em `assets/animations/...` exibido antes do play e sob `prefers-reduced-motion`); *opcional* quando `engine: "react_animation"`. |
| `poster_dark` | `string` | Não | Variante opcional do pôster para o tema Escuro. |
| `component` | `string` | Cond.* | *Obrigatório* quando `engine: "react_animation"`. Componente registrado no app React. |
| `props` | `Record<string, unknown>` | Não | Props opcionais passadas ao componente quando `engine: "react_animation"`. |
| `steps` | `{time_s?: number, label: string, note: InlineText}[]` | Não | Marcadores clicáveis de cena. Em `engine: "manim_video"`, `time_s` é **obrigatório** e deve estar em ordem estritamente crescente; em `react_animation`, `time_s` é opcional. |
| `caption` | `InlineText` | Sim | Legenda contextual. |
| `alt` | `string` | Sim | Descrição acessível da transformação visual. |

---

### Grupo E — Exercícios e Referências (2 blocos)

#### 16. `exercise`
Exercício graduado com dica e solução colocalizadas (ocultas por padrão na interface para evitar *spoiler*).

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"exercise"` | Sim | Tipo do bloco. |
| `id` | `string` (kebab-case) | Sim | ID único no documento (ex.: `cap01-ex-01`). |
| `number` | `number` | Cond.* | Ordem sequencial estrita (`1, 2, 3...`) apenas para exercícios regulares (`level != "guiding"`). Em `level: "guiding"`, `number` é omitido/opcional e não altera o contador dos exercícios regulares. |
| `level` | `"warmup" \| "fading" \| "application" \| "engineering" \| "diagnosis" \| "proof" \| "interleaved" \| "guiding"` | Sim | Classificação pedagógica (`guiding` = pergunta orientadora sem resposta fechada imediata). |
| `title` | `InlineText` | Sim | Título curto do exercício. |
| `prompt` | `SubBlock[]` | Sim | Enunciado completo em blocos da whitelist `SubBlock`. |
| `hint` | `SubBlock[]` | Cond.* | *Obrigatório* para todos os níveis exceto `guiding`; **proibido/omitido** quando `level: "guiding"`. |
| `solution` | `{strategy: InlineText, steps: SubBlock[], sanity_check?: InlineText, insight?: InlineText, verified_by?: string}` | Cond.* | *Obrigatório* para todos os níveis exceto `guiding`; **proibido/omitido** quando `level: "guiding"`. `sanity_check` e `insight` são obrigatórios nos perfis `pratico` e `academico` (exceto em `level: "warmup"`) e opcionais em `introdutorio`. `verified_by` referencia o script/teste que validou cálculos (ex.: `"verification/cap02_verify.py::ex_2_3"`). |

#### 17. `references`
Bloco de fechamento listando e comentando as fontes citadas (permitido no máximo **1 vez** por documento, sempre como último bloco).

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"references"` | Sim | Tipo do bloco. |
| `title` | `string` | Não | Padrão: `"Leituras e referências"`. |
| `include_all` | `boolean` | Não | Disponível apenas quando `kind: "appendix"`. Se `true`, renderiza automaticamente todas as entradas de `references.yaml` (tornando `items` opcional). |
| `items` | `{cite: string, context?: InlineText}[]` | Cond.* | *Obrigatório* em `kind: "chapter"` (e em `appendix` quando `include_all` não for `true`). Cada `cite` deve existir em `references.yaml`. `context` (1 frase explicando por que vale ler a fonte) é obrigatório em `kind: "chapter"` e opcional em `kind: "appendix"`. |

---

### Grupo F — Mídia Editorial, Cronologias e Dados Declarativos (4 blocos)

#### 18. `figure`
Figura editorial rica com suporte a ***Lightbox* nativo ao clicar** (ampliação em tela cheia com legenda e créditos), layout lado a lado (`split`), adaptação temática e **pontos interativos numerados (`hotspots`)**.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"figure"` | Sim | Tipo do bloco. |
| `id` | `string` (`kebab-case`) | Não | Âncora opcional para referência cruzada (ex.: `cap01-fig-mapa`). |
| `title` | `InlineText` | Não | Título editorial opcional acima da figura. |
| `src` | `string` | Sim | Caminho relativo sob `assets/` (`.png`, `.webp`, `.jpg`, `.jpeg` ou `.svg`). |
| `src_dark` | `string` | Não | Variante opcional da imagem para o tema Escuro sob `assets/`. |
| `theme_mode` | `"none" \| "frame" \| "invert"` | Não | Tratamento cromático em Sépia/Escuro (`"frame"` aplica moldura neutra; `"invert"` apenas para desenhos lineares monocromáticos; `"none"` sem ajuste — jamais inverter fotos, mapas ou obras). |
| `kind` | `"photo" \| "archival" \| "map" \| "illustration"` | Não | Classificação epistemológica da imagem. Conforme [STYLE_GUIDE.md](STYLE_GUIDE.md), `photo`, `archival` e `map` exigem fontes reais verificáveis (nunca geradas por Inteligência Artificial — IA). |
| `layout` | `"inline" \| "wide" \| "split"` | Não | Disposição na página (`inline` na coluna do texto; `wide` expandida; `split` imagem + prosa lateral). |
| `body` | `InlineText` | Cond.* | Prosa explicativa exibida ao lado da figura; **obrigatório** quando `layout: "split"`. |
| `hotspots` | `{x: number, y: number, label: InlineText, note: InlineText}[]` | Não | 1 a 12 pontos clicáveis posicionados em coordenadas percentuais `x, y ∈ [0, 100]` (`0` = borda esquerda/superior, `100` = borda direita/inferior). |
| `caption` | `InlineText` | Sim | Legenda contextual concisa exibida sob a figura e no *Lightbox*. |
| `alt` | `string` | Sim | Descrição acessível completa para leitores de tela. |
| `year` | `number (int) \| string` | Não | Ano numérico (`1978`) ou datação textual (`"c. 1840"`). |
| `credit` | `InlineText` | Não | Autoria, instituição ou acervo de origem (obrigatório para mídia de terceiros, `photo`, `archival` e `map`). |
| `license` | `string` | Não | Licença verificada (ex.: `"Domínio público"`, `"CC BY-SA 4.0"`). |

- **Regras de validação:** `src` (e `src_dark`, se presente) devem existir fisicamente sob `assets/` com extensão `.png`, `.webp`, `.jpg`, `.jpeg` ou `.svg`; `body` é obrigatório quando `layout: "split"`; `hotspots` aceita de 1 a 12 itens com `0 <= x, y <= 100`; `alt` e `caption` não podem ser vazios.

```yaml
  - type: figure
    id: cap01-fig-anatomia
    title: "Anatomia de um bloco interativo na Estante"
    src: "assets/images/estante-anatomia-bloco.svg"
    theme_mode: frame
    kind: illustration
    layout: inline
    hotspots:
      - x: 24
        y: 35
        label: "Cabeçalho semântico"
        note: "Identifica o tipo de bloco e ancora referências cruzadas (`#id`)."
      - x: 76
        y: 62
        label: "Conteúdo validado"
        note: "Todos os campos passam por Zod e KaTeX estrito antes do *build*."
    caption: "Ilustração autoral destacando as camadas que compõem um bloco tipado. Clique na imagem para abrir o *Lightbox*."
    alt: "Esquema vetorial em fundo claro mostrando um bloco editorial dividido em cabeçalho semântico no alto à esquerda e área de conteúdo validado à direita."
    credit: "Ilustração editorial original da plataforma Estante."
    license: "CC BY 4.0"
```

#### 19. `gallery`
Agrupamento visual de múltiplas imagens em **grade comparativa (`grid`)**, **carrossel sequencial (`carousel`)** ou **comparador interativo antes/depois (`compare`)**, com *Lightbox* integrado nos itens.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"gallery"` | Sim | Tipo do bloco. |
| `id` | `string` (`kebab-case`) | Não | Âncora opcional para referência cruzada. |
| `title` | `InlineText` | Não | Título editorial opcional da galeria. |
| `mode` | `"grid" \| "carousel" \| "compare"` | Sim | Modo de apresentação: `grid` (prancha simultânea), `carousel` (navegação passo a passo) ou `compare` (controle deslizante antes/depois). |
| `columns` | `2 \| 3` | Não | Número de colunas em *desktop* quando `mode: "grid"`. |
| `items` | `{src: string, src_dark?: string, label?: InlineText, caption: InlineText, alt: string, credit?: InlineText}[]` | Sim | Lista de **2 a 12** imagens. Quando `mode: "compare"`, deve conter **exatamente 2** itens (mesma proporção recomendada). |
| `caption` | `InlineText` | Não | Legenda global opcional sintetizando o conjunto. |

- **Regras de validação:** `items` tem de 2 a 12 entradas — e **exatamente 2** quando `mode: "compare"`; cada `item.src` (e `item.src_dark`, se presente) deve existir fisicamente sob `assets/` (`.png`, `.webp`, `.jpg`, `.jpeg` ou `.svg`); cada `item.alt` e `item.caption` é obrigatório e não vazio.

```yaml
  - type: gallery
    id: cap01-gal-compare
    title: 'Comparação visual: baixa vs. alta temperatura na *softmax*'
    mode: compare
    items:
      - src: "assets/images/softmax-baixa-temp.svg"
        label: '$\tau = 0{,}4$'
        caption: 'Distribuição concentrada ($p_1 = 91{,}84\%$, $H = 0{,}44\text{ bits}$).'
        alt: "Gráfico de barras de três tokens com o primeiro token concentrando 91,84% da massa probabilística."
      - src: "assets/images/softmax-alta-temp.svg"
        label: '$\tau = 2{,}0$'
        caption: 'Distribuição espalhada ($p_1 = 50{,}65\%$, $H = 1{,}47\text{ bits}$).'
        alt: "Gráfico de barras de três tokens com probabilidades mais distribuídas: 50,65%, 30,72% e 18,63%."
    caption: "Arraste a divisória para contrastar o efeito da temperatura sobre o mesmo vetor de *logits*."
```

#### 20. `timeline`
Linha do tempo cronológica editorial para marcos históricos, científicos, institucionais ou evolutivos, com detalhes colapsáveis e citações verificadas contra `references.yaml`.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"timeline"` | Sim | Tipo do bloco. |
| `id` | `string` (`kebab-case`) | Não | Âncora opcional para referência cruzada. |
| `title` | `InlineText` | Não | Título editorial opcional da linha do tempo. |
| `events` | `{date: string, title: InlineText, summary: InlineText, details?: InlineText, tag?: string, cite?: string}[]` | Sim | Lista ordenada de **2 a 30** marcos cronológicos. `date` aceita ano, década ou intervalo (`"1948"`, `"1978–1984"`). `details` abre sob demanda para evitar sobrecarga visual. `cite`, quando informado, deve existir em `references.yaml`. |
| `caption` | `InlineText` | Não | Nota de rodapé ou síntese da linha do tempo. |

- **Regras de validação:** `events` aceita de 2 a 30 itens; `date`, `title` e `summary` são obrigatórios; toda chave em `events[].cite` (além de eventuais `[@chave]` em `title`/`summary`/`details`) deve existir em `references.yaml`.

```yaml
  - type: timeline
    id: cap01-timeline-marcos
    title: "Marcos históricos da teoria da informação à atenção posicional"
    events:
      - date: "1948"
        title: "Entropia de Shannon"
        summary: "Claude Shannon formaliza a entropia discreta como medida média de incerteza em *bits*."
        details: "Publicado no *Bell System Technical Journal*, o artigo fundamenta a codificação ótima e a teoria da informação moderna."
        tag: "Fundamento"
        cite: shannon1948
      - date: "2017"
        title: "Arquitetura Transformer"
        summary: 'Vaswani et al. introduzem a atenção por produto interno escalonado por $1/\sqrt{d_k}$.'
        tag: "Arquitetura"
        cite: vaswani2017attention
    caption: "Cada marco pode expandir contexto adicional e apontar para a fonte primária verificada."
```

#### 21. `chart`
Gráfico declarativo em *Scalable Vector Graphics* (SVG) renderizado nativamente pelo leitor na paleta acessível Okabe-Ito (adaptada a Claro, Sépia e Escuro), com suporte a múltiplas séries, lacunas (`null`) e anotações de marco nos eixos.

| Campo | Tipo | Obrig. | Descrição |
|---|---|:---:|---|
| `type` | `"chart"` | Sim | Tipo do bloco. |
| `id` | `string` (`kebab-case`) | Não | Âncora opcional para referência cruzada. |
| `title` | `InlineText` | Sim | Título informativo do gráfico (exibido no cabeçalho). |
| `kind` | `"line" \| "bar" \| "area"` | Sim | Tipo de gráfico declarativo: linhas, barras agrupadas ou área. |
| `x_label` | `string` | Não | Rótulo opcional do eixo horizontal. |
| `y_label` | `string` | Não | Rótulo opcional do eixo vertical. |
| `y_unit` | `string` | Não | Unidade exibida junto aos valores do eixo vertical (ex.: `"bits"`, `"%"`, `"US$ bi"`). |
| `y_min` | `number` | Não | Limite inferior numérico finito opcional do eixo vertical. |
| `y_max` | `number` | Não | Limite superior numérico finito opcional do eixo vertical (`y_min < y_max`). |
| `labels` | `string[]` | Sim | Rótulos categóricos ou ordinais do eixo X (**mínimo 2**). |
| `series` | `{name: string, values: (number \| null)[], style?: "solid" \| "dashed" \| "dotted"}[]` | Sim | **1 a 6** séries numéricas; `values.length` deve coincidir exatamente com `labels.length` (`null` representa dado ausente/lacuna). |
| `annotations` | `{axis: "x" \| "y", at: number \| string, label: string}[]` | Não | **1 a 8** linhas de referência anotadas sobre os eixos. Em `axis: "y"`, `at` deve ser numérico; em `axis: "x"`, `at` deve ser um rótulo presente em `labels` ou um índice numérico entre `0` e `labels.length - 1`. |
| `caption` | `InlineText` | Sim | Legenda contextual explicando a leitura principal do gráfico. |
| `alt` | `string` | Sim | Descrição acessível completa resumindo tendência, extremos e marcos. |
| `source` | `InlineText` | Não | Fonte verificada dos dados (aceita `[@chave]`) ou indicação explícita de cálculo sintético/verificado. |

- **Regras de validação:** `labels.length >= 2`; `series` entre 1 e 6 itens com `series[i].values.length === labels.length`; quando ambos presentes, `y_min < y_max`; `annotations` entre 1 e 8 itens com `at` numérico em `axis: "y"` e rótulo válido de `labels` ou índice em `0..labels.length - 1` em `axis: "x"`; `alt` e `caption` obrigatórios e não vazios.

```yaml
  - type: chart
    id: cap01-chart-entropia
    title: 'Curva da entropia de Shannon $H(p_\tau)$ para $\mathbf{z} = (2, 1, 0)$'
    kind: area
    x_label: "Temperatura (τ)"
    y_label: "Entropia H(p_τ)"
    y_unit: "bits"
    y_min: 0
    y_max: 1.7
    labels: ["0,25", "0,50", "0,75", "1,00", "1,50", "2,00", "2,50"]
    series:
      - name: "Entropia H(τ)"
        values: [0.134, 0.636, 0.996, 1.201, 1.393, 1.472, 1.511]
        style: solid
    annotations:
      - axis: x
        at: "1,00"
        label: "Temperatura padrão"
      - axis: y
        at: 1.58
        label: "Máximo teórico log₂ 3"
    caption: 'Crescimento côncavo da entropia em *bits* aproximando-se assintoticamente do teto uniforme $\log_2 3 \approx 1{,}585\text{ bits}$.'
    alt: "Gráfico de área crescente mostrando a entropia H(tau) subir de 0,134 bits em tau = 0,25 até 1,511 bits em tau = 2,50, passando por 1,201 bits na marca vertical de temperatura padrão (1,00) e aproximando-se da linha horizontal em 1,58 bits."
    source: "Cálculo sintético verificado em Python para o vetor z = (2, 1, 0) da Equação (1.1)."
```

---

## 6. Exemplo Real de Trecho de Capítulo (`cap02.yaml`)

Observe o uso de **aspas simples (`'...'`)** em strings inline com KaTeX e **bloco literal (`|`)** em `formula.latex`, eliminando escapes duplos (`\\`) e evitando a armadilha das aspas duplas em YAML 1.2:

```yaml
id: cap02
kind: chapter
number: "02"
title: 'Atenção escalonada e por que dividimos por $\sqrt{d_k}$'
summary: 'Como consultas, chaves e valores combinam contexto, e por que a escala $1/\sqrt{d_k}$ evita a saturação da *softmax*.'
status: rascunho
reading_time_min: 11
blocks:
  - type: chapter_contract
    context: "No Capítulo 01 transformamos palavras em vetores. Agora esses vetores precisam conversar entre si dentro da frase."
    prerequisites:
      - "Produto interno entre vetores e função *softmax*."
      - "Variância da soma de variáveis aleatórias independentes."
    objectives:
      - 'Explicar o papel de consultas ($\mathbf{Q}$), chaves ($\mathbf{K}$) e valores ($\mathbf{V}$) em uma frase real.'
      - 'Derivar a variância do produto interno e justificar o fator $1/\sqrt{d_k}$.'
      - "Rastrear as dimensões de entrada e saída da atenção em um código PyTorch."
    key_terms:
      - term: 'Consulta (*Query*, $\mathbf{q}$)'
        role: "O que o token atual está procurando no restante da frase."
      - term: 'Chave (*Key*, $\mathbf{k}$)'
        role: "A etiqueta que cada token anuncia sobre o que ele oferece."
      - term: 'Valor (*Value*, $\mathbf{v}$)'
        role: "O conteúdo efetivamente misturado na saída ponderada."

  - type: paragraph
    lead: true
    text: "Na frase “o animal não atravessou a rua porque **ele** estava cansado”, o pronome *ele* aponta para *animal*, não para *rua*. O mecanismo de atenção [@vaswani2017attention] permite que o vetor de *ele* busque exatamente essa informação."

  - type: heading
    id: cap02-formula-sdpa
    level: 2
    text: "Atenção por produto interno escalonado"

  - type: formula
    id: cap02-eq-sdpa
    label: "(2.1)"
    latex: |
      \operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V})
      = \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}
    annotations:
      - symbol: '\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{n \times d_k}'
        meaning: 'Matrizes de consultas e chaves para os $n$ tokens da sequência.'
      - symbol: '\sqrt{d_k}'
        meaning: 'Fator de escala que mantém a variância dos *scores* em ordem $1$, evitando saturação da *softmax*.'
      - symbol: '\mathbf{V} \in \mathbb{R}^{n \times d_v}'
        meaning: "Conteúdos combinados pelos pesos normalizados."

  - type: checkpoint
    id: cap02-chk-sem-escala
    title: "Previsão antes da prova"
    prompt: 'Se $d_k = 512$ e removêssemos o fator $1/\sqrt{d_k}$, o que aconteceria com a distribuição de probabilidades da *softmax* e com seus gradientes?'
    answer:
      - type: paragraph
        text: 'A variância dos produtos internos cresce para $512$ (desvio-padrão $\approx 22{,}6$). Os *logits* ficam extremos, a *softmax* colapsa para quase *one-hot* e os gradientes desaparecem.'

  - type: interactive_lab
    id: cap02-lab-escala-softmax
    title: 'Saturação da *softmax* com o crescimento de $d_k$'
    widget: "sdpa-scale-lab"
    props:
      default_dk: 64
      max_dk: 1024
      scaled: false
    predict_prompt: 'Antes de mover o controle de $d_k$ de $4$ para $512$ sem escalonamento, preveja quanto cai o maior gradiente da *softmax*.'
    fallback_summary: "Ao aumentar d_k sem dividir por sqrt(d_k), a maior probabilidade se aproxima de 1 e a norma do gradiente cai exponencialmente; ativar o escalonamento estabiliza a distribuição."
```

---

## 7. Regras Determinísticas de Validação (Zod + Lint Semântico)

Nenhum livro ou capítulo passa para o build da Estante se falhar em qualquer regra abaixo (verificadas automaticamente por `validate-book`):

1. **Schema Zod estrito (`strict()`) e cardinalidades mínimas/máximas:** rejeita qualquer `type` desconhecido, campo extra não documentado neste guia ou coleção fora dos limites (`blocks.min(1)`, `list.items.min(2)`, `table.columns.min(1)`, `table.rows.min(1)`, `worked_example.steps.min(1)`, `book.parts.min(1)`, `book.tags.min(1)`, `references.items.min(1)` quando `include_all` não for `true`, `figure.hotspots` 1–12, `gallery.items` 2–12, `timeline.events` 2–30, `chart.labels.min(2)`, `chart.series` 1–6 e `chart.annotations` 1–8).
2. **Integridade referencial de `book.yaml`, coletâneas e status de publicação:** todo ID em `parts[].chapters` existe em `chapters/<id>.yaml` (sem órfãos nem duplicatas entre partes); todo ID em `appendices[]` existe em `appendices/<id>.yaml` (sem órfãos nem duplicatas); o `id` de cada documento coincide com o nome do arquivo; os 5 tokens de cor em `theme` casam com `^#[0-9a-fA-F]{6}$` e `theme` declara ao menos `cover_image` ou `cover_svg`; quando `book.collection` for informada, `books/collections.yaml` deve existir, passar em `CollectionsFileSchema` (com `slug`s únicos) e conter o `slug` referenciado; e quando `book.status` for `revisado` ou `publicado`, **100%** dos capítulos (e apêndices) referenciados devem estar em `status: revisado`.
3. **Estrutura do documento (`chapter` vs. `appendix`):** todo `kind: chapter` tem `chapter_contract` como 1.º bloco de `blocks` (em `kind: appendix`, `chapter_contract` é opcional); no máximo **1** `paragraph` com `lead: true` por documento (sempre no nível raiz); e no máximo **1** bloco `references` por documento, posicionado como último elemento de `blocks`.
4. **Unicidade e formato de IDs:** todo `id` de bloco (`heading`, `callout`, `formula`, `table`, `worked_example`, `checkpoint`, `codewalk`, `diagram`, `interactive_lab`, `animation`, `exercise`, `figure`, `gallery`, `timeline`, `chart`) segue `kebab-case` (`^[a-z0-9]+(?:-[a-z0-9]+)*$`) e é único **por documento** (prefixo recomendado `capXX-`, ex.: `cap02-eq-sdpa`); todo `docId` (`id` de capítulo ou apêndice) é único em todo o livro.
5. **Integridade de `InlineText` e bloqueio de controle ASCII:** rejeita caracteres de controle ASCII (`[\x00-\x08\x0b\x0c\x0e-\x1f]`) em qualquer string pós-parse (capturando escapes YAML corrompidos como `\a` $\to$ `\x07`), tags HTML cruas (`<tag>`), Markdown de bloco ancorado em `^` (sem falso positivo em `"x - y"`), `\n\n`, blocos `$$...$$`, e links `[texto](destino)` dentro de `heading.text`.
6. **Validação estrita de KaTeX:** todas as expressões matemáticas — `$...$` em `InlineText`, `formula.latex`, `formula.annotations[].symbol` e `worked_example.steps[].formula` — passam pelo parser KaTeX em modo estrito sem erros de sintaxe.
7. **Validação de Citações e `references.yaml`:** todos os `id` em `references.yaml` são únicos; 100% das chaves em `[@chave]` (incluindo múltiplas chaves e localizadores opcionais como `[@chave, p. 42]`), `quote.cite`, `timeline.events[].cite` e `references.items[].cite` existem em `references.yaml`.
8. **Validação de Links internos, `eq_ref` e Assets:** todo link interno (`<docId>`, `#<id>` ou `<docId>#<id>`, incluindo apêndices) e todo `codewalk.annotations[].eq_ref` (`#<id>` ou `<docId>#<id>`) aponta para um documento/ID existente; todo caminho em `src`, `src_dark`, `poster`, `poster_dark`, `cover_svg`, `cover_image`, `figure.src`/`src_dark` e `gallery.items[].src`/`src_dark` existe fisicamente sob `assets/` (respeitando pasta e extensão do respectivo bloco/`engine` — `.png`/`.webp`/`.jpg`/`.jpeg` em `cover_image` e `image_asset`, e também `.svg` em `figure` e `gallery`).
9. **Registro de Widgets e Componentes:** todo `interactive_lab.widget`, `diagram.component` (`engine: "react_component"`) e `animation.component` (`engine: "react_animation"`) existe no registro oficial do app React e suas `props` passam pelo schema Zod específico do componente.
10. **Acessibilidade obrigatória:** todo `diagram`, `animation`, `figure`, `gallery.items[]` e `chart` possui `alt` não vazio; toda `animation` com `engine: "manim_video"` possui `poster` válido (e `steps[].time_s` em ordem estritamente crescente quando `steps` estiver presente); todo `interactive_lab` possui `predict_prompt` e `fallback_summary` não vazios.
11. **Regras condicionais por bloco e perfil:**
    - `callout.id` é obrigatório em `variant: "definition" | "theorem" | "proposition"`; `callout.proof` é permitido **somente** em `theorem | proposition`.
    - `worked_example.steps[].prompt` é obrigatório quando `faded: true`.
    - `codewalk.annotations[].lines` casa com `^\d+(-\d+)?(,\d+(-\d+)?)*$` (1-based), com `início <= fim` e todos os números $\le$ total de linhas de `code`.
    - `figure.body` é obrigatório quando `layout: "split"`; `figure.hotspots[].x` e `y` devem estar no intervalo `[0, 100]`.
    - `gallery.items` deve conter **exatamente 2** itens quando `mode: "compare"`.
    - `chart`: toda série `series[i].values` deve ter comprimento exatamente igual a `labels.length`; quando ambos informados, `y_min < y_max`; e em `annotations[]`, `at` deve ser numérico quando `axis: "y"`, ou um rótulo existente em `labels` / índice numérico em `0..labels.length - 1` quando `axis: "x"`.
    - `chapter_contract.key_terms` é obrigatório nos perfis efetivos (`profile_override ?? book.profile`) `pratico` e `academico` (opcional em `introdutorio`).
    - `reading_time_min`: quando informado manualmente e divergente em mais de 30% da estimativa do build, gera aviso (*warning*) sem bloquear.
12. **Proteção contra *spoilers* e completude de exercícios:** em `exercise` com `level: "guiding"`, `hint` e `solution` são proibidos/omitidos (e `number` é opcional/omitido); nos demais níveis (`level != "guiding"`), `number` é obrigatório e estritamente sequencial (`1, 2, 3...`), e `hint` e `solution` são obrigatórios; nos perfis efetivos `pratico` e `academico`, `solution.sanity_check` e `solution.insight` são obrigatórios exceto em `level: "warmup"` (opcionais em `introdutorio` e em `warmup`).
13. **Whitelist estrita de `SubBlock`:** `SubBlock` aceita **exclusivamente** `paragraph`, `list`, `formula`, `codewalk`, `table`, `diagram` e `quote`, proibindo `lead: true` em `paragraph` dentro de `SubBlock` e rejeitando qualquer outro tipo de bloco.
14. **Integridade de tabelas:** `table.rows` possui ao menos 1 linha, toda linha `rows[i]` tem exatamente `columns.length` células, e, quando `align` for informado, `align.length === columns.length`.
