# Molde de Contrato de Livro (`SPEC.md`)

> Copie apenas o conteúdo dentro do bloco abaixo para `books/<slug>/SPEC.md`. Preencha na Fase 0 e só inicie a Fase 1 após aprovação explícita do usuário. Depois de aprovado, permanece **somente leitura** durante ondas paralelas.

````markdown
# SPEC — <Título do Livro> (`<slug>`)

- **Slug / Volume:** `<slug>` / `"01"`
- **Título / Subtítulo:** `<Título>` — `<Subtítulo conciso>`
- **Descrição (Estante):** `<1–2 frases para a vitrine>`
- **Domínio / Coletânea:** `<Área>` / `<slug-coletanea>` *(ordem `<N>` ou “Nenhuma”)*
- **Tags:** `["<tag-1>", "<tag-2>", "<tag-3>"]`
- **Perfil (`profile`):** `introdutorio` | `pratico` | `academico`
  - **Justificativa obrigatória de `profile`:** <Por que este perfil — e não os outros dois — atende ao público-alvo e à promessa central.>
- **Modo Epistêmico (`epistemic_mode`):** `formal` | `construtivo` | `interpretativo` | `empirico` | `argumentativo` | `projetual`
  - **Justificativa do modo:** <O que constitui evidência/rigor principal neste volume.>
- **Overrides por capítulo *(livros híbridos)*:** `profile_override` / `epistemic_mode_override` `<ex.: "cap00–cap02: pratico/empirico; cap10–cap12: academico/formal" ou "Nenhum">`
- **Idioma / Status / Versão / Aprovação:** `pt-BR` / `planejado` / `"0.1"` / `YYYY-MM-DD`

---

## 1. Público-Alvo, Pré-Requisitos e Promessa

- **Leitor real:** <2–3 frases definindo formação, motivação e objetivo prático/intelectual.>
- **Pré-requisitos (`prerequisites` — únicas coisas pressupostas; todo o resto deve ser ensinado antes de usar):**
  - <Pré-requisito 1 (ou “Nenhum pré-requisito técnico prévio.”)>
  - <Pré-requisito 2>
- **Promessa central (ao concluir, o leitor será capaz de):**
  1. <Capacidade verificável 1>
  2. <Capacidade verificável 2>
  3. <Capacidade verificável 3>

---

## 2. Escopo, Fio Condutor e Voz Editorial

- **O que ENTRA em profundidade:**
  - <Tópico central 1>
  - <Tópico central 2>
- **O que FICA FORA *(base objetiva para eventuais waivers na Banca)*:**
  - <Tópico excluído 1 (e volume futuro relacionado, se houver)>
  - <Tópico excluído 2>
- **Fio condutor (*running example* / arco narrativo):** <Sistema, caso histórico ou problema recorrente do `cap00` ao fim.>
- **Voz editorial:** <Ex.: 1.ª pessoa plural inclusiva na exposição; imperativo direto em *checkpoints* e exercícios; zero jargão gratuito.>
- **Analogias aprovadas:** <2–3 analogias reutilizáveis com seus limites reais.>
- **Analogias proibidas / armadilhas conceituais:** <Metáforas enganosas vedadas a todos os escritores.>

---

## 3. Identidade Visual na Estante (`book.yaml` + Capa)

| Token | Hex | Regra WCAG AA |
|---|---|---|
| `cover_bg` | `#214c42` | Fundo da capa 3D |
| `cover_ink` | `#e7edce` | ≥ 4,5:1 sobre `cover_bg` |
| `cover_accent` | `#cfdda7` | ≥ 4,5:1 sobre `cover_bg` |
| `accent_light` | `#214c42` | ≥ 4,5:1 sobre `#f8f7f3` e `#f2e7d3` |
| `accent_dark` | `#8ec3b0` | ≥ 4,5:1 sobre `#161717` e `#1f2120` |

- **Capa:** `cover_image: "assets/cover.jpg"` *(3:4 full-bleed via `image-generator`, **sem texto embutido**, terço superior e faixa inferior mais limpos/escuros)* e/ou `cover_svg: "assets/cover.svg"`.
- **Conceito visual da capa:** <1–2 frases descrevendo o motivo editorial.>

---

## 4. Arquitetura em Partes, Capítulos Atômicos e DAG

> **Regra anti-inversão:** nenhum capítulo pode depender de conceito de capítulo posterior. Prefixo obrigatório de IDs por capítulo: `capXX-...`.

### Parte I (`parte-1`) — <Título da Parte I>

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap00` | <Mapa da jornada> | 7 min | `—` | `—` | — | Mapa visual, fio condutor e perguntas `guiding`. |
| `cap01` | <Título 1> | 11 min | `—` | `—` | `cap00` | <Conceito único + exemplo + exercícios> |
| `cap02` | <Título 2> | 12 min | `—` | `—` | `cap01` | <Conceito único + exemplo + exercícios> |

*(Repetir para cada Parte `parte-2`, `parte-3`...)*

### Apêndices (`appendices[]`)

| ID | Rótulo | Título | Conteúdo |
|---|---|---|---|
| `apendice-a` | Apêndice A | <Notação / Cronologia> | <Símbolos e convenções ou marcos temporais> |
| `apendice-b` | Apêndice B | <Glossário operacional> | <Termos-chave, siglas e definições curtas> |

### Mapa de Cadernos de Problemas (`practice/` e `problem_sets`)

> Preencha se o livro incluir listas *Paper-First* (`parts[].practice` / `problem_sets`); caso contrário, registre `N/A`. Nunca use o ID reservado `problemas` (`RESERVED_DOC_IDS`). Alvo: **12–16 problemas** (`difficulty: 1–5`) por Parte e **15–20** no Exame Integrador.

| Parte / Escopo | ID da Lista (`practice/*.yaml`) | Vínculo (`book.yaml`) | Capítulos (`covers_chapters`) | Arquétipos prioritários (`epistemic_mode`) | Meta & `difficulty` (1–5) | Script espelho (`verification/`) |
|---|---|---|---|---|---|---|
| Parte I | `pratica-parte-01` | `parts[0].practice` | `cap01`–`cap02` | `<apply, variation_chain, claim_eval, construct>` | 12–16 (`1–5`) | `pratica_parte_01_verify.py` *(ou `N/A`)* |
| Exame Integrador | `exame-integrador` | `problem_sets[]` | `cap01`–`capNN` | `<critique, synthesis, claim_eval>` | 15–20 (`2–5`) | `exame_integrador_verify.py` *(ou `N/A`)* |

---

## 5. Convenções Terminológicas, Notação e Verificação

- **Termos estrangeiros:** em *itálico* quando sem tradução consolidada; traduções oficiais congeladas na tabela abaixo.
- **Siglas (expansão obrigatória na 1.ª ocorrência do livro):** <Lista inicial de siglas.>
- **Unidades, moedas e datas:** <SI / R$ constantes / `DD/MM/AAAA` / algarismos romanos para séculos; vírgula decimal em PT-BR e `$4{,}5$` no KaTeX.>
- **Tabela de termos/símbolos globais:**

| Termo / Símbolo | Significado congelado | Escopo |
|---|---|---|
| `<termo ou $S$>` | `<Definição adotada>` | Global |

- **Bloco STEM & Código *(ou `N/A` em livros puramente conceituais/humanísticos)*:**
  - **Notação/shapes:** <ex.: vetores coluna $\mathbf{x} \in \mathbb{R}^d$, tensores `(B, T, d)` | `N/A`>
  - **Linguagem de `codewalk`:** <ex.: Python 3.9+ / PyTorch | TypeScript | SQL | `N/A`>
  - ***Runner* em `books/<slug>/verification/`:** `python` *(Python 3.9.6 com `from __future__ import annotations`)* | `tsx` | `cargo` | `sqlite3` | `cuda (mock/CPU)` | `none`

---

## 6. Contratos Congelados de Mídia Viva, Editorial e Dados

> **Honestidade visual inviolável:** `photo`, `archival` e `map` **NUNCA** podem ser gerados por IA; exigem origem real verificável, `year`, `credit` e `license` congelados abaixo.

### 6.1 Diagramas (`diagram`) e Figuras/Galerias (`figure`, `gallery`)

| ID | Cap. | Bloco / `engine` ou `mode` | `kind` | `src` (+ `src_dark?`) ou `component`+`props` | Origem, `year`, `credit` & `license` | Objetivo visual & `alt` |
|---|---|---|---|---|---|---|
| `cap00-diag-mapa` | `cap00` | `diagram` (`svg_asset`) | — | `assets/diagrams/mapa.svg` | Original | Mapa de Partes sem *split-attention*. |
| `cap01-fig-fonte` | `cap01` | `figure` (`split`) | `archival` | `assets/images/fonte.jpg` | Acervo, Ano (Licença) | 3–5 `hotspots` + `alt` + `caption`. |

### 6.2 Laboratórios (`interactive_lab`), Animações (`animation`), Cronologias (`timeline`) e Gráficos (`chart`)

| ID | Cap. | Bloco | `widget` / `engine` / `kind` | Contrato de `props` / `steps[].time_s` / `y_scale` | Fonte / `predict_prompt` / `fallback_summary` |
|---|---|---|---|---|---|
| `cap02-lab-ex` | `cap02` | `interactive_lab` | `widget-id` | `{ param: number }` | `predict_prompt` falsificável + `fallback_summary`. |
| `cap02-chart-ex` | `cap02` | `chart` | `line` (`y_scale: linear \| log`) | `annotations` em marcos | Fonte verificada (`[@chave]`) ou `verification/`. |

---

## 7. Exercícios, Verificação e Plano de Ondas (Fase 1)

- **Alvo de exercícios por capítulo:** <ex.: 3–5 por cap., cobrindo `warmup`, `fading`, `application`, `diagnosis`, `engineering`/`proof` e `interleaved` a partir de `cap02`; `cap00` usa 1–2 `guiding`.>
- **Verificação exigida:** <computacional em `books/<slug>/verification/capXX_verify.py` e/ou documental contra `references.yaml`.>

| Onda | Papéis paralelos | Fronteiras disjuntas de escrita | Entregas do *Wave Rollup* |
|---|---|---|---|
| Onda 1 | Escritores A–B + Construtor de Mídia | `cap00`–`cap03`; `cover.jpg`, diagramas/widgets Parte I | Novas citações em `references.yaml`, siglas, IDs e `time_s`. |
| Onda 2 | Escritores C–D + Construtor de Mídia | `cap04`–`capNN`; demais ativos | Integração de apêndices, registro de widgets, Hard Gate (Fase 2). |

---

## 8. Bibliografia Verificada Inicial (`references.yaml`)

- `[@chave1]` — <Autor/Instituição (Ano), *Título*, `venue` — papel no livro>
- `[@chave2]` — <Autor/Instituição (Ano), *Título*, `venue` — papel no livro>

---

## 9. Checklist de Aprovação Humana (Fase 0)

- [ ] `book.yaml` inicial, coletânea e `CATALOG.md` (`sync-catalog`) consistentes.
- [ ] `profile` (com justificativa), `epistemic_mode` e eventuais *overrides* aprovados.
- [ ] Escopo *in/out*, pré-requisitos, fio condutor e voz editorial congelados.
- [ ] Paleta (WCAG AA ≥ 4,5:1) e conceito da capa aprovados.
- [ ] DAG sem inversões, prefixos de ID e mapa de Cadernos de Problemas (`practice/` e `problem_sets`, sem ID reservado `problemas`) conferidos.
- [ ] Convenções, *runner* de verificação e contratos de mídia (com procedência real para `photo`/`archival`/`map`) congelados.
- [ ] `references.yaml` inicial verificado em fontes primárias e congelado.
- [ ] **Aprovação explícita do usuário registrada para disparar a Fase 1.**
````
