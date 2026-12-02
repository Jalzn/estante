# Molde de Projeto de Livro (`BOOK_SPEC_TEMPLATE.md`)

> **Instrução de uso (Fase 0):** Ao iniciar qualquer novo livro, o **Coordenador** copia **apenas o conteúdo interno do bloco abaixo** (sem a cerca externa de quatro crases) para `books/<slug>/SPEC.md`, preenche todas as seções junto com o usuário e **só inicia a Fase 1 após aprovação explícita**.
>
> Uma vez aprovado, `books/<slug>/SPEC.md` torna-se **contrato congelado (somente leitura)** para os Escritores, Construtores de Mídia e Banca Tripla.

---

````markdown
# SPEC — <Título do Livro> (`<slug>`)

- **Slug (`slug`):** `<slug>`
- **Volume na Estante (`volume`):** `"01"`
- **Título (`title`):** `<Título do Livro>`
- **Subtítulo (`subtitle`):** `<Subtítulo conciso resumindo o arco do livro>`
- **Descrição curta — Estante (`description`):** `<1–2 frases claras apresentando o livro na Estante>`
- **Domínio / Área (`domain`):** `<ex.: Inteligência Artificial | Sistemas | Matemática | Economia | História | Design>`
- **Coletânea (`collection`, opcional):** `<slug-da-coletanea>` *(cadastrado em `books/collections.yaml`, ou “Nenhuma”)*
- **Ordem na coletânea (`collection_order`, opcional):** `<ex.: 1 ou “—”>`
- **Tags (`tags`):** `["<tag-1>", "<tag-2>", "<tag-3>"]`
- **Perfil de Tom e Densidade (`profile`):** `introdutorio` | `pratico` | `academico` *(ver `STYLE_GUIDE.md`)*
- **Exceções pontuais de perfil (`profile_override`, opcional):** `<ex.: “Capítulos 00–02 em tom pratico acessível; Capítulos 08–10 em academico” ou “Nenhuma”>`
- **Idioma (`language`):** Português Brasileiro (`pt-BR`, Novo Acordo Ortográfico)
- **Status (`status`):** `planejado` | `em_producao` | `revisado` | `publicado`
- **Versão inicial (`version`):** `"0.1"`
- **Data de aprovação (Fase 0):** `YYYY-MM-DD`

---

## 1. Público-Alvo, Pré-Requisitos e Promessa do Livro

### Para quem é este livro
<Descreva em 2–3 frases quem é o leitor real (formação, motivação e o que deseja compreender, analisar ou construir).>

### Pré-requisitos explícitos (`prerequisites` — únicas coisas que o livro pode pressupor)
- <Ex. não-STEM / introdutório: “Nenhum pré-requisito técnico prévio”>
- <Ex. não-STEM (Economia / História): “Leitura crítica de gráficos e noções básicas de variação percentual e linha histórica contemporânea”>
- <Ex. STEM: “Álgebra linear básica (vetores, matrizes, produto escalar)” e “Fluência básica em Python (funções e classes)”>
- *(Tudo o que não estiver listado aqui DEVE ser ensinado antes de ser usado.)*

### Promessa central (o que o leitor será capaz de fazer ao terminar)
1. <Capacidade concreta 1>
2. <Capacidade concreta 2>
3. <Capacidade concreta 3>

---

## 2. Escopo, Fronteiras e Voz Editorial

### O que ENTRA em profundidade
- <Tópico central 1 — ex. STEM: “Mecanismo de atenção, codificação posicional e ciclo completo de inferência”>
- <Tópico central 2 — ex. não-STEM (Economia / História): “Regimes monetários, políticas fiscais e crises de balanço de pagamentos no século XX”>
- <Tópico central 3>

### O que FICA FORA (e para onde aponta, se houver outro livro na Estante)
- <Ex. STEM: “Paralelismo distribuído 3D e *serving* em *cluster* (fica para livro futuro de Sistemas de IA)”>
- <Ex. não-STEM: “História monetária do século XIX e economia colonial (fica para livro futuro de História Econômica)”>
- <Tópico fora de escopo adicional>

### Fio condutor, voz editorial e convenções narrativas
*(Mantém unidade de estilo e raciocínio entre escritores atuando em paralelo.)*

- **Fio condutor (projeto ou estudo de caso recorrente):** <Defina o sistema, projeto prático, ciclo histórico ou caso econômico que atravessa todo o livro do `cap00` ao capítulo final.>
- **Pessoa do discurso e registro:** <ex.: 1.ª pessoa do plural inclusiva (“vamos derivar”, “observamos”) na exposição; imperativo direto e respeitoso em *checkpoints* e exercícios (“calcule”, “compare”); prosa clara, sem jargão gratuito.>
- **Analogias centrais aprovadas:** <Liste 2–4 analogias oficiais reutilizáveis entre capítulos — ex.: “atenção como busca ponderada em dicionário” ou “balanço do banco central como sistema de comportas de liquidez”.>
- **Analogias proibidas e armadilhas conceituais:** <Liste metáforas enganosas vedadas a todos os escritores — ex.: “modelos de linguagem ‘pensam’ como humanos” ou “orçamento público funciona igual ao orçamento doméstico”.>

---

## 3. Identidade Visual na Estante (`book.yaml` + `assets/cover.jpg` ou `assets/cover.svg`)

- **`cover_bg`:** `#214c42` *(cor principal da capa 3D na Estante)*
- **`cover_ink`:** `#e7edce` *(cor do título na capa — contraste ≥ 4,5:1 sobre `cover_bg`)*
- **`cover_accent`:** `#cfdda7` *(cor do itálico/destaque na capa — contraste ≥ 4,5:1 sobre `cover_bg`)*
- **`accent_light`:** `#214c42` *(acento no leitor em Claro/Sépia — contraste ≥ 4,5:1)*
- **`accent_dark`:** `#8ec3b0` *(acento no leitor em Escuro — contraste ≥ 4,5:1)*
- **`cover_image` *(recomendado)*:** `"assets/cover.jpg"` *(capa ilustrada full-bleed 3:4 gerada via `image-generator`, **sem texto embutido**, com terço superior e faixa inferior mais limpos/escuros para contraste da tipografia do `BookCard3D`)*
- **`cover_svg` *(fallback opcional)*:** `"assets/cover.svg"` *(arte vetorial geométrica minimalista; exige-se ao menos `cover_image` ou `cover_svg`)*
- **Conceito da arte da capa (`assets/cover.jpg` / `assets/cover.svg`):** <Descreva em 1–2 frases o motivo visual editorial da capa e como ele dialoga com o tema do livro, confirmando ausência de texto embutido na arte.>

---

## 4. Arquitetura em Partes, Capítulos Atômicos e Grafo Acíclico Dirigido (DAG)

> **Regra anti-inversão:** Nenhum capítulo pode depender de um conceito introduzido em um capítulo de número maior. A coluna **Depende de** abaixo deve formar um DAG estritamente crescente. Na coluna **Perfil (*override*)**, use `—` para herdar o `profile` do livro ou indique `introdutorio` / `pratico` / `academico` (mapeado para `profile_override` no YAML do capítulo).

### Parte I (`parte-1`) — <Título da Parte I>

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap00` | <Abertura / Mapa da jornada> | 6 min | `—` | — | Mapa visual *end-to-end*, contratos e perguntas orientadoras. |
| `cap01` | <Título focado 1> | 10 min | `—` | `cap00` | <Conceito único bem resolvido + exemplo + exercício> |
| `cap02` | <Título focado 2> | 12 min | `pratico` | `cap01` | <Conceito único bem resolvido + exemplo + exercício> |

### Parte II (`parte-2`) — <Título da Parte II>

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap03` | <Título focado 3> | 12 min | `—` | `cap01`, `cap02` | <Conceito único bem resolvido + exemplo + exercício> |

*(Repetir para todas as Partes do livro, sempre registrando `id` como `parte-1`, `parte-2`, … em conformidade com `parts[]` de `book.yaml`.)*

### Apêndices Planejados (`appendices[]` em `book.yaml`)

| ID | Rótulo | Título *(adaptar ao domínio)* | Conteúdo |
|---|---|---|---|
| `apendice-a` | Apêndice A | <Notação e convenções \| Cronologia e marcos históricos> | <Tabela unificada de símbolos, unidades e *shapes* — ou linha do tempo e atores centrais.> |
| `apendice-b` | Apêndice B | <Glossário operacional \| Glossário bilíngue (EN / PT-BR)> | <Termos técnicos, conceitos-chave e siglas com definição operacional concisa.> |
| `apendice-c` | Apêndice C | <Opcional: Implementação de referência \| Fontes primárias e documentos \| Formulário> | <Descrição objetiva conforme o perfil e o domínio do livro.> |

---

## 5. Convenções Terminológicas, de Unidades e Técnicas

### 5.1 Bloco Universal *(obrigatório para todo livro)*

- **Terminologia e termos estrangeiros:** termos técnicos consagrados em outro idioma aparecem em *itálico* na prosa (ex.: *trade-off*, *benchmark*, *longue durée*); traduções oficiais adotadas ficam congeladas na tabela abaixo.
- **Siglas oficiais (expansão obrigatória na 1.ª ocorrência):** <ex.: Produto Interno Bruto (PIB), Banco Central do Brasil (BCB), Grande Modelo de Linguagem (LLM)>
- **Moedas, datas, escalas e unidades de medida:** <ex.: Sistema Internacional (SI); valores monetários em R$ constantes de 2024 ou US$; datas em `DD/MM/AAAA` e séculos em algarismos romanos>
- **Padrão numérico em PT-BR:** vírgula decimal (`4,5`, `0,01`) na prosa e em tabelas em português; ponto decimal restrito a código, dados estruturados e sintaxe KaTeX quando exigido.
- **Tabela de termos, siglas e símbolos centrais:**

| Termo / Sigla / Símbolo | Significado adotado no livro | Escopo / Observação |
|---|---|---|
| <ex.: PIB real / `$\mathbf{Q}$` / Selic> | <Definição exata adotada no livro> | Global |
| <ex.: Taxa nominal / `$d_k$`> | <Definição local> | Apenas Parte II (avisar localmente) |

### 5.2 Bloco Opcional — STEM e Código *(preencher quando aplicável; caso contrário, marcar `N/A`)*

- **Notação matemática e dimensões / *shapes*:** <ex.: vetores coluna $\mathbf{x} \in \mathbb{R}^d$; sequências em lote `(B, T, d)` e cabeças `(B, H, T, d_k)` | `N/A`>
- **Linguagem de `codewalk`:** <ex.: Python / PyTorch puro (sem *wrappers* opacos) | TypeScript | SQL | `N/A`>
- ***Runner* de verificação computacional (`books/<slug>/verification/`):** <ex.: `pytest` (Python 3.11+) | `vitest` (Node/TS) | `cargo test` (Rust) | `none` (livros não-STEM)>

---

## 6. Contratos Congelados de Mídia Viva, Editorial e Dados (21 Blocos Atômicos)

> **Contrato paralelo:** O **Escritor** só pode referenciar IDs, caminhos em `assets/`, *widgets* e `props` listados nestas tabelas (cobrindo os blocos visuais dentre os **21 blocos atômicos** de `BLOCK_SCHEMA.md`); o **Construtor de Mídia** deve implementar exatamente os contratos abaixo. Nenhum bloco de mídia pode omitir acessibilidade (`alt`, `caption`, `fallback_summary` ou `poster` conforme o tipo).

### 6.1 Diagramas (`diagram`)

| ID do Bloco | Capítulo | `engine` | `src` / `source` inline / `component` (+ `props` Zod) | `src_dark?` & `credit?` (`image_asset`) | O que deve mostrar (zero *split-attention*) | `caption` & `alt` |
|---|---|---|---|---|---|---|
| `diag-mapa-geral` | `cap00` | `svg_asset` / `react_component` / `mermaid` | `assets/diagrams/mapa.svg` *(ou `source` Mermaid inline, ou `MapaLivro` + `{ activePart?: number }`)* | `—` | Fluxo completo do livro com blocos apontando para cada Parte. | <Legenda contextual + descrição acessível completa> |
| `diag-fonte-visual` | `cap01` | `image_asset` | `assets/diagrams/mapa-historico.webp` | `src_dark: "assets/diagrams/mapa-historico-dark.webp"` (opcional); `credit: "Arquivo / Autor, Ano (Licença)"` | Imagem ou mapa anotado com foco claro, sem *split-attention*. | <Legenda contextual + descrição acessível completa> |

- **Responsabilidades (`diagram`):** o **Construtor de Mídia** produz os ativos (`svg_asset`, `image_asset` + eventual `src_dark` e dados de licença para `credit`) e componentes React (`react_component` com schema Zod de `props`); para `mermaid`, o **Escritor** redige `source` inline válido. A autoria de `caption` e `alt` (e a transcrição fiel de `credit` em `image_asset`) cabe ao **Escritor** no YAML do capítulo, seguindo o objetivo visual congelado nesta tabela.

### 6.2 Laboratórios Interativos React (`interactive_lab`)

| ID do Bloco | Capítulo | `widget` (Registry ID) | Contrato de `props` (Zod) | Controles interativos | `predict_prompt` (e `instructions?`) | `fallback_summary` |
|---|---|---|---|---|---|---|
| `lab-exemplo` | `cap02` | `nome-do-widget` | `{ paramA: number, mode: "a" \| "b" }` | *Slider* de `paramA` e seletor `mode` com atualização ao vivo em Claro/Sépia/Escuro. | **Previsão:** “Antes de mover o *slider*, o que acontece com o resultado quando `paramA` dobra?” *(Opcional: `instructions` em 1–2 frases.)* | Resumo textual autossuficiente do comportamento do lab para acessibilidade e impressão. |

- **Separação de responsabilidades (`interactive_lab`):** o **Construtor de Mídia** implementa o `widget` no registro do `app/`, o schema Zod de `props`, os controles interativos e a tematização Claro/Sépia/Escuro; o **Escritor** referencia o `widget`, preenche `props` válidos e redige `title`, `predict_prompt`, `instructions` (opcional) e `fallback_summary` coerentes com os controles congelados acima.

### 6.3 Animações (`animation` — opcional)

| ID do Bloco | Capítulo | `engine` | `src` / `component` (+ `props?`) | `poster` | Transformação visual + cenas (`steps` / `time_s`) | `caption` & `alt` |
|---|---|---|---|---|---|---|
| `anim-exemplo` | `cap03` | `manim_video` | `assets/animations/exemplo.mp4` | `assets/animations/exemplo-poster.png` *(obrigatório)* | Transformação contínua em 3 marcos congelados: `time_s: 0.0` (estado inicial), `4.5` (transição), `9.0` (resultado). | <Legenda contextual + descrição acessível da transformação> |
| `anim-etapas` | `cap04` | `react_animation` | `CicloAnimado` + `{ initialStep?: number }` *(opcional)* | `assets/animations/ciclo-poster.png` *(opcional)* | Passos discretos controlados pelo leitor com transição suave entre estágios. | <Legenda contextual + descrição acessível da transformação> |

- **`poster` e `prefers-reduced-motion`:** `poster` é **obrigatório** em `manim_video` e **opcional** em `react_animation`. Toda animação respeita `prefers-reduced-motion` (sem reprodução automática invasiva; exibe `poster` ou quadro-chave estático com controles manuais por etapa).
- **Congelamento de `steps[].time_s`:** em `manim_video`, os instantes `steps[].time_s` devem ser congelados nesta tabela ou confirmados pelo **Construtor de Mídia** no *Wave Rollup* antes do fechamento do YAML, para que o **Escritor** sincronize exatamente `steps[].label`, `steps[].note`, `caption` e `alt` com o vídeo renderizado.

### 6.4 Figuras Editoriais e Galerias (`figure` e `gallery`)

| ID do Bloco | Capítulo | Bloco & Modo / `layout` | `kind` | `src` (+ `src_dark?`) | Origem real, `year`, `credit` & `license` *(obrigatórios para `photo`/`archival`/`map`)* | `hotspots?` / Objetivo didático & `alt` |
|---|---|---|---|---|---|---|
| `cap01-fig-documento` | `cap01` | `figure` (`layout: split` ou `inline`, `theme_mode: frame`) | `archival` / `photo` / `map` / `illustration` | `assets/images/fonte-primaria.jpg` | Acervo / Autor real, 1949 — Domínio público / CC BY-SA 4.0 (URL de origem verificada) | 3 `hotspots` guiando leitura da fonte primária + `alt` e `caption`. |
| `cap02-gal-antes-depois` | `cap02` | `gallery` (`mode: compare` \| `grid` \| `carousel`) | `photo` / `map` / `illustration` | `assets/images/antes.webp` e `assets/images/depois.webp` | Fonte real verificada ou ilustração original creditada | Contraste direto antes/depois no mesmo enquadramento + `alt` em cada item. |

- **Regra inviolável de honestidade visual (`STYLE_GUIDE.md` §5.4):** imagens marcadas como `photo`, `archival` ou `map` **NUNCA podem ser geradas por Inteligência Artificial (IA)** — exigem origem documental verificável, `year`, `credit` e `license` congelados nesta tabela. Apenas ilustrações conceituais (`kind: illustration`) e a capa editorial (`theme.cover_image`) podem ser geradas originalmente.

### 6.5 Cronologias e Gráficos Declarativos (`timeline` e `chart`)

| ID do Bloco | Capítulo | Bloco | Escopo, `kind` e `annotations?` | Fonte verificada (`cite` em `references.yaml`, `source` ou `verification/`) | Objetivo didático & `alt` (em `chart`) |
|---|---|---|---|---|---|
| `cap01-timeline-marcos` | `cap01` | `timeline` | 4–8 marcos (`1948`–`2021`) com `details` colapsáveis e `tag` | `cite` em `references.yaml` para cada marco verificável | Andaime temporal estruturando o arco histórico sem muro de datas. |
| `cap02-chart-serie` | `cap02` | `chart` | `kind: line \| bar \| area`, eixos `x_label`/`y_label`/`y_unit`, `annotations` em marcos-chave | Série oficial verificada (`source` + `[@chave]`) ou script em `verification/` (dado sintético rotulado) | Tornar tendência, inflexão ou assíntota imediatamente legível em Okabe-Ito + `alt` descritivo. |

---

## 7. Estratégia de Exercícios, Verificação e Plano de Ondas Paralelas

### 7.1 Exercícios graduados e calibração por perfil

- **Os 8 níveis oficiais de exercício:** `warmup`, `fading`, `application`, `engineering`, `diagnosis`, `proof`, `interleaved`, `guiding`. *(Todos exigem `hint` e `solution` em 4 partes, exceto `guiding`, que atua como pergunta orientadora sem resposta imediata.)*
- **Calibração por perfil (`profile`):**
  - `introdutorio`: 3 a 4 exercícios por capítulo, priorizando `warmup`, `fading`, `application` e `guiding`.
  - `pratico`: 4 a 5 exercícios por capítulo, enfatizando `warmup`, `fading`, `application`, `engineering`, `diagnosis` e `interleaved`.
  - `academico`: 4 a 6 exercícios por capítulo, cobrindo `warmup`, `fading`, `application`/`engineering`, `diagnosis`, `proof` e `interleaved`.
- **Alvo definido para este livro:** <Registre a faixa exata de exercícios por capítulo e os níveis esperados para este volume.>

### 7.2 Verificação exigida (computacional e/ou factual)

- **Diretório e *runner* (`books/<slug>/verification/`):** <ex.: `pytest` (Python) | `vitest` (TS/JS) | `none` (livro não-STEM)>
- **Verificação computacional (quando aplicável):** <ex.: scripts versionados em `books/<slug>/verification/` validando 100% dos `worked_example`, tabelas calculadas e `exercise.solution`; testes automatizados de 100% dos `codewalk` com `executable: true`>
- **Verificação factual e documental (obrigatória em todo livro, central em não-STEM):** <ex.: conferência de datas, séries estatísticas, citações literais e atribuições contra fontes primárias registradas em `references.yaml`>

### 7.3 Plano de Ondas Paralelas (Fase 1)

| Onda | Papel / Subagente | Arquivos disjuntos atribuídos | Dependências de *Wave Rollup* e infraestrutura de `app/` |
|---|---|---|---|
| Onda 0 (Prep) | Coordenador | `SPEC.md`, `book.yaml`, `references.yaml`, `books/collections.yaml`, `CATALOG.md` | Gate Humano aprovado; pré-requisitos de infraestrutura de `app/` (blocos, registro de *widgets*, *assets*) confirmados. |
| Onda 1 | Escritor A + Escritor B + Construtor de Mídia | `chapters/cap00.yaml`–`cap01.yaml`; `chapters/cap02.yaml`–`cap03.yaml`; `assets/cover.jpg` (ou `assets/cover.svg`), `assets/diagrams/*`, `assets/images/*`, *widgets* da Parte I | Arquivos compartilhados congelados; *Wave Rollup* 1 incorpora novas fontes em `references.yaml`, confirma `steps[].time_s` e registra *widgets* no `app/`. |
| Onda 2 | Escritor C + Escritor D + Construtor de Mídia | `chapters/cap04.yaml`–`capNN.yaml`; `assets/animations/*`, demais *widgets* | *Wave Rollup* 2 integra `appendices/*.yaml`, executa `books/<slug>/verification/`, `validate-book` e `npm run build` (Fase 2). |

---

## 8. Bibliografia Verificada Inicial (`references.yaml`)

- **Campos canônicos de `books/<slug>/references.yaml`:** `id`, `authors` *(autor pessoal ou institucional)*, `year`, `title`, `venue` *(periódico, conferência, editora, órgão oficial, arquivo ou repositório)*, `url` *(verificado, quando aplicável)* e `note` *(papel da fonte no livro)*. Aceita igualmente **fontes acadêmicas** (*papers*, livros técnicos) e **fontes não acadêmicas** (relatórios oficiais, bases estatísticas, documentos históricos, legislação, documentação técnica).
- **Congelamento durante ondas paralelas:** durante a Fase 1, `references.yaml` permanece **somente leitura** para Escritores e Construtores de Mídia. Novas referências descobertas na escrita devem ser solicitadas ao **Coordenador**, que verifica a fonte primária e atualiza o arquivo apenas no *Wave Rollup* / transição de fase (zero chaves `[@chave]` inventadas).

Fontes primárias já verificadas e gravadas em `books/<slug>/references.yaml`:
- `[@chave1]` — <Autor ou Instituição (Ano), título, `venue`/editora — papel no livro>
- `[@chave2]` — <Autor ou Instituição (Ano), título, `venue`/editora — papel no livro>

---

## 9. Checklist de Aprovação Humana (Fase 0)

- [ ] Metadados completos de `book.yaml` (`slug`, `volume`, `title`, `subtitle`, `description`, `domain`, `collection`/`collection_order` quando aplicável, `tags`, `profile`, `status`, `version`) e registro inicial no `CATALOG.md` verificados.
- [ ] Perfil de tom/densidade (`introdutorio` / `pratico` / `academico`) e eventuais `profile_override` por capítulo aprovados.
- [ ] Escopo *in/out*, pré-requisitos explícitos, fio condutor, voz editorial e convenções narrativas aprovados.
- [ ] Identidade visual (`cover_bg`, `cover_ink`, `cover_accent`, `accent_light`, `accent_dark` com contraste ≥ 4,5:1 e `cover_image` e/ou `cover_svg`) aprovada.
- [ ] DAG de Partes (com `id`) e Capítulos validado com zero inversões pedagógicas.
- [ ] Convenções terminológicas, de unidades e técnicas (incluindo bloco STEM/código e *runner* em `books/<slug>/verification/`, quando aplicável) congeladas.
- [ ] Contratos de mídia e dados (`diagram`, `interactive_lab`, `animation`, `figure`, `gallery`, `timeline`, `chart` — incluindo origem/ano/licença verificados para toda imagem `photo`, `archival` ou `map`) aprovados.
- [ ] Plano de ondas paralelas (Fase 1), pontos de *Wave Rollup* e infraestrutura necessária de `app/` validados.
- [ ] `references.yaml` inicial verificado em fontes primárias e congelado para ondas paralelas.
- [ ] **Aprovação explícita do usuário registrada para disparar a Fase 1.**
````
