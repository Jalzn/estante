# Guia de Estilo Editorial, Visual e de Mídia (`STYLE_GUIDE.md`)

> **Contrato normativo de escrita, tom, visual e mídia** para todos os agentes que redigem, ilustram, revisam ou auditam livros nesta biblioteca universal.
>
> Enquanto [PEDAGOGY.md](PEDAGOGY.md) define **como ensinar** (ciência cognitiva e sequência didática), este documento define **como o livro soa, se apresenta visualmente e escolhe cada formato de mídia** dentro da aplicação web **Estante** (React + blocos tipados em *YAML Ain’t Markup Language*, YAML).

---

## 1. Perfis Oficiais de Tom e Densidade

Esta biblioteca abriga livros de **qualquer domínio** — Inteligência Artificial (IA), Computação, Matemática, Sistemas, Engenharia, Economia, Filosofia, Design, História e demais áreas do conhecimento. Antes de escrever, todo livro escolhe **um perfil principal** em seu `SPEC.md` (e em `book.yaml`), podendo calibrar exceções pontuais por capítulo por meio do campo `profile_override` definido em [BLOCK_SCHEMA.md](BLOCK_SCHEMA.md):

| Dimensão | Perfil 1: `introdutorio` *(Alto Nível & Conceitual)* | Perfil 2: `pratico` *(Construtivo — “Do Conceito à Prática”)* | Perfil 3: `academico` *(Pós-Graduação & Pesquisa)* |
|---|---|---|---|
| **Objetivo central** | Construir modelos mentais sólidos e vocabulário preciso sem barreira técnica pesada. | Aprender construindo: derivar regras operacionais e aplicá-las em código, protocolo experimental, modelo quantitativo, estudo de caso ou oficina prática conforme o domínio. | Domínio teórico e metodológico profundo na fronteira da literatura — tanto em áreas formais/*Science, Technology, Engineering, and Mathematics* (STEM) quanto em Humanidades e Ciências Sociais. |
| **Tom da prosa** | Conversacional inteligente, narrativo, rico em analogias concretas e exemplos cotidianos. | Direto, pragmático, orientado a contratos, invariantes, *trade-offs*, critérios de decisão e diagnóstico de falhas. | Preciso, analítico e acolhedor ao autodidata (nunca hermético ou “telegráfico”). |
| **Rigor formal e argumentativo** | Matemática em KaTeX opcional e leve (intuições visuais, proporções, gráficos simples); zero provas formais obrigatórias. | Formalismo sob demanda, sempre ligado a uma decisão, operação ou custo real; exemplos pequenos rastreados à mão (cálculo, planilha, matriz de decisão ou protocolo). | **STEM/formais:** `definition`, `theorem`, `proposition` e `callout.proof` completos sem saltos algébricos, precedidos de intuição e validados computacionalmente.<br>**Humanidades/Ciências Sociais:** exegese rigorosa de fontes primárias com `quote`, reconstrução formal de argumentos e debate historiográfico ou metodológico. |
| **Código (`codewalk`)** | Opcional (apenas quando ilustrar a ideia); trechos curtos de alto nível. | **Central** em domínios de *software*, dados e engenharia (assinaturas, contratos, rastreamento de dimensões e testes); **opcional** fora deles, substituível por protocolos, estudos de caso ou modelos quantitativos. | Presente em domínios computacionais e quantitativos como ponte teoria $\leftrightarrow$ execução (`shape` e vínculo `eq_ref`); opcional em domínios estritamente humanísticos. |
| **Mídia viva** | Forte em diagramas conceituais, fotografias/mapas anotados, linhas do tempo e minilabs exploratórios. | Diagramas de arquitetura, fluxos de processo ou decisão, tabelas comparativas e laboratórios interativos com previsão antes do resultado. | Diagramas geométricos, arquiteturais ou conceituais sem *split-attention*, gráficos interativos de sensibilidade e animações seletivas. |
| **Exercícios (`exercise.level`)** | Predominância de `warmup`, `application`, `diagnosis` (casos e falácias) e `guiding` (autoexplicação). | Ênfase em `warmup`, `fading`, `application`, `engineering` (implementação ou oficina por contrato), `diagnosis` e `interleaved`. | Cobertura completa dos 8 níveis literais: `warmup`, `fading`, `application`, `engineering`, `diagnosis`, `proof` (demonstração formal ou crítica argumentativa), `interleaved` e `guiding`. |

> **Regra de ouro independente do perfil:** **denso nunca significa obscuro; introdutório nunca significa superficial ou impreciso.** Mesmo no Perfil 1, nenhuma simplificação pode ser factualmente falsa; mesmo no Perfil 3, nenhum teorema ou tese técnica pode aparecer sem motivação intuitiva ou contextualização prévia.

---

## 2. Voz Editorial e Português Brasileiro (PT-BR)

### 2.1 Idioma e Novo Acordo Ortográfico
- **Idioma padrão:** Português Brasileiro (PT-BR) culto, claro e contemporâneo, seguindo rigorosamente o **Novo Acordo Ortográfico** conforme o Vocabulário Ortográfico da Língua Portuguesa (VOLP), publicado pela Academia Brasileira de Letras (ABL).
- **Regras de prefixação (conferência obrigatória):**
  - **Prefixos terminados em vogal** (`auto`, `anti`, `multi`, `ultra`, `intra`, `micro`, `mini`, `sobre`, `contra`, `macro`, `infra`, `socio`): **sem hífen** antes de consoante ou vogal diferente — dobrando `r` ou `s` quando o segundo elemento começa por essas letras (**autorregressivo**, **autoatenção**, **autossupervisionado**, **anticolapso**, **autorregulação**, **contrassenso**, **sobrerregularizado**, **multicabeça**, **ultralongo**, **intraimagem**, **microestruturas**, **minilote**, **minilabs**, **macroeconomia**, **infraestrutura**, **socioeconômico**, **contraexemplo**); **com hífen** antes de `h` ou de vogal igual à final do prefixo (**anti-herói**, **auto-organização**, **micro-ondas**, **sobre-humano**).
  - **Prefixos terminados em consoante** (`sub`, `inter`, `hiper`, `super`): **sem hífen** antes de consoante diferente ou vogal (**subsequência**, **intermodal**, **hipersaturadas**, **superprodução**); **com hífen** antes de `h` ou de letra igual à final do prefixo (**inter-relação**, **hiper-real**, **sub-região**, além de **sub-bloco** e **sub-base** — o prefixo `sub-` exige hífen antes de `b`, `r` e `h`).
  - **`pre-` átono vs. `pré-`, `pós-` e `pró-` tônicos:** **sem hífen** quando átonos e não autônomos (**preexistentes**, **predizer**, **prever**); **com hífen** quando tônicos e acentuados (**pré-treino**, **pré-história**, **pós-graduação**, **pós-guerra**, **pró-mercado**).
- **Uso de `não`, `mal` e locuções:**
  - Pelo VOLP/ABL, `não` **perdeu o hífen** tanto em usos adjetivos livres (**não nulos**, **não linear**, **não markoviana**) quanto em compostos substantivados (**não linearidade**, **não agressão**, **não violência**), preservando-se o hífen apenas em raríssimas exceções filosóficas consagradas como **não-ser**.
  - Diferencie o advérbio `mal` em construção livre (**mal formulada**, **mal distribuído**) das formas lexicalizadas (**mal-estar**, **mal-humorado**, com hífen antes de vogal ou `h`; **malformado**, **malsucedido**, aglutinadas antes de consoante).
  - Locuções adverbiais, adjetivas e substantivas escrevem-se **sem hífen**: **passo a passo**, **par a par**, **ponto a ponto**, **elemento a elemento**, **dia a dia** (substantivo ou locução).
- **Lusismos e falsos cognatos:** evite lusismos (`subtil` $\to$ **sutil**; `controlo` $\to$ **controle**; `ecrã` $\to$ **tela**) e falsos cognatos (`prioridades` quando o original é *priors* $\to$ ***priors*** ou **distribuições *a priori***; `assumir` como sinônimo indiscriminado de *supor* $\to$ prefira **supor**; `consistente` quando o contexto jurídico/econômico pede **coerente**).

### 2.2 Termos Estrangeiros e Siglas
- **Termos técnicos consagrados em inglês (ou outra língua estrangeira):** mantenha no idioma original em *itálico* quando não houver tradução natural amplamente adotada na literatura em português (ex.: *gradient descent*, *trade-off*, *backpressure*, *deadweight loss*, *kerning*, *close reading*, *throughput*). Evite traduções artificiais que atrapalhem o leitor ao consultar artigos, fontes primárias ou documentações.
- **Siglas:** expanda **toda sigla na primeira ocorrência no livro** — ex.: *Large Language Model* (LLM), Produto Interno Bruto (PIB), *Grouped-Query Attention* (GQA). Siglas ubíquas da plataforma web (como HTML, CSS, SVG, URL ou PDF) podem receber expansão breve na primeira ocorrência ou constar no glossário do volume, sem travar o ritmo da prosa técnica. Em livros longos, se uma sigla reaparecer após vários capítulos, lembre brevemente seu significado.

### 2.3 Clareza, Ritmo e Honestidade de Texto
- **Frases diretas e voz ativa:** prefira sujeitos concretos (*“O banco central eleva a taxa básica de juros”* ou *“A camada normaliza o vetor”*) em vez de passivas burocráticas longas (*“A elevação da taxa básica é efetuada pela autoridade monetária”*).
- **Parágrafos respiráveis:** em leitura web, mantenha parágrafos entre **3 e 6 linhas** (~50–95 palavras). Quebre blocos densos usando subtítulos orientados a ideia, listas paralelas, tabelas ou figuras.
- **Títulos informativos:** prefira títulos que ensinam algo (*“Por que o congelamento de preços gera escassez em mercados competitivos”*, *“Por que a atenção sem posição ignora a ordem das palavras”*) em vez de rótulos vagos (*“Considerações adicionais”*).
- **Padrão numérico em PT-BR:** use vírgula decimal na prosa em português (`0,95`, `3,14`, `99,5%`) e ponto decimal apenas dentro de blocos de código (`0.95`, `3.14`). Para milhares, use espaço fino ou ponto de forma consistente no livro inteiro (`10 000` ou `10.000`, nunca misturar).
- **Travessão e aspas:** use travessão tipográfico (`—`) para apostos e aspas tipográficas (`“...”`) em toda a prosa; reserve aspas retas (`"..."`) exclusivamente para código, exemplos de sintaxe e campos literais.

---

## 3. Identidade Visual da Estante (*Design System* Web)

A experiência de leitura da biblioteca segue a estética de **livro editorial em papel quente**, moderna, calma e acessível em qualquer tela.

### 3.1 Paleta Base e Tokens Semânticos nos 3 Temas
Todos os componentes (texto, fórmulas, código, gráficos em *Scalable Vector Graphics* — SVG — e *widgets* interativos) **devem usar variáveis *Cascading Style Sheets* (CSS) semânticas** para funcionar nativamente nos **3 temas de leitura** com conformidade rigorosa às *Web Content Accessibility Guidelines*, nível AA (WCAG AA): **contraste $\ge 4{,}5:1$** para texto normal sobre `--paper` e `--surface`, e **contraste $\ge 3{,}0:1$** para controles de *User Interface* (UI), bordas funcionais e elementos gráficos.

- **Claro (padrão):** papel marfim limpo (`#f8f7f3`), tinta grafite quente (`#1f2421`), leitura nítida e neutra para harmonizar com qualquer cor de acento de livro.
- **Sépia:** fundo quente suave (`#f2e7d3`) com contraste de texto $\ge 4{,}5:1$, reduzindo brilho excessivo em sessões longas de leitura.
- **Escuro:** fundo carvão neutro quente (`#161717`, nunca preto puro `#000000`), texto *off-white* confortável (`#ecebe6`) e acentos dessaturados sem ofuscamento.

| Token CSS | Papel semântico | Claro | Sépia | Escuro | Regra WCAG AA |
|---|---|---|---|---|---|
| `--paper` | Fundo principal da página | `#f8f7f3` | `#f2e7d3` | `#161717` | Base de leitura |
| `--surface` | Fundo de cartões, tabelas, `callout` e código | `#efede6` | `#e8dac1` | `#1f2120` | Superfície elevada |
| `--ink` | Texto principal | `#1f2421` | `#2f261c` | `#ecebe6` | $\ge 10{,}7:1$ em `--paper` e `--surface` |
| `--muted` | Metadados, legendas, notas secundárias | `#555c57` | `#5d4e3c` | `#a4a8a5` | $\ge 5{,}8:1$ em `--paper` e `--surface` |
| `--line` | Divisórias sutis e fios decorativos | `#dcdad2` | `#d9c9ad` | `#2f3231` | **Apenas decorativa** (não usar em controles) |
| `--border-strong` | Bordas de *inputs*, botões, eixos e grades de gráficos | `#707772` | `#796852` | `#717774` | $\ge 3{,}9:1$ (UI/gráficos $\ge 3{,}0:1$) |
| `--focus-ring` | Anel de foco `:focus-visible` | `#214c42` | `#214c42` | `#8ec3b0` | $\ge 7{,}8:1$ (herda `--accent` quando válido) |
| `--accent` | Cor de acento padrão (sobrescrita por livro) | `#214c42` | `#214c42` | `#8ec3b0` | $\ge 4{,}5:1$ (padrão $\ge 7{,}8:1$) |
| `--accent-soft` | Preenchimento suave de realce e seleção | `#e5efea` | `#e2dcc9` | `#1f302b` | Fundo para `--ink` / `--accent` |
| `--warn` | Alertas, `pitfall` e estados de erro | `#9e4d34` | `#96452c` | `#e69477` | $\ge 4{,}8:1$ em `--paper` e `--surface` |
| `--ok` | Confirmações, testes aprovados e gabaritos | `#1e6647` | `#1d5e41` | `#63c78d` | $\ge 5{,}9:1$ em `--paper` e `--surface` |

### 3.2 Personalização por Livro (Os 5 Tokens de `book.yaml`)
Cada livro define exatamente **5 tokens de cor** no bloco `theme` de `book.yaml` (além de `cover_image` e/ou `cover_svg`), todos validados em WCAG AA antes da publicação:

1. `cover_bg`: cor de fundo da capa 3D na Estante;
2. `cover_ink`: cor principal do título e metadados na capa (**contraste $\ge 4{,}5:1$ sobre `cover_bg`**);
3. `cover_accent`: destaque secundário/itálico na capa (**contraste $\ge 4{,}5:1$ sobre `cover_bg`**);
4. `accent_light`: cor de acento do leitor nos temas **Claro e Sépia** (**contraste $\ge 4{,}5:1$ sobre `#f8f7f3` e `#f2e7d3`**);
5. `accent_dark`: cor de acento do leitor no tema **Escuro** (**contraste $\ge 4{,}5:1$ sobre `#161717` e `#1f2120`**).

Exemplos de pares validados (`accent_light` / `accent_dark`):
- **Verde-floresta:** `#214c42` ($9{,}00:1$ no Claro; $7{,}88:1$ no Sépia) / `#8ec3b0` ($9{,}05:1$ no Escuro);
- **Terracota:** `#9e4d34` ($5{,}50:1$ no Claro; $4{,}81:1$ no Sépia) / `#e69477` ($7{,}58:1$ no Escuro);
- **Azul-marinho:** `#1b365d` ($11{,}31:1$ no Claro; $9{,}90:1$ no Sépia) / `#8eb7f2` ($8{,}73:1$ no Escuro);
- **Índigo:** `#3730a3` ($9{,}27:1$ no Claro; $8{,}11:1$ no Sépia) / `#a9b6fc` ($9{,}22:1$ no Escuro);
- **Bordô:** `#7c2d3e` ($8{,}51:1$ no Claro; $7{,}45:1$ no Sépia) / `#e89ba9` ($8{,}29:1$ no Escuro).

Cada livro define ainda sua **arte autoral de capa** (nunca imagens genéricas de banco):
- **Capa ilustrada *full-bleed* (recomendada — `theme.cover_image`):** gerada pelo subagente `image-generator` em proporção **3:4** (`.jpg`, `.png` ou `.webp` em `assets/cover.jpg`), harmonizada com `cover_bg`, estética editorial (*Stripe Press / MIT Press / Penguin*), **sem texto, letras, números ou moldura 3D embutidos na imagem**, mantendo os **38% superiores e 10% inferiores mais escuros e limpos** para que a tipografia real em HTML (`Lora` + `DM Sans`) e o efeito físico de lombada/páginas da Estante garantam contraste WCAG AA impecável.
- **Capa vetorial SVG (`theme.cover_svg`, *fallback* suportado):** arte geométrica minimalista em `assets/cover.svg`.

O leitor oferece controles persistentes para **tema de papel** (`Claro` / `Sépia` / `Escuro`), **tamanho de texto** (`16px` a `26px`), **largura da página** (`Estreita 60ch` / `Padrão 68ch` / `Ampla 84ch`) e **família tipográfica** (`Serifada` / `Sem serifa`), além de **coletâneas** (`books/collections.yaml`) com páginas de trilha em `/coletaneas/:slug`.

### 3.3 Semântica de Componentes, Código, Gráficos e Acessibilidade de UI
- **Mapeamento visual dos 6 `callout.variant`:**
  - `intuition`: borda lateral esquerda em `--accent` + fundo `--accent-soft` + rótulo “Intuição”;
  - `pitfall`: borda lateral esquerda em `--warn` + fundo quente translúcido + rótulo “Armadilha comum”;
  - `note`: borda lateral discreta em `--border-strong` + fundo `--surface` + rótulo “Nota”;
  - `definition`: borda contínua estruturada em `--accent` + cabeçalho numerado automaticamente (“Definição X.Y”);
  - `theorem` e `proposition`: borda dupla ou barra superior em `--accent` + cabeçalho numerado (“Teorema X.Y” / “Proposição X.Y”) e rodapé opcional para `proof` com fecho tipográfico ($\square$).
- **Temas Shiki para `codewalk`:** o destaque de sintaxe acompanha o tema ativo do leitor sem caixas escuras abruptas em página clara — usar variantes editoriais de alto contraste compatíveis com o fundo `--surface` (ex.: `github-light` ou `vitesse-light` no Claro, variante quente ajustada ou `everforest-light` no Sépia, e `everforest-dark` ou `vitesse-dark` no Escuro), sempre garantindo contraste $\ge 4{,}5:1$ nos comentários e identificadores.
- **Paleta categórica segura para daltonismo (gráficos e diagramas):** derive séries de dados da família Okabe-Ito adaptada aos 3 temas — no Claro/Sépia: azul `#006ba4`, laranja `#b85000`, verde-azulado `#007556`, magenta `#9c3a70`, ocre `#7d6200`; no Escuro: azul-céu `#56b4e9`, âmbar `#e69f00`, verde-menta `#4cc9a0`, rosa `#df8ab8`, amarelo `#f0e442`. **Nunca dependa apenas de cor:** combine cor com traço (contínuo/tracejado/pontilhado), marcador ou rótulo direto na curva.
- **Interação e foco acessível:** todo elemento interativo (botões, abas, controles deslizantes, `<details>`, *links* e marcadores de animação) exibe contorno `:focus-visible` de pelo menos `2px solid var(--focus-ring)` com `outline-offset: 2px`, e mantém área clicável/de toque **$\ge 44 \times 44\text{ px}$** em dispositivos móveis.

### 3.4 Tipografia Editorial
- **Títulos de exibição (`h1`, capas, numerais):** `Lora` / `Source Serif 4` (serifada expressiva, *tracking* refinado, `line-height: 1.2`–`1.3`).
- **Corpo de prosa:** `Source Serif 4` (`line-height: 1.65`–`1.75` para leitura longa confortável em tela).
- **Interface, metadados, tabelas e rótulos de diagramas:** `DM Sans` (aplicando `font-variant-numeric: tabular-nums` em tabelas numéricas, eixos e contadores para alinhamento vertical rigoroso).
- **Código, identificadores e *shapes* de tensores:** `IBM Plex Mono`.
- **Cobertura de glifos:** todas as fontes web devem carregar os subconjuntos `latin` e **`latin-ext`**, assegurando renderização nativa de acentos do PT-BR e diacríticos de nomes e citações estrangeiras.

---

## 4. Regras de Matemática, Código e Mídia Viva

### 4.1 Matemática (KaTeX) e Verificação Computacional
- **Sintaxe estrita do KaTeX:** escreva expressões compatíveis com KaTeX em modo estrito (`\mathbf`, `\mathbb`, `\mathcal`, `\operatorname`, `\begin{aligned}...\end{aligned}`). Evite macros obscuras de pacotes LaTeX não suportados.
- **PT-BR no modo matemático:**
  - Use chaves em vírgulas decimais (`$4{,}5$`, `$\pi \approx 3{,}14$`) para impedir que o KaTeX insira espaço de pontuação após a vírgula.
  - Palavras acentuadas do português só podem aparecer dentro de `\text{...}` (ex.: `\text{custo médio}`), nunca como Unicode solto no modo matemático.
- **Equações comentadas e responsivas (zero *split-attention*):** em equações densas, prefira o campo estruturado `formula.annotations` de [BLOCK_SCHEMA.md](BLOCK_SCHEMA.md) a `\underbrace` longos (que comprimem a tipografia em telas estreitas). Quebre equações extensas em múltiplas linhas com `aligned` e garanta que o contêiner de `formula` aceite rolagem horizontal segura em *mobile* sem estourar a largura da página.
- **Notação e convenções (condicional ao domínio):** todo símbolo aparece definido antes do primeiro uso. Em livros matemáticos, estatísticos ou de engenharia, liste os símbolos no apêndice de notação; em livros não matemáticos (ex.: História, Filosofia, Design), substitua-o por um **apêndice de convenções terminológicas e glossário**. Quando um símbolo mudar de convenção local entre partes, registre a mudança explicitamente.
- **Verificação computacional obrigatória:** todo cálculo numérico em `worked_example`, tabelas quantitativas ou soluções de exercícios deve ser recomputado por *script* em **Python ou no *runtime* da linguagem alvo** (ex.: Node.js, R, Rust, *Structured Query Language* — SQL), com *scripts* e relatórios persistidos em `books/<slug>/verification/` (tolerância zero a erros aritméticos).

### 4.2 Código (`codewalk` e Fragmentos)
- **Propósito didático:** código no texto existe para tornar um mecanismo preciso e inspecionável, **não** para despejar *boilerplate* de produção.
- **Contrato executável vs. pseudocódigo:** todo `codewalk` declara explicitamente `executable: true` (código real testado automaticamente no *pipeline*) ou `executable: false` (trecho ilustrativo ou pseudocódigo). Para pseudocódigo didático, use `language: "pseudocode"`, que aciona o *fallback* limpo no Shiki sem falsos erros de destaque.
- **Anotações vinculadas ao texto:** use `annotations` (`lines`, `note`, `shape?`, `eq_ref?`) para conectar linhas críticas a tipos, dimensões (`# (B, T, d) -> (B, H, T, d_k)` em *Machine Learning* — ML — ou esquemas relacionais em SQL) e à equação ou regra de negócio correspondente.
- **Contrato com exercícios:** não entregue linha por linha no texto principal o código exato que um exercício de `engineering` pede para o leitor reconstruir — apresente os contratos, invariantes e peças conceituais, deixando a síntese para o exercício e a implementação de referência comentada na solução oculta.

### 4.3 Matriz de Escolha de Mídia Viva (Não Usar Mídia por Vaidade)
Use a ferramenta visual mais simples que resolva perfeitamente a dificuldade cognitiva:

| Tipo de Mídia | Bloco e Contrato (`BLOCK_SCHEMA.md`) | Quando usar | Quando NÃO usar |
|---|---|---|---|
| **Diagrama Técnico / Esquema** | `diagram` com `engine: "mermaid" \| "svg_asset" \| "image_asset" \| "react_component"` | Arquiteturas, fluxos de dados ou processos, grafos, árvores, relações espaciais fixas (`mermaid`, `svg_asset`, `react_component`) e gráficos/capturas temáticos legados (`image_asset`). | Quando uma tabela simples de 3 linhas já bastar ou quando a imagem exigir *Lightbox*, `hotspots` ou layout editorial `split` (prefira `figure`). |
| **Figura Editorial & Leitura Anotada** | `figure` com `src`, `kind` (`photo` \| `archival` \| `map` \| `illustration`), `layout` (`inline` \| `wide` \| `split`), `hotspots?` e *Lightbox* nativo | Fotografias documentais, documentos de arquivo, mapas verificados e ilustrações conceituais que se beneficiam de ampliação em *Lightbox*, leitura lado a lado (`split` + `body`) ou pontos numerados (`hotspots`) para guiar o olhar sem *split-attention*. | Como imagem decorativa genérica sem papel argumentativo, ou para fotos/mapas/arquivos fabricados por IA (estritamente proibido na Seção 5.4). |
| **Galeria & Comparação Visual** | `gallery` com `mode: "grid" \| "carousel" \| "compare"`, `columns?` e `items` | `grid` para pranchas comparativas simultâneas (2–3 colunas); `carousel` para séries sequenciais ou etapas visuais; `compare` (exatamente 2 imagens) para contraste interativo antes/depois (mudanças urbanas, cartográficas, restaurações ou efeitos de parâmetros). | Para agrupar imagens desconexas sem critério comparativo ou em `compare` com imagens de proporções/enquadramentos incompatíveis. |
| **Linha do Tempo Cronológica** | `timeline` com `events` (`date`, `title`, `summary`, `details?`, `tag?`, `cite?`) | Cronologias históricas, marcos científicos, evoluções institucionais ou genealogias técnicas em que a ordem temporal e a rastreabilidade por fonte (`cite` em `references.yaml`) estruturam a compreensão. | Para listas não ordenadas no tempo ou passos algorítmicos sem dimensão histórica (prefira `list` ou `diagram`). |
| **Gráfico Declarativo de Dados** | `chart` com `kind: "line" \| "bar" \| "area"`, `labels`, `series`, `annotations?`, `source?` | Séries quantitativas, comparações categóricas e curvas verificadas que dispensam simulador interativo — renderizadas nativamente em SVG na paleta Okabe-Ito adaptada aos 3 temas, com anotações de marco diretamente nos eixos `x` e `y`. | Quando manipular parâmetros ao vivo for essencial para a intuição (use `interactive_lab`) ou quando houver apenas 2–3 números triviais que cabem na prosa. |
| **Laboratório Interativo** | `interactive_lab` com `widget`, `props`, `predict_prompt`, `fallback_summary` | Quando **manipular um parâmetro** desbloqueia a intuição: deslocamento de curvas de oferta e demanda em Economia, escala tipográfica e grade em Design, filas e latência em Sistemas, *slider* de temperatura $\tau$/*top-$p$* ou ângulo rotacional em ML. | Para efeitos decorativos sem hipótese pedagógica nem previsão explícita (`predict_prompt`). |
| **Animação Controlada** | `animation` com `engine: "manim_video" \| "react_animation"`, `poster` e `steps` | Transformações geométricas contínuas ou processos temporais difíceis de ver estaticamente (decomposição vetorial, *tiling* de memória, evolução de trajetórias ou diagramas SVG animados passo a passo via `react_animation`). | Quando um diagrama estático, `gallery` (`compare`) ou *slider* interativo explicar melhor (vídeo é passivo; prefira interatividade quando couber). |

### 4.4 Regras Obrigatórias para Toda Mídia Visual
1. **Zero *Split-Attention*:** rótulos, números de passo (①②③), `hotspots` em `figure`, `annotations` em `chart` e dimensões ficam **integrados ao visual**, não escondidos em legendas distantes.
2. **Tematização obrigatória nos 3 temas:**
   - SVGs (`svg_asset`), diagramas Mermaid, gráficos declarativos (`chart` em Okabe-Ito), linhas do tempo (`timeline`) e *widgets* React usam `currentColor` e variáveis CSS semânticas (nunca cores fixas ilegíveis no Sépia ou no Escuro).
   - Imagens em `diagram` (`image_asset`), `figure` e `gallery` usam `theme_mode` apropriado (ou variante dedicada `src_dark` para gráficos e capturas de interface); **é proibido aplicar `filter: invert()` (`theme_mode: invert`)** em fotografias (`photo`), documentos de arquivo (`archival`), mapas (`map`), pinturas ou vídeos.
   - **Contrato técnico para vídeos Manim (`engine: "manim_video"`):** renderizar sobre **palco editorial escuro neutro `#1a1f1d`** (nunca preto puro `#000000`), emoldurado com `1px solid var(--line)` e cantos arredondados; exibir a legenda fora do vídeo no tema ativo do leitor; fornecer dupla codificação **MP4 H.264 + WebM VP9**, proporção **16:9** e resolução **≥ 720p** (variantes separadas `src` / `src_dark` e `poster` / `poster_dark` só são geradas quando explicitadas no `SPEC.md`).
3. **Acessibilidade e movimento reduzido:** toda mídia visual (`diagram`, `figure`, cada item de `gallery`, `chart` e `animation`) exige `alt` e `caption` descritivos; todo `interactive_lab` exige `predict_prompt` e `fallback_summary`; `hotspots` em `figure`, *Lightbox* e controles de `gallery` (`carousel`/`compare`) e `timeline` (`details`) devem ser operáveis por teclado e respeitar área de toque $\ge 44 \times 44\text{ px}$; toda `animation` respeita `prefers-reduced-motion` (exibindo `poster` estático — obrigatório em `manim_video`, opcional em `react_animation` —, controles manuais de *play/pause* e marcadores clicáveis `steps`).
4. **Inspeção visual real:** toda capa (`cover.jpg` / `cover.svg`), `diagram`, `figure` (incluindo *Lightbox* e `hotspots`), `gallery`, `timeline`, `chart`, `interactive_lab` e `animation` precisa ser renderizada no navegador nos **3 temas (Claro, Sépia e Escuro)**, em ***desktop* e *mobile***, e inspecionada visualmente antes da aprovação — zero texto sobreposto, zero corte lateral, zero contraste insuficiente e zero rolagem horizontal quebrada.

---

## 5. Citações, Fontes e Honestidade Epistemológica

### 5.1 Bibliografia Autocontida e Tipos de Fonte (`references.yaml`)
- **Independência por livro:** cada livro mantém seu próprio arquivo `references.yaml`, sem acoplamento global entre volumes de áreas distintas.
- **Proibição absoluta de fabricação:** **nunca** invente autores, títulos, anos, *Uniform Resource Locators* (URLs), *Digital Object Identifiers* (DOIs), resultados numéricos ou atribuições de ideias a obras. Toda citação no texto (`[@chave]`) precisa existir e estar verificada no `references.yaml` do livro.
- **Cobertura além de artigos acadêmicos:** utilize os campos opcionais de `references.yaml` para registrar fontes de qualquer domínio com rastreabilidade completa:
  - **Livros:** autor, ano, título, editora, edição e, quando aplicável, tradutor e ano da edição traduzida;
  - **Documentação oficial e normas técnicas:** organização/projeto, título, **versão** (ex.: `PostgreSQL 17`, `WCAG 2.1`), URL estável e **data de acesso**;
  - **Fontes históricas e filosóficas primárias:** distinguir explicitamente o **ano original** da composição ou primeira publicação e o ano/dados da **edição crítica** consultada (ex.: *Adam Smith, 1776 [ed. 1996]*);
  - **Bases estatísticas e relatórios institucionais:** órgão emissor (ex.: Instituto Brasileiro de Geografia e Estatística — IBGE, Banco Mundial, Organização Mundial da Saúde — OMS), título da série ou relatório, período coberto, versão/revisão e data de acesso.
- **Referências e *links* externos:** prefira fontes primárias estáveis (DOI, arXiv, documentação oficial versionada, arquivos públicos e livros clássicos).

### 5.2 Uso de `[@chave]`, Localizadores e Bloco `quote`
- **Citação parentética vs. narrativa:** o token `[@chave]` renderiza uma referência parentética ou numerada, **nunca** o nome do autor como sujeito da frase.
  - *Correto (parentético):* “A atenção escalonada estabiliza a variância dos produtos internos [@vaswani2017attention].”
  - *Correto (narrativo):* “Conforme demonstram Vaswani et al. [@vaswani2017attention], o fator $1/\sqrt{d_k}$ evita a saturação da *softmax*.”
  - *Incorreto:* “Segundo [@vaswani2017attention], o fator evita saturação.”
- **Localizadores precisos:** em livros, fontes primárias, leis ou artigos extensos, inclua localizadores dentro da citação (`[@chave, p. 42]`, `[@chave, cap. 3]`, `[@chave, § 2.1]`) para permitir conferência imediata pelo leitor.
- **Fidelidade no bloco `quote` e em `timeline`:** reproduza citações diretas **literalmente** conforme a fonte. Marque supressões com `[...]`, esclarecimentos editoriais entre colchetes (`[o autor refere-se a...]`) e traduções feitas pelo redator com `[tradução nossa]`. Preencha sempre `attribution` com autor/obra/página e vincule `cite` à chave correspondente em `references.yaml` (mesma regra aplicável a `timeline.events[].cite`).
- ***Popovers* instantâneos de citação e referência cruzada no leitor:** o leitor da Estante exibe ***popovers* instantâneos** ao pairar ou focalizar citações `[@chave]` (mostrando autores, ano, título, veículo, nota e *link* direto sem retirar o leitor do parágrafo) e referências cruzadas internas (`#id` e `<docId>#<id>`, exibindo prévia imediata de equações, definições, teoremas ou blocos referenciados). Por isso, dê `id` semântico e `title`/`label` claros aos blocos que serão referenciados no texto.

### 5.3 Fato Empírico, Exemplo Sintético, Convenções e Divergências
- **Dados empíricos vs. exemplos sintéticos:** ao citar medições reais, séries históricas, gráficos (`chart`) ou *benchmarks* de *hardware*, registre sempre o contexto verificável (fonte em `source`/`references.yaml`, período, unidade, modelo, *hardware* e precisão). Quando criar números simplificados apenas para ilustrar uma conta, tabela ou gráfico didático, rotule explicitamente o exemplo como **sintético/ilustrativo** — nunca apresente dados fabricados como evidência empírica.
- **Convenções explícitas:** quando houver mais de uma convenção legítima na literatura (ex.: vetores linha vs. coluna, indexação em `0` vs. `1`, taxas nominais vs. reais), declare claramente qual o livro adota e justifique a escolha.
- **Escolas de pensamento e interpretações divergentes:** em domínios com debates abertos ou escolas concorrentes (como Economia, Filosofia, História, Sociologia ou políticas públicas), apresente o consenso consolidado separadamente das controvérsias ativas, explicite os pressupostos de cada corrente e cite autores representativos de perspectivas distintas sem disfarçar posição editorial como fato consensual.

### 5.4 Honestidade Epistemológica para Imagens e Fontes Visuais
A integridade visual segue o mesmo rigor da bibliografia:

- **Proibição absoluta de fabricação por IA em registros documentais:** **NUNCA gere com Inteligência Artificial (IA)** imagens marcadas como `kind: photo`, `kind: archival` ou `kind: map` em `figure` (nem itens equivalentes em `gallery` ou `diagram` com caráter documental). Fotografias, documentos de arquivo, manuscritos, pinturas históricas e mapas exigem **fontes reais verificáveis** (por exemplo, domínio público, *Wikimedia Commons*, acervos museológicos, bibliotecas nacionais ou órgãos cartográficos oficiais), sempre acompanhadas de `credit`, `year` e `license` honestos e conferidos.
- **Usos explicitamente permitidos e recomendados de geração de imagem:**
  - **Ilustrações conceituais originais (`figure` com `kind: illustration`):** esquemas editoriais, metáforas visuais e diagramas ilustrativos criados especificamente para ensinar um conceito, sempre creditados honestamente como ilustração original do livro ou da plataforma;
  - **Capas editoriais de livro (`theme.cover_image`):** capas ilustradas em proporção **3:4** (ex.: `assets/cover.jpg`) geradas via subagente `image-generator` com arte *full-bleed* **sem texto, letras ou números embutidos**, deixando toda a tipografia editorial, lombada e sombreamento 3D sob responsabilidade exclusiva do componente `BookCard3D` da Estante.
