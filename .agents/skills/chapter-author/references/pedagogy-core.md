# Núcleo Pedagógico Universal (`pedagogy-core.md`)

> Contrato cognitivo e estrutural válido para **todo capítulo** da Estante, independentemente do domínio. Combine sempre com **um único** guia de modo (`mode-stem.md`, `mode-interpretativo.md` ou `mode-empirico.md`).

---

## 1. Os Dois Eixos Editoriais (`profile` × `epistemic_mode`)

Todo capítulo opera na interseção de dois eixos declarados em `SPEC.md` / `book.yaml` (com overrides opcionais no cabeçalho do capítulo):

- **Eixo 1 — `profile` (profundidade e *scaffolding*, Kalyuga et al. — Reversão da Expertise):**
  - `introdutorio`: máxima *Concept Image*, alto *scaffolding* narrativo/visual, 2–3 exercícios, `sanity_check`/`insight` opcionais.
  - `pratico`: construir e diagnosticar por contratos, invariantes e *trade-offs*; *scaffolding* médio, 3–5 exercícios, `sanity_check`/`insight` obrigatórios (exceto `warmup`).
  - `academico`: rigor formal ou exegético completo sem saltos; *scaffolding* enxuto na base, 4–6 exercícios, `sanity_check`/`insight` obrigatórios (exceto `warmup`).
- **Eixo 2 — `epistemic_mode` (como o domínio constrói e testa conhecimento):**

| `epistemic_mode` | Motor de verdade e evidência | Blocos distintivos | Guia de modo |
|---|---|---|---|
| `formal` | Definições, teoremas, provas e contraexemplos | `callout` (`theorem`/`proof.idea`), `formula.intuition`, `worked_example` | `mode-stem.md` |
| `construtivo` | Invariantes de sistema, algoritmos, complexidade e código executável | `codewalk` enxuto, `worked_example` (`subgoal`), `chart` (`y_scale: log`), `interactive_lab` | `mode-stem.md` |
| `interpretativo` | Fontes primárias, causalidade histórica e debate historiográfico | `quote` (`primary_source`), `worked_example` (`source_analysis`), `timeline`, `figure`, `table` (`comparison`) | `mode-interpretativo.md` |
| `empirico` | Episódios reais, modelos estilizados, séries quantitativas e experimentos | `chart` (`annotations` + `source`), `worked_example` (`case_study`), `table` (`source`), `interactive_lab` | `mode-empirico.md` |
| `argumentativo` | Reconstrução de premissas, inferências, objeções e distinções conceituais | `quote` (`primary_source`), `worked_example` (`argument_analysis`), `table` (`comparison`) | `mode-interpretativo.md` |
| `projetual` | Requisitos, restrições, prototipagem, crítica de artefatos e *trade-offs* | `worked_example` (`design_critique`), `gallery` (`compare`), `figure` (`hotspots`), `interactive_lab` | `mode-empirico.md` |

---

## 2. Anatomia do Capítulo em 6 Estágios

> **Ordem natural (sem títulos mecânicos idênticos):** a anatomia organiza a progressão cognitiva — nunca copie nomes de estágios como títulos de `heading`.

### Estágio 0 — Fratura Produtiva *(5–8 linhas, `lead: true`, zero jargão novo)*
- Abra o capítulo **antes do `chapter_contract`** com um parágrafo (`lead: true`, opcionalmente um 2.º parágrafo curto) que cria uma fratura cognitiva concreta: um número paradoxal, um erro real, um documento que contradiz o senso comum ou uma falha de sistema.
- **Zero jargão novo** e zero fórmulas pesadas aqui: o leitor deve *sentir* o problema com o vocabulário que já possui.

### Estágio 1 — `chapter_contract` Compacto Pós-Gancho
- Posicione `chapter_contract` **imediatamente após a Fratura Produtiva e antes do 1.º `heading`** (nunca depois de um `heading`).
- Mantenha-o enxuto: `prerequisites` honestos e 2–4 `objectives` verificáveis (*“derivar”*, *“comparar”*, *“diagnosticar”*).
- `context` e `key_terms` são **opcionais**: só preencha `context` quando precisar explicitar ponte não óbvia com capítulos anteriores, e `key_terms` quando houver 3–5 peças novas genuinamente úteis como pré-treino (Mayer).

### Estágio 2 — Espiral de Entendimento *(2–4 seções `h2`)*
- **Orçamento de Interatividade de Elementos (Sweller):** cada seção `h2` resolve **1 mecanismo central** com no máximo **3 a 5 elementos acoplados** simultaneamente. Avance em espiral (*enactive → iconic → symbolic*, Bruner) e sempre construa a *Concept Image* antes da *Concept Definition* (Tall & Vinner).
- **Intuição na prosa principal, não em caixas:** escreva analogias, motivações e limites de analogia diretamente na prosa corrente. Reserve `callout` (`intuition`, `note`, `pitfall`) para alertas de alto valor; **proibido empilhar caixas coladas** (sempre intercale prosa conectiva entre dois `callout`s ou entre `callout` e `worked_example`).
- **Mídia costurada antes e depois:** nunca solte um `diagram`, `figure`, `gallery`, `chart`, `timeline`, `animation` ou `interactive_lab` órfão. Antes do bloco, diga ao leitor o que observar (ou faça prever via `predict_prompt`); depois do bloco, extraia em 1–2 frases o que o visual revelou. Zero *split-attention*: rótulos, `hotspots` (3–6) e `annotations` ficam no próprio visual.

### Estágio 3 — Ponte Submetizada / Autópsia
- Posicione **1 a 2 `worked_example`** *just-in-time* (0–1 em `introdutorio`) logo após os conceitos centrais, usando `steps[].subgoal` para explicitar a estrutura transferível e `faded: true` + `prompt` no passo final (*backward fading*, Renkl & Atkinson).
- Quando um passo precisar de tabela, gráfico, citação ou fórmula rica, use `steps[].blocks` (`SubBlock[]`).
- Use `callout` (`variant: "pitfall"`) para autopsiar o erro clássico mais perigoso da seção, não para trivialidades.

### Estágio 4 — Micro-Prompts Mnemônicos (`checkpoint` *Paper-First*)
- Insira **1 a 2 `checkpoint`** por capítulo nos pontos de virada conceitual — sempre em formato aberto/falsificável no papel ou mentalmente (**zero `choices` ou `ordering`**).
- **Auditoria obrigatória nos 5 critérios de Matuschak:**
  1. ***Focused*** — testa **uma única** distinção, previsão ou consequência;
  2. ***Precise*** — pergunta fechada e falsificável (jamais *“você entendeu X?”*);
  3. ***Consistent*** — admite a mesma resposta correta cada vez que o leitor revisita o capítulo;
  4. ***Tractable*** — respondível em 15–45 segundos só com o que acabou de ser lido;
  5. ***Effortful*** — exige recuperar ou aplicar o mecanismo (não copiar uma frase da linha anterior).
- Inclua sempre **critério objetivo de autoavaliação** dentro de `checkpoint.answer` (recolhida por padrão). Quando a resposta for naturalmente um escalar verificável, pode incluir **`numeric_check`** opcional (o que torna **`verified_by` obrigatório** e exige validação contra `ESTANTE_NUMERIC_CHECKS_JSON`).

### Estágio 5 — Fronteira Conceitual, Exercícios *Paper-First* & Síntese
- Explicite os limites do modelo/método antes dos exercícios.
- **Exercícios (`exercise`) no padrão *Paper-First*:** o leitor resolve no **papel, lápis e borracha** — **zero `choices`, zero `ordering` (*Proof Blocks*) e zero placar/nota**. Os rótulos de seção, arquétipos, dicas e gabarito adaptam-se automaticamente aos **6 `epistemic_mode`** via `app/src/lib/epistemicLabels.ts` (ver manual completo em [problem-sets.md](./problem-sets.md)).
  - `cap00`: usa **1–2 `level: "guiding"`** (sem `number`, `hint`/`hints`, `solution`, `archetype`, `difficulty` ou `numeric_check`).
  - `cap01`: sem intercalação com capítulos técnicos anteriores.
  - `cap02+` e **Cadernos de Problemas (`practice/*.yaml`)**: combine **`archetype`** (`apply | variation_chain | claim_eval | construct | critique | synthesis`) + **`difficulty`** (`1`–`5`), `paper_time_min?` e `source_chapters?` (intercalando `>= 2` capítulos).
  - **Dicas e oráculo:** prefira `hints` em camadas progressivas anti-spoiler (`orientation` → `tool` → `key_idea`; mutuamente exclusivo com `hint`) e use `numeric_check?` apenas quando o problema termina naturalmente em um escalar (nunca escalarize provas; `verified_by` obrigatório).
  - **Gabarito auditável em 1 clique (`solution`):** `verdict?` (obrigatório em `claim_eval`, em texto livre sem simplismo binário), `strategy`, `steps`, `audit_points` (3–4 critérios objetivos sem duplicar `steps`), `common_pitfall`, `alternative_approach?` (2.ª via real, opcional), `sanity_check`, `insight` (obrigatórios em `pratico`/`academico` exceto `warmup`) e `verified_by`.
- **Fechamento:** 1 parágrafo curto (3–4 linhas) ligando o que foi resolvido à fratura que abre o próximo capítulo (ou síntese final no último capítulo), seguido de `references` quando houver fontes citadas.

---

## 3. Faixas Elásticas de Ritmo e Legibilidade

| Métrica | Alvo saudável | Sinal de alerta |
|---|---|---|
| Leitura visível (prosa + exemplos + checkpoints) | **1.800–2.800 palavras** (6–15 min) | > 3.200 palavras ou > 18 min (dividir/enxugar) |
| Prática (exercícios + soluções + exploração de labs) | **700–1.200 palavras** (fora do teto de leitura) | Soluções telegráficas (< 400 pal.) ou repetitivas |
| Comprimento de parágrafo | Mediana **35–55 palavras**; p90 **≤ 85 palavras** | Blocos > 110 palavras sem quebra |
| Título de seção (`heading` `level: 2`) | **3–7 palavras** (cabe limpo no `MarginMiniToc`) | Títulos longos (> 10 pal.) ou genéricos (*"Introdução"*) |

---

## 4. Checklist Anti-*AI-Slop* (Revisão Obrigatória)

- **Travessões (`—`):** no máximo **8 por 1.000 palavras**. Prefira pontos finais, vírgulas ou parênteses quando a frase ficar ofegante.
- **Exclamações (`!`):** no máximo **2 por capítulo** (idealmente `0`–`1` em prosa acadêmica).
- **Zero bordões mecânicos de LLM:** elimine rigorosamente muletas como:
  - *“Onde a analogia deixa de valer:”* / *“Limite explícito:”* (integre o limite naturalmente na frase: *“A imagem ajuda até aqui, mas falha quando...”*);
  - *“Note que...”* / *“Observe que...”* em abertura repetitiva de parágrafo;
  - *“É crucial...”* / *“É fundamental...”* / *“Vale ressaltar que...”*;
  - *“Dominamos agora...”* / *“Neste capítulo exploraremos...”* / *“Em suma...”* / *“Mergulhemos...”*.
- **Zero duplicação entre blocos:** não repita em `exercise` o mesmo cálculo numérico já feito no `worked_example` ou em exercício anterior do mesmo capítulo.
