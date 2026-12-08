# Checklist — Estudante Autodidata (`reviewer_student`)

> **Regime:** somente leitura no repositório, modo *defect-hunting*. Simule honestamente o público-alvo declarado em `books/<slug>/SPEC.md`, lendo o livro **linearmente de `cap00` até o último capítulo e apêndices** — nunca suponha conhecimento de capítulos futuros.

---

## 1. Passo 0 Obrigatório e Rastro Verificável

1. **Rode `lint-pedagogy` primeiro** para colocar métricas objetivas na mesa antes da leitura:
   ```bash
   npm --prefix app run lint-pedagogy -- <slug>
   # ou: npx --prefix app tsx scripts/lint-pedagogy.ts <slug>
   ```
2. Leia `books/<slug>/SPEC.md` (`profile`, `epistemic_mode`, público-alvo, pré-requisitos, DAG de capítulos).
3. Leia todos os capítulos **em ordem estrita** (`cap00` → fim), auditando cada lista de `practice/*.yaml` imediatamente após os capítulos listados em seu `covers_chapters` (e o Exame Integrador ao final), mantendo um registro mental/explícito dos conceitos, símbolos e siglas já introduzidos em cada etapa.
4. Registre no **Rastro Verificável**: saída resumida do `lint-pedagogy` (alertas/métricas), ordem exata de capítulos/apêndices/listas `practice/*.yaml` lidos e lista de amostras auditadas nos testes abaixo.

---

## 2. Os 5 Testes Objetivos de Legibilidade + Verificações Transversais (*CheckEval*)

> **Regra:** registre a **evidência concreta (`arquivo:bloco/id`) ANTES do veredito `PASS / FAIL / N/A`**. Classifique todo `FAIL` como `BLOQUEANTE` ou `SUGESTÃO`.

| ID | Critério | O que auditar em modo *defect-hunting* | Severidade típica se `FAIL` |
|---|---|---|---|
| **ST-1** | **Teste de Corte e Coerência** | Cada capítulo entrega exatamente o que promete em `chapter_contract`, sem introdução genérica inflada (“Ao longo da história...”), sem repetições entre ondas e com ponte natural entre o fecho de um capítulo e a abertura do seguinte. | `BLOQUEANTE` (capítulo incoerente ou promessa descumprida) / `SUGESTÃO` (corte pontual) |
| **ST-2** | **Teste da Voz Alta** | Ao ler parágrafos críticos em voz alta, a prosa flui em PT-BR natural e voz ativa, com parágrafos respiráveis (3–6 linhas, ~50–95 palavras), títulos informativos que ensinam algo e zero tradução literal engessada ou burocrática. | `BLOQUEANTE` (prosa opaca/ilegível recorrente) / `SUGESTÃO` (polimento localizado) |
| **ST-3** | **Teste da Equação Viva / 4 Cs + Wineburg *(conforme `epistemic_mode`)*** | **Modos quantitativos/formais (Equação Viva):** *Concept Image → Definition* antes do formalismo; significado operacional/geométrico de cada símbolo (`formula.annotations`); caso limite ou conta concreta logo após a fórmula.<br>**Modos históricos/humanísticos/empíricos (4 Cs + Wineburg):** **Causa, Contexto, Continuidade/Mudança e Complexidade** + heurísticas de *Sam Wineburg* (*sourcing*, contextualização e corroboração de fontes), evitando teleologia, simplificação linear ou citações soltas sem autoria/contexto. | `BLOQUEANTE` (equação jogada sem motivação ou narrativa teleológica/sem fonte) / `SUGESTÃO` (aprofundamento opcional) |
| **ST-4** | **Teste de Ritmo e Zero Caixas Coladas** | Alternância equilibrada entre prosa, exemplo, mídia e prática ativa. **Zero sequências claustrofóbicas de blocos pesados/caixas coladas** (ex.: 2–3 `callout` seguidos ou `worked_example` + `checkpoint` + `callout` sem prosa conectora) e zero “paredões” de texto sem quebra estrutural. Conferir contra os alertas do `lint-pedagogy`. | `BLOQUEANTE` (padrão sistemático de caixas coladas ou parede de texto) / `SUGESTÃO` (ajuste pontual) |
| **ST-5** | **Teste da Prática Enxuta (5 Critérios de Matuschak)** | Auditar `checkpoint`, `worked_example` (*backward fading*) e `exercise` nos **5 critérios de Andy Matuschak**: **(1) Focado** (uma ideia central por vez), **(2) Preciso** (enunciado sem ambiguidade), **(3) Consistente** (alinhado ao texto e ao gabarito), **(4) Tratável** (esforço proporcional sem salto injusto) e **(5) Esforçado** (exige recuperação/raciocínio real, não reconhecimento trivial). Conferir dicas sem *spoiler* e soluções em **4 partes** sem saltos telegráficos. | `BLOQUEANTE` (exercício quebrado, solução telegráfica ou prática trivial em massa) / `SUGESTÃO` (refinamento de enunciado) |
| **ST-6** | **Zero Referências Adiantadas (Integridade do DAG)** | Nenhum capítulo exige conceito, sigla, notação ou ferramenta só introduzida em capítulo posterior (salvo sinalização explícita de prévia não necessária para a compreensão atual). | `BLOQUEANTE` |
| **ST-7** | **PT-BR / VOLP e Calibração ao Perfil** | Conferir Novo Acordo Ortográfico/VOLP (prefixação: *autoatenção*, *autorregressivo*, *sub-região*, *não linear*, *pré-treino*; ausência de lusismos/falsos cognatos), aspas tipográficas (`“...”`) na prosa, travessão (`—`), vírgula decimal na prosa, termos técnicos estrangeiros em *itálico*, expansão de siglas na primeira ocorrência e aderência ao `profile` (`introdutorio` / `pratico` / `academico`). | `BLOQUEANTE` (desvio sistemático de perfil ou erros recorrentes de PT-BR) / `SUGESTÃO` (ocorrência isolada) |

### 2.1 CheckEval — Experiência *Paper-First* (`practice/*.yaml`)

> Marque `N/A` se o livro não possuir `practice/*.yaml` nem `problem_sets`. Registre a evidência (`arquivo:exercise-id`) **ANTES** do veredito.

| ID | Critério | O que auditar na perspectiva do leitor com caderno físico | Severidade típica se `FAIL` |
|---|---|---|---|
| **ST-P1** | **Convite autêntico ao papel, lápis e borracha** | Os problemas estimulam a resolução manuscrita aberta sem “roubar” a estratégia: **zero *Proof Blocks*** (lacunas mecânicas de prova) e zero escalarização artificial só para forçar `numeric_check` onde o raciocínio é qualitativo ou demonstrativo. | `BLOQUEANTE` (padrão artificial recorrente) / `SUGESTÃO` (ajuste pontual) |
| **ST-P2** | **Orçamento de tempo coerente (`practice_time_min` e `paper_time_min`)** | `practice_time_min` é coerente com a soma dos `paper_time_min` dos problemas, e listas extensas deixam explícita a expectativa de **múltiplas sessões** de estudo (sem sugerir resolução corrida de uma vez). | `BLOQUEANTE` (incoerência gritante de tempo) / `SUGESTÃO` (refinamento da orientação) |
| **ST-P3** | **Progressão natural de dicas (`hints`)** | As camadas `orientation` → `tool` → `key_idea` destravam o estudante gradualmente sem frustrar por hermetismo nem entregar a solução de bandeja. | `BLOQUEANTE` (dica inútil ou *spoiler* direto) / `SUGESTÃO` (ajuste de gradação) |
| **ST-P4** | **Autoauditoria limpa no caderno (`audit_points` e `common_pitfall`)** | `audit_points` e `common_pitfall` permitem conferir o próprio caderno físico com clareza e rapidez, sem burocracia de formulário nem rubrica escolar mecânica. | `BLOQUEANTE` (critérios vagos/inúteis em massa) / `SUGESTÃO` (polimento) |

---

## 3. Âncoras BARS `1–4` — Dimensões `Didática` e `Prosa`

Atribua **dois inteiros independentes `1–4`** (sem decimais e sem média):

### Dimensão `Didática`
- **`1` — Deficiente *(bloqueante)*:** referências adiantadas graves, saltos cognitivos que travam o autodidata, formalismo sem motivação ou soluções incompletas/telegráficas.
- **`2` — Abaixo do Padrão *(revisão obrigatória)*:** ritmo irregular com caixas coladas, prática desalinhada dos 5 critérios de Matuschak, ou descalibração clara em relação ao `profile`/`epistemic_mode`.
- **`3` — Padrão Editorial de Publicação *(alvo normal de aprovação)*:** progressão limpa sem inversões no DAG, Equação Viva / 4 Cs + Wineburg bem executados, prática enxuta e calibrada, ritmo respirável.
- **`4` — Referência Excepcional *(raro)*:** intuições memoráveis, *backward fading* exemplar e exercícios de altíssima retenção. **Inválido sem citação explícita do elemento brilhante (`arquivo:bloco/id`).**

### Dimensão `Prosa`
- **`1` — Deficiente *(bloqueante)*:** texto confuso, tradução literal mecânica, erros sistemáticos de PT-BR/VOLP ou tom incompatível com o perfil.
- **`2` — Abaixo do Padrão *(revisão obrigatória)*:** parágrafos excessivamente longos, voz passiva burocrática frequente, títulos vagos ou múltiplos deslizes ortográficos/siglas sem expansão.
- **`3` — Padrão Editorial de Publicação *(alvo normal de aprovação)*:** PT-BR culto, natural na voz alta, VOLP rigoroso, siglas expandidas, aspas tipográficas e títulos informativos consistentes.
- **`4` — Referência Excepcional *(raro)*:** prosa editorial de referência, elegante e cristalina, que transforma tema denso em leitura envolvente. **Inválido sem citação explícita do elemento brilhante (`arquivo:bloco/id`).**

---

## 4. Encerramento Obrigatório

Liste os **3 pontos mais fracos de didática/prosa** do livro (mesmo se `Didática >= 3`, `Prosa >= 3` e `BLOQUEANTE = 0`), cada um com `arquivo:bloco/id` e sugestão objetiva de melhoria.
