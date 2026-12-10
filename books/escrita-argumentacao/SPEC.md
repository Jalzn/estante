# SPEC — A Arte de Expor Ideias (`escrita-argumentacao`)

- **Slug / Volume:** `escrita-argumentacao` / `"06"`
- **Título / Subtítulo:** `A Arte de Expor Ideias` — `Clareza, Argumentação e Prosa de Não Ficção`
- **Descrição (Estante):** `Da cirurgia da frase ao modelo de Toulmin, do Princípio da Pirâmide ao ensaio crítico e à revisão implacável: um guia prático e culto para pensar, argumentar e escrever não ficção com rigor e clareza em português.`
- **Domínio / Coletânea:** `Cultura & Argumentação` / `cultura-humanidades` *(ordem `1`)*
- **Relacionados (`related_books`):** `["matematica-discreta", "transformers-llms"]`
- **Tags:** `["escrita", "argumentação", "retórica", "ensaio", "pensamento crítico", "comunicação", "clareza"]`
- **Perfil (`profile`):** `pratico`
  - **Justificativa obrigatória de `profile`:** O leitor busca aprimorar sua capacidade concreta de organizar pensamentos, construir argumentos sólidos e expor ideias por escrito em não ficção (memorandos, artigos explicativos, ensaios e críticas). O perfil `pratico` combina profundidade intelectual real (Aristóteles, Montaigne, Mill, Orwell, Machado, Toulmin, Williams, Pinker, Booth, Minto) com conversão imediata de cada conceito em protocolos de diagnóstico, arquitetura e reescrita — oferecendo curva de prática equilibrada nos níveis 2–4. O perfil `introdutorio` ficaria suave demais na prática de cirurgia textual e auditoria de argumentos sutis, enquanto `academico` desviaria o foco para teoria filosófica da argumentação abstrata em detrimento da escrita concreta.
- **Modo Epistêmico (`epistemic_mode`):** `argumentativo`
  - **Justificativa do modo:** O critério central de rigor neste volume é a solidez inferencial e comunicativa do texto: teses delimitadas, evidências pertinentes, garantias implícitas auditáveis, antecipação honesta das objeções mais fortes (*steelmanning*) e clareza sintática verificável em análises comparativas antes/depois (`argument_analysis` e `source_analysis`).
- **Overrides por capítulo *(livros híbridos)*:** `Nenhum` (todo o volume mantém consistência `pratico` / `argumentativo`).
- **Idioma / Status / Versão / Aprovação:** `pt-BR` / `publicado` / `"1.0"` / `2026-12-09` *(aprovado pelo usuário e pela Banca Tripla)*

---

## 1. Público-Alvo, Pré-Requisitos e Promessa

- **Leitor real:** Profissional, estudante universitário ou autodidata de formação ampla que já lê temas complexos (ciência, tecnologia, economia, história) e deseja transformar leitura e reflexão em textos de não ficção claros, persuasivos e intelectualmente honestos — de memorandos de decisão a ensaios críticos.
- **Pré-requisitos (`prerequisites` — únicas coisas pressupostas; todo o resto deve ser ensinado antes de usar):**
  - Leitura fluente em português e prática cotidiana de leitura ou escrita profissional/acadêmica.
  - Nenhum pré-requisito em lógica formal, linguística ou teoria literária *(pontes com demonstração dedutiva em `matematica-discreta` e com geração de texto em `transformers-llms` são autocontidas)*.
- **Promessa central (ao concluir, o leitor será capaz de):**
  1. Diagnosticar e reescrever frases burocráticas, ambíguas ou travadas usando princípios explícitos de sujeito/verbo, cadeia *conhecido → novo*, posição de ênfase e corte de gordura verbal.
  2. Estruturar argumentos defensáveis (tese, evidência, garantia implícita, qualificador e refutação), desmontar falácias reais em contexto e responder à versão mais forte da objeção rival (*steelmanning*).
  3. Escolher conscientemente a macroestrutura adequada ao propósito do texto — Pirâmide SCQA para memorandos e textos de decisão, ou arco ensaístico para artigos e ensaios críticos — e executar uma revisão disciplinada em quatro passadas, mantendo voz própria mesmo usando IA como editor crítico.

---

## 2. Escopo, Fio Condutor e Voz Editorial

- **O que ENTRA em profundidade:**
  - Escrita como instrumento de pensamento e cura da *Maldição do Conhecimento* (Pinker).
  - Clareza e energia da frase em português: nominalizações, voz ativa/passiva, cadeia *conhecido → novo*, paralelismo, corte de *clutter* e pontuação lógica (Williams & Bizup, Zinsser, Orwell, Othon M. Garcia, Bechara).
  - Arquitetura argumentativa: teses defensáveis, modelo de Toulmin (6 elementos), indução/analogia/autoridade/causalidade (Weston, Booth), lógica informal pragmática, falácias em contexto e *steelmanning* (Walton, Mill).
  - Macroestrutura: engenharia do parágrafo, Princípio da Pirâmide / SCQA / MECE (Minto), arco ensaístico (Montaigne, Orwell, Machado), aberturas, objeções e conclusões.
  - Retórica clássica aplicada (*ethos*, *pathos*, *logos*, entimema, ironia controlada — Aristóteles, Cícero, Swift, Nabuco, Machado) e quatro gêneros concretos (memo técnico, texto explicativo, ensaio de ideias e crítica de texto).
  - Protocolo de revisão em 4 passadas (*reverse outline*, garantias, cirurgia de frases, leitura em voz alta) e autoria crítica frente aos LLMs.
- **O que FICA FORA *(base objetiva para eventuais waivers na Banca)*:**
  - Escrita de ficção literária (romances, contos, criação de personagens, poesia) — tema de futuro volume na mesma coletânea.
  - Fórmulas mecânicas de redação de vestibulares/ENEM e normatização bibliográfica burocrática (ABNT/APA).
  - Lógica simbólica formal e demonstrações matemáticas (já cobertas no volume relacionado `matematica-discreta`).
  - Manual exaustivo de gramática normativa escolar (apenas a gramática funcional que afeta clareza, coesão e ritmo entra em cena).
- **Fio condutor (*running example* / arco narrativo):** **O Dossiê de Três Debates Contemporâneos** — ao longo das 5 Partes, acompanhamos a evolução concreta de três textos em construção: (1) um *memo* de engenharia sobre **política de trabalho remoto vs. presencial**, (2) um artigo explicativo/argumentativo sobre **uso de IA em salas de aula**, e (3) um ensaio cívico sobre **mobilidade urbana e espaço público**. Os mesmos rascunhos começam opacos e enviesados na Parte I e vão sendo dissecados, reconstruídos via Toulmin, testados por *steelmanning*, reorganizados em SCQA ou arco ensaístico e lapidados na revisão final da Parte V.
- **Voz editorial:** Ensaística culta, direta e elegante (1.ª pessoa plural inclusiva na análise; imperativo claro e respeitoso em *checkpoints* e oficinas práticas). Zero jargão acadêmico gratuito, zero tom de “coach corporativo” e zero bordões de IA. O próprio texto do livro deve exemplificar em cada parágrafo os padrões de clareza, concisão e ritmo que ensina.
- **Analogias aprovadas:**
  - *Cirurgia / edição como escultura por subtração* (cortar gordura revela o esqueleto; limite: cortar demais sem evidência esvazia o argumento).
  - *Argumento como ponte de engenharia* (evidência = pilares, tese = tabuleiro, garantia implícita = treliça invisível que conecta pilares e tabuleiro; limite: argumentos humanos admitem graus de plausibilidade, não carga binária exata).
  - *Leitura em voz alta como teste de túnel de vento acústico* (expõe onde a respiração e a sintaxe colidem).
- **Analogias proibidas / armadilhas conceituais:**
  - Tratar “escrever bem” como “falar bonito” ou acumular sinônimos eruditos (oposto direto da clareza).
  - Tratar voz passiva ou adjetivos como “proibidos em qualquer hipótese” (o livro ensina *quando* a passiva é legítima — por exemplo, para preservar a cadeia *conhecido → novo*!).
  - Reduzir falácias a “cartas de trunfo em latim” para encerrar debates sem responder ao mérito do argumento.

---

## 3. Identidade Visual na Estante (`book.yaml` + Capa)

| Token | Hex | Contraste verificado | Regra WCAG AA |
|---|---|---|---|
| `cover_bg` | `#281c33` | — | Fundo da capa 3D (berinjela-tinta profundo) |
| `cover_ink` | `#f5f0e8` | `14,19:1` sobre `cover_bg` | ≥ 4,5:1 |
| `cover_accent` | `#e2c896` | `9,92:1` sobre `cover_bg` | ≥ 4,5:1 |
| `accent_light` | `#513266` | `9,80:1` (Claro `#f8f7f3`) · `8,58:1` (Sépia `#f2e7d3`) | ≥ 4,5:1 |
| `accent_dark` | `#cfaee8` | `9,30:1` (Escuro `#161717`) · `8,39:1` (Elevado `#1f2120`) | ≥ 4,5:1 |

- **Capa:** `cover_image: "assets/cover.jpg"` *(3:4 full-bleed via `image-generator`, **zero texto embutido**, terço superior ~38% e faixa inferior ~12% escuros e limpos para a tipografia do `BookCard3D`)* + `cover_svg: "assets/cover.svg"` (fallback vetorial na mesma paleta restrita `#281c33`, `#f5f0e8`, `#e2c896`).
- **Conceito visual da capa:** Gravura editorial minimalista em marfim e ouro antigo sobre papel-algodão berinjela profundo (`#281c33`), evocando um bico de pena geométrico se desdobrando em arcos arquitetônicos simétricos e nós de ramificação argumentativa (pensamento estruturado virando prosa).

---

## 4. Arquitetura em Partes, Capítulos Atômicos e DAG

> **Regra anti-inversão:** nenhum capítulo pode depender de conceito de capítulo posterior. Prefixo obrigatório de IDs por capítulo: `capXX-...`. Nenhum documento usa o ID reservado `problemas`.

### Parte I (`parte-1`) — Pensar no Papel e Dominar a Frase

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap00` | O Mapa da Escrita de Ideias e da Argumentação | 8 min | `—` | `—` | — | Por que escrever é pensar sob restrição; mapa visual das 5 Partes; apresentação do Dossiê de Três Debates e 2 questões `guiding`. |
| `cap01` | Escrever para Descobrir e a Maldição do Conhecimento | 11 min | `—` | `—` | `cap00` | Rascunho exploratório vs. prosa comunicativa; a *Maldição do Conhecimento* (Pinker); o contrato de atenção e estilo clássico vs. burocrático. |
| `cap02` | Sujeitos, Verbos e a Cirurgia da Clareza | 12 min | `—` | `—` | `cap01` | Nominalizações, agentes ocultos e voz passiva legítima vs. opaca (Williams & Bizup); laboratório interativo `sentence-surgery-lab`. |
| `cap03` | Coesão, Ritmo e Corte de Gordura em Português | 12 min | `—` | `—` | `cap02` | Cadeia *conhecido → novo*, posição de ênfase, paralelismo, corte de *clutter* (Orwell/Zinsser) e pontuação lógica (Garcia/Bechara); laboratório `cohesion-flow-lab`. |

### Parte II (`parte-2`) — A Arquitetura do Argumento

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap04` | Da Opinião à Tese Defensável | 11 min | `—` | `—` | `cap01`, `cap02` | Tema vs. fato vs. opinião vs. tese arguível; especificidade, falsificabilidade argumentativa e fronteira explícita de escopo. |
| `cap05` | O Modelo de Toulmin: Evidências, Garantias e Limites | 13 min | `—` | `—` | `cap04` | Os 6 elementos de Toulmin (*Claim, Data, Warrant, Backing, Qualifier, Rebuttal*), foco na garantia implícita; SVG + laboratório `toulmin-builder-lab`. |
| `cap06` | Indução, Analogia, Autoridade e Causalidade na Prosa | 12 min | `—` | `—` | `cap05` | Como sustentar e auditar evidências não dedutivas (Weston/Booth): generalização, analogias estruturais vs. falsas, fontes e causalidade vs. correlação. |
| `cap07` | Falácias Reais, Ônus da Prova e *Steelmanning* | 13 min | `—` | `—` | `cap05`, `cap06` | Lógica informal pragmática (Walton) e princípio da caridade (Mill): espantalho, falso dilema, *motte-and-bailey*, petição de princípio e reconstrução *steelman*; SVG + laboratório `fallacy-steelman-lab`. |

### Parte III (`parte-3`) — Do Parágrafo ao Texto Completo

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap08` | A Engenharia do Parágrafo e das Transições | 11 min | `—` | `—` | `cap03`, `cap05` | O parágrafo como unidade de raciocínio (Garcia): tópico frasal, desenvolvimento por contraste/exemplo/causa e transições orgânicas sem muletas. |
| `cap09` | Pirâmide SCQA vs. Arco Ensaístico: Escolhendo a Macroestrutura | 13 min | `—` | `—` | `cap04`, `cap08` | Princípio da Pirâmide, SCQA e MECE (Minto) para memos e decisões vs. arco ensaístico (pergunta → tensão → virada → síntese); SVG + laboratório `structure-architect-lab`. |
| `cap10` | Aberturas, Antecipação de Objeções e Conclusões que Avançam | 11 min | `—` | `—` | `cap07`, `cap09` | Ganchos precisos sem clichê, arquitetura da seção de objeções/concessões e conclusões que abrem implicações reais. |

### Parte IV (`parte-4`) — Retórica, Credibilidade e Gêneros da Vida Intelectual

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap11` | *Ethos*, *Pathos*, *Logos* e a Confiança do Leitor | 12 min | `—` | `—` | `cap05`, `cap07` | Tríade aristotélica, entimema, concessão honesta e ironia controlada (Aristóteles, Cícero, Swift, Nabuco, Machado); SVG + `timeline` da prosa de ideias. |
| `cap12` | Memos Técnicos, Documentos de Decisão e Textos Explicativos | 12 min | `—` | `—` | `cap02`, `cap09`, `cap10` | Anatomia antes/depois de um *memo* decisório de 1–2 páginas (*trade-offs*, riscos, recomendação) e de um texto explicativo denso e acessível. |
| `cap13` | O Ensaio Crítico, a Crítica de Texto e o Uso de Metáforas e Dados | 12 min | `—` | `—` | `cap06`, `cap09`, `cap11` | Estrutura do ensaio de ideias (Montaigne, Orwell, Machado), ética da crítica/resenha construtiva, metáforas vivas vs. mortas e dados integrados à prosa. |

### Parte V (`parte-5`) — Revisão Implacável e Autoria na Era da IA

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap14` | O Protocolo de Revisão em Quatro Passadas | 12 min | `—` | `—` | `cap03`, `cap09`, `cap12`, `cap13` | Separação entre rascunho e edição: esboço reverso (*reverse outline*), auditoria de garantias/objeções, cirurgia de frases/corte de 20% e revisão em voz alta; SVG `protocolo-revisao.svg`. |
| `cap15` | Escrever com Voz Própria na Era dos Modelos de Linguagem | 12 min | `—` | `—` | `cap01`, `cap11`, `cap14` | Escrita como treino cognitivo insubstituível (ponte com `transformers-llms`); diagnóstico dos tiques de *AI-slop*; protocolo de uso de IA como editor adversarial sem ceder autoria; fechamento do volume. |

### Apêndices (`appendices[]`)

| ID | Rótulo | Título | Conteúdo |
|---|---|---|---|
| `apendice-a` | Apêndice A | Protocolos de Bolso: Frases, Argumentos, Memos e Revisão | Listas de checagem prontas para consulta durante a redação e a revisão de qualquer texto de não ficção. |
| `apendice-b` | Apêndice B | Catálogo Operacional de Falácias Informais e Vícios de Prosa | Tabela de diagnóstico rápido (sintoma no texto → nome do problema → pergunta de auditoria → reescrita) para falácias e vícios sintáticos. |
| `apendice-c` | Apêndice C | Glossário Operacional, Bibliografia Completa e Roteiro de Leituras | Siglas, glossário de A a Z com âncoras, bibliografia integral (`include_all: true`) e roteiro de leituras na coletânea `cultura-humanidades`. |

### Mapa de Cadernos de Problemas (`practice/` e `problem_sets`)

> Padrão *Paper-First* adaptado ao modo `argumentativo`: oficinas de reescrita no papel, reconstrução de argumentos, auditoria de textos reais e construção de contra-argumentos por caridade interpretativa. Sem `numeric_check` artificial (`runner: none`; verificação documental rastreável).

| Parte / Escopo | ID da Lista (`practice/*.yaml`) | Vínculo (`book.yaml`) | Capítulos (`covers_chapters`) | Arquétipos prioritários (`argumentativo`) | Meta & `difficulty` (1–5) | Verificação |
|---|---|---|---|---|---|---|
| Parte I | `pratica-parte-01` | `parts[0].practice` | `cap01`–`cap03` | `apply`, `variation_chain`, `critique`, `construct` | 12 (`1–5`) | Documental |
| Parte II | `pratica-parte-02` | `parts[1].practice` | `cap04`–`cap07` | `claim_eval`, `critique`, `construct`, `variation_chain` | 12 (`1–5`) | Documental |
| Parte III | `pratica-parte-03` | `parts[2].practice` | `cap08`–`cap10` | `apply`, `construct`, `critique`, `synthesis` | 12 (`1–5`) | Documental |
| Parte IV | `pratica-parte-04` | `parts[3].practice` | `cap11`–`cap13` | `claim_eval`, `critique`, `construct`, `synthesis` | 12 (`1–5`) | Documental |
| Parte V | `pratica-parte-05` | `parts[4].practice` | `cap14`–`cap15` | `critique`, `variation_chain`, `construct`, `synthesis` | 12 (`1–5`) | Documental |
| Exame Integrador | `exame-integrador` | `problem_sets[0]` | `cap01`–`cap15` | `synthesis`, `claim_eval`, `critique`, `construct` | 15 (`2–5`) | Documental |

---

## 5. Convenções Terminológicas, Notação e Verificação

- **Termos estrangeiros:** em *itálico* quando sem tradução única consolidada e sempre glosados na 1.ª ocorrência (*steelmanning* / reconstrução caridosa; *strawman* / espantalho; *motte-and-bailey*; *clutter* / gordura verbal; *reverse outline* / esboço reverso; *hedging* / atenuação defensiva; *ethos*, *pathos*, *logos*). Em português consolidado: “tese”, “garantia implícita”, “qualificador”, “refutação”, “tópico frasal”, “memorando” (ou *memo*), “nominalização”.
- **Siglas (expansão obrigatória na 1.ª ocorrência do livro):**
  - **SCQA** — *Situation–Complication–Question–Answer* (Situação–Complicação–Questão–Resposta)
  - **MECE** — *Mutually Exclusive, Collectively Exhaustive* (Mutuamente Exclusivo e Coletivamente Exaustivo)
  - **IA** — Inteligência Artificial
  - **LLM** — *Large Language Model* (Grande Modelo de Linguagem)
- **Formatação:** PT-BR sob Novo Acordo Ortográfico (VOLP), aspas tipográficas `“...”`, travessões controlados (`≤ 8/1k`), exclamações controladas (`≤ 2/cap.`), citações sempre parentéticas (`Aristóteles [@aristoteles_retorica]`).
- **Tabela de termos globais congelados:**

| Termo | Significado congelado | Escopo |
|---|---|---|
| Tese (ou Afirmação) | Proposição específica, discutível e sustentável que o texto defende (*Claim* em Toulmin) | Global |
| Evidência (ou Dados) | Fatos, exemplos, séries, fontes primárias ou premissas observáveis que apoiam a tese (*Data*) | Global |
| Garantia implícita | Princípio geral ou regra de inferência — frequentemente tácita — que autoriza passar da evidência à tese (*Warrant*) | `cap05`–`cap15` |
| Qualificador | Marcador explícito do grau de força ou escopo da tese (“na maioria dos casos”, “em redes densas”) | `cap05`–`cap15` |
| Refutação / Condição de exceção | Circunstância explícita em que a tese deixa de valer ou precisa ser restringida (*Rebuttal*) | `cap05`–`cap15` |
| *Steelmanning* | Reconstrução da versão mais forte, coerente e caridosa do argumento rival antes de avaliá-lo | `cap07`–`cap15` |
| Nominalização | Transformação de um verbo ou adjetivo de ação em substantivo abstrato (“realizar a avaliação” em vez de “avaliar”) | `cap02`–`cap15` |
| Cadeia *conhecido → novo* | Princípio de coesão segundo o qual o início da frase retoma informação dada e o final introduz a informação nova sob ênfase | `cap03`–`cap15` |

- **Bloco STEM & Código:**
  - **Notação/shapes:** `N/A`
  - **Linguagem de `codewalk`:** `N/A`
  - ***Runner* em `books/escrita-argumentacao/verification/`:** `none` *(verificação documental rigorosa contra `references.yaml`, localizadores precisos e checagem de fontes primárias em Domínio Público)*.

---

## 6. Contratos Congelados de Mídia Viva, Editorial e Dados

> **Honestidade visual inviolável:** nenhum ativo `photo`, `archival` ou `map` será gerado por IA. Toda a mídia visual do volume é original e analítica (capa 3:4 editorial, 6 diagramas SVG semânticos, 5 laboratórios React interativos e 1 `timeline` histórica documentada), além de citações primárias (`quote` `primary_source`) verificadas em obras em Domínio Público.

### 6.1 Diagramas (`diagram`) e Linha do Tempo (`timeline`)

| ID | Cap. | Bloco / `engine` | `src` | Origem & Licença | Objetivo visual & `alt` |
|---|---|---|---|---|---|
| `cap00-diag-mapa` | `cap00` | `diagram` (`svg_asset`) | `assets/diagrams/mapa-jornada.svg` | Original (Estante) | Mapa das 5 Partes (Frase → Argumento → Macroestrutura → Retórica/Gêneros → Revisão/IA) + Dossiê de Três Debates. |
| `cap05-diag-toulmin` | `cap05` | `diagram` (`svg_asset`) | `assets/diagrams/toulmin-anatomia.svg` | Original (Estante) | Anatomia completa do modelo de Toulmin (Evidência → Tese via Garantia + Sustento, modulada por Qualificador e Refutação) aplicada a um caso concreto. |
| `cap07-diag-steelman` | `cap07` | `diagram` (`svg_asset`) | `assets/diagrams/steelman-espectro.svg` | Original (Estante) | Espectro de integridade dialógica: do *ad hominem* e espantalho (*strawman*) à reconstrução caridosa (*steelman*) e síntese produtiva. |
| `cap09-diag-piramide-ensaio` | `cap09` | `diagram` (`svg_asset`) | `assets/diagrams/piramide-vs-ensaio.svg` | Original (Estante) | Contraste lado a lado entre Pirâmide SCQA (*top-down*, conclusão primeiro) e Arco Ensaístico (pergunta → tensão → virada → síntese). |
| `cap11-diag-retorica` | `cap11` | `diagram` (`svg_asset`) | `assets/diagrams/retorica-triade.svg` | Original (Estante) | Triângulo retórico de Aristóteles (*ethos*, *pathos*, *logos*) acoplado ao entimema e aos seus desvios (manipulação, pedantismo, sentimentalismo). |
| `cap11-timeline-prosa` | `cap11` | `timeline` | — | Verificado em `references.yaml` | Marcos da prosa argumentativa e do ensaio: Aristóteles (séc. IV a.C.) → Cícero (55 a.C.) → Montaigne (1580) → Swift (1729) → Mill (1859) → Nabuco/Machado (1883–1897) → Orwell (1946) → Toulmin (1958) → Williams/Minto/Pinker (1981–2014). |
| `cap14-diag-revisao` | `cap14` | `diagram` (`svg_asset`) | `assets/diagrams/protocolo-revisao.svg` | Original (Estante) | Fluxo de revisão em 4 passadas (Esboço Reverso → Garantias & Objeções → Cirurgia de Frases → Leitura em Voz Alta) mostrando por que editar frases antes da estrutura desperdiça esforço. |

### 6.2 Laboratórios Interativos (`interactive_lab`)

| ID | Cap. | Widget (`app/src/widgets/escrita-argumentacao/`) | Contrato de `props` | `predict_prompt` & `fallback_summary` |
|---|---|---|---|---|
| `cap02-lab-cirurgia` | `cap02` | `sentence-surgery-lab` | `{ preset?: 'memo-burocratico' \| 'passiva-oculta' \| 'nominalizacao-academica' \| 'clausula-empilhada', stage?: 0 \| 1 \| 2 \| 3 }` | `predict_prompt` sobre qual transformação (recuperar agente, desnominalizar verbo ou cortar rodeio) produz a maior queda de carga cognitiva sem perder precisão; `fallback_summary`. |
| `cap03-lab-coesao` | `cap03` | `cohesion-flow-lab` | `{ preset?: 'trabalho-remoto' \| 'ia-sala-aula' \| 'transporte-urbano', mode?: 'travado' \| 'conhecido-novo' \| 'enfase-final' }` | `predict_prompt` sobre por que um parágrafo gramaticalmente correto parece desconexo quando quebra a cadeia *conhecido → novo* — e o que muda ao manter a passiva legítima para preservar o tópico; `fallback_summary`. |
| `cap05-lab-toulmin` | `cap05` | `toulmin-builder-lab` | `{ preset?: 'trabalho-remoto' \| 'ia-ensino' \| 'faixa-onibus' \| 'salario-minimo', stressTest?: 'none' \| 'atacar-garantia' \| 'enfraquecer-dado' \| 'ativar-excecao' }` | `predict_prompt` sobre qual componente cede primeiro quando o leitor contesta a garantia implícita vs. quando surge uma condição de exceção (*rebuttal*); `fallback_summary`. |
| `cap07-lab-falacias` | `cap07` | `fallacy-steelman-lab` | `{ preset?: 'motte-bailey' \| 'falso-dilema' \| 'espantalho' \| 'correlacao-causal', responseMode?: 'fraca' \| 'tecnica' \| 'steelman' }` | `predict_prompt` sobre a diferença de persuasão e honestidade entre rotular a falácia em latim vs. reconstruir o *steelman* e refutar o núcleo real; `fallback_summary`. |
| `cap09-lab-estrutura` | `cap09` | `structure-architect-lab` | `{ preset?: 'memo-remoto' \| 'ensaio-ia' \| 'proposta-urbana', blueprint?: 'caotico' \| 'piramide-scqa' \| 'arco-ensaio' }` | `predict_prompt` sobre como a mesma coleção de 6 blocos de argumento altera a compreensão imediata de um leitor apressado (SCQA) vs. um leitor reflexivo (Arco Ensaístico); `fallback_summary`. |

---

## 7. Exercícios, Verificação e Plano de Ondas (Fase 1)

- **Alvo de exercícios por capítulo:** `cap00` com 2 `guiding`; `cap01`–`cap15` com **4–5 exercícios *Paper-First*** (`warmup`/`apply`, `fading`/`variation_chain`, `application`/`construct`, `diagnosis`/`critique`, `claim_eval` e `interleaved` a partir de `cap02`) com `hints` progressivas sem *bottom-out spoilers*, `audit_points`, `common_pitfall`, `sanity_check`, `insight` e `verified_by` documental rastreável.
- **Cadernos de Problemas:** 5 cadernos por Parte (`pratica-parte-01`–`05`, 12 problemas cada) + `exame-integrador` (15 problemas transversais `difficulty: 2–5`), cada um sob **Rodada Adversarial Editorial** focada em neutralidade anti-spoiler, coerência argumentativa e zero vazamento fora de `covers_chapters`.
- **Verificação:** `runner: none` — validação via `validate-book`, `lint-pedagogy --strict`, `sync-catalog --check`, `check-urls`, testes unitários Vitest dos 5 laboratórios React e verificação documental contra `references.yaml`.

| Onda | Papéis paralelos | Fronteiras disjuntas de escrita | Entregas do *Wave Rollup* |
|---|---|---|---|
| **Onda 1 (Parte I)** | Escritores A–C + Mídia 1A/1B/1C + Capa | `cap00`–`cap03`; `cover.jpg`, `cover.svg`, `mapa-jornada.svg`, `sentence-surgery-lab`, `cohesion-flow-lab`; depois `pratica-parte-01` + Adversarial | Registro dos 2 labs, siglas expandidas, âncoras Parte I, *commit & push*. |
| **Onda 2 (Parte II)** | Escritores A–D + Mídia 2A/2B/2C | `cap04`–`cap07`; `toulmin-anatomia.svg`, `steelman-espectro.svg`, `toulmin-builder-lab`, `fallacy-steelman-lab`; depois `pratica-parte-02` + Adversarial | Registro dos 2 labs, âncoras Parte II, *commit & push*. |
| **Onda 3 (Parte III)** | Escritores A–C + Mídia 3A/3B | `cap08`–`cap10`; `piramide-vs-ensaio.svg`, `structure-architect-lab`; depois `pratica-parte-03` + Adversarial | Registro do lab `cap09`, âncoras Parte III, *commit & push*. |
| **Onda 4 (Parte IV)** | Escritores A–C + Mídia 4A | `cap11`–`cap13`; `retorica-triade.svg`; depois `pratica-parte-04` + Adversarial | Conferência da `timeline` e fontes primárias em DP, *commit & push*. |
| **Onda 5 (Parte V) & Fase 2** | Escritores A–B + Mídia 5A + Apêndices A–C + `pratica-parte-05` + `exame-integrador` | `cap14`–`cap15`, `protocolo-revisao.svg`, `apendice-a..c`, `pratica-parte-05`, `exame-integrador` + Adversariais | Hard Gate Camada 1 100% verde + *commit & push*. |
| **Fases 3–4** | Banca Tripla (Especialista, Estudante, Visual/UX) → Fixers → Release `v1.0` | Auditoria em 3 camadas (CheckEval + BARS `1–4`), limpeza `/tmp/`, promoção `publicado`. | Publicação oficial na Estante (`cultura-humanidades`). |

---

## 8. Bibliografia Verificada Inicial (`references.yaml`)

- `[@aristoteles_retorica]` — Aristóteles (séc. IV a.C.), *Retórica* — *ethos*, *pathos*, *logos*, entimema e gêneros retóricos.
- `[@cicero_oratore]` — Marco Túlio Cícero (55 a.C.), *De Oratore* — *inventio*, *dispositio* e *elocutio*.
- `[@montaigne1580ensaios]` — Michel de Montaigne (1580–1595), *Os Ensaios* — origem do ensaio como exame cético e descoberta de pensamento.
- `[@swift1729modest]` — Jonathan Swift (1729), *A Modest Proposal* — ironia argumentativa e *reductio ad absurdum* em prosa.
- `[@mill1859liberty]` — John Stuart Mill (1859), *On Liberty* — defesa do confronto honesto com a versão mais forte das objeções (*steelmanning*).
- `[@nabuco1883abolicionismo]` — Joaquim Nabuco (1883), *O Abolicionismo* — prosa argumentativa e cívica em português do Brasil.
- `[@machado_semana]` — Machado de Assis (1892–1897), *A Semana* — precisão sintática, economia verbal e ironia analítica em português.
- `[@orwell1946politics]` — George Orwell (1946), *Politics and the English Language* — precisão lexical, antijargão e metáforas vivas vs. mortas.
- `[@toulmin2003uses]` — Stephen E. Toulmin (2003 [1958]), *The Uses of Argument* — anatomia prática do argumento em 6 componentes.
- `[@zinsser2006writing]` — William Zinsser (2006 [1976]), *On Writing Well* — corte de *clutter*, simplicidade, unidade e voz em não ficção.
- `[@williams2017style]` — Joseph M. Williams e Joseph Bizup (2017), *Style: Lessons in Clarity and Grace* — clareza da frase, personagens/ações, coesão *old → new* e ênfase.
- `[@booth2016craft]` — Wayne C. Booth et al. (2016), *The Craft of Research* — tese, razões, evidências, garantias e antecipação de objeções.
- `[@weston2018rulebook]` — Anthony Weston (2018), *A Rulebook for Arguments* — regras práticas de argumentos por exemplo, analogia, autoridade e causalidade.
- `[@minto2009pyramid]` — Barbara Minto (2009 [1987]), *The Pyramid Principle* — estrutura *top-down*, SCQA e princípio MECE.
- `[@pinker2014sense]` — Steven Pinker (2014), *The Sense of Style* — *Maldição do Conhecimento*, estilo clássico e arquitetura sintática.
- `[@walton2008informal]` — Douglas Walton (2008), *Informal Logic: A Pragmatic Approach* — lógica informal, falácias em contexto dialógico e ônus da prova.
- `[@garcia2010comunicacao]` — Othon M. Garcia (2010), *Comunicação em Prosa Moderna* — estrutura do parágrafo, tópico frasal e argumentação em língua portuguesa.
- `[@bechara2019gramatica]` — Evanildo Bechara (2019), *Moderna Gramática Portuguesa* — referência normativa do português brasileiro para pontuação e coesão sintática.

---

## 9. Checklist de Aprovação Humana (Fase 0)

- [x] `book.yaml` inicial, coletânea (`cultura-humanidades`, ordem `1`), `related_books` (`matematica-discreta`, `transformers-llms`) e `CATALOG.md` (`sync-catalog`) consistentes.
- [x] `profile` (`pratico`, com justificativa), `epistemic_mode` (`argumentativo`) e ausência de *overrides* definidos.
- [x] Escopo *in/out*, pré-requisitos, fio condutor e voz editorial congelados.
- [x] Paleta (WCAG AA ≥ 4,5:1, verificada de `8,39:1` a `14,19:1`) e conceito da capa definidos.
- [x] DAG de 16 capítulos + 3 apêndices sem inversões, prefixos de ID e mapa de Cadernos de Problemas (`practice/` e `problem_sets`, sem ID reservado `problemas`) conferidos.
- [x] Convenções, *runner* de verificação (`none`, verificação documental) e contratos de mídia (6 SVGs, 5 laboratórios React, 1 `timeline`, zero imagens documentais por IA) congelados.
- [x] `references.yaml` inicial verificado em fontes primárias e congelado.
- [x] **Aprovação explícita do usuário registrada para disparar a Fase 1.**
