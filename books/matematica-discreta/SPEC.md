# SPEC — Matemática Discreta e Lógica (`matematica-discreta`)

- **Slug / Volume:** `matematica-discreta` / `"05"`
- **Título / Subtítulo:** `Matemática Discreta e Lógica` — `Demonstrações, Estruturas Finitas, Combinatória e Teoria dos Grafos`
- **Descrição (Estante):** `Da lógica proposicional e técnicas de demonstração à criptografia RSA, funções geradoras e fluxo máximo em redes: a fundação rigorosa do raciocínio discreto com laboratórios interativos e verificação computacional.`
- **Domínio / Coletânea:** `Matemática` / `matematica` *(ordem `2`)*
- **Relacionados (`related_books`):** `["algebra-linear"]`
- **Tags:** `["matemática discreta", "lógica matemática", "demonstrações", "teoria dos números", "combinatória", "teoria dos grafos", "matemática"]`
- **Perfil (`profile`):** `academico`
  - **Justificativa obrigatória de `profile`:** O perfil `academico` é o único que constrói verdadeira fluência em leitura e escrita de demonstrações formais (equivalência entre boa ordenação e indução forte, diagonalização de Cantor, Teorema Fundamental da Aritmética, corretude do RSA, Inclusão–Exclusão, Teorema de Hall e Fluxo Máximo–Corte Mínimo), servindo de base rigorosa para toda a coletânea `matematica` e para cursos de Algoritmos, Probabilidade e Ciência da Computação. O perfil `introdutorio` evitaria demonstrações estruturais indispensáveis, enquanto `pratico` reduziria a teoria discreta a receitas algorítmicas sem fundação lógica.
- **Modo Epistêmico (`epistemic_mode`):** `formal`
  - **Justificativa do modo:** O critério principal de verdade neste volume é a prova matemática dedutiva verificável passo a passo — apoiada por contraexemplos mínimos que demarcam fronteiras de hipóteses e por verificação computacional exata em Python (`int` de precisão arbitrária, `math`, `fractions`, `itertools`) para testar instâncias, algoritmos discretos e identidades combinatórias.
- **Overrides por capítulo *(livros híbridos)*:** `Nenhum` (todo o livro mantém consistência `academico`/`formal`).
- **Idioma / Status / Versão / Aprovação:** `pt-BR` / `publicado` / `"1.0"` / `2026-12-08` *(aprovado pelo usuário; Banca Tripla Fase 3 e Fase 4 concluídas com 0 bloqueantes)*

---

## 1. Público-Alvo, Pré-Requisitos e Promessa

- **Leitor real:** Estudante universitário ou autodidata disciplinado em Matemática, Ciência da Computação, Engenharia ou áreas quantitativas que deseja dominar a linguagem formal das demonstrações matemáticas e as estruturas fundamentais do universo discreto — sem pular da intuição informal para provas obscuras.
- **Pré-requisitos (`prerequisites` — únicas coisas pressupostas; todo o resto deve ser ensinado antes de usar):**
  - Álgebra elementar do ensino médio (polinômios, potências, equações de 1.º e 2.º graus e manipulação básica de frações).
  - Familiaridade básica com operações aritméticas sobre inteiros e leitura de expressões simbólicas simples.
  - Nenhum pré-requisito prévio de Cálculo, Álgebra Linear ou demonstração formal *(conexões pontuais com matrizes e autovalores são autocontidas e remetem ao volume irmão `algebra-linear`)*.
- **Promessa central (ao concluir, o leitor será capaz de):**
  1. Formalizar afirmações em lógica proposicional e de predicados, diagnosticar falácias e redigir demonstrações rigorosas (direta, contrapositiva, contradição, indução forte/estrutural e invariantes).
  2. Operar com segurança sobre conjuntos, relações de equivalência, ordens parciais, funções bijetoras, cardinalidades infinitas (Cantor) e aritmética modular até a corretude matemática da criptografia RSA.
  3. Resolver problemas de contagem exata (bijeções, casa dos pombos, inclusão–exclusão, recorrências e funções geradoras) e provar resultados estruturais em grafos (árvores, planaridade, coloração, emparelhamentos de Hall e fluxo máximo–corte mínimo).

---

## 2. Escopo, Fio Condutor e Voz Editorial

- **O que ENTRA em profundidade:**
  - Lógica proposicional (conectivos, tabelas-verdade, equivalências, formas normais CNF/DNF, satisfatibilidade SAT) e lógica de predicados (quantificadores $\forall/\exists$, alternância de escopo, regras de inferência).
  - Arquitetura de demonstrações: prova direta, contrapositiva, redução ao absurdo, exaustão de casos, existência construtiva/não construtiva, unicidade e contraexemplos mínimos.
  - Conjuntos, conjunto das partes, produto cartesiano, leis de De Morgan, álgebra booleana introdutória e paradoxo de Russell.
  - Relações binárias, propriedades, fechos (reflexivo, simétrico, transitivo), relações de equivalência/partições, ordens parciais (*posets*), diagramas de Hasse e ordenação topológica.
  - Funções (injetivas, sobrejetivas, bijetoras, composição, inversa, imagem e pré-imagem) e cardinalidade de conjuntos finitos e infinitos (enumerabilidade de $\mathbb{Z}$ e $\mathbb{Q}$, diagonalização de Cantor e $|A| < |\mathcal{P}(A)|$).
  - Princípio da Boa Ordenação (PBO), indução matemática simples, indução forte, indução estrutural, máquinas de estados, invariantes de laço e terminação (variantes bem fundados).
  - Teoria elementar dos números: divisibilidade, algoritmo da divisão, Algoritmo de Euclides e Euclides Estendido (Identidade de Bézout), Teorema Fundamental da Aritmética, aritmética modular ($\mathbb{Z}_n$), Teorema Chinês dos Restos (TCR), Pequeno Teorema de Fermat, função totiente $\varphi(n)$, Teorema de Euler e criptografia RSA.
  - Combinatória enumerativa: princípios da soma/produto/divisão, estrelas e barras, identidades binomiais, contagem dupla, Princípio da Casa dos Pombos (e Erdős–Szekeres / Ramsey $R(3,3)=6$), Princípio da Inclusão–Exclusão (desarranjos $D_n$ e $\varphi(n)$), relações de recorrência lineares (com ponte para autovalores em `algebra-linear`), Teorema Mestre, funções geradoras ordinárias (séries formais, frações parciais, números de Catalan) e introdução à probabilidade discreta (espaços finitos, aniversário, linearidade da esperança).
  - Teoria dos grafos: graus, lema do aperto de mãos, matriz de adjacência ($A^k$), travessias BFS/DFS, circuitos eulerianos vs. ciclos hamiltonianos, árvores, árvores geradoras mínimas (Kruskal/Prim via propriedade do corte), planaridade (Fórmula de Euler, $K_5$ e $K_{3,3}$), coloração (bipartição, Teorema das 5 Cores), emparelhamentos (Teorema de Hall e Gale–Shapley) e redes de fluxo (Ford–Fulkerson, Edmonds–Karp e Teorema Fluxo Máximo–Corte Mínimo).
- **O que FICA FORA *(base objetiva para eventuais waivers na Banca — reservado para volumes de continuação)*:**
  - **Teoria axiomática formal de conjuntos (axiomas de ZFC completos, ordinais transfinitos e Lema de Zorn)** e **metalógica avançada (Teoremas de Completude e Incompletude de Gödel)** — mencionados apenas como horizonte conceitual; reservados para *Lógica Matemática & Fundamentos*.
  - **Teoria de Autômatos, Gramáticas Formais, Máquinas de Turing e Teoria da Complexidade (NP-completude / Cook–Levin)** — apenas SAT é motivado no `cap01` e caminhos hamiltonianos no `cap16`; desenvolvimento completo reservado para *Teoria da Computação & Algoritmos*.
  - **Teoria dos Números Algébrica e Analítica** (reciprocidade quadrática, curvas elípticas, Teorema dos Números Primos) e **Estruturas Algébricas Gerais** (grupos, anéis, corpos de Galois) — reservados para *Álgebra Abstrata*.
  - **Probabilidade contínua, Teorema Central do Limite e cadeias de Markov gerais** — reservados para *Probabilidade & Teoria da Informação*.
  - **Demonstração do Teorema das 4 Cores** e **Teorema de Kuratowski completo** (enunciados com intuição no `cap17`–`cap18`; demonstrações exaustivas ficam fora do escopo).
- **Fio condutor (*running example* / arco narrativo):** **A Rede de Comunicação Confiável (Protocolo, Chaves e Roteamento Discreto).** Acompanhamos ao longo das 5 Partes o projeto matemático de uma rede discreta de servidores que troca mensagens autenticadas: na Parte I, especificamos regras de acesso e provas de corretude lógica; na Parte II, organizamos permissões, dependências acíclicas (ordens parciais/DAGs) e codificações bijetoras; na Parte III, provamos invariantes de protocolo por indução e construímos o esquema criptográfico RSA via Euclides e aritmética modular; na Parte IV, calculamos tamanhos de espaço de chaves, probabilidades de colisão, recorrências de custo e funções geradoras; na Parte V, projetamos topologias de baixo custo (árvores geradoras mínimas), alocamos frequências sem interferência (coloração), emparelhamos tarefas/servidores (Hall) e maximizamos a vazão da rede (Fluxo Máximo–Corte Mínimo).
- **Voz editorial:** 1.ª pessoa do plural inclusiva na exposição (*“observemos”*, *“vamos demonstrar”*, *“construímos”*); imperativo direto e claro em *checkpoints* e problemas *Paper-First*; rigor dedutivo cristalino precedido por exemplos pequenos e concretos antes da generalização. Zero jargão gratuito, zero tom condescendente e zero bordões mecânicos.
- **Analogias aprovadas:**
  - **Implicação $P \to Q$ como contrato condicional:** só é quebrado quando a promessa ($P$) ocorre e a garantia ($Q$) falha — esclarece por que $P$ falso torna $P \to Q$ verdadeiro por vacuidade. *Limite explícito:* a implicação material da lógica clássica não expressa causalidade física nem temporal.
  - **Indução matemática como máquina de degraus (ou dominós) + Princípio da Boa Ordenação como “menor contraexemplo”:** ajuda a visualizar a propagação do caso base ao passo indutivo. *Limite explícito:* falha para explicar indução forte ou estrutural sem adaptar a hipótese para todos os predecessores.
  - **Rede de fluxo como sistema de tubulações com capacidades fixas e conservação de vazão nos nós internos:** torna transparente o conceito de gargalo (corte mínimo) e fluxo residual. *Limite explícito:* o fluxo reverso no grafo residual representa *cancelamento* de fluxo já enviado, não água correndo nos dois sentidos simultaneamente.
- **Analogias proibidas / armadilhas conceituais:**
  - **Proibido confundir implicação lógica ($P \to Q$) com causalidade (“$P$ causa $Q$”) ou com equivalência ($P \leftrightarrow Q$)** — sempre contrastar com a recíproca $Q \to P$ e a contrapositiva $\neg Q \to \neg P$.
  - **Proibido tratar “testar 5 casos pequenos” como demonstração** (sempre contrapor com contraexemplos clássicos como $n^2 + n + 41$ para $n = 40$).
  - **Proibido chamar uma demonstração por indução de “circular”** — explicitar a diferença entre supor o caso $k$ para provar $k+1$ vs. supor a tese para todo $n$.
  - **Proibido afirmar que “todo grafo planar é fácil de desenhar sem cruzamentos por inspeção” ou confundir circuito euleriano (arestas) com ciclo hamiltoniano (vértices).**

---

## 3. Identidade Visual na Estante (`book.yaml` + Capa)

| Token | Hex | Regra WCAG AA | Contraste verificado |
|---|---|---|---|
| `cover_bg` | `#15312c` | Fundo da capa 3D (verde-esmeralda floresta editorial) | — |
| `cover_ink` | `#f0f4ee` | $\ge 4{,}5:1$ sobre `cover_bg` | `12,52:1` |
| `cover_accent` | `#9ed6c0` | $\ge 4{,}5:1$ sobre `cover_bg` | `8,51:1` |
| `accent_light` | `#1b5949` | $\ge 4{,}5:1$ sobre `#f8f7f3` (Claro) e `#f2e7d3` (Sépia) | `7,62:1` / `6,67:1` |
| `accent_dark` | `#84ccb3` | $\ge 4{,}5:1$ sobre `#161717` e `#1f2120` (Escuro) | `9,64:1` / `8,69:1` |

- **Capa:** `cover_image: "assets/cover.jpg"` *(3:4 full-bleed via `image-generator`, **sem texto embutido**, 38% superiores e 10% inferiores mais escuros e limpos)* e `cover_svg: "assets/cover.svg"` *(fallback geométrico minimalista)*.
- **Conceito visual da capa:** Composição litográfica editorial sobre papel de algodão verde-esmeralda profundo combinando um grafo planar simétrico (projeção estereográfica de poliedro/reticulado de Hasse) com nós iluminados em marfim e arestas em menta-dourado fosco, no estilo clássico da *MIT Press* / *Cambridge University Press*.

---

## 4. Arquitetura em Partes, Capítulos Atômicos e DAG

> **Regra anti-inversão:** nenhum capítulo pode depender de conceito de capítulo posterior. Prefixo obrigatório de IDs por capítulo: `capXX-...`. Nenhum documento usa o ID reservado `problemas`.

### Parte I (`parte-1`) — Lógica Formal e a Arte de Demonstrar

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap00` | O Mapa da Matemática Discreta e da Lógica | 8 min | `—` | `—` | — | Visão das 5 Partes, fio condutor da Rede de Comunicação Confiável, papel da prova formal e 2 perguntas `guiding`. |
| `cap01` | Lógica Proposicional, Equivalências e Formas Normais | 11 min | `—` | `—` | `cap00` | Proposições, conectivos, tabelas-verdade, implicação/contrapositiva, tautologias, De Morgan, CNF/DNF e introdução a SAT. |
| `cap02` | Lógica de Predicados, Quantificadores e Regras de Inferência | 12 min | `—` | `—` | `cap01` | Predicados, domínio de discurso, $\forall/\exists$, negação de quantificadores aninhados, alternância de escopo e dedução válida (Modus Ponens, silogismo, falácias). |
| `cap03` | Arquitetura de Demonstrações e Contraexemplos | 12 min | `—` | `—` | `cap02` | Prova direta, contrapositiva, contradição ($\sqrt{2} \notin \mathbb{Q}$), divisão em casos, existência/unicidade e contraexemplos mínimos ($n^2+n+41$). |

### Parte II (`parte-2`) — Conjuntos, Relações, Funções e Cardinalidade

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap04` | Conjuntos, Operações e Álgebra Booleana | 11 min | `—` | `—` | `cap02`, `cap03` | Pertinência/inclusão, dupla inclusão, conjunto das partes $\mathcal{P}(A)$, produto cartesiano, leis de De Morgan, álgebra booleana e paradoxo de Russell. |
| `cap05` | Relações Binárias, Equivalência e Ordens Parciais | 13 min | `—` | `—` | `cap04` | Relações como subconjuntos de $A\times B$, propriedades, fechos (Warshall), equivalência e partições, ordens parciais (*posets*), diagramas de Hasse e ordenação topológica. |
| `cap06` | Funções, Bijeções e Composição | 12 min | `—` | `—` | `cap04`, `cap05` | Domínio/contradomínio/imagem, injetividade, sobrejetividade, bijeção, composição, função inversa, imagem/pré-imagem de conjuntos e princípio da bijeção. |
| `cap07` | Cardinalidade, Infinito Enumerável e Diagonalização de Cantor | 13 min | `—` | `—` | `cap03`, `cap06` | Equipolência, enumerabilidade de $\mathbb{Z}$ e $\mathbb{Q}$, diagonalização de Cantor ($\mathbb{R}$ não enumerável), Teorema de Cantor ($|A| < |\mathcal{P}(A)|$) e enunciado de Cantor–Schröder–Bernstein. |

### Parte III (`parte-3`) — Indução, Invariantes e Teoria dos Números

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap08` | Boa Ordenação, Indução Matemática e Indução Estrutural | 13 min | `—` | `—` | `cap03`, `cap04` | Princípio da Boa Ordenação (PBO), indução simples, indução forte, prova de equivalência, indução estrutural em árvores/fórmulas e falácia da base. |
| `cap09` | Máquinas de Estados, Invariantes e Corretude de Algoritmos | 12 min | `—` | `—` | `cap08` | Estados e transições, método do invariante preservado, variantes bem fundados para terminação, prova de corretude da busca binária e da exponenciação rápida. |
| `cap10` | Divisibilidade, Algoritmo de Euclides e Fatoração Prima | 13 min | `—` | `—` | `cap08`, `cap09` | Algoritmo da divisão, MDC, Euclides e Euclides Estendido, Identidade de Bézout, lema de Euclides, Teorema Fundamental da Aritmética e infinitude dos primos. |
| `cap11` | Aritmética Modular, Fermat–Euler, TCR e Criptografia RSA | 14 min | `—` | `—` | `cap05`, `cap10` | Congruência módulo $n$ como equivalência, inversos em $\mathbb{Z}_n$, Teorema Chinês dos Restos (TCR), Pequeno Teorema de Fermat, $\varphi(n)$, Teorema de Euler e prova completa da corretude do RSA. |

### Parte IV (`parte-4`) — Combinatória, Recorrências e Funções Geradoras

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap12` | Princípios de Contagem, Coeficientes Binomiais e Contagem Dupla | 12 min | `—` | `—` | `cap06`, `cap08` | Regras da soma, produto e divisão, permutações, combinações, estrelas e barras, Teorema Binomial, identidades de Pascal/Vandermonde e provas por contagem dupla. |
| `cap13` | Princípio da Casa dos Pombos e Inclusão–Exclusão | 12 min | `—` | `—` | `cap04`, `cap12` | Casa dos pombos simples e generalizada, Teorema de Erdős–Szekeres, $R(3,3) = 6$, Inclusão–Exclusão, desarranjos $D_n$ (limite $1/e$) e fórmula fechada de $\varphi(n)$. |
| `cap14` | Relações de Recorrência, Raízes Características e Teorema Mestre | 13 min | `—` | `—` | `cap08`, `cap12` | Recorrências lineares homogêneas/não homogêneas (raízes simples e repetidas), ponte com autovalores/diagonalização em `algebra-linear`, e Teorema Mestre para algoritmos recursivos. |
| `cap15` | Funções Geradoras e Introdução à Probabilidade Discreta | 13 min | `—` | `—` | `cap12`, `cap14` | Séries formais de potências, operações e frações parciais, números de Catalan $C_n$, espaços de probabilidade finitos, paradoxo do aniversário e linearidade da esperança. |

### Parte V (`parte-5`) — Teoria dos Grafos, Coloração e Fluxos em Redes

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap16` | Grafos, Conectividade, Caminhos de Euler e Hamilton | 12 min | `—` | `—` | `cap05`, `cap08`, `cap12` | Definições, graus, lema do aperto de mãos, matriz de adjacência e passeios $A^k$ (ponte com `algebra-linear`), BFS/DFS, caracterização de circuitos eulerianos vs. ciclos hamiltonianos. |
| `cap17` | Árvores, Árvores Geradoras Mínimas e Planaridade | 13 min | `—` | `—` | `cap08`, `cap16` | Equivalências de árvores ($|E| = |V| - 1$), propriedade do corte e corretude de Kruskal/Prim, Fórmula de Euler $v - e + f = 2$, cota $e \le 3v - 6$ e não planaridade de $K_5$ e $K_{3,3}$. |
| `cap18` | Coloração de Grafos, Emparelhamentos e Teorema de Hall | 13 min | `—` | `—` | `cap16`, `cap17` | Número cromático $\chi(G)$, grafos bipartidos $\iff$ sem ciclos ímpares, prova do Teorema das 5 Cores (cadeia de Kempe) + nota sobre 4 Cores, Teorema do Casamento de Hall e Gale–Shapley. |
| `cap19` | Redes de Fluxo e o Teorema Fluxo Máximo–Corte Mínimo | 14 min | `—` | `—` | `cap09`, `cap16`, `cap18` | Redes capacitadas, grafo residual, caminhos aumentantes, prova construtiva de Ford–Fulkerson / Fluxo Máximo–Corte Mínimo, integridade, derivação de Hall/Menger e encerramento do volume. |

### Apêndices (`appendices[]`)

| ID | Rótulo | Título | Conteúdo |
|---|---|---|---|
| `apendice-a` | Apêndice A | Equivalências Lógicas, Regras de Inferência e Notação Discreta | Quadro consolidado de leis proposicionais, regras de quantificadores, deduções válidas, falácias e tabela completa de símbolos do volume. |
| `apendice-b` | Apêndice B | Identidades Combinatórias, Somatórios e Ordens Assintóticas | Formulário de somatórios fechados, identidades binomiais, funções geradoras canônicas e guia rigoroso das notações $O$, $\Omega$ e $\Theta$. |
| `apendice-c` | Apêndice C | Glossário Operacional, Bibliografia Completa e Roteiro de Continuações | Siglas, glossário de A a Z com links, bibliografia completa (`include_all: true`) e ponte para *Probabilidade*, *Algoritmos & Complexidade*, *Lógica Matemática* e *Álgebra Abstrata*. |

### Mapa de Cadernos de Problemas (`practice/` e `problem_sets`)

> Padrão *Paper-First*: listas autocontidas com `hints` progressivas (sem *bottom-out spoilers*), `audit_points`, `common_pitfall`, `numeric_check` verificado por script espelho Python e proibição estrita de vazamento fora de `covers_chapters`.

| Parte / Escopo | ID da Lista (`practice/*.yaml`) | Vínculo (`book.yaml`) | Capítulos (`covers_chapters`) | Arquétipos prioritários (`formal`) | Meta & `difficulty` (1–5) | Script espelho (`verification/`) |
|---|---|---|---|---|---|---|
| Parte I | `pratica-parte-01` | `parts[0].practice` | `cap01`–`cap03` | `claim_eval`, `critique`, `construct`, `variation_chain` | 14 (`1–5`) | `pratica_parte_01_verify.py` |
| Parte II | `pratica-parte-02` | `parts[1].practice` | `cap04`–`cap07` | `claim_eval`, `construct`, `critique`, `synthesis` | 14 (`1–5`) | `pratica_parte_02_verify.py` |
| Parte III | `pratica-parte-03` | `parts[2].practice` | `cap08`–`cap11` | `apply`, `variation_chain`, `claim_eval`, `construct`, `synthesis` | 14 (`1–5`) | `pratica_parte_03_verify.py` |
| Parte IV | `pratica-parte-04` | `parts[3].practice` | `cap12`–`cap15` | `apply`, `variation_chain`, `claim_eval`, `construct`, `synthesis` | 14 (`1–5`) | `pratica_parte_04_verify.py` |
| Parte V | `pratica-parte-05` | `parts[4].practice` | `cap16`–`cap19` | `apply`, `claim_eval`, `critique`, `construct`, `synthesis` | 14 (`1–5`) | `pratica_parte_05_verify.py` |
| Exame Integrador | `exame-integrador` | `problem_sets[0]` | `cap01`–`cap19` | `synthesis`, `claim_eval`, `critique`, `construct` | 16 (`2–5`) | `exame_integrador_verify.py` |

---

## 5. Convenções Terminológicas, Notação e Verificação

- **Termos estrangeiros:** em *itálico* quando sem tradução única (*poset* — sempre acompanhado de “conjunto parcialmente ordenado”; *bit*, *hash*). Em português consolidado: “grafo”, “aresta”, “vértice”, “árvore geradora mínima”, “caminho aumentante”, “desarranjo”, “contagem dupla”.
- **Siglas (expansão obrigatória na 1.ª ocorrência do livro):**
  - **CNF** — *Conjunctive Normal Form* (Forma Normal Conjuntiva)
  - **DNF** — *Disjunctive Normal Form* (Forma Normal Disjuntiva)
  - **SAT** — problema da satisfatibilidade booleana (*Boolean Satisfiability Problem*)
  - **DAG** — *Directed Acyclic Graph* (grafo direcionado acíclico)
  - **PBO** — Princípio da Boa Ordenação
  - **MDC** — máximo divisor comum (notação $\operatorname{mdc}(a,b)$)
  - **MMC** — mínimo múltiplo comum (notação $\operatorname{mmc}(a,b)$)
  - **TCR** — Teorema Chinês dos Restos
  - **RSA** — criptossistema *Rivest–Shamir–Adleman*
  - **FGO** — Função Geradora Ordinária
  - **BFS** — *Breadth-First Search* (busca em largura)
  - **DFS** — *Depth-First Search* (busca em profundidade)
  - **AGM** — Árvore Geradora Mínima
- **Unidades, decimais e formatação:** PT-BR sob Novo Acordo Ortográfico (VOLP), aspas tipográficas `“...”`, vírgula decimal na prosa (`3,14`) e `$3{,}14$` no KaTeX; acentos em fórmulas somente dentro de `\text{...}` e nunca ordinais `ª`/`º` em KaTeX.
- **Tabela de termos/símbolos globais:**

| Termo / Símbolo | Significado congelado | Escopo |
|---|---|---|
| $\mathbb{N}$ | Conjunto dos naturais **incluindo zero**: $\mathbb{N} = \{0, 1, 2, \dots\}$; positivos escritos $\mathbb{Z}^+ = \{1, 2, 3, \dots\}$ | Global |
| $\mathbb{Z}, \mathbb{Q}, \mathbb{R}$ | Inteiros, racionais e reais | Global |
| $\neg, \land, \lor, \oplus, \to, \leftrightarrow$ | Negação, conjunção, disjunção, ou exclusivo (XOR), implicação e bicondicional | Global |
| $\equiv$ (lógica) vs. $\equiv \pmod{n}$ | Equivalência lógica em Parte I; congruência modular (sempre com $\pmod{n}$ explícito) em Parte III+ | Global |
| $\forall, \exists, \exists!$ | Quantificadores universal, existencial e existencial único | Global |
| $\mathcal{P}(A)$, $|A|$, $A \times B$ | Conjunto das partes, cardinalidade e produto cartesiano | Global |
| $a \mid b$, $\operatorname{mdc}(a,b)$ | “$a$ divide $b$” e máximo divisor comum | Global |
| $\mathbb{Z}_n$, $\varphi(n)$ | Classes residuais módulo $n$ e função totiente de Euler | `cap11`–`cap19` |
| $\binom{n}{k}$, $D_n$, $C_n$ | Coeficiente binomial, $n$-ésimo desarranjo e $n$-ésimo número de Catalan | `cap12`–`cap15` |
| $[x^n]\,F(x)$ | Coeficiente de $x^n$ na série formal de potências $F(x)$ | `cap15` |
| $G = (V, E)$, $\deg(v)$, $\chi(G)$ | Grafo, grau do vértice $v$ e número cromático de $G$ | `cap16`–`cap19` |
| $c(u, v)$, $f(u, v)$, $|f|$, $c(S, T)$ | Capacidade, fluxo na aresta, valor do fluxo e capacidade do corte $(S, T)$ | `cap19` |

- **Bloco STEM & Código:**
  - **Linguagem de `codewalk`:** Python `3.9+` usando biblioteca padrão (`math`, `fractions`, `itertools`, `collections`, `heapq`) e `numpy` apenas quando útil para potências de matriz de adjacência (`cap16`) ou sistemas lineares de recorrências (`cap14`).
  - ***Runner* em `books/matematica-discreta/verification/`:** `python` *(Python `3.9.6` com `from __future__ import annotations`, validando 100% dos exemplos, tabelas, gráficos sintéticos, `numeric_check` via `ESTANTE_NUMERIC_CHECKS_JSON` e blocos `codewalk` `executable: true`)*.

---

## 6. Contratos Congelados de Mídia Viva, Editorial e Dados

> **Honestidade visual inviolável:** nenhum ativo `photo`, `archival` ou `map` será gerado por IA. Toda mídia visual do volume é original e matemática (diagramas SVG semânticos, laboratórios React interativos, animações Manim sem LaTeX e gráficos verificados computacionalmente, além da capa 3:4).

### 6.1 Diagramas (`diagram`)

| ID | Cap. | Bloco / `engine` | `src` | Origem & Licença | Objetivo visual & `alt` |
|---|---|---|---|---|---|
| `cap00-diag-mapa` | `cap00` | `diagram` (`svg_asset`) | `assets/diagrams/mapa-jornada.svg` | Original (Estante) | Mapa das 5 Partes, fio condutor da Rede Confiável e pontes para `algebra-linear` e continuações. |
| `cap03-diag-arvore-provas` | `cap03` | `diagram` (`svg_asset`) | `assets/diagrams/arvore-provas.svg` | Original (Estante) | Fluxograma de decisão das 4 técnicas de prova (direta, contrapositiva, contradição, casos) + contraexemplo. |
| `cap05-diag-hasse-particao` | `cap05` | `diagram` (`svg_asset`) | `assets/diagrams/hasse-particao.svg` | Original (Estante) | Contraste lado a lado entre partição por classes de equivalência e diagrama de Hasse de uma ordem parcial. |
| `cap09-diag-invariante-estado` | `cap09` | `diagram` (`svg_asset`) | `assets/diagrams/invariante-estado.svg` | Original (Estante) | Ciclo de máquina de estados mostrando preservação do invariante $I(s)$ e decréscimo estrito do variante $V(s) \in \mathbb{N}$. |
| `cap11-diag-rsa-fluxo` | `cap11` | `diagram` (`svg_asset`) | `assets/diagrams/rsa-fluxo.svg` | Original (Estante) | Fluxo completo do RSA: geração $p,q,n,\varphi(n),e,d$, cifragem $m^e \bmod n$ e decifragem $(m^e)^d \equiv m \pmod{n}$. |
| `cap12-diag-contagem-arvore` | `cap12` | `diagram` (`svg_asset`) | `assets/diagrams/contagem-arvore.svg` | Original (Estante) | Matriz de contagem dupla e bijeção de estrelas e barras ($\binom{n+k-1}{k-1}$) integradas sem *split-attention*. |
| `cap16-diag-grafos-taxonomia` | `cap16` | `diagram` (`svg_asset`) | `assets/diagrams/grafos-taxonomia.svg` | Original (Estante) | Contraste visual entre circuito euleriano (arestas, graus pares) e ciclo hamiltoniano (vértices), com matriz $A$ ao lado. |
| `cap17-diag-planaridade-euler` | `cap17` | `diagram` (`svg_asset`) | `assets/diagrams/planaridade-euler.svg` | Original (Estante) | Imersão planar com contagem explícita de $v, e, f$ ($v - e + f = 2$) contrastada com o cruzamento inevitável em $K_5$ e $K_{3,3}$. |
| `cap19-diag-fluxo-corte` | `cap19` | `diagram` (`svg_asset`) | `assets/diagrams/fluxo-corte.svg` | Original (Estante) | Rede capacitada com fluxo $f$, arestas reversas no grafo residual $G_f$ e corte mínimo $(S, T)$ saturado com $|f| = c(S, T)$. |

### 6.2 Laboratórios (`interactive_lab`), Animações (`animation`) e Gráficos (`chart`)

| ID | Cap. | Bloco | `widget` / `engine` / `kind` | Contrato de `props` / `steps[].time_s` / `y_scale` | `predict_prompt` / Fonte / `fallback_summary` |
|---|---|---|---|---|---|
| `cap01-lab-logica` | `cap01` | `interactive_lab` | `truth-table-sat` | `{ preset?: 'implicacao-contrapositiva' \| 'de-morgan' \| 'sat-3cnf' \| 'falacia-reciproca', p?: boolean, q?: boolean, r?: boolean }` | `predict_prompt` falsificável sobre equivalência entre $P \to Q$ e sua contrapositiva vs. recíproca e busca de atribuição satisfatível; `fallback_summary`. |
| `cap05-lab-relacoes` | `cap05` | `interactive_lab` | `relation-closure-lab` | `{ preset?: 'equivalencia' \| 'ordem-parcial' \| 'quase-transitiva' \| 'ciclo-dirigido', showClosure?: 'none' \| 'reflexive' \| 'symmetric' \| 'transitive' }` | `predict_prompt` sobre quais arestas o fecho transitivo (Warshall) adiciona e quando a antissimetria é quebrada; `fallback_summary`. |
| `cap07-anim-cantor-diagonal` | `cap07` | `animation` | `manim_video` (`assets/animations/cantor-diagonal.{mp4,webm}` + `-poster.png`) | `steps` com `time_s` crescentes (`0.8`, `5.8`, `11.8`, `16.8` — calibrados após Fase 3) | Enumeração diagonal de $\mathbb{Q}^+$ seguida pela construção do número antidiagonal que não está em nenhuma linha da lista de reais em $(0,1)$. |
| `cap08-anim-inducao-invariante` | `cap08` | `animation` | `manim_video` (`assets/animations/inducao-invariante.{mp4,webm}` + `-poster.png`) | `steps` com `time_s` crescentes (`0.0`, `5.0`, `11.0`, `16.0` — confirmados no *Wave Rollup* 3) | Pavimentação recursiva de tabuleiro $2^n \times 2^n$ (com 1 casa removida) por triminós em L ilustrando base $n=1$ e passo indutivo $2^k \to 2^{k+1}$. |
| `cap10-lab-euclides-rsa` | `cap10` | `interactive_lab` | `euclid-rsa-lab` | `{ a?: number, b?: number, message?: number, preset?: 'coprimos-classico' \| 'fibonacci-pior-caso' \| 'fator-comum' \| 'mini-rsa' }` | `predict_prompt` sobre número de passos de Euclides em números consecutivos de Fibonacci e existência de inverso modular quando $\operatorname{mdc}(a,b) = 1$; `fallback_summary`. |
| `cap13-chart-desarranjos` | `cap13` | `chart` | `line` (`y_scale: linear`) | Convergência de $D_n/n! \to 1/e \approx 0{,}3679$ para $n = 1 \dots 10$ e oscilação de sinal da série alternada | Dados verificados por `verification/cap13_verify.py`. |
| `cap14-chart-recorrencias` | `cap14` | `chart` | `line` (`y_scale: log`) | Comparação de $n\log_2 n$, $n^2$, Fibonacci $F_n \sim \phi^n/\sqrt{5}$ e $2^n$ para $n = 2 \dots 24$ | Dados verificados por `verification/cap14_verify.py`. |
| `cap14-lab-recorrencias` | `cap14` | `interactive_lab` | `recurrence-growth-lab` | `{ c1?: number, c2?: number, a0?: number, a1?: number, preset?: 'fibonacci' \| 'raiz-dupla' \| 'oscilacao-complexa' \| 'amortecida' }` | `predict_prompt` sobre emergência do termo $n r^n$ na raiz característica dupla e oscilação quando o discriminante fica negativo; `fallback_summary`. |
| `cap15-anim-catalan-geradora` | `cap15` | `animation` | `manim_video` (`assets/animations/catalan-geradora.{mp4,webm}` + `-poster.png`) | `steps` com `time_s` crescentes (`0.0`, `5.0`, `11.0`, `16.0` — confirmados no *Wave Rollup* 4) | Caminhos de Dyck em grade $n \times n$, argumento de reflexão de André para caminhos inválidos e contagem $C_n = \frac{1}{n+1}\binom{2n}{n}$. |
| `cap16-lab-grafos` | `cap16` | `interactive_lab` | `graph-traversal-lab` | `{ preset?: 'euleriano-konigsberg' \| 'bipartido-cubo' \| 'ciclo-impar' \| 'ponte-critica', mode?: 'bfs' \| 'dfs' \| 'paths-k', powerK?: number }` | `predict_prompt` sobre distâncias mínimas em BFS vs. árvore DFS e número de passeios de comprimento $k$ dado por $(A^k)_{ij}$; `fallback_summary`. |
| `cap18-anim-coloracao-bipartido` | `cap18` | `animation` | `manim_video` (`assets/animations/coloracao-bipartido.{mp4,webm}` + `-poster.png`) | `steps` com `time_s` crescentes (`0.0`, `5.0`, `11.0`, `16.0` — confirmados no *Wave Rollup* 5) | 2-coloração bem-sucedida em grafo bipartido, obstrução de ciclo ímpar e troca de cadeia de Kempe liberando cor no Teorema das 5 Cores. |
| `cap19-lab-fluxo` | `cap19` | `interactive_lab` | `maxflow-mincut-lab` | `{ preset?: 'rede-base' \| 'gargalo-reverso' \| 'bipartido-hall' \| 'multiplos-cortes', step?: number }` | `predict_prompt` sobre a necessidade da aresta reversa no grafo residual (cancelamento de fluxo) para alcançar o fluxo máximo igual à capacidade do corte mínimo; `fallback_summary`. |
| `cap19-chart-complexidade-discreta` | `cap19` | `chart` | `line` (`y_scale: log`) | Número de iterações de Ford–Fulkerson ingênuo (arestas de capacidade $C$) vs. Edmonds–Karp (BFS em $O(|V||E|^2)$) para $C = 10^1 \dots 10^6$ | Dados verificados por `verification/cap19_verify.py`. |

---

## 7. Exercícios, Verificação e Plano de Ondas (Fase 1)

- **Alvo de exercícios por capítulo:** `cap00` com 2 `guiding`; `cap01`–`cap19` com **4–5 exercícios *Paper-First*** (`warmup`, `fading`, `application`/`engineering`, `diagnosis`/`proof`, `interleaved` a partir de `cap02`) com `hints` progressivas sem *bottom-out spoilers*, `audit_points`, `common_pitfall`, `sanity_check`, `insight` e `numeric_check` + `verified_by` onde houver resposta escalar natural.
- **Cadernos de Problemas:** 5 cadernos por Parte (`pratica-parte-01`–`05`, 14 problemas cada, `difficulty: 1–5`) + `exame-integrador` (16 problemas, `difficulty: 2–5`), cada um sob **Rodada Adversarial Editorial**.
- **Verificação:** `books/matematica-discreta/verification/cap01..19_verify.py` + `pratica_parte_01..05_verify.py` + `exame_integrador_verify.py` (Python `3.9.6`, `from __future__ import annotations`, suportando `ESTANTE_NUMERIC_CHECKS_JSON` como `dict` e `list`).

| Onda | Papéis paralelos | Fronteiras disjuntas de escrita | Entregas do *Wave Rollup* |
|---|---|---|---|
| **Onda 1 (Parte I)** | Escritores A–C + Mídia 1A/1B + Capa | `cap00`–`cap03` + `verify`; `cover.jpg`, `cover.svg`, `mapa-jornada.svg`, `arvore-provas.svg`, `truth-table-sat`; depois `pratica-parte-01` + Adversarial | Registro do lab `cap01`, siglas expandidas, âncoras Parte I. |
| **Onda 2 (Parte II)** | Escritores A–D + Mídia 2A/2B | `cap04`–`cap07` + `verify`; `hasse-particao.svg`, `cantor-diagonal.*`, `relation-closure-lab`; depois `pratica-parte-02` + Adversarial | `time_s` de `cantor-diagonal`, registro do lab `cap05`, âncoras Parte II. |
| **Onda 3 (Parte III)** | Escritores A–D + Mídia 3A/3B | `cap08`–`cap11` + `verify`; `invariante-estado.svg`, `rsa-fluxo.svg`, `inducao-invariante.*`, `euclid-rsa-lab`; depois `pratica-parte-03` + Adversarial | `time_s` de `inducao-invariante`, registro do lab `cap10`, âncoras Parte III. |
| **Onda 4 (Parte IV)** | Escritores A–D + Mídia 4A/4B | `cap12`–`cap15` + `verify`; `contagem-arvore.svg`, `catalan-geradora.*`, `recurrence-growth-lab`; depois `pratica-parte-04` + Adversarial | `time_s` de `catalan-geradora`, registro do lab `cap14`, âncoras Parte IV. |
| **Onda 5 (Parte V)** | Escritores A–D + Mídia 5A/5B/5C | `cap16`–`cap19` + `verify`; `grafos-taxonomia.svg`, `planaridade-euler.svg`, `fluxo-corte.svg`, `coloracao-bipartido.*`, `graph-traversal-lab`, `maxflow-mincut-lab`; depois `pratica-parte-05` + Adversarial | `time_s` de `coloracao-bipartido`, registro dos labs `cap16`/`cap19`. |
| **Fase 2 (Integração)** | Apêndices A–C + Exame Integrador + Coordenador | `appendices/apendice-{a,b,c}.yaml`, `practice/exame-integrador.yaml` + Adversarial; `sync-catalog`; Hard Gate Camada 1 completa. | Passagem 100% verde da Camada 1 antes da Banca Tripla (Fase 3). |

---

## 8. Bibliografia Verificada Inicial (`references.yaml`)

- `[@lehman2018mcs]` — Eric Lehman, F. Thomson Leighton e Albert R. Meyer (2018), *Mathematics for Computer Science*, MIT OpenCourseWare (CC BY-SA) — referência central para provas, invariantes, indução, teoria dos números, contagem e grafos.
- `[@epp2019discrete]` — Susanna S. Epp (2019), *Discrete Mathematics with Applications*, 5.ª ed., Cengage Learning — referência pedagógica para lógica formal, quantificadores, técnicas de demonstração, relações e funções.
- `[@rosen2019discrete]` — Kenneth H. Rosen (2019), *Discrete Mathematics and Its Applications*, 8.ª ed., McGraw-Hill — referência abrangente de exercícios, recorrências e grafos.
- `[@graham1994concrete]` — Ronald L. Graham, Donald E. Knuth e Oren Patashnik (1994), *Concrete Mathematics*, 2.ª ed., Addison-Wesley — referência de excelência para somatórios, recorrências, coeficientes binomiais e funções geradoras.
- `[@halmos1960naive]` — Paul R. Halmos (1960), *Naive Set Theory*, Van Nostrand / Springer — referência clássica para conjuntos, relações, ordens parciais e cardinalidade.
- `[@morgado1991analise]` — Augusto César de Oliveira Morgado, João Bosco Pitombeira de Carvalho, Paulo Cezar Pinto Carvalho e Pedro Fernandez (1991), *Análise Combinatória e Probabilidade*, Coleção do Professor de Matemática, SBM — referência brasileira canônica de combinatória e contagem dupla.
- `[@hefez2016aritmetica]` — Abramo Hefez (2016), *Aritmética*, 2.ª ed., Coleção PROFMAT, SBM — referência brasileira rigorosa para divisibilidade, Euclides, congruências e aritmética modular.
- `[@diestel2017graph]` — Reinhard Diestel (2017), *Graph Theory*, 5.ª ed., Springer — referência universitária canônica para árvores, planaridade, coloração, Hall e conectividade.
- `[@west2001graph]` — Douglas B. West (2001), *Introduction to Graph Theory*, 2.ª ed., Prentice-Hall — referência para grafos eulerianos/hamiltonianos, emparelhamentos e fluxos.
- `[@wilf2006generatingfunctionology]` — Herbert S. Wilf (2006), *generatingfunctionology*, 3.ª ed., A K Peters — referência clássica para funções geradoras ordinárias e séries formais.
- `[@cormen2022clrs]` — Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest e Clifford Stein (2022), *Introduction to Algorithms*, 4.ª ed., MIT Press — referência para Teorema Mestre, BFS/DFS, Kruskal/Prim e Ford–Fulkerson/Edmonds–Karp.
- `[@rivest1978rsa]` — Ronald L. Rivest, Adi Shamir e Leonard Adleman (1978), *A method for obtaining digital signatures and public-key cryptosystems*, Communications of the ACM 21(2), 120–126 — artigo original do RSA.
- `[@ford1956maximal]` — L. R. Ford Jr. e D. R. Fulkerson (1956), *Maximal flow through a network*, Canadian Journal of Mathematics 8, 399–404 — artigo original do Teorema Fluxo Máximo–Corte Mínimo.
- `[@edmonds1972theoretical]` — Jack Edmonds e Richard M. Karp (1972), *Theoretical improvements in algorithmic efficiency for network flow problems*, Journal of the ACM 19(2), 248–264 — prova polinomial via caminhos aumentantes mais curtos (BFS).
- `[@hall1935representatives]` — Philip Hall (1935), *On representatives of subsets*, Journal of the London Mathematical Society 10(1), 26–30 — artigo original do Teorema do Casamento de Hall.
- `[@gale1962college]` — David Gale e Lloyd S. Shapley (1962), *College admissions and the stability of marriage*, The American Mathematical Monthly 69(1), 9–15 — algoritmo de aceitação diferida para emparelhamento estável.
- `[@cantor1891ueber]` — Georg Cantor (1891), *Über eine elementare Frage der Mannigfaltigkeitslehre*, Jahresbericht der Deutschen Mathematiker-Vereinigung 1, 75–78 — demonstração original do argumento diagonal.
- `[@euler1736konigsberg]` — Leonhard Euler (1736), *Solutio problematis ad geometriam situs pertinentis*, Commentarii Academiae Scientiarum Petropolitanae 8, 128–140 — origem histórica da Teoria dos Grafos (Pontes de Königsberg).

---

## 9. Checklist de Aprovação Humana (Fase 0)

- [x] `book.yaml` inicial, coletânea (`matematica`, ordem `2`), `related_books` (`algebra-linear`) e `CATALOG.md` (`sync-catalog`) consistentes.
- [x] `profile` (`academico`, com justificativa), `epistemic_mode` (`formal`) e ausência de *overrides* definidos.
- [x] Escopo *in/out*, pré-requisitos, fio condutor e voz editorial congelados.
- [x] Paleta (WCAG AA $\ge 4{,}5:1$, verificada de `6,67:1` a `12,52:1`) e conceito da capa definidos.
- [x] DAG de 20 capítulos + 3 apêndices sem inversões, prefixos de ID e mapa de Cadernos de Problemas (`practice/` e `problem_sets`, sem ID reservado `problemas`) conferidos.
- [x] Convenções ($\mathbb{N} = \{0, 1, 2, \dots\}$, siglas), *runner* de verificação (`python` 3.9.6) e contratos de mídia (9 SVGs, 6 laboratórios React, 4 animações Manim sem LaTeX, 3 gráficos verificados) congelados.
- [x] `references.yaml` inicial verificado em fontes primárias e congelado.
- [x] **Aprovação explícita do usuário registrada para disparar a Fase 1.**
