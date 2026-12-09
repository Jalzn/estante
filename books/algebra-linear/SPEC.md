# SPEC — Álgebra Linear (`algebra-linear`)

- **Slug / Volume:** `algebra-linear` / `"01"`
- **Título / Subtítulo:** `Álgebra Linear` — `Geometria, Estrutura Espectral e Decomposições Matriciais`
- **Descrição (Estante):** `Dos vetores no plano à Decomposição em Valores Singulares: um curso universitário completo com demonstrações rigorosas, visualização geométrica interativa e verificação computacional.`
- **Domínio / Coletânea:** `Matemática` / `matematica` *(ordem `1`)*
- **Tags:** `["álgebra linear", "espaços vetoriais", "transformações lineares", "autovalores", "decomposição SVD", "matemática"]`
- **Perfil (`profile`):** `academico`
  - **Justificativa obrigatória de `profile`:** O perfil `academico` é o único que compatibiliza demonstrações formais completas (teorema-núcleo-imagem, invariância de dimensão, Teorema Espectral, Eckart–Young–Mirsky) com intuição geométrica profunda e verificação computacional em Python/NumPy, formando uma base universitária sólida que serve de pré-requisito para volumes de continuação tanto em matemática pura quanto em computação e inteligência artificial. O perfil `introdutorio` omitiria demonstrações estruturais indispensáveis, enquanto `pratico` reduziria a teoria dos espaços vetoriais e da estrutura espectral a receitas de biblioteca.
- **Modo Epistêmico (`epistemic_mode`):** `formal`
  - **Justificativa do modo:** O rigor central deste volume repousa em definições axiomáticas precisas, proposições, teoremas com demonstrações verificáveis passo a passo, contraexemplos que demarcam hipóteses e checagem numérica exata/em ponto flutuante (Python/NumPy) que valida cada cálculo concreto e expõe limites de estabilidade.
- **Overrides por capítulo *(livros híbridos)*:** `Nenhum` (todo o livro mantém consistência `academico`/`formal`, combinando exposição geométrica e verificação computacional em todos os capítulos).
- **Idioma / Status / Versão / Aprovação:** `pt-BR` / `publicado` / `"1.0"` / `2026-12-08` *(aprovado em 3 camadas: Hard Gate 100%, 0 bloqueantes, BARS `[3, 3, 3, 3]`)*

---

## 1. Público-Alvo, Pré-Requisitos e Promessa

- **Leitor real:** Estudante universitário ou autodidata disciplinado em Matemática, Ciência da Computação, Engenharia, Física, Estatística ou Ciência de Dados que deseja dominar Álgebra Linear em profundidade conceitual e operacional — entendendo *por que* os teoremas funcionam geometricamente, sabendo prová-los e aplicá-los a decomposições modernas sem depender de “caixas-pretas”.
- **Pré-requisitos (`prerequisites` — únicas coisas pressupostas; todo o resto deve ser ensinado antes de usar):**
  - Álgebra elementar e manipulação de equações e sistemas lineares simples ($2 \times 2$ e $3 \times 3$).
  - Geometria analítica básica no plano e no espaço (coordenadas cartesianas, retas, planos e trigonometria elementar).
  - Leitura básica de notação de conjuntos, funções e noções iniciais de demonstração matemática (prova direta e por contradição).
- **Promessa central (ao concluir, o leitor será capaz de):**
  1. Enunciar, demonstrar e aplicar a arquitetura completa dos espaços vetoriais de dimensão finita, das transformações lineares e dos quatro subespaços fundamentais de uma matriz.
  2. Analisar operadores e matrizes por meio de determinantes, autovalores, diagonalização, produto interno, projeções ortogonais, fatorações ($LU$, $QR$, Cholesky), Teorema Espectral e formas quadráticas.
  3. Derivar e utilizar a Decomposição em Valores Singulares (SVD), a pseudoinversa de Moore–Penrose, aproximações de baixo posto (Eckart–Young) e avaliar condicionamento numérico em aritmética de ponto flutuante.

---

## 2. Escopo, Fio Condutor e Voz Editorial

- **O que ENTRA em profundidade:**
  - Geometria de vetores em $\mathbb{R}^n$, combinações lineares, visão por linhas e por colunas, eliminação de Gauss com pivoteamento parcial e fatoração $PA = LU$.
  - Espaços e subespaços vetoriais abstratos sobre $\mathbb{R}$ (com extensão explícita para $\mathbb{C}$ quando autovalores complexos e espaços unitários surgem), independência linear, base, dimensão, Teorema do Núcleo e da Imagem e os quatro subespaços fundamentais.
  - Transformações lineares, representação matricial, composição, isomorfismos e mudança de base ($[T]_{\mathcal{B}'} = P^{-1}[T]_{\mathcal{B}} P$).
  - Determinantes via interpretação geométrica (volume orientado) e propriedades multilineares alternadas, regra de Cramer e matriz adjunta (com crítica computacional explícita).
  - Autovalores, autovetores, polinômio característico, multiplicidades algébrica e geométrica, diagonalização, potências de matrizes, sistemas dinâmicos discretos, cadeias de Markov e autovalores complexos em rotações (com visão conceitual do limite da diagonalização e blocos de Jordan).
  - Produto interno, desigualdade de Cauchy–Schwarz, normas vetoriais e matriciais induzidas, projeções ortogonais, mínimos quadrados lineares, processo de Gram–Schmidt (clássico e modificado) e fatoração $QR$ (incluindo refletores de Householder).
  - Teorema Espectral para matrizes simétricas reais (e nota sobre matrizes Hermitianas), quociente de Rayleigh, formas quadráticas, Lei da Inércia de Sylvester, matrizes definidas positivas e fatoração de Cholesky.
  - Decomposição em Valores Singulares (SVD), geometria da esfera transformada em elipsoide, pseudoinversa de Moore–Penrose, Teorema de Eckart–Young–Mirsky, Análise de Componentes Principais (PCA), compressão de imagens/dados, matriz laplaciana de grafos e número de condição $\kappa_2(A)$ com estabilidade em ponto flutuante IEEE 754.
- **O que FICA FORA *(base objetiva para eventuais waivers na Banca — reservado para volumes de continuação)*:**
  - **Forma Canônica de Jordan completa e decomposição primária** (apenas motivada conceitualmente no `cap11` ao tratar matrizes defeituosas; desenvolvimento completo reservado para o volume futuro *Álgebra Linear II: Teoria de Operadores*).
  - **Espaços duais ($V^*$), espaços quociente ($V/W$), formas bilineares gerais, álgebra tensorial e produto exterior** (reservados para *Álgebra Linear II* / *Álgebra Multilinear*).
  - **Espaços de dimensão infinita (Banach e Hilbert)** e teoria espectral de operadores compactos (reservados para *Análise Funcional*).
  - **Módulos sobre anéis arbitrários e corpos finitos extensivos** (reservados para *Álgebra Abstrata*).
  - **Algoritmos iterativos de grande porte** (Gradiente Conjugado, Lanczos, Arnoldi, GMRES e pré-condicionadores) e análise fina de erro regressivo de Wilkinson (reservados para *Álgebra Linear Numérica*).
- **Fio condutor (*running example* / arco narrativo):** **A Malha de Sensores e Reconstrução de Campo Linear.** Desde `cap00`, acompanhamos um problema concreto de engenharia e ciência de dados: uma rede de sensores mede um campo físico (ou um bloco de intensidades de imagem) submetido a deformações lineares e ruído. Na Parte I, modelamos o sistema como $A\mathbf{x} = \mathbf{b}$ e o resolvemos por eliminação e $LU$; na Parte II, inspecionamos redundâncias e medidas incompatíveis via os quatro subespaços de $A$; na Parte III, analisamos a evolução temporal discreta $\mathbf{x}_{k+1} = M\mathbf{x}_k$ do sistema via autovalores e modos acoplados; na Parte IV, filtramos o ruído de sensores sobre-determinados via projeção ortogonal, mínimos quadrados e $QR$, avaliando a energia quadrática $\mathbf{x}^T S \mathbf{x}$; na Parte V, comprimimos e estabilizamos a matriz de dados com SVD, pseudoinversa, PCA e controle do número de condição $\kappa_2(A)$.
- **Voz editorial:** 1.ª pessoa do plural inclusiva na condução teórica (*“observemos”*, *“construímos”*, *“vamos provar”*); imperativo direto e sereno em *checkpoints* e problemas *Paper-First*; rigor formal cristalino acompanhado sempre de intuição geométrica antes da abstração. Zero jargão gratuito, zero tom condescendente e zero bordões mecânicos.
- **Analogias aprovadas:**
  - **Transformação linear como deformação uniforme da malha de coordenadas:** preserva retas, paralelismo e a origem; útil para visualizar posto, determinante e autovetores em $\mathbb{R}^2$ e $\mathbb{R}^3$. *Limite explícito:* falha como visualização direta em dimensões $n \ge 4$ e em espaços de funções/polinômios, onde a estrutura algébrica assume o comando.
  - **Matriz como máquina de duas leituras (colunas = receita de combinação; linhas = sistema de restrições):** útil para ligar geometria do espaço coluna a hiperplanos de equações. *Limite explícito:* a matriz depende da escolha de bases; o objeto intrínseco é o operador linear $T$.
  - **SVD como “lente de rotação–alongamento–rotação”:** traduz qualquer matriz retangular em um sistema de eixos ortogonais ótimos no domínio e no contradomínio. *Limite explícito:* ao contrário da diagonalização $PDP^{-1}$, as bases de entrada ($V$) e saída ($U$) são em geral distintas, logo SVD não simplifica diretamente potências $A^k$.
- **Analogias proibidas / armadilhas conceituais:**
  - **Proibido definir vetor apenas como “seta com módulo, direção e sentido”** sem demarcar imediatamente que isso vale apenas em $\mathbb{R}^2$/$\mathbb{R}^3$ e que vetores em geral são elementos de um espaço vetorial (como polinômios e sinais).
  - **Proibido chamar matriz de “tabela de números” como definição conceitual** — matrizes representam transformações lineares ou formas bilineares em bases fixadas.
  - **Proibido sugerir que “calcular $A^{-1}$ e multiplicar por $\mathbf{b}$” é o método recomendado para resolver $A\mathbf{x} = \mathbf{b}$** ou que “$\det(A) \approx 0$ mede o quão mal condicionada uma matriz é” (contraexemplo clássico: $10^{-3} I_n$ tem $\det = 10^{-3n}$ mas $\kappa_2 = 1$).
  - **Proibido afirmar que “toda matriz tem uma base de autovetores”** ou confundir matrizes diagonalizáveis com matrizes invertíveis.

---

## 3. Identidade Visual na Estante (`book.yaml` + Capa)

| Token | Hex | Regra WCAG AA | Contraste verificado |
|---|---|---|---|
| `cover_bg` | `#3b1c15` | Fundo da capa 3D (terracota profunda editorial) | — |
| `cover_ink` | `#f5ede4` | $\ge 4{,}5:1$ sobre `cover_bg` | `13,29:1` |
| `cover_accent` | `#e8b48a` | $\ge 4{,}5:1$ sobre `cover_bg` | `8,31:1` |
| `accent_light` | `#8a3c24` | $\ge 4{,}5:1$ sobre `#f8f7f3` (Claro) e `#f2e7d3` (Sépia) | `7,12:1` / `6,23:1` |
| `accent_dark` | `#eba084` | $\ge 4{,}5:1$ sobre `#161717` e `#1f2120` (Escuro) | `8,46:1` / `7,63:1` |

- **Capa:** `cover_image: "assets/cover.jpg"` *(3:4 full-bleed via `image-generator`, **sem texto embutido**, 38% superiores e 10% inferiores mais escuros e limpos para a tipografia HTML)* e `cover_svg: "assets/cover.svg"` *(fallback geométrico minimalista)*.
- **Conceito visual da capa:** Composição geométrica editorial inspirada na transformação de uma esfera unitária em um elipsoide (SVD) sobre uma malha linear sutil em tons de terracota escura, cobre quente e marfim pergaminho, evocando uma edição clássica da *MIT Press* ou *Princeton University Press*.

---

## 4. Arquitetura em Partes, Capítulos Atômicos e DAG

> **Regra anti-inversão:** nenhum capítulo pode depender de conceito de capítulo posterior. Prefixo obrigatório de IDs por capítulo: `capXX-...`. Nenhum documento usa o ID reservado `problemas`.

### Parte I (`parte-1`) — Geometria, Sistemas e Eliminação

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap00` | O Mapa da Álgebra Linear | 8 min | `—` | `—` | — | Visão panorâmica das 5 Partes, fio condutor da malha de sensores, ponte entre geometria e decomposições e perguntas `guiding`. |
| `cap01` | Vetores, Combinações Lineares e Geometria em $\mathbb{R}^n$ | 11 min | `—` | `—` | `cap00` | Espaço $\mathbb{R}^n$, soma e escalar, combinações lineares, *span* geométrico, produto escalar elementar e norma euclidiana. |
| `cap02` | Sistemas Lineares e Eliminação de Gauss | 12 min | `—` | `—` | `cap01` | Visão por linhas vs. visão por colunas, operações elementares, forma escalonada (REF/RREF), pivôs, variáveis livres e pivoteamento parcial. |
| `cap03` | Álgebra Matricial, Inversas e Fatoração $LU$ | 13 min | `—` | `—` | `cap02` | Multiplicação matricial (4 interpretações), matrizes elementares, inversa (Gauss–Jordan), transposta e fatoração $PA = LU$ com custo $O(n^3)$. |

### Parte II (`parte-2`) — Espaços Vetoriais e os Quatro Subespaços

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap04` | Espaços Vetoriais e Subespaços | 11 min | `—` | `—` | `cap01`, `cap03` | Os 8 axiomas sobre $\mathbb{R}$, exemplos abstratos ($\mathbb{R}^n$, $\mathcal{P}_n$, $\mathbb{R}^{m\times n}$, $C([a,b])$), critério de subespaço, espaço coluna e espaço nulo. |
| `cap05` | Independência Linear, Base e Dimensão | 13 min | `—` | `—` | `cap02`, `cap04` | Independência linear, conjuntos geradores, Teorema da Troca de Steinitz, invariância da dimensão, coordenadas em uma base e soma direta. |
| `cap06` | Posto e os Quatro Subespaços Fundamentais | 13 min | `—` | `—` | `cap05` | Posto linha igual a posto coluna, Teorema do Núcleo e da Imagem ($\operatorname{posto} + \operatorname{nul} = n$) e a estrutura completa dos 4 subespaços de $A$. |
| `cap07` | Transformações Lineares e Mudança de Base | 13 min | `—` | `—` | `cap05`, `cap06` | Aplicações lineares, núcleo e imagem abstratos, isomorfismo $V \cong \mathbb{R}^n$, matriz de $T$ em bases gerais e similaridade $[T]_{\mathcal{B}'} = P^{-1}[T]_{\mathcal{B}} P$. |

### Parte III (`parte-3`) — Determinantes e Estrutura Espectral

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap08` | Determinantes: Volume Orientado e Propriedades | 12 min | `—` | `—` | `cap03`, `cap07` | Caracterização multilinear alternada, volume orientado de paralelepípedos, $\det(AB) = \det(A)\det(B)$, cálculo via $PA=LU$, expansão em cofatores e crítica a Cramer. |
| `cap09` | Autovalores, Autovetores e Polinômio Característico | 12 min | `—` | `—` | `cap06`, `cap08` | Direções invariantes $A\mathbf{v} = \lambda\mathbf{v}$, equação característica, traço e determinante, autoespaços e multiplicidades algébrica vs. geométrica. |
| `cap10` | Diagonalização e Sistemas Dinâmicos Lineares | 13 min | `—` | `—` | `cap07`, `cap09` | Critério de diagonalização $A = PDP^{-1}$, potências $A^k$, sistemas dinâmicos discretos $\mathbf{x}_{k+1} = A\mathbf{x}_k$, cadeias de Markov e sistemas de EDOs lineares desacoplados. |
| `cap11` | Autovalores Complexos e o Limite da Diagonalização | 12 min | `—` | `—` | `cap09`, `cap10` | Rotações reais e emergência de $\mathbb{C}$, pares conjugados e forma real $2\times 2$ de escala-rotação, matrizes defeituosas, forma triangular de Schur (enunciado) e ponte conceitual para blocos de Jordan. |

### Parte IV (`parte-4`) — Ortogonalidade, Projeções e Teorema Espectral

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap12` | Produto Interno, Normas e Complementos Ortogonais | 12 min | `—` | `—` | `cap04`, `cap06` | Axiomas de produto interno (real e breve extensão Hermitiana), Cauchy–Schwarz, desigualdade triangular, normas $L_1, L_2, L_\infty$, matrizes ortogonais e $C(A^T) = N(A)^\perp$. |
| `cap13` | Projeções Ortogonais e Mínimos Quadrados | 13 min | `—` | `—` | `cap06`, `cap12` | Matriz de projeção $P = A(A^T A)^{-1}A^T$, equações normais $A^T A \hat{\mathbf{x}} = A^T \mathbf{b}$, regressão linear e ajuste de dados ruidosos na malha de sensores. |
| `cap14` | Gram–Schmidt e a Fatoração $QR$ | 12 min | `—` | `—` | `cap12`, `cap13` | Ortonormalização de Gram–Schmidt clássico e modificado (MGS), fatoração $A = QR$, resolução estável de mínimos quadrados via $R\hat{\mathbf{x}} = Q^T\mathbf{b}$ e refletores de Householder. |
| `cap15` | Teorema Espectral, Formas Quadráticas e Matrizes Definidas Positivas | 14 min | `—` | `—` | `cap10`, `cap11`, `cap12` | Demonstração do Teorema Espectral real ($S = Q\Lambda Q^T$), quociente de Rayleigh, formas quadráticas, Lei da Inércia de Sylvester, testes de positividade definida e fatoração de Cholesky $S = L L^T$. |

### Parte V (`parte-5`) — SVD, Baixo Posto e Estabilidade Numérica

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap16` | Decomposição em Valores Singulares (SVD) | 14 min | `—` | `—` | `cap06`, `cap14`, `cap15` | Existência e demonstração construtiva de $A = U\Sigma V^T$ via $A^T A$, bases ortonormais dos quatro subespaços, interpretação geométrica esfera→elipsoide e SVD reduzida. |
| `cap17` | Pseudoinversa de Moore–Penrose e Aproximação de Baixo Posto | 13 min | `—` | `—` | `cap13`, `cap16` | Solução de norma mínima via $A^+ = V\Sigma^+ U^T$, propriedades de Penrose, norma espectral e de Frobenius, e demonstração do Teorema de Eckart–Young–Mirsky. |
| `cap18` | Aplicações Estruturais: PCA, Compressão e Grafos | 13 min | `—` | `—` | `cap15`, `cap16`, `cap17` | Análise de Componentes Principais (PCA) como SVD da matriz centrada, compressão de imagens/sensores de baixo posto e laplaciana espectral de grafos (conectividade algébrica de Fiedler). |
| `cap19` | Condicionamento, Normas Matriciais e Estabilidade Numérica | 13 min | `—` | `—` | `cap03`, `cap14`, `cap16` | Normas matriciais induzidas, número de condição $\kappa_2(A) = \sigma_1/\sigma_r$, propagação de erro em ponto flutuante IEEE 754, patologia das equações normais ($\kappa(A^T A) = \kappa(A)^2$) e matrizes de Hilbert. |

### Apêndices (`appendices[]`)

| ID | Rótulo | Título | Conteúdo |
|---|---|---|---|
| `apendice-a` | Apêndice A | Notação, Conjuntos e Revisão de Corpos ($\mathbb{R}$ e $\mathbb{C}$) | Tabela completa de símbolos, convenções de vetores/matrizes, aritmética de $\mathbb{C}$ (módulo, conjugado, fórmula de Euler) e propriedades de corpo usadas no volume. |
| `apendice-b` | Apêndice B | O Teorema da Matriz Invertível Unificado | Quadro de 14 condições equivalentes para invertibilidade de $A \in \mathbb{R}^{n\times n}$ integrando todas as 5 Partes (sistemas, posto, determinantes, autovalores, ortogonalidade, SVD e condicionamento), com mapa das implicações lógicas. |
| `apendice-c` | Apêndice C | Glossário Operacional e Roteiro de Continuações | Definições curtas de todos os termos-chave e siglas do livro, além do mapa de referências (`include_all: true`) e da ponte para volumes futuros (*Álgebra Linear II* e *Álgebra Linear Numérica*). |

### Mapa de Cadernos de Problemas (`practice/` e `problem_sets`)

> Padrão *Paper-First*: listas autocontidas com `hints` progressivas (sem *bottom-out spoilers*), `audit_points`, `common_pitfall`, `numeric_check` verificado por script espelho Python e proibição estrita de vazamento fora de `covers_chapters`.

| Parte / Escopo | ID da Lista (`practice/*.yaml`) | Vínculo (`book.yaml`) | Capítulos (`covers_chapters`) | Arquétipos prioritários (`formal`) | Meta & `difficulty` (1–5) | Script espelho (`verification/`) |
|---|---|---|---|---|---|---|
| Parte I | `pratica-parte-01` | `parts[0].practice` | `cap01`–`cap03` | `apply`, `variation_chain`, `claim_eval`, `construct` | 14 (`1–5`) | `pratica_parte_01_verify.py` |
| Parte II | `pratica-parte-02` | `parts[1].practice` | `cap04`–`cap07` | `claim_eval`, `construct`, `variation_chain`, `critique` | 14 (`1–5`) | `pratica_parte_02_verify.py` |
| Parte III | `pratica-parte-03` | `parts[2].practice` | `cap08`–`cap11` | `apply`, `claim_eval`, `construct`, `synthesis` | 14 (`1–5`) | `pratica_parte_03_verify.py` |
| Parte IV | `pratica-parte-04` | `parts[3].practice` | `cap12`–`cap15` | `apply`, `variation_chain`, `claim_eval`, `construct`, `synthesis` | 14 (`1–5`) | `pratica_parte_04_verify.py` |
| Parte V | `pratica-parte-05` | `parts[4].practice` | `cap16`–`cap19` | `apply`, `claim_eval`, `critique`, `synthesis` | 14 (`1–5`) | `pratica_parte_05_verify.py` |
| Exame Integrador | `exame-integrador` | `problem_sets[0]` | `cap01`–`cap19` | `synthesis`, `claim_eval`, `critique`, `construct` | 16 (`2–5`) | `exame_integrador_verify.py` |

---

## 5. Convenções Terminológicas, Notação e Verificação

- **Termos estrangeiros:** em *itálico* quando mantidos sem tradução única (*span*, *pivot* → usar “pivô” em português; *back-substitution* → “substituição regressiva”; *floating point* → “ponto flutuante”; *low-rank* → “baixo posto”; *overfitting* / *condition number* → “número de condição”).
- **Siglas (expansão obrigatória na 1.ª ocorrência do livro):**
  - **REF** — *Row Echelon Form* (forma escalonada por linhas)
  - **RREF** — *Reduced Row Echelon Form* (forma escalonada reduzida por linhas)
  - **LU** — fatoração *Lower–Upper* (triangular inferior–superior)
  - **EDO** — equação diferencial ordinária
  - **MGS** — *Modified Gram–Schmidt* (Gram–Schmidt modificado)
  - **QR** — fatoração ortogonal–triangular superior
  - **SVD** — *Singular Value Decomposition* (Decomposição em Valores Singulares)
  - **PCA** — *Principal Component Analysis* (Análise de Componentes Principais)
  - **IEEE 754** — padrão *Institute of Electrical and Electronics Engineers* 754 para aritmética de ponto flutuante
  - **FLOP** — *floating-point operation* (operação em ponto flutuante)
- **Unidades, decimais e formatação:** português brasileiro sob Novo Acordo Ortográfico (VOLP), aspas tipográficas `“...”`, vírgula decimal na prosa (`4,5`) e `$4{,}5$` no KaTeX; acentos em fórmulas somente dentro de `\text{...}`.
- **Tabela de termos/símbolos globais:**

| Termo / Símbolo | Significado congelado | Escopo |
|---|---|---|
| $\mathbb{R}, \mathbb{C}, \mathbb{F}$ | Corpos dos reais, complexos e corpo genérico ($\mathbb{R}$ ou $\mathbb{C}$) | Global |
| $\mathbf{u}, \mathbf{v}, \mathbf{x}, \mathbf{b}$ | Vetores **coluna** em $\mathbb{R}^n$ (ou $\mathbb{C}^n$) | Global |
| $A, B, Q, U, V, P$ | Matrizes em letras maiúsculas; $a_{ij}$ ou $(A)_{ij}$ denota a entrada na linha $i$, coluna $j$ | Global |
| $I_n$ | Matriz identidade $n \times n$ | Global |
| $A^T, A^*$ | Transposta real e transposta conjugada (adjunta Hermitiana) | Global |
| $\operatorname{span}(S)$ | Subespaço gerado pelo conjunto $S$ | Global |
| $C(A), N(A), C(A^T), N(A^T)$ | Espaço coluna, espaço nulo, espaço linha e espaço nulo à esquerda de $A$ | Global |
| $\operatorname{posto}(A), \operatorname{nul}(A)$ | Posto (*rank*) e nulidade (*nullity*) de $A$ | Global |
| $\ker(T), \operatorname{Im}(T)$ | Núcleo e imagem de uma transformação linear $T$ | Global |
| $[T]_{\mathcal{B}}$ ou $[T]_{\mathcal{B}_2 \leftarrow \mathcal{B}_1}$ | Matriz de $T$ na base $\mathcal{B}$ (ou da base $\mathcal{B}_1$ para $\mathcal{B}_2$) | Global |
| $\det(A), \operatorname{tr}(A)$ | Determinante e traço de uma matriz quadrada $A$ | Global |
| $\langle \mathbf{u}, \mathbf{v} \rangle$ | Produto interno (em $\mathbb{R}^n$, $\mathbf{u}^T\mathbf{v}$; em $\mathbb{C}^n$, linear no 1.º ou convenção $\mathbf{u}^*\mathbf{v}$ explicitada no `cap12` — **congelado:** $\langle \mathbf{u}, \mathbf{v} \rangle = \mathbf{u}^T\mathbf{v}$ em $\mathbb{R}^n$ e $\mathbf{v}^*\mathbf{u}$ quando complexo, mantendo linearidade no 1.º argumento e conjugado-linearidade no 2.º) | Global |
| $\|\mathbf{x}\|_2, \|\mathbf{x}\|_1, \|\mathbf{x}\|_\infty$ | Normas vetoriais euclidiana, $\ell_1$ e do máximo | Global |
| $\|A\|_2, \|A\|_F$ | Norma matricial espectral (induzida por $\ell_2$) e norma de Frobenius | Global |
| $A^+$ | Pseudoinversa de Moore–Penrose | `cap17`–`cap19` |
| $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$ | Valores singulares não nulos ordenados de $A$ | `cap16`–`cap19` |
| $\kappa_2(A)$ | Número de condição na norma espectral ($\|A\|_2\|A^{-1}\|_2 = \sigma_1/\sigma_n$) | `cap19` |

- **Bloco STEM & Código:**
  - **Notação/shapes:** vetores coluna $\mathbf{x} \in \mathbb{R}^n$ (`shape (n,)` ou `(n, 1)` em NumPy), matrizes $A \in \mathbb{R}^{m \times n}$ (`shape (m, n)`), fatores SVD $U \in \mathbb{R}^{m\times m}$, $\Sigma \in \mathbb{R}^{m\times n}$, $V^T \in \mathbb{R}^{n\times n}$.
  - **Linguagem de `codewalk`:** Python `3.9+` com `numpy` (`2.0.2`) e `scipy.linalg` (`1.13.1`); todo código `executable: true` usa `from __future__ import annotations` quando necessário.
  - ***Runner* em `books/algebra-linear/verification/`:** `python` *(Python `3.9.6` com `from __future__ import annotations`, validando 100% dos exemplos, tabelas, gráficos sintéticos, `numeric_check` e `ESTANTE_NUMERIC_CHECKS_JSON`)*.

---

## 6. Contratos Congelados de Mídia Viva, Editorial e Dados

> **Honestidade visual inviolável:** nenhum ativo `photo`, `archival` ou `map` será gerado por IA. Neste volume puramente matemático/computacional, toda mídia visual é original e matemática: diagramas SVG semânticos, laboratórios React interativos, animações Manim (sem LaTeX, Pango + Unicode) e gráficos verificados computacionalmente, além da capa editorial 3:4 (`assets/cover.jpg` + `assets/cover.svg`).

### 6.1 Diagramas (`diagram`)

| ID | Cap. | Bloco / `engine` | `kind` | `src` | Origem & Licença | Objetivo visual & `alt` |
|---|---|---|---|---|---|---|
| `cap00-diag-mapa` | `cap00` | `diagram` (`svg_asset`) | — | `assets/diagrams/mapa-jornada.svg` | Original (Estante) | Mapa das 5 Partes, fio condutor e pontes para volumes de continuação sem *split-attention*. |
| `cap01-diag-comb-linear` | `cap01` | `diagram` (`svg_asset`) | — | `assets/diagrams/combinacao-linear-plano.svg` | Original (Estante) | Grade gerada por $c_1\mathbf{u} + c_2\mathbf{v}$ em $\mathbb{R}^2$ com passos ①②③ integrados. |
| `cap03-diag-lu-pipeline` | `cap03` | `diagram` (`svg_asset`) | — | `assets/diagrams/fatoracao-lu-fluxo.svg` | Original (Estante) | Fluxo da fatoração $PA = LU$: decomposição única $O(n^3)$ e reuso em $L\mathbf{y} = P\mathbf{b}$ / $U\mathbf{x} = \mathbf{y}$ em $O(n^2)$. |
| `cap06-diag-quatro-subespacos` | `cap06` | `diagram` (`svg_asset`) | — | `assets/diagrams/quatro-subespacos.svg` | Original (Estante) | Teorema Fundamental da Álgebra Linear: dimensões $r$, $n-r$, $m-r$, ação bijetiva $C(A^T) \xrightarrow{A} C(A)$ e nulidades. |
| `cap07-diag-mudanca-base` | `cap07` | `diagram` (`svg_asset`) | — | `assets/diagrams/mudanca-base-comutativo.svg` | Original (Estante) | Diagrama comutativo da similaridade $[T]_{\mathcal{B}'} = P^{-1}[T]_{\mathcal{B}} P$ entre sistemas de coordenadas. |
| `cap13-diag-projecao-ortogonal` | `cap13` | `diagram` (`svg_asset`) | — | `assets/diagrams/projecao-minimos-quadrados.svg` | Original (Estante) | Subespaço $C(A)$, vetor $\mathbf{b}$, projeção $\mathbf{p} = A\hat{\mathbf{x}}$ e resíduo ortogonal $\mathbf{e} = \mathbf{b} - \mathbf{p} \perp C(A)$. |
| `cap16-diag-svd-geometria` | `cap16` | `diagram` (`svg_asset`) | — | `assets/diagrams/svd-geometria-esfera-elipse.svg` | Original (Estante) | Sequência geométrica de $A = U\Sigma V^T$: base $\mathbf{v}_1,\mathbf{v}_2$ no círculo unitário → semi-eixos $\sigma_1\mathbf{u}_1, \sigma_2\mathbf{u}_2$ na elipse. |
| `cap19-diag-condicionamento` | `cap19` | `diagram` (`svg_asset`) | — | `assets/diagrams/condicionamento-perturbacao.svg` | Original (Estante) | Bola de perturbação $\Delta\mathbf{b}$ amplificada anisotropicamente na direção de $\sigma_{\min}$ proporcional a $\kappa_2(A)$. |

### 6.2 Laboratórios (`interactive_lab`), Animações (`animation`) e Gráficos (`chart`)

| ID | Cap. | Bloco | `widget` / `engine` / `kind` | Contrato de `props` / `steps[].time_s` / `y_scale` | `predict_prompt` / Fonte / `fallback_summary` |
|---|---|---|---|---|---|
| `cap01-anim-span` | `cap01` | `animation` | `manim_video` (`assets/animations/span-combinacoes.{mp4,webm}` + `-poster.png`) | `steps` com `time_s` crescentes (confirmados no *Wave Rollup* 1) | Mostra cobertura de $\mathbb{R}^2$ por dois vetores LI e colapso em reta quando ficam colineares. |
| `cap02-lab-gauss` | `cap02` | `interactive_lab` | `linear-system-geometry` | `{ a11?: number, a12?: number, a21?: number, a22?: number, b1?: number, b2?: number, preset?: 'unico' \| 'quase-paralelo' \| 'singular-infinito' \| 'impossivel' }` | `predict_prompt` falsificável sobre inclinação de retas e colinearidade das colunas; `fallback_summary` com solução exata e condição de pivô. |
| `cap07-lab-transformacao` | `cap07` | `interactive_lab` | `linear-transform-2d` | `{ a?: number, b?: number, c?: number, d?: number, showUnitCircle?: boolean, preset?: 'cisalhamento' \| 'rotacao' \| 'reflexao' \| 'projecao' \| 'escala' }` | `predict_prompt` sobre área orientada, conservação da origem e colapso de posto; `fallback_summary` descritivo. |
| `cap08-anim-determinante` | `cap08` | `animation` | `manim_video` (`assets/animations/determinante-area.{mp4,webm}` + `-poster.png`) | `steps` com `time_s` crescentes (confirmados no *Wave Rollup* 3) | Quadrado unitário deformado em paralelogramo: $\det > 0$, inversão de orientação ($\det < 0$) e colapso ($\det = 0$). |
| `cap09-lab-autovalores` | `cap09` | `interactive_lab` | `eigen-explorer-2d` | `{ a?: number, b?: number, c?: number, d?: number, probeAngleDeg?: number, preset?: 'hiperbolico' \| 'simetrico' \| 'rotacao' \| 'cisalhamento-defeituoso' }` | `predict_prompt` sobre alinhamento de $A\mathbf{x}$ com $\mathbf{x}$ ao girar o vetor-teste e desaparecimento de autovetores reais em rotações. |
| `cap10-chart-potencias` | `cap10` | `chart` | `line` (`y_scale: log`) | Séries de $\|A^k \mathbf{x}_0\|_2$ para regimes $|\lambda_1| < 1$, $= 1$ e $> 1$, com `annotations` em $k=10$ | Dados sintéticos verificados por `verification/cap10_verify.py`. |
| `cap13-lab-minimos-quadrados` | `cap13` | `interactive_lab` | `least-squares-proj` | `{ slope?: number, intercept?: number, noiseScale?: number, showOptimal?: boolean, preset?: 'sensores-base' \| 'outlier-extremo' \| 'colinear' }` | `predict_prompt` sobre o ângulo entre vetor de resíduos $\mathbf{e}$ e as colunas de $A$ quando o erro quadrático atinge o mínimo. |
| `cap14-anim-gram-schmidt` | `cap14` | `animation` | `manim_video` (`assets/animations/gram-schmidt.{mp4,webm}` + `-poster.png`) | `steps` com `time_s` crescentes (confirmados no *Wave Rollup* 4) | Subtração sequencial de projeções e normalização gerando base ortonormal $\{\mathbf{q}_1, \mathbf{q}_2, \mathbf{q}_3\}$. |
| `cap15-lab-formas-quadraticas` | `cap15` | `interactive_lab` | `quadratic-form-spectrum` | `{ s11?: number, s12?: number, s22?: number, preset?: 'definida-positiva' \| 'sela-indefinida' \| 'semidefinida' \| 'isotropica' }` | `predict_prompt` sobre mudança de elipses para hipérboles quando $s_{12}$ ultrapassa $\sqrt{s_{11}s_{22}}$. |
| `cap16-anim-svd-acao` | `cap16` | `animation` | `manim_video` (`assets/animations/svd-acao-geometrica.{mp4,webm}` + `-poster.png`) | `steps` com `time_s` crescentes (confirmados no *Wave Rollup* 5) | Decomposição visual contínua: $V^T$ (rotação) → $\Sigma$ (escalonamento) → $U$ (rotação final). |
| `cap16-lab-svd` | `cap16` | `interactive_lab` | `svd-geometry-lab` | `{ a?: number, b?: number, c?: number, d?: number, stage?: 'original' \| 'vt' \| 'sigma' \| 'u' \| 'rank1', preset?: 'elipse-geral' \| 'quase-singular' \| 'ortogonal' \| 'simetrica' }` | `predict_prompt` sobre razão $\sigma_1/\sigma_2$ e perda relativa de norma de Frobenius ao truncar para posto 1. |
| `cap17-chart-eckart-young` | `cap17` | `chart` | `line` (`y_scale: linear`) | Decaimento de $\sigma_k$ e fração de energia acumulada $\sum_{i=1}^k \sigma_i^2 / \|A\|_F^2$ da matriz de campo de sensores | Dados sintéticos verificados por `verification/cap17_verify.py`. |
| `cap19-chart-hilbert-cond` | `cap19` | `chart` | `line` (`y_scale: log`) | $\kappa_2(H_n)$ e erro relativo de resolução por $PA=LU$, $QR$ e equações normais para $n = 2 \dots 12$ | Dados sintéticos verificados por `verification/cap19_verify.py`. |

---

## 7. Exercícios, Verificação e Plano de Ondas (Fase 1)

- **Alvo de exercícios por capítulo:**
  - `cap00`: 2 exercícios `guiding` (perguntas abertas que motivam a jornada sem gabarito prematuro).
  - `cap01`–`cap19`: **4–5 exercícios *Paper-First* por capítulo**, cobrindo `warmup`, `fading`, `application`/`engineering`, `diagnosis`/`proof` e `interleaved` (a partir de `cap02`), com `hints` em camadas progressivas (sem *bottom-out spoilers*), `audit_points`, `common_pitfall` e `numeric_check` verificado quando houver resposta numérica fechada.
- **Cadernos de Problemas por Parte + Exame Integrador:** 5 cadernos (`pratica-parte-01` a `pratica-parte-05`, 14 problemas cada, `difficulty: 1–5`) produzidos imediatamente ao fechar cada Parte e auditados em **Rodada Adversarial Editorial**, mais `exame-integrador` (16 problemas, `difficulty: 2–5`) na Fase 2.
- **Verificação exigida:** 1 script espelho `books/algebra-linear/verification/capXX_verify.py` por capítulo (`cap01`–`cap19`), 1 script por caderno (`pratica_parte_01_verify.py`..`05` + `exame_integrador_verify.py`), executados via `npm --prefix app run verify-book -- algebra-linear` em Python `3.9.6` (`from __future__ import annotations`), validando 100% dos números, `numeric_check` (`ESTANTE_NUMERIC_CHECKS_JSON`), `traps`, gráficos sintéticos e blocos `codewalk` `executable: true`.

| Onda | Papéis paralelos | Fronteiras disjuntas de escrita | Entregas do *Wave Rollup* |
|---|---|---|---|
| **Onda 1 (Parte I)** | Escritores A–D + Construtor de Mídia 1 | `cap00`–`cap03` + `verification/cap01..03_verify.py`; `cover.jpg`, `cover.svg`, `mapa-jornada.svg`, `combinacao-linear-plano.svg`, `fatoracao-lu-fluxo.svg`, `span-combinacoes.*`, `linear-system-geometry.tsx/.test.ts`; depois `pratica-parte-01.yaml` + `pratica_parte_01_verify.py` + Rodada Adversarial | Confirmação de `time_s` de `cap01-anim-span`, siglas expandidas, âncoras `cap00`–`cap03`, exemplo da malha de sensores, novas refs. |
| **Onda 2 (Parte II)** | Escritores A–D + Construtor de Mídia 2 | `cap04`–`cap07` + `verification/cap04..07_verify.py`; `quatro-subespacos.svg`, `mudanca-base-comutativo.svg`, `linear-transform-2d.tsx/.test.ts`; depois `pratica-parte-02.yaml` + `pratica_parte_02_verify.py` + Rodada Adversarial | Âncoras `cap04`–`cap07`, notação congelada de $[T]_{\mathcal{B}}$ e dos 4 subespaços, novas refs. |
| **Onda 3 (Parte III)** | Escritores A–D + Construtor de Mídia 3 | `cap08`–`cap11` + `verification/cap08..11_verify.py`; `determinante-area.*`, `eigen-explorer-2d.tsx/.test.ts`; depois `pratica-parte-03.yaml` + `pratica_parte_03_verify.py` + Rodada Adversarial | Confirmação de `time_s` de `cap08-anim-determinante`, convenções de autovalores complexos e ponte Jordan, novas refs. |
| **Onda 4 (Parte IV)** | Escritores A–D + Construtor de Mídia 4 | `cap12`–`cap15` + `verification/cap12..15_verify.py`; `projecao-minimos-quadrados.svg`, `gram-schmidt.*`, `least-squares-proj.tsx/.test.ts`, `quadratic-form-spectrum.tsx/.test.ts`; depois `pratica-parte-04.yaml` + `pratica_parte_04_verify.py` + Rodada Adversarial | Confirmação de `time_s` de `cap14-anim-gram-schmidt`, convenção do produto interno e Teorema Espectral, novas refs. |
| **Onda 5 (Parte V)** | Escritores A–D + Construtor de Mídia 5 | `cap16`–`cap19` + `verification/cap16..19_verify.py`; `svd-geometria-esfera-elipse.svg`, `condicionamento-perturbacao.svg`, `svd-acao-geometrica.*`, `svd-geometry-lab.tsx/.test.ts`; depois `pratica-parte-05.yaml` + `pratica_parte_05_verify.py` + Rodada Adversarial | Confirmação de `time_s` de `cap16-anim-svd-acao`, fechamento do arco narrativo e preparação para Fase 2. |
| **Fase 2 (Integração)** | Escritores Apêndices A–C + Exame Integrador + Coordenador | `appendices/apendice-{a,b,c}.yaml`, `practice/exame-integrador.yaml` + `exame_integrador_verify.py` + Rodada Adversarial; registro dos 6 *widgets* em `registry.ts`/`registry.node.ts`; `sync-catalog`; Hard Gate Camada 1 (`validate-book`, `verify-book`, `lint-pedagogy --strict`, `check-urls`, `test`, `build`). | Passagem 100% verde da Camada 1 antes da Banca Tripla (Fase 3). |

---

## 8. Bibliografia Verificada Inicial (`references.yaml`)

- `[@strang2023introduction]` — Gilbert Strang (2023), *Introduction to Linear Algebra*, 6.ª ed., Wellesley-Cambridge Press — referência central para os quatro subespaços, eliminação, mínimos quadrados e intuição matricial.
- `[@axler2024linear]` — Sheldon Axler (2024), *Linear Algebra Done Right*, 4.ª ed., Springer (Open Access em `linear.axler.net`) — referência para estrutura conceitual de espaços vetoriais, operadores lineares, produto interno, Teorema Espectral e SVD.
- `[@lima2016algebra]` — Elon Lages Lima (2016), *Álgebra Linear*, 9.ª ed., Coleção Matemática Universitária, IMPA — referência brasileira canônica de rigor formal e terminologia em português.
- `[@hoffman1971linear]` — Kenneth Hoffman & Ray Kunze (1971), *Linear Algebra*, 2.ª ed., Prentice-Hall — referência clássica para demonstrações estruturais e ponte conceitual de operadores.
- `[@trefethen1997numerical]` — Lloyd N. Trefethen & David Bau III (1997), *Numerical Linear Algebra*, SIAM — referência para SVD, $QR$ (MGS/Householder), condicionamento e estabilidade numérica.
- `[@golub2013matrix]` — Gene H. Golub & Charles F. Van Loan (2013), *Matrix Computations*, 4.ª ed., Johns Hopkins University Press — referência computacional para $LU$, Cholesky, $QR$, SVD e pseudoinversa.
- `[@horn2013matrix]` — Roger A. Horn & Charles R. Johnson (2013), *Matrix Analysis*, 2.ª ed., Cambridge University Press — referência avançada para quociente de Rayleigh, matrizes definidas positivas e normas matriciais.
- `[@higham2002accuracy]` — Nicholas J. Higham (2002), *Accuracy and Stability of Numerical Algorithms*, 2.ª ed., SIAM — referência para ponto flutuante e condicionamento.
- `[@eckart1936approximation]` — Carl Eckart & Gale Young (1936), *The approximation of one matrix by another of lower rank*, Psychometrika 1(3), 211–218 — artigo original da aproximação ótima de baixo posto.
- `[@pearson1901lines]` — Karl Pearson (1901), *On lines and planes of closest fit to systems of points in space*, Philosophical Magazine 2(11), 559–572 — origem geométrica da PCA.
- `[@hotelling1933analysis]` — Harold Hotelling (1933), *Analysis of a complex of statistical variables into principal components*, Journal of Educational Psychology 24(6), 417–441 — formulação estatística clássica da PCA.
- `[@moore1920reciprocal]` — Eliakim Hastings Moore (1920), *On the reciprocal of the general algebraic matrix*, Bulletin of the AMS 26, 394–395 — primeira definição da inversa generalizada.
- `[@penrose1955generalized]` — Roger Penrose (1955), *A generalized inverse for matrices*, Mathematical Proceedings of the Cambridge Philosophical Society 51(3), 406–413 — caracterização axiomática da pseudoinversa de Moore–Penrose.
- `[@turing1948rounding]` — Alan M. Turing (1948), *Rounding-off errors in matrix processes*, Quarterly Journal of Mechanics and Applied Mathematics 1(1), 287–308 — origem histórica da fatoração $LU$ e do número de condição.
- `[@stewart1993early]` — G. W. Stewart (1993), *On the early history of the singular value decomposition*, SIAM Review 35(4), 551–566 — contexto histórico de Beltrami, Jordan, Sylvester e Schmidt na SVD.
- `[@fiedler1973algebraic]` — Miroslav Fiedler (1973), *Algebraic connectivity of graphs*, Czechoslovak Mathematical Journal 23(2), 298–305 — fundamento espectral da matriz laplaciana de grafos (`cap18`).
- `[@ieee754_2019]` — IEEE (2019), *IEEE Standard for Floating-Point Arithmetic (IEEE Std 754-2019)* — especificação do padrão de ponto flutuante binário `float64` (`cap19`).
- `[@numpy2020harris]` — Charles R. Harris et al. (2020), *Array programming with NumPy*, Nature 585, 357–362 — referência da biblioteca computacional usada nos blocos `codewalk` e na suíte `verification/`.

---

## 9. Checklist de Aprovação Humana (Fase 0)

- [x] `book.yaml` inicial, coletânea (`matematica`) e `CATALOG.md` (`sync-catalog`) consistentes.
- [x] `profile` (`academico`, com justificativa), `epistemic_mode` (`formal`) e ausência de *overrides* definidos.
- [x] Escopo *in/out* (com ponte para continuações), pré-requisitos, fio condutor e voz editorial congelados.
- [x] Paleta (WCAG AA $\ge 4{,}5:1$, verificada de `6,23:1` a `13,29:1`) e conceito da capa definidos.
- [x] DAG de 20 capítulos + 3 apêndices sem inversões, prefixos de ID e mapa de Cadernos de Problemas (`practice/` e `problem_sets`, sem ID reservado `problemas`) conferidos.
- [x] Convenções, *runner* de verificação (`python` 3.9.6 + NumPy/SciPy) e contratos de mídia (8 SVGs, 6 laboratórios React, 4 animações Manim sem LaTeX, 3 gráficos verificados) congelados.
- [x] `references.yaml` inicial verificado em fontes primárias e congelado.
- [x] **Aprovação explícita do usuário registrada para disparar a Fase 1.**
