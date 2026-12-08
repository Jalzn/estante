# SPEC — Álgebra Linear: Geometria, Estrutura Algébrica, Teoria Espectral e Fatorações (`algebra-linear`)

> **Status:** `publicado` · **Versão:** `1.0` · **Volume:** `05` · **Data de aprovação:** `2026-12-04`  
> **Domínio:** Matemática · **Coleção:** `matematica` (ordem `1`) · **Perfil:** `academico`

---

## 1. Identidade, Escopo e Objetivos Pedagógicos

### 1.1 Missão Editorial

Construir um tratado acadêmico completo, autossuficiente e interativo de **Álgebra Linear** voltado à Matemática pura e aplicada — **não** restrito a aprendizado de máquina —, combinando o melhor de cinco linhagens clássicas da literatura mundial:

1. **Intuição geométrica, os quatro subespaços fundamentais e fatorações** — inspiração em Gilbert Strang (*Introduction to Linear Algebra*) [@strang2023ila] e nas visualizações de Grant Sanderson / 3Blue1Brown [@sanderson2016eola].
2. **Abordagem intrínseca, livre de coordenadas, sobre $\mathbb{R}$ e $\mathbb{C}$** — inspiração em Sheldon Axler (*Linear Algebra Done Right*, 4.ª ed.) [@axler2024ladr] e Paul Halmos (*Finite-Dimensional Vector Spaces*) [@halmos1958fdvs].
3. **Clareza axiomática e concisão de provas em português brasileiro** — inspiração em Elon Lages Lima (*Álgebra Linear*, IMPA) [@lima2014al].
4. **Rigor algébrico completo (dualidade, polinômios mínimos, invariância e forma canônica de Jordan)** — inspiração em Kenneth Hoffman & Ray Kunze (*Linear Algebra*, 2.ª ed.) [@hoffman1971la] e Friedberg, Insel & Spence [@friedberg2019la].
5. **Estabilidade numérica, condicionamento e algoritmos modernos (LU com pivoteamento, QR por Householder, Schur/QR iterativo e SVD)** — inspiração em Lloyd Trefethen & David Bau III (*Numerical Linear Algebra*) [@trefethen1997nla] e Golub & Van Loan (*Matrix Computations*) [@golub2013mc].

### 1.2 Perfil e Público-Alvo

- **Perfil:** `academico` (pós-graduação / graduação avançada em Matemática, Física, Engenharia, Estatística e Ciência da Computação).
- **Pré-requisitos assumidos:** matemática do ensino médio e familiaridade inicial com conjuntos, funções, polinômios e números complexos (revisados sob demanda no momento em que o corpo $\mathbb{F} \in \{\mathbb{R}, \mathbb{C}\}$ é introduzido na Parte II). Conhecimento básico de Python/NumPy é útil para acompanhar os blocos `codewalk` opcionais de verificação numérica.
- **Idioma e estilo:** Português Brasileiro (PT-BR) pelo Novo Acordo Ortográfico, aspas tipográficas (`“...”`), travessão (`—`), decimais com vírgula na prosa (`0,01`) e `{,}` no KaTeX, termos técnicos estrangeiros consagrados em *itálico*, expansão obrigatória de siglas na primeira ocorrência.
- **Orçamento de leitura por capítulo atômico:** manter entre **~2.200 e 3.200 `docWords`** (`reading_time_min` entre `11` e `16` minutos; nunca ultrapassar `18 min` nem divergir mais de 30% do cálculo automático de `validate-book`). Para o Apêndice C (laboratório em código), omitir `reading_time_min` manual para cálculo automático.

### 1.3 Identidade Visual (Paleta Terracota — WCAG AA verificada)

- `cover_bg`: `#6e3220`
- `cover_ink`: `#fbf5ee` (contraste `9,06:1`)
- `cover_accent`: `#f5cca8` (contraste `6,58:1`)
- `accent_light`: `#8a3c24` (`7,12:1` no papel Claro; `6,23:1` no papel Sépia)
- `accent_dark`: `#eba084` (`8,46:1` no papel Escuro)
- `cover_image`: `assets/cover.jpg` (capa 3D gerada por `image-generator`, sem texto na imagem)
- `cover_svg`: `assets/cover.svg` (emblema geométrico complementar em `currentColor`)

---

## 2. Arquitetura Curricular e DAG de Capítulos (Sem Inversões)

O livro é organizado em **6 Partes**, **24 capítulos atômicos (`cap00` a `cap23`)** e **3 Apêndices (`apendice-a` a `apendice-c`)**. Nenhum capítulo utiliza teorema, definição ou notação que só apareça em capítulo posterior.

| Parte | ID | Título | Pré-requisitos (DAG) | Mídia Principal | Verificação Python |
|---|---|---|---|---|---|
| **Parte I — Geometria Concreta, Sistemas Lineares e os Quatro Subespaços** | `cap00` | Prefácio, Mapa do Livro e a Visão Unificada da Álgebra Linear | — | `diagram` (`mapa-livro.svg`) | — (conceitual) |
| | `cap01` | Vetores em $\mathbb{R}^n$, Combinações Lineares e as Duas Visões de $\mathbf{A}\mathbf{x}=\mathbf{b}$ | `cap00` | `animation` (`linhas-vs-colunas-2d`) | `cap01_verify.py` |
| | `cap02` | Eliminação Gaussiana, Matrizes Elementares e Fatoração $PA = LU$ | `cap01` | `interactive_lab` (`lu-elimination-lab`) | `cap02_verify.py` |
| | `cap03` | Independência Linear, Posto e os Quatro Subespaços Fundamentais | `cap02` | `animation` (`quatro-subespacos`), `diagram` (`quatro-subespacos-strang.svg`) | `cap03_verify.py` |
| **Parte II — Espaços Vetoriais Abstratos, Transformações Lineares e Dualidade** | `cap04` | Espaços Vetoriais sobre $\mathbb{R}$ e $\mathbb{C}$, Subespaços e Somas Diretas | `cap03` | — (exemplos abstratos: polinômios, matrizes, funções) | `cap04_verify.py` |
| | `cap05` | Bases, Dimensão, Coordenadas e o Teorema da Extensão de Bases | `cap04` | — (prova do Lema da Troca de Steinitz e fórmula de Grassmann) | `cap05_verify.py` |
| | `cap06` | Transformações Lineares, Núcleo, Imagem e o Teorema do Núcleo e da Imagem | `cap05` | `diagram` (`teorema-nucleo-imagem.svg`) | `cap06_verify.py` |
| | `cap07` | Representação Matricial, Mudança de Base e Semelhança de Operadores | `cap06` | `animation` (`mudanca-de-base`), `interactive_lab` (`change-of-basis-lab`), `diagram` (`diagrama-comutativo-base.svg`) | `cap07_verify.py` |
| | `cap08` | Espaço Dual, Funcionais Lineares, Anuladores e Transposta Abstrata | `cap07` | — (base dual, bidual canônico $V \cong V^{**}$, $T^\top$) | `cap08_verify.py` |
| **Parte III — Produto Interno, Ortogonalidade e Aproximação** | `cap09` | Produtos Internos sobre $\mathbb{R}$ e $\mathbb{C}$, Normas e Projeções Ortogonais | `cap08` | `interactive_lab` (`least-squares-projection-lab`) | `cap09_verify.py` |
| | `cap10` | Ortonormalização: Gram–Schmidt, Reflexões de Householder e Fatoração QR | `cap09` | `animation` (`gram-schmidt-householder`), `interactive_lab` (`qr-stability-lab`) | `cap10_verify.py` |
| | `cap11` | Teorema da Representação de Riesz, Operadores Adjuntos e Mínimos Quadrados | `cap10` | `diagram` (`riesz-adjunto.svg`) | `cap11_verify.py` |
| **Parte IV — Determinantes e Teoria Espectral** | `cap12` | Formas Multilineares Alternadas, Determinantes e Volume Orientado | `cap07`, `cap10` | `interactive_lab` (`determinant-volume-lab`) | `cap12_verify.py` |
| | `cap13` | Subespaços Invariantes, Autovalores e Existência Espectral sem Determinantes | `cap07`, `cap12` | `animation` (`autovetores-rotacao-cisalhamento`) | `cap13_verify.py` |
| | `cap14` | Diagonalização, Polinômio Característico e o Teorema de Cayley–Hamilton | `cap12`, `cap13` | — (diagonalizabilidade, recorrências e potências) | `cap14_verify.py` |
| **Parte V — Operadores Especiais, Formas Bilineares e Forma Canônica de Jordan** | `cap15` | Triangularização de Schur e Operadores Normais em Espaços com Produto Interno | `cap11`, `cap13` | — (Teorema de Schur complexo e real; caracterização de normais) | `cap15_verify.py` |
| | `cap16` | Teorema Espectral (Real e Complexo), Operadores Autoadjuntos e Unitários | `cap15` | `diagram` (`hierarquia-operadores.svg`) | `cap16_verify.py` |
| | `cap17` | Formas Bilineares, Formas Quadráticas, Lei da Inércia de Sylvester e Matrizes Positivas | `cap16` | `interactive_lab` (`quadratic-forms-conics-lab`) | `cap17_verify.py` |
| | `cap18` | Polinômio Mínimo, Autoespaços Generalizados e Forma Canônica de Jordan | `cap14` | `diagram` (`blocos-jordan.svg`) | `cap18_verify.py` |
| **Parte VI — SVD, Estabilidade Numérica e Aplicações Estruturais** | `cap19` | Decomposição Polar e Decomposição em Valores Singulares (SVD) | `cap16`, `cap17` | `animation` (`geometria-svd-3etapas`) | `cap19_verify.py` |
| | `cap20` | Pseudoinversa de Moore–Penrose, Eckart–Young e as Cinco Grandes Fatorações | `cap19` | `diagram` (`cinco-fatoracoes.svg`) | `cap20_verify.py` |
| | `cap21` | Normas Matriciais, Número de Condição e Estabilidade Numérica em Ponto Flutuante | `cap10`, `cap19` | — (erros *backward*, IEEE-754, $\kappa_2(\mathbf{A})$, algoritmo QR de Francis) | `cap21_verify.py` |
| | `cap22` | Exponencial Matricial, Sistemas Dinâmicos Lineares e Cadeias de Markov | `cap18`, `cap21` | `interactive_lab` (`eigen-dynamics-markov-lab`) | `cap22_verify.py` |
| | `cap23` | Teoria Espectral de Grafos, Laplaciano e Fronteiras (Tensores e Espaços de Hilbert) | `cap16`, `cap19`, `cap22` | — (Cheeger/Fiedler, produto tensorial, ponte para dimensão infinita) | `cap23_verify.py` |
| **Apêndices** | `apendice-a` | Tabela Canônica de Notação, Símbolos e Glossário Bilíngue (PT-BR / EN) | `cap00`–`cap23` | — | — |
| | `apendice-b` | Formulário de Teoremas Estruturais, Desigualdades e Fatorações | `cap00`–`cap23` | — | `apendice_b_verify.py` |
| | `apendice-c` | Laboratório Computacional em Python/NumPy: Implementações do Zero | `cap00`–`cap23` | `codewalk` (`executable: true`) | `apendice_c_verify.py` |

> **Nota sobre o DAG:** `cap13` introduz existência de autovalores sobre $\mathbb{C}$ *sem determinantes* (à la Axler, via polinômios em $T$) e conecta à caracterização $\det(\mathbf{A} - \lambda \mathbf{I}) = 0$ construída em `cap12`; assim `cap12` precede `cap13`, garantindo zero referências futuras. `cap18` (Jordan) depende apenas de `cap14` (polinômios e operadores em espaços vetoriais sobre $\mathbb{F}$, sem depender de produto interno).

---

## 3. Convenções de Notação Congeladas

Todas as ondas de redação e todos os *widgets*/diagramas devem obedecer rigorosamente a esta tabela:

| Conceito | Notação Canônica (KaTeX) | Observações |
|---|---|---|
| Corpo de escalares | $\mathbb{F} \in \{\mathbb{R}, \mathbb{C}\}$ | Introduzido formalmente em `cap04`; na Parte I usa-se $\mathbb{R}$. |
| Vetores concretos em $\mathbb{F}^n$ | $\mathbf{u}, \mathbf{v}, \mathbf{w}, \mathbf{x}, \mathbf{b}$ | Vetores coluna em negrito minúsculo; vetor nulo $\mathbf{0}$. |
| Vetores abstratos em espaço $V$ | $u, v, w \in V$ | Itálico simples (convenção de Axler/Lima) quando em espaço vetorial abstrato; vetor de coordenadas $[\,v\,]_{\mathcal{B}} \in \mathbb{F}^n$. |
| Matrizes | $\mathbf{A}, \mathbf{B}, \mathbf{P}, \mathbf{Q}, \mathbf{U}, \mathbf{V}, \boldsymbol{\Sigma}, \mathbf{I}_n$ | Negrito maiúsculo; entradas $a_{ij}$ ou $(\mathbf{A})_{ij}$. |
| Operadores / transformações lineares | $T \colon V \to W$, $S \in \mathcal{L}(V, W)$, $\mathcal{L}(V) = \mathcal{L}(V, V)$ | Matriz de $T$ nas bases $\mathcal{B}, \mathcal{C}$: $[\,T\,]_{\mathcal{C} \leftarrow \mathcal{B}}$ (ou $[\,T\,]_{\mathcal{B}}$ quando $V=W$ e $\mathcal{B}=\mathcal{C}$). |
| Transposta e transposta conjugada | $\mathbf{A}^\top$ (real), $\mathbf{A}^*$ ou $\mathbf{A}^\mathsf{H}$ (conjugada transposta: preferir $\mathbf{A}^*$) | Adjunto de operador: $T^* \colon W \to V$. Conjugado de escalar: $\overline{\alpha}$. |
| Espaço gerado, núcleo, imagem, posto | $\operatorname{span}(S)$, $\ker(T)$ / $\ker(\mathbf{A})$, $\operatorname{Im}(T)$ / $\operatorname{Im}(\mathbf{A})$, $\operatorname{posto}(\mathbf{A})$ | Evitar $\operatorname{rank}$ em fórmulas (citar *rank* em itálico apenas na primeira definição). |
| Base ordenada | $\mathcal{B} = (v_1, \dots, v_n)$, base canônica $\mathcal{E} = (\mathbf{e}_1, \dots, \mathbf{e}_n)$ | Parênteses indicam lista ordenada. |
| Espaço dual e base dual | $V^* = \mathcal{L}(V, \mathbb{F})$, $\varphi \in V^*$, $\mathcal{B}^* = (\varphi_1, \dots, \varphi_n)$ | Anulador de $U \subset V$: $U^0 = \{\varphi \in V^* \mid \varphi(u)=0\ \forall u \in U\}$. |
| Produto interno (convenção matemática) | $\langle u, v \rangle$ | **Linear na primeira entrada, conjugado-linear (antilinear) na segunda:** $\langle \alpha u, \beta v \rangle = \alpha \overline{\beta}\langle u, v \rangle$ (convenção de Axler, Hoffman & Kunze e Lima). Em $\mathbb{C}^n$: $\langle \mathbf{u}, \mathbf{v} \rangle = \mathbf{v}^* \mathbf{u} = \sum_i u_i \overline{v_i}$. Explicitar contraste com a convenção da física em `cap09`. |
| Normas | $\|v\| = \sqrt{\langle v, v \rangle}$, $\|\mathbf{x}\|_p$, $\|\mathbf{A}\|_2$, $\|\mathbf{A}\|_F$ | Norma espectral induzida $\|\mathbf{A}\|_2 = \sigma_1(\mathbf{A})$; Frobenius $\|\mathbf{A}\|_F = \sqrt{\operatorname{tr}(\mathbf{A}^*\mathbf{A})}$. |
| Traço, determinante, espectro | $\operatorname{tr}(\mathbf{A})$, $\det(\mathbf{A})$, $\sigma(\mathbf{A})$, $\rho(\mathbf{A}) = \max_{\lambda \in \sigma(\mathbf{A})} |\lambda|$ | Polinômio característico: $p_{\mathbf{A}}(\lambda) = \det(\lambda \mathbf{I} - \mathbf{A})$ (mônico; explicar relação de sinal com $\det(\mathbf{A} - \lambda \mathbf{I})$ em `cap14`). Polinômio mínimo: $m_T(\lambda)$. |
| Autoespaço e autoespaço generalizado | $E_\lambda(T) = \ker(T - \lambda I)$, $G_\lambda(T) = \ker((T - \lambda I)^n)$ | Multiplicidade algébrica $m_a(\lambda)$ e geométrica $m_g(\lambda) = \dim E_\lambda(T)$. |
| SVD e pseudoinversa | $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^*$, $\sigma_1 \ge \dots \ge \sigma_r > 0$, $\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^*$ | Valores singulares sempre ordenados de forma decrescente. |
| Número de condição | $\kappa_2(\mathbf{A}) = \|\mathbf{A}\|_2 \|\mathbf{A}^{-1}\|_2 = \sigma_1 / \sigma_n$ | Em `cap21`, discutir também $\kappa_p(\mathbf{A})$ e épsilon de máquina $\varepsilon_{\text{maq}} = 2^{-52} \approx 2{,}22 \times 10^{-16}$. |

---

## 4. Contratos Congelados de Mídia

### 4.1 Capa 3D na Estante

- `books/algebra-linear/assets/cover.jpg`: arte geométrica editorial em alta resolução (`3:4` ou `2:3`), paleta terracota `#6e3220` com acentos em cobre/marfim `#f5cca8` e `#fbf5ee`, sugerindo elipses SVD, planos de projeção ortogonal, eixos de autovetores e grades vetoriais — **zero texto na imagem** (o componente `BookCard3D` sobrepõe título e volume).
- `books/algebra-linear/assets/cover.svg`: emblema vetorial limpo (`viewBox="0 0 240 240"`, usando `currentColor`) como recurso complementar.

### 4.2 Animações Manim (`books/algebra-linear/assets/animations/`)

Todas renderizadas com Manim Community (`1280×720`, 30 fps, palco escuro `#1a1f1d`, **apenas Pango `Text`/`MarkupText`**, zero `MathTex`/`Tex`), codificadas em MP4 H.264 (`libx264`, `yuv420p`, `+faststart`, `crf 21`) + WebM VP9 (`libvpx-vp9`, `crf 32`, `b:v 0`) + pôster PNG (`-poster.png`). Os tempos exatos `steps[].time_s` são sincronizados no *Wave Rollup*.

| ID do Bloco / Arquivo base | Capítulo | Título | Fases (`steps[]`) — rótulos em Unicode limpo (sem KaTeX/ASCII `_`) |
|---|---|---|---|
| `linhas-vs-colunas-2d` | `cap01` | Visão por linhas vs. visão por colunas de Ax = b | 1. Sistema 2×2 e visão por linhas · 2. Interseção única no plano · 3. Visão por colunas: vetores a₁ e a₂ · 4. Combinação linear x₁a₁ + x₂a₂ = b |
| `quatro-subespacos` | `cap03` | Os quatro subespaços fundamentais de uma matriz A | 1. Decomposição ortogonal do domínio ℝⁿ · 2. Núcleo ker(A) colapsado na origem · 3. Bijeção entre espaço-linha e espaço-coluna · 4. Complemento ortogonal ker(Aᵀ) em ℝᵐ |
| `mudanca-de-base` | `cap07` | Mudança de base e semelhança de operadores (P⁻¹AP) | 1. Vetor geométrico e base canônica · 2. Nova base B = (b₁, b₂) e coordenadas · 3. Operador T na base canônica (A) · 4. Comutatividade: P⁻¹AP traduz o mesmo operador |
| `gram-schmidt-householder` | `cap10` | Ortonormalização: Gram–Schmidt e reflexão de Householder | 1. Vetores quase colineares a₁, a₂ · 2. Projeção e subtração em Gram–Schmidt · 3. Base ortonormal (q₁, q₂) e fator R · 4. Reflexão de Householder Hx = ±‖x‖e₁ |
| `autovetores-rotacao-cisalhamento` | `cap13` | Autovetores reais, rotações complexas e cisalhamento defeituoso | 1. Matriz diagonalizável: duas direções invariantes · 2. Ação de A esticando os autoespaços · 3. Rotação em ℝ²: sem autovetores reais · 4. Cisalhamento: apenas uma direção invariante |
| `geometria-svd-3etapas` | `cap19` | Geometria da SVD: círculo unitário em elipse (UΣVᵀ) | 1. Círculo unitário e vetores singulares direitos v₁, v₂ · 2. Etapa 1: rotação ortogonal Vᵀ · 3. Etapa 2: alongamento pelos valores singulares σ₁, σ₂ · 4. Etapa 3: rotação U e semieixos σ₁u₁, σ₂u₂ |

### 4.3 Laboratórios Interativos React (`app/src/widgets/algebra-linear/`)

Todos registrados pelo Coordenador na Fase 2 em `app/src/widgets/registry.ts`, com `paramsSchema` em Zod `.strict()`, paleta Okabe-Ito + variáveis CSS dos 3 temas (Claro/Sépia/Escuro), decimais em PT-BR com vírgula, `flexShrink: 0` em *swatches* SVG, `paintOrder="stroke"` com halo em rótulos sobrepostos a gráficos, e layout responsivo (Desktop `1440px` + Mobile `390px`).

| `widget` ID | Capítulo | `params` congelados (Zod `.strict()`) | Interação Principal |
|---|---|---|---|
| `lu-elimination-lab` | `cap02` | `{ preset?: 'padrao' \| 'pivoteamento' \| 'singular' }` | Passo a passo da eliminação gaussiana 3×3 com alternância de pivoteamento parcial, exibindo $P$, $L$, $U$, multiplicadores $\ell_{ij}$ e resíduo $\|\mathbf{P}\mathbf{A}-\mathbf{L}\mathbf{U}\|_F$. |
| `change-of-basis-lab` | `cap07` | `{ b1?: [number, number], b2?: [number, number], showOperator?: boolean }` | Vetores de base $\mathbf{b}_1, \mathbf{b}_2$ ajustáveis, grade deformada, coordenadas $[\mathbf{v}]_{\mathcal{B}} = \mathbf{P}^{-1}\mathbf{v}$ e matriz semelhante $[\mathbf{T}]_{\mathcal{B}} = \mathbf{P}^{-1}\mathbf{A}\mathbf{P}$ em tempo real. |
| `least-squares-projection-lab` | `cap09` | `{ preset?: 'linear' \| 'ruido' \| 'colinear' }` | Pontos $(t_i, y_i)$ editáveis/ajustáveis, reta de mínimos quadrados, projeção ortogonal $\mathbf{p} = \mathbf{A}\hat{\mathbf{x}}$, vetor resíduo $\mathbf{e}$, verificação $\mathbf{A}^\top\mathbf{e} \approx \mathbf{0}$ e norma $\|\mathbf{e}\|_2$. |
| `qr-stability-lab` | `cap10` | `{ logEpsilon?: number }` | Comparação ao vivo de Gram–Schmidt Clássico (CGS), Modificado (MGS) e Householder QR na matriz de Läuchli ($\varepsilon = 10^{-k}$), exibindo perda de ortogonalidade $\|\mathbf{Q}^\top\mathbf{Q} - \mathbf{I}\|_F$ em escala logarítmica. |
| `determinant-volume-lab` | `cap12` | `{ a11?: number, a12?: number, a21?: number, a22?: number }` | Paralelogramo gerado pelas colunas de $\mathbf{A}_{2\times 2}$ com área orientada ($\det > 0$ azul, $\det < 0$ vermelhão, $\det = 0$ colapso) e botões de operações elementares (troca de linhas, escala, cisalhamento). |
| `quadratic-forms-conics-lab` | `cap17` | `{ a?: number, b?: number, c?: number }` | Matriz simétrica $\begin{pmatrix} a & b \\ b & c \end{pmatrix}$ ajustável, curvas de nível $\mathbf{x}^\top\mathbf{A}\mathbf{x} = k$ (elipses, hipérboles, retas paralelas), eixos principais, autovalores, inércia de Sylvester $(n_+, n_-, n_0)$ e classificação de definitude. |
| `eigen-dynamics-markov-lab` | `cap22` | `{ mode?: 'continuo' \| 'discreto' \| 'markov', preset?: string }` | Plano de fase $e^{\mathbf{A}t}\mathbf{x}_0$, órbitas discretas $\mathbf{A}^k\mathbf{x}_0$, autovalores no plano complexo (círculo unitário / semiplano esquerdo) e distribuição estacionária de Perron–Frobenius para cadeias de Markov 3×3. |

### 4.4 Diagramas Vetoriais (`books/algebra-linear/assets/diagrams/`)

Todos em SVG autônomo (`svg_asset`, `viewBox` explícito, texto nítido, alto contraste nos 3 temas via variáveis CSS ou cartão temático limpo):

1. `cap00`: `mapa-livro.svg` — Mapa DAG das 6 Partes e 24 capítulos.
2. `cap03`: `quatro-subespacos-strang.svg` — Diagrama clássico dos 4 subespaços fundamentais de $\mathbf{A} \in \mathbb{R}^{m \times n}$ com dimensões $r$, $n-r$, $m-r$ e ângulos retos explícitos.
3. `cap06`: `teorema-nucleo-imagem.svg` — Decomposição $V \xrightarrow{T} W$ evidenciando $\ker(T)$, complemento $U \cong \operatorname{Im}(T)$ e $\dim V = \dim\ker(T) + \dim\operatorname{Im}(T)$.
4. `cap07`: `diagrama-comutativo-base.svg` — Diagrama comutativo entre $(V, T)$ e $(\mathbb{F}^n, [\mathbf{T}]_{\mathcal{B}})$ via isomorfismos de coordenadas e matriz de mudança de base $\mathbf{P}$.
5. `cap11`: `riesz-adjunto.svg` — Isomorfismo antilinear de Riesz $V \xrightarrow{\sim} V^*$ e definição geométrica do operador adjunto $\langle Tv, w \rangle_W = \langle v, T^* w \rangle_V$.
6. `cap16`: `hierarquia-operadores.svg` — Hierarquia inclusiva de classes de operadores sobre $\mathbb{C}$ (Autoadjuntos, Anti-autoadjuntos, Unitários $\subset$ Normais $\subset$ Diagonalizáveis $\subset$ $\mathcal{L}(V)$) e espectros correspondentes no plano complexo.
7. `cap18`: `blocos-jordan.svg` — Cadeia de autovetores generalizados $v_k \xrightarrow{T-\lambda I} \dots \xrightarrow{T-\lambda I} v_1 \to 0$ e estrutura matricial de um bloco de Jordan $J_k(\lambda)$.
8. `cap20`: `cinco-fatoracoes.svg` — Painel unificado das cinco grandes fatorações matriciais ($PA=LU$, $A=QR$, $A=Q\Lambda Q^\top$, $A=U T U^*$ / $P\Lambda P^{-1}$, $A=U\Sigma V^*$) comparando domínio, formato e aplicações.

---

## 5. Política de Verificação Computacional e Qualidade

- **Ambiente verificado:** Python `3.9.6` + NumPy `2.0.2` (compatibilidade estrita: **proibido** usar sintaxe `X | Y` de Python 3.10+ ou `pytest`).
- **Escopo da verificação:** todos os capítulos `cap01`–`cap23`, além de `apendice-b` e `apendice-c`, possuem scripts persistentes em `books/algebra-linear/verification/` verificando 100% dos exemplos numéricos, tabelas, *checkpoints* quantitativos, exercícios resolvidos e blocos `codewalk` com `executable: true`.
- **Gate de Publicação ([`book-reviewer/SKILL.md`](../../.agents/skills/book-reviewer/SKILL.md) — perfil `academico`):**
  - Pesos da Banca Tripla: Correção Técnica `25%`, Rigor Formal `20%`, Didática & Pedagogia `20%`, Visual & UX `15%`, Língua & Estilo PT-BR `10%`, Cobertura & Progressão `10%`.
  - Meta mínima: Nota Ponderada $\ge 9{,}00/10$, `0` erros e `0` avisos em `validate-book`, `100%` de aprovação em `verify-book`, `0` Críticos e `0` Importantes abertos após Fase 4.
