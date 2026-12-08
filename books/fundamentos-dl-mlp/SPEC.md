# SPEC — Fundamentos Matemáticos do Aprendizado Profundo (`fundamentos-dl-mlp`)

- **Slug (`slug`):** `fundamentos-dl-mlp`
- **Volume na Estante (`volume`):** `"01"`
- **Título (`title`):** Fundamentos Matemáticos do Aprendizado Profundo
- **Subtítulo (`subtitle`):** Base Matemática Completa, Teoria, Geometria, Dinâmica e Otimização de Perceptrons Multicamadas
- **Descrição curta — Estante (`description`):** Uma formação matemática rigorosa, gradual e interativa para Inteligência Artificial — começando do fundamento em Álgebra Linear, Cálculo Multivariável e Probabilidade (com animações Manim e laboratórios interativos) até a teoria profunda de Perceptrons Multicamadas (MLPs), otimização não convexa e *Neural Tangent Kernel* (NTK).
- **Domínio / Área (`domain`):** Inteligência Artificial
- **Tags (`tags`):** `["Deep Learning", "MLP", "Matemática para IA", "Álgebra Linear", "Cálculo Matricial", "Otimização", "Teoria do Aprendizado"]`
- **Perfil de Tom e Densidade (`profile`):** `academico` *(ver [`chapter-author/SKILL.md`](../../.agents/skills/chapter-author/SKILL.md))*
- **Exceções pontuais de perfil (`profile_override`, opcional):** Nenhuma (todos os capítulos em `academico`, com progressão *Concept Image $\to$ Definition* desde os fundamentos nas Partes I–III para quem precisa relembrar ou aprender do zero).
- **Idioma (`language`):** Português Brasileiro (`pt-BR`, Novo Acordo Ortográfico)
- **Status (`status`):** `publicado`
- **Versão alvo (`version`):** `"2.0"` *(publicada em `2026-12-02` com nota consolidada `9,89/10`)*
- **Data de aprovação (Fase 0 — v2.0):** `2026-12-02`

---

## 1. Público-Alvo, Pré-Requisitos e Promessa do Livro

### Para quem é este livro
Estudantes de graduação, mestrado, doutorado e profissionais com formação técnica que já tiveram contato com matemática universitária há algum tempo — ou desejam construir do zero a base matemática real exigida em Inteligência Artificial (IA) — e buscam dominar *Deep Learning* em nível acadêmico por meio de Perceptrons Multicamadas (*Multilayer Perceptrons*, MLPs), compreendendo provas, geometria, dinâmica de gradientes, otimização e generalização sem lacunas.

### Pré-requisitos explícitos (`prerequisites` — únicas coisas que o livro pode pressupor)
- Fluência básica em Python (funções, classes, laços e manipulação elementar de *arrays* em NumPy).
- Matemática escolar básica (funções elementares, polinômios, exponenciais, logaritmos e trigonometria básica). *Toda a base universitária de Álgebra Linear, Cálculo Multivariável/Matricial, Otimização Local, Probabilidade, Inferência Estatística e Teoria da Informação é ensinada gradualmente do início ao nível de pós-graduação nas Partes I, II e III.*

### Promessa central (o que o leitor será capaz de fazer ao terminar)
1. **Dominar desde a base até o nível de pesquisa a matemática central da IA:** operar espaços vetoriais, projeções, transformações lineares, posto, determinante, Teorema Espectral, SVD e pseudoinversa; derivar gradientes, Jacobianas, Hessianas, expansões de Taylor e condições de convexidade/$L$-suavidade/PL; e conectar distribuições, covariância, MLE/MAP, entropia e divergência KL diretamente às funções de perda.
2. **Demonstrar e analisar as propriedades teóricas de MLPs:** explicar geometricamente o dobramento do espaço por unidades lineares retificadas (ReLU), demonstrar aproximação universal e separação exponencial profundidade–largura, derivar regras de inicialização e normalização e analisar estabilidade espectral de otimizadores não convexos.
3. **Implementar, diagnosticar e avançar para qualquer subárea moderna da IA:** construir o motor `micro_mlp` do zero em NumPy, analisar fenômenos modernos de generalização (*double descent*, viés implícito, *Neural Tangent Kernel* — NTK) e transitar com base teórica sólida para CNNs, *Transformers* e modelos generativos.

---

## 2. Escopo, Fronteiras e Voz Editorial

### O que ENTRA em profundidade (Revisão Major `2.0`)
- **Parte I — Álgebra Linear para Inteligência Artificial (`cap01`–`cap03`, novo bloco de 3 capítulos):** vetores, combinações lineares, independência, base, dimensão, produto interno, Cauchy–Schwarz, projeção ortogonal e normas $\ell_p$; matrizes como transformações lineares, espaço-coluna, espaço-nulo, posto–nulidade, determinante como volume, matrizes ortogonais, normas matriciais e produto interno de Frobenius; autovalores/autovetores, matrizes positivas definidas, Teorema Espectral, SVD, condicionamento $\kappa(\mathbf{A})$, pseudoinversa de Moore–Penrose $\mathbf{A}^+$ e Teorema de Eckart–Young–Mirsky.
- **Parte II — Cálculo Multivariável, Matricial e Otimização Local (`cap04`–`cap06`, novo bloco de 3 capítulos):** derivada em 1D como aproximação linear, derivadas parciais, derivada direcional, vetor gradiente, curvas de nível e regra da cadeia; matriz Jacobiana (*layout* numerador), regra da cadeia matricial, método do diferencial/traço para gradientes em relação a vetores e matrizes ($\nabla_{\mathbf{W}}\mathcal{L}$), e verificação numérica por diferenças finitas; matriz Hessiana, expansão de Taylor de 2.ª ordem, classificação de pontos críticos, convexidade (1.ª e 2.ª ordem), $L$-suavidade (Lema da Descida) e condição de Polyak–Łojasiewicz (PL).
- **Parte III — Probabilidade, Inferência Estatística e Teoria da Informação (`cap07`–`cap09`, novo bloco de 3 capítulos):** espaços de probabilidade, variáveis aleatórias discretas e contínuas (Bernoulli, Categórica, Uniforme, Gaussiana), esperança, variância, probabilidade condicional, independência e Teorema de Bayes; vetores aleatórios, matriz de covariância ($\boldsymbol{\Sigma} \succeq 0$), lei de transformação afim $\operatorname{Cov}(\mathbf{A}\mathbf{x}) = \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top$, Lei dos Grandes Números, desigualdades de Markov, Chebyshev e Jensen, MLE e MAP ($\to$ penalização $L_2$); autoinformação, entropia de Shannon, entropia cruzada, divergência KL, Desigualdade de Gibbs, informação mútua e assimetria *mean-seeking* vs. *mode-seeking*.
- **Partes IV a VIII — Teoria e Engenharia de *Deep Learning* via MLPs (`cap10`–`cap23`, preservando e renumerando os 14 capítulos validados da `v1.0`):** formulação estatística e geometria ReLU (`cap10`–`cap12`); expressividade e aproximação (`cap13`–`cap14`); diferenciação automática, inicialização, normalização e conexões residuais (`cap15`–`cap17`); otimização não convexa (`cap18`–`cap20`); regularização, generalização superparametrizada (*double descent*, NTK) e fronteira moderna da IA (`cap21`–`cap23`).

### O que FICA FORA (inalterado em relação à `v1.0`)
- Implementação completa e treinamento em larga escala de CNNs, RNNs, *Transformers* e modelos de difusão (tratados como ponte estrutural de vieses indutivos no `cap23`).
- Engenharia de sistemas distribuídos, paralelismo de tensores/pipeline, quantização e *kernels* CUDA.
- Teoria da medida abstrata e processos empíricos em espaços de Banach.
- Tutorial introdutório de Python ou de *frameworks* de alto nível (PyTorch/JAX).

### Fio condutor, voz editorial e convenções narrativas
Mantidos integralmente os contratos aprovados da `v1.0`:
- Motor minimalista `micro_mlp` em NumPy puro + três problemas sintéticos canônicos ($y = \sin(2\pi x) + \varepsilon$, XOR/espirais em $\mathbb{R}^2$, formas quadráticas mal condicionadas $\kappa(\mathbf{H}) \gg 1$).
- 1.ª pessoa do plural inclusiva na exposição; imperativo claro em *checkpoints* e exercícios; tom acadêmico acolhedor, sem saltos, com ensino gradual desde os fundamentos nas Partes I–III.
- Analogias aprovadas (com limites explícitos) e analogias proibidas preservadas da `v1.0`.

---

## 3. Identidade Visual na Estante (`book.yaml` + `assets/cover.svg`)

Inalterada em relação à `v1.0` (já validada visualmente em Claro/Sépia/Escuro com contraste $\ge 7{,}14:1$):
- **`cover_bg`:** `#1b365d` · **`cover_ink`:** `#f2f5fa` · **`cover_accent`:** `#a8c9f8`
- **`accent_light`:** `#1b365d` · **`accent_dark`:** `#8eb7f2` · **`cover_svg`:** `"assets/cover.svg"`

---

## 4. Arquitetura em 8 Partes, 24 Capítulos Atômicos e DAG (`v2.0`)

> **Regra anti-inversão:** Nenhum capítulo depende de conceito introduzido em capítulo posterior (`dep < cap`).

### Parte I (`parte-1`) — Álgebra Linear para Inteligência Artificial

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap00` | O mapa da jornada: matemática e *Deep Learning* via MLPs | 10 min | `—` | — | Mapa das 8 Partes (`mapa-livro.svg` v2), papel da base matemática + MLP, convenções e 2 exercícios `guiding`. |
| `cap01` | Vetores, espaços vetoriais, produto interno e normas | 13 min | `—` | `cap00` | Combinações lineares, independência, base, dimensão, produto interno, Cauchy–Schwarz, projeção ortogonal e normas $\ell_1, \ell_2, \ell_\infty$. |
| `cap02` | Matrizes como transformações lineares, posto e determinante | 14 min | `—` | `cap01` | Multiplicação matriz–vetor/matriz como composição geométrica, espaço-coluna/nulo, posto–nulidade, determinante como volume, matrizes ortogonais, normas matriciais e produto interno de Frobenius + animação Manim + lab interativo. |
| `cap03` | Autovalores, Teorema Espectral, SVD e aproximação de posto baixo | 14 min | `—` | `cap02` | Autovetores, matrizes positivas definidas, Teorema Espectral, SVD, condicionamento $\kappa(\mathbf{A})$, pseudoinversa $\mathbf{A}^+$ e Teorema de Eckart–Young–Mirsky + lab `svd-geometry-lab`. |

### Parte II (`parte-2`) — Cálculo Multivariável, Matricial e Otimização Local

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap04` | Derivadas, derivadas parciais, gradiente e regra da cadeia | 13 min | `—` | `cap01` | Derivada 1D como aproximação linear, derivadas parciais, derivada direcional, vetor gradiente e ortogonalidade às curvas de nível, regra da cadeia escalar e multivariada + animação Manim. |
| `cap05` | Cálculo matricial: matriz Jacobiana, diferenciais e gradientes | 13 min | `—` | `cap02`, `cap04` | Jacobiana (*layout* numerador), regra da cadeia matricial (Mermaid), derivadas de formas quadráticas e de perdas em relação a matrizes ($\nabla_{\mathbf{W}}\mathcal{L}$) e verificação por diferenças finitas. |
| `cap06` | Hessiana, expansão de Taylor, convexidade, $L$-suavidade e PL | 14 min | `—` | `cap03`, `cap05` | Derivadas de 2.ª ordem, Hessiana simétrica, Taylor 2.ª ordem, classificação de pontos críticos, convexidade, Lema da Descida ($L$-suavidade) e convergência linear sob Polyak–Łojasiewicz (PL) + lab interativo. |

### Parte III (`parte-3`) — Probabilidade, Inferência Estatística e Teoria da Informação

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap07` | Probabilidade fundamental: variáveis aleatórias, esperança e Bayes | 13 min | `—` | `cap04` | Espaços de probabilidade, distribuições Bernoulli, Categórica, Uniforme e Gaussiana, esperança, variância, probabilidade condicional, independência e Teorema de Bayes. |
| `cap08` | Vetores aleatórios, covariância, desigualdades e inferência (MLE e MAP) | 14 min | `—` | `cap03`, `cap06`, `cap07` | Covariância matricial ($\boldsymbol{\Sigma} \succeq 0$), transformação afim $\operatorname{Cov}(\mathbf{A}\mathbf{x}) = \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top$, Lei dos Grandes Números, Markov/Chebyshev/Jensen, MLE e MAP ($\to L_2$) + animação Manim. |
| `cap09` | Teoria da informação: entropia, entropia cruzada e divergência KL | 13 min | `—` | `cap08` | Autoinformação, entropia $H(P)$, entropia cruzada $H(P, Q)$, divergência KL, Desigualdade de Gibbs, informação mútua e assimetria *mean-seeking* vs. *mode-seeking* + lab `kl-divergence-lab`. |

### Partes IV a VIII — *Deep Learning* & MLPs (Migração da `v1.0` com links atualizados)

| Parte | ID v2.0 | Origem v1.0 | Título | Depende de |
|---|---|---|---|---|
| **Parte IV (`parte-4`)** — Formulação Estatística, Modelos Lineares e Geometria dos MLPs | `cap10` | `cap04` | Risco estatístico, funções de perda e decomposição viés–variância | `cap09` |
| | `cap11` | `cap05` | Limites dos modelos lineares e anatomia formal do MLP | `cap10` |
| | `cap12` | `cap06` | Geometria dos MLPs ReLU: hiperplanos, dobramento e regiões lineares | `cap03`, `cap11` |
| **Parte V (`parte-5`)** — Expressividade e Teoria da Aproximação | `cap13` | `cap07` | Teorema da Aproximação Universal: construção e limites | `cap06`, `cap12` |
| | `cap14` | `cap08` | Profundidade vs. largura: separação exponencial e composicionalidade | `cap12`, `cap13` |
| **Parte VI (`parte-6`)** — Diferenciação Automática, Retropropagação e Dinâmica de Sinais | `cap15` | `cap09` | Grafos computacionais, VJPs/JVPs e retropropagação matricial | `cap05`, `cap11` |
| | `cap16` | `cap10` | Dinâmica de gradientes e teoria da inicialização (Glorot e He) | `cap08`, `cap15` |
| | `cap17` | `cap11` | Normalização e conexões residuais em MLPs profundos | `cap03`, `cap16` |
| **Parte VII (`parte-7`)** — Otimização Não Convexa em Alta Dimensão | `cap18` | `cap12` | Paisagens não convexas, pontos de sela e gradiente descendente | `cap06`, `cap15` |
| | `cap19` | `cap13` | Gradiente descendente estocástico (SGD) e métodos de momento | `cap08`, `cap18` |
| | `cap20` | `cap14` | Otimizadores adaptativos (AdaGrad, RMSProp, Adam, AdamW) e *schedules* | `cap19` |
| **Parte VIII (`parte-8`)** — Regularização, Generalização Moderna e Fronteira da IA | `cap21` | `cap15` | Regularização explícita e viés implícito da otimização | `cap10`, `cap19`, `cap20` |
| | `cap22` | `cap16` | Generalização em redes superparametrizadas: *double descent* e NTK | `cap10`, `cap16`, `cap21` |
| | `cap23` | `cap17` | O MLP na fronteira moderna da IA: de SwiGLU a vieses indutivos | `cap14`, `cap17`, `cap22` |

### Apêndices (`appendices[]` em `book.yaml`)
- `apendice-a`: Notação Unificada, Convenções Matriciais e *Shapes* (atualizado para referenciar `cap01`–`cap23`).
- `apendice-b`: Glossário Técnico Bilíngue (PT-BR / EN), Siglas e Bibliografia Completa (atualizado com 1.ª ocorrência nos 24 capítulos).
- `apendice-c`: Implementação de Referência: Mini-Motor de MLP em NumPy (links atualizados para Partes IV–VII).

---

## 5. Convenções Terminológicas, de Unidades e Técnicas

Mantidas integralmente da `v1.0` (`python3` 3.9.6 + NumPy 2.0.2 em `books/fundamentos-dl-mlp/verification/`, sem *union types* `X | Y`, prefixo de IDs `capXX-...`, vírgula decimal PT-BR).
- **Novo ambiente de mídia verificado na Fase 0 (`v2.0`):** Manim Community `v0.22.1` (`/Users/standard/.local/bin/manim`) + `ffmpeg` com `libx264` (MP4 H.264) e `libvpx-vp9` (WebM VP9). Como não há `pdflatex` instalado no ambiente, todos os textos matemáticos em cenas Manim usam `Text`/`MarkupText` (Pango com `DM Sans`/`IBM Plex Mono` e Unicode matemático limpo) sobre palco editorial `#1a1f1d`.

---

## 6. Contratos Congelados de Mídia Viva (`v2.0`: 10 Diagramas + 9 Labs Interativos + 3 Animações Manim)

### 6.1 Diagramas (`diagram`)
Mantidos os 10 diagramas já aprovados da `v1.0`, com **atualização de `assets/diagrams/mapa-livro.svg`** (8 Partes: `cap00`–`cap23`) e remapeamento dos capítulos:
- `cap00-diag-mapa-livro` (`assets/diagrams/mapa-livro.svg`, atualizado para 8 Partes)
- `cap05-diag-cadeia-jacobianos` (`mermaid`, migrado do antigo `cap02`)
- `cap10-diag-vies-variancia` (`assets/diagrams/vies-variancia.svg`)
- `cap11-diag-mlp-arquitetura` (`assets/diagrams/mlp-arquitetura.svg`)
- `cap14-diag-sawtooth-depth` (`assets/diagrams/sawtooth-depth.svg`)
- `cap15-diag-grafo-vjp` (`assets/diagrams/grafo-computacional-vjp.svg`)
- `cap17-diag-residual-prenorm` (`assets/diagrams/bloco-residual-prenorm.svg`)
- `cap18-diag-ponto-sela` (`assets/diagrams/ponto-de-sela.svg`)
- `cap21-diag-vies-implicito` (`assets/diagrams/vies-implicito-margem.svg`)
- `cap23-diag-mlp-fronteira` (`assets/diagrams/mlp-no-transformer.svg`)

### 6.2 Laboratórios Interativos React (`interactive_lab` — 9 *widgets* totais: 7 existentes + 2 novos)

| ID do Bloco | Capítulo | `widget` (Registry ID) | Contrato de `props` (Zod `.strict()`) | Estado / Controles |
|---|---|---|---|---|
| `cap02-lab-transformacao-posto` | `cap02` | **`linear-transform-lab`** *(NOVO)* | `{ a11: number, a12: number, a21: number, a22: number, x1: number, x2: number }` | 4 *sliders* para as colunas de $\mathbf{A}$, 2 *sliders* para $\mathbf{x}$, presets (Identidade, Cisalhamento, Projeção Posto 1, Rotação $90^\circ$); mostra grade deformada, colunas $\mathbf{a}_1, \mathbf{a}_2$, paralelogramo de área $|\det(\mathbf{A})|$, vetor $\mathbf{A}\mathbf{x}$, posto e espaço-nulo quando $\det \approx 0$. |
| `cap03-lab-svd-geometria` | `cap03` | `svd-geometry-lab` *(existente)* | `{ a11, a12, a21, a22 }` | Mantido (migrado do antigo `cap01`). |
| `cap06-lab-taylor-hessiana` | `cap06` | **`taylor-hessian-lab`** *(NOVO)* | `{ surface: "bowl" \| "saddle" \| "nonconvex", x0: number, y0: number, showQuadratic: boolean }` | Seletor de função 2D (poço convexo, sela ou não convexa suave), *sliders* do ponto de expansão $(x_0, y_0)$ e *toggle* do paraboloide de Taylor 2.ª ordem; exibe curvas de nível de $f$ vs. aproximação quadrática local $q_2$, autovalores $\lambda_1, \lambda_2$ da Hessiana, classificação automática (mínimo/máximo/sela) e verificação do Lema da Descida. |
| `cap09-lab-divergencia-kl` | `cap09` | `kl-divergence-lab` *(existente)* | `{ p, q }` | Mantido (migrado do antigo `cap03`). |
| `cap12-lab-dobramento-relu` | `cap12` | `relu-folding-lab` *(existente)* | `{ hiddenWidth, depth, seed }` | Mantido (migrado do antigo `cap06`). |
| `cap13-lab-aprox-universal` | `cap13` | `universal-approx-lab` *(existente)* | `{ target, neurons }` | Mantido (migrado do antigo `cap07`). |
| `cap16-lab-variancia-init` | `cap16` | `init-variance-lab` *(existente)* | `{ initScheme, activation, depth, sigmaScale, residual }` | Mantido (migrado do antigo `cap10`). |
| `cap20-lab-otimizadores-2d` | `cap20` | `optimizer-contour-lab` *(existente)* | `{ surface, kappa, lr, steps }` | Mantido (migrado do antigo `cap14`). |
| `cap22-lab-double-descent` | `cap22` | `double-descent-lab` *(existente)* | `{ nSamples, noiseStd, ridgeLambda }` | Mantido (migrado do antigo `cap16`). |

### 6.3 Animações Manim (`animation`, `engine: "manim_video"` — 3 NOVAS animações nas Partes I–III)

Todas renderizadas via Manim Community `v0.22.1` + `ffmpeg` sobre **palco editorial escuro `#1a1f1d`**, proporção **16:9**, resolução **720p (`1280×720`)**, dupla codificação **MP4 H.264 + WebM VP9**, pôster estático **PNG obrigatório**, respeitando `prefers-reduced-motion` e com **`steps[].time_s` confirmados no *Wave Rollup***:

| ID do Bloco | Capítulo | `src` (+ `.webm`) | `poster` | Transformação visual + 3 marcos (`steps`) |
|---|---|---|---|---|
| `cap02-anim-transformacao-linear` | `cap02` | `assets/animations/transformacao-linear-2d.mp4` | `assets/animations/transformacao-linear-2d-poster.png` | Grade de $\mathbb{R}^2$ + base $(\mathbf{e}_1, \mathbf{e}_2)$ + quadrado unitário $\to$ transformação contínua $\mathbf{A}\mathbf{x}$ com área $|\det(\mathbf{A})|$ $\to$ degeneração contínua para posto 1 ($\det = 0$), esmagando o plano sobre uma reta e destacando o espaço-nulo $\ker(\mathbf{A})$. Marcos congelados/confirmados no render (`t0 = 0.0`, `t1`, `t2`). |
| `cap04-anim-gradiente-curvas` | `cap04` | `assets/animations/gradiente-curvas-nivel.mp4` | `assets/animations/gradiente-curvas-nivel-poster.png` | Curvas de nível de $f(x, y)$ com ponto $\mathbf{x}_0$ e vetor unitário $\mathbf{u}$ girando $360^\circ$ enquanto um medidor ao vivo exibe $D_{\mathbf{u}} f = \nabla f^\top \mathbf{u}$ (máximo quando $\mathbf{u} \parallel \nabla f$, zero quando tangente à curva de nível), seguido do passo de descida $-\eta\nabla f$. Marcos confirmados no render (`t0 = 0.0`, `t1`, `t2`). |
| `cap08-anim-covariancia-afim` | `cap08` | `assets/animations/covariancia-transformacao-afim.mp4` | `assets/animations/covariancia-transformacao-afim-poster.png` | Nuvem de pontos $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$ com círculos $1\sigma, 2\sigma$ $\to$ estiramento e rotação contínuos $\mathbf{A}\mathbf{x}$ formando elipses de covariância $\boldsymbol{\Sigma} = \mathbf{A}\mathbf{A}^\top$ com eixos principais $\to$ translação $+\mathbf{b}$ para a média $\boldsymbol{\mu}$. Marcos confirmados no render (`t0 = 0.0`, `t1`, `t2`). |

---

## 7. Plano de Ondas Paralelas (`v2.0`)

| Onda | Papel / Subagente | Arquivos disjuntos atribuídos | Observação |
|---|---|---|---|
| **Onda 0 (Prep)** | Coordenador | Aprovação humana do `SPEC.md` v2.0; migração mecânica e limpa de `cap04`–`cap17` $\to$ `cap10`–`cap23` (e `verification/cap10_verify.py`–`cap23_verify.py`) atualizando números, prefixos de IDs e links cruzados + atualização de `book.yaml` (`status: em_producao`, `version: "2.0"`) e `CATALOG.md`. | Garante zero regressão nos 14 capítulos já aprovados com `9,82/10`. |
| **Onda 1 (Mídia v2.0 + Parte I)** | Construtor de Mídia Manim + Construtor de Mídia Labs/SVG + Escritor M1 (`cap00`, `cap01`) + Escritor M2 (`cap02`, `cap03`) | 3 animações Manim (`.mp4`, `.webm`, `-poster.png` com `steps[].time_s` exatos); `mapa-livro.svg` (8 Partes) + 2 *widgets* (`linear-transform-lab`, `taylor-hessian-lab`); novos capítulos `cap00`–`cap03` + `verification/cap01_verify.py`–`cap03_verify.py`. | *Wave Rollup* v2-1 confirma `steps[].time_s` exatos dos vídeos Manim e registra novos IDs da Parte I. |
| **Onda 2 (Partes II e III + Apêndices)** | Escritor M3 (`cap04`, `cap05`, `cap06`) + Escritor M4 (`cap07`, `cap08`, `cap09`) + Escritor Apêndices (`apendice-a`, `apendice-b`, `apendice-c`) | Novos capítulos `cap04`–`cap09` + `verification/cap04_verify.py`–`cap09_verify.py`; atualização completa dos 3 apêndices para a numeração de 24 capítulos. | *Wave Rollup* v2-2 conecta os 2 novos *widgets* em `registry.ts`, sincroniza `steps[].time_s` em `cap02`, `cap04` e `cap08` e dispara Fase 2. |
| **Fases 2–4** | Coordenador + Banca Tripla (Especialista + Estudante + Auditor Visual & UX) | Gate Técnico (`validate-book` 0 erros/avisos, `verify-book` 100%, `build` + `test`) + auditoria completa da Banca Tripla sobre os 9 novos capítulos, 2 novos *labs*, 3 animações Manim (renderizadas no Chrome real!), `mapa-livro.svg` e consistência da migração `cap10`–`cap23` $\to$ `status: publicado`, `version: "2.0"`. | Liberação somente com Quality Gate $\ge 9{,}00$, `0` Críticos e `0` Importantes abertos. |

---

## 8. Bibliografia Verificada (`references.yaml`)

Mantidas integralmente as **41 fontes primárias verificadas** da `v1.0` em `books/fundamentos-dl-mlp/references.yaml` (já cobrindo álgebra linear, cálculo matricial, otimização convexa, probabilidade e teoria da informação via `deisenroth2020mml`, `boyd2004convex`, `cover2006info`, `goodfellow2016dl`, `bishop2024dl`, `prince2023udl`), podendo incorporar referências clássicas adicionais (ex.: Strang, Axler ou Sheldon Ross) caso solicitadas durante o *Wave Rollup* após verificação em fonte primária.

---

## 9. Checklist de Aprovação Humana (Fase 0 — Revisão Major `v2.0`)

- [x] Expansão da Base Matemática para **3 Partes / 9 capítulos atômicos (`cap01`–`cap09`)** e renumeração limpa dos 14 capítulos de DL/MLPs (`cap10`–`cap23`) aprovadas.
- [x] **2 novos laboratórios interativos React** (`linear-transform-lab` no `cap02` e `taylor-hessian-lab` no `cap06`, totalizando 9 *labs*) aprovados.
- [x] **3 animações Manim (`manim_video`)** nas Partes I–III (`transformacao-linear-2d`, `gradiente-curvas-nivel`, `covariancia-transformacao-afim`, 720p 16:9 sobre `#1a1f1d`, MP4 + WebM + pôster PNG + `steps` clicáveis) aprovadas.
- [x] **Aprovação explícita do usuário registrada para disparar a Fase 1 da `v2.0` (`2026-12-02`).**
