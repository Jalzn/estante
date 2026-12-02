# SPEC — Fundamentos Matemáticos do Aprendizado Profundo (`fundamentos-dl-mlp`)

- **Slug (`slug`):** `fundamentos-dl-mlp`
- **Volume na Estante (`volume`):** `"01"`
- **Título (`title`):** Fundamentos Matemáticos do Aprendizado Profundo
- **Subtítulo (`subtitle`):** Teoria, Geometria, Dinâmica e Otimização de Perceptrons Multicamadas
- **Descrição curta — Estante (`description`):** Uma base matemática rigorosa e interativa de *Deep Learning* construída por meio de Perceptrons Multicamadas (MLPs) — da revisão de álgebra linear, cálculo matricial e teoria da informação até aproximação universal, diferenciação automática, otimização não convexa e *Neural Tangent Kernel* (NTK).
- **Domínio / Área (`domain`):** Inteligência Artificial
- **Tags (`tags`):** `["Deep Learning", "MLP", "Matemática para IA", "Otimização", "Teoria do Aprendizado"]`
- **Perfil de Tom e Densidade (`profile`):** `academico` *(ver `STYLE_GUIDE.md`)*
- **Exceções pontuais de perfil (`profile_override`, opcional):** Nenhuma (todos os capítulos em `academico`, com rigor formal completo precedido de intuição geométrica e exemplos concretos).
- **Idioma (`language`):** Português Brasileiro (`pt-BR`, Novo Acordo Ortográfico)
- **Status (`status`):** `publicado`
- **Versão inicial (`version`):** `"1.0"`
- **Data de aprovação (Fase 0):** `2026-12-01`

---

## 1. Público-Alvo, Pré-Requisitos e Promessa do Livro

### Para quem é este livro
Estudantes de graduação avançada, mestrado, doutorado e profissionais com formação quantitativa que já tiveram contato anterior com matemática universitária e programação, desejam refrescar e aprofundar o ferramental matemático essencial para Inteligência Artificial (IA) e buscam construir uma base teórica sólida sobre *Deep Learning* — entendendo *por que* redes neurais funcionam, falham, convergem e generalizam, em vez de tratá-las como caixas-pretas.

### Pré-requisitos explícitos (`prerequisites` — únicas coisas que o livro pode pressupor)
- Fluência básica em Python (funções, classes, laços e manipulação elementar de *arrays* em NumPy).
- Familiaridade prévia — mesmo que enferrujada — com cálculo diferencial de uma variável, álgebra matricial básica e probabilidade elementar *(todo o ferramental de álgebra linear avançada, cálculo matricial, otimização local, inferência estatística e teoria da informação necessário ao livro é revisado e aprofundado na Parte I antes de ser utilizado).*

### Promessa central (o que o leitor será capaz de fazer ao terminar)
1. **Manipular com segurança a matemática central da IA moderna:** operar decomposições espectrais e Decomposição em Valores Singulares (*Singular Value Decomposition*, SVD), derivar gradientes matriciais e produtos vetor–Jacobiano (*Vector–Jacobian Products*, VJPs), e relacionar funções de perda diretamente à Máxima Verossimilhança (*Maximum Likelihood Estimation*, MLE) e à divergência de Kullback–Leibler (KL).
2. **Demonstrar e analisar as propriedades teóricas de Perceptrons Multicamadas (*Multilayer Perceptrons*, MLPs):** explicar geometricamente o dobramento do espaço por unidades lineares retificadas (*Rectified Linear Units*, ReLU), demonstrar construções de aproximação universal e separação profundidade–largura, derivar regras de inicialização e normalização e analisar estabilidade de otimizadores não convexos.
3. **Implementar, diagnosticar e conectar teoria à pesquisa atual:** construir um motor minimalista de diferenciação automática e MLP do zero em NumPy, diagnosticar fenômenos de treinamento e generalização (*double descent*, viés implícito, *Neural Tangent Kernel* — NTK) e transitar com base matemática sólida para arquiteturas especializadas como Redes Neurais Convolucionais (*Convolutional Neural Networks*, CNNs), *Transformers* e modelos generativos.

---

## 2. Escopo, Fronteiras e Voz Editorial

### O que ENTRA em profundidade
- **Base matemática direcionada à IA (Parte I):** normas vetoriais e matriciais, decomposição espectral, SVD, número de condicionamento, aproximação de posto baixo; cálculo matricial (gradiente, Jacobiana, Hessiana, Taylor de 2.ª ordem, convexidade, $L$-suavidade e condição de Polyak–Łojasiewicz); probabilidade multivariada, desigualdades de concentração (Markov, Chebyshev, Jensen), MLE, Máximo *a Posteriori* (MAP), entropia de Shannon, entropia cruzada e divergência KL.
- **Formulação estatística e geometria de MLPs (Parte II):** risco populacional vs. empírico, decomposição viés–variância, limitações lineares (XOR), anatomia formal de MLPs, funções de ativação (sigmoide, $\tanh$, ReLU, *Gaussian Error Linear Unit* — GELU, *Sigmoid Linear Unit* — SiLU) e geometria de hiperplanos e regiões lineares.
- **Expressividade e teoria da aproximação (Parte III):** Teorema da Aproximação Universal (Cybenko, Hornik, Leshno), construções explícitas em 1D, maldição da dimensionalidade na largura e separação exponencial profundidade vs. largura (composição dente-de-serra / Telgarsky e contagem de regiões / Montúfar).
- **Diferenciação automática e dinâmica de sinais (Parte IV):** grafos computacionais, modos direto (JVP) e reverso (VJP), retropropagação (*backpropagation*) matricial em minilote, explosão/desvanecimento de gradientes, teoria da inicialização (Glorot/Xavier e Kaiming/He), isometria dinâmica, normalizações (*BatchNorm*, *LayerNorm*, *RMSNorm*) e conexões residuais pré-norma.
- **Otimização não convexa em alta dimensão (Parte V):** análise espectral do gradiente descendente em quadráticas, taxa crítica $\eta < 2/L$, proliferação de pontos de sela em alta dimensão, Gradiente Descendente Estocástico (*Stochastic Gradient Descent*, SGD), ruído anisotrópico de minilote, momento de Polyak e Nesterov, métodos adaptativos (AdaGrad, RMSProp, Adam), desacoplamento de decaimento de pesos (*weight decay*, AdamW) e agendadores (*warmup* + cosseno).
- **Regularização, generalização moderna e ponte arquitetural (Parte VI):** regularização $L_2$, *dropout*, parada antecipada (*early stopping*), *label smoothing*, viés implícito do GD para margem máxima, memorização de rótulos aleatórios, *double descent*, derivação do NTK no limite de largura infinita, contraste *lazy training* vs. *feature learning*, e o papel dos MLPs no *Deep Learning* moderno (subcamadas *Feed-Forward Network* — FFN — e SwiGLU em *Transformers*, MLP-Mixer, *Sinusoidal Representation Networks* — SIREN — e ponte estrutural via vieses indutivos para CNNs e autoatenção).

### O que FICA FORA (e para onde aponta, se houver outro livro na Estante)
- **Implementação completa e treinamento em larga escala de CNNs, Redes Neurais Recorrentes (RNNs), *Transformers* e modelos de difusão** (tratados apenas como ponte estrutural de vieses indutivos no `cap17`; ficam para volumes futuros dedicados a cada família arquitetural).
- **Engenharia de sistemas distribuídos, paralelismo de tensores/pipeline, quantização de *hardware* e *kernels* CUDA** (fica para volume futuro de Sistemas de IA).
- **Teoria de aprendizado estatístico avançada baseada em teoria da medida abstrata (dimensão VC completa, complexidade de Rademacher em espaços de Banach e teoria de processos empíricos completa)** — o livro usa argumentos rigorosos e acessíveis em nível de graduação avançada/mestrado sem exigir curso prévio de análise funcional ou teoria da medida.
- **Tutorial introdutório de Python ou de *frameworks* de alto nível (PyTorch/JAX)** — o leitor já conhece Python básico, e o código didático do livro usa Python + NumPy puro para total transparência matemática.

### Fio condutor, voz editorial e convenções narrativas
- **Fio condutor (projeto e estudos de caso recorrentes):**
  1. **Motor minimalista de diferenciação automática e MLP em NumPy (`micro_mlp`):** construído incrementalmente da Parte II à Parte V (camadas afins, ativações, perdas, VJP/retropropagação em minilote, inicializações Glorot/He, *LayerNorm*, blocos residuais, SGD com momento e AdamW), consolidado no Apêndice C.
  2. **Três problemas sintéticos canônicos verificáveis em baixa dimensão:** (a) regressão 1D suave com ruído controlado ($y = \sin(2\pi x) + \varepsilon$); (b) classificação binária não linearmente separável (XOR e espirais/círculos concêntricos em $\mathbb{R}^2$); e (c) formas quadráticas mal condicionadas $\frac{1}{2}\mathbf{x}^\top\mathbf{H}\mathbf{x}$ com $\kappa(\mathbf{H}) \gg 1$ para otimização.
- **Pessoa do discurso e registro:** 1.ª pessoa do plural inclusiva (“vamos derivar”, “observamos”, “demonstraremos”) na exposição; imperativo claro e direto em *checkpoints* e exercícios (“derive”, “verifique”, “diagnostique”); tom acadêmico preciso, analítico e acolhedor ao autodidata, nunca telegráfico.
- **Analogias centrais aprovadas:**
  - Camada ReLU como **dobradura de papel (*origami* afim)** no espaço de entrada (declarando explicitamente o limite: a dobra é contínua e linear por partes, mas não preserva distâncias como um *origami* isométrico).
  - Retropropagação em modo reverso como **propagação de sensibilidades (preços-sombra / multiplicadores locais)** de trás para frente em um grafo computacional (declarando o limite: trata-se de linearização local de primeira ordem, válida apenas para perturbações infinitesimais).
  - Número de condicionamento $\kappa(\mathbf{H})$ como **excentricidade de um vale elíptico estreito** na paisagem de perda (declarando o limite: em redes reais não convexas, a curvatura varia de ponto a ponto e há direções de curvatura negativa).
- **Analogias proibidas e armadilhas conceituais:**
  - Proibido afirmar que redes neurais artificiais “imitam o cérebro humano”, “pensam” ou “raciocinam” como neurônios biológicos.
  - Proibido apresentar o Teorema da Aproximação Universal como garantia de que o treinamento por SGD encontrará o aproximador ótimo ou generalizará fora da amostra.
  - Proibido tratar “mínimos locais ruins” como o principal obstáculo de otimização em alta dimensão (o fenômeno central são pontos de sela e platôs de curvatura mista).
  - Proibido confundir regularização $L_2$ com *weight decay* em otimizadores adaptativos (como Adam).

---

## 3. Identidade Visual na Estante (`book.yaml` + `assets/cover.svg`)

- **`cover_bg`:** `#1b365d` *(azul-marinho editorial profundo)*
- **`cover_ink`:** `#f2f5fa` *(branco-gelo — contraste $11{,}09:1$ sobre `cover_bg`)*
- **`cover_accent`:** `#a8c9f8` *(azul-celeste claro — contraste $7{,}14:1$ sobre `cover_bg`)*
- **`accent_light`:** `#1b365d` *(contraste $11{,}31:1$ no Claro e $9{,}90:1$ no Sépia)*
- **`accent_dark`:** `#8eb7f2` *(contraste $8{,}73:1$ no Escuro e $7{,}87:1$ sobre `--surface` escuro)*
- **`cover_svg`:** `"assets/cover.svg"`
- **Conceito da arte SVG da capa (`assets/cover.svg`):** Composição geométrica minimalista combinando uma partição de hiperplanos ReLU (poliedros planos sutis em linhas finas de `#a8c9f8` translúcido) atravessados por uma rede em camadas conectadas por nós discretos e uma trajetória suave de gradiente em direção a um mínimo, evocando simultaneamente geometria linear por partes, composição profunda e otimização contínua.

---

## 4. Arquitetura em Partes, Capítulos Atômicos e Grafo Acíclico Dirigido (DAG)

> **Regra anti-inversão:** Nenhum capítulo depende de conceito introduzido em capítulo posterior. Todas as dependências abaixo são estritamente crescentes (`dep < cap`).

### Parte I (`parte-1`) — Base Matemática para Aprendizado Profundo

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap00` | O mapa da jornada: por que estudar *Deep Learning* via MLPs | 7 min | `—` | — | Visão *end-to-end* das 6 Partes, papel do MLP como laboratório teórico da IA, convenções e 2 perguntas orientadoras (`guiding`). |
| `cap01` | Álgebra linear para redes neurais: normas, espectro e SVD | 12 min | `—` | `cap00` | Espaços vetoriais, produto interno, normas $L_p$, espectral e Frobenius, decomposição espectral, SVD, condicionamento $\kappa(\mathbf{A})$ e aproximação de posto baixo. |
| `cap02` | Cálculo matricial, expansão de Taylor e otimização local | 13 min | `—` | `cap01` | Derivada direcional, gradiente, Jacobiana, Hessiana, regra da cadeia matricial, Taylor de 2.ª ordem, convexidade, $L$-suavidade e condição de Polyak–Łojasiewicz (PL). |
| `cap03` | Probabilidade, inferência estatística e teoria da informação | 12 min | `—` | `cap01`, `cap02` | Esperança, covariância matricial, Markov/Chebyshev/Jensen, estimadores MLE e MAP, entropia de Shannon, entropia cruzada e divergência KL. |

### Parte II (`parte-2`) — Formulação Estatística, Modelos Lineares e Geometria dos MLPs

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap04` | Risco estatístico, funções de perda e decomposição viés–variância | 11 min | `—` | `cap03` | Risco populacional vs. empírico (ERM), derivação de MSE e entropia cruzada (*sigmoid*/*softmax*) via MLE/KL e prova da decomposição viés–variância–ruído. |
| `cap05` | Limites dos modelos lineares e anatomia formal do MLP | 12 min | `—` | `cap04` | Perceptron, regressão logística, prova da não separabilidade do XOR, formulação matricial do MLP de $L$ camadas e análise de ativações (sigmoide, $\tanh$, ReLU, GELU, SiLU). |
| `cap06` | Geometria dos MLPs ReLU: hiperplanos, dobramento e regiões lineares | 13 min | `—` | `cap01`, `cap05` | Partição afim por partes de $\mathbb{R}^d$, dobramento do espaço de entrada em múltiplas camadas e limitantes de contagem de regiões lineares (Zaslavsky e Montúfar et al.). |

### Parte III (`parte-3`) — Expressividade e Teoria da Aproximação

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap07` | Teorema da Aproximação Universal: construção e limites | 14 min | `—` | `cap02`, `cap06` | Construção explícita de funções *bump*/chapéu com ReLU em 1D, enunciado rigoroso de Cybenko, Hornik e Leshno (condição de não polinomialidade) e custo exponencial de largura. |
| `cap08` | Profundidade vs. largura: separação exponencial e composicionalidade | 13 min | `—` | `cap06`, `cap07` | Composição de funções dente-de-serra (*sawtooth*), teorema de separação exponencial de Telgarsky, eficiência representacional da profundidade e fronteira entre aproximação e aprendizado. |

### Parte IV (`parte-4`) — Diferenciação Automática, Retropropagação e Dinâmica de Sinais

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap09` | Grafos computacionais, VJPs/JVPs e retropropagação matricial | 14 min | `—` | `cap02`, `cap05` | Modos direto (JVP) vs. reverso (VJP) de diferenciação automática, derivação matricial exata da retropropagação em lote, complexidade e mini-motor de *autograd* em NumPy. |
| `cap10` | Dinâmica de gradientes e teoria da inicialização (Glorot e He) | 13 min | `—` | `cap03`, `cap09` | Explosão e desvanecimento em produtos de Jacobianos profundos, propagação de variâncias no *forward* e *backward*, derivação de Glorot e He e noção de isometria dinâmica. |
| `cap11` | Normalização e conexões residuais em MLPs profundos | 13 min | `—` | `cap01`, `cap10` | *BatchNorm*, *LayerNorm* e *RMSNorm* (com derivação exata do Jacobiano/gradiente da normalização) e blocos residuais pré-norma preservando fluxo de gradiente em profundidade. |

### Parte V (`parte-5`) — Otimização Não Convexa em Alta Dimensão

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap12` | Paisagens não convexas, pontos de sela e gradiente descendente | 13 min | `—` | `cap02`, `cap09` | Convergência exata do GD em quadráticas, taxa crítica $\eta < 2/L$, papel de $\kappa(\mathbf{H})$, proliferação de pontos de sela (Dauphin et al.) e simetrias de MLPs. |
| `cap13` | Gradiente descendente estocástico (SGD) e métodos de momento | 13 min | `—` | `cap03`, `cap12` | Ruído de minilote e covariância anisotrópica, momento de Polyak (*heavy ball*), aceleração de Nesterov (NAG), análise espectral e escalonamento de *batch size*. |
| `cap14` | Otimizadores adaptativos (AdaGrad, RMSProp, Adam, AdamW) e *schedules* | 13 min | `—` | `cap13` | Pré-condicionamento diagonal adaptativo, correção de viés do Adam, prova da diferença entre $L_2$ e *weight decay* (AdamW — Loshchilov & Hutter), *warmup* e decaimento cosseno. |

### Parte VI (`parte-6`) — Regularização, Generalização Moderna e Fronteira da IA

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap15` | Regularização explícita e viés implícito da otimização | 13 min | `—` | `cap04`, `cap13`, `cap14` | $L_2$ como MAP gaussiano, *inverted dropout*, *early stopping* como filtro espectral, *label smoothing* e viés implícito do GD para margem máxima (Soudry et al.). |
| `cap16` | Generalização em redes superparametrizadas: *double descent* e NTK | 14 min | `—` | `cap04`, `cap10`, `cap15` | Memorização de rótulos aleatórios (Zhang et al.), *double descent* e interpolação de norma mínima (Belkin et al.), derivação do NTK (Jacot et al.) e contraste *lazy* vs. *feature learning*. |
| `cap17` | O MLP na fronteira moderna da IA: de SwiGLU a vieses indutivos | 11 min | `—` | `cap08`, `cap11`, `cap16` | MLPs em *Transformers* (FFN/SwiGLU), arquiteturas *all-MLP* (MLP-Mixer), redes periódicas implícitas (SIREN) e como CNNs e autoatenção emergem de vieses indutivos sobre MLPs. |

### Apêndices Planejados (`appendices[]` em `book.yaml`)

| ID | Rótulo | Título | Conteúdo |
|---|---|---|---|
| `apendice-a` | Apêndice A | Notação Unificada, Convenções Matriciais e *Shapes* | Tabela completa de símbolos, convenções de derivação matricial (layout numerador/denominador), dimensões de tensores em lote e resumo de identidades úteis. |
| `apendice-b` | Apêndice B | Glossário Técnico Bilíngue (PT-BR / EN) e Siglas | Definições operacionais concisas de termos técnicos, siglas expandidas e correspondência com a nomenclatura internacional. |
| `apendice-c` | Apêndice C | Implementação de Referência: Mini-Motor de MLP em NumPy | Consolidação executável e anotada do motor minimalista de diferenciação automática, inicialização He, *LayerNorm*, blocos residuais e AdamW construídos ao longo do livro. |

---

## 5. Convenções Terminológicas, de Unidades e Técnicas

### 5.1 Bloco Universal
- **Terminologia e termos estrangeiros:** termos técnicos consagrados em inglês aparecem em *itálico* na prosa (*Deep Learning*, *backpropagation*, *batch size*, *weight decay*, *double descent*, *lazy training*, *feature learning*, *trade-off*, *dropout*, *softmax*).
- **Siglas oficiais (expansão obrigatória na 1.ª ocorrência):** Inteligência Artificial (IA), Perceptron Multicamadas (*Multilayer Perceptron*, MLP), Decomposição em Valores Singulares (*Singular Value Decomposition*, SVD), Estimativa de Máxima Verossimilhança (*Maximum Likelihood Estimation*, MLE), Máximo *a Posteriori* (MAP), Kullback–Leibler (KL), Minimização do Risco Empírico (*Empirical Risk Minimization*, ERM), Erro Quadrático Médio (*Mean Squared Error*, MSE), Unidade Linear Retificada (*Rectified Linear Unit*, ReLU), *Gaussian Error Linear Unit* (GELU), *Sigmoid Linear Unit* (SiLU), Produto Vetor–Jacobiano (*Vector–Jacobian Product*, VJP), Produto Jacobiano–Vetor (*Jacobian–Vector Product*, JVP), Gradiente Descendente (GD), Gradiente Descendente Estocástico (*Stochastic Gradient Descent*, SGD), *Neural Tangent Kernel* (NTK), *Feed-Forward Network* (FFN), Rede Neural Convolucional (*Convolutional Neural Network*, CNN).
- **Moedas, datas, escalas e unidades de medida:** logaritmos naturais ($\ln$ ou $\log$ em base $e$, medindo entropia e KL em *nats*, salvo menção explícita a $\log_2$ em *bits*); ângulos em radianos.
- **Padrão numérico em PT-BR:** vírgula decimal (`0,01`, `4,5`) na prosa e em tabelas (e `{,}` no modo matemático KaTeX, ex.: `$0{,}01$`); ponto decimal restrito a código Python e dados estruturados; espaço fino ou separador consistente para milhares (`10 000`).
- **Tabela de termos, siglas e símbolos centrais:**

| Termo / Sigla / Símbolo | Significado adotado no livro | Escopo / Observação |
|---|---|---|
| `$x \in \mathbb{R}$`, `$\mathbf{x} \in \mathbb{R}^d$`, `$\mathbf{W} \in \mathbb{R}^{m \times d}$` | Escalar (itálico), vetor coluna (negrito minúsculo), matriz (negrito maiúsculo). | Global |
| `$n$`, `$B$`, `$d$`, `$m_\ell$`, `$L$` | Tamanho da amostra ($n$), tamanho do minilote ($B$), dimensão de entrada ($d$), largura da camada $\ell$ ($m_\ell$), profundidade ($L$). | Global |
| `$\mathbf{z}^{(\ell)} = \mathbf{W}^{(\ell)}\mathbf{h}^{(\ell-1)} + \mathbf{b}^{(\ell)}$` | Pré-ativação da camada $\ell$ para um exemplo individual ($\mathbf{h}^{(0)} = \mathbf{x}$). | Partes II–VI |
| `$\mathbf{h}^{(\ell)} = \phi(\mathbf{z}^{(\ell)})$` | Ativação da camada $\ell$ após não linearidade elemento a elemento $\phi$. | Partes II–VI |
| `$\mathbf{X} \in \mathbb{R}^{B \times d}$`, `$\mathbf{H}^{(\ell)} \in \mathbb{R}^{B \times m_\ell}$` | Convenção de minilote: cada linha é um exemplo, resultando em $\mathbf{Z}^{(\ell)} = \mathbf{H}^{(\ell-1)}(\mathbf{W}^{(\ell)})^\top + \mathbf{1}_B (\mathbf{b}^{(\ell)})^\top$. | Global (compatível com NumPy/PyTorch) |
| `$\boldsymbol{\theta}$` | Vetor concatenado de todos os parâmetros treináveis ($\{\mathbf{W}^{(\ell)}, \mathbf{b}^{(\ell)}\}_{\ell=1}^L$) em $\mathbb{R}^P$. | Global |
| `$\mathcal{L}(\boldsymbol{\theta})$`, `$\hat{\mathcal{R}}(\boldsymbol{\theta})$`, `$\mathcal{R}(\boldsymbol{\theta})$` | Perda por amostra/minilote, risco empírico e risco populacional. | Partes II–VI |
| `$\nabla_{\mathbf{x}} f(\mathbf{x}) \in \mathbb{R}^d$`, `$\mathbf{J}_f(\mathbf{x}) \in \mathbb{R}^{m \times d}$` | Gradiente como vetor coluna de mesmo formato de $\mathbf{x}$; Jacobiana no layout numerador $(m \times d)$ para $f: \mathbb{R}^d \to \mathbb{R}^m$. | Global (ver Apêndice A) |
| `$\mathbf{H}_f(\mathbf{x}) = \nabla^2 f(\mathbf{x}) \in \mathbb{R}^{d \times d}$` | Matriz Hessiana simétrica de derivadas parciais de segunda ordem. | Partes I, V, VI |
| `$\kappa(\mathbf{A}) = \sigma_{\max}(\mathbf{A}) / \sigma_{\min}(\mathbf{A})$` | Número de condicionamento espectral em norma $L_2$. | Global |
| `$\eta$`, `$\beta_1, \beta_2$`, `$\lambda$` | Taxa de aprendizado, coeficientes de momento/média móvel exponencial e intensidade de *weight decay* / regularização $L_2$. | Partes V–VI |
| `$\mathbf{\Theta}_t(\mathbf{x}, \mathbf{x}')$` | *Neural Tangent Kernel* (NTK) empírico no passo $t$, convergindo para $\mathbf{\Theta}_\infty$ no limite de largura infinita. | Parte VI (`cap16`) |

### 5.2 Bloco Opcional — STEM e Código
- **Notação matemática e dimensões / *shapes*:** vetores coluna na álgebra de exemplo único ($\mathbf{x} \in \mathbb{R}^d$, $\mathbf{W}^{(\ell)} \in \mathbb{R}^{m_\ell \times m_{\ell-1}}$); matrizes de lote com eixo de amostra em primeiro lugar `(B, d)` e `(B, m_l)` no código NumPy, anotando explicitamente a transposição $\mathbf{H}^{(\ell-1)}(\mathbf{W}^{(\ell)})^\top$ em `codewalk`.
- **Linguagem de `codewalk`:** Python 3.9+ com **NumPy** puro (sem *wrappers* opacos; evitar sintaxe de *union types* `X | Y` para compatibilidade nativa com Python 3.9.6 do ambiente). Pseudocódigo didático usa `language: "pseudocode"` e `executable: false`.
- ***Runner* de verificação computacional (`books/fundamentos-dl-mlp/verification/`):** `python3` via `scripts/verify-book.ts` (Python 3.9.6 + NumPy 2.0.2; scripts autônomos `capXX_verify.py` com asserções explícitas `assert` e tolerâncias numéricas documentadas, encerrando com *exit code* `0`, além da execução automática de 100% dos blocos `codewalk` com `executable: true`).
- **Convenção de prefixo de IDs:** todo ID de bloco carrega o prefixo do capítulo (`capXX-...`, `capXX-eq-...`, `capXX-thm-...`, `capXX-def-...`, `capXX-ex-01`, `capXX-chk-...`, `capXX-diag-...`, `capXX-lab-...`) para garantir zero colisão entre ondas paralelas.

---

## 6. Contratos Congelados de Mídia Viva (Diagramas e Labs Interativos)

> **Contrato paralelo:** O **Escritor** referencia exclusivamente os IDs, caminhos em `assets/`, *widgets* e `props` abaixo; o **Construtor de Mídia** implementa exatamente estes contratos com tematização nativa em Claro, Sépia e Escuro (variáveis CSS semânticas + paleta Okabe-Ito). Animações Manim (`animation`) não são utilizadas neste volume (substituídas por laboratórios interativos manipuláveis).

### 6.1 Diagramas (`diagram`)

| ID do Bloco | Capítulo | `engine` | `src` / `source` inline | `src_dark?` & `credit?` | O que deve mostrar (zero *split-attention*) | `caption` & `alt` |
|---|---|---|---|---|---|---|
| `cap00-diag-mapa-livro` | `cap00` | `svg_asset` | `assets/diagrams/mapa-livro.svg` | `—` | Mapa em 6 blocos das Partes I–VI mostrando o DAG conceitual (Base Matemática $\to$ Geometria $\to$ Aproximação $\to$ Dinâmica $\to$ Otimização $\to$ Generalização/Fronteira). | Legenda contextual + descrição acessível completa pelo Escritor. |
| `cap02-diag-cadeia-jacobianos` | `cap02` | `mermaid` | `source` inline no capítulo | `—` | Composição $g \circ f: \mathbb{R}^d \to \mathbb{R}^m \to \mathbb{R}^k$ com dimensões de cada Jacobiano e ordem de multiplicação. | Legenda + `alt` pelo Escritor. |
| `cap04-diag-vies-variancia` | `cap04` | `svg_asset` | `assets/diagrams/vies-variancia.svg` | `—` | Curvas de viés quadrado, variância, ruído irreduzível e erro total em função da capacidade efetiva (com anotação de que o regime clássico é revisitado no `cap16`). | Legenda + `alt` pelo Escritor. |
| `cap05-diag-mlp-arquitetura` | `cap05` | `svg_asset` | `assets/diagrams/mlp-arquitetura.svg` | `—` | Anatomia de um MLP de $L$ camadas mostrando $\mathbf{x}$, pesos $\mathbf{W}^{(\ell)}$, vieses $\mathbf{b}^{(\ell)}$, pré-ativações $\mathbf{z}^{(\ell)}$, ativações $\mathbf{h}^{(\ell)}$ e *shapes* integrados. | Legenda + `alt` pelo Escritor. |
| `cap08-diag-sawtooth-depth` | `cap08` | `svg_asset` | `assets/diagrams/sawtooth-depth.svg` | `—` | Função dente-de-serra $g$, composição $g \circ g$ e $g \circ g \circ g$ demonstrando duplicação exponencial de oscilações lineares com custo linear em camadas. | Legenda + `alt` pelo Escritor. |
| `cap09-diag-grafo-vjp` | `cap09` | `svg_asset` | `assets/diagrams/grafo-computacional-vjp.svg` | `—` | Grafo computacional de uma camada afim + ativação + perda com setas azuis (*forward*) e laranjas (*backward*/VJP) e fórmulas locais integradas. | Legenda + `alt` pelo Escritor. |
| `cap11-diag-residual-prenorm` | `cap11` | `svg_asset` | `assets/diagrams/bloco-residual-prenorm.svg` | `—` | Comparação lado a lado: MLP plano vs. Pós-Norma vs. Bloco Residual Pré-Norma destacando a via expressa de gradiente $\mathbf{I} + \partial \mathcal{F}/\partial \mathbf{h}$. | Legenda + `alt` pelo Escritor. |
| `cap12-diag-ponto-sela` | `cap12` | `svg_asset` | `assets/diagrams/ponto-de-sela.svg` | `—` | Curvas de nível e autovetores da Hessiana em torno de um mínimo estrito ($\lambda_1, \lambda_2 > 0$) vs. ponto de sela ($\lambda_1 > 0, \lambda_2 < 0$). | Legenda + `alt` pelo Escritor. |
| `cap15-diag-vies-implicito` | `cap15` | `svg_asset` | `assets/diagrams/vies-implicito-margem.svg` | `—` | Dados linearmente separáveis em 2D mostrando a trajetória dos pesos normalizados $\mathbf{w}_t/\|\mathbf{w}_t\|_2$ do GD sem regularização convergindo para a direção de margem máxima. | Legenda + `alt` pelo Escritor. |
| `cap17-diag-mlp-fronteira` | `cap17` | `svg_asset` | `assets/diagrams/mlp-no-transformer.svg` | `—` | Subcamada FFN/SwiGLU dentro de um bloco *Transformer* e diagrama de vieses indutivos mostrando CNN (esparsidade + equivariância) e Atenção (pesos dependentes dos dados) em relação ao MLP denso. | Legenda + `alt` pelo Escritor. |

### 6.2 Laboratórios Interativos React (`interactive_lab`)

Todos os *widgets* residem em `app/src/widgets/fundamentos-dl-mlp/<widget-id>.tsx`, exportam `WidgetDefinition` com schema Zod estrito em `propsSchema` e `defaultProps` válidos, e usam exclusivamente variáveis CSS semânticas e paleta Okabe-Ito.

| ID do Bloco | Capítulo | `widget` (Registry ID) | Contrato de `props` (Zod) | Controles interativos | `predict_prompt` (orientação) | `fallback_summary` (orientação) |
|---|---|---|---|---|---|---|
| `cap01-lab-svd-geometria` | `cap01` | `svd-geometry-lab` | `{ a11: number, a12: number, a21: number, a22: number }` | 4 *sliders* para as entradas da matriz $\mathbf{A} \in \mathbb{R}^{2\times 2}$ + *presets* (rotação, cisalhamento, quase singular); exibe o círculo unitário transformado em elipse, vetores singulares $\mathbf{v}_i, \mathbf{u}_i$, valores $\sigma_1, \sigma_2$ e $\kappa(\mathbf{A})$. | Prever o que ocorre com a elipse e com $\kappa(\mathbf{A})$ quando as colunas de $\mathbf{A}$ tornam-se quase colineares. | Descreve como $\mathbf{A}$ mapeia o círculo unitário em elipse de semieixos $\sigma_1, \sigma_2$ e faz $\kappa \to \infty$ perto da singularidade. |
| `cap03-lab-divergencia-kl` | `cap03` | `kl-divergence-lab` | `{ p: [number, number, number], q: [number, number, number] }` | *Sliders* normalizados para as 3 probabilidades de $P$ e $Q$ + botão de troca $P \leftrightarrow Q$; exibe barras pareadas e métricas ao vivo: $H(P)$, $H(P, Q)$, $D_{\mathrm{KL}}(P \| Q)$ e $D_{\mathrm{KL}}(Q \| P)$. | Prever o que acontece com $D_{\mathrm{KL}}(P \| Q)$ e $D_{\mathrm{KL}}(Q \| P)$ quando $q_3 \to 0$ enquanto $p_3 = 0{,}2$. | Explica a assimetria da divergência KL e a divergência para $+\infty$ quando $Q$ atribui massa nula onde $P > 0$. |
| `cap06-lab-dobramento-relu` | `cap06` | `relu-folding-lab` | `{ hiddenWidth: number, depth: 1 \| 2, seed: number }` | Controle de largura ($2$ a $8$), profundidade ($1$ ou $2$ camadas ocultas ReLU) e semente/rotação de hiperplanos; desenha a partição exata do plano $[-2, 2]^2$ em regiões lineares coloridas, mostra os hiperplanos da 1.ª camada e conta regiões ativas. | Prever se dobrar a profundidade mantendo o total de neurônios produz mais ou menos regiões lineares do que alargar uma única camada. | Resume o crescimento de regiões lineares via dobramento composicional de hiperplanos ReLU em 2D. |
| `cap07-lab-aprox-universal` | `cap07` | `universal-approx-lab` | `{ target: "sine" \| "quadratic" \| "step", neurons: number }` | Seletor de função alvo $f(x)$ em $[0, 1]$ e *slider* de neurônios ReLU ($2$ a $40$); mostra a aproximação linear por partes $\hat{f}(x)$, os nós de quebra (*knots*) e o erro uniforme $\|f - \hat{f}\|_\infty$ em tempo real. | Prever como o erro máximo $\|f - \hat{f}\|_\infty$ escala ao dobrar o número de neurônios em uma função suave vs. um degrau abrupto. | Explica a aproximação uniforme por soma de unidades ReLU e o decaimento do erro com o aumento da largura. |
| `cap10-lab-variancia-init` | `cap10` | `init-variance-lab` | `{ initScheme: "fixed" \| "glorot" \| "he", activation: "tanh" \| "relu", depth: number, sigmaScale: number, residual: boolean }` | Seletores de esquema de inicialização, ativação, profundidade ($L \in [2, 30]$), fator multiplicativo $\sigma$ e *toggle* de conexão residual; plota em escala logarítmica a variância das ativações e dos gradientes por camada. | Prever o comportamento da variância das ativações após 20 camadas ReLU quando usamos inicialização Glorot em vez de He. | Resume o decaimento/explosão exponencial de variâncias por camada e a estabilização por inicialização He e atalhos residuais. |
| `cap14-lab-otimizadores-2d` | `cap14` | `optimizer-contour-lab` | `{ surface: "ill_conditioned" \| "saddle", kappa: number, lr: number, steps: number }` | Seletor de superfície (quadrática mal condicionada com $\kappa \in [1, 100]$ ou ponto de sela $x^2 - y^2$), *slider* de taxa $\eta$, *toggle* de algoritmos (GD, Momento Polyak, Nesterov, RMSProp, Adam); traça trajetórias nas curvas de nível e gráfico de $\log \mathcal{L}(t)$. | Prever qual otimizador oscila nas paredes do vale estreito quando $\kappa = 50$ e $\eta$ cresce acima de $1/\lambda_{\max}$. | Resume trajetórias comparativas de GD, momento e métodos adaptativos sob alto condicionamento e pontos de sela. |
| `cap16-lab-double-descent` | `cap16` | `double-descent-lab` | `{ nSamples: number, noiseStd: number, ridgeLambda: number }` | *Sliders* de tamanho da amostra $n \in [12, 30]$, ruído $\sigma_\varepsilon \in [0, 0{,}5]$ e regularização $\lambda \in [10^{-6}, 1]$; executa regressão de *features* aleatórias ReLU variando a largura $m$ de $2$ a $120$ e plota erro de treino, erro de teste (pico em $m \approx n$) e norma $\|\mathbf{w}\|_2$. | Prever o que acontece com o pico do erro de teste em $m \approx n$ quando elevamos o nível de ruído $\sigma_\varepsilon$ ou ligamos $\lambda > 0$. | Resume a curva de *double descent*, o pico no limiar de interpolação $m = n$ e o efeito amortecedor da regularização $L_2$. |

### 6.3 Animações (`animation`)
`N/A` — Neste volume, todos os processos dinâmicos (dobramento geométrico, propagação de variância, trajetórias de otimização e *double descent*) são explorados de forma ativa por meio dos **7 laboratórios interativos React (`interactive_lab`)** acima, priorizando previsão testável sobre observação passiva ([STYLE_GUIDE.md](../../STYLE_GUIDE.md) §4.3).

---

## 7. Estratégia de Exercícios, Verificação e Plano de Ondas Paralelas

### 7.1 Exercícios graduados e calibração por perfil (`academico`)
- **Alvo definido para este livro:**
  - `cap00`: **2 exercícios `guiding`** (sem `hint`, sem `solution`, sem `number`).
  - `cap01`: **4 a 5 exercícios** cobrindo `warmup`, `fading`, `application`/`engineering`, `diagnosis` e `proof` *(sem `interleaved` em `cap01`, conforme `PEDAGOGY.md` §2)*.
  - `cap02` a `cap17`: **4 a 6 exercícios por capítulo**, cobrindo `warmup`, `fading`, `application`/`engineering`, `diagnosis`, `proof` e pelo menos 1 `interleaved` conectando o capítulo atual a capítulos anteriores.
  - Em todos os exercícios (exceto `guiding`), `hint` e `solution` são colocalizados e recolhidos; `solution.sanity_check` e `solution.insight` são obrigatórios em todos os níveis exceto `warmup`.

### 7.2 Verificação exigida (computacional e factual)
- **Diretório e *runner*:** `books/fundamentos-dl-mlp/verification/` executado por `python3` via `npm --prefix app run verify-book -- fundamentos-dl-mlp` (Python 3.9.6 + NumPy 2.0.2).
- **Verificação computacional:** cada capítulo `cap01`–`cap17` (e `apendice-c`) possui script persistente `verification/capXX_verify.py` (com asserções explícitas verificando 100% dos números de `worked_example`, tabelas derivadas e `exercise.solution`, além de checagem de gradientes por diferenças finitas onde aplicável). Todo `codewalk` marcado `executable: true` deve rodar isoladamente com *exit code* `0`.
- **Verificação factual e bibliográfica:** 100% das chaves `[@chave]`, `quote.cite` e `references.items[].cite` devem existir em `books/fundamentos-dl-mlp/references.yaml`, com fidelidade semântica às fontes primárias e URLs verificadas sem erros `404`/DNS.

### 7.3 Plano de Ondas Paralelas (Fase 1)

| Onda | Papel / Subagente | Arquivos disjuntos atribuídos | Dependências de *Wave Rollup* e infraestrutura de `app/` |
|---|---|---|---|
| **Onda 0 (Prep)** | Coordenador | `SPEC.md`, `book.yaml`, `references.yaml`, `CATALOG.md` | Gate Humano aprovado; plataforma `app/` (React 19, Zod, KaTeX, Shiki, Mermaid, Vitest, Python 3.9 + NumPy 2.0) já verificada sem necessidade de novos pacotes npm. |
| **Onda 1** | Escritor 1 + Escritor 2 + Escritor 3 + Construtor de Mídia A + Construtor de Mídia B | `cap00`–`cap01` (+ `cap01_verify.py`); `cap02` (+ `cap02_verify.py`); `cap03` (+ `cap03_verify.py`); `assets/cover.svg` + SVGs Partes I–III (`mapa-livro.svg`, `vies-variancia.svg`, `mlp-arquitetura.svg`, `sawtooth-depth.svg`); *widgets* `svd-geometry-lab`, `kl-divergence-lab`, `relu-folding-lab` | *Wave Rollup* 1 consolida pontes narrativas, siglas expandidas, IDs exportados e eventuais novas referências da Parte I. |
| **Onda 2** | Escritor 4 + Escritor 5 + Escritor 6 + Construtor de Mídia C + Construtor de Mídia D | `cap04`–`cap05`; `cap06`–`cap07`; `cap08` (+ respectivos `verification/capXX_verify.py`); SVGs Partes IV–VI (`grafo-computacional-vjp.svg`, `bloco-residual-prenorm.svg`, `ponto-de-sela.svg`, `vies-implicito-margem.svg`, `mlp-no-transformer.svg`); *widgets* `universal-approx-lab`, `init-variance-lab`, `optimizer-contour-lab`, `double-descent-lab` | *Wave Rollup* 2 consolida Partes II–III e valida todos os *widgets* via `tsc --noEmit`, testes Zod e Widget Sandbox. |
| **Onda 3** | Escritor 7 + Escritor 8 + Escritor 9 | `cap09`–`cap10`; `cap11`–`cap12`; `cap13`–`cap14` (+ respectivos `verification/capXX_verify.py`) | *Wave Rollup* 3 consolida Partes IV–V (motor `micro_mlp`, convenções de inicialização/normalização e otimizadores). |
| **Onda 4** | Escritor 10 + Escritor 11 + Escritor 12 | `cap15`–`cap16`; `cap17`; `appendices/apendice-a.yaml`, `apendice-b.yaml`, `apendice-c.yaml` (+ `verification/` correspondente) | Transição para Fase 2: Coordenador faz costura entre Partes, registra os 7 *widgets* em `app/src/widgets/registry.ts` e executa Gate Técnico (`validate-book`, `verify-book`, URLs, `npm run build`). |

---

## 8. Bibliografia Verificada Inicial (`references.yaml`)

Fontes primárias e livros-texto já verificados e gravados em `books/fundamentos-dl-mlp/references.yaml`:

- **Livros-texto fundamentais:** `[@goodfellow2016dl]`, `[@prince2023udl]`, `[@bishop2024dl]`, `[@deisenroth2020mml]`, `[@boyd2004convex]`, `[@cover2006info]`.
- **Perceptron, ativações e geometria:** `[@rosenblatt1958perceptron]`, `[@minsky1969perceptrons]`, `[@nair2010relu]`, `[@hendrycks2016gelu]`, `[@montufar2014regions]`.
- **Aproximação universal e profundidade:** `[@cybenko1989approx]`, `[@hornik1989universal]`, `[@leshno1993nonpolynomial]`, `[@telgarsky2016depth]`.
- **Diferenciação automática, inicialização, normalização e residuais:** `[@rumelhart1986backprop]`, `[@baydin2018autodiff]`, `[@glorot2010init]`, `[@he2015delving]`, `[@ioffe2015batchnorm]`, `[@ba2016layernorm]`, `[@zhang2019rmsnorm]`, `[@he2016resnet]`.
- **Otimização não convexa e adaptativa:** `[@robbins1951sgd]`, `[@polyak1964momentum]`, `[@nesterov1983accelerated]`, `[@dauphin2014saddle]`, `[@duchi2011adagrad]`, `[@kingma2015adam]`, `[@loshchilov2017sgdr]`, `[@loshchilov2019adamw]`.
- **Regularização, generalização, NTK e MLPs modernos:** `[@srivastava2014dropout]`, `[@zhang2017rethinking]`, `[@soudry2018implicit]`, `[@belkin2019double]`, `[@jacot2018ntk]`, `[@chizat2019lazy]`, `[@vaswani2017attention]`, `[@shazeer2020glu]`, `[@tolstikhin2021mlpmixer]`, `[@sitzmann2020siren]`.

---

## 9. Checklist de Aprovação Humana (Fase 0)

- [x] Metadados completos de `book.yaml` (`slug`, `volume`, `title`, `subtitle`, `description`, `domain`, `tags`, `profile`, `status`, `version`) e registro inicial no `CATALOG.md` verificados.
- [x] Perfil de tom/densidade (`academico`) aprovado.
- [x] Escopo *in/out*, pré-requisitos explícitos, fio condutor, voz editorial e convenções narrativas aprovados.
- [x] Identidade visual (`cover_bg: #1b365d`, `cover_ink: #f2f5fa`, `cover_accent: #a8c9f8`, `accent_light: #1b365d`, `accent_dark: #8eb7f2`, todos com contraste $\ge 7{,}14:1$, e `cover_svg`) aprovada.
- [x] DAG de 6 Partes e 18 Capítulos (`cap00`–`cap17`) + 3 Apêndices validado com zero inversões pedagógicas.
- [x] Convenções terminológicas, notação matricial e *runner* `python3` + NumPy em `books/fundamentos-dl-mlp/verification/` congelados.
- [x] Contratos dos 10 diagramas (`diagram`) e dos 7 laboratórios interativos React (`interactive_lab`) aprovados.
- [x] Plano de ondas paralelas (Fase 1), pontos de *Wave Rollup* e infraestrutura de `app/` validados.
- [x] `references.yaml` inicial (41 fontes verificadas) congelado para ondas paralelas.
- [x] **Aprovação explícita do usuário registrada para disparar a Fase 1 (2026-12-01).**
