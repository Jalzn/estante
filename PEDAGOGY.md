# Guia Pedagógico e Didático para Agentes (`PEDAGOGY.md`)

> **Contrato pedagógico normativo** para os agentes desta biblioteca universal. Leitura **integralmente obrigatória** para `Coordenador`, `Escritor` e `Estudante Autodidata`; referência pontual para `Especialista de Domínio` (rigor de exemplos e formato de soluções em 4 partes) e para `Construtor de Mídia` e `Auditor Visual & UX` (*User Experience*) (previsão antes da interação e zero *split-attention*).
>
> **Missão editorial:** produzir livros interativos em Português Brasileiro (PT-BR) — renderizados na aplicação web **Estante** a partir de blocos tipados em *YAML Ain't Markup Language* (YAML) — que unam **profundidade real** a **clareza didática excepcional para autoestudo**, jamais “formulários densos de revisão” que só fazem sentido para quem já domina o assunto.
>
> *(Para tom, perfis de densidade, normas de PT-BR, identidade visual e escolha de mídia, consulte [STYLE_GUIDE.md](STYLE_GUIDE.md). Para a especificação técnica exata dos 21 blocos YAML e seus campos literais, consulte [BLOCK_SCHEMA.md](BLOCK_SCHEMA.md).)*

---

## 1. Fundamentos Científicos (Os 7 Princípios Inegociáveis)

Toda decisão de sequência, explicação, exemplo, interatividade e exercício neste repositório apoia-se em evidências da ciência cognitiva e nos padrões dos melhores livros didáticos modernos:

| # | Princípio & Evidência Científica | Regra Operacional Obrigatória nos Livros |
|---:|---|---|
| **1** | **Organizadores Prévios & Pré-Treino** (*Ausubel, 1968; Mayer — Multimedia Learning*) | Todo capítulo abre com um bloco `chapter_contract` que constrói a ponte cognitiva (*ideational scaffolding* de Ausubel) entre o que o leitor já domina e o problema novo — não apenas uma lista fria de metadados. Declara pré-requisitos explícitos, objetivos verificáveis e, via `key_terms` (obrigatório em `pratico` e `academico`; opcional em `introdutorio`), apresenta as peças novas antes de combiná-las. |
| **2** | **Imagem Conceitual antes da Definição Formal** (*Tall & Vinner, 1981; Simon Prince — Understanding Deep Learning*) | **Nunca abra uma seção com uma definição abstrata ou parede de símbolos.** Construa primeiro a *Concept Image* (problema concreto, caso mínimo tangível, analogia ou figura) e só então apresente a *Concept Definition* formal. Pelo alerta de Tall & Vinner sobre **fatores de conflito cognitivo**, toda analogia ou simplificação inicial deve declarar explicitamente onde deixa de valer, para não cristalizar uma *Concept Image* incorreta. |
| **3** | **Segmentação em Capítulos Atômicos & Escrita em Espiral** (*Mayer — Segmenting; Bruner, 1960, 1966; Halmos, 1970; Graham, Knuth & Patashnik, 1994 — Concrete Mathematics*) | Organize livros extensos em **Partes** compostas por **capítulos curtos e focados** (tipicamente **6 a 15 min de leitura** cada — um conceito-chave bem resolvido, em vez de capítulos monolíticos de longa duração). Aplique o **currículo em espiral** (*Bruner, 1960*) revisitando ideias centrais em camadas crescentes de precisão ao longo dos capítulos, e avance na progressão ***enactive → iconic → symbolic*** (*Bruner, 1966*: concreto → visual → simbólico), mostrando por que a solução ingênua falha antes da solução elegante. |
| **4** | **Carga Cognitiva, Zero *Split-Attention* & Reversão da Expertise** (*Sweller — Cognitive Load Theory; Mayer — Spatial Contiguity & Signaling; Kalyuga et al., 2003*) | Elimine a “taxa de ida e volta visual”: integre rótulos, passos numerados (①②③) e dimensões diretamente em diagramas, fórmulas anotadas e código. **Zero referências adiantadas:** jamais exija conceito ou notação de capítulo futuro (se usar como gancho, marque como `level: "guiding"`). Pelo **Efeito de Reversão da Expertise** (*Kalyuga et al., 2003*), calibre o *scaffolding* entre `introdutorio` (mais apoio guiado) e `academico` (menos redundância básica para leitores experientes, sem jamais pular passagens-chave). |
| **5** | **Exemplos *Just-in-Time* & *Backward Fading*** (*Sweller; Renkl & Atkinson, 2003*) | Posicione `worked_example` **imediatamente após** o conceito que exemplifica (nunca despejados no fim do capítulo). Use **completamento gradual (*backward fading*)** com `steps[].faded: true` e `prompt` — passos iniciais guiados, o leitor conclui o passo final — para suavizar a transição da leitura para o exercício em branco. |
| **6** | **Recuperação Ativa, Autoexplicação & Intercalação** (*Dunlosky et al., 2013; Roediger & Karpicke, 2006; Chi et al., 1994; Brown, Roediger & McDaniel, 2014 — Make It Stick*) | Aproveite o meio web interativo: insira ***checkpoints* rápidos** (`checkpoint`) no meio do capítulo com **previsão antes de revelar** (painel recolhido por padrão no leitor web), mantenha `exercise.hint` e `exercise.solution` separados e colocalizados no próprio exercício, e inclua exercícios intercalados (`level: "interleaved"`) combinando o capítulo atual com capítulos anteriores. |
| **7** | **Exploração Ativa & Ponte Conceito ↔ Prática** (*Chi & Wylie, 2014 — Framework Interactive, Constructive, Active, Passive (ICAP); de Jong & van Joolingen, 1998*; referências editoriais: *Distill.pub*, Raschka, Alammar, *D2L.ai*) | Pelo *framework* ICAP e pelas evidências sobre simulações guiadas por hipótese (*de Jong & van Joolingen*), interagir sem previsão produz ganho baixo. Sempre que o tema se beneficiar, integre texto + mídia viva (`diagram`, `interactive_lab` com `predict_prompt` obrigatório, `animation`) + implementação inspecionável (`codewalk`), respeitando o perfil definido no `SPEC.md`. |

---

## 2. Matriz Objetiva de Carga Pedagógica por Perfil

O orçamento de **6 a 15 minutos por capítulo** refere-se estritamente ao **tempo de leitura** (prosa, representações visuais, exemplos trabalhados integrados e *checkpoints* rápidos). O **tempo de prática** (exploração livre de `interactive_lab` e resolução de exercícios — tipicamente 10 a 30 minutos adicionais) fica **fora** desse teto.

A tabela abaixo calibra a intensidade dos blocos de [BLOCK_SCHEMA.md](BLOCK_SCHEMA.md) aos três perfis de [STYLE_GUIDE.md](STYLE_GUIDE.md), respeitando o Efeito de Reversão da Expertise:

| Dimensão / Bloco | `introdutorio` | `pratico` | `academico` |
|---|---|---|---|
| **Foco e *scaffolding*** | Máxima *Concept Image*, analogias com limites explícitos, alto *scaffolding* narrativo e visual. | Construir e verificar: contratos de entrada/saída, invariantes, *trade-offs* e diagnóstico; *scaffolding* médio. | Rigor formal completo e fronteira conceitual; *scaffolding* enxuto na base, sem jamais pular passagens-chave. |
| **`chapter_contract.key_terms`** | Opcional (recomendado quando houver 3+ termos novos). | **Obrigatório** (3–5 termos/contratos novos). | **Obrigatório** (3–5 conceitos/símbolos novos). |
| **`worked_example`** | **0–1** por capítulo (caso concreto narrado ou análise guiada). | **1–2** por capítulo (rastreamento manual ou caso operacional; nunca em toda subetapa). | **1–2** por capítulo (cálculo verificado, derivação ou análise estruturada; nunca em toda subetapa). |
| **`checkpoint` (*checkpoints* rápidos)** | **1–2** por capítulo. | **1–2** por capítulo. | **1–2** por capítulo. |
| **`callout` formal (`definition`, `theorem`, `proposition`) e `callout.proof`** | Raro e acessível; **sem** provas formais obrigatórias. | Sob demanda, vinculado a garantias e custos reais; `callout.proof` opcional (pode iniciar recolhida). | Completo e numerado; `callout.proof` obrigatória para teoremas centrais e aberta por padrão. |
| **`callout` (`variant: "pitfall"`) e `table`** | Conforme necessidade (armadilhas conceituais e sínteses claras). | Conforme necessidade (erros clássicos, casos de borda e *trade-offs*). | Conforme necessidade (contraexemplos, hipóteses ocultas e comparações de métodos). |
| **`codewalk` (`executable: true \| false`)** | Opcional; trechos curtos e de alto nível apenas se esclarecerem a ideia. | **Central** em domínios de *software*/engenharia (assinaturas, *shapes*/tipos, anotações e testes). | Presente quando o domínio for computacional, como ponte direta teoria ↔ execução. |
| **Mídia viva, editorial e dados (`diagram`, `figure`, `gallery`, `timeline`, `chart`, `interactive_lab`, `animation`)** | Forte em `figure` (com `hotspots`), `gallery`, `timeline`, `chart` simples, diagramas conceituais e laboratórios interativos breves. | Diagramas de arquitetura/fluxo, `chart` com anotações de limiar, `gallery` (`compare`) e `interactive_lab` com `predict_prompt` verificável. | Diagramas geométricos/arquiteturais sem *split-attention*, `figure` de fontes primárias/esquemas, `chart` quantitativo, `timeline` com citações, gráficos interativos e `animation` seletiva. |
| **`exercise` (quantidade por capítulo)** | **2–3** exercícios (reflexão falsificável, comparação, classificação, diagnóstico conceitual). | **3–5** exercícios (aquecimento, *fading*, aplicação, engenharia/diagnóstico, intercalado). | **4–6** exercícios (aquecimento, *fading*, aplicação/engenharia, demonstração/diagnóstico, intercalado). |
| **`solution.sanity_check` e `solution.insight`** | Recomendados (opcionais quando redundantes). | **Obrigatórios** (exceto em `level: "warmup"`). | **Obrigatórios** (exceto em `level: "warmup"`). |

### Regras para Capítulos Especiais (`cap00` e `cap01`)

- **Capítulo de abertura (`cap00`):** situa a jornada do livro, apresenta o mapa das Partes e antecipa os grandes problemas que motivam a obra. Em vez de cobrar exercícios avaliativos antes de ensinar o ferramental, deve usar **1–2 exercícios com `level: "guiding"`** (perguntas orientadoras sem `hint` nem `solution`).
- **Primeiro capítulo de conteúdo (`cap01`):** como ainda não existem capítulos técnicos anteriores para combinar, **não** exige exercícios intercalados (`level: "interleaved"`). A intercalação entra a partir de **`cap02`** e se distribui estrategicamente ao longo de cada Parte.

---

## 3. Anatomia de um Capítulo Bem Estruturado

Cada capítulo atômico deve ser uma **unidade completa de aprendizado**: depois de lê-lo, o leitor deve ter **100% do conhecimento necessário** para resolver seus exercícios obrigatórios sem depender de truques escondidos.

> *Nota editorial:* o roteiro abaixo organiza a progressão pedagógica — não precisa aparecer como títulos mecânicos idênticos em todos os capítulos. A forma deve servir ao assunto.

### 1. Abertura — Contrato e Organizador Prévio (`chapter_contract`)

- **Ponte cognitiva (`context`):** 1–2 frases conectando o que o leitor já domina (ou o capítulo anterior) ao problema de hoje (*ideational scaffolding*).
- **Pré-requisitos explícitos (`prerequisites`):** o que precisa estar dominado, sem dependências ocultas.
- **Objetivos verificáveis (`objectives`):** 2–4 capacidades concretas que o leitor terá ao terminar (*“explicar por que...”*, *“derivar...”*, *“diagnosticar...”*, *“implementar e testar...”*).
- **Pré-treino conceitual (`key_terms`):** nomes e papéis das 3–5 peças ou termos novos antes de combiná-los (obrigatório em `pratico` e `academico`; opcional em `introdutorio`).

### 2. Gancho Concreto (Problema Real Antes da Teoria)

Abra com uma limitação concreta ou caso tangível do domínio — uma frase ambígua, um minicaso numérico, um documento histórico, um dilema filosófico, uma falha de *design*, um paradoxo econômico ou um *bug* prático — que faça o leitor sentir *por que* o conceito existe antes da primeira formalização.

### 3. Desenvolvimento Segmentado (Ciclos Curtos e Universais)

Evite longas paredes contínuas de texto ou álgebra. Organize o capítulo em **2 a 4 subetapas curtas**, mantendo a leitura dentro de 6–15 minutos:

1. **Intuição e caso mínimo:** exemplo concreto de menor escala possível em que o leitor enxerga cada detalhe. Ao usar uma analogia (especialmente em `callout` com `variant: "intuition"`), declare onde ela deixa de valer (Tall & Vinner).
2. **Representação visual, editorial ou interativa** *(quando esclarece)*: integre `diagram` (`mermaid`, `svg_asset`, `image_asset` ou `react_component`), `figure` (com *Lightbox*, `layout: split` ou `hotspots`), `gallery` (`grid`, `carousel`, `compare`), `timeline`, `chart`, `interactive_lab` (sempre com `predict_prompt` e `fallback_summary`) ou `animation` (`engine: manim_video | react_animation`) diretamente junto à passagem explicada.
3. **Modelo ou formalização sem saltos:** apresente definições, regras, equações (`formula`) ou caixas formais (`callout` com `variant: "definition" | "theorem" | "proposition"`). Quando houver demonstração, coloque-a no campo opcional **`callout.proof`** (`proof` é um campo de `callout`, não um valor de `variant`). É **proibido pular passagens** com *“é imediato ver que...”*.
4. **Exemplos trabalhados focados (`worked_example`):** inclua **1 a 2 `worked_example` bem escolhidos no capítulo** (0–1 em `introdutorio`) imediatamente após os conceitos procedurais, analíticos ou demonstráveis mais importantes — **nunca** force um `worked_example` mecânico em toda subetapa.
   - **Universalidade fora de *Science, Technology, Engineering, and Mathematics* (STEM):** em Humanidades, Ciências Sociais, Direito, Economia qualitativa ou *Design*, o `worked_example` assume formas equivalentes rigorosas — como análise guiada de uma fonte primária trazida em `quote`, reconstrução passo a passo de um argumento filosófico (premissas → inferência → objeção), crítica estruturada de uma peça de *design* ou decomposição de um estudo de caso econômico.
   - **Diferença entre *fading* no exemplo e *fading* no exercício:** usar `steps[].faded: true` + `prompt` dentro de `worked_example` cria **prática guiada no meio da explicação** (o leitor completa o último passo antes de seguir a leitura); já `exercise` com `level: "fading"` é um **exercício dedicado de completamento** na seção final de exercícios.

### 4. *Checkpoints* Rápidos (`checkpoint`) e Antídoto contra Ilusão de Competência

- Insira **1 a 2 *checkpoints* rápidos (`checkpoint`) por capítulo**, logo após ideias-chave, com a resposta em painel recolhido por padrão no leitor web.
- Em todo `interactive_lab`, utilize `predict_prompt` para obrigar o leitor a formular uma hipótese testável **antes** de mover controles ou revelar resultados.
- **Regra anti-ilusão de competência (obrigatória em todos os domínios, vital em áreas não STEM):** jamais use perguntas vagas de autoverificação passiva (*“você entendeu o conceito X?”*). Todo `checkpoint` e todo `exercise` conceitual deve exigir um **compromisso falsificável** — prever um resultado, diagnosticar uma falácia ou erro oculto, classificar um caso de borda, reconstruir uma premissa implícita ou contrastar duas leituras concorrentes — e fornecer **critérios objetivos de autoavaliação** na resposta (*“sua resposta é satisfatória se distinguiu X de Y, apoiou-se na evidência W e evitou o equívoco Z”*).

### 5. Fronteiras, Armadilhas e Síntese (`callout`, `table`, `codewalk`)

- **Armadilhas e casos de borda (`callout` com `variant: "pitfall"`):** explicite onde a intuição falha, sob quais condições a regra ou analogia deixa de valer e quais são os erros clássicos.
- **Ponte prática (`codewalk`, quando aplicável ao domínio e perfil):** código limpo com `executable: true` (testado no *runtime*) ou `executable: false` (pseudocódigo explicitamente sinalizado), anotações ancoradas a linhas e rastreamento de *shapes*/tipos.
- **Síntese comparativa (`table`, quando houver alternativas):** tabela direta de *trade-offs*, pressupostos e critérios de decisão.

### 6. Exercícios Graduados e Intercalados (`exercise`)

Os exercícios progridem em complexidade cognitiva, cobram **apenas o que o capítulo (e seus pré-requisitos) preparou** e usam exclusivamente os **8 valores literais de `exercise.level`** definidos em [BLOCK_SCHEMA.md](BLOCK_SCHEMA.md):

| Valor literal (`exercise.level`) | Papel pedagógico | Quando usar |
|---|---|---|
| `warmup` | Aquecimento e aplicação direta a um caso pequeno e concreto. | Abertura da lista de exercícios para consolidar o mecanismo básico. |
| `fading` | Completamento (*backward fading*) na seção de exercícios: passos iniciais dados, o leitor conclui e interpreta. | Transição suave após `warmup`, especialmente em `pratico` e `academico`. |
| `application` | Aplicação a cenário realista, estudo de caso novo, comparação ou interpretação fundamentada. | Todos os perfis (central em `introdutorio` e em áreas não STEM). |
| `engineering` | Implementação por contrato, projeto arquitetural, experimento controlado ou construção prática. | Perfil `pratico` e domínios de engenharia/computação em `academico`. |
| `diagnosis` | Depuração de *bug*, identificação de falácia argumentativa, falha em prova ou construção de contraexemplo. | Todos os perfis; excelente para combater ilusão de competência. |
| `proof` | Demonstração formal, derivação rigorosa ou justificação dedutiva completa sem saltos. | Perfil `academico` (e pontualmente em `pratico` quando o contrato exigir). |
| `interleaved` | Síntese intercalada (*interleaving*): combina o capítulo atual com conceitos de capítulos anteriores para treinar escolha de ferramenta. | A partir de `cap02` e distribuído ao longo de cada Parte. |
| `guiding` | Pergunta orientadora sobre temas de capítulos futuros, sem expectativa de resposta imediata (dispensa `hint` e `solution`). | Em `cap00` ou como gancho explícito para capítulos posteriores. |

> **Regra contra *spoilers* obrigatória:** todo exercício (exceto `level: "guiding"`) mantém **`exercise.hint`** e **`exercise.solution`** **estritamente colocalizados** dentro do próprio bloco `exercise`, em camadas separadas e recolhidas por padrão na interface web — **nunca** em página separada de soluções. Isso garante tentativa genuína com apoio gradual e revisão imediata sem quebra de contexto.

### 7. Fechamento e Ponte para o Próximo Capítulo (`references`)

Encerre em 1 parágrafo curto sintetizando **o que o leitor agora consegue fazer ou compreender** e **qual nova limitação ou pergunta abre o próximo capítulo**.

- **Último capítulo do livro:** em vez de abrir um capítulo seguinte, encerra com uma síntese integradora da jornada completa e aponta caminhos sólidos de aprofundamento ou pesquisa.
- **Referências (`references`):** inclua o bloco `references` ao final sempre que o capítulo citar fontes externas (`[@chave]`) ou indicar leituras verificadas de `references.yaml`. Quando um capítulo totalmente autocontido não utilizar citações externas, o bloco `references` é dispensado.

### Uso Pedagógico dos Blocos Editoriais e de Dados (`figure`, `gallery`, `timeline`, `chart`)

Os quatro blocos editoriais e quantitativos ampliam a ciência cognitiva da plataforma tanto para Ciências Exatas e Engenharia quanto para Humanidades, História, Economia e *Design*:

- **`figure` com `hotspots` (leitura guiada e *signaling*):** imagens ricas — documentos de arquivo, pinturas, mapas históricos, plantas urbanas, interfaces ou diagramas técnicos — facilmente geram sobrecarga visual para o iniciante. Use `hotspots` numerados (idealmente **3 a 6 pontos**) para aplicar o princípio de sinalização (*signaling*, Mayer) e conduzir o olhar na ordem exata do argumento, explicando cada detalhe *in situ* sem *split-attention*. Quando a leitura exigir comentário contínuo ao lado da imagem, prefira `layout: "split"` com `body`; e conte com o *Lightbox* nativo para inspeção detalhada sem quebrar o ritmo da página.
- **`gallery` no modo `compare` (contraste imediato antes/depois):** quando a compreensão depender de perceber **o que mudou entre dois estados** no mesmo enquadramento — transformações urbanas, fronteiras cartográficas, restaurações, evolução de um *layout* em *Design* ou o efeito de um hiperparâmetro/algoritmo sobre uma distribuição —, use `gallery` com `mode: "compare"` (exatamente 2 itens alinhados). A manipulação direta da divisória exige comparação ativa; reserve `mode: "grid"` para pranchas de classificação simultânea e `mode: "carousel"` para séries visuais sequenciais.
- **`timeline` (andaime temporal sem muro de datas):** em vez de despejar parágrafos densos cheios de anos que sobrecarregam a memória de trabalho, use `timeline` como **andaime temporal** (*temporal scaffolding*): escreva `summary` em 1–2 frases causais (o que mudou e por quê), desloque contexto aprofundado ou debate historiográfico para `details` (colapsável sob demanda), rotule fases com `tag` e ancore cada marco verificável a uma fonte em `references.yaml` via `cite`.
- **`chart` (alfabetização quantitativa situada):** sempre que um argumento depender de tendência, ponto de inflexão, comparação de séries ou assíntota, prefira `chart` (`line`, `bar` ou `area`) em vez de deixar o leitor imaginar a curva a partir de números dispersos na prosa. Use `annotations` diretamente nos eixos `x` e `y` para marcar eventos históricos, reformas econômicas ou limiares teóricos no próprio ponto do dado (zero *split-attention*), e declare sempre `source` (fonte empírica verificada ou rótulo explícito de cálculo sintético).

---

## 4. Padrão de Soluções e Autoestudo (4 Partes Universais)

Soluções telegráficas destroem o autoestudo. Toda solução completa — sempre colocalizada em `exercise.solution` e recolhida por padrão na interface web — organiza-se em **4 campos literais**, calibrados ao domínio e ao perfil do livro:

1. **Estratégia (`solution.strategy`):** a ideia central e o porquê da escolha do método em 1–2 frases.
2. **Resolução passo a passo (`solution.steps`):** todas as passagens abertas e sem saltos — seja álgebra, código/algoritmo, reconstrução argumentativa, evidência documental (ex.: análise de `quote`) ou comparação estruturada.
   - **Verificação computacional:** sempre que houver cálculos numéricos ou código, o resultado deve ser **100% verificado no *runtime* da linguagem adotada (`executable: true`) ou em *script* de verificação em `books/<slug>/verification/`**.
   - **Autoavaliação conceitual:** em exercícios discursivos ou não STEM, inclua critérios objetivos que permitam ao autodidata julgar se sua resposta atingiu o padrão esperado.
3. **Verificação de sanidade (`solution.sanity_check`):** checagem independente de correção — unidades, casos extremos, dimensões, testes de aceitação, **contraexemplo histórico ou conceitual, ou critério explícito de qualidade/consistência**.
4. ***Insight* / Ponte (`solution.insight`):** a lição duradoura que o exercício revela e como ela se conecta ao restante da Parte ou do livro.

> **Obrigatoriedade por perfil:** `strategy` e `steps` são sempre obrigatórios em todo `exercise` com `level != "guiding"`. Os campos `sanity_check` e `insight` são **obrigatórios em `pratico` e `academico` (exceto em `level: "warmup"`)** e **recomendados (opcionais) em `introdutorio`**.

---

## 5. Checklist de Aprovação Pedagógica (Para Agentes Revisores)

Nenhum capítulo está pronto para publicação se falhar em qualquer critério abaixo:

- [ ] **Sem inversão pedagógica:** nenhum conceito, símbolo ou ferramenta foi exigido antes de ser ensinado (ou listado explicitamente em `chapter_contract.prerequisites`).
- [ ] **Imagem antes da definição e limites explícitos:** toda formalização relevante foi precedida por motivação concreta ou visual, e toda analogia declara onde deixa de valer (Tall & Vinner).
- [ ] **Segmentação e orçamento saudáveis:** capítulo focado em **6–15 min de leitura** (separado do tempo de prática), com 1–2 `worked_example` bem posicionados (0–1 em `introdutorio`) e 1–2 `checkpoint` de recuperação ativa.
- [ ] **Antídoto contra ilusão de competência:** todo `checkpoint` e exercício conceitual exige compromisso falsificável e apresenta critérios objetivos de autoavaliação na resposta.
- [ ] **Zero *split-attention* e previsão ativa:** diagramas, figuras (`figure` com `hotspots`), galerias (`gallery`), gráficos (`chart` com `annotations`), linhas do tempo (`timeline`), fórmulas e código trazem rótulos/anotações junto ao elemento explicado; todo `interactive_lab` traz `predict_prompt` e `fallback_summary`.
- [ ] **Coerência texto ↔ exercícios e soluções colocalizadas:** cada exercício tem respaldo completo no capítulo, usa um dos 8 `exercise.level` literais, mantém `hint` e `solution` colocalizados e recolhidos por padrão (nunca em página separada) e segue as regras de `cap00` (`guiding`), `cap01` e intercalação (`interleaved` a partir de `cap02`).
- [ ] **Calibração ao perfil e *scaffolding*:** tom, carga da Seção 2, nível de apoio (Efeito de Reversão da Expertise) e obrigatoriedade de `key_terms`, `sanity_check` e `insight` batem com o perfil definido no `SPEC.md`.
- [ ] **Verificação real e honestidade epistemológica:** todo cálculo numérico e trecho executável foi validado no *runtime* (`executable: true`) ou em `books/<slug>/verification/`; nenhum fato ou referência foi inventado.
