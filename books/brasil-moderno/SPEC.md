# SPEC — Formação Econômica e Política do Brasil Moderno (`brasil-moderno`)

- **Slug (`slug`):** `brasil-moderno`
- **Volume na Estante (`volume`):** `"06"`
- **Título (`title`):** Formação Econômica e Política do Brasil Moderno
- **Subtítulo (`subtitle`):** Do Ciclo Cafeeiro e da Industrialização ao Plano Real, à Democracia de 1988 e aos Impasses do Século XXI
- **Descrição curta — Estante (`description`):** Um tratado acadêmico e interativo sobre a formação econômica, institucional e política do Brasil contemporâneo — da Abolição tardia e da economia cafeeira à industrialização, à megainflação, ao Plano Real, à Constituição de 1988 e aos desafios estruturais do século XXI.
- **Domínio / Área (`domain`):** História e Economia Política
- **Coletânea (`collection`, opcional):** `historia-sociedade`
- **Ordem na coletânea (`collection_order`, opcional):** `2`
- **Tags (`tags`):** `["Brasil", "História Econômica", "Economia Política", "Ciência Política", "Macroeconomia", "Desenvolvimento"]`
- **Perfil de Tom e Densidade (`profile`):** `academico` *(ver [`chapter-author/SKILL.md`](../../.agents/skills/chapter-author/SKILL.md))*
- **Exceções pontuais de perfil (`profile_override`, opcional):** Nenhuma (todos os capítulos seguem o perfil `academico`, combinando rigor historiográfico, analítico e quantitativo com clareza didática ativa e intuição prévia).
- **Idioma (`language`):** Português Brasileiro (`pt-BR`, Novo Acordo Ortográfico)
- **Status (`status`):** `publicado`
- **Versão (`version`):** `"1.0"`
- **Data de aprovação (Fase 0):** `2026-12-06`

---

## 1. Público-Alvo, Pré-Requisitos e Promessa do Livro

### Para quem é este livro
Estudantes universitários de Economia, Ciência Política, História, Direito e Relações Internacionais, analistas de políticas públicas, pesquisadores e leitores autodidatas que buscam compreender, sem caricaturas ideológicas nem atalhos superficiais, como o Brasil construiu sua economia industrial, seu Estado federativo e sua democracia — e por que enfrenta entraves persistentes de produtividade, desigualdade e rigidez fiscal no século XXI.

### Pré-requisitos explícitos (`prerequisites` — únicas coisas que o livro pode pressupor)
- Leitura crítica de textos analíticos, gráficos comparativos, variações percentuais e proporções elementares.
- Noções gerais de história contemporânea dos séculos XIX e XX (industrialização, Crise de 1929, Guerra Fria e globalização); *nenhum conhecimento prévio de história econômica brasileira ou macroeconomia avançada é pressuposto — todo conceito institucional, monetário, fiscal e demográfico é construído do zero antes de ser aplicado.*

### Promessa central (o que o leitor será capaz de fazer ao terminar)
1. **Explicar o arco histórico-institucional do Brasil moderno (1888–presente):** conectar a Abolição tardia, o ciclo cafeeiro e a República Oligárquica à construção do Estado nacional na Era Vargas, às reformas do regime militar, à redemocratização de 1988 e à estabilidade monetária do Plano Real.
2. **Analisar quantitativa e formalmente os mecanismos macroeconômicos e fiscais brasileiros:** modelar e verificar em Python a defesa da renda cafeeira, a inflação inercial e a engenharia da Unidade Real de Valor (URV), a dinâmica da dívida pública ($\Delta b_t$), a incidência tributária sobre a curva de Lorenz/Gini, a decomposição do crescimento (Produtividade Total dos Fatores — PTF) e a transição demográfica.
3. **Avaliar criticamente debates abertos sob pluralismo interpretativo:** confrontar evidências e escolas concorrentes (estruturalista/desenvolvimentista, ortodoxa/institucionalista e ciência política positiva) em temas controversos como o “Milagre” e a desigualdade (Langoni vs. Fishlow), o II Plano Nacional de Desenvolvimento (II PND), a crise de 2014–2016, a desindustrialização precoce e os cenários até 2050.

---

## 2. Escopo, Fronteiras e Voz Editorial

### O que ENTRA em profundidade
- **Parte I — Herança Estrutural, Café e República Oligárquica (1888–1930):** Abolição tardia sem integração fundiária/educacional, transição para o trabalho assalariado e imigração subsidiada, economia cafeeira, Encilhamento, *Funding Loan* de 1898, Convênio de Taubaté (1906), federalismo oligárquico, coronelismo, tenentismo e o colapso de 1929–1930.
- **Parte II — Era Vargas, Estado Nacional e Industrialização (1930–1964):** Revolução de 1930, mecanismo de defesa da renda de Celso Furtado e deslocamento do centro dinâmico, Estado Novo, Departamento Administrativo do Serviço Público (DASP), Consolidação das Leis do Trabalho (CLT) e cidadania regulada, Companhia Siderúrgica Nacional (CSN) e Vale do Rio Doce, democracia de 1945–1964, Plano de Metas de Juscelino Kubitschek (JK), tripé industrial, estrangulamento externo, Reformas de Base e ruptura de 1964.
- **Parte III — Regime Militar, “Milagre” e Crise da Dívida (1964–1985):** Programa de Ação Econômica do Governo (PAEG), criação do Banco Central do Brasil (BCB), reforma tributária e correção monetária, Fundo de Garantia do Tempo de Serviço (FGTS), “Milagre Econômico”, Ato Institucional n.º 5 (AI-5), debate Langoni vs. Fishlow sobre desigualdade, II PND (“marcha forçada”) e choques do petróleo, choque de juros de Paul Volcker (1979), crise da dívida externa, década perdida e abertura política.
- **Parte IV — Constituição de 1988, Megainflação e Plano Real (1985–2002):** Assembleia Constituinte e pacto social de 1988, Sistema Único de Saúde (SUS), federalismo fiscal e presidencialismo de coalizão (Abranches; Figueiredo & Limongi), anatomia da megainflação e indexação inercial, fracasso dos planos heterodoxos (Cruzado, Bresser, Verão, Collor), Plano Real em 3 etapas (Programa de Ação Imediata — PAI — e Fundo Social de Emergência — FSE — $\to$ URV/Larida $\to$ Real), abertura comercial, privatizações, crise cambial de 1999, Tripé Macroeconômico e Lei de Responsabilidade Fiscal (LRF, 2000).
- **Parte V — Ciclo das Commodities, Inclusão Social e a Grande Recessão (2003–2019):** Efeito China e *boom* das *commodities*, valorização do salário mínimo e transferências focalizadas, queda da pobreza e do Gini simultânea à estagnação da PTF, resposta à crise global de 2008, Nova Matriz Econômica (NME), expansão do Banco Nacional de Desenvolvimento Econômico e Social (BNDES) e deterioração fiscal, recessão de 2014–2016 e crise política, reformas (Emenda Constitucional n.º 95 — Teto de Gastos, Reforma Trabalhista e Reforma da Previdência de 2019), regressividade tributária e economia política da rigidez orçamentária.
- **Parte VI — Desafios Estruturais do Brasil no Século XXI:** produtividade e desindustrialização precoce, agronegócio de alta tecnologia e “Custo Brasil”, educação básica, capital humano, desigualdade racial e regional, transição demográfica acelerada (Censo 2022 e projeções até 2070), pandemia de COVID-19, Novo Arcabouço Fiscal (Lei Complementar n.º 200/2023), Reforma Tributária com Imposto sobre Valor Agregado (IVA) dual (Emenda Constitucional n.º 132/2023), taxa neutra de juros estruturalmente elevada, transição energética, Amazônia, inserção geopolítica multipolar (Estados Unidos da América — EUA —, China e Mercosul) e cenários estruturais até 2050.

### O que FICA FORA (e para onde aponta, se houver outro livro na Estante)
- **História colonial e imperial detalhada (1500–1887):** engenhos açucareiros, mineração setecentista e Primeiro/Segundo Reinados são retomados no `cap01` apenas como herança fundiária, escravista e fiscal; a narrativa detalhada inicia em 1888.
- **Teoria monetária avançada de bancos centrais internacionais e modelos estocásticos de equilíbrio geral dinâmico (DSGE):** o livro apresenta identidades fiscais, inflação inercial, curva de Phillips e regime de metas aplicados ao caso brasileiro; o tratamento geral de política monetária comparada vive no Volume 07 (`macroeconomia-bancos-centrais`).
- **História da China interna e geopolítica asiática detalhada:** a ascensão chinesa entra no `cap16` e no `cap23` por seus canais comerciais e financeiros sobre o Brasil; o estudo completo da China moderna vive no Volume 02 (`china-moderna`).
- **História cultural, literária e esportiva autônoma:** movimentos culturais entram apenas quando esclarecem disputas políticas ou transformações sociais e institucionais.

### Fio condutor, voz editorial e convenções narrativas
- **Fio condutor — Os 3 Eixos de Tensão Recorrentes:** do `cap00` ao `cap23`, toda virada histórica brasileira é analisada pelo cruzamento de **três tensões estruturais persistentes**:
  1. **Construção do Estado e capacidade fiscal:** como financiar bens públicos, estabilizar a moeda e coordenar uma federação continental sem cair em captura distributiva ou dominância fiscal;
  2. **Inserção externa e produtividade:** como transitar de vantagens comparativas primárias (café, minério, soja, petróleo) para ganhos sustentados de produtividade industrial, tecnológica e de serviços sem sofrer estrangulamento cambial ou desindustrialização precoce;
  3. **Cidadania e desigualdade:** como ampliar direitos civis, políticos e sociais em uma sociedade marcada pela herança escravista, pela concentração fundiária/tributária e pela heterogeneidade regional.
- **Pessoa do discurso e registro:** 1.ª pessoa do plural inclusiva (“analisamos”, “verificamos”, “confrontamos”) na exposição; imperativo direto em *checkpoints* e exercícios (“calcule”, “diagnostique”, “compare”, “avalie”); prosa acadêmica límpida, rigorosa e acessível ao autodidata.
- **Pluralismo interpretativo obrigatório ([`chapter-author/SKILL.md`](../../.agents/skills/chapter-author/SKILL.md)):** em debates abertos — raízes da industrialização pós-1930, causas da desigualdade no “Milagre” (Langoni vs. Fishlow), mérito do II PND (Castro & Souza vs. críticas ortodoxas), balanço da NME e da recessão 2014–2016 (Laura Carvalho vs. Marcos Mendes e diagnósticos fiscais), causas da desindustrialização e nível estrutural dos juros — o livro separa claramente fatos empíricos verificados de interpretações concorrentes, explicita pressupostos e evita qualquer panfletarismo.
- **Analogias centrais aprovadas (com limites explícitos segundo Tall & Vinner):**
  - Inflação inercial por reajustes dessincronizados como **“escada rolante em que cada categoria sobe um degrau em meses diferentes”** (limite: explica o componente inercial, mas não substitui choques fiscais, cambiais ou de oferta que elevam o patamar da escada).
  - Orçamento público rígido sob coalizões fragmentadas como **“condomínio com despesas vinculadas que crescem acima da receita”** (limite: diferente de um condomínio ou família, o Estado emite moeda soberana, tributa e afeta o próprio PIB que determina sua receita — jamais confundir finanças públicas com orçamento doméstico).
  - Transição demográfica como **“janela de oportunidade etária que se fecha em câmera lenta”** (limite: demografia não é destino mecânico; educação, formalização e PTF determinam quanto do envelhecimento se traduz em estagnação ou prosperidade).
- **Analogias proibidas e armadilhas conceituais:**
  - Proibido equiparar o orçamento federal ao orçamento doméstico familiar sem explicitar soberania monetária, efeito multiplicador e dinâmica da razão dívida/PIB.
  - Proibido atribuir um processo multifatorial (ex.: inflação de 1980–1994, queda da desigualdade nos anos 2000 ou recessão de 2014–2016) a uma única causa monocausal sem apresentar hipóteses concorrentes.
  - Proibido usar anacronismos (ex.: julgar a Primeira República ou o PAEG por categorias institucionais contemporâneas sem situar as restrições da época).

---

## 3. Identidade Visual na Estante (`book.yaml` + `assets/cover.jpg` e `assets/cover.svg`)

- **`cover_bg`:** `#114b54` *(azul-petróleo editorial profundo)*
- **`cover_ink`:** `#f4f8f7` *(branco-mineral suave — contraste $\approx 9{,}2:1$ sobre `cover_bg`)*
- **`cover_accent`:** `#f0cf88` *(ouro-âmbar luminoso — contraste $\approx 6{,}6:1$ sobre `cover_bg`)*
- **`accent_light`:** `#0f5560` *(contraste $\approx 7{,}8:1$ no Claro `#f8f7f3` e $\approx 6{,}9:1$ no Sépia `#f2e7d3`)*
- **`accent_dark`:** `#78ced9` *(contraste $\approx 10{,}2:1$ no Escuro `#161717` e $\approx 9{,}2:1$ sobre `--surface` escuro `#1f2120`)*
- **`cover_image`:** `"assets/cover.jpg"` *(arte geométrica editorial 3:4 full-bleed gerada via `image-generator`, **zero texto embutido**, com terço superior e faixa inferior mais limpos/escuros para contraste tipográfico)*
- **`cover_svg`:** `"assets/cover.svg"` *(fallback vetorial geométrico minimalista)*
- **Conceito da arte da capa:** Composição geométrica editorial inspirada no modernismo construtivo brasileiro (arcos de Brasília, tramas ortogonais de planos de desenvolvimento e feixes curvos de transição estrutural) em azul-petróleo `#114b54` e ouro-âmbar `#f0cf88`, com total ausência de texto na imagem.

---

## 4. Arquitetura em Partes, Capítulos Atômicos e Grafo Acíclico Dirigido (DAG)

> **Regra anti-inversão:** Nenhum capítulo depende de conceito introduzido em capítulo de número maior (`dep < cap`). Todos os capítulos têm meta de **2.300 a 3.200 palavras** (`12–16 min` de leitura, sempre $\le 18\text{ min}$).

### Parte I (`parte-1`) — Herança Estrutural, Café e República Oligárquica (1888–1930)

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap00` | Prefácio e mapa da jornada: como ler a formação do Brasil moderno | 12 min | `—` | — | Apresentação das 6 Partes, dos 3 eixos de tensão recorrentes, do pluralismo metodológico, do diagrama DAG (`mapa-brasil-moderno.svg`) e de 2 perguntas orientadoras (`guiding`). |
| `cap01` | Abolição tardia, imigração, trabalho livre e a herança fundiária e fiscal | 14 min | `—` | `cap00` | Legado do sentido da colonização (Caio Prado Jr.), Lei de Terras (1850), Abolição sem integração (1888), imigração subsidiada e mercado de trabalho segmentado. |
| `cap02` | Economia cafeeira, Encilhamento, *Funding Loan* e o Convênio de Taubaté | 15 min | `—` | `cap01` | Dinâmica do complexo cafeeiro, crise monetária do Encilhamento (1890–1891), ajuste ortodoxo de Campos Sales/Murtinho (1898), valorização do café (1906) + `coffee-valorization-lab`. |
| `cap03` | Primeira República: federalismo oligárquico, coronelismo, tenentismo e 1929–1930 | 14 min | `—` | `cap01`, `cap02` | Constituição de 1891, política dos governadores, coronelismo (Victor Nunes Leal), dissidências urbanas e tenentismo, crise de 1929 e colapso oligárquico + `timeline`. |

### Parte II (`parte-2`) — Era Vargas, Estado Nacional e Industrialização (1930–1964)

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap04` | Revolução de 1930, defesa da renda e o deslocamento do centro dinâmico | 14 min | `—` | `cap02`, `cap03` | Coalizão de 1930, queima de estoques de café, mecanismo keynesiano ante litteram de Celso Furtado, debate historiográfico (Peláez/Versiani/Fishlow) + diagrama `defesa-renda-cafe-industria.svg`. |
| `cap05` | Estado Novo: centralização burocrática, DASP, CLT, corporativismo e indústria de base | 14 min | `—` | `cap04` | Constituição de 1937, reforma administrativa (DASP), estrutura sindical corporativista e CLT (1943), cidadania regulada (Wanderley Guilherme dos Santos), CSN e Vale do Rio Doce. |
| `cap06` | Democracia de 1945–1964, Plano de Metas de JK e o tripé industrial | 15 min | `—` | `cap04`, `cap05` | Redemocratização de 1946, segundo governo Vargas (BNDE, Petrobras), Instrução 113 da SUMOC, Plano de Metas (1956–1961), Brasília e o tripé Estado–capital estrangeiro–capital nacional. |
| `cap07` | Estrangulamento externo, aceleração inflacionária, Reformas de Base e a ruptura de 1964 | 14 min | `—` | `cap05`, `cap06` | Esgotamento do financiamento externo pós-JK, Plano Trienal (Celso Furtado), polarização das Reformas de Base, crise política do governo João Goulart e golpe de 1964 + `timeline`. |

### Parte III (`parte-3`) — Regime Militar, “Milagre” e Crise da Dívida (1964–1985)

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap08` | PAEG (1964–1967): reforma fiscal, Banco Central, correção monetária e FGTS | 15 min | `—` | `cap06`, `cap07` | Diagnóstico inflacionário de Campos e Bulhões, fórmula de arrocho salarial, criação do BCB e do SFH, reforma tributária de 1966, ORTN/correção monetária, FGTS + diagrama `arquitetura-paeg-1964.svg`. |
| `cap09` | O “Milagre Econômico”, o AI-5 e o debate Langoni vs. Fishlow sobre desigualdade | 15 min | `—` | `cap08` | Crescimento de dois dígitos (1968–1973), capacidade ociosa e crédito, fechamento político (AI-5), evolução da concentração de renda e confronto rigoroso Langoni (1973) vs. Fishlow (1972) + `chart`. |
| `cap10` | O II PND: “marcha forçada”, choques do petróleo e substituição de insumos básicos | 14 min | `—` | `cap08`, `cap09` | Primeiro choque do petróleo (1973), opção pelo endividamento externo em vez de ajuste recessivo, substituição em bens de capital e insumos básicos, debate Castro & Souza vs. críticos ortodoxos. |
| `cap11` | Choque de Volcker (1979), crise da dívida externa, década perdida e abertura política | 15 min | `—` | `cap09`, `cap10` | Segundo choque do petróleo e alta dos juros nos EUA (1979), moratória mexicana (1982), estatização da dívida externa, transferência líquida de recursos ao exterior, Diretas Já e transição negociada. |

### Parte IV (`parte-4`) — Constituição de 1988, Megainflação e Plano Real (1985–2002)

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap12` | Constituição de 1988: pacto social, SUS, federalismo fiscal e presidencialismo de coalizão | 15 min | `—` | `cap05`, `cap11` | Ampliação universal de direitos sociais e políticos, SUS e seguridade social, descentralização tributária, presidencialismo de coalizão (Abranches; Figueiredo & Limongi) + diagrama `pacto-1988-coalizao.svg`. |
| `cap13` | Anatomia da megainflação: indexação, inércia e os planos heterodoxos (1986–1992) | 15 min | `—` | `cap08`, `cap11`, `cap12` | Conflito distributivo, senhoriagem e inflação inercial, dinâmica de picos e vales salariais, análise comparativa dos planos Cruzado, Bresser, Verão e Collor I/II + `timeline` + `chart`. |
| `cap14` | O Plano Real (1993–1994): ajuste fiscal, engenharia da URV/Larida e fim da inércia | 15 min | `—` | `cap12`, `cap13` | Proposta Larida (Arida & Lara Resende, 1985), as 3 etapas (PAI/FSE $\to$ URV $\to$ Real — Bacha, 1995), quebra da inércia sem congelamento nem confisco + `engenharia-plano-real-urv.svg` + `timeline` das 9 moedas + `inertial-inflation-urv-lab`. |
| `cap15` | Abertura, privatizações, crise cambial de 1999, Tripé Macroeconômico e LRF | 15 min | `—` | `cap12`, `cap14` | Âncora cambial, reformas microeconômicas e privatizações, PROER, contágio asiático/russo e flutuação de 1999, consolidação do Tripé Macroeconômico e da LRF (2000) + `tripe-macroeconomico-lrf.svg` + `brazil-fiscal-debt-lab`. |

### Parte V (`parte-5`) — Ciclo das Commodities, Inclusão Social e a Grande Recessão (2003–2019)

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap16` | Efeito China, *boom* das *commodities*, inclusão social e estagnação da produtividade | 15 min | `—` | `cap15` | Transição política de 2002–2003 e manutenção do Tripé, choque de termos de troca via China, valorização do salário mínimo e Bolsa Família, queda do Gini/pobreza vs. estagnação da PTF + `chart` Gini. |
| `cap17` | Crise global de 2008, Nova Matriz Econômica, BNDES e deterioração fiscal | 15 min | `—` | `cap15`, `cap16` | Resposta anticíclica a 2008, inflexão de 2011–2014 (juros, câmbio, controle de tarifas, desonerações e expansão do BNDES), contabilidade criativa e debate entre escolas (Carvalho vs. Mendes/ortodoxia). |
| `cap18` | A Grande Recessão de 2014–2016, crise política e o ciclo de reformas (2016–2019) | 15 min | `—` | `cap12`, `cap17` | Choque de preços administrados, recessão acumulada de ~7% (2015–2016), *impeachment* de 2016, EC 95 (Teto de Gastos), Reforma Trabalhista (2017) e Reforma da Previdência (EC 103/2019) + `chart` PIB/DBGG. |
| `cap19` | Estrutura federativa, regressividade tributária e economia política da rigidez orçamentária | 15 min | `—` | `cap12`, `cap15`, `cap18` | Anatomia da carga tributária (peso do consumo indireto), despesas obrigatórias e vinculações constitucionais, emendas parlamentares e captura distributiva + `rigidez-orcamentaria-tributos.svg` + `brazil-inequality-tax-lab`. |

### Parte VI (`parte-6`) — Desafios Estruturais do Brasil no Século XXI

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap20` | Produtividade, desindustrialização precoce, agronegócio de alta tecnologia e “Custo Brasil” | 15 min | `—` | `cap16`, `cap19` | Contabilidade do crescimento brasileiro (1950–2024), debate sobre desindustrialização precoce (Oreiro & Feijó vs. ganhos de serviços/agro), Embrapa e fronteira agrícola, gargalos logísticos e regulatórios + `brazil-productivity-tfp-lab`. |
| `cap21` | Educação básica, capital humano, desigualdade racial/regional e transição demográfica | 15 min | `—` | `cap01`, `cap16`, `cap20` | Desempenho educacional e retornos de escolaridade, persistência das disparidades raciais e regionais, Censo 2022 e envelhecimento acelerado (pico populacional em ~2041) + `brazil-demographic-pension-lab`. |
| `cap22` | Pandemia, Novo Arcabouço Fiscal, Reforma Tributária (IVA dual) e juros estruturais elevados | 15 min | `—` | `cap15`, `cap18`, `cap19` | Choque fiscal da COVID-19 e Auxílio Emergencial, LC 200/2023 (Novo Arcabouço Fiscal), EC 132/2023 (CBS/IBS e *cashback*), autonomia do BCB e hipóteses sobre a taxa neutra de juros brasileira. |
| `cap23` | Transição energética, Amazônia, geopolítica multipolar e cenários para o Brasil até 2050 | 15 min | `—` | `cap16`, `cap20`, `cap21`, `cap22` | Matriz elétrica 87,9% renovável (EPE/BEN), economia da floresta e séries do PRODES/INPE (`chart`), triangulação comercial EUA–China–Mercosul–UE (`insercao-geopolitica-energia.svg`) e matriz de 4 cenários até 2050. |

### Apêndices Planejados (`appendices[]` em `book.yaml`)

| ID | Rótulo | Título | Conteúdo |
|---|---|---|---|
| `apendice-a` | Apêndice A | Cronologia Constitucional, Monetária (As 9 Moedas) e de Planos + Glossário Institucional | Linha do tempo das 7 Constituições brasileiras (`timeline`), tabela completa das 9 moedas e dos planos de estabilização, e glossário operacional de siglas e instituições (`list` `definition`). |
| `apendice-b` | Apêndice B | Identidades Macro-Fiscais, Séries Históricas Consolidadas e Guia de Fontes | Formulário comentado (dinâmica da dívida, contabilidade do crescimento, inflação inercial, índice de Gini), séries históricas consolidadas IBGE/IPEA/BCB e bibliografia completa (`include_all: true`). |
| `apendice-c` | Apêndice C | Laboratório Computacional em Python/NumPy: Decomposição, Inflação Inercial, Dívida e Gini | Quatro blocos `codewalk` (`executable: true`, Python 3.9 + NumPy) reproduzindo decomposição de Solow, simulação Cruzado vs. URV, trajetória dívida/PIB e curva de Lorenz/Gini (sem `reading_time_min` manual). |

---

## 5. Convenções Terminológicas, de Unidades e Técnicas

### 5.1 Bloco Universal
- **Termos estrangeiros:** em *itálico* na prosa (*commodities*, *trade-off*, *funding loan*, *cashback*, *impeachment*, *spread*, *overshooting*, *pass-through*, *boom*).
- **Siglas oficiais (expansão obrigatória na 1.ª ocorrência):** Produto Interno Bruto (PIB), Banco Central do Brasil (BCB), Instituto Brasileiro de Geografia e Estatística (IBGE), Instituto de Pesquisa Econômica Aplicada (IPEA), Índice Nacional de Preços ao Consumidor Amplo (IPCA), Dívida Bruta do Governo Geral (DBGG), Produtividade Total dos Fatores (PTF), Departamento Administrativo do Serviço Público (DASP), Consolidação das Leis do Trabalho (CLT), Companhia Siderúrgica Nacional (CSN), Superintendência da Moeda e do Crédito (SUMOC), Programa de Ação Econômica do Governo (PAEG), Obrigação Reajustável do Tesouro Nacional (ORTN), Fundo de Garantia do Tempo de Serviço (FGTS), Ato Institucional n.º 5 (AI-5), II Plano Nacional de Desenvolvimento (II PND), Sistema Único de Saúde (SUS), Programa de Ação Imediata (PAI), Fundo Social de Emergência (FSE), Unidade Real de Valor (URV), Lei de Responsabilidade Fiscal (LRF), Banco Nacional de Desenvolvimento Econômico e Social (BNDES), Nova Matriz Econômica (NME), Imposto sobre Valor Agregado (IVA), Contribuição sobre Bens e Serviços (CBS), Imposto sobre Bens e Serviços (IBS), Empresa de Pesquisa Energética (EPE), Instituto Nacional de Pesquisas Espaciais (INPE), Projeto de Monitoramento do Desmatamento na Amazônia Legal por Satélite (PRODES), Estados Unidos da América (EUA), União Europeia (UE).
- **Padrão numérico em PT-BR:** vírgula decimal na prosa e tabelas (`3,4%`, `0,504`, `R\$ 1.000`, e `$3{,}4\%$` no KaTeX); ponto para milhares em números inteiros $\ge 10.000$ (`27.772 km²`, `203.080.756`); ponto decimal restrito a código Python e dados estruturados YAML (`chart.series[].values`, `props`).
- **Tabela de símbolos centrais:**

| Símbolo / Termo | Significado adotado no livro | Escopo |
|---|---|---|
| `$Y, C, I, G, X, M$` | PIB real, consumo, investimento, gasto público, exportações e importações ($Y = C + I + G + X - M$). | Global |
| `$b_t, s_t, r, g$` | Razão dívida pública/PIB ($b_t$), resultado primário/PIB ($s_t$), taxa de juros real ($r$) e crescimento real do PIB ($g$). | Partes III–VI (`cap11`, `cap15`, `cap18`, `cap22`) |
| `$\pi_t, \pi_t^e$` | Inflação efetiva e inflação esperada/inercial no período $t$. | Partes III–IV (`cap08`, `cap13`, `cap14`) |
| `$g_Y, g_K, g_L, g_A, \alpha$` | Decomposição de Solow ($g_Y = g_A + \alpha g_K + (1 - \alpha) g_L$), com participação do capital $\alpha = 0{,}40$. | Partes V–VI (`cap16`, `cap20`, `apendice-b`, `apendice-c`) |
| `$G \in [0, 1]$` | Coeficiente de Gini de concentração de renda (área entre a reta de igualdade e a curva de Lorenz). | Partes III, V e VI (`cap09`, `cap16`, `cap19`, `apendice-c`) |
| `$\text{TFT}, \text{RDI}$` | Taxa de Fecundidade Total e Razão de Dependência Idosa ($\text{Pop}_{65+} / \text{Pop}_{15\text{–}64}$). | Parte VI (`cap21`) |

### 5.2 Bloco STEM, Código e Verificação Computacional
- **Linguagem de `codewalk`:** Python 3.9 + NumPy 2.0 no `apendice-c` (`executable: true`); capítulos narrativos usam fórmulas KaTeX, exemplos trabalhados, gráficos `chart` e *labs* React.
- ***Runner* de verificação computacional:** `python3` (Python 3.9.6 + NumPy 2.0.2 — **proibido** usar sintaxe `X | Y` de Python 3.10+; usar `Optional`/`Union` de `typing`) em `books/brasil-moderno/verification/capXX_verify.py`, executado via `npm --prefix app run verify-book -- brasil-moderno`.
- **Prefixo obrigatório de IDs:** todo ID de bloco começa com `capXX-` ou `apendice-X-` (ex.: `cap14-eq-urv`, `cap14-ex-01`, `cap14-diag-engenharia-plano-real`).

---

## 6. Contratos Congelados de Mídia Viva, Editorial e Dados

### 6.1 Diagramas SVG (`diagram`, `engine: "svg_asset"`)

| ID do Bloco | Capítulo | `src` | O que deve mostrar (zero *split-attention*, variáveis CSS dos 3 temas) |
|---|---|---|---|
| `cap00-diag-mapa-brasil-moderno` | `cap00` | `assets/diagrams/mapa-brasil-moderno.svg` | DAG das 6 Partes (1888 $\to$ 1930 $\to$ 1964 $\to$ 1988/1994 $\to$ 2003 $\to$ 2050) cruzado pelos 3 eixos de tensão (Estado/Fiscal, Inserção/Produtividade, Cidadania/Desigualdade). |
| `cap04-diag-defesa-renda` | `cap04` | `assets/diagrams/defesa-renda-cafe-industria.svg` | Circuito da defesa da renda de Furtado (1930): queda externa do café $\to$ desvalorização cambial + compra/queima de estoques $\to$ manutenção da renda interna $\to$ encarecimento de importados $\to$ rentabilidade relativa da indústria doméstica. |
| `cap08-diag-arquitetura-paeg` | `cap08` | `assets/diagrams/arquitetura-paeg-1964.svg` | Arquitetura institucional do PAEG (1964–1967): 4 pilares interligados (Sistema Financeiro/BCB + SFH, Reforma Tributária ICM/IPI, Correção Monetária/ORTN e Mercado de Trabalho/FGTS + fórmula salarial). |
| `cap12-diag-pacto-1988` | `cap12` | `assets/diagrams/pacto-1988-coalizao.svg` | Dupla engrenagem da Constituição de 1988: (A) Federalismo fiscal e seguridade (União, estados, municípios, FPE/FPM, SUS/Previdência) e (B) Presidencialismo de coalizão (poderes de agenda do Executivo + colégio de líderes + base multipartidária). |
| `cap14-diag-engenharia-plano-real` | `cap14` | `assets/diagrams/engenharia-plano-real-urv.svg` | Fluxo em 3 etapas do Plano Real (1993–1994): Etapa 1 (PAI + FSE — ajuste fiscal prévio) $\to$ Etapa 2 (URV — unidade de conta sincronizando salários e preços sem congelamento) $\to$ Etapa 3 (1.º de julho de 1994 — emissão do Real e queda da inércia). |
| `cap15-diag-tripe-lrf` | `cap15` | `assets/diagrams/tripe-macroeconomico-lrf.svg` | Triângulo estrutural do Tripé Macroeconômico de 1999 (Metas de Inflação/Selic + Câmbio Flutuante + Metas de Resultado Primário) assentado sobre a base legal da LRF (2000). |
| `cap19-diag-rigidez-orcamento` | `cap19` | `assets/diagrams/rigidez-orcamentaria-tributos.svg` | Esquema em dois painéis: (A) Composição regressiva da arrecadação brasileira (bens e serviços vs. renda/patrimônio) e (B) Pirâmide de rigidez do orçamento federal (despesas obrigatórias/vinculadas comprimindo o investimento discricionário). |
| `cap23-diag-insercao-energia` | `cap23` | `assets/diagrams/insercao-geopolitica-energia.svg` | Esquema geoeconômico e energético: matriz elétrica brasileira (87,9% renovável — hidrelétrica, eólica, solar, biomassa) conectada aos fluxos assimétricos de comércio e investimento com China, EUA, UE e Mercosul. |

### 6.2 Laboratórios Interativos React (`interactive_lab` em `app/src/widgets/brasil-moderno/`)

| ID do Bloco | Capítulo | `widget` (Registry ID) | Export TS | Contrato de `props` (Zod `.strict()`) | Controles & Comportamento |
|---|---|---|---|---|---|
| `cap02-lab-valorizacao-cafe` | `cap02` | `coffee-valorization-lab` | `coffeeValorizationLabWidget` | `{ externalPriceDropPct: number (0..70, def 45), exchangeDevaluationPct: number (0..60, def 35), govtStockPurchasePct: number (0..60, def 30), importPropensity: number (0.1..0.45, def 0.25) }` | *Sliders* de queda externa do café, desvalorização cambial, compra pública de estoques e propensão a importar + *presets* (“Sem Intervenção”, “Convênio de Taubaté 1906”, “Defesa da Renda 1930–33”); exibe renda em moeda nacional, preço relativo dos importados e multiplicador interno. |
| `cap14-lab-inflacao-urv` | `cap14` | `inertial-inflation-urv-lab` | `inertialInflationUrvLabWidget` | `{ regime: "freeze_cruzado" \| "urv_real" (def "urv_real"), initialMonthlyInflationPct: number (10..50, def 40), wageResetCycleMonths: int (3..12, def 6), fiscalAnchorCredibility: number (0..100, def 80) }` | Comparador interativo entre congelamento (Plano Cruzado: picos/vales salariais, defasagem de preços relativos, escassez e repique) e sincronização via URV (Plano Real: alinhamento real e queda abrupta da inflação mensal). |
| `cap15-lab-dinamica-divida` | `cap15` | `brazil-fiscal-debt-lab` | `brazilFiscalDebtLabWidget` | `{ initialDebtGdpPct: number (40..110, def 76), realInterestRatePct: number (1..12, def 6.5), realGdpGrowthPct: number (-2..6, def 2.2), primaryBalanceGdpPct: number (-4..5, def 0.5) }` | Simulador de 15 anos da DBGG/PIB ($\Delta b_t = \frac{r-g}{1+g}b_{t-1} - s_t$), superávit estabilizador $s^*$ e *presets* (“Tripé 2003–2008”, “Crise 2015–2016”, “Cenário Atual”). |
| `cap19-lab-tributacao-gini` | `cap19` | `brazil-inequality-tax-lab` | `brazilInequalityTaxLabWidget` | `{ regime: "status_quo" \| "dual_vat_cashback" \| "progressive_ir" (def "status_quo"), indirectTaxSharePct: number (20..65, def 48), cashbackTargetPct: number (0..100, def 0), topIncomeEffectiveRatePct: number (5..35, def 12) }` | Curva de Lorenz pré e pós-tributos/transferências, incidência efetiva por décimo de renda, coeficiente de Gini e comparação entre sistema regressivo atual, IVA dual + *cashback* e maior progressividade na renda. |
| `cap20-lab-produtividade-ptf` | `cap20` | `brazil-productivity-tfp-lab` | `brazilProductivityTfpLabWidget` | `{ periodPreset: "1950_1980" \| "1981_2002" \| "2003_2024" \| "2025_2050" (def "2003_2024"), capitalGrowthPct: number (0..10, def 2.4), laborGrowthPct: number (-1..4, def 1.2), tfpGrowthPct: number (-1.5..3.5, def 0.2) }` | Contabilidade do crescimento de Solow ($g_Y = g_A + 0{,}4 g_K + 0{,}6 g_L$), decomposição em barras empilhadas e projeção de convergência da renda *per capita* até 2050. |
| `cap21-lab-demografia-previdencia` | `cap21` | `brazil-demographic-pension-lab` | `brazilDemographicPensionLabWidget` | `{ year: int (1980..2070, def 2025), fertilityScenario: "low" \| "ibge_base" \| "recovery" (def "ibge_base"), effectiveRetirementAge: int (55..68, def 62), formalityRatePct: number (45..85, def 61) }` | Estrutura etária 1980–2070 calibrada ao IBGE (Censo 2022/Revisão 2024), razão de dependência idosa, razão contribuintes/beneficiário e gasto previdenciário estimado (% PIB). |

### 6.3 Cronologias (`timeline`) e Gráficos Declarativos (`chart`)

| ID do Bloco | Capítulo | Bloco | Escopo & Fonte Verificada |
|---|---|---|---|
| `cap03-timeline-primeira-republica` | `cap03` | `timeline` | Marcos de 1888 a 1930 (`fausto2019historia`, `leal1948coronelismo`, `abreu2014ordem`). |
| `cap07-timeline-democracia-1945-1964` | `cap07` | `timeline` | Marcos políticos e econômicos de 1945 a 1964 (`fausto2019historia`, `giambiagi2016economia`). |
| `cap09-chart-milagre-pib-inflacao` | `cap09` | `chart` | Crescimento real do PIB e inflação anual (1964–1974 — IBGE/IPEADATA, `ipeadata2026`). |
| `cap13-timeline-planos-heterodoxos` | `cap13` | `timeline` | Planos Cruzado (1986), Bresser (1987), Verão (1989), Collor I (1990) e Collor II (1991) (`franco2017moeda`, `giambiagi2016economia`). |
| `cap13-chart-megainflacao-ipca` | `cap13` | `chart` | IPCA anual em marcos selecionados (1980–1996 — IBGE, `ibge2024series`). |
| `cap14-timeline-nove-moedas` | `cap14` | `timeline` | As 9 moedas oficiais do Brasil (Réis ao Real — `franco2017moeda`, `bcb2026estatisticas`). |
| `cap16-chart-gini-brasil` | `cap16` | `chart` | Evolução do índice de Gini (PNAD Contínua 2012–2024 — IBGE, `ibge2024series`). |
| `cap18-chart-pib-dbgg` | `cap18` | `chart` | Crescimento anual do PIB (2011–2024, IBGE) e DBGG (% PIB, 2013–2024, BCB — `ibge2024series`, `bcb2026estatisticas`). |
| `cap23-chart-desmatamento-prodes` | `cap23` | `chart` | Taxa anual de desmatamento na Amazônia Legal (2004–2024 em km² — INPE/PRODES, `inpe2024prodes`). |
| `apendice-a-timeline-constituicoes` | `apendice-a` | `timeline` | As 7 Constituições brasileiras e reformas estruturais (1824–2023 — `fausto2019historia`, `brasil1988constituicao`, `brasil2023arcabouco`). |

---

## 7. Estratégia de Exercícios, Verificação e Plano de Ondas Paralelas

- **Exercícios:** `cap00` contém 2 exercícios `guiding` (sem `number`, `hint` ou `solution`). `cap01` contém 4 exercícios (`warmup`, `fading`, `application`, `diagnosis`). `cap02`–`cap23` contêm 4 a 5 exercícios por capítulo cobrindo `warmup`, `fading`, `application`, `diagnosis`, `proof` e `interleaved`. **Todos os exercícios regulares (incluindo `warmup`) trazem solução completa em 4 partes (`strategy`, `steps`, `sanity_check`, `insight`).**
- **Verificação:** scripts `books/brasil-moderno/verification/capXX_verify.py` (Python 3.9 + NumPy 2.0, sem `X | Y`) validando 100% dos cálculos numéricos, tabelas derivadas, `worked_example`, séries de `chart` e `exercise.solution`, além da validação dos 4 blocos `executable: true` do `apendice-c`.
- **Ondas Paralelas (Fase 1):**
  - **Trilha Mídia (em paralelo com as Ondas de Texto):**
    - Capa 3D (`image-generator` $\to$ `assets/cover.jpg` + `assets/cover.svg`);
    - Construtor de Mídia A: 8 diagramas SVG (`assets/diagrams/*.svg`);
    - Construtor de Mídia B: 3 widgets (`coffee-valorization-lab`, `inertial-inflation-urv-lab`, `brazil-fiscal-debt-lab`);
    - Construtor de Mídia C: 3 widgets (`brazil-inequality-tax-lab`, `brazil-productivity-tfp-lab`, `brazil-demographic-pension-lab`).
  - **Ondas de Texto (3 escritores em paralelo por onda, fronteiras disjuntas):**
    - **Onda 1 (Partes I–II):** Escritor 1A (`cap00`–`cap02`), Escritor 1B (`cap03`–`cap05`), Escritor 1C (`cap06`–`cap07`);
    - **Onda 2 (Partes III–IV):** Escritor 2A (`cap08`–`cap10`), Escritor 2B (`cap11`–`cap13`), Escritor 2C (`cap14`–`cap15`);
    - **Onda 3 (Partes V–VI):** Escritor 3A (`cap16`–`cap18`), Escritor 3B (`cap19`–`cap21`), Escritor 3C (`cap22`–`cap23`);
    - **Onda 4 (Apêndices):** Escritor 4A (`apendice-a`, `apendice-b`), Escritor 4B (`apendice-c`).

---

## 8. Checklist de Aprovação (Fase 0)

- [x] Metadados de `book.yaml`, coletânea `historia-sociedade` (`collection_order: 2`) e paleta WCAG AA confirmados.
- [x] Escopo *in/out*, 3 eixos de tensão recorrentes e pluralismo interpretativo congelados.
- [x] DAG de 6 Partes, 24 capítulos (`cap00`–`cap23`) e 3 apêndices (`apendice-a`–`apendice-c`) sem inversões pedagógicas.
- [x] Contratos congelados de 8 diagramas SVG, 6 laboratórios React, `timeline`s e `chart`s.
- [x] `references.yaml` inicial 100% verificado e congelado para a Fase 1.
- [x] Aprovação explícita do usuário registrada via Coordenador-Geral; **Fase 1 liberada**.
