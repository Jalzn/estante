# SPEC — Macroeconomia Moderna e Bancos Centrais (`macroeconomia-bancos-centrais`)

> **Status:** `publicado` · **Versão:** `1.0` · **Volume:** `07` · **Data de aprovação:** `2026-12-06`  
> **Domínio:** Economia e Macroeconomia · **Coleção:** `economia-financas` (ordem `1`) · **Perfil:** `academico`

---

## 1. Público-Alvo, Pré-Requisitos e Promessa do Livro

### 1.1 Missão Editorial e Pluralismo Analítico

Construir um tratado acadêmico completo, quantitativo, autossuficiente e interativo de **Macroeconomia Moderna e Bancos Centrais** — cobrindo desde a contabilidade nacional e a criação endógena de moeda até o modelo Novo-Keynesiano de 3 equações, a dinâmica da dívida pública, a economia aberta sob o Ciclo Financeiro Global, a anatomia de crises financeiras e as fronteiras dos bancos centrais no século XXI.

O volume integra a clareza estrutural de Olivier Blanchard [@blanchard2021macro] e N. Gregory Mankiw [@mankiw2022macro], o rigor analítico de pós-graduação de David Romer [@romer2019advanced], Michael Woodford [@woodford2003interest] e Jordi Galí [@gali2015monetary], a perspectiva institucional de Ben Bernanke [@bernanke2022century], a macroeconomia internacional de Maurice Obstfeld & Kenneth Rogoff [@obstfeld1996foundations] e Hélène Rey [@rey2015dilemma], e a visão de longo prazo de Carmen Reinhart & Kenneth Rogoff [@reinhart2009time].

**Regra editorial de pluralismo analítico:** sempre que houver debate aberto na literatura (ex.: multiplicadores fiscais dependentes do estado, Teoria Fiscal do Nível de Preços vs. visão monetarista/Novo-Keynesiana, Trilema vs. Dilema sob o Ciclo Financeiro Global, efeitos distributivos do *Quantitative Easing*), cada capítulo apresenta separadamente o consenso consolidado e as controvérsias ativas, explicitando os pressupostos de cada corrente e citando fontes verificadas em `references.yaml`.

### 1.2 Perfil, Público-Alvo e Orçamento

- **Perfil:** `academico` (graduação avançada e pós-graduação em Economia, Finanças, Políticas Públicas, Engenharia e áreas quantitativas; igualmente acessível ao autodidata disciplinado com base em cálculo).
- **Pré-requisitos explícitos (`prerequisites`):**
  - Cálculo diferencial de uma variável (derivadas, aproximações logarítmicas de taxas de crescimento e soma de séries geométricas).
  - Álgebra básica e noções elementares de equações a diferenças lineares (revisadas sob demanda antes de cada uso).
  - Familiaridade inicial com oferta, demanda e escolhas intertemporais simples; noções de Python/NumPy para os laboratórios computacionais opcionais.
- **Voz editorial e PT-BR:** 1.ª pessoa do plural inclusiva na exposição (*“derivamos”*, *“observamos”*); imperativo direto em *checkpoints* e exercícios (*“calcule”*, *“diagnostique”*); PT-BR pelo Novo Acordo Ortográfico, aspas tipográficas (`“...”`), travessão (`—`), vírgula decimal na prosa (`3,5%`, `0,02`) e `{,}` no KaTeX (`3{,}5\%`), termos estrangeiros consagrados em *itálico* (*trade-off*, *forward guidance*, *sudden stop*, *Quantitative Easing*), siglas expandidas na primeira ocorrência. **Zero uso de `assumir` no sentido de `supor`.**
- **Analogias proibidas:** jamais afirmar que *“o orçamento público funciona como o orçamento doméstico”*, que *“bancos comerciais apenas repassam depósitos preexistentes via multiplicador mecânico fixo”*, ou que *“imprimir moeda sempre gera hiperinflação imediata independentemente do regime fiscal e da ociosidade”*.
- **Orçamento por capítulo atômico:** manter entre **~2.300 e 3.200 palavras** (`reading_time_min` entre `12` e `16` minutos; nunca ultrapassar `18 min` nem divergir mais de 30% do cálculo automático de `validate-book`). No `apendice-c`, omitir `reading_time_min` manual para cálculo automático.

### 1.3 Identidade Visual (Paleta Grafite-Ardósia & Ouro-Moeda — WCAG AA verificada)

- `cover_bg`: `#27323f`
- `cover_ink`: `#f4f6f8` (contraste `12,1:1`)
- `cover_accent`: `#ebd08b` (contraste `8,7:1`)
- `accent_light`: `#2b4159` (`9,6:1` no Claro; `8,4:1` no Sépia)
- `accent_dark`: `#9fc1e8` (`10,2:1` no Escuro)
- `cover_image`: `assets/cover.jpg` (capa 3D *full-bleed* 3:4 gerada por `image-generator`, **zero texto na imagem**, terço superior e faixa inferior mais limpos/escuros para a tipografia da Estante)
- `cover_svg`: `assets/cover.svg` (emblema vetorial geométrico complementar em `currentColor`)

---

## 2. Arquitetura Curricular e DAG de Capítulos (Sem Inversões)

O livro organiza-se em **6 Partes**, **24 capítulos atômicos (`cap00`–`cap23`)** e **3 Apêndices (`apendice-a`–`apendice-c`)**. Nenhum capítulo exige definição, teorema ou símbolo introduzido em capítulo posterior.

| Parte | ID | Título | Pré-requisitos (DAG) | Mídia Principal | Verificação Python |
|---|---|---|---|---|---|
| **Parte I — Contabilidade Nacional, Moeda e Crescimento de Longo Prazo** | `cap00` | Prefácio, Mapa da Jornada e os Três Horizontes da Macroeconomia | — | `diagram` (`mapa-macroeconomia.svg`) | — (conceitual) |
| | `cap01` | PIB, Contas Nacionais, Índices de Preços e Identidades Macroeconômicas | `cap00` | `chart` (decomposição contábil sintética) | `cap01_verify.py` |
| | `cap02` | Moeda, Reservas Bancárias, Criação Endógena pelo Crédito e Balanço do Banco Central | `cap01` | `diagram` (`balanco-banco-central.svg`) | `cap02_verify.py` |
| | `cap03` | Crescimento Econômico: Solow–Swan, Contabilidade da PTF e Crescimento Endógeno | `cap01` | `animation` (`solow-convergencia`), `interactive_lab` (`solow-growth-lab`) | `cap03_verify.py` |
| **Parte II — Curto Prazo, Ciclos Econômicos e Modelo IS–MP–PC** | `cap04` | Demanda Agregada, Multiplicador Fiscal, Consumo Intertemporal e Investimento | `cap01`, `cap03` | `chart` (trajetória do multiplicador) | `cap04_verify.py` |
| | `cap05` | Da IS–LM Clássica ao Modelo Moderno IS–MP com Taxa de Juros como Instrumento | `cap02`, `cap04` | `diagram` (`is-lm-para-is-mp.svg`) | `cap05_verify.py` |
| | `cap06` | Mercado de Trabalho, NAIRU e a Evolução da Curva de Phillips | `cap05` | `interactive_lab` (`is-mp-phillips-lab`) | `cap06_verify.py` |
| | `cap07` | O Modelo Novo-Keynesiano de 3 Equações: IS Dinâmica, NKPC e Regra de Taylor | `cap06` | `animation` (`choque-demanda-vs-oferta`) | `cap07_verify.py` |
| **Parte III — Política Monetária, Credibilidade e Mecanismos de Transmissão** | `cap08` | Regra de Taylor, Princípio de Taylor ($\phi_\pi > 1$) e Determinância da Inflação | `cap07` | `animation` (`principio-taylor-estabilidade`), `interactive_lab` (`taylor-rule-cb-simulator`) | `cap08_verify.py` |
| | `cap09` | Inconsistência Temporal, Viés Inflacionário, Independência do Banco Central e Metas de Inflação | `cap08` | `diagram` (`jogo-barro-gordon.svg`) | `cap09_verify.py` |
| | `cap10` | Canais de Transmissão Monetária e a Taxa Real Neutra de Juros ($r^*$) | `cap02`, `cap08` | `diagram` (`canais-transmissao-monetaria.svg`) | `cap10_verify.py` |
| | `cap11` | Estrutura a Termo da Taxa de Juros, Curva de Juros e *Forward Guidance* | `cap10` | `interactive_lab` (`yield-curve-transmission-lab`) | `cap11_verify.py` |
| **Parte IV — Política Fiscal, Dívida Pública e Interação Fiscal–Monetária** | `cap12` | Restrição Orçamentária do Governo, Dinâmica $\Delta b = \frac{r - g}{1 + g} b - s$ e Sustentabilidade Fiscal | `cap01`, `cap10` | `animation` (`dinamica-divida-r-g`), `interactive_lab` (`public-debt-r-minus-g-lab`) | `cap12_verify.py` |
| | `cap13` | Equivalência Ricardiana, Multiplicadores Dependentes do Estado e Regras Fiscais | `cap04`, `cap12` | `chart` (comparação de multiplicadores) | `cap13_verify.py` |
| | `cap14` | Dominância Fiscal, Senhoriagem, Aritmética Desagradável de Sargent–Wallace e FTPL | `cap09`, `cap12` | `diagram` (`dominancia-monetaria-vs-fiscal.svg`) | `cap14_verify.py` |
| | `cap15` | Inflação Crônica, Hiperinflações Clássicas e Estabilizações Críveis | `cap14` | `timeline` (marcos de hiperinflações e estabilizações) | `cap15_verify.py` |
| **Parte V — Economia Aberta, Câmbio e Fluxos Globais de Capital** | `cap16` | Balanço de Pagamentos, Taxa de Câmbio Real, PPC e Paridade Descoberta de Juros (UIP) | `cap01`, `cap10` | `chart` (diferencial de juros e câmbio) | `cap16_verify.py` |
| | `cap17` | Modelo Mundell–Fleming e o Trilema de Economia Aberta | `cap05`, `cap16` | `animation` (`trilema-economia-aberta`), `interactive_lab` (`open-economy-trilemma-lab`) | `cap17_verify.py` |
| | `cap18` | Crises Cambiais de 1.ª, 2.ª e 3.ª Geração, *Sudden Stops*, Reservas e Ciclo Financeiro Global | `cap17` | `table` comparativa das gerações de crises | `cap18_verify.py` |
| | `cap19` | Arquitetura Monetária Internacional: de Bretton Woods ao Padrão-Dólar e Intervenções Cambiais | `cap18` | `timeline` (arquitetura monetária 1944–atual) | `cap19_verify.py` |
| **Parte VI — Crises Financeiras, Política Não Convencional e Fronteiras** | `cap20` | Bancos, Descasamento de Prazos, Corridas Bancárias (Diamond–Dybvig) e Bagehot | `cap02`, `cap10` | `diagram` (`diamond-dybvig-corrida.svg`), `interactive_lab` (`bank-run-liquidity-lab`) | `cap20_verify.py` |
| | `cap21` | Anatomia Comparada das Crises de 1929, 2008 e 2020–2023 | `cap15`, `cap20` | `timeline` e `table` comparativa | `cap21_verify.py` |
| | `cap22` | Limite Inferior Efetivo dos Juros (ELB/ZLB), *Quantitative Easing*, *Quantitative Tightening* e Basileia III | `cap11`, `cap20`, `cap21` | `diagram` (`politica-convencional-vs-qe.svg`) | `cap22_verify.py` |
| | `cap23` | Fronteiras dos Bancos Centrais no Século XXI: CBDCs, Pix/Drex, Clima, Choques de Oferta e IA | `cap03`, `cap19`, `cap22` | `table` de arquitetura CBDC e síntese final | `cap23_verify.py` |
| **Apêndices** | `apendice-a` | Notação Macroeconômica e Glossário Bilíngue (PT-BR / EN) | `cap00`–`cap23` | — | — |
| | `apendice-b` | Formulário de Equações Estruturais, Identidades e Condições de Estabilidade | `cap00`–`cap23` | — | `apendice_b_verify.py` |
| | `apendice-c` | Laboratório Computacional em Python/NumPy: Modelos Macroeconômicos do Zero | `cap00`–`cap23` | `codewalk` (`executable: true`) | `apendice_c_verify.py` |

---

## 3. Convenções de Notação Congeladas

Todas as ondas de redação, animações, diagramas e *widgets* devem seguir rigorosamente esta tabela:

| Conceito | Notação Canônica (KaTeX) | Escopo / Observação |
|---|---|---|
| Produto real e produto potencial | $Y_t$, $Y_t^*$ (em log: $y_t = \ln Y_t$, $y_t^* = \ln Y_t^*$) | Global |
| Hiato do produto | $x_t = y_t - y_t^* \approx \frac{Y_t - Y_t^*}{Y_t^*}$ | Global (positivo = superaquecimento; negativo = ociosidade) |
| Inflação, meta e expectativa | $\pi_t$, $\pi^*$, $\pi_t^e$ (ou $\mathbb{E}_t[\pi_{t+1}]$ no modelo NK) | Global |
| Taxa nominal, real e neutra de juros | $i_t$, $r_t = i_t - \pi_t^e$, $r^*$ (ou $r_t^n$) | Global; relação exata de Fisher: $1 + r_t = \frac{1 + i_t}{1 + \pi_t^e}$ |
| Desemprego e NAIRU / taxa natural | $u_t$, $u^*$ | Global (NAIRU = *Non-Accelerating Inflation Rate of Unemployment*) |
| Dívida pública e superávit primário em % do PIB | $b_t = B_t / (P_t Y_t)$, $s_t = S_t / (P_t Y_t)$ | Parte IV e Apêndices; $s_t = (T_t - G_t)/(P_t Y_t)$ |
| Taxa de crescimento real do produto | $g_t$ (ou $g$ constante no estado estacionário) | Global |
| Taxa de câmbio nominal e real | $e_t$ (moeda doméstica por unidade estrangeira: alta de $e_t$ = depreciação), $\varepsilon_t = e_t P_t^* / P_t$ | Parte V e Apêndices (declarar explicitamente a convenção de cotação direta em `cap16`) |
| Parâmetros da Regra de Taylor | $\phi_\pi$ (resposta à inflação), $\phi_x$ (resposta ao hiato) | Partes II–VI; Princípio de Taylor: $\phi_\pi > 1$ (ou $\phi_\pi + \frac{1-\beta}{\kappa}\phi_x > 1$ no NK) |
| Modelo de Solow | $K_t, L_t, A_t$ (PTF), $k_t = K_t/(A_t L_t)$ ou $K_t/L_t$, $s_{\text{poup}}$ (ou $s$ em `cap03` com aviso local), $\alpha$, $\delta$, $n$, $g_A$ | Declarar distinção local entre taxa de poupança $s$ (`cap03`) e superávit primário $s_t$ (`cap12`+) |
| Modelo NK de 3 equações | $\sigma$ (elasticidade intertemporal / inverso), $\beta \in (0,1)$ (fator de desconto), $\kappa > 0$ (inclinação NKPC), $\theta \in (0,1)$ (probabilidade de Calvo) | Partes II–III e Apêndices |

---

## 4. Contratos Congelados de Mídia

### 4.1 Capa 3D na Estante

- `books/macroeconomia-bancos-centrais/assets/cover.jpg`: arte geométrica editorial *full-bleed* 3:4 em grafite-ardósia `#27323f` com acentos em ouro-moeda `#ebd08b` e linhas prateadas suaves `#9fc1e8`, evocando curvas macroeconômicas (ciclos, equilíbrio IS–MP, trajetórias convergentes e arcos de arquitetura clássica de banco central), mantendo os 38% superiores e 10% inferiores mais escuros e limpos — **zero texto, letras ou números na imagem**.
- `books/macroeconomia-bancos-centrais/assets/cover.svg`: emblema vetorial minimalista (`viewBox="0 0 240 240"`, usando `currentColor`) complementar.

### 4.2 Animações Manim (`books/macroeconomia-bancos-centrais/assets/animations/`)

Todas renderizadas com Manim Community (`/Users/standard/.local/bin/manim`, `1280×720`, 30 fps, palco `#1a1f1d`, **APENAS Pango `Text`/`MarkupText`**, zero `MathTex`/`Tex`), codificadas com `/opt/homebrew/bin/ffmpeg` em MP4 H.264 (`libx264`, `yuv420p`, `+faststart`, `crf 21`) + WebM VP9 (`libvpx-vp9`, `crf 32`, `b:v 0`) + pôster PNG (`-poster.png`). Os `steps[].time_s` exatos serão confirmados no *Wave Rollup* após renderização.

| Arquivo base | Capítulo | Título | Fases (`steps[]`) — Unicode limpo |
|---|---|---|---|
| `solow-convergencia` | `cap03` | Convergência no modelo de Solow–Swan e efeito de nível | 1. Função de produção e investimento sf(k) · 2. Reta de depreciação (δ + n)k e equilíbrio k* · 3. Convergência a partir de k₀ < k* · 4. Aumento em s eleva o nível k*, não a taxa permanente |
| `choque-demanda-vs-oferta` | `cap07` | Choque de demanda vs. choque adverso de oferta no IS–MP–PC | 1. Equilíbrio inicial em x = 0 e π = π* · 2. Choque positivo de demanda: juros contêm produto e inflação · 3. Choque adverso de oferta: dilema inflação vs. recessão · 4. Comparação das trajetórias de x e π |
| `principio-taylor-estabilidade` | `cap08` | Princípio de Taylor: convergência (φ_π > 1) vs. espiral (φ_π < 1) | 1. Choque inflacionário inicial acima da meta π* · 2. Regime estável (φ_π = 1,5): juro real sobe e ancora π · 3. Regime instável (φ_π = 0,7): juro real cai e alimenta a espiral · 4. Fronteira de determinância φ_π = 1 |
| `dinamica-divida-r-g` | `cap12` | Dinâmica da dívida pública: papel de r − g e superávit primário | 1. Equação de transição Δb = [(r−g)/(1+g)]b − s · 2. Regime r < g: convergência mesmo com s pequeno · 3. Regime r > g com s < s*: trajetória explosiva · 4. Ajuste para s = s*: estabilização da razão dívida/PIB |
| `trilema-economia-aberta` | `cap17` | O Trilema de Economia Aberta sob choque de juros externo | 1. Os três vértices: câmbio fixo, mobilidade e autonomia · 2. Câmbio flutuante + mobilidade: juros internos livres · 3. Câmbio fixo + mobilidade: arbitragem impõe i = i* · 4. Controle de capitais: brecha para autonomia sob câmbio fixo |

### 4.3 Diagramas Vetoriais SVG (`books/macroeconomia-bancos-centrais/assets/diagrams/`)

Todos em SVG autônomo (`svg_asset`, `viewBox` explícito, texto nítido, variáveis CSS `--paper`, `--surface`, `--ink`, `--muted`, `--accent`, `--accent-soft`, `--border-strong`, `--warn`, `--ok`, `--chart-1..5` com fallbacks):

1. `cap00`: `mapa-macroeconomia.svg` — DAG das 6 Partes, 24 capítulos, 3 horizontes temporais e 3 apêndices.
2. `cap02`: `balanco-banco-central.svg` — Contas-T integradas do Banco Central e dos bancos comerciais mostrando ativo/passivo, reservas bancárias e criação endógena de depósitos via crédito.
3. `cap05`: `is-lm-para-is-mp.svg` — Transição conceitual da curva LM (oferta fixa de moeda) para a curva MP (taxa de juros fixada pelo Banco Central) e integração com a curva IS.
4. `cap09`: `jogo-barro-gordon.svg` — Curvas de isoperda do Banco Central, Curva de Phillips de curto prazo, ponto de compromisso ($\pi = \pi^*$) e equilíbrio de Nash discricionário com viés inflacionário ($\pi^D > \pi^*$).
5. `cap10`: `canais-transmissao-monetaria.svg` — Fluxograma sem *split-attention* conectando a taxa básica (Selic / *Fed Funds*) aos cinco canais (juros reais, crédito/balanços, preço de ativos, câmbio, expectativas) até hiato $x$ e inflação $\pi$.
6. `cap14`: `dominancia-monetaria-vs-fiscal.svg` — Comparação arquitetural entre Regime M (dominância monetária: política fiscal ajusta $s_t$) e Regime F (dominância fiscal / FTPL: nível de preços $P_t$ ou senhoriagem fecha o orçamento).
7. `cap20`: `diamond-dybvig-corrida.svg` — Matriz estratégica 2×2 de Diamond–Dybvig evidenciando os dois equilíbrios de Nash (estável vs. corrida bancária) e o papel do seguro-depósito e do emprestador de última instância (Bagehot).
8. `cap22`: `politica-convencional-vs-qe.svg` — Painel duplo comparando transmissão convencional em taxas curtas versus ações no Limite Inferior Efetivo (ELB): *forward guidance*, *Quantitative Easing* (QE), canal de duração/portfólio e *Quantitative Tightening* (QT).

### 4.4 Laboratórios Interativos React (`app/src/widgets/macroeconomia-bancos-centrais/`)

Todos implementados com `WidgetDefinition<TProps>`, `propsSchema` em Zod `.strict()`, paleta Okabe-Ito + variáveis CSS dos 3 temas (Claro/Sépia/Escuro), decimais PT-BR com vírgula, `flexShrink: 0` em *swatches* SVG, `paintOrder="stroke"` com halo em rótulos sobrepostos a curvas SVG, zero ASCII `_` visível na UI, e layout sem overflow em `390px` e `1440px`.

| `widget` ID | Arquivo `.tsx` | Export | Capítulo | `propsSchema` congelado (Zod `.strict()`, todos opcionais com `.default(...)`) |
|---|---|---|---|---|
| `solow-growth-lab` | `solow-growth-lab.tsx` | `solowGrowthLabWidget` | `cap03` | `{ s?: number, delta?: number, n?: number, tfp?: number, alpha?: number }` |
| `is-mp-phillips-lab` | `is-mp-phillips-lab.tsx` | `isMpPhillipsLabWidget` | `cap06` | `{ demandShock?: number, supplyShock?: number, expectations?: 'adaptativas' \| 'ancoradas', phiPi?: number }` |
| `taylor-rule-cb-simulator` | `taylor-rule-cb-simulator.tsx` | `taylorRuleCbSimulatorWidget` | `cap08` | `{ phiPi?: number, phiX?: number, rStar?: number, piStar?: number, shockType?: 'demanda' \| 'oferta' \| 'desancoragem' }` |
| `yield-curve-transmission-lab` | `yield-curve-transmission-lab.tsx` | `yieldCurveTransmissionLabWidget` | `cap11` | `{ scenario?: 'normal' \| 'aperto' \| 'corte' \| 'inversao', termPremium?: number, forwardGuidance?: boolean }` |
| `public-debt-r-minus-g-lab` | `public-debt-r-minus-g-lab.tsx` | `publicDebtRMinusGLabWidget` | `cap12` | `{ b0?: number, r?: number, g?: number, s?: number }` |
| `open-economy-trilemma-lab` | `open-economy-trilemma-lab.tsx` | `openEconomyTrilemmaLabWidget` | `cap17` | `{ regime?: 'flutuante' \| 'cambio_fixo' \| 'controle_capitais', fedShock?: number }` |
| `bank-run-liquidity-lab` | `bank-run-liquidity-lab.tsx` | `bankRunLiquidityLabWidget` | `cap20` | `{ withdrawFrac?: number, liquidationDiscount?: number, depositInsurance?: boolean, lolr?: boolean }` |

---

## 5. Política de Exercícios, Verificação Computacional e Gate

- **Exercícios por capítulo:**
  - `cap00`: 2 exercícios com `level: "guiding"` (sem `number`, `hint` nem `solution`).
  - `cap01`: 4–5 exercícios regulares (`warmup`, `fading`, `application`, `diagnosis`/`proof`), sem `interleaved`.
  - `cap02`–`cap23`: 4–5 exercícios regulares cobrindo `warmup`, `fading`, `application`/`engineering`, `diagnosis`/`proof` e `interleaved`.
  - **Solução em 4 partes obrigatória (`strategy`, `steps`, `sanity_check`, `insight`) em TODOS os exercícios regulares (incluindo `warmup`)** para máxima excelência didática.
- **Verificação computacional (`books/macroeconomia-bancos-centrais/verification/`):**
  - Ambiente: Python `3.9.6` + NumPy `2.0.2` (**PROIBIDO** usar anotações `X | Y` de Python 3.10+ ou `pytest`; usar `assert` e `if __name__ == "__main__":`).
  - Todos os capítulos `cap01`–`cap23`, `apendice-b` e `apendice-c` têm scripts persistentes `capXX_verify.py` / `apendice_b_verify.py` / `apendice_c_verify.py` cobrindo 100% dos exemplos numéricos, tabelas derivadas, `chart`s sintéticos, *checkpoints* quantitativos, soluções de exercícios e `codewalk`s com `executable: true`.
  - Proibido citar nomes de scripts `_verify.py` na prosa do livro (use o campo estruturado `verified_by` em `worked_example` e `exercise.solution`).
- **Quality Gate (perfil `academico`):** `validate-book` com 0 erros e 0 avisos, `verify-book` 100% verde, `tsc --noEmit` + `vite build` com 0 erros, e Banca Tripla com 0 Críticos, 0 Importantes abertos e Nota Ponderada $\ge 9{,}00 / 10{,}00$.
