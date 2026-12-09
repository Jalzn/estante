# SPEC — Macroeconomia, Moeda e Crises (`macroeconomia-moeda`)

- **Slug / Volume:** `macroeconomia-moeda` / `"04"`
- **Título / Subtítulo:** `Macroeconomia, Moeda e Crises` — `Como Funcionam Inflação, Juros, Bancos Centrais, Dívida Pública e Câmbio`
- **Descrição (Estante):** `Do PIB e da criação bancária de moeda ao Plano Real, à equação da dívida pública e às crises de 1929 e 2008: um guia empírico e interativo para entender como a macroeconomia move o Brasil e o mundo.`
- **Domínio / Coletânea:** `Economia & Finanças` / `economia-financas` *(ordem `1`)*
- **Relacionados (`related_books`):** `["china-moderna"]`
- **Tags:** `["macroeconomia", "moeda", "bancos centrais", "inflação", "dívida pública", "crises financeiras", "economia brasileira"]`
- **Perfil (`profile`):** `introdutorio`
  - **Justificativa obrigatória de `profile`:** Este livro destina-se a leitores sem formação prévia em economia formal, cálculo diferencial ou finanças quantitativas, exigindo que cada identidade contábil, equação elementar (Fisher, Regra de Taylor, dinâmica da dívida $r - g$, paridade de juros) e instituição (Copom, Federal Reserve, Tesouro) seja construída desde o zero com intuição concreta, gráficos de dados reais e simuladores interativos. O perfil `academico` pressuporia cálculo multivariável e microfundamentação dinâmica de graduação/pós; o perfil `pratico` reduziria a disciplina a receitas de mercado financeiro sem base causal.
- **Modo Epistêmico (`epistemic_mode`):** `empirico`
  - **Justificativa do modo:** O rigor central da macroeconomia repousa na articulação entre episódios empíricos reais, mecanismos causais estilizados com restrições contábeis explícitas, séries estatísticas oficiais verificadas (IBGE, Banco Central do Brasil, FRED/Federal Reserve, FMI, Banco Mundial), verificação computacional em Python (`3.9.6`) de todos os cálculos derivados e apresentação transparente das controvérsias entre escolas (monetarista, novo-keynesiana, pós-keynesiana/Minsky e institucionalista).
- **Overrides por capítulo *(livros híbridos)*:** `Nenhum` *(todo o volume opera em `introdutorio` / `empirico`, incorporando contexto histórico rigoroso nos capítulos de hiperinflação/Plano Real e crises financeiras).*
- **Idioma / Status / Versão / Aprovação:** `pt-BR` / `publicado` / `"1.0"` / `2026-12-08`

---

## 1. Público-Alvo, Pré-Requisitos e Promessa

- **Leitor real:** Leitores curiosos, estudantes e profissionais de qualquer área que acompanham notícias sobre taxa Selic, inflação, dólar, dívida pública, bancos centrais e crises financeiras e querem dominar os mecanismos reais por trás desses fenômenos — sem jargão opaco nem dogmas partidários.
- **Pré-requisitos (`prerequisites` — únicas coisas pressupostas; todo o resto deve ser ensinado antes de usar):**
  - `Nenhum pré-requisito em economia, contabilidade ou finanças.`
  - `Aritmética básica e álgebra elementar do ensino médio (porcentagens, taxas compostas e leitura de gráficos cartesianos).`
- **Promessa central (ao concluir, o leitor será capaz de):**
  1. Ler criticamente os principais indicadores macroeconômicos (PIB real/nominal, IPCA/CPI, desemprego, resultado primário/nominal e balanço de pagamentos), distinguindo variações nominais de reais e choques de oferta de choques de demanda.
  2. Explicar como bancos comerciais criam moeda via crédito, como bancos centrais (Banco Central do Brasil e Federal Reserve) operam juros básicos, metas de inflação e liquidez emergencial, e por que a engenharia da URV/Plano Real venceu a inflação inercial.
  3. Avaliar restrições e *trade-offs* reais de política fiscal ($r - g$ e dominância fiscal), regimes cambiais (Trilema de Mundell–Fleming) e fragilidade financeira (1929, Minsky, 2008 e choques recentes) usando contas verificáveis e simulações de sensibilidade.

---

## 2. Escopo, Fio Condutor e Voz Editorial

- **O que ENTRA em profundidade:**
  - Contabilidade nacional e indicadores: PIB nas 3 óticas, deflator, produtividade, IPCA/CPI, equação de Fisher, desemprego, hiato do produto e Curva de Phillips com expectativas.
  - Moeda e sistema bancário: funções da moeda, moeda fiduciária e Pix, criação bancária de moeda em contas-T (Bank of England 2014), alavancagem, corridas bancárias e emprestador de última instância.
  - Política monetária: Selic/Copom e Fed/FOMC, canais de transmissão, Regra de Taylor, hiperinflação (Weimar 1923), inércia brasileira e Plano Real (1994), limite inferior zero (*Zero Lower Bound*), *Quantitative Easing* e choque inflacionário pós-2020.
  - Política fiscal e dívida: resultado primário vs. nominal, multiplicador fiscal, equação da dinâmica dívida/PIB ($r - g$), aritmética monetarista desagradável (Sargent & Wallace), dominância fiscal e regras fiscais no Brasil e no mundo.
  - Economia aberta e crises: balanço de pagamentos, câmbio real/nominal, Bretton Woods, Trilema de Mundell–Fleming, Hipótese da Instabilidade Financeira de Minsky, crises de 1929, 2008 e Zona do Euro, tripé macroeconômico brasileiro, *commodities* e papel global do dólar.
- **O que FICA FORA *(base objetiva para eventuais waivers na Banca)*:**
  - Microeconomia formal detalhada (teoria do consumidor, curvas de indiferença, teoria dos jogos e organização industrial — tema de eventual volume dedicado à Microeconomia).
  - Finanças pessoais, seleção de ações individuais, *trading* ou recomendações de investimento.
  - Econometria avançada e modelos DSGE (*Dynamic Stochastic General Equilibrium*) com otimização intertemporal estocástica.
- **Fio condutor (*running example* / arco narrativo):** O **circuito dos quatro balanços interligados** (Famílias, Empresas, Governo/Tesouro e Banco Central, conectados ao Setor Externo). Cada decisão de gasto, crédito, imposto, juro ou câmbio aparece simultaneamente como ativo de um setor e passivo de outro — impedindo falácias de composição e amarrando os 16 capítulos numa única arquitetura coerente.
- **Voz editorial:** Prosa empírica clara, viva e rigorosa em 1.ª pessoa do plural inclusiva; imperativo direto nos *checkpoints*, previsões de simuladores e Cadernos *Paper-First*; PT-BR impecável (VOLP, vírgula decimal, aspas tipográficas `“...”`); equilíbrio honesto entre escolas econômicas sem panfletagem.
- **Analogias aprovadas:**
  - **Termostato com atraso (política monetária):** o Banco Central ajusta o juro hoje para influenciar a temperatura econômica daqui a 6–18 meses — sempre destacando o limite (expectativas humanas reagem antes de o termostato agir).
  - **Contabilidade de balanços conectados (espelho ativo/passivo):** o déficit financeiro de um setor é sempre superávit financeiro de outro; ajuda a entender criação bancária de moeda e fluxos macro sem perder de vista restrições reais de recursos e preços.
- **Analogias proibidas / armadilhas conceituais:**
  - **“O governo é igual a uma família com cartão de crédito”:** falsa equivalência que apaga a emissão soberana de moeda, os impostos e o efeito do gasto público sobre o próprio PIB — mas também é proibido o extremo oposto (“déficit e dívida nunca importam”).
  - **“Bancos apenas pegam depósitos no cofre e emprestam o mesmo dinheiro”:** mito refutado pela contabilidade bancária moderna (`[@boe2014money]`).
  - **“Inflação é sempre e exclusivamente ganância empresarial” ou “sempre e exclusivamente emissão de papel-moeda sem contexto fiscal/de oferta”:** reducionismos que escondem a interação entre demanda, choques de oferta, expectativas e regime fiscal.

---

## 3. Identidade Visual na Estante (`book.yaml` + Capa)

| Token | Hex | Contraste verificado | Regra WCAG AA |
|---|---|---|---|
| `cover_bg` | `#162d42` | — | Fundo da capa 3D (azul-marinho bancário) |
| `cover_ink` | `#f4f1e8` | `12,49:1` sobre `cover_bg` | ≥ 4,5:1 sobre `cover_bg` |
| `cover_accent` | `#dfc286` | `8,20:1` sobre `cover_bg` | ≥ 4,5:1 sobre `cover_bg` |
| `accent_light` | `#1f4263` | `9,71:1` (Claro) / `8,50:1` (Sépia) | ≥ 4,5:1 sobre `#f8f7f3` e `#f2e7d3` |
| `accent_dark` | `#98c0e6` | `9,42:1` (Escuro) / `8,50:1` (Superfície) | ≥ 4,5:1 sobre `#161717` e `#1f2120` |

- **Capa:** `cover_image: "assets/cover.jpg"` *(proporção 3:4 full-bleed via `image-generator`, **sem texto embutido**, 38% superiores e 10% inferiores mais escuros e limpos para a tipografia HTML)* e `cover_svg: "assets/cover.svg"` *(fallback geométrico minimalista)*.
- **Conceito visual da capa:** Gravura editorial contemporânea em azul-marinho profundo (`#162d42`), marfim papel-moeda e linhas dourado-latão (`#dfc286`), combinando silhueta geométrica sutil de colunas clássicas de banco central com curvas harmônicas de séries macroeconômicas e equilíbrio de balanços na faixa central, mantendo topo e rodapé escuros e limpos.

---

## 4. Arquitetura em Partes, Capítulos Atômicos e DAG

> **Regra anti-inversão:** nenhum capítulo pode depender de conceito ou equação introduzida em capítulo posterior. Prefixo obrigatório de IDs por capítulo: `capXX-...`.

### Parte I (`parte-1`) — O Painel de Controle da Economia: Produto, Preços e Emprego

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap00` | Mapa da Jornada: Como Ler a Economia sem Mistificação | 7 min | `—` | `—` | — | Circuito dos 4 balanços, mapa das 5 Partes, armadilhas proibidas e perguntas `guiding`. |
| `cap01` | O que Mede o PIB: Produção, Renda, Gasto e Produtividade | 11 min | `—` | `—` | `cap00` | Três óticas ($Y = C+I+G+X-M$), PIB nominal vs. real, PPC, limites do PIB e produtividade. |
| `cap02` | Inflação, Índices de Preços e o Custo Real das Coisas | 11 min | `—` | `—` | `cap01` | IPCA/CPI, taxa acumulada, equação de Fisher (exata e aproximada), ilusão monetária e deflação (Japão). |
| `cap03` | Desemprego, Ciclos Econômicos e a Curva de Phillips | 12 min | `—` | `—` | `cap02` | PNAD/BLS, tipos de desemprego, hiato do produto, choques de oferta/demanda e Curva de Phillips com expectativas. |

### Parte II (`parte-2`) — Moeda, Bancos e a Arquitetura do Crédito

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap04` | O que É Dinheiro Hoje: Dos Metais à Moeda Fiduciária e ao Pix | 11 min | `—` | `—` | `cap02` | Funções da moeda, fim do padrão-ouro, base monetária vs. $M_1/M_2$, lastro institucional e Pix. |
| `cap05` | Como Bancos Criam Dinheiro: Balanços, Crédito e Alavancagem | 12 min | `—` | `—` | `cap04` | Contas-T, criação endógena de depósitos via crédito (`[@boe2014money]`), reservas, capital (Basileia) e alavancagem. |
| `cap06` | Corridas Bancárias, Pânico e o Emprestador de Última Instância | 12 min | `—` | `—` | `cap05` | Descasamento de prazos, pânicos autorrealizáveis (1929 e SVB 2023), seguro de depósitos (FGC/FDIC) e regra de Bagehot. |

### Parte III (`parte-3`) — Bancos Centrais, Juros e o Combate à Inflação

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap07` | Como o Banco Central Controla os Juros: Selic, Fed e Transmissão | 12 min | `—` | `—` | `cap03`, `cap05`, `cap06` | Mercado aberto, Selic/Fed Funds, curva de juros, 4 canais de transmissão e Regra de Taylor (lab interativo). |
| `cap08` | Hiperinflação, Inércia e a Engenharia do Plano Real (1923–1994) | 13 min | `—` | `—` | `cap02`, `cap04`, `cap07` | Hiperinflação de Weimar (1923), inércia indexada brasileira, URV e estabilização do Plano Real (1994). |
| `cap09` | Juros Zero, *Quantitative Easing* e o Retorno da Inflação (2008–2026) | 12 min | `—` | `—` | `cap07`, `cap08` | Limite inferior zero (ZLB), QE e *forward guidance* (Bernanke), choque inflacionário 2021–2023 e autonomia do BC. |

### Parte IV (`parte-4`) — Estado, Orçamento e Dívida Pública

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap10` | Política Fiscal: Gastos, Impostos, Multiplicador e Estabilizadores | 12 min | `—` | `—` | `cap01`, `cap03`, `cap07` | Resultado primário vs. nominal, multiplicador fiscal, *crowding out*, estabilizadores automáticos e limites fiscais. |
| `cap11` | Dinâmica da Dívida Pública: A Equação $r - g$ e a Dominância Fiscal | 13 min | `—` | `—` | `cap02`, `cap07`, `cap10` | Equação dívida/PIB ($\Delta b_t$), regimes $r>g$ vs. $r<g$, Sargent & Wallace, dominância fiscal e regras fiscais (lab interativo). |

### Parte V (`parte-5`) — Câmbio, Economia Global e Anatomia das Grandes Crises

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap12` | Câmbio, Balanço de Pagamentos e o Trilema da Economia Aberta | 12 min | `—` | `—` | `cap01`, `cap07`, `cap11` | Conta corrente/financeira, câmbio real, Bretton Woods (1944), paridade de juros e Trilema de Mundell–Fleming (lab interativo). |
| `cap13` | Anatomia das Crises Financeiras: De 1929 e Minsky ao Colapso de 2008 | 13 min | `—` | `—` | `cap05`, `cap06`, `cap12` | Minsky (*hedge*, especulativo, *Ponzi*), padrões de Reinhart–Rogoff, Crash de 1929 e Crise Global de 2008 (Lehman). |
| `cap14` | O Brasil e o Mundo: *Commodities*, Tripé Macro e o Dólar Global | 12 min | `—` | `—` | `cap08`, `cap11`, `cap12`, `cap13` | Tripé brasileiro pós-1999, termos de troca e China (`china-moderna`), crise do Euro e hegemonia do dólar. |
| `cap15` | Síntese: O Painel Integrado da Macroeconomia Contemporânea | 10 min | `—` | `—` | `cap01`–`cap14` | Integração dos 4 balanços, confronto de 4 escolas macroeconômicas, protocolo de leitura e painel interativo de choques. |

### Apêndices (`appendices[]`)

| ID | Rótulo | Título | Conteúdo |
|---|---|---|---|
| `apendice-a` | Apêndice A | Formulário Operacional e Identidades da Macroeconomia | Resumo das identidades e equações do livro ($Y$, Fisher, Taylor, $\Delta b_t$, câmbio real, paridade de juros) com unidades e convenções. |
| `apendice-b` | Apêndice B | Glossário de Siglas, Indicadores e Instituições | Definições operacionais e expansão de todas as siglas econômicas e instituições (Brasil e mundo). |
| `apendice-c` | Apêndice C | Guia Prático de Dados Econômicos Reais | Como consultar e auditar séries no IBGE/SIDRA, Banco Central/SGS, Tesouro Transparente, FRED e FMI sem armadilhas de base ou deflator. |

### Mapa de Cadernos de Problemas (`practice/` e `problem_sets`)

> Cadernos *Paper-First* no modo `empirico`, combinando contas calibradas com oráculo `numeric_check` (apenas quando o problema termina naturalmente em escalar único, 100% verificado via `ESTANTE_NUMERIC_CHECKS_JSON`), estática comparativa (`variation_chain`), avaliação de afirmações causais (`claim_eval`) e crítica de dados/modelos (`critique`). Calibração `introdutorio`: ~30% nível 1, ~45% nível 2, ~20% nível 3, ~5% nível 4. Nenhum ID usa o reservado `problemas`.

| Parte / Escopo | ID da Lista (`practice/*.yaml`) | Vínculo (`book.yaml`) | Capítulos (`covers_chapters`) | Arquétipos prioritários (`empirico`) | Meta & `difficulty` (1–4) | Script espelho (`verification/`) |
|---|---|---|---|---|---|---|
| Parte I | `pratica-parte-01` | `parts[0].practice` | `cap00`–`cap03` | `apply`, `variation_chain`, `claim_eval`, `critique`, `construct` | 12 (`1–4`) | `pratica_parte_01_verify.py` |
| Parte II | `pratica-parte-02` | `parts[1].practice` | `cap04`–`cap06` | `apply`, `variation_chain`, `claim_eval`, `construct`, `critique` | 12 (`1–4`) | `pratica_parte_02_verify.py` |
| Parte III | `pratica-parte-03` | `parts[2].practice` | `cap07`–`cap09` | `apply`, `variation_chain`, `claim_eval`, `critique`, `synthesis` | 12 (`1–4`) | `pratica_parte_03_verify.py` |
| Parte IV | `pratica-parte-04` | `parts[3].practice` | `cap10`–`cap11` | `apply`, `variation_chain`, `claim_eval`, `construct`, `critique` | 12 (`1–4`) | `pratica_parte_04_verify.py` |
| Parte V | `pratica-parte-05` | `parts[4].practice` | `cap12`–`cap15` | `apply`, `variation_chain`, `claim_eval`, `critique`, `synthesis` | 12 (`1–4`) | `pratica_parte_05_verify.py` |
| Exame Integrador | `exame-integrador` | `problem_sets[0]` | `cap01`–`cap15` | `variation_chain`, `claim_eval`, `critique`, `synthesis` | 15 (`2–4`) | `exame_integrador_verify.py` |

---

## 5. Convenções Terminológicas, Notação e Verificação

- **Notação macroeconômica global congelada:**

| Símbolo / Termo | Significado congelado | Escopo |
|---|---|---|
| $Y$ | Produto Interno Bruto (PIB) real ($Y_{\text{nom}}$ para nominal; $Y^*$ para produto potencial) | Global |
| $C, I, G, X, M$ | Consumo das famílias, Investimento, Gasto do governo, Exportações e Importações | Global |
| $\pi, \pi^e, \pi^*$ | Taxa de inflação observada, inflação esperada e meta de inflação | Global |
| $i, r, r^*$ | Taxa de juros nominal, taxa de juros real e taxa de juros real neutra | Global |
| $u, u^*$ | Taxa de desemprego observada e taxa natural/estrutural de desemprego | Global |
| $b_t, g_t, s_t$ | Razão dívida pública/PIB no período $t$, taxa de crescimento real do PIB e resultado primário (% do PIB; positivo = superávit) | Parte IV–V |
| $E, \varepsilon$ | Taxa de câmbio nominal (reais por dólar, ex.: R$ 5,20/US$ — alta de $E$ = depreciação do real) e taxa de câmbio real | Parte V |

- **Siglas (expansão obrigatória na 1.ª ocorrência do livro):**
  - PIB (Produto Interno Bruto), PPC (Paridade do Poder de Compra), IPCA (Índice Nacional de Preços ao Consumidor Amplo), CPI (*Consumer Price Index*, Índice de Preços ao Consumidor dos EUA), IBGE (Instituto Brasileiro de Geografia e Estatística), PNAD (Pesquisa Nacional por Amostra de Domicílios), BLS (*Bureau of Labor Statistics*), BCB (Banco Central do Brasil), Copom (Comitê de Política Monetária), Selic (Sistema Especial de Liquidação e de Custódia), Fed (*Federal Reserve*, banco central dos EUA), FOMC (*Federal Open Market Committee*), BCE (Banco Central Europeu), FGC (Fundo Garantidor de Créditos), FDIC (*Federal Deposit Insurance Corporation*), URV (Unidade Real de Valor), ZLB (*Zero Lower Bound*, limite inferior zero), QE (*Quantitative Easing*, afrouxamento quantitativo), LRF (Lei de Responsabilidade Fiscal), FMI (Fundo Monetário Internacional), BIS (*Bank for International Settlements*, Banco de Compensações Internacionais), FRED (*Federal Reserve Economic Data*).
- **Unidades, moedas e datas:** vírgula decimal em PT-BR (`4,5%`, `R$ 5,20`) e `$4{,}5\%$` no KaTeX; acentos no KaTeX sempre dentro de `\text{...}`; pontos percentuais abreviados como `p.p.` (após expansão na 1.ª ocorrência).
- **Verificação computacional (`verification/`):**
  - **Notação/shapes:** álgebra escalar e séries temporais discretas simples (`list[float]`).
  - **Linguagem de `codewalk`:** `N/A` *(foco em economia empírica para iniciantes; scripts Python ficam na pasta `verification/` para garantir 100% de precisão numérica).*
  - ***Runner* em `books/macroeconomia-moeda/verification/`:** `python` *(Python `3.9.6`, sempre abrindo com `from __future__ import annotations`, cobrindo 100% das contas de `worked_example`, tabelas/gráficos derivados, soluções quantitativas de `exercise` e hook `ESTANTE_NUMERIC_CHECKS_JSON` para todo `numeric_check`).*

---

## 6. Contratos Congelados de Mídia Viva, Editorial e Dados

> **Honestidade visual inviolável:** `photo` e `archival` **NUNCA** podem ser gerados por IA; cada item abaixo aponta para arquivo real verificado no Wikimedia Commons, com ano, crédito e licença congelados.

### 6.1 Diagramas (`diagram`) e Figuras Documentais (`figure`)

| ID | Cap. | Bloco / `engine` ou `mode` | `kind` | `src` (arquivo local a baixar/criar) | Origem real, `year`, `credit` & `license` | Objetivo visual & `alt` |
|---|---|---|---|---|---|---|
| `cap00-diag-mapa` | `cap00` | `diagram` (`svg_asset`) | — | `assets/diagrams/mapa-jornada.svg` | Original (SVG tematizado Claro/Sépia/Escuro) | Mapa das 5 Partes e do circuito dos 4 balanços interligados. |
| `cap05-diag-contas-t` | `cap05` | `diagram` (`svg_asset`) | — | `assets/diagrams/contas-t-moeda.svg` | Original (SVG tematizado Claro/Sépia/Escuro) | Contas-T mostrando criação simultânea de ativo (empréstimo) e passivo (depósito novo) no balanço bancário. |
| `cap07-diag-transmissao` | `cap07` | `diagram` (`svg_asset`) | — | `assets/diagrams/canais-transmissao.svg` | Original (SVG tematizado Claro/Sépia/Escuro) | Os 4 canais de transmissão da taxa básica (crédito, câmbio, ativos e expectativas) até atividade e inflação. |
| `cap07-fig-bcb` | `cap07` | `figure` (`inline`) | `photo` | `assets/images/bcb-brasilia.jpg` | Wikimedia Commons: `File:Imagens_de_Brasília_Banco_Central_do_Brasil_(52781989814).jpg` · Leonardo Sá / Agência Senado · CC BY 2.0 | Sede do Banco Central do Brasil em Brasília como instituição condutora da Selic. |
| `cap08-fig-weimar` | `cap08` | `figure` (`split` + 3 `hotspots`) | `archival` | `assets/images/weimar-hiperinflacao-1923.jpg` | Wikimedia Commons: `File:Bundesarchiv_Bild_102-00104,_Inflation,_Tapezieren_mit_Geldscheinen.jpg` · Georg Pahl / Bundesarchiv, 1923 · CC BY-SA 3.0 DE | Cédulas usadas como papel de parede na hiperinflação alemã de 1923 (colapso da moeda como reserva de valor). |
| `cap09-fig-fed` | `cap09` | `figure` (`inline`) | `photo` | `assets/images/fed-eccles.jpg` | Wikimedia Commons: `File:Eccles_Building_-_north_side.JPG` · Wikimedia Commons · CC BY-SA | Edifício Marriner S. Eccles, sede do Federal Reserve em Washington, D.C. |
| `cap12-diag-trilema` | `cap12` | `diagram` (`svg_asset`) | — | `assets/diagrams/trilema-mundell-fleming.svg` | Original (SVG tematizado Claro/Sépia/Escuro) | Triângulo do Trilema da Economia Aberta com exemplos históricos reais em cada lado (Zona do Euro, Brasil/EUA, China). |
| `cap12-fig-bretton-woods` | `cap12` | `figure` (`split` + 3 `hotspots`) | `archival` | `assets/images/bretton-woods-1944.jpg` | Wikimedia Commons: `File:Coe_Bretton_Woods_1944.jpg` · U.S. Government / Wikimedia Commons, 1944 · Public Domain | Delegados na Conferência de Bretton Woods (1944) desenhando o sistema cambial do pós-guerra. |
| `cap13-fig-wall-street-1929` | `cap13` | `figure` (`inline`) | `archival` | `assets/images/wall-street-1929.jpg` | Wikimedia Commons: `File:Crowd_outside_nyse.jpg` · Wikimedia Commons, out. 1929 · Public Domain | Multidão diante da Bolsa de Nova York durante o Crash de 1929. |
| `cap13-fig-lehman-2008` | `cap13` | `figure` (`wide`) | `photo` | `assets/images/lehman-2008.jpg` | Wikimedia Commons: `File:Lehman_Brothers-NYC-20080915.jpg` · Robert Scoble, 15 set. 2008 · CC BY 2.0 | Sede do Lehman Brothers em Nova York no dia da falência em 15 de setembro de 2008. |

### 6.2 Laboratórios (`interactive_lab`), Cronologias (`timeline`) e Gráficos (`chart`)

| ID | Cap. | Bloco | `widget` / `kind` | Contrato de `props` / escala / estrutura | Fonte / `predict_prompt` / `fallback_summary` |
|---|---|---|---|---|---|
| `cap01-chart-pib-comparado` | `cap01` | `chart` | `line` (`linear`) | PIB per capita em PPC (USD constantes, 1980–2023): Brasil, EUA, Coreia do Sul e China | `[@worldbank2024wdi]`, `[@imf2024weo]` |
| `cap02-chart-ipca-fisher` | `cap02` | `chart` | `line` (`linear`) | Taxa Selic nominal, IPCA anual e taxa de juros real ex-post no Brasil (2012–2024) | `[@bcb2024sgs]`, `[@ibge2024ipca]` |
| `cap03-chart-phillips` | `cap03` | `chart` | `line` (`linear`) | Inflação (CPI) vs. Desemprego nos EUA em 1961–1982 (quebra da Curva de Phillips na estagflação) | `[@fred2024series]`, `[@blanchard2021macro]` |
| `cap07-lab-taylor` | `cap07` | `interactive_lab` | `central-bank-taylor` | `{ neutralRealRate: number; inflationTarget: number; currentInflation: number; outputGap: number; phiPi: number }` | `predict_prompt` sobre o Princípio de Taylor ($\phi_\pi > 1$: por que subir o juro nominal menos que a inflação derruba o juro real); `fallback_summary` completo; `[@taylor1993discretion]`, `[@mishkin2022money]`. |
| `cap08-chart-plano-real` | `cap08` | `chart` | `line` (`log`) | Inflação mensal do IPCA no Brasil (1990–1996, escala logarítmica) com anotações em `URV (mar. 1994)` e `Real (jul. 1994)` | `[@ibge2024ipca]`, `[@franco2017moeda]`, `[@bacha1997plano]` |
| `cap09-chart-fed-zlb` | `cap09` | `chart` | `line` (`linear`) | Taxa básica do Federal Reserve e CPI anual nos EUA (2006–2024), anotando `2008 (ZLB/QE)` e `2022 (Choque inflacionário)` | `[@fred2024series]`, `[@bernanke2022monetary]` |
| `cap11-lab-divida` | `cap11` | `interactive_lab` | `debt-dynamics-lab` | `{ initialDebtGdp: number; realRate: number; realGrowth: number; primaryBalance: number }` | `predict_prompt` sobre qual superávit primário $s^*$ estabiliza a dívida quando $r > g$ vs. quando $r < g$; `fallback_summary` completo; `[@blanchard2021macro]`, `[@sargent1981unpleasant]`. |
| `cap11-chart-divida-brasil` | `cap11` | `chart` | `line` (`linear`) | Dívida Bruta do Governo Geral (% do PIB) e Resultado Primário no Brasil (2010–2024) | `[@bcb2024sgs]`, `[@imf2024weo]` |
| `cap12-lab-trilema` | `cap12` | `interactive_lab` | `open-economy-trilemma` | `{ regime: 'float' \| 'peg' \| 'controls'; fedRateShock: number; countryRiskPremium: number }` | `predict_prompt` sobre a reação do câmbio, reservas e juros domésticos após uma alta de +2 p.p. no juro dos EUA sob cada vértice do Trilema; `fallback_summary` completo; `[@eichengreen2019globalizing]`. |
| `cap13-timeline-crises` | `cap13` | `timeline` | — | 6 marcos das grandes crises (1929, 1971, 1982, 1997–1998, 2008, 2020–2023) | `[@reinhart2009different]`, `[@tooze2018crashed]`, `[@friedman1963monetary]` |
| `cap15-lab-cockpit` | `cap15` | `interactive_lab` | `macro-policy-cockpit` | `{ shockType: 'demand' \| 'supply'; policyRateStep: number; fiscalImpulse: number; credibility: number }` | `predict_prompt` comparando a resposta ótima de juros diante de um choque de demanda vs. choque de oferta com credibilidade alta vs. baixa; `fallback_summary` completo. |

---

## 7. Exercícios, Verificação e Plano de Ondas (Fase 1)

- **Alvo de exercícios por capítulo:** `cap00` traz 2 perguntas `guiding`; cada capítulo de `cap01` a `cap15` traz 1–2 `checkpoint` mnemônicos *Paper-First* + 3–4 `exercise` calibrados para `introdutorio` / `empirico`, combinando contas calibradas (`numeric_check` apenas quando termina naturalmente em escalar único), estática comparativa (`variation_chain`), avaliação de afirmações causais (`claim_eval`) e crítica de dados/séries (`critique`), com intercalação (`source_chapters`) a partir de `cap02`.
- **Verificação obrigatória em Python `3.9.6`:** cada capítulo quantitativo (`cap01`–`cap15`) e cada Caderno de Problemas (`pratica-parte-01..05` + `exame-integrador`) possui script espelho `books/macroeconomia-moeda/verification/<id>_verify.py` (abrindo com `from __future__ import annotations`), validando 100% das contas derivadas e `ESTANTE_NUMERIC_CHECKS_JSON`.
- **Plano de Ondas:**

| Onda | Papéis paralelos | Fronteiras disjuntas de escrita | Entregas do *Wave Rollup* |
|---|---|---|---|
| Onda 1 | 4 Escritores (`cap00`–`cap03` + `cap01..03_verify.py`) + Construtor de Mídia A (`cover.svg`, `mapa-jornada.svg`) + `image-generator` (`cover.jpg`) | `chapters/cap00..03.yaml`, `verification/cap01..03_verify.py`, `assets/cover.*`, `assets/diagrams/mapa-jornada.svg` | Notação congelada, siglas expandidas, pontes Parte I → II, disparo de `pratica-parte-01`. |
| Onda 2 | 3 Escritores (`cap04`–`cap06` + `cap04..06_verify.py`) + Autor `pratica-parte-01` + Construtor de Mídia B (`contas-t-moeda.svg`) | `chapters/cap04..06.yaml`, `practice/pratica-parte-01.yaml`, `verification/{cap04..06,pratica_parte_01}_verify.py`, `assets/diagrams/contas-t-moeda.svg` | Rodada Adversarial em `pratica-parte-01`, pontes Parte II → III, disparo de `pratica-parte-02`. |
| Onda 3 | 3 Escritores (`cap07`–`cap09` + `cap07..09_verify.py`) + Autor `pratica-parte-02` + Revisor Adversarial `pratica-parte-01` + Construtor de Mídia C (`canais-transmissao.svg`, 3 fotos Parte III, widget `central-bank-taylor`) | `chapters/cap07..09.yaml`, `practice/pratica-parte-02.yaml`, `verification/{cap07..09,pratica_parte_02}_verify.py`, `app/src/widgets/macroeconomia-moeda/central-bank-taylor.*` | Rodada Adversarial em `pratica-parte-02`, confirmação de rótulos PT-BR do widget #1, disparo de `pratica-parte-03`. |
| Onda 4 | 3 Escritores (`cap10`–`cap12` + `cap10..12_verify.py`) + Autor `pratica-parte-03` + Revisor Adversarial `pratica-parte-02` + Construtor de Mídia D (`trilema-mundell-fleming.svg`, `bretton-woods-1944.jpg`, widgets `debt-dynamics-lab` e `open-economy-trilemma`) | `chapters/cap10..12.yaml`, `practice/pratica-parte-03.yaml`, `verification/{cap10..12,pratica_parte_03}_verify.py`, `app/src/widgets/macroeconomia-moeda/{debt-dynamics-lab,open-economy-trilemma}.*` | Rodada Adversarial em `pratica-parte-03`, confirmação de rótulos PT-BR dos widgets #2 e #3, disparo de `pratica-parte-04`. |
| Onda 5 | 3 Escritores (`cap13`–`cap15` + `cap13..15_verify.py`) + Autor `pratica-parte-04` + Revisor Adversarial `pratica-parte-03` + Construtor de Mídia E (`wall-street-1929.jpg`, `lehman-2008.jpg`, widget `macro-policy-cockpit`) | `chapters/cap13..15.yaml`, `practice/pratica-parte-04.yaml`, `verification/{cap13..15,pratica_parte_04}_verify.py`, `app/src/widgets/macroeconomia-moeda/macro-policy-cockpit.*` | Preparação da Fase 2 (`pratica-parte-05`, `exame-integrador`, apêndices A–C, registro dos 4 widgets, Hard Gate + Banca Tripla). |

---

## 8. Bibliografia Verificada Inicial (`references.yaml`)

- `[@blanchard2021macro]` — Olivier Blanchard (2021), *Macroeconomics* (8.ª ed., Pearson) — referência central de macroeconomia contemporânea (IS-LM-PC, dívida e economia aberta).
- `[@mishkin2022money]` — Frederic S. Mishkin (2022), *The Economics of Money, Banking and Financial Markets* (13.ª ed., Pearson) — moeda, bancos, canais de transmissão e bancos centrais.
- `[@mankiw2022macro]` — N. Gregory Mankiw (2022), *Macroeconomics* (11.ª ed., Macmillan / Worth) — contabilidade nacional, inflação, desemprego e ciclos.
- `[@boe2014money]` — Michael McLeay, Amar Radia & Ryland Thomas / Bank of England (2014), *Money Creation in the Modern Economy* (*Quarterly Bulletin*, Q1 2014) — referência definitiva sobre criação bancária endógena de moeda.
- `[@taylor1993discretion]` — John B. Taylor (1993), *Discretion versus Policy Rules in Practice* (*Carnegie-Rochester Conference Series on Public Policy*, 39) — formulação original da Regra de Taylor.
- `[@sargent1981unpleasant]` — Thomas J. Sargent & Neil Wallace (1981), *Some Unpleasant Monetarist Arithmetic* (*Federal Reserve Bank of Minneapolis Quarterly Review*, 5(3)) — interação entre política fiscal e inflação / dominância fiscal.
- `[@bernanke2022monetary]` — Ben S. Bernanke (2022), *21st Century Monetary Policy: The Federal Reserve from the Great Inflation to COVID-19* (W. W. Norton) — ZLB, *Quantitative Easing*, *forward guidance* e choque pós-2020.
- `[@franco2017moeda]` — Gustavo H. B. Franco (2017), *A Moeda e a Lei: Uma História das Instituições Monetárias Brasileiras, 1933–2013* (Zahar) — instituições monetárias brasileiras, indexação e Plano Real.
- `[@bacha1997plano]` — Edmar L. Bacha (1997), *Plano Real: Uma Segunda Avaliação* (em *O Plano Real e Outras Experiências Internacionais de Estabilização*, Brasília: IPEA / CEPAL, pp. 179–202) — mecanismo da URV e estabilização de 1994.
- `[@giambiagi2016economia]` — Fabio Giambiagi, André Villela, Lavínia Barros de Castro & Jennifer Hermann (2016), *Economia Brasileira Contemporânea: 1945–2015* (3.ª ed., Elsevier / GEN) — trajetória macroeconômica brasileira pós-1945 e tripé macroeconômico.
- `[@eichengreen2019globalizing]` — Barry Eichengreen (2019), *Globalizing Capital: A History of the International Monetary System* (3.ª ed., Princeton University Press) — padrão-ouro, Bretton Woods, câmbio flutuante e trilema.
- `[@reinhart2009different]` — Carmen M. Reinhart & Kenneth S. Rogoff (2009), *This Time Is Different: Eight Centuries of Financial Folly* (Princeton University Press) — evidência empírica de crises bancárias, cambiais e soberanas.
- `[@minsky1986stabilizing]` — Hyman P. Minsky (1986), *Stabilizing an Unstable Economy* (Yale University Press) — Hipótese da Instabilidade Financeira (*hedge*, especulativo, *Ponzi*).
- `[@tooze2018crashed]` — Adam Tooze (2018), *Crashed: How a Decade of Financial Crises Changed the World* (Viking) — Crise Financeira Global de 2008, crise da Zona do Euro e bancos centrais.
- `[@keynes1936general]` — John Maynard Keynes (1936), *The General Theory of Employment, Interest and Money* (Macmillan) — demanda agregada, desemprego involuntário e multiplicador fiscal.
- `[@friedman1963monetary]` — Milton Friedman & Anna Jacobson Schwartz (1963), *A Monetary History of the United States, 1867–1960* (Princeton University Press) — papel da contração monetária na Grande Depressão.
- `[@ibge2024ipca]` — IBGE (2024), *Sistema Nacional de Índices de Preços ao Consumidor (IPCA) e Contas Nacionais / PNAD Contínua* — séries oficiais brasileiras de inflação, PIB e emprego.
- `[@bcb2024sgs]` — Banco Central do Brasil (2024), *Sistema Gerenciador de Séries Temporais (SGS)* — Selic, dívida bruta do governo geral, câmbio e agregados monetários.
- `[@fred2024series]` — Federal Reserve Bank of St. Louis (2024), *FRED — Federal Reserve Economic Data* — séries oficiais de Fed Funds, CPI, desemprego e PIB dos EUA.
- `[@imf2024weo]` — International Monetary Fund (2024), *World Economic Outlook Database* — séries comparadas internacionais de PIB, inflação e dívida pública.
- `[@worldbank2024wdi]` — World Bank (2024), *World Development Indicators (WDI)* — PIB per capita em PPC e indicadores de desenvolvimento comparados.

---

## 9. Checklist de Aprovação Humana (Fase 0)

- [x] `book.yaml` inicial, coletânea (`economia-financas`) e `CATALOG.md` (`sync-catalog`) consistentes.
- [x] `profile` (`introdutorio`, com justificativa) e `epistemic_mode` (`empirico`) definidos conforme preferências do usuário.
- [x] Escopo *in/out*, pré-requisitos, fio condutor (circuito dos 4 balanços) e voz editorial congelados.
- [x] Paleta (WCAG AAA verificada ≥ 8,20:1) e conceito da capa definidos.
- [x] DAG de 16 capítulos em 5 Partes sem inversões, prefixos de ID e mapa de 5 Cadernos de Problemas + Exame Integrador (com scripts espelho Python `3.9.6` e sem ID reservado `problemas`) conferidos.
- [x] Convenções, notação, *runner* `python` e contratos de mídia (com procedência real verificada no Wikimedia Commons para todos os `photo`/`archival`) congelados.
- [x] `references.yaml` inicial verificado e populado.
- [x] **Aprovação explícita do usuário registrada para disparar a Fase 1 (2026-12-08).**
