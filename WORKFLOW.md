# Pipeline Multiagente, Papéis e Quality Gate (`WORKFLOW.md`)

> **Manual operacional do processo de produção de livros** para todos os agentes deste repositório.
>
> Define as **5 fases de produção**, o **catálogo oficial dos 6 papéis canônicos**, as **regras de isolamento para execução paralela sem conflitos**, o **Quality Gate objetivo**, a **rubrica calibrada por perfil (0–10)** da Banca Tripla e o **fluxo de manutenção pós-publicação**.

---

## 1. Visão Geral do Pipeline (5 Fases)

A governança segue o princípio **"alinhar forte no início, escalar em paralelo com segurança"**:
- **Marco de aprovação humana:** ocorre na **Fase 0 (`SPEC.md`)**. Aprovado o `SPEC.md`, as **Fases 1 a 4 rodam autonomamente em paralelo** até o livro passar pelo Quality Gate final.
- **Fonte única de verdade (*Single Source of Truth*, SSOT):** `books/<slug>/book.yaml` é a fonte única de verdade lida pela aplicação web Estante (React); `CATALOG.md` é um índice espelhado e conferido pelo `Coordenador`.

```text
[Fase 0: Projeto, Contratos & Pré-Requisitos] ──► Aprovação Humana do SPEC.md
        │
        ▼
[Fase 1: Produção Paralela em Ondas]          ──► Escritor (YAML + verification/)
        │  └── Wave Rollup entre ondas             || Construtor de Mídia (Widget Sandbox / SVG / Manim)
        ▼
[Fase 2: Integração & Gate Técnico]           ──► Costura de Partes + Apêndices + validate-book
        │                                          + scripts/verify-book + URLs/tempo + Vite Build
        ▼
[Fase 3: Banca Tripla Paralela]               ──► Especialista de Domínio
        │                                          || Estudante Autodidata
        │                                          || Auditor Visual & UX
        ▼
[Fase 4: Revisão, Revalidação & Liberação]    ──► Correção Paralela (Escritor / Construtor de Mídia)
                                                   + Revalidação Focalizada ──► revisado ──► publicado
```

---

## 2. Catálogo Oficial de Papéis

Use sempre os **6 nomes canônicos** abaixo em todos os artefatos, mensagens e relatórios:

| Papel Canônico (`id`) | Responsabilidade Única | Guias Obrigatórios | Permissão de Escrita |
|---|---|---|---|
| **Coordenador** (`coordinator`) | Conduz a Fase 0 com o usuário, verifica pré-requisitos do `app/`, congela contratos, orquestra ondas paralelas e *Wave Rollups*, delega/integra apêndices e registro global de *widgets*, consolida a Banca Tripla e garante o *Quality Gate*. | Todos os guias (`AGENTS.md`, `PEDAGOGY.md`, `STYLE_GUIDE.md`, `BLOCK_SCHEMA.md`, `WORKFLOW.md`, `BOOK_SPEC_TEMPLATE.md`, `CATALOG.md`) + `books/<slug>/SPEC.md` | `books/<slug>/SPEC.md`, `books/<slug>/book.yaml`, `books/<slug>/references.yaml`, `books/collections.yaml`, `CATALOG.md`, registro global de *widgets*, dependências base do `app/` (Fase 0) e apêndices curtos de índice |
| **Escritor** (`writer`) | Redige capítulos atômicos (ou apêndices delegados) em YAML usando os **21 blocos atômicos** seguindo a anatomia pedagógica e cria o *script* persistente de verificação computacional do próprio capítulo (quando aplicável ao *runner* do `SPEC.md`). | `AGENTS.md`, `PEDAGOGY.md`, `STYLE_GUIDE.md`, `BLOCK_SCHEMA.md`, `WORKFLOW.md`, `books/<slug>/SPEC.md` | **Apenas** os arquivos `books/<slug>/chapters/capXX.yaml` (ou `books/<slug>/appendices/*.yaml`) atribuídos e `books/<slug>/verification/capXX_verify.<ext>` do próprio capítulo |
| **Construtor de Mídia** (`media_builder`) | Constrói em paralelo os *widgets* React (`interactive_lab`), diagramas SVG/React (`diagram`), arte da capa (`assets/cover.jpg` via subagente `image-generator` ou `assets/cover.svg`), ilustrações e ativos visuais (`assets/images/` para `figure` e `gallery`) e animações Manim + pôsteres (`animation`) conforme contratos congelados no `SPEC.md`, validando *widgets* no *Widget Sandbox* *dev-only*. | `AGENTS.md`, `STYLE_GUIDE.md`, `BLOCK_SCHEMA.md`, `WORKFLOW.md`, `books/<slug>/SPEC.md` (+ consulta a `PEDAGOGY.md` em previsão/acessibilidade) | **Apenas** as entregas atribuídas com fronteiras disjuntas: `app/src/widgets/<slug>/<widget-id>.tsx` e os caminhos específicos em `books/<slug>/assets/cover.jpg`, `assets/cover.svg`, `assets/diagrams/<arquivo>`, `assets/images/<arquivo>` ou `assets/animations/<arquivo>` (nunca a pasta `assets/` inteira quando houver múltiplos `Construtor de Mídia`) |
| **Especialista de Domínio** (`reviewer_expert`) | Audita rigor factual, matemático, técnico e de código; recomputa **independentemente** (sem reusar o *script* do `Escritor`) 100% dos exemplos, gráficos (`chart`) e soluções quando aplicável ao domínio; verifica fidelidade semântica de todas as citações (inclusive `timeline.events[].cite`) e procedência de fontes visuais (`photo`, `archival`, `map`). | `AGENTS.md`, `STYLE_GUIDE.md`, `BLOCK_SCHEMA.md`, `WORKFLOW.md`, `books/<slug>/SPEC.md` (+ consulta a `PEDAGOGY.md` em soluções em 4 partes) | **Somente leitura** no repositório (*scripts* efêmeros de recomputação independente exclusivamente em `/tmp/<slug>_reviewer_expert_<id>/`) |
| **Estudante Autodidata** (`reviewer_student`) | Lê o livro linearmente do `cap00` ao fim simulando o público-alvo do `SPEC.md`; detecta saltos cognitivos, referências adiantadas, soluções telegráficas, desvio do perfil de tom e desvios de PT-BR. | `AGENTS.md`, `PEDAGOGY.md`, `STYLE_GUIDE.md`, `WORKFLOW.md`, `books/<slug>/SPEC.md` | **Somente leitura** no repositório |
| **Auditor Visual & UX** (`reviewer_visual`) | Abre o *build* real do app React no navegador, captura *screenshots* em **Claro / Sépia / Escuro** e ***Desktop* + *Mobile***, testa a interatividade real dos *widgets*, animações, *Lightbox* e `hotspots` de `figure`, controles de `gallery` (`grid`/`carousel`/`compare`) e `timeline`, e inspeciona acessibilidade, erros de console, capa 3D (`cover.jpg`/`cover.svg`), `chart` (Okabe-Ito), diagramas, fórmulas e tabelas. | `AGENTS.md`, `STYLE_GUIDE.md`, `BLOCK_SCHEMA.md`, `WORKFLOW.md`, `books/<slug>/SPEC.md` (+ consulta a `PEDAGOGY.md` em *split-attention*) | **Somente leitura** no repositório (*screenshots* temporários exclusivamente em `/tmp/<slug>_reviewer_visual_<ciclo>/`) |

---

## 3. Detalhamento das 5 Fases e Máquina de Estados

### Fase 0 — Projeto, Contratos, Pré-Requisitos e Bibliografia Verificada *(Coordenador + Usuário)*

Antes de gerar uma única linha de capítulo:
1. **Projeto do livro:** preencher `books/<slug>/SPEC.md` seguindo [BOOK_SPEC_TEMPLATE.md](BOOK_SPEC_TEMPLATE.md) (domínio, público-alvo, perfil `introdutorio | pratico | academico`, pré-requisitos, escopo explícito *in/out*, paleta e conceito da capa).
2. **Arquitetura em grafo acíclico dirigido (*Directed Acyclic Graph*, DAG):** fechar o DAG de Partes e capítulos atômicos (6–15 min cada), provando que **nenhum capítulo exige conceito de um capítulo posterior**. Em livros extensos (25–35 capítulos), agrupar o DAG em **ondas topológicas** de 3–5 capítulos sem dependência mútua.
3. **Notação e prefixo de IDs:** congelar a **Tabela de Notação e Convenções** do livro e definir a convenção de prefixo por capítulo em todos os IDs (`capXX-...`, `eq-capXX-...`, `ex-capXX-NN`, `diag-capXX-...`, `lab-capXX-...`) para garantir zero colisão entre ondas paralelas.
4. **Runner de verificação computacional:** declarar explicitamente no `SPEC.md` o *runner* (ou combinação de *runners*) por linguagem/domínio para `books/<slug>/verification/` e blocos `executable: true`:
   - `python`, `cargo/rustc`, `tsx`, `sqlite3`;
   - estratégia explícita de *mock* ou *skip* controlado para `cuda` em ambientes sem unidade de processamento gráfico (*Graphics Processing Unit*, GPU), validando lógica, *shapes* e sintaxe em unidade central de processamento (*Central Processing Unit*, CPU) ou *mock*;
   - `none` para livros não-*STEM* (Ciência, Tecnologia, Engenharia e Matemática) ou puramente conceituais sem verificação executável.
5. **Contratos de Mídia, Figuras, Dados e *Widgets*:** congelar os contratos de todos os blocos visuais (`diagram`, `interactive_lab`, `animation`, `figure`, `gallery`, `timeline`, `chart` — dentre os **21 blocos atômicos** de [BLOCK_SCHEMA.md](BLOCK_SCHEMA.md)), incluindo ID exato, schema Zod de `props`, caminho em `assets/` ou `app/src/widgets/<slug>/`, conceito da capa (`cover_image` / `cover_svg`) e, obrigatoriamente, origem documental, ano e licença para toda imagem `photo`, `archival` ou `map` (jamais geradas por IA).
6. **Pré-requisitos do `app/`:** o `Coordenador` audita e instala antecipadamente quaisquer dependências necessárias em `app/package.json` e componentes base compartilhados antes da Fase 1. Durante as ondas paralelas, **`npm install` (e qualquer edição em `package.json` ou *lockfile*) é estritamente proibido para subagentes**.
7. **Bibliografia, coletânea e metadados iniciais:** pesquisar, verificar em fontes primárias e popular `books/<slug>/references.yaml`, registrar ou conferir a coletânea em `books/collections.yaml` (quando aplicável), criar `books/<slug>/book.yaml` (`status: planejado`, `version: "0.1"`) e espelhar a entrada em `CATALOG.md`.
8. **Gate Humano:** apresentar `books/<slug>/SPEC.md` ao usuário e aguardar aprovação explícita. Somente após a aprovação o `Coordenador` atualiza `status: em_producao` em `SPEC.md`, `book.yaml` e `CATALOG.md` e inicia a Fase 1.

---

### Fase 1 — Produção Paralela em Ondas, *Wave Rollup* e Widget Sandbox *(Escritor || Construtor de Mídia)*

- Durante cada onda ativa, `SPEC.md`, `book.yaml`, `references.yaml`, `books/collections.yaml`, `CATALOG.md` e o registro global de *widgets* permanecem **estritamente somente leitura** para todos os subagentes.
- **Ondas de `Escritor` (3–5 capítulos sem dependência mútua por onda):**
  - Cada `Escritor` trabalha exclusivamente nos seus `books/<slug>/chapters/capXX.yaml` (com `status: rascunho` até a aprovação do Quality Gate) e, quando o *runner* do `SPEC.md` for diferente de `none`, escreve o script persistente de verificação em `books/<slug>/verification/capXX_verify.<ext>` cobrindo todos os cálculos numéricos, tabelas derivadas, soluções e trechos `executable: true` do capítulo.
  - Todo ID criado pelo `Escritor` deve carregar o prefixo do capítulo (`capXX-...`, `eq-capXX-...`, `ex-capXX-NN`) para impedir colisões entre ondas.
  - Se um `Escritor` identificar necessidade de nova referência bibliográfica, **nunca** edita `references.yaml` diretamente — registra a solicitação na entrega para que o `Coordenador` verifique a fonte primária e a incorpore no *Wave Rollup* entre ondas.
- **Continuidade entre ondas (*Wave Rollup*, conduzido pelo `Coordenador`):**
  - Ao término de cada onda topológica (especialmente crítico em livros de 25–35 capítulos), antes de disparar a onda seguinte, o `Coordenador` verifica fontes de eventuais citações solicitadas, incorpora-as em `references.yaml` e publica um **resumo somente leitura de *Wave Rollup*** para os agentes `Escritor` da próxima onda contendo:
    1. Ponte final e fechamento narrativo de cada capítulo concluído na onda;
    2. Exemplos condutores ativos (*running examples*) e seus parâmetros/datasets;
    3. Siglas já expandidas na primeira ocorrência (evitando reexpansões redundantes ou siglas órfãs);
    4. Âncoras e IDs exportados disponíveis para referências cruzadas (`capXX-...`, `eq-capXX-...`, `ex-capXX-NN`);
    5. **Novas chaves já verificadas e incorporadas em `references.yaml`** entre ondas, prontas para uso imediato na onda seguinte.
- **Trilha paralela de `Construtor de Mídia` + *Widget Sandbox* *dev-only*:**
  - Simultaneamente às ondas de texto, cada `Construtor de Mídia` atua estritamente nas fronteiras disjuntas atribuídas (`app/src/widgets/<slug>/<widget-id>.tsx` e caminhos específicos em `assets/cover.jpg`, `assets/cover.svg`, `assets/diagrams/<arquivo>`, `assets/images/<arquivo>` ou `assets/animations/<arquivo>`).
  - **Capa editorial e ativos visuais:** gera a capa ilustrada `assets/cover.jpg` via subagente `image-generator` (arte *full-bleed* 3:4 sem texto embutido, conforme [STYLE_GUIDE.md](STYLE_GUIDE.md)) — ou a arte vetorial `assets/cover.svg` — e prepara ilustrações conceituais (`kind: illustration`) e arquivos verificados para `figure` e `gallery` (respeitando a proibição absoluta de gerar com IA imagens `photo`, `archival` ou `map`).
  - Para validar *widgets* React (`interactive_lab`) isoladamente na Fase 1 **sem tocar no registro global de *widgets***, o `Construtor de Mídia` utiliza o ***Widget Sandbox* *dev-only*** do `app/`, que descobre *widgets* automaticamente via Vite (`import.meta.glob`) na rota de desenvolvimento `/sandbox/<slug>/<widget>`.
  - Antes de concluir a entrega na Fase 1, todo widget deve passar localmente em três verificações:
    1. Checagem de tipos TypeScript (`tsc --noEmit`);
    2. Teste unitário do schema Zod de `props` (aceitando *props* válidas do contrato e rejeitando inválidas);
    3. Inspeção visual/interativa no `/sandbox/<slug>/<widget>` em Claro, Sépia e Escuro.
  - Renders intermediários (ex.: frames Manim ou testes temporários) ficam exclusivamente em `/tmp/<slug>_media_builder_<id>/` e são limpos antes do retorno.

---

### Fase 2 — Costura Narrativa, Apêndices, Integração e Gate Técnico Automático *(Coordenador + Escritor sob delegação)*

1. **Costura narrativa entre Partes:** antes de congelar o texto para a Banca Tripla, o `Coordenador` (ou `Escritor` dedicado em passagem leve e coordenada) verifica as transições entre Partes do livro, garantindo continuidade de voz, pontes entre o encerramento de uma Parte e a abertura da seguinte e ausência de repetições inadvertidas entre ondas.
2. **Apêndices (`appendices/*.yaml`):** o `Coordenador` delega a redação de apêndices substantivos (ex.: Glossário detalhado, Implementação de Referência, Formulário comentado) a subagentes `Escritor` com fronteiras disjuntas, podendo redigir diretamente apenas apêndices curtos de índice ou consolidação mecânica de notação.
3. **Integração global:** o `Coordenador` conecta os *widgets* entregues ao registro global do `app/`, verifica a vinculação da capa editorial (`theme.cover_image` / `theme.cover_svg`) e da coletânea (`book.yaml.collection` $\leftrightarrow$ `books/collections.yaml`), confere a consistência entre `books/<slug>/book.yaml` (SSOT) e `CATALOG.md` e valida a indexação de busca da Estante.
4. **Bateria Técnica Determinística** (todos os verificadores bloqueantes devem encerrar com **exit code 0** antes da Fase 3):
   - **`validate-book <slug>`:** valida integralmente as 14 regras do [BLOCK_SCHEMA.md](BLOCK_SCHEMA.md) sobre os **21 blocos atômicos** (schema Zod estrito, KaTeX, existência de todas as `[@chave]`, `quote.cite`, `timeline.events[].cite` e `references.items[].cite` em `references.yaml`, unicidade de IDs, *links* internos, existência física de arquivos em `assets/` — incluindo `cover_image`, `cover_svg`, `figure` e `gallery` —, validação de `books/collections.yaml`, registro de *widgets* + validação de `props`, `alt`/`fallback_summary`/`poster`/`predict_prompt`, `figure.split`, `gallery.compare`, séries/anotações de `chart` e `hint`/`solution`).
   - **Cálculo/conferência automática de `reading_time_min`:** calcula e confere o tempo estimado de leitura de cada capítulo (emitindo **aviso** sempre que um capítulo atômico ultrapassar **18 min**, sinalizando possível necessidade de enxugamento ou divisão).
   - **Verificação de URLs externas:** testa os links externos de `references.yaml` e eventuais referências do livro — respostas **`404` ou falha de Sistema de Nomes de Domínio (*Domain Name System*, DNS) constituem erro bloqueante**; respostas **`403` ou `429`** (bloqueio anti-bot/limite de taxa) geram **aviso manual** que o `Coordenador` confere e documenta antes de seguir.
   - **`scripts/verify-book <slug>` *(quando aplicável ao domínio/perfil do `SPEC.md`)*:** executa toda a suíte persistente em `books/<slug>/verification/` (`capXX_verify.<ext>`) e valida os trechos `executable: true` usando o(s) *runner*(s) declarados no `SPEC.md` (`python`, `cargo/rustc`, `tsx`, `sqlite3`, *mock*/*skip* controlado de `cuda`; ignorado quando o `SPEC.md` definir `runner: none`).
   - **Build de produção do app React:** `npm run build` (TypeScript estrito + Vite) com **0 erros**.

---

### Fase 3 — Banca Tripla Independente em Paralelo *(Somente Leitura)*

O `Coordenador` dispara **3 auditores independentes em paralelo** (sem viés de autoria e estritamente proibidos de editar o repositório):

1. **`Especialista de Domínio`:** revisa correção técnica/científica/histórica, provas e argumentos, qualidade do código executável e fidelidade semântica de todas as citações contra `references.yaml`. Quando o `SPEC.md` definir *runner* computacional, realiza **recomputação independente** em `/tmp/<slug>_reviewer_expert_<id>/` (sem confiar cegamente no `capXX_verify.<ext>` do `Escritor`) para garantir ausência de erro compartilhado.
2. **`Estudante Autodidata`:** lê linearmente `cap00` $\to$ último capítulo e apêndices simulando o público-alvo do `SPEC.md`, testando curva cognitiva, ausência de referências adiantadas, eficácia de checkpoints e exemplos guiados, qualidade das dicas sem *spoiler*, completude das soluções em 4 partes, aderência ao perfil (`introdutorio` / `pratico` / `academico`) e conformidade de PT-BR (Novo Acordo Ortográfico).
3. **`Auditor Visual & UX`:** renderiza o *build* de produção do `app/` no navegador, captura *screenshots* em `/tmp/<slug>_reviewer_visual_<ciclo>/` cobrindo **Claro / Sépia / Escuro** e ***Desktop* + *Mobile***, testa a interatividade real de todos os `interactive_lab`, controles de `animation`, ***Lightbox* e `hotspots` de `figure`**, **modos `grid`/`carousel`/`compare` de `gallery`** e expansão de `details` em `timeline`, inspeciona o console do navegador (zero erros/*warnings* críticos), avalia acessibilidade (`alt`, contraste WCAG AA, foco/teclado, `fallback_summary`) e confere legibilidade da **capa 3D na Estante (`cover.jpg`/`cover.svg`)**, gráficos **`chart`** (paleta Okabe-Ito e anotações nos eixos), diagramas (sem *split-attention*), fórmulas e tabelas.

Cada auditor devolve suas notas nas dimensões sob sua responsabilidade e uma lista estruturada de achados em **3 severidades**, sempre com localização exata (`arquivo:bloco/id` ou `rota/tema/viewport`):
- **`CRÍTICO`** — erro factual, matemático ou de código real; prova quebrada; citação inventada ou atribuída ao mecanismo errado; widget quebrado, erro de console ou visual ilegível; erro de schema ou link interno quebrado.
- **`IMPORTANTE`** — salto cognitivo relevante; hipótese implícita importante; inversão pedagógica; solução incompleta/telegráfica; problema moderado de contraste, acessibilidade ou layout; desvio sistemático de PT-BR ou do perfil de tom.
- **`MENOR`** — polimento de prosa, microajuste estético ou sugestão didática opcional.

---

### Fase 4 — Correção Paralela, Revalidação Focalizada e Liberação *(Quality Gate)*

1. **Consolidação determinística:** o `Coordenador` reúne os 3 pareceres em um relatório único, aplica a regra de consolidação da Seção 5 (inclusive eventual conciliação em divergência `> 1,5` ponto) e calcula a **Nota Final Ponderada (0–10)** conforme o perfil do livro.
2. **Critérios obrigatórios do Quality Gate para aprovação (`revisado`):**
   - `validate-book <slug>` = **0 erros** (com URLs `404`/DNS zeradas e eventuais avisos `403`/`429` ou `reading_time_min > 18` verificados);
   - `scripts/verify-book <slug>` = **100% aprovado** *(quando aplicável ao domínio/perfil do `SPEC.md`)*;
   - `npm run build` (TypeScript + Vite) = **0 erros**;
   - Banca Tripla = **`Críticos abertos = 0`**, **`Importantes abertos = 0`** e **Nota Final Ponderada $\ge 9{,}00 / 10{,}00$**.
   - **Regra estrita de *waiver* para `Importante`:** só é admitido *waiver* documentado pelo `Coordenador` quando um achado `IMPORTANTE` **conflitar diretamente com o escopo congelado do `SPEC.md`** (por exemplo, sugerir inclusão de tópico explicitamente listado em *"O que FICA FORA"*). Todo *waiver* deve conter justificativa objetiva vinculada ao `SPEC.md` e constar em destaque no resumo final apresentado ao usuário.
3. **Loop automático de correção (máximo de 2 ciclos):**
   - Se qualquer critério falhar, o `Coordenador` dispara subagentes **`Escritor`** (para texto, YAML, apêndices e `verification/capXX_verify.<ext>`) e **`Construtor de Mídia`** (para widgets, diagramas, capa e animações) em paralelo, com fronteiras estritamente disjuntas por arquivo/entrega.
   - Concluídas as correções, o `Coordenador` reexecuta integralmente o Gate Técnico da Fase 2 e aciona **revalidação focalizada** apenas dos auditores impactados nos itens alterados **e nos capítulos dependentes diretos no DAG** sempre que a alteração tocar notação, definição central, âncora/ID ou contrato de mídia/widget (*proteção contra regressão downstream*).
   - **Escalonamento:** se após **2 ciclos automáticos** ainda restar critério pendente ou bloqueio estrutural, o `Coordenador` interrompe o loop, **mantém `status: em_producao`** em `SPEC.md`, `book.yaml` e `CATALOG.md`, e escala ao usuário com diagnóstico objetivo dos bloqueios.
4. **Limpeza, transição de estado e liberação:**
   - Apagar integralmente todos os diretórios temporários em `/tmp/` (incluindo `/tmp/<slug>_reviewer_visual_<ciclo>/`, `/tmp/<slug>_reviewer_expert_<id>/` e eventuais pastas de `media_builder`/`writer`).
   - Atualizar `status: revisado` em todos os `chapters/capXX.yaml` e em `books/<slug>/book.yaml` (além de `SPEC.md` e espelho `CATALOG.md`) ao aprovar o Quality Gate.
   - Ao efetivar a liberação na Estante web, promover `books/<slug>/book.yaml` para `status: publicado` e `version: "1.0"`, espelhar em `SPEC.md` e `CATALOG.md`, e entregar o resumo final ao usuário (com nota consolidada, eventuais *waivers* documentados e link para o livro na Estante).

---

### 3.1 Máquina de Estados (`status`, `version` e SSOT)

Os enums permitidos são fechados:
- **Livro (`SPEC.md`, `book.yaml`, `CATALOG.md`):** `planejado | em_producao | revisado | publicado`
- **Capítulo (`chapters/capXX.yaml`):** `rascunho | revisado`

| Momento do Pipeline | `SPEC.md` (`status`) | `book.yaml` — SSOT (`status` / `version`) | `chapters/*.yaml` (`status`) | `CATALOG.md` *(espelho)* | Significado Operacional |
|---|---|---|---|---|---|
| **Fase 0 (em elaboração)** | `planejado` | `planejado` / `"0.1"` | *(inexistentes)* | `planejado` | Projeto em desenho; aguardando aprovação humana do `SPEC.md`. |
| **Fases 1, 2 e 3 (e loops/escalonamento da Fase 4)** | `em_producao` | `em_producao` / `"0.1"` | `rascunho` | `em_producao` | `SPEC.md` aprovado; produção, integração, auditoria ou correção em curso. Escalonamento após 2 ciclos permanece aqui. |
| **Fase 4 — Quality Gate aprovado** | `revisado` | `revisado` / `"0.1"` *(ou `"1.0-rc"` se em staging)* | `revisado` | `revisado` | **Quality Gate 100% aprovado** (0 Críticos, 0 Importantes abertos, nota $\ge 9{,}00$, builds verdes); pronto para publicação/revisão final do usuário. |
| **Fase 4 — Liberação na Estante** | `publicado` | `publicado` / `"1.0"` | `revisado` | `publicado` | **Efetivamente publicado na Estante web**, disponível ao leitor com versão estável `"1.0"`. |

> **Regra de consistência SSOT:** a Estante React lê exclusivamente `books/<slug>/book.yaml`. Sempre que o `Coordenador` alterar `status`, `version`, título ou metadados em `book.yaml`, deve sincronizar `CATALOG.md` e `SPEC.md` na mesma transição.

---

## 4. Regras de Isolamento em Paralelo (Zero *Race Conditions*)

1. **Fronteira estrita de escrita:** dois agentes paralelos **nunca** escrevem no mesmo arquivo.
   - Cada `Escritor` escreve apenas nos seus `chapters/capXX.yaml` (ou `appendices/*.yaml`) e `verification/capXX_verify.<ext>`.
   - Cada `Construtor de Mídia` escreve apenas nos seus `app/src/widgets/<slug>/<widget-id>.tsx` e caminhos específicos em `assets/cover.jpg`, `assets/cover.svg`, `assets/diagrams/<arquivo>`, `assets/images/<arquivo>` ou `assets/animations/<arquivo>`.
2. **Arquivos compartilhados congelados:** durante ondas paralelas, `SPEC.md`, `book.yaml`, `references.yaml`, `books/collections.yaml`, `CATALOG.md`, `app/package.json` (e *lockfile*) e o registro global de *widgets* são **estritamente somente leitura** para subagentes; apenas o `Coordenador` os atualiza entre ondas ou entre fases.
3. **Sem instalação de pacotes por subagentes:** `npm install` (ou alteração de dependências) é exclusivo do `Coordenador` na Fase 0.
4. **Diretórios temporários isolados e limpos:** todo arquivo efêmero (renders intermediários, scripts de recomputação independente do `Especialista de Domínio`, screenshots do `Auditor Visual & UX`) vive exclusivamente em `/tmp/<slug>_<papel>_<id>/` (para o `Auditor Visual & UX`: `/tmp/<slug>_reviewer_visual_<ciclo>/`) e é removido antes da entrega final (com varredura conclusiva pelo `Coordenador` na Fase 4).
5. **Sem polling em loop:** após disparar subagentes paralelos, o `Coordenador` aguarda reativamente as mensagens de conclusão.

---

## 5. Rubrica Padronizada da Banca Tripla (Nota 0–10)

A nota final do livro é a média ponderada de **6 dimensões**, com **pesos calibrados explicitamente pelo perfil declarado no `SPEC.md`**:

| # | Dimensão | Peso `academico` | Peso `pratico` | Peso `introdutorio` / não-computacional | Responsável pela Nota | O que mede |
|---:|---|:---:|:---:|:---:|---|---|
| **1** | **Corretude Técnica, Rigor & Precisão Factual** | **25%** | **20%** | **25%** | `Especialista de Domínio` | Provas/argumentos sem falhas, precisão científica/histórica/conceitual, ausência de alucinações ou atribuições erradas. |
| **2** | **Exatidão Numérica, Código & Exercícios/Soluções** | **20%** | **25%** | **10%** | `Especialista de Domínio` + `Estudante Autodidata` *(50% / 50%)* | Em `academico`/`pratico`: cálculos 100% verificados, código executável passando testes, dicas úteis sem *spoiler* e soluções completas em 4 partes. Em `introdutorio` ou livros não-computacionais (`runner: none`): exemplos guiados, exercícios, dicas sem *spoiler* e soluções em 4 partes, **sem exigir Python/código**. |
| **3** | **Didática, Progressão & Zero Saltos Cognitivos** | **20%** | **20%** | **25%** | `Estudante Autodidata` | Aderência ao [PEDAGOGY.md](PEDAGOGY.md), zero referências adiantadas, *Concept Image $\to$ Definition*, checkpoints eficazes, calibração exata ao perfil de tom. |
| **4** | **Qualidade Visual, Interatividade & UX Web** | **15%** | **15%** | **15%** | `Auditor Visual & UX` | Capa 3D (`cover.jpg`/`cover.svg`), diagramas sem *split-attention*, `figure` (*Lightbox*/`hotspots`), `gallery`, `timeline`, `chart` (Okabe-Ito), *labs* interativos fluidos, animações + pôsteres, legibilidade perfeita em Claro/Sépia/Escuro e *Desktop*/*Mobile*. |
| **5** | **Prosa, PT-BR & Fidelidade Bibliográfica** | **10%** | **10%** | **15%** | `Estudante Autodidata` + `Especialista de Domínio` *(50% / 50%)* | Fluidez, clareza, Novo Acordo Ortográfico, expansão de siglas na primeira ocorrência e 100% das citações fiéis a `references.yaml`. |
| **6** | **Integridade de Schema, Acessibilidade & Build** | **10%** | **10%** | **10%** | Gate Automático *(pré-requisito binário)* + `Auditor Visual & UX` *(nota 0–10)* | Gate Automático (`validate-book`, `scripts/verify-book` quando aplicável, `npm run build`) atua como trava binária; com o Gate verde, o `Auditor Visual & UX` pontua acessibilidade real, `alt`/`fallback_summary`, console do navegador limpo e renderização sem falhas. |
| | **Total** | **100%** | **100%** | **100%** | | |

### Regras Determinísticas de Consolidação

1. **Dimensões compartilhadas (Dim. 2 e Dim. 5):** a nota da dimensão é a **média aritmética 50% / 50%** entre os dois auditores responsáveis.
2. **Conciliação de divergência:** se a diferença absoluta entre as duas notas em uma dimensão compartilhada for **`> 1,5` ponto** (ex.: `9,5` vs. `7,5`), o `Coordenador` exige uma rodada curta de **conciliação fundamentada** (com evidências por `arquivo:bloco/id`) antes de calcular a média final.
3. **Dimensão 6 (pré-requisito binário):** qualquer falha em `validate-book`, `scripts/verify-book` *(quando aplicável)* ou `npm run build` bloqueia imediatamente o Quality Gate independentemente da pontuação das demais dimensões. Somente com o Gate Automático 100% verde a nota 0–10 atribuída pelo `Auditor Visual & UX` entra na média ponderada.

### Faixas de Veredito

- **`9,00 – 10,00` — Excelente (Aprovado no Quality Gate**, se `Críticos abertos = 0`, `Importantes abertos = 0` — salvo *waiver* documentado de escopo do `SPEC.md` — e Gate Técnico verde)
- **`8,00 – 8,99` — Muito Bom (Requer ciclo de polimento antes de liberar)**
- **`7,00 – 7,99` — Bom com Ressalvas (Requer revisão estrutural dos pontos falhos)**
- **`< 7,00` — Reprovado (Reescrita dirigida dos capítulos/widgets afetados)**

---

## 6. Manutenção, Erratas e Versionamento Pós-Publicação

Após a publicação (`version: "1.0"`, `status: publicado`), alterações futuras seguem versionamento semântico simplificado em `books/<slug>/book.yaml` (espelhado em `CATALOG.md`):

| Tipo de Alteração | Versão | Escopo Típico | Fluxo Obrigatório |
|---|---|---|---|
| ***Patch*** | `1.0.x` | Correção de typo, link externo quebrado, ajuste numérico pontual, correção de fórmula/código localizado ou errata sem mudar o DAG nem contratos do `SPEC.md`. | `Coordenador` ou `Escritor` (e `Construtor de Mídia` se afetar mídia) aplica a correção $\to$ executa `validate-book <slug>`, `scripts/verify-book <slug>` *(quando aplicável)* e `npm run build` $\to$ inspeção visual focalizada se houver mudança de layout/mídia $\to$ incrementa `version` em `book.yaml` e espelha em `CATALOG.md`. |
| ***Minor*** | `1.x` | Adição de novo exemplo, exercício, apêndice, widget opcional ou atualização de capítulo preservando o DAG e a notação global. | Adendo breve no `SPEC.md` registrado pelo `Coordenador` $\to$ produção focalizada (`Escritor` / `Construtor de Mídia`) $\to$ Gate Técnico completo da Fase 2 $\to$ revisão focalizada da Banca Tripla nos itens novos/alterados e dependentes diretos $\to$ incrementa `version` em `book.yaml` e espelha em `CATALOG.md`. |
| ***Major*** | `2.0` | Reestruturação de Partes ou do DAG, mudança de perfil (`introdutorio`/`pratico`/`academico`), revisão da tabela de notação global ou reescrita substancial. | Reabre formalmente a **Fase 0** (aprovação humana do novo `SPEC.md`) e executa o pipeline completo nas partes impactadas até novo Quality Gate aprovado. |
