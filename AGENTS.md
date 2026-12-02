# Constituição e Roteador para Agentes (`AGENTS.md`)

> **Ponto de entrada obrigatório** para qualquer agente que opere em livros ou na plataforma (`app/` e `scripts/`) deste repositório. Leia este arquivo primeiro antes de planejar, escrever, programar ou auditar.

---

## 1. O que é este Repositório

Este repositório é uma **editora e biblioteca universal de livros didáticos interativos**, renderizados em uma aplicação web (**Estante**) construída em **React + TypeScript (TS) + Vite**.

- **Domínio universal:** pode abrigar livros de qualquer tema — Inteligência Artificial (IA), Computação, Matemática, Engenharia, Física, Economia, Filosofia, História, Design etc. —, cada um com seu próprio perfil de profundidade (`introdutorio`, `pratico` ou `academico`).
- **Conteúdo tipado em YAML:** capítulos e apêndices são escritos em **blocos atômicos estilo Notion** validados por **Zod**, separados da camada de renderização React.
- **Autossuficiência de conteúdo e fronteira de código:** conteúdo e *assets* estáticos de cada livro são 100% autocontidos em `books/<slug>/` (`SPEC.md`, `book.yaml`, `references.yaml`, `chapters/`, `appendices/`, `verification/` opcional e `assets/`). Componentes e *widgets* React interativos vivem em `app/src/widgets/<slug>/`, referenciados pelos capítulos por identificador registrado.
- **Fonte única de verdade do catálogo:** a aplicação web Estante lê os metadados diretamente de `books/<slug>/book.yaml`; o arquivo [CATALOG.md](CATALOG.md) é um espelho mantido pelo Coordenador.

---

## 2. Mapa de Guias e Roteamento

Os seis papéis oficiais do fluxo são **Coordenador**, **Escritor**, **Construtor de Mídia**, **Especialista de Domínio**, **Estudante Autodidata** e **Auditor Visual & UX** (*User Experience*). Não carregue regras por adivinhação — consulte exatamente a fonte única de verdade da sua responsabilidade:

### 2.1 Matriz de Guias por Papel

| Guia | Fonte Única de Verdade sobre... | Quem DEVE ler antes de agir |
|---|---|---|
| **[AGENTS.md](AGENTS.md)** | Constituição do repositório, fronteiras de diretórios, roteamento e as 8 regras invioláveis. | Todos os papéis |
| **[STYLE_GUIDE.md](STYLE_GUIDE.md)** | Os 3 perfis oficiais de tom e densidade, Português Brasileiro (PT-BR) pelo Novo Acordo Ortográfico, identidade visual da Estante (Claro/Sépia/Escuro), KaTeX, código, escolha de mídia viva e honestidade bibliográfica. | Todos os papéis |
| **[WORKFLOW.md](WORKFLOW.md)** | *Pipeline* de 5 fases, papéis, isolamento em paralelo, *Quality Gate* objetivo e rubrica 0–10 da Banca Tripla. | Todos os papéis (seções da sua fase/papel) |
| **`books/<slug>/SPEC.md`** | Contrato aprovado de cada livro: perfil, Grafo Acíclico Dirigido (DAG) de capítulos sem inversões, convenções de notação e contratos congelados de *widgets* e mídia. | Todos os papéis (ao atuar em um livro) |
| **[PEDAGOGY.md](PEDAGOGY.md)** | Ciência cognitiva, capítulos atômicos, *Concept Image → Definition*, *worked examples* + *backward fading*, *checkpoints*, exercícios graduados e soluções em 4 partes. | Coordenador, Escritor, Estudante Autodidata (consulta pontual para Especialista de Domínio em soluções e Construtor de Mídia / Auditor Visual & UX em previsão e acessibilidade) |
| **[BLOCK_SCHEMA.md](BLOCK_SCHEMA.md)** | Estrutura de pastas de um livro, `books/collections.yaml`, sintaxe `InlineText`, os **21 blocos atômicos YAML** e as 14 regras de validação determinística (Zod, KaTeX, *links* e acessibilidade). | Coordenador, Escritor, Construtor de Mídia, Especialista de Domínio, Auditor Visual & UX |
| **[BOOK_SPEC_TEMPLATE.md](BOOK_SPEC_TEMPLATE.md)** | Molde do `SPEC.md` aprovado na Fase 0 de cada livro (DAG de capítulos sem inversões e contratos congelados de *widgets*/mídia). | Coordenador (Fase 0) |
| **[CATALOG.md](CATALOG.md)** | Espelho vivo da Estante mantido pelo Coordenador (livros, perfis, estado e pré-requisitos entre volumes; a fonte única de verdade é `books/<slug>/book.yaml`). | Coordenador |

### 2.2 Roteamento por Tipo de Tarefa

A Fase 0 (aprovação de `SPEC.md`) aplica-se a **novos livros** e a **mudanças estruturais de escopo**, não a erratas pontuais nem a manutenção de infraestrutura da plataforma.

| Tipo de tarefa | Fase 0 (`SPEC.md`)? | Guias prioritários | Observação operacional |
|---|---|---|---|
| **Novo livro** | **Sim (obrigatória)** | `AGENTS.md`, `BOOK_SPEC_TEMPLATE.md`, `STYLE_GUIDE.md`, `PEDAGOGY.md`, `BLOCK_SCHEMA.md`, `WORKFLOW.md`, `CATALOG.md` | Aprovar `books/<slug>/SPEC.md`, `book.yaml` e `references.yaml` antes de redigir qualquer capítulo. |
| **Errata ou expansão de livro existente** | Apenas se alterar escopo, DAG ou contratos | `AGENTS.md`, `books/<slug>/SPEC.md`, `STYLE_GUIDE.md`, `PEDAGOGY.md`, `BLOCK_SCHEMA.md`, `WORKFLOW.md` | Erratas pontuais pulam a Fase 0, mas mantêm validação determinística, verificação computacional e inspeção visual aplicável. |
| **Plataforma (`app/` e `scripts/`)** | **Não** | `AGENTS.md`, `STYLE_GUIDE.md`, `BLOCK_SCHEMA.md`, `WORKFLOW.md` | Preservar compatibilidade com os 3 temas, o leitor de blocos e os validadores; realizar inspeção visual real após mudanças de interface. |
| **Novo *widget* ou evolução do *schema*** | Se introduzir novo contrato em um livro | `AGENTS.md`, `BLOCK_SCHEMA.md`, `STYLE_GUIDE.md`, `WORKFLOW.md` (e `books/<slug>/SPEC.md`, se específico de livro) | *Widgets* de livro vivem em `app/src/widgets/<slug>/`; alterações em registros globais de *widgets* ou no *schema* ficam exclusivamente com o Coordenador. |

---

## 3. Estrutura Alvo do Repositório

```text
/
├── AGENTS.md                        # Este arquivo (constituição e roteador)
├── PEDAGOGY.md                      # Como ensinar
├── STYLE_GUIDE.md                   # Como escrever, ilustrar e escolher mídia
├── BLOCK_SCHEMA.md                  # Contrato dos 21 blocos YAML + validação Zod
├── WORKFLOW.md                      # Pipeline multiagente + rubrica 0–10
├── BOOK_SPEC_TEMPLATE.md            # Molde do SPEC.md de cada livro
├── CATALOG.md                       # Espelho vivo da Estante (mantido pelo Coordenador)
├── app/                             # Aplicação web React + TS + Vite (Estante + Leitor)
│   └── src/widgets/<slug>/          # Componentes e widgets React interativos de cada livro
├── scripts/                         # validate-book, checagem numérica e utilitários de build
└── books/
    ├── collections.yaml             # (Opcional) Coletâneas/trilhas temáticas na Estante
    └── <slug>/                      # Conteúdo e assets estáticos 100% autocontidos
        ├── SPEC.md                  # Contrato aprovado do livro
        ├── book.yaml                # Fonte única de verdade lida pela Estante
        ├── references.yaml          # Referências bibliográficas verificadas do livro
        ├── chapters/                # Capítulos em blocos atômicos YAML
        ├── appendices/              # Apêndices (notação, glossário, soluções etc.)
        ├── verification/            # (Opcional) Scripts persistentes de verificação
        └── assets/                  # Capa 3D (cover.jpg / cover.svg), diagramas, figuras, animações e imagens estáticas
```

---

## 4. As 8 Regras Invioláveis

1. **Nunca pule a Fase 0:** nenhum agente começa a escrever capítulos de um livro sem um `books/<slug>/SPEC.md` explicitamente aprovado pelo usuário (com perfil, DAG sem inversões, contratos de mídia, `book.yaml` e `references.yaml` verificados). Erratas pontuais e manutenção de infraestrutura (`app/` e `scripts/`) dispensam nova Fase 0, salvo quando alteram o escopo estrutural do livro.
2. ***Schema* estrito acima de tudo:** capítulos e apêndices usam **exclusivamente** os **21 blocos atômicos** de [BLOCK_SCHEMA.md](BLOCK_SCHEMA.md) (os 17 originais mais `figure`, `gallery`, `timeline` e `chart`). Zero *HyperText Markup Language* (HTML) cru e zero Markdown de bloco dentro de `InlineText`.
3. **Honestidade epistemológica absoluta:** nunca invente citações, autores, anos, *Uniform Resource Locators* (URLs), imagens documentais (`photo`, `archival`, `map`) ou números experimentais. Toda referência em `[@chave]`, `quote.cite`, `timeline.events[].cite` e `references.items[].cite` deve existir e corresponder fielmente ao item verificado em `books/<slug>/references.yaml`.
4. **Verificação computacional obrigatória:** todo cálculo numérico em exemplos (`worked_example`), tabelas, gráficos (`chart`), fórmulas, *checkpoints*, provas ou soluções — bem como todo código marcado `executable: true` — deve ser validado via script Python ou *runtime* da linguagem antes da entrega, com scripts persistentes mantidos em `books/<slug>/verification/`. Livros conceituais ou não *Science, Technology, Engineering, and Mathematics* (STEM), sem cálculos nem código executável, registram `N/A` (não aplicável) no `SPEC.md`.
5. **Isolamento estrito em paralelo:** agentes paralelos **nunca** escrevem no mesmo arquivo. Arquivos compartilhados (`SPEC.md`, `book.yaml`, `references.yaml`, `books/collections.yaml`, `CATALOG.md`, registros globais de *widgets* e componentes e arquivos compartilhados de `app/`, como `package.json` e *tokens* de *Cascading Style Sheets* (CSS)) ficam congelados durante ondas paralelas e são atualizados apenas pelo Coordenador.
6. **PT-BR impecável:** siga rigorosamente o Novo Acordo Ortográfico (lista em [STYLE_GUIDE.md](STYLE_GUIDE.md)), use aspas tipográficas (`“...”`) na prosa, mantenha termos técnicos consagrados em inglês em *itálico* e expanda toda sigla na primeira ocorrência.
7. **Inspeção visual real obrigatória:** nenhuma mídia — incluindo a **capa 3D na Estante (`assets/cover.jpg` via `theme.cover_image`, gerada pelo subagente `image-generator` quando aplicável, ou `assets/cover.svg`, em *Scalable Vector Graphics*, SVG)**, `diagram`, `interactive_lab`, `animation`, `figure`, `gallery`, `timeline` e `chart` — nem página de livro é aprovada sem renderização real no navegador em **Claro, Sépia e Escuro** (*Desktop* e *Mobile*), confirmando contraste, *Lightbox*, responsividade e zero sobreposições.
8. **Higiene do *workspace*:** todo arquivo temporário (scripts efêmeros, *renders* Manim intermediários, *screenshots* de auditoria) vive em `/tmp/<slug>_<papel>_<id>/`. Subagentes limpam seu próprio diretório temporário antes de retornar, **exceto** as evidências visuais da Fase 3, mantidas até a limpeza final da Fase 4 conduzida pelo Coordenador.
