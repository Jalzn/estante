# Catálogo da Biblioteca (`CATALOG.md`)

> Índice editorial vivo dos livros mantidos neste repositório — espelho humano e para agentes atualizado exclusivamente pelo **Coordenador** (ver [WORKFLOW.md](WORKFLOW.md)).

---

## Estante de Livros

| Vol. | Livro (`slug`) | Domínio | Perfil | Escopo | Versão | Nota | Status | Pré-requisitos (volumes) | Artefatos |
|---:|---|---|---|---|---|---:|---|---|---|
| 01 | `fundamentos-dl-mlp` — Fundamentos Matemáticos do Aprendizado Profundo | Inteligência Artificial | `academico` | 24 cap. · 3 ap. | `2.0` | 9,89 | `publicado` | — | [SPEC](books/fundamentos-dl-mlp/SPEC.md) · [book.yaml](books/fundamentos-dl-mlp/book.yaml) |
| 02 | `china-moderna` — A China Moderna: Estado, Economia e Sociedade | História e Economia Política | `academico` | 26 cap. · 3 ap. | `1.1` | `9,79` | `publicado` | — | [SPEC](books/china-moderna/SPEC.md) · [book.yaml](books/china-moderna/book.yaml) |
| 03 | `transformers-llms` — Transformers e Grandes Modelos de Linguagem | Inteligência Artificial | `academico` | 28 cap. · 3 ap. | `1.0` | `9,81` | `publicado` | `fundamentos-dl-mlp` (Vol. 01) | [SPEC](books/transformers-llms/SPEC.md) · [book.yaml](books/transformers-llms/book.yaml) |
| 04 | `vlms-multimodal` — Modelos Visão-Linguagem e IA Multimodal | Inteligência Artificial | `academico` | 26 cap. · 3 ap. | `1.0` | `9,83` | `publicado` | `fundamentos-dl-mlp` (Vol. 01), `transformers-llms` (Vol. 03) | [SPEC](books/vlms-multimodal/SPEC.md) · [book.yaml](books/vlms-multimodal/book.yaml) |
| 05 | `algebra-linear` — Álgebra Linear | Matemática | `academico` | 24 cap. · 3 ap. | `1.0` | `9,80` | `publicado` | — | [SPEC](books/algebra-linear/SPEC.md) · [book.yaml](books/algebra-linear/book.yaml) |
| 06 | `brasil-moderno` — Formação Econômica e Política do Brasil Moderno | História e Economia Política | `academico` | 24 cap. · 3 ap. | `1.0` | `9,82` | `publicado` | — | [SPEC](books/brasil-moderno/SPEC.md) · [book.yaml](books/brasil-moderno/book.yaml) |
| 07 | `macroeconomia-bancos-centrais` — Macroeconomia Moderna e Bancos Centrais | Economia e Macroeconomia | `academico` | 24 cap. · 3 ap. | `1.0` | `9,84` | `publicado` | — | [SPEC](books/macroeconomia-bancos-centrais/SPEC.md) · [book.yaml](books/macroeconomia-bancos-centrais/book.yaml) |
| 08 | `magrebe-medieval` — O Magrebe Medieval: Impérios, Rotas e Sociedades (Séculos VI–XV) | História Medieval e Sociedade | `academico` | 24 cap. · 3 ap. | `1.0` | `9,81` | `publicado` | — | [SPEC](books/magrebe-medieval/SPEC.md) · [book.yaml](books/magrebe-medieval/book.yaml) |

> **Notas sobre as colunas:**
> - **Domínio:** espelha `domain` em `books/<slug>/book.yaml`.
> - **Escopo:** quantidade de capítulos e apêndices integrados (ex.: `8 cap. · 2 ap.`).
> - **Pré-requisitos (volumes):** lista apenas `slug`/volume de outros livros prévios da Estante (ou `—`); pré-requisitos conceituais de estudo ficam documentados em `SPEC.md` e `book.yaml`.
> - **Artefatos:** links diretos no formato `[SPEC](books/<slug>/SPEC.md) · [book.yaml](books/<slug>/book.yaml)`.

---

## Governança e Sincronização

- **Fonte Única de Verdade (*Single Source of Truth*, SSOT):** cada `books/<slug>/book.yaml` (que inclui `domain`, `profile`, `version` e `status`) é a Fonte Única de Verdade consumida pelo *build* da Estante React.
- **Manutenção e anti-*drift*:** `CATALOG.md` é o espelho editorial mantido **exclusivamente pelo Coordenador** — nunca por subagentes em ondas paralelas (Regra 5 de [AGENTS.md](AGENTS.md)) — e conferido por script no *pipeline* de validação/*build* para evitar *drift* em relação aos `book.yaml`.
- **Visibilidade na vitrine pública:** apenas livros com `status: publicado` em `books/<slug>/book.yaml` aparecem na vitrine pública da Estante web; livros em `planejado`, `em_producao` ou `revisado` permanecem fora da vitrine pública até a liberação explícita.
- **Gatilhos objetivos de atualização pelo Coordenador:**
  1. **Início da Fase 0 (`planejado`):** registrar o livro com `slug`, domínio, perfil previsto, status `planejado` e link para o `SPEC.md` em rascunho.
  2. **Aprovação da Fase 0 / entrada na Fase 1 (`em_producao`):** promover o status para `em_producao` após a aprovação explícita do `SPEC.md` pelo usuário e a criação do `book.yaml` inicial.
  3. **Fase 2 (integração):** preencher **Escopo** (capítulos e apêndices integrados), atualizar **Pré-requisitos (volumes)** e consolidar os links em **Artefatos** após a integração das ondas paralelas.
  4. **Fase 4 (qualidade e liberação):** registrar **Versão** e **Nota** final da Banca Tripla, promover para `revisado` ao passar no Quality Gate e, no momento da liberação pública, promover para `publicado` em sincronia com `books/<slug>/book.yaml`.

---

## Legenda de Status

Enum canônico compartilhado entre `books/<slug>/book.yaml` e `CATALOG.md`:

- **`planejado`** — `SPEC.md` em rascunho ou alinhamento com o usuário (Fase 0).
- **`em_producao`** — `SPEC.md` aprovado; escrita, mídia, integração e revisão em andamento (Fases 1–3 e ciclos de correção da Fase 4).
- **`revisado`** — aprovado no Quality Gate da Fase 4 (`validate-book` e *build* sem erros, nota ≥ 9,00/10 na Banca Tripla, 0 Críticos e 0 Importantes abertos salvo *waiver* documentado por escopo), pronto para liberação, mas ainda não exposto na vitrine pública.
- **`publicado`** — liberado e visível na vitrine pública da Estante web (`books/<slug>/book.yaml` com `status: publicado`).

---

## Legenda de Perfis *(ver [STYLE_GUIDE.md](STYLE_GUIDE.md))*

- **`introdutorio`** — alto nível, conceitual, *visual-first*, narrativa acessível.
- **`pratico`** — construtivo (*“do conceito à prática”*), contratos, verificações, testes e *labs* interativos.
- **`academico`** — pós-graduação/pesquisa, rigor formal completo com didática ativa.
