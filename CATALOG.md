# Catálogo da Biblioteca (`CATALOG.md`)

> **Arquivo gerado automaticamente** por `npm --prefix app run sync-catalog`.
> **Fonte Única de Verdade (SSOT):** `books/*/book.yaml`. Não edite esta tabela manualmente — atualize `book.yaml` e execute `sync-catalog` (ver [AGENTS.md](AGENTS.md) e [book-architect](.agents/skills/book-architect/SKILL.md)).

---

## Estante de Livros

| Vol. | Livro (`slug`) | Domínio | Perfil | Modo | Escopo | Versão | Status | Relacionados | Artefatos |
|---:|---|---|---|---|---|---|---|---|---|
| 01 | `algebra-linear` — Álgebra Linear | Matemática | `academico` | `formal` | 20 cap. · 3 ap. | `1.0` | `publicado` | — | [SPEC](books/algebra-linear/SPEC.md) · [book.yaml](books/algebra-linear/book.yaml) |
| 02 | `transformers-llms` — Transformers e Modelos de Linguagem | Inteligência Artificial | `academico` | `construtivo` | 20 cap. · 3 ap. | `1.0` | `publicado` | `algebra-linear` | [SPEC](books/transformers-llms/SPEC.md) · [book.yaml](books/transformers-llms/book.yaml) |
| 03 | `china-moderna` — A China Moderna | História & Economia Política | `introdutorio` | `interpretativo` | 16 cap. · 3 ap. | `1.0` | `publicado` | — | [SPEC](books/china-moderna/SPEC.md) · [book.yaml](books/china-moderna/book.yaml) |
| 04 | `macroeconomia-moeda` — Macroeconomia, Moeda e Crises | Economia & Finanças | `introdutorio` | `empirico` | 16 cap. · 3 ap. | `1.0` | `publicado` | `china-moderna` | [SPEC](books/macroeconomia-moeda/SPEC.md) · [book.yaml](books/macroeconomia-moeda/book.yaml) |
| 05 | `matematica-discreta` — Matemática Discreta e Lógica | Matemática | `academico` | `formal` | 20 cap. · 3 ap. | `1.0` | `publicado` | `algebra-linear` | [SPEC](books/matematica-discreta/SPEC.md) · [book.yaml](books/matematica-discreta/book.yaml) |
| 06 | `escrita-argumentacao` — A Arte de Expor Ideias | Cultura & Argumentação | `pratico` | `argumentativo` | 16 cap. · 3 ap. | `1.0` | `publicado` | `matematica-discreta`, `transformers-llms` | [SPEC](books/escrita-argumentacao/SPEC.md) · [book.yaml](books/escrita-argumentacao/book.yaml) |
| 07 | `visao-linguagem-vlms` — Modelos Visão-Linguagem (VLMs) | Inteligência Artificial | `academico` | `construtivo` | 20 cap. · 3 ap. | `1.0` | `publicado` | `transformers-llms`, `algebra-linear` | [SPEC](books/visao-linguagem-vlms/SPEC.md) · [book.yaml](books/visao-linguagem-vlms/book.yaml) |

> **Notas sobre as colunas:**
> - **Perfil:** `introdutorio`, `pratico` ou `academico` (eixo de profundidade e *scaffolding*).
> - **Modo:** `epistemic_mode` declarado em `books/<slug>/book.yaml` (`formal`, `construtivo`, `interpretativo`, `empirico`, `argumentativo` ou `projetual`).
> - **Escopo:** contagem física de arquivos YAML em `chapters/` e `appendices/`.
> - **Status:** `planejado`, `em_producao`, `revisado` ou `publicado` (apenas livros `publicado` aparecem na vitrine pública da Estante web).
> - **Relacionados:** slugs declarados em `related_books` no `book.yaml`.
