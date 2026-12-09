# Catálogo da Biblioteca (`CATALOG.md`)

> **Arquivo gerado automaticamente** por `npm --prefix app run sync-catalog`.
> **Fonte Única de Verdade (SSOT):** `books/*/book.yaml`. Não edite esta tabela manualmente — atualize `book.yaml` e execute `sync-catalog` (ver [AGENTS.md](AGENTS.md) e [book-architect](.agents/skills/book-architect/SKILL.md)).

---

## Estante de Livros

| Vol. | Livro (`slug`) | Domínio | Perfil | Modo | Escopo | Versão | Status | Relacionados | Artefatos |
|---:|---|---|---|---|---|---|---|---|---|
| 01 | `algebra-linear` — Álgebra Linear | Matemática | `academico` | `formal` | 16 cap. · 0 ap. | `0.1` | `em_producao` | — | [SPEC](books/algebra-linear/SPEC.md) · [book.yaml](books/algebra-linear/book.yaml) |
| 02 | `transformers-llms` — Transformers e Modelos de Linguagem | Inteligência Artificial | `academico` | `construtivo` | 12 cap. · 0 ap. | `0.1` | `em_producao` | `algebra-linear` | [SPEC](books/transformers-llms/SPEC.md) · [book.yaml](books/transformers-llms/book.yaml) |
| 03 | `china-moderna` — A China Moderna | História & Economia Política | `introdutorio` | `interpretativo` | 16 cap. · 1 ap. | `0.1` | `em_producao` | — | [SPEC](books/china-moderna/SPEC.md) · [book.yaml](books/china-moderna/book.yaml) |

> **Notas sobre as colunas:**
> - **Perfil:** `introdutorio`, `pratico` ou `academico` (eixo de profundidade e *scaffolding*).
> - **Modo:** `epistemic_mode` declarado em `books/<slug>/book.yaml` (`formal`, `construtivo`, `interpretativo`, `empirico`, `argumentativo` ou `projetual`).
> - **Escopo:** contagem física de arquivos YAML em `chapters/` e `appendices/`.
> - **Status:** `planejado`, `em_producao`, `revisado` ou `publicado` (apenas livros `publicado` aparecem na vitrine pública da Estante web).
> - **Relacionados:** slugs declarados em `related_books` no `book.yaml`.
