# Catálogo da Biblioteca (`CATALOG.md`)

> **Arquivo gerado automaticamente** por `npm --prefix app run sync-catalog`.
> **Fonte Única de Verdade (SSOT):** `books/*/book.yaml`. Não edite esta tabela manualmente — atualize `book.yaml` e execute `sync-catalog` (ver [AGENTS.md](AGENTS.md) e [book-architect](.agents/skills/book-architect/SKILL.md)).

---

## Estante de Livros

| Vol. | Livro (`slug`) | Domínio | Perfil | Modo | Escopo | Versão | Status | Relacionados | Artefatos |
|---:|---|---|---|---|---|---|---|---|---|
| 01 | `fundamentos-dl-mlp` — Fundamentos Matemáticos do Aprendizado Profundo | Inteligência Artificial | `academico` | `formal` | 24 cap. · 3 ap. | `2.0` | `publicado` | — | [SPEC](books/fundamentos-dl-mlp/SPEC.md) · [book.yaml](books/fundamentos-dl-mlp/book.yaml) |
| 02 | `china-moderna` — A China Moderna: Estado, Economia e Sociedade | História e Economia Política | `academico` | `interpretativo` | 26 cap. · 3 ap. | `1.1` | `publicado` | — | [SPEC](books/china-moderna/SPEC.md) · [book.yaml](books/china-moderna/book.yaml) |
| 03 | `transformers-llms` — Transformers e Grandes Modelos de Linguagem | Inteligência Artificial | `academico` | `construtivo` | 28 cap. · 3 ap. | `1.0` | `publicado` | `fundamentos-dl-mlp` | [SPEC](books/transformers-llms/SPEC.md) · [book.yaml](books/transformers-llms/book.yaml) |
| 04 | `vlms-multimodal` — Modelos Visão-Linguagem e IA Multimodal | Inteligência Artificial | `academico` | `construtivo` | 26 cap. · 3 ap. | `1.0` | `publicado` | `fundamentos-dl-mlp`, `transformers-llms` | [SPEC](books/vlms-multimodal/SPEC.md) · [book.yaml](books/vlms-multimodal/book.yaml) |
| 05 | `algebra-linear` — Álgebra Linear | Matemática | `academico` | `formal` | 24 cap. · 3 ap. | `1.0` | `publicado` | — | [SPEC](books/algebra-linear/SPEC.md) · [book.yaml](books/algebra-linear/book.yaml) |
| 06 | `brasil-moderno` — Formação Econômica e Política do Brasil Moderno | História e Economia Política | `academico` | `interpretativo` | 24 cap. · 3 ap. | `1.0` | `publicado` | `china-moderna` | [SPEC](books/brasil-moderno/SPEC.md) · [book.yaml](books/brasil-moderno/book.yaml) |
| 07 | `macroeconomia-bancos-centrais` — Macroeconomia Moderna e Bancos Centrais | Economia e Macroeconomia | `academico` | `empirico` | 24 cap. · 3 ap. | `1.0` | `publicado` | — | [SPEC](books/macroeconomia-bancos-centrais/SPEC.md) · [book.yaml](books/macroeconomia-bancos-centrais/book.yaml) |
| 08 | `magrebe-medieval` — O Magrebe Medieval: Impérios, Rotas e Sociedades (Séculos VI–XV) | História Medieval e Sociedade | `academico` | `interpretativo` | 24 cap. · 3 ap. | `1.0` | `publicado` | `china-moderna`, `brasil-moderno` | [SPEC](books/magrebe-medieval/SPEC.md) · [book.yaml](books/magrebe-medieval/book.yaml) |

> **Notas sobre as colunas:**
> - **Perfil:** `introdutorio`, `pratico` ou `academico` (eixo de profundidade e *scaffolding*).
> - **Modo:** `epistemic_mode` declarado em `books/<slug>/book.yaml` (`formal`, `construtivo`, `interpretativo`, `empirico`, `argumentativo` ou `projetual`).
> - **Escopo:** contagem física de arquivos YAML em `chapters/` e `appendices/`.
> - **Status:** `planejado`, `em_producao`, `revisado` ou `publicado` (apenas livros `publicado` aparecem na vitrine pública da Estante web).
> - **Relacionados:** slugs declarados em `related_books` no `book.yaml`.
