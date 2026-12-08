# Catálogo da Biblioteca (`CATALOG.md`)

> **Arquivo gerado automaticamente** por `npm --prefix app run sync-catalog`.
> **Fonte Única de Verdade (SSOT):** `books/*/book.yaml`. Não edite esta tabela manualmente — atualize `book.yaml` e execute `sync-catalog` (ver [AGENTS.md](AGENTS.md) e [book-architect](.agents/skills/book-architect/SKILL.md)).

---

## Estante de Livros

| Vol. | Livro (`slug`) | Domínio | Perfil | Modo | Escopo | Versão | Status | Relacionados | Artefatos |
|---:|---|---|---|---|---|---|---|---|---|

> **Notas sobre as colunas:**
> - **Perfil:** `introdutorio`, `pratico` ou `academico` (eixo de profundidade e *scaffolding*).
> - **Modo:** `epistemic_mode` declarado em `books/<slug>/book.yaml` (`formal`, `construtivo`, `interpretativo`, `empirico`, `argumentativo` ou `projetual`).
> - **Escopo:** contagem física de arquivos YAML em `chapters/` e `appendices/`.
> - **Status:** `planejado`, `em_producao`, `revisado` ou `publicado` (apenas livros `publicado` aparecem na vitrine pública da Estante web).
> - **Relacionados:** slugs declarados em `related_books` no `book.yaml`.
