# Constituição & Roteador — Estante (`AGENTS.md`)

Editora e biblioteca web universal de livros didáticos interativos (React 19 + TS + Vite em `app/`; livros autocontidos em blocos YAML/Zod em `books/<slug>/`; *widgets* interativos em `app/src/widgets/<slug>/`). **SSOT do catálogo:** `books/<slug>/book.yaml` (`CATALOG.md` é gerado por script — nunca edite na mão).

## Roteador Obrigatório de Skills (Leia ANTES de agir)

| Tarefa / Papel | Skill Obrigatória em `.agents/skills/` |
|---|---|
| Planejar livro (Fase 0), coordenar ondas, integrar `registry.ts`, *build* ou publicar | [`book-architect`](.agents/skills/book-architect/SKILL.md) |
| Redigir ou revisar `chapters/capXX.yaml`, `appendices/*.yaml` e `verification/capXX_verify.py` | [`chapter-author`](.agents/skills/chapter-author/SKILL.md) |
| Produzir mídia (capa 3D, SVG, figuras, Manim) ou *widgets*/UI em `app/` | [`media-builder`](.agents/skills/media-builder/SKILL.md) |
| Auditar livro na Fase 3 (Especialista, Estudante, Visual/UX) ou *Pairwise* A/B | [`book-reviewer`](.agents/skills/book-reviewer/SKILL.md) |

## Comandos Canônicos (sempre com `--prefix app`)

- `npm --prefix app run validate-book -- <slug|--all>` — schema Zod, KaTeX, citações, IDs, `verified_by`, `visibleWords`.
- `npm --prefix app run verify-book -- <slug>` — executa `verification/*.py` (Python `3.9.6`) e `codewalk` `executable: true`.
- `npm --prefix app run lint-pedagogy -- <slug|--all> [--chapters <ids>] [--report|--strict]` — semáforo pedagógico anti-Goodhart por `epistemic_mode`.
- `npm --prefix app run sync-catalog [-- --check]` — gera/valida `CATALOG.md` a partir de `books/*/book.yaml`.
- `npm --prefix app run check-urls -- <slug>` — checagem HTTP *advisory* (manual, fora do CI).
- `npm --prefix app run test` · `npx --prefix app vitest run scripts/validate-book.test.ts` · `npm --prefix app run build` *(exclusivo do Coordenador)*.

## As 6 Regras Invioláveis

1. **Fase 0 obrigatória para livros novos ou mudanças estruturais:** nenhum capítulo é escrito sem `books/<slug>/SPEC.md` (com `profile` + `epistemic_mode` + DAG), `book.yaml` e `references.yaml` aprovados.
2. **Schema estrito & PT-BR impecável:** use exclusivamente os 21 blocos tipados em `app/src/schema/blocks.ts` (zero HTML cru/Markdown de bloco em `InlineText`), seguindo o Novo Acordo Ortográfico (VOLP), aspas tipográficas (`“...”`) e siglas expandidas na 1.ª ocorrência.
3. **Honestidade epistemológica & verificação computacional:** nunca invente citações, autores, URLs, dados ou imagens documentais (`photo`/`archival`/`map` jamais por IA). Todo cálculo numérico e código `executable: true` deve passar em `verify-book` e `verified_by` real.
4. **Isolamento estrito em paralelo & Build Lock:** subagentes paralelos nunca escrevem no mesmo arquivo, nunca editam arquivos compartilhados (`SPEC.md`, `book.yaml`, `references.yaml`, `books/collections.yaml`, `CATALOG.md`, `registry*.ts`, `package.json`, `tokens.css`) e **nunca rodam `npm --prefix app run build`** (exclusivo do Coordenador).
5. **Inspeção visual real & portas isoladas:** nenhuma mídia, *widget* ou mudança de UI é aprovada sem renderização real no navegador em Claro/Sépia/Escuro (*Desktop* e *Mobile*), usando porta dedicada (`--port <livre> --strictPort`) e perfil Chrome isolado (`--user-data-dir=/tmp/<slug>_chrome_<id>`).
6. **Higiene de `/tmp/`:** todo arquivo temporário vive em `/tmp/<slug>_<papel>_<id>/` e é removido ao término da etapa (evidências da Fase 3 removidas pelo Coordenador na Fase 4).
