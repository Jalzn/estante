---
name: book-architect
description: >-
  Orquestra a criação, revisão e publicação de livros interativos na Estante (Fases 0 a 4),
  congelando SPEC.md, conduzindo Wave Rollups, gerindo build lock e aprovando em 3 camadas.
---

# Book Architect (Coordenador de Livros)

Use esta skill ao planejar um novo livro (Fase 0), coordenar ondas paralelas de escrita e mídia (Fase 1), integrar e rodar o Gate Técnico (Fase 2), consolidar a Banca Tripla (Fase 3) ou executar correções, liberação e erratas (Fase 4).

> **SSOT:** `books/<slug>/book.yaml` é a fonte única de verdade lida pelo app React. Sincronize `CATALOG.md` exclusivamente via `npm --prefix app run sync-catalog`.

---

## 1. Pipeline de 5 Fases e Máquina de Estados

```text
Fase 0 (Projeto + SPEC.md) ──► Aprovação Humana
   │
   ▼
Fase 1 (Ondas paralelas: Escritor || Construtor de Mídia) ──► Wave Rollup entre ondas
   │
   ▼
Fase 2 (Costura + Apêndices + Integração + Camada 1: Hard Gate)
   │
   ▼
Fase 3 (Banca Tripla somente leitura: Especialista || Estudante || Auditor Visual)
   │
   ▼
Fase 4 (Correção paralela ≤ 2 ciclos + Revalidação focalizada) ──► revisado ──► publicado
```

### Máquina de Estados Fechada

| Momento | `SPEC.md` | `book.yaml` (`status` / `version`) | `chapters/*.yaml` & `practice/*.yaml` | `CATALOG.md` |
|---|---|---|---|---|
| Fase 0 (em desenho) | `planejado` | `planejado` / `"0.1"` | *(inexistentes)* | `planejado` |
| Fases 1–3 e loops/escalonamento | `em_producao` | `em_producao` / `"0.1"` | `rascunho` | `em_producao` |
| Fase 4 — Aprovação das 3 camadas | `revisado` | `revisado` / `"0.1"` | `revisado` | `revisado` |
| Liberação na Estante | `publicado` | `publicado` / `"1.0"` | `revisado` | `publicado` |

---

## 2. Procedimento por Fase

### Fase 0 — Projeto, Contratos e Gate Humano
1. Copie [spec-template.md](./references/spec-template.md) para `books/<slug>/SPEC.md` e preencha com o usuário.
2. Justifique explicitamente `profile` (`introdutorio | pratico | academico`) e declare `epistemic_mode` (`formal | construtivo | interpretativo | empirico | argumentativo | projetual`), além de eventuais `profile_override` / `epistemic_mode_override`.
3. Feche o DAG de Partes e capítulos atômicos (6–15 min de leitura cada) provando zero inversões, prefixos de ID (`capXX-...`) e o *runner* de `verification/` (`python` 3.9.6, `tsx`, `cargo`, `sqlite3`, `cuda` mock/skip ou `none`). Planeje também a trilha de **Cadernos de Problemas (`books/<slug>/practice/*.yaml`)** por Parte (`parts[].practice`, meta de **12–16 problemas** calibrados `difficulty: 1–5`) e eventual **Exame Integrador** (`book.yaml: problem_sets`, meta de **15–20 problemas**), com scripts espelho `verification/pratica_parte_XX_verify.py` (quando `runner != none`).
4. Congele contratos de mídia (`diagram`, `interactive_lab`, `animation`, `figure`, `gallery`, `timeline`, `chart` + `cover_image`/`cover_svg`), exigindo origem/ano/licença reais para `photo`, `archival` e `map` (nunca IA).
5. Instale antecipadamente quaisquer dependências necessárias em `app/package.json` **antes** da Fase 1.
6. Popule `books/<slug>/references.yaml` (fontes verificadas), `books/<slug>/book.yaml` (`planejado`, `"0.1"`), `books/collections.yaml` (se aplicável) e rode `npm --prefix app run sync-catalog`.
7. **Gate Humano:** só mude para `em_producao` e inicie a Fase 1 após aprovação explícita do usuário.

### Fase 1 — Ondas Paralelas e *Wave Rollup*
- Dispare ondas topológicas de 3–5 `Escritor` (capítulos sem dependência mútua) em paralelo com `Construtor de Mídia` (fronteiras disjuntas por arquivo em `app/src/widgets/<slug>/<widget>.tsx` e caminhos específicos em `assets/`).
- **Congelamento durante ondas:** `SPEC.md`, `book.yaml`, `references.yaml`, `books/collections.yaml`, `CATALOG.md`, registro global de *widgets* e `app/package.json` ficam estritamente somente leitura para subagentes.
- **Wave Rollup (entre ondas):** antes de lançar a onda seguinte, verifique e incorpore novas citações solicitadas em `references.yaml`, confirme `steps[].time_s` de animações e publique aos escritores da próxima onda um resumo contendo: (1) fechamentos e pontes da onda anterior; (2) exemplos condutores ativos; (3) siglas já expandidas; (4) âncoras/IDs exportados; (5) novas chaves disponíveis em `references.yaml`.
- **Produção casada de Cadernos de Problemas (`practice/`):** ao fechar todos os capítulos de uma Parte, dispare imediatamente o autor de `practice/pratica-parte-XX.yaml` + script espelho `verification/pratica_parte_XX_verify.py` aproveitando o contexto fresco da Parte (fronteira disjunta de escrita), seguido de uma **Rodada Adversarial Editorial** focada em caçar *bottom-out spoilers* em `hints`, circularidade ou vazamento fora de `covers_chapters` e imprecisões em `steps`/`audit_points`/`common_pitfall` antes de consolidar a Parte.

### Fase 2 — Integração e Hard Gate Determinístico
1. Costure transições entre Partes, delegue apêndices substantivos e eventual Exame Integrador (`book.yaml: problem_sets` + script espelho, também sob **Rodada Adversarial Editorial**) em fronteiras disjuntas, conecte `parts[].practice` / `problem_sets` em `book.yaml`, registre *widgets* no registro global do `app/` e rode `npm --prefix app run sync-catalog`.
2. Execute a bateria completa da Camada 1 (todos bloqueantes com exit code `0`, cobrindo capítulos, apêndices e `practice/*.yaml` com `ESTANTE_NUMERIC_CHECKS_JSON` e `lint-pedagogy --strict`) antes de disparar a Fase 3.

### Fase 3 — Banca Tripla Paralela *(Somente Leitura)*
Dispare em paralelo `Especialista de Domínio`, `Estudante Autodidata` e `Auditor Visual & UX` (estritamente somente leitura no repo; efêmeros só em `/tmp/<slug>_<papel>_<id>/`). Quando o livro possuir `practice/*.yaml` ou `problem_sets`, a Banca audita também as listas, a rota `/livros/:slug/problemas` e os 3 modos de `@media print`. Aguarde reativamente sem *polling*.

### Fase 4 — Correção, Revalidação e Liberação
1. Consolide pareceres nas **3 camadas** abaixo. Se falhar, dispare `Escritor` / `Construtor de Mídia` em paralelo (fronteiras disjuntas) por no máximo **2 ciclos automáticos**.
2. Reexecute o Hard Gate e faça **revalidação focalizada** apenas nos itens alterados **e nos capítulos dependentes diretos no DAG** quando tocar notação, definição central, ID ou contrato de widget.
3. Se persistir bloqueio após 2 ciclos, mantenha `status: em_producao` e escale ao usuário com diagnóstico objetivo.
4. Ao aprovar: remova todos os `/tmp/<slug>_*` (inclusive evidências da Fase 3), marque `status: revisado` nos capítulos e em `practice/*.yaml`, e promova `book.yaml`, `SPEC.md` e `CATALOG.md` (`sync-catalog`) para `revisado` e depois `publicado` (`version: "1.0"`).

---

## 3. Critério de Aprovação em 3 Camadas *(Sem Nota 0–10)*

A aprovação substitui a nota 0–10 por **três camadas acumulativas**:

| Camada | Escopo e Mecanismo | Critério de Aprovação |
|---|---|---|
| **1. Hard Gate Determinístico** | `validate-book`, `verify-book` (se `runner != none`), `lint-pedagogy --strict`, checagem de URLs (`404`/DNS bloqueia; `403`/`429` aviso manual conferido) e `npm --prefix app run build`. | **100% exit code `0`** (zero erros de schema, KaTeX, links, cálculo, pedagogia estrita ou build). |
| **2. Banca Tripla CheckEval Binário** | Itens binários verificáveis (`PASS`/`FAIL`) por papel: rigor + recomputação independente em `/tmp/` (`Especialista`); linearidade + perfil + PT-BR (`Estudante`); renderização real Claro/Sépia/Escuro e *Desktop*/*Mobile*, console limpo, interatividade e WCAG AA (`Visual`). | **`CRÍTICO = 0`**, **`IMPORTANTE = 0`** e 100% dos itens obrigatórios de CheckEval em `PASS`. *Waiver* de `IMPORTANTE` só é aceito quando conflitar diretamente com *"O que FICA FORA"* no `SPEC.md` (documentado ao usuário). |
| **3. BARS `1–4` + Pairwise A/B** | Avaliação ancorada em comportamentos nas 4 dimensões BARS (escala discreta `1`–`4`, **nunca nota 0–10**): Rigor/Precisão, Clareza/Pedagogia, Voz/Fluidez PT-BR, Mídia/UX. Em reescritas ou revisões de capítulos existentes, acrescenta-se comparação cega **Pairwise A/B** contra a versão anterior. | Piso mínimo **`[3, 3, 3, 3]`** nas 4 dimensões BARS; em reescritas, **vitória ou empate justificado** no Pairwise A/B sem regressão em nenhum bloco ou ID. |

---

## 4. Regras Operacionais Invioláveis

- **Comandos no `app/`:** execute sempre com `--prefix app` (`npm --prefix app run validate-book -- <slug>`, `verify-book`, `lint-pedagogy`, `sync-catalog`, `test`, `typecheck`).
- **Build lock exclusivo do Coordenador:** subagentes **nunca** executam `npm --prefix app run build` nem `npm install`; apenas o Coordenador dispara o build de produção em momentos serializados.
- **Portas e perfis isolados:** para pré-visualização e auditoria visual, use `npm --prefix app run preview -- --host 127.0.0.1 --port <porta-livre> --strictPort` *(nunca `npx --prefix app vite preview` na raiz)* e Chrome CDP com `--user-data-dir=/tmp/<slug>_chrome_<id>` para evitar colisão entre execuções paralelas.
- **Contratos técnicos do subsistema *Paper-First* (`practice/`):**
  - `RESERVED_DOC_IDS = {'problemas'}`: **nunca** nomeie um capítulo, apêndice ou lista como `problemas` (rota reservada a `/livros/:slug/problemas`).
  - **Trilha paralela:** `getDocOrder` é exclusivamente narrativo (capítulos e apêndices); listas em `parts[].practice` e `problem_sets` vivem em trilha dedicada.
  - **Chunk *lazy*:** o conteúdo de `practice/*.yaml` é servido por `virtual:estante-practice:<slug>`, mantendo **0 KB** de sobrecarga na leitura narrativa.
- **Python `3.9.6`:** o ambiente local roda Python `3.9.6`; todo script em `verification/` ou `/tmp/` que use `X | Y` ou genéricos embutidos (`list[str]`) deve abrir com `from __future__ import annotations` (ou usar `typing.Optional`/`Union`).
- **Higiene de `/tmp/`:** cada subagente limpa `/tmp/<slug>_<papel>_<id>/` antes de retornar, **exceto** as evidências visuais da Fase 3, mantidas até a limpeza final da Fase 4 pelo Coordenador.

---

## 5. Manutenção Pós-Publicação (SemVer e Erratas)

| Tipo | Versão | Escopo | Fluxo Obrigatório |
|---|---|---|---|
| ***Patch*** | `1.0.x` | Typo, link quebrado, ajuste numérico ou correção localizada sem mudar DAG nem contratos. | Correção → Camada 1 (`validate-book`, `verify-book`, `lint-pedagogy`, `build`) → inspeção visual se tocar mídia/layout → bump `version` em `book.yaml` + `sync-catalog`. |
| ***Minor*** | `1.x` | Novo exemplo, exercício, apêndice, widget opcional ou atualização de capítulo mantendo DAG e notação. | Adendo curto no `SPEC.md` → produção focalizada → Camada 1 + Banca focalizada (alterados + dependentes diretos no DAG) + Pairwise A/B se reescrita → bump `version` + `sync-catalog`. |
| ***Major*** | `2.0` | Reestruturação de Partes/DAG, mudança de `profile`/`epistemic_mode` ou revisão da notação global. | Reabre formalmente a **Fase 0** (aprovação humana do novo `SPEC.md`) e executa o pipeline completo nas partes impactadas. |
