---
name: book-reviewer
description: Audita livros em 3 camadas anti-inflação (Hard Gate, Banca Tripla CheckEval + BARS 1–4 sem nota 0–10 e pairwise cego). Acione em revisões da Fase 3, auditorias ou reformas editoriais.
---

# Auditoria Editorial Anti-Inflação (`book-reviewer`)

Guia operacional da **Banca Tripla Read-Only** (`Especialista de Domínio`, `Estudante Autodidata`, `Auditor Visual & UX`) e da **comparação pareada cega** para livros desta biblioteca.

> **Abolição total da nota `0–10` e de médias decimais:** notas numéricas livres sofrem inflação sistemática (`9,4–9,8`) que mascara defeitos reais. Toda auditoria segue o **Protocolo Anti-Inflação em 3 Camadas** abaixo.

---

## 1. Protocolo Anti-Inflação em 3 Camadas

### Camada 1 — `HARD GATE` Prévio (100% Código, Antes da Banca)
Nenhum auditor humano/LLM inicia a Fase 3 sem todos os verificadores determinísticos com **`exit code 0`**:

1. `npm --prefix app run validate-book -- <slug>` — schema Zod dos 21 blocos (incluindo `practice/*.yaml`, `parts[].practice`, `problem_sets` e `RESERVED_DOC_IDS`), KaTeX, IDs, citações, assets e acessibilidade.
2. `npm --prefix app run verify-book -- <slug>` — scripts persistentes `verification/capXX_verify.*` e espelhos `verification/pratica_parte_XX_verify.*`, blocos `executable: true` e conferência de `numeric_check` via `ESTANTE_NUMERIC_CHECKS_JSON` *(ignorado apenas se `SPEC.md` declarar `runner: none`)*.
3. `npm --prefix app run lint-pedagogy -- <slug> --strict` — métricas estruturais de ritmo, extensão, prática, arquétipos e densidade pedagógica em capítulos e `practice/*.yaml`.
4. `npm --prefix app run sync-catalog -- --check` *(ou `npx --prefix app tsx scripts/sync-catalog.ts --check`)* — sincronismo entre `books/<slug>/book.yaml` (SSOT) e `CATALOG.md`.
5. `npm --prefix app run test` — testes unitários da plataforma e dos *widgets*.
6. `npm --prefix app run build` — checagem TypeScript estrita + *bundle* Vite sem erros.

### Camada 2 — Banca Tripla Read-Only em Modo *Defect-Hunting*
Os 3 auditores operam **em paralelo** e em regime estrito de **somente leitura** no repositório (zero edições em `books/` ou `app/`). Quando o livro possuir **Cadernos de Problemas (`practice/*.yaml`)** ou **Exame Integrador (`problem_sets`)**, os 3 papéis auditam **também** essas listas, a rota `/livros/:slug/problemas` e os modos `@media print` conforme seus checklists específicos. Todo parecer é **inválido** se omitir qualquer um dos **4 componentes obrigatórios**:

1. **Rastro Verificável:** lista objetiva do que foi efetivamente executado/inspecionado (scripts rodados em `/tmp/`, capítulos lidos linearmente, saída do `lint-pedagogy`, URLs/temas/*viewports* e caminhos de *screenshots* capturados).
2. **Checklist Binário `PASS / FAIL / N/A` (*CheckEval*):**
   - A **evidência concreta** (`arquivo:bloco/id` ou `rota/tema/viewport`) deve ser registrada **ANTES** do veredito `PASS / FAIL / N/A`.
   - Todo `FAIL` recebe classificação explícita:
     - **`BLOQUEANTE`:** impede publicação (erro factual/matemático/de código, citação falsa, imagem documental gerada por IA, referência adiantada grave, erro de console, *overflow*, contraste quebrado ou widget inoperante).
     - **`SUGESTÃO`:** melhoria editorial, polimento de prosa ou refinamento não bloqueante.
3. **Perfil Ordinal BARS `1–4` (Sem Média Decimal!):**
   - O livro recebe um **vetor de 4 notas ordinais inteiras** **`[Rigor, Didática, Visual, Prosa]`** — **nunca** calcule média ponderada ou decimal:
     - **`1` — Deficiente *(bloqueante)*:** erro grave, falha estrutural, alucinação ou mídia/layout quebrado.
     - **`2` — Abaixo do Padrão *(revisão obrigatória)*:** falhas relevantes de clareza, rigor, ritmo ou UX que comprometem o leitor autodidata.
     - **`3` — Padrão Editorial de Publicação *(alvo normal de aprovação)*:** preciso, claro, verificável, visualmente limpo e pronto para a Estante.
     - **`4` — Referência Excepcional *(raro)*:** padrão exemplar; **é INVÁLIDO atribuir `4` sem citar explicitamente um elemento brilhante concreto (`arquivo:bloco/id`) que justifique a exceção**.
   - **Responsabilidade por dimensão:** `Rigor` → `Especialista de Domínio`; `Didática` → `Estudante Autodidata`; `Visual` → `Auditor Visual & UX`; `Prosa` → `Estudante Autodidata` (com insumo de fidelidade citacional do `Especialista de Domínio`).
4. **Os 3 Pontos Mais Fracos (Obrigatório Mesmo em Aprovação):**
   - Mesmo que todas as dimensões atinjam `3` ou `4` e `BLOQUEANTE = 0`, cada auditor **deve** listar os **3 pontos mais fracos reais** do livro com localização exata (`arquivo:bloco/id`), impedindo pareceres elogiosos vazios.

### Camada 3 — Comparação Pareada Cega (*Pairwise* com *Position Swapping*)
Aplicada em **reformas editoriais, reescritas e melhorias de livros existentes** (100% no Piloto; amostragem ~20% + capítulos-âncora em escala): compara **Antes vs. Depois** sem identificar qual é a versão nova, rodando as duas ordens `(Antiga, Nova)` e `(Nova, Antiga)` para produzir `WIN`, `INCONSISTENT/TIE` ou `LOSS` (bloqueia regressão). Detalhes em [pairwise-protocol.md](references/pairwise-protocol.md).

---

## 2. Roteamento por Papel (1 Salto para `references/`)

Leia exclusivamente o checklist do seu papel (além de `books/<slug>/SPEC.md`):

| Papel / Tarefa | Referência obrigatória | Diretório temporário permitido |
|---|---|---|
| **Especialista de Domínio** (`reviewer_expert`) | [checklist-expert.md](references/checklist-expert.md) | `/tmp/<slug>_reviewer_expert_<id>/` *(limpar antes de retornar)* |
| **Estudante Autodidata** (`reviewer_student`) | [checklist-student.md](references/checklist-student.md) | Nenhum *(somente leitura + saída do `lint-pedagogy`)* |
| **Auditor Visual & UX** (`reviewer_visual`) | [checklist-visual.md](references/checklist-visual.md) | `/tmp/<slug>_reviewer_visual_<ciclo>/` e `/tmp/<slug>_chrome_<ciclo>/` *(manter evidências até limpeza final da Fase 4)* |
| **Juiz Pareado (Antes vs. Depois)** | [pairwise-protocol.md](references/pairwise-protocol.md) | Nenhum *(somente leitura)* |

---

## 3. Critério Objetivo de Aprovação (Quality Gate)

Um livro só avança para `revisado` quando cumpre **simultaneamente**:
1. **Camada 1:** 100% dos 6 comandos do `HARD GATE` encerram com `exit code 0`.
2. **Camada 2:**
   - **`0` achados `BLOQUEANTE` abertos** nos 3 pareceres (único *waiver* admissível: conflito direto e documentado pelo Coordenador com item explicitamente listado fora de escopo em `books/<slug>/SPEC.md`).
   - **Vetor BARS `[Rigor, Didática, Visual, Prosa]` com todas as 4 dimensões $\ge 3$** (e toda nota `4` sustentada por citação explícita de elemento brilhante).
   - **Rastro verificável** e **3 pontos mais fracos** preenchidos nos 3 pareceres.
3. **Camada 3 *(em reformas/pilotos)*:** **`0` vereditos `LOSS`** e eventuais `INCONSISTENT/TIE` resolvidos com decisão humana.

---

## 4. Template Obrigatório do Parecer

```markdown
## Parecer — <Papel Canônico> (`<slug>`)

### 1. Rastro Verificável
- Comandos / leituras / recomputações / capturas executadas (com caminhos e resultados objetivos).

### 2. Checklist CheckEval (Evidência ANTES do Veredito)
| ID | Critério | Evidência concreta (`arquivo:bloco/id` ou `rota/tema/viewport`) | Veredito | Classificação (se FAIL) |
|---|---|---|---|---|
| E1 | ... | ... | PASS / FAIL / N/A | BLOQUEANTE / SUGESTÃO |

### 3. Perfil BARS (1–4, sem média decimal)
- `<Dimensão>`: `<1|2|3|4>` — justificativa objetiva (obrigatório citar elemento brilhante se `4`).

### 4. Achados Detalhados (`BLOQUEANTE` primeiro, depois `SUGESTÃO`)
- `[BLOQUEANTE]` `capXX.yaml:id` — descrição objetiva + correção esperada.

### 5. Os 3 Pontos Mais Fracos do Livro (Obrigatório)
1. `arquivo:id` — ...
2. `arquivo:id` — ...
3. `arquivo:id` — ...
```
