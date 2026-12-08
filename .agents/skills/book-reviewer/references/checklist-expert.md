# Checklist — Especialista de Domínio (`reviewer_expert`)

> **Regime:** somente leitura no repositório, modo *defect-hunting*. Scripts efêmeros de recomputação independente ficam exclusivamente em `/tmp/<slug>_reviewer_expert_<id>/` e devem ser removidos antes do retorno (registrando o rastro e os resultados no parecer).

---

## 1. Preparação e Rastro Verificável Obrigatório

1. Leia `books/<slug>/SPEC.md` (foco em `profile`, `epistemic_mode`, `runner`, Tabela de Notação, escopo *in/out*) e `books/<slug>/references.yaml`.
2. Inspecione todos os capítulos (`books/<slug>/chapters/*.yaml`), apêndices (`books/<slug>/appendices/*.yaml`) e Cadernos de Problemas (`books/<slug>/practice/*.yaml`, quando presentes).
3. **Recomputação independente (obrigatória quando houver cálculos, gráficos quantitativos, `numeric_check` ou código executável):**
   - Escreva seus próprios scripts em **Python 3.9+** (ou *runtime* alvo do `SPEC.md`) dentro de `/tmp/<slug>_reviewer_expert_<id>/`.
   - **Regra anti-viés compartilhado:** **nunca** apenas reexecute `books/<slug>/verification/capXX_verify.*` ou `pratica_parte_XX_verify.*` do Escritor; rederive fórmulas, números de `worked_example`, tabelas quantitativas, séries de `chart`, `checkpoint`, `exercise.solution` e oráculos `numeric_check` (inclusive `traps`) de forma independente.
4. Registre no **Rastro Verificável**: lista de capítulos/apêndices/listas `practice/*.yaml` auditados, comandos executados em `/tmp/`, quantidade de contas/séries recomputadas e quantidade de citações conferidas.

---

## 2. Checklist Binário *CheckEval* (`PASS / FAIL / N/A`)

> **Regra:** registre a **evidência concreta (`arquivo:bloco/id`) ANTES do veredito**. Classifique todo `FAIL` como `BLOQUEANTE` ou `SUGESTÃO`.

| ID | Critério | O que auditar em modo *defect-hunting* | Severidade típica se `FAIL` |
|---|---|---|---|
| **EX-1** | **Recomputação independente (exemplos, tabelas, gráficos e soluções)** | 100% dos valores numéricos em `worked_example`, tabelas derivadas, `chart` (séries, unidades, limites, anotações), `checkpoint` e `exercise.solution` conferem com seu script independente em Python 3.9+ (tolerância apenas para arredondamento explicitamente declarado). `N/A` só se `runner: none` e zero contas. | `BLOQUEANTE` |
| **EX-2** | **Código executável e contratos (`codewalk`)** | Todo `codewalk` com `executable: true` roda sem erro no *runtime* alvo, sem *bugs* silenciosos, sem vazamento de estado e com `annotations` (`lines`, `shape`, `eq_ref`) coerentes com o código e as equações. Pseudocódigo (`executable: false`) mantém lógica correta. | `BLOQUEANTE` (erro funcional/contratual) / `SUGESTÃO` (estilo menor) |
| **EX-3** | **Rigor adequado ao `epistemic_mode` e `profile`** | **Formais/Construtivos/Projetuais (`formal`, `construtivo`, `projetual`):** hipóteses completas em definições/teoremas, demonstrações sem saltos lógicos ou inversões de quantificador, consistência de convenções/notação com `SPEC.md`.<br>**Empíricos/Interpretativos/Argumentativos (`empirico`, `interpretativo`, `argumentativo`):** exegese fiel de fontes primárias, distinção nítida entre fato empírico, consenso, escolas divergentes e exemplo sintético (sempre rotulado como ilustrativo); zero anacronismos ou simplificações factualmente falsas. | `BLOQUEANTE` (erro técnico/factual ou prova quebrada) / `SUGESTÃO` (nuance opcional) |
| **EX-4** | **Fidelidade semântica de citações (`references.yaml`)** | Conferir `[@chave]`, `quote` (`attribution`, `cite`, literalidade, `[...]`, `[tradução nossa]`), `timeline.events[].cite` e `references.items[].cite`. Confirmar não só que a chave existe, mas que o autor/ano/obra realmente sustenta a afirmação — zero citações inventadas, trocadas ou distorcidas. | `BLOQUEANTE` |
| **EX-5** | **Honestidade visual e documental (`photo` / `archival` / `map`)** | Toda imagem em `figure` ou `gallery` marcada como `photo`, `archival` ou `map` possui origem documental real verificável, `credit`, `year` e `license` honestos e **zero indício de fabricação por IA**. Ilustrações (`illustration`) não se passam por documento histórico. | `BLOQUEANTE` |
| **EX-6** | **Qualidade técnica dos exercícios e soluções em 4 partes** | Enunciados bem postos (sem subdeterminação acidental), `hint` útil sem entregar a resposta final, e `solution` tecnicamente sólida nas 4 partes (estratégia, passos completos, verificação de sanidade/casos limite e *insight*). | `BLOQUEANTE` (erro na solução ou enunciado quebrado) / `SUGESTÃO` (melhoria de sanidade) |

### 2.1 CheckEval — Auditoria Adversarial de Cadernos de Problemas (`practice/*.yaml`)

> Marque `N/A` se o livro não possuir `practice/*.yaml` nem `problem_sets`. Quando houver, audite cada lista com rigor adversarial (`arquivo:exercise-id` **ANTES** do veredito).

| ID | Critério | O que caçar em modo adversarial (*defect-hunting*) | Severidade típica se `FAIL` |
|---|---|---|---|
| **EX-P1** | **Zero afirmações falsas ou autocontradições internas** | Nenhuma afirmação matemática/conceitual falsa nem contradição entre `prompt`, `solution.steps`, `audit_points`, `sanity_check`, `common_pitfall` e `numeric_check` (com recomputação independente em `/tmp/`). | `BLOQUEANTE` |
| **EX-P2** | **Sem circularidade nem uso silencioso fora de `covers_chapters`** | Nenhuma demonstração/argumento é circular; nenhum problema depende silenciosamente de teoremas, ferramentas ou jargões de capítulos futuros fora de `covers_chapters` sem glosa explícita. | `BLOQUEANTE` |
| **EX-P3** | **Zero vazamento no `prompt` (`critique` e `claim_eval`)** | O enunciado (`prompt`) nunca entrega nem denuncia antecipadamente o diagnóstico da falha (`critique`) ou o `solution.verdict` (`claim_eval`) que o estudante deve descobrir. | `BLOQUEANTE` |
| **EX-P4** | **Zero *bottom-out spoilers* semânticos em `hints`** | As dicas (`hints` em `orientation` / `tool` / `key_idea`) jamais entregam o `verdict`, a forma exata do contraexemplo pronto ou o atalho numérico final. | `BLOQUEANTE` |
| **EX-P5** | **Notação congelada e `alternative_approach` genuíno** | Consistência estrita com a notação congelada no `SPEC.md` (zero colisão de símbolos como `*`, `\mathbf{e}_k` ou convenções concorrentes) e `alternative_approach` representando método/prova/leitura genuinamente alternativo (não mera paráfrase de `steps`). | `BLOQUEANTE` (colisão de notação ou método falso) / `SUGESTÃO` (`alternative_approach` fraco) |
| **EX-P6** | **Pluralismo epistêmico (`interpretativo`, `argumentativo`, `empirico`)** | Ausência de binarismo positivista artificial em `claim_eval` (quando o tema exige `verdict` nuançado/condicional) e honestidade historiográfica/pluralismo real em `alternative_approach`. `N/A` em volumes estritamente `formal`/`construtivo`. | `BLOQUEANTE` (binarismo ou distorção de escolas) / `SUGESTÃO` (nuance adicional) |

---

## 3. Âncoras BARS `1–4` — Dimensão `Rigor`

Atribua **um único inteiro `1–4`** (sem decimais):

- **`1` — Deficiente *(bloqueante)*:** erro factual, matemático ou de código grave; prova com falha lógica séria; citação fabricada ou atribuída ao trabalho errado; ou imagem documental (`photo`/`archival`/`map`) gerada por IA.
- **`2` — Abaixo do Padrão *(revisão obrigatória)*:** múltiplos pequenos erros de conta/unidade/notação, hipóteses importantes omitidas, dados sintéticos apresentados sem rótulo ou controvérsia de domínio tratada como consenso sem ressalva.
- **`3` — Padrão Editorial de Publicação *(alvo normal de aprovação)*:** 100% dos cálculos/códigos conferidos sem erro, citações semanticamente fiéis, honestidade visual intacta e rigor calibrado exatamente ao `epistemic_mode` e ao `profile` do `SPEC.md`.
- **`4` — Referência Excepcional *(raro)*:** além de cumprir integralmente o nível `3`, apresenta síntese técnica, contraexemplo iluminador, prova ou análise de fontes primárias de nível publicável de referência. **Inválido sem citação explícita do elemento brilhante (`arquivo:bloco/id`).**

---

## 4. Encerramento Obrigatório

1. Liste os **3 pontos mais fracos de rigor/precisão** do volume (mesmo se `Rigor = 3` ou `4` e `BLOQUEANTE = 0`), cada um com `arquivo:bloco/id`.
2. Remova `/tmp/<slug>_reviewer_expert_<id>/` antes de enviar o parecer ao Coordenador.
