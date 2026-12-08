# Protocolo de Comparação Pareada Cega (*Pairwise* + *Position Swapping*)

> **Objetivo:** medir com rigor se uma reforma, reescrita ou polimento de capítulo **realmente melhorou** o livro (e **bloquear regressões**) eliminando tanto a inflação de notas absolutas quanto o viés de posição (*position bias*) de avaliadores LLM.

---

## 1. Escopo de Aplicação

- **Piloto de reforma / migração de qualidade:** aplicar em **100% dos capítulos modificados**.
- **Operação em escala (catálogo inteiro / ondas amplas):** aplicar em **amostragem de ~20% dos capítulos**, garantindo obrigatoriamente os **capítulos-âncora**:
  1. Capítulo de abertura (`cap00` ou `cap01`);
  2. Capítulo mais formal/denso do livro;
  3. Capítulo com maior carga de mídia/widgets;
  4. Capítulo de síntese ou fechamento de Parte crítica.

---

## 2. Preparação Cega (*Blinding*)

Antes de apresentar o par ao juiz pareado (que atua em **somente leitura** e não foi o autor da reescrita):
1. Extraia o snapshot **Antes** (ex.: `git show <ref_base>:books/<slug>/chapters/capXX.yaml`) e o snapshot **Depois** (versão candidata atual).
2. Remova ou masque pistas óbvias de versão (comentários de revisão, timestamps, campo `status` se diferir, nomes de arquivo contendo `old`/`new`/`v2`).
3. Rotule os candidatos exclusivamente como **`Versão A`** e **`Versão B`**.
4. Forneça ao juiz o contexto neutro necessário: `books/<slug>/SPEC.md` (`profile`, `epistemic_mode`, público-alvo) e o contrato do capítulo.

---

## 3. Execução Dupla com *Position Swapping*

Cada capítulo avaliado passa por **2 rodadas independentes** (em contextos limpos separados para que a Rodada 2 não veja o veredito da Rodada 1):

| Rodada | `Versão A` | `Versão B` |
|---|---|---|
| **Rodada 1 (Ordem Direta)** | Versão **Antiga** (Antes) | Versão **Nova** (Depois) |
| **Rodada 2 (Ordem Invertida)** | Versão **Nova** (Depois) | Versão **Antiga** (Antes) |

### Critérios Comparados em Cada Rodada
Em cada rodada, o juiz compara `Versão A` vs. `Versão B` nos **4 eixos** (alinhados ao perfil BARS):
1. **Rigor** (precisão técnica/factual, consistência de contas/fontes, honestidade epistemológica);
2. **Didática** (progressão sem saltos, Equação Viva / 4 Cs + Wineburg, qualidade da prática nos 5 critérios de Matuschak);
3. **Visual / Estrutura** (ritmo editorial, zero caixas coladas, integração de diagramas/labs/mídia sem *split-attention*);
4. **Prosa** (fluidez na voz alta, clareza em PT-BR/VOLP, corte de redundâncias).

> **Regra de evidência prévia:** o juiz **deve citar pelo menos 2 passagens/blocos concretos** que diferenciam `A` de `B` **antes** de declarar `Vencedor: A`, `Vencedor: B` ou `Vencedor: EMPATE`.

---

## 4. Matriz Determinística de Decisão

Após desmascarar as duas rodadas, aplique mecanicamente a tabela abaixo:

| Rodada 1 `(Antiga, Nova)` | Rodada 2 `(Nova, Antiga)` | Veredito Agregado | Ação Obrigatória |
|---|---|---|---|
| **Nova** (`B`) vence | **Nova** (`A`) vence | **`WIN`** | **Melhoria confirmada.** Aprovar mudança (desde que Camadas 1 e 2 estejam verdes). |
| **Nova** vence | `EMPATE` | **`INCONSISTENT / TIE`** | **Revisão humana obrigatória.** Avaliar se o ganho é real ou marginal/estético. |
| `EMPATE` | **Nova** vence | **`INCONSISTENT / TIE`** | **Revisão humana obrigatória.** |
| `EMPATE` | `EMPATE` | **`INCONSISTENT / TIE`** | **Revisão humana obrigatória** (mudança neutra — verificar se vale manter). |
| **Nova** vence | **Antiga** vence | **`INCONSISTENT / TIE`** | **Revisão humana obrigatória** (viés de posição detectado — *swap* divergiu). |
| **Antiga** vence | **Nova** vence | **`INCONSISTENT / TIE`** | **Revisão humana obrigatória** (viés de posição detectado — *swap* divergiu). |
| **Antiga** vence | `EMPATE` *(ou vice-versa)* | **`LOSS`** | **Bloqueia regressão.** Proibido promover sem corrigir os pontos onde a Nova piorou e reexecutar o par. |
| **Antiga** (`A`) vence | **Antiga** (`B`) vence | **`LOSS`** | **Bloqueia regressão imediata.** Reverter ou retrabalhar integralmente antes de nova auditoria. |

> **Regra de segurança:** mesmo se houver `WIN` estilístico, qualquer erro factual/matemático/DAG `BLOQUEANTE` introduzido na versão **Nova** converte o resultado automaticamente em **`LOSS`**.

---

## 5. Registro Padronizado do Julgamento Pareado

```markdown
## Relatório Pairwise Cego — `<slug>` (`<ref_base>` vs. candidato)

| Capítulo | Rodada 1 `(Antiga, Nova)` | Rodada 2 `(Nova, Antiga)` | Veredito | Eixos decisivos e evidências (`bloco/id`) |
|---|---|---|---|---|
| `cap01.yaml` | Nova (`B`) | Nova (`A`) | **WIN** | Prosa e Didática: eliminou 2 caixas coladas e adicionou caso limite em `eq-cap01-02`. |
| `cap04.yaml` | Nova (`B`) | Antiga (`B`) | **INCONSISTENT / TIE** | Viés de posição: ganho de concisão na Nova vs. exemplo mais claro na Antiga (`ex-cap04-01`). |
| `cap07.yaml` | Antiga (`A`) | Antiga (`B`) | **LOSS** | Regressão: corte removeu transição intuitiva antes de `def-cap07-01`. |

### Resumo
- `WIN`: X · `INCONSISTENT / TIE`: Y *(encaminhados para revisão humana)* · `LOSS`: Z *(bloqueados)*
```
