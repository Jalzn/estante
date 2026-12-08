# Modo STEM: `formal` e `construtivo` (`mode-stem.md`)

> Carregue este guia **somente** quando o modo epistêmico efetivo do capítulo for `formal` (Matemática, Física Teórica, Teoria da Computação) ou `construtivo` (IA, Sistemas, Compiladores, Engenharia de Software, Algoritmos).

---

## 1. Equação em 3 Tempos

Nunca despeje uma equação seca nem comprima uma derivação de 4 igualdades dentro de um único parágrafo corrido. Toda fórmula central segue **3 tempos**:

1. **Intenção (antes do bloco `formula`):** 1–2 frases dizendo *qual relação ou invariante* estamos capturando e *por que* ela resolve o gargalo aberto na seção.
2. **Peças anotadas (dentro do bloco `formula`):**
   - `latex` limpo (use `\begin{aligned}...\end{aligned}` quando houver 2+ passos);
   - **`intuition`** *(campo dedicado de `formula`)*: 1 frase direta traduzindo a equação em linguagem geométrica, física ou operacional;
   - **`annotations`**: apenas os símbolos **novos ou críticos** (2–4 entradas concisas, zero legenda enciclopédica).
3. **Caso extremo / teste de sanidade (logo após o bloco `formula`):** teste imediatamente um limite verificável ($\tau \to 0$, $d_k \to \infty$, $\mathbf{A} = \mathbf{I}$, $T = 1$, caso $2 \times 2$) para fixar a *Concept Image* e provar que a expressão se comporta como esperado.

---

## 2. Provas Hierárquicas em 2 Níveis *(Lamport / Hodds)*

Provas longas em prosa monolítica paralisam o autodidata. Estruture `callout.proof` sempre em **2 níveis**:

- **Nível 1 — Mapa da prova (`proof.idea`, sempre visível):** 2–4 linhas explicando a alavanca central da demonstração (ex.: *“Aplicamos a divisão euclidiana para mostrar que o resto tem grau menor que o mínimo e, portanto, é zero; a unicidade sai por divisibilidade mútua”*). O leitor compreende o *porquê* antes de conferir cada manipulação.
- **Nível 2 — Passos completos sem saltos (`proof.blocks`):** cada etapa numerada/rotulada, com equações em bloco `formula` quando houver mais de 2 passagens algébricas.
  - Em `construtivo` (e `pratico`), use `collapsible: true` por padrão para manter o fluxo de leitura ágil sem esconder a demonstração.
  - Em `formal` (`academico`), deixe `collapsible: false` nos teoremas estruturantes do capítulo e `collapsible: true` em lemas auxiliares ou verificações rotineiras.
  - **Proibido:** *“é imediato ver que...”* ou pular substituições não triviais.

---

## 3. *Subgoal Labeling* Unificado *(Catrambone / Margulieux)*

Para gerar transferência real da leitura para os exercícios, **reutilize os mesmos 3–4 rótulos de submeta** (`steps[].subgoal`) ao longo de todo o capítulo:

- **Equação / Teorema** → anuncia as 3–4 fases do procedimento;
- **`worked_example.steps[].subgoal`** → aplica exatamente esses rótulos (ex.: `1. Projetar e escalonar`, `2. Atualizar máximo e fator de correção`, `3. Acumular saída ponderada`), com `faded: true` + `prompt` na última submeta;
- **`codewalk.annotations`** → referencia o mesmo subgoal e a equação (`eq_ref: "#capXX-eq-..."`) junto ao `shape`;
- **`exercise.solution.steps`** → organiza a resolução com os mesmos marcos mentais.

---

## 4. `codewalk` Enxuto e Verificação em `verification/`

- **Tamanho ideal:** **35–65 linhas** focadas estritamente no algoritmo ou invariante do capítulo (sem CLI, carregamento de arquivos, logging ou *boilerplate* de treino).
- **Anotações precisas:** use `annotations` (`lines`, `note`, `shape?`, `eq_ref?`) cobrindo os pontos onde dimensões ou invariantes mudam — nunca anote linhas triviais de importação.
- **Separação texto vs. teste:** testes exaustivos, comparação contra `autograd`/referência, *edge cases* e validação numérica vivem em `books/<slug>/verification/capXX_verify.py` (compatível com **Python 3.9.6**: inclua `from __future__ import annotations`).
- **Sem *spoiler* de `engineering`:** se um exercício pede para implementar o mecanismo X, mostre no texto o contrato, as peças e uma versão reduzida — guarde a implementação completa em `exercise.solution`.
- **Rastreabilidade:** preencha `verified_by: 'verification/capXX_verify.py::nome_funcao'` em todo `worked_example` e `exercise.solution` com cálculo ou código.

---

## 5. Gráficos Logarítmicos (`chart` com `y_scale: 'log'`)

Quando a grandeza cruzar ordens de grandeza (leis de escala, erro de aproximação $10^{-1} \to 10^{-8}$, tráfego de memória $T = 512 \to 131\,072$):
- Declare `y_scale: log` em `chart`.
- **Restrições duras do schema:** permitido **apenas** em `kind: line` ou `kind: area` (**proibido em `kind: bar`**), e **todos** os valores não nulos de `series[].values` (assim como `y_min`, se informado) devem ser **estritamente `> 0`**.
- Use `annotations` nos pontos de regime (joelho *Roofline*, limite de precisão `FP16`, limiar assintótico).

---

## 6. Divergência Explícita: `formal` vs. `construtivo`

Embora compartilhem o núcleo STEM, **`formal`** (ex.: `algebra-linear`) e **`construtivo`** (ex.: `transformers-llms`) divergem deliberadamente em ênfase e orçamento de blocos:

| Dimensão | `formal` *(ex.: `algebra-linear`)* | `construtivo` *(ex.: `transformers-llms`)* |
|---|---|---|
| **Eixo do capítulo** | Estruturas, invariantes, teoremas de classificação e equivalências. | Gargalos físicos/algorítmicos, contratos de sistema, complexidade e execução. |
| **Proporção de `theorem` / `proposition`** | Alta (2–4 resultados estruturais bem espaçados por prosa; nunca colados). | Seletiva (1–2 resultados que garantem exatidão, estabilidade numérica ou custo assintótico). |
| **`callout.proof`** | Central; `proof.idea` + passos completos abertos nos teoremas principais. | Focado em invariantes/estabilidade; `proof.idea` visível + passos geralmente em `collapsible: true`. |
| **`codewalk`** | **Opcional** (breve ilustração computacional ou diagnóstico de instabilidade numérica, ex.: perturbação $\varepsilon$ em Jordan). | **Esperado** (35–65 linhas executáveis ligadas a `eq_ref` e `shape`, validadas em `verification/`). |
| **`worked_example`** | Cálculo pequeno simbólico/matricial ($2\times 2$, $3\times 3$) ou construção de contraexemplo. | Rastreamento numérico em bloco mínimo (ex.: $B_r=1, B_c=2$), orçamento de memória/FLOPs ou *trace* de algoritmo. |
| **Exercícios prioritários** | `warmup`, `fading`, `diagnosis` (contraexemplos), `proof`, `interleaved`. | `warmup`, `fading`, `engineering` (implementação/projeto), `diagnosis` (bugs/gargalos), `interleaved`. |
| **Mídia típica** | `diagram` geométrico (`svg_asset`), `interactive_lab` de transformação, `animation` seletiva. | `diagram` de fluxo/memória, `chart` (`y_scale: log` + `annotations`), `interactive_lab` de hiperparâmetros, `animation` de *tiling*. |
