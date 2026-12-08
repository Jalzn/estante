# Modo Empírico e Projetual (`mode-empirico.md`)

> Carregue este guia **somente** quando o modo epistêmico efetivo do capítulo for `empirico` (Economia, Ciência Política Empírica, Epidemiologia, Biologia, Física/Química Experimental) ou `projetual` (Design, Arquitetura, Engenharia de Produto, UX).

---

## 1. Arco Narrativo Empírico em 4 Tempos

Todo capítulo empírico move o leitor da realidade observada ao mecanismo testável — e de volta aos limites do mundo real:

1. **Episódio empírico ou histórico real *(Estágio 0 — Fratura Produtiva)*:** abra com uma série real surpreendente, uma reforma econômica, um experimento crucial ou uma falha de campo (ex.: o IPCA cair de 47,43% para 1,86% sem congelamento em 1994, ou um ensaio clínico que inverteu a prática médica).
2. **Modelo estilizado ou mecanismo causal:** introduza o modelo mínimo que explica o fenômeno com hipóteses explícitas (agentes, restrições, incentivos, variáveis de controle). Quando houver formalização matemática, siga a **Equação em 3 Tempos** (intenção → `formula` com `intuition` e `annotations` → caso extremo) e use `callout.proof.idea` se houver derivação longa, mantendo o significado empírico sempre visível.
3. **Evidência quantitativa situada:** confronte a previsão do modelo com dados reais verificados via `chart`, `table` e/ou `interactive_lab`.
4. **Limite institucional/biológico e debate entre escolas:** mostre sob quais condições o modelo falha (efeitos de equilíbrio geral, validade externa, viés de seleção, restrições políticas/biológicas) e apresente leituras concorrentes da literatura citando autores de escolas distintas.

> **Adaptação para `projetual` (Design / Arquitetura / Produto):** substitua o passo 2 por *princípios, restrições e invariantes de projeto* e o passo 3 por *estudo de artefatos reais* (`figure` com `hotspots`, `gallery` `mode: compare`, `interactive_lab` de escala/contraste/grid e `worked_example` com `kind: design_critique`).

---

## 2. Uso Estratégico dos Blocos de Evidência

### `chart` (Séries Verificadas e Regimes)
- Use `chart` (`line`, `bar`, `area`) sempre que a tese depender de tendência, ponto de inflexão, dispersão ou comparação entre regimes.
- **Anote os marcos no próprio gráfico (`annotations`):** marque reformas, crises, intervenções ou limiares diretamente nos eixos `x` e `y` (zero *split-attention*).
- Use `y_scale: log` (`line`/`area`, valores `> 0`) para séries de crescimento composto, hiperinflação ou comparações que cruzam ordens de grandeza.
- **Honestidade de `source`:** todo `chart` declara explicitamente se a série é empírica verificada (órgão, período, unidade/base constante e `[@chave]`) ou **sintética/ilustrativa** calculada em `verification/`. Nunca apresente dado simulado como estatística oficial.

### `table` (`source`, `row_headers` e `variant: comparison`)
- Em tabelas estatísticas ou históricas (`variant: data`), informe sempre **unidade, período, deflator/base** e `table.source` (ex.: `'IBGE — Série Histórica do IPCA [@ibge2024series].'`).
- Em tabelas que contrapõem regimes, políticas públicas, desenhos experimentais ou escolas teóricas, use `variant: comparison` + `row_headers: true`.

### `interactive_lab` (Experimentos de Sensibilidade)
- Ideal para choques de parâmetros: deslocamento de curvas, elasticidade, taxa básica de juros, parâmetros epidemiológicos ($R_0$), ou grade/escala tipográfica em `projetual`.
- O `predict_prompt` deve exigir uma previsão direcional ou quantitativa falsificável **antes** de mover os controles (*“Se o ciclo de reajustes encurtar de 4 para 2 meses sob $\pi = 40\%$, o salário real médio sobe ou cai? Estime a ordem de grandeza antes de mover o slider.”*).

### `worked_example` (`case_study` | `worked_example` | `design_critique`)
- Use `kind: case_study` para decompor um episódio empírico/política pública/experimento (dados → mecanismo → contrafactual → veredito).
- Use `kind: worked_example` para contas calibradas (conversão em URV, elasticidade, valor presente, teste de hipótese, estimativa de amostra), sempre rotulando se os parâmetros são empíricos ou sintéticos calibrados.
- Use `kind: design_critique` em livros `projetual` (contexto/usuário → diagnóstico de falha → redesign com invariante → teste de aceitação).
- Em todos os casos, use `steps[].subgoal`, `steps[].blocks` (para embutir `chart`, `table` ou `figure` dentro do passo quando útil) e `faded: true` + `prompt` no passo final.

---

## 3. Verificação Quantitativa em Python (`3.9.6`)

- Todo número derivado — médias reais, variações acumuladas, índices encadeados, conversões de moeda, projeções de modelos estilizados, séries sintéticas de `chart`, `worked_example` e `exercise.solution` — **deve ser validado** em `books/<slug>/verification/capXX_verify.py` (com `from __future__ import annotations` para compatibilidade com Python `3.9.6`).
- Registre `verified_by: 'verification/capXX_verify.py::simbolo'` em cada `worked_example` e `exercise.solution` quantitativo.
- Para séries oficiais externas (IBGE, Banco Central, OMS, Banco Mundial), confira os valores exatos contra a fonte registrada em `references.yaml` e mantenha os cálculos derivados sobre esses valores no script de verificação.
- Em exercícios discursivos de debate entre escolas ou crítica de projeto, inclua critérios objetivos de autoavaliação na resposta e na solução em 4 partes (`strategy`, `steps`, `sanity_check`, `insight`), distinguindo evidência causal de correlação espúria.
