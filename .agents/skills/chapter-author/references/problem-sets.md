# Cadernos de Problemas e Exercícios *Paper-First* (`problem-sets.md`)

> Manual canônico para redigir **Cadernos de Problemas** (`books/<slug>/practice/*.yaml`) e **exercícios de capítulo** no padrão *Paper-First* da Estante, válido para todos os **6 `epistemic_mode`**. Consulte [blocks-cheatsheet.md](./blocks-cheatsheet.md) para o contrato exato Zod `.strict()`.

---

## 1. Filosofia *Paper-First* (Halmos · Knuth · Pólya · Bianshi · Wineburg)

Na Estante, praticar não é clicar em alternativas: **o leitor resolve no papel, com lápis e borracha** (no *Modo Folha Limpa* ou em folha impressa), usa dicas apenas quando trava de verdade e audita o próprio trabalho ponto a ponto contra o gabarito.

- **Proibições absolutas:** zero *Proof Blocks* (`ordering`), zero múltipla escolha escolar (`choices`), zero placar, pontos, *streaks* ou nota automática.
- **Adaptação epistêmica automática:** a interface traduz títulos de seção, crachás de arquétipo, rótulos de dicas e seções do gabarito conforme o `epistemic_mode` efetivo via `app/src/lib/epistemicLabels.ts` — o autor escolhe o `archetype` semântico e redige com rigor próprio do domínio.

---

## 2. Os Três Eixos Ortogonais (`archetype` × `difficulty` × `source_chapters`)

Todo exercício não orientador (`level != "guiding"`) deve declarar **`archetype`**, **`difficulty`** e, em Cadernos de Problemas, **`source_chapters`** e **`paper_time_min`**. *(No schema, `exercise` exige ao menos um entre `level` ou `archetype`, e proíbe a contradição `level: "warmup"` com `difficulty >= 3`; em cadernos novos e revisões, use sempre `archetype` + `difficulty`.)*

### Eixo A — `archetype` nos 6 `epistemic_mode`

| `archetype` | `formal` / `construtivo` | `empirico` | `interpretativo` | `argumentativo` | `projetual` |
|---|---|---|---|---|---|
| **`apply`** | Cálculo direto, fatoração, *trace* ou implementação | Estudo de caso quantitativo ou conta calibrada | Análise focada de fonte ou episódio | Análise conceitual de texto/conceito | Aplicação de princípio a caso concreto |
| **`variation_chain`** | Cadeia *Bianshi* `(a)–(d)` variando hipótese/corpo/arquitetura | Estática comparativa (choques de parâmetros) | Contraste entre 2–3 fontes ou contextos | Variação sistemática de premissas | Variação de escala, restrição ou suporte |
| **`claim_eval`** | Verdadeiro ou falso (prova ou contraexemplo mínimo) | Avaliação de afirmação empírica/causal | Exame de tese historiográfica | Avaliação de tese filosófica/jurídica | Avaliação de princípio/heurística de projeto |
| **`construct`** | Construir objeto sob restrições, provar ou projetar algoritmo | Modelagem estilizada sob hipóteses | Reconstrução histórica fundamentada | Construção de argumento ou objeção | Prototipagem/especificação sob restrições |
| **`critique`** | Caça à falha em prova/cálculo ou diagnóstico de bug | Crítica de modelo, desenho ou série | Crítica documental (*sourcing*/viés) | Refutação de falácia ou objeção | Crítica de artefato ou antipadrão |
| **`synthesis`** | Demonstração integradora ou arquitetura completa | Síntese empírica cruzando mecanismos | Debate historiográfico entre escolas | Síntese filosófica articulando autores | Síntese projetual integrando *trade-offs* |

> **Regra de ouro para `claim_eval`:** exige **`solution.verdict` obrigatório em texto livre**. Em `formal`/`construtivo`, o veredito costuma ser *Verdadeiro*, *Falso* ou *Condicional* (ex.: verdadeiro em $\mathbb{R}$, falso em $\mathbb{C}$). Em Humanas, Filosofia e Economia (`interpretativo`, `argumentativo`, `empirico`), **jamais force simplismo binário**: qualifique o escopo, as condições institucionais e as evidências em que a tese se sustenta ou falha.

### Eixo B — `difficulty` (`1`–`5`) calibrada por `profile`

| Nível | Rótulo UI | Papel cognitivo | `introdutorio` | `pratico` | `academico` |
|---|---|---|---|---|---|
| `1` | Aquecimento | Aquecer a definição/mecanismo sem armadilhas | 25–35% | 15–20% | 10–15% |
| `2` | Padrão | Aplicação limpa com 1–2 viradas conceituais | 40–50% | 30–35% | 20–25% |
| `3` | Síntese | Cadeias de variação, auditoria e construção sob restrições | 20–25% | 30–35% | 30–35% |
| `4` | Desafio | Provas multi-etapa, casos-limite e integração de sistema | 0–10% | 15–25% | 20–25% |
| `5` | Fronteira | Pontes para partes futuras ou resultados clássicos abertos | — | 0–5% | 10–15% |

### Eixo C — `source_chapters` (Intercalação Real)

- Em Cadernos de Problemas de Parte (`practice/*.yaml`), a **maioria das questões** (meta $\ge 70\%$) deve combinar **`>= 2` capítulos** em `source_chapters` (ex.: `[cap01, cap03]`).
- Não liste um capítulo em `source_chapters` apenas por menção superficial: o procedimento ou argumento da solução precisa mobilizar efetivamente conceitos de cada capítulo listado.

---

## 3. Dicas Heurísticas em Camadas (`hints`) — Regras Anti-*Bottom-Out*

Substitua dicas monolíticas por **camadas progressivas** (`hints[]`) alinhadas a Pólya:
1. `role: orientation` — recorta o problema ou indica por onde começar a explorar.
2. `role: tool` — lembra qual invariante, teorema, método ou heurística de leitura (com link interno `[Capítulo XX](capXX#id)`) entra em jogo.
3. `role: key_idea` — aponta a alavanca decisiva sob a forma de pergunta ou foco, ainda exigindo que o leitor execute o raciocínio.

- **Orçamento de camadas:** **2 camadas** (`orientation` → `tool`) nos níveis `1`–`2`; **2 a 3 camadas** (`orientation` → `tool` → `key_idea`) nos níveis `3`–`5`.
- **Exclusividade de schema:** `hint` (singular) e `hints` (plural) são **mutuamente exclusivos**; use `hints` em todo Caderno de Problemas e em exercícios revisados.

### Proibições Anti-Spoiler *(lições da Rodada Adversarial)*

1. **Nunca vaze o veredito de `claim_eval`** no enunciado ou nas dicas. Formule de modo simétrico (*“Prove ou exiba contraexemplo”*) e sugira testes neutros (*“teste matrizes invertíveis e de posto $1$”*, jamais *“procure um contraexemplo”*).
2. **Nunca entregue o formato/dimensão exata do contraexemplo pronto** (jamais *“use uma matriz $1\times 2$”* ou *“tente $\mathbf{A}^2 = \mathbf{0}$”*). Guie pelo mecanismo (*“em qual etapa a demonstração usou o fato de as entradas serem reais?”*).
3. **Nunca vaze atalho numérico em `numeric_check`:** `placeholder` não pode coincidir com `expected`, e nenhuma dica pode entregar a substituição aritmética final pronta.
4. **Nunca entregue no enunciado de `critique` qual passo quebrou:** apresente a demonstração, o cálculo ou o argumento defeituoso de forma plausível e neutra; localizar o passo exato é parte central da tarefa.

---

## 4. Oráculo Numérico Silencioso (`numeric_check`)

O `numeric_check` oferece uma caixa discreta para conferir um número final sem gamificação nem exposição prematura da solução.

- **Quando usar:** **apenas** quando o problema (ou um subitem explícito) termina naturalmente num escalar ou expressão numérica única (ex.: valor crítico $k = 2$, coordenada $c_3 = 10$, parâmetro $\alpha = 5$).
- **Proibido escalarizar artificialmente:** jamais force um input numérico em provas, construções não únicas ou análises discursivas (ex.: nunca peça *“informe o traço da matriz que você escolheu”*).
- **`traps[]` (máx. 6):** mapeie os erros algébricos ou conceituais reais mais prováveis (erro de sinal, etapa omitida, variável trocada) com `feedback` explicativo que diagnostica o equívoco **sem entregar a resposta final**.
- **Verificação computacional obrigatória:**
  - Sempre que `numeric_check` existir, **`solution.verified_by`** (em `exercise`) ou **`verified_by`** (em `checkpoint`) é **obrigatório** no schema.
  - O script `books/<slug>/verification/<lista>_verify.py` (Python `3.9.6`, usando `from __future__ import annotations` ou tipagem compatível) deve recalcular cada `expected` e cada `trap`, além de validar os valores contra a variável de ambiente **`ESTANTE_NUMERIC_CHECKS_JSON`** injetada por `verify-book` (modelo de referência em `books/algebra-linear/verification/pratica_parte_01_verify.py`).

---

## 5. Gabarito Auditável no Papel em 1 Clique (`solution`)

O leitor abre o gabarito depois de tentar no papel. Cada campo cumpre um papel distinto (sem redundância):

- **`verdict`** *(obrigatório em `claim_eval`)*: resposta direta e qualificada em texto livre.
- **`strategy`**: 1 frase clara com a ideia central da resolução antes dos detalhes.
- **`steps`** (`SubBlock[]`): resolução completa, rigorosa e autocontida:
  - **Zero circularidade:** não tome como premissa aquilo que a questão pede para provar.
  - **Zero teoremas futuros não definidos:** restrinja os argumentos aos capítulos listados em `covers_chapters` / `source_chapters`. Pontes para capítulos futuros pertencem a `insight` ou `sanity_check`, nunca à prova.
- **`audit_points`** *(2–5 itens; alvo 3–4)*: checklist objetivo do que deve constar na folha do leitor para considerar sua resolução sólida — redigido como critério verificável, **sem copiar parágrafos de `steps`**.
- **`common_pitfall`**: contraste explícito com a resposta rasa, o atalho falho ou o erro conceitual mais típico (modelo *HATs* de Wineburg: mostra *por que* a resposta superficial falha).
- **`alternative_approach`** *(opcional: `{title, steps}`)*: uma **2.ª via real e completa** (outra demonstração independente, método computacional alternativo, ou escola historiográfica/filosófica concorrente). **Nunca** use esse campo para observações laterais curtas (como uma nota de custo em FLOPs — isso pertence a `insight`).
- **`sanity_check`**: teste independente da resposta (substituição direta em $\mathbf{A}\mathbf{x} = \mathbf{b}$, caso extremo $n = 2$, contraexemplo secundário ou teste de coerência documental).
- **`insight`**: 1–2 frases conectando o resultado ao quadro mais amplo do livro.
- **`verified_by`**: símbolo real em `verification/<lista>_verify.py::funcao` (quando `runner != none`) ou nota documental verificável contra `references.yaml` (quando `runner: none`).

---

## 6. Higiene de Metadados, Registro e Validação

```yaml
id: pratica-parte-01                 # kebab-case = nome do arquivo; NUNCA "problemas"
kind: practice
number: "Prática I"
title: 'Caderno de Problemas — Parte I: ...'
summary: 'Resumo conciso do escopo e dos arquétipos cobertos.'
status: revisado
practice_time_min: 270               # coerente com a soma dos paper_time_min
covers_chapters: [cap00, cap01, cap02, cap03]
```

- **Coerência de tempo:** `practice_time_min` deve refletir a soma real dos `paper_time_min` dos exercícios. Se a lista somar mais de 60–90 min, explicite no parágrafo `lead: true` de abertura que o caderno foi desenhado para **múltiplas sessões** à mão (e não uma sentada única).
- **`RESERVED_DOC_IDS`:** nenhum arquivo em `chapters/`, `appendices/` ou `practice/` pode usar `id: problemas` (rota reservada do índice de problemas do livro).
- **Encaixe em `book.yaml` *(editado pelo Coordenador)*:**
  - `parts[].practice`: caderno associado ao encerramento de uma Parte (ex.: `pratica-parte-01`).
  - `book.yaml: problem_sets`: listas de nível de livro (ex.: Exame Integrador ou listas temáticas transversais).
- **Validação antes da entrega:** rode e exija exit code `0` em:
  - `npm --prefix app run validate-book -- <slug>`
  - `npm --prefix app run verify-book -- <slug>` *(confere `ESTANTE_NUMERIC_CHECKS_JSON` e todos os `verified_by`)*
  - `npm --prefix app run lint-pedagogy -- <slug> --chapters <id> --strict`

---

## 7. Mini-Esqueleto Prático (`practice/*.yaml` + Hook `ESTANTE_NUMERIC_CHECKS_JSON`)

```yaml
  - type: exercise
    id: pratica-parte-01-ex-05
    number: 5
    archetype: apply                       # apply | variation_chain | claim_eval | construct | critique | synthesis
    difficulty: 2                          # 1 Aquecimento · 2 Padrão · 3 Síntese · 4 Desafio · 5 Fronteira
    paper_time_min: 10
    source_chapters: [cap00, cap03]        # >= 2 capítulos na maioria das questões da lista
    title: 'Compatibilidade de um vetor em $\mathbb{R}^3$ via núcleo à esquerda'
    prompt:
      - type: paragraph
        text: 'Encontre uma base para $\ker(\mathbf{A}^\top)$ e determine $\alpha \in \mathbb{R}$ tal que $\mathbf{b} \in \operatorname{Im}(\mathbf{A})$.'
    hints:
      - role: orientation
        blocks:
          - type: paragraph
            text: 'Procure um vetor normal ortogonal às duas colunas de $\mathbf{A}$.'
      - role: tool
        blocks:
          - type: paragraph
            text: 'Resolva $\mathbf{A}^\top\mathbf{y} = \mathbf{0}$ e imponha $\operatorname{Im}(\mathbf{A}) = \ker(\mathbf{A}^\top)^\perp$ ([Capítulo 03](cap03#cap03-eq-ortogonalidade-fundamental)).'
    numeric_check:                         # opcional — só quando o problema termina naturalmente em número
      expected: 5
      tol_abs: 0.000001
      placeholder: 'Ex.: 3'                # nunca igual a expected
      traps:
        - value: -5
          tol_abs: 0.000001
          feedback: 'Erro de sinal ao isolar $\alpha$ em $\mathbf{y}^\top\mathbf{b} = 0$.'
    solution:
      strategy: 'Achar o gerador $\mathbf{y}$ de $\ker(\mathbf{A}^\top)$ e impor $\mathbf{y}^\top\mathbf{b} = 0$.'
      steps:
        - type: paragraph
          text: 'Resolvendo $\mathbf{A}^\top\mathbf{y} = \mathbf{0}$, obtemos $\mathbf{y} = [1, -3, 1]^\top$ e $\alpha = 5$.'
      audit_points:
        - 'Montou $\mathbf{A}^\top\mathbf{y} = \mathbf{0}$ e checou ortogonalidade com ambas as colunas.'
        - 'Aplicou $\mathbf{y}^\top\mathbf{b} = 0$ sem erro de sinal, obtendo $\alpha = 5$.'
        - 'Conferiu a combinação linear explícita $\mathbf{A}\mathbf{x} = \mathbf{b}$.'
      common_pitfall: 'Resolver $\mathbf{A}\mathbf{y} = \mathbf{0}$ (núcleo trivial) em vez de $\mathbf{A}^\top\mathbf{y} = \mathbf{0}$.'
      alternative_approach:
        title: 'Via eliminação direta em $[\mathbf{A} \mid \mathbf{b}]$'
        steps:
          - type: paragraph
            text: 'Escalonando $[\mathbf{A} \mid \mathbf{b}]$, a terceira linha zera em $[0, 0 \mid \alpha - 5]$, dando $\alpha = 5$.'
      sanity_check: 'Para $\alpha = 5$, $1\mathbf{a}_1 + 1\mathbf{a}_2 = [1, 2, 5]^\top = \mathbf{b}$.'
      insight: 'A base de $\ker(\mathbf{A}^\top)$ fornece diretamente a equação cartesiana do plano $\operatorname{Im}(\mathbf{A})$.'
      verified_by: 'verification/pratica_parte_01_verify.py::verify_ex_05'
```

No script `verification/<lista>_verify.py` (Python `3.9.6`), valide o oráculo lendo `ESTANTE_NUMERIC_CHECKS_JSON`:

```python
import json, os

def validate_env_numeric_checks(computed_by_block_id):
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return
    for item in json.loads(raw):
        bid = item.get("blockId") or item.get("id")
        if bid in computed_by_block_id:
            assert abs(computed_by_block_id[bid] - float(item["expected"])) <= 1e-9
```
