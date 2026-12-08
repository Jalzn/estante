# Modo Interpretativo e Argumentativo (`mode-interpretativo.md`)

> Carregue este guia **somente** quando o modo epistêmico efetivo do capítulo for `interpretativo` (História, Estudos Culturais, Crítica Literária, Sociologia Histórica) ou `argumentativo` (Filosofia, Direito, Teoria Política).

---

## 1. Base Científica (Bruner, Willingham e Wineburg)

Livros de Humanidades falham quando imitam apostilas de Exatas (pilhas de caixas de definição) ou quando viram crônicas sem método. Apoie-se em três pilares empíricos:

1. **Modo Narrativo de Pensamento *(Jerome Bruner)*:** a mente compreende processos históricos e culturais por meio de **agentes, intenções, restrições institucionais e contingência temporal** — não por listas estáticas de atributos.
2. **Os 4 Cs da Memória Narrativa *(Daniel Willingham)*:** organize cada seção `h2` em torno de:
   - **Causalidade** (*Causality*): um evento ou decisão desencadeia o seguinte (evite *“e depois... e depois...”*);
   - **Conflito** (*Conflict*): interesses materiais, religiosos, políticos ou filosóficos em tensão real;
   - **Complicações** (*Complications*): obstáculos imprevistos que bloqueiam a saída óbvia;
   - **Personagens** (*Character*): atores históricos ou grupos sociais concretos com agência e dilemas verificáveis.
3. **Heurística de Leitura Crítica de Fontes *(Sam Wineburg)*:** ensine o leitor a pensar como historiador ou exegeta por meio de 4 operações explícitas:
   - ***Sourcing***: quem escreveu, quando, em que gênero textual e para qual audiência?
   - ***Contextualization***: que condições materiais, políticas e culturais moldam o documento?
   - ***Corroboration***: o que outras fontes independentes (epigrafia, arqueologia, relatos rivais) confirmam ou desmentem?
   - ***Close Reading***: que vocabulário, metáforas, omissões e tensões internas revelam o que o autor não diz abertamente?

---

## 2. Prosa Causal Contínua e Economia de Caixas

- **Mínimo de caixas formais:** em `interpretativo`, raramente use `callout` `variant: "definition"` (e quase nunca `theorem`/`proposition`). Conceitos históricos e historiográficos nascem melhor **costurados na prosa narrativa** a partir de um evento ou documento concreto.
- Reserve `callout` para:
  - `variant: "pitfall"`: anacronismos, teleologias, essencialismos étnicos ou leitura ingênua de fontes parciais;
  - `variant: "note"`: divergência historiográfica específica ou convenção terminológica pontual (ex.: uso de *amazigh* vs. *Mauri*).
- **Zero caixas coladas:** toda caixa ou bloco visual deve ser precedido e seguido por prosa causal que o conecte ao argumento da seção.

---

## 3. Uso Estratégico dos Blocos de Humanidades

### `quote` como Fonte Primária (`variant: 'primary_source'`)
Em vez de apenas parafrasear documentos-chave, traga trechos literais verificados usando os campos estendidos de `quote`:
- `id`: âncora referenciável no texto (`cap01-quote-altava-508`);
- `variant: primary_source` *(use `epigraph` apenas para epígrafes breves de abertura)*;
- `source_meta`: identificação estruturada (ex.: `Inscrição latina CIL VIII 9835 · Altava, 508 EC`);
- `original_text` e `original_lang` *(opcionais)*: trecho breve no idioma original (latim, árabe, grego, francês etc.) quando a escolha vocabular importar para o argumento;
- `sourcing_note`: 1–2 frases aplicando *Sourcing* de Wineburg (gênero, audiência, viés ou silêncio documental);
- `attribution` + `cite` (chave verificada em `references.yaml`). Marque cortes com `[...]` e traduções próprias com `[tradução nossa]`.

### `worked_example` como Análise Guiada (`kind: 'source_analysis' | 'case_study' | 'argument_analysis'`)
- Em `interpretativo`, use `kind: source_analysis` (exegese cruzada de 2–3 fontes seguindo *Sourcing → Contextualization → Corroboration → Veredito*) ou `kind: case_study` (decomposição de crise política, reforma institucional ou processo urbano).
- Em `argumentativo` (Filosofia/Direito), use `kind: argument_analysis` (premissas → forma inferencial → contraexemplo/objeção → réplica).
- Use `steps[].subgoal` para nomear cada heurística (ex.: `Sourcing`, `Corroboração`, `Reconstrução de premissas`), `steps[].blocks` quando um passo precisar embutir `quote`, `table` ou `list`, e `faded: true` + `prompt` no passo final de síntese (com critério objetivo de autoavaliação na resposta).

### `table` Comparativa (`variant: 'comparison'` + `row_headers: true`)
- Use `variant: comparison` e `row_headers: true` para contrastar formações políticas, escolas historiográficas, interpretações jurídicas ou correntes filosóficas lado a lado — sem apagar nuances em frases binárias. Cite as fontes na coluna ou em `table.source`.

### Mídia Documental (`figure`, `gallery`, `timeline`)
- **`figure` (`kind: archival | map | photo`):** **NUNCA gerada por IA.** Exige acervo real, `year`, `credit` e `license` congelados no `SPEC.md`. Use `hotspots` (3–6) para guiar o olhar em manuscritos, mapas históricos, moedas ou plantas arquitetônicas, ou `layout: split` + `body` para comentário contínuo.
- **`gallery` (`compare` | `grid` | `carousel`):** excelente para contrastar mapas de duas épocas (`compare`) ou estilos arquitetônicos/iconográficos (`grid`).
- **`timeline`:** substitui muros de datas na prosa; cada evento traz `summary` causal (1–2 frases), contexto/debate em `details` (colapsável) e `cite` verificado em `references.yaml`.

---

## 4. Verificação Documental e Honestidade Historiográfica

- **Sem Python artificial (`runner: none`):** nunca invente scripts Python só para preencher `verified_by`. Use `verified_by` documental rastreável (ex.: `'Verificação documental: CIL VIII 9835 em Modéran (2003, p. 375), Conant (2012) e Procópio (Guerras III–IV).'`) e confira datas, nomes, localizadores (`[@chave, p. 42]`) e citações literais contra `references.yaml`.
- **Consenso vs. controvérsia:** separe claramente fatos documentados de hipóteses interpretativas concorrentes, atribuindo cada leitura aos seus autores sem mascarar uma escola como verdade consensual.
- **Exercícios e *checkpoints*:** aplique a regra anti-ilusão de competência (Matuschak) — peça diagnóstico de viés documental, corroboração entre duas passagens, classificação de causa estrutural vs. conjuntural ou avaliação de objeção filosófica, sempre com critérios explícitos de autoavaliação na resposta e na solução em 4 partes.
