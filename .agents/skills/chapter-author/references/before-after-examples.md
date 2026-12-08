# Exemplos Reais: Antes → Depois (`before-after-examples.md`)

> Cinco pares reais extraídos dos **4 capítulos piloto aprovados** e do **Caderno de Problemas *Paper-First*** da Estante. Use como régua concreta de prosa, ritmo, precisão notacional, costura de mídia e desenho de exercícios. *(Para calibração de Humanas e fontes primárias, consulte também [mode-interpretativo.md](./mode-interpretativo.md).)*

---

## Par 1 — Emagrecimento, Remoção de Bordões e Precisão (`transformers-llms/cap19.yaml`)

### Antes *(literal da versão anterior de `cap19.yaml`)*

```yaml
  - type: callout
    variant: intuition
    id: cap19-int-bancada-deposito
    title: 'A analogia da bancada de oficina e do almoxarifado — e seu limite'
    blocks:
      - type: paragraph
        text: 'Pense na SRAM como uma bancada minúscula de montagem bem diante das suas mãos (~20 MB, onde você alcança qualquer peça a ~19 TB/s) e na HBM como um galpão enorme no fim do corredor (~80 GB, com corredor estreito a ~3 TB/s). A atenção padrão traz ingredientes do galpão, monta uma placa parcial ($\mathbf{S}$), carrega a placa gigante inteira de volta ao galpão, volta lá para buscá-la de novo só para lixá-la (*softmax* $\to \mathbf{P}$), devolve-a ao galpão e faz uma terceira viagem para combiná-la com $\mathbf{V}$. O *FlashAttention* mantém um pequeno recorte na bancada, executa todas as etapas de uma vez e só leva o produto final $\mathbf{O}_i$ ao galpão.'
      - type: paragraph
        text: '**Onde a analogia deixa de valer:** a SRAM de uma GPU não é uma bancada única e contínua; ela é fragmentada entre dezenas de *Streaming Multiprocessors* (SMs) independentes (por exemplo, $108$ SMs na A100, cada um com $\le 192\text{ KiB}$ de memória compartilhada física), exige acessos coalescidos em *warps* de 32 *threads* e sofre conflitos de banco (*bank conflicts*) se o *layout* do bloco for mal escolhido.'
  # ...
  - type: paragraph
    text: 'Para enxergar a desproporção em números concretos, tome uma cabeça do `modelo-7B` com $d = 128$ e contexto $T = 4096$ em `BF16` ($2\text{ bytes}$ por elemento): os tensores úteis $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{O}$ somam apenas $4Td = 2\,097\,152$ elementos ($4{,}0\text{ MiB}$), mas $4T^2$ movimenta $67\,108\,864$ elementos ($128{,}0\text{ MiB}$) — **$32\times$ mais tráfego de HBM** apenas para materializar e reler $\mathbf{S}$ e $\mathbf{P}$! Além disso, a *softmax* executa cerca de $5$ FLOPs sobre $4\text{ bytes}$ transferidos ($\approx 1{,}25\text{ FLOPs/byte}$) — ordens de grandeza abaixo do joelho *Roofline* ($\sim 150$–$300\text{ FLOPs/byte}$).'
  # ... (fechamento)
  - type: paragraph
    text: 'Dominamos agora o núcleo *IO-aware* que tornou contextos longos viáveis [...]: provamos que a *softmax online* e o *tiling* em SRAM calculam a atenção exata reduzindo acessos à HBM para $\Theta(T^2 d^2 / M)$ e memória auxiliar para $O(T)$. Contudo, otimizar o núcleo de atenção de uma sequência isolada ainda deixa dois gargalos monumentais abertos em servidores de inferência em produção [...] No próximo capítulo, resolvemos ambos os problemas com *PagedAttention*, *continuous batching* e a teoria exata da decodificação especulativa.'
```

**Diagnóstico:** (1) intuição presa em `callout` com o bordão robótico *“Onde a analogia deixa de valer:”*; (2) parágrafos de 100–135 palavras carregados de travessões e `!`; (3) fechamento inflado abrindo com *“Dominamos agora...”*; além disso, dois exercícios repetiam o mesmo cálculo de `0,0625 GiB` para $\mathbf{L}$ no `modelo-7B`.

### Depois *(literal do piloto aprovado `books/transformers-llms/chapters/cap19.yaml`)*

```yaml
  - type: paragraph
    text: 'Imagine a SRAM como uma bancada pequena ao alcance das mãos e a HBM como um galpão no fim de um corredor estreito. A atenção padrão monta $\mathbf{S}$, devolve a placa inteira ao galpão, busca de novo para a *softmax* e faz uma terceira viagem para multiplicar por $\mathbf{V}$. O *FlashAttention* traz um recorte mínimo para a bancada e só devolve $\mathbf{O}_i$.'

  - type: paragraph
    text: 'Essa imagem omite um detalhe físico relevante: a SRAM divide-se entre dezenas de SMs independentes ($108$ SMs de até $192\text{ KiB}$ na A100), sensíveis a acessos coalescidos em *warps* de 32 *threads* e conflitos de banco.'
  # ... (após a Eq. 19.1 com formula.intuition)
  - type: paragraph
    text: 'Para $d = 128$ e $T = 4096$ em `BF16`, $4T^2$ representa $32\times$ o tráfego de $4Td$. Na *softmax*, executam-se $\approx 5$ FLOPs para cada $4\text{ bytes}$ transferidos ($\approx 1{,}25\text{ FLOPs/byte}$), muito abaixo do joelho *Roofline* ($\sim 150$–$300\text{ FLOPs/byte}$).'
  # ... (fechamento)
  - type: paragraph
    text: 'O *tiling* em SRAM e a *softmax online* resolvem a atenção exata de uma sequência isolada. Em servidores com múltiplas requisições concorrentes, o *KV cache* ainda desperdiça até $80\%$ da VRAM em fragmentação e o *decode* lê todos os pesos por token; o [Capítulo 20](cap20) ataca ambos com *PagedAttention* e decodificação especulativa.'
```

> **Ganho concreto:** prosa reduzida em ~40% sem perder um único número ou nuance física; zero bordões ou `!`; exercício duplicado consolidado no `cap19-ex-04` (síntese GQA + orçamento de ativações).

---

## Par 2 — Desempilhamento, `proof.idea` e `formula.intuition` (`algebra-linear/cap18.yaml`)

### Antes *(literal da versão anterior de `cap18.yaml`)*

```yaml
  - type: callout
    variant: intuition
    id: cap18-int-ideal-anulador
    title: 'O divisor minimal — e onde a analogia com inteiros para'
    blocks:
      - type: paragraph
        text: 'Pela divisão euclidiana em $\mathbb{F}[\lambda]$, todo anulador de $T$ é múltiplo de um único mônico minimal $m_T(\lambda)$. **Limite da analogia:** fatorar em termos lineares depende de $\mathbb{F}$ ($\lambda^2 + 1$ exige $\mathbb{C}$), e iguais $(p_T, m_T)$ não bastam para semelhança.'

  - type: callout
    variant: definition
    id: cap18-def-polinomio-minimo
    title: 'Ideal anulador e polinômio mínimo $m_T(\lambda)$'
    blocks:
      - type: formula
        id: cap18-eq-ideal-anulador
        label: "(18.1)"
        latex: |
          \mathcal{I}_T = \{\, p \in \mathbb{F}[\lambda] \mid p(T) = 0 \,\}.

  - type: callout
    variant: theorem
    id: cap18-thm-propriedades-minimo
    title: 'Unicidade, divisibilidade e raízes de $m_T$'
    blocks: # ... (lista 1-3)
    proof:
      collapsible: false
      blocks:
        - type: paragraph
          text: '**(1)** Pela divisão euclidiana, $p = q m_T + r$ com $r = 0$ ou $\deg r < \deg m_T$...'

  - type: callout
    variant: theorem
    id: cap18-thm-criterio-diagonalizabilidade
    title: 'Critério de diagonalizabilidade pelo polinômio mínimo'
    blocks:
      - type: paragraph
        text: '$T \in \mathcal{L}(V)$ é diagonalizável sobre $\mathbb{F}$ se, e somente se, $m_T$ fatora em fatores lineares distintos...'
```

**Diagnóstico:** 4 `callout`s colados sem prosa intermediária, `callout(intuition)` com *“**Limite da analogia:**”*, fórmulas sem `intuition`, provas sem `proof.idea` e `chapter_contract` antes do gancho `lead: true`.

### Depois *(literal do piloto aprovado `books/algebra-linear/chapters/cap18.yaml`)*

```yaml
  - type: paragraph
    text: 'Assim como nos inteiros, a divisão euclidiana em $\mathbb{F}[\lambda]$ garante que todos os anuladores de $T$ são múltiplos de um único gerador mônico de grau mínimo.'

  - type: callout
    variant: definition
    id: cap18-def-polinomio-minimo
    title: 'Ideal anulador e polinômio mínimo $m_T(\lambda)$'
    blocks:
      - type: formula
        id: cap18-eq-ideal-anulador
        label: "(18.1)"
        latex: |
          \mathcal{I}_T = \{\, p \in \mathbb{F}[\lambda] \mid p(T) = 0 \,\}.
        intuition: 'Reúne toda relação polinomial satisfeita por $T$, eliminando fatores redundantes via seu gerador mínimo.'
      # ...

  - type: paragraph
    text: 'Esse gerador fornece um invariante fino de semelhança e autovalores. Apenas atenção ao escopo: fatorar $m_T$ depende do corpo $\mathbb{F}$ ($\lambda^2 + 1$ exige $\mathbb{C}$), e mesmos $(p_T, m_T)$ não bastam para semelhança quando $n \ge 4$.'

  - type: callout
    variant: theorem
    id: cap18-thm-propriedades-minimo
    title: 'Unicidade, divisibilidade e raízes de $m_T$'
    blocks: # ... (lista 1-3 preservada)
    proof:
      idea: 'Divisão euclidiana zera o resto de qualquer anulador dividido por $m_T$; para as raízes, fatoramos $m_T(x) = (x - \lambda)q(x)$ e usamos $q(T) \ne 0$ para exibir um autovetor.'
      collapsible: true
      blocks:
        - type: paragraph
          text: '**(1)** Escreva $p = q m_T + r$ com $r = 0$ ou $\deg r < \deg m_T$, donde $p(T) = r(T)$...'

  - type: paragraph
    text: 'Enquanto $p_T$ pode acumular multiplicidades inofensivas (como $(\lambda - 1)^n$ em $\mathbf{I}_n$), $m_T$ só mantém expoentes $\ge 2$ quando faltam autovetores, gerando o critério exato de diagonalizabilidade.'

  - type: callout
    variant: theorem
    id: cap18-thm-criterio-diagonalizabilidade
    title: 'Critério de diagonalizabilidade pelo polinômio mínimo'
    blocks:
      - type: formula
        id: cap18-eq-criterio-diag
        label: "(18.2)"
        latex: |
          m_T(\lambda) = (\lambda - \lambda_1)\cdots(\lambda - \lambda_k), \qquad \lambda_i \in \mathbb{F} \text{ distintos}.
        intuition: 'Sem raízes repetidas em $m_T$, não há defeito de autovetores.'
    proof:
      idea: 'Na ida, o produto de fatores distintos anula cada autoespaço. Na volta, polinômios de Lagrange decompõem $I$ em projetores sobre os autoespaços $E_{\lambda_j}(T)$.'
      collapsible: true
      blocks: # ...
```

---

## Par 3 — Costura de Lab e `Z = H @ W.T + b` com Submetas (`fundamentos-dl-mlp/cap12.yaml`)

### Antes *(literal da versão anterior de `cap12.yaml`)*

```yaml
  - type: callout
    variant: intuition
    id: cap12-int-origami
    title: 'Dobrando uma folha antes de cortar'
    blocks:
      - type: paragraph
        text: 'Dobre uma folha de papel $k$ vezes e faça um único corte reto: ao desdobrar, surgem até $2^k$ cortes espelhados...'
      - type: paragraph
        text: '**Limite da analogia:** um *origami* físico é isométrico (preserva distâncias e ângulos)...'

  - type: interactive_lab
    id: cap12-lab-dobramento-relu
    title: 'Dobramento de hiperplanos ReLU em 2D'
    widget: "relu-folding-lab"
    # ...

  - type: callout
    variant: theorem
    id: cap12-thm-montufar
    # ... (sem prosa após o lab!)

  # ... (na seção seguinte, codewalk colado ao pitfall e usando einsum desconectado do Cap. 11)
  - type: codewalk
    id: cap12-code-contagem-regioes
    code: |
      for W, b in zip(weights, biases):
          Z = np.einsum("ij,kj->ik", H, W) + b         # (N_pts, m_l)
          patterns.append((Z > 0.0).astype(np.uint8))
          H = np.maximum(0.0, Z)
```

**Diagnóstico:** (1) o `interactive_lab` ficava ensanduichado entre dois `callout`s sem prosa de orientação antes nem colheita depois; (2) o `codewalk` usava `np.einsum("ij,kj->ik", H, W) + b` em vez da convenção `Z = H @ W.T + b` do Capítulo 11 e não retomava as submetas (`subgoal`) do Exemplo 12.1.

### Depois *(literal do piloto aprovado `books/fundamentos-dl-mlp/chapters/cap12.yaml`)*

```yaml
  - type: paragraph
    text: 'Para escapar do teto polinomial da largura, distribuímos os $N$ neurônios em $L \ge 2$ camadas ocultas. A primeira camada **dobra** o domínio sobre o mesmo subdomínio de ativações $\mathbf{h}^{(1)}$, como uma folha de *origami* dobrada $k$ vezes antes de um único corte reto [@montufar2014regions; @prince2023udl, cap. 4]. Diferente do papel, porém, camadas afins com ReLU esticam, cisalham e colapsam semiespaços negativos sobre zero, sem preservar comprimentos nem ângulos.'

  - type: paragraph
    text: 'Experimente esse dobramento no laboratório interativo abaixo: compare `depth = 1` (largura $8$) com `depth = 2` (largura $4$) e observe as fronteiras da segunda camada dobrarem ao cruzar as retas da primeira.'

  - type: interactive_lab
    id: cap12-lab-dobramento-relu
    title: 'Dobramento de hiperplanos ReLU em 2D'
    widget: "relu-folding-lab"
    # ...

  - type: paragraph
    text: 'O experimento confirma o contraste: em `depth = 1`, toda fronteira atravessa $[-2, 2]^2$ em linha reta; em `depth = 2`, cada corte da segunda camada quebra sobre os vincos da primeira e replica-se em regiões vizinhas. O teorema seguinte formaliza esse ganho.'
  # ... (na seção seguinte, prosa conecta pitfall ao codewalk + Z = H @ W.T + b + submetas)
  - type: paragraph
    text: 'Medimos essa lacuna em NumPy com as mesmas três submetas do [Exemplo 12.1](#cap12-ex-trab-colapso-2d): `Z = H @ W.T + b` reproduz a [Equação (11.2)](cap11#cap11-eq-mlp-minilote), `local_affine_map` valida a [Equação (12.1)](#cap12-eq-colapso-afim) e `count_regions_2d` conta padrões distintos em $[-2, 2]^2$.'

  - type: codewalk
    id: cap12-code-contagem-regioes
    code: |
      def forward_patterns(X, weights, biases):
          H = X
          patterns = []
          for W, b in zip(weights, biases):
              Z = H @ W.T + b                    # (N_pts, m_l)
              mask = (Z > 0.0).astype(np.uint8)  # padrao binario a^(l)
              patterns.append(mask)
              H = mask * Z                       # equivale a ReLU(Z)
          return H, np.concatenate(patterns, axis=1)
    annotations:
      - lines: "11-19"
        note: '**1. Extrair pré-ativações e padrão binário:** calcula `Z = H @ W.T + b`, grava os bits e propaga `mask * Z`.'
        shape: '(62500, 2) -> (62500, m_l)'
        eq_ref: 'cap11#cap11-eq-mlp-minilote'
```

---

## Par 4 — Resolução de Conflito Notacional (`vlms-multimodal/cap18.yaml`)

### Antes *(literal da versão anterior de `cap18.yaml`)*

```yaml
  # Na Eq. (18.2), \delta_w e \delta_l denotam razões logarítmicas (log \pi_\theta / \pi_ref):
  #   \delta_w(\theta) = \log (\pi_\theta(y_w | I, x) / \pi_ref(y_w | I, x))
  # Mais adiante, o Teorema 18.1 reutilizava a MESMA letra \delta para variações de 1.ª ordem:
  - type: callout
    variant: theorem
    id: cap18-thm-likelihood-displacement
    blocks:
      - type: list
        style: numbered
        items:
          - text: '**Expansão da margem com queda de verossimilhança (*likelihood displacement*):** a variação de primeira ordem da margem é sempre não negativa, $\delta \Delta_{\text{vis}} = \alpha \|\mathbf{g}_w - \mathbf{g}_l\|_2^2 + O(\alpha^2) \ge 0$, mas a variação de $\log \pi_\theta(y_w \mid \mathbf{I}, x)$ satisfaz $\delta \ell_w < 0$ se e somente se:'
          - text: '**Erosão do ganho visual líquido:** a variação de primeira ordem de $S_{\text{vis}}$ é $\delta S_{\text{vis}} = \alpha \langle \mathbf{g}_w - \mathbf{g}_{w,\text{corta}},\, \mathbf{g}_w - \mathbf{g}_l \rangle + O(\alpha^2)$...'
```

**Diagnóstico:** sobrecarga silenciosa do símbolo $\delta$ (razão logarítmica vs. diferencial de primeira ordem no mesmo capítulo), itens de lista de 90+ palavras e prova sem `proof.idea`.

### Depois *(literal do piloto aprovado `books/vlms-multimodal/chapters/cap18.yaml`)*

```yaml
  - type: paragraph
    text: 'Se o VLM responde apenas pelo texto, mascarar o objeto não altera a saída e $S_{\text{vis}} \approx 0$. Para não confundir com $\delta_w, \delta_l$ de [(18.2)](#cap18-eq-delta-wl), usamos ponto superior ($\dot{\ell}_w, \dot{\ell}_l, \dot{\Delta}_{\text{vis}}, \dot{S}_{\text{vis}}$) para variações de primeira ordem após um passo $\Delta\theta$.'

  - type: callout
    variant: theorem
    id: cap18-thm-likelihood-displacement
    title: 'Condição de *likelihood displacement* visual, erosão de $S_{\text{vis}}$ e âncoras'
    blocks:
      - type: paragraph
        text: 'Sejam $\mathbf{g}_w = \nabla_\theta\log\pi_\theta(y_w \mid \mathbf{I}, x)$, $\mathbf{g}_l = \nabla_\theta\log\pi_\theta(y_l \mid \mathbf{I}, x)$, $\mathbf{g}_{w,\text{corta}} = \nabla_\theta\log\pi_\theta(y_w \mid \mathbf{I}_{\text{corta}}, x)$ e $\mathbf{g}_{\text{vis}} = \mathbf{g}_w - \mathbf{g}_{w,\text{corta}}$. Sob um passo DPO $\Delta\theta = \alpha(\mathbf{g}_w - \mathbf{g}_l)$ com $\alpha = \eta c_{\text{DPO}} = \eta\beta\sigma(-\beta\Delta_{\text{vis}}) > 0$ pequeno:'
      - type: list
        style: numbered
        items:
          - text: '***Displacement*:** $\dot{\Delta}_{\text{vis}} = \alpha\|\mathbf{g}_w - \mathbf{g}_l\|_2^2 \ge 0$, mas $\dot{\ell}_w < 0$ se e somente se valer a Equação [(18.9)](#cap18-eq-cond-displacement).'
          - text: '**Erosão de $S_{\text{vis}}$:** $\dot{S}_{\text{vis}} = \alpha\langle \mathbf{g}_{\text{vis}}, \mathbf{g}_w - \mathbf{g}_l \rangle < 0$ sempre que $\mathbf{g}_w - \mathbf{g}_l$ se opuser a $\mathbf{g}_{\text{vis}}$.'
      - type: formula
        id: cap18-eq-cond-displacement
        label: "(18.9)"
        latex: |
          \langle \mathbf{g}_w, \mathbf{g}_l \rangle > \|\mathbf{g}_w\|_2^2
          \quad \Longleftrightarrow \quad
          \cos(\mathbf{g}_w, \mathbf{g}_l) > \frac{\|\mathbf{g}_w\|_2}{\|\mathbf{g}_l\|_2}
        intuition: 'Quando $\mathbf{g}_w$ e $\mathbf{g}_l$ apontam quase juntos e $\|\mathbf{g}_l\|_2 > \|\mathbf{g}_w\|_2$, subtrair $\mathbf{g}_l$ empurra os pesos contra $y_w$.'
    proof:
      idea: 'Expansões de primeira ordem ao longo de $\Delta\theta = \alpha(\mathbf{g}_w - \mathbf{g}_l)$ mostram que a margem cresce com $\|\mathbf{g}_w - \mathbf{g}_l\|_2^2$ enquanto $\dot{\ell}_w$ e $\dot{S}_{\text{vis}}$ ficam negativos sob forte acoplamento textual; projetar o gradiente ancorado sobre $\mathbf{g}_w$ e $\mathbf{g}_{\text{vis}}$ fornece os dois limiares positivos.'
      collapsible: true
      blocks: # ... (passos (1)-(3) usando \dot{\ell}_w, \dot{\Delta}_{\text{vis}}, \dot{S}_{\text{vis}})
```

---

## Par 5 — Exercícios & Cadernos de Problemas: LMS Escolar vs. *Paper-First* (*Bianshi* + Halmos)

### Antes *(antipadrão LMS descartado: antigo `Ex. 4` estilo *Proof Blocks* com banco de passos)*

```yaml
  # ANTIPADRÃO REMOVIDO DO SCHEMA (NUNCA USE ordering / choices / banco de passos)
  - type: exercise
    id: pratica-parte-01-ex-04-legado
    number: 4
    level: proof
    title: 'Ordene os passos da prova de $\operatorname{Im}(\mathbf{A}^\top) \perp \ker(\mathbf{A})$'
    prompt:
      - type: paragraph
        text: 'Arraste os 4 blocos abaixo na ordem correta para provar que $\operatorname{Im}(\mathbf{A}^\top) \perp \ker(\mathbf{A})$:'
    # ordering:
    #   - 'Escreva w = A^T y e Ax = 0.'
    #   - 'Logo w^T x = (A^T y)^T x = y^T (Ax) = 0.'
    #   - 'Portanto, todo vetor do espaço-linha é ortogonal ao núcleo.'
    #   - 'Distrator: Logo A é invertível.'
```

**Diagnóstico:** o formato *Proof Blocks* (reordenação de passos prontos ou múltipla escolha escolar) testa apenas reconhecimento superficial de sintaxe — o leitor nunca precisa escrever a hipótese no papel, nunca testa a fronteira do teorema (o que acontece com $\operatorname{Im}(\mathbf{A})$ ou sobre $\mathbb{C}$?) e sai com ilusão de competência.

### Depois *(literal do piloto *Paper-First* aprovado `books/algebra-linear/practice/pratica-parte-01.yaml`, Ex. 6)*

```yaml
  - type: exercise
    id: pratica-parte-01-ex-06
    number: 6
    archetype: variation_chain
    difficulty: 3
    paper_time_min: 20
    source_chapters:
      - cap00
      - cap03
    title: 'Cadeia de variação: ortogonalidade dos subespaços, falha em $\operatorname{Im}(\mathbf{A})$ e quebra em $\mathbb{C}$'
    prompt:
      - type: paragraph
        text: 'Investigue no papel como a geometria de ortogonalidade entre subespaços fundamentais reage quando alteramos o par de subespaços ou o corpo de escalares:'
      - type: list
        style: bullet
        items:
          - title: '(a)'
            text: 'Demonstre pelas definições que, para toda matriz real $\mathbf{A} \in \mathbb{R}^{m \times n}$, o espaço-linha e o núcleo satisfazem $\operatorname{Im}(\mathbf{A}^\top) \perp \ker(\mathbf{A})$ e $\operatorname{Im}(\mathbf{A}^\top) \cap \ker(\mathbf{A}) = \{\mathbf{0}\}$.'
          - title: '(b)'
            text: 'Para uma matriz quadrada real $\mathbf{A} \in \mathbb{R}^{n \times n}$, é verdade em geral que $\operatorname{Im}(\mathbf{A}) \perp \ker(\mathbf{A})$ ou sequer que $\operatorname{Im}(\mathbf{A}) \cap \ker(\mathbf{A}) = \{\mathbf{0}\}$? Demonstre ou exiba um contraexemplo $2 \times 2$.'
          - title: '(c)'
            text: 'Troque o corpo $\mathbb{R}$ por $\mathbb{C}$ mantendo a transposta simples $\mathbf{A}^\top$ (sem conjugação complexa) e a forma bilinear $\mathbf{w}^\top\mathbf{x}$. A igualdade $\operatorname{Im}(\mathbf{A}^\top) \cap \ker(\mathbf{A}) = \{\mathbf{0}\}$ continua válida para toda $\mathbf{A} \in \mathbb{C}^{m \times n}$? Prove ou exiba um contraexemplo mínimo.'
          - title: '(d)'
            text: 'Síntese: identifique qual propriedade exata do produto escalar euclidiano em $\mathbb{R}^n$ foi essencial em **(a)** e quebrou em **(c)**, e indique qual operação sobre matrizes complexas restaura a conclusão.'
    hints:
      - role: orientation
        blocks:
          - type: paragraph
            text: 'Em (a), escreva explicitamente $\mathbf{w} = \mathbf{A}^\top\mathbf{y}$ e $\mathbf{A}\mathbf{x} = \mathbf{0}$ sem impor invertibilidade; em (b), teste matrizes $2 \times 2$ não simétricas de posto $1$.'
      - role: tool
        blocks:
          - type: paragraph
            text: 'A identidade $(\mathbf{A}^\top\mathbf{y})^\top\mathbf{x} = \mathbf{y}^\top(\mathbf{A}\mathbf{x})$ estabelece a ortogonalidade em (a); para passar da ortogonalidade à interseção trivial, avalie o produto de um vetor comum $\mathbf{v}$ consigo mesmo.'
      - role: key_idea
        blocks:
          - type: paragraph
            text: 'Em qual etapa exata a demonstração de (a) utilizou o fato de as entradas serem reais? Em $\mathbb{C}^2$, a igualdade $\mathbf{v}^\top\mathbf{v} = 0$ ainda obriga $\mathbf{v} = \mathbf{0}$?'
    solution:
      strategy: 'Usar a identidade de transposição para provar (a), contrastá-la com o colapso de $\operatorname{Im}(\mathbf{A})$ dentro de $\ker(\mathbf{A})$ em (b), e explorar vetores isotrópicos complexos ($\mathbf{v}^\top\mathbf{v} = 0$ com $\mathbf{v} \ne \mathbf{0}$) em (c) e (d).'
      steps:
        - type: paragraph
          text: '**(a)** Sejam $\mathbf{w} = \mathbf{A}^\top\mathbf{y} \in \operatorname{Im}(\mathbf{A}^\top)$ e $\mathbf{x} \in \ker(\mathbf{A})$ ($\mathbf{A}\mathbf{x} = \mathbf{0}$). Então $\mathbf{w}^\top\mathbf{x} = (\mathbf{A}^\top\mathbf{y})^\top\mathbf{x} = \mathbf{y}^\top(\mathbf{A}\mathbf{x}) = 0$, e para $\mathbf{v}$ comum em $\mathbb{R}^n$, $\sum v_k^2 = 0 \implies \mathbf{v} = \mathbf{0}$.'
        # ... ((b) contraexemplo [[0,1],[0,0]], (c) A = [1, i] em C^{1x2}, (d) definitude positiva e A^*)
      audit_points:
        - 'Em (a), provou tanto $\mathbf{w}^\top\mathbf{x} = 0$ (sem supor invertibilidade) quanto a dedução $\sum v_k^2 = 0 \implies \mathbf{v} = \mathbf{0}$ em $\mathbb{R}^n$.'
        - 'Em (b), exibiu um contraexemplo explícito $2 \times 2$ (como $\begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}$) e mostrou que um vetor não nulo pertence simultaneamente a $\operatorname{Im}(\mathbf{A})$ e a $\ker(\mathbf{A})$.'
        - 'Em (c), construiu uma matriz complexa explícita (como $\begin{bmatrix} 1 & i \end{bmatrix}$) e verificou $\mathbf{v} \in \operatorname{Im}(\mathbf{A}^\top)$ e $\mathbf{A}\mathbf{v} = \mathbf{0}$.'
        - 'Em (d), nomeou a definitude positiva como o elo rompido e apontou a conjugada transposta $\mathbf{A}^*$ como correção.'
      common_pitfall: 'Acreditar que em $\mathbb{R}^{n \times n}$ o domínio e o contradomínio “misturam” $\operatorname{Im}(\mathbf{A})$ e $\operatorname{Im}(\mathbf{A}^\top)$: em geral $\operatorname{Im}(\mathbf{A}) \ne \operatorname{Im}(\mathbf{A}^\top)$. Outro erro frequente em (c) é concluir que $(\mathbf{A}^\top\mathbf{y})^\top\mathbf{x} = \mathbf{y}^\top\mathbf{A}\mathbf{x}$ falha em $\mathbb{C}$; ela continua válida, mas o passo $\mathbf{v}^\top\mathbf{v} = 0 \implies \mathbf{v} = \mathbf{0}$ é o que colapsa.'
      sanity_check: 'Para $\mathbf{v} = [1, i]^\top$ e $\mathbf{A} = [1, i]$, temos $\mathbf{v}^\top\mathbf{v} = 0$, mas $\mathbf{v}^*\mathbf{v} = |1|^2 + |i|^2 = 2 > 0$.'
      insight: 'Esta cadeia antecipa o motivo profundo de a conjugação complexa entrar na definição do produto interno na Parte III: sem ela, vetores não nulos podem ser “ortogonais a si mesmos”, destruindo decomposições diretas ortogonais.'
      verified_by: 'verification/pratica_parte_01_verify.py::verify_ex_06'
```

> **Por que este modelo vence:** (1) variação estrutural *Bianshi* `(a)–(d)` testa a mesma demonstração variando o par de subespaços e o corpo; (2) as 3 dicas (`orientation` → `tool` → `key_idea`) orientam sem jamais entregar a matriz $1\times 2$ ou o veredito; (3) `audit_points` e `common_pitfall` permitem autoauditoria honesta no papel; (4) sem `numeric_check` forçado, pois a questão é conceitual/demonstrativa.
