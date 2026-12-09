# SPEC — Transformers e Modelos de Linguagem (`transformers-llms`)

- **Slug / Volume:** `transformers-llms` / `"02"`
- **Título / Subtítulo:** `Transformers e Modelos de Linguagem` — `Arquitetura, Treinamento em Escala, Pós-Treinamento e Sistemas de Inferência`
- **Descrição (Estante):** `Da tokenização BPE e autoatenção escalada ao pré-treinamento distribuído, alinhamento por preferências, raciocínio verificável e inferência em produção: um tratado completo com derivações matemáticas, laboratórios interativos e implementação verificada em PyTorch e NumPy.`
- **Domínio / Coletânea:** `Inteligência Artificial` / `inteligencia-artificial` *(ordem `1`)*
- **Tags:** `["transformers", "llm", "modelos de linguagem", "autoatenção", "pré-treinamento", "alinhamento", "inferência", "inteligência artificial"]`
- **Perfil (`profile`):** `academico`
  - **Justificativa obrigatória de `profile`:** O perfil `academico` é o único capaz de unir derivações matemáticas completas (variância da atenção escalada, invariância relativa do RoPE, contabilidade exata de FLOPs $6ND$ e memória $16\Psi$, *online softmax* do FlashAttention, solução fechada do DPO, vantagem em grupo do GRPO e equivalência distribucional da decodificação especulativa) com implementação limpa do zero em PyTorch e NumPy. O perfil `introdutorio` omitiria as provas de invariância, estabilidade numérica e física de memória que explicam *por que* LLMs modernos têm essa arquitetura, enquanto `pratico` reduziria o tema a receitas de bibliotecas de alto nível sem domínio dos mecanismos internos.
- **Modo Epistêmico (`epistemic_mode`):** `construtivo`
  - **Justificativa do modo:** O rigor central deste volume combina derivação matemática precisa com construção verificável de mecanismos reais: cada componente da arquitetura, do treinamento, do pós-treinamento e da inferência é derivado analiticamente, inspecionado em *shapes* e complexidade, implementado de forma modular (`codewalk` enxuto e executável em Python/PyTorch/NumPy) e testado numericamente em `verification/`.
- **Overrides por capítulo *(livros híbridos)*:** `Nenhum` *(todo o volume mantém consistência `academico`/`construtivo`, articulando prova/derivação, análise de sistemas e verificação executável em todos os capítulos).*
- **Idioma / Status / Versão / Aprovação:** `pt-BR` / `publicado` / `"1.0"` / `2026-12-08` *(aprovado nas 3 camadas: Hard Gate 100%, Banca Tripla 0 bloqueantes, BARS [4, 4, 4, 3])*

---

## 1. Público-Alvo, Pré-Requisitos e Promessa

- **Leitor real:** Estudante de graduação avançada, pós-graduação, pesquisador ou engenheiro de *machine learning* que deseja dominar Transformers e Grandes Modelos de Linguagem (*Large Language Models*, LLMs) de ponta a ponta — da matemática da atenção e do *backpropagation* em escala até o alinhamento por reforço e os gargalos físicos de memória em produção — sem depender de abstrações opacas.
- **Pré-requisitos (`prerequisites` — únicas coisas pressupostas; todo o resto deve ser ensinado antes de usar):**
  - Álgebra linear de graduação (vetores, multiplicação matricial, norma euclidiana, produto interno, posto e decomposições básicas — como coberto no volume `algebra-linear`).
  - Cálculo diferencial multivariável (gradientes, regra da cadeia e Jacobianos) e probabilidade básica (variáveis aleatórias, esperança, variância, probabilidade condicional e distribuição categórica).
  - Programação intermediária em Python e familiaridade básica com redes neurais *feed-forward*, gradiente descendente estocástico e retropropagação (*backpropagation*).
- **Promessa central (ao concluir, o leitor será capaz de):**
  1. Derivar matematicamente e implementar do zero em PyTorch um Transformer *decoder-only* moderno completo (tokenizador BPE, *embeddings*, Pré-RMSNorm, GQA com RoPE, SwiGLU, *KV cache* e amostragem), incluindo a extensão esparsa via Mistura de Especialistas (MoE).
  2. Dimensionar e diagnosticar o pré-treinamento em escala: calcular exatamente FLOPs ($6ND$), memória de estados do otimizador ($16\Psi$), leis de escala (Kaplan vs. Chinchilla), precisão mista (BF16/FP8), *tiling* do FlashAttention e estratégias de paralelismo distribuído (DDP, ZeRO/FSDP, Tensor, Pipeline e Contexto).
  3. Projetar e analisar criticamente o pós-treinamento (SFT, LoRA/QLoRA, RLHF com PPO, DPO e RLVR/GRPO com computação em tempo de teste), sistemas de inferência (*continuous batching*, PagedAttention, decodificação especulativa e quantização INT8/INT4) e protocolos de avaliação, alucinação e interpretabilidade mecanicista.

---

## 2. Escopo, Fio Condutor e Voz Editorial

- **O que ENTRA em profundidade:**
  - Modelagem de linguagem autorregressiva, entropia de Shannon, divergência KL, perda de entropia cruzada, perplexidade e *bits-per-byte* (BPB).
  - Tokenização subpalavra: *Byte Pair Encoding* (BPE e *byte-level* BPE), WordPiece e Unigram LM, fertilidade multilíngue (português vs. inglês) e orçamento de vocabulário.
  - *Embeddings*, *unembedding* com amarração de pesos (*weight tying*) e arquitetura do fluxo residual (*residual stream*) em contraste com o gargalo sequencial de RNNs/LSTMs.
  - Autoatenção por produto escalar escalado, máscara causal, *Multi-Head Attention* (MHA), *Multi-Query Attention* (MQA) e *Grouped-Query Attention* (GQA).
  - Codificação posicional: sinusoidal absoluta, ALiBi e derivação completa de *Rotary Position Embedding* (RoPE) e extensão de contexto (NTK-aware / YaRN).
  - Normalização (LayerNorm vs. RMSNorm, Pré-Norm vs. Pós-Norm), FFN com GELU e SwiGLU, e *Sparse Mixture-of-Experts* (MoE) com roteamento *top-$k$* e perda de balanceamento.
  - Otimização de Transformers: inicialização residual, AdamW, agendas (*warmup* + cosseno / WSD), *gradient clipping*, estabilidade (*loss spikes*, *z-loss*) e $\mu$P.
  - Contabilidade de computação e memória ($C \approx 6ND$, $16\Psi$), leis de escala Kaplan e Chinchilla, *overtraining* consciente de inferência.
  - Precisão mista (FP32, FP16, BF16, FP8), hierarquia HBM/SRAM, modelo *roofline*, *online softmax* e FlashAttention.
  - Paralelismo distribuído: comunicação coletiva, DDP, ZeRO-1/2/3 (FSDP), Tensor Parallelism (Megatron-LM), Pipeline Parallelism (1F1B), Context Parallelism e *activation checkpointing*.
  - Pós-treinamento: SFT com máscara de resposta, LoRA e QLoRA; RLHF com modelo Bradley–Terry, penalidade KL e PPO; derivação fechada do DPO e variantes *offline*; raciocínio por *Chain-of-Thought*, RLVR/GRPO sem rede crítica e escalonamento em tempo de teste.
  - Inferência e *serving*: amostragem (temperatura, *top-$k$*, *top-$p$*, *min-$p$*), física do *KV cache* (*prefill* vs. *decode*, TTFT/TPOT), *continuous batching*, PagedAttention, decodificação especulativa com prova de distribuição exata e quantização pós-treinamento (LLM.int8(), GPTQ, AWQ, SmoothQuant).
  - Avaliação (contaminação, calibração, vieses de juízes automáticos), anatomia da alucinação, noções conceituais de RAG e segurança, e fundamentos de interpretabilidade mecanicista (superposição, cabeças de indução, *logit lens* e SAEs).
- **O que FICA FORA *(base objetiva para eventuais waivers na Banca — reservado para volumes de continuação)*:**
  - **Modelos multimodais visão-linguagem (ViT, CLIP, VLMs), difusão de imagens/vídeo e áudio** (reservados para o volume futuro *Modelos Multimodais e Visão-Linguagem*).
  - **Arquiteturas de espaços de estados lineares e híbridas em detalhe completo (Mamba, RWKV, Hyena)** (mencionadas apenas como horizonte comparativo no contexto de complexidade $O(T^2)$; tratamento completo fora deste volume).
  - **Programação de *kernels* CUDA/Triton em baixo nível** (o livro deriva o algoritmo de *tiling* e a física HBM/SRAM do FlashAttention e implementa sua equivalência exata em PyTorch/NumPy, sem exigir compilação de *kernels* CUDA/C++).
  - **Engenharia de produtos com agentes, *frameworks* de orquestração (LangGraph, bancos vetoriais específicos) e pipelines completos de RAG em produção** (RAG aparece apenas conceitualmente no `cap19` como contraste à memória paramétrica).
  - **Direito autoral, regulação política e sociologia da IA** (fora do escopo técnico-científico deste volume).
- **Fio condutor (*running example* / arco narrativo):** **O Micro-LLM *Lumen-LM* (dupla escala: didática e produção).** Do `cap00` ao `cap19`, projetamos, construímos, treinamos, alinhamos e servimos o *Lumen-LM* — um modelo autorregressivo *decoder-only* especificado em duas configurações irmãs: **Lumen-Nano** ($L=4, d=128, h=4, n_{\text{kv}}=2, |V|=512$, executável em milissegundos em CPU no PyTorch/NumPy para verificação de cada módulo) e **Lumen-7B / Lumen-70B** (arquitetura realista estilo LLaMA/Mistral para toda a contabilidade de FLOPs, memória de treino $16\Psi$, comunicação distribuída, *KV cache*, PagedAttention e quantização). Assim, cada equação abstrata é imediatamente ancorada tanto em código executável quanto em números reais de engenharia.
- **Voz editorial:** 1.ª pessoa do plural inclusiva na condução teórica e construtiva (*“derivamos”*, *“inspecionemos os shapes”*, *“vamos verificar”*); imperativo direto e objetivo nos *checkpoints*, laboratórios e problemas *Paper-First*; rigor matemático aliado à clareza de engenharia de sistemas. Zero *hype*, zero antropomorfização ingênua e zero bordões mecânicos.
- **Analogias aprovadas:**
  - **Fluxo residual (*residual stream*) como barramento compartilhado de memória onde camadas leem e escrevem aditivamente:** ajuda a entender por que cada cabeça de atenção e cada FFN opera em subespaços e por que gradientes fluem sem atenuação. *Limite explícito:* o barramento não tem endereços discretos fixos; subespaços se sobrepõem e interagem via projeções lineares e não linearidades.
  - **Autoatenção como dicionário suave e diferenciável (*soft lookup*):** consultas ($Q$) medem compatibilidade com chaves ($K$) para ponderar valores ($V$). *Limite explícito:* em um dicionário clássico, a busca retorna um único valor exato; na atenção, há mistura convexa contínua e $Q, K, V$ são projeções aprendidas no mesmo espaço latente.
  - **PagedAttention como memória virtual paginada de sistemas operacionais:** separa o espaço lógico contíguo da sequência dos blocos físicos de *KV cache* na HBM. *Limite explícito:* não há disco rígido lento por padrão na rota crítica — a paginação resolve fragmentação e compartilhamento de prefixo dentro da própria GPU (com *swapping* apenas sob preempção).
- **Analogias proibidas / armadilhas conceituais:**
  - **Proibido antropomorfizar LLMs dizendo que o modelo “entende como um cérebro”, “pensa conscientemente” ou “decide mentir”:** descrever mecanismos em termos de distribuições condicionais, representações latentes, objetivos de treinamento e calibração estatística.
  - **Proibido afirmar que “o Transformer elimina toda dependência sequencial”:** o pré-treinamento e o *prefill* são paralelos em $T$, mas a geração autorregressiva (*decode*) permanece inerentemente sequencial token a token.
  - **Proibido confundir FLOPs teóricos com velocidade real em GPU:** na fase de *decode* com lote pequeno, o gargalo é a largura de banda de memória HBM (*memory-bandwidth-bound*), não o pico de TFLOP/s dos *Tensor Cores*.
  - **Proibido afirmar que “atenção tem complexidade $O(T^2)$ em memória com FlashAttention”:** o *tempo* de cálculo da atenção exata permanece $O(T^2 d)$, mas a *memória* extra de HBM no FlashAttention cai para $O(T)$.
  - **Proibido tratar DPO como “sem modelo de recompensa” no sentido matemático absoluto:** DPO elimina o treinamento explícito de uma rede de recompensa separada, mas otimiza uma recompensa *implícita* $r(x,y) = \beta \log \frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta \log Z(x)$.

---

## 3. Identidade Visual na Estante (`book.yaml` + Capa)

| Token | Hex | Regra WCAG AA | Contraste verificado |
|---|---|---|---|
| `cover_bg` | `#132238` | Fundo da capa 3D (azul-marinho editorial profundo) | — |
| `cover_ink` | `#eef2f7` | $\ge 4{,}5:1$ sobre `cover_bg` | `14,22:1` |
| `cover_accent` | `#96c2f7` | $\ge 4{,}5:1$ sobre `cover_bg` | `8,65:1` |
| `accent_light` | `#1b365d` | $\ge 4{,}5:1$ sobre `#f8f7f3` (Claro) e `#f2e7d3` (Sépia) | `11,31:1` / `9,90:1` |
| `accent_dark` | `#8eb7f2` | $\ge 4{,}5:1$ sobre `#161717` e `#1f2120` (Escuro) | `8,73:1` / `7,87:1` |

- **Capa:** `cover_image: "assets/cover.jpg"` *(3:4 full-bleed via `image-generator`, **sem texto embutido**, terço superior e faixa inferior mais escuros e limpos para a tipografia HTML)* e `cover_svg: "assets/cover.svg"` *(fallback geométrico minimalista)*.
- **Conceito visual da capa:** Composição geométrica editorial minimalista evocando uma matriz triangular causal de autoatenção e arcos harmônicos rotacionais (RoPE) em azul-noite profundo, cobalto luminoso e marfim prateado, inspirada nas edições acadêmicas clássicas da *MIT Press* e *Cambridge University Press*.

---

## 4. Arquitetura em Partes, Capítulos Atômicos e DAG

> **Regra anti-inversão:** nenhum capítulo pode depender de conceito de capítulo posterior. Prefixo obrigatório de IDs por capítulo: `capXX-...`. Nenhum documento usa o ID reservado `problemas`.

### Parte I (`parte-1`) — Linguagem, Tokenização e Fundamentos Neurais

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap00` | O Mapa dos Transformers e Modelos de Linguagem | 8 min | `—` | `—` | — | Visão panorâmica das 5 Partes, ciclo de vida de um LLM, apresentação do *Lumen-LM* (Nano e 7B/70B) e 2 perguntas `guiding`. |
| `cap01` | Modelagem de Linguagem Autorregressiva, Entropia e Perplexidade | 12 min | `—` | `—` | `cap00` | Regra da cadeia $P(x_{1:T})$, entropia de Shannon, divergência KL, entropia cruzada, perplexidade ($\exp\mathcal{L}$), *bits-per-byte* e limites de $n$-gramas. |
| `cap02` | Tokenização Subpalavra: BPE, WordPiece e Unigram | 12 min | `—` | `—` | `cap01` | Algoritmo BPE e *byte-level* BPE do zero, comparação com WordPiece e Unigram, pré-tokenização, fertilidade PT-BR vs. EN e custo de vocabulário $|V|$. |
| `cap03` | *Embeddings*, Fluxo Residual e o Salto das Arquiteturas Sequenciais | 12 min | `—` | `—` | `cap01`, `cap02` | Matrizes $W_E$ e $W_U$, *weight tying*, geometria vetorial, gargalo de compressão $O(T)$ em RNNs/LSTMs vs. caminho de gradiente $O(1)$ e fluxo residual aditivo. |

### Parte II (`parte-2`) — A Arquitetura Transformer Moderna

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap04` | Atenção por Produto Escalar Escalado e Máscara Causal | 13 min | `—` | `—` | `cap03` | Projeções $Q, K, V$, prova da variância $\operatorname{Var}(\mathbf{q}^T\mathbf{k}) = d_k$ justificando $1/\sqrt{d_k}$, *softmax* estável, máscara causal e implementação executável. |
| `cap05` | Atenção Multicabeças, MQA e GQA | 12 min | `—` | `—` | `cap04` | Decomposição em $h$ cabeças de baixo posto com projeção $W_O$; comparação estrutural e contabilidade exata de parâmetros e estado $K,V$ entre MHA, MQA e GQA. |
| `cap06` | Codificação Posicional: Sinusoidal, ALiBi e RoPE | 13 min | `—` | `—` | `cap04`, `cap05` | Equivariância a permutações da atenção pura, codificação sinusoidal, ALiBi, derivação completa do RoPE (invariância a $m-n$ via rotações 2D) e escalonamento de contexto (YaRN/NTK). |
| `cap07` | O Bloco Transformer Completo: RMSNorm, SwiGLU e Mistura de Especialistas (MoE) | 13 min | `—` | `—` | `cap05`, `cap06` | LayerNorm vs. RMSNorm, Pré-Norm vs. Pós-Norm, FFN SwiGLU ($d_{\text{ff}} \approx \frac{8}{3}d$), montagem executável completa do *Lumen-Nano* e camadas esparsas MoE (*top-$k$* + perda auxiliar). |

### Parte III (`parte-3`) — Pré-Treinamento, Escala e Engenharia de Hardware

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap08` | Otimização de Transformers: AdamW, Aquecimento e Estabilidade | 13 min | `—` | `—` | `cap07` | Inicialização residual ($1/\sqrt{2L}$), AdamW (decaimento desacoplado vs. $L_2$), agendas *warmup*+cosseno/WSD, *gradient clipping*, *loss spikes*, *z-loss* e transferência de hiperparâmetros via $\mu$P. |
| `cap09` | Contabilidade de FLOPs, Memória e Leis de Escala (Kaplan & Chinchilla) | 13 min | `—` | `—` | `cap07`, `cap08` | Derivação de $C \approx 6ND$ e decomposição por camada, orçamento de memória $16\Psi$ em treino misto, leis de potência Kaplan vs. Chinchilla ($D \approx 20N$) e *overtraining* para inferência. |
| `cap10` | Aritmética de Precisão Mista e FlashAttention | 13 min | `—` | `—` | `cap04`, `cap08`, `cap09` | FP32, FP16, BF16 e FP8, hierarquia GPU (HBM vs. SRAM), modelo *roofline*, derivação do *online softmax* seguro e algoritmo de *tiling* do FlashAttention com equivalência exata verificada. |
| `cap11` | Treinamento Distribuído: Paralelismo de Dados, Tensor, Pipeline e Contexto | 13 min | `—` | `—` | `cap09`, `cap10` | Coletivos (*All-Reduce*, *All-Gather*, *Reduce-Scatter*), DDP e ZeRO-1/2/3 (FSDP), Megatron Tensor Parallelism, Pipeline 1F1B (fração de bolha), Context Parallelism e *activation checkpointing*. |

### Parte IV (`parte-4`) — Pós-Treinamento, Alinhamento e Raciocínio

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap12` | Ajuste Fino Supervisionado (SFT), Dados de Instrução e LoRA | 12 min | `—` | `—` | `cap07`, `cap08` | Transição de completador para assistente, *chat templates*, máscara de perda somente na resposta, curadoria de dados e adaptação de baixo posto com LoRA ($W + \frac{\alpha}{r}BA$) e QLoRA. |
| `cap13` | Aprendizado por Reforço com Feedback Humano (RLHF) e PPO | 13 min | `—` | `—` | `cap12` | Modelo de preferências Bradley–Terry para $r_\phi(x,y)$, objetivo RL regularizado por $\beta D_{\text{KL}}(\pi\|\pi_{\text{ref}})$, GAE, objetivo recortado PPO e diagnóstico de *reward hacking* (Lei de Goodhart). |
| `cap14` | Otimização Direta de Preferências (DPO) e Alinhamento *Offline* | 13 min | `—` | `—` | `cap13` | Derivação fechada de $\pi^*(y\mid x)$ no problema KL-regularizado, recompensa implícita, função de perda e gradiente do DPO, verificação executável, limites *offline* vs. *online* e variantes (IPO, SimPO). |
| `cap15` | Raciocínio, RL com Recompensas Verificáveis (RLVR/GRPO) e Computação em Tempo de Teste | 13 min | `—` | `—` | `cap13`, `cap14` | *Chain-of-Thought* como computação serial extra, RLVR em matemática e código, derivação do GRPO sem rede crítica (vantagem normalizada em grupo) e escalonamento em tempo de teste (PRM/ORM, *best-of-$N$*, busca). |

### Parte V (`parte-5`) — Inferência, Sistemas de *Serving*, Avaliação e Limites

| ID | Capítulo | Tempo Est. | `profile_override` | `epistemic_mode_override` | Depende de | Ideia Central |
|---|---|---:|---|---|---|---|
| `cap16` | Decodificação, Amostragem e a Física do *KV Cache* | 13 min | `—` | `—` | `cap05`, `cap10` | *Greedy*, *beam search*, temperatura, *top-$k$*, *top-$p$* e *min-$p$*; contraste *prefill* (*compute-bound*) vs. *decode* (*memory-bandwidth-bound*), fórmula do *KV cache* e métricas TTFT/TPOT. |
| `cap17` | Sistemas de *Serving*: *Continuous Batching*, PagedAttention e Decodificação Especulativa | 13 min | `—` | `—` | `cap16` | Fragmentação de *KV cache*, paginação em blocos do PagedAttention e *prefix caching*, *continuous batching* + *chunked prefill*, e prova de equivalência distribucional exata da decodificação especulativa. |
| `cap18` | Quantização Pós-Treinamento e Compressão de Modelos | 12 min | `—` | `—` | `cap10`, `cap16` | Quantização afim/simétrica (INT8, INT4, NF4), granularidade por tensor/canal/grupo, canais *outliers* (LLM.int8()), GPTQ, AWQ, SmoothQuant e quantização do *KV cache*. |
| `cap19` | Avaliação, Alucinação, Segurança e Interpretabilidade Mecanicista | 13 min | `—` | `—` | `cap01`, `cap12`, `cap15`, `cap16` | *Benchmarks*, contaminação, calibração (ECE) e *LLM-as-a-Judge*; anatomia da alucinação e memória paramétrica vs. RAG; segurança e injeção de *prompt*; superposição, cabeças de indução, *logit lens* e SAEs. |

### Apêndices (`appendices[]`)

| ID | Rótulo | Título | Conteúdo |
|---|---|---|---|
| `apendice-a` | Apêndice A | Notação, *Shapes* e Formulário de Contabilidade | Tabela unificada de símbolos, convenções de tensores `(B, T, d)` e formulário fechado de parâmetros, FLOPs ($6ND$), memória de treino ($16\Psi$), *KV cache* e *roofline*. |
| `apendice-b` | Apêndice B | Arquitetura Completa do *Lumen-LM* (Guia Modular) | Mapa integrador de todos os módulos do *Lumen-Nano* construídos ao longo do livro (BPE, RoPE, GQA, RMSNorm, SwiGLU, *KV cache*, loop de treino e amostragem) e tabela de escalonamento para *Lumen-7B* e *Lumen-70B*. |
| `apendice-c` | Apêndice C | Glossário Operacional e Bibliografia Comentada | Definições curtas de termos-chave e siglas expandidas, bloco `references` (`include_all: true`) e roteiro de continuações para sistemas multimodais (VLMs) e agentes. |

### Mapa de Cadernos de Problemas (`practice/` e `problem_sets`)

> Padrão *Paper-First*: listas autocontidas com `hints` progressivas (sem *bottom-out spoilers*), `audit_points`, `common_pitfall`, `numeric_check` verificado por script espelho Python e proibição estrita de vazamento fora de `covers_chapters`. Nenhum documento usa o ID reservado `problemas`.

| Parte / Escopo | ID da Lista (`practice/*.yaml`) | Vínculo (`book.yaml`) | Capítulos (`covers_chapters`) | Arquétipos prioritários (`construtivo`) | Meta & `difficulty` (1–5) | Script espelho (`verification/`) |
|---|---|---|---|---|---|---|
| Parte I | `pratica-parte-01` | `parts[0].practice` | `cap01`–`cap03` | `apply`, `variation_chain`, `claim_eval`, `construct` | 14 (`1–5`) | `pratica_parte_01_verify.py` |
| Parte II | `pratica-parte-02` | `parts[1].practice` | `cap04`–`cap07` | `apply`, `construct`, `variation_chain`, `claim_eval`, `critique` | 14 (`1–5`) | `pratica_parte_02_verify.py` |
| Parte III | `pratica-parte-03` | `parts[2].practice` | `cap08`–`cap11` | `apply`, `variation_chain`, `claim_eval`, `critique`, `synthesis` | 14 (`1–5`) | `pratica_parte_03_verify.py` |
| Parte IV | `pratica-parte-04` | `parts[3].practice` | `cap12`–`cap15` | `apply`, `claim_eval`, `construct`, `critique`, `synthesis` | 14 (`1–5`) | `pratica_parte_04_verify.py` |
| Parte V | `pratica-parte-05` | `parts[4].practice` | `cap16`–`cap19` | `apply`, `variation_chain`, `claim_eval`, `critique`, `synthesis` | 14 (`1–5`) | `pratica_parte_05_verify.py` |
| Exame Integrador | `exame-integrador` | `problem_sets[0]` | `cap01`–`cap19` | `synthesis`, `claim_eval`, `critique`, `construct` | 16 (`2–5`) | `exame_integrador_verify.py` |

---

## 5. Convenções Terminológicas, Notação e Verificação

- **Termos estrangeiros:** em *itálico* quando mantidos sem tradução única (*embedding*, *token*, *logit*, *softmax*, *prefill*, *decode*, *KV cache*, *tiling*, *roofline*, *warmup*, *weight tying*, *reward hacking*, *batching*, *prompt*, *outlier*); usar português consagrado onde já consolidado (“autoatenção”, “retropropagação”, “ponto flutuante”, “ajuste fino supervisionado”, “quantização”, “perplexidade”, “entropia cruzada”, “amostragem por núcleo”).
- **Siglas (expansão obrigatória na 1.ª ocorrência do livro):**
  - **LLM** — *Large Language Model* (Grande Modelo de Linguagem)
  - **PPL** — *Perplexity* (Perplexidade) e **BPB** — *Bits-per-Byte* (bits por byte)
  - **BPE** — *Byte Pair Encoding* (codificação por pares de bytes)
  - **RNN / LSTM** — *Recurrent Neural Network* / *Long Short-Term Memory*
  - **MHA / MQA / GQA** — *Multi-Head* / *Multi-Query* / *Grouped-Query Attention*
  - **RoPE** — *Rotary Position Embedding* (codificação posicional rotatória)
  - **ALiBi** — *Attention with Linear Biases*
  - **RMSNorm** — *Root Mean Square Layer Normalization*
  - **FFN / SwiGLU** — *Feed-Forward Network* / *Swish-Gated Linear Unit*
  - **MoE** — *Mixture of Experts* (Mistura de Especialistas)
  - **FLOP / TFLOP/s** — *Floating-Point Operation* / tera-FLOPs por segundo
  - **HBM / SRAM** — *High Bandwidth Memory* / *Static Random-Access Memory*
  - **FP32 / FP16 / BF16 / FP8 / INT8 / INT4 / NF4** — formatos de representação numérica em ponto flutuante e inteiro
  - **DDP / ZeRO / FSDP / TP / PP / CP** — estratégias de paralelismo distribuído
  - **SFT / LoRA / QLoRA** — *Supervised Fine-Tuning* / *Low-Rank Adaptation* / *Quantized LoRA*
  - **RLHF / PPO / GAE / DPO / RLVR / GRPO** — algoritmos de pós-treinamento e alinhamento
  - **CoT / PRM / ORM** — *Chain-of-Thought* / *Process Reward Model* / *Outcome Reward Model*
  - **TTFT / TPOT** — *Time to First Token* / *Time Per Output Token*
  - **GPTQ / AWQ / PTQ** — métodos de quantização pós-treinamento
  - **RAG / ECE / SAE** — *Retrieval-Augmented Generation* / *Expected Calibration Error* / *Sparse Autoencoder*
- **Unidades, decimais e formatação:** português brasileiro sob Novo Acordo Ortográfico (VOLP), aspas tipográficas `“...”`, vírgula decimal na prosa (`4,5`) e `$4{,}5$` no KaTeX; acentos em fórmulas somente dentro de `\text{...}`. Unidades de memória em bytes (`B`, `KiB`/`KB`, `MiB`/`MB`, `GiB`/`GB`, explicitando base binária $1024$ vs. decimal $10^3$ sempre que relevante).
- **Tabela de termos/símbolos globais:**

| Termo / Símbolo | Significado congelado | Escopo |
|---|---|---|
| $V, \|V\|$ | Vocabulário de tokens e sua cardinalidade | Global |
| $B, T, L$ | Tamanho do lote (*batch*), comprimento da sequência e número de camadas (blocos Transformer) | Global |
| $d$ (ou $d_{\text{model}}$) | Dimensão oculta do fluxo residual (*residual stream*) | Global |
| $h$ (ou $n_h$), $n_{\text{kv}}, d_k$ | Número de cabeças de consulta, número de cabeças $K/V$ (em GQA) e dimensão por cabeça ($d_k = d/h$) | Global |
| $d_{\text{ff}}$ | Dimensão intermediária da subcamada FFN / SwiGLU | Global |
| $X \in \mathbb{R}^{T \times d}$ | Matriz de representações de uma sequência (em lote: tensor `(B, T, d)`) | Global |
| $Q, K, V$ | Matrizes de consultas (*queries*), chaves (*keys*) e valores (*values*) | Global |
| $W_E \in \mathbb{R}^{\|V\| \times d}, W_U \in \mathbb{R}^{d \times \|V\|}$ | Matrizes de *embedding* de entrada e *unembedding* de saída | Global |
| $N$ (ou $\Psi$), $D, C$ | Número de parâmetros não-*embedding* (ou totais, explicitado), total de tokens de treinamento e computação em FLOPs | `cap09`–`cap19` |
| $H(P), H(P, Q), D_{\text{KL}}(P \| Q)$ | Entropia, entropia cruzada e divergência de Kullback–Leibler (em nats por padrão; bits quando explicitado com $\log_2$) | Global |
| $\pi_\theta(y \mid x), \pi_{\text{ref}}(y \mid x), \beta$ | Política treinável, política de referência congelada e coeficiente de penalidade KL | `cap13`–`cap15` |
| $b$ | Bytes por elemento numérico (ex.: $b=2$ para BF16/FP16, $b=1$ para FP8/INT8, $b=0{,}5$ para INT4) | `cap09`–`cap18` |

- **Bloco STEM & Código:**
  - **Notação/shapes:** convenção *batch-first* `(B, T, d)` para sequências, `(B, h, T, d_k)` para cabeças de atenção e `(B, T, |V|)` para *logits*; multiplicação matricial com vetores linha nas ativações ($Q = X W_Q$, com $X \in \mathbb{R}^{T \times d}$ e $W_Q \in \mathbb{R}^{d \times d_k}$), seguindo o padrão universal de PyTorch e literatura de Transformers.
  - **Linguagem de `codewalk`:** Python `3.9+` com `torch` (`2.8.0` em CPU), `numpy` (`2.0.2`) e `scipy` (`1.13.1`); cada `codewalk` em modo `construtivo` permanece enxuto ($\le 85$ linhas) e executável de forma autônoma (`from __future__ import annotations` quando necessário).
  - ***Runner* em `books/transformers-llms/verification/`:** `python` *(Python `3.9.6` com `torch 2.8.0`, `numpy 2.0.2`, `scipy 1.13.1`, validando 100% dos exemplos numéricos, tabelas, gráficos sintéticos, `numeric_check` via `ESTANTE_NUMERIC_CHECKS_JSON` e blocos `codewalk` com `executable: true`)*.

---

## 6. Contratos Congelados de Mídia Viva, Editorial e Dados

> **Honestidade visual inviolável:** nenhum ativo `photo`, `archival` ou `map` será gerado por IA. Toda a mídia visual deste volume é original e técnico-científica: diagramas SVG semânticos, laboratórios React interativos, animações Manim (sem LaTeX, Pango + Unicode) e gráficos verificados computacionalmente, além da capa editorial 3:4 (`assets/cover.jpg` + `assets/cover.svg`).

### 6.1 Diagramas (`diagram`)

| ID | Cap. | Bloco / `engine` | `kind` | `src` | Origem & Licença | Objetivo visual & `alt` |
|---|---|---|---|---|---|---|
| `cap00-diag-mapa` | `cap00` | `diagram` (`svg_asset`) | — | `assets/diagrams/mapa-jornada.svg` | Original (Estante) | Mapa das 5 Partes conectando ciclo de vida de um LLM e a dupla escala do *Lumen-LM* (Nano e 7B/70B). |
| `cap03-diag-fluxo-residual` | `cap03` | `diagram` (`svg_asset`) | — | `assets/diagrams/fluxo-residual-stream.svg` | Original (Estante) | Comparação entre gargalo sequencial $O(T)$ de uma RNN e o fluxo residual aditivo $x_{l+1} = x_l + \text{Attn} + \text{FFN}$. |
| `cap05-diag-mha-gqa-mqa` | `cap05` | `diagram` (`svg_asset`) | — | `assets/diagrams/mha-gqa-mqa.svg` | Original (Estante) | Esquema lado a lado de MHA ($h=n_{\text{kv}}$), GQA ($1 < n_{\text{kv}} < h$) e MQA ($n_{\text{kv}}=1$) com fator de compressão do estado $K,V$. |
| `cap07-diag-bloco-transformer` | `cap07` | `diagram` (`svg_asset`) | — | `assets/diagrams/bloco-transformer-moderno.svg` | Original (Estante) | Anatomia do bloco Pré-RMSNorm + GQA/RoPE + SwiGLU e substituição da FFN densa por roteador *top-$k$* MoE. |
| `cap10-diag-flash-tiling` | `cap10` | `diagram` (`svg_asset`) | — | `assets/diagrams/flashattention-tiling.svg` | Original (Estante) | Hierarquia HBM vs. SRAM on-chip e particionamento em blocos $(B_r, B_c)$ do FlashAttention evitando a matriz $T \times T$ em HBM. |
| `cap11-diag-paralelismo-3d` | `cap11` | `diagram` (`svg_asset`) | — | `assets/diagrams/paralelismo-3d-megatron.svg` | Original (Estante) | Grade 3D de GPUs combinando Tensor Parallelism intra-nó, Pipeline 1F1B entre estágios e Data/ZeRO Parallelism entre réplicas. |
| `cap13-diag-pipeline-pos-treino` | `cap13` | `diagram` (`svg_asset`) | — | `assets/diagrams/pipeline-pos-treinamento.svg` | Original (Estante) | Fluxograma comparativo de pós-treinamento: Modelo Base → SFT → RLHF (RM+PPO) vs. DPO *offline* vs. RLVR/GRPO com verificador. |
| `cap17-diag-paged-attention` | `cap17` | `diagram` (`svg_asset`) | — | `assets/diagrams/paged-attention-blocos.svg` | Original (Estante) | Mapeamento de páginas lógicas de *KV cache* para blocos físicos não contíguos na HBM, com compartilhamento de prefixo (*copy-on-write*). |

### 6.2 Laboratórios (`interactive_lab`), Animações (`animation`) e Gráficos (`chart`)

| ID | Cap. | Bloco | `widget` / `engine` / `kind` | Contrato de `props` / `steps[].time_s` / `y_scale` | `predict_prompt` / Fonte / `fallback_summary` |
|---|---|---|---|---|---|
| `cap02-lab-bpe` | `cap02` | `interactive_lab` | `bpe-tokenizer-lab` | `{ preset?: 'pt-br' \| 'en-tech' \| 'codigo-py', maxMerges?: number }` | `predict_prompt` sobre quais pares fundem primeiro e por que palavras em português fragmentam em mais tokens que em inglês; `fallback_summary` com contagem de fusões e fertilidade. |
| `cap04-anim-atencao-causal` | `cap04` | `animation` | `manim_video` (`assets/animations/atencao-causal.{mp4,webm}` + `-poster.png`) | `steps` com `time_s` crescentes (confirmados no *Wave Rollup* 2) | Sequência animada $QK^T/\sqrt{d_k}$ → máscara causal $-\infty$ → *softmax* por linha → combinação convexa de $V$. |
| `cap04-lab-attention` | `cap04` | `interactive_lab` | `attention-matrix-lab` | `{ scaleMode?: 'scaled' \| 'unscaled', causal?: boolean, temperature?: number, preset?: 'concordancia' \| 'copia-anterior' \| 'uniforme' }` | `predict_prompt` sobre o colapso de entropia sem divisão por $\sqrt{d_k}$ e o efeito da máscara causal na linha do 1.º token; `fallback_summary` com pesos numéricos. |
| `cap04-chart-variancia-dk` | `cap04` | `chart` | `line` (`y_scale: linear`) | Entropia do *softmax* e magnitude média do gradiente sem vs. com fator $1/\sqrt{d_k}$ para $d_k \in [8, 512]$ | Dados sintéticos verificados por `verification/cap04_verify.py`. |
| `cap06-anim-rope-relativo` | `cap06` | `animation` | `manim_video` (`assets/animations/rope-rotacao-relativa.{mp4,webm}` + `-poster.png`) | `steps` com `time_s` crescentes (confirmados no *Wave Rollup* 2) | Rotação simultânea de $\mathbf{q}_m$ e $\mathbf{k}_n$ nos planos complexos demonstrando invariância do produto escalar a deslocamentos absolutos. |
| `cap06-lab-rope` | `cap06` | `interactive_lab` | `rope-rotation-lab` | `{ posQ?: number, posK?: number, baseTheta?: number, shiftAll?: number, preset?: 'vizinhos' \| 'longa-distancia' \| 'base-alta' }` | `predict_prompt` sobre o que ocorre com $\langle R_m\mathbf{q}, R_n\mathbf{k}\rangle$ ao somar $+\Delta$ em ambas as posições e ao elevar a base $\theta$ para contextos longos. |
| `cap09-lab-scaling` | `cap09` | `interactive_lab` | `scaling-budget-lab` | `{ computeLog10?: number, ratioDperN?: number, precision?: 'bf16' \| 'fp8', preset?: 'chinchilla-70b' \| 'overtrained-7b' \| 'lumen-nano' }` | `predict_prompt` sobre a diferença de parâmetros e tokens ótimos entre Kaplan e Chinchilla sob o mesmo orçamento $C$, e o custo de memória $16\Psi$. |
| `cap09-chart-chinchilla` | `cap09` | `chart` | `line` (`y_scale: log`) | Curvas iso-FLOP de perda prevista em função de $N$ para $C \in \{10^{19}, 10^{21}, 10^{23}\}$ FLOPs com marcas do mínimo Chinchilla ($D \approx 20N$) | Dados computados a partir da parametrização de Hoffmann et al. (`[@hoffmann2022training]`), verificados por `verification/cap09_verify.py`. |
| `cap10-anim-online-softmax` | `cap10` | `animation` | `manim_video` (`assets/animations/online-softmax-tiling.{mp4,webm}` + `-poster.png`) | `steps` com `time_s` crescentes (confirmados no *Wave Rollup* 3) | Atualização incremental de $(m_i, \ell_i, O_i)$ em SRAM bloco a bloco provando equivalência exata ao *softmax* global. |
| `cap14-lab-dpo` | `cap14` | `interactive_lab` | `preference-alignment-lab` | `{ beta?: number, logRatioW?: number, logRatioL?: number, preset?: 'margem-correta' \| 'inversao-severa' \| 'beta-alto' }` | `predict_prompt` sobre como o fator de ponderação $\sigma(\hat{r}_l - \hat{r}_w)$ amplifica o gradiente exatamente quando o modelo ranqueia a resposta errada acima da correta. |
| `cap16-lab-sampling` | `cap16` | `interactive_lab` | `sampling-kv-lab` | `{ temperature?: number, topK?: number, topP?: number, minP?: number, batchSize?: number, contextLen?: number, attentionType?: 'mha' \| 'gqa8' \| 'mqa' }` | `predict_prompt` sobre a variação de entropia ao reduzir $T$ ou $p$ e a mudança de regime (*memory-bound* vs. *compute-bound*) ao aumentar o lote $B$. |
| `cap16-chart-roofline-kv` | `cap16` | `chart` | `line` (`y_scale: log`) | Intensidade aritmética (FLOP/byte) e vazão alcançável em *prefill* vs. *decode* para *Lumen-7B* (MHA vs. GQA) em função de $B$ e $T$ | Dados verificados por `verification/cap16_verify.py`. |
| `cap17-anim-especulativa` | `cap17` | `animation` | `manim_video` (`assets/animations/decodificacao-especulativa.{mp4,webm}` + `-poster.png`) | `steps` com `time_s` crescentes (confirmados no *Wave Rollup* 5) | Rascunho de $\gamma=4$ tokens pelo modelo leve, verificação paralela em 1 passe pelo alvo e reamostragem exata no 1.º token rejeitado. |
| `cap18-chart-quantizacao-erro` | `cap18` | `chart` | `line` (`y_scale: log`) | Erro quadrático médio (MSE) de multiplicação linear sob presença de canal *outlier* ($1\times\text{–}100\times$) em INT8/INT4 por tensor, por grupo e SmoothQuant/AWQ | Dados sintéticos verificados por `verification/cap18_verify.py`. |

---

## 7. Exercícios, Verificação e Plano de Ondas (Fase 1)

- **Alvo de exercícios por capítulo:**
  - `cap00`: 2 exercícios `guiding` (perguntas abertas que motivam a jornada do *Lumen-LM* sem gabarito prematuro).
  - `cap01`–`cap19`: **4–5 exercícios *Paper-First* por capítulo**, cobrindo `warmup`, `fading`, `application`/`engineering`, `diagnosis`/`proof` e `interleaved` (a partir de `cap02`), com `hints` em camadas progressivas (sem *bottom-out spoilers*), `audit_points`, `common_pitfall` e `numeric_check` verificado quando houver resposta numérica fechada.
- **Cadernos de Problemas por Parte + Exame Integrador:** 5 cadernos (`pratica-parte-01` a `pratica-parte-05`, 14 problemas cada, `difficulty: 1–5`) produzidos imediatamente ao fechar cada Parte e auditados em **Rodada Adversarial Editorial**, mais `exame-integrador` (16 problemas, `difficulty: 2–5`) na Fase 2.
- **Verificação exigida:** 1 script espelho `books/transformers-llms/verification/capXX_verify.py` por capítulo (`cap01`–`cap19`), 1 script por caderno (`pratica_parte_01_verify.py`..`05` + `exame_integrador_verify.py`), executados via `npm --prefix app run verify-book -- transformers-llms` em Python `3.9.6` (`from __future__ import annotations`, PyTorch `2.8.0` CPU + NumPy `2.0.2` + SciPy `1.13.1`), validando 100% dos cálculos, `numeric_check` (`ESTANTE_NUMERIC_CHECKS_JSON`), gráficos sintéticos e blocos `codewalk` `executable: true`.

| Onda | Papéis paralelos | Fronteiras disjuntas de escrita | Entregas do *Wave Rollup* |
|---|---|---|---|
| **Onda 1 (Parte I)** | Escritores A–D + Construtor de Mídia 1 | `cap00`–`cap03` + `verification/cap01..03_verify.py`; `cover.jpg`, `cover.svg`, `mapa-jornada.svg`, `fluxo-residual-stream.svg`, `bpe-tokenizer-lab.tsx/.test.ts`; depois `pratica-parte-01.yaml` + `pratica_parte_01_verify.py` + Rodada Adversarial | Siglas expandidas da Parte I, âncoras `cap00`–`cap03`, especificação congelada do *Lumen-Nano*/*Lumen-7B*, novas refs se houver. |
| **Onda 2 (Parte II)** | Escritores A–D + Construtor de Mídia 2 | `cap04`–`cap07` + `verification/cap04..07_verify.py`; `mha-gqa-mqa.svg`, `bloco-transformer-moderno.svg`, `atencao-causal.*`, `rope-rotacao-relativa.*`, `attention-matrix-lab.tsx/.test.ts`, `rope-rotation-lab.tsx/.test.ts`; depois `pratica-parte-02.yaml` + `pratica_parte_02_verify.py` + Rodada Adversarial | Confirmação de `time_s` de `cap04-anim-atencao-causal` e `cap06-anim-rope-relativo`, API executável do *Lumen-Nano*, novas refs. |
| **Onda 3 (Parte III)** | Escritores A–D + Construtor de Mídia 3 | `cap08`–`cap11` + `verification/cap08..11_verify.py`; `flashattention-tiling.svg`, `paralelismo-3d-megatron.svg`, `online-softmax-tiling.*`, `scaling-budget-lab.tsx/.test.ts`; depois `pratica-parte-03.yaml` + `pratica_parte_03_verify.py` + Rodada Adversarial | Confirmação de `time_s` de `cap10-anim-online-softmax`, contabilidade consolidada de FLOPs/memória do *Lumen-7B*/*70B*, novas refs. |
| **Onda 4 (Parte IV)** | Escritores A–D + Construtor de Mídia 4 | `cap12`–`cap15` + `verification/cap12..15_verify.py`; `pipeline-pos-treinamento.svg`, `preference-alignment-lab.tsx/.test.ts`; depois `pratica-parte-04.yaml` + `pratica_parte_04_verify.py` + Rodada Adversarial | Âncoras `cap12`–`cap15`, convenção de $\pi_\theta, \pi_{\text{ref}}, \beta$ e recompensas verificáveis, novas refs. |
| **Onda 5 (Parte V)** | Escritores A–D + Construtor de Mídia 5 | `cap16`–`cap19` + `verification/cap16..19_verify.py`; `paged-attention-blocos.svg`, `decodificacao-especulativa.*`, `sampling-kv-lab.tsx/.test.ts`; depois `pratica-parte-05.yaml` + `pratica_parte_05_verify.py` + Rodada Adversarial | Confirmação de `time_s` de `cap17-anim-especulativa`, fechamento do arco do *Lumen-LM* e preparação para Fase 2. |
| **Fase 2 (Integração)** | Escritores Apêndices A–C + Exame Integrador + Coordenador | `appendices/apendice-{a,b,c}.yaml`, `practice/exame-integrador.yaml` + `exame_integrador_verify.py` + Rodada Adversarial; registro dos 6 *widgets* em `registry.ts`/`registry.node.ts`; `sync-catalog`; Hard Gate Camada 1 (`validate-book`, `verify-book`, `lint-pedagogy --strict`, `check-urls`, `test`, `build`). | Passagem 100% verde da Camada 1 antes da Banca Tripla (Fase 3). |

---

## 8. Bibliografia Verificada Inicial (`references.yaml`)

- `[@shannon1948mathematical]` — Claude E. Shannon (1948), *A Mathematical Theory of Communication*, Bell System Technical Journal 27(3), 379–423 — fundamento de entropia, entropia cruzada e compressão de linguagem (`cap01`).
- `[@bradley1952rank]` — Ralph Allan Bradley & Milton E. Terry (1952), *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons*, Biometrika 39(3/4), 324–345 — modelo probabilístico de preferências pareadas em RLHF e DPO (`cap13`, `cap14`).
- `[@sennrich2016neural]` — Rico Sennrich, Barry Haddow & Alexandra Birch (2016), *Neural Machine Translation of Rare Words with Subword Units*, ACL 2016 (`arXiv:1508.07909`) — introdução do BPE subpalavra (`cap02`).
- `[@kudo2018subword]` — Taku Kudo (2018), *Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates*, ACL 2018 (`arXiv:1804.10959`) — modelo Unigram LM para tokenização (`cap02`).
- `[@vaswani2017attention]` — Ashish Vaswani et al. (2017), *Attention Is All You Need*, NeurIPS 2017 (`arXiv:1706.03762`) — arquitetura Transformer, atenção escalada multicabeças e codificação sinusoidal (`cap03`–`cap07`).
- `[@shazeer2019fast]` — Noam Shazeer (2019), *Fast Transformer Decoding: One Write-Head is All You Need* (`arXiv:1911.02150`) — *Multi-Query Attention* (MQA) (`cap05`, `cap16`).
- `[@ainslie2023gqa]` — Joshua Ainslie et al. (2023), *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, EMNLP 2023 (`arXiv:2305.13245`) — *Grouped-Query Attention* (GQA) (`cap05`, `cap16`).
- `[@su2021roformer]` — Jianlin Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding* (`arXiv:2104.09864`) — derivação e propriedades do RoPE (`cap06`).
- `[@press2021train]` — Ofir Press, Noah A. Smith & Mike Lewis (2021), *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation*, ICLR 2022 (`arXiv:2108.12409`) — ALiBi (`cap06`).
- `[@zhang2019root]` — Biao Zhang & Rico Sennrich (2019), *Root Mean Square Layer Normalization*, NeurIPS 2019 (`arXiv:1910.07467`) — RMSNorm (`cap07`).
- `[@shazeer2020glu]` — Noam Shazeer (2020), *GLU Variants Improve Transformer* (`arXiv:2002.05202`) — FFN SwiGLU e GEGLU (`cap07`).
- `[@fedus2021switch]` — William Fedus, Barret Zoph & Noam Shazeer (2021), *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*, JMLR 2022 (`arXiv:2101.03961`) — roteamento esparso MoE e perda auxiliar (`cap07`).
- `[@jiang2024mixtral]` — Albert Q. Jiang et al. (2024), *Mixtral of Experts* (`arXiv:2401.04088`) — arquitetura esparsa moderna MoE *top-2* (`cap07`).
- `[@loshchilov2017decoupled]` — Ilya Loshchilov & Frank Hutter (2017), *Decoupled Weight Decay Regularization*, ICLR 2019 (`arXiv:1711.05101`) — otimizador AdamW (`cap08`).
- `[@yang2022tensor]` — Greg Yang et al. (2022), *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer* (`arXiv:2203.03466`) — parametrização $\mu$P (`cap08`).
- `[@kaplan2020scaling]` — Jared Kaplan et al. (2020), *Scaling Laws for Neural Language Models* (`arXiv:2001.08361`) — leis de escala pioneiras e contabilidade $6ND$ (`cap09`).
- `[@hoffmann2022training]` — Jordan Hoffmann et al. (2022), *Training Compute-Optimal Large Language Models*, NeurIPS 2022 (`arXiv:2203.15556`) — leis de escala Chinchilla ($D \approx 20N$) (`cap09`).
- `[@dao2022flashattention]` — Tri Dao et al. (2022), *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022 (`arXiv:2205.14135`) — *tiling* e *online softmax* conscientes de HBM/SRAM (`cap10`).
- `[@shoeybi2019megatron]` — Mohammad Shoeybi et al. (2019), *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* (`arXiv:1909.08053`) — *Tensor Parallelism* intracamada (`cap11`).
- `[@rajbhandari2020zero]` — Samyam Rajbhandari et al. (2020), *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*, SC 2020 (`arXiv:1910.02054`) — particionamento de estados ZeRO-1/2/3 (`cap09`, `cap11`).
- `[@hu2021lora]` — Edward J. Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022 (`arXiv:2106.09685`) — adaptação por matrizes de baixo posto (`cap12`).
- `[@dettmers2023qlora]` — Tim Dettmers et al. (2023), *QLoRA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023 (`arXiv:2305.14314`) — quantização NF4 e ajuste fino de baixo custo (`cap12`, `cap18`).
- `[@schulman2017proximal]` — John Schulman et al. (2017), *Proximal Policy Optimization Algorithms* (`arXiv:1707.06347`) — algoritmo PPO (`cap13`).
- `[@ouyang2022training]` — Long Ouyang et al. (2022), *Training language models to follow instructions with human feedback*, NeurIPS 2022 (`arXiv:2203.02155`) — pipeline InstructGPT de SFT + RM + PPO (`cap12`, `cap13`).
- `[@rafailov2023direct]` — Rafael Rafailov et al. (2023), *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, NeurIPS 2023 (`arXiv:2305.18290`) — derivação e análise do DPO (`cap14`).
- `[@wei2022chain]` — Jason Wei et al. (2022), *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*, NeurIPS 2022 (`arXiv:2201.11903`) — raciocínio passo a passo em linguagem natural (`cap15`).
- `[@shao2024deepseekmath]` — Zhihong Shao et al. (2024), *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (`arXiv:2402.03300`) — algoritmo GRPO sem rede crítica (`cap15`).
- `[@deepseek2025r1]` — DeepSeek-AI (2025), *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (`arXiv:2501.12948`) — RLVR puro e emergência de raciocínio prolongado (`cap15`).
- `[@snell2024scaling]` — Charlie Snell et al. (2024), *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters* (`arXiv:2408.03314`) — escalonamento ótimo de computação em tempo de teste (`cap15`).
- `[@holtzman2019curious]` — Ari Holtzman et al. (2019), *The Curious Case of Neural Text Degeneration*, ICLR 2020 (`arXiv:1904.09751`) — degeneração de decodificação e amostragem por núcleo (*top-$p$*) (`cap16`).
- `[@kwon2023efficient]` — Woosuk Kwon et al. (2023), *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023 (`arXiv:2309.06180`) — PagedAttention e vLLM (`cap17`).
- `[@leviathan2022fast]` — Yaniv Leviathan, Matan Kalman & Yossi Matias (2022), *Fast Inference from Transformers via Speculative Decoding*, ICML 2023 (`arXiv:2211.17192`) — decodificação especulativa exata (`cap17`).
- `[@dettmers2022llm]` — Tim Dettmers et al. (2022), *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*, NeurIPS 2022 (`arXiv:2208.07339`) — canais *outliers* emergentes e decomposição mista INT8 (`cap18`).
- `[@frantar2022gptq]` — Elias Frantar et al. (2022), *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, ICLR 2023 (`arXiv:2210.17323`) — quantização de 2.ª ordem em 3–4 bits (`cap18`).
- `[@xiao2022smoothquant]` — Guangxuan Xiao et al. (2022), *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*, ICML 2023 (`arXiv:2211.10438`) — migração equivalente de dificuldade W8A8 (`cap18`).
- `[@lin2023awq]` — Ji Lin et al. (2023), *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*, MLSys 2024 (`arXiv:2306.00978`) — proteção de pesos salientes via reescalonamento (`cap18`).
- `[@olsson2022context]` — Catherine Olsson et al. (2022), *In-context Learning and Induction Heads* (`arXiv:2209.11895`) — cabeças de indução e transição de fase de aprendizado em contexto (`cap19`).
- `[@elhage2022toy]` — Nelson Elhage et al. (2022), *Toy Models of Superposition* (`arXiv:2209.10652`) — hipótese da superposição e polissemantia neuronal (`cap19`).
- `[@numpy2020harris]` — Charles R. Harris et al. (2020), *Array programming with NumPy*, Nature 585, 357–362 — biblioteca de computação numérica usada nos blocos `codewalk` e na suíte `verification/`.

---

## 9. Checklist de Aprovação Humana (Fase 0)

- [x] `book.yaml` inicial, coletânea (`inteligencia-artificial`) e `CATALOG.md` (`sync-catalog`) consistentes.
- [x] `profile` (`academico`, com justificativa), `epistemic_mode` (`construtivo`) e ausência de *overrides* definidos.
- [x] Escopo *in/out* (com ponte para continuações), pré-requisitos, fio condutor (*Lumen-LM*) e voz editorial congelados.
- [x] Paleta (WCAG AA $\ge 4{,}5:1$, verificada de `7,87:1` a `14,22:1`) e conceito da capa definidos.
- [x] DAG de 20 capítulos + 3 apêndices sem inversões, prefixos de ID e mapa de Cadernos de Problemas (`practice/` e `problem_sets`, sem ID reservado `problemas`) conferidos.
- [x] Convenções, *runner* de verificação (`python` 3.9.6 + PyTorch `2.8.0` CPU + NumPy `2.0.2` + SciPy `1.13.1`) e contratos de mídia (8 SVGs, 6 laboratórios React, 4 animações Manim sem LaTeX, 4 gráficos verificados) congelados.
- [x] `references.yaml` inicial verificado em fontes primárias e congelado (39 referências).
- [x] **Aprovação explícita do usuário registrada para disparar a Fase 1.**
