# SPEC — Modelos Visão-Linguagem (VLMs) (`visao-linguagem-vlms`)

- **Slug / Volume:** `visao-linguagem-vlms` / `"07"`
- **Título / Subtítulo:** `Modelos Visão-Linguagem (VLMs)` — `Arquitetura Multimodal, Treinamento em Escala, Pós-Treinamento Visual e Inferência`
- **Descrição (Estante):** `Da patchificação em Vision Transformers e do aprendizado contrastivo CLIP/SigLIP aos conectores multimodais, resolução dinâmica, vídeo, alinhamento visual, poda de tokens e arquiteturas unificadas: um tratado construtivo em PyTorch e NumPy na continuação de Transformers e LLMs.`
- **Domínio / Coletânea:** `Inteligência Artificial` / `inteligencia-artificial` *(ordem `2`, continuação direta de `transformers-llms`)*
- **Relacionados (`related_books`):** `["transformers-llms", "algebra-linear"]`
- **Tags:** `["vlm", "modelos visão-linguagem", "multimodal", "vision transformer", "clip", "siglip", "alinhamento visual", "inferência multimodal", "inteligência artificial"]`
- **Perfil (`profile`):** `academico`
  - **Justificativa obrigatória de `profile`:** Este volume é a continuação direta de `transformers-llms` e destina-se a leitores que querem dominar os mecanismos matemáticos, arquiteturais e de sistemas dos Modelos Visão-Linguagem (*Vision-Language Models*, VLMs) sem caixas-pretas. O perfil `academico` permite derivar a equivalência convolucional da patchificação, a geometria da perda InfoNCE e da perda sigmoide na hiperesfera, o M-RoPE 3D, a contabilidade exata de FLOPs e memória com $N_v \gg N_{\text{texto}}$, o alinhamento condicional de preferências visuais (mDPO) e a física de *prefill* e poda de tokens — acompanhados de módulos verificáveis do zero em PyTorch e NumPy.
- **Modo Epistêmico (`epistemic_mode`):** `construtivo`
  - **Justificativa do modo:** Cada conceito central é formulado matematicamente, auditado em *shapes* e complexidade computacional, implementado de forma limpa em blocos `codewalk` executáveis (Python `3.9.6` + PyTorch `2.8.0` CPU + NumPy `2.0.2`) e verificado por scripts espelho em `verification/`.
- **Overrides por capítulo:** `Nenhum` *(todo o volume segue o padrão `academico` / `construtivo`).*
- **Idioma / Status / Versão / Aprovação:** `pt-BR` / `publicado` / `"1.0"` / `2026-12-09`

---

## 1. Público-Alvo, Pré-Requisitos e Promessa

- **Leitor real:** Estudante de graduação avançada, pós-graduação, pesquisador ou engenheiro de *machine learning* que já domina Transformers textuais e quer projetar, treinar, alinhar, avaliar e servir sistemas visão-linguagem modernos (imagens, documentos/OCR, *grounding*, vídeo e fronteira unificada).
- **Pré-requisitos (`prerequisites` — únicas coisas pressupostas; todo o resto é construído no livro):**
  - Domínio de Transformers *decoder-only* (autoatenção escalada, RoPE, GQA, RMSNorm, SwiGLU, *FlashAttention*, SFT/LoRA, DPO/GRPO e *KV cache*, como tratados em `transformers-llms`).
  - Álgebra linear e cálculo multivariável de graduação (tensores 2D/3D/4D, produto interno normalizado, gradientes e regra da cadeia).
  - Programação intermediária em Python com PyTorch e NumPy.
- **Promessa central (ao concluir, o leitor será capaz de):**
  1. Derivar e implementar do zero um VLM completo (*Prisma-Nano*) integrando codificador ViT com posição 2D/dinâmica, perda contrastiva CLIP/SigLIP, conector multimodal (MLP / *PatchMerger* $2\times 2$ / *Perceiver*) e fusão no *backbone* de linguagem com atenção híbrida.
  2. Projetar e dimensionar o treinamento multimodal em escala: curadoria de dados (pares, documentos intercalados e OCR), descongelamento progressivo em estágios, contabilidade de FLOPs e memória dominada por tokens visuais e paralelismo distribuído heterogêneo.
  3. Construir pipelines de pós-treinamento visual (SFT multi-imagem, mDPO e RLVR/GRPO visual), localização espacial (*grounding* e OCR em alta resolução), compreensão de vídeo com M-RoPE 3D, inferência eficiente (*prefix caching* visual, poda *FastV* e quantização assimétrica), mitigação de alucinação visual e análise das arquiteturas nativas unificadas (compreensão + geração/difusão).

---

## 2. Escopo, Fio Condutor e Voz Editorial

- **O que ENTRA em profundidade:**
  - Representação visual em tokens: patchificação como convolução com passo $P$, ViT, codificação posicional 2D, interpolação bicúbica, resolução dinâmica (*NaViT*, *AnyRes*), M-RoPE, pré-treinamento autossupervisionado visual (MAE, DINOv2 e *register tokens*).
  - Alinhamento e conectores multimodais: CLIP (InfoNCE simétrica, temperatura $\tau$, *modality gap*, falhas composicionais), SigLIP (perda sigmoide pareada e escalabilidade sem *All-Gather* global), projetores lineares/MLP, *Pixel Shuffle* / *PatchMerger*, Q-Former, *Perceiver Resampler*, atenção híbrida e comparação com *early fusion* sem codificador externo.
  - Treinamento em escala: mistura de dados (pares, documentos intercalados, OCR/gráficos e dados sintéticos), receitas multiestágio e taxas de aprendizado diferenciadas, esquecimento catastrófico textual, contabilidade de FLOPs/memória em alta resolução e paralelismo heterogêneo (*load balancing* entre amostras de texto, imagem e vídeo).
  - Capacidades avançadas e vídeo: ajuste fino visual multi-turno e LoRA multimodal, DPO visual / mDPO (âncora condicional contra *prior* linguístico) e RLVR/GRPO visual, *grounding* por caixas discretizadas e IoU, leitura de documentos densos e OCR, compressão espaço-temporal de vídeo e M-RoPE 3D $(t, y, x)$.
  - Inferência, avaliação e fronteira unificada: *prefill* dominado por visão, *KV cache* visual, poda e fusão de tokens visuais (*FastV*, *ToMe*), *serving* desacoplado *Encode–Prefill–Decode* com cache de prefixo por *hash* visual, quantização assimétrica ViT vs. LLM, alucinação visual e decodificação contrastiva (VCD), benchmarks multimodais e segurança (*visual prompt injection*), e arquiteturas nativas unificadas (tokenização discreta VQ-VAE/Chameleon vs. acoplamento Autoregressivo + Difusão / *Flow Matching*).
- **O que FICA FORA *(base objetiva para eventuais waivers na Banca)*:**
  - **Áudio, fala (*speech-to-speech*) e robótica / modelos Visão-Linguagem-Ação (VLA)** (mencionados apenas como horizonte no `cap19`; fora do escopo central deste volume).
  - **Treinamento completo de modelos puros de difusão de imagem/vídeo (Stable Diffusion, SDXL, Sora)** — no `cap19`, difusão e *Flow Matching* entram estritamente na interface com arquiteturas unificadas compreensão + geração.
  - **Visão computacional clássica pré-Transformer (SIFT, HOG, R-CNN/YOLO detalhados)** e **programação de *kernels* CUDA/Triton em C++**.
- **Fio condutor (*running example*):** **O Micro-VLM *Prisma-VLM* em dupla escala (didática e produção).**
  - **Prisma-Nano:** ViT compacto ($H=W=64, P=16 \Rightarrow N_v=16$ patches, $L_v=2, d_v=96, h_v=4$) + conector modular (MLP e *PatchMerger* $2\times 2 \Rightarrow N_v'=4$) + *backbone* *decoder-only* compatível com *Lumen-Nano* ($L=4, d=128, h=4, n_{\text{kv}}=2, |V|=512$), 100% executável em CPU em PyTorch e NumPy.
  - **Prisma-8B (e referência *Prisma-72B*):** codificador visual estilo SigLIP-SO400M ($d_v=1152, L_v=27, P=14$) + fusão espacial $2\times 2$ + LLM 8B GQA ($L=32, d=4096, h=32, n_{\text{kv}}=8$) com M-RoPE 3D, usado em toda a contabilidade realista de tokens *AnyRes*, FLOPs, memória HBM, *KV cache* visual, vídeo e *serving*.
- **Voz editorial:** 1.ª pessoa do plural inclusiva (*“derivamos”*, *“inspecionemos o tensor”*, *“construamos”*); imperativo direto nos *checkpoints*, laboratórios e Cadernos *Paper-First*; rigor acadêmico, clareza de engenharia de sistemas e zero antropomorfização.
- **Analogias aprovadas:**
  - **Patchificação como grade de janelas fixas traduzindo pixels em “palavras visuais” contínuas:** esclarece por que uma convolução `Conv2d(C, d_v, kernel=P, stride=P)` equivale à projeção linear de patches. *Limite explícito:* patches têm fronteiras rígidas e continuidade estatística local muito diferente de tokens subpalavra discretos.
  - **Conector multimodal como tradutor de espaço vetorial e compressor de largura de banda:** mapeia a geometria do codificador visual para o fluxo residual do LLM controlando $N_v$. *Limite explícito:* compressão excessiva apaga texto miúdo e coordenadas finas.
- **Analogias proibidas / armadilhas conceituais:**
  - **Proibido afirmar que “o VLM enxerga a imagem como o olho humano”:** a percepção é rigidamente limitada por resolução, tamanho de *patch* $P$, compressão espacial e viés do *prior* textual.
  - **Proibido confundir tokens visuais com tokens textuais em densidade de informação:** 1 imagem pode custar 256–2.000 tokens de *prefill* e *KV cache* carregando grande redundância espacial.
  - **Proibido tratar o codificador visual CLIP como invulnerável a falhas composicionais:** modelos contrastivos frequentemente operam como *bag-of-words* visual sem pós-treinamento estruturado.

---

## 3. Identidade Visual na Estante (`book.yaml` + Capa)

| Token | Hex | Regra WCAG AA | Contraste verificado |
|---|---|---|---|
| `cover_bg` | `#112432` | Fundo da capa 3D (azul-petróleo óptico profundo) | — |
| `cover_ink` | `#f0f4f7` | $\ge 4{,}5:1$ sobre `cover_bg` | `14,36:1` |
| `cover_accent` | `#7fd4c8` | $\ge 4{,}5:1$ sobre `cover_bg` | `9,19:1` |
| `accent_light` | `#144956` | $\ge 4{,}5:1$ sobre `#f8f7f3` (Claro) e `#f2e7d3` (Sépia) | `9,25:1` / `8,10:1` |
| `accent_dark` | `#7cd3c6` | $\ge 4{,}5:1$ sobre `#161717` e `#1f2120` (Escuro) | `10,26:1` / `9,25:1` |

- **Capa:** `cover_image: "assets/cover.jpg"` *(3:4 full-bleed via `image-generator`, **sem texto embutido**, terço superior e faixa inferior escuros e limpos para a tipografia HTML)* e `cover_svg: "assets/cover.svg"` *(fallback geométrico minimalista)*.
- **Conceito visual da capa:** Composição geométrica editorial contemporânea inspirada na *MIT Press* combinando uma malha translúcida de patches visuais que se refrata através de um prisma geométrico em feixes de vetores e arcos espectrais em azul-petróleo profundo (`#112432`), ciano luminoso (`#7fd4c8`) e prata-marfim (`#f0f4f7`).

---

## 4. Arquitetura em Partes, Capítulos Atômicos e DAG

> **Regra anti-inversão:** nenhum capítulo pode depender de conceito introduzido em capítulo posterior. Prefixo obrigatório de IDs por capítulo: `capXX-...`. Nenhum documento usa o ID reservado `problemas`.

### Parte I (`parte-1`) — Visão em Tokens: Patchificação, Vision Transformers e Geometria Visual

| ID | Capítulo | Tempo Est. | Depende de | Ideia Central |
|---|---|---:|---|---|
| `cap00` | O Mapa dos Modelos Visão-Linguagem | 8 min | — | Taxonomia das 3 famílias (dual-encoder, conector modular e nativo unificado), mapa das 5 Partes, *Prisma-VLM* (Nano e 8B) e 2 perguntas `guiding`. |
| `cap01` | Imagens como Tensores, Patchificação e o *Vision Transformer* (ViT) | 13 min | `cap00` | De $(H,W,C)$ para $N_v=(H/P)(W/P)$ patches, equivalência com `Conv2d` de passo $P$, `[CLS]` vs. *pooling*, complexidade $O(N_v^2 d_v)$ e `PatchEmbed` + ViT executáveis do *Prisma-Nano*. |
| `cap02` | Posição 2D, Resolução Dinâmica (*NaViT* / *AnyRes*) e RoPE-2D | 13 min | `cap01` | Embeddings posicionais 2D, interpolação bicúbica, *packing* sem recorte (*NaViT*), ladrilhamento *AnyRes* (LLaVA-NeXT / InternVL) e derivação do RoPE-2D / M-RoPE. |
| `cap03` | Pré-Treinamento Visual Autossupervisionado: MAE, DINOv2 e *Register Tokens* | 12 min | `cap01`, `cap02` | Reconstrução mascarada no MAE, autodestilação DINOv2, remoção de picos de atenção com *register tokens* e contraste entre representações semânticas vs. densas/espaciais. |

### Parte II (`parte-2`) — Alinhamento Visão-Linguagem e Arquiteturas de Fusão Multimodal

| ID | Capítulo | Tempo Est. | Depende de | Ideia Central |
|---|---|---:|---|---|
| `cap04` | Aprendizado Contrastivo Multimodal: CLIP, InfoNCE e Limites Composicionais | 13 min | `cap01`, `cap03` | Derivação da perda simétrica InfoNCE, geometria de $\tau$ na hiperesfera, *modality gap*, classificação *zero-shot*, falhas *bag-of-words* (ARO/Winoground) e código executável CLIP. |
| `cap05` | De CLIP a SigLIP: Perda Sigmoide Pareada e Escala de Lote | 12 min | `cap04` | Gargalo de *All-Gather* no *softmax* global, derivação da perda sigmoide do SigLIP com viés $b$ e temperatura $t$, gradientes comparados e codificadores modernos (SigLIP-SO400M). |
| `cap06` | Conectores Multimodais: Projetores MLP, *PatchMerger*, Perceiver e Q-Former | 13 min | `cap02`, `cap05` | Projeção $d_v \to d$, fusão espacial $2\times 2$ (*pixel unshuffle* / *PatchMerger*), *Perceiver Resampler* (Flamingo), Q-Former (BLIP-2) e *trade-off* orçamento de tokens vs. detalhe fino. |
| `cap07` | O VLM Autoregressivo Completo: Atenção Híbrida, *Early Fusion* e o *Prisma-Nano* | 13 min | `cap04`, `cap06` | Máscara híbrida (bidirecional nos tokens visuais + causal no texto) vs. causal estrita, injeção no fluxo residual, montagem executável completa do *Prisma-Nano* e contraste *encoder-free*. |

### Parte III (`parte-3`) — Treinamento Multimodal em Escala: Dados, Receitas e Paralelismo Heterogêneo

| ID | Capítulo | Tempo Est. | Depende de | Ideia Central |
|---|---|---:|---|---|
| `cap08` | Dados Multimodais em Escala: Pares, Documentos Intercalados, OCR e Síntese | 12 min | `cap04`, `cap07` | Curadoria DataComp/OBELICS, filtragem por similaridade e deduplicação, pares vs. documentos intercalados, legendas sintéticas densas/OCR e preservação de texto puro. |
| `cap09` | Receitas em Estágios, Descongelamento Progressivo e Leis de Escala Multimodais | 13 min | `cap07`, `cap08` | Estágios (alinhamento de projetor → *mid-training* em alta resolução → SFT), *learning rates* diferenciadas ViT/projetor/LLM, esquecimento catastrófico e balanço de capacidade visual vs. linguística. |
| `cap10` | Contabilidade de FLOPs, Memória e o Gargalo Quadrático dos Tokens Visuais | 13 min | `cap02`, `cap06`, `cap09` | Decomposição exata de FLOPs ViT + projetor + LLM no *Prisma-8B*, custo quadrático em 4K e multi-imagem, ativações visuais e *FlashAttention* com *packing* de comprimentos variáveis. |
| `cap11` | Treinamento Distribuído Heterogêneo: Balanceamento de Carga e Paralelismo Multimodal | 13 min | `cap10` | Desequilíbrio de carga (*load imbalance*) em lotes mistos texto/imagem/vídeo, desacoplamento ViT/LLM, FSDP/ZeRO heterogêneo, *Sequence/Context Parallelism* (Ring/Ulysses) e *checkpointing* seletivo. |

### Parte IV (`parte-4`) — Pós-Treinamento Visual, *Grounding*, OCR e Compreensão de Vídeo

| ID | Capítulo | Tempo Est. | Depende de | Ideia Central |
|---|---|---:|---|---|
| `cap12` | Ajuste Fino de Instruções Visuais (Visual SFT) e LoRA Multimodal | 12 min | `cap07`, `cap09` | Formatação multi-turno e multi-imagem, máscara de perda só nas respostas, *Visual Instruction Tuning* (LLaVA/Idefics2), posicionamento ótimo de LoRA (LLM vs. ViT+projetor) e mistura de tarefas. |
| `cap13` | Alinhamento de Preferências Visuais e Raciocínio Multimodal (mDPO e RLVR/GRPO) | 13 min | `cap12` | Por que DPO padrão ignora a imagem sob *prior* linguístico forte, derivação do mDPO (âncora de imagem degradada) e RLVR/GRPO visual em contagem, geometria e gráficos verificáveis. |
| `cap14` | *Grounding* Espacial, Localização, Leitura de Documentos e OCR em Alta Resolução | 13 min | `cap02`, `cap12` | Codificação de *bounding boxes* normalizadas $[x_1,y_1,x_2,y_2]$ em tokens, cálculo exato de IoU/GIoU, documentos densos e tabelas (DocVQA/Pix2Struct) e papel do *AnyRes* em texto miúdo. |
| `cap15` | Modelos Vídeo-Linguagem: Amostragem Temporal, M-RoPE 3D e Compressão Espaço-Temporal | 13 min | `cap02`, `cap06`, `cap14` | Explosão cúbica $T_f \cdot H/P \cdot W/P$ em vídeo, amostragem uniforme vs. adaptativa, *pooling* espaço-temporal (*SlowFast* / *3D Conv*), M-RoPE 3D $(t,y,x)$ executável e vídeos longos. |

### Parte V (`parte-5`) — Inferência Multimodal, Alucinação Visual, Avaliação e Fronteira Unificada

| ID | Capítulo | Tempo Est. | Depende de | Ideia Central |
|---|---|---:|---|---|
| `cap16` | Física da Inferência Multimodal: *Prefill* Visual, *KV Cache* e Poda de Tokens (*FastV* / *ToMe*) | 13 min | `cap06`, `cap10`, `cap15` | *Prefill* dominado por visão (TTFT), contabilidade do *KV cache* visual para imagens e vídeo, poda baseada em atenção (*FastV*) e fusão de tokens (*ToMe*) com código verificável. |
| `cap17` | Sistemas de *Serving* Multimodal, Cache de Prefixos Visuais e Quantização Assimétrica | 13 min | `cap16` | *Serving* desacoplado *Encode–Prefill–Decode*, *prefix caching* por *hash* de imagem em PagedAttention, sensibilidade distinta à quantização INT8/INT4 entre ViT, projetor e LLM e *batching* heterogêneo. |
| `cap18` | Alucinação Visual, Viés Linguístico, Avaliação Multimodal e Segurança | 13 min | `cap04`, `cap13`, `cap16` | Taxonomia de alucinações visuais, dominância do *prior* textual, Decodificação Contrastiva Visual (VCD), benchmarks críticos (POPE, MMMU, HallusionBench, DocVQA) e injeção de *prompt* visual. |
| `cap19` | Fronteira Unificada: Modelos Nativos Multimodais, Tokenizadores Visuais e Difusão | 13 min | `cap07`, `cap15`, `cap18` | De compreensão para geração unificada (*any-to-any*): VQ-VAE/FSQ e autoregressão discreta (Chameleon) vs. acoplamento Autoregressivo + Difusão / *Flow Matching* (Transfusion, Show-o) e síntese do *Prisma-VLM*. |

### Apêndices (`appendices[]`)

| ID | Rótulo | Título | Conteúdo |
|---|---|---|---|
| `apendice-a` | Apêndice A | Notação Multimodal, *Shapes* e Formulário de Contabilidade | Tabela de tensores `(B,C,H,W)`, `(B,N_v,d_v)`, `(B,T,d)` e fórmulas fechadas de *AnyRes*, InfoNCE/SigLIP, FLOPs ViT+LLM, *KV cache* visual, IoU e vídeo. |
| `apendice-b` | Apêndice B | Arquitetura Completa do *Prisma-VLM* (Guia Modular) | Mapa integrador dos módulos executáveis do *Prisma-Nano* construídos ao longo do volume e tabela de escalonamento para *Prisma-8B* e *Prisma-72B*. |
| `apendice-c` | Apêndice C | Glossário Operacional Multimodal e Bibliografia Comentada | Definições curtas, siglas expandidas, bloco completo de referências verificadas e roteiro de pesquisa avançada. |

### Mapa de Cadernos de Problemas (`practice/` e `problem_sets`)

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

- **Notação multimodal global congelada:**

| Símbolo | Significado congelado | Escopo |
|---|---|---|
| $I \in \mathbb{R}^{H \times W \times C}$ | Imagem de entrada (altura $H$, largura $W$, canais $C=3$; em PyTorch: `(B, C, H, W)`) | Global |
| $P, N_v, N_v'$ | Lado do *patch* ($P\times P$), número bruto de patches visuais $(H/P)(W/P)$ e número de tokens visuais após o conector | Global |
| $L_v, d_v, h_v$ | Camadas, dimensão oculta e cabeças do codificador visual (ViT) | Global |
| $L, d, h, n_{\text{kv}}, d_k$ | Camadas, dimensão oculta, cabeças de consulta, cabeças $K/V$ e dimensão por cabeça do *backbone* LLM | Global |
| $T_{\text{txt}}, T_{\text{tot}}$ | Tokens de texto e comprimento total da sequência multimodal ($T_{\text{tot}} = N_v' + T_{\text{txt}}$) | Global |
| $\mathbf{v}_i, \mathbf{t}_j, \tau, b$ | Vetores normalizados ($\|\mathbf{v}_i\|_2 = \|\mathbf{t}_j\|_2 = 1$) de imagem e texto, temperatura contrastiva e viés sigmoide | `cap04`–`cap05`, `cap18` |
| $T_f, \text{FPS}, (t, y, x)$ | Número de quadros amostrados de vídeo, quadros por segundo e coordenadas 3D do M-RoPE | `cap15`–`cap17` |
| $K, R$ | Camada de poda de tokens visuais e fração de retenção de tokens visuais em *FastV* ($0 < R \le 1$) | `cap16`–`cap17` |

- **Bloco STEM & Código:**
  - **Convenção de *shapes*:** imagens em PyTorch `(B, C, H, W)`, sequências de patches `(B, N_v, d_v)`, sequências multimodais fundidas `(B, T_tot, d)`.
  - **Linguagem de `codewalk`:** Python `3.9.6` (`from __future__ import annotations`), PyTorch `2.8.0` CPU e NumPy `2.0.2`; blocos `codewalk` enxutos ($\le 85$ linhas) e executáveis de forma autônoma.
  - ***Runner* em `books/visao-linguagem-vlms/verification/`:** `python` (`cap01_verify.py`–`cap19_verify.py` + 6 scripts espelho de `practice/`), validando 100% das contas, gráficos sintéticos, `codewalk` `executable: true` e `ESTANTE_NUMERIC_CHECKS_JSON`.

---

## 6. Contratos Congelados de Mídia Viva, Editorial e Dados

> **Honestidade visual inviolável:** zero `photo`/`archival`/`map` gerado por IA. Toda a mídia técnico-científica é original e verificada: 8 diagramas SVG tematizados, 6 laboratórios React interativos, 4 animações Manim (sem LaTeX, Pango + Unicode) e 4 gráficos verificados em Python, além da capa editorial 3:4 (`assets/cover.jpg` + `assets/cover.svg`).

### 6.1 Diagramas (`diagram` — `svg_asset` tematizado Claro/Sépia/Escuro)

| ID | Cap. | Arquivo (`src`) | Objetivo visual |
|---|---|---|---|
| `cap00-diag-mapa` | `cap00` | `assets/diagrams/mapa-jornada-vlm.svg` | Mapa das 5 Partes, 3 famílias de VLMs e dupla escala do *Prisma-VLM* (Nano e 8B). |
| `cap01-diag-vit-patches` | `cap01` | `assets/diagrams/vit-patchificacao.svg` | Fluxo imagem `(C,H,W)` → grade de patches `P×P` → `Conv2d` / projeção linear → sequência ViT. |
| `cap04-diag-clip-siglip` | `cap04` | `assets/diagrams/espaco-contrastivo-clip.svg` | Dual-encoder e matriz de similaridade $B\times B$ contrastando *softmax* global (InfoNCE) vs. sigmoide pareada (SigLIP). |
| `cap06-diag-conectores` | `cap06` | `assets/diagrams/conectores-multimodais.svg` | Comparação lado a lado: Projetor MLP, *PatchMerger* $2\times 2$, *Perceiver Resampler* e Q-Former. |
| `cap07-diag-prisma-vlm` | `cap07` | `assets/diagrams/arquitetura-prisma-vlm.svg` | Arquitetura completa do *Prisma-VLM* com máscara híbrida visual+causal e fluxo residual compartilhado. |
| `cap11-diag-paralelismo-vlm` | `cap11` | `assets/diagrams/paralelismo-heterogeneo-vlm.svg` | Desequilíbrio de carga em lotes heterogêneos vs. *packing* balanceado e desacoplamento ViT/LLM. |
| `cap15-diag-mrope-3d` | `cap15` | `assets/diagrams/video-mrope-3d.svg` | Cubo de vídeo $T_f\times H\times W$ mapeado nos três subespaços rotacionais $(t, y, x)$ do M-RoPE 3D. |
| `cap19-diag-unificados` | `cap19` | `assets/diagrams/arquiteturas-unificadas.svg` | Contraste: VLM só-compreensão vs. Autoregressivo Discreto VQ vs. Híbrido Autoregressivo + Difusão/*Flow Matching*. |

### 6.2 Laboratórios (`interactive_lab`), Animações (`animation`) e Gráficos (`chart`)

| ID | Cap. | Bloco | `widget` / `engine` / `kind` | Contrato de `props` / escala | Objetivo e `predict_prompt` |
|---|---|---|---|---|---|
| `cap01-anim-patchificacao` | `cap01` | `animation` | `manim_video` (`assets/animations/vit-patches-sequencia.{mp4,webm}`) | `steps[].time_s` confirmados no Rollup 1 | Transformação de imagem 2D em patches $P\times P$, projeção em vetores $d_v$ e soma posicional 2D. |
| `cap02-lab-patch-res` | `cap02` | `interactive_lab` | `patch-resolution-lab` | `{ width?: number, height?: number, patchSize?: 14 \| 16, mode?: 'resize' \| 'anyres' \| 'native', merge2x2?: boolean }` | Explorar contagem de tokens $N_v$, grade de *tiles* *AnyRes*, fator $4\times$ do *PatchMerger* e custo quadrático de atenção. |
| `cap02-chart-resolucao` | `cap02` | `chart` | `line` (`y_scale: log`) | Tokens visuais $N_v$ e FLOPs de atenção de 224px a 2048px (ViT fixo vs. *AnyRes* vs. *PatchMerger* $2\times 2$) | Verificado em `verification/cap02_verify.py`. |
| `cap04-anim-clip` | `cap04` | `animation` | `manim_video` (`assets/animations/clip-alinhamento-hiperesfera.{mp4,webm}`) | `steps[].time_s` confirmados no Rollup 2 | Alinhamento de pares imagem-texto na hiperesfera unitária e efeito da temperatura $\tau$ na nitidez da diagonal. |
| `cap04-lab-clip` | `cap04` | `interactive_lab` | `contrastive-clip-lab` | `{ lossType?: 'infonce' \| 'siglip', temperature?: number, siglipBias?: number, hardNegativeSim?: number }` | Contrastar matriz $B\times B$, perda InfoNCE vs. SigLIP e amplificação de gradientes em negativos difíceis. |
| `cap05-chart-clip-siglip` | `cap05` | `chart` | `line` (`y_scale: log`) | Memória da matriz de similaridade e custo de *All-Gather* vs. tamanho de lote $B \in [256, 65536]$ | Verificado em `verification/cap05_verify.py`. |
| `cap06-lab-connector` | `cap06` | `interactive_lab` | `connector-budget-lab` | `{ connector?: 'mlp' \| 'patch_merger' \| 'perceiver' \| 'qformer', rawPatches?: number, queryCount?: number }` | Comparar compressão de tokens $N_v \to N_v'$, retenção de detalhe OCR, FLOPs de *prefill* e *KV cache*. |
| `cap10-chart-flops-vlm` | `cap10` | `chart` | `line` (`y_scale: linear`) | Fração de FLOPs do ViT vs. projetor vs. LLM no *Prisma-8B* para $N_v' \in [64, 4096]$ | Verificado em `verification/cap10_verify.py`. |
| `cap13-lab-visual-dpo` | `cap13` | `interactive_lab` | `visual-preference-lab` | `{ method?: 'dpo' \| 'mdpo', beta?: number, priorBias?: number, imageSignal?: number }` | Mostrar quando o DPO puro falha sob *prior* textual forte e como a âncora condicional do mDPO restaura dependência visual. |
| `cap15-anim-mrope-3d` | `cap15` | `animation` | `manim_video` (`assets/animations/mrope-3d-espaco-tempo.{mp4,webm}`) | `steps[].time_s` confirmados no Rollup 4 | Atribuição de frequências rotacionais 3D $(t,y,x)$ em quadros de vídeo e redução exata ao RoPE 1D no texto. |
| `cap15-lab-video-budget` | `cap15` | `interactive_lab` | `video-token-budget-lab` | `{ durationSec?: number, fps?: number, tokensPerFrame?: number, temporalPool?: 1 \| 2 \| 4 }` | Calcular orçamento espaço-temporal de tokens em vídeo, ocupação da janela de contexto e memória de *KV cache*. |
| `cap16-anim-fastv` | `cap16` | `animation` | `manim_video` (`assets/animations/poda-tokens-visuais-fastv.{mp4,webm}`) | `steps[].time_s` confirmados no Rollup 5 | Concentração da atenção visual nas camadas iniciais e descarte *FastV* após a camada $K$ acelerando o restante do *prefill*. |
| `cap16-lab-inference` | `cap16` | `interactive_lab` | `vlm-inference-pruning-lab` | `{ visualTokens?: number, textTokens?: number, pruneLayerK?: number, retainRatio?: number, batchSize?: number }` | Simular TTFT, TPOT, *KV cache* visual e economia de FLOPs sob poda *FastV* no *Prisma-8B*. |
| `cap16-chart-pruning` | `cap16` | `chart` | `line` (`y_scale: linear`) | FLOPs relativos de *prefill* e memória *KV cache* em função da camada $K$ e retenção $R$ no *FastV* | Verificado em `verification/cap16_verify.py`. |

---

## 7. Plano de Ondas (Fase 1) e Integração (Fases 2–4)

| Onda | Papéis paralelos | Fronteiras disjuntas de escrita |
|---|---|---|
| **Onda 1 (Parte I)** | 4 Escritores (`cap00`–`cap03`) + Mídia 1 (`cover.*`, `mapa-jornada-vlm.svg`, `vit-patchificacao.svg`, `vit-patches-sequencia.*`, `patch-resolution-lab.*`) → `pratica-parte-01` + Revisão Adversarial | `chapters/cap00..03.yaml`, `verification/cap01..03_verify.py`, ativos da Parte I, `practice/pratica-parte-01.yaml` |
| **Onda 2 (Parte II)** | 4 Escritores (`cap04`–`cap07`) + Mídia 2 (`espaco-contrastivo-clip.svg`, `conectores-multimodais.svg`, `arquitetura-prisma-vlm.svg`, `clip-alinhamento-hiperesfera.*`, `contrastive-clip-lab.*`, `connector-budget-lab.*`) → `pratica-parte-02` + Revisão Adversarial | `chapters/cap04..07.yaml`, `verification/cap04..07_verify.py`, ativos da Parte II, `practice/pratica-parte-02.yaml` |
| **Onda 3 (Parte III)** | 4 Escritores (`cap08`–`cap11`) + Mídia 3 (`paralelismo-heterogeneo-vlm.svg`) → `pratica-parte-03` + Revisão Adversarial | `chapters/cap08..11.yaml`, `verification/cap08..11_verify.py`, ativos da Parte III, `practice/pratica-parte-03.yaml` |
| **Onda 4 (Parte IV)** | 4 Escritores (`cap12`–`cap15`) + Mídia 4 (`video-mrope-3d.svg`, `mrope-3d-espaco-tempo.*`, `visual-preference-lab.*`, `video-token-budget-lab.*`) → `pratica-parte-04` + Revisão Adversarial | `chapters/cap12..15.yaml`, `verification/cap12..15_verify.py`, ativos da Parte IV, `practice/pratica-parte-04.yaml` |
| **Onda 5 (Parte V)** | 4 Escritores (`cap16`–`cap19`) + Mídia 5 (`arquiteturas-unificadas.svg`, `poda-tokens-visuais-fastv.*`, `vlm-inference-pruning-lab.*`) → `pratica-parte-05` + Revisão Adversarial | `chapters/cap16..19.yaml`, `verification/cap16..19_verify.py`, ativos da Parte V, `practice/pratica-parte-05.yaml` |
| **Fase 2–4** | Apêndices A–C + `exame-integrador` (+ Revisão Adversarial) → Registro dos 6 widgets → Camada 1 (*Hard Gate* + `build`) → Camada 2 (Banca Tripla somente leitura) → Correções, revalidação e liberação `v1.0` | `appendices/*.yaml`, `practice/exame-integrador.yaml`, `registry*.ts`, `CATALOG.md` |

---

## 8. Bibliografia Verificada Inicial (`references.yaml`)

Todas as referências primárias da área (32 entradas iniciais verificadas com IDs arXiv confirmados) estão congeladas em `books/visao-linguagem-vlms/references.yaml`, cobrindo ViT, NaViT, MAE, DINOv2, Registers, CLIP, Modality Gap, Winoground/ARO, SigLIP, Flamingo, BLIP-2, LLaVA/LLaVA-1.5, InternVL/InternVL 2.5, Qwen2-VL, Idefics2, OBELICS, DataComp, Cambrian-1, PaliGemma, LLaVA-OneVision, mDPO, Pix2Struct, DocVQA, FastV, ToMe, VCD, POPE, MMMU, HallusionBench, VQ-VAE, Chameleon, DiT, Flow Matching, Transfusion, Show-o e bases transversais (Vaswani 2017, FlashAttention, LoRA, DPO, GRPO, PagedAttention).

---

## 9. Checklist de Aprovação Humana (Fase 0)

- [x] `book.yaml` inicial (`status: planejado`, `volume: "07"`), coletânea (`inteligencia-artificial`, `collection_order: 2`) e `CATALOG.md` (`sync-catalog`) consistentes.
- [x] `profile` (`academico`, com justificativa) e `epistemic_mode` (`construtivo`) definidos na continuação direta de `transformers-llms`.
- [x] Escopo *in/out*, pré-requisitos, fio condutor (*Prisma-VLM* Nano e 8B) e analogias aprovadas/proibidas congelados.
- [x] Paleta óptica verificada em WCAG AAA (`8,10:1` a `14,36:1`) e conceito de capa definidos.
- [x] DAG de 20 capítulos em 5 Partes sem inversões + 3 apêndices + 6 cadernos *Paper-First* (com scripts espelho Python `3.9.6`) conferidos.
- [x] Contratos de mídia (8 SVGs, 6 laboratórios React, 4 animações Manim sem LaTeX, 4 gráficos verificados) congelados sem nenhuma foto gerada por IA.
- [x] `references.yaml` inicial populado com fontes primárias verificadas.
- [x] **Aprovação explícita do usuário registrada para mudar para `em_producao` e disparar a Fase 1 (2026-12-09).**
