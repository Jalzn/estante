# SPEC — Modelos Visão-Linguagem e Inteligência Artificial Multimodal (`vlms-multimodal`)

- **Slug (`slug`):** `vlms-multimodal`
- **Volume na Estante (`volume`):** `"04"`
- **Título (`title`):** Modelos Visão-Linguagem e IA Multimodal
- **Subtítulo (`subtitle`):** De Vision Transformers e Alinhamento Contrastivo a Arquiteturas Generativas, Resolução Dinâmica, Raciocínio Visual e Sistemas Multimodais
- **Descrição curta — Estante (`description`):** Um tratado acadêmico aprofundado, rigoroso e interativo sobre Modelos Visão-Linguagem (*Vision-Language Models*, VLMs) e Inteligência Artificial (IA) Multimodal — cobrindo representações visuais (*ViT*, *MAE*, *DINOv2*), alinhamento contrastivo (*InfoNCE*, *CLIP*, *SigLIP*, *modality gap*), conectores e resolução dinâmica (*LLaVA*, *Q-Former*, *Flamingo*, *AnyRes*, *NaViT*, *2D/M-RoPE*), multimodalidade nativa (*VQ-VAE*, *FSQ*, *Chameleon*, *Transfusion*), vídeo, pós-treino e raciocínio visual (*CoOp*, *RLHF-V*, *RLVR*), *grounding* espacial, alucinação visual (*POPE*, *VCD*), poda de tokens (*ToMe*, *FastV*), RAG multimodal (*ColPali*) e fronteiras *omni*.
- **Domínio / Área (`domain`):** Inteligência Artificial
- **Coletânea (`collection`, opcional):** `inteligencia-artificial` *(cadastrada em `books/collections.yaml`)*
- **Ordem na coletânea (`collection_order`, opcional):** `3` *(sequência direta dos Vols. 01 `fundamentos-dl-mlp` e 03 `transformers-llms`)*
- **Tags (`tags`):** `["VLMs", "Multimodal", "Vision Transformer", "CLIP", "SigLIP", "Visão Computacional", "Deep Learning"]`
- **Perfil de Tom e Densidade (`profile`):** `academico` *(ver [`chapter-author/SKILL.md`](../../.agents/skills/chapter-author/SKILL.md))*
- **Exceções pontuais de perfil (`profile_override`, opcional):** Nenhuma (todos os 26 capítulos seguem o perfil `academico`, com progressão *Concept Image* $\to$ *Definition*, demonstrações completas sem saltos algébricos e implementação inspecionável em PyTorch puro).
- **Idioma (`language`):** Português Brasileiro (`pt-BR`, Novo Acordo Ortográfico)
- **Status (`status`):** `publicado`
- **Versão (`version`):** `"1.0"` *(Quality Gate Fase 4 aprovado — Banca Tripla Ciclo 2: `9,83 / 10`, 0 Críticos, 0 Importantes)*
- **Data de aprovação (Fase 0):** `2026-12-03`
- **Data de liberação (`v1.0`):** `2026-12-04`

---

## 1. Público-Alvo, Pré-Requisitos e Promessa do Livro

### Para quem é este livro
Estudantes de graduação avançada, mestrado, doutorado e pesquisadores ou engenheiros de Inteligência Artificial (IA) que já dominam a base matemática de aprendizado profundo (Volume 01, `fundamentos-dl-mlp`) e a arquitetura, treinamento e alinhamento de *Transformers* e Grandes Modelos de Linguagem (*Large Language Models*, LLMs — Volume 03, `transformers-llms`), e desejam compreender **com profundidade real e rigor formal** como máquinas representam imagens e vídeo, alinham visão e linguagem, processam resoluções arbitrárias, raciocinam sobre evidência visual e operam sistemas multimodais modernos.

### Pré-requisitos explícitos (`prerequisites` — únicas coisas que o livro pode pressupor)
- **Volume 01 (`fundamentos-dl-mlp`):** álgebra linear matricial (projeções, normas, Teorema Espectral, decomposição em valores singulares — SVD), cálculo matricial (Jacobianas, regra da cadeia, *Vector-Jacobian Products* — VJPs), probabilidade e teoria da informação (entropia, entropia cruzada, divergência de Kullback–Leibler — KL — e informação mútua).
- **Volume 03 (`transformers-llms`):** arquitetura *Transformer Decoder-Only* (*SDPA*, *MHA*/*GQA*, *RoPE* 1D, *Pre-Norm*/*RMSNorm*, *SwiGLU*), contagem de parâmetros e FLOPs ($6ND$/$2N$), *KV cache*, decodificação autorregressiva, *SFT*, *LoRA*, *RLHF*, *DPO*, *GRPO* e *RLVR*.
- **Programação científica em Python:** fluência em NumPy e PyTorch puro (sem pressupor bibliotecas de alto nível como `timm`, `open_clip` ou `transformers`).
- *(Tudo o que envolve visão computacional moderna — convoluções 2D, Vision Transformers, MAE, DINOv2, InfoNCE, CLIP, SigLIP, modality gap, conectores multimodais, AnyRes, NaViT, 2D/M-RoPE, VQ-VAE/FSQ, early-fusion, vídeo, CoOp, RLHF-V, grounding espacial, IoU/GIoU, POPE/VCD, ToMe/FastV, ColPali/MaxSim e áudio/omni — é construído do zero com rigor formal e verificação computacional antes de ser utilizado.)*

### Promessa central (o que o leitor será capaz de fazer ao terminar)
1. **Dominar a matemática das representações visuais e do alinhamento multimodal:** provar a equivariância à translação de convoluções e a equivalência *patchification* $\leftrightarrow$ convolução de *stride* $P$ em *Vision Transformers* (ViTs); derivar *MAE*, *DINOv2*, a cota de informação mútua da *InfoNCE*, alinhamento e uniformidade na hiperesfera, a perda sigmoide do *SigLIP* e a geometria do *modality gap*.
2. **Projetar e analisar arquiteturas de VLMs de fronteira:** comparar matematicamente projetores MLP (*LLaVA*), *Q-Former*/*Perceiver* (*BLIP-2*/*Flamingo*) e atenção cruzada; implementar resolução dinâmica (*AnyRes*, *NaViT*), derivar *2D-RoPE* e *M-RoPE* espaço-temporal, quantização visual discreta (*VQ-VAE*, *VQGAN*, *FSQ*), fusão precoce (*Chameleon*, *Emu3*, *Transfusion*) e orçamentos de contexto de vídeo.
3. **Treinar, diagnosticar, acelerar e avaliar sistemas multimodais:** construir do zero o modelo executável **`micro_vlm`** em PyTorch puro; derivar *CoOp*/*CoCoOp*, *RLHF-V*/DPO multimodal, *RLVR* visual, *grounding* espacial (IoU/GIoU), Decodificação Contrastiva Visual (*VCD*), algoritmos de fusão/poda de tokens (*ToMe*, *FastV*), recuperação visual *late interaction* (*ColPali*/*MaxSim*) e protocolos de avaliação livres de *shortcuts* textuais.

---

## 2. Escopo, Fronteiras e Voz Editorial

### Princípio de profundidade (zero resumos apressados)
Cada mecanismo estrutural recebe capítulo próprio e fôlego completo (**26 capítulos atômicos** de 10–15 min de leitura estimada de prosa, separados do tempo de prática), evitando compactar paradigmas distintos em um único capítulo panorâmico: *ViT* (`cap02`), *MAE* (`cap03`) e *DINOv2* (`cap04`) têm capítulos próprios; *InfoNCE*/hiperesfera (`cap05`), *CLIP* (`cap06`), *SigLIP* (`cap07`) e *modality gap*/codificadores híbridos (`cap08`) têm capítulos próprios; conectores (`cap09`), reamostradores (`cap10`), *AnyRes*/*NaViT* (`cap11`) e *2D/M-RoPE* (`cap12`) são tratados individualmente com provas e código executável.

### O que ENTRA em profundidade
- **Parte I — Representações Visuais para *Transformers* (`cap00`–`cap04`, 5 capítulos):** mapa multimodal e `micro_vlm`; imagens como tensores, convoluções 2D, equivariância à translação, *ResNet*/*ConvNeXt*; *Vision Transformer* (ViT), *patchification*, *Swin* e *register tokens*; *Masked Autoencoders* (MAE) assimétricos; autodestilação *DINO* e *DINOv2* (*centering*, *sharpening*, *iBOT*, KoLeo).
- **Parte II — Alinhamento Contrastivo Visão–Linguagem (`cap05`–`cap08`, 4 capítulos):** *InfoNCE* (prova da cota de informação mútua, alinhamento e uniformidade na hiperesfera $\mathbb{S}^{d-1}$); *CLIP* (*dual-encoder*, *zero-shot* e limites composicionais *MMVP*); *SigLIP* (perda sigmoide par a par, viés inicial negativo $b_0$ e algoritmo *chunked*); geometria do *modality gap* e codificadores visuais híbridos (*Cambrian-1*).
- **Parte III — Arquiteturas de VLMs Generativos e Resolução Dinâmica (`cap09`–`cap12`, 4 capítulos):** projetores MLP (*LLaVA*/*PaliGemma*) vs. atenção cruzada com portão (*Flamingo*); reamostradores (*BLIP-2 Q-Former*, *Perceiver Resampler*, *pixel unshuffle* $2\times 2$); resolução dinâmica (*AnyRes*/*dynamic tiling* e *NaViT*/*Patch n' Pack*); codificação posicional multimodal (*2D-RoPE* e *M-RoPE* 3D de *Qwen2-VL*/*Qwen2.5-VL*).
- **Parte IV — Multimodalidade Nativa (*Early-Fusion*) e Compreensão de Vídeo (`cap13`–`cap15`, 3 capítulos):** tokenização visual discreta (*VQ-VAE*, STE, *VQGAN* e *FSQ*); modelos *early-fusion* (*Chameleon*, *Emu3*, *Transfusion*) e estabilidade multimodal; compreensão de vídeo (*tubelets* 3D, *M-RoPE* temporal em segundos, *pooling* espaço-temporal e orçamento de *KV cache*).
- **Parte V — Treinamento, Adaptação Eficiente e Pós-Treinamento Multimodal (`cap16`–`cap19`, 4 capítulos):** estágios de pré-treino e *Visual Instruction Tuning* (SFT multimodal); adaptação eficiente (*CoOp*, *CoCoOp* e *LoRA* multimodal); alinhamento por preferências visuais (*RLHF-V* e DPO multimodal); raciocínio visual, OCR/gráficos, *RLVR* multimodal e *thinking with images*.
- **Parte VI — *Grounding* Espacial, Alucinação Visual e Engenharia de Inferência (`cap20`–`cap22`, 3 capítulos):** *grounding* espacial (*Pix2Seq*, *Grounding DINO*, IoU/GIoU/mAP, OCR denso e agentes GUI — *SeeClick*, *OSWorld*); alucinação visual (*language prior*, protocolo *POPE* e derivação da Decodificação Contrastiva Visual — *VCD*); eficiência e aceleração de inferência (*ToMe* *bipartite soft matching*, *FastV* com fórmula fechada de FLOPs e *prefix caching* visual).
- **Parte VII — Avaliação Científica, RAG Multimodal e Fronteiras *Omni* (`cap23`–`cap25`, 3 capítulos):** avaliação científica de VLMs (*MMMU*, *MathVista*, *MMVP*, *blind baselines* e sensibilidade visual par a par); RAG multimodal e recuperação visual direta de documentos (*ColPali* e operador *MaxSim*); modelos *omni* (áudio/*Whisper*, codecs neurais, síntese do volume e ponte para difusão/*Flow Matching*).

### O que FICA FORA (e para onde aponta na Estante)
- **Aprendizado Federado em VLMs (*FedVLM*), privacidade diferencial distribuída e treinamento descentralizado:** explicitamente fora de escopo por definição do usuário.
- **Teoria aprofundada de modelos generativos contínuos de imagem/vídeo (DDPM, *Score Matching*, SDEs, *Classifier-Free Guidance*, *Flow Matching* e *DiT*):** apenas ponte conceitual no `cap14` (*Transfusion*) e no `cap25`; tema reservado para o próximo volume dedicado da coletânea `inteligencia-artificial` (*Modelos Generativos: Difusão e Flow Matching*).
- **Visão computacional geométrica clássica pré-neural (calibração de câmeras, geometria epipolar, SLAM, reconstrução 3D NeRF/Gaussian Splatting) e *kernels* CUDA/Triton de baixo nível:** fora de escopo deste volume.
- **Revisão elementar de MLPs, SDPA 1D, AdamW, PPO/GRPO e DPO puramente textuais:** cobertos integralmente nos Volumes 01 (`fundamentos-dl-mlp`) e 03 (`transformers-llms`), referenciados diretamente quando estendidos ao domínio multimodal.

### Fio condutor, voz editorial e convenções narrativas
- **Fio condutor (projeto recorrente):** a construção progressiva e verificável de **`micro_vlm`** em PyTorch puro — conectando um mini-ViT com *patchification*, *2D-RoPE* e *register tokens*, alinhamento contrastivo *CLIP*/*SigLIP*, projetor MLP com *pixel unshuffle* $2\times 2$, recorte *AnyRes*, fusão com bloco *Decoder-Only* causal + *KV cache*, fusão/poda de tokens (*ToMe*/*FastV*) e decodificação contrastiva *VCD*, consolidado no Apêndice C — acompanhado de dois perfis numéricos fixos de referência:
  - **`micro-vlm-config`:** imagem $32 \times 32$, *patch* $P = 8$ ($N_v = 16$ *patches*), $d_v = 16$, $d = 32$, $H = 4$, $d_k = 8$ — para cálculos rastreados à mão;
  - **`perfil-vlm-7b`:** codificador visual estilo SigLIP/ViT-SO400M ($H_{\text{img}} = W_{\text{img}} = 384$, $P = 14$, $N_v = 729$ *patches*, $L_v = 27$, $d_v = 1152$, $H_v = 16$) conectado ao LLM 7B de referência do Vol. 03 ($L = 32$, $d = 4096$, $H = 32$, $H_{\text{kv}} = 8$, $d_{\text{ff}} = 14\,336$, $V = 128\,256$) com *spatial merge* $2\times 2$ quando aplicável — para contagens realistas de tokens, FLOPs e *KV cache*.
- **Pessoa do discurso e registro:** 1.ª pessoa do plural inclusiva (*“derivamos”*, *“demonstramos”*, *“inspecionamos”*) na exposição; imperativo direto e respeitoso em *checkpoints* e exercícios; tom acadêmico preciso e acolhedor ao autodidata.
- **Analogias centrais aprovadas (sempre com limites declarados no texto):**
  1. ***Patchification* no ViT como “mosaico de azulejos” que converte um plano 2D em uma frase de tokens:** útil para enxergar o mapa espacial $\to$ sequência, com limite explícito de que o *patch* preserva sinais contínuos de alta dimensão em vez de índices discretos de dicionário.
  2. **Alinhamento contrastivo na hiperesfera $\mathbb{S}^{d-1}$ como cargas elétricas com molas (atração entre pares positivos, repulsão uniforme entre negativos):** captura diretamente alinhamento e uniformidade, com limite explícito de que a distribuição real de legendas não é uniforme e gera o *modality gap*.
  3. ***Register tokens* e *Q-Former* como “quadro de rascunho” (*scratchpad*) dedicado fora da grade espacial de *patches*:** ilustra o armazenamento de estatísticas globais, com limite explícito de que seu papel emerge por otimização de gradiente e não por regras simbólicas fixas.
  4. **Decodificação Contrastiva Visual (*VCD*) como subtração de fundo (*background subtraction*) no espaço de *logits*:** esclarece o cancelamento do *language prior*, com limite explícito de que distorções severas da imagem podem alterar o suporte de tokens plausíveis, exigindo o corte adaptativo.
- **Analogias proibidas e armadilhas conceituais vedadas a todos os escritores:**
  - Jamais antropomorfizar o VLM (*“o modelo vê como o olho humano”*, *“o VLM entende a cena”*, *“ele alucina por preguiça”*). Use formulações rigorosas: *“o codificador extrai descritores espaciais”*, *“a distribuição condicional concentra massa no prior linguístico”*, *“o mapa de atenção atribui peso maior aos patches de fundo”*.
  - Jamais afirmar que *CLIP* ou *SigLIP* aprendem relações composicionais espaciais completas apenas por pareamento global imagem–legenda.
  - Jamais confundir *pixel unshuffle* / *pooling* espacial determinístico (sem perda de topologia 2D) com poda/descarte irreversível de tokens visuais.
  - Jamais apresentar *VCD* como solução universal sem custo: ela exige **duas passadas *forward*** paralelas (imagem original e imagem distorcida), dobrando o custo de inferência por token.

---

## 3. Identidade Visual na Estante (`book.yaml` + `assets/cover.jpg` e `assets/cover.svg`)

Paleta **Índigo Editorial** (distinta do Azul-Marinho do Vol. 01, do Bordô do Vol. 02 e do Verde-Floresta do Vol. 03), com todos os 5 tokens verificados computacionalmente acima de $8{,}11:1$ (nível WCAG AAA):

- **`cover_bg`:** `#262163` *(índigo profundo editorial da capa 3D na Estante)*
- **`cover_ink`:** `#f0f1fa` *(marfim azulado — contraste **$12{,}61:1$** sobre `cover_bg`)*
- **`cover_accent`:** `#c5ccfc` *(lavanda luminosa — contraste **$9{,}06:1$** sobre `cover_bg`)*
- **`accent_light`:** `#3730a3` *(acento no leitor em Claro **$9{,}27:1$** e Sépia **$8{,}11:1$**)*
- **`accent_dark`:** `#a9b6fc` *(acento no leitor em Escuro **$9{,}22:1$** sobre `--paper` e **$8{,}32:1$** sobre `--surface`)*
- **`cover_image` *(principal)*:** `"assets/cover.jpg"` *(arte editorial *full-bleed* 3:4 gerada via `image-generator`, **sem texto, letras ou números embutidos**, terço superior 38% e faixa inferior 12% limpos e escuros para máxima legibilidade da tipografia HTML do `BookCard3D`)*
- **`cover_svg` *(fallback vetorial)*:** `"assets/cover.svg"` *(arte geométrica minimalista complementar)*
- **Conceito da arte da capa (`assets/cover.jpg` / `assets/cover.svg`):** composição geométrica editorial estilo *MIT Press / Stripe Press* sobre fundo índigo profundo (`#262163`), representando uma grade de *patches* visuais 2D em perspectiva suave projetando-se por feixes luminosos em ouro pálido e lavanda sobre uma esfera de alinhamento multimodal e uma sequência de tokens — evocando a ponte visão $\to$ hiperesfera $\to$ linguagem — com 38% superiores e 12% inferiores calmos e escuros, sem qualquer texto embutido.

---

## 4. Arquitetura em 7 Partes, 26 Capítulos Atômicos e Grafo Acíclico Dirigido (DAG)

> **Regra anti-inversão:** Nenhum capítulo depende de um conceito introduzido em capítulo de número maior (`dep < cap`).

### Parte I (`parte-1`) — Representações Visuais para *Transformers*

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap00` | O mapa da jornada: dos LLMs à Inteligência Artificial Multimodal | 9 min | `—` | — | Ponte direta com `fundamentos-dl-mlp` e `transformers-llms`, mapa das 7 Partes (`mapa-livro.svg`), por que imagens/vídeo exigem novas arquiteturas, contratos de `micro_vlm` e 2 exercícios `guiding`. |
| `cap01` | Imagens como tensores, convoluções 2D e vieses indutivos espaciais | 13 min | `—` | `cap00` | Tensores `(C, H, W)`, convolução discreta 2D, **prova formal da equivariância à translação**, campo receptivo, *ResNet*/*ConvNeXt* e viés indutivo vs. escalabilidade + `timeline` + `chart`. |
| `cap02` | O *Vision Transformer* (ViT): *patchification*, atenção 2D e *registers* | 14 min | `—` | `cap01` | Equivalência *patchification* $\leftrightarrow$ convolução de *stride* $P$, custo $O(N_v^2 d)$, `[CLS]` vs. *pooling*, interpolação bicúbica 2D, *Swin Transformer* e ***register tokens*** (análogo visual dos *attention sinks*) + lab `vit-patch-grid-lab` + `codewalk` executável. |
| `cap03` | Aprendizado visual autossupervisionado: *Masked Autoencoders* (MAE) | 13 min | `—` | `cap02` | Redundância espacial de pixels vs. texto, mascaramento de 75%, arquitetura assimétrica codificador–decodificador do MAE, cálculo exato de ganho de FLOPs ($4\times$–$16\times$) e reconstrução de *patches* normalizados + `codewalk` executável. |
| `cap04` | Autodestilação visual e geometria semântica: DINO e DINOv2 | 14 min | `—` | `cap02` | Aluno–professor via EMA, *multi-crop*, **derivação matemática de *centering* + *sharpening*** contra colapso trivial, objetivo *iBOT* em *patches*, regularizador de entropia KoLeo e geometria densa de DINOv2 + `codewalk` executável. |

### Parte II (`parte-2`) — Alinhamento Contrastivo Visão–Linguagem

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap05` | Teoria da perda *InfoNCE*, alinhamento e uniformidade na hiperesfera | 14 min | `—` | `cap02` | Formulação matricial simétrica de *InfoNCE*, **prova formal da cota inferior de informação mútua** $I(X;Y) \ge \log B - \mathcal{L}_{\text{InfoNCE}}$, **decomposição assintótica em alinhamento e uniformidade em $\mathbb{S}^{d-1}$** e papel da temperatura $\tau$ + animação Manim `clip-hiperesfera` + lab `contrastive-sphere-lab`. |
| `cap06` | CLIP: pré-treino contrastivo em escala e transferência *zero-shot* | 13 min | `—` | `cap05` | Arquitetura *dual-encoder*, matriz de similaridade $B\times B$, classificação *zero-shot* e geometria de *prompt ensembling*, robustez a *distribution shift* e falhas composicionais (*CLIP-blind pairs* / MMVP) + `codewalk` executável. |
| `cap07` | SigLIP: perda sigmoide par a par e desacoplamento do tamanho do lote | 13 min | `—` | `cap06` | Gargalo de *AllGather* da *softmax* global no CLIP; derivação da **perda sigmoide par a par do SigLIP**, **prova do viés inicial negativo $b_0 \approx -10$** sob razão $1:(B-1)$ e algoritmo *chunked* de comunicação + `chart` + `codewalk` executável. |
| `cap08` | A geometria do *modality gap* e codificadores visuais híbridos | 13 min | `—` | `cap04`, `cap07` | **Análise geométrica e prova do *modality gap*** (efeito de cone na inicialização + preservação por $\tau$ na *InfoNCE*), impacto em recuperação cruzada e **codificadores híbridos / *Spatial Vision Aggregator* (*Cambrian-1*)** unindo SigLIP + DINOv2 + ConvNeXt + lab `modality-gap-lab`. |

### Parte III (`parte-3`) — Arquiteturas de VLMs Generativos e Resolução Dinâmica

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap09` | Conectores visão–linguagem: projetor MLP (*LLaVA*) vs. atenção cruzada (*Flamingo*) | 14 min | `—` | `cap08` | Fusão por prefixo de tokens (*LLaVA*, *PaliGemma*) vs. atenção cruzada intercalada com portão `tanh` zerado (*Flamingo*); análise formal de gradientes, custo de *KV cache* e *trade-offs* arquiteturais + `diagram` SVG `arquiteturas-vlm-conectores` + `codewalk` executável. |
| `cap10` | Reamostradores visuais: *Q-Former*, *Perceiver Resampler* e *pixel unshuffle* | 13 min | `—` | `cap09` | Gargalo do orçamento $N_v$; *BLIP-2 Q-Former* (consultas aprendíveis + ITC/ITG/ITM), *Perceiver Resampler* e ***pixel unshuffle* / *spatial merge* $2\times 2$** (*InternVL*/*Qwen2-VL*) reduzindo $N_v$ em $4\times$ sem destruir topologia local + `diagram` SVG + `chart` tokens vs. FLOPs. |
| `cap11` | Resolução dinâmica e proporções arbitrárias: *AnyRes* e *NaViT* | 14 min | `—` | `cap10` | Perda de OCR em redimensionamento fixo; ***AnyRes* / *dynamic tiling*** (otimização da grade $(g_h, g_w)$ + *thumbnail* global em *LLaVA-OneVision*/*InternVL*); ***NaViT* (*Patch n' Pack*)** com empacotamento bloco-diagonal e *embeddings* fatorados + lab `anyres-tiling-lab` + `codewalk` executável. |
| `cap12` | Codificação posicional multimodal: *2D-RoPE* e *M-RoPE* | 14 min | `—` | `cap11` | Quebra de localidade vertical no RoPE 1D; **derivação e prova de invariância relativa 2D do *2D-RoPE*** $(\Delta y, \Delta x)$; ***Multimodal RoPE* (M-RoPE)** em triplas $(t, h, w)$ (*Qwen2-VL*/*Qwen2.5-VL*) colapsando para RoPE 1D em texto + animação Manim `mrope-3d` + lab `mrope-2d-lab`. |

### Parte IV (`parte-4`) — Multimodalidade Nativa (*Early-Fusion*) e Compreensão de Vídeo

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap13` | Tokenização visual discreta: VQ-VAE, VQGAN e *Finite Scalar Quantization* (FSQ) | 14 min | `—` | `cap02` | Quantização vetorial discreta, ***Straight-Through Estimator* (STE)**, perda de *codebook* e *commitment*, colapso de código, perda perceptual/GAN (*VQGAN*) e **FSQ** eliminando *codebook* por arredondamento escalar em hipercubo finito + lab `vq-fsq-lab` + `codewalk` executável. |
| `cap14` | Modelos nativamente multimodais (*Early-Fusion*): *Chameleon*, *Emu3* e *Transfusion* | 13 min | `—` | `cap12`, `cap13` | Sequência unificada *any-to-any* de tokens discretos (*Chameleon*, *Emu3*), instabilidade de norma entre modalidades (*QK-Norm* + *z-loss*), e paradigma híbrido ***Transfusion*** (atenção causal em texto + bidirecional/difusão em blocos de imagem) + `diagram` SVG `early-fusion-vs-late`. |
| `cap15` | Compreensão de vídeo: amostragem temporal, *tubelets* 3D e orçamento de contexto | 13 min | `—` | `cap12` | Explosão de tokens $F \cdot N_v$, *tubelets* 3D ($2\times 14\times 14$), amostragem dinâmica com M-RoPE em segundos reais (*Qwen2.5-VL*), *pooling* espaço-temporal e orçamento exato de *KV cache* e *prefill* para vídeo longo + `chart` + `codewalk` executável. |

### Parte V (`parte-5`) — Treinamento, Adaptação Eficiente e Pós-Treinamento Multimodal

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap16` | Estágios de pré-treino multimodal e *Visual Instruction Tuning* | 13 min | `—` | `cap11` | Receita em estágios (alinhamento de projetor $\to$ pré-treino alta resolução/intercalado $\to$ SFT multimodal com mascaramento de perda nas respostas), taxas de aprendizado diferenciais ($\eta_{\text{vit}} \ll \eta_{\text{proj}}$) e equilíbrio de dados texto/visão + `diagram` Mermaid `cap16-diag-estagios-vlm`. |
| `cap17` | Adaptação eficiente em VLMs: *Prompt Tuning* (*CoOp*/*CoCoOp*) e *LoRA* multimodal | 13 min | `—` | `cap06`, `cap16` | *Context Optimization* (*CoOp*) com vetores contínuos aprendíveis, sobreajuste a classes base e condicionamento por imagem (*CoCoOp* via *Meta-Net*); *LoRA* multimodal (LLM vs. projetor vs. ViT) com análise de parâmetros e memória + `codewalk` executável. |
| `cap18` | Alinhamento por preferências visuais: *RLHF-V* e DPO multimodal | 14 min | `—` | `cap16` | Infidelidade visual após SFT; *RLHF-V* com ponderação de segmentos corrigidos, DPO multimodal com negativos visuais difíceis, *likelihood displacement* visual (o modelo ignorando a imagem) e termos auxiliares de ancoragem + lab `vlm-alignment-lab` + `codewalk` executável. |
| `cap19` | Raciocínio multimodal, leitura de gráficos/OCR e *RLVR* visual | 13 min | `—` | `cap18` | Percepção explícita $\to$ raciocínio simbólico em geometria/gráficos/tabelas, *RLVR* com GRPO sobre problemas visuais verificáveis e *thinking with images* (recorte ativo, *zoom* iterativo e execução de código sobre a imagem) + `diagram` Mermaid `cap19-diag-raciocinio-visual`. |

### Parte VI (`parte-6`) — *Grounding* Espacial, Alucinação Visual e Engenharia de Inferência

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap20` | *Grounding* espacial, detecção aberta, OCR denso e agentes GUI | 14 min | `—` | `cap12`, `cap16` | Coordenadas discretizadas em *bins* (*Pix2Seq*, *Qwen2.5-VL*), detecção aberta (*Grounding DINO*), **derivação exata de IoU, GIoU e mAP**, OCR denso *end-to-end* e agentes GUI (*SeeClick*, *OSWorld*) + lab `spatial-grounding-lab` + `codewalk` executável. |
| `cap21` | Alucinação visual: *language priors*, *POPE* e Decodificação Contrastiva Visual (*VCD*) | 14 min | `—` | `cap18` | Conflito probabilístico *language prior* vs. evidência visual, sondagem *POPE* (*random*/*popular*/*adversarial*), e **derivação completa do *VCD*** com restrição de plausibilidade adaptativa e custo de 2 passadas *forward* + lab `vcd-hallucination-lab` + `chart`. |
| `cap22` | Eficiência e inferência multimodal: fusão e poda de tokens (*ToMe* e *FastV*) | 14 min | `—` | `cap10`, `cap15` | Dominância do *prefill* visual na TTFT; ***Token Merging* (*ToMe*)** por *bipartite soft matching* em $O(N_v)$; ***FastV*** (colapso da atenção visual após a Camada 2 e **prova da fórmula fechada de redução de FLOPs**); *prefix caching* visual + animação Manim `token-pruning-vlm` + lab `vlm-token-budget-lab` + `chart`. |

### Parte VII (`parte-7`) — Avaliação Científica, RAG Multimodal e Fronteiras *Omni*

| ID | Capítulo | Tempo Est. | Perfil (*override*) | Depende de | Ideia Central / Entrega do Capítulo |
|---|---|---:|---|---|---|
| `cap23` | Avaliação científica de VLMs: *benchmarks*, *shortcuts* textuais e pares contrastivos | 13 min | `—` | `cap20`, `cap21` | *MMMU*, *MathVista*, *MMVP*, *POPE* e *OSWorld*; **o problema dos *shortcuts* textuais (*blind baselines*)** e métricas de ganho visual líquido / sensibilidade visual par a par + `chart` + `codewalk` executável. |
| `cap24` | RAG multimodal e recuperação visual de documentos (*ColPali* e *MaxSim*) | 13 min | `—` | `cap06`, `cap10` | Limites do *pipeline* OCR + *chunking* em PDFs densos; **recuperação visual direta (*ColPali*)** com representações *multi-vector* em *patches* e **operador *late interaction* *MaxSim*** (complexidade, quantização binária e contraste com *bi-encoder* global) + `diagram` SVG `rag-multimodal-colpali` + `codewalk` executável. |
| `cap25` | Fronteiras da IA multimodal: modelos *Omni* (áudio, visão, texto) e síntese da jornada | 13 min | `—` | `cap14`, `cap22`, `cap24` | Extensão a áudio nativo (*log-Mel* + *Whisper* e codecs discretos *full-duplex*), unificação percepção + geração (*Transfusion* e ponte para Difusão/*Flow Matching*), desafios em aberto (3D/memória episódica/segurança) e síntese integradora do volume + `diagram` SVG `arquitetura-omni`. |

### Apêndices Planejados (`appendices[]` em `book.yaml`)

| ID | Rótulo | Título | Conteúdo |
|---|---|---|---|
| `apendice-a` | Apêndice A | Notação Unificada, *Shapes* Multimodais e Formulário | 100% compatível com os Vols. 01 e 03, estendido para `(B, C, H, W)`, `(B, N_v, d_v)`, *AnyRes*, *2D/M-RoPE*, *InfoNCE*/*SigLIP*, VQ-VAE/FSQ, IoU/GIoU, VCD, *FastV* e *MaxSim*. |
| `apendice-b` | Apêndice B | Glossário Técnico Bilíngue (PT-BR / EN), Siglas e Bibliografia Completa | Glossário operacional com 1.ª ocorrência nos 26 capítulos, tabela de siglas e bloco `references` com `include_all: true`. |
| `apendice-c` | Apêndice C | Implementação de Referência: `micro_vlm` em PyTorch Puro | Código executável completo e modular integrando mini-ViT (*patchification*, *2D-RoPE*, *registers*), alinhamento *CLIP*/*SigLIP*, projetor MLP + *pixel unshuffle* $2\times 2$, *AnyRes*, bloco *Decoder-Only* + *KV cache*, *ToMe*/*FastV* e decodificação *VCD*, validado em `verification/apendice_c_verify.py`. |

---

## 5. Convenções Terminológicas, de Unidades e Técnicas

### 5.1 Bloco Universal *(obrigatório)*
- **Terminologia e termos estrangeiros:** termos técnicos consagrados em inglês aparecem em *itálico* na prosa (*patch*, *patchification*, *dual-encoder*, *modality gap*, *zero-shot*, *tiling*, *thumbnail*, *tubelet*, *codebook*, *early-fusion*, *grounding*, *language prior*, *late interaction*, *blind baseline*).
- **Siglas oficiais (expansão obrigatória na 1.ª ocorrência):** Modelo Visão-Linguagem (*Vision-Language Model*, VLM), *Vision Transformer* (ViT), Rede Neural Convolucional (*Convolutional Neural Network*, CNN), *Masked Autoencoder* (MAE), Média Móvel Exponencial (*Exponential Moving Average*, EMA), *Information Noise-Contrastive Estimation* (InfoNCE), *Contrastive Language-Image Pre-training* (CLIP), *Sigmoid Loss for Language-Image Pre-Training* (SigLIP), *Querying Transformer* (Q-Former), *Image-Text Contrastive* (ITC), *Image-Text Generation* (ITG), *Image-Text Matching* (ITM), *Native Resolution ViT* (NaViT), *Multimodal Rotary Position Embedding* (M-RoPE), *Vector Quantized Variational Autoencoder* (VQ-VAE), *Straight-Through Estimator* (STE), *Finite Scalar Quantization* (FSQ), *Context Optimization* (CoOp), *Conditional Context Optimization* (CoCoOp), *Intersection over Union* (IoU), *Generalized IoU* (GIoU), *mean Average Precision* (mAP), *Optical Character Recognition* (OCR), Interface Gráfica de Usuário (*Graphical User Interface*, GUI), *Polling-based Object Probing Evaluation* (POPE), *Visual Contrastive Decoding* (VCD), *Token Merging* (ToMe), além das siglas herdadas dos Vols. 01 e 03 (MLP, LLM, SDPA, GQA, RoPE, FLOPs, KV cache, SFT, LoRA, RLHF, DPO, GRPO, RLVR, RAG).
- **Unidades, escalas e padrão numérico PT-BR:** logaritmos naturais ($\ln$, escrito $\log$) em *nats* (e $\log_2$ em *bits* quando explicitado); ângulos em radianos; resoluções em pixels ($H \times W$); vírgula decimal na prosa e tabelas PT-BR (`0,95`, com chaves em KaTeX `$0{,}95$`), ponto decimal restrito a código Python e dados estruturados.
- **Prefixo obrigatório de IDs:** todo bloco com `id` recebe prefixo do documento (`capXX-...`, `apendice-a-...`), garantindo zero colisão entre ondas paralelas.

| Termo / Sigla / Símbolo | Significado adotado no livro | Escopo / Observação |
|---|---|---|
| $\mathbf{I} \in \mathbb{R}^{C \times H \times W}$ | Imagem de entrada com $C$ canais, altura $H$ e largura $W$ | Global |
| $P,\; H_p,\; W_p,\; N_v$ | Tamanho do *patch* ($P\times P$), grade $H_p = H/P$, $W_p = W/P$, total de tokens visuais $N_v = H_p W_p$ | Global |
| $d_v,\; d$ | Dimensão do codificador visual e dimensão do fluxo residual do LLM | Global |
| $\mathbf{u}_i,\; \mathbf{v}_i \in \mathbb{S}^{d_c - 1}$ | *Embeddings* unitários ($\|\cdot\|_2 = 1$) de imagem e texto no espaço contrastivo | Parte II |
| $\tau,\; t = 1/\tau,\; b$ | Temperatura contrastiva, escala *logit* aprendível e viés par a par (*SigLIP*) | Parte II |
| $M,\; s$ | Número de tokens visuais após reamostragem (*Q-Former*) e fator de *spatial merge* ($s = 2 \implies 4\times$) | Parte III em diante |
| $\mathbf{R}_{(t, h, w)}$ | Matriz de rotação *M-RoPE* indexada por tempo $t$, linha $h$ e coluna $w$ | Parte III em diante |
| $\mathcal{C} = \{\mathbf{e}_k\}_{k=1}^K$ | *Codebook* visual discreto de tamanho $K$ (*VQ-VAE*/*VQGAN*) | Parte IV |
| $F,\; N_{\text{vid}}$ | Número de quadros amostrados e total de tokens visuais de vídeo | Parte IV em diante |
| $\mathbf{b} = (x_1, y_1, x_2, y_2)$ | Caixa delimitadora (*bounding box*) espacial em coordenadas normalizadas ou absolutas | Parte VI |
| $\alpha_{\text{VCD}},\; \beta_{\text{VCD}}$ | Intensidade contrastiva e limiar de plausibilidade adaptativa no *VCD* | Parte VI |

### 5.2 Bloco STEM e Código *(obrigatório neste volume)*
- **Notação matemática e *shapes*:** 100% compatível com o Apêndice A de `fundamentos-dl-mlp` e `transformers-llms` — imagens em `(B, C, H, W)`, sequências de *patches* em `(B, N_v, d_v)`, projeções multimodais em `(B, N_v + N_t, d)`, vídeo em `(B, F, C, H, W)`, *unembedding* $\mathbf{W}_U \in \mathbb{R}^{V \times d}$ com $\mathbf{Z} = \mathbf{H}\mathbf{W}_U^\top$.
- **Linguagem de `codewalk`:** Python 3.9+ / PyTorch (`torch` 2.8.0) e NumPy (`numpy` 2.0.2) puros (sem *union types* `X | Y` de Python 3.10+ — usar `typing.Optional`/`Tuple`/`List`).
- ***Runner* de verificação computacional (`books/vlms-multimodal/verification/`):** `python` (`python3` 3.9.6 + `numpy` 2.0.2 + `torch` 2.8.0 em CPU). Cada capítulo técnico `cap01`–`cap25` e `apendice-c` tem script persistente validando 100% dos cálculos, gráficos `chart`, soluções de exercícios e `codewalk` com `executable: true`.
- **Ambiente de mídia verificado:** Manim Community (`/Users/standard/.local/bin/manim`) + `ffmpeg` (`/opt/homebrew/bin/ffmpeg`), textos em `Text`/`MarkupText` (Pango, sem `pdflatex`) sobre palco `#1a1f1d`.

---

## 6. Contratos Congelados de Mídia Viva, Editorial e Dados (21 Blocos Atômicos)

> **Contrato paralelo:** o **Escritor** referencia exclusivamente IDs, caminhos em `assets/`, *widgets* e `props` desta seção; o **Construtor de Mídia** implementa exatamente os contratos abaixo. Em todo bloco `chart`, a unidade vai integrada a `y_label` (sem `y_unit` longo que corte o eixo Y) e rótulos de `annotations` curtos sem colisão.

### 6.1 Diagramas (`diagram` — 9 diagramas: 7 `svg_asset` + 2 `mermaid`)

| ID do Bloco | Capítulo | `engine` | `src` / `source` inline | O que deve mostrar (zero *split-attention*) |
|---|---|---|---|---|
| `cap00-diag-mapa-livro` | `cap00` | `svg_asset` | `assets/diagrams/mapa-livro.svg` | Mapa das 7 Partes (`cap00`–`cap25`) conectando Representação Visual $\to$ Alinhamento Contrastivo $\to$ Arquiteturas VLMs $\to$ *Early-Fusion*/Vídeo $\to$ Pós-Treino $\to$ *Grounding*/Alucinação/Eficiência $\to$ Avaliação/RAG/*Omni*. |
| `cap04-diag-dino-colapso` | `cap04` | `svg_asset` | `assets/diagrams/dino-centering-sharpening.svg` | Ciclo aluno–professor EMA do *DINO*/*DINOv2* mostrando visões globais/locais e o equilíbrio entre *centering* (impede colapso em 1 modo) e *sharpening* (impede colapso uniforme). |
| `cap09-diag-conectores-vlm` | `cap09` | `svg_asset` | `assets/diagrams/arquiteturas-vlm-conectores.svg` | Comparação lado a lado: (a) fusão por prefixo com projetor MLP (*LLaVA*/*PaliGemma*) e (b) atenção cruzada intercalada com portão `tanh` (*Flamingo*), destacando fluxo de gradientes e *KV cache*. |
| `cap10-diag-compressao-tokens` | `cap10` | `svg_asset` | `assets/diagrams/compressao-tokens-visuais.svg` | Comparação dos 3 compressores de tokens visuais: *Q-Former* ($N_v \to M$ consultas), *Perceiver Resampler* e *pixel unshuffle* $2\times 2$ ($N_v \to N_v/4$, preservando vizinhança 2D). |
| `cap14-diag-early-fusion` | `cap14` | `svg_asset` | `assets/diagrams/early-fusion-vs-late.svg` | Contraste entre VLM modular (*late-fusion* com codificador contínuo), *early-fusion* discreto puro (*Chameleon*/*Emu3*) e *Transfusion* (máscara causal em texto + atenção bidirecional em blocos de imagem). |
| `cap16-diag-estagios-vlm` | `cap16` | `mermaid` | `source` Mermaid inline (`flowchart TD`) | Fluxo dos 3 estágios de treinamento de VLM (Estágio 1: conector; Estágio 2: pré-treino alta resolução; Estágio 3: *Visual Instruction Tuning* com mascaramento de perda), indicando quais módulos ficam congelados/descongelados. |
| `cap19-diag-raciocinio-visual` | `cap19` | `mermaid` | `source` Mermaid inline (`flowchart TD`) | Fluxo comparando resposta direta, *Chain-of-Thought* visual e ciclo iterativo *thinking with images* (recorte/*zoom*/Python $\to$ nova evidência visual $\to$ verificação RLVR). |
| `cap24-diag-rag-colpali` | `cap24` | `svg_asset` | `assets/diagrams/rag-multimodal-colpali.svg` | Contraste direto entre *pipeline* tradicional (PDF $\to$ OCR $\to$ *chunking* $\to$ vetor único) e *ColPali* (página como imagem $\to$ VLM $\to$ matriz de *patches* $\to$ interação tardia *MaxSim*). |
| `cap25-diag-arquitetura-omni` | `cap25` | `svg_asset` | `assets/diagrams/arquitetura-omni.svg` | Arquitetura *Omni* unificada integrando codificadores de imagem/vídeo, áudio (*log-Mel*/*Whisper* + codecs discretos) e texto no mesmo fluxo residual, com saídas multimodais e ponte para difusão/*Flow Matching*. |

### 6.2 Laboratórios Interativos React (`interactive_lab` — 10 *widgets* novos em `app/src/widgets/vlms-multimodal/`)

| ID do Bloco | Capítulo | `widget` (Registry ID) | Contrato de `props` (Zod `.strict()`) | Controles interativos |
|---|---|---|---|---|
| `cap02-lab-vit-patch` | `cap02` | `vit-patch-grid-lab` | `{ imageSize: number, patchSize: number, numRegisters: number }` | *Sliders* de resolução $H \in [112, 896]$, *patch* $P \in \{8, 14, 16, 32\}$ e *register tokens* $R \in [0, 8]$; grade 2D SVG sobre cena geométrica, contagem exata $N_v$, FLOPs de autoatenção $O(N_v^2 d)$ e mapa de atenção com/sem *registers* absorvendo artefatos de fundo. |
| `cap05-lab-contrastive-sphere` | `cap05` | `contrastive-sphere-lab` | `{ temperature: number, alignmentSpread: number, batchSize: number }` | Círculo unitário $\mathbb{S}^1$ interativo com pares imagem–texto, *sliders* de $\tau \in [0{,}01, 1{,}0]$, dispersão de alinhamento e tamanho do lote $B$; calcula ao vivo *InfoNCE*, cota inferior de informação mútua $\log B - \mathcal{L}$, métricas de alinhamento e uniformidade e matriz de similaridade. |
| `cap08-lab-modality-gap` | `cap08` | `modality-gap-lab` | `{ gapAngleDeg: number, temperature: number, shiftAlign: boolean }` | Visualização 2D dos dois cones disjuntos (imagens vs. textos) na circunferência unitária; *slider* do ângulo de separação do *modality gap*, temperatura $\tau$ e *toggle* de centralização pós-hoc; exibe distância média intra vs. intermodal e recuperação top-1 antes/depois do fechamento parcial do hiato. |
| `cap11-lab-anyres-tiling` | `cap11` | `anyres-tiling-lab` | `{ imgWidth: number, imgHeight: number, tileSize: number, maxTiles: number }` | *Sliders* de largura e altura da imagem (presets: `Documento A4`, `Panorâmica 21:9`, `Captura 16:9`, `Quadrada`), tamanho de *tile* (`336` / `384` / `448`) e orçamento `maxTiles`; escolhe automaticamente a grade ótima $(g_h, g_w)$ de *AnyRes*, exibe recorte + *thumbnail* global, pixels desperdiçados (*padding*), e compara tokens com redimensionamento fixo e *NaViT*. |
| `cap12-lab-mrope-2d` | `cap12` | `mrope-2d-lab` | `{ rowA: number, colA: number, rowB: number, colB: number, mode: "rope1d" \| "rope2d" }` | Grade 2D $6 \times 6$ clicável para escolher dois *patches* $A=(h_A, w_A)$ e $B=(h_B, w_B)$ e alternar entre **RoPE 1D** (linearizado) e **2D-RoPE**; exibe planos de fase $(h, w)$, distância de atenção e prova interativa de por que no RoPE 1D o vizinho logo abaixo salta distância $W$, enquanto no 2D-RoPE apenas o eixo vertical gira! |
| `cap13-lab-vq-fsq` | `cap13` | `vq-fsq-lab` | `{ method: "vq" \| "fsq", levels: number, codebookCollapse: boolean }` | Plano latente 2D interativo comparando **VQ-VAE** (centróides de Voronoi, taxa de utilização do *codebook* e simulação de colapso) vs. **FSQ** (grade cartesiana fixa $L_1 \times L_2$ via arredondamento `round(tanh(z))` com utilização próxima de 100% e zero *commitment loss*). |
| `cap18-lab-vlm-alignment` | `cap18` | `vlm-alignment-lab` | `{ beta: number, segmentWeight: number, visualMargin: number }` | Explora DPO multimodal e *RLHF-V*: *sliders* de $\beta$, peso de tokens corrigidos ($w_{\text{corr}}$) e margem visual $\Delta_{\text{vis}}$; mostra perda, peso do gradiente e alerta visual quando um par mal construído induz *likelihood displacement* visual (o modelo reduzindo sensibilidade à imagem!). |
| `cap20-lab-spatial-grounding` | `cap20` | `spatial-grounding-lab` | `{ predX: number, predY: number, predW: number, predH: number, numBins: number }` | Tela interativa 2D com caixa alvo fixa (*ground truth*) e *sliders* da caixa predita + resolução de discretização em *bins* (`100` vs. `1000`, estilo *Pix2Seq*/*Qwen2.5-VL*); exibe interseção, união, menor caixa envolvente $C$, **IoU** e **GIoU** ao vivo (mostrando por que GIoU mantém gradiente útil mesmo quando $\text{IoU} = 0$!). |
| `cap21-lab-vcd` | `cap21` | `vcd-hallucination-lab` | `{ alpha: number, betaCutoff: number, priorStrength: number }` | Simulador interativo de **Decodificação Contrastiva Visual (VCD)** sobre uma cena ambígua (ex.: cozinha sem “micro-ondas”, onde o *language prior* sugere “micro-ondas”): *sliders* de $\alpha$, corte adaptativo $\beta_{\text{VCD}}$ e força do *prior*; exibe barras comparando $p(y|I)$, $p(y|I')$ (imagem ruidosa) e $p_{\text{VCD}}$, demonstrando o cancelamento da alucinação e o papel do corte adaptativo! |
| `cap22-lab-vlm-token-budget` | `cap22` | `vlm-token-budget-lab` | `{ numFrames: number, patchTokens: number, mergeFactor: number, fastvKeepRatio: number }` | Calculadora visual interativa de orçamento de tokens e FLOPs no `perfil-vlm-7b`: *sliders* de quadros $F \in [1, 64]$, *patches* por quadro, fator de *spatial merge* ($1\times$ vs. $2\times 2$) e taxa mantida no *FastV* após Camada 2; mostra barras de *prefill* (TFLOPs), memória de *KV cache* (GiB) e economia real camada a camada! |

### 6.3 Animações Manim (`animation`, `engine: "manim_video"` — 3 animações 720p sobre `#1a1f1d`)

| ID do Bloco | Capítulo | `src` (+ `.webm`) | `poster` | Transformação visual + 3 marcos (`steps`) |
|---|---|---|---|---|
| `cap05-anim-clip-hiperesfera` | `cap05` | `assets/animations/clip-hiperesfera.mp4` | `assets/animations/clip-hiperesfera-poster.png` | Projeção de 4 pares imagem–texto sobre $\mathbb{S}^1$: estado inicial aleatório $\to$ passos de *InfoNCE* aproximando pares positivos (alinhamento) e espalhando negativos (uniformidade) $\to$ matriz de similaridade $4\times 4$ concentrando massa na diagonal com $\tau$ decrescente. |
| `cap12-anim-mrope-3d` | `cap12` | `assets/animations/mrope-3d.mp4` | `assets/animations/mrope-3d-poster.png` | Comparação visual de indexação posicional: sequência 1D quebrando vizinhança vertical numa imagem $3\times 3$ $\to$ decomposição *M-RoPE* em triplas $(t, h, w)$ rotacionando independentemente planos de altura, largura e tempo $\to$ colapso suave para RoPE 1D nos tokens de texto subsequentes. |
| `cap22-anim-token-pruning` | `cap22` | `assets/animations/token-pruning-vlm.mp4` | `assets/animations/token-pruning-vlm-poster.png` | Grade de *patches* de uma cena entrando no VLM: *ToMe* emparelhando e fundindo *patches* redundantes de fundo em camadas do ViT $\to$ Camadas 1–2 do LLM transferindo informação visual aos tokens de texto $\to$ *FastV* podando 50% dos tokens visuais de baixa atenção na Camada 2 com queda quadrática de custo! |

### 6.4 Cronologias e Gráficos Declarativos (`timeline` e `chart` — 1 `timeline` + 6 `chart`)

| ID do Bloco | Capítulo | Bloco | Escopo & Fonte verificada (`cite` / `verification/`) |
|---|---|---|---|
| `cap01-timeline-visao-vlms` | `cap01` | `timeline` | 8 marcos (`2015`–`2025`): ResNet (`2015`), ViT (`2020`), CLIP (`2021`), MAE & Flamingo (`2022`), BLIP-2, SigLIP, DINOv2 & LLaVA (`2023`), Chameleon & Qwen2-VL (`2024`), Qwen2.5-VL (`2025`) — todos com `cite` verificados em `references.yaml`. |
| `cap01-chart-campo-receptivo` | `cap01` | `chart` | `kind: line`, crescimento linear do campo receptivo $R_\ell = 1 + 2\ell$ em convoluções $3\times 3$ vs. alcance global imediato ($H = 224$) da autoatenção em ViT (cálculo exato em `verification/cap01_verify.py`). |
| `cap07-chart-clip-vs-siglip` | `cap07` | `chart` | `kind: line`, entropia/perda inicial do *SigLIP* em função do viés inicial $b_0 \in [-14, 0]$ para lotes $B \in \{1024, 8192, 32768\}$, evidenciando o mínimo analítico próximo de $b_0 \approx -\log(B - 1)$ (verificado em `verification/cap07_verify.py`). |
| `cap10-chart-tokens-flops` | `cap10` | `chart` | `kind: bar`, orçamento de tokens visuais e GFLOPs de *prefill* no `perfil-vlm-7b` comparando bruto ($729$ tokens), *spatial merge* $2\times 2$ ($196$), *Q-Former* ($32$) e *AnyRes* 4 tiles + *merge* ($980$) (verificado em `verification/cap10_verify.py`). |
| `cap15-chart-video-kv` | `cap15` | `chart` | `kind: line`, memória de *KV cache* (GiB em `BF16`, `perfil-vlm-7b` GQA-8) vs. duração do vídeo ($1$ a $30$ minutos a $1\text{ fps}$) comparando sem compressão ($729$ tok/s), *spatial merge* $2\times 2$ ($196$ tok/s) e *tubelets* 3D + *merge* ($98$ tok/s) (verificado em `verification/cap15_verify.py`). |
| `cap22-chart-fastv-flops` | `cap22` | `chart` | `kind: line`, fração de FLOPs totais do LLM retida em função da razão de poda $R \in [0\%, 80\%]$ no *FastV* para $K \in \{2, 4, 8\}$ (fórmula fechada de `[@chen2024fastv]` verificada em `verification/cap22_verify.py`). |
| `cap23-chart-blind-baseline` | `cap23` | `chart` | `kind: bar`, modelo analítico/ilustrativo comparando acurácia bruta vs. *blind baseline* (sem imagem) vs. acurácia pareada de sensibilidade visual em 4 perfis de *benchmark* (rotulado como cálculo sintético verificado em `verification/cap23_verify.py`, fundamentado na metodologia de `[@tong2024mmvp]`). |

---

## 7. Estratégia de Exercícios, Verificação e Plano de Ondas Paralelas

- **Exercícios graduados (`academico`):** `cap00` com 2 `guiding` (sem `number`/`hint`/`solution`); `cap01` com 5 regulares (`warmup`, `fading`, `application`, `diagnosis`, `proof`, sem `interleaved`); `cap02`–`cap25` com **5 exercícios regulares por capítulo** (sempre com `interleaved` e soluções completas em 4 partes `strategy`, `steps`, `sanity_check`, `insight` + `verified_by`).
- **Verificação computacional (`verification/`):** `python3` 3.9.6 + `numpy` 2.0.2 + `torch` 2.8.0 (CPU) validando 100% dos cálculos, `chart`, exemplos, soluções e blocos `codewalk` com `executable: true`.
- **Ondas Paralelas na *worktree* `book/vlms-multimodal`:**
  - **Onda 1:** Parte I (`cap00`–`cap04`) + capa `cover.jpg`/`cover.svg` + 7 SVGs + 3 animações Manim.
  - **Onda 2:** Parte II (`cap05`–`cap08`) + 4 *labs* (`vit-patch-grid-lab`, `contrastive-sphere-lab`, `modality-gap-lab`, `anyres-tiling-lab`).
  - **Onda 3:** Partes III–IV (`cap09`–`cap15`) + 3 *labs* (`mrope-2d-lab`, `vq-fsq-lab`, `vlm-alignment-lab`).
  - **Onda 4:** Partes V–VI (`cap16`–`cap22`) + 3 *labs* (`spatial-grounding-lab`, `vcd-hallucination-lab`, `vlm-token-budget-lab`).
  - **Onda 5:** Parte VII (`cap23`–`cap25`) + Apêndices A, B, C (`micro_vlm` executável).
  - **Fases 2–4:** Gate Técnico completo + Banca Tripla paralela (inspeção visual real na porta Vite dedicada `5175`) + correções + liberação `v1.0`.

---

## 8. Bibliografia Verificada Inicial (`references.yaml`)

**53 fontes primárias verificadas** (títulos, autores, anos e arXiv IDs/URLs conferidos na Fase 0) gravadas em `books/vlms-multimodal/references.yaml`:
- **Representações Visuais:** `[@he2016resnet]`, `[@dosovitskiy2021vit]`, `[@liu2021swin]`, `[@caron2021dino]`, `[@liu2022convnext]`, `[@he2022mae]`, `[@oquab2023dinov2]`, `[@darcet2023registers]`.
- **Alinhamento Contrastivo e Codificadores Híbridos:** `[@oord2018cpc]`, `[@wang2020alignment]`, `[@radford2021clip]`, `[@liang2022modalitygap]`, `[@zhai2023siglip]`, `[@tong2024cambrian1]`.
- **Arquiteturas VLMs, Resolução Dinâmica e Posição:** `[@vaswani2017attention]`, `[@su2021roformer]`, `[@alayrac2022flamingo]`, `[@li2023blip2]`, `[@liu2023llava]`, `[@liu2023llava15]`, `[@dehghani2023navit]`, `[@chen2024internvl]`, `[@heo2024rope2d]`, `[@beyer2024paligemma]`, `[@li2024llavaonevision]`, `[@wang2024qwen2vl]`, `[@bai2025qwen25vl]`.
- **Tokenização Visual Discreta & *Early-Fusion*:** `[@oord2017vqvae]`, `[@esser2021vqgan]`, `[@mentzer2023fsq]`, `[@chameleon2024]`, `[@zhou2024transfusion]`, `[@wang2024emu3]`.
- **Adaptação, Alinhamento e Raciocínio Multimodal:** `[@hu2022lora]`, `[@zhou2022coop]`, `[@zhou2022cocoop]`, `[@rafailov2023dpo]`, `[@yu2024rlhfv]`, `[@shao2024deepseekmath]`, `[@deepseek2025r1]`.
- ***Grounding*, Alucinação, Eficiência, Avaliação, RAG Multimodal & *Omni*:** `[@chen2022pix2seq]`, `[@bolya2023tome]`, `[@radford2023whisper]`, `[@liu2024groundingdino]`, `[@li2023pope]`, `[@lu2024mathvista]`, `[@yue2024mmmu]`, `[@leng2024vcd]`, `[@tong2024mmvp]`, `[@cheng2024seeclick]`, `[@chen2024fastv]`, `[@xie2024osworld]`, `[@faysse2024colpali]`.

---

## 9. Checklist de Aprovação Humana (Fase 0)

- [ ] Metadados de `book.yaml` (`slug: vlms-multimodal`, `volume: "04"`, `collection: inteligencia-artificial`, `collection_order: 3`, `related_books: ["fundamentos-dl-mlp", "transformers-llms"]`, `profile: academico`) e registro inicial em `CATALOG.md` verificados.
- [ ] Escopo *in/out* (sem aprendizado federado; difusão/*Flow Matching* reservados ao próximo volume), pré-requisitos e fio condutor (`micro_vlm` em PyTorch puro) aprovados.
- [ ] Identidade visual Índigo Editorial (`#262163` / `#f0f1fa` / `#c5ccfc` / `#3730a3` / `#a9b6fc`, contraste $\ge 8{,}11:1$) e conceito da capa (`cover.jpg` + `cover.svg`) aprovados.
- [ ] DAG de 7 Partes · 26 Capítulos (`cap00`–`cap25`) + 3 Apêndices validado com zero inversões pedagógicas.
- [ ] Contratos de mídia (9 diagramas, 10 *labs* interativos React, 3 animações Manim, 1 `timeline` e 6 `chart`) e `references.yaml` inicial aprovados.
- [x] **Aprovação explícita do usuário registrada para disparar a Fase 1 (`2026-12-03`).**
