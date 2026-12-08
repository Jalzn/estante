# Design System Editorial Slate-Blue, Kit de *Widgets* e Manim (`design-system.md`)

> **Fonte técnica sincronizada** com `app/src/styles/tokens.css` e `app/src/styles/blocks.css`. Toda mídia (SVG, gráfico, animação) e todo *widget* React devem seguir estes valores exatos para garantir conformidade *Web Content Accessibility Guidelines* nível AA (WCAG AA: $\ge 4{,}5:1$ texto; $\ge 3{,}0:1$ controles/gráficos) nos **3 temas**.

---

## 1. Paleta Unificada *Editorial Slate-Blue* (`tokens.css`)

### 1.1 Regra do Acento Unificado e Escopo de Capa
- **Acento único em toda a Estante e no Leitor:** `.book-scope` herda integralmente `--accent`, `--focus-ring`, `--accent-soft` e `--code-highlight` do tema ativo (`Claro`, `Sépia` ou `Escuro`).
- **Cores próprias do livro (`cover_bg`, `cover_ink`, `cover_accent` em `book.yaml`) valem exclusivamente na capa 3D (`BookCard3D`).** Nunca injete cores arbitrárias de livro em cabeçalhos, botões, trilhos ou gráficos do leitor.
- **Rótulo `Vol. XX` abolido:** nunca renderize numeração `Vol. 01`, `Vol. XX` ou selos equivalentes em capas, cartões da Estante ou cabeçalhos de leitura.

### 1.2 Tokens Base, Acento e Semânticos (Sincronizados 100%)

| Token CSS | Papel semântico | Claro (`light`) | Sépia (`sepia`) | Escuro (`dark`) |
|---|---|---|---|---|
| `--paper` | Fundo principal da página | `#f8f7f3` | `#f2e7d3` | `#161717` *(nunca `#000000`)* |
| `--surface` | Superfície tonal sutil (Nível 2, código) | `#efede6` | `#e8dac1` | `#1f2120` |
| `--surface-elevated` | Camada levemente elevada (anotações, palco claro) | `#fdfcf9` | `#f7eedc` | `#262928` |
| `--ink` | Texto principal | `#1f2421` | `#2f261c` | `#ecebe6` |
| `--muted` | Metadados, legendas, eixos secundários | `#555c57` | `#5d4e3c` | `#a4a8a5` |
| `--line` | Divisórias decorativas sutis *(não usar em inputs)* | `#dcdad2` | `#d9c9ad` | `#2f3231` |
| `--border-strong` | Bordas funcionais, botões, eixos e grades ($\ge 3{,}0:1$) | `#707772` | `#796852` | `#717774` |
| `--accent` / `--focus-ring` | **Acento unificado Editorial Slate-Blue** & foco | **`#2b4c6f`** | **`#294666`** | **`#7aa6d4`** |
| `--accent-soft` | Realce suave de seleção e citações *inline* | `#e6edf4` | `#dfe0d5` | `#1d2833` |
| `--accent-ink` | Texto sobre fundo `--accent` | `#f8f7f3` | `#f7eedc` | `#11161c` |
| `--ok` / `--ok-soft` | Confirmação, `checkpoint`, gabarito, verificação | `#1e6647` / `#e3f1ea` | `#1d5e41` / `#dfe5cf` | `#63c78d` / `#1a2f24` |
| `--warn` / `--warn-soft` | Alerta, `pitfall`, atenção operacional | `#9e4d34` / `#f7eae4` | `#96452c` / `#efd9c8` | `#e69477` / `#32221d` |
| `--info` / `--info-soft` | Metadado técnico (`shape-pill`, nota informativa) | `#1b4f72` / `#e5eef4` | `#1b4b6b` / `#dde1d6` | `#7eb8e5` / `#1b2b36` |
| `--danger` / `--danger-soft` | Erro crítico, regime instável/divergente | `#9b2c2c` / `#f8e7e7` | `#8f2626` / `#efd5cb` | `#ee8c8c` / `#361f20` |
| `--code-bg` | Fundo do bloco `codewalk` | `#efede6` | `#e8dac1` | `#1f2120` |
| `--manim-stage` | Palco fixo de animações Manim (todos os temas) | `#1a1f1d` | `#1a1f1d` | `#1a1f1d` |
| `--manim-stage-ink` | Texto principal sobre o palco Manim | `#ebe8df` | `#ebe8df` | `#ebe8df` |
| `--manim-stage-muted` | Rótulos secundários sobre o palco Manim | `#a6afa6` | `#a6afa6` | `#a6afa6` |

### 1.3 Paleta Categórica **Okabe-Ito** (Obrigatória em Gráficos e *Widgets*)

Toda série de dados em `chart`, diagramas SVG e *widgets* React deve usar `--chart-1..6` (segura para daltonismo):

| Token | Papel sugerido | Claro | Sépia | Escuro |
|---|---|---|---|---|
| `--chart-1` | Série primária (azul) | `#006ba4` | `#006ba4` | `#56b4e9` |
| `--chart-2` | Série secundária / contraste (laranja/âmbar) | `#b85000` | `#b85000` | `#e69f00` |
| `--chart-3` | Série terciária / estável (verde-azulado/menta) | `#007556` | `#007556` | `#4cc9a0` |
| `--chart-4` | Quarta série (magenta/rosa) | `#9c3a70` | `#9c3a70` | `#df8ab8` |
| `--chart-5` | Quinta série (ocre/amarelo) | `#7d6200` | `#7d6200` | `#f0e442` |
| `--chart-6` | Série neutra / referência (ardósia) | `#475569` | `#4b5563` | `#9fb3c8` |

> **Regra de acessibilidade visual:** **nunca dependa apenas de cor**. Combine `--chart-N` com estilo de traço (contínuo, tracejado `stroke-dasharray`, pontilhado), formato de marcador ou rótulo direto na curva.

### 1.4 Tipografia, Escala e Acessibilidade
- **Fontes:** `--font-display: 'Lora', 'Source Serif 4', Georgia, serif` (títulos e capas); `--font-serif: 'Source Serif 4', Georgia, serif` (prosa); `--font-sans: 'DM Sans', system-ui, sans-serif` (UI, tabelas, rótulos de gráficos/widgets); `--font-mono: 'IBM Plex Mono', ui-monospace, monospace` (código, números em *readouts*, *shapes*). Todas carregam `latin` + `latin-ext`.
- **Alinhamento numérico:** aplicar `font-variant-numeric: tabular-nums` em todos os KPIs, *readouts*, tabelas e eixos.
- **Raios e foco:** `--radius-xs: 4px`, `--radius-sm: 6px`, `--radius-md: 10px`, `--radius-pill: 999px`; `:focus-visible` com `2px solid var(--focus-ring)` e `outline-offset: 2px`; controles clicáveis/táteis $\ge 44 \times 44\text{ px}$ em *mobile*.

---

## 2. Arquitetura Visual de 3 Níveis (Zero Caixas Aninhadas)

Conforme `app/src/styles/blocks.css`, a página editorial organiza todos os blocos em **exatamente 3 níveis de presença visual**:

| Nível | Estética e CSS | Blocos pertencentes | Regra de ouro |
|---|---|---|---|
| **Nível 1 — Aberto (Princeton / Tufte)** | Fundo transparente sobre `--paper`, zero sombras, zero bordas fechadas; hierarquia por espaço em branco, tipografia e filete fino (`border-top: 1px solid var(--line)` ou `border-left: 2px solid`). | `chapter_contract`, `callout` (todos os 6 *variants*), `quote`, `formula`, `table` (*booktabs*), `worked_example` + `.faded-step`, `exercise`, `references`, `timeline`, `chart`. | Deixar a prosa respirar no papel sem “caixinhas” cercando cada ideia. |
| **Nível 2 — Superfície Tonal Sutil** | Preenchimento leve sobre `--surface` (ex.: `color-mix(in srgb, var(--surface) 44%, transparent)` ou `--code-bg`) sem sombras pesadas. | `checkpoint` (filete esquerdo `--ok`), `codewalk` (Shiki harmônico ao tema + painel de anotações), `.figure-hotspot-panel`, `.chart-readout`. | Sinalizar mudança de modo cognitivo (checagem ativa ou código) sem peso visual. |
| **Nível 3 — Palco Único** | Um único contêiner delimitado (`1px solid var(--line)`, `--radius-md`) abrigando a mídia interativa ou palco escuro `#1a1f1d`. | `interactive_lab` (palco sereno único), `animation` Manim (palco fixo `#1a1f1d`), `diagram-stage`, `figure-stage` + `<dialog class="figure-lightbox">`. | **Zero caixas aninhadas:** dentro de um palco Nível 3, use separadores sutis (`--line`), nunca sub-cartões com borda + sombra. |

---

## 3. Padrão Obrigatório para *Widgets* React (`app/src/widgets/_shared/`)

Todo novo *widget* em `app/src/widgets/<slug>/<widget-id>.tsx` deve ser enxuto, semântico e construído sobre os primitivos compartilhados de **`app/src/widgets/_shared/`**:

| Primitivo (`_shared/`) | Responsabilidade e contrato |
|---|---|
| `LabShell` | Envolve o *widget* em palco único Nível 3, organiza barra de presets, controles, área visual e botão **`"Restaurar padrão"`**. |
| `ParamSlider` | Controle deslizante acessível com **área de toque nativa de `44px`**, rótulo claro, unidade e *readout* em `IBM Plex Mono` (`tabular-nums`). |
| `KpiStrip` | Faixa horizontal limpa (sem cartões aninhados) para métricas-chave em tempo real com formatação PT-BR. |
| `VizPanel` / `SvgPlotFrame` | Contêiner responsivo de gráficos SVG com margens consistentes, grade em `--line`, eixos em `--border-strong` e legenda integrada (zero *split-attention*). |
| `RegimeBanner` | Faixa semântica discreta (`ok` / `warn` / `danger` / `info`) para anunciar mudanças qualitativas de regime ao mover parâmetros. |
| `formatPt` | Utilitário único de formatação numérica em PT-BR (vírgula decimal `0,95`, separador de milhar consistente, tratamento de `NaN`/`Infinity`). |
| `widgets.css` | Folha de estilos compartilhada do kit — **proibido reescrever `<style>` *boilerplate* dentro de cada `.tsx`**. |

### Regras Invioláveis de Implementação de *Widgets*
1. **Contrato `WidgetDefinition<TProps>`:** exportar objeto tipado (`app/src/widgets/types.ts`) com `id`, `bookSlug`, `kind`, `title`, `propsSchema` (Zod estrito), `defaultProps` e `Component`.
2. **Presets pedagógicos em 1 clique:** conectar cada preset nomeado diretamente a uma pergunta ou hipótese do `predict_prompt` no capítulo, sempre acompanhado do botão **`"Restaurar padrão"`**.
3. **Legibilidade de SVG:** manter `viewBox` com largura **`<= 560px`** em painéis (ou altura proporcional sem achatar texto) e **`fontSize >= 10`** (ideal `11–13`). Testar nos 3 temas e em `390px` de largura.
4. **Teste co-localizado (`<widget-id>.test.ts`, ~50 linhas):**
   - Extrair funções puras de cálculo/modelo do componente para testá-las diretamente com Vitest;
   - Validar `propsSchema.safeParse(defaultProps).success === true` e rejeição de entradas inválidas;
   - Verificar invariantes matemáticos/domínio (limites, sinais, conservação, casos extremos).
5. **Isolamento:** nunca editar `app/src/widgets/registry.ts` nem rodar `npm --prefix app run build` durante ondas paralelas; validar exclusivamente via `tsc --noEmit`, `vitest run <widget>.test.ts` e rota `/sandbox/<slug>/<widget-id>` em porta livre.

---

## 4. Convenções de Animações Manim sem LaTeX (macOS Local)

- **Binário instalado:** `/Users/standard/.local/bin/manim`.
- **Restrição crítica de ambiente:** **não há `pdflatex` nem `dvisvgm`**. Qualquer chamada a `Tex(...)` ou `MathTex(...)` falhará.
  - **Solução obrigatória:** usar **Pango** (`Text(..., font="DM Sans")` e `MarkupText(...)`) com símbolos Unicode (`α, β, γ, θ, λ, μ, σ, Σ, Π, ∂, ∇, ∈, ℝ, ≤, ≥, ≈, ≠, ×, ·, →, ², ³, ᵢ, ⱼ`).
- **Configuração de palco:**
  - `config.background_color = "#1a1f1d"` (corresponde a `--manim-stage`);
  - Texto principal `#ebe8df` (`--manim-stage-ink`), texto secundário `#a6afa6` (`--manim-stage-muted`), séries usando a paleta Okabe-Ito do tema escuro (`#56b4e9`, `#e69f00`, `#4cc9a0`, `#df8ab8`, `#f0e442`).
- **Pipeline de renderização e dupla codificação (em `/tmp/<slug>_media_builder_<id>/`):**
  ```bash
  # 1. Renderizar cena em 1280x720 a 30 fps (qualidade média-alta editorial)
  /Users/standard/.local/bin/manim render \
    --resolution 1280,720 --fps 30 \
    --media_dir /tmp/<slug>_media_builder_<id>/media \
    cena.py MinhaCena

  # 2. Codificar MP4 H.264 compatível (web + Safari/iOS)
  ffmpeg -y -i input.mp4 \
    -c:v libx264 -preset slow -crf 21 -pix_fmt yuv420p -movflags +faststart -an \
    books/<slug>/assets/animations/<nome>.mp4

  # 3. Codificar WebM VP9
  ffmpeg -y -i input.mp4 \
    -c:v libvpx-vp9 -crf 32 -b:v 0 -pix_fmt yuv420p -an \
    books/<slug>/assets/animations/<nome>.webm

  # 4. Extrair pôster PNG de frame representativo (ex.: segundo 3.5) e inspecionar
  ffmpeg -y -ss 00:00:03.5 -i books/<slug>/assets/animations/<nome>.mp4 \
    -frames:v 1 books/<slug>/assets/animations/<nome>-poster.png
  ```
- **Inspeção obrigatória:** abrir o pôster PNG (e frames-chave) com `read_file` para confirmar ausência de texto cortado, sobreposição ou caracteres quebrados antes de limpar `/tmp/<slug>_media_builder_<id>/`.

---

## 5. Resumo de Capa 3D e Honestidade de Imagens

| Tipo de ativo | Caminho | Regras essenciais |
|---|---|---|
| Capa ilustrada | `books/<slug>/assets/cover.jpg` | Proporção **3:4** via `image-generator`; *full-bleed*; **sem texto/números/moldura 3D**; 38% topo e 10% base mais escuros/limpos. |
| Capa vetorial | `books/<slug>/assets/cover.svg` | *Fallback* minimalista sem texto embutido; harmonizada com `cover_bg`/`cover_ink`/`cover_accent`. |
| Ilustração conceitual | `books/<slug>/assets/images/*` | `kind: illustration`; IA permitida se creditada honestamente como ilustração original. |
| Documento / Foto / Mapa | `books/<slug>/assets/images/*` | `kind: photo \| archival \| map`; **IA terminantemente proibida**; fonte real verificável + `credit`/`year`/`license`; proibido `theme_mode: invert`. |
