---
name: media-builder
description: Produz mídia de livros (capa 3D, SVG, figuras, Manim sem LaTeX) e widgets React em app/src/widgets/ no design Editorial Slate-Blue. Acione ao criar assets, widgets ou manter UI em app/.
---

# Construtor de Mídia & Engenharia de *Widgets* (`media-builder`)

Guia operacional do papel **`Construtor de Mídia`** (`media_builder`) para ativos visuais de livros (`books/<slug>/assets/`) e *widgets* React (`app/src/widgets/<slug>/`), além das convenções de código da aplicação web **Estante** (`app/`).

> **Referência obrigatória a 1 salto:** leia [design-system.md](references/design-system.md) antes de criar qualquer SVG, *widget*, animação ou ajuste de interface. Ao atuar em um livro, consulte também `books/<slug>/SPEC.md` (contratos congelados de mídia e *props*).

---

## 1. Fronteira de Escrita e Isolamento em Paralelo

- **Escrita permitida (somente caminhos disjuntos atribuídos):**
  - *Widgets*: `app/src/widgets/<slug>/<widget-id>.tsx` e `app/src/widgets/<slug>/<widget-id>.test.ts`.
  - Mídia do livro: caminhos específicos em `books/<slug>/assets/{cover.jpg,cover.svg,diagrams/<arq>,images/<arq>,animations/<arq>}`.
  - Arquivos temporários/intermediários: exclusivamente em `/tmp/<slug>_media_builder_<id>/` — **limpe este diretório antes de retornar**.
- **Proibições invioláveis durante ondas paralelas:**
  - **Nunca** edite `app/src/widgets/registry.ts`, `app/package.json`, *lockfile*, `tokens.css`, `blocks.css`, `SPEC.md`, `book.yaml`, `references.yaml` ou `CATALOG.md` (arquivos congelados, exclusivos do Coordenador).
  - **Nunca** execute `npm install` nem `npm --prefix app run build` durante ondas paralelas (evita corrupção de `dist/` e *race conditions*).

---

## 2. Mídia de Livro (`books/<slug>/assets/`)

### 2.1 Capa Editorial 3D (`cover.jpg` e `cover.svg`)
- **Capa ilustrada (`theme.cover_image` → `assets/cover.jpg`, recomendada):** gerar via subagente `image-generator` em proporção **3:4**, arte *full-bleed* editorial (*MIT Press / Stripe Press / Penguin*).
  - **Zero texto embutido:** proibido incluir título, letras, números, rótulo `Vol. XX` (abolido da interface) ou moldura 3D desenhada na imagem.
  - **Zonas de respiro:** manter os **38% superiores e 10% inferiores** mais escuros e limpos para que a tipografia HTML (`BookCard3D`) mantenha contraste *Web Content Accessibility Guidelines* nível AA (WCAG AA, $\ge 4{,}5:1$).
- **Capa vetorial (`theme.cover_svg` → `assets/cover.svg`):** *fallback* geométrico minimalista; **cores próprias do livro (`cover_bg`, `cover_ink`, `cover_accent`) valem apenas na capa 3D** — o leitor usa o acento unificado *Editorial Slate-Blue*.

### 2.2 Diagramas em *Scalable Vector Graphics* (`assets/diagrams/*.svg`)
- **Zero *split-attention*:** integre rótulos, numerais de passo (①②③) e dimensões diretamente no diagrama.
- **Tematização obrigatória nos 3 temas (Claro, Sépia, Escuro):** use exclusivamente variáveis *Cascading Style Sheets* (CSS) semânticas (`var(--ink)`, `var(--muted)`, `var(--accent)`, `var(--surface)`, `var(--border-strong)`) e a paleta **Okabe-Ito** (`var(--chart-1..6)`) — veja valores exatos em [design-system.md](references/design-system.md).
- **Legibilidade:** `viewBox` explícito (sem `width`/`height` rígidos quebrando *mobile*), fonte `DM Sans` / `IBM Plex Mono` com `font-size >= 10` e contraste $\ge 3{,}0:1$ em traços/bordas e $\ge 4{,}5:1$ em texto.

### 2.3 Figuras (`figure`) e Galerias (`gallery`) — Honestidade Visual
- **Proibição absoluta de Inteligência Artificial (IA) em registros documentais:** **nunca** gere com IA imagens marcadas como `kind: photo`, `kind: archival` ou `kind: map` (nem itens documentais equivalentes em `gallery` ou `diagram`). Use exclusivamente fontes reais verificáveis (domínio público, *Wikimedia Commons*, acervos museológicos ou cartográficos oficiais) com `credit`, `year` e `license` conferidos.
- **IA permitida apenas em:** `kind: illustration` (creditada honestamente como ilustração original) e `theme.cover_image`.
- **Modos de tema (`theme_mode`):** **proibido** aplicar `theme_mode: invert` em `photo`, `archival`, `map`, pinturas ou vídeos; use `none` ou `frame` (ou `src_dark` dedicado para gráficos/capturas).

### 2.4 Animações Manim sem LaTeX (`assets/animations/`)
- **Ambiente macOS local:** execute `/Users/standard/.local/bin/manim`. Este ambiente **não possui `pdflatex` nem `dvisvgm`** — **nunca** use `MathTex` ou `Tex`; use exclusivamente Pango (`Text` e `MarkupText`) com símbolos matemáticos em Unicode (`α, β, θ, λ, Σ, ∂, ∇, ℝ, ≤, ≈, →, ², ᵢ`).
- **Especificação técnica:** `1280×720` (16:9), `30 fps`, palco editorial escuro neutro `config.background_color = "#1a1f1d"` (nunca `#000000`).
- **Entrega tripla obrigatória:** codificação dupla **MP4 (H.264)** + **WebM (VP9)** via `ffmpeg` + **pôster PNG** representativo (para `prefers-reduced-motion`), todos inspecionados visualmente antes do retorno. Receitas exatas de CLI em [design-system.md](references/design-system.md).

---

## 3. *Widgets* React (`app/src/widgets/<slug>/`) e Convenções do `app/`

### 3.1 Arquitetura Obrigatória de Novos *Widgets*
Todo novo *widget* (`interactive_lab`, `diagram` React ou `animation` React) deve implementar `WidgetDefinition<TProps>` (`app/src/widgets/types.ts`) e consumir o **kit compartilhado `app/src/widgets/_shared/`**:

- **`LabShell`** (palco único Nível 3, sem cartões aninhados internos), **`ParamSlider`** (área clicável/toque nativa de `44px`), **`KpiStrip`**, **`VizPanel`** / **`SvgPlotFrame`**, **`RegimeBanner`**, **`formatPt`** (vírgula decimal PT-BR e `tabular-nums`) e **`widgets.css`** — **não reescreva `<style>` *boilerplate* dentro do *widget***.
- **Pedagogia ativa:** incluir **presets nomeados em 1 clique** alinhados ao `predict_prompt` do capítulo e botão explícito **`"Restaurar padrão"`**.
- **Visualização SVG:** largura de `viewBox <= 560px` em painéis (preserva legibilidade em *mobile*), `fontSize >= 10`, paleta **Okabe-Ito** (`--chart-1..6`) e **codificação redundante** (cor + tipo de traço, marcador ou rótulo direto — nunca depender só de cor).
- **Teste co-localizado obrigatório (`<widget-id>.test.ts`, ~50 linhas):** validar `propsSchema` (aceita `defaultProps` e casos válidos; rejeita inválidos) e invariantes matemáticos/numéricos do modelo simulado (conservação, monotonicidade, casos limite).

### 3.2 Validação Isolada via `/sandbox` (Obrigatória antes de Entregar)
1. **Checagem de tipos:** `npx --prefix app tsc --noEmit` (0 erros).
2. **Testes unitários:** `npm --prefix app run test -- <widget-id>.test.ts` (100% verde).
3. **Inspeção visual real no *Widget Sandbox*:** escolha uma porta livre (ex.: verificando com `lsof`) e suba `npm --prefix app run dev -- --port <porta_livre> --strictPort`. Abra `/sandbox/<slug>/<widget-id>` no navegador e inspecione **Claro, Sépia e Escuro** em *Desktop* (`1440px`) e *Mobile* (`390px`), testando sliders, presets, `"Restaurar padrão"` e console limpo. **Encerre o servidor `vite` ao finalizar.**

### 3.3 Convenções Gerais de Plataforma (`app/`)
Ao manter código da plataforma (`app/src/` — fora de ondas paralelas de livro):
- Stack: **React 19 + TypeScript estrito + Vite + Vitest + Zod**.
- Preserve integralmente os tokens de `app/src/styles/tokens.css`, a **hierarquia de 3 níveis sem caixas aninhadas** de `app/src/styles/blocks.css` e o acento unificado *Editorial Slate-Blue* (`.book-scope` herda o tema ativo).
- Todo controle interativo exige `:focus-visible` (`2px solid var(--focus-ring)`), navegação por teclado e área de toque $\ge 44 \times 44\text{ px}$ em *mobile*.
- Toda alteração de *User Interface* (UI) exige inspeção real nos 3 temas e 2 *viewports* antes de concluir.
