# Checklist — Auditor Visual & UX (`reviewer_visual`)

> **Regime:** somente leitura no repositório, modo *defect-hunting*. Todas as evidências visuais ficam exclusivamente em `/tmp/<slug>_reviewer_visual_<ciclo>/` (mantidas até a limpeza final da Fase 4 pelo Coordenador).

---

## 1. Protocolo Seguro de Servidor *Preview* e Chrome Isolado

Nunca presuma que a porta `4173` está livre, nunca mate processos de outros agentes e nunca use o perfil padrão do navegador do usuário.

1. **Escolher porta livre e subir o *build* de produção (`dist/` já gerado na Camada 1):**
   ```bash
   # Exemplo para confirmar porta livre (ex.: 4273)
   lsof -iTCP:4273 -sTCP:LISTEN || true

   # Subir servidor preview em porta dedicada com --strictPort (nunca use `npx --prefix app vite preview` na raiz)
   npm --prefix app run preview -- --host 127.0.0.1 --port <porta_livre> --strictPort
   ```
2. **Rodar Chrome *headless* / *Chrome DevTools Protocol* (CDP) com diretório de perfil isolado:**
   - Passe sempre `--user-data-dir=/tmp/<slug>_chrome_<ciclo>` para evitar colisão de locks/cache entre sessões paralelas.
   - Salve *screenshots* organizados em `/tmp/<slug>_reviewer_visual_<ciclo>/` (ex.: `shelf-light-1440.png`, `cap01-dark-390.png`, `lab-xyz-sepia-1440.png`).
3. **Encerramento obrigatório:** ao finalizar todas as capturas e testes interativos, **encerre o servidor `vite preview` iniciado por você e o processo Chrome isolado**, registrando o encerramento e os caminhos dos *screenshots* no **Rastro Verificável**.

---

## 2. Matriz Obrigatória de Cobertura (Temas × *Viewports* × Superfícies)

- **3 Temas obrigatórios:** `Claro` (`light`), `Sépia` (`sepia`), `Escuro` (`dark`).
- **2 *Viewports* obrigatórios:** *Desktop* **`1440px`** (`1440×900`) e *Mobile* **`390px`** (`390×844`).
- **Superfícies a auditar:**
  1. **Estante & Capa 3D:** legibilidade da capa (`assets/cover.jpg` ou `cover.svg`), contraste WCAG AA da tipografia sobre a capa, ausência do rótulo `Vol. XX` (abolido), destaque correto em coletânea (se aplicável).
  2. **Sumário / *Table of Contents* (TOC) e Navegação:** abertura de capítulos, transições, controles persistentes de tema/fonte/largura.
  3. **Capítulos (Leitura Editorial):** hierarquia de **3 níveis sem caixas aninhadas**, acento unificado *Editorial Slate-Blue* (`#2b4c6f` / `#294666` / `#7aa6d4`), fórmulas KaTeX (rolagem horizontal segura em `390px`), tabelas *booktabs*, `codewalk` (Shiki harmônico nos 3 temas + destaque de `annotations`).
  4. **100% da mídia viva e *widgets* do livro:**
     - **`interactive_lab`:** interagir com sliders, cliques em presets e `"Restaurar padrão"`; conferir `predict_prompt` visível antes dos controles, `fallback_summary`, SVG legível (`fontSize >= 10`) e ausência de caixas aninhadas.
     - **`animation`:** palco `#1a1f1d` + `1px solid var(--line)`, pôster visível, *play/pause*, clique nos marcadores `steps`, comportamento limpo em `prefers-reduced-motion`.
     - **`diagram` (`svg_asset`, `mermaid`, `image_asset`, `react_component`):** zero texto sobreposto, zero corte lateral, cores adaptadas aos 3 temas.
     - **`figure`:** layouts `inline`/`wide`/`split`, abertura e fechamento do *Lightbox* nativo (`<dialog>`), clique/teclado em `hotspots`, proibido `invert` em `photo`/`archival`/`map`.
     - **`gallery`:** `grid`, `carousel` (avançar/voltar/dots) e `compare` (arraste do divisor antes/depois + foco por teclado).
     - **`timeline`:** trilho vertical alinhado, abertura de `details`, citações clicáveis.
     - **`chart`:** paleta Okabe-Ito (`--chart-1..6`), anotações nos eixos sem colisão, `tabular-nums`, legenda legível.
  5. **Caderno de Problemas (`/livros/:slug/problemas`), Listas (`practice/*.yaml`) e `@media print` *(quando presentes)*:** índice do Caderno, páginas de lista nos 3 temas e 2 *viewports*, **Modo Folha Limpa** e os **3 modos de impressão** sob emulação CDP `Emulation.setEmulatedMedia({ media: 'print' })`.

---

## 3. Checklist Binário *CheckEval* (`PASS / FAIL / N/A`)

> **Regra:** registre a **evidência concreta (`rota/tema/viewport` + caminho do *screenshot* em `/tmp/`) ANTES do veredito**. Classifique todo `FAIL` como `BLOQUEANTE` ou `SUGESTÃO`.

| ID | Critério | O que verificar no navegador real | Severidade típica se `FAIL` |
|---|---|---|---|
| **VX-1** | **Console limpo e ativos íntegros** | **`0` erros de console** (`console.error`, `pageerror`, falhas `404`/`500` em imagens, vídeos, fontes ou JSON) e `naturalWidth > 0` em 100% das imagens. | `BLOQUEANTE` |
| **VX-2** | **Zero *overflow* horizontal (`1440px` e `390px`)** | `document.documentElement.scrollWidth <= window.innerWidth` em todas as rotas/temas (rolagem horizontal permitida apenas dentro de contêineres próprios de `formula`, `table` ou `codewalk`). | `BLOQUEANTE` |
| **VX-3** | **3 Temas, contraste WCAG AA e *Editorial Slate-Blue*** | Contraste $\ge 4{,}5:1$ (texto) e $\ge 3{,}0:1$ (controles/eixos/SVGs) em Claro, Sépia e Escuro; acento unificado *Editorial Slate-Blue* preservado; sem `Vol. XX`; sem `invert` indevido em fotos/mapas/arquivos. | `BLOQUEANTE` (ilegibilidade/contraste quebrado) / `SUGESTÃO` (microajuste) |
| **VX-4** | **Capa 3D e hierarquia de 3 níveis** | Capa 3D nítida, sem texto embutido na arte, tipografia legível sobre as zonas de respiro; capítulos respeitam os 3 níveis visuais (sem cartões aninhados dentro de cartões). | `BLOQUEANTE` (capa ilegível/quebrada) / `SUGESTÃO` (polimento de espaçamento) |
| **VX-5** | **100% dos *widgets* e mídias interativas operacionais** | Todos os `interactive_lab`, `animation`, `figure` (*Lightbox* + `hotspots`), `gallery` (`grid`/`carousel`/`compare`), `timeline` e `chart` respondem corretamente sem travar, sem texto sobreposto e sem *split-attention*. | `BLOQUEANTE` |
| **VX-6** | **Acessibilidade prática (teclado, foco e alvos táteis)** | `:focus-visible` visível em botões/links/controles, `alt` e `fallback_summary` presentes, controles clicáveis/sliders com área de toque $\ge 44 \times 44\text{ px}$ em `390px`. | `BLOQUEANTE` (controle inacessível/quebrado) / `SUGESTÃO` (ajuste fino) |

### 3.1 CheckEval — Caderno de Problemas (`/livros/:slug/problemas`), Listas e `@media print` (3 Modos)

> Marque `N/A` se o livro não possuir `practice/*.yaml` nem `problem_sets`. Registre `rota/tema/viewport` (ou modo `print`) + caminho do *screenshot* em `/tmp/` **ANTES** do veredito.

| ID | Critério | O que verificar no navegador real e sob emulação `print` | Severidade típica se `FAIL` |
|---|---|---|---|
| **VX-P1** | **Rótulos adaptados ao `epistemic_mode`** | A interface de `/livros/:slug/problemas` e das listas adapta rótulos (`archetype`, `verdict`, `audit_points`, `sanity_check`, `alternative_approach`) ao `epistemic_mode` do livro — **zero** termos deslocados como *“Demonstração”* ou *“Verificação de sanidade”* em Humanidades/Filosofia (`interpretativo`, `argumentativo`, `empirico`). | `BLOQUEANTE` |
| **VX-P2** | **Modo Folha Limpa e controles das listas** | Ativar o **Modo Folha Limpa** oculta integralmente dicas (`hints`), oráculo (`numeric_check`), gabaritos (`solution`) e marcadores; fora dele, revelação progressiva de dicas e oráculo operam sem erro ou *overflow* em Claro/Sépia/Escuro e `1440px`/`390px`. | `BLOQUEANTE` |
| **VX-P3** | **Emulação `@media print` nos 3 modos (CDP)** | Via CDP `Emulation.setEmulatedMedia({ media: 'print' })`, verificar os **3 modos de impressão** (só problemas, problemas + anexo de dicas/gabarito e completo): controles web ficam em `display: none`, `.print-appendix-sheet` aplica `break-before: page`, **0 HTML `id`s duplicados** no DOM e contraste limpo para impressão. | `BLOQUEANTE` |

---

## 4. Âncoras BARS `1–4` — Dimensão `Visual`

Atribua **um único inteiro `1–4`** (sem decimais):

- **`1` — Deficiente *(bloqueante)*:** erro de console/rede, imagem ou vídeo quebrado, *overflow* horizontal em *mobile*, texto sobreposto ilegível, widget inoperante ou contraste falho em algum tema.
- **`2` — Abaixo do Padrão *(revisão obrigatória)*:** desalinhamentos visíveis, hierarquia visual poluída com caixas aninhadas, *hotspots*/anotações colidindo ou desconforto claro em Sépia/Escuro ou `390px`.
- **`3` — Padrão Editorial de Publicação *(alvo normal de aprovação)*:** 0 erros de console, 0 *overflow*, 100% da mídia e *widgets* funcionando nos 3 temas e 2 *viewports*, capa 3D nítida e hierarquia limpa.
- **`4` — Referência Excepcional *(raro)*:** acabamento visual digno de edição impressa/interativa de referência, com diagramas/labs/capa extraordinariamente claros. **Inválido sem citação explícita do elemento brilhante (`rota/bloco` + *screenshot*).**

---

## 5. Encerramento Obrigatório

1. Liste os **3 pontos mais fracos visuais/UX** do livro (mesmo se `Visual >= 3` e `BLOQUEANTE = 0`), com `rota/tema/viewport` e *screenshot*.
2. Confirme no **Rastro Verificável** o encerramento do servidor `vite preview` e do Chrome isolado, preservando `/tmp/<slug>_reviewer_visual_<ciclo>/` para a conferência final do Coordenador.
