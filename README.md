# Estante — Editora e Biblioteca de Livros Didáticos Interativos

Aplicação web estática em **React 19 + TypeScript (TS) + Vite 6** para publicação e leitura de livros didáticos interativos escritos em **21 blocos atômicos YAML** validados por **Zod**, com matemática em KaTeX, código anotado (Shiki), diagramas temáticos (Mermaid e *Scalable Vector Graphics*, SVG), figuras com *hotspots* e *Lightbox*, galerias comparativas, cronologias, gráficos SVG e laboratórios interativos em três temas (**Claro**, **Sépia** e **Escuro**).

## Biblioteca e Coletâneas

A Estante reúne **8 livros publicados em 4 coletâneas** (veja metadados, pré-requisitos e trilhas completas em [CATALOG.md](CATALOG.md)):

- **Matemática:** *Álgebra Linear*.
- **Inteligência Artificial (IA):** *Fundamentos Matemáticos do Aprendizado Profundo*, *Transformers e Grandes Modelos de Linguagem* e *Modelos Visão-Linguagem e IA Multimodal*.
- **História e Sociedade:** *A China Moderna*, *Formação Econômica e Política do Brasil Moderno* e *O Magrebe Medieval*.
- **Economia e Finanças:** *Macroeconomia Moderna e Bancos Centrais*.

## Comandos Canônicos

```bash
npm --prefix app install                             # instala dependências da aplicação
npm --prefix app run dev                             # servidor local (Estante e /sandbox)
npm --prefix app run build                           # verificação TypeScript e build de produção
npm --prefix app run test                            # suíte de testes unitários (Vitest)
npm --prefix app run validate-book -- <slug|--all>   # validação Zod, KaTeX, blocos e links
npm --prefix app run verify-book -- <slug>           # verificação computacional (Python)
npm --prefix app run lint-pedagogy -- <slug|--all>   # checagem estrutural pedagógica
npm --prefix app run sync-catalog                    # sincroniza CATALOG.md a partir dos book.yaml
npm --prefix app run check-urls -- <slug>            # verifica URLs de books/<slug>/references.yaml
```

Durante `npm --prefix app run dev`, acesse `/sandbox` para testar cada *widget* interativo isoladamente nos temas Claro, Sépia e Escuro.

## Mapa Editorial para Humanos e Agentes

Todo o fluxo editorial parte da constituição em [AGENTS.md](AGENTS.md) e das **4 *Skills* canônicas** em `.agents/skills/`:

| *Skill* | Responsabilidade | Guias de referência |
|---|---|---|
| [`book-architect`](.agents/skills/book-architect/SKILL.md) | Fase 0 (`SPEC.md`, DAG sem inversões, `book.yaml`, `references.yaml`), ondas paralelas e catálogo | [`spec-template.md`](.agents/skills/book-architect/references/spec-template.md) |
| [`chapter-author`](.agents/skills/chapter-author/SKILL.md) | Redação em Português Brasileiro (PT-BR), rigor epistemológico e blocos atômicos YAML | [`pedagogy-core.md`](.agents/skills/chapter-author/references/pedagogy-core.md), `mode-*.md` (`formal`, `construtivo`, `empirico`, `interpretativo`), [`blocks-cheatsheet.md`](.agents/skills/chapter-author/references/blocks-cheatsheet.md) |
| [`media-builder`](.agents/skills/media-builder/SKILL.md) | Capas 3D, diagramas SVG/Mermaid, animações Manim e *widgets* React | [`design-system.md`](.agents/skills/media-builder/references/design-system.md) |
| [`book-reviewer`](.agents/skills/book-reviewer/SKILL.md) | Banca Tripla (Especialista, Estudante Autodidata, Auditor Visual & UX), rubrica 0–10 e *Quality Gate* | Rubricas e checklists em `.agents/skills/book-reviewer/` |

## Arquitetura e *Deploy*

- **`books/<slug>/`:** conteúdo e *assets* 100% autocontidos (`SPEC.md`, `book.yaml`, `references.yaml`, `chapters/`, `appendices/`, `verification/`, `assets/`).
- **`app/`:** aplicação web Estante; *widgets* interativos de cada livro vivem em `app/src/widgets/<slug>/`.
- **`scripts/`:** validadores determinísticos, verificação computacional, *lint* pedagógico e sincronização do catálogo.

### *Deploy* automático (Cloudflare Workers Static Assets)

Configurado em `wrangler.jsonc` (`NODE_VERSION=22`), com cabeçalhos em `app/public/_headers` e *fallback* de *Single-Page Application* (SPA) para rotas profundas (`/livros/<slug>/<docId>`):

- **Project name:** `estante`
- **Build command:** `npm --prefix app ci && npm --prefix app run build`
- **Deploy command:** `npx wrangler deploy`
