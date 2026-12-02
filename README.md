# Estante — Editora e Biblioteca de Livros Didáticos Interativos

Aplicação web estática em **React 19 + TypeScript + Vite 6** para leitura de livros didáticos interativos escritos em **21 blocos atômicos YAML**, com validação determinística via Zod, matemática em KaTeX, código anotado (Shiki), diagramas temáticos (Mermaid/SVG), figuras com *hotspots* e *Lightbox*, galerias comparativas, cronologias, gráficos SVG e laboratórios interativos.

## Desenvolvimento local

```bash
npm --prefix app install
npm --prefix app run dev
```

## Validação e testes

```bash
npm --prefix app run test
npx --prefix app vitest run scripts/validate-book.test.ts
npm --prefix app run validate-book -- --all
npm --prefix app run build
```

## Deploy automático no Cloudflare Pages

Conecte este repositório no painel do Cloudflare (**Workers & Pages → Create → Pages → Connect to Git**) com as configurações abaixo:

- **Production branch:** `main`
- **Root directory:** `/` *(deixar vazio — necessário para acessar `books/`)*
- **Build command:** `npm --prefix app ci && npm --prefix app run build`
- **Build output directory:** `app/dist`
- **Environment variables:** `NODE_VERSION=22`

Os cabeçalhos de cache e segurança estão definidos em `app/public/_headers`. O Cloudflare Pages aplica *fallback* automático para `/index.html` em rotas profundas de capítulos (`/livros/<slug>/<docId>`).
