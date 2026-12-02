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

## Deploy automático na Cloudflare (Workers Static Assets)

Conecte este repositório no painel da Cloudflare (**Workers & Pages → Create → Import a repository**) com as configurações abaixo (já configuradas em `wrangler.jsonc`):

- **Project name:** `estante`
- **Build command:** `npm --prefix app ci && npm --prefix app run build`
- **Deploy command:** `npx wrangler deploy`
- **Environment variables:** `NODE_VERSION=22`

Os cabeçalhos de cache e segurança estão definidos em `app/public/_headers` e o *fallback* de SPA (`not_found_handling: "single-page-application"`) em `wrangler.jsonc` garante funcionamento de rotas profundas de capítulos (`/livros/<slug>/<docId>`).
