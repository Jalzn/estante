import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';
import { booksPlugin } from './plugins/vite-plugin-books';

export default defineConfig({
  plugins: [react(), booksPlugin()],
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.startsWith('\0virtual:estante-book:')) {
            const slug = id.slice('\0virtual:estante-book:'.length);
            return `book-${slug}`;
          }

          // Mantém o helper de preload do Vite no chunk inicial (evita que index.html
          // faça modulepreload de chunks lazy como shiki/mermaid por causa do helper).
          if (id.includes('vite/preload-helper')) {
            return 'react-vendor';
          }

          const normalized = id.replace(/\\/g, '/');
          if (!normalized.includes('/node_modules/')) {
            return undefined;
          }

          if (
            normalized.includes('/node_modules/react/') ||
            normalized.includes('/node_modules/react-dom/') ||
            normalized.includes('/node_modules/react-router/') ||
            normalized.includes('/node_modules/react-router-dom/') ||
            normalized.includes('/node_modules/scheduler/')
          ) {
            return 'react-vendor';
          }

          if (normalized.includes('/node_modules/katex/')) {
            return 'katex';
          }

          if (
            normalized.includes('/node_modules/mermaid/') ||
            normalized.includes('/node_modules/@mermaid-js/') ||
            normalized.includes('/node_modules/cytoscape') ||
            normalized.includes('/node_modules/dagre') ||
            normalized.includes('/node_modules/elkjs')
          ) {
            return 'mermaid';
          }

          // Agrupa o núcleo do Shiki mantendo gramáticas/temas sob demanda em chunks próprios
          if (
            normalized.includes('/node_modules/shiki/') ||
            (normalized.includes('/node_modules/@shikijs/') &&
              !normalized.includes('/node_modules/@shikijs/langs/') &&
              !normalized.includes('/node_modules/@shikijs/themes/'))
          ) {
            return 'shiki';
          }

          return undefined;
        },
      },
    },
  },
  test: {
    environment: 'node',
  },
});
