import katex from 'katex';

/**
 * Renderiza uma expressão LaTeX via KaTeX com tratamento seguro de erros.
 */
export function renderKatex(latex: string, displayMode: boolean): string {
  return katex.renderToString(latex, {
    displayMode,
    throwOnError: false,
    strict: 'warn',
  });
}
