/**
 * Tokens semânticos CSS para SVGs e gráficos em widgets interativos.
 * Nunca utilize cores hexadecimais literais nos componentes de visualização.
 */

export const CHART_COLORS = [
  'var(--chart-1)',
  'var(--chart-2)',
  'var(--chart-3)',
  'var(--chart-4)',
  'var(--chart-5)',
  'var(--chart-6)',
] as const;

export type ChartColorToken = (typeof CHART_COLORS)[number];

/**
 * Padrões de traço (`strokeDasharray`) para codificação redundante
 * combinada com a paleta categórica Okabe-Ito (`CHART_COLORS`).
 */
export const CHART_DASH_PATTERNS = [
  '',
  '6 4',
  '2 3',
  '10 4 2 4',
  '4 2',
  '8 3 2 3 2 3',
] as const;

export const SVG_TOKENS = {
  paper: 'var(--paper)',
  surface: 'var(--surface)',
  surfaceElevated: 'var(--surface-elevated)',
  ink: 'var(--ink)',
  muted: 'var(--muted)',
  line: 'var(--line)',
  borderStrong: 'var(--border-strong)',
  focusRing: 'var(--focus-ring)',
  accent: 'var(--accent)',
  accentSoft: 'var(--accent-soft)',
  accentInk: 'var(--accent-ink)',
  ok: 'var(--ok)',
  okSoft: 'var(--ok-soft)',
  warn: 'var(--warn)',
  warnSoft: 'var(--warn-soft)',
  info: 'var(--info)',
  infoSoft: 'var(--info-soft)',
  danger: 'var(--danger)',
  dangerSoft: 'var(--danger-soft)',
  fontSans: 'var(--font-sans)',
  fontMono: 'var(--font-mono)',
  fontSerif: 'var(--font-serif)',
} as const;

export function chartColor(index: number): ChartColorToken {
  const normalized =
    ((Math.trunc(index) % CHART_COLORS.length) + CHART_COLORS.length) %
    CHART_COLORS.length;
  return CHART_COLORS[normalized];
}

export function chartDash(index: number): string {
  const normalized =
    ((Math.trunc(index) % CHART_DASH_PATTERNS.length) + CHART_DASH_PATTERNS.length) %
    CHART_DASH_PATTERNS.length;
  return CHART_DASH_PATTERNS[normalized];
}
