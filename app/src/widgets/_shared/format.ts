/**
 * Utilitários de formatação numérica em PT-BR para widgets interativos.
 * Padroniza vírgula decimal, separador de milhar e sinal negativo tipográfico (−).
 */

const MINUS_SIGN = '−';
const ZERO_EPS = 1e-12;

const formatterCache = new Map<string, Intl.NumberFormat>();

function getPtFormatter(minDigits: number, maxDigits: number): Intl.NumberFormat {
  const key = `${minDigits}:${maxDigits}`;
  let formatter = formatterCache.get(key);
  if (!formatter) {
    formatter = new Intl.NumberFormat('pt-BR', {
      minimumFractionDigits: minDigits,
      maximumFractionDigits: maxDigits,
      useGrouping: true,
    });
    formatterCache.set(key, formatter);
  }
  return formatter;
}

function normalizeZero(value: number): number {
  return Math.abs(value) < ZERO_EPS ? 0 : value;
}

/**
 * Restringe `value` ao intervalo fechado `[min, max]`.
 * Retorna `min` se `value` for `NaN`.
 */
export function clamp(value: number, min: number, max: number): number {
  if (Number.isNaN(value)) {
    return min;
  }
  if (min > max) {
    return Math.min(min, Math.max(max, value));
  }
  return Math.min(max, Math.max(min, value));
}

/**
 * Formata número em PT-BR com vírgula decimal e separador de milhar consistente.
 * Trata `NaN` como `"—"` e infinitos como `"∞"` / `"−∞"`.
 */
export function formatPt(value: number, decimals = 2): string {
  if (Number.isNaN(value)) {
    return '—';
  }
  if (!Number.isFinite(value)) {
    return value > 0 ? '∞' : `${MINUS_SIGN}∞`;
  }

  const digits = Math.max(0, Math.min(12, Math.trunc(decimals)));
  const safe = normalizeZero(value);
  const rounded = Number(safe.toFixed(digits));
  const absFormatted = getPtFormatter(digits, digits).format(Math.abs(rounded));

  return rounded < 0 ? `${MINUS_SIGN}${absFormatted}` : absFormatted;
}

/**
 * Formata número em PT-BR com sinal explícito (`+` para positivos, `−` para negativos).
 * Zero (após arredondamento) é exibido sem sinal.
 */
export function formatSignedPt(value: number, decimals = 2): string {
  if (Number.isNaN(value)) {
    return '—';
  }
  if (!Number.isFinite(value)) {
    return value > 0 ? '+∞' : `${MINUS_SIGN}∞`;
  }

  const digits = Math.max(0, Math.min(12, Math.trunc(decimals)));
  const safe = normalizeZero(value);
  const rounded = Number(safe.toFixed(digits));
  const absFormatted = getPtFormatter(digits, digits).format(Math.abs(rounded));

  if (rounded > 0) {
    return `+${absFormatted}`;
  }
  if (rounded < 0) {
    return `${MINUS_SIGN}${absFormatted}`;
  }
  return absFormatted;
}

export interface FormatPctOptions {
  /**
   * Quando `true` (padrão), interpreta `value` como proporção (`0.125 -> "12,5%"`).
   * Quando `false`, interpreta `value` já em pontos percentuais (`12.5 -> "12,5%"`).
   */
  fromRatio?: boolean;
}

/**
 * Formata percentual em PT-BR (padrão: proporção `[0, 1]` multiplicada por 100).
 */
export function formatPctPt(
  value: number,
  decimals = 1,
  options?: FormatPctOptions,
): string {
  if (Number.isNaN(value)) {
    return '—';
  }
  if (!Number.isFinite(value)) {
    return value > 0 ? '∞' : `${MINUS_SIGN}∞`;
  }
  const fromRatio = options?.fromRatio ?? true;
  const scaled = fromRatio ? value * 100 : value;
  return `${formatPt(scaled, decimals)}%`;
}

/**
 * Formata inteiro arredondado em PT-BR com separador de milhar (`12345 -> "12.345"`).
 */
export function formatIntPt(value: number): string {
  if (Number.isNaN(value)) {
    return '—';
  }
  if (!Number.isFinite(value)) {
    return value > 0 ? '∞' : `${MINUS_SIGN}∞`;
  }
  const rounded = Math.round(value);
  const safe = Object.is(rounded, -0) ? 0 : rounded;
  const absFormatted = getPtFormatter(0, 0).format(Math.abs(safe));
  return safe < 0 ? `${MINUS_SIGN}${absFormatted}` : absFormatted;
}
