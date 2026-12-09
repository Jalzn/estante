import { type JSX, type KeyboardEvent, useMemo, useState } from 'react';
import { z } from 'zod';
import {
  CHART_COLORS,
  CHART_DASH_PATTERNS,
  ControlsGrid,
  KpiCard,
  KpiStrip,
  type KpiTone,
  type LabPresetItem,
  LabShell,
  ParamSlider,
  RegimeBanner,
  type RegimeTone,
  SVG_TOKENS,
  SvgPlotFrame,
  VizPanel,
  formatIntPt,
  formatPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const RECURRENCE_PRESET_IDS = [
  'fibonacci',
  'raiz-dupla',
  'oscilacao-complexa',
  'amortecida',
] as const;

export type RecurrencePresetId = (typeof RECURRENCE_PRESET_IDS)[number];

export const recurrencePresetSchema = z.enum(RECURRENCE_PRESET_IDS);

export const recurrenceGrowthLabPropsSchema = z
  .object({
    preset: recurrencePresetSchema.optional(),
    c1: z.number().min(-4).max(4).optional(),
    c2: z.number().min(-4).max(4).optional(),
    a0: z.number().min(-5).max(5).optional(),
    a1: z.number().min(-5).max(5).optional(),
  })
  .strict();

export type RecurrenceGrowthLabProps = z.infer<typeof recurrenceGrowthLabPropsSchema>;

export const DEFAULT_RECURRENCE_GROWTH_LAB_PROPS: RecurrenceGrowthLabProps = {
  preset: 'fibonacci',
  c1: 1,
  c2: 1,
  a0: 0,
  a1: 1,
};

export interface RecurrencePresetDefinition extends LabPresetItem {
  id: RecurrencePresetId;
  c1: number;
  c2: number;
  a0: number;
  a1: number;
  description: string;
}

export const RECURRENCE_PRESETS: readonly RecurrencePresetDefinition[] = [
  {
    id: 'fibonacci',
    label: 'Fibonacci (Duas Raízes Reais)',
    title: 'aₙ = aₙ₋₁ + aₙ₋₂ com a₀ = 0, a₁ = 1: Δ = 5 > 0, raízes φ ≈ 1,618 e ψ ≈ −0,618',
    c1: 1,
    c2: 1,
    a0: 0,
    a1: 1,
    description: 'Duas raízes reais distintas com razão áurea dominante φ ≈ 1,618',
  },
  {
    id: 'raiz-dupla',
    label: 'Raiz Dupla (Termo n·rⁿ)',
    title: 'aₙ = 4·aₙ₋₁ − 4·aₙ₋₂ com a₀ = 1, a₁ = 4: Δ = 0, raiz dupla r₀ = 2 e solução aₙ = (1 + n)·2ⁿ',
    c1: 4,
    c2: -4,
    a0: 1,
    a1: 4,
    description: 'Discriminante nulo Δ = 0 gera raiz dupla r₀ = 2 e termo polinomial n·2ⁿ',
  },
  {
    id: 'oscilacao-complexa',
    label: 'Oscilação Complexa',
    title: 'aₙ = aₙ₋₁ − aₙ₋₂ com a₀ = 1, a₁ = 1: Δ = −3 < 0, |r| = 1 e oscilação pura de período 6',
    c1: 1,
    c2: -1,
    a0: 1,
    a1: 1,
    description: 'Raízes complexas conjugadas sobre o círculo unitário (ρ = 1, θ = 60°, período 6)',
  },
  {
    id: 'amortecida',
    label: 'Decaimento Amortecido',
    title: 'aₙ = 0,6·aₙ₋₁ − 0,25·aₙ₋₂ com a₀ = 4, a₁ = 1: Δ = −0,64 < 0, ρ = 0,5 < 1 converge a 0',
    c1: 0.6,
    c2: -0.25,
    a0: 4,
    a1: 1,
    description: 'Raízes dentro do círculo unitário (ρ = 0,5 < 1) com decaimento assintótico a zero',
  },
] as const;

export interface RecurrenceGrowthLabState {
  preset: RecurrencePresetId;
  c1: number;
  c2: number;
  a0: number;
  a1: number;
}

export type RecurrenceRegime =
  | 'real-distinct'
  | 'repeated-root'
  | 'complex-conjugate';

export type RecurrenceStability = 'divergente' | 'marginal' | 'amortecida';

export type SequenceScaleMode = 'linear' | 'log';

export interface ComplexRoot {
  re: number;
  im: number;
  modulus: number;
  angleRad: number;
  angleDeg: number;
}

export interface RealDistinctParams {
  r1: number;
  r2: number;
  alpha: number;
  beta: number;
}

export interface RepeatedRootParams {
  r0: number;
  A: number;
  B: number;
  isZeroRoot: boolean;
}

export interface ComplexConjugateParams {
  sigma: number;
  omega: number;
  rho: number;
  thetaRad: number;
  thetaDeg: number;
  P: number;
  Q: number;
  amplitude: number;
}

export interface RecurrenceSolution {
  c1: number;
  c2: number;
  a0: number;
  a1: number;
  discriminant: number;
  regime: RecurrenceRegime;
  stability: RecurrenceStability;
  spectralRadius: number;
  roots: [ComplexRoot, ComplexRoot];
  realParams: RealDistinctParams | null;
  repeatedParams: RepeatedRootParams | null;
  complexParams: ComplexConjugateParams | null;
  characteristicEqText: string;
  recurrenceEqText: string;
  closedFormText: string;
}

export interface RecurrencePoint {
  n: number;
  iterated: number;
  closedForm: number;
  absError: number;
}

export interface RecurrenceAnalysis {
  solution: RecurrenceSolution;
  points: RecurrencePoint[];
  maxAbsError: number;
  matchedPresetId: RecurrencePresetId | null;
  regimeBanner: {
    tone: RegimeTone;
    tag: string;
    text: string;
    meta: string;
  };
}

const DELTA_EPS = 1e-9;
const STABILITY_EPS = 1e-6;
const ZERO_EPS = 1e-11;
const DEFAULT_MAX_N = 12;

const SUPERSCRIPT_MAP: Record<string, string> = {
  '0': '⁰',
  '1': '¹',
  '2': '²',
  '3': '³',
  '4': '⁴',
  '5': '⁵',
  '6': '⁶',
  '7': '⁷',
  '8': '⁸',
  '9': '⁹',
  '-': '⁻',
  '−': '⁻',
};

const SUBSCRIPT_DIGITS = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'] as const;

function toSuperscript(value: number | string): string {
  return String(value)
    .split('')
    .map((ch) => SUPERSCRIPT_MAP[ch] ?? ch)
    .join('');
}

function toSubscript(n: number): string {
  return String(Math.trunc(n))
    .split('')
    .map((ch) => (ch === '-' ? '₋' : SUBSCRIPT_DIGITS[Number(ch)] ?? ch))
    .join('');
}

function normalizeZero(v: number): number {
  return Math.abs(v) < ZERO_EPS ? 0 : v;
}

/**
 * Formata um número de forma compacta em PT-BR (remove zeros à direita desnecessários,
 * mantendo vírgula decimal e sinal menos tipográfico).
 */
function formatCleanPt(value: number, maxDecimals = 3): string {
  const safe = normalizeZero(value);
  if (!Number.isFinite(safe)) {
    return formatPt(safe, 2);
  }
  const rounded = Number(safe.toFixed(maxDecimals));
  if (Math.abs(rounded - Math.round(rounded)) < 1e-9) {
    return formatIntPt(Math.round(rounded));
  }
  const fixed = Math.abs(rounded).toFixed(maxDecimals).replace(/0+$/, '').replace(/\.$/, '');
  const parts = fixed.split('.');
  const intFormatted = formatIntPt(Number(parts[0]));
  const formatted = parts[1] ? `${intFormatted},${parts[1]}` : intFormatted;
  return rounded < 0 ? `−${formatted}` : formatted;
}

function formatScientificPt(value: number, sigDecimals = 2): string {
  const safe = normalizeZero(value);
  if (safe === 0) return '0';
  if (!Number.isFinite(safe)) return formatPt(safe, 2);
  const absVal = Math.abs(safe);
  const exp = Math.floor(Math.log10(absVal));
  const mantissa = absVal / Math.pow(10, exp);
  const sign = safe < 0 ? '−' : '';
  return `${sign}${formatPt(mantissa, sigDecimals)}×10${toSuperscript(exp)}`;
}

/**
 * Formata valores da sequência para KPIs e rótulos (inteiros exatos, decimais curtos
 * ou notação científica limpa para magnitudes muito grandes ou muito pequenas).
 */
export function formatTermPt(value: number): string {
  const safe = normalizeZero(value);
  if (safe === 0) return '0';
  if (!Number.isFinite(safe)) return formatPt(safe, 2);
  const absVal = Math.abs(safe);
  if (absVal >= 1e6) {
    return formatScientificPt(safe, 2);
  }
  if (absVal < 1e-3) {
    return formatScientificPt(safe, 2);
  }
  if (Math.abs(safe - Math.round(safe)) < 1e-7) {
    return formatIntPt(Math.round(safe));
  }
  if (absVal >= 100) {
    return formatPt(safe, 1);
  }
  if (absVal >= 1) {
    return formatCleanPt(safe, 2);
  }
  return formatCleanPt(safe, 3);
}

function formatPowerBase(base: number): string {
  const safe = normalizeZero(base);
  const str = formatCleanPt(safe, 3);
  if (safe < 0 || str.includes(',')) {
    return `(${str})`;
  }
  return str;
}

function formatCharacteristicEq(c1: number, c2: number): string {
  const parts: string[] = ['r²'];
  const negC1 = normalizeZero(-c1);
  const negC2 = normalizeZero(-c2);

  if (negC1 !== 0) {
    const sign = negC1 > 0 ? '+' : '−';
    const absVal = Math.abs(negC1);
    const coeff = Math.abs(absVal - 1) < 1e-9 ? '' : `${formatCleanPt(absVal, 2)}·`;
    parts.push(`${sign} ${coeff}r`);
  }
  if (negC2 !== 0) {
    const sign = negC2 > 0 ? '+' : '−';
    parts.push(`${sign} ${formatCleanPt(Math.abs(negC2), 2)}`);
  }
  return `${parts.join(' ')} = 0`;
}

function formatRecurrenceEq(c1: number, c2: number): string {
  const s1 = normalizeZero(c1);
  const s2 = normalizeZero(c2);
  const terms: string[] = [];

  if (s1 !== 0) {
    const neg = s1 < 0;
    const abs1 = Math.abs(s1);
    const coeff = Math.abs(abs1 - 1) < 1e-9 ? '' : `${formatCleanPt(abs1, 2)}·`;
    terms.push(`${neg ? '−' : ''}${coeff}aₙ₋₁`);
  }

  if (s2 !== 0) {
    const neg = s2 < 0;
    const abs2 = Math.abs(s2);
    const coeff = Math.abs(abs2 - 1) < 1e-9 ? '' : `${formatCleanPt(abs2, 2)}·`;
    if (terms.length === 0) {
      terms.push(`${neg ? '−' : ''}${coeff}aₙ₋₂`);
    } else {
      terms.push(`${neg ? '− ' : '+ '}${coeff}aₙ₋₂`);
    }
  }

  return terms.length > 0 ? `aₙ = ${terms.join(' ')}` : 'aₙ = 0 (n ≥ 2)';
}

function buildClosedFormText(
  regime: RecurrenceRegime,
  a0: number,
  a1: number,
  realParams: RealDistinctParams | null,
  repeatedParams: RepeatedRootParams | null,
  complexParams: ComplexConjugateParams | null,
): string {
  if (Math.abs(a0) < ZERO_EPS && Math.abs(a1) < ZERO_EPS) {
    return 'aₙ = 0';
  }

  if (regime === 'real-distinct' && realParams) {
    const { r1, r2, alpha, beta } = realParams;
    const pieces: string[] = [];

    const appendTerm = (coeff: number, root: number, isFirst: boolean) => {
      const c = normalizeZero(coeff);
      if (Math.abs(c) < 1e-6) return;
      const sign = c < 0 ? '−' : '+';
      const absC = Math.abs(c);
      const rSafe = normalizeZero(root);
      const basePart =
        rSafe === 0
          ? '0ⁿ'
          : `${formatPowerBase(rSafe)}ⁿ`;
      const coeffPrefix = `${formatCleanPt(absC, 3)}·`;
      if (isFirst) {
        pieces.push(`${c < 0 ? '−' : ''}${coeffPrefix}${basePart}`);
      } else {
        pieces.push(`${sign} ${coeffPrefix}${basePart}`);
      }
    };

    appendTerm(alpha, r1, true);
    appendTerm(beta, r2, pieces.length === 0);

    return pieces.length > 0 ? `aₙ = ${pieces.join(' ')}` : 'aₙ = 0';
  }

  if (regime === 'repeated-root' && repeatedParams) {
    const { r0, A, B, isZeroRoot } = repeatedParams;
    if (isZeroRoot) {
      return `a₀ = ${formatCleanPt(a0, 2)}, a₁ = ${formatCleanPt(a1, 2)}, aₙ = 0 (n ≥ 2)`;
    }
    const aSafe = normalizeZero(A);
    const bSafe = normalizeZero(B);
    const baseStr = `${formatPowerBase(r0)}ⁿ`;

    if (Math.abs(bSafe) < 1e-6) {
      return `aₙ = ${formatCleanPt(aSafe, 3)}·${baseStr}`;
    }
    if (Math.abs(aSafe) < 1e-6) {
      return `aₙ = ${formatCleanPt(bSafe, 3)}·n·${baseStr}`;
    }

    const bSign = bSafe > 0 ? '+' : '−';
    const bAbs = Math.abs(bSafe);
    return `aₙ = (${formatCleanPt(aSafe, 3)} ${bSign} ${formatCleanPt(bAbs, 3)}·n)·${baseStr}`;
  }

  if (regime === 'complex-conjugate' && complexParams) {
    const { rho, thetaDeg, P, Q } = complexParams;
    const angleStr = `${formatCleanPt(thetaDeg, 1)}°`;
    const pSafe = normalizeZero(P);
    const qSafe = normalizeZero(Q);

    const innerParts: string[] = [];
    if (Math.abs(pSafe) >= 1e-6) {
      innerParts.push(`${formatCleanPt(pSafe, 3)}·cos(${angleStr}·n)`);
    }
    if (Math.abs(qSafe) >= 1e-6) {
      const qSign = qSafe > 0 ? '+' : '−';
      const qAbs = formatCleanPt(Math.abs(qSafe), 3);
      if (innerParts.length === 0) {
        innerParts.push(`${qSafe < 0 ? '−' : ''}${qAbs}·sen(${angleStr}·n)`);
      } else {
        innerParts.push(`${qSign} ${qAbs}·sen(${angleStr}·n)`);
      }
    }

    const trigStr = innerParts.length > 0 ? innerParts.join(' ') : '0';
    const rhoStr = `${formatPowerBase(rho)}ⁿ`;
    return `aₙ = ${rhoStr} · (${trigStr})`;
  }

  return 'aₙ = 0';
}

export function getPresetConfig(id: RecurrencePresetId): RecurrencePresetDefinition {
  return (
    RECURRENCE_PRESETS.find((item) => item.id === id) ?? RECURRENCE_PRESETS[0]
  );
}

export function resolveInitialState(
  props: RecurrenceGrowthLabProps,
): RecurrenceGrowthLabState {
  const preset: RecurrencePresetId = props.preset ?? 'fibonacci';
  const presetDef = getPresetConfig(preset);

  return {
    preset,
    c1: props.c1 ?? presetDef.c1,
    c2: props.c2 ?? presetDef.c2,
    a0: props.a0 ?? presetDef.a0,
    a1: props.a1 ?? presetDef.a1,
  };
}

export function statesEqual(
  a: RecurrenceGrowthLabState,
  b: RecurrenceGrowthLabState,
): boolean {
  return (
    a.preset === b.preset &&
    Math.abs(a.c1 - b.c1) < 1e-9 &&
    Math.abs(a.c2 - b.c2) < 1e-9 &&
    Math.abs(a.a0 - b.a0) < 1e-9 &&
    Math.abs(a.a1 - b.a1) < 1e-9
  );
}

function makeComplexRoot(re: number, im: number): ComplexRoot {
  const safeRe = normalizeZero(re);
  const safeIm = normalizeZero(im);
  const modulus = Math.hypot(safeRe, safeIm);
  const angleRad = Math.atan2(safeIm, safeRe);
  const angleDeg = (angleRad * 180) / Math.PI;
  return {
    re: safeRe,
    im: safeIm,
    modulus,
    angleRad,
    angleDeg,
  };
}

/**
 * Resolve analiticamente a recorrência linear homogênea de 2.ª ordem
 * `aₙ = c₁·aₙ₋₁ + c₂·aₙ₋₂` com condições iniciais `(a₀, a₁)`,
 * classificando discriminante, raízes características, regime e estabilidade.
 */
export function solveRecurrence2(
  c1: number,
  c2: number,
  a0: number,
  a1: number,
): RecurrenceSolution {
  const rawDiscriminant = c1 * c1 + 4 * c2;
  const discriminant = Math.abs(rawDiscriminant) <= DELTA_EPS ? 0 : rawDiscriminant;

  let regime: RecurrenceRegime;
  let roots: [ComplexRoot, ComplexRoot];
  let spectralRadius: number;
  let realParams: RealDistinctParams | null = null;
  let repeatedParams: RepeatedRootParams | null = null;
  let complexParams: ComplexConjugateParams | null = null;

  if (discriminant > 0) {
    regime = 'real-distinct';
    const sqrtD = Math.sqrt(discriminant);
    const candA = (c1 + sqrtD) / 2;
    const candB = (c1 - sqrtD) / 2;
    // Ordena r1 como a raiz de maior módulo (em empate, a positiva primeiro)
    const [r1, r2] =
      Math.abs(candA) > Math.abs(candB) + 1e-12 ||
      (Math.abs(Math.abs(candA) - Math.abs(candB)) <= 1e-12 && candA >= candB)
        ? [candA, candB]
        : [candB, candA];

    const denom = r1 - r2;
    const alpha = (a1 - a0 * r2) / denom;
    const beta = (a0 * r1 - a1) / denom;

    realParams = {
      r1: normalizeZero(r1),
      r2: normalizeZero(r2),
      alpha: normalizeZero(alpha),
      beta: normalizeZero(beta),
    };
    roots = [makeComplexRoot(r1, 0), makeComplexRoot(r2, 0)];
    spectralRadius = Math.max(Math.abs(r1), Math.abs(r2));
  } else if (discriminant === 0) {
    regime = 'repeated-root';
    const r0 = normalizeZero(c1 / 2);
    const isZeroRoot = Math.abs(r0) < ZERO_EPS;
    const A = normalizeZero(a0);
    const B = isZeroRoot ? 0 : normalizeZero(a1 / r0 - a0);

    repeatedParams = { r0, A, B, isZeroRoot };
    const rootObj = makeComplexRoot(r0, 0);
    roots = [rootObj, rootObj];
    spectralRadius = Math.abs(r0);
  } else {
    regime = 'complex-conjugate';
    const sigma = normalizeZero(c1 / 2);
    const omega = Math.sqrt(-discriminant) / 2;
    const rho = Math.hypot(sigma, omega);
    const thetaRad = Math.atan2(omega, sigma);
    const thetaDeg = (thetaRad * 180) / Math.PI;
    const P = normalizeZero(a0);
    const Q = normalizeZero((a1 - a0 * sigma) / omega);
    const amplitude = Math.hypot(P, Q);

    complexParams = {
      sigma,
      omega,
      rho,
      thetaRad,
      thetaDeg,
      P,
      Q,
      amplitude,
    };
    roots = [makeComplexRoot(sigma, omega), makeComplexRoot(sigma, -omega)];
    spectralRadius = rho;
  }

  let stability: RecurrenceStability;
  if (spectralRadius < 1 - STABILITY_EPS) {
    stability = 'amortecida';
  } else if (spectralRadius > 1 + STABILITY_EPS) {
    stability = 'divergente';
  } else if (
    regime === 'repeated-root' &&
    repeatedParams &&
    Math.abs(repeatedParams.B) > 1e-8
  ) {
    // Raiz dupla sobre o círculo unitário |r₀| = 1 produz crescimento linear n·(±1)ⁿ
    stability = 'divergente';
  } else {
    stability = 'marginal';
  }

  const characteristicEqText = formatCharacteristicEq(c1, c2);
  const recurrenceEqText = formatRecurrenceEq(c1, c2);
  const closedFormText = buildClosedFormText(
    regime,
    a0,
    a1,
    realParams,
    repeatedParams,
    complexParams,
  );

  return {
    c1,
    c2,
    a0,
    a1,
    discriminant,
    regime,
    stability,
    spectralRadius,
    roots,
    realParams,
    repeatedParams,
    complexParams,
    characteristicEqText,
    recurrenceEqText,
    closedFormText,
  };
}

/**
 * Calcula os termos `[a₀, a₁, ..., a_{maxN}]` diretamente por iteração da recorrência
 * `aₙ = c₁·aₙ₋₁ + c₂·aₙ₋₂`.
 */
export function iterateRecurrence2(
  c1: number,
  c2: number,
  a0: number,
  a1: number,
  maxN: number = DEFAULT_MAX_N,
): number[] {
  const limit = Math.max(0, Math.trunc(maxN));
  if (limit === 0) return [a0];
  const values: number[] = [a0, a1];
  for (let n = 2; n <= limit; n += 1) {
    values.push(c1 * values[n - 1] + c2 * values[n - 2]);
  }
  return values;
}

/**
 * Avalia a fórmula fechada da recorrência no índice inteiro `n >= 0`.
 */
export function evaluateClosedForm2(
  solution: RecurrenceSolution,
  n: number,
): number {
  const k = Math.max(0, Math.trunc(n));

  if (solution.regime === 'real-distinct' && solution.realParams) {
    const { r1, r2, alpha, beta } = solution.realParams;
    const p1 = k === 0 ? 1 : Math.pow(r1, k);
    const p2 = k === 0 ? 1 : Math.pow(r2, k);
    return alpha * p1 + beta * p2;
  }

  if (solution.regime === 'repeated-root' && solution.repeatedParams) {
    const { r0, A, B, isZeroRoot } = solution.repeatedParams;
    if (isZeroRoot) {
      if (k === 0) return solution.a0;
      if (k === 1) return solution.a1;
      return 0;
    }
    const p0 = k === 0 ? 1 : Math.pow(r0, k);
    return (A + B * k) * p0;
  }

  if (solution.regime === 'complex-conjugate' && solution.complexParams) {
    const { rho, thetaRad, P, Q } = solution.complexParams;
    const mag = k === 0 ? 1 : Math.pow(rho, k);
    return mag * (P * Math.cos(k * thetaRad) + Q * Math.sin(k * thetaRad));
  }

  return 0;
}

export function analyzeRecurrenceState(
  state: RecurrenceGrowthLabState,
  maxN: number = DEFAULT_MAX_N,
): RecurrenceAnalysis {
  const solution = solveRecurrence2(state.c1, state.c2, state.a0, state.a1);
  const iterated = iterateRecurrence2(state.c1, state.c2, state.a0, state.a1, maxN);

  const points: RecurrencePoint[] = iterated.map((val, n) => {
    const closedForm = evaluateClosedForm2(solution, n);
    return {
      n,
      iterated: val,
      closedForm,
      absError: Math.abs(val - closedForm),
    };
  });

  const maxAbsError = points.reduce((acc, pt) => Math.max(acc, pt.absError), 0);

  const matchedPreset = RECURRENCE_PRESETS.find(
    (preset) =>
      Math.abs(preset.c1 - state.c1) < 1e-6 &&
      Math.abs(preset.c2 - state.c2) < 1e-6 &&
      Math.abs(preset.a0 - state.a0) < 1e-6 &&
      Math.abs(preset.a1 - state.a1) < 1e-6,
  );

  let regimeBanner: RecurrenceAnalysis['regimeBanner'];
  const rhoFmt = formatPt(solution.spectralRadius, 3);

  if (solution.regime === 'repeated-root' && solution.repeatedParams) {
    const { r0, B, isZeroRoot } = solution.repeatedParams;
    if (isZeroRoot) {
      regimeBanner = {
        tone: 'info',
        tag: 'Raiz dupla nula · r₀ = 0',
        text: 'Com c₁ = 0 e c₂ = 0, o polinômio r² = 0 anula a sequência em dois passos (aₙ = 0 para todo n ≥ 2), qualquer que sejam a₀ e a₁.',
        meta: 'Δ = 0 · r₀ = 0 (mult. 2)',
      };
    } else if (solution.stability === 'amortecida') {
      regimeBanner = {
        tone: 'ok',
        tag: 'Raiz dupla amortecida · n·r₀ⁿ → 0',
        text: `Como Δ = 0, a raiz dupla r₀ = ${formatCleanPt(r0, 3)} gera o fator polinomial n·r₀ⁿ (bloco de Jordan 2×2). Ainda assim, como |r₀| = ${rhoFmt} < 1, o decaimento exponencial vence o fator linear n e aₙ → 0.`,
        meta: `Δ = 0 · r₀ = ${formatCleanPt(r0, 3)} · ρ < 1`,
      };
    } else {
      const hasLinearTerm = Math.abs(B) > 1e-6;
      regimeBanner = {
        tone: 'warn',
        tag: 'Raiz dupla · Emergência do termo n·r₀ⁿ',
        text: hasLinearTerm
          ? `Discriminante nulo (Δ = 0) colapsa as duas raízes em r₀ = ${formatCleanPt(r0, 3)}. Sem duas soluções exponenciais independentes, emerge o termo polinomial n·r₀ⁿ (bloco de Jordan), acelerando o crescimento acima de r₀ⁿ puro.`
          : `Discriminante nulo (Δ = 0) gera raiz dupla r₀ = ${formatCleanPt(r0, 3)}, mas as condições iniciais escolhidas anulam o coeficiente B de n·r₀ⁿ, deixando apenas o modo exponencial puro A·r₀ⁿ.`,
        meta: `Δ = 0 · r₀ = ${formatCleanPt(r0, 3)} · ρ = ${rhoFmt}`,
      };
    }
  } else if (solution.regime === 'complex-conjugate' && solution.complexParams) {
    const { thetaDeg, rho } = solution.complexParams;
    const angleFmt = `${formatCleanPt(thetaDeg, 1)}°`;
    if (solution.stability === 'amortecida') {
      regimeBanner = {
        tone: 'ok',
        tag: 'Estabilidade assintótica · Espiral amortecida',
        text: `Com Δ < 0 e raio espectral ρ = ${rhoFmt} < 1, o par conjugado reside no interior do círculo unitário |z| < 1: a sequência oscila com passo angular θ = ${angleFmt} sob o envelope ±C·ρⁿ e converge exponencialmente para 0.`,
        meta: `ρ = ${rhoFmt} < 1 · θ = ${angleFmt} · aₙ → 0`,
      };
    } else if (solution.stability === 'marginal') {
      regimeBanner = {
        tone: 'info',
        tag: 'Oscilação pura na fronteira · |z| = 1',
        text: `As raízes complexas conjugadas repousam exatamente sobre o círculo unitário (ρ = ${formatPt(rho, 2)}, θ = ${angleFmt}). Sem amortecimento nem amplificação, a sequência oscila com amplitude constante dentro do envelope ±C.`,
        meta: `ρ = 1,000 · θ = ${angleFmt} · estável marginal`,
      };
    } else {
      regimeBanner = {
        tone: 'danger',
        tag: 'Oscilação divergente · |z| > 1',
        text: `As raízes complexas conjugadas estão fora do círculo unitário (ρ = ${rhoFmt} > 1, θ = ${angleFmt}): cada passo rotaciona a fase em ${angleFmt} e multiplica o envelope por ${rhoFmt}, amplificando a oscilação exponencialmente.`,
        meta: `ρ = ${rhoFmt} > 1 · θ = ${angleFmt} · diverge`,
      };
    }
  } else if (solution.realParams) {
    const { r1, r2 } = solution.realParams;
    if (solution.stability === 'amortecida') {
      regimeBanner = {
        tone: 'ok',
        tag: 'Reais distintas · Decaimento assintótico',
        text: `Ambas as raízes reais (r₁ = ${formatCleanPt(r1, 3)} e r₂ = ${formatCleanPt(r2, 3)}) estão dentro do círculo unitário (ρ = ${rhoFmt} < 1), garantindo convergência exponencial aₙ → 0.`,
        meta: `Δ > 0 · ρ = ${rhoFmt} < 1 · aₙ → 0`,
      };
    } else if (solution.stability === 'marginal') {
      regimeBanner = {
        tone: 'info',
        tag: 'Reais distintas · Fronteira |ρ| = 1',
        text: `A raiz dominante r₁ = ${formatCleanPt(r1, 3)} toca o círculo unitário (|r₁| = 1), enquanto |r₂| = ${formatCleanPt(Math.abs(r2), 3)}. A sequência tende a um patamar constante (r₁ = 1) ou alternância limitada (r₁ = −1).`,
        meta: `r₁ = ${formatCleanPt(r1, 3)} · r₂ = ${formatCleanPt(r2, 3)}`,
      };
    } else {
      const altNote =
        r1 < 0
          ? ' Como r₁ < 0, o sinal alterna a cada passo enquanto a magnitude cresce como |r₁|ⁿ.'
          : ' O termo dominante α·r₁ⁿ rapidamente supera β·r₂ⁿ e dita a taxa assintótica aₙ₊₁/aₙ → r₁.';
      regimeBanner = {
        tone: 'accent',
        tag: 'Crescimento exponencial · Duas raízes reais',
        text: `Com Δ > 0 e raiz dominante r₁ = ${formatCleanPt(r1, 3)} fora do círculo unitário (ρ = ${rhoFmt} > 1), a sequência diverge exponencialmente.${altNote}`,
        meta: `r₁ = ${formatCleanPt(r1, 3)} · r₂ = ${formatCleanPt(r2, 3)} · ρ = ${rhoFmt}`,
      };
    }
  } else {
    regimeBanner = {
      tone: 'neutral',
      tag: 'Recorrência analisada',
      text: 'Ajuste os coeficientes para explorar a transição entre raízes reais distintas, raiz dupla e par complexo conjugado.',
      meta: `ρ = ${rhoFmt}`,
    };
  }

  return {
    solution,
    points,
    maxAbsError,
    matchedPresetId: matchedPreset ? matchedPreset.id : null,
    regimeBanner,
  };
}

interface SequencePlotSvgProps {
  solution: RecurrenceSolution;
  points: RecurrencePoint[];
  scaleMode: SequenceScaleMode;
  selectedN: number;
  onSelectN: (n: number) => void;
}

function buildLinearDomain(values: number[]): { domain: [number, number]; ticks: number[] } {
  let minVal = 0;
  let maxVal = 0;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
  }

  if (Math.abs(maxVal - minVal) < 1e-9) {
    return { domain: [-1, 1], ticks: [-1, -0.5, 0, 0.5, 1] };
  }

  const span = maxVal - minVal;
  const pad = span * 0.14;
  const lo = minVal < 0 ? minVal - pad : Math.min(0, minVal - pad * 0.25);
  const hi = maxVal > 0 ? maxVal + pad : Math.max(0, maxVal + pad * 0.25);

  const step = (hi - lo) / 4;
  const ticks = [lo, lo + step, lo + 2 * step, lo + 3 * step, hi];
  return { domain: [lo, hi], ticks };
}

function buildLogDomain(logValues: number[]): { domain: [number, number]; ticks: number[] } {
  if (logValues.length === 0) {
    return { domain: [-3, 1], ticks: [-3, -2, -1, 0, 1] };
  }
  const minLog = Math.min(...logValues);
  const maxLog = Math.max(...logValues);
  const lo = Math.floor(minLog - 0.35);
  const hi = Math.ceil(maxLog + 0.45);
  const safeHi = hi <= lo ? lo + 2 : hi;

  const span = safeHi - lo;
  const tickStep = span <= 5 ? 1 : span <= 10 ? 2 : Math.ceil(span / 5);
  const ticks: number[] = [];
  for (let t = lo; t <= safeHi; t += tickStep) {
    ticks.push(t);
  }
  if (ticks[ticks.length - 1] !== safeHi) {
    ticks.push(safeHi);
  }
  return { domain: [lo, safeHi], ticks };
}

function formatLogTick(exp: number): string {
  const rounded = Math.round(exp);
  if (rounded === 0) return '1';
  if (rounded === 1) return '10';
  return `10${toSuperscript(rounded)}`;
}

function SequencePlotSvg({
  solution,
  points,
  scaleMode,
  selectedN,
  onSelectN,
}: SequencePlotSvgProps): JSX.Element {
  const maxN = points.length - 1;
  const xTicks = [0, 2, 4, 6, 8, 10, 12];

  // Amostragem da curva de referência assintótica / envelope
  const sampleCount = 72;
  const upperGuide: Array<{ n: number; y: number }> = [];
  const lowerGuide: Array<{ n: number; y: number }> = [];

  for (let i = 0; i <= sampleCount; i += 1) {
    const t = (maxN * i) / sampleCount;

    if (solution.regime === 'real-distinct' && solution.realParams) {
      const { r1, alpha } = solution.realParams;
      if (Math.abs(alpha) > 1e-8 && Math.abs(r1) > 1e-8) {
        if (r1 > 0) {
          const val = alpha * Math.pow(r1, t);
          if (Number.isFinite(val)) upperGuide.push({ n: t, y: val });
        } else {
          const env = Math.abs(alpha) * Math.pow(Math.abs(r1), t);
          if (Number.isFinite(env)) {
            upperGuide.push({ n: t, y: env });
            lowerGuide.push({ n: t, y: -env });
          }
        }
      }
    } else if (solution.regime === 'repeated-root' && solution.repeatedParams) {
      const { r0, A, B, isZeroRoot } = solution.repeatedParams;
      if (!isZeroRoot && Math.abs(r0) > 1e-8) {
        // Compara com modo puramente exponencial C·|r₀|ᵗ (sem o fator n)
        const refCoeff = Math.abs(A) > 1e-6 ? A : B;
        if (Math.abs(refCoeff) > 1e-8) {
          if (r0 > 0) {
            const val = refCoeff * Math.pow(r0, t);
            if (Number.isFinite(val)) upperGuide.push({ n: t, y: val });
          } else {
            const env = Math.abs(refCoeff) * Math.pow(Math.abs(r0), t);
            if (Number.isFinite(env)) {
              upperGuide.push({ n: t, y: env });
              lowerGuide.push({ n: t, y: -env });
            }
          }
        }
      }
    } else if (solution.regime === 'complex-conjugate' && solution.complexParams) {
      const { rho, amplitude } = solution.complexParams;
      if (amplitude > 1e-8 && rho > 1e-8) {
        const env = amplitude * Math.pow(rho, t);
        if (Number.isFinite(env)) {
          upperGuide.push({ n: t, y: env });
          lowerGuide.push({ n: t, y: -env });
        }
      }
    }
  }

  const isLog = scaleMode === 'log';
  const linearValues = [
    ...points.map((p) => p.iterated),
    ...upperGuide.map((p) => p.y),
    ...lowerGuide.map((p) => p.y),
  ];

  const logPointValues = points
    .filter((p) => Math.abs(p.iterated) > 1e-12)
    .map((p) => Math.log10(Math.abs(p.iterated)));
  const logGuideValues = upperGuide
    .filter((p) => Math.abs(p.y) > 1e-12)
    .map((p) => Math.log10(Math.abs(p.y)));

  const yConfig = isLog
    ? buildLogDomain([...logPointValues, ...logGuideValues])
    : buildLinearDomain(linearValues);

  const hasZeroInLog = isLog && points.some((p) => Math.abs(p.iterated) <= 1e-12);
  const allZeroInLog = isLog && logPointValues.length === 0;

  return (
    <SvgPlotFrame
      ariaLabel={`Gráfico da sequência aₙ de n = 0 até ${maxN} em escala ${
        isLog ? 'logarítmica de |aₙ|' : 'linear'
      }`}
      width={500}
      height={272}
      margin={{ top: 18, right: 18, bottom: 40, left: 62 }}
      xDomain={[0, maxN]}
      yDomain={yConfig.domain}
      xTicks={xTicks}
      yTicks={yConfig.ticks}
      formatXTick={(v) => formatIntPt(v)}
      formatYTick={(v) => (isLog ? formatLogTick(v) : formatTermPt(v))}
      xLabel="Índice n"
      yLabel={isLog ? 'log₁₀ |aₙ|' : 'Valor aₙ'}
      showGrid={true}
      showZeroLines={!isLog}
    >
      {(ctx) => {
        const toPath = (series: Array<{ n: number; y: number }>): string => {
          const cmds: string[] = [];
          let started = false;
          for (const pt of series) {
            const rawY = isLog ? (Math.abs(pt.y) > 1e-12 ? Math.log10(Math.abs(pt.y)) : null) : pt.y;
            if (rawY === null || !Number.isFinite(rawY)) {
              started = false;
              continue;
            }
            const clampedY = Math.max(ctx.yDomain[0], Math.min(ctx.yDomain[1], rawY));
            const px = ctx.xScale(pt.n);
            const py = ctx.yScale(clampedY);
            cmds.push(`${started ? 'L' : 'M'}${px.toFixed(1)},${py.toFixed(1)}`);
            started = true;
          }
          return cmds.join(' ');
        };

        const upperGuidePath = toPath(upperGuide);
        const lowerGuidePath = !isLog ? toPath(lowerGuide) : '';

        const sequenceSegments: string[] = [];
        let segActive = false;
        for (const pt of points) {
          const val = isLog
            ? Math.abs(pt.iterated) > 1e-12
              ? Math.log10(Math.abs(pt.iterated))
              : null
            : pt.iterated;
          if (val === null || !Number.isFinite(val)) {
            segActive = false;
            continue;
          }
          const px = ctx.xScale(pt.n);
          const py = ctx.yScale(val);
          sequenceSegments.push(`${segActive ? 'L' : 'M'}${px.toFixed(1)},${py.toFixed(1)}`);
          segActive = true;
        }
        const seqPath = sequenceSegments.join(' ');
        const zeroY = !isLog ? ctx.yScale(0) : ctx.innerHeight;

        const selectedPoint = points[selectedN] ?? points[points.length - 1];
        const selectedPlotVal = isLog
          ? Math.abs(selectedPoint.iterated) > 1e-12
            ? Math.log10(Math.abs(selectedPoint.iterated))
            : null
          : selectedPoint.iterated;

        return (
          <g>
            {/* Curva assintótica / envelope (tracejado Okabe-Ito --chart-2) */}
            {upperGuidePath && (
              <path
                d={upperGuidePath}
                fill="none"
                stroke={CHART_COLORS[1]}
                strokeWidth={1.75}
                strokeDasharray={CHART_DASH_PATTERNS[1]}
                opacity={0.9}
              />
            )}
            {lowerGuidePath && (
              <path
                d={lowerGuidePath}
                fill="none"
                stroke={CHART_COLORS[1]}
                strokeWidth={1.75}
                strokeDasharray={CHART_DASH_PATTERNS[1]}
                opacity={0.9}
              />
            )}

            {/* Hastes discretas (modo linear) */}
            {!isLog &&
              points.map((pt) => {
                const px = ctx.xScale(pt.n);
                const py = ctx.yScale(pt.iterated);
                const isSel = pt.n === selectedN;
                return (
                  <line
                    key={`stem-${pt.n}`}
                    x1={px}
                    x2={px}
                    y1={zeroY}
                    y2={py}
                    stroke={isSel ? CHART_COLORS[0] : SVG_TOKENS.borderStrong}
                    strokeWidth={isSel ? 1.8 : 1}
                    opacity={isSel ? 0.8 : 0.35}
                  />
                );
              })}

            {/* Polilinha ligando os termos discretos (--chart-1) */}
            {seqPath && (
              <path
                d={seqPath}
                fill="none"
                stroke={CHART_COLORS[0]}
                strokeWidth={2.1}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            )}

            {/* Pontos discretos interativos */}
            {points.map((pt) => {
              const px = ctx.xScale(pt.n);
              const isZeroInLog = isLog && Math.abs(pt.iterated) <= 1e-12;
              const isSel = pt.n === selectedN;

              const handleKey = (event: KeyboardEvent<SVGGElement>) => {
                if (event.key === 'Enter' || event.key === ' ') {
                  event.preventDefault();
                  onSelectN(pt.n);
                }
              };

              if (isZeroInLog) {
                return (
                  <g
                    key={`pt-${pt.n}`}
                    role="button"
                    tabIndex={0}
                    aria-label={`Termo a${pt.n} = 0 (fora da escala logarítmica)`}
                    onClick={() => onSelectN(pt.n)}
                    onKeyDown={handleKey}
                    style={{ cursor: 'pointer' }}
                  >
                    <circle
                      cx={px}
                      cy={ctx.innerHeight - 6}
                      r={4}
                      fill={SVG_TOKENS.paper}
                      stroke={isSel ? CHART_COLORS[1] : SVG_TOKENS.muted}
                      strokeWidth={1.6}
                      strokeDasharray="2 2"
                    />
                  </g>
                );
              }

              const plotY = isLog ? Math.log10(Math.abs(pt.iterated)) : pt.iterated;
              const py = ctx.yScale(plotY);

              return (
                <g
                  key={`pt-${pt.n}`}
                  role="button"
                  tabIndex={0}
                  aria-label={`Termo a${pt.n} = ${formatTermPt(pt.iterated)}`}
                  onClick={() => onSelectN(pt.n)}
                  onKeyDown={handleKey}
                  style={{ cursor: 'pointer' }}
                >
                  {/* Área de clique generosa invisível */}
                  <circle cx={px} cy={py} r={12} fill="transparent" />
                  {isSel && (
                    <circle
                      cx={px}
                      cy={py}
                      r={8}
                      fill={SVG_TOKENS.accentSoft}
                      stroke={CHART_COLORS[0]}
                      strokeWidth={1.5}
                    />
                  )}
                  <circle
                    cx={px}
                    cy={py}
                    r={isSel ? 4.8 : 3.6}
                    fill={isSel ? CHART_COLORS[0] : SVG_TOKENS.paper}
                    stroke={CHART_COLORS[0]}
                    strokeWidth={2}
                  />
                </g>
              );
            })}

            {/* Anotação direta do ponto selecionado */}
            {selectedPlotVal !== null && Number.isFinite(selectedPlotVal) && (
              (() => {
                const px = ctx.xScale(selectedPoint.n);
                const py = ctx.yScale(selectedPlotVal);
                const labelText = `a${toSubscript(selectedPoint.n)} = ${formatTermPt(selectedPoint.iterated)}`;
                const placeLeft = selectedPoint.n >= maxN - 3;
                const placeBelow = py < 26;
                return (
                  <g pointerEvents="none">
                    <text
                      x={placeLeft ? px - 10 : px + 10}
                      y={placeBelow ? py + 18 : py - 10}
                      textAnchor={placeLeft ? 'end' : 'start'}
                      fill={SVG_TOKENS.ink}
                      fontSize={11}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontMono}
                    >
                      {labelText}
                    </text>
                  </g>
                );
              })()
            )}

            {allZeroInLog && (
              <text
                x={ctx.innerWidth / 2}
                y={ctx.innerHeight / 2}
                textAnchor="middle"
                fill={SVG_TOKENS.muted}
                fontSize={11.5}
                fontFamily={SVG_TOKENS.fontSans}
              >
                Sequência identicamente nula (aₙ = 0)
              </text>
            )}

            {hasZeroInLog && !allZeroInLog && (
              <text
                x={ctx.innerWidth - 4}
                y={ctx.innerHeight - 6}
                textAnchor="end"
                fill={SVG_TOKENS.muted}
                fontSize={10}
                fontFamily={SVG_TOKENS.fontSans}
              >
                ○ aₙ = 0 (fora de log)
              </text>
            )}
          </g>
        );
      }}
    </SvgPlotFrame>
  );
}

interface ComplexPlaneSvgProps {
  solution: RecurrenceSolution;
}

function ComplexPlaneSvg({ solution }: ComplexPlaneSvgProps): JSX.Element {
  const width = 380;
  const height = 304;
  const cx = 190;
  const cy = 154;
  const plotRadiusPx = 114;

  const maxMod = Math.max(1, solution.spectralRadius);
  const domainRadius =
    maxMod <= 1.2
      ? 1.6
      : maxMod <= 2.2
        ? 2.6
        : Math.ceil((maxMod + 0.45) * 2) / 2;

  const scale = plotRadiusPx / domainRadius;
  const toX = (re: number) => cx + re * scale;
  const toY = (im: number) => cy - im * scale;
  const unitR = 1 * scale;

  const [r1, r2] = solution.roots;
  const unitLabelOnLeft = r1.re >= 0;
  const unitLabelOnTop = solution.regime === 'real-distinct';

  const realRootValues =
    solution.regime === 'real-distinct'
      ? [r1.re, r2.re]
      : solution.regime === 'repeated-root'
        ? [r1.re]
        : [];

  // Ticks discretos nos eixos Re e Im
  const tickStep = domainRadius <= 2 ? 0.5 : domainRadius <= 3.5 ? 1 : 2;
  const axisTicks: number[] = [];
  for (let v = tickStep; v <= domainRadius - 1e-6; v += tickStep) {
    axisTicks.push(v, -v);
  }

  // Arco angular θ quando as raízes são complexas
  const angleArcPath = (() => {
    if (solution.regime !== 'complex-conjugate' || !solution.complexParams) return '';
    const { thetaRad, rho } = solution.complexParams;
    const arcR = Math.min(34, Math.max(18, rho * scale * 0.45));
    const startX = cx + arcR;
    const startY = cy;
    const endX = cx + arcR * Math.cos(thetaRad);
    const endY = cy - arcR * Math.sin(thetaRad);
    const largeArc = thetaRad > Math.PI ? 1 : 0;
    return `M ${startX.toFixed(1)} ${startY.toFixed(1)} A ${arcR.toFixed(1)} ${arcR.toFixed(1)} 0 ${largeArc} 0 ${endX.toFixed(1)} ${endY.toFixed(1)}`;
  })();

  const ariaSummary =
    solution.regime === 'repeated-root'
      ? `Plano complexo mostrando raiz dupla r₀ = ${formatCleanPt(r1.re, 2)} com raio espectral ${formatPt(solution.spectralRadius, 2)} em relação ao círculo unitário`
      : solution.regime === 'complex-conjugate'
        ? `Plano complexo mostrando raízes conjugadas ${formatCleanPt(r1.re, 2)} ± ${formatCleanPt(Math.abs(r1.im), 2)}i com módulo ${formatPt(solution.spectralRadius, 2)} em relação ao círculo unitário`
        : `Plano complexo mostrando raízes reais r₁ = ${formatCleanPt(r1.re, 2)} e r₂ = ${formatCleanPt(r2.re, 2)} em relação ao círculo unitário`;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="wlab-viz-svg"
      role="img"
      aria-label={ariaSummary}
    >
      {/* Grade circular sutil no raio do domínio */}
      <circle
        cx={cx}
        cy={cy}
        r={plotRadiusPx}
        fill="none"
        stroke={SVG_TOKENS.line}
        strokeWidth={1}
      />

      {/* Disco estável |z| < 1 (preenchimento sutil + fronteira tracejada) */}
      <circle
        cx={cx}
        cy={cy}
        r={unitR}
        fill={SVG_TOKENS.okSoft}
        opacity={0.55}
      />
      <circle
        cx={cx}
        cy={cy}
        r={unitR}
        fill="none"
        stroke={CHART_COLORS[2]}
        strokeWidth={1.8}
        strokeDasharray="5 4"
      />

      {/* Rótulo direto do círculo unitário (no quadrante livre oposto às raízes) */}
      <text
        x={unitLabelOnLeft ? cx - unitR * 0.72 - 8 : cx + unitR * 0.72 + 8}
        y={unitLabelOnTop ? cy - unitR * 0.72 - 6 : cy + unitR * 0.72 + 12}
        textAnchor={unitLabelOnLeft ? 'end' : 'start'}
        fill={CHART_COLORS[2]}
        fontSize={10.5}
        fontWeight={700}
        fontFamily={SVG_TOKENS.fontMono}
      >
        |z| = 1
      </text>

      {/* Eixos Re(z) e Im(z) */}
      <line
        x1={cx - plotRadiusPx - 8}
        x2={cx + plotRadiusPx + 8}
        y1={cy}
        y2={cy}
        stroke={SVG_TOKENS.borderStrong}
        strokeWidth={1.25}
      />
      <line
        x1={cx}
        x2={cx}
        y1={cy - plotRadiusPx - 8}
        y2={cy + plotRadiusPx + 8}
        stroke={SVG_TOKENS.borderStrong}
        strokeWidth={1.25}
      />

      {/* Rótulos dos eixos */}
      <text
        x={cx + plotRadiusPx + 14}
        y={cy + 4}
        textAnchor="start"
        fill={SVG_TOKENS.ink}
        fontSize={11}
        fontWeight={600}
        fontFamily={SVG_TOKENS.fontSans}
      >
        Re(z)
      </text>
      <text
        x={cx}
        y={cy - plotRadiusPx - 14}
        textAnchor="middle"
        fill={SVG_TOKENS.ink}
        fontSize={11}
        fontWeight={600}
        fontFamily={SVG_TOKENS.fontSans}
      >
        Im(z)
      </text>

      {/* Ticks de escala */}
      {axisTicks.map((t) => {
        const px = toX(t);
        const py = toY(t);
        const isUnit = Math.abs(Math.abs(t) - 1) < 1e-6;
        const hideRealUnitTickLabel =
          isUnit && realRootValues.some((rv) => Math.abs(rv - t) < 0.45);
        return (
          <g key={`axis-${t}`} aria-hidden="true">
            <line
              x1={px}
              x2={px}
              y1={cy - 3}
              y2={cy + 3}
              stroke={SVG_TOKENS.borderStrong}
              strokeWidth={1}
            />
            {isUnit && !hideRealUnitTickLabel && (
              <text
                x={px}
                y={cy + 15}
                textAnchor="middle"
                fill={SVG_TOKENS.muted}
                fontSize={10}
                fontFamily={SVG_TOKENS.fontMono}
              >
                {t > 0 ? '1' : '−1'}
              </text>
            )}
            <line
              x1={cx - 3}
              x2={cx + 3}
              y1={py}
              y2={py}
              stroke={SVG_TOKENS.borderStrong}
              strokeWidth={1}
            />
            {isUnit && (
              <text
                x={cx - 8}
                y={py + 3.5}
                textAnchor="end"
                fill={SVG_TOKENS.muted}
                fontSize={10}
                fontFamily={SVG_TOKENS.fontMono}
              >
                {t > 0 ? 'i' : '−i'}
              </text>
            )}
          </g>
        );
      })}

      {/* Escala do contorno externo */}
      <text
        x={cx + plotRadiusPx - 2}
        y={cy + 15}
        textAnchor="end"
        fill={SVG_TOKENS.muted}
        fontSize={10}
        fontFamily={SVG_TOKENS.fontMono}
      >
        {formatCleanPt(domainRadius, 1)}
      </text>

      {/* REGIME 1: DUAS RAÍZES REAIS DISTINTAS */}
      {solution.regime === 'real-distinct' && solution.realParams && (() => {
        const x1 = toX(r1.re);
        const x2 = toX(r2.re);
        const r1OnRight = r1.re >= 0;
        const r2OnLeft = r2.re <= 0.15;

        const r1LabelY = cy - 32;
        const r2LabelY = cy + 38;

        // Folga horizontal garantida fora da circunferência unitária |z| = 1
        const r1CircleDx = Math.sqrt(Math.max(0, unitR * unitR - 22 * 22));
        const r2CircleDx = Math.sqrt(Math.max(0, unitR * unitR - 24 * 24));
        const safeRightMinX = cx + Math.max(unitR, r1CircleDx) + 10;
        const safeLeftMaxX = cx - Math.max(unitR, r2CircleDx) - 8;

        const r1LabelX = r1OnRight
          ? Math.min(width - 80, Math.max(x1 - 2, safeRightMinX))
          : Math.max(80, Math.min(x1 + 2, safeLeftMaxX));

        const r2LabelX = r2OnLeft
          ? Math.max(80, Math.min(x2 + 2, safeLeftMaxX))
          : Math.min(width - 80, Math.max(x2 - 2, safeRightMinX));

        const r1LeaderEndX = r1OnRight ? r1LabelX + 4 : r1LabelX - 4;
        const r2LeaderEndX = r2OnLeft ? r2LabelX - 4 : r2LabelX + 4;

        return (
          <g>
            {/* Raiz r₂ (secundária — recuo limpo abaixo/à esquerda fora de |z| = 1) */}
            <g>
              <line
                x1={x2}
                y1={cy + 7}
                x2={r2LeaderEndX}
                y2={r2LabelY - 12}
                stroke={CHART_COLORS[3]}
                strokeWidth={1.1}
                strokeDasharray="2.5 2"
                opacity={0.7}
              />
              <circle
                cx={x2}
                cy={cy}
                r={6}
                fill={SVG_TOKENS.paper}
                stroke={CHART_COLORS[3]}
                strokeWidth={2.4}
              />
              <text
                x={r2LabelX}
                y={r2LabelY}
                textAnchor={r2OnLeft ? 'end' : 'start'}
                fill={CHART_COLORS[3]}
                fontSize={11}
                fontWeight={700}
                fontFamily={SVG_TOKENS.fontMono}
              >
                r₂ = {formatCleanPt(r2.re, 3)}
              </text>
            </g>

            {/* Raiz r₁ (dominante — recuo limpo acima/à direita fora de |z| = 1) */}
            <g>
              <line
                x1={x1}
                y1={cy - 7.5}
                x2={r1LeaderEndX}
                y2={r1LabelY + 4}
                stroke={CHART_COLORS[0]}
                strokeWidth={1.1}
                strokeDasharray="2.5 2"
                opacity={0.7}
              />
              <circle
                cx={x1}
                cy={cy}
                r={6.5}
                fill={CHART_COLORS[0]}
                stroke={SVG_TOKENS.paper}
                strokeWidth={2}
              />
              <text
                x={r1LabelX}
                y={r1LabelY}
                textAnchor={r1OnRight ? 'start' : 'end'}
                fill={CHART_COLORS[0]}
                fontSize={11}
                fontWeight={700}
                fontFamily={SVG_TOKENS.fontMono}
              >
                r₁ = {formatCleanPt(r1.re, 3)}
              </text>
            </g>
          </g>
        );
      })()}

      {/* REGIME 2: RAIZ DUPLA (HALO CONCÊNTRICO + BLOCO DE JORDAN) */}
      {solution.regime === 'repeated-root' && solution.repeatedParams && (
        <g>
          <circle
            cx={toX(r1.re)}
            cy={cy}
            r={13}
            fill={SVG_TOKENS.warnSoft}
            stroke={CHART_COLORS[1]}
            strokeWidth={1.8}
            strokeDasharray="3 2.5"
          />
          <circle
            cx={toX(r1.re)}
            cy={cy}
            r={6.5}
            fill={CHART_COLORS[1]}
            stroke={SVG_TOKENS.paper}
            strokeWidth={2}
          />
          <text
            x={toX(r1.re)}
            y={cy - 20}
            textAnchor="middle"
            fill={CHART_COLORS[1]}
            fontSize={11.5}
            fontWeight={700}
            fontFamily={SVG_TOKENS.fontMono}
          >
            r₀ = {formatCleanPt(r1.re, 3)} (dupla)
          </text>
          <text
            x={toX(r1.re)}
            y={cy + 30}
            textAnchor="middle"
            fill={SVG_TOKENS.muted}
            fontSize={10.5}
            fontWeight={600}
            fontFamily={SVG_TOKENS.fontSans}
          >
            Bloco de Jordan · termo n·r₀ⁿ
          </text>
        </g>
      )}

      {/* REGIME 3: RAÍZES COMPLEXAS CONJUGADAS */}
      {solution.regime === 'complex-conjugate' && solution.complexParams && (
        <g>
          {/* Eixo vertical ligando o par conjugado na parte real σ */}
          <line
            x1={toX(r1.re)}
            x2={toX(r1.re)}
            y1={toY(r1.im)}
            y2={toY(r2.im)}
            stroke={SVG_TOKENS.borderStrong}
            strokeWidth={1.1}
            strokeDasharray="3 3"
          />

          {/* Raios vetores da origem até r₁ e r₂ */}
          <line
            x1={cx}
            y1={cy}
            x2={toX(r1.re)}
            y2={toY(r1.im)}
            stroke={CHART_COLORS[0]}
            strokeWidth={1.7}
          />
          <line
            x1={cx}
            y1={cy}
            x2={toX(r2.re)}
            y2={toY(r2.im)}
            stroke={CHART_COLORS[3]}
            strokeWidth={1.5}
            strokeDasharray="4 3"
          />

          {/* Arco do ângulo θ */}
          {angleArcPath && (
            <path
              d={angleArcPath}
              fill="none"
              stroke={CHART_COLORS[1]}
              strokeWidth={1.8}
            />
          )}
          <text
            x={cx + 30 * Math.cos(solution.complexParams.thetaRad / 2) + 8}
            y={cy - 30 * Math.sin(solution.complexParams.thetaRad / 2) - 2}
            textAnchor="start"
            fill={CHART_COLORS[1]}
            fontSize={10.5}
            fontWeight={700}
            fontFamily={SVG_TOKENS.fontMono}
          >
            θ = {formatCleanPt(solution.complexParams.thetaDeg, 1)}°
          </text>

          {/* Marcador r₁ = σ + iω (círculo sólido) */}
          <circle
            cx={toX(r1.re)}
            cy={toY(r1.im)}
            r={6.2}
            fill={CHART_COLORS[0]}
            stroke={SVG_TOKENS.paper}
            strokeWidth={2}
          />
          <text
            x={toX(r1.re) + (r1.re >= 0 ? 10 : -10)}
            y={toY(r1.im) - 10}
            textAnchor={r1.re >= 0 ? 'start' : 'end'}
            fill={CHART_COLORS[0]}
            fontSize={10.5}
            fontWeight={700}
            fontFamily={SVG_TOKENS.fontMono}
          >
            {formatCleanPt(r1.re, 2)} + {formatCleanPt(r1.im, 2)}i
          </text>

          {/* Marcador r₂ = σ − iω (losango para redundância de forma) */}
          <polygon
            points={`${toX(r2.re)},${toY(r2.im) - 7} ${toX(r2.re) + 7},${toY(r2.im)} ${toX(r2.re)},${toY(r2.im) + 7} ${toX(r2.re) - 7},${toY(r2.im)}`}
            fill={CHART_COLORS[3]}
            stroke={SVG_TOKENS.paper}
            strokeWidth={1.8}
          />
          <text
            x={toX(r2.re) + (r2.re >= 0 ? 10 : -10)}
            y={toY(r2.im) + 18}
            textAnchor={r2.re >= 0 ? 'start' : 'end'}
            fill={CHART_COLORS[3]}
            fontSize={10.5}
            fontWeight={700}
            fontFamily={SVG_TOKENS.fontMono}
          >
            {formatCleanPt(r2.re, 2)} − {formatCleanPt(Math.abs(r2.im), 2)}i
          </text>
        </g>
      )}
    </svg>
  );
}

function RecurrenceGrowthLab(props: RecurrenceGrowthLabProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialState(props), [
    props.preset,
    props.c1,
    props.c2,
    props.a0,
    props.a1,
  ]);

  const [state, setState, resetToExternal] = useSyncedProps<RecurrenceGrowthLabState>(initialState);
  const [scaleMode, setScaleMode] = useState<SequenceScaleMode>('linear');
  const [selectedN, setSelectedN] = useState<number>(10);

  const analysis = useMemo(() => analyzeRecurrenceState(state, DEFAULT_MAX_N), [state]);
  const { solution, points, maxAbsError, matchedPresetId, regimeBanner } = analysis;

  const isAtInitial = statesEqual(state, initialState);

  const handleSelectPreset = (presetId: string) => {
    const def = getPresetConfig(presetId as RecurrencePresetId);
    setState({
      preset: def.id,
      c1: def.c1,
      c2: def.c2,
      a0: def.a0,
      a1: def.a1,
    });
    setScaleMode('linear');
    setSelectedN(10);
  };

  const handleReset = () => {
    resetToExternal();
    setScaleMode('linear');
    setSelectedN(10);
  };

  const updateParam = (patch: Partial<Pick<RecurrenceGrowthLabState, 'c1' | 'c2' | 'a0' | 'a1'>>) => {
    setState((prev) => ({
      ...prev,
      ...patch,
    }));
  };

  const regimeLabel =
    solution.regime === 'real-distinct'
      ? 'Reais distintas'
      : solution.regime === 'repeated-root'
        ? 'Raiz dupla'
        : 'Complexas';

  const regimeTone: KpiTone =
    solution.regime === 'repeated-root'
      ? 'warn'
      : solution.regime === 'complex-conjugate'
        ? 'info'
        : 'accent';

  const rhoTone: KpiTone =
    solution.stability === 'amortecida'
      ? 'ok'
      : solution.stability === 'marginal'
        ? 'info'
        : 'danger';

  const discTone: KpiTone =
    solution.discriminant > 0
      ? 'accent'
      : solution.discriminant === 0
        ? 'warn'
        : 'info';

  const a10 = points[10]?.iterated ?? 0;
  const a9 = points[9]?.iterated ?? 0;
  const ratio10 =
    Math.abs(a9) > 1e-9 && Number.isFinite(a10 / a9)
      ? `a₁₀/a₉ ≈ ${formatCleanPt(a10 / a9, 3)}`
      : `|a₁₀| = ${formatTermPt(Math.abs(a10))}`;

  const rootsSummary =
    solution.regime === 'real-distinct' && solution.realParams
      ? `r₁ = ${formatCleanPt(solution.realParams.r1, 2)} · r₂ = ${formatCleanPt(solution.realParams.r2, 2)}`
      : solution.regime === 'repeated-root' && solution.repeatedParams
        ? `r₀ = ${formatCleanPt(solution.repeatedParams.r0, 2)} (mult. 2)`
        : solution.complexParams
          ? `${formatCleanPt(solution.complexParams.sigma, 2)} ± ${formatCleanPt(solution.complexParams.omega, 2)}i`
          : '';

  const guideLegendLabel =
    solution.regime === 'complex-conjugate'
      ? 'Envelope ±C·ρⁿ'
      : solution.regime === 'repeated-root'
        ? 'Referência exponencial r₀ⁿ'
        : 'Assintótica dominante';

  const errorBadgeOk = maxAbsError < 1e-10;
  const errorDisplay =
    maxAbsError < 1e-15
      ? '< 10⁻¹⁵'
      : formatScientificPt(maxAbsError, 1);

  const selectedPoint = points[selectedN] ?? points[10];

  return (
    <LabShell
      ariaLabel="Laboratório interativo de recorrências lineares, raízes características e crescimento"
      title="Recorrências Lineares e Raízes Características"
      subtitle={`${solution.recurrenceEqText} · polinômio característico ${solution.characteristicEqText}`}
      presets={RECURRENCE_PRESETS}
      activePresetId={matchedPresetId}
      onSelectPreset={handleSelectPreset}
      onReset={handleReset}
      resetLabel="Restaurar padrão"
      resetDisabled={isAtInitial && scaleMode === 'linear' && selectedN === 10}
      footer="Dica: clique em qualquer ponto aₙ no gráfico para comparar o valor iterado diretamente pela recorrência com a avaliação da fórmula fechada."
    >
      {/* Controles dos coeficientes e condições iniciais */}
      <ControlsGrid cols={2}>
        <ParamSlider
          label="Coeficiente c₁"
          value={state.c1}
          min={-4}
          max={4}
          step={0.1}
          decimals={2}
          showBounds={true}
          hint="Multiplica aₙ₋₁ (define a soma das raízes r₁ + r₂ = c₁)."
          onChange={(c1) => updateParam({ c1 })}
        />
        <ParamSlider
          label="Coeficiente c₂"
          value={state.c2}
          min={-4}
          max={4}
          step={0.05}
          decimals={2}
          showBounds={true}
          hint="Multiplica aₙ₋₂ (define o produto das raízes r₁·r₂ = −c₂)."
          onChange={(c2) => updateParam({ c2 })}
        />
        <ParamSlider
          label="Condição inicial a₀"
          value={state.a0}
          min={Math.min(-4, state.a0)}
          max={Math.max(4, state.a0)}
          step={0.5}
          decimals={1}
          showBounds={true}
          onChange={(a0) => updateParam({ a0 })}
        />
        <ParamSlider
          label="Condição inicial a₁"
          value={state.a1}
          min={Math.min(-4, state.a1)}
          max={Math.max(4, state.a1)}
          step={0.5}
          decimals={1}
          showBounds={true}
          onChange={(a1) => updateParam({ a1 })}
        />
      </ControlsGrid>

      {/* Faixa de KPIs (sem prop columns -> colapso automático 2×2 em 390px) */}
      <KpiStrip ariaLabel="Métricas da recorrência linear">
        <KpiCard
          label="Discriminante Δ"
          value={formatCleanPt(solution.discriminant, 2)}
          sublabel={
            solution.discriminant > 0
              ? 'Δ = c₁² + 4c₂ > 0'
              : solution.discriminant === 0
                ? 'Δ = c₁² + 4c₂ = 0'
                : 'Δ = c₁² + 4c₂ < 0'
          }
          tone={discTone}
        />
        <KpiCard
          label="Regime"
          value={regimeLabel}
          sublabel={rootsSummary}
          tone={regimeTone}
        />
        <KpiCard
          label="Raio espectral ρ"
          value={formatPt(solution.spectralRadius, 3)}
          sublabel={
            solution.stability === 'amortecida'
              ? 'ρ < 1 · amortecida'
              : solution.stability === 'marginal'
                ? 'ρ = 1 · marginal'
                : 'ρ > 1 · divergente'
          }
          tone={rhoTone}
        />
        <KpiCard
          label="Termo a₁₀"
          value={formatTermPt(a10)}
          sublabel={ratio10}
          tone="neutral"
        />
      </KpiStrip>

      {/* Faixa qualitativa de regime */}
      <RegimeBanner
        tone={regimeBanner.tone}
        tag={regimeBanner.tag}
        meta={regimeBanner.meta}
      >
        {regimeBanner.text}
      </RegimeBanner>

      {/* Bloco de Fórmula Fechada Simbólica (Nível 2 sutil, sem cartão aninhado pesado) */}
      <div
        role="status"
        aria-live="polite"
        style={{
          display: 'flex',
          flexDirection: 'column',
          gap: '6px',
          padding: '10px 14px',
          borderLeft: `3px solid ${errorBadgeOk ? 'var(--ok)' : 'var(--accent)'}`,
          borderRadius: 'var(--radius-sm)',
          backgroundColor: 'var(--surface)',
        }}
      >
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'baseline',
            justifyContent: 'space-between',
            gap: '6px 12px',
          }}
        >
          <span
            style={{
              fontSize: '0.76rem',
              fontWeight: 700,
              textTransform: 'uppercase',
              letterSpacing: '0.03em',
              color: 'var(--muted)',
            }}
          >
            Fórmula fechada simbólica
          </span>
          <span
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '0.74rem',
              fontWeight: 600,
              fontVariantNumeric: 'tabular-nums',
              color: errorBadgeOk ? 'var(--ok)' : 'var(--warn)',
            }}
          >
            Erro máx. |aₙ (iterado) − aₙ (fechado)| = {errorDisplay}{' '}
            {errorBadgeOk ? '(< 10⁻¹⁰) ✓' : ''}
          </span>
        </div>

        <div
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '0.92rem',
            fontWeight: 700,
            fontVariantNumeric: 'tabular-nums',
            color: 'var(--ink)',
            overflowX: 'auto',
          }}
        >
          {solution.closedFormText}
        </div>

        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: '6px 16px',
            fontFamily: 'var(--font-mono)',
            fontSize: '0.76rem',
            fontVariantNumeric: 'tabular-nums',
            color: 'var(--muted)',
          }}
        >
          <span>
            Ponto selecionado n = {selectedPoint.n}: iterado ={' '}
            <strong style={{ color: 'var(--ink)' }}>
              {formatTermPt(selectedPoint.iterated)}
            </strong>
          </span>
          <span>
            fechado ={' '}
            <strong style={{ color: 'var(--ink)' }}>
              {formatTermPt(selectedPoint.closedForm)}
            </strong>
          </span>
        </div>
      </div>

      {/* Visualização dupla sincronizada (2 colunas em Desktop, empilhada em Mobile) */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
          gap: '14px',
          alignItems: 'start',
        }}
      >
        {/* Painel 1: Sequência aₙ (n = 0..12) com alternador Linear / Log |aₙ| */}
        <VizPanel
          title="Sequência aₙ (n = 0 … 12)"
          subtitle={
            scaleMode === 'linear'
              ? 'Evolução direta dos termos discretos e curva de referência'
              : 'Escala logarítmica log₁₀|aₙ| (crescimento exponencial aparece como reta)'
          }
          legend={
            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                alignItems: 'center',
                gap: '8px 12px',
              }}
            >
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                <span
                  aria-hidden="true"
                  style={{
                    display: 'inline-block',
                    width: '12px',
                    height: '2.5px',
                    backgroundColor: CHART_COLORS[0],
                  }}
                />
                <span>Termos aₙ</span>
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                <span
                  aria-hidden="true"
                  style={{
                    display: 'inline-block',
                    width: '14px',
                    height: '0px',
                    borderTop: `2px dashed ${CHART_COLORS[1]}`,
                  }}
                />
                <span>{guideLegendLabel}</span>
              </span>
              <div
                role="group"
                aria-label="Escala do eixo vertical"
                style={{ display: 'inline-flex', gap: '4px' }}
              >
                <button
                  type="button"
                  className="wlab-preset-btn"
                  aria-pressed={scaleMode === 'linear'}
                  onClick={() => setScaleMode('linear')}
                >
                  Linear
                </button>
                <button
                  type="button"
                  className="wlab-preset-btn"
                  aria-pressed={scaleMode === 'log'}
                  onClick={() => setScaleMode('log')}
                >
                  Log |aₙ|
                </button>
              </div>
            </div>
          }
          caption={
            solution.regime === 'repeated-root'
              ? 'Na raiz dupla, aₙ cresce acima da curva exponencial pura r₀ⁿ devido ao fator linear n.'
              : solution.regime === 'complex-conjugate'
                ? 'O envelope tracejado ±C·ρⁿ delimita todas as cristas da oscilação.'
                : 'A assintótica tracejada mostra o domínio progressivo da raiz de maior módulo r₁.'
          }
        >
          <SequencePlotSvg
            solution={solution}
            points={points}
            scaleMode={scaleMode}
            selectedN={selectedN}
            onSelectN={setSelectedN}
          />
        </VizPanel>

        {/* Painel 2: Plano Complexo das Raízes Características */}
        <VizPanel
          title="Plano Complexo das Raízes"
          subtitle={`Raízes de ${solution.characteristicEqText} vs. fronteira |z| = 1`}
          legend={
            <>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                <span
                  aria-hidden="true"
                  style={{
                    display: 'inline-block',
                    width: '14px',
                    height: '0px',
                    borderTop: `2px dashed ${CHART_COLORS[2]}`,
                  }}
                />
                <span>Círculo |z| = 1</span>
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                <span
                  aria-hidden="true"
                  style={{
                    display: 'inline-block',
                    width: '9px',
                    height: '9px',
                    borderRadius: '999px',
                    backgroundColor:
                      solution.regime === 'repeated-root'
                        ? CHART_COLORS[1]
                        : CHART_COLORS[0],
                  }}
                />
                <span>
                  {solution.regime === 'repeated-root' ? 'Raiz dupla r₀' : 'Raízes r₁, r₂'}
                </span>
              </span>
            </>
          }
          caption="Estabilidade assintótica (aₙ → 0) ocorre se, e somente se, todas as raízes estiverem estritamente dentro do disco |z| < 1."
        >
          <ComplexPlaneSvg solution={solution} />
        </VizPanel>
      </div>
    </LabShell>
  );
}

export const recurrenceGrowthLabWidget: WidgetDefinition<RecurrenceGrowthLabProps> = {
  id: 'recurrence-growth-lab',
  bookSlug: 'matematica-discreta',
  kind: 'interactive_lab',
  title: 'Recorrências Lineares, Raízes Características e Crescimento',
  propsSchema: recurrenceGrowthLabPropsSchema,
  defaultProps: DEFAULT_RECURRENCE_GROWTH_LAB_PROPS,
  Component: RecurrenceGrowthLab,
};
