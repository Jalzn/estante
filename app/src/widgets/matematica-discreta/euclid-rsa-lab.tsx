import { type JSX, type KeyboardEvent, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import {
  CHART_COLORS,
  ControlsGrid,
  KpiCard,
  KpiStrip,
  type KpiTone,
  type LabPresetItem,
  LabShell,
  RegimeBanner,
  type RegimeTone,
  SVG_TOKENS,
  VizPanel,
  clamp,
  formatIntPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const EUCLID_RSA_PRESET_IDS = [
  'coprimos-classico',
  'fibonacci-pior-caso',
  'fator-comum',
  'mini-rsa',
] as const;

export type EuclidRsaPresetId = (typeof EUCLID_RSA_PRESET_IDS)[number];

export const euclidRsaPresetSchema = z.enum(EUCLID_RSA_PRESET_IDS);

export const euclidRsaLabPropsSchema = z
  .object({
    preset: euclidRsaPresetSchema.optional(),
    a: z.number().int().min(1).max(2000).optional(),
    b: z.number().int().min(1).max(2000).optional(),
    message: z.number().int().min(0).max(322).optional(),
  })
  .strict();

export type EuclidRsaLabProps = z.infer<typeof euclidRsaLabPropsSchema>;

export const MINI_RSA_PARAMS = {
  p: 17,
  q: 19,
  n: 323,
  phi: 288,
  defaultE: 5,
  defaultD: 173,
  defaultMessage: 19,
} as const;

export const DEFAULT_EUCLID_RSA_LAB_PROPS: EuclidRsaLabProps = {
  preset: 'coprimos-classico',
  a: 107,
  b: 42,
  message: 19,
};

export interface EuclidRsaPresetDefinition extends LabPresetItem {
  id: EuclidRsaPresetId;
  a: number;
  b: number;
  message: number;
  rsaMode: boolean;
  description: string;
}

export const EUCLID_RSA_PRESETS: readonly EuclidRsaPresetDefinition[] = [
  {
    id: 'coprimos-classico',
    label: 'Coprimos Clássico',
    title: 'Par coprimo a = 107, b = 42: mdc = 1 em 6 divisões e inverso único 42⁻¹ mod 107 = 79',
    a: 107,
    b: 42,
    message: 19,
    rsaMode: false,
    description: 'Par coprimo (107, 42) com identidade de Bézout 11·107 − 28·42 = 1',
  },
  {
    id: 'fibonacci-pior-caso',
    label: 'Fibonacci (Pior Caso)',
    title: 'Termos consecutivos F₁₂ = 144 e F₁₁ = 89: 10 divisões (cota exata de Lamé)',
    a: 144,
    b: 89,
    message: 19,
    rsaMode: false,
    description: 'Pior caso de Lamé: F₁₂ = 144 e F₁₁ = 89 forçam quocientes q = 1 em cadeia',
  },
  {
    id: 'fator-comum',
    label: 'Fator Comum (Sem Inverso)',
    title: 'a = 252, b = 105: mdc = 21 > 1 impede a existência de inverso modular',
    a: 252,
    b: 105,
    message: 19,
    rsaMode: false,
    description: 'Fator comum mdc(252, 105) = 21 > 1 bloqueia o inverso modular',
  },
  {
    id: 'mini-rsa',
    label: 'Mini-RSA (n = 323)',
    title: 'p = 17, q = 19, n = 323, φ(n) = 288, e = 5, d = 173 e ciclo completo de cifragem/decifragem',
    a: MINI_RSA_PARAMS.phi,
    b: MINI_RSA_PARAMS.defaultE,
    message: MINI_RSA_PARAMS.defaultMessage,
    rsaMode: true,
    description: 'Mini-RSA didático com p = 17, q = 19, n = 323, φ(n) = 288, e = 5 e d = 173',
  },
] as const;

export interface EuclidRsaLabState {
  preset: EuclidRsaPresetId;
  a: number;
  b: number;
  message: number;
  rsaMode: boolean;
}

export interface ExtendedEuclidStep {
  index: number;
  r: number;
  q: number | null;
  s: number;
  t: number;
  dividend: number | null;
  divisor: number | null;
  invariantValue: number;
  invariantHolds: boolean;
  isGcdRow: boolean;
  isTerminalZero: boolean;
}

export interface ExtendedEuclidResult {
  a: number;
  b: number;
  steps: ExtendedEuclidStep[];
  gcd: number;
  s: number;
  t: number;
  divisionCount: number;
  inverseBModA: number | null;
  lameBound: number;
  allInvariantsHold: boolean;
}

export interface MiniRsaResult {
  p: number;
  q: number;
  n: number;
  phi: number;
  e: number;
  d: number | null;
  gcdEPhi: number;
  validKeyPair: boolean;
  message: number;
  ciphertext: number | null;
  decrypted: number | null;
  recovered: boolean;
  gcdMessageN: number;
  isMultipleOfPrimeFactor: boolean;
  divisibleByP: boolean;
  divisibleByQ: boolean;
}

export interface FibonacciPairInfo {
  isConsecutiveFibonacci: boolean;
  upperIndex: number | null;
  lowerIndex: number | null;
}

export interface EuclidRsaAnalysis {
  trace: ExtendedEuclidResult;
  fibonacci: FibonacciPairInfo;
  miniRsa: MiniRsaResult | null;
  matchedPresetId: EuclidRsaPresetId | null;
  regime: {
    tone: RegimeTone;
    tag: string;
    text: string;
    meta: string;
  };
}

export function getPresetConfig(id: EuclidRsaPresetId): EuclidRsaPresetDefinition {
  return (
    EUCLID_RSA_PRESETS.find((item) => item.id === id) ?? EUCLID_RSA_PRESETS[0]
  );
}

export function resolveInitialState(props: EuclidRsaLabProps): EuclidRsaLabState {
  const preset: EuclidRsaPresetId = props.preset ?? 'coprimos-classico';
  const presetDef = getPresetConfig(preset);

  return {
    preset,
    a: props.a ?? presetDef.a,
    b: props.b ?? presetDef.b,
    message: props.message ?? presetDef.message,
    rsaMode: preset === 'mini-rsa',
  };
}

export function statesEqual(a: EuclidRsaLabState, b: EuclidRsaLabState): boolean {
  return (
    a.preset === b.preset &&
    a.a === b.a &&
    a.b === b.b &&
    a.message === b.message &&
    a.rsaMode === b.rsaMode
  );
}

function gcdNonNegative(x: number, y: number): number {
  let a = Math.abs(Math.trunc(x));
  let b = Math.abs(Math.trunc(y));
  while (b !== 0) {
    const rem = a % b;
    a = b;
    b = rem;
  }
  return a;
}

/**
 * Executa o Algoritmo de Euclides Estendido para inteiros positivos (a, b),
 * registrando cada linha (i, rᵢ, qᵢ, sᵢ, tᵢ) e verificando o invariante
 * sᵢ·a + tᵢ·b = rᵢ em todos os passos.
 */
export function extendedEuclidTrace(aInput: number, bInput: number): ExtendedEuclidResult {
  if (!Number.isInteger(aInput) || aInput < 1) {
    throw new RangeError('O parâmetro a deve ser um inteiro positivo (>= 1).');
  }
  if (!Number.isInteger(bInput) || bInput < 1) {
    throw new RangeError('O parâmetro b deve ser um inteiro positivo (>= 1).');
  }

  const a = aInput;
  const b = bInput;

  const rawRows: Array<{
    index: number;
    r: number;
    q: number | null;
    s: number;
    t: number;
    dividend: number | null;
    divisor: number | null;
  }> = [
    { index: 0, r: a, q: null, s: 1, t: 0, dividend: null, divisor: null },
    { index: 1, r: b, q: null, s: 0, t: 1, dividend: null, divisor: null },
  ];

  while (rawRows[rawRows.length - 1].r !== 0) {
    const prev2 = rawRows[rawRows.length - 2];
    const prev1 = rawRows[rawRows.length - 1];
    const q = Math.floor(prev2.r / prev1.r);
    const rNext = prev2.r - q * prev1.r;
    const sNext = prev2.s - q * prev1.s;
    const tNext = prev2.t - q * prev1.t;

    rawRows.push({
      index: rawRows.length,
      r: rNext,
      q,
      s: sNext,
      t: tNext,
      dividend: prev2.r,
      divisor: prev1.r,
    });
  }

  const gcdRowIndex = rawRows.length - 2;
  const steps: ExtendedEuclidStep[] = rawRows.map((row, idx) => {
    const invariantValue = row.s * a + row.t * b;
    return {
      ...row,
      invariantValue,
      invariantHolds: invariantValue === row.r,
      isGcdRow: idx === gcdRowIndex,
      isTerminalZero: row.r === 0,
    };
  });

  const gcdStep = steps[gcdRowIndex];
  const gcd = gcdStep.r;
  const s = gcdStep.s;
  const t = gcdStep.t;
  const divisionCount = steps.length - 2;
  const inverseBModA = gcd === 1 && a >= 2 ? ((t % a) + a) % a : null;
  const smaller = Math.min(a, b);
  const digitsSmaller = String(smaller).length;
  const lameBound = 5 * digitsSmaller;
  const allInvariantsHold = steps.every((step) => step.invariantHolds);

  return {
    a,
    b,
    steps,
    gcd,
    s,
    t,
    divisionCount,
    inverseBModA,
    lameBound,
    allInvariantsHold,
  };
}

/**
 * Calcula o inverso multiplicativo de `value` módulo `modulus` (`value⁻¹ mod modulus`),
 * retornando o único inteiro em `{1, ..., modulus - 1}` quando `mdc(value, modulus) = 1`
 * e `modulus >= 2`, ou `null` quando o inverso não existe.
 */
export function modInverse(value: number, modulus: number): number | null {
  if (!Number.isInteger(value) || !Number.isInteger(modulus) || modulus < 2) {
    return null;
  }
  const normalized = ((value % modulus) + modulus) % modulus;
  if (normalized === 0) {
    return null;
  }
  const trace = extendedEuclidTrace(modulus, normalized);
  if (trace.gcd !== 1) {
    return null;
  }
  return ((trace.t % modulus) + modulus) % modulus;
}

/**
 * Exponenciação modular rápida `base^exponent mod modulus` com precisão exata via `BigInt`.
 */
export function modPow(base: number, exponent: number, modulus: number): number {
  if (!Number.isInteger(base) || !Number.isInteger(exponent) || !Number.isInteger(modulus)) {
    throw new RangeError('Base, expoente e módulo devem ser inteiros.');
  }
  if (modulus <= 0) {
    throw new RangeError('O módulo deve ser um inteiro positivo.');
  }
  if (exponent < 0) {
    throw new RangeError('O expoente deve ser um inteiro não negativo.');
  }
  if (modulus === 1) {
    return 0;
  }

  const mod = BigInt(modulus);
  let factor = ((BigInt(base) % mod) + mod) % mod;
  let exp = BigInt(exponent);
  let acc = 1n;

  while (exp > 0n) {
    if ((exp & 1n) === 1n) {
      acc = (acc * factor) % mod;
    }
    factor = (factor * factor) % mod;
    exp >>= 1n;
  }

  return Number(acc);
}

/**
 * Executa o ciclo completo do Mini-RSA com p = 17, q = 19, n = 323, φ(n) = 288
 * para uma mensagem m ∈ {0, ..., 322} e expoente público `e` (padrão e = 5, d = 173).
 */
export function runMiniRsa(
  message: number,
  e: number = MINI_RSA_PARAMS.defaultE,
): MiniRsaResult {
  const { p, q, n, phi } = MINI_RSA_PARAMS;
  if (!Number.isInteger(message) || message < 0 || message >= n) {
    throw new RangeError(`A mensagem m deve ser um inteiro em [0, ${n - 1}].`);
  }
  if (!Number.isInteger(e) || e < 1) {
    throw new RangeError('O expoente público e deve ser um inteiro positivo.');
  }

  const gcdEPhi = gcdNonNegative(phi, e);
  const d = gcdEPhi === 1 ? modInverse(e, phi) : null;
  const validKeyPair = d !== null;

  const ciphertext = validKeyPair ? modPow(message, e, n) : null;
  const decrypted =
    validKeyPair && ciphertext !== null && d !== null ? modPow(ciphertext, d, n) : null;
  const recovered = validKeyPair && decrypted === message;

  const gcdMessageN = gcdNonNegative(message, n);
  const divisibleByP = message % p === 0;
  const divisibleByQ = message % q === 0;

  return {
    p,
    q,
    n,
    phi,
    e,
    d,
    gcdEPhi,
    validKeyPair,
    message,
    ciphertext,
    decrypted,
    recovered,
    gcdMessageN,
    isMultipleOfPrimeFactor: divisibleByP || divisibleByQ,
    divisibleByP,
    divisibleByQ,
  };
}

export function detectConsecutiveFibonacci(a: number, b: number): FibonacciPairInfo {
  if (a <= b || b < 3) {
    return { isConsecutiveFibonacci: false, upperIndex: null, lowerIndex: null };
  }
  let fPrev = 1; // F_1
  let fCurr = 1; // F_2
  let currIdx = 2;

  while (fCurr < a) {
    const fNext = fPrev + fCurr;
    fPrev = fCurr;
    fCurr = fNext;
    currIdx += 1;
    if (fCurr === a && fPrev === b) {
      return {
        isConsecutiveFibonacci: true,
        upperIndex: currIdx,
        lowerIndex: currIdx - 1,
      };
    }
  }

  return { isConsecutiveFibonacci: false, upperIndex: null, lowerIndex: null };
}

const SUBSCRIPT_DIGITS = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'] as const;
const SUPERSCRIPT_DIGITS = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'] as const;

function toSubscript(n: number): string {
  return String(Math.trunc(n))
    .split('')
    .map((ch) => (ch === '-' ? '₋' : SUBSCRIPT_DIGITS[Number(ch)] ?? ch))
    .join('');
}

function toSuperscript(n: number): string {
  return String(Math.trunc(n))
    .split('')
    .map((ch) => (ch === '-' ? '⁻' : SUPERSCRIPT_DIGITS[Number(ch)] ?? ch))
    .join('');
}

export function formatLinearCombination(s: number, a: number, t: number, b: number): string {
  const sPart = `${formatIntPt(s)}·${formatIntPt(a)}`;
  const tOp = t >= 0 ? ' + ' : ' − ';
  const tAbs = formatIntPt(Math.abs(t));
  return `${sPart}${tOp}${tAbs}·${formatIntPt(b)}`;
}

export function analyzeEuclidRsaState(state: EuclidRsaLabState): EuclidRsaAnalysis {
  const trace = extendedEuclidTrace(state.a, state.b);
  const fibonacci = detectConsecutiveFibonacci(state.a, state.b);
  const miniRsa = state.rsaMode ? runMiniRsa(state.message, state.b) : null;

  const matchedPreset = EUCLID_RSA_PRESETS.find(
    (preset) =>
      preset.a === state.a &&
      preset.b === state.b &&
      preset.rsaMode === state.rsaMode,
  );

  let regime: EuclidRsaAnalysis['regime'];

  if (state.rsaMode && miniRsa) {
    if (state.a !== MINI_RSA_PARAMS.phi) {
      regime = {
        tone: 'warn',
        tag: 'Mini-RSA · a ≠ φ(323)',
        text: `Para o módulo n = 323 = 17·19, a chave privada d depende de φ(n) = 288 (atualmente a = ${formatIntPt(state.a)}). Ajuste Inteiro a para 288 ou clique em Mini-RSA (n = 323) para sincronizar Euclides Estendido com o ciclo RSA.`,
        meta: `φ(323) = 288 · a = ${formatIntPt(state.a)}`,
      };
    } else if (!miniRsa.validKeyPair) {
      regime = {
        tone: 'warn',
        tag: 'Chave RSA bloqueada · mdc(e, 288) > 1',
        text: `O expoente e = ${formatIntPt(state.b)} compartilha fator comum ${formatIntPt(miniRsa.gcdEPhi)} com φ(323) = 288, logo não admite inverso modular d = e⁻¹ mod 288. Escolha um expoente coprimo com 288 (como e = 5, 7 ou 11).`,
        meta: `mdc(${formatIntPt(state.b)}, 288) = ${formatIntPt(miniRsa.gcdEPhi)}`,
      };
    } else if (miniRsa.isMultipleOfPrimeFactor) {
      const factorText =
        miniRsa.message === 0
          ? '0 é múltiplo de ambos os primos 17 e 19'
          : miniRsa.divisibleByP && miniRsa.divisibleByQ
            ? 'múltiplo de 17 e 19'
            : miniRsa.divisibleByP
              ? 'múltiplo do fator primo p = 17'
              : 'múltiplo do fator primo q = 19';
      regime = {
        tone: 'ok',
        tag: 'Ciclo RSA verificado · TCR ativo',
        text: `Mesmo com m = ${formatIntPt(miniRsa.message)} (${factorText}, fora de ℤ*₃₂₃), o ciclo recupera m' = ${formatIntPt(miniRsa.decrypted ?? 0)} = m com c = ${formatIntPt(miniRsa.ciphertext ?? 0)} — confirmando a prova completa via Teorema Chinês dos Restos.`,
        meta: `c = ${formatIntPt(miniRsa.ciphertext ?? 0)} · d = ${formatIntPt(miniRsa.d ?? 0)} · m' = m ✓`,
      };
    } else {
      regime = {
        tone: 'ok',
        tag: "Ciclo Mini-RSA verificado · m' = m",
        text: `Com n = 323, φ(n) = 288 e e = ${formatIntPt(miniRsa.e)}, Euclides Estendido fornece d = ${formatIntPt(miniRsa.d ?? 0)}. A cifragem c = ${formatIntPt(miniRsa.message)}${toSuperscript(miniRsa.e)} mod 323 = ${formatIntPt(miniRsa.ciphertext ?? 0)} decifra exatamente para m' = c${toSuperscript(miniRsa.d ?? 0)} mod 323 = ${formatIntPt(miniRsa.decrypted ?? 0)}.`,
        meta: `e·d ≡ 1 (mod 288) · m' = ${formatIntPt(miniRsa.decrypted ?? 0)} ✓`,
      };
    }
  } else if (trace.gcd > 1) {
    regime = {
      tone: 'warn',
      tag: `Fator comum · mdc = ${formatIntPt(trace.gcd)}`,
      text: `Como mdc(${formatIntPt(state.a)}, ${formatIntPt(state.b)}) = ${formatIntPt(trace.gcd)} > 1, toda combinação linear s·a + t·b é múltipla de ${formatIntPt(trace.gcd)} — nunca 1. Logo b⁻¹ mod a não existe.`,
      meta: `${formatLinearCombination(trace.s, state.a, trace.t, state.b)} = ${formatIntPt(trace.gcd)} · sem inverso`,
    };
  } else if (fibonacci.isConsecutiveFibonacci) {
    const fUpper = fibonacci.upperIndex !== null ? `F${toSubscript(fibonacci.upperIndex)}` : 'Fₖ₊₁';
    const fLower = fibonacci.lowerIndex !== null ? `F${toSubscript(fibonacci.lowerIndex)}` : 'Fₖ';
    regime = {
      tone: 'info',
      tag: 'Pior caso de Lamé · Fibonacci',
      text: `O par (${fUpper} = ${formatIntPt(state.a)}, ${fLower} = ${formatIntPt(state.b)}) produz quociente q = 1 em quase todas as divisões (${formatIntPt(trace.divisionCount)} passos, cota de Lamé ≤ ${formatIntPt(trace.lameBound)}), maximizando o número de iterações para sua magnitude. Como mdc = 1, o inverso ${formatIntPt(state.b)}⁻¹ mod ${formatIntPt(state.a)} = ${formatIntPt(trace.inverseBModA ?? 0)} existe e é único.`,
      meta: `${formatIntPt(trace.divisionCount)} divisões · mdc = 1 · b⁻¹ = ${formatIntPt(trace.inverseBModA ?? 0)}`,
    };
  } else if (state.a < 2) {
    regime = {
      tone: 'info',
      tag: 'Módulo trivial · a = 1',
      text: `Para a = 1, mdc(1, ${formatIntPt(state.b)}) = 1, mas a aritmética modular não trivial requer módulo a ≥ 2.`,
      meta: `mdc = 1 · ${formatIntPt(trace.divisionCount)} ${trace.divisionCount === 1 ? 'divisão' : 'divisões'}`,
    };
  } else {
    regime = {
      tone: 'ok',
      tag: 'Coprimos · Inverso modular único',
      text: `Como mdc(${formatIntPt(state.a)}, ${formatIntPt(state.b)}) = 1, a identidade de Bézout ${formatLinearCombination(trace.s, state.a, trace.t, state.b)} = 1 garante o inverso único ${formatIntPt(state.b)}⁻¹ mod ${formatIntPt(state.a)} = ${formatIntPt(trace.inverseBModA ?? 0)}.`,
      meta: `${formatIntPt(state.b)}·${formatIntPt(trace.inverseBModA ?? 0)} ≡ 1 (mod ${formatIntPt(state.a)}) · ${formatIntPt(trace.divisionCount)} ${trace.divisionCount === 1 ? 'passo' : 'passos'}`,
    };
  }

  return {
    trace,
    fibonacci,
    miniRsa,
    matchedPresetId: matchedPreset ? matchedPreset.id : null,
    regime,
  };
}

interface IntegerControlProps {
  label: string;
  value: number;
  min: number;
  max: number;
  disabled?: boolean;
  hint?: string;
  onChange: (nextValue: number) => void;
}

function IntegerControl({
  label,
  value,
  min,
  max,
  disabled = false,
  hint,
  onChange,
}: IntegerControlProps): JSX.Element {
  const autoId = useId();
  const rangeId = `${autoId}-range`;
  const numberId = `${autoId}-num`;
  const hintId = hint ? `${autoId}-hint` : undefined;

  const effectiveMin = Math.min(min, value);
  const effectiveMax = Math.max(max, value);

  const commitValue = (raw: string) => {
    const parsed = Number.parseInt(raw, 10);
    if (Number.isNaN(parsed)) return;
    onChange(clamp(parsed, effectiveMin, effectiveMax));
  };

  return (
    <div className="wlab-slider" style={{ opacity: disabled ? 0.62 : 1 }}>
      <div className="wlab-slider-header">
        <label htmlFor={numberId} className="wlab-slider-label">
          {label}
        </label>
        <input
          id={numberId}
          type="number"
          inputMode="numeric"
          min={effectiveMin}
          max={effectiveMax}
          step={1}
          value={value}
          disabled={disabled}
          aria-label={`${label} (valor numérico)`}
          aria-describedby={hintId}
          onChange={(e) => commitValue(e.target.value)}
          style={{
            minHeight: '44px',
            width: '84px',
            padding: '4px 10px',
            borderRadius: 'var(--radius-sm)',
            border: '1px solid var(--border-strong)',
            backgroundColor: disabled ? 'var(--surface)' : 'var(--paper)',
            color: disabled ? 'var(--muted)' : 'var(--ink)',
            fontFamily: 'var(--font-mono)',
            fontSize: '0.86rem',
            fontWeight: 700,
            fontVariantNumeric: 'tabular-nums',
            textAlign: 'right',
            cursor: disabled ? 'not-allowed' : 'text',
          }}
        />
      </div>

      <div className="wlab-slider-track-wrap">
        <input
          id={rangeId}
          type="range"
          className="wlab-slider-input"
          min={effectiveMin}
          max={effectiveMax}
          step={1}
          value={value}
          disabled={disabled}
          aria-label={`${label} (controle deslizante)`}
          aria-valuetext={formatIntPt(value)}
          aria-describedby={hintId}
          onChange={(e) => {
            const next = Number(e.target.value);
            if (!Number.isNaN(next)) {
              onChange(Math.round(next));
            }
          }}
        />
      </div>

      <div className="wlab-slider-bounds" aria-hidden="true">
        <span>{formatIntPt(effectiveMin)}</span>
        <span>{formatIntPt(effectiveMax)}</span>
      </div>

      {hint && (
        <p id={hintId} className="wlab-slider-hint">
          {hint}
        </p>
      )}
    </div>
  );
}

interface RemainderLadderSvgProps {
  trace: ExtendedEuclidResult;
  selectedStepIndex: number | null;
  onSelectStep: (index: number) => void;
}

function RemainderLadderSvg({
  trace,
  selectedStepIndex,
  onSelectStep,
}: RemainderLadderSvgProps): JSX.Element {
  const maxVal = Math.max(trace.a, trace.b, 1);
  const svgWidth = 520;
  const labelColX = 12;
  const barStartX = 58;
  const barMaxWidth = 286;
  const rightMetaX = barStartX + barMaxWidth + 12;
  const topPad = 24;
  const rowHeight = 30;
  const bottomPad = 14;
  const svgHeight = Math.max(150, topPad + trace.steps.length * rowHeight + bottomPad);
  const isCoprime = trace.gcd === 1;

  return (
    <svg
      viewBox={`0 0 ${svgWidth} ${svgHeight}`}
      className="wlab-viz-svg"
      role="img"
      aria-label={`Escada de restos de Euclides para a = ${trace.a} e b = ${trace.b}: ${trace.divisionCount} divisões até mdc = ${trace.gcd}`}
    >
      {/* Cabeçalho direto do diagrama (zero split-attention) */}
      <text
        x={labelColX}
        y={14}
        fill={SVG_TOKENS.muted}
        fontSize={10.5}
        fontWeight={600}
        fontFamily={SVG_TOKENS.fontSans}
      >
        Passo
      </text>
      <text
        x={barStartX}
        y={14}
        fill={SVG_TOKENS.muted}
        fontSize={10.5}
        fontWeight={600}
        fontFamily={SVG_TOKENS.fontSans}
      >
        Magnitude proporcional do resto rᵢ
      </text>
      <text
        x={rightMetaX}
        y={14}
        fill={SVG_TOKENS.muted}
        fontSize={10.5}
        fontWeight={600}
        fontFamily={SVG_TOKENS.fontSans}
      >
        Quociente / Estado
      </text>

      {/* Linha de base esquerda das barras */}
      <line
        x1={barStartX}
        y1={topPad - 4}
        x2={barStartX}
        y2={svgHeight - bottomPad + 2}
        stroke={SVG_TOKENS.borderStrong}
        strokeWidth={1.2}
      />

      {trace.steps.map((step, idx) => {
        const y = topPad + idx * rowHeight;
        const barY = y + 4;
        const barH = 20;
        const rawWidth = step.r === 0 ? 0 : (step.r / maxVal) * barMaxWidth;
        const barW = step.r === 0 ? 0 : Math.max(10, rawWidth);
        const isSelected = selectedStepIndex === step.index;

        const barFill = step.isGcdRow
          ? isCoprime
            ? CHART_COLORS[2]
            : CHART_COLORS[1]
          : step.index === 0
            ? CHART_COLORS[0]
            : step.index === 1
              ? CHART_COLORS[5]
              : SVG_TOKENS.accentSoft;

        const barStroke = step.isGcdRow
          ? isCoprime
            ? CHART_COLORS[2]
            : CHART_COLORS[1]
          : step.index === 0
            ? CHART_COLORS[0]
            : step.index === 1
              ? CHART_COLORS[5]
              : CHART_COLORS[0];

        const textInside = barW >= 46;
        const valueLabelX = textInside ? barStartX + barW - 6 : barStartX + barW + 6;
        const valueLabelAnchor = textInside ? 'end' : 'start';
        const valueLabelFill =
          textInside && (step.isGcdRow || step.index === 0 || step.index === 1)
            ? SVG_TOKENS.accentInk
            : SVG_TOKENS.ink;

        const stepSub = toSubscript(step.index);
        const rightText = step.index === 0
          ? 'entrada a'
          : step.index === 1
            ? 'entrada b'
            : step.isTerminalZero
              ? `q${stepSub} = ${formatIntPt(step.q ?? 0)} · fim (0)`
              : step.isGcdRow
                ? `q${stepSub} = ${formatIntPt(step.q ?? 0)} · MDC ✓`
                : `q${stepSub} = ${formatIntPt(step.q ?? 0)}`;

        const handleKey = (event: KeyboardEvent<SVGGElement>) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            onSelectStep(step.index);
          }
        };

        return (
          <g
            key={step.index}
            role="button"
            tabIndex={0}
            aria-label={`Passo ${step.index}: resto r${step.index} = ${step.r}${
              step.q !== null ? `, quociente q${step.index} = ${step.q}` : ''
            }${step.isGcdRow ? ', último resto não nulo (MDC)' : ''}`}
            onClick={() => onSelectStep(step.index)}
            onKeyDown={handleKey}
            style={{ cursor: 'pointer' }}
          >
            {/* Faixa de seleção sutil */}
            {isSelected && (
              <rect
                x={4}
                y={y + 1}
                width={svgWidth - 8}
                height={barH + 6}
                rx={4}
                fill={SVG_TOKENS.accentSoft}
                opacity={0.55}
              />
            )}

            {/* Índice r_i */}
            <text
              x={labelColX}
              y={barY + 14}
              fill={step.isGcdRow ? barStroke : SVG_TOKENS.ink}
              fontSize={11.5}
              fontWeight={step.isGcdRow || isSelected ? 700 : 600}
              fontFamily={SVG_TOKENS.fontMono}
            >
              r{stepSub}
            </text>

            {/* Barra de resto (ou marcador tracejado de zero terminal) */}
            {step.isTerminalZero ? (
              <>
                <line
                  x1={barStartX}
                  y1={barY + barH / 2}
                  x2={barStartX + 46}
                  y2={barY + barH / 2}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth={1.6}
                  strokeDasharray="4 3"
                />
                <circle
                  cx={barStartX + 4}
                  cy={barY + barH / 2}
                  r={3.5}
                  fill={SVG_TOKENS.paper}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth={1.5}
                />
                <text
                  x={barStartX + 54}
                  y={barY + 14}
                  fill={SVG_TOKENS.muted}
                  fontSize={11}
                  fontWeight={600}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  0 (exata)
                </text>
              </>
            ) : (
              <>
                <rect
                  x={barStartX}
                  y={barY}
                  width={barW}
                  height={barH}
                  rx={3}
                  fill={barFill}
                  stroke={barStroke}
                  strokeWidth={step.isGcdRow ? 2 : 1.25}
                  strokeDasharray={step.index >= 2 && !step.isGcdRow ? undefined : undefined}
                />
                {/* Marcação redundante em padrão diagonal sutil no MDC */}
                {step.isGcdRow && (
                  <rect
                    x={barStartX - 3}
                    y={barY - 2}
                    width={barW + 6}
                    height={barH + 4}
                    rx={5}
                    fill="none"
                    stroke={barStroke}
                    strokeWidth={1.3}
                    strokeDasharray="4 2.5"
                  />
                )}
                <text
                  x={valueLabelX}
                  y={barY + 14}
                  textAnchor={valueLabelAnchor}
                  fill={valueLabelFill}
                  fontSize={11}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatIntPt(step.r)}
                </text>
              </>
            )}

            {/* Metadado do quociente / papel do passo */}
            <text
              x={rightMetaX}
              y={barY + 14}
              fill={
                step.isGcdRow
                  ? isCoprime
                    ? SVG_TOKENS.ok
                    : SVG_TOKENS.warn
                  : SVG_TOKENS.muted
              }
              fontSize={11}
              fontWeight={step.isGcdRow ? 700 : 500}
              fontFamily={SVG_TOKENS.fontMono}
            >
              {rightText}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function MiniRsaCycleSvg({ rsa }: { rsa: MiniRsaResult }): JSX.Element {
  const uid = useId().replace(/:/g, '');
  const arrowEncId = `${uid}-enc`;
  const arrowDecId = `${uid}-dec`;

  const cText = rsa.ciphertext !== null ? formatIntPt(rsa.ciphertext) : '—';
  const dText = rsa.d !== null ? formatIntPt(rsa.d) : '∄';
  const mPrimeText = rsa.decrypted !== null ? formatIntPt(rsa.decrypted) : '—';

  return (
    <div
      style={{
        marginTop: '12px',
        paddingTop: '12px',
        borderTop: '1px solid var(--line)',
        display: 'flex',
        flexDirection: 'column',
        gap: '8px',
      }}
    >
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'baseline',
          justifyContent: 'space-between',
          gap: '4px 10px',
        }}
      >
        <strong style={{ fontSize: '0.82rem', color: 'var(--ink)' }}>
          Ciclo Mini-RSA (p = 17, q = 19, n = 323, φ(n) = 288)
        </strong>
        <span
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '0.75rem',
            fontWeight: 700,
            color: rsa.recovered ? 'var(--ok)' : 'var(--warn)',
          }}
        >
          {rsa.recovered
            ? `m' = ${mPrimeText} = m ✓`
            : `chave privada d indisponível (mdc = ${formatIntPt(rsa.gcdEPhi)})`}
        </span>
      </div>

      <svg
        viewBox="0 0 520 124"
        className="wlab-viz-svg"
        role="img"
        aria-label={
          rsa.recovered
            ? `Ciclo Mini-RSA verificado: mensagem m = ${rsa.message} cifrada para c = ${rsa.ciphertext} com e = ${rsa.e} módulo 323 e decifrada com d = ${rsa.d} recuperando m' = ${rsa.decrypted}`
            : `Ciclo Mini-RSA bloqueado: expoente e = ${rsa.e} não é coprimo com 288`
        }
      >
        <defs>
          <marker
            id={arrowEncId}
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="6.5"
            markerHeight="6.5"
            orient="auto"
          >
            <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill={CHART_COLORS[0]} />
          </marker>
          <marker
            id={arrowDecId}
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="6.5"
            markerHeight="6.5"
            orient="auto"
          >
            <path
              d="M 0 1.2 L 9 5 L 0 8.8 z"
              fill={rsa.recovered ? CHART_COLORS[2] : CHART_COLORS[1]}
            />
          </marker>
        </defs>

        {/* Nó 1: Mensagem m */}
        <rect
          x={10}
          y={26}
          width={116}
          height={64}
          rx={8}
          fill={SVG_TOKENS.surfaceElevated}
          stroke={CHART_COLORS[0]}
          strokeWidth={1.8}
        />
        <text
          x={68}
          y={46}
          textAnchor="middle"
          fill={SVG_TOKENS.muted}
          fontSize={10.5}
          fontWeight={600}
          fontFamily={SVG_TOKENS.fontSans}
        >
          Mensagem m
        </text>
        <text
          x={68}
          y={72}
          textAnchor="middle"
          fill={SVG_TOKENS.ink}
          fontSize={16}
          fontWeight={700}
          fontFamily={SVG_TOKENS.fontMono}
        >
          {formatIntPt(rsa.message)}
        </text>

        {/* Seta 1: Cifragem */}
        <line
          x1={128}
          y1={58}
          x2={198}
          y2={58}
          stroke={CHART_COLORS[0]}
          strokeWidth={2}
          markerEnd={`url(#${arrowEncId})`}
        />
        <text
          x={163}
          y={36}
          textAnchor="middle"
          fill={CHART_COLORS[0]}
          fontSize={10.5}
          fontWeight={700}
          fontFamily={SVG_TOKENS.fontMono}
        >
          m{toSuperscript(rsa.e)} mod 323
        </text>
        <text
          x={163}
          y={50}
          textAnchor="middle"
          fill={SVG_TOKENS.muted}
          fontSize={10}
          fontFamily={SVG_TOKENS.fontSans}
        >
          cifrar (e = {formatIntPt(rsa.e)})
        </text>

        {/* Nó 2: Cifra c */}
        <rect
          x={202}
          y={26}
          width={116}
          height={64}
          rx={8}
          fill={SVG_TOKENS.surface}
          stroke={rsa.validKeyPair ? CHART_COLORS[3] : CHART_COLORS[1]}
          strokeWidth={1.8}
          strokeDasharray={rsa.validKeyPair ? undefined : '5 3'}
        />
        <text
          x={260}
          y={46}
          textAnchor="middle"
          fill={SVG_TOKENS.muted}
          fontSize={10.5}
          fontWeight={600}
          fontFamily={SVG_TOKENS.fontSans}
        >
          Cifra c
        </text>
        <text
          x={260}
          y={72}
          textAnchor="middle"
          fill={SVG_TOKENS.ink}
          fontSize={16}
          fontWeight={700}
          fontFamily={SVG_TOKENS.fontMono}
        >
          {cText}
        </text>

        {/* Seta 2: Decifragem */}
        <line
          x1={320}
          y1={58}
          x2={390}
          y2={58}
          stroke={rsa.recovered ? CHART_COLORS[2] : CHART_COLORS[1]}
          strokeWidth={2}
          strokeDasharray={rsa.recovered ? undefined : '5 3'}
          markerEnd={`url(#${arrowDecId})`}
        />
        <text
          x={355}
          y={36}
          textAnchor="middle"
          fill={rsa.recovered ? CHART_COLORS[2] : CHART_COLORS[1]}
          fontSize={10.5}
          fontWeight={700}
          fontFamily={SVG_TOKENS.fontMono}
        >
          {rsa.d !== null ? `c${toSuperscript(rsa.d)} mod 323` : 'cᵈ mod 323'}
        </text>
        <text
          x={355}
          y={50}
          textAnchor="middle"
          fill={SVG_TOKENS.muted}
          fontSize={10}
          fontFamily={SVG_TOKENS.fontSans}
        >
          decifrar (d = {dText})
        </text>

        {/* Nó 3: Recuperada m' */}
        <rect
          x={394}
          y={26}
          width={116}
          height={64}
          rx={8}
          fill={rsa.recovered ? SVG_TOKENS.okSoft : SVG_TOKENS.warnSoft}
          stroke={rsa.recovered ? CHART_COLORS[2] : CHART_COLORS[1]}
          strokeWidth={2}
        />
        <text
          x={452}
          y={46}
          textAnchor="middle"
          fill={rsa.recovered ? SVG_TOKENS.ok : SVG_TOKENS.warn}
          fontSize={10.5}
          fontWeight={700}
          fontFamily={SVG_TOKENS.fontSans}
        >
          {rsa.recovered ? "Recuperada m' ✓" : "Bloqueada"}
        </text>
        <text
          x={452}
          y={72}
          textAnchor="middle"
          fill={SVG_TOKENS.ink}
          fontSize={16}
          fontWeight={700}
          fontFamily={SVG_TOKENS.fontMono}
        >
          {mPrimeText}
        </text>

        {/* Linha inferior de verificação */}
        <text
          x={260}
          y={112}
          textAnchor="middle"
          fill={SVG_TOKENS.muted}
          fontSize={10.5}
          fontFamily={SVG_TOKENS.fontMono}
        >
          {rsa.validKeyPair && rsa.d !== null
            ? `mdc(m, 323) = ${formatIntPt(rsa.gcdMessageN)} · e·d = ${formatIntPt(rsa.e * rsa.d)} ≡ 1 (mod 288)${
                rsa.isMultipleOfPrimeFactor ? ' · múltiplo de primo recuperado via TCR' : ''
              }`
            : `Requer mdc(e, 288) = 1 para existir d = e⁻¹ mod 288`}
        </text>
      </svg>
    </div>
  );
}

function EuclidRsaLab(props: EuclidRsaLabProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialState(props), [props]);
  const [state, setState, resetState] =
    useSyncedProps<EuclidRsaLabState>(initialState);
  const [selectedStepIndex, setSelectedStepIndex] = useState<number | null>(null);

  const analysis = useMemo(() => analyzeEuclidRsaState(state), [state]);
  const isDefaultState = useMemo(
    () => statesEqual(state, initialState),
    [state, initialState],
  );

  const activeStep = useMemo(() => {
    if (selectedStepIndex === null) {
      return analysis.trace.steps.find((step) => step.isGcdRow) ?? analysis.trace.steps[0];
    }
    return (
      analysis.trace.steps.find((step) => step.index === selectedStepIndex) ??
      analysis.trace.steps.find((step) => step.isGcdRow) ??
      analysis.trace.steps[0]
    );
  }, [analysis.trace.steps, selectedStepIndex]);

  const handleSelectPreset = (presetId: string) => {
    const parsed = euclidRsaPresetSchema.safeParse(presetId);
    if (!parsed.success) return;
    const presetDef = getPresetConfig(parsed.data);
    setState({
      preset: presetDef.id,
      a: presetDef.a,
      b: presetDef.b,
      message: presetDef.message,
      rsaMode: presetDef.rsaMode,
    });
    setSelectedStepIndex(null);
  };

  const handleReset = () => {
    resetState();
    setSelectedStepIndex(null);
  };

  const handleChangeA = (nextA: number) => {
    setState((prev) => ({
      ...prev,
      a: nextA,
    }));
    setSelectedStepIndex(null);
  };

  const handleChangeB = (nextB: number) => {
    setState((prev) => ({
      ...prev,
      b: nextB,
    }));
    setSelectedStepIndex(null);
  };

  const handleChangeMessage = (nextMessage: number) => {
    setState((prev) => ({
      ...prev,
      message: nextMessage,
    }));
  };

  const { trace, miniRsa } = analysis;
  const gcdTone: KpiTone = trace.gcd === 1 ? 'ok' : 'warn';
  const invTone: KpiTone = trace.inverseBModA !== null ? 'ok' : 'warn';
  const stepsTone: KpiTone = analysis.fibonacci.isConsecutiveFibonacci ? 'info' : 'accent';

  return (
    <LabShell
      ariaLabel="Laboratório interativo do Algoritmo de Euclides Estendido, Identidade de Bézout e Mini-RSA"
      title="Algoritmo de Euclides Estendido, Bézout e Mini-RSA"
      subtitle={`(a, b) = (${formatIntPt(state.a)}, ${formatIntPt(state.b)})${
        state.rsaMode ? ` · Modo Mini-RSA (n = ${MINI_RSA_PARAMS.n}, m = ${formatIntPt(state.message)})` : ''
      }`}
      presets={EUCLID_RSA_PRESETS}
      activePresetId={analysis.matchedPresetId}
      onSelectPreset={handleSelectPreset}
      onReset={handleReset}
      resetLabel="Restaurar padrão"
      resetDisabled={isDefaultState}
      footer={
        <>
          Dica experimental: compare <strong>Fibonacci (Pior Caso)</strong> (10 divisões para{' '}
          <code>144, 89</code>) com <strong>Fator Comum (Sem Inverso)</strong> (<code>252, 105</code>,{' '}
          <code>mdc = 21</code>); depois ative <strong>Mini-RSA (n = 323)</strong> e teste múltiplos de{' '}
          <code>17</code> ou <code>19</code> (como <code>m = 19</code> ou <code>m = 34</code>) em{' '}
          <strong>Mensagem m</strong> para confirmar que a decifragem ainda recupera <code>m</code>.
        </>
      }
    >
      {/* Controles de entrada: Inteiro a, Inteiro b e Mensagem m */}
      <ControlsGrid cols={3}>
        <IntegerControl
          label="Inteiro a"
          value={state.a}
          min={2}
          max={500}
          hint={
            state.rsaMode
              ? 'No Mini-RSA, a = φ(323) = 288'
              : 'Módulo de referência para b⁻¹ mod a'
          }
          onChange={handleChangeA}
        />
        <IntegerControl
          label="Inteiro b"
          value={state.b}
          min={1}
          max={500}
          hint={
            state.rsaMode
              ? 'Expoente público e (precisa de mdc(e, 288) = 1)'
              : 'Segundo inteiro da divisão euclidiana'
          }
          onChange={handleChangeB}
        />
        <IntegerControl
          label="Mensagem m"
          value={state.message}
          min={0}
          max={322}
          disabled={!state.rsaMode}
          hint={
            state.rsaMode
              ? 'Faixa 0..322 (teste múltiplos de 17 ou 19)'
              : 'Ative Mini-RSA (n = 323) para cifrar m'
          }
          onChange={handleChangeMessage}
        />
      </ControlsGrid>

      {/* Banner semântico de regime */}
      <RegimeBanner
        tone={analysis.regime.tone}
        tag={analysis.regime.tag}
        meta={analysis.regime.meta}
      >
        {analysis.regime.text}
      </RegimeBanner>

      {/* KpiStrip SEM columns fixa: colapso natural 2×2 em mobile 390px */}
      <KpiStrip ariaLabel="Indicadores do Algoritmo de Euclides Estendido e aritmética modular">
        <KpiCard
          label="mdc(a, b)"
          value={formatIntPt(trace.gcd)}
          sublabel={
            trace.gcd === 1
              ? 'coprimos (mdc = 1)'
              : `divisor comum > 1`
          }
          tone={gcdTone}
        />
        <KpiCard
          label="Passos (divisões)"
          value={formatIntPt(trace.divisionCount)}
          sublabel={
            state.a < state.b
              ? `inclui 1 troca inicial · Lamé ≤ ${formatIntPt(trace.lameBound)}`
              : `cota de Lamé ≤ ${formatIntPt(trace.lameBound)}`
          }
          tone={stepsTone}
        />
        <KpiCard
          label="Bézout (s, t)"
          value={`(${formatIntPt(trace.s)}, ${formatIntPt(trace.t)})`}
          sublabel={`${formatLinearCombination(trace.s, state.a, trace.t, state.b)} = ${formatIntPt(trace.gcd)}`}
          tone="accent"
        />
        <KpiCard
          label="Inverso b⁻¹ mod a"
          value={
            trace.inverseBModA !== null
              ? formatIntPt(trace.inverseBModA)
              : 'Não existe'
          }
          sublabel={
            trace.inverseBModA !== null
              ? `${formatIntPt(state.b)}·${formatIntPt(trace.inverseBModA)} ≡ 1 (mod ${formatIntPt(state.a)})`
              : state.a < 2
                ? 'requer módulo a ≥ 2'
                : 'requer mdc(a, b) = 1'
          }
          tone={invTone}
        />
      </KpiStrip>

      {/* Visualização dupla sincronizada */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 310px), 1fr))',
          gap: '14px',
        }}
      >
        {/* Painel 1: Escada de Restos + Ciclo Mini-RSA acoplado */}
        <VizPanel
          title="Escada de Restos de Euclides"
          subtitle={`Queda dos restos r₀ → r₁ → … → r${toSubscript(trace.steps.length - 2)} = mdc(${formatIntPt(state.a)}, ${formatIntPt(state.b)})`}
          legend={
            <>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                <span
                  aria-hidden="true"
                  style={{
                    display: 'inline-block',
                    width: '12px',
                    height: '8px',
                    borderRadius: '2px',
                    backgroundColor: CHART_COLORS[0],
                  }}
                />
                <span>Resto rᵢ</span>
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                <span
                  aria-hidden="true"
                  style={{
                    display: 'inline-block',
                    width: '12px',
                    height: '8px',
                    borderRadius: '2px',
                    backgroundColor: trace.gcd === 1 ? CHART_COLORS[2] : CHART_COLORS[1],
                    border: `1px dashed ${trace.gcd === 1 ? CHART_COLORS[2] : CHART_COLORS[1]}`,
                  }}
                />
                <span>Último resto ≠ 0 (MDC)</span>
              </span>
            </>
          }
          caption="Clique em qualquer barra (ou linha da tabela) para inspecionar a divisão euclidiana e a atualização dos coeficientes de Bézout."
        >
          <RemainderLadderSvg
            trace={trace}
            selectedStepIndex={activeStep.index}
            onSelectStep={setSelectedStepIndex}
          />
          {state.rsaMode && miniRsa && <MiniRsaCycleSvg rsa={miniRsa} />}
        </VizPanel>

        {/* Painel 2: Tabela Interativa do Algoritmo de Euclides Estendido */}
        <VizPanel
          title="Tabela do Algoritmo de Euclides Estendido"
          subtitle={`Invariante preservado em 100% das linhas: sᵢ·${formatIntPt(state.a)} + tᵢ·${formatIntPt(state.b)} = rᵢ`}
          caption={
            trace.inverseBModA !== null
              ? `Na linha do MDC (i = ${trace.steps.length - 2}), t = ${formatIntPt(trace.t)} reduzido módulo ${formatIntPt(state.a)} fornece b⁻¹ = ${formatIntPt(trace.inverseBModA)}.`
              : `Como o último resto não nulo é ${formatIntPt(trace.gcd)}, o menor inteiro positivo da forma s·a + t·b é ${formatIntPt(trace.gcd)} (nunca 1).`
          }
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            {/* Resumo do passo selecionado */}
            <div
              style={{
                padding: '8px 10px',
                borderLeft: `2.5px solid ${
                  activeStep.isGcdRow
                    ? trace.gcd === 1
                      ? 'var(--ok)'
                      : 'var(--warn)'
                    : 'var(--accent)'
                }`,
                backgroundColor: 'var(--surface)',
                borderRadius: 'var(--radius-xs)',
                fontSize: '0.78rem',
                fontFamily: 'var(--font-mono)',
                fontVariantNumeric: 'tabular-nums',
                color: 'var(--ink)',
              }}
            >
              {activeStep.q === null ? (
                <span>
                  <strong>Passo i = {activeStep.index} (inicialização):</strong>{' '}
                  <span style={{ whiteSpace: 'nowrap' }}>
                    r<sub>{activeStep.index}</sub> = {formatIntPt(activeStep.r)} ={' '}
                    {formatLinearCombination(activeStep.s, state.a, activeStep.t, state.b)} ✓
                  </span>
                </span>
              ) : (
                <span>
                  <strong>Passo i = {activeStep.index}:</strong>{' '}
                  <span style={{ whiteSpace: 'nowrap' }}>
                    {formatIntPt(activeStep.dividend ?? 0)} ={' '}
                    <strong>{formatIntPt(activeStep.q)}</strong>·
                    {formatIntPt(activeStep.divisor ?? 0)} +{' '}
                    <strong>{formatIntPt(activeStep.r)}</strong>
                  </span>
                  {' · '}
                  <span style={{ whiteSpace: 'nowrap' }}>
                    {formatLinearCombination(activeStep.s, state.a, activeStep.t, state.b)} ={' '}
                    {formatIntPt(activeStep.r)} ✓
                  </span>
                </span>
              )}
            </div>

            {/* Tabela booktabs com scroll horizontal seguro */}
            <div style={{ width: '100%', overflowX: 'auto' }}>
              <table
                style={{
                  width: '100%',
                  borderCollapse: 'collapse',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.77rem',
                  fontVariantNumeric: 'tabular-nums',
                }}
              >
                <thead>
                  <tr
                    style={{
                      borderTop: '1.5px solid var(--border-strong)',
                      borderBottom: '1px solid var(--border-strong)',
                      color: 'var(--muted)',
                      fontFamily: 'var(--font-sans)',
                      fontSize: '0.74rem',
                      textAlign: 'right',
                    }}
                  >
                    <th scope="col" style={{ padding: '6px 6px', textAlign: 'center' }}>
                      i
                    </th>
                    <th scope="col" style={{ padding: '6px 6px' }}>
                      r<sub>i</sub>
                    </th>
                    <th scope="col" style={{ padding: '6px 6px' }}>
                      q<sub>i</sub>
                    </th>
                    <th scope="col" style={{ padding: '6px 6px' }}>
                      s<sub>i</sub>
                    </th>
                    <th scope="col" style={{ padding: '6px 6px' }}>
                      t<sub>i</sub>
                    </th>
                    <th scope="col" style={{ padding: '6px 6px', textAlign: 'left' }}>
                      Invariante (s<sub>i</sub>·a + t<sub>i</sub>·b = r<sub>i</sub>)
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {trace.steps.map((step) => {
                    const isSelected = activeStep.index === step.index;
                    const rowBg = step.isGcdRow
                      ? trace.gcd === 1
                        ? 'var(--ok-soft)'
                        : 'var(--warn-soft)'
                      : isSelected
                        ? 'var(--accent-soft)'
                        : 'transparent';
                    const rowAccent = step.isGcdRow
                      ? trace.gcd === 1
                        ? 'var(--ok)'
                        : 'var(--warn)'
                      : 'var(--ink)';

                    const handleRowKeyDown = (event: KeyboardEvent<HTMLTableRowElement>) => {
                      if (event.key === 'Enter' || event.key === ' ') {
                        event.preventDefault();
                        setSelectedStepIndex(step.index);
                      }
                    };

                    return (
                      <tr
                        key={step.index}
                        tabIndex={0}
                        aria-selected={isSelected}
                        onClick={() => setSelectedStepIndex(step.index)}
                        onKeyDown={handleRowKeyDown}
                        style={{
                          cursor: 'pointer',
                          backgroundColor: rowBg,
                          borderBottom: '1px solid var(--line)',
                          fontWeight: step.isGcdRow ? 700 : 500,
                          color: step.isTerminalZero ? 'var(--muted)' : 'var(--ink)',
                        }}
                      >
                        <td
                          style={{
                            padding: '9px 6px',
                            textAlign: 'center',
                            color: step.isGcdRow ? rowAccent : 'var(--muted)',
                          }}
                        >
                          {step.index}
                        </td>
                        <td
                          style={{
                            padding: '9px 6px',
                            textAlign: 'right',
                            color: rowAccent,
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {formatIntPt(step.r)}
                          {step.isGcdRow ? ' ★' : ''}
                        </td>
                        <td
                          style={{
                            padding: '9px 6px',
                            textAlign: 'right',
                            color: 'var(--muted)',
                          }}
                        >
                          {step.q !== null ? formatIntPt(step.q) : '—'}
                        </td>
                        <td style={{ padding: '9px 6px', textAlign: 'right' }}>
                          {formatIntPt(step.s)}
                        </td>
                        <td style={{ padding: '9px 6px', textAlign: 'right' }}>
                          {formatIntPt(step.t)}
                        </td>
                        <td
                          style={{
                            padding: '9px 6px',
                            textAlign: 'left',
                            whiteSpace: 'nowrap',
                          }}
                        >
                          <span>
                            {formatLinearCombination(step.s, state.a, step.t, state.b)} ={' '}
                            <strong>{formatIntPt(step.invariantValue)}</strong>
                          </span>{' '}
                          <span
                            style={{
                              color: step.invariantHolds ? 'var(--ok)' : 'var(--danger)',
                              fontWeight: 700,
                            }}
                            aria-label={
                              step.invariantHolds ? 'invariante verificado' : 'invariante violado'
                            }
                          >
                            {step.invariantHolds ? '✓' : '✗'}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </VizPanel>
      </div>
    </LabShell>
  );
}

export const euclidRsaLabWidget: WidgetDefinition<EuclidRsaLabProps> = {
  id: 'euclid-rsa-lab',
  bookSlug: 'matematica-discreta',
  kind: 'interactive_lab',
  title: 'Algoritmo de Euclides Estendido, Bézout e Mini-RSA',
  propsSchema: euclidRsaLabPropsSchema,
  defaultProps: DEFAULT_EUCLID_RSA_LAB_PROPS,
  Component: EuclidRsaLab,
};
