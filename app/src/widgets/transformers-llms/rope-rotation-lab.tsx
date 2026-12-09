import { type CSSProperties, type JSX, useMemo } from 'react';
import { z } from 'zod';
import {
  CHART_COLORS,
  CHART_DASH_PATTERNS,
  ControlsGrid,
  KpiCard,
  KpiStrip,
  type LabPresetItem,
  LabShell,
  ParamSlider,
  RegimeBanner,
  type RegimeTone,
  SVG_TOKENS,
  SvgPlotFrame,
  VizPanel,
  clamp,
  formatIntPt,
  formatPt,
  formatSignedPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const ROPE_PRESET_IDS = ['vizinhos', 'longa-distancia', 'base-alta'] as const;
export type RopePresetId = (typeof ROPE_PRESET_IDS)[number];

export const ROPE_BASE_THETA_OPTIONS = [100, 10000, 500000] as const;
export const ROPE_DIM = 16;
export const ROPE_NUM_BANDS = ROPE_DIM / 2;

export const ropePresetSchema = z.enum(ROPE_PRESET_IDS);

export const ropeRotationLabPropsSchema = z
  .object({
    posQ: z.number().int().min(0).max(512).optional(),
    posK: z.number().int().min(0).max(512).optional(),
    baseTheta: z.number().finite().min(10).max(10_000_000).optional(),
    shiftAll: z.number().int().min(-256).max(256).optional(),
    preset: ropePresetSchema.optional(),
  })
  .strict();

export type RopeRotationLabProps = z.infer<typeof ropeRotationLabPropsSchema>;

export interface RopePresetDefinition extends LabPresetItem {
  id: RopePresetId;
  posQ: number;
  posK: number;
  baseTheta: number;
  shiftAll: number;
  description: string;
}

export const ROPE_PRESETS: readonly RopePresetDefinition[] = [
  {
    id: 'vizinhos',
    label: 'Vizinhos (m − n = 2)',
    title: 'Tokens próximos: alta frequência gira rápido, bandas médias e baixas permanecem alinhadas',
    posQ: 6,
    posK: 4,
    baseTheta: 10000,
    shiftAll: 0,
    description:
      'Tokens a 2 posições de distância com base clássica θ = 10.000: forte coerência nas bandas média e baixa.',
  },
  {
    id: 'longa-distancia',
    label: 'Longa distância (m − n = 40)',
    title: 'Distância relativa ampla sob θ = 10.000: defasagem acumulada reduz o produto escalar',
    posQ: 48,
    posK: 8,
    baseTheta: 10000,
    shiftAll: 0,
    description:
      'Separação de 40 tokens sob θ = 10.000: as bandas rápidas giram múltiplas voltas e a banda média defasa claramente.',
  },
  {
    id: 'base-alta',
    label: 'Base alta (θ = 500.000)',
    title: 'Mesma distância m − n = 40, mas com base θ = 500.000 usada em contextos longos (estilo Llama 3)',
    posQ: 48,
    posK: 8,
    baseTheta: 500000,
    shiftAll: 0,
    description:
      'Elevar θ de 10.000 para 500.000 estica o comprimento de onda das bandas média e baixa, preservando alinhamento em contextos longos.',
  },
] as const;

export const DEFAULT_ROPE_ROTATION_PROPS: RopeRotationLabProps = {
  posQ: 6,
  posK: 4,
  baseTheta: 10000,
  shiftAll: 0,
  preset: 'vizinhos',
};

export function getRopePreset(id: RopePresetId): RopePresetDefinition {
  const found = ROPE_PRESETS.find((item) => item.id === id);
  return found ?? ROPE_PRESETS[0];
}

/** Frequência angular da banda i (0 <= i < dim/2): omega_i(theta) = theta^(-2i / dim). */
export function ropeFrequency(bandIndex: number, dim: number, baseTheta: number): number {
  return Math.pow(baseTheta, -(2 * bandIndex) / dim);
}

/** Comprimento de onda (em tokens) de uma volta completa (2π rad) na banda i. */
export function ropeWavelength(bandIndex: number, dim: number, baseTheta: number): number {
  return (2 * Math.PI) / ropeFrequency(bandIndex, dim, baseTheta);
}

/** Vetores base canônicos q, k em R^dim (norma L2 exata = 1, alinhados por par para leitura angular clara). */
export function buildCanonicalRopeVectors(dim: number = ROPE_DIM): {
  q: number[];
  k: number[];
} {
  const numBands = Math.floor(dim / 2);
  const pairRadius = 1 / Math.sqrt(numBands);
  const q: number[] = new Array(dim);
  const k: number[] = new Array(dim);

  // Fase inicial suave por banda (idêntica em q e k para que o ângulo entre R_m q e R_n k seja exatamente (m - n) omega_i)
  for (let i = 0; i < numBands; i += 1) {
    const basePhase = (i * Math.PI) / 10;
    const x = pairRadius * Math.cos(basePhase);
    const y = pairRadius * Math.sin(basePhase);
    q[2 * i] = x;
    q[2 * i + 1] = y;
    k[2 * i] = x;
    k[2 * i + 1] = y;
  }

  return { q, k };
}

/** Aplica a rotação posicional RoPE R_pos em blocos 2x2 independentes sobre v em R^dim. */
export function applyRope(
  vec: readonly number[],
  position: number,
  baseTheta: number,
): number[] {
  const dim = vec.length;
  const numBands = Math.floor(dim / 2);
  const out = new Array<number>(dim);

  for (let i = 0; i < numBands; i += 1) {
    const omega = ropeFrequency(i, dim, baseTheta);
    const angle = position * omega;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    const x = vec[2 * i];
    const y = vec[2 * i + 1];
    out[2 * i] = x * c - y * s;
    out[2 * i + 1] = x * s + y * c;
  }

  if (dim % 2 === 1) {
    out[dim - 1] = vec[dim - 1];
  }

  return out;
}

export function l2Norm(vec: readonly number[]): number {
  let sumSq = 0;
  for (const x of vec) {
    sumSq += x * x;
  }
  return Math.sqrt(sumSq);
}

export function innerProduct(a: readonly number[], b: readonly number[]): number {
  const len = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < len; i += 1) {
    sum += a[i] * b[i];
  }
  return sum;
}

/** Produto escalar rotacionado <R_posQ q, R_posK k>. */
export function ropeDotProduct(
  q: readonly number[],
  k: readonly number[],
  posQ: number,
  posK: number,
  baseTheta: number,
): number {
  const rq = applyRope(q, posQ, baseTheta);
  const rk = applyRope(k, posK, baseTheta);
  return innerProduct(rq, rk);
}

/** Reduz um ângulo arbitrário em radianos para o intervalo principal (-π, π]. */
export function wrapAnglePi(radians: number): number {
  const twoPi = 2 * Math.PI;
  let wrapped = ((radians + Math.PI) % twoPi + twoPi) % twoPi - Math.PI;
  if (wrapped <= -Math.PI) {
    wrapped += twoPi;
  }
  return wrapped;
}

export interface RopeBandSnapshot {
  bandIndex: number;
  roleLabel: string;
  formulaLabel: string;
  omega: number;
  wavelength: number;
  /** Vetores unitários no plano 2D da banda após translação global Δ. */
  qRotUnit: readonly [number, number];
  kRotUnit: readonly [number, number];
  /** Vetores unitários antes da translação global (Δ = 0) para comparação visual. */
  qOrigUnit: readonly [number, number];
  kOrigUnit: readonly [number, number];
  /** Ângulos em radianos no plano 2D. */
  qAngle: number;
  kAngle: number;
  /** Ângulo relativo exato (m - n) * omega_i em radianos. */
  relativeAngleRad: number;
  /** Ângulo relativo reduzido em (-π, π] para o arco SVG. */
  wrappedRelativeRad: number;
  /** Contribuição cosseno cos((m - n) * omega_i) desta banda. */
  bandCosine: number;
}

export interface RopeDecayPoint {
  delta: number;
  score: number;
}

export interface RopeSimulationResult {
  posQ: number;
  posK: number;
  shiftAll: number;
  effectivePosQ: number;
  effectivePosK: number;
  relativeDistance: number;
  baseTheta: number;
  dim: number;
  normQOriginal: number;
  normQRotated: number;
  normError: number;
  dotOriginal: number;
  dotShifted: number;
  translationInvarianceError: number;
  featuredBands: readonly RopeBandSnapshot[];
  decayCurve: readonly RopeDecayPoint[];
  referenceDecayCurve: readonly RopeDecayPoint[];
}

const FEATURED_BAND_SPECS = [
  { bandIndex: 0, roleLabel: 'Alta frequência', formulaLabel: 'i = 0' },
  { bandIndex: ROPE_DIM / 4, roleLabel: 'Frequência média', formulaLabel: 'i = d_k/4 = 4' },
  { bandIndex: ROPE_DIM / 2 - 1, roleLabel: 'Baixa frequência', formulaLabel: 'i = d_k/2 − 1 = 7' },
] as const;

export const DECAY_DELTA_MIN = -64;
export const DECAY_DELTA_MAX = 64;

export function simulateRopeState(params: {
  posQ: number;
  posK: number;
  baseTheta: number;
  shiftAll: number;
}): RopeSimulationResult {
  const { posQ, posK, baseTheta, shiftAll } = params;
  const effectivePosQ = posQ + shiftAll;
  const effectivePosK = posK + shiftAll;
  const relativeDistance = posQ - posK;

  const { q, k } = buildCanonicalRopeVectors(ROPE_DIM);

  const rqOrig = applyRope(q, posQ, baseTheta);
  const rkOrig = applyRope(k, posK, baseTheta);
  const rqShift = applyRope(q, effectivePosQ, baseTheta);
  const rkShift = applyRope(k, effectivePosK, baseTheta);

  const normQOriginal = l2Norm(q);
  const normQRotated = l2Norm(rqShift);
  const normError = Math.abs(normQRotated - normQOriginal);

  const dotOriginal = innerProduct(rqOrig, rkOrig);
  const dotShifted = innerProduct(rqShift, rkShift);
  const translationInvarianceError = Math.abs(dotShifted - dotOriginal);

  const pairRadius = 1 / Math.sqrt(ROPE_NUM_BANDS);

  const featuredBands: RopeBandSnapshot[] = FEATURED_BAND_SPECS.map((spec) => {
    const idx = spec.bandIndex;
    const omega = ropeFrequency(idx, ROPE_DIM, baseTheta);
    const wavelength = ropeWavelength(idx, ROPE_DIM, baseTheta);

    const qRotUnit: [number, number] = [
      rqShift[2 * idx] / pairRadius,
      rqShift[2 * idx + 1] / pairRadius,
    ];
    const kRotUnit: [number, number] = [
      rkShift[2 * idx] / pairRadius,
      rkShift[2 * idx + 1] / pairRadius,
    ];
    const qOrigUnit: [number, number] = [
      rqOrig[2 * idx] / pairRadius,
      rqOrig[2 * idx + 1] / pairRadius,
    ];
    const kOrigUnit: [number, number] = [
      rkOrig[2 * idx] / pairRadius,
      rkOrig[2 * idx + 1] / pairRadius,
    ];

    const qAngle = Math.atan2(qRotUnit[1], qRotUnit[0]);
    const kAngle = Math.atan2(kRotUnit[1], kRotUnit[0]);
    const relativeAngleRad = relativeDistance * omega;
    const wrappedRelativeRad = wrapAnglePi(relativeAngleRad);
    const bandCosine = Math.cos(relativeAngleRad);

    return {
      bandIndex: idx,
      roleLabel: spec.roleLabel,
      formulaLabel: spec.formulaLabel,
      omega,
      wavelength,
      qRotUnit,
      kRotUnit,
      qOrigUnit,
      kOrigUnit,
      qAngle,
      kAngle,
      relativeAngleRad,
      wrappedRelativeRad,
      bandCosine,
    };
  });

  const decayCurve: RopeDecayPoint[] = [];
  const referenceDecayCurve: RopeDecayPoint[] = [];
  for (let delta = DECAY_DELTA_MIN; delta <= DECAY_DELTA_MAX; delta += 1) {
    decayCurve.push({
      delta,
      score: ropeDotProduct(q, k, delta, 0, baseTheta),
    });
    referenceDecayCurve.push({
      delta,
      score: ropeDotProduct(q, k, delta, 0, 10000),
    });
  }

  return {
    posQ,
    posK,
    shiftAll,
    effectivePosQ,
    effectivePosK,
    relativeDistance,
    baseTheta,
    dim: ROPE_DIM,
    normQOriginal,
    normQRotated,
    normError,
    dotOriginal,
    dotShifted,
    translationInvarianceError,
    featuredBands,
    decayCurve,
    referenceDecayCurve,
  };
}

interface LabState {
  posQ: number;
  posK: number;
  baseTheta: number;
  shiftAll: number;
}

export function resolveInitialRopeState(props: RopeRotationLabProps): LabState {
  const presetDef = getRopePreset(props.preset ?? DEFAULT_ROPE_ROTATION_PROPS.preset ?? 'vizinhos');
  return {
    posQ: props.posQ ?? presetDef.posQ,
    posK: props.posK ?? presetDef.posK,
    baseTheta: props.baseTheta ?? presetDef.baseTheta,
    shiftAll: props.shiftAll ?? presetDef.shiftAll,
  };
}

function formatScientificError(err: number): string {
  if (err === 0) return '0,00 (exato)';
  if (err < 1e-15) return '< 10⁻¹⁵';
  const exp = Math.floor(Math.log10(err));
  const mantissa = err / Math.pow(10, exp);
  return `${formatPt(mantissa, 1)} × 10^${exp}`;
}

function formatWavelength(tokens: number): string {
  if (tokens >= 10000) {
    return `${formatIntPt(tokens)} tok`;
  }
  if (tokens >= 100) {
    return `${formatPt(tokens, 0)} tok`;
  }
  return `${formatPt(tokens, 1)} tok`;
}

function formatOmega(omega: number): string {
  if (omega >= 0.01) return formatPt(omega, 3);
  if (omega >= 0.0001) return formatPt(omega, 5);
  return omega.toExponential(1).replace('.', ',');
}

function buildArcSectorPath(
  cx: number,
  cy: number,
  radius: number,
  startAngleMath: number,
  deltaAngleMath: number,
): string | null {
  if (Math.abs(deltaAngleMath) < 0.015) return null;
  // Em SVG o eixo Y cresce para baixo, então ângulo matemático α corresponde a (cos α, -sin α)
  const endAngleMath = startAngleMath + deltaAngleMath;
  const x1 = cx + radius * Math.cos(startAngleMath);
  const y1 = cy - radius * Math.sin(startAngleMath);
  const x2 = cx + radius * Math.cos(endAngleMath);
  const y2 = cy - radius * Math.sin(endAngleMath);
  const largeArcFlag = Math.abs(deltaAngleMath) > Math.PI ? 1 : 0;
  // Sentido anti-horário matemático (delta > 0) = sweepFlag 0 em SVG
  const sweepFlag = deltaAngleMath > 0 ? 0 : 1;
  return `M ${cx.toFixed(1)} ${cy.toFixed(1)} L ${x1.toFixed(1)} ${y1.toFixed(1)} A ${radius.toFixed(1)} ${radius.toFixed(1)} 0 ${largeArcFlag} ${sweepFlag} ${x2.toFixed(1)} ${y2.toFixed(1)} Z`;
}

function getRegimeView(
  sim: RopeSimulationResult,
): { tone: RegimeTone; tag: string; text: string; meta: string } {
  if (sim.shiftAll !== 0) {
    return {
      tone: 'ok',
      tag: `Invariância à translação (Δ = ${formatSignedPt(sim.shiftAll, 0)})`,
      text: `Deslocar ambos os tokens para m' = ${sim.effectivePosQ} e n' = ${sim.effectivePosK} gira os vetores juntos em cada plano 2D, mas mantém o ângulo relativo (m − n)ω_i e o produto escalar rigorosamente intactos.`,
      meta: `erro = ${formatScientificError(sim.translationInvarianceError)}`,
    };
  }

  if (sim.relativeDistance === 0) {
    return {
      tone: 'accent',
      tag: 'Coincidência posicional (m = n)',
      text: 'Na mesma posição absoluta, os vetores rotacionados mantêm ângulo relativo 0 em todas as bandas de frequência, atingindo o alinhamento máximo de 1,0000.',
      meta: `m − n = 0 · ⟨Rq, Rk⟩ = ${formatPt(sim.dotShifted, 4)}`,
    };
  }

  if (sim.baseTheta >= 100000) {
    return {
      tone: 'info',
      tag: `Contexto longo (θ = ${formatIntPt(sim.baseTheta)})`,
      text: `Elevar a base θ alonga os comprimentos de onda das bandas média e baixa (λ₄ = ${formatWavelength(sim.featuredBands[1].wavelength)}), reduzindo a defasagem para distâncias grandes como m − n = ${sim.relativeDistance}.`,
      meta: `m − n = ${formatSignedPt(sim.relativeDistance, 0)} · ⟨Rq, Rk⟩ = ${formatPt(sim.dotShifted, 3)}`,
    };
  }

  if (sim.baseTheta <= 500) {
    return {
      tone: 'warn',
      tag: `Base compacta (θ = ${formatIntPt(sim.baseTheta)})`,
      text: `Com θ baixo, até as bandas intermediárias e lentas completam ciclos rapidamente, causando oscilações e queda mais brusca do produto escalar com a distância.`,
      meta: `λ₇ = ${formatWavelength(sim.featuredBands[2].wavelength)}`,
    };
  }

  return {
    tone: 'accent',
    tag: `RoPE padrão (θ = ${formatIntPt(sim.baseTheta)})`,
    text: `Com m = ${sim.posQ} e n = ${sim.posK} (distância relativa ${formatSignedPt(sim.relativeDistance, 0)}), teste o controle “Translação global Δ” abaixo para ver a rotação rígida que preserva ⟨R_m q, R_n k⟩.`,
    meta: `m − n = ${formatSignedPt(sim.relativeDistance, 0)} · ⟨Rq, Rk⟩ = ${formatPt(sim.dotShifted, 3)}`,
  };
}

const THETA_BTN_STYLE: CSSProperties = {
  fontFamily: 'var(--font-mono)',
  fontSize: '0.8rem',
};

function RopeBandCircle({
  band,
  hasShift,
}: {
  band: RopeBandSnapshot;
  hasShift: boolean;
}): JSX.Element {
  const cx = 90;
  const cy = 92;
  const r = 60;

  const qx = cx + r * band.qRotUnit[0];
  const qy = cy - r * band.qRotUnit[1];
  const kx = cx + r * band.kRotUnit[0];
  const ky = cy - r * band.kRotUnit[1];

  const qOrigX = cx + r * band.qOrigUnit[0];
  const qOrigY = cy - r * band.qOrigUnit[1];
  const kOrigX = cx + r * band.kOrigUnit[0];
  const kOrigY = cy - r * band.kOrigUnit[1];

  // Posicionamento dos rótulos q e k um pouco além do círculo
  const qLabelX = cx + (r + 14) * band.qRotUnit[0];
  const qLabelY = cy - (r + 14) * band.qRotUnit[1];
  const kLabelX = cx + (r + 14) * band.kRotUnit[0];
  const kLabelY = cy - (r + 14) * band.kRotUnit[1];

  const arcPath = buildArcSectorPath(cx, cy, 34, band.kAngle, band.wrappedRelativeRad);
  const relDeg = (band.relativeAngleRad * 180) / Math.PI;

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        gap: '4px',
        padding: '8px',
        borderRadius: 'var(--radius-xs)',
        backgroundColor: 'var(--surface)',
        borderTop: `2px solid ${CHART_COLORS[band.bandIndex === 0 ? 0 : band.bandIndex === 4 ? 2 : 3]}`,
      }}
    >
      <div style={{ textAlign: 'center' }}>
        <div style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--ink)' }}>
          {band.roleLabel}
        </div>
        <div
          style={{
            fontSize: '0.7rem',
            fontFamily: 'var(--font-mono)',
            color: 'var(--muted)',
          }}
        >
          {band.formulaLabel} · ω = {formatOmega(band.omega)}
        </div>
      </div>

      <svg
        viewBox="0 0 180 184"
        className="wlab-viz-svg"
        style={{ maxWidth: '184px' }}
        role="img"
        aria-label={`Plano 2D da banda ${band.roleLabel}: ângulo relativo ${formatSignedPt(relDeg, 1)} graus, cosseno ${formatPt(band.bandCosine, 3)}`}
      >
        {/* Eixos ortogonais e círculo unitário */}
        <line
          x1={cx - r - 8}
          y1={cy}
          x2={cx + r + 8}
          y2={cy}
          stroke={SVG_TOKENS.line}
          strokeWidth={1}
        />
        <line
          x1={cx}
          y1={cy - r - 8}
          x2={cx}
          y2={cy + r + 8}
          stroke={SVG_TOKENS.line}
          strokeWidth={1}
        />
        <circle
          cx={cx}
          cy={cy}
          r={r}
          fill={SVG_TOKENS.paper}
          fillOpacity={0.65}
          stroke={SVG_TOKENS.borderStrong}
          strokeWidth={1.1}
          strokeDasharray="3 3"
        />

        {/* Arco do ângulo relativo (m - n) * omega_i */}
        {arcPath && (
          <path
            d={arcPath}
            fill={CHART_COLORS[2]}
            fillOpacity={0.22}
            stroke={CHART_COLORS[2]}
            strokeWidth={1.3}
          />
        )}

        {/* Posições originais (fantasmas) quando Δ != 0 */}
        {hasShift && (
          <g opacity={0.42}>
            <line
              x1={cx}
              y1={cy}
              x2={qOrigX}
              y2={qOrigY}
              stroke={CHART_COLORS[0]}
              strokeWidth={1.2}
              strokeDasharray="2 3"
            />
            <line
              x1={cx}
              y1={cy}
              x2={kOrigX}
              y2={kOrigY}
              stroke={CHART_COLORS[1]}
              strokeWidth={1.2}
              strokeDasharray="2 3"
            />
            <circle cx={qOrigX} cy={qOrigY} r={2.4} fill={CHART_COLORS[0]} />
            <circle cx={kOrigX} cy={kOrigY} r={2.4} fill={CHART_COLORS[1]} />
          </g>
        )}

        {/* Vetor R_{n+Δ} k (tracejado + quadrado) */}
        <line
          x1={cx}
          y1={cy}
          x2={kx}
          y2={ky}
          stroke={CHART_COLORS[1]}
          strokeWidth={2.2}
          strokeDasharray="5 3"
        />
        <rect
          x={kx - 3.6}
          y={ky - 3.6}
          width={7.2}
          height={7.2}
          fill={CHART_COLORS[1]}
          stroke={SVG_TOKENS.paper}
          strokeWidth={1}
        />

        {/* Vetor R_{m+Δ} q (contínuo + círculo) */}
        <line x1={cx} y1={cy} x2={qx} y2={qy} stroke={CHART_COLORS[0]} strokeWidth={2.4} />
        <circle
          cx={qx}
          cy={qy}
          r={4.2}
          fill={CHART_COLORS[0]}
          stroke={SVG_TOKENS.paper}
          strokeWidth={1.2}
        />

        {/* Centro */}
        <circle cx={cx} cy={cy} r={2.2} fill={SVG_TOKENS.ink} />

        {/* Rótulos diretos q e k (fontSize >= 10) */}
        <text
          x={qLabelX}
          y={qLabelY + 3.5}
          textAnchor="middle"
          fill={CHART_COLORS[0]}
          fontSize={11}
          fontWeight={700}
          fontFamily={SVG_TOKENS.fontMono}
        >
          q
        </text>
        {Math.hypot(qLabelX - kLabelX, qLabelY - kLabelY) > 14 && (
          <text
            x={kLabelX}
            y={kLabelY + 3.5}
            textAnchor="middle"
            fill={CHART_COLORS[1]}
            fontSize={11}
            fontWeight={700}
            fontFamily={SVG_TOKENS.fontMono}
          >
            k
          </text>
        )}

        {/* Rótulo do ângulo relativo na base do SVG */}
        <text
          x={cx}
          y={176}
          textAnchor="middle"
          fill={SVG_TOKENS.ink}
          fontSize={10.5}
          fontFamily={SVG_TOKENS.fontMono}
        >
          Δφ = {formatSignedPt(band.relativeAngleRad, 2)} rad ({formatSignedPt(relDeg, 0)}°)
        </text>
      </svg>

      <div
        style={{
          width: '100%',
          display: 'flex',
          justifyContent: 'space-between',
          gap: '6px',
          fontSize: '0.7rem',
          fontFamily: 'var(--font-mono)',
          fontVariantNumeric: 'tabular-nums',
          color: 'var(--muted)',
          borderTop: '1px solid var(--line)',
          paddingTop: '5px',
        }}
      >
        <span>λ = {formatWavelength(band.wavelength)}</span>
        <span style={{ color: 'var(--ink)', fontWeight: 600 }}>
          cos = {formatSignedPt(band.bandCosine, 3)}
        </span>
      </div>
    </div>
  );
}

function RopeRotationLab(props: RopeRotationLabProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialRopeState(props), [props]);
  const [state, setState, resetState] = useSyncedProps<LabState>(initialState);

  const sim = useMemo(() => simulateRopeState(state), [state]);
  const regimeView = useMemo(() => getRegimeView(sim), [sim]);

  const activePresetId = useMemo(() => {
    for (const p of ROPE_PRESETS) {
      if (
        p.posQ === state.posQ &&
        p.posK === state.posK &&
        p.baseTheta === state.baseTheta &&
        p.shiftAll === state.shiftAll
      ) {
        return p.id;
      }
    }
    return null;
  }, [state]);

  const isDefaultState =
    state.posQ === initialState.posQ &&
    state.posK === initialState.posK &&
    state.baseTheta === initialState.baseTheta &&
    state.shiftAll === initialState.shiftAll;

  const handleSelectPreset = (presetId: string): void => {
    const parsed = ropePresetSchema.safeParse(presetId);
    if (!parsed.success) return;
    const def = getRopePreset(parsed.data);
    setState({
      posQ: def.posQ,
      posK: def.posK,
      baseTheta: def.baseTheta,
      shiftAll: def.shiftAll,
    });
  };

  const showRefCurve = state.baseTheta !== 10000;
  const clampedDeltaForPlot = clamp(sim.relativeDistance, DECAY_DELTA_MIN, DECAY_DELTA_MAX);

  return (
    <LabShell
      ariaLabel="Laboratório interativo de codificação posicional rotatória (RoPE)"
      title="Laboratório RoPE — Rotações 2D, Invariância Relativa e Base de Frequência θ"
      subtitle="Rotacione consulta q e chave k em múltiplos planos de frequência, aplique uma translação global Δ e observe como ⟨R_m q, R_n k⟩ depende apenas de m − n."
      presets={ROPE_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          Experimento guiado: fixe qualquer par <strong>(m, n)</strong> e arraste{' '}
          <strong>Translação global Δ</strong> de −20 até +40 — observe os vetores girarem juntos
          nos três planos 2D enquanto o arco verde <strong>(m − n)ω_i</strong> e o produto escalar
          permanecem invariantes até precisão de máquina (<strong>&lt; 10⁻¹²</strong>).
        </>
      }
    >
      <RegimeBanner tone={regimeView.tone} tag={regimeView.tag} meta={regimeView.meta}>
        {regimeView.text}
      </RegimeBanner>

      {/* Seletor rápido de base de frequência theta */}
      <div
        role="group"
        aria-label="Base de frequência RoPE (theta)"
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          gap: '8px',
        }}
      >
        <span style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--muted)' }}>
          Base de frequência θ:
        </span>
        {ROPE_BASE_THETA_OPTIONS.map((theta) => {
          const active = state.baseTheta === theta;
          return (
            <button
              key={theta}
              type="button"
              className="wlab-preset-btn"
              aria-pressed={active}
              onClick={() => setState((prev) => ({ ...prev, baseTheta: theta }))}
              style={THETA_BTN_STYLE}
            >
              θ = {formatIntPt(theta)}
            </button>
          );
        })}
        {!ROPE_BASE_THETA_OPTIONS.includes(
          state.baseTheta as (typeof ROPE_BASE_THETA_OPTIONS)[number],
        ) && (
          <span
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '0.78rem',
              color: 'var(--accent)',
              fontWeight: 600,
            }}
          >
            (personalizada: θ = {formatIntPt(state.baseTheta)})
          </span>
        )}
      </div>

      {/* Sliders: posQ (m), posK (n) e shiftAll (Δ) */}
      <ControlsGrid cols={3}>
        <ParamSlider
          label="Posição da consulta m"
          value={clamp(state.posQ, 0, 64)}
          min={0}
          max={64}
          step={1}
          showBounds
          onChange={(v) => setState((prev) => ({ ...prev, posQ: Math.round(v) }))}
          formatValue={(v) => `m = ${Math.round(v)}`}
          hint={
            state.shiftAll !== 0
              ? `Posição efetiva com Δ: m' = ${sim.effectivePosQ}.`
              : 'Índice absoluto do token consulta q.'
          }
        />

        <ParamSlider
          label="Posição da chave n"
          value={clamp(state.posK, 0, 64)}
          min={0}
          max={64}
          step={1}
          showBounds
          onChange={(v) => setState((prev) => ({ ...prev, posK: Math.round(v) }))}
          formatValue={(v) => `n = ${Math.round(v)}`}
          hint={
            state.shiftAll !== 0
              ? `Posição efetiva com Δ: n' = ${sim.effectivePosK}.`
              : 'Índice absoluto do token chave k.'
          }
        />

        <ParamSlider
          label="Translação global Δ"
          value={clamp(state.shiftAll, -20, 40)}
          min={-20}
          max={40}
          step={1}
          showBounds
          onChange={(v) => setState((prev) => ({ ...prev, shiftAll: Math.round(v) }))}
          formatValue={(v) => `Δ = ${formatSignedPt(Math.round(v), 0)}`}
          hint="Soma Δ simultaneamente em m e n (m+Δ, n+Δ) preservando m − n."
        />
      </ControlsGrid>

      {/* KPIs de invariância e ortogonalidade */}
      <KpiStrip ariaLabel="Métricas de ortogonalidade e invariância do RoPE">
        <KpiCard
          label="Distância relativa (m − n)"
          value={formatSignedPt(sim.relativeDistance, 0)}
          sublabel={`m' = ${sim.effectivePosQ}, n' = ${sim.effectivePosK} (Δ = ${formatSignedPt(sim.shiftAll, 0)})`}
          tone="accent"
        />
        <KpiCard
          label="Produto escalar ⟨R_m'q, R_n'k⟩"
          value={formatSignedPt(sim.dotShifted, 4)}
          sublabel={`Média das ${ROPE_NUM_BANDS} bandas (d_k = ${ROPE_DIM})`}
          tone={sim.dotShifted >= 0.5 ? 'ok' : sim.dotShifted >= 0 ? 'info' : 'warn'}
        />
        <KpiCard
          label="Norma preservada ‖R_m'q‖₂"
          value={formatPt(sim.normQRotated, 4)}
          sublabel={`= ‖q‖₂ (${formatPt(sim.normQOriginal, 4)}) · ortogonal`}
          tone="ok"
        />
        <KpiCard
          label="Erro de invariância (Δ)"
          value={formatScientificError(sim.translationInvarianceError)}
          sublabel="|⟨R_{m+Δ}q, R_{n+Δ}k⟩ − ⟨R_mq, R_nk⟩| < 10⁻¹²"
          tone="ok"
        />
      </KpiStrip>

      {/* Painel 1: Três círculos/planos 2D lado a lado */}
      <VizPanel
        title="Rotações 2D por banda de frequência (d_k = 16)"
        subtitle="Cada par de coordenadas gira como um vetor complexo com velocidade angular ω_i = θ^(−2i/d_k)."
        legend={
          <>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <svg width={20} height={10} viewBox="0 0 20 10" aria-hidden="true">
                <line x1={1} y1={5} x2={15} y2={5} stroke={CHART_COLORS[0]} strokeWidth={2.4} />
                <circle cx={16} cy={5} r={3} fill={CHART_COLORS[0]} />
              </svg>
              R_(m+Δ) q
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <svg width={20} height={10} viewBox="0 0 20 10" aria-hidden="true">
                <line
                  x1={1}
                  y1={5}
                  x2={14}
                  y2={5}
                  stroke={CHART_COLORS[1]}
                  strokeWidth={2.2}
                  strokeDasharray="4 2"
                />
                <rect x={13} y={2.5} width={5} height={5} fill={CHART_COLORS[1]} />
              </svg>
              R_(n+Δ) k
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <span
                aria-hidden="true"
                style={{
                  width: '12px',
                  height: '10px',
                  borderRadius: '2px',
                  backgroundColor: CHART_COLORS[2],
                  opacity: 0.45,
                  border: `1px solid ${CHART_COLORS[2]}`,
                  display: 'inline-block',
                }}
              />
              Arco relativo (m − n)ω_i
            </span>
          </>
        }
        caption={
          sim.shiftAll !== 0
            ? 'As linhas pontilhadas sutis marcam as posições originais (Δ = 0): note que ambos os vetores giraram juntos pelo mesmo ângulo Δ·ω_i, mantendo o setor verde idêntico.'
            : 'Mova “Translação global Δ” para visualizar o giro rígido simultâneo de q e k sobre o círculo unitário.'
        }
      >
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(176px, 1fr))',
            gap: '12px',
          }}
        >
          {sim.featuredBands.map((band) => (
            <RopeBandCircle key={band.bandIndex} band={band} hasShift={sim.shiftAll !== 0} />
          ))}
        </div>
      </VizPanel>

      {/* Painel 2: Curva de decaimento em função de m - n */}
      <VizPanel
        title="Decaimento do produto escalar ⟨R_m q, R_n k⟩ vs. distância relativa (m − n)"
        subtitle="Soma coerente de todas as 8 bandas de frequência (d_k = 16); o marcador indica o par ativo."
        legend={
          <>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <svg width={18} height={10} viewBox="0 0 18 10" aria-hidden="true">
                <line x1={1} y1={5} x2={17} y2={5} stroke={CHART_COLORS[0]} strokeWidth={2.2} />
              </svg>
              Base ativa (θ = {formatIntPt(sim.baseTheta)})
            </span>
            {showRefCurve && (
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                <svg width={18} height={10} viewBox="0 0 18 10" aria-hidden="true">
                  <line
                    x1={1}
                    y1={5}
                    x2={17}
                    y2={5}
                    stroke={CHART_COLORS[5]}
                    strokeWidth={1.8}
                    strokeDasharray={CHART_DASH_PATTERNS[1]}
                  />
                </svg>
                Referência (θ = 10.000)
              </span>
            )}
          </>
        }
        caption={
          <>
            A curva é estritamente função da diferença relativa <em>m − n</em> e independe de{' '}
            <em>Δ</em>. Com <strong>θ = 500.000</strong>, o envelope de longo alcance permanece
            elevado em distâncias maiores.
          </>
        }
      >
        <SvgPlotFrame
          width={520}
          height={218}
          margin={{ top: 18, right: 16, bottom: 40, left: 62 }}
          xDomain={[DECAY_DELTA_MIN, DECAY_DELTA_MAX]}
          yDomain={[-0.4, 1.24]}
          xTicks={[-64, -32, 0, 32, 64]}
          yTicks={[-0.4, 0, 0.5, 1]}
          xLabel="Distância relativa (m − n)"
          yLabel="⟨R_m q, R_n k⟩"
          ariaLabel="Curva de decaimento do produto escalar RoPE em função da distância relativa m menos n"
        >
          {({ innerWidth, innerHeight, xScale, yScale }) => {
            const toPath = (points: readonly RopeDecayPoint[]): string =>
              points
                .map(
                  (pt, idx) =>
                    `${idx === 0 ? 'M' : 'L'} ${xScale(pt.delta).toFixed(1)} ${yScale(pt.score).toFixed(1)}`,
                )
                .join(' ');

            const activeX = xScale(clampedDeltaForPlot);
            const activeY = yScale(sim.dotShifted);

            const labelText = `d=${formatSignedPt(sim.relativeDistance, 0)} → ${formatPt(sim.dotShifted, 3)}`;
            const estLabelW = Math.max(82, labelText.length * 6.5 + 8);
            const anchorRight = activeX + 8 + estLabelW > innerWidth;
            const labelX = anchorRight ? activeX - 8 : activeX + 8;
            const labelAnchor: 'start' | 'end' = anchorRight ? 'end' : 'start';
            const spanMinX = anchorRight ? labelX - estLabelW : labelX;
            const spanMaxX = anchorRight ? labelX : labelX + estLabelW;

            // Encontra o ponto mais alto (menor Y SVG) da curva no intervalo horizontal do rótulo
            // para posicioná-lo sempre acima da curva azul sem cruzá-la.
            let localCurveTopY = activeY;
            for (const pt of sim.decayCurve) {
              const px = xScale(pt.delta);
              if (px >= spanMinX - 4 && px <= spanMaxX + 4) {
                const py = yScale(pt.score);
                if (py < localCurveTopY) {
                  localCurveTopY = py;
                }
              }
            }
            if (showRefCurve) {
              for (const pt of sim.referenceDecayCurve) {
                const px = xScale(pt.delta);
                if (px >= spanMinX - 4 && px <= spanMaxX + 4) {
                  const py = yScale(pt.score);
                  if (py < localCurveTopY) {
                    localCurveTopY = py;
                  }
                }
              }
            }
            const labelY = Math.max(12, Math.min(activeY - 10, localCurveTopY - 8));

            return (
              <>
                {showRefCurve && (
                  <path
                    d={toPath(sim.referenceDecayCurve)}
                    fill="none"
                    stroke={CHART_COLORS[5]}
                    strokeWidth={1.7}
                    strokeDasharray={CHART_DASH_PATTERNS[1]}
                    opacity={0.8}
                  />
                )}

                <path
                  d={toPath(sim.decayCurve)}
                  fill="none"
                  stroke={CHART_COLORS[0]}
                  strokeWidth={2.2}
                />

                {/* Marcador vertical e ponto na distância relativa atual */}
                <line
                  x1={activeX}
                  y1={0}
                  x2={activeX}
                  y2={innerHeight}
                  stroke={SVG_TOKENS.accent}
                  strokeWidth={1.3}
                  strokeDasharray="3 3"
                />
                <circle
                  cx={activeX}
                  cy={activeY}
                  r={4.8}
                  fill={CHART_COLORS[1]}
                  stroke={SVG_TOKENS.paper}
                  strokeWidth={1.5}
                />
                <text
                  x={labelX}
                  y={labelY}
                  textAnchor={labelAnchor}
                  fill={SVG_TOKENS.ink}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                  style={{
                    paintOrder: 'stroke',
                    stroke: SVG_TOKENS.paper,
                    strokeWidth: 3.5,
                    strokeLinejoin: 'round',
                  }}
                >
                  {labelText}
                </text>
              </>
            );
          }}
        </SvgPlotFrame>
      </VizPanel>
    </LabShell>
  );
}

export const ropeRotationLabWidget: WidgetDefinition<RopeRotationLabProps> = {
  id: 'rope-rotation-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Laboratório Interativo de Codificação Posicional Rotatória (RoPE)',
  propsSchema: ropeRotationLabPropsSchema,
  defaultProps: DEFAULT_ROPE_ROTATION_PROPS,
  Component: RopeRotationLab,
};
