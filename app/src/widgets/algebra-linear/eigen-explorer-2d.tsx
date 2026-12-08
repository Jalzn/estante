import { type JSX, useId, useMemo } from 'react';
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
  formatPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const EIGEN_PRESET_IDS = [
  'simetrico',
  'hiperbolico',
  'rotacao',
  'cisalhamento-defeituoso',
] as const;

export type EigenPresetId = (typeof EIGEN_PRESET_IDS)[number];

export const eigenPresetSchema = z.enum(EIGEN_PRESET_IDS);

export const eigenExplorer2dPropsSchema = z
  .object({
    a: z.number().finite().min(-4).max(4).optional(),
    b: z.number().finite().min(-4).max(4).optional(),
    c: z.number().finite().min(-4).max(4).optional(),
    d: z.number().finite().min(-4).max(4).optional(),
    probeAngleDeg: z.number().finite().min(0).max(360).optional(),
    preset: eigenPresetSchema.optional(),
  })
  .strict();

export type EigenExplorer2dProps = z.infer<typeof eigenExplorer2dPropsSchema>;

export interface Matrix2x2Params {
  a: number;
  b: number;
  c: number;
  d: number;
}

export interface EigenExplorerState extends Matrix2x2Params {
  probeAngleDeg: number;
}

export interface EigenPresetDefinition extends LabPresetItem {
  id: EigenPresetId;
  matrix: Matrix2x2Params;
}

export const EIGEN_PRESETS: readonly EigenPresetDefinition[] = [
  {
    id: 'simetrico',
    label: 'Simétrica (autovetores ⊥)',
    title: 'Matriz simétrica A = [[2, 1], [1, 2]]: λ₁ = 3, λ₂ = 1 e autoespaços ortogonais em 45° e 135°',
    matrix: { a: 2, b: 1, c: 1, d: 2 },
  },
  {
    id: 'hiperbolico',
    label: 'Hiperbólica (sela real)',
    title: 'Matriz hiperbólica A = [[2, 1], [0,5, −1]]: dois autovalores reais de sinais opostos (sela não ortogonal)',
    matrix: { a: 2, b: 1, c: 0.5, d: -1 },
  },
  {
    id: 'rotacao',
    label: 'Rotação pura (ℂ)',
    title: 'Rotação de 90° A = [[0, −1], [1, 0]]: autovalores λ = ±i, nenhuma direção invariante real',
    matrix: { a: 0, b: -1, c: 1, d: 0 },
  },
  {
    id: 'cisalhamento-defeituoso',
    label: 'Cisalhamento defeituoso',
    title: 'Cisalhamento A = [[1, 1], [0, 1]]: λ = 1 com mₐ = 2 e m_g = 1, apenas uma reta invariante real',
    matrix: { a: 1, b: 1, c: 0, d: 1 },
  },
] as const;

export const DEFAULT_EIGEN_EXPLORER_PROPS: EigenExplorer2dProps = {
  a: 2,
  b: 1,
  c: 1,
  d: 2,
  probeAngleDeg: 30,
  preset: 'simetrico',
};

export const ALIGNMENT_CROSS_TOL = 0.04;

const ZERO_TOL = 1e-10;
const SYMMETRIC_TOL = 1e-9;

export type EigenRegime = 'real-distintos' | 'escalar' | 'defeituoso' | 'complexos';

export type Eigenvalues2x2 =
  | {
      kind: 'real-distinct';
      lambda1: number;
      lambda2: number;
    }
  | {
      kind: 'real-repeated';
      lambda: number;
    }
  | {
      kind: 'complex-conjugate';
      real: number;
      imag: number;
      modulus: number;
      rotationAngleDeg: number;
    };

export interface EigenDirection {
  lambda: number;
  vector: [number, number];
  angleDeg: number;
  label: string;
}

export interface EigenAnalysis2x2 {
  trace: number;
  det: number;
  discriminant: number;
  regime: EigenRegime;
  isDiagonalizableOverR: boolean;
  isSymmetric: boolean;
  isFullPlaneEigenspace: boolean;
  algebraicMultiplicity: readonly [1, 1] | readonly [2];
  geometricMultiplicity: readonly [1, 1] | readonly [2] | readonly [1] | readonly [];
  eigenvalues: Eigenvalues2x2;
  eigendirections: readonly EigenDirection[];
}

export interface ProbeAnalysis {
  angleDeg: number;
  angleRad: number;
  x: [number, number];
  ax: [number, number];
  axNorm: number;
  dot: number;
  cross: number;
  absCross: number;
  rayleigh: number;
  angleBetweenDeg: number | null;
  signedAngleBetweenDeg: number | null;
  isAligned: boolean;
  matchedEigenIndex: number | null;
}

function cleanZero(value: number): number {
  return Math.abs(value) < ZERO_TOL ? 0 : value;
}

export function getPresetMatrix(id: EigenPresetId): Matrix2x2Params {
  const found = EIGEN_PRESETS.find((item) => item.id === id);
  return found ? { ...found.matrix } : { ...EIGEN_PRESETS[0].matrix };
}

export function resolveInitialState(props: EigenExplorer2dProps): EigenExplorerState {
  const base = getPresetMatrix(props.preset ?? 'simetrico');
  return {
    a: props.a ?? base.a,
    b: props.b ?? base.b,
    c: props.c ?? base.c,
    d: props.d ?? base.d,
    probeAngleDeg: props.probeAngleDeg ?? 30,
  };
}

export function matrixEqual(m1: Matrix2x2Params, m2: Matrix2x2Params, tol = 1e-9): boolean {
  return (
    Math.abs(m1.a - m2.a) <= tol &&
    Math.abs(m1.b - m2.b) <= tol &&
    Math.abs(m1.c - m2.c) <= tol &&
    Math.abs(m1.d - m2.d) <= tol
  );
}

export function stateEqual(s1: EigenExplorerState, s2: EigenExplorerState): boolean {
  return matrixEqual(s1, s2) && Math.abs(s1.probeAngleDeg - s2.probeAngleDeg) <= 1e-9;
}

export function findMatchingPreset(matrix: Matrix2x2Params): EigenPresetId | null {
  for (const preset of EIGEN_PRESETS) {
    if (matrixEqual(matrix, preset.matrix)) {
      return preset.id;
    }
  }
  return null;
}

/**
 * Aplica a matriz 2×2 A = [[a, b], [c, d]] ao vetor coluna (x, y)ᵀ.
 */
export function applyMatrix2x2(
  matrix: Matrix2x2Params,
  vec: readonly [number, number],
): [number, number] {
  const [x, y] = vec;
  return [cleanZero(matrix.a * x + matrix.b * y), cleanZero(matrix.c * x + matrix.d * y)];
}

/**
 * Canonicaliza um vetor unitário v em ℝ² para o semiplano superior [0°, 180°),
 * evitando saltos de sinal arbitrários nas retas invariantes.
 */
function canonicalizeUnitDirection(vx: number, vy: number): {
  vector: [number, number];
  angleDeg: number;
} {
  const norm = Math.hypot(vx, vy);
  if (norm <= ZERO_TOL) {
    return { vector: [1, 0], angleDeg: 0 };
  }
  let ux = vx / norm;
  let uy = vy / norm;

  if (uy < -ZERO_TOL || (Math.abs(uy) <= ZERO_TOL && ux < 0)) {
    ux = -ux;
    uy = -uy;
  }

  ux = cleanZero(ux);
  uy = cleanZero(uy);
  let angleDeg = (Math.atan2(uy, ux) * 180) / Math.PI;
  if (angleDeg < 0 || Math.abs(angleDeg - 180) < 1e-9) {
    angleDeg = 0;
  }
  return {
    vector: [ux, uy],
    angleDeg: cleanZero(angleDeg),
  };
}

/**
 * Calcula uma direção unitária no núcleo ker(A − λI) escolhendo a linha de maior norma
 * de (A − λI) para estabilidade numérica.
 */
function computeRealEigendirection(
  matrix: Matrix2x2Params,
  lambda: number,
  label: string,
): EigenDirection {
  const m11 = matrix.a - lambda;
  const m12 = matrix.b;
  const m21 = matrix.c;
  const m22 = matrix.d - lambda;

  const r1Norm = Math.hypot(m11, m12);
  const r2Norm = Math.hypot(m21, m22);

  let vx: number;
  let vy: number;
  if (r1Norm >= r2Norm && r1Norm > ZERO_TOL) {
    vx = -m12;
    vy = m11;
  } else {
    vx = m22;
    vy = -m21;
  }

  const { vector, angleDeg } = canonicalizeUnitDirection(vx, vy);
  return {
    lambda: cleanZero(lambda),
    vector,
    angleDeg,
    label,
  };
}

/**
 * Análise espectral completa de uma matriz real 2×2:
 * traço, determinante, discriminante Δ = (a − d)² + 4bc = tr² − 4 det,
 * autovalores reais ou complexos conjugados, multiplicidades (mₐ, m_g),
 * classificação de regime e direções invariantes reais.
 */
export function analyzeEigen2x2(matrix: Matrix2x2Params): EigenAnalysis2x2 {
  const { a, b, c, d } = matrix;
  const trace = cleanZero(a + d);
  const det = cleanZero(a * d - b * c);
  // Forma equivalente a tr² − 4·det com menor cancelamento catastrófico
  const rawDisc = (a - d) * (a - d) + 4 * b * c;
  const scaleSq = a * a + b * b + c * c + d * d;
  const discTol = Math.max(ZERO_TOL, 1e-10 * scaleSq);
  const isSymmetric = Math.abs(b - c) <= SYMMETRIC_TOL;

  // Caso 1: Δ > 0 — dois autovalores reais distintos (diagonalizável em ℝ)
  if (rawDisc > discTol) {
    const sqrtDisc = Math.sqrt(rawDisc);
    const lambda1 = cleanZero((trace + sqrtDisc) / 2);
    const lambda2 = cleanZero((trace - sqrtDisc) / 2);

    const dir1 = computeRealEigendirection(matrix, lambda1, 'E₁');
    const dir2 = computeRealEigendirection(matrix, lambda2, 'E₂');

    return {
      trace,
      det,
      discriminant: cleanZero(rawDisc),
      regime: 'real-distintos',
      isDiagonalizableOverR: true,
      isSymmetric,
      isFullPlaneEigenspace: false,
      algebraicMultiplicity: [1, 1],
      geometricMultiplicity: [1, 1],
      eigenvalues: {
        kind: 'real-distinct',
        lambda1,
        lambda2,
      },
      eigendirections: [dir1, dir2],
    };
  }

  // Caso 2: Δ < 0 — autovalores complexos conjugados α ± βi (sem direções invariantes reais)
  if (rawDisc < -discTol) {
    const real = cleanZero(trace / 2);
    const imag = Math.sqrt(-rawDisc) / 2;
    const modulus = Math.hypot(real, imag);
    const rotationAngleDeg = cleanZero((Math.atan2(imag, real) * 180) / Math.PI);

    return {
      trace,
      det,
      discriminant: cleanZero(rawDisc),
      regime: 'complexos',
      isDiagonalizableOverR: false,
      isSymmetric: false,
      isFullPlaneEigenspace: false,
      algebraicMultiplicity: [1, 1],
      geometricMultiplicity: [],
      eigenvalues: {
        kind: 'complex-conjugate',
        real,
        imag,
        modulus,
        rotationAngleDeg,
      },
      eigendirections: [],
    };
  }

  // Caso 3: Δ = 0 — autovalor real repetido λ = tr / 2 (mₐ = 2)
  const lambda = cleanZero(trace / 2);
  const shiftFrob = Math.hypot(a - lambda, b, c, d - lambda);
  const scalarTol = Math.max(1e-7, 1e-7 * Math.sqrt(scaleSq));

  // Subcaso 3a: matriz escalar A = λI₂ (m_g = 2, todo ℝ² é autoespaço)
  if (shiftFrob <= scalarTol) {
    return {
      trace,
      det,
      discriminant: 0,
      regime: 'escalar',
      isDiagonalizableOverR: true,
      isSymmetric: true,
      isFullPlaneEigenspace: true,
      algebraicMultiplicity: [2],
      geometricMultiplicity: [2],
      eigenvalues: {
        kind: 'real-repeated',
        lambda,
      },
      eigendirections: [],
    };
  }

  // Subcaso 3b: matriz defeituosa (mₐ = 2, m_g = 1 — apenas uma reta invariante real)
  const dir = computeRealEigendirection(matrix, lambda, 'E₁');
  return {
    trace,
    det,
    discriminant: 0,
    regime: 'defeituoso',
    isDiagonalizableOverR: false,
    isSymmetric,
    isFullPlaneEigenspace: false,
    algebraicMultiplicity: [2],
    geometricMultiplicity: [1],
    eigenvalues: {
      kind: 'real-repeated',
      lambda,
    },
    eigendirections: [dir],
  };
}

/**
 * Avalia o vetor-teste unitário x(θ) = (cos θ, sin θ)ᵀ, sua imagem Ax(θ),
 * o produto vetorial escalar x × Ax, o quociente de Rayleigh xᵀAx e o critério
 * de alinhamento |x × Ax| < 0,04 com algum autoespaço real.
 */
export function analyzeProbeVector(
  matrix: Matrix2x2Params,
  probeAngleDeg: number,
  precomputed?: EigenAnalysis2x2,
): ProbeAnalysis {
  const analysis = precomputed ?? analyzeEigen2x2(matrix);
  const angleRad = (probeAngleDeg * Math.PI) / 180;
  const x: [number, number] = [cleanZero(Math.cos(angleRad)), cleanZero(Math.sin(angleRad))];
  const ax = applyMatrix2x2(matrix, x);
  const axNorm = Math.hypot(ax[0], ax[1]);

  const dot = cleanZero(x[0] * ax[0] + x[1] * ax[1]);
  const cross = cleanZero(x[0] * ax[1] - x[1] * ax[0]);
  const absCross = Math.abs(cross);
  const rayleigh = dot;

  let signedAngleBetweenDeg: number | null = null;
  let angleBetweenDeg: number | null = null;
  if (axNorm > ZERO_TOL) {
    signedAngleBetweenDeg = cleanZero((Math.atan2(cross, dot) * 180) / Math.PI);
    angleBetweenDeg = Math.abs(signedAngleBetweenDeg);
  }

  const isAligned = analysis.regime !== 'complexos' && absCross < ALIGNMENT_CROSS_TOL;

  let matchedEigenIndex: number | null = null;
  if (isAligned && analysis.eigendirections.length > 0) {
    let bestScore = -1;
    let bestIdx = 0;
    analysis.eigendirections.forEach((dir, idx) => {
      const alignmentCos = Math.abs(x[0] * dir.vector[0] + x[1] * dir.vector[1]);
      if (alignmentCos > bestScore) {
        bestScore = alignmentCos;
        bestIdx = idx;
      }
    });
    matchedEigenIndex = bestIdx;
  }

  return {
    angleDeg: probeAngleDeg,
    angleRad,
    x,
    ax,
    axNorm,
    dot,
    cross,
    absCross,
    rayleigh,
    angleBetweenDeg,
    signedAngleBetweenDeg,
    isAligned,
    matchedEigenIndex,
  };
}

/**
 * Amostra a imagem do círculo unitário A(S¹) para contextualizar a trajetória da ponta de Ax(θ).
 */
export function sampleUnitCircleImage(
  matrix: Matrix2x2Params,
  segments = 96,
): Array<[number, number]> {
  const steps = Math.max(8, Math.trunc(segments));
  const points: Array<[number, number]> = [];
  for (let i = 0; i <= steps; i += 1) {
    const theta = (2 * Math.PI * i) / steps;
    points.push(applyMatrix2x2(matrix, [Math.cos(theta), Math.sin(theta)]));
  }
  return points;
}

/**
 * Recorta a reta paramétrica P(t) = origin + t · direction à caixa fechada [min, max]².
 */
export function clipParametricLineToBox(
  origin: readonly [number, number],
  direction: readonly [number, number],
  min: number,
  max: number,
): [[number, number], [number, number]] | null {
  const [x0, y0] = origin;
  const [dx, dy] = direction;
  if (Math.hypot(dx, dy) <= ZERO_TOL) {
    return null;
  }

  let tMin = Number.NEGATIVE_INFINITY;
  let tMax = Number.POSITIVE_INFINITY;

  if (Math.abs(dx) <= ZERO_TOL) {
    if (x0 < min - ZERO_TOL || x0 > max + ZERO_TOL) {
      return null;
    }
  } else {
    const t1 = (min - x0) / dx;
    const t2 = (max - x0) / dx;
    tMin = Math.max(tMin, Math.min(t1, t2));
    tMax = Math.min(tMax, Math.max(t1, t2));
  }

  if (Math.abs(dy) <= ZERO_TOL) {
    if (y0 < min - ZERO_TOL || y0 > max + ZERO_TOL) {
      return null;
    }
  } else {
    const t1 = (min - y0) / dy;
    const t2 = (max - y0) / dy;
    tMin = Math.max(tMin, Math.min(t1, t2));
    tMax = Math.min(tMax, Math.max(t1, t2));
  }

  if (tMax < tMin || !Number.isFinite(tMin) || !Number.isFinite(tMax)) {
    return null;
  }

  return [
    [x0 + tMin * dx, y0 + tMin * dy],
    [x0 + tMax * dx, y0 + tMax * dy],
  ];
}

function niceBound(raw: number): number {
  const candidates = [2.5, 3, 4, 5, 6, 8];
  for (const c of candidates) {
    if (raw <= c) {
      return c;
    }
  }
  return 8;
}

function ticksForBound(bound: number): number[] {
  if (bound === 2.5) return [-2, -1, 0, 1, 2];
  if (bound === 3) return [-3, -2, -1, 0, 1, 2, 3];
  if (bound === 4) return [-4, -2, 0, 2, 4];
  if (bound === 5) return [-5, -2.5, 0, 2.5, 5];
  if (bound === 6) return [-6, -3, 0, 3, 6];
  return [-8, -4, 0, 4, 8];
}

function formatTickValue(v: number): string {
  if (Math.abs(v) < 1e-12) return '0';
  return Number.isInteger(v) ? formatPt(v, 0) : formatPt(v, 1);
}

function formatCompactPt(value: number): string {
  if (Math.abs(value) < 1e-12) return '0';
  return Math.abs(value % 1) < 1e-9 ? formatPt(value, 0) : formatPt(value, 2);
}

function formatAdaptivePt(value: number): string {
  if (!Number.isFinite(value)) {
    return formatPt(value, 2);
  }
  const abs = Math.abs(value);
  if (abs < 1e-12) return '0,00';
  if (abs >= 0.05) return formatPt(value, 2);
  if (abs >= 0.001) return formatPt(value, 3);
  return formatPt(value, 4);
}

function formatComplexPairPt(real: number, imag: number): string {
  const hasReal = Math.abs(real) >= 0.005;
  const imagIsOne = Math.abs(imag - 1) < 0.005;
  const imagText = imagIsOne ? 'i' : `${formatPt(imag, 2)}i`;
  if (!hasReal) {
    return `± ${imagText}`;
  }
  return `${formatPt(real, 2)} ± ${imagText}`;
}

function clampCoord(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

function computeVectorLabelPosition(
  tipX: number,
  tipY: number,
  originX: number,
  originY: number,
  innerWidth: number,
  innerHeight: number,
  radialPx: number,
  tangentPx = 0,
): { x: number; y: number } {
  const dx = tipX - originX;
  const dy = tipY - originY;
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len;
  const uy = dy / len;
  const nx = -uy;
  const ny = ux;
  return {
    x: clampCoord(tipX + ux * radialPx + nx * tangentPx, 24, innerWidth - 24),
    y: clampCoord(tipY + uy * radialPx + ny * tangentPx, 16, innerHeight - 10),
  };
}

function getRegimePresentation(analysis: EigenAnalysis2x2): {
  tone: RegimeTone;
  tag: string;
  text: string;
  meta: string;
} {
  switch (analysis.regime) {
    case 'real-distintos': {
      const ev = analysis.eigenvalues;
      const l1 = ev.kind === 'real-distinct' ? formatAdaptivePt(ev.lambda1) : '';
      const l2 = ev.kind === 'real-distinct' ? formatAdaptivePt(ev.lambda2) : '';
      const orthoNote = analysis.isSymmetric
        ? ' Como A é simétrica (b = c), os dois autoespaços são ortogonais (90°).'
        : ' Os dois autoespaços formam uma base de ℝ² (não necessariamente ortogonal).';
      return {
        tone: 'ok',
        tag: 'Diagonalizável em ℝ · 2 autovalores reais distintos',
        text: `Existem duas retas invariantes reais (λ₁ = ${l1} e λ₂ = ${l2}) com mₐ = m_g = 1.${orthoNote}`,
        meta: `Δ = ${formatAdaptivePt(analysis.discriminant)} > 0 · m_g = 1, 1`,
      };
    }
    case 'escalar': {
      const ev = analysis.eigenvalues;
      const lam = ev.kind === 'real-repeated' ? formatAdaptivePt(ev.lambda) : '0,00';
      return {
        tone: 'info',
        tag: 'Matriz escalar λI₂ · Autovalor repetido com m_g = 2',
        text: `Autovalor repetido λ = ${lam} com mₐ = m_g = 2: toda direção em ℝ² é invariante (Ax = λx para qualquer ângulo θ), logo A já é diagonal.`,
        meta: `Δ = 0 · mₐ = 2 · m_g = 2`,
      };
    }
    case 'defeituoso': {
      const ev = analysis.eigenvalues;
      const lam = ev.kind === 'real-repeated' ? formatAdaptivePt(ev.lambda) : '0,00';
      return {
        tone: 'warn',
        tag: 'Matriz defeituosa · m_g = 1 < mₐ = 2',
        text: `Autovalor repetido λ = ${lam}, mas o autoespaço tem dimensão 1 (apenas uma reta invariante real). Faltam autovetores para formar uma base de ℝ² — não é diagonalizável.`,
        meta: `Δ = 0 · mₐ = 2 · m_g = 1`,
      };
    }
    case 'complexos': {
      const ev = analysis.eigenvalues;
      const pairText =
        ev.kind === 'complex-conjugate' ? formatComplexPairPt(ev.real, ev.imag) : 'α ± βi';
      return {
        tone: 'danger',
        tag: 'Autovalores complexos conjugados · Sem direções invariantes reais',
        text: `Com Δ < 0, as raízes λ = ${pairText} pertencem a ℂ \\ ℝ. A ação em ℝ² combina rotação e escala: nenhum vetor não nulo real fica alinhado à sua imagem Ax.`,
        meta: `Δ = ${formatAdaptivePt(analysis.discriminant)} < 0 · λ ∈ ℂ \\ ℝ`,
      };
    }
  }
}

interface LegendSwatchProps {
  color: string;
  dash?: string;
  shape?: 'line' | 'arrow' | 'open-arrow' | 'circle';
  label: string;
}

function LegendSwatch({
  color,
  dash = '',
  shape = 'line',
  label,
}: LegendSwatchProps): JSX.Element {
  return (
    <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
      <svg width={18} height={11} viewBox="0 0 18 11" aria-hidden="true">
        {shape === 'arrow' ? (
          <>
            <line
              x1={1}
              y1={5.5}
              x2={12.5}
              y2={5.5}
              stroke={color}
              strokeWidth={2.4}
              strokeDasharray={dash || undefined}
            />
            <polygon points="11.5,2 17,5.5 11.5,9" fill={color} />
          </>
        ) : shape === 'open-arrow' ? (
          <>
            <line
              x1={1}
              y1={5.5}
              x2={15.5}
              y2={5.5}
              stroke={color}
              strokeWidth={1.8}
              strokeDasharray={dash || undefined}
            />
            <path
              d="M 11 2 L 16.2 5.5 L 11 9"
              fill="none"
              stroke={color}
              strokeWidth={1.7}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </>
        ) : shape === 'circle' ? (
          <circle
            cx={9}
            cy={5.5}
            r={4.2}
            fill="none"
            stroke={color}
            strokeWidth={1.5}
            strokeDasharray={dash || undefined}
          />
        ) : (
          <line
            x1={1}
            y1={5.5}
            x2={17}
            y2={5.5}
            stroke={color}
            strokeWidth={2}
            strokeDasharray={dash || undefined}
          />
        )}
      </svg>
      <span>{label}</span>
    </span>
  );
}

// Dimensões com área interna estritamente quadrada (408 × 408) para preservar círculo unitário e ângulos (<= 520px)
const PLOT_WIDTH = 480;
const PLOT_HEIGHT = 472;
const PLOT_MARGIN = { top: 20, right: 24, bottom: 44, left: 48 } as const;

function EigenExplorer2dLab(props: EigenExplorer2dProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialState(props), [props]);
  const [state, setState, resetState] = useSyncedProps<EigenExplorerState>(initialState);

  const uid = useId().replace(/:/g, '');
  const clipId = `eig2d-clip-${uid}`;
  const arrowXId = `eig2d-arrow-x-${uid}`;
  const arrowAxId = `eig2d-arrow-ax-${uid}`;
  const arrowAxAlignedId = `eig2d-arrow-ax-ok-${uid}`;

  const analysis = useMemo(() => analyzeEigen2x2(state), [state]);
  const probe = useMemo(
    () => analyzeProbeVector(state, state.probeAngleDeg, analysis),
    [state, analysis],
  );
  const activePresetId = useMemo(() => findMatchingPreset(state), [state]);
  const isDefaultState = useMemo(() => stateEqual(state, initialState), [state, initialState]);
  const regimeView = useMemo(() => getRegimePresentation(analysis), [analysis]);

  const updateEntry = (key: keyof Matrix2x2Params) => (value: number) => {
    setState((prev) => ({ ...prev, [key]: value }));
  };

  const updateProbeAngle = (value: number) => {
    setState((prev) => ({ ...prev, probeAngleDeg: value }));
  };

  const handleSelectPreset = (presetId: string) => {
    const parsed = eigenPresetSchema.safeParse(presetId);
    if (parsed.success) {
      const matrix = getPresetMatrix(parsed.data);
      setState((prev) => ({ ...prev, ...matrix }));
    }
  };

  // Limite do plano baseado no maior valor singular (raio máximo de A(S¹)) e no círculo unitário
  const bound = useMemo(() => {
    const { a, b, c, d } = state;
    const frobSq = a * a + b * b + c * c + d * d;
    const det = a * d - b * c;
    const sDisc = Math.sqrt(Math.max(0, frobSq * frobSq - 4 * det * det));
    const maxRadius = Math.sqrt(Math.max(0, (frobSq + sDisc) / 2));
    return niceBound(Math.max(1.8, maxRadius, probe.axNorm) * 1.16 + 0.15);
  }, [state, probe.axNorm]);

  const ticks = useMemo(() => ticksForBound(bound), [bound]);

  const integerGridLines = useMemo(() => {
    const vals: number[] = [];
    const maxInt = Math.floor(bound);
    for (let k = -maxInt; k <= maxInt; k += 1) {
      vals.push(k);
    }
    return vals;
  }, [bound]);

  const unitCircleImagePts = useMemo(() => sampleUnitCircleImage(state, 96), [state]);

  // Limites dos sliders de A: [-3, 3] por padrão, ampliados para [-4, 4] se props trouxerem valor maior
  const sliderMin = Math.min(-3, Math.floor(Math.min(state.a, state.b, state.c, state.d)));
  const sliderMax = Math.max(3, Math.ceil(Math.max(state.a, state.b, state.c, state.d)));

  // Formatação dos KPIs
  const eigenKpi = useMemo(() => {
    const ev = analysis.eigenvalues;
    if (ev.kind === 'real-distinct') {
      return {
        value: `${formatAdaptivePt(ev.lambda1)} ; ${formatAdaptivePt(ev.lambda2)}`,
        sublabel: `tr = ${formatCompactPt(analysis.trace)} · det = ${formatCompactPt(analysis.det)}`,
        tone: 'ok' as const,
      };
    }
    if (ev.kind === 'real-repeated') {
      const mg = analysis.regime === 'escalar' ? 2 : 1;
      return {
        value: `${formatAdaptivePt(ev.lambda)} (duplo)`,
        sublabel: `mₐ = 2 · m_g = ${mg} · tr = ${formatCompactPt(analysis.trace)}`,
        tone: analysis.regime === 'escalar' ? ('info' as const) : ('warn' as const),
      };
    }
    return {
      value: formatComplexPairPt(ev.real, ev.imag),
      sublabel: `|λ| = ${formatPt(ev.modulus, 2)} · det = ${formatCompactPt(analysis.det)}`,
      tone: 'danger' as const,
    };
  }, [analysis]);

  const discTone =
    analysis.regime === 'real-distintos'
      ? 'ok'
      : analysis.regime === 'escalar'
        ? 'info'
        : analysis.regime === 'defeituoso'
          ? 'warn'
          : 'danger';

  const discSublabel =
    analysis.regime === 'real-distintos'
      ? 'Δ > 0 (2 raízes reais)'
      : analysis.regime === 'complexos'
        ? 'Δ < 0 (par complexo em ℂ)'
        : 'Δ = 0 (raiz real dupla)';

  const angleKpiValue =
    probe.angleBetweenDeg !== null ? `${formatPt(probe.angleBetweenDeg, 1)}°` : '—';
  const angleKpiSublabel = probe.isAligned
    ? 'Alinhado! Ax ≈ λx'
    : probe.angleBetweenDeg === null
      ? 'Ax = 0 (vetor no núcleo)'
      : `|x × Ax| = ${formatPt(probe.absCross, 2)}`;

  const rayleighSublabel = probe.isAligned
    ? `λ estimado ≈ ${formatAdaptivePt(probe.rayleigh)}`
    : `‖Ax‖ = ${formatPt(probe.axNorm, 2)}`;

  const matrixSubtitle = `A = [[${formatCompactPt(state.a)}; ${formatCompactPt(state.b)}], [${formatCompactPt(state.c)}; ${formatCompactPt(state.d)}]] · x(${formatPt(state.probeAngleDeg, 0)}°) = (${formatPt(probe.x[0], 2)}; ${formatPt(probe.x[1], 2)})ᵀ`;

  return (
    <LabShell
      ariaLabel="Laboratório interativo de autovalores, autovetores e retas invariantes em ℝ²"
      title="Explorador Espectral em ℝ²: Autovalores e Retas Invariantes"
      subtitle="Gire o vetor unitário x(θ) ao redor do círculo unitário e observe quando a imagem Ax(θ) se alinha com x(θ), revelando os autoespaços reais e o quociente de Rayleigh xᵀAx."
      presets={EIGEN_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          Dica experimental: na matriz <strong>Simétrica</strong>, gire θ até <strong>45°</strong>{' '}
          (λ₁ = 3) e <strong>135°</strong> (λ₂ = 1) para ver o alinhamento em direções ortogonais;
          depois ative <strong>Rotação pura (ℂ)</strong> e verifique que Ax permanece sempre a 90°
          de x, e compare com o <strong>Cisalhamento defeituoso</strong>, onde apenas o eixo
          horizontal (0° / 180°) é invariante.
        </>
      }
    >
      <RegimeBanner tone={regimeView.tone} tag={regimeView.tag} meta={regimeView.meta}>
        {regimeView.text}
      </RegimeBanner>

      <KpiStrip ariaLabel="Indicadores espectrais e do vetor-teste" columns={4}>
        <KpiCard
          label="Autovalores λ₁, λ₂"
          value={eigenKpi.value}
          sublabel={eigenKpi.sublabel}
          tone={eigenKpi.tone}
        />
        <KpiCard
          label="Discriminante Δ"
          value={formatAdaptivePt(analysis.discriminant)}
          sublabel={discSublabel}
          tone={discTone}
        />
        <KpiCard
          label="Ângulo ∠(x, Ax)"
          value={angleKpiValue}
          sublabel={angleKpiSublabel}
          tone={probe.isAligned ? 'ok' : 'neutral'}
        />
        <KpiCard
          label="Rayleigh xᵀAx"
          value={formatAdaptivePt(probe.rayleigh)}
          sublabel={rayleighSublabel}
          tone={probe.isAligned ? 'ok' : 'accent'}
        />
      </KpiStrip>

      <VizPanel
        title="Vetor-Teste x(θ), Imagem Ax(θ) e Retas Invariantes Reais"
        subtitle={matrixSubtitle}
        legend={
          <>
            <LegendSwatch color={CHART_COLORS[0]} shape="arrow" label="x(θ) unitário" />
            <LegendSwatch color={CHART_COLORS[1]} shape="open-arrow" label="Imagem Ax(θ)" />
            <LegendSwatch
              color={CHART_COLORS[2]}
              dash={CHART_DASH_PATTERNS[1]}
              shape="line"
              label="Autoespaço real"
            />
            <LegendSwatch
              color={SVG_TOKENS.muted}
              dash="4 3"
              shape="circle"
              label="Círculo unitário S¹"
            />
          </>
        }
        caption={
          probe.isAligned
            ? `Alinhado! Ax ≈ λx com |x × Ax| = ${formatPt(probe.absCross, 3)} < 0,04 e quociente de Rayleigh xᵀAx = ${formatAdaptivePt(probe.rayleigh)}${probe.angleBetweenDeg !== null && probe.angleBetweenDeg > 90 ? ' (sentido oposto: λ < 0).' : '.'}`
            : analysis.regime === 'complexos'
              ? 'Nenhuma direção real é preservada: ao girar θ de 0° a 360°, o vetor Ax(θ) nunca fica colinear a x(θ).'
              : 'Gire o ângulo θ até aproximar x(θ) de uma reta tracejada verde-menta: quando |x × Ax| < 0,04, Ax torna-se colinear a x e xᵀAx converge para o autovalor λ.'
        }
      >
        <div style={{ maxWidth: '500px', margin: '0 auto' }}>
          <SvgPlotFrame
            ariaLabel={`Plano cartesiano com o círculo unitário, o vetor-teste x(${formatPt(state.probeAngleDeg, 0)}°), sua imagem Ax e ${analysis.eigendirections.length} reta(s) invariante(s) real(is). ${probe.isAligned ? `Alinhado: Ax aproximadamente igual a ${formatAdaptivePt(probe.rayleigh)} vezes x.` : ''}`}
            width={PLOT_WIDTH}
            height={PLOT_HEIGHT}
            margin={PLOT_MARGIN}
            xDomain={[-bound, bound]}
            yDomain={[-bound, bound]}
            xTicks={ticks}
            yTicks={ticks}
            formatXTick={formatTickValue}
            formatYTick={formatTickValue}
            xLabel="eixo x"
            yLabel="eixo y"
            showGrid={false}
            showZeroLines={true}
          >
            {({ innerWidth, innerHeight, xScale, yScale }) => {
              const ox = xScale(0);
              const oy = yScale(0);

              const xTipX = xScale(probe.x[0]);
              const xTipY = yScale(probe.x[1]);
              const axTipX = xScale(probe.ax[0]);
              const axTipY = yScale(probe.ax[1]);

              const unitRadiusPx = Math.abs(xScale(1) - ox);
              const axColor = probe.isAligned ? SVG_TOKENS.ok : CHART_COLORS[1];
              const axMarkerRef = probe.isAligned
                ? `url(#${arrowAxAlignedId})`
                : `url(#${arrowAxId})`;

              // Trajetória sutil da imagem do círculo unitário A(S¹)
              const imageOrbitPath =
                unitCircleImagePts.length > 0 &&
                unitCircleImagePts.some(([px, py]) => Math.hypot(px, py) > ZERO_TOL)
                  ? unitCircleImagePts
                      .map(
                        ([px, py], idx) =>
                          `${idx === 0 ? 'M' : 'L'} ${xScale(px).toFixed(2)} ${yScale(py).toFixed(2)}`,
                      )
                      .join(' ') + ' Z'
                  : null;

              // Segmentos das retas invariantes reais recortados à janela [-bound, bound]²
              const eigenLineSegments = analysis.eigendirections.map((dir, idx) => ({
                dir,
                idx,
                segment: clipParametricLineToBox([0, 0], dir.vector, -bound, bound),
              }));

              // Arco do ângulo entre x(θ) e Ax(θ) quando não colineares
              let deflectionArcPath: string | null = null;
              if (
                probe.axNorm > 0.12 &&
                probe.signedAngleBetweenDeg !== null &&
                Math.abs(probe.signedAngleBetweenDeg) > 2.5 &&
                Math.abs(probe.signedAngleBetweenDeg) < 177.5
              ) {
                const r = Math.min(34, Math.max(18, unitRadiusPx * 0.42));
                const vx = xTipX - ox;
                const vy = xTipY - oy;
                const vLen = Math.hypot(vx, vy) || 1;
                const wx = axTipX - ox;
                const wy = axTipY - oy;
                const wLen = Math.hypot(wx, wy) || 1;

                const sx = ox + (vx / vLen) * r;
                const sy = oy + (vy / vLen) * r;
                const ex = ox + (wx / wLen) * r;
                const ey = oy + (wy / wLen) * r;

                // Em coordenadas SVG (eixo y invertido): rotação matemática anti-horária (+) = sweep 0
                const sweepFlag = probe.signedAngleBetweenDeg > 0 ? 0 : 1;
                deflectionArcPath = `M ${sx.toFixed(2)} ${sy.toFixed(2)} A ${r.toFixed(2)} ${r.toFixed(2)} 0 0 ${sweepFlag} ${ex.toFixed(2)} ${ey.toFixed(2)}`;
              }

              // Posicionamento anti-colisão dos rótulos x e Ax
              const tipsClose = Math.hypot(xTipX - axTipX, xTipY - axTipY) < 34;
              const xLabelPos = computeVectorLabelPosition(
                xTipX,
                xTipY,
                ox,
                oy,
                innerWidth,
                innerHeight,
                16,
                tipsClose ? -15 : 0,
              );
              const axLabelPos = computeVectorLabelPosition(
                axTipX,
                axTipY,
                ox,
                oy,
                innerWidth,
                innerHeight,
                18,
                tipsClose ? 15 : 0,
              );

              // Desenhar o vetor mais longo primeiro garante que ambos permaneçam visíveis quando colineares
              const axIsLonger = probe.axNorm >= 1;

              const renderProbeVector = (
                <g key="vec-x">
                  <line
                    x1={ox}
                    y1={oy}
                    x2={xTipX}
                    y2={xTipY}
                    stroke={CHART_COLORS[0]}
                    strokeWidth={3}
                    markerEnd={`url(#${arrowXId})`}
                  />
                  <circle
                    cx={xTipX}
                    cy={xTipY}
                    r={3.2}
                    fill={CHART_COLORS[0]}
                    stroke={SVG_TOKENS.paper}
                    strokeWidth={1.2}
                  />
                </g>
              );

              const renderImageVector = (
                <g key="vec-ax">
                  {probe.axNorm > ZERO_TOL ? (
                    <>
                      {probe.isAligned && (
                        <line
                          x1={ox}
                          y1={oy}
                          x2={axTipX}
                          y2={axTipY}
                          stroke={SVG_TOKENS.ok}
                          strokeWidth={7}
                          strokeLinecap="round"
                          strokeOpacity={0.26}
                        />
                      )}
                      <line
                        x1={ox}
                        y1={oy}
                        x2={axTipX}
                        y2={axTipY}
                        stroke={axColor}
                        strokeWidth={2.2}
                        markerEnd={axMarkerRef}
                      />
                    </>
                  ) : (
                    <circle
                      cx={ox}
                      cy={oy}
                      r={6.5}
                      fill={axColor}
                      fillOpacity={0.28}
                      stroke={axColor}
                      strokeWidth={1.8}
                    />
                  )}
                </g>
              );

              return (
                <>
                  <defs>
                    <clipPath id={clipId}>
                      <rect x={0} y={0} width={innerWidth} height={innerHeight} />
                    </clipPath>

                    {/* Seta cheia para o vetor-teste x(θ) */}
                    <marker
                      id={arrowXId}
                      viewBox="0 0 10 10"
                      refX={8.5}
                      refY={5}
                      markerWidth={6.5}
                      markerHeight={6.5}
                      orient="auto"
                    >
                      <path d="M 0 1.4 L 9.2 5 L 0 8.6 z" fill={CHART_COLORS[0]} />
                    </marker>

                    {/* Seta aberta (chevron) distinta para Ax(θ) — codificação redundante */}
                    <marker
                      id={arrowAxId}
                      viewBox="0 0 12 12"
                      refX={9.5}
                      refY={6}
                      markerWidth={8}
                      markerHeight={8}
                      orient="auto"
                    >
                      <path
                        d="M 1.5 1.8 L 10 6 L 1.5 10.2"
                        fill="none"
                        stroke={CHART_COLORS[1]}
                        strokeWidth={2.1}
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </marker>

                    {/* Seta aberta destacada em --ok quando Ax ≈ λx */}
                    <marker
                      id={arrowAxAlignedId}
                      viewBox="0 0 12 12"
                      refX={9.5}
                      refY={6}
                      markerWidth={8.5}
                      markerHeight={8.5}
                      orient="auto"
                    >
                      <path
                        d="M 1.5 1.8 L 10 6 L 1.5 10.2"
                        fill="none"
                        stroke={SVG_TOKENS.ok}
                        strokeWidth={2.3}
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </marker>
                  </defs>

                  <g clipPath={`url(#${clipId})`}>
                    {/* 1. Grade cartesiana sutil em --line */}
                    <g aria-hidden="true">
                      {integerGridLines.map((k) => {
                        if (k === 0) return null;
                        const px = xScale(k);
                        const py = yScale(k);
                        return (
                          <g key={`grid-${k}`}>
                            <line
                              x1={px}
                              x2={px}
                              y1={0}
                              y2={innerHeight}
                              stroke={SVG_TOKENS.line}
                              strokeWidth={1}
                              strokeDasharray="3 3"
                            />
                            <line
                              x1={0}
                              x2={innerWidth}
                              y1={py}
                              y2={py}
                              stroke={SVG_TOKENS.line}
                              strokeWidth={1}
                              strokeDasharray="3 3"
                            />
                          </g>
                        );
                      })}
                    </g>

                    {/* 2. Destaque sutil do plano inteiro quando A = λI₂ */}
                    {analysis.isFullPlaneEigenspace && (
                      <circle
                        cx={ox}
                        cy={oy}
                        r={Math.max(12, unitRadiusPx * Math.max(1, Math.abs(probe.rayleigh)))}
                        fill={CHART_COLORS[2]}
                        fillOpacity={0.07}
                        stroke={CHART_COLORS[2]}
                        strokeWidth={1.3}
                        strokeDasharray="6 4"
                        strokeOpacity={0.55}
                      />
                    )}

                    {/* 3. Órbita sutil A(S¹) pontilhada para contexto geométrico */}
                    {imageOrbitPath && (
                      <path
                        d={imageOrbitPath}
                        fill="none"
                        stroke={CHART_COLORS[5]}
                        strokeWidth={1.2}
                        strokeDasharray="2 3"
                        strokeOpacity={0.42}
                      />
                    )}

                    {/* 4. Círculo unitário S¹ (tracejado sutil em --line / --muted) */}
                    <circle
                      cx={ox}
                      cy={oy}
                      r={unitRadiusPx}
                      fill="none"
                      stroke={SVG_TOKENS.muted}
                      strokeWidth={1.35}
                      strokeDasharray="5 4"
                      strokeOpacity={0.72}
                    />

                    {/* 5. Retas invariantes reais (autoespaços, tracejadas em --chart-3) */}
                    {eigenLineSegments.map(({ idx, segment }) => {
                      if (!segment) return null;
                      const isActiveEigen = probe.isAligned && probe.matchedEigenIndex === idx;
                      const dash = idx === 0 ? '8 4' : '3 3';
                      return (
                        <g key={`eig-line-${idx}`}>
                          {isActiveEigen && (
                            <line
                              x1={xScale(segment[0][0])}
                              y1={yScale(segment[0][1])}
                              x2={xScale(segment[1][0])}
                              y2={yScale(segment[1][1])}
                              stroke={SVG_TOKENS.ok}
                              strokeWidth={6}
                              strokeOpacity={0.2}
                            />
                          )}
                          <line
                            x1={xScale(segment[0][0])}
                            y1={yScale(segment[0][1])}
                            x2={xScale(segment[1][0])}
                            y2={yScale(segment[1][1])}
                            stroke={isActiveEigen ? SVG_TOKENS.ok : CHART_COLORS[2]}
                            strokeWidth={isActiveEigen ? 2.4 : 1.85}
                            strokeDasharray={dash}
                            strokeOpacity={isActiveEigen ? 0.96 : 0.84}
                          />
                        </g>
                      );
                    })}

                    {/* 6. Arco de deflexão entre x(θ) e Ax(θ) */}
                    {deflectionArcPath && (
                      <path
                        d={deflectionArcPath}
                        fill="none"
                        stroke={SVG_TOKENS.muted}
                        strokeWidth={1.5}
                        strokeDasharray="3 2"
                        strokeOpacity={0.85}
                      />
                    )}

                    {/* 7. Vetores x(θ) e Ax(θ) ordenados por comprimento para legibilidade no alinhamento */}
                    {axIsLonger ? (
                      <>
                        {renderImageVector}
                        {renderProbeVector}
                      </>
                    ) : (
                      <>
                        {renderProbeVector}
                        {renderImageVector}
                      </>
                    )}

                    {/* Origem (0; 0) */}
                    <circle
                      cx={ox}
                      cy={oy}
                      r={3.5}
                      fill={SVG_TOKENS.ink}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={1.5}
                    />
                  </g>

                  {/* Rótulos diretos das retas invariantes (fontSize >= 11) */}
                  {eigenLineSegments.map(({ dir, idx, segment }) => {
                    if (!segment) return null;
                    const endPt = segment[1];
                    const lx = clampCoord(
                      xScale(endPt[0]) + (endPt[0] >= 0 ? -42 : 42),
                      44,
                      innerWidth - 44,
                    );
                    const ly = clampCoord(
                      yScale(endPt[1]) + (endPt[1] >= 0 ? 18 : -12),
                      18,
                      innerHeight - 10,
                    );
                    const isActiveEigen = probe.isAligned && probe.matchedEigenIndex === idx;
                    return (
                      <text
                        key={`eig-lbl-${idx}`}
                        x={lx}
                        y={ly}
                        textAnchor="middle"
                        fill={isActiveEigen ? SVG_TOKENS.ok : CHART_COLORS[2]}
                        fontSize={11.5}
                        fontWeight={700}
                        fontFamily={SVG_TOKENS.fontSans}
                        paintOrder="stroke"
                        stroke={SVG_TOKENS.paper}
                        strokeWidth={3.6}
                      >
                        {`${dir.label} (λ=${formatCompactPt(dir.lambda)})`}
                      </text>
                    );
                  })}

                  {/* Rótulos diretos de x(θ) e Ax(θ) */}
                  <text
                    x={xLabelPos.x}
                    y={xLabelPos.y}
                    textAnchor="middle"
                    fill={CHART_COLORS[0]}
                    fontSize={12}
                    fontWeight={700}
                    fontFamily={SVG_TOKENS.fontSans}
                    paintOrder="stroke"
                    stroke={SVG_TOKENS.paper}
                    strokeWidth={3.8}
                  >
                    x
                  </text>

                  <text
                    x={probe.axNorm > ZERO_TOL ? axLabelPos.x : clampCoord(ox + 26, 24, innerWidth - 24)}
                    y={probe.axNorm > ZERO_TOL ? axLabelPos.y : clampCoord(oy - 14, 16, innerHeight - 10)}
                    textAnchor="middle"
                    fill={axColor}
                    fontSize={12}
                    fontWeight={700}
                    fontFamily={SVG_TOKENS.fontSans}
                    paintOrder="stroke"
                    stroke={SVG_TOKENS.paper}
                    strokeWidth={3.8}
                  >
                    {probe.axNorm > ZERO_TOL ? 'Ax' : 'Ax = 0'}
                  </text>

                  {/* Selo de destaque visual quando |x × Ax| < 0,04 (alinhamento com autoespaço real) */}
                  {probe.isAligned && (
                    <g transform="translate(8, 8)" role="status">
                      <rect
                        x={0}
                        y={0}
                        width={226}
                        height={38}
                        rx={6}
                        fill={SVG_TOKENS.okSoft}
                        stroke={SVG_TOKENS.ok}
                        strokeWidth={1.4}
                      />
                      <text
                        x={10}
                        y={16}
                        fill={SVG_TOKENS.ok}
                        fontSize={11.5}
                        fontWeight={700}
                        fontFamily={SVG_TOKENS.fontSans}
                      >
                        ✓ Alinhado! Ax ≈ λx
                      </text>
                      <text
                        x={10}
                        y={31}
                        fill={SVG_TOKENS.ink}
                        fontSize={11}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {`xᵀAx = ${formatAdaptivePt(probe.rayleigh)} · |x×Ax| = ${formatPt(probe.absCross, 3)}`}
                      </text>
                    </g>
                  )}

                  {/* Indicação direta quando não há retas invariantes reais (autovalores complexos) */}
                  {analysis.regime === 'complexos' && (
                    <g transform="translate(8, 8)">
                      <rect
                        x={0}
                        y={0}
                        width={204}
                        height={26}
                        rx={6}
                        fill={SVG_TOKENS.dangerSoft}
                        stroke={SVG_TOKENS.danger}
                        strokeWidth={1.2}
                      />
                      <text
                        x={10}
                        y={17}
                        fill={SVG_TOKENS.danger}
                        fontSize={11}
                        fontWeight={700}
                        fontFamily={SVG_TOKENS.fontSans}
                      >
                        Sem direções invariantes em ℝ²
                      </text>
                    </g>
                  )}
                </>
              );
            }}
          </SvgPlotFrame>
        </div>
      </VizPanel>

      {/* Controle principal do vetor-teste unitário x(θ) */}
      <ParamSlider
        label="θ (ângulo do vetor-teste)"
        value={state.probeAngleDeg}
        min={0}
        max={360}
        step={1}
        unit="°"
        decimals={0}
        showBounds={true}
        hint="Gire x(θ) = (cos θ; sen θ)ᵀ no círculo unitário para localizar direções onde Ax(θ) se alinha a x(θ)."
        onChange={updateProbeAngle}
      />

      {/* 4 controles em grade 2×2 espelhando A = [[a, b], [c, d]] */}
      <ControlsGrid cols={2}>
        <ParamSlider
          label="a = A₁₁ (1.ª linha, 1.ª col.)"
          value={state.a}
          min={sliderMin}
          max={sliderMax}
          step={0.1}
          decimals={1}
          onChange={updateEntry('a')}
        />
        <ParamSlider
          label="b = A₁₂ (1.ª linha, 2.ª col.)"
          value={state.b}
          min={sliderMin}
          max={sliderMax}
          step={0.1}
          decimals={1}
          onChange={updateEntry('b')}
        />
        <ParamSlider
          label="c = A₂₁ (2.ª linha, 1.ª col.)"
          value={state.c}
          min={sliderMin}
          max={sliderMax}
          step={0.1}
          decimals={1}
          onChange={updateEntry('c')}
        />
        <ParamSlider
          label="d = A₂₂ (2.ª linha, 2.ª col.)"
          value={state.d}
          min={sliderMin}
          max={sliderMax}
          step={0.1}
          decimals={1}
          onChange={updateEntry('d')}
        />
      </ControlsGrid>
    </LabShell>
  );
}

export const eigenExplorer2dWidget: WidgetDefinition<EigenExplorer2dProps> = {
  id: 'eigen-explorer-2d',
  bookSlug: 'algebra-linear',
  kind: 'interactive_lab',
  title: 'Explorador de Autovalores e Autovetores em ℝ²',
  propsSchema: eigenExplorer2dPropsSchema,
  defaultProps: DEFAULT_EIGEN_EXPLORER_PROPS,
  Component: EigenExplorer2dLab,
};
