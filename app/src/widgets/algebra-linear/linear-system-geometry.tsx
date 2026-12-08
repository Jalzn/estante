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
  formatSignedPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const LINEAR_SYSTEM_PRESET_IDS = [
  'unico',
  'quase-paralelo',
  'singular-infinito',
  'impossivel',
] as const;

export type LinearSystemPresetId = (typeof LINEAR_SYSTEM_PRESET_IDS)[number];

export const linearSystemPresetSchema = z.enum(LINEAR_SYSTEM_PRESET_IDS);

export const linearSystemGeometryPropsSchema = z
  .object({
    a11: z.number().finite().min(-10).max(10).optional(),
    a12: z.number().finite().min(-10).max(10).optional(),
    a21: z.number().finite().min(-10).max(10).optional(),
    a22: z.number().finite().min(-10).max(10).optional(),
    b1: z.number().finite().min(-10).max(10).optional(),
    b2: z.number().finite().min(-10).max(10).optional(),
    preset: linearSystemPresetSchema.optional(),
  })
  .strict();

export type LinearSystemGeometryProps = z.infer<typeof linearSystemGeometryPropsSchema>;

export interface LinearSystemParams {
  a11: number;
  a12: number;
  a21: number;
  a22: number;
  b1: number;
  b2: number;
}

export interface LinearSystemPresetDefinition extends LabPresetItem {
  id: LinearSystemPresetId;
  params: LinearSystemParams;
}

export const LINEAR_SYSTEM_PRESETS: readonly LinearSystemPresetDefinition[] = [
  {
    id: 'unico',
    label: 'Sistema bem condicionado',
    title: 'Retas perpendiculares com solução única (2; 1) e det(A) = 5',
    params: { a11: 2, a12: -1, a21: 1, a22: 2, b1: 3, b2: 4 },
  },
  {
    id: 'quase-paralelo',
    label: 'Retas quase paralelas',
    title: 'Ângulo agudo (~1,1°): pequenas variações deslocam fortemente a solução',
    params: { a11: 2, a12: 1, a21: 2, a22: 1.05, b1: 3, b2: 3.05 },
  },
  {
    id: 'singular-infinito',
    label: 'Infinitas soluções',
    title: 'Retas coincidentes e vetor b contido no span das colunas',
    params: { a11: 2, a12: -1, a21: 4, a22: -2, b1: 3, b2: 6 },
  },
  {
    id: 'impossivel',
    label: 'Sistema impossível',
    title: 'Retas paralelas distintas e vetor b fora do span das colunas',
    params: { a11: 2, a12: -1, a21: 4, a22: -2, b1: 3, b2: 2 },
  },
] as const;

export const DEFAULT_LINEAR_SYSTEM_PROPS: LinearSystemGeometryProps = {
  a11: 2,
  a12: -1,
  a21: 1,
  a22: 2,
  b1: 3,
  b2: 4,
  preset: 'unico',
};

export type LinearSystemRegime = LinearSystemPresetId;

export interface LinearSystemAnalysis {
  det: number;
  rank: 0 | 1 | 2;
  /** Pivôs diagonais [p₁, p₂] obtidos por eliminação de Gauss com pivoteamento parcial. */
  pivots: [number | null, number | null];
  /** Indica se houve permutação de linhas L₁ ↔ L₂ no pivoteamento parcial. */
  rowSwapped: boolean;
  /** Multiplicador ℓ₂₁ usado na eliminação quando a 1.ª coluna tem pivô. */
  multiplier: number | null;
  /** Valores singulares exatos (σ₁ ≥ σ₂ ≥ 0) de A. */
  singularValues: [number, number];
  /** Número de condição espectral κ₂(A) = σ₁ / σ₂ (Infinity se singular). */
  conditionNumber: number;
  /** Menor ângulo agudo (em graus) entre as duas linhas (ou null se alguma linha for nula). */
  rowAngleDeg: number | null;
  /** Menor ângulo agudo (em graus) entre as duas colunas (ou null se alguma coluna for nula). */
  colAngleDeg: number | null;
  /** Classificação qualitativa do sistema 2×2. */
  regime: LinearSystemRegime;
  /** Solução única [x₁, x₂] quando rank = 2; caso contrário, null. */
  solution: [number, number] | null;
  /** Resíduo ‖Ax − b‖₂ da solução (ou distância mínima de b a C(A) no caso impossível). */
  residualNorm: number;
  /** Projeção ortogonal de b sobre C(A) no caso singular de posto 1 (para visualização). */
  colSpaceProjection: [number, number] | null;
  /** Direção unitária do espaço coluna C(A) quando rank = 1. */
  colSpaceDirection: [number, number] | null;
}

const ZERO_TOL = 1e-10;
const SINGULAR_RATIO_TOL = 1e-9;
const NEAR_SINGULAR_SIN_TOL = 0.175; // ~10 graus
const NEAR_SINGULAR_COND_TOL = 20;

export function getPresetParams(id: LinearSystemPresetId): LinearSystemParams {
  const found = LINEAR_SYSTEM_PRESETS.find((item) => item.id === id);
  return found ? { ...found.params } : { ...LINEAR_SYSTEM_PRESETS[0].params };
}

export function resolveInitialParams(props: LinearSystemGeometryProps): LinearSystemParams {
  const base = getPresetParams(props.preset ?? 'unico');
  return {
    a11: props.a11 ?? base.a11,
    a12: props.a12 ?? base.a12,
    a21: props.a21 ?? base.a21,
    a22: props.a22 ?? base.a22,
    b1: props.b1 ?? base.b1,
    b2: props.b2 ?? base.b2,
  };
}

export function paramsEqual(a: LinearSystemParams, b: LinearSystemParams, tol = 1e-9): boolean {
  return (
    Math.abs(a.a11 - b.a11) <= tol &&
    Math.abs(a.a12 - b.a12) <= tol &&
    Math.abs(a.a21 - b.a21) <= tol &&
    Math.abs(a.a22 - b.a22) <= tol &&
    Math.abs(a.b1 - b.b1) <= tol &&
    Math.abs(a.b2 - b.b2) <= tol
  );
}

export function findMatchingPreset(params: LinearSystemParams): LinearSystemPresetId | null {
  for (const preset of LINEAR_SYSTEM_PRESETS) {
    if (paramsEqual(params, preset.params)) {
      return preset.id;
    }
  }
  return null;
}

/**
 * Resolve o sistema linear 2×2 Ax = b via eliminação de Gauss com pivoteamento parcial,
 * calcula os pivôs, valores singulares exatos, número de condição κ₂(A), ângulos entre
 * linhas/colunas, resíduo ‖Ax − b‖₂ e classifica o regime qualitativo.
 */
export function analyzeLinearSystem2x2(params: LinearSystemParams): LinearSystemAnalysis {
  const { a11, a12, a21, a22, b1, b2 } = params;

  const det = a11 * a22 - a12 * a21;
  const frobSq = a11 * a11 + a12 * a12 + a21 * a21 + a22 * a22;
  const frob = Math.sqrt(frobSq);
  const bNorm = Math.hypot(b1, b2);

  // Valores singulares exatos de uma matriz 2×2 via autovalores de AᵀA
  const disc = Math.sqrt(Math.max(0, frobSq * frobSq - 4 * det * det));
  const sigma1 = Math.sqrt(Math.max(0, (frobSq + disc) / 2));
  const sigma2 = sigma1 > ZERO_TOL ? Math.abs(det) / sigma1 : 0;

  // Ângulo agudo entre linhas e entre colunas via atan2 (estável perto de 0° e 90°)
  const r1Norm = Math.hypot(a11, a12);
  const r2Norm = Math.hypot(a21, a22);
  const c1Norm = Math.hypot(a11, a21);
  const c2Norm = Math.hypot(a12, a22);

  const rowDot = a11 * a21 + a12 * a22;
  const colDot = a11 * a12 + a21 * a22;

  const sinRow =
    r1Norm > ZERO_TOL && r2Norm > ZERO_TOL
      ? Math.min(1, Math.abs(det) / (r1Norm * r2Norm))
      : null;
  const sinCol =
    c1Norm > ZERO_TOL && c2Norm > ZERO_TOL
      ? Math.min(1, Math.abs(det) / (c1Norm * c2Norm))
      : null;

  const rowAngleDeg =
    r1Norm > ZERO_TOL && r2Norm > ZERO_TOL
      ? (Math.atan2(Math.abs(det), Math.abs(rowDot)) * 180) / Math.PI
      : null;
  const colAngleDeg =
    c1Norm > ZERO_TOL && c2Norm > ZERO_TOL
      ? (Math.atan2(Math.abs(det), Math.abs(colDot)) * 180) / Math.PI
      : null;

  // Caso degenerado: matriz nula (posto 0)
  if (frob <= ZERO_TOL || sigma1 <= ZERO_TOL) {
    const isConsistent = bNorm <= ZERO_TOL;
    return {
      det: 0,
      rank: 0,
      pivots: [null, null],
      rowSwapped: false,
      multiplier: null,
      singularValues: [0, 0],
      conditionNumber: Number.POSITIVE_INFINITY,
      rowAngleDeg: null,
      colAngleDeg: null,
      regime: isConsistent ? 'singular-infinito' : 'impossivel',
      solution: null,
      residualNorm: isConsistent ? 0 : bNorm,
      colSpaceProjection: [0, 0],
      colSpaceDirection: null,
    };
  }

  // Eliminação de Gauss com pivoteamento parcial na coluna 1
  const pivotTol = SINGULAR_RATIO_TOL * sigma1;
  let rowSwapped = false;
  let u11 = a11;
  let u12 = a12;
  let rhs1 = b1;
  let r21 = a21;
  let r22 = a22;
  let rhs2 = b2;

  if (Math.abs(a21) > Math.abs(a11)) {
    rowSwapped = true;
    u11 = a21;
    u12 = a22;
    rhs1 = b2;
    r21 = a11;
    r22 = a12;
    rhs2 = b1;
  }

  let p1: number | null = null;
  let p2: number | null = null;
  let multiplier: number | null = null;
  let c2 = rhs2;

  if (Math.abs(u11) > pivotTol) {
    p1 = u11;
    multiplier = r21 / u11;
    const u22 = r22 - multiplier * u12;
    c2 = rhs2 - multiplier * rhs1;
    if (Math.abs(u22) > pivotTol) {
      p2 = u22;
    }
  } else {
    // 1.ª coluna toda nula: procura pivô na 2.ª coluna com pivoteamento parcial
    if (Math.abs(a22) > Math.abs(a12)) {
      rowSwapped = true;
      p2 = a22;
    } else if (Math.abs(a12) > pivotTol) {
      rowSwapped = false;
      p2 = a12;
    }
  }

  if (sigma2 / sigma1 <= SINGULAR_RATIO_TOL || p1 === null || p2 === null) {
    // Matriz de posto 1: C(A) = span(c), onde c é a coluna de maior norma
    const dirVec: [number, number] = c1Norm >= c2Norm ? [a11, a21] : [a12, a22];
    const dirNorm = Math.hypot(dirVec[0], dirVec[1]);
    const unitDir: [number, number] = [dirVec[0] / dirNorm, dirVec[1] / dirNorm];
    const projScalar = b1 * unitDir[0] + b2 * unitDir[1];
    const proj: [number, number] = [projScalar * unitDir[0], projScalar * unitDir[1]];
    const distToColSpace = Math.hypot(b1 - proj[0], b2 - proj[1]);
    const compatTol = 1e-8 * Math.max(1, bNorm);
    const isConsistent = distToColSpace <= compatTol;

    return {
      det: 0,
      rank: 1,
      pivots: [p1, p1 !== null ? null : p2],
      rowSwapped,
      multiplier,
      singularValues: [sigma1, 0],
      conditionNumber: Number.POSITIVE_INFINITY,
      rowAngleDeg: sinRow !== null ? 0 : null,
      colAngleDeg: sinCol !== null ? 0 : null,
      regime: isConsistent ? 'singular-infinito' : 'impossivel',
      solution: null,
      residualNorm: isConsistent ? 0 : distToColSpace,
      colSpaceProjection: proj,
      colSpaceDirection: unitDir,
    };
  }

  // Matriz não singular (posto 2): substituição regressiva
  const x2 = c2 / p2;
  const x1 = (rhs1 - u12 * x2) / p1;

  const res1 = a11 * x1 + a12 * x2 - b1;
  const res2 = a21 * x1 + a22 * x2 - b2;
  const residualNorm = Math.hypot(res1, res2);
  const conditionNumber = sigma1 / sigma2;

  const minSinAngle = Math.min(sinRow ?? 1, sinCol ?? 1);
  const isNearSingular =
    minSinAngle < NEAR_SINGULAR_SIN_TOL || conditionNumber >= NEAR_SINGULAR_COND_TOL;

  return {
    det,
    rank: 2,
    pivots: [p1, p2],
    rowSwapped,
    multiplier,
    singularValues: [sigma1, sigma2],
    conditionNumber,
    rowAngleDeg,
    colAngleDeg,
    regime: isNearSingular ? 'quase-paralelo' : 'unico',
    solution: [x1, x2],
    residualNorm,
    colSpaceProjection: null,
    colSpaceDirection: null,
  };
}

/**
 * Recorta a reta a·x + b·y = c à caixa fechada [min, max] × [min, max].
 * Retorna o segmento de extremidades ou null se a reta for degenerada ou externa à caixa.
 */
export function clipLineToBox(
  a: number,
  b: number,
  c: number,
  min: number,
  max: number,
): [[number, number], [number, number]] | null {
  if (Math.hypot(a, b) <= ZERO_TOL) {
    return null;
  }

  const pts: Array<[number, number]> = [];
  const eps = 1e-9 * Math.max(1, Math.abs(max - min));

  const pushIfUnique = (x: number, y: number): void => {
    if (x < min - eps || x > max + eps || y < min - eps || y > max + eps) {
      return;
    }
    const cx = Math.min(max, Math.max(min, x));
    const cy = Math.min(max, Math.max(min, y));
    for (const [px, py] of pts) {
      if (Math.hypot(px - cx, py - cy) <= 1e-6 * Math.max(1, max - min)) {
        return;
      }
    }
    pts.push([cx, cy]);
  };

  if (Math.abs(b) > ZERO_TOL) {
    pushIfUnique(min, (c - a * min) / b);
    pushIfUnique(max, (c - a * max) / b);
  }
  if (Math.abs(a) > ZERO_TOL) {
    pushIfUnique((c - b * min) / a, min);
    pushIfUnique((c - b * max) / a, max);
  }

  if (pts.length < 2) {
    return null;
  }

  // Garante o par mais distante (caso raro de 3 pontos por tolerância de canto)
  let bestPair: [[number, number], [number, number]] = [pts[0], pts[1]];
  let bestDist = -1;
  for (let i = 0; i < pts.length; i += 1) {
    for (let j = i + 1; j < pts.length; j += 1) {
      const d = Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]);
      if (d > bestDist) {
        bestDist = d;
        bestPair = [pts[i], pts[j]];
      }
    }
  }
  return bestPair;
}

function niceBound(raw: number): number {
  const candidates = [4, 5, 6, 8, 10, 12, 16, 20, 25];
  for (const c of candidates) {
    if (raw <= c) {
      return c;
    }
  }
  return 25;
}

function symmetricTicks(bound: number): number[] {
  const half = bound / 2;
  return [-bound, -half, 0, half, bound];
}

function formatAdaptivePt(value: number): string {
  if (!Number.isFinite(value)) {
    return formatPt(value, 2);
  }
  const abs = Math.abs(value);
  if (abs === 0) return '0,00';
  if (abs >= 0.05) return formatPt(value, 2);
  if (abs >= 0.001) return formatPt(value, 3);
  return formatPt(value, 4);
}

function formatResidualPt(value: number): string {
  if (!Number.isFinite(value)) return '—';
  if (value === 0) return '0,00';
  if (value < 1e-4) {
    const exp = Math.floor(Math.log10(value));
    const mantissa = value / Math.pow(10, exp);
    return `${formatPt(mantissa, 1)} × 10^${exp}`;
  }
  return formatPt(value, 3);
}

function formatEquationText(a: number, b: number, rhs: number): string {
  const aStr = formatPt(a, Math.abs(a % 1) < 1e-9 ? 0 : 2);
  const bAbs = Math.abs(b);
  const bStr = formatPt(bAbs, Math.abs(bAbs % 1) < 1e-9 ? 0 : 2);
  const rhsStr = formatPt(rhs, Math.abs(rhs % 1) < 1e-9 ? 0 : 2);
  const sign = b < 0 ? '−' : '+';
  return `${aStr}x₁ ${sign} ${bStr}x₂ = ${rhsStr}`;
}

function formatVecShort(x: number, y: number): string {
  const fx = formatPt(x, Math.abs(x % 1) < 1e-9 ? 0 : 2);
  const fy = formatPt(y, Math.abs(y % 1) < 1e-9 ? 0 : 2);
  return `(${fx}; ${fy})ᵀ`;
}

function formatTickValue(v: number): string {
  if (Math.abs(v) < 1e-12) return '0';
  return Number.isInteger(v) ? formatPt(v, 0) : formatPt(v, 1);
}

function clampCoord(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

function computeLineLabelPosition(
  seg: [[number, number], [number, number]],
  xScale: (x: number) => number,
  yScale: (y: number) => number,
  innerWidth: number,
  innerHeight: number,
  t: number,
  normalOffsetPx: number,
): { x: number; y: number } {
  const p1x = xScale(seg[0][0]);
  const p1y = yScale(seg[0][1]);
  const p2x = xScale(seg[1][0]);
  const p2y = yScale(seg[1][1]);
  const dx = p2x - p1x;
  const dy = p2y - p1y;
  const len = Math.hypot(dx, dy) || 1;
  const nx = -dy / len;
  const ny = dx / len;
  const bx = p1x + dx * t + nx * normalOffsetPx;
  const by = p1y + dy * t + ny * normalOffsetPx;
  return {
    x: clampCoord(bx, 18, innerWidth - 22),
    y: clampCoord(by, 16, innerHeight - 10),
  };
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
    x: clampCoord(tipX + ux * radialPx + nx * tangentPx, 18, innerWidth - 20),
    y: clampCoord(tipY + uy * radialPx + ny * tangentPx, 16, innerHeight - 10),
  };
}

function getRegimePresentation(analysis: LinearSystemAnalysis): {
  tone: RegimeTone;
  tag: string;
  text: string;
  meta: string;
} {
  const angleText =
    analysis.rowAngleDeg !== null ? `${formatPt(analysis.rowAngleDeg, 1)}°` : '—';

  switch (analysis.regime) {
    case 'unico':
      return {
        tone: 'ok',
        tag: 'Solução única',
        text: `As retas cruzam-se em um ponto único (ângulo ${angleText}), as colunas são linearmente independentes e a eliminação encontra dois pivôs bem separados.`,
        meta: `κ₂(A) = ${formatPt(analysis.conditionNumber, 2)} · θ = ${angleText}`,
      };
    case 'quase-paralelo':
      return {
        tone: 'warn',
        tag: 'Quase singular',
        text: `Alta sensibilidade numérica: as retas estão quase paralelas (${angleText}) e as colunas quase colineares. Pequenos ajustes em b deslocam fortemente (x₁; x₂).`,
        meta: `κ₂(A) = ${formatPt(analysis.conditionNumber, 1)} · θ = ${angleText}`,
      };
    case 'singular-infinito':
      return {
        tone: 'info',
        tag: 'Infinitas soluções',
        text:
          analysis.rank === 0
            ? 'Sistema nulo compatível (0x₁ + 0x₂ = 0): todo vetor de ℝ² satisfaz as equações.'
            : 'Sistema singular compatível: as retas coincidem (posto 1) e o vetor alvo b pertence ao subespaço gerado (span) pelas colunas.',
        meta: `det(A) = 0 · posto = ${analysis.rank}`,
      };
    case 'impossivel':
      return {
        tone: 'danger',
        tag: 'Sistema impossível',
        text:
          analysis.rank === 0
            ? 'Equação contraditória com matriz nula e vetor b ≠ 0: não existe vetor x que satisfaça Ax = b.'
            : 'Sistema incompatível: as retas são paralelas distintas e o vetor alvo b fica fora do subespaço gerado (span) pelas colunas.',
        meta: `det(A) = 0 · dist(b, C(A)) = ${formatPt(analysis.residualNorm, 2)}`,
      };
  }
}

interface LegendSwatchProps {
  color: string;
  dash?: string;
  shape?: 'line' | 'dot' | 'arrow';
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
      <svg width={18} height={10} viewBox="0 0 18 10" aria-hidden="true">
        {shape === 'dot' ? (
          <circle
            cx={9}
            cy={5}
            r={3.8}
            fill={color}
            stroke={SVG_TOKENS.paper}
            strokeWidth={1.2}
          />
        ) : shape === 'arrow' ? (
          <>
            <line
              x1={1}
              y1={5}
              x2={13}
              y2={5}
              stroke={color}
              strokeWidth={2.2}
              strokeDasharray={dash || undefined}
            />
            <polygon points="12,2 17,5 12,8" fill={color} />
          </>
        ) : (
          <line
            x1={1}
            y1={5}
            x2={17}
            y2={5}
            stroke={color}
            strokeWidth={2.2}
            strokeDasharray={dash || undefined}
          />
        )}
      </svg>
      <span>{label}</span>
    </span>
  );
}

const PLOT_WIDTH = 360;
const PLOT_HEIGHT = 356;
const PLOT_MARGIN = { top: 18, right: 20, bottom: 44, left: 46 } as const;

function LinearSystemGeometryLab(props: LinearSystemGeometryProps): JSX.Element {
  const initialParams = useMemo(() => resolveInitialParams(props), [props]);
  const [params, setParams, resetParams] = useSyncedProps<LinearSystemParams>(initialParams);

  const uid = useId().replace(/:/g, '');
  const rowClipId = `lsg-row-clip-${uid}`;
  const colClipId = `lsg-col-clip-${uid}`;
  const arrowA1Id = `lsg-arrow-a1-${uid}`;
  const arrowA2Id = `lsg-arrow-a2-${uid}`;
  const arrowBId = `lsg-arrow-b-${uid}`;

  const analysis = useMemo(() => analyzeLinearSystem2x2(params), [params]);
  const activePresetId = useMemo(() => findMatchingPreset(params), [params]);
  const isDefaultState = useMemo(
    () => paramsEqual(params, initialParams),
    [params, initialParams],
  );

  const regimeView = useMemo(() => getRegimePresentation(analysis), [analysis]);

  const updateField = (key: keyof LinearSystemParams) => (value: number) => {
    setParams((prev) => ({ ...prev, [key]: value }));
  };

  const handleSelectPreset = (presetId: string) => {
    const parsed = linearSystemPresetSchema.safeParse(presetId);
    if (parsed.success) {
      setParams(getPresetParams(parsed.data));
    }
  };

  // Domínio simétrico quadrado para o Painel 1 (Visão por Linhas)
  const rowBound = useMemo(() => {
    let extent = 4;
    if (analysis.solution) {
      const solMax = Math.max(Math.abs(analysis.solution[0]), Math.abs(analysis.solution[1]));
      if (solMax <= 22) {
        extent = Math.max(extent, solMax * 1.35 + 0.5);
      } else {
        extent = 25;
      }
    } else {
      const r1Sq = params.a11 * params.a11 + params.a12 * params.a12;
      const r2Sq = params.a21 * params.a21 + params.a22 * params.a22;
      if (r1Sq > ZERO_TOL) {
        extent = Math.max(extent, (Math.abs(params.b1) / Math.sqrt(r1Sq)) * 1.5 + 1);
      }
      if (r2Sq > ZERO_TOL) {
        extent = Math.max(extent, (Math.abs(params.b2) / Math.sqrt(r2Sq)) * 1.5 + 1);
      }
    }
    return niceBound(extent);
  }, [analysis.solution, params]);

  // Domínio simétrico quadrado para o Painel 2 (Visão por Colunas)
  const colBound = useMemo(() => {
    let extent = Math.max(
      4,
      Math.abs(params.a11),
      Math.abs(params.a21),
      Math.abs(params.a12),
      Math.abs(params.a22),
      Math.abs(params.b1),
      Math.abs(params.b2),
    );
    if (analysis.solution) {
      const [x1, x2] = analysis.solution;
      const v1Max = Math.max(Math.abs(x1 * params.a11), Math.abs(x1 * params.a21));
      const v2Max = Math.max(Math.abs(x2 * params.a12), Math.abs(x2 * params.a22));
      const comboMax = Math.max(v1Max, v2Max);
      if (comboMax <= 22) {
        extent = Math.max(extent, comboMax);
      }
    }
    return niceBound(extent * 1.2 + 0.4);
  }, [analysis.solution, params]);

  const rowTicks = useMemo(() => symmetricTicks(rowBound), [rowBound]);
  const colTicks = useMemo(() => symmetricTicks(colBound), [colBound]);

  const line1Seg = useMemo(
    () => clipLineToBox(params.a11, params.a12, params.b1, -rowBound, rowBound),
    [params.a11, params.a12, params.b1, rowBound],
  );
  const line2Seg = useMemo(
    () => clipLineToBox(params.a21, params.a22, params.b2, -rowBound, rowBound),
    [params.a21, params.a22, params.b2, rowBound],
  );

  const solutionInRowBox =
    analysis.solution !== null &&
    Math.abs(analysis.solution[0]) <= rowBound &&
    Math.abs(analysis.solution[1]) <= rowBound;

  // Textos dos KPIs
  const pivotsValue = useMemo(() => {
    const [p1, p2] = analysis.pivots;
    if (analysis.rank === 0) return 'Nenhum';
    if (analysis.rank === 2 && p1 !== null && p2 !== null) {
      return `${formatAdaptivePt(p1)} · ${formatAdaptivePt(p2)}`;
    }
    if (p1 !== null) {
      return `${formatAdaptivePt(p1)} · —`;
    }
    if (p2 !== null) {
      return `— · ${formatAdaptivePt(p2)}`;
    }
    return 'Nenhum';
  }, [analysis.pivots, analysis.rank]);

  const pivotsSublabel = useMemo(() => {
    const swapNote = analysis.rowSwapped ? 'com troca L₁ ↔ L₂' : 'sem troca de linhas';
    return `posto = ${analysis.rank} (${swapNote})`;
  }, [analysis.rank, analysis.rowSwapped]);

  const solutionValue = useMemo(() => {
    if (analysis.solution) {
      return `(${formatPt(analysis.solution[0], 2)}; ${formatPt(analysis.solution[1], 2)})`;
    }
    if (analysis.regime === 'singular-infinito') {
      return '∞';
    }
    return '∅';
  }, [analysis.regime, analysis.solution]);

  const solutionSublabel = useMemo(() => {
    if (analysis.solution) {
      return analysis.regime === 'quase-paralelo'
        ? 'única, mas sensível'
        : 'interseção exata (x₁; x₂)';
    }
    if (analysis.regime === 'singular-infinito') {
      return analysis.rank === 0 ? 'todo o plano ℝ²' : 'infinitas soluções na reta';
    }
    return 'sem solução em ℝ²';
  }, [analysis.rank, analysis.regime, analysis.solution]);

  const solutionTone =
    analysis.regime === 'unico'
      ? 'ok'
      : analysis.regime === 'quase-paralelo'
        ? 'warn'
        : analysis.regime === 'singular-infinito'
          ? 'info'
          : 'danger';

  const residualTone =
    analysis.regime === 'impossivel'
      ? 'danger'
      : analysis.residualNorm < 1e-10
        ? 'ok'
        : 'warn';

  const detTone =
    analysis.rank < 2
      ? 'info'
      : analysis.regime === 'quase-paralelo'
        ? 'warn'
        : 'accent';

  return (
    <LabShell
      ariaLabel="Laboratório interativo de geometria de sistemas lineares 2×2"
      title="Visão por Linhas e Visão por Colunas de Ax = b"
      subtitle="Ajuste as entradas da matriz aumentada [A | b] ou teste um cenário para comparar a interseção das retas com a combinação linear das colunas."
      presets={LINEAR_SYSTEM_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetParams}
      resetDisabled={isDefaultState}
      footer={
        <>
          Dica experimental: ative <strong>Retas quase paralelas</strong> e mova{' '}
          <strong>b₂</strong> em apenas 0,05 — observe como o ponto de interseção salta e o
          paralelogramo <em>x₁a₁ + x₂a₂</em> se estica ao longo da direção quase colinear.
        </>
      }
    >
      <RegimeBanner
        tone={regimeView.tone}
        tag={regimeView.tag}
        meta={regimeView.meta}
      >
        {regimeView.text}
      </RegimeBanner>

      <KpiStrip ariaLabel="Indicadores algébricos e numéricos do sistema 2×2" columns={4}>
        <KpiCard
          label="det(A)"
          value={formatAdaptivePt(analysis.det)}
          sublabel={
            analysis.rank === 2
              ? `κ₂(A) = ${formatPt(analysis.conditionNumber, analysis.conditionNumber >= 100 ? 1 : 2)}`
              : 'matriz singular'
          }
          tone={detTone}
        />
        <KpiCard
          label="Pivôs de Gauss (p₁, p₂)"
          value={pivotsValue}
          sublabel={pivotsSublabel}
          tone={analysis.rank === 2 ? 'neutral' : 'info'}
        />
        <KpiCard
          label="Solução (x₁; x₂)"
          value={solutionValue}
          sublabel={solutionSublabel}
          tone={solutionTone}
        />
        <KpiCard
          label={analysis.regime === 'impossivel' ? 'Distância a C(A)' : 'Resíduo ‖Ax − b‖₂'}
          value={formatResidualPt(analysis.residualNorm)}
          sublabel={
            analysis.regime === 'impossivel'
              ? 'mínimo de ‖Ax − b‖₂'
              : analysis.regime === 'singular-infinito'
                ? 'nulo sobre a reta'
                : 'substituição regressiva'
          }
          tone={residualTone}
        />
      </KpiStrip>

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 290px), 1fr))',
          gap: '14px',
        }}
      >
        {/* Painel 1 — Visão por Linhas */}
        <VizPanel
          title="Painel 1 — Visão por Linhas"
          subtitle={`L₁: ${formatEquationText(params.a11, params.a12, params.b1)} · L₂: ${formatEquationText(params.a21, params.a22, params.b2)}`}
          legend={
            <>
              <LegendSwatch color={CHART_COLORS[0]} label="L₁ (contínua)" />
              <LegendSwatch
                color={CHART_COLORS[1]}
                dash={CHART_DASH_PATTERNS[1]}
                label="L₂ (tracejada)"
              />
              <LegendSwatch color={CHART_COLORS[2]} shape="dot" label="Solução x" />
            </>
          }
          caption={
            analysis.solution && !solutionInRowBox
              ? `Interseção fora da janela visível: x = (${formatPt(analysis.solution[0], 2)}; ${formatPt(analysis.solution[1], 2)}).`
              : analysis.regime === 'singular-infinito' && analysis.rank === 1
                ? 'As duas equações descrevem a mesma reta: todos os pontos da reta são soluções.'
                : analysis.regime === 'impossivel' && analysis.rank === 1
                  ? 'Retas paralelas sem ponto em comum: não há interseção.'
                  : 'Cada equação linear restringe (x₁; x₂) a uma reta no plano.'
          }
        >
          <SvgPlotFrame
            ariaLabel={`Visão por linhas: reta L1 (${formatEquationText(params.a11, params.a12, params.b1)}) e reta L2 (${formatEquationText(params.a21, params.a22, params.b2)})`}
            width={PLOT_WIDTH}
            height={PLOT_HEIGHT}
            margin={PLOT_MARGIN}
            xDomain={[-rowBound, rowBound]}
            yDomain={[-rowBound, rowBound]}
            xTicks={rowTicks}
            yTicks={rowTicks}
            formatXTick={formatTickValue}
            formatYTick={formatTickValue}
            xLabel="x₁"
            yLabel="x₂"
          >
            {({ innerWidth, innerHeight, xScale, yScale }) => {
              const l1Label = line1Seg
                ? computeLineLabelPosition(line1Seg, xScale, yScale, innerWidth, innerHeight, 0.2, -13)
                : null;
              const l2Label = line2Seg
                ? computeLineLabelPosition(
                    line2Seg,
                    xScale,
                    yScale,
                    innerWidth,
                    innerHeight,
                    0.8,
                    analysis.regime === 'singular-infinito' ? 14 : -13,
                  )
                : null;

              const solX = analysis.solution ? xScale(analysis.solution[0]) : 0;
              const solY = analysis.solution ? yScale(analysis.solution[1]) : 0;

              return (
                <>
                  <defs>
                    <clipPath id={rowClipId}>
                      <rect x={0} y={0} width={innerWidth} height={innerHeight} />
                    </clipPath>
                  </defs>

                  <g clipPath={`url(#${rowClipId})`}>
                    {/* Reta 1 (contínua) */}
                    {line1Seg && (
                      <line
                        x1={xScale(line1Seg[0][0])}
                        y1={yScale(line1Seg[0][1])}
                        x2={xScale(line1Seg[1][0])}
                        y2={yScale(line1Seg[1][1])}
                        stroke={CHART_COLORS[0]}
                        strokeWidth={analysis.regime === 'singular-infinito' ? 3.5 : 2.5}
                      />
                    )}

                    {/* Reta 2 (tracejada para codificação redundante) */}
                    {line2Seg && (
                      <line
                        x1={xScale(line2Seg[0][0])}
                        y1={yScale(line2Seg[0][1])}
                        x2={xScale(line2Seg[1][0])}
                        y2={yScale(line2Seg[1][1])}
                        stroke={CHART_COLORS[1]}
                        strokeWidth={2.5}
                        strokeDasharray={CHART_DASH_PATTERNS[1]}
                      />
                    )}

                    {/* Ponto de interseção destacado */}
                    {analysis.solution && solutionInRowBox && (
                      <g>
                        <line
                          x1={solX}
                          y1={solY}
                          x2={solX}
                          y2={yScale(0)}
                          stroke={CHART_COLORS[2]}
                          strokeWidth={1.2}
                          strokeDasharray="3 3"
                          strokeOpacity={0.7}
                        />
                        <line
                          x1={solX}
                          y1={solY}
                          x2={xScale(0)}
                          y2={solY}
                          stroke={CHART_COLORS[2]}
                          strokeWidth={1.2}
                          strokeDasharray="3 3"
                          strokeOpacity={0.7}
                        />
                        <circle
                          cx={solX}
                          cy={solY}
                          r={8.5}
                          fill={CHART_COLORS[2]}
                          fillOpacity={0.18}
                        />
                        <circle
                          cx={solX}
                          cy={solY}
                          r={4.8}
                          fill={CHART_COLORS[2]}
                          stroke={SVG_TOKENS.paper}
                          strokeWidth={1.8}
                        />
                      </g>
                    )}
                  </g>

                  {/* Rótulos diretos das retas */}
                  {l1Label && (
                    <text
                      x={l1Label.x}
                      y={l1Label.y}
                      textAnchor="middle"
                      fill={CHART_COLORS[0]}
                      fontSize={11.5}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontSans}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.5}
                    >
                      L₁
                    </text>
                  )}

                  {l2Label && (
                    <text
                      x={l2Label.x}
                      y={l2Label.y}
                      textAnchor="middle"
                      fill={CHART_COLORS[1]}
                      fontSize={11.5}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontSans}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.5}
                    >
                      L₂
                    </text>
                  )}

                  {/* Rótulo direto da interseção */}
                  {analysis.solution && solutionInRowBox && (
                    <text
                      x={clampCoord(solX + (solX > innerWidth * 0.65 ? -10 : 10), 48, innerWidth - 48)}
                      y={clampCoord(solY + (solY < 32 ? 18 : -11), 16, innerHeight - 10)}
                      textAnchor={solX > innerWidth * 0.65 ? 'end' : 'start'}
                      fill={CHART_COLORS[2]}
                      fontSize={11}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontMono}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.8}
                    >
                      ({formatPt(analysis.solution[0], 2)}; {formatPt(analysis.solution[1], 2)})
                    </text>
                  )}
                </>
              );
            }}
          </SvgPlotFrame>
        </VizPanel>

        {/* Painel 2 — Visão por Colunas */}
        <VizPanel
          title="Painel 2 — Visão por Colunas"
          subtitle={`a₁ = ${formatVecShort(params.a11, params.a21)} · a₂ = ${formatVecShort(params.a12, params.a22)} · b = ${formatVecShort(params.b1, params.b2)}`}
          legend={
            <>
              <LegendSwatch color={CHART_COLORS[0]} shape="arrow" label="a₁" />
              <LegendSwatch
                color={CHART_COLORS[1]}
                dash={CHART_DASH_PATTERNS[1]}
                shape="arrow"
                label="a₂"
              />
              <LegendSwatch color={CHART_COLORS[3]} shape="arrow" label="b (alvo)" />
            </>
          }
          caption={
            analysis.solution
              ? `Combinação linear: ${formatPt(analysis.solution[0], 2)}·a₁ ${formatSignedPt(analysis.solution[1], 2)}·a₂ = b.`
              : analysis.regime === 'singular-infinito'
                ? 'As colunas são colineares e b repousa sobre a mesma reta (span): existem infinitos pares (x₁; x₂).'
                : 'O vetor b aponta para fora da reta span(a₁, a₂): nenhuma combinação linear alcança b.'
          }
        >
          <SvgPlotFrame
            ariaLabel={`Visão por colunas: vetor a1 ${formatVecShort(params.a11, params.a21)}, vetor a2 ${formatVecShort(params.a12, params.a22)} e alvo b ${formatVecShort(params.b1, params.b2)}`}
            width={PLOT_WIDTH}
            height={PLOT_HEIGHT}
            margin={PLOT_MARGIN}
            xDomain={[-colBound, colBound]}
            yDomain={[-colBound, colBound]}
            xTicks={colTicks}
            yTicks={colTicks}
            formatXTick={formatTickValue}
            formatYTick={formatTickValue}
            xLabel="1.ª componente"
            yLabel="2.ª componente"
          >
            {({ innerWidth, innerHeight, xScale, yScale }) => {
              const ox = xScale(0);
              const oy = yScale(0);

              const a1x = xScale(params.a11);
              const a1y = yScale(params.a21);
              const a2x = xScale(params.a12);
              const a2y = yScale(params.a22);
              const bx = xScale(params.b1);
              const by = yScale(params.b2);

              const a1Len = Math.hypot(params.a11, params.a21);
              const a2Len = Math.hypot(params.a12, params.a22);
              const bLen = Math.hypot(params.b1, params.b2);

              // Paralelogramo de combinação linear x₁a₁ + x₂a₂ = b
              const sol = analysis.solution;
              const v1 = sol ? ([sol[0] * params.a11, sol[0] * params.a21] as const) : null;
              const v2 = sol ? ([sol[1] * params.a12, sol[1] * params.a22] as const) : null;

              const v1Px = v1 ? xScale(v1[0]) : ox;
              const v1Py = v1 ? yScale(v1[1]) : oy;
              const v2Px = v2 ? xScale(v2[0]) : ox;
              const v2Py = v2 ? yScale(v2[1]) : oy;

              // Reta do span no caso de posto 1
              const spanSeg =
                analysis.rank === 1 && analysis.colSpaceDirection
                  ? clipLineToBox(
                      -analysis.colSpaceDirection[1],
                      analysis.colSpaceDirection[0],
                      0,
                      -colBound,
                      colBound,
                    )
                  : null;

              // Ajuste anti-colisão de rótulos quando a₁ e a₂ estão próximos
              const a1a2Close = Math.hypot(a1x - a2x, a1y - a2y) < 26;
              const a1Label = computeVectorLabelPosition(
                a1x,
                a1y,
                ox,
                oy,
                innerWidth,
                innerHeight,
                14,
                a1a2Close ? -12 : 0,
              );
              const a2Label = computeVectorLabelPosition(
                a2x,
                a2y,
                ox,
                oy,
                innerWidth,
                innerHeight,
                14,
                a1a2Close ? 12 : 0,
              );
              const bLabel = computeVectorLabelPosition(
                bx,
                by,
                ox,
                oy,
                innerWidth,
                innerHeight,
                15,
                0,
              );

              const showV1Label =
                sol !== null &&
                v1 !== null &&
                Math.abs(sol[0] - 1) > 0.12 &&
                Math.hypot(v1[0], v1[1]) > colBound * 0.12 &&
                Math.abs(v1[0]) <= colBound * 0.96 &&
                Math.abs(v1[1]) <= colBound * 0.96;

              const showV2Label =
                sol !== null &&
                v2 !== null &&
                Math.abs(sol[1] - 1) > 0.12 &&
                Math.hypot(v2[0], v2[1]) > colBound * 0.12 &&
                Math.abs(v2[0]) <= colBound * 0.96 &&
                Math.abs(v2[1]) <= colBound * 0.96;

              return (
                <>
                  <defs>
                    <clipPath id={colClipId}>
                      <rect x={0} y={0} width={innerWidth} height={innerHeight} />
                    </clipPath>
                    <marker
                      id={arrowA1Id}
                      viewBox="0 0 10 10"
                      refX={8.5}
                      refY={5}
                      markerWidth={6}
                      markerHeight={6}
                      orient="auto-start-reverse"
                    >
                      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill={CHART_COLORS[0]} />
                    </marker>
                    <marker
                      id={arrowA2Id}
                      viewBox="0 0 10 10"
                      refX={8.5}
                      refY={5}
                      markerWidth={6}
                      markerHeight={6}
                      orient="auto-start-reverse"
                    >
                      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill={CHART_COLORS[1]} />
                    </marker>
                    <marker
                      id={arrowBId}
                      viewBox="0 0 10 10"
                      refX={8.5}
                      refY={5}
                      markerWidth={6.5}
                      markerHeight={6.5}
                      orient="auto-start-reverse"
                    >
                      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill={CHART_COLORS[3]} />
                    </marker>
                  </defs>

                  <g clipPath={`url(#${colClipId})`}>
                    {/* Reta do span(a₁, a₂) no regime singular de posto 1 */}
                    {spanSeg && (
                      <line
                        x1={xScale(spanSeg[0][0])}
                        y1={yScale(spanSeg[0][1])}
                        x2={xScale(spanSeg[1][0])}
                        y2={yScale(spanSeg[1][1])}
                        stroke={CHART_COLORS[2]}
                        strokeWidth={1.8}
                        strokeDasharray="4 4"
                        strokeOpacity={0.85}
                      />
                    )}

                    {/* Segmento de distância mínima de b ao span no caso impossível */}
                    {analysis.regime === 'impossivel' &&
                      analysis.rank === 1 &&
                      analysis.colSpaceProjection && (
                        <>
                          <line
                            x1={bx}
                            y1={by}
                            x2={xScale(analysis.colSpaceProjection[0])}
                            y2={yScale(analysis.colSpaceProjection[1])}
                            stroke={SVG_TOKENS.danger}
                            strokeWidth={1.8}
                            strokeDasharray="3 3"
                          />
                          <circle
                            cx={xScale(analysis.colSpaceProjection[0])}
                            cy={yScale(analysis.colSpaceProjection[1])}
                            r={3.2}
                            fill={SVG_TOKENS.danger}
                          />
                        </>
                      )}

                    {/* Paralelogramo de combinação linear x₁a₁ + x₂a₂ = b */}
                    {sol && v1 && v2 && (
                      <g>
                        <polygon
                          points={`${ox},${oy} ${v1Px},${v1Py} ${bx},${by} ${v2Px},${v2Py}`}
                          fill={CHART_COLORS[2]}
                          fillOpacity={0.12}
                          stroke="none"
                        />
                        <line
                          x1={ox}
                          y1={oy}
                          x2={v1Px}
                          y2={v1Py}
                          stroke={CHART_COLORS[0]}
                          strokeWidth={1.6}
                          strokeOpacity={0.6}
                        />
                        <line
                          x1={v1Px}
                          y1={v1Py}
                          x2={bx}
                          y2={by}
                          stroke={CHART_COLORS[1]}
                          strokeWidth={1.6}
                          strokeDasharray="4 3"
                          strokeOpacity={0.8}
                        />
                        <line
                          x1={ox}
                          y1={oy}
                          x2={v2Px}
                          y2={v2Py}
                          stroke={CHART_COLORS[1]}
                          strokeWidth={1.3}
                          strokeDasharray="4 3"
                          strokeOpacity={0.45}
                        />
                        <line
                          x1={v2Px}
                          y1={v2Py}
                          x2={bx}
                          y2={by}
                          stroke={CHART_COLORS[0]}
                          strokeWidth={1.3}
                          strokeOpacity={0.45}
                        />
                      </g>
                    )}

                    {/* Vetor a₁ (contínuo) */}
                    {a1Len > ZERO_TOL && (
                      <line
                        x1={ox}
                        y1={oy}
                        x2={a1x}
                        y2={a1y}
                        stroke={CHART_COLORS[0]}
                        strokeWidth={2.5}
                        markerEnd={`url(#${arrowA1Id})`}
                      />
                    )}

                    {/* Vetor a₂ (tracejado para redundância visual) */}
                    {a2Len > ZERO_TOL && (
                      <line
                        x1={ox}
                        y1={oy}
                        x2={a2x}
                        y2={a2y}
                        stroke={CHART_COLORS[1]}
                        strokeWidth={2.5}
                        strokeDasharray={CHART_DASH_PATTERNS[1]}
                        markerEnd={`url(#${arrowA2Id})`}
                      />
                    )}

                    {/* Vetor alvo b */}
                    {bLen > ZERO_TOL ? (
                      <line
                        x1={ox}
                        y1={oy}
                        x2={bx}
                        y2={by}
                        stroke={CHART_COLORS[3]}
                        strokeWidth={2.8}
                        markerEnd={`url(#${arrowBId})`}
                      />
                    ) : (
                      <circle
                        cx={ox}
                        cy={oy}
                        r={4.5}
                        fill={CHART_COLORS[3]}
                        stroke={SVG_TOKENS.paper}
                        strokeWidth={1.5}
                      />
                    )}
                  </g>

                  {/* Rótulo do span em posto 1 */}
                  {spanSeg && (
                    <text
                      x={clampCoord(
                        xScale(spanSeg[1][0]) + (spanSeg[1][0] > 0 ? -38 : 38),
                        42,
                        innerWidth - 42,
                      )}
                      y={clampCoord(
                        yScale(spanSeg[1][1]) + (spanSeg[1][1] > 0 ? 16 : -10),
                        16,
                        innerHeight - 10,
                      )}
                      textAnchor="middle"
                      fill={CHART_COLORS[2]}
                      fontSize={11}
                      fontWeight={600}
                      fontStyle="italic"
                      fontFamily={SVG_TOKENS.fontSans}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.5}
                    >
                      span(a₁, a₂)
                    </text>
                  )}

                  {/* Rótulos diretos dos vetores */}
                  {a1Len > ZERO_TOL && (
                    <text
                      x={a1Label.x}
                      y={a1Label.y}
                      textAnchor="middle"
                      fill={CHART_COLORS[0]}
                      fontSize={11.5}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontSans}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.5}
                    >
                      a₁
                    </text>
                  )}

                  {a2Len > ZERO_TOL && (
                    <text
                      x={a2Label.x}
                      y={a2Label.y}
                      textAnchor="middle"
                      fill={CHART_COLORS[1]}
                      fontSize={11.5}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontSans}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.5}
                    >
                      a₂
                    </text>
                  )}

                  <text
                    x={bLen > ZERO_TOL ? bLabel.x : clampCoord(ox + 16, 18, innerWidth - 18)}
                    y={bLen > ZERO_TOL ? bLabel.y : clampCoord(oy - 12, 16, innerHeight - 10)}
                    textAnchor="middle"
                    fill={CHART_COLORS[3]}
                    fontSize={12}
                    fontWeight={700}
                    fontFamily={SVG_TOKENS.fontSans}
                    paintOrder="stroke"
                    stroke={SVG_TOKENS.paper}
                    strokeWidth={3.8}
                  >
                    b
                  </text>

                  {/* Rótulos das parcelas x₁a₁ e x₂a₂ do paralelogramo */}
                  {showV1Label && (
                    <text
                      x={clampCoord(v1Px, 24, innerWidth - 24)}
                      y={clampCoord(v1Py + (v1Py > oy ? 14 : -9), 15, innerHeight - 8)}
                      textAnchor="middle"
                      fill={CHART_COLORS[0]}
                      fontSize={11}
                      fontWeight={600}
                      fontFamily={SVG_TOKENS.fontMono}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.2}
                    >
                      x₁a₁
                    </text>
                  )}

                  {showV2Label && (
                    <text
                      x={clampCoord(v2Px, 24, innerWidth - 24)}
                      y={clampCoord(v2Py + (v2Py > oy ? 14 : -9), 15, innerHeight - 8)}
                      textAnchor="middle"
                      fill={CHART_COLORS[1]}
                      fontSize={11}
                      fontWeight={600}
                      fontFamily={SVG_TOKENS.fontMono}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.2}
                    >
                      x₂a₂
                    </text>
                  )}
                </>
              );
            }}
          </SvgPlotFrame>
        </VizPanel>
      </div>

      {/* Controles em grade 2×3 espelhando a matriz aumentada [A | b] */}
      <ControlsGrid cols={3}>
        <ParamSlider
          label="a₁₁ (linha 1, col. 1)"
          value={params.a11}
          min={-5}
          max={5}
          step={0.05}
          decimals={2}
          onChange={updateField('a11')}
        />
        <ParamSlider
          label="a₁₂ (linha 1, col. 2)"
          value={params.a12}
          min={-5}
          max={5}
          step={0.05}
          decimals={2}
          onChange={updateField('a12')}
        />
        <ParamSlider
          label="b₁ (termo indep. 1)"
          value={params.b1}
          min={-6}
          max={6}
          step={0.05}
          decimals={2}
          onChange={updateField('b1')}
        />
        <ParamSlider
          label="a₂₁ (linha 2, col. 1)"
          value={params.a21}
          min={-5}
          max={5}
          step={0.05}
          decimals={2}
          onChange={updateField('a21')}
        />
        <ParamSlider
          label="a₂₂ (linha 2, col. 2)"
          value={params.a22}
          min={-5}
          max={5}
          step={0.05}
          decimals={2}
          onChange={updateField('a22')}
        />
        <ParamSlider
          label="b₂ (termo indep. 2)"
          value={params.b2}
          min={-6}
          max={6}
          step={0.05}
          decimals={2}
          onChange={updateField('b2')}
        />
      </ControlsGrid>
    </LabShell>
  );
}

export const linearSystemGeometryWidget: WidgetDefinition<LinearSystemGeometryProps> = {
  id: 'linear-system-geometry',
  bookSlug: 'algebra-linear',
  kind: 'interactive_lab',
  title: 'Geometria de Sistemas Lineares 2×2: Linhas vs. Colunas',
  propsSchema: linearSystemGeometryPropsSchema,
  defaultProps: DEFAULT_LINEAR_SYSTEM_PROPS,
  Component: LinearSystemGeometryLab,
};
