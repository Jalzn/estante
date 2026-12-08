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

export const LINEAR_TRANSFORM_PRESET_IDS = [
  'cisalhamento',
  'rotacao',
  'reflexao',
  'projecao',
  'escala',
] as const;

export type LinearTransformPresetId = (typeof LINEAR_TRANSFORM_PRESET_IDS)[number];

export const linearTransformPresetSchema = z.enum(LINEAR_TRANSFORM_PRESET_IDS);

export const linearTransform2dPropsSchema = z
  .object({
    a: z.number().finite().min(-4).max(4).optional(),
    b: z.number().finite().min(-4).max(4).optional(),
    c: z.number().finite().min(-4).max(4).optional(),
    d: z.number().finite().min(-4).max(4).optional(),
    showUnitCircle: z.boolean().optional(),
    preset: linearTransformPresetSchema.optional(),
  })
  .strict();

export type LinearTransform2dProps = z.infer<typeof linearTransform2dPropsSchema>;

export interface Matrix2x2Params {
  a: number;
  b: number;
  c: number;
  d: number;
}

export interface LinearTransformState extends Matrix2x2Params {
  showUnitCircle: boolean;
}

export interface LinearTransformPresetDefinition extends LabPresetItem {
  id: LinearTransformPresetId;
  matrix: Matrix2x2Params;
}

export const LINEAR_TRANSFORM_PRESETS: readonly LinearTransformPresetDefinition[] = [
  {
    id: 'cisalhamento',
    label: 'Cisalhamento',
    title: 'Cisalhamento horizontal: det(A) = 1, preserva área e orientação inclinando e₂',
    matrix: { a: 1, b: 1, c: 0, d: 1 },
  },
  {
    id: 'rotacao',
    label: 'Rotação 45°',
    title: 'Rotação aproximada de 45° (a = d = 0,71; c = −b = 0,71): preserva comprimentos e área',
    matrix: { a: 0.71, b: -0.71, c: 0.71, d: 0.71 },
  },
  {
    id: 'reflexao',
    label: 'Reflexão',
    title: 'Reflexão na reta y = x: det(A) = −1, preserva área mas inverte a orientação',
    matrix: { a: 0, b: 1, c: 1, d: 0 },
  },
  {
    id: 'projecao',
    label: 'Projeção (posto 1)',
    title: 'Projeção ortogonal sobre a reta y = x: det(A) = 0, colapsa o plano em uma reta',
    matrix: { a: 0.5, b: 0.5, c: 0.5, d: 0.5 },
  },
  {
    id: 'escala',
    label: 'Escala anisotrópica',
    title: 'Estica o eixo x por 2 e comprime o eixo y por 0,5: det(A) = 1 preserva a área',
    matrix: { a: 2, b: 0, c: 0, d: 0.5 },
  },
] as const;

export const DEFAULT_LINEAR_TRANSFORM_PROPS: LinearTransform2dProps = {
  a: 1,
  b: 1,
  c: 0,
  d: 1,
  showUnitCircle: true,
  preset: 'cisalhamento',
};

export type TransformOrientation = 'preservada' | 'invertida' | 'colapsada';

export type LinearTransformRegime =
  | 'invertivel-positiva'
  | 'invertivel-negativa'
  | 'quase-singular'
  | 'singular';

export interface LinearTransformAnalysis {
  det: number;
  areaFactor: number;
  trace: number;
  rank: 0 | 1 | 2;
  nullity: 0 | 1 | 2;
  orientation: TransformOrientation;
  orientationLabel: 'Preservada' | 'Invertida' | 'Colapsada';
  basisImages: {
    e1: [number, number];
    e2: [number, number];
  };
  unitSquareVertices: [
    [number, number],
    [number, number],
    [number, number],
    [number, number],
  ];
  singularValues: [number, number];
  conditionNumber: number;
  colAngleDeg: number | null;
  imageDirection: [number, number] | null;
  kernelDirection: [number, number] | null;
  regime: LinearTransformRegime;
  isNearCollinear: boolean;
  isAreaCompressed: boolean;
}

const ZERO_TOL = 1e-10;
const SINGULAR_RATIO_TOL = 1e-9;
const NEAR_SINGULAR_SIN_TOL = 0.175; // ~10 graus entre Ae₁ e Ae₂
const NEAR_SINGULAR_COND_TOL = 18;
const COMPRESSED_AREA_TOL = 0.15;

export function getPresetMatrix(id: LinearTransformPresetId): Matrix2x2Params {
  const found = LINEAR_TRANSFORM_PRESETS.find((item) => item.id === id);
  return found ? { ...found.matrix } : { ...LINEAR_TRANSFORM_PRESETS[0].matrix };
}

export function resolveInitialState(props: LinearTransform2dProps): LinearTransformState {
  const base = getPresetMatrix(props.preset ?? 'cisalhamento');
  return {
    a: props.a ?? base.a,
    b: props.b ?? base.b,
    c: props.c ?? base.c,
    d: props.d ?? base.d,
    showUnitCircle: props.showUnitCircle ?? true,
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

export function stateEqual(s1: LinearTransformState, s2: LinearTransformState): boolean {
  return matrixEqual(s1, s2) && s1.showUnitCircle === s2.showUnitCircle;
}

export function findMatchingPreset(matrix: Matrix2x2Params): LinearTransformPresetId | null {
  for (const preset of LINEAR_TRANSFORM_PRESETS) {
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
  point: readonly [number, number],
): [number, number] {
  const [x, y] = point;
  const rx = matrix.a * x + matrix.b * y;
  const ry = matrix.c * x + matrix.d * y;
  return [rx === 0 ? 0 : rx, ry === 0 ? 0 : ry];
}

/**
 * Analisa geometricamente e algebricamente a transformação linear T(x) = Ax em ℝ².
 * Calcula det(A), área orientada, tr(A), posto, nulidade, orientação, valores singulares,
 * imagens da base canônica e direções da imagem e do núcleo quando singular.
 */
export function analyzeLinearTransform2d(matrix: Matrix2x2Params): LinearTransformAnalysis {
  const { a, b, c, d } = matrix;
  const rawDet = a * d - b * c;
  const trace = a + d;
  const frobSq = a * a + b * b + c * c + d * d;
  const frob = Math.sqrt(frobSq);

  const e1: [number, number] = [a, c];
  const e2: [number, number] = [b, d];
  const unitSquareVertices: [
    [number, number],
    [number, number],
    [number, number],
    [number, number],
  ] = [
    [0, 0],
    e1,
    [a + b, c + d],
    e2,
  ];

  // Valores singulares exatos de A (raízes dos autovalores de AᵀA)
  const disc = Math.sqrt(Math.max(0, frobSq * frobSq - 4 * rawDet * rawDet));
  const sigma1 = Math.sqrt(Math.max(0, (frobSq + disc) / 2));
  const sigma2 = sigma1 > ZERO_TOL ? Math.abs(rawDet) / sigma1 : 0;

  const c1Norm = Math.hypot(a, c);
  const c2Norm = Math.hypot(b, d);
  const colDot = a * b + c * d;

  const sinCol =
    c1Norm > ZERO_TOL && c2Norm > ZERO_TOL
      ? Math.min(1, Math.abs(rawDet) / (c1Norm * c2Norm))
      : null;

  const colAngleDeg =
    c1Norm > ZERO_TOL && c2Norm > ZERO_TOL
      ? (Math.atan2(Math.abs(rawDet), Math.abs(colDot)) * 180) / Math.PI
      : null;

  // Posto 0: matriz nula
  if (frob <= ZERO_TOL || sigma1 <= ZERO_TOL) {
    return {
      det: 0,
      areaFactor: 0,
      trace: 0,
      rank: 0,
      nullity: 2,
      orientation: 'colapsada',
      orientationLabel: 'Colapsada',
      basisImages: { e1, e2 },
      unitSquareVertices,
      singularValues: [0, 0],
      conditionNumber: Number.POSITIVE_INFINITY,
      colAngleDeg: null,
      imageDirection: null,
      kernelDirection: null,
      regime: 'singular',
      isNearCollinear: false,
      isAreaCompressed: true,
    };
  }

  // Posto 1: colunas colineares (ou uma coluna nula)
  if (sigma2 / sigma1 <= SINGULAR_RATIO_TOL) {
    const imgVec: [number, number] = c1Norm >= c2Norm ? [a, c] : [b, d];
    const imgNorm = Math.hypot(imgVec[0], imgVec[1]);
    const imageDirection: [number, number] = [imgVec[0] / imgNorm, imgVec[1] / imgNorm];

    // Núcleo de matriz 2×2 de posto 1: ortogonal à linha de maior norma
    const r1Norm = Math.hypot(a, b);
    const r2Norm = Math.hypot(c, d);
    const rowVec: [number, number] = r1Norm >= r2Norm ? [a, b] : [c, d];
    const rowNorm = Math.hypot(rowVec[0], rowVec[1]);
    const kernelDirection: [number, number] = [-rowVec[1] / rowNorm, rowVec[0] / rowNorm];

    return {
      det: 0,
      areaFactor: 0,
      trace,
      rank: 1,
      nullity: 1,
      orientation: 'colapsada',
      orientationLabel: 'Colapsada',
      basisImages: { e1, e2 },
      unitSquareVertices,
      singularValues: [sigma1, 0],
      conditionNumber: Number.POSITIVE_INFINITY,
      colAngleDeg: sinCol !== null ? 0 : null,
      imageDirection,
      kernelDirection,
      regime: 'singular',
      isNearCollinear: true,
      isAreaCompressed: true,
    };
  }

  // Posto 2: transformação invertível
  const det = Math.abs(rawDet) < ZERO_TOL ? 0 : rawDet;
  const areaFactor = Math.abs(det);
  const conditionNumber = sigma1 / sigma2;
  const orientation: TransformOrientation = det > 0 ? 'preservada' : 'invertida';
  const orientationLabel = det > 0 ? 'Preservada' : 'Invertida';

  const isNearCollinear =
    (sinCol !== null && sinCol < NEAR_SINGULAR_SIN_TOL) ||
    conditionNumber >= NEAR_SINGULAR_COND_TOL;
  const isAreaCompressed = areaFactor < COMPRESSED_AREA_TOL;

  let regime: LinearTransformRegime;
  if (isNearCollinear || isAreaCompressed) {
    regime = 'quase-singular';
  } else if (det > 0) {
    regime = 'invertivel-positiva';
  } else {
    regime = 'invertivel-negativa';
  }

  return {
    det,
    areaFactor,
    trace,
    rank: 2,
    nullity: 0,
    orientation,
    orientationLabel,
    basisImages: { e1, e2 },
    unitSquareVertices,
    singularValues: [sigma1, sigma2],
    conditionNumber,
    colAngleDeg,
    imageDirection: null,
    kernelDirection: null,
    regime,
    isNearCollinear,
    isAreaCompressed,
  };
}

/**
 * Amostra a imagem do círculo unitário A(S¹) para visualização da elipse transformada
 * (ou do segmento colapsado em posto 1 / origem em posto 0).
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
 * Usa o algoritmo de Liang–Barsky em intervalos de t.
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

interface GridSegment {
  key: string;
  isAxis: boolean;
  p1: [number, number];
  p2: [number, number];
}

function computeTransformedGridSegments(
  matrix: Matrix2x2Params,
  analysis: LinearTransformAnalysis,
  bound: number,
): GridSegment[] {
  if (analysis.rank < 2 || Math.abs(analysis.det) <= ZERO_TOL) {
    return [];
  }

  const { a, b, c, d } = matrix;
  const absDet = Math.abs(analysis.det);

  // Limite exato de linhas inteiras u = k e v = k que intersectam [-bound, bound]²
  const maxU = Math.min(12, Math.ceil(((Math.abs(d) + Math.abs(b)) * bound) / absDet));
  const maxV = Math.min(12, Math.ceil(((Math.abs(c) + Math.abs(a)) * bound) / absDet));

  const segments: GridSegment[] = [];

  // Imagens das retas verticais x = k: k·Ae₁ + t·Ae₂
  for (let k = -maxU; k <= maxU; k += 1) {
    const clipped = clipParametricLineToBox([k * a, k * c], [b, d], -bound, bound);
    if (clipped) {
      segments.push({
        key: `u-${k}`,
        isAxis: k === 0,
        p1: clipped[0],
        p2: clipped[1],
      });
    }
  }

  // Imagens das retas horizontais y = k: k·Ae₂ + t·Ae₁
  for (let k = -maxV; k <= maxV; k += 1) {
    const clipped = clipParametricLineToBox([k * b, k * d], [a, c], -bound, bound);
    if (clipped) {
      segments.push({
        key: `v-${k}`,
        isAxis: k === 0,
        p1: clipped[0],
        p2: clipped[1],
      });
    }
  }

  return segments;
}

function niceBound(raw: number): number {
  const candidates = [3, 4, 5, 6, 8, 10];
  for (const c of candidates) {
    if (raw <= c) {
      return c;
    }
  }
  return 10;
}

function ticksForBound(bound: number): number[] {
  if (bound === 3) return [-3, -2, -1, 0, 1, 2, 3];
  if (bound === 4) return [-4, -2, 0, 2, 4];
  if (bound === 5) return [-5, -2.5, 0, 2.5, 5];
  if (bound === 6) return [-6, -3, 0, 3, 6];
  if (bound === 8) return [-8, -4, 0, 4, 8];
  return [-10, -5, 0, 5, 10];
}

function formatTickValue(v: number): string {
  if (Math.abs(v) < 1e-12) return '0';
  return Number.isInteger(v) ? formatPt(v, 0) : formatPt(v, 1);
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

function formatCompactPt(value: number): string {
  if (Math.abs(value) < 1e-12) return '0';
  return Math.abs(value % 1) < 1e-9 ? formatPt(value, 0) : formatPt(value, 2);
}

function formatVecShort(x: number, y: number): string {
  return `(${formatCompactPt(x)}; ${formatCompactPt(y)})ᵀ`;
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
    x: clampCoord(tipX + ux * radialPx + nx * tangentPx, 22, innerWidth - 22),
    y: clampCoord(tipY + uy * radialPx + ny * tangentPx, 16, innerHeight - 10),
  };
}

function getRegimePresentation(analysis: LinearTransformAnalysis): {
  tone: RegimeTone;
  tag: string;
  text: string;
  meta: string;
} {
  const detText = formatAdaptivePt(analysis.det);

  switch (analysis.regime) {
    case 'invertivel-positiva':
      return {
        tone: 'ok',
        tag: 'Invertível · Orientação preservada',
        text: `A transformação é bijetiva (posto 2) e preserva o sentido anti-horário da base canônica, multiplicando áreas pelo fator ${formatAdaptivePt(analysis.areaFactor)}.`,
        meta: `det(A) = ${detText} · posto = 2`,
      };
    case 'invertivel-negativa':
      return {
        tone: 'info',
        tag: 'Invertível · Orientação invertida',
        text: `A transformação é bijetiva (posto 2), mas espelha o plano (det(A) < 0): a ordem de Ae₁ para Ae₂ passa a ser horária, com fator de área ${formatAdaptivePt(analysis.areaFactor)}.`,
        meta: `det(A) = ${detText} · posto = 2`,
      };
    case 'quase-singular': {
      const angleText =
        analysis.colAngleDeg !== null ? `${formatPt(analysis.colAngleDeg, 1)}°` : '—';
      const reason = analysis.isNearCollinear
        ? `Os vetores Ae₁ e Ae₂ estão quase colineares (ângulo ${angleText}), comprimindo o paralelogramo em uma faixa estreita e elevando o número de condição.`
        : `A matriz ainda é bem condicionada, mas comprime fortemente as áreas (|det(A)| = ${formatAdaptivePt(analysis.areaFactor)}), aproximando a malha de um colapso visual.`;
      return {
        tone: 'warn',
        tag: analysis.isNearCollinear ? 'Quase singular' : 'Área muito comprimida',
        text: reason,
        meta: `det(A) = ${detText} · κ₂(A) = ${formatPt(analysis.conditionNumber, 1)}`,
      };
    }
    case 'singular':
      return {
        tone: 'danger',
        tag: analysis.rank === 0 ? 'Singular · Colapso total (posto 0)' : 'Singular · Colapso em reta (posto 1)',
        text:
          analysis.rank === 0
            ? 'Matriz nula: toda a malha e o círculo unitário colapsam na origem (0; 0). O núcleo é todo o plano ℝ² (nul(A) = 2).'
            : 'Transformação não invertível: det(A) = 0, a imagem reduz-se a uma reta unidimensional e existe uma reta inteira de vetores não nulos no núcleo ker(A) levados à origem.',
        meta: `det(A) = 0 · posto = ${analysis.rank} · nul = ${analysis.nullity}`,
      };
  }
}

interface LegendSwatchProps {
  color: string;
  dash?: string;
  shape?: 'line' | 'arrow' | 'area' | 'hatch' | 'circle';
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
              x2={13}
              y2={5.5}
              stroke={color}
              strokeWidth={2.2}
              strokeDasharray={dash || undefined}
            />
            <polygon points="12,2.2 17,5.5 12,8.8" fill={color} />
          </>
        ) : shape === 'area' ? (
          <rect
            x={2}
            y={1.5}
            width={14}
            height={8}
            rx={1.5}
            fill={color}
            fillOpacity={0.28}
            stroke={color}
            strokeWidth={1.3}
          />
        ) : shape === 'hatch' ? (
          <>
            <rect
              x={2}
              y={1.5}
              width={14}
              height={8}
              rx={1.5}
              fill={color}
              fillOpacity={0.22}
              stroke={color}
              strokeWidth={1.3}
              strokeDasharray="3 2"
            />
            <line x1={5} y1={9.5} x2={11} y2={1.5} stroke={color} strokeWidth={1.1} />
            <line x1={10} y1={9.5} x2={15.5} y2={2.2} stroke={color} strokeWidth={1.1} />
          </>
        ) : shape === 'circle' ? (
          <ellipse
            cx={9}
            cy={5.5}
            rx={6.5}
            ry={4}
            fill="none"
            stroke={color}
            strokeWidth={1.8}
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

// Dimensões com área interna estritamente quadrada (408 × 408) para preservar ângulos e círculos (<= 520px)
const PLOT_WIDTH = 480;
const PLOT_HEIGHT = 472;
const PLOT_MARGIN = { top: 20, right: 24, bottom: 44, left: 48 } as const;

function LinearTransform2dLab(props: LinearTransform2dProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialState(props), [props]);
  const [state, setState, resetState] = useSyncedProps<LinearTransformState>(initialState);

  const uid = useId().replace(/:/g, '');
  const clipId = `lt2d-clip-${uid}`;
  const arrowE1Id = `lt2d-arrow-e1-${uid}`;
  const arrowE2Id = `lt2d-arrow-e2-${uid}`;
  const arrowOrientPosId = `lt2d-orient-pos-${uid}`;
  const arrowOrientNegId = `lt2d-orient-neg-${uid}`;
  const negHatchId = `lt2d-neg-hatch-${uid}`;

  const analysis = useMemo(() => analyzeLinearTransform2d(state), [state]);
  const activePresetId = useMemo(() => findMatchingPreset(state), [state]);
  const isDefaultState = useMemo(() => stateEqual(state, initialState), [state, initialState]);
  const regimeView = useMemo(() => getRegimePresentation(analysis), [analysis]);

  const updateEntry = (key: keyof Matrix2x2Params) => (value: number) => {
    setState((prev) => ({ ...prev, [key]: value }));
  };

  const handleSelectPreset = (presetId: string) => {
    const parsed = linearTransformPresetSchema.safeParse(presetId);
    if (parsed.success) {
      const matrix = getPresetMatrix(parsed.data);
      setState((prev) => ({ ...prev, ...matrix }));
    }
  };

  const toggleUnitCircle = () => {
    setState((prev) => ({ ...prev, showUnitCircle: !prev.showUnitCircle }));
  };

  const bound = useMemo(() => {
    const { a, b, c, d } = state;
    const rawExtent = Math.max(
      2.3,
      Math.abs(a),
      Math.abs(b),
      Math.abs(c),
      Math.abs(d),
      Math.abs(a + b),
      Math.abs(c + d),
      analysis.singularValues[0],
    );
    return niceBound(rawExtent * 1.12 + 0.2);
  }, [state, analysis.singularValues]);

  const ticks = useMemo(() => ticksForBound(bound), [bound]);

  const integerGridLines = useMemo(() => {
    const vals: number[] = [];
    for (let k = -bound; k <= bound; k += 1) {
      vals.push(k);
    }
    return vals;
  }, [bound]);

  const transformedGrid = useMemo(
    () => computeTransformedGridSegments(state, analysis, bound),
    [state, analysis, bound],
  );

  const unitCircleImagePts = useMemo(
    () => (state.showUnitCircle ? sampleUnitCircleImage(state, 96) : []),
    [state],
  );

  // Limites dos sliders: [-3, 3] por padrão, ampliados para [-4, 4] caso props tragam valor maior
  const sliderMin = Math.min(-3, Math.floor(Math.min(state.a, state.b, state.c, state.d)));
  const sliderMax = Math.max(3, Math.ceil(Math.max(state.a, state.b, state.c, state.d)));

  const detTone =
    analysis.rank < 2
      ? 'danger'
      : analysis.regime === 'quase-singular'
        ? 'warn'
        : analysis.det > 0
          ? 'ok'
          : 'info';

  const orientationTone =
    analysis.orientation === 'preservada'
      ? 'ok'
      : analysis.orientation === 'invertida'
        ? 'info'
        : 'danger';

  const matrixSubtitle = `A = [[${formatCompactPt(state.a)}; ${formatCompactPt(state.b)}], [${formatCompactPt(state.c)}; ${formatCompactPt(state.d)}]] · Ae₁ = ${formatVecShort(state.a, state.c)} · Ae₂ = ${formatVecShort(state.b, state.d)}`;

  const circleToggleControl = (
    <button
      type="button"
      role="switch"
      aria-checked={state.showUnitCircle}
      className="wlab-preset-btn"
      style={
        state.showUnitCircle
          ? {
              backgroundColor: 'var(--accent-soft)',
              borderColor: 'var(--accent)',
              color: 'var(--accent)',
            }
          : undefined
      }
      onClick={toggleUnitCircle}
    >
      <svg width={26} height={15} viewBox="0 0 26 15" aria-hidden="true">
        <rect
          x={0.75}
          y={0.75}
          width={24.5}
          height={13.5}
          rx={6.75}
          fill={state.showUnitCircle ? 'var(--accent)' : 'var(--surface)'}
          stroke={state.showUnitCircle ? 'var(--accent)' : 'var(--border-strong)'}
          strokeWidth={1.25}
        />
        <circle
          cx={state.showUnitCircle ? 18.5 : 7.5}
          cy={7.5}
          r={4.3}
          fill={state.showUnitCircle ? 'var(--accent-ink)' : 'var(--muted)'}
        />
      </svg>
      <span>Mostrar círculo unitário</span>
    </button>
  );

  return (
    <LabShell
      ariaLabel="Laboratório interativo de transformações lineares em ℝ²"
      title="Transformação Linear T(x) = Ax em ℝ²"
      subtitle="Deforme a malha canônica ajustando as colunas Ae₁ = (a; c)ᵀ e Ae₂ = (b; d)ᵀ para observar área orientada, posto, núcleo e imagem do círculo unitário."
      presets={LINEAR_TRANSFORM_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      headerExtra={circleToggleControl}
      footer={
        <>
          Dica experimental: compare <strong>Cisalhamento</strong>, <strong>Escala anisotrópica</strong>{' '}
          e <strong>Reflexão</strong> — todos mantêm |det(A)| = 1, mas apenas a reflexão inverte o
          sentido da base; em seguida ative <strong>Projeção (posto 1)</strong> e observe a malha
          colapsar sobre a reta y = x mantendo a origem fixa.
        </>
      }
    >
      <RegimeBanner tone={regimeView.tone} tag={regimeView.tag} meta={regimeView.meta}>
        {regimeView.text}
      </RegimeBanner>

      <KpiStrip ariaLabel="Invariantes algébricos e geométricos da matriz A" columns={4}>
        <KpiCard
          label="det(A) (área orientada)"
          value={formatAdaptivePt(analysis.det)}
          sublabel={
            analysis.rank === 2
              ? `fator de área = ${formatAdaptivePt(analysis.areaFactor)}`
              : 'área colapsada a 0'
          }
          tone={detTone}
        />
        <KpiCard
          label="posto(A)"
          value={String(analysis.rank)}
          sublabel={`nul(A) = ${analysis.nullity} (${analysis.nullity === 0 ? 'ker = {0}' : analysis.nullity === 1 ? 'ker é reta' : 'ker = ℝ²'})`}
          tone={analysis.rank === 2 ? 'accent' : 'danger'}
        />
        <KpiCard
          label="tr(A)"
          value={formatAdaptivePt(analysis.trace)}
          sublabel={`a + d = ${formatCompactPt(state.a)} ${formatSignedPt(state.d, Math.abs(state.d % 1) < 1e-9 ? 0 : 2)}`}
          tone="neutral"
        />
        <KpiCard
          label="Orientação"
          value={analysis.orientationLabel}
          sublabel={
            analysis.orientation === 'preservada'
              ? 'det(A) > 0 (anti-horária)'
              : analysis.orientation === 'invertida'
                ? 'det(A) < 0 (espelhada)'
                : 'det(A) = 0 (posto < 2)'
          }
          tone={orientationTone}
        />
      </KpiStrip>

      <VizPanel
        title="Ação Geométrica de A sobre ℤ², [0, 1]² e S¹"
        subtitle={matrixSubtitle}
        legend={
          <>
            <LegendSwatch color={CHART_COLORS[0]} shape="arrow" label="Ae₁ (contínuo)" />
            <LegendSwatch
              color={CHART_COLORS[1]}
              dash={CHART_DASH_PATTERNS[1]}
              shape="arrow"
              label="Ae₂ (tracejado)"
            />
            {analysis.det >= 0 ? (
              <LegendSwatch color={CHART_COLORS[2]} shape="area" label="A([0,1]²) det ≥ 0" />
            ) : (
              <LegendSwatch color={CHART_COLORS[3]} shape="hatch" label="A([0,1]²) det < 0" />
            )}
            {state.showUnitCircle && (
              <LegendSwatch color={CHART_COLORS[2]} shape="circle" label="Elipse A(S¹)" />
            )}
          </>
        }
        caption={
          analysis.rank === 2
            ? `A origem (0; 0) permanece fixa, retas paralelas permanecem paralelas e a área do quadrado unitário passa de 1 para |det(A)| = ${formatAdaptivePt(analysis.areaFactor)}.`
            : analysis.rank === 1
              ? 'Com posto 1, todo o plano é esmagado sobre a reta Im(A); vetores ao longo de ker(A) (linha pontilhada) são mapeados em (0; 0).'
              : 'Com posto 0, toda a malha e o círculo unitário colapsam na origem (0; 0).'
        }
      >
        <div style={{ maxWidth: '500px', margin: '0 auto' }}>
          <SvgPlotFrame
            ariaLabel={`Plano cartesiano mostrando a malha original, a malha transformada por A, os vetores Ae1 = (${formatCompactPt(state.a)}; ${formatCompactPt(state.c)}) e Ae2 = (${formatCompactPt(state.b)}; ${formatCompactPt(state.d)}), com determinante ${formatAdaptivePt(analysis.det)} e posto ${analysis.rank}`}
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

              const e1x = xScale(state.a);
              const e1y = yScale(state.c);
              const e2x = xScale(state.b);
              const e2y = yScale(state.d);
              const sumX = xScale(state.a + state.b);
              const sumY = yScale(state.c + state.d);

              const e1Norm = Math.hypot(state.a, state.c);
              const e2Norm = Math.hypot(state.b, state.d);
              const unitRadiusPx = Math.abs(xScale(1) - ox);

              // Caminho da elipse imagem A(S¹)
              const ellipsePath =
                state.showUnitCircle && unitCircleImagePts.length > 0 && analysis.rank > 0
                  ? unitCircleImagePts
                      .map(
                        ([px, py], idx) =>
                          `${idx === 0 ? 'M' : 'L'} ${xScale(px).toFixed(2)} ${yScale(py).toFixed(2)}`,
                      )
                      .join(' ') + ' Z'
                  : null;

              // Retas Im(A) e ker(A) quando posto = 1
              const imageLineSeg =
                analysis.rank === 1 && analysis.imageDirection
                  ? clipParametricLineToBox([0, 0], analysis.imageDirection, -bound, bound)
                  : null;

              const kernelLineSeg =
                analysis.rank === 1 && analysis.kernelDirection
                  ? clipParametricLineToBox([0, 0], analysis.kernelDirection, -bound, bound)
                  : null;

              // Arco indicador de orientação entre Ae₁ e Ae₂ (quando posto = 2)
              let orientArcPath: string | null = null;
              if (analysis.rank === 2 && e1Norm > 0.12 && e2Norm > 0.12) {
                const v1x = e1x - ox;
                const v1y = e1y - oy;
                const v2x = e2x - ox;
                const v2y = e2y - oy;
                const len1Px = Math.hypot(v1x, v1y);
                const len2Px = Math.hypot(v2x, v2y);
                const minLenPx = Math.min(len1Px, len2Px);
                if (minLenPx >= 26) {
                  const r = Math.min(24, Math.max(13, minLenPx * 0.32));
                  const sx = ox + (v1x / len1Px) * r;
                  const sy = oy + (v1y / len1Px) * r;
                  const ex = ox + (v2x / len2Px) * r;
                  const ey = oy + (v2y / len2Px) * r;
                  if (Math.hypot(ex - sx, ey - sy) >= 5) {
                    // Em SVG (eixo y invertido): anti-horário = sweep 0 (det > 0), horário = sweep 1 (det < 0)
                    const sweepFlag = analysis.det > 0 ? 0 : 1;
                    orientArcPath = `M ${sx.toFixed(2)} ${sy.toFixed(2)} A ${r.toFixed(2)} ${r.toFixed(2)} 0 0 ${sweepFlag} ${ex.toFixed(2)} ${ey.toFixed(2)}`;
                  }
                }
              }

              // Posicionamento anti-colisão dos rótulos Ae₁ e Ae₂
              const tipsClose = Math.hypot(e1x - e2x, e1y - e2y) < 30;
              const e1Label = computeVectorLabelPosition(
                e1x,
                e1y,
                ox,
                oy,
                innerWidth,
                innerHeight,
                16,
                tipsClose ? -14 : 0,
              );
              const e2Label = computeVectorLabelPosition(
                e2x,
                e2y,
                ox,
                oy,
                innerWidth,
                innerHeight,
                16,
                tipsClose ? 14 : 0,
              );

              // Pontos extremos do segmento colapsado do quadrado unitário (posto = 1)
              const collapsedSegment = (() => {
                if (analysis.rank !== 1) return null;
                const verts = analysis.unitSquareVertices;
                let pMin = verts[0];
                let pMax = verts[0];
                const dir = analysis.imageDirection ?? [1, 0];
                let minProj = Number.POSITIVE_INFINITY;
                let maxProj = Number.NEGATIVE_INFINITY;
                for (const v of verts) {
                  const proj = v[0] * dir[0] + v[1] * dir[1];
                  if (proj < minProj) {
                    minProj = proj;
                    pMin = v;
                  }
                  if (proj > maxProj) {
                    maxProj = proj;
                    pMax = v;
                  }
                }
                return [pMin, pMax] as const;
              })();

              return (
                <>
                  <defs>
                    <clipPath id={clipId}>
                      <rect x={0} y={0} width={innerWidth} height={innerHeight} />
                    </clipPath>

                    {/* Hachura diagonal sutil para codificação redundante de orientação invertida (det < 0) */}
                    <pattern
                      id={negHatchId}
                      width={8}
                      height={8}
                      patternUnits="userSpaceOnUse"
                      patternTransform="rotate(45)"
                    >
                      <rect width={8} height={8} fill={CHART_COLORS[3]} fillOpacity={0.14} />
                      <line
                        x1={0}
                        y1={0}
                        x2={0}
                        y2={8}
                        stroke={CHART_COLORS[3]}
                        strokeWidth={1.6}
                        strokeOpacity={0.34}
                      />
                    </pattern>

                    <marker
                      id={arrowE1Id}
                      viewBox="0 0 10 10"
                      refX={8.5}
                      refY={5}
                      markerWidth={6.5}
                      markerHeight={6.5}
                      orient="auto-start-reverse"
                    >
                      <path d="M 0 1.4 L 9.2 5 L 0 8.6 z" fill={CHART_COLORS[0]} />
                    </marker>

                    <marker
                      id={arrowE2Id}
                      viewBox="0 0 10 10"
                      refX={8.5}
                      refY={5}
                      markerWidth={6.5}
                      markerHeight={6.5}
                      orient="auto-start-reverse"
                    >
                      <path d="M 0 1.4 L 9.2 5 L 0 8.6 z" fill={CHART_COLORS[1]} />
                    </marker>

                    <marker
                      id={arrowOrientPosId}
                      viewBox="0 0 8 8"
                      refX={6.5}
                      refY={4}
                      markerWidth={5}
                      markerHeight={5}
                      orient="auto"
                    >
                      <path d="M 0 1 L 7 4 L 0 7 z" fill={CHART_COLORS[2]} />
                    </marker>

                    <marker
                      id={arrowOrientNegId}
                      viewBox="0 0 8 8"
                      refX={6.5}
                      refY={4}
                      markerWidth={5}
                      markerHeight={5}
                      orient="auto"
                    >
                      <path d="M 0 1 L 7 4 L 0 7 z" fill={CHART_COLORS[3]} />
                    </marker>
                  </defs>

                  <g clipPath={`url(#${clipId})`}>
                    {/* 1. Malha original ℤ² em cinza sutil tracejado */}
                    <g aria-hidden="true">
                      {integerGridLines.map((k) => {
                        if (k === 0) return null;
                        const px = xScale(k);
                        const py = yScale(k);
                        return (
                          <g key={`orig-grid-${k}`}>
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

                    {/* 2. Malha transformada A(ℤ²) quando posto = 2 */}
                    {analysis.rank === 2 && (
                      <g aria-hidden="true">
                        {transformedGrid.map((seg) => (
                          <line
                            key={seg.key}
                            x1={xScale(seg.p1[0])}
                            y1={yScale(seg.p1[1])}
                            x2={xScale(seg.p2[0])}
                            y2={yScale(seg.p2[1])}
                            stroke={seg.isAxis ? SVG_TOKENS.accent : CHART_COLORS[5]}
                            strokeWidth={seg.isAxis ? 1.4 : 1}
                            strokeOpacity={seg.isAxis ? 0.65 : 0.4}
                          />
                        ))}
                      </g>
                    )}

                    {/* 2b. Retas Im(A) e ker(A) no regime singular de posto 1 */}
                    {imageLineSeg && (
                      <line
                        x1={xScale(imageLineSeg[0][0])}
                        y1={yScale(imageLineSeg[0][1])}
                        x2={xScale(imageLineSeg[1][0])}
                        y2={yScale(imageLineSeg[1][1])}
                        stroke={SVG_TOKENS.accent}
                        strokeWidth={2.2}
                        strokeOpacity={0.78}
                      />
                    )}
                    {kernelLineSeg && (
                      <line
                        x1={xScale(kernelLineSeg[0][0])}
                        y1={yScale(kernelLineSeg[0][1])}
                        x2={xScale(kernelLineSeg[1][0])}
                        y2={yScale(kernelLineSeg[1][1])}
                        stroke={SVG_TOKENS.danger}
                        strokeWidth={1.6}
                        strokeDasharray="3 4"
                        strokeOpacity={0.75}
                      />
                    )}

                    {/* 3. Quadrado unitário original [0, 1]² de referência */}
                    <rect
                      x={ox}
                      y={yScale(1)}
                      width={xScale(1) - ox}
                      height={oy - yScale(1)}
                      fill="none"
                      stroke={SVG_TOKENS.muted}
                      strokeWidth={1.15}
                      strokeDasharray="4 3"
                      strokeOpacity={0.7}
                    />

                    {/* 4. Círculo unitário original S¹ (tracejado) */}
                    {state.showUnitCircle && (
                      <circle
                        cx={ox}
                        cy={oy}
                        r={unitRadiusPx}
                        fill="none"
                        stroke={SVG_TOKENS.muted}
                        strokeWidth={1.4}
                        strokeDasharray="5 4"
                        strokeOpacity={0.8}
                      />
                    )}

                    {/* 5. Paralelogramo imagem A([0, 1]²) ou segmento colapsado */}
                    {analysis.rank === 2 ? (
                      <g>
                        <polygon
                          points={`${ox},${oy} ${e1x},${e1y} ${sumX},${sumY} ${e2x},${e2y}`}
                          fill={analysis.det > 0 ? CHART_COLORS[2] : `url(#${negHatchId})`}
                          fillOpacity={analysis.det > 0 ? 0.22 : 1}
                          stroke="none"
                        />
                        {/* Arestas opostas do paralelogramo para leitura geométrica imediata */}
                        <line
                          x1={e1x}
                          y1={e1y}
                          x2={sumX}
                          y2={sumY}
                          stroke={CHART_COLORS[1]}
                          strokeWidth={1.45}
                          strokeDasharray="4 3"
                          strokeOpacity={0.75}
                        />
                        <line
                          x1={e2x}
                          y1={e2y}
                          x2={sumX}
                          y2={sumY}
                          stroke={CHART_COLORS[0]}
                          strokeWidth={1.45}
                          strokeOpacity={0.75}
                        />
                        {/* Arco de orientação (anti-horário contínuo se det > 0; horário tracejado se det < 0) */}
                        {orientArcPath && (
                          <path
                            d={orientArcPath}
                            fill="none"
                            stroke={analysis.det > 0 ? CHART_COLORS[2] : CHART_COLORS[3]}
                            strokeWidth={1.7}
                            strokeDasharray={analysis.det > 0 ? undefined : '3 2'}
                            markerEnd={
                              analysis.det > 0
                                ? `url(#${arrowOrientPosId})`
                                : `url(#${arrowOrientNegId})`
                            }
                          />
                        )}
                      </g>
                    ) : collapsedSegment ? (
                      <line
                        x1={xScale(collapsedSegment[0][0])}
                        y1={yScale(collapsedSegment[0][1])}
                        x2={xScale(collapsedSegment[1][0])}
                        y2={yScale(collapsedSegment[1][1])}
                        stroke={SVG_TOKENS.danger}
                        strokeWidth={5.5}
                        strokeLinecap="round"
                        strokeOpacity={0.38}
                      />
                    ) : (
                      <circle
                        cx={ox}
                        cy={oy}
                        r={8}
                        fill={SVG_TOKENS.danger}
                        fillOpacity={0.28}
                      />
                    )}

                    {/* 6. Elipse imagem A(S¹) (contínua em --chart-3) */}
                    {state.showUnitCircle && ellipsePath && (
                      <path
                        d={ellipsePath}
                        fill="none"
                        stroke={CHART_COLORS[2]}
                        strokeWidth={2.3}
                      />
                    )}
                    {state.showUnitCircle && analysis.rank === 0 && (
                      <circle
                        cx={ox}
                        cy={oy}
                        r={5}
                        fill={CHART_COLORS[2]}
                        stroke={SVG_TOKENS.paper}
                        strokeWidth={1.4}
                      />
                    )}

                    {/* 7. Vetor imagem Ae₁ = (a, c) — contínuo (--chart-1) */}
                    {e1Norm > ZERO_TOL ? (
                      <line
                        x1={ox}
                        y1={oy}
                        x2={e1x}
                        y2={e1y}
                        stroke={CHART_COLORS[0]}
                        strokeWidth={2.8}
                        markerEnd={`url(#${arrowE1Id})`}
                      />
                    ) : (
                      <circle
                        cx={ox}
                        cy={oy}
                        r={4.5}
                        fill={CHART_COLORS[0]}
                        stroke={SVG_TOKENS.paper}
                        strokeWidth={1.4}
                      />
                    )}

                    {/* 8. Vetor imagem Ae₂ = (b, d) — tracejado (--chart-2) */}
                    {e2Norm > ZERO_TOL ? (
                      <line
                        x1={ox}
                        y1={oy}
                        x2={e2x}
                        y2={e2y}
                        stroke={CHART_COLORS[1]}
                        strokeWidth={2.8}
                        strokeDasharray={CHART_DASH_PATTERNS[1]}
                        markerEnd={`url(#${arrowE2Id})`}
                      />
                    ) : (
                      <circle
                        cx={ox}
                        cy={oy}
                        r={4.5}
                        fill="none"
                        stroke={CHART_COLORS[1]}
                        strokeWidth={2}
                      />
                    )}

                    {/* Origem fixa T(0) = 0 */}
                    <circle
                      cx={ox}
                      cy={oy}
                      r={3.6}
                      fill={SVG_TOKENS.ink}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={1.5}
                    />
                  </g>

                  {/* Rótulos diretos (fontSize >= 11, sem split-attention) */}
                  {e1Norm > ZERO_TOL && (
                    <text
                      x={e1Label.x}
                      y={e1Label.y}
                      textAnchor="middle"
                      fill={CHART_COLORS[0]}
                      fontSize={12}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontSans}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.8}
                    >
                      Ae₁
                    </text>
                  )}

                  {e2Norm > ZERO_TOL && (
                    <text
                      x={e2Label.x}
                      y={e2Label.y}
                      textAnchor="middle"
                      fill={CHART_COLORS[1]}
                      fontSize={12}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontSans}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.8}
                    >
                      Ae₂
                    </text>
                  )}

                  {/* Rótulos de Im(A) e ker(A) no caso singular de posto 1 */}
                  {imageLineSeg && (
                    <text
                      x={clampCoord(
                        xScale(imageLineSeg[1][0]) + (imageLineSeg[1][0] > 0 ? -34 : 34),
                        34,
                        innerWidth - 34,
                      )}
                      y={clampCoord(
                        yScale(imageLineSeg[1][1]) + (imageLineSeg[1][1] > 0 ? 18 : -12),
                        16,
                        innerHeight - 10,
                      )}
                      textAnchor="middle"
                      fill={SVG_TOKENS.accent}
                      fontSize={11.5}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontSans}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.5}
                    >
                      Im(A)
                    </text>
                  )}

                  {kernelLineSeg && (
                    <text
                      x={clampCoord(
                        xScale(kernelLineSeg[0][0]) + (kernelLineSeg[0][0] > 0 ? -36 : 36),
                        36,
                        innerWidth - 36,
                      )}
                      y={clampCoord(
                        yScale(kernelLineSeg[0][1]) + (kernelLineSeg[0][1] > 0 ? 18 : -12),
                        16,
                        innerHeight - 10,
                      )}
                      textAnchor="middle"
                      fill={SVG_TOKENS.danger}
                      fontSize={11.5}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontSans}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.5}
                    >
                      ker(A)
                    </text>
                  )}

                  {/* Rótulo de colapso na origem em posto 0 */}
                  {analysis.rank === 0 && (
                    <text
                      x={clampCoord(ox + 58, 56, innerWidth - 56)}
                      y={clampCoord(oy - 14, 16, innerHeight - 10)}
                      textAnchor="middle"
                      fill={SVG_TOKENS.danger}
                      fontSize={11.5}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontMono}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.5}
                    >
                      Im(A) = {'{(0; 0)}'}
                    </text>
                  )}
                </>
              );
            }}
          </SvgPlotFrame>
        </div>
      </VizPanel>

      {/* 4 controles dispostos em grade 2×2 espelhando A = [[a, b], [c, d]] */}
      <ControlsGrid cols={2}>
        <ParamSlider
          label="a = A₁₁ (1.ª linha, 1.ª col.)"
          value={state.a}
          min={sliderMin}
          max={sliderMax}
          step={0.05}
          decimals={2}
          onChange={updateEntry('a')}
        />
        <ParamSlider
          label="b = A₁₂ (1.ª linha, 2.ª col.)"
          value={state.b}
          min={sliderMin}
          max={sliderMax}
          step={0.05}
          decimals={2}
          onChange={updateEntry('b')}
        />
        <ParamSlider
          label="c = A₂₁ (2.ª linha, 1.ª col.)"
          value={state.c}
          min={sliderMin}
          max={sliderMax}
          step={0.05}
          decimals={2}
          onChange={updateEntry('c')}
        />
        <ParamSlider
          label="d = A₂₂ (2.ª linha, 2.ª col.)"
          value={state.d}
          min={sliderMin}
          max={sliderMax}
          step={0.05}
          decimals={2}
          onChange={updateEntry('d')}
        />
      </ControlsGrid>
    </LabShell>
  );
}

export const linearTransform2dWidget: WidgetDefinition<LinearTransform2dProps> = {
  id: 'linear-transform-2d',
  bookSlug: 'algebra-linear',
  kind: 'interactive_lab',
  title: 'Transformações Lineares em ℝ²: Malha, Área Orientada e Posto',
  propsSchema: linearTransform2dPropsSchema,
  defaultProps: DEFAULT_LINEAR_TRANSFORM_PROPS,
  Component: LinearTransform2dLab,
};
