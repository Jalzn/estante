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

export const LEAST_SQUARES_PRESET_IDS = [
  'sensores-base',
  'outlier-extremo',
  'colinear',
] as const;

export type LeastSquaresPresetId = (typeof LEAST_SQUARES_PRESET_IDS)[number];

export const leastSquaresPresetSchema = z.enum(LEAST_SQUARES_PRESET_IDS);

export const leastSquaresProjPropsSchema = z
  .object({
    slope: z.number().finite().min(-3).max(5).optional(),
    intercept: z.number().finite().min(-4).max(4).optional(),
    noiseScale: z.number().finite().min(0).max(2).optional(),
    showOptimal: z.boolean().optional(),
    preset: leastSquaresPresetSchema.optional(),
  })
  .strict();

export type LeastSquaresProjProps = z.infer<typeof leastSquaresProjPropsSchema>;

export interface LeastSquaresState {
  slope: number;
  intercept: number;
  noiseScale: number;
  showOptimal: boolean;
  preset: LeastSquaresPresetId;
}

export interface LeastSquaresPresetDefinition extends LabPresetItem {
  id: LeastSquaresPresetId;
  params: Pick<LeastSquaresState, 'slope' | 'intercept' | 'noiseScale'>;
}

export const SENSOR_T_VALUES = [0, 1, 2, 3, 4, 5] as const;
export const TRUE_INTERCEPT = 1.0;
export const TRUE_SLOPE = 1.2;
/** Ruído determinístico de média zero calibrado por `noiseScale`. */
export const BASE_NOISE_PATTERN = [0.65, -0.85, 0.55, -0.7, 0.8, -0.45] as const;
export const OUTLIER_INDEX = 5;
export const OUTLIER_OFFSET = -6.3;

export const LEAST_SQUARES_PRESETS: readonly LeastSquaresPresetDefinition[] = [
  {
    id: 'sensores-base',
    label: 'Malha de sensores',
    title: '6 leituras determinísticas com ruído calibrado por σ em torno da tendência linear',
    params: { slope: 1.5, intercept: 0.5, noiseScale: 0.4 },
  },
  {
    id: 'outlier-extremo',
    label: 'Outlier extremo',
    title: 'Sensor defeituoso em t = 5 com leitura anômala mostrando como a norma ℓ₂ puxa a reta ótima',
    params: { slope: 1.2, intercept: 1.0, noiseScale: 0.3 },
  },
  {
    id: 'colinear',
    label: 'Pontos quase colineares',
    title: 'Leituras com ruído quase nulo: o vetor b quase pertence a C(A) e ‖e*‖₂² ≈ 0',
    params: { slope: 1.4, intercept: 0.7, noiseScale: 0.05 },
  },
] as const;

export const DEFAULT_LEAST_SQUARES_PROPS: LeastSquaresProjProps = {
  slope: 1.5,
  intercept: 0.5,
  noiseScale: 0.4,
  showOptimal: true,
  preset: 'sensores-base',
};

export interface SensorPoint {
  index: number;
  t: number;
  b: number;
  isOutlier: boolean;
}

export interface OptimalLeastSquaresSolution {
  /** Inclinação ótima m̂* obtida pelas equações normais AᵀA x̂* = Aᵀb. */
  slope: number;
  /** Intercepto ótimo ĉ* obtido pelas equações normais AᵀA x̂* = Aᵀb. */
  intercept: number;
  /** Matriz normal AᵀA (2×2, simétrica definida positiva). */
  ata: [[number, number], [number, number]];
  /** Vetor do lado direito Aᵀb. */
  atb: [number, number];
  /** Projeção p* = A x̂* ∈ C(A) avaliada nos pontos tᵢ. */
  optimalPredictions: number[];
  /** Vetor de resíduos ótimos e* = b − A x̂* ∈ C(A)⊥. */
  optimalResiduals: number[];
  /** Soma dos resíduos quadráticos mínimos ‖e*‖₂². */
  optimalSse: number;
  /** Norma euclidiana do resíduo ótimo ‖e*‖₂. */
  optimalResidualNorm: number;
  /** Produto Aᵀe* (numericamente nulo no ótimo). */
  optimalNormalEqResidual: [number, number];
  /** Norma ‖Aᵀe*‖₂ (teoricamente 0). */
  optimalNormalEqNorm: number;
}

export type LeastSquaresRegime = 'optimal' | 'suboptimal' | 'outlier';

export interface LeastSquaresAnalysis {
  points: SensorPoint[];
  optimal: OptimalLeastSquaresSolution;
  /** Valores preditos pela reta atual b̂(tᵢ) = c + m·tᵢ. */
  userPredictions: number[];
  /** Resíduos atuais eᵢ = bᵢ − b̂(tᵢ). */
  userResiduals: number[];
  /** Soma dos resíduos quadráticos atuais ‖e‖₂². */
  userSse: number;
  /** Norma euclidiana do resíduo atual ‖e‖₂. */
  userResidualNorm: number;
  /** Componente do resíduo dentro de C(A): e∥ = A(x̂* − x). */
  colSpaceComponent: number[];
  /** Quadrado da componente em C(A): ‖A(x − x̂*)‖₂². */
  colSpaceComponentSq: number;
  /** Norma da componente em C(A): ‖A(x − x̂*)‖₂. */
  colSpaceComponentNorm: number;
  /** Produto Aᵀe = [Σ eᵢ, Σ tᵢ eᵢ]ᵀ. */
  normalEqResidual: [number, number];
  /** Norma ‖Aᵀe‖₂ (zero exato quando e ⊥ C(A)). */
  normalEqNorm: number;
  /** Ângulo ∠(e, C(A)) em graus ([0°, 90°]); null apenas quando e = 0. */
  angleDeg: number | null;
  /** Verdadeiro quando o ajuste coincide numericamente com x̂*. */
  isExactOptimal: boolean;
  /** Verdadeiro quando o ajuste está muito próximo do mínimo global. */
  isNearOptimal: boolean;
  /** Indica se o cenário ativo contém o sensor defeituoso em t = 5. */
  hasOutlier: boolean;
  /** Regime qualitativo para o RegimeBanner. */
  regime: LeastSquaresRegime;
}

const ZERO_TOL = 1e-12;
const EXACT_OPT_TOL = 1e-6;
const NEAR_OPT_SSE_TOL = 0.015;
const NEAR_OPT_NORMAL_TOL = 0.8;

export function getPresetConfig(id: LeastSquaresPresetId): LeastSquaresPresetDefinition {
  return LEAST_SQUARES_PRESETS.find((item) => item.id === id) ?? LEAST_SQUARES_PRESETS[0];
}

export function resolveInitialState(props: LeastSquaresProjProps): LeastSquaresState {
  const presetId: LeastSquaresPresetId = props.preset ?? 'sensores-base';
  const presetDef = getPresetConfig(presetId);
  return {
    slope: props.slope ?? presetDef.params.slope,
    intercept: props.intercept ?? presetDef.params.intercept,
    noiseScale: props.noiseScale ?? presetDef.params.noiseScale,
    showOptimal: props.showOptimal ?? true,
    preset: presetId,
  };
}

export function statesEqual(a: LeastSquaresState, b: LeastSquaresState, tol = 1e-9): boolean {
  return (
    a.preset === b.preset &&
    a.showOptimal === b.showOptimal &&
    Math.abs(a.slope - b.slope) <= tol &&
    Math.abs(a.intercept - b.intercept) <= tol &&
    Math.abs(a.noiseScale - b.noiseScale) <= tol
  );
}

/**
 * Gera os 6 pontos determinísticos da malha de sensores para o cenário selecionado.
 */
export function generateSensorDataset(
  preset: LeastSquaresPresetId,
  noiseScale: number,
): SensorPoint[] {
  return SENSOR_T_VALUES.map((t, index) => {
    const isOutlier = preset === 'outlier-extremo' && index === OUTLIER_INDEX;
    const base = TRUE_INTERCEPT + TRUE_SLOPE * t;
    const noise = noiseScale * BASE_NOISE_PATTERN[index];
    const b = base + noise + (isOutlier ? OUTLIER_OFFSET : 0);
    return { index, t, b, isOutlier };
  });
}

/**
 * Resolve exatamente as equações normais AᵀA x̂* = Aᵀb para A = [1, t] ∈ ℝ^{m×2},
 * onde x̂* = (ĉ*, m̂*)ᵀ minimiza ‖b − Ax‖₂².
 */
export function solveNormalEquations(
  points: readonly SensorPoint[],
): OptimalLeastSquaresSolution {
  const m = points.length;
  let sumT = 0;
  let sumT2 = 0;
  let sumB = 0;
  let sumTB = 0;

  for (const pt of points) {
    sumT += pt.t;
    sumT2 += pt.t * pt.t;
    sumB += pt.b;
    sumTB += pt.t * pt.b;
  }

  const det = m * sumT2 - sumT * sumT;
  const intercept = det > ZERO_TOL ? (sumT2 * sumB - sumT * sumTB) / det : 0;
  const slope = det > ZERO_TOL ? (-sumT * sumB + m * sumTB) / det : 0;

  const optimalPredictions: number[] = [];
  const optimalResiduals: number[] = [];
  let optimalSse = 0;
  let atE0 = 0;
  let atE1 = 0;

  for (const pt of points) {
    const pred = intercept + slope * pt.t;
    const res = pt.b - pred;
    optimalPredictions.push(pred);
    optimalResiduals.push(res);
    optimalSse += res * res;
    atE0 += res;
    atE1 += pt.t * res;
  }

  const optimalResidualNorm = Math.sqrt(optimalSse);
  const optimalNormalEqNorm = Math.hypot(atE0, atE1);

  return {
    slope,
    intercept,
    ata: [
      [m, sumT],
      [sumT, sumT2],
    ],
    atb: [sumB, sumTB],
    optimalPredictions,
    optimalResiduals,
    optimalSse,
    optimalResidualNorm,
    optimalNormalEqResidual: [atE0, atE1],
    optimalNormalEqNorm,
  };
}

/**
 * Analisa o ajuste linear atual b̂(t) = c + m·t frente à projeção ortogonal ótima
 * sobre C(A) = span(1, t), decompondo ‖e‖₂² = ‖e*‖₂² + ‖A(x − x̂*)‖₂².
 */
export function analyzeLeastSquares(
  state: Pick<LeastSquaresState, 'slope' | 'intercept' | 'noiseScale' | 'preset'>,
): LeastSquaresAnalysis {
  const points = generateSensorDataset(state.preset, state.noiseScale);
  const optimal = solveNormalEquations(points);

  const userPredictions: number[] = [];
  const userResiduals: number[] = [];
  const colSpaceComponent: number[] = [];
  let userSse = 0;
  let colSpaceComponentSq = 0;
  let atE0 = 0;
  let atE1 = 0;

  for (let i = 0; i < points.length; i += 1) {
    const pt = points[i];
    const pred = state.intercept + state.slope * pt.t;
    const res = pt.b - pred;
    const parallel = optimal.optimalPredictions[i] - pred;

    userPredictions.push(pred);
    userResiduals.push(res);
    colSpaceComponent.push(parallel);

    userSse += res * res;
    colSpaceComponentSq += parallel * parallel;
    atE0 += res;
    atE1 += pt.t * res;
  }

  const userResidualNorm = Math.sqrt(userSse);
  const colSpaceComponentNorm = Math.sqrt(colSpaceComponentSq);
  const normalEqNorm = Math.hypot(atE0, atE1);

  const angleDeg =
    userResidualNorm <= ZERO_TOL
      ? null
      : (Math.atan2(optimal.optimalResidualNorm, colSpaceComponentNorm) * 180) / Math.PI;

  const isExactOptimal = normalEqNorm <= EXACT_OPT_TOL;
  const isNearOptimal =
    isExactOptimal ||
    (colSpaceComponentSq <= NEAR_OPT_SSE_TOL && normalEqNorm <= NEAR_OPT_NORMAL_TOL);

  const hasOutlier = state.preset === 'outlier-extremo';
  const regime: LeastSquaresRegime = hasOutlier
    ? 'outlier'
    : isNearOptimal
      ? 'optimal'
      : 'suboptimal';

  return {
    points,
    optimal,
    userPredictions,
    userResiduals,
    userSse,
    userResidualNorm,
    colSpaceComponent,
    colSpaceComponentSq,
    colSpaceComponentNorm,
    normalEqResidual: [atE0, atE1],
    normalEqNorm,
    angleDeg,
    isExactOptimal,
    isNearOptimal,
    hasOutlier,
    regime,
  };
}

function formatAdaptivePt(value: number): string {
  if (!Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  if (abs < 1e-10) return '0,00';
  if (abs >= 0.1) return formatPt(value, 2);
  if (abs >= 0.005) return formatPt(value, 3);
  return formatPt(value, 4);
}

function formatNearZeroPt(value: number): string {
  if (!Number.isFinite(value)) return '—';
  if (Math.abs(value) < 1e-6) return '0,00';
  return formatPt(value, 2);
}

function formatLineFormula(intercept: number, slope: number): string {
  return `b̂(t) = ${formatPt(intercept, 2)} ${formatSignedPt(slope, 2)}·t`;
}

function formatTickInt(v: number): string {
  if (Math.abs(v) < 1e-12) return '0';
  return Number.isInteger(v) ? formatPt(v, 0) : formatPt(v, 1);
}

function clampCoord(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

function computeStableYDomain(
  points: readonly SensorPoint[],
  optimalPredictions: readonly number[],
): { yDomain: [number, number]; yTicks: number[] } {
  let minVal = 0;
  let maxVal = 8;

  for (const pt of points) {
    minVal = Math.min(minVal, pt.b);
    maxVal = Math.max(maxVal, pt.b);
  }
  for (const pred of optimalPredictions) {
    minVal = Math.min(minVal, pred);
    maxVal = Math.max(maxVal, pred);
  }

  const yMin = Math.min(-2, Math.floor((minVal - 1.2) / 2) * 2);
  const yMax = Math.max(10, Math.ceil((maxVal + 1.2) / 2) * 2);
  const span = yMax - yMin;
  const step = span <= 12 ? 2 : span <= 20 ? 4 : 5;

  const yTicks: number[] = [];
  for (let v = yMin; v <= yMax + 1e-9; v += step) {
    yTicks.push(Math.round(v * 100) / 100);
  }

  return { yDomain: [yMin, yMax], yTicks };
}

function getRegimePresentation(analysis: LeastSquaresAnalysis): {
  tone: RegimeTone;
  tag: string;
  text: string;
  meta: string;
} {
  const angleText =
    analysis.angleDeg !== null ? `${formatPt(analysis.angleDeg, 1)}°` : '90,0° (e = 0)';

  switch (analysis.regime) {
    case 'optimal':
      return {
        tone: 'ok',
        tag: 'Ótimo atingido · e ⊥ C(A)',
        text:
          analysis.angleDeg === null
            ? 'Ajuste exato com resíduo nulo (e = 0): o vetor b pertence a C(A) e satisfaz trivialmente as equações normais Aᵀe = 0.'
            : 'O vetor de resíduos e está ortogonal ao espaço coluna C(A) e satisfaz Aᵀe ≈ 0, atingindo o mínimo global de ‖e‖₂².',
        meta: `∠(e, C(A)) = ${angleText} · ‖Aᵀe‖₂ = ${formatNearZeroPt(analysis.normalEqNorm)}`,
      };
    case 'outlier':
      return {
        tone: 'warn',
        tag: analysis.isNearOptimal
          ? 'Outlier puxando a projeção ℓ₂ (ótimo)'
          : 'Presença de outlier na norma ℓ₂',
        text: analysis.isNearOptimal
          ? 'As equações normais Aᵀe = 0 foram atingidas (∠(e, C(A)) = 90,0°), mas o sensor defeituoso em t = 5 domina o erro quadrático e inclina fortemente a reta ótima para baixo.'
          : 'O sensor defeituoso em t = 5 gera um desvio extremo: como mínimos quadrados penaliza eᵢ², a projeção ℓ₂ puxa a reta ótima para longe dos 5 sensores saudáveis.',
        meta: `m̂* = ${formatPt(analysis.optimal.slope, 2)} (saudável ≈ 1,20) · ‖e*‖₂² = ${formatAdaptivePt(analysis.optimal.optimalSse)}`,
      };
    case 'suboptimal':
      return {
        tone: 'info',
        tag: 'Ajuste subótimo',
        text: `O resíduo e ainda possui componente não nula em C(A) (‖A(x − x̂*)‖₂² = ${formatAdaptivePt(analysis.colSpaceComponentSq)}), elevando ‖e‖₂² acima do mínimo pelo Teorema de Pitágoras.`,
        meta: `∠(e, C(A)) = ${angleText} · ‖Aᵀe‖₂ = ${formatNearZeroPt(analysis.normalEqNorm)}`,
      };
  }
}

interface LegendSwatchProps {
  color: string;
  dash?: string;
  shape?: 'line' | 'dot' | 'outlier';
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
      <svg width={20} height={12} viewBox="0 0 20 12" aria-hidden="true">
        {shape === 'dot' ? (
          <circle
            cx={10}
            cy={6}
            r={3.8}
            fill={color}
            stroke={SVG_TOKENS.paper}
            strokeWidth={1.2}
          />
        ) : shape === 'outlier' ? (
          <g>
            <circle
              cx={10}
              cy={6}
              r={5.2}
              fill="none"
              stroke={SVG_TOKENS.warn}
              strokeWidth={1.3}
              strokeDasharray="2 1.5"
            />
            <polygon points="10,2 14,6 10,10 6,6" fill={SVG_TOKENS.warn} />
          </g>
        ) : (
          <line
            x1={1}
            y1={6}
            x2={19}
            y2={6}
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

const SCATTER_WIDTH = 420;
const SCATTER_HEIGHT = 310;
const SCATTER_MARGIN = { top: 18, right: 20, bottom: 44, left: 48 } as const;
const X_DOMAIN: readonly [number, number] = [-0.4, 5.4];
const X_TICKS: readonly number[] = [0, 1, 2, 3, 4, 5];

const PROJ_WIDTH = 340;
const PROJ_HEIGHT = 310;

function LeastSquaresProjLab(props: LeastSquaresProjProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialState(props), [props]);
  const [state, setState, resetState] = useSyncedProps<LeastSquaresState>(initialState);

  const uid = useId().replace(/:/g, '');
  const scatterClipId = `lsp-scatter-clip-${uid}`;
  const arrowResId = `lsp-arrow-res-${uid}`;
  const arrowOptId = `lsp-arrow-opt-${uid}`;
  const arrowParId = `lsp-arrow-par-${uid}`;

  const analysis = useMemo(() => analyzeLeastSquares(state), [state]);
  const regimeView = useMemo(() => getRegimePresentation(analysis), [analysis]);

  const isDefaultState = useMemo(
    () => statesEqual(state, initialState),
    [state, initialState],
  );

  const { yDomain, yTicks } = useMemo(
    () => computeStableYDomain(analysis.points, analysis.optimal.optimalPredictions),
    [analysis.points, analysis.optimal.optimalPredictions],
  );

  const handleSelectPreset = (presetId: string) => {
    const parsed = leastSquaresPresetSchema.safeParse(presetId);
    if (!parsed.success) return;
    const presetDef = getPresetConfig(parsed.data);
    setState((prev) => ({
      ...prev,
      preset: parsed.data,
      slope: presetDef.params.slope,
      intercept: presetDef.params.intercept,
      noiseScale: presetDef.params.noiseScale,
    }));
  };

  const handleSnapToOptimal = () => {
    setState((prev) => ({
      ...prev,
      slope: analysis.optimal.slope,
      intercept: analysis.optimal.intercept,
    }));
  };

  const handleToggleOptimal = () => {
    setState((prev) => ({ ...prev, showOptimal: !prev.showOptimal }));
  };

  // Maior resíduo em módulo para receber rótulo direto sem poluição visual
  const largestResidualIdx = useMemo(() => {
    let bestIdx = 0;
    let bestAbs = -1;
    for (let i = 0; i < analysis.userResiduals.length; i += 1) {
      const a = Math.abs(analysis.userResiduals[i]);
      if (a > bestAbs) {
        bestAbs = a;
        bestIdx = i;
      }
    }
    return bestIdx;
  }, [analysis.userResiduals]);

  // Geometria fiel do triângulo de projeção em ℝ⁶: e = e* + e∥
  const projGeom = useMemo(() => {
    const baseY = 216;
    const optX = 170;
    const baseRef = Math.max(analysis.optimal.optimalResidualNorm * 2.15, 0.85);
    const denom = Math.max(analysis.userResidualNorm, baseRef);
    const scale = 128 / denom;

    const h = scale * analysis.optimal.optimalResidualNorm;
    const signedOffset =
      (state.slope - analysis.optimal.slope) * 2.5 +
      (state.intercept - analysis.optimal.intercept);
    const dirSign = signedOffset >= 0 ? -1 : 1;
    const dSigned = dirSign * scale * analysis.colSpaceComponentNorm;

    const userX = clampCoord(optX + dSigned, 38, PROJ_WIDTH - 38);
    const bY = clampCoord(baseY - h, 42, baseY);

    return { baseY, optX, userX, bY, h, dAbs: Math.abs(userX - optX) };
  }, [
    analysis.colSpaceComponentNorm,
    analysis.optimal.intercept,
    analysis.optimal.optimalResidualNorm,
    analysis.optimal.slope,
    analysis.userResidualNorm,
    state.intercept,
    state.slope,
  ]);

  const headerControls = (
    <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '8px' }}>
      <button
        type="button"
        className="wlab-preset-btn"
        aria-pressed={analysis.isExactOptimal}
        title="Resolve AᵀA x̂* = Aᵀb e ajusta inclinação e intercepto ao ótimo de Mínimos Quadrados Ordinários"
        onClick={handleSnapToOptimal}
      >
        Ajustar ao ótimo (MQO)
      </button>

      <button
        type="button"
        role="switch"
        aria-checked={state.showOptimal}
        className="wlab-preset-btn"
        style={
          state.showOptimal
            ? {
                backgroundColor: 'var(--accent-soft)',
                borderColor: 'var(--accent)',
                color: 'var(--accent)',
              }
            : undefined
        }
        onClick={handleToggleOptimal}
      >
        <svg width={26} height={15} viewBox="0 0 26 15" aria-hidden="true">
          <rect
            x={0.75}
            y={0.75}
            width={24.5}
            height={13.5}
            rx={6.75}
            fill={state.showOptimal ? 'var(--accent)' : 'var(--surface)'}
            stroke={state.showOptimal ? 'var(--accent)' : 'var(--border-strong)'}
            strokeWidth={1.25}
          />
          <circle
            cx={state.showOptimal ? 18.5 : 7.5}
            cy={7.5}
            r={4.3}
            fill={state.showOptimal ? 'var(--accent-ink)' : 'var(--muted)'}
          />
        </svg>
        <span>Mostrar reta ótima</span>
      </button>
    </div>
  );

  const sseTone = analysis.isNearOptimal
    ? analysis.hasOutlier
      ? 'warn'
      : 'ok'
    : 'accent';

  const angleTone =
    analysis.angleDeg === null || analysis.angleDeg >= 89.5 ? 'ok' : 'info';

  const normalEqTone =
    analysis.normalEqNorm <= EXACT_OPT_TOL
      ? 'ok'
      : analysis.isNearOptimal
        ? 'info'
        : 'warn';

  return (
    <LabShell
      ariaLabel="Laboratório interativo de projeção ortogonal e mínimos quadrados"
      title="Projeção Ortogonal e Ajuste por Mínimos Quadrados (MQO)"
      subtitle="Mova a reta b̂(t) = c + m·t sobre as leituras da malha de sensores e observe quando o vetor de resíduos e torna-se ortogonal ao espaço coluna C(A)."
      presets={LEAST_SQUARES_PRESETS}
      activePresetId={state.preset}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      headerExtra={headerControls}
      footer={
        <>
          Dica experimental: clique em <strong>Ajustar ao ótimo (MQO)</strong> para verificar{' '}
          <strong>∠(e, C(A)) = 90,0°</strong> e <strong>‖Aᵀe‖₂ = 0,00</strong> (Mínimos Quadrados
          Ordinários); depois teste <strong>Outlier extremo</strong> para ver como um único sensor
          defeituoso distorce a projeção na norma ℓ₂.
        </>
      }
    >
      <RegimeBanner tone={regimeView.tone} tag={regimeView.tag} meta={regimeView.meta}>
        {regimeView.text}
      </RegimeBanner>

      <KpiStrip ariaLabel="Indicadores de resíduo, ortogonalidade e equações normais">
        <KpiCard
          label="Soma quadrática ‖e‖₂²"
          value={formatAdaptivePt(analysis.userSse)}
          sublabel={`ótimo ‖e*‖₂² = ${formatAdaptivePt(analysis.optimal.optimalSse)}`}
          tone={sseTone}
        />
        <KpiCard
          label="Ângulo ∠(e, C(A))"
          value={
            analysis.angleDeg !== null ? `${formatPt(analysis.angleDeg, 1)}°` : 'e = 0'
          }
          sublabel={
            analysis.angleDeg === null
              ? 'ajuste exato (resíduo nulo)'
              : analysis.angleDeg >= 89.95
                ? 'e ⊥ C(A) no mínimo'
                : 'atinge 90,0° no ótimo'
          }
          tone={angleTone}
        />
        <KpiCard
          label="Ortogonalidade ‖Aᵀe‖₂"
          value={formatNearZeroPt(analysis.normalEqNorm)}
          sublabel={
            analysis.normalEqNorm <= EXACT_OPT_TOL
              ? 'equações normais Aᵀe = 0'
              : 'resíduo ainda projeta em C(A)'
          }
          tone={normalEqTone}
        />
        <KpiCard
          label="Ótimo MQO (m̂*; ĉ*)"
          value={`(${formatPt(analysis.optimal.slope, 2)}; ${formatPt(analysis.optimal.intercept, 2)})`}
          sublabel={`atual: (${formatPt(state.slope, 2)}; ${formatPt(state.intercept, 2)})`}
          tone={analysis.hasOutlier ? 'warn' : 'neutral'}
        />
      </KpiStrip>

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 300px), 1fr))',
          gap: '14px',
        }}
      >
        {/* Painel 1 — Dispersão dos sensores e segmentos verticais de resíduo */}
        <VizPanel
          title="Espaço dos Dados (tᵢ, bᵢ) e Resíduos Verticais"
          subtitle={`${formatLineFormula(state.intercept, state.slope)}${
            state.showOptimal
              ? ` · Ótima: ${formatLineFormula(analysis.optimal.intercept, analysis.optimal.slope)}`
              : ''
          }`}
          legend={
            <>
              <LegendSwatch color={CHART_COLORS[0]} shape="dot" label="Sensores (tᵢ, bᵢ)" />
              {analysis.hasOutlier && (
                <LegendSwatch color={SVG_TOKENS.warn} shape="outlier" label="Outlier" />
              )}
              <LegendSwatch color={CHART_COLORS[1]} label="Reta atual" />
              {state.showOptimal && (
                <LegendSwatch
                  color={CHART_COLORS[2]}
                  dash={CHART_DASH_PATTERNS[3]}
                  label="Reta ótima"
                />
              )}
              <LegendSwatch
                color={CHART_COLORS[3]}
                dash={CHART_DASH_PATTERNS[1]}
                label="Resíduos eᵢ"
              />
            </>
          }
          caption="Cada segmento vertical tracejado mede o erro eᵢ = bᵢ − (c + m·tᵢ). Minimizar Σ eᵢ² equivale a projetar b ortogonalmente sobre C(A)."
        >
          <SvgPlotFrame
            ariaLabel={`Dispersão dos 6 sensores com reta atual ${formatLineFormula(state.intercept, state.slope)} e resíduos verticais`}
            width={SCATTER_WIDTH}
            height={SCATTER_HEIGHT}
            margin={SCATTER_MARGIN}
            xDomain={X_DOMAIN}
            yDomain={yDomain}
            xTicks={X_TICKS}
            yTicks={yTicks}
            formatXTick={formatTickInt}
            formatYTick={formatTickInt}
            xLabel="Posição do sensor t"
            yLabel="Leitura b(t)"
          >
            {({ innerWidth, innerHeight, xScale, yScale }) => {
              const xLeft = X_DOMAIN[0];
              const xRight = X_DOMAIN[1];

              const userYLeft = state.intercept + state.slope * xLeft;
              const userYRight = state.intercept + state.slope * xRight;
              const optYLeft = analysis.optimal.intercept + analysis.optimal.slope * xLeft;
              const optYRight = analysis.optimal.intercept + analysis.optimal.slope * xRight;

              // Rótulo direto no maior resíduo para evitar split-attention
              const maxPt = analysis.points[largestResidualIdx];
              const maxPred = analysis.userPredictions[largestResidualIdx];
              const maxRes = analysis.userResiduals[largestResidualIdx];
              const showResLabel = Math.abs(maxRes) >= 0.25;
              const resMidY = yScale((maxPt.b + maxPred) / 2);
              const resLabelX = clampCoord(
                xScale(maxPt.t) + (maxPt.t >= 4 ? -12 : 12),
                24,
                innerWidth - 24,
              );

              // Posição dos rótulos diretos das retas (próximo à extremidade direita)
              const userLabelX = xScale(4.65);
              const userLabelY = clampCoord(
                yScale(state.intercept + state.slope * 4.65) - 10,
                16,
                innerHeight - 10,
              );
              const optLabelX = xScale(0.35);
              const optLabelY = clampCoord(
                yScale(analysis.optimal.intercept + analysis.optimal.slope * 0.35) + 16,
                18,
                innerHeight - 10,
              );

              return (
                <>
                  <defs>
                    <clipPath id={scatterClipId}>
                      <rect x={0} y={0} width={innerWidth} height={innerHeight} />
                    </clipPath>
                  </defs>

                  <g clipPath={`url(#${scatterClipId})`}>
                    {/* Segmentos verticais de resíduo eᵢ (magenta tracejado) */}
                    {analysis.points.map((pt, idx) => {
                      const px = xScale(pt.t);
                      const pyData = yScale(pt.b);
                      const pyPred = yScale(analysis.userPredictions[idx]);
                      if (Math.abs(pyData - pyPred) < 0.8) return null;
                      return (
                        <g key={`res-${pt.index}`}>
                          <line
                            x1={px}
                            y1={pyPred}
                            x2={px}
                            y2={pyData}
                            stroke={CHART_COLORS[3]}
                            strokeWidth={2}
                            strokeDasharray={CHART_DASH_PATTERNS[1]}
                          />
                          <circle
                            cx={px}
                            cy={pyPred}
                            r={2.5}
                            fill={SVG_TOKENS.paper}
                            stroke={CHART_COLORS[3]}
                            strokeWidth={1.5}
                          />
                        </g>
                      );
                    })}

                    {/* Reta ótima MQO (verde-azulado ponto-traço) */}
                    {state.showOptimal && (
                      <line
                        x1={xScale(xLeft)}
                        y1={yScale(optYLeft)}
                        x2={xScale(xRight)}
                        y2={yScale(optYRight)}
                        stroke={CHART_COLORS[2]}
                        strokeWidth={2.5}
                        strokeDasharray={CHART_DASH_PATTERNS[3]}
                      />
                    )}

                    {/* Reta controlada pelo usuário (âmbar contínua) */}
                    <line
                      x1={xScale(xLeft)}
                      y1={yScale(userYLeft)}
                      x2={xScale(xRight)}
                      y2={yScale(userYRight)}
                      stroke={CHART_COLORS[1]}
                      strokeWidth={2.6}
                    />

                    {/* Pontos dos sensores (azul Okabe-Ito; losango + halo se outlier) */}
                    {analysis.points.map((pt) => {
                      const px = xScale(pt.t);
                      const py = yScale(pt.b);
                      if (pt.isOutlier) {
                        return (
                          <g key={`pt-${pt.index}`}>
                            <circle
                              cx={px}
                              cy={py}
                              r={10}
                              fill={SVG_TOKENS.warn}
                              fillOpacity={0.14}
                              stroke={SVG_TOKENS.warn}
                              strokeWidth={1.4}
                              strokeDasharray="3 2"
                            />
                            <polygon
                              points={`${px},${py - 5.8} ${px + 5.8},${py} ${px},${py + 5.8} ${px - 5.8},${py}`}
                              fill={SVG_TOKENS.warn}
                              stroke={SVG_TOKENS.paper}
                              strokeWidth={1.5}
                            />
                          </g>
                        );
                      }
                      return (
                        <circle
                          key={`pt-${pt.index}`}
                          cx={px}
                          cy={py}
                          r={4.8}
                          fill={CHART_COLORS[0]}
                          stroke={SVG_TOKENS.paper}
                          strokeWidth={1.6}
                        />
                      );
                    })}
                  </g>

                  {/* Rótulo direto do outlier quando presente */}
                  {analysis.hasOutlier && (
                    <text
                      x={clampCoord(xScale(analysis.points[OUTLIER_INDEX].t) - 10, 44, innerWidth - 10)}
                      y={clampCoord(yScale(analysis.points[OUTLIER_INDEX].b) + 20, 18, innerHeight - 6)}
                      textAnchor="end"
                      fill={SVG_TOKENS.warn}
                      fontSize={11}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontSans}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.5}
                    >
                      Outlier (t = 5)
                    </text>
                  )}

                  {/* Rótulo direto do maior resíduo */}
                  {showResLabel && (
                    <text
                      x={resLabelX}
                      y={clampCoord(resMidY + 4, 16, innerHeight - 8)}
                      textAnchor={maxPt.t >= 4 ? 'end' : 'start'}
                      fill={CHART_COLORS[3]}
                      fontSize={11}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontMono}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.5}
                    >
                      e{maxPt.index + 1} = {formatSignedPt(maxRes, 2)}
                    </text>
                  )}

                  {/* Rótulo direto da reta do usuário */}
                  <text
                    x={clampCoord(userLabelX, 24, innerWidth - 18)}
                    y={userLabelY}
                    textAnchor="end"
                    fill={CHART_COLORS[1]}
                    fontSize={11}
                    fontWeight={700}
                    fontFamily={SVG_TOKENS.fontSans}
                    paintOrder="stroke"
                    stroke={SVG_TOKENS.paper}
                    strokeWidth={3.5}
                  >
                    b̂(t)
                  </text>

                  {/* Rótulo direto da reta ótima */}
                  {state.showOptimal && (
                    <text
                      x={clampCoord(optLabelX, 18, innerWidth - 28)}
                      y={optLabelY}
                      textAnchor="start"
                      fill={CHART_COLORS[2]}
                      fontSize={11}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontSans}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.5}
                    >
                      Ótima
                    </text>
                  )}
                </>
              );
            }}
          </SvgPlotFrame>
        </VizPanel>

        {/* Painel 2 — Geometria de Projeção Ortogonal em ℝ⁶ (Pitágoras e ângulo ∠(e, C(A))) */}
        <VizPanel
          title="Geometria em ℝ⁶: Projeção em C(A)"
          subtitle={`Pitágoras: ‖e‖₂² = ${formatAdaptivePt(analysis.optimal.optimalSse)} + ${formatAdaptivePt(analysis.colSpaceComponentSq)}`}
          legend={
            <>
              <LegendSwatch color={CHART_COLORS[2]} dash={CHART_DASH_PATTERNS[3]} label="e* ⊥ C(A)" />
              <LegendSwatch color={CHART_COLORS[3]} dash={CHART_DASH_PATTERNS[1]} label="e = b − Ax" />
            </>
          }
          caption="Ao aproximar Ax de p* = Ax̂*, a componente paralela A(x̂* − x) encolhe a zero e o ângulo ∠(e, C(A)) fecha exatamente em 90,0°."
        >
          <svg
            viewBox={`0 0 ${PROJ_WIDTH} ${PROJ_HEIGHT}`}
            className="wlab-viz-svg"
            role="img"
            aria-label={`Triângulo ortogonal de projeção em R6: ângulo entre resíduo e espaço coluna igual a ${
              analysis.angleDeg !== null ? `${formatPt(analysis.angleDeg, 1)} graus` : 'resíduo nulo'
            }`}
          >
            <defs>
              <marker
                id={arrowResId}
                viewBox="0 0 10 10"
                refX={8.5}
                refY={5}
                markerWidth={6}
                markerHeight={6}
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill={CHART_COLORS[3]} />
              </marker>
              <marker
                id={arrowOptId}
                viewBox="0 0 10 10"
                refX={8.5}
                refY={5}
                markerWidth={6}
                markerHeight={6}
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill={CHART_COLORS[2]} />
              </marker>
              <marker
                id={arrowParId}
                viewBox="0 0 10 10"
                refX={8.5}
                refY={5}
                markerWidth={5.5}
                markerHeight={5.5}
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill={CHART_COLORS[1]} />
              </marker>
            </defs>

            {/* Plano estilizado do subespaço coluna C(A) = span(1, t) */}
            <polygon
              points={`22,${projGeom.baseY + 26} 62,${projGeom.baseY - 14} ${PROJ_WIDTH - 20},${projGeom.baseY - 14} ${PROJ_WIDTH - 58},${projGeom.baseY + 26}`}
              fill={CHART_COLORS[0]}
              fillOpacity={0.08}
              stroke={SVG_TOKENS.line}
              strokeWidth={1.2}
            />

            {/* Eixo do subespaço C(A) */}
            <line
              x1={32}
              y1={projGeom.baseY}
              x2={PROJ_WIDTH - 30}
              y2={projGeom.baseY}
              stroke={SVG_TOKENS.borderStrong}
              strokeWidth={1.6}
            />

            <text
              x={PROJ_WIDTH - 24}
              y={projGeom.baseY + 42}
              textAnchor="end"
              fill={CHART_COLORS[0]}
              fontSize={11}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontSans}
            >
              C(A) = span(1, t)
            </text>

            {/* Sombra do triângulo retângulo quando não está no ótimo */}
            {projGeom.dAbs > 2 && projGeom.h > 2 && (
              <polygon
                points={`${projGeom.userX},${projGeom.baseY} ${projGeom.optX},${projGeom.baseY} ${projGeom.optX},${projGeom.bY}`}
                fill={CHART_COLORS[3]}
                fillOpacity={0.09}
                stroke="none"
              />
            )}

            {/* Marcador de ângulo reto (90°) em p* */}
            {projGeom.h > 14 && (
              <path
                d={
                  projGeom.userX <= projGeom.optX
                    ? `M ${projGeom.optX - 11},${projGeom.baseY} L ${projGeom.optX - 11},${projGeom.baseY - 11} L ${projGeom.optX},${projGeom.baseY - 11}`
                    : `M ${projGeom.optX + 11},${projGeom.baseY} L ${projGeom.optX + 11},${projGeom.baseY - 11} L ${projGeom.optX},${projGeom.baseY - 11}`
                }
                fill="none"
                stroke={CHART_COLORS[2]}
                strokeWidth={1.5}
              />
            )}

            {/* Componente paralela em C(A): A(x̂* − x) */}
            {projGeom.dAbs > 4 && (
              <line
                x1={projGeom.userX}
                y1={projGeom.baseY}
                x2={projGeom.optX}
                y2={projGeom.baseY}
                stroke={CHART_COLORS[1]}
                strokeWidth={2.5}
                markerEnd={`url(#${arrowParId})`}
              />
            )}

            {/* Resíduo ótimo e* = b − p* (perpendicular a C(A)) */}
            {projGeom.h > 3 && (
              <line
                x1={projGeom.optX}
                y1={projGeom.baseY}
                x2={projGeom.optX}
                y2={projGeom.bY}
                stroke={CHART_COLORS[2]}
                strokeWidth={2.5}
                strokeDasharray={CHART_DASH_PATTERNS[3]}
                markerEnd={`url(#${arrowOptId})`}
              />
            )}

            {/* Resíduo atual e = b − Ax (hipotenusa) */}
            {(projGeom.dAbs > 3 || projGeom.h > 3) && (
              <line
                x1={projGeom.userX}
                y1={projGeom.baseY}
                x2={projGeom.optX}
                y2={projGeom.bY}
                stroke={CHART_COLORS[3]}
                strokeWidth={2.6}
                strokeDasharray={CHART_DASH_PATTERNS[1]}
                markerEnd={`url(#${arrowResId})`}
              />
            )}

            {/* Arco do ângulo θ = ∠(e, C(A)) em p = Ax */}
            {projGeom.dAbs > 18 && projGeom.h > 8 && (() => {
              const r = Math.min(26, projGeom.dAbs * 0.55);
              const goingRight = projGeom.optX > projGeom.userX;
              const startX = projGeom.userX + (goingRight ? r : -r);
              const startY = projGeom.baseY;
              const dx = projGeom.optX - projGeom.userX;
              const dy = projGeom.bY - projGeom.baseY;
              const len = Math.hypot(dx, dy) || 1;
              const endX = projGeom.userX + (dx / len) * r;
              const endY = projGeom.baseY + (dy / len) * r;
              const sweepFlag = goingRight ? 0 : 1;
              return (
                <path
                  d={`M ${startX},${startY} A ${r},${r} 0 0 ${sweepFlag} ${endX},${endY}`}
                  fill="none"
                  stroke={SVG_TOKENS.ink}
                  strokeWidth={1.5}
                />
              );
            })()}

            {/* Pontos p* = Ax̂*, p = Ax e b */}
            <circle
              cx={projGeom.optX}
              cy={projGeom.baseY}
              r={4.5}
              fill={CHART_COLORS[2]}
              stroke={SVG_TOKENS.paper}
              strokeWidth={1.5}
            />
            {projGeom.dAbs > 3 && (
              <circle
                cx={projGeom.userX}
                cy={projGeom.baseY}
                r={4.5}
                fill={CHART_COLORS[1]}
                stroke={SVG_TOKENS.paper}
                strokeWidth={1.5}
              />
            )}
            <circle
              cx={projGeom.optX}
              cy={projGeom.bY}
              r={5}
              fill={CHART_COLORS[0]}
              stroke={SVG_TOKENS.paper}
              strokeWidth={1.6}
            />

            {/* Rótulos diretos (todos >= 11px) */}
            <text
              x={projGeom.optX}
              y={projGeom.bY - 12}
              textAnchor="middle"
              fill={CHART_COLORS[0]}
              fontSize={12}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontSans}
            >
              b ∈ ℝ⁶
            </text>

            <text
              x={projGeom.optX}
              y={projGeom.baseY + 20}
              textAnchor="middle"
              fill={CHART_COLORS[2]}
              fontSize={11.5}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontSans}
            >
              p* = Ax̂*
            </text>

            {projGeom.dAbs > 42 && (
              <text
                x={clampCoord(projGeom.userX, 26, PROJ_WIDTH - 26)}
                y={projGeom.baseY + 20}
                textAnchor="middle"
                fill={CHART_COLORS[1]}
                fontSize={11.5}
                fontWeight={700}
                fontFamily={SVG_TOKENS.fontSans}
              >
                Ax
              </text>
            )}

            {/* Rótulo de e* */}
            {projGeom.h > 22 && (
              <text
                x={projGeom.optX + (projGeom.userX <= projGeom.optX ? 12 : -12)}
                y={(projGeom.baseY + projGeom.bY) / 2 + 4}
                textAnchor={projGeom.userX <= projGeom.optX ? 'start' : 'end'}
                fill={CHART_COLORS[2]}
                fontSize={11}
                fontWeight={700}
                fontFamily={SVG_TOKENS.fontMono}
              >
                ‖e*‖₂ = {formatAdaptivePt(analysis.optimal.optimalResidualNorm)}
              </text>
            )}

            {/* Rótulo da hipotenusa e */}
            {projGeom.dAbs > 26 && (
              <text
                x={clampCoord(
                  (projGeom.userX + projGeom.optX) / 2,
                  58,
                  PROJ_WIDTH - 58,
                )}
                y={clampCoord((projGeom.baseY + projGeom.bY) / 2 - 14, 24, projGeom.baseY - 18)}
                textAnchor="middle"
                fill={CHART_COLORS[3]}
                fontSize={11}
                fontWeight={700}
                fontFamily={SVG_TOKENS.fontMono}
                paintOrder="stroke"
                stroke={SVG_TOKENS.paper}
                strokeWidth={3.5}
              >
                ‖e‖₂ = {formatAdaptivePt(analysis.userResidualNorm)}
              </text>
            )}

            {/* Leitura do ângulo no rodapé do diagrama */}
            <text
              x={PROJ_WIDTH / 2}
              y={PROJ_HEIGHT - 14}
              textAnchor="middle"
              fill={SVG_TOKENS.ink}
              fontSize={11.5}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontMono}
            >
              {analysis.angleDeg !== null
                ? `θ = ∠(e, C(A)) = ${formatPt(analysis.angleDeg, 1)}°`
                : 'e = 0 (b ∈ C(A), ajuste exato)'}
            </text>
          </svg>
        </VizPanel>
      </div>

      {/* 3 Sliders de parâmetros */}
      <ControlsGrid cols={3}>
        <ParamSlider
          label="Inclinação m"
          value={state.slope}
          min={-3}
          max={5}
          step={0.02}
          decimals={2}
          showBounds
          onChange={(slope) => setState((prev) => ({ ...prev, slope }))}
        />
        <ParamSlider
          label="Intercepto c"
          value={state.intercept}
          min={-4}
          max={4}
          step={0.02}
          decimals={2}
          showBounds
          onChange={(intercept) => setState((prev) => ({ ...prev, intercept }))}
        />
        <ParamSlider
          label="Ruído dos sensores σ"
          value={state.noiseScale}
          min={0}
          max={2}
          step={0.05}
          decimals={2}
          showBounds
          onChange={(noiseScale) => setState((prev) => ({ ...prev, noiseScale }))}
        />
      </ControlsGrid>
    </LabShell>
  );
}

export const leastSquaresProjWidget: WidgetDefinition<LeastSquaresProjProps> = {
  id: 'least-squares-proj',
  bookSlug: 'algebra-linear',
  kind: 'interactive_lab',
  title: 'Projeção Ortogonal e Mínimos Quadrados (Ajuste Linear)',
  propsSchema: leastSquaresProjPropsSchema,
  defaultProps: DEFAULT_LEAST_SQUARES_PROPS,
  Component: LeastSquaresProjLab,
};
