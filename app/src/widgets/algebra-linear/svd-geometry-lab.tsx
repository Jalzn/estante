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
  formatPctPt,
  formatPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const SVD_STAGE_IDS = ['original', 'vt', 'sigma', 'u', 'rank1'] as const;
export type SvdStageId = (typeof SVD_STAGE_IDS)[number];
export const svdStageSchema = z.enum(SVD_STAGE_IDS);

export const SVD_PRESET_IDS = [
  'elipse-geral',
  'quase-singular',
  'ortogonal',
  'simetrica',
] as const;
export type SvdPresetId = (typeof SVD_PRESET_IDS)[number];
export const svdPresetSchema = z.enum(SVD_PRESET_IDS);

export const svdGeometryLabPropsSchema = z
  .object({
    a: z.number().finite().min(-4).max(4).optional(),
    b: z.number().finite().min(-4).max(4).optional(),
    c: z.number().finite().min(-4).max(4).optional(),
    d: z.number().finite().min(-4).max(4).optional(),
    stage: svdStageSchema.optional(),
    preset: svdPresetSchema.optional(),
  })
  .strict();

export type SvdGeometryLabProps = z.infer<typeof svdGeometryLabPropsSchema>;

export interface Matrix2x2 {
  a: number;
  b: number;
  c: number;
  d: number;
}

export type Vec2 = [number, number];
export type Mat2Tuple = [[number, number], [number, number]];

export interface SvdGeometryLabState extends Matrix2x2 {
  stage: SvdStageId;
}

export interface SvdPresetDefinition extends LabPresetItem {
  id: SvdPresetId;
  matrix: Matrix2x2;
}

export interface SvdStageDefinition {
  id: SvdStageId;
  label: string;
  shortFormula: string;
  description: string;
}

export const SVD_PRESETS: readonly SvdPresetDefinition[] = [
  {
    id: 'elipse-geral',
    label: 'Elipse geral',
    title: 'Matriz assimétrica bem condicionada: o círculo S¹ vira uma elipse rotacionada com semi-eixos σ₁ e σ₂',
    matrix: { a: 2, b: 1, c: 0.5, d: 1.5 },
  },
  {
    id: 'quase-singular',
    label: 'Quase singular (alto κ₂)',
    title: 'Alto número de condição (κ₂ > 45): σ₁ ≫ σ₂ achata a elipse quase em um segmento e posto 1 captura >99% da energia',
    matrix: { a: 2, b: 1.9, c: 1, d: 1.05 },
  },
  {
    id: 'ortogonal',
    label: 'Matriz ortogonal (κ₂ = 1)',
    title: 'Rotação ortogonal pura (σ₁ = σ₂ = 1): preserva comprimentos e transforma o círculo unitário nele mesmo',
    matrix: { a: 0.6, b: -0.8, c: 0.8, d: 0.6 },
  },
  {
    id: 'simetrica',
    label: 'Simétrica (U = V)',
    title: 'Matriz simétrica definida positiva: os vetores singulares direitos e esquerdos coincidem (U = V)',
    matrix: { a: 2.5, b: 1, c: 1, d: 1.5 },
  },
] as const;

export const SVD_STAGES: readonly SvdStageDefinition[] = [
  {
    id: 'original',
    label: 'Original S¹',
    shortFormula: 'I₂ · S¹',
    description:
      'Círculo unitário S¹ no domínio com a base ortonormal direita {v₁, v₂} que permanecerá ortogonal após a ação de A.',
  },
  {
    id: 'vt',
    label: '1. Rotação Vᵀ',
    shortFormula: 'Vᵀ · S¹',
    description:
      'Rotação ortogonal Vᵀ: alinha v₁ ao eixo x (e₁) e v₂ ao eixo y (e₂) sem alterar raios nem ângulos.',
  },
  {
    id: 'sigma',
    label: '2. Escala Σ',
    shortFormula: 'ΣVᵀ · S¹',
    description:
      'Escalonamento diagonal Σ: estica ou comprime os eixos canônicos pelos valores singulares σ₁ e σ₂.',
  },
  {
    id: 'u',
    label: '3. Rotação U (= A)',
    shortFormula: 'UΣVᵀ · S¹ = A(S¹)',
    description:
      'Transformação ortogonal final U: posiciona os semi-eixos ortogonais σ₁u₁ e σ₂u₂ na elipse completa A(S¹).',
  },
  {
    id: 'rank1',
    label: 'Truncamento Posto 1 (A₁)',
    shortFormula: 'A₁ = σ₁u₁v₁ᵀ',
    description:
      'Aproximação ótima de posto 1 (Eckart–Young–Mirsky): descarta σ₂u₂v₂ᵀ, colapsando A(S¹) sobre o eixo maior com erro máximo σ₂.',
  },
] as const;

export const DEFAULT_SVD_GEOMETRY_PROPS: SvdGeometryLabProps = {
  a: 2,
  b: 1,
  c: 0.5,
  d: 1.5,
  stage: 'u',
  preset: 'elipse-geral',
};

export type SvdRegime = 'bem-condicionada' | 'isometria' | 'mal-condicionada' | 'singular';

export interface Svd2x2Result {
  matrix: Matrix2x2;
  U: Mat2Tuple;
  V: Mat2Tuple;
  u1: Vec2;
  u2: Vec2;
  v1: Vec2;
  v2: Vec2;
  sigma1: number;
  sigma2: number;
  det: number;
  detU: 1 | -1;
  detV: 1;
  thetaRad: number;
  phiRad: number;
  rank: 0 | 1 | 2;
  frobeniusNorm: number;
  frobeniusNormSq: number;
  conditionNumber: number;
  rank1Matrix: Matrix2x2;
  rank1EnergyRatio: number;
  rank1FrobeniusError: number;
  rank1SpectralError: number;
  isIsometry: boolean;
  isSymmetric: boolean;
  uEqualsV: boolean;
  regime: SvdRegime;
}

const ZERO_TOL = 1e-10;
const SINGULAR_RATIO_TOL = 1e-9;
const EXACT_ZERO_RATIO_TOL = 1e-14;
const ISOMETRY_TOL = 1e-3;
const ILL_CONDITIONED_KAPPA = 15;

export function getPresetMatrix(id: SvdPresetId): Matrix2x2 {
  const found = SVD_PRESETS.find((item) => item.id === id);
  return found ? { ...found.matrix } : { ...SVD_PRESETS[0].matrix };
}

export function resolveInitialState(props: SvdGeometryLabProps): SvdGeometryLabState {
  const base = getPresetMatrix(props.preset ?? 'elipse-geral');
  return {
    a: props.a ?? base.a,
    b: props.b ?? base.b,
    c: props.c ?? base.c,
    d: props.d ?? base.d,
    stage: props.stage ?? 'u',
  };
}

export function matrixEqual(m1: Matrix2x2, m2: Matrix2x2, tol = 1e-9): boolean {
  return (
    Math.abs(m1.a - m2.a) <= tol &&
    Math.abs(m1.b - m2.b) <= tol &&
    Math.abs(m1.c - m2.c) <= tol &&
    Math.abs(m1.d - m2.d) <= tol
  );
}

export function stateEqual(s1: SvdGeometryLabState, s2: SvdGeometryLabState): boolean {
  return matrixEqual(s1, s2) && s1.stage === s2.stage;
}

export function findMatchingPreset(matrix: Matrix2x2): SvdPresetId | null {
  for (const preset of SVD_PRESETS) {
    if (matrixEqual(matrix, preset.matrix)) {
      return preset.id;
    }
  }
  return null;
}

export function applyMatrix2x2(matrix: Matrix2x2, point: readonly [number, number]): Vec2 {
  const [x, y] = point;
  const rx = matrix.a * x + matrix.b * y;
  const ry = matrix.c * x + matrix.d * y;
  return [rx === 0 ? 0 : rx, ry === 0 ? 0 : ry];
}

export function multiplyMat2(m1: Mat2Tuple, m2: Mat2Tuple): Mat2Tuple {
  return [
    [
      m1[0][0] * m2[0][0] + m1[0][1] * m2[1][0],
      m1[0][0] * m2[0][1] + m1[0][1] * m2[1][1],
    ],
    [
      m1[1][0] * m2[0][0] + m1[1][1] * m2[1][0],
      m1[1][0] * m2[0][1] + m1[1][1] * m2[1][1],
    ],
  ];
}

export function transposeMat2(m: Mat2Tuple): Mat2Tuple {
  return [
    [m[0][0], m[1][0]],
    [m[0][1], m[1][1]],
  ];
}

export function matrixToTuple(m: Matrix2x2): Mat2Tuple {
  return [
    [m.a, m.b],
    [m.c, m.d],
  ];
}

export function frobeniusNormDiff(m1: Mat2Tuple, m2: Mat2Tuple): number {
  const d00 = m1[0][0] - m2[0][0];
  const d01 = m1[0][1] - m2[0][1];
  const d10 = m1[1][0] - m2[1][0];
  const d11 = m1[1][1] - m2[1][1];
  return Math.hypot(d00, d01, d10, d11);
}

function cleanZero(val: number): number {
  return Math.abs(val) < 1e-15 ? 0 : val;
}

/**
 * Calcula a Decomposição em Valores Singulares (SVD) analítica exata de uma matriz 2×2
 * A = U Σ Vᵀ usando a parametrização ortogonal de Blinn (evita perda de precisão de AᵀA).
 *
 * Garantias:
 * - UᵀU = I₂, VᵀV = I₂, det(V) = +1
 * - σ₁ ≥ σ₂ ≥ 0
 * - ‖U Σ Vᵀ − A‖_F < 10⁻¹¹ em toda matriz finita 2×2
 * - A₁ = σ₁ u₁ v₁ᵀ satisfaz ‖A − A₁‖_F = ‖A − A₁‖₂ = σ₂
 * - Para matrizes simétricas definidas positivas, U = V exatamente.
 */
export function computeSvd2x2(matrix: Matrix2x2): Svd2x2Result {
  const { a, b, c, d } = matrix;
  const det = a * d - b * c;
  const frobSq = a * a + b * b + c * c + d * d;
  const frob = Math.sqrt(frobSq);
  const isSymmetric = Math.abs(b - c) <= 1e-9;

  // Caso degenerado: matriz nula (posto 0)
  if (frob <= ZERO_TOL) {
    const I: Mat2Tuple = [
      [1, 0],
      [0, 1],
    ];
    return {
      matrix: { a, b, c, d },
      U: I,
      V: I,
      u1: [1, 0],
      u2: [0, 1],
      v1: [1, 0],
      v2: [0, 1],
      sigma1: 0,
      sigma2: 0,
      det: 0,
      detU: 1,
      detV: 1,
      thetaRad: 0,
      phiRad: 0,
      rank: 0,
      frobeniusNorm: 0,
      frobeniusNormSq: 0,
      conditionNumber: Number.POSITIVE_INFINITY,
      rank1Matrix: { a: 0, b: 0, c: 0, d: 0 },
      rank1EnergyRatio: 0,
      rank1FrobeniusError: 0,
      rank1SpectralError: 0,
      isIsometry: false,
      isSymmetric: true,
      uEqualsV: true,
      regime: 'singular',
    };
  }

  // Decomposição em parte rotacional (E, H) e parte reflexiva (F, G)
  const E = (a + d) / 2;
  const F = (a - d) / 2;
  const G = (c + b) / 2;
  const H = (c - b) / 2;

  const Q = Math.hypot(E, H);
  const R = Math.hypot(F, G);

  const sigma1 = Q + R;
  // (Q - R) = (Q² - R²) / (Q + R) = det(A) / σ₁ evita cancelamento catastrófico
  const signedSigma2 = sigma1 > 0 ? det / sigma1 : 0;
  const rawAbsSigma2 = Math.abs(signedSigma2);
  const isExactZeroSigma2 = rawAbsSigma2 <= EXACT_ZERO_RATIO_TOL * sigma1;
  const sigma2 = isExactZeroSigma2 ? 0 : rawAbsSigma2;
  const flipU2 = !isExactZeroSigma2 && signedSigma2 < 0;

  let phiRad: number;
  let thetaRad: number;

  if (R <= EXACT_ZERO_RATIO_TOL * sigma1) {
    // Rotação escalada (σ R(a₂)): escolher V = I₂ e U = R(a₂)
    phiRad = Math.atan2(H, E);
    thetaRad = 0;
  } else if (Q <= EXACT_ZERO_RATIO_TOL * sigma1) {
    // Reflexão escalada: escolher φ = θ = a₁ / 2 e sinal negativo na 2.ª coluna de U
    const a1 = Math.atan2(G, F);
    phiRad = a1 / 2;
    thetaRad = a1 / 2;
  } else {
    const a2 = Math.atan2(H, E);
    const a1 = Math.atan2(G, F);
    phiRad = (a1 + a2) / 2;
    thetaRad = (a1 - a2) / 2;
  }

  const cosPhi = Math.cos(phiRad);
  const sinPhi = Math.sin(phiRad);
  const cosTheta = Math.cos(thetaRad);
  const sinTheta = Math.sin(thetaRad);

  const u1: Vec2 = [cleanZero(cosPhi), cleanZero(sinPhi)];
  const u2: Vec2 = flipU2
    ? [cleanZero(sinPhi), cleanZero(-cosPhi)]
    : [cleanZero(-sinPhi), cleanZero(cosPhi)];

  const v1: Vec2 = [cleanZero(cosTheta), cleanZero(sinTheta)];
  const v2: Vec2 = [cleanZero(-sinTheta), cleanZero(cosTheta)];

  const U: Mat2Tuple = [
    [u1[0], u2[0]],
    [u1[1], u2[1]],
  ];
  const V: Mat2Tuple = [
    [v1[0], v2[0]],
    [v1[1], v2[1]],
  ];

  const rank: 0 | 1 | 2 = sigma2 / sigma1 <= SINGULAR_RATIO_TOL ? 1 : 2;
  const conditionNumber = rank === 2 ? sigma1 / sigma2 : Number.POSITIVE_INFINITY;

  // Aproximação ótima de posto 1: A₁ = σ₁ u₁ v₁ᵀ
  const rank1Matrix: Matrix2x2 = {
    a: cleanZero(sigma1 * u1[0] * v1[0]),
    b: cleanZero(sigma1 * u1[0] * v1[1]),
    c: cleanZero(sigma1 * u1[1] * v1[0]),
    d: cleanZero(sigma1 * u1[1] * v1[1]),
  };

  const sigma1Sq = sigma1 * sigma1;
  const sigma2Sq = sigma2 * sigma2;
  const totalEnergy = sigma1Sq + sigma2Sq;
  const rank1EnergyRatio = totalEnergy > 0 ? sigma1Sq / totalEnergy : 0;

  // Erro de Eckart–Young–Mirsky (idêntico em Frobenius e norma espectral para 2×2 → posto 1)
  const rank1FrobeniusError = sigma2;
  const rank1SpectralError = sigma2;

  const isIsometry =
    rank === 2 &&
    Math.abs(sigma1 - 1) <= ISOMETRY_TOL &&
    Math.abs(sigma2 - 1) <= ISOMETRY_TOL;

  const uEqualsV = frobeniusNormDiff(U, V) <= 1e-9;

  let regime: SvdRegime;
  if (rank < 2) {
    regime = 'singular';
  } else if (conditionNumber > ILL_CONDITIONED_KAPPA) {
    regime = 'mal-condicionada';
  } else if (isIsometry) {
    regime = 'isometria';
  } else {
    regime = 'bem-condicionada';
  }

  return {
    matrix: { a, b, c, d },
    U,
    V,
    u1,
    u2,
    v1,
    v2,
    sigma1,
    sigma2,
    det: Math.abs(det) < ZERO_TOL ? 0 : det,
    detU: flipU2 ? -1 : 1,
    detV: 1,
    thetaRad,
    phiRad,
    rank,
    frobeniusNorm: frob,
    frobeniusNormSq: frobSq,
    conditionNumber,
    rank1Matrix,
    rank1EnergyRatio,
    rank1FrobeniusError,
    rank1SpectralError,
    isIsometry,
    isSymmetric,
    uEqualsV,
    regime,
  };
}

/**
 * Retorna a matriz 2×2 acumulada correspondente ao estágio selecionado da SVD.
 */
export function getStageMatrix(svd: Svd2x2Result, stage: SvdStageId): Matrix2x2 {
  const { v1, v2, sigma1, sigma2, matrix, rank1Matrix } = svd;
  switch (stage) {
    case 'original':
      return { a: 1, b: 0, c: 0, d: 1 };
    case 'vt':
      return { a: v1[0], b: v1[1], c: v2[0], d: v2[1] };
    case 'sigma':
      return {
        a: sigma1 * v1[0],
        b: sigma1 * v1[1],
        c: sigma2 * v2[0],
        d: sigma2 * v2[1],
      };
    case 'u':
      return matrix;
    case 'rank1':
      return rank1Matrix;
  }
}

export function sampleUnitCircleImage(matrix: Matrix2x2, segments = 96): Vec2[] {
  const steps = Math.max(8, Math.trunc(segments));
  const points: Vec2[] = [];
  for (let i = 0; i <= steps; i += 1) {
    const theta = (2 * Math.PI * i) / steps;
    points.push(applyMatrix2x2(matrix, [Math.cos(theta), Math.sin(theta)]));
  }
  return points;
}

function niceBound(raw: number): number {
  const candidates = [2, 3, 4, 5, 6, 8];
  for (const c of candidates) {
    if (raw <= c) {
      return c;
    }
  }
  return 8;
}

function ticksForBound(bound: number): number[] {
  if (bound === 2) return [-2, -1, 0, 1, 2];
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

function formatCondPt(kappa: number): string {
  if (!Number.isFinite(kappa)) return '∞';
  if (kappa >= 100) return formatPt(kappa, 0);
  if (kappa >= 10) return formatPt(kappa, 1);
  return formatPt(kappa, 2);
}

function formatEnergyPct(ratio: number, rank: 0 | 1 | 2): string {
  if (rank === 0) return '—';
  if (rank === 1) return formatPctPt(1, 1);
  if (ratio > 0.99 && ratio < 1 - 1e-9) {
    return formatPctPt(ratio, 2);
  }
  return formatPctPt(ratio, 1);
}

function formatCompactPt(value: number): string {
  if (Math.abs(value) < 1e-12) return '0';
  return Math.abs(value % 1) < 1e-9 ? formatPt(value, 0) : formatPt(value, 2);
}

function formatAngleDeg(rad: number): string {
  const deg = (rad * 180) / Math.PI;
  return `${formatPt(deg, 1)}°`;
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
    x: clampCoord(tipX + ux * radialPx + nx * tangentPx, 28, innerWidth - 28),
    y: clampCoord(tipY + uy * radialPx + ny * tangentPx, 16, innerHeight - 10),
  };
}

function getRegimePresentation(svd: Svd2x2Result): {
  tone: RegimeTone;
  tag: string;
  text: string;
  meta: string;
} {
  switch (svd.regime) {
    case 'singular':
      return {
        tone: 'danger',
        tag: svd.rank === 0 ? 'Singular · Matriz nula (posto 0)' : 'Singular · Posto 1 (σ₂ = 0)',
        text:
          svd.rank === 0
            ? 'Todos os valores singulares são nulos (σ₁ = σ₂ = 0): o círculo S¹ colapsa na origem e A₁ = A = 0.'
            : 'O segundo valor singular se anula (σ₂ = 0): a elipse degenera no segmento [−σ₁u₁, +σ₁u₁], κ₂(A) = ∞ e o truncamento de posto 1 é exato (erro 0).',
        meta: `σ₁ = ${formatAdaptivePt(svd.sigma1)} · σ₂ = 0 · κ₂ = ∞`,
      };
    case 'mal-condicionada':
      return {
        tone: 'warn',
        tag: 'Mal condicionada · Quase posto 1',
        text: `A razão κ₂(A) = ${formatCondPt(svd.conditionNumber)} (> 15) indica forte anisotropia: a elipse fica quase achatada e a aproximação de posto 1 (A₁) retém ${formatEnergyPct(svd.rank1EnergyRatio, svd.rank)} da energia de Frobenius.`,
        meta: `κ₂ = ${formatCondPt(svd.conditionNumber)} · erro σ₂ = ${formatAdaptivePt(svd.sigma2)}`,
      };
    case 'isometria':
      return {
        tone: 'info',
        tag: svd.detU === 1 ? 'Isometria ortogonal (rotação)' : 'Isometria ortogonal (reflexão)',
        text: 'Matriz ortogonal com σ₁ = σ₂ = 1 e κ₂(A) = 1: preserva normas e ângulos, mapeando o círculo unitário exatamente sobre si mesmo. Cada modo singular carrega 50% da energia.',
        meta: 'σ₁ = σ₂ = 1,00 · κ₂ = 1,00',
      };
    case 'bem-condicionada':
      return {
        tone: 'ok',
        tag: svd.uEqualsV ? 'Bem condicionada · Simétrica (U = V)' : 'Bem condicionada (posto 2)',
        text: svd.uEqualsV
          ? 'Matriz simétrica definida positiva com κ₂ ≤ 15: os vetores singulares direitos e esquerdos coincidem (u₁ = v₁, u₂ = v₂), unificando SVD e Teorema Espectral.'
          : `Transformação invertível e bem condicionada (κ₂ = ${formatCondPt(svd.conditionNumber)} ≤ 15): o círculo unitário mapeia em uma elipse não degenerada com semi-eixos ortogonais σ₁u₁ e σ₂u₂.`,
        meta: `σ₁ = ${formatAdaptivePt(svd.sigma1)} · σ₂ = ${formatAdaptivePt(svd.sigma2)} · κ₂ = ${formatCondPt(svd.conditionNumber)}`,
      };
  }
}

interface LegendSwatchProps {
  color: string;
  dash?: string;
  shape?: 'line' | 'arrow' | 'circle' | 'diamond';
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
        ) : shape === 'diamond' ? (
          <polygon points="9,1.2 13.3,5.5 9,9.8 4.7,5.5" fill={color} />
        ) : (
          <line
            x1={1}
            y1={5.5}
            x2={17}
            y2={5.5}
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

// Dimensões com área interna estritamente quadrada (408 × 408) para preservar círculos e ângulos retos (<= 520px)
const PLOT_WIDTH = 480;
const PLOT_HEIGHT = 472;
const PLOT_MARGIN = { top: 20, right: 24, bottom: 44, left: 48 } as const;

function SvdGeometryLab(props: SvdGeometryLabProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialState(props), [props]);
  const [state, setState, resetState] = useSyncedProps<SvdGeometryLabState>(initialState);

  const uid = useId().replace(/:/g, '');
  const clipId = `svd2d-clip-${uid}`;
  const arrow1Id = `svd2d-arrow1-${uid}`;
  const arrow2Id = `svd2d-arrow2-${uid}`;
  const arrowErrId = `svd2d-arrow-err-${uid}`;
  const arrowArcId = `svd2d-arrow-arc-${uid}`;

  const svd = useMemo(
    () => computeSvd2x2({ a: state.a, b: state.b, c: state.c, d: state.d }),
    [state.a, state.b, state.c, state.d],
  );
  const activePresetId = useMemo(
    () => findMatchingPreset({ a: state.a, b: state.b, c: state.c, d: state.d }),
    [state.a, state.b, state.c, state.d],
  );
  const isDefaultState = useMemo(() => stateEqual(state, initialState), [state, initialState]);
  const regimeView = useMemo(() => getRegimePresentation(svd), [svd]);
  const activeStageDef = useMemo(
    () => SVD_STAGES.find((item) => item.id === state.stage) ?? SVD_STAGES[3],
    [state.stage],
  );

  const stageMatrix = useMemo(() => getStageMatrix(svd, state.stage), [svd, state.stage]);

  // Mantém a mesma escala ao percorrer os 5 estágios para evidenciar rotações puras vs. esticamentos
  const bound = useMemo(() => {
    const rawExtent = Math.max(1.5, svd.sigma1);
    return niceBound(rawExtent * 1.18 + 0.15);
  }, [svd.sigma1]);

  const ticks = useMemo(() => ticksForBound(bound), [bound]);

  const integerGridLines = useMemo(() => {
    const vals: number[] = [];
    for (let k = -bound; k <= bound; k += 1) {
      vals.push(k);
    }
    return vals;
  }, [bound]);

  const activeCurvePts = useMemo(() => sampleUnitCircleImage(stageMatrix, 96), [stageMatrix]);
  const fullEllipsePts = useMemo(() => sampleUnitCircleImage(svd.matrix, 96), [svd.matrix]);

  const updateEntry = (key: keyof Matrix2x2) => (value: number) => {
    setState((prev) => ({ ...prev, [key]: value }));
  };

  const handleSelectPreset = (presetId: string) => {
    const parsed = svdPresetSchema.safeParse(presetId);
    if (parsed.success) {
      const matrix = getPresetMatrix(parsed.data);
      setState((prev) => ({ ...prev, ...matrix }));
    }
  };

  const handleSelectStage = (stageId: SvdStageId) => {
    setState((prev) => ({ ...prev, stage: stageId }));
  };

  // Limites dos sliders: [-3, 3] por padrão, ampliados até [-4, 4] se props trouxerem valor maior
  const sliderMin = Math.min(-3, Math.floor(Math.min(state.a, state.b, state.c, state.d)));
  const sliderMax = Math.max(3, Math.ceil(Math.max(state.a, state.b, state.c, state.d)));

  const condTone =
    svd.regime === 'singular'
      ? 'danger'
      : svd.regime === 'mal-condicionada'
        ? 'warn'
        : svd.regime === 'isometria'
          ? 'info'
          : 'ok';

  const energyTone =
    svd.rank === 0 ? 'neutral' : svd.rank1EnergyRatio >= 0.99 ? 'warn' : 'ok';

  const errorTone =
    svd.rank1FrobeniusError <= ZERO_TOL
      ? 'ok'
      : svd.regime === 'isometria'
        ? 'info'
        : 'neutral';

  // Vetores principais exibidos no estágio atual
  const stageVectors = useMemo((): {
    vec1: Vec2;
    vec2: Vec2;
    label1: string;
    label2: string;
    showRightAngle: boolean;
  } => {
    switch (state.stage) {
      case 'original':
        return {
          vec1: svd.v1,
          vec2: svd.v2,
          label1: 'v₁',
          label2: 'v₂',
          showRightAngle: true,
        };
      case 'vt':
        return {
          vec1: [1, 0],
          vec2: [0, 1],
          label1: 'Vᵀv₁ = e₁',
          label2: 'Vᵀv₂ = e₂',
          showRightAngle: true,
        };
      case 'sigma':
        return {
          vec1: [svd.sigma1, 0],
          vec2: [0, svd.sigma2],
          label1: 'σ₁e₁',
          label2: 'σ₂e₂',
          showRightAngle: svd.sigma1 > 0.25 && svd.sigma2 > 0.25,
        };
      case 'u':
        return {
          vec1: [svd.sigma1 * svd.u1[0], svd.sigma1 * svd.u1[1]],
          vec2: [svd.sigma2 * svd.u2[0], svd.sigma2 * svd.u2[1]],
          label1: 'σ₁u₁',
          label2: 'σ₂u₂',
          showRightAngle: svd.sigma1 > 0.25 && svd.sigma2 > 0.25,
        };
      case 'rank1':
        return {
          vec1: [svd.sigma1 * svd.u1[0], svd.sigma1 * svd.u1[1]],
          vec2: [svd.sigma2 * svd.u2[0], svd.sigma2 * svd.u2[1]],
          label1: 'σ₁u₁',
          label2: 'erro σ₂',
          showRightAngle: svd.sigma1 > 0.25 && svd.sigma2 > 0.2,
        };
    }
  }, [state.stage, svd]);

  // Ponto rastreado x₀ = e₁ = (1, 0) para evidenciar rotações mesmo quando a curva permanece circular
  const trackedPoint = useMemo(() => applyMatrix2x2(stageMatrix, [1, 0]), [stageMatrix]);
  const fullTrackedPoint = useMemo(() => applyMatrix2x2(svd.matrix, [1, 0]), [svd.matrix]);

  const panelSubtitle = useMemo(() => {
    const matStr = `A = [[${formatCompactPt(state.a)}; ${formatCompactPt(state.b)}], [${formatCompactPt(state.c)}; ${formatCompactPt(state.d)}]]`;
    if (state.stage === 'vt') {
      return `${matStr} · Rotação por −θ = ${formatAngleDeg(-svd.thetaRad)}`;
    }
    if (state.stage === 'u') {
      const symTag = svd.uEqualsV ? ' · U = V' : svd.detU === -1 ? ' · det(U) = −1 (reflexão)' : '';
      return `${matStr} · φ = ${formatAngleDeg(svd.phiRad)}${symTag}`;
    }
    if (state.stage === 'rank1') {
      return `A₁ = σ₁u₁v₁ᵀ = [[${formatCompactPt(svd.rank1Matrix.a)}; ${formatCompactPt(svd.rank1Matrix.b)}], [${formatCompactPt(svd.rank1Matrix.c)}; ${formatCompactPt(svd.rank1Matrix.d)}]]`;
    }
    return `${matStr} · ${activeStageDef.shortFormula}`;
  }, [state, svd, activeStageDef]);

  return (
    <LabShell
      ariaLabel="Laboratório interativo da geometria da Decomposição em Valores Singulares (SVD) 2×2"
      title="Geometria da SVD: A = UΣVᵀ e Aproximação de Posto 1"
      subtitle="Acompanhe passo a passo como qualquer matriz 2×2 gira (Vᵀ), estica ortogonalmente (Σ) e gira novamente (U) o círculo unitário S¹, e inspecione o erro de truncamento de posto 1."
      presets={SVD_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          Dica experimental: selecione <strong>Quase singular (alto κ₂)</strong>, percorra os
          estágios de <strong>Original S¹</strong> até <strong>3. Rotação U (= A)</strong> e
          depois clique em <strong>Truncamento Posto 1 (A₁)</strong> para confirmar visualmente
          que o erro máximo de aproximação é exatamente o menor semi-eixo σ₂.
        </>
      }
    >
      {/* Seletor de estágio em 5 passos (reaproveita .wlab-presets/.wlab-preset-btn com alvo >= 44px no mobile) */}
      <div
        className="wlab-toolbar"
        style={{ paddingBottom: '12px' }}
        role="toolbar"
        aria-label="Estágios da fatoração A = UΣVᵀ e truncamento de posto 1"
      >
        <div className="wlab-presets" role="group" aria-label="Estágio geométrico ativo">
          {SVD_STAGES.map((stageItem) => (
            <button
              key={stageItem.id}
              type="button"
              className="wlab-preset-btn"
              aria-pressed={state.stage === stageItem.id}
              title={stageItem.description}
              onClick={() => handleSelectStage(stageItem.id)}
            >
              {stageItem.label}
            </button>
          ))}
        </div>
      </div>

      <RegimeBanner tone={regimeView.tone} tag={regimeView.tag} meta={regimeView.meta}>
        {regimeView.text}
      </RegimeBanner>

      <KpiStrip ariaLabel="Valores singulares, condicionamento e erro de truncamento de posto 1" columns={4}>
        <KpiCard
          label="σ₁ e σ₂"
          value={`${formatAdaptivePt(svd.sigma1)} ; ${formatAdaptivePt(svd.sigma2)}`}
          sublabel={`‖A‖_F = ${formatAdaptivePt(svd.frobeniusNorm)} · posto = ${svd.rank}`}
          tone="accent"
        />
        <KpiCard
          label="Condição κ₂(A)"
          value={svd.rank === 2 ? formatCondPt(svd.conditionNumber) : '∞'}
          sublabel={
            svd.rank === 2
              ? 'σ₁ / σ₂ (razão dos semi-eixos)'
              : svd.rank === 1
                ? 'σ₂ = 0 (singular)'
                : 'matriz nula'
          }
          tone={condTone}
        />
        <KpiCard
          label="Energia em A₁"
          value={formatEnergyPct(svd.rank1EnergyRatio, svd.rank)}
          sublabel={svd.rank === 0 ? 'matriz nula (‖A‖_F = 0)' : 'σ₁² / ‖A‖_F² (posto 1)'}
          tone={energyTone}
        />
        <KpiCard
          label="Erro ‖A − A₁‖_F"
          value={formatAdaptivePt(svd.rank1FrobeniusError)}
          sublabel={
            svd.rank === 0
              ? 'A₁ = A = 0'
              : `= σ₂ (e ‖A − A₁‖₂ = ${formatAdaptivePt(svd.rank1SpectralError)})`
          }
          tone={errorTone}
        />
      </KpiStrip>

      <VizPanel
        title={`Estágio: ${activeStageDef.label}`}
        subtitle={panelSubtitle}
        legend={
          <>
            <LegendSwatch color={SVG_TOKENS.muted} dash="5 4" shape="circle" label="S¹ ref." />
            <LegendSwatch color={CHART_COLORS[0]} shape="arrow" label={stageVectors.label1} />
            {state.stage === 'rank1' ? (
              <>
                <LegendSwatch
                  color={CHART_COLORS[2]}
                  shape="line"
                  label="Segmento A₁(S¹)"
                />
                <LegendSwatch
                  color={CHART_COLORS[3]}
                  dash={CHART_DASH_PATTERNS[3]}
                  shape="arrow"
                  label="Erro máx. σ₂"
                />
              </>
            ) : (
              <>
                <LegendSwatch
                  color={CHART_COLORS[1]}
                  dash={CHART_DASH_PATTERNS[1]}
                  shape="arrow"
                  label={stageVectors.label2}
                />
                <LegendSwatch color={CHART_COLORS[2]} shape="circle" label="Imagem atual" />
              </>
            )}
            <LegendSwatch color={CHART_COLORS[3]} shape="diamond" label="Ponto e₁" />
          </>
        }
        caption={activeStageDef.description}
      >
        <div style={{ maxWidth: '500px', margin: '0 auto' }}>
          <SvgPlotFrame
            ariaLabel={`Plano cartesiano da SVD no estágio ${activeStageDef.label}: σ₁ = ${formatAdaptivePt(svd.sigma1)}, σ₂ = ${formatAdaptivePt(svd.sigma2)}, condição κ₂ = ${svd.rank === 2 ? formatCondPt(svd.conditionNumber) : 'infinito'}`}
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
              const unitRadiusPx = Math.abs(xScale(1) - ox);

              const [v1xRaw, v1yRaw] = stageVectors.vec1;
              const [v2xRaw, v2yRaw] = stageVectors.vec2;
              const v1Len = Math.hypot(v1xRaw, v1yRaw);
              const v2Len = Math.hypot(v2xRaw, v2yRaw);

              const v1TipX = xScale(v1xRaw);
              const v1TipY = yScale(v1yRaw);
              const v2TipX = xScale(v2xRaw);
              const v2TipY = yScale(v2yRaw);

              // Caminho da curva ativa (círculo ou elipse nos estágios original..u)
              const activeCurvePath =
                state.stage !== 'rank1' && (state.stage === 'original' || state.stage === 'vt' || svd.rank > 0)
                  ? activeCurvePts
                      .map(
                        ([px, py], idx) =>
                          `${idx === 0 ? 'M' : 'L'} ${xScale(px).toFixed(2)} ${yScale(py).toFixed(2)}`,
                      )
                      .join(' ') + ' Z'
                  : null;

              // Elipse fantasma A(S¹) exibida no estágio rank1 para comparação direta com A₁(S¹)
              const ghostEllipsePath =
                state.stage === 'rank1' && svd.rank > 0
                  ? fullEllipsePts
                      .map(
                        ([px, py], idx) =>
                          `${idx === 0 ? 'M' : 'L'} ${xScale(px).toFixed(2)} ${yScale(py).toFixed(2)}`,
                      )
                      .join(' ') + ' Z'
                  : null;

              // Extremos do segmento A₁(S¹) = [−σ₁u₁, +σ₁u₁]
              const segPosX = xScale(svd.sigma1 * svd.u1[0]);
              const segPosY = yScale(svd.sigma1 * svd.u1[1]);
              const segNegX = xScale(-svd.sigma1 * svd.u1[0]);
              const segNegY = yScale(-svd.sigma1 * svd.u1[1]);

              // Quadradinho de ângulo reto na origem entre os dois eixos singulares
              const rightAnglePath = (() => {
                if (!stageVectors.showRightAngle || v1Len <= ZERO_TOL || v2Len <= ZERO_TOL) {
                  return null;
                }
                const d1x = (v1TipX - ox) / Math.hypot(v1TipX - ox, v1TipY - oy);
                const d1y = (v1TipY - oy) / Math.hypot(v1TipX - ox, v1TipY - oy);
                const d2x = (v2TipX - ox) / Math.hypot(v2TipX - ox, v2TipY - oy);
                const d2y = (v2TipY - oy) / Math.hypot(v2TipX - ox, v2TipY - oy);
                const minPx = Math.min(
                  Math.hypot(v1TipX - ox, v1TipY - oy),
                  Math.hypot(v2TipX - ox, v2TipY - oy),
                );
                const size = Math.min(11, Math.max(6, minPx * 0.25));
                const p1x = ox + d1x * size;
                const p1y = oy + d1y * size;
                const cornerX = ox + (d1x + d2x) * size;
                const cornerY = oy + (d1y + d2y) * size;
                const p2x = ox + d2x * size;
                const p2y = oy + d2y * size;
                return `M ${p1x.toFixed(2)} ${p1y.toFixed(2)} L ${cornerX.toFixed(2)} ${cornerY.toFixed(2)} L ${p2x.toFixed(2)} ${p2y.toFixed(2)}`;
              })();

              // Arco discreto de rotação em Vᵀ (de v₁ até e₁) e em U (de e₁ até u₁)
              const rotationArcPath = (() => {
                if (state.stage === 'vt' && Math.abs(svd.thetaRad) > 0.06) {
                  const r = Math.min(28, unitRadiusPx * 0.42);
                  const sx = ox + Math.cos(svd.thetaRad) * r;
                  const sy = oy - Math.sin(svd.thetaRad) * r;
                  const ex = ox + r;
                  const ey = oy;
                  // Em SVG (y invertido): rotação de θ até 0 usa sweep = 1 se θ > 0, sweep = 0 se θ < 0
                  const sweep = svd.thetaRad > 0 ? 1 : 0;
                  const largeArc = Math.abs(svd.thetaRad) > Math.PI ? 1 : 0;
                  return `M ${sx.toFixed(2)} ${sy.toFixed(2)} A ${r.toFixed(2)} ${r.toFixed(2)} 0 ${largeArc} ${sweep} ${ex.toFixed(2)} ${ey.toFixed(2)}`;
                }
                if (state.stage === 'u' && svd.sigma1 > 0.3 && Math.abs(svd.phiRad) > 0.06) {
                  const r = Math.min(30, Math.hypot(v1TipX - ox, v1TipY - oy) * 0.32);
                  if (r >= 12) {
                    const sx = ox + r;
                    const sy = oy;
                    const ex = ox + Math.cos(svd.phiRad) * r;
                    const ey = oy - Math.sin(svd.phiRad) * r;
                    // Em SVG (y invertido): rotação de 0 até φ usa sweep = 0 se φ > 0, sweep = 1 se φ < 0
                    const sweep = svd.phiRad > 0 ? 0 : 1;
                    const largeArc = Math.abs(svd.phiRad) > Math.PI ? 1 : 0;
                    return `M ${sx.toFixed(2)} ${sy.toFixed(2)} A ${r.toFixed(2)} ${r.toFixed(2)} 0 ${largeArc} ${sweep} ${ex.toFixed(2)} ${ey.toFixed(2)}`;
                  }
                }
                return null;
              })();

              // Posicionamento dos rótulos com proteção anti-colisão
              const label1Pos = computeVectorLabelPosition(
                v1TipX,
                v1TipY,
                ox,
                oy,
                innerWidth,
                innerHeight,
                state.stage === 'vt' ? 24 : 18,
                state.stage === 'vt' ? 14 : 0,
              );

              const v2PxLen = Math.hypot(v2TipX - ox, v2TipY - oy);
              const label2Pos =
                state.stage === 'rank1' && svd.sigma2 > ZERO_TOL && v2PxLen < 22
                  ? computeVectorLabelPosition(
                      ox + svd.u2[0] * 26,
                      oy - svd.u2[1] * 26,
                      ox,
                      oy,
                      innerWidth,
                      innerHeight,
                      18,
                      0,
                    )
                  : computeVectorLabelPosition(
                      v2TipX,
                      v2TipY,
                      ox,
                      oy,
                      innerWidth,
                      innerHeight,
                      state.stage === 'vt' ? 20 : 18,
                      state.stage === 'vt' ? -18 : 0,
                    );

              const trackX = xScale(trackedPoint[0]);
              const trackY = yScale(trackedPoint[1]);
              const fullTrackX = xScale(fullTrackedPoint[0]);
              const fullTrackY = yScale(fullTrackedPoint[1]);

              return (
                <>
                  <defs>
                    <clipPath id={clipId}>
                      <rect x={0} y={0} width={innerWidth} height={innerHeight} />
                    </clipPath>

                    <marker
                      id={arrow1Id}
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
                      id={arrow2Id}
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
                      id={arrowErrId}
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
                      id={arrowArcId}
                      viewBox="0 0 8 8"
                      refX={6.5}
                      refY={4}
                      markerWidth={5}
                      markerHeight={5}
                      orient="auto"
                    >
                      <path d="M 0 1 L 7 4 L 0 7 z" fill={SVG_TOKENS.muted} />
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
                          <g key={`svd-grid-${k}`}>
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

                    {/* 2. Círculo unitário original S¹ de referência (--line / tracejado reforçado) */}
                    {state.stage !== 'original' && (
                      <circle
                        cx={ox}
                        cy={oy}
                        r={unitRadiusPx}
                        fill="none"
                        stroke={SVG_TOKENS.borderStrong}
                        strokeWidth={1.35}
                        strokeDasharray="5 4"
                        strokeOpacity={0.58}
                      />
                    )}

                    {/* 3. Elipse fantasma A(S¹) no estágio Truncamento Posto 1 */}
                    {ghostEllipsePath && (
                      <path
                        d={ghostEllipsePath}
                        fill={CHART_COLORS[5]}
                        fillOpacity={0.09}
                        stroke={CHART_COLORS[5]}
                        strokeWidth={1.7}
                        strokeDasharray="5 4"
                        strokeOpacity={0.85}
                      />
                    )}

                    {/* 4. Curva ativa (círculo/elipse nos estágios original..u) */}
                    {activeCurvePath && (
                      <path
                        d={activeCurvePath}
                        fill={CHART_COLORS[2]}
                        fillOpacity={0.11}
                        stroke={CHART_COLORS[2]}
                        strokeWidth={2.4}
                      />
                    )}

                    {/* 4b. Colapso na origem (posto 0 em sigma, u ou rank1) */}
                    {(state.stage === 'sigma' || state.stage === 'u' || state.stage === 'rank1') &&
                      svd.rank === 0 && (
                        <circle
                          cx={ox}
                          cy={oy}
                          r={7}
                          fill={SVG_TOKENS.danger}
                          fillOpacity={0.35}
                          stroke={SVG_TOKENS.danger}
                          strokeWidth={1.8}
                        />
                      )}

                    {/* 5. Segmento A₁(S¹) = [−σ₁u₁, +σ₁u₁] no estágio rank1 */}
                    {state.stage === 'rank1' && svd.sigma1 > ZERO_TOL && (
                      <g>
                        <line
                          x1={segNegX}
                          y1={segNegY}
                          x2={segPosX}
                          y2={segPosY}
                          stroke={CHART_COLORS[2]}
                          strokeWidth={3.6}
                          strokeLinecap="round"
                        />
                        <circle
                          cx={segNegX}
                          cy={segNegY}
                          r={3.5}
                          fill={CHART_COLORS[2]}
                          stroke={SVG_TOKENS.paper}
                          strokeWidth={1.2}
                        />
                        <circle
                          cx={segPosX}
                          cy={segPosY}
                          r={3.5}
                          fill={CHART_COLORS[2]}
                          stroke={SVG_TOKENS.paper}
                          strokeWidth={1.2}
                        />
                      </g>
                    )}

                    {/* 6. Eixos completos pontilhados da elipse no estágio u/sigma para leitura imediata dos semi-eixos */}
                    {(state.stage === 'sigma' || state.stage === 'u') && svd.sigma1 > ZERO_TOL && (
                      <line
                        x1={xScale(-v1xRaw)}
                        y1={yScale(-v1yRaw)}
                        x2={v1TipX}
                        y2={v1TipY}
                        stroke={CHART_COLORS[0]}
                        strokeWidth={1.15}
                        strokeDasharray="3 4"
                        strokeOpacity={0.45}
                      />
                    )}
                    {(state.stage === 'sigma' || state.stage === 'u') && svd.sigma2 > ZERO_TOL && (
                      <line
                        x1={xScale(-v2xRaw)}
                        y1={yScale(-v2yRaw)}
                        x2={v2TipX}
                        y2={v2TipY}
                        stroke={CHART_COLORS[1]}
                        strokeWidth={1.15}
                        strokeDasharray="3 4"
                        strokeOpacity={0.45}
                      />
                    )}

                    {/* 7. Marcador de ângulo reto na origem (preservação da ortogonalidade) */}
                    {rightAnglePath && (
                      <path
                        d={rightAnglePath}
                        fill="none"
                        stroke={SVG_TOKENS.muted}
                        strokeWidth={1.3}
                        strokeOpacity={0.85}
                      />
                    )}

                    {/* 8. Arco de rotação em Vᵀ e U */}
                    {rotationArcPath && (
                      <path
                        d={rotationArcPath}
                        fill="none"
                        stroke={SVG_TOKENS.muted}
                        strokeWidth={1.5}
                        strokeDasharray="3 2"
                        markerEnd={`url(#${arrowArcId})`}
                      />
                    )}

                    {/* 9. Projeção ortogonal do ponto rastreado no estágio rank1 (A(e₁) → A₁(e₁)) */}
                    {state.stage === 'rank1' && svd.sigma2 > ZERO_TOL && (
                      <g>
                        <line
                          x1={fullTrackX}
                          y1={fullTrackY}
                          x2={trackX}
                          y2={trackY}
                          stroke={CHART_COLORS[3]}
                          strokeWidth={1.35}
                          strokeDasharray="2 3"
                          strokeOpacity={0.75}
                        />
                        <circle
                          cx={fullTrackX}
                          cy={fullTrackY}
                          r={3.5}
                          fill={SVG_TOKENS.paper}
                          stroke={CHART_COLORS[3]}
                          strokeWidth={1.6}
                        />
                      </g>
                    )}

                    {/* 10. Primeiro vetor / semi-eixo maior (--chart-1, contínuo) */}
                    {v1Len > ZERO_TOL && (
                      <line
                        x1={ox}
                        y1={oy}
                        x2={v1TipX}
                        y2={v1TipY}
                        stroke={CHART_COLORS[0]}
                        strokeWidth={2.8}
                        markerEnd={`url(#${arrow1Id})`}
                      />
                    )}

                    {/* 11. Segundo vetor / semi-eixo menor ou erro σ₂ no estágio rank1 */}
                    {state.stage === 'rank1' ? (
                      svd.sigma2 > ZERO_TOL && (
                        <g>
                          {/* Segmento de erro máximo σ₂ entre a elipse fantasma e o segmento A₁(S¹) */}
                          <line
                            x1={ox}
                            y1={oy}
                            x2={v2TipX}
                            y2={v2TipY}
                            stroke={CHART_COLORS[3]}
                            strokeWidth={2.5}
                            strokeDasharray={CHART_DASH_PATTERNS[3]}
                            markerEnd={v2PxLen >= 16 ? `url(#${arrowErrId})` : undefined}
                          />
                          <circle
                            cx={v2TipX}
                            cy={v2TipY}
                            r={3.4}
                            fill={CHART_COLORS[3]}
                            stroke={SVG_TOKENS.paper}
                            strokeWidth={1.2}
                          />
                        </g>
                      )
                    ) : (
                      v2Len > ZERO_TOL && (
                        <line
                          x1={ox}
                          y1={oy}
                          x2={v2TipX}
                          y2={v2TipY}
                          stroke={CHART_COLORS[1]}
                          strokeWidth={2.6}
                          strokeDasharray={CHART_DASH_PATTERNS[1]}
                          markerEnd={`url(#${arrow2Id})`}
                        />
                      )
                    )}

                    {/* 12. Ponto rastreado e₁ (losango em --chart-4 para acompanhar a orientação) */}
                    <polygon
                      points={`${trackX},${trackY - 5.2} ${trackX + 5.2},${trackY} ${trackX},${trackY + 5.2} ${trackX - 5.2},${trackY}`}
                      fill={CHART_COLORS[3]}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={1.4}
                    />

                    {/* Origem fixa */}
                    <circle
                      cx={ox}
                      cy={oy}
                      r={3.5}
                      fill={SVG_TOKENS.ink}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={1.4}
                    />
                  </g>

                  {/* Rótulos diretos (fontSize >= 11, contorno no fundo para contraste AA) */}
                  {v1Len > ZERO_TOL && (
                    <text
                      x={label1Pos.x}
                      y={label1Pos.y}
                      textAnchor="middle"
                      fill={CHART_COLORS[0]}
                      fontSize={12}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontSans}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.8}
                    >
                      {stageVectors.label1}
                    </text>
                  )}

                  {((state.stage !== 'rank1' && v2Len > ZERO_TOL) ||
                    (state.stage === 'rank1' && svd.sigma2 > ZERO_TOL)) && (
                    <text
                      x={label2Pos.x}
                      y={label2Pos.y}
                      textAnchor="middle"
                      fill={state.stage === 'rank1' ? CHART_COLORS[3] : CHART_COLORS[1]}
                      fontSize={11.5}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontSans}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.8}
                    >
                      {state.stage === 'rank1'
                        ? `σ₂ = ${formatAdaptivePt(svd.sigma2)}`
                        : stageVectors.label2}
                    </text>
                  )}

                  {/* Nota inline quando rank1 é exato (σ₂ = 0) */}
                  {state.stage === 'rank1' && svd.sigma2 <= ZERO_TOL && (
                    <text
                      x={clampCoord(ox + 64, 58, innerWidth - 58)}
                      y={clampCoord(oy - 16, 16, innerHeight - 10)}
                      textAnchor="middle"
                      fill={SVG_TOKENS.ok}
                      fontSize={11.5}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontMono}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.6}
                    >
                      A₁ = A (erro = 0)
                    </text>
                  )}
                </>
              );
            }}
          </SvgPlotFrame>
        </div>
      </VizPanel>

      {/* 4 controles deslizantes em grade 2×2 espelhando A = [[a, b], [c, d]] */}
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

export const svdGeometryLabWidget: WidgetDefinition<SvdGeometryLabProps> = {
  id: 'svd-geometry-lab',
  bookSlug: 'algebra-linear',
  kind: 'interactive_lab',
  title: 'Decomposição em Valores Singulares (SVD): Geometria e Baixo Posto',
  propsSchema: svdGeometryLabPropsSchema,
  defaultProps: DEFAULT_SVD_GEOMETRY_PROPS,
  Component: SvdGeometryLab,
};
