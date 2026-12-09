import { type JSX, useId, useMemo } from 'react';
import { z } from 'zod';
import {
  CHART_COLORS,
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

export const QUADRATIC_PRESET_IDS = [
  'definida-positiva',
  'sela-indefinida',
  'semidefinida',
  'isotropica',
] as const;

export type QuadraticPresetId = (typeof QUADRATIC_PRESET_IDS)[number];

export const quadraticPresetSchema = z.enum(QUADRATIC_PRESET_IDS);

export const quadraticFormSpectrumPropsSchema = z
  .object({
    s11: z.number().finite().min(-4).max(4).optional(),
    s12: z.number().finite().min(-4).max(4).optional(),
    s22: z.number().finite().min(-4).max(4).optional(),
    preset: quadraticPresetSchema.optional(),
  })
  .strict();

export type QuadraticFormSpectrumProps = z.infer<typeof quadraticFormSpectrumPropsSchema>;

export interface SymmetricMatrix2x2Params {
  s11: number;
  s12: number;
  s22: number;
}

export interface QuadraticPresetDefinition extends LabPresetItem {
  id: QuadraticPresetId;
  matrix: SymmetricMatrix2x2Params;
}

export const QUADRATIC_PRESETS: readonly QuadraticPresetDefinition[] = [
  {
    id: 'definida-positiva',
    label: 'Definida positiva (elipses)',
    title: 'S = [[3, 1], [1, 2]]: λ₁ ≈ 3,62 e λ₂ ≈ 1,38 > 0 — elipses concêntricas rotacionadas',
    matrix: { s11: 3, s12: 1, s22: 2 },
  },
  {
    id: 'sela-indefinida',
    label: 'Indefinida (sela / hipérboles)',
    title: 'S = [[1, 2], [2, 1]]: λ₁ = 3 e λ₂ = −1 — hipérboles com assíntotas q(x) = 0',
    matrix: { s11: 1, s12: 2, s22: 1 },
  },
  {
    id: 'semidefinida',
    label: 'Semidefinida (faixas paralelas)',
    title: 'S = [[2, 2], [2, 2]]: λ₁ = 4 e λ₂ = 0 — faixas paralelas e direção de energia nula',
    matrix: { s11: 2, s12: 2, s22: 2 },
  },
  {
    id: 'isotropica',
    label: 'Isotrópica (círculos)',
    title: 'S = [[2, 0], [0, 2]]: λ₁ = λ₂ = 2 — curvas de nível circulares invariantes por rotação',
    matrix: { s11: 2, s12: 0, s22: 2 },
  },
] as const;

export const DEFAULT_QUADRATIC_FORM_PROPS: QuadraticFormSpectrumProps = {
  s11: 3,
  s12: 1,
  s22: 2,
  preset: 'definida-positiva',
};

export const POSITIVE_LEVELS = [1, 3, 6] as const;
export const NEGATIVE_LEVELS = [-1, -3, -6] as const;

const ZERO_TOL = 1e-10;
const EIGEN_ZERO_TOL = 1e-9;

export type QuadraticRegime =
  | 'definida-positiva'
  | 'semidefinida-positiva'
  | 'indefinida'
  | 'semidefinida-negativa'
  | 'definida-negativa'
  | 'nula';

export type SylvesterSignature = readonly [number, number, number];

export interface CholeskyFactor2x2 {
  l11: number;
  l21: number;
  l22: number;
}

export interface SymmetricSpectralAnalysis {
  matrix: SymmetricMatrix2x2Params;
  trace: number;
  det: number;
  delta1: number;
  delta2: number;
  lambda1: number;
  lambda2: number;
  q1: readonly [number, number];
  q2: readonly [number, number];
  thetaRad: number;
  thetaDeg: number;
  signature: SylvesterSignature;
  regime: QuadraticRegime;
  isIsotropic: boolean;
  hasCholesky: boolean;
  cholesky: CholeskyFactor2x2 | null;
  sylvesterLeadingMinorsPassPosDef: boolean;
  sylvesterLeadingMinorsPassNegDef: boolean;
  couplingThreshold: number | null;
}

export interface LevelCurveBranch {
  points: Array<[number, number]>;
  closed: boolean;
}

export interface SampledLevelCurve {
  level: number;
  branches: LevelCurveBranch[];
  labelAnchor: [number, number] | null;
}

export interface ZeroLevelLine {
  segment: [[number, number], [number, number]];
  direction: [number, number];
  kind: 'asymptote' | 'nullspace';
}

function cleanZero(value: number): number {
  return Math.abs(value) < ZERO_TOL ? 0 : value;
}

export function getPresetMatrix(id: QuadraticPresetId): SymmetricMatrix2x2Params {
  const found = QUADRATIC_PRESETS.find((item) => item.id === id);
  return found ? { ...found.matrix } : { ...QUADRATIC_PRESETS[0].matrix };
}

export function resolveInitialState(props: QuadraticFormSpectrumProps): SymmetricMatrix2x2Params {
  const base = getPresetMatrix(props.preset ?? 'definida-positiva');
  return {
    s11: props.s11 ?? base.s11,
    s12: props.s12 ?? base.s12,
    s22: props.s22 ?? base.s22,
  };
}

export function matrixEqual(
  m1: SymmetricMatrix2x2Params,
  m2: SymmetricMatrix2x2Params,
  tol = 1e-9,
): boolean {
  return (
    Math.abs(m1.s11 - m2.s11) <= tol &&
    Math.abs(m1.s12 - m2.s12) <= tol &&
    Math.abs(m1.s22 - m2.s22) <= tol
  );
}

export function findMatchingPreset(matrix: SymmetricMatrix2x2Params): QuadraticPresetId | null {
  for (const preset of QUADRATIC_PRESETS) {
    if (matrixEqual(matrix, preset.matrix)) {
      return preset.id;
    }
  }
  return null;
}

/**
 * Avalia a forma quadrática q(x) = xᵀSx = s₁₁x₁² + 2s₁₂x₁x₂ + s₂₂x₂².
 */
export function evaluateQuadraticForm(
  matrix: SymmetricMatrix2x2Params,
  x: readonly [number, number],
): number {
  const [x1, x2] = x;
  return cleanZero(matrix.s11 * x1 * x1 + 2 * matrix.s12 * x1 * x2 + matrix.s22 * x2 * x2);
}

/**
 * Converte coordenadas principais (u₁, u₂) para coordenadas cartesianas x = u₁q₁ + u₂q₂.
 */
export function principalToWorld(
  u1: number,
  u2: number,
  q1: readonly [number, number],
  q2: readonly [number, number],
): [number, number] {
  return [cleanZero(u1 * q1[0] + u2 * q2[0]), cleanZero(u1 * q1[1] + u2 * q2[1])];
}

/**
 * Diagonalização ortogonal exata S = QΛQᵀ de uma matriz simétrica real 2×2,
 * com λ₁ ≥ λ₂, Q = [q₁ q₂] ∈ SO(2) (rotação de ângulo θ ∈ (−90°, 90°]),
 * assinatura de Sylvester (n₊, n₋, n₀), menores principais líderes (Δ₁, Δ₂) e Cholesky.
 */
export function analyzeSymmetric2x2(matrix: SymmetricMatrix2x2Params): SymmetricSpectralAnalysis {
  const s11 = cleanZero(matrix.s11);
  const s12 = cleanZero(matrix.s12);
  const s22 = cleanZero(matrix.s22);

  const trace = cleanZero(s11 + s22);
  const det = cleanZero(s11 * s22 - s12 * s12);
  const delta1 = s11;
  const delta2 = det;

  const halfTrace = (s11 + s22) / 2;
  const halfDiff = (s11 - s22) / 2;
  const radius = Math.hypot(halfDiff, s12);

  const lambda1 = cleanZero(halfTrace + radius);
  const lambda2 = cleanZero(halfTrace - radius);

  const scale = Math.max(1, Math.hypot(s11, Math.SQRT2 * s12, s22));
  const eigTol = EIGEN_ZERO_TOL * scale;
  const isIsotropic = radius <= eigTol;

  let thetaRad = 0;
  if (!isIsotropic) {
    // 2θ = atan2(2s₁₂, s₁₁ − s₂₂) garante q₁ᵀSq₁ = λ₁ ≥ λ₂ = q₂ᵀSq₂ e q₁ᵀSq₂ = 0
    thetaRad = 0.5 * Math.atan2(cleanZero(2 * s12), cleanZero(s11 - s22));
    if (thetaRad <= -Math.PI / 2 + ZERO_TOL) {
      thetaRad = Math.PI / 2;
    }
    thetaRad = cleanZero(thetaRad);
  }

  const cosT = cleanZero(Math.cos(thetaRad));
  const sinT = cleanZero(Math.sin(thetaRad));
  const q1: [number, number] = [cosT, sinT];
  const q2: [number, number] = [cleanZero(-sinT), cosT];
  const thetaDeg = cleanZero((thetaRad * 180) / Math.PI);

  let nPos = 0;
  let nNeg = 0;
  let nZero = 0;
  for (const lam of [lambda1, lambda2]) {
    if (lam > eigTol) {
      nPos += 1;
    } else if (lam < -eigTol) {
      nNeg += 1;
    } else {
      nZero += 1;
    }
  }
  const signature: SylvesterSignature = [nPos, nNeg, nZero];

  let regime: QuadraticRegime;
  if (nPos === 2) {
    regime = 'definida-positiva';
  } else if (nNeg === 2) {
    regime = 'definida-negativa';
  } else if (nPos === 1 && nNeg === 1) {
    regime = 'indefinida';
  } else if (nPos === 1 && nZero === 1) {
    regime = 'semidefinida-positiva';
  } else if (nNeg === 1 && nZero === 1) {
    regime = 'semidefinida-negativa';
  } else {
    regime = 'nula';
  }

  const sylvesterLeadingMinorsPassPosDef = delta1 > eigTol && delta2 > eigTol * scale;
  const sylvesterLeadingMinorsPassNegDef = delta1 < -eigTol && delta2 > eigTol * scale;

  let cholesky: CholeskyFactor2x2 | null = null;
  if (regime === 'definida-positiva' && s11 > eigTol && delta2 > 0) {
    const l11 = Math.sqrt(s11);
    const l21 = cleanZero(s12 / l11);
    const l22 = Math.sqrt(Math.max(0, delta2 / s11));
    cholesky = { l11, l21, l22 };
  }

  const diagProd = s11 * s22;
  const couplingThreshold =
    diagProd > ZERO_TOL ? Math.sqrt(diagProd) : Math.abs(diagProd) <= ZERO_TOL ? 0 : null;

  return {
    matrix: { s11, s12, s22 },
    trace,
    det,
    delta1,
    delta2,
    lambda1,
    lambda2,
    q1,
    q2,
    thetaRad,
    thetaDeg,
    signature,
    regime,
    isIsotropic,
    hasCholesky: cholesky !== null,
    cholesky,
    sylvesterLeadingMinorsPassPosDef,
    sylvesterLeadingMinorsPassNegDef,
    couplingThreshold,
  };
}

/**
 * Reconstrói S = QΛQᵀ a partir da decomposição espectral ortogonal.
 */
export function reconstructFromSpectral(
  analysis: SymmetricSpectralAnalysis,
): SymmetricMatrix2x2Params {
  const { lambda1, lambda2, q1, q2 } = analysis;
  return {
    s11: cleanZero(lambda1 * q1[0] * q1[0] + lambda2 * q2[0] * q2[0]),
    s12: cleanZero(lambda1 * q1[0] * q1[1] + lambda2 * q2[0] * q2[1]),
    s22: cleanZero(lambda1 * q1[1] * q1[1] + lambda2 * q2[1] * q2[1]),
  };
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
    [cleanZero(x0 + tMin * dx), cleanZero(y0 + tMin * dy)],
    [cleanZero(x0 + tMax * dx), cleanZero(y0 + tMax * dy)],
  ];
}

function isInsideSafeBox(pt: readonly [number, number], bound: number, margin = 0.34): boolean {
  const limit = Math.max(0.2, bound - margin);
  return Math.abs(pt[0]) <= limit && Math.abs(pt[1]) <= limit;
}

function pickVisibleAnchor(
  candidates: ReadonlyArray<readonly [number, number]>,
  bound: number,
): [number, number] | null {
  for (const pt of candidates) {
    if (isInsideSafeBox(pt, bound, 0.36)) {
      return [pt[0], pt[1]];
    }
  }
  for (const pt of candidates) {
    if (isInsideSafeBox(pt, bound, 0.16)) {
      return [pt[0], pt[1]];
    }
  }
  return null;
}

/**
 * Amostra exatamente os ramos da curva de nível q(x) = λ₁u₁² + λ₂u₂² = c
 * em coordenadas dos eixos principais ortogonais (q₁, q₂), mapeados para ℝ².
 */
export function sampleLevelCurveBranches(
  analysis: SymmetricSpectralAnalysis,
  level: number,
  bound: number,
): SampledLevelCurve {
  const { lambda1, lambda2, q1, q2 } = analysis;
  const rClip = Math.SQRT2 * bound * 1.15;
  const tol = EIGEN_ZERO_TOL * Math.max(1, Math.abs(lambda1), Math.abs(lambda2));

  if (Math.abs(level) <= ZERO_TOL) {
    return { level, branches: [], labelAnchor: null };
  }

  const ratio1 = Math.abs(lambda1) > tol ? level / lambda1 : Number.NaN;
  const ratio2 = Math.abs(lambda2) > tol ? level / lambda2 : Number.NaN;

  // Caso 1: Elipse (ambos c/λ₁ > 0 e c/λ₂ > 0)
  if (ratio1 > 0 && ratio2 > 0) {
    const a = Math.sqrt(ratio1);
    const b = Math.sqrt(ratio2);
    if (a > rClip && b > rClip) {
      return { level, branches: [], labelAnchor: null };
    }

    const branches: LevelCurveBranch[] = [];
    if (Math.max(a, b) <= 1.5 * rClip) {
      const segments = 128;
      const pts: Array<[number, number]> = [];
      for (let i = 0; i < segments; i += 1) {
        const t = (2 * Math.PI * i) / segments;
        pts.push(principalToWorld(a * Math.cos(t), b * Math.sin(t), q1, q2));
      }
      branches.push({ points: pts, closed: true });
    } else if (b > 1.5 * rClip && a <= rClip) {
      // Elipse muito alongada ao longo de q₂: dois arcos parametrizados por u₂ ∈ [−rClip, rClip]
      const steps = 64;
      const rightPts: Array<[number, number]> = [];
      const leftPts: Array<[number, number]> = [];
      for (let i = 0; i <= steps; i += 1) {
        const u2 = -rClip + (2 * rClip * i) / steps;
        const rad = Math.max(0, (level - lambda2 * u2 * u2) / lambda1);
        const u1 = Math.sqrt(rad);
        rightPts.push(principalToWorld(u1, u2, q1, q2));
        leftPts.push(principalToWorld(-u1, u2, q1, q2));
      }
      branches.push({ points: rightPts, closed: false }, { points: leftPts, closed: false });
    } else if (a > 1.5 * rClip && b <= rClip) {
      // Elipse muito alongada ao longo de q₁: dois arcos parametrizados por u₁ ∈ [−rClip, rClip]
      const steps = 64;
      const topPts: Array<[number, number]> = [];
      const botPts: Array<[number, number]> = [];
      for (let i = 0; i <= steps; i += 1) {
        const u1 = -rClip + (2 * rClip * i) / steps;
        const rad = Math.max(0, (level - lambda1 * u1 * u1) / lambda2);
        const u2 = Math.sqrt(rad);
        topPts.push(principalToWorld(u1, u2, q1, q2));
        botPts.push(principalToWorld(u1, -u2, q1, q2));
      }
      branches.push({ points: topPts, closed: false }, { points: botPts, closed: false });
    }

    const phi = 0.76;
    const preferredAngles = [-phi, Math.PI + phi, phi, Math.PI - phi];
    const preferredPts = preferredAngles.map((ang) =>
      principalToWorld(a * Math.cos(ang), b * Math.sin(ang), q1, q2),
    );
    const fallbackPts = branches.flatMap((br) => br.points.filter((_, idx) => idx % 4 === 0));
    const labelAnchor = pickVisibleAnchor([...preferredPts, ...fallbackPts], bound);
    return { level, branches, labelAnchor };
  }

  // Caso 2: Hipérbole (c/λ₁ e c/λ₂ com sinais opostos)
  if ((ratio1 > 0 && ratio2 < 0) || (ratio1 < 0 && ratio2 > 0)) {
    const steps = 64;
    if (ratio1 > 0 && ratio2 < 0) {
      // Ramos abrindo ao longo de ±q₁: (u₁/a)² − (u₂/b)² = 1
      const a = Math.sqrt(ratio1);
      const b = Math.sqrt(-ratio2);
      if (a > rClip) {
        return { level, branches: [], labelAnchor: null };
      }
      const sinhMax = Math.sqrt(Math.max(0, (rClip * rClip - a * a) / (a * a + b * b)));
      const tMax = Math.asinh(sinhMax);
      const posBranch: Array<[number, number]> = [];
      const negBranch: Array<[number, number]> = [];
      for (let i = 0; i <= steps; i += 1) {
        const t = -tMax + (2 * tMax * i) / steps;
        const u1 = a * Math.cosh(t);
        const u2 = b * Math.sinh(t);
        posBranch.push(principalToWorld(u1, u2, q1, q2));
        negBranch.push(principalToWorld(-u1, u2, q1, q2));
      }
      const tAnchor = Math.min(0.45, 0.32 * tMax);
      const preferred: Array<[number, number]> = [
        principalToWorld(a * Math.cosh(tAnchor), -b * Math.sinh(tAnchor), q1, q2),
        principalToWorld(-a * Math.cosh(tAnchor), -b * Math.sinh(tAnchor), q1, q2),
        principalToWorld(a, 0, q1, q2),
        principalToWorld(-a, 0, q1, q2),
      ];
      const labelAnchor = pickVisibleAnchor([...preferred, ...posBranch, ...negBranch], bound);
      return {
        level,
        branches: [
          { points: posBranch, closed: false },
          { points: negBranch, closed: false },
        ],
        labelAnchor,
      };
    }

    // Ramos abrindo ao longo de ±q₂: (u₂/b)² − (u₁/a)² = 1
    const a = Math.sqrt(-ratio1);
    const b = Math.sqrt(ratio2);
    if (b > rClip) {
      return { level, branches: [], labelAnchor: null };
    }
    const sinhMax = Math.sqrt(Math.max(0, (rClip * rClip - b * b) / (a * a + b * b)));
    const tMax = Math.asinh(sinhMax);
    const posBranch: Array<[number, number]> = [];
    const negBranch: Array<[number, number]> = [];
    for (let i = 0; i <= steps; i += 1) {
      const t = -tMax + (2 * tMax * i) / steps;
      const u1 = a * Math.sinh(t);
      const u2 = b * Math.cosh(t);
      posBranch.push(principalToWorld(u1, u2, q1, q2));
      negBranch.push(principalToWorld(u1, -u2, q1, q2));
    }
    const tAnchor = Math.min(0.45, 0.32 * tMax);
    const preferred: Array<[number, number]> = [
      principalToWorld(-a * Math.sinh(tAnchor), b * Math.cosh(tAnchor), q1, q2),
      principalToWorld(-a * Math.sinh(tAnchor), -b * Math.cosh(tAnchor), q1, q2),
      principalToWorld(0, b, q1, q2),
      principalToWorld(0, -b, q1, q2),
    ];
    const labelAnchor = pickVisibleAnchor([...preferred, ...posBranch, ...negBranch], bound);
    return {
      level,
      branches: [
        { points: posBranch, closed: false },
        { points: negBranch, closed: false },
      ],
      labelAnchor,
    };
  }

  // Caso 3: Semidefinida positiva (λ₁ > 0, λ₂ = 0) com c > 0 — faixas paralelas a q₂
  if (Math.abs(lambda2) <= tol && ratio1 > 0) {
    const u1Offset = Math.sqrt(ratio1);
    if (u1Offset > rClip) {
      return { level, branches: [], labelAnchor: null };
    }
    const posLine: Array<[number, number]> = [
      principalToWorld(u1Offset, -rClip, q1, q2),
      principalToWorld(u1Offset, rClip, q1, q2),
    ];
    const negLine: Array<[number, number]> = [
      principalToWorld(-u1Offset, -rClip, q1, q2),
      principalToWorld(-u1Offset, rClip, q1, q2),
    ];
    const preferred: Array<[number, number]> = [
      principalToWorld(u1Offset, -0.52 * bound, q1, q2),
      principalToWorld(u1Offset, 0.52 * bound, q1, q2),
      principalToWorld(u1Offset, 0, q1, q2),
      principalToWorld(-u1Offset, -0.52 * bound, q1, q2),
    ];
    const labelAnchor = pickVisibleAnchor(preferred, bound);
    return {
      level,
      branches: [
        { points: posLine, closed: false },
        { points: negLine, closed: false },
      ],
      labelAnchor,
    };
  }

  // Caso 4: Semidefinida negativa (λ₁ = 0, λ₂ < 0) com c < 0 — faixas paralelas a q₁
  if (Math.abs(lambda1) <= tol && ratio2 > 0) {
    const u2Offset = Math.sqrt(ratio2);
    if (u2Offset > rClip) {
      return { level, branches: [], labelAnchor: null };
    }
    const posLine: Array<[number, number]> = [
      principalToWorld(-rClip, u2Offset, q1, q2),
      principalToWorld(rClip, u2Offset, q1, q2),
    ];
    const negLine: Array<[number, number]> = [
      principalToWorld(-rClip, -u2Offset, q1, q2),
      principalToWorld(rClip, -u2Offset, q1, q2),
    ];
    const preferred: Array<[number, number]> = [
      principalToWorld(-0.52 * bound, u2Offset, q1, q2),
      principalToWorld(0.52 * bound, u2Offset, q1, q2),
      principalToWorld(0, u2Offset, q1, q2),
      principalToWorld(-0.52 * bound, -u2Offset, q1, q2),
    ];
    const labelAnchor = pickVisibleAnchor(preferred, bound);
    return {
      level,
      branches: [
        { points: posLine, closed: false },
        { points: negLine, closed: false },
      ],
      labelAnchor,
    };
  }

  return { level, branches: [], labelAnchor: null };
}

/**
 * Calcula as retas de energia nula q(x) = 0:
 * - duas assíntotas quando S é indefinida (λ₁ > 0 > λ₂);
 * - uma reta (núcleo ker S) quando S é semidefinida (um autovalor nulo).
 */
export function computeZeroLevelLines(
  analysis: SymmetricSpectralAnalysis,
  bound: number,
): ZeroLevelLine[] {
  const { regime, lambda1, lambda2, q1, q2 } = analysis;

  if (regime === 'indefinida') {
    const absL2 = Math.abs(lambda2);
    const norm = Math.sqrt(lambda1 + absL2);
    const du1 = Math.sqrt(absL2) / norm;
    const du2 = Math.sqrt(lambda1) / norm;

    const dirPlus = principalToWorld(du1, du2, q1, q2);
    const dirMinus = principalToWorld(du1, -du2, q1, q2);

    const lines: ZeroLevelLine[] = [];
    for (const dir of [dirPlus, dirMinus]) {
      const seg = clipParametricLineToBox([0, 0], dir, -bound, bound);
      if (seg) {
        lines.push({ segment: seg, direction: dir, kind: 'asymptote' });
      }
    }
    return lines;
  }

  if (regime === 'semidefinida-positiva') {
    const dir: [number, number] = [q2[0], q2[1]];
    const seg = clipParametricLineToBox([0, 0], dir, -bound, bound);
    return seg ? [{ segment: seg, direction: dir, kind: 'nullspace' }] : [];
  }

  if (regime === 'semidefinida-negativa') {
    const dir: [number, number] = [q1[0], q1[1]];
    const seg = clipParametricLineToBox([0, 0], dir, -bound, bound);
    return seg ? [{ segment: seg, direction: dir, kind: 'nullspace' }] : [];
  }

  return [];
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

function formatTickValue(v: number): string {
  if (Math.abs(v) < 1e-12) return '0';
  return Number.isInteger(v) ? formatPt(v, 0) : formatPt(v, 1);
}

function formatQuadraticExpansion(m: SymmetricMatrix2x2Params): string {
  const terms: string[] = [];
  const pushTerm = (coeff: number, variable: string) => {
    if (Math.abs(coeff) < 1e-9) return;
    const absCoeff = Math.abs(coeff);
    const coeffStr = Math.abs(absCoeff - 1) < 1e-9 ? '' : formatCompactPt(absCoeff);
    if (terms.length === 0) {
      terms.push(`${coeff < 0 ? '−' : ''}${coeffStr}${variable}`);
    } else {
      terms.push(`${coeff < 0 ? ' − ' : ' + '}${coeffStr}${variable}`);
    }
  };
  pushTerm(m.s11, 'x₁²');
  pushTerm(2 * m.s12, 'x₁x₂');
  pushTerm(m.s22, 'x₂²');
  return terms.length > 0 ? terms.join('') : '0';
}

function formatCanonicalExpansion(lambda1: number, lambda2: number): string {
  const terms: string[] = [];
  const pushTerm = (coeff: number, variable: string) => {
    if (Math.abs(coeff) < 1e-9) return;
    const absCoeff = Math.abs(coeff);
    const coeffStr = Math.abs(absCoeff - 1) < 1e-9 ? '' : formatAdaptivePt(absCoeff);
    if (terms.length === 0) {
      terms.push(`${coeff < 0 ? '−' : ''}${coeffStr}${variable}`);
    } else {
      terms.push(`${coeff < 0 ? ' − ' : ' + '}${coeffStr}${variable}`);
    }
  };
  pushTerm(lambda1, 'u₁²');
  pushTerm(lambda2, 'u₂²');
  return terms.length > 0 ? terms.join('') : '0';
}

function clampCoord(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

function getRegimePresentation(analysis: SymmetricSpectralAnalysis): {
  tone: RegimeTone;
  tag: string;
  text: string;
  meta: string;
  shortLabel: string;
} {
  const { regime, lambda1, lambda2, delta1, delta2, isIsotropic, cholesky } = analysis;
  const sigText = `(${analysis.signature[0]}; ${analysis.signature[1]}; ${analysis.signature[2]})`;

  switch (regime) {
    case 'definida-positiva': {
      const choleskyNote = cholesky
        ? ` Fatoração de Cholesky S = LLᵀ existe (L₁₁ = ${formatPt(cholesky.l11, 2)}, L₂₂ = ${formatPt(cholesky.l22, 2)}).`
        : '';
      const shapeNote = isIsotropic
        ? 'Como λ₁ = λ₂ > 0, as curvas de nível são círculos (simetria isotrópica).'
        : `Elipses concêntricas com maior curvatura ao longo de q₁ (λ₁ = ${formatAdaptivePt(lambda1)}) e menor ao longo de q₂ (λ₂ = ${formatAdaptivePt(lambda2)}).`;
      return {
        tone: 'ok',
        tag: isIsotropic
          ? 'Definida positiva (isotrópica) · Mínimo global estrito'
          : 'Definida positiva · Mínimo global estrito em 0',
        text: `${shapeNote} Pelos menores líderes, Δ₁ = ${formatCompactPt(delta1)} > 0 e Δ₂ = ${formatCompactPt(delta2)} > 0.${choleskyNote}`,
        meta: `Sylvester ${sigText} · Cholesky ✓`,
        shortLabel: isIsotropic ? 'Def. pos. (círculos)' : 'Definida positiva',
      };
    }
    case 'indefinida':
      return {
        tone: 'warn',
        tag: 'Indefinida · Ponto de sela (hipérboles)',
        text: `Autovalores de sinais opostos (λ₁ = ${formatAdaptivePt(lambda1)} > 0 > λ₂ = ${formatAdaptivePt(lambda2)}) e Δ₂ = det S = ${formatCompactPt(delta2)} < 0. A superfície sobe em q₁, desce em q₂ e anula-se ao longo de duas retas assintóticas q(x) = 0.`,
        meta: `Sylvester ${sigText} · Δ₂ < 0`,
        shortLabel: 'Indefinida (sela)',
      };
    case 'semidefinida-positiva':
      return {
        tone: 'info',
        tag: 'Semidefinida positiva · Faixas paralelas (λ₂ = 0)',
        text: `Curvatura positiva em q₁ (λ₁ = ${formatAdaptivePt(lambda1)}) e energia nula ao longo do núcleo ker(S) = span(q₂). Como Δ₂ = det S = 0, a matriz é singular e não possui mínimo estrito isolado.`,
        meta: `Sylvester ${sigText} · Δ₂ = 0`,
        shortLabel: 'Semidefinida pos.',
      };
    case 'semidefinida-negativa':
      return {
        tone: 'info',
        tag: 'Semidefinida negativa · Faixas paralelas negativas (λ₁ = 0)',
        text: `Curvatura negativa em q₂ (λ₂ = ${formatAdaptivePt(lambda2)}) e energia nula ao longo do núcleo ker(S) = span(q₁). A forma satisfaz q(x) ≤ 0 em todo ℝ², com Δ₂ = 0.`,
        meta: `Sylvester ${sigText} · Δ₂ = 0`,
        shortLabel: 'Semidefinida neg.',
      };
    case 'definida-negativa':
      return {
        tone: 'info',
        tag: 'Definida negativa · Máximo global estrito em 0',
        text: `Ambos os autovalores são negativos (λ₁ = ${formatAdaptivePt(lambda1)}, λ₂ = ${formatAdaptivePt(lambda2)} < 0), com Δ₁ = ${formatCompactPt(delta1)} < 0 e Δ₂ = ${formatCompactPt(delta2)} > 0. As curvas de nível são elipses de energia negativa (q(x) < 0 para x ≠ 0).`,
        meta: `Sylvester ${sigText} · Δ₁ < 0, Δ₂ > 0`,
        shortLabel: 'Definida negativa',
      };
    case 'nula':
      return {
        tone: 'danger',
        tag: 'Matriz nula · Forma quadrática identicamente nula',
        text: 'Todas as entradas de S são nulas (λ₁ = λ₂ = 0): q(x) ≡ 0 em todo o plano ℝ², sem curvatura nem curvas de nível não triviais.',
        meta: `Sylvester ${sigText} · S = 0`,
        shortLabel: 'Matriz nula',
      };
  }
}

interface LegendSwatchProps {
  color: string;
  dash?: string;
  shape?: 'line' | 'arrow' | 'open-arrow';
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
              strokeWidth={1.9}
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

// Dimensões com área interna estritamente quadrada (408 × 408) para preservar círculos e ortogonalidade q₁ ⊥ q₂ (<= 520px)
const PLOT_WIDTH = 480;
const PLOT_HEIGHT = 472;
const PLOT_MARGIN = { top: 20, right: 24, bottom: 44, left: 48 } as const;
const PLOT_BOUND = 3;
const PLOT_TICKS = [-3, -2, -1, 0, 1, 2, 3] as const;
const PRINCIPAL_ARROW_LEN = 1.35;

function QuadraticFormSpectrumLab(props: QuadraticFormSpectrumProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialState(props), [props]);
  const [state, setState, resetState] = useSyncedProps<SymmetricMatrix2x2Params>(initialState);

  const uid = useId().replace(/:/g, '');
  const clipId = `qform-clip-${uid}`;
  const arrowQ1Id = `qform-arrow-q1-${uid}`;
  const arrowQ2Id = `qform-arrow-q2-${uid}`;

  const analysis = useMemo(() => analyzeSymmetric2x2(state), [state]);
  const activePresetId = useMemo(() => findMatchingPreset(state), [state]);
  const isDefaultState = useMemo(() => matrixEqual(state, initialState), [state, initialState]);
  const regimeView = useMemo(() => getRegimePresentation(analysis), [analysis]);

  const positiveCurves = useMemo(
    () => POSITIVE_LEVELS.map((c) => sampleLevelCurveBranches(analysis, c, PLOT_BOUND)),
    [analysis],
  );
  const negativeCurves = useMemo(
    () => NEGATIVE_LEVELS.map((c) => sampleLevelCurveBranches(analysis, c, PLOT_BOUND)),
    [analysis],
  );
  const zeroLines = useMemo(() => computeZeroLevelLines(analysis, PLOT_BOUND), [analysis]);

  const updateEntry = (key: keyof SymmetricMatrix2x2Params) => (value: number) => {
    setState((prev) => ({ ...prev, [key]: value }));
  };

  const handleSelectPreset = (presetId: string) => {
    const parsed = quadraticPresetSchema.safeParse(presetId);
    if (parsed.success) {
      setState(getPresetMatrix(parsed.data));
    }
  };

  const minorsTone =
    analysis.regime === 'definida-positiva'
      ? 'ok'
      : analysis.regime === 'indefinida'
        ? 'warn'
        : analysis.regime === 'nula'
          ? 'danger'
          : 'info';

  const minorsSublabel =
    analysis.regime === 'definida-positiva'
      ? 'Δ₁ > 0, Δ₂ > 0 (Cholesky ✓)'
      : analysis.regime === 'indefinida'
        ? 'Δ₂ < 0 (sinais opostos)'
        : analysis.regime === 'definida-negativa'
          ? 'Δ₁ < 0, Δ₂ > 0 (máximo)'
          : analysis.regime === 'nula'
            ? 'Δ₁ = 0, Δ₂ = 0 (nula)'
            : 'Δ₂ = 0 (singular)';

  const expandedFormula = useMemo(() => formatQuadraticExpansion(state), [state]);
  const canonicalFormula = useMemo(
    () => formatCanonicalExpansion(analysis.lambda1, analysis.lambda2),
    [analysis.lambda1, analysis.lambda2],
  );

  const vizSubtitle = `q(x) = ${expandedFormula} = ${canonicalFormula} · S = [[${formatCompactPt(state.s11)}; ${formatCompactPt(state.s12)}], [${formatCompactPt(state.s12)}; ${formatCompactPt(state.s22)}]]`;

  const couplingCaption = useMemo(() => {
    if (analysis.regime === 'nula') {
      return 'Com S = 0, todo vetor do plano tem energia nula q(x) = 0. Aumente s₁₁ ou s₂₂ para criar curvatura.';
    }
    if (analysis.couplingThreshold !== null && state.s11 * state.s22 > ZERO_TOL) {
      const absS12 = Math.abs(state.s12);
      const thr = analysis.couplingThreshold;
      const cmp =
        Math.abs(absS12 - thr) < 0.02
          ? '≈'
          : absS12 < thr
            ? '<'
            : '>';
      const transition =
        cmp === '<'
          ? 'elipses fechadas — aumente |s₁₂| acima do limiar para abrir hipérboles (sela).'
          : cmp === '≈'
            ? 'fronteira semidefinida (faixas paralelas com um autovalor nulo).'
            : 'hipérboles de sela com duas assíntotas q(x) = 0.';
      return `Limiar de acoplamento: |s₁₂| = ${formatPt(absS12, 2)} ${cmp} √(s₁₁s₂₂) = ${formatPt(thr, 2)} → ${transition}`;
    }
    return 'Os eixos principais ortogonais q₁ (maior curvatura λ₁) e q₂ (menor curvatura λ₂) eliminam o termo cruzado 2s₁₂x₁x₂ via rotação ortogonal S = QΛQᵀ.';
  }, [analysis.regime, analysis.couplingThreshold, state.s11, state.s12, state.s22]);

  return (
    <LabShell
      ariaLabel="Laboratório interativo de formas quadráticas, eixos principais e assinatura espectral em ℝ²"
      title="Espectro de Formas Quadráticas e Eixos Principais em ℝ²"
      subtitle="Ajuste a matriz simétrica S = [[s₁₁, s₁₂], [s₁₂, s₂₂]] para observar a rotação ortogonal S = QΛQᵀ, a assinatura de Sylvester e a transição entre elipses, faixas paralelas e hipérboles."
      presets={QUADRATIC_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          Dica experimental: parta de <strong>Definida positiva</strong> (s₁₁ = 3, s₂₂ = 2, limiar
          √(s₁₁s₂₂) ≈ <strong>2,45</strong>) e deslize <strong>s₁₂</strong> até cruzar 2,45 para
          ver as elipses esticarem em <strong>faixas paralelas</strong> e depois se abrirem em{' '}
          <strong>hipérboles</strong>. Note que o semieixo <em>menor</em> da elipse alinha-se ao{' '}
          <em>maior</em> autovalor λ₁ (maior curvatura).
        </>
      }
    >
      <RegimeBanner tone={regimeView.tone} tag={regimeView.tag} meta={regimeView.meta}>
        {regimeView.text}
      </RegimeBanner>

      <KpiStrip ariaLabel="Indicadores espectrais e de Sylvester da forma quadrática" columns={4}>
        <KpiCard
          label="Autovalores λ₁ ≥ λ₂"
          value={`${formatAdaptivePt(analysis.lambda1)} ; ${formatAdaptivePt(analysis.lambda2)}`}
          sublabel={`tr = ${formatCompactPt(analysis.trace)} · λ₁λ₂ = ${formatCompactPt(analysis.det)}`}
          tone={regimeView.tone}
        />
        <KpiCard
          label="Assinatura (n₊; n₋; n₀)"
          value={`(${analysis.signature[0]}; ${analysis.signature[1]}; ${analysis.signature[2]})`}
          sublabel={regimeView.shortLabel}
          tone={regimeView.tone}
        />
        <KpiCard
          label="Menores líderes (Δ₁; Δ₂)"
          value={`${formatCompactPt(analysis.delta1)} ; ${formatCompactPt(analysis.delta2)}`}
          sublabel={minorsSublabel}
          tone={minorsTone}
        />
        <KpiCard
          label="Eixos principais θ"
          value={`${formatPt(analysis.thetaDeg, 1)}°`}
          sublabel={
            analysis.regime === 'nula'
              ? 'Sem curvatura (S = 0)'
              : analysis.isIsotropic
                ? 'Isotrópica (qualquer base ⊥)'
                : 'q₁ ⊥ q₂ (QᵀQ = I₂)'
          }
          tone={analysis.isIsotropic ? 'info' : 'accent'}
        />
      </KpiStrip>

      <VizPanel
        title="Curvas de Nível q(x) = c e Eixos Principais Ortogonais"
        subtitle={vizSubtitle}
        legend={
          <>
            <LegendSwatch color={CHART_COLORS[0]} shape="line" label="q(x) = +1, +3, +6" />
            <LegendSwatch
              color={CHART_COLORS[3]}
              dash="7 4"
              shape="line"
              label="q(x) = −1, −3, −6"
            />
            <LegendSwatch
              color={CHART_COLORS[5]}
              dash="2.5 3.5"
              shape="line"
              label="q(x) = 0 (assíntota / núcleo)"
            />
            <LegendSwatch color={CHART_COLORS[1]} shape="arrow" label="q₁ (λ₁)" />
            <LegendSwatch color={CHART_COLORS[2]} shape="open-arrow" label="q₂ (λ₂)" />
          </>
        }
        caption={couplingCaption}
      >
        <div style={{ maxWidth: '500px', margin: '0 auto' }}>
          <SvgPlotFrame
            ariaLabel={`Curvas de nível da forma quadrática q(x) = ${expandedFormula}. Regime: ${regimeView.shortLabel}. Autovalores λ₁ = ${formatAdaptivePt(analysis.lambda1)} e λ₂ = ${formatAdaptivePt(analysis.lambda2)}. Eixos principais ortogonais em ${formatPt(analysis.thetaDeg, 1)} graus.`}
            width={PLOT_WIDTH}
            height={PLOT_HEIGHT}
            margin={PLOT_MARGIN}
            xDomain={[-PLOT_BOUND, PLOT_BOUND]}
            yDomain={[-PLOT_BOUND, PLOT_BOUND]}
            xTicks={PLOT_TICKS}
            yTicks={PLOT_TICKS}
            formatXTick={formatTickValue}
            formatYTick={formatTickValue}
            xLabel="x₁"
            yLabel="x₂"
            showGrid={false}
            showZeroLines={true}
          >
            {({ innerWidth, innerHeight, xScale, yScale }) => {
              const ox = xScale(0);
              const oy = yScale(0);

              const buildPath = (branch: LevelCurveBranch): string => {
                if (branch.points.length < 2) return '';
                const d = branch.points
                  .map(
                    ([px, py], idx) =>
                      `${idx === 0 ? 'M' : 'L'} ${xScale(px).toFixed(2)} ${yScale(py).toFixed(2)}`,
                  )
                  .join(' ');
                return branch.closed ? `${d} Z` : d;
              };

              // Retas completas dos eixos principais (sutis de fundo)
              const q1FullSeg = clipParametricLineToBox([0, 0], analysis.q1, -PLOT_BOUND, PLOT_BOUND);
              const q2FullSeg = clipParametricLineToBox([0, 0], analysis.q2, -PLOT_BOUND, PLOT_BOUND);

              // Pontas dos vetores principais q₁ e q₂
              const q1TipX = xScale(PRINCIPAL_ARROW_LEN * analysis.q1[0]);
              const q1TipY = yScale(PRINCIPAL_ARROW_LEN * analysis.q1[1]);
              const q2TipX = xScale(PRINCIPAL_ARROW_LEN * analysis.q2[0]);
              const q2TipY = yScale(PRINCIPAL_ARROW_LEN * analysis.q2[1]);

              // Marcador geométrico de ângulo reto ⊥ na origem em pixels de tela
              const p1ScreenX = analysis.q1[0];
              const p1ScreenY = -analysis.q1[1];
              const p2ScreenX = analysis.q2[0];
              const p2ScreenY = -analysis.q2[1];
              const orthoSize = 11;
              const oA = [ox + orthoSize * p1ScreenX, oy + orthoSize * p1ScreenY];
              const oC = [
                ox + orthoSize * (p1ScreenX + p2ScreenX),
                oy + orthoSize * (p1ScreenY + p2ScreenY),
              ];
              const oB = [ox + orthoSize * p2ScreenX, oy + orthoSize * p2ScreenY];
              const orthoPath = `M ${oA[0].toFixed(2)} ${oA[1].toFixed(2)} L ${oC[0].toFixed(2)} ${oC[1].toFixed(2)} L ${oB[0].toFixed(2)} ${oB[1].toFixed(2)}`;

              // Posicionamento dos rótulos q₁ e q₂
              const q1LblX = clampCoord(q1TipX + p1ScreenX * 16, 20, innerWidth - 20);
              const q1LblY = clampCoord(q1TipY + p1ScreenY * 16 + 4, 15, innerHeight - 10);
              const q2LblX = clampCoord(q2TipX + p2ScreenX * 16, 20, innerWidth - 20);
              const q2LblY = clampCoord(q2TipY + p2ScreenY * 16 + 4, 15, innerHeight - 10);

              // Âncora do rótulo q = 0 (primeira linha nula)
              const zeroLabelPos = (() => {
                if (zeroLines.length === 0) return null;
                const seg = zeroLines[0].segment;
                // Escolher um ponto a ~72% da origem até a borda do primeiro extremo
                const targetX = seg[1][0] * 0.72;
                const targetY = seg[1][1] * 0.72;
                return {
                  x: clampCoord(xScale(targetX), 32, innerWidth - 32),
                  y: clampCoord(yScale(targetY) - 8, 16, innerHeight - 12),
                  text: zeroLines[0].kind === 'nullspace' ? 'q = 0 (núcleo)' : 'q = 0',
                };
              })();

              return (
                <>
                  <defs>
                    <clipPath id={clipId}>
                      <rect x={0} y={0} width={innerWidth} height={innerHeight} />
                    </clipPath>

                    {/* Seta cheia para eixo principal q₁ (maior curvatura λ₁) */}
                    <marker
                      id={arrowQ1Id}
                      viewBox="0 0 10 10"
                      refX={8.5}
                      refY={5}
                      markerWidth={6.5}
                      markerHeight={6.5}
                      orient="auto"
                    >
                      <path d="M 0 1.4 L 9.2 5 L 0 8.6 z" fill={CHART_COLORS[1]} />
                    </marker>

                    {/* Seta aberta (chevron) para eixo principal q₂ (menor curvatura λ₂) */}
                    <marker
                      id={arrowQ2Id}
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
                        stroke={CHART_COLORS[2]}
                        strokeWidth={2.2}
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </marker>
                  </defs>

                  <g clipPath={`url(#${clipId})`}>
                    {/* 1. Grade cartesiana sutil em --line */}
                    <g aria-hidden="true">
                      {PLOT_TICKS.map((k) => {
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

                    {/* 2. Plano nulo quando S = 0 */}
                    {analysis.regime === 'nula' && (
                      <rect
                        x={0}
                        y={0}
                        width={innerWidth}
                        height={innerHeight}
                        fill={SVG_TOKENS.dangerSoft}
                        fillOpacity={0.35}
                      />
                    )}

                    {/* 3. Retas de suporte sutis dos eixos principais q₁ e q₂ */}
                    {analysis.regime !== 'nula' && q1FullSeg && (
                      <line
                        x1={xScale(q1FullSeg[0][0])}
                        y1={yScale(q1FullSeg[0][1])}
                        x2={xScale(q1FullSeg[1][0])}
                        y2={yScale(q1FullSeg[1][1])}
                        stroke={CHART_COLORS[1]}
                        strokeWidth={1.1}
                        strokeOpacity={0.28}
                      />
                    )}
                    {analysis.regime !== 'nula' && q2FullSeg && (
                      <line
                        x1={xScale(q2FullSeg[0][0])}
                        y1={yScale(q2FullSeg[0][1])}
                        x2={xScale(q2FullSeg[1][0])}
                        y2={yScale(q2FullSeg[1][1])}
                        stroke={CHART_COLORS[2]}
                        strokeWidth={1.1}
                        strokeOpacity={0.28}
                      />
                    )}

                    {/* 4. Curvas de nível positivas c ∈ {1, 3, 6} (--chart-1, contínuo) */}
                    {positiveCurves.map((curve, idx) => (
                      <g key={`pos-c-${curve.level}`}>
                        {curve.branches.map((branch, bIdx) => (
                          <path
                            key={`pos-b-${bIdx}`}
                            d={buildPath(branch)}
                            fill="none"
                            stroke={CHART_COLORS[0]}
                            strokeWidth={idx === 1 ? 2.1 : 1.75}
                            strokeOpacity={idx === 0 ? 0.95 : idx === 1 ? 0.88 : 0.78}
                          />
                        ))}
                      </g>
                    ))}

                    {/* 5. Curvas de nível negativas c ∈ {−1, −3, −6} (--chart-4, tracejado) */}
                    {negativeCurves.map((curve, idx) => (
                      <g key={`neg-c-${curve.level}`}>
                        {curve.branches.map((branch, bIdx) => (
                          <path
                            key={`neg-b-${bIdx}`}
                            d={buildPath(branch)}
                            fill="none"
                            stroke={CHART_COLORS[3]}
                            strokeWidth={idx === 1 ? 2.1 : 1.75}
                            strokeDasharray="7 4"
                            strokeOpacity={idx === 0 ? 0.95 : idx === 1 ? 0.88 : 0.78}
                          />
                        ))}
                      </g>
                    ))}

                    {/* 6. Retas assintóticas ou direção de energia nula q(x) = 0 (--chart-6, pontilhado) */}
                    {zeroLines.map((zl, idx) => (
                      <line
                        key={`zero-line-${idx}`}
                        x1={xScale(zl.segment[0][0])}
                        y1={yScale(zl.segment[0][1])}
                        x2={xScale(zl.segment[1][0])}
                        y2={yScale(zl.segment[1][1])}
                        stroke={CHART_COLORS[5]}
                        strokeWidth={2}
                        strokeDasharray="2.5 3.5"
                        strokeOpacity={0.92}
                      />
                    ))}

                    {/* 7. Eixos principais ortogonais q₁ (--chart-2) e q₂ (--chart-3) + marcador ⊥ */}
                    {analysis.regime !== 'nula' && (
                      <g>
                        {/* Quadradinho de ortogonalidade ⊥ na origem */}
                        <path
                          d={orthoPath}
                          fill="none"
                          stroke={SVG_TOKENS.ink}
                          strokeWidth={1.35}
                          strokeOpacity={0.85}
                        />

                        {/* Vetor principal q₁ (maior curvatura λ₁) */}
                        <line
                          x1={ox}
                          y1={oy}
                          x2={q1TipX}
                          y2={q1TipY}
                          stroke={CHART_COLORS[1]}
                          strokeWidth={2.7}
                          markerEnd={`url(#${arrowQ1Id})`}
                        />

                        {/* Vetor principal q₂ (menor curvatura λ₂) */}
                        <line
                          x1={ox}
                          y1={oy}
                          x2={q2TipX}
                          y2={q2TipY}
                          stroke={CHART_COLORS[2]}
                          strokeWidth={2.4}
                          markerEnd={`url(#${arrowQ2Id})`}
                        />
                      </g>
                    )}

                    {/* Origem (0; 0) */}
                    <circle
                      cx={ox}
                      cy={oy}
                      r={3.4}
                      fill={SVG_TOKENS.ink}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={1.5}
                    />
                  </g>

                  {/* Rótulos diretos das curvas positivas (+1, +3, +6) */}
                  {positiveCurves.map((curve) => {
                    if (!curve.labelAnchor) return null;
                    return (
                      <text
                        key={`pos-lbl-${curve.level}`}
                        x={xScale(curve.labelAnchor[0])}
                        y={yScale(curve.labelAnchor[1]) + 4}
                        textAnchor="middle"
                        fill={CHART_COLORS[0]}
                        fontSize={11}
                        fontWeight={700}
                        fontFamily={SVG_TOKENS.fontMono}
                        paintOrder="stroke"
                        stroke={SVG_TOKENS.paper}
                        strokeWidth={3.6}
                      >
                        {`+${curve.level}`}
                      </text>
                    );
                  })}

                  {/* Rótulos diretos das curvas negativas (−1, −3, −6) */}
                  {negativeCurves.map((curve) => {
                    if (!curve.labelAnchor) return null;
                    return (
                      <text
                        key={`neg-lbl-${curve.level}`}
                        x={xScale(curve.labelAnchor[0])}
                        y={yScale(curve.labelAnchor[1]) + 4}
                        textAnchor="middle"
                        fill={CHART_COLORS[3]}
                        fontSize={11}
                        fontWeight={700}
                        fontFamily={SVG_TOKENS.fontMono}
                        paintOrder="stroke"
                        stroke={SVG_TOKENS.paper}
                        strokeWidth={3.6}
                      >
                        {`−${Math.abs(curve.level)}`}
                      </text>
                    );
                  })}

                  {/* Rótulo direto da reta q = 0 (assíntota / núcleo) */}
                  {zeroLabelPos && (
                    <text
                      x={zeroLabelPos.x}
                      y={zeroLabelPos.y}
                      textAnchor="middle"
                      fill={CHART_COLORS[5]}
                      fontSize={11}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontSans}
                      paintOrder="stroke"
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={3.6}
                    >
                      {zeroLabelPos.text}
                    </text>
                  )}

                  {/* Rótulos diretos dos eixos principais q₁ e q₂ */}
                  {analysis.regime !== 'nula' && (
                    <>
                      <text
                        x={q1LblX}
                        y={q1LblY}
                        textAnchor="middle"
                        fill={CHART_COLORS[1]}
                        fontSize={12}
                        fontWeight={700}
                        fontFamily={SVG_TOKENS.fontSans}
                        paintOrder="stroke"
                        stroke={SVG_TOKENS.paper}
                        strokeWidth={3.8}
                      >
                        q₁
                      </text>
                      <text
                        x={q2LblX}
                        y={q2LblY}
                        textAnchor="middle"
                        fill={CHART_COLORS[2]}
                        fontSize={12}
                        fontWeight={700}
                        fontFamily={SVG_TOKENS.fontSans}
                        paintOrder="stroke"
                        stroke={SVG_TOKENS.paper}
                        strokeWidth={3.8}
                      >
                        q₂
                      </text>
                    </>
                  )}

                  {/* Selo visual quando matriz nula S = 0 */}
                  {analysis.regime === 'nula' && (
                    <g transform="translate(104, 184)">
                      <rect
                        x={0}
                        y={0}
                        width={200}
                        height={34}
                        rx={6}
                        fill={SVG_TOKENS.dangerSoft}
                        stroke={SVG_TOKENS.danger}
                        strokeWidth={1.3}
                      />
                      <text
                        x={100}
                        y={21}
                        textAnchor="middle"
                        fill={SVG_TOKENS.danger}
                        fontSize={11.5}
                        fontWeight={700}
                        fontFamily={SVG_TOKENS.fontSans}
                      >
                        q(x) ≡ 0 em todo ℝ²
                      </text>
                    </g>
                  )}
                </>
              );
            }}
          </SvgPlotFrame>
        </div>
      </VizPanel>

      {/* 3 controles deslizantes para a matriz simétrica S = [[s₁₁, s₁₂], [s₁₂, s₂₂]] */}
      <ControlsGrid cols={3}>
        <ParamSlider
          label="s₁₁"
          value={state.s11}
          min={-4}
          max={4}
          step={0.1}
          decimals={1}
          showBounds={true}
          onChange={updateEntry('s11')}
        />
        <ParamSlider
          label="s₁₂ (acoplamento)"
          value={state.s12}
          min={-4}
          max={4}
          step={0.1}
          decimals={1}
          showBounds={true}
          onChange={updateEntry('s12')}
        />
        <ParamSlider
          label="s₂₂"
          value={state.s22}
          min={-4}
          max={4}
          step={0.1}
          decimals={1}
          showBounds={true}
          onChange={updateEntry('s22')}
        />
      </ControlsGrid>
    </LabShell>
  );
}

export const quadraticFormSpectrumWidget: WidgetDefinition<QuadraticFormSpectrumProps> = {
  id: 'quadratic-form-spectrum',
  bookSlug: 'algebra-linear',
  kind: 'interactive_lab',
  title: 'Espectro de Formas Quadráticas e Eixos Principais',
  propsSchema: quadraticFormSpectrumPropsSchema,
  defaultProps: DEFAULT_QUADRATIC_FORM_PROPS,
  Component: QuadraticFormSpectrumLab,
};
