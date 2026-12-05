import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const eigenDynamicsMarkovPropsSchema = z
  .object({
    mode: z.enum(['continuo', 'discreto', 'markov']).default('continuo'),
    preset: z.string().optional(),
  })
  .strict();

export type EigenDynamicsMarkovProps = z.infer<typeof eigenDynamicsMarkovPropsSchema>;
export type LabMode = 'continuo' | 'discreto' | 'markov';

export const EIGEN_DYNAMICS_DEFAULT_PROPS: EigenDynamicsMarkovProps = {
  mode: 'continuo',
  preset: 'espiral-estavel',
};

interface Mat2 {
  a: number;
  b: number;
  c: number;
  d: number;
}

interface Vec2 {
  x: number;
  y: number;
}

export interface ComplexNum {
  re: number;
  im: number;
}

export interface Eigen2x2Analysis {
  eigs: [ComplexNum, ComplexNum];
  isComplex: boolean;
  eigenvectors: [Vec2, Vec2] | null;
  maxRe: number;
  spectralRadius: number;
}

interface DynPreset2x2 {
  id: string;
  label: string;
  ariaLabel: string;
  matrix: Mat2;
  x0: Vec2;
  seedRadius: number;
  summary: string;
}

interface MarkovPreset3x3 {
  id: string;
  label: string;
  ariaLabel: string;
  matrix: [
    [number, number, number],
    [number, number, number],
    [number, number, number],
  ];
  summary: string;
}

const CONTINUOUS_PRESETS: DynPreset2x2[] = [
  {
    id: 'no-estavel',
    label: 'Nó estável',
    ariaLabel: 'Preset contínuo nó estável com dois autovalores reais negativos',
    matrix: { a: -1.6, b: 0.6, c: 0.4, d: -0.8 },
    x0: { x: 2.1, y: -1.3 },
    seedRadius: 2.2,
    summary: 'λ₁, λ₂ ∈ ℝ com λ₁, λ₂ < 0: todas as trajetórias convergem à origem.',
  },
  {
    id: 'sela',
    label: 'Sela',
    ariaLabel: 'Preset contínuo ponto de sela com autovalores reais de sinais opostos',
    matrix: { a: 0.8, b: 0.9, c: 0.6, d: -0.5 },
    x0: { x: -1.5, y: 1.75 },
    seedRadius: 2.1,
    summary: 'λ₁ > 0 e λ₂ < 0: contrai na reta própria estável e diverge na instável.',
  },
  {
    id: 'espiral-estavel',
    label: 'Espiral estável',
    ariaLabel: 'Preset contínuo espiral estável com autovalores complexos no semiplano esquerdo',
    matrix: { a: -0.35, b: -1.3, c: 1.3, d: -0.35 },
    x0: { x: 2.1, y: 0.4 },
    seedRadius: 2.2,
    summary: 'Re(λ) < 0 e Im(λ) ≠ 0: rotação amortecida em espiral até a origem.',
  },
  {
    id: 'espiral-instavel',
    label: 'Espiral instável',
    ariaLabel: 'Preset contínuo espiral instável com autovalores complexos no semiplano direito',
    matrix: { a: 0.22, b: -1.2, c: 1.2, d: 0.22 },
    x0: { x: 0.55, y: 0.2 },
    seedRadius: 0.55,
    summary: 'Re(λ) > 0 e Im(λ) ≠ 0: oscilação crescente afastando-se da origem.',
  },
];

const DISCRETE_PRESETS: DynPreset2x2[] = [
  {
    id: 'no-estavel',
    label: 'Nó estável',
    ariaLabel: 'Preset discreto nó estável com autovalores reais dentro do disco unitário',
    matrix: { a: 0.78, b: 0.14, c: 0.08, d: 0.52 },
    x0: { x: 2.1, y: -1.4 },
    seedRadius: 2.2,
    summary: '|λ₁|, |λ₂| < 1: saltos discretos Aᵏx₀ encolhem geometricamente até 0.',
  },
  {
    id: 'sela',
    label: 'Sela',
    ariaLabel: 'Preset discreto ponto de sela com um autovalor maior que 1 e outro menor que 1',
    matrix: { a: 1.15, b: 0.25, c: 0.2, d: 0.65 },
    x0: { x: -0.45, y: 1.65 },
    seedRadius: 1.4,
    summary: 'λ₁ > 1 e |λ₂| < 1: órbita contrai ao longo de v₂ e escapa ao longo de v₁.',
  },
  {
    id: 'espiral-estavel',
    label: 'Espiral estável',
    ariaLabel: 'Preset discreto espiral estável com módulo 0,90 menor que 1',
    matrix: { a: 0.72, b: -0.54, c: 0.54, d: 0.72 },
    x0: { x: 2.2, y: 0.2 },
    seedRadius: 2.2,
    summary: '|λ| = 0,90 < 1: cada passo gira 36,9° e contrai o raio por 0,90.',
  },
  {
    id: 'centro',
    label: 'Centro (|λ| = 1)',
    ariaLabel: 'Preset discreto rotação pura no círculo unitário com módulo igual a 1',
    matrix: { a: 0.8, b: -0.6, c: 0.6, d: 0.8 },
    x0: { x: 1.8, y: 0.3 },
    seedRadius: 1.85,
    summary: '|λ| = 1,00: matriz ortogonal preserva ‖xₖ‖₂ em órbitas circulares estáveis.',
  },
];

const MARKOV_PRESETS: MarkovPreset3x3[] = [
  {
    id: 'ergodica',
    label: 'Ergódica rápida',
    ariaLabel: 'Cadeia de Markov ergódica rápida com lacuna espectral grande',
    matrix: [
      [0.5, 0.3, 0.2],
      [0.3, 0.5, 0.3],
      [0.2, 0.2, 0.5],
    ],
    summary: '|λ₂| = 0,30 e lacuna 1 − |λ₂| = 0,70: mistura rápida até π*.',
  },
  {
    id: 'quase-desconexa',
    label: 'Quase desconexa (|λ₂| = 0,95)',
    ariaLabel: 'Cadeia de Markov quase desconexa com segundo autovalor próximo de 0,95',
    matrix: [
      [0.67, 0.3, 0.01],
      [0.3, 0.67, 0.01],
      [0.03, 0.03, 0.98],
    ],
    summary: 'Gargalo entre {1, 2} e {3} gera |λ₂| = 0,95 e convergência lenta (lacuna 0,05).',
  },
  {
    id: 'periodica',
    label: 'Periódica (período 3)',
    ariaLabel: 'Cadeia de Markov periódica de período 3 com autovalores no círculo unitário',
    matrix: [
      [0.0, 0.0, 1.0],
      [1.0, 0.0, 0.0],
      [0.0, 1.0, 0.0],
    ],
    summary: 'Autovalores são raízes cúbicas da unidade (|λ₂| = 1): oscila sem convergir.',
  },
];

const MARKOV_PI0_OPTIONS: { id: string; label: string; vec: [number, number, number] }[] = [
  { id: 'e1', label: 'π₀ = (1; 0; 0)', vec: [1, 0, 0] },
  { id: 'e3', label: 'π₀ = (0; 0; 1)', vec: [0, 0, 1] },
  { id: 'mix', label: 'π₀ = (0,7; 0,2; 0,1)', vec: [0.7, 0.2, 0.1] },
];

const MARKOV_MAX_K = 40;

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  const fixed = safe.toFixed(digits).replace('.', ',');
  return fixed.startsWith('-') ? `−${fixed.slice(1)}` : fixed;
}

function formatComplexPt(z: ComplexNum, digits = 2): string {
  const reStr = formatPt(z.re, digits);
  if (Math.abs(z.im) < 1e-4) return reStr;
  const imAbs = formatPt(Math.abs(z.im), digits);
  return `${reStr} ${z.im >= 0 ? '+' : '−'} ${imAbs}i`;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function complexMod(z: ComplexNum): number {
  return Math.hypot(z.re, z.im);
}

export function analyzeEigen2x2(m: Mat2): Eigen2x2Analysis {
  const tr = m.a + m.d;
  const det = m.a * m.d - m.b * m.c;
  const disc = tr * tr - 4 * det;

  if (disc >= -1e-12) {
    const root = Math.sqrt(Math.max(0, disc));
    const l1 = 0.5 * (tr + root);
    const l2 = 0.5 * (tr - root);

    const findRealEigvec = (lam: number): Vec2 => {
      const r1x = -m.b;
      const r1y = m.a - lam;
      const n1 = Math.hypot(r1x, r1y);
      const r2x = m.d - lam;
      const r2y = -m.c;
      const n2 = Math.hypot(r2x, r2y);
      if (n1 >= n2 && n1 > 1e-10) return { x: r1x / n1, y: r1y / n1 };
      if (n2 > 1e-10) return { x: r2x / n2, y: r2y / n2 };
      return { x: 1, y: 0 };
    };

    const v1 = findRealEigvec(l1);
    let v2 = findRealEigvec(l2);
    if (Math.abs(v1.x * v2.y - v1.y * v2.x) < 1e-6 && Math.abs(l1 - l2) < 1e-9) {
      v2 = { x: -v1.y, y: v1.x };
    }

    return {
      eigs: [
        { re: l1, im: 0 },
        { re: l2, im: 0 },
      ],
      isComplex: false,
      eigenvectors: [v1, v2],
      maxRe: Math.max(l1, l2),
      spectralRadius: Math.max(Math.abs(l1), Math.abs(l2)),
    };
  }

  const re = 0.5 * tr;
  const im = 0.5 * Math.sqrt(-disc);
  return {
    eigs: [
      { re, im },
      { re, im: -im },
    ],
    isComplex: true,
    eigenvectors: null,
    maxRe: re,
    spectralRadius: Math.hypot(re, im),
  };
}

/**
 * Integra dx/dt = A x via RK4 (dt = 0,025) de 0 até tMax.
 */
function integrateContinuousOrbit(m: Mat2, x0: Vec2, tMax: number, dt = 0.025, bound = 4.5): Vec2[] {
  const pts: Vec2[] = [{ ...x0 }];
  let x = x0.x;
  let y = x0.y;
  const steps = Math.max(1, Math.round(tMax / dt));
  const h = tMax / steps;

  const f = (px: number, py: number): Vec2 => ({
    x: m.a * px + m.b * py,
    y: m.c * px + m.d * py,
  });

  for (let i = 0; i < steps; i += 1) {
    const k1 = f(x, y);
    const k2 = f(x + 0.5 * h * k1.x, y + 0.5 * h * k1.y);
    const k3 = f(x + 0.5 * h * k2.x, y + 0.5 * h * k2.y);
    const k4 = f(x + h * k3.x, y + h * k3.y);
    x += (h / 6) * (k1.x + 2 * k2.x + 2 * k3.x + k4.x);
    y += (h / 6) * (k1.y + 2 * k2.y + 2 * k3.y + k4.y);
    pts.push({ x, y });
    if (Math.hypot(x, y) > bound) break;
  }
  return pts;
}

function evalContinuousAt(m: Mat2, x0: Vec2, t: number): Vec2 {
  if (t <= 1e-9) return { ...x0 };
  const pts = integrateContinuousOrbit(m, x0, t, 0.02, 50);
  return pts[pts.length - 1];
}

function computeDiscreteOrbit(m: Mat2, x0: Vec2, maxK: number, bound = 4.8): Vec2[] {
  const pts: Vec2[] = [{ ...x0 }];
  let x = x0.x;
  let y = x0.y;
  for (let k = 0; k < maxK; k += 1) {
    const nx = m.a * x + m.b * y;
    const ny = m.c * x + m.d * y;
    x = nx;
    y = ny;
    pts.push({ x, y });
    if (Math.hypot(x, y) > bound) break;
  }
  return pts;
}

export interface MarkovAnalysis {
  eigs: [ComplexNum, ComplexNum, ComplexNum];
  lambda2Abs: number;
  spectralGap: number;
  stationary: [number, number, number];
  trajectory: [number, number, number][];
}

function solveLinear3x3(A: number[][], b: number[]): [number, number, number] {
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < 3; col += 1) {
    let pivotRow = col;
    for (let r = col + 1; r < 3; r += 1) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivotRow][col])) pivotRow = r;
    }
    const tmp = M[col];
    M[col] = M[pivotRow];
    M[pivotRow] = tmp;
    const piv = M[col][col];
    if (Math.abs(piv) < 1e-12) return [1 / 3, 1 / 3, 1 / 3];
    for (let r = col + 1; r < 3; r += 1) {
      const factor = M[r][col] / piv;
      for (let c = col; c < 4; c += 1) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }
  const x: [number, number, number] = [0, 0, 0];
  for (let i = 2; i >= 0; i -= 1) {
    let sum = M[i][3];
    for (let j = i + 1; j < 3; j += 1) sum -= M[i][j] * x[j];
    x[i] = sum / M[i][i];
  }
  return x;
}

/**
 * Análise espectral exata de matriz estocástica por colunas 3x3:
 * Como 1ᵀP = 1ᵀ, λ₁ = 1 é garantido; os demais satisfazem λ² - (tr(P)-1)λ + det(P) = 0.
 */
export function analyzeMarkov3x3(
  P: [[number, number, number], [number, number, number], [number, number, number]],
  pi0: [number, number, number],
  maxK = MARKOV_MAX_K,
): MarkovAnalysis {
  const tr = P[0][0] + P[1][1] + P[2][2];
  const det =
    P[0][0] * (P[1][1] * P[2][2] - P[1][2] * P[2][1]) -
    P[0][1] * (P[1][0] * P[2][2] - P[1][2] * P[2][0]) +
    P[0][2] * (P[1][0] * P[2][1] - P[1][1] * P[2][0]);

  const s = tr - 1;
  const disc = s * s - 4 * det;
  let l2: ComplexNum;
  let l3: ComplexNum;
  if (disc >= -1e-12) {
    const r = Math.sqrt(Math.max(0, disc));
    const a = 0.5 * (s + r);
    const b = 0.5 * (s - r);
    if (Math.abs(a) >= Math.abs(b)) {
      l2 = { re: a, im: 0 };
      l3 = { re: b, im: 0 };
    } else {
      l2 = { re: b, im: 0 };
      l3 = { re: a, im: 0 };
    }
  } else {
    const re = 0.5 * s;
    const im = 0.5 * Math.sqrt(-disc);
    l2 = { re, im };
    l3 = { re, im: -im };
  }

  const lambda2Abs = Math.max(complexMod(l2), complexMod(l3));
  const spectralGap = Math.max(0, 1 - lambda2Abs);

  // Resolve (P - I)π* = 0 com restrição π₁* + π₂* + π₃* = 1
  const sys = [
    [P[0][0] - 1, P[0][1], P[0][2]],
    [P[1][0], P[1][1] - 1, P[1][2]],
    [1, 1, 1],
  ];
  const stationary = solveLinear3x3(sys, [0, 0, 1]);

  const trajectory: [number, number, number][] = [[...pi0]];
  let cur: [number, number, number] = [...pi0];
  for (let k = 0; k < maxK; k += 1) {
    const next: [number, number, number] = [
      P[0][0] * cur[0] + P[0][1] * cur[1] + P[0][2] * cur[2],
      P[1][0] * cur[0] + P[1][1] * cur[1] + P[1][2] * cur[2],
      P[2][0] * cur[0] + P[2][1] * cur[1] + P[2][2] * cur[2],
    ];
    cur = next;
    trajectory.push(next);
  }

  return {
    eigs: [{ re: 1, im: 0 }, l2, l3],
    lambda2Abs,
    spectralGap,
    stationary,
    trajectory,
  };
}

function resolvePresetId(mode: LabMode, requested?: string): string {
  if (mode === 'continuo') {
    const match = CONTINUOUS_PRESETS.find((p) => p.id === requested);
    return match ? match.id : 'espiral-estavel';
  }
  if (mode === 'discreto') {
    if (requested === 'espiral-instavel') return 'centro';
    const match = DISCRETE_PRESETS.find((p) => p.id === requested);
    return match ? match.id : 'espiral-estavel';
  }
  const match = MARKOV_PRESETS.find((p) => p.id === requested);
  return match ? match.id : 'quase-desconexa';
}

function EigenDynamicsMarkovLabComponent(props: EigenDynamicsMarkovProps) {
  const uid = useId();
  const [mode, setMode] = useState<LabMode>(props.mode);
  const [contPresetId, setContPresetId] = useState<string>(() =>
    resolvePresetId('continuo', props.mode === 'continuo' ? props.preset : undefined),
  );
  const [discPresetId, setDiscPresetId] = useState<string>(() =>
    resolvePresetId('discreto', props.mode === 'discreto' ? props.preset : undefined),
  );
  const [markovPresetId, setMarkovPresetId] = useState<string>(() =>
    resolvePresetId('markov', props.mode === 'markov' ? props.preset : undefined),
  );

  const [contTime, setContTime] = useState<number>(1.4);
  const [discStep, setDiscStep] = useState<number>(4);
  const [markovStep, setMarkovStep] = useState<number>(15);
  const [pi0Id, setPi0Id] = useState<string>('e1');

  useEffect(() => {
    setMode(props.mode);
    if (props.preset) {
      if (props.mode === 'continuo') setContPresetId(resolvePresetId('continuo', props.preset));
      if (props.mode === 'discreto') setDiscPresetId(resolvePresetId('discreto', props.preset));
      if (props.mode === 'markov') setMarkovPresetId(resolvePresetId('markov', props.preset));
    }
  }, [props.mode, props.preset]);

  const activeDynPreset = useMemo(() => {
    if (mode === 'continuo') {
      return CONTINUOUS_PRESETS.find((p) => p.id === contPresetId) ?? CONTINUOUS_PRESETS[0];
    }
    return DISCRETE_PRESETS.find((p) => p.id === discPresetId) ?? DISCRETE_PRESETS[0];
  }, [mode, contPresetId, discPresetId]);

  const dynEigen = useMemo(() => analyzeEigen2x2(activeDynPreset.matrix), [activeDynPreset]);

  const activeMarkovPreset = useMemo(
    () => MARKOV_PRESETS.find((p) => p.id === markovPresetId) ?? MARKOV_PRESETS[0],
    [markovPresetId],
  );
  const activePi0 = useMemo(
    () => MARKOV_PI0_OPTIONS.find((o) => o.id === pi0Id) ?? MARKOV_PI0_OPTIONS[0],
    [pi0Id],
  );
  const markovInfo = useMemo(
    () => analyzeMarkov3x3(activeMarkovPreset.matrix, activePi0.vec, MARKOV_MAX_K),
    [activeMarkovPreset, activePi0],
  );

  // Geometria dos SVGs (320×320 lado a lado)
  const pSize = 320;
  const pPad = 26;
  const pExtent = 2.8;
  const pCx = pSize / 2;
  const pCy = pSize / 2;
  const pScale = (pSize / 2 - pPad) / pExtent;
  const pToX = (x: number) => pCx + x * pScale;
  const pToY = (y: number) => pCy - y * pScale;

  // Plano complexo (320×320)
  const cExtent = mode === 'continuo' ? 2.2 : 1.5;
  const cScale = (pSize / 2 - pPad) / cExtent;
  const cToX = (re: number) => pCx + re * cScale;
  const cToY = (im: number) => pCy - im * cScale;

  // Trajetórias de fundo no plano de fase (modo contínuo e discreto)
  const bgOrbits = useMemo(() => {
    if (mode === 'markov') return [];
    const seeds: Vec2[] = [];
    const r = activeDynPreset.seedRadius;
    const count = 8;
    for (let i = 0; i < count; i += 1) {
      const ang = (2 * Math.PI * i) / count + 0.22;
      seeds.push({ x: r * Math.cos(ang), y: r * Math.sin(ang) });
    }
    if (mode === 'continuo') {
      return seeds.map((s) => integrateContinuousOrbit(activeDynPreset.matrix, s, 6.0, 0.03, 4.2));
    }
    return seeds.map((s) => computeDiscreteOrbit(activeDynPreset.matrix, s, 14, 4.2));
  }, [mode, activeDynPreset]);

  const primaryOrbit = useMemo(() => {
    if (mode === 'continuo') {
      return integrateContinuousOrbit(activeDynPreset.matrix, activeDynPreset.x0, 5.5, 0.025, 4.5);
    }
    if (mode === 'discreto') {
      return computeDiscreteOrbit(activeDynPreset.matrix, activeDynPreset.x0, 16, 4.8);
    }
    return [];
  }, [mode, activeDynPreset]);

  const currentDynState = useMemo(() => {
    if (mode === 'continuo') {
      return evalContinuousAt(activeDynPreset.matrix, activeDynPreset.x0, contTime);
    }
    if (mode === 'discreto') {
      const idx = Math.min(discStep, primaryOrbit.length - 1);
      return primaryOrbit[idx] ?? activeDynPreset.x0;
    }
    return { x: 0, y: 0 };
  }, [mode, activeDynPreset, contTime, discStep, primaryOrbit]);

  const dynStability = useMemo(() => {
    if (mode === 'continuo') {
      if (dynEigen.maxRe < -1e-6) return { label: 'Assintoticamente estável', tone: 'var(--ok)' };
      if (Math.abs(dynEigen.maxRe) <= 1e-6) return { label: 'Marginal (Re λ = 0)', tone: 'var(--chart-1, #0072B2)' };
      return { label: 'Instável (Re λ > 0)', tone: 'var(--chart-2, #D55E00)' };
    }
    if (dynEigen.spectralRadius < 1 - 1e-6) return { label: 'Assintoticamente estável', tone: 'var(--ok)' };
    if (Math.abs(dynEigen.spectralRadius - 1) <= 1e-6) return { label: 'Estável (|λ| = 1)', tone: 'var(--chart-1, #0072B2)' };
    return { label: 'Instável (ρ(A) > 1)', tone: 'var(--chart-2, #D55E00)' };
  }, [mode, dynEigen]);

  const polylineFromPts = (pts: Vec2[]) =>
    pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${pToX(p.x).toFixed(1)} ${pToY(p.y).toFixed(1)}`).join(' ');

  // Geometria do gráfico temporal de Markov (360×260)
  const mW = 360;
  const mH = 260;
  const mPadL = 38;
  const mPadR = 34;
  const mPadT = 20;
  const mPadB = 30;
  const mToX = (k: number) => mPadL + (k / MARKOV_MAX_K) * (mW - mPadL - mPadR);
  const mToY = (prob: number) => mH - mPadB - prob * (mH - mPadT - mPadB);

  const curPi = markovInfo.trajectory[Math.min(markovStep, MARKOV_MAX_K)];
  const l1Dist =
    Math.abs(curPi[0] - markovInfo.stationary[0]) +
    Math.abs(curPi[1] - markovInfo.stationary[1]) +
    Math.abs(curPi[2] - markovInfo.stationary[2]);

  const markovColors = [
    'var(--chart-1, #0072B2)',
    'var(--chart-2, #D55E00)',
    'var(--chart-3, #007556)',
  ] as const;

  const markovDashes = [undefined, '5.5 3', '2.5 2.5'] as const;

  const isEigStable = (z: ComplexNum, currentMode: LabMode) => {
    if (currentMode === 'continuo') return z.re < -1e-6;
    return complexMod(z) < 1 - 1e-6;
  };

  return (
    <div
      className="edm-root"
      role="region"
      aria-label="Laboratório interativo de sistemas dinâmicos contínuos, discretos e cadeias de Markov"
    >
      <style>{`
        .edm-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .edm-root *, .edm-root *::before, .edm-root *::after {
          box-sizing: border-box;
        }
        .edm-root sup,
        .edm-root sub {
          line-height: 0;
          font-size: 0.72em;
        }
        .edm-tabs {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .edm-tab {
          min-height: 38px;
          padding: 0.36rem 0.78rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.8rem;
          font-weight: 600;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .edm-tab:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .edm-tab[aria-selected="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .edm-subbar {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding: 0.6rem 0;
          border-bottom: 1px solid var(--line);
        }
        .edm-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
        }
        .edm-btn {
          min-height: 34px;
          padding: 0.28rem 0.62rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.76rem;
          font-weight: 500;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .edm-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .edm-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .edm-tab:focus-visible,
        .edm-btn:focus-visible,
        .edm-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .edm-dual-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
          align-items: start;
        }
        .edm-card {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.65rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .edm-panel-head {
          display: flex;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.4rem;
          flex-wrap: wrap;
        }
        .edm-panel-title {
          font-size: 0.81rem;
          font-weight: 700;
          color: var(--ink);
        }
        .edm-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.71rem;
          color: var(--muted);
        }
        .edm-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .edm-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem 0.75rem;
          font-size: 0.72rem;
          color: var(--muted);
          padding-top: 0.1rem;
        }
        .edm-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.32rem;
        }
        .edm-swatch-svg {
          width: 20px;
          min-width: 20px;
          height: 12px;
          flex-shrink: 0;
          display: block;
        }
        .edm-controls-strip {
          display: grid;
          grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr);
          gap: 0.75rem;
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          align-items: center;
        }
        .edm-info-box {
          padding: 0.58rem 0.72rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          display: flex;
          flex-direction: column;
          gap: 0.38rem;
          min-width: 0;
        }
        .edm-mat-row {
          display: flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 0.45rem;
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.74rem;
        }
        .edm-mat2 {
          display: inline-grid;
          grid-template-columns: repeat(2, minmax(2.5rem, auto));
          gap: 0.1rem 0.42rem;
          padding: 0.14rem 0.34rem;
          border-left: 1.8px solid var(--border-strong);
          border-right: 1.8px solid var(--border-strong);
          border-radius: 3px;
          text-align: right;
        }
        .edm-mat3 {
          display: inline-grid;
          grid-template-columns: repeat(3, minmax(2.2rem, auto));
          gap: 0.1rem 0.38rem;
          padding: 0.14rem 0.32rem;
          border-left: 1.8px solid var(--border-strong);
          border-right: 1.8px solid var(--border-strong);
          border-radius: 3px;
          text-align: right;
        }
        .edm-summary {
          font-size: 0.76rem;
          color: var(--muted);
          line-height: 1.35;
        }
        .edm-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
        }
        .edm-label {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--ink);
        }
        .edm-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.73rem;
          font-weight: 600;
          color: var(--ink);
          background: var(--paper);
          border: 1px solid var(--line);
          padding: 0.05rem 0.4rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .edm-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 22px;
          display: block;
        }
        .edm-bars {
          display: flex;
          flex-direction: column;
          gap: 0.32rem;
        }
        .edm-bar-row {
          display: grid;
          grid-template-columns: 3.1rem minmax(0, 1fr) 4.4rem;
          align-items: center;
          gap: 0.45rem;
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.72rem;
        }
        .edm-bar-track {
          position: relative;
          height: 10px;
          border-radius: 999px;
          background: var(--paper);
          border: 1px solid var(--line);
          overflow: hidden;
        }
        .edm-bar-fill {
          height: 100%;
          border-radius: 999px;
          transition: width 120ms ease;
        }
        .edm-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding-top: 0.7rem;
          gap: 0.55rem 0;
        }
        .edm-metric {
          padding: 0 0.65rem;
          min-width: 0;
        }
        .edm-metric:first-child { padding-left: 0; }
        .edm-metric:last-child { padding-right: 0; }
        .edm-metric + .edm-metric { border-left: 1px solid var(--line); }
        .edm-metric-label {
          font-size: 0.72rem;
          font-weight: 500;
          color: var(--muted);
          margin-bottom: 0.12rem;
          line-height: 1.25;
        }
        .edm-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.88rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
          word-break: break-word;
        }
        .edm-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        @media (max-width: 760px) {
          .edm-dual-grid,
          .edm-controls-strip {
            grid-template-columns: 1fr;
          }
          .edm-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .edm-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
        }
        @media (max-width: 480px) {
          .edm-tab,
          .edm-btn {
            min-height: 44px;
            padding: 0.4rem 0.65rem;
            font-size: 0.76rem;
          }
          .edm-card,
          .edm-info-box {
            padding: 0.55rem;
          }
        }
      `}</style>

      {/* Abas dos 3 regimes */}
      <div className="edm-tabs" role="tablist" aria-label="Modos do laboratório de dinâmica espectral">
        {(
          [
            {
              id: 'continuo',
              label: (
                <>
                  Contínuo: e<sup>At</sup>x₀
                </>
              ),
            },
            { id: 'discreto', label: 'Discreto: Aᵏx₀' },
            { id: 'markov', label: 'Markov: Pᵏπ₀' },
          ] as const
        ).map((tab) => (
          <button
            key={tab.id}
            type="button"
            role="tab"
            className="edm-tab"
            aria-selected={mode === tab.id}
            onClick={() => setMode(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* Presets contextuais da aba ativa */}
      {mode !== 'markov' ? (
        <div className="edm-subbar">
          <div className="edm-presets" role="group" aria-label="Presets de sistemas lineares 2 por 2">
            {(mode === 'continuo' ? CONTINUOUS_PRESETS : DISCRETE_PRESETS).map((preset) => (
              <button
                key={preset.id}
                type="button"
                className="edm-btn"
                data-active={(mode === 'continuo' ? contPresetId : discPresetId) === preset.id}
                aria-label={preset.ariaLabel}
                onClick={() => {
                  if (mode === 'continuo') setContPresetId(preset.id);
                  else setDiscPresetId(preset.id);
                }}
              >
                {preset.label}
              </button>
            ))}
          </div>
          <span className="edm-panel-sub">
            {mode === 'continuo' ? 'dx/dt = Ax' : 'xₖ₊₁ = Axₖ'}
          </span>
        </div>
      ) : (
        <div className="edm-subbar">
          <div className="edm-presets" role="group" aria-label="Presets de cadeias de Markov 3 por 3">
            {MARKOV_PRESETS.map((preset) => (
              <button
                key={preset.id}
                type="button"
                className="edm-btn"
                data-active={markovPresetId === preset.id}
                aria-label={preset.ariaLabel}
                onClick={() => setMarkovPresetId(preset.id)}
              >
                {preset.label}
              </button>
            ))}
          </div>
          <div className="edm-presets" role="group" aria-label="Distribuição inicial pi 0">
            {MARKOV_PI0_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className="edm-btn"
                data-active={pi0Id === opt.id}
                onClick={() => setPi0Id(opt.id)}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* ===================================================================
          MODOS CONTÍNUO E DISCRETO (2x2)
         =================================================================== */}
      {mode !== 'markov' ? (
        <>
          <div className="edm-dual-grid">
            {/* Esquerda: Plano de fase */}
            <div className="edm-card">
              <div className="edm-panel-head">
                <span className="edm-panel-title">
                  {mode === 'continuo' ? (
                    <>
                      Plano de fase — trajetórias e<sup>At</sup>x₀
                    </>
                  ) : (
                    'Plano de fase — órbitas Aᵏx₀'
                  )}
                </span>
                <span className="edm-panel-sub">ℝ²</span>
              </div>

              <svg
                className="edm-svg"
                viewBox={`0 0 ${pSize} ${pSize}`}
                role="img"
                aria-label={`Plano de fase no modo ${mode} para o preset ${activeDynPreset.label}, mostrando trajetórias e retas próprias`}
              >
                <defs>
                  <clipPath id={`${uid}-pclip`}>
                    <rect x={pPad} y={pPad} width={pSize - 2 * pPad} height={pSize - 2 * pPad} rx="4" />
                  </clipPath>
                  <marker
                    id={`${uid}-flow`}
                    viewBox="0 0 10 10"
                    refX="7"
                    refY="5"
                    markerWidth="4.8"
                    markerHeight="4.8"
                    orient="auto"
                  >
                    <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--chart-1, #0072B2)" />
                  </marker>
                </defs>

                <rect
                  x={pPad}
                  y={pPad}
                  width={pSize - 2 * pPad}
                  height={pSize - 2 * pPad}
                  fill="var(--paper)"
                  stroke="var(--line)"
                  strokeWidth="1"
                />

                <g clipPath={`url(#${uid}-pclip)`}>
                  {/* Grade */}
                  {[-2, -1, 1, 2].map((t) => (
                    <g key={`pg-${t}`} stroke="var(--line)" strokeWidth="0.9">
                      <line x1={pToX(t)} y1={pPad} x2={pToX(t)} y2={pSize - pPad} />
                      <line x1={pPad} y1={pToY(t)} x2={pSize - pPad} y2={pToY(t)} />
                    </g>
                  ))}
                  <line x1={pPad} y1={pCy} x2={pSize - pPad} y2={pCy} stroke="var(--border-strong)" strokeWidth="1" opacity="0.7" />
                  <line x1={pCx} y1={pPad} x2={pCx} y2={pSize - pPad} stroke="var(--border-strong)" strokeWidth="1" opacity="0.7" />

                  {/* Retas próprias (quando autovalores são reais) */}
                  {!dynEigen.isComplex && dynEigen.eigenvectors && (
                    <g>
                      {dynEigen.eigenvectors.map((v, idx) => {
                        const col = idx === 0 ? 'var(--chart-2, #D55E00)' : 'var(--chart-3, #007556)';
                        const lPos = {
                          x: clamp(pToX(v.x * 2.15), pPad + 16, pSize - pPad - 16),
                          y: clamp(pToY(v.y * 2.15), pPad + 14, pSize - pPad - 14),
                        };
                        return (
                          <g key={`eigline-${idx}`}>
                            <line
                              x1={pToX(-v.x * 4)}
                              y1={pToY(-v.y * 4)}
                              x2={pToX(v.x * 4)}
                              y2={pToY(v.y * 4)}
                              stroke={col}
                              strokeWidth="1.7"
                              strokeDasharray={idx === 0 ? '6 3.5' : '3 3'}
                              opacity="0.85"
                            />
                            <text
                              x={lPos.x}
                              y={lPos.y}
                              textAnchor="middle"
                              dominantBaseline="middle"
                              fontSize="11"
                              fontWeight="700"
                              fill={col}
                              stroke="var(--paper)"
                              strokeWidth={3.5}
                              strokeLinejoin="round"
                              paintOrder="stroke"
                              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                            >
                              {idx === 0 ? 'v₁' : 'v₂'}
                            </text>
                          </g>
                        );
                      })}
                    </g>
                  )}

                  {/* Trajetórias de fundo */}
                  {bgOrbits.map((orbit, idx) => {
                    const midIdx = Math.min(Math.max(2, Math.floor(orbit.length * 0.2)), orbit.length - 1);
                    const pA = orbit[Math.max(0, midIdx - 1)];
                    const pB = orbit[midIdx];
                    return (
                      <g key={`bg-orb-${idx}`}>
                        <path
                          d={polylineFromPts(orbit)}
                          fill="none"
                          stroke="var(--chart-1, #0072B2)"
                          strokeWidth="1.25"
                          opacity="0.45"
                          strokeDasharray={mode === 'discreto' ? '3 2.5' : undefined}
                        />
                        {mode === 'continuo' && pA && pB && Math.hypot(pB.x - pA.x, pB.y - pA.y) > 1e-4 && (
                          <line
                            x1={pToX(pA.x)}
                            y1={pToY(pA.y)}
                            x2={pToX(pB.x)}
                            y2={pToY(pB.y)}
                            stroke="var(--chart-1, #0072B2)"
                            strokeWidth="1.35"
                            opacity="0.7"
                            markerEnd={`url(#${uid}-flow)`}
                          />
                        )}
                        {mode === 'discreto' &&
                          orbit.slice(0, 7).map((pt, kIdx) => (
                            <circle
                              key={`bg-pt-${idx}-${kIdx}`}
                              cx={pToX(pt.x)}
                              cy={pToY(pt.y)}
                              r="2"
                              fill="var(--chart-1, #0072B2)"
                              opacity="0.45"
                            />
                          ))}
                      </g>
                    );
                  })}

                  {/* Órbita destacada a partir de x0 */}
                  <path
                    d={polylineFromPts(primaryOrbit)}
                    fill="none"
                    stroke="var(--accent)"
                    strokeWidth="2.3"
                    strokeDasharray={mode === 'discreto' ? '4 2.5' : undefined}
                  />
                  {mode === 'discreto' &&
                    primaryOrbit.map((pt, kIdx) => (
                      <circle
                        key={`pr-pt-${kIdx}`}
                        cx={pToX(pt.x)}
                        cy={pToY(pt.y)}
                        r={kIdx === discStep ? 4.8 : 2.8}
                        fill={kIdx === discStep ? 'var(--accent)' : 'var(--paper)'}
                        stroke="var(--accent)"
                        strokeWidth="1.8"
                      />
                    ))}

                  {/* Marcador inicial x0 */}
                  <circle
                    cx={pToX(activeDynPreset.x0.x)}
                    cy={pToY(activeDynPreset.x0.y)}
                    r="4.2"
                    fill="var(--paper)"
                    stroke="var(--ink)"
                    strokeWidth="2"
                  />
                  <text
                    x={clamp(pToX(activeDynPreset.x0.x) + 12, pPad + 14, pSize - pPad - 14)}
                    y={clamp(pToY(activeDynPreset.x0.y) - 10, pPad + 14, pSize - pPad - 12)}
                    textAnchor="middle"
                    fontSize="10.5"
                    fontWeight="700"
                    fill="var(--ink)"
                    stroke="var(--paper)"
                    strokeWidth={3.5}
                    strokeLinejoin="round"
                    paintOrder="stroke"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    x₀
                  </text>

                  {/* Marcador atual x(t) ou x_k */}
                  <circle
                    cx={pToX(currentDynState.x)}
                    cy={pToY(currentDynState.y)}
                    r="5"
                    fill="var(--accent)"
                    stroke="var(--paper)"
                    strokeWidth="1.6"
                  />
                  <text
                    x={clamp(pToX(currentDynState.x) + 15, pPad + 18, pSize - pPad - 18)}
                    y={clamp(pToY(currentDynState.y) + 14, pPad + 14, pSize - pPad - 12)}
                    textAnchor="middle"
                    fontSize="10.5"
                    fontWeight="700"
                    fill="var(--accent)"
                    stroke="var(--paper)"
                    strokeWidth={3.5}
                    strokeLinejoin="round"
                    paintOrder="stroke"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {mode === 'continuo' ? 'x(t)' : `x${discStep}`}
                  </text>

                  <circle cx={pCx} cy={pCy} r="2.8" fill="var(--ink)" />
                </g>

                <text
                  x={pSize - pPad + 4}
                  y={pCy + 3.5}
                  fontSize="10"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  x₁
                </text>
                <text
                  x={pCx}
                  y={16}
                  textAnchor="middle"
                  fontSize="10"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  x₂
                </text>
              </svg>

              <div className="edm-legend">
                <span className="edm-legend-item">
                  <svg className="edm-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                    <line x1="1" y1="6" x2="19" y2="6" stroke="var(--accent)" strokeWidth="2.4" />
                  </svg>
                  <span>Órbita de x₀</span>
                </span>
                {!dynEigen.isComplex && (
                  <>
                    <span className="edm-legend-item">
                      <svg className="edm-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                        <line
                          x1="1"
                          y1="6"
                          x2="19"
                          y2="6"
                          stroke="var(--chart-2, #D55E00)"
                          strokeWidth="2"
                          strokeDasharray="5 2.5"
                        />
                      </svg>
                      <span>Reta própria v₁</span>
                    </span>
                    <span className="edm-legend-item">
                      <svg className="edm-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                        <line
                          x1="1"
                          y1="6"
                          x2="19"
                          y2="6"
                          stroke="var(--chart-3, #007556)"
                          strokeWidth="2"
                          strokeDasharray="3 2.5"
                        />
                      </svg>
                      <span>Reta própria v₂</span>
                    </span>
                  </>
                )}
              </div>
            </div>

            {/* Direita: Plano complexo dos autovalores */}
            <div className="edm-card">
              <div className="edm-panel-head">
                <span className="edm-panel-title">Plano complexo — espectro σ(A)</span>
                <span className="edm-panel-sub">
                  {mode === 'continuo' ? 'Estável: Re(λ) < 0' : 'Estável: |λ| < 1'}
                </span>
              </div>

              <svg
                className="edm-svg"
                viewBox={`0 0 ${pSize} ${pSize}`}
                role="img"
                aria-label={`Plano complexo exibindo os autovalores ${formatComplexPt(dynEigen.eigs[0])} e ${formatComplexPt(dynEigen.eigs[1])} em relação à região de estabilidade`}
              >
                <defs>
                  <clipPath id={`${uid}-cclip`}>
                    <rect x={pPad} y={pPad} width={pSize - 2 * pPad} height={pSize - 2 * pPad} rx="4" />
                  </clipPath>
                </defs>

                <rect
                  x={pPad}
                  y={pPad}
                  width={pSize - 2 * pPad}
                  height={pSize - 2 * pPad}
                  fill="var(--paper)"
                  stroke="var(--line)"
                  strokeWidth="1"
                />

                <g clipPath={`url(#${uid}-cclip)`}>
                  {/* Região de estabilidade */}
                  {mode === 'continuo' ? (
                    <>
                      <rect
                        x={pPad}
                        y={pPad}
                        width={pCx - pPad}
                        height={pSize - 2 * pPad}
                        fill="var(--ok)"
                        fillOpacity="0.11"
                      />
                      <line
                        x1={pCx}
                        y1={pPad}
                        x2={pCx}
                        y2={pSize - pPad}
                        stroke="var(--ok)"
                        strokeWidth="1.6"
                        strokeDasharray="5 3.5"
                      />
                      <text
                        x={pPad + 10}
                        y={pPad + 17}
                        fontSize="10"
                        fontWeight="700"
                        fill="var(--ok)"
                        stroke="var(--paper)"
                        strokeWidth={3}
                        strokeLinejoin="round"
                        paintOrder="stroke"
                        fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                      >
                        Re λ &lt; 0
                      </text>
                    </>
                  ) : (
                    <>
                      <circle
                        cx={pCx}
                        cy={pCy}
                        r={cScale}
                        fill="var(--ok)"
                        fillOpacity="0.11"
                        stroke="var(--ok)"
                        strokeWidth="1.6"
                        strokeDasharray="5 3.5"
                      />
                      <text
                        x={pCx}
                        y={pCy - cScale + 16}
                        textAnchor="middle"
                        fontSize="10"
                        fontWeight="700"
                        fill="var(--ok)"
                        stroke="var(--paper)"
                        strokeWidth={3}
                        strokeLinejoin="round"
                        paintOrder="stroke"
                        fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                      >
                        |λ| &lt; 1
                      </text>
                    </>
                  )}

                  {/* Eixos Re / Im */}
                  <line x1={pPad} y1={pCy} x2={pSize - pPad} y2={pCy} stroke="var(--border-strong)" strokeWidth="1.1" />
                  <line x1={pCx} y1={pPad} x2={pCx} y2={pSize - pPad} stroke="var(--border-strong)" strokeWidth="1.1" />

                  {/* Autovalores λ1 e λ2 */}
                  {dynEigen.eigs.map((lam, idx) => {
                    const stable = isEigStable(lam, mode);
                    const col = stable ? 'var(--chart-1, #0072B2)' : 'var(--chart-2, #D55E00)';
                    const sx = cToX(lam.re);
                    const sy = cToY(lam.im);
                    const yOff = idx === 0 ? -13 : 16;
                    return (
                      <g key={`eig-${idx}`}>
                        {mode === 'discreto' && (
                          <line
                            x1={pCx}
                            y1={pCy}
                            x2={sx}
                            y2={sy}
                            stroke={col}
                            strokeWidth="1.2"
                            strokeDasharray="3 2.5"
                            opacity="0.65"
                          />
                        )}
                        <circle cx={sx} cy={sy} r="5.5" fill={col} stroke="var(--paper)" strokeWidth="1.6" />
                        <text
                          x={clamp(sx, pPad + 20, pSize - pPad - 20)}
                          y={clamp(sy + yOff, pPad + 14, pSize - pPad - 10)}
                          textAnchor="middle"
                          fontSize="11"
                          fontWeight="700"
                          fill={col}
                          stroke="var(--paper)"
                          strokeWidth={3.5}
                          strokeLinejoin="round"
                          paintOrder="stroke"
                          fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                        >
                          {idx === 0 ? 'λ₁' : 'λ₂'}
                        </text>
                      </g>
                    );
                  })}
                </g>

                <text
                  x={pSize - pPad + 3}
                  y={pCy + 3.5}
                  fontSize="9.5"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  Re
                </text>
                <text
                  x={pCx}
                  y={16}
                  textAnchor="middle"
                  fontSize="9.5"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  Im
                </text>
              </svg>

              <div className="edm-legend">
                <span className="edm-legend-item">
                  <svg className="edm-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                    <circle cx="10" cy="6" r="4.5" fill="var(--chart-1, #0072B2)" />
                  </svg>
                  <span>Autovalor estável</span>
                </span>
                <span className="edm-legend-item">
                  <svg className="edm-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                    <circle cx="10" cy="6" r="4.5" fill="var(--chart-2, #D55E00)" />
                  </svg>
                  <span>Marginal / instável</span>
                </span>
              </div>
            </div>
          </div>

          {/* Controle de tempo / passo e matriz A */}
          <div className="edm-controls-strip">
            <div className="edm-info-box">
              <div className="edm-mat-row">
                <span>A =</span>
                <span className="edm-mat2">
                  <span>{formatPt(activeDynPreset.matrix.a, 2)}</span>
                  <span>{formatPt(activeDynPreset.matrix.b, 2)}</span>
                  <span>{formatPt(activeDynPreset.matrix.c, 2)}</span>
                  <span>{formatPt(activeDynPreset.matrix.d, 2)}</span>
                </span>
              </div>
              <div className="edm-summary">{activeDynPreset.summary}</div>
            </div>

            <div className="edm-info-box">
              {mode === 'continuo' ? (
                <>
                  <div className="edm-control-top">
                    <label className="edm-label" htmlFor={`${uid}-time`}>
                      Instante t em x(t) = e<sup>At</sup>x₀
                    </label>
                    <span className="edm-pill">t = {formatPt(contTime, 2)}</span>
                  </div>
                  <input
                    id={`${uid}-time`}
                    className="edm-range"
                    type="range"
                    min={0}
                    max={5}
                    step={0.05}
                    value={contTime}
                    aria-label="Tempo contínuo t da trajetória"
                    onChange={(e) => setContTime(Number(e.target.value))}
                  />
                </>
              ) : (
                <>
                  <div className="edm-control-top">
                    <label className="edm-label" htmlFor={`${uid}-step`}>
                      Passo discreto k em xₖ = Aᵏx₀
                    </label>
                    <span className="edm-pill">k = {discStep}</span>
                  </div>
                  <input
                    id={`${uid}-step`}
                    className="edm-range"
                    type="range"
                    min={0}
                    max={16}
                    step={1}
                    value={discStep}
                    aria-label="Passo discreto k da órbita"
                    onChange={(e) => setDiscStep(Number(e.target.value))}
                  />
                </>
              )}
              <div className="edm-panel-sub">
                Estado destacado: ({formatPt(currentDynState.x, 2)}; {formatPt(currentDynState.y, 2)})ᵀ · ‖x‖₂ ={' '}
                {formatPt(Math.hypot(currentDynState.x, currentDynState.y), 2)}
              </div>
            </div>
          </div>

          {/* Métricas contínuo / discreto */}
          <div className="edm-metrics" aria-live="polite">
            <div className="edm-metric">
              <div className="edm-metric-label">Autovalor λ₁</div>
              <div className="edm-metric-value">{formatComplexPt(dynEigen.eigs[0], 2)}</div>
              <div className="edm-metric-sub">|λ₁| = {formatPt(complexMod(dynEigen.eigs[0]), 2)}</div>
            </div>
            <div className="edm-metric">
              <div className="edm-metric-label">Autovalor λ₂</div>
              <div className="edm-metric-value">{formatComplexPt(dynEigen.eigs[1], 2)}</div>
              <div className="edm-metric-sub">|λ₂| = {formatPt(complexMod(dynEigen.eigs[1]), 2)}</div>
            </div>
            <div className="edm-metric">
              <div className="edm-metric-label">
                {mode === 'continuo' ? 'Abscissa máx. Re(λ)' : 'Raio espectral ρ(A)'}
              </div>
              <div className="edm-metric-value">
                {mode === 'continuo'
                  ? formatPt(dynEigen.maxRe, 2)
                  : formatPt(dynEigen.spectralRadius, 2)}
              </div>
              <div className="edm-metric-sub">
                {mode === 'continuo' ? 'Limiar crítico: 0,00' : 'Limiar crítico: 1,00'}
              </div>
            </div>
            <div className="edm-metric">
              <div className="edm-metric-label">Estabilidade</div>
              <div className="edm-metric-value" style={{ color: dynStability.tone, fontSize: '0.82rem' }}>
                {dynStability.label}
              </div>
              <div className="edm-metric-sub">{activeDynPreset.label}</div>
            </div>
          </div>
        </>
      ) : (
        /* ===================================================================
           MODO MARKOV (3x3 — Perron-Frobenius)
           =================================================================== */
        <>
          <div className="edm-dual-grid">
            {/* Esquerda: Evolução π_k = P^k π_0 */}
            <div className="edm-card">
              <div className="edm-panel-head">
                <span className="edm-panel-title">Evolução de πₖ = Pᵏπ₀ nos 3 estados</span>
                <span className="edm-panel-sub">k = 0 … {MARKOV_MAX_K}</span>
              </div>

              <svg
                className="edm-svg"
                viewBox={`0 0 ${mW} ${mH}`}
                role="img"
                aria-label={`Gráfico da evolução das probabilidades de estado da cadeia de Markov ${activeMarkovPreset.label} até a distribuição estacionária de Perron-Frobenius`}
              >
                <rect
                  x={mPadL}
                  y={mPadT}
                  width={mW - mPadL - mPadR}
                  height={mH - mPadT - mPadB}
                  fill="var(--paper)"
                  stroke="var(--line)"
                  strokeWidth="1"
                />

                {/* Grade horizontal 0; 0,25; 0,5; 0,75; 1 */}
                {[0, 0.25, 0.5, 0.75, 1].map((p) => (
                  <g key={`my-${p}`}>
                    <line
                      x1={mPadL}
                      y1={mToY(p)}
                      x2={mW - mPadR}
                      y2={mToY(p)}
                      stroke="var(--line)"
                      strokeWidth="0.9"
                    />
                    <text
                      x={mPadL - 5}
                      y={mToY(p) + 3.2}
                      textAnchor="end"
                      fontSize="9"
                      fill="var(--muted)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      {formatPt(p, 2)}
                    </text>
                  </g>
                ))}

                {/* Ticks horizontais k */}
                {[0, 10, 20, 30, 40].map((kTick) => (
                  <g key={`mk-${kTick}`}>
                    <line
                      x1={mToX(kTick)}
                      y1={mPadT}
                      x2={mToX(kTick)}
                      y2={mH - mPadB}
                      stroke="var(--line)"
                      strokeWidth="0.8"
                    />
                    <text
                      x={mToX(kTick)}
                      y={mH - mPadB + 13}
                      textAnchor="middle"
                      fontSize="9"
                      fill="var(--muted)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      {kTick}
                    </text>
                  </g>
                ))}

                {/* Assíntotas da distribuição estacionária π* */}
                {([0, 1, 2] as const).map((sIdx) => {
                  const yStar = mToY(markovInfo.stationary[sIdx]);
                  return (
                    <g key={`asym-${sIdx}`}>
                      <line
                        x1={mPadL}
                        y1={yStar}
                        x2={mW - mPadR}
                        y2={yStar}
                        stroke={markovColors[sIdx]}
                        strokeWidth="1.1"
                        strokeDasharray="3 3"
                        opacity="0.55"
                      />
                      <text
                        x={mW - mPadR + 4}
                        y={clamp(yStar + (sIdx === 1 && Math.abs(markovInfo.stationary[0] - markovInfo.stationary[1]) < 0.05 ? 9 : 3), mPadT + 8, mH - mPadB - 4)}
                        fontSize="8.8"
                        fontWeight="700"
                        fill={markovColors[sIdx]}
                        stroke="var(--paper)"
                        strokeWidth={3}
                        strokeLinejoin="round"
                        paintOrder="stroke"
                        fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                      >
                        π{sIdx + 1}*
                      </text>
                    </g>
                  );
                })}

                {/* Curvas π_k(1), π_k(2), π_k(3) */}
                {([0, 1, 2] as const).map((sIdx) => {
                  const d = markovInfo.trajectory
                    .map((vec, k) => `${k === 0 ? 'M' : 'L'} ${mToX(k).toFixed(1)} ${mToY(vec[sIdx]).toFixed(1)}`)
                    .join(' ');
                  return (
                    <path
                      key={`curve-${sIdx}`}
                      d={d}
                      fill="none"
                      stroke={markovColors[sIdx]}
                      strokeWidth="2.2"
                      strokeDasharray={markovDashes[sIdx]}
                    />
                  );
                })}

                {/* Cursor vertical no passo k atual */}
                <line
                  x1={mToX(markovStep)}
                  y1={mPadT}
                  x2={mToX(markovStep)}
                  y2={mH - mPadB}
                  stroke="var(--ink)"
                  strokeWidth="1.2"
                  strokeDasharray="3 2.5"
                  opacity="0.65"
                />
                {([0, 1, 2] as const).map((sIdx) => (
                  <circle
                    key={`curdot-${sIdx}`}
                    cx={mToX(markovStep)}
                    cy={mToY(curPi[sIdx])}
                    r="4"
                    fill={markovColors[sIdx]}
                    stroke="var(--paper)"
                    strokeWidth="1.4"
                  />
                ))}

                <text
                  x={(mPadL + mW - mPadR) / 2}
                  y={mH - 4}
                  textAnchor="middle"
                  fontSize="9.5"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  Passo k
                </text>
              </svg>

              <div className="edm-legend">
                {(['Estado 1', 'Estado 2', 'Estado 3'] as const).map((lbl, idx) => (
                  <span key={lbl} className="edm-legend-item">
                    <svg className="edm-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                      <line
                        x1="1"
                        y1="6"
                        x2="19"
                        y2="6"
                        stroke={markovColors[idx]}
                        strokeWidth="2.4"
                        strokeDasharray={markovDashes[idx]}
                      />
                    </svg>
                    <span>{lbl}</span>
                  </span>
                ))}
              </div>
            </div>

            {/* Direita: Espectro de P e lacuna espectral 1 - |λ₂| */}
            <div className="edm-card">
              <div className="edm-panel-head">
                <span className="edm-panel-title">Espectro de P no círculo unitário</span>
                <span className="edm-panel-sub">Lacuna = {formatPt(markovInfo.spectralGap, 2)}</span>
              </div>

              <svg
                className="edm-svg"
                viewBox={`0 0 ${pSize} ${pSize}`}
                role="img"
                aria-label={`Espectro da matriz de Markov com autovalor de Perron-Frobenius igual a 1 e segundo maior módulo ${formatPt(markovInfo.lambda2Abs, 2)}`}
              >
                <rect
                  x={pPad}
                  y={pPad}
                  width={pSize - 2 * pPad}
                  height={pSize - 2 * pPad}
                  fill="var(--paper)"
                  stroke="var(--line)"
                  strokeWidth="1"
                />

                {/* Disco unitário |λ| ≤ 1 */}
                <circle
                  cx={pCx}
                  cy={pCy}
                  r={cScale}
                  fill="var(--ok)"
                  fillOpacity="0.09"
                  stroke="var(--border-strong)"
                  strokeWidth="1.4"
                  strokeDasharray="5 3.5"
                />

                {/* Círculo interno de raio |λ₂| evidenciando a lacuna 1 - |λ₂| */}
                {markovInfo.lambda2Abs > 0.05 && markovInfo.lambda2Abs < 0.995 && (
                  <circle
                    cx={pCx}
                    cy={pCy}
                    r={markovInfo.lambda2Abs * cScale}
                    fill="none"
                    stroke="var(--chart-2, #D55E00)"
                    strokeWidth="1.4"
                    strokeDasharray="3 3"
                    opacity="0.85"
                  />
                )}

                {/* Eixos */}
                <line x1={pPad} y1={pCy} x2={pSize - pPad} y2={pCy} stroke="var(--border-strong)" strokeWidth="1" opacity="0.7" />
                <line x1={pCx} y1={pPad} x2={pCx} y2={pSize - pPad} stroke="var(--border-strong)" strokeWidth="1" opacity="0.7" />

                {/* Segmento destacando a lacuna espectral no eixo real */}
                {markovInfo.spectralGap > 0.03 && (
                  <line
                    x1={cToX(markovInfo.lambda2Abs)}
                    y1={pCy}
                    x2={cToX(1)}
                    y2={pCy}
                    stroke="var(--ok)"
                    strokeWidth="4"
                    opacity="0.75"
                  />
                )}

                {/* Autovalores λ₁ = 1, λ₂, λ₃ */}
                {markovInfo.eigs.map((lam, idx) => {
                  const sx = cToX(lam.re);
                  const sy = cToY(lam.im);
                  const isPF = idx === 0;
                  const isLambda2NearPF =
                    idx === 1 && Math.abs(lam.re - 1) < 0.22 && Math.abs(lam.im) < 0.15;
                  const col = isPF
                    ? 'var(--ok)'
                    : idx === 1
                      ? 'var(--chart-2, #D55E00)'
                      : 'var(--chart-1, #0072B2)';
                  const labelY = isPF
                    ? pCy - 12
                    : idx === 1
                      ? isLambda2NearPF
                        ? Math.max(sy, pCy) + 19
                        : sy - 13
                      : sy + 18;
                  return (
                    <g key={`meig-${idx}`}>
                      <circle
                        cx={sx}
                        cy={sy}
                        r={isPF ? 6.2 : 5}
                        fill={col}
                        stroke="var(--paper)"
                        strokeWidth="1.7"
                      />
                      <text
                        x={clamp(sx, pPad + 20, pSize - pPad - 22)}
                        y={clamp(labelY, pPad + 14, pSize - pPad - 10)}
                        textAnchor="middle"
                        fontSize="10.5"
                        fontWeight="700"
                        fill={col}
                        stroke="var(--paper)"
                        strokeWidth={4}
                        strokeLinejoin="round"
                        paintOrder="stroke"
                        fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                      >
                        {isPF ? 'λ₁ = 1' : idx === 1 ? 'λ₂' : 'λ₃'}
                      </text>
                    </g>
                  );
                })}

                <text
                  x={pSize - pPad + 3}
                  y={pCy + 3.5}
                  fontSize="9.5"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  Re
                </text>
                <text
                  x={pCx}
                  y={16}
                  textAnchor="middle"
                  fontSize="9.5"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  Im
                </text>
              </svg>

              <div className="edm-legend">
                <span className="edm-legend-item">
                  <svg className="edm-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                    <circle cx="10" cy="6" r="4.8" fill="var(--ok)" />
                  </svg>
                  <span>λ₁ = 1 (Perron–Frobenius)</span>
                </span>
                <span className="edm-legend-item">
                  <svg className="edm-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                    <line
                      x1="1"
                      y1="6"
                      x2="19"
                      y2="6"
                      stroke="var(--chart-2, #D55E00)"
                      strokeWidth="2"
                      strokeDasharray="3 2.5"
                    />
                  </svg>
                  <span>Raio |λ₂|</span>
                </span>
              </div>
            </div>
          </div>

          {/* Matriz P + controle de passo k + barras π_k */}
          <div className="edm-controls-strip">
            <div className="edm-info-box">
              <div className="edm-mat-row">
                <span>P =</span>
                <span className="edm-mat3">
                  {activeMarkovPreset.matrix.flat().map((v, idx) => (
                    <span key={`pcell-${idx}`}>{formatPt(v, 2)}</span>
                  ))}
                </span>
              </div>
              <div className="edm-summary">{activeMarkovPreset.summary}</div>
            </div>

            <div className="edm-info-box">
              <div className="edm-control-top">
                <label className="edm-label" htmlFor={`${uid}-mstep`}>
                  Passo k em πₖ = Pᵏπ₀
                </label>
                <span className="edm-pill">k = {markovStep}</span>
              </div>
              <input
                id={`${uid}-mstep`}
                className="edm-range"
                type="range"
                min={0}
                max={MARKOV_MAX_K}
                step={1}
                value={markovStep}
                aria-label="Passo discreto k da cadeia de Markov"
                onChange={(e) => setMarkovStep(Number(e.target.value))}
              />
              <div className="edm-bars">
                {([0, 1, 2] as const).map((sIdx) => (
                  <div key={`bar-${sIdx}`} className="edm-bar-row">
                    <span>πₖ({sIdx + 1})</span>
                    <div className="edm-bar-track">
                      <div
                        className="edm-bar-fill"
                        style={{
                          width: `${clamp(curPi[sIdx] * 100, 0, 100).toFixed(1)}%`,
                          background: markovColors[sIdx],
                        }}
                      />
                    </div>
                    <span style={{ textAlign: 'right' }}>{formatPt(curPi[sIdx], 3)}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Métricas Markov */}
          <div className="edm-metrics" aria-live="polite">
            <div className="edm-metric">
              <div className="edm-metric-label">Autovetor estacionário π*</div>
              <div className="edm-metric-value" style={{ fontSize: '0.8rem' }}>
                ({formatPt(markovInfo.stationary[0], 2)}; {formatPt(markovInfo.stationary[1], 2)};{' '}
                {formatPt(markovInfo.stationary[2], 2)})ᵀ
              </div>
              <div className="edm-metric-sub">Pπ* = π* (λ₁ = 1)</div>
            </div>

            <div className="edm-metric">
              <div className="edm-metric-label">Segundo módulo |λ₂|</div>
              <div className="edm-metric-value">{formatPt(markovInfo.lambda2Abs, 3)}</div>
              <div className="edm-metric-sub">Taxa assintótica por passo</div>
            </div>

            <div className="edm-metric">
              <div className="edm-metric-label">Lacuna espectral 1 − |λ₂|</div>
              <div
                className="edm-metric-value"
                style={{ color: markovInfo.spectralGap > 0.15 ? 'var(--ok)' : 'var(--chart-2, #D55E00)' }}
              >
                {formatPt(markovInfo.spectralGap, 3)}
              </div>
              <div className="edm-metric-sub">
                {markovInfo.spectralGap < 1e-4
                  ? 'Nula: não converge (periódica)'
                  : markovInfo.spectralGap < 0.15
                    ? 'Pequena: mistura lenta'
                    : 'Ampla: convergência rápida'}
              </div>
            </div>

            <div className="edm-metric">
              <div className="edm-metric-label">Distância ‖πₖ − π*‖₁</div>
              <div className="edm-metric-value">{formatPt(l1Dist, 3)}</div>
              <div className="edm-metric-sub">No passo k = {markovStep}</div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

export const eigenDynamicsMarkovLabWidget: WidgetDefinition<EigenDynamicsMarkovProps> = {
  id: 'eigen-dynamics-markov-lab',
  bookSlug: 'algebra-linear',
  kind: 'interactive_lab',
  title: 'Sistemas dinâmicos lineares, plano de fase e cadeias de Markov',
  propsSchema: eigenDynamicsMarkovPropsSchema,
  defaultProps: EIGEN_DYNAMICS_DEFAULT_PROPS,
  Component: EigenDynamicsMarkovLabComponent,
};

export default eigenDynamicsMarkovLabWidget;
