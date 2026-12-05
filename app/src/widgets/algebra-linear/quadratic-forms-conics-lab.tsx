import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const quadraticFormsConicsPropsSchema = z
  .object({
    a: z.number().default(2.0),
    b: z.number().default(0.8),
    c: z.number().default(1.2),
  })
  .strict();

export type QuadraticFormsConicsProps = z.infer<typeof quadraticFormsConicsPropsSchema>;

export const QUADRATIC_FORMS_DEFAULT_PROPS: QuadraticFormsConicsProps = {
  a: 2.0,
  b: 0.8,
  c: 1.2,
};

interface SymMatrix2x2 {
  a: number;
  b: number;
  c: number;
}

interface Vec2 {
  x: number;
  y: number;
}

export interface CholeskyFactor {
  r11: number;
  r12: number;
  r22: number;
}

export type DefinitenessClass =
  | 'Definida positiva'
  | 'Definida negativa'
  | 'Indefinida'
  | 'Semidefinida positiva'
  | 'Semidefinida negativa'
  | 'Nula (semidefinida)';

export interface QuadraticFormAnalysis {
  a: number;
  b: number;
  c: number;
  trace: number;
  det: number;
  lambda1: number;
  lambda2: number;
  theta: number;
  q1: Vec2;
  q2: Vec2;
  inertia: [number, number, number];
  classification: DefinitenessClass;
  conicType: string;
  hasCholesky: boolean;
  cholesky: CholeskyFactor | null;
  choleskyReason: string;
}

const EIG_EPS = 1e-6;
const POSITIVE_LEVELS = [0.5, 1.5, 3.2, 5.8, 9.5];

interface PresetDef {
  id: string;
  label: string;
  ariaLabel: string;
  params: SymMatrix2x2;
}

const PRESETS: PresetDef[] = [
  {
    id: 'pos-def',
    label: 'Definida positiva',
    ariaLabel: 'Preset matriz definida positiva com curvas de nível elípticas',
    params: { a: 2.0, b: 0.8, c: 1.2 },
  },
  {
    id: 'indef',
    label: 'Indefinida',
    ariaLabel: 'Preset matriz indefinida com curvas de nível hiperbólicas',
    params: { a: 1.6, b: 1.2, c: -0.8 },
  },
  {
    id: 'semidef',
    label: 'Semidefinida',
    ariaLabel: 'Preset matriz semidefinida positiva com faixas paralelas',
    params: { a: 1.8, b: 1.2, c: 0.8 },
  },
  {
    id: 'neg-def',
    label: 'Definida negativa',
    ariaLabel: 'Preset matriz definida negativa com elipses de nível negativo',
    params: { a: -2.0, b: 0.6, c: -1.2 },
  },
];

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  const fixed = safe.toFixed(digits).replace('.', ',');
  return fixed.startsWith('-') ? `−${fixed.slice(1)}` : fixed;
}

function formatSignedTerm(coeff: number, variable: string, isFirst: boolean): string {
  const safe = Math.abs(coeff) < 1e-12 ? 0 : coeff;
  const absStr = Math.abs(safe).toFixed(2).replace('.', ',');
  if (isFirst) {
    return `${safe < 0 ? '−' : ''}${absStr}${variable}`;
  }
  return safe < 0 ? ` − ${absStr}${variable}` : ` + ${absStr}${variable}`;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function isNearSym(x: SymMatrix2x2, y: SymMatrix2x2): boolean {
  return (
    Math.abs(x.a - y.a) < 0.02 &&
    Math.abs(x.b - y.b) < 0.02 &&
    Math.abs(x.c - y.c) < 0.02
  );
}

/**
 * Diagonalização ortogonal exata de A = [[a, b], [b, c]] via ângulo de Jacobi:
 *   q1 = (cos θ, sin θ)ᵀ associado a λ1 ≥ λ2,
 *   q2 = (-sin θ, cos θ)ᵀ associado a λ2.
 */
export function analyzeQuadraticForm(m: SymMatrix2x2): QuadraticFormAnalysis {
  const { a, b, c } = m;
  const trace = a + c;
  const det = a * c - b * b;
  const diff = a - c;
  const hyp = Math.hypot(diff, 2 * b);
  const lambda1 = 0.5 * (trace + hyp);
  const lambda2 = 0.5 * (trace - hyp);

  const theta = hyp < 1e-12 ? 0 : 0.5 * Math.atan2(2 * b, diff);
  const q1: Vec2 = { x: Math.cos(theta), y: Math.sin(theta) };
  const q2: Vec2 = { x: -Math.sin(theta), y: Math.cos(theta) };

  const nPlus = (lambda1 > EIG_EPS ? 1 : 0) + (lambda2 > EIG_EPS ? 1 : 0);
  const nMinus = (lambda1 < -EIG_EPS ? 1 : 0) + (lambda2 < -EIG_EPS ? 1 : 0);
  const nZero = 2 - nPlus - nMinus;

  let classification: DefinitenessClass;
  let conicType: string;

  if (nPlus === 2) {
    classification = 'Definida positiva';
    conicType = 'Elipses (k > 0)';
  } else if (nMinus === 2) {
    classification = 'Definida negativa';
    conicType = 'Elipses (k < 0)';
  } else if (nPlus === 1 && nMinus === 1) {
    classification = 'Indefinida';
    conicType = 'Hipérboles e assíntotas';
  } else if (nPlus === 1 && nZero === 1) {
    classification = 'Semidefinida positiva';
    conicType = 'Faixas paralelas (k ≥ 0)';
  } else if (nMinus === 1 && nZero === 1) {
    classification = 'Semidefinida negativa';
    conicType = 'Faixas paralelas (k ≤ 0)';
  } else {
    classification = 'Nula (semidefinida)';
    conicType = 'Plano inteiro (k = 0)';
  }

  let hasCholesky = false;
  let cholesky: CholeskyFactor | null = null;
  let choleskyReason = '';

  if (nPlus === 2 && a > EIG_EPS && det > EIG_EPS) {
    const r11 = Math.sqrt(a);
    const r12 = b / r11;
    const rad = Math.max(0, c - r12 * r12);
    const r22 = Math.sqrt(rad);
    hasCholesky = true;
    cholesky = { r11, r12, r22 };
    choleskyReason = 'Pivôs principais Δ₁ = a > 0 e Δ₂ = det(A) > 0';
  } else if (a <= EIG_EPS) {
    choleskyReason = 'Não (falha Δ₁ = a > 0)';
  } else {
    choleskyReason = 'Não (falha Δ₂ = det(A) > 0)';
  }

  return {
    a,
    b,
    c,
    trace,
    det,
    lambda1,
    lambda2,
    theta,
    q1,
    q2,
    inertia: [nPlus, nMinus, nZero],
    classification,
    conicType,
    hasCholesky,
    cholesky,
    choleskyReason,
  };
}

interface CurveSpec {
  id: string;
  d: string;
  sign: 'pos' | 'neg' | 'zero';
  level: number;
  labelPos?: Vec2;
  labelText?: string;
}

function buildLevelCurves(
  info: QuadraticFormAnalysis,
  toX: (x: number) => number,
  toY: (y: number) => number,
  extent: number,
): CurveSpec[] {
  const curves: CurveSpec[] = [];
  const { lambda1, lambda2, q1, q2 } = info;
  const maxR = extent * 1.55;

  const toWorld = (y1: number, y2: number): Vec2 => ({
    x: y1 * q1.x + y2 * q2.x,
    y: y1 * q1.y + y2 * q2.y,
  });

  const polylinePath = (pts: Vec2[], closed = false): string => {
    if (pts.length === 0) return '';
    const cmds = pts.map(
      (p, i) => `${i === 0 ? 'M' : 'L'} ${toX(p.x).toFixed(1)} ${toY(p.y).toFixed(1)}`,
    );
    if (closed) cmds.push('Z');
    return cmds.join(' ');
  };

  // Caso 1: Definida positiva (elipses para k > 0)
  if (lambda1 > EIG_EPS && lambda2 > EIG_EPS) {
    POSITIVE_LEVELS.forEach((k, idx) => {
      const rx = Math.sqrt(k / lambda1);
      const ry = Math.sqrt(k / lambda2);
      if (Math.min(rx, ry) > maxR * 1.15) return;
      const pts: Vec2[] = [];
      const steps = 96;
      for (let i = 0; i < steps; i += 1) {
        const ang = (2 * Math.PI * i) / steps;
        pts.push(toWorld(rx * Math.cos(ang), ry * Math.sin(ang)));
      }
      const lp = idx === 1 ? toWorld(rx * Math.cos(0.65), ry * Math.sin(0.65)) : undefined;
      curves.push({
        id: `pos-ell-${k}`,
        d: polylinePath(pts, true),
        sign: 'pos',
        level: k,
        labelPos: lp,
        labelText: lp ? `+${formatPt(k, 1)}` : undefined,
      });
    });
    return curves;
  }

  // Caso 2: Definida negativa (elipses para k < 0)
  if (lambda1 < -EIG_EPS && lambda2 < -EIG_EPS) {
    POSITIVE_LEVELS.forEach((absK, idx) => {
      const k = -absK;
      const rx = Math.sqrt(k / lambda1);
      const ry = Math.sqrt(k / lambda2);
      if (Math.min(rx, ry) > maxR * 1.15) return;
      const pts: Vec2[] = [];
      const steps = 96;
      for (let i = 0; i < steps; i += 1) {
        const ang = (2 * Math.PI * i) / steps;
        pts.push(toWorld(rx * Math.cos(ang), ry * Math.sin(ang)));
      }
      const lp = idx === 1 ? toWorld(rx * Math.cos(0.65), ry * Math.sin(0.65)) : undefined;
      curves.push({
        id: `neg-ell-${absK}`,
        d: polylinePath(pts, true),
        sign: 'neg',
        level: k,
        labelPos: lp,
        labelText: lp ? formatPt(k, 1) : undefined,
      });
    });
    return curves;
  }

  // Caso 3: Indefinida (λ1 > 0, λ2 < 0) — hipérboles + assíntotas k = 0
  if (lambda1 > EIG_EPS && lambda2 < -EIG_EPS) {
    const p = lambda1;
    const q = -lambda2;
    const invSqrtP = 1 / Math.sqrt(p);
    const invSqrtQ = 1 / Math.sqrt(q);

    // Nível zero: duas retas assíntotas
    for (const sgn of [1, -1] as const) {
      const dVec = toWorld(invSqrtP, sgn * invSqrtQ);
      const dn = Math.hypot(dVec.x, dVec.y) || 1;
      const ux = dVec.x / dn;
      const uy = dVec.y / dn;
      const pA = { x: -maxR * ux, y: -maxR * uy };
      const pB = { x: maxR * ux, y: maxR * uy };
      curves.push({
        id: `zero-asym-${sgn}`,
        d: polylinePath([pA, pB], false),
        sign: 'zero',
        level: 0,
        labelPos: sgn === 1 ? { x: ux * 2.05, y: uy * 2.05 } : undefined,
        labelText: sgn === 1 ? 'k = 0' : undefined,
      });
    }

    // Ramos positivos p y1^2 - q y2^2 = k > 0
    POSITIVE_LEVELS.slice(0, 4).forEach((k, idx) => {
      const aH = Math.sqrt(k / p);
      const bH = Math.sqrt(k / q);
      if (aH > maxR) return;
      const sMax = Math.asinh(maxR / Math.max(bH, 0.25)) + 0.4;
      const steps = 64;
      for (const branch of [1, -1] as const) {
        const pts: Vec2[] = [];
        for (let i = 0; i <= steps; i += 1) {
          const s = -sMax + (2 * sMax * i) / steps;
          pts.push(toWorld(branch * aH * Math.cosh(s), bH * Math.sinh(s)));
        }
        const lp = idx === 1 && branch === 1 ? toWorld(aH * Math.cosh(0.42), bH * Math.sinh(0.42)) : undefined;
        curves.push({
          id: `pos-hyp-${k}-${branch}`,
          d: polylinePath(pts, false),
          sign: 'pos',
          level: k,
          labelPos: lp,
          labelText: lp ? `+${formatPt(k, 1)}` : undefined,
        });
      }
    });

    // Ramos negativos p y1^2 - q y2^2 = -k < 0
    POSITIVE_LEVELS.slice(0, 4).forEach((absK, idx) => {
      const aH = Math.sqrt(absK / p);
      const bH = Math.sqrt(absK / q);
      if (bH > maxR) return;
      const sMax = Math.asinh(maxR / Math.max(aH, 0.25)) + 0.4;
      const steps = 64;
      for (const branch of [1, -1] as const) {
        const pts: Vec2[] = [];
        for (let i = 0; i <= steps; i += 1) {
          const s = -sMax + (2 * sMax * i) / steps;
          pts.push(toWorld(aH * Math.sinh(s), branch * bH * Math.cosh(s)));
        }
        const lp = idx === 1 && branch === 1 ? toWorld(aH * Math.sinh(0.42), bH * Math.cosh(0.42)) : undefined;
        curves.push({
          id: `neg-hyp-${absK}-${branch}`,
          d: polylinePath(pts, false),
          sign: 'neg',
          level: -absK,
          labelPos: lp,
          labelText: lp ? formatPt(-absK, 1) : undefined,
        });
      }
    });
    return curves;
  }

  // Caso 4: Semidefinida positiva (λ1 > 0, λ2 = 0) — retas paralelas a q2
  if (lambda1 > EIG_EPS && Math.abs(lambda2) <= EIG_EPS) {
    // k = 0: reta span(q2)
    curves.push({
      id: 'zero-line-psd',
      d: polylinePath([toWorld(0, -maxR), toWorld(0, maxR)], false),
      sign: 'zero',
      level: 0,
      labelPos: toWorld(0, 1.9),
      labelText: 'k = 0',
    });

    POSITIVE_LEVELS.slice(0, 4).forEach((k, idx) => {
      const d1 = Math.sqrt(k / lambda1);
      if (d1 > maxR) return;
      for (const sgn of [1, -1] as const) {
        const pA = toWorld(sgn * d1, -maxR);
        const pB = toWorld(sgn * d1, maxR);
        const lp = idx === 1 && sgn === 1 ? toWorld(d1, 1.25) : undefined;
        curves.push({
          id: `pos-par-${k}-${sgn}`,
          d: polylinePath([pA, pB], false),
          sign: 'pos',
          level: k,
          labelPos: lp,
          labelText: lp ? `+${formatPt(k, 1)}` : undefined,
        });
      }
    });
    return curves;
  }

  // Caso 5: Semidefinida negativa (λ1 = 0, λ2 < 0) — retas paralelas a q1
  if (Math.abs(lambda1) <= EIG_EPS && lambda2 < -EIG_EPS) {
    curves.push({
      id: 'zero-line-nsd',
      d: polylinePath([toWorld(-maxR, 0), toWorld(maxR, 0)], false),
      sign: 'zero',
      level: 0,
      labelPos: toWorld(1.9, 0),
      labelText: 'k = 0',
    });

    POSITIVE_LEVELS.slice(0, 4).forEach((absK, idx) => {
      const d2 = Math.sqrt(absK / -lambda2);
      if (d2 > maxR) return;
      for (const sgn of [1, -1] as const) {
        const pA = toWorld(-maxR, sgn * d2);
        const pB = toWorld(maxR, sgn * d2);
        const lp = idx === 1 && sgn === 1 ? toWorld(1.25, d2) : undefined;
        curves.push({
          id: `neg-par-${absK}-${sgn}`,
          d: polylinePath([pA, pB], false),
          sign: 'neg',
          level: -absK,
          labelPos: lp,
          labelText: lp ? formatPt(-absK, 1) : undefined,
        });
      }
    });
    return curves;
  }

  return curves;
}

function QuadraticFormsConicsLabComponent(props: QuadraticFormsConicsProps) {
  const uid = useId();
  const [sym, setSym] = useState<SymMatrix2x2>({ a: props.a, b: props.b, c: props.c });

  useEffect(() => {
    setSym({ a: props.a, b: props.b, c: props.c });
  }, [props.a, props.b, props.c]);

  const info = useMemo(() => analyzeQuadraticForm(sym), [sym]);

  const size = 420;
  const pad = 30;
  const extent = 3.0;
  const cx = size / 2;
  const cy = size / 2;
  const scale = (size / 2 - pad) / extent;
  const toX = (x: number) => cx + x * scale;
  const toY = (y: number) => cy - y * scale;

  const curves = useMemo(
    () => buildLevelCurves(info, toX, toY, extent),
    [info],
  );

  // Símbolo de ângulo reto entre q1 e q2 na origem
  const rightAnglePath = useMemo(() => {
    const r = 0.22;
    const p1 = { x: r * info.q1.x, y: r * info.q1.y };
    const p12 = { x: r * (info.q1.x + info.q2.x), y: r * (info.q1.y + info.q2.y) };
    const p2 = { x: r * info.q2.x, y: r * info.q2.y };
    return `M ${toX(p1.x).toFixed(1)} ${toY(p1.y).toFixed(1)} L ${toX(p12.x).toFixed(1)} ${toY(p12.y).toFixed(1)} L ${toX(p2.x).toFixed(1)} ${toY(p2.y).toFixed(1)}`;
  }, [info.q1, info.q2]);

  const q1Tip = { x: info.q1.x * 1.0, y: info.q1.y * 1.0 };
  const q2Tip = { x: info.q2.x * 1.0, y: info.q2.y * 1.0 };

  const placeVecLabel = (v: Vec2, dist = 1.24) => ({
    x: clamp(toX(v.x * dist), pad + 18, size - pad - 18),
    y: clamp(toY(v.y * dist), pad + 14, size - pad - 14),
  });

  const q1LabelPos = placeVecLabel(info.q1, 1.28);
  const q2LabelPos = placeVecLabel(info.q2, 1.28);

  const sliderBound = (val: number) => {
    const hi = Math.max(3, Math.ceil(Math.abs(val)));
    return { min: -hi, max: hi };
  };

  const classColor =
    info.classification === 'Definida positiva'
      ? 'var(--ok)'
      : info.classification === 'Definida negativa'
        ? 'var(--chart-2, #D55E00)'
        : info.classification === 'Indefinida'
          ? 'var(--warn)'
          : 'var(--chart-1, #0072B2)';

  const expandedFormula = `Q(x) = ${formatSignedTerm(sym.a, 'x₁²', true)}${formatSignedTerm(2 * sym.b, 'x₁x₂', false)}${formatSignedTerm(sym.c, 'x₂²', false)}`;
  const spectralFormula = `= ${formatSignedTerm(info.lambda1, 'y₁²', true)}${formatSignedTerm(info.lambda2, 'y₂²', false)}`;

  return (
    <div
      className="qfc-root"
      role="region"
      aria-label="Laboratório interativo de formas quadráticas, curvas de nível cônicas, eixos principais e inércia de Sylvester"
    >
      <style>{`
        .qfc-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .qfc-root *, .qfc-root *::before, .qfc-root *::after {
          box-sizing: border-box;
        }
        .qfc-toolbar {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .qfc-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
        }
        .qfc-btn {
          min-height: 36px;
          padding: 0.32rem 0.65rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.78rem;
          font-weight: 500;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .qfc-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .qfc-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .qfc-btn--muted {
          border-color: var(--line);
          color: var(--muted);
        }
        .qfc-btn:focus-visible,
        .qfc-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .qfc-workspace {
          display: grid;
          grid-template-columns: minmax(0, 1.15fr) minmax(240px, 0.85fr);
          gap: 0.85rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
          align-items: start;
        }
        .qfc-card {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.65rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .qfc-panel-head {
          display: flex;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.4rem;
          flex-wrap: wrap;
        }
        .qfc-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .qfc-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .qfc-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .qfc-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.85rem;
          font-size: 0.73rem;
          color: var(--muted);
          padding-top: 0.1rem;
        }
        .qfc-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .qfc-swatch-svg {
          width: 20px;
          min-width: 20px;
          height: 12px;
          flex-shrink: 0;
          display: block;
        }
        .qfc-controls {
          display: flex;
          flex-direction: column;
          gap: 0.6rem;
          min-width: 0;
        }
        .qfc-group {
          padding: 0.65rem 0.75rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          display: flex;
          flex-direction: column;
          gap: 0.48rem;
          min-width: 0;
        }
        .qfc-group-title {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 0.4rem;
          font-size: 0.77rem;
          font-weight: 700;
          color: var(--ink);
        }
        .qfc-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.1rem;
        }
        .qfc-label {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--ink);
        }
        .qfc-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.74rem;
          font-weight: 600;
          color: var(--ink);
          background: var(--paper);
          border: 1px solid var(--line);
          padding: 0.05rem 0.4rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .qfc-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 22px;
          display: block;
        }
        .qfc-formula {
          padding: 0.6rem 0.72rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.74rem;
          display: flex;
          flex-direction: column;
          gap: 0.35rem;
          min-width: 0;
          overflow-wrap: anywhere;
        }
        .qfc-mat-row {
          display: flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 0.45rem;
        }
        .qfc-mat {
          display: inline-grid;
          grid-template-columns: repeat(2, minmax(2.5rem, auto));
          gap: 0.12rem 0.45rem;
          padding: 0.14rem 0.34rem;
          border-left: 1.8px solid var(--border-strong);
          border-right: 1.8px solid var(--border-strong);
          border-radius: 3px;
          text-align: right;
        }
        .qfc-cholesky-box {
          padding: 0.55rem 0.7rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          font-size: 0.75rem;
          display: flex;
          flex-direction: column;
          gap: 0.35rem;
          min-width: 0;
        }
        .qfc-badge {
          display: inline-flex;
          align-items: center;
          padding: 0.12rem 0.46rem;
          border-radius: 999px;
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.72rem;
          font-weight: 700;
        }
        .qfc-badge--ok {
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ok);
        }
        .qfc-badge--no {
          background: var(--warn-soft, var(--surface));
          color: var(--warn);
        }
        .qfc-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding-top: 0.7rem;
          gap: 0.55rem 0;
        }
        .qfc-metric {
          padding: 0 0.65rem;
          min-width: 0;
        }
        .qfc-metric:first-child { padding-left: 0; }
        .qfc-metric:last-child { padding-right: 0; }
        .qfc-metric + .qfc-metric { border-left: 1px solid var(--line); }
        .qfc-metric-label {
          font-size: 0.72rem;
          font-weight: 500;
          color: var(--muted);
          margin-bottom: 0.12rem;
          line-height: 1.25;
        }
        .qfc-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.9rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
          word-break: break-word;
        }
        .qfc-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        @media (max-width: 760px) {
          .qfc-workspace {
            grid-template-columns: 1fr;
          }
          .qfc-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .qfc-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
        }
        @media (max-width: 480px) {
          .qfc-btn {
            min-height: 44px;
            padding: 0.4rem 0.65rem;
            font-size: 0.76rem;
          }
          .qfc-card, .qfc-group, .qfc-formula, .qfc-cholesky-box {
            padding: 0.55rem;
          }
        }
      `}</style>

      {/* Presets e restauração */}
      <div className="qfc-toolbar">
        <div className="qfc-presets" role="group" aria-label="Exemplos canônicos de formas quadráticas">
          {PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="qfc-btn"
              data-active={isNearSym(sym, preset.params)}
              aria-label={preset.ariaLabel}
              onClick={() => setSym({ ...preset.params })}
            >
              {preset.label}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="qfc-btn qfc-btn--muted"
          onClick={() => setSym({ a: props.a, b: props.b, c: props.c })}
          aria-label="Restaurar matriz simétrica inicial"
        >
          Restaurar
        </button>
      </div>

      {/* Área principal */}
      <div className="qfc-workspace">
        <div className="qfc-card">
          <div className="qfc-panel-head">
            <span className="qfc-panel-title">Curvas de nível xᵀAx = k e eixos principais q₁, q₂</span>
            <span className="qfc-panel-sub">{info.conicType}</span>
          </div>

          <svg
            className="qfc-svg"
            viewBox={`0 0 ${size} ${size}`}
            role="img"
            aria-label={`Curvas de nível da forma quadrática para matriz simétrica com a igual a ${formatPt(sym.a, 2)}, b igual a ${formatPt(sym.b, 2)} e c igual a ${formatPt(sym.c, 2)}, autovalores ${formatPt(info.lambda1, 2)} e ${formatPt(info.lambda2, 2)}, classificação ${info.classification}`}
          >
            <defs>
              <clipPath id={`${uid}-clip`}>
                <rect x={pad} y={pad} width={size - 2 * pad} height={size - 2 * pad} rx="4" />
              </clipPath>
              <marker
                id={`${uid}-arr-q1`}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--ink)" />
              </marker>
              <marker
                id={`${uid}-arr-q2`}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--chart-3, #007556)" />
              </marker>
            </defs>

            <rect
              x={pad}
              y={pad}
              width={size - 2 * pad}
              height={size - 2 * pad}
              fill="var(--paper)"
              stroke="var(--line)"
              strokeWidth="1"
            />

            <g clipPath={`url(#${uid}-clip)`}>
              {/* Grade cartesiana */}
              {[-2, -1, 1, 2].map((t) => (
                <g key={`grid-${t}`} stroke="var(--line)" strokeWidth="0.9">
                  <line x1={toX(t)} y1={pad} x2={toX(t)} y2={size - pad} />
                  <line x1={pad} y1={toY(t)} x2={size - pad} y2={toY(t)} />
                </g>
              ))}

              {/* Eixos coordenados */}
              <line x1={pad} y1={cy} x2={size - pad} y2={cy} stroke="var(--border-strong)" strokeWidth="1" opacity="0.65" />
              <line x1={cx} y1={pad} x2={cx} y2={size - pad} stroke="var(--border-strong)" strokeWidth="1" opacity="0.65" />

              {/* Retas-guia dos eixos principais */}
              <line
                x1={toX(-info.q1.x * 4.5)}
                y1={toY(-info.q1.y * 4.5)}
                x2={toX(info.q1.x * 4.5)}
                y2={toY(info.q1.y * 4.5)}
                stroke="var(--ink)"
                strokeWidth="1"
                strokeDasharray="2 4"
                opacity="0.35"
              />
              <line
                x1={toX(-info.q2.x * 4.5)}
                y1={toY(-info.q2.y * 4.5)}
                x2={toX(info.q2.x * 4.5)}
                y2={toY(info.q2.y * 4.5)}
                stroke="var(--chart-3, #007556)"
                strokeWidth="1"
                strokeDasharray="2 4"
                opacity="0.35"
              />

              {/* Círculo unitário de referência ||x|| = 1 */}
              <circle
                cx={cx}
                cy={cy}
                r={scale}
                fill="none"
                stroke="var(--muted)"
                strokeWidth="1"
                strokeDasharray="2 3.5"
                opacity="0.4"
              />

              {/* Curvas de nível x^T A x = k */}
              {curves.map((curve) => {
                const stroke =
                  curve.sign === 'pos'
                    ? 'var(--chart-1, #0072B2)'
                    : curve.sign === 'neg'
                      ? 'var(--chart-2, #D55E00)'
                      : 'var(--muted)';
                const dash =
                  curve.sign === 'zero'
                    ? '7 4'
                    : curve.sign === 'neg'
                      ? '5.5 3'
                      : undefined;
                const width = curve.sign === 'zero' ? 1.8 : 1.75;
                return (
                  <path
                    key={curve.id}
                    d={curve.d}
                    fill="none"
                    stroke={stroke}
                    strokeWidth={width}
                    strokeDasharray={dash}
                    opacity={curve.sign === 'zero' ? 0.9 : 0.88}
                  />
                );
              })}

              {/* Rótulos discretos de nível com halo paintOrder */}
              {curves.map((curve) => {
                if (!curve.labelPos || !curve.labelText) return null;
                const lx = toX(curve.labelPos.x);
                const ly = toY(curve.labelPos.y);
                if (lx < pad + 24 || lx > size - pad - 24 || ly < pad + 18 || ly > size - pad - 18) {
                  return null;
                }
                const fill =
                  curve.sign === 'pos'
                    ? 'var(--chart-1, #0072B2)'
                    : curve.sign === 'neg'
                      ? 'var(--chart-2, #D55E00)'
                      : 'var(--muted)';
                return (
                  <text
                    key={`lbl-${curve.id}`}
                    x={lx}
                    y={ly}
                    textAnchor="middle"
                    dominantBaseline="middle"
                    fontSize="10"
                    fontWeight="700"
                    fill={fill}
                    stroke="var(--paper)"
                    strokeWidth={3.5}
                    strokeLinejoin="round"
                    paintOrder="stroke"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {curve.labelText}
                  </text>
                );
              })}

              {/* Caso forma nula */}
              {info.classification === 'Nula (semidefinida)' && (
                <g>
                  <rect
                    x={pad + 10}
                    y={pad + 10}
                    width="184"
                    height="22"
                    rx="5"
                    fill="var(--paper)"
                    stroke="var(--muted)"
                    strokeWidth="1.2"
                  />
                  <text
                    x={pad + 18}
                    y={pad + 24.5}
                    fontSize="10.5"
                    fontWeight="700"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    Forma nula: xᵀAx ≡ 0 em ℝ²
                  </text>
                </g>
              )}

              {/* Marca de ortogonalidade q1 ⊥ q2 */}
              <path d={rightAnglePath} fill="none" stroke="var(--muted)" strokeWidth="1.2" opacity="0.85" />

              {/* Autovetores unitários principais q1 e q2 */}
              <line
                x1={cx}
                y1={cy}
                x2={toX(q1Tip.x)}
                y2={toY(q1Tip.y)}
                stroke="var(--ink)"
                strokeWidth="2.8"
                markerEnd={`url(#${uid}-arr-q1)`}
              />
              <line
                x1={cx}
                y1={cy}
                x2={toX(q2Tip.x)}
                y2={toY(q2Tip.y)}
                stroke="var(--chart-3, #007556)"
                strokeWidth="2.8"
                markerEnd={`url(#${uid}-arr-q2)`}
              />

              {/* Rótulos q1 e q2 com halo */}
              <text
                x={q1LabelPos.x}
                y={q1LabelPos.y}
                textAnchor="middle"
                dominantBaseline="middle"
                fontSize="12"
                fontWeight="700"
                fill="var(--ink)"
                stroke="var(--paper)"
                strokeWidth={3.5}
                strokeLinejoin="round"
                paintOrder="stroke"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                q₁
              </text>
              <text
                x={q2LabelPos.x}
                y={q2LabelPos.y}
                textAnchor="middle"
                dominantBaseline="middle"
                fontSize="12"
                fontWeight="700"
                fill="var(--chart-3, #007556)"
                stroke="var(--paper)"
                strokeWidth={3.5}
                strokeLinejoin="round"
                paintOrder="stroke"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                q₂
              </text>

              <circle cx={cx} cy={cy} r="3.2" fill="var(--ink)" />
            </g>

            {/* Ticks externos */}
            {[-2, -1, 1, 2].map((t) => (
              <g
                key={`tick-${t}`}
                fontSize="9.5"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                <text x={toX(t)} y={size - 11} textAnchor="middle">
                  {t < 0 ? `−${Math.abs(t)}` : t}
                </text>
                <text x={15} y={toY(t) + 3.5} textAnchor="middle">
                  {t < 0 ? `−${Math.abs(t)}` : t}
                </text>
              </g>
            ))}
            <text
              x={size - pad + 5}
              y={cy + 3.5}
              textAnchor="start"
              fontSize="10.5"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              x₁
            </text>
            <text
              x={cx}
              y={18}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              x₂
            </text>
          </svg>

          {/* Legenda com swatches SVG com flexShrink: 0 */}
          <div className="qfc-legend">
            <span className="qfc-legend-item">
              <svg className="qfc-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                <line x1="1" y1="6" x2="19" y2="6" stroke="var(--chart-1, #0072B2)" strokeWidth="2.3" />
              </svg>
              <span>Nível k &gt; 0</span>
            </span>
            <span className="qfc-legend-item">
              <svg className="qfc-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                <line
                  x1="1"
                  y1="6"
                  x2="19"
                  y2="6"
                  stroke="var(--chart-2, #D55E00)"
                  strokeWidth="2.3"
                  strokeDasharray="4.5 2.5"
                />
              </svg>
              <span>Nível k &lt; 0</span>
            </span>
            <span className="qfc-legend-item">
              <svg className="qfc-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                <line
                  x1="1"
                  y1="6"
                  x2="19"
                  y2="6"
                  stroke="var(--muted)"
                  strokeWidth="2"
                  strokeDasharray="6 3"
                />
              </svg>
              <span>Nível k = 0</span>
            </span>
            <span className="qfc-legend-item">
              <svg className="qfc-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                <line x1="1" y1="6" x2="19" y2="6" stroke="var(--ink)" strokeWidth="2.6" />
              </svg>
              <span>Autovetor q₁ (λ₁)</span>
            </span>
            <span className="qfc-legend-item">
              <svg className="qfc-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                <line x1="1" y1="6" x2="19" y2="6" stroke="var(--chart-3, #007556)" strokeWidth="2.6" />
              </svg>
              <span>Autovetor q₂ (λ₂)</span>
            </span>
          </div>
        </div>

        {/* Coluna de controles e fórmulas */}
        <div className="qfc-controls">
          <div className="qfc-group">
            <div className="qfc-group-title">
              <span>Matriz simétrica A = [[a, b], [b, c]]</span>
              <span className="qfc-panel-sub">A = Aᵀ</span>
            </div>
            {(
              [
                { key: 'a', label: 'a (entrada a₁₁)' },
                { key: 'b', label: 'b (entrada fora da diagonal)' },
                { key: 'c', label: 'c (entrada a₂₂)' },
              ] as const
            ).map(({ key, label }) => {
              const bnd = sliderBound(sym[key]);
              return (
                <div key={key}>
                  <div className="qfc-control-top">
                    <label className="qfc-label" htmlFor={`${uid}-${key}`}>
                      {label}
                    </label>
                    <span className="qfc-pill">{formatPt(sym[key], 2)}</span>
                  </div>
                  <input
                    id={`${uid}-${key}`}
                    className="qfc-range"
                    type="range"
                    min={bnd.min}
                    max={bnd.max}
                    step={0.1}
                    value={sym[key]}
                    aria-label={`Parâmetro ${label}`}
                    onChange={(e) => setSym((prev) => ({ ...prev, [key]: Number(e.target.value) }))}
                  />
                </div>
              );
            })}
          </div>

          {/* Forma quadrática original vs diagonalizada */}
          <div className="qfc-formula" aria-label="Expressão da forma quadrática nas coordenadas originais e principais">
            <div className="qfc-mat-row">
              <span>A =</span>
              <span className="qfc-mat">
                <span>{formatPt(sym.a, 2)}</span>
                <span>{formatPt(sym.b, 2)}</span>
                <span>{formatPt(sym.b, 2)}</span>
                <span>{formatPt(sym.c, 2)}</span>
              </span>
              <span className="qfc-panel-sub">
                det = {formatPt(info.det, 2)} · tr = {formatPt(info.trace, 2)}
              </span>
            </div>
            <div>{expandedFormula}</div>
            <div style={{ color: 'var(--accent)', fontWeight: 600 }}>{spectralFormula}</div>
            <div className="qfc-panel-sub">
              q₁ = ({formatPt(info.q1.x, 2)}; {formatPt(info.q1.y, 2)})ᵀ · q₂ = ({formatPt(info.q2.x, 2)};{' '}
              {formatPt(info.q2.y, 2)})ᵀ
            </div>
          </div>

          {/* Fatoração de Cholesky A = RᵀR */}
          <div className="qfc-cholesky-box" aria-live="polite">
            <div className="qfc-group-title">
              <span>Fatoração de Cholesky (A = RᵀR)</span>
              <span className={`qfc-badge ${info.hasCholesky ? 'qfc-badge--ok' : 'qfc-badge--no'}`}>
                {info.hasCholesky ? 'Admite' : 'Não admite'}
              </span>
            </div>
            {info.hasCholesky && info.cholesky ? (
              <div className="qfc-mat-row" style={{ fontFamily: "var(--font-mono, 'IBM Plex Mono', monospace)" }}>
                <span>R =</span>
                <span className="qfc-mat">
                  <span>{formatPt(info.cholesky.r11, 2)}</span>
                  <span>{formatPt(info.cholesky.r12, 2)}</span>
                  <span style={{ color: 'var(--muted)' }}>0,00</span>
                  <span>{formatPt(info.cholesky.r22, 2)}</span>
                </span>
              </div>
            ) : null}
            <div className="qfc-panel-sub">{info.choleskyReason}</div>
          </div>
        </div>
      </div>

      {/* Faixa de métricas espectrais */}
      <div className="qfc-metrics" aria-live="polite">
        <div className="qfc-metric">
          <div className="qfc-metric-label">Autovalores λ₁, λ₂</div>
          <div className="qfc-metric-value">
            {formatPt(info.lambda1, 2)} ; {formatPt(info.lambda2, 2)}
          </div>
          <div className="qfc-metric-sub">Ordenados: λ₁ ≥ λ₂</div>
        </div>

        <div className="qfc-metric">
          <div className="qfc-metric-label">Inércia de Sylvester</div>
          <div className="qfc-metric-value">
            ({info.inertia[0]}, {info.inertia[1]}, {info.inertia[2]})
          </div>
          <div className="qfc-metric-sub">(n₊, n₋, n₀) invariante por congruência</div>
        </div>

        <div className="qfc-metric">
          <div className="qfc-metric-label">Classificação</div>
          <div className="qfc-metric-value" style={{ color: classColor, fontSize: '0.84rem' }}>
            {info.classification}
          </div>
          <div className="qfc-metric-sub">{info.conicType}</div>
        </div>

        <div className="qfc-metric">
          <div className="qfc-metric-label">Cholesky A = RᵀR</div>
          <div
            className="qfc-metric-value"
            style={{ color: info.hasCholesky ? 'var(--ok)' : 'var(--warn)', fontSize: '0.86rem' }}
          >
            {info.hasCholesky ? 'Sim (definida positiva)' : 'Não existe'}
          </div>
          <div className="qfc-metric-sub">Critério de Sylvester: a &gt; 0 e det &gt; 0</div>
        </div>
      </div>
    </div>
  );
}

export const quadraticFormsConicsLabWidget: WidgetDefinition<QuadraticFormsConicsProps> = {
  id: 'quadratic-forms-conics-lab',
  bookSlug: 'algebra-linear',
  kind: 'interactive_lab',
  title: 'Formas quadráticas, curvas de nível cônicas e inércia de Sylvester',
  propsSchema: quadraticFormsConicsPropsSchema,
  defaultProps: QUADRATIC_FORMS_DEFAULT_PROPS,
  Component: QuadraticFormsConicsLabComponent,
};

export default quadraticFormsConicsLabWidget;
