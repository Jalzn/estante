import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const changeOfBasisPropsSchema = z
  .object({
    b1: z.tuple([z.number().finite(), z.number().finite()]).default([1.6, 0.8]),
    b2: z.tuple([z.number().finite(), z.number().finite()]).default([-0.8, 1.4]),
    showOperator: z.boolean().default(true),
  })
  .strict();

export type ChangeOfBasisProps = z.infer<typeof changeOfBasisPropsSchema>;

export const CHANGE_OF_BASIS_DEFAULT_PROPS: ChangeOfBasisProps = {
  b1: [1.6, 0.8],
  b2: [-0.8, 1.4],
  showOperator: true,
};

interface Vec2 {
  x: number;
  y: number;
}

interface Mat2 {
  a11: number;
  a12: number;
  a21: number;
  a22: number;
}

interface BasisPreset {
  id: string;
  label: string;
  ariaLabel: string;
  b1: [number, number];
  b2: [number, number];
}

interface OperatorPreset {
  id: string;
  label: string;
  ariaLabel: string;
  matrix: Mat2;
}

const BASIS_PRESETS: BasisPreset[] = [
  {
    id: 'padrao',
    label: 'Padrão',
    ariaLabel: 'Base padrão bem condicionada',
    b1: [1.6, 0.8],
    b2: [-0.8, 1.4],
  },
  {
    id: 'rotacionada',
    label: 'Ortogonal (37°)',
    ariaLabel: 'Base ortogonal rotacionada em aproximadamente 37 graus',
    b1: [1.2, 0.9],
    b2: [-0.9, 1.2],
  },
  {
    id: 'cisalhada',
    label: 'Cisalhada',
    ariaLabel: 'Base oblíqua cisalhada',
    b1: [1.5, 0.0],
    b2: [1.1, 1.2],
  },
  {
    id: 'quase-colinear',
    label: 'Quase colinear',
    ariaLabel: 'Base quase colinear mal condicionada',
    b1: [1.6, 0.8],
    b2: [1.5, 0.95],
  },
];

const OPERATOR_PRESETS: OperatorPreset[] = [
  {
    id: 'shear-scale',
    label: 'Escala + cisalh.',
    ariaLabel: 'Operador linear de escala e cisalhamento',
    matrix: { a11: 1.4, a12: 0.6, a21: 0.0, a22: 0.8 },
  },
  {
    id: 'symmetric',
    label: 'Simétrico',
    ariaLabel: 'Operador linear simétrico com autovetores diagonais',
    matrix: { a11: 1.2, a12: 0.6, a21: 0.6, a22: 1.2 },
  },
  {
    id: 'reflection',
    label: 'Reflexão',
    ariaLabel: 'Operador de reflexão ortogonal com determinante menos um',
    matrix: { a11: 0.6, a12: 0.8, a21: 0.8, a22: -0.6 },
  },
];

export interface ChangeOfBasisAnalysis {
  detP: number;
  isValidBasis: boolean;
  condP: number | null;
  vInB: Vec2 | null;
  c1b1: Vec2 | null;
  c2b2: Vec2 | null;
  tv: Vec2;
  tvInB: Vec2 | null;
  traceA: number;
  detA: number;
  tInB: Mat2 | null;
  traceTB: number | null;
  detTB: number | null;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function formatPt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return '—';
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',').replace('-', '−');
}

function matMul2(X: Mat2, Y: Mat2): Mat2 {
  return {
    a11: X.a11 * Y.a11 + X.a12 * Y.a21,
    a12: X.a11 * Y.a12 + X.a12 * Y.a22,
    a21: X.a21 * Y.a11 + X.a22 * Y.a21,
    a22: X.a21 * Y.a12 + X.a22 * Y.a22,
  };
}

function singularValues2x2(M: Mat2): [number, number] {
  // Autovalores de M^T M (simétrica 2x2)
  const g11 = M.a11 * M.a11 + M.a21 * M.a21;
  const g22 = M.a12 * M.a12 + M.a22 * M.a22;
  const g12 = M.a11 * M.a12 + M.a21 * M.a22;
  const tr = g11 + g22;
  const diff = g11 - g22;
  const disc = Math.sqrt(diff * diff + 4 * g12 * g12);
  const s1 = Math.sqrt(Math.max(0, 0.5 * (tr + disc)));
  const s2 = Math.sqrt(Math.max(0, 0.5 * (tr - disc)));
  return [s1, s2];
}

export function analyzeChangeOfBasis(b1: Vec2, b2: Vec2, v: Vec2, A: Mat2): ChangeOfBasisAnalysis {
  const P: Mat2 = { a11: b1.x, a12: b2.x, a21: b1.y, a22: b2.y };
  const detP = P.a11 * P.a22 - P.a12 * P.a21;
  const isValidBasis = Math.abs(detP) >= 1e-3;

  const tv: Vec2 = {
    x: A.a11 * v.x + A.a12 * v.y,
    y: A.a21 * v.x + A.a22 * v.y,
  };
  const traceA = A.a11 + A.a22;
  const detA = A.a11 * A.a22 - A.a12 * A.a21;

  if (!isValidBasis) {
    return {
      detP,
      isValidBasis: false,
      condP: null,
      vInB: null,
      c1b1: null,
      c2b2: null,
      tv,
      tvInB: null,
      traceA,
      detA,
      tInB: null,
      traceTB: null,
      detTB: null,
    };
  }

  const invP: Mat2 = {
    a11: P.a22 / detP,
    a12: -P.a12 / detP,
    a21: -P.a21 / detP,
    a22: P.a11 / detP,
  };

  const [s1, s2] = singularValues2x2(P);
  const condP = s2 > 1e-12 ? s1 / s2 : Infinity;

  const vInB: Vec2 = {
    x: invP.a11 * v.x + invP.a12 * v.y,
    y: invP.a21 * v.x + invP.a22 * v.y,
  };
  const c1b1: Vec2 = { x: vInB.x * b1.x, y: vInB.x * b1.y };
  const c2b2: Vec2 = { x: vInB.y * b2.x, y: vInB.y * b2.y };

  const tvInB: Vec2 = {
    x: invP.a11 * tv.x + invP.a12 * tv.y,
    y: invP.a21 * tv.x + invP.a22 * tv.y,
  };

  const tInB = matMul2(invP, matMul2(A, P));
  const traceTB = tInB.a11 + tInB.a22;
  const detTB = tInB.a11 * tInB.a22 - tInB.a12 * tInB.a21;

  return {
    detP,
    isValidBasis: true,
    condP,
    vInB,
    c1b1,
    c2b2,
    tv,
    tvInB,
    traceA,
    detA,
    tInB,
    traceTB,
    detTB,
  };
}

function isNearBasis(b1: Vec2, b2: Vec2, p: BasisPreset): boolean {
  return (
    Math.abs(b1.x - p.b1[0]) < 0.03 &&
    Math.abs(b1.y - p.b1[1]) < 0.03 &&
    Math.abs(b2.x - p.b2[0]) < 0.03 &&
    Math.abs(b2.y - p.b2[1]) < 0.03
  );
}

function ChangeOfBasisLabComponent(props: ChangeOfBasisProps) {
  const uid = useId();
  const [b1, setB1] = useState<Vec2>({
    x: clamp(props.b1[0], -2.5, 2.5),
    y: clamp(props.b1[1], -2.5, 2.5),
  });
  const [b2, setB2] = useState<Vec2>({
    x: clamp(props.b2[0], -2.5, 2.5),
    y: clamp(props.b2[1], -2.5, 2.5),
  });
  const [vecV, setVecV] = useState<Vec2>({ x: 1.4, y: 1.8 });
  const [showCanonicalGrid, setShowCanonicalGrid] = useState<boolean>(true);
  const [showOperator, setShowOperator] = useState<boolean>(props.showOperator);
  const [operatorId, setOperatorId] = useState<string>(OPERATOR_PRESETS[0].id);

  useEffect(() => {
    setB1({ x: clamp(props.b1[0], -2.5, 2.5), y: clamp(props.b1[1], -2.5, 2.5) });
    setB2({ x: clamp(props.b2[0], -2.5, 2.5), y: clamp(props.b2[1], -2.5, 2.5) });
    setShowOperator(props.showOperator);
  }, [props.b1, props.b2, props.showOperator]);

  const activeOp = useMemo(
    () => OPERATOR_PRESETS.find((op) => op.id === operatorId) ?? OPERATOR_PRESETS[0],
    [operatorId],
  );

  const info = useMemo(
    () => analyzeChangeOfBasis(b1, b2, vecV, activeOp.matrix),
    [b1, b2, vecV, activeOp.matrix],
  );

  // Geometria SVG em [-3,5; 3,5]^2
  const size = 420;
  const pad = 28;
  const extent = 3.5;
  const cx = size / 2;
  const cy = size / 2;
  const scale = (size / 2 - pad) / extent;

  const toX = (x: number) => cx + x * scale;
  const toY = (y: number) => cy - y * scale;

  // Grade deformada pela base B = (b1, b2)
  const basisGridLines = useMemo(() => {
    if (!info.isValidBasis) return { fam1: [], fam2: [] };
    const fam1: { x1: number; y1: number; x2: number; y2: number; isAxis: boolean }[] = [];
    const fam2: { x1: number; y1: number; x2: number; y2: number; isAxis: boolean }[] = [];
    const span = 12;
    for (let k = -8; k <= 8; k += 1) {
      // Paralelas a b1: k*b2 + t*b1
      fam1.push({
        x1: b1.x * -span + b2.x * k,
        y1: b1.y * -span + b2.y * k,
        x2: b1.x * span + b2.x * k,
        y2: b1.y * span + b2.y * k,
        isAxis: k === 0,
      });
      // Paralelas a b2: k*b1 + t*b2
      fam2.push({
        x1: b1.x * k + b2.x * -span,
        y1: b1.y * k + b2.y * -span,
        x2: b1.x * k + b2.x * span,
        y2: b1.y * k + b2.y * span,
        isAxis: k === 0,
      });
    }
    return { fam1, fam2 };
  }, [b1, b2, info.isValidBasis]);

  const placeTipLabel = (v: Vec2, extraPx = 15) => {
    const sx = toX(v.x);
    const sy = toY(v.y);
    const len = Math.hypot(v.x, v.y);
    const ux = len > 1e-5 ? v.x / len : 1;
    const uy = len > 1e-5 ? v.y / len : 0;
    return {
      x: clamp(sx + ux * extraPx, pad + 18, size - pad - 18),
      y: clamp(sy - uy * extraPx, pad + 14, size - pad - 14),
    };
  };

  const b1Lbl = placeTipLabel(b1, 15);
  const b2Lbl = placeTipLabel(b2, 15);
  const vLbl = placeTipLabel(vecV, 16);
  const tvLbl = placeTipLabel(info.tv, 16);

  // Evita colisão entre rótulos de v e Tv
  const adjTvLbl = { ...tvLbl };
  if (Math.hypot(adjTvLbl.x - vLbl.x, adjTvLbl.y - vLbl.y) < 26) {
    adjTvLbl.y = clamp(adjTvLbl.y - 18, pad + 14, size - pad - 14);
  }

  const handleReset = () => {
    setB1({ x: clamp(props.b1[0], -2.5, 2.5), y: clamp(props.b1[1], -2.5, 2.5) });
    setB2({ x: clamp(props.b2[0], -2.5, 2.5), y: clamp(props.b2[1], -2.5, 2.5) });
    setVecV({ x: 1.4, y: 1.8 });
    setShowCanonicalGrid(true);
    setShowOperator(props.showOperator);
    setOperatorId(OPERATOR_PRESETS[0].id);
  };

  return (
    <div
      className="cbl-root"
      role="region"
      aria-label="Laboratório interativo de mudança de base, coordenadas e semelhança de operadores em ℝ²"
    >
      <style>{`
        .cbl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .cbl-root sub,
        .cbl-root sup {
          line-height: 0;
          font-size: 0.72em;
        }
        .cbl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .cbl-presets,
        .cbl-actions {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .cbl-btn {
          min-height: 36px;
          padding: 0.3rem 0.65rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.78rem;
          font-weight: 500;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .cbl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .cbl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .cbl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .cbl-btn:focus-visible,
        .cbl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .cbl-workspace {
          display: grid;
          grid-template-columns: minmax(0, 1.12fr) minmax(260px, 0.88fr);
          gap: 0.9rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
          align-items: start;
        }
        .cbl-card {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.65rem 0.72rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .cbl-card--warn {
          border-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .cbl-head {
          display: flex;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.45rem;
          flex-wrap: wrap;
        }
        .cbl-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .cbl-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .cbl-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .cbl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.85rem;
          font-size: 0.73rem;
          color: var(--muted);
        }
        .cbl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .cbl-swatch-svg {
          flex-shrink: 0;
          min-width: 20px;
          display: block;
        }
        .cbl-controls {
          display: flex;
          flex-direction: column;
          gap: 0.6rem;
          min-width: 0;
        }
        .cbl-slider-row {
          display: flex;
          flex-direction: column;
          gap: 0.1rem;
        }
        .cbl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
        }
        .cbl-label {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--ink);
        }
        .cbl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.05rem 0.38rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .cbl-pill--c1 { color: var(--chart-1, #006ba4); }
        .cbl-pill--c2 { color: var(--chart-2, #b85000); }
        .cbl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 22px;
          display: block;
        }
        .cbl-pair-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.55rem;
        }
        .cbl-sim-box {
          margin-top: 0.7rem;
          padding: 0.7rem 0.8rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          display: flex;
          flex-direction: column;
          gap: 0.55rem;
        }
        .cbl-sim-mats {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.75rem 1.15rem;
          overflow-x: auto;
          max-width: 100%;
        }
        .cbl-mat-unit {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.76rem;
        }
        .cbl-mat2 {
          display: inline-grid;
          grid-template-columns: repeat(2, minmax(3rem, auto));
          gap: 0.16rem 0.45rem;
          padding: 0.2rem 0.42rem;
          border-left: 2px solid var(--border-strong);
          border-right: 2px solid var(--border-strong);
          border-radius: 4px;
          background: var(--paper);
          text-align: right;
        }
        .cbl-inv-row {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.8rem;
          align-items: center;
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.75rem;
          padding-top: 0.4rem;
          border-top: 1px solid var(--line);
        }
        .cbl-inv-badge {
          font-family: var(--font-sans, 'DM Sans', sans-serif);
          font-size: 0.7rem;
          font-weight: 700;
          padding: 0.12rem 0.45rem;
          border-radius: 999px;
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ok);
        }
        .cbl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding-top: 0.7rem;
          gap: 0.5rem 0;
        }
        .cbl-metric {
          padding: 0 0.65rem;
          min-width: 0;
        }
        .cbl-metric:first-child { padding-left: 0; }
        .cbl-metric:last-child { padding-right: 0; }
        .cbl-metric + .cbl-metric { border-left: 1px solid var(--line); }
        .cbl-metric-label {
          font-size: 0.72rem;
          font-weight: 500;
          color: var(--muted);
          margin-bottom: 0.12rem;
        }
        .cbl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.93rem;
          font-weight: 700;
          color: var(--ink);
          word-break: break-word;
        }
        .cbl-metric-value--ok { color: var(--ok); }
        .cbl-metric-value--warn { color: var(--warn); }
        .cbl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.1rem;
        }
        @media (max-width: 780px) {
          .cbl-workspace {
            grid-template-columns: 1fr;
          }
          .cbl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .cbl-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
        }
        @media (max-width: 480px) {
          .cbl-btn {
            min-height: 44px;
            padding: 0.4rem 0.68rem;
          }
          .cbl-pair-grid {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      {/* Cabeçalho com presets de base e toggles */}
      <div className="cbl-header">
        <div className="cbl-presets" role="group" aria-label="Bases pré-definidas em ℝ²">
          {BASIS_PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              className="cbl-btn"
              data-active={isNearBasis(b1, b2, p)}
              aria-label={p.ariaLabel}
              onClick={() => {
                setB1({ x: p.b1[0], y: p.b1[1] });
                setB2({ x: p.b2[0], y: p.b2[1] });
              }}
            >
              {p.label}
            </button>
          ))}
        </div>
        <div className="cbl-actions">
          <button
            type="button"
            className="cbl-btn"
            data-active={showCanonicalGrid}
            aria-pressed={showCanonicalGrid}
            onClick={() => setShowCanonicalGrid((s) => !s)}
          >
            Grade ℰ
          </button>
          <button
            type="button"
            className="cbl-btn"
            data-active={showOperator}
            aria-pressed={showOperator}
            onClick={() => setShowOperator((s) => !s)}
          >
            Operador T (P⁻¹AP)
          </button>
          <button type="button" className="cbl-btn cbl-btn--reset" onClick={handleReset}>
            Resetar
          </button>
        </div>
      </div>

      {/* Área principal */}
      <div className="cbl-workspace">
        {/* Gráfico 2D */}
        <div className="cbl-card">
          <div className="cbl-head">
            <span className="cbl-title">Plano ℝ²: base canônica ℰ vs. nova base ℬ = (b₁, b₂)</span>
            <span className="cbl-sub">[−3,5; 3,5]²</span>
          </div>

          <svg
            className="cbl-svg"
            viewBox={`0 0 ${size} ${size}`}
            role="img"
            aria-label={`Plano bidimensional com base B formada por b1 igual a (${formatPt(b1.x)}, ${formatPt(b1.y)}) e b2 igual a (${formatPt(b2.x)}, ${formatPt(b2.y)}), vetor v igual a (${formatPt(vecV.x)}, ${formatPt(vecV.y)}) e determinante de P igual a ${formatPt(info.detP)}`}
          >
            <defs>
              <clipPath id={`${uid}-clip`}>
                <rect x={pad} y={pad} width={size - 2 * pad} height={size - 2 * pad} rx="4" />
              </clipPath>
              <marker id={`${uid}-arr-b1`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--chart-1, #006ba4)" />
              </marker>
              <marker id={`${uid}-arr-b2`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--chart-2, #b85000)" />
              </marker>
              <marker id={`${uid}-arr-v`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--accent)" />
              </marker>
              <marker id={`${uid}-arr-tv`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--chart-4, #9c3a70)" />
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
              {/* Grade canônica E */}
              {showCanonicalGrid &&
                [-3, -2, -1, 1, 2, 3].map((t) => (
                  <g key={`can-${t}`} stroke="var(--line)" strokeWidth="1">
                    <line x1={toX(t)} y1={pad} x2={toX(t)} y2={size - pad} />
                    <line x1={pad} y1={toY(t)} x2={size - pad} y2={toY(t)} />
                  </g>
                ))}

              {/* Grade da base B */}
              {info.isValidBasis && (
                <g>
                  {basisGridLines.fam1.map((seg, i) => (
                    <line
                      key={`f1-${i}`}
                      x1={toX(seg.x1)}
                      y1={toY(seg.y1)}
                      x2={toX(seg.x2)}
                      y2={toY(seg.y2)}
                      stroke="var(--chart-1, #006ba4)"
                      strokeWidth={seg.isAxis ? 1.4 : 0.9}
                      opacity={seg.isAxis ? 0.5 : 0.24}
                    />
                  ))}
                  {basisGridLines.fam2.map((seg, i) => (
                    <line
                      key={`f2-${i}`}
                      x1={toX(seg.x1)}
                      y1={toY(seg.y1)}
                      x2={toX(seg.x2)}
                      y2={toY(seg.y2)}
                      stroke="var(--chart-2, #b85000)"
                      strokeWidth={seg.isAxis ? 1.4 : 0.9}
                      opacity={seg.isAxis ? 0.5 : 0.24}
                    />
                  ))}
                </g>
              )}

              {/* Eixos canônicos */}
              <line x1={pad} y1={cy} x2={size - pad} y2={cy} stroke="var(--border-strong)" strokeWidth="1.2" />
              <line x1={cx} y1={pad} x2={cx} y2={size - pad} stroke="var(--border-strong)" strokeWidth="1.2" />

              {/* Decomposição v = c1*b1 + c2*b2 */}
              {info.isValidBasis && info.c1b1 && info.c2b2 && (
                <g strokeWidth="1.5" strokeDasharray="3 3">
                  <line
                    x1={cx}
                    y1={cy}
                    x2={toX(info.c1b1.x)}
                    y2={toY(info.c1b1.y)}
                    stroke="var(--chart-1, #006ba4)"
                    opacity="0.85"
                  />
                  <line
                    x1={toX(info.c1b1.x)}
                    y1={toY(info.c1b1.y)}
                    x2={toX(vecV.x)}
                    y2={toY(vecV.y)}
                    stroke="var(--chart-2, #b85000)"
                    opacity="0.9"
                  />
                  <line
                    x1={cx}
                    y1={cy}
                    x2={toX(info.c2b2.x)}
                    y2={toY(info.c2b2.y)}
                    stroke="var(--chart-2, #b85000)"
                    opacity="0.65"
                  />
                  <line
                    x1={toX(info.c2b2.x)}
                    y1={toY(info.c2b2.y)}
                    x2={toX(vecV.x)}
                    y2={toY(vecV.y)}
                    stroke="var(--chart-1, #006ba4)"
                    opacity="0.7"
                  />
                  <circle cx={toX(info.c1b1.x)} cy={toY(info.c1b1.y)} r="2.8" fill="var(--chart-1, #006ba4)" />
                  <circle cx={toX(info.c2b2.x)} cy={toY(info.c2b2.y)} r="2.8" fill="var(--chart-2, #b85000)" />
                </g>
              )}

              {/* Vetores da base B */}
              {Math.hypot(b1.x, b1.y) > 0.05 && (
                <line
                  x1={cx}
                  y1={cy}
                  x2={toX(b1.x)}
                  y2={toY(b1.y)}
                  stroke="var(--chart-1, #006ba4)"
                  strokeWidth="2.7"
                  markerEnd={`url(#${uid}-arr-b1)`}
                />
              )}
              {Math.hypot(b2.x, b2.y) > 0.05 && (
                <line
                  x1={cx}
                  y1={cy}
                  x2={toX(b2.x)}
                  y2={toY(b2.y)}
                  stroke="var(--chart-2, #b85000)"
                  strokeWidth="2.6"
                  strokeDasharray="6 3"
                  markerEnd={`url(#${uid}-arr-b2)`}
                />
              )}

              {/* Vetor Tv quando showOperator ativo */}
              {showOperator && Math.hypot(info.tv.x, info.tv.y) > 0.05 && (
                <line
                  x1={cx}
                  y1={cy}
                  x2={toX(info.tv.x)}
                  y2={toY(info.tv.y)}
                  stroke="var(--chart-4, #9c3a70)"
                  strokeWidth="2.6"
                  strokeDasharray="5 2.5"
                  markerEnd={`url(#${uid}-arr-tv)`}
                />
              )}

              {/* Vetor geométrico v */}
              {Math.hypot(vecV.x, vecV.y) > 0.05 && (
                <line
                  x1={cx}
                  y1={cy}
                  x2={toX(vecV.x)}
                  y2={toY(vecV.y)}
                  stroke="var(--accent)"
                  strokeWidth="3.1"
                  markerEnd={`url(#${uid}-arr-v)`}
                />
              )}

              {/* Rótulos sobrepostos com halo paintOrder="stroke" */}
              {Math.hypot(b1.x, b1.y) > 0.08 && (
                <text
                  x={b1Lbl.x}
                  y={b1Lbl.y}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fontSize="12.5"
                  fontWeight="700"
                  fill="var(--chart-1, #006ba4)"
                  stroke="var(--paper)"
                  strokeWidth={3.8}
                  strokeLinejoin="round"
                  paintOrder="stroke"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  b₁
                </text>
              )}
              {Math.hypot(b2.x, b2.y) > 0.08 && (
                <text
                  x={b2Lbl.x}
                  y={b2Lbl.y}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fontSize="12.5"
                  fontWeight="700"
                  fill="var(--chart-2, #b85000)"
                  stroke="var(--paper)"
                  strokeWidth={3.8}
                  strokeLinejoin="round"
                  paintOrder="stroke"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  b₂
                </text>
              )}
              {Math.hypot(vecV.x, vecV.y) > 0.08 && (
                <text
                  x={vLbl.x}
                  y={vLbl.y}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fontSize="12.5"
                  fontWeight="700"
                  fill="var(--accent)"
                  stroke="var(--paper)"
                  strokeWidth={4}
                  strokeLinejoin="round"
                  paintOrder="stroke"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  v
                </text>
              )}
              {showOperator && Math.hypot(info.tv.x, info.tv.y) > 0.08 && (
                <text
                  x={adjTvLbl.x}
                  y={adjTvLbl.y}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fontSize="12"
                  fontWeight="700"
                  fill="var(--chart-4, #9c3a70)"
                  stroke="var(--paper)"
                  strokeWidth={4}
                  strokeLinejoin="round"
                  paintOrder="stroke"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  Tv
                </text>
              )}

              <circle cx={cx} cy={cy} r="3.2" fill="var(--ink)" />
            </g>

            {/* Marcas numéricas */}
            {[-3, -2, -1, 1, 2, 3].map((t) => (
              <g
                key={`tk-${t}`}
                fontSize="9.5"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                <text x={toX(t)} y={size - 10} textAnchor="middle">
                  {t < 0 ? `−${Math.abs(t)}` : t}
                </text>
                <text x={14} y={toY(t) + 3.5} textAnchor="middle">
                  {t < 0 ? `−${Math.abs(t)}` : t}
                </text>
              </g>
            ))}
            <text x={size - pad + 5} y={cy + 3.5} fontSize="10.5" fontWeight="600" fill="var(--muted)" fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)">
              e₁
            </text>
            <text x={cx} y={17} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--muted)" fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)">
              e₂
            </text>
          </svg>

          {/* Legenda com swatches SVG com flexShrink: 0 e minWidth explícita */}
          <div className="cbl-legend">
            <span className="cbl-legend-item">
              <svg className="cbl-swatch-svg" width="20" height="8" viewBox="0 0 20 8" style={{ flexShrink: 0, minWidth: 20 }} aria-hidden="true">
                <line x1="0" y1="4" x2="20" y2="4" stroke="var(--chart-1, #006ba4)" strokeWidth="2.8" />
              </svg>
              <span>Base b₁</span>
            </span>
            <span className="cbl-legend-item">
              <svg className="cbl-swatch-svg" width="20" height="8" viewBox="0 0 20 8" style={{ flexShrink: 0, minWidth: 20 }} aria-hidden="true">
                <line x1="0" y1="4" x2="20" y2="4" stroke="var(--chart-2, #b85000)" strokeWidth="2.6" strokeDasharray="5 2.5" />
              </svg>
              <span>Base b₂</span>
            </span>
            <span className="cbl-legend-item">
              <svg className="cbl-swatch-svg" width="20" height="8" viewBox="0 0 20 8" style={{ flexShrink: 0, minWidth: 20 }} aria-hidden="true">
                <line x1="0" y1="4" x2="20" y2="4" stroke="var(--accent)" strokeWidth="3" />
              </svg>
              <span>Vetor v</span>
            </span>
            {showOperator && (
              <span className="cbl-legend-item">
                <svg className="cbl-swatch-svg" width="20" height="8" viewBox="0 0 20 8" style={{ flexShrink: 0, minWidth: 20 }} aria-hidden="true">
                  <line x1="0" y1="4" x2="20" y2="4" stroke="var(--chart-4, #9c3a70)" strokeWidth="2.6" strokeDasharray="4 2" />
                </svg>
                <span>Imagem Tv</span>
              </span>
            )}
          </div>
        </div>

        {/* Coluna de controles */}
        <div className="cbl-controls">
          {!info.isValidBasis && (
            <div className="cbl-card cbl-card--warn" role="alert">
              <span className="cbl-title" style={{ color: 'var(--warn)' }}>
                Vetores colineares (det(P) ≈ 0)
              </span>
              <span className="cbl-sub" style={{ color: 'var(--ink)' }}>
                b₁ e b₂ são linearmente dependentes e não formam base de ℝ². Ajuste um dos vetores para que P seja invertível.
              </span>
            </div>
          )}

          <div className="cbl-card">
            <div className="cbl-head">
              <span className="cbl-title" style={{ color: 'var(--chart-1, #006ba4)' }}>
                Primeiro vetor da base: b₁
              </span>
              <span className="cbl-sub">1.ª coluna de P</span>
            </div>
            <div className="cbl-pair-grid">
              <div className="cbl-slider-row">
                <div className="cbl-control-top">
                  <label className="cbl-label" htmlFor={`${uid}-b1x`}>b₁,₁</label>
                  <span className="cbl-pill cbl-pill--c1">{formatPt(b1.x, 2)}</span>
                </div>
                <input
                  id={`${uid}-b1x`}
                  className="cbl-range"
                  type="range"
                  min={-2.5}
                  max={2.5}
                  step={0.05}
                  value={b1.x}
                  onChange={(e) => setB1((prev) => ({ ...prev, x: Number(e.target.value) }))}
                />
              </div>
              <div className="cbl-slider-row">
                <div className="cbl-control-top">
                  <label className="cbl-label" htmlFor={`${uid}-b1y`}>b₁,₂</label>
                  <span className="cbl-pill cbl-pill--c1">{formatPt(b1.y, 2)}</span>
                </div>
                <input
                  id={`${uid}-b1y`}
                  className="cbl-range"
                  type="range"
                  min={-2.5}
                  max={2.5}
                  step={0.05}
                  value={b1.y}
                  onChange={(e) => setB1((prev) => ({ ...prev, y: Number(e.target.value) }))}
                />
              </div>
            </div>
          </div>

          <div className="cbl-card">
            <div className="cbl-head">
              <span className="cbl-title" style={{ color: 'var(--chart-2, #b85000)' }}>
                Segundo vetor da base: b₂
              </span>
              <span className="cbl-sub">2.ª coluna de P</span>
            </div>
            <div className="cbl-pair-grid">
              <div className="cbl-slider-row">
                <div className="cbl-control-top">
                  <label className="cbl-label" htmlFor={`${uid}-b2x`}>b₂,₁</label>
                  <span className="cbl-pill cbl-pill--c2">{formatPt(b2.x, 2)}</span>
                </div>
                <input
                  id={`${uid}-b2x`}
                  className="cbl-range"
                  type="range"
                  min={-2.5}
                  max={2.5}
                  step={0.05}
                  value={b2.x}
                  onChange={(e) => setB2((prev) => ({ ...prev, x: Number(e.target.value) }))}
                />
              </div>
              <div className="cbl-slider-row">
                <div className="cbl-control-top">
                  <label className="cbl-label" htmlFor={`${uid}-b2y`}>b₂,₂</label>
                  <span className="cbl-pill cbl-pill--c2">{formatPt(b2.y, 2)}</span>
                </div>
                <input
                  id={`${uid}-b2y`}
                  className="cbl-range"
                  type="range"
                  min={-2.5}
                  max={2.5}
                  step={0.05}
                  value={b2.y}
                  onChange={(e) => setB2((prev) => ({ ...prev, y: Number(e.target.value) }))}
                />
              </div>
            </div>
          </div>

          <div className="cbl-card">
            <div className="cbl-head">
              <span className="cbl-title">Vetor geométrico v (mesmo ponto no plano)</span>
              <span className="cbl-sub">
                [v]<sub>ℰ</sub> → [v]<sub>ℬ</sub> = P⁻¹v
              </span>
            </div>
            <div className="cbl-pair-grid">
              <div className="cbl-slider-row">
                <div className="cbl-control-top">
                  <label className="cbl-label" htmlFor={`${uid}-vx`}>v₁ (em ℰ)</label>
                  <span className="cbl-pill">{formatPt(vecV.x, 2)}</span>
                </div>
                <input
                  id={`${uid}-vx`}
                  className="cbl-range"
                  type="range"
                  min={-3.0}
                  max={3.0}
                  step={0.1}
                  value={vecV.x}
                  onChange={(e) => setVecV((prev) => ({ ...prev, x: Number(e.target.value) }))}
                />
              </div>
              <div className="cbl-slider-row">
                <div className="cbl-control-top">
                  <label className="cbl-label" htmlFor={`${uid}-vy`}>v₂ (em ℰ)</label>
                  <span className="cbl-pill">{formatPt(vecV.y, 2)}</span>
                </div>
                <input
                  id={`${uid}-vy`}
                  className="cbl-range"
                  type="range"
                  min={-3.0}
                  max={3.0}
                  step={0.1}
                  value={vecV.y}
                  onChange={(e) => setVecV((prev) => ({ ...prev, y: Number(e.target.value) }))}
                />
              </div>
            </div>
            <div className="cbl-sub" style={{ paddingTop: '0.2rem' }}>
              {info.vInB ? (
                `v = (${formatPt(info.vInB.x, 2)})·b₁ + (${formatPt(info.vInB.y, 2)})·b₂`
              ) : (
                <>
                  Coordenadas [v]<sub>ℬ</sub> indefinidas (P singular)
                </>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Painel do operador semelhante [T]_B = P^{-1} A P */}
      {showOperator && (
        <div className="cbl-sim-box" aria-live="polite">
          <div className="cbl-head">
            <span className="cbl-title">
              Semelhança de operadores: [T]<sub>ℬ</sub> = P⁻¹ A P
            </span>
            <div className="cbl-presets" role="group" aria-label="Escolha do operador linear T">
              {OPERATOR_PRESETS.map((op) => (
                <button
                  key={op.id}
                  type="button"
                  className="cbl-btn"
                  data-active={operatorId === op.id}
                  aria-label={op.ariaLabel}
                  onClick={() => setOperatorId(op.id)}
                >
                  {op.label}
                </button>
              ))}
            </div>
          </div>

          <div className="cbl-sim-mats">
            <div className="cbl-mat-unit">
              <span>
                A = [T]<sub>ℰ</sub> =
              </span>
              <span className="cbl-mat2">
                <span>{formatPt(activeOp.matrix.a11, 2)}</span>
                <span>{formatPt(activeOp.matrix.a12, 2)}</span>
                <span>{formatPt(activeOp.matrix.a21, 2)}</span>
                <span>{formatPt(activeOp.matrix.a22, 2)}</span>
              </span>
            </div>

            <div className="cbl-mat-unit">
              <span>P = [b₁ b₂] =</span>
              <span className="cbl-mat2">
                <span style={{ color: 'var(--chart-1, #006ba4)', fontWeight: 600 }}>{formatPt(b1.x, 2)}</span>
                <span style={{ color: 'var(--chart-2, #b85000)', fontWeight: 600 }}>{formatPt(b2.x, 2)}</span>
                <span style={{ color: 'var(--chart-1, #006ba4)', fontWeight: 600 }}>{formatPt(b1.y, 2)}</span>
                <span style={{ color: 'var(--chart-2, #b85000)', fontWeight: 600 }}>{formatPt(b2.y, 2)}</span>
              </span>
            </div>

            <div className="cbl-mat-unit">
              <span style={{ color: 'var(--chart-4, #9c3a70)', fontWeight: 700 }}>
                [T]<sub>ℬ</sub> = P⁻¹AP =
              </span>
              {info.tInB ? (
                <span className="cbl-mat2">
                  <span style={{ color: 'var(--chart-4, #9c3a70)', fontWeight: 700 }}>{formatPt(info.tInB.a11, 2)}</span>
                  <span style={{ color: 'var(--chart-4, #9c3a70)', fontWeight: 700 }}>{formatPt(info.tInB.a12, 2)}</span>
                  <span style={{ color: 'var(--chart-4, #9c3a70)', fontWeight: 700 }}>{formatPt(info.tInB.a21, 2)}</span>
                  <span style={{ color: 'var(--chart-4, #9c3a70)', fontWeight: 700 }}>{formatPt(info.tInB.a22, 2)}</span>
                </span>
              ) : (
                <span style={{ color: 'var(--warn)', fontWeight: 700 }}>Indefinida</span>
              )}
            </div>
          </div>

          <div className="cbl-inv-row">
            <span>
              tr(A) = <strong>{formatPt(info.traceA, 3)}</strong>
              {info.traceTB !== null && (
                <>
                  {'  =  tr([T]'}
                  <sub>ℬ</sub>
                  {`) = ${formatPt(info.traceTB, 3)}`}
                </>
              )}
            </span>
            <span>·</span>
            <span>
              det(A) = <strong>{formatPt(info.detA, 3)}</strong>
              {info.detTB !== null && (
                <>
                  {'  =  det([T]'}
                  <sub>ℬ</sub>
                  {`) = ${formatPt(info.detTB, 3)}`}
                </>
              )}
            </span>
            {info.tInB && <span className="cbl-inv-badge">Invariantes preservados ✓</span>}
          </div>
        </div>
      )}

      {/* Faixa de métricas ao vivo */}
      <div className="cbl-metrics" aria-live="polite">
        <div className="cbl-metric">
          <div className="cbl-metric-label">
            Coordenadas em ℰ: [v]<sub>ℰ</sub>
          </div>
          <div className="cbl-metric-value">
            ({formatPt(vecV.x, 2)}; {formatPt(vecV.y, 2)})ᵀ
          </div>
          <div className="cbl-metric-sub">Base canônica (e₁, e₂)</div>
        </div>

        <div className="cbl-metric">
          <div className="cbl-metric-label">
            Coordenadas em ℬ: [v]<sub>ℬ</sub>
          </div>
          <div className={`cbl-metric-value ${!info.isValidBasis ? 'cbl-metric-value--warn' : 'cbl-metric-value--ok'}`}>
            {info.vInB ? `(${formatPt(info.vInB.x, 2)}; ${formatPt(info.vInB.y, 2)})ᵀ` : 'Indefinido'}
          </div>
          <div className="cbl-metric-sub">
            [v]<sub>ℬ</sub> = P⁻¹v
          </div>
        </div>

        <div className="cbl-metric">
          <div className="cbl-metric-label">Determinante det(P)</div>
          <div className={`cbl-metric-value ${!info.isValidBasis ? 'cbl-metric-value--warn' : ''}`}>
            {formatPt(info.detP, 2)}
          </div>
          <div className="cbl-metric-sub">
            {!info.isValidBasis ? 'Base colapsada' : info.detP > 0 ? 'Orientação positiva' : 'Orientação invertida'}
          </div>
        </div>

        <div className="cbl-metric">
          <div className="cbl-metric-label">Condição κ₂(P)</div>
          <div
            className={`cbl-metric-value ${
              info.condP === null || info.condP > 10 ? 'cbl-metric-value--warn' : 'cbl-metric-value--ok'
            }`}
          >
            {info.condP === null ? '∞' : formatPt(info.condP, 2)}
          </div>
          <div className="cbl-metric-sub">
            {info.condP !== null && info.condP < 1.05
              ? 'Base ortogonal ideal'
              : info.condP !== null && info.condP > 10
                ? 'Base mal condicionada'
                : 'Sensibilidade da troca'}
          </div>
        </div>
      </div>
    </div>
  );
}

export const changeOfBasisLabWidget: WidgetDefinition<ChangeOfBasisProps> = {
  id: 'change-of-basis-lab',
  bookSlug: 'algebra-linear',
  kind: 'interactive_lab',
  title: 'Mudança de base, coordenadas [v]_B = P⁻¹v e semelhança [T]_B = P⁻¹AP',
  propsSchema: changeOfBasisPropsSchema,
  defaultProps: CHANGE_OF_BASIS_DEFAULT_PROPS,
  Component: ChangeOfBasisLabComponent,
};

export default changeOfBasisLabWidget;
