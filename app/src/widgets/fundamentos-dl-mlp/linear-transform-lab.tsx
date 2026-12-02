import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const linearTransformPropsSchema = z
  .object({
    a11: z.number().min(-3).max(3).default(1.6),
    a12: z.number().min(-3).max(3).default(0.8),
    a21: z.number().min(-3).max(3).default(0.4),
    a22: z.number().min(-3).max(3).default(1.2),
    x1: z.number().min(-2).max(2).default(1.0),
    x2: z.number().min(-2).max(2).default(0.8),
  })
  .strict();

export type LinearTransformProps = z.infer<typeof linearTransformPropsSchema>;

export const LINEAR_TRANSFORM_DEFAULT_PROPS: LinearTransformProps = {
  a11: 1.6,
  a12: 0.8,
  a21: 0.4,
  a22: 1.2,
  x1: 1.0,
  x2: 0.8,
};

interface Matrix2x2 {
  a11: number;
  a12: number;
  a21: number;
  a22: number;
}

interface Vec2 {
  x: number;
  y: number;
}

export interface LinearTransformAnalysis {
  a1: Vec2;
  a2: Vec2;
  ax: Vec2;
  x1a1: Vec2;
  x2a2: Vec2;
  det: number;
  absDet: number;
  rank: 0 | 1 | 2;
  nullity: 0 | 1 | 2;
  orientation: 'Preservada' | 'Invertida' | 'Colapsada';
  normX: number;
  normAx: number;
  imageDir: Vec2 | null;
  nullDir: Vec2 | null;
}

const RANK_ZERO_EPS = 1e-3;
const SINGULAR_DET_EPS = 0.04;

const PRESETS: { id: string; label: string; ariaLabel: string; matrix: Matrix2x2 }[] = [
  {
    id: 'default',
    label: 'Padrão',
    ariaLabel: 'Transformação padrão invertível com determinante positivo',
    matrix: { a11: 1.6, a12: 0.8, a21: 0.4, a22: 1.2 },
  },
  {
    id: 'shear',
    label: 'Cisalhamento',
    ariaLabel: 'Transformação de cisalhamento horizontal que preserva área',
    matrix: { a11: 1.0, a12: 1.2, a21: 0.0, a22: 1.0 },
  },
  {
    id: 'rotation90',
    label: 'Rotação 90°',
    ariaLabel: 'Rotação ortogonal de 90 graus no sentido anti-horário',
    matrix: { a11: 0.0, a12: -1.0, a21: 1.0, a22: 0.0 },
  },
  {
    id: 'projection',
    label: 'Projeção (posto 1)',
    ariaLabel: 'Transformação singular de posto 1 com espaço-nulo não trivial',
    matrix: { a11: 1.6, a12: 0.8, a21: 0.8, a22: 0.4 },
  },
  {
    id: 'reflection',
    label: 'Reflexão (det < 0)',
    ariaLabel: 'Transformação com reflexão e determinante negativo',
    matrix: { a11: 1.2, a12: 0.6, a21: 0.6, a22: -1.2 },
  },
];

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function isNearMatrix(a: Matrix2x2, b: Matrix2x2): boolean {
  return (
    Math.abs(a.a11 - b.a11) < 0.02 &&
    Math.abs(a.a12 - b.a12) < 0.02 &&
    Math.abs(a.a21 - b.a21) < 0.02 &&
    Math.abs(a.a22 - b.a22) < 0.02
  );
}

/**
 * Analisa A ∈ R^{2x2} e o vetor x ∈ R^2:
 *   Ax = x1*a1 + x2*a2, det(A), posto, nulidade e direções de Im(A) e ker(A) no regime singular.
 */
export function analyzeLinearTransform(m: Matrix2x2, x: Vec2): LinearTransformAnalysis {
  const a1: Vec2 = { x: m.a11, y: m.a21 };
  const a2: Vec2 = { x: m.a12, y: m.a22 };
  const x1a1: Vec2 = { x: x.x * a1.x, y: x.x * a1.y };
  const x2a2: Vec2 = { x: x.y * a2.x, y: x.y * a2.y };
  const ax: Vec2 = { x: x1a1.x + x2a2.x, y: x1a1.y + x2a2.y };

  const det = m.a11 * m.a22 - m.a12 * m.a21;
  const absDet = Math.abs(det);
  const frob = Math.hypot(m.a11, m.a12, m.a21, m.a22);

  let rank: 0 | 1 | 2;
  if (frob < RANK_ZERO_EPS) {
    rank = 0;
  } else if (absDet < SINGULAR_DET_EPS) {
    rank = 1;
  } else {
    rank = 2;
  }

  const nullity = (2 - rank) as 0 | 1 | 2;
  const orientation: 'Preservada' | 'Invertida' | 'Colapsada' =
    rank < 2 ? 'Colapsada' : det > 0 ? 'Preservada' : 'Invertida';

  let imageDir: Vec2 | null = null;
  let nullDir: Vec2 | null = null;

  if (rank === 1) {
    // Direção da imagem Im(A): coluna de maior norma
    const n1 = Math.hypot(a1.x, a1.y);
    const n2 = Math.hypot(a2.x, a2.y);
    const col = n1 >= n2 ? a1 : a2;
    const cn = Math.max(n1, n2);
    if (cn > 1e-9) {
      imageDir = { x: col.x / cn, y: col.y / cn };
    }

    // Direção do núcleo ker(A): vetor ortogonal à linha de maior norma
    const r1Norm = Math.hypot(m.a11, m.a12);
    const r2Norm = Math.hypot(m.a21, m.a22);
    const rx = r1Norm >= r2Norm ? m.a11 : m.a21;
    const ry = r1Norm >= r2Norm ? m.a12 : m.a22;
    const rn = Math.max(r1Norm, r2Norm);
    if (rn > 1e-9) {
      nullDir = { x: -ry / rn, y: rx / rn };
    }
  }

  return {
    a1,
    a2,
    ax,
    x1a1,
    x2a2,
    det,
    absDet,
    rank,
    nullity,
    orientation,
    normX: Math.hypot(x.x, x.y),
    normAx: Math.hypot(ax.x, ax.y),
    imageDir,
    nullDir,
  };
}

/**
 * Recorta uma reta t -> t * dir dentro do quadrado [-extent, extent]^2.
 */
function lineAcrossBox(dir: Vec2, extent: number): { p1: Vec2; p2: Vec2 } {
  const tx = Math.abs(dir.x) > 1e-9 ? extent / Math.abs(dir.x) : Infinity;
  const ty = Math.abs(dir.y) > 1e-9 ? extent / Math.abs(dir.y) : Infinity;
  const t = Math.min(tx, ty);
  return {
    p1: { x: -t * dir.x, y: -t * dir.y },
    p2: { x: t * dir.x, y: t * dir.y },
  };
}

function LinearTransformLabComponent(props: LinearTransformProps) {
  const uid = useId();
  const [matrix, setMatrix] = useState<Matrix2x2>({
    a11: props.a11,
    a12: props.a12,
    a21: props.a21,
    a22: props.a22,
  });
  const [vecX, setVecX] = useState<Vec2>({ x: props.x1, y: props.x2 });
  const [showOriginalGrid, setShowOriginalGrid] = useState<boolean>(true);

  useEffect(() => {
    setMatrix({
      a11: props.a11,
      a12: props.a12,
      a21: props.a21,
      a22: props.a22,
    });
    setVecX({ x: props.x1, y: props.x2 });
  }, [props.a11, props.a12, props.a21, props.a22, props.x1, props.x2]);

  const info = useMemo(() => analyzeLinearTransform(matrix, vecX), [matrix, vecX]);

  // Geometria SVG quadrada em [-3, 3]^2
  const size = 420;
  const pad = 28;
  const extent = 3.0;
  const cx = size / 2;
  const cy = size / 2;
  const scale = (size / 2 - pad) / extent;

  const toX = (x: number) => cx + x * scale;
  const toY = (y: number) => cy - y * scale;

  // Linhas da grade deformada A Z^2
  const warpedGridLines = useMemo(() => {
    if (info.rank === 0) return { family1: [], family2: [] };
    const family1: { x1: number; y1: number; x2: number; y2: number; isAxis: boolean }[] = [];
    const family2: { x1: number; y1: number; x2: number; y2: number; isAxis: boolean }[] = [];
    const span = 8;

    for (let k = -6; k <= 6; k += 1) {
      // Retas paralelas a a1 (y = k fixo, x varia em [-span, span])
      const p1x = matrix.a11 * -span + matrix.a12 * k;
      const p1y = matrix.a21 * -span + matrix.a22 * k;
      const p2x = matrix.a11 * span + matrix.a12 * k;
      const p2y = matrix.a21 * span + matrix.a22 * k;
      family1.push({ x1: p1x, y1: p1y, x2: p2x, y2: p2y, isAxis: k === 0 });

      // Retas paralelas a a2 (x = k fixo, y varia em [-span, span])
      const q1x = matrix.a11 * k + matrix.a12 * -span;
      const q1y = matrix.a21 * k + matrix.a22 * -span;
      const q2x = matrix.a11 * k + matrix.a12 * span;
      const q2y = matrix.a21 * k + matrix.a22 * span;
      family2.push({ x1: q1x, y1: q1y, x2: q2x, y2: q2y, isAxis: k === 0 });
    }
    return { family1, family2 };
  }, [matrix, info.rank]);

  // Polígono do paralelogramo gerado por a1 e a2
  const parallelogramPoints = useMemo(() => {
    const p0 = `${toX(0).toFixed(1)},${toY(0).toFixed(1)}`;
    const p1 = `${toX(info.a1.x).toFixed(1)},${toY(info.a1.y).toFixed(1)}`;
    const p12 = `${toX(info.a1.x + info.a2.x).toFixed(1)},${toY(info.a1.y + info.a2.y).toFixed(1)}`;
    const p2 = `${toX(info.a2.x).toFixed(1)},${toY(info.a2.y).toFixed(1)}`;
    return `${p0} ${p1} ${p12} ${p2}`;
  }, [info.a1, info.a2]);

  const paraCentroid = {
    x: toX(0.5 * (info.a1.x + info.a2.x)),
    y: toY(0.5 * (info.a1.y + info.a2.y)),
  };

  // Posição segura de rótulos de vetores com pequeno deslocamento na direção da seta
  const placeTipLabel = (v: Vec2, extraPx = 14) => {
    const sx = toX(v.x);
    const sy = toY(v.y);
    const len = Math.hypot(v.x, v.y);
    const ux = len > 1e-5 ? v.x / len : 1;
    const uy = len > 1e-5 ? v.y / len : 0;
    return {
      x: clamp(sx + ux * extraPx, pad + 16, size - pad - 16),
      y: clamp(sy - uy * extraPx, pad + 14, size - pad - 12),
    };
  };

  const a1Label = placeTipLabel(info.a1, 15);
  const a2Label = placeTipLabel(info.a2, 15);
  const xLabel = placeTipLabel(vecX, 14);
  const axLabel = placeTipLabel(info.ax, 17);

  const detLabel = {
    x: clamp(paraCentroid.x, pad + 38, size - pad - 38),
    y: clamp(paraCentroid.y, pad + 18, size - pad - 14),
  };

  // Evita sobreposição quando rótulos ficam muito próximos entre si ou do centroide |det|
  const distSq = (p: Vec2, q: Vec2) => (p.x - q.x) * (p.x - q.x) + (p.y - q.y) * (p.y - q.y);
  const adjustedXLabel = { ...xLabel };
  if (
    info.rank === 2 &&
    info.absDet >= 0.35 &&
    Math.abs(adjustedXLabel.x - detLabel.x) < 42 &&
    Math.abs(adjustedXLabel.y - detLabel.y) < 16
  ) {
    const dirY = adjustedXLabel.y <= detLabel.y ? -1 : 1;
    adjustedXLabel.y = clamp(detLabel.y + dirY * 16, pad + 14, size - pad - 12);
  }
  const adjustedAxLabel = { ...axLabel };
  if (distSq(adjustedAxLabel, a1Label) < 26 * 26 || distSq(adjustedAxLabel, a2Label) < 26 * 26) {
    adjustedAxLabel.y = clamp(adjustedAxLabel.y - 18, pad + 14, size - pad - 12);
  }

  const imageLine = info.imageDir ? lineAcrossBox(info.imageDir, extent) : null;
  const nullLine = info.nullDir ? lineAcrossBox(info.nullDir, extent) : null;

  const handleReset = () => {
    setMatrix({
      a11: props.a11,
      a12: props.a12,
      a21: props.a21,
      a22: props.a22,
    });
    setVecX({ x: props.x1, y: props.x2 });
    setShowOriginalGrid(true);
  };

  const detStatusClass =
    info.rank < 2
      ? 'ltl-metric-value--warn'
      : info.det < 0
        ? 'ltl-metric-value--c2'
        : 'ltl-metric-value--ok';

  return (
    <div
      className="ltl-root"
      role="region"
      aria-label="Laboratório interativo de transformações lineares em 2D, determinante, posto e espaço-nulo"
    >
      <style>{`
        .ltl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .ltl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .ltl-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
        }
        .ltl-header-actions {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .ltl-btn {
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
        .ltl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .ltl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .ltl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .ltl-btn:focus-visible,
        .ltl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .ltl-workspace {
          display: grid;
          grid-template-columns: minmax(0, 1.15fr) minmax(250px, 0.85fr);
          gap: 0.9rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
          align-items: start;
        }
        .ltl-canvas-card {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.65rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .ltl-panel-head {
          display: flex;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.5rem;
          flex-wrap: wrap;
        }
        .ltl-panel-title {
          font-size: 0.83rem;
          font-weight: 700;
          color: var(--ink);
        }
        .ltl-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .ltl-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .ltl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.85rem;
          font-size: 0.73rem;
          color: var(--muted);
          padding-top: 0.1rem;
        }
        .ltl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .ltl-swatch {
          width: 18px;
          height: 0;
          border-top: 2.5px solid var(--chart-1, #006ba4);
          display: inline-block;
        }
        .ltl-swatch--a2 {
          border-top-color: var(--chart-2, #b85000);
          border-top-style: dashed;
        }
        .ltl-swatch--x {
          border-top-color: var(--muted);
          border-top-style: dashed;
        }
        .ltl-swatch--ax {
          border-top-color: var(--accent);
          border-top-width: 3px;
        }
        .ltl-swatch--ker {
          border-top-color: var(--warn);
          border-top-style: dashed;
        }
        .ltl-controls-col {
          display: flex;
          flex-direction: column;
          gap: 0.65rem;
          min-width: 0;
        }
        .ltl-group {
          padding: 0.65rem 0.75rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
        }
        .ltl-group-title {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 0.4rem;
          font-size: 0.77rem;
          font-weight: 700;
          color: var(--ink);
        }
        .ltl-dot {
          width: 9px;
          height: 9px;
          border-radius: 999px;
          display: inline-block;
          margin-right: 0.35rem;
          vertical-align: middle;
        }
        .ltl-dot--c1 { background: var(--chart-1, #006ba4); }
        .ltl-dot--c2 { background: var(--chart-2, #b85000); }
        .ltl-dot--acc { background: var(--accent); }
        .ltl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.1rem;
        }
        .ltl-label {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--ink);
        }
        .ltl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.75rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.05rem 0.38rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .ltl-pill--c1 {
          color: var(--chart-1, #006ba4);
        }
        .ltl-pill--c2 {
          color: var(--chart-2, #b85000);
        }
        .ltl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 22px;
          display: block;
        }
        .ltl-eq-card {
          padding: 0.55rem 0.7rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.75rem;
          color: var(--ink);
          display: flex;
          flex-direction: column;
          gap: 0.32rem;
          overflow-x: auto;
        }
        .ltl-eq-row {
          display: flex;
          align-items: center;
          gap: 0.35rem;
          flex-wrap: wrap;
        }
        .ltl-mat {
          display: inline-grid;
          grid-template-columns: repeat(2, minmax(2.5rem, auto));
          gap: 0.15rem 0.45rem;
          padding: 0.14rem 0.35rem;
          border-left: 1.8px solid var(--border-strong);
          border-right: 1.8px solid var(--border-strong);
          border-radius: 3px;
          text-align: right;
        }
        .ltl-vec {
          display: inline-grid;
          grid-template-columns: minmax(2.5rem, auto);
          gap: 0.15rem;
          padding: 0.14rem 0.32rem;
          border-left: 1.8px solid var(--border-strong);
          border-right: 1.8px solid var(--border-strong);
          border-radius: 3px;
          text-align: right;
        }
        .ltl-c1 { color: var(--chart-1, #006ba4); font-weight: 600; }
        .ltl-c2 { color: var(--chart-2, #b85000); font-weight: 600; }
        .ltl-acc { color: var(--accent); font-weight: 700; }
        .ltl-metrics {
          display: grid;
          grid-template-columns: repeat(5, minmax(0, 1fr));
          padding-top: 0.7rem;
          gap: 0.5rem 0;
        }
        .ltl-metric {
          padding: 0 0.65rem;
          min-width: 0;
        }
        .ltl-metric:first-child { padding-left: 0; }
        .ltl-metric:last-child { padding-right: 0; }
        .ltl-metric + .ltl-metric { border-left: 1px solid var(--line); }
        .ltl-metric-label {
          font-size: 0.72rem;
          font-weight: 500;
          color: var(--muted);
          margin-bottom: 0.12rem;
          line-height: 1.25;
        }
        .ltl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
          word-break: break-word;
        }
        .ltl-metric-value--ok { color: var(--ok); }
        .ltl-metric-value--warn { color: var(--warn); }
        .ltl-metric-value--c2 { color: var(--chart-2, #b85000); }
        .ltl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        @media (max-width: 760px) {
          .ltl-workspace {
            grid-template-columns: 1fr;
          }
          .ltl-metrics {
            grid-template-columns: repeat(3, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .ltl-metric:nth-child(4) {
            padding-left: 0;
            border-left: none;
          }
        }
        @media (max-width: 480px) {
          .ltl-btn {
            min-height: 44px;
            padding: 0.4rem 0.68rem;
          }
          .ltl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .ltl-metric:nth-child(3),
          .ltl-metric:nth-child(5) {
            padding-left: 0;
            border-left: none;
          }
          .ltl-metric:nth-child(4) {
            padding-left: 0.65rem;
            border-left: 1px solid var(--line);
          }
        }
      `}</style>

      {/* Cabeçalho com presets e ações */}
      <div className="ltl-header">
        <div className="ltl-presets" role="group" aria-label="Transformações lineares pré-definidas">
          {PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="ltl-btn"
              data-active={isNearMatrix(matrix, preset.matrix)}
              aria-label={preset.ariaLabel}
              onClick={() => setMatrix({ ...preset.matrix })}
            >
              {preset.label}
            </button>
          ))}
        </div>
        <div className="ltl-header-actions">
          <button
            type="button"
            className="ltl-btn"
            data-active={showOriginalGrid}
            aria-pressed={showOriginalGrid}
            aria-label="Alternar exibição da grade original"
            onClick={() => setShowOriginalGrid((v) => !v)}
          >
            Grade ℤ²
          </button>
          <button type="button" className="ltl-btn ltl-btn--reset" onClick={handleReset}>
            Resetar
          </button>
        </div>
      </div>

      {/* Área principal: gráfico 2D + controles */}
      <div className="ltl-workspace">
        <div className="ltl-canvas-card">
          <div className="ltl-panel-head">
            <span className="ltl-panel-title">Plano ℝ² sob A — grade, colunas e combinação linear</span>
            <span className="ltl-panel-sub">[-3; 3] × [-3; 3]</span>
          </div>

          <svg
            className="ltl-svg"
            viewBox={`0 0 ${size} ${size}`}
            role="img"
            aria-label={`Transformação linear com colunas a1 igual a (${formatPt(info.a1.x)}, ${formatPt(info.a1.y)}) e a2 igual a (${formatPt(info.a2.x)}, ${formatPt(info.a2.y)}), determinante ${formatPt(info.det)}, posto ${info.rank} e imagem Ax igual a (${formatPt(info.ax.x)}, ${formatPt(info.ax.y)})`}
          >
            <defs>
              <clipPath id={`${uid}-clip`}>
                <rect x={pad} y={pad} width={size - 2 * pad} height={size - 2 * pad} rx="4" />
              </clipPath>
              <marker
                id={`${uid}-arr-c1`}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--chart-1, #006ba4)" />
              </marker>
              <marker
                id={`${uid}-arr-c2`}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--chart-2, #b85000)" />
              </marker>
              <marker
                id={`${uid}-arr-x`}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="5.5"
                markerHeight="5.5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--muted)" />
              </marker>
              <marker
                id={`${uid}-arr-ax`}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6.2"
                markerHeight="6.2"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--accent)" />
              </marker>
            </defs>

            {/* Moldura do plano */}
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
              {/* Grade original Z^2 */}
              {showOriginalGrid &&
                [-3, -2, -1, 1, 2, 3].map((tick) => (
                  <g key={`orig-${tick}`} stroke="var(--line)" strokeWidth="1">
                    <line x1={toX(tick)} y1={pad} x2={toX(tick)} y2={size - pad} />
                    <line x1={pad} y1={toY(tick)} x2={size - pad} y2={toY(tick)} />
                  </g>
                ))}

              {/* Grade deformada A Z^2 */}
              {info.rank === 2 && (
                <g>
                  {warpedGridLines.family1.map((seg, idx) => (
                    <line
                      key={`f1-${idx}`}
                      x1={toX(seg.x1)}
                      y1={toY(seg.y1)}
                      x2={toX(seg.x2)}
                      y2={toY(seg.y2)}
                      stroke="var(--chart-1, #006ba4)"
                      strokeWidth={seg.isAxis ? '1.35' : '0.9'}
                      opacity={seg.isAxis ? '0.45' : '0.22'}
                    />
                  ))}
                  {warpedGridLines.family2.map((seg, idx) => (
                    <line
                      key={`f2-${idx}`}
                      x1={toX(seg.x1)}
                      y1={toY(seg.y1)}
                      x2={toX(seg.x2)}
                      y2={toY(seg.y2)}
                      stroke="var(--chart-2, #b85000)"
                      strokeWidth={seg.isAxis ? '1.35' : '0.9'}
                      opacity={seg.isAxis ? '0.45' : '0.22'}
                    />
                  ))}
                </g>
              )}

              {/* Eixos coordenados fixos */}
              <line x1={pad} y1={cy} x2={size - pad} y2={cy} stroke="var(--border-strong)" strokeWidth="1.2" />
              <line x1={cx} y1={pad} x2={cx} y2={size - pad} stroke="var(--border-strong)" strokeWidth="1.2" />

              {/* Paralelogramo gerado pelas colunas a1 e a2 */}
              {info.rank === 2 && (
                <polygon
                  points={parallelogramPoints}
                  fill={info.det >= 0 ? 'var(--accent-soft)' : 'var(--warn)'}
                  fillOpacity={info.det >= 0 ? '0.72' : '0.18'}
                  stroke={info.det >= 0 ? 'var(--accent)' : 'var(--warn)'}
                  strokeWidth="1.4"
                  strokeDasharray={info.det >= 0 ? undefined : '4 3'}
                />
              )}

              {/* Regime singular (posto 1): destaca Im(A) e ker(A) */}
              {info.rank === 1 && imageLine && (
                <line
                  x1={toX(imageLine.p1.x)}
                  y1={toY(imageLine.p1.y)}
                  x2={toX(imageLine.p2.x)}
                  y2={toY(imageLine.p2.y)}
                  stroke="var(--accent)"
                  strokeWidth="2.4"
                  opacity="0.55"
                />
              )}
              {info.rank === 1 && nullLine && (
                <line
                  x1={toX(nullLine.p1.x)}
                  y1={toY(nullLine.p1.y)}
                  x2={toX(nullLine.p2.x)}
                  y2={toY(nullLine.p2.y)}
                  stroke="var(--warn)"
                  strokeWidth="2"
                  strokeDasharray="6 4"
                  opacity="0.88"
                />
              )}

              {/* Decomposição em paralelogramo pontilhado: Ax = x1*a1 + x2*a2 */}
              {(Math.abs(vecX.x) > 0.02 || Math.abs(vecX.y) > 0.02) && info.rank > 0 && (
                <g strokeWidth="1.35" strokeDasharray="2.5 3">
                  <line
                    x1={toX(0)}
                    y1={toY(0)}
                    x2={toX(info.x1a1.x)}
                    y2={toY(info.x1a1.y)}
                    stroke="var(--chart-1, #006ba4)"
                    opacity="0.7"
                  />
                  <line
                    x1={toX(info.x1a1.x)}
                    y1={toY(info.x1a1.y)}
                    x2={toX(info.ax.x)}
                    y2={toY(info.ax.y)}
                    stroke="var(--chart-2, #b85000)"
                    opacity="0.85"
                  />
                  <line
                    x1={toX(0)}
                    y1={toY(0)}
                    x2={toX(info.x2a2.x)}
                    y2={toY(info.x2a2.y)}
                    stroke="var(--chart-2, #b85000)"
                    opacity="0.6"
                  />
                  <line
                    x1={toX(info.x2a2.x)}
                    y1={toY(info.x2a2.y)}
                    x2={toX(info.ax.x)}
                    y2={toY(info.ax.y)}
                    stroke="var(--chart-1, #006ba4)"
                    opacity="0.7"
                  />
                  <circle cx={toX(info.x1a1.x)} cy={toY(info.x1a1.y)} r="2.6" fill="var(--chart-1, #006ba4)" />
                  <circle cx={toX(info.x2a2.x)} cy={toY(info.x2a2.y)} r="2.6" fill="var(--chart-2, #b85000)" />
                </g>
              )}

              {/* Vetor original x (tracejado) */}
              {info.normX > 0.04 && (
                <line
                  x1={cx}
                  y1={cy}
                  x2={toX(vecX.x)}
                  y2={toY(vecX.y)}
                  stroke="var(--muted)"
                  strokeWidth="2"
                  strokeDasharray="5 3.5"
                  markerEnd={`url(#${uid}-arr-x)`}
                />
              )}

              {/* Vetor coluna a1 (sólido, azul) */}
              {Math.hypot(info.a1.x, info.a1.y) > 0.04 && (
                <line
                  x1={cx}
                  y1={cy}
                  x2={toX(info.a1.x)}
                  y2={toY(info.a1.y)}
                  stroke="var(--chart-1, #006ba4)"
                  strokeWidth="2.6"
                  markerEnd={`url(#${uid}-arr-c1)`}
                />
              )}

              {/* Vetor coluna a2 (tracejado, laranja) */}
              {Math.hypot(info.a2.x, info.a2.y) > 0.04 && (
                <line
                  x1={cx}
                  y1={cy}
                  x2={toX(info.a2.x)}
                  y2={toY(info.a2.y)}
                  stroke="var(--chart-2, #b85000)"
                  strokeWidth="2.5"
                  strokeDasharray="6 3"
                  markerEnd={`url(#${uid}-arr-c2)`}
                />
              )}

              {/* Vetor transformado Ax (espesso, --accent) */}
              {info.normAx > 0.04 ? (
                <line
                  x1={cx}
                  y1={cy}
                  x2={toX(info.ax.x)}
                  y2={toY(info.ax.y)}
                  stroke="var(--accent)"
                  strokeWidth="3.1"
                  markerEnd={`url(#${uid}-arr-ax)`}
                />
              ) : (
                <circle cx={cx} cy={cy} r="5.5" fill="none" stroke="var(--accent)" strokeWidth="2.2" />
              )}

              {/* Rótulo de área no centroide do paralelogramo */}
              {info.rank === 2 && info.absDet >= 0.35 && (
                <text
                  x={detLabel.x}
                  y={detLabel.y}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fontSize="10.5"
                  fontWeight="700"
                  fill={info.det >= 0 ? 'var(--accent)' : 'var(--warn)'}
                  stroke="var(--surface, #efede6)"
                  strokeWidth="4.5"
                  strokeLinejoin="round"
                  paintOrder="stroke"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  |det| = {formatPt(info.absDet, 2)}
                </text>
              )}

              {/* Rótulos de Im(A) e ker(A) no modo singular */}
              {info.rank === 1 && imageLine && (
                <g>
                  <rect
                    x={clamp(toX(imageLine.p2.x * 0.72) - 24, pad + 4, size - pad - 54)}
                    y={clamp(toY(imageLine.p2.y * 0.72) - 10, pad + 4, size - pad - 22)}
                    width="48"
                    height="18"
                    rx="4"
                    fill="var(--paper)"
                    stroke="var(--accent)"
                    strokeWidth="1"
                  />
                  <text
                    x={clamp(toX(imageLine.p2.x * 0.72), pad + 28, size - pad - 30)}
                    y={clamp(toY(imageLine.p2.y * 0.72) + 2.5, pad + 16.5, size - pad - 9.5)}
                    textAnchor="middle"
                    fontSize="10.5"
                    fontWeight="700"
                    fill="var(--accent)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    Im(A)
                  </text>
                </g>
              )}
              {info.rank === 1 && nullLine && (
                <g>
                  <rect
                    x={clamp(toX(nullLine.p2.x * 0.68) - 26, pad + 4, size - pad - 58)}
                    y={clamp(toY(nullLine.p2.y * 0.68) - 10, pad + 4, size - pad - 22)}
                    width="52"
                    height="18"
                    rx="4"
                    fill="var(--paper)"
                    stroke="var(--warn)"
                    strokeWidth="1"
                  />
                  <text
                    x={clamp(toX(nullLine.p2.x * 0.68), pad + 30, size - pad - 32)}
                    y={clamp(toY(nullLine.p2.y * 0.68) + 2.5, pad + 16.5, size - pad - 9.5)}
                    textAnchor="middle"
                    fontSize="10.5"
                    fontWeight="700"
                    fill="var(--warn)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    ker(A)
                  </text>
                </g>
              )}
              {info.rank === 0 && (
                <g>
                  <rect
                    x={pad + 8}
                    y={pad + 8}
                    width="184"
                    height="22"
                    rx="5"
                    fill="var(--paper)"
                    stroke="var(--warn)"
                    strokeWidth="1.2"
                  />
                  <text
                    x={pad + 16}
                    y={pad + 22.5}
                    fontSize="10.5"
                    fontWeight="700"
                    fill="var(--warn)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    Im(A) = {'{0}'} · ker(A) = ℝ²
                  </text>
                </g>
              )}

              {/* Rótulos dos vetores */}
              {Math.hypot(info.a1.x, info.a1.y) > 0.08 && (
                <text
                  x={a1Label.x}
                  y={a1Label.y}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fontSize="12.5"
                  fontWeight="700"
                  fill="var(--chart-1, #006ba4)"
                  stroke="var(--paper, #f8f7f3)"
                  strokeWidth="4"
                  strokeLinejoin="round"
                  paintOrder="stroke"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  a₁
                </text>
              )}
              {Math.hypot(info.a2.x, info.a2.y) > 0.08 && (
                <text
                  x={a2Label.x}
                  y={a2Label.y}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fontSize="12.5"
                  fontWeight="700"
                  fill="var(--chart-2, #b85000)"
                  stroke="var(--paper, #f8f7f3)"
                  strokeWidth="4"
                  strokeLinejoin="round"
                  paintOrder="stroke"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  a₂
                </text>
              )}
              {info.normX > 0.08 && (
                <text
                  x={adjustedXLabel.x}
                  y={adjustedXLabel.y}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fontSize="12"
                  fontWeight="700"
                  fill="var(--muted)"
                  stroke="var(--paper, #f8f7f3)"
                  strokeWidth="4"
                  strokeLinejoin="round"
                  paintOrder="stroke"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  x
                </text>
              )}
              {info.normAx > 0.08 && (
                <g>
                  <rect
                    x={adjustedAxLabel.x - 14}
                    y={adjustedAxLabel.y - 9}
                    width="28"
                    height="18"
                    rx="4"
                    fill="var(--paper)"
                    fillOpacity="0.9"
                    stroke="var(--accent)"
                    strokeWidth="1"
                  />
                  <text
                    x={adjustedAxLabel.x}
                    y={adjustedAxLabel.y + 1}
                    textAnchor="middle"
                    dominantBaseline="middle"
                    fontSize="11.5"
                    fontWeight="700"
                    fill="var(--accent)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    Ax
                  </text>
                </g>
              )}

              <circle cx={cx} cy={cy} r="3.2" fill="var(--ink)" />
            </g>

            {/* Rótulos dos eixos e marcas fora do recorte interno */}
            {[-2, -1, 1, 2].map((t) => (
              <g
                key={`tick-${t}`}
                fontSize="9.5"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                <text x={toX(t)} y={size - 10} textAnchor="middle">
                  {t}
                </text>
                <text x={14} y={toY(t) + 3.5} textAnchor="middle">
                  {t}
                </text>
              </g>
            ))}
            <text
              x={size - pad + 4}
              y={cy + 3.5}
              textAnchor="start"
              fontSize="10.5"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              e₁
            </text>
            <text
              x={cx}
              y={17}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              e₂
            </text>
          </svg>

          <div className="ltl-legend">
            <span className="ltl-legend-item">
              <span className="ltl-swatch" aria-hidden="true" />
              <span>Coluna a₁ = Ae₁</span>
            </span>
            <span className="ltl-legend-item">
              <span className="ltl-swatch ltl-swatch--a2" aria-hidden="true" />
              <span>Coluna a₂ = Ae₂</span>
            </span>
            <span className="ltl-legend-item">
              <span className="ltl-swatch ltl-swatch--x" aria-hidden="true" />
              <span>Vetor x</span>
            </span>
            <span className="ltl-legend-item">
              <span className="ltl-swatch ltl-swatch--ax" aria-hidden="true" />
              <span>Imagem Ax</span>
            </span>
            {info.rank === 1 && (
              <span className="ltl-legend-item">
                <span className="ltl-swatch ltl-swatch--ker" aria-hidden="true" />
                <span>Espaço-nulo ker(A)</span>
              </span>
            )}
          </div>
        </div>

        {/* Coluna de controles */}
        <div className="ltl-controls-col">
          {/* Coluna a1 */}
          <div className="ltl-group">
            <div className="ltl-group-title">
              <span>
                <span className="ltl-dot ltl-dot--c1" aria-hidden="true" />
                Coluna a₁ = (a₁₁; a₂₁)ᵀ
              </span>
              <span className="ltl-panel-sub">imagem de e₁</span>
            </div>
            {(
              [
                { key: 'a11', label: 'a₁₁ (comp. horizontal)' },
                { key: 'a21', label: 'a₂₁ (comp. vertical)' },
              ] as const
            ).map(({ key, label }) => (
              <div key={key}>
                <div className="ltl-control-top">
                  <label className="ltl-label" htmlFor={`${uid}-${key}`}>
                    {label}
                  </label>
                  <span className="ltl-pill ltl-pill--c1">{formatPt(matrix[key], 2)}</span>
                </div>
                <input
                  id={`${uid}-${key}`}
                  className="ltl-range"
                  type="range"
                  min={-3}
                  max={3}
                  step={0.1}
                  value={matrix[key]}
                  aria-label={`Entrada ${label}`}
                  onChange={(e) => setMatrix((prev) => ({ ...prev, [key]: Number(e.target.value) }))}
                />
              </div>
            ))}
          </div>

          {/* Coluna a2 */}
          <div className="ltl-group">
            <div className="ltl-group-title">
              <span>
                <span className="ltl-dot ltl-dot--c2" aria-hidden="true" />
                Coluna a₂ = (a₁₂; a₂₂)ᵀ
              </span>
              <span className="ltl-panel-sub">imagem de e₂</span>
            </div>
            {(
              [
                { key: 'a12', label: 'a₁₂ (comp. horizontal)' },
                { key: 'a22', label: 'a₂₂ (comp. vertical)' },
              ] as const
            ).map(({ key, label }) => (
              <div key={key}>
                <div className="ltl-control-top">
                  <label className="ltl-label" htmlFor={`${uid}-${key}`}>
                    {label}
                  </label>
                  <span className="ltl-pill ltl-pill--c2">{formatPt(matrix[key], 2)}</span>
                </div>
                <input
                  id={`${uid}-${key}`}
                  className="ltl-range"
                  type="range"
                  min={-3}
                  max={3}
                  step={0.1}
                  value={matrix[key]}
                  aria-label={`Entrada ${label}`}
                  onChange={(e) => setMatrix((prev) => ({ ...prev, [key]: Number(e.target.value) }))}
                />
              </div>
            ))}
          </div>

          {/* Vetor x */}
          <div className="ltl-group">
            <div className="ltl-group-title">
              <span>
                <span className="ltl-dot ltl-dot--acc" aria-hidden="true" />
                Vetor de entrada x = (x₁; x₂)ᵀ
              </span>
              <span className="ltl-panel-sub">pesos da combinação</span>
            </div>
            <div>
              <div className="ltl-control-top">
                <label className="ltl-label" htmlFor={`${uid}-x1`}>
                  x₁ (peso de a₁)
                </label>
                <span className="ltl-pill">{formatPt(vecX.x, 2)}</span>
              </div>
              <input
                id={`${uid}-x1`}
                className="ltl-range"
                type="range"
                min={-2}
                max={2}
                step={0.1}
                value={vecX.x}
                aria-label="Coordenada x1 do vetor de entrada"
                onChange={(e) => setVecX((prev) => ({ ...prev, x: Number(e.target.value) }))}
              />
            </div>
            <div>
              <div className="ltl-control-top">
                <label className="ltl-label" htmlFor={`${uid}-x2`}>
                  x₂ (peso de a₂)
                </label>
                <span className="ltl-pill">{formatPt(vecX.y, 2)}</span>
              </div>
              <input
                id={`${uid}-x2`}
                className="ltl-range"
                type="range"
                min={-2}
                max={2}
                step={0.1}
                value={vecX.y}
                aria-label="Coordenada x2 do vetor de entrada"
                onChange={(e) => setVecX((prev) => ({ ...prev, y: Number(e.target.value) }))}
              />
            </div>
          </div>

          {/* Equação ao vivo Ax = x1 a1 + x2 a2 */}
          <div className="ltl-eq-card" aria-label="Equação matricial ao vivo de A vezes x">
            <div className="ltl-eq-row">
              <span>Ax =</span>
              <span className="ltl-mat">
                <span className="ltl-c1">{formatPt(matrix.a11, 1)}</span>
                <span className="ltl-c2">{formatPt(matrix.a12, 1)}</span>
                <span className="ltl-c1">{formatPt(matrix.a21, 1)}</span>
                <span className="ltl-c2">{formatPt(matrix.a22, 1)}</span>
              </span>
              <span className="ltl-vec">
                <span>{formatPt(vecX.x, 1)}</span>
                <span>{formatPt(vecX.y, 1)}</span>
              </span>
              <span>=</span>
              <span className="ltl-vec">
                <span className="ltl-acc">{formatPt(info.ax.x, 2)}</span>
                <span className="ltl-acc">{formatPt(info.ax.y, 2)}</span>
              </span>
            </div>
            <div className="ltl-panel-sub">
              = ({formatPt(vecX.x, 1)})·a₁ + ({formatPt(vecX.y, 1)})·a₂
            </div>
          </div>
        </div>
      </div>

      {/* Faixa de métricas ao vivo */}
      <div className="ltl-metrics" aria-live="polite">
        <div className="ltl-metric">
          <div className="ltl-metric-label">Determinante det(A)</div>
          <div className={`ltl-metric-value ${detStatusClass}`}>{formatPt(info.det, 2)}</div>
          <div className="ltl-metric-sub">Orientação: {info.orientation}</div>
        </div>

        <div className="ltl-metric">
          <div className="ltl-metric-label">Fator de área |det(A)|</div>
          <div className="ltl-metric-value">{formatPt(info.absDet, 2)}</div>
          <div className="ltl-metric-sub">Área do paralelogramo</div>
        </div>

        <div className="ltl-metric">
          <div className="ltl-metric-label">Posto rank(A)</div>
          <div className={`ltl-metric-value ${info.rank < 2 ? 'ltl-metric-value--warn' : ''}`}>
            {info.rank}
          </div>
          <div className="ltl-metric-sub">dim Im(A) = {info.rank}</div>
        </div>

        <div className="ltl-metric">
          <div className="ltl-metric-label">Nulidade dim ker(A)</div>
          <div className={`ltl-metric-value ${info.nullity > 0 ? 'ltl-metric-value--warn' : ''}`}>
            {info.nullity}
          </div>
          <div className="ltl-metric-sub">Posto + nulidade = 2</div>
        </div>

        <div className="ltl-metric">
          <div className="ltl-metric-label">Vetor transformado Ax</div>
          <div className="ltl-metric-value">
            ({formatPt(info.ax.x, 2)}; {formatPt(info.ax.y, 2)})ᵀ
          </div>
          <div className="ltl-metric-sub">‖Ax‖₂ = {formatPt(info.normAx, 2)}</div>
        </div>
      </div>
    </div>
  );
}

export const linearTransformLabWidget: WidgetDefinition<LinearTransformProps> = {
  id: 'linear-transform-lab',
  bookSlug: 'fundamentos-dl-mlp',
  kind: 'interactive_lab',
  title: 'Transformações lineares em 2D: colunas, determinante, posto e espaço-nulo',
  propsSchema: linearTransformPropsSchema,
  defaultProps: LINEAR_TRANSFORM_DEFAULT_PROPS,
  Component: LinearTransformLabComponent,
};

export default linearTransformLabWidget;
