import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const determinantVolumePropsSchema = z
  .object({
    a11: z.number().default(1.8),
    a12: z.number().default(0.6),
    a21: z.number().default(0.4),
    a22: z.number().default(1.4),
  })
  .strict();

export type DeterminantVolumeProps = z.infer<typeof determinantVolumePropsSchema>;

export const DETERMINANT_VOLUME_DEFAULT_PROPS: DeterminantVolumeProps = {
  a11: 1.8,
  a12: 0.6,
  a21: 0.4,
  a22: 1.4,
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

export interface DeterminantAnalysis {
  a1: Vec2;
  a2: Vec2;
  det: number;
  absDet: number;
  regime: 'positivo' | 'negativo' | 'colapso';
  rank: 0 | 1 | 2;
  orientationLabel: string;
  angleA1: number;
  angleA2: number;
  collapseDir: Vec2 | null;
}

const COLLAPSE_EPS = 1e-6;
const ZERO_NORM_EPS = 1e-9;

function roundClean(value: number): number {
  const rounded = Math.round(value * 10000) / 10000;
  return Math.abs(rounded) < 1e-12 ? 0 : rounded;
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  const fixed = safe.toFixed(digits).replace('.', ',');
  return fixed.startsWith('-') ? `−${fixed.slice(1)}` : fixed;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function analyzeDeterminant2x2(m: Matrix2x2): DeterminantAnalysis {
  const a1: Vec2 = { x: m.a11, y: m.a21 };
  const a2: Vec2 = { x: m.a12, y: m.a22 };
  const det = m.a11 * m.a22 - m.a12 * m.a21;
  const absDet = Math.abs(det);
  const n1 = Math.hypot(a1.x, a1.y);
  const n2 = Math.hypot(a2.x, a2.y);

  let regime: 'positivo' | 'negativo' | 'colapso';
  let rank: 0 | 1 | 2;
  let orientationLabel: string;

  if (absDet < COLLAPSE_EPS) {
    regime = 'colapso';
    rank = n1 < ZERO_NORM_EPS && n2 < ZERO_NORM_EPS ? 0 : 1;
    orientationLabel = rank === 0 ? 'Colapso na origem' : 'Colapso em reta';
  } else if (det > 0) {
    regime = 'positivo';
    rank = 2;
    orientationLabel = 'Positiva (anti-horária ↺)';
  } else {
    regime = 'negativo';
    rank = 2;
    orientationLabel = 'Negativa (horária ↻)';
  }

  let collapseDir: Vec2 | null = null;
  if (rank === 1) {
    const col = n1 >= n2 ? a1 : a2;
    const cn = Math.max(n1, n2);
    collapseDir = { x: col.x / cn, y: col.y / cn };
  }

  return {
    a1,
    a2,
    det,
    absDet,
    regime,
    rank,
    orientationLabel,
    angleA1: Math.atan2(a1.y, a1.x),
    angleA2: Math.atan2(a2.y, a2.x),
    collapseDir,
  };
}

function lineAcrossBox(dir: Vec2, extent: number): { p1: Vec2; p2: Vec2 } {
  const tx = Math.abs(dir.x) > 1e-9 ? extent / Math.abs(dir.x) : Infinity;
  const ty = Math.abs(dir.y) > 1e-9 ? extent / Math.abs(dir.y) : Infinity;
  const t = Math.min(tx, ty);
  return {
    p1: { x: -t * dir.x, y: -t * dir.y },
    p2: { x: t * dir.x, y: t * dir.y },
  };
}

interface OperationFeedback {
  title: string;
  effect: string;
}

const INITIAL_FEEDBACK: OperationFeedback = {
  title: 'Matriz inicial',
  effect: 'Compare com o quadrado unitário [0, 1]²',
};

function DeterminantVolumeLabComponent(props: DeterminantVolumeProps) {
  const uid = useId();
  const [matrix, setMatrix] = useState<Matrix2x2>({
    a11: props.a11,
    a12: props.a12,
    a21: props.a21,
    a22: props.a22,
  });
  const [lastOp, setLastOp] = useState<OperationFeedback>(INITIAL_FEEDBACK);

  useEffect(() => {
    setMatrix({
      a11: props.a11,
      a12: props.a12,
      a21: props.a21,
      a22: props.a22,
    });
    setLastOp(INITIAL_FEEDBACK);
  }, [props.a11, props.a12, props.a21, props.a22]);

  const info = useMemo(() => analyzeDeterminant2x2(matrix), [matrix]);

  // Escala dinâmica para manter o paralelogramo sempre visível após escalas/cisalhamentos
  const extent = useMemo(() => {
    const coords = [
      1.2,
      Math.abs(info.a1.x),
      Math.abs(info.a1.y),
      Math.abs(info.a2.x),
      Math.abs(info.a2.y),
      Math.abs(info.a1.x + info.a2.x),
      Math.abs(info.a1.y + info.a2.y),
    ];
    const peak = Math.max(...coords);
    return Math.max(3, Math.ceil(peak + 0.5));
  }, [info.a1, info.a2]);

  const tickStep = extent <= 4 ? 1 : extent <= 8 ? 2 : 3;
  const ticks = useMemo(() => {
    const arr: number[] = [];
    for (let t = -Math.floor(extent / tickStep) * tickStep; t <= extent; t += tickStep) {
      if (t !== 0 && Math.abs(t) <= extent - 0.1) {
        arr.push(t);
      }
    }
    return arr;
  }, [extent, tickStep]);

  const size = 420;
  const pad = 30;
  const cx = size / 2;
  const cy = size / 2;
  const scale = (size / 2 - pad) / extent;
  const toX = (x: number) => cx + x * scale;
  const toY = (y: number) => cy - y * scale;

  const unitSquarePoints = `${toX(0)},${toY(0)} ${toX(1)},${toY(0)} ${toX(1)},${toY(1)} ${toX(0)},${toY(1)}`;

  const parallelogramPoints = useMemo(() => {
    const p0 = `${toX(0).toFixed(1)},${toY(0).toFixed(1)}`;
    const p1 = `${toX(info.a1.x).toFixed(1)},${toY(info.a1.y).toFixed(1)}`;
    const p12 = `${toX(info.a1.x + info.a2.x).toFixed(1)},${toY(info.a1.y + info.a2.y).toFixed(1)}`;
    const p2 = `${toX(info.a2.x).toFixed(1)},${toY(info.a2.y).toFixed(1)}`;
    return `${p0} ${p1} ${p12} ${p2}`;
  }, [info.a1, info.a2, extent]);

  // Arco de orientação a₁ → a₂ próximo à origem
  const orientationArcPath = useMemo(() => {
    if (info.regime === 'colapso') return null;
    const n1 = Math.hypot(info.a1.x, info.a1.y);
    const n2 = Math.hypot(info.a2.x, info.a2.y);
    const r = Math.min(0.52, 0.42 * Math.min(n1, n2));
    if (r < 0.14) return null;

    let delta = info.angleA2 - info.angleA1;
    while (delta <= -Math.PI) delta += 2 * Math.PI;
    while (delta > Math.PI) delta -= 2 * Math.PI;

    const startX = toX(r * Math.cos(info.angleA1));
    const startY = toY(r * Math.sin(info.angleA1));
    const endX = toX(r * Math.cos(info.angleA1 + delta));
    const endY = toY(r * Math.sin(info.angleA1 + delta));
    const rPx = r * scale;
    // Em SVG (eixo y invertido), anti-horário matemático (delta > 0) corresponde a sweep = 0
    const sweepFlag = delta > 0 ? 0 : 1;
    return `M ${startX.toFixed(1)} ${startY.toFixed(1)} A ${rPx.toFixed(1)} ${rPx.toFixed(1)} 0 0 ${sweepFlag} ${endX.toFixed(1)} ${endY.toFixed(1)}`;
  }, [info, scale, extent]);

  const placeTipLabel = (v: Vec2, extraPx = 15) => {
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
  const a2LabelRaw = placeTipLabel(info.a2, 15);
  const a2Label = { ...a2LabelRaw };
  if (Math.hypot(a2Label.x - a1Label.x, a2Label.y - a1Label.y) < 22) {
    a2Label.y = clamp(a2Label.y - 16, pad + 14, size - pad - 12);
  }

  const centroid = {
    x: clamp(toX(0.5 * (info.a1.x + info.a2.x)), pad + 44, size - pad - 44),
    y: clamp(toY(0.5 * (info.a1.y + info.a2.y)), pad + 18, size - pad - 16),
  };

  const collapseLine = info.collapseDir ? lineAcrossBox(info.collapseDir, extent) : null;

  const regimeColor =
    info.regime === 'positivo'
      ? 'var(--chart-1, #0072B2)'
      : info.regime === 'negativo'
        ? 'var(--chart-2, #D55E00)'
        : 'var(--warn)';

  const handleSwapColumns = () => {
    const prevDet = info.det;
    const next: Matrix2x2 = {
      a11: matrix.a12,
      a12: matrix.a11,
      a21: matrix.a22,
      a22: matrix.a21,
    };
    const nextDet = next.a11 * next.a22 - next.a12 * next.a21;
    setMatrix(next);
    setLastOp({
      title: 'Troca de colunas (a₁ ↔ a₂)',
      effect: `det: ${formatPt(prevDet, 2)} → ${formatPt(nextDet, 2)} (× −1)`,
    });
  };

  const handleScaleCol1 = () => {
    const prevDet = info.det;
    const next: Matrix2x2 = {
      a11: roundClean(matrix.a11 * 1.5),
      a12: matrix.a12,
      a21: roundClean(matrix.a21 * 1.5),
      a22: matrix.a22,
    };
    const nextDet = next.a11 * next.a22 - next.a12 * next.a21;
    setMatrix(next);
    setLastOp({
      title: 'Escala na coluna 1 (a₁ ← 1,5·a₁)',
      effect: `det: ${formatPt(prevDet, 2)} → ${formatPt(nextDet, 2)} (× 1,5)`,
    });
  };

  const handleShear = () => {
    const prevDet = info.det;
    const next: Matrix2x2 = {
      a11: matrix.a11,
      a12: roundClean(matrix.a12 + matrix.a11),
      a21: matrix.a21,
      a22: roundClean(matrix.a22 + matrix.a21),
    };
    const nextDet = next.a11 * next.a22 - next.a12 * next.a21;
    setMatrix(next);
    setLastOp({
      title: 'Cisalhamento (a₂ ← a₂ + a₁)',
      effect: `det: ${formatPt(prevDet, 2)} → ${formatPt(nextDet, 2)} (invariante)`,
    });
  };

  const handleCollapse = () => {
    const next: Matrix2x2 = {
      a11: 1.6,
      a12: -0.8,
      a21: 0.8,
      a22: -0.4,
    };
    setMatrix(next);
    setLastOp({
      title: 'Colunas colineares (a₂ = −0,5·a₁)',
      effect: 'Área colapsada: det(A) = 0,00',
    });
  };

  const handleRestore = () => {
    setMatrix({
      a11: props.a11,
      a12: props.a12,
      a21: props.a21,
      a22: props.a22,
    });
    setLastOp(INITIAL_FEEDBACK);
  };

  const handleSlider = (key: keyof Matrix2x2, value: number) => {
    setMatrix((prev) => ({ ...prev, [key]: roundClean(value) }));
    setLastOp({
      title: 'Ajuste manual das entradas',
      effect: 'det(A) = a₁₁a₂₂ − a₁₂a₂₁ atualizado',
    });
  };

  const sliderBound = (val: number) => {
    const hi = Math.max(3, Math.ceil(Math.abs(val)));
    return { min: -hi, max: hi };
  };

  return (
    <div
      className="dvl-root"
      role="region"
      aria-label="Laboratório interativo de determinante, área orientada e operações elementares em ℝ²"
    >
      <style>{`
        .dvl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .dvl-root *, .dvl-root *::before, .dvl-root *::after {
          box-sizing: border-box;
        }
        .dvl-toolbar {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .dvl-ops {
          display: flex;
          flex-wrap: wrap;
          gap: 0.38rem;
        }
        .dvl-actions {
          display: flex;
          flex-wrap: wrap;
          gap: 0.38rem;
        }
        .dvl-btn {
          min-height: 36px;
          padding: 0.34rem 0.68rem;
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
        .dvl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .dvl-btn--muted {
          border-color: var(--line);
          color: var(--muted);
        }
        .dvl-btn:focus-visible,
        .dvl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .dvl-workspace {
          display: grid;
          grid-template-columns: minmax(0, 1.15fr) minmax(240px, 0.85fr);
          gap: 0.85rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
          align-items: start;
        }
        .dvl-card {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.65rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .dvl-panel-head {
          display: flex;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.4rem;
          flex-wrap: wrap;
        }
        .dvl-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .dvl-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .dvl-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .dvl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.85rem;
          font-size: 0.73rem;
          color: var(--muted);
          padding-top: 0.1rem;
        }
        .dvl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .dvl-swatch-svg {
          width: 20px;
          min-width: 20px;
          height: 12px;
          flex-shrink: 0;
          display: block;
        }
        .dvl-controls {
          display: flex;
          flex-direction: column;
          gap: 0.6rem;
          min-width: 0;
        }
        .dvl-group {
          padding: 0.65rem 0.75rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          min-width: 0;
        }
        .dvl-group-title {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 0.4rem;
          font-size: 0.77rem;
          font-weight: 700;
          color: var(--ink);
        }
        .dvl-dot {
          width: 9px;
          min-width: 9px;
          height: 9px;
          border-radius: 999px;
          display: inline-block;
          margin-right: 0.35rem;
          flex-shrink: 0;
        }
        .dvl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.1rem;
        }
        .dvl-label {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--ink);
        }
        .dvl-pill {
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
        .dvl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 22px;
          display: block;
        }
        .dvl-formula {
          padding: 0.6rem 0.72rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.75rem;
          display: flex;
          flex-direction: column;
          gap: 0.35rem;
          min-width: 0;
        }
        .dvl-formula-row {
          display: flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 0.4rem;
        }
        .dvl-mat {
          display: inline-grid;
          grid-template-columns: repeat(2, minmax(2.6rem, auto));
          gap: 0.12rem 0.45rem;
          padding: 0.15rem 0.35rem;
          border-left: 1.8px solid var(--border-strong);
          border-right: 1.8px solid var(--border-strong);
          border-radius: 3px;
          text-align: right;
        }
        .dvl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding-top: 0.7rem;
          gap: 0.55rem 0;
        }
        .dvl-metric {
          padding: 0 0.65rem;
          min-width: 0;
        }
        .dvl-metric:first-child { padding-left: 0; }
        .dvl-metric:last-child { padding-right: 0; }
        .dvl-metric + .dvl-metric { border-left: 1px solid var(--line); }
        .dvl-metric-label {
          font-size: 0.72rem;
          font-weight: 500;
          color: var(--muted);
          margin-bottom: 0.12rem;
          line-height: 1.25;
        }
        .dvl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.94rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
          word-break: break-word;
        }
        .dvl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        @media (max-width: 760px) {
          .dvl-workspace {
            grid-template-columns: 1fr;
          }
          .dvl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .dvl-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
        }
        @media (max-width: 480px) {
          .dvl-btn {
            min-height: 44px;
            padding: 0.4rem 0.65rem;
            font-size: 0.76rem;
          }
          .dvl-card, .dvl-group, .dvl-formula {
            padding: 0.55rem;
          }
        }
      `}</style>

      {/* Barra de operações elementares e restauração */}
      <div className="dvl-toolbar">
        <div className="dvl-ops" role="group" aria-label="Operações elementares nas colunas de A">
          <button
            type="button"
            className="dvl-btn"
            onClick={handleSwapColumns}
            aria-label="Trocar colunas a1 e a2, multiplicando o determinante por menos um"
          >
            Trocar colunas (× −1)
          </button>
          <button
            type="button"
            className="dvl-btn"
            onClick={handleScaleCol1}
            aria-label="Multiplicar a coluna 1 por 1,5"
          >
            Escalar coluna 1 (× 1,5)
          </button>
          <button
            type="button"
            className="dvl-btn"
            onClick={handleShear}
            aria-label="Aplicar cisalhamento a2 recebe a2 mais a1 mantendo o determinante invariante"
          >
            Cisalhamento (a₂ ← a₂ + a₁)
          </button>
        </div>
        <div className="dvl-actions">
          <button
            type="button"
            className="dvl-btn dvl-btn--muted"
            onClick={handleCollapse}
            aria-label="Exemplo com colunas colineares e determinante igual a zero"
          >
            Colapso (det = 0)
          </button>
          <button
            type="button"
            className="dvl-btn dvl-btn--muted"
            onClick={handleRestore}
            aria-label="Restaurar matriz inicial"
          >
            Restaurar
          </button>
        </div>
      </div>

      {/* Área principal */}
      <div className="dvl-workspace">
        <div className="dvl-card">
          <div className="dvl-panel-head">
            <span className="dvl-panel-title">Quadrado unitário e paralelogramo gerado por a₁, a₂</span>
            <span className="dvl-panel-sub">
              [−{extent}; {extent}]²
            </span>
          </div>

          <svg
            className="dvl-svg"
            viewBox={`0 0 ${size} ${size}`}
            role="img"
            aria-label={`Plano 2D exibindo o quadrado unitário e o paralelogramo gerado pelas colunas a1 igual a (${formatPt(info.a1.x)}; ${formatPt(info.a1.y)}) e a2 igual a (${formatPt(info.a2.x)}; ${formatPt(info.a2.y)}), com determinante ${formatPt(info.det, 2)} e orientação ${info.orientationLabel}`}
          >
            <defs>
              <clipPath id={`${uid}-clip`}>
                <rect x={pad} y={pad} width={size - 2 * pad} height={size - 2 * pad} rx="4" />
              </clipPath>
              <marker
                id={`${uid}-arr-a1`}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6.2"
                markerHeight="6.2"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--ink)" />
              </marker>
              <marker
                id={`${uid}-arr-a2`}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6.2"
                markerHeight="6.2"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--chart-3, #007556)" />
              </marker>
              <marker
                id={`${uid}-arr-arc`}
                viewBox="0 0 10 10"
                refX="7.5"
                refY="5"
                markerWidth="5"
                markerHeight="5"
                orient="auto"
              >
                <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill={regimeColor} />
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
              {ticks.map((t) => (
                <g key={`grid-${t}`} stroke="var(--line)" strokeWidth="1">
                  <line x1={toX(t)} y1={pad} x2={toX(t)} y2={size - pad} />
                  <line x1={pad} y1={toY(t)} x2={size - pad} y2={toY(t)} />
                </g>
              ))}

              {/* Eixos coordenados */}
              <line x1={pad} y1={cy} x2={size - pad} y2={cy} stroke="var(--border-strong)" strokeWidth="1.2" />
              <line x1={cx} y1={pad} x2={cx} y2={size - pad} stroke="var(--border-strong)" strokeWidth="1.2" />

              {/* Quadrado unitário [0, 1]^2 */}
              <polygon
                points={unitSquarePoints}
                fill="var(--muted)"
                fillOpacity="0.11"
                stroke="var(--muted)"
                strokeWidth="1.4"
                strokeDasharray="4 3"
              />
              <text
                x={toX(0.5)}
                y={toY(0.5)}
                textAnchor="middle"
                dominantBaseline="middle"
                fontSize="9.5"
                fontWeight="600"
                fill="var(--muted)"
                stroke="var(--paper)"
                strokeWidth={3}
                strokeLinejoin="round"
                paintOrder="stroke"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                [0,1]²
              </text>

              {/* Paralelogramo gerado pelas colunas a1, a2 */}
              {info.regime !== 'colapso' ? (
                <polygon
                  points={parallelogramPoints}
                  fill={regimeColor}
                  fillOpacity="0.21"
                  stroke={regimeColor}
                  strokeWidth="1.9"
                  strokeDasharray={info.regime === 'negativo' ? '6 3.5' : undefined}
                />
              ) : (
                collapseLine && (
                  <line
                    x1={toX(collapseLine.p1.x)}
                    y1={toY(collapseLine.p1.y)}
                    x2={toX(collapseLine.p2.x)}
                    y2={toY(collapseLine.p2.y)}
                    stroke="var(--warn)"
                    strokeWidth="3.2"
                    strokeDasharray="7 4"
                    opacity="0.85"
                  />
                )
              )}

              {/* Arco de orientação a1 -> a2 */}
              {orientationArcPath && (
                <path
                  d={orientationArcPath}
                  fill="none"
                  stroke={regimeColor}
                  strokeWidth="1.8"
                  markerEnd={`url(#${uid}-arr-arc)`}
                />
              )}

              {/* Vetor coluna a1 */}
              {Math.hypot(info.a1.x, info.a1.y) > 0.04 && (
                <line
                  x1={cx}
                  y1={cy}
                  x2={toX(info.a1.x)}
                  y2={toY(info.a1.y)}
                  stroke="var(--ink)"
                  strokeWidth="2.8"
                  markerEnd={`url(#${uid}-arr-a1)`}
                />
              )}

              {/* Vetor coluna a2 */}
              {Math.hypot(info.a2.x, info.a2.y) > 0.04 && (
                <line
                  x1={cx}
                  y1={cy}
                  x2={toX(info.a2.x)}
                  y2={toY(info.a2.y)}
                  stroke="var(--chart-3, #007556)"
                  strokeWidth="2.7"
                  strokeDasharray="6 3"
                  markerEnd={`url(#${uid}-arr-a2)`}
                />
              )}

              {/* Rótulos dos vetores a1 e a2 com halo paintOrder */}
              {Math.hypot(info.a1.x, info.a1.y) > 0.08 && (
                <text
                  x={a1Label.x}
                  y={a1Label.y}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fontSize="12.5"
                  fontWeight="700"
                  fill="var(--ink)"
                  stroke="var(--paper)"
                  strokeWidth={3.5}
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
                  fill="var(--chart-3, #007556)"
                  stroke="var(--paper)"
                  strokeWidth={3.5}
                  strokeLinejoin="round"
                  paintOrder="stroke"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  a₂
                </text>
              )}

              {/* Rótulo central do determinante / colapso */}
              {info.regime !== 'colapso' && info.absDet >= 0.25 && (
                <text
                  x={centroid.x}
                  y={centroid.y}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fontSize="11"
                  fontWeight="700"
                  fill={regimeColor}
                  stroke="var(--paper)"
                  strokeWidth={4}
                  strokeLinejoin="round"
                  paintOrder="stroke"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  det = {formatPt(info.det, 2)} {info.regime === 'positivo' ? '↺' : '↻'}
                </text>
              )}
              {info.regime === 'colapso' && (
                <g>
                  <rect
                    x={pad + 8}
                    y={pad + 8}
                    width="196"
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
                    Colapso: det(A) = 0,00 (posto {info.rank})
                  </text>
                </g>
              )}

              <circle cx={cx} cy={cy} r="3.2" fill="var(--ink)" />
            </g>

            {/* Ticks numéricos externos */}
            {ticks.map((t) => (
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
              e₁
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
              e₂
            </text>
          </svg>

          {/* Legenda com swatches SVG com flexShrink: 0 */}
          <div className="dvl-legend">
            <span className="dvl-legend-item">
              <svg className="dvl-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                <rect
                  x="2"
                  y="1.5"
                  width="16"
                  height="9"
                  fill="var(--muted)"
                  fillOpacity="0.16"
                  stroke="var(--muted)"
                  strokeWidth="1.3"
                  strokeDasharray="3 2"
                />
              </svg>
              <span>Quadrado unitário</span>
            </span>
            <span className="dvl-legend-item">
              <svg className="dvl-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                <polygon
                  points="2,10 13,10 18,2 7,2"
                  fill="var(--chart-1, #0072B2)"
                  fillOpacity="0.28"
                  stroke="var(--chart-1, #0072B2)"
                  strokeWidth="1.6"
                />
              </svg>
              <span>det &gt; 0 (anti-horária)</span>
            </span>
            <span className="dvl-legend-item">
              <svg className="dvl-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                <polygon
                  points="2,10 13,10 18,2 7,2"
                  fill="var(--chart-2, #D55E00)"
                  fillOpacity="0.28"
                  stroke="var(--chart-2, #D55E00)"
                  strokeWidth="1.6"
                  strokeDasharray="3.5 2"
                />
              </svg>
              <span>det &lt; 0 (horária)</span>
            </span>
            <span className="dvl-legend-item">
              <svg className="dvl-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                <line x1="1" y1="6" x2="19" y2="6" stroke="var(--ink)" strokeWidth="2.5" />
              </svg>
              <span>Coluna a₁</span>
            </span>
            <span className="dvl-legend-item">
              <svg className="dvl-swatch-svg" viewBox="0 0 20 12" aria-hidden="true">
                <line
                  x1="1"
                  y1="6"
                  x2="19"
                  y2="6"
                  stroke="var(--chart-3, #007556)"
                  strokeWidth="2.5"
                  strokeDasharray="4.5 2.5"
                />
              </svg>
              <span>Coluna a₂</span>
            </span>
          </div>
        </div>

        {/* Controles das 4 entradas */}
        <div className="dvl-controls">
          <div className="dvl-group">
            <div className="dvl-group-title">
              <span>
                <span className="dvl-dot" style={{ background: 'var(--ink)' }} aria-hidden="true" />
                Coluna a₁ = (a₁₁; a₂₁)ᵀ
              </span>
              <span className="dvl-panel-sub">Ae₁</span>
            </div>
            {(
              [
                { key: 'a11', label: 'a₁₁ (horizontal)' },
                { key: 'a21', label: 'a₂₁ (vertical)' },
              ] as const
            ).map(({ key, label }) => {
              const b = sliderBound(matrix[key]);
              return (
                <div key={key}>
                  <div className="dvl-control-top">
                    <label className="dvl-label" htmlFor={`${uid}-${key}`}>
                      {label}
                    </label>
                    <span className="dvl-pill">{formatPt(matrix[key], 2)}</span>
                  </div>
                  <input
                    id={`${uid}-${key}`}
                    className="dvl-range"
                    type="range"
                    min={b.min}
                    max={b.max}
                    step={0.1}
                    value={matrix[key]}
                    aria-label={`Entrada ${label}`}
                    onChange={(e) => handleSlider(key, Number(e.target.value))}
                  />
                </div>
              );
            })}
          </div>

          <div className="dvl-group">
            <div className="dvl-group-title">
              <span>
                <span
                  className="dvl-dot"
                  style={{ background: 'var(--chart-3, #007556)' }}
                  aria-hidden="true"
                />
                Coluna a₂ = (a₁₂; a₂₂)ᵀ
              </span>
              <span className="dvl-panel-sub">Ae₂</span>
            </div>
            {(
              [
                { key: 'a12', label: 'a₁₂ (horizontal)' },
                { key: 'a22', label: 'a₂₂ (vertical)' },
              ] as const
            ).map(({ key, label }) => {
              const b = sliderBound(matrix[key]);
              return (
                <div key={key}>
                  <div className="dvl-control-top">
                    <label className="dvl-label" htmlFor={`${uid}-${key}`}>
                      {label}
                    </label>
                    <span className="dvl-pill">{formatPt(matrix[key], 2)}</span>
                  </div>
                  <input
                    id={`${uid}-${key}`}
                    className="dvl-range"
                    type="range"
                    min={b.min}
                    max={b.max}
                    step={0.1}
                    value={matrix[key]}
                    aria-label={`Entrada ${label}`}
                    onChange={(e) => handleSlider(key, Number(e.target.value))}
                  />
                </div>
              );
            })}
          </div>

          {/* Matriz e cálculo explícito de det(A) */}
          <div className="dvl-formula" aria-label="Matriz A e fórmula explícita do determinante">
            <div className="dvl-formula-row">
              <span>A =</span>
              <span className="dvl-mat">
                <span>{formatPt(matrix.a11, 2)}</span>
                <span style={{ color: 'var(--chart-3, #007556)' }}>{formatPt(matrix.a12, 2)}</span>
                <span>{formatPt(matrix.a21, 2)}</span>
                <span style={{ color: 'var(--chart-3, #007556)' }}>{formatPt(matrix.a22, 2)}</span>
              </span>
            </div>
            <div className="dvl-panel-sub">
              det(A) = ({formatPt(matrix.a11, 2)})·({formatPt(matrix.a22, 2)}) − ({formatPt(matrix.a12, 2)})·(
              {formatPt(matrix.a21, 2)}) ={' '}
              <strong style={{ color: regimeColor }}>{formatPt(info.det, 2)}</strong>
            </div>
          </div>
        </div>
      </div>

      {/* Métricas ao vivo */}
      <div className="dvl-metrics" aria-live="polite">
        <div className="dvl-metric">
          <div className="dvl-metric-label">Determinante det(A)</div>
          <div className="dvl-metric-value" style={{ color: regimeColor }}>
            {formatPt(info.det, 2)}
          </div>
          <div className="dvl-metric-sub">Volume orientado 2D</div>
        </div>

        <div className="dvl-metric">
          <div className="dvl-metric-label">Área |det(A)|</div>
          <div className="dvl-metric-value">{formatPt(info.absDet, 2)}</div>
          <div className="dvl-metric-sub">Escala sobre área 1,00</div>
        </div>

        <div className="dvl-metric">
          <div className="dvl-metric-label">Orientação</div>
          <div className="dvl-metric-value" style={{ color: regimeColor, fontSize: '0.84rem' }}>
            {info.orientationLabel}
          </div>
          <div className="dvl-metric-sub">Posto(A) = {info.rank}</div>
        </div>

        <div className="dvl-metric">
          <div className="dvl-metric-label">Última ação</div>
          <div className="dvl-metric-value" style={{ fontSize: '0.8rem' }}>
            {lastOp.title}
          </div>
          <div className="dvl-metric-sub">{lastOp.effect}</div>
        </div>
      </div>
    </div>
  );
}

export const determinantVolumeLabWidget: WidgetDefinition<DeterminantVolumeProps> = {
  id: 'determinant-volume-lab',
  bookSlug: 'algebra-linear',
  kind: 'interactive_lab',
  title: 'Determinante e área orientada no plano ℝ²',
  propsSchema: determinantVolumePropsSchema,
  defaultProps: DETERMINANT_VOLUME_DEFAULT_PROPS,
  Component: DeterminantVolumeLabComponent,
};

export default determinantVolumeLabWidget;
