import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const optimizerContourPropsSchema = z
  .object({
    surface: z.enum(['ill_conditioned', 'saddle']).default('ill_conditioned'),
    kappa: z.number().min(1).max(100).default(25),
    lr: z.number().min(0.005).max(0.5).default(0.06),
    steps: z.number().int().min(10).max(120).default(45),
  })
  .strict();

export type OptimizerContourProps = z.infer<typeof optimizerContourPropsSchema>;
export type SurfaceId = OptimizerContourProps['surface'];

export const OPTIMIZER_CONTOUR_DEFAULT_PROPS: OptimizerContourProps = {
  surface: 'ill_conditioned',
  kappa: 25,
  lr: 0.06,
  steps: 45,
};

type OptimizerId = 'gd' | 'momentum' | 'nesterov' | 'rmsprop' | 'adam';

interface OptimizerMeta {
  id: OptimizerId;
  label: string;
  shortLabel: string;
  color: string;
  dash?: string;
}

const OPTIMIZERS: OptimizerMeta[] = [
  { id: 'gd', label: 'GD', shortLabel: 'GD', color: 'var(--chart-1)' },
  {
    id: 'momentum',
    label: 'Momento (β=0,85)',
    shortLabel: 'Momento',
    color: 'var(--chart-2)',
    dash: '6 3',
  },
  {
    id: 'nesterov',
    label: 'Nesterov (β=0,85)',
    shortLabel: 'Nesterov',
    color: 'var(--chart-3)',
    dash: '8 3 2 3',
  },
  {
    id: 'rmsprop',
    label: 'RMSProp (β₂=0,9)',
    shortLabel: 'RMSProp',
    color: 'var(--chart-4)',
    dash: '2 3',
  },
  {
    id: 'adam',
    label: 'Adam (0,9 / 0,999)',
    shortLabel: 'Adam',
    color: 'var(--chart-5)',
    dash: '10 3',
  },
];

interface Point2D {
  x: number;
  y: number;
}

interface TrajectoryResult {
  id: OptimizerId;
  points: Point2D[];
  logGap: number[]; // log10(f(x_t) - f* + 1e-8)
  finalLoss: number;
  finalGap: number;
  diverged: boolean;
  divergedStep: number | null;
}

const SADDLE_MIN_Y = Math.sqrt(0.6 / 0.32); // sqrt(1.875) ≈ 1.369306
const SADDLE_F_STAR = -0.5 * 0.6 * 1.875 + 0.08 * 1.875 * 1.875; // -0.28125

function evalSurface(surface: SurfaceId, kappa: number, x: number, y: number): number {
  if (surface === 'ill_conditioned') {
    return 0.5 * (x * x + kappa * y * y);
  }
  const y2 = y * y;
  return 0.5 * (x * x - 0.6 * y2) + 0.08 * y2 * y2;
}

function evalGradient(surface: SurfaceId, kappa: number, x: number, y: number): Point2D {
  if (surface === 'ill_conditioned') {
    return { x, y: kappa * y };
  }
  return { x, y: -0.6 * y + 0.32 * y * y * y };
}

function getSurfaceConfig(surface: SurfaceId): {
  start: Point2D;
  fStar: number;
  minima: Point2D[];
  xDomain: [number, number];
  yDomain: [number, number];
} {
  if (surface === 'ill_conditioned') {
    return {
      start: { x: -2.2, y: 1.4 },
      fStar: 0,
      minima: [{ x: 0, y: 0 }],
      xDomain: [-2.7, 2.7],
      yDomain: [-2.0, 2.0],
    };
  }
  return {
    start: { x: -1.8, y: 0.08 },
    fStar: SADDLE_F_STAR,
    minima: [
      { x: 0, y: SADDLE_MIN_Y },
      { x: 0, y: -SADDLE_MIN_Y },
    ],
    xDomain: [-2.4, 2.4],
    yDomain: [-2.0, 2.0],
  };
}

function runOptimizer(
  id: OptimizerId,
  surface: SurfaceId,
  kappa: number,
  lr: number,
  steps: number,
): TrajectoryResult {
  const cfg = getSurfaceConfig(surface);
  let x = cfg.start.x;
  let y = cfg.start.y;

  let vx = 0;
  let vy = 0;
  let mx = 0;
  let my = 0;
  let sx = 0;
  let sy = 0;

  const betaMom = 0.85;
  const beta2Rms = 0.9;
  const beta1Adam = 0.9;
  const beta2Adam = 0.999;
  const eps = 1e-8;
  const divergeBound = 6.0;

  const points: Point2D[] = [{ x, y }];
  const initLoss = evalSurface(surface, kappa, x, y);
  const logGap: number[] = [Math.log10(Math.max(1e-8, initLoss - cfg.fStar + 1e-8))];

  let diverged = false;
  let divergedStep: number | null = null;
  let finalLoss = initLoss;

  for (let t = 1; t <= steps; t += 1) {
    if (id === 'gd') {
      const g = evalGradient(surface, kappa, x, y);
      x -= lr * g.x;
      y -= lr * g.y;
    } else if (id === 'momentum') {
      const g = evalGradient(surface, kappa, x, y);
      vx = betaMom * vx + g.x;
      vy = betaMom * vy + g.y;
      x -= lr * vx;
      y -= lr * vy;
    } else if (id === 'nesterov') {
      const xLook = x - lr * betaMom * vx;
      const yLook = y - lr * betaMom * vy;
      const g = evalGradient(surface, kappa, xLook, yLook);
      vx = betaMom * vx + g.x;
      vy = betaMom * vy + g.y;
      x -= lr * vx;
      y -= lr * vy;
    } else if (id === 'rmsprop') {
      const g = evalGradient(surface, kappa, x, y);
      sx = beta2Rms * sx + (1 - beta2Rms) * g.x * g.x;
      sy = beta2Rms * sy + (1 - beta2Rms) * g.y * g.y;
      x -= (lr * g.x) / (Math.sqrt(sx) + eps);
      y -= (lr * g.y) / (Math.sqrt(sy) + eps);
    } else {
      const g = evalGradient(surface, kappa, x, y);
      mx = beta1Adam * mx + (1 - beta1Adam) * g.x;
      my = beta1Adam * my + (1 - beta1Adam) * g.y;
      sx = beta2Adam * sx + (1 - beta2Adam) * g.x * g.x;
      sy = beta2Adam * sy + (1 - beta2Adam) * g.y * g.y;
      const mHatX = mx / (1 - Math.pow(beta1Adam, t));
      const mHatY = my / (1 - Math.pow(beta1Adam, t));
      const sHatX = sx / (1 - Math.pow(beta2Adam, t));
      const sHatY = sy / (1 - Math.pow(beta2Adam, t));
      x -= (lr * mHatX) / (Math.sqrt(sHatX) + eps);
      y -= (lr * mHatY) / (Math.sqrt(sHatY) + eps);
    }

    if (!Number.isFinite(x) || !Number.isFinite(y) || Math.abs(x) > divergeBound || Math.abs(y) > divergeBound) {
      diverged = true;
      divergedStep = t;
      const clampedX = Number.isFinite(x) ? Math.max(-divergeBound, Math.min(divergeBound, x)) : divergeBound;
      const clampedY = Number.isFinite(y) ? Math.max(-divergeBound, Math.min(divergeBound, y)) : divergeBound;
      points.push({ x: clampedX, y: clampedY });
      finalLoss = evalSurface(surface, kappa, clampedX, clampedY);
      logGap.push(Math.log10(Math.max(1e-8, finalLoss - cfg.fStar + 1e-8)));
      break;
    }

    points.push({ x, y });
    finalLoss = evalSurface(surface, kappa, x, y);
    logGap.push(Math.log10(Math.max(1e-8, finalLoss - cfg.fStar + 1e-8)));
  }

  return {
    id,
    points,
    logGap,
    finalLoss,
    finalGap: Math.max(0, finalLoss - cfg.fStar),
    diverged,
    divergedStep,
  };
}

interface Segment2D {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

// Marching squares compacto para curvas de nível exatas do ponto de sela
function computeSaddleContours(
  xDomain: [number, number],
  yDomain: [number, number],
  levels: number[],
): { level: number; segments: Segment2D[] }[] {
  const nx = 44;
  const ny = 36;
  const dx = (xDomain[1] - xDomain[0]) / nx;
  const dy = (yDomain[1] - yDomain[0]) / ny;

  const grid: number[][] = [];
  for (let j = 0; j <= ny; j += 1) {
    const y = yDomain[0] + j * dy;
    const row: number[] = [];
    for (let i = 0; i <= nx; i += 1) {
      const x = xDomain[0] + i * dx;
      row.push(evalSurface('saddle', 1, x, y));
    }
    grid.push(row);
  }

  const interp = (a: number, b: number, va: number, vb: number, lvl: number): number => {
    const denom = vb - va;
    if (Math.abs(denom) < 1e-12) return 0.5 * (a + b);
    const t = Math.max(0, Math.min(1, (lvl - va) / denom));
    return a + t * (b - a);
  };

  return levels.map((level) => {
    const segments: Segment2D[] = [];
    for (let j = 0; j < ny; j += 1) {
      const y0 = yDomain[0] + j * dy;
      const y1 = y0 + dy;
      for (let i = 0; i < nx; i += 1) {
        const x0 = xDomain[0] + i * dx;
        const x1 = x0 + dx;

        const v00 = grid[j][i];
        const v10 = grid[j][i + 1];
        const v11 = grid[j + 1][i + 1];
        const v01 = grid[j + 1][i];

        const crossings: Point2D[] = [];
        if ((v00 < level) !== (v10 < level)) {
          crossings.push({ x: interp(x0, x1, v00, v10, level), y: y0 });
        }
        if ((v10 < level) !== (v11 < level)) {
          crossings.push({ x: x1, y: interp(y0, y1, v10, v11, level) });
        }
        if ((v01 < level) !== (v11 < level)) {
          crossings.push({ x: interp(x0, x1, v01, v11, level), y: y1 });
        }
        if ((v00 < level) !== (v01 < level)) {
          crossings.push({ x: x0, y: interp(y0, y1, v00, v01, level) });
        }

        if (crossings.length === 2) {
          segments.push({
            x1: crossings[0].x,
            y1: crossings[0].y,
            x2: crossings[1].x,
            y2: crossings[1].y,
          });
        } else if (crossings.length === 4) {
          segments.push(
            { x1: crossings[0].x, y1: crossings[0].y, x2: crossings[1].x, y2: crossings[1].y },
            { x1: crossings[2].x, y1: crossings[2].y, x2: crossings[3].x, y2: crossings[3].y },
          );
        }
      }
    }
    return { level, segments };
  });
}

function formatPt(value: number, digits = 3): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatSuperscript(expStr: string): string {
  const map: Record<string, string> = {
    '-': '⁻',
    '+': '',
    '0': '⁰',
    '1': '¹',
    '2': '²',
    '3': '³',
    '4': '⁴',
    '5': '⁵',
    '6': '⁶',
    '7': '⁷',
    '8': '⁸',
    '9': '⁹',
  };
  return expStr
    .split('')
    .map((ch) => map[ch] ?? ch)
    .join('');
}

function formatGapPt(gap: number): string {
  if (!Number.isFinite(gap)) return '∞';
  if (gap < 1e-4 && gap > 0) {
    const [mantissa, exp] = gap.toExponential(1).split('e');
    return `${mantissa.replace('.', ',')}×10${formatSuperscript(exp)}`;
  }
  if (gap >= 100) {
    return formatPt(gap, 1);
  }
  return formatPt(gap, 4);
}

function OptimizerContourLabComponent(props: OptimizerContourProps) {
  const uid = useId();
  const clipContourId = `${uid}-clip-contour`;
  const clipLossId = `${uid}-clip-loss`;

  const [surface, setSurface] = useState<SurfaceId>(props.surface);
  const [kappa, setKappa] = useState<number>(props.kappa);
  const [lr, setLr] = useState<number>(props.lr);
  const [steps, setSteps] = useState<number>(props.steps);
  const [enabled, setEnabled] = useState<Record<OptimizerId, boolean>>({
    gd: true,
    momentum: true,
    nesterov: true,
    rmsprop: true,
    adam: true,
  });

  useEffect(() => {
    setSurface(props.surface);
  }, [props.surface]);

  useEffect(() => {
    setKappa(props.kappa);
  }, [props.kappa]);

  useEffect(() => {
    setLr(props.lr);
  }, [props.lr]);

  useEffect(() => {
    setSteps(props.steps);
  }, [props.steps]);

  const toggleOptimizer = (id: OptimizerId) => {
    setEnabled((prev) => {
      const next = { ...prev, [id]: !prev[id] };
      // Garante ao menos 1 otimizador ativo
      const anyOn = Object.values(next).some(Boolean);
      return anyOn ? next : prev;
    });
  };

  const handleReset = () => {
    setSurface(props.surface);
    setKappa(props.kappa);
    setLr(props.lr);
    setSteps(props.steps);
    setEnabled({ gd: true, momentum: true, nesterov: true, rmsprop: true, adam: true });
  };

  const cfg = useMemo(() => getSurfaceConfig(surface), [surface]);

  const trajectories = useMemo(() => {
    return OPTIMIZERS.filter((o) => enabled[o.id]).map((meta) => ({
      meta,
      result: runOptimizer(meta.id, surface, kappa, lr, steps),
    }));
  }, [enabled, surface, kappa, lr, steps]);

  const saddleContours = useMemo(() => {
    if (surface !== 'saddle') return [];
    return computeSaddleContours(
      cfg.xDomain,
      cfg.yDomain,
      [-0.24, -0.15, -0.06, 0, 0.25, 0.8, 1.8, 3.2],
    );
  }, [surface, cfg.xDomain, cfg.yDomain]);

  // Geometria painel esquerdo (curvas de nível)
  const cw = 360;
  const ch = 290;
  const cPad = { l: 42, r: 16, t: 22, b: 36 };
  const cPlotW = cw - cPad.l - cPad.r;
  const cPlotH = ch - cPad.t - cPad.b;

  const toContourX = (x: number) =>
    cPad.l + ((x - cfg.xDomain[0]) / (cfg.xDomain[1] - cfg.xDomain[0])) * cPlotW;
  const toContourY = (y: number) =>
    cPad.t + ((cfg.yDomain[1] - y) / (cfg.yDomain[1] - cfg.yDomain[0])) * cPlotH;

  const quadraticEllipseLevels = useMemo(() => {
    const startVal = evalSurface('ill_conditioned', kappa, cfg.start.x, cfg.start.y);
    return [0.02, 0.08, 0.22, 0.45, 0.75, 1.15, 1.65].map((f) => f * startVal);
  }, [kappa, cfg.start.x, cfg.start.y]);

  // Geometria painel direito (log10 perda vs iteração)
  const lw = 360;
  const lh = 290;
  const lPad = { l: 50, r: 16, t: 22, b: 36 };
  const lPlotW = lw - lPad.l - lPad.r;
  const lPlotH = lh - lPad.t - lPad.b;

  const logYBounds = useMemo(() => {
    let minV = -6;
    let maxV = 2.5;
    for (const item of trajectories) {
      for (const v of item.result.logGap) {
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
    }
    const clampedMin = Math.max(-8, Math.floor(minV));
    const clampedMax = Math.min(5, Math.ceil(maxV + 0.3));
    return { min: clampedMin, max: Math.max(clampedMin + 2, clampedMax) };
  }, [trajectories]);

  const toLossX = (t: number) => lPad.l + (t / Math.max(1, steps)) * lPlotW;
  const toLossY = (logVal: number) => {
    const c = Math.max(logYBounds.min, Math.min(logYBounds.max, logVal));
    return lPad.t + ((logYBounds.max - c) / (logYBounds.max - logYBounds.min)) * lPlotH;
  };

  const lossYTicks = useMemo(() => {
    const ticks: number[] = [];
    const span = logYBounds.max - logYBounds.min;
    const step = span > 8 ? 2 : 1;
    for (let v = logYBounds.min; v <= logYBounds.max; v += step) {
      ticks.push(v);
    }
    return ticks;
  }, [logYBounds]);

  const gdEtaCrit = 2 / kappa;
  const gdUnstable = surface === 'ill_conditioned' && lr > gdEtaCrit;

  return (
    <div
      className="ocl-root"
      role="region"
      aria-label="Laboratório interativo de trajetórias de otimizadores em 2D"
    >
      <style>{`
        .ocl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .ocl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .ocl-group {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .ocl-btn {
          min-height: 36px;
          padding: 0.28rem 0.62rem;
          border-radius: 6px;
          border: 1px solid var(--line);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.78rem;
          font-weight: 500;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .ocl-btn--reset {
          color: var(--muted);
        }
        .ocl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .ocl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .ocl-btn:focus-visible,
        .ocl-range:focus-visible,
        .ocl-opt-chip:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .ocl-sliders {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.7rem 1.15rem;
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
        }
        .ocl-control {
          min-width: 0;
        }
        .ocl-control[data-disabled="true"] {
          opacity: 0.45;
        }
        .ocl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.22rem;
        }
        .ocl-label {
          font-size: 0.79rem;
          font-weight: 600;
          color: var(--ink);
        }
        .ocl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.06rem 0.42rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .ocl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .ocl-opt-bar {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.4rem;
          padding: 0.6rem 0;
          border-bottom: 1px solid var(--line);
        }
        .ocl-opt-title {
          font-size: 0.75rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .ocl-opt-chip {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
          min-height: 34px;
          padding: 0.22rem 0.56rem;
          border-radius: 999px;
          border: 1px solid var(--line);
          background: var(--surface);
          color: var(--ink);
          font-size: 0.76rem;
          font-weight: 600;
          cursor: pointer;
          transition: opacity 140ms ease, border-color 140ms ease, background-color 140ms ease;
        }
        .ocl-opt-chip[data-on="false"] {
          opacity: 0.48;
          background: transparent;
          border-style: dashed;
          color: var(--muted);
        }
        .ocl-opt-chip[data-on="true"] {
          border-color: var(--border-strong);
        }
        .ocl-status-strip {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.4rem 0.9rem;
          padding: 0.5rem 0;
          font-size: 0.77rem;
          color: var(--muted);
          border-bottom: 1px solid var(--line);
        }
        .ocl-status-strong {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-weight: 600;
          color: var(--ink);
        }
        .ocl-status-strong sub {
          font-size: 0.78em;
          line-height: 0;
        }
        .ocl-swatch-svg {
          flex-shrink: 0;
          min-width: 20px;
          width: 20px;
          height: 8px;
          display: block;
        }
        .ocl-table-opt-cell {
          display: inline-flex;
          align-items: center;
          gap: 0.4rem;
          white-space: nowrap;
        }
        .ocl-opt-label-short,
        .ocl-th-short {
          display: none;
        }
        .ocl-alert {
          font-weight: 600;
          color: var(--warn);
        }
        .ocl-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.75rem;
          margin-top: 0.75rem;
        }
        .ocl-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.55rem 0.6rem 0.45rem;
          min-width: 0;
        }
        .ocl-panel-title {
          font-size: 0.76rem;
          font-weight: 700;
          color: var(--ink);
          margin-bottom: 0.3rem;
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
        }
        .ocl-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.69rem;
          font-weight: 500;
          color: var(--muted);
        }
        .ocl-svg {
          width: 100%;
          height: auto;
          display: block;
        }
        .ocl-axis-text {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 10px;
          fill: var(--muted);
        }
        .ocl-axis-title {
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 10.5px;
          font-weight: 600;
          fill: var(--muted);
        }
        .ocl-table-wrap {
          margin-top: 0.7rem;
          max-width: 100%;
          overflow-x: auto;
          -webkit-overflow-scrolling: touch;
        }
        .ocl-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 0.78rem;
        }
        .ocl-table th,
        .ocl-table td {
          text-align: left;
          padding: 0.38rem 0.55rem;
          border-bottom: 1px solid var(--line);
          white-space: nowrap;
        }
        .ocl-table th {
          font-size: 0.72rem;
          font-weight: 600;
          color: var(--muted);
        }
        .ocl-mono {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
        }
        .ocl-state-pill {
          display: inline-block;
          padding: 0.06rem 0.42rem;
          border-radius: 999px;
          font-size: 0.7rem;
          font-weight: 600;
          border: 1px solid transparent;
        }
        .ocl-state-pill[data-kind="ok"] {
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ok);
          border-color: var(--ok);
        }
        .ocl-state-pill[data-kind="warn"] {
          background: var(--warn-soft, transparent);
          color: var(--warn);
          border-color: var(--warn);
        }
        .ocl-state-pill[data-kind="mid"] {
          background: var(--surface);
          color: var(--muted);
          border-color: var(--line);
        }
        @media (max-width: 720px) {
          .ocl-sliders {
            grid-template-columns: 1fr;
            gap: 0.55rem;
          }
          .ocl-panels {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 520px) {
          .ocl-table-wrap {
            border: 1px solid var(--line);
            border-radius: 6px;
            background: var(--paper);
          }
          .ocl-table {
            font-size: 0.72rem;
          }
          .ocl-table th,
          .ocl-table td {
            padding: 0.34rem 0.36rem;
          }
          .ocl-table th {
            font-size: 0.68rem;
          }
          .ocl-table-opt-cell {
            gap: 0.32rem;
          }
          .ocl-opt-label-full,
          .ocl-th-full {
            display: none;
          }
          .ocl-opt-label-short,
          .ocl-th-short {
            display: inline;
          }
          .ocl-state-pill {
            padding: 0.05rem 0.32rem;
            font-size: 0.66rem;
          }
        }
        @media (max-width: 480px) {
          .ocl-btn,
          .ocl-opt-chip {
            min-height: 40px;
          }
        }
      `}</style>

      <div className="ocl-header">
        <div className="ocl-group" role="group" aria-label="Superfície de perda e presets">
          <button
            type="button"
            className="ocl-btn"
            data-active={surface === 'ill_conditioned'}
            onClick={() => setSurface('ill_conditioned')}
          >
            Vale mal condicionado
          </button>
          <button
            type="button"
            className="ocl-btn"
            data-active={surface === 'saddle'}
            onClick={() => setSurface('saddle')}
          >
            Ponto de sela
          </button>
          <button
            type="button"
            className="ocl-btn"
            aria-label="Preset com alto condicionamento onde GD diverge acima da taxa crítica"
            onClick={() => {
              setSurface('ill_conditioned');
              setKappa(50);
              setLr(0.05);
              setSteps(45);
            }}
          >
            GD instável (κ=50)
          </button>
        </div>
        <button type="button" className="ocl-btn ocl-btn--reset" onClick={handleReset}>
          Resetar
        </button>
      </div>

      <div className="ocl-sliders">
        <div className="ocl-control" data-disabled={surface === 'saddle'}>
          <div className="ocl-control-top">
            <label className="ocl-label" htmlFor={`${uid}-kappa`}>
              Condicionamento (κ)
            </label>
            <span className="ocl-pill">κ = {formatPt(kappa, 0)}</span>
          </div>
          <input
            id={`${uid}-kappa`}
            className="ocl-range"
            type="range"
            min={1}
            max={100}
            step={1}
            disabled={surface === 'saddle'}
            value={kappa}
            onChange={(e) => setKappa(Number(e.target.value))}
          />
        </div>

        <div className="ocl-control">
          <div className="ocl-control-top">
            <label className="ocl-label" htmlFor={`${uid}-lr`}>
              Taxa de aprendizado (η)
            </label>
            <span className="ocl-pill">η = {formatPt(lr, 3)}</span>
          </div>
          <input
            id={`${uid}-lr`}
            className="ocl-range"
            type="range"
            min={0.005}
            max={0.5}
            step={0.005}
            value={lr}
            onChange={(e) => setLr(Number(e.target.value))}
          />
        </div>

        <div className="ocl-control">
          <div className="ocl-control-top">
            <label className="ocl-label" htmlFor={`${uid}-steps`}>
              Iterações (T)
            </label>
            <span className="ocl-pill">T = {steps} passos</span>
          </div>
          <input
            id={`${uid}-steps`}
            className="ocl-range"
            type="range"
            min={10}
            max={120}
            step={5}
            value={steps}
            onChange={(e) => setSteps(Number(e.target.value))}
          />
        </div>
      </div>

      <div className="ocl-opt-bar" role="group" aria-label="Ativar ou ocultar otimizadores">
        <span className="ocl-opt-title">Otimizadores:</span>
        {OPTIMIZERS.map((opt) => (
          <button
            key={opt.id}
            type="button"
            className="ocl-opt-chip"
            data-on={enabled[opt.id]}
            aria-pressed={enabled[opt.id]}
            onClick={() => toggleOptimizer(opt.id)}
          >
            <svg
              width="20"
              height="8"
              viewBox="0 0 20 8"
              className="ocl-swatch-svg"
              style={{ flexShrink: 0, minWidth: '20px' }}
              aria-hidden="true"
            >
              <line
                x1="1"
                y1="4"
                x2="19"
                y2="4"
                stroke={opt.color}
                strokeWidth="2.4"
                strokeDasharray={opt.dash}
              />
            </svg>
            <span>{opt.shortLabel}</span>
          </button>
        ))}
      </div>

      <div className="ocl-status-strip" aria-live="polite">
        {surface === 'ill_conditioned' ? (
          <>
            <span>
              Taxa crítica teórica do GD:{' '}
              <span className="ocl-status-strong">
                η<sub>crit</sub> = 2/κ = {formatPt(gdEtaCrit, 3)}
              </span>{' '}
              (ótima: {formatPt(2 / (1 + kappa), 3)})
            </span>
            {gdUnstable ? (
              <span className="ocl-alert">
                η &gt; 2/κ: GD ultrapassa o limite de estabilidade e diverge!
              </span>
            ) : (
              <span>
                Início em <span className="ocl-status-strong">(−2,2; 1,4)</span> → mínimo em{' '}
                <span className="ocl-status-strong">(0; 0)</span>
              </span>
            )}
          </>
        ) : (
          <>
            <span>
              Sela em <span className="ocl-status-strong">(0; 0)</span> com autovalores{' '}
              <span className="ocl-status-strong">λ₁ = +1,0</span> e{' '}
              <span className="ocl-status-strong">λ₂ = −0,6</span>
            </span>
            <span>
              Mínimos em <span className="ocl-status-strong">(0; ±1,37)</span>, f* = −0,281
            </span>
          </>
        )}
      </div>

      <div className="ocl-panels">
        {/* Painel 1: Curvas de nível + trajetórias */}
        <div className="ocl-panel">
          <div className="ocl-panel-title">
            <span>Curvas de nível e trajetórias</span>
            <span className="ocl-panel-sub">
              {surface === 'ill_conditioned'
                ? `f = ½(x² + ${formatPt(kappa, 0)}y²)`
                : 'f = ½(x² − 0,6y²) + 0,08y⁴'}
            </span>
          </div>
          <svg
            className="ocl-svg"
            viewBox={`0 0 ${cw} ${ch}`}
            role="img"
            aria-label={`Curvas de nível e trajetórias dos otimizadores na superfície ${surface === 'ill_conditioned' ? `quadrática com kappa ${kappa}` : 'ponto de sela'}`}
          >
            <defs>
              <clipPath id={clipContourId}>
                <rect x={cPad.l} y={cPad.t} width={cPlotW} height={cPlotH} />
              </clipPath>
            </defs>

            {/* Eixos de origem */}
            <line
              x1={toContourX(0)}
              y1={cPad.t}
              x2={toContourX(0)}
              y2={cPad.t + cPlotH}
              stroke="var(--line)"
              strokeWidth={1}
              strokeDasharray="3 3"
            />
            <line
              x1={cPad.l}
              y1={toContourY(0)}
              x2={cPad.l + cPlotW}
              y2={toContourY(0)}
              stroke="var(--line)"
              strokeWidth={1}
              strokeDasharray="3 3"
            />

            {/* Contornos */}
            <g clipPath={`url(#${clipContourId})`}>
              {surface === 'ill_conditioned'
                ? quadraticEllipseLevels.map((lvl, idx) => {
                    const rxData = Math.sqrt(2 * lvl);
                    const ryData = Math.sqrt((2 * lvl) / kappa);
                    const rxPx = (rxData / (cfg.xDomain[1] - cfg.xDomain[0])) * cPlotW;
                    const ryPx = (ryData / (cfg.yDomain[1] - cfg.yDomain[0])) * cPlotH;
                    return (
                      <ellipse
                        key={`el-${idx}`}
                        cx={toContourX(0)}
                        cy={toContourY(0)}
                        rx={rxPx}
                        ry={ryPx}
                        fill="none"
                        stroke="var(--border-strong)"
                        strokeOpacity={0.34}
                        strokeWidth={1}
                      />
                    );
                  })
                : saddleContours.map((grp) => (
                    <g key={`sc-${grp.level}`}>
                      {grp.segments.map((seg, sIdx) => (
                        <line
                          key={sIdx}
                          x1={toContourX(seg.x1)}
                          y1={toContourY(seg.y1)}
                          x2={toContourX(seg.x2)}
                          y2={toContourY(seg.y2)}
                          stroke={grp.level === 0 ? 'var(--warn)' : 'var(--border-strong)'}
                          strokeOpacity={grp.level === 0 ? 0.55 : 0.34}
                          strokeWidth={grp.level === 0 ? 1.25 : 0.95}
                          strokeDasharray={grp.level === 0 ? '4 3' : undefined}
                        />
                      ))}
                    </g>
                  ))}

              {/* Trajetórias dos otimizadores */}
              {trajectories.map(({ meta, result }) => {
                const pathD = result.points
                  .map(
                    (pt, idx) =>
                      `${idx === 0 ? 'M' : 'L'}${toContourX(pt.x).toFixed(2)},${toContourY(pt.y).toFixed(2)}`,
                  )
                  .join(' ');
                const lastPt = result.points[result.points.length - 1];
                return (
                  <g key={meta.id}>
                    <path
                      d={pathD}
                      fill="none"
                      stroke={meta.color}
                      strokeWidth={2.2}
                      strokeDasharray={meta.dash}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                    <circle
                      cx={toContourX(lastPt.x)}
                      cy={toContourY(lastPt.y)}
                      r={3.5}
                      fill={meta.color}
                      stroke="var(--paper)"
                      strokeWidth={1.3}
                    />
                  </g>
                );
              })}

              {/* Marcadores de mínimo e ponto de sela */}
              {cfg.minima.map((m, idx) => {
                const mx = toContourX(m.x);
                const my = toContourY(m.y);
                return (
                  <g key={`min-${idx}`}>
                    <line
                      x1={mx - 4.5}
                      y1={my - 4.5}
                      x2={mx + 4.5}
                      y2={my + 4.5}
                      stroke="var(--ok)"
                      strokeWidth={2}
                    />
                    <line
                      x1={mx - 4.5}
                      y1={my + 4.5}
                      x2={mx + 4.5}
                      y2={my - 4.5}
                      stroke="var(--ok)"
                      strokeWidth={2}
                    />
                  </g>
                );
              })}

              {surface === 'saddle' && (
                <circle
                  cx={toContourX(0)}
                  cy={toContourY(0)}
                  r={4.2}
                  fill="var(--paper)"
                  stroke="var(--warn)"
                  strokeWidth={2}
                />
              )}

              {/* Ponto inicial x0 */}
              <circle
                cx={toContourX(cfg.start.x)}
                cy={toContourY(cfg.start.y)}
                r={4.5}
                fill="var(--ink)"
                stroke="var(--paper)"
                strokeWidth={1.5}
              />
            </g>

            {/* Moldura e ticks */}
            <rect
              x={cPad.l}
              y={cPad.t}
              width={cPlotW}
              height={cPlotH}
              fill="none"
              stroke="var(--border-strong)"
              strokeWidth={1.1}
            />

            {[-2, -1, 0, 1, 2].map((xt) => (
              <text
                key={`cx-${xt}`}
                x={toContourX(xt)}
                y={cPad.t + cPlotH + 15}
                textAnchor="middle"
                className="ocl-axis-text"
              >
                {xt}
              </text>
            ))}
            {[-2, -1, 0, 1, 2].map((yt) => (
              <text
                key={`cy-${yt}`}
                x={cPad.l - 7}
                y={toContourY(yt) + 3.5}
                textAnchor="end"
                className="ocl-axis-text"
              >
                {yt}
              </text>
            ))}

            <text x={cPad.l + cPlotW / 2} y={ch - 5} textAnchor="middle" className="ocl-axis-title">
              Parâmetro x
            </text>
            <text
              x={13}
              y={cPad.t + cPlotH / 2}
              textAnchor="middle"
              transform={`rotate(-90 13 ${cPad.t + cPlotH / 2})`}
              className="ocl-axis-title"
            >
              Parâmetro y
            </text>
          </svg>
        </div>

        {/* Painel 2: Convergência log10(f - f*) */}
        <div className="ocl-panel">
          <div className="ocl-panel-title">
            <span>Convergência da perda</span>
            <span className="ocl-panel-sub">log₁₀(f(xₜ) − f* + 10⁻⁸)</span>
          </div>
          <svg
            className="ocl-svg"
            viewBox={`0 0 ${lw} ${lh}`}
            role="img"
            aria-label="Evolução logarítmica da distância ao mínimo da perda por iteração para cada otimizador ativo"
          >
            <defs>
              <clipPath id={clipLossId}>
                <rect x={lPad.l} y={lPad.t} width={lPlotW} height={lPlotH} />
              </clipPath>
            </defs>

            {/* Grade horizontal */}
            {lossYTicks.map((yt) => {
              const py = toLossY(yt);
              return (
                <g key={`ly-${yt}`}>
                  <line
                    x1={lPad.l}
                    y1={py}
                    x2={lPad.l + lPlotW}
                    y2={py}
                    stroke="var(--line)"
                    strokeWidth={0.85}
                    strokeDasharray="3 3"
                  />
                  <text x={lPad.l - 7} y={py + 3.5} textAnchor="end" className="ocl-axis-text">
                    {yt}
                  </text>
                </g>
              );
            })}

            {/* Grade vertical */}
            {[0, 0.25, 0.5, 0.75, 1].map((frac, idx) => {
              const iter = Math.round(frac * steps);
              const px = toLossX(iter);
              return (
                <g key={`lx-${idx}`}>
                  <line
                    x1={px}
                    y1={lPad.t}
                    x2={px}
                    y2={lPad.t + lPlotH}
                    stroke="var(--line)"
                    strokeWidth={0.85}
                    strokeDasharray="3 3"
                  />
                  <text
                    x={px}
                    y={lPad.t + lPlotH + 15}
                    textAnchor="middle"
                    className="ocl-axis-text"
                  >
                    {iter}
                  </text>
                </g>
              );
            })}

            {/* Curvas de perda */}
            <g clipPath={`url(#${clipLossId})`}>
              {trajectories.map(({ meta, result }) => {
                const pathD = result.logGap
                  .map(
                    (val, idx) =>
                      `${idx === 0 ? 'M' : 'L'}${toLossX(idx).toFixed(2)},${toLossY(val).toFixed(2)}`,
                  )
                  .join(' ');
                const lastIdx = result.logGap.length - 1;
                return (
                  <g key={`loss-${meta.id}`}>
                    <path
                      d={pathD}
                      fill="none"
                      stroke={meta.color}
                      strokeWidth={2.2}
                      strokeDasharray={meta.dash}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                    <circle
                      cx={toLossX(lastIdx)}
                      cy={toLossY(result.logGap[lastIdx])}
                      r={3.2}
                      fill={meta.color}
                    />
                  </g>
                );
              })}
            </g>

            {/* Moldura */}
            <rect
              x={lPad.l}
              y={lPad.t}
              width={lPlotW}
              height={lPlotH}
              fill="none"
              stroke="var(--border-strong)"
              strokeWidth={1.1}
            />

            <text x={lPad.l + lPlotW / 2} y={lh - 5} textAnchor="middle" className="ocl-axis-title">
              Iteração t
            </text>
            <text
              x={14}
              y={lPad.t + lPlotH / 2}
              textAnchor="middle"
              transform={`rotate(-90 14 ${lPad.t + lPlotH / 2})`}
              className="ocl-axis-title"
            >
              log₁₀(f − f*)
            </text>
          </svg>
        </div>
      </div>

      {/* Tabela resumo dos otimizadores ativos */}
      <div className="ocl-table-wrap" aria-live="polite">
        <table className="ocl-table">
          <thead>
            <tr>
              <th>Otimizador</th>
              <th>
                <span className="ocl-th-full">Posição final (x, y)</span>
                <span className="ocl-th-short">Final (x, y)</span>
              </th>
              <th>
                <span className="ocl-th-full">Excesso f(xₜ) − f*</span>
                <span className="ocl-th-short">f(xₜ) − f*</span>
              </th>
              <th>Estado</th>
            </tr>
          </thead>
          <tbody>
            {trajectories.map(({ meta, result }) => {
              const lastPt = result.points[result.points.length - 1];
              const stateKind = result.diverged
                ? 'warn'
                : result.finalGap < 0.01
                  ? 'ok'
                  : 'mid';
              const stateLabel = result.diverged
                ? `Divergiu! (t = ${result.divergedStep})`
                : result.finalGap < 0.01
                  ? 'Convergiu'
                  : 'Em progresso';
              return (
                <tr key={meta.id}>
                  <td>
                    <span className="ocl-table-opt-cell">
                      <svg
                        width="20"
                        height="8"
                        viewBox="0 0 20 8"
                        className="ocl-swatch-svg"
                        style={{ flexShrink: 0, minWidth: '20px' }}
                        aria-hidden="true"
                      >
                        <line
                          x1="1"
                          y1="4"
                          x2="19"
                          y2="4"
                          stroke={meta.color}
                          strokeWidth="2.4"
                          strokeDasharray={meta.dash}
                        />
                      </svg>
                      <span className="ocl-opt-label-full">{meta.label}</span>
                      <span className="ocl-opt-label-short">{meta.shortLabel}</span>
                    </span>
                  </td>
                  <td className="ocl-mono">
                    {result.diverged
                      ? 'fora do domínio'
                      : `(${formatPt(lastPt.x, 2)}; ${formatPt(lastPt.y, 2)})`}
                  </td>
                  <td className="ocl-mono">
                    {result.diverged ? '> 10²' : formatGapPt(result.finalGap)}
                  </td>
                  <td>
                    <span className="ocl-state-pill" data-kind={stateKind}>
                      {stateLabel}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export const optimizerContourLabWidget: WidgetDefinition<OptimizerContourProps> = {
  id: 'optimizer-contour-lab',
  bookSlug: 'fundamentos-dl-mlp',
  kind: 'interactive_lab',
  title: 'Trajetórias de otimizadores 2D em vales mal condicionados e pontos de sela',
  propsSchema: optimizerContourPropsSchema,
  defaultProps: OPTIMIZER_CONTOUR_DEFAULT_PROPS,
  Component: OptimizerContourLabComponent,
};

export default optimizerContourLabWidget;
