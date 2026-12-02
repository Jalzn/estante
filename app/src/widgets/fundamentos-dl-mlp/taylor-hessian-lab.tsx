import { useEffect, useId, useMemo, useState } from 'react';
import type { MouseEvent } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const taylorHessianPropsSchema = z
  .object({
    surface: z.enum(['bowl', 'saddle', 'nonconvex']).default('nonconvex'),
    x0: z.number().min(-2).max(2).default(0.8),
    y0: z.number().min(-2).max(2).default(0.6),
    showQuadratic: z.boolean().default(true),
  })
  .strict();

export type TaylorHessianProps = z.infer<typeof taylorHessianPropsSchema>;
export type TaylorSurfaceId = TaylorHessianProps['surface'];
type SliceMode = 'auto' | 'v1' | 'v2';

export const TAYLOR_HESSIAN_DEFAULT_PROPS: TaylorHessianProps = {
  surface: 'nonconvex',
  x0: 0.8,
  y0: 0.6,
  showQuadratic: true,
};

interface Vec2 {
  x: number;
  y: number;
}

export interface LocalCalculusInfo {
  f0: number;
  grad: Vec2;
  gradNorm: number;
  hxx: number;
  hxy: number;
  hyy: number;
  lambda1: number;
  lambda2: number;
  v1: Vec2;
  v2: Vec2;
  classification:
    | 'Convexa localmente (H ≻ 0)'
    | 'Côncava localmente (H ≺ 0)'
    | 'Curvatura mista / sela (λ₁ > 0 > λ₂)'
    | 'Curvatura degenerada';
  classTone: 'ok' | 'warn' | 'mixed' | 'neutral';
  localL: number;
}

const SURFACES: { id: TaylorSurfaceId; label: string; formula: string }[] = [
  { id: 'bowl', label: 'Convexa', formula: 'f(x, y) = 0,5x² + 1,4y² + 0,35xy' },
  { id: 'saddle', label: 'Sela', formula: 'f(x, y) = 0,7(x² − y²) + 0,15(x⁴ + y⁴)' },
  {
    id: 'nonconvex',
    label: 'Não convexa',
    formula: 'f(x, y) = 0,35(x² + y²) + 0,6 cos(1,5x) cos(1,5y)',
  },
];

const POINT_PRESETS: Record<
  TaylorSurfaceId,
  { id: string; label: string; x0: number; y0: number }[]
> = {
  bowl: [
    { id: 'min', label: 'Perto de mínimo', x0: 0.15, y0: -0.1 },
    { id: 'saddle', label: 'Perto de sela', x0: 0.0, y0: 0.0 },
    { id: 'slope', label: 'Região inclinada', x0: 1.15, y0: 0.85 },
  ],
  saddle: [
    { id: 'min', label: 'Perto de mínimo', x0: 0.05, y0: 1.5 },
    { id: 'saddle', label: 'Perto de sela', x0: 0.1, y0: 0.15 },
    { id: 'slope', label: 'Região inclinada', x0: 1.05, y0: 0.65 },
  ],
  nonconvex: [
    { id: 'min', label: 'Perto de mínimo', x0: 1.25, y0: 0.0 },
    { id: 'saddle', label: 'Perto de sela', x0: 1.05, y0: 1.05 },
    { id: 'slope', label: 'Região inclinada', x0: 0.8, y0: 0.6 },
  ],
};

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function evalTaylorSurface(surface: TaylorSurfaceId, x: number, y: number): number {
  if (surface === 'bowl') {
    return 0.5 * x * x + 1.4 * y * y + 0.35 * x * y;
  }
  if (surface === 'saddle') {
    const x2 = x * x;
    const y2 = y * y;
    return 0.7 * x2 - 0.7 * y2 + 0.15 * x2 * x2 + 0.15 * y2 * y2;
  }
  return 0.35 * (x * x + y * y) + 0.6 * Math.cos(1.5 * x) * Math.cos(1.5 * y);
}

/**
 * Calcula valor, gradiente, Hessiana simétrica 2x2 e autodecomposição analítica exata em (x0, y0).
 */
export function evaluateLocalCalculus(
  surface: TaylorSurfaceId,
  x0: number,
  y0: number,
): LocalCalculusInfo {
  const f0 = evalTaylorSurface(surface, x0, y0);
  let gx: number;
  let gy: number;
  let hxx: number;
  let hxy: number;
  let hyy: number;

  if (surface === 'bowl') {
    gx = x0 + 0.35 * y0;
    gy = 2.8 * y0 + 0.35 * x0;
    hxx = 1.0;
    hxy = 0.35;
    hyy = 2.8;
  } else if (surface === 'saddle') {
    gx = 1.4 * x0 + 0.6 * x0 * x0 * x0;
    gy = -1.4 * y0 + 0.6 * y0 * y0 * y0;
    hxx = 1.4 + 1.8 * x0 * x0;
    hxy = 0.0;
    hyy = -1.4 + 1.8 * y0 * y0;
  } else {
    const cx = Math.cos(1.5 * x0);
    const sx = Math.sin(1.5 * x0);
    const cy = Math.cos(1.5 * y0);
    const sy = Math.sin(1.5 * y0);
    gx = 0.7 * x0 - 0.9 * sx * cy;
    gy = 0.7 * y0 - 0.9 * cx * sy;
    hxx = 0.7 - 1.35 * cx * cy;
    hyy = 0.7 - 1.35 * cx * cy;
    hxy = 1.35 * sx * sy;
  }

  const trace = hxx + hyy;
  const diff = hxx - hyy;
  const disc = Math.hypot(diff, 2 * hxy);
  const lambda1 = 0.5 * (trace + disc);
  const lambda2 = 0.5 * (trace - disc);

  let v1: Vec2;
  let v2: Vec2;
  if (disc < 1e-10) {
    v1 = { x: 1, y: 0 };
    v2 = { x: 0, y: 1 };
  } else {
    const theta = 0.5 * Math.atan2(2 * hxy, diff);
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    v1 = { x: c, y: s };
    v2 = { x: -s, y: c };
  }

  const eps = 1e-3;
  let classification: LocalCalculusInfo['classification'];
  let classTone: LocalCalculusInfo['classTone'];
  if (lambda2 > eps) {
    classification = 'Convexa localmente (H ≻ 0)';
    classTone = 'ok';
  } else if (lambda1 < -eps) {
    classification = 'Côncava localmente (H ≺ 0)';
    classTone = 'warn';
  } else if (lambda1 > eps && lambda2 < -eps) {
    classification = 'Curvatura mista / sela (λ₁ > 0 > λ₂)';
    classTone = 'mixed';
  } else {
    classification = 'Curvatura degenerada';
    classTone = 'neutral';
  }

  return {
    f0,
    grad: { x: gx, y: gy },
    gradNorm: Math.hypot(gx, gy),
    hxx,
    hxy,
    hyy,
    lambda1,
    lambda2,
    v1,
    v2,
    classification,
    classTone,
    localL: Math.max(Math.abs(lambda1), Math.abs(lambda2)),
  };
}

function evalQuadraticTaylor(
  local: LocalCalculusInfo,
  x0: number,
  y0: number,
  x: number,
  y: number,
): number {
  const dx = x - x0;
  const dy = y - y0;
  return (
    local.f0 +
    local.grad.x * dx +
    local.grad.y * dy +
    0.5 * (local.hxx * dx * dx + 2 * local.hxy * dx * dy + local.hyy * dy * dy)
  );
}

/**
 * Marching squares em grade N×N retornando um caminho SVG compacto por curva de nível.
 */
function buildContourPaths(
  fn: (x: number, y: number) => number,
  domain: [number, number],
  levels: number[],
  gridN: number,
  toSvgX: (x: number) => number,
  toSvgY: (y: number) => number,
): { level: number; d: string }[] {
  const [lo, hi] = domain;
  const step = (hi - lo) / gridN;
  const values: number[][] = [];
  for (let j = 0; j <= gridN; j += 1) {
    const y = lo + j * step;
    const row: number[] = [];
    for (let i = 0; i <= gridN; i += 1) {
      const x = lo + i * step;
      row.push(fn(x, y));
    }
    values.push(row);
  }

  const interp = (a: number, b: number, va: number, vb: number, lvl: number): number => {
    const denom = vb - va;
    if (Math.abs(denom) < 1e-12) return 0.5 * (a + b);
    const t = clamp((lvl - va) / denom, 0, 1);
    return a + t * (b - a);
  };

  return levels.map((level) => {
    const parts: string[] = [];
    for (let j = 0; j < gridN; j += 1) {
      const y0 = lo + j * step;
      const y1 = y0 + step;
      for (let i = 0; i < gridN; i += 1) {
        const x0 = lo + i * step;
        const x1 = x0 + step;

        const v00 = values[j][i];
        const v10 = values[j][i + 1];
        const v11 = values[j + 1][i + 1];
        const v01 = values[j + 1][i];

        const pts: Vec2[] = [];
        if ((v00 < level) !== (v10 < level)) {
          pts.push({ x: interp(x0, x1, v00, v10, level), y: y0 });
        }
        if ((v10 < level) !== (v11 < level)) {
          pts.push({ x: x1, y: interp(y0, y1, v10, v11, level) });
        }
        if ((v01 < level) !== (v11 < level)) {
          pts.push({ x: interp(x0, x1, v01, v11, level), y: y1 });
        }
        if ((v00 < level) !== (v01 < level)) {
          pts.push({ x: x0, y: interp(y0, y1, v00, v01, level) });
        }

        if (pts.length === 2) {
          parts.push(
            `M${toSvgX(pts[0].x).toFixed(1)},${toSvgY(pts[0].y).toFixed(1)}L${toSvgX(pts[1].x).toFixed(1)},${toSvgY(pts[1].y).toFixed(1)}`,
          );
        } else if (pts.length === 4) {
          parts.push(
            `M${toSvgX(pts[0].x).toFixed(1)},${toSvgY(pts[0].y).toFixed(1)}L${toSvgX(pts[1].x).toFixed(1)},${toSvgY(pts[1].y).toFixed(1)}`,
            `M${toSvgX(pts[2].x).toFixed(1)},${toSvgY(pts[2].y).toFixed(1)}L${toSvgX(pts[3].x).toFixed(1)},${toSvgY(pts[3].y).toFixed(1)}`,
          );
        }
      }
    }
    return { level, d: parts.join(' ') };
  });
}

function getSurfaceContourLevels(surface: TaylorSurfaceId): number[] {
  if (surface === 'bowl') {
    return [0.15, 0.45, 0.9, 1.5, 2.3, 3.4, 4.8, 6.5, 8.5];
  }
  if (surface === 'saddle') {
    return [-0.75, -0.55, -0.35, -0.15, 0.0, 0.25, 0.65, 1.25, 2.1, 3.3];
  }
  return [-0.08, 0.14, 0.36, 0.58, 0.85, 1.18, 1.58, 2.05, 2.65];
}

function TaylorHessianLabComponent(props: TaylorHessianProps) {
  const uid = useId();
  const [surface, setSurface] = useState<TaylorSurfaceId>(props.surface);
  const [x0, setX0] = useState<number>(props.x0);
  const [y0, setY0] = useState<number>(props.y0);
  const [showQuadratic, setShowQuadratic] = useState<boolean>(props.showQuadratic);
  const [sliceMode, setSliceMode] = useState<SliceMode>('auto');

  useEffect(() => {
    setSurface(props.surface);
    setX0(props.x0);
    setY0(props.y0);
    setShowQuadratic(props.showQuadratic);
  }, [props.surface, props.x0, props.y0, props.showQuadratic]);

  const local = useMemo(() => evaluateLocalCalculus(surface, x0, y0), [surface, x0, y0]);

  // Geometria do painel 2D (esquerdo)
  const size2D = 320;
  const pad2D = 26;
  const extent2D = 2.35;
  const scale2D = (size2D - 2 * pad2D) / (2 * extent2D);
  const to2DX = (x: number) => size2D / 2 + x * scale2D;
  const to2DY = (y: number) => size2D / 2 - y * scale2D;

  // Curvas de nível de f(x, y) — só recalcula quando muda a superfície
  const surfaceContours = useMemo(
    () =>
      buildContourPaths(
        (x, y) => evalTaylorSurface(surface, x, y),
        [-extent2D, extent2D],
        getSurfaceContourLevels(surface),
        40,
        to2DX,
        to2DY,
      ),
    [surface],
  );

  // Curvas de nível da aproximação quadrática q2(x, y) centradas em f(x0)
  const quadraticContours = useMemo(() => {
    if (!showQuadratic) return [];
    const delta = Math.max(0.22, Math.min(1.4, 0.32 * local.gradNorm + 0.16 * local.localL));
    const levels = [
      local.f0 - 2.2 * delta,
      local.f0 - 1.1 * delta,
      local.f0 - 0.4 * delta,
      local.f0,
      local.f0 + 0.4 * delta,
      local.f0 + 1.1 * delta,
      local.f0 + 2.2 * delta,
    ];
    return buildContourPaths(
      (x, y) => evalQuadraticTaylor(local, x0, y0, x, y),
      [-extent2D, extent2D],
      levels,
      40,
      to2DX,
      to2DY,
    );
  }, [showQuadratic, local, x0, y0]);

  // Direção do corte 1D
  const sliceInfo = useMemo(() => {
    const useDescent = sliceMode === 'auto' && local.gradNorm > 0.08;
    let dir: Vec2;
    let label: string;
    if (useDescent) {
      dir = { x: -local.grad.x / local.gradNorm, y: -local.grad.y / local.gradNorm };
      label = 'd = −∇f / ‖∇f‖₂';
    } else if (sliceMode === 'v2') {
      dir = local.v2;
      label = 'd = v₂ (autovetor λ₂)';
    } else {
      dir = local.v1;
      label = sliceMode === 'auto' ? 'd = v₁ (ponto crítico)' : 'd = v₁ (autovetor λ₁)';
    }

    const slope = local.grad.x * dir.x + local.grad.y * dir.y;
    const curvature =
      local.hxx * dir.x * dir.x + 2 * local.hxy * dir.x * dir.y + local.hyy * dir.y * dir.y;

    const tMin = -1.2;
    const tMax = 1.2;
    const samples = 96;
    const fPts: { t: number; v: number }[] = [];
    const q1Pts: { t: number; v: number }[] = [];
    const q2Pts: { t: number; v: number }[] = [];

    let yMin = local.f0;
    let yMax = local.f0;

    for (let i = 0; i <= samples; i += 1) {
      const t = tMin + (i / samples) * (tMax - tMin);
      const px = x0 + t * dir.x;
      const py = y0 + t * dir.y;
      const fv = evalTaylorSurface(surface, px, py);
      const q1v = local.f0 + slope * t;
      const q2v = q1v + 0.5 * curvature * t * t;
      fPts.push({ t, v: fv });
      q1Pts.push({ t, v: q1v });
      q2Pts.push({ t, v: q2v });

      yMin = Math.min(yMin, fv);
      yMax = Math.max(yMax, fv);
      if (Math.abs(t) <= 0.85) {
        yMin = Math.min(yMin, q2v);
        yMax = Math.max(yMax, q2v);
      }
    }

    const span = Math.max(0.8, yMax - yMin);
    const padY = span * 0.16;
    const plotYMin = yMin - padY;
    const plotYMax = yMax + padY;

    // Passo quadrático ótimo na direção de descida (quando curvatura > 0)
    const newtonStep = slope < -0.05 && curvature > 0.05 ? -slope / curvature : null;
    const validNewtonStep =
      newtonStep !== null && newtonStep > 0.04 && newtonStep <= tMax - 0.04 ? newtonStep : null;

    // Verificação local do Lema da Descida com passo eta = 1 / L_loc
    const safeL = Math.max(0.1, local.localL);
    const descentEta = 1 / safeL;
    const nextX = x0 - descentEta * local.grad.x;
    const nextY = y0 - descentEta * local.grad.y;
    const fNext = evalTaylorSurface(surface, nextX, nextY);
    const descentDelta = fNext - local.f0;
    const upperBoundDelta = -0.5 * descentEta * local.gradNorm * local.gradNorm;

    return {
      dir,
      label,
      slope,
      curvature,
      tMin,
      tMax,
      fPts,
      q1Pts,
      q2Pts,
      plotYMin,
      plotYMax,
      validNewtonStep,
      descentEta,
      descentDelta,
      upperBoundDelta,
    };
  }, [sliceMode, local, surface, x0, y0]);

  // Geometria do painel 1D (direito)
  const width1D = 320;
  const height1D = 320;
  const padL = 42;
  const padR = 16;
  const padT = 22;
  const padB = 34;
  const plotW = width1D - padL - padR;
  const plotH = height1D - padT - padB;

  const to1DX = (t: number) =>
    padL + ((t - sliceInfo.tMin) / (sliceInfo.tMax - sliceInfo.tMin)) * plotW;
  const to1DY = (v: number) => {
    const frac = (v - sliceInfo.plotYMin) / (sliceInfo.plotYMax - sliceInfo.plotYMin);
    return padT + plotH - frac * plotH;
  };

  const toPath1D = (pts: { t: number; v: number }[]) =>
    pts
      .map(
        (p, idx) =>
          `${idx === 0 ? 'M' : 'L'}${to1DX(p.t).toFixed(1)},${to1DY(p.v).toFixed(1)}`,
      )
      .join(' ');

  const fPath1D = useMemo(() => toPath1D(sliceInfo.fPts), [sliceInfo]);
  const q1Path1D = useMemo(() => toPath1D(sliceInfo.q1Pts), [sliceInfo]);
  const q2Path1D = useMemo(() => toPath1D(sliceInfo.q2Pts), [sliceInfo]);

  // Vetores locais em 2D a partir de (x0, y0)
  const eigLen = 0.62;
  const gradDrawLen = local.gradNorm > 0.04 ? clamp(local.gradNorm * 0.42, 0.25, 0.95) : 0;
  const negGradEnd: Vec2 | null =
    gradDrawLen > 0
      ? {
          x: x0 - (local.grad.x / local.gradNorm) * gradDrawLen,
          y: y0 - (local.grad.y / local.gradNorm) * gradDrawLen,
        }
      : null;

  const handleSvgClick = (e: MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const svgX = ((e.clientX - rect.left) / rect.width) * size2D;
    const svgY = ((e.clientY - rect.top) / rect.height) * size2D;
    const wx = (svgX - size2D / 2) / scale2D;
    const wy = (size2D / 2 - svgY) / scale2D;
    const snappedX = Math.round(clamp(wx, -2, 2) * 20) / 20;
    const snappedY = Math.round(clamp(wy, -2, 2) * 20) / 20;
    setX0(snappedX);
    setY0(snappedY);
  };

  const handleSurfaceChange = (next: TaylorSurfaceId) => {
    setSurface(next);
    const defaultPt = POINT_PRESETS[next][2];
    setX0(defaultPt.x0);
    setY0(defaultPt.y0);
  };

  const handleReset = () => {
    setSurface(props.surface);
    setX0(props.x0);
    setY0(props.y0);
    setShowQuadratic(props.showQuadratic);
    setSliceMode('auto');
  };

  const activeSurfaceMeta = SURFACES.find((s) => s.id === surface) ?? SURFACES[2];
  const yTicks1D = [
    sliceInfo.plotYMin + 0.15 * (sliceInfo.plotYMax - sliceInfo.plotYMin),
    0.5 * (sliceInfo.plotYMin + sliceInfo.plotYMax),
    sliceInfo.plotYMax - 0.15 * (sliceInfo.plotYMax - sliceInfo.plotYMin),
  ];

  return (
    <div
      className="thl-root"
      role="region"
      aria-label="Laboratório interativo de expansão de Taylor de segunda ordem, Hessiana e Lema da Descida"
    >
      <style>{`
        .thl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .thl-toolbar {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .thl-btn-group {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .thl-group-tag {
          font-size: 0.72rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .thl-btn {
          min-height: 36px;
          padding: 0.28rem 0.62rem;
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
        .thl-btn--sm {
          min-height: 30px;
          padding: 0.18rem 0.48rem;
          font-size: 0.72rem;
        }
        .thl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .thl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .thl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .thl-btn:focus-visible,
        .thl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .thl-controls-bar {
          display: grid;
          grid-template-columns: minmax(0, 1fr) auto;
          align-items: center;
          gap: 0.75rem 1.15rem;
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
        }
        .thl-sliders-wrap {
          display: flex;
          flex-direction: column;
          gap: 0.55rem;
          min-width: 0;
        }
        .thl-sliders {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.55rem 1rem;
        }
        .thl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.12rem;
        }
        .thl-label {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--ink);
        }
        .thl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.05rem 0.4rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .thl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 22px;
          display: block;
        }
        .thl-hessian-card {
          display: flex;
          flex-direction: column;
          gap: 0.3rem;
          padding: 0.5rem 0.7rem;
          border-radius: 8px;
          background: var(--surface);
          border: 1px solid var(--line);
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.78rem;
          color: var(--ink);
          white-space: nowrap;
        }
        .thl-hessian-row {
          display: flex;
          align-items: center;
          gap: 0.45rem;
        }
        .thl-mat {
          display: grid;
          grid-template-columns: repeat(2, minmax(3.1rem, auto));
          gap: 0.2rem 0.55rem;
          padding: 0.18rem 0.4rem;
          border-left: 2px solid var(--border-strong);
          border-right: 2px solid var(--border-strong);
          border-radius: 4px;
          text-align: right;
        }
        .thl-formula-note {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .thl-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.9rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .thl-panel {
          display: flex;
          flex-direction: column;
          gap: 0.42rem;
          padding: 0.65rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .thl-panel-head {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 0.4rem;
          flex-wrap: wrap;
        }
        .thl-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .thl-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.71rem;
          color: var(--muted);
        }
        .thl-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .thl-svg--clickable {
          cursor: crosshair;
        }
        .thl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.38rem 0.8rem;
          font-size: 0.72rem;
          color: var(--muted);
          padding-top: 0.1rem;
        }
        .thl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.32rem;
        }
        .thl-swatch {
          width: 17px;
          height: 0;
          border-top: 2.4px solid var(--accent);
          display: inline-block;
        }
        .thl-swatch--q2 {
          border-top-color: var(--chart-2, #b85000);
          border-top-style: dashed;
        }
        .thl-swatch--q1 {
          border-top-color: var(--muted);
          border-top-style: dotted;
        }
        .thl-swatch--v1 {
          border-top-color: var(--chart-1, #006ba4);
        }
        .thl-swatch--v2 {
          border-top-color: var(--chart-3, #007556);
          border-top-style: dashed;
        }
        .thl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding-top: 0.7rem;
          gap: 0.55rem 0;
        }
        .thl-metric {
          padding: 0 0.7rem;
          min-width: 0;
        }
        .thl-metric:first-child { padding-left: 0; }
        .thl-metric:last-child { padding-right: 0; }
        .thl-metric + .thl-metric { border-left: 1px solid var(--line); }
        .thl-metric-label {
          font-size: 0.72rem;
          font-weight: 500;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .thl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.92rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .thl-metric-value--ok { color: var(--ok); }
        .thl-metric-value--warn { color: var(--warn); }
        .thl-metric-value--mixed { color: var(--chart-2, #b85000); }
        .thl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.14rem;
          line-height: 1.25;
        }
        @media (max-width: 760px) {
          .thl-controls-bar {
            grid-template-columns: 1fr;
          }
          .thl-hessian-card {
            justify-self: start;
          }
          .thl-panels {
            grid-template-columns: 1fr;
          }
          .thl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.7rem;
          }
          .thl-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
        }
        @media (max-width: 520px) {
          .thl-sliders {
            grid-template-columns: 1fr;
          }
          .thl-btn {
            min-height: 44px;
            padding: 0.38rem 0.68rem;
          }
          .thl-btn--sm {
            min-height: 36px;
          }
        }
      `}</style>

      {/* Barra superior: seletor de superfície + toggle Taylor + reset */}
      <div className="thl-toolbar">
        <div className="thl-btn-group" role="group" aria-label="Escolha da superfície bidimensional">
          <span className="thl-group-tag">Superfície:</span>
          {SURFACES.map((s) => (
            <button
              key={s.id}
              type="button"
              className="thl-btn"
              data-active={surface === s.id}
              onClick={() => handleSurfaceChange(s.id)}
            >
              {s.label}
            </button>
          ))}
        </div>

        <div className="thl-btn-group">
          <button
            type="button"
            className="thl-btn"
            data-active={showQuadratic}
            aria-pressed={showQuadratic}
            onClick={() => setShowQuadratic((v) => !v)}
          >
            Exibir Taylor 2.ª ordem
          </button>
          <button type="button" className="thl-btn thl-btn--reset" onClick={handleReset}>
            Resetar
          </button>
        </div>
      </div>

      {/* Controles do ponto de expansão + presets + matriz Hessiana */}
      <div className="thl-controls-bar">
        <div className="thl-sliders-wrap">
          <div className="thl-btn-group" role="group" aria-label="Pontos pré-definidos de expansão">
            <span className="thl-group-tag">Ponto x₀:</span>
            {POINT_PRESETS[surface].map((p) => {
              const active = Math.abs(x0 - p.x0) < 0.03 && Math.abs(y0 - p.y0) < 0.03;
              return (
                <button
                  key={p.id}
                  type="button"
                  className="thl-btn thl-btn--sm"
                  data-active={active}
                  onClick={() => {
                    setX0(p.x0);
                    setY0(p.y0);
                  }}
                >
                  {p.label}
                </button>
              );
            })}
          </div>

          <div className="thl-sliders">
            <div>
              <div className="thl-control-top">
                <label className="thl-label" htmlFor={`${uid}-x0`}>
                  x₀ (coordenada horizontal)
                </label>
                <span className="thl-pill">{formatPt(x0, 2)}</span>
              </div>
              <input
                id={`${uid}-x0`}
                className="thl-range"
                type="range"
                min={-2}
                max={2}
                step={0.05}
                value={x0}
                aria-label="Coordenada x0 do ponto de expansão"
                onChange={(e) => setX0(Number(e.target.value))}
              />
            </div>

            <div>
              <div className="thl-control-top">
                <label className="thl-label" htmlFor={`${uid}-y0`}>
                  y₀ (coordenada vertical)
                </label>
                <span className="thl-pill">{formatPt(y0, 2)}</span>
              </div>
              <input
                id={`${uid}-y0`}
                className="thl-range"
                type="range"
                min={-2}
                max={2}
                step={0.05}
                value={y0}
                aria-label="Coordenada y0 do ponto de expansão"
                onChange={(e) => setY0(Number(e.target.value))}
              />
            </div>
          </div>

          <div className="thl-formula-note">{activeSurfaceMeta.formula}</div>
        </div>

        <div className="thl-hessian-card" aria-label="Matriz Hessiana avaliada em x0">
          <div className="thl-hessian-row">
            <span>H(x₀) =</span>
            <div className="thl-mat">
              <span>{formatPt(local.hxx, 2)}</span>
              <span>{formatPt(local.hxy, 2)}</span>
              <span>{formatPt(local.hxy, 2)}</span>
              <span>{formatPt(local.hyy, 2)}</span>
            </div>
          </div>
          <div className="thl-formula-note">
            ∇f(x₀) = ({formatPt(local.grad.x, 2)}; {formatPt(local.grad.y, 2)})ᵀ
          </div>
        </div>
      </div>

      {/* Painéis integrados: Plano 2D + Corte 1D */}
      <div className="thl-panels">
        {/* Painel Esquerdo: Curvas de nível 2D */}
        <div className="thl-panel">
          <div className="thl-panel-head">
            <span className="thl-panel-title">Curvas de nível 2D (clique para mover x₀)</span>
            <span className="thl-panel-sub">f vs. q₂</span>
          </div>

          <svg
            className="thl-svg thl-svg--clickable"
            viewBox={`0 0 ${size2D} ${size2D}`}
            role="img"
            aria-label={`Curvas de nível da superfície ${activeSurfaceMeta.label} em torno de x0 igual a (${formatPt(x0)}, ${formatPt(y0)}) com autovalores da Hessiana lambda1 igual a ${formatPt(local.lambda1)} e lambda2 igual a ${formatPt(local.lambda2)}`}
            onClick={handleSvgClick}
          >
            <defs>
              <clipPath id={`${uid}-box-2d`}>
                <rect
                  x={pad2D}
                  y={pad2D}
                  width={size2D - 2 * pad2D}
                  height={size2D - 2 * pad2D}
                  rx="4"
                />
              </clipPath>
              <clipPath id={`${uid}-local-disc`}>
                <circle cx={to2DX(x0)} cy={to2DY(y0)} r={1.32 * scale2D} />
              </clipPath>
              <marker
                id={`${uid}-arr-grad`}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--accent)" />
              </marker>
            </defs>

            <rect
              x={pad2D}
              y={pad2D}
              width={size2D - 2 * pad2D}
              height={size2D - 2 * pad2D}
              fill="var(--paper)"
              stroke="var(--line)"
              strokeWidth="1"
            />

            <g clipPath={`url(#${uid}-box-2d)`}>
              {/* Eixos discretos */}
              <line
                x1={pad2D}
                y1={size2D / 2}
                x2={size2D - pad2D}
                y2={size2D / 2}
                stroke="var(--line)"
                strokeWidth="1"
              />
              <line
                x1={size2D / 2}
                y1={pad2D}
                x2={size2D / 2}
                y2={size2D - pad2D}
                stroke="var(--line)"
                strokeWidth="1"
              />

              {/* Curvas de nível da função real f(x, y) */}
              <g fill="none" stroke="var(--border-strong)" strokeWidth="1.2" opacity="0.72">
                {surfaceContours.map((c, idx) =>
                  c.d ? <path key={`f-c-${idx}`} d={c.d} /> : null,
                )}
              </g>

              {/* Curvas de nível tracejadas de Taylor 2.ª ordem q2 dentro da vizinhança local */}
              {showQuadratic && (
                <>
                  <circle
                    cx={to2DX(x0)}
                    cy={to2DY(y0)}
                    r={1.32 * scale2D}
                    fill="var(--accent-soft)"
                    fillOpacity="0.18"
                    stroke="var(--chart-2, #b85000)"
                    strokeWidth="1"
                    strokeDasharray="2 3"
                    opacity="0.55"
                  />
                  <g
                    clipPath={`url(#${uid}-local-disc)`}
                    fill="none"
                    stroke="var(--chart-2, #b85000)"
                    strokeWidth="1.5"
                    strokeDasharray="5 3"
                    opacity="0.9"
                  >
                    {quadraticContours.map((c, idx) =>
                      c.d ? <path key={`q2-c-${idx}`} d={c.d} /> : null,
                    )}
                  </g>
                </>
              )}

              {/* Eixos principais da Hessiana v1 e v2 */}
              <line
                x1={to2DX(x0 - eigLen * local.v1.x)}
                y1={to2DY(y0 - eigLen * local.v1.y)}
                x2={to2DX(x0 + eigLen * local.v1.x)}
                y2={to2DY(y0 + eigLen * local.v1.y)}
                stroke="var(--chart-1, #006ba4)"
                strokeWidth="2"
              />
              <line
                x1={to2DX(x0 - eigLen * local.v2.x)}
                y1={to2DY(y0 - eigLen * local.v2.y)}
                x2={to2DX(x0 + eigLen * local.v2.x)}
                y2={to2DY(y0 + eigLen * local.v2.y)}
                stroke="var(--chart-3, #007556)"
                strokeWidth="1.9"
                strokeDasharray="4.5 3"
              />
              <text
                x={clamp(to2DX(x0 + (eigLen + 0.2) * local.v1.x), pad2D + 14, size2D - pad2D - 14)}
                y={clamp(to2DY(y0 + (eigLen + 0.2) * local.v1.y), pad2D + 12, size2D - pad2D - 10)}
                textAnchor="middle"
                dominantBaseline="middle"
                fontSize="10.5"
                fontWeight="700"
                fill="var(--chart-1, #006ba4)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                v₁
              </text>
              <text
                x={clamp(to2DX(x0 + (eigLen + 0.2) * local.v2.x), pad2D + 14, size2D - pad2D - 14)}
                y={clamp(to2DY(y0 + (eigLen + 0.2) * local.v2.y), pad2D + 12, size2D - pad2D - 10)}
                textAnchor="middle"
                dominantBaseline="middle"
                fontSize="10.5"
                fontWeight="700"
                fill="var(--chart-3, #007556)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                v₂
              </text>

              {/* Vetor de descida -grad f(x0) */}
              {negGradEnd && (
                <>
                  <line
                    x1={to2DX(x0)}
                    y1={to2DY(y0)}
                    x2={to2DX(negGradEnd.x)}
                    y2={to2DY(negGradEnd.y)}
                    stroke="var(--accent)"
                    strokeWidth="2.6"
                    markerEnd={`url(#${uid}-arr-grad)`}
                  />
                  <text
                    x={clamp(
                      to2DX(negGradEnd.x - (local.grad.x / local.gradNorm) * 0.24),
                      pad2D + 22,
                      size2D - pad2D - 22,
                    )}
                    y={clamp(
                      to2DY(negGradEnd.y - (local.grad.y / local.gradNorm) * 0.24),
                      pad2D + 13,
                      size2D - pad2D - 11,
                    )}
                    textAnchor="middle"
                    dominantBaseline="middle"
                    fontSize="10.5"
                    fontWeight="700"
                    fill="var(--accent)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    −∇f
                  </text>
                </>
              )}

              {/* Ponto de expansão x0 */}
              <circle
                cx={to2DX(x0)}
                cy={to2DY(y0)}
                r="5.5"
                fill="var(--accent)"
                stroke="var(--paper)"
                strokeWidth="2"
              />
            </g>

            {/* Marcas de coordenadas externas */}
            {[-2, -1, 0, 1, 2].map((t) => (
              <g
                key={`t2d-${t}`}
                fontSize="9.5"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                <text x={to2DX(t)} y={size2D - 9} textAnchor="middle">
                  {t}
                </text>
                {t !== 0 && (
                  <text x={13} y={to2DY(t) + 3.5} textAnchor="middle">
                    {t}
                  </text>
                )}
              </g>
            ))}
            <text
              x={size2D - pad2D + 4}
              y={size2D / 2 + 3.5}
              fontSize="10"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              x
            </text>
            <text
              x={size2D / 2}
              y={16}
              textAnchor="middle"
              fontSize="10"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              y
            </text>
          </svg>

          <div className="thl-legend">
            <span className="thl-legend-item">
              <span className="thl-swatch" aria-hidden="true" />
              <span>Descida −∇f</span>
            </span>
            <span className="thl-legend-item">
              <span className="thl-swatch thl-swatch--v1" aria-hidden="true" />
              <span>Eixo v₁ (λ₁)</span>
            </span>
            <span className="thl-legend-item">
              <span className="thl-swatch thl-swatch--v2" aria-hidden="true" />
              <span>Eixo v₂ (λ₂)</span>
            </span>
            {showQuadratic && (
              <span className="thl-legend-item">
                <span className="thl-swatch thl-swatch--q2" aria-hidden="true" />
                <span>Contornos q₂</span>
              </span>
            )}
          </div>
        </div>

        {/* Painel Direito: Corte 1D f(x0 + t d) vs q1 vs q2 */}
        <div className="thl-panel">
          <div className="thl-panel-head">
            <span className="thl-panel-title">Corte 1D: f(x₀ + td)</span>
            <div className="thl-btn-group" role="group" aria-label="Direção do corte unidimensional">
              {(
                [
                  { id: 'auto', label: '−∇f' },
                  { id: 'v1', label: 'v₁' },
                  { id: 'v2', label: 'v₂' },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  className="thl-btn thl-btn--sm"
                  data-active={sliceMode === m.id}
                  onClick={() => setSliceMode(m.id)}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          <svg
            className="thl-svg"
            viewBox={`0 0 ${width1D} ${height1D}`}
            role="img"
            aria-label={`Corte unidimensional ao longo de ${sliceInfo.label}, comparando a função real f com as aproximações de Taylor linear q1 e quadrática q2 em torno de t igual a zero`}
          >
            <defs>
              <clipPath id={`${uid}-box-1d`}>
                <rect x={padL} y={padT} width={plotW} height={plotH} />
              </clipPath>
            </defs>

            {/* Fundo da área de plotagem */}
            <rect
              x={padL}
              y={padT}
              width={plotW}
              height={plotH}
              fill="var(--paper)"
              stroke="var(--line)"
              strokeWidth="1"
            />

            {/* Grade horizontal e rótulos Y */}
            {yTicks1D.map((yv, idx) => (
              <g key={`yt-${idx}`}>
                <line
                  x1={padL}
                  y1={to1DY(yv)}
                  x2={padL + plotW}
                  y2={to1DY(yv)}
                  stroke="var(--line)"
                  strokeWidth="1"
                />
                <text
                  x={padL - 5}
                  y={to1DY(yv) + 3.5}
                  textAnchor="end"
                  fontSize="9.5"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {formatPt(yv, 1)}
                </text>
              </g>
            ))}

            {/* Linha vertical t = 0 */}
            <line
              x1={to1DX(0)}
              y1={padT}
              x2={to1DX(0)}
              y2={padT + plotH}
              stroke="var(--border-strong)"
              strokeWidth="1.1"
              strokeDasharray="3 3"
            />

            {/* Curvas recortadas dentro da caixa */}
            <g clipPath={`url(#${uid}-box-1d)`} fill="none">
              {/* Aproximação linear q1 (pontilhada) */}
              <path
                d={q1Path1D}
                stroke="var(--muted)"
                strokeWidth="1.8"
                strokeDasharray="2.5 3.5"
              />

              {/* Aproximação quadrática q2 (tracejada) */}
              {showQuadratic && (
                <path
                  d={q2Path1D}
                  stroke="var(--chart-2, #b85000)"
                  strokeWidth="2.2"
                  strokeDasharray="6 3.5"
                />
              )}

              {/* Função real f(x0 + t d) (sólida) */}
              <path d={fPath1D} stroke="var(--accent)" strokeWidth="2.6" />

              {/* Passo quadrático ótimo t* no corte de descida */}
              {showQuadratic && sliceInfo.validNewtonStep !== null && (
                <>
                  <line
                    x1={to1DX(sliceInfo.validNewtonStep)}
                    y1={padT}
                    x2={to1DX(sliceInfo.validNewtonStep)}
                    y2={padT + plotH}
                    stroke="var(--ok)"
                    strokeWidth="1.2"
                    strokeDasharray="3 3"
                  />
                  <circle
                    cx={to1DX(sliceInfo.validNewtonStep)}
                    cy={to1DY(
                      local.f0 +
                        sliceInfo.slope * sliceInfo.validNewtonStep +
                        0.5 * sliceInfo.curvature * sliceInfo.validNewtonStep * sliceInfo.validNewtonStep,
                    )}
                    r="4"
                    fill="var(--ok)"
                    stroke="var(--paper)"
                    strokeWidth="1.5"
                  />
                  <text
                    x={clamp(to1DX(sliceInfo.validNewtonStep) + 6, padL + 12, padL + plotW - 18)}
                    y={padT + 14}
                    fontSize="10"
                    fontWeight="700"
                    fill="var(--ok)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    t*
                  </text>
                </>
              )}

              {/* Ponto de tangência (0, f(x0)) */}
              <circle
                cx={to1DX(0)}
                cy={to1DY(local.f0)}
                r="4.8"
                fill="var(--accent)"
                stroke="var(--paper)"
                strokeWidth="1.8"
              />
            </g>

            {/* Rótulos do eixo X (passo t) */}
            {[-1, -0.5, 0, 0.5, 1].map((t) => (
              <text
                key={`xt-${t}`}
                x={to1DX(t)}
                y={height1D - 17}
                textAnchor="middle"
                fontSize="9.5"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                {formatPt(t, 1)}
              </text>
            ))}
            <text
              x={padL + plotW / 2}
              y={height1D - 4}
              textAnchor="middle"
              fontSize="10"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              passo t ao longo de {sliceInfo.label}
            </text>
          </svg>

          <div className="thl-legend">
            <span className="thl-legend-item">
              <span className="thl-swatch" aria-hidden="true" />
              <span>Real f(x₀ + td)</span>
            </span>
            <span className="thl-legend-item">
              <span className="thl-swatch thl-swatch--q1" aria-hidden="true" />
              <span>Linear q₁</span>
            </span>
            {showQuadratic && (
              <span className="thl-legend-item">
                <span className="thl-swatch thl-swatch--q2" aria-hidden="true" />
                <span>Quadrática q₂ (Taylor 2.ª)</span>
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Faixa de métricas ao vivo */}
      <div className="thl-metrics" aria-live="polite">
        <div className="thl-metric">
          <div className="thl-metric-label">Classificação da curvatura</div>
          <div className={`thl-metric-value thl-metric-value--${local.classTone}`}>
            {local.classification}
          </div>
          <div className="thl-metric-sub">
            f(x₀) = {formatPt(local.f0, 3)} · ‖∇f‖₂ = {formatPt(local.gradNorm, 3)}
          </div>
        </div>

        <div className="thl-metric">
          <div className="thl-metric-label">Autovalores da Hessiana</div>
          <div className="thl-metric-value">
            λ₁ = {formatPt(local.lambda1, 2)} · λ₂ = {formatPt(local.lambda2, 2)}
          </div>
          <div className="thl-metric-sub">
            tr(H) = {formatPt(local.hxx + local.hyy, 2)} · det(H) ={' '}
            {formatPt(local.hxx * local.hyy - local.hxy * local.hxy, 2)}
          </div>
        </div>

        <div className="thl-metric">
          <div className="thl-metric-label">Curvatura no corte (dᵀHd)</div>
          <div className="thl-metric-value">{formatPt(sliceInfo.curvature, 2)}</div>
          <div className="thl-metric-sub">
            Inclinação ∇fᵀd = {formatPt(sliceInfo.slope, 2)}
          </div>
        </div>

        <div className="thl-metric">
          <div className="thl-metric-label">Lema da Descida (η = 1/L)</div>
          <div
            className={`thl-metric-value ${
              sliceInfo.descentDelta <= 1e-6 ? 'thl-metric-value--ok' : 'thl-metric-value--warn'
            }`}
          >
            Δf = {formatPt(sliceInfo.descentDelta, 3)}
          </div>
          <div className="thl-metric-sub">
            L ≈ {formatPt(local.localL, 2)} · cota ≤ {formatPt(sliceInfo.upperBoundDelta, 3)}
          </div>
        </div>
      </div>
    </div>
  );
}

export const taylorHessianLabWidget: WidgetDefinition<TaylorHessianProps> = {
  id: 'taylor-hessian-lab',
  bookSlug: 'fundamentos-dl-mlp',
  kind: 'interactive_lab',
  title: 'Expansão de Taylor de 2.ª ordem, Hessiana e Lema da Descida',
  propsSchema: taylorHessianPropsSchema,
  defaultProps: TAYLOR_HESSIAN_DEFAULT_PROPS,
  Component: TaylorHessianLabComponent,
};

export default taylorHessianLabWidget;
