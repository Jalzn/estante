import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const svdGeometryPropsSchema = z
  .object({
    a11: z.number().min(-3).max(3).default(1.8),
    a12: z.number().min(-3).max(3).default(0.7),
    a21: z.number().min(-3).max(3).default(0.4),
    a22: z.number().min(-3).max(3).default(0.9),
  })
  .strict();

export type SvdGeometryProps = z.infer<typeof svdGeometryPropsSchema>;

export const SVD_GEOMETRY_DEFAULT_PROPS: SvdGeometryProps = {
  a11: 1.8,
  a12: 0.7,
  a21: 0.4,
  a22: 0.9,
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

export interface Svd2x2Result {
  sigma1: number;
  sigma2: number;
  v1: Vec2;
  v2: Vec2;
  u1: Vec2;
  u2: Vec2;
  det: number;
  absDet: number;
  frobenius: number;
  kappa: number | null;
}

const PRESETS: { id: string; label: string; ariaLabel: string; matrix: Matrix2x2 }[] = [
  {
    id: 'default',
    label: 'Padrão',
    ariaLabel: 'Matriz padrão com alongamento anisotrópico',
    matrix: { a11: 1.8, a12: 0.7, a21: 0.4, a22: 0.9 },
  },
  {
    id: 'rotation',
    label: 'Rotação (45°)',
    ariaLabel: 'Matriz de rotação ortogonal de 45 graus',
    matrix: { a11: Math.SQRT1_2, a12: -Math.SQRT1_2, a21: Math.SQRT1_2, a22: Math.SQRT1_2 },
  },
  {
    id: 'shear',
    label: 'Cisalhamento',
    ariaLabel: 'Matriz de cisalhamento horizontal',
    matrix: { a11: 1.0, a12: 1.5, a21: 0.0, a22: 1.0 },
  },
  {
    id: 'near-singular',
    label: 'Quase singular (κ ≫ 1)',
    ariaLabel: 'Matriz quase singular com alto número de condicionamento',
    matrix: { a11: 1.6, a12: 1.55, a21: 0.8, a22: 0.8 },
  },
];

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatKappa(kappa: number | null): string {
  if (kappa === null || !Number.isFinite(kappa)) {
    return '∞';
  }
  if (kappa >= 1000) {
    return `${formatPt(kappa, 0)}`;
  }
  if (kappa >= 100) {
    return formatPt(kappa, 1);
  }
  return formatPt(kappa, 2);
}

/**
 * Decomposição em Valores Singulares (SVD) analítica exata para A em R^{2x2}:
 *   A = U * diag(sigma1, sigma2) * V^T, com sigma1 >= sigma2 >= 0.
 * Usa autodecomposição analítica de A^T A com fórmula estável para lambda2 = (det A)^2 / lambda1.
 */
export function computeSvd2x2(m: Matrix2x2): Svd2x2Result {
  const { a11, a12, a21, a22 } = m;

  // Matriz simétrica G = A^T A
  const g11 = a11 * a11 + a21 * a21;
  const g12 = a11 * a12 + a21 * a22;
  const g22 = a12 * a12 + a22 * a22;

  const trace = g11 + g22;
  const diff = g11 - g22;
  const disc = Math.hypot(diff, 2 * g12);
  const det = a11 * a22 - a12 * a21;
  const absDet = Math.abs(det);

  const lambda1 = Math.max(0, 0.5 * (trace + disc));
  // Evita cancelamento catastrófico em matrizes quase singulares
  const lambda2 = lambda1 > 1e-15 ? Math.max(0, (det * det) / lambda1) : 0;

  const sigma1 = Math.sqrt(lambda1);
  const sigma2 = Math.sqrt(lambda2);

  // Vetores singulares direitos (autovetores ortonormais de A^T A com det(V) = +1)
  let v1: Vec2;
  let v2: Vec2;
  if (disc < 1e-12) {
    v1 = { x: 1, y: 0 };
    v2 = { x: 0, y: 1 };
  } else {
    const theta = 0.5 * Math.atan2(2 * g12, diff);
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    v1 = { x: c, y: s };
    v2 = { x: -s, y: c };
  }

  // Vetores singulares esquerdos U = [u1, u2] preservando exatamente U * Sigma * V^T = A
  let u1: Vec2;
  let u2: Vec2;

  if (sigma1 < 1e-12) {
    u1 = { x: 1, y: 0 };
    u2 = { x: 0, y: 1 };
  } else {
    const av1x = a11 * v1.x + a12 * v1.y;
    const av1y = a21 * v1.x + a22 * v1.y;
    const n1 = Math.hypot(av1x, av1y) || sigma1;
    u1 = { x: av1x / n1, y: av1y / n1 };

    const av2x = a11 * v2.x + a12 * v2.y;
    const av2y = a21 * v2.x + a22 * v2.y;
    const n2 = Math.hypot(av2x, av2y);

    if (sigma2 >= 1e-10 * sigma1 && n2 > 1e-12) {
      u2 = { x: av2x / n2, y: av2y / n2 };
    } else {
      // Caso degenerado (posto 1): escolhe vetor ortogonal exato a u1
      u2 = { x: -u1.y, y: u1.x };
      if (av2x * u2.x + av2y * u2.y < 0) {
        u2 = { x: -u2.x, y: -u2.y };
      }
    }
  }

  const frobenius = Math.hypot(sigma1, sigma2);
  const kappa = sigma2 < 1e-4 ? null : sigma1 / sigma2;

  return {
    sigma1,
    sigma2,
    v1,
    v2,
    u1,
    u2,
    det,
    absDet,
    frobenius,
    kappa,
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function isNearMatrix(a: Matrix2x2, b: Matrix2x2): boolean {
  return (
    Math.abs(a.a11 - b.a11) < 0.015 &&
    Math.abs(a.a12 - b.a12) < 0.015 &&
    Math.abs(a.a21 - b.a21) < 0.015 &&
    Math.abs(a.a22 - b.a22) < 0.015
  );
}

function SvdGeometryLabComponent(props: SvdGeometryProps) {
  const uid = useId();
  const [matrix, setMatrix] = useState<Matrix2x2>({
    a11: props.a11,
    a12: props.a12,
    a21: props.a21,
    a22: props.a22,
  });

  useEffect(() => {
    setMatrix({
      a11: props.a11,
      a12: props.a12,
      a21: props.a21,
      a22: props.a22,
    });
  }, [props.a11, props.a12, props.a21, props.a22]);

  const svd = useMemo(() => computeSvd2x2(matrix), [matrix]);

  const sliderMin = Math.min(-2.5, props.a11, props.a12, props.a21, props.a22);
  const sliderMax = Math.max(2.5, props.a11, props.a12, props.a21, props.a22);

  // Geometria dos painéis SVG (280 x 280)
  const size = 280;
  const cx = size / 2;
  const cy = size / 2;
  const pad = 26;
  const plotRadius = cx - pad;

  // Painel esquerdo (Domínio): intervalo fixo [-1,5; 1,5]
  const domainExtent = 1.5;
  const domainScale = plotRadius / domainExtent;
  const toDomainX = (x: number) => cx + x * domainScale;
  const toDomainY = (y: number) => cy - y * domainScale;

  // Painel direito (Imagem): escala adaptativa arredondada em passos de 0,5
  const imageExtent = Math.max(2.0, Math.ceil(Math.max(svd.sigma1, 1.1) * 1.24 * 2) / 2);
  const imageScale = plotRadius / imageExtent;
  const toImageX = (x: number) => cx + x * imageScale;
  const toImageY = (y: number) => cy - y * imageScale;

  const imageTicks = useMemo(() => {
    const step = imageExtent <= 2.5 ? 1 : imageExtent <= 4.5 ? 1 : 2;
    const ticks: number[] = [];
    for (let t = step; t < imageExtent - 0.05; t += step) {
      ticks.push(-t, t);
    }
    return ticks.sort((a, b) => a - b);
  }, [imageExtent]);

  // Caminho exato da elipse imagem A(cos t, sin t) (funciona inclusive quando sigma2 = 0)
  const ellipsePath = useMemo(() => {
    const samples = 96;
    const parts: string[] = [];
    for (let i = 0; i <= samples; i += 1) {
      const t = (i / samples) * Math.PI * 2;
      const ct = Math.cos(t);
      const st = Math.sin(t);
      const ix = matrix.a11 * ct + matrix.a12 * st;
      const iy = matrix.a21 * ct + matrix.a22 * st;
      const sx = cx + ix * imageScale;
      const sy = cy - iy * imageScale;
      parts.push(`${i === 0 ? 'M' : 'L'}${sx.toFixed(2)},${sy.toFixed(2)}`);
    }
    return `${parts.join(' ')} Z`;
  }, [matrix, imageScale]);

  // Posições de rótulos sem sobreposição
  const v1End = { x: toDomainX(svd.v1.x), y: toDomainY(svd.v1.y) };
  const v2End = { x: toDomainX(svd.v2.x), y: toDomainY(svd.v2.y) };
  const v1Label = {
    x: clamp(cx + svd.v1.x * (domainScale + 18), 22, size - 22),
    y: clamp(cy - svd.v1.y * (domainScale + 18), 20, size - 16),
  };
  const v2Label = {
    x: clamp(cx + svd.v2.x * (domainScale + 18), 22, size - 22),
    y: clamp(cy - svd.v2.y * (domainScale + 18), 20, size - 16),
  };

  const s1u1 = { x: svd.sigma1 * svd.u1.x, y: svd.sigma1 * svd.u1.y };
  const s2u2 = { x: svd.sigma2 * svd.u2.x, y: svd.sigma2 * svd.u2.y };
  const u1End = { x: toImageX(s1u1.x), y: toImageY(s1u1.y) };
  const u2End = { x: toImageX(s2u2.x), y: toImageY(s2u2.y) };

  const u1LabelDist = Math.max(26, svd.sigma1 * imageScale + 18);
  const u2LabelDist = Math.max(30, svd.sigma2 * imageScale + 20);
  const u1Label = {
    x: clamp(cx + svd.u1.x * u1LabelDist, 28, size - 28),
    y: clamp(cy - svd.u1.y * u1LabelDist, 20, size - 16),
  };
  const u2Label = {
    x: clamp(cx + svd.u2.x * u2LabelDist, 28, size - 28),
    y: clamp(cy - svd.u2.y * u2LabelDist, 20, size - 16),
  };

  const handleEntryChange = (key: keyof Matrix2x2, val: number) => {
    setMatrix((prev) => ({ ...prev, [key]: val }));
  };

  const handleReset = () => {
    setMatrix({
      a11: props.a11,
      a12: props.a12,
      a21: props.a21,
      a22: props.a22,
    });
  };

  const orientationNote =
    svd.absDet < 1e-4
      ? 'Singular (área colapsada)'
      : svd.det > 0
        ? 'Orientação preservada'
        : 'Com reflexão (det < 0)';

  const kappaWarn = svd.kappa === null || svd.kappa >= 15;

  return (
    <div
      className="svd-root"
      role="region"
      aria-label="Laboratório interativo da geometria da SVD em duas dimensões"
    >
      <style>{`
        .svd-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .svd-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .svd-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
        }
        .svd-btn {
          min-height: 36px;
          padding: 0.3rem 0.65rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.79rem;
          font-weight: 500;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .svd-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .svd-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .svd-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .svd-btn:focus-visible,
        .svd-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .svd-matrix-bar {
          display: grid;
          grid-template-columns: minmax(0, 1fr) auto;
          align-items: center;
          gap: 0.8rem 1.25rem;
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
        }
        .svd-sliders-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.55rem 1.15rem;
          min-width: 0;
        }
        .svd-control {
          min-width: 0;
        }
        .svd-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.12rem;
        }
        .svd-label {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.79rem;
          font-weight: 600;
          color: var(--ink);
        }
        .svd-value-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.06rem 0.4rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .svd-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 22px;
          display: block;
        }
        .svd-matrix-preview {
          display: flex;
          align-items: center;
          gap: 0.45rem;
          padding: 0.45rem 0.7rem;
          border-radius: 8px;
          background: var(--surface);
          border: 1px solid var(--line);
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.82rem;
          color: var(--ink);
          white-space: nowrap;
        }
        .svd-matrix-eq {
          font-weight: 700;
          color: var(--muted);
        }
        .svd-matrix-brackets {
          display: grid;
          grid-template-columns: repeat(2, minmax(3.2rem, auto));
          gap: 0.25rem 0.65rem;
          padding: 0.22rem 0.45rem;
          border-left: 2px solid var(--border-strong);
          border-right: 2px solid var(--border-strong);
          border-radius: 4px;
          text-align: right;
        }
        .svd-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.9rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .svd-panel {
          display: flex;
          flex-direction: column;
          gap: 0.4rem;
          padding: 0.65rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .svd-panel-head {
          display: flex;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.5rem;
          flex-wrap: wrap;
        }
        .svd-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .svd-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .svd-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .svd-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.9rem;
          font-size: 0.74rem;
          color: var(--muted);
          padding-top: 0.1rem;
        }
        .svd-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .svd-swatch {
          width: 18px;
          height: 0;
          border-top: 2.5px solid var(--chart-1, #006ba4);
          display: inline-block;
        }
        .svd-swatch--v2 {
          border-top-color: var(--chart-2, #b85000);
          border-top-style: dashed;
        }
        .svd-metrics {
          display: grid;
          grid-template-columns: repeat(5, minmax(0, 1fr));
          padding-top: 0.7rem;
          gap: 0.5rem 0;
        }
        .svd-metric {
          padding: 0 0.7rem;
          min-width: 0;
        }
        .svd-metric:first-child {
          padding-left: 0;
        }
        .svd-metric:last-child {
          padding-right: 0;
        }
        .svd-metric + .svd-metric {
          border-left: 1px solid var(--line);
        }
        .svd-metric-label {
          font-size: 0.72rem;
          font-weight: 500;
          color: var(--muted);
          margin-bottom: 0.12rem;
          line-height: 1.25;
        }
        .svd-metric-label sub {
          font-size: 0.78em;
          line-height: 0;
        }
        .svd-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.98rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .svd-metric-value--c1 {
          color: var(--chart-1, #006ba4);
        }
        .svd-metric-value--c2 {
          color: var(--chart-2, #b85000);
        }
        .svd-metric-value--warn {
          color: var(--warn);
        }
        .svd-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        @media (max-width: 720px) {
          .svd-matrix-bar {
            grid-template-columns: 1fr;
          }
          .svd-matrix-preview {
            justify-self: start;
          }
          .svd-metrics {
            grid-template-columns: repeat(3, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .svd-metric:nth-child(4) {
            padding-left: 0;
            border-left: none;
          }
        }
        @media (max-width: 640px) {
          .svd-panels {
            grid-template-columns: 1fr;
          }
          .svd-sliders-grid {
            grid-template-columns: 1fr;
            gap: 0.45rem;
          }
        }
        @media (max-width: 480px) {
          .svd-btn {
            min-height: 44px;
            padding: 0.4rem 0.7rem;
          }
          .svd-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .svd-metric:nth-child(3),
          .svd-metric:nth-child(5) {
            padding-left: 0;
            border-left: none;
          }
          .svd-metric:nth-child(4) {
            padding-left: 0.7rem;
            border-left: 1px solid var(--line);
          }
        }
      `}</style>

      <div className="svd-header">
        <div className="svd-presets" role="group" aria-label="Exemplos rápidos de matrizes 2 por 2">
          {PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="svd-btn"
              data-active={isNearMatrix(matrix, preset.matrix)}
              aria-label={preset.ariaLabel}
              onClick={() => setMatrix({ ...preset.matrix })}
            >
              {preset.label}
            </button>
          ))}
        </div>
        <button type="button" className="svd-btn svd-btn--reset" onClick={handleReset}>
          Resetar
        </button>
      </div>

      <div className="svd-matrix-bar">
        <div className="svd-sliders-grid">
          {(
            [
              { key: 'a11', label: 'a₁₁ (linha 1, col. 1)' },
              { key: 'a12', label: 'a₁₂ (linha 1, col. 2)' },
              { key: 'a21', label: 'a₂₁ (linha 2, col. 1)' },
              { key: 'a22', label: 'a₂₂ (linha 2, col. 2)' },
            ] as const
          ).map(({ key, label }) => (
            <div className="svd-control" key={key}>
              <div className="svd-control-top">
                <label className="svd-label" htmlFor={`${uid}-${key}`}>
                  {label}
                </label>
                <span className="svd-value-pill">{formatPt(matrix[key], 2)}</span>
              </div>
              <input
                id={`${uid}-${key}`}
                className="svd-range"
                type="range"
                min={sliderMin}
                max={sliderMax}
                step={0.05}
                value={matrix[key]}
                aria-label={`Entrada ${label}`}
                onChange={(e) => handleEntryChange(key, Number(e.target.value))}
              />
            </div>
          ))}
        </div>

        <div className="svd-matrix-preview" aria-label="Representação atual da matriz A">
          <span className="svd-matrix-eq">A =</span>
          <div className="svd-matrix-brackets">
            <span>{formatPt(matrix.a11, 2)}</span>
            <span>{formatPt(matrix.a12, 2)}</span>
            <span>{formatPt(matrix.a21, 2)}</span>
            <span>{formatPt(matrix.a22, 2)}</span>
          </div>
        </div>
      </div>

      <div className="svd-panels">
        {/* Painel 1: Domínio R^2 */}
        <div className="svd-panel">
          <div className="svd-panel-head">
            <span className="svd-panel-title">Domínio ℝ² — círculo unitário</span>
            <span className="svd-panel-sub">‖x‖₂ = 1</span>
          </div>
          <svg
            className="svd-svg"
            viewBox={`0 0 ${size} ${size}`}
            role="img"
            aria-label={`Círculo unitário no domínio com vetores singulares direitos v1 igual a (${formatPt(svd.v1.x, 2)}, ${formatPt(svd.v1.y, 2)}) e v2 igual a (${formatPt(svd.v2.x, 2)}, ${formatPt(svd.v2.y, 2)})`}
          >
            <defs>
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
            </defs>

            {/* Grade leve */}
            {[-1, 1].map((tick) => (
              <g key={`d-grid-${tick}`}>
                <line
                  x1={toDomainX(tick)}
                  y1={pad}
                  x2={toDomainX(tick)}
                  y2={size - pad}
                  stroke="var(--line)"
                  strokeWidth="1"
                />
                <line
                  x1={pad}
                  y1={toDomainY(tick)}
                  x2={size - pad}
                  y2={toDomainY(tick)}
                  stroke="var(--line)"
                  strokeWidth="1"
                />
              </g>
            ))}

            {/* Eixos */}
            <line
              x1={pad - 6}
              y1={cy}
              x2={size - pad + 6}
              y2={cy}
              stroke="var(--border-strong)"
              strokeWidth="1.2"
            />
            <line
              x1={cx}
              y1={pad - 6}
              x2={cx}
              y2={size - pad + 6}
              stroke="var(--border-strong)"
              strokeWidth="1.2"
            />
            <text
              x={size - pad + 6}
              y={cy - 6}
              textAnchor="end"
              fontSize="11"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              x₁
            </text>
            <text
              x={cx + 6}
              y={pad + 2}
              textAnchor="start"
              fontSize="11"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              x₂
            </text>

            {/* Marcações unitárias */}
            <text
              x={toDomainX(1) + 3}
              y={cy + 13}
              fontSize="10"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              1
            </text>
            <text
              x={cx - 12}
              y={toDomainY(1) + 4}
              fontSize="10"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              1
            </text>

            {/* Círculo unitário */}
            <circle
              cx={cx}
              cy={cy}
              r={domainScale}
              fill="var(--accent-soft)"
              fillOpacity="0.65"
              stroke="var(--border-strong)"
              strokeWidth="1.6"
            />

            {/* Vetor singular direito v1 (contínuo) */}
            <line
              x1={cx}
              y1={cy}
              x2={v1End.x}
              y2={v1End.y}
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="2.6"
              markerEnd={`url(#${uid}-arr-c1)`}
            />
            <text
              x={v1Label.x}
              y={v1Label.y}
              textAnchor="middle"
              dominantBaseline="middle"
              fontSize="12.5"
              fontWeight="700"
              fill="var(--chart-1, #006ba4)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              v₁
            </text>

            {/* Vetor singular direito v2 (tracejado) */}
            <line
              x1={cx}
              y1={cy}
              x2={v2End.x}
              y2={v2End.y}
              stroke="var(--chart-2, #b85000)"
              strokeWidth="2.4"
              strokeDasharray="5 3.5"
              markerEnd={`url(#${uid}-arr-c2)`}
            />
            <text
              x={v2Label.x}
              y={v2Label.y}
              textAnchor="middle"
              dominantBaseline="middle"
              fontSize="12.5"
              fontWeight="700"
              fill="var(--chart-2, #b85000)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              v₂
            </text>

            <circle cx={cx} cy={cy} r="3" fill="var(--ink)" />
          </svg>
          <div className="svd-legend">
            <span className="svd-legend-item">
              <span className="svd-swatch" aria-hidden="true" />
              <span>v₁ (direção de ganho máx.)</span>
            </span>
            <span className="svd-legend-item">
              <span className="svd-swatch svd-swatch--v2" aria-hidden="true" />
              <span>v₂ (ortogonal, ganho mín.)</span>
            </span>
          </div>
        </div>

        {/* Painel 2: Imagem A R^2 */}
        <div className="svd-panel">
          <div className="svd-panel-head">
            <span className="svd-panel-title">Imagem Aℝ² — elipse transformada</span>
            <span className="svd-panel-sub">escala ±{formatPt(imageExtent, 1)}</span>
          </div>
          <svg
            className="svd-svg"
            viewBox={`0 0 ${size} ${size}`}
            role="img"
            aria-label={`Elipse imagem sob A com semieixo maior sigma1 igual a ${formatPt(svd.sigma1, 2)} e semieixo menor sigma2 igual a ${formatPt(svd.sigma2, 2)}`}
          >
            <defs>
              <marker
                id={`${uid}-arr2-c1`}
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
                id={`${uid}-arr2-c2`}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--chart-2, #b85000)" />
              </marker>
            </defs>

            {/* Grade proporcional */}
            {imageTicks.map((tick) => (
              <g key={`i-grid-${tick}`}>
                <line
                  x1={toImageX(tick)}
                  y1={pad}
                  x2={toImageX(tick)}
                  y2={size - pad}
                  stroke="var(--line)"
                  strokeWidth="1"
                />
                <line
                  x1={pad}
                  y1={toImageY(tick)}
                  x2={size - pad}
                  y2={toImageY(tick)}
                  stroke="var(--line)"
                  strokeWidth="1"
                />
              </g>
            ))}

            {/* Eixos */}
            <line
              x1={pad - 6}
              y1={cy}
              x2={size - pad + 6}
              y2={cy}
              stroke="var(--border-strong)"
              strokeWidth="1.2"
            />
            <line
              x1={cx}
              y1={pad - 6}
              x2={cx}
              y2={size - pad + 6}
              stroke="var(--border-strong)"
              strokeWidth="1.2"
            />
            <text
              x={size - pad + 6}
              y={cy - 6}
              textAnchor="end"
              fontSize="11"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              y₁
            </text>
            <text
              x={cx + 6}
              y={pad + 2}
              textAnchor="start"
              fontSize="11"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              y₂
            </text>

            {/* Rótulo de referência unitária */}
            <text
              x={toImageX(1) + 3}
              y={cy + 13}
              fontSize="10"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              1
            </text>

            {/* Círculo unitário de referência (tracejado sutil) */}
            <circle
              cx={cx}
              cy={cy}
              r={imageScale}
              fill="none"
              stroke="var(--muted)"
              strokeWidth="1.1"
              strokeDasharray="3 3"
              opacity="0.65"
            />

            {/* Elipse transformada A(S^1) */}
            <path
              d={ellipsePath}
              fill="var(--accent-soft)"
              fillOpacity="0.72"
              stroke="var(--accent)"
              strokeWidth="1.9"
            />

            {/* Semieixo maior sigma1 * u1 */}
            {svd.sigma1 > 1e-3 && (
              <line
                x1={cx}
                y1={cy}
                x2={u1End.x}
                y2={u1End.y}
                stroke="var(--chart-1, #006ba4)"
                strokeWidth="2.6"
                markerEnd={`url(#${uid}-arr2-c1)`}
              />
            )}
            <text
              x={u1Label.x}
              y={u1Label.y}
              textAnchor="middle"
              dominantBaseline="middle"
              fontSize="12"
              fontWeight="700"
              fill="var(--chart-1, #006ba4)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              σ₁u₁
            </text>

            {/* Semieixo menor sigma2 * u2 */}
            {svd.sigma2 > 0.04 ? (
              <line
                x1={cx}
                y1={cy}
                x2={u2End.x}
                y2={u2End.y}
                stroke="var(--chart-2, #b85000)"
                strokeWidth="2.4"
                strokeDasharray="5 3.5"
                markerEnd={`url(#${uid}-arr2-c2)`}
              />
            ) : (
              <circle
                cx={u2End.x}
                cy={u2End.y}
                r="4"
                fill="none"
                stroke="var(--chart-2, #b85000)"
                strokeWidth="1.8"
              />
            )}
            <text
              x={u2Label.x}
              y={u2Label.y}
              textAnchor="middle"
              dominantBaseline="middle"
              fontSize="12"
              fontWeight="700"
              fill="var(--chart-2, #b85000)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              σ₂u₂
            </text>

            <circle cx={cx} cy={cy} r="3" fill="var(--ink)" />
          </svg>
          <div className="svd-legend">
            <span className="svd-legend-item">
              <span className="svd-swatch" aria-hidden="true" />
              <span>σ₁u₁ = Av₁</span>
            </span>
            <span className="svd-legend-item">
              <span className="svd-swatch svd-swatch--v2" aria-hidden="true" />
              <span>σ₂u₂ = Av₂ (círculo pontilhado = r = 1)</span>
            </span>
          </div>
        </div>
      </div>

      {/* Faixa de métricas ao vivo */}
      <div className="svd-metrics" aria-live="polite">
        <div className="svd-metric">
          <div className="svd-metric-label">Maior valor singular (σ₁)</div>
          <div className="svd-metric-value svd-metric-value--c1">{formatPt(svd.sigma1, 3)}</div>
          <div className="svd-metric-sub">Norma espectral ‖A‖₂</div>
        </div>

        <div className="svd-metric">
          <div className="svd-metric-label">Menor valor singular (σ₂)</div>
          <div className="svd-metric-value svd-metric-value--c2">{formatPt(svd.sigma2, 3)}</div>
          <div className="svd-metric-sub">Contração mínima</div>
        </div>

        <div className="svd-metric">
          <div className="svd-metric-label">Condicionamento κ(A)</div>
          <div className={`svd-metric-value ${kappaWarn ? 'svd-metric-value--warn' : ''}`}>
            {formatKappa(svd.kappa)}
          </div>
          <div className="svd-metric-sub">
            {svd.kappa === null ? 'σ₂ < 10⁻⁴ (singular)' : 'Razão σ₁ / σ₂'}
          </div>
        </div>

        <div className="svd-metric">
          <div className="svd-metric-label">
            Frobenius ‖A‖<sub>F</sub>
          </div>
          <div className="svd-metric-value">{formatPt(svd.frobenius, 3)}</div>
          <div className="svd-metric-sub">√(σ₁² + σ₂²)</div>
        </div>

        <div className="svd-metric">
          <div className="svd-metric-label">Fator de área |det(A)|</div>
          <div className="svd-metric-value">{formatPt(svd.absDet, 3)}</div>
          <div className="svd-metric-sub">{orientationNote}</div>
        </div>
      </div>
    </div>
  );
}

export const svdGeometryLabWidget: WidgetDefinition<SvdGeometryProps> = {
  id: 'svd-geometry-lab',
  bookSlug: 'fundamentos-dl-mlp',
  kind: 'interactive_lab',
  title: 'Geometria da SVD em 2D: círculo unitário, elipse e condicionamento',
  propsSchema: svdGeometryPropsSchema,
  defaultProps: SVD_GEOMETRY_DEFAULT_PROPS,
  Component: SvdGeometryLabComponent,
};

export default svdGeometryLabWidget;
