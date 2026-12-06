import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const solowGrowthLabPropsSchema = z
  .object({
    s: z.number().min(0.05).max(0.6).default(0.25),
    delta: z.number().min(0.01).max(0.15).default(0.05),
    n: z.number().min(0).max(0.05).default(0.02),
    tfp: z.number().min(0.5).max(3).default(1.0),
    alpha: z.number().min(0.2).max(0.5).default(0.33),
  })
  .strict();

export type SolowGrowthLabProps = z.infer<typeof solowGrowthLabPropsSchema>;

export const SOLOW_GROWTH_LAB_DEFAULT_PROPS: SolowGrowthLabProps = {
  s: 0.25,
  delta: 0.05,
  n: 0.02,
  tfp: 1.0,
  alpha: 0.33,
};

interface SolowPreset {
  id: 'base' | 'poupanca' | 'tecnologia';
  label: string;
  values: SolowGrowthLabProps;
}

const PRESETS: SolowPreset[] = [
  {
    id: 'base',
    label: 'Economia base',
    values: { s: 0.25, delta: 0.05, n: 0.02, tfp: 1.0, alpha: 0.33 },
  },
  {
    id: 'poupanca',
    label: 'Salto de poupança',
    values: { s: 0.45, delta: 0.05, n: 0.02, tfp: 1.0, alpha: 0.33 },
  },
  {
    id: 'tecnologia',
    label: 'Choque tecnológico',
    values: { s: 0.25, delta: 0.05, n: 0.02, tfp: 1.6, alpha: 0.33 },
  },
];

function formatPt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return '—';
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  const formatted = safe.toFixed(digits).replace('.', ',');
  return safe < 0 ? formatted.replace('-', '−') : formatted;
}

function formatPctPt(fraction: number, digits = 1): string {
  return `${formatPt(fraction * 100, digits)}%`;
}

interface TrajectoryPoint {
  t: number;
  k: number;
  y: number;
  growthY: number;
}

function SolowGrowthLabComponent(props: SolowGrowthLabProps) {
  const uid = useId();
  const [s, setS] = useState(props.s);
  const [delta, setDelta] = useState(props.delta);
  const [n, setN] = useState(props.n);
  const [tfp, setTfp] = useState(props.tfp);
  const [alpha, setAlpha] = useState(props.alpha);

  useEffect(() => {
    setS(props.s);
    setDelta(props.delta);
    setN(props.n);
    setTfp(props.tfp);
    setAlpha(props.alpha);
  }, [props.s, props.delta, props.n, props.tfp, props.alpha]);

  const model = useMemo(() => {
    const effDep = Math.max(delta + n, 0.005);
    const invOneMinusAlpha = 1 / (1 - alpha);

    const kStar = Math.pow((s * tfp) / effDep, invOneMinusAlpha);
    const yStar = tfp * Math.pow(kStar, alpha);
    const iStar = s * yStar;
    const cStar = (1 - s) * yStar;

    const sGold = alpha;
    const kGold = Math.pow((sGold * tfp) / effDep, invOneMinusAlpha);
    const yGold = tfp * Math.pow(kGold, alpha);
    const cGold = (1 - sGold) * yGold;

    // 40 períodos a partir de k₀ = 0,4 k*
    const horizon = 40;
    const trajectory: TrajectoryPoint[] = [];
    let kCur = 0.4 * kStar;
    let yPrev = tfp * Math.pow(kCur, alpha);

    for (let t = 0; t <= horizon; t += 1) {
      const yCur = tfp * Math.pow(kCur, alpha);
      const kNext = ((1 - delta) * kCur + s * yCur) / (1 + n);
      const yNext = tfp * Math.pow(kNext, alpha);
      const growthY = t === 0 ? (yNext - yCur) / yCur : (yCur - yPrev) / yPrev;
      trajectory.push({ t, k: kCur, y: yCur, growthY });
      yPrev = yCur;
      kCur = kNext;
    }

    const diffGold = s - sGold;
    const regime: 'sub' | 'ouro' | 'sobre' =
      Math.abs(diffGold) <= 0.015 ? 'ouro' : diffGold > 0 ? 'sobre' : 'sub';

    return {
      effDep,
      kStar,
      yStar,
      iStar,
      cStar,
      sGold,
      kGold,
      yGold,
      cGold,
      trajectory,
      regime,
    };
  }, [s, delta, n, tfp, alpha]);

  const activePreset = useMemo(() => {
    return (
      PRESETS.find(
        (p) =>
          Math.abs(p.values.s - s) < 1e-4 &&
          Math.abs(p.values.delta - delta) < 1e-4 &&
          Math.abs(p.values.n - n) < 1e-4 &&
          Math.abs(p.values.tfp - tfp) < 1e-4 &&
          Math.abs(p.values.alpha - alpha) < 1e-4,
      )?.id ?? null
    );
  }, [s, delta, n, tfp, alpha]);

  const applyPreset = (p: SolowPreset) => {
    setS(p.values.s);
    setDelta(p.values.delta);
    setN(p.values.n);
    setTfp(p.values.tfp);
    setAlpha(p.values.alpha);
  };

  const handleReset = () => {
    setS(props.s);
    setDelta(props.delta);
    setN(props.n);
    setTfp(props.tfp);
    setAlpha(props.alpha);
  };

  // --- SVG Panel (a): Diagrama de Solow ---
  const dW = 460;
  const dH = 310;
  const dPad = { top: 26, right: 24, bottom: 42, left: 52 };
  const dPlotW = dW - dPad.left - dPad.right;
  const dPlotH = dH - dPad.top - dPad.bottom;

  const kMax = Math.max(model.kStar * 1.45, model.kGold * 1.25, 0.05);
  const yAtKMax = tfp * Math.pow(kMax, alpha);
  const depAtKMax = model.effDep * kMax;
  const yMax = Math.max(yAtKMax, depAtKMax, model.yStar, model.yGold, 0.05) * 1.12;

  const sxD = (kv: number) => dPad.left + (kv / kMax) * dPlotW;
  const syD = (yv: number) => dPad.top + dPlotH - (yv / yMax) * dPlotH;

  const solowCurves = useMemo(() => {
    const steps = 72;
    const ptsF: string[] = [];
    const ptsSF: string[] = [];
    for (let i = 0; i <= steps; i += 1) {
      const kv = (i / steps) * kMax;
      const fv = tfp * Math.pow(kv, alpha);
      const sfv = s * fv;
      ptsF.push(`${i === 0 ? 'M' : 'L'}${sxD(kv).toFixed(1)},${syD(fv).toFixed(1)}`);
      ptsSF.push(`${i === 0 ? 'M' : 'L'}${sxD(kv).toFixed(1)},${syD(sfv).toFixed(1)}`);
    }
    return {
      pathF: ptsF.join(' '),
      pathSF: ptsSF.join(' '),
    };
  }, [kMax, yMax, tfp, alpha, s]);

  const xStarPx = sxD(model.kStar);
  const yStarPx = syD(model.yStar);
  const iStarPx = syD(model.iStar);
  const xGoldPx = sxD(model.kGold);
  const yGoldPx = syD(model.yGold);
  const iGoldPx = syD(model.effDep * model.kGold);

  // Label placement avoiding overlap between k* and k_ouro
  const kGoldNearStar = Math.abs(xGoldPx - xStarPx) < 44;

  // --- SVG Panel (b): Trajetória temporal (40 períodos) ---
  const tW = 460;
  const tH = 310;
  const tPadL = 48;
  const tPadR = 48;
  const tPlotW = tW - tPadL - tPadR;

  // Upper strip: kₜ (left axis) & yₜ (right axis)
  const topY0 = 30;
  const topY1 = 172;
  const topH = topY1 - topY0;

  // Lower strip: Δy/y (%)
  const botY0 = 204;
  const botY1 = 276;
  const botH = botY1 - botY0;

  const kTrajMax = model.kStar * 1.15;
  const yTrajMax = model.yStar * 1.15;
  const maxGrowth = Math.max(
    0.04,
    ...model.trajectory.map((pt) => pt.growthY * 1.18),
  );

  const sxT = (t: number) => tPadL + (t / 40) * tPlotW;
  const syK = (kv: number) => topY1 - (kv / kTrajMax) * topH;
  const syY = (yv: number) => topY1 - (yv / yTrajMax) * topH;
  const syG = (gv: number) => botY1 - (Math.max(0, gv) / maxGrowth) * botH;

  const trajPaths = useMemo(() => {
    const pK = model.trajectory
      .map((pt, idx) => `${idx === 0 ? 'M' : 'L'}${sxT(pt.t).toFixed(1)},${syK(pt.k).toFixed(1)}`)
      .join(' ');
    const pY = model.trajectory
      .map((pt, idx) => `${idx === 0 ? 'M' : 'L'}${sxT(pt.t).toFixed(1)},${syY(pt.y).toFixed(1)}`)
      .join(' ');
    const pG = model.trajectory
      .map(
        (pt, idx) =>
          `${idx === 0 ? 'M' : 'L'}${sxT(pt.t).toFixed(1)},${syG(pt.growthY).toFixed(1)}`,
      )
      .join(' ');
    const pGArea = `${pG} L${sxT(40).toFixed(1)},${botY1.toFixed(1)} L${sxT(0).toFixed(1)},${botY1.toFixed(1)} Z`;
    return { pK, pY, pG, pGArea };
  }, [model.trajectory, kTrajMax, yTrajMax, maxGrowth]);

  const lastPt = model.trajectory[model.trajectory.length - 1];
  const firstPt = model.trajectory[0];

  const haloProps = {
    paintOrder: 'stroke' as const,
    stroke: 'var(--paper, #f8f7f3)',
    strokeWidth: 3.5,
    strokeLinejoin: 'round' as const,
  };

  return (
    <div
      className="sgl-root"
      role="region"
      aria-label="Laboratório interativo do modelo de crescimento de Solow–Swan"
    >
      <style>{`
        .sgl-root {
          color: var(--ink, #1f2421);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          width: 100%;
          max-width: 100%;
          box-sizing: border-box;
          overflow-x: clip;
        }
        .sgl-root *, .sgl-root *::before, .sgl-root *::after {
          box-sizing: border-box;
        }
        .sgl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line, #dcdad2);
        }
        .sgl-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .sgl-btn {
          min-height: 36px;
          padding: 0.32rem 0.68rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong, #707772);
          background: transparent;
          color: var(--ink, #1f2421);
          font-family: inherit;
          font-size: 0.78rem;
          font-weight: 500;
          cursor: pointer;
          white-space: nowrap;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .sgl-btn:hover {
          background: var(--accent-soft, #e5efea);
          border-color: var(--accent, #214c42);
        }
        .sgl-btn[data-active="true"] {
          background: var(--accent, #214c42);
          color: var(--accent-ink, var(--paper, #f8f7f3));
          border-color: var(--accent, #214c42);
        }
        .sgl-btn--ghost {
          border-color: var(--line, #dcdad2);
          color: var(--muted, #555c57);
        }
        .sgl-btn:focus-visible,
        .sgl-slider:focus-visible {
          outline: 2px solid var(--focus-ring, #214c42);
          outline-offset: 2px;
        }
        .sgl-controls {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
          gap: 0.7rem 0.9rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line, #dcdad2);
        }
        .sgl-control {
          display: flex;
          flex-direction: column;
          gap: 0.25rem;
          min-width: 0;
        }
        .sgl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          font-size: 0.78rem;
        }
        .sgl-label {
          color: var(--muted, #555c57);
          font-weight: 500;
        }
        .sgl-val {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-weight: 600;
          color: var(--ink, #1f2421);
          font-size: 0.8rem;
        }
        .sgl-slider {
          width: 100%;
          accent-color: var(--accent, #214c42);
          cursor: pointer;
          margin: 0;
          min-height: 28px;
        }
        .sgl-kpis {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.55rem;
          padding: 0.75rem 0;
        }
        .sgl-kpi {
          background: var(--surface, #efede6);
          border: 1px solid var(--line, #dcdad2);
          border-radius: 8px;
          padding: 0.55rem 0.65rem;
          display: flex;
          flex-direction: column;
          gap: 0.16rem;
          min-width: 0;
        }
        .sgl-kpi-label {
          font-size: 0.72rem;
          color: var(--muted, #555c57);
          font-weight: 500;
        }
        .sgl-kpi-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 1rem;
          font-weight: 700;
          color: var(--ink, #1f2421);
        }
        .sgl-kpi-sub {
          font-size: 0.71rem;
          color: var(--muted, #555c57);
          line-height: 1.3;
        }
        .sgl-badge {
          display: inline-block;
          margin-top: 0.12rem;
          padding: 0.1rem 0.42rem;
          border-radius: 999px;
          font-size: 0.68rem;
          font-weight: 700;
          width: fit-content;
        }
        .sgl-badge--ok {
          background: var(--ok-soft, #e3f1ea);
          color: var(--ok, #1e6647);
        }
        .sgl-badge--warn {
          background: var(--warn-soft, #f7eae4);
          color: var(--warn, #9e4d34);
        }
        .sgl-badge--accent {
          background: var(--accent-soft, #e5efea);
          color: var(--accent, #214c42);
        }
        .sgl-charts {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.75rem;
          padding-top: 0.2rem;
        }
        .sgl-panel {
          background: var(--paper, #f8f7f3);
          border: 1px solid var(--line, #dcdad2);
          border-radius: 10px;
          padding: 0.6rem 0.65rem 0.5rem;
          display: flex;
          flex-direction: column;
          gap: 0.35rem;
          min-width: 0;
        }
        .sgl-panel-title {
          font-size: 0.8rem;
          font-weight: 700;
          color: var(--ink, #1f2421);
          margin: 0;
        }
        .sgl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.8rem;
          font-size: 0.71rem;
          color: var(--muted, #555c57);
          align-items: center;
        }
        .sgl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.32rem;
        }
        .sgl-swatch {
          display: inline-block;
          width: 14px;
          height: 3px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .sgl-swatch--dashed {
          height: 0;
          border-top: 2.5px dashed currentColor;
          background: transparent !important;
        }
        .sgl-note {
          margin-top: 0.65rem;
          padding: 0.55rem 0.75rem;
          border-radius: 8px;
          background: var(--surface, #efede6);
          border-left: 3px solid var(--accent, #214c42);
          font-size: 0.78rem;
          line-height: 1.48;
          color: var(--muted, #555c57);
        }
        .sgl-note--warn {
          border-left-color: var(--warn, #9e4d34);
          background: var(--warn-soft, #f7eae4);
          color: var(--ink, #1f2421);
        }
        @media (max-width: 720px) {
          .sgl-charts {
            grid-template-columns: 1fr;
          }
          .sgl-kpis {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
        }
        @media (max-width: 480px) {
          .sgl-btn {
            min-height: 44px;
          }
          .sgl-controls {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      <div className="sgl-header">
        <div className="sgl-presets" role="group" aria-label="Cenários pré-definidos">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              className="sgl-btn"
              data-active={activePreset === p.id ? 'true' : 'false'}
              aria-pressed={activePreset === p.id}
              onClick={() => applyPreset(p)}
            >
              {p.label}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="sgl-btn sgl-btn--ghost"
          onClick={handleReset}
        >
          Redefinir
        </button>
      </div>

      <div className="sgl-controls">
        <div className="sgl-control">
          <div className="sgl-control-top">
            <label htmlFor={`${uid}-s`} className="sgl-label">
              Poupança (s)
            </label>
            <span className="sgl-val">{formatPctPt(s, 0)}</span>
          </div>
          <input
            id={`${uid}-s`}
            className="sgl-slider"
            type="range"
            min={0.05}
            max={0.6}
            step={0.01}
            value={s}
            onChange={(e) => setS(Number(e.target.value))}
          />
        </div>

        <div className="sgl-control">
          <div className="sgl-control-top">
            <label htmlFor={`${uid}-delta`} className="sgl-label">
              Depreciação (δ)
            </label>
            <span className="sgl-val">{formatPctPt(delta, 1)}</span>
          </div>
          <input
            id={`${uid}-delta`}
            className="sgl-slider"
            type="range"
            min={0.01}
            max={0.15}
            step={0.005}
            value={delta}
            onChange={(e) => setDelta(Number(e.target.value))}
          />
        </div>

        <div className="sgl-control">
          <div className="sgl-control-top">
            <label htmlFor={`${uid}-n`} className="sgl-label">
              Cresc. populacional (n)
            </label>
            <span className="sgl-val">{formatPctPt(n, 1)}</span>
          </div>
          <input
            id={`${uid}-n`}
            className="sgl-slider"
            type="range"
            min={0}
            max={0.05}
            step={0.005}
            value={n}
            onChange={(e) => setN(Number(e.target.value))}
          />
        </div>

        <div className="sgl-control">
          <div className="sgl-control-top">
            <label htmlFor={`${uid}-tfp`} className="sgl-label">
              Produtividade (A)
            </label>
            <span className="sgl-val">{formatPt(tfp, 2)}</span>
          </div>
          <input
            id={`${uid}-tfp`}
            className="sgl-slider"
            type="range"
            min={0.5}
            max={3.0}
            step={0.05}
            value={tfp}
            onChange={(e) => setTfp(Number(e.target.value))}
          />
        </div>

        <div className="sgl-control">
          <div className="sgl-control-top">
            <label htmlFor={`${uid}-alpha`} className="sgl-label">
              Partic. do capital (α)
            </label>
            <span className="sgl-val">{formatPt(alpha, 2)}</span>
          </div>
          <input
            id={`${uid}-alpha`}
            className="sgl-slider"
            type="range"
            min={0.2}
            max={0.5}
            step={0.01}
            value={alpha}
            onChange={(e) => setAlpha(Number(e.target.value))}
          />
        </div>
      </div>

      <div className="sgl-kpis">
        <div className="sgl-kpi">
          <span className="sgl-kpi-label">Capital estacionário (k*)</span>
          <span className="sgl-kpi-value">{formatPt(model.kStar, 2)}</span>
          <span className="sgl-kpi-sub">
            k<sub>ouro</sub> = {formatPt(model.kGold, 2)}
          </span>
        </div>

        <div className="sgl-kpi">
          <span className="sgl-kpi-label">Produto estacionário (y*)</span>
          <span className="sgl-kpi-value">{formatPt(model.yStar, 2)}</span>
          <span className="sgl-kpi-sub">
            s·y* = {formatPt(model.iStar, 2)}
          </span>
        </div>

        <div className="sgl-kpi">
          <span className="sgl-kpi-label">Consumo estacionário (c*)</span>
          <span className="sgl-kpi-value">{formatPt(model.cStar, 2)}</span>
          <span className="sgl-kpi-sub">
            c<sub>ouro</sub> = {formatPt(model.cGold, 2)}
          </span>
        </div>

        <div className="sgl-kpi">
          <span className="sgl-kpi-label">
            Regra de Ouro (s<sub>ouro</sub> = α)
          </span>
          <span className="sgl-kpi-value">{formatPctPt(model.sGold, 0)}</span>
          <span
            className={`sgl-badge ${
              model.regime === 'ouro'
                ? 'sgl-badge--ok'
                : model.regime === 'sobre'
                  ? 'sgl-badge--warn'
                  : 'sgl-badge--accent'
            }`}
          >
            {model.regime === 'ouro'
              ? 'Na Regra de Ouro'
              : model.regime === 'sobre'
                ? 'Sobreacumulação (s > α)'
                : 'Abaixo da Regra (s < α)'}
          </span>
        </div>
      </div>

      <div className="sgl-charts">
        {/* Painel (a): Diagrama de Solow */}
        <div className="sgl-panel">
          <p className="sgl-panel-title">(a) Diagrama de Solow–Swan e Regra de Ouro</p>
          <div className="sgl-legend">
            <span className="sgl-legend-item">
              <span
                className="sgl-swatch"
                style={{ background: 'var(--chart-1, #006ba4)' }}
              />
              <span>
                f(k) = Ak<sup>α</sup>
              </span>
            </span>
            <span className="sgl-legend-item">
              <span
                className="sgl-swatch"
                style={{ background: 'var(--chart-3, #007556)' }}
              />
              sf(k)
            </span>
            <span className="sgl-legend-item">
              <span
                className="sgl-swatch sgl-swatch--dashed"
                style={{ color: 'var(--chart-2, #b85000)' }}
              />
              (δ + n)k
            </span>
          </div>

          <svg
            viewBox={`0 0 ${dW} ${dH}`}
            width="100%"
            role="img"
            aria-label={`Diagrama de Solow com k estrela igual a ${formatPt(model.kStar, 2)}, produto y estrela igual a ${formatPt(model.yStar, 2)} e consumo c estrela igual a ${formatPt(model.cStar, 2)}`}
          >
            {/* Grade horizontal sutil */}
            {[0.25, 0.5, 0.75, 1].map((frac) => {
              const yv = frac * yMax;
              const py = syD(yv);
              return (
                <g key={frac}>
                  <line
                    x1={dPad.left}
                    y1={py}
                    x2={dW - dPad.right}
                    y2={py}
                    stroke="var(--line, #dcdad2)"
                    strokeWidth={1}
                  />
                  <text
                    x={dPad.left - 7}
                    y={py + 3.5}
                    textAnchor="end"
                    fontSize={10}
                    fill="var(--muted, #555c57)"
                  >
                    {formatPt(yv, 1)}
                  </text>
                </g>
              );
            })}

            {/* Eixos principais */}
            <line
              x1={dPad.left}
              y1={dPad.top}
              x2={dPad.left}
              y2={dH - dPad.bottom}
              stroke="var(--border-strong, #707772)"
              strokeWidth={1.3}
            />
            <line
              x1={dPad.left}
              y1={dH - dPad.bottom}
              x2={dW - dPad.right}
              y2={dH - dPad.bottom}
              stroke="var(--border-strong, #707772)"
              strokeWidth={1.3}
            />

            {/* Títulos dos eixos */}
            <text
              x={dW - dPad.right}
              y={dH - 8}
              textAnchor="end"
              fontSize={10.5}
              fontWeight={600}
              fill="var(--muted, #555c57)"
            >
              Capital por trabalhador (k)
            </text>
            <text
              x={dPad.left - 38}
              y={dPad.top - 8}
              fontSize={10.5}
              fontWeight={600}
              fill="var(--muted, #555c57)"
            >
              y, sf(k)
            </text>

            {/* Guia vertical Regra de Ouro k_ouro */}
            <line
              x1={xGoldPx}
              y1={yGoldPx}
              x2={xGoldPx}
              y2={dH - dPad.bottom}
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth={1.3}
              strokeDasharray="3 3"
            />
            <circle
              cx={xGoldPx}
              cy={yGoldPx}
              r={3.5}
              fill="var(--paper, #f8f7f3)"
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth={2}
            />
            <circle
              cx={xGoldPx}
              cy={iGoldPx}
              r={3}
              fill="var(--chart-4, #9c3a70)"
            />

            {/* Segmento de consumo c* = f(k*) - sf(k*) */}
            <line
              x1={xStarPx}
              y1={yStarPx}
              x2={xStarPx}
              y2={iStarPx}
              stroke="var(--accent, #214c42)"
              strokeWidth={4.5}
              strokeLinecap="round"
              opacity={0.75}
            />

            {/* Guia vertical k* */}
            <line
              x1={xStarPx}
              y1={iStarPx}
              x2={xStarPx}
              y2={dH - dPad.bottom}
              stroke="var(--accent, #214c42)"
              strokeWidth={1.4}
              strokeDasharray="4 3"
            />

            {/* Curvas principais */}
            <path
              d={solowCurves.pathF}
              fill="none"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth={2.4}
            />
            <path
              d={solowCurves.pathSF}
              fill="none"
              stroke="var(--chart-3, #007556)"
              strokeWidth={2.4}
            />
            <line
              x1={sxD(0)}
              y1={syD(0)}
              x2={sxD(kMax)}
              y2={syD(depAtKMax)}
              stroke="var(--chart-2, #b85000)"
              strokeWidth={2}
              strokeDasharray="6 4"
            />

            {/* Pontos de equilíbrio (k*, y*) e (k*, sf(k*)) */}
            <circle
              cx={xStarPx}
              cy={yStarPx}
              r={4.5}
              fill="var(--chart-1, #006ba4)"
              stroke="var(--paper, #f8f7f3)"
              strokeWidth={1.6}
            />
            <circle
              cx={xStarPx}
              cy={iStarPx}
              r={4.8}
              fill="var(--chart-3, #007556)"
              stroke="var(--paper, #f8f7f3)"
              strokeWidth={1.6}
            />

            {/* Rótulo do consumo c* */}
            <text
              x={xStarPx + (xStarPx > dW - 95 ? -9 : 9)}
              y={(yStarPx + iStarPx) / 2 + 4}
              textAnchor={xStarPx > dW - 95 ? 'end' : 'start'}
              fontSize={11}
              fontWeight={700}
              fill="var(--accent, #214c42)"
              {...haloProps}
            >
              c* = {formatPt(model.cStar, 2)}
            </text>

            {/* Rótulos nas extremidades das curvas */}
            <text
              x={sxD(kMax * 0.94)}
              y={Math.max(dPad.top + 12, syD(tfp * Math.pow(kMax * 0.94, alpha)) - 7)}
              textAnchor="end"
              fontSize={10.5}
              fontWeight={700}
              fill="var(--chart-1, #006ba4)"
              {...haloProps}
            >
              f(k)
            </text>
            <text
              x={sxD(kMax * 0.96)}
              y={syD(s * tfp * Math.pow(kMax * 0.96, alpha)) + 14}
              textAnchor="end"
              fontSize={10.5}
              fontWeight={700}
              fill="var(--chart-3, #007556)"
              {...haloProps}
            >
              sf(k)
            </text>

            {/* Rótulos no eixo x: k* e k ouro */}
            <text
              x={xStarPx}
              y={dH - dPad.bottom + 15}
              textAnchor="middle"
              fontSize={11}
              fontWeight={700}
              fill="var(--accent, #214c42)"
              {...haloProps}
            >
              k* ({formatPt(model.kStar, 1)})
            </text>
            <text
              x={xGoldPx}
              y={dH - dPad.bottom + (kGoldNearStar ? 27 : 15)}
              textAnchor="middle"
              fontSize={10}
              fontWeight={600}
              fill="var(--chart-4, #9c3a70)"
              {...haloProps}
            >
              k ouro
            </text>
          </svg>
        </div>

        {/* Painel (b): Trajetória temporal em 40 períodos */}
        <div className="sgl-panel">
          <p className="sgl-panel-title">
            (b) Convergência em 40 períodos (k₀ = 0,4 k*)
          </p>
          <div className="sgl-legend">
            <span className="sgl-legend-item">
              <span
                className="sgl-swatch"
                style={{ background: 'var(--chart-1, #006ba4)' }}
              />
              kₜ (eixo esq.)
            </span>
            <span className="sgl-legend-item">
              <span
                className="sgl-swatch sgl-swatch--dashed"
                style={{ color: 'var(--chart-3, #007556)' }}
              />
              yₜ (eixo dir.)
            </span>
            <span className="sgl-legend-item">
              <span
                className="sgl-swatch"
                style={{ background: 'var(--chart-2, #b85000)' }}
              />
              Δy/y (%)
            </span>
          </div>

          <svg
            viewBox={`0 0 ${tW} ${tH}`}
            width="100%"
            role="img"
            aria-label={`Trajetória temporal em 40 períodos mostrando capital k e produto y convergindo aos níveis estacionários e taxa de crescimento delta y sobre y convergindo para zero por cento`}
          >
            {/* Subgráfico superior: kₜ e yₜ */}
            {[0, 0.5, 1].map((frac) => {
              const py = topY1 - frac * topH;
              return (
                <g key={`top-${frac}`}>
                  <line
                    x1={tPadL}
                    y1={py}
                    x2={tW - tPadR}
                    y2={py}
                    stroke="var(--line, #dcdad2)"
                    strokeWidth={1}
                  />
                  <text
                    x={tPadL - 6}
                    y={py + 3.5}
                    textAnchor="end"
                    fontSize={9.5}
                    fill="var(--chart-1, #006ba4)"
                  >
                    {formatPt(frac * kTrajMax, 1)}
                  </text>
                  <text
                    x={tW - tPadR + 6}
                    y={py + 3.5}
                    textAnchor="start"
                    fontSize={9.5}
                    fill="var(--chart-3, #007556)"
                  >
                    {formatPt(frac * yTrajMax, 1)}
                  </text>
                </g>
              );
            })}

            {/* Assíntotas k* e y* */}
            <line
              x1={tPadL}
              y1={syK(model.kStar)}
              x2={tW - tPadR}
              y2={syK(model.kStar)}
              stroke="var(--border-strong, #707772)"
              strokeWidth={1}
              strokeDasharray="3 3"
            />

            {/* Eixos superior */}
            <line
              x1={tPadL}
              y1={topY0}
              x2={tPadL}
              y2={topY1}
              stroke="var(--border-strong, #707772)"
              strokeWidth={1.2}
            />
            <line
              x1={tW - tPadR}
              y1={topY0}
              x2={tW - tPadR}
              y2={topY1}
              stroke="var(--border-strong, #707772)"
              strokeWidth={1.2}
            />
            <line
              x1={tPadL}
              y1={topY1}
              x2={tW - tPadR}
              y2={topY1}
              stroke="var(--border-strong, #707772)"
              strokeWidth={1.2}
            />

            {/* Curvas kₜ e yₜ */}
            <path
              d={trajPaths.pK}
              fill="none"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth={2.4}
            />
            <path
              d={trajPaths.pY}
              fill="none"
              stroke="var(--chart-3, #007556)"
              strokeWidth={2.3}
              strokeDasharray="6 3"
            />

            <text
              x={tPadL + 6}
              y={topY0 + 12}
              fontSize={9.5}
              fontWeight={600}
              fill="var(--muted, #555c57)"
              {...haloProps}
            >
              Assíntota: k* = {formatPt(model.kStar, 2)} · y* = {formatPt(model.yStar, 2)}
            </text>
            <text
              x={tPadL - 6}
              y={topY0 - 14}
              textAnchor="end"
              fontSize={9.5}
              fontWeight={700}
              fill="var(--chart-1, #006ba4)"
            >
              kₜ
            </text>
            <text
              x={tW - tPadR + 6}
              y={topY0 - 14}
              textAnchor="start"
              fontSize={9.5}
              fontWeight={700}
              fill="var(--chart-3, #007556)"
            >
              yₜ
            </text>

            {/* Subgráfico inferior: taxa de crescimento Δy/y */}
            <text
              x={tPadL}
              y={botY0 - 7}
              fontSize={10}
              fontWeight={700}
              fill="var(--chart-2, #b85000)"
            >
              Taxa de crescimento do produto por trabalhador (Δy/y)
            </text>
            <line
              x1={tPadL}
              y1={botY0}
              x2={tW - tPadR}
              y2={botY0}
              stroke="var(--line, #dcdad2)"
              strokeWidth={1}
            />
            <line
              x1={tPadL}
              y1={botY0}
              x2={tPadL}
              y2={botY1}
              stroke="var(--border-strong, #707772)"
              strokeWidth={1.2}
            />
            <line
              x1={tPadL}
              y1={botY1}
              x2={tW - tPadR}
              y2={botY1}
              stroke="var(--border-strong, #707772)"
              strokeWidth={1.3}
            />

            <path
              d={trajPaths.pGArea}
              fill="var(--chart-2, #b85000)"
              opacity={0.14}
            />
            <path
              d={trajPaths.pG}
              fill="none"
              stroke="var(--chart-2, #b85000)"
              strokeWidth={2.2}
            />

            <text
              x={tPadL - 6}
              y={botY0 + 4}
              textAnchor="end"
              fontSize={9.5}
              fill="var(--muted, #555c57)"
            >
              {formatPctPt(maxGrowth, 1)}
            </text>
            <text
              x={tPadL - 6}
              y={botY1 + 3}
              textAnchor="end"
              fontSize={9.5}
              fill="var(--muted, #555c57)"
            >
              0,0%
            </text>

            {/* Valores inicial e final de Δy/y */}
            <circle
              cx={sxT(0)}
              cy={syG(firstPt.growthY)}
              r={3.2}
              fill="var(--chart-2, #b85000)"
            />
            <text
              x={sxT(1) + 4}
              y={Math.max(botY0 + 11, syG(firstPt.growthY) - 4)}
              fontSize={9.8}
              fontWeight={700}
              fill="var(--chart-2, #b85000)"
              {...haloProps}
            >
              t=0: {formatPctPt(firstPt.growthY, 1)}
            </text>
            <circle
              cx={sxT(40)}
              cy={syG(lastPt.growthY)}
              r={3.2}
              fill="var(--chart-2, #b85000)"
            />
            <text
              x={sxT(40) - 4}
              y={botY1 - 7}
              textAnchor="end"
              fontSize={9.8}
              fontWeight={700}
              fill="var(--chart-2, #b85000)"
              {...haloProps}
            >
              t=40: {formatPctPt(lastPt.growthY, 2)} → 0%
            </text>

            {/* Ticks do tempo */}
            {[0, 10, 20, 30, 40].map((tick) => (
              <text
                key={tick}
                x={sxT(tick)}
                y={tH - 12}
                textAnchor="middle"
                fontSize={10}
                fill="var(--muted, #555c57)"
              >
                t={tick}
              </text>
            ))}
          </svg>
        </div>
      </div>

      <div className={`sgl-note ${model.regime === 'sobre' ? 'sgl-note--warn' : ''}`}>
        {model.regime === 'sobre' ? (
          <>
            <strong>Ineficiência dinâmica detectada:</strong> a taxa de poupança (
            {formatPctPt(s, 0)}) supera a Regra de Ouro (s<sub>ouro</sub> = α ={' '}
            {formatPctPt(model.sGold, 0)}). O capital estacionário k* = {formatPt(model.kStar, 2)}{' '}
            excede k<sub>ouro</sub> = {formatPt(model.kGold, 2)}, de modo que reduzir s elevaria o
            consumo permanente de {formatPt(model.cStar, 2)} até {formatPt(model.cGold, 2)}.
          </>
        ) : model.regime === 'ouro' ? (
          <>
            <strong>Consumo estacionário maximizado:</strong> com s ≈ α ={' '}
            {formatPctPt(model.sGold, 0)}, a inclinação de f(k) iguala (δ + n) em k* ≈ k
            <sub>ouro</sub> = {formatPt(model.kGold, 2)}, atingindo o teto sustentável de consumo c*
            = {formatPt(model.cStar, 2)}.
          </>
        ) : (
          <>
            <strong>Efeito de nível vs. taxa:</strong> partindo de k₀ = 0,4 k*, a economia cresce a{' '}
            {formatPctPt(firstPt.growthY, 1)} no início e desacelera até{' '}
            {formatPctPt(lastPt.growthY, 2)} no período 40. Sem progresso tecnológico contínuo,
            aumentar s ou A eleva o <em>nível</em> de y*, mas a taxa de crescimento estacionária
            converge para zero.
          </>
        )}
      </div>
    </div>
  );
}

export const solowGrowthLabWidget: WidgetDefinition<SolowGrowthLabProps> = {
  id: 'solow-growth-lab',
  bookSlug: 'macroeconomia-bancos-centrais',
  kind: 'interactive_lab',
  title: 'Laboratório de Crescimento de Solow–Swan e Regra de Ouro',
  propsSchema: solowGrowthLabPropsSchema,
  defaultProps: SOLOW_GROWTH_LAB_DEFAULT_PROPS,
  Component: SolowGrowthLabComponent,
};

export default solowGrowthLabWidget;
