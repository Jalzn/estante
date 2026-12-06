import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const isMpPhillipsLabPropsSchema = z
  .object({
    demandShock: z.number().min(-4).max(4).default(0),
    supplyShock: z.number().min(-3).max(3).default(0),
    expectations: z.enum(['adaptativas', 'ancoradas']).default('ancoradas'),
    phiPi: z.number().min(0.5).max(2.5).default(1.5),
  })
  .strict();

export type IsMpPhillipsLabProps = z.infer<typeof isMpPhillipsLabPropsSchema>;

export const IS_MP_PHILLIPS_LAB_DEFAULT_PROPS: IsMpPhillipsLabProps = {
  demandShock: 0,
  supplyShock: 0,
  expectations: 'ancoradas',
  phiPi: 1.5,
};

interface IsMpPreset {
  id: 'equilibrio' | 'boom' | 'petroleo';
  label: string;
  values: IsMpPhillipsLabProps;
}

const PRESETS: IsMpPreset[] = [
  {
    id: 'equilibrio',
    label: 'Equilíbrio',
    values: { demandShock: 0, supplyShock: 0, expectations: 'ancoradas', phiPi: 1.5 },
  },
  {
    id: 'boom',
    label: 'Boom de demanda',
    values: { demandShock: 2.5, supplyShock: 0, expectations: 'ancoradas', phiPi: 1.5 },
  },
  {
    id: 'petroleo',
    label: 'Choque de petróleo',
    values: { demandShock: 0, supplyShock: 2.0, expectations: 'adaptativas', phiPi: 1.5 },
  },
];

const PI_STAR = 2.0;
const R_STAR = 2.0;
const SIGMA = 1.0; // sensibilidade do hiato ao juro real
const KAPPA = 0.5; // inclinação da Curva de Phillips
const SHOCK_RHO = 0.55; // persistência trimestral do choque inicial

function formatPt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return '—';
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  const formatted = safe.toFixed(digits).replace('.', ',');
  return safe < 0 ? formatted.replace('-', '−') : formatted;
}

function formatSignedPt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return '—';
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  const sign = safe > 0 ? '+' : safe < 0 ? '−' : '';
  return `${sign}${Math.abs(safe).toFixed(digits).replace('.', ',')}`;
}

interface QuarterPoint {
  t: number;
  x: number;
  pi: number;
  r: number;
  piExp: number;
}

function simulateIsMpPc(
  demandShock: number,
  supplyShock: number,
  expectations: 'adaptativas' | 'ancoradas',
  phiPi: number,
  horizon = 12,
): QuarterPoint[] {
  const out: QuarterPoint[] = [
    { t: 0, x: 0, pi: PI_STAR, r: R_STAR, piExp: PI_STAR },
  ];

  let prevPi = PI_STAR;
  for (let t = 1; t <= horizon; t += 1) {
    const decay = Math.pow(SHOCK_RHO, t - 1);
    const d = demandShock * decay;
    const s = supplyShock * decay;

    const piExp = expectations === 'ancoradas' ? PI_STAR : prevPi;
    const piExpGap = piExp - PI_STAR;

    // Sistema linear exato:
    // IS: x = -SIGMA * (r - R_STAR) + d
    // MP + Fisher: i = R_STAR + PI_STAR + phiPi*(pi - PI_STAR), r = i - piExp
    //   => r - R_STAR = phiPi*(pi - PI_STAR) - piExpGap
    // PC: pi - PI_STAR = piExpGap + KAPPA * x + s
    const denom = 1 + KAPPA * SIGMA * phiPi;
    const piGap = ((1 + KAPPA * SIGMA) * piExpGap + KAPPA * d + s) / denom;
    const pi = PI_STAR + piGap;
    const r = R_STAR + phiPi * piGap - piExpGap;
    const x = -SIGMA * (r - R_STAR) + d;

    out.push({ t, x, pi, r, piExp });
    prevPi = pi;
  }
  return out;
}

function IsMpPhillipsLabComponent(props: IsMpPhillipsLabProps) {
  const uid = useId();
  const [demandShock, setDemandShock] = useState(props.demandShock);
  const [supplyShock, setSupplyShock] = useState(props.supplyShock);
  const [expectations, setExpectations] = useState<'adaptativas' | 'ancoradas'>(
    props.expectations,
  );
  const [phiPi, setPhiPi] = useState(props.phiPi);

  useEffect(() => {
    setDemandShock(props.demandShock);
    setSupplyShock(props.supplyShock);
    setExpectations(props.expectations);
    setPhiPi(props.phiPi);
  }, [props.demandShock, props.supplyShock, props.expectations, props.phiPi]);

  const activeSeries = useMemo(
    () => simulateIsMpPc(demandShock, supplyShock, expectations, phiPi, 12),
    [demandShock, supplyShock, expectations, phiPi],
  );

  const anchoredRefSeries = useMemo(
    () => simulateIsMpPc(demandShock, supplyShock, 'ancoradas', phiPi, 12),
    [demandShock, supplyShock, phiPi],
  );

  const impact = activeSeries[1];
  const q2 = activeSeries[2];
  const q12 = activeSeries[12];
  const isUnstable = expectations === 'adaptativas' && phiPi <= 1.0 + 1e-9;

  const activePreset = useMemo(() => {
    return (
      PRESETS.find(
        (p) =>
          Math.abs(p.values.demandShock - demandShock) < 1e-4 &&
          Math.abs(p.values.supplyShock - supplyShock) < 1e-4 &&
          p.values.expectations === expectations &&
          Math.abs(p.values.phiPi - phiPi) < 1e-4,
      )?.id ?? null
    );
  }, [demandShock, supplyShock, expectations, phiPi]);

  const applyPreset = (p: IsMpPreset) => {
    setDemandShock(p.values.demandShock);
    setSupplyShock(p.values.supplyShock);
    setExpectations(p.values.expectations);
    setPhiPi(p.values.phiPi);
  };

  const handleReset = () => {
    setDemandShock(props.demandShock);
    setSupplyShock(props.supplyShock);
    setExpectations(props.expectations);
    setPhiPi(props.phiPi);
  };

  // --- Shared SVG geometry for IS-MP and PC ---
  const pW = 420;
  const pH = 264;
  const pad = { top: 24, right: 24, bottom: 38, left: 48 };
  const plotW = pW - pad.left - pad.right;
  const plotH = pH - pad.top - pad.bottom;

  const xMin = -5;
  const xMax = 5;
  const rMin = -3;
  const rMax = 7;
  const piMin = -2;
  const piMax = 8;

  const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
  const sx = (xv: number) => pad.left + ((xv - xMin) / (xMax - xMin)) * plotW;
  const syR = (rv: number) => pad.top + plotH - ((rv - rMin) / (rMax - rMin)) * plotH;
  const syPi = (piv: number) => pad.top + plotH - ((piv - piMin) / (piMax - piMin)) * plotH;

  // IS line helper: r = R_STAR + (d - x)/SIGMA clipped to plot box
  const buildIsLine = (d: number) => {
    const pts: Array<[number, number]> = [];
    for (let i = 0; i <= 40; i += 1) {
      const xv = xMin + (i / 40) * (xMax - xMin);
      const rv = R_STAR + (d - xv) / SIGMA;
      if (rv >= rMin && rv <= rMax) {
        pts.push([sx(xv), syR(rv)]);
      }
    }
    return pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
  };

  // PC line helper: pi = piExp + KAPPA*x + s clipped to plot box
  const buildPcLine = (piBase: number, s: number) => {
    const pts: Array<[number, number]> = [];
    for (let i = 0; i <= 40; i += 1) {
      const xv = xMin + (i / 40) * (xMax - xMin);
      const piv = piBase + KAPPA * xv + s;
      if (piv >= piMin && piv <= piMax) {
        pts.push([sx(xv), syPi(piv)]);
      }
    }
    return pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
  };

  const is0Path = useMemo(() => buildIsLine(0), []);
  const is1Path = useMemo(() => buildIsLine(demandShock), [demandShock]);
  const pc0Path = useMemo(() => buildPcLine(PI_STAR, 0), []);
  const pc1Path = useMemo(() => buildPcLine(PI_STAR, supplyShock), [supplyShock]);
  const pc2Path = useMemo(
    () => buildPcLine(impact.pi, supplyShock * SHOCK_RHO),
    [impact.pi, supplyShock],
  );

  // --- Mini-gráfico 12 trimestres ---
  const tW = 860;
  const tH = 196;
  const tPad = { top: 24, right: 24, bottom: 32, left: 48 };
  const tPlotW = tW - tPad.left - tPad.right;
  const tPlotH = tH - tPad.top - tPad.bottom;

  const allVals = [
    ...activeSeries.flatMap((pt) => [pt.pi, pt.x]),
    ...anchoredRefSeries.map((pt) => pt.pi),
    PI_STAR,
    0,
  ];
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const tYMin = Math.max(-10, Math.min(-2.5, Math.floor(rawMin - 0.8)));
  const tYMax = Math.min(14, Math.max(5.5, Math.ceil(rawMax + 0.8)));

  const sxQ = (t: number) => tPad.left + (t / 12) * tPlotW;
  const syQ = (v: number) =>
    tPad.top + tPlotH - ((clamp(v, tYMin, tYMax) - tYMin) / (tYMax - tYMin)) * tPlotH;

  const pathPi = activeSeries
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'}${sxQ(pt.t).toFixed(1)},${syQ(pt.pi).toFixed(1)}`)
    .join(' ');
  const pathX = activeSeries
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'}${sxQ(pt.t).toFixed(1)},${syQ(pt.x).toFixed(1)}`)
    .join(' ');
  const pathPiAnchored = anchoredRefSeries
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'}${sxQ(pt.t).toFixed(1)},${syQ(pt.pi).toFixed(1)}`)
    .join(' ');

  const haloProps = {
    paintOrder: 'stroke' as const,
    stroke: 'var(--paper, #f8f7f3)',
    strokeWidth: 3.5,
    strokeLinejoin: 'round' as const,
  };

  const hasShock = Math.abs(demandShock) > 1e-4 || Math.abs(supplyShock) > 1e-4;
  const showAdaptiveShift = expectations === 'adaptativas' && Math.abs(impact.pi - PI_STAR) > 0.08;

  return (
    <div
      className="imp-root"
      role="region"
      aria-label="Laboratório interativo do modelo IS–MP e Curva de Phillips com expectativas ancoradas ou adaptativas"
    >
      <style>{`
        .imp-root {
          color: var(--ink, #1f2421);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          width: 100%;
          max-width: 100%;
          box-sizing: border-box;
          overflow-x: clip;
        }
        .imp-root *, .imp-root *::before, .imp-root *::after {
          box-sizing: border-box;
        }
        .imp-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line, #dcdad2);
        }
        .imp-group {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .imp-btn {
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
        .imp-btn:hover {
          background: var(--accent-soft, #e5efea);
          border-color: var(--accent, #214c42);
        }
        .imp-btn[data-active="true"] {
          background: var(--accent, #214c42);
          color: var(--accent-ink, var(--paper, #f8f7f3));
          border-color: var(--accent, #214c42);
        }
        .imp-btn--ghost {
          border-color: var(--line, #dcdad2);
          color: var(--muted, #555c57);
        }
        .imp-btn:focus-visible,
        .imp-slider:focus-visible {
          outline: 2px solid var(--focus-ring, #214c42);
          outline-offset: 2px;
        }
        .imp-controls {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
          gap: 0.75rem 0.95rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line, #dcdad2);
          align-items: end;
        }
        .imp-control {
          display: flex;
          flex-direction: column;
          gap: 0.28rem;
          min-width: 0;
        }
        .imp-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          font-size: 0.78rem;
        }
        .imp-label {
          color: var(--muted, #555c57);
          font-weight: 500;
        }
        .imp-val {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-weight: 600;
          color: var(--ink, #1f2421);
          font-size: 0.8rem;
        }
        .imp-slider {
          width: 100%;
          accent-color: var(--accent, #214c42);
          cursor: pointer;
          margin: 0;
          min-height: 28px;
        }
        .imp-seg {
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 0.25rem;
        }
        .imp-kpis {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.55rem;
          padding: 0.75rem 0;
        }
        .imp-kpi {
          background: var(--surface, #efede6);
          border: 1px solid var(--line, #dcdad2);
          border-radius: 8px;
          padding: 0.52rem 0.65rem;
          display: flex;
          flex-direction: column;
          gap: 0.14rem;
          min-width: 0;
        }
        .imp-kpi-label {
          font-size: 0.72rem;
          color: var(--muted, #555c57);
          font-weight: 500;
        }
        .imp-kpi-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.98rem;
          font-weight: 700;
          color: var(--ink, #1f2421);
        }
        .imp-kpi-sub {
          font-size: 0.7rem;
          color: var(--muted, #555c57);
        }
        .imp-banner {
          margin-bottom: 0.65rem;
          padding: 0.48rem 0.75rem;
          border-radius: 8px;
          font-size: 0.78rem;
          font-weight: 600;
          border: 1px solid var(--warn, #9e4d34);
          background: var(--warn-soft, #f7eae4);
          color: var(--warn, #9e4d34);
        }
        .imp-dual {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.75rem;
        }
        .imp-panel {
          background: var(--paper, #f8f7f3);
          border: 1px solid var(--line, #dcdad2);
          border-radius: 10px;
          padding: 0.58rem 0.65rem 0.45rem;
          display: flex;
          flex-direction: column;
          gap: 0.3rem;
          min-width: 0;
        }
        .imp-panel--full {
          margin-top: 0.75rem;
        }
        .imp-panel-title {
          font-size: 0.8rem;
          font-weight: 700;
          color: var(--ink, #1f2421);
          margin: 0;
        }
        .imp-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.85rem;
          font-size: 0.71rem;
          color: var(--muted, #555c57);
          align-items: center;
        }
        .imp-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.32rem;
        }
        .imp-swatch {
          display: inline-block;
          width: 14px;
          height: 3px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .imp-swatch--dashed {
          height: 0;
          border-top: 2.5px dashed currentColor;
          background: transparent !important;
        }
        .imp-note {
          margin-top: 0.65rem;
          padding: 0.55rem 0.75rem;
          border-radius: 8px;
          background: var(--surface, #efede6);
          border-left: 3px solid var(--accent, #214c42);
          font-size: 0.78rem;
          line-height: 1.48;
          color: var(--muted, #555c57);
        }
        @media (max-width: 720px) {
          .imp-dual {
            grid-template-columns: 1fr;
          }
          .imp-kpis {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
        }
        @media (max-width: 480px) {
          .imp-btn {
            min-height: 44px;
          }
          .imp-controls {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      <div className="imp-header">
        <div className="imp-group" role="group" aria-label="Cenários macroeconômicos">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              className="imp-btn"
              data-active={activePreset === p.id ? 'true' : 'false'}
              aria-pressed={activePreset === p.id}
              onClick={() => applyPreset(p)}
            >
              {p.label}
            </button>
          ))}
        </div>
        <button type="button" className="imp-btn imp-btn--ghost" onClick={handleReset}>
          Redefinir
        </button>
      </div>

      <div className="imp-controls">
        <div className="imp-control">
          <div className="imp-control-top">
            <label htmlFor={`${uid}-dem`} className="imp-label">
              Choque de demanda
            </label>
            <span className="imp-val">{formatSignedPt(demandShock, 1)} p.p.</span>
          </div>
          <input
            id={`${uid}-dem`}
            className="imp-slider"
            type="range"
            min={-4}
            max={4}
            step={0.25}
            value={demandShock}
            onChange={(e) => setDemandShock(Number(e.target.value))}
          />
        </div>

        <div className="imp-control">
          <div className="imp-control-top">
            <label htmlFor={`${uid}-sup`} className="imp-label">
              Choque de oferta
            </label>
            <span className="imp-val">{formatSignedPt(supplyShock, 1)} p.p.</span>
          </div>
          <input
            id={`${uid}-sup`}
            className="imp-slider"
            type="range"
            min={-3}
            max={3}
            step={0.25}
            value={supplyShock}
            onChange={(e) => setSupplyShock(Number(e.target.value))}
          />
        </div>

        <div className="imp-control">
          <div className="imp-control-top">
            <label htmlFor={`${uid}-phi`} className="imp-label">
              Resposta do BC (φ<sub>π</sub>)
            </label>
            <span className="imp-val">{formatPt(phiPi, 2)}</span>
          </div>
          <input
            id={`${uid}-phi`}
            className="imp-slider"
            type="range"
            min={0.5}
            max={2.5}
            step={0.05}
            value={phiPi}
            onChange={(e) => setPhiPi(Number(e.target.value))}
          />
        </div>

        <div className="imp-control">
          <div className="imp-control-top">
            <span className="imp-label">Expectativas (πᵉ)</span>
            <span className="imp-val">
              {expectations === 'ancoradas' ? 'πᵉ = π*' : 'πᵉₜ = πₜ₋₁'}
            </span>
          </div>
          <div className="imp-seg" role="group" aria-label="Regime de expectativas">
            <button
              type="button"
              className="imp-btn"
              data-active={expectations === 'ancoradas' ? 'true' : 'false'}
              aria-pressed={expectations === 'ancoradas'}
              onClick={() => setExpectations('ancoradas')}
            >
              Ancoradas
            </button>
            <button
              type="button"
              className="imp-btn"
              data-active={expectations === 'adaptativas' ? 'true' : 'false'}
              aria-pressed={expectations === 'adaptativas'}
              onClick={() => setExpectations('adaptativas')}
            >
              Adaptativas
            </button>
          </div>
        </div>
      </div>

      <div className="imp-kpis">
        <div className="imp-kpi">
          <span className="imp-kpi-label">Hiato no impacto (x₁)</span>
          <span className="imp-kpi-value">{formatSignedPt(impact.x, 2)}%</span>
          <span className="imp-kpi-sub">em t=12: {formatSignedPt(q12.x, 2)}%</span>
        </div>
        <div className="imp-kpi">
          <span className="imp-kpi-label">Inflação no impacto (π₁)</span>
          <span className="imp-kpi-value">{formatPt(impact.pi, 2)}%</span>
          <span className="imp-kpi-sub">meta π* = 2,00%</span>
        </div>
        <div className="imp-kpi">
          <span className="imp-kpi-label">Taxa real no impacto (r₁)</span>
          <span className="imp-kpi-value">{formatPt(impact.r, 2)}%</span>
          <span className="imp-kpi-sub">neutra r* = 2,00%</span>
        </div>
        <div className="imp-kpi">
          <span className="imp-kpi-label">Inflação após 12 trim. (π₁₂)</span>
          <span className="imp-kpi-value">{formatPt(q12.pi, 2)}%</span>
          <span className="imp-kpi-sub">
            desvio: {formatSignedPt(q12.pi - PI_STAR, 2)} p.p.
          </span>
        </div>
      </div>

      {isUnstable && hasShock && (
        <div className="imp-banner" role="alert">
          Atenção: com expectativas adaptativas e φ<sub>π</sub> ≤ 1 ({formatPt(phiPi, 2)}), o juro
          real não sobe o suficiente após o impacto — a inflação perde âncora e diverge.
        </div>
      )}

      <div className="imp-dual">
        {/* Painel 1: IS-MP */}
        <div className="imp-panel">
          <p className="imp-panel-title">(a) Equilíbrio IS–MP (impacto t = 1)</p>
          <div className="imp-legend">
            <span className="imp-legend-item">
              <span
                className="imp-swatch imp-swatch--dashed"
                style={{ color: 'var(--muted, #555c57)' }}
              />
              IS₀ / MP₀
            </span>
            <span className="imp-legend-item">
              <span
                className="imp-swatch"
                style={{ background: 'var(--chart-1, #006ba4)' }}
              />
              IS₁
            </span>
            <span className="imp-legend-item">
              <span
                className="imp-swatch"
                style={{ background: 'var(--chart-2, #b85000)' }}
              />
              MP₁ (r₁)
            </span>
          </div>

          <svg
            viewBox={`0 0 ${pW} ${pH}`}
            width="100%"
            role="img"
            aria-label={`Diagrama IS MP com equilíbrio no impacto em hiato ${formatSignedPt(impact.x, 2)} por cento e taxa real ${formatPt(impact.r, 2)} por cento`}
          >
            {/* Grade vertical e horizontal */}
            {[-4, -2, 0, 2, 4].map((xv) => (
              <g key={`x-${xv}`}>
                <line
                  x1={sx(xv)}
                  y1={pad.top}
                  x2={sx(xv)}
                  y2={pH - pad.bottom}
                  stroke={xv === 0 ? 'var(--border-strong, #707772)' : 'var(--line, #dcdad2)'}
                  strokeWidth={xv === 0 ? 1.1 : 0.8}
                  strokeDasharray={xv === 0 ? '3 3' : undefined}
                />
                <text
                  x={sx(xv)}
                  y={pH - pad.bottom + 14}
                  textAnchor="middle"
                  fontSize={9.5}
                  fill="var(--muted, #555c57)"
                >
                  {xv === 0 ? '0' : formatSignedPt(xv, 0)}
                </text>
              </g>
            ))}
            {[-2, 0, 2, 4, 6].map((rv) => (
              <g key={`r-${rv}`}>
                <line
                  x1={pad.left}
                  y1={syR(rv)}
                  x2={pW - pad.right}
                  y2={syR(rv)}
                  stroke="var(--line, #dcdad2)"
                  strokeWidth={0.8}
                />
                <text
                  x={pad.left - 7}
                  y={syR(rv) + 3.5}
                  textAnchor="end"
                  fontSize={9.5}
                  fill="var(--muted, #555c57)"
                >
                  {formatPt(rv, 0)}%
                </text>
              </g>
            ))}

            {/* Eixos */}
            <line
              x1={pad.left}
              y1={pad.top}
              x2={pad.left}
              y2={pH - pad.bottom}
              stroke="var(--border-strong, #707772)"
              strokeWidth={1.3}
            />
            <line
              x1={pad.left}
              y1={pH - pad.bottom}
              x2={pW - pad.right}
              y2={pH - pad.bottom}
              stroke="var(--border-strong, #707772)"
              strokeWidth={1.3}
            />
            <text
              x={pW - pad.right}
              y={pH - 6}
              textAnchor="end"
              fontSize={10}
              fontWeight={600}
              fill="var(--muted, #555c57)"
            >
              Hiato do produto x (%)
            </text>
            <text
              x={pad.left - 36}
              y={pad.top - 7}
              fontSize={10}
              fontWeight={600}
              fill="var(--muted, #555c57)"
            >
              Juro real r
            </text>

            {/* Curvas iniciais */}
            <path
              d={is0Path}
              fill="none"
              stroke="var(--muted, #555c57)"
              strokeWidth={1.6}
              strokeDasharray="5 4"
              opacity={0.7}
            />
            <line
              x1={pad.left}
              y1={syR(R_STAR)}
              x2={pW - pad.right}
              y2={syR(R_STAR)}
              stroke="var(--muted, #555c57)"
              strokeWidth={1.4}
              strokeDasharray="5 4"
              opacity={0.7}
            />

            {/* Curvas deslocadas */}
            <path
              d={is1Path}
              fill="none"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth={2.5}
            />
            <line
              x1={pad.left}
              y1={syR(clamp(impact.r, rMin, rMax))}
              x2={pW - pad.right}
              y2={syR(clamp(impact.r, rMin, rMax))}
              stroke="var(--chart-2, #b85000)"
              strokeWidth={2.3}
            />

            {/* Pontos E0 e E1 */}
            {hasShock && (
              <>
                <circle
                  cx={sx(0)}
                  cy={syR(R_STAR)}
                  r={4}
                  fill="var(--paper, #f8f7f3)"
                  stroke="var(--muted, #555c57)"
                  strokeWidth={1.8}
                />
                <text
                  x={sx(0) - 8}
                  y={syR(R_STAR) - 8}
                  textAnchor="end"
                  fontSize={10}
                  fontWeight={700}
                  fill="var(--muted, #555c57)"
                  {...haloProps}
                >
                  E₀
                </text>
              </>
            )}

            <circle
              cx={sx(clamp(impact.x, xMin, xMax))}
              cy={syR(clamp(impact.r, rMin, rMax))}
              r={5}
              fill="var(--accent, #214c42)"
              stroke="var(--paper, #f8f7f3)"
              strokeWidth={1.8}
            />
            <text
              x={sx(clamp(impact.x, xMin, xMax)) + (impact.x > 2.6 ? -10 : 10)}
              y={syR(clamp(impact.r, rMin, rMax)) - 8}
              textAnchor={impact.x > 2.6 ? 'end' : 'start'}
              fontSize={10.5}
              fontWeight={700}
              fill="var(--accent, #214c42)"
              {...haloProps}
            >
              {hasShock
                ? `E₁ (${formatSignedPt(impact.x, 1)}; ${formatPt(impact.r, 1)}%)`
                : `E₀ = E₁ (0,0; ${formatPt(R_STAR, 1)}%)`}
            </text>

            <text
              x={pW - pad.right - 4}
              y={syR(clamp(impact.r, rMin, rMax)) - 6}
              textAnchor="end"
              fontSize={9.8}
              fontWeight={700}
              fill="var(--chart-2, #b85000)"
              {...haloProps}
            >
              MP₁
            </text>
          </svg>
        </div>

        {/* Painel 2: Curva de Phillips */}
        <div className="imp-panel">
          <p className="imp-panel-title">(b) Curva de Phillips (PC)</p>
          <div className="imp-legend">
            <span className="imp-legend-item">
              <span
                className="imp-swatch imp-swatch--dashed"
                style={{ color: 'var(--muted, #555c57)' }}
              />
              PC₀ (πᵉ = π*)
            </span>
            <span className="imp-legend-item">
              <span
                className="imp-swatch"
                style={{ background: 'var(--chart-3, #007556)' }}
              />
              PC₁ (impacto)
            </span>
            {showAdaptiveShift && (
              <span className="imp-legend-item">
                <span
                  className="imp-swatch imp-swatch--dashed"
                  style={{ color: 'var(--chart-4, #9c3a70)' }}
                />
                PC₂ (πᵉ = π₁)
              </span>
            )}
          </div>

          <svg
            viewBox={`0 0 ${pW} ${pH}`}
            width="100%"
            role="img"
            aria-label={`Curva de Phillips com inflação no impacto de ${formatPt(impact.pi, 2)} por cento e hiato de ${formatSignedPt(impact.x, 2)} por cento`}
          >
            {[-4, -2, 0, 2, 4].map((xv) => (
              <g key={`px-${xv}`}>
                <line
                  x1={sx(xv)}
                  y1={pad.top}
                  x2={sx(xv)}
                  y2={pH - pad.bottom}
                  stroke={xv === 0 ? 'var(--border-strong, #707772)' : 'var(--line, #dcdad2)'}
                  strokeWidth={xv === 0 ? 1.1 : 0.8}
                  strokeDasharray={xv === 0 ? '3 3' : undefined}
                />
                <text
                  x={sx(xv)}
                  y={pH - pad.bottom + 14}
                  textAnchor="middle"
                  fontSize={9.5}
                  fill="var(--muted, #555c57)"
                >
                  {xv === 0 ? '0' : formatSignedPt(xv, 0)}
                </text>
              </g>
            ))}
            {[0, 2, 4, 6].map((piv) => (
              <g key={`ppi-${piv}`}>
                <line
                  x1={pad.left}
                  y1={syPi(piv)}
                  x2={pW - pad.right}
                  y2={syPi(piv)}
                  stroke={piv === PI_STAR ? 'var(--border-strong, #707772)' : 'var(--line, #dcdad2)'}
                  strokeWidth={piv === PI_STAR ? 1.05 : 0.8}
                  strokeDasharray={piv === PI_STAR ? '3 3' : undefined}
                />
                <text
                  x={pad.left - 7}
                  y={syPi(piv) + 3.5}
                  textAnchor="end"
                  fontSize={9.5}
                  fill="var(--muted, #555c57)"
                >
                  {formatPt(piv, 0)}%
                </text>
              </g>
            ))}

            {/* Eixos */}
            <line
              x1={pad.left}
              y1={pad.top}
              x2={pad.left}
              y2={pH - pad.bottom}
              stroke="var(--border-strong, #707772)"
              strokeWidth={1.3}
            />
            <line
              x1={pad.left}
              y1={pH - pad.bottom}
              x2={pW - pad.right}
              y2={pH - pad.bottom}
              stroke="var(--border-strong, #707772)"
              strokeWidth={1.3}
            />
            <text
              x={pW - pad.right}
              y={pH - 6}
              textAnchor="end"
              fontSize={10}
              fontWeight={600}
              fill="var(--muted, #555c57)"
            >
              Hiato do produto x (%)
            </text>
            <text
              x={pad.left - 36}
              y={pad.top - 7}
              fontSize={10}
              fontWeight={600}
              fill="var(--muted, #555c57)"
            >
              Inflação π
            </text>

            {/* Curva PC inicial */}
            <path
              d={pc0Path}
              fill="none"
              stroke="var(--muted, #555c57)"
              strokeWidth={1.6}
              strokeDasharray="5 4"
              opacity={0.75}
            />

            {/* Curva PC no impacto */}
            <path
              d={pc1Path}
              fill="none"
              stroke="var(--chart-3, #007556)"
              strokeWidth={2.5}
            />

            {/* Curva PC em t=2 sob expectativas adaptativas */}
            {showAdaptiveShift && (
              <>
                <path
                  d={pc2Path}
                  fill="none"
                  stroke="var(--chart-4, #9c3a70)"
                  strokeWidth={2}
                  strokeDasharray="4 3"
                />
                <circle
                  cx={sx(clamp(q2.x, xMin, xMax))}
                  cy={syPi(clamp(q2.pi, piMin, piMax))}
                  r={4.2}
                  fill="var(--chart-4, #9c3a70)"
                  stroke="var(--paper, #f8f7f3)"
                  strokeWidth={1.4}
                />
                <text
                  x={sx(clamp(q2.x, xMin, xMax)) + (q2.x > 2.2 ? -8 : 8)}
                  y={syPi(clamp(q2.pi, piMin, piMax)) - 8}
                  textAnchor={q2.x > 2.2 ? 'end' : 'start'}
                  fontSize={9.5}
                  fontWeight={700}
                  fill="var(--chart-4, #9c3a70)"
                  {...haloProps}
                >
                  E₂ (t=2)
                </text>
              </>
            )}

            {/* E0 e E1 */}
            {hasShock && (
              <>
                <circle
                  cx={sx(0)}
                  cy={syPi(PI_STAR)}
                  r={4}
                  fill="var(--paper, #f8f7f3)"
                  stroke="var(--muted, #555c57)"
                  strokeWidth={1.8}
                />
                <text
                  x={sx(0) - 8}
                  y={syPi(PI_STAR) + 14}
                  textAnchor="end"
                  fontSize={10}
                  fontWeight={700}
                  fill="var(--muted, #555c57)"
                  {...haloProps}
                >
                  E₀ (π*)
                </text>
              </>
            )}

            <circle
              cx={sx(clamp(impact.x, xMin, xMax))}
              cy={syPi(clamp(impact.pi, piMin, piMax))}
              r={5}
              fill="var(--accent, #214c42)"
              stroke="var(--paper, #f8f7f3)"
              strokeWidth={1.8}
            />
            <text
              x={sx(clamp(impact.x, xMin, xMax)) + (impact.x > 2.4 ? -10 : 10)}
              y={syPi(clamp(impact.pi, piMin, piMax)) + 15}
              textAnchor={impact.x > 2.4 ? 'end' : 'start'}
              fontSize={10.5}
              fontWeight={700}
              fill="var(--accent, #214c42)"
              {...haloProps}
            >
              {hasShock
                ? `E₁ (${formatSignedPt(impact.x, 1)}; ${formatPt(impact.pi, 1)}%)`
                : `E₀ = E₁ (0,0; ${formatPt(PI_STAR, 1)}%)`}
            </text>
          </svg>
        </div>
      </div>

      {/* Mini-gráfico de 12 trimestres */}
      <div className="imp-panel imp-panel--full">
        <p className="imp-panel-title">
          (c) Trajetória dinâmica em 12 trimestres — persistência de πₜ e hiato xₜ
        </p>
        <div className="imp-legend">
          <span className="imp-legend-item">
            <span
              className="imp-swatch"
              style={{ background: 'var(--chart-2, #b85000)' }}
            />
            Inflação πₜ (%)
          </span>
          <span className="imp-legend-item">
            <span
              className="imp-swatch"
              style={{ background: 'var(--chart-1, #006ba4)' }}
            />
            Hiato xₜ (% do PIB)
          </span>
          {expectations === 'adaptativas' && (
            <span className="imp-legend-item">
              <span
                className="imp-swatch imp-swatch--dashed"
                style={{ color: 'var(--chart-4, #9c3a70)' }}
              />
              Referência πₜ sob expectativas ancoradas
            </span>
          )}
        </div>

        <svg
          viewBox={`0 0 ${tW} ${tH}`}
          width="100%"
          role="img"
          aria-label={`Trajetória de inflação e hiato do produto por 12 trimestres sob expectativas ${expectations}`}
        >
          {/* Linhas de referência π* e 0% */}
          <line
            x1={tPad.left}
            y1={syQ(PI_STAR)}
            x2={tW - tPad.right}
            y2={syQ(PI_STAR)}
            stroke="var(--chart-2, #b85000)"
            strokeWidth={1}
            strokeDasharray="4 3"
            opacity={0.65}
          />
          <text
            x={tW - tPad.right - 2}
            y={syQ(PI_STAR) - 5}
            textAnchor="end"
            fontSize={9.5}
            fontWeight={600}
            fill="var(--chart-2, #b85000)"
            {...haloProps}
          >
            Meta π* = 2,0%
          </text>

          <line
            x1={tPad.left}
            y1={syQ(0)}
            x2={tW - tPad.right}
            y2={syQ(0)}
            stroke="var(--border-strong, #707772)"
            strokeWidth={1.1}
            strokeDasharray="2 3"
          />

          {/* Eixos */}
          <line
            x1={tPad.left}
            y1={tPad.top}
            x2={tPad.left}
            y2={tH - tPad.bottom}
            stroke="var(--border-strong, #707772)"
            strokeWidth={1.2}
          />
          <line
            x1={tPad.left}
            y1={tH - tPad.bottom}
            x2={tW - tPad.right}
            y2={tH - tPad.bottom}
            stroke="var(--border-strong, #707772)"
            strokeWidth={1.2}
          />

          {/* Ticks Y */}
          {[tYMin, 0, PI_STAR, tYMax].map((yv, idx) => (
            <text
              key={`ty-${idx}`}
              x={tPad.left - 7}
              y={syQ(yv) + 3.5}
              textAnchor="end"
              fontSize={9.5}
              fill="var(--muted, #555c57)"
            >
              {formatPt(yv, 0)}%
            </text>
          ))}

          {/* Referência ancorada quando adaptativas */}
          {expectations === 'adaptativas' && (
            <path
              d={pathPiAnchored}
              fill="none"
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth={1.7}
              strokeDasharray="5 4"
              opacity={0.8}
            />
          )}

          {/* Curvas principais */}
          <path
            d={pathX}
            fill="none"
            stroke="var(--chart-1, #006ba4)"
            strokeWidth={2.3}
          />
          <path
            d={pathPi}
            fill="none"
            stroke="var(--chart-2, #b85000)"
            strokeWidth={2.6}
          />

          {/* Pontos trimestrais */}
          {activeSeries.map((pt) => (
            <g key={pt.t}>
              <circle
                cx={sxQ(pt.t)}
                cy={syQ(pt.pi)}
                r={pt.t === 1 || pt.t === 12 ? 3.8 : 2.3}
                fill="var(--chart-2, #b85000)"
              />
              <circle
                cx={sxQ(pt.t)}
                cy={syQ(pt.x)}
                r={pt.t === 1 || pt.t === 12 ? 3.5 : 2.1}
                fill="var(--chart-1, #006ba4)"
              />
            </g>
          ))}

          {/* Ticks X */}
          {[0, 2, 4, 6, 8, 10, 12].map((q) => (
            <text
              key={q}
              x={sxQ(q)}
              y={tH - 10}
              textAnchor="middle"
              fontSize={9.8}
              fill="var(--muted, #555c57)"
            >
              T{q}
            </text>
          ))}
        </svg>
      </div>

      <div className="imp-note">
        {expectations === 'adaptativas' ? (
          <>
            <strong>Persistência sob expectativas adaptativas:</strong> como πᵉₜ = πₜ₋₁, a inflação
            do impacto desloca a Curva de Phillips para cima no trimestre seguinte (PC₂). Mesmo
            depois de o choque dissipar, o banco central precisa manter um hiato negativo (recessão
            temporária) para trazer πₜ de volta a 2,0%.
          </>
        ) : (
          <>
            <strong>Âncora crível de expectativas:</strong> com πᵉ = π* = 2,0%, a Curva de Phillips
            não incorpora inércia inflacionária nos trimestres seguintes — um choque temporário
            desaparece rapidamente sem exigir uma recessão prolongada.
          </>
        )}
      </div>
    </div>
  );
}

export const isMpPhillipsLabWidget: WidgetDefinition<IsMpPhillipsLabProps> = {
  id: 'is-mp-phillips-lab',
  bookSlug: 'macroeconomia-bancos-centrais',
  kind: 'interactive_lab',
  title: 'Laboratório Interativo IS–MP e Curva de Phillips',
  propsSchema: isMpPhillipsLabPropsSchema,
  defaultProps: IS_MP_PHILLIPS_LAB_DEFAULT_PROPS,
  Component: IsMpPhillipsLabComponent,
};

export default isMpPhillipsLabWidget;
