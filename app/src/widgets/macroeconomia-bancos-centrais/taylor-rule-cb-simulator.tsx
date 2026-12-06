import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const taylorRuleCbSimulatorPropsSchema = z
  .object({
    phiPi: z.number().min(0.3).max(3.0).default(1.5),
    phiX: z.number().min(0).max(1.5).default(0.5),
    rStar: z.number().min(0).max(6).default(2.0),
    piStar: z.number().min(1).max(6).default(2.0),
    shockType: z.enum(['demanda', 'oferta', 'desancoragem']).default('oferta'),
  })
  .strict();

export type TaylorRuleCbSimulatorProps = z.infer<typeof taylorRuleCbSimulatorPropsSchema>;

export const TAYLOR_RULE_CB_SIMULATOR_DEFAULT_PROPS: TaylorRuleCbSimulatorProps = {
  phiPi: 1.5,
  phiX: 0.5,
  rStar: 2.0,
  piStar: 2.0,
  shockType: 'oferta',
};

type ShockType = TaylorRuleCbSimulatorProps['shockType'];

interface PolicyPreset {
  id: 'taylor' | 'falcao' | 'passivo';
  label: string;
  phiPi: number;
  phiX: number;
}

const POLICY_PRESETS: PolicyPreset[] = [
  { id: 'taylor', label: 'Taylor clássico (1,5; 0,5)', phiPi: 1.5, phiX: 0.5 },
  { id: 'falcao', label: 'Falcão (2,2; 0,2)', phiPi: 2.2, phiX: 0.2 },
  { id: 'passivo', label: 'Passivo / espiral (0,7; 0,5)', phiPi: 0.7, phiX: 0.5 },
];

const SHOCK_LABELS: Record<ShockType, { label: string; desc: string }> = {
  oferta: {
    label: 'Choque de oferta',
    desc: 'Choque de custos (+1,8 p.p. em t=1, decaindo): cria o dilema entre conter inflação e preservar emprego.',
  },
  demanda: {
    label: 'Choque de demanda',
    desc: 'Aquecimento da demanda agregada (+2,5 p.p. do PIB em t=1): elevar juros estabiliza produto e inflação juntos.',
  },
  desancoragem: {
    label: 'Desancoragem',
    desc: 'Salto súbito das expectativas (+2,0 p.p. em πᵉ₁): exige juro real acima de r* para reancorar a inflação.',
  },
};

const SIGMA = 1.0; // sensibilidade do hiato à taxa real
const KAPPA = 0.5; // inclinação da Curva de Phillips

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

interface TaylorQuarter {
  t: number;
  pi: number;
  piExp: number;
  i: number;
  r: number;
  x: number;
}

function simulateTaylorRule(
  phiPi: number,
  phiX: number,
  rStar: number,
  piStar: number,
  shockType: ShockType,
  horizon = 20,
) {
  const series: TaylorQuarter[] = [
    { t: 0, pi: piStar, piExp: piStar, i: rStar + piStar, r: rStar, x: 0 },
  ];

  // Autovalor exato do sistema: λ = (1 + σ φx + κ σ) / (1 + σ φx + κ σ φπ)
  // Estável (|λ| < 1) se e somente se φπ > 1.
  const a = 1 + SIGMA * phiX;
  const denom = a + KAPPA * SIGMA * phiPi;
  const lambda = (a + KAPPA * SIGMA) / denom;

  let prevPi = piStar;
  for (let t = 1; t <= horizon; t += 1) {
    const d = shockType === 'demanda' ? 2.5 * Math.pow(0.5, t - 1) : 0;
    const s = shockType === 'oferta' ? 1.8 * Math.pow(0.45, t - 1) : 0;
    const uExp = shockType === 'desancoragem' && t === 1 ? 2.0 : 0;

    const piExp = prevPi + uExp;
    const piExpGap = piExp - piStar;

    const piGap = lambda * piExpGap + (KAPPA * d + a * s) / denom;
    const pi = piStar + piGap;
    const x = (-SIGMA * phiPi * piGap + SIGMA * piExpGap + d) / a;
    const i = rStar + piStar + phiPi * piGap + phiX * x;
    const r = i - piExp;

    series.push({ t, pi, piExp, i, r, x });
    prevPi = pi;
  }

  return { series, lambda };
}

function TaylorRuleCbSimulatorComponent(props: TaylorRuleCbSimulatorProps) {
  const uid = useId();
  const [phiPi, setPhiPi] = useState(props.phiPi);
  const [phiX, setPhiX] = useState(props.phiX);
  const [rStar, setRStar] = useState(props.rStar);
  const [piStar, setPiStar] = useState(props.piStar);
  const [shockType, setShockType] = useState<ShockType>(props.shockType);

  useEffect(() => {
    setPhiPi(props.phiPi);
    setPhiX(props.phiX);
    setRStar(props.rStar);
    setPiStar(props.piStar);
    setShockType(props.shockType);
  }, [props.phiPi, props.phiX, props.rStar, props.piStar, props.shockType]);

  const { series, lambda } = useMemo(
    () => simulateTaylorRule(phiPi, phiX, rStar, piStar, shockType, 20),
    [phiPi, phiX, rStar, piStar, shockType],
  );

  const isStable = phiPi > 1.0 + 1e-9;

  const stats = useMemo(() => {
    const afterZero = series.slice(1);
    const maxPi = Math.max(...afterZero.map((q) => q.pi));
    const maxI = Math.max(...afterZero.map((q) => q.i));
    const minX = Math.min(...afterZero.map((q) => q.x));
    const impact = series[1];
    const last = series[series.length - 1];
    return {
      maxPi,
      maxI,
      minX,
      impactR: impact.r,
      impactDeltaR: impact.r - rStar,
      endPiGap: last.pi - piStar,
    };
  }, [series, rStar, piStar]);

  const activePolicyPreset = useMemo(() => {
    return (
      POLICY_PRESETS.find(
        (p) => Math.abs(p.phiPi - phiPi) < 1e-4 && Math.abs(p.phiX - phiX) < 1e-4,
      )?.id ?? null
    );
  }, [phiPi, phiX]);

  const handleReset = () => {
    setPhiPi(props.phiPi);
    setPhiX(props.phiX);
    setRStar(props.rStar);
    setPiStar(props.piStar);
    setShockType(props.shockType);
  };

  // --- SVG Unificado em 20 trimestres (painel superior: πₜ, iₜ, rₜ; painel inferior: xₜ) ---
  const svgW = 860;
  const svgH = 384;
  const padL = 54;
  const padR = 26;
  const plotW = svgW - padL - padR;

  // Painel superior (taxas % a.a.)
  const topY0 = 26;
  const topY1 = 232;
  const topH = topY1 - topY0;

  // Painel inferior (hiato xₜ em % do PIB)
  const botY0 = 268;
  const botY1 = 350;
  const botH = botY1 - botY0;

  const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

  const rateValues = [
    ...series.flatMap((q) => [q.pi, q.i, q.r]),
    rStar,
    piStar,
    rStar + piStar,
  ];
  const rawRateMin = Math.min(...rateValues);
  const rawRateMax = Math.max(...rateValues);
  const rateMin = Math.max(-6, Math.min(0, Math.floor(rawRateMin - 1)));
  const rateMax = Math.min(24, Math.max(8, Math.ceil(rawRateMax + 1)));
  const clippedHigh = rawRateMax > rateMax;

  const xValues = series.map((q) => q.x);
  const rawXMin = Math.min(0, ...xValues);
  const rawXMax = Math.max(0, ...xValues);
  const xAbsMax = clamp(Math.ceil(Math.max(Math.abs(rawXMin), Math.abs(rawXMax), 2) + 0.5), 2.5, 14);

  const sx = (t: number) => padL + (t / 20) * plotW;
  const syRate = (v: number) =>
    topY1 - ((clamp(v, rateMin, rateMax) - rateMin) / (rateMax - rateMin)) * topH;
  const syGap = (v: number) =>
    botY1 - ((clamp(v, -xAbsMax, xAbsMax) + xAbsMax) / (2 * xAbsMax)) * botH;

  const paths = useMemo(() => {
    const build = (getter: (q: TaylorQuarter) => number, yFn: (v: number) => number) =>
      series
        .map((q, idx) => `${idx === 0 ? 'M' : 'L'}${sx(q.t).toFixed(1)},${yFn(getter(q)).toFixed(1)}`)
        .join(' ');
    const pPi = build((q) => q.pi, syRate);
    const pI = build((q) => q.i, syRate);
    const pR = build((q) => q.r, syRate);
    const pX = build((q) => q.x, syGap);
    const yZero = syGap(0);
    const pXArea = `${pX} L${sx(20).toFixed(1)},${yZero.toFixed(1)} L${sx(0).toFixed(1)},${yZero.toFixed(1)} Z`;
    return { pPi, pI, pR, pX, pXArea };
  }, [series, rateMin, rateMax, xAbsMax]);

  const rateTicks = useMemo(() => {
    const span = rateMax - rateMin;
    const step = span <= 10 ? 2 : span <= 20 ? 4 : 6;
    const start = Math.ceil(rateMin / step) * step;
    const out: number[] = [];
    for (let v = start; v <= rateMax + 1e-6; v += step) {
      out.push(v);
    }
    return out;
  }, [rateMin, rateMax]);

  const haloProps = {
    paintOrder: 'stroke' as const,
    stroke: 'var(--paper, #f8f7f3)',
    strokeWidth: 3.5,
    strokeLinejoin: 'round' as const,
  };

  return (
    <div
      className="trc-root"
      role="region"
      aria-label="Simulador de Banco Central com Regra de Taylor e Princípio de Taylor em 20 trimestres"
    >
      <style>{`
        .trc-root {
          color: var(--ink, #1f2421);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          width: 100%;
          max-width: 100%;
          box-sizing: border-box;
          overflow-x: clip;
        }
        .trc-root *, .trc-root *::before, .trc-root *::after {
          box-sizing: border-box;
        }
        .trc-status {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding: 0.55rem 0.8rem;
          border-radius: 8px;
          margin-bottom: 0.65rem;
          border: 1px solid var(--ok, #1e6647);
          background: var(--ok-soft, #e3f1ea);
          color: var(--ok, #1e6647);
          font-size: 0.8rem;
          font-weight: 700;
        }
        .trc-status--unstable {
          border-color: var(--warn, #9e4d34);
          background: var(--warn-soft, #f7eae4);
          color: var(--warn, #9e4d34);
        }
        .trc-status-meta {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.75rem;
          font-weight: 600;
        }
        .trc-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line, #dcdad2);
        }
        .trc-group {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .trc-btn {
          min-height: 36px;
          padding: 0.32rem 0.65rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong, #707772);
          background: transparent;
          color: var(--ink, #1f2421);
          font-family: inherit;
          font-size: 0.77rem;
          font-weight: 500;
          cursor: pointer;
          white-space: nowrap;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .trc-btn:hover {
          background: var(--accent-soft, #e5efea);
          border-color: var(--accent, #214c42);
        }
        .trc-btn[data-active="true"] {
          background: var(--accent, #214c42);
          color: var(--accent-ink, var(--paper, #f8f7f3));
          border-color: var(--accent, #214c42);
        }
        .trc-btn--ghost {
          border-color: var(--line, #dcdad2);
          color: var(--muted, #555c57);
        }
        .trc-btn:focus-visible,
        .trc-slider:focus-visible {
          outline: 2px solid var(--focus-ring, #214c42);
          outline-offset: 2px;
        }
        .trc-shock-row {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.45rem;
          padding: 0.6rem 0;
          border-bottom: 1px solid var(--line, #dcdad2);
        }
        .trc-shock-label {
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--muted, #555c57);
          margin-right: 0.2rem;
        }
        .trc-controls {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.7rem 0.9rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line, #dcdad2);
        }
        .trc-control {
          display: flex;
          flex-direction: column;
          gap: 0.25rem;
          min-width: 0;
        }
        .trc-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.35rem;
          font-size: 0.77rem;
        }
        .trc-label {
          color: var(--muted, #555c57);
          font-weight: 500;
        }
        .trc-val {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-weight: 600;
          color: var(--ink, #1f2421);
          font-size: 0.8rem;
        }
        .trc-slider {
          width: 100%;
          accent-color: var(--accent, #214c42);
          cursor: pointer;
          margin: 0;
          min-height: 28px;
        }
        .trc-kpis {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.55rem;
          padding: 0.75rem 0;
        }
        .trc-kpi {
          background: var(--surface, #efede6);
          border: 1px solid var(--line, #dcdad2);
          border-radius: 8px;
          padding: 0.52rem 0.65rem;
          display: flex;
          flex-direction: column;
          gap: 0.14rem;
          min-width: 0;
        }
        .trc-kpi-label {
          font-size: 0.71rem;
          color: var(--muted, #555c57);
          font-weight: 500;
        }
        .trc-kpi-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.98rem;
          font-weight: 700;
          color: var(--ink, #1f2421);
        }
        .trc-kpi-sub {
          font-size: 0.7rem;
          color: var(--muted, #555c57);
        }
        .trc-panel {
          background: var(--paper, #f8f7f3);
          border: 1px solid var(--line, #dcdad2);
          border-radius: 10px;
          padding: 0.6rem 0.7rem 0.5rem;
          display: flex;
          flex-direction: column;
          gap: 0.35rem;
        }
        .trc-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.9rem;
          font-size: 0.72rem;
          color: var(--muted, #555c57);
          align-items: center;
        }
        .trc-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.34rem;
        }
        .trc-swatch {
          display: inline-block;
          width: 14px;
          height: 3px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .trc-swatch--dashed {
          height: 0;
          border-top: 2.5px dashed currentColor;
          background: transparent !important;
        }
        .trc-note {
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
          .trc-controls,
          .trc-kpis {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
        }
        @media (max-width: 480px) {
          .trc-btn {
            min-height: 44px;
          }
          .trc-controls {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      {/* Indicador imediato do Princípio de Taylor */}
      <div
        className={`trc-status ${isStable ? '' : 'trc-status--unstable'}`}
        role="status"
        aria-live="polite"
      >
        <span>
          {isStable
            ? 'Estável: φπ > 1 (Princípio de Taylor satisfeito)'
            : 'Instável: espiral inflacionária, φπ ≤ 1'}
        </span>
        <span className="trc-status-meta">
          φπ = {formatPt(phiPi, 2)} · fator λ = {formatPt(lambda, 3)}
        </span>
      </div>

      <div className="trc-header">
        <div className="trc-group" role="group" aria-label="Perfis de regra monetária">
          {POLICY_PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              className="trc-btn"
              data-active={activePolicyPreset === p.id ? 'true' : 'false'}
              aria-pressed={activePolicyPreset === p.id}
              onClick={() => {
                setPhiPi(p.phiPi);
                setPhiX(p.phiX);
              }}
            >
              {p.label}
            </button>
          ))}
        </div>
        <button type="button" className="trc-btn trc-btn--ghost" onClick={handleReset}>
          Redefinir
        </button>
      </div>

      <div className="trc-shock-row" role="group" aria-label="Tipo de choque macroeconômico">
        <span className="trc-shock-label">Choque em t = 1:</span>
        {(['oferta', 'demanda', 'desancoragem'] as ShockType[]).map((st) => (
          <button
            key={st}
            type="button"
            className="trc-btn"
            data-active={shockType === st ? 'true' : 'false'}
            aria-pressed={shockType === st}
            onClick={() => setShockType(st)}
          >
            {SHOCK_LABELS[st].label}
          </button>
        ))}
      </div>

      <div className="trc-controls">
        <div className="trc-control">
          <div className="trc-control-top">
            <label htmlFor={`${uid}-phipi`} className="trc-label">
              Resposta à inflação (φ<sub>π</sub>)
            </label>
            <span className="trc-val">{formatPt(phiPi, 2)}</span>
          </div>
          <input
            id={`${uid}-phipi`}
            className="trc-slider"
            type="range"
            min={0.3}
            max={3.0}
            step={0.05}
            value={phiPi}
            onChange={(e) => setPhiPi(Number(e.target.value))}
          />
        </div>

        <div className="trc-control">
          <div className="trc-control-top">
            <label htmlFor={`${uid}-phix`} className="trc-label">
              Resposta ao hiato (φ<sub>x</sub>)
            </label>
            <span className="trc-val">{formatPt(phiX, 2)}</span>
          </div>
          <input
            id={`${uid}-phix`}
            className="trc-slider"
            type="range"
            min={0}
            max={1.5}
            step={0.05}
            value={phiX}
            onChange={(e) => setPhiX(Number(e.target.value))}
          />
        </div>

        <div className="trc-control">
          <div className="trc-control-top">
            <label htmlFor={`${uid}-rstar`} className="trc-label">
              Taxa neutra (r*)
            </label>
            <span className="trc-val">{formatPt(rStar, 1)}%</span>
          </div>
          <input
            id={`${uid}-rstar`}
            className="trc-slider"
            type="range"
            min={0}
            max={6}
            step={0.25}
            value={rStar}
            onChange={(e) => setRStar(Number(e.target.value))}
          />
        </div>

        <div className="trc-control">
          <div className="trc-control-top">
            <label htmlFor={`${uid}-pistar`} className="trc-label">
              Meta de inflação (π*)
            </label>
            <span className="trc-val">{formatPt(piStar, 1)}%</span>
          </div>
          <input
            id={`${uid}-pistar`}
            className="trc-slider"
            type="range"
            min={1}
            max={6}
            step={0.25}
            value={piStar}
            onChange={(e) => setPiStar(Number(e.target.value))}
          />
        </div>
      </div>

      <div className="trc-kpis">
        <div className="trc-kpi">
          <span className="trc-kpi-label">Pico da inflação (π)</span>
          <span className="trc-kpi-value">{formatPt(stats.maxPi, 2)}%</span>
          <span className="trc-kpi-sub">
            t=20: {formatSignedPt(stats.endPiGap, 2)} p.p. da meta
          </span>
        </div>
        <div className="trc-kpi">
          <span className="trc-kpi-label">Pico do juro nominal (i)</span>
          <span className="trc-kpi-value">{formatPt(stats.maxI, 2)}%</span>
          <span className="trc-kpi-sub">
            neutro i* = {formatPt(rStar + piStar, 1)}%
          </span>
        </div>
        <div className="trc-kpi">
          <span className="trc-kpi-label">Juro real no impacto (r₁)</span>
          <span className="trc-kpi-value">{formatPt(stats.impactR, 2)}%</span>
          <span className="trc-kpi-sub">
            Δr₁ = {formatSignedPt(stats.impactDeltaR, 2)} p.p. vs. r*
          </span>
        </div>
        <div className="trc-kpi">
          <span className="trc-kpi-label">Vale do hiato (x mín.)</span>
          <span className="trc-kpi-value">{formatSignedPt(stats.minX, 2)}%</span>
          <span className="trc-kpi-sub">custo real da desinflação</span>
        </div>
      </div>

      <div className="trc-panel">
        <div className="trc-legend">
          <span className="trc-legend-item">
            <span className="trc-swatch" style={{ background: 'var(--chart-2, #b85000)' }} />
            Inflação πₜ
          </span>
          <span className="trc-legend-item">
            <span className="trc-swatch" style={{ background: 'var(--chart-1, #006ba4)' }} />
            Juro nominal iₜ
          </span>
          <span className="trc-legend-item">
            <span
              className="trc-swatch trc-swatch--dashed"
              style={{ color: 'var(--chart-3, #007556)' }}
            />
            Juro real rₜ = iₜ − πᵉₜ
          </span>
          <span className="trc-legend-item">
            <span className="trc-swatch" style={{ background: 'var(--chart-4, #9c3a70)' }} />
            Hiato do produto xₜ
          </span>
        </div>

        <svg
          viewBox={`0 0 ${svgW} ${svgH}`}
          width="100%"
          role="img"
          aria-label={`Trajetórias em 20 trimestres de inflação, taxa nominal, taxa real e hiato do produto sob Regra de Taylor com phi pi igual a ${formatPt(phiPi, 2)}`}
        >
          {/* Título painel superior */}
          <text
            x={padL}
            y={15}
            fontSize={10.5}
            fontWeight={700}
            fill="var(--ink, #1f2421)"
          >
            Taxas nominais, reais e inflação (% a.a.)
          </text>
          {clippedHigh && (
            <text
              x={svgW - padR}
              y={15}
              textAnchor="end"
              fontSize={10}
              fontWeight={700}
              fill="var(--warn, #9e4d34)"
            >
              Escala limitada a {formatPt(rateMax, 0)}% (espiral divergente)
            </text>
          )}

          {/* Grade superior */}
          {rateTicks.map((v) => (
            <g key={`rt-${v}`}>
              <line
                x1={padL}
                y1={syRate(v)}
                x2={svgW - padR}
                y2={syRate(v)}
                stroke="var(--line, #dcdad2)"
                strokeWidth={0.85}
              />
              <text
                x={padL - 8}
                y={syRate(v) + 3.5}
                textAnchor="end"
                fontSize={9.5}
                fill="var(--muted, #555c57)"
              >
                {formatPt(v, 0)}%
              </text>
            </g>
          ))}

          {/* Linhas de referência π* e r* */}
          <line
            x1={padL}
            y1={syRate(piStar)}
            x2={svgW - padR}
            y2={syRate(piStar)}
            stroke="var(--chart-2, #b85000)"
            strokeWidth={1.1}
            strokeDasharray="4 3"
            opacity={0.7}
          />
          <line
            x1={padL}
            y1={syRate(rStar)}
            x2={svgW - padR}
            y2={syRate(rStar)}
            stroke="var(--chart-3, #007556)"
            strokeWidth={1.1}
            strokeDasharray="2 3"
            opacity={0.75}
          />

          {/* Eixos superiores */}
          <line
            x1={padL}
            y1={topY0}
            x2={padL}
            y2={topY1}
            stroke="var(--border-strong, #707772)"
            strokeWidth={1.25}
          />
          <line
            x1={padL}
            y1={topY1}
            x2={svgW - padR}
            y2={topY1}
            stroke="var(--border-strong, #707772)"
            strokeWidth={1.25}
          />

          {/* Curvas de taxas */}
          <path d={paths.pI} fill="none" stroke="var(--chart-1, #006ba4)" strokeWidth={2.5} />
          <path d={paths.pPi} fill="none" stroke="var(--chart-2, #b85000)" strokeWidth={2.6} />
          <path
            d={paths.pR}
            fill="none"
            stroke="var(--chart-3, #007556)"
            strokeWidth={2.2}
            strokeDasharray="6 3"
          />

          {/* Rótulos das linhas de referência π* e r* à esquerda, fora da convergência em T20 */}
          {(() => {
            const refsClose = Math.abs(syRate(piStar) - syRate(rStar)) < 16;
            const yPiStarLabel = clamp(syRate(piStar) + 14, topY0 + 12, topY1 - 5);
            const yRStarLabel = refsClose
              ? yPiStarLabel
              : clamp(syRate(rStar) + 14, topY0 + 12, topY1 - 5);
            const xPiStarLabel = padL + 8;
            const xRStarLabel = refsClose ? padL + 84 : padL + 8;
            return (
              <>
                <text
                  x={xPiStarLabel}
                  y={yPiStarLabel}
                  textAnchor="start"
                  fontSize={9.5}
                  fontWeight={700}
                  fill="var(--chart-2, #b85000)"
                  {...haloProps}
                >
                  π* = {formatPt(piStar, 1)}%
                </text>
                <text
                  x={xRStarLabel}
                  y={yRStarLabel}
                  textAnchor="start"
                  fontSize={9.5}
                  fontWeight={700}
                  fill="var(--chart-3, #007556)"
                  {...haloProps}
                >
                  r* = {formatPt(rStar, 1)}%
                </text>
              </>
            );
          })()}

          {/* Rótulos diretos no final das curvas (sem sobreposição mesmo em espiral) */}
          {(() => {
            const endI = series[20].i;
            const endPi = series[20].pi;
            const iAbovePi = endI >= endPi;
            const yI = clamp(syRate(endI) + (iAbovePi ? -8 : 13), topY0 + 12, topY1 - 6);
            const yPiRaw = clamp(syRate(endPi) + (iAbovePi ? 13 : -8), topY0 + 12, topY1 - 6);
            const yPi =
              Math.abs(yPiRaw - yI) < 14
                ? clamp(yI + (iAbovePi ? 15 : -15), topY0 + 12, topY1 - 6)
                : yPiRaw;
            return (
              <>
                <text
                  x={sx(20) - 4}
                  y={yI}
                  textAnchor="end"
                  fontSize={9.8}
                  fontWeight={700}
                  fill="var(--chart-1, #006ba4)"
                  {...haloProps}
                >
                  i₂₀ = {formatPt(endI, 1)}%
                </text>
                <text
                  x={sx(20) - 4}
                  y={yPi}
                  textAnchor="end"
                  fontSize={9.8}
                  fontWeight={700}
                  fill="var(--chart-2, #b85000)"
                  {...haloProps}
                >
                  π₂₀ = {formatPt(endPi, 1)}%
                </text>
              </>
            );
          })()}

          {/* Painel inferior: Hiato do produto xₜ */}
          <text
            x={padL}
            y={botY0 - 9}
            fontSize={10.5}
            fontWeight={700}
            fill="var(--ink, #1f2421)"
          >
            Hiato do produto xₜ (% do PIB potencial)
          </text>

          <line
            x1={padL}
            y1={syGap(0)}
            x2={svgW - padR}
            y2={syGap(0)}
            stroke="var(--border-strong, #707772)"
            strokeWidth={1.1}
            strokeDasharray="3 3"
          />
          <line
            x1={padL}
            y1={botY0}
            x2={padL}
            y2={botY1}
            stroke="var(--border-strong, #707772)"
            strokeWidth={1.25}
          />
          <line
            x1={padL}
            y1={botY1}
            x2={svgW - padR}
            y2={botY1}
            stroke="var(--border-strong, #707772)"
            strokeWidth={1.25}
          />

          {[xAbsMax, 0, -xAbsMax].map((xv) => (
            <text
              key={`gx-${xv}`}
              x={padL - 8}
              y={syGap(xv) + 3.5}
              textAnchor="end"
              fontSize={9.5}
              fill="var(--muted, #555c57)"
            >
              {xv === 0 ? '0%' : `${formatSignedPt(xv, 0)}%`}
            </text>
          ))}

          <path d={paths.pXArea} fill="var(--chart-4, #9c3a70)" opacity={0.14} />
          <path d={paths.pX} fill="none" stroke="var(--chart-4, #9c3a70)" strokeWidth={2.4} />

          {/* Ticks dos 20 trimestres */}
          {[0, 4, 8, 12, 16, 20].map((q) => (
            <g key={`qt-${q}`}>
              <line
                x1={sx(q)}
                y1={botY1}
                x2={sx(q)}
                y2={botY1 + 4}
                stroke="var(--border-strong, #707772)"
                strokeWidth={1}
              />
              <text
                x={sx(q)}
                y={svgH - 12}
                textAnchor="middle"
                fontSize={10}
                fill="var(--muted, #555c57)"
              >
                T{q}
              </text>
            </g>
          ))}
        </svg>
      </div>

      <div className="trc-note">
        <strong>{SHOCK_LABELS[shockType].label}:</strong> {SHOCK_LABELS[shockType].desc}{' '}
        {isStable
          ? `Com φπ = ${formatPt(phiPi, 2)} > 1, o juro real rₜ sobe acima de r* = ${formatPt(rStar, 1)}% sempre que a inflação ultrapassa a meta, gerando contração moderada e reancoragem estável.`
          : `Com φπ = ${formatPt(phiPi, 2)} ≤ 1, cada ponto extra de inflação eleva o juro nominal em menos de 1 para 1: o juro real rₜ cai, estimula o hiato xₜ e retroalimenta a espiral inflacionária.`}
      </div>
    </div>
  );
}

export const taylorRuleCbSimulatorWidget: WidgetDefinition<TaylorRuleCbSimulatorProps> = {
  id: 'taylor-rule-cb-simulator',
  bookSlug: 'macroeconomia-bancos-centrais',
  kind: 'interactive_lab',
  title: 'Simulador de Banco Central e Regra de Taylor',
  propsSchema: taylorRuleCbSimulatorPropsSchema,
  defaultProps: TAYLOR_RULE_CB_SIMULATOR_DEFAULT_PROPS,
  Component: TaylorRuleCbSimulatorComponent,
};

export default taylorRuleCbSimulatorWidget;
