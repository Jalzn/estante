import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const publicDebtRMinusGPropsSchema = z
  .object({
    b0: z.number().min(20).max(160).default(80),
    r: z.number().min(-1).max(10).default(4.5),
    g: z.number().min(-1).max(6).default(2.0),
    s: z.number().min(-5).max(6).default(1.0),
  })
  .strict();

export type PublicDebtRMinusGProps = z.infer<typeof publicDebtRMinusGPropsSchema>;

export const PUBLIC_DEBT_R_MINUS_G_DEFAULT_PROPS: PublicDebtRMinusGProps = {
  b0: 80,
  r: 4.5,
  g: 2.0,
  s: 1.0,
};

interface DebtPreset {
  id: string;
  label: string;
  desc: string;
  b0: number;
  r: number;
  g: number;
  s: number;
}

const PRESETS: DebtPreset[] = [
  {
    id: 'brasil',
    label: 'Brasil / Emergente típico',
    desc: 'Juro real elevado (r > g) exige superávit primário expressivo para conter a dívida.',
    b0: 80,
    r: 6.0,
    g: 2.0,
    s: 0.5,
  },
  {
    id: 'euro',
    label: 'Zona do Euro pré-2020 (r < g)',
    desc: 'Com r < g, a razão dívida/PIB converge mesmo sob leve déficit primário.',
    b0: 90,
    r: 0.5,
    g: 2.0,
    s: -0.8,
  },
  {
    id: 'espiral',
    label: 'Espiral fiscal',
    desc: 'Diferencial r − g alto somado a déficit primário acelera a dinâmica explosiva.',
    b0: 95,
    r: 6.5,
    g: 1.0,
    s: -2.0,
  },
];

const HORIZON = 30;
const S_MIN = -5;
const S_MAX = 6;

function formatPt(value: number, digits = 1): string {
  if (!Number.isFinite(value)) return '—';
  const safe = Math.abs(value) < 1e-9 ? 0 : value;
  const formatted = Math.abs(safe).toFixed(digits).replace('.', ',');
  return safe < 0 ? `−${formatted}` : formatted;
}

function formatSignedPt(value: number, digits = 1): string {
  if (!Number.isFinite(value)) return '—';
  const safe = Math.abs(value) < 1e-9 ? 0 : value;
  const formatted = Math.abs(safe).toFixed(digits).replace('.', ',');
  if (safe > 0) return `+${formatted}`;
  if (safe < 0) return `−${formatted}`;
  return formatted;
}

type DiagnosisTone = 'ok' | 'neutral' | 'warn';

interface DebtSimulation {
  series: number[];
  diffRG: number;
  sStar: number;
  b30: number;
  delta30: number;
  steadyState: number | null;
  diagnosis: 'Sustentável / Convergente' | 'Estável' | 'Trajetória explosiva';
  diagnosisTone: DiagnosisTone;
  diagnosisDetail: string;
}

function simulatePublicDebt(b0: number, r: number, g: number, s: number): DebtSimulation {
  const rDec = r / 100;
  const gDec = g / 100;
  const factor = (1 + rDec) / (1 + gDec);
  const diffRG = r - g;
  const sStar = ((rDec - gDec) / (1 + gDec)) * b0;

  const series: number[] = [b0];
  let curr = b0;
  for (let t = 0; t < HORIZON; t += 1) {
    curr = factor * curr - s;
    series.push(curr);
  }

  const b30 = series[HORIZON];
  const delta30 = b30 - b0;
  const steadyState = Math.abs(rDec - gDec) > 1e-7 ? (s * (1 + gDec)) / (rDec - gDec) : null;

  let diagnosis: DebtSimulation['diagnosis'];
  let diagnosisTone: DiagnosisTone;
  let diagnosisDetail: string;

  if (Math.abs(delta30) <= 1.2 || Math.abs(s - sStar) <= 0.03) {
    diagnosis = 'Estável';
    diagnosisTone = 'neutral';
    diagnosisDetail =
      'O resultado primário coincide com s*, mantendo a relação dívida/PIB praticamente constante em b₀.';
  } else if (diffRG > 1e-6 && s < sStar) {
    diagnosis = 'Trajetória explosiva';
    diagnosisTone = 'warn';
    diagnosisDetail = `Com r > g e s abaixo de s* (${formatPt(sStar, 2)}% do PIB), os juros compostos ampliam a dívida sem limite.`;
  } else if (Math.abs(diffRG) <= 1e-6 && s < 0) {
    diagnosis = 'Trajetória explosiva';
    diagnosisTone = 'warn';
    diagnosisDetail =
      'Com r = g e déficit primário persistente (s < 0), a dívida cresce linearmente ano após ano.';
  } else {
    diagnosis = 'Sustentável / Convergente';
    diagnosisTone = 'ok';
    if (diffRG < -1e-6 && s < sStar && steadyState !== null) {
      diagnosisDetail = `Como r < g, o crescimento do PIB amortece a dívida, que sobe moderadamente rumo ao estado estacionário finito (${formatPt(steadyState, 1)}% do PIB).`;
    } else if (b30 < 0) {
      diagnosisDetail =
        'O superávit excede s* com folga: a dívida líquida é zerada e o setor público acumula ativos líquidos.';
    } else {
      diagnosisDetail =
        'O resultado primário supera s*, reduzindo gradualmente a relação dívida/PIB ao longo de 30 anos.';
    }
  }

  return {
    series,
    diffRG,
    sStar,
    b30,
    delta30,
    steadyState,
    diagnosis,
    diagnosisTone,
    diagnosisDetail,
  };
}

function PublicDebtRMinusGLabComponent(props: PublicDebtRMinusGProps) {
  const uid = useId();
  const [b0, setB0] = useState<number>(props.b0);
  const [r, setR] = useState<number>(props.r);
  const [g, setG] = useState<number>(props.g);
  const [s, setS] = useState<number>(props.s);
  const [clampNote, setClampNote] = useState<string | null>(null);

  useEffect(() => {
    setB0(props.b0);
    setR(props.r);
    setG(props.g);
    setS(props.s);
    setClampNote(null);
  }, [props.b0, props.r, props.g, props.s]);

  const sim = useMemo(() => simulatePublicDebt(b0, r, g, s), [b0, r, g, s]);

  const activePresetId = useMemo(() => {
    const found = PRESETS.find(
      (p) =>
        Math.abs(p.b0 - b0) < 0.05 &&
        Math.abs(p.r - r) < 0.05 &&
        Math.abs(p.g - g) < 0.05 &&
        Math.abs(p.s - s) < 0.05,
    );
    return found ? found.id : null;
  }, [b0, r, g, s]);

  const handleApplyPreset = (preset: DebtPreset) => {
    setB0(preset.b0);
    setR(preset.r);
    setG(preset.g);
    setS(preset.s);
    setClampNote(null);
  };

  const handleApplySStar = () => {
    const target = Number(sim.sStar.toFixed(2));
    if (target > S_MAX) {
      setS(S_MAX);
      setClampNote(
        `s* (${formatPt(sim.sStar, 2)}% do PIB) excede o teto do controle (+6,0%); aplicado o máximo disponível.`,
      );
    } else if (target < S_MIN) {
      setS(S_MIN);
      setClampNote(
        `s* (${formatPt(sim.sStar, 2)}% do PIB) está abaixo do piso do controle (−5,0%); aplicado o mínimo disponível.`,
      );
    } else {
      setS(target);
      setClampNote(null);
    }
  };

  const handleReset = () => {
    setB0(props.b0);
    setR(props.r);
    setG(props.g);
    setS(props.s);
    setClampNote(null);
  };

  // Geometria SVG
  const svgW = 640;
  const svgH = 310;
  const padL = 58;
  const padR = 26;
  const padT = 26;
  const padB = 44;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const { yMin, yMax, yTicks } = useMemo(() => {
    const maxSeries = Math.max(...sim.series);
    const minSeries = Math.min(...sim.series);

    const upperTarget = Math.max(120, b0 * 1.45, Math.min(maxSeries * 1.12, 260));
    const step = upperTarget > 180 ? 40 : 20;
    const computedMax = Math.min(300, Math.ceil(upperTarget / step) * step);
    const computedMin = minSeries < 0 ? Math.max(-60, Math.floor(minSeries / 20) * 20) : 0;

    const ticks: number[] = [];
    const span = computedMax - computedMin;
    const tickStep = span <= 120 ? 20 : span <= 220 ? 40 : 60;
    const startTick = Math.ceil(computedMin / tickStep) * tickStep;
    for (let v = startTick; v <= computedMax; v += tickStep) {
      ticks.push(v);
    }
    if (!ticks.includes(0) && computedMin <= 0 && computedMax >= 0) {
      ticks.push(0);
      ticks.sort((a, b) => a - b);
    }
    return { yMin: computedMin, yMax: computedMax, yTicks: ticks };
  }, [sim.series, b0]);

  const toX = (t: number) => padL + (t / HORIZON) * plotW;
  const toY = (val: number) => padT + ((yMax - val) / (yMax - yMin)) * plotH;

  // Trajetória recortada suavemente se ultrapassar yMax ou yMin
  const { clippedPoints, clippedAt, clippedDirection } = useMemo(() => {
    const pts: Array<{ t: number; val: number }> = [];
    let clipT: number | null = null;
    let clipDir: 'top' | 'bottom' | null = null;

    for (let t = 0; t <= HORIZON; t += 1) {
      const v = sim.series[t];
      if (v > yMax) {
        if (t > 0 && sim.series[t - 1] <= yMax) {
          const prev = sim.series[t - 1];
          const frac = (yMax - prev) / (v - prev);
          clipT = t - 1 + frac;
          clipDir = 'top';
          pts.push({ t: clipT, val: yMax });
        }
        break;
      }
      if (v < yMin) {
        if (t > 0 && sim.series[t - 1] >= yMin) {
          const prev = sim.series[t - 1];
          const frac = (yMin - prev) / (v - prev);
          clipT = t - 1 + frac;
          clipDir = 'bottom';
          pts.push({ t: clipT, val: yMin });
        }
        break;
      }
      pts.push({ t, val: v });
    }
    return { clippedPoints: pts, clippedAt: clipT, clippedDirection: clipDir };
  }, [sim.series, yMax, yMin]);

  const linePath = useMemo(() => {
    if (clippedPoints.length === 0) return '';
    return clippedPoints
      .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(pt.t).toFixed(2)} ${toY(pt.val).toFixed(2)}`)
      .join(' ');
  }, [clippedPoints, yMax, yMin]);

  const areaPath = useMemo(() => {
    if (clippedPoints.length < 2) return '';
    const last = clippedPoints[clippedPoints.length - 1];
    const first = clippedPoints[0];
    const b0Y = toY(b0).toFixed(2);
    return `${linePath} L ${toX(last.t).toFixed(2)} ${b0Y} L ${toX(first.t).toFixed(2)} ${b0Y} Z`;
  }, [clippedPoints, linePath, b0, yMax, yMin]);

  const curveColor =
    sim.diagnosisTone === 'warn'
      ? 'var(--warn, #9e4d34)'
      : sim.diagnosisTone === 'ok'
        ? 'var(--ok, #1e6647)'
        : 'var(--chart-1, #006ba4)';

  const b0LineY = toY(b0);
  const lastPt = clippedPoints[clippedPoints.length - 1] ?? { t: 0, val: b0 };
  const lastX = toX(lastPt.t);
  const lastY = toY(lastPt.val);

  // Posiciona o rótulo da linha de estabilização b0 no lado oposto à curva para nunca haver cruzamento
  const trajectoryRises = sim.series[1] > b0 + 1e-6 || sim.delta30 > 0.05;
  const b0LabelY = trajectoryRises
    ? Math.min(svgH - padB - 6, b0LineY + 16)
    : Math.max(padT + 14, b0LineY - 10);

  const endLabelAnchor = lastX > svgW - 115 ? 'end' : 'start';
  const endLabelX = endLabelAnchor === 'end' ? lastX - 8 : lastX + 8;
  const endLabelY = lastY < padT + 22 ? lastY + 18 : lastY - 10;

  return (
    <div
      className="pdl-root"
      role="region"
      aria-label="Laboratório interativo da dinâmica da dívida pública e diferencial r menos g"
    >
      <style>{`
        .pdl-root {
          background: transparent;
          color: var(--ink, #1f2421);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .pdl-root sub,
        .pdl-root sup {
          line-height: 0;
          font-size: 0.72em;
        }
        .pdl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line, #dcdad2);
        }
        .pdl-presets,
        .pdl-actions {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
          align-items: center;
        }
        .pdl-btn {
          min-height: 38px;
          padding: 0.35rem 0.72rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong, #707772);
          background: transparent;
          color: var(--ink, #1f2421);
          font-family: inherit;
          font-size: 0.78rem;
          font-weight: 500;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .pdl-btn:hover {
          background: var(--accent-soft, #e5efea);
          border-color: var(--accent, #214c42);
        }
        .pdl-btn[data-active="true"] {
          background: var(--accent, #214c42);
          color: var(--accent-ink, var(--paper, #f8f7f3));
          border-color: var(--accent, #214c42);
        }
        .pdl-btn--primary {
          background: var(--accent-soft, #e5efea);
          border-color: var(--accent, #214c42);
          color: var(--accent, #214c42);
          font-weight: 600;
        }
        .pdl-btn--primary:hover {
          background: var(--accent, #214c42);
          color: var(--accent-ink, var(--paper, #f8f7f3));
        }
        .pdl-btn--reset {
          border-color: var(--line, #dcdad2);
          color: var(--muted, #555c57);
        }
        .pdl-btn:focus-visible {
          outline: 2px solid var(--focus-ring, #214c42);
          outline-offset: 2px;
        }
        .pdl-controls {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.75rem 1.1rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line, #dcdad2);
        }
        .pdl-slider-group {
          display: flex;
          flex-direction: column;
          gap: 0.28rem;
          min-width: 0;
        }
        .pdl-slider-head {
          display: flex;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.4rem;
          font-size: 0.81rem;
        }
        .pdl-slider-label {
          font-weight: 600;
          color: var(--ink, #1f2421);
        }
        .pdl-slider-val {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--accent, #214c42);
          white-space: nowrap;
        }
        .pdl-range {
          width: 100%;
          height: 24px;
          accent-color: var(--accent, #214c42);
          cursor: pointer;
          margin: 0;
        }
        .pdl-range:focus-visible {
          outline: 2px solid var(--focus-ring, #214c42);
          outline-offset: 2px;
          border-radius: 4px;
        }
        .pdl-slider-hint {
          font-size: 0.72rem;
          color: var(--muted, #555c57);
        }
        .pdl-clamp-note {
          margin-top: 0.5rem;
          padding: 0.45rem 0.65rem;
          border-radius: 6px;
          background: var(--warn-soft, var(--surface, #efede6));
          border: 1px solid var(--warn, #9e4d34);
          color: var(--warn, #9e4d34);
          font-size: 0.76rem;
        }
        .pdl-chart-box {
          margin: 0.8rem 0 0.7rem;
          padding: 0.75rem 0.75rem 0.55rem;
          border-radius: 10px;
          background: var(--paper, #f8f7f3);
          border: 1px solid var(--line, #dcdad2);
        }
        .pdl-chart-top {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          margin-bottom: 0.45rem;
        }
        .pdl-chart-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink, #1f2421);
        }
        .pdl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.75rem;
          font-size: 0.74rem;
          color: var(--muted, #555c57);
        }
        .pdl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .pdl-swatch {
          width: 18px;
          height: 3px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .pdl-swatch--dashed {
          height: 0;
          border-top: 2px dashed var(--border-strong, #707772);
          background: transparent;
        }
        .pdl-svg {
          display: block;
          width: 100%;
          height: auto;
        }
        .pdl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.55rem;
        }
        .pdl-metric {
          background: var(--surface, #efede6);
          border: 1px solid var(--line, #dcdad2);
          border-radius: 8px;
          padding: 0.58rem 0.68rem;
          display: flex;
          flex-direction: column;
          gap: 0.2rem;
          min-width: 0;
        }
        .pdl-metric-label {
          font-size: 0.72rem;
          color: var(--muted, #555c57);
          font-weight: 500;
        }
        .pdl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--ink, #1f2421);
          word-break: break-word;
        }
        .pdl-metric-value--ok {
          color: var(--ok, #1e6647);
        }
        .pdl-metric-value--warn {
          color: var(--warn, #9e4d34);
        }
        .pdl-metric-value--diag {
          font-family: inherit;
          font-size: 0.85rem;
          line-height: 1.25;
        }
        .pdl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted, #555c57);
          line-height: 1.35;
        }
        .pdl-summary {
          margin-top: 0.65rem;
          padding: 0.6rem 0.78rem;
          border-radius: 8px;
          background: var(--surface, #efede6);
          border: 1px solid var(--line, #dcdad2);
          border-left: 3.5px solid var(--accent, #214c42);
          font-size: 0.8rem;
          line-height: 1.48;
          color: var(--ink, #1f2421);
        }
        .pdl-summary--warn {
          border-left-color: var(--warn, #9e4d34);
          background: var(--warn-soft, var(--surface, #efede6));
        }
        .pdl-summary--ok {
          border-left-color: var(--ok, #1e6647);
        }
        @media (max-width: 720px) {
          .pdl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
        }
        @media (max-width: 560px) {
          .pdl-controls {
            grid-template-columns: 1fr;
          }
          .pdl-btn {
            min-height: 44px;
            flex: 1 1 auto;
            text-align: center;
          }
        }
      `}</style>

      <div className="pdl-header">
        <div className="pdl-presets" role="group" aria-label="Cenários predefinidos de dívida pública">
          {PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="pdl-btn"
              data-active={activePresetId === preset.id ? 'true' : 'false'}
              aria-pressed={activePresetId === preset.id}
              onClick={() => handleApplyPreset(preset)}
            >
              {preset.label}
            </button>
          ))}
        </div>
        <div className="pdl-actions">
          <button
            type="button"
            className="pdl-btn pdl-btn--primary"
            onClick={handleApplySStar}
          >
            Aplicar superávit estabilizador s*
          </button>
          <button
            type="button"
            className="pdl-btn pdl-btn--reset"
            onClick={handleReset}
          >
            Restaurar padrão
          </button>
        </div>
      </div>

      <div className="pdl-controls">
        <div className="pdl-slider-group">
          <div className="pdl-slider-head">
            <label className="pdl-slider-label" htmlFor={`${uid}-b0`}>
              Dívida inicial b<sub>0</sub> (% do PIB)
            </label>
            <span className="pdl-slider-val">{formatPt(b0, 0)}%</span>
          </div>
          <input
            id={`${uid}-b0`}
            className="pdl-range"
            type="range"
            min={20}
            max={160}
            step={1}
            value={b0}
            onChange={(e) => {
              setB0(Number(e.target.value));
              setClampNote(null);
            }}
          />
          <span className="pdl-slider-hint">Estoque inicial em t = 0 (20% a 160% do PIB)</span>
        </div>

        <div className="pdl-slider-group">
          <div className="pdl-slider-head">
            <label className="pdl-slider-label" htmlFor={`${uid}-r`}>
              Juro real r (% a.a.)
            </label>
            <span className="pdl-slider-val">{formatPt(r, 1)}%</span>
          </div>
          <input
            id={`${uid}-r`}
            className="pdl-range"
            type="range"
            min={-1}
            max={10}
            step={0.1}
            value={r}
            onChange={(e) => {
              setR(Number(e.target.value));
              setClampNote(null);
            }}
          />
          <span className="pdl-slider-hint">Custo real médio da dívida pública (−1,0% a 10,0%)</span>
        </div>

        <div className="pdl-slider-group">
          <div className="pdl-slider-head">
            <label className="pdl-slider-label" htmlFor={`${uid}-g`}>
              Crescimento real do PIB g (% a.a.)
            </label>
            <span className="pdl-slider-val">{formatPt(g, 1)}%</span>
          </div>
          <input
            id={`${uid}-g`}
            className="pdl-range"
            type="range"
            min={-1}
            max={6}
            step={0.1}
            value={g}
            onChange={(e) => {
              setG(Number(e.target.value));
              setClampNote(null);
            }}
          />
          <span className="pdl-slider-hint">Expansão real do denominador (−1,0% a 6,0%)</span>
        </div>

        <div className="pdl-slider-group">
          <div className="pdl-slider-head">
            <label className="pdl-slider-label" htmlFor={`${uid}-s`}>
              Resultado primário s (% do PIB)
            </label>
            <span className="pdl-slider-val">
              {formatSignedPt(s, 2)}% ({s > 0.005 ? 'superávit' : s < -0.005 ? 'déficit' : 'neutro'})
            </span>
          </div>
          <input
            id={`${uid}-s`}
            className="pdl-range"
            type="range"
            min={S_MIN}
            max={S_MAX}
            step={0.1}
            value={s}
            onChange={(e) => {
              setS(Number(e.target.value));
              setClampNote(null);
            }}
          />
          <span className="pdl-slider-hint">
            Positivo = superávit · Negativo = déficit (−5,0% a +6,0%)
          </span>
        </div>
      </div>

      {clampNote && (
        <div className="pdl-clamp-note" role="status">
          {clampNote}
        </div>
      )}

      <div className="pdl-chart-box">
        <div className="pdl-chart-top">
          <span className="pdl-chart-title">
            Trajetória exata em 30 anos: b<sub>t+1</sub> = [(1 + r)/(1 + g)] · b<sub>t</sub> − s
          </span>
          <div className="pdl-legend" aria-label="Legenda do gráfico">
            <span className="pdl-legend-item">
              <span
                className="pdl-swatch"
                style={{ backgroundColor: curveColor, flexShrink: 0 }}
                aria-hidden="true"
              />
              <span>
                Trajetória escolhida b<sub>t</sub>
              </span>
            </span>
            <span className="pdl-legend-item">
              <span
                className="pdl-swatch pdl-swatch--dashed"
                style={{ flexShrink: 0 }}
                aria-hidden="true"
              />
              <span>
                Estabilização b<sub>0</sub> (s = s*)
              </span>
            </span>
          </div>
        </div>

        <svg
          className="pdl-svg"
          viewBox={`0 0 ${svgW} ${svgH}`}
          role="img"
          aria-label={`Gráfico da razão dívida sobre PIB ao longo de 30 anos partindo de ${formatPt(b0, 0)} por cento e atingindo ${formatPt(sim.b30, 1)} por cento no ano 30. Diagnóstico: ${sim.diagnosis}.`}
        >
          <title>Trajetória de 30 anos da relação dívida pública sobre PIB</title>

          {/* Grade horizontal */}
          {yTicks.map((tick) => {
            const y = toY(tick);
            const isZero = tick === 0;
            return (
              <g key={`y-${tick}`}>
                <line
                  x1={padL}
                  y1={y}
                  x2={svgW - padR}
                  y2={y}
                  stroke={isZero ? 'var(--border-strong, #707772)' : 'var(--line, #dcdad2)'}
                  strokeWidth={isZero ? 1.25 : 1}
                  strokeDasharray={isZero ? undefined : '3 3'}
                />
                <text
                  x={padL - 8}
                  y={y + 4}
                  textAnchor="end"
                  fontSize="11"
                  fill="var(--muted, #555c57)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {formatPt(tick, 0)}%
                </text>
              </g>
            );
          })}

          {/* Grade vertical (anos) */}
          {[0, 5, 10, 15, 20, 25, 30].map((yr) => {
            const x = toX(yr);
            return (
              <g key={`x-${yr}`}>
                <line
                  x1={x}
                  y1={padT}
                  x2={x}
                  y2={svgH - padB}
                  stroke="var(--line, #dcdad2)"
                  strokeWidth={yr === 0 ? 1.25 : 0.85}
                  strokeOpacity={yr === 0 ? 1 : 0.65}
                />
                <text
                  x={x}
                  y={svgH - padB + 17}
                  textAnchor="middle"
                  fontSize="11"
                  fill="var(--muted, #555c57)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {yr}
                </text>
              </g>
            );
          })}

          {/* Rótulos dos eixos */}
          <text
            x={padL + plotW / 2}
            y={svgH - 8}
            textAnchor="middle"
            fontSize="11.5"
            fontWeight="600"
            fill="var(--muted, #555c57)"
          >
            Horizonte (anos)
          </text>
          <text
            x={15}
            y={padT + plotH / 2}
            textAnchor="middle"
            fontSize="11.5"
            fontWeight="600"
            fill="var(--muted, #555c57)"
            transform={`rotate(-90 15 ${padT + plotH / 2})`}
          >
            Dívida (% do PIB)
          </text>

          {/* Área sombreada entre b_t e b_0 */}
          {areaPath && (
            <path d={areaPath} fill={curveColor} fillOpacity={0.12} stroke="none" />
          )}

          {/* Linha horizontal de estabilização b0 */}
          <line
            x1={padL}
            y1={b0LineY}
            x2={svgW - padR}
            y2={b0LineY}
            stroke="var(--border-strong, #707772)"
            strokeWidth={1.6}
            strokeDasharray="6 4"
          />

          {/* Curva principal */}
          {linePath && (
            <path
              d={linePath}
              fill="none"
              stroke={curveColor}
              strokeWidth={3}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          <text
            x={padL + 8}
            y={b0LabelY}
            textAnchor="start"
            fontSize="11"
            fontWeight="600"
            fill="var(--muted, #555c57)"
            paintOrder="stroke"
            stroke="var(--paper, #f8f7f3)"
            strokeWidth={3.5}
            strokeLinejoin="round"
          >
            b₀ = {formatPt(b0, 0)}% (com s* = {formatSignedPt(sim.sStar, 2)}%)
          </text>

          {/* Marcos t = 0, 10, 20, 30 dentro do quadro */}
          {[0, 10, 20, 30].map((yr) => {
            const val = sim.series[yr];
            if (val > yMax || val < yMin) return null;
            return (
              <circle
                key={`dot-${yr}`}
                cx={toX(yr)}
                cy={toY(val)}
                r={yr === 30 || yr === 0 ? 4.5 : 3.2}
                fill={curveColor}
                stroke="var(--paper, #f8f7f3)"
                strokeWidth={1.8}
              />
            );
          })}

          {/* Ponto final ou marcador de saída do eixo */}
          {clippedAt !== null && (
            <circle
              cx={lastX}
              cy={lastY}
              r={4.8}
              fill={curveColor}
              stroke="var(--paper, #f8f7f3)"
              strokeWidth={2}
            />
          )}
          <text
            x={endLabelX}
            y={endLabelY}
            textAnchor={endLabelAnchor}
            fontSize="11.5"
            fontWeight="700"
            fill={curveColor}
            paintOrder="stroke"
            stroke="var(--paper, #f8f7f3)"
            strokeWidth={3.5}
            strokeLinejoin="round"
          >
            {clippedDirection === 'top' && clippedAt !== null
              ? `> ${formatPt(yMax, 0)}% em t = ${formatPt(clippedAt, 1)} (b₃₀ = ${formatPt(sim.b30, 0)}%)`
              : clippedDirection === 'bottom' && clippedAt !== null
                ? `< ${formatPt(yMin, 0)}% em t = ${formatPt(clippedAt, 1)} (b₃₀ = ${formatPt(sim.b30, 0)}%)`
                : `b₃₀ = ${formatPt(sim.b30, 1)}%`}
          </text>
        </svg>
      </div>

      <div className="pdl-metrics">
        <div className="pdl-metric">
          <div className="pdl-metric-label">Diferencial r − g</div>
          <div
            className={`pdl-metric-value ${
              sim.diffRG > 0.01 ? 'pdl-metric-value--warn' : 'pdl-metric-value--ok'
            }`}
          >
            {formatSignedPt(sim.diffRG, 1)} p.p.
          </div>
          <div className="pdl-metric-sub">
            {sim.diffRG > 0.01
              ? 'Bola de neve ativa (r > g)'
              : sim.diffRG < -0.01
                ? 'Amortecimento pelo PIB (r < g)'
                : 'Regime neutro (r = g)'}
          </div>
        </div>

        <div className="pdl-metric">
          <div className="pdl-metric-label">Superávit estabilizador s*</div>
          <div className="pdl-metric-value">{formatSignedPt(sim.sStar, 2)}%</div>
          <div className="pdl-metric-sub">
            Hiato s − s* = {formatSignedPt(s - sim.sStar, 2)} p.p.
          </div>
        </div>

        <div className="pdl-metric">
          <div className="pdl-metric-label">
            Dívida em 30 anos (b<sub>30</sub>)
          </div>
          <div
            className={`pdl-metric-value ${
              sim.diagnosisTone === 'warn'
                ? 'pdl-metric-value--warn'
                : sim.diagnosisTone === 'ok'
                  ? 'pdl-metric-value--ok'
                  : ''
            }`}
          >
            {formatPt(sim.b30, 1)}%
          </div>
          <div className="pdl-metric-sub">
            Variação em 30 anos: {formatSignedPt(sim.delta30, 1)} p.p.
          </div>
        </div>

        <div className="pdl-metric">
          <div className="pdl-metric-label">Diagnóstico fiscal</div>
          <div
            className={`pdl-metric-value pdl-metric-value--diag ${
              sim.diagnosisTone === 'warn'
                ? 'pdl-metric-value--warn'
                : sim.diagnosisTone === 'ok'
                  ? 'pdl-metric-value--ok'
                  : ''
            }`}
          >
            {sim.diagnosis}
          </div>
          <div className="pdl-metric-sub">
            Fator (1+r)/(1+g) = {formatPt((1 + r / 100) / (1 + g / 100), 4)}
          </div>
        </div>
      </div>

      <div
        className={`pdl-summary ${
          sim.diagnosisTone === 'warn'
            ? 'pdl-summary--warn'
            : sim.diagnosisTone === 'ok'
              ? 'pdl-summary--ok'
              : ''
        }`}
      >
        <strong>Leitura econômica:</strong> {sim.diagnosisDetail}
      </div>
    </div>
  );
}

export const publicDebtRMinusGLabWidget: WidgetDefinition<PublicDebtRMinusGProps> = {
  id: 'public-debt-r-minus-g-lab',
  bookSlug: 'macroeconomia-bancos-centrais',
  kind: 'interactive_lab',
  title: 'Dinâmica da dívida pública, diferencial r − g e superávit estabilizador s*',
  propsSchema: publicDebtRMinusGPropsSchema,
  defaultProps: PUBLIC_DEBT_R_MINUS_G_DEFAULT_PROPS,
  Component: PublicDebtRMinusGLabComponent,
};

export default publicDebtRMinusGLabWidget;
