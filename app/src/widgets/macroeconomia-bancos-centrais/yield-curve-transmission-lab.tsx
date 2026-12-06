import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const yieldCurveTransmissionLabPropsSchema = z
  .object({
    scenario: z.enum(['normal', 'aperto', 'corte', 'inversao']).default('normal'),
    termPremium: z.number().min(-0.5).max(2.5).default(0.6),
    forwardGuidance: z.boolean().default(false),
  })
  .strict();

export type YieldCurveTransmissionLabProps = z.infer<typeof yieldCurveTransmissionLabPropsSchema>;

export const YIELD_CURVE_TRANSMISSION_LAB_DEFAULT_PROPS: YieldCurveTransmissionLabProps = {
  scenario: 'normal',
  termPremium: 0.6,
  forwardGuidance: false,
};

type ScenarioKey = YieldCurveTransmissionLabProps['scenario'];

interface VertexSpec {
  id: string;
  label: string;
  quarters: number;
  tpWeight: number; // fração do prêmio a termo de 10 anos aplicada a este vértice
}

const VERTICES: VertexSpec[] = [
  { id: '3m', label: '3m', quarters: 1, tpWeight: 0.04 },
  { id: '6m', label: '6m', quarters: 2, tpWeight: 0.1 },
  { id: '1a', label: '1a', quarters: 4, tpWeight: 0.22 },
  { id: '2a', label: '2a', quarters: 8, tpWeight: 0.42 },
  { id: '5a', label: '5a', quarters: 20, tpWeight: 0.76 },
  { id: '10a', label: '10a', quarters: 40, tpWeight: 1.0 },
];

interface ScenarioMeta {
  label: string;
  guidanceLabel: string;
  summary: string;
}

const SCENARIO_META: Record<ScenarioKey, ScenarioMeta> = {
  normal: {
    label: 'Normal',
    guidanceLabel: 'Manter juros estáveis por mais tempo',
    summary:
      'Economia próxima ao equilíbrio: taxas curtas esperadas sobem suavemente e o prêmio a termo inclina a curva para cima.',
  },
  aperto: {
    label: 'Aperto monetário',
    guidanceLabel: 'Juros altos por mais tempo',
    summary:
      'Banco central eleva a taxa básica para conter inflação; com forward guidance crível, os vértices de 2a e 5a sobem junto.',
  },
  corte: {
    label: 'Ciclo de cortes',
    guidanceLabel: 'Juros baixos por mais tempo',
    summary:
      'Banco central reduz juros em resposta à ociosidade; prometer manter a taxa baixa por anos derruba as taxas longas.',
  },
  inversao: {
    label: 'Inversão',
    guidanceLabel: 'Aperto prolongado antes dos cortes',
    summary:
      'Taxa curta muito restritiva hoje combinada com expectativa de desaceleração e cortes futuros inverte o spread 10a − 2a.',
  },
};

function buildShortRatePath(scenario: ScenarioKey, forwardGuidance: boolean): number[] {
  // Trajetória esperada de taxas curtas trimestrais E_t[i_{t+q}] para q = 0..39 (10 anos)
  const path: number[] = [];
  for (let q = 0; q < 40; q += 1) {
    let rate = 4.0;
    if (scenario === 'normal') {
      if (!forwardGuidance) {
        rate = 3.8 + 0.55 * (1 - Math.exp(-q / 10));
      } else {
        // Estabilidade prolongada nos 2 primeiros anos, depois convergência suave
        rate = q < 8 ? 3.8 : 3.8 + 0.5 * (1 - Math.exp(-(q - 8) / 10));
      }
    } else if (scenario === 'aperto') {
      if (!forwardGuidance) {
        if (q < 4) rate = 5.0 + 0.32 * q;
        else rate = 4.2 + (5.96 - 4.2) * Math.exp(-(q - 3) / 7);
      } else {
        // Higher for longer: sustenta pico restritivo até o trimestre 12
        if (q < 4) rate = 5.0 + 0.38 * q;
        else if (q < 12) rate = 6.25;
        else rate = 4.35 + (6.25 - 4.35) * Math.exp(-(q - 11) / 8);
      }
    } else if (scenario === 'corte') {
      if (!forwardGuidance) {
        if (q < 4) rate = 3.5 - 0.45 * q;
        else rate = 3.7 - (3.7 - 2.15) * Math.exp(-(q - 3) / 8);
      } else {
        // Lower for longer: compromisso crível próximo a 1,5% por 3 anos
        if (q < 4) rate = 3.5 - 0.5 * q;
        else if (q < 14) rate = 1.5;
        else rate = 3.5 - (3.5 - 1.5) * Math.exp(-(q - 13) / 9);
      }
    } else {
      // inversao
      if (!forwardGuidance) {
        if (q < 4) rate = 6.5 - 0.15 * q;
        else rate = 3.0 + (6.05 - 3.0) * Math.exp(-(q - 3) / 6.5);
      } else {
        // Mantém taxa curta ainda mais alta por 6 trimestres antes de cortes abruptos
        if (q < 6) rate = 6.7;
        else rate = 2.95 + (6.7 - 2.95) * Math.exp(-(q - 5) / 6.5);
      }
    }
    path.push(rate);
  }
  return path;
}

interface YieldPoint {
  id: string;
  label: string;
  quarters: number;
  expectations: number;
  tp: number;
  total: number;
}

function computeYieldCurve(
  scenario: ScenarioKey,
  termPremium: number,
  forwardGuidance: boolean,
): YieldPoint[] {
  const shortPath = buildShortRatePath(scenario, forwardGuidance);
  return VERTICES.map((v) => {
    let sum = 0;
    for (let q = 0; q < v.quarters; q += 1) {
      sum += shortPath[q];
    }
    const expectations = sum / v.quarters;
    const tp = termPremium * v.tpWeight;
    return {
      id: v.id,
      label: v.label,
      quarters: v.quarters,
      expectations,
      tp,
      total: expectations + tp,
    };
  });
}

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

function YieldCurveTransmissionLabComponent(props: YieldCurveTransmissionLabProps) {
  const uid = useId();
  const [scenario, setScenario] = useState<ScenarioKey>(props.scenario);
  const [termPremium, setTermPremium] = useState(props.termPremium);
  const [forwardGuidance, setForwardGuidance] = useState(props.forwardGuidance);

  useEffect(() => {
    setScenario(props.scenario);
    setTermPremium(props.termPremium);
    setForwardGuidance(props.forwardGuidance);
  }, [props.scenario, props.termPremium, props.forwardGuidance]);

  const curve = useMemo(
    () => computeYieldCurve(scenario, termPremium, forwardGuidance),
    [scenario, termPremium, forwardGuidance],
  );

  const baselineCurve = useMemo(
    () => computeYieldCurve('normal', 0.6, false),
    [],
  );

  const pt3m = curve[0];
  const pt2a = curve[3];
  const pt5a = curve[4];
  const pt10a = curve[5];
  const spread10s2s = pt10a.total - pt2a.total;
  const spreadBps = Math.round(spread10s2s * 100);
  const isInverted = spread10s2s < -0.005;
  const isFlat = !isInverted && spread10s2s <= 0.18;

  const handleReset = () => {
    setScenario(props.scenario);
    setTermPremium(props.termPremium);
    setForwardGuidance(props.forwardGuidance);
  };

  // --- SVG da Estrutura a Termo ---
  const svgW = 820;
  const svgH = 310;
  const pad = { top: 28, right: 36, bottom: 44, left: 52 };
  const plotW = svgW - pad.left - pad.right;
  const plotH = svgH - pad.top - pad.bottom;

  const allY = [
    ...curve.flatMap((p) => [p.total, p.expectations]),
    ...baselineCurve.map((p) => p.total),
  ];
  const yMin = Math.max(0, Math.floor(Math.min(...allY) - 0.8));
  const yMax = Math.max(8, Math.ceil(Math.max(...allY) + 0.9));

  // Posição horizontal igualmente espaçada por vértice (padrão editorial para 3m..10a)
  const sx = (idx: number) =>
    pad.left + (idx / (VERTICES.length - 1)) * plotW;
  const sy = (val: number) =>
    pad.top + plotH - ((val - yMin) / (yMax - yMin)) * plotH;

  const paths = useMemo(() => {
    const buildLine = (pts: YieldPoint[], getter: (p: YieldPoint) => number) =>
      pts
        .map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(idx).toFixed(1)},${sy(getter(p)).toFixed(1)}`)
        .join(' ');

    const totalPath = buildLine(curve, (p) => p.total);
    const expPath = buildLine(curve, (p) => p.expectations);
    const basePath = buildLine(baselineCurve, (p) => p.total);

    // Faixa sombreada entre expectativas e taxa total (= prêmio a termo)
    const upperPts = curve.map((p, idx) => `${sx(idx).toFixed(1)},${sy(p.total).toFixed(1)}`);
    const lowerPts = [...curve]
      .reverse()
      .map((p, revIdx) => {
        const idx = curve.length - 1 - revIdx;
        return `${sx(idx).toFixed(1)},${sy(p.expectations).toFixed(1)}`;
      });
    const ribbonPath = `M${upperPts.join(' L')} L${lowerPts.join(' L')} Z`;

    return { totalPath, expPath, basePath, ribbonPath };
  }, [curve, baselineCurve, yMin, yMax]);

  const yTicks = useMemo(() => {
    const out: number[] = [];
    const step = yMax - yMin > 8 ? 2 : 1;
    for (let v = yMin; v <= yMax + 1e-6; v += step) {
      out.push(v);
    }
    return out;
  }, [yMin, yMax]);

  const haloProps = {
    paintOrder: 'stroke' as const,
    stroke: 'var(--paper, #f8f7f3)',
    strokeWidth: 3.5,
    strokeLinejoin: 'round' as const,
  };

  return (
    <div
      className="yct-root"
      role="region"
      aria-label="Laboratório interativo da estrutura a termo da taxa de juros e forward guidance"
    >
      <style>{`
        .yct-root {
          color: var(--ink, #1f2421);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          width: 100%;
          max-width: 100%;
          box-sizing: border-box;
          overflow-x: clip;
        }
        .yct-root *, .yct-root *::before, .yct-root *::after {
          box-sizing: border-box;
        }
        .yct-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line, #dcdad2);
        }
        .yct-group {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .yct-btn {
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
        .yct-btn:hover {
          background: var(--accent-soft, #e5efea);
          border-color: var(--accent, #214c42);
        }
        .yct-btn[data-active="true"] {
          background: var(--accent, #214c42);
          color: var(--accent-ink, var(--paper, #f8f7f3));
          border-color: var(--accent, #214c42);
        }
        .yct-btn--ghost {
          border-color: var(--line, #dcdad2);
          color: var(--muted, #555c57);
        }
        .yct-btn:focus-visible,
        .yct-slider:focus-visible {
          outline: 2px solid var(--focus-ring, #214c42);
          outline-offset: 2px;
        }
        .yct-controls {
          display: grid;
          grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr);
          gap: 0.8rem 1rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line, #dcdad2);
          align-items: center;
        }
        .yct-control {
          display: flex;
          flex-direction: column;
          gap: 0.28rem;
          min-width: 0;
        }
        .yct-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          font-size: 0.78rem;
        }
        .yct-label {
          color: var(--muted, #555c57);
          font-weight: 500;
        }
        .yct-val {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-weight: 600;
          color: var(--ink, #1f2421);
          font-size: 0.8rem;
        }
        .yct-slider {
          width: 100%;
          accent-color: var(--accent, #214c42);
          cursor: pointer;
          margin: 0;
          min-height: 28px;
        }
        .yct-toggle-wrap {
          display: flex;
          flex-direction: column;
          gap: 0.25rem;
          min-width: 0;
        }
        .yct-toggle-btn {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 0.55rem;
          width: 100%;
          min-height: 40px;
          padding: 0.42rem 0.75rem;
          border-radius: 8px;
          border: 1px solid var(--border-strong, #707772);
          background: var(--surface, #efede6);
          color: var(--ink, #1f2421);
          font-family: inherit;
          font-size: 0.78rem;
          font-weight: 600;
          cursor: pointer;
          text-align: left;
          transition: background-color 140ms ease, border-color 140ms ease;
        }
        .yct-toggle-btn[data-active="true"] {
          background: var(--accent-soft, #e5efea);
          border-color: var(--accent, #214c42);
          color: var(--accent, #214c42);
        }
        .yct-toggle-btn:focus-visible {
          outline: 2px solid var(--focus-ring, #214c42);
          outline-offset: 2px;
        }
        .yct-pill {
          padding: 0.12rem 0.48rem;
          border-radius: 999px;
          font-size: 0.7rem;
          font-weight: 700;
          flex-shrink: 0;
          background: var(--paper, #f8f7f3);
          border: 1px solid var(--line, #dcdad2);
          color: var(--muted, #555c57);
        }
        .yct-toggle-btn[data-active="true"] .yct-pill {
          background: var(--accent, #214c42);
          color: var(--accent-ink, var(--paper, #f8f7f3));
          border-color: var(--accent, #214c42);
        }
        .yct-kpis {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.55rem;
          padding: 0.75rem 0;
        }
        .yct-kpi {
          background: var(--surface, #efede6);
          border: 1px solid var(--line, #dcdad2);
          border-radius: 8px;
          padding: 0.52rem 0.65rem;
          display: flex;
          flex-direction: column;
          gap: 0.14rem;
          min-width: 0;
        }
        .yct-kpi-label {
          font-size: 0.71rem;
          color: var(--muted, #555c57);
          font-weight: 500;
        }
        .yct-kpi-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.98rem;
          font-weight: 700;
          color: var(--ink, #1f2421);
        }
        .yct-kpi-sub {
          font-size: 0.7rem;
          color: var(--muted, #555c57);
        }
        .yct-badge {
          display: inline-block;
          margin-top: 0.14rem;
          padding: 0.1rem 0.46rem;
          border-radius: 999px;
          font-size: 0.69rem;
          font-weight: 700;
          width: fit-content;
        }
        .yct-badge--warn {
          background: var(--warn-soft, #f7eae4);
          color: var(--warn, #9e4d34);
          border: 1px solid var(--warn, #9e4d34);
        }
        .yct-badge--ok {
          background: var(--ok-soft, #e3f1ea);
          color: var(--ok, #1e6647);
        }
        .yct-badge--neutral {
          background: var(--accent-soft, #e5efea);
          color: var(--accent, #214c42);
        }
        .yct-panel {
          background: var(--paper, #f8f7f3);
          border: 1px solid var(--line, #dcdad2);
          border-radius: 10px;
          padding: 0.6rem 0.7rem 0.5rem;
          display: flex;
          flex-direction: column;
          gap: 0.35rem;
        }
        .yct-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.9rem;
          font-size: 0.72rem;
          color: var(--muted, #555c57);
          align-items: center;
        }
        .yct-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.34rem;
        }
        .yct-swatch {
          display: inline-block;
          width: 14px;
          height: 3px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .yct-swatch--dashed {
          height: 0;
          border-top: 2.5px dashed currentColor;
          background: transparent !important;
        }
        .yct-swatch--box {
          width: 12px;
          height: 10px;
          border-radius: 2px;
          opacity: 0.45;
          flex-shrink: 0;
        }
        .yct-note {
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
          .yct-controls {
            grid-template-columns: 1fr;
          }
          .yct-kpis {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
        }
        @media (max-width: 480px) {
          .yct-btn,
          .yct-toggle-btn {
            min-height: 44px;
          }
        }
      `}</style>

      <div className="yct-header">
        <div className="yct-group" role="group" aria-label="Cenários da curva de juros">
          {(['normal', 'aperto', 'corte', 'inversao'] as ScenarioKey[]).map((key) => (
            <button
              key={key}
              type="button"
              className="yct-btn"
              data-active={scenario === key ? 'true' : 'false'}
              aria-pressed={scenario === key}
              onClick={() => setScenario(key)}
            >
              {SCENARIO_META[key].label}
            </button>
          ))}
        </div>
        <button type="button" className="yct-btn yct-btn--ghost" onClick={handleReset}>
          Redefinir
        </button>
      </div>

      <div className="yct-controls">
        <div className="yct-control">
          <div className="yct-control-top">
            <label htmlFor={`${uid}-tp`} className="yct-label">
              Prêmio a termo em 10a (TP)
            </label>
            <span className="yct-val">{formatSignedPt(termPremium, 2)} p.p.</span>
          </div>
          <input
            id={`${uid}-tp`}
            className="yct-slider"
            type="range"
            min={-0.5}
            max={2.5}
            step={0.05}
            value={termPremium}
            onChange={(e) => setTermPremium(Number(e.target.value))}
          />
        </div>

        <div className="yct-toggle-wrap">
          <span className="yct-label">Comunicação do Banco Central</span>
          <button
            type="button"
            className="yct-toggle-btn"
            data-active={forwardGuidance ? 'true' : 'false'}
            aria-pressed={forwardGuidance}
            onClick={() => setForwardGuidance((prev) => !prev)}
          >
            <span>
              <em>Forward guidance</em>: {SCENARIO_META[scenario].guidanceLabel}
            </span>
            <span className="yct-pill">{forwardGuidance ? 'Ativo' : 'Desligado'}</span>
          </button>
        </div>
      </div>

      <div className="yct-kpis">
        <div className="yct-kpi">
          <span className="yct-kpi-label">Taxa curta (3m)</span>
          <span className="yct-kpi-value">{formatPt(pt3m.total, 2)}%</span>
          <span className="yct-kpi-sub">
            expectativa: {formatPt(pt3m.expectations, 2)}%
          </span>
        </div>

        <div className="yct-kpi">
          <span className="yct-kpi-label">Vértice intermediário (2a)</span>
          <span className="yct-kpi-value">{formatPt(pt2a.total, 2)}%</span>
          <span className="yct-kpi-sub">
            exp. {formatPt(pt2a.expectations, 2)}% {formatSignedPt(pt2a.tp, 2)} TP
          </span>
        </div>

        <div className="yct-kpi">
          <span className="yct-kpi-label">Taxa longa (10a)</span>
          <span className="yct-kpi-value">{formatPt(pt10a.total, 2)}%</span>
          <span className="yct-kpi-sub">
            exp. {formatPt(pt10a.expectations, 2)}% {formatSignedPt(pt10a.tp, 2)} TP
          </span>
        </div>

        <div className="yct-kpi">
          <span className="yct-kpi-label">Spread 10a − 2a</span>
          <span className="yct-kpi-value">
            {formatSignedPt(spread10s2s, 2)} p.p.
          </span>
          <span className="yct-kpi-sub">
            ({spreadBps > 0 ? `+${spreadBps}` : spreadBps < 0 ? `−${Math.abs(spreadBps)}` : '0'} pb · 5a = {formatPt(pt5a.total, 2)}%)
          </span>
          <span
            className={`yct-badge ${
              isInverted
                ? 'yct-badge--warn'
                : isFlat
                  ? 'yct-badge--neutral'
                  : 'yct-badge--ok'
            }`}
          >
            {isInverted
              ? 'Curva invertida'
              : isFlat
                ? 'Curva achatada'
                : 'Inclinação normal'}
          </span>
        </div>
      </div>

      <div className="yct-panel">
        <div className="yct-legend">
          <span className="yct-legend-item">
            <span className="yct-swatch" style={{ background: 'var(--chart-2, #b85000)' }} />
            Taxa total y⁽ⁿ⁾ = Expectativas + TP
          </span>
          <span className="yct-legend-item">
            <span className="yct-swatch" style={{ background: 'var(--chart-1, #006ba4)' }} />
            Componente de expectativas
          </span>
          <span className="yct-legend-item">
            <span
              className="yct-swatch yct-swatch--box"
              style={{
                background:
                  termPremium >= 0 ? 'var(--chart-3, #007556)' : 'var(--chart-4, #9c3a70)',
              }}
            />
            Prêmio a termo ({termPremium >= 0 ? 'positivo' : 'negativo'})
          </span>
          <span className="yct-legend-item">
            <span
              className="yct-swatch yct-swatch--dashed"
              style={{ color: 'var(--muted, #555c57)' }}
            />
            Curva base de referência (normal)
          </span>
        </div>

        <svg
          viewBox={`0 0 ${svgW} ${svgH}`}
          width="100%"
          role="img"
          aria-label={`Estrutura a termo da taxa de juros nos vértices 3m a 10a para o cenário ${SCENARIO_META[scenario].label}, com spread 10a menos 2a de ${formatSignedPt(spread10s2s, 2)} pontos percentuais`}
        >
          {/* Grade horizontal */}
          {yTicks.map((v) => (
            <g key={`yt-${v}`}>
              <line
                x1={pad.left}
                y1={sy(v)}
                x2={svgW - pad.right}
                y2={sy(v)}
                stroke="var(--line, #dcdad2)"
                strokeWidth={0.85}
              />
              <text
                x={pad.left - 8}
                y={sy(v) + 3.5}
                textAnchor="end"
                fontSize={10}
                fill="var(--muted, #555c57)"
              >
                {formatPt(v, 0)}%
              </text>
            </g>
          ))}

          {/* Guias verticais nos vértices */}
          {VERTICES.map((v, idx) => (
            <line
              key={`vx-${v.id}`}
              x1={sx(idx)}
              y1={pad.top}
              x2={sx(idx)}
              y2={svgH - pad.bottom}
              stroke="var(--line, #dcdad2)"
              strokeWidth={0.8}
              strokeDasharray="2 3"
            />
          ))}

          {/* Eixos */}
          <line
            x1={pad.left}
            y1={pad.top}
            x2={pad.left}
            y2={svgH - pad.bottom}
            stroke="var(--border-strong, #707772)"
            strokeWidth={1.3}
          />
          <line
            x1={pad.left}
            y1={svgH - pad.bottom}
            x2={svgW - pad.right}
            y2={svgH - pad.bottom}
            stroke="var(--border-strong, #707772)"
            strokeWidth={1.3}
          />
          <text
            x={pad.left - 38}
            y={pad.top - 9}
            fontSize={10}
            fontWeight={600}
            fill="var(--muted, #555c57)"
          >
            Taxa (% a.a.)
          </text>
          <text
            x={svgW - pad.right}
            y={svgH - 8}
            textAnchor="end"
            fontSize={10}
            fontWeight={600}
            fill="var(--muted, #555c57)"
          >
            Prazo / vencimento
          </text>

          {/* Faixa do prêmio a termo */}
          <path
            d={paths.ribbonPath}
            fill={termPremium >= 0 ? 'var(--chart-3, #007556)' : 'var(--chart-4, #9c3a70)'}
            opacity={0.18}
          />

          {/* Segmentos verticais de decomposição em cada vértice */}
          {curve.map((pt, idx) => (
            <line
              key={`seg-${pt.id}`}
              x1={sx(idx)}
              y1={sy(pt.expectations)}
              x2={sx(idx)}
              y2={sy(pt.total)}
              stroke={termPremium >= 0 ? 'var(--chart-3, #007556)' : 'var(--chart-4, #9c3a70)'}
              strokeWidth={4}
              strokeLinecap="round"
              opacity={0.65}
            />
          ))}

          {/* Curva base tracejada de referência */}
          <path
            d={paths.basePath}
            fill="none"
            stroke="var(--muted, #555c57)"
            strokeWidth={1.7}
            strokeDasharray="5 4"
            opacity={0.78}
          />

          {/* Curva de expectativas */}
          <path
            d={paths.expPath}
            fill="none"
            stroke="var(--chart-1, #006ba4)"
            strokeWidth={2.4}
          />

          {/* Curva total */}
          <path
            d={paths.totalPath}
            fill="none"
            stroke="var(--chart-2, #b85000)"
            strokeWidth={2.8}
          />

          {/* Marcadores e rótulos nos 6 vértices */}
          {curve.map((pt, idx) => {
            const cx = sx(idx);
            const cyTot = sy(pt.total);
            const cyExp = sy(pt.expectations);
            const totalAbove = pt.tp >= 0;
            const totLabelY = Math.max(pad.top + 10, Math.min(svgH - pad.bottom - 8, totalAbove ? cyTot - 10 : cyTot + 16));
            const expLabelY = Math.max(pad.top + 10, Math.min(svgH - pad.bottom - 8, totalAbove ? cyExp + 16 : cyExp - 10));
            const close = Math.abs(cyTot - cyExp) < 15;
            const isFirst = idx === 0;
            const labelX = isFirst ? cx + 6 : cx;
            const labelAnchor = isFirst ? 'start' : 'middle';

            return (
              <g key={`pt-${pt.id}`}>
                <circle
                  cx={cx}
                  cy={cyExp}
                  r={4.2}
                  fill="var(--paper, #f8f7f3)"
                  stroke="var(--chart-1, #006ba4)"
                  strokeWidth={2.2}
                />
                <circle
                  cx={cx}
                  cy={cyTot}
                  r={5}
                  fill="var(--chart-2, #b85000)"
                  stroke="var(--paper, #f8f7f3)"
                  strokeWidth={1.8}
                />

                <text
                  x={labelX}
                  y={totLabelY}
                  textAnchor={labelAnchor}
                  fontSize={10.2}
                  fontWeight={700}
                  fill="var(--chart-2, #b85000)"
                  {...haloProps}
                >
                  {formatPt(pt.total, 2)}%
                </text>

                {!close && (
                  <text
                    x={labelX}
                    y={expLabelY}
                    textAnchor={labelAnchor}
                    fontSize={9.4}
                    fontWeight={600}
                    fill="var(--chart-1, #006ba4)"
                    {...haloProps}
                  >
                    {formatPt(pt.expectations, 2)}%
                  </text>
                )}

                <text
                  x={cx}
                  y={svgH - pad.bottom + 16}
                  textAnchor="middle"
                  fontSize={10.5}
                  fontWeight={700}
                  fill="var(--ink, #1f2421)"
                >
                  {pt.label}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="yct-note">
        <strong>Transmissão via expectativas e duração:</strong> {SCENARIO_META[scenario].summary}{' '}
        No vértice de 10 anos, a taxa total de {formatPt(pt10a.total, 2)}% decompõe-se em{' '}
        {formatPt(pt10a.expectations, 2)}% de média esperada de taxas curtas futuras e{' '}
        {formatSignedPt(pt10a.tp, 2)} p.p. de prêmio a termo.
      </div>
    </div>
  );
}

export const yieldCurveTransmissionLabWidget: WidgetDefinition<YieldCurveTransmissionLabProps> = {
  id: 'yield-curve-transmission-lab',
  bookSlug: 'macroeconomia-bancos-centrais',
  kind: 'interactive_lab',
  title: 'Laboratório de Curva de Juros e Forward Guidance',
  propsSchema: yieldCurveTransmissionLabPropsSchema,
  defaultProps: YIELD_CURVE_TRANSMISSION_LAB_DEFAULT_PROPS,
  Component: YieldCurveTransmissionLabComponent,
};

export default yieldCurveTransmissionLabWidget;
