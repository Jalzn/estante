import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

const probTuple = z.tuple([
  z.number().min(0).max(1),
  z.number().min(0).max(1),
  z.number().min(0).max(1),
]);

export const klDivergencePropsSchema = z
  .object({
    p: probTuple.default([0.6, 0.3, 0.1]),
    q: probTuple.default([0.34, 0.33, 0.33]),
  })
  .strict();

export type KlDivergenceProps = z.infer<typeof klDivergencePropsSchema>;

export const KL_DIVERGENCE_DEFAULT_PROPS: KlDivergenceProps = {
  p: [0.6, 0.3, 0.1],
  q: [0.34, 0.33, 0.33],
};

type Triple = [number, number, number];

export interface KlComputation {
  p: Triple;
  q: Triple;
  entropyP: number;
  crossEntropyPQ: number; // Infinity se houver p_i > 0 e q_i === 0
  klPQ: number;
  klQP: number;
  asymmetry: number | null; // null se ambos forem +Infinity
  termsPQ: [number, number, number];
  maxEntropy: number;
}

const EVENT_LABELS: [string, string, string] = ['x₁', 'x₂', 'x₃'];

function formatPt(value: number, digits = 3): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatNats(value: number | null, digits = 3): string {
  if (value === null) {
    return 'indef.';
  }
  if (!Number.isFinite(value)) {
    return '+∞';
  }
  return `${formatPt(value, digits)} nats`;
}

function formatPct(prob: number): string {
  if (prob === 0) {
    return '0,0%';
  }
  if (prob < 0.001) {
    return `${formatPt(prob * 100, 2)}%`;
  }
  return `${formatPt(prob * 100, 1)}%`;
}

export function normalizeTriple(raw: readonly [number, number, number]): Triple {
  const a = Math.max(0, raw[0]);
  const b = Math.max(0, raw[1]);
  const c = Math.max(0, raw[2]);
  const sum = a + b + c;
  if (sum <= 1e-12) {
    return [1 / 3, 1 / 3, 1 / 3];
  }
  return [a / sum, b / sum, c / sum];
}

function updateSimplex(current: Triple, idx: 0 | 1 | 2, nextVal: number): Triple {
  const clamped = Math.max(0, Math.min(1, nextVal));
  const rem = Math.max(0, 1 - clamped);
  const others = ([0, 1, 2] as const).filter((i) => i !== idx);
  const otherSum = current[others[0]] + current[others[1]];
  const next: Triple = [...current] as Triple;
  next[idx] = clamped;

  if (otherSum > 1e-12) {
    next[others[0]] = (current[others[0]] / otherSum) * rem;
    next[others[1]] = (current[others[1]] / otherSum) * rem;
  } else {
    next[others[0]] = rem / 2;
    next[others[1]] = rem / 2;
  }
  return next;
}

export function computeKlMetrics(pRaw: Triple, qRaw: Triple): KlComputation {
  const p = normalizeTriple(pRaw);
  const q = normalizeTriple(qRaw);

  let entropyP = 0;
  let crossEntropyPQ = 0;
  let klPQ = 0;
  let klQP = 0;
  const termsPQ: [number, number, number] = [0, 0, 0];

  for (let i = 0; i < 3; i += 1) {
    const pi = p[i];
    const qi = q[i];

    if (pi > 0) {
      entropyP -= pi * Math.log(pi);
      if (qi === 0) {
        crossEntropyPQ = Infinity;
        klPQ = Infinity;
        termsPQ[i] = Infinity;
      } else {
        if (Number.isFinite(crossEntropyPQ)) {
          crossEntropyPQ -= pi * Math.log(qi);
        }
        const term = pi * Math.log(pi / qi);
        termsPQ[i] = term;
        if (Number.isFinite(klPQ)) {
          klPQ += term;
        }
      }
    } else {
      termsPQ[i] = 0;
    }

    if (qi > 0) {
      if (pi === 0) {
        klQP = Infinity;
      } else if (Number.isFinite(klQP)) {
        klQP += qi * Math.log(qi / pi);
      }
    }
  }

  // Limpa ruído numérico minúsculo abaixo de 0
  if (Number.isFinite(klPQ) && klPQ < 0 && klPQ > -1e-12) {
    klPQ = 0;
  }
  if (Number.isFinite(klQP) && klQP < 0 && klQP > -1e-12) {
    klQP = 0;
  }
  if (entropyP < 0 && entropyP > -1e-12) {
    entropyP = 0;
  }

  let asymmetry: number | null;
  if (Number.isFinite(klPQ) && Number.isFinite(klQP)) {
    asymmetry = Math.abs(klPQ - klQP);
  } else if (!Number.isFinite(klPQ) && !Number.isFinite(klQP)) {
    asymmetry = null;
  } else {
    asymmetry = Infinity;
  }

  return {
    p,
    q,
    entropyP,
    crossEntropyPQ,
    klPQ,
    klQP,
    asymmetry,
    termsPQ,
    maxEntropy: Math.log(3),
  };
}

function triplesClose(a: Triple, b: Triple): boolean {
  return (
    Math.abs(a[0] - b[0]) < 0.005 &&
    Math.abs(a[1] - b[1]) < 0.005 &&
    Math.abs(a[2] - b[2]) < 0.005
  );
}

function KlDivergenceLabComponent(props: KlDivergenceProps) {
  const uid = useId();
  const [p, setP] = useState<Triple>(() => normalizeTriple(props.p));
  const [q, setQ] = useState<Triple>(() => normalizeTriple(props.q));

  const pSig = props.p.join(',');
  const qSig = props.q.join(',');

  useEffect(() => {
    setP(normalizeTriple(props.p));
  }, [pSig]);

  useEffect(() => {
    setQ(normalizeTriple(props.q));
  }, [qSig]);

  const metrics = useMemo(() => computeKlMetrics(p, q), [p, q]);

  const handleSwap = () => {
    setP(q);
    setQ(p);
  };

  const handleReset = () => {
    setP(normalizeTriple(props.p));
    setQ(normalizeTriple(props.q));
  };

  // Presets pedagógicos
  const applyEqual = () => setQ([...p] as Triple);
  const applyUniformQ = () => setQ([1 / 3, 1 / 3, 1 / 3]);
  const applyNearZeroTail = () => {
    setP([0.5, 0.3, 0.2]);
    setQ([0.5, 0.499, 0.001]);
  };
  const applyZeroSupport = () => {
    setP([0.5, 0.3, 0.2]);
    setQ([0.5, 0.5, 0]);
  };

  const isEqual = triplesClose(metrics.p, metrics.q);
  const isUniformQ = triplesClose(metrics.q, [1 / 3, 1 / 3, 1 / 3]);
  const isNearZeroTail =
    triplesClose(metrics.p, [0.5, 0.3, 0.2]) &&
    Math.abs(metrics.q[2] - 0.001) < 0.0006;
  const isZeroSupport =
    triplesClose(metrics.p, [0.5, 0.3, 0.2]) && metrics.q[2] === 0;

  // Dimensões do gráfico SVG de barras pareadas
  const svgW = 540;
  const svgH = 228;
  const padL = 44;
  const padR = 20;
  const padT = 34;
  const padB = 54;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;
  const groupW = plotW / 3;
  const barW = 42;
  const barGap = 10;

  // Proporções da barra de identidade H(P, Q) = H(P) + D_KL(P || Q)
  const identityFinite = Number.isFinite(metrics.crossEntropyPQ) && metrics.crossEntropyPQ > 1e-9;
  const hpShare = identityFinite
    ? (metrics.entropyP / metrics.crossEntropyPQ) * 100
    : metrics.entropyP > 0
      ? 28
      : 0;
  const klShare = identityFinite
    ? (metrics.klPQ / metrics.crossEntropyPQ) * 100
    : !Number.isFinite(metrics.klPQ)
      ? 72
      : 0;

  return (
    <div
      className="kld-root"
      role="region"
      aria-label="Laboratório interativo de entropia cruzada e divergência de Kullback-Leibler"
    >
      <style>{`
        .kld-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .kld-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .kld-presets,
        .kld-actions {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
        }
        .kld-btn {
          min-height: 36px;
          padding: 0.3rem 0.62rem;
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
        .kld-btn--swap {
          border-color: var(--accent);
          color: var(--accent);
          font-weight: 600;
        }
        .kld-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .kld-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .kld-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .kld-btn:focus-visible,
        .kld-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .kld-chart-wrap {
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .kld-chart-head {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem 0.9rem;
          margin-bottom: 0.45rem;
        }
        .kld-chart-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .kld-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.9rem;
          font-size: 0.76rem;
          color: var(--muted);
        }
        .kld-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .kld-box-p {
          width: 14px;
          height: 12px;
          border-radius: 2px;
          background: var(--accent);
          border: 1.5px solid var(--accent);
          display: inline-block;
        }
        .kld-box-q {
          width: 14px;
          height: 12px;
          border-radius: 2px;
          background: repeating-linear-gradient(
            -45deg,
            var(--chart-2, #b85000),
            var(--chart-2, #b85000) 2px,
            transparent 2px,
            transparent 5px
          );
          border: 1.5px dashed var(--chart-2, #b85000);
          display: inline-block;
        }
        .kld-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 10px;
        }
        .kld-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.55rem 0;
        }
        .kld-metric {
          padding: 0 0.75rem;
          min-width: 0;
        }
        .kld-metric:first-child {
          padding-left: 0;
        }
        .kld-metric:last-child {
          padding-right: 0;
        }
        .kld-metric + .kld-metric {
          border-left: 1px solid var(--line);
        }
        .kld-metric-label {
          font-size: 0.72rem;
          font-weight: 500;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .kld-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.98rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .kld-metric-value--p {
          color: var(--accent);
        }
        .kld-metric-value--kl {
          color: var(--chart-2, #b85000);
        }
        .kld-metric-value--warn {
          color: var(--warn);
        }
        .kld-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.14rem;
          line-height: 1.25;
        }
        .kld-identity-strip {
          display: grid;
          grid-template-columns: minmax(0, 1.45fr) minmax(0, 1fr);
          gap: 0.75rem 1.2rem;
          align-items: center;
          padding: 0.65rem 0;
          border-bottom: 1px solid var(--line);
        }
        .kld-identity-box {
          min-width: 0;
        }
        .kld-identity-eq {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.77rem;
          color: var(--ink);
          margin-bottom: 0.35rem;
          line-height: 1.35;
        }
        .kld-stack-track {
          display: flex;
          width: 100%;
          height: 10px;
          border-radius: 999px;
          overflow: hidden;
          background: var(--surface);
          border: 1px solid var(--line);
        }
        .kld-stack-hp {
          height: 100%;
          background: var(--accent);
          transition: width 160ms ease;
        }
        .kld-stack-kl {
          height: 100%;
          background: repeating-linear-gradient(
            -45deg,
            var(--chart-2, #b85000),
            var(--chart-2, #b85000) 4px,
            color-mix(in srgb, var(--chart-2, #b85000) 35%, var(--paper)) 4px,
            color-mix(in srgb, var(--chart-2, #b85000) 35%, var(--paper)) 8px
          );
          transition: width 160ms ease;
        }
        .kld-stack-kl--inf {
          background: var(--warn);
        }
        .kld-asym-box {
          padding: 0.45rem 0.65rem;
          border-radius: 8px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .kld-asym-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.12rem;
        }
        .kld-asym-val {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.9rem;
          font-weight: 700;
          color: var(--ink);
        }
        .kld-asym-val--warn {
          color: var(--warn);
        }
        .kld-controls-cols {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem 1.25rem;
          padding-top: 0.7rem;
        }
        .kld-dist-col {
          padding: 0.65rem 0.75rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .kld-dist-head {
          display: flex;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.4rem;
          margin-bottom: 0.5rem;
        }
        .kld-dist-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .kld-dist-sum {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .kld-slider-row {
          margin-bottom: 0.42rem;
        }
        .kld-slider-row:last-child {
          margin-bottom: 0;
        }
        .kld-slider-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.12rem;
        }
        .kld-slider-label {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--ink);
        }
        .kld-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.75rem;
          font-weight: 600;
          padding: 0.05rem 0.4rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
        }
        .kld-pill--q {
          background: color-mix(in srgb, var(--chart-2, #b85000) 14%, var(--paper));
          color: var(--chart-2, #b85000);
        }
        .kld-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 22px;
          display: block;
        }
        .kld-range--q {
          accent-color: var(--chart-2, #b85000);
        }
        @media (max-width: 680px) {
          .kld-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .kld-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .kld-identity-strip,
          .kld-controls-cols {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 480px) {
          .kld-btn {
            min-height: 44px;
            padding: 0.38rem 0.65rem;
          }
          .kld-metric-value {
            font-size: 0.9rem;
          }
        }
      `}</style>

      <div className="kld-header">
        <div className="kld-presets" role="group" aria-label="Cenários rápidos de distribuições P e Q">
          <button
            type="button"
            className="kld-btn"
            data-active={isEqual}
            onClick={applyEqual}
          >
            Iguais (P = Q)
          </button>
          <button
            type="button"
            className="kld-btn"
            data-active={isUniformQ}
            onClick={applyUniformQ}
          >
            Q uniforme
          </button>
          <button
            type="button"
            className="kld-btn"
            data-active={isNearZeroTail}
            aria-label="Cauda descoberta com q3 igual a 0,001 e p3 igual a 0,2"
            onClick={applyNearZeroTail}
          >
            q₃ → 0 (cauda descoberta)
          </button>
          <button
            type="button"
            className="kld-btn"
            data-active={isZeroSupport}
            aria-label="Suporte nulo com q3 igual a 0 e p3 igual a 0,2"
            onClick={applyZeroSupport}
          >
            Suporte nulo (q₃ = 0)
          </button>
        </div>

        <div className="kld-actions">
          <button
            type="button"
            className="kld-btn kld-btn--swap"
            aria-label="Trocar as distribuições P e Q"
            onClick={handleSwap}
          >
            Trocar P ↔ Q
          </button>
          <button type="button" className="kld-btn kld-btn--reset" onClick={handleReset}>
            Resetar
          </button>
        </div>
      </div>

      {/* Gráfico de barras pareadas em SVG */}
      <div className="kld-chart-wrap">
        <div className="kld-chart-head">
          <span className="kld-chart-title">Distribuições discretas pareadas e contribuição por evento</span>
          <div className="kld-legend">
            <span className="kld-legend-item">
              <span className="kld-box-p" aria-hidden="true" />
              <span>P (verdadeira / referência)</span>
            </span>
            <span className="kld-legend-item">
              <span className="kld-box-q" aria-hidden="true" />
              <span>Q (modelo / aproximação)</span>
            </span>
          </div>
        </div>

        <svg
          className="kld-svg"
          viewBox={`0 0 ${svgW} ${svgH}`}
          role="img"
          aria-label={`Gráfico de barras pareadas de P igual a (${formatPct(metrics.p[0])}, ${formatPct(metrics.p[1])}, ${formatPct(metrics.p[2])}) e Q igual a (${formatPct(metrics.q[0])}, ${formatPct(metrics.q[1])}, ${formatPct(metrics.q[2])})`}
        >
          <defs>
            <pattern
              id={`${uid}-hatch-q`}
              width="7"
              height="7"
              patternUnits="userSpaceOnUse"
              patternTransform="rotate(45)"
            >
              <rect
                width="7"
                height="7"
                fill="var(--chart-2, #b85000)"
                fillOpacity="0.16"
              />
              <line
                x1="0"
                y1="0"
                x2="0"
                y2="7"
                stroke="var(--chart-2, #b85000)"
                strokeWidth="2.2"
                strokeOpacity="0.72"
              />
            </pattern>
          </defs>

          {/* Linhas de grade horizontais (0%, 25%, 50%, 75%, 100%) */}
          {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
            const y = padT + plotH * (1 - tick);
            return (
              <g key={`grid-${tick}`}>
                <line
                  x1={padL}
                  y1={y}
                  x2={svgW - padR}
                  y2={y}
                  stroke={tick === 0 ? 'var(--border-strong)' : 'var(--line)'}
                  strokeWidth={tick === 0 ? '1.3' : '1'}
                />
                <text
                  x={padL - 8}
                  y={y + 4}
                  textAnchor="end"
                  fontSize="10.5"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {Math.round(tick * 100)}%
                </text>
              </g>
            );
          })}

          {/* Barras pareadas para x1, x2, x3 */}
          {([0, 1, 2] as const).map((i) => {
            const centerX = padL + groupW * (i + 0.5);
            const xP = centerX - barGap / 2 - barW;
            const xQ = centerX + barGap / 2;

            const hP = metrics.p[i] * plotH;
            const hQ = metrics.q[i] * plotH;
            const yP = padT + plotH - hP;
            const yQ = padT + plotH - hQ;

            const term = metrics.termsPQ[i];
            const termText = !Number.isFinite(term)
              ? '+∞'
              : `${term >= 0 ? '+' : ''}${formatPt(term, 3)}`;

            return (
              <g key={`ev-${i}`}>
                {/* Barra P (sólida) */}
                <rect
                  x={xP}
                  y={yP}
                  width={barW}
                  height={Math.max(1.5, hP)}
                  rx="3"
                  fill="var(--accent)"
                  stroke="var(--accent)"
                  strokeWidth="1.2"
                />
                <text
                  x={xP + barW / 2}
                  y={Math.max(15, yP - 7)}
                  textAnchor="middle"
                  fontSize="11"
                  fontWeight="700"
                  fill="var(--accent)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {formatPct(metrics.p[i])}
                </text>

                {/* Barra Q (hachurada + tracejada) */}
                <rect
                  x={xQ}
                  y={yQ}
                  width={barW}
                  height={Math.max(1.5, hQ)}
                  rx="3"
                  fill={`url(#${uid}-hatch-q)`}
                  stroke="var(--chart-2, #b85000)"
                  strokeWidth="1.6"
                  strokeDasharray="4 3"
                />
                <text
                  x={xQ + barW / 2}
                  y={Math.max(15, yQ - 7)}
                  textAnchor="middle"
                  fontSize="11"
                  fontWeight="700"
                  fill="var(--chart-2, #b85000)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {formatPct(metrics.q[i])}
                </text>

                {/* Rótulo do evento + parcela local de KL */}
                <text
                  x={centerX}
                  y={padT + plotH + 19}
                  textAnchor="middle"
                  fontSize="12.5"
                  fontWeight="700"
                  fill="var(--ink)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {EVENT_LABELS[i]}
                </text>
                <text
                  x={centerX}
                  y={padT + plotH + 37}
                  textAnchor="middle"
                  fontSize="10.2"
                  fill={!Number.isFinite(term) ? 'var(--warn)' : 'var(--muted)'}
                  fontWeight={!Number.isFinite(term) ? '700' : '500'}
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  p·ln(p/q) = {termText}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Métricas em nats */}
      <div className="kld-metrics" aria-live="polite">
        <div className="kld-metric">
          <div className="kld-metric-label">Entropia H(P)</div>
          <div className="kld-metric-value kld-metric-value--p">
            {formatNats(metrics.entropyP)}
          </div>
          <div className="kld-metric-sub">
            Máx. ln(3) = {formatPt(metrics.maxEntropy, 3)}
          </div>
        </div>

        <div className="kld-metric">
          <div className="kld-metric-label">Entropia cruzada H(P, Q)</div>
          <div
            className={`kld-metric-value ${
              !Number.isFinite(metrics.crossEntropyPQ) ? 'kld-metric-value--warn' : ''
            }`}
          >
            {formatNats(metrics.crossEntropyPQ)}
          </div>
          <div className="kld-metric-sub">H(P) + D_KL(P ‖ Q)</div>
        </div>

        <div className="kld-metric">
          <div className="kld-metric-label">KL direta D_KL(P ‖ Q)</div>
          <div
            className={`kld-metric-value ${
              !Number.isFinite(metrics.klPQ)
                ? 'kld-metric-value--warn'
                : 'kld-metric-value--kl'
            }`}
          >
            {formatNats(metrics.klPQ)}
          </div>
          <div className="kld-metric-sub">
            {!Number.isFinite(metrics.klPQ) ? 'qᵢ = 0 onde pᵢ > 0' : 'Custo extra de usar Q'}
          </div>
        </div>

        <div className="kld-metric">
          <div className="kld-metric-label">KL reversa D_KL(Q ‖ P)</div>
          <div
            className={`kld-metric-value ${
              !Number.isFinite(metrics.klQP) ? 'kld-metric-value--warn' : ''
            }`}
          >
            {formatNats(metrics.klQP)}
          </div>
          <div className="kld-metric-sub">
            {!Number.isFinite(metrics.klQP) ? 'pᵢ = 0 onde qᵢ > 0' : 'Ordem trocada'}
          </div>
        </div>
      </div>

      {/* Identidade de decomposição + assimetria */}
      <div className="kld-identity-strip" aria-live="polite">
        <div className="kld-identity-box">
          <div className="kld-identity-eq">
            <strong>Identidade:</strong> H(P, Q) = H(P) + D_KL(P ‖ Q) →{' '}
            {Number.isFinite(metrics.crossEntropyPQ)
              ? `${formatPt(metrics.crossEntropyPQ, 3)} = ${formatPt(metrics.entropyP, 3)} + ${formatPt(metrics.klPQ, 3)} nats`
              : `+∞ = ${formatPt(metrics.entropyP, 3)} + (+∞)`}
          </div>
          <div className="kld-stack-track" aria-hidden="true">
            <div className="kld-stack-hp" style={{ width: `${hpShare.toFixed(1)}%` }} />
            <div
              className={`kld-stack-kl ${!Number.isFinite(metrics.klPQ) ? 'kld-stack-kl--inf' : ''}`}
              style={{ width: `${klShare.toFixed(1)}%` }}
            />
          </div>
        </div>

        <div className="kld-asym-box">
          <div className="kld-asym-label">Assimetria |D_KL(P ‖ Q) − D_KL(Q ‖ P)|</div>
          <div
            className={`kld-asym-val ${
              metrics.asymmetry === null || !Number.isFinite(metrics.asymmetry)
                ? 'kld-asym-val--warn'
                : ''
            }`}
          >
            {formatNats(metrics.asymmetry)}
          </div>
        </div>
      </div>

      {/* Controles das massas de P e Q (renormalização automática no simplex) */}
      <div className="kld-controls-cols">
        <div className="kld-dist-col">
          <div className="kld-dist-head">
            <span className="kld-dist-title">Distribuição P (referência)</span>
            <span className="kld-dist-sum">∑ pᵢ = 1,00</span>
          </div>
          {([0, 1, 2] as const).map((idx) => (
            <div className="kld-slider-row" key={`p-${idx}`}>
              <div className="kld-slider-top">
                <label className="kld-slider-label" htmlFor={`${uid}-p-${idx}`}>
                  p{idx + 1} ({EVENT_LABELS[idx]})
                </label>
                <span className="kld-pill">{formatPt(metrics.p[idx], 3)}</span>
              </div>
              <input
                id={`${uid}-p-${idx}`}
                className="kld-range"
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={Number(metrics.p[idx].toFixed(3))}
                aria-label={`Probabilidade p${idx + 1} da distribuição P`}
                onChange={(e) => setP((prev) => updateSimplex(prev, idx, Number(e.target.value)))}
              />
            </div>
          ))}
        </div>

        <div className="kld-dist-col">
          <div className="kld-dist-head">
            <span className="kld-dist-title">Distribuição Q (modelo)</span>
            <span className="kld-dist-sum">∑ qᵢ = 1,00</span>
          </div>
          {([0, 1, 2] as const).map((idx) => (
            <div className="kld-slider-row" key={`q-${idx}`}>
              <div className="kld-slider-top">
                <label className="kld-slider-label" htmlFor={`${uid}-q-${idx}`}>
                  q{idx + 1} ({EVENT_LABELS[idx]})
                </label>
                <span className="kld-pill kld-pill--q">{formatPt(metrics.q[idx], 3)}</span>
              </div>
              <input
                id={`${uid}-q-${idx}`}
                className="kld-range kld-range--q"
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={Number(metrics.q[idx].toFixed(3))}
                aria-label={`Probabilidade q${idx + 1} da distribuição Q`}
                onChange={(e) => setQ((prev) => updateSimplex(prev, idx, Number(e.target.value)))}
              />
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export const klDivergenceLabWidget: WidgetDefinition<KlDivergenceProps> = {
  id: 'kl-divergence-lab',
  bookSlug: 'fundamentos-dl-mlp',
  kind: 'interactive_lab',
  title: 'Entropia cruzada e assimetria da divergência de Kullback–Leibler',
  propsSchema: klDivergencePropsSchema,
  defaultProps: KL_DIVERGENCE_DEFAULT_PROPS,
  Component: KlDivergenceLabComponent,
};

export default klDivergenceLabWidget;
