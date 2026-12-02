import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const sdpaScalePropsSchema = z
  .object({
    dk: z.number().int().min(2).max(512).default(64),
    scaled: z.boolean().default(false),
    causal: z.boolean().default(true),
  })
  .strict();

export type SdpaScaleProps = z.infer<typeof sdpaScalePropsSchema>;

export const SDPA_SCALE_DEFAULT_PROPS: SdpaScaleProps = {
  dk: 64,
  scaled: false,
  causal: true,
};

const TOKENS = ['O', 'modelo', 'prevê', 'o', 'próximo'] as const;
const SEQ_LEN = TOKENS.length;
const MAX_DK = 512;
const QUICK_DK_VALUES = [4, 16, 64, 256, 512] as const;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function generateDeterministicQK(): { q: Float64Array[]; k: Float64Array[] } {
  const rand = mulberry32(726);
  const nextGaussian = (): number => {
    const u1 = Math.max(1e-12, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  const q: Float64Array[] = [];
  const k: Float64Array[] = [];
  for (let i = 0; i < SEQ_LEN; i += 1) {
    const rowQ = new Float64Array(MAX_DK);
    const rowK = new Float64Array(MAX_DK);
    for (let d = 0; d < MAX_DK; d += 1) {
      rowQ[d] = nextGaussian();
      rowK[d] = nextGaussian();
    }
    q.push(rowQ);
    k.push(rowK);
  }
  return { q, k };
}

const FIXED_QK = generateDeterministicQK();

export interface SdpaComputation {
  dk: number;
  scaled: boolean;
  causal: boolean;
  logits: number[][]; // -Infinity quando mascarado
  attn: number[][];
  rowEntropies: number[];
  meanEntropy: number;
  lastRowEntropy: number;
  rowJacobianNorms: number[];
  maxJacobianNorm: number;
  lastRowJacobianNorm: number;
  logitStd: number;
  theoreticalStd: number;
  lastRowMaxProb: number;
  isGradientCollapsed: boolean;
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatSmallMetric(value: number): string {
  if (value === 0) return '0,000';
  if (value < 0.0005) {
    return value.toExponential(1).replace('.', ',');
  }
  return formatPt(value, 3);
}

export function computeSdpaMetrics(
  dk: number,
  scaled: boolean,
  causal: boolean,
): SdpaComputation {
  const safeDk = Math.max(2, Math.min(MAX_DK, Math.round(dk)));
  const invScale = scaled ? 1 / Math.sqrt(safeDk) : 1;

  const logits: number[][] = [];
  const attn: number[][] = [];
  const rowEntropies: number[] = [];
  const rowJacobianNorms: number[] = [];
  const visibleLogits: number[] = [];

  for (let i = 0; i < SEQ_LEN; i += 1) {
    const rowLogits = new Array<number>(SEQ_LEN);
    let maxLogit = -Infinity;

    for (let j = 0; j < SEQ_LEN; j += 1) {
      if (causal && j > i) {
        rowLogits[j] = -Infinity;
      } else {
        let dot = 0;
        const qi = FIXED_QK.q[i];
        const kj = FIXED_QK.k[j];
        for (let d = 0; d < safeDk; d += 1) {
          dot += qi[d] * kj[d];
        }
        const val = dot * invScale;
        rowLogits[j] = val;
        visibleLogits.push(val);
        if (val > maxLogit) {
          maxLogit = val;
        }
      }
    }

    const rowAttn = new Array<number>(SEQ_LEN).fill(0);
    let sumExp = 0;
    for (let j = 0; j < SEQ_LEN; j += 1) {
      if (Number.isFinite(rowLogits[j])) {
        const e = Math.exp(rowLogits[j] - maxLogit);
        rowAttn[j] = e;
        sumExp += e;
      }
    }

    let entropy = 0;
    let sumSq = 0;
    let sumCube = 0;
    for (let j = 0; j < SEQ_LEN; j += 1) {
      const p = sumExp > 0 ? rowAttn[j] / sumExp : 0;
      rowAttn[j] = p;
      if (p > 1e-15) {
        entropy -= p * Math.log(p);
      }
      sumSq += p * p;
      sumCube += p * p * p;
    }

    // Norma de Frobenius exata da Jacobiana J = diag(a) - a a^T:
    // ||J||_F^2 = sum(a_j^2) - 2*sum(a_j^3) + (sum(a_j^2))^2
    const frobSq = Math.max(0, sumSq - 2 * sumCube + sumSq * sumSq);
    const jacNorm = Math.sqrt(frobSq);

    logits.push(rowLogits);
    attn.push(rowAttn);
    rowEntropies.push(entropy);
    rowJacobianNorms.push(jacNorm);
  }

  const meanLogit =
    visibleLogits.reduce((acc, v) => acc + v, 0) / Math.max(1, visibleLogits.length);
  const variance =
    visibleLogits.reduce((acc, v) => acc + (v - meanLogit) ** 2, 0) /
    Math.max(1, visibleLogits.length);
  const logitStd = Math.sqrt(variance);

  const meanEntropy =
    rowEntropies.reduce((acc, v) => acc + v, 0) / rowEntropies.length;
  const lastRowEntropy = rowEntropies[SEQ_LEN - 1];
  const maxJacobianNorm = Math.max(...rowJacobianNorms);
  const lastRowJacobianNorm = rowJacobianNorms[SEQ_LEN - 1];
  const lastRowMaxProb = Math.max(...attn[SEQ_LEN - 1]);

  return {
    dk: safeDk,
    scaled,
    causal,
    logits,
    attn,
    rowEntropies,
    meanEntropy,
    lastRowEntropy,
    rowJacobianNorms,
    maxJacobianNorm,
    lastRowJacobianNorm,
    logitStd,
    theoreticalStd: scaled ? 1 : Math.sqrt(safeDk),
    lastRowMaxProb,
    isGradientCollapsed: maxJacobianNorm < 0.05,
  };
}

function SdpaScaleLabComponent(props: SdpaScaleProps) {
  const uid = useId();
  const [dk, setDk] = useState<number>(props.dk);
  const [scaled, setScaled] = useState<boolean>(props.scaled);
  const [causal, setCausal] = useState<boolean>(props.causal);

  useEffect(() => {
    setDk(props.dk);
    setScaled(props.scaled);
    setCausal(props.causal);
  }, [props.dk, props.scaled, props.causal]);

  const data = useMemo(
    () => computeSdpaMetrics(dk, scaled, causal),
    [dk, scaled, causal],
  );

  const handleReset = () => {
    setDk(props.dk);
    setScaled(props.scaled);
    setCausal(props.causal);
  };

  // Dimensões do mapa de calor SVG (5x5)
  const hmW = 350;
  const hmH = 290;
  const hmLeft = 74;
  const hmTop = 44;
  const cellW = 50;
  const cellH = 42;
  const cellGap = 3;

  // Dimensões do gráfico da última linha (logits + softmax)
  const chartW = 350;
  const chartH = 290;
  const lastLogits = data.logits[SEQ_LEN - 1];
  const lastAttn = data.attn[SEQ_LEN - 1];
  const maxAbsLogit = Math.max(
    2.5,
    ...lastLogits.filter((v) => Number.isFinite(v)).map((v) => Math.abs(v)),
  );

  return (
    <div
      className="sdpa-root"
      role="region"
      aria-label="Laboratório interativo de atenção por produto interno escalonado e saturação da softmax"
    >
      <style>{`
        .sdpa-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .sdpa-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .sdpa-quick-dk {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.35rem;
        }
        .sdpa-group-label {
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .sdpa-btn {
          min-height: 44px;
          padding: 0.35rem 0.72rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.8rem;
          font-weight: 600;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .sdpa-btn--sans {
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-weight: 500;
        }
        .sdpa-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .sdpa-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .sdpa-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .sdpa-btn:focus-visible,
        .sdpa-range:focus-visible,
        .sdpa-switch:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .sdpa-controls {
          display: grid;
          grid-template-columns: minmax(0, 1.15fr) auto;
          align-items: center;
          gap: 0.75rem 1.1rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .sdpa-slider-box {
          min-width: 0;
        }
        .sdpa-slider-top {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.2rem;
        }
        .sdpa-slider-label {
          font-size: 0.81rem;
          font-weight: 600;
          color: var(--ink);
        }
        .sdpa-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.76rem;
          font-weight: 700;
          padding: 0.1rem 0.48rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          white-space: nowrap;
        }
        .sdpa-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .sdpa-toggles {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem;
        }
        .sdpa-switch {
          min-height: 44px;
          padding: 0.35rem 0.75rem;
          border-radius: 8px;
          border: 1.5px solid var(--border-strong);
          background: var(--surface);
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.8rem;
          font-weight: 600;
          display: inline-flex;
          align-items: center;
          gap: 0.5rem;
          cursor: pointer;
          white-space: nowrap;
          transition: background-color 140ms ease, border-color 140ms ease;
        }
        .sdpa-switch[aria-checked="true"] {
          border-color: var(--accent);
          background: var(--accent-soft);
        }
        .sdpa-switch-track {
          width: 34px;
          height: 19px;
          border-radius: 999px;
          background: var(--border-strong);
          position: relative;
          flex-shrink: 0;
          transition: background-color 140ms ease;
        }
        .sdpa-switch[aria-checked="true"] .sdpa-switch-track {
          background: var(--accent);
        }
        .sdpa-switch-thumb {
          position: absolute;
          top: 2px;
          left: 2px;
          width: 15px;
          height: 15px;
          border-radius: 50%;
          background: var(--paper);
          transition: transform 140ms ease;
        }
        .sdpa-switch[aria-checked="true"] .sdpa-switch-thumb {
          transform: translateX(15px);
        }
        .sdpa-status-banner {
          margin-top: 0.7rem;
          padding: 0.5rem 0.75rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.4;
          border-left: 3.5px solid var(--ok);
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ink);
        }
        .sdpa-status-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .sdpa-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .sdpa-metric {
          padding: 0 0.75rem;
          min-width: 0;
        }
        .sdpa-metric:first-child {
          padding-left: 0;
        }
        .sdpa-metric:last-child {
          padding-right: 0;
        }
        .sdpa-metric + .sdpa-metric {
          border-left: 1px solid var(--line);
        }
        .sdpa-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .sdpa-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.98rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .sdpa-metric-value--ok {
          color: var(--ok);
        }
        .sdpa-metric-value--warn {
          color: var(--warn);
        }
        .sdpa-metric-value--accent {
          color: var(--accent);
        }
        .sdpa-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .sdpa-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .sdpa-panel {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.7rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .sdpa-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .sdpa-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .sdpa-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .sdpa-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        @media (max-width: 720px) {
          .sdpa-controls {
            grid-template-columns: 1fr;
          }
          .sdpa-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .sdpa-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .sdpa-panels {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      <div className="sdpa-header">
        <div className="sdpa-quick-dk" role="group" aria-label="Dimensões rápidas de chave d_k">
          <span className="sdpa-group-label">Dimensão dₖ:</span>
          {QUICK_DK_VALUES.map((val) => (
            <button
              key={val}
              type="button"
              className="sdpa-btn"
              data-active={dk === val}
              aria-label={`Definir dimensão d_k igual a ${val}`}
              onClick={() => setDk(val)}
            >
              {val}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="sdpa-btn sdpa-btn--sans sdpa-btn--reset"
          aria-label="Resetar parâmetros do laboratório de atenção escalonada"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      <div className="sdpa-controls">
        <div className="sdpa-slider-box">
          <div className="sdpa-slider-top">
            <label className="sdpa-slider-label" htmlFor={`${uid}-dk`}>
              Dimensão das consultas e chaves (dₖ ∈ [2, 512])
            </label>
            <span className="sdpa-pill">
              dₖ = {data.dk} · √dₖ = {formatPt(Math.sqrt(data.dk), 2)}
            </span>
          </div>
          <input
            id={`${uid}-dk`}
            className="sdpa-range"
            type="range"
            min={2}
            max={512}
            step={2}
            value={data.dk}
            aria-label="Dimensão d_k das projeções de consulta e chave"
            onChange={(e) => setDk(Number(e.target.value))}
          />
        </div>

        <div className="sdpa-toggles">
          <button
            type="button"
            role="switch"
            aria-checked={scaled}
            className="sdpa-switch"
            aria-label="Alternar divisão dos produtos internos por raiz quadrada de d_k"
            onClick={() => setScaled((s) => !s)}
          >
            <span className="sdpa-switch-track" aria-hidden="true">
              <span className="sdpa-switch-thumb" />
            </span>
            <span>Escala 1/√dₖ</span>
          </button>

          <button
            type="button"
            role="switch"
            aria-checked={causal}
            className="sdpa-switch"
            aria-label="Alternar máscara causal triangular superior"
            onClick={() => setCausal((c) => !c)}
          >
            <span className="sdpa-switch-track" aria-hidden="true">
              <span className="sdpa-switch-thumb" />
            </span>
            <span>Máscara causal</span>
          </button>
        </div>
      </div>

      <div
        className={`sdpa-status-banner${data.isGradientCollapsed ? ' sdpa-status-banner--warn' : ''}`}
        aria-live="polite"
      >
        {data.isGradientCollapsed ? (
          <>
            <strong>Colapso de gradientes detectado:</strong> sem o fator <code>1/√dₖ</code> em{' '}
            <code>dₖ = {data.dk}</code>, os <em>logits</em> crescem como √dₖ ≈{' '}
            {formatPt(Math.sqrt(data.dk), 1)}, saturando a <em>softmax</em> em distribuição quase{' '}
            <em>one-hot</em> e esmagando ‖J_softmax‖_F para {formatSmallMetric(data.maxJacobianNorm)}.
          </>
        ) : (
          <>
            <strong>Regime bem condicionado:</strong>{' '}
            {scaled
              ? `a divisão por √${data.dk} ≈ ${formatPt(Math.sqrt(data.dk), 2)} mantém os logits em escala O(1), preservando entropia e gradiente não nulo.`
              : `com dₖ = ${data.dk} pequeno, a variância bruta ainda não saturou totalmente a softmax — experimente subir dₖ para 256 ou 512 sem escala.`}
          </>
        )}
      </div>

      <div className="sdpa-metrics">
        <div className="sdpa-metric">
          <div className="sdpa-metric-label">Desvio-padrão dos logits</div>
          <div
            className={`sdpa-metric-value ${!scaled && data.dk >= 64 ? 'sdpa-metric-value--warn' : 'sdpa-metric-value--accent'}`}
          >
            {formatPt(data.logitStd, 2)}
          </div>
          <div className="sdpa-metric-sub">
            Teórico: {formatPt(data.theoreticalStd, 2)} ({scaled ? 'estável' : '∝ √dₖ'})
          </div>
        </div>

        <div className="sdpa-metric">
          <div className="sdpa-metric-label">Entropia média por linha</div>
          <div
            className={`sdpa-metric-value ${data.lastRowEntropy < 0.15 ? 'sdpa-metric-value--warn' : 'sdpa-metric-value--ok'}`}
          >
            {formatPt(data.meanEntropy, 3)} nats
          </div>
          <div className="sdpa-metric-sub">
            Última linha H₅: {formatPt(data.lastRowEntropy, 3)} / {formatPt(Math.log(SEQ_LEN), 2)}
          </div>
        </div>

        <div className="sdpa-metric">
          <div className="sdpa-metric-label">Norma máx. ‖J_softmax‖_F</div>
          <div
            className={`sdpa-metric-value ${data.isGradientCollapsed ? 'sdpa-metric-value--warn' : 'sdpa-metric-value--ok'}`}
          >
            {formatSmallMetric(data.maxJacobianNorm)}
          </div>
          <div className="sdpa-metric-sub">
            Última linha: {formatSmallMetric(data.lastRowJacobianNorm)}
          </div>
        </div>

        <div className="sdpa-metric">
          <div className="sdpa-metric-label">Pico na última linha (max A₅,ⱼ)</div>
          <div
            className={`sdpa-metric-value ${data.lastRowMaxProb > 0.98 ? 'sdpa-metric-value--warn' : ''}`}
          >
            {formatPt(data.lastRowMaxProb * 100, 1)}%
          </div>
          <div className="sdpa-metric-sub">
            {data.lastRowMaxProb > 0.98 ? 'Saturação one-hot' : 'Massa distribuída'}
          </div>
        </div>
      </div>

      <div className="sdpa-panels">
        {/* Painel 1: Mapa de calor 5x5 */}
        <div className="sdpa-panel">
          <div className="sdpa-panel-head">
            <span className="sdpa-panel-title">Matriz de atenção A (5 × 5)</span>
            <span className="sdpa-panel-sub">
              {causal ? 'Triangular inferior (causal)' : 'Bidirecional (completa)'}
            </span>
          </div>

          <svg
            className="sdpa-svg"
            viewBox={`0 0 ${hmW} ${hmH}`}
            role="img"
            aria-label={`Mapa de calor 5 por 5 da matriz de atenção com d_k igual a ${data.dk}, escalonamento ${scaled ? 'ativado' : 'desativado'} e máscara causal ${causal ? 'ativada' : 'desativada'}`}
          >
            <defs>
              <pattern
                id={`${uid}-mask-hatch`}
                width="6"
                height="6"
                patternUnits="userSpaceOnUse"
                patternTransform="rotate(45)"
              >
                <rect width="6" height="6" fill="var(--surface)" />
                <line
                  x1="0"
                  y1="0"
                  x2="0"
                  y2="6"
                  stroke="var(--line)"
                  strokeWidth="2"
                />
              </pattern>
            </defs>

            <text
              x={hmLeft + (SEQ_LEN * (cellW + cellGap)) / 2}
              y={15}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="700"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Chaves (kⱼ)
            </text>

            {/* Cabeçalhos das colunas */}
            {TOKENS.map((tok, j) => {
              const x = hmLeft + j * (cellW + cellGap) + cellW / 2;
              return (
                <text
                  key={`col-${j}`}
                  x={x}
                  y={hmTop - 10}
                  textAnchor="middle"
                  fontSize="10.5"
                  fontWeight="600"
                  fill="var(--ink)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {tok}
                </text>
              );
            })}

            {/* Linhas e células */}
            {TOKENS.map((tok, i) => {
              const y = hmTop + i * (cellH + cellGap);
              return (
                <g key={`row-${i}`}>
                  <text
                    x={hmLeft - 8}
                    y={y + cellH / 2 + 4}
                    textAnchor="end"
                    fontSize="10.5"
                    fontWeight="600"
                    fill="var(--ink)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tok}
                  </text>

                  {TOKENS.map((_, j) => {
                    const x = hmLeft + j * (cellW + cellGap);
                    const isMasked = causal && j > i;
                    const p = data.attn[i][j];

                    if (isMasked) {
                      return (
                        <g key={`c-${i}-${j}`}>
                          <rect
                            x={x}
                            y={y}
                            width={cellW}
                            height={cellH}
                            rx="4"
                            fill={`url(#${uid}-mask-hatch)`}
                            stroke="var(--line)"
                            strokeWidth="1"
                          />
                          <text
                            x={x + cellW / 2}
                            y={y + cellH / 2 + 4}
                            textAnchor="middle"
                            fontSize="10.5"
                            fill="var(--muted)"
                            fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                          >
                            −∞
                          </text>
                        </g>
                      );
                    }

                    const textFill =
                      p >= 0.46 ? 'var(--accent-ink, var(--paper))' : 'var(--ink)';
                    return (
                      <g key={`c-${i}-${j}`}>
                        <rect
                          x={x}
                          y={y}
                          width={cellW}
                          height={cellH}
                          rx="4"
                          fill="var(--paper)"
                          stroke="var(--line)"
                          strokeWidth="1"
                        />
                        <rect
                          x={x}
                          y={y}
                          width={cellW}
                          height={cellH}
                          rx="4"
                          fill="var(--accent)"
                          fillOpacity={Math.min(0.95, 0.05 + p * 0.9)}
                        />
                        <text
                          x={x + cellW / 2}
                          y={y + cellH / 2 + 4}
                          textAnchor="middle"
                          fontSize="11"
                          fontWeight="700"
                          fill={textFill}
                          fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                        >
                          {formatPt(p, 2)}
                        </text>
                      </g>
                    );
                  })}
                </g>
              );
            })}

            <text
              x={hmLeft}
              y={hmH - 10}
              fontSize="10"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Linhas = consultas (qᵢ); cada linha soma 1,00.
            </text>
          </svg>
        </div>

        {/* Painel 2: Logits e Probabilidades da última linha ("próximo") */}
        <div className="sdpa-panel">
          <div className="sdpa-panel-head">
            <span className="sdpa-panel-title">Última consulta (“próximo”): logits → softmax</span>
            <span className="sdpa-panel-sub">
              {scaled ? 'L₅,ⱼ = (q₅ᵀkⱼ)/√dₖ' : 'L₅,ⱼ = q₅ᵀkⱼ (sem escala)'}
            </span>
          </div>

          <svg
            className="sdpa-svg"
            viewBox={`0 0 ${chartW} ${chartH}`}
            role="img"
            aria-label={`Distribuição de logits e probabilidades pós-softmax da última linha para os cinco tokens com entropia ${formatPt(data.lastRowEntropy, 2)} nats`}
          >
            {/* Subgráfico superior: Logits com linha zero */}
            <text
              x={14}
              y={20}
              fontSize="10.5"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              ① Logits L₅,ⱼ (faixa ±{formatPt(maxAbsLogit, 1)})
            </text>

            {/* Eixo zero para os logits */}
            {(() => {
              const topY = 34;
              const rowStep = 23;
              const zeroX = 186;
              const halfBarW = 104;
              return (
                <g>
                  <line
                    x1={zeroX}
                    y1={topY - 4}
                    x2={zeroX}
                    y2={topY + SEQ_LEN * rowStep - 4}
                    stroke="var(--border-strong)"
                    strokeWidth="1.2"
                  />
                  {TOKENS.map((tok, j) => {
                    const y = topY + j * rowStep;
                    const val = lastLogits[j];
                    const frac = Math.min(1, Math.abs(val) / maxAbsLogit);
                    const w = Math.max(2, frac * halfBarW);
                    const barX = val >= 0 ? zeroX : zeroX - w;
                    const isExtreme = Math.abs(val) > 6;
                    return (
                      <g key={`lg-${j}`}>
                        <text
                          x={68}
                          y={y + 12}
                          textAnchor="end"
                          fontSize="10.5"
                          fill="var(--ink)"
                          fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                        >
                          {tok}
                        </text>
                        <rect
                          x={barX}
                          y={y + 2}
                          width={w}
                          height={13}
                          rx="2.5"
                          fill={
                            isExtreme
                              ? 'var(--warn)'
                              : val >= 0
                                ? 'var(--chart-1, #006ba4)'
                                : 'var(--chart-2, #b85000)'
                          }
                        />
                        <text
                          x={chartW - 10}
                          y={y + 12}
                          textAnchor="end"
                          fontSize="10"
                          fontWeight="600"
                          fill={isExtreme ? 'var(--warn)' : 'var(--muted)'}
                          fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                        >
                          {val >= 0 ? '+' : ''}
                          {formatPt(val, 2)}
                        </text>
                      </g>
                    );
                  })}
                </g>
              );
            })()}

            {/* Divisor */}
            <line
              x1={14}
              y1={154}
              x2={chartW - 14}
              y2={154}
              stroke="var(--line)"
              strokeWidth="1"
            />

            {/* Subgráfico inferior: Probabilidades pós-softmax */}
            <text
              x={14}
              y={173}
              fontSize="10.5"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              ② Probabilidades pós-softmax A₅,ⱼ (H₅ = {formatPt(data.lastRowEntropy, 2)} nats)
            </text>

            {(() => {
              const pTop = 186;
              const pStep = 19;
              const barLeft = 78;
              const barMaxW = 200;
              return TOKENS.map((tok, j) => {
                const y = pTop + j * pStep;
                const p = lastAttn[j];
                const w = Math.max(2, p * barMaxW);
                const isDominant = p > 0.95;
                return (
                  <g key={`pr-${j}`}>
                    <text
                      x={68}
                      y={y + 11}
                      textAnchor="end"
                      fontSize="10.5"
                      fill="var(--ink)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      {tok}
                    </text>
                    <rect
                      x={barLeft}
                      y={y + 1}
                      width={barMaxW}
                      height={12}
                      rx="3"
                      fill="var(--surface)"
                      stroke="var(--line)"
                      strokeWidth="0.8"
                    />
                    <rect
                      x={barLeft}
                      y={y + 1}
                      width={w}
                      height={12}
                      rx="3"
                      fill={isDominant ? 'var(--warn)' : 'var(--accent)'}
                    />
                    <text
                      x={chartW - 10}
                      y={y + 11}
                      textAnchor="end"
                      fontSize="10"
                      fontWeight="700"
                      fill={isDominant ? 'var(--warn)' : 'var(--ink)'}
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      {formatPt(p * 100, 1)}%
                    </text>
                  </g>
                );
              });
            })()}
          </svg>
        </div>
      </div>
    </div>
  );
}

export const sdpaScaleLabWidget: WidgetDefinition<SdpaScaleProps> = {
  id: 'sdpa-scale-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Atenção por produto interno escalonado (SDPA) e colapso da softmax',
  propsSchema: sdpaScalePropsSchema,
  defaultProps: SDPA_SCALE_DEFAULT_PROPS,
  Component: SdpaScaleLabComponent,
};

export default sdpaScaleLabWidget;
