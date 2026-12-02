import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const decodingSamplingPropsSchema = z
  .object({
    temperature: z.number().min(0.1).max(2.5).default(1.0),
    topK: z.number().int().min(1).max(10).default(10),
    topP: z.number().min(0.1).max(1.0).default(0.9),
    minP: z.number().min(0.0).max(0.5).default(0.0),
  })
  .strict();

export type DecodingSamplingProps = z.infer<typeof decodingSamplingPropsSchema>;

export const DECODING_SAMPLING_DEFAULT_PROPS: DecodingSamplingProps = {
  temperature: 1.0,
  topK: 10,
  topP: 0.9,
  minP: 0.0,
};

export interface CandidateToken {
  token: string;
  logit: number;
  category: 'core' | 'plausible' | 'tail';
}

export const CANDIDATE_TOKENS: readonly CandidateToken[] = [
  { token: 'atenção', logit: 4.2, category: 'core' },
  { token: 'autoatenção', logit: 3.7, category: 'core' },
  { token: 'consulta', logit: 2.6, category: 'plausible' },
  { token: 'ponderação', logit: 2.25, category: 'plausible' },
  { token: 'alinhamento', logit: 1.95, category: 'plausible' },
  { token: 'projeção', logit: 1.55, category: 'plausible' },
  { token: 'memória', logit: 1.3, category: 'plausible' },
  { token: 'convolução', logit: 1.0, category: 'tail' },
  { token: 'filtragem', logit: 0.65, category: 'tail' },
  { token: 'abacaxi', logit: -0.2, category: 'tail' },
];

interface DecodingPreset {
  id: string;
  label: string;
  values: DecodingSamplingProps;
}

const PRESETS: readonly DecodingPreset[] = [
  {
    id: 'greedy',
    label: 'Guloso',
    values: { temperature: 0.1, topK: 1, topP: 1.0, minP: 0.0 },
  },
  {
    id: 'nucleus',
    label: 'Núcleo equilibrado',
    values: { temperature: 0.8, topK: 10, topP: 0.9, minP: 0.0 },
  },
  {
    id: 'creative',
    label: 'Criativo',
    values: { temperature: 1.4, topK: 10, topP: 0.95, minP: 0.0 },
  },
  {
    id: 'minp',
    label: 'Min-P',
    values: { temperature: 1.2, topK: 10, topP: 1.0, minP: 0.1 },
  },
];

export type CutReason = 'top-k' | 'top-p' | 'min-p';

export interface TokenDistributionRow {
  rank: number;
  token: string;
  logit: number;
  scaledLogit: number;
  preProb: number;
  cumPreProb: number;
  postProb: number;
  active: boolean;
  cutReasons: CutReason[];
  category: CandidateToken['category'];
}

export interface DecodingComputation {
  temperature: number;
  topK: number;
  topP: number;
  minP: number;
  pMax: number;
  minPThreshold: number;
  rows: TokenDistributionRow[];
  activeCount: number;
  retainedMass: number;
  prunedMass: number;
  entropyPreNats: number;
  entropyPreBits: number;
  pplPre: number;
  entropyPostNats: number;
  entropyPostBits: number;
  pplPost: number;
  tailLeakProb: number;
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function computeEntropyNats(probs: number[]): number {
  let h = 0;
  for (let i = 0; i < probs.length; i += 1) {
    if (probs[i] > 1e-15) {
      h -= probs[i] * Math.log(probs[i]);
    }
  }
  return h;
}

export function computeDecodingDistribution(
  temperature: number,
  topK: number,
  topP: number,
  minP: number,
): DecodingComputation {
  const safeTemp = Math.max(0.1, Math.min(2.5, temperature));
  const safeTopK = Math.max(1, Math.min(CANDIDATE_TOKENS.length, Math.round(topK)));
  const safeTopP = Math.max(0.1, Math.min(1.0, topP));
  const safeMinP = Math.max(0.0, Math.min(0.5, minP));

  // 1. Softmax com temperatura tau sobre logits brutos
  const scaled = CANDIDATE_TOKENS.map((c) => c.logit / safeTemp);
  const maxScaled = Math.max(...scaled);
  const exps = scaled.map((s) => Math.exp(s - maxScaled));
  const sumExps = exps.reduce((acc, v) => acc + v, 0);
  const preProbs = exps.map((e) => e / sumExps);

  // CANDIDATE_TOKENS já está ordenado em ordem estritamente decrescente de logit,
  // o que preserva a ordenação decrescente de p_tau para todo tau > 0.
  const pMax = preProbs[0];
  const minPThreshold = safeMinP * pMax;

  // 2. Aplicação simultânea dos filtros top-k, top-p (nucleus) e min-p
  let cumBefore = 0;
  const activeFlags: boolean[] = [];
  const reasonsPerRow: CutReason[][] = [];
  const cumPreProbs: number[] = [];

  for (let i = 0; i < CANDIDATE_TOKENS.length; i += 1) {
    const p = preProbs[i];
    const cumAfter = cumBefore + p;
    cumPreProbs.push(cumAfter);

    const reasons: CutReason[] = [];
    if (i > 0) {
      if (i + 1 > safeTopK) reasons.push('top-k');
      if (cumBefore >= safeTopP - 1e-12) reasons.push('top-p');
      if (safeMinP > 0 && p < minPThreshold - 1e-12) reasons.push('min-p');
    }

    const isActive = i === 0 || reasons.length === 0;
    activeFlags.push(isActive);
    reasonsPerRow.push(reasons);
    cumBefore = cumAfter;
  }

  // 3. Renormalização sobre o conjunto núcleo ativo S
  let retainedMass = 0;
  for (let i = 0; i < preProbs.length; i += 1) {
    if (activeFlags[i]) {
      retainedMass += preProbs[i];
    }
  }

  const postProbs = preProbs.map((p, i) =>
    activeFlags[i] && retainedMass > 0 ? p / retainedMass : 0,
  );

  const rows: TokenDistributionRow[] = CANDIDATE_TOKENS.map((c, i) => ({
    rank: i + 1,
    token: c.token,
    logit: c.logit,
    scaledLogit: scaled[i],
    preProb: preProbs[i],
    cumPreProb: cumPreProbs[i],
    postProb: postProbs[i],
    active: activeFlags[i],
    cutReasons: reasonsPerRow[i],
    category: c.category,
  }));

  const activeCount = rows.filter((r) => r.active).length;
  const entropyPreNats = computeEntropyNats(preProbs);
  const entropyPreBits = entropyPreNats / Math.LN2;
  const pplPre = Math.exp(entropyPreNats);

  const entropyPostNats = computeEntropyNats(postProbs);
  const entropyPostBits = entropyPostNats / Math.LN2;
  const pplPost = Math.exp(entropyPostNats);

  const tailLeakProb = rows
    .filter((r) => r.category === 'tail')
    .reduce((acc, r) => acc + r.postProb, 0);

  return {
    temperature: safeTemp,
    topK: safeTopK,
    topP: safeTopP,
    minP: safeMinP,
    pMax,
    minPThreshold,
    rows,
    activeCount,
    retainedMass,
    prunedMass: Math.max(0, 1 - retainedMass),
    entropyPreNats,
    entropyPreBits,
    pplPre,
    entropyPostNats,
    entropyPostBits,
    pplPost,
    tailLeakProb,
  };
}

function DecodingSamplingLabComponent(props: DecodingSamplingProps) {
  const uid = useId();
  const [temperature, setTemperature] = useState<number>(props.temperature);
  const [topK, setTopK] = useState<number>(props.topK);
  const [topP, setTopP] = useState<number>(props.topP);
  const [minP, setMinP] = useState<number>(props.minP);
  const [sampledToken, setSampledToken] = useState<string | null>(null);
  const [sampleCount, setSampleCount] = useState<number>(0);

  useEffect(() => {
    setTemperature(props.temperature);
    setTopK(props.topK);
    setTopP(props.topP);
    setMinP(props.minP);
    setSampledToken(null);
    setSampleCount(0);
  }, [props.temperature, props.topK, props.topP, props.minP]);

  const data = useMemo(
    () => computeDecodingDistribution(temperature, topK, topP, minP),
    [temperature, topK, topP, minP],
  );

  const applyPreset = (preset: DecodingPreset) => {
    setTemperature(preset.values.temperature);
    setTopK(preset.values.topK);
    setTopP(preset.values.topP);
    setMinP(preset.values.minP);
    setSampledToken(null);
  };

  const handleReset = () => {
    setTemperature(props.temperature);
    setTopK(props.topK);
    setTopP(props.topP);
    setMinP(props.minP);
    setSampledToken(null);
    setSampleCount(0);
  };

  const handleSampleOne = () => {
    const u = Math.random();
    let acc = 0;
    let chosen = data.rows[0].token;
    for (let i = 0; i < data.rows.length; i += 1) {
      acc += data.rows[i].postProb;
      if (u <= acc + 1e-12) {
        chosen = data.rows[i].token;
        break;
      }
    }
    setSampledToken(chosen);
    setSampleCount((c) => c + 1);
  };

  const isPresetActive = (p: DecodingPreset) =>
    Math.abs(data.temperature - p.values.temperature) < 0.02 &&
    data.topK === p.values.topK &&
    Math.abs(data.topP - p.values.topP) < 0.01 &&
    Math.abs(data.minP - p.values.minP) < 0.005;

  // Geometria do gráfico SVG principal (10 barras pareadas pré vs. pós-truncamento)
  const svgW = 700;
  const svgH = 408;
  const leftCol = 152;
  const barAreaW = 368;
  const rightCol = leftCol + barAreaW + 12;
  const topY = 48;
  const rowStep = 33;

  // Escala horizontal dinâmica (sempre >= 0.5 para legibilidade estável, sobe até 1.0 se pico alto)
  const maxBarProb = Math.max(
    0.5,
    ...data.rows.map((r) => Math.max(r.preProb, r.postProb)),
  );
  const scaleMax = maxBarProb > 0.72 ? 1.0 : maxBarProb > 0.48 ? 0.8 : 0.6;
  const mapProbW = (p: number) => Math.max(0, Math.min(1, p / scaleMax)) * barAreaW;

  // Linha divisória horizontal logo após o último token ativo (se houver truncamento)
  const lastActiveIdx = data.activeCount - 1;
  const showCutDivider = data.activeCount < data.rows.length;
  const dividerY = topY + (lastActiveIdx + 1) * rowStep - 5;

  const statusTone: 'ok' | 'warn' =
    data.tailLeakProb > 0.08 ? 'warn' : 'ok';

  return (
    <div
      className="dsl-root"
      role="region"
      aria-label="Laboratório interativo de decodificação e amostragem autorregressiva com temperatura, top-k, top-p e min-p"
    >
      <style>{`
        .dsl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .dsl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .dsl-presets {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.36rem;
        }
        .dsl-group-label {
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .dsl-btn {
          min-height: 44px;
          padding: 0.34rem 0.76rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.8rem;
          font-weight: 600;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .dsl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .dsl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .dsl-btn--primary {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--accent);
        }
        .dsl-btn--primary:hover {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .dsl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .dsl-btn:focus-visible,
        .dsl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .dsl-prompt-box {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.6rem;
          margin-top: 0.7rem;
          padding: 0.62rem 0.82rem;
          border-radius: 9px;
          background: var(--surface);
          border: 1px solid var(--line);
        }
        .dsl-prompt-text {
          font-family: var(--font-serif, 'Source Serif 4', Georgia, serif);
          font-size: 0.96rem;
          line-height: 1.45;
          color: var(--ink);
        }
        .dsl-blank {
          display: inline-block;
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.88rem;
          font-weight: 700;
          padding: 0.08rem 0.55rem;
          margin-left: 0.25rem;
          border-radius: 6px;
          border: 1.5px dashed var(--accent);
          background: var(--accent-soft);
          color: var(--accent);
        }
        .dsl-sliders {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.7rem 0.9rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .dsl-slider-box {
          min-width: 0;
          display: flex;
          flex-direction: column;
          gap: 0.2rem;
        }
        .dsl-slider-top {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.25rem;
        }
        .dsl-slider-label {
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--ink);
        }
        .dsl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 700;
          padding: 0.08rem 0.44rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          white-space: nowrap;
        }
        .dsl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 26px;
          display: block;
        }
        .dsl-slider-hint {
          font-size: 0.68rem;
          color: var(--muted);
          display: flex;
          justify-content: space-between;
        }
        .dsl-banner {
          margin-top: 0.65rem;
          padding: 0.5rem 0.78rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.42;
          border-left: 3.5px solid var(--ok);
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ink);
        }
        .dsl-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .dsl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .dsl-metric {
          padding: 0 0.72rem;
          min-width: 0;
        }
        .dsl-metric:first-child {
          padding-left: 0;
        }
        .dsl-metric:last-child {
          padding-right: 0;
        }
        .dsl-metric + .dsl-metric {
          border-left: 1px solid var(--line);
        }
        .dsl-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .dsl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .dsl-metric-value--ok {
          color: var(--ok);
        }
        .dsl-metric-value--warn {
          color: var(--warn);
        }
        .dsl-metric-value--accent {
          color: var(--accent);
        }
        .dsl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .dsl-chart-panel {
          margin-top: 0.8rem;
          padding: 0.72rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
        }
        .dsl-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
          margin-bottom: 0.45rem;
        }
        .dsl-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .dsl-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .dsl-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .dsl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.55rem 1rem;
          font-size: 0.73rem;
          color: var(--muted);
          padding-top: 0.45rem;
        }
        .dsl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .dsl-swatch {
          width: 13px;
          height: 9px;
          border-radius: 2px;
          display: inline-block;
        }
        @media (max-width: 780px) {
          .dsl-sliders {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .dsl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .dsl-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
        }
        @media (max-width: 480px) {
          .dsl-sliders {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      {/* Cabeçalho: presets rápidos + reset */}
      <div className="dsl-header">
        <div className="dsl-presets" role="group" aria-label="Perfis rápidos de decodificação e amostragem">
          <span className="dsl-group-label">Presets:</span>
          {PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="dsl-btn"
              data-active={isPresetActive(preset)}
              aria-label={`Aplicar preset ${preset.label}`}
              onClick={() => applyPreset(preset)}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="dsl-btn dsl-btn--reset"
          aria-label="Resetar controles de temperatura, top-k, top-p e min-p"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      {/* Prompt contextual + botão de sorteio ao vivo */}
      <div className="dsl-prompt-box">
        <div className="dsl-prompt-text">
          “A arquitetura <em>Transformer</em> substituiu a recorrência pelo mecanismo de
          <span className="dsl-blank" aria-live="polite">
            {sampledToken ?? '___'}
          </span>
          ”
        </div>
        <button
          type="button"
          className="dsl-btn dsl-btn--primary"
          aria-label="Sortear um token aleatório a partir da distribuição pós-truncamento renormalizada"
          onClick={handleSampleOne}
        >
          Amostrar token{sampleCount > 0 ? ` (#${sampleCount})` : ''}
        </button>
      </div>

      {/* Quatro sliders: temperatura, top-k, top-p, min-p */}
      <div className="dsl-sliders">
        <div className="dsl-slider-box">
          <div className="dsl-slider-top">
            <label className="dsl-slider-label" htmlFor={`${uid}-temp`}>
              Temperatura (τ)
            </label>
            <span className="dsl-pill">τ = {formatPt(data.temperature, 2)}</span>
          </div>
          <input
            id={`${uid}-temp`}
            className="dsl-range"
            type="range"
            min={0.1}
            max={2.5}
            step={0.05}
            value={data.temperature}
            aria-label="Temperatura de amostragem tau entre 0,1 e 2,5"
            onChange={(e) => setTemperature(Number(e.target.value))}
          />
          <div className="dsl-slider-hint">
            <span>0,10 (pico)</span>
            <span>2,50 (plano)</span>
          </div>
        </div>

        <div className="dsl-slider-box">
          <div className="dsl-slider-top">
            <label className="dsl-slider-label" htmlFor={`${uid}-topk`}>
              Top-k
            </label>
            <span className="dsl-pill">k = {data.topK}</span>
          </div>
          <input
            id={`${uid}-topk`}
            className="dsl-range"
            type="range"
            min={1}
            max={10}
            step={1}
            value={data.topK}
            aria-label="Corte top-k entre 1 e 10 tokens"
            onChange={(e) => setTopK(Number(e.target.value))}
          />
          <div className="dsl-slider-hint">
            <span>1 (guloso)</span>
            <span>10 (todos)</span>
          </div>
        </div>

        <div className="dsl-slider-box">
          <div className="dsl-slider-top">
            <label className="dsl-slider-label" htmlFor={`${uid}-topp`}>
              Top-p (nucleus)
            </label>
            <span className="dsl-pill">p = {formatPt(data.topP, 2)}</span>
          </div>
          <input
            id={`${uid}-topp`}
            className="dsl-range"
            type="range"
            min={0.1}
            max={1.0}
            step={0.02}
            value={data.topP}
            aria-label="Massa acumulada do núcleo top-p entre 0,10 e 1,00"
            onChange={(e) => setTopP(Number(e.target.value))}
          />
          <div className="dsl-slider-hint">
            <span>0,10</span>
            <span>1,00 (sem corte)</span>
          </div>
        </div>

        <div className="dsl-slider-box">
          <div className="dsl-slider-top">
            <label className="dsl-slider-label" htmlFor={`${uid}-minp`}>
              Min-p
            </label>
            <span className="dsl-pill">min-p = {formatPt(data.minP, 2)}</span>
          </div>
          <input
            id={`${uid}-minp`}
            className="dsl-range"
            type="range"
            min={0.0}
            max={0.5}
            step={0.02}
            value={data.minP}
            aria-label="Fração mínima relativa ao pico min-p entre 0,00 e 0,50"
            onChange={(e) => setMinP(Number(e.target.value))}
          />
          <div className="dsl-slider-hint">
            <span>0,00 (off)</span>
            <span>0,50 × p_máx</span>
          </div>
        </div>
      </div>

      {/* Diagnóstico ao vivo */}
      <div
        className={`dsl-banner${statusTone === 'warn' ? ' dsl-banner--warn' : ''}`}
        aria-live="polite"
      >
        {data.activeCount === 1 ? (
          <>
            <strong>Decodificação determinística (núcleo unitário):</strong> apenas “{data.rows[0].token}” sobrevive após os filtros (entropia pós-corte = 0,00 nats, perplexidade efetiva = 1,00).
          </>
        ) : statusTone === 'warn' ? (
          <>
            <strong>Vazamento de cauda detectado:</strong> com τ = {formatPt(data.temperature, 2)}, tokens incoerentes da cauda (como “convolução”, “filtragem” e “abacaxi”) acumulam{' '}
            <strong>{formatPt(data.tailLeakProb * 100, 1)}%</strong> da massa pós-truncamento. Reduza <em>top-p</em> ou ative <em>min-p</em> para podá-los.
          </>
        ) : (
          <>
            <strong>Núcleo calibrado ({data.activeCount} de 10 tokens ativos):</strong> os filtros retêm{' '}
            {formatPt(data.retainedMass * 100, 1)}% da massa de p_τ e renormalizam as probabilidades, mantendo apenas {formatPt(data.tailLeakProb * 100, 1)}% na cauda distante.
          </>
        )}
      </div>

      {/* 4 métricas quantitativas */}
      <div className="dsl-metrics">
        <div className="dsl-metric">
          <div className="dsl-metric-label">Tokens ativos no núcleo |S|</div>
          <div className="dsl-metric-value dsl-metric-value--accent">
            {data.activeCount} / {CANDIDATE_TOKENS.length}
          </div>
          <div className="dsl-metric-sub">
            Massa retida Z_S: {formatPt(data.retainedMass * 100, 1)}%
          </div>
        </div>

        <div className="dsl-metric">
          <div className="dsl-metric-label">Entropia pré-corte H(p_τ)</div>
          <div className="dsl-metric-value">
            {formatPt(data.entropyPreNats, 3)} nats
          </div>
          <div className="dsl-metric-sub">
            {formatPt(data.entropyPreBits, 3)} bits (monótona em τ)
          </div>
        </div>

        <div className="dsl-metric">
          <div className="dsl-metric-label">Entropia pós-corte H(p̃)</div>
          <div
            className={`dsl-metric-value ${
              statusTone === 'warn' ? 'dsl-metric-value--warn' : 'dsl-metric-value--ok'
            }`}
          >
            {formatPt(data.entropyPostNats, 3)} nats
          </div>
          <div className="dsl-metric-sub">
            {formatPt(data.entropyPostBits, 3)} bits após renormalizar
          </div>
        </div>

        <div className="dsl-metric">
          <div className="dsl-metric-label">Perplexidade efetiva exp(H)</div>
          <div className="dsl-metric-value">
            {formatPt(data.pplPost, 2)}
          </div>
          <div className="dsl-metric-sub">
            Pré-corte exp(H(p_τ)): {formatPt(data.pplPre, 2)}
          </div>
        </div>
      </div>

      {/* Gráfico SVG comparando distribuição pré-truncamento vs. pós-truncamento */}
      <div className="dsl-chart-panel">
        <div className="dsl-panel-head">
          <span className="dsl-panel-title">
            Distribuição pré-truncamento p_τ(v) vs. pós-truncamento renormalizada p̃(v)
          </span>
          <span className="dsl-panel-sub">
            {data.minP > 0
              ? `limiar min-p = ${formatPt(data.minPThreshold * 100, 1)}%`
              : `soma acumulada até top-p = ${formatPt(data.topP * 100, 0)}%`}
          </span>
        </div>

        <svg
          className="dsl-svg"
          viewBox={`0 0 ${svgW} ${svgH}`}
          role="img"
          aria-label={`Gráfico de barras de 10 tokens candidatos em português com temperatura ${formatPt(data.temperature, 2)}, top-k igual a ${data.topK}, top-p igual a ${formatPt(data.topP, 2)} e min-p igual a ${formatPt(data.minP, 2)}. Permanecem ${data.activeCount} tokens ativos no núcleo com entropia pós-truncamento ${formatPt(data.entropyPostNats, 2)} nats e perplexidade efetiva ${formatPt(data.pplPost, 2)}.`}
        >
          <defs>
            <pattern
              id={`${uid}-cut-hatch`}
              width="6"
              height="6"
              patternUnits="userSpaceOnUse"
              patternTransform="rotate(45)"
            >
              <rect width="6" height="6" fill="var(--surface)" />
              <line x1="0" y1="0" x2="0" y2="6" stroke="var(--border-strong)" strokeWidth="1.6" strokeOpacity="0.5" />
            </pattern>
          </defs>

          {/* Cabeçalhos de coluna */}
          <text
            x={leftCol - 10}
            y={22}
            textAnchor="end"
            fontSize="10"
            fontWeight="700"
            fill="var(--muted)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Token (logit zᵢ)
          </text>
          <text
            x={leftCol}
            y={22}
            fontSize="10"
            fontWeight="700"
            fill="var(--muted)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Probabilidade: pré-corte p_τ (topo) · pós-corte p̃ (base)
          </text>
          <text
            x={svgW - 12}
            y={22}
            textAnchor="end"
            fontSize="10"
            fontWeight="700"
            fill="var(--muted)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            p̃ / Σp_τ
          </text>

          {/* Grades verticais de probabilidade */}
          {[0, 0.25, 0.5, 0.75, 1.0].map((frac) => {
            const pTick = frac * scaleMax;
            const x = leftCol + frac * barAreaW;
            return (
              <g key={`xt-${frac}`}>
                <line
                  x1={x}
                  y1={topY - 12}
                  x2={x}
                  y2={topY + CANDIDATE_TOKENS.length * rowStep - 4}
                  stroke={frac === 0 ? 'var(--border-strong)' : 'var(--line)'}
                  strokeWidth={frac === 0 ? 1.2 : 0.85}
                  strokeDasharray={frac === 0 ? undefined : '2 3'}
                />
                <text
                  x={x}
                  y={svgH - 14}
                  textAnchor="middle"
                  fontSize="9.5"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {formatPt(pTick * 100, 0)}%
                </text>
              </g>
            );
          })}

          {/* Linha vertical do limiar min-p quando ativo */}
          {data.minP > 0 && data.minPThreshold <= scaleMax && (
            (() => {
              const xMinP = leftCol + mapProbW(data.minPThreshold);
              return (
                <g>
                  <line
                    x1={xMinP}
                    y1={topY - 14}
                    x2={xMinP}
                    y2={topY + CANDIDATE_TOKENS.length * rowStep - 4}
                    stroke="var(--chart-4, #9c3a70)"
                    strokeWidth="1.6"
                    strokeDasharray="4 3"
                  />
                  <rect
                    x={Math.min(leftCol + barAreaW - 96, xMinP + 4)}
                    y={topY - 16}
                    width={92}
                    height={15}
                    rx="3.5"
                    fill="var(--paper)"
                    stroke="var(--chart-4, #9c3a70)"
                    strokeWidth="0.9"
                  />
                  <text
                    x={Math.min(leftCol + barAreaW - 50, xMinP + 50)}
                    y={topY - 5.5}
                    textAnchor="middle"
                    fontSize="8.8"
                    fontWeight="700"
                    fill="var(--chart-4, #9c3a70)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    min-p {formatPt(data.minPThreshold * 100, 1)}%
                  </text>
                </g>
              );
            })()
          )}

          {/* Barras dos 10 tokens */}
          {data.rows.map((row, idx) => {
            const y = topY + idx * rowStep;
            const wPre = Math.max(2, mapProbW(row.preProb));
            const wPost = row.active ? Math.max(2, mapProbW(row.postProb)) : 0;
            const isSampled = sampledToken === row.token;
            const isTailActive = row.active && row.category === 'tail';

            const postFill = isTailActive
              ? 'var(--warn)'
              : 'var(--chart-3, #007556)';

            return (
              <g key={row.token}>
                {/* Destaque sutil se acabou de ser amostrado */}
                {isSampled && (
                  <rect
                    x={8}
                    y={y - 3}
                    width={svgW - 16}
                    height={rowStep - 4}
                    rx="5"
                    fill="var(--accent-soft)"
                    fillOpacity="0.6"
                  />
                )}

                {/* Rótulo do token + logit bruto */}
                <text
                  x={leftCol - 44}
                  y={y + 14}
                  textAnchor="end"
                  fontSize="11"
                  fontWeight={row.active ? '700' : '500'}
                  fill={row.active ? (isTailActive ? 'var(--warn)' : 'var(--ink)') : 'var(--muted)'}
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {row.token}
                </text>
                <text
                  x={leftCol - 10}
                  y={y + 14}
                  textAnchor="end"
                  fontSize="9.2"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  ({row.logit >= 0 ? '+' : ''}{formatPt(row.logit, 1)})
                </text>

                {/* Barra superior: probabilidade pré-truncamento p_tau */}
                {row.active ? (
                  <rect
                    x={leftCol}
                    y={y + 1}
                    width={wPre}
                    height={9}
                    rx="2.5"
                    fill="var(--chart-1, #006ba4)"
                    fillOpacity="0.65"
                  />
                ) : (
                  <rect
                    x={leftCol}
                    y={y + 1}
                    width={wPre}
                    height={19}
                    rx="3"
                    fill={`url(#${uid}-cut-hatch)`}
                    stroke="var(--border-strong)"
                    strokeWidth="0.9"
                    strokeOpacity="0.7"
                  />
                )}

                {/* Barra inferior: probabilidade pós-truncamento renormalizada p̃ (somente tokens ativos) */}
                {row.active && (
                  <rect
                    x={leftCol}
                    y={y + 11.5}
                    width={wPost}
                    height={10.5}
                    rx="2.5"
                    fill={postFill}
                    fillOpacity="0.92"
                  />
                )}

                {/* Etiqueta de motivo de corte nos tokens excluídos */}
                {!row.active && (
                  <text
                    x={leftCol + wPre + 8}
                    y={y + 14}
                    fontSize="9.2"
                    fontWeight="600"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    cortado ({row.cutReasons.join(' + ')})
                  </text>
                )}

                {/* Coluna numérica à direita: p̃% e massa acumulada Σp_τ */}
                <text
                  x={rightCol + 62}
                  y={y + 14}
                  textAnchor="end"
                  fontSize="10.2"
                  fontWeight={row.active ? '700' : '500'}
                  fill={row.active ? (isTailActive ? 'var(--warn)' : 'var(--ink)') : 'var(--muted)'}
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {row.active ? `${formatPt(row.postProb * 100, 1)}%` : '0,0%'}
                </text>
                <text
                  x={svgW - 12}
                  y={y + 14}
                  textAnchor="end"
                  fontSize="9.3"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  Σ{formatPt(row.cumPreProb * 100, 1)}%
                </text>
              </g>
            );
          })}

          {/* Linha horizontal separando núcleo ativo vs. cauda truncada */}
          {showCutDivider && (
            <g>
              <line
                x1={14}
                y1={dividerY}
                x2={svgW - 14}
                y2={dividerY}
                stroke="var(--warn)"
                strokeWidth="1.4"
                strokeDasharray="5 3"
              />
              <rect
                x={leftCol + barAreaW - 134}
                y={dividerY - 9}
                width={132}
                height={17}
                rx="4"
                fill="var(--paper)"
                stroke="var(--warn)"
                strokeWidth="0.9"
              />
              <text
                x={leftCol + barAreaW - 68}
                y={dividerY + 2.5}
                textAnchor="middle"
                fontSize="8.8"
                fontWeight="700"
                fill="var(--warn)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                ✂ Corte ({CANDIDATE_TOKENS.length - data.activeCount} podados)
              </text>
            </g>
          )}
        </svg>

        <div className="dsl-legend">
          <span className="dsl-legend-item">
            <span
              className="dsl-swatch"
              style={{ background: 'var(--chart-1, #006ba4)', opacity: 0.7 }}
            />
            Pré-truncamento p_τ(v)
          </span>
          <span className="dsl-legend-item">
            <span
              className="dsl-swatch"
              style={{ background: 'var(--chart-3, #007556)' }}
            />
            Pós-truncamento renormalizada p̃(v)
          </span>
          <span className="dsl-legend-item">
            <span
              className="dsl-swatch"
              style={{
                background: 'var(--surface)',
                border: '1px solid var(--border-strong)',
              }}
            />
            Hachurado = token excluído (p̃ = 0)
          </span>
        </div>
      </div>
    </div>
  );
}

export const decodingSamplingLabWidget: WidgetDefinition<DecodingSamplingProps> = {
  id: 'decoding-sampling-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Decodificação e amostragem: temperatura, top-k, top-p e min-p',
  propsSchema: decodingSamplingPropsSchema,
  defaultProps: DECODING_SAMPLING_DEFAULT_PROPS,
  Component: DecodingSamplingLabComponent,
};

export default decodingSamplingLabWidget;
