import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const unigramViterbiPropsSchema = z
  .object({
    wordPreset: z
      .enum(['inconstitucional', 'desenvolvimento', 'reprogramacao'])
      .default('inconstitucional'),
    temperature: z.number().min(0.2).max(2.5).default(1.0),
  })
  .strict();

export type UnigramViterbiProps = z.infer<typeof unigramViterbiPropsSchema>;
export type WordPresetKey = UnigramViterbiProps['wordPreset'];

export const UNIGRAM_VITERBI_DEFAULT_PROPS: UnigramViterbiProps = {
  wordPreset: 'inconstitucional',
  temperature: 1.0,
};

interface WordPresetConfig {
  id: WordPresetKey;
  label: string;
  word: string;
  vocab: Record<string, number>;
}

const CHAR_FALLBACK_PROB = 0.0004;

const WORD_PRESETS: Record<WordPresetKey, WordPresetConfig> = {
  inconstitucional: {
    id: 'inconstitucional',
    label: 'inconstitucional',
    word: 'inconstitucional',
    vocab: {
      in: 0.065,
      al: 0.06,
      con: 0.035,
      constitucion: 0.026,
      cional: 0.025,
      constitu: 0.022,
      constit: 0.014,
      ucional: 0.012,
      ucion: 0.009,
      stit: 0.006,
      inconstit: 0.004,
      constitucional: 0.00045,
      inconstitucional: 0.000012,
    },
  },
  desenvolvimento: {
    id: 'desenvolvimento',
    label: 'desenvolvimento',
    word: 'desenvolvimento',
    vocab: {
      des: 0.062,
      imento: 0.048,
      en: 0.045,
      mento: 0.038,
      envolv: 0.024,
      volv: 0.022,
      vimento: 0.014,
      envolvi: 0.01,
      desenvol: 0.0022,
      desenvolv: 0.001,
      desenvolvimento: 0.000018,
    },
  },
  reprogramacao: {
    id: 'reprogramacao',
    label: 'reprogramação',
    word: 'reprogramacao',
    vocab: {
      re: 0.07,
      acao: 0.055,
      pro: 0.048,
      cao: 0.036,
      program: 0.032,
      gram: 0.024,
      programa: 0.02,
      repro: 0.006,
      gramacao: 0.0045,
      reprogram: 0.0014,
      reprogramacao: 0.000025,
    },
  },
};

export interface LatticeEdge {
  start: number;
  end: number;
  token: string;
  prob: number;
  logProb: number;
}

export interface SegmentationCandidate {
  rank: number;
  edges: LatticeEdge[];
  tokens: string[];
  logProb: number;
  weightAlpha: number;
}

export interface UnigramViterbiResult {
  word: string;
  edges: LatticeEdge[];
  multiCharEdges: LatticeEdge[];
  viterbi: SegmentationCandidate;
  topK: SegmentationCandidate[];
  alpha: number;
  entropyNats: number;
  viterbiGapNats: number;
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

export function solveUnigramViterbi(
  word: string,
  baseVocab: Record<string, number>,
  temperature: number,
  topKCount = 4,
): UnigramViterbiResult {
  const n = word.length;
  const vocab: Record<string, number> = { ...baseVocab };
  for (let i = 0; i < n; i += 1) {
    const ch = word[i];
    if (vocab[ch] === undefined) {
      vocab[ch] = CHAR_FALLBACK_PROB;
    }
  }

  const edges: LatticeEdge[] = [];
  const edgesEndingAt: LatticeEdge[][] = Array.from({ length: n + 1 }, () => []);

  for (let start = 0; start < n; start += 1) {
    for (let end = start + 1; end <= n; end += 1) {
      const sub = word.slice(start, end);
      const p = vocab[sub];
      if (p !== undefined && p > 0) {
        const edge: LatticeEdge = {
          start,
          end,
          token: sub,
          prob: p,
          logProb: Math.log(p),
        };
        edges.push(edge);
        edgesEndingAt[end].push(edge);
      }
    }
  }

  // Programação dinâmica de Viterbi (1-best exato)
  const dp = new Array<number>(n + 1).fill(-Infinity);
  const backEdge = new Array<LatticeEdge | null>(n + 1).fill(null);
  dp[0] = 0;

  for (let end = 1; end <= n; end += 1) {
    for (const edge of edgesEndingAt[end]) {
      const score = dp[edge.start] + edge.logProb;
      if (score > dp[end]) {
        dp[end] = score;
        backEdge[end] = edge;
      }
    }
  }

  const viterbiEdges: LatticeEdge[] = [];
  let cursor = n;
  while (cursor > 0 && backEdge[cursor]) {
    const e = backEdge[cursor]!;
    viterbiEdges.push(e);
    cursor = e.start;
  }
  viterbiEdges.reverse();

  // Programação dinâmica K-Best exata para as top-4 segmentações concorrentes
  interface PartialPath {
    logProb: number;
    edges: LatticeEdge[];
  }
  const kBest: PartialPath[][] = Array.from({ length: n + 1 }, () => []);
  kBest[0] = [{ logProb: 0, edges: [] }];

  for (let end = 1; end <= n; end += 1) {
    const candidates: PartialPath[] = [];
    for (const edge of edgesEndingAt[end]) {
      for (const prev of kBest[edge.start]) {
        candidates.push({
          logProb: prev.logProb + edge.logProb,
          edges: [...prev.edges, edge],
        });
      }
    }
    candidates.sort((a, b) => b.logProb - a.logProb);
    kBest[end] = candidates.slice(0, topKCount);
  }

  const alpha = 1 / Math.max(0.05, temperature);
  const rawTop = kBest[n];
  const scaledLogs = rawTop.map((c) => alpha * c.logProb);
  const maxScaled = Math.max(...scaledLogs);
  const exps = scaledLogs.map((v) => Math.exp(v - maxScaled));
  const sumExp = exps.reduce((acc, v) => acc + v, 0) || 1;

  const topK: SegmentationCandidate[] = rawTop.map((cand, idx) => ({
    rank: idx + 1,
    edges: cand.edges,
    tokens: cand.edges.map((e) => e.token),
    logProb: cand.logProb,
    weightAlpha: exps[idx] / sumExp,
  }));

  let entropyNats = 0;
  for (const cand of topK) {
    if (cand.weightAlpha > 1e-12) {
      entropyNats -= cand.weightAlpha * Math.log(cand.weightAlpha);
    }
  }

  const viterbi: SegmentationCandidate =
    topK[0] ?? {
      rank: 1,
      edges: viterbiEdges,
      tokens: viterbiEdges.map((e) => e.token),
      logProb: dp[n],
      weightAlpha: 1,
    };

  const viterbiGapNats = topK.length >= 2 ? topK[0].logProb - topK[1].logProb : 0;

  return {
    word,
    edges,
    multiCharEdges: edges.filter((e) => e.end - e.start >= 2),
    viterbi,
    topK,
    alpha,
    entropyNats,
    viterbiGapNats,
  };
}

function UnigramViterbiLabComponent(props: UnigramViterbiProps) {
  const uid = useId();
  const [wordPreset, setWordPreset] = useState<WordPresetKey>(props.wordPreset);
  const [temperature, setTemperature] = useState<number>(props.temperature);
  const [selectedRank, setSelectedRank] = useState<number>(1);

  useEffect(() => {
    setWordPreset(props.wordPreset);
    setTemperature(props.temperature);
    setSelectedRank(1);
  }, [props.wordPreset, props.temperature]);

  const presetCfg = WORD_PRESETS[wordPreset];
  const result = useMemo(
    () => solveUnigramViterbi(presetCfg.word, presetCfg.vocab, temperature, 4),
    [presetCfg, temperature],
  );

  const inspected =
    result.topK.find((c) => c.rank === selectedRank) ?? result.viterbi;
  const isViterbiSelected = inspected.rank === 1;

  const handleSelectWord = (key: WordPresetKey) => {
    setWordPreset(key);
    setSelectedRank(1);
  };

  const handleReset = () => {
    setWordPreset(props.wordPreset);
    setTemperature(props.temperature);
    setSelectedRank(1);
  };

  // Geometria da treliça SVG
  const svgW = 680;
  const svgH = 262;
  const padX = 34;
  const baseY = 204;
  const n = result.word.length;
  const stepX = (svgW - padX * 2) / n;
  const nodeX = (idx: number) => padX + idx * stepX;

  const arcHeight = (span: number) => {
    const ratio = span / n;
    return 32 + Math.pow(ratio, 0.78) * 124;
  };

  const selectedEdgeKeys = new Set(
    inspected.edges.map((e) => `${e.start}-${e.end}`),
  );
  const viterbiEdgeKeys = new Set(
    result.viterbi.edges.map((e) => `${e.start}-${e.end}`),
  );

  // Calcula rótulos sem sobreposição vertical para os arcos da segmentação inspecionada
  const inspectedArcMeta = inspected.edges.map((edge, idx) => {
    const x1 = nodeX(edge.start);
    const x2 = nodeX(edge.end);
    const midX = (x1 + x2) / 2;
    const h = arcHeight(edge.end - edge.start);
    const ctrlY = baseY - h * 1.92;
    // Ponto médio da curva quadrática Bézier em t=0.5: 0.5*baseY + 0.5*ctrlY = baseY - h * 0.96
    const apexY = baseY - h * 0.96;
    return {
      edge,
      idx,
      x1,
      x2,
      midX,
      ctrlY,
      apexY,
      labelY: Math.max(24, apexY - 12),
    };
  });

  // Ajuste fino se dois rótulos horizontais próximos ficarem no mesmo nível vertical
  for (let i = 1; i < inspectedArcMeta.length; i += 1) {
    const prev = inspectedArcMeta[i - 1];
    const curr = inspectedArcMeta[i];
    if (
      Math.abs(curr.midX - prev.midX) < 105 &&
      Math.abs(curr.labelY - prev.labelY) < 28
    ) {
      curr.labelY = Math.max(22, prev.labelY - 30);
    }
  }

  return (
    <div
      className="uvl-root"
      role="region"
      aria-label="Laboratório interativo de segmentação Unigram LM, algoritmo de Viterbi e subword regularization"
    >
      <style>{`
        .uvl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .uvl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .uvl-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
        }
        .uvl-btn {
          min-height: 44px;
          padding: 0.35rem 0.78rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.8rem;
          font-weight: 500;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .uvl-btn--sans {
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
        }
        .uvl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .uvl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
          font-weight: 600;
        }
        .uvl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .uvl-btn:focus-visible,
        .uvl-range:focus-visible,
        .uvl-row-btn:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .uvl-temp-bar {
          display: grid;
          grid-template-columns: minmax(0, 1fr) auto;
          align-items: center;
          gap: 0.7rem 1rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .uvl-slider-box {
          min-width: 0;
        }
        .uvl-slider-top {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.2rem;
        }
        .uvl-slider-label {
          font-size: 0.81rem;
          font-weight: 600;
          color: var(--ink);
        }
        .uvl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.76rem;
          font-weight: 700;
          padding: 0.1rem 0.48rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          white-space: nowrap;
        }
        .uvl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .uvl-temp-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
        }
        .uvl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .uvl-metric {
          padding: 0 0.75rem;
          min-width: 0;
        }
        .uvl-metric:first-child {
          padding-left: 0;
        }
        .uvl-metric:last-child {
          padding-right: 0;
        }
        .uvl-metric + .uvl-metric {
          border-left: 1px solid var(--line);
        }
        .uvl-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .uvl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .uvl-metric-value--accent {
          color: var(--accent);
        }
        .uvl-metric-value--c2 {
          color: var(--chart-2, #b85000);
        }
        .uvl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .uvl-lattice-wrap {
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .uvl-section-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.4rem 0.9rem;
          margin-bottom: 0.5rem;
        }
        .uvl-section-title {
          font-size: 0.84rem;
          font-weight: 700;
          color: var(--ink);
        }
        .uvl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.9rem;
          font-size: 0.74rem;
          color: var(--muted);
        }
        .uvl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .uvl-line-swatch {
          width: 18px;
          height: 0;
          display: inline-block;
        }
        .uvl-line-swatch--opt {
          border-top: 2.8px solid var(--accent);
        }
        .uvl-line-swatch--alt {
          border-top: 2.8px solid var(--chart-2, #b85000);
        }
        .uvl-line-swatch--bg {
          border-top: 1.5px dashed var(--border-strong);
        }
        .uvl-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 10px;
        }
        .uvl-table-section {
          padding-top: 0.8rem;
        }
        .uvl-table-wrap {
          width: 100%;
          overflow-x: auto;
          border: 1px solid var(--line);
          border-radius: 10px;
          background: var(--surface);
        }
        .uvl-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 0.8rem;
        }
        .uvl-table th {
          text-align: left;
          font-size: 0.72rem;
          font-weight: 600;
          color: var(--muted);
          padding: 0.5rem 0.65rem;
          border-bottom: 1px solid var(--line);
          white-space: nowrap;
        }
        .uvl-table td {
          padding: 0.45rem 0.65rem;
          border-bottom: 1px solid var(--line);
          vertical-align: middle;
        }
        .uvl-table tr:last-child td {
          border-bottom: none;
        }
        .uvl-row--selected {
          background: var(--accent-soft);
        }
        .uvl-row-btn {
          min-height: 44px;
          padding: 0.28rem 0.55rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: var(--paper);
          color: var(--ink);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.76rem;
          font-weight: 700;
          cursor: pointer;
          white-space: nowrap;
        }
        .uvl-row-btn[aria-pressed="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .uvl-tokens-cell {
          display: flex;
          flex-wrap: wrap;
          gap: 0.25rem;
          align-items: center;
        }
        .uvl-tok-chip {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.77rem;
          font-weight: 600;
          padding: 0.1rem 0.36rem;
          border-radius: 4px;
          background: var(--paper);
          border: 1px solid var(--border-strong);
          color: var(--ink);
        }
        .uvl-tok-chip--opt {
          border-color: var(--accent);
        }
        .uvl-badge {
          display: inline-block;
          font-size: 0.68rem;
          font-weight: 700;
          padding: 0.08rem 0.42rem;
          border-radius: 999px;
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ok);
          margin-left: 0.35rem;
        }
        .uvl-mono {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          white-space: nowrap;
        }
        .uvl-prob-cell {
          min-width: 145px;
        }
        .uvl-prob-top {
          display: flex;
          justify-content: space-between;
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.77rem;
          font-weight: 700;
          margin-bottom: 0.2rem;
        }
        .uvl-prob-track {
          width: 100%;
          height: 8px;
          border-radius: 999px;
          background: var(--paper);
          border: 1px solid var(--line);
          overflow: hidden;
        }
        .uvl-prob-fill {
          height: 100%;
          border-radius: 999px;
          background: var(--chart-1, #006ba4);
          transition: width 160ms ease;
        }
        .uvl-prob-fill--opt {
          background: var(--accent);
        }
        @media (max-width: 720px) {
          .uvl-temp-bar {
            grid-template-columns: 1fr;
          }
          .uvl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .uvl-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
        }
      `}</style>

      <div className="uvl-header">
        <div className="uvl-presets" role="group" aria-label="Selecionar palavra em português">
          {(Object.keys(WORD_PRESETS) as WordPresetKey[]).map((key) => (
            <button
              key={key}
              type="button"
              className="uvl-btn"
              data-active={wordPreset === key}
              aria-label={`Analisar a palavra ${WORD_PRESETS[key].label}`}
              onClick={() => handleSelectWord(key)}
            >
              “{WORD_PRESETS[key].label}”
            </button>
          ))}
        </div>

        <button
          type="button"
          className="uvl-btn uvl-btn--sans uvl-btn--reset"
          aria-label="Resetar palavra e temperatura para o estado inicial"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      <div className="uvl-temp-bar">
        <div className="uvl-slider-box">
          <div className="uvl-slider-top">
            <label className="uvl-slider-label" htmlFor={`${uid}-temp`}>
              Temperatura da <em>subword regularization</em> (τ)
            </label>
            <span className="uvl-pill">
              τ = {formatPt(temperature, 2)} · α = 1/τ = {formatPt(result.alpha, 2)}
            </span>
          </div>
          <input
            id={`${uid}-temp`}
            className="uvl-range"
            type="range"
            min={0.2}
            max={2.5}
            step={0.05}
            value={Number(temperature.toFixed(2))}
            aria-label="Temperatura tau da subword regularization entre 0,20 e 2,50"
            onChange={(e) => setTemperature(Number(e.target.value))}
          />
        </div>

        <div className="uvl-temp-presets" role="group" aria-label="Valores rápidos de temperatura">
          {[
            { val: 0.25, label: 'τ = 0,25 (≈ Viterbi)' },
            { val: 1.0, label: 'τ = 1,00 (Posterior)' },
            { val: 2.0, label: 'τ = 2,00 (Disperso)' },
          ].map((preset) => (
            <button
              key={preset.val}
              type="button"
              className="uvl-btn uvl-btn--sans"
              data-active={Math.abs(temperature - preset.val) < 0.03}
              onClick={() => setTemperature(preset.val)}
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      <div className="uvl-metrics" aria-live="polite">
        <div className="uvl-metric">
          <div className="uvl-metric-label">Ótimo de Viterbi (log P)</div>
          <div className="uvl-metric-value uvl-metric-value--accent">
            {formatPt(result.viterbi.logProb, 3)} nats
          </div>
          <div className="uvl-metric-sub">
            {result.viterbi.tokens.length} subpalavras ({result.viterbi.tokens.join(' · ')})
          </div>
        </div>

        <div className="uvl-metric">
          <div className="uvl-metric-label">Peso P_α do #1 (Viterbi)</div>
          <div className="uvl-metric-value">
            {formatPt(result.viterbi.weightAlpha * 100, 1)}%
          </div>
          <div className="uvl-metric-sub">
            Margem sobre #2: +{formatPt(result.viterbiGapNats, 3)} nats
          </div>
        </div>

        <div className="uvl-metric">
          <div className="uvl-metric-label">Entropia H(P_α) (top-4)</div>
          <div className="uvl-metric-value uvl-metric-value--c2">
            {formatPt(result.entropyNats, 3)} nats
          </div>
          <div className="uvl-metric-sub">
            Máx. uniforme: {formatPt(Math.log(result.topK.length || 1), 3)} nats
          </div>
        </div>

        <div className="uvl-metric">
          <div className="uvl-metric-label">Arcos na treliça</div>
          <div className="uvl-metric-value">{result.edges.length} arcos</div>
          <div className="uvl-metric-sub">
            {result.multiCharEdges.length} subpalavras + {n} caracteres
          </div>
        </div>
      </div>

      <div className="uvl-lattice-wrap">
        <div className="uvl-section-head">
          <span className="uvl-section-title">
            Treliça de segmentação de “{result.word}” — exibindo #{inspected.rank}{' '}
            {isViterbiSelected ? '(caminho ótimo de Viterbi)' : '(segmentação concorrente)'}
          </span>
          <div className="uvl-legend">
            <span className="uvl-legend-item">
              <span
                className={`uvl-line-swatch ${isViterbiSelected ? 'uvl-line-swatch--opt' : 'uvl-line-swatch--alt'}`}
                aria-hidden="true"
              />
              <span>{isViterbiSelected ? 'Caminho ótimo de Viterbi' : `Candidata #${inspected.rank}`}</span>
            </span>
            <span className="uvl-legend-item">
              <span className="uvl-line-swatch uvl-line-swatch--bg" aria-hidden="true" />
              <span>Subpalavras candidatas do vocabulário</span>
            </span>
          </div>
        </div>

        <svg
          className="uvl-svg"
          viewBox={`0 0 ${svgW} ${svgH}`}
          role="img"
          aria-label={`Treliça de segmentação da palavra ${result.word} com ${n + 1} nós e caminho ${isViterbiSelected ? 'ótimo de Viterbi' : `número ${inspected.rank}`}: ${inspected.tokens.join(', ')}`}
        >
          <defs>
            <marker
              id={`${uid}-arr-opt`}
              viewBox="0 0 10 10"
              refX="8.5"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto"
            >
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--accent)" />
            </marker>
            <marker
              id={`${uid}-arr-alt`}
              viewBox="0 0 10 10"
              refX="8.5"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto"
            >
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--chart-2, #b85000)" />
            </marker>
          </defs>

          {/* Arcos candidatos de fundo (subpalavras com comprimento >= 2) */}
          {result.multiCharEdges.map((edge) => {
            const key = `${edge.start}-${edge.end}`;
            if (selectedEdgeKeys.has(key)) return null;
            const x1 = nodeX(edge.start);
            const x2 = nodeX(edge.end);
            const midX = (x1 + x2) / 2;
            const ctrlY = baseY - arcHeight(edge.end - edge.start) * 1.92;
            const isViterbiGhost = !isViterbiSelected && viterbiEdgeKeys.has(key);
            return (
              <path
                key={`bg-${key}`}
                d={`M ${x1.toFixed(1)} ${baseY} Q ${midX.toFixed(1)} ${ctrlY.toFixed(1)} ${x2.toFixed(1)} ${baseY}`}
                fill="none"
                stroke={isViterbiGhost ? 'var(--accent)' : 'var(--border-strong)'}
                strokeWidth={isViterbiGhost ? '1.8' : '1.15'}
                strokeDasharray={isViterbiGhost ? '5 3' : '3 4'}
                strokeOpacity={isViterbiGhost ? '0.6' : '0.38'}
              />
            );
          })}

          {/* Linha de base dos nós */}
          <line
            x1={nodeX(0)}
            y1={baseY}
            x2={nodeX(n)}
            y2={baseY}
            stroke="var(--border-strong)"
            strokeWidth="1.4"
          />

          {/* Arcos do caminho selecionado/inspecionado */}
          {inspectedArcMeta.map(({ edge, x1, x2, midX, ctrlY, labelY }) => {
            const strokeColor = isViterbiSelected
              ? 'var(--accent)'
              : 'var(--chart-2, #b85000)';
            const markerId = isViterbiSelected
              ? `url(#${uid}-arr-opt)`
              : `url(#${uid}-arr-alt)`;
            const labelText = `“${edge.token}” (${formatPt(edge.logProb, 2)})`;
            const pillW = Math.max(82, labelText.length * 6.5 + 14);
            const clampedMidX = Math.max(
              pillW / 2 + 6,
              Math.min(svgW - pillW / 2 - 6, midX),
            );
            return (
              <g key={`sel-${edge.start}-${edge.end}`}>
                <path
                  d={`M ${x1.toFixed(1)} ${baseY} Q ${midX.toFixed(1)} ${ctrlY.toFixed(1)} ${(x2 - 4).toFixed(1)} ${(baseY - 3).toFixed(1)}`}
                  fill="none"
                  stroke={strokeColor}
                  strokeWidth="2.8"
                  markerEnd={markerId}
                />
                <rect
                  x={clampedMidX - pillW / 2}
                  y={labelY - 12}
                  width={pillW}
                  height={22}
                  rx="6"
                  fill="var(--paper)"
                  stroke={strokeColor}
                  strokeWidth="1.35"
                />
                <text
                  x={clampedMidX}
                  y={labelY + 3}
                  textAnchor="middle"
                  fontSize="11"
                  fontWeight="700"
                  fill={strokeColor}
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {labelText}
                </text>
              </g>
            );
          })}

          {/* Nós 0..n e caracteres da palavra */}
          {Array.from({ length: n + 1 }, (_, i) => {
            const x = nodeX(i);
            const isBoundary = inspected.edges.some(
              (e) => e.start === i || e.end === i,
            );
            return (
              <g key={`node-${i}`}>
                <circle
                  cx={x}
                  cy={baseY}
                  r={isBoundary ? 5.2 : 3.4}
                  fill={
                    isBoundary
                      ? isViterbiSelected
                        ? 'var(--accent)'
                        : 'var(--chart-2, #b85000)'
                      : 'var(--paper)'
                  }
                  stroke={
                    isBoundary
                      ? isViterbiSelected
                        ? 'var(--accent)'
                        : 'var(--chart-2, #b85000)'
                      : 'var(--border-strong)'
                  }
                  strokeWidth="1.6"
                />
                <text
                  x={x}
                  y={baseY + 21}
                  textAnchor="middle"
                  fontSize="10"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {i}
                </text>
              </g>
            );
          })}

          {Array.from(result.word).map((ch, i) => {
            const cx = (nodeX(i) + nodeX(i + 1)) / 2;
            return (
              <text
                key={`ch-${i}`}
                x={cx}
                y={baseY + 42}
                textAnchor="middle"
                fontSize="14"
                fontWeight="700"
                fill="var(--ink)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                {ch}
              </text>
            );
          })}
        </svg>
      </div>

      <div className="uvl-table-section">
        <div className="uvl-section-head">
          <span className="uvl-section-title">
            Top-4 segmentações concorrentes e distribuição P_α(x) ∝ exp(α · log P(x))
          </span>
          <span className="uvl-legend">
            Clique em uma linha para destacar o caminho correspondente na treliça
          </span>
        </div>

        <div className="uvl-table-wrap">
          <table className="uvl-table">
            <thead>
              <tr>
                <th>Inspecionar</th>
                <th>Segmentação x</th>
                <th>Tokens</th>
                <th>log P(x)</th>
                <th>Peso P_α(x)</th>
              </tr>
            </thead>
            <tbody>
              {result.topK.map((cand) => {
                const isSelected = cand.rank === inspected.rank;
                const isOpt = cand.rank === 1;
                const pct = cand.weightAlpha * 100;
                return (
                  <tr
                    key={`cand-${cand.rank}`}
                    className={isSelected ? 'uvl-row--selected' : undefined}
                  >
                    <td>
                      <button
                        type="button"
                        className="uvl-row-btn"
                        aria-pressed={isSelected}
                        aria-label={`Destacar na treliça a segmentação número ${cand.rank}: ${cand.tokens.join(', ')}`}
                        onClick={() => setSelectedRank(cand.rank)}
                      >
                        #{cand.rank}
                      </button>
                    </td>
                    <td>
                      <div className="uvl-tokens-cell">
                        {cand.tokens.map((tok, tIdx) => (
                          <span
                            key={`${cand.rank}-${tIdx}`}
                            className={`uvl-tok-chip${isOpt ? ' uvl-tok-chip--opt' : ''}`}
                          >
                            {tok}
                          </span>
                        ))}
                        {isOpt && <span className="uvl-badge">Viterbi ótimo</span>}
                      </div>
                    </td>
                    <td className="uvl-mono">{cand.tokens.length}</td>
                    <td className="uvl-mono">{formatPt(cand.logProb, 3)}</td>
                    <td className="uvl-prob-cell">
                      <div className="uvl-prob-top">
                        <span>{formatPt(pct, 1)}%</span>
                        <span>({formatPt(cand.weightAlpha, 3)})</span>
                      </div>
                      <div className="uvl-prob-track" aria-hidden="true">
                        <div
                          className={`uvl-prob-fill${isOpt ? ' uvl-prob-fill--opt' : ''}`}
                          style={{ width: `${Math.max(2, pct)}%` }}
                        />
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

export const unigramViterbiLabWidget: WidgetDefinition<UnigramViterbiProps> = {
  id: 'unigram-viterbi-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Treliça Unigram LM, algoritmo de Viterbi e subword regularization',
  propsSchema: unigramViterbiPropsSchema,
  defaultProps: UNIGRAM_VITERBI_DEFAULT_PROPS,
  Component: UnigramViterbiLabComponent,
};

export default unigramViterbiLabWidget;
