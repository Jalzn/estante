import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const bpeTokenizerPropsSchema = z
  .object({
    corpusPreset: z
      .enum(['pt_subpalavras', 'codigo', 'morfologia'])
      .default('pt_subpalavras'),
    maxMerges: z.number().int().min(1).max(20).default(12),
  })
  .strict();

export type BpeTokenizerProps = z.infer<typeof bpeTokenizerPropsSchema>;
export type CorpusPresetKey = BpeTokenizerProps['corpusPreset'];

export const BPE_TOKENIZER_DEFAULT_PROPS: BpeTokenizerProps = {
  corpusPreset: 'pt_subpalavras',
  maxMerges: 12,
};

interface CorpusPresetDef {
  id: CorpusPresetKey;
  label: string;
  shortDesc: string;
  text: string;
}

const CORPUS_PRESETS: Record<CorpusPresetKey, CorpusPresetDef> = {
  pt_subpalavras: {
    id: 'pt_subpalavras',
    label: 'Português (subpalavras)',
    shortDesc: 'Raízes e sufixos frequentes de aprendizado de máquina',
    text: 'modelo modelagem modelar modelos treinamento treinar treinado dados modelado treinamento modelo dados',
  },
  codigo: {
    id: 'codigo',
    label: 'Código Python',
    shortDesc: 'Palavras-chave e identificadores recorrentes',
    text: 'def norm_vec(vec): return vec / norm(vec) def norm_mat(mat): return mat / norm(mat)',
  },
  morfologia: {
    id: 'morfologia',
    label: 'Morfologia derivacional',
    shortDesc: 'Prefixos re-/des-, radical program- e sufixos',
    text: 'reprogramar programacao programar desprogramar reprogramacao programador reprogramador desprogramado',
  },
};

export interface PairFrequency {
  left: string;
  right: string;
  merged: string;
  count: number;
}

export interface AppliedMerge {
  step: number;
  left: string;
  right: string;
  merged: string;
  pairCount: number;
  deltaTokens: number;
}

export interface BpeStepSnapshot {
  step: number;
  words: string[][];
  totalTokens: number;
  initialTokens: number;
  vocabSize: number;
  initialVocabSize: number;
  compressionRatio: number;
  tokensPerChar: number;
  topPairs: PairFrequency[];
  nextMerge: PairFrequency | null;
  appliedMerge: AppliedMerge | null;
  mergesSoFar: AppliedMerge[];
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function preTokenizeText(text: string): string[][] {
  const rawWords = text.trim().split(/\s+/).filter(Boolean);
  return rawWords.map((word, idx) => {
    const chars = Array.from(word);
    if (idx > 0) {
      return ['▁', ...chars];
    }
    return chars;
  });
}

function countAdjacentPairs(words: string[][]): PairFrequency[] {
  const counts = new Map<string, PairFrequency>();
  for (const tokens of words) {
    for (let i = 0; i < tokens.length - 1; i += 1) {
      const left = tokens[i];
      const right = tokens[i + 1];
      const key = `${left}\u0000${right}`;
      const existing = counts.get(key);
      if (existing) {
        existing.count += 1;
      } else {
        counts.set(key, {
          left,
          right,
          merged: `${left}${right}`,
          count: 1,
        });
      }
    }
  }
  return Array.from(counts.values()).sort((a, b) => {
    if (b.count !== a.count) return b.count - a.count;
    if (a.left !== b.left) return a.left.localeCompare(b.left);
    return a.right.localeCompare(b.right);
  });
}

function applyPairMerge(
  words: string[][],
  left: string,
  right: string,
): { nextWords: string[][]; replacements: number } {
  const merged = `${left}${right}`;
  let replacements = 0;
  const nextWords = words.map((tokens) => {
    const out: string[] = [];
    let i = 0;
    while (i < tokens.length) {
      if (i < tokens.length - 1 && tokens[i] === left && tokens[i + 1] === right) {
        out.push(merged);
        replacements += 1;
        i += 2;
      } else {
        out.push(tokens[i]);
        i += 1;
      }
    }
    return out;
  });
  return { nextWords, replacements };
}

export function computeBpeTrace(text: string, maxMerges: number): BpeStepSnapshot[] {
  let words = preTokenizeText(text);
  const initialTokens = words.reduce((acc, w) => acc + w.length, 0);
  const baseVocab = new Set<string>();
  for (const w of words) {
    for (const ch of w) {
      baseVocab.add(ch);
    }
  }
  const initialVocabSize = baseVocab.size;

  const snapshots: BpeStepSnapshot[] = [];
  const mergesSoFar: AppliedMerge[] = [];

  for (let step = 0; step <= maxMerges; step += 1) {
    const pairs = countAdjacentPairs(words);
    const totalTokens = words.reduce((acc, w) => acc + w.length, 0);
    const winner = pairs.length > 0 && pairs[0].count >= 2 ? pairs[0] : null;
    const vocabSize = initialVocabSize + mergesSoFar.length;

    snapshots.push({
      step,
      words: words.map((w) => [...w]),
      totalTokens,
      initialTokens,
      vocabSize,
      initialVocabSize,
      compressionRatio: totalTokens > 0 ? initialTokens / totalTokens : 1,
      tokensPerChar: initialTokens > 0 ? totalTokens / initialTokens : 1,
      topPairs: pairs.slice(0, 6),
      nextMerge: step < maxMerges ? winner : null,
      appliedMerge: mergesSoFar.length > 0 ? mergesSoFar[mergesSoFar.length - 1] : null,
      mergesSoFar: [...mergesSoFar],
    });

    if (step === maxMerges || !winner) {
      break;
    }

    const { nextWords, replacements } = applyPairMerge(words, winner.left, winner.right);
    if (replacements === 0) {
      break;
    }

    mergesSoFar.push({
      step: step + 1,
      left: winner.left,
      right: winner.right,
      merged: winner.merged,
      pairCount: winner.count,
      deltaTokens: replacements,
    });
    words = nextWords;
  }

  return snapshots;
}

const TOKEN_PALETTE_CLASSES = [
  'bpe-tok--c1',
  'bpe-tok--c2',
  'bpe-tok--c3',
  'bpe-tok--c4',
  'bpe-tok--c5',
] as const;

function tokenColorClass(token: string, index: number): string {
  let hash = 0;
  for (let i = 0; i < token.length; i += 1) {
    hash = (hash * 31 + token.charCodeAt(i)) >>> 0;
  }
  return TOKEN_PALETTE_CLASSES[(hash + index) % TOKEN_PALETTE_CLASSES.length];
}

function BpeTokenizerLabComponent(props: BpeTokenizerProps) {
  const uid = useId();
  const [preset, setPreset] = useState<CorpusPresetKey>(props.corpusPreset);
  const [stepIndex, setStepIndex] = useState<number>(0);

  useEffect(() => {
    setPreset(props.corpusPreset);
    setStepIndex(0);
  }, [props.corpusPreset, props.maxMerges]);

  const presetDef = CORPUS_PRESETS[preset];
  const trace = useMemo(
    () => computeBpeTrace(presetDef.text, props.maxMerges),
    [presetDef.text, props.maxMerges],
  );

  const maxStep = Math.max(0, trace.length - 1);
  const safeStep = Math.min(stepIndex, maxStep);
  const current = trace[safeStep];

  const handleSelectPreset = (nextPreset: CorpusPresetKey) => {
    setPreset(nextPreset);
    setStepIndex(0);
  };

  const handleReset = () => {
    setPreset(props.corpusPreset);
    setStepIndex(0);
  };

  const reductionPct =
    current.initialTokens > 0
      ? ((current.initialTokens - current.totalTokens) / current.initialTokens) * 100
      : 0;

  const maxPairCount = current.topPairs.length > 0 ? current.topPairs[0].count : 1;

  return (
    <div
      className="bpe-root"
      role="region"
      aria-label="Laboratório interativo de tokenização Byte-Pair Encoding passo a passo"
    >
      <style>{`
        .bpe-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .bpe-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .bpe-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
        }
        .bpe-btn {
          min-height: 44px;
          padding: 0.35rem 0.78rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.81rem;
          font-weight: 500;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .bpe-btn:hover:not(:disabled) {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .bpe-btn:disabled {
          opacity: 0.45;
          cursor: not-allowed;
        }
        .bpe-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
          font-weight: 600;
        }
        .bpe-btn--primary {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
          font-weight: 600;
        }
        .bpe-btn--primary:hover:not(:disabled) {
          background: var(--accent);
          filter: brightness(1.06);
          color: var(--accent-ink, var(--paper));
        }
        .bpe-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .bpe-btn:focus-visible,
        .bpe-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .bpe-stepper {
          display: grid;
          grid-template-columns: auto minmax(0, 1fr) auto;
          align-items: center;
          gap: 0.65rem 0.9rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .bpe-step-nav {
          display: flex;
          gap: 0.4rem;
          flex-wrap: wrap;
        }
        .bpe-slider-box {
          min-width: 0;
        }
        .bpe-slider-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.5rem;
          margin-bottom: 0.2rem;
        }
        .bpe-slider-label {
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--ink);
        }
        .bpe-step-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.78rem;
          font-weight: 700;
          padding: 0.1rem 0.48rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          white-space: nowrap;
        }
        .bpe-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .bpe-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .bpe-metric {
          padding: 0 0.75rem;
          min-width: 0;
        }
        .bpe-metric:first-child {
          padding-left: 0;
        }
        .bpe-metric:last-child {
          padding-right: 0;
        }
        .bpe-metric + .bpe-metric {
          border-left: 1px solid var(--line);
        }
        .bpe-metric-label {
          font-size: 0.73rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .bpe-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 1rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .bpe-metric-value--accent {
          color: var(--accent);
        }
        .bpe-metric-value--ok {
          color: var(--ok);
        }
        .bpe-metric-sub {
          font-size: 0.71rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .bpe-stream-section {
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .bpe-section-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.4rem 0.9rem;
          margin-bottom: 0.5rem;
        }
        .bpe-section-title {
          font-size: 0.84rem;
          font-weight: 700;
          color: var(--ink);
        }
        .bpe-section-note {
          font-size: 0.74rem;
          color: var(--muted);
        }
        .bpe-stream-box {
          padding: 0.7rem 0.8rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.65rem;
          align-items: center;
        }
        .bpe-word-group {
          display: inline-flex;
          flex-wrap: wrap;
          gap: 3px;
          align-items: center;
          padding: 0.12rem 0.22rem;
          border-radius: 6px;
          background: color-mix(in srgb, var(--paper) 62%, transparent);
        }
        .bpe-tok {
          display: inline-flex;
          align-items: center;
          padding: 0.14rem 0.36rem;
          border-radius: 5px;
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.8rem;
          font-weight: 600;
          line-height: 1.3;
          color: var(--ink);
          border: 1px solid var(--border-strong);
          background: var(--paper);
          transition: transform 140ms ease, border-color 140ms ease;
        }
        .bpe-tok--c1 {
          background: color-mix(in srgb, var(--chart-1, #006ba4) 14%, var(--paper));
          border-color: color-mix(in srgb, var(--chart-1, #006ba4) 48%, var(--line));
        }
        .bpe-tok--c2 {
          background: color-mix(in srgb, var(--chart-2, #b85000) 14%, var(--paper));
          border-color: color-mix(in srgb, var(--chart-2, #b85000) 48%, var(--line));
        }
        .bpe-tok--c3 {
          background: color-mix(in srgb, var(--chart-3, #007556) 14%, var(--paper));
          border-color: color-mix(in srgb, var(--chart-3, #007556) 48%, var(--line));
        }
        .bpe-tok--c4 {
          background: color-mix(in srgb, var(--chart-4, #9c3a70) 14%, var(--paper));
          border-color: color-mix(in srgb, var(--chart-4, #9c3a70) 48%, var(--line));
        }
        .bpe-tok--c5 {
          background: color-mix(in srgb, var(--chart-5, #7d6200) 15%, var(--paper));
          border-color: color-mix(in srgb, var(--chart-5, #7d6200) 48%, var(--line));
        }
        .bpe-tok--fresh {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
          box-shadow: 0 0 0 1px var(--accent);
        }
        .bpe-tok--next {
          border-style: dashed;
          border-width: 1.5px;
          border-color: var(--chart-2, #b85000);
        }
        .bpe-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 1rem;
          margin-top: 0.5rem;
          font-size: 0.74rem;
          color: var(--muted);
        }
        .bpe-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .bpe-swatch {
          width: 14px;
          height: 11px;
          border-radius: 3px;
          display: inline-block;
        }
        .bpe-swatch--fresh {
          background: var(--accent);
          border: 1px solid var(--accent);
        }
        .bpe-swatch--next {
          background: transparent;
          border: 1.5px dashed var(--chart-2, #b85000);
        }
        .bpe-cols {
          display: grid;
          grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .bpe-card {
          padding: 0.7rem 0.8rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .bpe-table-wrap {
          width: 100%;
          overflow-x: auto;
        }
        .bpe-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 0.79rem;
        }
        .bpe-table th {
          text-align: left;
          font-size: 0.72rem;
          font-weight: 600;
          color: var(--muted);
          padding: 0.25rem 0.35rem 0.4rem;
          border-bottom: 1px solid var(--line);
        }
        .bpe-table td {
          padding: 0.38rem 0.35rem;
          border-bottom: 1px solid var(--line);
          vertical-align: middle;
        }
        .bpe-table tr:last-child td {
          border-bottom: none;
        }
        .bpe-row--winner {
          background: var(--accent-soft);
        }
        .bpe-code {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.78rem;
          font-weight: 600;
          padding: 0.06rem 0.3rem;
          border-radius: 4px;
          background: var(--paper);
          border: 1px solid var(--line);
          color: var(--ink);
        }
        .bpe-bar-cell {
          width: 34%;
        }
        .bpe-bar-track {
          width: 100%;
          height: 8px;
          border-radius: 999px;
          background: var(--paper);
          border: 1px solid var(--line);
          overflow: hidden;
        }
        .bpe-bar-fill {
          height: 100%;
          background: var(--chart-1, #006ba4);
          border-radius: 999px;
        }
        .bpe-bar-fill--winner {
          background: var(--accent);
        }
        .bpe-badge {
          display: inline-block;
          font-size: 0.68rem;
          font-weight: 700;
          padding: 0.06rem 0.38rem;
          border-radius: 999px;
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          margin-left: 0.35rem;
          vertical-align: middle;
        }
        .bpe-merges-list {
          list-style: none;
          margin: 0;
          padding: 0;
          display: flex;
          flex-direction: column;
          gap: 0.35rem;
          max-height: 235px;
          overflow-y: auto;
        }
        .bpe-merge-item {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding: 0.34rem 0.5rem;
          border-radius: 6px;
          background: var(--paper);
          border: 1px solid var(--line);
          font-size: 0.78rem;
        }
        .bpe-merge-item--latest {
          border-color: var(--accent);
          background: var(--accent-soft);
        }
        .bpe-merge-left {
          display: inline-flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 0.3rem;
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
        }
        .bpe-merge-idx {
          color: var(--muted);
          font-size: 0.72rem;
          min-width: 1.65rem;
        }
        .bpe-merge-delta {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 700;
          color: var(--ok);
          white-space: nowrap;
        }
        .bpe-empty {
          margin: 0.35rem 0 0;
          font-size: 0.8rem;
          color: var(--muted);
          line-height: 1.45;
        }
        @media (max-width: 720px) {
          .bpe-stepper {
            grid-template-columns: 1fr;
          }
          .bpe-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .bpe-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .bpe-cols {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      <div className="bpe-header">
        <div className="bpe-presets" role="group" aria-label="Escolha o corpus de exemplo">
          {(Object.keys(CORPUS_PRESETS) as CorpusPresetKey[]).map((key) => {
            const item = CORPUS_PRESETS[key];
            return (
              <button
                key={key}
                type="button"
                className="bpe-btn"
                data-active={preset === key}
                aria-label={`Selecionar corpus ${item.label}`}
                onClick={() => handleSelectPreset(key)}
              >
                {item.label}
              </button>
            );
          })}
        </div>
        <button
          type="button"
          className="bpe-btn bpe-btn--reset"
          aria-label="Resetar laboratório BPE para o estado inicial"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      <div className="bpe-stepper">
        <div className="bpe-step-nav">
          <button
            type="button"
            className="bpe-btn"
            disabled={safeStep <= 0}
            aria-label="Voltar para a fusão anterior"
            onClick={() => setStepIndex((s) => Math.max(0, s - 1))}
          >
            ← Anterior
          </button>
          <button
            type="button"
            className="bpe-btn bpe-btn--primary"
            disabled={safeStep >= maxStep}
            aria-label="Executar a próxima fusão BPE"
            onClick={() => setStepIndex((s) => Math.min(maxStep, s + 1))}
          >
            Próxima fusão →
          </button>
        </div>

        <div className="bpe-slider-box">
          <div className="bpe-slider-top">
            <label className="bpe-slider-label" htmlFor={`${uid}-step`}>
              Passos de fusão BPE ({presetDef.shortDesc})
            </label>
            <span className="bpe-step-pill">
              Fusão {safeStep} / {maxStep}
            </span>
          </div>
          <input
            id={`${uid}-step`}
            className="bpe-range"
            type="range"
            min={0}
            max={maxStep}
            step={1}
            value={safeStep}
            aria-label="Número de fusões BPE executadas"
            onChange={(e) => setStepIndex(Number(e.target.value))}
          />
        </div>

        <button
          type="button"
          className="bpe-btn"
          disabled={safeStep >= maxStep}
          aria-label="Ir diretamente para a última fusão"
          onClick={() => setStepIndex(maxStep)}
        >
          Ir ao fim ({maxStep})
        </button>
      </div>

      <div className="bpe-metrics" aria-live="polite">
        <div className="bpe-metric">
          <div className="bpe-metric-label">Comprimento atual (T)</div>
          <div className="bpe-metric-value bpe-metric-value--accent">
            {current.totalTokens} tokens
          </div>
          <div className="bpe-metric-sub">
            Inicial: {current.initialTokens} ({reductionPct > 0 ? `−${formatPt(reductionPct, 1)}%` : '0,0%'})
          </div>
        </div>

        <div className="bpe-metric">
          <div className="bpe-metric-label">Vocabulário |𝒱|</div>
          <div className="bpe-metric-value">{current.vocabSize} símbolos</div>
          <div className="bpe-metric-sub">
            {current.initialVocabSize} base + {current.mergesSoFar.length} fusões
          </div>
        </div>

        <div className="bpe-metric">
          <div className="bpe-metric-label">Taxa de compressão</div>
          <div className="bpe-metric-value bpe-metric-value--ok">
            {formatPt(current.compressionRatio, 2)}×
          </div>
          <div className="bpe-metric-sub">T₀ / Tₖ (maior = mais compacto)</div>
        </div>

        <div className="bpe-metric">
          <div className="bpe-metric-label">Tokens por caractere</div>
          <div className="bpe-metric-value">{formatPt(current.tokensPerChar, 2)}</div>
          <div className="bpe-metric-sub">
            {current.appliedMerge
              ? `Última: “${current.appliedMerge.merged}” (−${current.appliedMerge.deltaTokens})`
              : 'Estado inicial (caracteres + ▁)'}
          </div>
        </div>
      </div>

      <div className="bpe-stream-section">
        <div className="bpe-section-head">
          <span className="bpe-section-title">Sequência tokenizada ao vivo</span>
          <span className="bpe-section-note">
            ▁ marca início de palavra após espaço (fronteira de pré-tokenização)
          </span>
        </div>

        <div className="bpe-stream-box" aria-label="Tokens resultantes do corpus no passo atual">
          {current.words.map((wordTokens, wIdx) => {
            const nextLeft = current.nextMerge?.left;
            const nextRight = current.nextMerge?.right;
            const freshToken = current.appliedMerge?.merged;

            const nextIndices = new Set<number>();
            if (nextLeft !== undefined && nextRight !== undefined) {
              let k = 0;
              while (k < wordTokens.length - 1) {
                if (wordTokens[k] === nextLeft && wordTokens[k + 1] === nextRight) {
                  nextIndices.add(k);
                  nextIndices.add(k + 1);
                  k += 2;
                } else {
                  k += 1;
                }
              }
            }

            return (
              <span className="bpe-word-group" key={`w-${wIdx}`}>
                {wordTokens.map((tok, tIdx) => {
                  const isFresh = freshToken !== undefined && tok === freshToken;
                  const isNext = !isFresh && nextIndices.has(tIdx);
                  const cls = [
                    'bpe-tok',
                    isFresh ? 'bpe-tok--fresh' : tokenColorClass(tok, tIdx),
                    isNext ? 'bpe-tok--next' : '',
                  ]
                    .filter(Boolean)
                    .join(' ');
                  return (
                    <span className={cls} key={`t-${wIdx}-${tIdx}`}>
                      {tok}
                    </span>
                  );
                })}
              </span>
            );
          })}
        </div>

        <div className="bpe-legend">
          <span className="bpe-legend-item">
            <span className="bpe-swatch bpe-swatch--fresh" aria-hidden="true" />
            <span>
              {current.appliedMerge
                ? `Recém-fundido: “${current.appliedMerge.merged}”`
                : 'Recém-fundido (avance 1 passo)'}
            </span>
          </span>
          <span className="bpe-legend-item">
            <span className="bpe-swatch bpe-swatch--next" aria-hidden="true" />
            <span>
              {current.nextMerge
                ? `Próximo par vencedor: (“${current.nextMerge.left}”, “${current.nextMerge.right}”) × ${current.nextMerge.count}`
                : 'Limite de fusões atingido'}
            </span>
          </span>
        </div>
      </div>

      <div className="bpe-cols">
        <div className="bpe-card">
          <div className="bpe-section-head">
            <span className="bpe-section-title">Pares adjacentes mais frequentes</span>
            <span className="bpe-section-note">Top 6 no passo {safeStep}</span>
          </div>
          {current.topPairs.length === 0 ? (
            <p className="bpe-empty">Não há mais pares adjacentes disponíveis para fusão.</p>
          ) : (
            <div className="bpe-table-wrap">
              <table className="bpe-table">
                <thead>
                  <tr>
                    <th>Par (a, b)</th>
                    <th>Fusão</th>
                    <th>Freq.</th>
                    <th className="bpe-bar-cell">Barra</th>
                  </tr>
                </thead>
                <tbody>
                  {current.topPairs.map((pair, idx) => {
                    const isWinner = idx === 0 && current.nextMerge !== null;
                    const widthPct = Math.max(8, (pair.count / maxPairCount) * 100);
                    return (
                      <tr
                        key={`${pair.left}-${pair.right}`}
                        className={isWinner ? 'bpe-row--winner' : undefined}
                      >
                        <td>
                          <span className="bpe-code">{pair.left}</span> +{' '}
                          <span className="bpe-code">{pair.right}</span>
                          {isWinner && <span className="bpe-badge">Próxima</span>}
                        </td>
                        <td>
                          <span className="bpe-code">{pair.merged}</span>
                        </td>
                        <td>
                          <strong>{pair.count}</strong>
                        </td>
                        <td className="bpe-bar-cell">
                          <div className="bpe-bar-track" aria-hidden="true">
                            <div
                              className={`bpe-bar-fill${isWinner ? ' bpe-bar-fill--winner' : ''}`}
                              style={{ width: `${widthPct}%` }}
                            />
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="bpe-card">
          <div className="bpe-section-head">
            <span className="bpe-section-title">Regras de fusão aprendidas</span>
            <span className="bpe-section-note">Ordem determinística</span>
          </div>
          {current.mergesSoFar.length === 0 ? (
            <p className="bpe-empty">
              Nenhuma fusão executada ainda. Clique em <strong>Próxima fusão →</strong> para fundir o
              par mais frequente e observar a redução exata no comprimento <em>T</em>.
            </p>
          ) : (
            <ol className="bpe-merges-list" aria-label="Lista ordenada de fusões aprendidas">
              {[...current.mergesSoFar].reverse().map((m) => {
                const isLatest = m.step === current.step;
                return (
                  <li
                    key={m.step}
                    className={`bpe-merge-item${isLatest ? ' bpe-merge-item--latest' : ''}`}
                  >
                    <span className="bpe-merge-left">
                      <span className="bpe-merge-idx">#{m.step}</span>
                      <span className="bpe-code">{m.left}</span>
                      <span>+</span>
                      <span className="bpe-code">{m.right}</span>
                      <span>→</span>
                      <span className="bpe-code">{m.merged}</span>
                    </span>
                    <span className="bpe-merge-delta">−{m.deltaTokens} tok</span>
                  </li>
                );
              })}
            </ol>
          )}
        </div>
      </div>
    </div>
  );
}

export const bpeTokenizerLabWidget: WidgetDefinition<BpeTokenizerProps> = {
  id: 'bpe-tokenizer-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Byte-Pair Encoding (BPE) passo a passo',
  propsSchema: bpeTokenizerPropsSchema,
  defaultProps: BPE_TOKENIZER_DEFAULT_PROPS,
  Component: BpeTokenizerLabComponent,
};

export default bpeTokenizerLabWidget;
