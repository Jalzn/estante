import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const vlmTokenBudgetPropsSchema = z
  .object({
    numFrames: z.number().int().min(1).max(64).default(8),
    patchTokens: z.number().int().min(64).max(1024).default(729),
    mergeFactor: z.number().int().min(1).max(2).default(2),
    fastvKeepRatio: z.number().min(0.1).max(1.0).default(0.5),
  })
  .strict();

export type VlmTokenBudgetProps = z.infer<typeof vlmTokenBudgetPropsSchema>;

export const VLM_TOKEN_BUDGET_DEFAULT_PROPS: VlmTokenBudgetProps = {
  numFrames: 8,
  patchTokens: 729,
  mergeFactor: 2,
  fastvKeepRatio: 0.5,
};

// Constantes exatas do perfil-vlm-7b (SPEC.md §2, cap10 e cap22_verify.py)
export const VLM_7B_LAYERS = 32;
export const VLM_7B_FASTV_LAYER_K = 2;
export const VLM_7B_D_MODEL = 4096;
export const VLM_7B_H_Q = 32;
export const VLM_7B_H_KV = 8;
export const VLM_7B_D_K = 128;
export const VLM_7B_D_KV = VLM_7B_H_KV * VLM_7B_D_K; // 1024
export const VLM_7B_D_FF = 14336;
export const VLM_7B_TEXT_TOKENS = 64;
export const VLM_7B_BYTES_BF16 = 2;

// FLOPs lineares por token por camada: 4d^2 + 4d*d_kv + 6d*d_ff = 436 207 616
export const LIN_FLOPS_PER_TOK_LAYER =
  4 * VLM_7B_D_MODEL * VLM_7B_D_MODEL +
  4 * VLM_7B_D_MODEL * VLM_7B_D_KV +
  6 * VLM_7B_D_MODEL * VLM_7B_D_FF;

// KV cache em BF16 por token por camada: 2 * H_kv * d_k * 2 B = 4096 B = 4 KiB
export const KV_BYTES_PER_TOK_LAYER =
  2 * VLM_7B_H_KV * VLM_7B_D_K * VLM_7B_BYTES_BF16;

const PATCH_PRESETS: ReadonlyArray<{ value: number; grid: string }> = [
  { value: 256, grid: '16×16' },
  { value: 576, grid: '24×24' },
  { value: 729, grid: '27×27' },
  { value: 1024, grid: '32×32' },
];

interface BudgetPreset {
  id: string;
  label: string;
  numFrames: number;
  patchTokens: number;
  mergeFactor: 1 | 2;
  fastvKeepRatio: number;
}

const PRESETS: ReadonlyArray<BudgetPreset> = [
  { id: 'single', label: 'Imagem única', numFrames: 1, patchTokens: 729, mergeFactor: 2, fastvKeepRatio: 0.5 },
  { id: 'clip8', label: 'Clipe 8 quadros', numFrames: 8, patchTokens: 729, mergeFactor: 2, fastvKeepRatio: 0.5 },
  { id: 'video60', label: 'Vídeo 1 min (60 q)', numFrames: 60, patchTokens: 729, mergeFactor: 2, fastvKeepRatio: 0.5 },
];

export interface LayerFlopProfile {
  layer: number; // 1..32
  activeTokens: number;
  isPruned: boolean;
  linGflops: number;
  attnGflops: number;
  totalGflops: number;
}

export interface VlmTokenBudgetComputation {
  numFrames: number;
  patchTokens: number;
  mergeFactor: 1 | 2;
  fastvKeepRatio: number;
  fastvPruneRatio: number;
  tokensPerFrameMerged: number;
  usedSquarePadMerge: boolean;
  baseVisTokens: number;
  baseTotalTokens: number;
  preVisTokens: number;
  preTotalTokens: number;
  postVisTokens: number;
  postTotalTokens: number;
  avgEffectiveTokens: number;
  baseLayerLinGflops: number;
  baseLayerAttnGflops: number;
  baseLayerTotalGflops: number;
  mergeOnlyLayerTotalGflops: number;
  baseTotalTflops: number;
  mergeOnlyTotalTflops: number;
  optTotalTflops: number;
  optLinTflops: number;
  optAttnTflops: number;
  baseKvGib: number;
  mergeOnlyKvGib: number;
  optKvGib: number;
  flopsSavingsVsBasePct: number;
  kvSavingsVsBasePct: number;
  fastvOnlyFlopsSavingsPct: number;
  attnShareBasePct: number;
  attnShareOptPct: number;
  layers: LayerFlopProfile[];
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export function computeMergedTokensPerFrame(
  patchTokens: number,
  mergeFactor: 1 | 2,
): { merged: number; usedSquarePad: boolean } {
  if (mergeFactor === 1) {
    return { merged: patchTokens, usedSquarePad: false };
  }
  const side = Math.round(Math.sqrt(patchTokens));
  if (side * side === patchTokens) {
    const mergedSide = Math.ceil(side / 2);
    return { merged: mergedSide * mergedSide, usedSquarePad: side % 2 === 1 };
  }
  return { merged: Math.ceil(patchTokens / 4), usedSquarePad: false };
}

function layerFlopsGflops(nTokens: number): { lin: number; attn: number; total: number } {
  const lin = (nTokens * LIN_FLOPS_PER_TOK_LAYER) / 1e9;
  // Convenção densa de Chen et al. (2024): 2 n^2 d MACs = 4 n^2 d FLOPs (Teorema 22.1 e Exemplo 22.2)
  const attn = (4 * nTokens * nTokens * VLM_7B_D_MODEL) / 1e9;
  return { lin, attn, total: lin + attn };
}

export function computeVlmTokenBudgetMetrics(
  numFrames: number,
  patchTokens: number,
  mergeFactor: number,
  fastvKeepRatio: number,
): VlmTokenBudgetComputation {
  const safeFrames = Math.round(clamp(numFrames, 1, 64));
  const safePatches = Math.round(clamp(patchTokens, 64, 1024));
  const safeMerge: 1 | 2 = mergeFactor >= 2 ? 2 : 1;
  const safeKeep = clamp(fastvKeepRatio, 0.1, 1.0);

  const { merged: tokensPerFrameMerged, usedSquarePad: usedSquarePadMerge } =
    computeMergedTokensPerFrame(safePatches, safeMerge);

  const baseVisTokens = safeFrames * safePatches;
  const baseTotalTokens = baseVisTokens + VLM_7B_TEXT_TOKENS;

  const preVisTokens = safeFrames * tokensPerFrameMerged;
  const preTotalTokens = preVisTokens + VLM_7B_TEXT_TOKENS;

  const postVisTokens =
    safeKeep >= 0.9999 ? preVisTokens : Math.max(1, Math.round(preVisTokens * safeKeep));
  const postTotalTokens = postVisTokens + VLM_7B_TEXT_TOKENS;

  const avgEffectiveTokens =
    (VLM_7B_FASTV_LAYER_K * preTotalTokens +
      (VLM_7B_LAYERS - VLM_7B_FASTV_LAYER_K) * postTotalTokens) /
    VLM_7B_LAYERS;

  const baseLayer = layerFlopsGflops(baseTotalTokens);
  const preLayer = layerFlopsGflops(preTotalTokens);
  const postLayer = layerFlopsGflops(postTotalTokens);

  const layers: LayerFlopProfile[] = [];
  for (let l = 1; l <= VLM_7B_LAYERS; l += 1) {
    const isPruned = l > VLM_7B_FASTV_LAYER_K && postTotalTokens < preTotalTokens;
    const stats = l <= VLM_7B_FASTV_LAYER_K ? preLayer : postLayer;
    layers.push({
      layer: l,
      activeTokens: l <= VLM_7B_FASTV_LAYER_K ? preTotalTokens : postTotalTokens,
      isPruned,
      linGflops: stats.lin,
      attnGflops: stats.attn,
      totalGflops: stats.total,
    });
  }

  const baseTotalTflops = (VLM_7B_LAYERS * baseLayer.total) / 1000;
  const mergeOnlyTotalTflops = (VLM_7B_LAYERS * preLayer.total) / 1000;
  const optLinTflops =
    (VLM_7B_FASTV_LAYER_K * preLayer.lin + (VLM_7B_LAYERS - VLM_7B_FASTV_LAYER_K) * postLayer.lin) /
    1000;
  const optAttnTflops =
    (VLM_7B_FASTV_LAYER_K * preLayer.attn +
      (VLM_7B_LAYERS - VLM_7B_FASTV_LAYER_K) * postLayer.attn) /
    1000;
  const optTotalTflops = optLinTflops + optAttnTflops;

  const gibDiv = 1024 ** 3;
  const baseKvGib = (VLM_7B_LAYERS * baseTotalTokens * KV_BYTES_PER_TOK_LAYER) / gibDiv;
  const mergeOnlyKvGib = (VLM_7B_LAYERS * preTotalTokens * KV_BYTES_PER_TOK_LAYER) / gibDiv;
  const optKvGib =
    ((VLM_7B_FASTV_LAYER_K * preTotalTokens +
      (VLM_7B_LAYERS - VLM_7B_FASTV_LAYER_K) * postTotalTokens) *
      KV_BYTES_PER_TOK_LAYER) /
    gibDiv;

  const flopsSavingsVsBasePct =
    baseTotalTflops > 0 ? (1 - optTotalTflops / baseTotalTflops) * 100 : 0;
  const kvSavingsVsBasePct = baseKvGib > 0 ? (1 - optKvGib / baseKvGib) * 100 : 0;
  const fastvOnlyFlopsSavingsPct =
    mergeOnlyTotalTflops > 0 ? (1 - optTotalTflops / mergeOnlyTotalTflops) * 100 : 0;

  const attnShareBasePct =
    baseLayer.total > 0 ? (baseLayer.attn / baseLayer.total) * 100 : 0;
  const attnShareOptPct = optTotalTflops > 0 ? (optAttnTflops / optTotalTflops) * 100 : 0;

  return {
    numFrames: safeFrames,
    patchTokens: safePatches,
    mergeFactor: safeMerge,
    fastvKeepRatio: safeKeep,
    fastvPruneRatio: 1 - safeKeep,
    tokensPerFrameMerged,
    usedSquarePadMerge,
    baseVisTokens,
    baseTotalTokens,
    preVisTokens,
    preTotalTokens,
    postVisTokens,
    postTotalTokens,
    avgEffectiveTokens,
    baseLayerLinGflops: baseLayer.lin,
    baseLayerAttnGflops: baseLayer.attn,
    baseLayerTotalGflops: baseLayer.total,
    mergeOnlyLayerTotalGflops: preLayer.total,
    baseTotalTflops,
    mergeOnlyTotalTflops,
    optTotalTflops,
    optLinTflops,
    optAttnTflops,
    baseKvGib,
    mergeOnlyKvGib,
    optKvGib,
    flopsSavingsVsBasePct,
    kvSavingsVsBasePct,
    fastvOnlyFlopsSavingsPct,
    attnShareBasePct,
    attnShareOptPct,
    layers,
  };
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatIntPt(value: number): string {
  return Math.round(value)
    .toString()
    .replace(/\B(?=(\d{3})+(?!\d))/g, ' ');
}

function formatTflopsPt(tflops: number): string {
  if (tflops >= 100) return `${formatPt(tflops, 0)} TFLOPs`;
  return `${formatPt(tflops, 2)} TFLOPs`;
}

function formatKvPt(gib: number): string {
  if (gib < 0.1) {
    return `${formatPt(gib * 1024, 1)} MiB`;
  }
  return `${formatPt(gib, 2)} GiB`;
}

function formatLayerAxisVal(gflops: number, useTflops: boolean): string {
  if (useTflops) {
    return formatPt(gflops / 1000, gflops >= 10000 ? 0 : 1);
  }
  return gflops >= 100 ? formatIntPt(gflops) : formatPt(gflops, 0);
}

function VlmTokenBudgetLabComponent(props: VlmTokenBudgetProps) {
  const uid = useId();
  const [numFrames, setNumFrames] = useState<number>(props.numFrames);
  const [patchTokens, setPatchTokens] = useState<number>(props.patchTokens);
  const [mergeFactor, setMergeFactor] = useState<number>(props.mergeFactor);
  const [fastvKeepRatio, setFastvKeepRatio] = useState<number>(props.fastvKeepRatio);

  useEffect(() => {
    setNumFrames(props.numFrames);
    setPatchTokens(props.patchTokens);
    setMergeFactor(props.mergeFactor);
    setFastvKeepRatio(props.fastvKeepRatio);
  }, [props.numFrames, props.patchTokens, props.mergeFactor, props.fastvKeepRatio]);

  const data = useMemo(
    () => computeVlmTokenBudgetMetrics(numFrames, patchTokens, mergeFactor, fastvKeepRatio),
    [numFrames, patchTokens, mergeFactor, fastvKeepRatio],
  );

  const handleReset = () => {
    setNumFrames(props.numFrames);
    setPatchTokens(props.patchTokens);
    setMergeFactor(props.mergeFactor);
    setFastvKeepRatio(props.fastvKeepRatio);
  };

  const isPresetActive = (p: BudgetPreset) =>
    numFrames === p.numFrames &&
    patchTokens === p.patchTokens &&
    mergeFactor === p.mergeFactor &&
    Math.abs(fastvKeepRatio - p.fastvKeepRatio) < 0.015;

  // Geometria do gráfico SVG camada a camada (viewBox 540x264 — legível em Desktop e Mobile 390px)
  const svgW = 540;
  const svgH = 264;
  const plotLeft = 56;
  const plotRight = 524;
  const plotTop = 44;
  const plotBottom = 218;
  const plotW = plotRight - plotLeft;
  const plotH = plotBottom - plotTop;

  const rawMaxGflops = Math.max(data.baseLayerTotalGflops, data.mergeOnlyLayerTotalGflops, 1);
  const yMaxGflops = rawMaxGflops * 1.1;
  const useTflopsAxis = yMaxGflops >= 1000;
  const yOfGflops = (gf: number) => plotBottom - clamp(gf / yMaxGflops, 0, 1) * plotH;

  const slotW = plotW / VLM_7B_LAYERS;
  const barW = Math.max(6, slotW - 3.6);
  const xCenterOfLayer = (l: number) => plotLeft + (l - 0.5) * slotW;
  const fastvBoundaryX = plotLeft + VLM_7B_FASTV_LAYER_K * slotW;

  const yBaseLine = yOfGflops(data.baseLayerTotalGflops);
  const yMergeLine = yOfGflops(data.mergeOnlyLayerTotalGflops);
  const showMergeRef =
    data.mergeFactor === 2 &&
    data.fastvKeepRatio < 0.99 &&
    Math.abs(yMergeLine - yBaseLine) > 16;

  const yTicks = [0, 0.25, 0.5, 0.75, 1.0].map((frac) => ({
    frac,
    val: frac * yMaxGflops,
    y: plotBottom - frac * plotH,
  }));

  const flopsBarRatioPct =
    data.baseTotalTflops > 0 ? clamp((data.optTotalTflops / data.baseTotalTflops) * 100, 1, 100) : 100;
  const kvBarRatioPct =
    data.baseKvGib > 0 ? clamp((data.optKvGib / data.baseKvGib) * 100, 1, 100) : 100;

  const hasOptimization = data.mergeFactor === 2 || data.fastvKeepRatio < 0.999;

  return (
    <div
      className="vtb-root"
      role="region"
      aria-label="Calculadora visual de orçamento de tokens, prefill em TFLOPs e KV cache no perfil-vlm-7b"
    >
      <style>{`
        .vtb-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .vtb-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .vtb-btn-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.38rem;
        }
        .vtb-group-label {
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.12rem;
        }
        .vtb-btn {
          min-height: 44px;
          padding: 0.35rem 0.72rem;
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
        .vtb-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .vtb-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .vtb-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .vtb-btn:focus-visible,
        .vtb-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .vtb-controls {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.65rem 1.1rem;
          padding: 0.68rem 0;
          border-bottom: 1px solid var(--line);
        }
        .vtb-ctrl-block {
          display: flex;
          flex-direction: column;
          gap: 0.25rem;
          min-width: 0;
        }
        .vtb-slider-head {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.35rem;
          font-size: 0.77rem;
        }
        .vtb-slider-label {
          font-weight: 600;
          color: var(--ink);
        }
        .vtb-slider-val {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-weight: 700;
          color: var(--accent);
        }
        .vtb-range {
          width: 100%;
          min-height: 44px;
          margin: 0;
          accent-color: var(--accent);
          cursor: pointer;
        }
        .vtb-hint {
          font-size: 0.7rem;
          color: var(--muted);
          line-height: 1.3;
        }
        .vtb-banner {
          margin-top: 0.7rem;
          padding: 0.56rem 0.78rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.46;
          border-left: 3.5px solid var(--ok);
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ink);
        }
        .vtb-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .vtb-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .vtb-metric {
          padding: 0 0.65rem;
          min-width: 0;
        }
        .vtb-metric:first-child { padding-left: 0; }
        .vtb-metric:last-child { padding-right: 0; }
        .vtb-metric + .vtb-metric { border-left: 1px solid var(--line); }
        .vtb-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .vtb-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.94rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .vtb-metric-value--ok { color: var(--ok); }
        .vtb-metric-value--warn { color: var(--warn); }
        .vtb-metric-value--accent { color: var(--accent); }
        .vtb-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .vtb-panel {
          margin-top: 0.8rem;
          display: flex;
          flex-direction: column;
          gap: 0.55rem;
          padding: 0.76rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .vtb-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .vtb-panel-title {
          font-size: 0.84rem;
          font-weight: 700;
          color: var(--ink);
        }
        .vtb-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .vtb-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .vtb-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.95rem;
          font-size: 0.74rem;
          color: var(--muted);
          align-items: center;
        }
        .vtb-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.32rem;
        }
        .vtb-swatch {
          width: 12px;
          height: 10px;
          border-radius: 2px;
          display: inline-block;
        }
        .vtb-swatch--dash {
          height: 0;
          border-top: 2px dashed var(--warn);
          border-radius: 0;
        }
        .vtb-compare-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.7rem;
        }
        .vtb-compare-card {
          padding: 0.56rem 0.66rem;
          border-radius: 8px;
          background: var(--paper);
          border: 1px solid var(--line);
          display: flex;
          flex-direction: column;
          gap: 0.34rem;
        }
        .vtb-compare-head {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          font-size: 0.76rem;
          font-weight: 700;
          color: var(--ink);
        }
        .vtb-save-tag {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.73rem;
          font-weight: 700;
          color: var(--ok);
        }
        .vtb-bar-row {
          display: grid;
          grid-template-columns: 62px minmax(0, 1fr) 92px;
          align-items: center;
          gap: 0.45rem;
          font-size: 0.71rem;
        }
        .vtb-bar-lbl {
          color: var(--muted);
          font-weight: 600;
        }
        .vtb-bar-track {
          height: 11px;
          border-radius: 4px;
          background: var(--surface);
          border: 1px solid var(--line);
          overflow: hidden;
        }
        .vtb-bar-fill {
          height: 100%;
          border-radius: 3px;
          transition: width 150ms ease;
        }
        .vtb-bar-num {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-weight: 700;
          text-align: right;
          color: var(--ink);
          white-space: nowrap;
        }
        .vtb-note {
          margin: 0.08rem 0 0;
          font-size: 0.76rem;
          line-height: 1.46;
          color: var(--muted);
        }
        @media (max-width: 740px) {
          .vtb-controls {
            grid-template-columns: 1fr;
          }
          .vtb-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .vtb-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .vtb-compare-grid {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      {/* Cabeçalho: Presets + Reset */}
      <div className="vtb-header">
        <div className="vtb-btn-group" role="group" aria-label="Cenários rápidos de entrada visual">
          <span className="vtb-group-label">Cenários rápidos:</span>
          {PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="vtb-btn"
              data-active={isPresetActive(preset)}
              onClick={() => {
                setNumFrames(preset.numFrames);
                setPatchTokens(preset.patchTokens);
                setMergeFactor(preset.mergeFactor);
                setFastvKeepRatio(preset.fastvKeepRatio);
              }}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="vtb-btn vtb-btn--reset"
          aria-label="Resetar parâmetros da calculadora de orçamento de tokens"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      {/* Controles principais */}
      <div className="vtb-controls">
        {/* Quadros F */}
        <div className="vtb-ctrl-block">
          <div className="vtb-slider-head">
            <label htmlFor={`${uid}-frames`} className="vtb-slider-label">
              Número de quadros (F)
            </label>
            <span className="vtb-slider-val">
              {data.numFrames} {data.numFrames === 1 ? 'quadro' : 'quadros'}
            </span>
          </div>
          <input
            id={`${uid}-frames`}
            type="range"
            className="vtb-range"
            min={1}
            max={64}
            step={1}
            value={numFrames}
            aria-label="Número de quadros F enviados ao VLM"
            onChange={(e) => setNumFrames(Number(e.target.value))}
          />
          <span className="vtb-hint">
            Prompt textual fixo: N_txt = {VLM_7B_TEXT_TOKENS} tokens (nunca podados).
          </span>
        </div>

        {/* FastV keep ratio */}
        <div className="vtb-ctrl-block">
          <div className="vtb-slider-head">
            <label htmlFor={`${uid}-fastv`} className="vtb-slider-label">
              Fração mantida no FastV (1 − R, após Cam. 2)
            </label>
            <span className="vtb-slider-val">
              {formatPt(data.fastvKeepRatio * 100, 0)}% (poda {formatPt(data.fastvPruneRatio * 100, 0)}%)
            </span>
          </div>
          <input
            id={`${uid}-fastv`}
            type="range"
            className="vtb-range"
            min={0.1}
            max={1.0}
            step={0.05}
            value={fastvKeepRatio}
            aria-label="Fração de tokens visuais mantida pelo FastV após a camada 2"
            onChange={(e) => setFastvKeepRatio(Number(e.target.value))}
          />
          <span className="vtb-hint">
            Camadas 1–2 mantêm 100% ({formatIntPt(data.preTotalTokens)} tok); Camadas 3–32 rodam
            com {formatIntPt(data.postTotalTokens)} tok.
          </span>
        </div>

        {/* Patches por quadro N_v */}
        <div className="vtb-ctrl-block">
          <div className="vtb-slider-head">
            <label htmlFor={`${uid}-patches`} className="vtb-slider-label">
              Patches brutos por quadro (N_v)
            </label>
            <span className="vtb-slider-val">{formatIntPt(data.patchTokens)} patches</span>
          </div>
          <input
            id={`${uid}-patches`}
            type="range"
            className="vtb-range"
            min={64}
            max={1024}
            step={1}
            value={patchTokens}
            aria-label="Número de patches visuais brutos por quadro"
            onChange={(e) => setPatchTokens(Number(e.target.value))}
          />
          <div className="vtb-btn-group" role="group" aria-label="Resoluções padrão de patches por quadro">
            {PATCH_PRESETS.map((pp) => (
              <button
                key={pp.value}
                type="button"
                className="vtb-btn"
                data-active={data.patchTokens === pp.value}
                onClick={() => setPatchTokens(pp.value)}
              >
                {pp.value} ({pp.grid})
              </button>
            ))}
          </div>
        </div>

        {/* Spatial merge toggle */}
        <div className="vtb-ctrl-block">
          <div className="vtb-slider-head">
            <span className="vtb-slider-label">Fusão espacial (spatial merge s)</span>
            <span className="vtb-slider-val">
              {formatIntPt(data.tokensPerFrameMerged)} tok/quadro
            </span>
          </div>
          <div className="vtb-btn-group" role="group" aria-label="Alternar fator de fusão espacial">
            <button
              type="button"
              className="vtb-btn"
              data-active={data.mergeFactor === 1}
              aria-pressed={data.mergeFactor === 1}
              onClick={() => setMergeFactor(1)}
            >
              1× (sem fusão)
            </button>
            <button
              type="button"
              className="vtb-btn"
              data-active={data.mergeFactor === 2}
              aria-pressed={data.mergeFactor === 2}
              onClick={() => setMergeFactor(2)}
            >
              2×2 (redução ≈ 4×)
            </button>
          </div>
          <span className="vtb-hint">
            {data.mergeFactor === 2
              ? data.usedSquarePadMerge
                ? `Grade ímpar acolchoada para par (ex.: 27×27 → 28×28 → 14×14 = ${data.tokensPerFrameMerged} tok/q).`
                : `Agrupa blocos 2×2 adjacentes (${data.patchTokens} → ${data.tokensPerFrameMerged} tok/q).`
              : 'Todos os patches entram diretamente no LLM sem agregação espacial.'}
          </span>
        </div>
      </div>

      {/* Diagnóstico dinâmico */}
      <div
        className={`vtb-banner${!hasOptimization ? ' vtb-banner--warn' : ''}`}
        aria-live="polite"
      >
        {!hasOptimization ? (
          <>
            <strong>Sem compressão nem poda (linha base):</strong> todos os{' '}
            <strong>{formatIntPt(data.baseTotalTokens)} tokens</strong> atravessam integralmente as
            32 camadas do LLM 7B, consumindo <strong>{formatTflopsPt(data.baseTotalTflops)}</strong>{' '}
            de <em>prefill</em> ({formatPt(data.attnShareBasePct, 1)}% em atenção quadrática) e{' '}
            <strong>{formatKvPt(data.baseKvGib)}</strong> de <em>KV cache</em> em BF16. Ative o{' '}
            <em>spatial merge</em> 2×2 ou reduza a fração mantida no <em>FastV</em> para medir a
            economia.
          </>
        ) : (
          <>
            <strong>
              Economia real de {formatPt(data.flopsSavingsVsBasePct, 1)}% em FLOPs e{' '}
              {formatPt(data.kvSavingsVsBasePct, 1)}% em KV cache:
            </strong>{' '}
            o <em>prefill</em> cai de <strong>{formatTflopsPt(data.baseTotalTflops)}</strong> para{' '}
            <strong>{formatTflopsPt(data.optTotalTflops)}</strong> e o <em>KV cache</em> recua de{' '}
            <strong>{formatKvPt(data.baseKvGib)}</strong> para{' '}
            <strong>{formatKvPt(data.optKvGib)}</strong>. Após a Camada 2, o <em>FastV</em>{' '}
            sozinho economiza{' '}
            <strong>{formatPt(data.fastvOnlyFlopsSavingsPct, 1)}%</strong> sobre o orçamento já
            comprimido pelo conector.
          </>
        )}
      </div>

      {/* 4 cartões de métricas */}
      <div className="vtb-metrics">
        <div className="vtb-metric">
          <div className="vtb-metric-label">Tokens efetivos (média/camada)</div>
          <div className="vtb-metric-value vtb-metric-value--accent">
            {formatIntPt(data.avgEffectiveTokens)}
          </div>
          <div className="vtb-metric-sub">
            Base: {formatIntPt(data.baseTotalTokens)} · Cam. 3–32: {formatIntPt(data.postTotalTokens)}
          </div>
        </div>

        <div className="vtb-metric">
          <div className="vtb-metric-label">Prefill total (32 camadas)</div>
          <div
            className={`vtb-metric-value ${hasOptimization ? 'vtb-metric-value--ok' : 'vtb-metric-value--warn'}`}
          >
            {formatTflopsPt(data.optTotalTflops)}
          </div>
          <div className="vtb-metric-sub">
            Base: {formatTflopsPt(data.baseTotalTflops)} · Atenção: {formatPt(data.attnShareOptPct, 1)}%
          </div>
        </div>

        <div className="vtb-metric">
          <div className="vtb-metric-label">KV cache total (BF16)</div>
          <div
            className={`vtb-metric-value ${hasOptimization ? 'vtb-metric-value--ok' : 'vtb-metric-value--warn'}`}
          >
            {formatKvPt(data.optKvGib)}
          </div>
          <div className="vtb-metric-sub">
            Base: {formatKvPt(data.baseKvGib)} (−{formatPt(data.kvSavingsVsBasePct, 1)}%)
          </div>
        </div>

        <div className="vtb-metric">
          <div className="vtb-metric-label">Economia total de FLOPs</div>
          <div
            className={`vtb-metric-value ${data.flopsSavingsVsBasePct >= 50 ? 'vtb-metric-value--ok' : 'vtb-metric-value--accent'}`}
          >
            −{formatPt(data.flopsSavingsVsBasePct, 1)}%
          </div>
          <div className="vtb-metric-sub">
            Apenas FastV: −{formatPt(data.fastvOnlyFlopsSavingsPct, 1)}%
          </div>
        </div>
      </div>

      {/* Painel gráfico camada a camada */}
      <div className="vtb-panel">
        <div className="vtb-panel-head">
          <span className="vtb-panel-title">
            Perfil de FLOPs por camada no perfil-vlm-7b (Camadas 1 a 32)
          </span>
          <span className="vtb-panel-sub">
            L=32 · d=4096 · H=32 · H_kv=8 · d_ff=14 336
          </span>
        </div>

        <svg
          className="vtb-svg"
          viewBox={`0 0 ${svgW} ${svgH}`}
          role="img"
          aria-label={`Gráfico de barras empilhadas mostrando FLOPs por camada de 1 a 32 no perfil-vlm-7b: linha base ${formatTflopsPt(data.baseTotalTflops)}, configuração atual ${formatTflopsPt(data.optTotalTflops)} com economia de ${formatPt(data.flopsSavingsVsBasePct, 1)} por cento após poda FastV na camada 2`}
        >
          {/* Grade horizontal e eixo Y */}
          {yTicks.map((tick) => (
            <g key={`ytick-${tick.frac}`}>
              <line
                x1={plotLeft}
                y1={tick.y}
                x2={plotRight}
                y2={tick.y}
                stroke="var(--line)"
                strokeWidth={tick.frac === 0 ? 1.2 : 0.75}
              />
              <text
                x={plotLeft - 7}
                y={tick.y + 3.5}
                textAnchor="end"
                fontSize="9.8"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                {formatLayerAxisVal(tick.val, useTflopsAxis)}
              </text>
            </g>
          ))}

          {/* Rótulo do eixo Y no topo esquerdo (fora da área das barras) */}
          <text
            x={plotLeft}
            y={18}
            fontSize="10"
            fontWeight="700"
            fill="var(--muted)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            {useTflopsAxis ? 'TFLOPs / camada' : 'GFLOPs / camada'}
          </text>

          {/* Linha de referência: Linha base (sem merge, sem FastV) */}
          <line
            x1={plotLeft}
            y1={yBaseLine}
            x2={plotRight}
            y2={yBaseLine}
            stroke="var(--warn)"
            strokeWidth="1.6"
            strokeDasharray="6 4"
          />
          <text
            x={plotRight}
            y={Math.max(18, yBaseLine - 6)}
            textAnchor="end"
            fontSize="9.6"
            fontWeight="700"
            fill="var(--warn)"
            fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
          >
            Linha base ({formatLayerAxisVal(data.baseLayerTotalGflops, useTflopsAxis)}{' '}
            {useTflopsAxis ? 'TF/cam' : 'GF/cam'})
          </text>

          {/* Linha de referência intermediária: Apenas spatial merge */}
          {showMergeRef && (
            <g>
              <line
                x1={fastvBoundaryX}
                y1={yMergeLine}
                x2={plotRight}
                y2={yMergeLine}
                stroke="var(--border-strong)"
                strokeWidth="1.2"
                strokeDasharray="3 3"
              />
              <text
                x={plotRight}
                y={Math.max(32, yMergeLine - 5)}
                textAnchor="end"
                fontSize="9"
                fontWeight="600"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                Sem FastV ({formatLayerAxisVal(data.mergeOnlyLayerTotalGflops, useTflopsAxis)}{' '}
                {useTflopsAxis ? 'TF' : 'GF'})
              </text>
            </g>
          )}

          {/* Marcador vertical da Poda FastV após Camada 2 */}
          <line
            x1={fastvBoundaryX}
            y1={plotTop - 8}
            x2={fastvBoundaryX}
            y2={plotBottom}
            stroke="var(--accent)"
            strokeWidth="1.4"
            strokeDasharray="4 3"
          />
          <text
            x={fastvBoundaryX + 6}
            y={32}
            fontSize="9.8"
            fontWeight="700"
            fill="var(--accent)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Poda FastV (K = 2)
          </text>

          {/* 32 barras empilhadas (Linear + Atenção quadrática) */}
          {data.layers.map((item) => {
            const cx = xCenterOfLayer(item.layer);
            const x = cx - barW / 2;
            const yLinTop = yOfGflops(item.linGflops);
            const hLin = Math.max(1, plotBottom - yLinTop);
            const yTotTop = yOfGflops(item.totalGflops);
            const hAttn = Math.max(0, yLinTop - yTotTop);

            return (
              <g key={`layer-${item.layer}`}>
                <rect
                  x={x}
                  y={yLinTop}
                  width={barW}
                  height={hLin}
                  rx="1.5"
                  fill="var(--chart-1, #006ba4)"
                  fillOpacity={item.isPruned ? 0.88 : 0.96}
                />
                {hAttn > 0.4 && (
                  <rect
                    x={x}
                    y={yTotTop}
                    width={barW}
                    height={hAttn}
                    rx="1.5"
                    fill="var(--chart-2, #b85000)"
                    fillOpacity={item.isPruned ? 0.88 : 0.96}
                  />
                )}
              </g>
            );
          })}

          {/* Eixo X: marcas de camadas selecionadas */}
          {[1, 2, 8, 16, 24, 32].map((l) => (
            <text
              key={`xtick-${l}`}
              x={xCenterOfLayer(l)}
              y={plotBottom + 16}
              textAnchor="middle"
              fontSize="9.8"
              fontWeight={l === 2 ? '700' : '500'}
              fill={l === 2 ? 'var(--accent)' : 'var(--muted)'}
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {l}
            </text>
          ))}
          <text
            x={(plotLeft + plotRight) / 2}
            y={254}
            textAnchor="middle"
            fontSize="10.2"
            fontWeight="600"
            fill="var(--muted)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Camada do LLM (1 a 32)
          </text>
        </svg>

        <div className="vtb-legend">
          <span className="vtb-legend-item">
            <span className="vtb-swatch" style={{ background: 'var(--chart-1, #006ba4)' }} />
            FLOPs lineares (MLP SwiGLU + projeções Q/K/V/O)
          </span>
          <span className="vtb-legend-item">
            <span className="vtb-swatch" style={{ background: 'var(--chart-2, #b85000)' }} />
            FLOPs quadráticos de atenção (4N²d, convenção densa)
          </span>
          <span className="vtb-legend-item">
            <span className="vtb-swatch vtb-swatch--dash" />
            Linha base (1× sem fusão, sem FastV)
          </span>
        </div>

        {/* Comparação compacta Prefill e KV Cache */}
        <div className="vtb-compare-grid">
          <div className="vtb-compare-card">
            <div className="vtb-compare-head">
              <span>Prefill total (TFLOPs)</span>
              <span className="vtb-save-tag">−{formatPt(data.flopsSavingsVsBasePct, 1)}%</span>
            </div>
            <div className="vtb-bar-row">
              <span className="vtb-bar-lbl">Base</span>
              <div className="vtb-bar-track">
                <div className="vtb-bar-fill" style={{ width: '100%', background: 'var(--warn)', opacity: 0.72 }} />
              </div>
              <span className="vtb-bar-num">{formatTflopsPt(data.baseTotalTflops)}</span>
            </div>
            <div className="vtb-bar-row">
              <span className="vtb-bar-lbl">Atual</span>
              <div className="vtb-bar-track">
                <div
                  className="vtb-bar-fill"
                  style={{ width: `${flopsBarRatioPct.toFixed(1)}%`, background: 'var(--ok)' }}
                />
              </div>
              <span className="vtb-bar-num">{formatTflopsPt(data.optTotalTflops)}</span>
            </div>
          </div>

          <div className="vtb-compare-card">
            <div className="vtb-compare-head">
              <span>KV cache total (BF16)</span>
              <span className="vtb-save-tag">−{formatPt(data.kvSavingsVsBasePct, 1)}%</span>
            </div>
            <div className="vtb-bar-row">
              <span className="vtb-bar-lbl">Base</span>
              <div className="vtb-bar-track">
                <div className="vtb-bar-fill" style={{ width: '100%', background: 'var(--warn)', opacity: 0.72 }} />
              </div>
              <span className="vtb-bar-num">{formatKvPt(data.baseKvGib)}</span>
            </div>
            <div className="vtb-bar-row">
              <span className="vtb-bar-lbl">Atual</span>
              <div className="vtb-bar-track">
                <div
                  className="vtb-bar-fill"
                  style={{ width: `${kvBarRatioPct.toFixed(1)}%`, background: 'var(--ok)' }}
                />
              </div>
              <span className="vtb-bar-num">{formatKvPt(data.optKvGib)}</span>
            </div>
          </div>
        </div>

        <p className="vtb-note">
          No <strong>perfil-vlm-7b</strong> (GQA H_kv = 8, d_k = 128, BF16, N_txt = 64 tokens), cada
          token consome <strong>4 KiB/camada</strong> no <em>KV cache</em> (128 KiB em 32 camadas) e{' '}
          <strong>436,2 MFLOPs lineares/camada</strong> mais o termo quadrático denso{' '}
          <strong>4N²d</strong> (2N²d MACs, convenção de Chen et al.). No <em>spatial merge</em> 2×2
          sobre 729 <em>patches</em> (27×27), o acolchoamento para 28×28 produz exatamente 14×14 =
          196 tokens/quadro; em valores não quadrados usa-se ⌈N_v / 4⌉.
        </p>
      </div>
    </div>
  );
}

export const vlmTokenBudgetLabWidget: WidgetDefinition<VlmTokenBudgetProps> = {
  id: 'vlm-token-budget-lab',
  bookSlug: 'vlms-multimodal',
  kind: 'interactive_lab',
  title: 'Orçamento de tokens, prefill e KV cache no perfil-vlm-7b',
  propsSchema: vlmTokenBudgetPropsSchema,
  defaultProps: VLM_TOKEN_BUDGET_DEFAULT_PROPS,
  Component: VlmTokenBudgetLabComponent,
};

export default vlmTokenBudgetLabWidget;
