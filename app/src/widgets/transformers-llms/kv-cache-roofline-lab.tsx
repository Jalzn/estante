import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const kvCacheRooflinePropsSchema = z
  .object({
    modelPreset: z.enum(['7b_gqa', '70b_gqa', '7b_mha']).default('7b_gqa'),
    contextLen: z.number().int().min(512).max(131072).default(8192),
    batchSize: z.number().int().min(1).max(512).default(16),
    bytesPerElem: z.number().min(0.5).max(2).default(2),
  })
  .strict();

export type KvCacheRooflineProps = z.infer<typeof kvCacheRooflinePropsSchema>;

export const KV_CACHE_ROOFLINE_DEFAULT_PROPS: KvCacheRooflineProps = {
  modelPreset: '7b_gqa',
  contextLen: 8192,
  batchSize: 16,
  bytesPerElem: 2,
};

export interface HardwareSpec {
  readonly name: string;
  readonly vramGiB: number;
  readonly peakTflops: number; // TFLOP/s (10^12 FLOP/s)
  readonly hbmTBps: number; // TB/s (10^12 B/s)
  readonly ridgeFlopsPerByte: number;
}

// GPU de referência: H100 SXM 80 GiB HBM3 em BF16 Tensor Core denso
export const GPU_H100_SPEC: HardwareSpec = {
  name: 'H100 SXM (80 GiB HBM3)',
  vramGiB: 80,
  peakTflops: 989,
  hbmTBps: 3.35,
  ridgeFlopsPerByte: 989 / 3.35, // ~295,22 FLOPs/B
};

export interface ModelArchitecture {
  readonly id: KvCacheRooflineProps['modelPreset'];
  readonly label: string;
  readonly shortLabel: string;
  readonly layers: number;
  readonly hiddenDim: number;
  readonly numHeads: number;
  readonly numKvHeads: number;
  readonly headDim: number;
  readonly ffnDim: number;
  readonly vocabSize: number;
  readonly totalParams: number;
  readonly matmulParams: number;
}

function buildModelArchitecture(
  id: KvCacheRooflineProps['modelPreset'],
  label: string,
  shortLabel: string,
  layers: number,
  hiddenDim: number,
  numHeads: number,
  numKvHeads: number,
  ffnDim: number,
  vocabSize: number,
): ModelArchitecture {
  const headDim = hiddenDim / numHeads;
  const attnPerLayer = hiddenDim * (numHeads * headDim + 2 * numKvHeads * headDim + numHeads * headDim);
  const swigluPerLayer = 3 * hiddenDim * ffnDim;
  const normPerLayer = 2 * hiddenDim;
  const blocksParams = layers * (attnPerLayer + swigluPerLayer + normPerLayer);
  const embParams = vocabSize * hiddenDim;
  const unembParams = vocabSize * hiddenDim;
  const finalNormParams = hiddenDim;
  const totalParams = blocksParams + finalNormParams + embParams + unembParams;
  const matmulParams = layers * (attnPerLayer + swigluPerLayer) + unembParams;

  return {
    id,
    label,
    shortLabel,
    layers,
    hiddenDim,
    numHeads,
    numKvHeads,
    headDim,
    ffnDim,
    vocabSize,
    totalParams,
    matmulParams,
  };
}

export const MODEL_ARCHITECTURES: Record<KvCacheRooflineProps['modelPreset'], ModelArchitecture> = {
  '7b_gqa': buildModelArchitecture(
    '7b_gqa',
    'modelo-7B (GQA-8)',
    '7B GQA-8',
    32,
    4096,
    32,
    8,
    14336,
    128256,
  ),
  '7b_mha': buildModelArchitecture(
    '7b_mha',
    'modelo-7B (MHA-32)',
    '7B MHA-32',
    32,
    4096,
    32,
    32,
    14336,
    128256,
  ),
  '70b_gqa': buildModelArchitecture(
    '70b_gqa',
    'modelo-70B (GQA-8)',
    '70B GQA-8',
    80,
    8192,
    64,
    8,
    28672,
    128256,
  ),
};

const CONTEXT_SHORTCUTS = [
  { value: 2048, label: '2k' },
  { value: 8192, label: '8k' },
  { value: 32768, label: '32k' },
  { value: 131072, label: '128k' },
] as const;

const BATCH_SHORTCUTS = [1, 8, 16, 64, 256] as const;

const PRECISION_OPTIONS = [
  { bytes: 2, label: 'BF16', sub: '2 B' },
  { bytes: 1, label: 'FP8', sub: '1 B' },
  { bytes: 0.5, label: 'INT4', sub: '0,5 B' },
] as const;

const GIB = 1024 ** 3;
const KIB = 1024;
const LOG2_T_MIN = Math.log2(512);
const LOG2_T_MAX = Math.log2(131072);
const LOG2_B_MIN = Math.log2(1);
const LOG2_B_MAX = Math.log2(512);

export interface KvRooflineComputation {
  arch: ModelArchitecture;
  contextLen: number;
  batchSize: number;
  bytesPerElem: number;
  weightsBytes: number;
  weightsGiB: number;
  kvBytesPerToken: number;
  kvKiBPerToken: number;
  kvBytesTotal: number;
  kvGiB: number;
  totalVramGiB: number;
  vramUtilizationPct: number;
  exceedsVram: boolean;
  vramOverflowGiB: number;
  maxBatchInVram: number;
  // Prefill (processamento paralelo de B * T tokens)
  prefillFlops: number;
  prefillBytes: number;
  prefillIntensity: number;
  prefillAttainableTflops: number;
  prefillComputeBound: boolean;
  ttftMs: number;
  // Decode (geração de 1 token por sequência no lote B)
  decodeFlops: number;
  decodeBytes: number;
  decodeIntensity: number;
  decodeAttainableTflops: number;
  decodeComputeBound: boolean;
  decodeMaxIntensityLongT: number;
  tpotMs: number;
  decodeTokensPerSec: number;
  // Lote crítico aproximado (desprezando KV cache) para atingir o joelho
  criticalBatchApprox: number;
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

function formatContextShort(t: number): string {
  if (t >= 1024 && t % 1024 === 0) return `${t / 1024}k`;
  return formatIntPt(t);
}

export function computeKvRooflineState(
  modelPreset: KvCacheRooflineProps['modelPreset'],
  contextLen: number,
  batchSize: number,
  bytesPerElem: number,
): KvRooflineComputation {
  const arch = MODEL_ARCHITECTURES[modelPreset];
  const safeT = Math.max(512, Math.min(131072, Math.round(contextLen)));
  const safeB = Math.max(1, Math.min(512, Math.round(batchSize)));
  const safeBytes = Math.max(0.5, Math.min(2, bytesPerElem));

  const weightsBytes = arch.totalParams * safeBytes;
  const weightsGiB = weightsBytes / GIB;

  // Memória exata do KV cache: 2 * L * H_kv * d_k * b por token
  const kvBytesPerToken = 2 * arch.layers * arch.numKvHeads * arch.headDim * safeBytes;
  const kvKiBPerToken = kvBytesPerToken / KIB;
  const kvBytesTotal = kvBytesPerToken * safeB * safeT;
  const kvGiB = kvBytesTotal / GIB;

  const totalVramGiB = weightsGiB + kvGiB;
  const vramUtilizationPct = (totalVramGiB / GPU_H100_SPEC.vramGiB) * 100;
  const exceedsVram = totalVramGiB > GPU_H100_SPEC.vramGiB;
  const vramOverflowGiB = Math.max(0, totalVramGiB - GPU_H100_SPEC.vramGiB);

  const remainingForKvBytes = Math.max(0, GPU_H100_SPEC.vramGiB * GIB - weightsBytes);
  const kvPerSeqBytes = kvBytesPerToken * safeT;
  const maxBatchInVram = kvPerSeqBytes > 0 ? Math.floor(remainingForKvBytes / kvPerSeqBytes) : 0;

  // --- Prefill (B * T tokens em paralelo, atenção causal IO-aware tipo FlashAttention) ---
  const prefillLinearFlops = 2 * safeB * safeT * arch.matmulParams;
  const prefillAttnFlops = 2 * arch.layers * safeB * arch.hiddenDim * safeT * safeT;
  const prefillFlops = prefillLinearFlops + prefillAttnFlops;

  const matmulWeightBytes = arch.matmulParams * safeBytes;
  // Leituras/escritas em HBM no prefill: pesos 1x + escrita do KV cache + ativações do fluxo residual/atenção por camada
  const prefillActivationBytes = 4 * arch.layers * safeB * safeT * arch.hiddenDim * safeBytes;
  const prefillBytes = matmulWeightBytes + kvBytesTotal + prefillActivationBytes;
  const prefillIntensity = prefillFlops / prefillBytes;
  const prefillAttainableTflops = Math.min(
    GPU_H100_SPEC.peakTflops,
    prefillIntensity * GPU_H100_SPEC.hbmTBps,
  );
  const prefillComputeBound = prefillIntensity >= GPU_H100_SPEC.ridgeFlopsPerByte;
  const ttftMs = (prefillFlops / (prefillAttainableTflops * 1e12)) * 1000;

  // --- Decode (1 passo autorregressivo para todo o lote B, atendendo a T tokens no KV cache) ---
  const decodeLinearFlops = 2 * safeB * arch.matmulParams;
  const decodeAttnFlops = 4 * arch.layers * safeB * arch.hiddenDim * safeT;
  const decodeFlops = decodeLinearFlops + decodeAttnFlops;

  // Leituras em HBM no decode: pesos 1x para o lote B + leitura de todo o KV cache (B * T)
  const decodeBytes = matmulWeightBytes + kvBytesTotal;
  const decodeIntensity = decodeFlops / decodeBytes;
  const decodeAttainableTflops = Math.min(
    GPU_H100_SPEC.peakTflops,
    decodeIntensity * GPU_H100_SPEC.hbmTBps,
  );
  const decodeComputeBound = decodeIntensity >= GPU_H100_SPEC.ridgeFlopsPerByte;

  // Limite assintótico da intensidade de decode quando o KV cache domina (T -> infinito):
  // I_decode -> (4 L B H d_k T) / (2 L H_kv d_k B T b) = 2 * (H / H_kv) / b
  const gqaRatio = arch.numHeads / arch.numKvHeads;
  const decodeMaxIntensityLongT = (2 * gqaRatio) / safeBytes;

  const tpotMs = (decodeFlops / (decodeAttainableTflops * 1e12)) * 1000;
  const decodeTokensPerSec = tpotMs > 0 ? (safeB * 1000) / tpotMs : 0;

  // Lote crítico sem KV cache: 2 * B / b = I* => B* = I* * b / 2
  const criticalBatchApprox = Math.ceil((GPU_H100_SPEC.ridgeFlopsPerByte * safeBytes) / 2);

  return {
    arch,
    contextLen: safeT,
    batchSize: safeB,
    bytesPerElem: safeBytes,
    weightsBytes,
    weightsGiB,
    kvBytesPerToken,
    kvKiBPerToken,
    kvBytesTotal,
    kvGiB,
    totalVramGiB,
    vramUtilizationPct,
    exceedsVram,
    vramOverflowGiB,
    maxBatchInVram,
    prefillFlops,
    prefillBytes,
    prefillIntensity,
    prefillAttainableTflops,
    prefillComputeBound,
    ttftMs,
    decodeFlops,
    decodeBytes,
    decodeIntensity,
    decodeAttainableTflops,
    decodeComputeBound,
    decodeMaxIntensityLongT,
    tpotMs,
    decodeTokensPerSec,
    criticalBatchApprox,
  };
}

function KvCacheRooflineLabComponent(props: KvCacheRooflineProps) {
  const uid = useId();
  const [modelPreset, setModelPreset] = useState<KvCacheRooflineProps['modelPreset']>(
    props.modelPreset,
  );
  const [contextLen, setContextLen] = useState<number>(props.contextLen);
  const [batchSize, setBatchSize] = useState<number>(props.batchSize);
  const [bytesPerElem, setBytesPerElem] = useState<number>(props.bytesPerElem);

  useEffect(() => {
    setModelPreset(props.modelPreset);
    setContextLen(props.contextLen);
    setBatchSize(props.batchSize);
    setBytesPerElem(props.bytesPerElem);
  }, [props.modelPreset, props.contextLen, props.batchSize, props.bytesPerElem]);

  const data = useMemo(
    () => computeKvRooflineState(modelPreset, contextLen, batchSize, bytesPerElem),
    [modelPreset, contextLen, batchSize, bytesPerElem],
  );

  const handleReset = () => {
    setModelPreset(props.modelPreset);
    setContextLen(props.contextLen);
    setBatchSize(props.batchSize);
    setBytesPerElem(props.bytesPerElem);
  };

  // Mapeamento log2 para os sliders de T e B
  const log2T = Math.log2(data.contextLen);
  const log2B = Math.log2(data.batchSize);

  // --- Geometria do gráfico SVG Roofline (log-log) ---
  const svgW = 540;
  const svgH = 310;
  const padL = 58;
  const padR = 24;
  const padT = 26;
  const padB = 46;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const xMin = 0.5;
  const xMax = 32000;
  const yMin = 1;
  const yMax = 2000;
  const logXMin = Math.log10(xMin);
  const logXMax = Math.log10(xMax);
  const logYMin = Math.log10(yMin);
  const logYMax = Math.log10(yMax);

  const mapX = (intensity: number): number => {
    const clamped = Math.max(xMin, Math.min(xMax, intensity));
    return padL + ((Math.log10(clamped) - logXMin) / (logXMax - logXMin)) * plotW;
  };

  const mapY = (tflops: number): number => {
    const clamped = Math.max(yMin, Math.min(yMax, tflops));
    return padT + (1 - (Math.log10(clamped) - logYMin) / (logYMax - logYMin)) * plotH;
  };

  const ridgeX = mapX(GPU_H100_SPEC.ridgeFlopsPerByte);
  const peakY = mapY(GPU_H100_SPEC.peakTflops);
  const slopeStartY = mapY(xMin * GPU_H100_SPEC.hbmTBps);
  const rooflinePath = `M ${padL.toFixed(1)} ${slopeStartY.toFixed(1)} L ${ridgeX.toFixed(1)} ${peakY.toFixed(1)} L ${(svgW - padR).toFixed(1)} ${peakY.toFixed(1)}`;
  const rooflineAreaPath = `${rooflinePath} L ${(svgW - padR).toFixed(1)} ${(svgH - padB).toFixed(1)} L ${padL.toFixed(1)} ${(svgH - padB).toFixed(1)} Z`;

  const decX = mapX(data.decodeIntensity);
  const decY = mapY(data.decodeAttainableTflops);
  const preX = mapX(data.prefillIntensity);
  const preY = mapY(data.prefillAttainableTflops);

  // Posicionamento inteligente dos rótulos de Decode e Prefill sem colisão
  const decPillW = 114;
  const decPillX = Math.max(padL + 4, Math.min(svgW - padR - decPillW - 4, decX - decPillW / 2));
  const decPillAbove = decY > padT + 46;
  const decPillY = decPillAbove ? decY - 30 : decY + 12;

  const prePillW = 116;
  const prePillX = Math.max(padL + 4, Math.min(svgW - padR - prePillW - 4, preX - prePillW / 2));
  let prePillY = preY + 13;
  // Evita sobreposição se decode também estiver perto do platô
  if (Math.abs(prePillX - decPillX) < 118 && Math.abs(prePillY - decPillY) < 26) {
    prePillY = preY + 34;
  }

  const xTicks = [1, 10, 100, 1000, 10000];
  const yTicks = [1, 10, 100, 1000];

  // Barra de VRAM (escala até 80 GiB, ou até totalVramGiB se exceder)
  const barScaleMaxGiB = Math.max(GPU_H100_SPEC.vramGiB, data.totalVramGiB);
  const weightsBarPct = (data.weightsGiB / barScaleMaxGiB) * 100;
  const kvBarPct = (data.kvGiB / barScaleMaxGiB) * 100;
  const vramLimitPct = (GPU_H100_SPEC.vramGiB / barScaleMaxGiB) * 100;

  const statusBanner = (() => {
    if (data.exceedsVram) {
      return {
        tone: 'danger' as const,
        title: `VRAM excedida em ${formatPt(data.vramOverflowGiB, 2)} GiB (${formatPt(data.totalVramGiB, 2)} / 80 GiB):`,
        body:
          data.weightsGiB > GPU_H100_SPEC.vramGiB
            ? `Apenas os pesos de ${data.arch.label} em ${data.bytesPerElem === 2 ? 'BF16' : data.bytesPerElem === 1 ? 'FP8' : 'INT4'} ocupam ${formatPt(data.weightsGiB, 2)} GiB. Quantize para FP8/INT4 ou particione entre múltiplas GPUs (Tensor Parallelism).`
            : `Com T = ${formatIntPt(data.contextLen)} e precisão de ${formatPt(data.bytesPerElem, data.bytesPerElem < 1 ? 1 : 0)} B/elem., o lote máximo que cabe em 80 GiB é B_máx = ${formatIntPt(data.maxBatchInVram)}. Experimente reduzir B/T, alternar de MHA para GQA ou quantizar.`,
      };
    }
    if (data.decodeComputeBound) {
      return {
        tone: 'ok' as const,
        title: `Decode atingiu o regime compute-bound (${formatPt(data.decodeIntensity, 1)} FLOPs/B ≥ 295,2):`,
        body: `O reuso de pesos em lote B = ${formatIntPt(data.batchSize)} saturou os Tensor Cores em ${formatPt(data.decodeAttainableTflops, 0)} TFLOP/s, alcançando ${formatIntPt(data.decodeTokensPerSec)} tok/s com TPOT = ${formatPt(data.tpotMs, 1)} ms.`,
      };
    }
    return {
      tone: 'info' as const,
      title: `Decode limitado por largura de banda HBM (${formatPt(data.decodeIntensity, 1)} FLOPs/B — ${formatPt((data.decodeAttainableTflops / GPU_H100_SPEC.peakTflops) * 100, 1)}% do pico):`,
      body: `Enquanto o prefill opera a ${formatPt(data.prefillAttainableTflops, 0)} TFLOP/s (${data.prefillComputeBound ? 'compute-bound' : 'próximo do joelho'}), o decode lê ${formatPt(data.decodeBytes / GIB, 2)} GiB por passo (${formatPt((data.kvBytesTotal / data.decodeBytes) * 100, 1)}% só de KV cache). Em contextos muito longos, GQA-${data.arch.numKvHeads} impõe teto assintótico de ${formatPt(data.decodeMaxIntensityLongT, 1)} FLOPs/B.`,
    };
  })();

  const precisionLabel =
    data.bytesPerElem === 2 ? 'BF16 (2 B)' : data.bytesPerElem === 1 ? 'FP8 (1 B)' : 'INT4 (0,5 B)';

  return (
    <div
      className="kvr-root"
      role="region"
      aria-label="Laboratório interativo de memória do KV cache e análise Roofline para prefill e decode"
    >
      <style>{`
        .kvr-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .kvr-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.55rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .kvr-btn-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.35rem;
        }
        .kvr-group-label {
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.2rem;
        }
        .kvr-btn {
          min-height: 44px;
          padding: 0.35rem 0.75rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.79rem;
          font-weight: 600;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .kvr-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .kvr-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .kvr-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .kvr-btn:focus-visible,
        .kvr-chip:focus-visible,
        .kvr-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .kvr-controls {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.85rem 1rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .kvr-control-box {
          min-width: 0;
          display: flex;
          flex-direction: column;
          gap: 0.3rem;
        }
        .kvr-control-top {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.3rem;
        }
        .kvr-control-label {
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--ink);
        }
        .kvr-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 700;
          padding: 0.12rem 0.48rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          white-space: nowrap;
        }
        .kvr-range {
          width: 100%;
          min-height: 44px;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          display: block;
        }
        .kvr-shortcuts {
          display: flex;
          flex-wrap: wrap;
          gap: 0.3rem;
        }
        .kvr-chip {
          min-height: 44px;
          min-width: 44px;
          padding: 0.2rem 0.55rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: var(--surface);
          color: var(--ink);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 600;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease;
        }
        .kvr-chip:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .kvr-chip[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .kvr-prec-grid {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.35rem;
          margin-top: 0.15rem;
        }
        .kvr-prec-btn {
          min-height: 44px;
          padding: 0.35rem 0.4rem;
          border-radius: 8px;
          border: 1px solid var(--border-strong);
          background: var(--surface);
          color: var(--ink);
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: center;
          gap: 0.08rem;
          cursor: pointer;
          font-family: var(--font-sans, 'DM Sans', sans-serif);
        }
        .kvr-prec-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .kvr-prec-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .kvr-prec-btn:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .kvr-prec-main {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.78rem;
          font-weight: 700;
          line-height: 1.1;
        }
        .kvr-prec-sub {
          font-size: 0.68rem;
          opacity: 0.88;
          line-height: 1.1;
        }
        .kvr-hint {
          font-size: 0.71rem;
          color: var(--muted);
          line-height: 1.35;
        }
        .kvr-banner {
          margin-top: 0.7rem;
          padding: 0.58rem 0.82rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.45;
          border-left: 3.5px solid var(--accent);
          background: var(--accent-soft);
          color: var(--ink);
        }
        .kvr-banner--danger {
          border-left-color: var(--danger, var(--warn));
          background: var(--danger-soft, var(--warn-soft));
        }
        .kvr-banner--ok {
          border-left-color: var(--ok);
          background: var(--ok-soft, var(--accent-soft));
        }
        .kvr-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .kvr-metric {
          padding: 0 0.72rem;
          min-width: 0;
        }
        .kvr-metric:first-child {
          padding-left: 0;
        }
        .kvr-metric:last-child {
          padding-right: 0;
        }
        .kvr-metric + .kvr-metric {
          border-left: 1px solid var(--line);
        }
        .kvr-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .kvr-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .kvr-metric-value--danger {
          color: var(--danger, var(--warn));
        }
        .kvr-metric-value--ok {
          color: var(--ok);
        }
        .kvr-metric-value--warn {
          color: var(--warn);
        }
        .kvr-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .kvr-vram-card {
          margin-top: 0.75rem;
          padding: 0.72rem 0.85rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
        }
        .kvr-vram-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .kvr-vram-title {
          font-size: 0.81rem;
          font-weight: 700;
          color: var(--ink);
        }
        .kvr-vram-meta {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 700;
          color: var(--ink);
        }
        .kvr-vram-meta--danger {
          color: var(--danger, var(--warn));
        }
        .kvr-bar-track {
          position: relative;
          height: 24px;
          border-radius: 6px;
          background: var(--paper);
          border: 1px solid var(--border-strong);
          overflow: hidden;
          display: flex;
        }
        .kvr-bar-seg {
          height: 100%;
          transition: width 160ms ease;
        }
        .kvr-bar-limit {
          position: absolute;
          top: 0;
          bottom: 0;
          width: 2px;
          background: var(--danger, var(--warn));
          z-index: 2;
        }
        .kvr-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.9rem;
          font-size: 0.72rem;
          color: var(--muted);
        }
        .kvr-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .kvr-swatch {
          width: 12px;
          height: 10px;
          border-radius: 2px;
          display: inline-block;
        }
        .kvr-panel {
          margin-top: 0.8rem;
          padding: 0.75rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          display: flex;
          flex-direction: column;
          gap: 0.48rem;
        }
        .kvr-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .kvr-panel-title {
          font-size: 0.83rem;
          font-weight: 700;
          color: var(--ink);
        }
        .kvr-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.71rem;
          color: var(--muted);
        }
        .kvr-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .kvr-footer-grid {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.5rem;
          padding-top: 0.2rem;
        }
        .kvr-mini-stat {
          padding: 0.45rem 0.6rem;
          border-radius: 7px;
          background: var(--paper);
          border: 1px solid var(--line);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .kvr-mini-stat strong {
          display: block;
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.82rem;
          color: var(--ink);
          margin-top: 0.1rem;
        }
        @media (max-width: 780px) {
          .kvr-controls {
            grid-template-columns: 1fr;
          }
          .kvr-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .kvr-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .kvr-footer-grid {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      {/* Cabeçalho: presets de modelo + reset */}
      <div className="kvr-header">
        <div className="kvr-btn-group" role="group" aria-label="Arquitetura do modelo">
          <span className="kvr-group-label">Arquitetura:</span>
          {(['7b_gqa', '7b_mha', '70b_gqa'] as const).map((presetKey) => {
            const m = MODEL_ARCHITECTURES[presetKey];
            return (
              <button
                key={presetKey}
                type="button"
                className="kvr-btn"
                data-active={modelPreset === presetKey ? 'true' : 'false'}
                aria-pressed={modelPreset === presetKey}
                onClick={() => setModelPreset(presetKey)}
              >
                {m.label}
              </button>
            );
          })}
        </div>
        <button
          type="button"
          className="kvr-btn kvr-btn--reset"
          onClick={handleReset}
          aria-label="Restaurar configuração padrão do laboratório"
        >
          Restaurar padrão
        </button>
      </div>

      {/* Controles: Contexto T, Lote B e Precisão */}
      <div className="kvr-controls">
        <div className="kvr-control-box">
          <div className="kvr-control-top">
            <label htmlFor={`${uid}-ctx`} className="kvr-control-label">
              Contexto T (tokens)
            </label>
            <span className="kvr-pill">{formatIntPt(data.contextLen)}</span>
          </div>
          <input
            id={`${uid}-ctx`}
            type="range"
            className="kvr-range"
            min={LOG2_T_MIN}
            max={LOG2_T_MAX}
            step={0.05}
            value={log2T}
            aria-label={`Comprimento de contexto T em tokens, atual ${formatIntPt(data.contextLen)}`}
            onChange={(e) => {
              const exp = parseFloat(e.target.value);
              const val = Math.max(512, Math.min(131072, Math.round(Math.pow(2, exp) / 64) * 64));
              setContextLen(val);
            }}
          />
          <div className="kvr-shortcuts" role="group" aria-label="Atalhos de comprimento de contexto">
            {CONTEXT_SHORTCUTS.map((sc) => (
              <button
                key={sc.value}
                type="button"
                className="kvr-chip"
                data-active={data.contextLen === sc.value ? 'true' : 'false'}
                aria-pressed={data.contextLen === sc.value}
                onClick={() => setContextLen(sc.value)}
              >
                {sc.label}
              </button>
            ))}
          </div>
        </div>

        <div className="kvr-control-box">
          <div className="kvr-control-top">
            <label htmlFor={`${uid}-batch`} className="kvr-control-label">
              Tamanho do lote B
            </label>
            <span className="kvr-pill">B = {formatIntPt(data.batchSize)}</span>
          </div>
          <input
            id={`${uid}-batch`}
            type="range"
            className="kvr-range"
            min={LOG2_B_MIN}
            max={LOG2_B_MAX}
            step={0.02}
            value={log2B}
            aria-label={`Tamanho do lote B de sequências simultâneas, atual ${formatIntPt(data.batchSize)}`}
            onChange={(e) => {
              const exp = parseFloat(e.target.value);
              const val = Math.max(1, Math.min(512, Math.round(Math.pow(2, exp))));
              setBatchSize(val);
            }}
          />
          <div className="kvr-shortcuts" role="group" aria-label="Atalhos de tamanho de lote">
            {BATCH_SHORTCUTS.map((bVal) => (
              <button
                key={bVal}
                type="button"
                className="kvr-chip"
                data-active={data.batchSize === bVal ? 'true' : 'false'}
                aria-pressed={data.batchSize === bVal}
                onClick={() => setBatchSize(bVal)}
              >
                {bVal}
              </button>
            ))}
          </div>
        </div>

        <div className="kvr-control-box">
          <div className="kvr-control-top">
            <span className="kvr-control-label">Precisão (pesos e KV)</span>
            <span className="kvr-pill">{precisionLabel}</span>
          </div>
          <div className="kvr-prec-grid" role="group" aria-label="Seletor de precisão numérica">
            {PRECISION_OPTIONS.map((opt) => (
              <button
                key={opt.label}
                type="button"
                className="kvr-prec-btn"
                data-active={Math.abs(data.bytesPerElem - opt.bytes) < 1e-6 ? 'true' : 'false'}
                aria-pressed={Math.abs(data.bytesPerElem - opt.bytes) < 1e-6}
                onClick={() => setBytesPerElem(opt.bytes)}
              >
                <span className="kvr-prec-main">{opt.label}</span>
                <span className="kvr-prec-sub">{opt.sub}</span>
              </button>
            ))}
          </div>
          <p className="kvr-hint" style={{ margin: 0 }}>
            L = {data.arch.layers}, H = {data.arch.numHeads}, H_kv = {data.arch.numKvHeads}, d_k ={' '}
            {data.arch.headDim} ({formatPt(data.kvKiBPerToken, 1)} KiB/token).
          </p>
        </div>
      </div>

      {/* Banner de diagnóstico (inclui alerta explícito de estouro de VRAM) */}
      <div
        className={`kvr-banner ${
          statusBanner.tone === 'danger'
            ? 'kvr-banner--danger'
            : statusBanner.tone === 'ok'
              ? 'kvr-banner--ok'
              : ''
        }`}
        role="status"
        aria-live="polite"
      >
        <strong>{statusBanner.title}</strong> {statusBanner.body}
      </div>

      {/* KPIs principais */}
      <div className="kvr-metrics">
        <div className="kvr-metric">
          <div className="kvr-metric-label">Memória de pesos</div>
          <div className="kvr-metric-value">{formatPt(data.weightsGiB, 2)} GiB</div>
          <div className="kvr-metric-sub">
            N = {formatPt(data.arch.totalParams / 1e9, 2)} B params
          </div>
        </div>

        <div className="kvr-metric">
          <div className="kvr-metric-label">Memória do KV cache</div>
          <div
            className={`kvr-metric-value ${
              data.kvGiB > data.weightsGiB ? 'kvr-metric-value--warn' : ''
            }`}
          >
            {formatPt(data.kvGiB, 2)} GiB
          </div>
          <div className="kvr-metric-sub">
            {formatPt(data.kvKiBPerToken, 1)} KiB/tok × {formatIntPt(data.batchSize)} ×{' '}
            {formatContextShort(data.contextLen)}
          </div>
        </div>

        <div className="kvr-metric">
          <div className="kvr-metric-label">Intensidade (Prefill)</div>
          <div className="kvr-metric-value kvr-metric-value--ok">
            {data.prefillIntensity >= 1000
              ? `${formatIntPt(data.prefillIntensity)} FLOPs/B`
              : `${formatPt(data.prefillIntensity, 1)} FLOPs/B`}
          </div>
          <div className="kvr-metric-sub">
            {formatPt(data.prefillAttainableTflops, 0)} TFLOP/s (
            {data.prefillComputeBound ? 'compute-bound' : 'banda HBM'})
          </div>
        </div>

        <div className="kvr-metric">
          <div className="kvr-metric-label">Intensidade (Decode)</div>
          <div
            className={`kvr-metric-value ${
              data.decodeComputeBound ? 'kvr-metric-value--ok' : 'kvr-metric-value--warn'
            }`}
          >
            {formatPt(data.decodeIntensity, 1)} FLOPs/B
          </div>
          <div className="kvr-metric-sub">
            {formatPt(data.decodeAttainableTflops, 1)} TFLOP/s (
            {data.decodeComputeBound ? 'compute-bound' : 'banda HBM'})
          </div>
        </div>
      </div>

      {/* Barra empilhada de orçamento de VRAM (80 GiB HBM3) */}
      <div className="kvr-vram-card">
        <div className="kvr-vram-head">
          <span className="kvr-vram-title">
            Orçamento de VRAM frente a 1× {GPU_H100_SPEC.name}
          </span>
          <span
            className={`kvr-vram-meta ${data.exceedsVram ? 'kvr-vram-meta--danger' : ''}`}
          >
            {formatPt(data.totalVramGiB, 2)} / 80,00 GiB ({formatPt(data.vramUtilizationPct, 1)}%)
            {data.exceedsVram ? ' — EXCEDE VRAM!' : ''}
          </span>
        </div>

        <div
          className="kvr-bar-track"
          role="img"
          aria-label={`Uso total de memória: ${formatPt(data.weightsGiB, 2)} GiB de pesos e ${formatPt(data.kvGiB, 2)} GiB de KV cache, totalizando ${formatPt(data.totalVramGiB, 2)} GiB de 80 GiB disponíveis.`}
        >
          <div
            className="kvr-bar-seg"
            style={{
              width: `${Math.min(100, weightsBarPct)}%`,
              background: 'var(--chart-1, #006ba4)',
            }}
            title={`Pesos: ${formatPt(data.weightsGiB, 2)} GiB`}
          />
          <div
            className="kvr-bar-seg"
            style={{
              width: `${Math.min(100 - Math.min(100, weightsBarPct), kvBarPct)}%`,
              background: data.exceedsVram
                ? 'var(--danger, #9b2c2c)'
                : 'var(--chart-2, #b85000)',
            }}
            title={`KV cache: ${formatPt(data.kvGiB, 2)} GiB`}
          />
          {data.exceedsVram && (
            <div
              className="kvr-bar-limit"
              style={{ left: `${vramLimitPct}%` }}
              title="Limite físico de 80 GiB HBM3"
            />
          )}
        </div>

        <div className="kvr-legend">
          <span className="kvr-legend-item">
            <span className="kvr-swatch" style={{ background: 'var(--chart-1, #006ba4)' }} />
            Pesos: {formatPt(data.weightsGiB, 2)} GiB
          </span>
          <span className="kvr-legend-item">
            <span
              className="kvr-swatch"
              style={{
                background: data.exceedsVram
                  ? 'var(--danger, #9b2c2c)'
                  : 'var(--chart-2, #b85000)',
              }}
            />
            KV cache: {formatPt(data.kvGiB, 2)} GiB
          </span>
          <span className="kvr-legend-item">
            Lote máximo em 80 GiB (T = {formatContextShort(data.contextLen)}):{' '}
            <strong>{formatIntPt(data.maxBatchInVram)}</strong>
          </span>
        </div>
      </div>

      {/* Gráfico SVG Log-Log do Modelo Roofline */}
      <div className="kvr-panel">
        <div className="kvr-panel-head">
          <span className="kvr-panel-title">
            Modelo Roofline (escala log–log): Prefill vs. Decode
          </span>
          <span className="kvr-panel-sub">
            Pico: 989 TFLOP/s · HBM: 3,35 TB/s · Joelho: 295,2 FLOPs/B
          </span>
        </div>

        <svg
          className="kvr-svg"
          viewBox={`0 0 ${svgW} ${svgH}`}
          role="img"
          aria-label={`Gráfico log-log do modelo Roofline da H100 com pico de 989 TFLOP/s, banda de 3,35 TB/s e joelho em 295,2 FLOPs por byte. Decode está em ${formatPt(data.decodeIntensity, 1)} FLOPs por byte (${formatPt(data.decodeAttainableTflops, 1)} TFLOP/s) e Prefill está em ${formatPt(data.prefillIntensity, 1)} FLOPs por byte (${formatPt(data.prefillAttainableTflops, 0)} TFLOP/s).`}
        >
          {/* Área sombreada abaixo da envoltória Roofline */}
          <path d={rooflineAreaPath} fill="var(--accent-soft)" opacity="0.45" />

          {/* Grade horizontal (TFLOP/s, log) */}
          {yTicks.map((tick) => {
            const y = mapY(tick);
            return (
              <g key={`yt-${tick}`}>
                <line
                  x1={padL}
                  y1={y}
                  x2={svgW - padR}
                  y2={y}
                  stroke="var(--line)"
                  strokeWidth="0.85"
                />
                <text
                  x={padL - 7}
                  y={y + 3.5}
                  textAnchor="end"
                  fontSize="9.5"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {tick === 1000 ? '1k' : tick}
                </text>
              </g>
            );
          })}

          {/* Grade vertical (FLOPs/B, log) */}
          {xTicks.map((tick) => {
            const x = mapX(tick);
            return (
              <g key={`xt-${tick}`}>
                <line
                  x1={x}
                  y1={padT}
                  x2={x}
                  y2={svgH - padB}
                  stroke="var(--line)"
                  strokeWidth="0.8"
                  strokeDasharray="2 3"
                />
                <text
                  x={x}
                  y={svgH - padB + 15}
                  textAnchor="middle"
                  fontSize="9.5"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {tick >= 1000 ? `${tick / 1000}k` : tick}
                </text>
              </g>
            );
          })}

          {/* Eixos principais */}
          <line
            x1={padL}
            y1={padT}
            x2={padL}
            y2={svgH - padB}
            stroke="var(--border-strong)"
            strokeWidth="1.2"
          />
          <line
            x1={padL}
            y1={svgH - padB}
            x2={svgW - padR}
            y2={svgH - padB}
            stroke="var(--border-strong)"
            strokeWidth="1.2"
          />

          {/* Linha guia vertical do joelho Roofline (295,2 FLOPs/B) */}
          <line
            x1={ridgeX}
            y1={peakY}
            x2={ridgeX}
            y2={svgH - padB}
            stroke="var(--border-strong)"
            strokeWidth="1.2"
            strokeDasharray="4 3"
          />
          <circle
            cx={ridgeX}
            cy={peakY}
            r="4"
            fill="var(--ink)"
            stroke="var(--paper)"
            strokeWidth="1.4"
          />
          <text
            x={ridgeX}
            y={peakY - 8}
            textAnchor="middle"
            fontSize="9.3"
            fontWeight="700"
            fill="var(--ink)"
            fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
          >
            Joelho: 295 FLOPs/B · 989 TFLOP/s
          </text>

          {/* Rótulos diretos das duas regiões (zero split-attention) */}
          <text
            x={padL + 8}
            y={padT + 14}
            fontSize="9.4"
            fontWeight="600"
            fill="var(--muted)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            ← Memory-bound (3,35 TB/s)
          </text>
          <text
            x={svgW - padR - 6}
            y={svgH - padB - 10}
            textAnchor="end"
            fontSize="9.4"
            fontWeight="600"
            fill="var(--muted)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Compute-bound (989 TFLOP/s) →
          </text>

          {/* Envoltória Roofline */}
          <path
            d={rooflinePath}
            fill="none"
            stroke="var(--chart-1, #006ba4)"
            strokeWidth="2.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {/* Linhas de projeção dos dois pontos móveis */}
          <line
            x1={decX}
            y1={decY}
            x2={decX}
            y2={svgH - padB}
            stroke="var(--chart-2, #b85000)"
            strokeWidth="1.15"
            strokeDasharray="3 2.5"
          />
          <line
            x1={preX}
            y1={preY}
            x2={preX}
            y2={svgH - padB}
            stroke="var(--chart-3, #007556)"
            strokeWidth="1.15"
            strokeDasharray="3 2.5"
          />

          {/* Ponto móvel: Decode (círculo laranja/âmbar) */}
          <circle
            cx={decX}
            cy={decY}
            r="6.5"
            fill="var(--chart-2, #b85000)"
            stroke="var(--paper)"
            strokeWidth="1.8"
          />
          <g>
            <rect
              x={decPillX}
              y={decPillY}
              width={decPillW}
              height={19}
              rx="4"
              fill="var(--paper)"
              stroke="var(--chart-2, #b85000)"
              strokeWidth="1.2"
            />
            <text
              x={decPillX + decPillW / 2}
              y={decPillY + 13}
              textAnchor="middle"
              fontSize="9.1"
              fontWeight="700"
              fill="var(--chart-2, #b85000)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Decode: {formatPt(data.decodeIntensity, 1)} F/B
            </text>
          </g>

          {/* Ponto móvel: Prefill (losango verde-azulado/menta) */}
          <polygon
            points={`${preX},${preY - 7} ${preX + 7},${preY} ${preX},${preY + 7} ${preX - 7},${preY}`}
            fill="var(--chart-3, #007556)"
            stroke="var(--paper)"
            strokeWidth="1.8"
          />
          <g>
            <rect
              x={prePillX}
              y={prePillY}
              width={prePillW}
              height={19}
              rx="4"
              fill="var(--paper)"
              stroke="var(--chart-3, #007556)"
              strokeWidth="1.2"
            />
            <text
              x={prePillX + prePillW / 2}
              y={prePillY + 13}
              textAnchor="middle"
              fontSize="9.1"
              fontWeight="700"
              fill="var(--chart-3, #007556)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Prefill:{' '}
              {data.prefillIntensity >= 1000
                ? `${formatPt(data.prefillIntensity / 1000, 1)}k`
                : formatPt(data.prefillIntensity, 0)}{' '}
              F/B
            </text>
          </g>

          {/* Títulos dos eixos */}
          <text
            x={padL + plotW / 2}
            y={svgH - 10}
            textAnchor="middle"
            fontSize="10.2"
            fontWeight="600"
            fill="var(--ink)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Intensidade aritmética I (FLOPs / byte, escala log)
          </text>
          <text
            x={15}
            y={padT + plotH / 2}
            textAnchor="middle"
            fontSize="10.2"
            fontWeight="600"
            fill="var(--ink)"
            transform={`rotate(-90, 15, ${padT + plotH / 2})`}
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Desempenho atingível (TFLOP/s, log)
          </text>
        </svg>

        <div className="kvr-footer-grid">
          <div className="kvr-mini-stat">
            TTFT estimado (lote B)
            <strong>
              {data.ttftMs >= 1000
                ? `${formatPt(data.ttftMs / 1000, 2)} s`
                : `${formatPt(data.ttftMs, 1)} ms`}
            </strong>
          </div>
          <div className="kvr-mini-stat">
            TPOT estimado (1 passo)
            <strong>{formatPt(data.tpotMs, 2)} ms/tok</strong>
          </div>
          <div className="kvr-mini-stat">
            Vazão teórica / lote crítico B*
            <strong>
              {formatIntPt(data.decodeTokensPerSec)} tok/s · B* ≈ {data.criticalBatchApprox}
            </strong>
          </div>
        </div>
      </div>
    </div>
  );
}

export const kvCacheRooflineLabWidget: WidgetDefinition<KvCacheRooflineProps> = {
  id: 'kv-cache-roofline-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Memória de KV cache e análise Roofline (Prefill vs. Decode)',
  propsSchema: kvCacheRooflinePropsSchema,
  defaultProps: KV_CACHE_ROOFLINE_DEFAULT_PROPS,
  Component: KvCacheRooflineLabComponent,
};

export default kvCacheRooflineLabWidget;
