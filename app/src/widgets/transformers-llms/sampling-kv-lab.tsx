import { type JSX, useMemo, useState } from 'react';
import { z } from 'zod';
import {
  CHART_COLORS,
  CHART_DASH_PATTERNS,
  ControlsGrid,
  KpiCard,
  KpiStrip,
  type LabPresetItem,
  LabShell,
  ParamSlider,
  RegimeBanner,
  type RegimeTone,
  SVG_TOKENS,
  SvgPlotFrame,
  VizPanel,
  clamp,
  formatIntPt,
  formatPctPt,
  formatPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

/* ==========================================================================
   Constantes congeladas — Amostragem e Física de Inferência (Lumen-7B / H100)
   ========================================================================== */

export const ATTENTION_TYPES = ['mha', 'gqa8', 'mqa'] as const;
export type AttentionType = (typeof ATTENTION_TYPES)[number];

export const attentionTypeSchema = z.enum(ATTENTION_TYPES);

export const TEMP_MIN = 0.1;
export const TEMP_MAX = 2.0;
export const TOP_K_MIN = 1;
export const TOP_K_MAX = 8;
export const TOP_P_MIN = 0.1;
export const TOP_P_MAX = 1.0;
export const MIN_P_MIN = 0.0;
export const MIN_P_MAX = 0.5;
export const BATCH_MIN = 1;
export const BATCH_MAX = 512;
export const CONTEXT_MIN = 256;
export const CONTEXT_MAX = 32768;

/** Contrato congelado em SPEC.md § 6.2 (Zod .strict()). */
export const samplingKvLabPropsSchema = z
  .object({
    temperature: z.number().finite().min(TEMP_MIN).max(TEMP_MAX).optional(),
    topK: z.number().int().min(TOP_K_MIN).max(TOP_K_MAX).optional(),
    topP: z.number().finite().min(TOP_P_MIN).max(TOP_P_MAX).optional(),
    minP: z.number().finite().min(MIN_P_MIN).max(MIN_P_MAX).optional(),
    batchSize: z.number().int().min(BATCH_MIN).max(BATCH_MAX).optional(),
    contextLen: z.number().int().min(CONTEXT_MIN).max(CONTEXT_MAX).optional(),
    attentionType: attentionTypeSchema.optional(),
  })
  .strict();

export type SamplingKvLabProps = z.infer<typeof samplingKvLabPropsSchema>;

export const DEFAULT_SAMPLING_KV_PROPS: SamplingKvLabProps = {
  temperature: 0.8,
  topK: 6,
  topP: 0.9,
  minP: 0.05,
  batchSize: 16,
  contextLen: 8192,
  attentionType: 'gqa8',
};

/** Especificação congelada do Lumen-7B (cap07 / cap09 / cap14, untied, BF16). */
export const LUMEN_7B_LAYERS = 32;
export const LUMEN_7B_HEADS = 32;
export const LUMEN_7B_HEAD_DIM = 128;
export const LUMEN_7B_PSI = 5_939_400_704;
export const BF16_BYTES = 2;
export const BYTES_PER_GIB = 1024 ** 3;
export const LUMEN_7B_WEIGHTS_BYTES = LUMEN_7B_PSI * BF16_BYTES;
export const LUMEN_7B_WEIGHTS_GIB = LUMEN_7B_WEIGHTS_BYTES / BYTES_PER_GIB;

/** Hardware de referência: NVIDIA H100 SXM5 80 GiB (BF16 Tensor Core / HBM3). */
export const H100_PEAK_FLOPS = 989e12;
export const H100_HBM_BW = 3.35e12;
export const H100_VRAM_GIB = 80;
export const H100_VRAM_BYTES = H100_VRAM_GIB * BYTES_PER_GIB;
export const H100_RIDGE_POINT = H100_PEAK_FLOPS / H100_HBM_BW;
export const LUMEN_7B_COMPUTE_CEILING_TOKS = H100_PEAK_FLOPS / (2 * LUMEN_7B_PSI);

export interface AttentionSpec {
  id: AttentionType;
  label: string;
  shortLabel: string;
  nKv: number;
  compressionVsMha: number;
  color: string;
  dash: string | undefined;
}

export const ATTENTION_SPECS: Readonly<Record<AttentionType, AttentionSpec>> = {
  mha: {
    id: 'mha',
    label: 'MHA (32 cabeças KV)',
    shortLabel: 'MHA',
    nKv: 32,
    compressionVsMha: 1,
    color: CHART_COLORS[1],
    dash: CHART_DASH_PATTERNS[1],
  },
  gqa8: {
    id: 'gqa8',
    label: 'GQA-8 (8 cabeças KV)',
    shortLabel: 'GQA-8',
    nKv: 8,
    compressionVsMha: 4,
    color: CHART_COLORS[0],
    dash: CHART_DASH_PATTERNS[0],
  },
  mqa: {
    id: 'mqa',
    label: 'MQA (1 cabeça KV)',
    shortLabel: 'MQA',
    nKv: 1,
    compressionVsMha: 32,
    color: CHART_COLORS[2],
    dash: CHART_DASH_PATTERNS[2],
  },
};

/* ==========================================================================
   Parte 1 — Modelo Matemático de Amostragem (8 tokens candidatos PT-BR)
   ========================================================================== */

export const DISTRIBUTION_PRESET_IDS = ['confiante', 'ambiguo', 'cauda-longa'] as const;
export type DistributionPresetId = (typeof DISTRIBUTION_PRESET_IDS)[number];

export interface TokenCandidate {
  token: string;
  logit: number;
}

export interface DistributionPresetDefinition {
  id: DistributionPresetId;
  label: string;
  prompt: string;
  description: string;
  candidates: readonly TokenCandidate[];
}

export const DISTRIBUTION_PRESETS: readonly DistributionPresetDefinition[] = [
  {
    id: 'confiante',
    label: 'Confiante',
    prompt: '“A capital do Brasil é ___”',
    description:
      'Pico acentuado em um único token factual: ideal para ver como min-p poda a cauda agressivamente sem precisar reduzir top-p.',
    candidates: [
      { token: 'Brasília', logit: 4.4 },
      { token: 'uma', logit: 2.2 },
      { token: 'hoje', logit: 1.3 },
      { token: 'conhecida', logit: 0.8 },
      { token: 'famosa', logit: 0.35 },
      { token: 'sede', logit: -0.15 },
      { token: 'palco', logit: -0.6 },
      { token: 'onde', logit: -1.1 },
    ],
  },
  {
    id: 'ambiguo',
    label: 'Ambíguo',
    prompt: '“O modelo gerou uma resposta ___”',
    description:
      'Cinco continuações plausíveis disputam probabilidade antes da queda para tokens ruidosos da cauda.',
    candidates: [
      { token: 'precisa', logit: 2.8 },
      { token: 'clara', logit: 2.65 },
      { token: 'incorreta', logit: 2.4 },
      { token: 'detalhada', logit: 2.15 },
      { token: 'concisa', logit: 1.85 },
      { token: 'estranha', logit: 1.1 },
      { token: 'vazia', logit: 0.2 },
      { token: 'azul', logit: -1.2 },
    ],
  },
  {
    id: 'cauda-longa',
    label: 'Cauda longa',
    prompt: '“Na próxima etapa, podemos explorar ___”',
    description:
      'Distribuição dispersa com massa espalhada por muitos termos técnicos: destaca a diferença entre top-k fixo e núcleo adaptativo (top-p).',
    candidates: [
      { token: 'otimização', logit: 2.5 },
      { token: 'quantização', logit: 1.75 },
      { token: 'alinhamento', logit: 1.58 },
      { token: 'avaliação', logit: 1.44 },
      { token: 'destilação', logit: 1.32 },
      { token: 'poda', logit: 1.2 },
      { token: 'latência', logit: 1.08 },
      { token: 'memória', logit: 0.95 },
    ],
  },
] as const;

export function getDistributionPreset(id: DistributionPresetId): DistributionPresetDefinition {
  return DISTRIBUTION_PRESETS.find((item) => item.id === id) ?? DISTRIBUTION_PRESETS[1];
}

export type FilterReason = 'top-k' | 'top-p' | 'min-p';

export interface EvaluatedToken {
  rank: number;
  token: string;
  logit: number;
  rawProb: number;
  cumRawProbBefore: number;
  cumRawProbAfter: number;
  kept: boolean;
  prunedBy: readonly FilterReason[];
  finalProb: number;
}

export interface SamplingSimulationParams {
  candidates: readonly TokenCandidate[];
  temperature: number;
  topK: number;
  topP: number;
  minP: number;
}

export interface SamplingSimulationResult {
  tokens: readonly EvaluatedToken[];
  rawEntropyBits: number;
  truncatedEntropyBits: number;
  entropyDeltaBits: number;
  activeCount: number;
  totalCount: number;
  rawMaxProb: number;
  finalMaxProb: number;
  keptMassBeforeRenorm: number;
  minPThreshold: number;
}

/** Entropia de Shannon em bits: H(p) = −∑ p_i log₂(p_i). */
export function shannonEntropyBits(probs: readonly number[]): number {
  let h = 0;
  for (const p of probs) {
    if (p > 0) {
      h -= p * Math.log2(p);
    }
  }
  return Math.max(0, h);
}

/** Softmax numericamente estável com temperatura τ > 0. */
export function softmaxWithTemperature(logits: readonly number[], temperature: number): number[] {
  const safeTemp = Math.max(1e-6, temperature);
  const scaled = logits.map((z) => z / safeTemp);
  const maxVal = Math.max(...scaled);
  const exps = scaled.map((z) => Math.exp(z - maxVal));
  const sumExp = exps.reduce((acc, v) => acc + v, 0);
  return exps.map((e) => e / sumExp);
}

/**
 * Executa a cadeia completa de amostragem:
 * 1) Escalonamento por temperatura τ e softmax estável;
 * 2) Ordenação decrescente por probabilidade;
 * 3) Avaliação dos filtros top-k, top-p (núcleo) e min-p (sempre preservando rank 1);
 * 4) Renormalização exata sobre o suporte ativo e cálculo de entropia em bits.
 */
export function simulateSampling(params: SamplingSimulationParams): SamplingSimulationResult {
  const sorted = [...params.candidates].sort((a, b) => b.logit - a.logit);
  const rawProbs = softmaxWithTemperature(
    sorted.map((c) => c.logit),
    params.temperature,
  );
  const rawMaxProb = rawProbs[0] ?? 0;
  const minPThreshold = params.minP * rawMaxProb;
  const eps = 1e-12;

  let cumProb = 0;
  const preliminary = sorted.map((cand, idx) => {
    const rank = idx + 1;
    const rawProb = rawProbs[idx] ?? 0;
    const cumRawProbBefore = cumProb;
    cumProb += rawProb;
    const cumRawProbAfter = cumProb;

    const prunedBy: FilterReason[] = [];
    if (rank > params.topK) {
      prunedBy.push('top-k');
    }
    if (rank > 1 && params.topP < 1 - eps && cumRawProbBefore >= params.topP - eps) {
      prunedBy.push('top-p');
    }
    if (rank > 1 && params.minP > 0 && rawProb < minPThreshold - eps) {
      prunedBy.push('min-p');
    }

    return {
      rank,
      token: cand.token,
      logit: cand.logit,
      rawProb,
      cumRawProbBefore,
      cumRawProbAfter,
      kept: prunedBy.length === 0,
      prunedBy,
    };
  });

  const keptMassBeforeRenorm = preliminary.reduce(
    (acc, item) => (item.kept ? acc + item.rawProb : acc),
    0,
  );
  const normDenom = keptMassBeforeRenorm > 0 ? keptMassBeforeRenorm : 1;

  const tokens: EvaluatedToken[] = preliminary.map((item) => ({
    ...item,
    finalProb: item.kept ? item.rawProb / normDenom : 0,
  }));

  const rawEntropyBits = shannonEntropyBits(rawProbs);
  const truncatedEntropyBits = shannonEntropyBits(tokens.map((t) => t.finalProb));
  const activeCount = tokens.filter((t) => t.kept).length;
  const finalMaxProb = tokens[0]?.finalProb ?? 0;

  return {
    tokens,
    rawEntropyBits,
    truncatedEntropyBits,
    entropyDeltaBits: truncatedEntropyBits - rawEntropyBits,
    activeCount,
    totalCount: tokens.length,
    rawMaxProb,
    finalMaxProb,
    keptMassBeforeRenorm,
    minPThreshold,
  };
}

/* ==========================================================================
   Parte 2 — Física do KV Cache & Roofline (Lumen-7B em H100 SXM5)
   ========================================================================== */

export type KvRegime = 'memory-bound' | 'compute-bound' | 'oom';

export interface KvRooflineParams {
  attentionType: AttentionType;
  batchSize: number;
  contextLen: number;
}

export interface KvRooflineMetrics {
  attentionType: AttentionType;
  nKv: number;
  batchSize: number;
  contextLen: number;
  kvBytesPerSeq: number;
  kvCacheBytes: number;
  kvCacheGib: number;
  weightsGib: number;
  totalVramBytes: number;
  totalVramGib: number;
  vramUtilization: number;
  isOom: boolean;
  maxBatchBeforeOom: number;
  flopsPerStep: number;
  bytesMovedPerStep: number;
  arithmeticIntensity: number;
  ridgePoint: number;
  memoryTimeMs: number;
  computeTimeMs: number;
  tpotMs: number;
  throughputTokPerSec: number;
  regime: KvRegime;
}

/**
 * Calcula a memória exata do KV cache em BF16:
 * M_KV = 2 · L · n_kv · d_k · T · B · 2 bytes (L = 32, d_k = 128).
 */
export function computeKvCacheBytes(
  attentionType: AttentionType,
  batchSize: number,
  contextLen: number,
): number {
  const nKv = ATTENTION_SPECS[attentionType].nKv;
  return 2 * LUMEN_7B_LAYERS * nKv * LUMEN_7B_HEAD_DIM * contextLen * batchSize * BF16_BYTES;
}

/**
 * Calcula métricas exatas do KV cache e modelo roofline para o decode do Lumen-7B em H100 SXM5:
 * - I_decode = (2 Ψ B) / (2 Ψ + M_KV)
 * - TPOT mínimo teórico = max((2Ψ + M_KV)/BW, (2ΨB)/P_pico)
 * - Vazão total = B / TPOT_s
 */
export function computeKvRooflineMetrics(params: KvRooflineParams): KvRooflineMetrics {
  const spec = ATTENTION_SPECS[params.attentionType];
  const kvBytesPerSeq = computeKvCacheBytes(params.attentionType, 1, params.contextLen);
  const kvCacheBytes = kvBytesPerSeq * params.batchSize;
  const kvCacheGib = kvCacheBytes / BYTES_PER_GIB;
  const weightsGib = LUMEN_7B_WEIGHTS_GIB;
  const totalVramBytes = LUMEN_7B_WEIGHTS_BYTES + kvCacheBytes;
  const totalVramGib = totalVramBytes / BYTES_PER_GIB;
  const vramUtilization = totalVramGib / H100_VRAM_GIB;
  const isOom = totalVramGib > H100_VRAM_GIB + 1e-9;

  const availableForKvBytes = Math.max(0, H100_VRAM_BYTES - LUMEN_7B_WEIGHTS_BYTES);
  const maxBatchBeforeOom = Math.floor(availableForKvBytes / kvBytesPerSeq);

  const flopsPerStep = 2 * LUMEN_7B_PSI * params.batchSize;
  const bytesMovedPerStep = LUMEN_7B_WEIGHTS_BYTES + kvCacheBytes;
  const arithmeticIntensity = flopsPerStep / bytesMovedPerStep;

  const memoryTimeSec = bytesMovedPerStep / H100_HBM_BW;
  const computeTimeSec = flopsPerStep / H100_PEAK_FLOPS;
  const tpotSec = Math.max(memoryTimeSec, computeTimeSec);
  const tpotMs = tpotSec * 1000;
  const throughputTokPerSec = params.batchSize / tpotSec;

  const regime: KvRegime = isOom
    ? 'oom'
    : arithmeticIntensity >= H100_RIDGE_POINT
      ? 'compute-bound'
      : 'memory-bound';

  return {
    attentionType: params.attentionType,
    nKv: spec.nKv,
    batchSize: params.batchSize,
    contextLen: params.contextLen,
    kvBytesPerSeq,
    kvCacheBytes,
    kvCacheGib,
    weightsGib,
    totalVramBytes,
    totalVramGib,
    vramUtilization,
    isOom,
    maxBatchBeforeOom,
    flopsPerStep,
    bytesMovedPerStep,
    arithmeticIntensity,
    ridgePoint: H100_RIDGE_POINT,
    memoryTimeMs: memoryTimeSec * 1000,
    computeTimeMs: computeTimeSec * 1000,
    tpotMs,
    throughputTokPerSec,
    regime,
  };
}

export interface ThroughputSeriesPoint {
  batchSize: number;
  throughputTokPerSec: number;
  arithmeticIntensity: number;
  isOom: boolean;
}

export interface ThroughputSeries {
  attentionType: AttentionType;
  maxBatchBeforeOom: number;
  feasiblePoints: readonly ThroughputSeriesPoint[];
  oomCutoffPoint: ThroughputSeriesPoint | null;
}

/** Gera pontos da curva de vazão (tokens/s) vs. lote B ∈ [1, BATCH_MAX] para MHA, GQA-8 e MQA. */
export function buildThroughputComparisonSeries(
  contextLen: number,
  maxBatch: number = BATCH_MAX,
): readonly ThroughputSeries[] {
  const sampleGrid: number[] = [];
  for (let b = 1; b <= Math.min(32, maxBatch); b += 1) {
    sampleGrid.push(b);
  }
  for (let b = 36; b <= maxBatch; b += 4) {
    sampleGrid.push(b);
  }
  if (sampleGrid[sampleGrid.length - 1] !== maxBatch) {
    sampleGrid.push(maxBatch);
  }

  return ATTENTION_TYPES.map((attentionType) => {
    const firstMetrics = computeKvRooflineMetrics({
      attentionType,
      batchSize: 1,
      contextLen,
    });
    const maxFeasible = Math.min(maxBatch, firstMetrics.maxBatchBeforeOom);
    const feasiblePoints: ThroughputSeriesPoint[] = [];

    for (const b of sampleGrid) {
      if (b > maxFeasible) break;
      const m = computeKvRooflineMetrics({ attentionType, batchSize: b, contextLen });
      feasiblePoints.push({
        batchSize: b,
        throughputTokPerSec: m.throughputTokPerSec,
        arithmeticIntensity: m.arithmeticIntensity,
        isOom: m.isOom,
      });
    }

    if (
      maxFeasible >= 1 &&
      (feasiblePoints.length === 0 ||
        feasiblePoints[feasiblePoints.length - 1].batchSize !== maxFeasible)
    ) {
      const mLast = computeKvRooflineMetrics({
        attentionType,
        batchSize: maxFeasible,
        contextLen,
      });
      feasiblePoints.push({
        batchSize: maxFeasible,
        throughputTokPerSec: mLast.throughputTokPerSec,
        arithmeticIntensity: mLast.arithmeticIntensity,
        isOom: mLast.isOom,
      });
    }

    const oomCutoffPoint =
      firstMetrics.maxBatchBeforeOom < maxBatch && feasiblePoints.length > 0
        ? feasiblePoints[feasiblePoints.length - 1]
        : null;

    return {
      attentionType,
      maxBatchBeforeOom: firstMetrics.maxBatchBeforeOom,
      feasiblePoints,
      oomCutoffPoint,
    };
  });
}

/* ==========================================================================
   Estado, Cenários Pedagógicos e Formatação
   ========================================================================== */

export type LabTabId = 'sampling' | 'kv-roofline';

export interface SamplingKvState {
  temperature: number;
  topK: number;
  topP: number;
  minP: number;
  batchSize: number;
  contextLen: number;
  attentionType: AttentionType;
}

export function resolveInitialSamplingKvState(props: SamplingKvLabProps): SamplingKvState {
  return {
    temperature: props.temperature ?? DEFAULT_SAMPLING_KV_PROPS.temperature ?? 0.8,
    topK: props.topK ?? DEFAULT_SAMPLING_KV_PROPS.topK ?? 6,
    topP: props.topP ?? DEFAULT_SAMPLING_KV_PROPS.topP ?? 0.9,
    minP: props.minP ?? DEFAULT_SAMPLING_KV_PROPS.minP ?? 0.05,
    batchSize: props.batchSize ?? DEFAULT_SAMPLING_KV_PROPS.batchSize ?? 16,
    contextLen: props.contextLen ?? DEFAULT_SAMPLING_KV_PROPS.contextLen ?? 8192,
    attentionType: props.attentionType ?? DEFAULT_SAMPLING_KV_PROPS.attentionType ?? 'gqa8',
  };
}

interface LabScenarioPreset extends LabPresetItem {
  id: string;
  targetTab: LabTabId;
  distPreset?: DistributionPresetId;
  patch: Partial<SamplingKvState>;
}

const LAB_SCENARIO_PRESETS: readonly LabScenarioPreset[] = [
  {
    id: 'equilibrado',
    label: 'Padrão equilibrado',
    title: 'Amostragem τ = 0,8 · top-p = 0,90 · min-p = 0,05 e Lumen-7B GQA-8 (B = 16, T = 8.192)',
    targetTab: 'sampling',
    distPreset: 'ambiguo',
    patch: {
      temperature: 0.8,
      topK: 6,
      topP: 0.9,
      minP: 0.05,
      batchSize: 16,
      contextLen: 8192,
      attentionType: 'gqa8',
    },
  },
  {
    id: 'foco-guloso',
    label: 'Foco determinístico (τ = 0,3)',
    title: 'Temperatura baixa e min-p = 0,10 na distribuição confiante: entropia cai próximo de zero',
    targetTab: 'sampling',
    distPreset: 'confiante',
    patch: {
      temperature: 0.3,
      topK: 4,
      topP: 0.9,
      minP: 0.1,
    },
  },
  {
    id: 'compute-bound',
    label: 'Lote compute-bound (MQA)',
    title: 'MQA com B = 400 e T = 256: I_decode ≈ 350,5 FLOP/byte supera o ridge point (295,2)',
    targetTab: 'kv-roofline',
    patch: {
      attentionType: 'mqa',
      batchSize: 400,
      contextLen: 256,
    },
  },
  {
    id: 'oom-mha',
    label: 'Alerta OOM (MHA)',
    title: 'MHA com B = 32 e T = 8.192 exige 128 GiB só de KV cache — excede os 80 GiB da H100',
    targetTab: 'kv-roofline',
    patch: {
      attentionType: 'mha',
      batchSize: 32,
      contextLen: 8192,
    },
  },
] as const;

function formatCompactTokPerSec(value: number): string {
  if (value >= 10000) {
    return `${formatPt(value / 1000, 1)}k`;
  }
  if (value >= 1000) {
    return formatIntPt(value);
  }
  return formatPt(value, 0);
}

function niceUpperBound(rawMax: number): number {
  if (rawMax <= 0) return 1000;
  const exp = Math.floor(Math.log10(rawMax));
  const base = Math.pow(10, exp);
  const scaled = rawMax / base;
  let nice = 1;
  if (scaled <= 1.2) nice = 1.2;
  else if (scaled <= 1.5) nice = 1.5;
  else if (scaled <= 2) nice = 2;
  else if (scaled <= 2.5) nice = 2.5;
  else if (scaled <= 3) nice = 3;
  else if (scaled <= 4) nice = 4;
  else if (scaled <= 5) nice = 5;
  else if (scaled <= 6) nice = 6;
  else if (scaled <= 8) nice = 8;
  else nice = 10;
  return nice * base;
}

function getSamplingRegimeView(
  sim: SamplingSimulationResult,
  state: SamplingKvState,
): { tone: RegimeTone; tag: string; text: string; meta: string } {
  if (sim.activeCount === 1) {
    const topToken = sim.tokens[0]?.token ?? '';
    return {
      tone: 'info',
      tag: 'Decodificação gulosa (suporte = 1)',
      text: `Apenas “${topToken}” permanece no suporte ativo (p̃ = 100%, H = 0,00 bits). Com top-k = 1 ou filtros muito restritivos, a geração torna-se determinística e elimina a variância da amostragem.`,
      meta: `H_trunc = 0,00 bits · |S| = 1/8 · τ = ${formatPt(state.temperature, 2)}`,
    };
  }

  if (sim.truncatedEntropyBits < 0.75) {
    return {
      tone: 'ok',
      tag: 'Baixa entropia (foco alto)',
      text: `A massa probabilística concentra-se no topo (p_max = ${formatPctPt(sim.finalMaxProb, 1)} após renormalização), com ${sim.activeCount} tokens ativos e entropia de ${formatPt(sim.truncatedEntropyBits, 2)} bits — adequado para respostas factuais e código.`,
      meta: `H: ${formatPt(sim.rawEntropyBits, 2)} → ${formatPt(sim.truncatedEntropyBits, 2)} bits · |S| = ${sim.activeCount}/8`,
    };
  }

  if (sim.truncatedEntropyBits > 2.2) {
    return {
      tone: 'warn',
      tag: 'Alta dispersão (risco de cauda)',
      text: `Entropia truncada elevada (${formatPt(sim.truncatedEntropyBits, 2)} bits em ${sim.activeCount} candidatos, teto uniforme = 3,00 bits). Temperatura alta (${formatPt(state.temperature, 2)}) com poda branda aumenta diversidade, mas amplia o risco de tokens incoerentes.`,
      meta: `H_trunc = ${formatPt(sim.truncatedEntropyBits, 2)} bits · p_max = ${formatPctPt(sim.finalMaxProb, 1)}`,
    };
  }

  return {
    tone: 'accent',
    tag: 'Núcleo equilibrado',
    text: `Os filtros retêm ${sim.activeCount} de 8 candidatos (${formatPctPt(sim.keptMassBeforeRenorm, 1)} da massa bruta preservada antes da renormalização), reduzindo a entropia de ${formatPt(sim.rawEntropyBits, 2)} para ${formatPt(sim.truncatedEntropyBits, 2)} bits.`,
    meta: `|S| = ${sim.activeCount}/8 · p_max = ${formatPctPt(sim.finalMaxProb, 1)}`,
  };
}

function getKvRegimeView(
  kv: KvRooflineMetrics,
): { tone: RegimeTone; tag: string; text: string; meta: string } {
  const spec = ATTENTION_SPECS[kv.attentionType];

  if (kv.isOom) {
    return {
      tone: 'danger',
      tag: 'Alerta OOM (> 80 GiB)',
      text: `Com ${spec.shortLabel}, B = ${formatIntPt(kv.batchSize)} e T = ${formatIntPt(kv.contextLen)}, o KV cache exige ${formatPt(kv.kvCacheGib, 2)} GiB e eleva a VRAM total para ${formatPt(kv.totalVramGib, 2)} GiB — acima dos 80 GiB da H100. Máximo viável nesta configuração: B ≤ ${formatIntPt(kv.maxBatchBeforeOom)}.`,
      meta: `VRAM = ${formatPt(kv.totalVramGib, 1)} / 80 GiB · B_max = ${formatIntPt(kv.maxBatchBeforeOom)}`,
    };
  }

  if (kv.regime === 'compute-bound') {
    return {
      tone: 'ok',
      tag: 'Compute-bound (acima do ridge point)',
      text: `A intensidade aritmética I_decode = ${formatPt(kv.arithmeticIntensity, 1)} FLOP/byte supera o ponto de crista da H100 (${formatPt(kv.ridgePoint, 1)} FLOP/byte). Os Tensor Cores saturam em ${formatCompactTokPerSec(kv.throughputTokPerSec)} tok/s com TPOT mínimo de ${formatPt(kv.tpotMs, 2)} ms/token.`,
      meta: `I = ${formatPt(kv.arithmeticIntensity, 1)} ≥ ${formatPt(kv.ridgePoint, 1)} FLOP/byte · VRAM = ${formatPt(kv.totalVramGib, 1)} GiB`,
    };
  }

  const ratioToRidge = (kv.arithmeticIntensity / kv.ridgePoint) * 100;
  return {
    tone: 'warn',
    tag: 'Memory-bandwidth-bound',
    text: `I_decode = ${formatPt(kv.arithmeticIntensity, 1)} FLOP/byte está abaixo do ridge point (${formatPt(kv.ridgePoint, 1)} FLOP/byte, ${formatPt(ratioToRidge, 1)}% do pico aritmético). Cada passo de decode espera a leitura de ${formatPt(kv.bytesMovedPerStep / 1e9, 2)} GB da HBM3 (TPOT = ${formatPt(kv.tpotMs, 2)} ms).`,
    meta: `I = ${formatPt(kv.arithmeticIntensity, 1)} / ${formatPt(kv.ridgePoint, 1)} FLOP/byte · ${formatCompactTokPerSec(kv.throughputTokPerSec)} tok/s`,
  };
}

/* ==========================================================================
   Componente Principal
   ========================================================================== */

function SamplingKvLab(props: SamplingKvLabProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialSamplingKvState(props), [props]);
  const [state, setState, resetParams] = useSyncedProps<SamplingKvState>(initialState);
  const [activeTab, setActiveTab] = useState<LabTabId>('sampling');
  const [distPresetId, setDistPresetId] = useState<DistributionPresetId>('ambiguo');

  const distPreset = useMemo(() => getDistributionPreset(distPresetId), [distPresetId]);

  const samplingSim = useMemo(
    () =>
      simulateSampling({
        candidates: distPreset.candidates,
        temperature: state.temperature,
        topK: state.topK,
        topP: state.topP,
        minP: state.minP,
      }),
    [distPreset, state.temperature, state.topK, state.topP, state.minP],
  );

  const kvMetrics = useMemo(
    () =>
      computeKvRooflineMetrics({
        attentionType: state.attentionType,
        batchSize: state.batchSize,
        contextLen: state.contextLen,
      }),
    [state.attentionType, state.batchSize, state.contextLen],
  );

  const throughputSeries = useMemo(
    () => buildThroughputComparisonSeries(state.contextLen, BATCH_MAX),
    [state.contextLen],
  );

  const samplingRegimeView = useMemo(
    () => getSamplingRegimeView(samplingSim, state),
    [samplingSim, state],
  );

  const kvRegimeView = useMemo(() => getKvRegimeView(kvMetrics), [kvMetrics]);

  const activeScenarioId = useMemo(() => {
    for (const preset of LAB_SCENARIO_PRESETS) {
      const p = preset.patch;
      const tempOk =
        p.temperature === undefined || Math.abs(p.temperature - state.temperature) < 0.005;
      const topKOk = p.topK === undefined || p.topK === state.topK;
      const topPOk = p.topP === undefined || Math.abs(p.topP - state.topP) < 0.005;
      const minPOk = p.minP === undefined || Math.abs(p.minP - state.minP) < 0.005;
      const batchOk = p.batchSize === undefined || p.batchSize === state.batchSize;
      const ctxOk = p.contextLen === undefined || p.contextLen === state.contextLen;
      const attnOk = p.attentionType === undefined || p.attentionType === state.attentionType;
      const distOk = preset.distPreset === undefined || preset.distPreset === distPresetId;
      if (tempOk && topKOk && topPOk && minPOk && batchOk && ctxOk && attnOk && distOk) {
        return preset.id;
      }
    }
    return null;
  }, [state, distPresetId]);

  const isDefaultState =
    Math.abs(state.temperature - initialState.temperature) < 0.005 &&
    state.topK === initialState.topK &&
    Math.abs(state.topP - initialState.topP) < 0.005 &&
    Math.abs(state.minP - initialState.minP) < 0.005 &&
    state.batchSize === initialState.batchSize &&
    state.contextLen === initialState.contextLen &&
    state.attentionType === initialState.attentionType &&
    distPresetId === 'ambiguo';

  const handleSelectScenario = (presetId: string): void => {
    const found = LAB_SCENARIO_PRESETS.find((item) => item.id === presetId);
    if (!found) return;
    setState((prev) => ({ ...prev, ...found.patch }));
    if (found.distPreset) {
      setDistPresetId(found.distPreset);
    }
    setActiveTab(found.targetTab);
  };

  const handleReset = (): void => {
    resetParams();
    setDistPresetId('ambiguo');
  };

  /* Escala dinâmica da curva de vazão (tokens/s) */
  const { yMaxPlot, yTicksPlot, showComputeCeiling } = useMemo(() => {
    let maxVal = 0;
    for (const s of throughputSeries) {
      for (const pt of s.feasiblePoints) {
        if (pt.throughputTokPerSec > maxVal) {
          maxVal = pt.throughputTokPerSec;
        }
      }
    }
    const upper = niceUpperBound(Math.max(maxVal * 1.12, 1000));
    const ticks = [0, upper * 0.25, upper * 0.5, upper * 0.75, upper];
    const showCeil = LUMEN_7B_COMPUTE_CEILING_TOKS <= upper * 1.02;
    return { yMaxPlot: upper, yTicksPlot: ticks, showComputeCeiling: showCeil };
  }, [throughputSeries]);

  const activeSpec = ATTENTION_SPECS[state.attentionType];

  return (
    <LabShell
      ariaLabel="Laboratório interativo de amostragem estocástica e física do KV cache e roofline do Lumen-7B"
      title="Laboratório de Amostragem & Física do KV Cache (Lumen-7B em H100 SXM5)"
      subtitle="Alterne entre o simulador de truncamento probabilístico (τ, top-k, top-p, min-p) e a calculadora física de VRAM, intensidade aritmética I_decode e vazão no modelo roofline."
      presets={LAB_SCENARIO_PRESETS}
      activePresetId={activeScenarioId}
      onSelectPreset={handleSelectScenario}
      onReset={handleReset}
      resetDisabled={isDefaultState}
      footer={
        activeTab === 'sampling' ? (
          <>
            Cadeia de amostragem:{' '}
            <strong>p_τ(v) = softmax(z / τ)</strong>, filtragem por{' '}
            <strong>top-k</strong>, núcleo <strong>top-p</strong> e limiar adaptativo{' '}
            <strong>p ≥ min-p · p_max</strong> (preservando sempre o token máximo), seguida de
            renormalização exata <strong>∑ p̃(v) = 1</strong> e entropia{' '}
            <strong>H = −∑ p log₂ p</strong> em bits.
          </>
        ) : (
          <>
            Modelo físico <strong>Lumen-7B</strong> (Ψ = 5,939 B, pesos BF16 = 11,06 GiB, L = 32,
            d_k = 128) em <strong>H100 SXM5</strong> (989 TFLOP/s · 3,35 TB/s · ridge point = 295,2
            FLOP/byte · 80 GiB). Fórmula exata:{' '}
            <strong>M_KV = 2·L·n_kv·d_k·T·B·2 B</strong> e{' '}
            <strong>I_decode = 2ΨB / (2Ψ + M_KV)</strong>.
          </>
        )
      }
    >
      {/* Navegação entre os 2 módulos integrados */}
      <div
        role="group"
        aria-label="Módulos do laboratório"
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          gap: '8px',
          paddingBottom: '12px',
          borderBottom: '1px solid var(--line)',
        }}
      >
        <button
          type="button"
          className="wlab-preset-btn"
          aria-pressed={activeTab === 'sampling'}
          onClick={() => setActiveTab('sampling')}
        >
          1. Simulador de Amostragem · H = {formatPt(samplingSim.truncatedEntropyBits, 2)} bits
        </button>
        <button
          type="button"
          className="wlab-preset-btn"
          aria-pressed={activeTab === 'kv-roofline'}
          onClick={() => setActiveTab('kv-roofline')}
        >
          2. KV Cache & Roofline · {activeSpec.shortLabel} ({formatPt(kvMetrics.totalVramGib, 1)}{' '}
          GiB)
        </button>
      </div>

      {/* ====================================================================
          PAINEL 1 — SIMULADOR DE AMOSTRAGEM
         ==================================================================== */}
      {activeTab === 'sampling' && (
        <>
          <RegimeBanner
            tone={samplingRegimeView.tone}
            tag={samplingRegimeView.tag}
            meta={samplingRegimeView.meta}
          >
            {samplingRegimeView.text}
          </RegimeBanner>

          {/* Seletor de distribuição de logits (3 presets PT-BR) */}
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: '8px 14px',
            }}
          >
            <div
              className="wlab-presets"
              role="group"
              aria-label="Distribuição de logits de entrada"
            >
              <span
                style={{
                  fontSize: '0.8rem',
                  fontWeight: 600,
                  color: 'var(--muted)',
                  marginRight: '4px',
                }}
              >
                Distribuição de logits:
              </span>
              {DISTRIBUTION_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  className="wlab-preset-btn"
                  aria-pressed={distPresetId === preset.id}
                  title={preset.description}
                  onClick={() => setDistPresetId(preset.id)}
                >
                  {preset.label}
                </button>
              ))}
            </div>
            <span
              style={{
                fontSize: '0.78rem',
                fontStyle: 'italic',
                color: 'var(--muted)',
              }}
            >
              Contexto: <strong style={{ color: 'var(--ink)' }}>{distPreset.prompt}</strong>
            </span>
          </div>

          {/* 4 Controles de amostragem */}
          <ControlsGrid cols={2}>
            <ParamSlider
              label="Temperatura (τ)"
              value={clamp(state.temperature, TEMP_MIN, TEMP_MAX)}
              min={TEMP_MIN}
              max={TEMP_MAX}
              step={0.05}
              showBounds
              onChange={(v) =>
                setState((prev) => ({
                  ...prev,
                  temperature: Number(clamp(v, TEMP_MIN, TEMP_MAX).toFixed(2)),
                }))
              }
              formatValue={(v) => formatPt(v, 2)}
              hint="τ < 1 concentra probabilidade no topo; τ > 1 achata os logits e eleva a entropia H(p_τ)."
            />

            <ParamSlider
              label="Truncamento top-k"
              value={clamp(state.topK, TOP_K_MIN, TOP_K_MAX)}
              min={TOP_K_MIN}
              max={TOP_K_MAX}
              step={1}
              showBounds
              onChange={(v) =>
                setState((prev) => ({
                  ...prev,
                  topK: Math.round(clamp(v, TOP_K_MIN, TOP_K_MAX)),
                }))
              }
              formatValue={(v) => {
                const n = Math.round(v);
                return `${n} ${n === 1 ? 'token' : 'tokens'}`;
              }}
              hint="Mantém apenas os k candidatos mais prováveis (k = 1 equivale a decodificação gulosa)."
            />

            <ParamSlider
              label="Amostragem por núcleo (top-p)"
              value={clamp(state.topP, TOP_P_MIN, TOP_P_MAX)}
              min={TOP_P_MIN}
              max={TOP_P_MAX}
              step={0.02}
              showBounds
              onChange={(v) =>
                setState((prev) => ({
                  ...prev,
                  topP: Number(clamp(v, TOP_P_MIN, TOP_P_MAX).toFixed(2)),
                }))
              }
              formatValue={(v) => formatPt(v, 2)}
              hint="Retém o menor prefixo cuja soma acumulada bruta atinge p (1,00 desativa a poda)."
            />

            <ParamSlider
              label="Limiar relativo (min-p)"
              value={clamp(state.minP, MIN_P_MIN, MIN_P_MAX)}
              min={MIN_P_MIN}
              max={MIN_P_MAX}
              step={0.01}
              showBounds
              onChange={(v) =>
                setState((prev) => ({
                  ...prev,
                  minP: Number(clamp(v, MIN_P_MIN, MIN_P_MAX).toFixed(2)),
                }))
              }
              formatValue={(v) => formatPt(v, 2)}
              hint={
                state.minP > 0
                  ? `Poda tokens com p_τ < min-p · p_max = ${formatPctPt(samplingSim.minPThreshold, 1)} (preserva sempre o topo).`
                  : 'min-p = 0,00 desativa o corte relativo ao token máximo.'
              }
            />
          </ControlsGrid>

          {/* KPIs de amostragem */}
          <KpiStrip ariaLabel="Indicadores de entropia, suporte ativo e probabilidade máxima na amostragem">
            <KpiCard
              label="Entropia bruta H(p_τ)"
              value={`${formatPt(samplingSim.rawEntropyBits, 2)} bits`}
              sublabel="Pós-temperatura, antes da poda"
              tone="neutral"
            />
            <KpiCard
              label="Entropia truncada H(p̃)"
              value={`${formatPt(samplingSim.truncatedEntropyBits, 2)} bits`}
              sublabel={`ΔH = ${samplingSim.entropyDeltaBits <= -0.005 ? '−' : ''}${formatPt(Math.abs(samplingSim.entropyDeltaBits), 2)} bits`}
              tone={
                samplingSim.activeCount === 1
                  ? 'info'
                  : samplingSim.truncatedEntropyBits > 2.2
                    ? 'warn'
                    : 'accent'
              }
            />
            <KpiCard
              label="Tokens no suporte |S|"
              value={`${samplingSim.activeCount} / ${samplingSim.totalCount}`}
              sublabel={`Massa retida: ${formatPctPt(samplingSim.keptMassBeforeRenorm, 1)}`}
              tone={samplingSim.activeCount === 1 ? 'info' : 'ok'}
            />
            <KpiCard
              label="Probabilidade do topo p_max"
              value={formatPctPt(samplingSim.finalMaxProb, 1)}
              sublabel={`Bruta: ${formatPctPt(samplingSim.rawMaxProb, 1)} (“${samplingSim.tokens[0]?.token ?? ''}”)`}
              tone="accent"
            />
          </KpiStrip>

          {/* Gráfico de barras comparativo: bruta vs. truncada e renormalizada */}
          <VizPanel
            title={`Distribuição bruta p_τ vs. truncada e renormalizada p̃ (${distPreset.label})`}
            subtitle={distPreset.description}
            legend={
              <>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                  <span
                    aria-hidden="true"
                    style={{
                      width: '12px',
                      height: '9px',
                      borderRadius: '2px',
                      backgroundColor: CHART_COLORS[5],
                      opacity: 0.38,
                      border: `1.2px dashed ${CHART_COLORS[5]}`,
                      display: 'inline-block',
                    }}
                  />
                  Bruta pós-τ (p_τ)
                </span>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                  <span
                    aria-hidden="true"
                    style={{
                      width: '12px',
                      height: '9px',
                      borderRadius: '2px',
                      backgroundColor: CHART_COLORS[0],
                      display: 'inline-block',
                    }}
                  />
                  Renormalizada (p̃)
                </span>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                  <span
                    aria-hidden="true"
                    style={{
                      width: '12px',
                      height: '9px',
                      borderRadius: '2px',
                      backgroundColor: 'transparent',
                      border: `1.3px dashed ${SVG_TOKENS.danger}`,
                      display: 'inline-block',
                    }}
                  />
                  Podado por filtro
                </span>
              </>
            }
            caption={
              <>
                Cada linha mostra a barra superior tracejada (probabilidade bruta{' '}
                <em>p</em>
                <sub>τ</sub>) sobre a barra inferior sólida (distribuição renormalizada{' '}
                <em>p̃</em> com soma exatamente igual a <strong>1,000</strong>). Tokens removidos
                explicitam o filtro responsável (<code>top-k</code>, <code>top-p</code> ou{' '}
                <code>min-p</code>).
              </>
            }
          >
            <svg
              viewBox="0 0 540 314"
              className="wlab-viz-svg"
              role="img"
              aria-label={`Gráfico comparativo dos 8 tokens candidatos em português para a distribuição ${distPreset.label}: ${samplingSim.activeCount} tokens ativos no suporte, entropia truncada ${formatPt(samplingSim.truncatedEntropyBits, 2)} bits e token mais provável ${samplingSim.tokens[0]?.token ?? ''} com ${formatPctPt(samplingSim.finalMaxProb, 1)}.`}
            >
              {(() => {
                const plotLeft = 114;
                const plotRight = 382;
                const plotWidth = plotRight - plotLeft;
                const topPad = 24;
                const rowH = 33;
                const plotBottom = topPad + samplingSim.tokens.length * rowH;
                const ticks = [0, 0.25, 0.5, 0.75, 1.0];
                const xScale = (p: number): number => plotLeft + clamp(p, 0, 1) * plotWidth;
                const minPX = xScale(samplingSim.minPThreshold);

                return (
                  <g>
                    {/* Grade vertical de probabilidades */}
                    {ticks.map((tick) => {
                      const px = xScale(tick);
                      return (
                        <g key={`prob-gx-${tick}`}>
                          <line
                            x1={px}
                            x2={px}
                            y1={topPad - 4}
                            y2={plotBottom}
                            stroke={tick === 0 ? SVG_TOKENS.borderStrong : SVG_TOKENS.line}
                            strokeWidth={tick === 0 ? 1.25 : 1}
                          />
                          <text
                            x={px}
                            y={plotBottom + 15}
                            textAnchor="middle"
                            fill={SVG_TOKENS.muted}
                            fontSize={10}
                            fontFamily={SVG_TOKENS.fontMono}
                          >
                            {formatPctPt(tick, 0)}
                          </text>
                        </g>
                      );
                    })}

                    {/* Linha vertical de limiar min-p (quando ativo) */}
                    {state.minP > 0 && samplingSim.minPThreshold > 0.005 && (
                      <g>
                        <line
                          x1={minPX}
                          x2={minPX}
                          y1={topPad - 8}
                          y2={plotBottom}
                          stroke={CHART_COLORS[1]}
                          strokeWidth={1.5}
                          strokeDasharray="4 3"
                        />
                        <text
                          x={Math.min(plotRight - 4, Math.max(plotLeft + 4, minPX + 4))}
                          y={topPad - 11}
                          textAnchor={minPX > plotRight - 96 ? 'end' : 'start'}
                          fill={CHART_COLORS[1]}
                          fontSize={10}
                          fontWeight={700}
                          fontFamily={SVG_TOKENS.fontMono}
                        >
                          min-p = {formatPctPt(samplingSim.minPThreshold, 1)}
                        </text>
                      </g>
                    )}

                    {/* Linhas de cada token candidato */}
                    {samplingSim.tokens.map((tok, idx) => {
                      const y0 = topPad + idx * rowH;
                      const rawBarW = Math.max(1.5, tok.rawProb * plotWidth);
                      const finalBarW = tok.kept ? Math.max(2, tok.finalProb * plotWidth) : 0;
                      const reasonTag =
                        tok.prunedBy.length === 3
                          ? 'k, p, min-p'
                          : tok.prunedBy.join(', ');

                      return (
                        <g key={tok.token}>
                          {/* Separador horizontal sutil */}
                          {idx > 0 && (
                            <line
                              x1={0}
                              x2={540}
                              y1={y0 - 2}
                              y2={y0 - 2}
                              stroke={SVG_TOKENS.line}
                              strokeWidth={0.7}
                              opacity={0.55}
                            />
                          )}

                          {/* Rótulo do token e logit à esquerda */}
                          <text
                            x={plotLeft - 8}
                            y={y0 + 11}
                            textAnchor="end"
                            fill={tok.kept ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                            fontSize={11}
                            fontWeight={tok.kept ? 700 : 500}
                            fontFamily={SVG_TOKENS.fontSans}
                            textDecoration={tok.kept ? undefined : 'line-through'}
                          >
                            {tok.rank}. {tok.token}
                          </text>
                          <text
                            x={plotLeft - 8}
                            y={y0 + 23}
                            textAnchor="end"
                            fill={SVG_TOKENS.muted}
                            fontSize={10}
                            fontFamily={SVG_TOKENS.fontMono}
                          >
                            z = {formatPt(tok.logit, 2)}
                          </text>

                          {/* Barra superior: probabilidade bruta pós-temperatura */}
                          <rect
                            x={plotLeft}
                            y={y0 + 3}
                            width={rawBarW}
                            height={9}
                            rx={2}
                            fill={CHART_COLORS[5]}
                            fillOpacity={tok.kept ? 0.34 : 0.18}
                            stroke={CHART_COLORS[5]}
                            strokeWidth={1.1}
                            strokeDasharray="3 2"
                          />

                          {/* Barra inferior: renormalizada (se mantido) ou marca de poda */}
                          {tok.kept ? (
                            <rect
                              x={plotLeft}
                              y={y0 + 14}
                              width={finalBarW}
                              height={11}
                              rx={2.5}
                              fill={tok.rank === 1 ? CHART_COLORS[0] : CHART_COLORS[2]}
                            />
                          ) : (
                            <rect
                              x={plotLeft}
                              y={y0 + 14}
                              width={Math.max(10, rawBarW)}
                              height={11}
                              rx={2.5}
                              fill={SVG_TOKENS.danger}
                              fillOpacity={0.09}
                              stroke={SVG_TOKENS.danger}
                              strokeWidth={1.1}
                              strokeDasharray="2.5 2.5"
                            />
                          )}

                          {/* Readout numérico / motivo de poda à direita */}
                          {tok.kept ? (
                            <text
                              x={plotRight + 8}
                              y={y0 + 19}
                              fill={SVG_TOKENS.ink}
                              fontSize={10.5}
                              fontWeight={600}
                              fontFamily={SVG_TOKENS.fontMono}
                            >
                              {formatPctPt(tok.rawProb, 1)} → {formatPctPt(tok.finalProb, 1)}
                            </text>
                          ) : (
                            <g>
                              <text
                                x={plotRight + 8}
                                y={y0 + 13}
                                fill={SVG_TOKENS.muted}
                                fontSize={10}
                                fontFamily={SVG_TOKENS.fontMono}
                              >
                                {formatPctPt(tok.rawProb, 1)} → 0,0%
                              </text>
                              <text
                                x={plotRight + 8}
                                y={y0 + 25}
                                fill={SVG_TOKENS.danger}
                                fontSize={10}
                                fontWeight={700}
                                fontFamily={SVG_TOKENS.fontMono}
                              >
                                podado: {reasonTag}
                              </text>
                            </g>
                          )}
                        </g>
                      );
                    })}
                  </g>
                );
              })()}
            </svg>
          </VizPanel>
        </>
      )}

      {/* ====================================================================
          PAINEL 2 — FÍSICA DO KV CACHE & ROOFLINE (LUMEN-7B EM H100 SXM5)
         ==================================================================== */}
      {activeTab === 'kv-roofline' && (
        <>
          <RegimeBanner
            tone={kvRegimeView.tone}
            tag={kvRegimeView.tag}
            meta={kvRegimeView.meta}
          >
            {kvRegimeView.text}
          </RegimeBanner>

          {/* Seletor de atenção (MHA / GQA-8 / MQA) */}
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: '8px 14px',
            }}
          >
            <div className="wlab-presets" role="group" aria-label="Tipo de atenção KV">
              <span
                style={{
                  fontSize: '0.8rem',
                  fontWeight: 600,
                  color: 'var(--muted)',
                  marginRight: '4px',
                }}
              >
                Esquema de atenção:
              </span>
              {ATTENTION_TYPES.map((attnId) => {
                const spec = ATTENTION_SPECS[attnId];
                return (
                  <button
                    key={attnId}
                    type="button"
                    className="wlab-preset-btn"
                    aria-pressed={state.attentionType === attnId}
                    onClick={() =>
                      setState((prev) => ({
                        ...prev,
                        attentionType: attnId,
                      }))
                    }
                  >
                    {spec.label}
                  </button>
                );
              })}
            </div>
            <span
              style={{
                fontSize: '0.76rem',
                fontFamily: 'var(--font-mono)',
                fontVariantNumeric: 'tabular-nums',
                color: 'var(--muted)',
              }}
            >
              Economia vs. MHA: <strong style={{ color: 'var(--ink)' }}>{activeSpec.compressionVsMha}×</strong>
            </span>
          </div>

          {/* Sliders de Lote B e Comprimento de Contexto T */}
          <ControlsGrid cols={2}>
            <ParamSlider
              label="Tamanho do lote (B)"
              value={clamp(state.batchSize, BATCH_MIN, BATCH_MAX)}
              min={BATCH_MIN}
              max={BATCH_MAX}
              step={1}
              showBounds
              onChange={(v) =>
                setState((prev) => ({
                  ...prev,
                  batchSize: Math.round(clamp(v, BATCH_MIN, BATCH_MAX)),
                }))
              }
              formatValue={(v) => {
                const n = Math.round(v);
                return `${formatIntPt(n)} ${n === 1 ? 'seq' : 'seqs'}`;
              }}
              hint={`Máximo que cabe nos 80 GiB (${activeSpec.shortLabel}, T = ${formatIntPt(state.contextLen)}): B ≤ ${formatIntPt(kvMetrics.maxBatchBeforeOom)}. Como I_decode < B, cruzar o ridge point (295,2) exige B ≥ 296 com KV compacto.`}
            />

            <ParamSlider
              label="Comprimento de contexto (T)"
              value={clamp(state.contextLen, CONTEXT_MIN, CONTEXT_MAX)}
              min={CONTEXT_MIN}
              max={CONTEXT_MAX}
              step={256}
              showBounds
              onChange={(v) =>
                setState((prev) => ({
                  ...prev,
                  contextLen: Math.round(clamp(v, CONTEXT_MIN, CONTEXT_MAX) / 256) * 256,
                }))
              }
              formatValue={(v) => `${formatIntPt(v)} tokens`}
              hint={`KV por sequência (${activeSpec.shortLabel}): ${formatPt(kvMetrics.kvBytesPerSeq / BYTES_PER_GIB, 3)} GiB (exato: 1,000 GiB em GQA-8, B = 1, T = 8.192).`}
            />
          </ControlsGrid>

          {/* Faixa de 5 KPIs físicos do decode */}
          <KpiStrip ariaLabel="Indicadores físicos de KV cache, VRAM, intensidade aritmética, TPOT e vazão">
            <KpiCard
              label="Memória do KV cache"
              value={`${formatPt(kvMetrics.kvCacheGib, 2)} GiB`}
              sublabel={`n_kv = ${kvMetrics.nKv} (${activeSpec.compressionVsMha}× menor que MHA)`}
              tone={kvMetrics.isOom ? 'danger' : 'accent'}
            />
            <KpiCard
              label="VRAM total (Pesos + KV)"
              value={`${formatPt(kvMetrics.totalVramGib, 2)} GiB`}
              sublabel={
                kvMetrics.isOom
                  ? `Excede 80 GiB em +${formatPt(kvMetrics.totalVramGib - H100_VRAM_GIB, 1)} GiB`
                  : `${formatPctPt(kvMetrics.vramUtilization, 1)} de 80 GiB (pesos: 11,06 GiB)`
              }
              tone={
                kvMetrics.isOom
                  ? 'danger'
                  : kvMetrics.vramUtilization > 0.85
                    ? 'warn'
                    : 'ok'
              }
            />
            <KpiCard
              label="Intensidade I_decode"
              value={`${formatPt(kvMetrics.arithmeticIntensity, 1)} F/B`}
              sublabel={`Ridge H100: ${formatPt(H100_RIDGE_POINT, 1)} FLOP/byte`}
              tone={
                kvMetrics.regime === 'compute-bound'
                  ? 'ok'
                  : kvMetrics.isOom
                    ? 'danger'
                    : 'warn'
              }
            />
            <KpiCard
              label="TPOT mínimo teórico"
              value={kvMetrics.isOom ? 'OOM' : `${formatPt(kvMetrics.tpotMs, 2)} ms`}
              sublabel={
                kvMetrics.isOom
                  ? 'Reduza B, T ou use GQA/MQA'
                  : `HBM: ${formatPt(kvMetrics.memoryTimeMs, 2)} ms · TC: ${formatPt(kvMetrics.computeTimeMs, 2)} ms`
              }
              tone={kvMetrics.isOom ? 'danger' : 'info'}
            />
            <KpiCard
              label="Vazão total (decode)"
              value={
                kvMetrics.isOom
                  ? 'OOM'
                  : `${formatCompactTokPerSec(kvMetrics.throughputTokPerSec)} tok/s`
              }
              sublabel={
                kvMetrics.isOom
                  ? 'Acima da capacidade da H100'
                  : `Teto compute: ${formatCompactTokPerSec(LUMEN_7B_COMPUTE_CEILING_TOKS)} tok/s`
              }
              tone={kvMetrics.regime === 'compute-bound' ? 'ok' : kvMetrics.isOom ? 'danger' : 'accent'}
            />
          </KpiStrip>

          {/* Barra compacta de orçamento de VRAM (80 GiB H100) */}
          <VizPanel
            title={`Orçamento de memória HBM3 (H100 SXM5 · 80 GiB)`}
            subtitle={`Pesos BF16 fixos (11,06 GiB) + KV cache dinâmico (${formatPt(kvMetrics.kvCacheGib, 2)} GiB).`}
          >
            <svg
              viewBox="0 0 540 58"
              className="wlab-viz-svg"
              role="img"
              aria-label={`Barra de ocupação de VRAM na H100 de 80 GiB: pesos BF16 ocupam 11,06 GiB, KV cache ocupa ${formatPt(kvMetrics.kvCacheGib, 2)} GiB, totalizando ${formatPt(kvMetrics.totalVramGib, 2)} GiB (${kvMetrics.isOom ? 'estouro OOM' : 'dentro do limite'}).`}
            >
              {(() => {
                const barLeft = 10;
                const barWidth = 520;
                const barY = 18;
                const barH = 18;
                const scaleMax = Math.max(H100_VRAM_GIB, kvMetrics.totalVramGib);
                const wPx = (kvMetrics.weightsGib / scaleMax) * barWidth;
                const kvPx = (kvMetrics.kvCacheGib / scaleMax) * barWidth;
                const limitX = barLeft + (H100_VRAM_GIB / scaleMax) * barWidth;

                return (
                  <g>
                    {/* Fundo da barra */}
                    <rect
                      x={barLeft}
                      y={barY}
                      width={barWidth}
                      height={barH}
                      rx={4}
                      fill={SVG_TOKENS.surface}
                      stroke={SVG_TOKENS.borderStrong}
                      strokeWidth={1}
                    />
                    {/* Pesos BF16 */}
                    <rect
                      x={barLeft}
                      y={barY}
                      width={Math.max(2, wPx)}
                      height={barH}
                      rx={4}
                      fill={CHART_COLORS[5]}
                    />
                    {/* KV Cache */}
                    <rect
                      x={barLeft + wPx}
                      y={barY}
                      width={Math.max(1, kvPx)}
                      height={barH}
                      rx={2}
                      fill={kvMetrics.isOom ? SVG_TOKENS.danger : activeSpec.color}
                    />
                    {/* Marcador de 80 GiB */}
                    <line
                      x1={limitX}
                      x2={limitX}
                      y1={barY - 6}
                      y2={barY + barH + 6}
                      stroke={kvMetrics.isOom ? SVG_TOKENS.danger : SVG_TOKENS.ink}
                      strokeWidth={1.8}
                      strokeDasharray="3 2"
                    />
                    <text
                      x={limitX > 460 ? limitX - 4 : limitX + 4}
                      y={barY - 7}
                      textAnchor={limitX > 460 ? 'end' : 'start'}
                      fill={kvMetrics.isOom ? SVG_TOKENS.danger : SVG_TOKENS.ink}
                      fontSize={10}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontMono}
                    >
                      Limite 80 GiB
                    </text>
                    {/* Legendas inferiores */}
                    <text
                      x={barLeft}
                      y={barY + barH + 16}
                      fill={SVG_TOKENS.muted}
                      fontSize={10}
                      fontFamily={SVG_TOKENS.fontMono}
                    >
                      Pesos BF16: 11,06 GiB · KV ({activeSpec.shortLabel}):{' '}
                      {formatPt(kvMetrics.kvCacheGib, 2)} GiB
                    </text>
                    <text
                      x={barLeft + barWidth}
                      y={barY + barH + 16}
                      textAnchor="end"
                      fill={kvMetrics.isOom ? SVG_TOKENS.danger : SVG_TOKENS.ink}
                      fontSize={10}
                      fontWeight={700}
                      fontFamily={SVG_TOKENS.fontMono}
                    >
                      Total: {formatPt(kvMetrics.totalVramGib, 2)} GiB
                    </text>
                  </g>
                );
              })()}
            </svg>
          </VizPanel>

          {/* Curva SVG da vazão (tokens/s) em função do lote B: MHA vs. GQA-8 vs. MQA */}
          <VizPanel
            title={`Vazão teórica de decode (tokens/s) vs. lote B para T = ${formatIntPt(state.contextLen)} tokens`}
            subtitle="Comparação direta de MHA, GQA-8 e MQA até o limite de 80 GiB da H100 SXM5 (× marca o corte OOM de cada esquema)."
            legend={
              <>
                {ATTENTION_TYPES.map((attnId) => {
                  const spec = ATTENTION_SPECS[attnId];
                  return (
                    <span
                      key={`leg-${attnId}`}
                      style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}
                    >
                      <svg width={22} height={12} viewBox="0 0 22 12" aria-hidden="true">
                        <line
                          x1={1}
                          y1={6}
                          x2={21}
                          y2={6}
                          stroke={spec.color}
                          strokeWidth={attnId === state.attentionType ? 2.6 : 2}
                          strokeDasharray={spec.dash}
                        />
                        {attnId === 'gqa8' && <circle cx={11} cy={6} r={3.2} fill={spec.color} />}
                        {attnId === 'mha' && (
                          <polygon points="11,2.4 14.6,6 11,9.6 7.4,6" fill={spec.color} />
                        )}
                        {attnId === 'mqa' && (
                          <rect x={8} y={3} width={6} height={6} fill={spec.color} />
                        )}
                      </svg>
                      {spec.shortLabel} (n_kv={spec.nKv})
                    </span>
                  );
                })}
              </>
            }
            caption={
              <>
                Cada curva termina exatamente no maior lote viável dentro dos 80 GiB de HBM3.
                Aumentar <em>B</em> amortiza a leitura dos pesos (11,06 GiB) até que o{' '}
                <em>KV cache</em> domine a banda ou a GPU sature o teto <em>compute-bound</em> (
                {formatCompactTokPerSec(LUMEN_7B_COMPUTE_CEILING_TOKS)} tok/s).
              </>
            }
          >
            <SvgPlotFrame
              width={540}
              height={272}
              margin={{ top: 22, right: 24, bottom: 42, left: 58 }}
              xDomain={[1, BATCH_MAX]}
              yDomain={[0, yMaxPlot]}
              xTicks={[1, 64, 128, 192, 256, 384, 512]}
              yTicks={yTicksPlot}
              formatXTick={(v) => formatIntPt(v)}
              formatYTick={(v) => (v === 0 ? '0' : formatCompactTokPerSec(v))}
              xLabel="Tamanho do lote B (sequências simultâneas)"
              yLabel="Vazão total (tokens/s)"
              showZeroLines={false}
              ariaLabel={`Curvas de vazão em tokens por segundo em função do lote B de 1 a 512 para contexto T igual a ${formatIntPt(state.contextLen)}, comparando MHA, GQA-8 e MQA na H100 SXM5. Configuração atual: ${activeSpec.shortLabel} com B igual a ${state.batchSize} (${kvMetrics.isOom ? 'OOM' : `${formatCompactTokPerSec(kvMetrics.throughputTokPerSec)} tokens por segundo`}).`}
            >
              {({ innerWidth, innerHeight, xScale, yScale }) => {
                const curX = xScale(state.batchSize);
                const ceilY = yScale(LUMEN_7B_COMPUTE_CEILING_TOKS);

                return (
                  <>
                    {/* Linha de teto compute-bound (quando visível no domínio Y) */}
                    {showComputeCeiling && (
                      <g>
                        <line
                          x1={0}
                          x2={innerWidth}
                          y1={ceilY}
                          y2={ceilY}
                          stroke={SVG_TOKENS.ok}
                          strokeWidth={1.2}
                          strokeDasharray="4 3"
                          opacity={0.75}
                        />
                        <text
                          x={innerWidth - 4}
                          y={Math.max(12, ceilY - 5)}
                          textAnchor="end"
                          fill={SVG_TOKENS.ok}
                          fontSize={10}
                          fontWeight={700}
                          fontFamily={SVG_TOKENS.fontMono}
                        >
                          Teto compute-bound ({formatCompactTokPerSec(LUMEN_7B_COMPUTE_CEILING_TOKS)}{' '}
                          tok/s)
                        </text>
                      </g>
                    )}

                    {/* Curvas MHA, GQA-8 e MQA */}
                    {throughputSeries.map((series) => {
                      const spec = ATTENTION_SPECS[series.attentionType];
                      const isActive = series.attentionType === state.attentionType;
                      if (series.feasiblePoints.length === 0) return null;

                      const pathD = series.feasiblePoints
                        .map(
                          (pt, idx) =>
                            `${idx === 0 ? 'M' : 'L'} ${xScale(pt.batchSize).toFixed(1)} ${yScale(pt.throughputTokPerSec).toFixed(1)}`,
                        )
                        .join(' ');

                      const lastPt = series.feasiblePoints[series.feasiblePoints.length - 1];
                      const lastX = xScale(lastPt.batchSize);
                      const lastY = yScale(lastPt.throughputTokPerSec);

                      return (
                        <g key={`curve-${series.attentionType}`}>
                          <path
                            d={pathD}
                            fill="none"
                            stroke={spec.color}
                            strokeWidth={isActive ? 2.7 : 1.75}
                            strokeDasharray={spec.dash}
                            opacity={isActive ? 1 : 0.72}
                          />

                          {/* Marcador de corte OOM (× vermelho) se a curva estoura antes de B = 512 */}
                          {series.oomCutoffPoint && (
                            <g transform={`translate(${lastX}, ${lastY})`}>
                              <line
                                x1={-4.5}
                                y1={-4.5}
                                x2={4.5}
                                y2={4.5}
                                stroke={SVG_TOKENS.danger}
                                strokeWidth={2}
                              />
                              <line
                                x1={4.5}
                                y1={-4.5}
                                x2={-4.5}
                                y2={4.5}
                                stroke={SVG_TOKENS.danger}
                                strokeWidth={2}
                              />
                              <text
                                x={lastX > innerWidth - 88 ? -8 : 8}
                                y={
                                  series.attentionType === 'mha'
                                    ? Math.min(innerHeight - lastY - 4, 13)
                                    : lastY < 22
                                      ? 12
                                      : -7
                                }
                                textAnchor={lastX > innerWidth - 88 ? 'end' : 'start'}
                                fill={SVG_TOKENS.danger}
                                fontSize={10}
                                fontWeight={700}
                                fontFamily={SVG_TOKENS.fontMono}
                              >
                                {spec.shortLabel} OOM (B={series.maxBatchBeforeOom})
                              </text>
                            </g>
                          )}

                          {/* Rótulo direto no final da curva se não houve OOM */}
                          {!series.oomCutoffPoint && (
                            <text
                              x={innerWidth - 4}
                              y={Math.max(14, lastY - 6)}
                              textAnchor="end"
                              fill={spec.color}
                              fontSize={10}
                              fontWeight={700}
                              fontFamily={SVG_TOKENS.fontMono}
                            >
                              {spec.shortLabel}
                            </text>
                          )}
                        </g>
                      );
                    })}

                    {/* Guia vertical do lote atual B */}
                    <line
                      x1={curX}
                      x2={curX}
                      y1={0}
                      y2={innerHeight}
                      stroke={kvMetrics.isOom ? SVG_TOKENS.danger : SVG_TOKENS.ink}
                      strokeWidth={1.3}
                      strokeDasharray="4 3"
                      opacity={0.75}
                    />

                    {/* Ponto atual (válido ou indicador de OOM) */}
                    {kvMetrics.isOom ? (
                      <g>
                        <rect
                          x={clamp(curX - 42, 4, innerWidth - 88)}
                          y={8}
                          width={84}
                          height={20}
                          rx={4}
                          fill={SVG_TOKENS.dangerSoft}
                          stroke={SVG_TOKENS.danger}
                          strokeWidth={1.2}
                        />
                        <text
                          x={clamp(curX, 46, innerWidth - 46)}
                          y={21.5}
                          textAnchor="middle"
                          fill={SVG_TOKENS.danger}
                          fontSize={10}
                          fontWeight={700}
                          fontFamily={SVG_TOKENS.fontMono}
                        >
                          OOM (B={state.batchSize})
                        </text>
                      </g>
                    ) : (
                      (() => {
                        const curY = yScale(kvMetrics.throughputTokPerSec);
                        const labelText = `${formatCompactTokPerSec(kvMetrics.throughputTokPerSec)} tok/s`;
                        const estLabelW = Math.max(76, labelText.length * 6.5 + 8);
                        const anchor = curX > innerWidth - 110 ? 'end' : 'start';
                        const dx = anchor === 'end' ? -10 : 10;
                        const labelX = curX + dx;
                        const spanMinX = anchor === 'end' ? labelX - estLabelW : labelX;
                        const spanMaxX = anchor === 'end' ? labelX : labelX + estLabelW;

                        // Verifica a altura máxima (menor Y SVG) da curva ativa sobre a largura do rótulo
                        // para posicionar a leitura sempre acima da curva com folga limpa.
                        let activeCurveTopY = curY;
                        const activeSeries = throughputSeries.find(
                          (s) => s.attentionType === state.attentionType,
                        );
                        if (activeSeries) {
                          for (const pt of activeSeries.feasiblePoints) {
                            const px = xScale(pt.batchSize);
                            if (px >= spanMinX - 4 && px <= spanMaxX + 4) {
                              const py = yScale(pt.throughputTokPerSec);
                              if (py < activeCurveTopY) {
                                activeCurveTopY = py;
                              }
                            }
                          }
                        }

                        const labelY =
                          activeCurveTopY < 26
                            ? Math.min(innerHeight - 6, curY + 18)
                            : Math.max(14, Math.min(curY - 12, activeCurveTopY - 11));

                        return (
                          <g>
                            {state.attentionType === 'gqa8' && (
                              <circle
                                cx={curX}
                                cy={curY}
                                r={5.4}
                                fill={activeSpec.color}
                                stroke={SVG_TOKENS.paper}
                                strokeWidth={1.6}
                              />
                            )}
                            {state.attentionType === 'mha' && (
                              <polygon
                                points={`${curX},${curY - 5.8} ${curX + 5.8},${curY} ${curX},${curY + 5.8} ${curX - 5.8},${curY}`}
                                fill={activeSpec.color}
                                stroke={SVG_TOKENS.paper}
                                strokeWidth={1.5}
                              />
                            )}
                            {state.attentionType === 'mqa' && (
                              <rect
                                x={curX - 4.6}
                                y={curY - 4.6}
                                width={9.2}
                                height={9.2}
                                fill={activeSpec.color}
                                stroke={SVG_TOKENS.paper}
                                strokeWidth={1.5}
                              />
                            )}
                            <text
                              x={labelX}
                              y={labelY}
                              textAnchor={anchor}
                              fill={activeSpec.color}
                              fontSize={10.5}
                              fontWeight={700}
                              fontFamily={SVG_TOKENS.fontMono}
                              style={{
                                paintOrder: 'stroke',
                                stroke: SVG_TOKENS.paper,
                                strokeWidth: 3.5,
                                strokeLinejoin: 'round',
                              }}
                            >
                              {labelText}
                            </text>
                          </g>
                        );
                      })()
                    )}
                  </>
                );
              }}
            </SvgPlotFrame>
          </VizPanel>
        </>
      )}
    </LabShell>
  );
}

export const samplingKvLabWidget: WidgetDefinition<SamplingKvLabProps> = {
  id: 'sampling-kv-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Laboratório Interativo de Amostragem e Física do KV Cache & Roofline',
  propsSchema: samplingKvLabPropsSchema,
  defaultProps: DEFAULT_SAMPLING_KV_PROPS,
  Component: SamplingKvLab,
};
