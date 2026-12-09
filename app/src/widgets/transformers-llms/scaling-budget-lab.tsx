import { type JSX, useMemo } from 'react';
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
  formatSignedPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const SCALING_PRESET_IDS = ['chinchilla-70b', 'overtrained-7b', 'lumen-nano'] as const;
export type ScalingPresetId = (typeof SCALING_PRESET_IDS)[number];

export const SCALING_PRECISIONS = ['bf16', 'fp8'] as const;
export type ScalingPrecision = (typeof SCALING_PRECISIONS)[number];

export const scalingPresetSchema = z.enum(SCALING_PRESET_IDS);
export const scalingPrecisionSchema = z.enum(SCALING_PRECISIONS);

export const scalingBudgetLabPropsSchema = z
  .object({
    computeLog10: z.number().finite().min(14).max(27).optional(),
    ratioDperN: z.number().finite().min(1).max(2000).optional(),
    precision: scalingPrecisionSchema.optional(),
    preset: scalingPresetSchema.optional(),
  })
  .strict();

export type ScalingBudgetLabProps = z.infer<typeof scalingBudgetLabPropsSchema>;

/** Parâmetros paramétricos de Hoffmann et al. (2022), Abordagem 3. */
export const HOFFMANN_E = 1.69;
export const HOFFMANN_A = 406.4;
export const HOFFMANN_B = 410.7;
export const HOFFMANN_ALPHA = 0.34;
export const HOFFMANN_BETA = 0.28;

/** Expoentes analíticos de Lagrange: N_opt ∝ C^a e D_opt ∝ C^b. */
export const CHINCHILLA_EXP_A = HOFFMANN_BETA / (HOFFMANN_ALPHA + HOFFMANN_BETA);
export const CHINCHILLA_EXP_B = HOFFMANN_ALPHA / (HOFFMANN_ALPHA + HOFFMANN_BETA);
export const CHINCHILLA_G = Math.pow(
  (HOFFMANN_ALPHA * HOFFMANN_A) / (HOFFMANN_BETA * HOFFMANN_B),
  1 / (HOFFMANN_ALPHA + HOFFMANN_BETA),
);

/** Lei de escala comparativa de Kaplan et al. (2020): N ∝ C^0,73 (1 PF-dia = 8,64×10¹⁹ FLOPs). */
export const KAPLAN_PF_DAY_FLOPS = 8.64e19;
export const KAPLAN_N_COEFF = 1.3e9;
export const KAPLAN_EXP_N = 0.73;

/** Constantes de hardware e contabilidade de memória estática de treinamento. */
export const BYTES_PER_GIB = 1024 ** 3;
export const GPU_MEMORY_GIB = 80;
export const CLUSTER_NUM_GPUS = 64;
export const CLUSTER_MFU = 0.4;

export const H100_PEAK_FLOPS: Readonly<Record<ScalingPrecision, number>> = {
  bf16: 989e12,
  fp8: 1979e12,
};

export const STATIC_MEMORY_BYTES: Readonly<
  Record<
    ScalingPrecision,
    { weights: number; gradients: number; optimizerMaster: number; total: number }
  >
> = {
  bf16: { weights: 2, gradients: 2, optimizerMaster: 12, total: 16 },
  fp8: { weights: 1, gradients: 1, optimizerMaster: 12, total: 14 },
};

export const COMPUTE_LOG10_MIN = 17;
export const COMPUTE_LOG10_MAX = 25;
export const RATIO_MIN = 5;
export const RATIO_MAX = 500;
export const OVERTRAIN_RATIO_MULTIPLIER = 1.8;

export interface ScalingPresetDefinition extends LabPresetItem {
  id: ScalingPresetId;
  computeLog10: number;
  ratioDperN: number;
  precision: ScalingPrecision;
  description: string;
}

export const SCALING_PRESETS: readonly ScalingPresetDefinition[] = [
  {
    id: 'chinchilla-70b',
    label: 'Chinchilla-70B',
    title: 'Orçamento de 5,89×10²³ FLOPs com D/N = 20 (N ≈ 70 B, D ≈ 1,4 T) em BF16',
    computeLog10: 23.77,
    ratioDperN: 20,
    precision: 'bf16',
    description:
      'Referência histórica de Hoffmann et al. (2022) e escala Lumen-70B: 70 bilhões de parâmetros treinados com 1,4 trilhão de tokens.',
  },
  {
    id: 'overtrained-7b',
    label: 'Overtrained-7B',
    title: 'Lumen-7B em overtraining para inferência barata (D/N = 300, D ≈ 2,1 T) em FP8',
    computeLog10: 22.95,
    ratioDperN: 300,
    precision: 'fp8',
    description:
      'Estratégia moderna consciente de inferência: modelo compacto de 7 B treinado com 2,1 T de tokens em FP8, sacrificando ΔL mínimo no treino para baratear o serving.',
  },
  {
    id: 'lumen-nano',
    label: 'Lumen-Nano (10¹⁷)',
    title: 'Escala de laboratório (C = 10¹⁷ FLOPs, D/N = 20) cabendo em 1 GPU com folga',
    computeLog10: 17,
    ratioDperN: 20,
    precision: 'bf16',
    description:
      'Regime didático de pequeno porte (10¹⁷ FLOPs): praticamente coincide com o mínimo exato de Lagrange (r_opt ≈ 20,5) e exige menos de 0,5 GiB de memória estática.',
  },
] as const;

export const DEFAULT_SCALING_BUDGET_PROPS: ScalingBudgetLabProps = {
  computeLog10: 23.77,
  ratioDperN: 20,
  precision: 'bf16',
  preset: 'chinchilla-70b',
};

export function getScalingPreset(id: ScalingPresetId): ScalingPresetDefinition {
  const found = SCALING_PRESETS.find((item) => item.id === id);
  return found ?? SCALING_PRESETS[0];
}

export interface ScalingLabState {
  computeLog10: number;
  ratioDperN: number;
  precision: ScalingPrecision;
}

export function resolveInitialScalingState(props: ScalingBudgetLabProps): ScalingLabState {
  const presetDef = getScalingPreset(
    props.preset ?? DEFAULT_SCALING_BUDGET_PROPS.preset ?? 'chinchilla-70b',
  );
  return {
    computeLog10: props.computeLog10 ?? presetDef.computeLog10,
    ratioDperN: props.ratioDperN ?? presetDef.ratioDperN,
    precision: props.precision ?? presetDef.precision,
  };
}

/** Perda prevista de Hoffmann et al. (2022), Abordagem 3: L(N, D) = E + A/N^α + B/D^β. */
export function hoffmannLoss(paramsN: number, tokensD: number): number {
  return (
    HOFFMANN_E +
    HOFFMANN_A / Math.pow(paramsN, HOFFMANN_ALPHA) +
    HOFFMANN_B / Math.pow(tokensD, HOFFMANN_BETA)
  );
}

/** Excesso de perda irredutível: L(N, D) - E = A/N^α + B/D^β. */
export function hoffmannExcessLoss(paramsN: number, tokensD: number): number {
  return (
    HOFFMANN_A / Math.pow(paramsN, HOFFMANN_ALPHA) +
    HOFFMANN_B / Math.pow(tokensD, HOFFMANN_BETA)
  );
}

/** Derivada analítica d/dN [L(N, C/(6N))] ao longo da curva iso-FLOP. */
export function hoffmannIsoFlopDerivativeWrtN(paramsN: number, computeFlops: number): number {
  const termN = -HOFFMANN_ALPHA * HOFFMANN_A * Math.pow(paramsN, -HOFFMANN_ALPHA - 1);
  const termD =
    HOFFMANN_BETA *
    HOFFMANN_B *
    Math.pow(computeFlops / 6, -HOFFMANN_BETA) *
    Math.pow(paramsN, HOFFMANN_BETA - 1);
  return termN + termD;
}

export interface ScalingAllocation {
  paramsN: number;
  tokensD: number;
  computeFlops: number;
  ratioDperN: number;
  loss: number;
  excessLoss: number;
}

/** Calcula (N, D) exatos satisfazendo C = 6 N D e D/N = ratioDperN. */
export function allocateFromComputeAndRatio(
  computeFlops: number,
  ratioDperN: number,
): ScalingAllocation {
  const paramsN = Math.sqrt(computeFlops / (6 * ratioDperN));
  const tokensD = ratioDperN * paramsN;
  const loss = hoffmannLoss(paramsN, tokensD);
  return {
    paramsN,
    tokensD,
    computeFlops: 6 * paramsN * tokensD,
    ratioDperN,
    loss,
    excessLoss: loss - HOFFMANN_E,
  };
}

/** Ótimo analítico exato de Chinchilla via multiplicadores de Lagrange sob 6 N D = C. */
export function computeChinchillaOptimum(computeFlops: number): ScalingAllocation {
  const cOver6 = computeFlops / 6;
  const paramsN = CHINCHILLA_G * Math.pow(cOver6, CHINCHILLA_EXP_A);
  const tokensD = (1 / CHINCHILLA_G) * Math.pow(cOver6, CHINCHILLA_EXP_B);
  const loss = hoffmannLoss(paramsN, tokensD);
  return {
    paramsN,
    tokensD,
    computeFlops: 6 * paramsN * tokensD,
    ratioDperN: tokensD / paramsN,
    loss,
    excessLoss: loss - HOFFMANN_E,
  };
}

/** Comparativo de Kaplan et al. (2020): N ∝ C^0,73 e D = C / (6 N). */
export function computeKaplanAllocation(computeFlops: number): ScalingAllocation {
  const paramsN = KAPLAN_N_COEFF * Math.pow(computeFlops / KAPLAN_PF_DAY_FLOPS, KAPLAN_EXP_N);
  const tokensD = computeFlops / (6 * paramsN);
  const loss = hoffmannLoss(paramsN, tokensD);
  return {
    paramsN,
    tokensD,
    computeFlops: 6 * paramsN * tokensD,
    ratioDperN: tokensD / paramsN,
    loss,
    excessLoss: loss - HOFFMANN_E,
  };
}

export interface TrainingMemoryBreakdown {
  precision: ScalingPrecision;
  bytesPerParam: number;
  weightsBytesPerParam: number;
  gradientsBytesPerParam: number;
  optimizerMasterBytesPerParam: number;
  weightsGiB: number;
  gradientsGiB: number;
  optimizerMasterGiB: number;
  totalGiB: number;
  minGpus80GiB: number;
}

/** Memória estática de treinamento em GiB: BF16 = 16Ψ (2+2+12), FP8 = 14Ψ (1+1+12). */
export function computeTrainingMemory(
  paramsN: number,
  precision: ScalingPrecision,
): TrainingMemoryBreakdown {
  const spec = STATIC_MEMORY_BYTES[precision];
  const weightsGiB = (spec.weights * paramsN) / BYTES_PER_GIB;
  const gradientsGiB = (spec.gradients * paramsN) / BYTES_PER_GIB;
  const optimizerMasterGiB = (spec.optimizerMaster * paramsN) / BYTES_PER_GIB;
  const totalGiB = (spec.total * paramsN) / BYTES_PER_GIB;
  const minGpus80GiB = Math.max(1, Math.ceil(totalGiB / GPU_MEMORY_GIB));
  return {
    precision,
    bytesPerParam: spec.total,
    weightsBytesPerParam: spec.weights,
    gradientsBytesPerParam: spec.gradients,
    optimizerMasterBytesPerParam: spec.optimizerMaster,
    weightsGiB,
    gradientsGiB,
    optimizerMasterGiB,
    totalGiB,
    minGpus80GiB,
  };
}

export interface ClusterTimeEstimate {
  numGpus: number;
  mfu: number;
  peakFlopsPerGpu: number;
  effectiveClusterFlops: number;
  seconds: number;
  hours: number;
  days: number;
}

/** Tempo estimado em um cluster de 64 GPUs H100 a 40% de MFU. */
export function computeClusterTime(
  computeFlops: number,
  precision: ScalingPrecision,
): ClusterTimeEstimate {
  const peakFlopsPerGpu = H100_PEAK_FLOPS[precision];
  const effectiveClusterFlops = CLUSTER_NUM_GPUS * peakFlopsPerGpu * CLUSTER_MFU;
  const seconds = computeFlops / effectiveClusterFlops;
  return {
    numGpus: CLUSTER_NUM_GPUS,
    mfu: CLUSTER_MFU,
    peakFlopsPerGpu,
    effectiveClusterFlops,
    seconds,
    hours: seconds / 3600,
    days: seconds / 86400,
  };
}

export type ScalingRegime = 'undertrained' | 'chinchilla-optimal' | 'overtrained';

export function classifyScalingRegime(ratioDperN: number, optimalRatio: number): ScalingRegime {
  const undertrainCutoff = Math.min(18, 0.55 * optimalRatio);
  if (ratioDperN < undertrainCutoff) {
    return 'undertrained';
  }
  if (ratioDperN > OVERTRAIN_RATIO_MULTIPLIER * optimalRatio) {
    return 'overtrained';
  }
  return 'chinchilla-optimal';
}

export interface IsoFlopPoint {
  log10N: number;
  paramsN: number;
  tokensD: number;
  excessLoss: number;
}

export interface ScalingSimulationResult {
  computeLog10: number;
  computeFlops: number;
  ratioDperN: number;
  precision: ScalingPrecision;
  user: ScalingAllocation;
  chinchilla: ScalingAllocation;
  kaplan: ScalingAllocation;
  lossPenalty: number;
  relativeExcessPenalty: number;
  kaplanLossPenalty: number;
  memory: TrainingMemoryBreakdown;
  memoryBf16: TrainingMemoryBreakdown;
  memoryFp8: TrainingMemoryBreakdown;
  chinchillaMemory: TrainingMemoryBreakdown;
  kaplanMemory: TrainingMemoryBreakdown;
  clusterTime: ClusterTimeEstimate;
  regime: ScalingRegime;
  overtrainThresholdLog10N: number;
  xDomain: readonly [number, number];
  yDomain: readonly [number, number];
  curvePoints: readonly IsoFlopPoint[];
}

const CURVE_SAMPLE_COUNT = 120;

export function simulateScalingBudget(state: ScalingLabState): ScalingSimulationResult {
  const computeFlops = Math.pow(10, state.computeLog10);
  const user = allocateFromComputeAndRatio(computeFlops, state.ratioDperN);
  const chinchilla = computeChinchillaOptimum(computeFlops);
  const kaplan = computeKaplanAllocation(computeFlops);

  const lossPenalty = Math.max(0, user.loss - chinchilla.loss);
  const relativeExcessPenalty =
    chinchilla.excessLoss > 0 ? lossPenalty / chinchilla.excessLoss : 0;
  const kaplanLossPenalty = Math.max(0, kaplan.loss - chinchilla.loss);

  const memoryBf16 = computeTrainingMemory(user.paramsN, 'bf16');
  const memoryFp8 = computeTrainingMemory(user.paramsN, 'fp8');
  const memory = state.precision === 'bf16' ? memoryBf16 : memoryFp8;
  const chinchillaMemory = computeTrainingMemory(chinchilla.paramsN, state.precision);
  const kaplanMemory = computeTrainingMemory(kaplan.paramsN, state.precision);
  const clusterTime = computeClusterTime(computeFlops, state.precision);
  const regime = classifyScalingRegime(state.ratioDperN, chinchilla.ratioDperN);

  const logNUser = Math.log10(user.paramsN);
  const logNOpt = Math.log10(chinchilla.paramsN);
  const logNKap = Math.log10(kaplan.paramsN);
  const logNMinSlider = Math.log10(Math.sqrt(computeFlops / (6 * RATIO_MAX)));
  const logNMaxSlider = Math.log10(Math.sqrt(computeFlops / (6 * RATIO_MIN)));

  const xMin = Math.min(logNUser, logNOpt, logNKap, logNMinSlider) - 0.16;
  const xMax = Math.max(logNUser, logNOpt, logNKap, logNMaxSlider) + 0.16;

  const curvePoints: IsoFlopPoint[] = [];
  let yMax = chinchilla.excessLoss;
  for (let i = 0; i <= CURVE_SAMPLE_COUNT; i += 1) {
    const log10N = xMin + ((xMax - xMin) * i) / CURVE_SAMPLE_COUNT;
    const paramsN = Math.pow(10, log10N);
    const tokensD = computeFlops / (6 * paramsN);
    const excessLoss = hoffmannExcessLoss(paramsN, tokensD);
    if (excessLoss > yMax) {
      yMax = excessLoss;
    }
    curvePoints.push({ log10N, paramsN, tokensD, excessLoss });
  }

  const yMin = Math.max(0, chinchilla.excessLoss * 0.88);
  const yTop = yMax + (yMax - yMin) * 0.18;

  const overtrainThresholdN = chinchilla.paramsN / Math.sqrt(OVERTRAIN_RATIO_MULTIPLIER);
  const overtrainThresholdLog10N = Math.log10(overtrainThresholdN);

  return {
    computeLog10: state.computeLog10,
    computeFlops,
    ratioDperN: state.ratioDperN,
    precision: state.precision,
    user,
    chinchilla,
    kaplan,
    lossPenalty,
    relativeExcessPenalty,
    kaplanLossPenalty,
    memory,
    memoryBf16,
    memoryFp8,
    chinchillaMemory,
    kaplanMemory,
    clusterTime,
    regime,
    overtrainThresholdLog10N,
    xDomain: [xMin, xMax] as const,
    yDomain: [yMin, yTop] as const,
    curvePoints,
  };
}

function formatScaleCount(value: number): string {
  if (value >= 1e12) return `${formatPt(value / 1e12, value >= 1e13 ? 1 : 2)} T`;
  if (value >= 1e9) return `${formatPt(value / 1e9, value >= 1e11 ? 0 : value >= 1e10 ? 1 : 2)} B`;
  if (value >= 1e6) return `${formatPt(value / 1e6, value >= 1e8 ? 0 : 1)} M`;
  if (value >= 1e3) return `${formatPt(value / 1e3, 1)} K`;
  return formatIntPt(value);
}

function formatGiB(gib: number): string {
  if (gib >= 1000) return `${formatIntPt(gib)} GiB`;
  if (gib >= 100) return `${formatPt(gib, 1)} GiB`;
  if (gib >= 1) return `${formatPt(gib, 2)} GiB`;
  return `${formatPt(gib * 1024, 0)} MiB`;
}

function formatDuration(seconds: number): string {
  if (seconds < 60) return `${formatPt(seconds, 1)} s`;
  if (seconds < 3600) return `${formatPt(seconds / 60, 1)} min`;
  if (seconds < 86400) return `${formatPt(seconds / 3600, 1)} h`;
  const days = seconds / 86400;
  if (days < 365) return `${formatPt(days, days >= 100 ? 0 : 1)} dias`;
  return `${formatPt(days / 365, 2)} anos`;
}

const SUPERSCRIPT_DIGITS: Readonly<Record<string, string>> = {
  '0': '⁰',
  '1': '¹',
  '2': '²',
  '3': '³',
  '4': '⁴',
  '5': '⁵',
  '6': '⁶',
  '7': '⁷',
  '8': '⁸',
  '9': '⁹',
  '-': '⁻',
};

function toSuperscript(n: number): string {
  return String(n)
    .split('')
    .map((ch) => SUPERSCRIPT_DIGITS[ch] ?? ch)
    .join('');
}

function formatComputePower(log10C: number): string {
  const nearestInt = Math.round(log10C);
  if (Math.abs(log10C - nearestInt) < 0.005) {
    return `10${toSuperscript(nearestInt)} FLOPs`;
  }
  const exp = Math.floor(log10C);
  const mantissa = Math.pow(10, log10C - exp);
  return `${formatPt(mantissa, 2)} × 10${toSuperscript(exp)} FLOPs`;
}

function formatRatioReadout(ratio: number): string {
  if (ratio <= RATIO_MIN + 0.01) return `${RATIO_MIN} tok/param`;
  if (ratio >= RATIO_MAX - 0.5) return `${RATIO_MAX} tok/param`;
  return ratio < 20
    ? `${formatPt(ratio, 1)} tok/param`
    : `${formatPt(Math.round(ratio), 0)} tok/param`;
}

function buildNiceTicks(min: number, max: number, targetCount: number): number[] {
  const span = max - min;
  if (span <= 0) return [min];
  const rawStep = span / Math.max(1, targetCount - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const niceNorm = norm <= 1.25 ? 1 : norm <= 2.5 ? 2 : norm <= 5 ? 5 : 10;
  const step = niceNorm * mag;
  const first = Math.ceil(min / step) * step;
  const ticks: number[] = [];
  for (let v = first; v <= max + step * 1e-6; v += step) {
    ticks.push(Number(v.toFixed(6)));
  }
  return ticks.length >= 2 ? ticks : [min, max];
}

function getRegimeView(
  sim: ScalingSimulationResult,
): { tone: RegimeTone; tag: string; text: string; meta: string } {
  if (sim.regime === 'undertrained') {
    return {
      tone: 'warn',
      tag: 'Subtreinado (excesso de parâmetros)',
      text: `Com D/N = ${formatPt(sim.ratioDperN, sim.ratioDperN < 20 ? 1 : 0)}, o modelo aloca parâmetros demais (${formatScaleCount(sim.user.paramsN)}) para poucos tokens (${formatScaleCount(sim.user.tokensD)}), reproduzindo o viés da lei de Kaplan: maior custo de memória e perda ${formatSignedPt(sim.lossPenalty, 4)} nats acima do ótimo.`,
      meta: `N / N_opt = ${formatPt(sim.user.paramsN / sim.chinchilla.paramsN, 2)}× · ΔL = +${formatPt(sim.lossPenalty, 4)}`,
    };
  }

  if (sim.regime === 'overtrained') {
    const paramSavingPct = 1 - sim.user.paramsN / sim.chinchilla.paramsN;
    return {
      tone: 'info',
      tag: 'Overtraining para inferência',
      text: `Modelo deliberadamente menor (${formatScaleCount(sim.user.paramsN)}, ${formatPctPt(paramSavingPct, 0)} menos pesos que o mínimo de treino) alimentado com ${formatPt(sim.ratioDperN, 0)} tokens/parâmetro: paga penalidade modesta de +${formatPt(sim.lossPenalty, 4)} nats no pré-treinamento para baratear drasticamente a memória e a latência no serving.`,
      meta: `r / r_opt = ${formatPt(sim.ratioDperN / sim.chinchilla.ratioDperN, 2)}× · ΔL = +${formatPt(sim.lossPenalty, 4)}`,
    };
  }

  const nearClassicRule = sim.ratioDperN < 0.5 * sim.chinchilla.ratioDperN;
  return {
    tone: 'ok',
    tag: 'Ótimo-Chinchilla (vale iso-FLOP)',
    text: nearClassicRule
      ? `Na vizinhança da regra clássica D ≈ 20N (${formatScaleCount(sim.user.paramsN)} parâmetros, ${formatScaleCount(sim.user.tokensD)} tokens). Como na Abordagem 3 α = 0,34 > β = 0,28, o mínimo analítico de Lagrange desloca-se para r_opt = ${formatPt(sim.chinchilla.ratioDperN, 1)}, mas o fundo do vale é plano (ΔL = +${formatPt(sim.lossPenalty, 4)} nats).`
      : `Alocação equilibrada junto ao mínimo analítico de Lagrange (N_opt = ${formatScaleCount(sim.chinchilla.paramsN)}, D_opt = ${formatScaleCount(sim.chinchilla.tokensD)}, r_opt = ${formatPt(sim.chinchilla.ratioDperN, 1)}): cada FLOP adicional reduz conjuntamente os erros de capacidade e de dados.`,
    meta: `r_opt = ${formatPt(sim.chinchilla.ratioDperN, 1)} · ΔL = +${formatPt(sim.lossPenalty, 4)}`,
  };
}

function ScalingBudgetLab(props: ScalingBudgetLabProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialScalingState(props), [props]);
  const [state, setState, resetState] = useSyncedProps<ScalingLabState>(initialState);

  const sim = useMemo(() => simulateScalingBudget(state), [state]);
  const regimeView = useMemo(() => getRegimeView(sim), [sim]);

  const activePresetId = useMemo(() => {
    for (const p of SCALING_PRESETS) {
      if (
        Math.abs(p.computeLog10 - state.computeLog10) < 0.005 &&
        Math.abs(p.ratioDperN - state.ratioDperN) < 0.25 &&
        p.precision === state.precision
      ) {
        return p.id;
      }
    }
    return null;
  }, [state]);

  const isDefaultState =
    Math.abs(state.computeLog10 - initialState.computeLog10) < 0.005 &&
    Math.abs(state.ratioDperN - initialState.ratioDperN) < 0.25 &&
    state.precision === initialState.precision;

  const handleSelectPreset = (presetId: string): void => {
    const parsed = scalingPresetSchema.safeParse(presetId);
    if (!parsed.success) return;
    const def = getScalingPreset(parsed.data);
    setState({
      computeLog10: def.computeLog10,
      ratioDperN: def.ratioDperN,
      precision: def.precision,
    });
  };

  const handleSnapToLagrangeOptimum = (): void => {
    const clampedRatio = clamp(sim.chinchilla.ratioDperN, RATIO_MIN, RATIO_MAX);
    const rounded =
      clampedRatio < 20 ? Math.round(clampedRatio * 2) / 2 : Math.round(clampedRatio);
    setState((prev) => ({ ...prev, ratioDperN: rounded }));
  };

  const xTicks = useMemo(
    () => buildNiceTicks(sim.xDomain[0], sim.xDomain[1], 5),
    [sim.xDomain],
  );
  const yTicks = useMemo(
    () => buildNiceTicks(sim.yDomain[0], sim.yDomain[1], 5),
    [sim.yDomain],
  );

  const logRatioMin = Math.log10(RATIO_MIN);
  const logRatioMax = Math.log10(RATIO_MAX);
  const logRatioValue = Math.log10(clamp(state.ratioDperN, RATIO_MIN, RATIO_MAX));

  const effPflops = sim.clusterTime.effectiveClusterFlops / 1e15;

  return (
    <LabShell
      ariaLabel="Laboratório interativo de leis de escala e orçamento de treinamento (Chinchilla vs. Kaplan)"
      title="Laboratório de Leis de Escala — Curva Iso-FLOP, Ótimo de Chinchilla e Orçamento de Memória"
      subtitle="Explore a partição C = 6 N D sob o ajuste paramétrico de Hoffmann et al. (2022), compare com Kaplan (N ∝ C^0,73) e dimensione memória estática (BF16 vs. FP8) e tempo em 64 GPUs H100."
      presets={SCALING_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          Modelo analítico:{' '}
          <strong>
            L(N, D) = 1,69 + 406,4/N<sup>0,34</sup> + 410,7/D<sup>0,28</sup>
          </strong>{' '}
          sob{' '}
          <strong>C = 6 N D</strong> (Hoffmann et al., 2022, Abordagem 3). Memória estática:{' '}
          <strong>16Ψ bytes</strong> em BF16 (2 pesos + 2 gradientes + 12 mestre FP32/Adam) e{' '}
          <strong>14Ψ bytes</strong> em FP8 (1 + 1 + 12), excluindo ativações temporárias.
        </>
      }
    >
      <RegimeBanner tone={regimeView.tone} tag={regimeView.tag} meta={regimeView.meta}>
        {regimeView.text}
      </RegimeBanner>

      {/* Seletor de precisão (BF16 vs. FP8) e atalho para o mínimo analítico de Lagrange */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '8px 12px',
        }}
      >
        <div
          role="group"
          aria-label="Precisão numérica de treinamento"
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            gap: '8px',
          }}
        >
          <span style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--muted)' }}>
            Precisão de treino:
          </span>
          {SCALING_PRECISIONS.map((prec) => {
            const active = state.precision === prec;
            const bytes = STATIC_MEMORY_BYTES[prec].total;
            return (
              <button
                key={prec}
                type="button"
                className="wlab-preset-btn"
                aria-pressed={active}
                onClick={() => setState((prev) => ({ ...prev, precision: prec }))}
              >
                {prec.toUpperCase()} ({bytes}Ψ bytes)
              </button>
            );
          })}
        </div>

        <button
          type="button"
          className="wlab-preset-btn"
          onClick={handleSnapToLagrangeOptimum}
          title="Define D/N igual ao mínimo analítico de Lagrange r_opt para o orçamento C atual"
        >
          Ir ao mínimo de Lagrange (r = {formatPt(sim.chinchilla.ratioDperN, 1)})
        </button>
      </div>

      {/* Sliders: log10(C) e razão D/N em escala logarítmica */}
      <ControlsGrid cols={2}>
        <ParamSlider
          label="Orçamento computacional (log₁₀ C)"
          value={clamp(state.computeLog10, COMPUTE_LOG10_MIN, COMPUTE_LOG10_MAX)}
          min={COMPUTE_LOG10_MIN}
          max={COMPUTE_LOG10_MAX}
          step={0.01}
          showBounds
          onChange={(v) =>
            setState((prev) => ({
              ...prev,
              computeLog10: Number(v.toFixed(2)),
            }))
          }
          formatValue={(v) => formatComputePower(v)}
          hint={`log₁₀ C = ${formatPt(state.computeLog10, 2)} · restrição exata C = 6 N D.`}
        />

        <ParamSlider
          label="Razão tokens por parâmetro (r = D/N, escala log)"
          value={logRatioValue}
          min={logRatioMin}
          max={logRatioMax}
          step={0.01}
          showBounds
          onChange={(logVal) => {
            const raw = Math.pow(10, logVal);
            const rounded =
              raw < 20
                ? Math.round(raw * 2) / 2
                : raw < 100
                  ? Math.round(raw)
                  : Math.round(raw / 5) * 5;
            setState((prev) => ({
              ...prev,
              ratioDperN: clamp(rounded, RATIO_MIN, RATIO_MAX),
            }));
          }}
          formatValue={(logVal) => formatRatioReadout(Math.pow(10, logVal))}
          hint={`Valores maiores encolhem N e aumentam D (overtraining para inferência); ótimo atual: ${formatPt(sim.chinchilla.ratioDperN, 1)}.`}
        />
      </ControlsGrid>

      {/* Faixa de KPIs */}
      <KpiStrip ariaLabel="Métricas de alocação, perda prevista, memória estática e tempo de treino">
        <KpiCard
          label="Parâmetros (N)"
          value={formatScaleCount(sim.user.paramsN)}
          sublabel={`Ótimo: ${formatScaleCount(sim.chinchilla.paramsN)} · Kaplan: ${formatScaleCount(sim.kaplan.paramsN)}`}
          tone="accent"
        />
        <KpiCard
          label="Tokens de treino (D)"
          value={formatScaleCount(sim.user.tokensD)}
          sublabel={`r = ${formatPt(sim.ratioDperN, sim.ratioDperN < 20 ? 1 : 0)} tok/param`}
          tone="accent"
        />
        <KpiCard
          label="Perda prevista L(N, D)"
          value={formatPt(sim.user.loss, 4)}
          sublabel={`Excesso L − E = ${formatPt(sim.user.excessLoss, 4)} nats`}
          tone={sim.regime === 'undertrained' ? 'warn' : 'ok'}
        />
        <KpiCard
          label="Penalidade ΔL vs. ótimo"
          value={sim.lossPenalty < 0.00005 ? '0,0000' : `+${formatPt(sim.lossPenalty, 4)}`}
          sublabel={`L_opt = ${formatPt(sim.chinchilla.loss, 4)} (+${formatPctPt(sim.relativeExcessPenalty, 1)} exc.)`}
          tone={
            sim.lossPenalty < 0.01 ? 'ok' : sim.lossPenalty < 0.04 ? 'info' : 'warn'
          }
        />
        <KpiCard
          label={`Memória estática (${state.precision.toUpperCase()})`}
          value={formatGiB(sim.memory.totalGiB)}
          sublabel={`${sim.memory.bytesPerParam}Ψ bytes · mín. ${formatIntPt(sim.memory.minGpus80GiB)} ${sim.memory.minGpus80GiB === 1 ? 'GPU' : 'GPUs'} 80 GiB`}
          tone={state.precision === 'fp8' ? 'info' : 'neutral'}
        />
        <KpiCard
          label="Tempo (64× H100, MFU 40%)"
          value={formatDuration(sim.clusterTime.seconds)}
          sublabel={`${formatPt(effPflops, 1)} PFLOP/s efetivos (${state.precision.toUpperCase()})`}
          tone="neutral"
        />
      </KpiStrip>

      {/* Painel 1: Gráfico SVG da curva iso-FLOP */}
      <VizPanel
        title="Curva iso-FLOP: excesso de perda L(N, C/(6N)) − E em função de log₁₀ N"
        subtitle={`Orçamento fixo C = ${formatComputePower(state.computeLog10)} — mover D/N desloca o ponto ao longo da mesma parábola convexa.`}
        legend={
          <>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <svg width={18} height={12} viewBox="0 0 18 12" aria-hidden="true">
                <circle cx={9} cy={6} r={4.2} fill={CHART_COLORS[1]} />
              </svg>
              Sua escolha
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <svg width={18} height={12} viewBox="0 0 18 12" aria-hidden="true">
                <polygon points="9,1.5 13.5,6 9,10.5 4.5,6" fill={CHART_COLORS[2]} />
              </svg>
              Ótimo Chinchilla (Lagrange)
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <svg width={18} height={12} viewBox="0 0 18 12" aria-hidden="true">
                <rect x={5} y={2} width={8} height={8} fill={CHART_COLORS[3]} />
              </svg>
              Kaplan (N ∝ C<sup>0,73</sup>)
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <span
                aria-hidden="true"
                style={{
                  width: '12px',
                  height: '10px',
                  borderRadius: '2px',
                  backgroundColor: CHART_COLORS[0],
                  opacity: 0.22,
                  border: `1px dashed ${CHART_COLORS[0]}`,
                  display: 'inline-block',
                }}
              />
              Regime de overtraining
            </span>
          </>
        }
        caption={
          <>
            À esquerda do mínimo de Lagrange está o regime de <em>overtraining</em> para inferência
            (menos parâmetros, mais tokens). À direita, modelos maiores ficam subtreinados — note
            como a extrapolação de <strong>Kaplan</strong> superdimensiona <em>N</em> em escalas
            altas (<em>C</em> ≥ 10²¹ FLOPs).
          </>
        }
      >
        <SvgPlotFrame
          width={540}
          height={252}
          margin={{ top: 20, right: 20, bottom: 42, left: 56 }}
          xDomain={sim.xDomain}
          yDomain={sim.yDomain}
          xTicks={xTicks}
          yTicks={yTicks}
          formatXTick={(v) => formatPt(v, 1)}
          formatYTick={(v) => formatPt(v, v >= 1 ? 2 : 3)}
          xLabel="log₁₀ N (escala de parâmetros)"
          yLabel="Excesso de perda L − E (nats)"
          showZeroLines={false}
          ariaLabel={`Curva iso-FLOP de excesso de perda em função de log10 N para C igual a ${formatComputePower(state.computeLog10)}`}
        >
          {({ innerWidth, innerHeight, xScale, yScale }) => {
            const curvePath = sim.curvePoints
              .map(
                (pt, idx) =>
                  `${idx === 0 ? 'M' : 'L'} ${xScale(pt.log10N).toFixed(1)} ${yScale(pt.excessLoss).toFixed(1)}`,
              )
              .join(' ');

            const overtrainX = clamp(
              xScale(sim.overtrainThresholdLog10N),
              0,
              innerWidth,
            );

            const optLogN = Math.log10(sim.chinchilla.paramsN);
            const optX = xScale(optLogN);
            const optY = yScale(sim.chinchilla.excessLoss);

            const kapLogN = Math.log10(sim.kaplan.paramsN);
            const kapX = xScale(kapLogN);
            const kapY = yScale(sim.kaplan.excessLoss);

            const userLogN = Math.log10(sim.user.paramsN);
            const userX = xScale(userLogN);
            const userY = yScale(sim.user.excessLoss);

            // Posicionamento inteligente dos rótulos para evitar colisões em qualquer estado
            const nearOpt = Math.abs(userX - optX) < 58;
            const userLabelAnchor =
              userX > innerWidth - 88 ? 'end' : userX < 74 ? 'start' : 'middle';
            const userLabelDx =
              userLabelAnchor === 'end' ? -8 : userLabelAnchor === 'start' ? 8 : 0;
            const userLabelY = Math.max(13, userY - (nearOpt ? 22 : 12));

            const optLabelAnchor =
              optX > innerWidth - 82 ? 'end' : optX < 68 ? 'start' : 'middle';
            const optLabelY = Math.min(innerHeight - 8, optY + 18);

            const kapLabelAnchor =
              kapX > innerWidth - 78 ? 'end' : kapX < 68 ? 'start' : 'middle';
            const kapLabelDx =
              kapLabelAnchor === 'end' ? -8 : kapLabelAnchor === 'start' ? 8 : 0;
            const kapLabelY = Math.max(
              14,
              Math.abs(kapX - userX) < 62 && Math.abs(kapY - userY) < 28
                ? kapY + 17
                : kapY - 11,
            );

            return (
              <>
                {/* Faixa sombreada do regime de overtraining para inferência */}
                {overtrainX > 2 && (
                  <g>
                    <rect
                      x={0}
                      y={0}
                      width={overtrainX}
                      height={innerHeight}
                      fill={CHART_COLORS[0]}
                      fillOpacity={0.09}
                    />
                    <line
                      x1={overtrainX}
                      y1={0}
                      x2={overtrainX}
                      y2={innerHeight}
                      stroke={CHART_COLORS[0]}
                      strokeWidth={1.2}
                      strokeDasharray={CHART_DASH_PATTERNS[1]}
                      opacity={0.7}
                    />
                    {overtrainX >= 84 && (
                      <text
                        x={6}
                        y={14}
                        fill={CHART_COLORS[0]}
                        fontSize={10}
                        fontWeight={600}
                        fontFamily={SVG_TOKENS.fontSans}
                      >
                        Overtraining (inferência)
                      </text>
                    )}
                  </g>
                )}

                {/* Curva iso-FLOP */}
                <path
                  d={curvePath}
                  fill="none"
                  stroke={CHART_COLORS[0]}
                  strokeWidth={2.4}
                />

                {/* Guia e marcador do ponto de Kaplan (quadrado) */}
                <line
                  x1={kapX}
                  y1={kapY}
                  x2={kapX}
                  y2={innerHeight}
                  stroke={CHART_COLORS[3]}
                  strokeWidth={1.3}
                  strokeDasharray="2 3"
                />
                <rect
                  x={kapX - 4.2}
                  y={kapY - 4.2}
                  width={8.4}
                  height={8.4}
                  fill={CHART_COLORS[3]}
                  stroke={SVG_TOKENS.paper}
                  strokeWidth={1.3}
                />
                <text
                  x={kapX + kapLabelDx}
                  y={kapLabelY}
                  textAnchor={kapLabelAnchor}
                  fill={CHART_COLORS[3]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  Kaplan ({formatScaleCount(sim.kaplan.paramsN)})
                </text>

                {/* Guia e marcador do mínimo ótimo de Chinchilla (losango) */}
                <line
                  x1={optX}
                  y1={optY}
                  x2={optX}
                  y2={innerHeight}
                  stroke={CHART_COLORS[2]}
                  strokeWidth={1.5}
                  strokeDasharray="4 3"
                />
                <polygon
                  points={`${optX},${optY - 5.8} ${optX + 5.8},${optY} ${optX},${optY + 5.8} ${optX - 5.8},${optY}`}
                  fill={CHART_COLORS[2]}
                  stroke={SVG_TOKENS.paper}
                  strokeWidth={1.3}
                />
                <text
                  x={optX}
                  y={optLabelY}
                  textAnchor={optLabelAnchor}
                  fill={CHART_COLORS[2]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  Ótimo ({formatScaleCount(sim.chinchilla.paramsN)})
                </text>

                {/* Guia e marcador do ponto atual do usuário (círculo) */}
                <line
                  x1={userX}
                  y1={userY}
                  x2={userX}
                  y2={innerHeight}
                  stroke={CHART_COLORS[1]}
                  strokeWidth={1.6}
                />
                <circle
                  cx={userX}
                  cy={userY}
                  r={5.4}
                  fill={CHART_COLORS[1]}
                  stroke={SVG_TOKENS.paper}
                  strokeWidth={1.6}
                />
                <text
                  x={userX + userLabelDx}
                  y={userLabelY}
                  textAnchor={userLabelAnchor}
                  fill={SVG_TOKENS.ink}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  Você: {formatScaleCount(sim.user.paramsN)}
                </text>
              </>
            );
          }}
        </SvgPlotFrame>
      </VizPanel>

      {/* Painel 2: Comparativo tabular (Sua escolha vs. Chinchilla vs. Kaplan) e decomposição 16Ψ vs. 14Ψ */}
      <VizPanel
        title="Comparativo sob o mesmo orçamento C e decomposição da memória estática"
        subtitle="Confronte a alocação atual com o mínimo de Lagrange (Hoffmann) e a lei de Kaplan; veja abaixo o impacto real de BF16 (16Ψ) vs. FP8 (14Ψ)."
      >
        <div style={{ width: '100%', overflowX: 'auto' }}>
          <table
            style={{
              width: '100%',
              borderCollapse: 'collapse',
              fontSize: '0.78rem',
              fontVariantNumeric: 'tabular-nums',
            }}
          >
            <thead>
              <tr
                style={{
                  borderBottom: '1.5px solid var(--border-strong)',
                  color: 'var(--muted)',
                  textAlign: 'right',
                }}
              >
                <th style={{ textAlign: 'left', padding: '6px 8px 6px 0', fontWeight: 700 }}>
                  Estratégia
                </th>
                <th style={{ padding: '6px 8px', fontWeight: 700 }}>N</th>
                <th style={{ padding: '6px 8px', fontWeight: 700 }}>D</th>
                <th style={{ padding: '6px 8px', fontWeight: 700 }}>D/N</th>
                <th style={{ padding: '6px 8px', fontWeight: 700 }}>Perda L</th>
                <th style={{ padding: '6px 8px', fontWeight: 700 }}>ΔL</th>
                <th style={{ padding: '6px 0 6px 8px', fontWeight: 700 }}>
                  Memória ({state.precision.toUpperCase()})
                </th>
              </tr>
            </thead>
            <tbody style={{ fontFamily: 'var(--font-mono)' }}>
              <tr style={{ borderBottom: '1px solid var(--line)', fontWeight: 600 }}>
                <td
                  style={{
                    textAlign: 'left',
                    padding: '7px 8px 7px 0',
                    fontFamily: 'var(--font-sans)',
                    color: CHART_COLORS[1],
                  }}
                >
                  ● Sua escolha
                </td>
                <td style={{ textAlign: 'right', padding: '7px 8px' }}>
                  {formatScaleCount(sim.user.paramsN)}
                </td>
                <td style={{ textAlign: 'right', padding: '7px 8px' }}>
                  {formatScaleCount(sim.user.tokensD)}
                </td>
                <td style={{ textAlign: 'right', padding: '7px 8px' }}>
                  {formatPt(sim.user.ratioDperN, sim.user.ratioDperN < 20 ? 1 : 0)}
                </td>
                <td style={{ textAlign: 'right', padding: '7px 8px' }}>
                  {formatPt(sim.user.loss, 4)}
                </td>
                <td style={{ textAlign: 'right', padding: '7px 8px' }}>
                  +{formatPt(sim.lossPenalty, 4)}
                </td>
                <td style={{ textAlign: 'right', padding: '7px 0 7px 8px' }}>
                  {formatGiB(sim.memory.totalGiB)} ({formatIntPt(sim.memory.minGpus80GiB)} GPU)
                </td>
              </tr>

              <tr style={{ borderBottom: '1px solid var(--line)' }}>
                <td
                  style={{
                    textAlign: 'left',
                    padding: '7px 8px 7px 0',
                    fontFamily: 'var(--font-sans)',
                    fontWeight: 600,
                    color: CHART_COLORS[2],
                  }}
                >
                  ◆ Ótimo Chinchilla
                </td>
                <td style={{ textAlign: 'right', padding: '7px 8px' }}>
                  {formatScaleCount(sim.chinchilla.paramsN)}
                </td>
                <td style={{ textAlign: 'right', padding: '7px 8px' }}>
                  {formatScaleCount(sim.chinchilla.tokensD)}
                </td>
                <td style={{ textAlign: 'right', padding: '7px 8px' }}>
                  {formatPt(sim.chinchilla.ratioDperN, 1)}
                </td>
                <td style={{ textAlign: 'right', padding: '7px 8px' }}>
                  {formatPt(sim.chinchilla.loss, 4)}
                </td>
                <td style={{ textAlign: 'right', padding: '7px 8px', color: 'var(--ok)' }}>
                  0,0000
                </td>
                <td style={{ textAlign: 'right', padding: '7px 0 7px 8px' }}>
                  {formatGiB(sim.chinchillaMemory.totalGiB)} (
                  {formatIntPt(sim.chinchillaMemory.minGpus80GiB)} GPU)
                </td>
              </tr>

              <tr>
                <td
                  style={{
                    textAlign: 'left',
                    padding: '7px 8px 7px 0',
                    fontFamily: 'var(--font-sans)',
                    fontWeight: 600,
                    color: CHART_COLORS[3],
                  }}
                >
                  ■ Kaplan (N ∝ C<sup>0,73</sup>)
                </td>
                <td style={{ textAlign: 'right', padding: '7px 8px' }}>
                  {formatScaleCount(sim.kaplan.paramsN)}
                </td>
                <td style={{ textAlign: 'right', padding: '7px 8px' }}>
                  {formatScaleCount(sim.kaplan.tokensD)}
                </td>
                <td style={{ textAlign: 'right', padding: '7px 8px' }}>
                  {formatPt(
                    sim.kaplan.ratioDperN,
                    sim.kaplan.ratioDperN < 1 ? 2 : sim.kaplan.ratioDperN < 20 ? 1 : 0,
                  )}
                </td>
                <td style={{ textAlign: 'right', padding: '7px 8px' }}>
                  {formatPt(sim.kaplan.loss, 4)}
                </td>
                <td style={{ textAlign: 'right', padding: '7px 8px' }}>
                  +{formatPt(sim.kaplanLossPenalty, 4)}
                </td>
                <td style={{ textAlign: 'right', padding: '7px 0 7px 8px' }}>
                  {formatGiB(sim.kaplanMemory.totalGiB)} (
                  {formatIntPt(sim.kaplanMemory.minGpus80GiB)} GPU)
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        {/* Decomposição visual BF16 (16Ψ) vs. FP8 (14Ψ) */}
        <div
          style={{
            marginTop: '12px',
            paddingTop: '10px',
            borderTop: '1px solid var(--line)',
            display: 'flex',
            flexDirection: 'column',
            gap: '8px',
          }}
        >
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              justifyContent: 'space-between',
              gap: '4px 12px',
              fontSize: '0.76rem',
            }}
          >
            <span style={{ fontWeight: 700, color: 'var(--ink)' }}>
              Decomposição de memória estática para N = {formatScaleCount(sim.user.paramsN)}
            </span>
            <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--muted)' }}>
              Economia FP8 vs. BF16: −12,5% ({formatGiB(sim.memoryBf16.totalGiB - sim.memoryFp8.totalGiB)})
            </span>
          </div>

          {(['bf16', 'fp8'] as const).map((prec) => {
            const mem = prec === 'bf16' ? sim.memoryBf16 : sim.memoryFp8;
            const isSelected = state.precision === prec;
            // Largura proporcional a 16Ψ para comparar diretamente 16Ψ vs 14Ψ
            const wPct = (mem.weightsBytesPerParam / 16) * 100;
            const gPct = (mem.gradientsBytesPerParam / 16) * 100;
            const optPct = (mem.optimizerMasterBytesPerParam / 16) * 100;

            return (
              <div
                key={prec}
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '4px',
                  opacity: isSelected ? 1 : 0.72,
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    gap: '8px',
                    fontSize: '0.74rem',
                    fontFamily: 'var(--font-mono)',
                  }}
                >
                  <span style={{ fontWeight: isSelected ? 700 : 500, color: 'var(--ink)' }}>
                    {prec.toUpperCase()} ({mem.bytesPerParam}Ψ = {mem.weightsBytesPerParam} +{' '}
                    {mem.gradientsBytesPerParam} + {mem.optimizerMasterBytesPerParam} B/param)
                    {isSelected ? ' · ativo' : ''}
                  </span>
                  <span style={{ color: 'var(--muted)' }}>
                    {formatGiB(mem.totalGiB)} · mín. {formatIntPt(mem.minGpus80GiB)}{' '}
                    {mem.minGpus80GiB === 1 ? 'GPU' : 'GPUs'}
                  </span>
                </div>

                <div
                  role="img"
                  aria-label={`Barra de decomposição de memória ${prec.toUpperCase()}: ${mem.weightsBytesPerParam} bytes de pesos, ${mem.gradientsBytesPerParam} bytes de gradientes e ${mem.optimizerMasterBytesPerParam} bytes de cópia mestre FP32 e estados Adam`}
                  style={{
                    display: 'flex',
                    height: '12px',
                    width: '100%',
                    borderRadius: 'var(--radius-xs)',
                    overflow: 'hidden',
                    backgroundColor: 'var(--surface)',
                    border: isSelected
                      ? '1px solid var(--border-strong)'
                      : '1px solid var(--line)',
                  }}
                >
                  <div
                    style={{
                      width: `${wPct}%`,
                      backgroundColor: CHART_COLORS[0],
                    }}
                    title={`Pesos (${mem.weightsBytesPerParam}Ψ): ${formatGiB(mem.weightsGiB)}`}
                  />
                  <div
                    style={{
                      width: `${gPct}%`,
                      backgroundColor: CHART_COLORS[1],
                    }}
                    title={`Gradientes (${mem.gradientsBytesPerParam}Ψ): ${formatGiB(mem.gradientsGiB)}`}
                  />
                  <div
                    style={{
                      width: `${optPct}%`,
                      backgroundColor: CHART_COLORS[5],
                    }}
                    title={`Mestre FP32 + Adam m, v (${mem.optimizerMasterBytesPerParam}Ψ): ${formatGiB(mem.optimizerMasterGiB)}`}
                  />
                </div>
              </div>
            );
          })}

          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              gap: '8px 14px',
              fontSize: '0.72rem',
              color: 'var(--muted)',
              paddingTop: '2px',
            }}
          >
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <span
                aria-hidden="true"
                style={{
                  width: '10px',
                  height: '10px',
                  borderRadius: '2px',
                  backgroundColor: CHART_COLORS[0],
                  display: 'inline-block',
                }}
              />
              Pesos (2Ψ / 1Ψ)
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <span
                aria-hidden="true"
                style={{
                  width: '10px',
                  height: '10px',
                  borderRadius: '2px',
                  backgroundColor: CHART_COLORS[1],
                  display: 'inline-block',
                }}
              />
              Gradientes (2Ψ / 1Ψ)
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <span
                aria-hidden="true"
                style={{
                  width: '10px',
                  height: '10px',
                  borderRadius: '2px',
                  backgroundColor: CHART_COLORS[5],
                  display: 'inline-block',
                }}
              />
              Cópia mestre FP32 + momentos Adam m, v (12Ψ fixos)
            </span>
          </div>
        </div>
      </VizPanel>
    </LabShell>
  );
}

export const scalingBudgetLabWidget: WidgetDefinition<ScalingBudgetLabProps> = {
  id: 'scaling-budget-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Laboratório Interativo de Leis de Escala e Orçamento de Treinamento',
  propsSchema: scalingBudgetLabPropsSchema,
  defaultProps: DEFAULT_SCALING_BUDGET_PROPS,
  Component: ScalingBudgetLab,
};
