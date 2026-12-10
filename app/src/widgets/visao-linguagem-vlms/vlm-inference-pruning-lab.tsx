import { type CSSProperties, type JSX, useMemo } from 'react';
import { z } from 'zod';
import {
  CHART_COLORS,
  ControlsGrid,
  KpiCard,
  KpiStrip,
  type LabPresetItem,
  LabShell,
  ParamSlider,
  RegimeBanner,
  type RegimeTone,
  SVG_TOKENS,
  VizPanel,
  clamp,
  formatIntPt,
  formatPctPt,
  formatPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

/** Constantes congeladas da referência Prisma-8B (SPEC.md e cap10/cap16) e H100 SXM. */
export const PRISMA_8B_LAYERS = 32;
export const PRISMA_8B_D = 4096;
export const PRISMA_8B_HEADS = 32;
export const PRISMA_8B_KV_HEADS = 8;
export const PRISMA_8B_HEAD_DIM = 128;
export const PRISMA_8B_DFF = 14336;
/** Pesos BF16 do backbone LLM Prisma-8B (8.030.261.248 parâmetros × 2 B = 16,0605 GB ≈ 14,9575 GiB, cf. cap17 e Apêndice B). */
export const PRISMA_8B_LLM_PARAMS = 8_030_261_248;
export const PRISMA_8B_WEIGHTS_GIB = (PRISMA_8B_LLM_PARAMS * 2) / 1024 ** 3;

/** KV cache em BF16: 2 (K,V) × 8 cabeças × 128 dims × 2 bytes = 4.096 B = 4 KiB/token/camada (128 KiB total). */
export const PRISMA_8B_KV_KIB_PER_TOKEN_LAYER = 4;
export const PRISMA_8B_KV_KIB_PER_TOKEN_TOTAL =
  PRISMA_8B_LAYERS * PRISMA_8B_KV_KIB_PER_TOKEN_LAYER; // 128 KiB

/** Hardware de referência: NVIDIA H100 SXM (BF16 Tensor Core e largura de banda HBM3). */
export const H100_BF16_TFLOPS = 989.0;
export const H100_HBM_TBPS = 3.35;

/** Parâmetros matriciais ativos por camada do Prisma-8B (Q, O, K, V e SwiGLU). */
export const PRISMA_8B_MAT_PARAMS_PER_LAYER =
  2 * PRISMA_8B_D * PRISMA_8B_D +
  2 * PRISMA_8B_D * (PRISMA_8B_KV_HEADS * PRISMA_8B_HEAD_DIM) +
  3 * PRISMA_8B_D * PRISMA_8B_DFF; // 218.103.808

const BYTES_PER_KIB = 1024;
const BYTES_PER_GIB = 1024 * 1024 * 1024;

export const vlmInferencePruningLabPropsSchema = z
  .object({
    visualTokens: z.number().finite().min(256).max(4096).default(1024),
    textTokens: z.number().finite().min(64).max(1024).default(256),
    pruneLayerK: z.number().finite().min(1).max(16).default(2),
    retainRatio: z.number().finite().min(0.1).max(1.0).default(0.5),
    batchSize: z.number().finite().min(1).max(32).default(4),
  })
  .strict();

export type VlmInferencePruningLabProps = z.infer<
  typeof vlmInferencePruningLabPropsSchema
>;

export const DEFAULT_VLM_INFERENCE_PRUNING_PROPS: VlmInferencePruningLabProps = {
  visualTokens: 1024,
  textTokens: 256,
  pruneLayerK: 2,
  retainRatio: 0.5,
  batchSize: 4,
};

export const INFERENCE_PRUNING_PRESET_IDS = [
  'baseline',
  'fastv-padrao',
  'poda-agressiva-4k',
] as const;
export type InferencePruningPresetId =
  (typeof INFERENCE_PRUNING_PRESET_IDS)[number];

export interface InferencePruningPreset extends LabPresetItem {
  id: InferencePruningPresetId;
  params: VlmInferencePruningLabProps;
}

export const VLM_INFERENCE_PRUNING_PRESETS: readonly InferencePruningPreset[] = [
  {
    id: 'baseline',
    label: 'Sem poda (linha de base)',
    title:
      'Linha de base densa sem descarte (R = 100%): todas as 32 camadas do Prisma-8B processam 1.024 tokens visuais + 256 de texto',
    params: {
      visualTokens: 1024,
      textTokens: 256,
      pruneLayerK: 2,
      retainRatio: 1.0,
      batchSize: 4,
    },
  },
  {
    id: 'fastv-padrao',
    label: 'FastV padrão (K = 2, R = 50%)',
    title:
      'Configuração canônica do FastV: mantém 100% nas camadas 1–2 e descarta metade dos tokens visuais nas 30 camadas restantes',
    params: {
      visualTokens: 1024,
      textTokens: 256,
      pruneLayerK: 2,
      retainRatio: 0.5,
      batchSize: 4,
    },
  },
  {
    id: 'poda-agressiva-4k',
    label: 'Poda agressiva 4K (K = 2, R = 25%)',
    title:
      'Entrada de alta resolução 4K (4.096 tokens visuais) com corte agressivo de 75% após a camada 2: máxima aceleração de TTFT e economia de KV cache',
    params: {
      visualTokens: 4096,
      textTokens: 256,
      pruneLayerK: 2,
      retainRatio: 0.25,
      batchSize: 4,
    },
  },
] as const;

export interface LayerTokenProfile {
  layer: number;
  isPruned: boolean;
  visualTokensActive: number;
  textTokensActive: number;
  totalTokensActive: number;
  prunedVisualTokens: number;
}

export interface InferencePruningResult {
  visualTokens: number;
  textTokens: number;
  pruneLayerK: number;
  retainRatio: number;
  batchSize: number;
  /** Tokens visuais retidos nas camadas K+1..32: ceil(R * N_v'). */
  keptVisualTokens: number;
  /** Tokens visuais descartados nas camadas K+1..32: N_v' - keptVisualTokens. */
  prunedVisualTokens: number;
  /** Comprimento da sequência antes da poda (camadas 1..K e linha de base). */
  seqLenBefore: number;
  /** Comprimento da sequência após a poda (camadas K+1..32). */
  seqLenAfter: number;
  /** FLOPs de prefill no lote B sem poda (TFLOPs). */
  basePrefillTflops: number;
  /** FLOPs de prefill no lote B com FastV (TFLOPs). */
  fastvPrefillTflops: number;
  /** Fração de FLOPs economizada em [0, 1). */
  flopsReductionRatio: number;
  /** Aceleração teórica de prefill (base / fastv). */
  prefillSpeedup: number;
  /** KV cache total no lote B sem poda (MiB e GiB). */
  baseKvCacheMib: number;
  baseKvCacheGib: number;
  /** KV cache total no lote B com FastV (MiB e GiB). */
  fastvKvCacheMib: number;
  fastvKvCacheGib: number;
  /** Fração de KV cache economizada em [0, 1). */
  kvReductionRatio: number;
  /** TTFT estimado (ms) na H100 a 989 TFLOP/s BF16 (sem vs. com poda). */
  baseTtftMs: number;
  fastvTtftMs: number;
  /** TPOT estimado no decode (ms/token) lendo 14,96 GiB de pesos (8,03B LLM BF16) + KV cache a 3,35 TB/s. */
  baseTpotMs: number;
  fastvTpotMs: number;
  /** Fração da banda de decode gasta com leitura de KV cache (com FastV). */
  kvDecodeBandwidthShare: number;
  /** Retenção estimada de massa de atenção visual R^alpha(K) em (0, 1]. */
  attentionRetentionRatio: number;
  /** Perfil camada-a-camada (1..32) para visualização. */
  layers: LayerTokenProfile[];
}

/**
 * FLOPs exatos de prefill em 1 camada do Prisma-8B para 1 sequência de comprimento T
 * (projeções QKV/O/SwiGLU + atenção quadrática 4·T²·d, coerente com cap10 e connector-budget-lab).
 */
export function prisma8bLayerPrefillFlops(seqLen: number): number {
  const linearFlops = 2 * PRISMA_8B_MAT_PARAMS_PER_LAYER * seqLen;
  const attnFlops = 4 * seqLen * seqLen * PRISMA_8B_D;
  return linearFlops + attnFlops;
}

/**
 * Modelo analítico completo de inferência multimodal com poda FastV no Prisma-8B
 * (L=32, d=4096, h=32, n_kv=8, d_k=128, pesos=14,96 GiB [8,03B LLM BF16], H100 989 TFLOP/s e 3,35 TB/s).
 */
export function computeInferencePruning(
  rawParams: VlmInferencePruningLabProps,
): InferencePruningResult {
  const visualTokens = Math.round(clamp(rawParams.visualTokens, 256, 4096));
  const textTokens = Math.round(clamp(rawParams.textTokens, 64, 1024));
  const pruneLayerK = Math.round(clamp(rawParams.pruneLayerK, 1, 16));
  const retainRatio = clamp(rawParams.retainRatio, 0.1, 1.0);
  const batchSize = Math.round(clamp(rawParams.batchSize, 1, 32));

  const keptVisualTokens =
    retainRatio >= 1.0 - 1e-9
      ? visualTokens
      : Math.min(visualTokens, Math.ceil(retainRatio * visualTokens));
  const prunedVisualTokens = visualTokens - keptVisualTokens;

  const seqLenBefore = visualTokens + textTokens;
  const seqLenAfter = keptVisualTokens + textTokens;

  const flopsLayerBefore = prisma8bLayerPrefillFlops(seqLenBefore);
  const flopsLayerAfter = prisma8bLayerPrefillFlops(seqLenAfter);
  const remainingLayers = PRISMA_8B_LAYERS - pruneLayerK;

  const basePrefillFlops = batchSize * PRISMA_8B_LAYERS * flopsLayerBefore;
  const fastvPrefillFlops =
    batchSize *
    (pruneLayerK * flopsLayerBefore + remainingLayers * flopsLayerAfter);

  const basePrefillTflops = basePrefillFlops / 1e12;
  const fastvPrefillTflops = fastvPrefillFlops / 1e12;
  const flopsReductionRatio =
    basePrefillFlops > 0 ? 1 - fastvPrefillFlops / basePrefillFlops : 0;
  const prefillSpeedup =
    fastvPrefillFlops > 0 ? basePrefillFlops / fastvPrefillFlops : 1;

  // KV cache total no lote B (4 KiB/token/camada)
  const baseKvKib =
    batchSize * PRISMA_8B_LAYERS * seqLenBefore * PRISMA_8B_KV_KIB_PER_TOKEN_LAYER;
  const fastvKvKib =
    batchSize *
    (pruneLayerK * seqLenBefore + remainingLayers * seqLenAfter) *
    PRISMA_8B_KV_KIB_PER_TOKEN_LAYER;

  const baseKvCacheMib = baseKvKib / 1024;
  const baseKvCacheGib = baseKvCacheMib / 1024;
  const fastvKvCacheMib = fastvKvKib / 1024;
  const fastvKvCacheGib = fastvKvCacheMib / 1024;
  const kvReductionRatio = baseKvKib > 0 ? 1 - fastvKvKib / baseKvKib : 0;

  // TTFT (ms) na H100 (989 TFLOP/s BF16)
  const baseTtftMs = (basePrefillTflops / H100_BF16_TFLOPS) * 1000;
  const fastvTtftMs = (fastvPrefillTflops / H100_BF16_TFLOPS) * 1000;

  // TPOT (ms) no decode: leitura de 14,96 GiB de pesos (8,03B LLM BF16) + KV cache total em 3,35 TB/s
  const weightsBytes = PRISMA_8B_WEIGHTS_GIB * BYTES_PER_GIB;
  const baseKvBytes = baseKvKib * BYTES_PER_KIB;
  const fastvKvBytes = fastvKvKib * BYTES_PER_KIB;
  const hbmBytesPerMs = (H100_HBM_TBPS * 1e12) / 1000;

  const baseTpotMs = (weightsBytes + baseKvBytes) / hbmBytesPerMs;
  const fastvTpotMs = (weightsBytes + fastvKvBytes) / hbmBytesPerMs;
  const kvDecodeBandwidthShare = fastvKvBytes / (weightsBytes + fastvKvBytes);

  // Retenção de massa de atenção visual sob distribuição de cauda pesada (lei de potência):
  // alpha(K) decai com K (camada 1 tem agregação menos madura que K >= 2).
  const concentrationExponent = 0.28 + 0.22 / pruneLayerK;
  const effectiveRetain = keptVisualTokens / visualTokens;
  const attentionRetentionRatio =
    effectiveRetain >= 1.0 - 1e-9
      ? 1.0
      : clamp(Math.pow(effectiveRetain, concentrationExponent), 0, 1);

  const layers: LayerTokenProfile[] = [];
  for (let layer = 1; layer <= PRISMA_8B_LAYERS; layer += 1) {
    const isPruned = layer > pruneLayerK && prunedVisualTokens > 0;
    const visActive = isPruned ? keptVisualTokens : visualTokens;
    layers.push({
      layer,
      isPruned,
      visualTokensActive: visActive,
      textTokensActive: textTokens,
      totalTokensActive: visActive + textTokens,
      prunedVisualTokens: isPruned ? prunedVisualTokens : 0,
    });
  }

  return {
    visualTokens,
    textTokens,
    pruneLayerK,
    retainRatio,
    batchSize,
    keptVisualTokens,
    prunedVisualTokens,
    seqLenBefore,
    seqLenAfter,
    basePrefillTflops,
    fastvPrefillTflops,
    flopsReductionRatio,
    prefillSpeedup,
    baseKvCacheMib,
    baseKvCacheGib,
    fastvKvCacheMib,
    fastvKvCacheGib,
    kvReductionRatio,
    baseTtftMs,
    fastvTtftMs,
    baseTpotMs,
    fastvTpotMs,
    kvDecodeBandwidthShare,
    attentionRetentionRatio,
    layers,
  };
}

function formatMemoryPt(mib: number): string {
  if (mib >= 1024) {
    return `${formatPt(mib / 1024, 2)} GiB`;
  }
  return `${formatPt(mib, 1)} MiB`;
}

function getPruningRegime(res: InferencePruningResult): {
  tone: RegimeTone;
  tag: string;
  text: string;
  meta: string;
} {
  if (res.prunedVisualTokens === 0) {
    return {
      tone: 'info',
      tag: 'Linha de base densa · sem poda (R = 100%)',
      text: `Todas as 32 camadas do Prisma-8B processam ${formatIntPt(res.seqLenBefore)} tokens (${formatIntPt(res.visualTokens)} visuais + ${formatIntPt(res.textTokens)} textuais), exigindo ${formatPt(res.basePrefillTflops, 2)} TFLOPs (${formatPt(res.baseTtftMs, 1)} ms TTFT) e ${formatMemoryPt(res.baseKvCacheMib)} de KV cache no lote B = ${res.batchSize}.`,
      meta: '0,0% economia',
    };
  }

  if (res.pruneLayerK === 1 && res.retainRatio <= 0.5) {
    return {
      tone: 'warn',
      tag: 'Poda precoce em K = 1 · risco de cortar contexto visual',
      text: `Cortar já após a 1.ª camada reduz ${formatPctPt(res.flopsReductionRatio, 1)} dos FLOPs, mas retém apenas ${formatPctPt(res.attentionRetentionRatio, 1)} da massa de atenção estimada — antes da camada 2 a agregação visual-textual ainda não se consolidou. Subir para K = 2 protege a acurácia.`,
      meta: `-${formatPctPt(res.flopsReductionRatio, 1)} FLOPs`,
    };
  }

  if (res.retainRatio <= 0.25) {
    return {
      tone: 'warn',
      tag: 'Poda agressiva (R ≤ 25%) · atenção em OCR e detalhes miúdos',
      text: `O prefill acelera ${formatPt(res.prefillSpeedup, 2)}× (TTFT de ${formatPt(res.baseTtftMs, 1)} ms → ${formatPt(res.fastvTtftMs, 1)} ms) e o KV cache cai ${formatPctPt(res.kvReductionRatio, 1)}, porém a massa de atenção retida recua para ${formatPctPt(res.attentionRetentionRatio, 1)} — excelente em cenas amplas, arriscado em leitura de texto denso.`,
      meta: `${formatPt(res.prefillSpeedup, 2)}× prefill`,
    };
  }

  if (res.fastvKvCacheGib >= 12) {
    return {
      tone: 'danger',
      tag: 'Pressão alta de KV cache em lote grande',
      text: `Mesmo com economia de ${formatPctPt(res.kvReductionRatio, 1)} pelo FastV, o lote B = ${res.batchSize} ainda retém ${formatPt(res.fastvKvCacheGib, 2)} GiB de KV cache (${formatPctPt(res.kvDecodeBandwidthShare, 1)} da banda de decode, TPOT = ${formatPt(res.fastvTpotMs, 2)} ms).`,
      meta: `${formatPt(res.fastvKvCacheGib, 2)} GiB KV`,
    };
  }

  return {
    tone: 'ok',
    tag: 'Ponto doce do FastV · alta aceleração com foco visual preservado',
    text: `Podar após K = ${res.pruneLayerK} mantendo R = ${formatPctPt(res.retainRatio, 0)} corta ${formatPctPt(res.flopsReductionRatio, 1)} dos FLOPs de prefill (${formatPt(res.baseTtftMs, 1)} ms → ${formatPt(res.fastvTtftMs, 1)} ms) e ${formatPctPt(res.kvReductionRatio, 1)} do KV cache, preservando ${formatPctPt(res.attentionRetentionRatio, 1)} da massa de atenção visual e 100% do prompt textual.`,
    meta: `-${formatPctPt(res.flopsReductionRatio, 1)} FLOPs`,
  };
}

const LEGEND_ITEM_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: '6px',
  fontSize: '0.75rem',
  color: 'var(--ink)',
};

function VlmInferencePruningLab(
  props: VlmInferencePruningLabProps,
): JSX.Element {
  const initialState = useMemo<VlmInferencePruningLabProps>(
    () => ({
      visualTokens: Math.round(
        clamp(
          props.visualTokens ?? DEFAULT_VLM_INFERENCE_PRUNING_PROPS.visualTokens,
          256,
          4096,
        ),
      ),
      textTokens: Math.round(
        clamp(
          props.textTokens ?? DEFAULT_VLM_INFERENCE_PRUNING_PROPS.textTokens,
          64,
          1024,
        ),
      ),
      pruneLayerK: Math.round(
        clamp(
          props.pruneLayerK ?? DEFAULT_VLM_INFERENCE_PRUNING_PROPS.pruneLayerK,
          1,
          16,
        ),
      ),
      retainRatio: clamp(
        props.retainRatio ?? DEFAULT_VLM_INFERENCE_PRUNING_PROPS.retainRatio,
        0.1,
        1.0,
      ),
      batchSize: Math.round(
        clamp(
          props.batchSize ?? DEFAULT_VLM_INFERENCE_PRUNING_PROPS.batchSize,
          1,
          32,
        ),
      ),
    }),
    [
      props.visualTokens,
      props.textTokens,
      props.pruneLayerK,
      props.retainRatio,
      props.batchSize,
    ],
  );

  const [state, setState, resetState] =
    useSyncedProps<VlmInferencePruningLabProps>(initialState);
  const res = useMemo(() => computeInferencePruning(state), [state]);
  const regime = useMemo(() => getPruningRegime(res), [res]);

  const activePresetId = useMemo<InferencePruningPresetId | null>(() => {
    for (const preset of VLM_INFERENCE_PRUNING_PRESETS) {
      const p = preset.params;
      if (
        p.visualTokens === state.visualTokens &&
        p.textTokens === state.textTokens &&
        p.pruneLayerK === state.pruneLayerK &&
        Math.abs(p.retainRatio - state.retainRatio) < 1e-6 &&
        p.batchSize === state.batchSize
      ) {
        return preset.id;
      }
    }
    return null;
  }, [state]);

  const isDefaultState =
    state.visualTokens === initialState.visualTokens &&
    state.textTokens === initialState.textTokens &&
    state.pruneLayerK === initialState.pruneLayerK &&
    Math.abs(state.retainRatio - initialState.retainRatio) < 1e-6 &&
    state.batchSize === initialState.batchSize;

  const handleSelectPreset = (presetId: string): void => {
    const found = VLM_INFERENCE_PRUNING_PRESETS.find((item) => item.id === presetId);
    if (!found) return;
    setState({ ...found.params });
  };

  return (
    <LabShell
      ariaLabel="Laboratório interativo de física da inferência multimodal e poda de tokens visuais FastV no Prisma-8B"
      title="Inferência Multimodal e Poda de Tokens Visuais FastV (Prisma-8B · H100)"
      subtitle="Simule o impacto da camada de poda K, da taxa de retenção visual R e do lote B sobre os FLOPs de prefill (TTFT), memória de KV cache, latência de decode (TPOT) e massa de atenção visual."
      presets={VLM_INFERENCE_PRUNING_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          <strong>Referência Prisma-8B + 1× H100 SXM (BF16):</strong>{' '}
          <code>L = 32</code>, <code>d = 4.096</code>, <code>n_kv = 8</code>,{' '}
          <code>d_k = 128</code>, pesos <code>14,96 GiB (8,03B LLM BF16)</code>,{' '}
          <em>KV cache</em> <code>4 KiB/token/camada</code> (<code>128 KiB</code>{' '}
          total), pico <code>989 TFLOP/s</code> e banda HBM <code>3,35 TB/s</code>.
        </>
      }
    >
      <RegimeBanner tone={regime.tone} tag={regime.tag} meta={regime.meta}>
        {regime.text}
      </RegimeBanner>

      {/* Sliders (5 controles com rótulos PT-BR exatos do contrato) */}
      <ControlsGrid cols={3}>
        <ParamSlider
          label="Tokens visuais de entrada (Nᵥ')"
          value={state.visualTokens}
          min={256}
          max={4096}
          step={128}
          formatValue={(v) => `${formatIntPt(v)} tok`}
          showBounds
          hint={`Após poda em K=${res.pruneLayerK}: ${formatIntPt(res.keptVisualTokens)} mantidos (−${formatIntPt(res.prunedVisualTokens)}).`}
          onChange={(next) =>
            setState((prev) => ({ ...prev, visualTokens: Math.round(next) }))
          }
        />
        <ParamSlider
          label="Tokens textuais do prompt (T_txt)"
          value={state.textTokens}
          min={64}
          max={1024}
          step={64}
          formatValue={(v) => `${formatIntPt(v)} tok`}
          showBounds
          hint="100% dos tokens textuais são preservados intactos em todas as 32 camadas."
          onChange={(next) =>
            setState((prev) => ({ ...prev, textTokens: Math.round(next) }))
          }
        />
        <ParamSlider
          label="Camada de poda FastV (K)"
          value={state.pruneLayerK}
          min={1}
          max={16}
          step={1}
          formatValue={(v) => `K = ${formatIntPt(v)}`}
          showBounds
          hint={`Camadas 1–${res.pruneLayerK} densas; camadas ${res.pruneLayerK + 1}–32 (${PRISMA_8B_LAYERS - res.pruneLayerK} camadas) podadas.`}
          onChange={(next) =>
            setState((prev) => ({ ...prev, pruneLayerK: Math.round(next) }))
          }
        />
        <ParamSlider
          label="Fração de tokens visuais mantidos (R)"
          value={state.retainRatio}
          min={0.1}
          max={1.0}
          step={0.05}
          formatValue={(v) => formatPctPt(v, 0)}
          showBounds
          hint="100% = linha de base sem poda; 50% = FastV padrão."
          onChange={(next) =>
            setState((prev) => ({
              ...prev,
              retainRatio: Math.round(next * 100) / 100,
            }))
          }
        />
        <ParamSlider
          label="Tamanho do lote (B)"
          value={state.batchSize}
          min={1}
          max={32}
          step={1}
          formatValue={(v) => `B = ${formatIntPt(v)}`}
          showBounds
          hint="Escala linearmente o prefill e o KV cache total residente na HBM."
          onChange={(next) =>
            setState((prev) => ({ ...prev, batchSize: Math.round(next) }))
          }
        />
      </ControlsGrid>

      {/* KPI Strip SEM columns={4} fixo — flui limpo em Mobile 390px */}
      <KpiStrip ariaLabel="Métricas de FLOPs de prefill, TTFT, KV cache, TPOT de decode e massa de atenção visual">
        <KpiCard
          label="Prefill (FLOPs · TTFT)"
          value={`${formatPt(res.fastvPrefillTflops, 2)} TFLOPs`}
          sublabel={
            res.prunedVisualTokens === 0
              ? `TTFT ${formatPt(res.fastvTtftMs, 1)} ms · linha de base`
              : `−${formatPctPt(res.flopsReductionRatio, 1)} · TTFT ${formatPt(res.fastvTtftMs, 1)} ms (${formatPt(res.prefillSpeedup, 2)}×)`
          }
          tone={res.flopsReductionRatio >= 0.35 ? 'ok' : 'accent'}
        />
        <KpiCard
          label={`KV Cache (Lote B = ${res.batchSize})`}
          value={formatMemoryPt(res.fastvKvCacheMib)}
          sublabel={
            res.prunedVisualTokens === 0
              ? `128 KiB/tok · sem poda`
              : `Base ${formatMemoryPt(res.baseKvCacheMib)} (−${formatPctPt(res.kvReductionRatio, 1)})`
          }
          tone={
            res.fastvKvCacheGib >= 12
              ? 'danger'
              : res.kvReductionRatio >= 0.3
                ? 'ok'
                : 'info'
          }
        />
        <KpiCard
          label="Decode (TPOT · 3,35 TB/s)"
          value={`${formatPt(res.fastvTpotMs, 2)} ms/tok`}
          sublabel={`Base ${formatPt(res.baseTpotMs, 2)} ms · KV = ${formatPctPt(res.kvDecodeBandwidthShare, 1)} da banda`}
          tone="neutral"
        />
        <KpiCard
          label="Massa de Atenção Visual"
          value={formatPctPt(res.attentionRetentionRatio, 1)}
          sublabel={`${formatIntPt(res.keptVisualTokens)}/${formatIntPt(res.visualTokens)} visuais + ${formatIntPt(res.textTokens)} txt`}
          tone={
            res.attentionRetentionRatio < 0.62
              ? 'warn'
              : res.attentionRetentionRatio >= 0.75
                ? 'ok'
                : 'info'
          }
        />
      </KpiStrip>

      {/* Painel 1: Perfil camada-a-camada (1..32) de tokens ativos */}
      <VizPanel
        title="1. Tokens Ativos Camada-a-Camada no Prisma-8B (Camadas 1 a 32)"
        subtitle={`Camadas 1–${res.pruneLayerK}: ${formatIntPt(res.seqLenBefore)} tokens (100%) · Camadas ${res.pruneLayerK + 1}–32: ${formatIntPt(res.seqLenAfter)} tokens (${formatIntPt(res.keptVisualTokens)} visuais + ${formatIntPt(res.textTokens)} textuais)`}
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="14" height="10" viewBox="0 0 14 10" aria-hidden="true">
                <rect
                  x="1"
                  y="1"
                  width="12"
                  height="8"
                  rx="2"
                  fill={CHART_COLORS[2]}
                  fillOpacity="0.82"
                />
              </svg>
              Texto (100% mantido)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="14" height="10" viewBox="0 0 14 10" aria-hidden="true">
                <rect
                  x="1"
                  y="1"
                  width="12"
                  height="8"
                  rx="2"
                  fill={CHART_COLORS[0]}
                  fillOpacity="0.82"
                />
              </svg>
              Visuais ativos
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="14" height="10" viewBox="0 0 14 10" aria-hidden="true">
                <rect
                  x="1"
                  y="1"
                  width="12"
                  height="8"
                  rx="2"
                  fill={CHART_COLORS[3]}
                  fillOpacity="0.22"
                  stroke={CHART_COLORS[3]}
                  strokeWidth="1.2"
                  strokeDasharray="2.5 1.5"
                />
              </svg>
              Visuais podados (FastV)
            </span>
          </>
        }
        caption="Cada coluna representa uma camada do LLM (L1 a L32). A área tracejada em magenta ilustra a economia direta tanto em FLOPs de prefill quanto em slots alocados no KV cache."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 212"
          role="img"
          aria-label={`Perfil de tokens ativos nas 32 camadas do Prisma-8B: camadas 1 até ${res.pruneLayerK} processam ${formatIntPt(res.seqLenBefore)} tokens; camadas ${res.pruneLayerK + 1} até 32 processam ${formatIntPt(res.seqLenAfter)} tokens com ${formatIntPt(res.prunedVisualTokens)} tokens visuais podados por camada.`}
        >
          {(() => {
            const plotLeft = 52;
            const plotRight = 522;
            const plotW = plotRight - plotLeft; // 470
            const plotTop = 28;
            const plotBottom = 166;
            const plotH = plotBottom - plotTop; // 138
            const maxTok = res.seqLenBefore;
            const colStep = plotW / PRISMA_8B_LAYERS;
            const barW = Math.max(8, colStep - 3);
            const cutX = plotLeft + res.pruneLayerK * colStep;
            const yTicks = [0, 0.25, 0.5, 0.75, 1];

            return (
              <g>
                {/* Grade horizontal e eixo Y */}
                {yTicks.map((frac) => {
                  const y = plotBottom - frac * plotH;
                  const val = Math.round(frac * maxTok);
                  return (
                    <g key={frac}>
                      <line
                        x1={plotLeft}
                        y1={y}
                        x2={plotRight}
                        y2={y}
                        stroke={SVG_TOKENS.line}
                        strokeWidth="1"
                        strokeDasharray={frac === 0 ? undefined : '2.5 2.5'}
                      />
                      <text
                        x={plotLeft - 6}
                        y={y + 3.5}
                        textAnchor="end"
                        fill={SVG_TOKENS.muted}
                        fontSize="10"
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatIntPt(val)}
                      </text>
                    </g>
                  );
                })}

                {/* Barras das 32 camadas */}
                {res.layers.map((item, idx) => {
                  const x = plotLeft + idx * colStep + 1.5;
                  const txtH = (item.textTokensActive / maxTok) * plotH;
                  const visH = (item.visualTokensActive / maxTok) * plotH;
                  const prunedH = (item.prunedVisualTokens / maxTok) * plotH;

                  const txtY = plotBottom - txtH;
                  const visY = txtY - visH;
                  const prunedY = visY - prunedH;

                  return (
                    <g key={item.layer}>
                      {/* Tokens podados (área economizada) */}
                      {prunedH > 0.5 && (
                        <rect
                          x={x}
                          y={prunedY}
                          width={barW}
                          height={prunedH}
                          rx="1.5"
                          fill={CHART_COLORS[3]}
                          fillOpacity="0.16"
                          stroke={CHART_COLORS[3]}
                          strokeWidth="0.9"
                          strokeDasharray="2 1.5"
                        />
                      )}
                      {/* Tokens visuais ativos */}
                      <rect
                        x={x}
                        y={visY}
                        width={barW}
                        height={Math.max(1, visH)}
                        rx="1.5"
                        fill={CHART_COLORS[0]}
                        fillOpacity={item.isPruned ? '0.88' : '0.68'}
                      />
                      {/* Tokens textuais (sempre 100%) */}
                      <rect
                        x={x}
                        y={txtY}
                        width={barW}
                        height={Math.max(1, txtH)}
                        rx="1.5"
                        fill={CHART_COLORS[2]}
                        fillOpacity="0.88"
                      />
                    </g>
                  );
                })}

                {/* Linha vertical de corte FastV após camada K */}
                <line
                  x1={cutX}
                  y1={plotTop - 8}
                  x2={cutX}
                  y2={plotBottom + 4}
                  stroke={CHART_COLORS[1]}
                  strokeWidth="2"
                  strokeDasharray="4 2.5"
                />
                <rect
                  x={clamp(cutX - 48, plotLeft, plotRight - 114)}
                  y="4"
                  width="114"
                  height="18"
                  rx="9"
                  fill={SVG_TOKENS.surface}
                  stroke={CHART_COLORS[1]}
                  strokeWidth="1.2"
                />
                <text
                  x={clamp(cutX - 48, plotLeft, plotRight - 114) + 57}
                  y="16.5"
                  textAnchor="middle"
                  fill={SVG_TOKENS.ink}
                  fontSize="10"
                  fontWeight="700"
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  Corte após K={res.pruneLayerK}
                </text>

                {/* Rótulo da área economizada (se houver poda) */}
                {res.prunedVisualTokens > 0 && (() => {
                  const cx = cutX + (plotRight - cutX) / 2;
                  const cy =
                    plotTop +
                    Math.max(
                      16,
                      ((res.prunedVisualTokens / maxTok) * plotH) / 2,
                    );
                  return (
                    <g>
                      <rect
                        x={cx - 106}
                        y={cy - 10}
                        width="212"
                        height="20"
                        rx="10"
                        fill={SVG_TOKENS.surface}
                        fillOpacity="0.92"
                        stroke={CHART_COLORS[3]}
                        strokeWidth="1"
                      />
                      <text
                        x={cx}
                        y={cy + 3.5}
                        textAnchor="middle"
                        fill={CHART_COLORS[3]}
                        fontSize="10"
                        fontWeight="700"
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        −{formatIntPt(res.prunedVisualTokens)} tok/cam. ×{' '}
                        {PRISMA_8B_LAYERS - res.pruneLayerK} camadas
                      </text>
                    </g>
                  );
                })()}

                {/* Eixos */}
                <line
                  x1={plotLeft}
                  y1={plotBottom}
                  x2={plotRight}
                  y2={plotBottom}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth="1.2"
                />
                <line
                  x1={plotLeft}
                  y1={plotTop}
                  x2={plotLeft}
                  y2={plotBottom}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth="1.2"
                />

                {/* Ticks do eixo X (camadas) */}
                {[1, 4, 8, 12, 16, 20, 24, 28, 32].map((l) => {
                  const cx = plotLeft + (l - 0.5) * colStep;
                  return (
                    <text
                      key={l}
                      x={cx}
                      y={plotBottom + 15}
                      textAnchor="middle"
                      fill={SVG_TOKENS.muted}
                      fontSize="10"
                      fontFamily={SVG_TOKENS.fontMono}
                    >
                      L{l}
                    </text>
                  );
                })}
                <text
                  x={(plotLeft + plotRight) / 2}
                  y={plotBottom + 32}
                  textAnchor="middle"
                  fill={SVG_TOKENS.muted}
                  fontSize="10"
                  fontWeight="600"
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  Camadas do Transformer (Prisma-8B · L = 32)
                </text>
              </g>
            );
          })()}
        </svg>
      </VizPanel>

      {/* Painel 2: Barras comparativas Base vs. FastV (FLOPs de prefill, KV cache e TPOT) */}
      <VizPanel
        title="2. Comparação Direta: Linha de Base vs. FastV (FLOPs de Prefill, KV Cache e TPOT)"
        subtitle={`Lote B = ${res.batchSize} · Prisma-8B em 1× H100 SXM (989 TFLOP/s BF16 · 3,35 TB/s HBM)`}
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="16" height="10" viewBox="0 0 16 10" aria-hidden="true">
                <rect
                  x="1"
                  y="1"
                  width="14"
                  height="8"
                  rx="2"
                  fill={CHART_COLORS[5]}
                  fillOpacity="0.28"
                  stroke={CHART_COLORS[5]}
                  strokeWidth="1.3"
                  strokeDasharray="3.5 2"
                />
              </svg>
              Linha de base (sem poda)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="16" height="10" viewBox="0 0 16 10" aria-hidden="true">
                <rect
                  x="1"
                  y="1"
                  width="14"
                  height="8"
                  rx="2"
                  fill={CHART_COLORS[0]}
                  fillOpacity="0.86"
                />
              </svg>
              FastV (K = {res.pruneLayerK}, R = {formatPctPt(res.retainRatio, 0)})
            </span>
          </>
        }
        caption="No prefill (compute-bound), FLOPs e TTFT caem quase proporcionalmente à fração de tokens podados. No decode (memory-bound), o ganho de TPOT cresce à medida que o lote B aumenta e o KV cache passa a rivalizar com os 14,96 GiB de pesos (8,03B LLM BF16)."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 218"
          role="img"
          aria-label={`Comparação Base versus FastV: FLOPs de prefill passam de ${formatPt(res.basePrefillTflops, 2)} para ${formatPt(res.fastvPrefillTflops, 2)} TFLOPs (redução de ${formatPctPt(res.flopsReductionRatio, 1)}); KV cache passa de ${formatMemoryPt(res.baseKvCacheMib)} para ${formatMemoryPt(res.fastvKvCacheMib)} (redução de ${formatPctPt(res.kvReductionRatio, 1)}); TPOT de decode passa de ${formatPt(res.baseTpotMs, 2)} para ${formatPt(res.fastvTpotMs, 2)} ms por token.`}
        >
          {(() => {
            const labelRight = 104;
            const barLeft = 112;
            const barMaxW = 246;
            const valueLeft = barLeft + barMaxW + 10;

            const rows = [
              {
                key: 'flops',
                title: 'FLOPs Prefill',
                sub: `TTFT ${formatPt(res.fastvTtftMs, 1)} ms`,
                baseFrac: 1,
                fastvFrac:
                  res.basePrefillTflops > 0
                    ? res.fastvPrefillTflops / res.basePrefillTflops
                    : 1,
                baseLabel: `${formatPt(res.basePrefillTflops, 2)} TFLOPs`,
                fastvLabel: `${formatPt(res.fastvPrefillTflops, 2)} TFLOPs (−${formatPctPt(res.flopsReductionRatio, 1)})`,
                color: CHART_COLORS[0],
              },
              {
                key: 'kv',
                title: `KV Cache (B=${res.batchSize})`,
                sub: '4 KiB/tok/cam.',
                baseFrac: 1,
                fastvFrac:
                  res.baseKvCacheMib > 0
                    ? res.fastvKvCacheMib / res.baseKvCacheMib
                    : 1,
                baseLabel: formatMemoryPt(res.baseKvCacheMib),
                fastvLabel: `${formatMemoryPt(res.fastvKvCacheMib)} (−${formatPctPt(res.kvReductionRatio, 1)})`,
                color: CHART_COLORS[2],
              },
              {
                key: 'tpot',
                title: 'Decode (TPOT)',
                sub: '14,96 GiB + KV',
                baseFrac: 1,
                fastvFrac:
                  res.baseTpotMs > 0 ? res.fastvTpotMs / res.baseTpotMs : 1,
                baseLabel: `${formatPt(res.baseTpotMs, 2)} ms/tok`,
                fastvLabel: `${formatPt(res.fastvTpotMs, 2)} ms/tok (−${formatPctPt(1 - res.fastvTpotMs / res.baseTpotMs, 1)})`,
                color: CHART_COLORS[1],
              },
            ];

            return (
              <g>
                {rows.map((row, idx) => {
                  const y = 16 + idx * 66;
                  const baseW = barMaxW * clamp(row.baseFrac, 0, 1);
                  const fastvW = Math.max(4, barMaxW * clamp(row.fastvFrac, 0, 1));

                  return (
                    <g key={row.key}>
                      {/* Rótulo à esquerda */}
                      <text
                        x={labelRight}
                        y={y + 18}
                        textAnchor="end"
                        fill={SVG_TOKENS.ink}
                        fontSize="10.5"
                        fontWeight="700"
                        fontFamily={SVG_TOKENS.fontSans}
                      >
                        {row.title}
                      </text>
                      <text
                        x={labelRight}
                        y={y + 33}
                        textAnchor="end"
                        fill={SVG_TOKENS.muted}
                        fontSize="10"
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {row.sub}
                      </text>

                      {/* Barra Base (superior) */}
                      <rect
                        x={barLeft}
                        y={y + 4}
                        width={baseW}
                        height="17"
                        rx="3.5"
                        fill={CHART_COLORS[5]}
                        fillOpacity="0.22"
                        stroke={CHART_COLORS[5]}
                        strokeWidth="1.2"
                        strokeDasharray="4 2"
                      />
                      <text
                        x={valueLeft}
                        y={y + 16.5}
                        fill={SVG_TOKENS.muted}
                        fontSize="10"
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        Base: {row.baseLabel}
                      </text>

                      {/* Barra FastV (inferior) */}
                      <rect
                        x={barLeft}
                        y={y + 25}
                        width={fastvW}
                        height="19"
                        rx="3.5"
                        fill={row.color}
                        fillOpacity="0.86"
                        stroke={row.color}
                        strokeWidth="1.2"
                      />
                      <text
                        x={valueLeft}
                        y={y + 38.5}
                        fill={SVG_TOKENS.ink}
                        fontSize="10"
                        fontWeight="700"
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {row.fastvLabel}
                      </text>

                      {idx < rows.length - 1 && (
                        <line
                          x1="12"
                          y1={y + 55}
                          x2="528"
                          y2={y + 55}
                          stroke={SVG_TOKENS.line}
                          strokeWidth="1"
                        />
                      )}
                    </g>
                  );
                })}
              </g>
            );
          })()}
        </svg>
      </VizPanel>
    </LabShell>
  );
}

export const vlmInferencePruningLabWidget: WidgetDefinition<VlmInferencePruningLabProps> =
  {
    id: 'vlm-inference-pruning-lab',
    bookSlug: 'visao-linguagem-vlms',
    kind: 'interactive_lab',
    title: 'Inferência Multimodal e Poda de Tokens Visuais FastV (Prisma-8B)',
    propsSchema: vlmInferencePruningLabPropsSchema,
    defaultProps: DEFAULT_VLM_INFERENCE_PRUNING_PROPS,
    Component: VlmInferencePruningLab,
  };

export default vlmInferencePruningLabWidget;
