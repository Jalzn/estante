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

export const TEMPORAL_POOL_FACTORS = [1, 2, 4] as const;
export type TemporalPoolFactor = (typeof TEMPORAL_POOL_FACTORS)[number];

/** Prisma-8B (L=32, n_kv=8, d_k=128, BF16): 128 KiB = 0,125 MiB por token no KV cache. */
export const PRISMA_8B_KV_MIB_PER_TOKEN = 0.125;
export const CONTEXT_WINDOW_32K = 32768;
export const CONTEXT_WINDOW_128K = 131072;

export const videoTokenBudgetLabPropsSchema = z
  .object({
    durationSec: z.number().finite().min(10).max(600).default(60),
    fps: z.number().finite().min(0.25).max(4.0).default(1.0),
    tokensPerFrame: z.number().finite().min(64).max(576).default(256),
    temporalPool: z
      .union([z.literal(1), z.literal(2), z.literal(4)])
      .default(2),
  })
  .strict();

export type VideoTokenBudgetLabProps = z.infer<typeof videoTokenBudgetLabPropsSchema>;

export const DEFAULT_VIDEO_TOKEN_BUDGET_PROPS: VideoTokenBudgetLabProps = {
  durationSec: 60,
  fps: 1.0,
  tokensPerFrame: 256,
  temporalPool: 2,
};

export const VIDEO_BUDGET_PRESET_IDS = [
  'clipe-1min',
  'aula-10min',
  'acao-2min',
] as const;
export type VideoBudgetPresetId = (typeof VIDEO_BUDGET_PRESET_IDS)[number];

export interface VideoBudgetPreset extends LabPresetItem {
  id: VideoBudgetPresetId;
  params: VideoTokenBudgetLabProps;
}

export const VIDEO_TOKEN_BUDGET_PRESETS: readonly VideoBudgetPreset[] = [
  {
    id: 'clipe-1min',
    label: 'Clipe curto 1 min (1 FPS, 2×)',
    title:
      'Vídeo de 60 s a 1 FPS com fusão temporal 2× (Qwen2-VL): 7.680 tokens visuais, folga ampla na janela 32k',
    params: {
      durationSec: 60,
      fps: 1.0,
      tokensPerFrame: 256,
      temporalPool: 2,
    },
  },
  {
    id: 'aula-10min',
    label: 'Aula 10 min (0,5 FPS, 4×)',
    title:
      'Vídeo longo de 600 s a 0,5 FPS com compressão temporal 4× (SlowFast): cabe em 32k (58,6%), enquanto 1× estouraria em 2,3×',
    params: {
      durationSec: 600,
      fps: 0.5,
      tokensPerFrame: 256,
      temporalPool: 4,
    },
  },
  {
    id: 'acao-2min',
    label: 'Ação rápida 2 min (4 FPS, 1×)',
    title:
      'Alta taxa temporal (4 FPS) sem compressão temporal: 122.880 tokens visuais (375% da janela 32k) e 15,00 GiB só de KV cache',
    params: {
      durationSec: 120,
      fps: 4.0,
      tokensPerFrame: 256,
      temporalPool: 1,
    },
  },
] as const;

export interface PoolComparisonRow {
  pool: TemporalPoolFactor;
  label: string;
  shortLabel: string;
  effectiveFrames: number;
  totalVisualTokens: number;
  window32kRatio: number;
  window128kRatio: number;
  kvCacheGib: number;
  exceeds32k: boolean;
  exceeds128k: boolean;
  isActive: boolean;
}

export interface VideoTokenBudgetResult {
  durationSec: number;
  fps: number;
  tokensPerFrame: number;
  temporalPool: TemporalPoolFactor;
  /** Quadros amostrados brutos: max(1, round(durationSec * fps)). */
  frames: number;
  /** Unidades temporais efetivas após pooling / Conv 3D: ceil(frames / temporalPool). */
  effectiveFrames: number;
  /** Tokens visuais totais enviados ao LLM: effectiveFrames * tokensPerFrame. */
  totalVisualTokens: number;
  /** Tokens visuais sem compressão temporal (1×) para medir economia. */
  uncompressedTokens: number;
  /** Economia percentual de tokens obtida pela compressão temporal ativa. */
  tokenSavingsRatio: number;
  /** Fração ocupada da janela padrão de 32.768 tokens (pode exceder 1,0). */
  window32kRatio: number;
  /** Fração ocupada da janela estendida de 131.072 tokens (pode exceder 1,0). */
  window128kRatio: number;
  /** Memória de KV cache visual no Prisma-8B em MiB (0,125 MiB/token). */
  kvCacheMib: number;
  /** Memória de KV cache visual no Prisma-8B em GiB. */
  kvCacheGib: number;
  exceeds32k: boolean;
  exceeds128k: boolean;
  /** Comparação sistemática entre as 3 compressões (1×, 2×, 4×). */
  comparisons: PoolComparisonRow[];
}

const POOL_META: Record<
  TemporalPoolFactor,
  { label: string; shortLabel: string }
> = {
  1: { label: 'Sem compressão (1×)', shortLabel: '1× (sem pool)' },
  2: { label: 'Fusão temporal 2× (Qwen2-VL)', shortLabel: '2× (Qwen2-VL)' },
  4: { label: 'Compressão forte 4× (SlowFast)', shortLabel: '4× (SlowFast)' },
};

/**
 * Calcula o orçamento espaço-temporal de tokens de vídeo e o KV cache visual
 * no modelo de referência Prisma-8B (128 KiB = 0,125 MiB/token, janelas 32k e 128k).
 */
export function computeVideoTokenBudget(
  rawParams: VideoTokenBudgetLabProps,
): VideoTokenBudgetResult {
  const durationSec = clamp(rawParams.durationSec, 10, 600);
  const fps = clamp(rawParams.fps, 0.25, 4.0);
  const tokensPerFrame = Math.round(clamp(rawParams.tokensPerFrame, 64, 576));
  const temporalPool: TemporalPoolFactor =
    rawParams.temporalPool === 1 || rawParams.temporalPool === 4
      ? rawParams.temporalPool
      : 2;

  const frames = Math.max(1, Math.round(durationSec * fps));
  const uncompressedTokens = frames * tokensPerFrame;

  const comparisons: PoolComparisonRow[] = TEMPORAL_POOL_FACTORS.map((pool) => {
    const eff = Math.ceil(frames / pool);
    const total = eff * tokensPerFrame;
    const w32 = total / CONTEXT_WINDOW_32K;
    const w128 = total / CONTEXT_WINDOW_128K;
    const kvGib = (total * PRISMA_8B_KV_MIB_PER_TOKEN) / 1024;
    return {
      pool,
      label: POOL_META[pool].label,
      shortLabel: POOL_META[pool].shortLabel,
      effectiveFrames: eff,
      totalVisualTokens: total,
      window32kRatio: w32,
      window128kRatio: w128,
      kvCacheGib: kvGib,
      exceeds32k: total > CONTEXT_WINDOW_32K,
      exceeds128k: total > CONTEXT_WINDOW_128K,
      isActive: pool === temporalPool,
    };
  });

  const active =
    comparisons.find((row) => row.pool === temporalPool) ?? comparisons[1];
  const kvCacheMib = active.totalVisualTokens * PRISMA_8B_KV_MIB_PER_TOKEN;
  const tokenSavingsRatio =
    uncompressedTokens > 0
      ? 1 - active.totalVisualTokens / uncompressedTokens
      : 0;

  return {
    durationSec,
    fps,
    tokensPerFrame,
    temporalPool,
    frames,
    effectiveFrames: active.effectiveFrames,
    totalVisualTokens: active.totalVisualTokens,
    uncompressedTokens,
    tokenSavingsRatio,
    window32kRatio: active.window32kRatio,
    window128kRatio: active.window128kRatio,
    kvCacheMib,
    kvCacheGib: active.kvCacheGib,
    exceeds32k: active.exceeds32k,
    exceeds128k: active.exceeds128k,
    comparisons,
  };
}

function getVideoBudgetRegime(res: VideoTokenBudgetResult): {
  tone: RegimeTone;
  tag: string;
  text: string;
  meta: string;
} {
  if (res.exceeds128k) {
    return {
      tone: 'danger',
      tag: 'Estouro crítico · acima de 128k tokens',
      text: `Com ${formatIntPt(res.frames)} quadros amostrados e pooling ${res.temporalPool}×, o vídeo gera ${formatIntPt(res.totalVisualTokens)} tokens visuais (${formatPctPt(res.window128kRatio, 1)} da janela 128k) e ${formatPt(res.kvCacheGib, 2)} GiB só de KV cache no Prisma-8B — exige reduzir FPS, baixar Nᵥ' ou ativar compressão 4×.`,
      meta: `${formatPt(res.kvCacheGib, 2)} GiB KV`,
    };
  }

  if (res.exceeds32k) {
    return {
      tone: 'warn',
      tag: 'Excede janela 32k · exige contexto estendido 128k',
      text: `Os ${formatIntPt(res.totalVisualTokens)} tokens visuais atingem ${formatPctPt(res.window32kRatio, 1)} da janela padrão de 32k (${formatPctPt(res.window128kRatio, 1)} da estendida 128k) consumindo ${formatPt(res.kvCacheGib, 2)} GiB de KV cache. Elevar a compressão temporal para 4× reduziria para ${formatIntPt(res.comparisons[2].totalVisualTokens)} tokens.`,
      meta: `${formatPctPt(res.window32kRatio, 1)} de 32k`,
    };
  }

  if (res.window32kRatio >= 0.75) {
    return {
      tone: 'info',
      tag: 'Janela 32k quase cheia · atenção ao prompt',
      text: `O vídeo ocupa ${formatPctPt(res.window32kRatio, 1)} da janela de 32k (${formatIntPt(res.totalVisualTokens)} tokens, ${formatPt(res.kvCacheGib, 2)} GiB de KV cache), restando ${formatIntPt(CONTEXT_WINDOW_32K - res.totalVisualTokens)} tokens para instruções e resposta.`,
      meta: `${formatIntPt(res.totalVisualTokens)} tok`,
    };
  }

  return {
    tone: 'ok',
    tag: 'Orçamento equilibrado na janela 32k',
    text: `Os ${formatIntPt(res.frames)} quadros viram ${formatIntPt(res.effectiveFrames)} unidades temporais (${res.temporalPool}×) e ${formatIntPt(res.totalVisualTokens)} tokens visuais — apenas ${formatPctPt(res.window32kRatio, 1)} da janela 32k e ${formatPt(res.kvCacheGib, 2)} GiB de KV cache no Prisma-8B.`,
    meta: `${formatPctPt(res.window32kRatio, 1)} de 32k`,
  };
}

const POOL_OPTIONS: readonly { id: TemporalPoolFactor; label: string }[] = [
  { id: 1, label: 'Sem compressão (1×)' },
  { id: 2, label: 'Fusão temporal 2× (Qwen2-VL)' },
  { id: 4, label: 'Compressão forte 4× (SlowFast)' },
];

const SELECTOR_GROUP_STYLE: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  gap: '6px',
  minWidth: 0,
};

const SELECTOR_LABEL_STYLE: CSSProperties = {
  fontSize: '0.84rem',
  fontWeight: 600,
  color: 'var(--ink)',
  lineHeight: 1.3,
};

const SELECTOR_ROW_STYLE: CSSProperties = {
  display: 'flex',
  flexWrap: 'wrap',
  gap: '8px',
};

const LEGEND_ITEM_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: '6px',
  fontSize: '0.75rem',
  color: 'var(--ink)',
};

function formatDurationPt(sec: number): string {
  const s = Math.round(sec);
  if (s < 60) return `${formatIntPt(s)} s`;
  const min = Math.floor(s / 60);
  const rem = s % 60;
  return rem === 0 ? `${min} min (${formatIntPt(s)} s)` : `${min}m ${rem}s (${formatIntPt(s)} s)`;
}

function VideoTokenBudgetLab(props: VideoTokenBudgetLabProps): JSX.Element {
  const initialState = useMemo<VideoTokenBudgetLabProps>(
    () => ({
      durationSec: clamp(
        props.durationSec ?? DEFAULT_VIDEO_TOKEN_BUDGET_PROPS.durationSec,
        10,
        600,
      ),
      fps: clamp(props.fps ?? DEFAULT_VIDEO_TOKEN_BUDGET_PROPS.fps, 0.25, 4.0),
      tokensPerFrame: Math.round(
        clamp(
          props.tokensPerFrame ?? DEFAULT_VIDEO_TOKEN_BUDGET_PROPS.tokensPerFrame,
          64,
          576,
        ),
      ),
      temporalPool:
        props.temporalPool === 1 || props.temporalPool === 4
          ? props.temporalPool
          : (props.temporalPool ?? DEFAULT_VIDEO_TOKEN_BUDGET_PROPS.temporalPool),
    }),
    [props.durationSec, props.fps, props.tokensPerFrame, props.temporalPool],
  );

  const [state, setState, resetState] =
    useSyncedProps<VideoTokenBudgetLabProps>(initialState);
  const res = useMemo(() => computeVideoTokenBudget(state), [state]);
  const regime = useMemo(() => getVideoBudgetRegime(res), [res]);

  const activePresetId = useMemo<VideoBudgetPresetId | null>(() => {
    for (const preset of VIDEO_TOKEN_BUDGET_PRESETS) {
      const p = preset.params;
      if (
        Math.abs(p.durationSec - state.durationSec) < 1e-6 &&
        Math.abs(p.fps - state.fps) < 1e-6 &&
        Math.abs(p.tokensPerFrame - state.tokensPerFrame) < 1e-6 &&
        p.temporalPool === state.temporalPool
      ) {
        return preset.id;
      }
    }
    return null;
  }, [state]);

  const isDefaultState =
    Math.abs(state.durationSec - initialState.durationSec) < 1e-6 &&
    Math.abs(state.fps - initialState.fps) < 1e-6 &&
    Math.abs(state.tokensPerFrame - initialState.tokensPerFrame) < 1e-6 &&
    state.temporalPool === initialState.temporalPool;

  const handleSelectPreset = (presetId: string): void => {
    const found = VIDEO_TOKEN_BUDGET_PRESETS.find((item) => item.id === presetId);
    if (!found) return;
    setState({ ...found.params });
  };

  // Escala horizontal para o comparativo 1×, 2×, 4× frente a 32k e 128k
  const maxComparisonTokens = useMemo(
    () => Math.max(...res.comparisons.map((c) => c.totalVisualTokens)),
    [res.comparisons],
  );
  const useSqrtScale = maxComparisonTokens > 220000;
  const axisMax = Math.max(150000, maxComparisonTokens * 1.08);
  const projectTokens = (tokens: number, maxWidth: number): number => {
    if (tokens <= 0) return 0;
    const ratio = useSqrtScale
      ? Math.sqrt(tokens / axisMax)
      : tokens / axisMax;
    return clamp(ratio, 0, 1) * maxWidth;
  };

  const poolColors: readonly string[] = [
    CHART_COLORS[1],
    CHART_COLORS[0],
    CHART_COLORS[2],
  ];
  const poolDashes: readonly (string | undefined)[] = ['5 2.5', undefined, '2 2'];

  return (
    <LabShell
      ariaLabel="Laboratório interativo de orçamento de tokens espaço-temporais e KV cache em vídeo"
      title="Orçamento Espaço-Temporal de Tokens em Vídeo e KV Cache (Prisma-8B)"
      subtitle="Dimensione duração, taxa de amostragem (FPS), tokens espaciais por quadro e compressão temporal (1×, 2×, 4×) frente às janelas de contexto 32k e 128k."
      presets={VIDEO_TOKEN_BUDGET_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          <strong>Referência Prisma-8B (BF16):</strong> <code>L = 32</code>,{' '}
          <code>n_kv = 8</code>, <code>d_k = 128</code> ⇒{' '}
          <code>128 KiB = 0,125 MiB/token</code> de <em>KV cache</em>. Janela padrão:{' '}
          <code>32.768</code> tokens; estendida: <code>131.072</code> tokens.
        </>
      }
    >
      <RegimeBanner tone={regime.tone} tag={regime.tag} meta={regime.meta}>
        {regime.text}
      </RegimeBanner>

      {/* Seletor discreto: Compressão temporal */}
      <div
        style={{
          display: 'flex',
          flexDirection: 'column',
          gap: '10px',
          paddingBottom: '12px',
          borderBottom: '1px solid var(--line)',
        }}
      >
        <div style={SELECTOR_GROUP_STYLE}>
          <span className="wlab-slider-label" style={SELECTOR_LABEL_STYLE}>
            Compressão temporal (pooling / Conv 3D)
          </span>
          <div
            style={SELECTOR_ROW_STYLE}
            role="group"
            aria-label="Compressão temporal (pooling / Conv 3D)"
          >
            {POOL_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className="wlab-preset-btn"
                aria-pressed={state.temporalPool === opt.id}
                onClick={() => setState((prev) => ({ ...prev, temporalPool: opt.id }))}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Sliders */}
      <ControlsGrid cols={3}>
        <ParamSlider
          label="Duração do vídeo (segundos)"
          value={state.durationSec}
          min={10}
          max={600}
          step={10}
          formatValue={(v) => formatDurationPt(v)}
          showBounds
          hint="De clipes curtos (10 s) a aulas e vídeos longos (10 min = 600 s)."
          onChange={(next) => setState((prev) => ({ ...prev, durationSec: next }))}
        />
        <ParamSlider
          label="Taxa de amostragem (FPS)"
          value={state.fps}
          min={0.25}
          max={4.0}
          step={0.25}
          formatValue={(v) => `${formatPt(v, 2)} FPS`}
          showBounds
          hint={`Gera ${formatIntPt(res.frames)} quadros brutos antes da fusão temporal.`}
          onChange={(next) => setState((prev) => ({ ...prev, fps: next }))}
        />
        <ParamSlider
          label="Tokens espaciais por quadro (Nᵥ')"
          value={state.tokensPerFrame}
          min={64}
          max={576}
          step={16}
          formatValue={(v) => `${formatIntPt(v)} tok`}
          showBounds
          hint="Tokens por quadro após o PatchMerger espacial (ex.: 256 em resolução média)."
          onChange={(next) => setState((prev) => ({ ...prev, tokensPerFrame: next }))}
        />
      </ControlsGrid>

      {/* KPI Strip SEM columns={4} fixo — flui limpo em Mobile 390px */}
      <KpiStrip ariaLabel="Métricas de tokens visuais, quadros efetivos, ocupação da janela e KV cache">
        <KpiCard
          label="Tokens Visuais Totais"
          value={formatIntPt(res.totalVisualTokens)}
          sublabel={`${formatIntPt(res.effectiveFrames)} unid. × ${formatIntPt(res.tokensPerFrame)} tok`}
          tone="accent"
        />
        <KpiCard
          label="Quadros → Unidades"
          value={`${formatIntPt(res.frames)} → ${formatIntPt(res.effectiveFrames)}`}
          sublabel={
            res.temporalPool === 1
              ? 'Sem redução temporal (1×)'
              : `Economia de ${formatPctPt(res.tokenSavingsRatio, 1)} (${res.temporalPool}×)`
          }
          tone="info"
        />
        <KpiCard
          label="Ocupação Janela 32k"
          value={formatPctPt(res.window32kRatio, 1)}
          sublabel={`Janela 128k: ${formatPctPt(res.window128kRatio, 1)}`}
          tone={res.exceeds128k ? 'danger' : res.exceeds32k ? 'warn' : 'ok'}
        />
        <KpiCard
          label="KV Cache Visual (BF16)"
          value={`${formatPt(res.kvCacheGib, 2)} GiB`}
          sublabel={`Prisma-8B · ${formatIntPt(res.kvCacheMib)} MiB`}
          tone={res.kvCacheGib >= 16 ? 'danger' : res.kvCacheGib >= 4 ? 'warn' : 'neutral'}
        />
      </KpiStrip>

      {/* Painel 1: Comparação das 3 compressões (1×, 2×, 4×) frente a 32k e 128k */}
      <VizPanel
        title="1. Compressão Temporal (1× vs. 2× vs. 4×) frente às Janelas 32k e 128k"
        subtitle={
          useSqrtScale
            ? 'Escala √ ativada automaticamente para preservar a legibilidade dos marcos 32k e 128k em vídeos extremos'
            : 'Escala linear exata de tokens visuais com limites de janela padrão (32.768) e estendida (131.072)'
        }
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="16" height="10" viewBox="0 0 16 10" aria-hidden="true">
                <line
                  x1="1"
                  y1="5"
                  x2="15"
                  y2="5"
                  stroke={SVG_TOKENS.warn}
                  strokeWidth="2"
                  strokeDasharray="4 2"
                />
              </svg>
              Limite 32k (32.768)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="16" height="10" viewBox="0 0 16 10" aria-hidden="true">
                <line
                  x1="1"
                  y1="5"
                  x2="15"
                  y2="5"
                  stroke={SVG_TOKENS.danger}
                  strokeWidth="2"
                  strokeDasharray="2 2"
                />
              </svg>
              Limite 128k (131.072)
            </span>
          </>
        }
        caption="A estratégia ativa aparece com preenchimento intenso e borda sólida. Observe como o pooling temporal 2× ou 4× traz vídeos longos de volta para a janela 32k."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 202"
          role="img"
          aria-label={`Comparação das compressões temporais: 1 vez gera ${formatIntPt(res.comparisons[0].totalVisualTokens)} tokens, 2 vezes gera ${formatIntPt(res.comparisons[1].totalVisualTokens)} tokens e 4 vezes gera ${formatIntPt(res.comparisons[2].totalVisualTokens)} tokens frente aos limites de 32.768 e 131.072 tokens.`}
        >
          {(() => {
            const labelRight = 108;
            const barLeft = 116;
            const barMaxW = 304;
            const rowH = 48;
            const topY = 26;
            const bottomY = topY + 3 * rowH - 8;
            const x32k = barLeft + projectTokens(CONTEXT_WINDOW_32K, barMaxW);
            const x128k = barLeft + projectTokens(CONTEXT_WINDOW_128K, barMaxW);

            return (
              <g>
                {/* Rótulos dos marcos no topo */}
                <text
                  x={x32k}
                  y="14"
                  textAnchor="middle"
                  fill={SVG_TOKENS.warn}
                  fontSize="10"
                  fontWeight="700"
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  32k
                </text>
                <text
                  x={x128k}
                  y="14"
                  textAnchor="middle"
                  fill={SVG_TOKENS.danger}
                  fontSize="10"
                  fontWeight="700"
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  128k
                </text>

                {/* Barras das 3 compressões */}
                {res.comparisons.map((row, idx) => {
                  const y = topY + idx * rowH;
                  const barW = Math.max(4, projectTokens(row.totalVisualTokens, barMaxW));
                  const color = poolColors[idx];
                  const dash = poolDashes[idx];

                  return (
                    <g key={row.pool}>
                      <text
                        x={labelRight}
                        y={y + 15}
                        textAnchor="end"
                        fill={row.isActive ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                        fontSize="10.5"
                        fontWeight={row.isActive ? '700' : '500'}
                        fontFamily={SVG_TOKENS.fontSans}
                      >
                        {row.shortLabel}
                      </text>
                      <text
                        x={labelRight}
                        y={y + 30}
                        textAnchor="end"
                        fill={SVG_TOKENS.muted}
                        fontSize="10"
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatIntPt(row.effectiveFrames)} unid.
                      </text>

                      {/* Trilho */}
                      <rect
                        x={barLeft}
                        y={y + 4}
                        width={barMaxW}
                        height="26"
                        rx="4"
                        fill={SVG_TOKENS.surface}
                      />

                      {/* Barra */}
                      <rect
                        x={barLeft}
                        y={y + 4}
                        width={barW}
                        height="26"
                        rx="4"
                        fill={color}
                        fillOpacity={row.isActive ? '0.84' : '0.30'}
                        stroke={color}
                        strokeWidth={row.isActive ? '1.9' : '1.2'}
                        strokeDasharray={row.isActive ? undefined : dash}
                      />

                      {/* Valor numérico à direita */}
                      <text
                        x={barLeft + barMaxW + 8}
                        y={y + 15}
                        fill={row.isActive ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                        fontSize="10.5"
                        fontWeight={row.isActive ? '700' : '600'}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatIntPt(row.totalVisualTokens)} tok
                      </text>
                      <text
                        x={barLeft + barMaxW + 8}
                        y={y + 29}
                        fill={
                          row.exceeds128k
                            ? SVG_TOKENS.danger
                            : row.exceeds32k
                              ? SVG_TOKENS.warn
                              : SVG_TOKENS.muted
                        }
                        fontSize="10"
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatPt(row.kvCacheGib, 2)} GiB · {formatPctPt(row.window32kRatio, 0)}
                      </text>
                    </g>
                  );
                })}

                {/* Linhas verticais de referência 32k e 128k sobrepostas */}
                <line
                  x1={x32k}
                  y1="18"
                  x2={x32k}
                  y2={bottomY + 8}
                  stroke={SVG_TOKENS.warn}
                  strokeWidth="1.6"
                  strokeDasharray="4 2.5"
                />
                <line
                  x1={x128k}
                  y1="18"
                  x2={x128k}
                  y2={bottomY + 8}
                  stroke={SVG_TOKENS.danger}
                  strokeWidth="1.6"
                  strokeDasharray="2 2"
                />

                {/* Eixo inferior */}
                <line
                  x1={barLeft}
                  y1={bottomY + 8}
                  x2={barLeft + barMaxW}
                  y2={bottomY + 8}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth="1.1"
                />
                <text
                  x={barLeft}
                  y={bottomY + 22}
                  fill={SVG_TOKENS.muted}
                  fontSize="10"
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  0
                </text>
                <text
                  x={barLeft + barMaxW}
                  y={bottomY + 22}
                  textAnchor="end"
                  fill={SVG_TOKENS.muted}
                  fontSize="10"
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatIntPt(Math.round(axisMax))} tok {useSqrtScale ? '(escala √)' : '(linear)'}
                </text>
              </g>
            );
          })()}
        </svg>
      </VizPanel>

      {/* Painel 2: Cadeia de cálculo espaço-temporal do orçamento */}
      <VizPanel
        title="2. Cadeia de Contabilidade Espaço-Temporal e Pressão na VRAM (Prisma-8B)"
        subtitle="Rastreie passo a passo como segundos e FPS se convertem em tokens visuais e GiB de KV cache"
        caption="Cada token visual ocupa 128 KiB em BF16 no Prisma-8B (somente K e V); vídeos de alta taxa temporal sem compressão esgotam rapidamente uma GPU de 24 GiB."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 124"
          role="img"
          aria-label={`Pipeline de orçamento: ${formatIntPt(res.durationSec)} segundos vezes ${formatPt(res.fps, 2)} FPS gera ${formatIntPt(res.frames)} quadros, dividido por ${res.temporalPool} gera ${formatIntPt(res.effectiveFrames)} unidades temporais, multiplicado por ${formatIntPt(res.tokensPerFrame)} tokens resulta em ${formatIntPt(res.totalVisualTokens)} tokens e ${formatPt(res.kvCacheGib, 2)} GiB de KV cache.`}
        >
          {/* Caixa 1: Amostragem */}
          <rect
            x="10"
            y="14"
            width="118"
            height="64"
            rx="6"
            fill={SVG_TOKENS.surface}
            stroke={CHART_COLORS[0]}
            strokeWidth="1.4"
          />
          <text
            x="69"
            y="32"
            textAnchor="middle"
            fill={SVG_TOKENS.muted}
            fontSize="10"
            fontWeight="600"
            fontFamily={SVG_TOKENS.fontSans}
          >
            1. Amostragem
          </text>
          <text
            x="69"
            y="51"
            textAnchor="middle"
            fill={SVG_TOKENS.ink}
            fontSize="12"
            fontWeight="700"
            fontFamily={SVG_TOKENS.fontMono}
          >
            {formatIntPt(res.frames)} qdr
          </text>
          <text
            x="69"
            y="68"
            textAnchor="middle"
            fill={SVG_TOKENS.muted}
            fontSize="10"
            fontFamily={SVG_TOKENS.fontMono}
          >
            {formatIntPt(res.durationSec)}s × {formatPt(res.fps, 2)}
          </text>

          {/* Seta 1 -> 2 */}
          <line
            x1="130"
            y1="46"
            x2="146"
            y2="46"
            stroke={SVG_TOKENS.borderStrong}
            strokeWidth="1.5"
          />
          <polygon points="146,42 153,46 146,50" fill={SVG_TOKENS.borderStrong} />

          {/* Caixa 2: Compressão temporal */}
          <rect
            x="155"
            y="14"
            width="118"
            height="64"
            rx="6"
            fill={SVG_TOKENS.surface}
            stroke={CHART_COLORS[2]}
            strokeWidth="1.4"
          />
          <text
            x="214"
            y="32"
            textAnchor="middle"
            fill={SVG_TOKENS.muted}
            fontSize="10"
            fontWeight="600"
            fontFamily={SVG_TOKENS.fontSans}
          >
            2. Pool {res.temporalPool}×
          </text>
          <text
            x="214"
            y="51"
            textAnchor="middle"
            fill={SVG_TOKENS.ink}
            fontSize="12"
            fontWeight="700"
            fontFamily={SVG_TOKENS.fontMono}
          >
            {formatIntPt(res.effectiveFrames)} unid.
          </text>
          <text
            x="214"
            y="68"
            textAnchor="middle"
            fill={SVG_TOKENS.muted}
            fontSize="10"
            fontFamily={SVG_TOKENS.fontMono}
          >
            ⌈{formatIntPt(res.frames)} / {res.temporalPool}⌉
          </text>

          {/* Seta 2 -> 3 */}
          <line
            x1="275"
            y1="46"
            x2="291"
            y2="46"
            stroke={SVG_TOKENS.borderStrong}
            strokeWidth="1.5"
          />
          <polygon points="291,42 298,46 291,50" fill={SVG_TOKENS.borderStrong} />

          {/* Caixa 3: Tokens totais */}
          <rect
            x="300"
            y="14"
            width="112"
            height="64"
            rx="6"
            fill={SVG_TOKENS.surface}
            stroke={CHART_COLORS[3]}
            strokeWidth="1.4"
          />
          <text
            x="356"
            y="32"
            textAnchor="middle"
            fill={SVG_TOKENS.muted}
            fontSize="10"
            fontWeight="600"
            fontFamily={SVG_TOKENS.fontSans}
          >
            3. Tokens LLM
          </text>
          <text
            x="356"
            y="51"
            textAnchor="middle"
            fill={SVG_TOKENS.ink}
            fontSize="12"
            fontWeight="700"
            fontFamily={SVG_TOKENS.fontMono}
          >
            {formatIntPt(res.totalVisualTokens)}
          </text>
          <text
            x="356"
            y="68"
            textAnchor="middle"
            fill={SVG_TOKENS.muted}
            fontSize="10"
            fontFamily={SVG_TOKENS.fontMono}
          >
            × {formatIntPt(res.tokensPerFrame)} Nᵥ&apos;
          </text>

          {/* Seta 3 -> 4 */}
          <line
            x1="414"
            y1="46"
            x2="428"
            y2="46"
            stroke={SVG_TOKENS.borderStrong}
            strokeWidth="1.5"
          />
          <polygon points="428,42 435,46 428,50" fill={SVG_TOKENS.borderStrong} />

          {/* Caixa 4: KV Cache */}
          <rect
            x="437"
            y="14"
            width="93"
            height="64"
            rx="6"
            fill={SVG_TOKENS.surface}
            stroke={
              res.kvCacheGib >= 16
                ? SVG_TOKENS.danger
                : res.kvCacheGib >= 4
                  ? SVG_TOKENS.warn
                  : SVG_TOKENS.ok
            }
            strokeWidth="1.6"
          />
          <text
            x="483.5"
            y="32"
            textAnchor="middle"
            fill={SVG_TOKENS.muted}
            fontSize="10"
            fontWeight="600"
            fontFamily={SVG_TOKENS.fontSans}
          >
            4. KV Cache
          </text>
          <text
            x="483.5"
            y="51"
            textAnchor="middle"
            fill={SVG_TOKENS.ink}
            fontSize="12"
            fontWeight="700"
            fontFamily={SVG_TOKENS.fontMono}
          >
            {formatPt(res.kvCacheGib, 2)} GiB
          </text>
          <text
            x="483.5"
            y="68"
            textAnchor="middle"
            fill={SVG_TOKENS.muted}
            fontSize="10"
            fontFamily={SVG_TOKENS.fontMono}
          >
            0,125 MiB/t
          </text>

          {/* Barra resumo de referência VRAM 24 GiB */}
          <text
            x="10"
            y="102"
            fill={SVG_TOKENS.muted}
            fontSize="10"
            fontWeight="600"
            fontFamily={SVG_TOKENS.fontSans}
          >
            Fração de uma GPU 24 GiB (só KV visual):
          </text>
          <rect
            x="224"
            y="92"
            width="230"
            height="13"
            rx="4"
            fill={SVG_TOKENS.surface}
            stroke={SVG_TOKENS.line}
            strokeWidth="1"
          />
          <rect
            x="224"
            y="92"
            width={Math.max(4, clamp(res.kvCacheGib / 24, 0, 1) * 230)}
            height="13"
            rx="4"
            fill={
              res.kvCacheGib >= 16
                ? SVG_TOKENS.danger
                : res.kvCacheGib >= 4
                  ? SVG_TOKENS.warn
                  : CHART_COLORS[2]
            }
            fillOpacity="0.82"
          />
          <text
            x="462"
            y="102"
            fill={SVG_TOKENS.ink}
            fontSize="10.5"
            fontWeight="700"
            fontFamily={SVG_TOKENS.fontMono}
          >
            {formatPctPt(res.kvCacheGib / 24, 1)}
          </text>
        </svg>
      </VizPanel>
    </LabShell>
  );
}

export const videoTokenBudgetLabWidget: WidgetDefinition<VideoTokenBudgetLabProps> = {
  id: 'video-token-budget-lab',
  bookSlug: 'visao-linguagem-vlms',
  kind: 'interactive_lab',
  title: 'Orçamento Espaço-Temporal de Tokens em Vídeo e KV Cache (Prisma-8B)',
  propsSchema: videoTokenBudgetLabPropsSchema,
  defaultProps: DEFAULT_VIDEO_TOKEN_BUDGET_PROPS,
  Component: VideoTokenBudgetLab,
};

export default videoTokenBudgetLabWidget;
