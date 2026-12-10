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
  formatPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const CONNECTOR_TYPES = ['mlp', 'patch_merger', 'perceiver', 'qformer'] as const;
export type ConnectorArchitecture = (typeof CONNECTOR_TYPES)[number];

/** Dimensões congeladas do fio condutor Prisma-8B (SPEC.md). */
export const PRISMA_8B_DV = 1152;
export const PRISMA_8B_D = 4096;
export const PRISMA_8B_LAYERS = 32;
export const PRISMA_8B_HEADS = 32;
export const PRISMA_8B_KV_HEADS = 8;
export const PRISMA_8B_DFF = 14336;
export const PRISMA_8B_KV_KIB_PER_TOKEN = 128;
export const PRISMA_8B_KV_MIB_PER_TOKEN = PRISMA_8B_KV_KIB_PER_TOKEN / 1024; // 0,125 MiB
export const REF_TEXT_TOKENS = 128;

export const connectorBudgetLabPropsSchema = z
  .object({
    connector: z.enum(CONNECTOR_TYPES).default('patch_merger'),
    rawPatches: z.number().finite().min(256).max(4096).default(1024),
    queryCount: z.number().finite().min(32).max(256).default(64),
  })
  .strict();

export type ConnectorBudgetLabProps = z.infer<typeof connectorBudgetLabPropsSchema>;

export const DEFAULT_CONNECTOR_BUDGET_PROPS: ConnectorBudgetLabProps = {
  connector: 'patch_merger',
  rawPatches: 1024,
  queryCount: 64,
};

export const CONNECTOR_PRESET_IDS = ['llava-mlp', 'qwen-merger', 'blip-perceiver'] as const;
export type ConnectorPresetId = (typeof CONNECTOR_PRESET_IDS)[number];

export interface ConnectorPreset extends LabPresetItem {
  id: ConnectorPresetId;
  params: ConnectorBudgetLabProps;
}

export const CONNECTOR_BUDGET_PRESETS: readonly ConnectorPreset[] = [
  {
    id: 'llava-mlp',
    label: 'LLaVA alta resolução (MLP)',
    title: 'Projetor MLP direto em alta resolução (2.304 patches = 4 tiles 336²): máxima preservação espacial, mas alto custo de KV cache e prefill',
    params: {
      connector: 'mlp',
      rawPatches: 2304,
      queryCount: 64,
    },
  },
  {
    id: 'qwen-merger',
    label: 'Qwen2-VL (PatchMerger 2×2)',
    title: 'Fusão espacial 2×2 sobre 2.304 patches: corta 4× os tokens visuais mantendo alta fidelidade de OCR e layout',
    params: {
      connector: 'patch_merger',
      rawPatches: 2304,
      queryCount: 64,
    },
  },
  {
    id: 'blip-perceiver',
    label: 'BLIP-2 / Flamingo (64 consultas)',
    title: 'Gargalo fixo de Q = 64 consultas aprendidas sobre 1.024 patches: orçamento mínimo no LLM com compressão 16×',
    params: {
      connector: 'qformer',
      rawPatches: 1024,
      queryCount: 64,
    },
  },
] as const;

export interface ConnectorBudgetResult {
  connector: ConnectorArchitecture;
  rawPatches: number;
  queryCount: number;
  /** Tokens visuais de saída N_v' injetados no LLM. */
  outputTokens: number;
  /** Fator de compressão N_v / N_v' (>= 1 para cenários padrão). */
  compressionFactor: number;
  /** Parâmetros treináveis do conector em milhões (M) na escala Prisma-8B. */
  connectorParamsM: number;
  /** Memória de KV cache visual no Prisma-8B (MiB, a 128 KiB/token). */
  kvCacheMiB: number;
  /** Comprimento total de prefill no LLM: N_v' + T_txt (T_txt = 128). */
  totalSeqTokens: number;
  /** FLOPs de prefill no LLM relativos a um prompt só de texto (T_txt = 128 -> 1,00×). */
  relativePrefillFlops: number;
  /** FLOPs totais estimados de prefill no LLM em TFLOPs (BF16). */
  prefillTflops: number;
  /** Índice qualitativo de preservação espacial / OCR (0 a 100). */
  ocrScore: number;
  /** Classificação qualitativa de preservação espacial / OCR. */
  ocrLabel: string;
}

/**
 * FLOPs exatos de prefill do backbone Prisma-8B (L=32, d=4096, n_kv=8, d_ff=14336)
 * para sequência de comprimento T (projeções QKV/O/SwiGLU + atenção quadrática).
 */
function prisma8bPrefillFlops(seqLen: number): number {
  const linearPerTokPerLayer =
    2 *
    (2 * PRISMA_8B_D * PRISMA_8B_D +
      2 * PRISMA_8B_D * (PRISMA_8B_D * (PRISMA_8B_KV_HEADS / PRISMA_8B_HEADS)) +
      3 * PRISMA_8B_D * PRISMA_8B_DFF);
  const attnQuadPerLayer = 4 * seqLen * seqLen * PRISMA_8B_D;
  return PRISMA_8B_LAYERS * (linearPerTokPerLayer * seqLen + attnQuadPerLayer);
}

const TEXT_ONLY_PREFILL_FLOPS = prisma8bPrefillFlops(REF_TEXT_TOKENS);

/**
 * Calcula orçamento completo do conector multimodal na referência Prisma-8B
 * (d_v = 1152, d = 4096, KV cache = 128 KiB/token, T_txt = 128).
 */
export function computeConnectorBudget(
  rawParams: ConnectorBudgetLabProps,
): ConnectorBudgetResult {
  const connector: ConnectorArchitecture = rawParams.connector;
  const rawPatches = clamp(Math.round(rawParams.rawPatches), 256, 4096);
  const queryCount = clamp(Math.round(rawParams.queryCount), 32, 256);

  let outputTokens: number;
  let connectorParams: number;
  let ocrScore: number;
  let ocrLabel: string;

  if (connector === 'mlp') {
    outputTokens = rawPatches;
    // Linear(d_v -> d) + Linear(d -> d) com vieses (cap06 Equação 6.1 / Exemplo 6.1: 21,50 M)
    connectorParams =
      PRISMA_8B_D * (PRISMA_8B_DV + 1) + PRISMA_8B_D * (PRISMA_8B_D + 1);
    ocrScore = Math.round(clamp(90 + 8 * Math.min(1, rawPatches / 1024), 90, 98));
    ocrLabel = 'Máxima (1:1)';
  } else if (connector === 'patch_merger') {
    outputTokens = Math.ceil(rawPatches / 4);
    // LayerNorm(d_v) + Pixel Unshuffle 2×2 (4*d_v -> d) + Linear(d -> d) com vieses (Exemplo 6.1: 35,66 M)
    connectorParams =
      2 * PRISMA_8B_DV +
      PRISMA_8B_D * (4 * PRISMA_8B_DV + 1) +
      PRISMA_8B_D * (PRISMA_8B_D + 1);
    ocrScore = Math.round(clamp(80 + 10 * Math.min(1, rawPatches / 1024), 80, 90));
    ocrLabel = 'Alta (grade 2D)';
  } else if (connector === 'perceiver') {
    outputTokens = queryCount;
    // 2 blocos de Cross-Attention (Q, K, V, O + 3 LayerNorms) + FFN (d_v -> 4*d_v -> d_v) + projeção d_v->d + consultas Q (Exemplo 6.1: 36,68 M para Q=64)
    const perceiverLayers = 2;
    const queryTable = queryCount * PRISMA_8B_DV;
    const perLayer =
      6 * PRISMA_8B_DV + // ln_q(d_v) + ln_kv(d_v) + ln_ffn(d_v)
      (4 * PRISMA_8B_DV * PRISMA_8B_DV + 4 * PRISMA_8B_DV) + // MultiheadAttention Q, K, V, O com viés
      (8 * PRISMA_8B_DV * PRISMA_8B_DV + 5 * PRISMA_8B_DV); // FFN com viés
    const outProj = PRISMA_8B_D * (PRISMA_8B_DV + 1);
    connectorParams = queryTable + perceiverLayers * perLayer + outProj;

    const ratio = queryCount / rawPatches;
    ocrScore = Math.round(clamp(38 + 42 * Math.min(1, Math.sqrt(ratio * 4)), 38, 76));
    ocrLabel = ocrScore >= 62 ? 'Média (gargalo Q)' : 'Moderada-baixa';
  } else {
    // qformer (BLIP-2: ramo de consultas visuais — 12 camadas BERT d_q=768, 6 cross-attn de d_v=1152, projeção d_q->d; ~105,8 M vs. ~188 M no Q-Former completo com ramo textual)
    outputTokens = queryCount;
    const dq = 768;
    const selfBlocks = 12 * (12 * dq * dq);
    const crossBlocks = 6 * (2 * dq * dq + 2 * PRISMA_8B_DV * dq);
    const outProj = dq * PRISMA_8B_D;
    connectorParams = selfBlocks + crossBlocks + outProj + queryCount * dq;

    const ratio = queryCount / rawPatches;
    ocrScore = Math.round(clamp(30 + 36 * Math.min(1, Math.sqrt(ratio * 4)), 30, 66));
    ocrLabel = ocrScore >= 56 ? 'Média-baixa' : 'Baixa (semântico)';
  }

  const compressionFactor = rawPatches / outputTokens;
  const connectorParamsM = connectorParams / 1e6;
  const kvCacheMiB = outputTokens * PRISMA_8B_KV_MIB_PER_TOKEN;
  const totalSeqTokens = outputTokens + REF_TEXT_TOKENS;
  const prefillFlops = prisma8bPrefillFlops(totalSeqTokens);
  const relativePrefillFlops = prefillFlops / TEXT_ONLY_PREFILL_FLOPS;
  const prefillTflops = prefillFlops / 1e12;

  return {
    connector,
    rawPatches,
    queryCount,
    outputTokens,
    compressionFactor,
    connectorParamsM,
    kvCacheMiB,
    totalSeqTokens,
    relativePrefillFlops,
    prefillTflops,
    ocrScore,
    ocrLabel,
  };
}

function getConnectorRegime(res: ConnectorBudgetResult): {
  tone: RegimeTone;
  tag: string;
  text: string;
  meta: string;
} {
  if (res.connector === 'mlp') {
    const heavy = res.outputTokens >= 2048;
    return {
      tone: heavy ? 'danger' : 'warn',
      tag: heavy ? 'MLP sem compressão · prefill pesado' : 'MLP direto · preservação 1:1',
      text: `Todos os ${formatIntPt(res.outputTokens)} patches entram diretamente no LLM (${formatPt(res.kvCacheMiB, 1)} MiB de KV cache e ${formatPt(res.relativePrefillFlops, 1)}× o prefill textual). Excelente para texto miúdo e layout, mas o custo cresce rápido com a resolução.`,
      meta: `${formatPt(res.relativePrefillFlops, 1)}× prefill`,
    };
  }

  if (res.connector === 'patch_merger') {
    return {
      tone: 'ok',
      tag: 'PatchMerger 2×2 · ponto ótimo de Pareto',
      text: `Agrupar blocos espaciais 2×2 reduz ${formatIntPt(res.rawPatches)} patches para ${formatIntPt(res.outputTokens)} tokens (4,0× menos KV cache: ${formatPt(res.kvCacheMiB, 1)} MiB) mantendo topologia 2D intacta (índice OCR ${res.ocrScore}/100) — escolha padrão do Prisma-8B e Qwen2-VL.`,
      meta: `compressão 4,0×`,
    };
  }

  if (res.connector === 'perceiver') {
    return {
      tone: res.compressionFactor >= 24 ? 'warn' : 'info',
      tag: `Perceiver Resampler · teto fixo de ${res.outputTokens} tokens`,
      text: `Independentemente dos ${formatIntPt(res.rawPatches)} patches brutos, a atenção cruzada comprime tudo em ${res.outputTokens} consultas latentes (${formatPt(res.compressionFactor, 1)}× de compressão, apenas ${formatPt(res.kvCacheMiB, 1)} MiB de KV). Ótimo para vídeo/multi-imagem, mas sacrifica OCR denso (${res.ocrScore}/100).`,
      meta: `${formatPt(res.compressionFactor, 1)}× compressão`,
    };
  }

  return {
    tone: res.compressionFactor >= 16 ? 'warn' : 'info',
    tag: `Q-Former · gargalo semântico (${res.outputTokens} tokens)`,
    text: `O Q-Former (~${formatPt(res.connectorParamsM, 1)}M params no ramo de consultas visuais; ~188 M no modelo completo com ramo textual, cf. Tabela 6.1) filtra a imagem em ${res.outputTokens} vetores semânticos (${formatPt(res.kvCacheMiB, 1)} MiB de KV e ${formatPt(res.relativePrefillFlops, 2)}× prefill). Muito leve no LLM, mas com forte perda de coordenadas e OCR fino (${res.ocrScore}/100).`,
    meta: `${formatPt(res.connectorParamsM, 1)}M (ramo visual)`,
  };
}

const CONNECTOR_OPTIONS: readonly {
  id: ConnectorArchitecture;
  label: string;
  shortLabel: string;
  color: string;
  marker: 'circle' | 'diamond' | 'square' | 'triangle';
}[] = [
  {
    id: 'mlp',
    label: 'Projetor MLP direto (LLaVA)',
    shortLabel: 'MLP direto',
    color: CHART_COLORS[0],
    marker: 'circle',
  },
  {
    id: 'patch_merger',
    label: 'PatchMerger 2×2 (Qwen2-VL / InternVL)',
    shortLabel: 'PatchMerger 2×2',
    color: CHART_COLORS[2],
    marker: 'diamond',
  },
  {
    id: 'perceiver',
    label: 'Perceiver Resampler (Flamingo)',
    shortLabel: 'Perceiver',
    color: CHART_COLORS[1],
    marker: 'square',
  },
  {
    id: 'qformer',
    label: 'Q-Former (BLIP-2)',
    shortLabel: 'Q-Former',
    color: CHART_COLORS[3],
    marker: 'triangle',
  },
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

function renderMarker(
  marker: 'circle' | 'diamond' | 'square' | 'triangle',
  cx: number,
  cy: number,
  color: string,
  active: boolean,
): JSX.Element {
  const r = active ? 6.5 : 5;
  const strokeW = active ? 2.2 : 1.5;
  const fill = active ? color : SVG_TOKENS.paper;

  if (marker === 'circle') {
    return <circle cx={cx} cy={cy} r={r} fill={fill} stroke={color} strokeWidth={strokeW} />;
  }
  if (marker === 'square') {
    return (
      <rect
        x={cx - r}
        y={cy - r}
        width={r * 2}
        height={r * 2}
        rx="1.5"
        fill={fill}
        stroke={color}
        strokeWidth={strokeW}
      />
    );
  }
  if (marker === 'diamond') {
    const pts = `${cx},${cy - r - 1} ${cx + r + 1},${cy} ${cx},${cy + r + 1} ${cx - r - 1},${cy}`;
    return <polygon points={pts} fill={fill} stroke={color} strokeWidth={strokeW} />;
  }
  const pts = `${cx},${cy - r - 1} ${cx + r + 1},${cy + r} ${cx - r - 1},${cy + r}`;
  return <polygon points={pts} fill={fill} stroke={color} strokeWidth={strokeW} />;
}

function ConnectorBudgetLab(props: ConnectorBudgetLabProps): JSX.Element {
  const initialState = useMemo<ConnectorBudgetLabProps>(
    () => ({
      connector: props.connector ?? DEFAULT_CONNECTOR_BUDGET_PROPS.connector,
      rawPatches: clamp(
        Math.round(props.rawPatches ?? DEFAULT_CONNECTOR_BUDGET_PROPS.rawPatches),
        256,
        4096,
      ),
      queryCount: clamp(
        Math.round(props.queryCount ?? DEFAULT_CONNECTOR_BUDGET_PROPS.queryCount),
        32,
        256,
      ),
    }),
    [props.connector, props.rawPatches, props.queryCount],
  );

  const [state, setState, resetState] = useSyncedProps<ConnectorBudgetLabProps>(initialState);
  const current = useMemo(() => computeConnectorBudget(state), [state]);
  const regime = useMemo(() => getConnectorRegime(current), [current]);

  const allFour = useMemo(
    () =>
      CONNECTOR_OPTIONS.map((opt) => ({
        ...opt,
        result: computeConnectorBudget({
          connector: opt.id,
          rawPatches: state.rawPatches,
          queryCount: state.queryCount,
        }),
      })),
    [state.rawPatches, state.queryCount],
  );

  const activePresetId = useMemo<ConnectorPresetId | null>(() => {
    for (const preset of CONNECTOR_BUDGET_PRESETS) {
      const p = preset.params;
      if (
        p.connector === state.connector &&
        p.rawPatches === state.rawPatches &&
        p.queryCount === state.queryCount
      ) {
        return preset.id;
      }
    }
    return null;
  }, [state]);

  const isDefaultState =
    state.connector === initialState.connector &&
    state.rawPatches === initialState.rawPatches &&
    state.queryCount === initialState.queryCount;

  const handleSelectPreset = (presetId: string): void => {
    const found = CONNECTOR_BUDGET_PRESETS.find((item) => item.id === presetId);
    if (!found) return;
    setState({ ...found.params });
  };

  const maxTokens = Math.max(256, ...allFour.map((item) => item.result.outputTokens));
  const maxRelFlops = Math.max(2, ...allFour.map((item) => item.result.relativePrefillFlops)) * 1.12;

  return (
    <LabShell
      ariaLabel="Laboratório interativo de orçamento de conectores multimodais no Prisma-8B"
      title="Laboratório de Conectores Multimodais: Compressão, KV Cache e Preservação Espacial"
      subtitle="Compare lado a lado Projetor MLP, PatchMerger 2×2, Perceiver Resampler e Q-Former sob a mesma entrada de patches brutos do ViT no Prisma-8B."
      presets={CONNECTOR_BUDGET_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          <strong>Referência Prisma-8B:</strong> codificador visual <code>dᵥ = 1152</code>, LLM{' '}
          <code>d = 4096</code>, <code>L = 32</code>, <code>n_kv = 8</code> (
          <code>128 KiB/token</code> em BF16 no <em>KV cache</em>). Os FLOPs relativos de{' '}
          <em>prefill</em> assumem <code>T_txt = 128</code> tokens de texto (linha de base só-texto ={' '}
          <code>1,00×</code>). No Q-Former, a contagem exibida (<code>~105,8 M</code>) refere-se ao
          ramo de consultas visuais (o Q-Former completo com ramo textual soma <code>~188 M</code>,
          cf. Tabela 6.1).
        </>
      }
    >
      <RegimeBanner tone={regime.tone} tag={regime.tag} meta={regime.meta}>
        {regime.text}
      </RegimeBanner>

      {/* Seletor discreto: Arquitetura do conector multimodal */}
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
            Arquitetura do conector multimodal
          </span>
          <div
            style={SELECTOR_ROW_STYLE}
            role="group"
            aria-label="Arquitetura do conector multimodal"
          >
            {CONNECTOR_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className="wlab-preset-btn"
                aria-pressed={state.connector === opt.id}
                onClick={() => setState((prev) => ({ ...prev, connector: opt.id }))}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Sliders */}
      <ControlsGrid cols={2}>
        <ParamSlider
          label="Patches brutos do ViT (Nᵥ)"
          value={state.rawPatches}
          min={256}
          max={4096}
          step={64}
          formatValue={(v) => `${formatIntPt(v)} patches`}
          showBounds
          hint="Quantidade de patches produzidos pelo ViT antes do conector (ex.: 576 em 336²; 2.304 em 4 tiles)."
          onChange={(next) => setState((prev) => ({ ...prev, rawPatches: next }))}
        />
        <ParamSlider
          label="Consultas aprendidas (Q)"
          value={state.queryCount}
          min={32}
          max={256}
          step={16}
          formatValue={(v) => `${formatIntPt(v)} consultas`}
          showBounds
          hint={
            state.connector === 'perceiver' || state.connector === 'qformer'
              ? 'Ativo: define exatamente o teto de tokens visuais Nᵥ\' entregues ao LLM.'
              : 'Usado por Perceiver Resampler e Q-Former (comparado no gráfico abaixo).'
          }
          onChange={(next) => setState((prev) => ({ ...prev, queryCount: next }))}
        />
      </ControlsGrid>

      {/* KPI Strip SEM columns={4} fixo — flui para 2×2 limpo em Mobile 390px */}
      <KpiStrip ariaLabel="Tokens de saída, compressão, KV cache, FLOPs relativos e preservação espacial">
        <KpiCard
          label="Tokens de Saída (Nᵥ')"
          value={formatIntPt(current.outputTokens)}
          sublabel={`Compressão ${formatPt(current.compressionFactor, 1)}× · ${formatPt(current.connectorParamsM, 1)}M params`}
          tone="accent"
        />
        <KpiCard
          label="KV Cache Visual"
          value={`${formatPt(current.kvCacheMiB, 1)} MiB`}
          sublabel="128 KiB/token · Prisma-8B BF16"
          tone={current.kvCacheMiB >= 256 ? 'danger' : current.kvCacheMiB >= 96 ? 'warn' : 'ok'}
        />
        <KpiCard
          label="Prefill LLM Relativo"
          value={`${formatPt(current.relativePrefillFlops, 2)}×`}
          sublabel={`vs. T_txt=128 · ${formatPt(current.prefillTflops, 1)} TFLOPs`}
          tone={
            current.relativePrefillFlops >= 16
              ? 'danger'
              : current.relativePrefillFlops >= 6
                ? 'warn'
                : 'info'
          }
        />
        <KpiCard
          label="Preservação Espacial / OCR"
          value={`${current.ocrScore}/100`}
          sublabel={current.ocrLabel}
          tone={current.ocrScore >= 80 ? 'ok' : current.ocrScore >= 58 ? 'info' : 'warn'}
        />
      </KpiStrip>

      {/* Painel 1: Comparação lado a lado dos 4 conectores */}
      <VizPanel
        title="1. Comparação Direta dos 4 Conectores para a Mesma Entrada Visual"
        subtitle={`Entrada fixa de Nᵥ = ${formatIntPt(state.rawPatches)} patches · Q = ${formatIntPt(state.queryCount)} consultas · barra superior = tokens Nᵥ' (menor é mais barato), barra inferior = OCR (maior preserva detalhe)`}
        caption="O conector selecionado aparece destacado com contorno cheio e texto em negrito; os demais mantêm contorno tracejado para referência imediata."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 236"
          role="img"
          aria-label={`Comparação dos quatro conectores para ${state.rawPatches} patches brutos: MLP gera ${allFour[0].result.outputTokens} tokens, PatchMerger gera ${allFour[1].result.outputTokens} tokens, Perceiver gera ${allFour[2].result.outputTokens} tokens e Q-Former gera ${allFour[3].result.outputTokens} tokens.`}
        >
          {(() => {
            const labelW = 128;
            const barLeft = labelW + 10;
            const barMaxW = 236;
            const rowStep = 54;

            return (
              <g>
                {allFour.map((item, idx) => {
                  const y = 16 + idx * rowStep;
                  const isActive = item.id === state.connector;
                  const tokW = Math.max(6, (item.result.outputTokens / maxTokens) * barMaxW);
                  const ocrW = Math.max(6, (item.result.ocrScore / 100) * barMaxW);

                  return (
                    <g key={item.id}>
                      {/* Marcador + Nome */}
                      {renderMarker(item.marker, 10, y + 14, item.color, isActive)}
                      <text
                        x={labelW}
                        y={y + 15}
                        textAnchor="end"
                        fill={isActive ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                        fontSize="11"
                        fontWeight={isActive ? '700' : '500'}
                        fontFamily={SVG_TOKENS.fontSans}
                      >
                        {item.shortLabel}
                      </text>
                      <text
                        x={labelW}
                        y={y + 30}
                        textAnchor="end"
                        fill={SVG_TOKENS.muted}
                        fontSize="10"
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatPt(item.result.connectorParamsM, 1)}M · {formatPt(item.result.compressionFactor, 1)}×
                      </text>

                      {/* Barra 1: Tokens de saída N_v' */}
                      <rect
                        x={barLeft}
                        y={y + 4}
                        width={barMaxW}
                        height="14"
                        rx="3"
                        fill={SVG_TOKENS.surface}
                      />
                      <rect
                        x={barLeft}
                        y={y + 4}
                        width={tokW}
                        height="14"
                        rx="3"
                        fill={item.color}
                        fillOpacity={isActive ? '0.86' : '0.40'}
                        stroke={item.color}
                        strokeWidth={isActive ? '1.6' : '1'}
                        strokeDasharray={isActive ? undefined : '4 2'}
                      />
                      <text
                        x={barLeft + barMaxW + 8}
                        y={y + 15}
                        fill={isActive ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                        fontSize="10.5"
                        fontWeight={isActive ? '700' : '600'}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatIntPt(item.result.outputTokens)} tok · {formatPt(item.result.kvCacheMiB, 1)} MiB
                      </text>

                      {/* Barra 2: Índice de Preservação Espacial / OCR */}
                      <rect
                        x={barLeft}
                        y={y + 22}
                        width={barMaxW}
                        height="12"
                        rx="3"
                        fill={SVG_TOKENS.surface}
                      />
                      <rect
                        x={barLeft}
                        y={y + 22}
                        width={ocrW}
                        height="12"
                        rx="3"
                        fill={CHART_COLORS[2]}
                        fillOpacity={isActive ? '0.68' : '0.28'}
                        stroke={CHART_COLORS[2]}
                        strokeWidth={isActive ? '1.3' : '0.9'}
                      />
                      <text
                        x={barLeft + barMaxW + 8}
                        y={y + 32}
                        fill={SVG_TOKENS.muted}
                        fontSize="10"
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        OCR {item.result.ocrScore}/100 · {formatPt(item.result.relativePrefillFlops, 1)}× FLOPs
                      </text>
                    </g>
                  );
                })}
              </g>
            );
          })()}
        </svg>
      </VizPanel>

      {/* Painel 2: Fronteira de Pareto (Custo de Prefill vs. Preservação Espacial/OCR) */}
      <VizPanel
        title="2. Fronteira de Pareto: Custo de Prefill no LLM vs. Fidelidade Espacial / OCR"
        subtitle="Canto superior esquerdo = ideal (baixo custo de prefill e alta preservação de detalhe fino)"
        caption="Cada conector usa forma geométrica própria (círculo = MLP, losango = PatchMerger, quadrado = Perceiver, triângulo = Q-Former) além da cor Okabe-Ito."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 206"
          role="img"
          aria-label="Gráfico de dispersão da fronteira de Pareto relacionando FLOPs relativos de prefill no eixo horizontal com preservação espacial e OCR no eixo vertical para os quatro conectores multimodais."
        >
          {(() => {
            const left = 56;
            const right = 516;
            const top = 18;
            const bottom = 166;
            const plotW = right - left;
            const plotH = bottom - top;

            const toX = (relFlops: number) =>
              left + (clamp(relFlops, 0, maxRelFlops) / maxRelFlops) * plotW;
            const toY = (ocr: number) => bottom - ((clamp(ocr, 20, 106) - 20) / 86) * plotH;

            return (
              <g>
                {/* Zona ideal sutil no canto superior esquerdo */}
                <rect
                  x={left}
                  y={top}
                  width={plotW * 0.36}
                  height={plotH * 0.42}
                  rx="4"
                  fill={CHART_COLORS[2]}
                  fillOpacity="0.07"
                />
                <text
                  x={left + 8}
                  y={top + 13}
                  fill={CHART_COLORS[2]}
                  fontSize="10"
                  fontWeight="700"
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  Região de Pareto ideal
                </text>

                {/* Grade horizontal */}
                {[20, 40, 60, 80, 100].map((v) => {
                  const y = toY(v);
                  return (
                    <g key={`gy-${v}`}>
                      <line
                        x1={left}
                        y1={y}
                        x2={right}
                        y2={y}
                        stroke={SVG_TOKENS.line}
                        strokeWidth="1"
                      />
                      <text
                        x={left - 8}
                        y={y + 3.5}
                        textAnchor="end"
                        fill={SVG_TOKENS.muted}
                        fontSize="10"
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {v}
                      </text>
                    </g>
                  );
                })}

                {/* Eixos */}
                <line
                  x1={left}
                  y1={bottom}
                  x2={right}
                  y2={bottom}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth="1.4"
                />
                <line
                  x1={left}
                  y1={top}
                  x2={left}
                  y2={bottom}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth="1.4"
                />

                {/* Rótulos de eixo */}
                <text
                  x={(left + right) / 2}
                  y={196}
                  textAnchor="middle"
                  fill={SVG_TOKENS.muted}
                  fontSize="10.5"
                  fontWeight="600"
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  FLOPs relativos de prefill no LLM (vs. T_txt = 128) →
                </text>
                <text
                  x={15}
                  y={(top + bottom) / 2}
                  textAnchor="middle"
                  fill={SVG_TOKENS.muted}
                  fontSize="10.5"
                  fontWeight="600"
                  fontFamily={SVG_TOKENS.fontSans}
                  transform={`rotate(-90 15 ${(top + bottom) / 2})`}
                >
                  OCR / Espacial
                </text>

                {/* Ticks do eixo X */}
                {[0, 0.25, 0.5, 0.75, 1].map((frac, idx) => {
                  const val = frac * maxRelFlops;
                  const x = left + frac * plotW;
                  return (
                    <text
                      key={`tx-${idx}`}
                      x={x}
                      y={bottom + 14}
                      textAnchor="middle"
                      fill={SVG_TOKENS.muted}
                      fontSize="10"
                      fontFamily={SVG_TOKENS.fontMono}
                    >
                      {formatPt(val, 1)}×
                    </text>
                  );
                })}

                {/* Pontos dos 4 conectores */}
                {allFour.map((item) => {
                  const cx = toX(item.result.relativePrefillFlops);
                  const cy = toY(item.result.ocrScore);
                  const isActive = item.id === state.connector;
                  const anchorRight = cx > right - 105;
                  const labelDx = anchorRight ? -11 : 11;
                  const labelDy = item.id === 'qformer' ? 14 : item.id === 'perceiver' ? -8 : 4;

                  return (
                    <g key={`pt-${item.id}`}>
                      {renderMarker(item.marker, cx, cy, item.color, isActive)}
                      <text
                        x={cx + labelDx}
                        y={cy + labelDy}
                        textAnchor={anchorRight ? 'end' : 'start'}
                        fill={isActive ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                        fontSize="10.5"
                        fontWeight={isActive ? '700' : '500'}
                        fontFamily={SVG_TOKENS.fontSans}
                      >
                        {item.shortLabel} ({formatIntPt(item.result.outputTokens)})
                      </text>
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

export const connectorBudgetLabWidget: WidgetDefinition<ConnectorBudgetLabProps> = {
  id: 'connector-budget-lab',
  bookSlug: 'visao-linguagem-vlms',
  kind: 'interactive_lab',
  title: 'Laboratório de Conectores Multimodais: Compressão, KV Cache e Preservação Espacial',
  propsSchema: connectorBudgetLabPropsSchema,
  defaultProps: DEFAULT_CONNECTOR_BUDGET_PROPS,
  Component: ConnectorBudgetLab,
};

export default connectorBudgetLabWidget;
