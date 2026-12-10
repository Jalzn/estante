import { type CSSProperties, type JSX, useMemo } from 'react';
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
  VizPanel,
  clamp,
  formatIntPt,
  formatPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const BASE_TILE_SIZE = 336;
export const BASE_REF_TOKENS = 576; // (336 / 14)^2 sem fusão 2x2
export const MAX_ANYRES_HIGH_RES_TILES = 9;
/** Memória KV cache por token visual no Prisma-8B: 2 (K,V) × L=32 × n_kv=8 × d_k=128 × 2 B (BF16) = 131.072 B = 128 KiB. */
export const PRISMA_8B_KV_BYTES_PER_TOKEN = 2 * 32 * 8 * 128 * 2;
export const PRISMA_8B_KV_MIB_PER_TOKEN = PRISMA_8B_KV_BYTES_PER_TOKEN / (1024 * 1024);

export const PATCH_MODES = ['resize', 'anyres', 'native'] as const;
export type PatchResolutionMode = (typeof PATCH_MODES)[number];

export const PATCH_SIZES = [14, 16] as const;
export type PatchSizeOption = (typeof PATCH_SIZES)[number];

export const patchResolutionLabPropsSchema = z
  .object({
    width: z.number().finite().min(224).max(2048).default(1024),
    height: z.number().finite().min(224).max(2048).default(672),
    patchSize: z.union([z.literal(14), z.literal(16)]).default(14),
    mode: z.enum(PATCH_MODES).default('anyres'),
    merge2x2: z.boolean().default(true),
  })
  .strict();

export type PatchResolutionLabProps = z.infer<typeof patchResolutionLabPropsSchema>;

export const DEFAULT_PATCH_RESOLUTION_PROPS: PatchResolutionLabProps = {
  width: 1024,
  height: 672,
  patchSize: 14,
  mode: 'anyres',
  merge2x2: true,
};

export const PATCH_PRESET_IDS = ['foto-padrao', 'documento-a4', 'tela-panoramica'] as const;
export type PatchPresetId = (typeof PATCH_PRESET_IDS)[number];

export interface PatchResolutionPreset extends LabPresetItem {
  id: PatchPresetId;
  width: number;
  height: number;
}

export const PATCH_RESOLUTION_PRESETS: readonly PatchResolutionPreset[] = [
  {
    id: 'foto-padrao',
    label: 'Foto padrão (672×448)',
    title: 'Fotografia 3:2 de resolução moderada (672×448 px) — ideal para comparar resize vs. AnyRes e Nativa',
    width: 672,
    height: 448,
  },
  {
    id: 'documento-a4',
    label: 'Documento A4 (1024×1440)',
    title: 'Página vertical densa em texto/OCR (1024×1440 px) — evidencia a perda de detalhe ao redimensionar para 336×336',
    width: 1024,
    height: 1440,
  },
  {
    id: 'tela-panoramica',
    label: 'Tela panorâmica (1920×1080)',
    title: 'Captura 16:9 em Full HD (1920×1080 px) — testa o teto de tiles AnyRes e o crescimento quadrático em resolução nativa',
    width: 1920,
    height: 1080,
  },
] as const;

export interface PatchBudgetResult {
  width: number;
  height: number;
  patchSize: PatchSizeOption;
  mode: PatchResolutionMode;
  merge2x2: boolean;
  /** Resolução efetiva da grade principal de alta resolução (ou 336×336 em resize). */
  effectiveWidth: number;
  effectiveHeight: number;
  /** Número de colunas e linhas de tiles (1×1 em resize/native; c×r em anyres). */
  tileCols: number;
  tileRows: number;
  highResTiles: number;
  hasThumbnail: boolean;
  /** Total de tiles processados pelo ViT (inclui +1 miniatura global no modo AnyRes). */
  tiles: number;
  /** Largura e altura da grade principal em número de patches (antes do PatchMerger). */
  gridW: number;
  gridH: number;
  /** Lado efetivo de cada tile em pixels (compatível com fusão 2×2 quando ativa). */
  tileSidePx: number;
  /** Tokens visuais produzidos por tile após o conector (ou 1:1). */
  tokensPerTile: number;
  /** Patches por lado dentro de um tile (útil em resize/anyres). */
  patchesPerTileSide: number;
  /** Total bruto de patches visuais N_v antes do conector multimodal. */
  rawPatches: number;
  /** Total de tokens visuais N_v' entregues ao LLM após o conector (PatchMerger 2×2 ou 1:1). */
  tokensAfterConnector: number;
  /** Fator de distorção da razão de aspecto (>= 1,00; 1,00 = zero distorção). */
  aspectDistortion: number;
  /** Razão de pixels de entrada por pixel processado na grade de alta resolução (> 1 = subamostragem). */
  pixelReductionFactor: number;
  /** Custo quadrático relativo de atenção: (N_v' / 576)^2. */
  relativeAttentionCost: number;
  /** Memória de KV cache visual no Prisma-8B em BF16 (MiB). */
  kvCacheMiB: number;
  /** Memória de KV cache visual em bytes exatos. */
  kvCacheBytes: number;
}

function ratioDistortion(a: number, b: number): number {
  if (a <= 0 || b <= 0) return 1;
  return Math.max(a / b, b / a);
}

/**
 * Seleciona a grade (cols, rows) de tiles 336×336 para AnyRes:
 * parte de clamp(round(W/336), 1, 4) × clamp(round(H/336), 1, 4) e, se exceder
 * MAX_ANYRES_HIGH_RES_TILES (9), escolhe a sub-grade (c <= rawCols, r <= rawRows, c*r <= 9)
 * que minimiza a distorção de aspecto (desempate por maior área c*r).
 */
export function selectAnyResGrid(width: number, height: number): { cols: number; rows: number } {
  const rawCols = clamp(Math.round(width / BASE_TILE_SIZE), 1, 4);
  const rawRows = clamp(Math.round(height / BASE_TILE_SIZE), 1, 4);

  if (rawCols * rawRows <= MAX_ANYRES_HIGH_RES_TILES) {
    return { cols: rawCols, rows: rawRows };
  }

  const targetAspect = width / height;
  let bestCols = 1;
  let bestRows = 1;
  let bestDistortion = Number.POSITIVE_INFINITY;
  let bestArea = 0;

  for (let c = 1; c <= rawCols; c += 1) {
    for (let r = 1; r <= rawRows; r += 1) {
      const area = c * r;
      if (area > MAX_ANYRES_HIGH_RES_TILES) continue;
      const dist = ratioDistortion(targetAspect, c / r);
      const isBetterDist = dist < bestDistortion - 1e-6;
      const isTieMoreArea = Math.abs(dist - bestDistortion) <= 1e-6 && area > bestArea;
      if (isBetterDist || isTieMoreArea) {
        bestDistortion = dist;
        bestArea = area;
        bestCols = c;
        bestRows = r;
      }
    }
  }

  return { cols: bestCols, rows: bestRows };
}

/**
 * Calcula o orçamento exato de patches, tokens visuais após PatchMerger 2×2,
 * distorção de aspecto, custo quadrático relativo de atenção e KV cache no Prisma-8B.
 */
export function computePatchBudget(rawParams: PatchResolutionLabProps): PatchBudgetResult {
  const width = clamp(Math.round(rawParams.width), 224, 2048);
  const height = clamp(Math.round(rawParams.height), 224, 2048);
  const patchSize: PatchSizeOption = rawParams.patchSize === 16 ? 16 : 14;
  const mode: PatchResolutionMode = rawParams.mode;
  const merge2x2 = Boolean(rawParams.merge2x2);

  const tileSidePx = merge2x2
    ? Math.floor(BASE_TILE_SIZE / (2 * patchSize)) * (2 * patchSize)
    : Math.floor(BASE_TILE_SIZE / patchSize) * patchSize;
  const patchesPerTileSide = tileSidePx / patchSize;
  const tokensPerTile = merge2x2
    ? (patchesPerTileSide / 2) ** 2
    : patchesPerTileSide ** 2;
  const inputAspect = width / height;

  let effectiveWidth: number;
  let effectiveHeight: number;
  let tileCols: number;
  let tileRows: number;
  let highResTiles: number;
  let hasThumbnail: boolean;
  let tiles: number;
  let gridW: number;
  let gridH: number;
  let rawPatches: number;
  let aspectDistortion: number;

  if (mode === 'resize') {
    effectiveWidth = tileSidePx;
    effectiveHeight = tileSidePx;
    tileCols = 1;
    tileRows = 1;
    highResTiles = 1;
    hasThumbnail = false;
    tiles = 1;
    gridW = patchesPerTileSide;
    gridH = patchesPerTileSide;
    rawPatches = gridW * gridH;
    aspectDistortion = ratioDistortion(inputAspect, 1);
  } else if (mode === 'anyres') {
    const grid = selectAnyResGrid(width, height);
    tileCols = grid.cols;
    tileRows = grid.rows;
    highResTiles = tileCols * tileRows;
    hasThumbnail = true;
    tiles = highResTiles + 1;
    effectiveWidth = tileCols * tileSidePx;
    effectiveHeight = tileRows * tileSidePx;
    gridW = tileCols * patchesPerTileSide;
    gridH = tileRows * patchesPerTileSide;
    rawPatches = tiles * patchesPerTileSide * patchesPerTileSide;
    aspectDistortion = ratioDistortion(inputAspect, effectiveWidth / effectiveHeight);
  } else {
    // Resolução nativa (NaViT / Qwen2-VL): arredonda para múltiplo de 2*P (mínimo 2*P)
    const unit = 2 * patchSize;
    effectiveWidth = Math.max(unit, Math.round(width / unit) * unit);
    effectiveHeight = Math.max(unit, Math.round(height / unit) * unit);
    tileCols = 1;
    tileRows = 1;
    highResTiles = 1;
    hasThumbnail = false;
    tiles = 1;
    gridW = effectiveWidth / patchSize;
    gridH = effectiveHeight / patchSize;
    rawPatches = gridW * gridH;
    const origRatio = width / height;
    const effRatio = effectiveWidth / effectiveHeight;
    aspectDistortion = Math.max(effRatio / origRatio, origRatio / effRatio);
  }

  const pixelReductionFactor = (width * height) / (effectiveWidth * effectiveHeight);
  const tokensAfterConnector =
    mode === 'native'
      ? merge2x2
        ? (gridW / 2) * (gridH / 2)
        : rawPatches
      : tiles * tokensPerTile;
  const relativeAttentionCost = (tokensAfterConnector / BASE_REF_TOKENS) ** 2;
  const kvCacheBytes = tokensAfterConnector * PRISMA_8B_KV_BYTES_PER_TOKEN;
  const kvCacheMiB = kvCacheBytes / (1024 * 1024);

  return {
    width,
    height,
    patchSize,
    mode,
    merge2x2,
    effectiveWidth,
    effectiveHeight,
    tileCols,
    tileRows,
    highResTiles,
    hasThumbnail,
    tiles,
    gridW,
    gridH,
    tileSidePx,
    tokensPerTile,
    patchesPerTileSide,
    rawPatches,
    tokensAfterConnector,
    aspectDistortion,
    pixelReductionFactor,
    relativeAttentionCost,
    kvCacheMiB,
    kvCacheBytes,
  };
}

function getBudgetRegimeView(
  budget: PatchBudgetResult,
): { tone: RegimeTone; tag: string; text: string; meta: string } {
  if (budget.mode === 'resize') {
    const severeLoss = budget.pixelReductionFactor >= 6 || budget.aspectDistortion >= 1.5;
    return {
      tone: severeLoss ? 'warn' : 'info',
      tag: severeLoss
        ? `Redimensionamento destrutivo (${budget.tileSidePx}×${budget.tileSidePx})`
        : `Resolução fixa econômica (${budget.tileSidePx}×${budget.tileSidePx})`,
      text: severeLoss
        ? `A imagem de ${budget.width}×${budget.height} px é espremida em ${budget.tileSidePx}×${budget.tileSidePx} px (redução de ${formatPt(budget.pixelReductionFactor, 1)}× em pixels e distorção de aspecto de ${formatPt(budget.aspectDistortion, 2)}×): ótimo custo, mas texto miúdo e detalhes de OCR ficam ilegíveis.`
        : `Grade fixa de ${budget.gridW}×${budget.gridH} patches mantém orçamento previsível de ${formatIntPt(budget.tokensAfterConnector)} tokens (${formatPt(budget.kvCacheMiB, 1)} MiB no KV cache do Prisma-8B).`,
      meta: `${formatPt(budget.pixelReductionFactor, 1)}× menos pixels`,
    };
  }

  if (budget.tokensAfterConnector > 3500) {
    return {
      tone: 'danger',
      tag: 'Explosão quadrática de tokens visuais',
      text: `Com ${formatIntPt(budget.tokensAfterConnector)} tokens visuais, o custo relativo de atenção sobe para ${formatPt(budget.relativeAttentionCost, 1)}× a referência 336² e consome ${formatPt(budget.kvCacheMiB, 1)} MiB de KV cache por imagem — ativar a fusão espacial 2×2 reduz 4× os tokens e ~16× a atenção.`,
      meta: `${formatPt(budget.relativeAttentionCost, 1)}× atenção`,
    };
  }

  if (budget.mode === 'anyres') {
    return {
      tone: budget.merge2x2 ? 'ok' : 'warn',
      tag: `AnyRes · ${budget.tileCols}×${budget.tileRows} tiles + miniatura`,
      text: `A imagem é dividida em ${budget.highResTiles} tiles de alta resolução (${budget.effectiveWidth}×${budget.effectiveHeight} px) mais 1 miniatura global ${budget.tileSidePx}×${budget.tileSidePx} (${budget.tiles} tiles ao todo), gerando ${formatIntPt(budget.rawPatches)} patches brutos → ${formatIntPt(budget.tokensAfterConnector)} tokens no LLM.`,
      meta: `distorção ${formatPt(budget.aspectDistortion, 2)}×`,
    };
  }

  const exactAspect = budget.aspectDistortion <= 1.0005;
  return {
    tone: budget.merge2x2 ? 'ok' : 'accent',
    tag: exactAspect
      ? 'Resolução nativa (aspecto exato)'
      : 'Resolução nativa (aspecto preservado)',
    text: `Sem recorte nem esmagamento: dimensões ajustadas ao múltiplo de 2P (${budget.effectiveWidth}×${budget.effectiveHeight} px, grade ${budget.gridW}×${budget.gridH}), entregando ${formatIntPt(budget.tokensAfterConnector)} tokens ao LLM com preservação fiel de geometria e texto (distorção ${formatPt(budget.aspectDistortion, 2)}×).`,
    meta: `aspecto ${formatPt(budget.aspectDistortion, 2)}×`,
  };
}

const MODE_OPTIONS: readonly { id: PatchResolutionMode; label: string; shortLabel: string }[] = [
  {
    id: 'resize',
    label: 'Redimensionar fixo (336×336)',
    shortLabel: 'Fixo 336×336',
  },
  {
    id: 'anyres',
    label: 'Ladrilhamento AnyRes (tiles + miniatura)',
    shortLabel: 'AnyRes',
  },
  {
    id: 'native',
    label: 'Resolução nativa (NaViT / Qwen2-VL)',
    shortLabel: 'Nativa (NaViT)',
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

const LEGEND_ITEM_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: '6px',
  fontSize: '0.75rem',
  color: 'var(--ink)',
};

function PatchResolutionLab(props: PatchResolutionLabProps): JSX.Element {
  const initialState = useMemo<PatchResolutionLabProps>(
    () => ({
      width: clamp(Math.round(props.width ?? DEFAULT_PATCH_RESOLUTION_PROPS.width), 224, 2048),
      height: clamp(Math.round(props.height ?? DEFAULT_PATCH_RESOLUTION_PROPS.height), 224, 2048),
      patchSize: props.patchSize === 16 ? 16 : DEFAULT_PATCH_RESOLUTION_PROPS.patchSize,
      mode: props.mode ?? DEFAULT_PATCH_RESOLUTION_PROPS.mode,
      merge2x2: props.merge2x2 ?? DEFAULT_PATCH_RESOLUTION_PROPS.merge2x2,
    }),
    [props.width, props.height, props.patchSize, props.mode, props.merge2x2],
  );

  const [state, setState, resetState] = useSyncedProps<PatchResolutionLabProps>(initialState);

  const budget = useMemo(() => computePatchBudget(state), [state]);
  const regime = useMemo(() => getBudgetRegimeView(budget), [budget]);

  // Comparação instantânea das 3 estratégias na mesma imagem e configuração (P, merge2x2)
  const comparison = useMemo(() => {
    return MODE_OPTIONS.map((opt) => ({
      ...opt,
      result: computePatchBudget({ ...state, mode: opt.id }),
    }));
  }, [state]);

  const activePresetId = useMemo<PatchPresetId | null>(() => {
    for (const preset of PATCH_RESOLUTION_PRESETS) {
      if (preset.width === state.width && preset.height === state.height) {
        return preset.id;
      }
    }
    return null;
  }, [state.width, state.height]);

  const isDefaultState =
    state.width === initialState.width &&
    state.height === initialState.height &&
    state.patchSize === initialState.patchSize &&
    state.mode === initialState.mode &&
    state.merge2x2 === initialState.merge2x2;

  const handleSelectPreset = (presetId: string): void => {
    const found = PATCH_RESOLUTION_PRESETS.find((item) => item.id === presetId);
    if (!found) return;
    setState((prev) => ({
      ...prev,
      width: found.width,
      height: found.height,
    }));
  };

  // Geometria do painel SVG principal (viewBox 540×248)
  const stageGeometry = useMemo(() => {
    const boxLeft = 22;
    const boxTop = 34;
    const maxW = 310;
    const maxH = 166;
    const centerX = boxLeft + maxW / 2;
    const centerY = boxTop + maxH / 2;

    // Retângulo original proporcional a (W, H)
    const origAspect = state.width / state.height;
    let origW = maxW;
    let origH = origW / origAspect;
    if (origH > maxH) {
      origH = maxH;
      origW = origH * origAspect;
    }

    // Retângulo efetivo processado: quadrado no modo resize; proporcional a effectiveW/effectiveH em anyres/native
    const effAspect = budget.effectiveWidth / budget.effectiveHeight;
    let drawW = maxW;
    let drawH = drawW / effAspect;
    if (drawH > maxH) {
      drawH = maxH;
      drawW = drawH * effAspect;
    }
    if (budget.mode === 'resize') {
      const side = Math.min(maxH, 152);
      drawW = side;
      drawH = side;
    }

    const drawX = centerX - drawW / 2;
    const drawY = centerY - drawH / 2;
    const origX = centerX - origW / 2;
    const origY = centerY - origH / 2;

    // Linhas internas de grade de patches (subamostradas visualmente para manter nitidez)
    const visualCols = Math.min(budget.gridW, 24);
    const visualRows = Math.min(budget.gridH, 24);

    // Tamanho visual de 1 patch (ou bloco 2x2 se merge2x2) destacado no canto superior esquerdo
    const patchDrawW = Math.max(8, drawW / visualCols);
    const patchDrawH = Math.max(8, drawH / visualRows);

    return {
      centerX,
      centerY,
      drawX,
      drawY,
      drawW,
      drawH,
      origX,
      origY,
      origW,
      origH,
      visualCols,
      visualRows,
      patchDrawW,
      patchDrawH,
    };
  }, [state.width, state.height, budget]);

  const maxCompTokens = useMemo(() => {
    const maxTok = Math.max(BASE_REF_TOKENS, ...comparison.map((c) => c.result.tokensAfterConnector));
    return Math.ceil(maxTok * 1.12);
  }, [comparison]);

  const attentionTone =
    budget.relativeAttentionCost >= 16
      ? 'danger'
      : budget.relativeAttentionCost >= 4
        ? 'warn'
        : budget.relativeAttentionCost <= 1.05
          ? 'ok'
          : 'accent';

  const kvTone =
    budget.kvCacheMiB >= 400
      ? 'danger'
      : budget.kvCacheMiB >= 180
        ? 'warn'
        : 'info';

  return (
    <LabShell
      ariaLabel="Laboratório interativo de resolução dinâmica, ladrilhamento AnyRes e orçamento de tokens visuais"
      title="Laboratório de Resolução Dinâmica, Patches e Orçamento Visual"
      subtitle="Varie as dimensões da imagem, o tamanho do patch (P), a estratégia de resolução e a fusão 2×2 para observar como nascem os tokens visuais, o custo quadrático de atenção e a memória de KV cache no Prisma-8B."
      presets={PATCH_RESOLUTION_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          <strong>Contabilidade de referência (Prisma-8B, BF16):</strong> cada token visual ocupa{' '}
          <code>2 · L · n_kv · d_k · 2 B = 131.072 B = 128 KiB</code> (<code>0,125 MiB</code>) no{' '}
          <em>KV cache</em> (com <code>L=32, n_kv=8, d_k=128</code>). O custo relativo de atenção
          compara <code>(Nᵥ&apos; / 576)²</code> contra uma imagem fixa de <code>336×336</code> com{' '}
          <code>P=14</code> sem fusão <code>2×2</code>.
        </>
      }
    >
      <RegimeBanner tone={regime.tone} tag={regime.tag} meta={regime.meta}>
        {regime.text}
      </RegimeBanner>

      {/* Sliders de resolução */}
      <ControlsGrid cols={2}>
        <ParamSlider
          label="Largura da imagem (px)"
          value={state.width}
          min={224}
          max={2048}
          step={32}
          formatValue={(v) => `${formatIntPt(v)} px`}
          showBounds
          hint="Largura original W em pixels antes do pré-processamento visual."
          onChange={(next) => setState((prev) => ({ ...prev, width: next }))}
        />
        <ParamSlider
          label="Altura da imagem (px)"
          value={state.height}
          min={224}
          max={2048}
          step={32}
          formatValue={(v) => `${formatIntPt(v)} px`}
          showBounds
          hint={`Altura original H em pixels (razão de aspecto W:H atual = ${formatPt(state.width / state.height, 2)}:1).`}
          onChange={(next) => setState((prev) => ({ ...prev, height: next }))}
        />
      </ControlsGrid>

      {/* Controles discretos: Estratégia, Tamanho do Patch e Fusão 2×2 */}
      <div
        style={{
          display: 'flex',
          flexDirection: 'column',
          gap: '12px',
          paddingBottom: '14px',
          borderBottom: '1px solid var(--line)',
        }}
      >
        {/* Estratégia de resolução */}
        <div style={SELECTOR_GROUP_STYLE}>
          <span className="wlab-slider-label" style={SELECTOR_LABEL_STYLE}>
            Estratégia de resolução
          </span>
          <div style={SELECTOR_ROW_STYLE} role="group" aria-label="Estratégia de resolução">
            {MODE_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className="wlab-preset-btn"
                aria-pressed={state.mode === opt.id}
                onClick={() => setState((prev) => ({ ...prev, mode: opt.id }))}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {/* Linha 2: Tamanho do patch (P) + Fusão espacial 2×2 (PatchMerger) */}
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
            gap: '12px 20px',
          }}
        >
          <div style={SELECTOR_GROUP_STYLE}>
            <span className="wlab-slider-label" style={SELECTOR_LABEL_STYLE}>
              Tamanho do patch (P)
            </span>
            <div style={SELECTOR_ROW_STYLE} role="group" aria-label="Tamanho do patch (P)">
              <button
                type="button"
                className="wlab-preset-btn"
                aria-pressed={state.patchSize === 14}
                onClick={() => setState((prev) => ({ ...prev, patchSize: 14 }))}
              >
                14×14 px
              </button>
              <button
                type="button"
                className="wlab-preset-btn"
                aria-pressed={state.patchSize === 16}
                onClick={() => setState((prev) => ({ ...prev, patchSize: 16 }))}
              >
                16×16 px
              </button>
            </div>
          </div>

          <div style={SELECTOR_GROUP_STYLE}>
            <span className="wlab-slider-label" style={SELECTOR_LABEL_STYLE}>
              Fusão espacial 2×2 (PatchMerger)
            </span>
            <div
              style={SELECTOR_ROW_STYLE}
              role="group"
              aria-label="Fusão espacial 2×2 (PatchMerger)"
            >
              <button
                type="button"
                className="wlab-preset-btn"
                aria-pressed={state.merge2x2}
                onClick={() => setState((prev) => ({ ...prev, merge2x2: true }))}
              >
                Ativada (4× menos tokens)
              </button>
              <button
                type="button"
                className="wlab-preset-btn"
                aria-pressed={!state.merge2x2}
                onClick={() => setState((prev) => ({ ...prev, merge2x2: false }))}
              >
                Desativada (1:1)
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* KPI Strip SEM columns={4} fixo — flui para 2×2 limpo em Mobile 390px */}
      <KpiStrip ariaLabel="Orçamento de tokens visuais, atenção e memória KV cache">
        <KpiCard
          label="Tokens visuais (Nᵥ')"
          value={formatIntPt(budget.tokensAfterConnector)}
          sublabel={
            budget.merge2x2
              ? `${formatIntPt(budget.rawPatches)} patches → 4× menos`
              : `${formatIntPt(budget.rawPatches)} patches (sem fusão 1:1)`
          }
          tone="accent"
        />
        <KpiCard
          label="Tiles & Grade de Patches"
          value={
            budget.mode === 'anyres'
              ? `${budget.tiles} tiles`
              : `${budget.gridW}×${budget.gridH}`
          }
          sublabel={
            budget.mode === 'anyres'
              ? `${budget.tileCols}×${budget.tileRows} + 1 global · ${budget.patchesPerTileSide}²/tile`
              : `1 grade · ${budget.effectiveWidth}×${budget.effectiveHeight} px`
          }
          tone="neutral"
        />
        <KpiCard
          label="Atenção Quadrática"
          value={`${formatPt(budget.relativeAttentionCost, 2)}×`}
          sublabel="Relativa a 336² (576 tok = 1,00×)"
          tone={attentionTone}
        />
        <KpiCard
          label="KV Cache (Prisma-8B)"
          value={`${formatPt(budget.kvCacheMiB, 1)} MiB`}
          sublabel={`128 KiB/tok · aspecto ${formatPt(budget.aspectDistortion, 2)}×`}
          tone={kvTone}
        />
      </KpiStrip>

      {/* Painel 1: Geometria interativa da imagem, tiles e célula de patch */}
      <VizPanel
        title="1. Geometria de Particionamento: Imagem, Tiles e Célula de Patch"
        subtitle={`Entrada ${budget.width}×${budget.height} px (aspecto ${formatPt(budget.width / budget.height, 2)}:1) → grade processada ${budget.effectiveWidth}×${budget.effectiveHeight} px`}
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="16" height="12" viewBox="0 0 16 12" aria-hidden="true">
                <rect
                  x="1"
                  y="1"
                  width="14"
                  height="10"
                  rx="2"
                  fill={CHART_COLORS[0]}
                  fillOpacity="0.22"
                  stroke={CHART_COLORS[0]}
                  strokeWidth="1.5"
                />
              </svg>
              Grade processada
            </span>
            {budget.mode === 'anyres' && (
              <span style={LEGEND_ITEM_STYLE}>
                <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true">
                  <line
                    x1="1"
                    y1="6"
                    x2="19"
                    y2="6"
                    stroke={CHART_COLORS[1]}
                    strokeWidth="2.2"
                    strokeDasharray={CHART_DASH_PATTERNS[1]}
                  />
                </svg>
                Cortes de tile ({budget.tileSidePx}×{budget.tileSidePx})
              </span>
            )}
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="16" height="12" viewBox="0 0 16 12" aria-hidden="true">
                <rect
                  x="2"
                  y="1"
                  width="12"
                  height="10"
                  rx="1.5"
                  fill={CHART_COLORS[2]}
                  fillOpacity="0.45"
                  stroke={CHART_COLORS[2]}
                  strokeWidth="1.8"
                />
              </svg>
              {budget.merge2x2 ? 'Bloco 2×2 (4 patches → 1 token)' : `Patch P×P (${budget.patchSize}×${budget.patchSize} px)`}
            </span>
          </>
        }
        caption={
          budget.mode === 'resize'
            ? `O contorno pontilhado indica a proporção original W×H; ao forçar ${budget.tileSidePx}×${budget.tileSidePx}, a imagem sofre compressão espacial e distorção de aspecto.`
            : budget.mode === 'anyres'
              ? `As linhas tracejadas em âmbar demarcam os tiles de alta resolução ${budget.tileSidePx}×${budget.tileSidePx}; à direita, a miniatura global preserva o contexto holístico da cena.`
              : 'Na resolução nativa (NaViT / Qwen2-VL), a imagem mantém a razão de aspecto fiel (múltiplo de 2P) sem cortes em tiles nem miniatura extra.'
        }
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 248"
          role="img"
          aria-label={`Visualização geométrica da imagem ${budget.width} por ${budget.height} pixels no modo ${budget.mode}, com ${budget.tiles} tiles, grade ${budget.gridW} por ${budget.gridH} patches e ${budget.tokensAfterConnector} tokens após o conector.`}
        >
          {/* Zona esquerda: retângulo da imagem com grade de patches e cortes de tiles */}
          <g>
            {/* Contorno fantasma da proporção original (visível no modo resize quando há distorção) */}
            {budget.mode === 'resize' && budget.aspectDistortion > 1.03 && (
              <g>
                <rect
                  x={stageGeometry.origX}
                  y={stageGeometry.origY}
                  width={stageGeometry.origW}
                  height={stageGeometry.origH}
                  rx="4"
                  fill="none"
                  stroke={SVG_TOKENS.muted}
                  strokeWidth="1.2"
                  strokeDasharray="4 4"
                />
                <text
                  x={stageGeometry.origX + stageGeometry.origW}
                  y={Math.max(18, stageGeometry.origY - 6)}
                  textAnchor="end"
                  fill={SVG_TOKENS.muted}
                  fontSize="10.5"
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  Original {budget.width}×{budget.height}
                </text>
              </g>
            )}

            {/* Corpo principal da imagem processada */}
            <rect
              x={stageGeometry.drawX}
              y={stageGeometry.drawY}
              width={stageGeometry.drawW}
              height={stageGeometry.drawH}
              rx="4"
              fill={CHART_COLORS[0]}
              fillOpacity="0.10"
              stroke={CHART_COLORS[0]}
              strokeWidth="1.8"
            />

            {/* Linhas finas da grade de patches (representação nítida) */}
            <g stroke={CHART_COLORS[0]} strokeOpacity="0.28" strokeWidth="0.7">
              {Array.from({ length: stageGeometry.visualCols - 1 }, (_, idx) => {
                const x =
                  stageGeometry.drawX + ((idx + 1) / stageGeometry.visualCols) * stageGeometry.drawW;
                return (
                  <line
                    key={`vc-${idx}`}
                    x1={x}
                    y1={stageGeometry.drawY}
                    x2={x}
                    y2={stageGeometry.drawY + stageGeometry.drawH}
                  />
                );
              })}
              {Array.from({ length: stageGeometry.visualRows - 1 }, (_, idx) => {
                const y =
                  stageGeometry.drawY + ((idx + 1) / stageGeometry.visualRows) * stageGeometry.drawH;
                return (
                  <line
                    key={`vr-${idx}`}
                    x1={stageGeometry.drawX}
                    y1={y}
                    x2={stageGeometry.drawX + stageGeometry.drawW}
                    y2={y}
                  />
                );
              })}
            </g>

            {/* Linhas fortes de corte de tiles no modo AnyRes */}
            {budget.mode === 'anyres' && (
              <g>
                {Array.from({ length: budget.tileCols - 1 }, (_, idx) => {
                  const x =
                    stageGeometry.drawX + ((idx + 1) / budget.tileCols) * stageGeometry.drawW;
                  return (
                    <line
                      key={`tc-${idx}`}
                      x1={x}
                      y1={stageGeometry.drawY}
                      x2={x}
                      y2={stageGeometry.drawY + stageGeometry.drawH}
                      stroke={CHART_COLORS[1]}
                      strokeWidth="2.2"
                      strokeDasharray={CHART_DASH_PATTERNS[1]}
                    />
                  );
                })}
                {Array.from({ length: budget.tileRows - 1 }, (_, idx) => {
                  const y =
                    stageGeometry.drawY + ((idx + 1) / budget.tileRows) * stageGeometry.drawH;
                  return (
                    <line
                      key={`tr-${idx}`}
                      x1={stageGeometry.drawX}
                      y1={y}
                      x2={stageGeometry.drawX + stageGeometry.drawW}
                      y2={y}
                      stroke={CHART_COLORS[1]}
                      strokeWidth="2.2"
                      strokeDasharray={CHART_DASH_PATTERNS[1]}
                    />
                  );
                })}
                {/* Rótulos T1..Tk discretos no centro de cada tile */}
                {Array.from({ length: budget.tileRows }, (_, r) =>
                  Array.from({ length: budget.tileCols }, (_, c) => {
                    const tileIndex = r * budget.tileCols + c + 1;
                    const tx =
                      stageGeometry.drawX + ((c + 0.5) / budget.tileCols) * stageGeometry.drawW;
                    const ty =
                      stageGeometry.drawY + ((r + 0.5) / budget.tileRows) * stageGeometry.drawH;
                    return (
                      <g key={`tl-${r}-${c}`}>
                        <rect
                          x={tx - 15}
                          y={ty - 9}
                          width="30"
                          height="18"
                          rx="4"
                          fill={SVG_TOKENS.paper}
                          fillOpacity="0.86"
                          stroke={CHART_COLORS[1]}
                          strokeWidth="1"
                        />
                        <text
                          x={tx}
                          y={ty + 3.5}
                          textAnchor="middle"
                          fill={SVG_TOKENS.ink}
                          fontSize="10.5"
                          fontWeight="700"
                          fontFamily={SVG_TOKENS.fontMono}
                        >
                          T{tileIndex}
                        </text>
                      </g>
                    );
                  }),
                )}
              </g>
            )}

            {/* Célula de patch (ou bloco 2×2 PatchMerger) destacada */}
            {(() => {
              const span = budget.merge2x2 ? 2 : 1;
              const pw = Math.min(stageGeometry.drawW * 0.45, stageGeometry.patchDrawW * span);
              const ph = Math.min(stageGeometry.drawH * 0.45, stageGeometry.patchDrawH * span);
              return (
                <g>
                  <rect
                    x={stageGeometry.drawX + 1}
                    y={stageGeometry.drawY + 1}
                    width={pw}
                    height={ph}
                    fill={CHART_COLORS[2]}
                    fillOpacity="0.48"
                    stroke={CHART_COLORS[2]}
                    strokeWidth="2.2"
                  />
                  {budget.merge2x2 && (
                    <>
                      <line
                        x1={stageGeometry.drawX + 1 + pw / 2}
                        y1={stageGeometry.drawY + 1}
                        x2={stageGeometry.drawX + 1 + pw / 2}
                        y2={stageGeometry.drawY + 1 + ph}
                        stroke={SVG_TOKENS.paper}
                        strokeWidth="1"
                      />
                      <line
                        x1={stageGeometry.drawX + 1}
                        y1={stageGeometry.drawY + 1 + ph / 2}
                        x2={stageGeometry.drawX + 1 + pw}
                        y2={stageGeometry.drawY + 1 + ph / 2}
                        stroke={SVG_TOKENS.paper}
                        strokeWidth="1"
                      />
                    </>
                  )}
                </g>
              );
            })()}

            {/* Cotas da grade principal */}
            <text
              x={stageGeometry.centerX}
              y={222}
              textAnchor="middle"
              fill={SVG_TOKENS.ink}
              fontSize="11"
              fontWeight="600"
              fontFamily={SVG_TOKENS.fontMono}
            >
              {budget.effectiveWidth}×{budget.effectiveHeight} px · grade {budget.gridW}×{budget.gridH} patches
            </text>
            <text
              x={stageGeometry.centerX}
              y={238}
              textAnchor="middle"
              fill={SVG_TOKENS.muted}
              fontSize="10.5"
              fontFamily={SVG_TOKENS.fontSans}
            >
              {budget.mode === 'anyres'
                ? `${budget.highResTiles} tiles de alta resolução (${budget.tileCols}×${budget.tileRows})`
                : budget.mode === 'resize'
                  ? `Subamostragem ${formatPt(budget.pixelReductionFactor, 1)}× · distorção ${formatPt(budget.aspectDistortion, 2)}×`
                  : `Resolução nativa múltipla de 2P = ${2 * budget.patchSize} px`}
            </text>
          </g>

          {/* Divisor vertical */}
          <line
            x1="354"
            y1="20"
            x2="354"
            y2="234"
            stroke={SVG_TOKENS.line}
            strokeWidth="1.2"
            strokeDasharray="3 3"
          />

          {/* Zona direita: +1 Miniatura global (AnyRes) OU zoom do Patch / PatchMerger 2×2 */}
          {budget.mode === 'anyres' ? (
            <g transform="translate(370, 26)">
              <text
                x="76"
                y="12"
                textAnchor="middle"
                fill={SVG_TOKENS.ink}
                fontSize="11.5"
                fontWeight="700"
                fontFamily={SVG_TOKENS.fontSans}
              >
                +1 Miniatura Global
              </text>
              <text
                x="76"
                y="27"
                textAnchor="middle"
                fill={SVG_TOKENS.muted}
                fontSize="10.5"
                fontFamily={SVG_TOKENS.fontMono}
              >
                {budget.tileSidePx}×{budget.tileSidePx} px ({budget.patchesPerTileSide}×{budget.patchesPerTileSide})
              </text>

              {/* Quadrado da miniatura */}
              <rect
                x="28"
                y="40"
                width="96"
                height="96"
                rx="4"
                fill={CHART_COLORS[3]}
                fillOpacity="0.14"
                stroke={CHART_COLORS[3]}
                strokeWidth="1.8"
                strokeDasharray="5 3"
              />
              <g stroke={CHART_COLORS[3]} strokeOpacity="0.32" strokeWidth="0.7">
                {[1, 2, 3, 4, 5].map((i) => (
                  <g key={`mg-${i}`}>
                    <line x1={28 + i * 16} y1={40} x2={28 + i * 16} y2={136} />
                    <line x1={28} y1={40 + i * 16} x2={124} y2={40 + i * 16} />
                  </g>
                ))}
              </g>
              <text
                x="76"
                y="92"
                textAnchor="middle"
                fill={SVG_TOKENS.ink}
                fontSize="11"
                fontWeight="700"
                fontFamily={SVG_TOKENS.fontMono}
              >
                T₀ (global)
              </text>

              {/* Resumo do conector abaixo */}
              <rect
                x="0"
                y="150"
                width="154"
                height="54"
                rx="6"
                fill={SVG_TOKENS.surface}
                stroke={SVG_TOKENS.line}
                strokeWidth="1"
              />
              <text
                x="77"
                y="170"
                textAnchor="middle"
                fill={SVG_TOKENS.ink}
                fontSize="10.5"
                fontWeight="700"
                fontFamily={SVG_TOKENS.fontMono}
              >
                {budget.tiles} × {budget.patchesPerTileSide * budget.patchesPerTileSide} = {formatIntPt(budget.rawPatches)}
              </text>
              <text
                x="77"
                y="188"
                textAnchor="middle"
                fill={CHART_COLORS[2]}
                fontSize="10.5"
                fontWeight="600"
                fontFamily={SVG_TOKENS.fontMono}
              >
                {budget.merge2x2
                  ? `÷ 4 → ${formatIntPt(budget.tokensAfterConnector)} tok`
                  : `1:1 → ${formatIntPt(budget.tokensAfterConnector)} tok`}
              </text>
            </g>
          ) : (
            <g transform="translate(370, 26)">
              <text
                x="76"
                y="12"
                textAnchor="middle"
                fill={SVG_TOKENS.ink}
                fontSize="11.5"
                fontWeight="700"
                fontFamily={SVG_TOKENS.fontSans}
              >
                {budget.merge2x2 ? 'Fusão Espacial 2×2' : 'Patch Individual (1:1)'}
              </text>
              <text
                x="76"
                y="27"
                textAnchor="middle"
                fill={SVG_TOKENS.muted}
                fontSize="10.5"
                fontFamily={SVG_TOKENS.fontMono}
              >
                {budget.merge2x2
                  ? `4 patches (${budget.patchSize}²) → 1 token`
                  : `1 patch (${budget.patchSize}×${budget.patchSize} px) → 1 token`}
              </text>

              {/* Ilustração 2x2 → 1 ou 1 → 1 */}
              {budget.merge2x2 ? (
                <g transform="translate(10, 44)">
                  <rect x="0" y="0" width="28" height="28" rx="3" fill={CHART_COLORS[2]} fillOpacity="0.32" stroke={CHART_COLORS[2]} strokeWidth="1.4" />
                  <rect x="32" y="0" width="28" height="28" rx="3" fill={CHART_COLORS[2]} fillOpacity="0.22" stroke={CHART_COLORS[2]} strokeWidth="1.4" />
                  <rect x="0" y="32" width="28" height="28" rx="3" fill={CHART_COLORS[2]} fillOpacity="0.22" stroke={CHART_COLORS[2]} strokeWidth="1.4" />
                  <rect x="32" y="32" width="28" height="28" rx="3" fill={CHART_COLORS[2]} fillOpacity="0.32" stroke={CHART_COLORS[2]} strokeWidth="1.4" />
                  <text x="30" y="76" textAnchor="middle" fill={SVG_TOKENS.muted} fontSize="10.5" fontFamily={SVG_TOKENS.fontMono}>
                    2×2 patches
                  </text>

                  {/* Seta */}
                  <line x1="68" y1="30" x2="90" y2="30" stroke={SVG_TOKENS.borderStrong} strokeWidth="1.8" />
                  <polygon points="90,26 98,30 90,34" fill={SVG_TOKENS.borderStrong} />

                  {/* Token fundido */}
                  <rect x="104" y="12" width="28" height="36" rx="4" fill={CHART_COLORS[0]} fillOpacity="0.28" stroke={CHART_COLORS[0]} strokeWidth="1.8" />
                  <text x="118" y="34" textAnchor="middle" fill={SVG_TOKENS.ink} fontSize="11" fontWeight="700" fontFamily={SVG_TOKENS.fontMono}>
                    t
                  </text>
                  <text x="118" y="76" textAnchor="middle" fill={CHART_COLORS[0]} fontSize="10.5" fontWeight="600" fontFamily={SVG_TOKENS.fontMono}>
                    1 token
                  </text>
                </g>
              ) : (
                <g transform="translate(14, 48)">
                  <rect x="6" y="6" width="44" height="44" rx="4" fill={CHART_COLORS[2]} fillOpacity="0.32" stroke={CHART_COLORS[2]} strokeWidth="1.6" />
                  <text x="28" y="32" textAnchor="middle" fill={SVG_TOKENS.ink} fontSize="11" fontWeight="700" fontFamily={SVG_TOKENS.fontMono}>
                    P×P
                  </text>
                  <line x1="58" y1="28" x2="82" y2="28" stroke={SVG_TOKENS.borderStrong} strokeWidth="1.8" />
                  <polygon points="82,24 90,28 82,32" fill={SVG_TOKENS.borderStrong} />
                  <rect x="96" y="10" width="28" height="36" rx="4" fill={CHART_COLORS[0]} fillOpacity="0.24" stroke={CHART_COLORS[0]} strokeWidth="1.6" />
                  <text x="110" y="32" textAnchor="middle" fill={SVG_TOKENS.ink} fontSize="11" fontWeight="700" fontFamily={SVG_TOKENS.fontMono}>
                    t
                  </text>
                </g>
              )}

              {/* Resumo numérico */}
              <rect
                x="0"
                y="150"
                width="154"
                height="54"
                rx="6"
                fill={SVG_TOKENS.surface}
                stroke={SVG_TOKENS.line}
                strokeWidth="1"
              />
              <text
                x="77"
                y="170"
                textAnchor="middle"
                fill={SVG_TOKENS.ink}
                fontSize="10.5"
                fontWeight="700"
                fontFamily={SVG_TOKENS.fontMono}
              >
                {budget.gridW}×{budget.gridH} = {formatIntPt(budget.rawPatches)}
              </text>
              <text
                x="77"
                y="188"
                textAnchor="middle"
                fill={CHART_COLORS[2]}
                fontSize="10.5"
                fontWeight="600"
                fontFamily={SVG_TOKENS.fontMono}
              >
                {budget.merge2x2
                  ? `÷ 4 → ${formatIntPt(budget.tokensAfterConnector)} tok`
                  : `1:1 → ${formatIntPt(budget.tokensAfterConnector)} tok`}
              </text>
            </g>
          )}
        </svg>
      </VizPanel>

      {/* Painel 2: Comparação direta das 3 estratégias na mesma imagem */}
      <VizPanel
        title="2. Comparação de Orçamento entre Estratégias na Mesma Imagem"
        subtitle={`Tokens visuais Nᵥ' e KV cache (Prisma-8B) para ${budget.width}×${budget.height} px, P=${budget.patchSize} e fusão 2×2 ${budget.merge2x2 ? 'ativada' : 'desativada'}`}
        caption="A linha vertical tracejada marca a referência de 576 tokens (336×336, P=14, sem fusão). A estratégia ativa aparece destacada com borda cheia e rótulo em negrito."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 164"
          role="img"
          aria-label={`Comparação entre as três estratégias para ${budget.width} por ${budget.height} pixels: Redimensionar fixo usa ${comparison[0].result.tokensAfterConnector} tokens, AnyRes usa ${comparison[1].result.tokensAfterConnector} tokens e Resolução nativa usa ${comparison[2].result.tokensAfterConnector} tokens.`}
        >
          {(() => {
            const labelW = 122;
            const barLeft = labelW + 8;
            const barMaxW = 280;
            const refX = barLeft + (BASE_REF_TOKENS / maxCompTokens) * barMaxW;
            const rowYs = [28, 72, 116];
            const barColors = [CHART_COLORS[5], CHART_COLORS[1], CHART_COLORS[2]];

            return (
              <g>
                {/* Linha de referência 576 tokens */}
                <line
                  x1={refX}
                  x2={refX}
                  y1={14}
                  y2={148}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth="1.2"
                  strokeDasharray="4 3"
                />
                <text
                  x={refX}
                  y={159}
                  textAnchor="middle"
                  fill={SVG_TOKENS.muted}
                  fontSize="10"
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  ref. 576 tok (1,00×)
                </text>

                {comparison.map((item, idx) => {
                  const y = rowYs[idx];
                  const isActive = item.id === state.mode;
                  const barW = Math.max(
                    6,
                    (item.result.tokensAfterConnector / maxCompTokens) * barMaxW,
                  );
                  const color = isActive ? CHART_COLORS[0] : barColors[idx];

                  return (
                    <g key={item.id}>
                      <text
                        x={labelW}
                        y={y + 13}
                        textAnchor="end"
                        fill={isActive ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                        fontSize="11.5"
                        fontWeight={isActive ? '700' : '500'}
                        fontFamily={SVG_TOKENS.fontSans}
                      >
                        {item.shortLabel}
                      </text>
                      <text
                        x={labelW}
                        y={y + 27}
                        textAnchor="end"
                        fill={SVG_TOKENS.muted}
                        fontSize="10"
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        aspecto {formatPt(item.result.aspectDistortion, 2)}×
                      </text>

                      {/* Trilho */}
                      <rect
                        x={barLeft}
                        y={y + 2}
                        width={barMaxW}
                        height="22"
                        rx="4"
                        fill={SVG_TOKENS.surface}
                      />

                      {/* Barra preenchida */}
                      <rect
                        x={barLeft}
                        y={y + 2}
                        width={barW}
                        height="22"
                        rx="4"
                        fill={color}
                        fillOpacity={isActive ? '0.88' : '0.45'}
                        stroke={color}
                        strokeWidth={isActive ? '1.8' : '1'}
                        strokeDasharray={isActive ? undefined : '4 2'}
                      />

                      {/* Readout à direita */}
                      <text
                        x={barLeft + barMaxW + 10}
                        y={y + 13}
                        fill={isActive ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                        fontSize="11"
                        fontWeight={isActive ? '700' : '600'}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatIntPt(item.result.tokensAfterConnector)} tok
                      </text>
                      <text
                        x={barLeft + barMaxW + 10}
                        y={y + 27}
                        fill={SVG_TOKENS.muted}
                        fontSize="10"
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatPt(item.result.kvCacheMiB, 1)} MiB · {formatPt(item.result.relativeAttentionCost, 2)}×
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

export const patchResolutionLabWidget: WidgetDefinition<PatchResolutionLabProps> = {
  id: 'patch-resolution-lab',
  bookSlug: 'visao-linguagem-vlms',
  kind: 'interactive_lab',
  title: 'Laboratório de Resolução Dinâmica, Patches e Orçamento Visual',
  propsSchema: patchResolutionLabPropsSchema,
  defaultProps: DEFAULT_PATCH_RESOLUTION_PROPS,
  Component: PatchResolutionLab,
};

export default patchResolutionLabWidget;
