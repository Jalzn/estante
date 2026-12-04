import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const anyresTilingPropsSchema = z
  .object({
    imgWidth: z.number().int().min(224).max(3840).default(1200),
    imgHeight: z.number().int().min(224).max(3840).default(1600),
    tileSize: z.number().int().min(224).max(512).default(384),
    maxTiles: z.number().int().min(1).max(12).default(6),
  })
  .strict();

export type AnyresTilingProps = z.infer<typeof anyresTilingPropsSchema>;

export const ANYRES_TILING_DEFAULT_PROPS: AnyresTilingProps = {
  imgWidth: 1200,
  imgHeight: 1600,
  tileSize: 384,
  maxTiles: 6,
};

const IMAGE_PRESETS: ReadonlyArray<{
  id: string;
  label: string;
  width: number;
  height: number;
}> = [
  { id: 'a4', label: 'Documento A4 (1200×1600)', width: 1200, height: 1600 },
  { id: 'pano', label: 'Panorâmica 21:9 (2100×900)', width: 2100, height: 900 },
  { id: 'screen', label: 'Captura 16:9 (1920×1080)', width: 1920, height: 1080 },
  { id: 'square', label: 'Quadrada (768×768)', width: 768, height: 768 },
];

const TILE_SIZE_PRESETS = [336, 384, 448] as const;
const PATCH_SIZE = 14; // perfil-vlm-7b (SigLIP/ViT-SO400M)

export interface AnyresCandidate {
  gh: number;
  gw: number;
  numTiles: number;
  gridW: number;
  gridH: number;
  scaledW: number;
  scaledH: number;
  effectiveRes: number;
  wastedArea: number;
  paddingPct: number;
}

export interface AnyresComputation {
  imgWidth: number;
  imgHeight: number;
  tileSize: number;
  maxTiles: number;
  aspectRatio: number;
  best: AnyresCandidate;
  totalTilesWithThumb: number;
  patchesPerTileSide: number;
  tokensPerTileRaw: number;
  tokensPerTileMerged: number;
  tokensFixedRaw: number;
  tokensAnyresRaw: number;
  tokensAnyresMerged: number;
  navitWidth: number;
  navitHeight: number;
  tokensNavitRaw: number;
  tokensNavitMerged: number;
  effectiveResFixed: number;
  detailGainVsFixed: number; // razão de pixels efetivos AnyRes / Fixo
  usefulPct: number;
  paddingPct: number;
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

export function computeAnyresTiling(
  imgWidth: number,
  imgHeight: number,
  tileSize: number,
  maxTiles: number,
): AnyresComputation {
  const W = Math.max(224, Math.min(3840, Math.round(imgWidth)));
  const H = Math.max(224, Math.min(3840, Math.round(imgHeight)));
  const S = Math.max(224, Math.min(512, Math.round(tileSize)));
  const K = Math.max(1, Math.min(12, Math.round(maxTiles)));

  // Algoritmo de seleção da grade ótima (LLaVA-NeXT / AnyRes):
  // maximiza resolução efetiva útil (sem upscaling); empates -> minimiza padding -> menos tiles.
  let best: AnyresCandidate | null = null;

  for (let gh = 1; gh <= K; gh += 1) {
    for (let gw = 1; gw <= K; gw += 1) {
      if (gh * gw > K) continue;
      const gridW = gw * S;
      const gridH = gh * S;
      const scale = Math.min(gridW / W, gridH / H);
      const scaledW = W * scale;
      const scaledH = H * scale;
      const effectiveW = Math.min(scaledW, W);
      const effectiveH = Math.min(scaledH, H);
      const effectiveRes = effectiveW * effectiveH;
      const totalGridArea = gridW * gridH;
      const wastedArea = Math.max(0, totalGridArea - scaledW * scaledH);
      const paddingPct = totalGridArea > 0 ? (wastedArea / totalGridArea) * 100 : 0;

      const candidate: AnyresCandidate = {
        gh,
        gw,
        numTiles: gh * gw,
        gridW,
        gridH,
        scaledW,
        scaledH,
        effectiveRes,
        wastedArea,
        paddingPct,
      };

      if (!best) {
        best = candidate;
      } else {
        const resDiff = candidate.effectiveRes - best.effectiveRes;
        const eps = Math.max(1, best.effectiveRes) * 1e-6;
        if (resDiff > eps) {
          best = candidate;
        } else if (Math.abs(resDiff) <= eps) {
          if (candidate.wastedArea < best.wastedArea - 1) {
            best = candidate;
          } else if (
            Math.abs(candidate.wastedArea - best.wastedArea) <= 1 &&
            candidate.numTiles < best.numTiles
          ) {
            best = candidate;
          }
        }
      }
    }
  }

  const chosen = best as AnyresCandidate;
  const totalTilesWithThumb = chosen.numTiles + 1;

  // Contagem de tokens visuais com patch P = 14 (perfil-vlm-7b)
  const patchesPerTileSide = Math.max(1, Math.floor(S / PATCH_SIZE));
  const tokensPerTileRaw = patchesPerTileSide * patchesPerTileSide;
  const mergedSide = Math.ceil(patchesPerTileSide / 2);
  const tokensPerTileMerged = mergedSide * mergedSide;

  const tokensFixedRaw = tokensPerTileRaw;
  const tokensAnyresRaw = totalTilesWithThumb * tokensPerTileRaw;
  const tokensAnyresMerged = totalTilesWithThumb * tokensPerTileMerged;

  // Comparação justa com NaViT nativo (fator 2*P = 28 px para merge 2x2, 0% padding)
  const maxBudgetArea = K * S * S;
  const navitScale = Math.min(1, Math.sqrt(maxBudgetArea / (W * H)));
  const factor = PATCH_SIZE * 2; // 28 px
  const navitWidth = Math.max(factor, Math.round((W * navitScale) / factor) * factor);
  const navitHeight = Math.max(factor, Math.round((H * navitScale) / factor) * factor);
  const tokensNavitRaw = (navitWidth / PATCH_SIZE) * (navitHeight / PATCH_SIZE);
  const tokensNavitMerged = (navitWidth / factor) * (navitHeight / factor);

  // Resolução efetiva do redimensionamento fixo 1x1 (mantendo proporção ou esmagado em SxS)
  const fixedScale = Math.min(S / W, S / H);
  const effectiveResFixed = Math.min(W * fixedScale, W) * Math.min(H * fixedScale, H);
  const detailGainVsFixed =
    effectiveResFixed > 0 ? chosen.effectiveRes / effectiveResFixed : 1;

  return {
    imgWidth: W,
    imgHeight: H,
    tileSize: S,
    maxTiles: K,
    aspectRatio: W / H,
    best: chosen,
    totalTilesWithThumb,
    patchesPerTileSide,
    tokensPerTileRaw,
    tokensPerTileMerged,
    tokensFixedRaw,
    tokensAnyresRaw,
    tokensAnyresMerged,
    navitWidth,
    navitHeight,
    tokensNavitRaw,
    tokensNavitMerged,
    effectiveResFixed,
    detailGainVsFixed,
    usefulPct: 100 - chosen.paddingPct,
    paddingPct: chosen.paddingPct,
  };
}

function AnyresTilingLabComponent(props: AnyresTilingProps) {
  const uid = useId();
  const [imgWidth, setImgWidth] = useState<number>(props.imgWidth);
  const [imgHeight, setImgHeight] = useState<number>(props.imgHeight);
  const [tileSize, setTileSize] = useState<number>(props.tileSize);
  const [maxTiles, setMaxTiles] = useState<number>(props.maxTiles);

  useEffect(() => {
    setImgWidth(props.imgWidth);
    setImgHeight(props.imgHeight);
    setTileSize(props.tileSize);
    setMaxTiles(props.maxTiles);
  }, [props.imgWidth, props.imgHeight, props.tileSize, props.maxTiles]);

  const data = useMemo(
    () => computeAnyresTiling(imgWidth, imgHeight, tileSize, maxTiles),
    [imgWidth, imgHeight, tileSize, maxTiles],
  );

  const handleReset = () => {
    setImgWidth(props.imgWidth);
    setImgHeight(props.imgHeight);
    setTileSize(props.tileSize);
    setMaxTiles(props.maxTiles);
  };

  // Geometria SVG Painel 1: Grade AnyRes + Thumbnail Global
  const gridSvgW = 380;
  const gridSvgH = 312;
  const maxGridDrawW = 216;
  const maxGridDrawH = 216;
  const drawScale = Math.min(
    maxGridDrawW / data.best.gridW,
    maxGridDrawH / data.best.gridH,
  );
  const drawGridW = data.best.gridW * drawScale;
  const drawGridH = data.best.gridH * drawScale;
  const gridOriginX = 18 + (maxGridDrawW - drawGridW) / 2;
  const gridOriginY = 46 + (maxGridDrawH - drawGridH) / 2;

  const drawImgW = data.best.scaledW * drawScale;
  const drawImgH = data.best.scaledH * drawScale;
  const drawImgX = gridOriginX + (drawGridW - drawImgW) / 2;
  const drawImgY = gridOriginY + (drawGridH - drawImgH) / 2;

  const tileDrawW = drawGridW / data.best.gw;
  const tileDrawH = drawGridH / data.best.gh;

  // Caixa do thumbnail global (sempre fixa à direita)
  const thumbX = 282;
  const thumbY = 114;
  const thumbSize = 76;
  const thumbScale = Math.min(thumbSize / data.imgWidth, thumbSize / data.imgHeight);
  const thumbImgW = data.imgWidth * thumbScale;
  const thumbImgH = data.imgHeight * thumbScale;
  const thumbImgX = thumbX + (thumbSize - thumbImgW) / 2;
  const thumbImgY = thumbY + (thumbSize - thumbImgH) / 2;

  // Geometria SVG Painel 2: Comparação de tokens visuais
  const compSvgW = 380;
  const compSvgH = 312;
  const tokenRows = [
    {
      label: 'Fixo (1×1)',
      tokens: data.tokensFixedRaw,
      sub: `1 tile ${data.tileSize}² · perde ${formatPt((1 - 1 / Math.max(1, data.detailGainVsFixed)) * 100, 0)}% dos detalhes`,
      color: 'var(--chart-6, #475569)',
    },
    {
      label: 'AnyRes bruto',
      tokens: data.tokensAnyresRaw,
      sub: `${data.best.numTiles}+1 tiles · ${formatPt(data.paddingPct, 1)}% padding`,
      color: 'var(--chart-2, #b85000)',
    },
    {
      label: 'AnyRes + merge 2×2',
      tokens: data.tokensAnyresMerged,
      sub: `${data.totalTilesWithThumb} × ${data.tokensPerTileMerged} tokens (pixel unshuffle)`,
      color: 'var(--accent)',
    },
    {
      label: 'NaViT + merge 2×2',
      tokens: data.tokensNavitMerged,
      sub: `0% padding · grade nativa ${data.navitWidth}×${data.navitHeight} px`,
      color: 'var(--chart-3, #007556)',
    },
  ];
  const maxTokensBar = Math.max(100, ...tokenRows.map((r) => r.tokens));
  const isHighPadding = data.paddingPct > 25;

  return (
    <div
      className="atl-root"
      role="region"
      aria-label="Laboratório interativo de resolução dinâmica AnyRes, seleção de grade de recortes e comparação com NaViT"
    >
      <style>{`
        .atl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .atl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .atl-btn-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.35rem;
        }
        .atl-group-label {
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .atl-btn {
          min-height: 44px;
          padding: 0.35rem 0.65rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.77rem;
          font-weight: 600;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .atl-btn--mono {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
        }
        .atl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .atl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .atl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .atl-btn:focus-visible,
        .atl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .atl-controls {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.75rem 1rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .atl-tile-row {
          grid-column: 1 / -1;
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
        }
        .atl-slider-box { min-width: 0; }
        .atl-slider-top {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.3rem;
          margin-bottom: 0.25rem;
        }
        .atl-slider-label {
          font-size: 0.79rem;
          font-weight: 600;
          color: var(--ink);
        }
        .atl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 700;
          padding: 0.1rem 0.46rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          white-space: nowrap;
        }
        .atl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 28px;
          display: block;
        }
        .atl-banner {
          margin-top: 0.7rem;
          padding: 0.52rem 0.78rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.42;
          border-left: 3.5px solid var(--ok);
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ink);
        }
        .atl-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .atl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .atl-metric { padding: 0 0.7rem; min-width: 0; }
        .atl-metric:first-child { padding-left: 0; }
        .atl-metric:last-child { padding-right: 0; }
        .atl-metric + .atl-metric { border-left: 1px solid var(--line); }
        .atl-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .atl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .atl-metric-value--ok { color: var(--ok); }
        .atl-metric-value--warn { color: var(--warn); }
        .atl-metric-value--accent { color: var(--accent); }
        .atl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .atl-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .atl-panel {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.72rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .atl-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .atl-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .atl-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .atl-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .atl-note {
          margin: 0.1rem 0 0;
          font-size: 0.76rem;
          line-height: 1.45;
          color: var(--muted);
        }
        @media (max-width: 720px) {
          .atl-controls { grid-template-columns: 1fr; }
          .atl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .atl-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .atl-panels { grid-template-columns: 1fr; }
        }
      `}</style>

      <div className="atl-header">
        <div className="atl-btn-group" role="group" aria-label="Presets de imagem real">
          <span className="atl-group-label">Imagem:</span>
          {IMAGE_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="atl-btn"
              data-active={imgWidth === preset.width && imgHeight === preset.height}
              aria-label={`Selecionar preset ${preset.label}`}
              onClick={() => {
                setImgWidth(preset.width);
                setImgHeight(preset.height);
              }}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="atl-btn atl-btn--reset"
          aria-label="Resetar parâmetros do laboratório de resolução dinâmica AnyRes"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      <div className="atl-controls">
        <div className="atl-tile-row">
          <div className="atl-btn-group" role="group" aria-label="Tamanho do tile do codificador">
            <span className="atl-group-label">Tamanho do tile (S):</span>
            {TILE_SIZE_PRESETS.map((s) => (
              <button
                key={s}
                type="button"
                className="atl-btn atl-btn--mono"
                data-active={tileSize === s}
                aria-label={`Definir tamanho do tile igual a ${s} por ${s} pixels`}
                onClick={() => setTileSize(s)}
              >
                {s}×{s} px
              </button>
            ))}
          </div>
          <span className="atl-pill">
            Razão W/H = {formatPt(data.aspectRatio, 2)} · P = {PATCH_SIZE}
          </span>
        </div>

        <div className="atl-slider-box">
          <div className="atl-slider-top">
            <label className="atl-slider-label" htmlFor={`${uid}-w`}>
              Largura W (224–3840 px)
            </label>
            <span className="atl-pill">{data.imgWidth} px</span>
          </div>
          <input
            id={`${uid}-w`}
            className="atl-range"
            type="range"
            min={224}
            max={3840}
            step={16}
            value={data.imgWidth}
            aria-label="Largura da imagem de entrada em pixels"
            onChange={(e) => setImgWidth(Number(e.target.value))}
          />
        </div>

        <div className="atl-slider-box">
          <div className="atl-slider-top">
            <label className="atl-slider-label" htmlFor={`${uid}-h`}>
              Altura H (224–3840 px)
            </label>
            <span className="atl-pill">{data.imgHeight} px</span>
          </div>
          <input
            id={`${uid}-h`}
            className="atl-range"
            type="range"
            min={224}
            max={3840}
            step={16}
            value={data.imgHeight}
            aria-label="Altura da imagem de entrada em pixels"
            onChange={(e) => setImgHeight(Number(e.target.value))}
          />
        </div>

        <div className="atl-slider-box">
          <div className="atl-slider-top">
            <label className="atl-slider-label" htmlFor={`${uid}-k`}>
              Orçamento maxTiles (1–12)
            </label>
            <span className="atl-pill">
              {data.best.numTiles} / {data.maxTiles} recortes
            </span>
          </div>
          <input
            id={`${uid}-k`}
            className="atl-range"
            type="range"
            min={1}
            max={12}
            step={1}
            value={data.maxTiles}
            aria-label="Número máximo de tiles permitidos na grade AnyRes"
            onChange={(e) => setMaxTiles(Number(e.target.value))}
          />
        </div>
      </div>

      <div
        className={`atl-banner${isHighPadding ? ' atl-banner--warn' : ''}`}
        aria-live="polite"
      >
        {isHighPadding ? (
          <>
            <strong>Alto desperdício de padding ({formatPt(data.paddingPct, 1)}%):</strong> para a
            razão {formatPt(data.aspectRatio, 2)}:1 sob limite de {data.maxTiles} <em>tiles</em>, a
            melhor grade inteira ({data.best.gh}×{data.best.gw}) ainda deixa{' '}
            {formatPt(data.paddingPct, 1)}% de borda vazia. Note como o <em>NaViT</em> nativo
            elimina 100% do <em>padding</em> e economiza{' '}
            {formatIntPt(Math.max(0, data.tokensAnyresMerged - data.tokensNavitMerged))} tokens.
          </>
        ) : (
          <>
            <strong>Grade ótima selecionada ({data.best.gh}×{data.best.gw} + 1 global):</strong> o{' '}
            <em>AnyRes</em> entrega <strong>{formatPt(data.detailGainVsFixed, 2)}×</strong> mais
            pixels efetivos que o redimensionamento fixo ({data.tileSize}×{data.tileSize}), com{' '}
            {formatPt(data.usefulPct, 1)}% de área útil e apenas {formatPt(data.paddingPct, 1)}% de{' '}
            <em>padding</em>.
          </>
        )}
      </div>

      <div className="atl-metrics">
        <div className="atl-metric">
          <div className="atl-metric-label">Grade ótima (gₕ × g_w)</div>
          <div className="atl-metric-value atl-metric-value--accent">
            {data.best.gh} × {data.best.gw} + 1
          </div>
          <div className="atl-metric-sub">
            {data.best.gridW}×{data.best.gridH} px ({data.totalTilesWithThumb} tiles)
          </div>
        </div>

        <div className="atl-metric">
          <div className="atl-metric-label">Área útil vs. padding</div>
          <div
            className={`atl-metric-value ${isHighPadding ? 'atl-metric-value--warn' : 'atl-metric-value--ok'}`}
          >
            {formatPt(data.usefulPct, 1)}% / {formatPt(data.paddingPct, 1)}%
          </div>
          <div className="atl-metric-sub">
            Imagem: {Math.round(data.best.scaledW)}×{Math.round(data.best.scaledH)} px
          </div>
        </div>

        <div className="atl-metric">
          <div className="atl-metric-label">Ganho de detalhe vs. 1×1</div>
          <div className="atl-metric-value atl-metric-value--ok">
            {formatPt(data.detailGainVsFixed, 2)}×
          </div>
          <div className="atl-metric-sub">
            Pixels efetivos sobre {data.tileSize}×{data.tileSize}
          </div>
        </div>

        <div className="atl-metric">
          <div className="atl-metric-label">Tokens (merge 2×2)</div>
          <div className="atl-metric-value">
            {formatIntPt(data.tokensAnyresMerged)}
          </div>
          <div className="atl-metric-sub">
            NaViT nativo: {formatIntPt(data.tokensNavitMerged)}
          </div>
        </div>
      </div>

      <div className="atl-panels">
        {/* Painel 1: Visualização SVG da grade AnyRes + Thumbnail Global */}
        <div className="atl-panel">
          <div className="atl-panel-head">
            <span className="atl-panel-title">Recorte AnyRes + miniatura global</span>
            <span className="atl-panel-sub">
              {data.best.gh}×{data.best.gw} ({data.best.numTiles} locais) + 1 global
            </span>
          </div>

          <svg
            className="atl-svg"
            viewBox={`0 0 ${gridSvgW} ${gridSvgH}`}
            role="img"
            aria-label={`Grade ótima AnyRes de ${data.best.gh} linhas por ${data.best.gw} colunas com ${formatPt(data.usefulPct, 1)} por cento de área útil e ${formatPt(data.paddingPct, 1)} por cento de padding, acompanhada da miniatura global 1 por 1`}
          >
            <defs>
              <pattern
                id={`${uid}-pad-hatch`}
                width="7"
                height="7"
                patternUnits="userSpaceOnUse"
                patternTransform="rotate(45)"
              >
                <rect width="7" height="7" fill="var(--warn-soft, var(--surface))" />
                <line
                  x1="0"
                  y1="0"
                  x2="0"
                  y2="7"
                  stroke="var(--warn)"
                  strokeOpacity="0.45"
                  strokeWidth="1.8"
                />
              </pattern>
            </defs>

            {/* Cabeçalhos superiores bem separados */}
            <text
              x={18 + maxGridDrawW / 2}
              y={22}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Grade de recortes ({data.best.gh}×{data.best.gw})
            </text>
            <text
              x={thumbX + thumbSize / 2}
              y={22}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Global
            </text>

            {/* Fundo da grade inteira (área de padding hachurada) */}
            <rect
              x={gridOriginX}
              y={gridOriginY}
              width={drawGridW}
              height={drawGridH}
              rx="3"
              fill={`url(#${uid}-pad-hatch)`}
              stroke="var(--border-strong)"
              strokeWidth="1.2"
            />

            {/* Área útil real da imagem centralizada (letterbox) */}
            <rect
              x={drawImgX}
              y={drawImgY}
              width={drawImgW}
              height={drawImgH}
              fill="var(--chart-1, #006ba4)"
              fillOpacity="0.22"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="1.6"
            />

            {/* Linhas esquemáticas leves dentro da área útil (simulam texto/cena) */}
            {Array.from({ length: 4 }, (_, idx) => {
              const fracY = 0.22 + idx * 0.19;
              const ly = drawImgY + drawImgH * fracY;
              const lineLen = drawImgW * (idx === 0 ? 0.52 : idx === 3 ? 0.64 : 0.78);
              return (
                <line
                  key={`doc-${idx}`}
                  x1={drawImgX + drawImgW * 0.1}
                  y1={ly}
                  x2={drawImgX + drawImgW * 0.1 + lineLen}
                  y2={ly}
                  stroke="var(--chart-1, #006ba4)"
                  strokeOpacity="0.55"
                  strokeWidth={idx === 0 ? 2.6 : 1.6}
                  strokeLinecap="round"
                />
              );
            })}

            {/* Divisórias de tiles e etiquetas T1..Tk */}
            {Array.from({ length: data.best.gh }, (_, r) =>
              Array.from({ length: data.best.gw }, (__, c) => {
                const tx = gridOriginX + c * tileDrawW;
                const ty = gridOriginY + r * tileDrawH;
                const tileIdx = r * data.best.gw + c + 1;
                return (
                  <g key={`tile-${r}-${c}`}>
                    <rect
                      x={tx}
                      y={ty}
                      width={tileDrawW}
                      height={tileDrawH}
                      fill="none"
                      stroke="var(--ink)"
                      strokeOpacity="0.7"
                      strokeWidth="1.1"
                      strokeDasharray="4 2.5"
                    />
                    {tileDrawW >= 24 && tileDrawH >= 20 && (
                      <g>
                        <rect
                          x={tx + 3}
                          y={ty + 3}
                          width={tileIdx >= 10 ? 22 : 18}
                          height={13}
                          rx="3"
                          fill="var(--paper)"
                          fillOpacity="0.88"
                        />
                        <text
                          x={tx + (tileIdx >= 10 ? 14 : 12)}
                          y={ty + 12.5}
                          textAnchor="middle"
                          fontSize="8.8"
                          fontWeight="700"
                          fill="var(--ink)"
                          fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                        >
                          T{tileIdx}
                        </text>
                      </g>
                    )}
                  </g>
                );
              }),
            )}

            {/* Cota inferior da grade */}
            <text
              x={18 + maxGridDrawW / 2}
              y={gridSvgH - 18}
              textAnchor="middle"
              fontSize="9.8"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Tela: {data.best.gridW}×{data.best.gridH} px (útil {formatPt(data.usefulPct, 1)}%)
            </text>

            {/* Símbolo "+" entre grade e thumbnail */}
            <text
              x={258}
              y={thumbY + thumbSize / 2 + 6}
              textAnchor="middle"
              fontSize="18"
              fontWeight="700"
              fill="var(--accent)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              +
            </text>

            {/* Miniatura Global (Thumbnail 1x1) */}
            <rect
              x={thumbX}
              y={thumbY}
              width={thumbSize}
              height={thumbSize}
              rx="4"
              fill={`url(#${uid}-pad-hatch)`}
              stroke="var(--accent)"
              strokeWidth="1.6"
            />
            <rect
              x={thumbImgX}
              y={thumbImgY}
              width={thumbImgW}
              height={thumbImgH}
              fill="var(--accent)"
              fillOpacity="0.24"
              stroke="var(--accent)"
              strokeWidth="1.2"
            />
            <text
              x={thumbX + thumbSize / 2}
              y={thumbY - 10}
              textAnchor="middle"
              fontSize="9.5"
              fontWeight="700"
              fill="var(--accent)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              1×1 ({data.tileSize}²)
            </text>
            <text
              x={thumbX + thumbSize / 2}
              y={thumbY + thumbSize + 18}
              textAnchor="middle"
              fontSize="9.2"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Contexto global
            </text>
          </svg>

          <p className="atl-note">
            Região azul representa os pixels úteis da imagem redimensionada sem distorção; faixas
            hachuradas em laranja indicam <em>padding</em> desperdiçado para completar a grade de{' '}
            <em>tiles</em> {data.tileSize}×{data.tileSize}.
          </p>
        </div>

        {/* Painel 2: Comparação de orçamento de tokens visuais */}
        <div className="atl-panel">
          <div className="atl-panel-head">
            <span className="atl-panel-title">Comparação de tokens visuais (P = {PATCH_SIZE})</span>
            <span className="atl-panel-sub">Fixo vs. AnyRes vs. NaViT</span>
          </div>

          <svg
            className="atl-svg"
            viewBox={`0 0 ${compSvgW} ${compSvgH}`}
            role="img"
            aria-label={`Gráfico de barras comparando o total de tokens visuais entre redimensionamento fixo (${data.tokensFixedRaw}), AnyRes bruto (${data.tokensAnyresRaw}), AnyRes com merge 2 por 2 (${data.tokensAnyresMerged}) e NaViT nativo (${data.tokensNavitMerged})`}
          >
            <text
              x={16}
              y={24}
              fontSize="10.5"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Tokens enviados ao LLM (entrada {data.imgWidth}×{data.imgHeight} px)
            </text>

            {tokenRows.map((row, idx) => {
              const y = 44 + idx * 64;
              const barX = 16;
              const maxW = 278;
              const w = Math.max(8, (row.tokens / maxTokensBar) * maxW);
              return (
                <g key={row.label}>
                  <text
                    x={barX}
                    y={y + 11}
                    fontSize="10.5"
                    fontWeight="700"
                    fill="var(--ink)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {row.label}
                  </text>
                  <text
                    x={compSvgW - 16}
                    y={y + 11}
                    textAnchor="end"
                    fontSize="10.5"
                    fontWeight="700"
                    fill={row.color}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatIntPt(row.tokens)} tok
                  </text>

                  <rect
                    x={barX}
                    y={y + 18}
                    width={compSvgW - 32}
                    height={16}
                    rx="4"
                    fill="var(--surface)"
                    stroke="var(--line)"
                    strokeWidth="0.9"
                  />
                  <rect
                    x={barX}
                    y={y + 18}
                    width={Math.min(compSvgW - 32, (w / maxW) * (compSvgW - 32))}
                    height={16}
                    rx="4"
                    fill={row.color}
                  />

                  <text
                    x={barX}
                    y={y + 47}
                    fontSize="9.4"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {row.sub}
                  </text>
                </g>
              );
            })}
          </svg>

          <p className="atl-note">
            O <em>spatial merge</em> 2×2 (<em>pixel unshuffle</em>) reduz em ~4× o custo de tokens
            do <em>AnyRes</em> sem perder topologia 2D. O <em>NaViT</em> nativo vai além ao empacotar
            a proporção exata da imagem sem <em>padding</em> nem recorte global duplicado.
          </p>
        </div>
      </div>
    </div>
  );
}

export const anyresTilingLabWidget: WidgetDefinition<AnyresTilingProps> = {
  id: 'anyres-tiling-lab',
  bookSlug: 'vlms-multimodal',
  kind: 'interactive_lab',
  title: 'Resolução dinâmica AnyRes, grade ótima e comparação com NaViT',
  propsSchema: anyresTilingPropsSchema,
  defaultProps: ANYRES_TILING_DEFAULT_PROPS,
  Component: AnyresTilingLabComponent,
};

export default anyresTilingLabWidget;
