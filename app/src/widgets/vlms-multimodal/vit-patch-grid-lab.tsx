import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const vitPatchGridPropsSchema = z
  .object({
    imageSize: z.number().int().min(112).max(896).default(384),
    patchSize: z.number().int().min(8).max(32).default(14),
    numRegisters: z.number().int().min(0).max(8).default(4),
  })
  .strict();

export type VitPatchGridProps = z.infer<typeof vitPatchGridPropsSchema>;

export const VIT_PATCH_GRID_DEFAULT_PROPS: VitPatchGridProps = {
  imageSize: 384,
  patchSize: 14,
  numRegisters: 4,
};

const RESOLUTION_PRESETS = [224, 336, 384, 512, 768, 896] as const;
const PATCH_PRESETS = [8, 14, 16, 32] as const;

// Parâmetros do codificador visual no perfil-vlm-7b (SPEC.md §2)
const VIT_LAYERS = 27;
const VIT_DIM = 1152;
const MAX_DISPLAY_GRID = 24;

// Posições normalizadas de 4 patches de fundo que viram attention sinks sem registers
const ARTIFACT_ANCHORS: ReadonlyArray<{ u: number; v: number }> = [
  { u: 0.13, v: 0.14 },
  { u: 0.86, v: 0.17 },
  { u: 0.15, v: 0.84 },
  { u: 0.85, v: 0.81 },
];

export interface VitPatchCell {
  row: number;
  col: number;
  isObject: boolean;
  isArtifact: boolean;
  normRatio: number; // razão vs. mediana (1,0 = normal; >4,0 = outlier)
  attentionWeight: number; // peso normalizado [0, 1] para mapa de calor
}

export interface PatchScalingPoint {
  patchSize: number;
  gridSide: number;
  numPatches: number;
  totalTokens: number;
  attnQuadGflops: number;
}

export interface VitPatchComputation {
  imageSize: number;
  patchSize: number;
  numRegisters: number;
  gridSide: number;
  remainderPx: number;
  numPatches: number;
  totalTokens: number;
  registerOverheadPct: number;
  attnQuadGflops: number; // 4 * L_v * T^2 * d_v
  attnProjGflops: number; // 8 * L_v * T * d_v^2
  attnTotalGflops: number;
  ratioVsBase384: number;
  artifactAbsorption: number; // [0, 1]
  peakBgNormRatio: number;
  objectAttentionPct: number;
  artifactAttentionPct: number;
  registerAttentionPct: number;
  registerNorms: number[];
  displaySide: number;
  cells: VitPatchCell[];
  scalingComparison: PatchScalingPoint[];
  hasArtifacts: boolean;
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

function formatFlopsPt(gflops: number): string {
  if (gflops >= 1000) {
    return `${formatPt(gflops / 1000, 2)} TFLOPs`;
  }
  if (gflops >= 100) {
    return `${formatPt(gflops, 0)} GFLOPs`;
  }
  if (gflops >= 10) {
    return `${formatPt(gflops, 1)} GFLOPs`;
  }
  return `${formatPt(gflops, 2)} GFLOPs`;
}

function isInsideCentralObject(u: number, v: number): boolean {
  // Cena geométrica: corpo circular central + base arquitetônica suave
  const dx = (u - 0.5) / 0.21;
  const dy = (v - 0.48) / 0.23;
  const inCircle = dx * dx + dy * dy <= 1.0;
  const inPedestal = u >= 0.34 && u <= 0.66 && v >= 0.64 && v <= 0.78;
  return inCircle || inPedestal;
}

export function computeVitPatchMetrics(
  imageSize: number,
  patchSize: number,
  numRegisters: number,
): VitPatchComputation {
  const safeH = Math.max(112, Math.min(896, Math.round(imageSize)));
  const safeP = Math.max(8, Math.min(32, Math.round(patchSize)));
  const safeR = Math.max(0, Math.min(8, Math.round(numRegisters)));

  const gridSide = Math.max(1, Math.floor(safeH / safeP));
  const remainderPx = safeH - gridSide * safeP;
  const numPatches = gridSide * gridSide;
  const totalTokens = numPatches + 1 + safeR;
  const registerOverheadPct = (safeR / (numPatches + 1)) * 100;

  // FLOPs de autoatenção em L_v=27 camadas com d_v=1152 (perfil-vlm-7b)
  const attnQuadGflops = (4 * VIT_LAYERS * totalTokens * totalTokens * VIT_DIM) / 1e9;
  const attnProjGflops = (8 * VIT_LAYERS * totalTokens * VIT_DIM * VIT_DIM) / 1e9;
  const attnTotalGflops = attnQuadGflops + attnProjGflops;

  const baseTokens = 27 * 27 + 1; // 384/14 sem registers
  const baseQuadGflops = (4 * VIT_LAYERS * baseTokens * baseTokens * VIT_DIM) / 1e9;
  const ratioVsBase384 = attnQuadGflops / baseQuadGflops;

  // Absorção exponencial dos artefatos de fundo conforme R cresce (Darcet et al., 2024)
  const artifactAbsorption = safeR === 0 ? 0 : 1 - Math.exp(-0.85 * safeR);
  const residualArtifact = 1 - artifactAbsorption;
  const peakBgNormRatio = 1.08 + 5.72 * residualArtifact; // 6,80x em R=0 -> 1,27x em R=4 -> 1,09x em R=8

  // Repartição global de atenção do token [CLS]
  const artifactAttentionPct = 42.0 * residualArtifact;
  const registerAttentionPct = 36.0 * artifactAbsorption;
  const objectAttentionPct = 100 - artifactAttentionPct - registerAttentionPct;

  // Norma relativa de cada register token (absorvem o excesso global)
  const registerNorms: number[] = [];
  for (let r = 0; r < safeR; r += 1) {
    const share = (0.78 + 0.22 * Math.cos((r + 0.5) * 0.9)) * (0.55 + 0.45 * artifactAbsorption);
    registerNorms.push(Math.min(1, Math.max(0.25, share)));
  }

  // Grade visual para o mapa de calor SVG (limitada a 24x24 para nitidez)
  const displaySide = Math.min(gridSide, MAX_DISPLAY_GRID);
  const artifactCoords = ARTIFACT_ANCHORS.map((a) => ({
    row: Math.min(displaySide - 1, Math.max(0, Math.floor(a.v * displaySide))),
    col: Math.min(displaySide - 1, Math.max(0, Math.floor(a.u * displaySide))),
  }));

  const cells: VitPatchCell[] = [];
  for (let row = 0; row < displaySide; row += 1) {
    const v = (row + 0.5) / displaySide;
    for (let col = 0; col < displaySide; col += 1) {
      const u = (col + 0.5) / displaySide;
      const isObj = isInsideCentralObject(u, v);
      const artIdx = artifactCoords.findIndex((c) => c.row === row && c.col === col);
      const isArt = artIdx >= 0;

      // Intensidade semântica no objeto central (borda + centro)
      const distCenter = Math.hypot((u - 0.5) / 0.25, (v - 0.52) / 0.28);
      const objSignal = isObj ? 0.58 + 0.34 * Math.max(0, 1 - distCenter * 0.6) : 0.08;

      let normRatio = isObj ? 1.15 + 0.45 * (1 - Math.min(1, distCenter)) : 0.95;
      let attnW = objSignal * (0.62 + 0.38 * artifactAbsorption);

      if (isArt && residualArtifact > 0.06) {
        const localScale = 0.88 + 0.04 * artIdx;
        normRatio = 1.05 + (peakBgNormRatio - 1.05) * localScale;
        attnW = 0.12 + 0.88 * residualArtifact * localScale;
      }

      cells.push({
        row,
        col,
        isObject: isObj,
        isArtifact: isArt && residualArtifact > 0.15,
        normRatio,
        attentionWeight: Math.min(1, Math.max(0.04, attnW)),
      });
    }
  }

  const scalingComparison: PatchScalingPoint[] = PATCH_PRESETS.map((p) => {
    const gs = Math.max(1, Math.floor(safeH / p));
    const nv = gs * gs;
    const t = nv + 1 + safeR;
    const gf = (4 * VIT_LAYERS * t * t * VIT_DIM) / 1e9;
    return {
      patchSize: p,
      gridSide: gs,
      numPatches: nv,
      totalTokens: t,
      attnQuadGflops: gf,
    };
  });

  return {
    imageSize: safeH,
    patchSize: safeP,
    numRegisters: safeR,
    gridSide,
    remainderPx,
    numPatches,
    totalTokens,
    registerOverheadPct,
    attnQuadGflops,
    attnProjGflops,
    attnTotalGflops,
    ratioVsBase384,
    artifactAbsorption,
    peakBgNormRatio,
    objectAttentionPct,
    artifactAttentionPct,
    registerAttentionPct,
    registerNorms,
    displaySide,
    cells,
    scalingComparison,
    hasArtifacts: safeR < 2,
  };
}

function VitPatchGridLabComponent(props: VitPatchGridProps) {
  const uid = useId();
  const [imageSize, setImageSize] = useState<number>(props.imageSize);
  const [patchSize, setPatchSize] = useState<number>(props.patchSize);
  const [numRegisters, setNumRegisters] = useState<number>(props.numRegisters);

  useEffect(() => {
    setImageSize(props.imageSize);
    setPatchSize(props.patchSize);
    setNumRegisters(props.numRegisters);
  }, [props.imageSize, props.patchSize, props.numRegisters]);

  const data = useMemo(
    () => computeVitPatchMetrics(imageSize, patchSize, numRegisters),
    [imageSize, patchSize, numRegisters],
  );

  const handleReset = () => {
    setImageSize(props.imageSize);
    setPatchSize(props.patchSize);
    setNumRegisters(props.numRegisters);
  };

  // Geometria SVG Painel 1 (Grade 2D + tira de [CLS] e registers)
  const gridSvgW = 360;
  const gridSvgH = 340;
  const boxX = 56;
  const boxY = 26;
  const boxSize = 248;
  const cellPx = boxSize / data.displaySide;

  // Geometria SVG Painel 2 (Barras log de FLOPs por P + repartição de atenção)
  const chartSvgW = 360;
  const chartSvgH = 340;
  const maxLogFlops = Math.log10(
    Math.max(10, ...data.scalingComparison.map((s) => s.attnQuadGflops)),
  );
  const minLogFlops = Math.min(
    0,
    Math.log10(Math.max(0.1, ...data.scalingComparison.map((s) => s.attnQuadGflops))),
  );
  const logSpan = Math.max(1.5, maxLogFlops - minLogFlops + 0.4);

  return (
    <div
      className="vpg-root"
      role="region"
      aria-label="Laboratório interativo de grade de patches, custo quadrático e register tokens no Vision Transformer"
    >
      <style>{`
        .vpg-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .vpg-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .vpg-btn-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.35rem;
        }
        .vpg-group-label {
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .vpg-btn {
          min-height: 44px;
          padding: 0.35rem 0.68rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.79rem;
          font-weight: 600;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .vpg-btn--sans {
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-weight: 500;
        }
        .vpg-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .vpg-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .vpg-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .vpg-btn:focus-visible,
        .vpg-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .vpg-controls {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.75rem 1.15rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .vpg-control-full {
          grid-column: 1 / -1;
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
        }
        .vpg-slider-box {
          min-width: 0;
        }
        .vpg-slider-top {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.35rem;
          margin-bottom: 0.25rem;
        }
        .vpg-slider-label {
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--ink);
        }
        .vpg-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.75rem;
          font-weight: 700;
          padding: 0.1rem 0.46rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          white-space: nowrap;
        }
        .vpg-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 28px;
          display: block;
        }
        .vpg-banner {
          margin-top: 0.7rem;
          padding: 0.52rem 0.78rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.42;
          border-left: 3.5px solid var(--ok);
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ink);
        }
        .vpg-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .vpg-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .vpg-metric {
          padding: 0 0.7rem;
          min-width: 0;
        }
        .vpg-metric:first-child {
          padding-left: 0;
        }
        .vpg-metric:last-child {
          padding-right: 0;
        }
        .vpg-metric + .vpg-metric {
          border-left: 1px solid var(--line);
        }
        .vpg-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .vpg-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .vpg-metric-value--ok { color: var(--ok); }
        .vpg-metric-value--warn { color: var(--warn); }
        .vpg-metric-value--accent { color: var(--accent); }
        .vpg-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .vpg-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .vpg-panel {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.72rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .vpg-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .vpg-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .vpg-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .vpg-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .vpg-note {
          margin: 0.1rem 0 0;
          font-size: 0.76rem;
          line-height: 1.45;
          color: var(--muted);
        }
        @media (max-width: 720px) {
          .vpg-controls {
            grid-template-columns: 1fr;
          }
          .vpg-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .vpg-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .vpg-panels {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      <div className="vpg-header">
        <div className="vpg-btn-group" role="group" aria-label="Resoluções rápidas de imagem">
          <span className="vpg-group-label">Resolução H×W:</span>
          {RESOLUTION_PRESETS.map((res) => (
            <button
              key={res}
              type="button"
              className="vpg-btn"
              data-active={imageSize === res}
              aria-label={`Definir resolução da imagem para ${res} por ${res} pixels`}
              onClick={() => setImageSize(res)}
            >
              {res}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="vpg-btn vpg-btn--sans vpg-btn--reset"
          aria-label="Resetar parâmetros do laboratório de grade de patches do ViT"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      <div className="vpg-controls">
        <div className="vpg-control-full">
          <div className="vpg-btn-group" role="group" aria-label="Tamanho do patch P">
            <span className="vpg-group-label">Tamanho do patch P:</span>
            {PATCH_PRESETS.map((p) => (
              <button
                key={p}
                type="button"
                className="vpg-btn"
                data-active={patchSize === p}
                aria-label={`Definir tamanho do patch P igual a ${p} por ${p} pixels`}
                onClick={() => setPatchSize(p)}
              >
                {p}×{p}
              </button>
            ))}
          </div>
          <span className="vpg-pill">
            Grade {data.gridSide}×{data.gridSide} ({formatIntPt(data.numPatches)} patches)
          </span>
        </div>

        <div className="vpg-slider-box">
          <div className="vpg-slider-top">
            <label className="vpg-slider-label" htmlFor={`${uid}-res`}>
              Resolução H = W (112–896 px)
            </label>
            <span className="vpg-pill">{data.imageSize}×{data.imageSize} px</span>
          </div>
          <input
            id={`${uid}-res`}
            className="vpg-range"
            type="range"
            min={112}
            max={896}
            step={16}
            value={data.imageSize}
            aria-label="Resolução H igual a W da imagem de entrada em pixels"
            onChange={(e) => setImageSize(Number(e.target.value))}
          />
        </div>

        <div className="vpg-slider-box">
          <div className="vpg-slider-top">
            <label className="vpg-slider-label" htmlFor={`${uid}-reg`}>
              Register tokens (R ∈ [0, 8])
            </label>
            <span className="vpg-pill">
              R = {data.numRegisters} (+{formatPt(data.registerOverheadPct, 2)}%)
            </span>
          </div>
          <input
            id={`${uid}-reg`}
            className="vpg-range"
            type="range"
            min={0}
            max={8}
            step={1}
            value={data.numRegisters}
            aria-label="Número de register tokens adicionais na sequência do ViT"
            onChange={(e) => setNumRegisters(Number(e.target.value))}
          />
        </div>
      </div>

      <div
        className={`vpg-banner${data.hasArtifacts ? ' vpg-banner--warn' : ''}`}
        aria-live="polite"
      >
        {data.numRegisters === 0 ? (
          <>
            <strong>Artefatos de norma detectados no fundo (R = 0):</strong> sem{' '}
            <em>register tokens</em>, o ViT recicla <em>patches</em> redundantes do fundo como
            armazém de estatísticas globais, gerando picos de norma de{' '}
            <strong>{formatPt(data.peakBgNormRatio, 1)}×</strong> a mediana e desviando{' '}
            {formatPt(data.artifactAttentionPct, 0)}% da atenção para fora do objeto central.
          </>
        ) : data.numRegisters < 4 ? (
          <>
            <strong>Absorção parcial (R = {data.numRegisters}):</strong> os{' '}
            <em>register tokens</em> já absorvem {formatPt(data.artifactAbsorption * 100, 0)}% dos{' '}
            <em>outliers</em> de fundo (pico reduzido para {formatPt(data.peakBgNormRatio, 1)}×).
            Experimente aumentar para R = 4 para estabilizar totalmente o mapa de atenção.
          </>
        ) : (
          <>
            <strong>Mapa espacial limpo (R = {data.numRegisters}):</strong> os{' '}
            <em>register tokens</em> funcionam como quadro de rascunho global por apenas +
            {formatPt(data.registerOverheadPct, 2)}% de tokens extras, eliminando artefatos de
            fundo (pico em {formatPt(data.peakBgNormRatio, 2)}×) e concentrando a atenção espacial
            no objeto central.
          </>
        )}
      </div>

      <div className="vpg-metrics">
        <div className="vpg-metric">
          <div className="vpg-metric-label">Patches espaciais (Nᵥ)</div>
          <div className="vpg-metric-value vpg-metric-value--accent">
            {formatIntPt(data.numPatches)}
          </div>
          <div className="vpg-metric-sub">
            {data.gridSide}×{data.gridSide}
            {data.remainderPx > 0 ? ` (sobra ${data.remainderPx} px)` : ' (divisão exata)'}
          </div>
        </div>

        <div className="vpg-metric">
          <div className="vpg-metric-label">Sequência total (T)</div>
          <div className="vpg-metric-value">{formatIntPt(data.totalTokens)}</div>
          <div className="vpg-metric-sub">
            {formatIntPt(data.numPatches)} + 1 [CLS] + {data.numRegisters} reg
          </div>
        </div>

        <div className="vpg-metric">
          <div className="vpg-metric-label">FLOPs atenção O(T²dᵥ)</div>
          <div
            className={`vpg-metric-value ${data.attnQuadGflops > 500 ? 'vpg-metric-value--warn' : 'vpg-metric-value--accent'}`}
          >
            {formatFlopsPt(data.attnQuadGflops)}
          </div>
          <div className="vpg-metric-sub">
            {formatPt(data.ratioVsBase384, 2)}× vs. 384/14 (Lᵥ=27)
          </div>
        </div>

        <div className="vpg-metric">
          <div className="vpg-metric-label">Pico de norma no fundo</div>
          <div
            className={`vpg-metric-value ${data.peakBgNormRatio > 2.2 ? 'vpg-metric-value--warn' : 'vpg-metric-value--ok'}`}
          >
            {formatPt(data.peakBgNormRatio, 2)}×
          </div>
          <div className="vpg-metric-sub">
            {data.peakBgNormRatio > 2.2 ? 'Outliers ativos no fundo' : 'Absorvidos nos registers'}
          </div>
        </div>
      </div>

      <div className="vpg-panels">
        {/* Painel 1: Grade 2D SVG sobre cena geométrica + mapa de calor + registers */}
        <div className="vpg-panel">
          <div className="vpg-panel-head">
            <span className="vpg-panel-title">Grade de patches e mapa de atenção</span>
            <span className="vpg-panel-sub">
              {data.gridSide > MAX_DISPLAY_GRID
                ? `Real ${data.gridSide}×${data.gridSide} (amostra ${data.displaySide}×${data.displaySide})`
                : `Grade exata ${data.gridSide}×${data.gridSide}`}
            </span>
          </div>

          <svg
            className="vpg-svg"
            viewBox={`0 0 ${gridSvgW} ${gridSvgH}`}
            role="img"
            aria-label={`Grade de patches ${data.gridSide} por ${data.gridSide} com ${data.numRegisters} register tokens; pico de norma no fundo em ${formatPt(data.peakBgNormRatio, 2)} vezes a mediana`}
          >
            {/* Título superior curto dentro da área de margem */}
            <text
              x={boxX + boxSize / 2}
              y={17}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="700"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Mapa espacial ({data.imageSize}×{data.imageSize} px, P = {data.patchSize})
            </text>

            {/* Fundo do canvas da imagem */}
            <rect
              x={boxX}
              y={boxY}
              width={boxSize}
              height={boxSize}
              rx="4"
              fill="var(--surface)"
              stroke="var(--border-strong)"
              strokeWidth="1.2"
            />

            {/* Células do mapa de calor */}
            {data.cells.map((cell) => {
              const cx = boxX + cell.col * cellPx;
              const cy = boxY + cell.row * cellPx;
              const fillColor = cell.isArtifact
                ? 'var(--warn)'
                : cell.isObject
                  ? 'var(--chart-1, #006ba4)'
                  : 'var(--accent)';
              const fillOpacity = cell.isArtifact
                ? Math.min(0.92, 0.25 + cell.attentionWeight * 0.7)
                : cell.isObject
                  ? Math.min(0.84, 0.14 + cell.attentionWeight * 0.72)
                  : 0.04 + cell.attentionWeight * 0.14;
              return (
                <g key={`cell-${cell.row}-${cell.col}`}>
                  <rect
                    x={cx}
                    y={cy}
                    width={cellPx}
                    height={cellPx}
                    fill={fillColor}
                    fillOpacity={fillOpacity}
                    stroke="var(--line)"
                    strokeWidth={data.displaySide > 16 ? 0.45 : 0.75}
                  />
                  {cell.isArtifact && (
                    <rect
                      x={cx + 1.5}
                      y={cy + 1.5}
                      width={Math.max(2, cellPx - 3)}
                      height={Math.max(2, cellPx - 3)}
                      fill="none"
                      stroke="var(--warn)"
                      strokeWidth="1.5"
                      strokeDasharray="3 2"
                    />
                  )}
                </g>
              );
            })}

            {/* Silhueta geométrica de referência do objeto central */}
            <ellipse
              cx={boxX + boxSize * 0.5}
              cy={boxY + boxSize * 0.48}
              rx={boxSize * 0.21}
              ry={boxSize * 0.23}
              fill="none"
              stroke="var(--ink)"
              strokeOpacity="0.6"
              strokeWidth="1.4"
              strokeDasharray="4 3"
            />
            <rect
              x={boxX + boxSize * 0.34}
              y={boxY + boxSize * 0.64}
              width={boxSize * 0.32}
              height={boxSize * 0.14}
              rx="2"
              fill="none"
              stroke="var(--ink)"
              strokeOpacity="0.55"
              strokeWidth="1.2"
              strokeDasharray="4 3"
            />

            {/* Etiqueta curta do objeto */}
            <text
              x={boxX + boxSize * 0.5}
              y={boxY + boxSize * 0.5}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Objeto
            </text>

            {/* Tira de tokens especiais: [CLS] + R register tokens */}
            <text
              x={boxX}
              y={boxY + boxSize + 19}
              fontSize="10"
              fontWeight="700"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Tokens não espaciais:
            </text>

            {/* Token [CLS] */}
            <g>
              <rect
                x={boxX}
                y={boxY + boxSize + 25}
                width={40}
                height={26}
                rx="4"
                fill="var(--accent-soft)"
                stroke="var(--accent)"
                strokeWidth="1.2"
              />
              <text
                x={boxX + 20}
                y={boxY + boxSize + 41}
                textAnchor="middle"
                fontSize="9.5"
                fontWeight="700"
                fill="var(--accent)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                CLS
              </text>
            </g>

            {/* Register tokens R1..R8 */}
            {data.numRegisters === 0 ? (
              <text
                x={boxX + 50}
                y={boxY + boxSize + 42}
                fontSize="10"
                fontWeight="600"
                fill="var(--warn)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Nenhum register (artefatos no fundo)
              </text>
            ) : (
              data.registerNorms.map((norm, idx) => {
                const rx = boxX + 48 + idx * 25;
                const ry = boxY + boxSize + 25;
                return (
                  <g key={`reg-${idx}`}>
                    <rect
                      x={rx}
                      y={ry}
                      width={22}
                      height={26}
                      rx="4"
                      fill="var(--chart-3, #007556)"
                      fillOpacity={0.22 + norm * 0.65}
                      stroke="var(--chart-3, #007556)"
                      strokeWidth="1.2"
                    />
                    <text
                      x={rx + 11}
                      y={ry + 16}
                      textAnchor="middle"
                      fontSize="9.5"
                      fontWeight="700"
                      fill="var(--ink)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      R{idx + 1}
                    </text>
                  </g>
                );
              })
            )}
          </svg>

          <p className="vpg-note">
            Células em azul destacam atenção semântica no objeto central; bordas tracejadas em
            laranja sinalizam <em>patches</em> de fundo com norma anômala (<em>outliers</em>) quando
            R &lt; 2. Os quadrados verdes (R1–R{Math.max(1, data.numRegisters)}) mostram a absorção
            global pelos <em>register tokens</em>.
          </p>
        </div>

        {/* Painel 2: Escalonamento quadrático por tamanho de patch + repartição da atenção */}
        <div className="vpg-panel">
          <div className="vpg-panel-head">
            <span className="vpg-panel-title">Custo O(T²dᵥ) por patch e destino da atenção</span>
            <span className="vpg-panel-sub">perfil-vlm-7b (Lᵥ=27, dᵥ=1152)</span>
          </div>

          <svg
            className="vpg-svg"
            viewBox={`0 0 ${chartSvgW} ${chartSvgH}`}
            role="img"
            aria-label={`Comparação em escala logarítmica dos FLOPs de autoatenção para patches 8, 14, 16 e 32 em resolução ${data.imageSize} pixels, e repartição da atenção entre objeto, fundo e registers`}
          >
            {/* Seção 1: Comparação quadrática entre tamanhos de patch */}
            <text
              x={16}
              y={22}
              fontSize="10.5"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              ① FLOPs de autoatenção em H = {data.imageSize} px (escala log₁₀)
            </text>

            {data.scalingComparison.map((pt, idx) => {
              const rowY = 38 + idx * 36;
              const barLeft = 72;
              const barMaxW = 186;
              const logVal = Math.log10(Math.max(0.1, pt.attnQuadGflops));
              const frac = Math.min(1, Math.max(0.06, (logVal - minLogFlops + 0.2) / logSpan));
              const w = frac * barMaxW;
              const isSelected = pt.patchSize === data.patchSize;

              return (
                <g key={`sc-${pt.patchSize}`}>
                  <text
                    x={64}
                    y={rowY + 13}
                    textAnchor="end"
                    fontSize="10.5"
                    fontWeight={isSelected ? '700' : '600'}
                    fill={isSelected ? 'var(--accent)' : 'var(--ink)'}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    P = {pt.patchSize}
                  </text>
                  <rect
                    x={barLeft}
                    y={rowY + 1}
                    width={barMaxW}
                    height={16}
                    rx="4"
                    fill="var(--surface)"
                    stroke="var(--line)"
                    strokeWidth="0.9"
                  />
                  <rect
                    x={barLeft}
                    y={rowY + 1}
                    width={w}
                    height={16}
                    rx="4"
                    fill={isSelected ? 'var(--accent)' : 'var(--chart-1, #006ba4)'}
                    fillOpacity={isSelected ? 0.92 : 0.45}
                  />
                  <text
                    x={barLeft + barMaxW + 8}
                    y={rowY + 13}
                    textAnchor="start"
                    fontSize="9.8"
                    fontWeight={isSelected ? '700' : '600'}
                    fill={isSelected ? 'var(--accent)' : 'var(--muted)'}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatFlopsPt(pt.attnQuadGflops)}
                  </text>
                  <text
                    x={barLeft}
                    y={rowY + 28}
                    fontSize="9.2"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    Nᵥ = {formatIntPt(pt.numPatches)} ({pt.gridSide}×{pt.gridSide})
                  </text>
                </g>
              );
            })}

            {/* Divisor horizontal */}
            <line
              x1={16}
              y1={194}
              x2={chartSvgW - 16}
              y2={194}
              stroke="var(--line)"
              strokeWidth="1"
            />

            {/* Seção 2: Destino da massa de atenção global do [CLS] */}
            <text
              x={16}
              y={216}
              fontSize="10.5"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              ② Distribuição da atenção do [CLS] (R = {data.numRegisters})
            </text>

            {[
              {
                label: 'Objeto central',
                pct: data.objectAttentionPct,
                color: 'var(--chart-1, #006ba4)',
              },
              {
                label: 'Outliers fundo',
                pct: data.artifactAttentionPct,
                color: 'var(--warn)',
              },
              {
                label: 'Registers (R)',
                pct: data.registerAttentionPct,
                color: 'var(--chart-3, #007556)',
              },
            ].map((item, idx) => {
              const y = 232 + idx * 32;
              const barX = 112;
              const barW = 182;
              const fillW = Math.max(0, (item.pct / 100) * barW);
              return (
                <g key={item.label}>
                  <text
                    x={104}
                    y={y + 13}
                    textAnchor="end"
                    fontSize="10.2"
                    fontWeight="600"
                    fill="var(--ink)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {item.label}
                  </text>
                  <rect
                    x={barX}
                    y={y + 2}
                    width={barW}
                    height={14}
                    rx="3.5"
                    fill="var(--surface)"
                    stroke="var(--line)"
                    strokeWidth="0.8"
                  />
                  {fillW > 0.5 && (
                    <rect
                      x={barX}
                      y={y + 2}
                      width={fillW}
                      height={14}
                      rx="3.5"
                      fill={item.color}
                    />
                  )}
                  <text
                    x={chartSvgW - 14}
                    y={y + 13}
                    textAnchor="end"
                    fontSize="10.2"
                    fontWeight="700"
                    fill="var(--ink)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(item.pct, 1)}%
                  </text>
                </g>
              );
            })}
          </svg>

          <p className="vpg-note">
            Reduzir P pela metade quadruplica Nᵥ e multiplica por 16× o termo quadrático de
            autoatenção 4LᵥT²dᵥ. Já adicionar R = 4 <em>registers</em> altera T em menos de 1%
            enquanto remove quase integralmente os picos espúrios de fundo.
          </p>
        </div>
      </div>
    </div>
  );
}

export const vitPatchGridLabWidget: WidgetDefinition<VitPatchGridProps> = {
  id: 'vit-patch-grid-lab',
  bookSlug: 'vlms-multimodal',
  kind: 'interactive_lab',
  title: 'Grade de patches, custo quadrático e register tokens no ViT',
  propsSchema: vitPatchGridPropsSchema,
  defaultProps: VIT_PATCH_GRID_DEFAULT_PROPS,
  Component: VitPatchGridLabComponent,
};

export default vitPatchGridLabWidget;
