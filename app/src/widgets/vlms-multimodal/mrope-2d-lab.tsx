import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const mrope2dPropsSchema = z
  .object({
    rowA: z.number().int().min(0).max(5).default(1),
    colA: z.number().int().min(0).max(5).default(2),
    rowB: z.number().int().min(0).max(5).default(2),
    colB: z.number().int().min(0).max(5).default(2),
    mode: z.enum(['rope1d', 'rope2d']).default('rope1d'),
  })
  .strict();

export type Mrope2dProps = z.infer<typeof mrope2dPropsSchema>;

export const MROPE_2D_DEFAULT_PROPS: Mrope2dProps = {
  rowA: 1,
  colA: 2,
  rowB: 2,
  colB: 2,
  mode: 'rope1d',
};

export const GRID_SIDE = 6;
// Frequência angular fundamental: pi/6 rad (30°) por passo => salto de 1 linha (W=6) = 180° no RoPE 1D
export const BASE_OMEGA_RAD = Math.PI / 6;

interface MropePreset {
  id: string;
  label: string;
  rowA: number;
  colA: number;
  rowB: number;
  colB: number;
}

const PRESETS: ReadonlyArray<MropePreset> = [
  { id: 'below', label: 'Vizinho abaixo', rowA: 1, colA: 2, rowB: 2, colB: 2 },
  { id: 'right', label: 'Vizinho à direita', rowA: 1, colA: 2, rowB: 1, colB: 3 },
  { id: 'same-col', label: 'Mesma coluna distante', rowA: 0, colA: 2, rowB: 3, colB: 2 },
  { id: 'diag', label: 'Diagonal', rowA: 1, colA: 1, rowB: 2, colB: 2 },
];

export interface Mrope2dComputation {
  rowA: number;
  colA: number;
  rowB: number;
  colB: number;
  mode: 'rope1d' | 'rope2d';
  pA: number;
  pB: number;
  deltaH: number;
  deltaW: number;
  deltaP: number;
  euclidean2d: number;
  thetaHA: number;
  thetaHB: number;
  thetaWA: number;
  thetaWB: number;
  thetaPA: number;
  thetaPB: number;
  deltaThetaH: number;
  deltaThetaW: number;
  deltaThetaP: number;
  cosDeltaH: number;
  cosDeltaW: number;
  cosDeltaP: number;
  sim1d: number;
  sim2d: number;
  activeSim: number;
  isVerticalNeighborBreak: boolean;
}

function clampCoord(v: number): number {
  return Math.max(0, Math.min(GRID_SIDE - 1, Math.round(v)));
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatSignedInt(value: number): string {
  return value > 0 ? `+${value}` : `${value}`;
}

function radToDeg(rad: number): number {
  return (rad * 180) / Math.PI;
}

function formatDegPt(rad: number): string {
  const deg = radToDeg(rad);
  const rounded = Math.abs(deg) < 1e-9 ? 0 : Math.round(deg);
  return `${rounded > 0 ? `+${rounded}` : `${rounded}`}°`;
}

export function computeMrope2dMetrics(
  rowA: number,
  colA: number,
  rowB: number,
  colB: number,
  mode: 'rope1d' | 'rope2d',
): Mrope2dComputation {
  const hA = clampCoord(rowA);
  const wA = clampCoord(colA);
  const hB = clampCoord(rowB);
  const wB = clampCoord(colB);

  const pA = hA * GRID_SIDE + wA;
  const pB = hB * GRID_SIDE + wB;

  const deltaH = hB - hA;
  const deltaW = wB - wA;
  const deltaP = pB - pA;
  const euclidean2d = Math.hypot(deltaH, deltaW);

  const thetaHA = hA * BASE_OMEGA_RAD;
  const thetaHB = hB * BASE_OMEGA_RAD;
  const thetaWA = wA * BASE_OMEGA_RAD;
  const thetaWB = wB * BASE_OMEGA_RAD;
  const thetaPA = pA * BASE_OMEGA_RAD;
  const thetaPB = pB * BASE_OMEGA_RAD;

  const deltaThetaH = deltaH * BASE_OMEGA_RAD;
  const deltaThetaW = deltaW * BASE_OMEGA_RAD;
  const deltaThetaP = deltaP * BASE_OMEGA_RAD;

  const cosDeltaH = Math.cos(deltaThetaH);
  const cosDeltaW = Math.cos(deltaThetaW);
  const cosDeltaP = Math.cos(deltaThetaP);

  // Para q = k unitário igualmente dividido entre os subespaços de altura e largura:
  // RoPE 1D: <R(pA)q, R(pB)k> = cos((pB - pA) * omega)
  // 2D-RoPE: <R(hA,wA)q, R(hB,wB)k> = 0.5 * cos((hB - hA)*omega) + 0.5 * cos((wB - wA)*omega)
  const sim1d = cosDeltaP;
  const sim2d = 0.5 * (cosDeltaH + cosDeltaW);
  const activeSim = mode === 'rope1d' ? sim1d : sim2d;

  const isVerticalNeighborBreak =
    Math.abs(deltaH) === 1 && Math.abs(deltaW) <= 1 && Math.abs(deltaP) >= GRID_SIDE - 1;

  return {
    rowA: hA,
    colA: wA,
    rowB: hB,
    colB: wB,
    mode,
    pA,
    pB,
    deltaH,
    deltaW,
    deltaP,
    euclidean2d,
    thetaHA,
    thetaHB,
    thetaWA,
    thetaWB,
    thetaPA,
    thetaPB,
    deltaThetaH,
    deltaThetaW,
    deltaThetaP,
    cosDeltaH,
    cosDeltaW,
    cosDeltaP,
    sim1d,
    sim2d,
    activeSim,
    isVerticalNeighborBreak,
  };
}

interface PhaseClockProps {
  cx: number;
  cy: number;
  radius: number;
  title: string;
  angleA: number;
  angleB: number;
  deltaAngle: number;
  cosVal: number;
  subtitle: string;
}

function PhaseClock({
  cx,
  cy,
  radius,
  title,
  angleA,
  angleB,
  deltaAngle,
  cosVal,
  subtitle,
}: PhaseClockProps) {
  // Orientação trigonométrica padrão (ângulo 0 à direita, cresce no sentido anti-horário)
  const xA = cx + radius * Math.cos(angleA);
  const yA = cy - radius * Math.sin(angleA);
  const xB = cx + radius * Math.cos(angleB);
  const yB = cy - radius * Math.sin(angleB);

  // Arco visual do deslocamento relativo (limitado visualmente a +-355° com selo de voltas)
  const arcR = radius * 0.56;
  const clampedDelta =
    Math.abs(deltaAngle) >= Math.PI * 2 - 0.02
      ? Math.sign(deltaAngle) * (Math.PI * 2 - 0.05)
      : deltaAngle;
  const endAngle = angleA + clampedDelta;
  const ax1 = cx + arcR * Math.cos(angleA);
  const ay1 = cy - arcR * Math.sin(angleA);
  const ax2 = cx + arcR * Math.cos(endAngle);
  const ay2 = cy - arcR * Math.sin(endAngle);
  const largeArc = Math.abs(clampedDelta) > Math.PI ? 1 : 0;
  const sweepFlag = clampedDelta >= 0 ? 0 : 1;
  const showArc = Math.abs(deltaAngle) > 1e-6;

  return (
    <g>
      <text
        x={cx}
        y={cy - radius - 22}
        textAnchor="middle"
        fontSize="11"
        fontWeight="700"
        fill="var(--ink)"
        fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
      >
        {title}
      </text>
      <text
        x={cx}
        y={cy - radius - 9}
        textAnchor="middle"
        fontSize="9.5"
        fontWeight="600"
        fill="var(--muted)"
        fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
      >
        {subtitle}
      </text>

      {/* Círculo unitário */}
      <circle
        cx={cx}
        cy={cy}
        r={radius}
        fill="var(--surface)"
        stroke="var(--border-strong)"
        strokeWidth="1.2"
      />
      {/* Eixos ortogonais */}
      <line
        x1={cx - radius - 4}
        y1={cy}
        x2={cx + radius + 4}
        y2={cy}
        stroke="var(--line)"
        strokeWidth="1"
        strokeDasharray="3 3"
      />
      <line
        x1={cx}
        y1={cy - radius - 4}
        x2={cx}
        y2={cy + radius + 4}
        stroke="var(--line)"
        strokeWidth="1"
        strokeDasharray="3 3"
      />

      {/* Marcas de 30° (pi/6) */}
      {Array.from({ length: 12 }).map((_, i) => {
        const a = (i * Math.PI) / 6;
        const r1 = radius - 3;
        const r2 = radius + 2;
        return (
          <line
            key={`tick-${i}`}
            x1={cx + r1 * Math.cos(a)}
            y1={cy - r1 * Math.sin(a)}
            x2={cx + r2 * Math.cos(a)}
            y2={cy - r2 * Math.sin(a)}
            stroke="var(--border-strong)"
            strokeWidth={i % 3 === 0 ? 1.3 : 0.7}
            strokeOpacity={i % 3 === 0 ? 0.85 : 0.45}
          />
        );
      })}

      {/* Setor de diferença de fase */}
      {showArc && (
        <path
          d={`M ${cx} ${cy} L ${ax1.toFixed(2)} ${ay1.toFixed(2)} A ${arcR} ${arcR} 0 ${largeArc} ${sweepFlag} ${ax2.toFixed(2)} ${ay2.toFixed(2)} Z`}
          fill="var(--accent)"
          fillOpacity="0.16"
        />
      )}
      {showArc && (
        <path
          d={`M ${ax1.toFixed(2)} ${ay1.toFixed(2)} A ${arcR} ${arcR} 0 ${largeArc} ${sweepFlag} ${ax2.toFixed(2)} ${ay2.toFixed(2)}`}
          fill="none"
          stroke="var(--accent)"
          strokeWidth="2"
        />
      )}

      {/* Vetor A */}
      <line
        x1={cx}
        y1={cy}
        x2={xA}
        y2={yA}
        stroke="var(--chart-1, #006ba4)"
        strokeWidth="2.4"
        strokeLinecap="round"
      />
      <circle
        cx={xA}
        cy={yA}
        r="5"
        fill="var(--chart-1, #006ba4)"
        stroke="var(--paper)"
        strokeWidth="1.5"
      />

      {/* Vetor B */}
      <line
        x1={cx}
        y1={cy}
        x2={xB}
        y2={yB}
        stroke="var(--chart-2, #b85000)"
        strokeWidth="2.4"
        strokeLinecap="round"
        strokeDasharray={Math.abs(deltaAngle) < 1e-6 ? '4 2' : undefined}
      />
      <circle
        cx={xB}
        cy={yB}
        r="5"
        fill="var(--chart-2, #b85000)"
        stroke="var(--paper)"
        strokeWidth="1.5"
      />

      {/* Centro */}
      <circle cx={cx} cy={cy} r="2.8" fill="var(--ink)" />

      {/* Leitura inferior */}
      <text
        x={cx}
        y={cy + radius + 17}
        textAnchor="middle"
        fontSize="10.2"
        fontWeight="700"
        fill="var(--ink)"
        fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
      >
        Δθ = {formatDegPt(deltaAngle)}
      </text>
      <text
        x={cx}
        y={cy + radius + 31}
        textAnchor="middle"
        fontSize="10"
        fontWeight="600"
        fill={cosVal >= 0.5 ? 'var(--ok)' : cosVal < 0 ? 'var(--warn)' : 'var(--muted)'}
        fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
      >
        cos(Δθ) = {formatPt(cosVal, 2)}
      </text>
    </g>
  );
}

function Mrope2dLabComponent(props: Mrope2dProps) {
  const uid = useId();
  const [rowA, setRowA] = useState<number>(props.rowA);
  const [colA, setColA] = useState<number>(props.colA);
  const [rowB, setRowB] = useState<number>(props.rowB);
  const [colB, setColB] = useState<number>(props.colB);
  const [mode, setMode] = useState<'rope1d' | 'rope2d'>(props.mode);
  const [activeTarget, setActiveTarget] = useState<'A' | 'B'>('B');

  useEffect(() => {
    setRowA(props.rowA);
    setColA(props.colA);
    setRowB(props.rowB);
    setColB(props.colB);
    setMode(props.mode);
  }, [props.rowA, props.colA, props.rowB, props.colB, props.mode]);

  const data = useMemo(
    () => computeMrope2dMetrics(rowA, colA, rowB, colB, mode),
    [rowA, colA, rowB, colB, mode],
  );

  const handleReset = () => {
    setRowA(props.rowA);
    setColA(props.colA);
    setRowB(props.rowB);
    setColB(props.colB);
    setMode(props.mode);
    setActiveTarget('B');
  };

  const handleCellClick = (r: number, c: number) => {
    if (activeTarget === 'A') {
      setRowA(r);
      setColA(c);
    } else {
      setRowB(r);
      setColB(c);
    }
  };

  const pMin = Math.min(data.pA, data.pB);
  const pMax = Math.max(data.pA, data.pB);

  // Coordenadas na sobreposição SVG sobre a grade 6x6 (viewBox 0..600)
  const cellCenter = (idx: number) => idx * 100 + 50;
  const axSvg = cellCenter(data.colA);
  const aySvg = cellCenter(data.rowA);
  const bxSvg = cellCenter(data.colB);
  const bySvg = cellCenter(data.rowB);

  // Polilinha de caminho raster entre pA e pB
  const rasterPoints = useMemo(() => {
    const pts: string[] = [];
    const step = data.pB >= data.pA ? 1 : -1;
    let cur = data.pA;
    for (let i = 0; i <= Math.abs(data.deltaP); i += 1) {
      const r = Math.floor(cur / GRID_SIDE);
      const c = cur % GRID_SIDE;
      pts.push(`${cellCenter(c)},${cellCenter(r)}`);
      cur += step;
    }
    return pts.join(' ');
  }, [data.pA, data.pB, data.deltaP]);

  // Barra comparativa de similaridade [-1, +1] no Painel 2
  const simBarLeft = 104;
  const simBarW = 200;
  const simZeroX = simBarLeft + simBarW / 2;
  const simToX = (s: number) => simBarLeft + ((s + 1) / 2) * simBarW;

  const isPresetActive = (p: MropePreset) =>
    data.rowA === p.rowA && data.colA === p.colA && data.rowB === p.rowB && data.colB === p.colB;

  const bannerWarn = data.mode === 'rope1d' && data.sim1d < 0 && data.euclidean2d <= 1.5;

  return (
    <div
      className="mrp-root"
      role="region"
      aria-label="Laboratório interativo de codificação posicional RoPE 1D versus 2D-RoPE em grade de patches 6 por 6"
    >
      <style>{`
        .mrp-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .mrp-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .mrp-btn-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.38rem;
        }
        .mrp-group-label {
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .mrp-btn {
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
        .mrp-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .mrp-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .mrp-btn--a[data-active="true"] {
          background: var(--chart-1, #006ba4);
          color: var(--paper);
          border-color: var(--chart-1, #006ba4);
        }
        .mrp-btn--b[data-active="true"] {
          background: var(--chart-2, #b85000);
          color: var(--paper);
          border-color: var(--chart-2, #b85000);
        }
        .mrp-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .mrp-btn:focus-visible,
        .mrp-select:focus-visible,
        .mrp-cell:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .mrp-controls {
          display: flex;
          flex-direction: column;
          gap: 0.65rem;
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
        }
        .mrp-coord-row {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.55rem 0.9rem;
        }
        .mrp-coord-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.45rem;
        }
        .mrp-select-wrap {
          display: inline-flex;
          align-items: center;
          gap: 0.3rem;
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--ink);
        }
        .mrp-select {
          min-height: 44px;
          min-width: 52px;
          padding: 0.25rem 0.45rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: var(--surface);
          color: var(--ink);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.82rem;
          font-weight: 700;
          cursor: pointer;
        }
        .mrp-banner {
          margin-top: 0.7rem;
          padding: 0.54rem 0.78rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.44;
          border-left: 3.5px solid var(--ok);
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ink);
        }
        .mrp-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .mrp-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .mrp-metric {
          padding: 0 0.65rem;
          min-width: 0;
        }
        .mrp-metric:first-child { padding-left: 0; }
        .mrp-metric:last-child { padding-right: 0; }
        .mrp-metric + .mrp-metric { border-left: 1px solid var(--line); }
        .mrp-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .mrp-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .mrp-metric-value--ok { color: var(--ok); }
        .mrp-metric-value--warn { color: var(--warn); }
        .mrp-metric-value--accent { color: var(--accent); }
        .mrp-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .mrp-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .mrp-panel {
          display: flex;
          flex-direction: column;
          gap: 0.5rem;
          padding: 0.72rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .mrp-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .mrp-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .mrp-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .mrp-grid-stage {
          position: relative;
          width: 100%;
          max-width: 344px;
          margin: 0 auto;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 6px;
          box-sizing: border-box;
        }
        .mrp-grid-inner {
          position: relative;
          width: 100%;
        }
        .mrp-grid {
          display: grid;
          grid-template-columns: repeat(6, minmax(0, 1fr));
          gap: 4px;
          width: 100%;
        }
        .mrp-cell {
          position: relative;
          min-height: 44px;
          aspect-ratio: 1 / 1;
          padding: 2px;
          border-radius: 6px;
          border: 1px solid var(--line);
          background: var(--surface);
          color: var(--ink);
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: center;
          gap: 1px;
          cursor: pointer;
          transition: background-color 120ms ease, border-color 120ms ease, transform 100ms ease;
        }
        .mrp-cell:hover {
          border-color: var(--accent);
          background: var(--accent-soft);
        }
        .mrp-cell--raster {
          background: var(--warn-soft, var(--accent-soft));
          border-color: var(--warn);
          border-style: dashed;
        }
        .mrp-cell--a {
          background: var(--chart-1, #006ba4);
          color: var(--paper);
          border-color: var(--chart-1, #006ba4);
          border-style: solid;
        }
        .mrp-cell--b {
          background: var(--chart-2, #b85000);
          color: var(--paper);
          border-color: var(--chart-2, #b85000);
          border-style: solid;
        }
        .mrp-cell--both {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
          border-style: solid;
        }
        .mrp-cell-p {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          font-weight: 700;
          line-height: 1.05;
        }
        .mrp-cell-hw {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.62rem;
          opacity: 0.84;
          line-height: 1;
        }
        .mrp-cell-tag {
          position: absolute;
          top: 2px;
          right: 3px;
          font-family: var(--font-sans, 'DM Sans', sans-serif);
          font-size: 0.62rem;
          font-weight: 800;
          line-height: 1;
        }
        .mrp-overlay {
          position: absolute;
          inset: 0;
          width: 100%;
          height: 100%;
          pointer-events: none;
        }
        .mrp-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .mrp-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.9rem;
          font-size: 0.74rem;
          color: var(--muted);
          align-items: center;
        }
        .mrp-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.3rem;
        }
        .mrp-dot {
          width: 10px;
          height: 10px;
          border-radius: 999px;
          display: inline-block;
        }
        .mrp-note {
          margin: 0.1rem 0 0;
          font-size: 0.76rem;
          line-height: 1.45;
          color: var(--muted);
        }
        @media (max-width: 720px) {
          .mrp-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .mrp-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .mrp-panels {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      {/* Cabeçalho: Alternador de modo + Reset */}
      <div className="mrp-header">
        <div className="mrp-btn-group" role="group" aria-label="Modo de codificação posicional">
          <span className="mrp-group-label">Esquema posicional:</span>
          <button
            type="button"
            className="mrp-btn"
            data-active={data.mode === 'rope1d'}
            aria-pressed={data.mode === 'rope1d'}
            onClick={() => setMode('rope1d')}
          >
            RoPE 1D (linearizado)
          </button>
          <button
            type="button"
            className="mrp-btn"
            data-active={data.mode === 'rope2d'}
            aria-pressed={data.mode === 'rope2d'}
            onClick={() => setMode('rope2d')}
          >
            2D-RoPE (altura + largura)
          </button>
        </div>

        <button
          type="button"
          className="mrp-btn mrp-btn--reset"
          aria-label="Resetar parâmetros do laboratório de 2D-RoPE"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      {/* Presets e seletores acessíveis de A e B */}
      <div className="mrp-controls">
        <div className="mrp-btn-group" role="group" aria-label="Cenários educativos rápidos">
          <span className="mrp-group-label">Cenários rápidos:</span>
          {PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="mrp-btn"
              data-active={isPresetActive(preset)}
              onClick={() => {
                setRowA(preset.rowA);
                setColA(preset.colA);
                setRowB(preset.rowB);
                setColB(preset.colB);
              }}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <div className="mrp-coord-row">
          <div className="mrp-btn-group" role="group" aria-label="Escolher qual patch o clique na grade define">
            <span className="mrp-group-label">Clique na grade define:</span>
            <button
              type="button"
              className="mrp-btn mrp-btn--a"
              data-active={activeTarget === 'A'}
              aria-pressed={activeTarget === 'A'}
              onClick={() => setActiveTarget('A')}
            >
              Patch A ({data.rowA}, {data.colA})
            </button>
            <button
              type="button"
              className="mrp-btn mrp-btn--b"
              data-active={activeTarget === 'B'}
              aria-pressed={activeTarget === 'B'}
              onClick={() => setActiveTarget('B')}
            >
              Patch B ({data.rowB}, {data.colB})
            </button>
          </div>

          <div className="mrp-coord-group" role="group" aria-label="Coordenadas numéricas dos patches A e B">
            <span className="mrp-select-wrap">
              <label htmlFor={`${uid}-ha`}>h_A</label>
              <select
                id={`${uid}-ha`}
                className="mrp-select"
                value={data.rowA}
                aria-label="Linha h do patch A"
                onChange={(e) => setRowA(Number(e.target.value))}
              >
                {[0, 1, 2, 3, 4, 5].map((n) => (
                  <option key={n} value={n}>{n}</option>
                ))}
              </select>
            </span>
            <span className="mrp-select-wrap">
              <label htmlFor={`${uid}-wa`}>w_A</label>
              <select
                id={`${uid}-wa`}
                className="mrp-select"
                value={data.colA}
                aria-label="Coluna w do patch A"
                onChange={(e) => setColA(Number(e.target.value))}
              >
                {[0, 1, 2, 3, 4, 5].map((n) => (
                  <option key={n} value={n}>{n}</option>
                ))}
              </select>
            </span>
            <span className="mrp-select-wrap">
              <label htmlFor={`${uid}-hb`}>h_B</label>
              <select
                id={`${uid}-hb`}
                className="mrp-select"
                value={data.rowB}
                aria-label="Linha h do patch B"
                onChange={(e) => setRowB(Number(e.target.value))}
              >
                {[0, 1, 2, 3, 4, 5].map((n) => (
                  <option key={n} value={n}>{n}</option>
                ))}
              </select>
            </span>
            <span className="mrp-select-wrap">
              <label htmlFor={`${uid}-wb`}>w_B</label>
              <select
                id={`${uid}-wb`}
                className="mrp-select"
                value={data.colB}
                aria-label="Coluna w do patch B"
                onChange={(e) => setColB(Number(e.target.value))}
              >
                {[0, 1, 2, 3, 4, 5].map((n) => (
                  <option key={n} value={n}>{n}</option>
                ))}
              </select>
            </span>
          </div>
        </div>
      </div>

      {/* Diagnóstico pedagógico dinâmico */}
      <div
        className={`mrp-banner${bannerWarn ? ' mrp-banner--warn' : ''}`}
        aria-live="polite"
      >
        {data.pA === data.pB ? (
          <>
            <strong>Mesmo patch selecionado (Δh = 0, Δw = 0, Δp = 0):</strong> ambos os esquemas
            produzem rotação nula e produto interno unitário (1,00). Clique em outro{' '}
            <em>patch</em> — por exemplo, o vizinho logo abaixo — para contrastar o salto de{' '}
            <em>raster</em>.
          </>
        ) : data.mode === 'rope1d' ? (
          data.isVerticalNeighborBreak ? (
            <>
              <strong>Quebra de localidade vertical no RoPE 1D:</strong> embora B esteja a apenas{' '}
              <strong>{formatPt(data.euclidean2d, 2)} passo(s)</strong> de A na imagem, a
              linearização <em>raster</em> impõe um salto de{' '}
              <strong>Δp = {formatSignedInt(data.deltaP)} posições</strong> (W = 6), girando a
              fase em <strong>{formatDegPt(data.deltaThetaP)}</strong> e derrubando cos(Δθₚ) para{' '}
              <strong>{formatPt(data.sim1d, 2)}</strong> (contra{' '}
              <strong>{formatPt(data.sim2d, 2)}</strong> no 2D-RoPE).
            </>
          ) : (
            <>
              <strong>RoPE 1D ativo (p = 6h + w):</strong> o deslocamento 2D (Δh ={' '}
              {formatSignedInt(data.deltaH)}, Δw = {formatSignedInt(data.deltaW)}) é achatado em
              um único salto escalar Δp = {formatSignedInt(data.deltaP)}, com rotação{' '}
              {formatDegPt(data.deltaThetaP)} e produto interno{' '}
              <strong>{formatPt(data.sim1d, 2)}</strong>. Alterne para <strong>2D-RoPE</strong>{' '}
              para observar a fatoração independente dos eixos.
            </>
          )
        ) : (
          <>
            <strong>Invariância relativa 2D no 2D-RoPE:</strong> o subespaço vertical gira
            exclusivamente por Δθₕ = {formatDegPt(data.deltaThetaH)} (Δh ={' '}
            {formatSignedInt(data.deltaH)}) e o horizontal por Δθ_w ={' '}
            {formatDegPt(data.deltaThetaW)} (Δw = {formatSignedInt(data.deltaW)}). O salto de{' '}
            <em>raster</em> Δp = {formatSignedInt(data.deltaP)} deixa de distorcer a vizinhança
            vertical, resultando em produto interno <strong>{formatPt(data.sim2d, 2)}</strong>{' '}
            (contra {formatPt(data.sim1d, 2)} no RoPE 1D).
          </>
        )}
      </div>

      {/* Métricas ao vivo */}
      <div className="mrp-metrics">
        <div className="mrp-metric">
          <div className="mrp-metric-label">Deslocamento 2D (Δh, Δw)</div>
          <div className="mrp-metric-value mrp-metric-value--accent">
            ({formatSignedInt(data.deltaH)}, {formatSignedInt(data.deltaW)})
          </div>
          <div className="mrp-metric-sub">
            Distância euclidiana: {formatPt(data.euclidean2d, 2)}
          </div>
        </div>

        <div className="mrp-metric">
          <div className="mrp-metric-label">Salto raster (Δp = 6Δh + Δw)</div>
          <div
            className={`mrp-metric-value ${Math.abs(data.deltaP) >= GRID_SIDE && data.mode === 'rope1d' ? 'mrp-metric-value--warn' : ''}`}
          >
            {formatSignedInt(data.deltaP)}
          </div>
          <div className="mrp-metric-sub">
            p_A = {data.pA} → p_B = {data.pB}
          </div>
        </div>

        <div className="mrp-metric">
          <div className="mrp-metric-label">
            Produto interno ({data.mode === 'rope1d' ? 'RoPE 1D' : '2D-RoPE'})
          </div>
          <div
            className={`mrp-metric-value ${data.activeSim >= 0.5 ? 'mrp-metric-value--ok' : data.activeSim < 0 ? 'mrp-metric-value--warn' : 'mrp-metric-value--accent'}`}
          >
            {formatPt(data.activeSim, 2)}
          </div>
          <div className="mrp-metric-sub">
            {data.mode === 'rope1d'
              ? `2D-RoPE daria ${formatPt(data.sim2d, 2)}`
              : `RoPE 1D daria ${formatPt(data.sim1d, 2)}`}
          </div>
        </div>

        <div className="mrp-metric">
          <div className="mrp-metric-label">Rotação relativa (ω = 30°/passo)</div>
          <div className="mrp-metric-value">
            {data.mode === 'rope1d'
              ? formatDegPt(data.deltaThetaP)
              : `${formatDegPt(data.deltaThetaH)} / ${formatDegPt(data.deltaThetaW)}`}
          </div>
          <div className="mrp-metric-sub">
            {data.mode === 'rope1d' ? 'Ângulo único Δθₚ' : 'Eixos independentes (Δθₕ / Δθ_w)'}
          </div>
        </div>
      </div>

      {/* Painéis visuais */}
      <div className="mrp-panels">
        {/* Painel 1: Grade 6x6 clicável com caminho raster / 2D */}
        <div className="mrp-panel">
          <div className="mrp-panel-head">
            <span className="mrp-panel-title">Grade 6×6 de patches (p = 6h + w)</span>
            <span className="mrp-panel-sub">
              {data.mode === 'rope1d' ? 'Varredura raster 1D' : 'Eixos fatorados (h, w)'}
            </span>
          </div>

          <div className="mrp-grid-stage">
            <div className="mrp-grid-inner">
              <div
                className="mrp-grid"
                role="grid"
                aria-label="Grade interativa 6 por 6 de patches visuais"
              >
                {Array.from({ length: GRID_SIDE * GRID_SIDE }).map((_, p) => {
                  const r = Math.floor(p / GRID_SIDE);
                  const c = p % GRID_SIDE;
                  const isA = r === data.rowA && c === data.colA;
                  const isB = r === data.rowB && c === data.colB;
                  const isOnRaster =
                    data.mode === 'rope1d' && !isA && !isB && p > pMin && p < pMax;

                  let cls = 'mrp-cell';
                  if (isA && isB) cls += ' mrp-cell--both';
                  else if (isA) cls += ' mrp-cell--a';
                  else if (isB) cls += ' mrp-cell--b';
                  else if (isOnRaster) cls += ' mrp-cell--raster';

                  return (
                    <button
                      key={`cell-${r}-${c}`}
                      type="button"
                      className={cls}
                      aria-label={`Patch linha ${r}, coluna ${c}, índice linearizado ${p}${isA ? ', selecionado como Patch A' : ''}${isB ? ', selecionado como Patch B' : ''}`}
                      onClick={() => handleCellClick(r, c)}
                    >
                      {(isA || isB) && (
                        <span className="mrp-cell-tag">
                          {isA && isB ? 'A=B' : isA ? 'A' : 'B'}
                        </span>
                      )}
                      <span className="mrp-cell-p">{p}</span>
                      <span className="mrp-cell-hw">
                        {r},{c}
                      </span>
                    </button>
                  );
                })}
              </div>

              {/* Camada vetorial de trajetória sobre a grade */}
              {data.pA !== data.pB && (
                <svg
                  className="mrp-overlay"
                  viewBox="0 0 600 600"
                  aria-hidden="true"
                >
                  {data.mode === 'rope1d' ? (
                    <polyline
                      points={rasterPoints}
                      fill="none"
                      stroke="var(--warn)"
                      strokeWidth="5"
                      strokeOpacity="0.65"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeDasharray="10 8"
                    />
                  ) : (
                    <g>
                      {/* Passo vertical Δh */}
                      {data.deltaH !== 0 && (
                        <line
                          x1={axSvg}
                          y1={aySvg}
                          x2={axSvg}
                          y2={bySvg}
                          stroke="var(--ok)"
                          strokeWidth="6"
                          strokeOpacity="0.82"
                          strokeLinecap="round"
                        />
                      )}
                      {/* Passo horizontal Δw */}
                      {data.deltaW !== 0 && (
                        <line
                          x1={axSvg}
                          y1={bySvg}
                          x2={bxSvg}
                          y2={bySvg}
                          stroke="var(--accent)"
                          strokeWidth="6"
                          strokeOpacity="0.82"
                          strokeLinecap="round"
                        />
                      )}
                    </g>
                  )}
                </svg>
              )}
            </div>
          </div>

          <div className="mrp-legend">
            <span className="mrp-legend-item">
              <span className="mrp-dot" style={{ background: 'var(--chart-1, #006ba4)' }} />
              Patch A ({data.rowA}, {data.colA})
            </span>
            <span className="mrp-legend-item">
              <span className="mrp-dot" style={{ background: 'var(--chart-2, #b85000)' }} />
              Patch B ({data.rowB}, {data.colB})
            </span>
            <span className="mrp-legend-item">
              <span
                className="mrp-dot"
                style={{
                  background: data.mode === 'rope1d' ? 'var(--warn)' : 'var(--ok)',
                }}
              />
              {data.mode === 'rope1d' ? 'Salto raster Δp' : 'Passos independentes (Δh, Δw)'}
            </span>
          </div>

          <p className="mrp-note">
            Cada célula exibe o índice linearizado <strong>p = 6h + w</strong> no topo e a
            coordenada <strong>(h, w)</strong> abaixo. No RoPE 1D, células tracejadas destacam os{' '}
            <em>patches</em> percorridos na varredura de linha até alcançar B.
          </p>
        </div>

        {/* Painel 2: Relógios de fase complexos + barra comparativa de similaridade */}
        <div className="mrp-panel">
          <div className="mrp-panel-head">
            <span className="mrp-panel-title">
              {data.mode === 'rope1d'
                ? 'Plano de fase único (RoPE 1D)'
                : 'Planos de fase fatorados (2D-RoPE)'}
            </span>
            <span className="mrp-panel-sub">q = k unitários, ω = π/6</span>
          </div>

          <svg
            className="mrp-svg"
            viewBox="0 0 360 326"
            role="img"
            aria-label={
              data.mode === 'rope1d'
                ? `Relógio de fase único do RoPE 1D mostrando rotação relativa de ${formatDegPt(data.deltaThetaP)} e cosseno ${formatPt(data.sim1d, 2)}, comparado a ${formatPt(data.sim2d, 2)} no 2D-RoPE`
                : `Dois relógios de fase do 2D-RoPE: plano altura com deslocamento ${formatDegPt(data.deltaThetaH)} e plano largura com ${formatDegPt(data.deltaThetaW)}, resultando em similaridade ${formatPt(data.sim2d, 2)} contra ${formatPt(data.sim1d, 2)} no RoPE 1D`
            }
          >
            {data.mode === 'rope1d' ? (
              <PhaseClock
                cx={180}
                cy={118}
                radius={66}
                title="Subespaço linearizado p = 6h + w"
                subtitle={`p_A = ${data.pA}, p_B = ${data.pB} (Δp = ${formatSignedInt(data.deltaP)})`}
                angleA={data.thetaPA}
                angleB={data.thetaPB}
                deltaAngle={data.deltaThetaP}
                cosVal={data.cosDeltaP}
              />
            ) : (
              <g>
                <PhaseClock
                  cx={94}
                  cy={118}
                  radius={56}
                  title="Plano Altura (h)"
                  subtitle={`h_A=${data.rowA} → h_B=${data.rowB}`}
                  angleA={data.thetaHA}
                  angleB={data.thetaHB}
                  deltaAngle={data.deltaThetaH}
                  cosVal={data.cosDeltaH}
                />
                <PhaseClock
                  cx={266}
                  cy={118}
                  radius={56}
                  title="Plano Largura (w)"
                  subtitle={`w_A=${data.colA} → w_B=${data.colB}`}
                  angleA={data.thetaWA}
                  angleB={data.thetaWB}
                  deltaAngle={data.deltaThetaW}
                  cosVal={data.cosDeltaW}
                />
              </g>
            )}

            {/* Divisor antes da barra comparativa */}
            <line x1={18} y1={226} x2={342} y2={226} stroke="var(--line)" strokeWidth="1" />

            <text
              x={18}
              y={244}
              fontSize="10.2"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Produto interno normalizado ⟨R(A)q, R(B)k⟩ em [−1, +1]
            </text>

            {/* Eixo vertical do zero */}
            <line
              x1={simZeroX}
              y1={254}
              x2={simZeroX}
              y2={304}
              stroke="var(--border-strong)"
              strokeWidth="1"
              strokeDasharray="3 2"
            />
            <text
              x={simBarLeft}
              y={317}
              textAnchor="middle"
              fontSize="9"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              −1,0
            </text>
            <text
              x={simZeroX}
              y={317}
              textAnchor="middle"
              fontSize="9"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              0,0
            </text>
            <text
              x={simBarLeft + simBarW}
              y={317}
              textAnchor="middle"
              fontSize="9"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              +1,0
            </text>

            {[
              {
                label: 'RoPE 1D',
                val: data.sim1d,
                active: data.mode === 'rope1d',
                y: 258,
              },
              {
                label: '2D-RoPE',
                val: data.sim2d,
                active: data.mode === 'rope2d',
                y: 284,
              },
            ].map((row) => {
              const xVal = simToX(row.val);
              const barX = Math.min(simZeroX, xVal);
              const barW = Math.max(2, Math.abs(xVal - simZeroX));
              const barColor =
                row.val < 0 ? 'var(--warn)' : row.active ? 'var(--accent)' : 'var(--chart-3, #007556)';
              return (
                <g key={row.label}>
                  <text
                    x={96}
                    y={row.y + 12}
                    textAnchor="end"
                    fontSize="10.2"
                    fontWeight={row.active ? '700' : '600'}
                    fill={row.active ? 'var(--accent)' : 'var(--ink)'}
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {row.label}
                  </text>
                  <rect
                    x={simBarLeft}
                    y={row.y + 1}
                    width={simBarW}
                    height={14}
                    rx="3.5"
                    fill="var(--surface)"
                    stroke="var(--line)"
                    strokeWidth="0.9"
                  />
                  <rect
                    x={barX}
                    y={row.y + 1}
                    width={barW}
                    height={14}
                    rx="3"
                    fill={barColor}
                    fillOpacity={row.active ? 0.92 : 0.52}
                  />
                  <text
                    x={348}
                    y={row.y + 12}
                    textAnchor="end"
                    fontSize="10"
                    fontWeight="700"
                    fill={row.val < 0 ? 'var(--warn)' : 'var(--ink)'}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(row.val, 2)}
                  </text>
                </g>
              );
            })}
          </svg>

          <p className="mrp-note">
            No 2D-RoPE, metade das dimensões gira com a linha <em>h</em> e metade com a coluna{' '}
            <em>w</em>: o produto interno iguala ½[cos(Δθₕ) + cos(Δθ_w)], atribuindo a mesma
            similaridade (0,93) ao vizinho à direita e ao vizinho logo abaixo.
          </p>
        </div>
      </div>
    </div>
  );
}

export const mrope2dLabWidget: WidgetDefinition<Mrope2dProps> = {
  id: 'mrope-2d-lab',
  bookSlug: 'vlms-multimodal',
  kind: 'interactive_lab',
  title: 'RoPE 1D vs. 2D-RoPE em grade de patches 6×6',
  propsSchema: mrope2dPropsSchema,
  defaultProps: MROPE_2D_DEFAULT_PROPS,
  Component: Mrope2dLabComponent,
};

export default mrope2dLabWidget;
