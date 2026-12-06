import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const brazilTfpPeriodSchema = z.enum([
  '1950_1980',
  '1981_2002',
  '2003_2024',
  '2025_2050',
]);
export type BrazilTfpPeriod = z.infer<typeof brazilTfpPeriodSchema>;

export const brazilProductivityTfpPropsSchema = z
  .object({
    periodPreset: brazilTfpPeriodSchema.default('2003_2024'),
    capitalGrowthPct: z.number().min(0).max(10).default(2.4),
    laborGrowthPct: z.number().min(-1).max(4).default(1.2),
    tfpGrowthPct: z.number().min(-1.5).max(3.5).default(0.2),
  })
  .strict();

export type BrazilProductivityTfpProps = z.infer<typeof brazilProductivityTfpPropsSchema>;

export const BRAZIL_PRODUCTIVITY_TFP_DEFAULT_PROPS: BrazilProductivityTfpProps = {
  periodPreset: '2003_2024',
  capitalGrowthPct: 2.4,
  laborGrowthPct: 1.2,
  tfpGrowthPct: 0.2,
};

export interface ProductivityPreset {
  id: BrazilTfpPeriod;
  label: string;
  params: BrazilProductivityTfpProps;
}

export const BRAZIL_PRODUCTIVITY_PRESETS: readonly ProductivityPreset[] = [
  {
    id: '1950_1980',
    label: 'Desenvolvimentismo (1950–1980)',
    params: {
      periodPreset: '1950_1980',
      capitalGrowthPct: 7.5,
      laborGrowthPct: 3.0,
      tfpGrowthPct: 2.2,
    },
  },
  {
    id: '1981_2002',
    label: 'Crise e Transição (1981–2002)',
    params: {
      periodPreset: '1981_2002',
      capitalGrowthPct: 2.5,
      laborGrowthPct: 2.3,
      tfpGrowthPct: -0.4,
    },
  },
  {
    id: '2003_2024',
    label: 'Século XXI (2003–2024)',
    params: {
      periodPreset: '2003_2024',
      capitalGrowthPct: 2.4,
      laborGrowthPct: 1.2,
      tfpGrowthPct: 0.2,
    },
  },
  {
    id: '2025_2050',
    label: 'Horizonte 2025–2050 (Bônus Encerrado)',
    params: {
      periodPreset: '2025_2050',
      capitalGrowthPct: 2.2,
      laborGrowthPct: -0.2,
      tfpGrowthPct: 0.3,
    },
  },
] as const;

export interface TrajectoryPoint {
  year: number;
  activeIndex: number;
  tfpBoostIndex: number;
  baseInertialIndex: number;
}

export interface BrazilProductivityResult {
  alpha: number;
  capitalContribPp: number;
  laborContribPp: number;
  tfpContribPp: number;
  gdpGrowthPct: number;
  perCapitaGrowthPct: number;
  tfpShareOfGrowthPct: number | null;
  doublingYears: number | null;
  index2050Active: number;
  index2050TfpBoost: number;
  index2050BaseInertial: number;
  tfpBoostGainPct: number;
  trajectory: TrajectoryPoint[];
  regimeTag: string;
  diagnosis: string;
}

const ALPHA = 0.4;
const ONE_MINUS_ALPHA = 0.6;
// Crescimento populacional médio anual projetado pelo IBGE (2025–2050): ~0,12% a.a.
const POP_GROWTH_2025_2050_PCT = 0.12;
// Referência inercial 2025–2050: g_K = 2,2%, g_L = -0,2%, g_A = 0,2% => g_Y = 0,96% a.a.
const BASE_INERTIAL_GY_PCT = 0.2 + ALPHA * 2.2 + ONE_MINUS_ALPHA * -0.2;
const TFP_REFORM_BOOST_PP = 1.0;

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function formatPt(value: number, digits = 1): string {
  return value.toFixed(digits).replace('.', ',');
}

function formatSignedPt(value: number, digits = 2): string {
  const threshold = Math.pow(10, -(digits + 1));
  const prefix = value > threshold ? '+' : value < -threshold ? '−' : '';
  return `${prefix}${Math.abs(value).toFixed(digits).replace('.', ',')}`;
}

export function simulateBrazilProductivity(
  params: BrazilProductivityTfpProps,
): BrazilProductivityResult {
  const gK = clamp(params.capitalGrowthPct, 0, 10);
  const gL = clamp(params.laborGrowthPct, -1, 4);
  const gA = clamp(params.tfpGrowthPct, -1.5, 3.5);

  const capitalContribPp = ALPHA * gK;
  const laborContribPp = ONE_MINUS_ALPHA * gL;
  const tfpContribPp = gA;
  const gdpGrowthPct = tfpContribPp + capitalContribPp + laborContribPp;

  const perCapitaGrowthPct = gdpGrowthPct - POP_GROWTH_2025_2050_PCT;
  const tfpBoostPerCapitaPct = gdpGrowthPct + TFP_REFORM_BOOST_PP - POP_GROWTH_2025_2050_PCT;
  const baseInertialPerCapitaPct = BASE_INERTIAL_GY_PCT - POP_GROWTH_2025_2050_PCT;

  const tfpShareOfGrowthPct =
    gdpGrowthPct > 0.25 ? (tfpContribPp / gdpGrowthPct) * 100 : null;

  const doublingYears =
    perCapitaGrowthPct > 0.05 ? Math.log(2) / Math.log(1 + perCapitaGrowthPct / 100) : null;

  const trajectory: TrajectoryPoint[] = [];
  for (let yr = 2025; yr <= 2050; yr += 1) {
    const t = yr - 2025;
    trajectory.push({
      year: yr,
      activeIndex: 100 * Math.pow(1 + perCapitaGrowthPct / 100, t),
      tfpBoostIndex: 100 * Math.pow(1 + tfpBoostPerCapitaPct / 100, t),
      baseInertialIndex: 100 * Math.pow(1 + baseInertialPerCapitaPct / 100, t),
    });
  }

  const last = trajectory[trajectory.length - 1];
  const tfpBoostGainPct =
    ((last.tfpBoostIndex - last.activeIndex) / Math.max(1e-9, last.activeIndex)) * 100;

  let regimeTag: string;
  let diagnosis: string;

  if (gdpGrowthPct >= 4.5 && tfpContribPp >= 1.2) {
    regimeTag = 'Convergência acelerada com ganho de eficiência';
    diagnosis =
      'Tanto a acumulação de capital quanto a Produtividade Total dos Fatores (PTF) empurram o produto para cima, como na fase de industrialização acelerada (1950–1980). Nesse ritmo, a renda per capita mais que dobra em menos de duas décadas.';
  } else if (laborContribPp <= 0 && tfpContribPp < 0.8) {
    regimeTag = 'Armadilha da renda média sem bônus demográfico';
    diagnosis =
      'Com a força de trabalho estagnada ou em retração (crescimento do trabalho ≤ 0%), depender apenas de acumulação moderada de capital limita o crescimento do PIB a cerca de 1% ao ano. Sem elevar a PTF — via educação básica, reforma microeconômica, abertura e infraestrutura — o Brasil envelhece antes de enriquecer.';
  } else if (tfpContribPp < 0) {
    regimeTag = 'Crescimento puramente extensivo (PTF negativa)';
    diagnosis =
      'O produto só avança graças à entrada de trabalhadores e à reposição de capital físico, enquanto a eficiência agregada recua (PTF negativa). Esse padrão — típico de períodos de instabilidade macroeconômica e má alocação setorial — gera forte vulnerabilidade quando o bônus demográfico se encerra.';
  } else if (tfpContribPp >= 1.2) {
    regimeTag = 'Expansão liderada por produtividade (PTF forte)';
    diagnosis =
      'Mesmo sob demografia madura, ganhos sustentados de PTF acima de 1,2% ao ano compensam a desaceleração do fator trabalho e geram forte efeito composto até 2050 — a única rota sustentável para convergência de renda em economias em envelhecimento.';
  } else {
    regimeTag = 'Crescimento moderado com PTF tímida';
    diagnosis =
      'O crescimento reproduz o padrão brasileiro do século XXI: contribuição positiva de capital e trabalho, mas PTF próxima de zero. Observe no gráfico ao lado como um ganho adicional de +1,0 p.p. ao ano na PTF altera substancialmente o patamar da renda per capita até 2050.';
  }

  return {
    alpha: ALPHA,
    capitalContribPp,
    laborContribPp,
    tfpContribPp,
    gdpGrowthPct,
    perCapitaGrowthPct,
    tfpShareOfGrowthPct,
    doublingYears,
    index2050Active: last.activeIndex,
    index2050TfpBoost: last.tfpBoostIndex,
    index2050BaseInertial: last.baseInertialIndex,
    tfpBoostGainPct,
    trajectory,
    regimeTag,
    diagnosis,
  };
}

function isPresetActive(
  current: BrazilProductivityTfpProps,
  preset: BrazilProductivityTfpProps,
): boolean {
  return (
    current.periodPreset === preset.periodPreset &&
    Math.abs(current.capitalGrowthPct - preset.capitalGrowthPct) < 0.05 &&
    Math.abs(current.laborGrowthPct - preset.laborGrowthPct) < 0.05 &&
    Math.abs(current.tfpGrowthPct - preset.tfpGrowthPct) < 0.05
  );
}

/**
 * Evita sobreposição vertical entre rótulos no eixo direito do gráfico de trajetória.
 */
function resolveLabelYPositions(
  targets: { id: string; rawY: number }[],
  minY: number,
  maxY: number,
  minGap: number,
): Record<string, number> {
  const sorted = [...targets].sort((a, b) => a.rawY - b.rawY);
  const placed = sorted.map((item) => ({ ...item, y: clamp(item.rawY, minY, maxY) }));

  for (let i = 1; i < placed.length; i += 1) {
    if (placed[i].y - placed[i - 1].y < minGap) {
      placed[i].y = placed[i - 1].y + minGap;
    }
  }
  const overflow = placed[placed.length - 1].y - maxY;
  if (overflow > 0) {
    for (let i = placed.length - 1; i >= 0; i -= 1) {
      placed[i].y -= overflow;
      if (i > 0 && placed[i].y - placed[i - 1].y < minGap) {
        placed[i - 1].y = placed[i].y - minGap;
      }
    }
  }

  const map: Record<string, number> = {};
  for (const item of placed) {
    map[item.id] = clamp(item.y, minY, maxY);
  }
  return map;
}

function BrazilProductivityTfpLabComponent(props: BrazilProductivityTfpProps) {
  const uid = useId();
  const [periodPreset, setPeriodPreset] = useState<BrazilTfpPeriod>(props.periodPreset);
  const [capitalGrowthPct, setCapitalGrowthPct] = useState<number>(props.capitalGrowthPct);
  const [laborGrowthPct, setLaborGrowthPct] = useState<number>(props.laborGrowthPct);
  const [tfpGrowthPct, setTfpGrowthPct] = useState<number>(props.tfpGrowthPct);

  useEffect(() => {
    setPeriodPreset(props.periodPreset);
  }, [props.periodPreset]);

  useEffect(() => {
    setCapitalGrowthPct(props.capitalGrowthPct);
  }, [props.capitalGrowthPct]);

  useEffect(() => {
    setLaborGrowthPct(props.laborGrowthPct);
  }, [props.laborGrowthPct]);

  useEffect(() => {
    setTfpGrowthPct(props.tfpGrowthPct);
  }, [props.tfpGrowthPct]);

  const currentParams = useMemo<BrazilProductivityTfpProps>(
    () => ({
      periodPreset,
      capitalGrowthPct,
      laborGrowthPct,
      tfpGrowthPct,
    }),
    [periodPreset, capitalGrowthPct, laborGrowthPct, tfpGrowthPct],
  );

  const sim = useMemo(() => simulateBrazilProductivity(currentParams), [currentParams]);

  const applyPreset = (preset: ProductivityPreset) => {
    setPeriodPreset(preset.params.periodPreset);
    setCapitalGrowthPct(preset.params.capitalGrowthPct);
    setLaborGrowthPct(preset.params.laborGrowthPct);
    setTfpGrowthPct(preset.params.tfpGrowthPct);
  };

  const handleReset = () => {
    setPeriodPreset(props.periodPreset);
    setCapitalGrowthPct(props.capitalGrowthPct);
    setLaborGrowthPct(props.laborGrowthPct);
    setTfpGrowthPct(props.tfpGrowthPct);
  };

  // --- Geometria Painel ①: Decomposição de Solow em barras horizontais ---
  const dLeft = 92;
  const dRight = 322;
  const dTop = 22;
  const dBottom = 188;
  const dW = dRight - dLeft;

  const barItems = [
    {
      id: 'capital',
      label: 'Capital (0,40·gK)',
      value: sim.capitalContribPp,
      color: 'var(--chart-1, #006ba4)',
    },
    {
      id: 'labor',
      label: 'Trabalho (0,60·gL)',
      value: sim.laborContribPp,
      color: sim.laborContribPp >= 0 ? 'var(--chart-3, #007556)' : 'var(--warn)',
    },
    {
      id: 'tfp',
      label: 'PTF (gA)',
      value: sim.tfpContribPp,
      color: sim.tfpContribPp >= 0 ? 'var(--chart-2, #b85000)' : 'var(--warn)',
    },
    {
      id: 'total',
      label: 'PIB total (gY)',
      value: sim.gdpGrowthPct,
      color: sim.gdpGrowthPct >= 0 ? 'var(--accent)' : 'var(--warn)',
    },
  ];

  const minBarVal = Math.min(-1.5, Math.floor(Math.min(...barItems.map((b) => b.value)) - 0.5));
  const maxBarVal = Math.max(4.5, Math.ceil(Math.max(...barItems.map((b) => b.value)) + 0.8));
  const barSpan = Math.max(2, maxBarVal - minBarVal);
  const mapDX = (val: number) => dLeft + ((clamp(val, minBarVal, maxBarVal) - minBarVal) / barSpan) * dW;
  const zeroX = mapDX(0);

  const barTicks: number[] = [];
  const tickStep = maxBarVal - minBarVal > 8 ? 2 : 1;
  for (let t = Math.ceil(minBarVal / tickStep) * tickStep; t <= maxBarVal; t += tickStep) {
    barTicks.push(t);
  }

  // --- Geometria Painel ②: Trajetória PIB per capita 2025–2050 ---
  const tLeft = 42;
  const tRight = 286;
  const tTop = 22;
  const tBottom = 192;
  const tW = tRight - tLeft;
  const tH = tBottom - tTop;

  const allIdxVals = sim.trajectory.flatMap((p) => [
    p.activeIndex,
    p.tfpBoostIndex,
    p.baseInertialIndex,
  ]);
  const rawMinIdx = Math.min(80, ...allIdxVals);
  const rawMaxIdx = Math.max(160, ...allIdxVals);
  const minIdx = Math.floor(rawMinIdx / 20) * 20;
  const maxIdx = Math.ceil((rawMaxIdx * 1.06) / 20) * 20;
  const idxSpan = Math.max(40, maxIdx - minIdx);

  const mapTX = (yr: number) => tLeft + ((yr - 2025) / 25) * tW;
  const mapTY = (idxVal: number) => tBottom - ((clamp(idxVal, minIdx, maxIdx) - minIdx) / idxSpan) * tH;

  const activePath = sim.trajectory
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${mapTX(pt.year).toFixed(1)} ${mapTY(pt.activeIndex).toFixed(1)}`)
    .join(' ');

  const boostPath = sim.trajectory
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${mapTX(pt.year).toFixed(1)} ${mapTY(pt.tfpBoostIndex).toFixed(1)}`)
    .join(' ');

  const basePath = sim.trajectory
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${mapTX(pt.year).toFixed(1)} ${mapTY(pt.baseInertialIndex).toFixed(1)}`)
    .join(' ');

  const endLabelY = resolveLabelYPositions(
    [
      { id: 'boost', rawY: mapTY(sim.index2050TfpBoost) },
      { id: 'active', rawY: mapTY(sim.index2050Active) },
      { id: 'base', rawY: mapTY(sim.index2050BaseInertial) },
    ],
    tTop + 6,
    tBottom - 4,
    18,
  );

  const yAxisTicks = [
    minIdx,
    Math.round((minIdx + maxIdx) / 2),
    maxIdx,
  ];

  return (
    <div
      className="bpt-root"
      role="region"
      aria-label="Laboratório interativo de contabilidade do crescimento de Solow e trajetória do PIB per capita no Brasil"
    >
      <style>{`
        .bpt-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .bpt-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .bpt-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
        }
        .bpt-btn {
          min-height: 38px;
          padding: 0.35rem 0.68rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 0.79rem;
          font-weight: 600;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .bpt-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .bpt-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .bpt-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .bpt-btn--reset:hover {
          color: var(--ink);
        }
        .bpt-btn:focus-visible,
        .bpt-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .bpt-controls-grid {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.8rem 1.15rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .bpt-control {
          min-width: 0;
        }
        .bpt-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.2rem;
        }
        .bpt-label {
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--ink);
        }
        .bpt-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.08rem 0.44rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .bpt-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .bpt-control-hint {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.3;
        }
        .bpt-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.5rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .bpt-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.55rem 0.65rem;
          min-width: 0;
        }
        .bpt-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .bpt-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.02rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .bpt-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .bpt-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .bpt-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.15rem;
          line-height: 1.25;
        }
        .bpt-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .bpt-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.65rem 0.7rem 0.55rem;
          min-width: 0;
        }
        .bpt-panel-title {
          font-size: 0.78rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.16rem;
          line-height: 1.3;
        }
        .bpt-panel-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin: 0 0 0.35rem;
          line-height: 1.3;
        }
        .bpt-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.85rem;
          margin: 0.25rem 0 0.35rem;
          font-size: 0.7rem;
          color: var(--muted);
        }
        .bpt-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.32rem;
          white-space: nowrap;
        }
        .bpt-swatch {
          width: 14px;
          height: 0;
          flex-shrink: 0;
          display: inline-block;
        }
        .bpt-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .bpt-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.65rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .bpt-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.2rem;
        }
        .bpt-diagnosis p {
          margin: 0;
        }
        @media (max-width: 780px) {
          .bpt-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.7rem;
          }
          .bpt-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .bpt-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .bpt-btn {
            min-height: 44px;
            padding: 0.45rem 0.76rem;
          }
          .bpt-range {
            height: 36px;
          }
        }
      `}</style>

      <div className="bpt-header">
        <div className="bpt-presets" role="group" aria-label="Períodos históricos e horizonte da produtividade brasileira">
          {BRAZIL_PRODUCTIVITY_PRESETS.map((preset) => {
            const active = isPresetActive(currentParams, preset.params);
            return (
              <button
                key={preset.id}
                type="button"
                className="bpt-btn"
                data-active={active}
                aria-pressed={active}
                onClick={() => applyPreset(preset)}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
        <button type="button" className="bpt-btn bpt-btn--reset" onClick={handleReset}>
          Resetar
        </button>
      </div>

      <div className="bpt-controls-grid">
        <div className="bpt-control">
          <div className="bpt-control-top">
            <label className="bpt-label" htmlFor={`${uid}-capital`}>
              Crescimento do capital (gK)
            </label>
            <span className="bpt-pill">{formatPt(capitalGrowthPct, 1)}% a.a.</span>
          </div>
          <input
            id={`${uid}-capital`}
            className="bpt-range"
            type="range"
            min={0}
            max={10}
            step={0.1}
            value={capitalGrowthPct}
            onChange={(e) => setCapitalGrowthPct(Number(e.target.value))}
          />
          <div className="bpt-control-hint">
            Expansão do estoque de capital físico (peso α = 0,40 na decomposição de Solow).
          </div>
        </div>

        <div className="bpt-control">
          <div className="bpt-control-top">
            <label className="bpt-label" htmlFor={`${uid}-labor`}>
              Crescimento do trabalho (gL)
            </label>
            <span className="bpt-pill">{formatSignedPt(laborGrowthPct, 1)}% a.a.</span>
          </div>
          <input
            id={`${uid}-labor`}
            className="bpt-range"
            type="range"
            min={-1}
            max={4}
            step={0.1}
            value={laborGrowthPct}
            onChange={(e) => setLaborGrowthPct(Number(e.target.value))}
          />
          <div className="bpt-control-hint">
            Horas trabalhadas e força de trabalho ajustada (peso 1 − α = 0,60; cai após o bônus).
          </div>
        </div>

        <div className="bpt-control">
          <div className="bpt-control-top">
            <label className="bpt-label" htmlFor={`${uid}-tfp`}>
              Crescimento da PTF (gA)
            </label>
            <span className="bpt-pill">{formatSignedPt(tfpGrowthPct, 1)}% a.a.</span>
          </div>
          <input
            id={`${uid}-tfp`}
            className="bpt-range"
            type="range"
            min={-1.5}
            max={3.5}
            step={0.1}
            value={tfpGrowthPct}
            onChange={(e) => setTfpGrowthPct(Number(e.target.value))}
          />
          <div className="bpt-control-hint">
            Eficiência agregada, tecnologia, alocação setorial e qualidade institucional.
          </div>
        </div>
      </div>

      <div className="bpt-metrics" aria-live="polite">
        <div className="bpt-metric">
          <div className="bpt-metric-label">Crescimento do PIB (gY)</div>
          <div
            className="bpt-metric-value"
            data-tone={sim.gdpGrowthPct < 1.5 ? 'warn' : sim.gdpGrowthPct >= 3.0 ? 'ok' : undefined}
          >
            {formatSignedPt(sim.gdpGrowthPct, 2)}% a.a.
          </div>
          <div className="bpt-metric-sub">
            gA + 0,40·gK + 0,60·gL
          </div>
        </div>

        <div className="bpt-metric">
          <div className="bpt-metric-label">Contribuição da PTF</div>
          <div
            className="bpt-metric-value"
            data-tone={sim.tfpContribPp < 0 ? 'warn' : sim.tfpContribPp >= 1.0 ? 'ok' : undefined}
          >
            {formatSignedPt(sim.tfpContribPp, 2)} p.p.
          </div>
          <div className="bpt-metric-sub">
            {sim.tfpShareOfGrowthPct !== null
              ? `${formatPt(sim.tfpShareOfGrowthPct, 0)}% do crescimento total`
              : 'Crescimento total próximo de zero'}
          </div>
        </div>

        <div className="bpt-metric">
          <div className="bpt-metric-label">PIB per capita em 2050</div>
          <div
            className="bpt-metric-value"
            data-tone={sim.index2050Active < 130 ? 'warn' : sim.index2050Active >= 190 ? 'ok' : undefined}
          >
            {formatPt(sim.index2050Active, 1)}
          </div>
          <div className="bpt-metric-sub">
            Base 2025 = 100 (+1 p.p. PTF: {formatPt(sim.index2050TfpBoost, 1)})
          </div>
        </div>

        <div className="bpt-metric">
          <div className="bpt-metric-label">Dobra da renda per capita</div>
          <div className="bpt-metric-value">
            {sim.doublingYears !== null ? `${formatPt(sim.doublingYears, 0)} anos` : 'Sem dobra'}
          </div>
          <div className="bpt-metric-sub">
            g<sub>Y</sub> sobre demografia 2025–2050 (n = 0,12% a.a.): {formatSignedPt(sim.perCapitaGrowthPct, 2)}% a.a.
          </div>
        </div>
      </div>

      <div className="bpt-viz-grid">
        {/* Painel ①: Decomposição de Solow */}
        <div className="bpt-panel">
          <h4 className="bpt-panel-title">① Decomposição de Solow (p.p. ao ano)</h4>
          <p className="bpt-panel-sub">
            Identidade contábil gY = gA + 0,40·gK + 0,60·gL com contribuições parciais.
          </p>
          <svg
            className="bpt-svg"
            viewBox="0 0 364 224"
            role="img"
            aria-label={`Decomposição de Solow: Capital contribui ${formatSignedPt(sim.capitalContribPp, 2)} pontos percentuais, Trabalho contribui ${formatSignedPt(sim.laborContribPp, 2)}, Produtividade Total dos Fatores contribui ${formatSignedPt(sim.tfpContribPp, 2)}, totalizando crescimento do PIB de ${formatSignedPt(sim.gdpGrowthPct, 2)} por cento ao ano.`}
          >
            <title>Decomposição do crescimento real do PIB pela equação de Solow</title>

            {/* Grade vertical */}
            {barTicks.map((tick) => {
              const tx = mapDX(tick);
              return (
                <g key={`dt-${tick}`}>
                  <line
                    x1={tx}
                    y1={dTop}
                    x2={tx}
                    y2={dBottom}
                    stroke={tick === 0 ? 'var(--border-strong)' : 'var(--line)'}
                    strokeWidth={tick === 0 ? '1.4' : '1'}
                  />
                  <text
                    x={tx}
                    y={dBottom + 14}
                    textAnchor="middle"
                    fontSize="8.8"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick > 0 ? `+${tick}` : tick < 0 ? `−${Math.abs(tick)}` : '0'}%
                  </text>
                </g>
              );
            })}

            {/* Divisória antes da barra de PIB total */}
            <line
              x1={8}
              y1={dTop + 116}
              x2={354}
              y2={dTop + 116}
              stroke="var(--line)"
              strokeDasharray="3 3"
              strokeWidth="1"
            />

            {/* Barras horizontais */}
            {barItems.map((item, idx) => {
              const rowY = idx < 3 ? dTop + 12 + idx * 34 : dTop + 128;
              const barH = idx === 3 ? 26 : 22;
              const valX = mapDX(item.value);
              const rectX = Math.min(zeroX, valX);
              const rectW = Math.max(2, Math.abs(valX - zeroX));
              const isPos = item.value >= 0;
              const labelX = isPos ? Math.min(358, valX + 6) : Math.max(dLeft + 4, valX - 6);
              const labelAnchor = isPos ? 'start' : 'end';

              return (
                <g key={item.id}>
                  <text
                    x={dLeft - 8}
                    y={rowY + barH / 2 + 3.2}
                    textAnchor="end"
                    fontSize={idx === 3 ? '9.4' : '9'}
                    fontWeight={idx === 3 ? '700' : '600'}
                    fill={idx === 3 ? 'var(--ink)' : 'var(--muted)'}
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {item.label}
                  </text>
                  <rect
                    x={rectX}
                    y={rowY}
                    width={rectW}
                    height={barH}
                    rx="3"
                    fill={item.color}
                    fillOpacity={idx === 3 ? '0.95' : '0.86'}
                  />
                  <text
                    x={labelX}
                    y={rowY + barH / 2 + 3.2}
                    textAnchor={labelAnchor}
                    fontSize="9.2"
                    fontWeight="700"
                    fill="var(--ink)"
                    stroke="var(--surface)"
                    strokeWidth="3"
                    paintOrder="stroke"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatSignedPt(item.value, 2)} p.p.
                  </text>
                </g>
              );
            })}

            <text
              x={(dLeft + dRight) / 2}
              y={218}
              textAnchor="middle"
              fontSize="9.2"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Contribuição ao crescimento anual do PIB (pontos percentuais)
            </text>
          </svg>
        </div>

        {/* Painel ②: Trajetória do PIB per capita 2025–2050 */}
        <div className="bpt-panel">
          <h4 className="bpt-panel-title">② Trajetória do PIB per capita (2025 = 100 até 2050)</h4>
          <p className="bpt-panel-sub">
            Projeta o ritmo produtivo selecionado (g<sub>Y</sub>) sobre a demografia projetada de 2025–2050 (n = 0,12% a.a., IBGE), comparado a +1,0 p.p. em PTF e à base inercial.
          </p>
          <div className="bpt-legend">
            <span className="bpt-legend-item">
              <span className="bpt-swatch" style={{ borderTop: '2.6px solid var(--accent)' }} />
              Cenário ativo
            </span>
            <span className="bpt-legend-item">
              <span
                className="bpt-swatch"
                style={{ borderTop: '2.2px dashed var(--chart-3, #007556)' }}
              />
              +1,0 p.p. em PTF
            </span>
            <span className="bpt-legend-item">
              <span
                className="bpt-swatch"
                style={{ borderTop: '2px dotted var(--chart-4, #9c3a70)' }}
              />
              Base inercial
            </span>
          </div>
          <svg
            className="bpt-svg"
            viewBox="0 0 364 222"
            role="img"
            aria-label={`Trajetória do PIB per capita de 2025 a 2050 com base 100 em 2025. No cenário ativo o índice atinge ${formatPt(sim.index2050Active, 1)} em 2050, ante ${formatPt(sim.index2050TfpBoost, 1)} com ganho adicional de 1 ponto percentual na PTF e ${formatPt(sim.index2050BaseInertial, 1)} na referência inercial.`}
          >
            <title>Projeção do PIB per capita brasileiro entre 2025 e 2050 (índice 2025 = 100)</title>

            {/* Grade horizontal */}
            {yAxisTicks.map((tick) => {
              const ty = mapTY(tick);
              return (
                <g key={`ty-${tick}`}>
                  <line x1={tLeft} y1={ty} x2={tRight} y2={ty} stroke="var(--line)" strokeWidth="1" />
                  <text
                    x={tLeft - 6}
                    y={ty + 3}
                    textAnchor="end"
                    fontSize="8.8"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}
                  </text>
                </g>
              );
            })}

            {/* Linha de referência índice = 100 */}
            {minIdx < 100 && maxIdx > 100 && (
              <line
                x1={tLeft}
                y1={mapTY(100)}
                x2={tRight}
                y2={mapTY(100)}
                stroke="var(--border-strong)"
                strokeWidth="1"
                strokeDasharray="2 2"
                strokeOpacity="0.65"
              />
            )}

            {/* Grade vertical (anos) */}
            {[2025, 2030, 2035, 2040, 2045, 2050].map((yr) => {
              const tx = mapTX(yr);
              return (
                <g key={`tx-${yr}`}>
                  <line x1={tx} y1={tTop} x2={tx} y2={tBottom} stroke="var(--line)" strokeWidth="1" />
                  <text
                    x={tx}
                    y={tBottom + 13}
                    textAnchor="middle"
                    fontSize="8.8"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {yr}
                  </text>
                </g>
              );
            })}

            {/* Eixos */}
            <line x1={tLeft} y1={tBottom} x2={tRight} y2={tBottom} stroke="var(--border-strong)" strokeWidth="1.2" />
            <line x1={tLeft} y1={tTop} x2={tLeft} y2={tBottom} stroke="var(--border-strong)" strokeWidth="1.2" />

            {/* Curvas */}
            <path
              d={basePath}
              fill="none"
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth="1.8"
              strokeDasharray="2 3"
              strokeLinejoin="round"
            />
            <path
              d={boostPath}
              fill="none"
              stroke="var(--chart-3, #007556)"
              strokeWidth="2.1"
              strokeDasharray="5 3"
              strokeLinejoin="round"
            />
            <path
              d={activePath}
              fill="none"
              stroke="var(--accent)"
              strokeWidth="2.8"
              strokeLinejoin="round"
            />

            {/* Pontos finais em 2050 + rótulos com anti-colisão */}
            <circle
              cx={tRight}
              cy={mapTY(sim.index2050BaseInertial)}
              r="3.2"
              fill="var(--surface)"
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth="1.8"
            />
            <circle
              cx={tRight}
              cy={mapTY(sim.index2050TfpBoost)}
              r="3.5"
              fill="var(--surface)"
              stroke="var(--chart-3, #007556)"
              strokeWidth="2"
            />
            <circle
              cx={tRight}
              cy={mapTY(sim.index2050Active)}
              r="4.2"
              fill="var(--accent)"
              stroke="var(--paper)"
              strokeWidth="1.6"
            />

            <text
              x={tRight + 7}
              y={endLabelY.boost + 3}
              fontSize="8.8"
              fontWeight="700"
              fill="var(--chart-3, #007556)"
              stroke="var(--surface)"
              strokeWidth="2.6"
              paintOrder="stroke"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {formatPt(sim.index2050TfpBoost, 0)} (+PTF)
            </text>
            <text
              x={tRight + 7}
              y={endLabelY.active + 3}
              fontSize="9.2"
              fontWeight="700"
              fill="var(--accent)"
              stroke="var(--surface)"
              strokeWidth="2.6"
              paintOrder="stroke"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {formatPt(sim.index2050Active, 0)} (Ativo)
            </text>
            <text
              x={tRight + 7}
              y={endLabelY.base + 3}
              fontSize="8.6"
              fontWeight="600"
              fill="var(--chart-4, #9c3a70)"
              stroke="var(--surface)"
              strokeWidth="2.6"
              paintOrder="stroke"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {formatPt(sim.index2050BaseInertial, 0)} (Base)
            </text>

            <text
              x={(tLeft + tRight) / 2}
              y={216}
              textAnchor="middle"
              fontSize="9.2"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Horizonte de projeção (2025–2050)
            </text>
          </svg>
        </div>
      </div>

      <div className="bpt-diagnosis" aria-live="polite">
        <div className="bpt-diagnosis-tag">Diagnóstico de crescimento · {sim.regimeTag}</div>
        <p>{sim.diagnosis}</p>
      </div>
    </div>
  );
}

export const brazilProductivityTfpLabWidget: WidgetDefinition<BrazilProductivityTfpProps> = {
  id: 'brazil-productivity-tfp-lab',
  bookSlug: 'brasil-moderno',
  kind: 'interactive_lab',
  title: 'Contabilidade do crescimento no Brasil: decomposição de Solow e trajetória até 2050',
  propsSchema: brazilProductivityTfpPropsSchema,
  defaultProps: BRAZIL_PRODUCTIVITY_TFP_DEFAULT_PROPS,
  Component: BrazilProductivityTfpLabComponent,
};

export default brazilProductivityTfpLabWidget;
