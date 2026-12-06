import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const brazilFiscalDebtPropsSchema = z
  .object({
    initialDebtGdpPct: z.number().min(40).max(110).default(76),
    realInterestRatePct: z.number().min(1).max(12).default(6.5),
    realGdpGrowthPct: z.number().min(-2).max(6).default(2.2),
    primaryBalanceGdpPct: z.number().min(-4).max(5).default(0.5),
  })
  .strict();

export type BrazilFiscalDebtProps = z.infer<typeof brazilFiscalDebtPropsSchema>;

export const BRAZIL_FISCAL_DEBT_DEFAULT_PROPS: BrazilFiscalDebtProps = {
  initialDebtGdpPct: 76,
  realInterestRatePct: 6.5,
  realGdpGrowthPct: 2.2,
  primaryBalanceGdpPct: 0.5,
};

export interface FiscalPreset {
  id: 'tripe1999' | 'crise2015' | 'pos2023';
  label: string;
  params: BrazilFiscalDebtProps;
}

export const BRAZIL_FISCAL_DEBT_PRESETS: readonly FiscalPreset[] = [
  {
    id: 'tripe1999',
    label: 'Tripé Consistente (1999–2008)',
    params: {
      initialDebtGdpPct: 58,
      realInterestRatePct: 7.5,
      realGdpGrowthPct: 3.8,
      primaryBalanceGdpPct: 3.2,
    },
  },
  {
    id: 'crise2015',
    label: 'Crise Fiscal (2015–2016)',
    params: {
      initialDebtGdpPct: 65,
      realInterestRatePct: 6.0,
      realGdpGrowthPct: -1.5,
      primaryBalanceGdpPct: -2.2,
    },
  },
  {
    id: 'pos2023',
    label: 'Cenário Pós-2023 (DBGG 76%)',
    params: {
      initialDebtGdpPct: 76,
      realInterestRatePct: 6.5,
      realGdpGrowthPct: 2.2,
      primaryBalanceGdpPct: 0.5,
    },
  },
] as const;

export interface DebtYearPoint {
  year: number;
  debtGdpPct: number;
  stabilizedDebtPct: number;
  snowballPp: number;
  primaryContribPp: number;
}

export interface BrazilFiscalDebtSimulationResult {
  horizonYears: number;
  series: DebtYearPoint[];
  stabilizingPrimaryPct: number;
  fiscalGapPct: number;
  effectiveSpreadPct: number;
  year10DebtPct: number;
  year15DebtPct: number;
  totalDeltaDebtPp: number;
  cumSnowballPp: number;
  cumPrimaryContribPp: number;
  regimeTag: string;
  diagnosis: string;
}

const HORIZON_YEARS = 15;

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function formatPt(value: number, digits = 1): string {
  return value.toFixed(digits).replace('.', ',');
}

function formatSignedPt(value: number, digits = 1): string {
  const prefix = value > 0.04 ? '+' : value < -0.04 ? '−' : '';
  return `${prefix}${Math.abs(value).toFixed(digits).replace('.', ',')}`;
}

export function simulateBrazilFiscalDebt(
  params: BrazilFiscalDebtProps,
): BrazilFiscalDebtSimulationResult {
  const b0 = clamp(params.initialDebtGdpPct, 40, 110);
  const r = clamp(params.realInterestRatePct, 1, 12) / 100;
  const g = clamp(params.realGdpGrowthPct, -2, 6) / 100;
  const s = clamp(params.primaryBalanceGdpPct, -4, 5);

  // Fórmula exata: fator de bola de neve = (r - g) / (1 + g)
  const snowballFactor = (r - g) / (1 + g);
  const stabilizingPrimaryPct = snowballFactor * b0;
  const fiscalGapPct = s - stabilizingPrimaryPct;
  const effectiveSpreadPct = snowballFactor * 100;

  const series: DebtYearPoint[] = [
    {
      year: 0,
      debtGdpPct: b0,
      stabilizedDebtPct: b0,
      snowballPp: 0,
      primaryContribPp: 0,
    },
  ];

  let prevDebt = b0;
  let cumSnowballPp = 0;
  let cumPrimaryContribPp = 0;

  for (let t = 1; t <= HORIZON_YEARS; t += 1) {
    const snowballPp = snowballFactor * prevDebt;
    const primaryContribPp = -s;
    const rawNextDebt = prevDebt + snowballPp + primaryContribPp;
    const nextDebt = Math.max(0, rawNextDebt);

    // Se a dívida atingir zero em cenário extremo, ajustamos a contribuição efetiva do último passo
    if (rawNextDebt >= 0) {
      cumSnowballPp += snowballPp;
      cumPrimaryContribPp += primaryContribPp;
    } else {
      const actualChange = nextDebt - prevDebt;
      cumSnowballPp += snowballPp;
      cumPrimaryContribPp += actualChange - snowballPp;
    }

    series.push({
      year: t,
      debtGdpPct: nextDebt,
      stabilizedDebtPct: b0,
      snowballPp,
      primaryContribPp,
    });

    prevDebt = nextDebt;
  }

  const year10DebtPct = series[10].debtGdpPct;
  const year15DebtPct = series[HORIZON_YEARS].debtGdpPct;
  const totalDeltaDebtPp = year15DebtPct - b0;

  let regimeTag: string;
  let diagnosis: string;

  if (fiscalGapPct >= 0.35) {
    regimeTag = 'Trajetória fiscal descendente e sustentável';
    diagnosis = `O resultado primário (${formatSignedPt(s, 1)}% do PIB) supera o superávit estabilizador s* (${formatSignedPt(stabilizingPrimaryPct, 2)}% do PIB) em ${formatPt(fiscalGapPct, 2)} p.p. ao ano. Como o esforço fiscal absorve integralmente o efeito bola de neve ((r − g)/(1 + g) = ${formatSignedPt(effectiveSpreadPct, 2)}% a.a.), a DBGG recua de ${formatPt(b0, 1)}% para ${formatPt(year15DebtPct, 1)}% do PIB em 15 anos.`;
  } else if (Math.abs(fiscalGapPct) < 0.35) {
    regimeTag = 'Equilíbrio no limiar de estabilização (s ≈ s*)';
    diagnosis = `O resultado primário atual (${formatSignedPt(s, 1)}% do PIB) está muito próximo do nível estabilizador s* (${formatSignedPt(stabilizingPrimaryPct, 2)}% do PIB). A DBGG permanece praticamente estável em torno de ${formatPt(year15DebtPct, 1)}% do PIB, mas permanece sensível a qualquer alta adicional dos juros reais ou desaceleração do crescimento.`;
  } else if (year15DebtPct >= b0 + 35 || fiscalGapPct <= -3.0) {
    regimeTag = 'Dominância da bola de neve (trajetória explosiva)';
    diagnosis = `Com diferencial de juros sobre crescimento elevado e resultado primário (${formatSignedPt(s, 1)}% do PIB) muito abaixo do necessário para estabilização (s* = ${formatSignedPt(stabilizingPrimaryPct, 2)}% do PIB), a dívida cresce em progressão geométrica: o efeito bola de neve adiciona ${formatSignedPt(cumSnowballPp, 1)} p.p. em 15 anos e leva a DBGG a ${formatPt(year15DebtPct, 1)}% do PIB — cenário característico de crise de solvência e aumento de prêmio de risco.`;
  } else {
    regimeTag = 'Trajetória ascendente sob hiato fiscal moderado';
    diagnosis = `Embora não haja colapso imediato, o resultado primário (${formatSignedPt(s, 1)}% do PIB) ainda fica ${formatPt(Math.abs(fiscalGapPct), 2)} p.p. abaixo do superávit estabilizador s* (${formatSignedPt(stabilizingPrimaryPct, 2)}% do PIB). Sem redução dos juros reais (r), ganho de crescimento (g) ou ajuste primário adicional, a DBGG sobe gradualmente para ${formatPt(year15DebtPct, 1)}% do PIB no Ano 15.`;
  }

  return {
    horizonYears: HORIZON_YEARS,
    series,
    stabilizingPrimaryPct,
    fiscalGapPct,
    effectiveSpreadPct,
    year10DebtPct,
    year15DebtPct,
    totalDeltaDebtPp,
    cumSnowballPp,
    cumPrimaryContribPp,
    regimeTag,
    diagnosis,
  };
}

function isPresetActive(
  current: BrazilFiscalDebtProps,
  preset: BrazilFiscalDebtProps,
): boolean {
  return (
    Math.abs(current.initialDebtGdpPct - preset.initialDebtGdpPct) < 0.5 &&
    Math.abs(current.realInterestRatePct - preset.realInterestRatePct) < 0.08 &&
    Math.abs(current.realGdpGrowthPct - preset.realGdpGrowthPct) < 0.08 &&
    Math.abs(current.primaryBalanceGdpPct - preset.primaryBalanceGdpPct) < 0.08
  );
}

function BrazilFiscalDebtLabComponent(props: BrazilFiscalDebtProps) {
  const uid = useId();
  const [initialDebtGdpPct, setInitialDebtGdpPct] = useState<number>(props.initialDebtGdpPct);
  const [realInterestRatePct, setRealInterestRatePct] = useState<number>(props.realInterestRatePct);
  const [realGdpGrowthPct, setRealGdpGrowthPct] = useState<number>(props.realGdpGrowthPct);
  const [primaryBalanceGdpPct, setPrimaryBalanceGdpPct] = useState<number>(
    props.primaryBalanceGdpPct,
  );

  useEffect(() => {
    setInitialDebtGdpPct(props.initialDebtGdpPct);
  }, [props.initialDebtGdpPct]);

  useEffect(() => {
    setRealInterestRatePct(props.realInterestRatePct);
  }, [props.realInterestRatePct]);

  useEffect(() => {
    setRealGdpGrowthPct(props.realGdpGrowthPct);
  }, [props.realGdpGrowthPct]);

  useEffect(() => {
    setPrimaryBalanceGdpPct(props.primaryBalanceGdpPct);
  }, [props.primaryBalanceGdpPct]);

  const currentParams = useMemo<BrazilFiscalDebtProps>(
    () => ({
      initialDebtGdpPct,
      realInterestRatePct,
      realGdpGrowthPct,
      primaryBalanceGdpPct,
    }),
    [initialDebtGdpPct, realInterestRatePct, realGdpGrowthPct, primaryBalanceGdpPct],
  );

  const sim = useMemo(() => simulateBrazilFiscalDebt(currentParams), [currentParams]);

  const applyPreset = (preset: FiscalPreset) => {
    setInitialDebtGdpPct(preset.params.initialDebtGdpPct);
    setRealInterestRatePct(preset.params.realInterestRatePct);
    setRealGdpGrowthPct(preset.params.realGdpGrowthPct);
    setPrimaryBalanceGdpPct(preset.params.primaryBalanceGdpPct);
  };

  const handleReset = () => {
    setInitialDebtGdpPct(props.initialDebtGdpPct);
    setRealInterestRatePct(props.realInterestRatePct);
    setRealGdpGrowthPct(props.realGdpGrowthPct);
    setPrimaryBalanceGdpPct(props.primaryBalanceGdpPct);
  };

  // --- Geometria Painel 1: Projeção de 15 anos da DBGG/PIB ---
  const p1Left = 46;
  const p1Right = 356;
  const p1Top = 26;
  const p1Bottom = 180;
  const p1W = p1Right - p1Left;
  const p1H = p1Bottom - p1Top;

  const allDebtVals = sim.series.map((pt) => pt.debtGdpPct);
  const minVal = Math.min(...allDebtVals, initialDebtGdpPct);
  const maxVal = Math.max(...allDebtVals, initialDebtGdpPct);
  const debtAxisMin = Math.max(0, Math.floor((minVal - 10) / 20) * 20);
  const debtAxisMax = Math.max(debtAxisMin + 60, Math.ceil((maxVal + 12) / 20) * 20);

  const mapYearX = (yr: number) => p1Left + (yr / HORIZON_YEARS) * p1W;
  const mapDebtY = (val: number) =>
    p1Bottom - ((clamp(val, debtAxisMin, debtAxisMax) - debtAxisMin) / (debtAxisMax - debtAxisMin)) * p1H;

  const debtLinePath = sim.series
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapYearX(pt.year).toFixed(1)} ${mapDebtY(pt.debtGdpPct).toFixed(1)}`,
    )
    .join(' ');
  const stabY = mapDebtY(initialDebtGdpPct);
  const debtBandPath = `${debtLinePath} L ${mapYearX(HORIZON_YEARS).toFixed(1)} ${stabY.toFixed(1)} L ${mapYearX(0).toFixed(1)} ${stabY.toFixed(1)} Z`;

  const isRising = sim.totalDeltaDebtPp > 1.5;
  const isFalling = sim.totalDeltaDebtPp < -1.5;
  const mainCurveColor = isRising
    ? 'var(--chart-2, #b85000)'
    : isFalling
      ? 'var(--chart-3, #007556)'
      : 'var(--chart-1, #006ba4)';

  const debtTicks = [
    debtAxisMin,
    Math.round(debtAxisMin + (debtAxisMax - debtAxisMin) * 0.333),
    Math.round(debtAxisMin + (debtAxisMax - debtAxisMin) * 0.667),
    debtAxisMax,
  ];

  // --- Geometria Painel 2: Decomposição bola de neve vs. primário (15 anos) ---
  const p2Left = 132;
  const p2Right = 376;
  const p2Top = 24;
  const p2Bottom = 136;
  const p2W = p2Right - p2Left;

  const maxAbsDecomp = Math.max(
    20,
    Math.abs(sim.cumSnowballPp),
    Math.abs(sim.cumPrimaryContribPp),
    Math.abs(sim.totalDeltaDebtPp),
  );
  const decompBound = Math.ceil(maxAbsDecomp / 10) * 10;
  const zeroX = p2Left + p2W / 2;
  const mapDecompX = (val: number) => zeroX + (clamp(val, -decompBound, decompBound) / decompBound) * (p2W / 2);

  const decompBars = [
    {
      key: 'snowball',
      label: 'Efeito bola de neve',
      sub: 'Σ [(r − g)/(1 + g)]·b',
      value: sim.cumSnowballPp,
      color: sim.cumSnowballPp >= 0 ? 'var(--chart-2, #b85000)' : 'var(--chart-3, #007556)',
    },
    {
      key: 'primary',
      label: 'Resultado primário',
      sub: '−15·s (esforço fiscal)',
      value: sim.cumPrimaryContribPp,
      color: sim.cumPrimaryContribPp <= 0 ? 'var(--chart-3, #007556)' : 'var(--chart-4, #9c3a70)',
    },
    {
      key: 'net',
      label: 'Variação líquida',
      sub: 'b₁₅ − b₀ (p.p. PIB)',
      value: sim.totalDeltaDebtPp,
      color: sim.totalDeltaDebtPp > 0.5 ? 'var(--warn)' : 'var(--chart-1, #006ba4)',
    },
  ];

  // Barra inferior do Painel 2: Comparação de primário atual (s) vs. estabilizador (s*)
  const sMin = -5;
  const sMax = Math.max(8, Math.ceil(Math.max(sim.stabilizingPrimaryPct, primaryBalanceGdpPct) + 1));
  const sLeft = 46;
  const sRight = 354;
  const mapSX = (val: number) => sLeft + ((clamp(val, sMin, sMax) - sMin) / (sMax - sMin)) * (sRight - sLeft);
  const currSX = mapSX(primaryBalanceGdpPct);
  const starSX = mapSX(sim.stabilizingPrimaryPct);
  const zeroSX = mapSX(0);

  return (
    <div
      className="bfd-root"
      role="region"
      aria-label="Laboratório interativo de dinâmica da dívida pública brasileira e sustentabilidade fiscal"
    >
      <style>{`
        .bfd-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .bfd-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .bfd-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
        }
        .bfd-btn {
          min-height: 40px;
          padding: 0.38rem 0.72rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 0.81rem;
          font-weight: 600;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .bfd-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .bfd-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .bfd-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .bfd-btn--reset:hover {
          color: var(--ink);
        }
        .bfd-btn:focus-visible,
        .bfd-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .bfd-controls-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.8rem 1.4rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .bfd-control {
          min-width: 0;
        }
        .bfd-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.5rem;
          margin-bottom: 0.2rem;
        }
        .bfd-label {
          font-size: 0.82rem;
          font-weight: 600;
          color: var(--ink);
        }
        .bfd-control-hint {
          font-size: 0.71rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.3;
        }
        .bfd-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.08rem 0.46rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .bfd-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          min-height: 40px;
          display: block;
        }
        .bfd-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.5rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .bfd-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.55rem 0.65rem;
          min-width: 0;
        }
        .bfd-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .bfd-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.03rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .bfd-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .bfd-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .bfd-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.15rem;
          line-height: 1.25;
        }
        .bfd-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .bfd-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.65rem 0.7rem 0.55rem;
          min-width: 0;
        }
        .bfd-panel-title {
          font-size: 0.78rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.18rem;
          line-height: 1.3;
        }
        .bfd-panel-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin: 0 0 0.35rem;
          line-height: 1.3;
        }
        .bfd-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.8rem;
          margin: 0 0 0.35rem;
          font-size: 0.69rem;
          color: var(--muted);
        }
        .bfd-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.3rem;
        }
        .bfd-swatch {
          width: 10px;
          height: 10px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .bfd-swatch-dashed {
          width: 14px;
          height: 0;
          border-top: 2px dashed var(--chart-1, #006ba4);
          flex-shrink: 0;
        }
        .bfd-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .bfd-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.65rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .bfd-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.2rem;
        }
        .bfd-diagnosis p {
          margin: 0;
        }
        @media (max-width: 740px) {
          .bfd-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .bfd-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .bfd-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.7rem;
          }
          .bfd-btn {
            min-height: 44px;
            padding: 0.45rem 0.78rem;
          }
          .bfd-range {
            min-height: 44px;
          }
        }
      `}</style>

      <div className="bfd-header">
        <div className="bfd-presets" role="group" aria-label="Cenários fiscais históricos do Brasil">
          {BRAZIL_FISCAL_DEBT_PRESETS.map((preset) => {
            const active = isPresetActive(currentParams, preset.params);
            return (
              <button
                key={preset.id}
                type="button"
                className="bfd-btn"
                data-active={active}
                aria-pressed={active}
                onClick={() => applyPreset(preset)}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
        <button
          type="button"
          className="bfd-btn bfd-btn--reset"
          onClick={handleReset}
          aria-label="Restaurar parâmetros iniciais do laboratório"
        >
          Resetar
        </button>
      </div>

      <div className="bfd-controls-grid">
        <div className="bfd-control">
          <div className="bfd-control-top">
            <label className="bfd-label" htmlFor={`${uid}-b0`}>
              Dívida Bruta inicial (b₀ / PIB)
            </label>
            <span className="bfd-pill">{formatPt(initialDebtGdpPct, 1)}%</span>
          </div>
          <input
            id={`${uid}-b0`}
            className="bfd-range"
            type="range"
            min={40}
            max={110}
            step={1}
            value={initialDebtGdpPct}
            aria-label="Dívida Bruta do Governo Geral inicial em percentual do PIB"
            onChange={(e) => setInitialDebtGdpPct(Number(e.target.value))}
          />
          <div className="bfd-control-hint">
            Quanto maior b₀, maior o superávit primário exigido para conter o juro sobre o estoque.
          </div>
        </div>

        <div className="bfd-control">
          <div className="bfd-control-top">
            <label className="bfd-label" htmlFor={`${uid}-r`}>
              Taxa de juros real implícita (r)
            </label>
            <span className="bfd-pill">{formatPt(realInterestRatePct, 1)}% a.a.</span>
          </div>
          <input
            id={`${uid}-r`}
            className="bfd-range"
            type="range"
            min={1}
            max={12}
            step={0.1}
            value={realInterestRatePct}
            aria-label="Taxa de juros real anual em porcentagem"
            onChange={(e) => setRealInterestRatePct(Number(e.target.value))}
          />
          <div className="bfd-control-hint">
            Custo real de rolagem da dívida pública (taxa nominal descontada a inflação).
          </div>
        </div>

        <div className="bfd-control">
          <div className="bfd-control-top">
            <label className="bfd-label" htmlFor={`${uid}-g`}>
              Crescimento real do PIB (g)
            </label>
            <span className="bfd-pill">{formatSignedPt(realGdpGrowthPct, 1)}% a.a.</span>
          </div>
          <input
            id={`${uid}-g`}
            className="bfd-range"
            type="range"
            min={-2}
            max={6}
            step={0.1}
            value={realGdpGrowthPct}
            aria-label="Crescimento real anual do PIB em porcentagem"
            onChange={(e) => setRealGdpGrowthPct(Number(e.target.value))}
          />
          <div className="bfd-control-hint">
            Expansão do denominador PIB que dilui a razão dívida/PIB e reduz a pressão fiscal.
          </div>
        </div>

        <div className="bfd-control">
          <div className="bfd-control-top">
            <label className="bfd-label" htmlFor={`${uid}-s`}>
              Resultado primário anual (s / PIB)
            </label>
            <span className="bfd-pill">{formatSignedPt(primaryBalanceGdpPct, 1)}%</span>
          </div>
          <input
            id={`${uid}-s`}
            className="bfd-range"
            type="range"
            min={-4}
            max={5}
            step={0.1}
            value={primaryBalanceGdpPct}
            aria-label="Resultado primário anual em percentual do PIB"
            onChange={(e) => setPrimaryBalanceGdpPct(Number(e.target.value))}
          />
          <div className="bfd-control-hint">
            Receitas menos despesas não financeiras (+ superávit primário; − déficit primário).
          </div>
        </div>
      </div>

      <div className="bfd-metrics" aria-live="polite">
        <div className="bfd-metric">
          <div className="bfd-metric-label">Primário estabilizador (s*)</div>
          <div
            className="bfd-metric-value"
            data-tone={sim.stabilizingPrimaryPct > 3.5 ? 'warn' : sim.stabilizingPrimaryPct <= 1.2 ? 'ok' : undefined}
          >
            {formatSignedPt(sim.stabilizingPrimaryPct, 2)}%
          </div>
          <div className="bfd-metric-sub">
            Fórmula: [(r − g)/(1 + g)] · b₀
          </div>
        </div>

        <div className="bfd-metric">
          <div className="bfd-metric-label">Hiato fiscal anual (s − s*)</div>
          <div
            className="bfd-metric-value"
            data-tone={sim.fiscalGapPct >= 0.1 ? 'ok' : 'warn'}
          >
            {formatSignedPt(sim.fiscalGapPct, 2)} p.p.
          </div>
          <div className="bfd-metric-sub">
            {sim.fiscalGapPct >= 0.1 ? 'Supera meta estabilizadora' : 'Abaixo do nível de estabilização'}
          </div>
        </div>

        <div className="bfd-metric">
          <div className="bfd-metric-label">DBGG projetada (Ano 15)</div>
          <div
            className="bfd-metric-value"
            data-tone={
              sim.year15DebtPct <= initialDebtGdpPct - 2
                ? 'ok'
                : sim.year15DebtPct >= initialDebtGdpPct + 15
                  ? 'warn'
                  : undefined
            }
          >
            {formatPt(sim.year15DebtPct, 1)}%
          </div>
          <div className="bfd-metric-sub">
            Ano 10: {formatPt(sim.year10DebtPct, 1)}% ({formatSignedPt(sim.totalDeltaDebtPp, 1)} p.p. em 15a)
          </div>
        </div>

        <div className="bfd-metric">
          <div className="bfd-metric-label">Fator (r − g)/(1 + g)</div>
          <div
            className="bfd-metric-value"
            data-tone={sim.effectiveSpreadPct > 3.5 ? 'warn' : sim.effectiveSpreadPct <= 0 ? 'ok' : undefined}
          >
            {formatSignedPt(sim.effectiveSpreadPct, 2)}% a.a.
          </div>
          <div className="bfd-metric-sub">
            Bola de neve em 15a: {formatSignedPt(sim.cumSnowballPp, 1)} p.p.
          </div>
        </div>
      </div>

      <div className="bfd-viz-grid">
        {/* Painel 1: Trajetória da DBGG/PIB em 15 anos */}
        <div className="bfd-panel">
          <h4 className="bfd-panel-title">① Projeção da DBGG (% do PIB) em 15 anos</h4>
          <p className="bfd-panel-sub">
            Curva simulada vs. linha tracejada de estabilização (s = s*, dívida constante em b₀).
          </p>
          <div className="bfd-legend">
            <span className="bfd-legend-item">
              <span className="bfd-swatch" style={{ background: mainCurveColor }} />
              DBGG projetada (s = {formatSignedPt(primaryBalanceGdpPct, 1)}%)
            </span>
            <span className="bfd-legend-item">
              <span className="bfd-swatch-dashed" />
              Estabilização (s = s*)
            </span>
          </div>
          <svg
            className="bfd-svg"
            viewBox="0 0 380 222"
            role="img"
            aria-label={`Projeção da Dívida Bruta do Governo Geral em 15 anos: parte de ${formatPt(initialDebtGdpPct, 1)} por cento do PIB, atinge ${formatPt(sim.year10DebtPct, 1)} por cento no Ano 10 e ${formatPt(sim.year15DebtPct, 1)} por cento no Ano 15, frente à linha de estabilização constante em ${formatPt(initialDebtGdpPct, 1)} por cento.`}
          >
            {/* Grade horizontal */}
            {debtTicks.map((tick) => {
              const ty = mapDebtY(tick);
              return (
                <g key={`dt-${tick}`}>
                  <line x1={p1Left} y1={ty} x2={p1Right} y2={ty} stroke="var(--line)" strokeWidth="1" />
                  <text
                    x={p1Left - 6}
                    y={ty + 3.5}
                    textAnchor="end"
                    fontSize="9.3"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}%
                  </text>
                </g>
              );
            })}

            {/* Eixos */}
            <line x1={p1Left} y1={p1Bottom} x2={p1Right} y2={p1Bottom} stroke="var(--border-strong)" strokeWidth="1.3" />
            <line x1={p1Left} y1={p1Top} x2={p1Left} y2={p1Bottom} stroke="var(--border-strong)" strokeWidth="1.3" />

            {/* Ticks do eixo X */}
            {[0, 5, 10, 15].map((yr) => (
              <text
                key={`yr-${yr}`}
                x={mapYearX(yr)}
                y={p1Bottom + 14}
                textAnchor="middle"
                fontSize="9.3"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                Ano {yr}
              </text>
            ))}

            {/* Área sombreada entre a trajetória projetada e a linha de estabilização */}
            <path d={debtBandPath} fill={mainCurveColor} fillOpacity="0.12" />

            {/* Linha tracejada de estabilização (s = s*) */}
            <line
              x1={p1Left}
              y1={stabY}
              x2={p1Right}
              y2={stabY}
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="1.7"
              strokeDasharray="6 3"
            />
            <text
              x={p1Left + 6}
              y={clamp(isRising ? stabY + 12 : stabY - 5, p1Top + 12, p1Bottom - 5)}
              textAnchor="start"
              fontSize="8.9"
              fontWeight="700"
              fill="var(--chart-1, #006ba4)"
              paintOrder="stroke"
              stroke="var(--surface)"
              strokeWidth="3.5"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Estabilização (s* = {formatSignedPt(sim.stabilizingPrimaryPct, 2)}%)
            </text>

            {/* Curva principal */}
            <path
              d={debtLinePath}
              fill="none"
              stroke={mainCurveColor}
              strokeWidth="2.6"
              strokeLinejoin="round"
            />

            {/* Marcadores em 0, 5, 10, 15 */}
            {[0, 5, 10, 15].map((yr) => {
              const pt = sim.series[yr];
              const cx = mapYearX(yr);
              const cy = mapDebtY(pt.debtGdpPct);
              return (
                <g key={`mk-${yr}`}>
                  <circle
                    cx={cx}
                    cy={cy}
                    r={yr === 15 ? 4.2 : 3.2}
                    fill="var(--surface)"
                    stroke={mainCurveColor}
                    strokeWidth="2"
                  />
                  {(yr === 10 || yr === 15) && (
                    <text
                      x={yr === 15 ? cx - 4 : cx}
                      y={clamp(isRising ? cy - 8 : cy + 14, p1Top + 12, p1Bottom - 6)}
                      textAnchor={yr === 15 ? 'end' : 'middle'}
                      fontSize="9.4"
                      fontWeight="700"
                      fill={mainCurveColor}
                      paintOrder="stroke"
                      stroke="var(--surface)"
                      strokeWidth="3.5"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      {formatPt(pt.debtGdpPct, 1)}%
                    </text>
                  )}
                </g>
              );
            })}

            {/* Rótulos dos eixos */}
            <text
              x={13}
              y={(p1Top + p1Bottom) / 2}
              textAnchor="middle"
              fontSize="9.4"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 13 ${(p1Top + p1Bottom) / 2})`}
            >
              DBGG (% do PIB)
            </text>
            <text
              x={(p1Left + p1Right) / 2}
              y={214}
              textAnchor="middle"
              fontSize="9.1"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Identidade: bₜ = bₜ₋₁ + [(r − g)/(1 + g)]·bₜ₋₁ − sₜ
            </text>
          </svg>
        </div>

        {/* Painel 2: Decomposição efeito bola de neve vs. resultado primário */}
        <div className="bfd-panel">
          <h4 className="bfd-panel-title">② Decomposição em 15 anos: bola de neve vs. primário</h4>
          <p className="bfd-panel-sub">
            Contribuição acumulada sobre a DBGG (p.p. do PIB) e comparação s vs. s*.
          </p>
          <div className="bfd-legend">
            <span className="bfd-legend-item">
              <span className="bfd-swatch" style={{ background: 'var(--chart-2, #b85000)' }} />
              Pressão de alta (+)
            </span>
            <span className="bfd-legend-item">
              <span className="bfd-swatch" style={{ background: 'var(--chart-3, #007556)' }} />
              Alívio / queda (−)
            </span>
          </div>
          <svg
            className="bfd-svg"
            viewBox="0 0 380 222"
            role="img"
            aria-label={`Decomposição acumulada da variação da dívida em 15 anos: efeito bola de neve de ${formatSignedPt(sim.cumSnowballPp, 1)} pontos percentuais, efeito do resultado primário de ${formatSignedPt(sim.cumPrimaryContribPp, 1)} pontos percentuais e variação líquida total de ${formatSignedPt(sim.totalDeltaDebtPp, 1)} pontos percentuais do PIB.`}
          >
            {/* Eixo vertical central (zero) para as barras divergentes */}
            <line
              x1={zeroX}
              y1={p2Top - 4}
              x2={zeroX}
              y2={p2Bottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />
            <text
              x={zeroX}
              y={p2Top - 8}
              textAnchor="middle"
              fontSize="8.8"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              0 p.p.
            </text>

            {/* Barras horizontais divergentes */}
            {decompBars.map((bar, idx) => {
              const rowY = p2Top + 8 + idx * 36;
              const barH = 18;
              const valX = mapDecompX(bar.value);
              const bx = Math.min(zeroX, valX);
              const bw = Math.max(2, Math.abs(valX - zeroX));
              const isPos = bar.value >= 0;
              const valueText = `${formatSignedPt(bar.value, 1)} p.p.`;
              const estTextW = valueText.length * 5.0;
              const fitsOutside = isPos
                ? bx + bw + 6 + estTextW <= p2Right
                : bx - 6 - estTextW >= p2Left;
              const placeInside = !fitsOutside;

              return (
                <g key={bar.key}>
                  <text
                    x={p2Left - 8}
                    y={rowY + 8}
                    textAnchor="end"
                    fontSize="9.2"
                    fontWeight="700"
                    fill="var(--ink)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {bar.label}
                  </text>
                  <text
                    x={p2Left - 8}
                    y={rowY + 19}
                    textAnchor="end"
                    fontSize="8.0"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {bar.sub}
                  </text>
                  <rect
                    x={bx}
                    y={rowY}
                    width={bw}
                    height={barH}
                    rx="3"
                    fill={bar.color}
                    fillOpacity="0.96"
                  />
                  <text
                    x={
                      placeInside
                        ? isPos
                          ? bx + bw - 7
                          : bx + 7
                        : isPos
                          ? bx + bw + 6
                          : bx - 6
                    }
                    y={rowY + 12.2}
                    textAnchor={
                      placeInside
                        ? isPos
                          ? 'end'
                          : 'start'
                        : isPos
                          ? 'start'
                          : 'end'
                    }
                    fontSize="8.8"
                    fontWeight="700"
                    fill={placeInside ? 'var(--accent-ink, #f8f7f3)' : bar.color}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {valueText}
                  </text>
                </g>
              );
            })}

            {/* Divisória interna e régua comparativa de primário (s vs. s*) */}
            <line
              x1={16}
              y1={146}
              x2={364}
              y2={146}
              stroke="var(--line)"
              strokeWidth="1"
            />
            <text
              x={sLeft}
              y={162}
              textAnchor="start"
              fontSize="9.2"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Régua fiscal anual: Primário atual (s) vs. Estabilizador (s*)
            </text>

            {/* Trilha da régua */}
            <rect
              x={sLeft}
              y={176}
              width={sRight - sLeft}
              height="6"
              rx="3"
              fill="var(--line)"
            />
            {/* Segmento de hiato entre s e s* */}
            <rect
              x={Math.min(currSX, starSX)}
              y={176}
              width={Math.max(2, Math.abs(starSX - currSX))}
              height="6"
              rx="3"
              fill={sim.fiscalGapPct >= 0 ? 'var(--ok)' : 'var(--warn)'}
              fillOpacity="0.7"
            />
            {/* Marca do 0% */}
            <line x1={zeroSX} y1={171} x2={zeroSX} y2={187} stroke="var(--border-strong)" strokeWidth="1.2" />
            <text
              x={zeroSX}
              y={199}
              textAnchor="middle"
              fontSize="8.6"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              0%
            </text>

            {/* Marcador s* (losango) */}
            <polygon
              points={`${starSX},171 ${starSX + 5.5},179 ${starSX},187 ${starSX - 5.5},179`}
              fill="var(--chart-1, #006ba4)"
              stroke="var(--surface)"
              strokeWidth="1.5"
            />
            {/* Marcador s atual (círculo) */}
            <circle
              cx={currSX}
              cy={179}
              r="5.2"
              fill={sim.fiscalGapPct >= 0 ? 'var(--ok)' : 'var(--warn)'}
              stroke="var(--surface)"
              strokeWidth="1.6"
            />

            {/* Rótulos da régua sem colisão */}
            <text
              x={sLeft}
              y={214}
              textAnchor="start"
              fontSize="9.1"
              fontWeight="700"
              fill={sim.fiscalGapPct >= 0 ? 'var(--ok)' : 'var(--warn)'}
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              ● s = {formatSignedPt(primaryBalanceGdpPct, 1)}%
            </text>
            <text
              x={sRight}
              y={214}
              textAnchor="end"
              fontSize="9.1"
              fontWeight="700"
              fill="var(--chart-1, #006ba4)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              ◆ s* = {formatSignedPt(sim.stabilizingPrimaryPct, 2)}% (hiato {formatSignedPt(sim.fiscalGapPct, 2)} p.p.)
            </text>
          </svg>
        </div>
      </div>

      <div className="bfd-diagnosis" aria-live="polite">
        <div className="bfd-diagnosis-tag">Sustentabilidade da dívida · {sim.regimeTag}</div>
        <p>{sim.diagnosis}</p>
      </div>
    </div>
  );
}

export const brazilFiscalDebtLabWidget: WidgetDefinition<BrazilFiscalDebtProps> = {
  id: 'brazil-fiscal-debt-lab',
  bookSlug: 'brasil-moderno',
  kind: 'interactive_lab',
  title: 'Dinâmica da dívida pública brasileira (DBGG/PIB) e superávit estabilizador',
  propsSchema: brazilFiscalDebtPropsSchema,
  defaultProps: BRAZIL_FISCAL_DEBT_DEFAULT_PROPS,
  Component: BrazilFiscalDebtLabComponent,
};

export default brazilFiscalDebtLabWidget;
