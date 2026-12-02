import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const chinaMacroRebalancePropsSchema = z
  .object({
    investmentShare: z.number().min(28).max(46).default(42),
    consumptionGrowth: z.number().min(1).max(9).default(4.5),
    tfpGrowth: z.number().min(0).max(4).default(1.2),
    realInterestRate: z.number().min(0).max(6).default(2.5),
  })
  .strict();

export type ChinaMacroRebalanceProps = z.infer<typeof chinaMacroRebalancePropsSchema>;

export const CHINA_MACRO_REBALANCE_DEFAULT_PROPS: ChinaMacroRebalanceProps = {
  investmentShare: 42,
  consumptionGrowth: 4.5,
  tfpGrowth: 1.2,
  realInterestRate: 2.5,
};

export interface MacroPreset {
  id: 'pre_2020' | 'pro_consumption' | 'balance_sheet_stagnation';
  label: string;
  shortLabel: string;
  params: ChinaMacroRebalanceProps;
}

export const CHINA_MACRO_PRESETS: readonly MacroPreset[] = [
  {
    id: 'pre_2020',
    label: 'Modelo Pré-2020',
    shortLabel: 'Pré-2020',
    params: {
      investmentShare: 44.5,
      consumptionGrowth: 3.2,
      tfpGrowth: 0.8,
      realInterestRate: 2.3,
    },
  },
  {
    id: 'pro_consumption',
    label: 'Ajuste Ordenado Pró-Consumo',
    shortLabel: 'Pró-Consumo',
    params: {
      investmentShare: 34.0,
      consumptionGrowth: 6.6,
      tfpGrowth: 2.0,
      realInterestRate: 2.0,
    },
  },
  {
    id: 'balance_sheet_stagnation',
    label: 'Estagnação por Balanço Patrimonial',
    shortLabel: 'Estagnação',
    params: {
      investmentShare: 30.0,
      consumptionGrowth: 1.4,
      tfpGrowth: 0.5,
      realInterestRate: 3.8,
    },
  },
] as const;

export interface MacroYearPoint {
  year: number;
  gdpGrowth: number;
  debtToGdp: number;
  consumptionShare: number;
  investmentShare: number;
  otherShare: number;
  primaryDeficit: number;
  snowballPp: number;
}

export interface ChinaMacroSimulationResult {
  horizonYears: number;
  series: MacroYearPoint[];
  avgGdpGrowth: number;
  year10Debt: number;
  year15Debt: number;
  year15GdpGrowth: number;
  year15ConsumptionShare: number;
  year15InvestmentShare: number;
  year15OtherShare: number;
  avgRMinusG: number;
  crossoverYear: number | null;
  regimeTag: string;
  diagnosis: string;
}

const BASE_DEBT_TO_GDP = 115.0;
const BASE_CONSUMPTION_SHARE = 39.0;
const BASE_INVESTMENT_SHARE = 42.0;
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

export function simulateChinaMacroRebalance(
  params: ChinaMacroRebalanceProps,
): ChinaMacroSimulationResult {
  const targetInv = clamp(params.investmentShare, 28, 46);
  const gC = clamp(params.consumptionGrowth, 1, 9);
  const gA = clamp(params.tfpGrowth, 0, 4);
  const r = clamp(params.realInterestRate, 0, 6);

  // Ano 0: estado estilizado inicial (I/Y = 42%, C/Y = 39%, dívida ampliada/PIB = 115%)
  const series: MacroYearPoint[] = [
    {
      year: 0,
      gdpGrowth: clamp(
        gA +
          0.112 * (Math.min(BASE_INVESTMENT_SHARE, 36) - 10) +
          0.075 * Math.max(0, targetInv - 36) +
          0.3 * (gC - 3.5) -
          0.35 -
          0.22 * Math.max(0, r - 2.5),
        0.5,
        8.5,
      ),
      debtToGdp: BASE_DEBT_TO_GDP,
      consumptionShare: BASE_CONSUMPTION_SHARE,
      investmentShare: BASE_INVESTMENT_SHARE,
      otherShare: 100 - BASE_CONSUMPTION_SHARE - BASE_INVESTMENT_SHARE,
      primaryDeficit: 0,
      snowballPp: 0,
    },
  ];

  let prevDebt = BASE_DEBT_TO_GDP;
  let prevCons = BASE_CONSUMPTION_SHARE;
  let prevInv = BASE_INVESTMENT_SHARE;
  let crossoverYear: number | null = null;

  for (let t = 1; t <= HORIZON_YEARS; t += 1) {
    // Transição gradual da taxa de investimento até o alvo estrutural escolhido
    const invShare = prevInv + 0.24 * (targetInv - prevInv);
    const excessInv = Math.max(0, invShare - 36);

    // 1. Crescimento real do PIB (g_Y): Solow + retornos decrescentes de investimento excessivo + demanda
    const productiveCapContrib = 0.112 * (Math.min(invShare, 36) - 10);
    // Retornos decrescentes sobre I/Y > 36%: impulso inicial esgota-se com o tempo e piora quando PTF é baixa
    const excessMarginalGain = excessInv * 0.105 * Math.exp(-0.14 * (t - 1));
    const misallocationDrag =
      excessInv * 0.032 * Math.max(0, 1.8 - gA) * (t / HORIZON_YEARS);
    const consumptionPull = (0.4 * (prevCons / 100) + 0.13) * (gC - 3.5);
    const demographicDrag = 0.35 + 0.02 * t;
    const balanceSheetDrag =
      0.22 * Math.max(0, r - 2.5) + 0.0075 * Math.max(0, prevDebt - 135);

    const gdpGrowth = clamp(
      gA +
        productiveCapContrib +
        excessMarginalGain -
        misallocationDrag +
        consumptionPull -
        demographicDrag -
        balanceSheetDrag,
      0.5,
      8.5,
    );

    // 2. Dinâmica da dívida ampliada / PIB: Δb_t = ((r - g_t)/(1 + g_t)) * b_{t-1} + d_t(I/Y)
    const primaryDeficit = clamp(
      1.9 +
        0.68 * Math.max(0, invShare - 34.5) +
        0.42 * Math.max(0, 3.2 - gC) -
        0.32 * Math.max(0, gA - 1.5),
      0.5,
      11.5,
    );

    const snowballPp = ((r - gdpGrowth) / (100 + gdpGrowth)) * prevDebt;
    const debtToGdp = clamp(prevDebt + snowballPp + primaryDeficit, 60, 310);

    // 3. Participação do consumo familiar no PIB (C/Y) respeitando identidade C + I + (G + NX) = Y
    const rawConsShare = prevCons * ((1 + gC / 100) / (1 + gdpGrowth / 100));
    const maxFeasibleCons = Math.min(64, 88 - invShare);
    const consShare = clamp(rawConsShare, 26, maxFeasibleCons);
    const otherShare = Math.max(12, 100 - consShare - invShare);

    if (crossoverYear === null && consShare >= invShare && consShare >= 40.5) {
      crossoverYear = t;
    }

    series.push({
      year: t,
      gdpGrowth,
      debtToGdp,
      consumptionShare: consShare,
      investmentShare: invShare,
      otherShare,
      primaryDeficit,
      snowballPp,
    });

    prevDebt = debtToGdp;
    prevCons = consShare;
    prevInv = invShare;
  }

  const activeYears = series.slice(1);
  const avgGdpGrowth =
    activeYears.reduce((acc, pt) => acc + pt.gdpGrowth, 0) / activeYears.length;
  const avgRMinusG =
    activeYears.reduce((acc, pt) => acc + (r - pt.gdpGrowth), 0) / activeYears.length;

  const year10 = series[10];
  const year15 = series[HORIZON_YEARS];

  let regimeTag: string;
  let diagnosis: string;

  if (year15.debtToGdp <= 125 && year15.consumptionShare >= 46 && avgGdpGrowth >= 4.2) {
    regimeTag = 'Rebalanceamento ordenado pró-consumo';
    diagnosis =
      'Reduzir a taxa de investimento para perto de 34% enquanto o consumo familiar e a Produtividade Total dos Fatores (PTF) aceleram permite que C/Y ultrapasse I/Y de forma sustentável. Como o crescimento real supera os juros reais (r < g) e o déficit extraorçamentário dos LGFVs recua, a razão dívida ampliada/PIB estabiliza ou cede gradualmente.';
  } else if (targetInv >= 40 && gA <= 1.4 && year10.debtToGdp >= 150) {
    regimeTag = 'Sobrealavancagem com retornos decrescentes';
    diagnosis =
      'Insistir em investimento acima de 40% do PIB com PTF baixa reproduz o padrão pré-2020: obras redundantes e socorro imobiliário sustentam algum crescimento nos primeiros anos, mas exigem déficits elevados via LGFVs. O retorno marginal do capital cai, o consumo permanece comprimido e a dívida ampliada/PIB dispara acima de 150% em uma década.';
  } else if (r > avgGdpGrowth + 0.3 && avgGdpGrowth <= 2.8) {
    regimeTag = 'Armadilha de balanço patrimonial (r > g)';
    diagnosis =
      'Com consumo anêmico, PTF estagnada e juros reais elevados (refletindo pressão deflacionária), o crescimento cai abaixo da taxa de juros real (r > g). Mesmo com investimento contido, o efeito bola de neve dos juros faz a dívida/PIB crescer de forma autônoma — o risco de estagnação prolongada debatido na literatura sobre o pós-pico imobiliário (Rogoff & Yang).';
  } else if (year15.debtToGdp >= 175) {
    regimeTag = 'Trajetória fiscal sob estresse elevado';
    diagnosis =
      'A combinação atual de déficit ampliado e diferencial entre juros e crescimento empurra a dívida ampliada/PIB para patamares críticos no horizonte de 15 anos. Sem elevar a produtividade (PTF) nem redirecionar renda para o consumo das famílias, o espaço fiscal dos governos locais se esgota progressivamente.';
  } else {
    regimeTag = 'Transição macroeconômica intermediária';
    diagnosis =
      'A economia avança em ritmo moderado sem ruptura imediata, mas ainda carrega tensões entre a redução gradual do investimento intensivo em capital e o ganho de tração do consumo doméstico. Pequenos deslocamentos na PTF ou nos juros reais determinam se a dívida ampliada/PIB converge ou volta a acelerar.';
  }

  return {
    horizonYears: HORIZON_YEARS,
    series,
    avgGdpGrowth,
    year10Debt: year10.debtToGdp,
    year15Debt: year15.debtToGdp,
    year15GdpGrowth: year15.gdpGrowth,
    year15ConsumptionShare: year15.consumptionShare,
    year15InvestmentShare: year15.investmentShare,
    year15OtherShare: year15.otherShare,
    avgRMinusG,
    crossoverYear,
    regimeTag,
    diagnosis,
  };
}

function isPresetActive(
  current: ChinaMacroRebalanceProps,
  preset: ChinaMacroRebalanceProps,
): boolean {
  return (
    Math.abs(current.investmentShare - preset.investmentShare) < 0.25 &&
    Math.abs(current.consumptionGrowth - preset.consumptionGrowth) < 0.15 &&
    Math.abs(current.tfpGrowth - preset.tfpGrowth) < 0.15 &&
    Math.abs(current.realInterestRate - preset.realInterestRate) < 0.15
  );
}

function ChinaMacroRebalanceLabComponent(props: ChinaMacroRebalanceProps) {
  const uid = useId();
  const [investmentShare, setInvestmentShare] = useState<number>(props.investmentShare);
  const [consumptionGrowth, setConsumptionGrowth] = useState<number>(props.consumptionGrowth);
  const [tfpGrowth, setTfpGrowth] = useState<number>(props.tfpGrowth);
  const [realInterestRate, setRealInterestRate] = useState<number>(props.realInterestRate);

  useEffect(() => {
    setInvestmentShare(props.investmentShare);
  }, [props.investmentShare]);

  useEffect(() => {
    setConsumptionGrowth(props.consumptionGrowth);
  }, [props.consumptionGrowth]);

  useEffect(() => {
    setTfpGrowth(props.tfpGrowth);
  }, [props.tfpGrowth]);

  useEffect(() => {
    setRealInterestRate(props.realInterestRate);
  }, [props.realInterestRate]);

  const currentParams = useMemo<ChinaMacroRebalanceProps>(
    () => ({ investmentShare, consumptionGrowth, tfpGrowth, realInterestRate }),
    [investmentShare, consumptionGrowth, tfpGrowth, realInterestRate],
  );

  const sim = useMemo(() => simulateChinaMacroRebalance(currentParams), [currentParams]);

  const applyPreset = (preset: MacroPreset) => {
    setInvestmentShare(preset.params.investmentShare);
    setConsumptionGrowth(preset.params.consumptionGrowth);
    setTfpGrowth(preset.params.tfpGrowth);
    setRealInterestRate(preset.params.realInterestRate);
  };

  const handleReset = () => {
    setInvestmentShare(props.investmentShare);
    setConsumptionGrowth(props.consumptionGrowth);
    setTfpGrowth(props.tfpGrowth);
    setRealInterestRate(props.realInterestRate);
  };

  // --- Geometria do Painel A (Dívida ampliada/PIB vs. Crescimento real do PIB) ---
  const pALeft = 48;
  const pARight = 330;
  const pATop = 28;
  const pABottom = 186;
  const pAW = pARight - pALeft;
  const pAH = pABottom - pATop;

  const maxDebtRaw = Math.max(...sim.series.map((s) => s.debtToGdp));
  const debtAxisMin = 80;
  const debtAxisMax = Math.max(220, Math.ceil(maxDebtRaw / 20) * 20);
  const gdpAxisMin = 0;
  const gdpAxisMax = 8;

  const mapYearA = (yr: number) => pALeft + (yr / HORIZON_YEARS) * pAW;
  const mapDebtY = (debt: number) =>
    pABottom -
    ((clamp(debt, debtAxisMin, debtAxisMax) - debtAxisMin) / (debtAxisMax - debtAxisMin)) * pAH;
  const mapGdpY = (gdp: number) =>
    pABottom - ((clamp(gdp, gdpAxisMin, gdpAxisMax) - gdpAxisMin) / (gdpAxisMax - gdpAxisMin)) * pAH;

  const debtPath = sim.series
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${mapYearA(pt.year).toFixed(1)} ${mapDebtY(pt.debtToGdp).toFixed(1)}`)
    .join(' ');
  const gdpPath = sim.series
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${mapYearA(pt.year).toFixed(1)} ${mapGdpY(pt.gdpGrowth).toFixed(1)}`)
    .join(' ');

  const debtTicks = [
    debtAxisMin,
    Math.round(debtAxisMin + (debtAxisMax - debtAxisMin) * 0.333),
    Math.round(debtAxisMin + (debtAxisMax - debtAxisMin) * 0.667),
    debtAxisMax,
  ];
  const stress150Y = mapDebtY(150);
  const year10X = mapYearA(10);
  const year10DebtY = mapDebtY(sim.year10Debt);
  const endDebtY = mapDebtY(sim.year15Debt);
  const endGdpY = mapGdpY(sim.year15GdpGrowth);
  const labelsCloseA = Math.abs(endDebtY - endGdpY) < 16;

  // --- Geometria do Painel B (Decomposição estrutural C/Y vs. I/Y) ---
  const pBLeft = 46;
  const pBRight = 344;
  const pBTop = 28;
  const pBBottom = 186;
  const pBW = pBRight - pBLeft;
  const pBH = pBBottom - pBTop;

  const shareMin = 24;
  const shareMax = 64;

  const mapYearB = (yr: number) => pBLeft + (yr / HORIZON_YEARS) * pBW;
  const mapShareY = (share: number) =>
    pBBottom - ((clamp(share, shareMin, shareMax) - shareMin) / (shareMax - shareMin)) * pBH;

  const consPath = sim.series
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapYearB(pt.year).toFixed(1)} ${mapShareY(pt.consumptionShare).toFixed(1)}`,
    )
    .join(' ');
  const consAreaPath = `${consPath} L ${mapYearB(HORIZON_YEARS).toFixed(1)} ${pBBottom.toFixed(1)} L ${mapYearB(0).toFixed(1)} ${pBBottom.toFixed(1)} Z`;

  const invPath = sim.series
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapYearB(pt.year).toFixed(1)} ${mapShareY(pt.investmentShare).toFixed(1)}`,
    )
    .join(' ');

  const thresh36Y = mapShareY(36);
  const endConsY = mapShareY(sim.year15ConsumptionShare);
  const endInvY = mapShareY(sim.year15InvestmentShare);
  const labelsCloseB = Math.abs(endConsY - endInvY) < 16;
  const crossPt = sim.crossoverYear !== null ? sim.series[sim.crossoverYear] : null;

  return (
    <div
      className="cmr-root"
      role="region"
      aria-label="Laboratório interativo de rebalanceamento macroeconômico da China em 15 anos"
    >
      <style>{`
        .cmr-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .cmr-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .cmr-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
        }
        .cmr-btn {
          min-height: 38px;
          padding: 0.35rem 0.72rem;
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
        .cmr-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .cmr-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .cmr-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .cmr-btn--reset:hover {
          color: var(--ink);
        }
        .cmr-btn:focus-visible,
        .cmr-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .cmr-controls-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.8rem 1.4rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .cmr-control {
          min-width: 0;
        }
        .cmr-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.5rem;
          margin-bottom: 0.2rem;
        }
        .cmr-label {
          font-size: 0.82rem;
          font-weight: 600;
          color: var(--ink);
        }
        .cmr-control-hint {
          font-size: 0.71rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.3;
        }
        .cmr-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.08rem 0.46rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .cmr-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .cmr-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.5rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .cmr-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.55rem 0.65rem;
          min-width: 0;
        }
        .cmr-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .cmr-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.03rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .cmr-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .cmr-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .cmr-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.15rem;
          line-height: 1.25;
        }
        .cmr-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .cmr-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.65rem 0.7rem 0.55rem;
          min-width: 0;
        }
        .cmr-panel-title {
          font-size: 0.78rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.18rem;
          line-height: 1.3;
        }
        .cmr-panel-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin: 0 0 0.35rem;
          line-height: 1.3;
        }
        .cmr-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .cmr-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.65rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .cmr-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.2rem;
        }
        .cmr-diagnosis p {
          margin: 0;
        }
        @media (max-width: 740px) {
          .cmr-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .cmr-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .cmr-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.7rem;
          }
          .cmr-btn {
            min-height: 44px;
            padding: 0.45rem 0.8rem;
          }
          .cmr-range {
            height: 36px;
          }
        }
      `}</style>

      <div className="cmr-header">
        <div className="cmr-presets" role="group" aria-label="Cenários macroeconômicos de referência">
          {CHINA_MACRO_PRESETS.map((preset) => {
            const active = isPresetActive(currentParams, preset.params);
            return (
              <button
                key={preset.id}
                type="button"
                className="cmr-btn"
                data-active={active}
                aria-pressed={active}
                onClick={() => applyPreset(preset)}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
        <button type="button" className="cmr-btn cmr-btn--reset" onClick={handleReset}>
          Resetar
        </button>
      </div>

      <div className="cmr-controls-grid">
        <div className="cmr-control">
          <div className="cmr-control-top">
            <label className="cmr-label" htmlFor={`${uid}-inv`}>
              Alvo de investimento sobre o PIB (I/Y)
            </label>
            <span className="cmr-pill">{formatPt(investmentShare, 1)}%</span>
          </div>
          <input
            id={`${uid}-inv`}
            className="cmr-range"
            type="range"
            min={28}
            max={46}
            step={0.5}
            value={investmentShare}
            onChange={(e) => setInvestmentShare(Number(e.target.value))}
          />
          <div className="cmr-control-hint">
            Acima de 36%, obras adicionais e imóveis sofrem retornos decrescentes e ampliam dívida local.
          </div>
        </div>

        <div className="cmr-control">
          <div className="cmr-control-top">
            <label className="cmr-label" htmlFor={`${uid}-cons`}>
              Crescimento real do consumo familiar (gC)
            </label>
            <span className="cmr-pill">{formatPt(consumptionGrowth, 1)}% a.a.</span>
          </div>
          <input
            id={`${uid}-cons`}
            className="cmr-range"
            type="range"
            min={1}
            max={9}
            step={0.1}
            value={consumptionGrowth}
            onChange={(e) => setConsumptionGrowth(Number(e.target.value))}
          />
          <div className="cmr-control-hint">
            Demanda doméstica das famílias (impulsionada por renda disponível e rede de proteção social).
          </div>
        </div>

        <div className="cmr-control">
          <div className="cmr-control-top">
            <label className="cmr-label" htmlFor={`${uid}-tfp`}>
              Crescimento da PTF (gA)
            </label>
            <span className="cmr-pill">{formatPt(tfpGrowth, 1)}% a.a.</span>
          </div>
          <input
            id={`${uid}-tfp`}
            className="cmr-range"
            type="range"
            min={0}
            max={4}
            step={0.1}
            value={tfpGrowth}
            onChange={(e) => setTfpGrowth(Number(e.target.value))}
          />
          <div className="cmr-control-hint">
            Eficiência alocativa, inovação tecnológica e ganhos de produtividade fora do acúmulo puro de capital.
          </div>
        </div>

        <div className="cmr-control">
          <div className="cmr-control-top">
            <label className="cmr-label" htmlFor={`${uid}-rate`}>
              Juros reais efetivos (r)
            </label>
            <span className="cmr-pill">{formatPt(realInterestRate, 1)}% a.a.</span>
          </div>
          <input
            id={`${uid}-rate`}
            className="cmr-range"
            type="range"
            min={0}
            max={6}
            step={0.1}
            value={realInterestRate}
            onChange={(e) => setRealInterestRate(Number(e.target.value))}
          />
          <div className="cmr-control-hint">
            Custo real da dívida (juro nominal menos inflação); pressões deflacionárias elevam r.
          </div>
        </div>
      </div>

      <div className="cmr-metrics" aria-live="polite">
        <div className="cmr-metric">
          <div className="cmr-metric-label">PIB real (média 15 anos)</div>
          <div
            className="cmr-metric-value"
            data-tone={sim.avgGdpGrowth >= 4.4 ? 'ok' : sim.avgGdpGrowth <= 2.5 ? 'warn' : undefined}
          >
            {formatPt(sim.avgGdpGrowth, 1)}% a.a.
          </div>
          <div className="cmr-metric-sub">Ano 15: {formatPt(sim.year15GdpGrowth, 1)}% a.a.</div>
        </div>

        <div className="cmr-metric">
          <div className="cmr-metric-label">Dívida ampliada (Ano 10)</div>
          <div
            className="cmr-metric-value"
            data-tone={sim.year10Debt >= 150 ? 'warn' : sim.year10Debt <= 122 ? 'ok' : undefined}
          >
            {formatPt(sim.year10Debt, 1)}%
          </div>
          <div className="cmr-metric-sub">
            Ano 15: {formatPt(sim.year15Debt, 1)}% ({formatSignedPt(sim.year15Debt - BASE_DEBT_TO_GDP, 1)} p.p.)
          </div>
        </div>

        <div className="cmr-metric">
          <div className="cmr-metric-label">Consumo / PIB (Ano 15)</div>
          <div
            className="cmr-metric-value"
            data-tone={
              sim.year15ConsumptionShare >= 46
                ? 'ok'
                : sim.year15ConsumptionShare < 40
                  ? 'warn'
                  : undefined
            }
          >
            {formatPt(sim.year15ConsumptionShare, 1)}%
          </div>
          <div className="cmr-metric-sub">
            {sim.crossoverYear !== null
              ? `Ultrapassa I/Y no Ano ${sim.crossoverYear}`
              : `Partida: ${formatPt(BASE_CONSUMPTION_SHARE, 1)}% do PIB`}
          </div>
        </div>

        <div className="cmr-metric">
          <div className="cmr-metric-label">Diferencial (r − g) médio</div>
          <div
            className="cmr-metric-value"
            data-tone={sim.avgRMinusG > 0.2 ? 'warn' : sim.avgRMinusG <= -1.2 ? 'ok' : undefined}
          >
            {formatSignedPt(sim.avgRMinusG, 1)} p.p.
          </div>
          <div className="cmr-metric-sub">
            {sim.avgRMinusG > 0.2 ? 'Bola de neve de juros' : 'Crescimento absorve juros'}
          </div>
        </div>
      </div>

      <div className="cmr-viz-grid">
        {/* Painel A: Trajetória Dívida Ampliada/PIB vs. Crescimento Real do PIB */}
        <div className="cmr-panel">
          <h4 className="cmr-panel-title">① Dívida ampliada/PIB vs. Crescimento real do PIB</h4>
          <p className="cmr-panel-sub">
            Trajetória em 15 anos: linha contínua = dívida (eixo esq.) · tracejada = PIB real (eixo dir.).
          </p>
          <svg
            className="cmr-svg"
            viewBox="0 0 380 232"
            role="img"
            aria-label={`Projeção de 15 anos: dívida ampliada sobre o PIB parte de 115 por cento, chega a ${formatPt(sim.year10Debt, 1)} por cento no Ano 10 e a ${formatPt(sim.year15Debt, 1)} por cento no Ano 15; crescimento médio do PIB real de ${formatPt(sim.avgGdpGrowth, 1)} por cento ao ano.`}
          >
            {/* Zona de estresse fiscal acima de 150% */}
            {stress150Y > pATop && (
              <rect
                x={pALeft}
                y={pATop}
                width={pAW}
                height={Math.max(0, stress150Y - pATop)}
                fill="var(--warn)"
                fillOpacity="0.07"
              />
            )}

            {/* Grade horizontal (alinhada ao eixo da dívida) */}
            {debtTicks.map((tick) => {
              const ty = mapDebtY(tick);
              return (
                <g key={`dt-${tick}`}>
                  <line
                    x1={pALeft}
                    y1={ty}
                    x2={pARight}
                    y2={ty}
                    stroke="var(--line)"
                    strokeWidth="1"
                  />
                  <text
                    x={pALeft - 6}
                    y={ty + 3.5}
                    textAnchor="end"
                    fontSize="9.6"
                    fill="var(--chart-2, #b85000)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}%
                  </text>
                </g>
              );
            })}

            {/* Ticks do eixo direito (PIB real 0% a 8%) */}
            {[0, 2, 4, 6, 8].map((tick) => {
              const ty = mapGdpY(tick);
              return (
                <text
                  key={`gt-${tick}`}
                  x={pARight + 7}
                  y={ty + 3.5}
                  textAnchor="start"
                  fontSize="9.6"
                  fill="var(--chart-1, #006ba4)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {tick}%
                </text>
              );
            })}

            {/* Linha de referência de estresse 150% */}
            <line
              x1={pALeft}
              y1={stress150Y}
              x2={pARight}
              y2={stress150Y}
              stroke="var(--warn)"
              strokeOpacity="0.65"
              strokeWidth="1.1"
              strokeDasharray="3 3"
            />

            {/* Marcador vertical do Ano 10 */}
            <line
              x1={year10X}
              y1={pATop}
              x2={year10X}
              y2={pABottom}
              stroke="var(--border-strong)"
              strokeOpacity="0.55"
              strokeWidth="1"
              strokeDasharray="2 2"
            />
            <text
              x={year10X}
              y={pATop - 7}
              textAnchor="middle"
              fontSize="9.2"
              fontWeight="700"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Ano 10: {formatPt(sim.year10Debt, 0)}%
            </text>

            {/* Eixos */}
            <line
              x1={pALeft}
              y1={pABottom}
              x2={pARight}
              y2={pABottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />
            <line
              x1={pALeft}
              y1={pATop}
              x2={pALeft}
              y2={pABottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />
            <line
              x1={pARight}
              y1={pATop}
              x2={pARight}
              y2={pABottom}
              stroke="var(--border-strong)"
              strokeWidth="1.1"
            />

            {/* Ticks do eixo X (Anos) */}
            {[0, 5, 10, 15].map((yr) => {
              const tx = mapYearA(yr);
              return (
                <text
                  key={`xa-${yr}`}
                  x={tx}
                  y={pABottom + 14}
                  textAnchor="middle"
                  fontSize="9.8"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  Ano {yr}
                </text>
              );
            })}

            {/* Curva 1: Dívida ampliada / PIB (contínua + círculos) */}
            <path
              d={debtPath}
              fill="none"
              stroke="var(--chart-2, #b85000)"
              strokeWidth="2.5"
              strokeLinejoin="round"
            />
            {[0, 5, 10, 15].map((yr) => {
              const pt = sim.series[yr];
              return (
                <circle
                  key={`dc-${yr}`}
                  cx={mapYearA(yr)}
                  cy={mapDebtY(pt.debtToGdp)}
                  r={yr === 10 || yr === 15 ? 4 : 3.2}
                  fill="var(--surface)"
                  stroke="var(--chart-2, #b85000)"
                  strokeWidth="2"
                />
              );
            })}

            {/* Curva 2: Crescimento real do PIB (tracejada + losangos) */}
            <path
              d={gdpPath}
              fill="none"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="2.2"
              strokeDasharray="6 3"
              strokeLinejoin="round"
            />
            {[0, 5, 10, 15].map((yr) => {
              const pt = sim.series[yr];
              const cx = mapYearA(yr);
              const cy = mapGdpY(pt.gdpGrowth);
              return (
                <polygon
                  key={`gd-${yr}`}
                  points={`${cx},${cy - 4} ${cx + 4},${cy} ${cx},${cy + 4} ${cx - 4},${cy}`}
                  fill="var(--surface)"
                  stroke="var(--chart-1, #006ba4)"
                  strokeWidth="1.8"
                />
              );
            })}

            {/* Rótulo direto no Ano 10 para dívida (ponto-chave do predict_prompt) */}
            <circle
              cx={year10X}
              cy={year10DebtY}
              r="3.2"
              fill="var(--chart-2, #b85000)"
            />

            {/* Rótulo do limiar de estresse (150%) com fundo var(--paper) sem cruzar curvas */}
            {(() => {
              const earlyGdpY =
                sim.series
                  .slice(0, 6)
                  .reduce((acc, pt) => acc + mapGdpY(pt.gdpGrowth), 0) / 6;
              const placeAbove =
                earlyGdpY > stress150Y - 2 && earlyGdpY < stress150Y + 20 && stress150Y - 16 >= pATop + 2;
              const boxW = 114;
              const boxH = 13;
              const boxX = pALeft + 4;
              const boxY = clamp(
                placeAbove ? stress150Y - boxH - 2 : stress150Y + 3,
                pATop + 2,
                pABottom - boxH - 2,
              );
              return (
                <g>
                  <rect
                    x={boxX}
                    y={boxY}
                    width={boxW}
                    height={boxH}
                    rx="3"
                    fill="var(--paper)"
                    fillOpacity="0.92"
                  />
                  <text
                    x={boxX + 4}
                    y={boxY + 9.5}
                    fontSize="8.6"
                    fontWeight="600"
                    fill="var(--warn)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    Limiar de estresse (150%)
                  </text>
                </g>
              );
            })()}

            {/* Rótulos diretos integrados no fim das curvas (zero split-attention) */}
            <text
              x={pARight - 6}
              y={clamp(
                labelsCloseA && endDebtY <= endGdpY ? endDebtY - 12 : endDebtY - 8,
                pATop + 12,
                pABottom - 14,
              )}
              textAnchor="end"
              fontSize="9.8"
              fontWeight="700"
              fill="var(--chart-2, #b85000)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Dívida: {formatPt(sim.year15Debt, 0)}%
            </text>
            <text
              x={pARight - 6}
              y={clamp(
                labelsCloseA && endGdpY >= endDebtY ? endGdpY + 15 : endGdpY + 13,
                pATop + 14,
                pABottom - 5,
              )}
              textAnchor="end"
              fontSize="9.8"
              fontWeight="700"
              fill="var(--chart-1, #006ba4)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              PIB: {formatPt(sim.year15GdpGrowth, 1)}%
            </text>

            {/* Rótulos dos eixos */}
            <text
              x={13}
              y={(pATop + pABottom) / 2}
              textAnchor="middle"
              fontSize="9.8"
              fontWeight="600"
              fill="var(--chart-2, #b85000)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 13 ${(pATop + pABottom) / 2})`}
            >
              Dívida ampliada / PIB
            </text>
            <text
              x={367}
              y={(pATop + pABottom) / 2}
              textAnchor="middle"
              fontSize="9.8"
              fontWeight="600"
              fill="var(--chart-1, #006ba4)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(90 367 ${(pATop + pABottom) / 2})`}
            >
              Crescimento do PIB
            </text>
            <text
              x={(pALeft + pARight) / 2}
              y={222}
              textAnchor="middle"
              fontSize="9.8"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Equação: Δbₜ = (r − gₜ)·bₜ₋₁ + dₜ(I/Y) · Partida: 115% (incl. LGFVs)
            </text>
          </svg>
        </div>

        {/* Painel B: Decomposição Estrutural C/Y vs. I/Y */}
        <div className="cmr-panel">
          <h4 className="cmr-panel-title">② Rebalanceamento estrutural: C/Y vs. I/Y</h4>
          <p className="cmr-panel-sub">
            Participação no PIB (%): consumo familiar (contínua) vs. investimento (tracejada).
          </p>
          <svg
            className="cmr-svg"
            viewBox="0 0 380 232"
            role="img"
            aria-label={`Decomposição da demanda em 15 anos: consumo familiar vai de 39 por cento para ${formatPt(sim.year15ConsumptionShare, 1)} por cento do PIB, enquanto investimento vai de 42 por cento para ${formatPt(sim.year15InvestmentShare, 1)} por cento do PIB.`}
          >
            {/* Faixa de retornos decrescentes de investimento (I/Y > 36%) */}
            <rect
              x={pBLeft}
              y={pBTop}
              width={pBW}
              height={Math.max(0, thresh36Y - pBTop)}
              fill="var(--warn)"
              fillOpacity="0.06"
            />

            {/* Grade horizontal */}
            {[24, 34, 44, 54, 64].map((tick) => {
              const ty = mapShareY(tick);
              return (
                <g key={`sb-${tick}`}>
                  <line
                    x1={pBLeft}
                    y1={ty}
                    x2={pBRight}
                    y2={ty}
                    stroke="var(--line)"
                    strokeWidth="1"
                  />
                  <text
                    x={pBLeft - 6}
                    y={ty + 3.5}
                    textAnchor="end"
                    fontSize="9.6"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}%
                  </text>
                </g>
              );
            })}

            {/* Linha de referência 36% (limiar de retornos decrescentes) */}
            <line
              x1={pBLeft}
              y1={thresh36Y}
              x2={pBRight}
              y2={thresh36Y}
              stroke="var(--warn)"
              strokeOpacity="0.65"
              strokeWidth="1.1"
              strokeDasharray="3 3"
            />

            {/* Eixos */}
            <line
              x1={pBLeft}
              y1={pBBottom}
              x2={pBRight}
              y2={pBBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />
            <line
              x1={pBLeft}
              y1={pBTop}
              x2={pBLeft}
              y2={pBBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />

            {/* Ticks do eixo X */}
            {[0, 5, 10, 15].map((yr) => (
              <text
                key={`xb-${yr}`}
                x={mapYearB(yr)}
                y={pBBottom + 14}
                textAnchor="middle"
                fontSize="9.8"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                Ano {yr}
              </text>
            ))}

            {/* Área translúcida sob consumo familiar */}
            <path d={consAreaPath} fill="var(--chart-3, #007556)" fillOpacity="0.11" />

            {/* Curva de Investimento I/Y (tracejada + quadrados) */}
            <path
              d={invPath}
              fill="none"
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth="2.2"
              strokeDasharray="6 3"
              strokeLinejoin="round"
            />
            {[0, 5, 10, 15].map((yr) => {
              const pt = sim.series[yr];
              const cx = mapYearB(yr);
              const cy = mapShareY(pt.investmentShare);
              return (
                <rect
                  key={`isq-${yr}`}
                  x={cx - 3.3}
                  y={cy - 3.3}
                  width="6.6"
                  height="6.6"
                  fill="var(--surface)"
                  stroke="var(--chart-4, #9c3a70)"
                  strokeWidth="1.8"
                />
              );
            })}

            {/* Curva de Consumo C/Y (contínua + círculos) */}
            <path
              d={consPath}
              fill="none"
              stroke="var(--chart-3, #007556)"
              strokeWidth="2.5"
              strokeLinejoin="round"
            />
            {[0, 5, 10, 15].map((yr) => {
              const pt = sim.series[yr];
              return (
                <circle
                  key={`cc-${yr}`}
                  cx={mapYearB(yr)}
                  cy={mapShareY(pt.consumptionShare)}
                  r={yr === 15 ? 4 : 3.2}
                  fill="var(--surface)"
                  stroke="var(--chart-3, #007556)"
                  strokeWidth="2"
                />
              );
            })}

            {/* Marcador de cruzamento quando C/Y ultrapassa I/Y */}
            {crossPt && (
              <g>
                <circle
                  cx={mapYearB(crossPt.year)}
                  cy={mapShareY(crossPt.consumptionShare)}
                  r="5.5"
                  fill="var(--ok)"
                  fillOpacity="0.22"
                  stroke="var(--ok)"
                  strokeWidth="1.5"
                />
                <text
                  x={clamp(mapYearB(crossPt.year), pBLeft + 52, pBRight - 66)}
                  y={pBTop + 13}
                  textAnchor="middle"
                  fontSize="9.3"
                  fontWeight="700"
                  fill="var(--ok)"
                  fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                >
                  C/Y &gt; I/Y no Ano {crossPt.year}
                </text>
              </g>
            )}

            {/* Rótulo do limiar I/Y = 36% posicionado abaixo da linha com fundo var(--paper) */}
            <g>
              <rect
                x={pBLeft + 4}
                y={thresh36Y + 3}
                width="82"
                height="13"
                rx="3"
                fill="var(--paper)"
                fillOpacity="0.92"
              />
              <text
                x={pBLeft + 8}
                y={thresh36Y + 12.5}
                fontSize="8.6"
                fontWeight="600"
                fill="var(--warn)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Limiar I/Y = 36%
              </text>
            </g>

            {/* Rótulos diretos no final das séries */}
            <text
              x={pBRight - 4}
              y={clamp(
                labelsCloseB && endConsY <= endInvY ? endConsY - 12 : endConsY - 8,
                pBTop + 14,
                pBBottom - 14,
              )}
              textAnchor="end"
              fontSize="9.8"
              fontWeight="700"
              fill="var(--chart-3, #007556)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              C/Y: {formatPt(sim.year15ConsumptionShare, 1)}%
            </text>
            <text
              x={pBRight - 4}
              y={clamp(
                labelsCloseB && endInvY >= endConsY ? endInvY + 15 : endInvY + 13,
                pBTop + 14,
                pBBottom - 5,
              )}
              textAnchor="end"
              fontSize="9.8"
              fontWeight="700"
              fill="var(--chart-4, #9c3a70)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              I/Y: {formatPt(sim.year15InvestmentShare, 1)}%
            </text>

            {/* Rótulo do eixo Y e nota de fechamento contábil */}
            <text
              x={13}
              y={(pBTop + pBBottom) / 2}
              textAnchor="middle"
              fontSize="9.8"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 13 ${(pBTop + pBBottom) / 2})`}
            >
              Participação no PIB (%)
            </text>
            <text
              x={(pBLeft + pBRight) / 2}
              y={222}
              textAnchor="middle"
              fontSize="9.8"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Saldo G + NX no Ano 15: {formatPt(sim.year15OtherShare, 1)}% do PIB (C + I + G + NX = 100%)
            </text>
          </svg>
        </div>
      </div>

      <div className="cmr-diagnosis" aria-live="polite">
        <div className="cmr-diagnosis-tag">Diagnóstico macroeconômico · {sim.regimeTag}</div>
        <p>{sim.diagnosis}</p>
      </div>
    </div>
  );
}

export const chinaMacroRebalanceLabWidget: WidgetDefinition<ChinaMacroRebalanceProps> = {
  id: 'china-macro-rebalance-lab',
  bookSlug: 'china-moderna',
  kind: 'interactive_lab',
  title: 'Rebalanceamento macroeconômico, investimento e dinâmica da dívida ampliada',
  propsSchema: chinaMacroRebalancePropsSchema,
  defaultProps: CHINA_MACRO_REBALANCE_DEFAULT_PROPS,
  Component: ChinaMacroRebalanceLabComponent,
};

export default chinaMacroRebalanceLabWidget;
