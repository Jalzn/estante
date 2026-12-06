import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const brazilTaxRegimeSchema = z.enum([
  'status_quo',
  'dual_vat_cashback',
  'progressive_ir',
]);
export type BrazilTaxRegime = z.infer<typeof brazilTaxRegimeSchema>;

export const brazilInequalityTaxPropsSchema = z
  .object({
    regime: brazilTaxRegimeSchema.default('status_quo'),
    indirectTaxSharePct: z.number().min(20).max(65).default(48),
    cashbackTargetPct: z.number().min(0).max(100).default(0),
    topIncomeEffectiveRatePct: z.number().min(5).max(35).default(12),
  })
  .strict();

export type BrazilInequalityTaxProps = z.infer<typeof brazilInequalityTaxPropsSchema>;

export const BRAZIL_INEQUALITY_TAX_DEFAULT_PROPS: BrazilInequalityTaxProps = {
  regime: 'status_quo',
  indirectTaxSharePct: 48,
  cashbackTargetPct: 0,
  topIncomeEffectiveRatePct: 12,
};

export interface TaxRegimePreset {
  id: BrazilTaxRegime;
  label: string;
  shortLabel: string;
  params: BrazilInequalityTaxProps;
}

export const BRAZIL_TAX_PRESETS: readonly TaxRegimePreset[] = [
  {
    id: 'status_quo',
    label: 'Sistema Atual (Alta Regressividade)',
    shortLabel: 'Sistema Atual',
    params: {
      regime: 'status_quo',
      indirectTaxSharePct: 48,
      cashbackTargetPct: 0,
      topIncomeEffectiveRatePct: 12,
    },
  },
  {
    id: 'dual_vat_cashback',
    label: 'EC 132: IVA Dual + Cashback',
    shortLabel: 'EC 132 + Cashback',
    params: {
      regime: 'dual_vat_cashback',
      indirectTaxSharePct: 42,
      cashbackTargetPct: 70,
      topIncomeEffectiveRatePct: 14,
    },
  },
  {
    id: 'progressive_ir',
    label: 'Reforma Progressiva na Renda',
    shortLabel: 'Reforma Progressiva',
    params: {
      regime: 'progressive_ir',
      indirectTaxSharePct: 30,
      cashbackTargetPct: 60,
      topIncomeEffectiveRatePct: 26,
    },
  },
] as const;

export interface DecileTaxRow {
  decile: number;
  label: string;
  grossSharePct: number;
  netSharePct: number;
  netIndirectRatePct: number;
  directRatePct: number;
  cashbackReliefPct: number;
  effectiveTaxRatePct: number;
}

export interface LorenzPoint {
  popShare: number;
  incomeShare: number;
}

export interface BrazilTaxSimulationResult {
  deciles: DecileTaxRow[];
  giniPreTax: number;
  giniPostTax: number;
  giniDeltaPp: number;
  ratioD10D1Pre: number;
  ratioD10D1Post: number;
  aggregateTaxLoadPct: number;
  d1EffectiveRatePct: number;
  d10EffectiveRatePct: number;
  progressivityGapPp: number;
  lorenzPre: LorenzPoint[];
  lorenzPost: LorenzPoint[];
  regimeTag: string;
  diagnosis: string;
}

// Distribuição estilizada calibrada à PNAD Contínua / IPEA (soma = 100%, Gini pré ≈ 0,519)
const GROSS_DECILE_SHARES: readonly number[] = [
  1.0, 2.1, 3.1, 4.1, 5.3, 6.7, 8.6, 11.4, 16.5, 41.2,
];

// Propensão média ao consumo tributado por décimo (calibrada à POF/IBGE)
const CONSUMPTION_PROPENSITY: readonly number[] = [
  0.98, 0.95, 0.92, 0.89, 0.85, 0.81, 0.76, 0.70, 0.62, 0.42,
];

// Perfil de incidência relativa da cesta de consumo conforme o regime
const BASKET_MULTIPLIER: Record<BrazilTaxRegime, readonly number[]> = {
  status_quo: [1.06, 1.04, 1.03, 1.02, 1.01, 1.0, 0.99, 0.98, 0.96, 0.93],
  dual_vat_cashback: [0.88, 0.92, 0.96, 0.99, 1.0, 1.01, 1.02, 1.03, 1.04, 1.06],
  progressive_ir: [0.9, 0.93, 0.96, 0.99, 1.0, 1.01, 1.02, 1.03, 1.04, 1.05],
};

// Elegibilidade focalizada ao cashback (Cadastro Único concentrado nos décimos inferiores)
const CASHBACK_ELIGIBILITY: readonly number[] = [
  1.0, 0.85, 0.5, 0.2, 0.05, 0, 0, 0, 0, 0,
];

// Contribuições previdenciárias e folha (teto do INSS atenua alíquota efetiva em D10)
const PAYROLL_BASE: readonly number[] = [
  0.032, 0.042, 0.054, 0.068, 0.08, 0.088, 0.094, 0.096, 0.088, 0.044,
];

// Base do Imposto de Renda e tributação patrimonial/lucros por décimo (D10 = 12% no status quo)
const IR_BASE: readonly number[] = [
  0.0, 0.0, 0.0, 0.002, 0.006, 0.014, 0.028, 0.05, 0.082, 0.12,
];

const BASE_TOTAL_TAX_LOAD = 0.325;

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function formatPt(value: number, digits = 1): string {
  return value.toFixed(digits).replace('.', ',');
}

function formatSignedPt(value: number, digits = 1): string {
  const threshold = Math.pow(10, -(digits + 1));
  const prefix = value > threshold ? '+' : value < -threshold ? '−' : '';
  return `${prefix}${Math.abs(value).toFixed(digits).replace('.', ',')}`;
}

function computeLorenzAndGini(shares: readonly number[]): {
  lorenz: LorenzPoint[];
  gini: number;
} {
  const total = shares.reduce((acc, v) => acc + v, 0);
  const safeTotal = Math.max(1e-9, total);
  const n = shares.length;
  const step = 1 / n;

  const lorenz: LorenzPoint[] = [{ popShare: 0, incomeShare: 0 }];
  let cumIncome = 0;
  let areaUnderLorenz = 0;

  for (let i = 0; i < n; i += 1) {
    const prevY = cumIncome;
    cumIncome += shares[i] / safeTotal;
    const popShare = (i + 1) * step;
    areaUnderLorenz += (step * (prevY + cumIncome)) / 2;
    lorenz.push({ popShare, incomeShare: cumIncome });
  }

  const gini = clamp(1 - 2 * areaUnderLorenz, 0, 1);
  return { lorenz, gini };
}

export function simulateBrazilTaxIncidence(
  params: BrazilInequalityTaxProps,
): BrazilTaxSimulationResult {
  const indirectShare = clamp(params.indirectTaxSharePct, 20, 65);
  const cashbackTarget = clamp(params.cashbackTargetPct, 0, 100);
  const topIrPct = clamp(params.topIncomeEffectiveRatePct, 5, 35);
  const basket = BASKET_MULTIPLIER[params.regime];

  const targetIndirectLoad = BASE_TOTAL_TAX_LOAD * (indirectShare / 100);
  const weightedCons = GROSS_DECILE_SHARES.reduce(
    (acc, share, idx) => acc + (share / 100) * CONSUMPTION_PROPENSITY[idx] * basket[idx],
    0,
  );

  const payrollScale = clamp((100 - indirectShare) / 52, 0.82, 1.18);
  const topIr = topIrPct / 100;
  const irScale = topIr / 0.12;

  const rawNetIncomes: number[] = [];
  const tempRows: Omit<DecileTaxRow, 'netSharePct'>[] = [];
  let totalTaxCollected = 0;

  for (let i = 0; i < 10; i += 1) {
    const grossShare = GROSS_DECILE_SHARES[i];
    const grossIndirectRate =
      (targetIndirectLoad * CONSUMPTION_PROPENSITY[i] * basket[i]) / Math.max(1e-9, weightedCons);
    const cashbackRelief =
      grossIndirectRate * 0.72 * (cashbackTarget / 100) * CASHBACK_ELIGIBILITY[i];
    const netIndirectRate = Math.max(0, grossIndirectRate - cashbackRelief);

    const payrollRate = PAYROLL_BASE[i] * payrollScale;
    let irRate: number;
    if (i === 9) {
      irRate = topIr;
    } else if (i === 8) {
      irRate = IR_BASE[i] * (0.55 + 0.45 * irScale);
    } else {
      irRate = IR_BASE[i] * (0.75 + 0.25 * irScale);
    }

    const directRate = payrollRate + irRate;
    const effectiveRate = clamp(netIndirectRate + directRate, 0.01, 0.62);
    const netIncome = grossShare * (1 - effectiveRate);

    totalTaxCollected += grossShare * effectiveRate;
    rawNetIncomes.push(netIncome);
    tempRows.push({
      decile: i + 1,
      label: `D${i + 1}`,
      grossSharePct: grossShare,
      netIndirectRatePct: netIndirectRate * 100,
      directRatePct: directRate * 100,
      cashbackReliefPct: cashbackRelief * 100,
      effectiveTaxRatePct: effectiveRate * 100,
    });
  }

  const totalNet = rawNetIncomes.reduce((acc, v) => acc + v, 0);
  const deciles: DecileTaxRow[] = tempRows.map((row, idx) => ({
    ...row,
    netSharePct: (rawNetIncomes[idx] / Math.max(1e-9, totalNet)) * 100,
  }));

  const preStats = computeLorenzAndGini(GROSS_DECILE_SHARES);
  const postStats = computeLorenzAndGini(rawNetIncomes);

  const giniDeltaPp = (postStats.gini - preStats.gini) * 100;
  const ratioD10D1Pre = GROSS_DECILE_SHARES[9] / GROSS_DECILE_SHARES[0];
  const ratioD10D1Post = rawNetIncomes[9] / Math.max(1e-9, rawNetIncomes[0]);

  const d1EffectiveRatePct = deciles[0].effectiveTaxRatePct;
  const d10EffectiveRatePct = deciles[9].effectiveTaxRatePct;
  const progressivityGapPp = d10EffectiveRatePct - d1EffectiveRatePct;

  let regimeTag: string;
  let diagnosis: string;

  if (giniDeltaPp > 0.15) {
    regimeTag = 'Sistema regressivo (eleva a concentração)';
    diagnosis =
      'Como o peso dos tributos indiretos sobre o consumo supera a progressividade do imposto de renda no topo, os 10% mais pobres entregam parcela maior da própria renda do que os 10% mais ricos. O resultado é o paradoxo distributivo brasileiro: a tributação isolada empurra a Curva de Lorenz para fora e eleva o Gini pós-tributos.';
  } else if (giniDeltaPp >= -1.2) {
    regimeTag = 'Incidência quase neutra';
    diagnosis =
      'A redução parcial da carga indireta ou o uso moderado de devolução focalizada alivia a base da pirâmide, anulando a regressividade clássica. Ainda assim, como a alíquota efetiva sobre altas rendas e lucros permanece contida, o efeito líquido sobre o coeficiente de Gini continua tímido.';
  } else if (giniDeltaPp >= -3.5) {
    regimeTag = 'Progressividade moderada (alívio na base)';
    diagnosis =
      'A combinação de IVA dual com cesta básica desonerada e devolução focalizada (cashback) derruba drasticamente a alíquota efetiva de D1 a D3, aproximando a Curva de Lorenz da linha de igualdade e encurtando a razão D10/D1 sem exigir elevação da carga tributária global.';
  } else {
    regimeTag = 'Progressividade acentuada (consumo + renda)';
    diagnosis =
      'Deslocar parte da arrecadação do consumo para a tributação efetiva de rendas altas e lucros, preservando o cashback nos décimos inferiores, produz redução expressiva do Gini pós-tributos e da distância D10/D1 — aproximando o padrão distributivo brasileiro da média da OCDE.';
  }

  return {
    deciles,
    giniPreTax: preStats.gini,
    giniPostTax: postStats.gini,
    giniDeltaPp,
    ratioD10D1Pre,
    ratioD10D1Post,
    aggregateTaxLoadPct: totalTaxCollected,
    d1EffectiveRatePct,
    d10EffectiveRatePct,
    progressivityGapPp,
    lorenzPre: preStats.lorenz,
    lorenzPost: postStats.lorenz,
    regimeTag,
    diagnosis,
  };
}

function isPresetActive(
  current: BrazilInequalityTaxProps,
  preset: BrazilInequalityTaxProps,
): boolean {
  return (
    current.regime === preset.regime &&
    Math.abs(current.indirectTaxSharePct - preset.indirectTaxSharePct) < 0.5 &&
    Math.abs(current.cashbackTargetPct - preset.cashbackTargetPct) < 0.5 &&
    Math.abs(current.topIncomeEffectiveRatePct - preset.topIncomeEffectiveRatePct) < 0.5
  );
}

function BrazilInequalityTaxLabComponent(props: BrazilInequalityTaxProps) {
  const uid = useId();
  const [regime, setRegime] = useState<BrazilTaxRegime>(props.regime);
  const [indirectTaxSharePct, setIndirectTaxSharePct] = useState<number>(props.indirectTaxSharePct);
  const [cashbackTargetPct, setCashbackTargetPct] = useState<number>(props.cashbackTargetPct);
  const [topIncomeEffectiveRatePct, setTopIncomeEffectiveRatePct] = useState<number>(
    props.topIncomeEffectiveRatePct,
  );

  useEffect(() => {
    setRegime(props.regime);
  }, [props.regime]);

  useEffect(() => {
    setIndirectTaxSharePct(props.indirectTaxSharePct);
  }, [props.indirectTaxSharePct]);

  useEffect(() => {
    setCashbackTargetPct(props.cashbackTargetPct);
  }, [props.cashbackTargetPct]);

  useEffect(() => {
    setTopIncomeEffectiveRatePct(props.topIncomeEffectiveRatePct);
  }, [props.topIncomeEffectiveRatePct]);

  const currentParams = useMemo<BrazilInequalityTaxProps>(
    () => ({
      regime,
      indirectTaxSharePct,
      cashbackTargetPct,
      topIncomeEffectiveRatePct,
    }),
    [regime, indirectTaxSharePct, cashbackTargetPct, topIncomeEffectiveRatePct],
  );

  const sim = useMemo(() => simulateBrazilTaxIncidence(currentParams), [currentParams]);

  const baseline = useMemo(
    () => simulateBrazilTaxIncidence(BRAZIL_TAX_PRESETS[0].params),
    [],
  );

  const applyPreset = (preset: TaxRegimePreset) => {
    setRegime(preset.params.regime);
    setIndirectTaxSharePct(preset.params.indirectTaxSharePct);
    setCashbackTargetPct(preset.params.cashbackTargetPct);
    setTopIncomeEffectiveRatePct(preset.params.topIncomeEffectiveRatePct);
  };

  const handleReset = () => {
    setRegime(props.regime);
    setIndirectTaxSharePct(props.indirectTaxSharePct);
    setCashbackTargetPct(props.cashbackTargetPct);
    setTopIncomeEffectiveRatePct(props.topIncomeEffectiveRatePct);
  };

  // --- Geometria Painel ①: Alíquota efetiva por décimo (D1..D10) ---
  const bLeft = 40;
  const bRight = 348;
  const bTop = 26;
  const bBottom = 198;
  const bW = bRight - bLeft;
  const bH = bBottom - bTop;

  const maxRate = Math.max(
    40,
    Math.ceil(
      Math.max(
        ...sim.deciles.map((d) => d.effectiveTaxRatePct),
        ...baseline.deciles.map((d) => d.effectiveTaxRatePct),
      ) / 10,
    ) * 10,
  );

  const slotW = bW / 10;
  const barW = slotW * 0.64;
  const mapBY = (pct: number) => bBottom - (clamp(pct, 0, maxRate) / maxRate) * bH;
  const mapBXCenter = (idx: number) => bLeft + slotW * (idx + 0.5);

  const baselinePath = baseline.deciles
    .map(
      (d, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapBXCenter(idx).toFixed(1)} ${mapBY(d.effectiveTaxRatePct).toFixed(1)}`,
    )
    .join(' ');

  // --- Geometria Painel ②: Curva de Lorenz pré vs. pós-tributos ---
  const lLeft = 46;
  const lTop = 22;
  const lSize = 178;
  const lRight = lLeft + lSize;
  const lBottom = lTop + lSize;

  const mapLP = (p: number) => lLeft + clamp(p, 0, 1) * lSize;
  const mapLI = (y: number) => lBottom - clamp(y, 0, 1) * lSize;

  const lorenzPrePath = sim.lorenzPre
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapLP(pt.popShare).toFixed(1)} ${mapLI(pt.incomeShare).toFixed(1)}`,
    )
    .join(' ');

  const lorenzPostPath = sim.lorenzPost
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapLP(pt.popShare).toFixed(1)} ${mapLI(pt.incomeShare).toFixed(1)}`,
    )
    .join(' ');

  const lorenzAreaPath = `${lorenzPostPath} L ${mapLP(1).toFixed(1)} ${mapLI(1).toFixed(1)} L ${mapLP(0).toFixed(1)} ${mapLI(0).toFixed(1)} Z`;

  const postStrokeColor =
    sim.giniDeltaPp > 0.15
      ? 'var(--warn)'
      : sim.giniDeltaPp < -1.2
        ? 'var(--chart-3, #007556)'
        : 'var(--accent)';

  const d10LabelY = mapBY(sim.deciles[9].effectiveTaxRatePct);
  const d1LabelY = mapBY(sim.deciles[0].effectiveTaxRatePct);

  return (
    <div
      className="bit-root"
      role="region"
      aria-label="Laboratório interativo de incidência tributária por décimo, Curva de Lorenz e coeficiente de Gini no Brasil"
    >
      <style>{`
        .bit-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .bit-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .bit-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
        }
        .bit-btn {
          min-height: 38px;
          padding: 0.35rem 0.72rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 0.8rem;
          font-weight: 600;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .bit-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .bit-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .bit-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .bit-btn--reset:hover {
          color: var(--ink);
        }
        .bit-btn:focus-visible,
        .bit-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .bit-controls-grid {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.8rem 1.15rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .bit-control {
          min-width: 0;
        }
        .bit-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.2rem;
        }
        .bit-label {
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--ink);
        }
        .bit-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.08rem 0.44rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .bit-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .bit-control-hint {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.3;
        }
        .bit-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.5rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .bit-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.55rem 0.65rem;
          min-width: 0;
        }
        .bit-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .bit-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.02rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .bit-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .bit-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .bit-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.15rem;
          line-height: 1.25;
        }
        .bit-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .bit-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.65rem 0.7rem 0.55rem;
          min-width: 0;
        }
        .bit-panel-title {
          font-size: 0.78rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.16rem;
          line-height: 1.3;
        }
        .bit-panel-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin: 0 0 0.35rem;
          line-height: 1.3;
        }
        .bit-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.85rem;
          margin: 0.25rem 0 0.35rem;
          font-size: 0.7rem;
          color: var(--muted);
        }
        .bit-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.32rem;
          white-space: nowrap;
        }
        .bit-swatch {
          width: 10px;
          height: 10px;
          border-radius: 2px;
          flex-shrink: 0;
          display: inline-block;
        }
        .bit-swatch--line {
          width: 14px;
          height: 0;
          border-top: 2px dashed var(--chart-4, #9c3a70);
          border-radius: 0;
        }
        .bit-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .bit-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.65rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .bit-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.2rem;
        }
        .bit-diagnosis p {
          margin: 0;
        }
        @media (max-width: 780px) {
          .bit-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.7rem;
          }
          .bit-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .bit-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .bit-btn {
            min-height: 44px;
            padding: 0.45rem 0.78rem;
          }
          .bit-range {
            height: 36px;
          }
        }
      `}</style>

      <div className="bit-header">
        <div className="bit-presets" role="group" aria-label="Cenários de reforma tributária no Brasil">
          {BRAZIL_TAX_PRESETS.map((preset) => {
            const active = isPresetActive(currentParams, preset.params);
            return (
              <button
                key={preset.id}
                type="button"
                className="bit-btn"
                data-active={active}
                aria-pressed={active}
                onClick={() => applyPreset(preset)}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
        <button type="button" className="bit-btn bit-btn--reset" onClick={handleReset}>
          Resetar
        </button>
      </div>

      <div className="bit-controls-grid">
        <div className="bit-control">
          <div className="bit-control-top">
            <label className="bit-label" htmlFor={`${uid}-indirect`}>
              Peso dos tributos indiretos
            </label>
            <span className="bit-pill">{formatPt(indirectTaxSharePct, 0)}%</span>
          </div>
          <input
            id={`${uid}-indirect`}
            className="bit-range"
            type="range"
            min={20}
            max={65}
            step={1}
            value={indirectTaxSharePct}
            onChange={(e) => setIndirectTaxSharePct(Number(e.target.value))}
          />
          <div className="bit-control-hint">
            Participação de bens e serviços na arrecadação (Brasil atual ~48%; média OCDE ~32%).
          </div>
        </div>

        <div className="bit-control">
          <div className="bit-control-top">
            <label className="bit-label" htmlFor={`${uid}-cashback`}>
              Alcance do cashback na base
            </label>
            <span className="bit-pill">{formatPt(cashbackTargetPct, 0)}%</span>
          </div>
          <input
            id={`${uid}-cashback`}
            className="bit-range"
            type="range"
            min={0}
            max={100}
            step={5}
            value={cashbackTargetPct}
            onChange={(e) => setCashbackTargetPct(Number(e.target.value))}
          />
          <div className="bit-control-hint">
            Devolução focalizada do IVA pago pelas famílias de menor renda (D1 a D4).
          </div>
        </div>

        <div className="bit-control">
          <div className="bit-control-top">
            <label className="bit-label" htmlFor={`${uid}-top-ir`}>
              Alíquota efetiva de renda (D10)
            </label>
            <span className="bit-pill">{formatPt(topIncomeEffectiveRatePct, 0)}%</span>
          </div>
          <input
            id={`${uid}-top-ir`}
            className="bit-range"
            type="range"
            min={5}
            max={35}
            step={1}
            value={topIncomeEffectiveRatePct}
            onChange={(e) => setTopIncomeEffectiveRatePct(Number(e.target.value))}
          />
          <div className="bit-control-hint">
            Incidência direta efetiva sobre o décimo mais rico (salários, lucros e dividendos).
          </div>
        </div>
      </div>

      <div className="bit-metrics" aria-live="polite">
        <div className="bit-metric">
          <div className="bit-metric-label">Gini pós-tributos</div>
          <div
            className="bit-metric-value"
            data-tone={sim.giniDeltaPp > 0.15 ? 'warn' : sim.giniDeltaPp < -1.2 ? 'ok' : undefined}
          >
            {formatPt(sim.giniPostTax, 3)}
          </div>
          <div className="bit-metric-sub">
            Pré: {formatPt(sim.giniPreTax, 3)} ({formatSignedPt(sim.giniDeltaPp, 1)} p.p.)
          </div>
        </div>

        <div className="bit-metric">
          <div className="bit-metric-label">Alíquota efetiva D1 vs. D10</div>
          <div
            className="bit-metric-value"
            data-tone={sim.progressivityGapPp < 0 ? 'warn' : sim.progressivityGapPp >= 8 ? 'ok' : undefined}
          >
            {formatPt(sim.d1EffectiveRatePct, 1)}% / {formatPt(sim.d10EffectiveRatePct, 1)}%
          </div>
          <div className="bit-metric-sub">
            Diferencial D10 − D1: {formatSignedPt(sim.progressivityGapPp, 1)} p.p.
          </div>
        </div>

        <div className="bit-metric">
          <div className="bit-metric-label">Razão D10 / D1 pós-tributos</div>
          <div
            className="bit-metric-value"
            data-tone={
              sim.ratioD10D1Post > sim.ratioD10D1Pre + 0.3
                ? 'warn'
                : sim.ratioD10D1Post < 35
                  ? 'ok'
                  : undefined
            }
          >
            {formatPt(sim.ratioD10D1Post, 1)}×
          </div>
          <div className="bit-metric-sub">
            Pré-tributos: {formatPt(sim.ratioD10D1Pre, 1)}×
          </div>
        </div>

        <div className="bit-metric">
          <div className="bit-metric-label">Carga tributária agregada</div>
          <div className="bit-metric-value">{formatPt(sim.aggregateTaxLoadPct, 1)}%</div>
          <div className="bit-metric-sub">
            Referência atual: {formatPt(baseline.aggregateTaxLoadPct, 1)}% da renda
          </div>
        </div>
      </div>

      <div className="bit-viz-grid">
        {/* Painel ①: Alíquota efetiva por décimo (D1..D10) */}
        <div className="bit-panel">
          <h4 className="bit-panel-title">① Alíquota tributária efetiva por décimo (% da renda)</h4>
          <p className="bit-panel-sub">
            Composição direta e indireta líquida de cashback comparada ao perfil pré-reforma.
          </p>
          <div className="bit-legend">
            <span className="bit-legend-item">
              <span className="bit-swatch" style={{ background: 'var(--chart-2, #b85000)' }} />
              Consumo (líquido)
            </span>
            <span className="bit-legend-item">
              <span className="bit-swatch" style={{ background: 'var(--chart-1, #006ba4)' }} />
              Renda e folha
            </span>
            <span className="bit-legend-item">
              <span className="bit-swatch bit-swatch--line" />
              Pré-reforma (atual)
            </span>
          </div>
          <svg
            className="bit-svg"
            viewBox="0 0 360 232"
            role="img"
            aria-label={`Alíquota tributária efetiva por décimo de renda. No décimo mais pobre D1 a carga efetiva é ${formatPt(sim.d1EffectiveRatePct, 1)} por cento e no décimo mais rico D10 é ${formatPt(sim.d10EffectiveRatePct, 1)} por cento.`}
          >
            <title>Alíquota tributária efetiva por décimo de renda (D1 a D10)</title>
            {[0, 10, 20, 30, 40, 50].filter((t) => t <= maxRate).map((tick) => {
              const ty = mapBY(tick);
              return (
                <g key={`bt-${tick}`}>
                  <line x1={bLeft} y1={ty} x2={bRight} y2={ty} stroke="var(--line)" strokeWidth="1" />
                  <text
                    x={bLeft - 6}
                    y={ty + 3}
                    textAnchor="end"
                    fontSize="9"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}%
                  </text>
                </g>
              );
            })}

            {/* Barras empilhadas: consumo líquido (base) + renda/folha (topo) */}
            {sim.deciles.map((d, idx) => {
              const cx = mapBXCenter(idx);
              const x = cx - barW / 2;
              const yTotal = mapBY(d.effectiveTaxRatePct);
              const yIndTop = mapBY(d.netIndirectRatePct);
              const indH = Math.max(0, bBottom - yIndTop);
              const dirH = Math.max(0, yIndTop - yTotal);

              return (
                <g key={d.label}>
                  <rect
                    x={x}
                    y={yIndTop}
                    width={barW}
                    height={indH}
                    fill="var(--chart-2, #b85000)"
                    fillOpacity="0.88"
                  />
                  <rect
                    x={x}
                    y={yTotal}
                    width={barW}
                    height={dirH}
                    rx="2"
                    fill="var(--chart-1, #006ba4)"
                    fillOpacity="0.9"
                  />
                  <text
                    x={cx}
                    y={bBottom + 13}
                    textAnchor="middle"
                    fontSize="9.2"
                    fontWeight={idx === 0 || idx === 9 ? '700' : '500'}
                    fill={idx === 0 || idx === 9 ? 'var(--ink)' : 'var(--muted)'}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {d.label}
                  </text>
                </g>
              );
            })}

            {/* Linha de referência pré-reforma (Sistema Atual) */}
            <path
              d={baselinePath}
              fill="none"
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth="2"
              strokeDasharray="4 3"
              strokeLinejoin="round"
            />
            {baseline.deciles.map((d, idx) => (
              <circle
                key={`ref-${d.label}`}
                cx={mapBXCenter(idx)}
                cy={mapBY(d.effectiveTaxRatePct)}
                r="2.4"
                fill="var(--surface)"
                stroke="var(--chart-4, #9c3a70)"
                strokeWidth="1.5"
              />
            ))}

            {/* Rótulos diretos em D1 e D10 com halo protetor */}
            <text
              x={mapBXCenter(0)}
              y={Math.max(14, d1LabelY - 6)}
              textAnchor="middle"
              fontSize="9.2"
              fontWeight="700"
              fill="var(--ink)"
              stroke="var(--surface)"
              strokeWidth="3"
              paintOrder="stroke"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {formatPt(sim.d1EffectiveRatePct, 1)}%
            </text>
            <text
              x={mapBXCenter(9)}
              y={Math.max(14, d10LabelY - 6)}
              textAnchor="middle"
              fontSize="9.2"
              fontWeight="700"
              fill="var(--ink)"
              stroke="var(--surface)"
              strokeWidth="3"
              paintOrder="stroke"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {formatPt(sim.d10EffectiveRatePct, 1)}%
            </text>

            {/* Eixos */}
            <line x1={bLeft} y1={bBottom} x2={bRight} y2={bBottom} stroke="var(--border-strong)" strokeWidth="1.2" />
            <line x1={bLeft} y1={bTop} x2={bLeft} y2={bBottom} stroke="var(--border-strong)" strokeWidth="1.2" />

            <text
              x={(bLeft + bRight) / 2}
              y={227}
              textAnchor="middle"
              fontSize="9.4"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Décimos de renda domiciliar (D1 = mais pobres · D10 = mais ricos)
            </text>
          </svg>
        </div>

        {/* Painel ②: Curva de Lorenz pré e pós-tributos */}
        <div className="bit-panel">
          <h4 className="bit-panel-title">② Curva de Lorenz pré e pós-tributos</h4>
          <p className="bit-panel-sub">
            Cálculo exato do Gini pela regra dos trapézios sobre os 10 décimos.
          </p>
          <svg
            className="bit-svg"
            viewBox="0 0 360 238"
            role="img"
            aria-label={`Curva de Lorenz comparando renda pré-tributos com Gini ${formatPt(sim.giniPreTax, 3)} e pós-tributos com Gini ${formatPt(sim.giniPostTax, 3)}, variação de ${formatSignedPt(sim.giniDeltaPp, 1)} pontos percentuais.`}
          >
            <title>Curva de Lorenz pré-tributos e pós-tributos no Brasil</title>
            {[0, 0.2, 0.4, 0.6, 0.8, 1].map((tick) => {
              const gx = mapLP(tick);
              const gy = mapLI(tick);
              const pct = Math.round(tick * 100);
              return (
                <g key={`lg-${pct}`}>
                  <line x1={gx} y1={lTop} x2={gx} y2={lBottom} stroke="var(--line)" strokeWidth="1" />
                  <line x1={lLeft} y1={gy} x2={lRight} y2={gy} stroke="var(--line)" strokeWidth="1" />
                  <text
                    x={gx}
                    y={lBottom + 13}
                    textAnchor="middle"
                    fontSize="8.8"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {pct}%
                  </text>
                  <text
                    x={lLeft - 6}
                    y={gy + 3}
                    textAnchor="end"
                    fontSize="8.8"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {pct}%
                  </text>
                </g>
              );
            })}

            {/* Área sombreada do Gini pós-tributos */}
            <path d={lorenzAreaPath} fill={postStrokeColor} fillOpacity="0.14" />

            {/* Diagonal de igualdade perfeita */}
            <line
              x1={mapLP(0)}
              y1={mapLI(0)}
              x2={mapLP(1)}
              y2={mapLI(1)}
              stroke="var(--border-strong)"
              strokeWidth="1.4"
              strokeDasharray="5 3"
            />
            <text
              x={mapLP(0.37)}
              y={mapLI(0.43)}
              fontSize="8.8"
              fontWeight="600"
              fill="var(--muted)"
              stroke="var(--surface)"
              strokeWidth="2.6"
              paintOrder="stroke"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-45 ${mapLP(0.37)} ${mapLI(0.43)})`}
            >
              Igualdade perfeita
            </text>

            {/* Curva pré-tributos */}
            <path
              d={lorenzPrePath}
              fill="none"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="1.9"
              strokeDasharray="4 3"
              strokeLinejoin="round"
            />

            {/* Curva pós-tributos */}
            <path
              d={lorenzPostPath}
              fill="none"
              stroke={postStrokeColor}
              strokeWidth="2.6"
              strokeLinejoin="round"
            />

            {/* Moldura dos eixos */}
            <rect
              x={lLeft}
              y={lTop}
              width={lSize}
              height={lSize}
              fill="none"
              stroke="var(--border-strong)"
              strokeWidth="1.2"
            />

            {/* Painel lateral integrado (zero sobreposição com as curvas) */}
            <g transform={`translate(${lRight + 10}, ${lTop + 8})`}>
              <line
                x1="0"
                y1="6"
                x2="18"
                y2="6"
                stroke="var(--chart-1, #006ba4)"
                strokeWidth="1.9"
                strokeDasharray="4 3"
              />
              <text
                x="23"
                y="9.5"
                fontSize="9.2"
                fontWeight="600"
                fill="var(--ink)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Pré-tributos
              </text>
              <text
                x="23"
                y="21"
                fontSize="9.4"
                fontWeight="700"
                fill="var(--chart-1, #006ba4)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                G = {formatPt(sim.giniPreTax, 3)}
              </text>

              <line x1="0" y1="44" x2="18" y2="44" stroke={postStrokeColor} strokeWidth="2.6" />
              <text
                x="23"
                y="47.5"
                fontSize="9.2"
                fontWeight="700"
                fill="var(--ink)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Pós-tributos
              </text>
              <text
                x="23"
                y="59"
                fontSize="9.6"
                fontWeight="700"
                fill={postStrokeColor}
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                G = {formatPt(sim.giniPostTax, 3)}
              </text>

              <text
                x="0"
                y="92"
                fontSize="8.8"
                fill="var(--muted)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Efeito no Gini:
              </text>
              <text
                x="0"
                y="105"
                fontSize="9.8"
                fontWeight="700"
                fill={postStrokeColor}
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                {formatSignedPt(sim.giniDeltaPp, 1)} p.p.
              </text>

              <text
                x="0"
                y="132"
                fontSize="8.8"
                fill="var(--muted)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Razão D10 / D1:
              </text>
              <text
                x="0"
                y="145"
                fontSize="9.4"
                fontWeight="700"
                fill="var(--ink)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                {formatPt(sim.ratioD10D1Post, 1)}× (pós)
              </text>
              <text
                x="0"
                y="158"
                fontSize="8.6"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                vs. {formatPt(sim.ratioD10D1Pre, 1)}× (pré)
              </text>
            </g>

            {/* Rótulos dos eixos */}
            <text
              x={(lLeft + lRight) / 2}
              y={230}
              textAnchor="middle"
              fontSize="9.4"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              População acumulada (%)
            </text>
            <text
              x={12}
              y={(lTop + lBottom) / 2}
              textAnchor="middle"
              fontSize="9.4"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 12 ${(lTop + lBottom) / 2})`}
            >
              Renda acumulada (%)
            </text>
          </svg>
        </div>
      </div>

      <div className="bit-diagnosis" aria-live="polite">
        <div className="bit-diagnosis-tag">Diagnóstico distributivo · {sim.regimeTag}</div>
        <p>{sim.diagnosis}</p>
      </div>
    </div>
  );
}

export const brazilInequalityTaxLabWidget: WidgetDefinition<BrazilInequalityTaxProps> = {
  id: 'brazil-inequality-tax-lab',
  bookSlug: 'brasil-moderno',
  kind: 'interactive_lab',
  title: 'Tributação, regressividade e desigualdade no Brasil: alíquota por décimo e Curva de Lorenz',
  propsSchema: brazilInequalityTaxPropsSchema,
  defaultProps: BRAZIL_INEQUALITY_TAX_DEFAULT_PROPS,
  Component: BrazilInequalityTaxLabComponent,
};

export default brazilInequalityTaxLabWidget;
