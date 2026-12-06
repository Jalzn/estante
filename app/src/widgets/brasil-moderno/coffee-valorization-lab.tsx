import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const coffeeValorizationPropsSchema = z
  .object({
    externalPriceDropPct: z.number().min(0).max(70).default(45),
    exchangeDevaluationPct: z.number().min(0).max(60).default(35),
    govtStockPurchasePct: z.number().min(0).max(60).default(30),
    importPropensity: z.number().min(0.1).max(0.45).default(0.25),
  })
  .strict();

export type CoffeeValorizationProps = z.infer<typeof coffeeValorizationPropsSchema>;

export const COFFEE_VALORIZATION_DEFAULT_PROPS: CoffeeValorizationProps = {
  externalPriceDropPct: 45,
  exchangeDevaluationPct: 35,
  govtStockPurchasePct: 30,
  importPropensity: 0.25,
};

export interface CoffeePreset {
  id: 'orthodox' | 'taubate' | 'defense1930';
  label: string;
  params: CoffeeValorizationProps;
}

export const COFFEE_VALORIZATION_PRESETS: readonly CoffeePreset[] = [
  {
    id: 'orthodox',
    label: 'Sem Intervenção (Ajuste Ortodoxo)',
    params: {
      externalPriceDropPct: 45,
      exchangeDevaluationPct: 0,
      govtStockPurchasePct: 0,
      importPropensity: 0.3,
    },
  },
  {
    id: 'taubate',
    label: 'Convênio de Taubaté (1906)',
    params: {
      externalPriceDropPct: 30,
      exchangeDevaluationPct: 15,
      govtStockPurchasePct: 25,
      importPropensity: 0.28,
    },
  },
  {
    id: 'defense1930',
    label: 'Defesa da Renda (1930–1933)',
    params: {
      externalPriceDropPct: 55,
      exchangeDevaluationPct: 50,
      govtStockPurchasePct: 45,
      importPropensity: 0.16,
    },
  },
] as const;

export interface CoffeeSimulationResult {
  usdRevenueIndex: number;
  exportLocalIncome: number;
  govtPurchaseIncome: number;
  localCoffeeIncomeIndex: number;
  importRelativePriceIndex: number;
  rawImportMultiplier: number;
  adjustedMultiplier: number;
  domesticIndustryStimulus: number;
  incomeShieldPp: number;
  regimeTag: string;
  diagnosis: string;
}

const DOMESTIC_SAVINGS_LEAKAGE = 0.2;
const BASE_MULTIPLIER = 1 / (DOMESTIC_SAVINGS_LEAKAGE + 0.3);
// Preço doméstico de sustentação (Pg = 85 u.m.), alinhado à Equação (2.1) e ao Exemplo 2.1
const GOVT_SUPPORT_PRICE = 85;

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function formatPt(value: number, digits = 1): string {
  const factor = Math.pow(10, digits);
  const rounded = Math.round((value + Math.sign(value) * 1e-12) * factor) / factor;
  const safe = Object.is(rounded, -0) ? 0 : rounded;
  return safe.toFixed(digits).replace('.', ',');
}

function formatSignedPt(value: number, digits = 1): string {
  const prefix = value > 0.04 ? '+' : value < -0.04 ? '−' : '';
  return `${prefix}${formatPt(Math.abs(value), digits)}`;
}

export function simulateCoffeeValorization(
  params: CoffeeValorizationProps,
): CoffeeSimulationResult {
  const dp = clamp(params.externalPriceDropPct, 0, 70) / 100;
  const ex = clamp(params.exchangeDevaluationPct, 0, 60) / 100;
  const stockShare = clamp(params.govtStockPurchasePct, 0, 60) / 100;
  const m = clamp(params.importPropensity, 0.1, 0.45);

  // Conservação estrita de volume da safra: Q_exp + Q_est = Q = 1 (Equação 2.1)
  const effectiveExternalPrice = 100 * (1 - dp);
  const exportedVolumeShare = 1 - stockShare;
  const usdRevenueIndex = effectiveExternalPrice * exportedVolumeShare;

  // Conversão em moeda nacional (e0 = 1 -> 1 + ex) + compras públicas ao preço garantido Pg = 85 u.m.
  const exportLocalIncome = usdRevenueIndex * (1 + ex);
  const govtPurchaseIncome = GOVT_SUPPORT_PRICE * stockShare;
  const localCoffeeIncomeIndex = exportLocalIncome + govtPurchaseIncome;

  // Preço relativo dos bens manufaturados importados (Base 100)
  const importRelativePriceIndex = 100 * (1 + ex);

  // Multiplicador keynesiano interno: referência pura 1/m e ajustado por vazamento de poupança interna s = 0,20
  const rawImportMultiplier = 1 / m;
  const adjustedMultiplier = 1 / (DOMESTIC_SAVINGS_LEAKAGE + m);

  // Estímulo relativo à indústria doméstica (combina renda sustentada, proteção cambial e multiplicador interno)
  const domesticIndustryStimulus =
    localCoffeeIncomeIndex *
    Math.pow(importRelativePriceIndex / 100, 0.65) *
    Math.pow(adjustedMultiplier / BASE_MULTIPLIER, 0.55);

  const incomeShieldPp = localCoffeeIncomeIndex - usdRevenueIndex;

  let regimeTag: string;
  let diagnosis: string;

  if (localCoffeeIncomeIndex >= 72 && importRelativePriceIndex >= 135 && domesticIndustryStimulus >= 105) {
    regimeTag = 'Deslocamento do centro dinâmico (mecanismo de Furtado)';
    diagnosis =
      'Mesmo diante de severa queda da receita em divisas, a combinação de desvalorização cambial e compra pública de estoques protege a renda cafeeira em moeda nacional. Como os bens importados encarecem fortemente e a propensão a importar recua, o multiplicador interno se amplia e redireciona a demanda para a indústria doméstica — o efeito keynesiano ante litteram descrito por Celso Furtado para 1930–1933.';
  } else if (localCoffeeIncomeIndex >= 76 && stockShare >= 0.18 && ex <= 0.25) {
    regimeTag = 'Valorização defensiva com proteção cambial moderada';
    diagnosis =
      'A retenção estatal de estoques amortece o tombo da renda cafeeira em moeda nacional, à semelhança do Convênio de Taubaté (1906). Contudo, com desvalorização cambial moderada e vazamento externo ainda alto, o encarecimento dos importados é limitado e o impulso relativo à substituição de importações permanece contido.';
  } else if (localCoffeeIncomeIndex < 72) {
    regimeTag = 'Contração ortodoxa da renda interna';
    diagnosis =
      'Sem desvalorização expressiva nem compra compensatória de estoques, o choque externo transmite-se quase integralmente à renda monetária interna. A queda da demanda doméstica comprime simultaneamente o setor exportador e a indústria voltada ao mercado interno, reproduzindo o ajuste recessivo típico do padrão-ouro.';
  } else {
    regimeTag = 'Defesa parcial da renda e transição intermediária';
    diagnosis =
      'A combinação atual reduz parte da perda cambial externa, mas o estímulo à produção industrial doméstica depende criticamente de manter o preço relativo dos importados elevado e de comprimir a propensão marginal a importar (m), fortalecendo o multiplicador interno.';
  }

  return {
    usdRevenueIndex,
    exportLocalIncome,
    govtPurchaseIncome,
    localCoffeeIncomeIndex,
    importRelativePriceIndex,
    rawImportMultiplier,
    adjustedMultiplier,
    domesticIndustryStimulus,
    incomeShieldPp,
    regimeTag,
    diagnosis,
  };
}

function isPresetActive(
  current: CoffeeValorizationProps,
  preset: CoffeeValorizationProps,
): boolean {
  return (
    Math.abs(current.externalPriceDropPct - preset.externalPriceDropPct) < 0.5 &&
    Math.abs(current.exchangeDevaluationPct - preset.exchangeDevaluationPct) < 0.5 &&
    Math.abs(current.govtStockPurchasePct - preset.govtStockPurchasePct) < 0.5 &&
    Math.abs(current.importPropensity - preset.importPropensity) < 0.006
  );
}

function CoffeeValorizationLabComponent(props: CoffeeValorizationProps) {
  const uid = useId();
  const [externalPriceDropPct, setExternalPriceDropPct] = useState<number>(
    props.externalPriceDropPct,
  );
  const [exchangeDevaluationPct, setExchangeDevaluationPct] = useState<number>(
    props.exchangeDevaluationPct,
  );
  const [govtStockPurchasePct, setGovtStockPurchasePct] = useState<number>(
    props.govtStockPurchasePct,
  );
  const [importPropensity, setImportPropensity] = useState<number>(props.importPropensity);

  useEffect(() => {
    setExternalPriceDropPct(props.externalPriceDropPct);
  }, [props.externalPriceDropPct]);

  useEffect(() => {
    setExchangeDevaluationPct(props.exchangeDevaluationPct);
  }, [props.exchangeDevaluationPct]);

  useEffect(() => {
    setGovtStockPurchasePct(props.govtStockPurchasePct);
  }, [props.govtStockPurchasePct]);

  useEffect(() => {
    setImportPropensity(props.importPropensity);
  }, [props.importPropensity]);

  const currentParams = useMemo<CoffeeValorizationProps>(
    () => ({
      externalPriceDropPct,
      exchangeDevaluationPct,
      govtStockPurchasePct,
      importPropensity,
    }),
    [externalPriceDropPct, exchangeDevaluationPct, govtStockPurchasePct, importPropensity],
  );

  const sim = useMemo(() => simulateCoffeeValorization(currentParams), [currentParams]);

  const applyPreset = (preset: CoffeePreset) => {
    setExternalPriceDropPct(preset.params.externalPriceDropPct);
    setExchangeDevaluationPct(preset.params.exchangeDevaluationPct);
    setGovtStockPurchasePct(preset.params.govtStockPurchasePct);
    setImportPropensity(preset.params.importPropensity);
  };

  const handleReset = () => {
    setExternalPriceDropPct(props.externalPriceDropPct);
    setExchangeDevaluationPct(props.exchangeDevaluationPct);
    setGovtStockPurchasePct(props.govtStockPurchasePct);
    setImportPropensity(props.importPropensity);
  };

  // --- Geometria do Painel 1: Barras comparativas (Base pré-choque = 100) ---
  const p1Left = 52;
  const p1Right = 366;
  const p1Top = 26;
  const p1Bottom = 176;
  const p1W = p1Right - p1Left;
  const p1H = p1Bottom - p1Top;

  const barMaxRaw = Math.max(
    sim.usdRevenueIndex,
    sim.localCoffeeIncomeIndex,
    sim.importRelativePriceIndex,
    sim.domesticIndustryStimulus,
  );
  const barAxisMax = Math.max(140, Math.ceil((barMaxRaw + 18) / 20) * 20);
  const barTicks = [0, 50, 100, 150, 200, 250].filter((v) => v < barAxisMax - 20);
  barTicks.push(barAxisMax);
  const mapBarY = (val: number) => p1Bottom - (clamp(val, 0, barAxisMax) / barAxisMax) * p1H;

  const barItems = [
    {
      key: 'usd',
      labelLine1: 'Receita',
      labelLine2: 'em US$',
      value: sim.usdRevenueIndex,
      color: 'var(--chart-2, #b85000)',
    },
    {
      key: 'brl',
      labelLine1: 'Renda café',
      labelLine2: 'moeda nac.',
      value: sim.localCoffeeIncomeIndex,
      color: 'var(--chart-1, #006ba4)',
    },
    {
      key: 'imp',
      labelLine1: 'Preço rel.',
      labelLine2: 'importados',
      value: sim.importRelativePriceIndex,
      color: 'var(--chart-4, #9c3a70)',
    },
    {
      key: 'ind',
      labelLine1: 'Estímulo',
      labelLine2: 'indústria',
      value: sim.domesticIndustryStimulus,
      color: 'var(--chart-3, #007556)',
    },
  ];

  // --- Geometria do Painel 2: Curva do multiplicador interno k(m) ---
  const p2Left = 48;
  const p2Right = 354;
  const p2Top = 26;
  const p2Bottom = 176;
  const p2W = p2Right - p2Left;
  const p2H = p2Bottom - p2Top;

  const mMin = 0.1;
  const mMax = 0.45;
  const kMin = 1.0;
  const kMax = 4.5;

  const mapMX = (mVal: number) => p2Left + ((mVal - mMin) / (mMax - mMin)) * p2W;
  const mapKY = (kVal: number) => p2Bottom - ((clamp(kVal, kMin, kMax) - kMin) / (kMax - kMin)) * p2H;

  const multiplierCurvePoints = useMemo(() => {
    const pts: Array<{ m: number; kAdj: number; kRaw: number }> = [];
    for (let i = 0; i <= 28; i += 1) {
      const mVal = mMin + (i / 28) * (mMax - mMin);
      pts.push({
        m: mVal,
        kAdj: 1 / (DOMESTIC_SAVINGS_LEAKAGE + mVal),
        kRaw: Math.min(kMax, 1 / mVal),
      });
    }
    return pts;
  }, []);

  const kAdjPath = multiplierCurvePoints
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${mapMX(pt.m).toFixed(1)} ${mapKY(pt.kAdj).toFixed(1)}`)
    .join(' ');
  const kAdjArea = `${kAdjPath} L ${mapMX(mMax).toFixed(1)} ${p2Bottom.toFixed(1)} L ${mapMX(mMin).toFixed(1)} ${p2Bottom.toFixed(1)} Z`;

  // Curva de referência 1/m (limitada ao teto do eixo para leitura limpa)
  const kRawPts = multiplierCurvePoints.filter((pt) => 1 / pt.m <= kMax);
  const kRawPath = kRawPts
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${mapMX(pt.m).toFixed(1)} ${mapKY(1 / pt.m).toFixed(1)}`)
    .join(' ');

  const currMX = mapMX(importPropensity);
  const currKY = mapKY(sim.adjustedMultiplier);

  return (
    <div
      className="cvl-root"
      role="region"
      aria-label="Laboratório interativo de valorização do café e defesa da renda interna"
    >
      <style>{`
        .cvl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .cvl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .cvl-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
        }
        .cvl-btn {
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
        .cvl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .cvl-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .cvl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .cvl-btn--reset:hover {
          color: var(--ink);
        }
        .cvl-btn:focus-visible,
        .cvl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .cvl-controls-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.8rem 1.4rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .cvl-control {
          min-width: 0;
        }
        .cvl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.5rem;
          margin-bottom: 0.2rem;
        }
        .cvl-label {
          font-size: 0.82rem;
          font-weight: 600;
          color: var(--ink);
        }
        .cvl-control-hint {
          font-size: 0.71rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.3;
        }
        .cvl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.08rem 0.46rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .cvl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          min-height: 40px;
          display: block;
        }
        .cvl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.5rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .cvl-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.55rem 0.65rem;
          min-width: 0;
        }
        .cvl-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .cvl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.03rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .cvl-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .cvl-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .cvl-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.15rem;
          line-height: 1.25;
        }
        .cvl-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .cvl-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.65rem 0.7rem 0.55rem;
          min-width: 0;
        }
        .cvl-panel-title {
          font-size: 0.78rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.18rem;
          line-height: 1.3;
        }
        .cvl-panel-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin: 0 0 0.35rem;
          line-height: 1.3;
        }
        .cvl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.5rem 0.85rem;
          margin: 0 0 0.35rem;
          font-size: 0.7rem;
          color: var(--muted);
        }
        .cvl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.32rem;
        }
        .cvl-swatch {
          width: 10px;
          height: 10px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .cvl-swatch-line {
          width: 14px;
          height: 0;
          border-top: 2px dashed var(--chart-5, #7d6200);
          flex-shrink: 0;
        }
        .cvl-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .cvl-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.65rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .cvl-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.2rem;
        }
        .cvl-diagnosis p {
          margin: 0;
        }
        .cvl-footnote {
          margin-top: 0.55rem;
          font-size: 0.72rem;
          line-height: 1.45;
          color: var(--muted);
        }
        @media (max-width: 740px) {
          .cvl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .cvl-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .cvl-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.7rem;
          }
          .cvl-btn {
            min-height: 44px;
            padding: 0.45rem 0.78rem;
          }
          .cvl-range {
            min-height: 44px;
          }
        }
      `}</style>

      <div className="cvl-header">
        <div className="cvl-presets" role="group" aria-label="Cenários históricos de valorização do café">
          {COFFEE_VALORIZATION_PRESETS.map((preset) => {
            const active = isPresetActive(currentParams, preset.params);
            return (
              <button
                key={preset.id}
                type="button"
                className="cvl-btn"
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
          className="cvl-btn cvl-btn--reset"
          onClick={handleReset}
          aria-label="Restaurar parâmetros iniciais do laboratório"
        >
          Resetar
        </button>
      </div>

      <div className="cvl-controls-grid">
        <div className="cvl-control">
          <div className="cvl-control-top">
            <label className="cvl-label" htmlFor={`${uid}-drop`}>
              Queda do preço externo do café
            </label>
            <span className="cvl-pill">−{formatPt(externalPriceDropPct, 0)}%</span>
          </div>
          <input
            id={`${uid}-drop`}
            className="cvl-range"
            type="range"
            min={0}
            max={70}
            step={1}
            value={externalPriceDropPct}
            aria-label="Queda percentual do preço externo do café"
            onChange={(e) => setExternalPriceDropPct(Number(e.target.value))}
          />
          <div className="cvl-control-hint">
            Choque externo em moeda forte (em 1929–1931 a saca recuou cerca de 60% em ouro/dólar).
          </div>
        </div>

        <div className="cvl-control">
          <div className="cvl-control-top">
            <label className="cvl-label" htmlFor={`${uid}-fx`}>
              Desvalorização cambial
            </label>
            <span className="cvl-pill">+{formatPt(exchangeDevaluationPct, 0)}%</span>
          </div>
          <input
            id={`${uid}-fx`}
            className="cvl-range"
            type="range"
            min={0}
            max={60}
            step={1}
            value={exchangeDevaluationPct}
            aria-label="Desvalorização cambial em porcentagem"
            onChange={(e) => setExchangeDevaluationPct(Number(e.target.value))}
          />
          <div className="cvl-control-hint">
            Eleva a receita em mil-réis por dólar exportado e encarece manufaturados importados.
          </div>
        </div>

        <div className="cvl-control">
          <div className="cvl-control-top">
            <label className="cvl-label" htmlFor={`${uid}-stock`}>
              Compra pública de estoques
            </label>
            <span className="cvl-pill">{formatPt(govtStockPurchasePct, 0)}% da safra</span>
          </div>
          <input
            id={`${uid}-stock`}
            className="cvl-range"
            type="range"
            min={0}
            max={60}
            step={1}
            value={govtStockPurchasePct}
            aria-label="Percentual da safra adquirida pelo governo"
            onChange={(e) => setGovtStockPurchasePct(Number(e.target.value))}
          />
          <div className="cvl-control-hint">
            Fração da safra adquirida pelo Estado a P<sub>g</sub> = 85 u.m. (Q<sub>exp</sub> + Q<sub>est</sub> = Q).
          </div>
        </div>

        <div className="cvl-control">
          <div className="cvl-control-top">
            <label className="cvl-label" htmlFor={`${uid}-imp`}>
              Propensão marginal a importar (m)
            </label>
            <span className="cvl-pill">{formatPt(importPropensity, 2)}</span>
          </div>
          <input
            id={`${uid}-imp`}
            className="cvl-range"
            type="range"
            min={0.1}
            max={0.45}
            step={0.01}
            value={importPropensity}
            aria-label="Propensão marginal a importar m"
            onChange={(e) => setImportPropensity(Number(e.target.value))}
          />
          <div className="cvl-control-hint">
            Menor vazamento em importações amplia o multiplicador keynesiano interno.
          </div>
        </div>
      </div>

      <div className="cvl-metrics" aria-live="polite">
        <div className="cvl-metric">
          <div className="cvl-metric-label">Renda cafeeira (moeda nac.)</div>
          <div
            className="cvl-metric-value"
            data-tone={
              sim.localCoffeeIncomeIndex >= 80
                ? 'ok'
                : sim.localCoffeeIncomeIndex < 70
                  ? 'warn'
                  : undefined
            }
          >
            {formatPt(sim.localCoffeeIncomeIndex, 2)}
          </div>
          <div className="cvl-metric-sub">
            Exp. {formatPt(sim.exportLocalIncome, 2)} + Est. {formatPt(sim.govtPurchaseIncome, 2)} (Base 100)
          </div>
        </div>

        <div className="cvl-metric">
          <div className="cvl-metric-label">Receita externa (US$)</div>
          <div
            className="cvl-metric-value"
            data-tone={sim.usdRevenueIndex < 60 ? 'warn' : undefined}
          >
            {formatPt(sim.usdRevenueIndex, 1)}
          </div>
          <div className="cvl-metric-sub">
            Base 100 · Capacidade direta de importar
          </div>
        </div>

        <div className="cvl-metric">
          <div className="cvl-metric-label">Multiplicador interno (k)</div>
          <div
            className="cvl-metric-value"
            data-tone={sim.adjustedMultiplier >= 2.4 ? 'ok' : undefined}
          >
            {formatPt(sim.adjustedMultiplier, 2)}×
          </div>
          <div className="cvl-metric-sub">
            Ajustado 1/(0,20 + m) · Teto 1/m: {formatPt(sim.rawImportMultiplier, 2)}×
          </div>
        </div>

        <div className="cvl-metric">
          <div className="cvl-metric-label">Estímulo à indústria doméstica</div>
          <div
            className="cvl-metric-value"
            data-tone={
              sim.domesticIndustryStimulus >= 105
                ? 'ok'
                : sim.domesticIndustryStimulus < 80
                  ? 'warn'
                  : undefined
            }
          >
            {formatPt(sim.domesticIndustryStimulus, 1)}
          </div>
          <div className="cvl-metric-sub">
            Preço rel. importados: {formatPt(sim.importRelativePriceIndex, 0)}
          </div>
        </div>
      </div>

      <div className="cvl-viz-grid">
        {/* Painel 1: Comparação de índices (Base pré-choque = 100) */}
        <div className="cvl-panel">
          <h4 className="cvl-panel-title">① Receita externa, renda interna e estímulo industrial</h4>
          <p className="cvl-panel-sub">
            Índices com período pré-choque = 100 (linha tracejada).
          </p>
          <div className="cvl-legend">
            <span className="cvl-legend-item">
              <span className="cvl-swatch" style={{ background: 'var(--chart-2, #b85000)' }} />
              Receita US$
            </span>
            <span className="cvl-legend-item">
              <span className="cvl-swatch" style={{ background: 'var(--chart-1, #006ba4)' }} />
              Renda moeda nac.
            </span>
            <span className="cvl-legend-item">
              <span className="cvl-swatch" style={{ background: 'var(--chart-4, #9c3a70)' }} />
              Importados
            </span>
            <span className="cvl-legend-item">
              <span className="cvl-swatch" style={{ background: 'var(--chart-3, #007556)' }} />
              Indústria
            </span>
          </div>
          <svg
            className="cvl-svg"
            viewBox="0 0 380 222"
            role="img"
            aria-label={`Índices pós-choque em relação à base 100: receita externa em dólares ${formatPt(sim.usdRevenueIndex, 1)}, renda cafeeira em moeda nacional ${formatPt(sim.localCoffeeIncomeIndex, 1)}, preço relativo dos importados ${formatPt(sim.importRelativePriceIndex, 1)} e estímulo à indústria doméstica ${formatPt(sim.domesticIndustryStimulus, 1)}.`}
          >
            {barTicks.map((tick) => {
              const ty = mapBarY(tick);
              return (
                <g key={`bt-${tick}`}>
                  <line
                    x1={p1Left}
                    y1={ty}
                    x2={p1Right}
                    y2={ty}
                    stroke={tick === 100 ? 'var(--border-strong)' : 'var(--line)'}
                    strokeWidth={tick === 100 ? '1.3' : '1'}
                    strokeDasharray={tick === 100 ? '4 3' : undefined}
                  />
                  {tick === 100 ? (
                    <g>
                      <rect
                        x={2}
                        y={ty - 8}
                        width={p1Left - 6}
                        height={16}
                        rx={4}
                        fill="var(--accent-soft, #e5efea)"
                        stroke="var(--accent, #0f5560)"
                        strokeOpacity="0.45"
                        strokeWidth="1"
                      />
                      <text
                        x={2 + (p1Left - 6) / 2}
                        y={ty + 2.8}
                        textAnchor="middle"
                        fontSize="8.2"
                        fontWeight="700"
                        fill="var(--accent, #0f5560)"
                        fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                      >
                        Base 100
                      </text>
                    </g>
                  ) : (
                    <text
                      x={p1Left - 6}
                      y={ty + 3.5}
                      textAnchor="end"
                      fontSize="9.4"
                      fill="var(--muted)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      {tick}
                    </text>
                  )}
                </g>
              );
            })}

            {/* Eixos */}
            <line x1={p1Left} y1={p1Bottom} x2={p1Right} y2={p1Bottom} stroke="var(--border-strong)" strokeWidth="1.3" />
            <line x1={p1Left} y1={p1Top} x2={p1Left} y2={p1Bottom} stroke="var(--border-strong)" strokeWidth="1.3" />

            {/* Barras */}
            {barItems.map((item, idx) => {
              const slotW = p1W / barItems.length;
              const barW = Math.min(44, slotW * 0.56);
              const cx = p1Left + slotW * (idx + 0.5);
              const bx = cx - barW / 2;
              const by = mapBarY(item.value);
              const bh = Math.max(2, p1Bottom - by);

              // Na barra de renda em moeda nacional, destacamos a parcela de compra pública de estoques
              const isLocalIncome = item.key === 'brl';
              const govtH = isLocalIncome
                ? Math.min(bh, (sim.govtPurchaseIncome / barAxisMax) * p1H)
                : 0;

              return (
                <g key={item.key}>
                  <rect
                    x={bx}
                    y={by}
                    width={barW}
                    height={bh}
                    rx="3"
                    fill={item.color}
                    fillOpacity="0.88"
                  />
                  {isLocalIncome && govtH > 2 && (
                    <rect
                      x={bx}
                      y={by}
                      width={barW}
                      height={govtH}
                      rx="3"
                      fill="var(--paper)"
                      fillOpacity="0.28"
                      stroke={item.color}
                      strokeWidth="1.2"
                      strokeDasharray="3 2"
                    />
                  )}
                  <text
                    x={cx}
                    y={Math.max(p1Top + 10, by - 6)}
                    textAnchor="middle"
                    fontSize="10"
                    fontWeight="700"
                    fill={item.color}
                    paintOrder="stroke"
                    stroke="var(--surface)"
                    strokeWidth="3.5"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(item.value, 1)}
                  </text>
                  <text
                    x={cx}
                    y={p1Bottom + 14}
                    textAnchor="middle"
                    fontSize="9.1"
                    fontWeight="600"
                    fill="var(--ink)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {item.labelLine1}
                  </text>
                  <text
                    x={cx}
                    y={p1Bottom + 25}
                    textAnchor="middle"
                    fontSize="8.8"
                    fill="var(--muted)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {item.labelLine2}
                  </text>
                </g>
              );
            })}

            <text
              x={(p1Left + p1Right) / 2}
              y={216}
              textAnchor="middle"
              fontSize="9.1"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Topo hachurado em “Renda café” = compra pública ({formatPt(sim.govtPurchaseIncome, 1)} pts)
            </text>
          </svg>
        </div>

        {/* Painel 2: Curva do multiplicador interno k(m) */}
        <div className="cvl-panel">
          <h4 className="cvl-panel-title">② Multiplicador keynesiano interno vs. vazamento (m)</h4>
          <p className="cvl-panel-sub">
            Compressão das importações (queda de m) amplia o impacto interno da defesa da renda.
          </p>
          <div className="cvl-legend">
            <span className="cvl-legend-item">
              <span className="cvl-swatch" style={{ background: 'var(--chart-3, #007556)' }} />
              Ajustado: 1 / (0,20 + m)
            </span>
            <span className="cvl-legend-item">
              <span className="cvl-swatch-line" />
              Referência pura: 1 / m
            </span>
          </div>
          <svg
            className="cvl-svg"
            viewBox="0 0 380 222"
            role="img"
            aria-label={`Curva do multiplicador interno em função da propensão a importar m: para m igual a ${formatPt(importPropensity, 2)}, o multiplicador ajustado é ${formatPt(sim.adjustedMultiplier, 2)} vezes e o teto 1 sobre m é ${formatPt(sim.rawImportMultiplier, 2)} vezes.`}
          >
            {[1, 2, 3, 4].map((tick) => {
              const ty = mapKY(tick);
              return (
                <g key={`kt-${tick}`}>
                  <line
                    x1={p2Left}
                    y1={ty}
                    x2={p2Right}
                    y2={ty}
                    stroke="var(--line)"
                    strokeWidth="1"
                  />
                  <text
                    x={p2Left - 6}
                    y={ty + 3.5}
                    textAnchor="end"
                    fontSize="9.4"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(tick, 1)}×
                  </text>
                </g>
              );
            })}

            {/* Eixos */}
            <line x1={p2Left} y1={p2Bottom} x2={p2Right} y2={p2Bottom} stroke="var(--border-strong)" strokeWidth="1.3" />
            <line x1={p2Left} y1={p2Top} x2={p2Left} y2={p2Bottom} stroke="var(--border-strong)" strokeWidth="1.3" />

            {/* Ticks do eixo X (propensão a importar m) */}
            {[0.1, 0.2, 0.3, 0.4, 0.45].map((mv) => (
              <text
                key={`mx-${mv}`}
                x={mapMX(mv)}
                y={p2Bottom + 14}
                textAnchor="middle"
                fontSize="9.3"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                {formatPt(mv, 2)}
              </text>
            ))}

            {/* Área sob a curva ajustada */}
            <path d={kAdjArea} fill="var(--chart-3, #007556)" fillOpacity="0.11" />

            {/* Curva 1/m (tracejada) */}
            {kRawPath && (
              <path
                d={kRawPath}
                fill="none"
                stroke="var(--chart-5, #7d6200)"
                strokeWidth="1.9"
                strokeDasharray="5 3"
              />
            )}

            {/* Curva ajustada k = 1/(0,20 + m) */}
            <path
              d={kAdjPath}
              fill="none"
              stroke="var(--chart-3, #007556)"
              strokeWidth="2.5"
              strokeLinejoin="round"
            />

            {/* Guias do ponto atual */}
            <line
              x1={currMX}
              y1={currKY}
              x2={currMX}
              y2={p2Bottom}
              stroke="var(--accent)"
              strokeWidth="1.2"
              strokeDasharray="3 2"
            />
            <line
              x1={p2Left}
              y1={currKY}
              x2={currMX}
              y2={currKY}
              stroke="var(--accent)"
              strokeWidth="1.2"
              strokeDasharray="3 2"
            />
            <circle
              cx={currMX}
              cy={currKY}
              r="5.2"
              fill="var(--accent)"
              stroke="var(--surface)"
              strokeWidth="2"
            />

            {/* Rótulo direto do ponto atual */}
            <text
              x={currMX > p2Right - 96 ? currMX - 10 : currMX + 10}
              y={Math.max(p2Top + 14, currKY - 8)}
              textAnchor={currMX > p2Right - 96 ? 'end' : 'start'}
              fontSize="9.8"
              fontWeight="700"
              fill="var(--ink)"
              paintOrder="stroke"
              stroke="var(--surface)"
              strokeWidth="3.5"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              m = {formatPt(importPropensity, 2)} → k = {formatPt(sim.adjustedMultiplier, 2)}×
            </text>

            {/* Rótulo dos eixos */}
            <text
              x={14}
              y={(p2Top + p2Bottom) / 2}
              textAnchor="middle"
              fontSize="9.4"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 14 ${(p2Top + p2Bottom) / 2})`}
            >
              Multiplicador (×)
            </text>
            <text
              x={(p2Left + p2Right) / 2}
              y={214}
              textAnchor="middle"
              fontSize="9.3"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Propensão marginal a importar (m) · poupança interna s = 0,20
            </text>
          </svg>
        </div>
      </div>

      <div className="cvl-diagnosis" aria-live="polite">
        <div className="cvl-diagnosis-tag">Interpretação estrutural · {sim.regimeTag}</div>
        <p>{sim.diagnosis}</p>
      </div>

      <p className="cvl-footnote">
        Calibrado à Equação (2.1) e ao Exemplo 2.1: conservação estrita da safra (Q<sub>exp</sub> + Q<sub>est</sub> = Q = 1),
        renda pré-choque normalizada (R<sub>dom,0</sub> = 100 u.m.) e compras públicas ao preço doméstico de sustentação P<sub>g</sub> = 85 u.m.
        Escudo cambial e de estoques frente à receita em divisas: {formatSignedPt(sim.incomeShieldPp, 1)} pts.
      </p>
    </div>
  );
}

export const coffeeValorizationLabWidget: WidgetDefinition<CoffeeValorizationProps> = {
  id: 'coffee-valorization-lab',
  bookSlug: 'brasil-moderno',
  kind: 'interactive_lab',
  title: 'Valorização do café, defesa da renda e estímulo à indústria doméstica',
  propsSchema: coffeeValorizationPropsSchema,
  defaultProps: COFFEE_VALORIZATION_DEFAULT_PROPS,
  Component: CoffeeValorizationLabComponent,
};

export default coffeeValorizationLabWidget;
