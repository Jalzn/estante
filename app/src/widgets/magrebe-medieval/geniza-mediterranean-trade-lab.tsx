import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const genizaMediterraneanTradePropsSchema = z
  .object({
    contractType: z.enum(['suhba', 'qirad']).default('suhba'),
    shipSplit: z.number().int().min(1).max(5).default(3),
    season: z.enum(['summer', 'shoulder', 'winter']).default('summer'),
    routeRiskPct: z.number().min(5).max(35).default(12),
  })
  .strict();

export type GenizaMediterraneanTradeProps = z.infer<
  typeof genizaMediterraneanTradePropsSchema
>;

export const GENIZA_TRADE_DEFAULT_PROPS: GenizaMediterraneanTradeProps = {
  contractType: 'suhba',
  shipSplit: 3,
  season: 'summer',
  routeRiskPct: 12,
};

export interface GenizaPreset {
  id: 'summer_diversified' | 'single_ship' | 'winter_mare_clausum';
  label: string;
  params: GenizaMediterraneanTradeProps;
}

export const GENIZA_TRADE_PRESETS: readonly GenizaPreset[] = [
  {
    id: 'summer_diversified',
    label: 'Verão diversificado (Geniza)',
    params: {
      contractType: 'suhba',
      shipSplit: 3,
      season: 'summer',
      routeRiskPct: 12,
    },
  },
  {
    id: 'single_ship',
    label: 'Navio único (risco alto)',
    params: {
      contractType: 'qirad',
      shipSplit: 1,
      season: 'shoulder',
      routeRiskPct: 15,
    },
  },
  {
    id: 'winter_mare_clausum',
    label: 'Inverno mare clausum',
    params: {
      contractType: 'suhba',
      shipSplit: 4,
      season: 'winter',
      routeRiskPct: 18,
    },
  },
] as const;

export interface GenizaBinomialOutcome {
  arrivedShips: number;
  probability: number;
  investorNetProfitDinars: number;
}

export interface GenizaSimulationResult {
  lotCapitalDinars: number;
  seasonMultiplier: number;
  seasonLabel: string;
  effectiveRiskPerShip: number;
  totalRuinProb: number;
  singleShipRuinProb: number;
  ruinReductionFactor: number;
  fullArrivalProb: number;
  expectedNetReturnDinars: number;
  returnStdDevDinars: number;
  investorProfitSharePct: number;
  monitoringCostDinars: number;
  splitOverheadDinars: number;
  outcomes: GenizaBinomialOutcome[];
  regimeTag: string;
  diagnosis: string;
}

const LOT_CAPITAL_DINARS = 900;
// Margem líquida sobre cada fração desembarcada a salvo (alinhada ao Cap. 08 e cap08_verify.py: m = 25%)
const NET_MARGIN_PER_ARRIVED_UNIT = 0.25;
// Modelo analítico do Cap. 08: zero custo administrativo extra por navio e zero taxa de monitoramento
const SPLIT_ADMIN_COST_PER_EXTRA_SHIP = 0;
const SUHBA_MONITORING_COST = 0;
const QIRAD_MONITORING_COST = 0;
// Jurisprudência maliquita da comenda (qirad): 2/3 investidor e 1/3 agente apenas sobre lucro positivo
const QIRAD_INVESTOR_PROFIT_SHARE = 2 / 3;

const SEASON_META: Record<
  GenizaMediterraneanTradeProps['season'],
  { label: string; shortLabel: string; multiplier: number; hint: string }
> = {
  summer: {
    label: 'Verão (1,0× risco)',
    shortLabel: 'Verão (1,0×)',
    multiplier: 1.0,
    hint: 'Navegação regular (abr.–set.)',
  },
  shoulder: {
    label: 'Meia-estação (1,4×)',
    shortLabel: 'Meia-estação (1,4×)',
    multiplier: 1.4,
    hint: 'Outono/primavera instáveis',
  },
  winter: {
    label: 'Inverno mare clausum (2,2×)',
    shortLabel: 'Inverno (2,2×)',
    multiplier: 2.2,
    hint: 'Tempestades e rotas fechadas',
  },
};

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function binomialCoeff(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  if (k === 0 || k === n) return 1;
  let num = 1;
  let den = 1;
  const m = Math.min(k, n - k);
  for (let i = 1; i <= m; i += 1) {
    num *= n - m + i;
    den *= i;
  }
  return num / den;
}

function formatPt(value: number, digits = 1): string {
  const factor = Math.pow(10, digits);
  const rounded = Math.round((value + Math.sign(value) * 1e-12) * factor) / factor;
  const safe = Object.is(rounded, -0) ? 0 : rounded;
  const parts = safe.toFixed(digits).split('.');
  parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, '.');
  return digits > 0 ? `${parts[0]},${parts[1]}` : parts[0];
}

function formatSignedDinars(value: number, digits = 2): string {
  const factor = Math.pow(10, digits);
  const rounded = Math.round((value + Math.sign(value) * 1e-12) * factor) / factor;
  const safe = Object.is(rounded, -0) ? 0 : rounded;
  const prefix = safe > 0.004 ? '+' : safe < -0.004 ? '−' : '';
  return `${prefix}${formatPt(Math.abs(safe), digits)} din.`;
}

export function simulateGenizaTrade(
  params: GenizaMediterraneanTradeProps,
): GenizaSimulationResult {
  const k = Math.round(clamp(params.shipSplit, 1, 5));
  const baseRisk = clamp(params.routeRiskPct, 5, 35) / 100;
  const seasonInfo = SEASON_META[params.season];
  const effectiveRisk = clamp(baseRisk * seasonInfo.multiplier, 0.01, 0.85);
  const arrivalProb = 1 - effectiveRisk;

  const splitOverhead = SPLIT_ADMIN_COST_PER_EXTRA_SHIP * (k - 1);
  const monitoringCost =
    params.contractType === 'suhba' ? SUHBA_MONITORING_COST : QIRAD_MONITORING_COST;
  const investorProfitSharePct =
    params.contractType === 'suhba' ? 100 : (QIRAD_INVESTOR_PROFIT_SHARE * 100);

  const outcomes: GenizaBinomialOutcome[] = [];
  let expectedNet = 0;

  for (let j = 0; j <= k; j += 1) {
    const prob =
      binomialCoeff(k, j) * Math.pow(arrivalProb, j) * Math.pow(effectiveRisk, k - j);
    const grossLandingValue =
      (j / k) * LOT_CAPITAL_DINARS * (1 + NET_MARGIN_PER_ARRIVED_UNIT);
    const voyageOperationalNet =
      grossLandingValue - LOT_CAPITAL_DINARS - splitOverhead - monitoringCost;

    // No qirad (comenda), o agente recebe 1/3 do lucro líquido positivo, mas o prejuízo fortuito recai integralmente sobre o investidor.
    const investorNetProfit =
      params.contractType === 'qirad' && voyageOperationalNet > 0
        ? voyageOperationalNet * QIRAD_INVESTOR_PROFIT_SHARE
        : voyageOperationalNet;

    expectedNet += prob * investorNetProfit;
    outcomes.push({
      arrivedShips: j,
      probability: prob,
      investorNetProfitDinars: investorNetProfit,
    });
  }

  let variance = 0;
  for (const outcome of outcomes) {
    const diff = outcome.investorNetProfitDinars - expectedNet;
    variance += outcome.probability * diff * diff;
  }
  const returnStdDev = Math.sqrt(Math.max(0, variance));

  const totalRuinProb = outcomes[0]?.probability ?? Math.pow(effectiveRisk, k);
  const fullArrivalProb = outcomes[k]?.probability ?? Math.pow(arrivalProb, k);
  const singleShipRuinProb = effectiveRisk;
  const ruinReductionFactor =
    totalRuinProb > 1e-9 ? singleShipRuinProb / totalRuinProb : 1;

  let regimeTag: string;
  let diagnosis: string;

  if (params.season === 'winter' || effectiveRisk >= 0.25) {
    regimeTag = 'Risco marítimo severo (mare clausum / alta sinistralidade)';
    diagnosis = `Com risco efetivo de ${formatPt(effectiveRisk * 100, 1)}% por embarcação (acima do limiar de equilíbrio de 20,0% para margem de 25%), mesmo pulverizando o lote de 900 dinares em ${k} ${k === 1 ? 'navio' : 'navios'} o retorno líquido esperado (${formatSignedDinars(expectedNet)}) torna-se negativo. Nas cartas da Geniza do Cairo, os mercadores magrebinos evitavam embarques invernais precisamente porque o risco climático e corsário superava a margem comercial típica da travessia al-Mahdiyya–Palermo–Alexandria.`;
  } else if (k === 1) {
    regimeTag = 'Concentração perigosa em navio único';
    diagnosis = `Embarcar 900 dinares em um único casco expõe o mercador a ${formatPt(totalRuinProb * 100, 2)}% de probabilidade de perda total e a um desvio-padrão elevado (${formatPt(returnStdDev, 2)} dinares). As correspondências estudadas por Goitein e Goldberg mostram que mercadores experientes quase nunca arriscavam uma remessa valiosa inteira no mesmo convés.`;
  } else if (params.contractType === 'suhba' && expectedNet >= 60) {
    regimeTag = 'Rede de reciprocidade (suhba) + diversificação ótima';
    diagnosis = `Ao dividir o lote de 900 dinares em ${k} embarcações sob agência recíproca (suhba), o lucro esperado permanece estritamente invariante (${formatSignedDinars(expectedNet)}), mas a probabilidade de ruína total cai de ${formatPt(singleShipRuinProb * 100, 1)}% para ${formatPt(totalRuinProb * 100, 2)}% (redução de ${formatPt(ruinReductionFactor, 1)}×) e o desvio-padrão recua para ${formatPt(returnStdDev, 2)} dinares. Esse arranjo explica a coesão reputacional dos mercadores da Geniza entre Kairouan/al-Mahdiyya, Palermo e Fustat.`;
  } else if (params.contractType === 'qirad') {
    regimeTag = 'Comenda (qirad) com partilha 2/3 investidor · 1/3 agente';
    diagnosis = `Na comenda (qirad) segundo a jurisprudência maliquita, o agente viajante recebe 1/3 do lucro líquido positivo sem responder patrimonialmente por naufrágios fortuitos (que recaem sobre o investidor). Isso comprime o retorno esperado do capitalista (${formatSignedDinars(expectedNet)}) frente à suhba, mas permite operar fora do círculo imediato de reciprocidade familiar ou recrutar agentes sem capital próprio.`;
  } else {
    regimeTag = 'Equilíbrio intermediário de risco e retorno';
    diagnosis = `A fragmentação de 900 dinares em ${k} navios comprime o risco de ruína total para ${formatPt(totalRuinProb * 100, 2)}% e reduz a volatilidade da expedição (desvio-padrão de ${formatPt(returnStdDev, 2)} dinares), ainda que o risco efetivo da rota (${formatPt(effectiveRisk * 100, 1)}%) limite a margem média da operação (${formatSignedDinars(expectedNet)}).`;
  }

  return {
    lotCapitalDinars: LOT_CAPITAL_DINARS,
    seasonMultiplier: seasonInfo.multiplier,
    seasonLabel: seasonInfo.label,
    effectiveRiskPerShip: effectiveRisk,
    totalRuinProb,
    singleShipRuinProb,
    ruinReductionFactor,
    fullArrivalProb,
    expectedNetReturnDinars: expectedNet,
    returnStdDevDinars: returnStdDev,
    investorProfitSharePct,
    monitoringCostDinars: monitoringCost,
    splitOverheadDinars: splitOverhead,
    outcomes,
    regimeTag,
    diagnosis,
  };
}

function isPresetActive(
  current: GenizaMediterraneanTradeProps,
  preset: GenizaMediterraneanTradeProps,
): boolean {
  return (
    current.contractType === preset.contractType &&
    current.shipSplit === preset.shipSplit &&
    current.season === preset.season &&
    Math.abs(current.routeRiskPct - preset.routeRiskPct) < 0.5
  );
}

function GenizaMediterraneanTradeLabComponent(props: GenizaMediterraneanTradeProps) {
  const uid = useId();
  const [contractType, setContractType] = useState<
    GenizaMediterraneanTradeProps['contractType']
  >(props.contractType);
  const [shipSplit, setShipSplit] = useState<number>(props.shipSplit);
  const [season, setSeason] = useState<GenizaMediterraneanTradeProps['season']>(
    props.season,
  );
  const [routeRiskPct, setRouteRiskPct] = useState<number>(props.routeRiskPct);

  useEffect(() => {
    setContractType(props.contractType);
  }, [props.contractType]);

  useEffect(() => {
    setShipSplit(props.shipSplit);
  }, [props.shipSplit]);

  useEffect(() => {
    setSeason(props.season);
  }, [props.season]);

  useEffect(() => {
    setRouteRiskPct(props.routeRiskPct);
  }, [props.routeRiskPct]);

  const currentParams = useMemo<GenizaMediterraneanTradeProps>(
    () => ({ contractType, shipSplit, season, routeRiskPct }),
    [contractType, shipSplit, season, routeRiskPct],
  );

  const sim = useMemo(() => simulateGenizaTrade(currentParams), [currentParams]);

  const applyPreset = (preset: GenizaPreset) => {
    setContractType(preset.params.contractType);
    setShipSplit(preset.params.shipSplit);
    setSeason(preset.params.season);
    setRouteRiskPct(preset.params.routeRiskPct);
  };

  const handleReset = () => {
    setContractType(props.contractType);
    setShipSplit(props.shipSplit);
    setSeason(props.season);
    setRouteRiskPct(props.routeRiskPct);
  };

  // --- Geometria do Painel 2: Gráfico binomial ---
  const bLeft = 44;
  const bRight = 366;
  const bTop = 26;
  const bBottom = 170;
  const bW = bRight - bLeft;
  const bH = bBottom - bTop;

  const maxProbPct = Math.max(...sim.outcomes.map((o) => o.probability * 100), 10);
  const yAxisMax = Math.min(100, Math.max(40, Math.ceil((maxProbPct + 10) / 20) * 20));
  const yTicks = [0, yAxisMax * 0.25, yAxisMax * 0.5, yAxisMax * 0.75, yAxisMax].map(
    (v) => Math.round(v),
  );
  const mapProbY = (pct: number) => bBottom - (clamp(pct, 0, yAxisMax) / yAxisMax) * bH;

  // Coordenadas dos barcos estilizados ao longo das rotas do mapa (al-Mahdiyya <-> Palermo <-> Alexandria)
  const shipPositions = useMemo(() => {
    const slots: Array<{ x: number; y: number }> = [
      { x: 128, y: 82 },
      { x: 252, y: 82 },
      { x: 190, y: 146 },
      { x: 136, y: 140 },
      { x: 246, y: 140 },
    ];
    return slots.slice(0, shipSplit);
  }, [shipSplit]);

  const routeStroke =
    season === 'winter'
      ? 'var(--warn)'
      : season === 'shoulder'
        ? 'var(--chart-2, #b85000)'
        : 'var(--chart-1, #006ba4)';

  const routeDash =
    season === 'winter' ? '5 4' : season === 'shoulder' ? '7 3' : undefined;

  return (
    <div
      className="gmtl-root"
      role="region"
      aria-label="Laboratório interativo da rede comercial da Geniza do Cairo"
    >
      <style>{`
        .gmtl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .gmtl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .gmtl-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem;
        }
        .gmtl-btn {
          min-height: 44px;
          padding: 0.42rem 0.78rem;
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
        .gmtl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .gmtl-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .gmtl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .gmtl-btn--reset:hover {
          color: var(--ink);
        }
        .gmtl-btn:focus-visible,
        .gmtl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .gmtl-controls-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem 1.35rem;
          padding: 0.85rem 0;
          border-bottom: 1px solid var(--line);
        }
        .gmtl-control {
          min-width: 0;
        }
        .gmtl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.5rem;
          margin-bottom: 0.3rem;
        }
        .gmtl-label {
          font-size: 0.82rem;
          font-weight: 600;
          color: var(--ink);
        }
        .gmtl-control-hint {
          font-size: 0.72rem;
          color: var(--muted);
          margin-top: 0.2rem;
          line-height: 1.35;
        }
        .gmtl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.1rem 0.5rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .gmtl-segmented {
          display: flex;
          flex-wrap: wrap;
          gap: 0.38rem;
        }
        .gmtl-seg-btn {
          flex: 1 1 auto;
          min-height: 44px;
          padding: 0.4rem 0.62rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: var(--surface);
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 0.78rem;
          font-weight: 600;
          cursor: pointer;
          text-align: center;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .gmtl-seg-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .gmtl-seg-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .gmtl-seg-btn:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .gmtl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          min-height: 44px;
          display: block;
        }
        .gmtl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.55rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .gmtl-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.58rem 0.68rem;
          min-width: 0;
        }
        .gmtl-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .gmtl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.02rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .gmtl-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .gmtl-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .gmtl-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.18rem;
          line-height: 1.25;
        }
        .gmtl-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .gmtl-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.68rem 0.72rem 0.58rem;
          min-width: 0;
        }
        .gmtl-panel-title {
          font-size: 0.79rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.16rem;
          line-height: 1.3;
        }
        .gmtl-panel-sub {
          font-size: 0.71rem;
          color: var(--muted);
          margin: 0 0 0.42rem;
          line-height: 1.3;
        }
        .gmtl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.8rem;
          margin: 0 0 0.35rem;
          font-size: 0.7rem;
          color: var(--muted);
        }
        .gmtl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.3rem;
        }
        .gmtl-swatch {
          width: 10px;
          height: 10px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .gmtl-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .gmtl-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.68rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .gmtl-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.22rem;
        }
        .gmtl-diagnosis p {
          margin: 0;
        }
        .gmtl-footnote {
          margin: 0.55rem 0 0;
          font-size: 0.72rem;
          line-height: 1.45;
          color: var(--muted);
        }
        @media (max-width: 740px) {
          .gmtl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .gmtl-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .gmtl-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.75rem;
          }
        }
      `}</style>

      <div className="gmtl-header">
        <div
          className="gmtl-presets"
          role="group"
          aria-label="Cenários comerciais da Geniza do Cairo"
        >
          {GENIZA_TRADE_PRESETS.map((preset) => {
            const active = isPresetActive(currentParams, preset.params);
            return (
              <button
                key={preset.id}
                type="button"
                className="gmtl-btn"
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
          className="gmtl-btn gmtl-btn--reset"
          onClick={handleReset}
          aria-label="Restaurar parâmetros iniciais do laboratório"
        >
          Resetar
        </button>
      </div>

      <div className="gmtl-controls-grid">
        <div className="gmtl-control">
          <div className="gmtl-control-top">
            <span className="gmtl-label" id={`${uid}-contract-lbl`}>
              Tipo de contrato mercantil
            </span>
            <span className="gmtl-pill">
              {contractType === 'suhba' ? 'Suhba (100% lucro)' : 'Qirad (2/3 · 1/3)'}
            </span>
          </div>
          <div
            className="gmtl-segmented"
            role="group"
            aria-labelledby={`${uid}-contract-lbl`}
          >
            <button
              type="button"
              className="gmtl-seg-btn"
              data-active={contractType === 'suhba'}
              aria-pressed={contractType === 'suhba'}
              onClick={() => setContractType('suhba')}
            >
              Suhba (reciprocidade)
            </button>
            <button
              type="button"
              className="gmtl-seg-btn"
              data-active={contractType === 'qirad'}
              aria-pressed={contractType === 'qirad'}
              onClick={() => setContractType('qirad')}
            >
              Qirad (comenda 2/3–1/3)
            </button>
          </div>
          <div className="gmtl-control-hint">
            Suhba: agência recíproca sem comissão (100% do lucro ao investidor). Qirad:
            partilha 2/3 investidor e 1/3 agente apenas sobre o lucro positivo (prejuízo
            fortuito recai sobre o capital).
          </div>
        </div>

        <div className="gmtl-control">
          <div className="gmtl-control-top">
            <span className="gmtl-label" id={`${uid}-season-lbl`}>
              Estação da travessia
            </span>
            <span className="gmtl-pill">{SEASON_META[season].shortLabel}</span>
          </div>
          <div
            className="gmtl-segmented"
            role="group"
            aria-labelledby={`${uid}-season-lbl`}
          >
            {(['summer', 'shoulder', 'winter'] as const).map((s) => (
              <button
                key={s}
                type="button"
                className="gmtl-seg-btn"
                data-active={season === s}
                aria-pressed={season === s}
                onClick={() => setSeason(s)}
              >
                {s === 'summer'
                  ? 'Verão (1×)'
                  : s === 'shoulder'
                    ? 'Meia (1,4×)'
                    : 'Inverno (2,2×)'}
              </button>
            ))}
          </div>
          <div className="gmtl-control-hint">
            {SEASON_META[season].hint} — multiplica o risco base de naufrágio e corso por{' '}
            {formatPt(sim.seasonMultiplier, 1)}×.
          </div>
        </div>

        <div className="gmtl-control">
          <div className="gmtl-control-top">
            <label className="gmtl-label" htmlFor={`${uid}-split`}>
              Fragmentação da carga em navios (k)
            </label>
            <span className="gmtl-pill">
              {shipSplit} {shipSplit === 1 ? 'navio' : 'navios'}
            </span>
          </div>
          <input
            id={`${uid}-split`}
            className="gmtl-range"
            type="range"
            min={1}
            max={5}
            step={1}
            value={shipSplit}
            aria-label="Número de navios para dividir a carga"
            onChange={(e) => setShipSplit(Number(e.target.value))}
          />
          <div className="gmtl-control-hint">
            Cada embarcação transporta {formatPt(LOT_CAPITAL_DINARS / shipSplit, 0)} dinares
            do lote de 900 dinares (sem taxa extra por casco: em <em>suhba</em>, E[R] é
            estritamente invariante a k).
          </div>
        </div>

        <div className="gmtl-control">
          <div className="gmtl-control-top">
            <label className="gmtl-label" htmlFor={`${uid}-risk`}>
              Risco base por navio (p₀)
            </label>
            <span className="gmtl-pill">{formatPt(routeRiskPct, 0)}%</span>
          </div>
          <input
            id={`${uid}-risk`}
            className="gmtl-range"
            type="range"
            min={5}
            max={35}
            step={1}
            value={routeRiskPct}
            aria-label="Risco base percentual por navio"
            onChange={(e) => setRouteRiskPct(Number(e.target.value))}
          />
          <div className="gmtl-control-hint">
            Sinistralidade básica (naufrágio, corsários ou confisco); risco efetivo ajustado
            pela estação: {formatPt(sim.effectiveRiskPerShip * 100, 1)}%.
          </div>
        </div>
      </div>

      <div className="gmtl-metrics" aria-live="polite">
        <div className="gmtl-metric">
          <div className="gmtl-metric-label">Retorno líquido esperado</div>
          <div
            className="gmtl-metric-value"
            data-tone={
              sim.expectedNetReturnDinars >= 60
                ? 'ok'
                : sim.expectedNetReturnDinars < 0
                  ? 'warn'
                  : undefined
            }
          >
            {formatSignedDinars(sim.expectedNetReturnDinars)}
          </div>
          <div className="gmtl-metric-sub">
            Lote de 900 din. · Desvio-padrão ±{formatPt(sim.returnStdDevDinars, 2)} din.
          </div>
        </div>

        <div className="gmtl-metric">
          <div className="gmtl-metric-label">Probabilidade de ruína total</div>
          <div
            className="gmtl-metric-value"
            data-tone={
              sim.totalRuinProb <= 0.01
                ? 'ok'
                : sim.totalRuinProb >= 0.08
                  ? 'warn'
                  : undefined
            }
          >
            {formatPt(sim.totalRuinProb * 100, 2)}%
          </div>
          <div className="gmtl-metric-sub">
            {shipSplit > 1
              ? `${formatPt(sim.ruinReductionFactor, 1)}× menor que navio único (${formatPt(sim.singleShipRuinProb * 100, 1)}%)`
              : 'Sem diversificação (p_ef¹)'}
          </div>
        </div>

        <div className="gmtl-metric">
          <div className="gmtl-metric-label">Lucro retido pelo investidor</div>
          <div className="gmtl-metric-value">
            {contractType === 'suhba' ? '100%' : '2/3 (66,7%)'}
          </div>
          <div className="gmtl-metric-sub">
            {contractType === 'suhba'
              ? 'Suhba · reciprocidade sem comissão'
              : 'Qirad · 1/3 do lucro positivo ao agente'}
          </div>
        </div>

        <div className="gmtl-metric">
          <div className="gmtl-metric-label">Chegada íntegra (k de k)</div>
          <div
            className="gmtl-metric-value"
            data-tone={
              sim.fullArrivalProb >= 0.55
                ? 'ok'
                : sim.fullArrivalProb < 0.25
                  ? 'warn'
                  : undefined
            }
          >
            {formatPt(sim.fullArrivalProb * 100, 1)}%
          </div>
          <div className="gmtl-metric-sub">
            Risco efetivo p_ef = {formatPt(sim.effectiveRiskPerShip * 100, 1)}% / navio
          </div>
        </div>
      </div>

      <div className="gmtl-viz-grid">
        {/* Painel 1: Mapa esquemático do triângulo comercial da Geniza */}
        <div className="gmtl-panel">
          <h4 className="gmtl-panel-title">
            ① Triângulo marítimo da Geniza ({shipSplit}{' '}
            {shipSplit === 1 ? 'navio ativo' : 'navios ativos'})
          </h4>
          <p className="gmtl-panel-sub">
            Fluxo de fardos fragmentados entre Ifriqiya, Sicília e Egito.
          </p>
          <svg
            className="gmtl-svg"
            viewBox="0 0 380 218"
            role="img"
            aria-label={`Mapa esquemático ligando al-Mahdiyya e Kairouan, Palermo e Alexandria e Fustat com ${shipSplit} navios na estação ${sim.seasonLabel} e risco efetivo de ${formatPt(sim.effectiveRiskPerShip * 100, 1)} por cento por embarcação.`}
          >
            {/* Fundo do mar Mediterrâneo */}
            <rect
              x="8"
              y="10"
              width="364"
              height="196"
              rx="8"
              fill="var(--surface-elevated, var(--paper))"
              stroke="var(--line)"
              strokeWidth="1"
            />
            {/* Perfis estilizados de costa (norte-africano ao sul, Sicília ao topo-centro) */}
            <path
              d="M 8 158 Q 68 148 110 176 Q 190 192 268 176 Q 320 162 372 174 L 372 206 L 8 206 Z"
              fill="var(--accent-soft)"
              fillOpacity="0.65"
            />
            <path
              d="M 164 46 L 216 40 L 204 66 L 172 62 Z"
              fill="var(--accent-soft)"
              stroke="var(--border-strong)"
              strokeWidth="1"
            />

            {/* Rótulo discreto do mar */}
            <text
              x="190"
              y="114"
              textAnchor="middle"
              fontSize="9"
              fontStyle="italic"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Mar Mediterrâneo Central
            </text>

            {/* Rotas curvas entre os 3 polos */}
            <path
              d="M 76 150 Q 124 94 182 56"
              fill="none"
              stroke={routeStroke}
              strokeWidth="2.1"
              strokeDasharray={routeDash}
            />
            <path
              d="M 198 56 Q 258 92 310 150"
              fill="none"
              stroke={routeStroke}
              strokeWidth="2.1"
              strokeDasharray={routeDash}
            />
            <path
              d="M 82 156 Q 192 128 304 156"
              fill="none"
              stroke={routeStroke}
              strokeWidth="1.9"
              strokeDasharray={routeDash ?? '4 3'}
              strokeOpacity="0.82"
            />

            {/* Barcos estilizados (k unidades) */}
            {shipPositions.map((pos, idx) => (
              <g key={`ship-${idx}`} transform={`translate(${pos.x}, ${pos.y})`}>
                {/* Casco */}
                <path
                  d="M -10 2 L 10 2 L 7 7 L -7 7 Z"
                  fill="var(--ink)"
                />
                {/* Vela latina */}
                <path
                  d="M -1 1 L -1 -11 L 9 0 Z"
                  fill="var(--accent)"
                  stroke="var(--surface)"
                  strokeWidth="0.8"
                />
                <circle
                  cx="0"
                  cy="13"
                  r="6.5"
                  fill="var(--surface)"
                  stroke="var(--border-strong)"
                  strokeWidth="1"
                />
                <text
                  x="0"
                  y="16"
                  textAnchor="middle"
                  fontSize="7.8"
                  fontWeight="700"
                  fill="var(--ink)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {idx + 1}
                </text>
              </g>
            ))}

            {/* Nó 1: al-Mahdiyya / Kairouan */}
            <circle
              cx="74"
              cy="154"
              r="6.5"
              fill="var(--chart-2, #b85000)"
              stroke="var(--paper)"
              strokeWidth="2"
            />
            <text
              x="74"
              y="175"
              textAnchor="middle"
              fontSize="9.6"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              al-Mahdiyya
            </text>
            <text
              x="74"
              y="187"
              textAnchor="middle"
              fontSize="8.4"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Kairouan (Ifriqiya)
            </text>

            {/* Nó 2: Palermo */}
            <circle
              cx="190"
              cy="54"
              r="6.5"
              fill="var(--chart-3, #007556)"
              stroke="var(--paper)"
              strokeWidth="2"
            />
            <text
              x="190"
              y="26"
              textAnchor="middle"
              fontSize="9.6"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Palermo (Sicília)
            </text>

            {/* Nó 3: Alexandria / Fustat */}
            <circle
              cx="308"
              cy="154"
              r="6.5"
              fill="var(--chart-1, #006ba4)"
              stroke="var(--paper)"
              strokeWidth="2"
            />
            <text
              x="308"
              y="175"
              textAnchor="middle"
              fontSize="9.6"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Alexandria
            </text>
            <text
              x="308"
              y="187"
              textAnchor="middle"
              fontSize="8.4"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Fustat (Cairo)
            </text>

            {/* Selo superior esquerdo: risco por navio */}
            <rect
              x="16"
              y="18"
              width="102"
              height="32"
              rx="5"
              fill="var(--surface)"
              stroke="var(--line)"
              strokeWidth="1"
            />
            <text
              x="23"
              y="31"
              fontSize="8.1"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Risco efetivo / navio
            </text>
            <text
              x="23"
              y="44"
              fontSize="10.2"
              fontWeight="700"
              fill={season === 'winter' ? 'var(--warn)' : 'var(--ink)'}
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              p_ef = {formatPt(sim.effectiveRiskPerShip * 100, 1)}%
            </text>

            {/* Selo superior direito: ruína total */}
            <rect
              x="258"
              y="18"
              width="106"
              height="32"
              rx="5"
              fill={sim.totalRuinProb >= 0.08 ? 'var(--warn-soft)' : 'var(--ok-soft)'}
              stroke={sim.totalRuinProb >= 0.08 ? 'var(--warn)' : 'var(--ok)'}
              strokeOpacity="0.55"
              strokeWidth="1"
            />
            <text
              x="265"
              y="31"
              fontSize="8.1"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Ruína total (p_ef^{shipSplit})
            </text>
            <text
              x="265"
              y="44"
              fontSize="10.2"
              fontWeight="700"
              fill={sim.totalRuinProb >= 0.08 ? 'var(--warn)' : 'var(--ok)'}
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {formatPt(sim.totalRuinProb * 100, 2)}%
            </text>
          </svg>
        </div>

        {/* Painel 2: Distribuição binomial dos navios que chegam a salvo */}
        <div className="gmtl-panel">
          <h4 className="gmtl-panel-title">
            ② Distribuição binomial de navios que chegam a salvo
          </h4>
          <p className="gmtl-panel-sub">
            Probabilidade P(S = j) para j ∈ &#123;0, …, {shipSplit}&#125; navios intactos.
          </p>
          <div className="gmtl-legend">
            <span className="gmtl-legend-item">
              <span className="gmtl-swatch" style={{ background: 'var(--warn)' }} />
              Ruína total (j = 0)
            </span>
            <span className="gmtl-legend-item">
              <span
                className="gmtl-swatch"
                style={{ background: 'var(--chart-1, #006ba4)' }}
              />
              Chegada parcial
            </span>
            <span className="gmtl-legend-item">
              <span
                className="gmtl-swatch"
                style={{ background: 'var(--chart-3, #007556)' }}
              />
              Chegada íntegra (j = {shipSplit})
            </span>
          </div>
          <svg
            className="gmtl-svg"
            viewBox="0 0 380 222"
            role="img"
            aria-label={`Gráfico de barras da distribuição binomial para ${shipSplit} navios: probabilidade de ruína total (0 navios) é ${formatPt(sim.totalRuinProb * 100, 2)} por cento e probabilidade de chegada íntegra (${shipSplit} navios) é ${formatPt(sim.fullArrivalProb * 100, 1)} por cento.`}
          >
            {/* Grade horizontal */}
            {yTicks.map((tick) => {
              const ty = mapProbY(tick);
              return (
                <g key={`yt-${tick}`}>
                  <line
                    x1={bLeft}
                    y1={ty}
                    x2={bRight}
                    y2={ty}
                    stroke="var(--line)"
                    strokeWidth="1"
                  />
                  <text
                    x={bLeft - 6}
                    y={ty + 3.2}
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

            {/* Eixos */}
            <line
              x1={bLeft}
              y1={bBottom}
              x2={bRight}
              y2={bBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />
            <line
              x1={bLeft}
              y1={bTop}
              x2={bLeft}
              y2={bBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />

            {/* Barras */}
            {sim.outcomes.map((outcome, idx) => {
              const slotW = bW / sim.outcomes.length;
              const barW = Math.min(44, slotW * 0.58);
              const cx = bLeft + slotW * (idx + 0.5);
              const bx = cx - barW / 2;
              const pct = outcome.probability * 100;
              const by = mapProbY(pct);
              const bh = Math.max(2, bBottom - by);

              const fill =
                outcome.arrivedShips === 0
                  ? 'var(--warn)'
                  : outcome.arrivedShips === shipSplit
                    ? 'var(--chart-3, #007556)'
                    : 'var(--chart-1, #006ba4)';

              const pctLabel =
                outcome.arrivedShips === 0
                  ? `${formatPt(pct, 2)}%`
                  : `${formatPt(pct, 1)}%`;

              return (
                <g key={`bar-${outcome.arrivedShips}`}>
                  <rect
                    x={bx}
                    y={by}
                    width={barW}
                    height={bh}
                    rx="3"
                    fill={fill}
                    fillOpacity="0.9"
                  />
                  <text
                    x={cx}
                    y={Math.max(bTop + 10, by - 6)}
                    textAnchor="middle"
                    fontSize="9.2"
                    fontWeight="700"
                    fill={fill}
                    paintOrder="stroke"
                    stroke="var(--surface)"
                    strokeWidth="3.2"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {pctLabel}
                  </text>
                  <text
                    x={cx}
                    y={bBottom + 15}
                    textAnchor="middle"
                    fontSize="9.3"
                    fontWeight="600"
                    fill="var(--ink)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    j = {outcome.arrivedShips}
                  </text>
                  <text
                    x={cx}
                    y={bBottom + 27}
                    textAnchor="middle"
                    fontSize="8.1"
                    fill="var(--muted)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {outcome.arrivedShips === 0
                      ? 'Ruína'
                      : outcome.arrivedShips === shipSplit
                        ? 'Íntegro'
                        : 'Parcial'}
                  </text>
                </g>
              );
            })}

            <text
              x={(bLeft + bRight) / 2}
              y={216}
              textAnchor="middle"
              fontSize="8.8"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Navios salvos (j) · Redução exponencial da ruína: {formatPt(sim.singleShipRuinProb * 100, 1)}% →{' '}
              {formatPt(sim.totalRuinProb * 100, 2)}%
            </text>
          </svg>
        </div>
      </div>

      <div className="gmtl-diagnosis" aria-live="polite">
        <div className="gmtl-diagnosis-tag">Interpretação histórica · {sim.regimeTag}</div>
        <p>{sim.diagnosis}</p>
      </div>

      <p className="gmtl-footnote">
        Modelo analítico pedagógico sincronizado com o Capítulo 08 e o Apêndice C a partir
        dos documentos mercantis da Geniza do Cairo estudados por S. D. Goitein (1967) e
        Jessica Goldberg (2012). Parâmetros estilizados sobre lote padrão de C = 900 dinares
        e margem líquida m = 25% sobre parcelas desembarcadas (sem custos administrativos
        adicionais por navio, preservando E[R] invariante a k em <em>suhba</em>), sob
        independência entre cascos e regra jurídica maliquita do <em>qirad</em> com partilha
        2/3 investidor e 1/3 agente apenas sobre o lucro líquido positivo.
      </p>
    </div>
  );
}

export const genizaMediterraneanTradeLabWidget: WidgetDefinition<GenizaMediterraneanTradeProps> = {
  id: 'geniza-mediterranean-trade-lab',
  bookSlug: 'magrebe-medieval',
  kind: 'interactive_lab',
  title: 'Rede comercial da Geniza do Cairo: contratos e diversificação marítima',
  propsSchema: genizaMediterraneanTradePropsSchema,
  defaultProps: GENIZA_TRADE_DEFAULT_PROPS,
  Component: GenizaMediterraneanTradeLabComponent,
};

export default genizaMediterraneanTradeLabWidget;
