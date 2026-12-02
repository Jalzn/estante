import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const dualTrackPricePropsSchema = z
  .object({
    mode: z.enum(['dual_track', 'shock_therapy']).default('dual_track'),
    planShare: z.number().min(0).max(90).default(60),
    supplyElasticity: z.number().min(0.2).max(2.5).default(1.2),
    reformYear: z.number().min(0).max(15).default(4),
  })
  .strict();

export type DualTrackPriceProps = z.infer<typeof dualTrackPricePropsSchema>;
export type ReformMode = DualTrackPriceProps['mode'];

export const DUAL_TRACK_DEFAULT_PROPS: DualTrackPriceProps = {
  mode: 'dual_track',
  planShare: 60,
  supplyElasticity: 1.2,
  reformYear: 4,
};

export interface MarketSnapshot {
  year: number;
  demandIntercept: number;
  supplySlope: number;
  supplyShiftQ: number;
  planQuotaQ: number;
  planPrice: number;
  marketPrice: number;
  totalOutputQ: number;
  outputIndex: number;
  effectivePlanSharePct: number;
  averagePrice: number;
  shortTermInflationPct: number;
  arbitrageRent: number;
  arbitrageRentSharePct: number;
  efficiencyGainIndex: number;
}

export interface DualTrackSimulation {
  active: MarketSnapshot;
  dualCurrent: MarketSnapshot;
  shockCurrent: MarketSnapshot;
  dualSeries: MarketSnapshot[];
  shockSeries: MarketSnapshot[];
  diagnosisTitle: string;
  diagnosisText: string;
}

const BASE_DEMAND_INTERCEPT = 200;
const DEMAND_SLOPE = 1.0;
const BASE_PRICE = 100;
const BASE_OUTPUT = 100;
const INITIAL_PLAN_PRICE = 50;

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

export function demandPriceAt(q: number, year: number): number {
  const a = BASE_DEMAND_INTERCEPT + 2.8 * year;
  return Math.max(0, a - DEMAND_SLOPE * q);
}

export function supplyPriceAt(q: number, shiftQ: number, elasticity: number): number {
  const slope = 1.0 / clamp(elasticity, 0.2, 2.5);
  return Math.max(15, BASE_PRICE + slope * (q - shiftQ));
}

function solveEquilibrium(
  year: number,
  shiftQ: number,
  elasticity: number,
): { qStar: number; pStar: number; demandIntercept: number; supplySlope: number } {
  const eps = clamp(elasticity, 0.2, 2.5);
  const demandIntercept = BASE_DEMAND_INTERCEPT + 2.8 * year;
  const supplySlope = 1.0 / eps;

  // Interseção: demandIntercept - Q = BASE_PRICE + (1/eps) * (Q - shiftQ)
  const rawQ = (eps * (demandIntercept - BASE_PRICE) + shiftQ) / (1 + eps);
  const qStar = clamp(rawQ, 28, 178);
  const pStar = clamp(demandIntercept - DEMAND_SLOPE * qStar, 22, 195);

  return { qStar, pStar, demandIntercept, supplySlope };
}

export function simulateModeAtYear(
  mode: ReformMode,
  planShare: number,
  supplyElasticity: number,
  year: number,
): MarketSnapshot {
  const clampedPlan = clamp(planShare, 0, 90);
  const eps = clamp(supplyElasticity, 0.2, 2.5);
  const t = clamp(year, 0, 15);

  // Preço médio administrado pré-reforma (referência para salto inflacionário)
  const preReformAvgPrice =
    (clampedPlan / 100) * INITIAL_PLAN_PRICE + (1 - clampedPlan / 100) * BASE_PRICE;

  if (mode === 'dual_track') {
    // Expansão gradual na margem: entrada de TVEs e produção extraplano sem colapso das cadeias incumbentes
    const supplyShiftQ = BASE_OUTPUT + t * (3.0 + 2.35 * eps);
    const { qStar, pStar, demandIntercept, supplySlope } = solveEquilibrium(t, supplyShiftQ, eps);

    // Cota física congelada no início e gradualmente absorvida/liberalizada ao longo da década
    const planQuotaQ =
      clampedPlan <= 0
        ? 0
        : Math.min(qStar * 0.95, clampedPlan * Math.max(0.08, 1 - 0.055 * t));

    // Preço administrado é reajustado gradualmente até convergir com o mercado
    const planPrice =
      planQuotaQ <= 0 ? pStar : Math.min(pStar, INITIAL_PLAN_PRICE + 2.3 * t);

    const effectivePlanSharePct = qStar > 0 ? (planQuotaQ / qStar) * 100 : 0;
    const marketVolume = Math.max(0, qStar - planQuotaQ);
    const averagePrice =
      qStar > 0 ? (planQuotaQ * planPrice + marketVolume * pStar) / qStar : pStar;

    // Renda potencial de arbitragem oficial (guandao): diferencial de preços × cota planejada
    const arbitrageRent = Math.max(0, pStar - planPrice) * planQuotaQ;
    const totalMarketValue = Math.max(1, pStar * qStar);
    const arbitrageRentSharePct = (arbitrageRent / totalMarketValue) * 100;

    // Inflação anual de curto prazo: moderada pela âncora da cota, com leve pico nos anos iniciais
    const priceGapRatio = Math.max(0, (averagePrice - preReformAvgPrice) / Math.max(30, preReformAvgPrice));
    const initialAdjustment = Math.exp(-0.34 * t);
    const shortTermInflationPct = clamp(
      2.8 + 11.5 * initialAdjustment * (0.45 + 0.85 * priceGapRatio) + 3.2 * (1 - clampedPlan / 100) * initialAdjustment / Math.sqrt(eps),
      1.8,
      26.0,
    );

    // Ganho líquido de eficiência (índice de excedente social vs. economia puramente racionada no Ano 0)
    // Reforma dual-track é Pareto-melhorante (Lau, Qian & Roland): cota protege incumbentes e margem gera excedente
    const marginalOutputGain = Math.max(0, qStar - Math.min(BASE_OUTPUT, clampedPlan));
    const distortionCost = 0.24 * arbitrageRentSharePct;
    const efficiencyGainIndex = clamp(
      4.5 + 0.58 * marginalOutputGain + 1.8 * t - distortionCost,
      -5,
      95,
    );

    return {
      year: t,
      demandIntercept,
      supplySlope,
      supplyShiftQ,
      planQuotaQ,
      planPrice,
      marketPrice: pStar,
      totalOutputQ: qStar,
      outputIndex: (qStar / BASE_OUTPUT) * 100,
      effectivePlanSharePct,
      averagePrice,
      shortTermInflationPct,
      arbitrageRent,
      arbitrageRentSharePct,
      efficiencyGainIndex,
    };
  }

  // Modo Terapia de Choque: abolição imediata das cotas (planQuotaQ = 0)
  // Gera choque de desorganização proporcional à dependência prévia do plano e inversamente proporcional à elasticidade
  const disorgMagnitude = clamp(
    (clampedPlan / 100) * (35 + 17 / Math.max(0.35, eps)),
    0,
    60,
  );
  const shockFactor = (0.55 + 0.95 * t) * Math.exp(-0.42 * t);
  const longRunRecovery = Math.max(0, t - 2.4) * (2.55 + 2.05 * eps);
  const supplyShiftQ = BASE_OUTPUT - disorgMagnitude * shockFactor + longRunRecovery;

  const { qStar, pStar, demandIntercept, supplySlope } = solveEquilibrium(t, supplyShiftQ, eps);

  // Salto inflacionário severo nos primeiros 1–3 anos ao liberar preços sob oferta contraída
  const immediateJump = Math.max(0, (pStar - preReformAvgPrice) / Math.max(30, preReformAvgPrice));
  const inflationDecay = Math.exp(-0.46 * Math.max(0, t - 0.6));
  const shortTermInflationPct = clamp(
    3.5 + immediateJump * 78 * inflationDecay + disorgMagnitude * 0.48 * inflationDecay,
    2.5,
    145.0,
  );

  // Perda inicial severa de excedente durante a recessão transformacional, recuperando-se no médio/longo prazo
  const outputDelta = qStar - BASE_OUTPUT;
  const efficiencyGainIndex = clamp(
    1.15 * outputDelta + Math.max(0, t - 4) * 2.1,
    -55,
    85,
  );

  return {
    year: t,
    demandIntercept,
    supplySlope,
    supplyShiftQ,
    planQuotaQ: 0,
    planPrice: pStar,
    marketPrice: pStar,
    totalOutputQ: qStar,
    outputIndex: (qStar / BASE_OUTPUT) * 100,
    effectivePlanSharePct: 0,
    averagePrice: pStar,
    shortTermInflationPct,
    arbitrageRent: 0,
    arbitrageRentSharePct: 0,
    efficiencyGainIndex,
  };
}

export function simulateDualTrackEconomy(props: DualTrackPriceProps): DualTrackSimulation {
  const dualSeries: MarketSnapshot[] = [];
  const shockSeries: MarketSnapshot[] = [];

  for (let y = 0; y <= 15; y += 1) {
    dualSeries.push(simulateModeAtYear('dual_track', props.planShare, props.supplyElasticity, y));
    shockSeries.push(
      simulateModeAtYear('shock_therapy', props.planShare, props.supplyElasticity, y),
    );
  }

  const yearIdx = Math.round(clamp(props.reformYear, 0, 15));
  const dualCurrent = dualSeries[yearIdx];
  const shockCurrent = shockSeries[yearIdx];
  const active = props.mode === 'dual_track' ? dualCurrent : shockCurrent;

  let diagnosisTitle: string;
  let diagnosisText: string;

  if (props.mode === 'dual_track') {
    if (props.planShare === 0) {
      diagnosisTitle = 'Margem já integralmente liberalizada';
      diagnosisText =
        'Com cota planejada inicial em 0%, não existe diferencial de preços nem renda de arbitragem (guandao). O mercado opera em faixa única desde o início, eliminando incentivos de desvio burocrático.';
    } else if (active.arbitrageRentSharePct >= 12) {
      diagnosisTitle = 'Estabilidade de produto com forte renda de arbitragem (guandao)';
      diagnosisText = `No Ano ${yearIdx}, a manutenção da cota planejada protege cadeias produtivas e eleva o produto total para ${formatPt(active.outputIndex, 1)} (contra ${formatPt(shockCurrent.outputIndex, 1)} na terapia de choque). Porém, o hiato entre preço de mercado (${formatPt(active.marketPrice, 1)}) e preço do plano (${formatPt(active.planPrice, 1)}) gera renda de arbitragem equivalente a ${formatPt(active.arbitrageRentSharePct, 1)}% do valor de mercado — raiz da corrupção oficial (guandao) dos anos 1980 (Weber).`;
    } else if (active.arbitrageRentSharePct > 1.5) {
      diagnosisTitle = 'Crescendo para fora do plano (“growing out of the plan”)';
      diagnosisText = `No Ano ${yearIdx}, a expansão na margem reduziu a parcela efetiva do plano para ${formatPt(active.effectivePlanSharePct, 1)}% do produto total (Naughton). A renda de arbitragem encolheu para ${formatPt(active.arbitrageRentSharePct, 1)}% do valor de mercado enquanto a economia manteve trajetória expansiva sem colapso industrial.`;
    } else {
      diagnosisTitle = 'Convergência quase completa ao preço de mercado';
      diagnosisText = `No Ano ${yearIdx}, o crescimento acumulado na margem e os reajustes graduais do preço estatal praticamente eliminaram o diferencial dual (renda guandao em ${formatPt(active.arbitrageRentSharePct, 1)}%). A economia completou a travessia institucional sem atravessar a contração abrupta da terapia de choque.`;
    }
  } else {
    const gap = dualCurrent.outputIndex - shockCurrent.outputIndex;
    if (yearIdx <= 5 && props.planShare >= 20) {
      diagnosisTitle = 'Choque de desorganização e salto inflacionário';
      diagnosisText = `Ao abolir imediatamente a cota de ${formatPt(props.planShare, 0)}%, a terapia de choque elimina a renda de arbitragem (0%), mas rompe contratos entre fornecedores estatais antes da consolidação de mercados privados (Weber). No Ano ${yearIdx}, o produto cai para ${formatPt(active.outputIndex, 1)} (${formatPt(gap, 1)} pontos abaixo do sistema dual) e a inflação de curto prazo dispara para ${formatPt(active.shortTermInflationPct, 1)}%.`;
    } else {
      diagnosisTitle = 'Recuperação tardia após recessão transformacional';
      diagnosisText = `No Ano ${yearIdx}, a inflação de choque cedeu (${formatPt(active.shortTermInflationPct, 1)}%) e a oferta privada se recompõe sem distorções de arbitragem. Contudo, a perda acumulada dos primeiros anos mantém o produto em ${formatPt(active.outputIndex, 1)}, ainda ${gap >= 0 ? `${formatPt(gap, 1)} pontos abaixo` : `${formatPt(Math.abs(gap), 1)} pontos acima`} do sistema dual.`;
    }
  }

  return {
    active,
    dualCurrent,
    shockCurrent,
    dualSeries,
    shockSeries,
    diagnosisTitle,
    diagnosisText,
  };
}

function DualTrackPriceLabComponent(props: DualTrackPriceProps) {
  const uid = useId();
  const [mode, setMode] = useState<ReformMode>(props.mode);
  const [planShare, setPlanShare] = useState<number>(props.planShare);
  const [supplyElasticity, setSupplyElasticity] = useState<number>(props.supplyElasticity);
  const [reformYear, setReformYear] = useState<number>(props.reformYear);

  useEffect(() => {
    setMode(props.mode);
  }, [props.mode]);

  useEffect(() => {
    setPlanShare(props.planShare);
  }, [props.planShare]);

  useEffect(() => {
    setSupplyElasticity(props.supplyElasticity);
  }, [props.supplyElasticity]);

  useEffect(() => {
    setReformYear(props.reformYear);
  }, [props.reformYear]);

  const sim = useMemo(
    () =>
      simulateDualTrackEconomy({
        mode,
        planShare,
        supplyElasticity,
        reformYear,
      }),
    [mode, planShare, supplyElasticity, reformYear],
  );

  const handleReset = () => {
    setMode(props.mode);
    setPlanShare(props.planShare);
    setSupplyElasticity(props.supplyElasticity);
    setReformYear(props.reformYear);
  };

  const { active, dualSeries, shockSeries } = sim;

  // =========================================================================
  // Coordenadas do Painel A: Oferta e Demanda no Ano t
  // =========================================================================
  const aLeft = 48;
  const aRight = 338;
  const aTop = 26;
  const aBottom = 204;
  const aW = aRight - aLeft;
  const aH = aBottom - aTop;
  const qMax = 185;
  const pMax = 215;

  const mapQ = (q: number) => aLeft + (clamp(q, 0, qMax) / qMax) * aW;
  const mapP = (p: number) => aBottom - (clamp(p, 0, pMax) / pMax) * aH;

  const buildCurvePath = (fn: (q: number) => number, qStart = 0, qEnd = qMax): string => {
    const pts: string[] = [];
    const steps = 40;
    for (let i = 0; i <= steps; i += 1) {
      const q = qStart + ((qEnd - qStart) * i) / steps;
      const p = fn(q);
      if (p >= 0 && p <= pMax) {
        pts.push(`${pts.length === 0 ? 'M' : 'L'} ${mapQ(q).toFixed(1)} ${mapP(p).toFixed(1)}`);
      }
    }
    return pts.join(' ');
  };

  const demandPath = buildCurvePath((q) => demandPriceAt(q, active.year), 4, 182);
  const activeSupplyPath = buildCurvePath(
    (q) => supplyPriceAt(q, active.supplyShiftQ, supplyElasticity),
    0,
    182,
  );
  const baseSupplyPath = buildCurvePath(
    (q) => supplyPriceAt(q, BASE_OUTPUT, supplyElasticity),
    0,
    182,
  );

  // Polígono do ganho marginal de eficiência (triângulo acima da cota no modo Dual)
  const efficiencyPolygonPoints = useMemo(() => {
    if (mode !== 'dual_track' || active.totalOutputQ <= active.planQuotaQ + 1) {
      return '';
    }
    const q0 = active.planQuotaQ;
    const q1 = active.totalOutputQ;
    const pts: string[] = [];
    const n = 14;
    for (let i = 0; i <= n; i += 1) {
      const q = q0 + ((q1 - q0) * i) / n;
      pts.push(`${mapQ(q).toFixed(1)},${mapP(demandPriceAt(q, active.year)).toFixed(1)}`);
    }
    for (let i = n; i >= 0; i -= 1) {
      const q = q0 + ((q1 - q0) * i) / n;
      pts.push(
        `${mapQ(q).toFixed(1)},${mapP(
          supplyPriceAt(q, active.supplyShiftQ, supplyElasticity),
        ).toFixed(1)}`,
      );
    }
    return pts.join(' ');
  }, [mode, active, supplyElasticity]);

  // =========================================================================
  // Coordenadas do Painel B: Evolução Temporal (Anos 0 a 15)
  // =========================================================================
  const bLeft = 48;
  const bRight = 316;
  const bTop = 28;
  const bBottom = 204;
  const bW = bRight - bLeft;
  const bH = bBottom - bTop;

  const mapYear = (y: number) => bLeft + (clamp(y, 0, 15) / 15) * bW;
  const mapOutputIdx = (idx: number) => bBottom - ((clamp(idx, 50, 185) - 50) / 135) * bH;
  const mapRentPct = (pct: number) => bBottom - (clamp(pct, 0, 45) / 45) * bH;

  const dualOutputPath = dualSeries
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${mapYear(pt.year).toFixed(1)} ${mapOutputIdx(pt.outputIndex).toFixed(1)}`)
    .join(' ');

  const shockOutputPath = shockSeries
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${mapYear(pt.year).toFixed(1)} ${mapOutputIdx(pt.outputIndex).toFixed(1)}`)
    .join(' ');

  const dualRentPath = dualSeries
    .map(
      (pt, i) =>
        `${i === 0 ? 'M' : 'L'} ${mapYear(pt.year).toFixed(1)} ${mapRentPct(pt.arbitrageRentSharePct).toFixed(1)}`,
    )
    .join(' ');

  const curYearX = mapYear(active.year);
  const curDualY = mapOutputIdx(sim.dualCurrent.outputIndex);
  const curShockY = mapOutputIdx(sim.shockCurrent.outputIndex);
  const curRentY = mapRentPct(sim.dualCurrent.arbitrageRentSharePct);

  const outputChangePct = active.outputIndex - 100;

  return (
    <div
      className="dtl-root"
      role="region"
      aria-label="Laboratório interativo do sistema dual de preços versus terapia de choque"
    >
      <style>{`
        .dtl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .dtl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .dtl-mode-group {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
        }
        .dtl-btn {
          min-height: 38px;
          padding: 0.35rem 0.78rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 0.82rem;
          font-weight: 600;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .dtl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .dtl-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .dtl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .dtl-btn--reset:hover {
          color: var(--ink);
        }
        .dtl-btn:focus-visible,
        .dtl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .dtl-controls-grid {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.75rem 1.2rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .dtl-control {
          min-width: 0;
        }
        .dtl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.2rem;
        }
        .dtl-label {
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--ink);
        }
        .dtl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.08rem 0.44rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .dtl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .dtl-control-hint {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.3;
        }
        .dtl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.5rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .dtl-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.55rem 0.65rem;
          min-width: 0;
        }
        .dtl-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .dtl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.02rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .dtl-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .dtl-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .dtl-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.15rem;
          line-height: 1.25;
        }
        .dtl-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .dtl-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.65rem 0.7rem 0.55rem;
          min-width: 0;
        }
        .dtl-panel-title {
          font-size: 0.78rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.2rem;
          line-height: 1.3;
        }
        .dtl-panel-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin: 0 0 0.4rem;
          line-height: 1.3;
        }
        .dtl-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .dtl-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.65rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .dtl-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.2rem;
        }
        .dtl-diagnosis p {
          margin: 0;
        }
        @media (max-width: 760px) {
          .dtl-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.65rem;
          }
          .dtl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .dtl-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .dtl-btn {
            min-height: 44px;
            padding: 0.45rem 0.8rem;
          }
          .dtl-range {
            height: 36px;
          }
        }
      `}</style>

      <div className="dtl-header">
        <div className="dtl-mode-group" role="group" aria-label="Regime de reforma de preços">
          <button
            type="button"
            className="dtl-btn"
            data-active={mode === 'dual_track'}
            aria-pressed={mode === 'dual_track'}
            onClick={() => setMode('dual_track')}
          >
            Sistema Dual (<em>shuangguizhi</em>)
          </button>
          <button
            type="button"
            className="dtl-btn"
            data-active={mode === 'shock_therapy'}
            aria-pressed={mode === 'shock_therapy'}
            onClick={() => setMode('shock_therapy')}
          >
            Terapia de Choque
          </button>
        </div>
        <button type="button" className="dtl-btn dtl-btn--reset" onClick={handleReset}>
          Resetar
        </button>
      </div>

      <div className="dtl-controls-grid">
        <div className="dtl-control">
          <div className="dtl-control-top">
            <label className="dtl-label" htmlFor={`${uid}-plan`}>
              Cota planejada inicial
            </label>
            <span className="dtl-pill">{formatPt(planShare, 0)}%</span>
          </div>
          <input
            id={`${uid}-plan`}
            className="dtl-range"
            type="range"
            min={0}
            max={90}
            step={5}
            value={planShare}
            onChange={(e) => setPlanShare(Number(e.target.value))}
          />
          <div className="dtl-control-hint">
            Fatia do insumo sob entrega administrada no Ano 0.
          </div>
        </div>

        <div className="dtl-control">
          <div className="dtl-control-top">
            <label className="dtl-label" htmlFor={`${uid}-elast`}>
              Elasticidade da oferta marginal (ε)
            </label>
            <span className="dtl-pill">ε = {formatPt(supplyElasticity, 1)}</span>
          </div>
          <input
            id={`${uid}-elast`}
            className="dtl-range"
            type="range"
            min={0.2}
            max={2.5}
            step={0.1}
            value={supplyElasticity}
            onChange={(e) => setSupplyElasticity(Number(e.target.value))}
          />
          <div className="dtl-control-hint">
            Capacidade de resposta de TVEs e produtores fora do plano.
          </div>
        </div>

        <div className="dtl-control">
          <div className="dtl-control-top">
            <label className="dtl-label" htmlFor={`${uid}-year`}>
              Ano da reforma (t)
            </label>
            <span className="dtl-pill">Ano {formatPt(reformYear, 0)}</span>
          </div>
          <input
            id={`${uid}-year`}
            className="dtl-range"
            type="range"
            min={0}
            max={15}
            step={1}
            value={reformYear}
            onChange={(e) => setReformYear(Number(e.target.value))}
          />
          <div className="dtl-control-hint">
            Avance no tempo para observar o encolhimento do plano.
          </div>
        </div>
      </div>

      <div className="dtl-metrics" aria-live="polite">
        <div className="dtl-metric">
          <div className="dtl-metric-label">Produto total (Q)</div>
          <div
            className="dtl-metric-value"
            data-tone={outputChangePct < -3 ? 'warn' : outputChangePct >= 10 ? 'ok' : undefined}
          >
            {formatPt(active.outputIndex, 1)}
          </div>
          <div className="dtl-metric-sub">
            {formatSignedPt(outputChangePct, 1)}% vs. Ano 0 (base 100)
          </div>
        </div>

        <div className="dtl-metric">
          <div className="dtl-metric-label">Inflação de curto prazo</div>
          <div
            className="dtl-metric-value"
            data-tone={active.shortTermInflationPct >= 25 ? 'warn' : active.shortTermInflationPct <= 8 ? 'ok' : undefined}
          >
            {formatPt(active.shortTermInflationPct, 1)}%
          </div>
          <div className="dtl-metric-sub">
            Preço de mercado: {formatPt(active.marketPrice, 1)}
          </div>
        </div>

        <div className="dtl-metric">
          <div className="dtl-metric-label">Ganho líquido de eficiência</div>
          <div
            className="dtl-metric-value"
            data-tone={active.efficiencyGainIndex < 0 ? 'warn' : active.efficiencyGainIndex >= 18 ? 'ok' : undefined}
          >
            {formatSignedPt(active.efficiencyGainIndex, 1)}
          </div>
          <div className="dtl-metric-sub">Índice de excedente econômico</div>
        </div>

        <div className="dtl-metric">
          <div className="dtl-metric-label">Renda de arbitragem (guandao)</div>
          <div
            className="dtl-metric-value"
            data-tone={active.arbitrageRentSharePct >= 14 ? 'warn' : active.arbitrageRentSharePct <= 2 ? 'ok' : undefined}
          >
            {formatPt(active.arbitrageRentSharePct, 1)}%
          </div>
          <div className="dtl-metric-sub">
            Fatia atual do plano: {formatPt(active.effectivePlanSharePct, 1)}%
          </div>
        </div>
      </div>

      <div className="dtl-viz-grid">
        {/* Painel A: Equilíbrio Microeconômico de Oferta e Demanda */}
        <div className="dtl-panel">
          <h4 className="dtl-panel-title">
            ① Oferta, demanda e margem no Ano {formatPt(active.year, 0)}
          </h4>
          <p className="dtl-panel-sub">
            {mode === 'dual_track'
              ? 'Cota fixa a preço administrado (P_plano) + excedente livre a preço de mercado (P_m).'
              : 'Liberalização abrupta elimina o preço dual, mas desloca a oferta por desorganização.'}
          </p>
          <svg
            className="dtl-svg"
            viewBox="0 0 360 238"
            role="img"
            aria-label={
              mode === 'dual_track'
                ? `Gráfico de oferta e demanda no Sistema Dual no Ano ${active.year}: produto total ${formatPt(active.totalOutputQ, 1)}, preço de mercado ${formatPt(active.marketPrice, 1)}, preço planejado ${formatPt(active.planPrice, 1)} e renda de arbitragem equivalente a ${formatPt(active.arbitrageRentSharePct, 1)} por cento do valor de mercado.`
                : `Gráfico de oferta e demanda na Terapia de Choque no Ano ${active.year}: produto total ${formatPt(active.totalOutputQ, 1)}, preço único ${formatPt(active.marketPrice, 1)} e renda de arbitragem nula.`
            }
          >
            <defs>
              <pattern
                id={`${uid}-guandao-hatch`}
                width="7"
                height="7"
                patternUnits="userSpaceOnUse"
                patternTransform="rotate(45)"
              >
                <rect width="7" height="7" fill="var(--chart-4, #9c3a70)" fillOpacity="0.16" />
                <line
                  x1="0"
                  y1="0"
                  x2="0"
                  y2="7"
                  stroke="var(--chart-4, #9c3a70)"
                  strokeOpacity="0.48"
                  strokeWidth="1.6"
                />
              </pattern>
            </defs>

            {/* Grades horizontais e verticais */}
            {[50, 100, 150, 200].map((pTick) => {
              const py = mapP(pTick);
              return (
                <g key={`pt-${pTick}`}>
                  <line
                    x1={aLeft}
                    y1={py}
                    x2={aRight}
                    y2={py}
                    stroke="var(--line)"
                    strokeWidth="1"
                  />
                  <text
                    x={aLeft - 6}
                    y={py + 3.5}
                    textAnchor="end"
                    fontSize="9.8"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {pTick}
                  </text>
                </g>
              );
            })}

            {[0, 50, 100, 150].map((qTick) => {
              const qx = mapQ(qTick);
              return (
                <g key={`qt-${qTick}`}>
                  <line
                    x1={qx}
                    y1={aTop}
                    x2={qx}
                    y2={aBottom}
                    stroke="var(--line)"
                    strokeWidth="1"
                  />
                  <text
                    x={qx}
                    y={aBottom + 15}
                    textAnchor="middle"
                    fontSize="9.8"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {qTick}
                  </text>
                </g>
              );
            })}

            {/* Área de ganho marginal de eficiência (Modo Dual) */}
            {mode === 'dual_track' && efficiencyPolygonPoints && (
              <polygon
                points={efficiencyPolygonPoints}
                fill="var(--chart-3, #007556)"
                fillOpacity="0.16"
              />
            )}

            {/* Retângulo de renda de arbitragem (guandao) no Modo Dual */}
            {mode === 'dual_track' &&
              active.planQuotaQ > 0.5 &&
              active.marketPrice > active.planPrice + 0.8 && (
                <g>
                  <rect
                    x={mapQ(0)}
                    y={mapP(active.marketPrice)}
                    width={Math.max(0, mapQ(active.planQuotaQ) - mapQ(0))}
                    height={Math.max(0, mapP(active.planPrice) - mapP(active.marketPrice))}
                    fill={`url(#${uid}-guandao-hatch)`}
                    stroke="var(--chart-4, #9c3a70)"
                    strokeWidth="1.2"
                  />
                  {mapP(active.planPrice) - mapP(active.marketPrice) > 18 &&
                    mapQ(active.planQuotaQ) - mapQ(0) > 48 && (
                      <text
                        x={(mapQ(0) + mapQ(active.planQuotaQ)) / 2}
                        y={(mapP(active.marketPrice) + mapP(active.planPrice)) / 2 + 3}
                        textAnchor="middle"
                        fontSize="9.5"
                        fontWeight="700"
                        fill="var(--chart-4, #9c3a70)"
                        fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                      >
                        Renda guandao
                      </text>
                    )}
                </g>
              )}

            {/* Linhas de referência da cota planejada (Modo Dual) */}
            {mode === 'dual_track' && active.planQuotaQ > 0.5 && (
              <g>
                <line
                  x1={aLeft}
                  y1={mapP(active.planPrice)}
                  x2={mapQ(active.planQuotaQ)}
                  y2={mapP(active.planPrice)}
                  stroke="var(--chart-4, #9c3a70)"
                  strokeWidth="1.4"
                  strokeDasharray="4 3"
                />
                <line
                  x1={mapQ(active.planQuotaQ)}
                  y1={mapP(active.marketPrice)}
                  x2={mapQ(active.planQuotaQ)}
                  y2={aBottom}
                  stroke="var(--chart-4, #9c3a70)"
                  strokeWidth="1.4"
                  strokeDasharray="4 3"
                />
                <text
                  x={mapQ(active.planQuotaQ)}
                  y={aBottom - 5}
                  textAnchor={active.planQuotaQ < 32 ? 'start' : 'end'}
                  dx={active.planQuotaQ < 32 ? 4 : -4}
                  fontSize="9.4"
                  fontWeight="600"
                  fill="var(--chart-4, #9c3a70)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  Q_pl={formatPt(active.planQuotaQ, 0)}
                </text>
              </g>
            )}

            {/* Oferta inicial S0 em pontilhado para evidenciar deslocamento na Terapia de Choque */}
            {mode === 'shock_therapy' && (
              <path
                d={baseSupplyPath}
                fill="none"
                stroke="var(--border-strong)"
                strokeWidth="1.4"
                strokeDasharray="3 3"
              />
            )}

            {/* Curva de Demanda D */}
            <path
              d={demandPath}
              fill="none"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="2.3"
            />
            <text
              x={mapQ(172)}
              y={Math.min(aBottom - 8, mapP(demandPriceAt(172, active.year)) - 7)}
              textAnchor="end"
              fontSize="10.5"
              fontWeight="700"
              fill="var(--chart-1, #006ba4)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Demanda (D)
            </text>

            {/* Curva de Oferta ativa S */}
            <path
              d={activeSupplyPath}
              fill="none"
              stroke={mode === 'dual_track' ? 'var(--chart-3, #007556)' : 'var(--chart-2, #b85000)'}
              strokeWidth="2.4"
              strokeDasharray={mode === 'shock_therapy' ? '7 3' : undefined}
            />
            <text
              x={aRight - 2}
              y={Math.max(aTop + 13, mapP(supplyPriceAt(174, active.supplyShiftQ, supplyElasticity)) - 7)}
              textAnchor="end"
              fontSize="10.3"
              fontWeight="700"
              fill={mode === 'dual_track' ? 'var(--chart-3, #007556)' : 'var(--chart-2, #b85000)'}
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              {mode === 'dual_track' ? 'Oferta marginal (S)' : 'Oferta pós-choque'}
            </text>

            {/* Seta de choque de desorganização (quando oferta recua na Terapia de Choque) */}
            {mode === 'shock_therapy' && active.supplyShiftQ < BASE_OUTPUT - 5 && (
              <g>
                <line
                  x1={mapQ(BASE_OUTPUT)}
                  y1={mapP(100)}
                  x2={mapQ(active.supplyShiftQ) + 5}
                  y2={mapP(100)}
                  stroke="var(--warn)"
                  strokeWidth="1.8"
                />
                <polygon
                  points={`${mapQ(active.supplyShiftQ)},${mapP(100)} ${mapQ(active.supplyShiftQ) + 7},${mapP(100) - 4} ${mapQ(active.supplyShiftQ) + 7},${mapP(100) + 4}`}
                  fill="var(--warn)"
                />
                <text
                  x={(mapQ(BASE_OUTPUT) + mapQ(active.supplyShiftQ)) / 2}
                  y={mapP(100) + 14}
                  textAnchor="middle"
                  fontSize="9.2"
                  fontWeight="700"
                  fill="var(--warn)"
                  fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                >
                  Desorganização
                </text>
              </g>
            )}

            {/* Linhas guias até o equilíbrio */}
            <line
              x1={mapQ(active.totalOutputQ)}
              y1={mapP(active.marketPrice)}
              x2={mapQ(active.totalOutputQ)}
              y2={aBottom}
              stroke="var(--ink)"
              strokeOpacity="0.45"
              strokeWidth="1.1"
              strokeDasharray="2.5 2.5"
            />
            <line
              x1={aLeft}
              y1={mapP(active.marketPrice)}
              x2={mapQ(active.totalOutputQ)}
              y2={mapP(active.marketPrice)}
              stroke="var(--ink)"
              strokeOpacity="0.45"
              strokeWidth="1.1"
              strokeDasharray="2.5 2.5"
            />

            {/* Ponto de equilíbrio (Q*, P_m) */}
            <circle
              cx={mapQ(active.totalOutputQ)}
              cy={mapP(active.marketPrice)}
              r="5.5"
              fill="var(--accent)"
              stroke="var(--paper)"
              strokeWidth="2"
            />
            <text
              x={mapQ(active.totalOutputQ) + (active.totalOutputQ > 125 ? -9 : 9)}
              y={mapP(active.marketPrice) - 9}
              textAnchor={active.totalOutputQ > 125 ? 'end' : 'start'}
              fontSize="10"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Q*={formatPt(active.totalOutputQ, 0)} · P={formatPt(active.marketPrice, 0)}
            </text>

            {/* Eixos principais */}
            <line x1={aLeft} y1={aBottom} x2={aRight} y2={aBottom} stroke="var(--border-strong)" strokeWidth="1.4" />
            <line x1={aLeft} y1={aTop} x2={aLeft} y2={aBottom} stroke="var(--border-strong)" strokeWidth="1.4" />

            <text
              x={(aLeft + aRight) / 2}
              y={232}
              textAnchor="middle"
              fontSize="10.2"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Quantidade total (Q)
            </text>
            <text
              x={15}
              y={(aTop + aBottom) / 2}
              textAnchor="middle"
              fontSize="10.2"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 15 ${(aTop + aBottom) / 2})`}
            >
              Preço (P)
            </text>
          </svg>
        </div>

        {/* Painel B: Evolução Temporal (Anos 0–15) */}
        <div className="dtl-panel">
          <h4 className="dtl-panel-title">② Trajetória (Anos 0–15): produto vs. arbitragem</h4>
          <p className="dtl-panel-sub">
            Comparação direta entre Dual-Track (sólida), Choque (tracejada) e renda guandao (pontilhada).
          </p>
          <svg
            className="dtl-svg"
            viewBox="0 0 364 238"
            role="img"
            aria-label={`Trajetória temporal de 0 a 15 anos: no Ano ${active.year}, o produto no Sistema Dual atinge ${formatPt(sim.dualCurrent.outputIndex, 1)}, na Terapia de Choque atinge ${formatPt(sim.shockCurrent.outputIndex, 1)}, e a renda de arbitragem no modo Dual equivale a ${formatPt(sim.dualCurrent.arbitrageRentSharePct, 1)} por cento do valor de mercado.`}
          >
            {/* Grade de produto (eixo esquerdo) */}
            {[60, 80, 100, 120, 140, 160, 180].map((tick) => {
              const ty = mapOutputIdx(tick);
              return (
                <g key={`by-${tick}`}>
                  <line
                    x1={bLeft}
                    y1={ty}
                    x2={bRight}
                    y2={ty}
                    stroke={tick === 100 ? 'var(--border-strong)' : 'var(--line)'}
                    strokeWidth={tick === 100 ? '1.2' : '1'}
                    strokeDasharray={tick === 100 ? '3 3' : undefined}
                  />
                  <text
                    x={bLeft - 6}
                    y={ty + 3.5}
                    textAnchor="end"
                    fontSize="9.6"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}
                  </text>
                </g>
              );
            })}

            {/* Eixo direito: Renda guandao (% do mercado) */}
            {[0, 15, 30, 45].map((pct) => {
              const ry = mapRentPct(pct);
              return (
                <text
                  key={`br-${pct}`}
                  x={bRight + 6}
                  y={ry + 3.5}
                  textAnchor="start"
                  fontSize="9.2"
                  fill="var(--chart-4, #9c3a70)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {pct}%
                </text>
              );
            })}

            {/* Grade de anos (eixo X) */}
            {[0, 3, 6, 9, 12, 15].map((yr) => {
              const yx = mapYear(yr);
              return (
                <g key={`bx-${yr}`}>
                  <line x1={yx} y1={bTop} x2={yx} y2={bBottom} stroke="var(--line)" strokeWidth="1" />
                  <text
                    x={yx}
                    y={bBottom + 15}
                    textAnchor="middle"
                    fontSize="9.6"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {yr}
                  </text>
                </g>
              );
            })}

            {/* Curva de Renda guandao (% do valor de mercado no modo Dual) */}
            <path
              d={dualRentPath}
              fill="none"
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth="1.9"
              strokeDasharray="2 3"
              opacity={mode === 'dual_track' ? 1 : 0.45}
            />

            {/* Curva de Produto: Terapia de Choque (tracejada) */}
            <path
              d={shockOutputPath}
              fill="none"
              stroke="var(--chart-2, #b85000)"
              strokeWidth={mode === 'shock_therapy' ? '2.7' : '1.9'}
              strokeDasharray="6 3.5"
              opacity={mode === 'shock_therapy' ? 1 : 0.72}
            />

            {/* Curva de Produto: Sistema Dual (sólida) */}
            <path
              d={dualOutputPath}
              fill="none"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth={mode === 'dual_track' ? '2.7' : '1.9'}
              opacity={mode === 'dual_track' ? 1 : 0.72}
            />

            {/* Linha vertical do Ano atual t */}
            <line
              x1={curYearX}
              y1={bTop}
              x2={curYearX}
              y2={bBottom}
              stroke="var(--accent)"
              strokeWidth="1.5"
              strokeDasharray="3 2"
            />
            <text
              x={curYearX}
              y={bTop - 7}
              textAnchor={active.year <= 1 ? 'start' : active.year >= 14 ? 'end' : 'middle'}
              fontSize="9.8"
              fontWeight="700"
              fill="var(--accent)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              t={active.year}
            </text>

            {/* Marcadores no ano t (formas distintas: círculo = Dual, quadrado = Choque, losango = guandao) */}
            <circle
              cx={curYearX}
              cy={curDualY}
              r={mode === 'dual_track' ? 5.2 : 3.8}
              fill="var(--chart-1, #006ba4)"
              stroke="var(--paper)"
              strokeWidth="1.6"
            />
            <rect
              x={curYearX - (mode === 'shock_therapy' ? 4.5 : 3.5)}
              y={curShockY - (mode === 'shock_therapy' ? 4.5 : 3.5)}
              width={mode === 'shock_therapy' ? 9 : 7}
              height={mode === 'shock_therapy' ? 9 : 7}
              fill="var(--chart-2, #b85000)"
              stroke="var(--paper)"
              strokeWidth="1.6"
            />
            <polygon
              points={`${curYearX},${curRentY - 4.5} ${curYearX + 4.5},${curRentY} ${curYearX},${curRentY + 4.5} ${curYearX - 4.5},${curRentY}`}
              fill="var(--chart-4, #9c3a70)"
              stroke="var(--paper)"
              strokeWidth="1.2"
            />

            {/* Rótulos diretos no final das curvas */}
            <text
              x={bRight - 3}
              y={Math.max(bTop + 11, mapOutputIdx(dualSeries[15].outputIndex) - 6)}
              textAnchor="end"
              fontSize="9.3"
              fontWeight="700"
              fill="var(--chart-1, #006ba4)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Dual-Track
            </text>
            <text
              x={bRight - 3}
              y={Math.min(bBottom - 16, mapOutputIdx(shockSeries[15].outputIndex) + 13)}
              textAnchor="end"
              fontSize="9.3"
              fontWeight="700"
              fill="var(--chart-2, #b85000)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Choque
            </text>
            <text
              x={bLeft + 5}
              y={Math.max(bTop + 14, mapRentPct(dualSeries[0].arbitrageRentSharePct) - 6)}
              textAnchor="start"
              fontSize="9.1"
              fontWeight="600"
              fill="var(--chart-4, #9c3a70)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Guandao (%)
            </text>

            {/* Eixos principais */}
            <line x1={bLeft} y1={bBottom} x2={bRight} y2={bBottom} stroke="var(--border-strong)" strokeWidth="1.4" />
            <line x1={bLeft} y1={bTop} x2={bLeft} y2={bBottom} stroke="var(--border-strong)" strokeWidth="1.4" />
            <line x1={bRight} y1={bTop} x2={bRight} y2={bBottom} stroke="var(--border-strong)" strokeWidth="1" strokeDasharray="2 2" />

            <text
              x={(bLeft + bRight) / 2}
              y={232}
              textAnchor="middle"
              fontSize="10.2"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Anos desde o início da reforma (t)
            </text>
            <text
              x={14}
              y={(bTop + bBottom) / 2}
              textAnchor="middle"
              fontSize="10"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 14 ${(bTop + bBottom) / 2})`}
            >
              Produto (Ano 0 = 100)
            </text>
            <text
              x={354}
              y={(bTop + bBottom) / 2}
              textAnchor="middle"
              fontSize="9.4"
              fontWeight="600"
              fill="var(--chart-4, #9c3a70)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(90 354 ${(bTop + bBottom) / 2})`}
            >
              Renda guandao (%)
            </text>
          </svg>
        </div>
      </div>

      <div className="dtl-diagnosis" aria-live="polite">
        <div className="dtl-diagnosis-tag">
          Diagnóstico microeconômico · {sim.diagnosisTitle}
        </div>
        <p>{sim.diagnosisText}</p>
      </div>
    </div>
  );
}

export const dualTrackPriceLabWidget: WidgetDefinition<DualTrackPriceProps> = {
  id: 'dual-track-price-lab',
  bookSlug: 'china-moderna',
  kind: 'interactive_lab',
  title: 'Sistema dual de preços (shuangguizhi) vs. terapia de choque',
  propsSchema: dualTrackPricePropsSchema,
  defaultProps: DUAL_TRACK_DEFAULT_PROPS,
  Component: DualTrackPriceLabComponent,
};

export default dualTrackPriceLabWidget;
