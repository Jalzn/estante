import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const chinaInequalityPeriodSchema = z.enum(['1978', '1995', '2008', '2015']);
export type ChinaInequalityPeriod = z.infer<typeof chinaInequalityPeriodSchema>;

export const chinaInequalityPropsSchema = z
  .object({
    periodPreset: chinaInequalityPeriodSchema.default('2015'),
    urbanRuralRatio: z.number().min(1.5).max(3.5).default(2.7),
    urbanizationRate: z.number().min(18).max(75).default(56),
    fiscalTransfer: z.number().min(0).max(100).default(25),
  })
  .strict();

export type ChinaInequalityProps = z.infer<typeof chinaInequalityPropsSchema>;

export const CHINA_INEQUALITY_DEFAULT_PROPS: ChinaInequalityProps = {
  periodPreset: '2015',
  urbanRuralRatio: 2.7,
  urbanizationRate: 56,
  fiscalTransfer: 25,
};

export interface InequalityPreset {
  id: ChinaInequalityPeriod;
  label: string;
  subtitle: string;
  sigmaRural: number;
  sigmaUrban: number;
  params: ChinaInequalityProps;
}

export const CHINA_INEQUALITY_PRESETS: readonly InequalityPreset[] = [
  {
    id: '1978',
    label: '1978',
    subtitle: 'Véspera da reforma',
    sigmaRural: 0.42,
    sigmaUrban: 0.44,
    params: {
      periodPreset: '1978',
      urbanRuralRatio: 2.4,
      urbanizationRate: 18,
      fiscalTransfer: 28,
    },
  },
  {
    id: '1995',
    label: '1995',
    subtitle: 'Abertura urbana',
    sigmaRural: 0.58,
    sigmaUrban: 0.64,
    params: {
      periodPreset: '1995',
      urbanRuralRatio: 2.6,
      urbanizationRate: 29,
      fiscalTransfer: 20,
    },
  },
  {
    id: '2008',
    label: '2008',
    subtitle: 'Pico do hiato hukou',
    sigmaRural: 0.78,
    sigmaUrban: 0.86,
    params: {
      periodPreset: '2008',
      urbanRuralRatio: 3.3,
      urbanizationRate: 47,
      fiscalTransfer: 14,
    },
  },
  {
    id: '2015',
    label: '2015',
    subtitle: 'Urbanização madura',
    sigmaRural: 0.76,
    sigmaUrban: 0.84,
    params: {
      periodPreset: '2015',
      urbanRuralRatio: 2.7,
      urbanizationRate: 56,
      fiscalTransfer: 25,
    },
  },
] as const;

export interface LorenzPoint {
  popShare: number;
  incomeShare: number;
}

export interface KuznetsPoint {
  urbanizationRate: number;
  gini: number;
}

export interface ChinaInequalityResult {
  giniTotal: number;
  giniMarket: number;
  giniBetween: number;
  urbanRuralContributionPct: number;
  redistributiveReductionPp: number;
  bottom50Share: number;
  middle40Share: number;
  top10Share: number;
  top10ToBottom50Ratio: number;
  postUrbanRuralRatio: number;
  theoreticalKuznetsPeakPct: number;
  lorenzCurve: LorenzPoint[];
  regimeTag: string;
  diagnosis: string;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function formatPt(value: number, digits = 1): string {
  return value.toFixed(digits).replace('.', ',');
}

function formatSignedPt(value: number, digits = 3): string {
  const prefix = value > 0.0004 ? '+' : value < -0.0004 ? '−' : '';
  return `${prefix}${Math.abs(value).toFixed(digits).replace('.', ',')}`;
}

/**
 * Aproximação racional de Acklam para a função quantil normal padrão Φ⁻¹(p).
 * Erro absoluto inferior a 1,15×10⁻⁹ em todo o intervalo (0, 1).
 */
function normalQuantile(p: number): number {
  const safeP = clamp(p, 1e-6, 1 - 1e-6);
  const a1 = -3.969683028665376e1;
  const a2 = 2.209460984245205e2;
  const a3 = -2.759285104469687e2;
  const a4 = 1.38357751867269e2;
  const a5 = -3.066479806614716e1;
  const a6 = 2.506628277459239;

  const b1 = -5.447609879822406e1;
  const b2 = 1.615858368580409e2;
  const b3 = -1.556989798598866e2;
  const b4 = 6.680131188771972e1;
  const b5 = -1.328068155288572e1;

  const c1 = -7.784894002430293e-3;
  const c2 = -3.223964580411365e-1;
  const c3 = -2.400758277161838;
  const c4 = -2.549732539343734;
  const c5 = 4.374664141464968;
  const c6 = 2.938163982698783;

  const d1 = 7.784695709041462e-3;
  const d2 = 3.224671290700398e-1;
  const d3 = 2.445134137142996;
  const d4 = 3.754408661907416;

  const pLow = 0.02425;
  const pHigh = 1 - pLow;

  if (safeP < pLow) {
    const q = Math.sqrt(-2 * Math.log(safeP));
    return (
      (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
      ((((d1 * q + d2) * q + d3) * q + d4) * q + 1)
    );
  }
  if (safeP <= pHigh) {
    const q = safeP - 0.5;
    const r = q * q;
    return (
      ((((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q) /
      (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1)
    );
  }
  const q = Math.sqrt(-2 * Math.log(1 - safeP));
  return -(
    (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
    ((((d1 * q + d2) * q + d3) * q + d4) * q + 1)
  );
}

const QUANTILE_CELLS = 100;
const STANDARD_Z: readonly number[] = Array.from({ length: QUANTILE_CELLS }, (_, idx) =>
  normalQuantile((idx + 0.5) / QUANTILE_CELLS),
);

function getEraDispersions(period: ChinaInequalityPeriod): {
  sigmaRural: number;
  sigmaUrban: number;
} {
  const found = CHINA_INEQUALITY_PRESETS.find((p) => p.id === period);
  if (found) {
    return { sigmaRural: found.sigmaRural, sigmaUrban: found.sigmaUrban };
  }
  return { sigmaRural: 0.56, sigmaUrban: 0.64 };
}

interface WeightedCell {
  weight: number;
  income: number;
  group: 'rural' | 'urban';
}

function evaluateDistribution(cells: WeightedCell[]): {
  gini: number;
  lorenzFull: LorenzPoint[];
  bottom50Share: number;
  middle40Share: number;
  top10Share: number;
} {
  const sorted = [...cells].sort((a, b) => a.income - b.income);
  const totalWeight = sorted.reduce((acc, c) => acc + c.weight, 0);
  const totalIncome = sorted.reduce((acc, c) => acc + c.weight * c.income, 0);

  const lorenzFull: LorenzPoint[] = [{ popShare: 0, incomeShare: 0 }];
  let cumPop = 0;
  let cumInc = 0;
  let areaUnderLorenz = 0;

  for (const cell of sorted) {
    const prevPop = cumPop;
    const prevInc = cumInc;
    cumPop += cell.weight / totalWeight;
    cumInc += (cell.weight * cell.income) / totalIncome;
    areaUnderLorenz += ((cumPop - prevPop) * (cumInc + prevInc)) / 2;
    lorenzFull.push({ popShare: cumPop, incomeShare: cumInc });
  }

  const gini = clamp(1 - 2 * areaUnderLorenz, 0, 1);

  const interpLorenz = (targetPop: number): number => {
    for (let i = 1; i < lorenzFull.length; i += 1) {
      const p0 = lorenzFull[i - 1].popShare;
      const p1 = lorenzFull[i].popShare;
      if (targetPop <= p1 + 1e-12) {
        const span = Math.max(1e-12, p1 - p0);
        const frac = clamp((targetPop - p0) / span, 0, 1);
        return (
          lorenzFull[i - 1].incomeShare +
          frac * (lorenzFull[i].incomeShare - lorenzFull[i - 1].incomeShare)
        );
      }
    }
    return 1;
  };

  const l50 = interpLorenz(0.5);
  const l90 = interpLorenz(0.9);
  const bottom50Share = l50 * 100;
  const middle40Share = Math.max(0, (l90 - l50) * 100);
  const top10Share = Math.max(0, (1 - l90) * 100);

  return { gini, lorenzFull, bottom50Share, middle40Share, top10Share };
}

function sampleLorenz(full: LorenzPoint[], steps = 40): LorenzPoint[] {
  const out: LorenzPoint[] = [];
  for (let s = 0; s <= steps; s += 1) {
    const target = s / steps;
    let val = target === 1 ? 1 : 0;
    for (let i = 1; i < full.length; i += 1) {
      const p0 = full[i - 1].popShare;
      const p1 = full[i].popShare;
      if (target <= p1 + 1e-12) {
        const span = Math.max(1e-12, p1 - p0);
        const frac = clamp((target - p0) / span, 0, 1);
        val = full[i - 1].incomeShare + frac * (full[i].incomeShare - full[i - 1].incomeShare);
        break;
      }
    }
    out.push({ popShare: target, incomeShare: val });
  }
  return out;
}

export function simulateChinaInequality(params: ChinaInequalityProps): ChinaInequalityResult {
  const ratio = clamp(params.urbanRuralRatio, 1.5, 3.5);
  const u = clamp(params.urbanizationRate, 18, 75) / 100;
  const transfer = clamp(params.fiscalTransfer, 0, 100) / 100;
  const { sigmaRural, sigmaUrban } = getEraDispersions(params.periodPreset);

  // Gera distribuição lognormal intragrupo exatamente normalizada para média rural = 1 e média urbana = R
  const rawRural = STANDARD_Z.map((zVal) => Math.exp(sigmaRural * zVal));
  const meanRawRural = rawRural.reduce((a, b) => a + b, 0) / QUANTILE_CELLS;

  const rawUrban = STANDARD_Z.map((zVal) => Math.exp(sigmaUrban * zVal));
  const meanRawUrban = rawUrban.reduce((a, b) => a + b, 0) / QUANTILE_CELLS;

  const ruralWeight = (1 - u) / QUANTILE_CELLS;
  const urbanWeight = u / QUANTILE_CELLS;

  const marketCells: WeightedCell[] = [];
  for (let k = 0; k < QUANTILE_CELLS; k += 1) {
    marketCells.push({
      weight: ruralWeight,
      income: rawRural[k] / meanRawRural,
      group: 'rural',
    });
    marketCells.push({
      weight: urbanWeight,
      income: (ratio * rawUrban[k]) / meanRawUrban,
      group: 'urban',
    });
  }

  const marketMean = 1 - u + u * ratio;
  const marketEval = evaluateDistribution(marketCells);

  // Transferência fiscal progressiva com equilíbrio orçamentário estrito (preserva média e ordenação)
  const theta = 0.38 * transfer;
  const rawPostCells = marketCells.map((cell) => {
    const rel = cell.income / marketMean;
    const progressiveFloor = marketMean * (0.72 + 0.28 / (1 + rel));
    const postRaw = (1 - theta) * cell.income + theta * progressiveFloor;
    return { ...cell, income: postRaw };
  });

  const rawPostMean = rawPostCells.reduce((acc, c) => acc + c.weight * c.income, 0);
  const scaleFactor = marketMean / Math.max(1e-9, rawPostMean);
  const postCells: WeightedCell[] = rawPostCells.map((c) => ({
    ...c,
    income: c.income * scaleFactor,
  }));

  const postEval = evaluateDistribution(postCells);

  // Médias pós-transferência por grupo para decomposição do hiato urbano–rural (hukou)
  const postRuralMean =
    postCells
      .filter((c) => c.group === 'rural')
      .reduce((acc, c) => acc + c.weight * c.income, 0) / Math.max(1e-9, 1 - u);
  const postUrbanMean =
    postCells
      .filter((c) => c.group === 'urban')
      .reduce((acc, c) => acc + c.weight * c.income, 0) / Math.max(1e-9, u);

  const postUrbanRuralRatio = postUrbanMean / Math.max(1e-9, postRuralMean);
  const giniBetween = clamp(
    (u * (1 - u) * Math.abs(postUrbanMean - postRuralMean)) / Math.max(1e-9, marketMean),
    0,
    postEval.gini,
  );
  const urbanRuralContributionPct =
    postEval.gini > 1e-6 ? clamp((giniBetween / postEval.gini) * 100, 0, 100) : 0;

  const redistributiveReductionPp = Math.max(0, (marketEval.gini - postEval.gini) * 100);
  const top10ToBottom50Ratio =
    postEval.bottom50Share > 0.1 ? postEval.top10Share / postEval.bottom50Share : 0;

  // Ponto de virada teórico da componente entre grupos de Kuznets: u* = 1 / (√R + 1)
  const theoreticalKuznetsPeakPct = (1 / (Math.sqrt(ratio) + 1)) * 100;

  let regimeTag: string;
  let diagnosis: string;

  if (postEval.gini <= 0.33) {
    regimeTag = 'Compressão distributiva elevada';
    diagnosis =
      'A combinação de dispersão intragrupo baixa e/ou transferências fiscais fortemente progressivas mantém o Gini em faixa comprimida e a parcela dos 50% mais pobres acima de 23% da renda. Esse perfil lembra o ponto de partida igualitário de 1978 — ou um cenário de reforma fiscal redistributiva robusta.';
  } else if (ratio >= 2.9 && u >= 0.3 && u <= 0.56 && transfer <= 0.35) {
    regimeTag = 'Pico de desigualdade dual (efeito Kuznets + hukou)';
    diagnosis =
      'Com razão de renda urbano/rural elevada e urbanização na faixa intermediária (próxima ao ponto de virada de Kuznets), a transferência de população do campo para as cidades maximiza o peso do hiato entre grupos. Sem reformas no hukou nem transferências progressivas, o Top 10% concentra mais de 35% da renda nacional (tendência do pico de 2008 em Piketty, Yang & Zucman, 2019).';
  } else if (u >= 0.62 && urbanRuralContributionPct <= 35) {
    regimeTag = 'Convergência urbana — desigualdade agora intragrupo';
    diagnosis =
      'Na fase avançada de urbanização, a parcela do Gini explicada pelo hiato urbano–rural encolhe no ramo descendente da curva de Kuznets. A desigualdade remanescente passa a depender sobretudo da dispersão de salários e da concentração de capital privado dentro das cidades — exigindo imposto de renda progressivo e serviços públicos portáteis.';
  } else if (transfer >= 0.6) {
    regimeTag = 'Redistribuição fiscal ativa (“prosperidade comum”)';
    diagnosis =
      'Transferências fiscais progressivas (previdência rural, seguro saúde universal e tributação direta) reduzem significativamente o Gini pós-transferência em relação ao Gini de mercado, elevando a fatia da Base 50% mesmo quando o diferencial produtivo urbano–rural permanece relevante.';
  } else {
    regimeTag = 'Desigualdade estrutural em transição dual';
    diagnosis =
      'A Curva de Lorenz reflete a soma de duas forças simultâneas: o diferencial institucional urbano–rural sustentado pelo sistema hukou e a abertura do leque salarial e patrimonial nas cidades. Avançar na urbanização sem reduzir a razão urbano/rural inicialmente eleva o Gini até o pico de Kuznets antes de iniciar queda gradual.';
  }

  return {
    giniTotal: postEval.gini,
    giniMarket: marketEval.gini,
    giniBetween,
    urbanRuralContributionPct,
    redistributiveReductionPp,
    bottom50Share: postEval.bottom50Share,
    middle40Share: postEval.middle40Share,
    top10Share: postEval.top10Share,
    top10ToBottom50Ratio,
    postUrbanRuralRatio,
    theoreticalKuznetsPeakPct,
    lorenzCurve: sampleLorenz(postEval.lorenzFull, 40),
    regimeTag,
    diagnosis,
  };
}

export function computeKuznetsProfile(
  periodPreset: ChinaInequalityPeriod,
  urbanRuralRatio: number,
  fiscalTransfer: number,
): { points: KuznetsPoint[]; peak: KuznetsPoint } {
  const points: KuznetsPoint[] = [];
  for (let uPct = 18; uPct <= 75; uPct += 3) {
    const res = simulateChinaInequality({
      periodPreset,
      urbanRuralRatio,
      urbanizationRate: uPct,
      fiscalTransfer,
    });
    points.push({ urbanizationRate: uPct, gini: res.giniTotal });
  }
  if (points[points.length - 1].urbanizationRate < 75) {
    const res75 = simulateChinaInequality({
      periodPreset,
      urbanRuralRatio,
      urbanizationRate: 75,
      fiscalTransfer,
    });
    points.push({ urbanizationRate: 75, gini: res75.giniTotal });
  }

  let peak = points[0];
  for (const pt of points) {
    if (pt.gini > peak.gini) {
      peak = pt;
    }
  }
  return { points, peak };
}

function isPresetActive(current: ChinaInequalityProps, preset: ChinaInequalityProps): boolean {
  return (
    current.periodPreset === preset.periodPreset &&
    Math.abs(current.urbanRuralRatio - preset.urbanRuralRatio) < 0.05 &&
    Math.abs(current.urbanizationRate - preset.urbanizationRate) < 0.5 &&
    Math.abs(current.fiscalTransfer - preset.fiscalTransfer) < 0.5
  );
}

function ChinaInequalityLabComponent(props: ChinaInequalityProps) {
  const uid = useId();
  const [periodPreset, setPeriodPreset] = useState<ChinaInequalityPeriod>(props.periodPreset);
  const [urbanRuralRatio, setUrbanRuralRatio] = useState<number>(props.urbanRuralRatio);
  const [urbanizationRate, setUrbanizationRate] = useState<number>(props.urbanizationRate);
  const [fiscalTransfer, setFiscalTransfer] = useState<number>(props.fiscalTransfer);

  useEffect(() => {
    setPeriodPreset(props.periodPreset);
  }, [props.periodPreset]);

  useEffect(() => {
    setUrbanRuralRatio(props.urbanRuralRatio);
  }, [props.urbanRuralRatio]);

  useEffect(() => {
    setUrbanizationRate(props.urbanizationRate);
  }, [props.urbanizationRate]);

  useEffect(() => {
    setFiscalTransfer(props.fiscalTransfer);
  }, [props.fiscalTransfer]);

  const currentParams = useMemo<ChinaInequalityProps>(
    () => ({ periodPreset, urbanRuralRatio, urbanizationRate, fiscalTransfer }),
    [periodPreset, urbanRuralRatio, urbanizationRate, fiscalTransfer],
  );

  const sim = useMemo(() => simulateChinaInequality(currentParams), [currentParams]);

  const ref1978 = useMemo(
    () => simulateChinaInequality(CHINA_INEQUALITY_PRESETS[0].params),
    [],
  );

  const kuznets = useMemo(
    () => computeKuznetsProfile(periodPreset, urbanRuralRatio, fiscalTransfer),
    [periodPreset, urbanRuralRatio, fiscalTransfer],
  );

  const applyPreset = (preset: InequalityPreset) => {
    setPeriodPreset(preset.params.periodPreset);
    setUrbanRuralRatio(preset.params.urbanRuralRatio);
    setUrbanizationRate(preset.params.urbanizationRate);
    setFiscalTransfer(preset.params.fiscalTransfer);
  };

  const handleReset = () => {
    setPeriodPreset(props.periodPreset);
    setUrbanRuralRatio(props.urbanRuralRatio);
    setUrbanizationRate(props.urbanizationRate);
    setFiscalTransfer(props.fiscalTransfer);
  };

  // --- Geometria do Painel A: Curva de Lorenz ---
  const lLeft = 48;
  const lTop = 22;
  const lSize = 186;
  const lRight = lLeft + lSize;
  const lBottom = lTop + lSize;

  const mapLP = (p: number) => lLeft + clamp(p, 0, 1) * lSize;
  const mapLI = (y: number) => lBottom - clamp(y, 0, 1) * lSize;

  const lorenzPath = sim.lorenzCurve
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${mapLP(pt.popShare).toFixed(1)} ${mapLI(pt.incomeShare).toFixed(1)}`)
    .join(' ');
  const lorenzGiniAreaPath = `${lorenzPath} L ${mapLP(1).toFixed(1)} ${mapLI(1).toFixed(1)} L ${mapLP(0).toFixed(1)} ${mapLI(0).toFixed(1)} Z`;

  const ref1978Path = ref1978.lorenzCurve
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${mapLP(pt.popShare).toFixed(1)} ${mapLI(pt.incomeShare).toFixed(1)}`)
    .join(' ');

  const p50X = mapLP(0.5);
  const p50Y = mapLI(sim.bottom50Share / 100);
  const p90X = mapLP(0.9);
  const p90Y = mapLI((100 - sim.top10Share) / 100);

  // --- Geometria do Painel B: Barras de Estratos (topo) + Curva de Kuznets (base) ---
  const barX = 16;
  const barW = 328;
  const b50W = (sim.bottom50Share / 100) * barW;
  const m40W = (sim.middle40Share / 100) * barW;
  const t10W = Math.max(0, barW - b50W - m40W);

  const kLeft = 48;
  const kRight = 342;
  const kTop = 140;
  const kBottom = 224;
  const kW = kRight - kLeft;
  const kH = kBottom - kTop;

  const kMinGini = Math.max(0.15, Math.floor((Math.min(...kuznets.points.map((p) => p.gini), sim.giniTotal) - 0.03) * 20) / 20);
  const kMaxGini = Math.min(0.68, Math.ceil((Math.max(...kuznets.points.map((p) => p.gini), sim.giniTotal) + 0.03) * 20) / 20);
  const kSpanGini = Math.max(0.1, kMaxGini - kMinGini);

  const mapKU = (uPct: number) => kLeft + ((clamp(uPct, 18, 75) - 18) / (75 - 18)) * kW;
  const mapKG = (g: number) => kBottom - ((clamp(g, kMinGini, kMaxGini) - kMinGini) / kSpanGini) * kH;

  const kuznetsPath = kuznets.points
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${mapKU(pt.urbanizationRate).toFixed(1)} ${mapKG(pt.gini).toFixed(1)}`)
    .join(' ');

  const curKX = mapKU(urbanizationRate);
  const curKY = mapKG(sim.giniTotal);
  const peakKX = mapKU(kuznets.peak.urbanizationRate);
  const peakKY = mapKG(kuznets.peak.gini);

  return (
    <div
      className="cil-root"
      role="region"
      aria-label="Laboratório interativo da Curva de Lorenz, coeficiente de Gini e efeito Kuznets na China"
    >
      <style>{`
        .cil-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .cil-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .cil-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
        }
        .cil-btn {
          min-height: 38px;
          padding: 0.35rem 0.7rem;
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
        .cil-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .cil-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .cil-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .cil-btn--reset:hover {
          color: var(--ink);
        }
        .cil-btn:focus-visible,
        .cil-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .cil-controls-grid {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.8rem 1.2rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .cil-control {
          min-width: 0;
        }
        .cil-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.45rem;
          margin-bottom: 0.2rem;
        }
        .cil-label {
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--ink);
        }
        .cil-control-hint {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.3;
        }
        .cil-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.08rem 0.44rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .cil-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .cil-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.5rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .cil-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.55rem 0.65rem;
          min-width: 0;
        }
        .cil-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .cil-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.03rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .cil-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .cil-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .cil-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.15rem;
          line-height: 1.25;
        }
        .cil-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .cil-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.65rem 0.7rem 0.55rem;
          min-width: 0;
        }
        .cil-panel-title {
          font-size: 0.78rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.18rem;
          line-height: 1.3;
        }
        .cil-panel-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin: 0 0 0.35rem;
          line-height: 1.3;
        }
        .cil-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .cil-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.65rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .cil-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.2rem;
        }
        .cil-diagnosis p {
          margin: 0;
        }
        @media (max-width: 780px) {
          .cil-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.7rem;
          }
          .cil-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .cil-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .cil-btn {
            min-height: 44px;
            padding: 0.45rem 0.8rem;
          }
          .cil-range {
            height: 36px;
          }
        }
      `}</style>

      <div className="cil-header">
        <div className="cil-presets" role="group" aria-label="Marcos históricos de desigualdade na China">
          {CHINA_INEQUALITY_PRESETS.map((preset) => {
            const active = isPresetActive(currentParams, preset.params);
            return (
              <button
                key={preset.id}
                type="button"
                className="cil-btn"
                data-active={active}
                aria-pressed={active}
                onClick={() => applyPreset(preset)}
              >
                {preset.label} · {preset.subtitle}
              </button>
            );
          })}
        </div>
        <button type="button" className="cil-btn cil-btn--reset" onClick={handleReset}>
          Resetar
        </button>
      </div>

      <div className="cil-controls-grid">
        <div className="cil-control">
          <div className="cil-control-top">
            <label className="cil-label" htmlFor={`${uid}-ratio`}>
              Razão de renda urbano/rural
            </label>
            <span className="cil-pill">{formatPt(urbanRuralRatio, 1)}×</span>
          </div>
          <input
            id={`${uid}-ratio`}
            className="cil-range"
            type="range"
            min={1.5}
            max={3.5}
            step={0.1}
            value={urbanRuralRatio}
            onChange={(e) => setUrbanRuralRatio(Number(e.target.value))}
          />
          <div className="cil-control-hint">
            Hiato médio pré-transferência entre domicílios urbanos e rurais (efeito hukou).
          </div>
        </div>

        <div className="cil-control">
          <div className="cil-control-top">
            <label className="cil-label" htmlFor={`${uid}-urb`}>
              Taxa de urbanização
            </label>
            <span className="cil-pill">{formatPt(urbanizationRate, 0)}%</span>
          </div>
          <input
            id={`${uid}-urb`}
            className="cil-range"
            type="range"
            min={18}
            max={75}
            step={1}
            value={urbanizationRate}
            onChange={(e) => setUrbanizationRate(Number(e.target.value))}
          />
          <div className="cil-control-hint">
            Fração da população no setor urbano (varre a curva em U invertido de Kuznets).
          </div>
        </div>

        <div className="cil-control">
          <div className="cil-control-top">
            <label className="cil-label" htmlFor={`${uid}-fiscal`}>
              Progressividade fiscal
            </label>
            <span className="cil-pill">{formatPt(fiscalTransfer, 0)}/100</span>
          </div>
          <input
            id={`${uid}-fiscal`}
            className="cil-range"
            type="range"
            min={0}
            max={100}
            step={1}
            value={fiscalTransfer}
            onChange={(e) => setFiscalTransfer(Number(e.target.value))}
          />
          <div className="cil-control-hint">
            Intensidade de impostos progressivos e transferências focalizadas (dibao, previdência).
          </div>
        </div>
      </div>

      <div className="cil-metrics" aria-live="polite">
        <div className="cil-metric">
          <div className="cil-metric-label">Coeficiente de Gini</div>
          <div
            className="cil-metric-value"
            data-tone={sim.giniTotal >= 0.45 ? 'warn' : sim.giniTotal <= 0.34 ? 'ok' : undefined}
          >
            {formatPt(sim.giniTotal, 3)}
          </div>
          <div className="cil-metric-sub">
            1978: {formatPt(ref1978.giniTotal, 3)} ({formatSignedPt(sim.giniTotal - ref1978.giniTotal, 3)})
          </div>
        </div>

        <div className="cil-metric">
          <div className="cil-metric-label">Parcela do hiato hukou</div>
          <div className="cil-metric-value">{formatPt(sim.urbanRuralContributionPct, 1)}%</div>
          <div className="cil-metric-sub">
            Gini entre grupos: {formatPt(sim.giniBetween, 3)}
          </div>
        </div>

        <div className="cil-metric">
          <div className="cil-metric-label">Fatia dos 10% mais ricos</div>
          <div
            className="cil-metric-value"
            data-tone={sim.top10Share >= 40 ? 'warn' : sim.top10Share <= 28 ? 'ok' : undefined}
          >
            {formatPt(sim.top10Share, 1)}%
          </div>
          <div className="cil-metric-sub">Meio 40%: {formatPt(sim.middle40Share, 1)}%</div>
        </div>

        <div className="cil-metric">
          <div className="cil-metric-label">Fatia dos 50% mais pobres</div>
          <div
            className="cil-metric-value"
            data-tone={sim.bottom50Share < 15.5 ? 'warn' : sim.bottom50Share >= 22 ? 'ok' : undefined}
          >
            {formatPt(sim.bottom50Share, 1)}%
          </div>
          <div className="cil-metric-sub">
            Redução fiscal: −{formatPt(sim.redistributiveReductionPp, 1)} p.p. Gini
          </div>
        </div>
      </div>

      <div className="cil-viz-grid">
        {/* Painel A: Curva de Lorenz ao Vivo */}
        <div className="cil-panel">
          <h4 className="cil-panel-title">① Curva de Lorenz (simulação vs. referência 1978)</h4>
          <p className="cil-panel-sub">
            Área entre a diagonal de igualdade e a curva mede o Gini (G = 2 · Área A).
          </p>
          <svg
            className="cil-svg"
            viewBox="0 0 360 250"
            role="img"
            aria-label={`Curva de Lorenz com coeficiente de Gini igual a ${formatPt(sim.giniTotal, 3)}. Os 50 por cento mais pobres concentram ${formatPt(sim.bottom50Share, 1)} por cento da renda e os 10 por cento mais ricos concentram ${formatPt(sim.top10Share, 1)} por cento.`}
          >
            {/* Grade 20% em 20% */}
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
                    y={lBottom + 14}
                    textAnchor="middle"
                    fontSize="9.4"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {pct}%
                  </text>
                  <text
                    x={lLeft - 6}
                    y={gy + 3.2}
                    textAnchor="end"
                    fontSize="9.4"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {pct}%
                  </text>
                </g>
              );
            })}

            {/* Área sombreada da desigualdade (Área A) */}
            <path d={lorenzGiniAreaPath} fill="var(--accent)" fillOpacity="0.14" />

            {/* Linha de igualdade perfeita (45°) */}
            <line
              x1={mapLP(0)}
              y1={mapLI(0)}
              x2={mapLP(1)}
              y2={mapLI(1)}
              stroke="var(--border-strong)"
              strokeWidth="1.5"
              strokeDasharray="5 3"
            />
            <text
              x={mapLP(0.36)}
              y={mapLI(0.42)}
              fontSize="9.2"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-45 ${mapLP(0.36)} ${mapLI(0.42)})`}
            >
              Igualdade perfeita (G = 0)
            </text>

            {/* Curva de referência histórica de 1978 (tracejada fina Okabe-Ito teal) */}
            <path
              d={ref1978Path}
              fill="none"
              stroke="var(--chart-3, #007556)"
              strokeWidth="1.8"
              strokeDasharray="4 3"
              strokeLinejoin="round"
            />

            {/* Curva de Lorenz atual (contínua espessa) */}
            <path
              d={lorenzPath}
              fill="none"
              stroke="var(--accent)"
              strokeWidth="2.8"
              strokeLinejoin="round"
            />

            {/* Eixos principais */}
            <rect
              x={lLeft}
              y={lTop}
              width={lSize}
              height={lSize}
              fill="none"
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />

            {/* Guias e marcadores em P = 50% e P = 90% */}
            <line
              x1={p50X}
              y1={p50Y}
              x2={p50X}
              y2={lBottom}
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="1.1"
              strokeDasharray="2 2"
            />
            <line
              x1={lLeft}
              y1={p50Y}
              x2={p50X}
              y2={p50Y}
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="1.1"
              strokeDasharray="2 2"
            />
            <circle
              cx={p50X}
              cy={p50Y}
              r="4.2"
              fill="var(--surface)"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="2"
            />

            <line
              x1={p90X}
              y1={p90Y}
              x2={lRight}
              y2={p90Y}
              stroke="var(--chart-2, #b85000)"
              strokeWidth="1.1"
              strokeDasharray="2 2"
            />
            <rect
              x={p90X - 3.6}
              y={p90Y - 3.6}
              width="7.2"
              height="7.2"
              fill="var(--surface)"
              stroke="var(--chart-2, #b85000)"
              strokeWidth="2"
            />

            {/* Anotações laterais integradas (zero sobreposição com a curva) */}
            <g transform={`translate(${lRight + 10}, ${lTop + 8})`}>
              <line x1="0" y1="6" x2="18" y2="6" stroke="var(--accent)" strokeWidth="2.6" />
              <text
                x="23"
                y="9.5"
                fontSize="9.6"
                fontWeight="700"
                fill="var(--ink)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Atual (G={formatPt(sim.giniTotal, 2)})
              </text>

              <line
                x1="0"
                y1="26"
                x2="18"
                y2="26"
                stroke="var(--chart-3, #007556)"
                strokeWidth="1.8"
                strokeDasharray="4 3"
              />
              <text
                x="23"
                y="29.5"
                fontSize="9.4"
                fontWeight="600"
                fill="var(--chart-3, #007556)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Ref. 1978 ({formatPt(ref1978.giniTotal, 2)})
              </text>

              <circle
                cx="9"
                cy="62"
                r="4"
                fill="var(--surface)"
                stroke="var(--chart-1, #006ba4)"
                strokeWidth="2"
              />
              <text
                x="19"
                y="60"
                fontSize="9.2"
                fontWeight="700"
                fill="var(--chart-1, #006ba4)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Base 50%
              </text>
              <text
                x="19"
                y="72"
                fontSize="9.8"
                fontWeight="700"
                fill="var(--ink)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                {formatPt(sim.bottom50Share, 1)}% renda
              </text>

              <rect
                x="5.5"
                y="94"
                width="7"
                height="7"
                fill="var(--surface)"
                stroke="var(--chart-2, #b85000)"
                strokeWidth="2"
              />
              <text
                x="19"
                y="96"
                fontSize="9.2"
                fontWeight="700"
                fill="var(--chart-2, #b85000)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Top 10%
              </text>
              <text
                x="19"
                y="108"
                fontSize="9.8"
                fontWeight="700"
                fill="var(--ink)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                {formatPt(sim.top10Share, 1)}% renda
              </text>

              <text
                x="0"
                y="142"
                fontSize="8.8"
                fill="var(--muted)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Gini mercado:
              </text>
              <text
                x="0"
                y="154"
                fontSize="9.6"
                fontWeight="700"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                {formatPt(sim.giniMarket, 3)}
              </text>
              <text
                x="0"
                y="172"
                fontSize="8.8"
                fill="var(--muted)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Razão pós-fiscal:
              </text>
              <text
                x="0"
                y="184"
                fontSize="9.6"
                fontWeight="700"
                fill="var(--ink)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                {formatPt(sim.postUrbanRuralRatio, 2)}×
              </text>
            </g>

            {/* Rótulos dos eixos */}
            <text
              x={(lLeft + lRight) / 2}
              y={241}
              textAnchor="middle"
              fontSize="9.8"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              População acumulada (do mais pobre ao mais rico)
            </text>
            <text
              x={13}
              y={(lTop + lBottom) / 2}
              textAnchor="middle"
              fontSize="9.8"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 13 ${(lTop + lBottom) / 2})`}
            >
              Renda acumulada (%)
            </text>
          </svg>
        </div>

        {/* Painel B: Barras de Estratos + Curva de Kuznets Interativa */}
        <div className="cil-panel">
          <h4 className="cil-panel-title">② Estratos de renda e efeito Kuznets urbano–rural</h4>
          <p className="cil-panel-sub">
            Fatia por estrato (soma = 100%) e trajetória do Gini ao variar a urbanização.
          </p>
          <svg
            className="cil-svg"
            viewBox="0 0 364 250"
            role="img"
            aria-label={`Distribuição de renda: Base 50 por cento recebe ${formatPt(sim.bottom50Share, 1)} por cento, Meio 40 por cento recebe ${formatPt(sim.middle40Share, 1)} por cento e Top 10 por cento recebe ${formatPt(sim.top10Share, 1)} por cento. Na curva de Kuznets, o pico de Gini ocorre perto de ${formatPt(kuznets.peak.urbanizationRate, 0)} por cento de urbanização.`}
          >
            <defs>
              <pattern
                id={`${uid}-pat-top10`}
                width="6"
                height="6"
                patternUnits="userSpaceOnUse"
                patternTransform="rotate(45)"
              >
                <rect width="6" height="6" fill="var(--chart-2, #b85000)" />
                <line
                  x1="0"
                  y1="0"
                  x2="0"
                  y2="6"
                  stroke="var(--paper)"
                  strokeOpacity="0.3"
                  strokeWidth="2"
                />
              </pattern>
              <pattern
                id={`${uid}-pat-base50`}
                width="6"
                height="6"
                patternUnits="userSpaceOnUse"
              >
                <rect width="6" height="6" fill="var(--chart-3, #007556)" />
                <circle cx="3" cy="3" r="1.1" fill="var(--paper)" fillOpacity="0.35" />
              </pattern>
              <clipPath id={`${uid}-share-clip`}>
                <rect x={barX} y="24" width={barW} height="26" rx="5" />
              </clipPath>
            </defs>

            {/* Bloco superior: Barra empilhada Base 50% / Meio 40% / Top 10% */}
            <text
              x={barX}
              y="16"
              fontSize="10"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Distribuição da renda nacional por estrato
            </text>
            <text
              x={barX + barW}
              y="16"
              textAnchor="end"
              fontSize="9.4"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Top10/Base50 = {formatPt(sim.top10ToBottom50Ratio, 1)}×
            </text>

            <rect
              x={barX}
              y="24"
              width={barW}
              height="26"
              rx="5"
              fill="var(--paper)"
              stroke="var(--border-strong)"
              strokeWidth="1"
            />
            <g clipPath={`url(#${uid}-share-clip)`}>
              <rect x={barX} y="24" width={b50W} height="26" fill={`url(#${uid}-pat-base50)`} />
              <rect x={barX + b50W} y="24" width={m40W} height="26" fill="var(--chart-1, #006ba4)" />
              <rect
                x={barX + b50W + m40W}
                y="24"
                width={t10W}
                height="26"
                fill={`url(#${uid}-pat-top10)`}
              />
            </g>

            {/* Legenda direta integrada dos 3 estratos */}
            <g transform={`translate(${barX}, 64)`}>
              <rect x="0" y="-8" width="9" height="9" rx="2" fill={`url(#${uid}-pat-base50)`} />
              <text
                x="13"
                y="0"
                fontSize="9.5"
                fontWeight="600"
                fill="var(--ink)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Base 50%:{' '}
                <tspan fontWeight="700" fill="var(--chart-3, #007556)">
                  {formatPt(sim.bottom50Share, 1)}%
                </tspan>
              </text>

              <rect x="114" y="-8" width="9" height="9" rx="2" fill="var(--chart-1, #006ba4)" />
              <text
                x="127"
                y="0"
                fontSize="9.5"
                fontWeight="600"
                fill="var(--ink)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Meio 40%:{' '}
                <tspan fontWeight="700" fill="var(--chart-1, #006ba4)">
                  {formatPt(sim.middle40Share, 1)}%
                </tspan>
              </text>

              <rect x="228" y="-8" width="9" height="9" rx="2" fill={`url(#${uid}-pat-top10)`} />
              <text
                x="241"
                y="0"
                fontSize="9.5"
                fontWeight="600"
                fill="var(--ink)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Top 10%:{' '}
                <tspan fontWeight="700" fill="var(--chart-2, #b85000)">
                  {formatPt(sim.top10Share, 1)}%
                </tspan>
              </text>
            </g>

            {/* Divisória sutil entre os dois subpainéis */}
            <line
              x1={barX}
              y1="82"
              x2={barX + barW}
              y2="82"
              stroke="var(--line)"
              strokeWidth="1"
            />

            {/* Bloco inferior: Efeito Kuznets (Gini total × Taxa de urbanização 18%–75%) */}
            <text
              x={barX}
              y="100"
              fontSize="10"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Efeito Kuznets ao variar urbanização (R = {formatPt(urbanRuralRatio, 1)}×)
            </text>
            <text
              x={barX}
              y="113"
              fontSize="9"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Pico do Gini total perto de {formatPt(kuznets.peak.urbanizationRate, 0)}% de urbanização (entre grupos: {formatPt(sim.theoreticalKuznetsPeakPct, 0)}%).
            </text>

            {/* Grade da curva de Kuznets */}
            {[kMinGini, (kMinGini + kMaxGini) / 2, kMaxGini].map((tick, idx) => {
              const ty = mapKG(tick);
              return (
                <g key={`kg-${idx}`}>
                  <line x1={kLeft} y1={ty} x2={kRight} y2={ty} stroke="var(--line)" strokeWidth="1" />
                  <text
                    x={kLeft - 6}
                    y={ty + 3}
                    textAnchor="end"
                    fontSize="9"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(tick, 2)}
                  </text>
                </g>
              );
            })}

            {[20, 35, 50, 65, 75].map((uTick) => {
              const tx = mapKU(uTick);
              return (
                <g key={`ku-${uTick}`}>
                  <line x1={tx} y1={kTop} x2={tx} y2={kBottom} stroke="var(--line)" strokeWidth="1" />
                  <text
                    x={tx}
                    y={kBottom + 13}
                    textAnchor="middle"
                    fontSize="9.2"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {uTick}%
                  </text>
                </g>
              );
            })}

            {/* Eixos de Kuznets */}
            <line x1={kLeft} y1={kBottom} x2={kRight} y2={kBottom} stroke="var(--border-strong)" strokeWidth="1.2" />
            <line x1={kLeft} y1={kTop} x2={kLeft} y2={kBottom} stroke="var(--border-strong)" strokeWidth="1.2" />

            {/* Linha vertical marcando o pico de Kuznets */}
            <line
              x1={peakKX}
              y1={kTop}
              x2={peakKX}
              y2={kBottom}
              stroke="var(--warn)"
              strokeOpacity="0.65"
              strokeWidth="1.1"
              strokeDasharray="3 2"
            />
            <polygon
              points={`${peakKX},${peakKY - 4.5} ${peakKX + 4.5},${peakKY} ${peakKX},${peakKY + 4.5} ${peakKX - 4.5},${peakKY}`}
              fill="var(--surface)"
              stroke="var(--warn)"
              strokeWidth="1.8"
            />
            <text
              x={clamp(peakKX, kLeft + 44, kRight - 44)}
              y={kTop - 5}
              textAnchor="middle"
              fontSize="8.8"
              fontWeight="700"
              fill="var(--warn)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Pico ({formatPt(kuznets.peak.urbanizationRate, 0)}%; G={formatPt(kuznets.peak.gini, 2)})
            </text>

            {/* Curva de Kuznets */}
            <path
              d={kuznetsPath}
              fill="none"
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth="2.3"
              strokeLinejoin="round"
            />

            {/* Posição atual do usuário na curva de Kuznets */}
            <line
              x1={curKX}
              y1={curKY}
              x2={curKX}
              y2={kBottom}
              stroke="var(--accent)"
              strokeWidth="1.2"
              strokeDasharray="2 2"
            />
            <circle
              cx={curKX}
              cy={curKY}
              r="5.5"
              fill="var(--accent)"
              stroke="var(--paper)"
              strokeWidth="2"
            />
            <text
              x={curKX > kLeft + kW * 0.68 ? curKX - 9 : curKX + 9}
              y={curKY > kBottom - 16 ? curKY - 8 : curKY + 14}
              textAnchor={curKX > kLeft + kW * 0.68 ? 'end' : 'start'}
              fontSize="9.2"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Atual ({formatPt(urbanizationRate, 0)}%)
            </text>

            <text
              x={(kLeft + kRight) / 2}
              y={247}
              textAnchor="middle"
              fontSize="9.4"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Taxa de urbanização (%)
            </text>
            <text
              x={13}
              y={(kTop + kBottom) / 2}
              textAnchor="middle"
              fontSize="9.4"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 13 ${(kTop + kBottom) / 2})`}
            >
              Gini
            </text>
          </svg>
        </div>
      </div>

      <div className="cil-diagnosis" aria-live="polite">
        <div className="cil-diagnosis-tag">Diagnóstico distributivo · {sim.regimeTag}</div>
        <p>{sim.diagnosis}</p>
      </div>
    </div>
  );
}

export const chinaInequalityLabWidget: WidgetDefinition<ChinaInequalityProps> = {
  id: 'china-inequality-lab',
  bookSlug: 'china-moderna',
  kind: 'interactive_lab',
  title: 'Desigualdade na China: Curva de Lorenz, Gini e efeito Kuznets urbano–rural',
  propsSchema: chinaInequalityPropsSchema,
  defaultProps: CHINA_INEQUALITY_DEFAULT_PROPS,
  Component: ChinaInequalityLabComponent,
};

export default chinaInequalityLabWidget;
