import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const inertialInflationUrvPropsSchema = z
  .object({
    regime: z.enum(['freeze_cruzado', 'urv_real']).default('urv_real'),
    initialMonthlyInflationPct: z.number().min(10).max(50).default(40),
    wageResetCycleMonths: z.number().int().min(3).max(12).default(6),
    fiscalAnchorCredibility: z.number().min(0).max(100).default(80),
  })
  .strict();

export type InertialInflationUrvProps = z.infer<typeof inertialInflationUrvPropsSchema>;

export const INERTIAL_INFLATION_URV_DEFAULT_PROPS: InertialInflationUrvProps = {
  regime: 'urv_real',
  initialMonthlyInflationPct: 40,
  wageResetCycleMonths: 6,
  fiscalAnchorCredibility: 80,
};

export interface UrvPreset {
  id: 'cruzado1986' | 'real1994' | 'urvNoFiscal';
  label: string;
  params: InertialInflationUrvProps;
}

export const INERTIAL_INFLATION_PRESETS: readonly UrvPreset[] = [
  {
    id: 'cruzado1986',
    label: 'Plano Cruzado (Congelamento 1986)',
    params: {
      regime: 'freeze_cruzado',
      initialMonthlyInflationPct: 16,
      wageResetCycleMonths: 6,
      fiscalAnchorCredibility: 35,
    },
  },
  {
    id: 'real1994',
    label: 'Plano Real (URV + PAI/FSE 1994)',
    params: {
      regime: 'urv_real',
      initialMonthlyInflationPct: 45,
      wageResetCycleMonths: 4,
      fiscalAnchorCredibility: 85,
    },
  },
  {
    id: 'urvNoFiscal',
    label: 'URV sem Âncora Fiscal',
    params: {
      regime: 'urv_real',
      initialMonthlyInflationPct: 40,
      wageResetCycleMonths: 6,
      fiscalAnchorCredibility: 20,
    },
  },
] as const;

export interface WageSeriesPoint {
  t: number;
  wage: number;
}

export interface InflationMonthPoint {
  month: number;
  inflationPct: number;
}

export interface InertialSimulationResult {
  prePeakWage: number;
  preMeanWage: number;
  preTroughWage: number;
  dayDSpreadPp: number;
  wageCategories: [WageSeriesPoint[], WageSeriesPoint[], WageSeriesPoint[]];
  inflationSeries: InflationMonthPoint[];
  month3InflationPct: number;
  month12InflationPct: number;
  month18InflationPct: number;
  accumulated12mPct: number;
  regimeTag: string;
  diagnosis: string;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function formatPt(value: number, digits = 1): string {
  return value.toFixed(digits).replace('.', ',');
}

function modPositive(n: number, m: number): number {
  return ((n % m) + m) % m;
}

export function simulateInertialInflationUrv(
  params: InertialInflationUrvProps,
): InertialSimulationResult {
  const regime = params.regime;
  const pi0Pct = clamp(params.initialMonthlyInflationPct, 10, 50);
  const pi0 = pi0Pct / 100;
  const cycle = Math.round(clamp(params.wageResetCycleMonths, 3, 12));
  const fiscalCred = clamp(params.fiscalAnchorCredibility, 0, 100) / 100;

  // 1. Propriedades do dente-de-serra antes do Dia D (t < 0)
  const prePeakWage = 100;
  let meanSum = 0;
  for (let k = 0; k < cycle; k += 1) {
    meanSum += 100 / Math.pow(1 + pi0, k);
  }
  const preMeanWage = meanSum / cycle;
  const preTroughWage = 100 / Math.pow(1 + pi0, cycle - 1);
  const relativeDistortion = (prePeakWage - preTroughWage) / Math.max(1, preMeanWage);

  // 2. Simulação da inflação mensal após o Dia D (meses 0 a 18)
  const inflationSeries: InflationMonthPoint[] = [{ month: 0, inflationPct: pi0Pct }];

  if (regime === 'freeze_cruzado') {
    const reboundCeiling = clamp(
      pi0Pct * (0.75 + 0.55 * (1 - fiscalCred)) + 14 * (1 - fiscalCred) + 5 * relativeDistortion,
      10,
      58,
    );
    for (let m = 1; m <= 18; m += 1) {
      let inf: number;
      if (m <= 4) {
        // Compressão administrativa inicial via tabelamento (com ágio crescente se credibilidade baixa)
        inf = 0.9 + (1 - fiscalCred) * 1.4 + (m - 1) * (0.28 + 0.35 * (1 - fiscalCred));
      } else {
        // Ruptura do congelamento: escassez, desalinhamento de preços relativos e repique
        const logistic = 1 / (1 + Math.exp(-0.55 * (m - (8.5 + 2.2 * fiscalCred))));
        const baseDrift = 2.2 + 0.45 * (m - 4) * (1 - 0.35 * fiscalCred);
        inf = baseDrift + reboundCeiling * logistic;
      }
      inflationSeries.push({ month: m, inflationPct: clamp(inf, 0.5, 60) });
    }
  } else {
    // Regime URV -> Real: eliminação da inércia na conversão, mas sustentabilidade depende da âncora fiscal
    const fiscalEquilibrium =
      0.55 + Math.pow(1 - fiscalCred, 1.85) * 18.5 + 0.03 * pi0Pct * (1 - fiscalCred);
    const month1Residual = clamp(2.8 + 0.06 * pi0Pct + 2.4 * (1 - fiscalCred), 2.5, 11);

    for (let m = 1; m <= 18; m += 1) {
      let inf: number;
      if (m === 1) {
        inf = month1Residual;
      } else if (m <= 4) {
        const w = (m - 1) / 3;
        const lowPoint = clamp(1.0 + (1 - fiscalCred) * 4.5, 0.7, 9);
        inf = month1Residual * (1 - w) + lowPoint * w;
      } else {
        // Se âncora fiscal for forte, converge para ~0,7%–1,4% a.m.; se fraca, déficit monetizado reacelera
        const prevInf = inflationSeries[m - 1].inflationPct;
        const speed = fiscalCred >= 0.6 ? 0.32 : 0.24;
        inf = prevInf + speed * (fiscalEquilibrium - prevInf);
      }
      inflationSeries.push({ month: m, inflationPct: clamp(inf, 0.4, 55) });
    }
  }

  // 3. Trajetória dos salários reais de 3 categorias dessincronizadas (t = -12 a +12 meses)
  // Defasagens no ciclo N: Categoria A no pico em t = 0, Categoria B intermediária, Categoria C próxima do vale
  const offsets: [number, number, number] = [
    0,
    Math.max(1, Math.round(cycle / 3)),
    Math.max(2, Math.round((2 * cycle) / 3)),
  ];

  const categories = offsets.map((offset) => {
    const pts: WageSeriesPoint[] = [];

    // Fase pré-Dia D (t = -12 até t = 0-)
    for (let m = -12; m <= 0; m += 1) {
      const age = modPositive(m + offset, cycle);
      const valAtMonth = 100 / Math.pow(1 + pi0, age);

      // Na entrada de cada data-base (age === 0, m > -12), inserimos o ponto imediatamente anterior no vale para desenhar o dente-de-serra nítido
      if (age === 0 && m > -12) {
        const prevTrough = 100 / Math.pow(1 + pi0, cycle - 1);
        pts.push({ t: m - 0.02, wage: prevTrough });
      }

      if (m < 0) {
        pts.push({ t: m, wage: valAtMonth });
      } else {
        // Momento exato do Dia D (t = 0)
        if (regime === 'urv_real') {
          // Na URV, todas as categorias são convertidas para a média real em t = 0 (alinhamento sincronizado)
          pts.push({ t: -0.02, wage: valAtMonth });
          pts.push({ t: 0, wage: preMeanWage });
        } else {
          // No congelamento (Cruzado), a foto de t = 0 cristaliza quem está no pico e quem está no vale
          // (com leve abono/ajuste parcial que não elimina a assimetria relativa)
          const frozenWage = clamp(valAtMonth * 1.04, preTroughWage, 104);
          pts.push({ t: 0, wage: frozenWage });
        }
      }
    }

    // Fase pós-Dia D (t = 1 até t = 12)
    let currentWage = pts[pts.length - 1].wage;
    const dayDWage = currentWage;

    for (let m = 1; m <= 12; m += 1) {
      const monthlyInf = inflationSeries[m].inflationPct / 100;
      if (regime === 'freeze_cruzado') {
        // Erosão progressiva pela inflação reprimida/repique; gatilho salarial dispara quando inflação acumulada passa de 20%
        currentWage = currentWage / (1 + monthlyInf * 0.72);
        const resetCheck = modPositive(m + offset, cycle);
        if (m >= 7 && resetCheck === 0) {
          pts.push({ t: m - 0.02, wage: currentWage });
          // Recomposição parcial reacende conflito distributivo
          currentWage = clamp(dayDWage * 0.94, preTroughWage, 102);
        }
        pts.push({ t: m, wage: clamp(currentWage, 12, 106) });
      } else {
        // Na URV -> Real, salários permanecem sincronizados perto da média real;
        // só sofrem corrosão relevante se a âncora fiscal falhar e a inflação voltar a subir
        const erosionFactor = fiscalCred >= 0.65 ? 0.16 : 0.48;
        currentWage = currentWage / (1 + Math.max(0, monthlyInf - 0.01) * erosionFactor);
        // Reajuste anual ordenado em t = 12 quando inflação residual é moderada
        if (m === 12 && fiscalCred < 0.55) {
          pts.push({ t: m - 0.02, wage: currentWage });
          currentWage = preMeanWage * (0.9 + 0.1 * fiscalCred);
        }
        pts.push({ t: m, wage: clamp(currentWage, 15, 104) });
      }
    }

    return pts;
  }) as [WageSeriesPoint[], WageSeriesPoint[], WageSeriesPoint[]];

  // Dispersão salarial no exato momento do Dia D (t = 0)
  const dayDWages = categories.map((series) => {
    const pt0 = series.find((pt) => pt.t === 0);
    return pt0 ? pt0.wage : preMeanWage;
  });
  const dayDSpreadPp = Math.max(...dayDWages) - Math.min(...dayDWages);

  // Inflação acumulada em 12 meses após o Dia D (m = 1..12)
  let factor12 = 1;
  for (let m = 1; m <= 12; m += 1) {
    factor12 *= 1 + inflationSeries[m].inflationPct / 100;
  }
  const accumulated12mPct = (factor12 - 1) * 100;

  const month3InflationPct = inflationSeries[3].inflationPct;
  const month12InflationPct = inflationSeries[12].inflationPct;
  const month18InflationPct = inflationSeries[18].inflationPct;

  let regimeTag: string;
  let diagnosis: string;

  if (regime === 'freeze_cruzado') {
    regimeTag = 'Congelamento sem sincronização (risco de repique e escassez)';
    diagnosis = `Ao congelar preços e salários no Dia D, o choque cristaliza uma dispersão de ${formatPt(dayDSpreadPp, 1)} pontos entre categorias recém-reajustadas (pico) e defasadas (vale). O tabelamento derruba a inflação aparente nos primeiros meses (${formatPt(month3InflationPct, 1)}% no mês 3), mas o desalinhamento de preços relativos, o desabastecimento e o ágio rompem o congelamento e empurram a inflação de volta para ${formatPt(month12InflationPct, 1)}% a.m. no mês 12.`;
  } else if (fiscalCred >= 0.65) {
    regimeTag = 'Desinflação coordenada (URV + âncora fiscal consistente)';
    diagnosis = `A conversão prévia pela Unidade Real de Valor (URV) sincroniza os salários pela média real (${formatPt(preMeanWage, 1)} pts), zerando a dispersão distributiva no Dia D sem confiscos nem congelamento. Combinada à credibilidade fiscal elevada (PAI/FSE), a inflação cai de ${formatPt(pi0Pct, 0)}% a.m. para ${formatPt(month12InflationPct, 1)}% a.m. no mês 12 e sustenta o poder de compra real.`;
  } else {
    regimeTag = 'Inércia quebrada, mas âncora fiscal insuficiente';
    diagnosis = `A engenharia da URV consegue alinhar os salários relativos na conversão (dispersão de ${formatPt(dayDSpreadPp, 1)} pts no Dia D) e produz queda abrupta inicial da inflação. Porém, com baixa credibilidade fiscal (${formatPt(params.fiscalAnchorCredibility, 0)}/100), o financiamento monetário do déficit impede a consolidação da moeda nova e faz a inflação reacelerar para ${formatPt(month18InflationPct, 1)}% a.m. no mês 18 — mostrando por que a Etapa 1 (ajuste fiscal) era indispensável no Plano Real.`;
  }

  return {
    prePeakWage,
    preMeanWage,
    preTroughWage,
    dayDSpreadPp,
    wageCategories: categories,
    inflationSeries,
    month3InflationPct,
    month12InflationPct,
    month18InflationPct,
    accumulated12mPct,
    regimeTag,
    diagnosis,
  };
}

function isPresetActive(
  current: InertialInflationUrvProps,
  preset: InertialInflationUrvProps,
): boolean {
  return (
    current.regime === preset.regime &&
    Math.abs(current.initialMonthlyInflationPct - preset.initialMonthlyInflationPct) < 0.5 &&
    current.wageResetCycleMonths === preset.wageResetCycleMonths &&
    Math.abs(current.fiscalAnchorCredibility - preset.fiscalAnchorCredibility) < 1
  );
}

function InertialInflationUrvLabComponent(props: InertialInflationUrvProps) {
  const uid = useId();
  const [regime, setRegime] = useState<'freeze_cruzado' | 'urv_real'>(props.regime);
  const [initialMonthlyInflationPct, setInitialMonthlyInflationPct] = useState<number>(
    props.initialMonthlyInflationPct,
  );
  const [wageResetCycleMonths, setWageResetCycleMonths] = useState<number>(
    props.wageResetCycleMonths,
  );
  const [fiscalAnchorCredibility, setFiscalAnchorCredibility] = useState<number>(
    props.fiscalAnchorCredibility,
  );

  useEffect(() => {
    setRegime(props.regime);
  }, [props.regime]);

  useEffect(() => {
    setInitialMonthlyInflationPct(props.initialMonthlyInflationPct);
  }, [props.initialMonthlyInflationPct]);

  useEffect(() => {
    setWageResetCycleMonths(props.wageResetCycleMonths);
  }, [props.wageResetCycleMonths]);

  useEffect(() => {
    setFiscalAnchorCredibility(props.fiscalAnchorCredibility);
  }, [props.fiscalAnchorCredibility]);

  const currentParams = useMemo<InertialInflationUrvProps>(
    () => ({
      regime,
      initialMonthlyInflationPct,
      wageResetCycleMonths,
      fiscalAnchorCredibility,
    }),
    [regime, initialMonthlyInflationPct, wageResetCycleMonths, fiscalAnchorCredibility],
  );

  const sim = useMemo(() => simulateInertialInflationUrv(currentParams), [currentParams]);

  const applyPreset = (preset: UrvPreset) => {
    setRegime(preset.params.regime);
    setInitialMonthlyInflationPct(preset.params.initialMonthlyInflationPct);
    setWageResetCycleMonths(preset.params.wageResetCycleMonths);
    setFiscalAnchorCredibility(preset.params.fiscalAnchorCredibility);
  };

  const handleReset = () => {
    setRegime(props.regime);
    setInitialMonthlyInflationPct(props.initialMonthlyInflationPct);
    setWageResetCycleMonths(props.wageResetCycleMonths);
    setFiscalAnchorCredibility(props.fiscalAnchorCredibility);
  };

  // --- Geometria Gráfico A: Salários reais (t = -12 a +12 meses) ---
  const aLeft = 44;
  const aRight = 358;
  const aTop = 26;
  const aBottom = 182;
  const aW = aRight - aLeft;
  const aH = aBottom - aTop;

  const mapTimeA = (t: number) => aLeft + ((t + 12) / 24) * aW;
  const mapWageY = (w: number) => aBottom - (clamp(w, 0, 110) / 110) * aH;
  const dayDX = mapTimeA(0);
  const meanY = mapWageY(sim.preMeanWage);

  const categoryStyles = [
    {
      name: 'Categoria A (pico no Dia D)',
      color: 'var(--chart-1, #006ba4)',
      dash: undefined,
      width: '2.2',
    },
    {
      name: 'Categoria B (defasagem média)',
      color: 'var(--chart-3, #007556)',
      dash: '6 3',
      width: '2.0',
    },
    {
      name: 'Categoria C (vale no Dia D)',
      color: 'var(--chart-2, #b85000)',
      dash: '2.5 2.5',
      width: '2.1',
    },
  ] as const;

  const wagePaths = sim.wageCategories.map((series) =>
    series
      .map(
        (pt, idx) =>
          `${idx === 0 ? 'M' : 'L'} ${mapTimeA(pt.t).toFixed(1)} ${mapWageY(pt.wage).toFixed(1)}`,
      )
      .join(' '),
  );

  // --- Geometria Gráfico B: Inflação mensal pós-Dia D (m = 0 a 18) ---
  const bLeft = 44;
  const bRight = 358;
  const bTop = 26;
  const bBottom = 182;
  const bW = bRight - bLeft;
  const bH = bBottom - bTop;

  const maxInfRaw = Math.max(
    20,
    ...sim.inflationSeries.map((pt) => pt.inflationPct),
  );
  const infAxisMax = Math.ceil(maxInfRaw / 10) * 10;

  const mapMonthB = (m: number) => bLeft + (m / 18) * bW;
  const mapInfY = (inf: number) => bBottom - (clamp(inf, 0, infAxisMax) / infAxisMax) * bH;

  const infPath = sim.inflationSeries
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapMonthB(pt.month).toFixed(1)} ${mapInfY(pt.inflationPct).toFixed(1)}`,
    )
    .join(' ');
  const infArea = `${infPath} L ${mapMonthB(18).toFixed(1)} ${bBottom.toFixed(1)} L ${mapMonthB(0).toFixed(1)} ${bBottom.toFixed(1)} Z`;

  const infStrokeColor =
    regime === 'freeze_cruzado' || sim.month12InflationPct > 5
      ? 'var(--chart-2, #b85000)'
      : 'var(--chart-3, #007556)';

  const infTicks = [0, Math.round(infAxisMax * 0.25), Math.round(infAxisMax * 0.5), Math.round(infAxisMax * 0.75), infAxisMax];

  return (
    <div
      className="iiu-root"
      role="region"
      aria-label="Laboratório interativo de inflação inercial, congelamento de preços e engenharia da URV"
    >
      <style>{`
        .iiu-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .iiu-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .iiu-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
        }
        .iiu-btn {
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
        .iiu-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .iiu-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .iiu-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .iiu-btn--reset:hover {
          color: var(--ink);
        }
        .iiu-btn:focus-visible,
        .iiu-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .iiu-regime-row {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.6rem;
          padding: 0.72rem 0 0.2rem;
        }
        .iiu-regime-label {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .iiu-segmented {
          display: inline-flex;
          flex-wrap: wrap;
          gap: 0.35rem;
        }
        .iiu-controls-grid {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.8rem 1.2rem;
          padding: 0.65rem 0 0.8rem;
          border-bottom: 1px solid var(--line);
        }
        .iiu-control {
          min-width: 0;
        }
        .iiu-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.2rem;
        }
        .iiu-label {
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--ink);
        }
        .iiu-control-hint {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.1rem;
          line-height: 1.3;
        }
        .iiu-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.08rem 0.44rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .iiu-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          min-height: 40px;
          display: block;
        }
        .iiu-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.5rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .iiu-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.55rem 0.65rem;
          min-width: 0;
        }
        .iiu-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .iiu-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.02rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .iiu-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .iiu-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .iiu-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.15rem;
          line-height: 1.25;
        }
        .iiu-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .iiu-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.65rem 0.7rem 0.55rem;
          min-width: 0;
        }
        .iiu-panel-title {
          font-size: 0.78rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.18rem;
          line-height: 1.3;
        }
        .iiu-panel-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin: 0 0 0.35rem;
          line-height: 1.3;
        }
        .iiu-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.75rem;
          margin: 0 0 0.35rem;
          font-size: 0.69rem;
          color: var(--muted);
        }
        .iiu-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.3rem;
        }
        .iiu-swatch {
          width: 10px;
          height: 10px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .iiu-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .iiu-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.65rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .iiu-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.2rem;
        }
        .iiu-diagnosis p {
          margin: 0;
        }
        @media (max-width: 780px) {
          .iiu-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.65rem;
          }
          .iiu-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .iiu-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .iiu-btn {
            min-height: 44px;
            padding: 0.45rem 0.78rem;
          }
          .iiu-range {
            min-height: 44px;
          }
        }
      `}</style>

      <div className="iiu-header">
        <div className="iiu-presets" role="group" aria-label="Cenários históricos de estabilização">
          {INERTIAL_INFLATION_PRESETS.map((preset) => {
            const active = isPresetActive(currentParams, preset.params);
            return (
              <button
                key={preset.id}
                type="button"
                className="iiu-btn"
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
          className="iiu-btn iiu-btn--reset"
          onClick={handleReset}
          aria-label="Restaurar parâmetros iniciais do laboratório"
        >
          Resetar
        </button>
      </div>

      <div className="iiu-regime-row">
        <span className="iiu-regime-label">Mecanismo de reforma monetária no Dia D:</span>
        <div className="iiu-segmented" role="group" aria-label="Escolha do regime de reforma monetária">
          <button
            type="button"
            className="iiu-btn"
            data-active={regime === 'freeze_cruzado'}
            aria-pressed={regime === 'freeze_cruzado'}
            onClick={() => setRegime('freeze_cruzado')}
          >
            Congelamento (Plano Cruzado)
          </button>
          <button
            type="button"
            className="iiu-btn"
            data-active={regime === 'urv_real'}
            aria-pressed={regime === 'urv_real'}
            onClick={() => setRegime('urv_real')}
          >
            Sincronização via URV (Plano Real)
          </button>
        </div>
      </div>

      <div className="iiu-controls-grid">
        <div className="iiu-control">
          <div className="iiu-control-top">
            <label className="iiu-label" htmlFor={`${uid}-inf`}>
              Inflação mensal inicial
            </label>
            <span className="iiu-pill">{formatPt(initialMonthlyInflationPct, 0)}% a.m.</span>
          </div>
          <input
            id={`${uid}-inf`}
            className="iiu-range"
            type="range"
            min={10}
            max={50}
            step={1}
            value={initialMonthlyInflationPct}
            aria-label="Taxa de inflação mensal inicial antes do Dia D"
            onChange={(e) => setInitialMonthlyInflationPct(Number(e.target.value))}
          />
          <div className="iiu-control-hint">
            Quanto maior a inflação prévia, mais acentuada é a queda entre pico e vale salarial.
          </div>
        </div>

        <div className="iiu-control">
          <div className="iiu-control-top">
            <label className="iiu-label" htmlFor={`${uid}-cycle`}>
              Ciclo de reajuste salarial
            </label>
            <span className="iiu-pill">{wageResetCycleMonths} meses</span>
          </div>
          <input
            id={`${uid}-cycle`}
            className="iiu-range"
            type="range"
            min={3}
            max={12}
            step={1}
            value={wageResetCycleMonths}
            aria-label="Intervalo em meses entre datas-base de reajuste salarial"
            onChange={(e) => setWageResetCycleMonths(Math.round(Number(e.target.value)))}
          />
          <div className="iiu-control-hint">
            Periodicidade da indexação (semestral em 1986; quadrimestral/mensal no início de 1994).
          </div>
        </div>

        <div className="iiu-control">
          <div className="iiu-control-top">
            <label className="iiu-label" htmlFor={`${uid}-fiscal`}>
              Credibilidade da âncora fiscal
            </label>
            <span className="iiu-pill">{formatPt(fiscalAnchorCredibility, 0)}/100</span>
          </div>
          <input
            id={`${uid}-fiscal`}
            className="iiu-range"
            type="range"
            min={0}
            max={100}
            step={1}
            value={fiscalAnchorCredibility}
            aria-label="Grau de credibilidade da âncora fiscal de zero a cem"
            onChange={(e) => setFiscalAnchorCredibility(Number(e.target.value))}
          />
          <div className="iiu-control-hint">
            Ajuste prévio (PAI/FSE) e controle de demanda que sustentam a moeda após a conversão.
          </div>
        </div>
      </div>

      <div className="iiu-metrics" aria-live="polite">
        <div className="iiu-metric">
          <div className="iiu-metric-label">Média real pré-Dia D</div>
          <div className="iiu-metric-value">{formatPt(sim.preMeanWage, 1)} pts</div>
          <div className="iiu-metric-sub">
            Pico: 100,0 · Vale: {formatPt(sim.preTroughWage, 1)}
          </div>
        </div>

        <div className="iiu-metric">
          <div className="iiu-metric-label">Dispersão no Dia D</div>
          <div
            className="iiu-metric-value"
            data-tone={sim.dayDSpreadPp <= 2 ? 'ok' : 'warn'}
          >
            {formatPt(sim.dayDSpreadPp, 1)} pts
          </div>
          <div className="iiu-metric-sub">
            {sim.dayDSpreadPp <= 2
              ? 'Categorias alinhadas pela média'
              : 'Conflito distributivo congelado'}
          </div>
        </div>

        <div className="iiu-metric">
          <div className="iiu-metric-label">Inflação no Mês 12</div>
          <div
            className="iiu-metric-value"
            data-tone={
              sim.month12InflationPct <= 2.5
                ? 'ok'
                : sim.month12InflationPct >= 8
                  ? 'warn'
                  : undefined
            }
          >
            {formatPt(sim.month12InflationPct, 1)}% a.m.
          </div>
          <div className="iiu-metric-sub">
            Mês 3: {formatPt(sim.month3InflationPct, 1)}% · Mês 18: {formatPt(sim.month18InflationPct, 1)}%
          </div>
        </div>

        <div className="iiu-metric">
          <div className="iiu-metric-label">Acumulada em 12 meses</div>
          <div
            className="iiu-metric-value"
            data-tone={
              sim.accumulated12mPct <= 35
                ? 'ok'
                : sim.accumulated12mPct >= 120
                  ? 'warn'
                  : undefined
            }
          >
            {formatPt(sim.accumulated12mPct, 0)}%
          </div>
          <div className="iiu-metric-sub">
            {regime === 'freeze_cruzado' ? 'Após choque de congelamento' : 'Após emissão do Real'}
          </div>
        </div>
      </div>

      <div className="iiu-viz-grid">
        {/* Gráfico A: Salários reais em dente-de-serra */}
        <div className="iiu-panel">
          <h4 className="iiu-panel-title">① Salários reais de 3 categorias dessincronizadas</h4>
          <p className="iiu-panel-sub">
            Índice de poder de compra (Pico = 100) antes e depois do Dia D (mês 0).
          </p>
          <div className="iiu-legend">
            {categoryStyles.map((cat) => (
              <span key={cat.name} className="iiu-legend-item">
                <span className="iiu-swatch" style={{ background: cat.color }} />
                {cat.name.split(' (')[0]}
              </span>
            ))}
          </div>
          <svg
            className="iiu-svg"
            viewBox="0 0 380 222"
            role="img"
            aria-label={`Trajetória dos salários reais de 3 categorias dessincronizadas de 12 meses antes até 12 meses após o Dia D. Média real prévia: ${formatPt(sim.preMeanWage, 1)} pontos; dispersão salarial no Dia D: ${formatPt(sim.dayDSpreadPp, 1)} pontos.`}
          >
            {/* Sombra suave da fase pós-Dia D */}
            <rect
              x={dayDX}
              y={aTop}
              width={aRight - dayDX}
              height={aH}
              fill="var(--accent)"
              fillOpacity="0.05"
            />

            {/* Grade horizontal */}
            {[0, 25, 50, 75, 100].map((tick) => {
              const ty = mapWageY(tick);
              return (
                <g key={`wt-${tick}`}>
                  <line x1={aLeft} y1={ty} x2={aRight} y2={ty} stroke="var(--line)" strokeWidth="1" />
                  <text
                    x={aLeft - 6}
                    y={ty + 3.5}
                    textAnchor="end"
                    fontSize="9.3"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}
                  </text>
                </g>
              );
            })}

            {/* Linha horizontal da média real pré-Dia D */}
            <line
              x1={aLeft}
              y1={meanY}
              x2={aRight}
              y2={meanY}
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth="1.2"
              strokeDasharray="4 3"
              strokeOpacity="0.8"
            />

            {/* Linha vertical do Dia D (t = 0) */}
            <line
              x1={dayDX}
              y1={aTop}
              x2={dayDX}
              y2={aBottom}
              stroke="var(--accent)"
              strokeWidth="1.5"
              strokeDasharray="4 2"
            />
            <text
              x={dayDX}
              y={aTop - 7}
              textAnchor="middle"
              fontSize="9.2"
              fontWeight="700"
              fill="var(--accent)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Dia D ({regime === 'urv_real' ? 'Conversão URV' : 'Congelamento'})
            </text>

            {/* Eixos */}
            <line x1={aLeft} y1={aBottom} x2={aRight} y2={aBottom} stroke="var(--border-strong)" strokeWidth="1.3" />
            <line x1={aLeft} y1={aTop} x2={aLeft} y2={aBottom} stroke="var(--border-strong)" strokeWidth="1.3" />

            {/* Ticks do eixo X */}
            {[-12, -6, 0, 6, 12].map((tm) => (
              <text
                key={`tx-${tm}`}
                x={mapTimeA(tm)}
                y={aBottom + 14}
                textAnchor="middle"
                fontSize="9.3"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                {tm > 0 ? `+${tm}m` : `${tm}m`}
              </text>
            ))}

            {/* Séries dente-de-serra das 3 categorias */}
            {wagePaths.map((pathD, idx) => (
              <path
                key={`cat-${idx}`}
                d={pathD}
                fill="none"
                stroke={categoryStyles[idx].color}
                strokeWidth={categoryStyles[idx].width}
                strokeDasharray={categoryStyles[idx].dash}
                strokeLinejoin="round"
              />
            ))}

            {/* Rótulo direto da média real com paintOrder="stroke" */}
            <text
              x={aRight - 4}
              y={clamp(meanY - 5, aTop + 12, aBottom - 6)}
              textAnchor="end"
              fontSize="9.1"
              fontWeight="700"
              fill="var(--chart-4, #9c3a70)"
              paintOrder="stroke"
              stroke="var(--surface)"
              strokeWidth="3.5"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Média real: {formatPt(sim.preMeanWage, 1)}
            </text>

            {/* Rótulo dos eixos */}
            <text
              x={13}
              y={(aTop + aBottom) / 2}
              textAnchor="middle"
              fontSize="9.4"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 13 ${(aTop + aBottom) / 2})`}
            >
              Salário real (Pico = 100)
            </text>
            <text
              x={(aLeft + aRight) / 2}
              y={214}
              textAnchor="middle"
              fontSize="9.2"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              {regime === 'urv_real'
                ? 'URV alinha as 3 categorias pela média no mês 0 (sem congelar distorções)'
                : 'Congelamento fixa picos e vales distintos no mês 0 e alimenta conflito'}
            </text>
          </svg>
        </div>

        {/* Gráfico B: Inflação mensal simulada por 18 meses após o Dia D */}
        <div className="iiu-panel">
          <h4 className="iiu-panel-title">② Inflação mensal simulada após o Dia D (18 meses)</h4>
          <p className="iiu-panel-sub">
            Taxa mensal (% a.m.): resposta à sincronização e à credibilidade da âncora fiscal.
          </p>
          <div className="iiu-legend">
            <span className="iiu-legend-item">
              <span className="iiu-swatch" style={{ background: infStrokeColor }} />
              Inflação mensal (% a.m.)
            </span>
            <span className="iiu-legend-item">
              <span className="iiu-swatch" style={{ background: 'var(--ok)' }} />
              Faixa de estabilidade (≤ 2% a.m.)
            </span>
          </div>
          <svg
            className="iiu-svg"
            viewBox="0 0 380 222"
            role="img"
            aria-label={`Trajetória simulada da inflação mensal por 18 meses: parte de ${formatPt(initialMonthlyInflationPct, 0)} por cento ao mês no Dia D, atinge ${formatPt(sim.month3InflationPct, 1)} por cento no mês 3, ${formatPt(sim.month12InflationPct, 1)} por cento no mês 12 e ${formatPt(sim.month18InflationPct, 1)} por cento no mês 18.`}
          >
            {/* Faixa verde de estabilidade <= 2% a.m. */}
            <rect
              x={bLeft}
              y={mapInfY(2)}
              width={bW}
              height={Math.max(2, bBottom - mapInfY(2))}
              fill="var(--ok)"
              fillOpacity="0.14"
            />

            {/* Grade horizontal */}
            {infTicks.map((tick) => {
              const ty = mapInfY(tick);
              return (
                <g key={`it-${tick}`}>
                  <line x1={bLeft} y1={ty} x2={bRight} y2={ty} stroke="var(--line)" strokeWidth="1" />
                  <text
                    x={bLeft - 6}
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
            <line x1={bLeft} y1={bBottom} x2={bRight} y2={bBottom} stroke="var(--border-strong)" strokeWidth="1.3" />
            <line x1={bLeft} y1={bTop} x2={bLeft} y2={bBottom} stroke="var(--border-strong)" strokeWidth="1.3" />

            {/* Ticks do eixo X */}
            {[0, 3, 6, 9, 12, 15, 18].map((m) => (
              <text
                key={`mx-${m}`}
                x={mapMonthB(m)}
                y={bBottom + 14}
                textAnchor="middle"
                fontSize="9.3"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                M{m}
              </text>
            ))}

            {/* Área e curva da inflação mensal */}
            <path d={infArea} fill={infStrokeColor} fillOpacity="0.13" />
            <path
              d={infPath}
              fill="none"
              stroke={infStrokeColor}
              strokeWidth="2.5"
              strokeLinejoin="round"
            />

            {/* Pontos-chave (M0, M3, M12, M18) */}
            {[0, 3, 12, 18].map((m) => {
              const pt = sim.inflationSeries[m];
              const cx = mapMonthB(m);
              const cy = mapInfY(pt.inflationPct);
              const labelX = m === 18 ? cx - 6 : cx;
              const labelY = clamp(cy - (m === 18 ? 11 : 10), 14, bBottom - 12);
              return (
                <g key={`imp-${m}`}>
                  <circle
                    cx={cx}
                    cy={cy}
                    r={m === 12 || m === 18 ? 4 : 3.2}
                    fill="var(--surface)"
                    stroke={infStrokeColor}
                    strokeWidth="2"
                  />
                  {m !== 0 && (
                    <text
                      x={labelX}
                      y={labelY}
                      textAnchor={m === 18 ? 'end' : 'middle'}
                      fontSize="9.2"
                      fontWeight="700"
                      fill={infStrokeColor}
                      paintOrder="stroke"
                      stroke="var(--surface)"
                      strokeWidth="3.5"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      {formatPt(pt.inflationPct, 1)}%
                    </text>
                  )}
                </g>
              );
            })}

            {/* Rótulo do ponto inicial M0 */}
            <text
              x={mapMonthB(0) + 6}
              y={clamp(mapInfY(initialMonthlyInflationPct) + 12, bTop + 12, bBottom - 10)}
              textAnchor="start"
              fontSize="9.2"
              fontWeight="700"
              fill="var(--ink)"
              paintOrder="stroke"
              stroke="var(--surface)"
              strokeWidth="3.5"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Dia D: {formatPt(initialMonthlyInflationPct, 0)}%
            </text>

            {/* Rótulos dos eixos */}
            <text
              x={13}
              y={(bTop + bBottom) / 2}
              textAnchor="middle"
              fontSize="9.4"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 13 ${(bTop + bBottom) / 2})`}
            >
              Inflação mensal (% a.m.)
            </text>
            <text
              x={(bLeft + bRight) / 2}
              y={214}
              textAnchor="middle"
              fontSize="9.2"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Meses após o Dia D · {regime === 'freeze_cruzado' ? 'Congelamento gera repique pós-escassez' : 'Desinflação depende da âncora fiscal'}
            </text>
          </svg>
        </div>
      </div>

      <div className="iiu-diagnosis" aria-live="polite">
        <div className="iiu-diagnosis-tag">Diagnóstico monetário · {sim.regimeTag}</div>
        <p>{sim.diagnosis}</p>
      </div>
    </div>
  );
}

export const inertialInflationUrvLabWidget: WidgetDefinition<InertialInflationUrvProps> = {
  id: 'inertial-inflation-urv-lab',
  bookSlug: 'brasil-moderno',
  kind: 'interactive_lab',
  title: 'Inflação inercial, dente-de-serra salarial e engenharia da URV',
  propsSchema: inertialInflationUrvPropsSchema,
  defaultProps: INERTIAL_INFLATION_URV_DEFAULT_PROPS,
  Component: InertialInflationUrvLabComponent,
};

export default inertialInflationUrvLabWidget;
