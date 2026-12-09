import { type CSSProperties, type JSX, useMemo } from 'react';
import { z } from 'zod';
import {
  CHART_COLORS,
  CHART_DASH_PATTERNS,
  ControlsGrid,
  KpiCard,
  KpiStrip,
  type LabPresetItem,
  LabShell,
  ParamSlider,
  RegimeBanner,
  type RegimeTone,
  SVG_TOKENS,
  SvgPlotFrame,
  VizPanel,
  clamp,
  formatPt,
  formatSignedPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const MACRO_START_YEAR = 2025;
export const MACRO_HORIZON_YEARS = 10;
export const MACRO_END_YEAR = MACRO_START_YEAR + MACRO_HORIZON_YEARS;

export const CHINA_MACRO_PRESET_IDS = [
  'boom-pos-2008',
  'desalavancagem-lenta',
  'reequilibrio-consumo',
] as const;

export type ChinaMacroPresetId = (typeof CHINA_MACRO_PRESET_IDS)[number];

export const chinaMacroRebalancePropsSchema = z
  .object({
    propertyShare: z.number().finite().min(10).max(35).default(26),
    consumptionBoost: z.number().finite().min(0).max(100).default(30),
    techProductivity: z.number().finite().min(0).max(100).default(65),
    agingDrag: z.number().finite().min(20).max(100).default(60),
  })
  .strict();

export type ChinaMacroRebalanceProps = z.infer<typeof chinaMacroRebalancePropsSchema>;

export const DEFAULT_CHINA_MACRO_REBALANCE_PROPS: ChinaMacroRebalanceProps = {
  propertyShare: 26,
  consumptionBoost: 30,
  techProductivity: 65,
  agingDrag: 60,
};

export interface ChinaMacroPresetDefinition extends LabPresetItem {
  id: ChinaMacroPresetId;
  propertyShare: number;
  consumptionBoost: number;
  techProductivity: number;
  agingDrag: number;
}

export const CHINA_MACRO_PRESETS: readonly ChinaMacroPresetDefinition[] = [
  {
    id: 'boom-pos-2008',
    label: 'Boom pós-2008',
    title:
      'Estímulo centrado em imobiliário e infraestrutura (32% do PIB) com consumo baixo e demografia ainda favorável: crescimento alto no curto prazo, mas disparada de dívida local/LGFV',
    propertyShare: 32,
    consumptionBoost: 15,
    techProductivity: 45,
    agingDrag: 25,
  },
  {
    id: 'desalavancagem-lenta',
    label: 'Desalavancagem lenta',
    title:
      'Redução gradual do imobiliário com forte avanço em EVs, energia limpa e IA, mas reforma pró-consumo modesta: crescimento desacelera e excesso de oferta eleva atrito comercial externo',
    propertyShare: 22,
    consumptionBoost: 25,
    techProductivity: 75,
    agingDrag: 65,
  },
  {
    id: 'reequilibrio-consumo',
    label: 'Reequilíbrio via consumo',
    title:
      'Desalavancagem ordenada do imobiliário combinada com reforma fiscal/previdenciária pró-consumo e ganho tecnológico: absorção interna reduz atrito externo e estabiliza a dívida local',
    propertyShare: 18,
    consumptionBoost: 80,
    techProductivity: 75,
    agingDrag: 65,
  },
] as const;

export interface ChinaMacroYearPoint {
  year: number;
  step: number;
  /** Crescimento real estimado do PIB (% ao ano). */
  gdpGrowthPct: number;
  /** Pressão de dívida local e veículos LGFV (índice 0–100). */
  lgfvDebtPressure: number;
  /** Pressão de excedente externo e atrito comercial (índice 0–100). */
  tradeFrictionIndex: number;
  /** Índice acumulado de PIB real (base 100 em 2025). */
  cumulativeGdpIndex: number;
}

export interface ChinaMacroSimulationSummary {
  initialGrowthPct: number;
  finalGrowthPct: number;
  avgGrowthPct: number;
  minGrowthPct: number;
  minGrowthYear: number;
  initialDebtPressure: number;
  finalDebtPressure: number;
  peakDebtPressure: number;
  peakDebtYear: number;
  initialTradeFriction: number;
  finalTradeFriction: number;
  peakTradeFriction: number;
  peakTradeYear: number;
  cumulativeExpansionPct: number;
  sustainabilityScore: number;
}

export interface ChinaMacroSimulationResult {
  params: ChinaMacroRebalanceProps;
  series: readonly ChinaMacroYearPoint[];
  summary: ChinaMacroSimulationSummary;
  referenceLabel: string;
  referenceParams: ChinaMacroRebalanceProps;
  referenceSeries: readonly ChinaMacroYearPoint[];
  referenceSummary: ChinaMacroSimulationSummary;
}

const REFERENCE_REBALANCE_PARAMS: ChinaMacroRebalanceProps = {
  propertyShare: 18,
  consumptionBoost: 80,
  techProductivity: 75,
  agingDrag: 65,
};

const REFERENCE_SLOW_DELEV_PARAMS: ChinaMacroRebalanceProps = {
  propertyShare: 22,
  consumptionBoost: 25,
  techProductivity: 75,
  agingDrag: 65,
};

function round1(value: number): number {
  return Math.round(value * 10) / 10;
}

function round2(value: number): number {
  return Math.round(value * 100) / 100;
}

/**
 * Modelo estilizado transparente de transição macroeconômica da China (2025–2035),
 * coerente com Rogoff & Yang (2020), Naughton (2018) e Keyu Jin (2023).
 *
 * Projeta anualmente de 2025 a 2035:
 * 1. Crescimento real estimado do PIB (% a.a.);
 * 2. Pressão de dívida local / LGFV (índice 0–100);
 * 3. Pressão de excedente externo / atrito comercial (índice 0–100).
 */
export function simulateChinaMacroTrajectory(
  rawParams: ChinaMacroRebalanceProps,
): { series: ChinaMacroYearPoint[]; summary: ChinaMacroSimulationSummary } {
  const propertyShare = clamp(rawParams.propertyShare, 10, 35);
  const consumptionBoost = clamp(rawParams.consumptionBoost, 0, 100);
  const techProductivity = clamp(rawParams.techProductivity, 0, 100);
  const agingDrag = clamp(rawParams.agingDrag, 20, 100);

  const c = consumptionBoost / 100;
  const tech = techProductivity / 100;
  const aging = agingDrag / 100;
  const propNorm = (propertyShare - 10) / 25;
  const compensationFactor = 0.7 * c + 0.3 * tech;

  const series: ChinaMacroYearPoint[] = [];
  let cumulativeGdp = 100;

  for (let t = 0; t <= MACRO_HORIZON_YEARS; t += 1) {
    const year = MACRO_START_YEAR + t;
    const progress = t / MACRO_HORIZON_YEARS;

    // 3. Pressão de excedente externo / atrito comercial (0–100)
    // Cresce quando a oferta tecnológica avança rápido sem expansão proporcional do consumo interno.
    const excessSupplyRaw =
      74 * tech * (1.08 - 0.78 * c) + 20 * (1 - c) * (1 - propNorm);
    const tradeFriction = clamp(8 + (0.6 + 0.4 * progress) * excessSupplyRaw, 0, 100);

    // 2. Pressão de dívida local / LGFV (0–100)
    // Curva em U no setor imobiliário: sobe se o setor segue inchado (>20%) OU se cai bruscamente
    // sem compensação fiscal/produtiva capaz de substituir a receita municipal de venda de terras.
    const baseDebt = 54;
    const overbuildRisk =
      Math.pow(Math.max(0, (propertyShare - 20) / 15), 1.25) * 40 * (0.3 + 0.7 * progress);
    const landRevenueShock =
      Math.pow(Math.max(0, (20 - propertyShare) / 10), 1.2) *
      42 *
      (1 - 0.72 * compensationFactor) *
      (0.85 + 0.15 * Math.exp(-0.25 * t));
    const fiscalRelief = 32 * compensationFactor * (0.15 + 0.85 * progress);
    const agingFiscalStress = aging * 16 * progress;

    const lgfvDebt = clamp(
      baseDebt + overbuildRisk + landRevenueShock + agingFiscalStress - fiscalRelief,
      0,
      100,
    );

    // 1. Crescimento real estimado do PIB (% ao ano)
    const basePotential = 3.65;
    const shortRunPropImpulse = ((propertyShare - 22) / 13) * 1.65 * Math.exp(-0.26 * t);
    const abruptDeleveragingShock =
      Math.max(0, (22 - propertyShare) / 12) * (1 - 0.5 * c) * 1.45 * Math.exp(-0.42 * t);
    const debtOverhangDrag =
      Math.max(0, (propertyShare - 23) / 12) * 1.85 * (1 - Math.exp(-0.22 * t));
    const consumptionContrib = 2.0 * c * (0.35 + 0.65 * (1 - Math.exp(-0.26 * t)));
    const techContrib = 2.25 * tech * (0.72 + 0.28 * (1 - Math.exp(-0.2 * t)));
    const tradeRetaliationDrag = 0.011 * Math.max(0, tradeFriction - 50);
    const demographicDrag = aging * 2.15 * (0.7 + 0.5 * progress);

    const gdpGrowth = clamp(
      basePotential +
        shortRunPropImpulse -
        abruptDeleveragingShock -
        debtOverhangDrag +
        consumptionContrib +
        techContrib -
        tradeRetaliationDrag -
        demographicDrag,
      -2.0,
      10.0,
    );

    if (t > 0) {
      cumulativeGdp *= 1 + gdpGrowth / 100;
    }

    series.push({
      year,
      step: t,
      gdpGrowthPct: round2(gdpGrowth),
      lgfvDebtPressure: round1(lgfvDebt),
      tradeFrictionIndex: round1(tradeFriction),
      cumulativeGdpIndex: round1(cumulativeGdp),
    });
  }

  let growthSum = 0;
  let minGrowthPct = series[0].gdpGrowthPct;
  let minGrowthYear = series[0].year;
  let peakDebtPressure = series[0].lgfvDebtPressure;
  let peakDebtYear = series[0].year;
  let peakTradeFriction = series[0].tradeFrictionIndex;
  let peakTradeYear = series[0].year;

  for (const pt of series) {
    growthSum += pt.gdpGrowthPct;
    if (pt.gdpGrowthPct < minGrowthPct) {
      minGrowthPct = pt.gdpGrowthPct;
      minGrowthYear = pt.year;
    }
    if (pt.lgfvDebtPressure > peakDebtPressure) {
      peakDebtPressure = pt.lgfvDebtPressure;
      peakDebtYear = pt.year;
    }
    if (pt.tradeFrictionIndex > peakTradeFriction) {
      peakTradeFriction = pt.tradeFrictionIndex;
      peakTradeYear = pt.year;
    }
  }

  const first = series[0];
  const last = series[series.length - 1];
  const avgGrowthPct = round2(growthSum / series.length);

  // Índice composto de sustentabilidade (0–100): premia crescimento durável e baixa tensão de dívida/atrito
  const sustainabilityScore = round1(
    clamp(
      52 +
        last.gdpGrowthPct * 7.5 -
        last.lgfvDebtPressure * 0.42 -
        last.tradeFrictionIndex * 0.34,
      0,
      100,
    ),
  );

  return {
    series,
    summary: {
      initialGrowthPct: first.gdpGrowthPct,
      finalGrowthPct: last.gdpGrowthPct,
      avgGrowthPct,
      minGrowthPct,
      minGrowthYear,
      initialDebtPressure: first.lgfvDebtPressure,
      finalDebtPressure: last.lgfvDebtPressure,
      peakDebtPressure,
      peakDebtYear,
      initialTradeFriction: first.tradeFrictionIndex,
      finalTradeFriction: last.tradeFrictionIndex,
      peakTradeFriction,
      peakTradeYear,
      cumulativeExpansionPct: round1(last.cumulativeGdpIndex - 100),
      sustainabilityScore,
    },
  };
}

export function simulateChinaMacroRebalance(
  params: ChinaMacroRebalanceProps,
): ChinaMacroSimulationResult {
  const normalized: ChinaMacroRebalanceProps = {
    propertyShare: clamp(params.propertyShare, 10, 35),
    consumptionBoost: clamp(params.consumptionBoost, 0, 100),
    techProductivity: clamp(params.techProductivity, 0, 100),
    agingDrag: clamp(params.agingDrag, 20, 100),
  };

  const active = simulateChinaMacroTrajectory(normalized);

  const isNearRebalance =
    normalized.propertyShare <= 21 &&
    normalized.consumptionBoost >= 65 &&
    normalized.techProductivity >= 60;

  const referenceParams = isNearRebalance
    ? REFERENCE_SLOW_DELEV_PARAMS
    : REFERENCE_REBALANCE_PARAMS;
  const referenceLabel = isNearRebalance
    ? 'Desalavancagem lenta'
    : 'Reequilíbrio via consumo';

  const reference = simulateChinaMacroTrajectory(referenceParams);

  return {
    params: normalized,
    series: active.series,
    summary: active.summary,
    referenceLabel,
    referenceParams,
    referenceSeries: reference.series,
    referenceSummary: reference.summary,
  };
}

function getRegimeView(
  sim: ChinaMacroSimulationResult,
): { tone: RegimeTone; tag: string; text: string; meta: string } {
  const { params, summary } = sim;

  if (summary.finalDebtPressure >= 72 && params.propertyShare >= 28) {
    return {
      tone: 'danger',
      tag: 'Sobrecarga imobiliária e dívida LGFV',
      text: `Manter o imobiliário inchado em ${formatPt(params.propertyShare, 0)}% do PIB sustenta a largada (${formatPt(summary.initialGrowthPct, 1)}% em 2025), mas empurra a pressão de dívida local para ${formatPt(summary.finalDebtPressure, 0)}/100 até 2035 e derruba o crescimento final para ${formatPt(summary.finalGrowthPct, 1)}%.`,
      meta: `dívida 2035: ${formatPt(summary.finalDebtPressure, 0)}/100`,
    };
  }

  if (params.propertyShare <= 16 && summary.initialGrowthPct < 2.6 && summary.peakDebtPressure >= 65) {
    return {
      tone: 'danger',
      tag: 'Desalavancagem brusca sem amortecedor',
      text: `Cortar o imobiliário para ${formatPt(params.propertyShare, 0)}% do PIB sem forte compensação de consumo derruba o crescimento imediato para ${formatPt(summary.initialGrowthPct, 1)}% em 2025 e pressiona os balanços LGFV (${formatPt(summary.peakDebtPressure, 0)}/100) pela perda súbita de receita com terras.`,
      meta: `mín. PIB: ${formatPt(summary.minGrowthPct, 1)}% (${summary.minGrowthYear})`,
    };
  }

  if (summary.finalTradeFriction >= 60 && params.consumptionBoost < 45) {
    return {
      tone: 'warn',
      tag: 'Excesso de oferta e atrito comercial externo',
      text: `A ofensiva em produtividade tecnológica (${formatPt(params.techProductivity, 0)}/100) sem expansão proporcional do consumo doméstico (${formatPt(params.consumptionBoost, 0)}/100) força o escoamento industrial via exportações, elevando o atrito externo para ${formatPt(summary.finalTradeFriction, 0)}/100 em 2035.`,
      meta: `atrito 2035: ${formatPt(summary.finalTradeFriction, 0)}/100`,
    };
  }

  if (
    summary.finalDebtPressure <= 48 &&
    summary.finalTradeFriction <= 45 &&
    summary.finalGrowthPct >= 4.0
  ) {
    return {
      tone: 'ok',
      tag: 'Reequilíbrio sustentável via consumo e tecnologia',
      text: `O fortalecimento do consumo das famílias (${formatPt(params.consumptionBoost, 0)}/100) absorve internamente os ganhos das “novas forças produtivas”, alivia a dívida local para ${formatPt(summary.finalDebtPressure, 0)}/100 e sustenta ${formatPt(summary.finalGrowthPct, 1)}% ao ano em 2035 com baixo atrito externo (${formatPt(summary.finalTradeFriction, 0)}/100).`,
      meta: `sustentab.: ${formatPt(summary.sustainabilityScore, 0)}/100`,
    };
  }

  if (summary.finalGrowthPct < 3.0) {
    return {
      tone: 'warn',
      tag: 'Desaceleração estrutural sob freio demográfico',
      text: `O envelhecimento populacional (${formatPt(params.agingDrag, 0)}/100) combinado a reformas limitadas comprime o crescimento estimado para ${formatPt(summary.finalGrowthPct, 1)}% em 2035, exigindo maior ganho de produtividade ou estímulo ao consumo das famílias.`,
      meta: `média 10 anos: ${formatPt(summary.avgGrowthPct, 1)}%`,
    };
  }

  return {
    tone: 'info',
    tag: 'Transição intermediária em tensão',
    text: `O país reduz gradualmente a dependência imobiliária, com média de ${formatPt(summary.avgGrowthPct, 1)}% ao ano entre 2025 e 2035, mas ainda convive com pressão relevante de dívida local (${formatPt(summary.finalDebtPressure, 0)}/100) e atrito comercial externo (${formatPt(summary.finalTradeFriction, 0)}/100).`,
    meta: `PIB 2035: ${formatPt(summary.finalGrowthPct, 1)}%`,
  };
}

function buildPolylinePath(points: readonly { x: number; y: number }[]): string {
  return points
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`)
    .join(' ');
}

function buildDiamondPoints(cx: number, cy: number, r: number): string {
  return `${cx.toFixed(1)},${(cy - r).toFixed(1)} ${(cx + r).toFixed(1)},${cy.toFixed(1)} ${cx.toFixed(1)},${(cy + r).toFixed(1)} ${(cx - r).toFixed(1)},${cy.toFixed(1)}`;
}

const LEGEND_ITEM_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: '6px',
  fontSize: '0.75rem',
  color: 'var(--ink)',
};

function LegendSwatch({
  color,
  dash,
  marker,
}: {
  color: string;
  dash?: string;
  marker: 'circle' | 'square' | 'diamond' | 'none';
}): JSX.Element {
  return (
    <svg width="24" height="12" viewBox="0 0 24 12" aria-hidden="true">
      <line
        x1="1"
        y1="6"
        x2="23"
        y2="6"
        stroke={color}
        strokeWidth="2.2"
        strokeDasharray={dash || undefined}
      />
      {marker === 'circle' && (
        <circle cx="12" cy="6" r="3" fill={color} stroke={SVG_TOKENS.paper} strokeWidth="0.9" />
      )}
      {marker === 'square' && (
        <rect
          x="9.2"
          y="3.2"
          width="5.6"
          height="5.6"
          fill={color}
          stroke={SVG_TOKENS.paper}
          strokeWidth="0.9"
        />
      )}
      {marker === 'diamond' && (
        <polygon
          points={buildDiamondPoints(12, 6, 3.6)}
          fill={color}
          stroke={SVG_TOKENS.paper}
          strokeWidth="0.9"
        />
      )}
    </svg>
  );
}

function ChinaMacroRebalanceLab(props: ChinaMacroRebalanceProps): JSX.Element {
  const initialState = useMemo<ChinaMacroRebalanceProps>(
    () => ({
      propertyShare: clamp(
        props.propertyShare ?? DEFAULT_CHINA_MACRO_REBALANCE_PROPS.propertyShare,
        10,
        35,
      ),
      consumptionBoost: clamp(
        props.consumptionBoost ?? DEFAULT_CHINA_MACRO_REBALANCE_PROPS.consumptionBoost,
        0,
        100,
      ),
      techProductivity: clamp(
        props.techProductivity ?? DEFAULT_CHINA_MACRO_REBALANCE_PROPS.techProductivity,
        0,
        100,
      ),
      agingDrag: clamp(
        props.agingDrag ?? DEFAULT_CHINA_MACRO_REBALANCE_PROPS.agingDrag,
        20,
        100,
      ),
    }),
    [props.propertyShare, props.consumptionBoost, props.techProductivity, props.agingDrag],
  );

  const [state, setState, resetState] = useSyncedProps<ChinaMacroRebalanceProps>(initialState);

  const sim = useMemo(() => simulateChinaMacroRebalance(state), [state]);
  const regime = useMemo(() => getRegimeView(sim), [sim]);

  const activePresetId = useMemo<ChinaMacroPresetId | null>(() => {
    for (const preset of CHINA_MACRO_PRESETS) {
      if (
        preset.propertyShare === state.propertyShare &&
        preset.consumptionBoost === state.consumptionBoost &&
        preset.techProductivity === state.techProductivity &&
        preset.agingDrag === state.agingDrag
      ) {
        return preset.id;
      }
    }
    return null;
  }, [state]);

  const isDefaultState =
    state.propertyShare === initialState.propertyShare &&
    state.consumptionBoost === initialState.consumptionBoost &&
    state.techProductivity === initialState.techProductivity &&
    state.agingDrag === initialState.agingDrag;

  const handleSelectPreset = (presetId: string): void => {
    const found = CHINA_MACRO_PRESETS.find((item) => item.id === presetId);
    if (!found) return;
    setState({
      propertyShare: found.propertyShare,
      consumptionBoost: found.consumptionBoost,
      techProductivity: found.techProductivity,
      agingDrag: found.agingDrag,
    });
  };

  const growthDomain = useMemo<readonly [number, number]>(() => {
    let minVal = 0;
    let maxVal = 6.5;
    for (const pt of sim.series) {
      if (pt.gdpGrowthPct < minVal) minVal = pt.gdpGrowthPct;
      if (pt.gdpGrowthPct > maxVal) maxVal = pt.gdpGrowthPct;
    }
    for (const pt of sim.referenceSeries) {
      if (pt.gdpGrowthPct < minVal) minVal = pt.gdpGrowthPct;
      if (pt.gdpGrowthPct > maxVal) maxVal = pt.gdpGrowthPct;
    }
    const lower = minVal < 0 ? Math.floor(minVal - 0.5) : 0;
    const upper = Math.max(8, Math.ceil((maxVal + 0.6) / 2) * 2);
    return [lower, upper];
  }, [sim]);

  const growthYTicks = useMemo(() => {
    const [lo, hi] = growthDomain;
    const step = hi - lo > 8 ? 2 : 2;
    const ticks: number[] = [];
    for (let v = lo; v <= hi; v += step) {
      ticks.push(v);
    }
    return ticks;
  }, [growthDomain]);

  const growthDiffVsRef = sim.summary.finalGrowthPct - sim.referenceSummary.finalGrowthPct;

  return (
    <LabShell
      ariaLabel="Laboratório interativo de Reequilíbrio Macroeconômico da China (2025–2035)"
      title="Laboratório de Reequilíbrio Macroeconômico da China (2025–2035)"
      subtitle="Teste combinações entre peso do setor imobiliário, reformas pró-consumo, produtividade tecnológica e freio demográfico para observar o trilema entre crescimento do PIB, dívida local (LGFV) e atrito comercial externo."
      presets={CHINA_MACRO_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          <strong>Modelo estilizado de economia política</strong> coerente com Rogoff &amp; Yang
          (2020), Naughton (2018) e Keyu Jin (2023): ilustra <em>trade-offs</em> estruturais de
          10 anos entre desalavancagem imobiliária, absorção pelo consumo interno e excedente
          exportador, não previsões pontuais oficiais.
        </>
      }
    >
      <RegimeBanner tone={regime.tone} tag={regime.tag} meta={regime.meta}>
        {regime.text}
      </RegimeBanner>

      {/* Controles do contrato congelado */}
      <ControlsGrid cols={2}>
        <ParamSlider
          label="Peso do setor imobiliário (% do PIB)"
          value={state.propertyShare}
          min={10}
          max={35}
          step={1}
          formatValue={(v) => `${formatPt(v, 0)}%`}
          showBounds
          hint="Fatia da cadeia imobiliária e construção; ~29% no auge pré-2020."
          onChange={(next) => setState((prev) => ({ ...prev, propertyShare: next }))}
        />
        <ParamSlider
          label="Reforma pró-consumo das famílias"
          value={state.consumptionBoost}
          min={0}
          max={100}
          step={5}
          formatValue={(v) => `${formatPt(v, 0)}/100`}
          showBounds
          hint="Previdência, saúde, reforma do hukou e transferência fiscal às famílias."
          onChange={(next) => setState((prev) => ({ ...prev, consumptionBoost: next }))}
        />
        <ParamSlider
          label="Produtividade tecnológica e verde"
          value={state.techProductivity}
          min={0}
          max={100}
          step={5}
          formatValue={(v) => `${formatPt(v, 0)}/100`}
          showBounds
          hint="Ganho de escala em EVs, baterias, energia solar, trens, automação e IA."
          onChange={(next) => setState((prev) => ({ ...prev, techProductivity: next }))}
        />
        <ParamSlider
          label="Freio demográfico / envelhecimento"
          value={state.agingDrag}
          min={20}
          max={100}
          step={5}
          formatValue={(v) => `${formatPt(v, 0)}/100`}
          showBounds
          hint="Intensidade da queda da população em idade ativa e pressão previdenciária."
          onChange={(next) => setState((prev) => ({ ...prev, agingDrag: next }))}
        />
      </ControlsGrid>

      {/* Indicadores-chave em tempo real */}
      <KpiStrip ariaLabel="Indicadores macroeconômicos projetados para 2025–2035" columns={4}>
        <KpiCard
          label="PIB Real em 2035"
          value={`${formatPt(sim.summary.finalGrowthPct, 1)}%`}
          sublabel={`Média: ${formatPt(sim.summary.avgGrowthPct, 1)}% · ${formatSignedPt(growthDiffVsRef, 1)} pp vs. ref.`}
          tone={
            sim.summary.finalGrowthPct < 2.8
              ? 'danger'
              : sim.summary.finalGrowthPct >= 4.0
                ? 'ok'
                : 'accent'
          }
        />
        <KpiCard
          label="Dívida Local / LGFV"
          value={`${formatPt(sim.summary.finalDebtPressure, 0)}/100`}
          sublabel={`Em 2035 · pico ${formatPt(sim.summary.peakDebtPressure, 0)} (${sim.summary.peakDebtYear})`}
          tone={
            sim.summary.finalDebtPressure >= 70
              ? 'danger'
              : sim.summary.finalDebtPressure >= 55
                ? 'warn'
                : 'ok'
          }
        />
        <KpiCard
          label="Atrito Comercial Ext."
          value={`${formatPt(sim.summary.finalTradeFriction, 0)}/100`}
          sublabel={`Em 2035 · de ${formatPt(sim.summary.initialTradeFriction, 0)} em 2025`}
          tone={
            sim.summary.finalTradeFriction >= 65
              ? 'danger'
              : sim.summary.finalTradeFriction >= 50
                ? 'warn'
                : 'ok'
          }
        />
        <KpiCard
          label="Expansão Acum. (10a)"
          value={`+${formatPt(sim.summary.cumulativeExpansionPct, 1)}%`}
          sublabel={`Sustentab.: ${formatPt(sim.summary.sustainabilityScore, 0)}/100`}
          tone={
            sim.summary.sustainabilityScore >= 55
              ? 'ok'
              : sim.summary.sustainabilityScore < 35
                ? 'warn'
                : 'info'
          }
        />
      </KpiStrip>

      {/* Painel 1: Crescimento Real Estimado do PIB (% ao ano) */}
      <VizPanel
        title="1. Crescimento Real Estimado do PIB (% ao ano, 2025–2035)"
        subtitle={`Cenário atual comparado à referência: ${sim.referenceLabel}`}
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch color={CHART_COLORS[0]} marker="circle" />
              Cenário atual
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch
                color={CHART_COLORS[5]}
                dash={CHART_DASH_PATTERNS[1]}
                marker="square"
              />
              Ref.: {sim.referenceLabel}
            </span>
          </>
        }
        caption="Estímulo imobiliário elevado infla o PIB no curto prazo, mas o acúmulo de dívida e o envelhecimento reduzem o ritmo na segunda metade da década; reformas pró-consumo e ganhos tecnológicos sustentam a trajetória."
      >
        <SvgPlotFrame
          ariaLabel={`Gráfico de crescimento real estimado do PIB de 2025 a 2035. Cenário atual parte de ${formatPt(sim.summary.initialGrowthPct, 1)}% e termina em ${formatPt(sim.summary.finalGrowthPct, 1)}%, contra ${formatPt(sim.referenceSummary.finalGrowthPct, 1)}% na referência ${sim.referenceLabel}.`}
          width={540}
          height={232}
          margin={{ top: 18, right: 56, bottom: 40, left: 52 }}
          xDomain={[MACRO_START_YEAR, MACRO_END_YEAR]}
          yDomain={growthDomain}
          xTicks={[2025, 2027, 2029, 2031, 2033, 2035]}
          yTicks={growthYTicks}
          formatXTick={(v) => String(Math.round(v))}
          formatYTick={(v) => `${formatPt(v, 0)}%`}
          xLabel="Horizonte projetado (anos)"
          yLabel="PIB real (% a.a.)"
          showZeroLines={growthDomain[0] < 0}
        >
          {({ innerWidth, xScale, yScale }) => {
            const activePts = sim.series.map((p) => ({
              x: xScale(p.year),
              y: yScale(p.gdpGrowthPct),
              raw: p,
            }));
            const refPts = sim.referenceSeries.map((p) => ({
              x: xScale(p.year),
              y: yScale(p.gdpGrowthPct),
              raw: p,
            }));

            const y4 = yScale(4);
            const lastActive = activePts[activePts.length - 1];
            const lastRef = refPts[refPts.length - 1];
            const labelsTooClose = Math.abs(lastActive.y - lastRef.y) < 14;
            const activeLabelY = labelsTooClose
              ? lastActive.y <= lastRef.y
                ? lastActive.y - 6
                : lastActive.y + 8
              : lastActive.y + 3.5;
            const refLabelY = labelsTooClose
              ? lastRef.y < lastActive.y
                ? lastRef.y - 6
                : lastRef.y + 8
              : lastRef.y + 3.5;

            return (
              <g>
                {/* Linha de referência editorial 4% */}
                <line
                  x1={0}
                  x2={innerWidth}
                  y1={y4}
                  y2={y4}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth={1}
                  strokeDasharray="3 3"
                  strokeOpacity={0.7}
                />

                {/* Curva de referência (tracejada + quadrados) */}
                <path
                  d={buildPolylinePath(refPts)}
                  fill="none"
                  stroke={CHART_COLORS[5]}
                  strokeWidth={2}
                  strokeDasharray={CHART_DASH_PATTERNS[1]}
                />
                {refPts
                  .filter((_, idx) => idx % 2 === 0)
                  .map((pt) => (
                    <rect
                      key={`ref-gdp-${pt.raw.year}`}
                      x={pt.x - 2.8}
                      y={pt.y - 2.8}
                      width={5.6}
                      height={5.6}
                      fill={CHART_COLORS[5]}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={0.9}
                    />
                  ))}

                {/* Curva do cenário atual (sólida + círculos) */}
                <path
                  d={buildPolylinePath(activePts)}
                  fill="none"
                  stroke={CHART_COLORS[0]}
                  strokeWidth={2.6}
                />
                {activePts
                  .filter((_, idx) => idx % 2 === 0)
                  .map((pt) => (
                    <circle
                      key={`act-gdp-${pt.raw.year}`}
                      cx={pt.x}
                      cy={pt.y}
                      r={3.5}
                      fill={CHART_COLORS[0]}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={1.1}
                    />
                  ))}

                {/* Rótulos diretos em 2035 */}
                <text
                  x={lastActive.x + 6}
                  y={activeLabelY}
                  fill={CHART_COLORS[0]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(lastActive.raw.gdpGrowthPct, 1)}%
                </text>
                <text
                  x={lastRef.x + 6}
                  y={refLabelY}
                  fill={CHART_COLORS[5]}
                  fontSize={10.5}
                  fontWeight={600}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(lastRef.raw.gdpGrowthPct, 1)}%
                </text>
              </g>
            );
          }}
        </SvgPlotFrame>
      </VizPanel>

      {/* Painel 2: Pressão de Dívida Local (LGFV) e Atrito Comercial Externo (0–100) */}
      <VizPanel
        title="2. Tensões Estruturais: Dívida Local (LGFV) e Atrito Comercial Externo (0–100)"
        subtitle="Mesma escala 0–100 para contrastar vulnerabilidade fiscal interna e fricção externa de exportações"
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch color={CHART_COLORS[1]} marker="diamond" />
              Dívida local / LGFV (0–100)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch
                color={CHART_COLORS[3]}
                dash={CHART_DASH_PATTERNS[1]}
                marker="circle"
              />
              Excedente / atrito externo (0–100)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch
                color={SVG_TOKENS.borderStrong}
                dash={CHART_DASH_PATTERNS[2]}
                marker="none"
              />
              Limiar de tensão (65)
            </span>
          </>
        }
        caption="A pressão de dívida LGFV cresce nos dois extremos do imobiliário (bolha persistente ou corte brusco sem reforma fiscal); já o atrito comercial externo dispara quando a oferta industrial tecnológica cresce sem consumo doméstico correspondente."
      >
        <SvgPlotFrame
          ariaLabel={`Gráfico das pressões de dívida local LGFV e atrito comercial externo de 2025 a 2035. Em 2035, dívida local atinge ${formatPt(sim.summary.finalDebtPressure, 0)} e atrito comercial atinge ${formatPt(sim.summary.finalTradeFriction, 0)} em 100.`}
          width={540}
          height={232}
          margin={{ top: 18, right: 56, bottom: 40, left: 52 }}
          xDomain={[MACRO_START_YEAR, MACRO_END_YEAR]}
          yDomain={[0, 100]}
          xTicks={[2025, 2027, 2029, 2031, 2033, 2035]}
          yTicks={[0, 25, 50, 75, 100]}
          formatXTick={(v) => String(Math.round(v))}
          formatYTick={(v) => formatPt(v, 0)}
          xLabel="Horizonte projetado (anos)"
          yLabel="Índice de tensão (0–100)"
          showZeroLines={false}
        >
          {({ innerWidth, xScale, yScale }) => {
            const debtPts = sim.series.map((p) => ({
              x: xScale(p.year),
              y: yScale(p.lgfvDebtPressure),
              raw: p,
            }));
            const tradePts = sim.series.map((p) => ({
              x: xScale(p.year),
              y: yScale(p.tradeFrictionIndex),
              raw: p,
            }));

            const yAlert = yScale(65);
            const lastDebt = debtPts[debtPts.length - 1];
            const lastTrade = tradePts[tradePts.length - 1];
            const closeEnds = Math.abs(lastDebt.y - lastTrade.y) < 14;
            const debtEndY = closeEnds
              ? lastDebt.y <= lastTrade.y
                ? lastDebt.y - 6
                : lastDebt.y + 8
              : lastDebt.y + 3.5;
            const tradeEndY = closeEnds
              ? lastTrade.y < lastDebt.y
                ? lastTrade.y - 6
                : lastTrade.y + 8
              : lastTrade.y + 3.5;

            return (
              <g>
                {/* Limiar de tensão elevada (65/100) */}
                <line
                  x1={0}
                  x2={innerWidth}
                  y1={yAlert}
                  y2={yAlert}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth={1.1}
                  strokeDasharray={CHART_DASH_PATTERNS[2]}
                />
                <text
                  x={innerWidth - 4}
                  y={yAlert - 5}
                  textAnchor="end"
                  fill={SVG_TOKENS.muted}
                  fontSize={10}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  zona de alerta (65)
                </text>

                {/* Atrito comercial externo (tracejada + círculos) */}
                <path
                  d={buildPolylinePath(tradePts)}
                  fill="none"
                  stroke={CHART_COLORS[3]}
                  strokeWidth={2.4}
                  strokeDasharray={CHART_DASH_PATTERNS[1]}
                />
                {tradePts
                  .filter((_, idx) => idx % 2 === 0)
                  .map((pt) => (
                    <circle
                      key={`trade-${pt.raw.year}`}
                      cx={pt.x}
                      cy={pt.y}
                      r={3.2}
                      fill={CHART_COLORS[3]}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={1}
                    />
                  ))}

                {/* Pressão de dívida local / LGFV (sólida + losangos) */}
                <path
                  d={buildPolylinePath(debtPts)}
                  fill="none"
                  stroke={CHART_COLORS[1]}
                  strokeWidth={2.5}
                />
                {debtPts
                  .filter((_, idx) => idx % 2 === 0)
                  .map((pt) => (
                    <polygon
                      key={`debt-${pt.raw.year}`}
                      points={buildDiamondPoints(pt.x, pt.y, 4)}
                      fill={CHART_COLORS[1]}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={1}
                    />
                  ))}

                {/* Rótulos diretos em 2035 */}
                <text
                  x={lastDebt.x + 6}
                  y={debtEndY}
                  fill={CHART_COLORS[1]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(lastDebt.raw.lgfvDebtPressure, 0)}
                </text>
                <text
                  x={lastTrade.x + 6}
                  y={tradeEndY}
                  fill={CHART_COLORS[3]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(lastTrade.raw.tradeFrictionIndex, 0)}
                </text>
              </g>
            );
          }}
        </SvgPlotFrame>
      </VizPanel>
    </LabShell>
  );
}

export const chinaMacroRebalanceWidget: WidgetDefinition<ChinaMacroRebalanceProps> = {
  id: 'china-macro-rebalance',
  bookSlug: 'china-moderna',
  kind: 'interactive_lab',
  title: 'Simulador de Reequilíbrio Macroeconômico da China (2025–2035)',
  propsSchema: chinaMacroRebalancePropsSchema,
  defaultProps: DEFAULT_CHINA_MACRO_REBALANCE_PROPS,
  Component: ChinaMacroRebalanceLab,
};

export default chinaMacroRebalanceWidget;
