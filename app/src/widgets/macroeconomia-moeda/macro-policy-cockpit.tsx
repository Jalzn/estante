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
  VizPanel,
  clamp,
  formatPt,
  formatSignedPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const COCKPIT_HORIZON_QUARTERS = 8;
export const INFLATION_TARGET_PCT = 3.0;
export const NEUTRAL_REAL_RATE_PCT = 4.5;
export const POTENTIAL_GROWTH_PCT = 2.0;
export const BASELINE_NOMINAL_RATE_PCT = NEUTRAL_REAL_RATE_PCT + INFLATION_TARGET_PCT; // 7,5% a.a.
export const INITIAL_DEBT_GDP_PCT = 75.0;
export const INITIAL_EXCHANGE_INDEX = 100.0;

/** Resultado primário inicial (% do PIB) que estabiliza b0 = 75% com r* = 4,5% e g* = 2,0%. */
export const STABILIZING_BASELINE_PRIMARY_PCT =
  ((NEUTRAL_REAL_RATE_PCT - POTENTIAL_GROWTH_PCT) / (100 + POTENTIAL_GROWTH_PCT)) *
  INITIAL_DEBT_GDP_PCT;

export const MACRO_SHOCK_TYPES = ['demand', 'supply'] as const;
export type MacroShockType = (typeof MACRO_SHOCK_TYPES)[number];

export const MACRO_POLICY_COCKPIT_PRESET_IDS = [
  'choque-demanda-contido',
  'choque-oferta-2022',
  'expansao-sem-ancora',
] as const;

export type MacroPolicyCockpitPresetId = (typeof MACRO_POLICY_COCKPIT_PRESET_IDS)[number];

export const macroPolicyCockpitPropsSchema = z
  .object({
    shockType: z.enum(MACRO_SHOCK_TYPES).default('supply'),
    policyRateStep: z.number().finite().min(-3).max(5).default(1.5),
    fiscalImpulse: z.number().finite().min(-3).max(4).default(0.0),
    credibility: z.number().finite().min(20).max(100).default(75),
  })
  .strict();

export type MacroPolicyCockpitProps = z.infer<typeof macroPolicyCockpitPropsSchema>;

export const DEFAULT_MACRO_POLICY_COCKPIT_PROPS: MacroPolicyCockpitProps = {
  shockType: 'supply',
  policyRateStep: 1.5,
  fiscalImpulse: 0.0,
  credibility: 75,
};

export interface MacroPolicyCockpitPreset extends LabPresetItem {
  id: MacroPolicyCockpitPresetId;
  params: MacroPolicyCockpitProps;
}

export const MACRO_POLICY_COCKPIT_PRESETS: readonly MacroPolicyCockpitPreset[] = [
  {
    id: 'choque-demanda-contido',
    label: 'Choque de demanda contido',
    title:
      'Aquecimento de demanda contido por alta de +2,0 p.p. nos juros, consolidação fiscal de −0,5% do PIB e alta credibilidade (85): inflação volta à meta de 3,0% com pouso suave e dívida/PIB em queda',
    params: {
      shockType: 'demand',
      policyRateStep: 2.0,
      fiscalImpulse: -0.5,
      credibility: 85,
    },
  },
  {
    id: 'choque-oferta-2022',
    label: 'Choque de oferta (2022)',
    title:
      'Choque de custos/energia com resposta monetária firme (+2,5 p.p.) e leve impulso fiscal (+0,5%): inflação retorna perto da meta até T8 ao custo de hiato negativo em T4 e dívida/PIB maior',
    params: {
      shockType: 'supply',
      policyRateStep: 2.5,
      fiscalImpulse: 0.5,
      credibility: 75,
    },
  },
  {
    id: 'expansao-sem-ancora',
    label: 'Expansão sem âncora',
    title:
      'Choque de oferta respondido com corte de juros (−1,0 p.p.), forte expansão fiscal (+3,0% do PIB) e baixa credibilidade (30): inflação desancora, câmbio deprecia fortemente e dívida/PIB dispara',
    params: {
      shockType: 'supply',
      policyRateStep: -1.0,
      fiscalImpulse: 3.0,
      credibility: 30,
    },
  },
] as const;

export interface ShockOptionMeta {
  id: MacroShockType;
  buttonLabel: string;
  shortLabel: string;
  mechanismNote: string;
}

export const SHOCK_OPTIONS: readonly ShockOptionMeta[] = [
  {
    id: 'demand',
    buttonLabel: 'Choque de demanda (aquecimento)',
    shortLabel: 'Demanda',
    mechanismNote: 'Empurra produto (ỹ) e inflação (π) na mesma direção — sem dilema estagflacionário severo.',
  },
  {
    id: 'supply',
    buttonLabel: 'Choque de oferta (custos / energia)',
    shortLabel: 'Oferta',
    mechanismNote: 'Eleva inflação (π) enquanto derruba o produto (ỹ) — gera dilema direto entre atividade e preços.',
  },
] as const;

export interface CockpitQuarterPoint {
  quarter: number;
  /** Inflação anualizada (% a.a.). */
  inflationPct: number;
  /** Inflação esperada anualizada (% a.a.). */
  expectedInflationPct: number;
  /** Hiato do PIB (% do PIB potencial). */
  outputGapPct: number;
  /** Dívida pública bruta (% do PIB). */
  debtGdpPct: number;
  /** Índice da taxa de câmbio nominal (T0 = 100; acima de 100 = depreciação da moeda local). */
  exchangeIndex: number;
  /** Variação acumulada do câmbio frente a T0 (%). */
  exchangeChangePct: number;
  /** Taxa básica nominal de juros (% a.a.). */
  nominalRatePct: number;
  /** Taxa de juros real ex-ante (% a.a.). */
  realRatePct: number;
  /** Prêmio de risco soberano / fiscal endógeno (p.p.). */
  riskPremiumPp: number;
}

export interface CockpitSimulationResult {
  params: MacroPolicyCockpitProps;
  shockMeta: ShockOptionMeta;
  series: readonly CockpitQuarterPoint[];
  t0: CockpitQuarterPoint;
  t1: CockpitQuarterPoint;
  t4: CockpitQuarterPoint;
  t8: CockpitQuarterPoint;
  /** Pico de inflação ao longo de T1–T8 (% a.a.). */
  peakInflationPct: number;
  /** Extremo do hiato do produto (maior módulo entre T1 e T8, em % do PIB). */
  extremeOutputGapPct: number;
  /** Variação acumulada da dívida/PIB entre T0 e T8 (p.p. do PIB). */
  debtChangePp: number;
  /** Indicador de desancoragem inflacionária severa (π₈ >= 5,5%). */
  unanchoredInflation: boolean;
}

function round2(val: number): number {
  return Math.round(val * 100) / 100;
}

const POLICY_CYCLE_WEIGHTS = [0, 1.0, 1.0, 1.0, 0.92, 0.78, 0.64, 0.52, 0.42] as const;

/**
 * Simula o painel macroeconômico integrado em 8 trimestres (T0–T8), acoplando:
 * 1) Curva IS com defasagem de juros reais e prêmio de risco soberano;
 * 2) Curva de Phillips com expectativas sensíveis à credibilidade, hiato, choque de oferta e repasse cambial;
 * 3) Paridade de juros / câmbio nominal (base 100);
 * 4) Equação trimestral da dívida/PIB (r − g e resultado primário).
 */
export function simulateMacroPolicyCockpit(
  rawParams: MacroPolicyCockpitProps,
): CockpitSimulationResult {
  const shockType: MacroShockType = MACRO_SHOCK_TYPES.includes(rawParams.shockType)
    ? rawParams.shockType
    : 'supply';
  const policyRateStep = clamp(rawParams.policyRateStep, -3, 5);
  const fiscalImpulse = clamp(rawParams.fiscalImpulse, -3, 4);
  const credibility = clamp(rawParams.credibility, 20, 100);

  const params: MacroPolicyCockpitProps = {
    shockType,
    policyRateStep,
    fiscalImpulse,
    credibility,
  };

  const shockMeta = SHOCK_OPTIONS.find((item) => item.id === shockType) ?? SHOCK_OPTIONS[1];
  const c = credibility / 100;
  const di = policyRateStep;
  const f = fiscalImpulse;

  let pi = INFLATION_TARGET_PCT;
  let piExp = INFLATION_TARGET_PCT;
  let yGap = 0;
  let debt = INITIAL_DEBT_GDP_PCT;
  let exchange = INITIAL_EXCHANGE_INDEX;
  let prevPrivateRealGap = 0;

  const series: CockpitQuarterPoint[] = [
    {
      quarter: 0,
      inflationPct: INFLATION_TARGET_PCT,
      expectedInflationPct: INFLATION_TARGET_PCT,
      outputGapPct: 0,
      debtGdpPct: INITIAL_DEBT_GDP_PCT,
      exchangeIndex: INITIAL_EXCHANGE_INDEX,
      exchangeChangePct: 0,
      nominalRatePct: BASELINE_NOMINAL_RATE_PCT,
      realRatePct: NEUTRAL_REAL_RATE_PCT,
      riskPremiumPp: 0,
    },
  ];

  for (let t = 1; t <= COCKPIT_HORIZON_QUARTERS; t += 1) {
    const demandShock = shockType === 'demand' ? 2.6 * Math.pow(0.68, t - 1) : -1.3 * Math.pow(0.72, t - 1);
    const supplyShock = shockType === 'supply' ? 3.1 * Math.pow(0.72, t - 1) : 0;

    // Prêmio de risco soberano: sobe com impulso fiscal positivo, dívida crescente, baixa credibilidade e desancoragem
    const riskPremium = clamp(
      0.55 * f * (1.45 - c) +
        0.08 * (debt - INITIAL_DEBT_GDP_PCT) +
        0.36 * (1 - c) * Math.max(0, pi - INFLATION_TARGET_PCT) +
        0.35 * (1 - c) * Math.max(0, -di),
      -0.8,
      8.0,
    );

    // Taxa básica nominal e taxa real ex-ante
    const weight = POLICY_CYCLE_WEIGHTS[t];
    const nominalRate = Math.max(0, BASELINE_NOMINAL_RATE_PCT + di * weight);
    const realRate = nominalRate - piExp;
    const realRateGap = realRate - NEUTRAL_REAL_RATE_PCT;

    // Juro real efetivo para crédito/investimento incorpora prêmio de risco soberano (crowding out sob estresse)
    const privateRealGap = Math.max(-2.2, realRateGap) + 0.85 * riskPremium;
    const effectiveRealGap = 0.45 * privateRealGap + 0.55 * prevPrivateRealGap;

    // Câmbio nominal E (base 100; > 100 = depreciação da moeda local)
    const fxPressure =
      -2.0 * clamp(realRateGap, -4.5, 5.0) +
      3.4 * riskPremium +
      1.9 * (1.15 - c) * Math.max(-2.0, pi - INFLATION_TARGET_PCT);
    const exchangeTarget = INITIAL_EXCHANGE_INDEX * Math.exp(clamp(fxPressure, -22, 38) / 100);
    const nextExchange = clamp(0.45 * exchange + 0.55 * exchangeTarget, 78, 150);
    const quarterFxChangePct = (100 * (nextExchange - exchange)) / exchange;

    // Curva IS: hiato do produto (% do PIB potencial)
    const fiscalMultiplier = 0.46 * Math.max(0.3, 1 - 0.14 * Math.max(0, riskPremium));
    const nextYGap = clamp(
      0.5 * yGap +
        demandShock +
        fiscalMultiplier * f * Math.pow(0.82, t - 1) -
        0.38 * effectiveRealGap,
      -8.0,
      8.0,
    );

    // Expectativas e Curva de Phillips
    const unanchorDrift = (1 - c) * (0.45 * Math.max(0, f) + 0.35 * Math.max(0, -di));
    const effectiveExp = c * INFLATION_TARGET_PCT + (1 - c) * pi + unanchorDrift;
    const nextPi = clamp(
      0.34 * pi + 0.66 * effectiveExp + 0.34 * nextYGap + supplyShock + 0.12 * quarterFxChangePct,
      -1.0,
      18.0,
    );
    const nextPiExp = clamp(
      c * INFLATION_TARGET_PCT + (1 - c) * nextPi + 0.7 * unanchorDrift,
      0.0,
      18.0,
    );

    // Equação trimestral da dívida pública/PIB (consistente com r - g do cap11)
    const debtRealRate = Math.max(
      NEUTRAL_REAL_RATE_PCT - 1.0,
      NEUTRAL_REAL_RATE_PCT +
        0.38 * Math.max(-1.5, di * weight) +
        1.1 * Math.max(0, riskPremium) +
        0.35 * Math.min(0, riskPremium),
    );
    const realGrowthRate =
      POTENTIAL_GROWTH_PCT + 0.55 * nextYGap - 0.25 * Math.max(0, riskPremium - 1.0);
    const primaryBalancePct =
      STABILIZING_BASELINE_PRIMARY_PCT - f * Math.pow(0.92, t - 1) + 0.22 * nextYGap;
    const nextDebt = Math.max(
      20,
      ((1 + debtRealRate / 400) / (1 + realGrowthRate / 400)) * debt - primaryBalancePct / 4,
    );

    pi = nextPi;
    piExp = nextPiExp;
    yGap = nextYGap;
    debt = nextDebt;
    exchange = nextExchange;
    prevPrivateRealGap = privateRealGap;

    series.push({
      quarter: t,
      inflationPct: round2(pi),
      expectedInflationPct: round2(piExp),
      outputGapPct: round2(yGap),
      debtGdpPct: round2(debt),
      exchangeIndex: round2(exchange),
      exchangeChangePct: round2(exchange - INITIAL_EXCHANGE_INDEX),
      nominalRatePct: round2(nominalRate),
      realRatePct: round2(realRate),
      riskPremiumPp: round2(riskPremium),
    });
  }

  let peakInflationPct = series[1].inflationPct;
  let extremeOutputGapPct = series[1].outputGapPct;
  for (let i = 1; i < series.length; i += 1) {
    if (series[i].inflationPct > peakInflationPct) {
      peakInflationPct = series[i].inflationPct;
    }
    if (Math.abs(series[i].outputGapPct) > Math.abs(extremeOutputGapPct)) {
      extremeOutputGapPct = series[i].outputGapPct;
    }
  }

  const t0 = series[0];
  const t1 = series[1];
  const t4 = series[4];
  const t8 = series[series.length - 1];
  const debtChangePp = round2(t8.debtGdpPct - t0.debtGdpPct);
  const unanchoredInflation = t8.inflationPct >= 5.5;

  return {
    params,
    shockMeta,
    series,
    t0,
    t1,
    t4,
    t8,
    peakInflationPct: round2(peakInflationPct),
    extremeOutputGapPct: round2(extremeOutputGapPct),
    debtChangePp,
    unanchoredInflation,
  };
}

function getCockpitBanner(
  sim: CockpitSimulationResult,
): { tone: RegimeTone; tag: string; text: string; meta: string } {
  const { params, t4, t8, debtChangePp, unanchoredInflation } = sim;

  if (unanchoredInflation || (t8.exchangeChangePct >= 15 && debtChangePp >= 8)) {
    return {
      tone: 'danger',
      tag: 'Desancoragem · Inflação, Câmbio e Dívida sob Estresse',
      text: `Com credibilidade em ${formatPt(params.credibility, 0)}/100 e postura frouxa (juros ${formatSignedPt(params.policyRateStep, 2)} p.p., fiscal ${formatSignedPt(params.fiscalImpulse, 2)}%), as expectativas se soltam da meta de 3,0%: a inflação encerra T8 em ${formatPt(t8.inflationPct, 1)}%, o câmbio deprecia ${formatSignedPt(t8.exchangeChangePct, 1)}% e a dívida/PIB salta para ${formatPt(t8.debtGdpPct, 1)}%.`,
      meta: `π₈: ${formatPt(t8.inflationPct, 1)}% · Δb: ${formatSignedPt(debtChangePp, 1)} p.p.`,
    };
  }

  if (params.shockType === 'demand') {
    const converged = Math.abs(t8.inflationPct - INFLATION_TARGET_PCT) <= 0.65 && Math.abs(t8.outputGapPct) <= 1.0;
    if (converged) {
      return {
        tone: 'ok',
        tag: 'Choque de Demanda Contido · Pouso Suave na Meta',
        text: `Como demanda aquecida puxa produto e inflação juntos, a alta de juros (${formatSignedPt(params.policyRateStep, 2)} p.p.) combinada à disciplina fiscal (${formatSignedPt(params.fiscalImpulse, 2)}%) traz a inflação para ${formatPt(t8.inflationPct, 1)}% em T8 sem recessão severa (hiato de ${formatSignedPt(t4.outputGapPct, 1)}% em T4) e mantém a dívida em ${formatPt(t8.debtGdpPct, 1)}% do PIB.`,
        meta: `π₈: ${formatPt(t8.inflationPct, 1)}% · b₈: ${formatPt(t8.debtGdpPct, 1)}%`,
      };
    }

    return {
      tone: t8.inflationPct > 4.2 ? 'warn' : 'info',
      tag:
        t8.inflationPct > 4.2
          ? 'Aquecimento Persistente · Política Acomodada'
          : 'Desaceleração por Aperto · Demanda em Esfriamento',
      text:
        t8.inflationPct > 4.2
          ? `A resposta monetária/fiscal não conteve totalmente o aquecimento: a inflação segue acima da meta (${formatPt(t8.inflationPct, 1)}% em T8) com câmbio em ${formatSignedPt(t8.exchangeChangePct, 1)}% e dívida/PIB em ${formatPt(t8.debtGdpPct, 1)}%.`
          : `O choque de demanda é revertido com força pela política econômica, conduzindo a inflação para ${formatPt(t8.inflationPct, 1)}% e o hiato para ${formatSignedPt(t4.outputGapPct, 1)}% em T4.`,
      meta: `π₈: ${formatPt(t8.inflationPct, 1)}% · ỹ₄: ${formatSignedPt(t4.outputGapPct, 1)}%`,
    };
  }

  // Supply shock without severe unanchoring
  const nearTarget = Math.abs(t8.inflationPct - INFLATION_TARGET_PCT) <= 0.7;
  if (nearTarget) {
    return {
      tone: 'accent',
      tag: 'Choque de Oferta · Dilema Administrado',
      text: `O choque de oferta pressiona preços e atividade em direções opostas. O aperto de juros (${formatSignedPt(params.policyRateStep, 2)} p.p.) com credibilidade de ${formatPt(params.credibility, 0)}/100 devolve a inflação a ${formatPt(t8.inflationPct, 1)}% em T8, mas aprofunda o vale do hiato em T4 (${formatSignedPt(t4.outputGapPct, 1)}%) e eleva a dívida para ${formatPt(t8.debtGdpPct, 1)}% do PIB.`,
      meta: `π₈: ${formatPt(t8.inflationPct, 1)}% · ỹ₄: ${formatSignedPt(t4.outputGapPct, 1)}%`,
    };
  }

  return {
    tone: 'warn',
    tag: 'Choque de Oferta · Inércia Inflacionária',
    text: `Sob choque de custos, a resposta atual deixa a inflação em ${formatPt(t8.inflationPct, 1)}% em T8 (acima da meta de 3,0%), com câmbio em ${formatSignedPt(t8.exchangeChangePct, 1)}% e dívida/PIB em ${formatPt(t8.debtGdpPct, 1)}%. Aumente os juros ou a credibilidade para testar o custo de reancoragem.`,
    meta: `π₈: ${formatPt(t8.inflationPct, 1)}% · ΔE₈: ${formatSignedPt(t8.exchangeChangePct, 1)}%`,
  };
}

function buildPath(pts: readonly { x: number; y: number }[]): string {
  return pts
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`)
    .join(' ');
}

function buildDiamond(cx: number, cy: number, r: number): string {
  return `${cx.toFixed(1)},${(cy - r).toFixed(1)} ${(cx + r).toFixed(1)},${cy.toFixed(1)} ${cx.toFixed(1)},${(cy + r).toFixed(1)} ${(cx - r).toFixed(1)},${cy.toFixed(1)}`;
}

function buildTriangle(cx: number, cy: number, r: number): string {
  return `${cx.toFixed(1)},${(cy - r).toFixed(1)} ${(cx + r).toFixed(1)},${(cy + r * 0.8).toFixed(1)} ${(cx - r).toFixed(1)},${(cy + r * 0.8).toFixed(1)}`;
}

const SHOCK_GROUP_STYLE: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  gap: '8px',
  paddingBottom: '12px',
  borderBottom: '1px solid var(--line)',
};

const SHOCK_LABEL_STYLE: CSSProperties = {
  fontSize: '0.84rem',
  fontWeight: 600,
  color: 'var(--ink)',
};

const SHOCK_BTNS_STYLE: CSSProperties = {
  display: 'grid',
  gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
  gap: '8px',
};

const LEGEND_ITEM_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: '6px',
  fontSize: '0.75rem',
  color: 'var(--ink)',
};

const FULL_ROW_SLIDER_STYLE: CSSProperties = {
  gridColumn: '1 / -1',
};

function MacroPolicyCockpit(props: MacroPolicyCockpitProps): JSX.Element {
  const initialState = useMemo<MacroPolicyCockpitProps>(
    () => ({
      shockType: MACRO_SHOCK_TYPES.includes(props.shockType)
        ? props.shockType
        : DEFAULT_MACRO_POLICY_COCKPIT_PROPS.shockType,
      policyRateStep: clamp(
        props.policyRateStep ?? DEFAULT_MACRO_POLICY_COCKPIT_PROPS.policyRateStep,
        -3,
        5,
      ),
      fiscalImpulse: clamp(
        props.fiscalImpulse ?? DEFAULT_MACRO_POLICY_COCKPIT_PROPS.fiscalImpulse,
        -3,
        4,
      ),
      credibility: clamp(
        props.credibility ?? DEFAULT_MACRO_POLICY_COCKPIT_PROPS.credibility,
        20,
        100,
      ),
    }),
    [props.shockType, props.policyRateStep, props.fiscalImpulse, props.credibility],
  );

  const [state, setState, resetState] =
    useSyncedProps<MacroPolicyCockpitProps>(initialState);

  const sim = useMemo(() => simulateMacroPolicyCockpit(state), [state]);
  const banner = useMemo(() => getCockpitBanner(sim), [sim]);

  const activePresetId = useMemo<MacroPolicyCockpitPresetId | null>(() => {
    for (const preset of MACRO_POLICY_COCKPIT_PRESETS) {
      const p = preset.params;
      if (
        p.shockType === state.shockType &&
        p.policyRateStep === state.policyRateStep &&
        p.fiscalImpulse === state.fiscalImpulse &&
        p.credibility === state.credibility
      ) {
        return preset.id;
      }
    }
    return null;
  }, [state]);

  const isDefaultState =
    state.shockType === initialState.shockType &&
    state.policyRateStep === initialState.policyRateStep &&
    state.fiscalImpulse === initialState.fiscalImpulse &&
    state.credibility === initialState.credibility;

  const handleSelectPreset = (presetId: string): void => {
    const found = MACRO_POLICY_COCKPIT_PRESETS.find((item) => item.id === presetId);
    if (!found) return;
    setState({ ...found.params });
  };

  // Escalas limpas e adaptativas para os 2 painéis SVG
  const bounds = useMemo(() => {
    const piVals = sim.series.map((p) => p.inflationPct);
    const minPi = Math.min(0, Math.floor(Math.min(...piVals) / 2) * 2);
    const maxPi = Math.max(8, Math.ceil((Math.max(...piVals) + 0.8) / 2) * 2);

    const yVals = sim.series.map((p) => p.outputGapPct);
    const maxAbsY = Math.max(3, Math.ceil(Math.max(...yVals.map((v) => Math.abs(v))) + 0.5));

    const debtVals = sim.series.map((p) => p.debtGdpPct);
    const minDebt = Math.min(70, Math.floor((Math.min(...debtVals) - 2) / 5) * 5);
    const maxDebt = Math.max(85, Math.ceil((Math.max(...debtVals) + 2) / 5) * 5);

    const fxVals = sim.series.map((p) => p.exchangeIndex);
    const minFx = Math.min(90, Math.floor((Math.min(...fxVals) - 2) / 5) * 5);
    const maxFx = Math.max(110, Math.ceil((Math.max(...fxVals) + 3) / 5) * 5);

    return {
      piDomain: [minPi, maxPi] as [number, number],
      yDomain: [-maxAbsY, maxAbsY] as [number, number],
      debtDomain: [minDebt, maxDebt] as [number, number],
      fxDomain: [minFx, maxFx] as [number, number],
    };
  }, [sim]);

  const piTone =
    sim.t8.inflationPct >= 5.5
      ? 'danger'
      : Math.abs(sim.t8.inflationPct - INFLATION_TARGET_PCT) <= 0.65
        ? 'ok'
        : 'warn';

  const gapTone =
    sim.t4.outputGapPct <= -2.2
      ? 'warn'
      : Math.abs(sim.t4.outputGapPct) <= 1.2
        ? 'ok'
        : 'accent';

  const debtTone =
    sim.debtChangePp >= 8 ? 'danger' : sim.debtChangePp > 2 ? 'warn' : 'ok';

  const fxTone =
    sim.t8.exchangeChangePct >= 15
      ? 'danger'
      : Math.abs(sim.t8.exchangeChangePct) >= 5
        ? 'warn'
        : 'ok';

  return (
    <LabShell
      ariaLabel="Painel integrado de política macroeconômica para choques de demanda e oferta"
      title="Painel Integrado de Política Macroeconômica (T0–T8)"
      subtitle="Combine tipo de choque, juros básicos, impulso fiscal e credibilidade institucional para acompanhar simultaneamente inflação, hiato do PIB, dívida/PIB e câmbio em 8 trimestres."
      presets={MACRO_POLICY_COCKPIT_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          <strong>Modelo integrado estilizado (4 blocos conectados):</strong> equilíbrio inicial em{' '}
          <code>π₀ = 3,0%</code> (meta <code>π*</code>), <code>ỹ₀ = 0,0%</code>,{' '}
          <code>b₀ = 75%</code> do PIB e <code>E₀ = 100</code> (alta de <code>E</code> = depreciação
          da moeda local). A política monetária atua sobre demanda e câmbio com defasagem; a
          credibilidade ancora expectativas na meta; o impulso fiscal altera demanda, resultado
          primário e prêmio de risco soberano na equação <code>r − g</code> da dívida pública.
        </>
      }
    >
      <RegimeBanner tone={banner.tone} tag={banner.tag} meta={banner.meta}>
        {banner.text}
      </RegimeBanner>

      {/* Seletor do tipo de choque macroeconômico (>= 44px, aria-pressed) */}
      <div style={SHOCK_GROUP_STYLE} role="group" aria-label="Tipo de choque macroeconômico">
        <span style={SHOCK_LABEL_STYLE}>Tipo de choque macroeconômico</span>
        <div style={SHOCK_BTNS_STYLE}>
          {SHOCK_OPTIONS.map((opt) => {
            const active = state.shockType === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                className="wlab-preset-btn"
                aria-pressed={active}
                style={{ minHeight: '44px', padding: '8px 12px' }}
                onClick={() => setState((prev) => ({ ...prev, shockType: opt.id }))}
              >
                {opt.buttonLabel}
              </button>
            );
          })}
        </div>
      </div>

      {/* 3 sliders com rótulos exatos alinhados ao cap15.yaml */}
      <ControlsGrid cols={2}>
        <ParamSlider
          label="Ajuste da taxa básica de juros (p.p.)"
          value={state.policyRateStep}
          min={-3}
          max={5}
          step={0.25}
          formatValue={(v) => `${formatSignedPt(v, 2)} p.p.`}
          showBounds
          hint="Variação da taxa básica frente ao neutro inicial (7,5% a.a.); valores positivos apertam crédito e câmbio."
          onChange={(next) => setState((prev) => ({ ...prev, policyRateStep: next }))}
        />
        <ParamSlider
          label="Impulso fiscal primário (% do PIB)"
          value={state.fiscalImpulse}
          min={-3}
          max={4}
          step={0.25}
          formatValue={(v) => `${formatSignedPt(v, 2)}%`}
          showBounds
          hint="Positivo = expansão fiscal (déficit adicional); negativo = consolidação fiscal (superávit adicional)."
          onChange={(next) => setState((prev) => ({ ...prev, fiscalImpulse: next }))}
        />
        <div style={FULL_ROW_SLIDER_STYLE}>
          <ParamSlider
            label="Credibilidade das metas e da âncora fiscal"
            value={state.credibility}
            min={20}
            max={100}
            step={5}
            formatValue={(v) => `${formatPt(v, 0)}/100`}
            showBounds
            hint="Peso da meta (3,0%) na formação de expectativas e confiança na solvência fiscal; credibilidade baixa amplifica inércia e risco."
            onChange={(next) => setState((prev) => ({ ...prev, credibility: next }))}
          />
        </div>
      </ControlsGrid>

      {/* KPI Strip responsivo (4 colunas Desktop, 2×2 Mobile 390px) */}
      <KpiStrip ariaLabel="Indicadores integrados do painel macroeconômico">
        <KpiCard
          label="Inflação em T8 (π₈)"
          value={`${formatPt(sim.t8.inflationPct, 2)}%`}
          sublabel={`Meta: 3,0% · Pico: ${formatPt(sim.peakInflationPct, 1)}%`}
          tone={piTone}
        />
        <KpiCard
          label="Hiato em T4 (ỹ₄)"
          value={`${formatSignedPt(sim.t4.outputGapPct, 2)}%`}
          sublabel={`Extremo ciclo: ${formatSignedPt(sim.extremeOutputGapPct, 1)}%`}
          tone={gapTone}
        />
        <KpiCard
          label="Dívida/PIB em T8 (b₈)"
          value={`${formatPt(sim.t8.debtGdpPct, 1)}%`}
          sublabel={`Δ vs. 75%: ${formatSignedPt(sim.debtChangePp, 1)} p.p.`}
          tone={debtTone}
        />
        <KpiCard
          label="Câmbio em T8 (ΔE₈)"
          value={`${formatSignedPt(sim.t8.exchangeChangePct, 1)}%`}
          sublabel={`Índice E₈ = ${formatPt(sim.t8.exchangeIndex, 1)}`}
          tone={fxTone}
        />
      </KpiStrip>

      {/* Painel 1: Inflação (vs. meta 3%) e Hiato do PIB em 8 trimestres */}
      <VizPanel
        title="1. Inflação (πₜ vs. Meta 3,0%) e Hiato do PIB (ỹₜ)"
        subtitle={`Choque de ${sim.shockMeta.shortLabel.toLowerCase()} · Eixo horizontal sincronizado de T0 a T8`}
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true">
                <line x1="1" y1="6" x2="19" y2="6" stroke={CHART_COLORS[1]} strokeWidth="2.3" />
                <circle cx="10" cy="6" r="2.8" fill={CHART_COLORS[1]} />
              </svg>
              Inflação πₜ (% a.a.)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true">
                <line
                  x1="1"
                  y1="6"
                  x2="19"
                  y2="6"
                  stroke={CHART_COLORS[2]}
                  strokeWidth="1.8"
                  strokeDasharray={CHART_DASH_PATTERNS[1]}
                />
              </svg>
              Meta π* (3,0%)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true">
                <line x1="1" y1="6" x2="19" y2="6" stroke={CHART_COLORS[0]} strokeWidth="2.3" />
                <rect x="7.4" y="3.4" width="5.2" height="5.2" fill={CHART_COLORS[0]} />
              </svg>
              Hiato do PIB ỹₜ (%)
            </span>
          </>
        }
        caption="Compare as duas faixas simultaneamente: em choques de demanda, πₜ e ỹₜ sobem juntos; em choques de oferta, πₜ sobe enquanto ỹₜ cai (estagflação), expondo o dilema do Banco Central."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 248"
          role="img"
          aria-label={`Trajetórias sincronizadas de inflação e hiato do PIB de T0 a T8 sob choque de ${sim.shockMeta.shortLabel.toLowerCase()}: inflação atinge pico de ${formatPt(sim.peakInflationPct, 1)}% e encerra T8 em ${formatPt(sim.t8.inflationPct, 2)}% frente à meta de 3,0%; hiato do PIB marca ${formatSignedPt(sim.t4.outputGapPct, 2)}% em T4 e ${formatSignedPt(sim.t8.outputGapPct, 2)}% em T8.`}
        >
          {(() => {
            const left = 62;
            const right = 474;
            const plotW = right - left;
            const xScale = (q: number): number => left + (q / COCKPIT_HORIZON_QUARTERS) * plotW;

            const topTrack = { top: 24, bottom: 108, domain: bounds.piDomain };
            const botTrack = { top: 138, bottom: 220, domain: bounds.yDomain };

            const makeY = (top: number, bottom: number, domain: readonly [number, number]) => {
              const [dMin, dMax] = domain;
              const span = Math.max(1e-6, dMax - dMin);
              return (v: number): number => bottom - ((v - dMin) / span) * (bottom - top);
            };

            const yPi = makeY(topTrack.top, topTrack.bottom, topTrack.domain);
            const yGap = makeY(botTrack.top, botTrack.bottom, botTrack.domain);

            const piPts = sim.series.map((p) => ({ x: xScale(p.quarter), y: yPi(p.inflationPct), raw: p }));
            const gapPts = sim.series.map((p) => ({ x: xScale(p.quarter), y: yGap(p.outputGapPct), raw: p }));

            const yTarget = yPi(INFLATION_TARGET_PCT);
            const yZero = yGap(0);
            const lastPi = piPts[piPts.length - 1];
            const lastGap = gapPts[gapPts.length - 1];
            const t4Gap = gapPts[4];

            return (
              <g>
                {/* Grade vertical T0, T2, T4, T6, T8 */}
                {[0, 2, 4, 6, 8].map((q) => {
                  const x = xScale(q);
                  return (
                    <g key={`p1-x-${q}`}>
                      <line
                        x1={x}
                        x2={x}
                        y1={topTrack.top}
                        y2={botTrack.bottom}
                        stroke={SVG_TOKENS.line}
                        strokeWidth={1}
                        strokeDasharray="2 3"
                      />
                      <text
                        x={x}
                        y={240}
                        textAnchor="middle"
                        fill={SVG_TOKENS.muted}
                        fontSize={10.5}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        T{q}
                      </text>
                    </g>
                  );
                })}

                {/* ===== SUB-TRILHO A: INFLAÇÃO VS META 3,0% ===== */}
                <text
                  x={left}
                  y={topTrack.top - 7}
                  fill={SVG_TOKENS.ink}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  Inflação anualizada πₜ (% a.a.) vs. Meta π* = 3,0%
                </text>
                <line x1={left} x2={left} y1={topTrack.top} y2={topTrack.bottom} stroke={SVG_TOKENS.borderStrong} strokeWidth={1.1} />
                <line x1={left} x2={right} y1={topTrack.bottom} y2={topTrack.bottom} stroke={SVG_TOKENS.line} strokeWidth={1} />

                {/* Linha da meta 3,0% */}
                <line
                  x1={left}
                  x2={right}
                  y1={yTarget}
                  y2={yTarget}
                  stroke={CHART_COLORS[2]}
                  strokeWidth={1.6}
                  strokeDasharray={CHART_DASH_PATTERNS[1]}
                />
                <text x={left - 6} y={topTrack.top + 4} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontFamily={SVG_TOKENS.fontMono}>
                  {formatPt(topTrack.domain[1], 0)}%
                </text>
                <text x={left - 6} y={yTarget + 3.5} textAnchor="end" fill={CHART_COLORS[2]} fontSize={10} fontWeight={700} fontFamily={SVG_TOKENS.fontMono}>
                  3%
                </text>
                {Math.abs(yTarget - topTrack.bottom) > 19 && (
                  <text x={left - 6} y={topTrack.bottom + 2} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontFamily={SVG_TOKENS.fontMono}>
                    {formatPt(topTrack.domain[0], 0)}%
                  </text>
                )}

                {/* Área sutil entre inflação e meta */}
                <path
                  d={`${buildPath(piPts)} L ${right.toFixed(1)} ${yTarget.toFixed(1)} L ${left.toFixed(1)} ${yTarget.toFixed(1)} Z`}
                  fill={CHART_COLORS[1]}
                  fillOpacity={0.09}
                />
                <path d={buildPath(piPts)} fill="none" stroke={CHART_COLORS[1]} strokeWidth={2.5} />
                {piPts.map((pt) => (
                  <circle
                    key={`pi-${pt.raw.quarter}`}
                    cx={pt.x}
                    cy={pt.y}
                    r={3.1}
                    fill={CHART_COLORS[1]}
                    stroke={SVG_TOKENS.paper}
                    strokeWidth={0.95}
                  />
                ))}
                <text
                  x={right + 6}
                  y={clamp(lastPi.y + 3.5, topTrack.top + 8, topTrack.bottom - 2)}
                  fill={CHART_COLORS[1]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(sim.t8.inflationPct, 1)}%
                </text>

                {/* ===== SUB-TRILHO B: HIATO DO PIB ===== */}
                <text
                  x={left}
                  y={botTrack.top - 7}
                  fill={SVG_TOKENS.ink}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  Hiato do PIB ỹₜ (% do PIB potencial · 0% = pleno emprego)
                </text>
                <line x1={left} x2={left} y1={botTrack.top} y2={botTrack.bottom} stroke={SVG_TOKENS.borderStrong} strokeWidth={1.1} />
                <line x1={left} x2={right} y1={botTrack.bottom} y2={botTrack.bottom} stroke={SVG_TOKENS.borderStrong} strokeWidth={1.1} />
                <line
                  x1={left}
                  x2={right}
                  y1={yZero}
                  y2={yZero}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth={1.2}
                  strokeDasharray="3 3"
                />
                <text x={left - 6} y={botTrack.top + 4} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontFamily={SVG_TOKENS.fontMono}>
                  +{formatPt(botTrack.domain[1], 0)}%
                </text>
                <text x={left - 6} y={yZero + 3.5} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontWeight={600} fontFamily={SVG_TOKENS.fontMono}>
                  0%
                </text>
                <text x={left - 6} y={botTrack.bottom} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontFamily={SVG_TOKENS.fontMono}>
                  {formatPt(botTrack.domain[0], 0)}%
                </text>

                {/* Área sutil em relação ao hiato zero */}
                <path
                  d={`${buildPath(gapPts)} L ${right.toFixed(1)} ${yZero.toFixed(1)} L ${left.toFixed(1)} ${yZero.toFixed(1)} Z`}
                  fill={CHART_COLORS[0]}
                  fillOpacity={0.1}
                />
                <path d={buildPath(gapPts)} fill="none" stroke={CHART_COLORS[0]} strokeWidth={2.5} />
                {gapPts.map((pt) => (
                  <rect
                    key={`gap-${pt.raw.quarter}`}
                    x={pt.x - 2.8}
                    y={pt.y - 2.8}
                    width={5.6}
                    height={5.6}
                    fill={CHART_COLORS[0]}
                    stroke={SVG_TOKENS.paper}
                    strokeWidth={0.95}
                  />
                ))}

                {/* Destaque discreto em T4 */}
                <circle
                  cx={t4Gap.x}
                  cy={t4Gap.y}
                  r={6.2}
                  fill="none"
                  stroke={CHART_COLORS[0]}
                  strokeWidth={1.2}
                  strokeDasharray="2 2"
                />
                <text
                  x={right + 6}
                  y={clamp(lastGap.y + 3.5, botTrack.top + 8, botTrack.bottom - 2)}
                  fill={CHART_COLORS[0]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatSignedPt(sim.t8.outputGapPct, 1)}%
                </text>
              </g>
            );
          })()}
        </svg>
      </VizPanel>

      {/* Painel 2: Dívida Pública/PIB e Índice de Câmbio Nominal em 8 trimestres */}
      <VizPanel
        title="2. Dívida Pública/PIB (bₜ) e Índice de Câmbio Nominal (Eₜ, base 100)"
        subtitle="Partida em b₀ = 75% do PIB e E₀ = 100 · Alta de Eₜ indica depreciação da moeda local"
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true">
                <line x1="1" y1="6" x2="19" y2="6" stroke={CHART_COLORS[3]} strokeWidth="2.3" />
                <polygon points={buildDiamond(10, 6, 3.4)} fill={CHART_COLORS[3]} />
              </svg>
              Dívida/PIB bₜ (%)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true">
                <line x1="1" y1="6" x2="19" y2="6" stroke={CHART_COLORS[2]} strokeWidth="2.3" />
                <polygon points={buildTriangle(10, 6, 3.4)} fill={CHART_COLORS[2]} />
              </svg>
              Câmbio Eₜ (base 100)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true">
                <line
                  x1="1"
                  y1="6"
                  x2="19"
                  y2="6"
                  stroke={CHART_COLORS[5]}
                  strokeWidth="1.6"
                  strokeDasharray={CHART_DASH_PATTERNS[1]}
                />
              </svg>
              Referências iniciais (75% / 100)
            </span>
          </>
        }
        caption="Expansão fiscal sem âncora e baixa credibilidade elevam o prêmio de risco soberano, pressionando simultaneamente o custo de rolagem da dívida pública (bₜ) e a depreciação cambial (Eₜ)."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 248"
          role="img"
          aria-label={`Trajetórias sincronizadas de dívida pública e câmbio nominal de T0 a T8: dívida pública parte de 75% do PIB e encerra T8 em ${formatPt(sim.t8.debtGdpPct, 1)}% do PIB; índice de câmbio nominal parte de 100 e encerra T8 em ${formatPt(sim.t8.exchangeIndex, 1)} (${formatSignedPt(sim.t8.exchangeChangePct, 1)}%).`}
        >
          {(() => {
            const left = 62;
            const right = 474;
            const plotW = right - left;
            const xScale = (q: number): number => left + (q / COCKPIT_HORIZON_QUARTERS) * plotW;

            const topTrack = { top: 24, bottom: 108, domain: bounds.debtDomain };
            const botTrack = { top: 138, bottom: 220, domain: bounds.fxDomain };

            const makeY = (top: number, bottom: number, domain: readonly [number, number]) => {
              const [dMin, dMax] = domain;
              const span = Math.max(1e-6, dMax - dMin);
              return (v: number): number => bottom - ((v - dMin) / span) * (bottom - top);
            };

            const yDebt = makeY(topTrack.top, topTrack.bottom, topTrack.domain);
            const yFx = makeY(botTrack.top, botTrack.bottom, botTrack.domain);

            const debtPts = sim.series.map((p) => ({ x: xScale(p.quarter), y: yDebt(p.debtGdpPct), raw: p }));
            const fxPts = sim.series.map((p) => ({ x: xScale(p.quarter), y: yFx(p.exchangeIndex), raw: p }));

            const yDebtBase = yDebt(INITIAL_DEBT_GDP_PCT);
            const yFxBase = yFx(INITIAL_EXCHANGE_INDEX);
            const lastDebt = debtPts[debtPts.length - 1];
            const lastFx = fxPts[fxPts.length - 1];

            return (
              <g>
                {/* Grade vertical T0, T2, T4, T6, T8 */}
                {[0, 2, 4, 6, 8].map((q) => {
                  const x = xScale(q);
                  return (
                    <g key={`p2-x-${q}`}>
                      <line
                        x1={x}
                        x2={x}
                        y1={topTrack.top}
                        y2={botTrack.bottom}
                        stroke={SVG_TOKENS.line}
                        strokeWidth={1}
                        strokeDasharray="2 3"
                      />
                      <text
                        x={x}
                        y={240}
                        textAnchor="middle"
                        fill={SVG_TOKENS.muted}
                        fontSize={10.5}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        T{q}
                      </text>
                    </g>
                  );
                })}

                {/* ===== SUB-TRILHO A: DÍVIDA PÚBLICA / PIB ===== */}
                <text
                  x={left}
                  y={topTrack.top - 7}
                  fill={SVG_TOKENS.ink}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  Dívida pública/PIB bₜ (% do PIB · referência b₀ = 75%)
                </text>
                <line x1={left} x2={left} y1={topTrack.top} y2={topTrack.bottom} stroke={SVG_TOKENS.borderStrong} strokeWidth={1.1} />
                <line x1={left} x2={right} y1={topTrack.bottom} y2={topTrack.bottom} stroke={SVG_TOKENS.line} strokeWidth={1} />
                <line
                  x1={left}
                  x2={right}
                  y1={yDebtBase}
                  y2={yDebtBase}
                  stroke={CHART_COLORS[5]}
                  strokeWidth={1.5}
                  strokeDasharray={CHART_DASH_PATTERNS[1]}
                />

                <text x={left - 6} y={topTrack.top + 4} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontFamily={SVG_TOKENS.fontMono}>
                  {formatPt(topTrack.domain[1], 0)}%
                </text>
                {Math.abs(yDebtBase - topTrack.top) > 13 && Math.abs(yDebtBase - topTrack.bottom) > 13 && (
                  <text x={left - 6} y={yDebtBase + 3.5} textAnchor="end" fill={CHART_COLORS[5]} fontSize={10} fontWeight={700} fontFamily={SVG_TOKENS.fontMono}>
                    75%
                  </text>
                )}
                <text x={left - 6} y={topTrack.bottom} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontFamily={SVG_TOKENS.fontMono}>
                  {formatPt(topTrack.domain[0], 0)}%
                </text>

                <path
                  d={`${buildPath(debtPts)} L ${right.toFixed(1)} ${yDebtBase.toFixed(1)} L ${left.toFixed(1)} ${yDebtBase.toFixed(1)} Z`}
                  fill={CHART_COLORS[3]}
                  fillOpacity={0.09}
                />
                <path d={buildPath(debtPts)} fill="none" stroke={CHART_COLORS[3]} strokeWidth={2.5} />
                {debtPts.map((pt) => (
                  <polygon
                    key={`debt-${pt.raw.quarter}`}
                    points={buildDiamond(pt.x, pt.y, 3.6)}
                    fill={CHART_COLORS[3]}
                    stroke={SVG_TOKENS.paper}
                    strokeWidth={0.95}
                  />
                ))}
                <text
                  x={right + 6}
                  y={clamp(lastDebt.y + 3.5, topTrack.top + 8, topTrack.bottom - 2)}
                  fill={CHART_COLORS[3]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(sim.t8.debtGdpPct, 1)}%
                </text>

                {/* ===== SUB-TRILHO B: CÂMBIO NOMINAL (BASE 100) ===== */}
                <text
                  x={left}
                  y={botTrack.top - 7}
                  fill={SVG_TOKENS.ink}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  Índice de câmbio nominal Eₜ (T0 = 100 · &gt; 100 = depreciação)
                </text>
                <line x1={left} x2={left} y1={botTrack.top} y2={botTrack.bottom} stroke={SVG_TOKENS.borderStrong} strokeWidth={1.1} />
                <line x1={left} x2={right} y1={botTrack.bottom} y2={botTrack.bottom} stroke={SVG_TOKENS.borderStrong} strokeWidth={1.1} />
                <line
                  x1={left}
                  x2={right}
                  y1={yFxBase}
                  y2={yFxBase}
                  stroke={CHART_COLORS[5]}
                  strokeWidth={1.5}
                  strokeDasharray={CHART_DASH_PATTERNS[1]}
                />

                <text x={left - 6} y={botTrack.top + 4} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontFamily={SVG_TOKENS.fontMono}>
                  {formatPt(botTrack.domain[1], 0)}
                </text>
                {Math.abs(yFxBase - botTrack.top) > 13 && Math.abs(yFxBase - botTrack.bottom) > 13 && (
                  <text x={left - 6} y={yFxBase + 3.5} textAnchor="end" fill={CHART_COLORS[5]} fontSize={10} fontWeight={700} fontFamily={SVG_TOKENS.fontMono}>
                    100
                  </text>
                )}
                <text x={left - 6} y={botTrack.bottom} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontFamily={SVG_TOKENS.fontMono}>
                  {formatPt(botTrack.domain[0], 0)}
                </text>

                <path
                  d={`${buildPath(fxPts)} L ${right.toFixed(1)} ${yFxBase.toFixed(1)} L ${left.toFixed(1)} ${yFxBase.toFixed(1)} Z`}
                  fill={CHART_COLORS[2]}
                  fillOpacity={0.09}
                />
                <path d={buildPath(fxPts)} fill="none" stroke={CHART_COLORS[2]} strokeWidth={2.5} />
                {fxPts.map((pt) => (
                  <polygon
                    key={`fx-${pt.raw.quarter}`}
                    points={buildTriangle(pt.x, pt.y, 3.6)}
                    fill={CHART_COLORS[2]}
                    stroke={SVG_TOKENS.paper}
                    strokeWidth={0.95}
                  />
                ))}
                <text
                  x={right + 6}
                  y={clamp(lastFx.y + 3.5, botTrack.top + 8, botTrack.bottom - 2)}
                  fill={CHART_COLORS[2]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(sim.t8.exchangeIndex, 1)}
                </text>
              </g>
            );
          })()}
        </svg>
      </VizPanel>
    </LabShell>
  );
}

export const macroPolicyCockpitWidget: WidgetDefinition<MacroPolicyCockpitProps> = {
  id: 'macro-policy-cockpit',
  bookSlug: 'macroeconomia-moeda',
  kind: 'interactive_lab',
  title: 'Painel Integrado de Política Macroeconômica (T0–T8)',
  propsSchema: macroPolicyCockpitPropsSchema,
  defaultProps: DEFAULT_MACRO_POLICY_COCKPIT_PROPS,
  Component: MacroPolicyCockpit,
};

export default macroPolicyCockpitWidget;
