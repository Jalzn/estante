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

export const TAYLOR_HORIZON_QUARTERS = 8;
export const TAYLOR_REFERENCE_PHI_PI = 1.5;

export const CENTRAL_BANK_TAYLOR_PRESET_IDS = [
  'meta-ancorada',
  'choque-inflacionario-2022',
  'juro-real-atrasado',
] as const;

export type CentralBankTaylorPresetId = (typeof CENTRAL_BANK_TAYLOR_PRESET_IDS)[number];

export const centralBankTaylorPropsSchema = z
  .object({
    neutralRealRate: z.number().finite().min(0).max(8).default(4.5),
    inflationTarget: z.number().finite().min(1).max(6).default(3.0),
    currentInflation: z.number().finite().min(0).max(15).default(5.5),
    outputGap: z.number().finite().min(-5).max(5).default(1.0),
    phiPi: z.number().finite().min(0.5).max(2.5).default(1.5),
  })
  .strict();

export type CentralBankTaylorProps = z.infer<typeof centralBankTaylorPropsSchema>;

export const DEFAULT_CENTRAL_BANK_TAYLOR_PROPS: CentralBankTaylorProps = {
  neutralRealRate: 4.5,
  inflationTarget: 3.0,
  currentInflation: 5.5,
  outputGap: 1.0,
  phiPi: 1.5,
};

export interface CentralBankTaylorPreset extends LabPresetItem {
  id: CentralBankTaylorPresetId;
  params: CentralBankTaylorProps;
}

export const CENTRAL_BANK_TAYLOR_PRESETS: readonly CentralBankTaylorPreset[] = [
  {
    id: 'meta-ancorada',
    label: 'Meta ancorada',
    title: 'Inflação na meta (3,0%) e hiato fechado: juro nominal repousa no nível neutro (7,5% a.a.)',
    params: {
      neutralRealRate: 4.5,
      inflationTarget: 3.0,
      currentInflation: 3.0,
      outputGap: 0.0,
      phiPi: 1.5,
    },
  },
  {
    id: 'choque-inflacionario-2022',
    label: 'Choque inflacionário (2022)',
    title: 'Inflação a 10,0% com economia aquecida: resposta acima de 1 para 1 eleva o juro real e traz a inflação de volta à meta',
    params: {
      neutralRealRate: 4.5,
      inflationTarget: 3.0,
      currentInflation: 10.0,
      outputGap: 1.0,
      phiPi: 1.5,
    },
  },
  {
    id: 'juro-real-atrasado',
    label: 'Juro real atrasado (< 1)',
    title: 'Violação do Princípio de Taylor (φ_π = 0,7): juro nominal sobe menos que a inflação, o juro real cai abaixo de r* e a inflação desancora',
    params: {
      neutralRealRate: 4.5,
      inflationTarget: 3.0,
      currentInflation: 7.0,
      outputGap: 1.0,
      phiPi: 0.7,
    },
  },
] as const;

export interface TaylorQuarterPoint {
  quarter: number;
  /** Inflação anualizada no trimestre (% a.a.). */
  inflation: number;
  /** Taxa nominal recomendada pela Regra de Taylor (% a.a., sujeita ao piso ZLB >= 0). */
  nominalRate: number;
  /** Taxa de juros real exata via equação de Fisher (% a.a.). */
  realRate: number;
  /** Hiato do produto (% do PIB). */
  outputGap: number;
  /** Brecha de postura monetária (r_real - r*, em p.p.). */
  stanceGap: number;
}

export interface TaylorSimulationResult {
  params: CentralBankTaylorProps;
  neutralNominalRate: number;
  equilibriumRealRate: number;
  zlbActiveAtT0: boolean;
  violatesTaylorPrinciple: boolean;
  series: readonly TaylorQuarterPoint[];
  referenceSeries: readonly TaylorQuarterPoint[];
  t0: TaylorQuarterPoint;
  t8: TaylorQuarterPoint;
  referenceT0: TaylorQuarterPoint;
  referenceT8: TaylorQuarterPoint;
}

function round2(value: number): number {
  return Math.round(value * 100) / 100;
}

/**
 * Regra de Taylor canônica com piso do limite inferior zero (ZLB):
 * i_Taylor = max(0, r* + pi* + phi_pi * (pi - pi*) + 0,5 * y_gap).
 */
export function computeTaylorNominalRate(
  neutralRealRate: number,
  inflationTarget: number,
  inflation: number,
  outputGap: number,
  phiPi: number,
): number {
  const raw =
    neutralRealRate +
    inflationTarget +
    phiPi * (inflation - inflationTarget) +
    0.5 * outputGap;
  return Math.max(0, raw);
}

/**
 * Equação exata de Fisher:
 * r_real = ((1 + i/100) / (1 + pi/100) - 1) * 100.
 */
export function computeExactFisherRealRate(nominalRate: number, inflation: number): number {
  const denom = Math.max(0.05, 1 + inflation / 100);
  return ((1 + nominalRate / 100) / denom - 1) * 100;
}

/**
 * Simula trajetória estilizada de 8 trimestres (T0–T8) acoplando:
 * 1) Regra de Taylor com ZLB;
 * 2) Equação exata de Fisher;
 * 3) Curva IS com inércia e sensibilidade ao juro real;
 * 4) Curva de Phillips com expectativas ancoradas apenas quando phi_pi > 1
 *    (Princípio de Taylor) e puramente adaptativas quando phi_pi <= 1.
 */
export function simulateTaylorTrajectory(
  rawParams: CentralBankTaylorProps,
): TaylorQuarterPoint[] {
  const neutralRealRate = clamp(rawParams.neutralRealRate, 0, 8);
  const inflationTarget = clamp(rawParams.inflationTarget, 1, 6);
  const currentInflation = clamp(rawParams.currentInflation, 0, 15);
  const initialOutputGap = clamp(rawParams.outputGap, -5, 5);
  const phiPi = clamp(rawParams.phiPi, 0.5, 2.5);

  const neutralNominal = Math.max(0, neutralRealRate + inflationTarget);
  const equilibriumReal = computeExactFisherRealRate(neutralNominal, inflationTarget);

  const series: TaylorQuarterPoint[] = [];
  let pi = currentInflation;
  let yGap = initialOutputGap;

  // Peso de ancoragem das expectativas na meta: estritamente positivo apenas sob Princípio de Taylor (phiPi > 1)
  const anchoringWeight = clamp(0.3 * (phiPi - 1), 0, 0.4);

  for (let q = 0; q <= TAYLOR_HORIZON_QUARTERS; q += 1) {
    const nominalRate = computeTaylorNominalRate(
      neutralRealRate,
      inflationTarget,
      pi,
      yGap,
      phiPi,
    );
    const realRate = computeExactFisherRealRate(nominalRate, pi);
    const stanceGap = realRate - neutralRealRate;

    series.push({
      quarter: q,
      inflation: round2(pi),
      nominalRate: round2(nominalRate),
      realRate: round2(realRate),
      outputGap: round2(yGap),
      stanceGap: round2(stanceGap),
    });

    if (q < TAYLOR_HORIZON_QUARTERS) {
      const realImpulse = realRate - equilibriumReal;
      const nextOutputGap = clamp(0.55 * yGap - 0.5 * realImpulse, -10, 10);
      const expectedInflation =
        anchoringWeight * inflationTarget + (1 - anchoringWeight) * pi;
      const nextInflation = clamp(expectedInflation + 0.32 * nextOutputGap, -2, 35);

      pi = nextInflation;
      yGap = nextOutputGap;
    }
  }

  return series;
}

export function simulateCentralBankTaylor(
  rawParams: CentralBankTaylorProps,
): TaylorSimulationResult {
  const params: CentralBankTaylorProps = {
    neutralRealRate: clamp(rawParams.neutralRealRate, 0, 8),
    inflationTarget: clamp(rawParams.inflationTarget, 1, 6),
    currentInflation: clamp(rawParams.currentInflation, 0, 15),
    outputGap: clamp(rawParams.outputGap, -5, 5),
    phiPi: clamp(rawParams.phiPi, 0.5, 2.5),
  };

  const series = simulateTaylorTrajectory(params);
  const referenceSeries = simulateTaylorTrajectory({
    ...params,
    phiPi: TAYLOR_REFERENCE_PHI_PI,
  });

  const neutralNominalRate = round2(params.neutralRealRate + params.inflationTarget);
  const equilibriumRealRate = round2(
    computeExactFisherRealRate(neutralNominalRate, params.inflationTarget),
  );
  const t0 = series[0];
  const t8 = series[series.length - 1];

  return {
    params,
    neutralNominalRate,
    equilibriumRealRate,
    zlbActiveAtT0: t0.nominalRate === 0,
    violatesTaylorPrinciple: params.phiPi <= 1 && params.currentInflation > params.inflationTarget,
    series,
    referenceSeries,
    t0,
    t8,
    referenceT0: referenceSeries[0],
    referenceT8: referenceSeries[referenceSeries.length - 1],
  };
}

function getRegimeView(
  sim: TaylorSimulationResult,
): { tone: RegimeTone; tag: string; text: string; meta: string } {
  const { params, t0, t8, zlbActiveAtT0, violatesTaylorPrinciple } = sim;

  if (violatesTaylorPrinciple) {
    return {
      tone: 'danger',
      tag: 'Regime instável · Violação do Princípio de Taylor',
      text: `Com φ_π = ${formatPt(params.phiPi, 2)} ≤ 1 e inflação acima da meta (${formatPt(params.currentInflation, 1)}% vs. ${formatPt(params.inflationTarget, 1)}%), o juro nominal sobe menos que a inflação: o juro real cai para ${formatPt(t0.realRate, 2)}% (abaixo de r* = ${formatPt(params.neutralRealRate, 1)}%), estimula a demanda e desancora a inflação para ${formatPt(t8.inflation, 1)}% em T8.`,
      meta: `r − r* = ${formatSignedPt(t0.stanceGap, 2)} p.p.`,
    };
  }

  if (params.phiPi <= 1) {
    return {
      tone: 'warn',
      tag: 'Reação fraca (φ_π ≤ 1) · Risco de desancoragem',
      text: `Embora a inflação atual (${formatPt(params.currentInflation, 1)}%) não esteja acima da meta (${formatPt(params.inflationTarget, 1)}%), manter φ_π = ${formatPt(params.phiPi, 2)} ≤ 1 viola o Princípio de Taylor: diante de qualquer choque de preços, o juro real recuaria e amplificaria a inflação.`,
      meta: `φ_π = ${formatPt(params.phiPi, 2)}`,
    };
  }

  if (zlbActiveAtT0) {
    return {
      tone: 'info',
      tag: 'Limite inferior zero (ZLB ativo)',
      text: `A combinação de inflação baixa (${formatPt(params.currentInflation, 1)}%) e hiato negativo (${formatSignedPt(params.outputGap, 1)}%) levaria a taxa nominal abaixo de zero; o piso de 0,0% restringe cortes adicionais de juros convencionais.`,
      meta: 'i = 0,00% (ZLB)',
    };
  }

  if (
    Math.abs(t0.stanceGap) <= 0.25 &&
    Math.abs(params.currentInflation - params.inflationTarget) <= 0.25
  ) {
    return {
      tone: 'ok',
      tag: 'Meta ancorada · Postura neutra',
      text: `A inflação (${formatPt(params.currentInflation, 1)}%) está alinhada à meta (${formatPt(params.inflationTarget, 1)}%) e o juro real (${formatPt(t0.realRate, 2)}%) permanece próximo ao neutro r* (${formatPt(params.neutralRealRate, 1)}%), mantendo economia e preços estáveis até T8.`,
      meta: `T8: π = ${formatPt(t8.inflation, 1)}%`,
    };
  }

  if (t0.stanceGap > 0) {
    return {
      tone: params.currentInflation >= 8 ? 'warn' : 'accent',
      tag: 'Política contracionista · Desinflação ativa',
      text: `Com φ_π = ${formatPt(params.phiPi, 2)} > 1, o Banco Central eleva o juro nominal para ${formatPt(t0.nominalRate, 2)}% e leva o juro real a ${formatPt(t0.realRate, 2)}% (${formatSignedPt(t0.stanceGap, 2)} p.p. acima de r*), esfriando a demanda e conduzindo a inflação para ${formatPt(t8.inflation, 1)}% em T8.`,
      meta: `T8: π = ${formatPt(t8.inflation, 1)}%`,
    };
  }

  return {
    tone: 'info',
    tag: 'Política estimulativa · Apoio à atividade',
    text: `Com o juro real (${formatPt(t0.realRate, 2)}%) abaixo do neutro r* (${formatPt(params.neutralRealRate, 1)}%) sob Princípio de Taylor válido (φ_π = ${formatPt(params.phiPi, 2)}), o crédito mais barato reaquece a demanda e aproxima a inflação de ${formatPt(t8.inflation, 1)}% em T8.`,
    meta: `r − r* = ${formatSignedPt(t0.stanceGap, 2)} p.p.`,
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

function computeNiceAxis(
  values: readonly number[],
  defaultMin: number,
  defaultMax: number,
): { domain: [number, number]; ticks: number[] } {
  let minVal = defaultMin;
  let maxVal = defaultMax;
  for (const v of values) {
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
  }

  const rawSpan = Math.max(4, maxVal - minVal);
  const candidateSteps = [1, 2, 2.5, 4, 5, 10];
  let step = 2;
  for (const s of candidateSteps) {
    if (rawSpan / s <= 5.5) {
      step = s;
      break;
    }
  }

  const niceMin = Math.floor(minVal / step) * step;
  const niceMax = Math.ceil((maxVal + step * 0.15) / step) * step;
  const ticks: number[] = [];
  for (let v = niceMin; v <= niceMax + 1e-6; v += step) {
    ticks.push(Math.round(v * 100) / 100);
  }
  return { domain: [niceMin, niceMax], ticks };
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
        <rect x="9.2" y="3.2" width="5.6" height="5.6" fill={color} stroke={SVG_TOKENS.paper} strokeWidth="0.9" />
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

function CentralBankTaylorLab(props: CentralBankTaylorProps): JSX.Element {
  const initialState = useMemo<CentralBankTaylorProps>(
    () => ({
      neutralRealRate: clamp(
        props.neutralRealRate ?? DEFAULT_CENTRAL_BANK_TAYLOR_PROPS.neutralRealRate,
        0,
        8,
      ),
      inflationTarget: clamp(
        props.inflationTarget ?? DEFAULT_CENTRAL_BANK_TAYLOR_PROPS.inflationTarget,
        1,
        6,
      ),
      currentInflation: clamp(
        props.currentInflation ?? DEFAULT_CENTRAL_BANK_TAYLOR_PROPS.currentInflation,
        0,
        15,
      ),
      outputGap: clamp(props.outputGap ?? DEFAULT_CENTRAL_BANK_TAYLOR_PROPS.outputGap, -5, 5),
      phiPi: clamp(props.phiPi ?? DEFAULT_CENTRAL_BANK_TAYLOR_PROPS.phiPi, 0.5, 2.5),
    }),
    [
      props.neutralRealRate,
      props.inflationTarget,
      props.currentInflation,
      props.outputGap,
      props.phiPi,
    ],
  );

  const [state, setState, resetState] = useSyncedProps<CentralBankTaylorProps>(initialState);

  const sim = useMemo(() => simulateCentralBankTaylor(state), [state]);
  const regime = useMemo(() => getRegimeView(sim), [sim]);

  const activePresetId = useMemo<CentralBankTaylorPresetId | null>(() => {
    for (const preset of CENTRAL_BANK_TAYLOR_PRESETS) {
      const p = preset.params;
      if (
        p.neutralRealRate === state.neutralRealRate &&
        p.inflationTarget === state.inflationTarget &&
        p.currentInflation === state.currentInflation &&
        p.outputGap === state.outputGap &&
        p.phiPi === state.phiPi
      ) {
        return preset.id;
      }
    }
    return null;
  }, [state]);

  const isDefaultState =
    state.neutralRealRate === initialState.neutralRealRate &&
    state.inflationTarget === initialState.inflationTarget &&
    state.currentInflation === initialState.currentInflation &&
    state.outputGap === initialState.outputGap &&
    state.phiPi === initialState.phiPi;

  const handleSelectPreset = (presetId: string): void => {
    const found = CENTRAL_BANK_TAYLOR_PRESETS.find((item) => item.id === presetId);
    if (!found) return;
    setState({ ...found.params });
  };

  const inflationAxis = useMemo(() => {
    const vals: number[] = [
      state.inflationTarget,
      ...sim.series.map((p) => p.inflation),
      ...sim.referenceSeries.map((p) => p.inflation),
    ];
    return computeNiceAxis(vals, 0, 10);
  }, [sim, state.inflationTarget]);

  const rateAxis = useMemo(() => {
    const vals: number[] = [
      0,
      state.neutralRealRate,
      ...sim.series.map((p) => p.nominalRate),
      ...sim.series.map((p) => p.realRate),
      ...sim.referenceSeries.map((p) => p.nominalRate),
    ];
    return computeNiceAxis(vals, 0, 14);
  }, [sim, state.neutralRealRate]);

  const stanceLabel = sim.violatesTaylorPrinciple
    ? 'Atrasada (φ_π ≤ 1)'
    : Math.abs(sim.t0.stanceGap) <= 0.25
      ? 'Neutra (r ≈ r*)'
      : sim.t0.stanceGap > 0
        ? 'Contracionista (freio)'
        : 'Estimulativa (acelerador)';

  const stanceTone = sim.violatesTaylorPrinciple
    ? 'danger'
    : Math.abs(sim.t0.stanceGap) <= 0.25
      ? 'ok'
      : sim.t0.stanceGap > 0
        ? 'accent'
        : 'info';

  const inflationT8Gap = Math.abs(sim.t8.inflation - state.inflationTarget);
  const inflationT8Tone = sim.violatesTaylorPrinciple
    ? 'danger'
    : inflationT8Gap <= 0.8
      ? 'ok'
      : inflationT8Gap <= 2.0
        ? 'warn'
        : 'danger';

  return (
    <LabShell
      ariaLabel="Laboratório interativo da Regra de Taylor e do Banco Central"
      title="Laboratório da Regra de Taylor e do Banco Central"
      subtitle="Teste como a taxa básica (Selic / Fed Funds) e o juro real respondem à inflação e ao hiato do produto, comparando a sua regra (φ_π) com a referência estabilizadora (φ_π = 1,5) em 8 trimestres."
      presets={CENTRAL_BANK_TAYLOR_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          <strong>Modelo estilizado (Taylor 1993; Mishkin 2022):</strong>{' '}
          <code>i = max(0, r* + π* + φ_π(π − π*) + 0,5·ỹ)</code> e taxa real exata de Fisher{' '}
          <code>r = (1 + i)/(1 + π) − 1</code>. A trajetória T0–T8 acopla curva IS e Curva de
          Phillips com expectativas ancoradas apenas quando o Princípio de Taylor (
          <code>φ_π &gt; 1</code>) é respeitado.
        </>
      }
    >
      <RegimeBanner tone={regime.tone} tag={regime.tag} meta={regime.meta}>
        {regime.text}
      </RegimeBanner>

      {/* Controles principais: Inflação atual e Princípio de Taylor em destaque */}
      <ControlsGrid cols={2}>
        <ParamSlider
          label="Inflação atual (% a.a.)"
          value={state.currentInflation}
          min={0}
          max={15}
          step={0.25}
          formatValue={(v) => `${formatPt(v, 2)}%`}
          showBounds
          hint="Inflação acumulada em 12 meses observada no trimestre inicial (T0)."
          onChange={(next) => setState((prev) => ({ ...prev, currentInflation: next }))}
        />
        <ParamSlider
          label="Reação à inflação (Princípio de Taylor)"
          value={state.phiPi}
          min={0.5}
          max={2.5}
          step={0.05}
          formatValue={(v) => `φ_π = ${formatPt(v, 2)}`}
          showBounds
          hint="Acima de 1,0 o juro real sobe quando a inflação acelera; em ≤ 1,0 a política desancora."
          onChange={(next) => setState((prev) => ({ ...prev, phiPi: next }))}
        />
      </ControlsGrid>

      {/* Parâmetros estruturais e de ciclo */}
      <ControlsGrid cols={3}>
        <ParamSlider
          label="Juro real neutro (% a.a.)"
          value={state.neutralRealRate}
          min={0}
          max={8}
          step={0.25}
          formatValue={(v) => `${formatPt(v, 2)}%`}
          showBounds
          hint="Taxa real r* que nem acelera nem freia a economia."
          onChange={(next) => setState((prev) => ({ ...prev, neutralRealRate: next }))}
        />
        <ParamSlider
          label="Meta de inflação (% a.a.)"
          value={state.inflationTarget}
          min={1}
          max={6}
          step={0.25}
          formatValue={(v) => `${formatPt(v, 2)}%`}
          showBounds
          hint="Âncora nominal perseguida pelo Banco Central (π*)."
          onChange={(next) => setState((prev) => ({ ...prev, inflationTarget: next }))}
        />
        <ParamSlider
          label="Hiato do produto (% do PIB)"
          value={state.outputGap}
          min={-5}
          max={5}
          step={0.25}
          formatValue={(v) => `${formatSignedPt(v, 2)}%`}
          showBounds
          hint="Positivo = economia aquecida; negativo = ociosidade."
          onChange={(next) => setState((prev) => ({ ...prev, outputGap: next }))}
        />
      </ControlsGrid>

      {/* Indicadores-chave em tempo real (T0 e horizonte T8) */}
      <KpiStrip ariaLabel="Indicadores da Regra de Taylor e projeção em T8">
        <KpiCard
          label="Taxa Básica (Taylor)"
          value={`${formatPt(sim.t0.nominalRate, 2)}%`}
          sublabel={
            sim.zlbActiveAtT0
              ? 'Piso ZLB (0,0%) ativo'
              : `Neutra (r* + π*): ${formatPt(sim.neutralNominalRate, 1)}%`
          }
          tone={sim.zlbActiveAtT0 ? 'info' : 'accent'}
        />
        <KpiCard
          label="Juro Real (Fisher)"
          value={`${formatPt(sim.t0.realRate, 2)}%`}
          sublabel={`Neutro r* = ${formatPt(state.neutralRealRate, 1)}%`}
          tone={sim.violatesTaylorPrinciple ? 'danger' : 'accent'}
        />
        <KpiCard
          label="Postura (r − r*)"
          value={`${formatSignedPt(sim.t0.stanceGap, 2)} p.p.`}
          sublabel={stanceLabel}
          tone={stanceTone}
        />
        <KpiCard
          label="Inflação em T8"
          value={`${formatPt(sim.t8.inflation, 1)}%`}
          sublabel={`Meta ${formatPt(state.inflationTarget, 1)}% · Ref.: ${formatPt(sim.referenceT8.inflation, 1)}%`}
          tone={inflationT8Tone}
        />
      </KpiStrip>

      {/* Painel 1: Trajetória da Inflação (T0–T8) */}
      <VizPanel
        title="1. Trajetória da Inflação em 8 Trimestres (πₜ, % a.a.)"
        subtitle={`Regra escolhida (φ_π = ${formatPt(state.phiPi, 2)}) vs. referência estabilizadora (φ_π = 1,50)`}
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch color={CHART_COLORS[1]} marker="circle" />
              Inflação escolhida (φ_π = {formatPt(state.phiPi, 2)})
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch color={CHART_COLORS[5]} dash={CHART_DASH_PATTERNS[1]} marker="square" />
              Referência (φ_π = 1,50)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch color={CHART_COLORS[2]} dash={CHART_DASH_PATTERNS[2]} marker="none" />
              Meta (π* = {formatPt(state.inflationTarget, 1)}%)
            </span>
          </>
        }
        caption="Com φ_π > 1, o aperto real reduz o hiato e ancora as expectativas, trazendo a inflação de volta à linha pontilhada da meta; com φ_π < 1 e inflação acima da meta, o juro real cai e a curva diverge."
      >
        <SvgPlotFrame
          ariaLabel={`Gráfico da trajetória da inflação de T0 a T8. Inicia em ${formatPt(sim.t0.inflation, 1)}% e termina em ${formatPt(sim.t8.inflation, 1)}% sob φ_π = ${formatPt(state.phiPi, 2)}, contra ${formatPt(sim.referenceT8.inflation, 1)}% na referência φ_π = 1,50, com meta em ${formatPt(state.inflationTarget, 1)}%.`}
          width={540}
          height={232}
          margin={{ top: 18, right: 56, bottom: 40, left: 52 }}
          xDomain={[0, TAYLOR_HORIZON_QUARTERS]}
          yDomain={inflationAxis.domain}
          xTicks={[0, 2, 4, 6, 8]}
          yTicks={inflationAxis.ticks}
          formatXTick={(v) => `T${Math.round(v)}`}
          formatYTick={(v) => `${formatPt(v, 0)}%`}
          xLabel="Trimestres após a decisão"
          yLabel="Inflação (% a.a.)"
          showZeroLines={false}
        >
          {({ innerWidth, xScale, yScale }) => {
            const actPts = sim.series.map((p) => ({
              x: xScale(p.quarter),
              y: yScale(p.inflation),
              raw: p,
            }));
            const refPts = sim.referenceSeries.map((p) => ({
              x: xScale(p.quarter),
              y: yScale(p.inflation),
              raw: p,
            }));
            const yTarget = yScale(state.inflationTarget);
            const targetLabelBelow =
              actPts[0].y <= yTarget + 4 && yTarget - actPts[0].y < 24;
            const targetLabelY = targetLabelBelow
              ? yTarget + 13
              : Math.max(12, yTarget - 5);
            const lastAct = actPts[actPts.length - 1];
            const lastRef = refPts[refPts.length - 1];
            const labelsClose = Math.abs(lastAct.y - lastRef.y) < 14;
            const actEndY = labelsClose
              ? lastAct.y <= lastRef.y
                ? lastAct.y - 6
                : lastAct.y + 9
              : lastAct.y + 3.5;
            const refEndY = labelsClose
              ? lastRef.y < lastAct.y
                ? lastRef.y - 6
                : lastRef.y + 9
              : lastRef.y + 3.5;

            return (
              <g>
                {/* Linha da meta de inflação */}
                <line
                  x1={0}
                  x2={innerWidth}
                  y1={yTarget}
                  y2={yTarget}
                  stroke={CHART_COLORS[2]}
                  strokeWidth={1.6}
                  strokeDasharray={CHART_DASH_PATTERNS[2]}
                />
                <text
                  x={6}
                  y={targetLabelY}
                  fill={CHART_COLORS[2]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  Meta π* ({formatPt(state.inflationTarget, 1)}%)
                </text>

                {/* Referência estabilizadora (φ_π = 1,5) */}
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
                      key={`ref-pi-${pt.raw.quarter}`}
                      x={pt.x - 2.8}
                      y={pt.y - 2.8}
                      width={5.6}
                      height={5.6}
                      fill={CHART_COLORS[5]}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={0.9}
                    />
                  ))}

                {/* Inflação sob φ_π escolhido */}
                <path
                  d={buildPolylinePath(actPts)}
                  fill="none"
                  stroke={CHART_COLORS[1]}
                  strokeWidth={2.6}
                />
                {actPts.map((pt) => (
                  <circle
                    key={`act-pi-${pt.raw.quarter}`}
                    cx={pt.x}
                    cy={pt.y}
                    r={3.4}
                    fill={CHART_COLORS[1]}
                    stroke={SVG_TOKENS.paper}
                    strokeWidth={1.1}
                  />
                ))}

                {/* Rótulos diretos em T8 */}
                <text
                  x={lastAct.x + 6}
                  y={actEndY}
                  fill={CHART_COLORS[1]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(lastAct.raw.inflation, 1)}%
                </text>
                {Math.abs(state.phiPi - TAYLOR_REFERENCE_PHI_PI) > 0.01 && (
                  <text
                    x={lastRef.x + 6}
                    y={refEndY}
                    fill={CHART_COLORS[5]}
                    fontSize={10.5}
                    fontWeight={600}
                    fontFamily={SVG_TOKENS.fontMono}
                  >
                    {formatPt(lastRef.raw.inflation, 1)}%
                  </text>
                )}
              </g>
            );
          }}
        </SvgPlotFrame>
      </VizPanel>

      {/* Painel 2: Taxa Nominal (i_t) e Taxa Real (r_t) vs. Juro Real Neutro (r*) */}
      <VizPanel
        title="2. Taxa Básica Nominal (iₜ) e Juro Real de Fisher (rₜ)"
        subtitle="Compare o juro real efetivo com a linha do juro neutro r*: acima = aperto; abaixo = estímulo"
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch color={CHART_COLORS[0]} marker="circle" />
              Taxa nominal iₜ (φ_π = {formatPt(state.phiPi, 2)})
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch color={CHART_COLORS[3]} dash={CHART_DASH_PATTERNS[3]} marker="diamond" />
              Juro real rₜ (Fisher)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch color={CHART_COLORS[5]} dash={CHART_DASH_PATTERNS[1]} marker="square" />
              Nominal ref. (φ_π = 1,50)
            </span>
          </>
        }
        caption="Mesmo quando o juro nominal sobe (curva azul), a política só freia a inflação se o juro real (curva magenta) ultrapassar a linha pontilhada do juro neutro r*."
      >
        <SvgPlotFrame
          ariaLabel={`Gráfico da taxa nominal e do juro real de T0 a T8. Taxa nominal parte de ${formatPt(sim.t0.nominalRate, 1)}% e juro real parte de ${formatPt(sim.t0.realRate, 1)}% frente ao neutro r* de ${formatPt(state.neutralRealRate, 1)}%.`}
          width={540}
          height={232}
          margin={{ top: 18, right: 56, bottom: 40, left: 52 }}
          xDomain={[0, TAYLOR_HORIZON_QUARTERS]}
          yDomain={rateAxis.domain}
          xTicks={[0, 2, 4, 6, 8]}
          yTicks={rateAxis.ticks}
          formatXTick={(v) => `T${Math.round(v)}`}
          formatYTick={(v) => `${formatPt(v, 0)}%`}
          xLabel="Trimestres após a decisão"
          yLabel="Taxa (% a.a.)"
          showZeroLines={false}
        >
          {({ innerWidth, xScale, yScale }) => {
            const nomPts = sim.series.map((p) => ({
              x: xScale(p.quarter),
              y: yScale(p.nominalRate),
              raw: p,
            }));
            const realPts = sim.series.map((p) => ({
              x: xScale(p.quarter),
              y: yScale(p.realRate),
              raw: p,
            }));
            const refNomPts = sim.referenceSeries.map((p) => ({
              x: xScale(p.quarter),
              y: yScale(p.nominalRate),
              raw: p,
            }));

            const yNeutral = yScale(state.neutralRealRate);
            const realStartsAboveNeutral =
              Math.min(realPts[0].y, realPts[1].y, realPts[2].y) <= yNeutral;
            const neutralLabelY = realStartsAboveNeutral
              ? yNeutral + 14
              : Math.max(12, yNeutral - 6);
            const lastNom = nomPts[nomPts.length - 1];
            const lastReal = realPts[realPts.length - 1];
            const closeEnds = Math.abs(lastNom.y - lastReal.y) < 14;
            const nomEndY = closeEnds
              ? lastNom.y <= lastReal.y
                ? lastNom.y - 6
                : lastNom.y + 9
              : lastNom.y + 3.5;
            const realEndY = closeEnds
              ? lastReal.y < lastNom.y
                ? lastReal.y - 6
                : lastReal.y + 9
              : lastReal.y + 3.5;

            return (
              <g>
                {/* Linha do juro real neutro r* */}
                <line
                  x1={0}
                  x2={innerWidth}
                  y1={yNeutral}
                  y2={yNeutral}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth={1.3}
                  strokeDasharray="3 3"
                />
                <text
                  x={6}
                  y={neutralLabelY}
                  fill={SVG_TOKENS.muted}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  Juro neutro r* ({formatPt(state.neutralRealRate, 1)}%)
                </text>

                {/* Taxa nominal de referência (φ_π = 1,5) */}
                {Math.abs(state.phiPi - TAYLOR_REFERENCE_PHI_PI) > 0.01 && (
                  <>
                    <path
                      d={buildPolylinePath(refNomPts)}
                      fill="none"
                      stroke={CHART_COLORS[5]}
                      strokeWidth={1.8}
                      strokeDasharray={CHART_DASH_PATTERNS[1]}
                    />
                    {refNomPts
                      .filter((_, idx) => idx % 2 === 0)
                      .map((pt) => (
                        <rect
                          key={`ref-i-${pt.raw.quarter}`}
                          x={pt.x - 2.5}
                          y={pt.y - 2.5}
                          width={5}
                          height={5}
                          fill={CHART_COLORS[5]}
                          stroke={SVG_TOKENS.paper}
                          strokeWidth={0.8}
                        />
                      ))}
                  </>
                )}

                {/* Taxa nominal escolhida (sólida + círculos) */}
                <path
                  d={buildPolylinePath(nomPts)}
                  fill="none"
                  stroke={CHART_COLORS[0]}
                  strokeWidth={2.5}
                />
                {nomPts.map((pt) => (
                  <circle
                    key={`nom-${pt.raw.quarter}`}
                    cx={pt.x}
                    cy={pt.y}
                    r={3.3}
                    fill={CHART_COLORS[0]}
                    stroke={SVG_TOKENS.paper}
                    strokeWidth={1}
                  />
                ))}

                {/* Juro real de Fisher (traço-ponto + losangos) */}
                <path
                  d={buildPolylinePath(realPts)}
                  fill="none"
                  stroke={CHART_COLORS[3]}
                  strokeWidth={2.3}
                  strokeDasharray={CHART_DASH_PATTERNS[3]}
                />
                {realPts
                  .filter((_, idx) => idx % 2 === 0)
                  .map((pt) => (
                    <polygon
                      key={`real-${pt.raw.quarter}`}
                      points={buildDiamondPoints(pt.x, pt.y, 3.8)}
                      fill={CHART_COLORS[3]}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={0.9}
                    />
                  ))}

                {/* Rótulos diretos em T8 */}
                <text
                  x={lastNom.x + 6}
                  y={nomEndY}
                  fill={CHART_COLORS[0]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(lastNom.raw.nominalRate, 1)}%
                </text>
                <text
                  x={lastReal.x + 6}
                  y={realEndY}
                  fill={CHART_COLORS[3]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(lastReal.raw.realRate, 1)}%
                </text>
              </g>
            );
          }}
        </SvgPlotFrame>
      </VizPanel>
    </LabShell>
  );
}

export const centralBankTaylorWidget: WidgetDefinition<CentralBankTaylorProps> = {
  id: 'central-bank-taylor',
  bookSlug: 'macroeconomia-moeda',
  kind: 'interactive_lab',
  title: 'Simulador da Regra de Taylor e do Banco Central',
  propsSchema: centralBankTaylorPropsSchema,
  defaultProps: DEFAULT_CENTRAL_BANK_TAYLOR_PROPS,
  Component: CentralBankTaylorLab,
};

export default centralBankTaylorWidget;
