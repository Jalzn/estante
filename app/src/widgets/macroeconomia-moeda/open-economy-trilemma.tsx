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

export const TRILEMMA_HORIZON_QUARTERS = 8;
export const BASELINE_FOREIGN_RATE = 3.0;
export const BASELINE_COUNTRY_RISK = 1.5;
export const BASELINE_DOMESTIC_RATE = BASELINE_FOREIGN_RATE + BASELINE_COUNTRY_RISK; // 4,5% a.a.

export const TRILEMMA_REGIMES = ['float', 'peg', 'controls'] as const;
export type TrilemmaRegime = (typeof TRILEMMA_REGIMES)[number];

export const OPEN_ECONOMY_PRESET_IDS = [
  'brasil-flutuante-fed',
  'ancora-cambial-ataque',
  'controles-capital-china',
] as const;

export type OpenEconomyPresetId = (typeof OPEN_ECONOMY_PRESET_IDS)[number];

export const openEconomyTrilemmaPropsSchema = z
  .object({
    regime: z.enum(TRILEMMA_REGIMES).default('float'),
    fedRateShock: z.number().finite().min(-2).max(4).default(2.0),
    countryRiskPremium: z.number().finite().min(0).max(8).default(2.0),
  })
  .strict();

export type OpenEconomyTrilemmaProps = z.infer<typeof openEconomyTrilemmaPropsSchema>;

export const DEFAULT_OPEN_ECONOMY_TRILEMMA_PROPS: OpenEconomyTrilemmaProps = {
  regime: 'float',
  fedRateShock: 2.0,
  countryRiskPremium: 2.0,
};

export interface OpenEconomyPreset extends LabPresetItem {
  id: OpenEconomyPresetId;
  params: OpenEconomyTrilemmaProps;
}

export const OPEN_ECONOMY_PRESETS: readonly OpenEconomyPreset[] = [
  {
    id: 'brasil-flutuante-fed',
    label: 'Brasil flutuante (alta do Fed)',
    title:
      'Regime de câmbio flutuante e capital livre: moeda deprecia imediatamente para absorver o choque externo, reservas permanecem íntegras e o BC preserva autonomia dos juros',
    params: {
      regime: 'float',
      fedRateShock: 2.0,
      countryRiskPremium: 2.5,
    },
  },
  {
    id: 'ancora-cambial-ataque',
    label: 'Âncora cambial sob ataque',
    title:
      'Câmbio fixo com capital livre sob choque do Fed e alta do risco país: juros domésticos disparam pela paridade descoberta e as reservas sofrem drenagem severa',
    params: {
      regime: 'peg',
      fedRateShock: 2.5,
      countryRiskPremium: 4.5,
    },
  },
  {
    id: 'controles-capital-china',
    label: 'Controles de capital (China)',
    title:
      'Câmbio administrado com controles de capital: câmbio oscila pouco e o BC retém autonomia parcial dos juros, sacrificando integração financeira e enfrentando vazamentos se o diferencial alargar',
    params: {
      regime: 'controls',
      fedRateShock: 2.0,
      countryRiskPremium: 1.5,
    },
  },
] as const;

export interface RegimeOptionMeta {
  id: TrilemmaRegime;
  buttonLabel: string;
  shortTag: string;
  activeEdge: string;
  sacrificedVertex: 'A' | 'B' | 'C';
  sacrificedLabel: string;
  color: string;
  examples: string;
}

export const REGIME_OPTIONS: readonly RegimeOptionMeta[] = [
  {
    id: 'float',
    buttonLabel: 'Câmbio flutuante + capital livre',
    shortTag: '① B + C',
    activeEdge: 'B + C (Capital livre + Juro independente)',
    sacrificedVertex: 'A',
    sacrificedLabel: 'Taxa de câmbio fixa (A)',
    color: CHART_COLORS[0],
    examples: 'Brasil pós-1999, EUA, Reino Unido',
  },
  {
    id: 'peg',
    buttonLabel: 'Câmbio fixo + capital livre',
    shortTag: '② A + B',
    activeEdge: 'A + B (Câmbio fixo + Capital livre)',
    sacrificedVertex: 'C',
    sacrificedLabel: 'Política monetária independente (C)',
    color: CHART_COLORS[1],
    examples: 'Zona do Euro, Hong Kong, Brasil 1995–98',
  },
  {
    id: 'controls',
    buttonLabel: 'Câmbio fixo + controles de capital',
    shortTag: '③ A + C',
    activeEdge: 'A + C (Câmbio fixo + Juro independente)',
    sacrificedVertex: 'B',
    sacrificedLabel: 'Livre mobilidade de capitais (B)',
    color: CHART_COLORS[2],
    examples: 'China, Bretton Woods (1944–71)',
  },
] as const;

export interface TrilemmaQuarterPoint {
  quarter: number;
  /** Variação acumulada da taxa de câmbio nominal E (% vs. T0; positivo = depreciação da moeda local). */
  exchangeChangePct: number;
  /** Taxa de juros doméstica (% a.a.). */
  domesticRatePct: number;
  /** Taxa externa ajustada pelo risco país pela paridade descoberta: i* + Δi* + ρ (% a.a.). */
  parityRatePct: number;
  /** Índice de reservas internacionais (T0 = 100). */
  reservesIndex: number;
}

export interface TrilemmaSimulationResult {
  params: OpenEconomyTrilemmaProps;
  regimeMeta: RegimeOptionMeta;
  /** Taxa exigida pela paridade descoberta de juros: i*₀ + Δi* + ρ (% a.a.). */
  parityRatePct: number;
  /** Choque externo líquido frente ao equilíbrio inicial (p.p.). */
  netExternalPressure: number;
  /** Grau estilizado de autonomia monetária do Banco Central (0% a 100%). */
  autonomyScorePct: number;
  /** Alerta de risco elevado de crise cambial (reservas < 55 no fim do horizonte). */
  currencyCrisisRisk: boolean;
  /** Vazamento acumulado de reservas sob controles de capital (pontos do índice). */
  capitalLeakageLoss: number;
  series: readonly TrilemmaQuarterPoint[];
  t0: TrilemmaQuarterPoint;
  t1: TrilemmaQuarterPoint;
  t8: TrilemmaQuarterPoint;
}

function round2(val: number): number {
  return Math.round(val * 100) / 100;
}

/**
 * Simula respostas estilizadas de 8 trimestres (T0–T8) ancoradas na
 * Paridade Descoberta de Juros (UIP): i ≈ i* + Δi* + ρ + E[Δe].
 */
export function simulateOpenEconomyTrilemma(
  rawParams: OpenEconomyTrilemmaProps,
): TrilemmaSimulationResult {
  const regime: TrilemmaRegime = TRILEMMA_REGIMES.includes(rawParams.regime)
    ? rawParams.regime
    : 'float';
  const fedRateShock = clamp(rawParams.fedRateShock, -2, 4);
  const countryRiskPremium = clamp(rawParams.countryRiskPremium, 0, 8);

  const params: OpenEconomyTrilemmaProps = {
    regime,
    fedRateShock,
    countryRiskPremium,
  };

  const regimeMeta =
    REGIME_OPTIONS.find((item) => item.id === regime) ?? REGIME_OPTIONS[0];

  const parityRatePct = Math.max(
    0,
    BASELINE_FOREIGN_RATE + fedRateShock + countryRiskPremium,
  );
  const netExternalPressure = parityRatePct - BASELINE_DOMESTIC_RATE;

  const series: TrilemmaQuarterPoint[] = [
    {
      quarter: 0,
      exchangeChangePct: 0,
      domesticRatePct: BASELINE_DOMESTIC_RATE,
      parityRatePct: BASELINE_DOMESTIC_RATE,
      reservesIndex: 100,
    },
  ];

  let reserves = 100;
  let cumulativeLeakage = 0;

  for (let q = 1; q <= TRILEMMA_HORIZON_QUARTERS; q += 1) {
    let exchangeChangePct = 0;
    let domesticRatePct = BASELINE_DOMESTIC_RATE;

    if (regime === 'float') {
      // Câmbio absorve o choque com overshooting inicial e acomodação gradual
      const overshootFactor = 1 + 0.35 * Math.exp(-0.45 * (q - 1));
      exchangeChangePct = 3.6 * netExternalPressure * overshootFactor;
      // BC preserva autonomia e reage apenas parcialmente ao repasse cambial
      domesticRatePct = Math.max(
        0,
        BASELINE_DOMESTIC_RATE + 0.3 * netExternalPressure * (1 - Math.exp(-0.55 * q)),
      );
      // Reservas permanecem estáveis (BC não queima reservas para travar E)
      reserves = 100;
    } else if (regime === 'peg') {
      // Câmbio permanece fixo (0%), mas BC perde autonomia e acompanha 100% da paridade
      exchangeChangePct = 0;
      domesticRatePct = parityRatePct;

      const outflowPressure = 0.7 * fedRateShock + 1.15 * (countryRiskPremium - 1.0);
      if (outflowPressure > 0) {
        const quarterDrain = 1.25 * outflowPressure * (1 + 0.06 * q);
        reserves = clamp(reserves - quarterDrain, 0, 135);
      } else if (outflowPressure < 0) {
        const quarterGain = 0.85 * Math.abs(outflowPressure);
        reserves = clamp(reserves + quarterGain, 0, 135);
      }
    } else {
      // Controles de capital: câmbio se move pouco e BC preserva autonomia parcial
      exchangeChangePct = 0.45 * netExternalPressure * (1 - Math.exp(-0.45 * q));
      domesticRatePct = Math.max(
        0,
        BASELINE_DOMESTIC_RATE + 0.2 * netExternalPressure * (1 - Math.exp(-0.4 * q)),
      );

      // Diferencial negativo amplo (i < i_par) gera vazamento crescente de capitais
      const rateGap = parityRatePct - domesticRatePct;
      if (rateGap > 0) {
        const extraGap = Math.max(0, rateGap - 2.0);
        const leakage = 0.38 * rateGap + 0.09 * extraGap * extraGap;
        cumulativeLeakage += leakage;
        reserves = clamp(reserves - leakage, 0, 135);
      } else if (rateGap < 0) {
        reserves = clamp(reserves + 0.25 * Math.abs(rateGap), 0, 135);
      }
    }

    series.push({
      quarter: q,
      exchangeChangePct: round2(exchangeChangePct),
      domesticRatePct: round2(domesticRatePct),
      parityRatePct: round2(parityRatePct),
      reservesIndex: round2(reserves),
    });
  }

  const autonomyScorePct =
    regime === 'float' ? 100 : regime === 'controls' ? 75 : 0;
  const t8 = series[series.length - 1];
  const currencyCrisisRisk = t8.reservesIndex < 55;

  return {
    params,
    regimeMeta,
    parityRatePct: round2(parityRatePct),
    netExternalPressure: round2(netExternalPressure),
    autonomyScorePct,
    currencyCrisisRisk,
    capitalLeakageLoss: round2(cumulativeLeakage),
    series,
    t0: series[0],
    t1: series[1],
    t8,
  };
}

function getTrilemmaRegimeBanner(
  sim: TrilemmaSimulationResult,
): { tone: RegimeTone; tag: string; text: string; meta: string } {
  const { params, t1, t8, parityRatePct, currencyCrisisRisk, capitalLeakageLoss } = sim;

  if (params.regime === 'float') {
    const moveWord =
      t1.exchangeChangePct > 0.2
        ? `deprecia ${formatSignedPt(t1.exchangeChangePct, 1)}%`
        : t1.exchangeChangePct < -0.2
          ? `aprecia ${formatSignedPt(t1.exchangeChangePct, 1)}%`
          : 'permanece estável';
    return {
      tone: 'accent',
      tag: '① Câmbio Flutuante + Capital Livre · Sacrifica Câmbio Fixo (A)',
      text: `Diante de uma paridade externa em ${formatPt(parityRatePct, 2)}% a.a., a taxa de câmbio absorve o choque (${moveWord} em T1), preservando 100% das reservas internacionais e a autonomia do Banco Central (juro em ${formatPt(t8.domesticRatePct, 2)}% em T8).`,
      meta: `Reservas: ${formatPt(t8.reservesIndex, 0)}`,
    };
  }

  if (params.regime === 'peg') {
    if (currencyCrisisRisk) {
      return {
        tone: 'danger',
        tag: '② Câmbio Fixo sob Ataque · Risco de Crise Cambial',
        text: `Para sustentar ΔE = 0,0% com capital livre, o Banco Central perde autonomia e precisa elevar o juro doméstico para ${formatPt(t8.domesticRatePct, 2)}% a.a. Mesmo assim, o prêmio de risco elevado drena as reservas de 100 para ${formatPt(t8.reservesIndex, 1)} em T8 — zona crítica de ruptura da âncora.`,
        meta: `Reservas T8: ${formatPt(t8.reservesIndex, 1)}`,
      };
    }

    const drainTone: RegimeTone = t8.reservesIndex < 85 ? 'warn' : 'info';
    return {
      tone: drainTone,
      tag: '② Câmbio Fixo + Capital Livre · Sacrifica Autonomia Monetária (C)',
      text: `A paridade fixa (ΔE = 0,0%) obriga o Banco Central a importar integralmente o juro externo ajustado pelo risco (${formatPt(t8.domesticRatePct, 2)}% a.a.). As reservas encerram T8 em ${formatPt(t8.reservesIndex, 1)} (base 100).`,
      meta: `Autonomia: 0%`,
    };
  }

  // Controls
  const severeLeakage = capitalLeakageLoss >= 18;
  return {
    tone: severeLeakage ? 'warn' : 'ok',
    tag: severeLeakage
      ? '③ Controles de Capital sob Pressão · Vazamento Crescente'
      : '③ Câmbio Fixo + Controles · Sacrifica Integração Financeira (B)',
    text: severeLeakage
      ? `Com o juro doméstico (${formatPt(t8.domesticRatePct, 2)}%) muito abaixo da paridade externa (${formatPt(parityRatePct, 2)}%), mesmo controles rigorosos sofrem evasão crescente: as reservas recuam para ${formatPt(t8.reservesIndex, 1)} enquanto o câmbio oscila ${formatSignedPt(t8.exchangeChangePct, 1)}%.`
      : `As barreiras ao fluxo financeiro permitem câmbio quase estável (${formatSignedPt(t8.exchangeChangePct, 1)}% em T8) e juro doméstico parcialmente independente (${formatPt(t8.domesticRatePct, 2)}% vs. paridade de ${formatPt(parityRatePct, 2)}%), com reservas em ${formatPt(t8.reservesIndex, 1)}.`,
    meta: `Vazamento: −${formatPt(capitalLeakageLoss, 1)} pts`,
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

const REGIME_GROUP_STYLE: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  gap: '8px',
  paddingBottom: '12px',
  borderBottom: '1px solid var(--line)',
};

const REGIME_LABEL_STYLE: CSSProperties = {
  fontSize: '0.84rem',
  fontWeight: 600,
  color: 'var(--ink)',
};

const REGIME_BTNS_STYLE: CSSProperties = {
  display: 'grid',
  gridTemplateColumns: 'repeat(auto-fit, minmax(176px, 1fr))',
  gap: '8px',
};

const LEGEND_ITEM_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: '6px',
  fontSize: '0.75rem',
  color: 'var(--ink)',
};

function OpenEconomyTrilemmaLab(props: OpenEconomyTrilemmaProps): JSX.Element {
  const initialState = useMemo<OpenEconomyTrilemmaProps>(
    () => ({
      regime: TRILEMMA_REGIMES.includes(props.regime)
        ? props.regime
        : DEFAULT_OPEN_ECONOMY_TRILEMMA_PROPS.regime,
      fedRateShock: clamp(
        props.fedRateShock ?? DEFAULT_OPEN_ECONOMY_TRILEMMA_PROPS.fedRateShock,
        -2,
        4,
      ),
      countryRiskPremium: clamp(
        props.countryRiskPremium ?? DEFAULT_OPEN_ECONOMY_TRILEMMA_PROPS.countryRiskPremium,
        0,
        8,
      ),
    }),
    [props.regime, props.fedRateShock, props.countryRiskPremium],
  );

  const [state, setState, resetState] =
    useSyncedProps<OpenEconomyTrilemmaProps>(initialState);

  const sim = useMemo(() => simulateOpenEconomyTrilemma(state), [state]);
  const banner = useMemo(() => getTrilemmaRegimeBanner(sim), [sim]);

  const activePresetId = useMemo<OpenEconomyPresetId | null>(() => {
    for (const preset of OPEN_ECONOMY_PRESETS) {
      const p = preset.params;
      if (
        p.regime === state.regime &&
        p.fedRateShock === state.fedRateShock &&
        p.countryRiskPremium === state.countryRiskPremium
      ) {
        return preset.id;
      }
    }
    return null;
  }, [state]);

  const isDefaultState =
    state.regime === initialState.regime &&
    state.fedRateShock === initialState.fedRateShock &&
    state.countryRiskPremium === initialState.countryRiskPremium;

  const handleSelectPreset = (presetId: string): void => {
    const found = OPEN_ECONOMY_PRESETS.find((item) => item.id === presetId);
    if (!found) return;
    setState({ ...found.params });
  };

  // Escalas dinâmicas para os 3 trilhos sincronizados do Painel 2
  const trackBounds = useMemo(() => {
    const fxVals = sim.series.map((p) => p.exchangeChangePct);
    const maxFx = Math.max(8, ...fxVals.map((v) => Math.abs(v)));
    const fxSpan = Math.ceil(maxFx / 5) * 5;

    const rateVals = [
      BASELINE_DOMESTIC_RATE,
      sim.parityRatePct,
      ...sim.series.map((p) => p.domesticRatePct),
    ];
    const maxRate = Math.max(10, Math.ceil((Math.max(...rateVals) + 1) / 2) * 2);

    const resVals = sim.series.map((p) => p.reservesIndex);
    const minRes = Math.min(40, Math.floor(Math.min(...resVals) / 10) * 10);
    const maxRes = Math.max(115, Math.ceil((Math.max(...resVals) + 5) / 10) * 10);

    return {
      fxDomain: [-fxSpan, fxSpan] as [number, number],
      rateDomain: [0, maxRate] as [number, number],
      resDomain: [minRes, maxRes] as [number, number],
    };
  }, [sim]);

  const reservesTone =
    sim.t8.reservesIndex < 55
      ? 'danger'
      : sim.t8.reservesIndex < 85
        ? 'warn'
        : 'ok';

  return (
    <LabShell
      ariaLabel="Laboratório interativo do Trilema da Economia Aberta de Mundell–Fleming"
      title="Laboratório do Trilema da Economia Aberta (Mundell–Fleming)"
      subtitle="Alterne entre os três vértices possíveis do Trilema e aplique choques de juros externos e risco país para observar como o ajuste recai sobre o câmbio, os juros domésticos ou as reservas internacionais."
      presets={OPEN_ECONOMY_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          <strong>Modelo transparente (Paridade Descoberta de Juros — UIP):</strong> equilíbrio
          inicial em <code>i*₀ = 3,0%</code>, <code>ρ₀ = 1,5%</code> e <code>i₀ = 4,5%</code>;
          taxa de paridade pós-choque <code>i_par = i*₀ + Δi* + ρ</code>. Sob câmbio flutuante,{' '}
          <code>E</code> absorve o choque e preserva reservas e autonomia; sob âncora fixa com
          capital livre, <code>i</code> acompanha <code>i_par</code> e reservas absorvem o estresse;
          sob controles de capital, a autonomia parcial cobra integração financeira e sofre
          vazamento crescente se <code>i_par − i</code> ficar elevado.
        </>
      }
    >
      <RegimeBanner tone={banner.tone} tag={banner.tag} meta={banner.meta}>
        {banner.text}
      </RegimeBanner>

      {/* Seletor de regime com rótulos exatos alinhados ao cap12.yaml (>= 44px) */}
      <div style={REGIME_GROUP_STYLE} role="group" aria-label="Regime cambial e de capitais">
        <span style={REGIME_LABEL_STYLE}>Regime cambial e de capitais</span>
        <div style={REGIME_BTNS_STYLE}>
          {REGIME_OPTIONS.map((opt) => {
            const active = state.regime === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                className="wlab-preset-btn"
                aria-pressed={active}
                style={{ minHeight: '44px', padding: '8px 12px' }}
                onClick={() => setState((prev) => ({ ...prev, regime: opt.id }))}
              >
                {opt.buttonLabel}
              </button>
            );
          })}
        </div>
      </div>

      {/* 2 sliders com rótulos exatos alinhados ao cap12.yaml */}
      <ControlsGrid cols={2}>
        <ParamSlider
          label="Choque de juros no exterior (p.p.)"
          value={state.fedRateShock}
          min={-2}
          max={4}
          step={0.25}
          formatValue={(v) => `${formatSignedPt(v, 2)} p.p.`}
          showBounds
          hint="Variação Δi* na taxa básica dos EUA (Fed Funds) frente ao patamar inicial de 3,0%."
          onChange={(next) => setState((prev) => ({ ...prev, fedRateShock: next }))}
        />
        <ParamSlider
          label="Prêmio de risco país (% a.a.)"
          value={state.countryRiskPremium}
          min={0}
          max={8}
          step={0.25}
          formatValue={(v) => `${formatPt(v, 2)}%`}
          showBounds
          hint="Spread soberano ρ exigido por investidores internacionais (base inicial: 1,5%)."
          onChange={(next) => setState((prev) => ({ ...prev, countryRiskPremium: next }))}
        />
      </ControlsGrid>

      {/* 4 KPIs em tempo real */}
      <KpiStrip ariaLabel="Indicadores do ajuste externo em 8 trimestres">
        <KpiCard
          label="Câmbio em T8 (ΔE)"
          value={`${formatSignedPt(sim.t8.exchangeChangePct, 1)}%`}
          sublabel={
            state.regime === 'peg'
              ? 'Paridade travada em 0,0%'
              : `Pico T1: ${formatSignedPt(sim.t1.exchangeChangePct, 1)}%`
          }
          tone={state.regime === 'float' ? 'accent' : 'neutral'}
        />
        <KpiCard
          label="Juro Doméstico (T8)"
          value={`${formatPt(sim.t8.domesticRatePct, 2)}%`}
          sublabel={`Paridade externa: ${formatPt(sim.parityRatePct, 2)}%`}
          tone={state.regime === 'peg' && sim.parityRatePct >= 8 ? 'warn' : 'accent'}
        />
        <KpiCard
          label="Reservas em T8"
          value={formatPt(sim.t8.reservesIndex, 1)}
          sublabel={
            sim.currencyCrisisRisk
              ? 'Alerta: drenagem crítica (< 55)'
              : 'Índice base T0 = 100'
          }
          tone={reservesTone}
        />
        <KpiCard
          label="Autonomia Monetária"
          value={`${formatPt(sim.autonomyScorePct, 0)}%`}
          sublabel={`Sacrifica: ${sim.regimeMeta.sacrificedVertex}`}
          tone={
            sim.autonomyScorePct === 100
              ? 'ok'
              : sim.autonomyScorePct > 0
                ? 'info'
                : 'danger'
          }
        />
      </KpiStrip>

      {/* Painel 1: Triângulo Interativo do Trilema */}
      <VizPanel
        title="1. Triângulo Interativo do Trilema de Mundell–Fleming"
        subtitle={`Lado ativo: ${sim.regimeMeta.activeEdge} · Exemplos: ${sim.regimeMeta.examples}`}
        caption="O lado em destaque reúne os dois objetivos alcançados pelo regime escolhido; o vértice oposto marcado com ✕ é inevitavelmente sacrificado."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 248"
          role="img"
          aria-label={`Triângulo do Trilema destacando o regime ativo ${sim.regimeMeta.buttonLabel} (${sim.regimeMeta.activeEdge}) e marcando como sacrificado o vértice ${sim.regimeMeta.sacrificedLabel}.`}
        >
          {(() => {
            const pA = { x: 270, y: 50 };
            const pB = { x: 146, y: 204 };
            const pC = { x: 394, y: 204 };

            const isFloat = state.regime === 'float';
            const isPeg = state.regime === 'peg';
            const isControls = state.regime === 'controls';

            const sacA = sim.regimeMeta.sacrificedVertex === 'A';
            const sacB = sim.regimeMeta.sacrificedVertex === 'B';
            const sacC = sim.regimeMeta.sacrificedVertex === 'C';

            return (
              <g>
                {/* Preenchimento sutil do triângulo */}
                <polygon
                  points={`${pA.x},${pA.y} ${pB.x},${pB.y} ${pC.x},${pC.y}`}
                  fill={SVG_TOKENS.surface}
                  fillOpacity={0.65}
                />

                {/* Lado ② A–B (Peg) */}
                <line
                  x1={pA.x}
                  y1={pA.y}
                  x2={pB.x}
                  y2={pB.y}
                  stroke={isPeg ? CHART_COLORS[1] : SVG_TOKENS.borderStrong}
                  strokeWidth={isPeg ? 4.2 : 1.5}
                  strokeDasharray={isPeg ? undefined : '5 4'}
                  strokeOpacity={isPeg ? 1 : 0.45}
                  strokeLinecap="round"
                />

                {/* Lado ③ A–C (Controls) */}
                <line
                  x1={pA.x}
                  y1={pA.y}
                  x2={pC.x}
                  y2={pC.y}
                  stroke={isControls ? CHART_COLORS[2] : SVG_TOKENS.borderStrong}
                  strokeWidth={isControls ? 4.2 : 1.5}
                  strokeDasharray={isControls ? undefined : '5 4'}
                  strokeOpacity={isControls ? 1 : 0.45}
                  strokeLinecap="round"
                />

                {/* Lado ① B–C (Float) */}
                <line
                  x1={pB.x}
                  y1={pB.y}
                  x2={pC.x}
                  y2={pC.y}
                  stroke={isFloat ? CHART_COLORS[0] : SVG_TOKENS.borderStrong}
                  strokeWidth={isFloat ? 4.2 : 1.5}
                  strokeDasharray={isFloat ? undefined : '5 4'}
                  strokeOpacity={isFloat ? 1 : 0.45}
                  strokeLinecap="round"
                />

                {/* Badge central do regime ativo */}
                <rect
                  x={214}
                  y={142}
                  width={112}
                  height={40}
                  rx={7}
                  fill={SVG_TOKENS.paper}
                  stroke={sim.regimeMeta.color}
                  strokeWidth={1.4}
                />
                <text
                  x={270}
                  y={158}
                  textAnchor="middle"
                  fill={sim.regimeMeta.color}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {sim.regimeMeta.shortTag} ATIVO
                </text>
                <text
                  x={270}
                  y={173}
                  textAnchor="middle"
                  fill={SVG_TOKENS.muted}
                  fontSize={10}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  Sacrifica vértice {sim.regimeMeta.sacrificedVertex}
                </text>

                {/* Badges ① ② ③ nos pontos médios dos lados */}
                <circle
                  cx={208}
                  cy={127}
                  r={11}
                  fill={isPeg ? CHART_COLORS[1] : SVG_TOKENS.paper}
                  stroke={isPeg ? CHART_COLORS[1] : SVG_TOKENS.borderStrong}
                  strokeWidth={1.8}
                />
                <text
                  x={208}
                  y={131}
                  textAnchor="middle"
                  fill={isPeg ? SVG_TOKENS.paper : SVG_TOKENS.muted}
                  fontSize={11}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  2
                </text>

                <circle
                  cx={332}
                  cy={127}
                  r={11}
                  fill={isControls ? CHART_COLORS[2] : SVG_TOKENS.paper}
                  stroke={isControls ? CHART_COLORS[2] : SVG_TOKENS.borderStrong}
                  strokeWidth={1.8}
                />
                <text
                  x={332}
                  y={131}
                  textAnchor="middle"
                  fill={isControls ? SVG_TOKENS.paper : SVG_TOKENS.muted}
                  fontSize={11}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  3
                </text>

                <circle
                  cx={270}
                  cy={204}
                  r={11}
                  fill={isFloat ? CHART_COLORS[0] : SVG_TOKENS.paper}
                  stroke={isFloat ? CHART_COLORS[0] : SVG_TOKENS.borderStrong}
                  strokeWidth={1.8}
                />
                <text
                  x={270}
                  y={208}
                  textAnchor="middle"
                  fill={isFloat ? SVG_TOKENS.paper : SVG_TOKENS.muted}
                  fontSize={11}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  1
                </text>

                {/* Vértice A (Topo) */}
                <g transform="translate(174, 8)">
                  <rect
                    x={0}
                    y={0}
                    width={192}
                    height={38}
                    rx={7}
                    fill={SVG_TOKENS.paper}
                    stroke={sacA ? SVG_TOKENS.danger : sim.regimeMeta.color}
                    strokeWidth={sacA ? 1.6 : 1.8}
                    strokeDasharray={sacA ? '4 3' : undefined}
                  />
                  <text
                    x={96}
                    y={16}
                    textAnchor="middle"
                    fill={sacA ? SVG_TOKENS.danger : SVG_TOKENS.ink}
                    fontSize={11}
                    fontWeight={700}
                    fontFamily={SVG_TOKENS.fontSans}
                  >
                    A · Taxa de Câmbio Fixa
                  </text>
                  <text
                    x={96}
                    y={30}
                    textAnchor="middle"
                    fill={sacA ? SVG_TOKENS.danger : SVG_TOKENS.muted}
                    fontSize={10}
                    fontWeight={sacA ? 700 : 500}
                    fontFamily={SVG_TOKENS.fontMono}
                  >
                    {sacA ? '✕ SACRIFICADO' : '✓ MANTIDO'}
                  </text>
                </g>

                {/* Vértice B (Base Esquerda) */}
                <g transform="translate(8, 174)">
                  <rect
                    x={0}
                    y={0}
                    width={130}
                    height={56}
                    rx={7}
                    fill={SVG_TOKENS.paper}
                    stroke={sacB ? SVG_TOKENS.danger : sim.regimeMeta.color}
                    strokeWidth={sacB ? 1.6 : 1.8}
                    strokeDasharray={sacB ? '4 3' : undefined}
                  />
                  <text
                    x={65}
                    y={17}
                    textAnchor="middle"
                    fill={sacB ? SVG_TOKENS.danger : SVG_TOKENS.ink}
                    fontSize={10.8}
                    fontWeight={700}
                    fontFamily={SVG_TOKENS.fontSans}
                  >
                    B · Livre Mobilidade
                  </text>
                  <text
                    x={65}
                    y={31}
                    textAnchor="middle"
                    fill={sacB ? SVG_TOKENS.danger : SVG_TOKENS.ink}
                    fontSize={10.8}
                    fontWeight={700}
                    fontFamily={SVG_TOKENS.fontSans}
                  >
                    de Capitais
                  </text>
                  <text
                    x={65}
                    y={47}
                    textAnchor="middle"
                    fill={sacB ? SVG_TOKENS.danger : SVG_TOKENS.muted}
                    fontSize={10}
                    fontWeight={sacB ? 700 : 500}
                    fontFamily={SVG_TOKENS.fontMono}
                  >
                    {sacB ? '✕ SACRIFICADO' : '✓ MANTIDO'}
                  </text>
                </g>

                {/* Vértice C (Base Direita) */}
                <g transform="translate(402, 174)">
                  <rect
                    x={0}
                    y={0}
                    width={130}
                    height={56}
                    rx={7}
                    fill={SVG_TOKENS.paper}
                    stroke={sacC ? SVG_TOKENS.danger : sim.regimeMeta.color}
                    strokeWidth={sacC ? 1.6 : 1.8}
                    strokeDasharray={sacC ? '4 3' : undefined}
                  />
                  <text
                    x={65}
                    y={17}
                    textAnchor="middle"
                    fill={sacC ? SVG_TOKENS.danger : SVG_TOKENS.ink}
                    fontSize={10.8}
                    fontWeight={700}
                    fontFamily={SVG_TOKENS.fontSans}
                  >
                    C · Política Monetária
                  </text>
                  <text
                    x={65}
                    y={31}
                    textAnchor="middle"
                    fill={sacC ? SVG_TOKENS.danger : SVG_TOKENS.ink}
                    fontSize={10.8}
                    fontWeight={700}
                    fontFamily={SVG_TOKENS.fontSans}
                  >
                    Independente
                  </text>
                  <text
                    x={65}
                    y={47}
                    textAnchor="middle"
                    fill={sacC ? SVG_TOKENS.danger : SVG_TOKENS.muted}
                    fontSize={10}
                    fontWeight={sacC ? 700 : 500}
                    fontFamily={SVG_TOKENS.fontMono}
                  >
                    {sacC ? '✕ SACRIFICADO' : '✓ MANTIDO'}
                  </text>
                </g>

                {/* Pontos dos 3 vértices */}
                <circle
                  cx={pA.x}
                  cy={pA.y}
                  r={4.5}
                  fill={sacA ? SVG_TOKENS.danger : sim.regimeMeta.color}
                  stroke={SVG_TOKENS.paper}
                  strokeWidth={1.5}
                />
                <circle
                  cx={pB.x}
                  cy={pB.y}
                  r={4.5}
                  fill={sacB ? SVG_TOKENS.danger : sim.regimeMeta.color}
                  stroke={SVG_TOKENS.paper}
                  strokeWidth={1.5}
                />
                <circle
                  cx={pC.x}
                  cy={pC.y}
                  r={4.5}
                  fill={sacC ? SVG_TOKENS.danger : sim.regimeMeta.color}
                  stroke={SVG_TOKENS.paper}
                  strokeWidth={1.5}
                />
              </g>
            );
          })()}
        </svg>
      </VizPanel>

      {/* Painel 2: Respostas sincronizadas em 8 trimestres (Câmbio, Juro, Reservas) */}
      <VizPanel
        title="2. Respostas em 8 Trimestres: Câmbio (ΔE), Juro Doméstico (i) e Reservas"
        subtitle="Eixo horizontal sincronizado de T0 (pré-choque) a T8"
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true">
                <line x1="1" y1="6" x2="19" y2="6" stroke={CHART_COLORS[0]} strokeWidth="2.3" />
                <circle cx="10" cy="6" r="2.8" fill={CHART_COLORS[0]} />
              </svg>
              Câmbio (ΔE, %)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true">
                <line x1="1" y1="6" x2="19" y2="6" stroke={CHART_COLORS[1]} strokeWidth="2.3" />
                <rect x="7.5" y="3.5" width="5" height="5" fill={CHART_COLORS[1]} />
              </svg>
              Juro doméstico i (%)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true">
                <line
                  x1="1"
                  y1="6"
                  x2="19"
                  y2="6"
                  stroke={CHART_COLORS[5]}
                  strokeWidth="1.8"
                  strokeDasharray={CHART_DASH_PATTERNS[1]}
                />
              </svg>
              Paridade (i* + Δi* + ρ)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true">
                <line x1="1" y1="6" x2="19" y2="6" stroke={CHART_COLORS[2]} strokeWidth="2.3" />
                <polygon points={buildDiamond(10, 6, 3.4)} fill={CHART_COLORS[2]} />
              </svg>
              Reservas (T0 = 100)
            </span>
          </>
        }
        caption="Compare as três faixas ao trocar o regime: o choque externo não desaparece — ele sempre se manifesta em depreciação cambial, alta forçada dos juros ou perda de reservas."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 318"
          role="img"
          aria-label={`Três painéis sincronizados de T0 a T8 sob ${sim.regimeMeta.buttonLabel}: câmbio varia ${formatSignedPt(sim.t8.exchangeChangePct, 1)}% em T8; juro doméstico termina em ${formatPt(sim.t8.domesticRatePct, 2)}% frente à paridade de ${formatPt(sim.parityRatePct, 2)}%; reservas terminam em ${formatPt(sim.t8.reservesIndex, 1)} (base 100).`}
        >
          {(() => {
            const left = 64;
            const right = 476;
            const plotW = right - left;
            const xScale = (q: number): number =>
              left + (q / TRILEMMA_HORIZON_QUARTERS) * plotW;

            const tracks = [
              {
                top: 22,
                bottom: 92,
                title: 'Câmbio nominal (ΔE, % vs. T0 · + = depreciação)',
                domain: trackBounds.fxDomain,
              },
              {
                top: 120,
                bottom: 190,
                title: 'Juro doméstico i (% a.a.) vs. paridade externa (tracejada)',
                domain: trackBounds.rateDomain,
              },
              {
                top: 218,
                bottom: 288,
                title: 'Reservas internacionais (índice, T0 = 100)',
                domain: trackBounds.resDomain,
              },
            ] as const;

            const makeY = (top: number, bottom: number, domain: readonly [number, number]) => {
              const [dMin, dMax] = domain;
              const span = Math.max(1e-6, dMax - dMin);
              return (v: number): number => bottom - ((v - dMin) / span) * (bottom - top);
            };

            const yFx = makeY(tracks[0].top, tracks[0].bottom, tracks[0].domain);
            const yRate = makeY(tracks[1].top, tracks[1].bottom, tracks[1].domain);
            const yRes = makeY(tracks[2].top, tracks[2].bottom, tracks[2].domain);

            const fxPts = sim.series.map((p) => ({ x: xScale(p.quarter), y: yFx(p.exchangeChangePct), raw: p }));
            const ratePts = sim.series.map((p) => ({ x: xScale(p.quarter), y: yRate(p.domesticRatePct), raw: p }));
            const parPts = sim.series.map((p) => ({ x: xScale(p.quarter), y: yRate(p.parityRatePct), raw: p }));
            const resPts = sim.series.map((p) => ({ x: xScale(p.quarter), y: yRes(p.reservesIndex), raw: p }));

            const resColor = sim.t8.reservesIndex < 65 ? CHART_COLORS[3] : CHART_COLORS[2];

            return (
              <g>
                {/* Linhas verticais compartilhadas de T0, T2, T4, T6, T8 */}
                {[0, 2, 4, 6, 8].map((q) => {
                  const x = xScale(q);
                  return (
                    <g key={`x-grid-${q}`}>
                      <line
                        x1={x}
                        x2={x}
                        y1={tracks[0].top}
                        y2={tracks[2].bottom}
                        stroke={SVG_TOKENS.line}
                        strokeWidth={1}
                        strokeDasharray="2 3"
                      />
                      <text
                        x={x}
                        y={308}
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

                {/* ================= TRILHO 1: CÂMBIO ================= */}
                <text
                  x={left}
                  y={tracks[0].top - 6}
                  fill={SVG_TOKENS.ink}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  {tracks[0].title}
                </text>
                <line x1={left} x2={left} y1={tracks[0].top} y2={tracks[0].bottom} stroke={SVG_TOKENS.borderStrong} strokeWidth={1.1} />
                <line x1={left} x2={right} y1={yFx(0)} y2={yFx(0)} stroke={SVG_TOKENS.borderStrong} strokeWidth={1.1} strokeDasharray="3 3" />
                <text x={left - 6} y={tracks[0].top + 4} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontFamily={SVG_TOKENS.fontMono}>
                  +{formatPt(tracks[0].domain[1], 0)}%
                </text>
                <text x={left - 6} y={yFx(0) + 3.5} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontFamily={SVG_TOKENS.fontMono}>
                  0%
                </text>
                <text x={left - 6} y={tracks[0].bottom} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontFamily={SVG_TOKENS.fontMono}>
                  {formatPt(tracks[0].domain[0], 0)}%
                </text>

                <path d={buildPath(fxPts)} fill="none" stroke={CHART_COLORS[0]} strokeWidth={2.5} />
                {fxPts.map((pt) => (
                  <circle
                    key={`fx-${pt.raw.quarter}`}
                    cx={pt.x}
                    cy={pt.y}
                    r={3.1}
                    fill={CHART_COLORS[0]}
                    stroke={SVG_TOKENS.paper}
                    strokeWidth={0.9}
                  />
                ))}
                <text
                  x={right + 6}
                  y={fxPts[fxPts.length - 1].y + 3.5}
                  fill={CHART_COLORS[0]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatSignedPt(sim.t8.exchangeChangePct, 1)}%
                </text>

                {/* ================= TRILHO 2: JURO DOMÉSTICO VS PARIDADE ================= */}
                <text
                  x={left}
                  y={tracks[1].top - 6}
                  fill={SVG_TOKENS.ink}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  {tracks[1].title}
                </text>
                <line x1={left} x2={left} y1={tracks[1].top} y2={tracks[1].bottom} stroke={SVG_TOKENS.borderStrong} strokeWidth={1.1} />
                <line x1={left} x2={right} y1={tracks[1].bottom} y2={tracks[1].bottom} stroke={SVG_TOKENS.line} strokeWidth={1} />
                <text x={left - 6} y={tracks[1].top + 4} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontFamily={SVG_TOKENS.fontMono}>
                  {formatPt(tracks[1].domain[1], 0)}%
                </text>
                <text x={left - 6} y={tracks[1].bottom} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontFamily={SVG_TOKENS.fontMono}>
                  0%
                </text>

                {/* Curva de paridade (tracejada) */}
                <path
                  d={buildPath(parPts)}
                  fill="none"
                  stroke={CHART_COLORS[5]}
                  strokeWidth={1.8}
                  strokeDasharray={CHART_DASH_PATTERNS[1]}
                />
                {/* Curva do juro doméstico */}
                <path d={buildPath(ratePts)} fill="none" stroke={CHART_COLORS[1]} strokeWidth={2.5} />
                {ratePts
                  .filter((_, idx) => idx % 2 === 0 || idx === 1)
                  .map((pt) => (
                    <rect
                      key={`rt-${pt.raw.quarter}`}
                      x={pt.x - 2.8}
                      y={pt.y - 2.8}
                      width={5.6}
                      height={5.6}
                      fill={CHART_COLORS[1]}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={0.9}
                    />
                  ))}
                {(() => {
                  const lastRate = ratePts[ratePts.length - 1];
                  const lastPar = parPts[parPts.length - 1];
                  const overlap = Math.abs(lastRate.y - lastPar.y) < 12;
                  return (
                    <>
                      <text
                        x={right + 6}
                        y={overlap ? lastRate.y + 4 : lastRate.y + 3.5}
                        fill={CHART_COLORS[1]}
                        fontSize={10.5}
                        fontWeight={700}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatPt(sim.t8.domesticRatePct, 1)}%
                      </text>
                      {!overlap && (
                        <text
                          x={right + 6}
                          y={lastPar.y + 3.5}
                          fill={CHART_COLORS[5]}
                          fontSize={10}
                          fontWeight={600}
                          fontFamily={SVG_TOKENS.fontMono}
                        >
                          {formatPt(sim.parityRatePct, 1)}%
                        </text>
                      )}
                    </>
                  );
                })()}

                {/* ================= TRILHO 3: RESERVAS INTERNACIONAIS ================= */}
                <text
                  x={left}
                  y={tracks[2].top - 6}
                  fill={SVG_TOKENS.ink}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  {tracks[2].title}
                </text>
                <line x1={left} x2={left} y1={tracks[2].top} y2={tracks[2].bottom} stroke={SVG_TOKENS.borderStrong} strokeWidth={1.1} />
                <line x1={left} x2={right} y1={tracks[2].bottom} y2={tracks[2].bottom} stroke={SVG_TOKENS.borderStrong} strokeWidth={1.1} />
                <line x1={left} x2={right} y1={yRes(100)} y2={yRes(100)} stroke={SVG_TOKENS.borderStrong} strokeWidth={1.1} strokeDasharray="3 3" />
                {tracks[2].domain[0] <= 55 && (
                  <line
                    x1={left}
                    x2={right}
                    y1={yRes(55)}
                    y2={yRes(55)}
                    stroke={SVG_TOKENS.danger}
                    strokeWidth={1.1}
                    strokeDasharray="2 3"
                    strokeOpacity={0.7}
                  />
                )}
                <text x={left - 6} y={yRes(100) + 3.5} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontFamily={SVG_TOKENS.fontMono}>
                  100
                </text>
                <text x={left - 6} y={tracks[2].bottom} textAnchor="end" fill={SVG_TOKENS.muted} fontSize={10} fontFamily={SVG_TOKENS.fontMono}>
                  {formatPt(tracks[2].domain[0], 0)}
                </text>

                <path d={buildPath(resPts)} fill="none" stroke={resColor} strokeWidth={2.5} />
                {resPts
                  .filter((_, idx) => idx % 2 === 0)
                  .map((pt) => (
                    <polygon
                      key={`res-${pt.raw.quarter}`}
                      points={buildDiamond(pt.x, pt.y, 3.6)}
                      fill={resColor}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={0.9}
                    />
                  ))}
                <text
                  x={right + 6}
                  y={resPts[resPts.length - 1].y + 3.5}
                  fill={resColor}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(sim.t8.reservesIndex, 1)}
                </text>
              </g>
            );
          })()}
        </svg>
      </VizPanel>
    </LabShell>
  );
}

export const openEconomyTrilemmaWidget: WidgetDefinition<OpenEconomyTrilemmaProps> = {
  id: 'open-economy-trilemma',
  bookSlug: 'macroeconomia-moeda',
  kind: 'interactive_lab',
  title: 'Simulador do Trilema da Economia Aberta (Mundell–Fleming)',
  propsSchema: openEconomyTrilemmaPropsSchema,
  defaultProps: DEFAULT_OPEN_ECONOMY_TRILEMMA_PROPS,
  Component: OpenEconomyTrilemmaLab,
};

export default openEconomyTrilemmaWidget;
