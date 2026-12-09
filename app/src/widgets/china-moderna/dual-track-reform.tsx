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

export const DUAL_TRACK_HORIZON_YEARS = 10;

export const DUAL_TRACK_PRESET_IDS = [
  'plano-rigido-1978',
  'preco-duplo-1985',
  'choque-subito-1988',
] as const;

export type DualTrackPresetId = (typeof DUAL_TRACK_PRESET_IDS)[number];

export const dualTrackReformPropsSchema = z
  .object({
    quotaShare: z.number().finite().min(0).max(100).default(60),
    marketFlexibility: z.number().finite().min(0).max(100).default(70),
    shockMode: z.boolean().default(false),
  })
  .strict();

export type DualTrackReformProps = z.infer<typeof dualTrackReformPropsSchema>;

export const DEFAULT_DUAL_TRACK_REFORM_PROPS: DualTrackReformProps = {
  quotaShare: 60,
  marketFlexibility: 70,
  shockMode: false,
};

export interface DualTrackPresetDefinition extends LabPresetItem {
  id: DualTrackPresetId;
  quotaShare: number;
  marketFlexibility: number;
  shockMode: boolean;
}

export const DUAL_TRACK_PRESETS: readonly DualTrackPresetDefinition[] = [
  {
    id: 'plano-rigido-1978',
    label: 'Plano rígido (1978)',
    title: 'Economia quase integralmente planejada: inflação oficial contida, baixo guandao e expansão industrial lenta',
    quotaShare: 95,
    marketFlexibility: 10,
    shockMode: false,
  },
  {
    id: 'preco-duplo-1985',
    label: 'Preço duplo (1985)',
    title: 'Cota estatal preservada com excedente livre na margem: forte expansão de oferta sem contração, mas pressão de arbitragem (guandao)',
    quotaShare: 60,
    marketFlexibility: 70,
    shockMode: false,
  },
  {
    id: 'choque-subito-1988',
    label: 'Choque súbito (1988)',
    title: 'Liberação instantânea de 100% dos preços sem amortecedor de cota: choque inflacionário e queda inicial da produção',
    quotaShare: 0,
    marketFlexibility: 100,
    shockMode: true,
  },
] as const;

export interface DualTrackYearPoint {
  year: number;
  /** Índice de Produção Industrial (base 100 em T0). */
  outputIndex: number;
  /** Inflação anual estimada (% a.a.). */
  inflationPct: number;
  /** Pressão estilizada de arbitragem oficial / guandao (0–100). */
  arbitragePressure: number;
  /** Parcela efetiva da produção ainda sob cota planejada (%). */
  effectiveQuotaPct: number;
}

export interface DualTrackSimulationSummary {
  finalOutput: number;
  minOutput: number;
  minOutputYear: number;
  peakInflation: number;
  peakInflationYear: number;
  finalInflation: number;
  peakArbitrage: number;
  peakArbitrageYear: number;
  finalArbitrage: number;
  finalQuotaPct: number;
}

export interface DualTrackSimulationResult {
  params: DualTrackReformProps;
  series: readonly DualTrackYearPoint[];
  summary: DualTrackSimulationSummary;
  referenceLabel: string;
  referenceParams: DualTrackReformProps;
  referenceSeries: readonly DualTrackYearPoint[];
  referenceSummary: DualTrackSimulationSummary;
}

const REFERENCE_SHOCK_PARAMS: DualTrackReformProps = {
  quotaShare: 0,
  marketFlexibility: 100,
  shockMode: true,
};

const REFERENCE_DUAL_TRACK_PARAMS: DualTrackReformProps = {
  quotaShare: 60,
  marketFlexibility: 70,
  shockMode: false,
};

function round1(value: number): number {
  return Math.round(value * 10) / 10;
}

/**
 * Modelo estilizado transparente da reforma de preço duplo (shuangguizhi),
 * inspirado em Weber (2021) e Naughton (2018).
 *
 * Projeta 10 anos (T0–T10) para:
 * - Índice de Produção Industrial (base 100 em T0);
 * - Inflação Anual Estimada (% a.a.);
 * - Pressão de Arbitragem (guandao, escala 0–100).
 */
export function simulateDualTrackTrajectory(
  rawParams: DualTrackReformProps,
): { series: DualTrackYearPoint[]; summary: DualTrackSimulationSummary } {
  const quotaShare = clamp(rawParams.quotaShare, 0, 100);
  const marketFlexibility = clamp(rawParams.marketFlexibility, 0, 100);
  const shockMode = Boolean(rawParams.shockMode);

  const q0 = shockMode ? 0 : quotaShare / 100;
  const f = shockMode ? 1 : marketFlexibility / 100;

  const series: DualTrackYearPoint[] = [];

  // T0: ponto inicial antes da transição (base 100)
  const initialArbitrage = shockMode
    ? 0
    : clamp(100 * 4 * q0 * (1 - q0) * Math.pow(f, 0.85) * 0.68, 0, 100);
  const initialInflation = shockMode
    ? 3.0
    : clamp(2.0 + 2.2 * f * (1 - q0 * 0.4), 0, 100);

  series.push({
    year: 0,
    outputIndex: 100,
    inflationPct: round1(initialInflation),
    arbitragePressure: round1(initialArbitrage),
    effectiveQuotaPct: round1(q0 * 100),
  });

  if (shockMode) {
    // Terapia de choque: liberação imediata de 100% dos preços sem cota amortecedora.
    // Produz contração em "curva J" (ruptura de cadeias estatais) e choque inflacionário agudo,
    // eliminando a arbitragem específica de preço duplo (q_t = 0).
    const shockOutputPath = [100, 81.5, 76.8, 80.4, 86.2, 93.1, 100.2, 107.4, 114.2, 120.5, 126.4];
    const shockInflationPath = [3.0, 46.5, 34.0, 22.8, 15.6, 11.4, 9.2, 8.1, 7.4, 6.9, 6.5];

    for (let t = 1; t <= DUAL_TRACK_HORIZON_YEARS; t += 1) {
      series.push({
        year: t,
        outputIndex: shockOutputPath[t],
        inflationPct: shockInflationPath[t],
        arbitragePressure: 0,
        effectiveQuotaPct: 0,
      });
    }
  } else {
    let output = 100;

    for (let t = 1; t <= DUAL_TRACK_HORIZON_YEARS; t += 1) {
      // A cota física absoluta é mantida (ou encolhe suavemente); logo a participação
      // da cota cai à medida que a economia "cresce para fora do plano" (Naughton 2018).
      const effectiveQ =
        q0 <= 0 ? 0 : q0 >= 1 ? 1 : clamp(q0 * Math.pow(100 / Math.max(output, 60), 0.88), 0, 1);

      // Pressão de arbitragem (guandao): exige simultaneamente fatia sob cota (q_t > 0),
      // canal livre de revenda (1 - q_t > 0) e liberdade de preços na margem (f > 0).
      // Pico natural nos anos iniciais/intermediários (t ~ 2–4), arrefecendo quando q_t cai.
      const overlap = 4 * effectiveQ * (1 - effectiveQ); // máximo em q = 0.5, zero em q = 0 ou 1
      const priceGapFactor = 0.45 + 0.55 * effectiveQ;
      const tensionWave = 0.88 + 0.24 * Math.exp(-Math.pow((t - 3) / 2.6, 2));
      const arbitrage = clamp(
        100 * overlap * Math.pow(f, 0.85) * (0.78 + 0.34 * priceGapFactor) * tensionWave,
        0,
        100,
      );

      // Fricção de desorganização quando quase não há cota amortecedora (q0 < 0.25) com alta flexibilidade
      const missingBuffer = Math.max(0, 0.25 - q0) / 0.25; // 1 quando q0 = 0; 0 quando q0 >= 0.25
      const disorganizationDrag =
        missingBuffer * f * 0.085 * Math.exp(-0.65 * (t - 1));

      // Crescimento anual: base vegetativa do plano + incentivo marginal de mercado.
      // Mesmo com cota intermediária, o excedente livre gera forte incentivo na margem.
      const basePlanGrowth = 0.021;
      const marginShare = 0.35 + 0.65 * (1 - effectiveQ);
      const marketIncentive = 0.088 * f * marginShare;
      // Pequeno arrasto de eficiência por arbitragem elevada (mantendo monotonicidade em f)
      const arbitrageDrag = 0.008 * (arbitrage / 100);
      // Desaceleração leve de maturação nos últimos anos
      const maturityFactor = 1 - 0.014 * Math.max(0, t - 5);

      const annualGrowth =
        (basePlanGrowth + marketIncentive - arbitrageDrag) * maturityFactor - disorganizationDrag;

      output = Math.max(40, output * (1 + annualGrowth));

      // Inflação anual estimada (%): base + ajuste de liberação inicial + aquecimento/guandao
      const baseInflation = 1.9;
      const liberalizationJump =
        missingBuffer * f * 20.0 * Math.exp(-0.48 * (t - 1));
      const demandOverheating =
        f * (1 - effectiveQ * 0.55) * 9.5 * Math.exp(-Math.pow((t - 3.2) / 3.1, 2));
      const guandaoPassThrough = 0.085 * arbitrage;
      const inflation = clamp(
        baseInflation + liberalizationJump + demandOverheating + guandaoPassThrough,
        0,
        100,
      );

      series.push({
        year: t,
        outputIndex: round1(output),
        inflationPct: round1(inflation),
        arbitragePressure: round1(arbitrage),
        effectiveQuotaPct: round1(effectiveQ * 100),
      });
    }
  }

  let minOutput = series[0].outputIndex;
  let minOutputYear = 0;
  let peakInflation = series[0].inflationPct;
  let peakInflationYear = 0;
  let peakArbitrage = series[0].arbitragePressure;
  let peakArbitrageYear = 0;

  for (const pt of series) {
    if (pt.outputIndex < minOutput) {
      minOutput = pt.outputIndex;
      minOutputYear = pt.year;
    }
    if (pt.inflationPct > peakInflation) {
      peakInflation = pt.inflationPct;
      peakInflationYear = pt.year;
    }
    if (pt.arbitragePressure > peakArbitrage) {
      peakArbitrage = pt.arbitragePressure;
      peakArbitrageYear = pt.year;
    }
  }

  const last = series[series.length - 1];

  return {
    series,
    summary: {
      finalOutput: last.outputIndex,
      minOutput,
      minOutputYear,
      peakInflation,
      peakInflationYear,
      finalInflation: last.inflationPct,
      peakArbitrage,
      peakArbitrageYear,
      finalArbitrage: last.arbitragePressure,
      finalQuotaPct: last.effectiveQuotaPct,
    },
  };
}

export function simulateDualTrackReform(
  params: DualTrackReformProps,
): DualTrackSimulationResult {
  const normalized: DualTrackReformProps = {
    quotaShare: clamp(params.quotaShare, 0, 100),
    marketFlexibility: clamp(params.marketFlexibility, 0, 100),
    shockMode: Boolean(params.shockMode),
  };

  const active = simulateDualTrackTrajectory(normalized);

  const referenceParams = normalized.shockMode
    ? REFERENCE_DUAL_TRACK_PARAMS
    : REFERENCE_SHOCK_PARAMS;
  const referenceLabel = normalized.shockMode
    ? 'Preço duplo (1985)'
    : 'Terapia de choque';

  const reference = simulateDualTrackTrajectory(referenceParams);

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
  sim: DualTrackSimulationResult,
): { tone: RegimeTone; tag: string; text: string; meta: string } {
  const { params, summary } = sim;

  if (params.shockMode) {
    return {
      tone: 'danger',
      tag: 'Terapia de choque',
      text: `A liberação instantânea de 100% dos preços extingue o diferencial de preço duplo (guandao = 0), mas rompe cadeias estatais: a produção recua para ${formatPt(summary.minOutput, 1)} em T${summary.minOutputYear} sob inflação de pico de ${formatPt(summary.peakInflation, 1)}%.`,
      meta: `T10: índice ${formatPt(summary.finalOutput, 1)}`,
    };
  }

  if (params.marketFlexibility <= 15 || params.quotaShare >= 90) {
    return {
      tone: 'info',
      tag: 'Plano central rígido',
      text: `Com pouca margem livre, a inflação oficial permanece baixa (${formatPt(summary.peakInflation, 1)}%) e há quase nenhuma arbitragem de dois preços, mas o crescimento industrial acumulado é lento (índice ${formatPt(summary.finalOutput, 1)} em T10).`,
      meta: `guandao máx.: ${formatPt(summary.peakArbitrage, 0)}/100`,
    };
  }

  if (summary.peakArbitrage >= 55) {
    return {
      tone: 'warn',
      tag: 'Preço duplo sob tensão de guandao',
      text: `O crescimento na margem evita contração e eleva a produção para ${formatPt(summary.finalOutput, 1)} em T10, reduzindo a fatia da cota para ${formatPt(summary.finalQuotaPct, 0)}%; porém, o amplo diferencial de preços alimenta arbitragem rentista (pico ${formatPt(summary.peakArbitrage, 0)}/100 em T${summary.peakArbitrageYear}) e inflação urbana.`,
      meta: `pico inflação: ${formatPt(summary.peakInflation, 1)}%`,
    };
  }

  if (params.quotaShare <= 15 && params.marketFlexibility >= 60) {
    return {
      tone: 'accent',
      tag: 'Abertura acelerada sem âncora forte',
      text: `Cota inicial muito estreita reduz o espaço de guandao (${formatPt(summary.peakArbitrage, 0)}/100), mas enfraquece o amortecedor produtivo inicial e eleva o repasse inflacionário na largada (${formatPt(summary.peakInflation, 1)}%).`,
      meta: `T10: índice ${formatPt(summary.finalOutput, 1)}`,
    };
  }

  return {
    tone: 'ok',
    tag: 'Transição gradual equilibrada',
    text: `O amortecedor de cota preserva o núcleo produtivo sem queda inicial, enquanto o mercado na margem puxa a oferta até o índice ${formatPt(summary.finalOutput, 1)} em T10 com pressão moderada de inflação e arbitragem.`,
    meta: `cota T10: ${formatPt(summary.finalQuotaPct, 0)}%`,
  };
}

function buildPolylinePath(
  points: readonly { x: number; y: number }[],
): string {
  return points
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`)
    .join(' ');
}

function buildDiamondPoints(cx: number, cy: number, r: number): string {
  return `${cx.toFixed(1)},${(cy - r).toFixed(1)} ${(cx + r).toFixed(1)},${cy.toFixed(1)} ${cx.toFixed(1)},${(cy + r).toFixed(1)} ${(cx - r).toFixed(1)},${cy.toFixed(1)}`;
}

const SHOCK_ROW_STYLE: CSSProperties = {
  display: 'flex',
  flexWrap: 'wrap',
  alignItems: 'center',
  justifyContent: 'space-between',
  gap: '10px 14px',
  paddingBottom: '12px',
  borderBottom: '1px solid var(--line)',
};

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
  marker: 'circle' | 'square' | 'diamond';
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

function DualTrackReformLab(props: DualTrackReformProps): JSX.Element {
  const initialState = useMemo<DualTrackReformProps>(
    () => ({
      quotaShare: clamp(props.quotaShare ?? DEFAULT_DUAL_TRACK_REFORM_PROPS.quotaShare, 0, 100),
      marketFlexibility: clamp(
        props.marketFlexibility ?? DEFAULT_DUAL_TRACK_REFORM_PROPS.marketFlexibility,
        0,
        100,
      ),
      shockMode: Boolean(props.shockMode ?? DEFAULT_DUAL_TRACK_REFORM_PROPS.shockMode),
    }),
    [props.quotaShare, props.marketFlexibility, props.shockMode],
  );

  const [state, setState, resetState] = useSyncedProps<DualTrackReformProps>(initialState);

  const sim = useMemo(() => simulateDualTrackReform(state), [state]);
  const regime = useMemo(() => getRegimeView(sim), [sim]);

  const activePresetId = useMemo<DualTrackPresetId | null>(() => {
    for (const preset of DUAL_TRACK_PRESETS) {
      if (
        preset.shockMode === state.shockMode &&
        (preset.shockMode ||
          (preset.quotaShare === state.quotaShare &&
            preset.marketFlexibility === state.marketFlexibility))
      ) {
        return preset.id;
      }
    }
    return null;
  }, [state]);

  const isDefaultState =
    state.quotaShare === initialState.quotaShare &&
    state.marketFlexibility === initialState.marketFlexibility &&
    state.shockMode === initialState.shockMode;

  const handleSelectPreset = (presetId: string): void => {
    const found = DUAL_TRACK_PRESETS.find((item) => item.id === presetId);
    if (!found) return;
    setState({
      quotaShare: found.quotaShare,
      marketFlexibility: found.marketFlexibility,
      shockMode: found.shockMode,
    });
  };

  const handleToggleShock = (): void => {
    setState((prev) => {
      if (!prev.shockMode) {
        return {
          ...prev,
          shockMode: true,
        };
      }
      return {
        quotaShare: prev.quotaShare === 0 ? DEFAULT_DUAL_TRACK_REFORM_PROPS.quotaShare : prev.quotaShare,
        marketFlexibility: prev.marketFlexibility,
        shockMode: false,
      };
    });
  };

  const outputMaxVal = useMemo(() => {
    let maxVal = 180;
    for (const pt of sim.series) {
      if (pt.outputIndex > maxVal) maxVal = pt.outputIndex;
    }
    for (const pt of sim.referenceSeries) {
      if (pt.outputIndex > maxVal) maxVal = pt.outputIndex;
    }
    // Mantém ticks estritamente equidistantes a partir de 60 (ex.: 60, 100, 140, 180, 220)
    const stepsAbove60 = Math.max(3, Math.ceil((maxVal + 8 - 60) / 40));
    return 60 + stepsAbove60 * 40;
  }, [sim]);

  const outputYDomain: readonly [number, number] = [60, outputMaxVal];
  const outputYTicks = useMemo(() => {
    const ticks: number[] = [];
    for (let v = 60; v <= outputMaxVal; v += 40) {
      ticks.push(v);
    }
    return ticks;
  }, [outputMaxVal]);

  const outputDiffVsRef = sim.summary.finalOutput - sim.referenceSummary.finalOutput;

  return (
    <LabShell
      ariaLabel="Laboratório interativo do Sistema de Preço Duplo (shuangguizhi)"
      title="Laboratório do Sistema de Preço Duplo (Shuangguizhi)"
      subtitle="Ajuste a fatia sob cota planejada, a liberdade de preços na margem e o modo terapia de choque para comparar produção industrial, inflação e arbitragem (guandao) em 10 anos."
      presets={DUAL_TRACK_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          <strong>Modelo estilizado de economia política</strong> inspirado em Weber (2021) e
          Naughton (2018): ilustra mecanismos causais (amortecedor de cota, crescimento na margem e
          arbitragem <em>guandao</em>), não séries estatísticas literais de um único ano.
        </>
      }
    >
      <RegimeBanner tone={regime.tone} tag={regime.tag} meta={regime.meta}>
        {regime.text}
      </RegimeBanner>

      {/* Interruptor explícito do Modo Terapia de Choque */}
      <div style={SHOCK_ROW_STYLE}>
        <div style={{ flex: '1 1 240px' }}>
          <div style={{ fontSize: '0.84rem', fontWeight: 700, color: 'var(--ink)' }}>
            Modo Terapia de Choque (liberação instantânea de 100% dos preços)
          </div>
          <div style={{ fontSize: '0.76rem', color: 'var(--muted)' }}>
            Quando ativo, elimina imediatamente toda a cota estatal em T1 sem amortecedor gradual.
          </div>
        </div>
        <button
          type="button"
          role="switch"
          aria-checked={state.shockMode}
          aria-pressed={state.shockMode}
          className="wlab-preset-btn"
          style={{
            minHeight: '44px',
            borderColor: state.shockMode ? 'var(--danger)' : undefined,
            backgroundColor: state.shockMode ? 'var(--danger)' : undefined,
            color: state.shockMode ? 'var(--paper)' : undefined,
          }}
          onClick={handleToggleShock}
        >
          {state.shockMode ? 'Ativo: choque súbito (100% livre)' : 'Desligado: transição gradual'}
        </button>
      </div>

      {/* Sliders de parâmetros do contrato */}
      <ControlsGrid cols={2}>
        <ParamSlider
          label="Cota planejada inicial (T0)"
          value={state.shockMode ? 0 : state.quotaShare}
          min={0}
          max={100}
          step={5}
          formatValue={(v) => `${formatPt(v, 0)}%`}
          showBounds
          disabled={state.shockMode}
          hint={
            state.shockMode
              ? 'Zerada instantaneamente pelo modo terapia de choque.'
              : 'Parcela da produção entregue ao Estado a preço administrado baixo.'
          }
          onChange={(next) => setState((prev) => ({ ...prev, quotaShare: next }))}
        />
        <ParamSlider
          label="Liberdade de preços na margem"
          value={state.shockMode ? 100 : state.marketFlexibility}
          min={0}
          max={100}
          step={5}
          formatValue={(v) => `${formatPt(v, 0)}%`}
          showBounds
          disabled={state.shockMode}
          hint={
            state.shockMode
              ? 'Fixada em 100% no modo terapia de choque.'
              : 'Grau de autonomia para vender o excedente acima da cota a preço de mercado.'
          }
          onChange={(next) => setState((prev) => ({ ...prev, marketFlexibility: next }))}
        />
      </ControlsGrid>

      {/* Indicadores-chave em tempo real */}
      <KpiStrip ariaLabel="Indicadores projetados do cenário selecionado" columns={4}>
        <KpiCard
          label="Produção em T10"
          value={formatPt(sim.summary.finalOutput, 1)}
          sublabel={`Base 100 · ${formatSignedPt(outputDiffVsRef, 1)} vs. ref.`}
          tone={sim.summary.minOutput < 95 ? 'danger' : sim.summary.finalOutput >= 170 ? 'ok' : 'accent'}
        />
        <KpiCard
          label="Pico de Inflação"
          value={`${formatPt(sim.summary.peakInflation, 1)}%`}
          sublabel={`Em T${sim.summary.peakInflationYear} · T10: ${formatPt(sim.summary.finalInflation, 1)}%`}
          tone={
            sim.summary.peakInflation >= 30
              ? 'danger'
              : sim.summary.peakInflation >= 12
                ? 'warn'
                : 'ok'
          }
        />
        <KpiCard
          label="Arbitragem (guandao)"
          value={`${formatPt(sim.summary.peakArbitrage, 0)}/100`}
          sublabel={`Pico T${sim.summary.peakArbitrageYear} · T10: ${formatPt(sim.summary.finalArbitrage, 0)}`}
          tone={
            sim.summary.peakArbitrage >= 55
              ? 'warn'
              : sim.summary.peakArbitrage === 0
                ? 'neutral'
                : 'info'
          }
        />
        <KpiCard
          label="Fatia sob Cota (T10)"
          value={`${formatPt(sim.summary.finalQuotaPct, 0)}%`}
          sublabel={
            state.shockMode
              ? 'Eliminada em T1'
              : `De ${formatPt(state.quotaShare, 0)}% em T0`
          }
          tone="accent"
        />
      </KpiStrip>

      {/* Painel 1: Índice de Produção Industrial */}
      <VizPanel
        title="1. Índice de Produção Industrial (T0–T10, base 100)"
        subtitle={`Cenário atual comparado à referência: ${sim.referenceLabel}`}
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch color={CHART_COLORS[0]} marker="circle" />
              Cenário atual
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch color={CHART_COLORS[5]} dash={CHART_DASH_PATTERNS[1]} marker="square" />
              Ref.: {sim.referenceLabel}
            </span>
          </>
        }
        caption="A linha horizontal pontilhada marca o nível inicial (100). No preço duplo, o setor livre expande na margem sem derrubar o núcleo estatal; no choque súbito, a ruptura de insumos provoca contração inicial."
      >
        <SvgPlotFrame
          ariaLabel={`Gráfico do Índice de Produção Industrial de T0 a T10. Cenário atual termina em ${formatPt(sim.summary.finalOutput, 1)} contra ${formatPt(sim.referenceSummary.finalOutput, 1)} da referência ${sim.referenceLabel}.`}
          width={540}
          height={236}
          margin={{ top: 18, right: 54, bottom: 40, left: 52 }}
          xDomain={[0, DUAL_TRACK_HORIZON_YEARS]}
          yDomain={outputYDomain}
          xTicks={[0, 2, 4, 6, 8, 10]}
          yTicks={outputYTicks}
          formatXTick={(v) => `T${Math.round(v)}`}
          formatYTick={(v) => formatPt(v, 0)}
          xLabel="Anos de transição"
          yLabel="Índice (T0 = 100)"
          showZeroLines={false}
        >
          {({ innerWidth, xScale, yScale }) => {
            const activePts = sim.series.map((p) => ({
              x: xScale(p.year),
              y: yScale(p.outputIndex),
              raw: p,
            }));
            const refPts = sim.referenceSeries.map((p) => ({
              x: xScale(p.year),
              y: yScale(p.outputIndex),
              raw: p,
            }));
            const y100 = yScale(100);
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
                {/* Linha de base 100 */}
                <line
                  x1={0}
                  x2={innerWidth}
                  y1={y100}
                  y2={y100}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth={1.1}
                  strokeDasharray="3 3"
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
                  .filter((_, idx) => idx % 2 === 0 || idx === 1)
                  .map((pt) => (
                    <rect
                      key={`ref-out-${pt.raw.year}`}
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
                  .filter((_, idx) => idx % 2 === 0 || idx === 1)
                  .map((pt) => (
                    <circle
                      key={`act-out-${pt.raw.year}`}
                      cx={pt.x}
                      cy={pt.y}
                      r={3.5}
                      fill={CHART_COLORS[0]}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={1.1}
                    />
                  ))}

                {/* Rótulos diretos em T10 */}
                <text
                  x={lastActive.x + 6}
                  y={activeLabelY}
                  fill={CHART_COLORS[0]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(lastActive.raw.outputIndex, 0)}
                </text>
                <text
                  x={lastRef.x + 6}
                  y={refLabelY}
                  fill={CHART_COLORS[5]}
                  fontSize={10.5}
                  fontWeight={600}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(lastRef.raw.outputIndex, 0)}
                </text>
              </g>
            );
          }}
        </SvgPlotFrame>
      </VizPanel>

      {/* Painel 2: Inflação Anual (%) e Pressão de Arbitragem (guandao, 0–100) */}
      <VizPanel
        title="2. Tensões da Transição: Inflação Anual (%) e Arbitragem (guandao, 0–100)"
        subtitle="Mesma escala 0–100 para contrastar o dilema político entre choque inflacionário e renda de arbitragem"
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch color={CHART_COLORS[1]} marker="diamond" />
              Arbitragem guandao (0–100)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch color={CHART_COLORS[3]} dash={CHART_DASH_PATTERNS[1]} marker="circle" />
              Inflação anual (%)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendSwatch color={CHART_COLORS[5]} dash={CHART_DASH_PATTERNS[2]} marker="square" />
              Inflação ref. ({sim.referenceLabel})
            </span>
          </>
        }
        caption="Observe o dilema central da década de 1980: reduzir a cota bruscamente elimina o guandao mas dispara a inflação; manter cota intermediária com preços livres na margem expande a oferta mas gera forte incentivo à arbitragem oficial até a economia crescer para fora do plano."
      >
        <SvgPlotFrame
          ariaLabel={`Gráfico de inflação anual e arbitragem guandao de T0 a T10. Pico de inflação ${formatPt(sim.summary.peakInflation, 1)}% e pico de arbitragem ${formatPt(sim.summary.peakArbitrage, 0)} em 100.`}
          width={540}
          height={232}
          margin={{ top: 18, right: 54, bottom: 40, left: 52 }}
          xDomain={[0, DUAL_TRACK_HORIZON_YEARS]}
          yDomain={[0, 100]}
          xTicks={[0, 2, 4, 6, 8, 10]}
          yTicks={[0, 25, 50, 75, 100]}
          formatXTick={(v) => `T${Math.round(v)}`}
          formatYTick={(v) => formatPt(v, 0)}
          xLabel="Anos de transição"
          yLabel="Escala 0–100 (% / índice)"
          showZeroLines={false}
        >
          {({ xScale, yScale }) => {
            const arbPts = sim.series.map((p) => ({
              x: xScale(p.year),
              y: yScale(p.arbitragePressure),
              raw: p,
            }));
            const infPts = sim.series.map((p) => ({
              x: xScale(p.year),
              y: yScale(p.inflationPct),
              raw: p,
            }));
            const refInfPts = sim.referenceSeries.map((p) => ({
              x: xScale(p.year),
              y: yScale(p.inflationPct),
              raw: p,
            }));

            const lastArb = arbPts[arbPts.length - 1];
            const lastInf = infPts[infPts.length - 1];
            const closeEnds = Math.abs(lastArb.y - lastInf.y) < 13;
            const arbEndY = closeEnds
              ? lastArb.y <= lastInf.y
                ? lastArb.y - 6
                : lastArb.y + 8
              : lastArb.y + 3.5;
            const infEndY = closeEnds
              ? lastInf.y < lastArb.y
                ? lastInf.y - 6
                : lastInf.y + 8
              : lastInf.y + 3.5;

            return (
              <g>
                {/* Inflação da referência (pontilhada + quadrados) */}
                <path
                  d={buildPolylinePath(refInfPts)}
                  fill="none"
                  stroke={CHART_COLORS[5]}
                  strokeWidth={1.8}
                  strokeDasharray={CHART_DASH_PATTERNS[2]}
                />
                {refInfPts
                  .filter((_, idx) => idx === 1 || idx % 3 === 0 || idx === 10)
                  .map((pt) => (
                    <rect
                      key={`ref-inf-${pt.raw.year}`}
                      x={pt.x - 2.4}
                      y={pt.y - 2.4}
                      width={4.8}
                      height={4.8}
                      fill={CHART_COLORS[5]}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={0.8}
                    />
                  ))}

                {/* Inflação do cenário atual (tracejada + círculos) */}
                <path
                  d={buildPolylinePath(infPts)}
                  fill="none"
                  stroke={CHART_COLORS[3]}
                  strokeWidth={2.4}
                  strokeDasharray={CHART_DASH_PATTERNS[1]}
                />
                {infPts
                  .filter((_, idx) => idx % 2 === 0 || idx === 1)
                  .map((pt) => (
                    <circle
                      key={`inf-${pt.raw.year}`}
                      cx={pt.x}
                      cy={pt.y}
                      r={3.2}
                      fill={CHART_COLORS[3]}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={1}
                    />
                  ))}

                {/* Pressão de arbitragem guandao (sólida + losangos) */}
                <path
                  d={buildPolylinePath(arbPts)}
                  fill="none"
                  stroke={CHART_COLORS[1]}
                  strokeWidth={2.5}
                />
                {arbPts
                  .filter((_, idx) => idx % 2 === 0 || idx === 3)
                  .map((pt) => (
                    <polygon
                      key={`arb-${pt.raw.year}`}
                      points={buildDiamondPoints(pt.x, pt.y, 4)}
                      fill={CHART_COLORS[1]}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={1}
                    />
                  ))}

                {/* Rótulos diretos em T10 */}
                <text
                  x={lastArb.x + 6}
                  y={arbEndY}
                  fill={CHART_COLORS[1]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(lastArb.raw.arbitragePressure, 0)}
                </text>
                <text
                  x={lastInf.x + 6}
                  y={infEndY}
                  fill={CHART_COLORS[3]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(lastInf.raw.inflationPct, 1)}%
                </text>
              </g>
            );
          }}
        </SvgPlotFrame>
      </VizPanel>
    </LabShell>
  );
}

export const dualTrackReformWidget: WidgetDefinition<DualTrackReformProps> = {
  id: 'dual-track-reform',
  bookSlug: 'china-moderna',
  kind: 'interactive_lab',
  title: 'Simulador do Sistema de Preço Duplo (Shuangguizhi)',
  propsSchema: dualTrackReformPropsSchema,
  defaultProps: DEFAULT_DUAL_TRACK_REFORM_PROPS,
  Component: DualTrackReformLab,
};

export default dualTrackReformWidget;
