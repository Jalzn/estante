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

export const DEBT_HORIZON_YEARS = 15;

export const DEBT_DYNAMICS_PRESET_IDS = [
  'brasil-juro-real-alto',
  'eua-r-menor-g-2015',
  'ajuste-fiscal-gradual',
] as const;

export type DebtDynamicsPresetId = (typeof DEBT_DYNAMICS_PRESET_IDS)[number];

export const debtDynamicsLabPropsSchema = z
  .object({
    initialDebtGdp: z.number().finite().min(20).max(150).default(75),
    realRate: z.number().finite().min(-2).max(12).default(6.0),
    realGrowth: z.number().finite().min(-2).max(8).default(2.0),
    primaryBalance: z.number().finite().min(-5).max(5).default(0.5),
  })
  .strict();

export type DebtDynamicsLabProps = z.infer<typeof debtDynamicsLabPropsSchema>;

export const DEFAULT_DEBT_DYNAMICS_PROPS: DebtDynamicsLabProps = {
  initialDebtGdp: 75,
  realRate: 6.0,
  realGrowth: 2.0,
  primaryBalance: 0.5,
};

export interface DebtDynamicsPreset extends LabPresetItem {
  id: DebtDynamicsPresetId;
  params: DebtDynamicsLabProps;
}

export const DEBT_DYNAMICS_PRESETS: readonly DebtDynamicsPreset[] = [
  {
    id: 'brasil-juro-real-alto',
    label: 'Brasil juro real alto',
    title:
      'Juro real de 6,0% acima do crescimento de 2,0% (r − g = +4,0 p.p.): superávit de 0,5% fica aquém de s* e a dívida sobe de 75% para mais de 115% do PIB em 15 anos',
    params: {
      initialDebtGdp: 75,
      realRate: 6.0,
      realGrowth: 2.0,
      primaryBalance: 0.5,
    },
  },
  {
    id: 'eua-r-menor-g-2015',
    label: 'EUA r < g (2015)',
    title:
      'Com juro real (1,0%) abaixo do crescimento do PIB (2,5%), a dívida cai ao longo de 15 anos mesmo com déficit primário moderado de −1,0% do PIB',
    params: {
      initialDebtGdp: 100,
      realRate: 1.0,
      realGrowth: 2.5,
      primaryBalance: -1.0,
    },
  },
  {
    id: 'ajuste-fiscal-gradual',
    label: 'Ajuste fiscal gradual',
    title:
      'Com juro real em 5,0%, crescimento em 2,5% e superávit primário de 2,0% do PIB, a dívida praticamente estabiliza e recua gradualmente abaixo de 75% do PIB',
    params: {
      initialDebtGdp: 75,
      realRate: 5.0,
      realGrowth: 2.5,
      primaryBalance: 2.0,
    },
  },
] as const;

export interface DebtYearPoint {
  year: number;
  /** Razão dívida/PIB no ano t (% do PIB, limitada inferiormente em 0). */
  debtGdp: number;
  /** Razão dívida/PIB de referência estabilizada (s = s*). */
  stabilizedDebtGdp: number;
  /** Variação em relação ao ano anterior (p.p. do PIB). */
  deltaDebt: number;
}

export interface DebtDecomposition {
  /** Contribuição dos juros reais: +r / (100 + g) * b0 (p.p. do PIB). */
  interestEffect: number;
  /** Contribuição do crescimento real do PIB: -g / (100 + g) * b0 (p.p. do PIB). */
  growthEffect: number;
  /** Efeito líquido r - g (efeito bola de neve): (r - g) / (100 + g) * b0 (p.p. do PIB). */
  snowballEffect: number;
  /** Contribuição do resultado primário sobre a dívida: -s (p.p. do PIB; superávit reduz dívida). */
  primaryEffect: number;
  /** Variação líquida no Ano 1: delta b1 = b1 - b0 (p.p. do PIB). */
  netChangeYear1: number;
}

export interface DebtSimulationResult {
  params: DebtDynamicsLabProps;
  /** Diferencial r - g em pontos percentuais. */
  rateGrowthDiff: number;
  /** Fator de capitalização real líquido (1 + r/100) / (1 + g/100). */
  growthFactor: number;
  /** Resultado primário exato que estabiliza a dívida em b0: s* = ((r - g)/(100 + g)) * b0 (% do PIB). */
  stabilizingPrimary: number;
  /** Folga fiscal em relação ao primário estabilizador: s - s* (p.p. do PIB). */
  fiscalGap: number;
  /** Decomposição exata da variação anual no Ano 1. */
  decomposition: DebtDecomposition;
  /** Trajetória anual de T0 a T15 (16 pontos). */
  series: readonly DebtYearPoint[];
  t0: DebtYearPoint;
  t15: DebtYearPoint;
  hitZeroFloor: boolean;
}

/**
 * Calcula o resultado primário estabilizador exato (% do PIB):
 * s* = ((r - g) / (100 + g)) * b0.
 */
export function computeStabilizingPrimary(
  initialDebtGdp: number,
  realRate: number,
  realGrowth: number,
): number {
  return ((realRate - realGrowth) / (100 + realGrowth)) * initialDebtGdp;
}

/**
 * Executa a simulação exata da dinâmica dívida/PIB de T0 a T15:
 * b_t = max(0, ((1 + r/100) / (1 + g/100)) * b_{t-1} - s).
 */
export function simulateDebtDynamics(rawParams: DebtDynamicsLabProps): DebtSimulationResult {
  const params: DebtDynamicsLabProps = {
    initialDebtGdp: clamp(rawParams.initialDebtGdp, 20, 150),
    realRate: clamp(rawParams.realRate, -2, 12),
    realGrowth: clamp(rawParams.realGrowth, -2, 8),
    primaryBalance: clamp(rawParams.primaryBalance, -5, 5),
  };

  const { initialDebtGdp: b0, realRate: r, realGrowth: g, primaryBalance: s } = params;
  const rateGrowthDiff = r - g;
  const growthFactor = (1 + r / 100) / (1 + g / 100);
  const stabilizingPrimary = computeStabilizingPrimary(b0, r, g);
  const fiscalGap = s - stabilizingPrimary;

  const interestEffect = (r / (100 + g)) * b0;
  const growthEffect = (-g / (100 + g)) * b0;
  const snowballEffect = interestEffect + growthEffect;
  const primaryEffect = -s;

  const series: DebtYearPoint[] = [
    {
      year: 0,
      debtGdp: b0,
      stabilizedDebtGdp: b0,
      deltaDebt: 0,
    },
  ];

  let prev = b0;
  let hitZeroFloor = false;

  for (let year = 1; year <= DEBT_HORIZON_YEARS; year += 1) {
    const rawNext = growthFactor * prev - s;
    const next = Math.max(0, rawNext);
    if (rawNext <= 0) {
      hitZeroFloor = true;
    }
    series.push({
      year,
      debtGdp: next,
      stabilizedDebtGdp: b0,
      deltaDebt: next - prev,
    });
    prev = next;
  }

  const netChangeYear1 = series[1].debtGdp - b0;

  return {
    params,
    rateGrowthDiff,
    growthFactor,
    stabilizingPrimary,
    fiscalGap,
    decomposition: {
      interestEffect,
      growthEffect,
      snowballEffect,
      primaryEffect,
      netChangeYear1,
    },
    series,
    t0: series[0],
    t15: series[series.length - 1],
    hitZeroFloor,
  };
}

function getDebtRegimeView(
  sim: DebtSimulationResult,
): { tone: RegimeTone; tag: string; text: string; meta: string } {
  const { params, rateGrowthDiff, stabilizingPrimary, fiscalGap, t0, t15 } = sim;
  const totalChange = t15.debtGdp - t0.debtGdp;

  if (Math.abs(fiscalGap) <= 0.05) {
    return {
      tone: 'ok',
      tag: 'Equilíbrio estacionário · Dívida estabilizada',
      text: `O resultado primário (${formatSignedPt(params.primaryBalance, 2)}% do PIB) coincide com o nível estabilizador s* (${formatSignedPt(stabilizingPrimary, 2)}% do PIB), mantendo a dívida praticamente plana em torno de ${formatPt(t0.debtGdp, 1)}% do PIB ao longo dos 15 anos.`,
      meta: `s − s* ≈ 0,00 p.p.`,
    };
  }

  if (rateGrowthDiff > 0 && fiscalGap < 0) {
    const severe = totalChange >= 25 || t15.debtGdp >= 130;
    const missingEffort = Math.abs(fiscalGap);
    return {
      tone: severe ? 'danger' : 'warn',
      tag: severe
        ? 'Trajetória explosiva · Efeito bola de neve (r > g)'
        : 'Trajetória ascendente · Primário abaixo de s*',
      text: `Com juro real acima do crescimento (r − g = ${formatSignedPt(rateGrowthDiff, 1)} p.p.), estabilizar a dívida exige superávit primário de ${formatSignedPt(stabilizingPrimary, 2)}% do PIB. Faltam ${formatPt(missingEffort, 2)} p.p. de ajuste primário: a dívida avança de ${formatPt(t0.debtGdp, 1)}% para ${formatPt(t15.debtGdp, 1)}% do PIB em 15 anos.`,
      meta: `Δ15a: ${formatSignedPt(totalChange, 1)} p.p.`,
    };
  }

  if (rateGrowthDiff < 0 && params.primaryBalance < 0 && fiscalGap > 0) {
    return {
      tone: 'ok',
      tag: 'Regime r < g · Queda da dívida mesmo com déficit',
      text: `Como o crescimento real (${formatPt(params.realGrowth, 1)}%) supera o juro real (${formatPt(params.realRate, 1)}%), o PIB dilui o estoque da dívida: o país tolera até déficit primário de ${formatSignedPt(stabilizingPrimary, 2)}% do PIB sem elevar a dívida/PIB, que recua para ${formatPt(t15.debtGdp, 1)}% em T15.`,
      meta: `r − g = ${formatSignedPt(rateGrowthDiff, 1)} p.p.`,
    };
  }

  if (fiscalGap < 0) {
    return {
      tone: 'warn',
      tag: 'Déficit excessivo · Dívida sobe mesmo com r ≤ g',
      text: `Mesmo com diferencial r − g favorável (${formatSignedPt(rateGrowthDiff, 1)} p.p.), o déficit primário (${formatSignedPt(params.primaryBalance, 2)}% do PIB) supera o limite estabilizador s* (${formatSignedPt(stabilizingPrimary, 2)}% do PIB), elevando a dívida para ${formatPt(t15.debtGdp, 1)}% do PIB em 15 anos.`,
      meta: `Δ15a: ${formatSignedPt(totalChange, 1)} p.p.`,
    };
  }

  return {
    tone: 'ok',
    tag: 'Trajetória declinante · Desalavancagem fiscal',
    text: `O resultado primário (${formatSignedPt(params.primaryBalance, 2)}% do PIB) supera o patamar estabilizador s* (${formatSignedPt(stabilizingPrimary, 2)}% do PIB) em ${formatPt(fiscalGap, 2)} p.p., reduzindo a dívida de ${formatPt(t0.debtGdp, 1)}% para ${formatPt(t15.debtGdp, 1)}% do PIB em 15 anos.`,
    meta: `Δ15a: ${formatSignedPt(totalChange, 1)} p.p.`,
  };
}

function buildPolylinePath(points: readonly { x: number; y: number }[]): string {
  return points
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`)
    .join(' ');
}

function computeNiceDebtAxis(values: readonly number[]): {
  domain: [number, number];
  ticks: number[];
} {
  let minVal = 0;
  let maxVal = 120;
  for (const v of values) {
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
  }

  const paddedMax = Math.max(100, maxVal * 1.08);
  const candidateSteps = [20, 25, 40, 50, 100];
  let step = 25;
  for (const s of candidateSteps) {
    if (paddedMax / s <= 5.5) {
      step = s;
      break;
    }
  }

  const niceMax = Math.ceil(paddedMax / step) * step;
  const ticks: number[] = [];
  for (let v = 0; v <= niceMax + 1e-6; v += step) {
    ticks.push(Math.round(v));
  }
  return { domain: [0, niceMax], ticks };
}

const LEGEND_ITEM_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: '6px',
  fontSize: '0.75rem',
  color: 'var(--ink)',
};

function LegendLineSwatch({
  color,
  dash,
  circle,
}: {
  color: string;
  dash?: string;
  circle?: boolean;
}): JSX.Element {
  return (
    <svg width="24" height="12" viewBox="0 0 24 12" aria-hidden="true">
      <line
        x1="1"
        y1="6"
        x2="23"
        y2="6"
        stroke={color}
        strokeWidth="2.3"
        strokeDasharray={dash || undefined}
      />
      {circle && (
        <circle cx="12" cy="6" r="3" fill={color} stroke={SVG_TOKENS.paper} strokeWidth="0.9" />
      )}
    </svg>
  );
}

function DebtDynamicsLab(props: DebtDynamicsLabProps): JSX.Element {
  const initialState = useMemo<DebtDynamicsLabProps>(
    () => ({
      initialDebtGdp: clamp(
        props.initialDebtGdp ?? DEFAULT_DEBT_DYNAMICS_PROPS.initialDebtGdp,
        20,
        150,
      ),
      realRate: clamp(props.realRate ?? DEFAULT_DEBT_DYNAMICS_PROPS.realRate, -2, 12),
      realGrowth: clamp(props.realGrowth ?? DEFAULT_DEBT_DYNAMICS_PROPS.realGrowth, -2, 8),
      primaryBalance: clamp(
        props.primaryBalance ?? DEFAULT_DEBT_DYNAMICS_PROPS.primaryBalance,
        -5,
        5,
      ),
    }),
    [props.initialDebtGdp, props.realRate, props.realGrowth, props.primaryBalance],
  );

  const [state, setState, resetState] = useSyncedProps<DebtDynamicsLabProps>(initialState);

  const sim = useMemo(() => simulateDebtDynamics(state), [state]);
  const regime = useMemo(() => getDebtRegimeView(sim), [sim]);

  const activePresetId = useMemo<DebtDynamicsPresetId | null>(() => {
    for (const preset of DEBT_DYNAMICS_PRESETS) {
      const p = preset.params;
      if (
        p.initialDebtGdp === state.initialDebtGdp &&
        p.realRate === state.realRate &&
        p.realGrowth === state.realGrowth &&
        p.primaryBalance === state.primaryBalance
      ) {
        return preset.id;
      }
    }
    return null;
  }, [state]);

  const isDefaultState =
    state.initialDebtGdp === initialState.initialDebtGdp &&
    state.realRate === initialState.realRate &&
    state.realGrowth === initialState.realGrowth &&
    state.primaryBalance === initialState.primaryBalance;

  const handleSelectPreset = (presetId: string): void => {
    const found = DEBT_DYNAMICS_PRESETS.find((item) => item.id === presetId);
    if (!found) return;
    setState({ ...found.params });
  };

  const debtAxis = useMemo(() => {
    const vals = [state.initialDebtGdp, ...sim.series.map((pt) => pt.debtGdp)];
    return computeNiceDebtAxis(vals);
  }, [sim.series, state.initialDebtGdp]);

  const trajectoryRising = sim.t15.debtGdp > sim.t0.debtGdp + 0.5;
  const trajectoryFalling = sim.t15.debtGdp < sim.t0.debtGdp - 0.5;
  const curveColor = trajectoryRising
    ? CHART_COLORS[1]
    : trajectoryFalling
      ? CHART_COLORS[0]
      : CHART_COLORS[2];

  const diffTone =
    sim.rateGrowthDiff > 2
      ? 'warn'
      : sim.rateGrowthDiff > 0
        ? 'accent'
        : sim.rateGrowthDiff < 0
          ? 'ok'
          : 'neutral';

  const debt15Tone =
    sim.t15.debtGdp - sim.t0.debtGdp >= 25
      ? 'danger'
      : sim.t15.debtGdp - sim.t0.debtGdp > 1
        ? 'warn'
        : 'ok';

  // Dados para o painel 2 (decomposição da variação anual em T1)
  const decompRows = useMemo(() => {
    const d = sim.decomposition;
    return [
      {
        id: 'interest',
        label: 'Juros reais (+r)',
        sublabel: 'custo da dívida',
        value: d.interestEffect,
        color: d.interestEffect >= 0 ? CHART_COLORS[1] : CHART_COLORS[2],
        isTotal: false,
      },
      {
        id: 'growth',
        label: 'Crescimento (−g)',
        sublabel: 'diluição pelo PIB',
        value: d.growthEffect,
        color: d.growthEffect <= 0 ? CHART_COLORS[2] : CHART_COLORS[1],
        isTotal: false,
      },
      {
        id: 'primary',
        label: 'Primário (−s)',
        sublabel: state.primaryBalance >= 0 ? 'superávit abate dívida' : 'déficit soma dívida',
        value: d.primaryEffect,
        color: d.primaryEffect <= 0 ? CHART_COLORS[0] : CHART_COLORS[3],
        isTotal: false,
      },
      {
        id: 'net',
        label: 'Variação líquida (Δb₁)',
        sublabel: 'soma dos 3 efeitos',
        value: d.netChangeYear1,
        color: d.netChangeYear1 > 0.05 ? CHART_COLORS[1] : d.netChangeYear1 < -0.05 ? CHART_COLORS[0] : CHART_COLORS[2],
        isTotal: true,
      },
    ];
  }, [sim.decomposition, state.primaryBalance]);

  const maxAbsDecomp = useMemo(() => {
    const maxVal = Math.max(2, ...decompRows.map((row) => Math.abs(row.value)));
    return Math.ceil(maxVal * 1.2);
  }, [decompRows]);

  return (
    <LabShell
      ariaLabel="Laboratório interativo da dinâmica da dívida pública (equação r menos g)"
      title="Laboratório da Dinâmica da Dívida Pública (r − g)"
      subtitle="Teste como o diferencial entre juro real (r) e crescimento do PIB (g) determina o superávit primário estabilizador (s*) e a trajetória da dívida em 15 anos."
      presets={DEBT_DYNAMICS_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          <strong>Equação exata da dívida/PIB (Blanchard 2021):</strong>{' '}
          <code>bₜ = [(1 + r)/(1 + g)] · bₜ₋₁ − s</code> (com piso em <code>0%</code>) e
          primário estabilizador exato <code>s* = [(r − g)/(1 + g)] · b₀</code>. Quando{' '}
          <code>r &gt; g</code>, estabilizar a dívida requer superávit primário positivo; quando{' '}
          <code>r &lt; g</code>, a razão dívida/PIB pode recuar mesmo com pequeno déficit primário.
        </>
      }
    >
      <RegimeBanner tone={regime.tone} tag={regime.tag} meta={regime.meta}>
        {regime.text}
      </RegimeBanner>

      {/* 4 sliders com rótulos exatos alinhados ao cap11.yaml */}
      <ControlsGrid cols={2}>
        <ParamSlider
          label="Dívida inicial (% do PIB)"
          value={state.initialDebtGdp}
          min={20}
          max={150}
          step={1}
          formatValue={(v) => `${formatPt(v, 0)}%`}
          showBounds
          hint="Estoque inicial b₀ em T0 como proporção do PIB anual."
          onChange={(next) => setState((prev) => ({ ...prev, initialDebtGdp: next }))}
        />
        <ParamSlider
          label="Juro real da dívida (% a.a.)"
          value={state.realRate}
          min={-2}
          max={12}
          step={0.25}
          formatValue={(v) => `${formatPt(v, 2)}%`}
          showBounds
          hint="Custo real médio r incidente sobre a dívida pública após a inflação."
          onChange={(next) => setState((prev) => ({ ...prev, realRate: next }))}
        />
        <ParamSlider
          label="Crescimento real do PIB (% a.a.)"
          value={state.realGrowth}
          min={-2}
          max={8}
          step={0.25}
          formatValue={(v) => `${formatPt(v, 2)}%`}
          showBounds
          hint="Taxa real g de expansão da economia (denominador da razão dívida/PIB)."
          onChange={(next) => setState((prev) => ({ ...prev, realGrowth: next }))}
        />
        <ParamSlider
          label="Resultado primário (% do PIB)"
          value={state.primaryBalance}
          min={-5}
          max={5}
          step={0.1}
          formatValue={(v) => `${formatSignedPt(v, 2)}%`}
          showBounds
          hint="Positivo = superávit primário (abate dívida); negativo = déficit primário."
          onChange={(next) => setState((prev) => ({ ...prev, primaryBalance: next }))}
        />
      </ControlsGrid>

      {/* Indicadores-chave em tempo real */}
      <KpiStrip ariaLabel="Indicadores da equação da dívida pública">
        <KpiCard
          label="Diferencial (r − g)"
          value={`${formatSignedPt(sim.rateGrowthDiff, 2)} p.p.`}
          sublabel={
            sim.rateGrowthDiff > 0
              ? 'r > g · pressão de juros'
              : sim.rateGrowthDiff < 0
                ? 'r < g · diluição pelo PIB'
                : 'r = g · neutro'
          }
          tone={diffTone}
        />
        <KpiCard
          label="Primário Estabilizador (s*)"
          value={`${formatSignedPt(sim.stabilizingPrimary, 2)}%`}
          sublabel={
            sim.stabilizingPrimary > 0
              ? 'Superávit mínimo p/ travar b₀'
              : sim.stabilizingPrimary < 0
                ? 'Déficit máximo sustentável'
                : 'Equilíbrio em primário zero'
          }
          tone="accent"
        />
        <KpiCard
          label="Folga Fiscal (s − s*)"
          value={`${formatSignedPt(sim.fiscalGap, 2)} p.p.`}
          sublabel={`Δb₁ = ${formatSignedPt(sim.decomposition.netChangeYear1, 2)} p.p./ano`}
          tone={sim.fiscalGap >= -0.05 ? 'ok' : 'danger'}
        />
        <KpiCard
          label="Dívida em 15 Anos (b₁₅)"
          value={`${formatPt(sim.t15.debtGdp, 1)}%`}
          sublabel={`Partida b₀ = ${formatPt(sim.t0.debtGdp, 0)}% do PIB`}
          tone={debt15Tone}
        />
      </KpiStrip>

      {/* Painel 1: Trajetória da Dívida/PIB em 15 anos vs. Linha Plana Estabilizada */}
      <VizPanel
        title="1. Trajetória da Dívida Pública em 15 Anos (% do PIB)"
        subtitle={`Cenário simulado (s = ${formatSignedPt(state.primaryBalance, 2)}%) vs. trajetória estabilizada (s* = ${formatSignedPt(sim.stabilizingPrimary, 2)}%)`}
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendLineSwatch color={curveColor} circle />
              Dívida projetada bₜ (s = {formatSignedPt(state.primaryBalance, 2)}%)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <LegendLineSwatch color={CHART_COLORS[2]} dash={CHART_DASH_PATTERNS[1]} />
              Referência estabilizada (s = s* = {formatSignedPt(sim.stabilizingPrimary, 2)}%)
            </span>
          </>
        }
        caption="A linha tracejada verde mostra o patamar constante b₀ obtido exatamente quando s = s*. Quando r > g e s < s*, o juro composto sobre um estoque crescente faz a curva acelerar (inclinação cada vez maior)."
      >
        <SvgPlotFrame
          ariaLabel={`Gráfico da trajetória da dívida pública de T0 a T15. Começa em ${formatPt(sim.t0.debtGdp, 1)}% do PIB e termina em ${formatPt(sim.t15.debtGdp, 1)}% do PIB, comparada à linha estabilizada em ${formatPt(sim.t0.debtGdp, 1)}% do PIB obtida com primário estabilizador s* de ${formatSignedPt(sim.stabilizingPrimary, 2)}% do PIB.`}
          width={540}
          height={236}
          margin={{ top: 18, right: 60, bottom: 40, left: 54 }}
          xDomain={[0, DEBT_HORIZON_YEARS]}
          yDomain={debtAxis.domain}
          xTicks={[0, 3, 6, 9, 12, 15]}
          yTicks={debtAxis.ticks}
          formatXTick={(v) => `T${Math.round(v)}`}
          formatYTick={(v) => `${formatPt(v, 0)}%`}
          xLabel="Horizonte (anos)"
          yLabel="Dívida (% do PIB)"
          showZeroLines={false}
        >
          {({ innerWidth, xScale, yScale }) => {
            const pts = sim.series.map((pt) => ({
              x: xScale(pt.year),
              y: yScale(pt.debtGdp),
              raw: pt,
            }));
            const yStab = yScale(state.initialDebtGdp);
            const lastPt = pts[pts.length - 1];

            // Posiciona rótulo da linha estabilizada sem colidir com a curva
            const curveStartsUp = pts[3].y < yStab;
            const stabLabelY = curveStartsUp ? yStab + 14 : Math.max(12, yStab - 6);

            // Evita colisão entre rótulo final de b15 e b0 quando muito próximos
            const endCloseToStab = Math.abs(lastPt.y - yStab) < 13;
            const endLabelY = endCloseToStab ? lastPt.y - 6 : lastPt.y + 3.5;

            return (
              <g>
                {/* Área sutil entre a curva simulada e a referência estabilizada */}
                <path
                  d={`${buildPolylinePath(pts)} L ${xScale(DEBT_HORIZON_YEARS).toFixed(1)} ${yStab.toFixed(1)} L ${xScale(0).toFixed(1)} ${yStab.toFixed(1)} Z`}
                  fill={curveColor}
                  fillOpacity={0.09}
                />

                {/* Linha plana estabilizada (s = s*) */}
                <line
                  x1={0}
                  x2={innerWidth}
                  y1={yStab}
                  y2={yStab}
                  stroke={CHART_COLORS[2]}
                  strokeWidth={1.8}
                  strokeDasharray={CHART_DASH_PATTERNS[1]}
                />
                <text
                  x={6}
                  y={stabLabelY}
                  fill={CHART_COLORS[2]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  Estabilizada b₀ ({formatPt(state.initialDebtGdp, 0)}% · s* ={' '}
                  {formatSignedPt(sim.stabilizingPrimary, 2)}%)
                </text>

                {/* Trajetória simulada da dívida/PIB */}
                <path
                  d={buildPolylinePath(pts)}
                  fill="none"
                  stroke={curveColor}
                  strokeWidth={2.7}
                />
                {pts
                  .filter((_, idx) => idx % 3 === 0 || idx === pts.length - 1)
                  .map((pt) => (
                    <circle
                      key={`debt-pt-${pt.raw.year}`}
                      cx={pt.x}
                      cy={pt.y}
                      r={3.5}
                      fill={curveColor}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={1.1}
                    />
                  ))}

                {/* Rótulo direto em T15 */}
                <text
                  x={lastPt.x + 6}
                  y={endLabelY}
                  fill={curveColor}
                  fontSize={11}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPt(lastPt.raw.debtGdp, 1)}%
                </text>
              </g>
            );
          }}
        </SvgPlotFrame>
      </VizPanel>

      {/* Painel 2: Decomposição exata da variação anual no Ano 1 (Δb₁) */}
      <VizPanel
        title="2. Decomposição da Variação Anual da Dívida no Ano 1 (Δb₁, em p.p. do PIB)"
        subtitle="Para a esquerda (negativo) = reduz a dívida/PIB · Para a direita (positivo) = eleva a dívida/PIB"
        caption="Cada barra mostra a contribuição exata na identidade Δb₁ = [r/(1+g)]·b₀ − [g/(1+g)]·b₀ − s. O resultado líquido Δb₁ é a soma exata das três forças."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 202"
          role="img"
          aria-label={`Decomposição da variação anual da dívida no Ano 1: efeito juros reais ${formatSignedPt(sim.decomposition.interestEffect, 2)} p.p., efeito crescimento ${formatSignedPt(sim.decomposition.growthEffect, 2)} p.p., resultado primário ${formatSignedPt(sim.decomposition.primaryEffect, 2)} p.p., totalizando variação líquida de ${formatSignedPt(sim.decomposition.netChangeYear1, 2)} p.p. do PIB.`}
        >
          {(() => {
            const labelColWidth = 158;
            const plotLeft = labelColWidth + 8;
            const plotRight = 466;
            const plotWidth = plotRight - plotLeft;
            const zeroX = plotLeft + plotWidth / 2;
            const halfSpan = plotWidth / 2 - 6;

            const scaleX = (val: number): number =>
              zeroX + (clamp(val, -maxAbsDecomp, maxAbsDecomp) / maxAbsDecomp) * halfSpan;

            const rowYs = [26, 66, 106, 154];
            const barH = 22;

            return (
              <g>
                {/* Rótulos de direção no topo */}
                <text
                  x={plotLeft}
                  y={14}
                  fill={CHART_COLORS[2]}
                  fontSize={10.5}
                  fontWeight={600}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  ← Reduz dívida/PIB
                </text>
                <text
                  x={plotRight}
                  y={14}
                  textAnchor="end"
                  fill={CHART_COLORS[1]}
                  fontSize={10.5}
                  fontWeight={600}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  Eleva dívida/PIB →
                </text>

                {/* Linha vertical do zero */}
                <line
                  x1={zeroX}
                  x2={zeroX}
                  y1={20}
                  y2={182}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth={1.3}
                />

                {/* Guias sutis de referência nos extremos */}
                <line
                  x1={plotLeft}
                  x2={plotLeft}
                  y1={22}
                  y2={180}
                  stroke={SVG_TOKENS.line}
                  strokeWidth={1}
                  strokeDasharray="3 3"
                />
                <line
                  x1={plotRight}
                  x2={plotRight}
                  y1={22}
                  y2={180}
                  stroke={SVG_TOKENS.line}
                  strokeWidth={1}
                  strokeDasharray="3 3"
                />

                {/* Divisor antes da soma líquida */}
                <line
                  x1={8}
                  x2={532}
                  y1={140}
                  y2={140}
                  stroke={SVG_TOKENS.line}
                  strokeWidth={1.1}
                />

                {decompRows.map((row, idx) => {
                  const y = rowYs[idx];
                  const endX = scaleX(row.value);
                  const rectX = Math.min(zeroX, endX);
                  const rectW = Math.max(2, Math.abs(endX - zeroX));

                  return (
                    <g key={row.id}>
                      {/* Rótulo à esquerda */}
                      <text
                        x={8}
                        y={y + 11}
                        fill={SVG_TOKENS.ink}
                        fontSize={11}
                        fontWeight={row.isTotal ? 700 : 600}
                        fontFamily={SVG_TOKENS.fontSans}
                      >
                        {row.label}
                      </text>
                      <text
                        x={8}
                        y={y + 24}
                        fill={SVG_TOKENS.muted}
                        fontSize={10}
                        fontFamily={SVG_TOKENS.fontSans}
                      >
                        {row.sublabel}
                      </text>

                      {/* Barra horizontal divergente */}
                      <rect
                        x={rectX}
                        y={y + 2}
                        width={rectW}
                        height={barH}
                        rx={3.5}
                        fill={row.color}
                        fillOpacity={row.isTotal ? 0.92 : 0.72}
                        stroke={row.isTotal ? SVG_TOKENS.ink : row.color}
                        strokeWidth={row.isTotal ? 1.2 : 1}
                      />

                      {/* Valor numérico alinhado na coluna direita (zero sobreposição) */}
                      <text
                        x={532}
                        y={y + 17}
                        textAnchor="end"
                        fill={row.isTotal ? SVG_TOKENS.ink : row.color}
                        fontSize={11}
                        fontWeight={700}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatSignedPt(row.value, 2)} p.p.
                      </text>
                    </g>
                  );
                })}

                {/* Rótulos do eixo X na base */}
                <text
                  x={plotLeft}
                  y={196}
                  textAnchor="start"
                  fill={SVG_TOKENS.muted}
                  fontSize={10}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  −{formatPt(maxAbsDecomp, 0)} p.p.
                </text>
                <text
                  x={zeroX}
                  y={196}
                  textAnchor="middle"
                  fill={SVG_TOKENS.muted}
                  fontSize={10}
                  fontWeight={600}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  0
                </text>
                <text
                  x={plotRight}
                  y={196}
                  textAnchor="end"
                  fill={SVG_TOKENS.muted}
                  fontSize={10}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  +{formatPt(maxAbsDecomp, 0)} p.p.
                </text>
              </g>
            );
          })()}
        </svg>
      </VizPanel>
    </LabShell>
  );
}

export const debtDynamicsLabWidget: WidgetDefinition<DebtDynamicsLabProps> = {
  id: 'debt-dynamics-lab',
  bookSlug: 'macroeconomia-moeda',
  kind: 'interactive_lab',
  title: 'Simulador da Dinâmica da Dívida Pública (r − g)',
  propsSchema: debtDynamicsLabPropsSchema,
  defaultProps: DEFAULT_DEBT_DYNAMICS_PROPS,
  Component: DebtDynamicsLab,
};

export default debtDynamicsLabWidget;
