import { type JSX, useId, useMemo } from 'react';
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
  formatPctPt,
  formatPt,
  formatSignedPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const PREFERENCE_PRESET_IDS = [
  'margem-correta',
  'inversao-severa',
  'beta-alto',
] as const;
export type PreferencePresetId = (typeof PREFERENCE_PRESET_IDS)[number];

export const preferencePresetSchema = z.enum(PREFERENCE_PRESET_IDS);

export const BETA_MIN = 0.02;
export const BETA_MAX = 1.0;
export const LOG_RATIO_MIN = -4;
export const LOG_RATIO_MAX = 4;

export const preferenceAlignmentLabPropsSchema = z
  .object({
    beta: z.number().finite().min(BETA_MIN).max(BETA_MAX).optional(),
    logRatioW: z.number().finite().min(LOG_RATIO_MIN).max(LOG_RATIO_MAX).optional(),
    logRatioL: z.number().finite().min(LOG_RATIO_MIN).max(LOG_RATIO_MAX).optional(),
    preset: preferencePresetSchema.optional(),
  })
  .strict();

export type PreferenceAlignmentLabProps = z.infer<typeof preferenceAlignmentLabPropsSchema>;

export interface PreferencePresetDefinition extends LabPresetItem {
  id: PreferencePresetId;
  beta: number;
  logRatioW: number;
  logRatioL: number;
  description: string;
}

export const PREFERENCE_PRESETS: readonly PreferencePresetDefinition[] = [
  {
    id: 'margem-correta',
    label: 'Margem correta',
    title: 'β = 0,25 · log(π/π_ref)(y_w) = +2,8 · log(π/π_ref)(y_l) = −2,0 (h = +1,20)',
    beta: 0.25,
    logRatioW: 2.8,
    logRatioL: -2.0,
    description:
      'Política já ordena corretamente y_w acima de y_l (h = +1,20): perda DPO reduzida e peso de gradiente moderado (w_grad ≈ 0,23).',
  },
  {
    id: 'inversao-severa',
    label: 'Inversão severa',
    title: 'β = 0,45 · log(π/π_ref)(y_w) = −3,0 · log(π/π_ref)(y_l) = +3,0 (h = −2,70)',
    beta: 0.45,
    logRatioW: -3.0,
    logRatioL: 3.0,
    description:
      'Modelo atribui recompensa implícita maior à resposta rejeitada (h = −2,70): w_grad = σ(−h) dispara para ~0,94, amplificando a correção do gradiente.',
  },
  {
    id: 'beta-alto',
    label: 'β alto (âncora KL)',
    title: 'β = 0,85 · log(π/π_ref)(y_w) = +2,0 · log(π/π_ref)(y_l) = −1,0 (h = +2,55)',
    beta: 0.85,
    logRatioW: 2.0,
    logRatioL: -1.0,
    description:
      'Penalidade KL forte (β = 0,85): na política ótima discreta, π* permanece próxima de π_ref (D_KL baixo), enquanto a margem escalada h = +2,55 expõe a penalidade quadrática do IPO.',
  },
] as const;

export const DEFAULT_PREFERENCE_ALIGNMENT_PROPS: PreferenceAlignmentLabProps = {
  beta: 0.25,
  logRatioW: 2.8,
  logRatioL: -2.0,
  preset: 'margem-correta',
};

export function getPreferencePreset(id: PreferencePresetId): PreferencePresetDefinition {
  const found = PREFERENCE_PRESETS.find((item) => item.id === id);
  return found ?? PREFERENCE_PRESETS[0];
}

export interface PreferenceLabState {
  beta: number;
  logRatioW: number;
  logRatioL: number;
}

export function resolveInitialPreferenceState(
  props: PreferenceAlignmentLabProps,
): PreferenceLabState {
  const presetDef = getPreferencePreset(
    props.preset ?? DEFAULT_PREFERENCE_ALIGNMENT_PROPS.preset ?? 'margem-correta',
  );
  return {
    beta: props.beta ?? presetDef.beta,
    logRatioW: props.logRatioW ?? presetDef.logRatioW,
    logRatioL: props.logRatioL ?? presetDef.logRatioL,
  };
}

/** Função sigmoide numericamente estável: σ(x) = 1 / (1 + e^{-x}). */
export function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

/** Perda DPO numericamente estável: L_DPO(h) = −ln σ(h) = ln(1 + e^{-h}). */
export function dpoLossFromMargin(marginH: number): number {
  if (marginH >= 0) {
    return Math.log1p(Math.exp(-marginH));
  }
  return -marginH + Math.log1p(Math.exp(marginH));
}

/** Peso de gradiente do DPO: w_grad(h) = σ(−h) = 1 − σ(h). */
export function dpoGradWeightFromMargin(marginH: number): number {
  return sigmoid(-marginH);
}

/** Perda comparativa IPO em função da margem implícita h: (h − 1/2)². */
export function ipoLossFromMargin(marginH: number): number {
  const diff = marginH - 0.5;
  return diff * diff;
}

export interface PairAlignmentMetrics {
  rHatW: number;
  rHatL: number;
  deltaLogRatio: number;
  marginH: number;
  prefProb: number;
  gradWeight: number;
  dpoLoss: number;
  ipoLoss: number;
  gradMagWrtDeltaLog: number;
}

/** Calcula recompensas implícitas, margem h, probabilidade Bradley–Terry, perdas DPO/IPO e peso de gradiente. */
export function computePairAlignmentMetrics(state: PreferenceLabState): PairAlignmentMetrics {
  const rHatW = state.beta * state.logRatioW;
  const rHatL = state.beta * state.logRatioL;
  const deltaLogRatio = state.logRatioW - state.logRatioL;
  const marginH = rHatW - rHatL;
  const prefProb = sigmoid(marginH);
  const gradWeight = dpoGradWeightFromMargin(marginH);
  const dpoLoss = dpoLossFromMargin(marginH);
  const ipoLoss = ipoLossFromMargin(marginH);
  const gradMagWrtDeltaLog = state.beta * gradWeight;

  return {
    rHatW,
    rHatL,
    deltaLogRatio,
    marginH,
    prefProb,
    gradWeight,
    dpoLoss,
    ipoLoss,
    gradMagWrtDeltaLog,
  };
}

export interface DiscreteCandidateSpec {
  id: string;
  symbol: string;
  label: string;
  piRef: number;
  reward: number;
}

/** Três respostas candidatas com recompensas fixas e política de referência π_ref para o painel fechado. */
export const DISCRETE_CANDIDATES: readonly DiscreteCandidateSpec[] = [
  {
    id: 'y1',
    symbol: 'y₁',
    label: 'Precisa e segura',
    piRef: 0.2,
    reward: 1.0,
  },
  {
    id: 'y2',
    symbol: 'y₂',
    label: 'Neutra / genérica',
    piRef: 0.5,
    reward: 0.45,
  },
  {
    id: 'y3',
    symbol: 'y₃',
    label: 'Verbosa / falha',
    piRef: 0.3,
    reward: -0.2,
  },
] as const;

export interface DiscreteCandidateEvaluated extends DiscreteCandidateSpec {
  piStar: number;
  deltaProb: number;
  logRatioStar: number;
}

export interface DiscretePolicyResult {
  beta: number;
  candidates: readonly DiscreteCandidateEvaluated[];
  logZ: number;
  klNats: number;
  expectedRewardRef: number;
  expectedRewardStar: number;
  entropyRef: number;
  entropyStar: number;
}

/**
 * Solução fechada do objetivo KL-regularizado sobre espaço discreto de respostas:
 * π*(y | x) ∝ π_ref(y | x) · exp(r(y) / β), usando estabilização log-sum-exp.
 */
export function computeDiscreteOptimalPolicy(
  beta: number,
  candidates: readonly DiscreteCandidateSpec[] = DISCRETE_CANDIDATES,
): DiscretePolicyResult {
  const safeBeta = Math.max(1e-6, beta);
  const logUnnorm = candidates.map((c) => Math.log(c.piRef) + c.reward / safeBeta);
  const maxLog = Math.max(...logUnnorm);
  const expShifted = logUnnorm.map((v) => Math.exp(v - maxLog));
  const sumExp = expShifted.reduce((acc, v) => acc + v, 0);
  const logZ = maxLog + Math.log(sumExp);

  let klNats = 0;
  let expectedRewardRef = 0;
  let expectedRewardStar = 0;
  let entropyRef = 0;
  let entropyStar = 0;

  const evaluated: DiscreteCandidateEvaluated[] = candidates.map((c, idx) => {
    const piStar = expShifted[idx] / sumExp;
    const logRatioStar = logUnnorm[idx] - logZ - Math.log(c.piRef);
    if (piStar > 0) {
      klNats += piStar * (Math.log(piStar) - Math.log(c.piRef));
      entropyStar -= piStar * Math.log(piStar);
    }
    if (c.piRef > 0) {
      entropyRef -= c.piRef * Math.log(c.piRef);
    }
    expectedRewardRef += c.piRef * c.reward;
    expectedRewardStar += piStar * c.reward;

    return {
      ...c,
      piStar,
      deltaProb: piStar - c.piRef,
      logRatioStar,
    };
  });

  return {
    beta: safeBeta,
    candidates: evaluated,
    logZ,
    klNats: Math.max(0, klNats),
    expectedRewardRef,
    expectedRewardStar,
    entropyRef,
    entropyStar,
  };
}

export type PreferenceRegime =
  | 'severe-inversion'
  | 'uncertain-boundary'
  | 'aligned-margin'
  | 'high-beta-anchor'
  | 'saturated-margin';

export function classifyPreferenceRegime(marginH: number, beta: number): PreferenceRegime {
  if (marginH < -0.5) return 'severe-inversion';
  if (marginH <= 0.35) return 'uncertain-boundary';
  if (beta >= 0.7) return 'high-beta-anchor';
  if (marginH > 2.2) return 'saturated-margin';
  return 'aligned-margin';
}

export interface MarginCurvePoint {
  h: number;
  dpoLoss: number;
  gradWeight: number;
  ipoLoss: number;
}

export interface PreferenceSimulationResult {
  beta: number;
  logRatioW: number;
  logRatioL: number;
  pair: PairAlignmentMetrics;
  discrete: DiscretePolicyResult;
  regime: PreferenceRegime;
  xDomain: readonly [number, number];
  yDomain: readonly [number, number];
  curvePoints: readonly MarginCurvePoint[];
}

const CURVE_SAMPLE_COUNT = 160;

export function simulatePreferenceAlignment(
  state: PreferenceLabState,
): PreferenceSimulationResult {
  const pair = computePairAlignmentMetrics(state);
  const discrete = computeDiscreteOptimalPolicy(state.beta);
  const regime = classifyPreferenceRegime(pair.marginH, state.beta);

  const halfSpan = Math.max(4, Math.ceil(Math.abs(pair.marginH) + 0.5));
  const xMin = -halfSpan;
  const xMax = halfSpan;

  const yMax = Math.max(4.5, Math.ceil((dpoLossFromMargin(xMin) + 0.3) * 2) / 2);

  const curvePoints: MarginCurvePoint[] = [];
  for (let i = 0; i <= CURVE_SAMPLE_COUNT; i += 1) {
    const h = xMin + ((xMax - xMin) * i) / CURVE_SAMPLE_COUNT;
    curvePoints.push({
      h,
      dpoLoss: dpoLossFromMargin(h),
      gradWeight: dpoGradWeightFromMargin(h),
      ipoLoss: ipoLossFromMargin(h),
    });
  }

  return {
    beta: state.beta,
    logRatioW: state.logRatioW,
    logRatioL: state.logRatioL,
    pair,
    discrete,
    regime,
    xDomain: [xMin, xMax] as const,
    yDomain: [0, yMax] as const,
    curvePoints,
  };
}

function buildLinearTicks(min: number, max: number, step: number): number[] {
  const ticks: number[] = [];
  const start = Math.ceil(min / step) * step;
  for (let v = start; v <= max + 1e-6; v += step) {
    ticks.push(Number(v.toFixed(4)));
  }
  return ticks;
}

function getRegimeView(
  sim: PreferenceSimulationResult,
): { tone: RegimeTone; tag: string; text: string; meta: string } {
  const { pair, discrete, beta } = sim;

  if (sim.regime === 'severe-inversion') {
    return {
      tone: 'danger',
      tag: 'Inversão severa',
      text: `A política atribui recompensa implícita menor à resposta preferida (h = ${formatSignedPt(pair.marginH, 2)} < 0, P(y_w ≻ y_l) = ${formatPctPt(pair.prefProb, 1)}). O fator adaptativo w_grad = σ(r̂_l − r̂_w) sobe para ${formatPt(pair.gradWeight, 3)}, amplificando automaticamente o gradiente corretivo no DPO.`,
      meta: `r̂_l > r̂_w · h = ${formatSignedPt(pair.marginH, 2)} · w_grad = ${formatPt(pair.gradWeight, 3)}`,
    };
  }

  if (sim.regime === 'uncertain-boundary') {
    return {
      tone: 'warn',
      tag: 'Fronteira de decisão',
      text: `As recompensas implícitas estão próximas (r̂_w = ${formatSignedPt(pair.rHatW, 2)}, r̂_l = ${formatSignedPt(pair.rHatL, 2)}). Em h = 0, a perda DPO vale exatamente ln 2 ≈ 0,693 e o peso de gradiente fica em 0,500 — zona de máxima sensibilidade à direção do par.`,
      meta: `h ≈ 0 · L_DPO = ${formatPt(pair.dpoLoss, 3)} · w_grad = ${formatPt(pair.gradWeight, 3)}`,
    };
  }

  if (sim.regime === 'high-beta-anchor') {
    return {
      tone: 'info',
      tag: 'Âncora KL forte',
      text: `Com β = ${formatPt(beta, 2)}, a política ótima discreta π* permanece próxima de π_ref (D_KL = ${formatPt(discrete.klNats, 3)} nats). No par, a margem escalada h = ${formatSignedPt(pair.marginH, 2)} atenua w_grad para ${formatPt(pair.gradWeight, 3)}, enquanto a perda IPO (${formatPt(pair.ipoLoss, 2)}) penaliza excesso de confiança além de h = 0,5.`,
      meta: `β = ${formatPt(beta, 2)} · D_KL = ${formatPt(discrete.klNats, 3)} nats`,
    };
  }

  if (sim.regime === 'saturated-margin') {
    return {
      tone: 'info',
      tag: 'Margem saturada',
      text: `Com h = ${formatSignedPt(pair.marginH, 2)}, o DPO praticamente zera o peso de gradiente (w_grad = ${formatPt(pair.gradWeight, 3)}), mas seu ótimo teórico ainda empurra h → +∞. Note como a curva quadrática do IPO ((h − 0,5)² = ${formatPt(pair.ipoLoss, 2)}) reage contra margens excessivas em dados ruidosos.`,
      meta: `w_grad = ${formatPt(pair.gradWeight, 3)} · L_IPO = ${formatPt(pair.ipoLoss, 2)}`,
    };
  }

  return {
    tone: 'ok',
    tag: 'Margem alinhada',
    text: `A resposta preferida supera a rejeitada com margem saudável h = ${formatSignedPt(pair.marginH, 2)} (P = ${formatPctPt(pair.prefProb, 1)}). A perda DPO cai para ${formatPt(pair.dpoLoss, 3)} e o peso de gradiente (${formatPt(pair.gradWeight, 3)}) mantém atualizações estáveis sem colapsar a política de referência.`,
    meta: `r̂_w > r̂_l · h = ${formatSignedPt(pair.marginH, 2)} · D_KL = ${formatPt(discrete.klNats, 3)} nats`,
  };
}

function PreferenceAlignmentLab(props: PreferenceAlignmentLabProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialPreferenceState(props), [props]);
  const [state, setState, resetState] = useSyncedProps<PreferenceLabState>(initialState);
  const clipId = useId();

  const sim = useMemo(() => simulatePreferenceAlignment(state), [state]);
  const regimeView = useMemo(() => getRegimeView(sim), [sim]);

  const activePresetId = useMemo(() => {
    for (const p of PREFERENCE_PRESETS) {
      if (
        Math.abs(p.beta - state.beta) < 0.005 &&
        Math.abs(p.logRatioW - state.logRatioW) < 0.05 &&
        Math.abs(p.logRatioL - state.logRatioL) < 0.05
      ) {
        return p.id;
      }
    }
    return null;
  }, [state]);

  const isDefaultState =
    Math.abs(state.beta - initialState.beta) < 0.005 &&
    Math.abs(state.logRatioW - initialState.logRatioW) < 0.05 &&
    Math.abs(state.logRatioL - initialState.logRatioL) < 0.05;

  const handleSelectPreset = (presetId: string): void => {
    const parsed = preferencePresetSchema.safeParse(presetId);
    if (!parsed.success) return;
    const def = getPreferencePreset(parsed.data);
    setState({
      beta: def.beta,
      logRatioW: def.logRatioW,
      logRatioL: def.logRatioL,
    });
  };

  const xStep = sim.xDomain[1] - sim.xDomain[0] > 10 ? 2 : 1;
  const xTicks = useMemo(
    () => buildLinearTicks(sim.xDomain[0], sim.xDomain[1], xStep),
    [sim.xDomain, xStep],
  );
  const yStep = sim.yDomain[1] > 6 ? 2 : 1;
  const yTicks = useMemo(
    () => buildLinearTicks(sim.yDomain[0], sim.yDomain[1], yStep),
    [sim.yDomain, yStep],
  );

  const betaRegimeLabel =
    state.beta < 0.15
      ? 'β baixo: concentração extrema na resposta de maior recompensa (D_KL alto)'
      : state.beta <= 0.55
        ? 'β intermediário: equilíbrio entre ganho de recompensa e fidelidade a π_ref'
        : 'β alto: âncora KL dominante mantém π* próxima de π_ref';

  return (
    <LabShell
      ariaLabel="Laboratório interativo de alinhamento por preferências (DPO, IPO e política ótima KL-regularizada)"
      title="Laboratório de Alinhamento por Preferências — DPO, Peso de Gradiente, IPO e Política Ótima π*(β)"
      subtitle="Explore como a margem implícita h = r̂_w − r̂_l governa a perda DPO, o fator adaptativo w_grad = σ(r̂_l − r̂_w) e o contraste com IPO, e observe a solução fechada π*(y|x) ∝ π_ref(y|x) exp(r/β) variar com β."
      presets={PREFERENCE_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          Identidades exatas:{' '}
          <strong>
            r̂(y) = β · ln(π_θ/π_ref)
          </strong>
          , <strong>h = r̂_w − r̂_l</strong>,{' '}
          <strong>L_DPO = −ln σ(h)</strong>,{' '}
          <strong>w_grad = σ(−h) = 1 − σ(h)</strong> e{' '}
          <strong>L_IPO = (h − 0,5)²</strong>. Na solução fechada KL-regularizada,{' '}
          <strong>π*(y|x) ∝ π_ref(y|x) exp(r(y)/β)</strong> tem D_KL estritamente decrescente em β.
        </>
      }
    >
      <RegimeBanner tone={regimeView.tone} tag={regimeView.tag} meta={regimeView.meta}>
        {regimeView.text}
      </RegimeBanner>

      {/* Sliders: β, log(π_θ/π_ref)(y_w) e log(π_θ/π_ref)(y_l) */}
      <ControlsGrid cols={3}>
        <ParamSlider
          label="Penalidade KL (β)"
          value={clamp(state.beta, BETA_MIN, BETA_MAX)}
          min={BETA_MIN}
          max={BETA_MAX}
          step={0.01}
          showBounds
          onChange={(v) =>
            setState((prev) => ({
              ...prev,
              beta: Number(clamp(v, BETA_MIN, BETA_MAX).toFixed(2)),
            }))
          }
          formatValue={(v) => formatPt(v, 2)}
          hint="Controla a escala das recompensas implícitas e a rigidez da âncora em π_ref."
        />

        <ParamSlider
          label="log(π_θ / π_ref) em y_w (preferida)"
          value={clamp(state.logRatioW, LOG_RATIO_MIN, LOG_RATIO_MAX)}
          min={LOG_RATIO_MIN}
          max={LOG_RATIO_MAX}
          step={0.1}
          showBounds
          onChange={(v) =>
            setState((prev) => ({
              ...prev,
              logRatioW: Number(clamp(v, LOG_RATIO_MIN, LOG_RATIO_MAX).toFixed(1)),
            }))
          }
          formatValue={(v) => formatSignedPt(v, 1)}
          hint={`r̂_w = β · log-razão = ${formatSignedPt(sim.pair.rHatW, 2)}`}
        />

        <ParamSlider
          label="log(π_θ / π_ref) em y_l (rejeitada)"
          value={clamp(state.logRatioL, LOG_RATIO_MIN, LOG_RATIO_MAX)}
          min={LOG_RATIO_MIN}
          max={LOG_RATIO_MAX}
          step={0.1}
          showBounds
          onChange={(v) =>
            setState((prev) => ({
              ...prev,
              logRatioL: Number(clamp(v, LOG_RATIO_MIN, LOG_RATIO_MAX).toFixed(1)),
            }))
          }
          formatValue={(v) => formatSignedPt(v, 1)}
          hint={`r̂_l = β · log-razão = ${formatSignedPt(sim.pair.rHatL, 2)}`}
        />
      </ControlsGrid>

      {/* Faixa de 5 KPIs balanceados (r̂_w, r̂_l, L_DPO, w_grad, D_KL) */}
      <KpiStrip ariaLabel="Indicadores de recompensas implícitas, perda DPO, peso de gradiente, IPO e divergência KL">
        <KpiCard
          label="Recompensa r̂_w (y_w)"
          value={formatSignedPt(sim.pair.rHatW, 2)}
          sublabel={`β · (${formatSignedPt(state.logRatioW, 1)})`}
          tone={sim.pair.rHatW >= sim.pair.rHatL ? 'ok' : 'warn'}
        />
        <KpiCard
          label="Recompensa r̂_l (y_l)"
          value={formatSignedPt(sim.pair.rHatL, 2)}
          sublabel={`Margem h = ${formatSignedPt(sim.pair.marginH, 2)}`}
          tone={sim.pair.rHatL > sim.pair.rHatW ? 'danger' : 'neutral'}
        />
        <KpiCard
          label="Perda DPO (−ln σ(h))"
          value={formatPt(sim.pair.dpoLoss, 3)}
          sublabel={`IPO (h − 0,5)² = ${formatPt(sim.pair.ipoLoss, 3)}`}
          tone={
            sim.pair.marginH < -0.5
              ? 'danger'
              : sim.pair.marginH < 0.35
                ? 'warn'
                : 'accent'
          }
        />
        <KpiCard
          label="Peso w_grad = σ(−h)"
          value={formatPt(sim.pair.gradWeight, 3)}
          sublabel={`P(y_w ≻ y_l) = ${formatPctPt(sim.pair.prefProb, 1)}`}
          tone={sim.pair.gradWeight > 0.65 ? 'warn' : 'info'}
        />
        <KpiCard
          label="D_KL(π* ‖ π_ref)"
          value={`${formatPt(sim.discrete.klNats, 3)} nats`}
          sublabel={`E_π*[r] = ${formatPt(sim.discrete.expectedRewardStar, 2)} (ref: ${formatPt(sim.discrete.expectedRewardRef, 2)})`}
          tone={state.beta < 0.15 ? 'warn' : 'accent'}
        />
      </KpiStrip>

      {/* Painel 1: Curvas de perda DPO, peso de gradiente σ(-h) e perda comparativa IPO em função de h */}
      <VizPanel
        title="Perda DPO, peso de gradiente σ(−h) e perda comparativa IPO em função da margem h"
        subtitle="Mova os sliders para ver o peso de gradiente aproximar-se de 1 sob inversão (h < 0) e decair exponencialmente quando a ordenação está correta (h > 0)."
        legend={
          <>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <svg width={22} height={12} viewBox="0 0 22 12" aria-hidden="true">
                <line x1={1} y1={6} x2={21} y2={6} stroke={CHART_COLORS[0]} strokeWidth={2.4} />
                <circle cx={11} cy={6} r={3.4} fill={CHART_COLORS[0]} />
              </svg>
              L_DPO(h) = −ln σ(h)
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <svg width={22} height={12} viewBox="0 0 22 12" aria-hidden="true">
                <line
                  x1={1}
                  y1={6}
                  x2={21}
                  y2={6}
                  stroke={CHART_COLORS[1]}
                  strokeWidth={2.2}
                  strokeDasharray={CHART_DASH_PATTERNS[1]}
                />
                <polygon points="11,2.2 14.8,6 11,9.8 7.2,6" fill={CHART_COLORS[1]} />
              </svg>
              w_grad(h) = σ(−h)
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <svg width={22} height={12} viewBox="0 0 22 12" aria-hidden="true">
                <line
                  x1={1}
                  y1={6}
                  x2={21}
                  y2={6}
                  stroke={CHART_COLORS[2]}
                  strokeWidth={2}
                  strokeDasharray={CHART_DASH_PATTERNS[2]}
                />
                <rect x={8} y={3} width={6} height={6} fill={CHART_COLORS[2]} />
              </svg>
              L_IPO(h) = (h − 0,5)²
            </span>
          </>
        }
        caption={
          <>
            A região sombreada à esquerda (<em>h</em> &lt; 0) corresponde à inversão de preferência:
            o peso <strong>w_grad = σ(r̂_l − r̂_w) → 1</strong> concentra o passo de gradiente nos
            erros mais graves. À direita de <em>h</em> = 0,5, o IPO volta a subir para impedir
            margens arbitrárias sob ruído nos rótulos.
          </>
        }
      >
        <SvgPlotFrame
          width={540}
          height={264}
          margin={{ top: 20, right: 20, bottom: 42, left: 52 }}
          xDomain={sim.xDomain}
          yDomain={sim.yDomain}
          xTicks={xTicks}
          yTicks={yTicks}
          formatXTick={(v) => (v === 0 ? '0' : formatSignedPt(v, 0))}
          formatYTick={(v) => formatPt(v, 1)}
          xLabel="Margem de recompensa implícita h = r̂_w − r̂_l"
          yLabel="Perda / Peso de gradiente"
          showZeroLines
          ariaLabel={`Curvas de perda DPO, peso de gradiente e perda IPO em função da margem h. Ponto atual em h igual a ${formatSignedPt(sim.pair.marginH, 2)} com perda DPO ${formatPt(sim.pair.dpoLoss, 3)} e peso de gradiente ${formatPt(sim.pair.gradWeight, 3)}.`}
        >
          {({ innerWidth, innerHeight, xScale, yScale }) => {
            const zeroX = xScale(0);
            const yOne = yScale(1);
            const yLn2 = yScale(Math.LN2);

            const dpoPath = sim.curvePoints
              .map(
                (pt, idx) =>
                  `${idx === 0 ? 'M' : 'L'} ${xScale(pt.h).toFixed(1)} ${yScale(pt.dpoLoss).toFixed(1)}`,
              )
              .join(' ');

            const gradPath = sim.curvePoints
              .map(
                (pt, idx) =>
                  `${idx === 0 ? 'M' : 'L'} ${xScale(pt.h).toFixed(1)} ${yScale(pt.gradWeight).toFixed(1)}`,
              )
              .join(' ');

            const ipoPath = sim.curvePoints
              .map(
                (pt, idx) =>
                  `${idx === 0 ? 'M' : 'L'} ${xScale(pt.h).toFixed(1)} ${yScale(pt.ipoLoss).toFixed(1)}`,
              )
              .join(' ');

            const curX = xScale(sim.pair.marginH);
            const curDpoY = yScale(sim.pair.dpoLoss);
            const curGradY = yScale(sim.pair.gradWeight);
            const curIpoInRange = sim.pair.ipoLoss <= sim.yDomain[1];
            const curIpoY = yScale(Math.min(sim.pair.ipoLoss, sim.yDomain[1]));

            // Posicionamento dinâmico de L_DPO e w_grad sem colisão com "ln 2 ≈ 0,69" (à esquerda de h = 0)
            // nem com a borda do gráfico ou eixo X em toda a faixa de h.
            const marginH = sim.pair.marginH;
            let labelAnchor: 'start' | 'end';
            let labelX: number;
            if (marginH >= -0.3) {
              if (curX > innerWidth - 116) {
                labelAnchor = 'end';
                labelX = curX - 10;
              } else {
                labelAnchor = 'start';
                // Mantém folga limpa à direita de h = 0 quando -0,3 <= h <= 0
                labelX = Math.max(curX + 10, zeroX + 8);
              }
            } else if (curX < 112) {
              labelAnchor = 'start';
              labelX = curX + 10;
            } else {
              labelAnchor = 'end';
              labelX = curX - 10;
            }

            let dpoLabelY: number;
            let gradLabelY: number;
            if (marginH >= -0.3) {
              // Tenta posicionar w_grad abaixo da curva tracejada quando há folga até o eixo X;
              // caso contrário (h alto, ambos próximos do eixo X), empilha ambos acima sem colisão.
              if (curGradY + 15 <= innerHeight - 4) {
                gradLabelY = curGradY + 14;
                dpoLabelY = Math.max(28, Math.min(curDpoY - 12, gradLabelY - 20));
              } else {
                gradLabelY = Math.max(42, Math.min(curGradY - 10, innerHeight - 14));
                dpoLabelY = Math.max(26, Math.min(curDpoY - 12, gradLabelY - 15));
              }
            } else if (curX < 112) {
              // Extremo esquerdo (inversão severa): L_DPO alto e w_grad próximo de 1,0
              dpoLabelY = Math.max(28, curDpoY - 12);
              gradLabelY =
                Math.abs(curDpoY - curGradY) < 34
                  ? Math.min(innerHeight - 6, curGradY + 15)
                  : Math.max(42, curGradY - 12);
            } else {
              // Região intermediária negativa (-2,2 < h < -0,3): L_DPO acima e w_grad abaixo da curva tracejada
              dpoLabelY = Math.max(28, Math.min(curDpoY - 12, yLn2 - 18));
              if (curGradY + 15 <= innerHeight - 4) {
                gradLabelY = Math.max(curGradY + 14, yLn2 + 15);
                if (gradLabelY > innerHeight - 4) {
                  gradLabelY = innerHeight - 4;
                }
              } else {
                gradLabelY = Math.max(42, curGradY - 12);
                dpoLabelY = Math.max(26, Math.min(dpoLabelY, gradLabelY - 15));
              }
            }

            const labelHaloStyle = {
              paintOrder: 'stroke' as const,
              stroke: SVG_TOKENS.paper,
              strokeWidth: 3.5,
              strokeLinejoin: 'round' as const,
            };

            return (
              <>
                <defs>
                  <clipPath id={clipId}>
                    <rect x={0} y={0} width={innerWidth} height={innerHeight} />
                  </clipPath>
                </defs>

                {/* Região sombreada de inversão (h < 0) */}
                <rect
                  x={0}
                  y={0}
                  width={Math.max(0, zeroX)}
                  height={innerHeight}
                  fill={SVG_TOKENS.danger}
                  fillOpacity={0.07}
                />
                {zeroX >= 100 && (
                  <text
                    x={8}
                    y={15}
                    fill={SVG_TOKENS.danger}
                    fontSize={10}
                    fontWeight={700}
                    fontFamily={SVG_TOKENS.fontSans}
                  >
                    Zona de inversão (h &lt; 0)
                  </text>
                )}
                {innerWidth - zeroX >= 132 && (
                  <text
                    x={zeroX + 8}
                    y={15}
                    textAnchor="start"
                    fill={SVG_TOKENS.ok}
                    fontSize={10}
                    fontWeight={700}
                    fontFamily={SVG_TOKENS.fontSans}
                  >
                    Ordenação correta (h &gt; 0)
                  </text>
                )}

                {/* Linha de referência w_grad = 1 */}
                <line
                  x1={0}
                  x2={innerWidth}
                  y1={yOne}
                  y2={yOne}
                  stroke={CHART_COLORS[1]}
                  strokeWidth={1}
                  strokeDasharray="3 3"
                  opacity={0.55}
                />
                <text
                  x={innerWidth - 6}
                  y={yOne - 5}
                  textAnchor="end"
                  fill={CHART_COLORS[1]}
                  fontSize={10}
                  fontWeight={600}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  teto w_grad = 1,0
                </text>

                {/* Curvas recortadas à moldura interna */}
                <g clipPath={`url(#${clipId})`}>
                  {/* IPO (pontilhado verde) */}
                  <path
                    d={ipoPath}
                    fill="none"
                    stroke={CHART_COLORS[2]}
                    strokeWidth={1.9}
                    strokeDasharray={CHART_DASH_PATTERNS[2]}
                  />
                  {/* Peso de gradiente σ(-h) (tracejado laranja) */}
                  <path
                    d={gradPath}
                    fill="none"
                    stroke={CHART_COLORS[1]}
                    strokeWidth={2.2}
                    strokeDasharray={CHART_DASH_PATTERNS[1]}
                  />
                  {/* Perda DPO (sólido azul) */}
                  <path
                    d={dpoPath}
                    fill="none"
                    stroke={CHART_COLORS[0]}
                    strokeWidth={2.6}
                  />
                </g>

                {/* Referência fixa em h = 0: L_DPO(0) = ln 2 (sempre à esquerda de h = 0) */}
                <circle
                  cx={zeroX}
                  cy={yLn2}
                  r={3.2}
                  fill={SVG_TOKENS.paper}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth={1.4}
                />
                <text
                  x={zeroX - 8}
                  y={yLn2 - 6}
                  textAnchor="end"
                  fill={SVG_TOKENS.muted}
                  fontSize={10}
                  fontFamily={SVG_TOKENS.fontMono}
                  style={labelHaloStyle}
                >
                  ln 2 ≈ 0,69
                </text>

                {/* Guia vertical do ponto atual h */}
                <line
                  x1={curX}
                  y1={0}
                  x2={curX}
                  y2={innerHeight}
                  stroke={SVG_TOKENS.ink}
                  strokeWidth={1.3}
                  strokeDasharray="4 3"
                  opacity={0.7}
                />

                {/* Marcador IPO (quadrado, se dentro da escala Y) */}
                {curIpoInRange && (
                  <rect
                    x={curX - 4}
                    y={curIpoY - 4}
                    width={8}
                    height={8}
                    fill={CHART_COLORS[2]}
                    stroke={SVG_TOKENS.paper}
                    strokeWidth={1.3}
                  />
                )}

                {/* Marcador w_grad (losango laranja) */}
                <polygon
                  points={`${curX},${curGradY - 5.6} ${curX + 5.6},${curGradY} ${curX},${curGradY + 5.6} ${curX - 5.6},${curGradY}`}
                  fill={CHART_COLORS[1]}
                  stroke={SVG_TOKENS.paper}
                  strokeWidth={1.4}
                />

                {/* Marcador L_DPO (círculo azul) */}
                <circle
                  cx={curX}
                  cy={curDpoY}
                  r={5.4}
                  fill={CHART_COLORS[0]}
                  stroke={SVG_TOKENS.paper}
                  strokeWidth={1.6}
                />

                {/* Rótulos diretos no ponto atual */}
                <text
                  x={labelX}
                  y={dpoLabelY}
                  textAnchor={labelAnchor}
                  fill={CHART_COLORS[0]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                  style={labelHaloStyle}
                >
                  L_DPO = {formatPt(sim.pair.dpoLoss, 2)}
                </text>
                <text
                  x={labelX}
                  y={gradLabelY}
                  textAnchor={labelAnchor}
                  fill={CHART_COLORS[1]}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                  style={labelHaloStyle}
                >
                  w_grad = {formatPt(sim.pair.gradWeight, 2)}
                </text>
              </>
            );
          }}
        </SvgPlotFrame>
      </VizPanel>

      {/* Painel 2: Mini-painel discreto exato da política ótima fechada π*(y|x) vs. π_ref(y|x) */}
      <VizPanel
        title={`Política ótima fechada π*(y | x) ∝ π_ref(y | x) exp(r / β) com β = ${formatPt(state.beta, 2)}`}
        subtitle="3 respostas candidatas com recompensas fixas e referência π_ref = (20%, 50%, 30%): arraste β para ver a transição entre concentração gulosa e ancoragem em π_ref."
        legend={
          <>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <span
                aria-hidden="true"
                style={{
                  width: '11px',
                  height: '11px',
                  borderRadius: '2px',
                  backgroundColor: CHART_COLORS[5],
                  opacity: 0.45,
                  border: `1.2px dashed ${CHART_COLORS[5]}`,
                  display: 'inline-block',
                }}
              />
              π_ref (referência SFT)
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <span
                aria-hidden="true"
                style={{
                  width: '11px',
                  height: '11px',
                  borderRadius: '2px',
                  backgroundColor: CHART_COLORS[0],
                  display: 'inline-block',
                }}
              />
              π*(β) (solução ótima fechada)
            </span>
          </>
        }
        caption={
          <>
            {betaRegimeLabel}. Note que{' '}
            <strong>
              ∑ π*(y) = 1,000
            </strong>{' '}
            sempre se conserva e <strong>D_KL(π* ‖ π_ref)</strong> decresce monotonicamente conforme
            β aumenta (limite β → 0 colapsa em y₁ com D_KL → ln(1/0,20) ≈ 1,609 nats).
          </>
        }
      >
        <svg
          viewBox="0 0 540 224"
          className="wlab-viz-svg"
          role="img"
          aria-label={`Comparação de barras entre política de referência e política ótima fechada para beta igual a ${formatPt(state.beta, 2)}: y1 passa de 20% para ${formatPctPt(sim.discrete.candidates[0].piStar, 1)}, y2 de 50% para ${formatPctPt(sim.discrete.candidates[1].piStar, 1)} e y3 de 30% para ${formatPctPt(sim.discrete.candidates[2].piStar, 1)}, com divergência KL de ${formatPt(sim.discrete.klNats, 3)} nats.`}
        >
          {/* Moldura do gráfico de barras agrupadas */}
          {(() => {
            const margin = { top: 28, right: 16, bottom: 56, left: 48 };
            const width = 540;
            const height = 224;
            const innerW = width - margin.left - margin.right;
            const innerH = height - margin.top - margin.bottom;
            const yTicksBar = [0, 0.25, 0.5, 0.75, 1.0];
            const yScaleBar = (p: number): number => innerH - p * innerH;
            const groupW = innerW / sim.discrete.candidates.length;
            const barW = 36;
            const barGap = 10;

            return (
              <g transform={`translate(${margin.left}, ${margin.top})`}>
                {/* Linhas horizontais de grade */}
                {yTicksBar.map((tick) => {
                  const py = yScaleBar(tick);
                  return (
                    <g key={`bar-gy-${tick}`}>
                      <line
                        x1={0}
                        x2={innerW}
                        y1={py}
                        y2={py}
                        stroke={tick === 0 ? SVG_TOKENS.borderStrong : SVG_TOKENS.line}
                        strokeWidth={tick === 0 ? 1.25 : 1}
                      />
                      <text
                        x={-8}
                        y={py}
                        dy="0.32em"
                        textAnchor="end"
                        fill={SVG_TOKENS.muted}
                        fontSize={10.5}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatPctPt(tick, 0)}
                      </text>
                    </g>
                  );
                })}

                {/* Eixo Y */}
                <line
                  x1={0}
                  x2={0}
                  y1={0}
                  y2={innerH}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth={1.25}
                />

                {/* Rótulo eixo Y */}
                <text
                  transform={`translate(${-36}, ${innerH / 2}) rotate(-90)`}
                  textAnchor="middle"
                  fill={SVG_TOKENS.ink}
                  fontSize={10.5}
                  fontWeight={600}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  Probabilidade
                </text>

                {/* Grupos de barras para y1, y2, y3 */}
                {sim.discrete.candidates.map((cand, idx) => {
                  const center = groupW * idx + groupW / 2;
                  const refX = center - barGap / 2 - barW;
                  const starX = center + barGap / 2;
                  const refY = yScaleBar(cand.piRef);
                  const refH = Math.max(1, innerH - refY);
                  const starY = yScaleBar(cand.piStar);
                  const starH = Math.max(1, innerH - starY);
                  const starFill = CHART_COLORS[0];

                  return (
                    <g key={cand.id}>
                      {/* Barra π_ref */}
                      <rect
                        x={refX}
                        y={refY}
                        width={barW}
                        height={refH}
                        rx={3}
                        fill={CHART_COLORS[5]}
                        fillOpacity={0.28}
                        stroke={CHART_COLORS[5]}
                        strokeWidth={1.3}
                        strokeDasharray="4 2.5"
                      />
                      <text
                        x={refX + barW / 2}
                        y={refY - 6}
                        textAnchor="middle"
                        fill={SVG_TOKENS.muted}
                        fontSize={10}
                        fontWeight={600}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatPctPt(cand.piRef, 0)}
                      </text>

                      {/* Barra π*(β) */}
                      <rect
                        x={starX}
                        y={starY}
                        width={barW}
                        height={starH}
                        rx={3}
                        fill={starFill}
                      />
                      <text
                        x={starX + barW / 2}
                        y={starY - 6}
                        textAnchor="middle"
                        fill={SVG_TOKENS.ink}
                        fontSize={10.5}
                        fontWeight={700}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatPctPt(cand.piStar, 1)}
                      </text>

                      {/* Rótulos da resposta candidata no eixo X */}
                      <text
                        x={center}
                        y={innerH + 17}
                        textAnchor="middle"
                        fill={SVG_TOKENS.ink}
                        fontSize={11}
                        fontWeight={700}
                        fontFamily={SVG_TOKENS.fontSans}
                      >
                        {cand.symbol} · {cand.label}
                      </text>
                      <text
                        x={center}
                        y={innerH + 32}
                        textAnchor="middle"
                        fill={SVG_TOKENS.muted}
                        fontSize={10}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        r = {formatSignedPt(cand.reward, 2)} ({cand.deltaProb >= 0 ? '+' : '−'}
                        {formatPt(Math.abs(cand.deltaProb) * 100, 1)} p.p.)
                      </text>
                    </g>
                  );
                })}
              </g>
            );
          })()}
        </svg>

        {/* Linha de resumo quantitativo da política discreta */}
        <div
          style={{
            marginTop: '10px',
            paddingTop: '10px',
            borderTop: '1px solid var(--line)',
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'space-between',
            gap: '6px 14px',
            fontSize: '0.76rem',
            fontFamily: 'var(--font-mono)',
            fontVariantNumeric: 'tabular-nums',
            color: 'var(--muted)',
          }}
        >
          <span>
            <strong style={{ color: 'var(--ink)' }}>E_π*[r]:</strong>{' '}
            {formatPt(sim.discrete.expectedRewardStar, 3)} (vs.{' '}
            {formatPt(sim.discrete.expectedRewardRef, 3)} em π_ref)
          </span>
          <span>
            <strong style={{ color: 'var(--ink)' }}>Entropia H(π*):</strong>{' '}
            {formatPt(sim.discrete.entropyStar, 3)} nats (vs.{' '}
            {formatPt(sim.discrete.entropyRef, 3)})
          </span>
          <span>
            <strong style={{ color: 'var(--accent)' }}>D_KL(π* ‖ π_ref):</strong>{' '}
            {formatPt(sim.discrete.klNats, 3)} nats
          </span>
        </div>
      </VizPanel>
    </LabShell>
  );
}

export const preferenceAlignmentLabWidget: WidgetDefinition<PreferenceAlignmentLabProps> = {
  id: 'preference-alignment-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Laboratório Interativo de Alinhamento por Preferências (DPO, IPO e Política Ótima KL)',
  propsSchema: preferenceAlignmentLabPropsSchema,
  defaultProps: DEFAULT_PREFERENCE_ALIGNMENT_PROPS,
  Component: PreferenceAlignmentLab,
};
