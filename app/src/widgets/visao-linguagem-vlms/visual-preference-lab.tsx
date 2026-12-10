import { type CSSProperties, type JSX, useMemo } from 'react';
import { z } from 'zod';
import {
  CHART_COLORS,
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
  formatPctPt,
  formatPt,
  formatSignedPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const VISUAL_PREF_METHODS = ['dpo', 'mdpo'] as const;
export type VisualPrefMethod = (typeof VISUAL_PREF_METHODS)[number];

/** Limiar δ da âncora de recompensa no mDPO (evita colapso da verossimilhança de y_w). */
export const MDPO_ANCHOR_DELTA = 0.25;

export const visualPreferenceLabPropsSchema = z
  .object({
    method: z.enum(VISUAL_PREF_METHODS).default('dpo'),
    beta: z.number().finite().min(0.05).max(0.6).default(0.3),
    priorBias: z.number().finite().min(0).max(4.0).default(3.4),
    imageSignal: z.number().finite().min(-1.0).max(4.0).default(1.2),
  })
  .strict();

export type VisualPreferenceLabProps = z.infer<typeof visualPreferenceLabPropsSchema>;

export const DEFAULT_VISUAL_PREFERENCE_PROPS: VisualPreferenceLabProps = {
  method: 'dpo',
  beta: 0.3,
  priorBias: 3.4,
  imageSignal: 1.2,
};

export const VISUAL_PREF_PRESET_IDS = [
  'prior-dominante',
  'ancora-mdpo',
  'imagem-ambigua',
] as const;
export type VisualPrefPresetId = (typeof VISUAL_PREF_PRESET_IDS)[number];

export interface VisualPrefPreset extends LabPresetItem {
  id: VisualPrefPresetId;
  params: VisualPreferenceLabProps;
}

export const VISUAL_PREFERENCE_PRESETS: readonly VisualPrefPreset[] = [
  {
    id: 'prior-dominante',
    label: 'Prior textual dominante (falha do DPO)',
    title:
      'Viés linguístico forte (3,4) supera a evidência visual (1,2): o DPO puro mantém margem negativa e alta probabilidade de alucinação',
    params: {
      method: 'dpo',
      beta: 0.3,
      priorBias: 3.4,
      imageSignal: 1.2,
    },
  },
  {
    id: 'ancora-mdpo',
    label: 'Âncora condicional ativa (mDPO)',
    title:
      'Mesmo com o prior (2,6) ligeiramente acima da evidência visual (2,4), a preferência condicional de imagem do mDPO inverte a margem efetiva',
    params: {
      method: 'mdpo',
      beta: 0.3,
      priorBias: 2.6,
      imageSignal: 2.4,
    },
  },
  {
    id: 'imagem-ambigua',
    label: 'Imagem ambígua sob β alto',
    title:
      'Com evidência visual quase nula (0,2) e penalidade KL elevada (β = 0,55), nem o mDPO vence o prior e o gradiente fica agudo',
    params: {
      method: 'mdpo',
      beta: 0.55,
      priorBias: 2.4,
      imageSignal: 0.2,
    },
  },
] as const;

export interface VisualPreferenceResult {
  method: VisualPrefMethod;
  beta: number;
  priorBias: number;
  imageSignal: number;
  /** Margem de resposta textual+visual: Δ_resp = β·(imageSignal − priorBias). */
  responseMargin: number;
  /** Margem condicional de imagem (I vs. Ĩ): Δ_img = β·imageSignal. */
  imageMargin: number;
  /** Margem da âncora de recompensa: Δ_anchor = β·imageSignal − δ. */
  anchorMargin: number;
  /** Perda DPO padrão: −log σ(Δ_resp). */
  dpoLoss: number;
  /** Perda condicional CoPO (imagem real vs. degradada): −log σ(Δ_img). */
  copoLoss: number;
  /** Perda da âncora de recompensa: −log σ(Δ_anchor). */
  anchorLoss: number;
  /** Perda total mDPO: ℒ_DPO + ℒ_CoPO + ℒ_anchor. */
  mdpoLoss: number;
  /** Perda correspondente ao método ativo no seletor. */
  activeLoss: number;
  /** Sensibilidade visual efetiva no DPO: |∂ℒ_DPO / ∂imageSignal| = β·σ(−Δ_resp). */
  dpoVisualSensitivity: number;
  /** Sensibilidade visual efetiva no mDPO: |∂ℒ_mDPO / ∂imageSignal|. */
  mdpoVisualSensitivity: number;
  /** Sensibilidade visual do método ativo. */
  activeVisualSensitivity: number;
  /** Razão de ganho de gradiente visual do mDPO sobre o DPO. */
  visualSensitivityGain: number;
  /** Margem efetiva de preferência no DPO (Δ_resp). */
  dpoEffectiveMargin: number;
  /** Margem efetiva de preferência no mDPO (Δ_resp + Δ_img). */
  mdpoEffectiveMargin: number;
  /** Margem efetiva do método ativo. */
  activeEffectiveMargin: number;
  /** Probabilidade estimada de alucinação guiada pelo prior sob DPO: σ(−Δ_resp). */
  dpoHallucinationProb: number;
  /** Probabilidade estimada de alucinação guiada pelo prior sob mDPO: σ(−(Δ_resp + Δ_img)). */
  mdpoHallucinationProb: number;
  /** Probabilidade estimada de alucinação do método ativo. */
  activeHallucinationProb: number;
  /** Redução absoluta (em pontos de probabilidade) da alucinação ao ativar mDPO. */
  hallucinationReduction: number;
}

function stableSigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

/** Calcula log(1 + exp(x)) sem overflow numérico. */
function softplus(x: number): number {
  if (x > 30) return x;
  if (x < -30) return Math.exp(x);
  return Math.log1p(Math.exp(x));
}

/**
 * Calcula margens, perdas (DPO, CoPO, âncora e mDPO total), sensibilidade visual
 * (gradiente efetivo em relação à evidência visual) e probabilidade estimada de
 * alucinação guiada pelo prior linguístico.
 */
export function computeVisualPreference(
  rawParams: VisualPreferenceLabProps,
): VisualPreferenceResult {
  const method: VisualPrefMethod = rawParams.method === 'mdpo' ? 'mdpo' : 'dpo';
  const beta = clamp(rawParams.beta, 0.05, 0.6);
  const priorBias = clamp(rawParams.priorBias, 0, 4.0);
  const imageSignal = clamp(rawParams.imageSignal, -1.0, 4.0);

  const responseMargin = beta * (imageSignal - priorBias);
  const imageMargin = beta * imageSignal;
  const anchorMargin = beta * imageSignal - MDPO_ANCHOR_DELTA;

  const dpoLoss = softplus(-responseMargin);
  const copoLoss = softplus(-imageMargin);
  const anchorLoss = softplus(-anchorMargin);
  const mdpoLoss = dpoLoss + copoLoss + anchorLoss;
  const activeLoss = method === 'mdpo' ? mdpoLoss : dpoLoss;

  // Gradiente |∂ℒ / ∂imageSignal|
  const dpoVisualSensitivity = beta * stableSigmoid(-responseMargin);
  const mdpoVisualSensitivity =
    beta *
    (stableSigmoid(-responseMargin) +
      stableSigmoid(-imageMargin) +
      stableSigmoid(-anchorMargin));
  const activeVisualSensitivity =
    method === 'mdpo' ? mdpoVisualSensitivity : dpoVisualSensitivity;
  const visualSensitivityGain =
    dpoVisualSensitivity > 1e-12 ? mdpoVisualSensitivity / dpoVisualSensitivity : 1;

  // Margens efetivas e probabilidade estimada de alucinação guiada pelo prior
  const dpoEffectiveMargin = responseMargin;
  const mdpoEffectiveMargin = responseMargin + imageMargin;
  const activeEffectiveMargin =
    method === 'mdpo' ? mdpoEffectiveMargin : dpoEffectiveMargin;

  const dpoHallucinationProb = stableSigmoid(-dpoEffectiveMargin);
  const mdpoHallucinationProb = stableSigmoid(-mdpoEffectiveMargin);
  const activeHallucinationProb =
    method === 'mdpo' ? mdpoHallucinationProb : dpoHallucinationProb;
  const hallucinationReduction = dpoHallucinationProb - mdpoHallucinationProb;

  return {
    method,
    beta,
    priorBias,
    imageSignal,
    responseMargin,
    imageMargin,
    anchorMargin,
    dpoLoss,
    copoLoss,
    anchorLoss,
    mdpoLoss,
    activeLoss,
    dpoVisualSensitivity,
    mdpoVisualSensitivity,
    activeVisualSensitivity,
    visualSensitivityGain,
    dpoEffectiveMargin,
    mdpoEffectiveMargin,
    activeEffectiveMargin,
    dpoHallucinationProb,
    mdpoHallucinationProb,
    activeHallucinationProb,
    hallucinationReduction,
  };
}

function getVisualPreferenceRegime(res: VisualPreferenceResult): {
  tone: RegimeTone;
  tag: string;
  text: string;
  meta: string;
} {
  if (res.imageSignal <= 0.35) {
    return {
      tone: 'danger',
      tag:
        res.imageSignal < 0
          ? 'Evidência visual contraditória'
          : 'Imagem ambígua · sinal visual fraco',
      text: `Com evidência visual em ${formatSignedPt(res.imageSignal, 2)} e β = ${formatPt(res.beta, 2)}, o contraste I vs. Ĩ carrega pouca informação (Δ_img = ${formatSignedPt(res.imageMargin, 2)}). Mesmo com mDPO, a alucinação guiada pelo prior permanece elevada (${formatPctPt(res.activeHallucinationProb, 1)}) — exige melhor resolução ou filtragem de dados.`,
      meta: `Δ_img = ${formatSignedPt(res.imageMargin, 2)}`,
    };
  }

  if (res.method === 'dpo' && res.responseMargin < 0) {
    return {
      tone: 'warn',
      tag: 'DPO padrão · prior linguístico domina',
      text: `O viés do prior (${formatPt(res.priorBias, 2)}) supera a evidência visual (${formatPt(res.imageSignal, 2)}), deixando Δ_resp = ${formatSignedPt(res.responseMargin, 2)} e risco de alucinação em ${formatPctPt(res.dpoHallucinationProb, 1)}. Sem o termo condicional CoPO, o gradiente visual fica limitado a ${formatPt(res.dpoVisualSensitivity, 3)}.`,
      meta: `P_hal = ${formatPctPt(res.dpoHallucinationProb, 1)}`,
    };
  }

  if (res.method === 'mdpo' && res.responseMargin < 0 && res.mdpoEffectiveMargin >= 0) {
    return {
      tone: 'ok',
      tag: 'mDPO · âncora condicional reverte o prior',
      text: `Embora Δ_resp = ${formatSignedPt(res.responseMargin, 2)} fosse negativo no DPO padrão, o contraste condicional I vs. Ĩ injeta Δ_img = ${formatSignedPt(res.imageMargin, 2)} e eleva a margem efetiva para ${formatSignedPt(res.mdpoEffectiveMargin, 2)}, derrubando a alucinação de ${formatPctPt(res.dpoHallucinationProb, 1)} para ${formatPctPt(res.mdpoHallucinationProb, 1)}.`,
      meta: `ganho visual ${formatPt(res.visualSensitivityGain, 2)}×`,
    };
  }

  if (res.activeEffectiveMargin >= 0) {
    return {
      tone: 'ok',
      tag:
        res.method === 'mdpo'
          ? 'mDPO · ancoragem visual sólida'
          : 'DPO padrão · evidência visual suficiente',
      text: `A evidência visual (${formatPt(res.imageSignal, 2)}) sustenta margem efetiva positiva (${formatSignedPt(res.activeEffectiveMargin, 2)}) e mantém a probabilidade estimada de alucinação em ${formatPctPt(res.activeHallucinationProb, 1)}. No mDPO, a sensibilidade ao sinal visual é ${formatPt(res.visualSensitivityGain, 2)}× maior.`,
      meta: `P_hal = ${formatPctPt(res.activeHallucinationProb, 1)}`,
    };
  }

  return {
    tone: 'warn',
    tag: 'mDPO · prior muito acima da evidência',
    text: `O mDPO amplia a sensibilidade visual em ${formatPt(res.visualSensitivityGain, 2)}× e reduz a alucinação de ${formatPctPt(res.dpoHallucinationProb, 1)} para ${formatPctPt(res.mdpoHallucinationProb, 1)}, mas o viés linguístico (${formatPt(res.priorBias, 2)}) ainda excede o dobro do sinal visual (${formatPt(res.imageSignal, 2)}).`,
    meta: `Δ_efet = ${formatSignedPt(res.mdpoEffectiveMargin, 2)}`,
  };
}

const METHOD_OPTIONS: readonly { id: VisualPrefMethod; label: string }[] = [
  { id: 'dpo', label: 'DPO padrão (só texto preferido vs. rejeitado)' },
  { id: 'mdpo', label: 'mDPO (com âncora condicional de imagem)' },
];

const SELECTOR_GROUP_STYLE: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  gap: '6px',
  minWidth: 0,
};

const SELECTOR_LABEL_STYLE: CSSProperties = {
  fontSize: '0.84rem',
  fontWeight: 600,
  color: 'var(--ink)',
  lineHeight: 1.3,
};

const SELECTOR_ROW_STYLE: CSSProperties = {
  display: 'flex',
  flexWrap: 'wrap',
  gap: '8px',
};

const LEGEND_ITEM_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: '6px',
  fontSize: '0.75rem',
  color: 'var(--ink)',
};

function VisualPreferenceLab(props: VisualPreferenceLabProps): JSX.Element {
  const initialState = useMemo<VisualPreferenceLabProps>(
    () => ({
      method: props.method ?? DEFAULT_VISUAL_PREFERENCE_PROPS.method,
      beta: clamp(props.beta ?? DEFAULT_VISUAL_PREFERENCE_PROPS.beta, 0.05, 0.6),
      priorBias: clamp(
        props.priorBias ?? DEFAULT_VISUAL_PREFERENCE_PROPS.priorBias,
        0,
        4.0,
      ),
      imageSignal: clamp(
        props.imageSignal ?? DEFAULT_VISUAL_PREFERENCE_PROPS.imageSignal,
        -1.0,
        4.0,
      ),
    }),
    [props.method, props.beta, props.priorBias, props.imageSignal],
  );

  const [state, setState, resetState] =
    useSyncedProps<VisualPreferenceLabProps>(initialState);
  const res = useMemo(() => computeVisualPreference(state), [state]);
  const regime = useMemo(() => getVisualPreferenceRegime(res), [res]);

  const activePresetId = useMemo<VisualPrefPresetId | null>(() => {
    for (const preset of VISUAL_PREFERENCE_PRESETS) {
      const p = preset.params;
      if (
        p.method === state.method &&
        Math.abs(p.beta - state.beta) < 1e-6 &&
        Math.abs(p.priorBias - state.priorBias) < 1e-6 &&
        Math.abs(p.imageSignal - state.imageSignal) < 1e-6
      ) {
        return preset.id;
      }
    }
    return null;
  }, [state]);

  const isDefaultState =
    state.method === initialState.method &&
    Math.abs(state.beta - initialState.beta) < 1e-6 &&
    Math.abs(state.priorBias - initialState.priorBias) < 1e-6 &&
    Math.abs(state.imageSignal - initialState.imageSignal) < 1e-6;

  const handleSelectPreset = (presetId: string): void => {
    const found = VISUAL_PREFERENCE_PRESETS.find((item) => item.id === presetId);
    if (!found) return;
    setState({ ...found.params });
  };

  // Escala simétrica para o gráfico divergente de forças e margens
  const marginMaxAbs = useMemo(() => {
    const maxVal = Math.max(
      Math.abs(res.beta * res.priorBias),
      Math.abs(res.imageMargin),
      Math.abs(res.responseMargin),
      Math.abs(res.mdpoEffectiveMargin),
      1.0,
    );
    return maxVal * 1.18;
  }, [res]);

  const balanceBars = useMemo(
    () => [
      {
        id: 'prior',
        label: 'Prior linguístico (−β·b)',
        value: -res.beta * res.priorBias,
        color: CHART_COLORS[1],
        dashed: true,
        active: true,
      },
      {
        id: 'visual',
        label: 'Evidência visual (+β·s)',
        value: res.imageMargin,
        color: CHART_COLORS[2],
        dashed: false,
        active: true,
      },
      {
        id: 'dpo-margin',
        label: 'Margem DPO (Δ_resp)',
        value: res.responseMargin,
        color: CHART_COLORS[0],
        dashed: state.method !== 'dpo',
        active: state.method === 'dpo',
      },
      {
        id: 'mdpo-margin',
        label: 'Margem mDPO (Δ_resp+Δ_img)',
        value: res.mdpoEffectiveMargin,
        color: CHART_COLORS[3],
        dashed: state.method !== 'mdpo',
        active: state.method === 'mdpo',
      },
    ],
    [res, state.method],
  );

  // Escala das barras de perda
  const maxLossVal = useMemo(
    () => Math.max(res.mdpoLoss, res.dpoLoss, 1.5) * 1.12,
    [res.mdpoLoss, res.dpoLoss],
  );

  const lossBars = useMemo(
    () => [
      {
        id: 'l-dpo',
        label: 'ℒ_DPO (resp. y_w vs. y_l)',
        sublabel: `Δ_resp = ${formatSignedPt(res.responseMargin, 2)}`,
        value: res.dpoLoss,
        color: CHART_COLORS[0],
        included: true,
        dashed: false,
      },
      {
        id: 'l-copo',
        label: 'ℒ_CoPO (imagem I vs. Ĩ)',
        sublabel: `Δ_img = ${formatSignedPt(res.imageMargin, 2)}`,
        value: res.copoLoss,
        color: CHART_COLORS[2],
        included: state.method === 'mdpo',
        dashed: state.method !== 'mdpo',
      },
      {
        id: 'l-anchor',
        label: 'ℒ_anchor (âncora δ = 0,25)',
        sublabel: `Δ_anc = ${formatSignedPt(res.anchorMargin, 2)}`,
        value: res.anchorLoss,
        color: CHART_COLORS[3],
        included: state.method === 'mdpo',
        dashed: state.method !== 'mdpo',
      },
      {
        id: 'l-total',
        label: state.method === 'mdpo' ? 'ℒ_mDPO total (soma ativa)' : 'ℒ_mDPO total (inativa)',
        sublabel: `|∂ℒ/∂s| = ${formatPt(res.mdpoVisualSensitivity, 3)}`,
        value: res.mdpoLoss,
        color: CHART_COLORS[5],
        included: state.method === 'mdpo',
        dashed: state.method !== 'mdpo',
      },
    ],
    [res, state.method],
  );

  return (
    <LabShell
      ariaLabel="Laboratório interativo de alinhamento de preferências visuais DPO e mDPO"
      title="Laboratório de Alinhamento Visual: DPO Padrão vs. mDPO Condicional"
      subtitle="Investigue quando o viés do prior linguístico sobrepuja a evidência da imagem no DPO e como a preferência condicional de imagem (CoPO + âncora) restaura o gradiente visual."
      presets={VISUAL_PREFERENCE_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          <strong>Modelo analítico (mDPO):</strong> <code>Δ_resp = β·(s_img − b_prior)</code>,{' '}
          <code>Δ_img = β·s_img</code> (contraste imagem real <code>I</code> vs. corrompida{' '}
          <code>Ĩ</code>, cancelando o <em>prior</em> textual) e{' '}
          <code>ℒ_mDPO = ℒ_DPO + ℒ_CoPO + ℒ_anchor</code> com âncora{' '}
          <code>δ = 0,25</code>.
        </>
      }
    >
      <RegimeBanner tone={regime.tone} tag={regime.tag} meta={regime.meta}>
        {regime.text}
      </RegimeBanner>

      {/* Seletor discreto: Objetivo de alinhamento visual */}
      <div
        style={{
          display: 'flex',
          flexDirection: 'column',
          gap: '10px',
          paddingBottom: '12px',
          borderBottom: '1px solid var(--line)',
        }}
      >
        <div style={SELECTOR_GROUP_STYLE}>
          <span className="wlab-slider-label" style={SELECTOR_LABEL_STYLE}>
            Objetivo de alinhamento visual
          </span>
          <div style={SELECTOR_ROW_STYLE} role="group" aria-label="Objetivo de alinhamento visual">
            {METHOD_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className="wlab-preset-btn"
                aria-pressed={state.method === opt.id}
                onClick={() => setState((prev) => ({ ...prev, method: opt.id }))}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Sliders */}
      <ControlsGrid cols={3}>
        <ParamSlider
          label="Coeficiente de penalidade KL (β)"
          value={state.beta}
          min={0.05}
          max={0.6}
          step={0.05}
          formatValue={(v) => formatPt(v, 2)}
          showBounds
          hint="Controla a rigidez em relação à política de referência π_ref e a escala das margens Δ."
          onChange={(next) => setState((prev) => ({ ...prev, beta: next }))}
        />
        <ParamSlider
          label="Viés do prior linguístico (sem imagem)"
          value={state.priorBias}
          min={0}
          max={4.0}
          step={0.1}
          formatValue={(v) => formatPt(v, 1)}
          showBounds
          hint="Preferência textual prévia pela resposta alucinada quando a imagem é ignorada."
          onChange={(next) => setState((prev) => ({ ...prev, priorBias: next }))}
        />
        <ParamSlider
          label="Evidência visual a favor da resposta fiel"
          value={state.imageSignal}
          min={-1.0}
          max={4.0}
          step={0.1}
          formatValue={(v) => formatSignedPt(v, 1)}
          showBounds
          hint="Ganho de log-razão fornecido pela imagem real I frente à imagem corrompida Ĩ."
          onChange={(next) => setState((prev) => ({ ...prev, imageSignal: next }))}
        />
      </ControlsGrid>

      {/* KPI Strip SEM columns={4} fixo — flui limpo em Mobile 390px */}
      <KpiStrip ariaLabel="Métricas de perda, margem, sensibilidade visual e probabilidade de alucinação">
        <KpiCard
          label={state.method === 'mdpo' ? 'Perda Total mDPO' : 'Perda DPO Padrão'}
          value={formatPt(res.activeLoss, 3)}
          sublabel={
            state.method === 'mdpo'
              ? `ℒ_DPO ${formatPt(res.dpoLoss, 2)} + CoPO ${formatPt(res.copoLoss, 2)} + anc ${formatPt(res.anchorLoss, 2)}`
              : `ℒ_mDPO paralela: ${formatPt(res.mdpoLoss, 3)}`
          }
          tone="accent"
        />
        <KpiCard
          label="Margem Efetiva"
          value={formatSignedPt(res.activeEffectiveMargin, 2)}
          sublabel={`Δ_resp ${formatSignedPt(res.responseMargin, 2)} · Δ_img ${formatSignedPt(res.imageMargin, 2)}`}
          tone={res.activeEffectiveMargin >= 0.25 ? 'ok' : res.activeEffectiveMargin >= 0 ? 'info' : 'warn'}
        />
        <KpiCard
          label="Sensibilidade Visual"
          value={formatPt(res.activeVisualSensitivity, 3)}
          sublabel={`|∂ℒ/∂s| · mDPO ${formatPt(res.visualSensitivityGain, 2)}× sobre DPO`}
          tone={state.method === 'mdpo' ? 'ok' : 'neutral'}
        />
        <KpiCard
          label="Prob. de Alucinação"
          value={formatPctPt(res.activeHallucinationProb, 1)}
          sublabel={
            state.method === 'mdpo'
              ? `DPO seria ${formatPctPt(res.dpoHallucinationProb, 1)}`
              : `mDPO reduz para ${formatPctPt(res.mdpoHallucinationProb, 1)}`
          }
          tone={
            res.activeHallucinationProb <= 0.4
              ? 'ok'
              : res.activeHallucinationProb <= 0.55
                ? 'warn'
                : 'danger'
          }
        />
      </KpiStrip>

      {/* Painel 1: Balanço Prior vs Evidência Visual + Gauge de Alucinação */}
      <VizPanel
        title="1. Balanço Prior Linguístico vs. Evidência Visual e Probabilidade de Alucinação"
        subtitle="A barra negativa puxa o modelo para o atalho textual; a barra positiva ancora na imagem real I"
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="14" height="10" viewBox="0 0 14 10" aria-hidden="true">
                <rect
                  x="1"
                  y="1"
                  width="12"
                  height="8"
                  rx="2"
                  fill={CHART_COLORS[1]}
                  fillOpacity="0.32"
                  stroke={CHART_COLORS[1]}
                  strokeWidth="1.4"
                  strokeDasharray="3 2"
                />
              </svg>
              Prior linguístico (−β·b)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="14" height="10" viewBox="0 0 14 10" aria-hidden="true">
                <rect
                  x="1"
                  y="1"
                  width="12"
                  height="8"
                  rx="2"
                  fill={CHART_COLORS[2]}
                  fillOpacity="0.45"
                  stroke={CHART_COLORS[2]}
                  strokeWidth="1.4"
                />
              </svg>
              Evidência visual (+β·s)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="14" height="10" viewBox="0 0 14 10" aria-hidden="true">
                <rect
                  x="1"
                  y="1"
                  width="12"
                  height="8"
                  rx="2"
                  fill={CHART_COLORS[3]}
                  fillOpacity="0.45"
                  stroke={CHART_COLORS[3]}
                  strokeWidth="1.4"
                />
              </svg>
              Margem mDPO
            </span>
          </>
        }
        caption="Margens à direita do eixo zero favorecem a resposta fiel à imagem (P_hal < 50%); margens à esquerda cedem ao prior textual."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 232"
          role="img"
          aria-label={`Balanço entre prior linguístico e evidência visual: margem DPO ${formatSignedPt(res.responseMargin, 2)}, margem mDPO ${formatSignedPt(res.mdpoEffectiveMargin, 2)}, probabilidade de alucinação DPO ${formatPctPt(res.dpoHallucinationProb, 1)} e mDPO ${formatPctPt(res.mdpoHallucinationProb, 1)}.`}
        >
          {(() => {
            const labelRight = 176;
            const plotLeft = 186;
            const plotWidth = 276;
            const zeroX = plotLeft + plotWidth / 2;
            const halfW = plotWidth / 2;
            const rowH = 34;

            return (
              <g>
                {/* Cabeçalho de direção */}
                <text
                  x={plotLeft + 4}
                  y={14}
                  fill={SVG_TOKENS.warn}
                  fontSize="10"
                  fontWeight="700"
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  ← Domínio do prior (alucina)
                </text>
                <text
                  x={plotLeft + plotWidth - 4}
                  y={14}
                  textAnchor="end"
                  fill={SVG_TOKENS.ok}
                  fontSize="10"
                  fontWeight="700"
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  Fiel à imagem →
                </text>

                {/* Fundo da área divergente */}
                <rect
                  x={plotLeft}
                  y={22}
                  width={plotWidth}
                  height={140}
                  rx="6"
                  fill={SVG_TOKENS.surface}
                />

                {/* Eixo zero central */}
                <line
                  x1={zeroX}
                  y1={20}
                  x2={zeroX}
                  y2={164}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth="1.4"
                  strokeDasharray="3 2"
                />

                {balanceBars.map((bar, idx) => {
                  const y = 30 + idx * rowH;
                  const frac = clamp(bar.value / marginMaxAbs, -1, 1);
                  const w = Math.max(3, Math.abs(frac) * (halfW - 6));
                  const barX = frac >= 0 ? zeroX : zeroX - w;

                  return (
                    <g key={bar.id}>
                      <text
                        x={labelRight}
                        y={y + 15}
                        textAnchor="end"
                        fill={bar.active ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                        fontSize="10.5"
                        fontWeight={bar.active ? '700' : '500'}
                        fontFamily={SVG_TOKENS.fontSans}
                      >
                        {bar.label}
                      </text>

                      <rect
                        x={barX}
                        y={y + 2}
                        width={w}
                        height={19}
                        rx="3.5"
                        fill={bar.color}
                        fillOpacity={bar.active ? '0.78' : '0.32'}
                        stroke={bar.color}
                        strokeWidth={bar.active ? '1.6' : '1.1'}
                        strokeDasharray={bar.dashed ? '4 2' : undefined}
                      />

                      <text
                        x={plotLeft + plotWidth + 10}
                        y={y + 15}
                        fill={bar.active ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                        fontSize="10.5"
                        fontWeight={bar.active ? '700' : '600'}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatSignedPt(bar.value, 2)}
                      </text>
                    </g>
                  );
                })}

                {/* Faixa inferior: Comparativo de Probabilidade de Alucinação DPO vs mDPO */}
                <line
                  x1="12"
                  y1="174"
                  x2="528"
                  y2="174"
                  stroke={SVG_TOKENS.line}
                  strokeWidth="1"
                />

                {/* Barra DPO */}
                <text
                  x="176"
                  y="194"
                  textAnchor="end"
                  fill={state.method === 'dpo' ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                  fontSize="10.5"
                  fontWeight={state.method === 'dpo' ? '700' : '500'}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  Alucinação P_hal (DPO)
                </text>
                <rect
                  x={plotLeft}
                  y="184"
                  width={plotWidth}
                  height="13"
                  rx="4"
                  fill={SVG_TOKENS.surface}
                  stroke={SVG_TOKENS.line}
                  strokeWidth="1"
                />
                <rect
                  x={plotLeft}
                  y="184"
                  width={Math.max(4, res.dpoHallucinationProb * plotWidth)}
                  height="13"
                  rx="4"
                  fill={CHART_COLORS[0]}
                  fillOpacity={state.method === 'dpo' ? '0.82' : '0.35'}
                  stroke={CHART_COLORS[0]}
                  strokeWidth="1.2"
                />
                <text
                  x={plotLeft + plotWidth + 10}
                  y="194"
                  fill={state.method === 'dpo' ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                  fontSize="10.5"
                  fontWeight={state.method === 'dpo' ? '700' : '600'}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPctPt(res.dpoHallucinationProb, 1)}
                </text>

                {/* Barra mDPO */}
                <text
                  x="176"
                  y="216"
                  textAnchor="end"
                  fill={state.method === 'mdpo' ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                  fontSize="10.5"
                  fontWeight={state.method === 'mdpo' ? '700' : '500'}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  Alucinação P_hal (mDPO)
                </text>
                <rect
                  x={plotLeft}
                  y="206"
                  width={plotWidth}
                  height="13"
                  rx="4"
                  fill={SVG_TOKENS.surface}
                  stroke={SVG_TOKENS.line}
                  strokeWidth="1"
                />
                <rect
                  x={plotLeft}
                  y="206"
                  width={Math.max(4, res.mdpoHallucinationProb * plotWidth)}
                  height="13"
                  rx="4"
                  fill={CHART_COLORS[3]}
                  fillOpacity={state.method === 'mdpo' ? '0.82' : '0.35'}
                  stroke={CHART_COLORS[3]}
                  strokeWidth="1.2"
                />
                <text
                  x={plotLeft + plotWidth + 10}
                  y="216"
                  fill={state.method === 'mdpo' ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                  fontSize="10.5"
                  fontWeight={state.method === 'mdpo' ? '700' : '600'}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatPctPt(res.mdpoHallucinationProb, 1)}
                </text>

                {/* Linha de limiar 50% nos medidores */}
                <line
                  x1={zeroX}
                  y1="181"
                  x2={zeroX}
                  y2="222"
                  stroke={SVG_TOKENS.warn}
                  strokeWidth="1.3"
                  strokeDasharray="2 2"
                />
                <text
                  x={zeroX}
                  y="231"
                  textAnchor="middle"
                  fill={SVG_TOKENS.muted}
                  fontSize="10"
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  50%
                </text>
              </g>
            );
          })()}
        </svg>
      </VizPanel>

      {/* Painel 2: Decomposição das Componentes de Perda */}
      <VizPanel
        title="2. Decomposição da Perda (ℒ_DPO, ℒ_CoPO, ℒ_anchor) e Sensibilidade Visual"
        subtitle="Termos com borda cheia entram na perda ativa; termos tracejados ficam desligados no DPO puro"
        caption="No mDPO, ℒ_CoPO depende exclusivamente de Δ_img = β·s_img (invariante ao viés textual b_prior), garantindo gradiente direto para a visão."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 184"
          role="img"
          aria-label={`Decomposição de perdas: DPO ${formatPt(res.dpoLoss, 3)}, CoPO ${formatPt(res.copoLoss, 3)}, âncora ${formatPt(res.anchorLoss, 3)} e mDPO total ${formatPt(res.mdpoLoss, 3)}.`}
        >
          {(() => {
            const labelW = 178;
            const barLeft = labelW + 10;
            const barMaxW = 272;
            const rowH = 40;

            return (
              <g>
                {lossBars.map((bar, idx) => {
                  const y = 14 + idx * rowH;
                  const barW = Math.max(4, (bar.value / maxLossVal) * barMaxW);

                  return (
                    <g key={bar.id}>
                      <text
                        x={labelW}
                        y={y + 13}
                        textAnchor="end"
                        fill={bar.included ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                        fontSize="10.5"
                        fontWeight={bar.included ? '700' : '500'}
                        fontFamily={SVG_TOKENS.fontSans}
                      >
                        {bar.label}
                      </text>
                      <text
                        x={labelW}
                        y={y + 27}
                        textAnchor="end"
                        fill={SVG_TOKENS.muted}
                        fontSize="10"
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {bar.sublabel}
                      </text>

                      <rect
                        x={barLeft}
                        y={y + 4}
                        width={barMaxW}
                        height="20"
                        rx="4"
                        fill={SVG_TOKENS.surface}
                      />
                      <rect
                        x={barLeft}
                        y={y + 4}
                        width={barW}
                        height="20"
                        rx="4"
                        fill={bar.color}
                        fillOpacity={bar.included ? '0.82' : '0.26'}
                        stroke={bar.color}
                        strokeWidth={bar.included ? '1.7' : '1.1'}
                        strokeDasharray={bar.dashed ? '4 2.5' : undefined}
                      />

                      <text
                        x={barLeft + barMaxW + 10}
                        y={y + 18}
                        fill={bar.included ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                        fontSize="11"
                        fontWeight={bar.included ? '700' : '600'}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatPt(bar.value, 3)}
                      </text>
                    </g>
                  );
                })}
              </g>
            );
          })()}
        </svg>
      </VizPanel>
    </LabShell>
  );
}

export const visualPreferenceLabWidget: WidgetDefinition<VisualPreferenceLabProps> = {
  id: 'visual-preference-lab',
  bookSlug: 'visao-linguagem-vlms',
  kind: 'interactive_lab',
  title: 'Laboratório de Alinhamento Visual: DPO Padrão vs. mDPO Condicional',
  propsSchema: visualPreferenceLabPropsSchema,
  defaultProps: DEFAULT_VISUAL_PREFERENCE_PROPS,
  Component: VisualPreferenceLab,
};

export default visualPreferenceLabWidget;
