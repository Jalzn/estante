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
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const CONTRASTIVE_LOSS_TYPES = ['infonce', 'siglip'] as const;
export type ContrastiveLossType = (typeof CONTRASTIVE_LOSS_TYPES)[number];

export const POSITIVE_DIAG_SIM = 0.85;
export const EASY_NEGATIVE_SIM = 0.10;
export const MATRIX_BATCH_SIZE = 4;

export const contrastiveClipLabPropsSchema = z
  .object({
    lossType: z.enum(CONTRASTIVE_LOSS_TYPES).default('infonce'),
    temperature: z.number().finite().min(0.01).max(0.5).default(0.07),
    siglipBias: z.number().finite().min(-15).max(0).default(-10),
    hardNegativeSim: z.number().finite().min(0).max(0.95).default(0.6),
  })
  .strict();

export type ContrastiveClipLabProps = z.infer<typeof contrastiveClipLabPropsSchema>;

export const DEFAULT_CONTRASTIVE_CLIP_PROPS: ContrastiveClipLabProps = {
  lossType: 'infonce',
  temperature: 0.07,
  siglipBias: -10,
  hardNegativeSim: 0.6,
};

export const CONTRASTIVE_PRESET_IDS = ['clip-padrao', 'temp-alta', 'siglip-hard'] as const;
export type ContrastivePresetId = (typeof CONTRASTIVE_PRESET_IDS)[number];

export interface ContrastivePreset extends LabPresetItem {
  id: ContrastivePresetId;
  params: ContrastiveClipLabProps;
}

export const CONTRASTIVE_CLIP_PRESETS: readonly ContrastivePreset[] = [
  {
    id: 'clip-padrao',
    label: 'CLIP padrão (τ = 0,07)',
    title: 'Configuração clássica do CLIP com InfoNCE simétrica, τ = 0,07 e negativos difíceis em 0,60',
    params: {
      lossType: 'infonce',
      temperature: 0.07,
      siglipBias: -10,
      hardNegativeSim: 0.6,
    },
  },
  {
    id: 'temp-alta',
    label: 'Temperatura alta (suave)',
    title: 'Temperatura elevada (τ = 0,35) suaviza o softmax, aumenta a entropia e dilui o gradiente dos negativos difíceis',
    params: {
      lossType: 'infonce',
      temperature: 0.35,
      siglipBias: -10,
      hardNegativeSim: 0.6,
    },
  },
  {
    id: 'siglip-hard',
    label: 'SigLIP (b = −10, negativos difíceis)',
    title: 'Perda sigmoide pareada do SigLIP com viés b = −10 e negativos difíceis fortes (0,78) sem normalização global',
    params: {
      lossType: 'siglip',
      temperature: 0.07,
      siglipBias: -10,
      hardNegativeSim: 0.78,
    },
  },
] as const;

export type CellRole = 'positive' | 'hard_negative' | 'easy_negative';

export interface ContrastiveMatrixResult {
  lossType: ContrastiveLossType;
  temperature: number;
  logitScale: number;
  siglipBias: number;
  hardNegativeSim: number;
  /** Matriz 4×4 de similaridade cosseno bruta s_ij = v_i · t_j. */
  cosineMatrix: number[][];
  /** Papel semântico de cada célula (i, j) na matriz 4×4. */
  cellRoles: CellRole[][];
  /** Matriz 4×4 de probabilidades softmax por linha (InfoNCE). */
  infonceProbs: number[][];
  /** Matriz 4×4 de probabilidades sigmoides σ(t·s_ij + b) (SigLIP). */
  siglipProbs: number[][];
  /** Matriz exibida no heatmap conforme o modo ativo. */
  activeProbs: number[][];
  /** Perda InfoNCE simétrica: 0,5 * (CE_linha + CE_coluna). */
  infonceLoss: number;
  /** Perda sigmoide pareada do SigLIP: (1/B) Σ_{i,j} log(1 + exp(-z_ij (t·s_ij + b))). */
  siglipLoss: number;
  /** Perda da função selecionada no controle. */
  activeLoss: number;
  /** Probabilidade média na diagonal (softmax no CLIP; sigmoide no SigLIP). */
  avgDiagProb: number;
  /** Probabilidade média na diagonal para InfoNCE. */
  infonceDiagProb: number;
  /** Probabilidade média na diagonal para SigLIP. */
  siglipDiagProb: number;
  /** Entropia normalizada das linhas da distribuição softmax InfoNCE ∈ [0, 1]. */
  normalizedEntropy: number;
  /** Magnitude do gradiente |∂ℒ/∂s_hard| no modo ativo (escala por célula negativa difícil). */
  hardNegGrad: number;
  /** Magnitude do gradiente |∂ℒ/∂s_easy| no modo ativo (célula negativa fácil). */
  easyNegGrad: number;
  /** Gradiente no negativo difícil sob InfoNCE (p_hard / τ). */
  infonceHardNegGrad: number;
  /** Gradiente no negativo fácil sob InfoNCE (p_easy / τ). */
  infonceEasyNegGrad: number;
  /** Gradiente no negativo difícil sob SigLIP (σ(t·s_hard + b) · t). */
  siglipHardNegGrad: number;
  /** Gradiente no negativo fácil sob SigLIP (σ(t·s_easy + b) · t). */
  siglipEasyNegGrad: number;
  /** Razão entre o gradiente do negativo difícil e o do negativo fácil no modo ativo. */
  hardToEasyGradRatio: number;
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

function softmax(values: readonly number[]): number[] {
  const maxVal = Math.max(...values);
  const exps = values.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((acc, v) => acc + v, 0);
  return exps.map((v) => v / sum);
}

/**
 * Calcula a matriz contrastiva 4×4 (diagonal positiva 0,85, negativos difíceis em pares
 * adjacentes e negativos fáceis em 0,10), retornando InfoNCE simétrica, SigLIP pareada,
 * probabilidade média na diagonal, entropia normalizada das linhas e gradientes nos negativos.
 */
export function computeContrastiveMatrix(
  rawParams: ContrastiveClipLabProps,
): ContrastiveMatrixResult {
  const lossType: ContrastiveLossType = rawParams.lossType === 'siglip' ? 'siglip' : 'infonce';
  const temperature = clamp(rawParams.temperature, 0.01, 0.5);
  const siglipBias = clamp(rawParams.siglipBias, -15, 0);
  const hardNegativeSim = clamp(rawParams.hardNegativeSim, 0, 0.95);
  const logitScale = 1 / temperature;

  // Estrutura simétrica 4×4:
  // Diagonal (i === j): 0,85 (positivo)
  // Pares adjacentes (0,1), (1,0), (2,3), (3,2): hardNegativeSim (negativo difícil)
  // Demais pares fora da diagonal: 0,10 (negativo fácil)
  const cosineMatrix: number[][] = [];
  const cellRoles: CellRole[][] = [];

  for (let i = 0; i < MATRIX_BATCH_SIZE; i += 1) {
    const row: number[] = [];
    const roles: CellRole[] = [];
    for (let j = 0; j < MATRIX_BATCH_SIZE; j += 1) {
      if (i === j) {
        row.push(POSITIVE_DIAG_SIM);
        roles.push('positive');
      } else if (Math.floor(i / 2) === Math.floor(j / 2)) {
        row.push(hardNegativeSim);
        roles.push('hard_negative');
      } else {
        row.push(EASY_NEGATIVE_SIM);
        roles.push('easy_negative');
      }
    }
    cosineMatrix.push(row);
    cellRoles.push(roles);
  }

  // 1. InfoNCE simétrica (linha e coluna)
  const infonceProbs: number[][] = cosineMatrix.map((row) =>
    softmax(row.map((s) => s * logitScale)),
  );
  const colProbs: number[][] = Array.from({ length: MATRIX_BATCH_SIZE }, (_, j) =>
    softmax(cosineMatrix.map((row) => row[j] * logitScale)),
  );

  let rowCeSum = 0;
  let colCeSum = 0;
  let diagProbSum = 0;
  let normEntropySum = 0;
  const maxEntropy = Math.log(MATRIX_BATCH_SIZE);

  for (let i = 0; i < MATRIX_BATCH_SIZE; i += 1) {
    const pii = Math.max(infonceProbs[i][i], 1e-15);
    const qii = Math.max(colProbs[i][i], 1e-15);
    rowCeSum += -Math.log(pii);
    colCeSum += -Math.log(qii);
    diagProbSum += infonceProbs[i][i];

    let h = 0;
    for (let j = 0; j < MATRIX_BATCH_SIZE; j += 1) {
      const p = infonceProbs[i][j];
      if (p > 1e-15) {
        h += -p * Math.log(p);
      }
    }
    normEntropySum += h / maxEntropy;
  }

  const infonceLoss = 0.5 * (rowCeSum / MATRIX_BATCH_SIZE + colCeSum / MATRIX_BATCH_SIZE);
  const infonceDiagProb = diagProbSum / MATRIX_BATCH_SIZE;
  const normalizedEntropy = clamp(normEntropySum / MATRIX_BATCH_SIZE, 0, 1);

  // Gradiente |∂ℒ_row / ∂s_ij| = p_ij / τ para j ≠ i
  const infonceHardNegGrad = infonceProbs[0][1] * logitScale;
  const infonceEasyNegGrad = infonceProbs[0][2] * logitScale;

  // 2. Perda Sigmoide Pareada (SigLIP)
  const siglipProbs: number[][] = [];
  let siglipLossSum = 0;
  let siglipDiagSum = 0;

  for (let i = 0; i < MATRIX_BATCH_SIZE; i += 1) {
    const probRow: number[] = [];
    for (let j = 0; j < MATRIX_BATCH_SIZE; j += 1) {
      const logit = logitScale * cosineMatrix[i][j] + siglipBias;
      const prob = stableSigmoid(logit);
      probRow.push(prob);

      const z = i === j ? 1 : -1;
      siglipLossSum += softplus(-z * logit);
      if (i === j) {
        siglipDiagSum += prob;
      }
    }
    siglipProbs.push(probRow);
  }

  const siglipLoss = siglipLossSum / MATRIX_BATCH_SIZE;
  const siglipDiagProb = siglipDiagSum / MATRIX_BATCH_SIZE;

  // Gradiente por célula negativa |∂(log(1 + e^(t·s + b))) / ∂s| = σ(t·s + b) · t
  const siglipHardNegGrad = siglipProbs[0][1] * logitScale;
  const siglipEasyNegGrad = siglipProbs[0][2] * logitScale;

  const activeLoss = lossType === 'infonce' ? infonceLoss : siglipLoss;
  const avgDiagProb = lossType === 'infonce' ? infonceDiagProb : siglipDiagProb;
  const activeProbs = lossType === 'infonce' ? infonceProbs : siglipProbs;
  const hardNegGrad = lossType === 'infonce' ? infonceHardNegGrad : siglipHardNegGrad;
  const easyNegGrad = lossType === 'infonce' ? infonceEasyNegGrad : siglipEasyNegGrad;
  const hardToEasyGradRatio = easyNegGrad > 1e-9 ? hardNegGrad / easyNegGrad : 9999;

  return {
    lossType,
    temperature,
    logitScale,
    siglipBias,
    hardNegativeSim,
    cosineMatrix,
    cellRoles,
    infonceProbs,
    siglipProbs,
    activeProbs,
    infonceLoss,
    siglipLoss,
    activeLoss,
    avgDiagProb,
    infonceDiagProb,
    siglipDiagProb,
    normalizedEntropy,
    hardNegGrad,
    easyNegGrad,
    infonceHardNegGrad,
    infonceEasyNegGrad,
    siglipHardNegGrad,
    siglipEasyNegGrad,
    hardToEasyGradRatio,
  };
}

function getContrastiveRegime(res: ContrastiveMatrixResult): {
  tone: RegimeTone;
  tag: string;
  text: string;
  meta: string;
} {
  if (res.lossType === 'siglip') {
    const threshold = -res.siglipBias * res.temperature;
    if (res.hardNegativeSim >= threshold) {
      return {
        tone: 'warn',
        tag: 'SigLIP · negativo difícil acima do limiar',
        text: `Com b = ${formatPt(res.siglipBias, 1)} e τ = ${formatPt(res.temperature, 2)}, o limiar de decisão sigmoide fica em s* = −b·τ = ${formatPt(threshold, 2)}. Como o negativo difícil (${formatPt(res.hardNegativeSim, 2)}) ultrapassa s*, a célula ativa forte penalidade independente (|∂ℒ/∂s| = ${formatPt(res.siglipHardNegGrad, 2)}) sem precisar de All-Gather global.`,
        meta: `limiar s* = ${formatPt(threshold, 2)}`,
      };
    }
    return {
      tone: 'ok',
      tag: 'SigLIP · separação pareada estável',
      text: `Cada par (vᵢ, tⱼ) é classificado de forma independente em torno de s* = ${formatPt(threshold, 2)}. A diagonal positiva mantém σ = ${formatPctPt(res.siglipDiagProb, 1)} enquanto os negativos fáceis ficam praticamente saturados em zero.`,
      meta: `limiar s* = ${formatPt(threshold, 2)}`,
    };
  }

  if (res.temperature >= 0.25) {
    return {
      tone: 'info',
      tag: 'InfoNCE · regime suave (τ elevado)',
      text: `Temperatura alta (τ = ${formatPt(res.temperature, 2)}) achata os logits e eleva a entropia normalizada para ${formatPctPt(res.normalizedEntropy, 1)}. O modelo desperdiça massa de gradiente em negativos fáceis e perde contraste na diagonal (${formatPctPt(res.infonceDiagProb, 1)}).`,
      meta: `H_norm = ${formatPctPt(res.normalizedEntropy, 1)}`,
    };
  }

  if (res.hardNegativeSim >= 0.8 && res.temperature <= 0.08) {
    return {
      tone: 'danger',
      tag: 'InfoNCE · colisão com negativo difícil',
      text: `Com τ = ${formatPt(res.temperature, 2)} e negativo difícil em ${formatPt(res.hardNegativeSim, 2)} (quase igual à diagonal 0,85), o softmax amplifica violentamente o gradiente de repulsão (|∂ℒ/∂s| = ${formatPt(res.infonceHardNegGrad, 2)}), típica zona de tensão em pares composicionais.`,
      meta: `|∇_hard| = ${formatPt(res.infonceHardNegGrad, 2)}`,
    };
  }

  return {
    tone: 'ok',
    tag: 'InfoNCE · foco seletivo no negativo difícil',
    text: `Com τ = ${formatPt(res.temperature, 2)} (1/τ = ${formatPt(res.logitScale, 1)}), a diagonal concentra ${formatPctPt(res.infonceDiagProb, 1)} da probabilidade e os negativos fáceis quase zeram, direcionando a repulsão quase inteira ao negativo difícil.`,
    meta: `1/τ = ${formatPt(res.logitScale, 1)}`,
  };
}

const LOSS_OPTIONS: readonly { id: ContrastiveLossType; label: string }[] = [
  { id: 'infonce', label: 'InfoNCE simétrica (CLIP)' },
  { id: 'siglip', label: 'Sigmoide pareada (SigLIP)' },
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

const ROW_LABELS = ['v₁', 'v₂', 'v₃', 'v₄'] as const;
const COL_LABELS = ['t₁', 't₂', 't₃', 't₄'] as const;

function ContrastiveClipLab(props: ContrastiveClipLabProps): JSX.Element {
  const initialState = useMemo<ContrastiveClipLabProps>(
    () => ({
      lossType: props.lossType ?? DEFAULT_CONTRASTIVE_CLIP_PROPS.lossType,
      temperature: clamp(
        props.temperature ?? DEFAULT_CONTRASTIVE_CLIP_PROPS.temperature,
        0.01,
        0.5,
      ),
      siglipBias: clamp(
        props.siglipBias ?? DEFAULT_CONTRASTIVE_CLIP_PROPS.siglipBias,
        -15,
        0,
      ),
      hardNegativeSim: clamp(
        props.hardNegativeSim ?? DEFAULT_CONTRASTIVE_CLIP_PROPS.hardNegativeSim,
        0,
        0.95,
      ),
    }),
    [props.lossType, props.temperature, props.siglipBias, props.hardNegativeSim],
  );

  const [state, setState, resetState] = useSyncedProps<ContrastiveClipLabProps>(initialState);
  const res = useMemo(() => computeContrastiveMatrix(state), [state]);
  const regime = useMemo(() => getContrastiveRegime(res), [res]);

  const activePresetId = useMemo<ContrastivePresetId | null>(() => {
    for (const preset of CONTRASTIVE_CLIP_PRESETS) {
      const p = preset.params;
      if (
        p.lossType === state.lossType &&
        Math.abs(p.temperature - state.temperature) < 1e-6 &&
        Math.abs(p.siglipBias - state.siglipBias) < 1e-6 &&
        Math.abs(p.hardNegativeSim - state.hardNegativeSim) < 1e-6
      ) {
        return preset.id;
      }
    }
    return null;
  }, [state]);

  const isDefaultState =
    state.lossType === initialState.lossType &&
    Math.abs(state.temperature - initialState.temperature) < 1e-6 &&
    Math.abs(state.siglipBias - initialState.siglipBias) < 1e-6 &&
    Math.abs(state.hardNegativeSim - initialState.hardNegativeSim) < 1e-6;

  const handleSelectPreset = (presetId: string): void => {
    const found = CONTRASTIVE_CLIP_PRESETS.find((item) => item.id === presetId);
    if (!found) return;
    setState({ ...found.params });
  };

  const maxGradBar = useMemo(() => {
    const m = Math.max(
      res.infonceHardNegGrad,
      res.infonceEasyNegGrad,
      res.siglipHardNegGrad,
      res.siglipEasyNegGrad,
      0.5,
    );
    return m * 1.15;
  }, [res]);

  const gradBars = useMemo(
    () => [
      {
        id: 'infonce-hard',
        label: 'InfoNCE · Neg. difícil',
        sublabel: `p = ${formatPt(res.infonceProbs[0][1], 3)}`,
        value: res.infonceHardNegGrad,
        color: CHART_COLORS[0],
        isActive: state.lossType === 'infonce',
        dashed: false,
      },
      {
        id: 'infonce-easy',
        label: 'InfoNCE · Neg. fácil',
        sublabel: `p = ${formatPt(res.infonceProbs[0][2], 3)}`,
        value: res.infonceEasyNegGrad,
        color: CHART_COLORS[5],
        isActive: state.lossType === 'infonce',
        dashed: true,
      },
      {
        id: 'siglip-hard',
        label: 'SigLIP · Neg. difícil',
        sublabel: `σ = ${formatPt(res.siglipProbs[0][1], 3)}`,
        value: res.siglipHardNegGrad,
        color: CHART_COLORS[2],
        isActive: state.lossType === 'siglip',
        dashed: false,
      },
      {
        id: 'siglip-easy',
        label: 'SigLIP · Neg. fácil',
        sublabel: `σ = ${formatPt(res.siglipProbs[0][2], 3)}`,
        value: res.siglipEasyNegGrad,
        color: CHART_COLORS[1],
        isActive: state.lossType === 'siglip',
        dashed: true,
      },
    ],
    [res, state.lossType],
  );

  return (
    <LabShell
      ariaLabel="Laboratório interativo de perda contrastiva CLIP InfoNCE e SigLIP sigmoide"
      title="Laboratório de Alinhamento Contrastivo: InfoNCE (CLIP) vs. Sigmoide (SigLIP)"
      subtitle="Explore como a temperatura τ, o viés sigmoide b e a proximidade de negativos difíceis alteram a matriz 4×4, a entropia e a concentração de gradiente na hiperesfera."
      presets={CONTRASTIVE_CLIP_PRESETS}
      activePresetId={activePresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          <strong>Matriz 4×4 de referência:</strong> diagonal positiva fixa em{' '}
          <code>cos = 0,85</code>, negativos fáceis em <code>0,10</code> e pares adjacentes{' '}
          <code>(v₁,t₂)</code>, <code>(v₂,t₁)</code>, <code>(v₃,t₄)</code>, <code>(v₄,t₃)</code>{' '}
          controlados pelo controle de negativos difíceis. No SigLIP, <code>t = 1/τ</code> e{' '}
          <code>zᵢⱼ ∈ {'{+1, −1}'}</code>.
        </>
      }
    >
      <RegimeBanner tone={regime.tone} tag={regime.tag} meta={regime.meta}>
        {regime.text}
      </RegimeBanner>

      {/* Seletor discreto: Função de perda contrastiva */}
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
            Função de perda contrastiva
          </span>
          <div style={SELECTOR_ROW_STYLE} role="group" aria-label="Função de perda contrastiva">
            {LOSS_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className="wlab-preset-btn"
                aria-pressed={state.lossType === opt.id}
                onClick={() => setState((prev) => ({ ...prev, lossType: opt.id }))}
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
          label="Temperatura (τ)"
          value={state.temperature}
          min={0.01}
          max={0.5}
          step={0.01}
          formatValue={(v) => formatPt(v, 2)}
          showBounds
          hint={`Nitidez dos logits sᵢⱼ/τ (escala atual 1/τ = ${formatPt(1 / state.temperature, 1)}; CLIP padrão = 0,07).`}
          onChange={(next) => setState((prev) => ({ ...prev, temperature: next }))}
        />
        <ParamSlider
          label="Viés sigmoide (b)"
          value={state.siglipBias}
          min={-15}
          max={0}
          step={0.5}
          formatValue={(v) => (v < 0 ? `−${formatPt(Math.abs(v), 1)}` : formatPt(v, 1))}
          showBounds
          hint={
            state.lossType === 'siglip'
              ? `Ativo no SigLIP: desloca o limiar pareado para s* = ${formatPt(-state.siglipBias * state.temperature, 2)}.`
              : 'Usado na perda SigLIP (ativo ao selecionar Sigmoide pareada).'
          }
          onChange={(next) => setState((prev) => ({ ...prev, siglipBias: next }))}
        />
        <ParamSlider
          label="Similaridade dos negativos difíceis"
          value={state.hardNegativeSim}
          min={0}
          max={0.95}
          step={0.01}
          formatValue={(v) => formatPt(v, 2)}
          showBounds
          hint="Cosseno dos pares enganosos (diagonal fixa em 0,85; fáceis em 0,10)."
          onChange={(next) => setState((prev) => ({ ...prev, hardNegativeSim: next }))}
        />
      </ControlsGrid>

      {/* KPI Strip SEM columns={4} fixo — flui para 2×2 limpo em Mobile 390px */}
      <KpiStrip ariaLabel="Métricas da perda contrastiva, diagonal, entropia e gradiente">
        <KpiCard
          label={state.lossType === 'infonce' ? 'Perda InfoNCE (CLIP)' : 'Perda Sigmoide (SigLIP)'}
          value={formatPt(res.activeLoss, 3)}
          sublabel={
            state.lossType === 'infonce'
              ? `SigLIP paralela: ${formatPt(res.siglipLoss, 3)}`
              : `InfoNCE paralela: ${formatPt(res.infonceLoss, 3)}`
          }
          tone="accent"
        />
        <KpiCard
          label="Prob. Média Diagonal"
          value={formatPctPt(res.avgDiagProb, 1)}
          sublabel={
            state.lossType === 'infonce'
              ? 'Softmax pᵢᵢ (i = j)'
              : 'Sigmoide σ(t·sᵢᵢ + b)'
          }
          tone={res.avgDiagProb >= 0.85 ? 'ok' : res.avgDiagProb >= 0.5 ? 'info' : 'warn'}
        />
        <KpiCard
          label="Entropia Norm. (InfoNCE)"
          value={formatPctPt(res.normalizedEntropy, 1)}
          sublabel="H / ln(4) · 0% agudo · 100% uniforme"
          tone={res.normalizedEntropy > 0.65 ? 'warn' : 'neutral'}
        />
        <KpiCard
          label="Gradiente Neg. Difícil"
          value={formatPt(res.hardNegGrad, 2)}
          sublabel={`|∂ℒ/∂s| · fácil: ${formatPt(res.easyNegGrad, 3)}`}
          tone={res.hardNegGrad >= 8 ? 'danger' : res.hardNegGrad >= 2 ? 'warn' : 'ok'}
        />
      </KpiStrip>

      {/* Painel 1: Heatmap SVG 4×4 */}
      <VizPanel
        title="1. Matriz Contrastiva 4×4: Probabilidades e Papéis das Células"
        subtitle={
          state.lossType === 'infonce'
            ? `Distribuição Softmax por linha pᵢⱼ = softmax(sᵢⱼ / ${formatPt(res.temperature, 2)}) · soma de cada linha = 1,00`
            : `Probabilidade sigmoide independente σ(${formatPt(res.logitScale, 1)}·sᵢⱼ ${res.siglipBias < 0 ? `− ${formatPt(Math.abs(res.siglipBias), 1)}` : `+ ${formatPt(res.siglipBias, 1)}`}) · sem acoplamento entre células`
        }
        legend={
          <>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="14" height="12" viewBox="0 0 14 12" aria-hidden="true">
                <rect
                  x="1"
                  y="1"
                  width="12"
                  height="10"
                  rx="2"
                  fill={CHART_COLORS[2]}
                  fillOpacity="0.34"
                  stroke={CHART_COLORS[2]}
                  strokeWidth="1.8"
                />
              </svg>
              Diagonal positiva (0,85)
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="14" height="12" viewBox="0 0 14 12" aria-hidden="true">
                <rect
                  x="1"
                  y="1"
                  width="12"
                  height="10"
                  rx="2"
                  fill={CHART_COLORS[1]}
                  fillOpacity="0.30"
                  stroke={CHART_COLORS[1]}
                  strokeWidth="1.5"
                  strokeDasharray="3 2"
                />
              </svg>
              Negativo difícil ({formatPt(res.hardNegativeSim, 2)})
            </span>
            <span style={LEGEND_ITEM_STYLE}>
              <svg width="14" height="12" viewBox="0 0 14 12" aria-hidden="true">
                <rect
                  x="1"
                  y="1"
                  width="12"
                  height="10"
                  rx="2"
                  fill={SVG_TOKENS.surface}
                  stroke={SVG_TOKENS.borderStrong}
                  strokeWidth="1"
                />
              </svg>
              Negativo fácil (0,10)
            </span>
          </>
        }
        caption="Cada célula exibe o valor de probabilidade (em destaque) e o cosseno bruto sᵢⱼ abaixo. Bordas sólidas marcam positivos e tracejadas marcam negativos difíceis."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 242"
          role="img"
          aria-label={`Heatmap 4 por 4 da matriz contrastiva no modo ${state.lossType === 'infonce' ? 'InfoNCE CLIP' : 'SigLIP sigmoide'}, com probabilidade média na diagonal de ${formatPctPt(res.avgDiagProb, 1)} e gradiente no negativo difícil de ${formatPt(res.hardNegGrad, 2)}.`}
        >
          {/* Cabeçalho colunas t1..t4 */}
          {COL_LABELS.map((lbl, j) => (
            <text
              key={lbl}
              x={80 + j * 64}
              y={22}
              textAnchor="middle"
              fill={CHART_COLORS[1]}
              fontSize="11.5"
              fontWeight="700"
              fontFamily={SVG_TOKENS.fontMono}
            >
              {lbl}
            </text>
          ))}

          {/* Linhas v1..v4 + células 4×4 */}
          {ROW_LABELS.map((lbl, i) => (
            <g key={lbl}>
              <text
                x={32}
                y={58 + i * 48}
                textAnchor="middle"
                fill={CHART_COLORS[0]}
                fontSize="11.5"
                fontWeight="700"
                fontFamily={SVG_TOKENS.fontMono}
              >
                {lbl}
              </text>
              {COL_LABELS.map((_, j) => {
                const prob = res.activeProbs[i][j];
                const cos = res.cosineMatrix[i][j];
                const role = res.cellRoles[i][j];
                const x = 50 + j * 64;
                const y = 32 + i * 48;
                const isPos = role === 'positive';
                const isHard = role === 'hard_negative';
                const fillColor = isPos
                  ? CHART_COLORS[2]
                  : isHard
                    ? CHART_COLORS[1]
                    : CHART_COLORS[5];
                const opacity = isPos
                  ? 0.14 + prob * 0.56
                  : isHard
                    ? 0.10 + prob * 0.55
                    : 0.06 + prob * 0.45;
                const strokeColor = isPos
                  ? CHART_COLORS[2]
                  : isHard
                    ? CHART_COLORS[1]
                    : SVG_TOKENS.line;

                return (
                  <g key={`c-${i}-${j}`}>
                    <rect
                      x={x}
                      y={y}
                      width="58"
                      height="42"
                      rx="5"
                      fill={fillColor}
                      fillOpacity={opacity}
                      stroke={strokeColor}
                      strokeWidth={isPos ? '2' : isHard ? '1.6' : '1'}
                      strokeDasharray={isHard ? '4 2' : undefined}
                    />
                    <text
                      x={x + 29}
                      y={y + 19}
                      textAnchor="middle"
                      fill={SVG_TOKENS.ink}
                      fontSize="11.5"
                      fontWeight={isPos || isHard ? '700' : '500'}
                      fontFamily={SVG_TOKENS.fontMono}
                    >
                      {formatPt(prob, 2)}
                    </text>
                    <text
                      x={x + 29}
                      y={y + 34}
                      textAnchor="middle"
                      fill={SVG_TOKENS.muted}
                      fontSize="10"
                      fontFamily={SVG_TOKENS.fontMono}
                    >
                      s={formatPt(cos, 2)}
                    </text>
                  </g>
                );
              })}
            </g>
          ))}

          {/* Divisor vertical */}
          <line
            x1="322"
            y1="16"
            x2="322"
            y2="228"
            stroke={SVG_TOKENS.line}
            strokeWidth="1.2"
            strokeDasharray="3 3"
          />

          {/* Painel analítico à direita */}
          <g transform="translate(338, 22)">
            <text
              x="0"
              y="12"
              fill={SVG_TOKENS.ink}
              fontSize="11.5"
              fontWeight="700"
              fontFamily={SVG_TOKENS.fontSans}
            >
              Diagnóstico do Regime Ativo
            </text>

            <rect
              x="0"
              y="24"
              width="186"
              height="62"
              rx="6"
              fill={SVG_TOKENS.surface}
              stroke={state.lossType === 'infonce' ? CHART_COLORS[0] : CHART_COLORS[2]}
              strokeWidth="1.3"
            />
            <text
              x="10"
              y="42"
              fill={SVG_TOKENS.muted}
              fontSize="10"
              fontWeight="600"
              fontFamily={SVG_TOKENS.fontSans}
            >
              {state.lossType === 'infonce' ? 'Escala InfoNCE (Softmax)' : 'Escala SigLIP (Sigmoide)'}
            </text>
            <text
              x="10"
              y="60"
              fill={SVG_TOKENS.ink}
              fontSize="11"
              fontWeight="700"
              fontFamily={SVG_TOKENS.fontMono}
            >
              {state.lossType === 'infonce'
                ? `zᵢⱼ = sᵢⱼ / ${formatPt(res.temperature, 2)}`
                : `uᵢⱼ = ${formatPt(res.logitScale, 1)}·sᵢⱼ ${res.siglipBias < 0 ? `− ${formatPt(Math.abs(res.siglipBias), 1)}` : `+ ${formatPt(res.siglipBias, 1)}`}`}
            </text>
            <text
              x="10"
              y="77"
              fill={SVG_TOKENS.muted}
              fontSize="10"
              fontFamily={SVG_TOKENS.fontMono}
            >
              {state.lossType === 'infonce'
                ? `Σⱼ pᵢⱼ = 1,00 (acoplado)`
                : `s* = −b·τ = ${formatPt(-res.siglipBias * res.temperature, 2)}`}
            </text>

            {/* Comparação direta InfoNCE vs SigLIP */}
            <rect
              x="0"
              y="98"
              width="186"
              height="104"
              rx="6"
              fill={SVG_TOKENS.surface}
              stroke={SVG_TOKENS.line}
              strokeWidth="1"
            />
            <text
              x="10"
              y="116"
              fill={SVG_TOKENS.ink}
              fontSize="10.5"
              fontWeight="700"
              fontFamily={SVG_TOKENS.fontSans}
            >
              Comparação Simultânea
            </text>
            <line x1="10" y1="124" x2="176" y2="124" stroke={SVG_TOKENS.line} strokeWidth="1" />

            <text
              x="10"
              y="142"
              fill={CHART_COLORS[0]}
              fontSize="10.5"
              fontWeight="700"
              fontFamily={SVG_TOKENS.fontMono}
            >
              InfoNCE: {formatPt(res.infonceLoss, 3)}
            </text>
            <text
              x="10"
              y="157"
              fill={SVG_TOKENS.muted}
              fontSize="10"
              fontFamily={SVG_TOKENS.fontMono}
            >
              diag {formatPctPt(res.infonceDiagProb, 1)} · H {formatPctPt(res.normalizedEntropy, 1)}
            </text>

            <text
              x="10"
              y="178"
              fill={CHART_COLORS[2]}
              fontSize="10.5"
              fontWeight="700"
              fontFamily={SVG_TOKENS.fontMono}
            >
              SigLIP: {formatPt(res.siglipLoss, 3)}
            </text>
            <text
              x="10"
              y="193"
              fill={SVG_TOKENS.muted}
              fontSize="10"
              fontFamily={SVG_TOKENS.fontMono}
            >
              diag {formatPctPt(res.siglipDiagProb, 1)} · 0 All-Gather
            </text>
          </g>
        </svg>
      </VizPanel>

      {/* Painel 2: Barras de Gradiente (Negativo Difícil vs Fácil em InfoNCE e SigLIP) */}
      <VizPanel
        title="2. Magnitude do Gradiente de Repulsão |∂ℒ/∂sᵢⱼ|: Negativo Difícil vs. Fácil"
        subtitle="Compare como a perda ativa (destacada com borda cheia) concentra o sinal de aprendizagem nos pares mais confusos"
        caption="Quanto menor τ, maior a amplificação do gradiente no negativo difícil em relação ao negativo fácil (na InfoNCE, |∂ℒ/∂s| = pᵢⱼ/τ; no SigLIP, σ(t·sᵢⱼ + b)·t)."
      >
        <svg
          className="wlab-viz-svg"
          viewBox="0 0 540 182"
          role="img"
          aria-label={`Barras de magnitude do gradiente: InfoNCE negativo difícil ${formatPt(res.infonceHardNegGrad, 2)}, InfoNCE fácil ${formatPt(res.infonceEasyNegGrad, 3)}, SigLIP negativo difícil ${formatPt(res.siglipHardNegGrad, 2)}, SigLIP fácil ${formatPt(res.siglipEasyNegGrad, 3)}.`}
        >
          {(() => {
            const labelW = 148;
            const barLeft = labelW + 10;
            const barMaxW = 278;
            const rowHeight = 40;

            return (
              <g>
                {gradBars.map((bar, idx) => {
                  const y = 16 + idx * rowHeight;
                  const barW = Math.max(4, (bar.value / maxGradBar) * barMaxW);

                  return (
                    <g key={bar.id}>
                      <text
                        x={labelW}
                        y={y + 13}
                        textAnchor="end"
                        fill={bar.isActive ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                        fontSize="11"
                        fontWeight={bar.isActive ? '700' : '500'}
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

                      {/* Trilho */}
                      <rect
                        x={barLeft}
                        y={y + 4}
                        width={barMaxW}
                        height="20"
                        rx="4"
                        fill={SVG_TOKENS.surface}
                      />

                      {/* Barra */}
                      <rect
                        x={barLeft}
                        y={y + 4}
                        width={barW}
                        height="20"
                        rx="4"
                        fill={bar.color}
                        fillOpacity={bar.isActive ? '0.84' : '0.35'}
                        stroke={bar.color}
                        strokeWidth={bar.isActive ? '1.8' : '1'}
                        strokeDasharray={bar.dashed ? '4 2' : undefined}
                      />

                      {/* Valor numérico */}
                      <text
                        x={barLeft + barMaxW + 10}
                        y={y + 18}
                        fill={bar.isActive ? SVG_TOKENS.ink : SVG_TOKENS.muted}
                        fontSize="11"
                        fontWeight={bar.isActive ? '700' : '600'}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {bar.value < 0.01 ? formatPt(bar.value, 4) : formatPt(bar.value, 2)}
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

export const contrastiveClipLabWidget: WidgetDefinition<ContrastiveClipLabProps> = {
  id: 'contrastive-clip-lab',
  bookSlug: 'visao-linguagem-vlms',
  kind: 'interactive_lab',
  title: 'Laboratório de Alinhamento Contrastivo: InfoNCE (CLIP) vs. Sigmoide (SigLIP)',
  propsSchema: contrastiveClipLabPropsSchema,
  defaultProps: DEFAULT_CONTRASTIVE_CLIP_PROPS,
  Component: ContrastiveClipLab,
};

export default contrastiveClipLabWidget;
