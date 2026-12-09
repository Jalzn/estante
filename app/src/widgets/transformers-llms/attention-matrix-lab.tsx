import { type CSSProperties, type JSX, useMemo, useState } from 'react';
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

export const ATTENTION_SCALE_MODES = ['scaled', 'unscaled'] as const;
export type AttentionScaleMode = (typeof ATTENTION_SCALE_MODES)[number];

export const ATTENTION_PRESET_IDS = ['concordancia', 'copia-anterior', 'uniforme'] as const;
export type AttentionPresetId = (typeof ATTENTION_PRESET_IDS)[number];

export const ATTENTION_DK_OPTIONS = [4, 16, 64, 256] as const;
export type AttentionDkOption = (typeof ATTENTION_DK_OPTIONS)[number];

export const attentionScaleModeSchema = z.enum(ATTENTION_SCALE_MODES);
export const attentionPresetSchema = z.enum(ATTENTION_PRESET_IDS);

export const attentionMatrixLabPropsSchema = z
  .object({
    scaleMode: attentionScaleModeSchema.optional(),
    causal: z.boolean().optional(),
    temperature: z.number().finite().min(0.2).max(2.5).optional(),
    preset: attentionPresetSchema.optional(),
  })
  .strict();

export type AttentionMatrixLabProps = z.infer<typeof attentionMatrixLabPropsSchema>;

export const DEFAULT_ATTENTION_MATRIX_PROPS: AttentionMatrixLabProps = {
  scaleMode: 'scaled',
  causal: true,
  temperature: 1,
  preset: 'concordancia',
};

export const VALUE_DIM_LABELS = ['v₁ (Sujeito)', 'v₂ (Ação)', 'v₃ (Atrib.)', 'v₄ (Posição)'] as const;

export interface AttentionPresetDefinition extends LabPresetItem {
  id: AttentionPresetId;
  description: string;
  defaultQueryIndex: number;
  tokens: readonly string[];
  /** Vetores de consulta base em R^4 (escala-padrão de variância unitária para d_base = 4). */
  queries: readonly (readonly [number, number, number, number])[];
  /** Vetores de chave base em R^4. */
  keys: readonly (readonly [number, number, number, number])[];
  /** Vetores de valor concretos em R^4 cuja combinação convexa gera O_i = sum_j P_ij V_j. */
  values: readonly (readonly [number, number, number, number])[];
}

export const ATTENTION_PRESETS: readonly AttentionPresetDefinition[] = [
  {
    id: 'concordancia',
    label: 'Concordância sujeito–verbo',
    title: 'Frase em PT-BR onde “pulou” e “preto” atendem fortemente ao sujeito “gato”',
    description:
      'O verbo “pulou” consulta o sujeito “gato” e o advérbio “alto” busca o verbo “pulou”; no 1.º token “O”, a máscara causal força peso 100% em si mesmo.',
    defaultQueryIndex: 3,
    tokens: ['O', 'gato', 'preto', 'pulou', 'alto'],
    queries: [
      [0.4, 1.4, 0.2, -0.3],
      [0.3, 1.5, 0.4, -0.2],
      [-0.2, 1.8, 0.5, 0.1],
      [-0.1, 1.7, 0.6, 0.7],
      [-0.3, 0.4, 0.2, 1.9],
    ],
    keys: [
      [0.8, 0.2, 0.1, -0.2],
      [0.2, 1.6, 0.5, -0.1],
      [-0.1, 0.5, 1.2, 0.2],
      [-0.2, 0.6, 0.2, 1.7],
      [-0.3, 0.1, 0.4, 0.6],
    ],
    values: [
      [0.2, -0.1, 0.1, -0.8],
      [1.0, 0.1, 0.3, -0.4],
      [0.4, 0.0, 1.0, 0.0],
      [0.1, 1.0, 0.2, 0.5],
      [-0.1, 0.7, 0.6, 1.0],
    ],
  },
  {
    id: 'copia-anterior',
    label: 'Cópia do token anterior',
    title: 'Cabeça posicional que concentra massa de atenção no token imediatamente anterior (i − 1)',
    description:
      'Padrão clássico de cabeça de deslocamento (previous-token head): cada consulta i alinha-se com a chave i − 1, acendendo a subdiagonal causal.',
    defaultQueryIndex: 3,
    tokens: ['Cada', 'token', 'olha', 'o', 'anterior'],
    queries: [
      [1.7, 0.2, -0.3, -0.4],
      [1.9, 0.1, -0.4, -0.3],
      [-0.2, 1.9, 0.2, -0.4],
      [-0.4, -0.1, 1.9, 0.2],
      [-0.3, -0.4, 0.1, 1.9],
    ],
    keys: [
      [1.8, -0.2, -0.3, -0.2],
      [-0.2, 1.8, -0.2, -0.3],
      [-0.3, -0.2, 1.8, -0.1],
      [-0.2, -0.3, -0.1, 1.8],
      [0.1, -0.3, -0.3, 0.4],
    ],
    values: [
      [1.0, 0.0, 0.0, -0.9],
      [0.2, 1.0, 0.0, -0.4],
      [0.0, 0.2, 1.0, 0.1],
      [-0.3, 0.0, 0.4, 0.6],
      [-0.6, -0.2, 0.1, 1.0],
    ],
  },
  {
    id: 'uniforme',
    label: 'Quase uniforme (ruído inicial)',
    title: 'Vetores quase ortogonais: alta entropia com escala 1/√d_k, colapso quando d_k cresce sem escala',
    description:
      'Com inicialização quase isotrópica, a atenção escalada distribui massa de forma equilibrada; sem 1/√d_k, d_k grande amplifica pequenas flutuações até saturar.',
    defaultQueryIndex: 4,
    tokens: ['Um', 'fluxo', 'de', 'dados', 'estável'],
    queries: [
      [0.8, 0.5, -0.3, 0.4],
      [0.6, 0.9, 0.2, -0.4],
      [0.3, 0.2, 0.9, 0.5],
      [0.2, 0.8, 0.4, 0.7],
      [0.7, 0.3, 0.5, 0.8],
    ],
    keys: [
      [0.8, 0.1, -0.2, 0.3],
      [0.4, 0.9, 0.1, -0.1],
      [-0.1, 0.2, 0.9, 0.2],
      [0.1, 0.7, 0.3, 0.7],
      [0.5, -0.1, 0.4, 0.9],
    ],
    values: [
      [0.8, 0.2, -0.2, -0.7],
      [0.3, 0.9, 0.1, -0.3],
      [-0.2, 0.4, 0.8, 0.1],
      [0.1, -0.3, 0.7, 0.5],
      [-0.4, 0.2, 0.3, 0.9],
    ],
  },
] as const;

export function getAttentionPreset(id: AttentionPresetId): AttentionPresetDefinition {
  const found = ATTENTION_PRESETS.find((item) => item.id === id);
  return found ?? ATTENTION_PRESETS[0];
}

export function dotProduct(a: readonly number[], b: readonly number[]): number {
  const len = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < len; i += 1) {
    sum += a[i] * b[i];
  }
  return sum;
}

/**
 * Softmax numericamente estável: subtrai o máximo finito antes da exponencial
 * e atribui exatamente 0 às posições mascaradas (-Infinity).
 */
export function softmaxStable(logits: readonly number[]): number[] {
  let maxFinite = -Infinity;
  for (const val of logits) {
    if (Number.isFinite(val) && val > maxFinite) {
      maxFinite = val;
    }
  }

  if (!Number.isFinite(maxFinite)) {
    return logits.map(() => 0);
  }

  const exps = logits.map((val) => (Number.isFinite(val) ? Math.exp(val - maxFinite) : 0));
  let sum = 0;
  for (const e of exps) {
    sum += e;
  }

  if (sum <= 0 || !Number.isFinite(sum)) {
    return logits.map(() => 0);
  }

  return exps.map((e) => e / sum);
}

/** Entropia de Shannon de uma distribuição discreta em bits: H(p) = -sum p_j log2(p_j). */
export function entropyBits(probs: readonly number[]): number {
  let h = 0;
  for (const p of probs) {
    if (p > 0) {
      h -= p * Math.log2(p);
    }
  }
  return h < 1e-12 ? 0 : h;
}

/**
 * Norma de Frobenius do Jacobiano do softmax J(p) = diag(p) - p p^T.
 * Colapsa para 0 quando p satura em distribuição one-hot.
 */
export function softmaxJacobianFrobeniusNorm(probs: readonly number[]): number {
  let sumP2 = 0;
  let sumP3 = 0;
  for (const p of probs) {
    const p2 = p * p;
    sumP2 += p2;
    sumP3 += p2 * p;
  }
  const normSq = Math.max(0, sumP2 - 2 * sumP3 + sumP2 * sumP2);
  return Math.sqrt(normSq);
}

/**
 * Razão de sobrevivência do gradiente do softmax em relação à distribuição uniforme
 * sobre o mesmo número de posições visíveis `visibleCount`:
 *   ratio = ||J(p)||_F / ||J(p_unif)||_F in [0, 1].
 * Para `visibleCount <= 1` retorna 0 (sem graus de liberdade na linha).
 */
export function softmaxGradientRatio(probs: readonly number[], visibleCount: number): number {
  if (visibleCount <= 1) return 0;
  const uniformNorm = Math.sqrt(visibleCount - 1) / visibleCount;
  if (uniformNorm <= 0) return 0;
  return clamp(softmaxJacobianFrobeniusNorm(probs) / uniformNorm, 0, 1);
}

export interface AttentionComputationConfig {
  preset: AttentionPresetId;
  scaleMode: AttentionScaleMode;
  causal: boolean;
  temperature: number;
  dk: number;
}

export interface AttentionRowSummary {
  rowIndex: number;
  token: string;
  visibleCount: number;
  rawDots: readonly number[];
  preSoftmaxLogits: readonly number[];
  weights: readonly number[];
  entropyBits: number;
  maxEntropyBits: number;
  maxWeight: number;
  argmaxIndex: number;
  gradientRatio: number;
  outputVector: readonly [number, number, number, number];
}

export interface AttentionComputationResult {
  preset: AttentionPresetDefinition;
  dk: number;
  sqrtDk: number;
  scaleDivisor: number;
  temperature: number;
  causal: boolean;
  scaleMode: AttentionScaleMode;
  rows: readonly AttentionRowSummary[];
  /** Entropia média em bits sobre todas as linhas da matriz. */
  meanEntropyBits: number;
  /** Entropia média apenas sobre linhas com >= 2 tokens visíveis (sensível à escala). */
  meanNonTrivialEntropyBits: number;
  /** Razão média de gradiente sobre linhas com >= 2 tokens visíveis. */
  meanGradientRatio: number;
  /** Número de posições mascaradas com -Infinity. */
  maskedCellCount: number;
  /** Maior valor absoluto de logit finito na matriz. */
  maxAbsFiniteLogit: number;
}

const BASE_DK = 4;

/**
 * Calcula a atenção completa (escores brutos, escalados/temperatura, máscara causal,
 * pesos softmax, entropia, razão de gradiente e saída O = P V).
 *
 * Para demonstrar fielmente Var(q^T k) = d_k (desvio padrão proporcional a sqrt(d_k)),
 * o produto escalar bruto em dimensão efetiva d_k escala como sqrt(d_k / 4) a partir
 * dos vetores base de dimensão 4:
 *   - Em modo `scaled`:   logit = (dot_raw / sqrt(d_k)) / T = (dot_4 / 2) / T (invariante a d_k!).
 *   - Em modo `unscaled`: logit = dot_raw / T = (dot_4 * sqrt(d_k / 4)) / T (cresce como sqrt(d_k)).
 */
export function computeAttentionMatrix(
  config: AttentionComputationConfig,
): AttentionComputationResult {
  const preset = getAttentionPreset(config.preset);
  const dk = Math.max(1, config.dk);
  const sqrtDk = Math.sqrt(dk);
  const temperature = clamp(config.temperature, 0.2, 2.5);
  const scaleDivisor = config.scaleMode === 'scaled' ? sqrtDk : 1;
  const dimAmplitudeFactor = Math.sqrt(dk / BASE_DK);

  const n = preset.tokens.length;
  const rows: AttentionRowSummary[] = [];
  let maskedCellCount = 0;
  let maxAbsFiniteLogit = 0;

  for (let i = 0; i < n; i += 1) {
    const q = preset.queries[i];
    const rawDots: number[] = [];
    const preSoftmaxLogits: number[] = [];
    let visibleCount = 0;

    for (let j = 0; j < n; j += 1) {
      const k = preset.keys[j];
      const rawDot = dotProduct(q, k) * dimAmplitudeFactor;
      rawDots.push(rawDot);

      if (config.causal && j > i) {
        preSoftmaxLogits.push(-Infinity);
        maskedCellCount += 1;
      } else {
        const logit = rawDot / (scaleDivisor * temperature);
        preSoftmaxLogits.push(logit);
        visibleCount += 1;
        if (Math.abs(logit) > maxAbsFiniteLogit) {
          maxAbsFiniteLogit = Math.abs(logit);
        }
      }
    }

    const weights = softmaxStable(preSoftmaxLogits);
    const hBits = entropyBits(weights);
    const maxEntropyBits = visibleCount > 1 ? Math.log2(visibleCount) : 0;

    let maxWeight = -1;
    let argmaxIndex = 0;
    for (let j = 0; j < n; j += 1) {
      if (weights[j] > maxWeight) {
        maxWeight = weights[j];
        argmaxIndex = j;
      }
    }

    const gradRatio = softmaxGradientRatio(weights, visibleCount);

    const out: [number, number, number, number] = [0, 0, 0, 0];
    for (let j = 0; j < n; j += 1) {
      const w = weights[j];
      const v = preset.values[j];
      out[0] += w * v[0];
      out[1] += w * v[1];
      out[2] += w * v[2];
      out[3] += w * v[3];
    }

    rows.push({
      rowIndex: i,
      token: preset.tokens[i],
      visibleCount,
      rawDots,
      preSoftmaxLogits,
      weights,
      entropyBits: hBits,
      maxEntropyBits,
      maxWeight: Math.max(0, maxWeight),
      argmaxIndex,
      gradientRatio: gradRatio,
      outputVector: out,
    });
  }

  let totalEntropy = 0;
  let nonTrivialEntropySum = 0;
  let nonTrivialGradSum = 0;
  let nonTrivialCount = 0;

  for (const row of rows) {
    totalEntropy += row.entropyBits;
    if (row.visibleCount >= 2) {
      nonTrivialEntropySum += row.entropyBits;
      nonTrivialGradSum += row.gradientRatio;
      nonTrivialCount += 1;
    }
  }

  return {
    preset,
    dk,
    sqrtDk,
    scaleDivisor,
    temperature,
    causal: config.causal,
    scaleMode: config.scaleMode,
    rows,
    meanEntropyBits: n > 0 ? totalEntropy / n : 0,
    meanNonTrivialEntropyBits: nonTrivialCount > 0 ? nonTrivialEntropySum / nonTrivialCount : 0,
    meanGradientRatio: nonTrivialCount > 0 ? nonTrivialGradSum / nonTrivialCount : 0,
    maskedCellCount,
    maxAbsFiniteLogit,
  };
}

interface LabState {
  preset: AttentionPresetId;
  scaleMode: AttentionScaleMode;
  causal: boolean;
  temperature: number;
  dkIndex: number;
  selectedRow: number;
}

export function resolveInitialAttentionState(props: AttentionMatrixLabProps): LabState {
  const preset: AttentionPresetId = props.preset ?? DEFAULT_ATTENTION_MATRIX_PROPS.preset ?? 'concordancia';
  const scaleMode: AttentionScaleMode =
    props.scaleMode ?? DEFAULT_ATTENTION_MATRIX_PROPS.scaleMode ?? 'scaled';
  const causal: boolean = props.causal ?? DEFAULT_ATTENTION_MATRIX_PROPS.causal ?? true;
  const temperature = clamp(
    props.temperature ?? DEFAULT_ATTENTION_MATRIX_PROPS.temperature ?? 1,
    0.2,
    2.5,
  );
  const presetDef = getAttentionPreset(preset);
  // Padrão didático: d_k = 64 (índice 2 em [4, 16, 64, 256]), dimensão clássica por cabeça
  return {
    preset,
    scaleMode,
    causal,
    temperature,
    dkIndex: 2,
    selectedRow: presetDef.defaultQueryIndex,
  };
}

function getRegimeView(
  result: AttentionComputationResult,
  selectedRow: AttentionRowSummary,
): { tone: RegimeTone; tag: string; text: string; meta: string } {
  if (result.scaleMode === 'unscaled' && result.meanGradientRatio < 0.15) {
    return {
      tone: 'danger',
      tag: 'Colapso de entropia (sem 1/√d_k)',
      text: `Com d_k = ${result.dk} sem divisão por √d_k = ${formatPt(result.sqrtDk, 0)}, os logits atingem ±${formatPt(result.maxAbsFiniteLogit, 1)} e saturam o softmax em one-hot, derrubando a razão de gradiente para ${formatPctPt(result.meanGradientRatio, 1)}.`,
      meta: `H média = ${formatPt(result.meanEntropyBits, 2)} bits · grad = ${formatPctPt(result.meanGradientRatio, 1)}`,
    };
  }

  if (result.scaleMode === 'unscaled') {
    return {
      tone: 'warn',
      tag: 'Atenção sem escala',
      text: `Os escores QKᵀ não estão divididos por √d_k = ${formatPt(result.sqrtDk, 0)}. Aumente d_k para 64 ou 256 e observe a distribuição colapsar enquanto o gradiente evanesce.`,
      meta: `|z|_máx = ${formatPt(result.maxAbsFiniteLogit, 1)} · grad = ${formatPctPt(result.meanGradientRatio, 1)}`,
    };
  }

  if (selectedRow.visibleCount === 1) {
    return {
      tone: 'info',
      tag: '1.º token sob máscara causal',
      text: `Na linha 0 (“${selectedRow.token}”), todos os tokens futuros (j > 0) recebem −∞ antes do softmax: o peso em si mesmo é exatamente 100% e a entropia da linha é 0 bits.`,
      meta: `P₀₀ = 1,00 · H₀ = 0,00 bits`,
    };
  }

  if (result.temperature < 0.5) {
    return {
      tone: 'warn',
      tag: 'Temperatura baixa (aguda)',
      text: `Com T = ${formatPt(result.temperature, 1)}, o softmax concentra quase toda a probabilidade no token mais compatível (“${result.preset.tokens[selectedRow.argmaxIndex]}”, ${formatPctPt(selectedRow.maxWeight, 1)}), reduzindo o gradiente.`,
      meta: `T = ${formatPt(result.temperature, 1)} · p_máx = ${formatPctPt(selectedRow.maxWeight, 1)}`,
    };
  }

  if (result.temperature > 1.7) {
    return {
      tone: 'info',
      tag: 'Temperatura alta (suave)',
      text: `Com T = ${formatPt(result.temperature, 1)}, a distribuição achata em direção à média uniforme sobre os ${selectedRow.visibleCount} tokens visíveis.`,
      meta: `H linha = ${formatPt(selectedRow.entropyBits, 2)} / ${formatPt(selectedRow.maxEntropyBits, 2)} bits`,
    };
  }

  return {
    tone: 'ok',
    tag: 'Escala 1/√d_k estabilizada',
    text: `Dividir por √d_k = ${formatPt(result.sqrtDk, 0)} mantém a variância dos logits invariante a d_k: experimente alterar d_k de 4 até 256 neste modo e veja os pesos permanecerem estáveis.`,
    meta: `H média = ${formatPt(result.meanEntropyBits, 2)} bits · grad = ${formatPctPt(result.meanGradientRatio, 1)}`,
  };
}

const TOGGLE_BTN_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  justifyContent: 'center',
  minHeight: '38px',
  padding: '6px 12px',
  borderRadius: 'var(--radius-sm)',
  border: '1px solid var(--border-strong)',
  backgroundColor: 'var(--paper)',
  color: 'var(--ink)',
  fontFamily: 'var(--font-sans)',
  fontSize: '0.82rem',
  fontWeight: 600,
  cursor: 'pointer',
};

function AttentionMatrixLab(props: AttentionMatrixLabProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialAttentionState(props), [props]);
  const [state, setState, resetState] = useSyncedProps<LabState>(initialState);
  const [showRawScores, setShowRawScores] = useState<boolean>(false);

  const dk = ATTENTION_DK_OPTIONS[clamp(state.dkIndex, 0, ATTENTION_DK_OPTIONS.length - 1)];

  const result = useMemo(
    () =>
      computeAttentionMatrix({
        preset: state.preset,
        scaleMode: state.scaleMode,
        causal: state.causal,
        temperature: state.temperature,
        dk,
      }),
    [state.preset, state.scaleMode, state.causal, state.temperature, dk],
  );

  const selectedRowIdx = clamp(state.selectedRow, 0, result.rows.length - 1);
  const selectedRow = result.rows[selectedRowIdx] ?? result.rows[0];
  const regimeView = useMemo(() => getRegimeView(result, selectedRow), [result, selectedRow]);

  const isDefaultState =
    state.preset === initialState.preset &&
    state.scaleMode === initialState.scaleMode &&
    state.causal === initialState.causal &&
    Math.abs(state.temperature - initialState.temperature) < 1e-6 &&
    state.dkIndex === initialState.dkIndex &&
    selectedRowIdx === initialState.selectedRow;

  const handleSelectPreset = (presetId: string): void => {
    const parsed = attentionPresetSchema.safeParse(presetId);
    if (!parsed.success) return;
    const def = getAttentionPreset(parsed.data);
    setState((prev) => ({
      ...prev,
      preset: parsed.data,
      selectedRow: def.defaultQueryIndex,
    }));
  };

  // Escala visual das barras pré-softmax da linha selecionada
  const rowMaxAbsLogit = useMemo(() => {
    let m = 1;
    for (const val of selectedRow.preSoftmaxLogits) {
      if (Number.isFinite(val) && Math.abs(val) > m) {
        m = Math.abs(val);
      }
    }
    return m;
  }, [selectedRow.preSoftmaxLogits]);

  const activeToggleStyle = (active: boolean): CSSProperties => ({
    ...TOGGLE_BTN_STYLE,
    backgroundColor: active ? 'var(--accent)' : 'var(--paper)',
    borderColor: active ? 'var(--accent)' : 'var(--border-strong)',
    color: active ? 'var(--accent-ink)' : 'var(--ink)',
  });

  return (
    <LabShell
      ariaLabel="Laboratório interativo de autoatenção escalada e máscara causal"
      title="Laboratório de Autoatenção — Escala 1/√d_k, Máscara Causal e Softmax"
      subtitle="Alterne a divisão por √d_k, a máscara causal e a dimensão efetiva d_k para observar o colapso de entropia, os pesos de atenção P e o vetor de saída O_i."
      presets={ATTENTION_PRESETS}
      activePresetId={state.preset}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          Experimento guiado: em <strong>Concordância sujeito–verbo</strong>, alterne para{' '}
          <strong>Sem escala (QKᵀ bruto)</strong> e deslize <strong>d_k efetivo</strong> até{' '}
          <strong>256</strong> — compare o colapso de entropia e gradiente com o modo escalado.
          Depois clique na linha <strong>0 (“O”)</strong> e alterne <strong>Causal</strong> vs.{' '}
          <strong>Bidirecional</strong>.
        </>
      }
    >
      <RegimeBanner tone={regimeView.tone} tag={regimeView.tag} meta={regimeView.meta}>
        {regimeView.text}
      </RegimeBanner>

      {/* Controles de modo (Escala e Máscara) */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          gap: '12px 20px',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}
      >
        <div
          role="group"
          aria-label="Modo de normalização dos escores"
          style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '6px' }}
        >
          <span
            style={{
              fontSize: '0.8rem',
              fontWeight: 600,
              color: 'var(--muted)',
              marginRight: '4px',
            }}
          >
            Escala:
          </span>
          <button
            type="button"
            style={activeToggleStyle(state.scaleMode === 'scaled')}
            aria-pressed={state.scaleMode === 'scaled'}
            onClick={() => setState((prev) => ({ ...prev, scaleMode: 'scaled' }))}
          >
            Escalada (÷ √d_k)
          </button>
          <button
            type="button"
            style={activeToggleStyle(state.scaleMode === 'unscaled')}
            aria-pressed={state.scaleMode === 'unscaled'}
            onClick={() => setState((prev) => ({ ...prev, scaleMode: 'unscaled' }))}
          >
            Sem escala (QKᵀ bruto)
          </button>
        </div>

        <div
          role="group"
          aria-label="Tipo de máscara de atenção"
          style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '6px' }}
        >
          <span
            style={{
              fontSize: '0.8rem',
              fontWeight: 600,
              color: 'var(--muted)',
              marginRight: '4px',
            }}
          >
            Máscara:
          </span>
          <button
            type="button"
            style={activeToggleStyle(state.causal)}
            aria-pressed={state.causal}
            onClick={() => setState((prev) => ({ ...prev, causal: true }))}
          >
            Causal (j &gt; i → −∞)
          </button>
          <button
            type="button"
            style={activeToggleStyle(!state.causal)}
            aria-pressed={!state.causal}
            onClick={() => setState((prev) => ({ ...prev, causal: false }))}
          >
            Bidirecional
          </button>
        </div>
      </div>

      {/* Sliders: Dimensão efetiva d_k e Temperatura T */}
      <ControlsGrid cols={2}>
        <ParamSlider
          label="Dimensão efetiva d_k"
          value={state.dkIndex}
          min={0}
          max={ATTENTION_DK_OPTIONS.length - 1}
          step={1}
          showBounds
          onChange={(idx) => setState((prev) => ({ ...prev, dkIndex: Math.round(idx) }))}
          formatValue={(idx) => {
            const val = ATTENTION_DK_OPTIONS[clamp(Math.round(idx), 0, ATTENTION_DK_OPTIONS.length - 1)];
            return `d_k = ${val} (√d_k = ${formatPt(Math.sqrt(val), 0)})`;
          }}
          hint={
            state.scaleMode === 'scaled'
              ? 'Dividir por √d_k cancela o crescimento √d_k do desvio padrão dos logits.'
              : 'Sem 1/√d_k, a amplitude dos logits cresce proporcionalmente a √d_k.'
          }
        />

        <ParamSlider
          label="Temperatura do softmax (T)"
          value={state.temperature}
          min={0.2}
          max={2.5}
          step={0.1}
          decimals={1}
          showBounds
          onChange={(val) => setState((prev) => ({ ...prev, temperature: val }))}
          formatValue={(v) => `T = ${formatPt(v, 1)}`}
          hint="T < 1 concentra massa no maior escore; T > 1 suaviza a distribuição."
        />
      </ControlsGrid>

      {/* Faixa de KPIs */}
      <KpiStrip ariaLabel="Métricas da matriz de autoatenção">
        <KpiCard
          label="Entropia média (bits)"
          value={`${formatPt(result.meanEntropyBits, 2)} bits`}
          sublabel={`Linha ${selectedRowIdx} (“${selectedRow.token}”): ${formatPt(selectedRow.entropyBits, 2)} / ${formatPt(selectedRow.maxEntropyBits, 2)} bits`}
          tone={
            result.meanNonTrivialEntropyBits < 0.25
              ? 'danger'
              : result.meanNonTrivialEntropyBits < 0.75
                ? 'warn'
                : 'accent'
          }
        />
        <KpiCard
          label={`Maior peso p_máx (linha ${selectedRowIdx})`}
          value={formatPctPt(selectedRow.maxWeight, 1)}
          sublabel={`Foco em “${result.preset.tokens[selectedRow.argmaxIndex]}” (j = ${selectedRow.argmaxIndex})`}
          tone={selectedRow.maxWeight > 0.96 && selectedRow.visibleCount > 1 ? 'warn' : 'info'}
        />
        <KpiCard
          label="Razão de gradiente"
          value={formatPctPt(
            selectedRow.visibleCount > 1 ? selectedRow.gradientRatio : result.meanGradientRatio,
            1,
          )}
          sublabel={
            selectedRow.visibleCount > 1
              ? `‖J(p_${selectedRowIdx})‖_F / ‖J_unif‖_F · média ${formatPctPt(result.meanGradientRatio, 1)}`
              : `Linha 0 fixa (0%); média j ≥ 1: ${formatPctPt(result.meanGradientRatio, 1)}`
          }
          tone={
            result.meanGradientRatio < 0.15
              ? 'danger'
              : result.meanGradientRatio < 0.45
                ? 'warn'
                : 'ok'
          }
        />
        <KpiCard
          label="Modo de máscara"
          value={result.causal ? 'Causal' : 'Bidirecional'}
          sublabel={
            result.causal
              ? `${result.maskedCellCount} células futuras em −∞`
              : 'Todas as 25 posições visíveis'
          }
          tone={result.causal ? 'accent' : 'neutral'}
        />
      </KpiStrip>

      {/* Painel principal: Heatmap interativo + Detalhe da linha selecionada */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
          gap: '14px',
          alignItems: 'start',
        }}
      >
        {/* Painel 1: Mapa de calor da matriz de pesos P = softmax(.) */}
        <VizPanel
          title="Matriz de pesos de atenção P = softmax(·)"
          subtitle="Clique em qualquer linha (token consulta Q_i) para inspecionar escores, probabilidades e saída O_i."
          legend={
            <label
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '6px',
                cursor: 'pointer',
                fontSize: '0.75rem',
                color: 'var(--muted)',
              }}
            >
              <input
                type="checkbox"
                checked={showRawScores}
                onChange={(e) => setShowRawScores(e.target.checked)}
                style={{ accentColor: 'var(--accent)' }}
              />
              Mostrar logits pré-softmax nas células
            </label>
          }
          caption={
            <>
              Cada linha soma exatamente <strong>1,00</strong> (100%). Células com borda tracejada e
              rótulo <code>−∞</code> estão bloqueadas pela máscara causal (<em>j &gt; i</em>).
            </>
          }
        >
          <div style={{ overflowX: 'auto' }}>
            <table
              aria-label="Mapa de calor interativo da matriz de autoatenção"
              style={{
                width: '100%',
                borderCollapse: 'separate',
                borderSpacing: '4px',
                fontVariantNumeric: 'tabular-nums',
              }}
            >
              <thead>
                <tr>
                  <th
                    scope="col"
                    style={{
                      textAlign: 'left',
                      fontSize: '0.72rem',
                      fontWeight: 700,
                      color: 'var(--muted)',
                      padding: '4px 6px',
                    }}
                  >
                    Q_i \ K_j
                  </th>
                  {result.preset.tokens.map((tok, j) => (
                    <th
                      key={`col-${j}`}
                      scope="col"
                      style={{
                        textAlign: 'center',
                        fontSize: '0.74rem',
                        fontWeight: 700,
                        color: 'var(--ink)',
                        padding: '4px 2px',
                        fontFamily: 'var(--font-mono)',
                      }}
                    >
                      {tok}
                      <div
                        style={{
                          fontSize: '0.66rem',
                          fontWeight: 500,
                          color: 'var(--muted)',
                        }}
                      >
                        k_{j}
                      </div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {result.rows.map((row) => {
                  const isSelected = row.rowIndex === selectedRowIdx;
                  return (
                    <tr key={`row-${row.rowIndex}`}>
                      <th scope="row" style={{ padding: 0, textAlign: 'left' }}>
                        <button
                          type="button"
                          aria-pressed={isSelected}
                          aria-label={`Selecionar token consulta ${row.rowIndex}: ${row.token}`}
                          onClick={() =>
                            setState((prev) => ({ ...prev, selectedRow: row.rowIndex }))
                          }
                          style={{
                            width: '100%',
                            minHeight: '42px',
                            padding: '4px 8px',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            gap: '6px',
                            borderRadius: 'var(--radius-xs)',
                            border: isSelected
                              ? '2px solid var(--accent)'
                              : '1px solid var(--line)',
                            backgroundColor: isSelected ? 'var(--accent-soft)' : 'var(--surface)',
                            color: isSelected ? 'var(--accent)' : 'var(--ink)',
                            fontFamily: 'var(--font-mono)',
                            fontSize: '0.76rem',
                            fontWeight: isSelected ? 700 : 600,
                            cursor: 'pointer',
                            textAlign: 'left',
                          }}
                        >
                          <span>
                            {isSelected ? '▸ ' : ''}
                            {row.token}
                          </span>
                          <span style={{ fontSize: '0.66rem', opacity: 0.8 }}>q_{row.rowIndex}</span>
                        </button>
                      </th>

                      {row.weights.map((w, j) => {
                        const logit = row.preSoftmaxLogits[j];
                        const isMasked = !Number.isFinite(logit);
                        const intensityPct = Math.round(clamp(w, 0, 1) * 78);
                        const highFill = w >= 0.52;
                        const cellBg = isMasked
                          ? 'var(--surface)'
                          : `color-mix(in srgb, ${CHART_COLORS[0]} ${intensityPct}%, var(--paper))`;

                        return (
                          <td key={`cell-${row.rowIndex}-${j}`} style={{ padding: 0 }}>
                            <button
                              type="button"
                              onClick={() =>
                                setState((prev) => ({ ...prev, selectedRow: row.rowIndex }))
                              }
                              title={
                                isMasked
                                  ? `Q_${row.rowIndex} (“${row.token}”) → K_${j} (“${result.preset.tokens[j]}”): bloqueado pela máscara causal (−∞ → peso 0)`
                                  : `Q_${row.rowIndex} (“${row.token}”) → K_${j} (“${result.preset.tokens[j]}”): logit = ${formatSignedPt(logit, 2)}, peso P = ${formatPt(w, 3)} (${formatPctPt(w, 1)})`
                              }
                              style={{
                                width: '100%',
                                minHeight: '42px',
                                padding: '3px 4px',
                                display: 'flex',
                                flexDirection: 'column',
                                alignItems: 'center',
                                justifyContent: 'center',
                                borderRadius: 'var(--radius-xs)',
                                border: isMasked
                                  ? '1px dashed var(--border-strong)'
                                  : isSelected
                                    ? '1.5px solid var(--accent)'
                                    : '1px solid var(--line)',
                                backgroundColor: cellBg,
                                color: isMasked
                                  ? 'var(--muted)'
                                  : highFill
                                    ? 'var(--accent-ink)'
                                    : 'var(--ink)',
                                fontFamily: 'var(--font-mono)',
                                fontSize: '0.76rem',
                                fontWeight: w >= 0.3 ? 700 : 500,
                                cursor: 'pointer',
                                lineHeight: 1.2,
                              }}
                            >
                              {isMasked ? (
                                <>
                                  <span>−∞</span>
                                  <span style={{ fontSize: '0.64rem' }}>0,00</span>
                                </>
                              ) : (
                                <>
                                  <span>{formatPt(w, 2)}</span>
                                  {showRawScores && (
                                    <span style={{ fontSize: '0.64rem', opacity: 0.85 }}>
                                      z={formatSignedPt(logit, 1)}
                                    </span>
                                  )}
                                </>
                              )}
                            </button>
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </VizPanel>

        {/* Painel 2: Escores pré-softmax vs. Probabilidades pós-softmax da linha selecionada */}
        <VizPanel
          title={`Linha selecionada: Q_${selectedRowIdx} (“${selectedRow.token}”)`}
          subtitle="Comparação direta entre escore pré-softmax z_ij e peso final P_ij após exponenciação e normalização."
          legend={
            <>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                <span
                  aria-hidden="true"
                  style={{
                    width: '12px',
                    height: '8px',
                    borderRadius: '2px',
                    backgroundColor: CHART_COLORS[0],
                    display: 'inline-block',
                  }}
                />
                Logit z_ij ≥ 0
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                <span
                  aria-hidden="true"
                  style={{
                    width: '12px',
                    height: '8px',
                    borderRadius: '2px',
                    backgroundColor: CHART_COLORS[1],
                    display: 'inline-block',
                  }}
                />
                Logit z_ij &lt; 0
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                <span
                  aria-hidden="true"
                  style={{
                    width: '12px',
                    height: '8px',
                    borderRadius: '2px',
                    backgroundColor: CHART_COLORS[2],
                    display: 'inline-block',
                  }}
                />
                Peso P_ij (%)
              </span>
            </>
          }
        >
          <svg
            viewBox="0 0 460 225"
            className="wlab-viz-svg"
            role="img"
            aria-label={`Escores pré-softmax e probabilidades pós-softmax para o token consulta ${selectedRow.token}`}
          >
            {/* Cabeçalhos das colunas SVG */}
            <text
              x={8}
              y={14}
              fill={SVG_TOKENS.muted}
              fontSize={10.5}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontSans}
            >
              Chave K_j
            </text>
            <text
              x={168}
              y={14}
              textAnchor="middle"
              fill={SVG_TOKENS.muted}
              fontSize={10.5}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontSans}
            >
              Pré-softmax z_ij
            </text>
            <text
              x={354}
              y={14}
              textAnchor="middle"
              fill={SVG_TOKENS.muted}
              fontSize={10.5}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontSans}
            >
              Pós-softmax P_ij
            </text>

            {/* Eixo zero dos logits */}
            <line
              x1={168}
              y1={22}
              x2={168}
              y2={216}
              stroke={SVG_TOKENS.borderStrong}
              strokeWidth={1}
              strokeDasharray="3 3"
            />
            {/* Eixo zero das probabilidades */}
            <line
              x1={280}
              y1={22}
              x2={280}
              y2={216}
              stroke={SVG_TOKENS.borderStrong}
              strokeWidth={1}
            />

            {result.preset.tokens.map((tok, j) => {
              const rowY = 26 + j * 38;
              const logit = selectedRow.preSoftmaxLogits[j];
              const weight = selectedRow.weights[j];
              const isMasked = !Number.isFinite(logit);

              const logitMaxHalfW = 72;
              const logitBarW = isMasked ? 0 : (Math.abs(logit) / rowMaxAbsLogit) * logitMaxHalfW;
              const logitX = logit >= 0 ? 168 : 168 - logitBarW;

              const probMaxW = 122;
              const probBarW = clamp(weight, 0, 1) * probMaxW;

              return (
                <g key={`bar-row-${j}`}>
                  {j > 0 && (
                    <line
                      x1={4}
                      y1={rowY - 4}
                      x2={456}
                      y2={rowY - 4}
                      stroke={SVG_TOKENS.line}
                      strokeWidth={0.8}
                    />
                  )}

                  {/* Rótulo do token chave */}
                  <text
                    x={8}
                    y={rowY + 18}
                    fill={isMasked ? SVG_TOKENS.muted : SVG_TOKENS.ink}
                    fontSize={11}
                    fontWeight={600}
                    fontFamily={SVG_TOKENS.fontMono}
                  >
                    {tok}
                  </text>
                  <text
                    x={8}
                    y={rowY + 30}
                    fill={SVG_TOKENS.muted}
                    fontSize={10}
                    fontFamily={SVG_TOKENS.fontMono}
                  >
                    k_{j}
                  </text>

                  {/* Barra de logit pré-softmax */}
                  {isMasked ? (
                    <g>
                      <rect
                        x={96}
                        y={rowY + 6}
                        width={144}
                        height={18}
                        rx={3}
                        fill={SVG_TOKENS.surface}
                        stroke={SVG_TOKENS.borderStrong}
                        strokeDasharray="4 3"
                      />
                      <text
                        x={168}
                        y={rowY + 19}
                        textAnchor="middle"
                        fill={SVG_TOKENS.muted}
                        fontSize={10.5}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        mascarado (−∞)
                      </text>
                    </g>
                  ) : (
                    <g>
                      <rect
                        x={logitX}
                        y={rowY + 6}
                        width={Math.max(2, logitBarW)}
                        height={18}
                        rx={2.5}
                        fill={logit >= 0 ? CHART_COLORS[0] : CHART_COLORS[1]}
                        fillOpacity={0.86}
                      />
                      <text
                        x={168}
                        y={rowY + 33}
                        textAnchor="middle"
                        fill={SVG_TOKENS.muted}
                        fontSize={10}
                        fontFamily={SVG_TOKENS.fontMono}
                      >
                        {formatSignedPt(logit, 2)}
                      </text>
                    </g>
                  )}

                  {/* Barra de probabilidade pós-softmax */}
                  <rect
                    x={280}
                    y={rowY + 6}
                    width={probMaxW}
                    height={18}
                    rx={2.5}
                    fill={SVG_TOKENS.surface}
                  />
                  {!isMasked && (
                    <rect
                      x={280}
                      y={rowY + 6}
                      width={Math.max(weight > 0.002 ? 2 : 0, probBarW)}
                      height={18}
                      rx={2.5}
                      fill={CHART_COLORS[2]}
                    />
                  )}
                  <text
                    x={452}
                    y={rowY + 19}
                    textAnchor="end"
                    fill={isMasked ? SVG_TOKENS.muted : SVG_TOKENS.ink}
                    fontSize={11}
                    fontWeight={weight >= 0.3 ? 700 : 500}
                    fontFamily={SVG_TOKENS.fontMono}
                  >
                    {isMasked ? '0,0%' : formatPctPt(weight, 1)}
                  </text>
                </g>
              );
            })}
          </svg>
        </VizPanel>
      </div>

      {/* Painel 3: Vetor de saída O_i = sum_j P_ij V_j */}
      <VizPanel
        title={`Vetor de saída contextual O_${selectedRowIdx} = ∑_j P_${selectedRowIdx},j · V_j`}
        subtitle={`Combinação convexa dos vetores de valor V_j (em ℝ⁴) ponderada pelos pesos da linha “${selectedRow.token}”.`}
        caption={
          <>
            Composição ativa:{' '}
            <span style={{ fontFamily: 'var(--font-mono)' }}>
              O_{selectedRowIdx} ={' '}
              {selectedRow.weights
                .map((w, j) =>
                  w >= 0.005 ? `${formatPt(w, 2)}·V(“${result.preset.tokens[j]}”)` : null,
                )
                .filter(Boolean)
                .join(' + ')}
            </span>
          </>
        }
      >
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(120px, 1fr))',
            gap: '10px',
          }}
        >
          {selectedRow.outputVector.map((val, dimIdx) => {
            const pct = Math.min(100, Math.abs(val) * 100);
            const positive = val >= 0;
            return (
              <div
                key={`out-dim-${dimIdx}`}
                style={{
                  padding: '8px 10px',
                  borderRadius: 'var(--radius-xs)',
                  backgroundColor: 'var(--surface)',
                  borderLeft: `3px solid ${positive ? CHART_COLORS[0] : CHART_COLORS[1]}`,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '5px',
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'baseline',
                    gap: '6px',
                  }}
                >
                  <span style={{ fontSize: '0.74rem', color: 'var(--muted)', fontWeight: 600 }}>
                    {VALUE_DIM_LABELS[dimIdx]}
                  </span>
                  <span
                    style={{
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.84rem',
                      fontWeight: 700,
                      fontVariantNumeric: 'tabular-nums',
                      color: 'var(--ink)',
                    }}
                  >
                    {formatSignedPt(val, 3)}
                  </span>
                </div>
                <div
                  aria-hidden="true"
                  style={{
                    position: 'relative',
                    height: '8px',
                    borderRadius: '4px',
                    backgroundColor: 'var(--paper)',
                    overflow: 'hidden',
                  }}
                >
                  <div
                    style={{
                      position: 'absolute',
                      top: 0,
                      bottom: 0,
                      left: '50%',
                      width: '1px',
                      backgroundColor: 'var(--border-strong)',
                    }}
                  />
                  <div
                    style={{
                      position: 'absolute',
                      top: 0,
                      bottom: 0,
                      left: positive ? '50%' : `${50 - pct / 2}%`,
                      width: `${pct / 2}%`,
                      backgroundColor: positive ? CHART_COLORS[0] : CHART_COLORS[1],
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </VizPanel>
    </LabShell>
  );
}

export const attentionMatrixLabWidget: WidgetDefinition<AttentionMatrixLabProps> = {
  id: 'attention-matrix-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Laboratório Interativo de Autoatenção Escalada e Máscara Causal',
  propsSchema: attentionMatrixLabPropsSchema,
  defaultProps: DEFAULT_ATTENTION_MATRIX_PROPS,
  Component: AttentionMatrixLab,
};
