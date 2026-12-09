import { type CSSProperties, type JSX, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import {
  CHART_COLORS,
  CHART_DASH_PATTERNS,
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
  formatPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const BPE_PRESET_IDS = ['pt-br', 'en-tech', 'codigo-py'] as const;

export type BpePresetId = (typeof BPE_PRESET_IDS)[number];

export const bpePresetSchema = z.enum(BPE_PRESET_IDS);

export const bpeTokenizerLabPropsSchema = z
  .object({
    preset: bpePresetSchema.optional(),
    maxMerges: z.number().int().min(1).max(40).optional(),
  })
  .strict();

export type BpeTokenizerLabProps = z.infer<typeof bpeTokenizerLabPropsSchema>;

export interface BpePresetDefinition extends LabPresetItem {
  id: BpePresetId;
  text: string;
  description: string;
}

export const BPE_PRESETS: readonly BpePresetDefinition[] = [
  {
    id: 'pt-br',
    label: 'Português técnico',
    title: 'Trecho em PT-BR com acentos UTF-8 (ç, ã) e sufixo recorrente “-ção”',
    description: 'Frase técnica em PT-BR (paralela ao preset EN) com sufixos e diacríticos UTF-8.',
    text: 'atenção e tokenização na computação de atenção: a tokenização transforma informação em representação e atenção de representação.',
  },
  {
    id: 'en-tech',
    label: 'Inglês técnico',
    title: 'Tradução paralela em inglês (ASCII puro) para comparar fertilidade e compressão',
    description: 'Equivalente semântico em inglês técnico (ASCII puro) para comparação direta.',
    text: 'attention and tokenization in attention computation: tokenization transforms information into representation and attention representation.',
  },
  {
    id: 'codigo-py',
    label: 'Código Python',
    title: 'Trecho Python com indentação de 4 espaços e identificadores repetidos',
    description: 'Funções Python ilustrando fusão de espaços de indentação e palavras-chave.',
    text: 'def attention_scores(query, key):\n    scores = query @ key.T\n    return scores / scale\ndef attention_mask(scores):\n    return scores',
  },
] as const;

export const DEFAULT_BPE_TOKENIZER_PROPS: BpeTokenizerLabProps = {
  preset: 'pt-br',
  maxMerges: 16,
};

export const MAX_CUSTOM_TEXT_CHARS = 280;

export interface BpeTokenInstance {
  /** Posição sequencial do token na saída plana. */
  index: number;
  /** Bytes UTF-8 exatos que compõem este token. */
  bytes: readonly number[];
  /** Rótulo legível para humanos (espaço como ␣, quebra como ↵, byte parcial como ⟨XX⟩). */
  display: string;
  /** Representação hexadecimal dos bytes UTF-8. */
  hex: string;
  /** Indica se os bytes formam uma sequência UTF-8 completa e válida. */
  isValidUtf8: boolean;
  /** Indica se este token acabou de ser criado na fusão do passo atual. */
  isNewlyMerged: boolean;
  /** Índice do pré-token (palavra/símbolo) de origem. */
  chunkIndex: number;
}

export interface BpeMergeRule {
  /** Número da fusão (1-based). */
  step: number;
  leftBytes: readonly number[];
  rightBytes: readonly number[];
  mergedBytes: readonly number[];
  leftDisplay: string;
  rightDisplay: string;
  mergedDisplay: string;
  /** Frequência do par imediatamente antes da fusão. */
  frequency: number;
}

export interface BpeStepSnapshot {
  step: number;
  appliedRule: BpeMergeRule | null;
  nextCandidate: {
    leftDisplay: string;
    rightDisplay: string;
    mergedDisplay: string;
    frequency: number;
  } | null;
  tokens: readonly BpeTokenInstance[];
  tokenCount: number;
  /** Tamanho do vocabulário byte-level (256 bytes base + número de fusões aplicadas). */
  vocabSize: number;
  /** Número de tipos únicos de tokens presentes no texto neste passo. */
  uniqueTokenTypes: number;
  /** Taxa de fertilidade: tokens por palavra. */
  fertility: number;
  /** Razão de compressão: bytes UTF-8 por token. */
  compressionRatio: number;
}

export interface BpeTrace {
  text: string;
  initialByteCount: number;
  charCount: number;
  wordCount: number;
  requestedMaxMerges: number;
  maxAchievableMerges: number;
  rules: readonly BpeMergeRule[];
  steps: readonly BpeStepSnapshot[];
}

export interface BpeCrossLingualComparison {
  step: number;
  ptNative: {
    bytes: number;
    words: number;
    tokens: number;
    fertility: number;
    compressionRatio: number;
  };
  enNative: {
    bytes: number;
    words: number;
    tokens: number;
    fertility: number;
    compressionRatio: number;
  };
  ptUnderEnVocab: {
    bytes: number;
    words: number;
    tokens: number;
    fertility: number;
    compressionRatio: number;
    /** Sobrecarga percentual de tokens do PT-BR sob vocabulário EN vs. EN nativo. */
    overheadPctVsEn: number;
  };
}

const utf8Encoder = new TextEncoder();
const utf8FatalDecoder = new TextDecoder('utf-8', { fatal: true });

export function getBpePreset(id: BpePresetId): BpePresetDefinition {
  const found = BPE_PRESETS.find((item) => item.id === id);
  return found ?? BPE_PRESETS[0];
}

export function encodeUtf8Bytes(text: string): number[] {
  return Array.from(utf8Encoder.encode(text));
}

export function bytesKey(bytes: readonly number[]): string {
  return bytes.join(',');
}

export function pairKey(left: readonly number[], right: readonly number[]): string {
  return `${bytesKey(left)}|${bytesKey(right)}`;
}

export function formatBytesHex(bytes: readonly number[]): string {
  return bytes.map((b) => b.toString(16).toUpperCase().padStart(2, '0')).join(' ');
}

/**
 * Decodifica uma sequência de bytes para rótulo visual inequívoco.
 * Sequências UTF-8 incompletas (ex.: 1.º byte 0xC3 de "ç" ou "ã" antes da fusão)
 * são marcadas explicitamente como ⟨C3⟩ em vez de caractere de substituição opaco.
 */
export function formatBytesDisplay(bytes: readonly number[]): {
  display: string;
  isValidUtf8: boolean;
} {
  try {
    const decoded = utf8FatalDecoder.decode(Uint8Array.from(bytes));
    const readable = decoded
      .replace(/ /g, '␣')
      .replace(/\n/g, '↵')
      .replace(/\t/g, '⇥')
      .replace(/\r/g, '⏎');
    return { display: readable, isValidUtf8: true };
  } catch {
    const hexLabel = bytes
      .map((b) => `⟨${b.toString(16).toUpperCase().padStart(2, '0')}⟩`)
      .join('');
    return { display: hexLabel, isValidUtf8: false };
  }
}

/**
 * Pré-tokenização estilo GPT-2/LLaMA: preserva espaço inicial acoplado à palavra
 * seguinte e isola pontuações/quebras de linha para impedir fusões entre fronteiras
 * sintáticas arbitrárias.
 */
export function preTokenizeText(text: string): string[] {
  if (!text) return [];
  const pattern = / ?[\p{L}]+| ?[\p{N}]+| ?[^\s\p{L}\p{N}]+|\n+|\r+|[ \t]+/gu;
  const matches = text.match(pattern);
  return matches ?? [text];
}

/**
 * Conta palavras lexicais (letras, dígitos ou identificadores com sublinhado) para o
 * cálculo da taxa de fertilidade (tokens/palavra).
 */
export function countWords(text: string): number {
  const matches = text.match(/[\p{L}\p{N}_]+/gu);
  return matches ? matches.length : 0;
}

interface InternalChunk {
  tokens: number[][];
}

function findMostFrequentPair(chunks: readonly InternalChunk[]): {
  left: number[];
  right: number[];
  frequency: number;
} | null {
  const counts = new Map<string, { left: number[]; right: number[]; frequency: number }>();

  for (const chunk of chunks) {
    for (let i = 0; i < chunk.tokens.length - 1; i += 1) {
      const left = chunk.tokens[i];
      const right = chunk.tokens[i + 1];
      const key = pairKey(left, right);
      const existing = counts.get(key);
      if (existing) {
        existing.frequency += 1;
      } else {
        counts.set(key, { left, right, frequency: 1 });
      }
    }
  }

  let bestKey: string | null = null;
  let bestEntry: { left: number[]; right: number[]; frequency: number } | null = null;

  for (const [key, entry] of counts.entries()) {
    if (entry.frequency < 2) continue;
    if (
      bestEntry === null ||
      entry.frequency > bestEntry.frequency ||
      (entry.frequency === bestEntry.frequency && bestKey !== null && key < bestKey)
    ) {
      bestKey = key;
      bestEntry = entry;
    }
  }

  return bestEntry;
}

function applySingleMergeToChunks(
  chunks: readonly InternalChunk[],
  leftTarget: readonly number[],
  rightTarget: readonly number[],
): { nextChunks: InternalChunk[]; mergedPositions: Set<string> } {
  const leftKey = bytesKey(leftTarget);
  const rightKey = bytesKey(rightTarget);
  const mergedBytes = [...leftTarget, ...rightTarget];
  const mergedPositions = new Set<string>();

  const nextChunks: InternalChunk[] = chunks.map((chunk, chunkIdx) => {
    const out: number[][] = [];
    let i = 0;
    while (i < chunk.tokens.length) {
      if (
        i < chunk.tokens.length - 1 &&
        bytesKey(chunk.tokens[i]) === leftKey &&
        bytesKey(chunk.tokens[i + 1]) === rightKey
      ) {
        mergedPositions.add(`${chunkIdx}:${out.length}`);
        out.push(mergedBytes);
        i += 2;
      } else {
        out.push(chunk.tokens[i]);
        i += 1;
      }
    }
    return { tokens: out };
  });

  return { nextChunks, mergedPositions };
}

function buildSnapshot(
  step: number,
  chunks: readonly InternalChunk[],
  appliedRule: BpeMergeRule | null,
  mergedPositions: ReadonlySet<string>,
  initialByteCount: number,
  wordCount: number,
): BpeStepSnapshot {
  const flatTokens: BpeTokenInstance[] = [];
  const uniqueSet = new Set<string>();
  let globalIdx = 0;

  for (let cIdx = 0; cIdx < chunks.length; cIdx += 1) {
    const chunk = chunks[cIdx];
    for (let tIdx = 0; tIdx < chunk.tokens.length; tIdx += 1) {
      const bytes = chunk.tokens[tIdx];
      const { display, isValidUtf8 } = formatBytesDisplay(bytes);
      uniqueSet.add(bytesKey(bytes));
      flatTokens.push({
        index: globalIdx,
        bytes,
        display,
        hex: formatBytesHex(bytes),
        isValidUtf8,
        isNewlyMerged: mergedPositions.has(`${cIdx}:${tIdx}`),
        chunkIndex: cIdx,
      });
      globalIdx += 1;
    }
  }

  const nextBest = findMostFrequentPair(chunks);
  const nextCandidate = nextBest
    ? {
        leftDisplay: formatBytesDisplay(nextBest.left).display,
        rightDisplay: formatBytesDisplay(nextBest.right).display,
        mergedDisplay: formatBytesDisplay([...nextBest.left, ...nextBest.right]).display,
        frequency: nextBest.frequency,
      }
    : null;

  const tokenCount = flatTokens.length;
  const fertility = wordCount > 0 ? tokenCount / wordCount : 0;
  const compressionRatio = tokenCount > 0 ? initialByteCount / tokenCount : 0;

  return {
    step,
    appliedRule,
    nextCandidate,
    tokens: flatTokens,
    tokenCount,
    vocabSize: 256 + step,
    uniqueTokenTypes: uniqueSet.size,
    fertility,
    compressionRatio,
  };
}

/**
 * Executa treinamento determinístico de Byte-Level BPE até `maxMerges` fusões,
 * registrando cada passo intermediário (0..k) para inspeção interativa.
 */
export function runDeterministicBpe(text: string, maxMerges: number): BpeTrace {
  const safeMax = Math.max(0, Math.min(40, Math.floor(maxMerges)));
  const rawChunks = preTokenizeText(text);
  let chunks: InternalChunk[] = rawChunks.map((piece) => ({
    tokens: encodeUtf8Bytes(piece).map((b) => [b]),
  }));

  const initialByteCount = encodeUtf8Bytes(text).length;
  const charCount = Array.from(text).length;
  const wordCount = countWords(text);

  const rules: BpeMergeRule[] = [];
  const steps: BpeStepSnapshot[] = [
    buildSnapshot(0, chunks, null, new Set(), initialByteCount, wordCount),
  ];

  for (let step = 1; step <= safeMax; step += 1) {
    const best = findMostFrequentPair(chunks);
    if (!best) break;

    const mergedBytes = [...best.left, ...best.right];
    const rule: BpeMergeRule = {
      step,
      leftBytes: best.left,
      rightBytes: best.right,
      mergedBytes,
      leftDisplay: formatBytesDisplay(best.left).display,
      rightDisplay: formatBytesDisplay(best.right).display,
      mergedDisplay: formatBytesDisplay(mergedBytes).display,
      frequency: best.frequency,
    };

    const { nextChunks, mergedPositions } = applySingleMergeToChunks(
      chunks,
      best.left,
      best.right,
    );
    chunks = nextChunks;
    rules.push(rule);
    steps.push(buildSnapshot(step, chunks, rule, mergedPositions, initialByteCount, wordCount));
  }

  return {
    text,
    initialByteCount,
    charCount,
    wordCount,
    requestedMaxMerges: safeMax,
    maxAchievableMerges: rules.length,
    rules,
    steps,
  };
}

/**
 * Aplica uma sequência ordenada de regras BPE aprendidas a um texto arbitrário
 * (ex.: vocabulário treinado em inglês aplicado sobre texto em português).
 */
export function encodeWithBpeRules(
  text: string,
  rules: readonly BpeMergeRule[],
): {
  tokens: readonly BpeTokenInstance[];
  bytes: number;
  words: number;
  fertility: number;
  compressionRatio: number;
} {
  const rawChunks = preTokenizeText(text);
  let chunks: InternalChunk[] = rawChunks.map((piece) => ({
    tokens: encodeUtf8Bytes(piece).map((b) => [b]),
  }));

  for (const rule of rules) {
    const { nextChunks } = applySingleMergeToChunks(chunks, rule.leftBytes, rule.rightBytes);
    chunks = nextChunks;
  }

  const bytes = encodeUtf8Bytes(text).length;
  const words = countWords(text);
  const snap = buildSnapshot(rules.length, chunks, null, new Set(), bytes, words);

  return {
    tokens: snap.tokens,
    bytes,
    words,
    fertility: snap.fertility,
    compressionRatio: snap.compressionRatio,
  };
}

/**
 * Compara o desempenho de tokenização no passo `step` entre os trechos paralelos
 * PT-BR e EN (tanto em vocabulário nativo quanto em vocabulário treinado apenas em EN).
 */
export function comparePtBrVsEn(step: number, maxMerges: number): BpeCrossLingualComparison {
  const ptText = getBpePreset('pt-br').text;
  const enText = getBpePreset('en-tech').text;
  const ptTrace = runDeterministicBpe(ptText, maxMerges);
  const enTrace = runDeterministicBpe(enText, maxMerges);

  const clampedStep = Math.max(0, Math.min(step, maxMerges));
  const ptSnap = ptTrace.steps[Math.min(clampedStep, ptTrace.steps.length - 1)];
  const enSnap = enTrace.steps[Math.min(clampedStep, enTrace.steps.length - 1)];

  const enRulesUpToStep = enTrace.rules.slice(0, clampedStep);
  const ptUnderEn = encodeWithBpeRules(ptText, enRulesUpToStep);

  const overheadPctVsEn =
    enSnap.tokenCount > 0
      ? ((ptUnderEn.tokens.length - enSnap.tokenCount) / enSnap.tokenCount) * 100
      : 0;

  return {
    step: clampedStep,
    ptNative: {
      bytes: ptTrace.initialByteCount,
      words: ptTrace.wordCount,
      tokens: ptSnap.tokenCount,
      fertility: ptSnap.fertility,
      compressionRatio: ptSnap.compressionRatio,
    },
    enNative: {
      bytes: enTrace.initialByteCount,
      words: enTrace.wordCount,
      tokens: enSnap.tokenCount,
      fertility: enSnap.fertility,
      compressionRatio: enSnap.compressionRatio,
    },
    ptUnderEnVocab: {
      bytes: ptUnderEn.bytes,
      words: ptUnderEn.words,
      tokens: ptUnderEn.tokens.length,
      fertility: ptUnderEn.fertility,
      compressionRatio: ptUnderEn.compressionRatio,
      overheadPctVsEn,
    },
  };
}

interface LabState {
  preset: BpePresetId;
  text: string;
  step: number;
  maxMerges: number;
}

export function resolveInitialBpeState(props: BpeTokenizerLabProps): LabState {
  const preset: BpePresetId = props.preset ?? DEFAULT_BPE_TOKENIZER_PROPS.preset ?? 'pt-br';
  const maxMerges = props.maxMerges ?? DEFAULT_BPE_TOKENIZER_PROPS.maxMerges ?? 16;
  const text = getBpePreset(preset).text;
  // Inicia no passo 6 (ou máximo alcançável) para evidenciar fusões já ativas, sem ocultar o passo 0
  const trace = runDeterministicBpe(text, maxMerges);
  const initialStep = Math.min(6, trace.maxAchievableMerges);
  return { preset, text, step: initialStep, maxMerges };
}

function getRegimeView(
  snapshot: BpeStepSnapshot,
  trace: BpeTrace,
): { tone: RegimeTone; tag: string; text: string; meta: string } {
  if (trace.initialByteCount === 0) {
    return {
      tone: 'neutral',
      tag: 'Entrada vazia',
      text: 'Digite um pequeno trecho acima ou selecione um dos três cenários para observar as fusões BPE.',
      meta: '0 bytes · 0 tokens',
    };
  }

  if (snapshot.step === 0) {
    const nextHint = snapshot.nextCandidate
      ? ` Próximo par mais frequente: “${snapshot.nextCandidate.leftDisplay}” + “${snapshot.nextCandidate.rightDisplay}” (${snapshot.nextCandidate.frequency}×).`
      : '';
    return {
      tone: 'info',
      tag: 'Bytes UTF-8 puros',
      text: `Nenhuma fusão aplicada ainda: cada byte UTF-8 é um token individual (diacríticos como “ç” e “ã” aparecem divididos em 2 bytes).${nextHint}`,
      meta: `${snapshot.tokenCount} tokens · 1,00 B/tok`,
    };
  }

  const rule = snapshot.appliedRule;
  const reduced = trace.initialByteCount - snapshot.tokenCount;
  const reductionPct =
    trace.initialByteCount > 0 ? (reduced / trace.initialByteCount) * 100 : 0;

  if (!snapshot.nextCandidate) {
    return {
      tone: 'ok',
      tag: 'Saturação BPE',
      text: rule
        ? `Última fusão aplicada (#${rule.step}): “${rule.leftDisplay}” + “${rule.rightDisplay}” → “${rule.mergedDisplay}” (${rule.frequency}×). Não restam pares com frequência ≥ 2.`
        : 'Não restam pares adjacentes com frequência ≥ 2 neste trecho.',
      meta: `−${formatPt(reductionPct, 1)}% tokens · ${formatPt(snapshot.compressionRatio, 2)} B/tok`,
    };
  }

  return {
    tone: 'accent',
    tag: `Fusão #${snapshot.step}`,
    text: rule
      ? `Par mais frequente fundido: “${rule.leftDisplay}” + “${rule.rightDisplay}” → “${rule.mergedDisplay}” (${rule.frequency} ocorrências). Sequência comprimida em ${reduced} tokens (−${formatPt(reductionPct, 1)}%).`
      : `Fusão #${snapshot.step} aplicada.`,
    meta: `Próximo: “${snapshot.nextCandidate.leftDisplay}”+“${snapshot.nextCandidate.rightDisplay}” (${snapshot.nextCandidate.frequency}×)`,
  };
}

const PILL_CYCLE_COLORS = [
  CHART_COLORS[0],
  CHART_COLORS[1],
  CHART_COLORS[2],
  CHART_COLORS[3],
  CHART_COLORS[5],
] as const;

const STEP_BTN_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  justifyContent: 'center',
  minHeight: '38px',
  minWidth: '44px',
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

const COMPACT_TABLE_CELL_STYLE: CSSProperties = {
  padding: '6px 8px',
  borderBottom: '1px solid var(--line)',
  fontSize: '0.78rem',
  lineHeight: 1.35,
  verticalAlign: 'middle',
};

function BpeTokenizerLab(props: BpeTokenizerLabProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialBpeState(props), [props]);
  const [state, setState, resetState] = useSyncedProps<LabState>(initialState);
  const [showByteBadges, setShowByteBadges] = useState<boolean>(true);

  const textareaId = useId();
  const checkboxId = useId();

  const trace = useMemo(
    () => runDeterministicBpe(state.text, state.maxMerges),
    [state.text, state.maxMerges],
  );

  const effectiveStep = Math.min(state.step, trace.maxAchievableMerges);
  const snapshot = trace.steps[effectiveStep] ?? trace.steps[0];
  const regimeView = useMemo(() => getRegimeView(snapshot, trace), [snapshot, trace]);

  const comparison = useMemo(
    () => comparePtBrVsEn(effectiveStep, state.maxMerges),
    [effectiveStep, state.maxMerges],
  );

  // Curvas de compressão para o gráfico SVG (PT-BR nativo vs. EN nativo vs. texto ativo)
  const ptCurveTrace = useMemo(
    () => runDeterministicBpe(getBpePreset('pt-br').text, state.maxMerges),
    [state.maxMerges],
  );
  const enCurveTrace = useMemo(
    () => runDeterministicBpe(getBpePreset('en-tech').text, state.maxMerges),
    [state.maxMerges],
  );

  const matchingPresetId = useMemo(() => {
    for (const item of BPE_PRESETS) {
      if (item.text === state.text) {
        return item.id;
      }
    }
    return null;
  }, [state.text]);

  const isDefaultState =
    state.text === initialState.text &&
    effectiveStep === initialState.step &&
    state.maxMerges === initialState.maxMerges;

  const handleSelectPreset = (presetId: string): void => {
    const parsed = bpePresetSchema.safeParse(presetId);
    if (!parsed.success) return;
    const nextText = getBpePreset(parsed.data).text;
    const nextTrace = runDeterministicBpe(nextText, state.maxMerges);
    setState((prev) => ({
      ...prev,
      preset: parsed.data,
      text: nextText,
      step: Math.min(prev.step, nextTrace.maxAchievableMerges),
    }));
  };

  const handleTextChange = (nextText: string): void => {
    const clipped = nextText.slice(0, MAX_CUSTOM_TEXT_CHARS);
    const nextTrace = runDeterministicBpe(clipped, state.maxMerges);
    setState((prev) => ({
      ...prev,
      text: clipped,
      step: Math.min(prev.step, nextTrace.maxAchievableMerges),
    }));
  };

  const setStepClamped = (nextStep: number): void => {
    const clamped = Math.max(0, Math.min(nextStep, trace.maxAchievableMerges));
    setState((prev) => ({ ...prev, step: clamped }));
  };

  const appliedRules = trace.rules.slice(0, effectiveStep);

  // Dados do gráfico SVG de evolução de tokens (viewBox <= 560px)
  const maxChartY = useMemo(() => {
    const rawMax = Math.max(
      trace.initialByteCount,
      ptCurveTrace.initialByteCount,
      enCurveTrace.initialByteCount,
      10,
    );
    return Math.ceil(rawMax / 20) * 20;
  }, [trace.initialByteCount, ptCurveTrace.initialByteCount, enCurveTrace.initialByteCount]);

  const isCustomOrCode = matchingPresetId !== 'pt-br' && matchingPresetId !== 'en-tech';

  return (
    <LabShell
      ariaLabel="Laboratório interativo de tokenização Byte-Level BPE"
      title="Laboratório Byte-Level BPE — Fusões, Fronteiras e Fertilidade"
      subtitle="Avance passo a passo nas fusões de pares de bytes mais frequentes, edite o texto livremente e compare o custo em tokens entre português técnico e inglês."
      presets={BPE_PRESETS}
      activePresetId={matchingPresetId}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          Dica experimental: volte ao passo <strong>0</strong> no cenário{' '}
          <strong>Português técnico</strong> e avance <strong>+1 passo</strong> de cada vez —
          observe como o BPE primeiro reconstrói os bytes UTF-8 de <em>ç</em> e <em>ã</em> antes de
          formar o sufixo <em>ção</em>, elevando a fertilidade em comparação ao inglês ASCII.
        </>
      }
    >
      <RegimeBanner tone={regimeView.tone} tag={regimeView.tag} meta={regimeView.meta}>
        {regimeView.text}
      </RegimeBanner>

      {/* Área de entrada de texto + controles de passo */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
          gap: '14px 20px',
          paddingBottom: '14px',
          borderBottom: '1px solid var(--line)',
          alignItems: 'start',
        }}
      >
        {/* Entrada de texto livre */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', minWidth: 0 }}>
          <div
            style={{
              display: 'flex',
              alignItems: 'baseline',
              justifyContent: 'space-between',
              gap: '8px',
            }}
          >
            <label
              htmlFor={textareaId}
              style={{ fontSize: '0.84rem', fontWeight: 600, color: 'var(--ink)' }}
            >
              Texto de entrada (editável)
            </label>
            <span
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: '0.74rem',
                fontVariantNumeric: 'tabular-nums',
                color: 'var(--muted)',
              }}
            >
              {trace.charCount}/{MAX_CUSTOM_TEXT_CHARS} chars · {trace.initialByteCount} B UTF-8
            </span>
          </div>
          <textarea
            id={textareaId}
            rows={3}
            value={state.text}
            maxLength={MAX_CUSTOM_TEXT_CHARS}
            onChange={(e) => handleTextChange(e.target.value)}
            aria-label="Texto de entrada para tokenização BPE"
            style={{
              width: '100%',
              resize: 'vertical',
              minHeight: '78px',
              padding: '8px 10px',
              borderRadius: 'var(--radius-sm)',
              border: '1px solid var(--border-strong)',
              backgroundColor: 'var(--paper)',
              color: 'var(--ink)',
              fontFamily: 'var(--font-mono)',
              fontSize: '0.82rem',
              lineHeight: 1.45,
            }}
          />
          <label
            htmlFor={checkboxId}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '8px',
              fontSize: '0.78rem',
              color: 'var(--muted)',
              cursor: 'pointer',
              minHeight: '32px',
            }}
          >
            <input
              id={checkboxId}
              type="checkbox"
              checked={showByteBadges}
              onChange={(e) => setShowByteBadges(e.target.checked)}
              style={{ accentColor: 'var(--accent)', width: '16px', height: '16px' }}
            />
            Exibir contagem de bytes UTF-8 em cada pílula
          </label>
        </div>

        {/* Controle deslizante + botões passo a passo */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', minWidth: 0 }}>
          <ParamSlider
            label="Fusões BPE aplicadas"
            value={effectiveStep}
            min={0}
            max={Math.max(1, trace.maxAchievableMerges)}
            step={1}
            disabled={trace.maxAchievableMerges === 0}
            showBounds
            onChange={setStepClamped}
            formatValue={(v) => `${v} / ${trace.maxAchievableMerges}`}
            hint={
              trace.maxAchievableMerges < state.maxMerges
                ? `Este texto satura após ${trace.maxAchievableMerges} fusões (nenhum par restante ocorre ≥ 2 vezes).`
                : `Orçamento configurado: até ${state.maxMerges} fusões determinísticas.`
            }
          />

          <div
            role="group"
            aria-label="Controles passo a passo de fusão BPE"
            style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}
          >
            <button
              type="button"
              style={{
                ...STEP_BTN_STYLE,
                opacity: effectiveStep === 0 ? 0.5 : 1,
                cursor: effectiveStep === 0 ? 'not-allowed' : 'pointer',
              }}
              disabled={effectiveStep === 0}
              onClick={() => setStepClamped(0)}
              aria-label="Reiniciar para zero fusões (bytes UTF-8 puros)"
            >
              Reiniciar (0)
            </button>
            <button
              type="button"
              style={{
                ...STEP_BTN_STYLE,
                opacity: effectiveStep === 0 ? 0.5 : 1,
                cursor: effectiveStep === 0 ? 'not-allowed' : 'pointer',
              }}
              disabled={effectiveStep === 0}
              onClick={() => setStepClamped(effectiveStep - 1)}
              aria-label="Retroceder uma fusão BPE"
            >
              −1
            </button>
            <button
              type="button"
              style={{
                ...STEP_BTN_STYLE,
                backgroundColor:
                  effectiveStep < trace.maxAchievableMerges ? 'var(--accent)' : 'var(--paper)',
                borderColor:
                  effectiveStep < trace.maxAchievableMerges
                    ? 'var(--accent)'
                    : 'var(--border-strong)',
                color:
                  effectiveStep < trace.maxAchievableMerges ? 'var(--accent-ink)' : 'var(--ink)',
                opacity: effectiveStep >= trace.maxAchievableMerges ? 0.5 : 1,
                cursor: effectiveStep >= trace.maxAchievableMerges ? 'not-allowed' : 'pointer',
              }}
              disabled={effectiveStep >= trace.maxAchievableMerges}
              onClick={() => setStepClamped(effectiveStep + 1)}
              aria-label="Avançar uma fusão BPE"
            >
              +1 passo
            </button>
            <button
              type="button"
              style={{
                ...STEP_BTN_STYLE,
                opacity: effectiveStep >= trace.maxAchievableMerges ? 0.5 : 1,
                cursor: effectiveStep >= trace.maxAchievableMerges ? 'not-allowed' : 'pointer',
              }}
              disabled={effectiveStep >= trace.maxAchievableMerges}
              onClick={() => setStepClamped(trace.maxAchievableMerges)}
              aria-label="Ir para o máximo de fusões disponíveis"
            >
              Máximo ({trace.maxAchievableMerges})
            </button>
          </div>
        </div>
      </div>

      {/* Faixa de KPIs em tempo real */}
      <KpiStrip ariaLabel="Métricas de tokenização em tempo real">
        <KpiCard
          label="Tokens gerados"
          value={String(snapshot.tokenCount)}
          sublabel={`de ${trace.initialByteCount} bytes UTF-8 iniciais`}
          tone="accent"
        />
        <KpiCard
          label="Taxa de fertilidade"
          value={`${formatPt(snapshot.fertility, 2)} tok/pal`}
          sublabel={`${trace.wordCount} palavras lexicais`}
          tone={snapshot.fertility <= 2.2 ? 'ok' : snapshot.fertility <= 4 ? 'info' : 'warn'}
        />
        <KpiCard
          label="Razão de compressão"
          value={`${formatPt(snapshot.compressionRatio, 2)} B/tok`}
          sublabel="bytes UTF-8 por token"
          tone={snapshot.compressionRatio >= 2.2 ? 'ok' : 'neutral'}
        />
        <KpiCard
          label="Vocabulário efetivo |V|"
          value={String(snapshot.vocabSize)}
          sublabel={`256 bytes + ${effectiveStep} fusões (${snapshot.uniqueTokenTypes} ativos)`}
          tone="info"
        />
      </KpiStrip>

      {/* Painel 1: Visualização das pílulas de tokens com fronteiras explícitas */}
      <VizPanel
        title={`Sequência segmentada (${snapshot.tokenCount} tokens)`}
        subtitle="Cada pílula representa um token emitido ao modelo; espaços aparecem como ␣ e quebras de linha como ↵."
        legend={
          <>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <span
                aria-hidden="true"
                style={{
                  display: 'inline-block',
                  width: '12px',
                  height: '12px',
                  borderRadius: '3px',
                  border: '2px solid var(--accent)',
                  backgroundColor: 'var(--accent-soft)',
                }}
              />
              Recém-fundido no passo #{effectiveStep}
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <span
                aria-hidden="true"
                style={{
                  display: 'inline-block',
                  width: '12px',
                  height: '12px',
                  borderRadius: '3px',
                  border: '1.5px dashed var(--warn)',
                  backgroundColor: 'var(--warn-soft)',
                }}
              />
              Byte UTF-8 parcial (ex.: metade de ç/ã)
            </span>
          </>
        }
      >
        {snapshot.tokens.length === 0 ? (
          <p style={{ margin: '8px 0', color: 'var(--muted)', fontSize: '0.84rem' }}>
            Nenhum token para exibir. Digite algum texto acima.
          </p>
        ) : (
          <div
            role="list"
            aria-label="Tokens resultantes da segmentação BPE"
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              gap: '6px 5px',
              padding: '6px 2px',
              alignItems: 'center',
            }}
          >
            {snapshot.tokens.map((tok) => {
              const cycleColor = PILL_CYCLE_COLORS[tok.index % PILL_CYCLE_COLORS.length];
              const isPartial = !tok.isValidUtf8;
              const isNew = tok.isNewlyMerged;

              const borderColor = isNew
                ? 'var(--accent)'
                : isPartial
                  ? 'var(--warn)'
                  : cycleColor;

              const bgColor = isNew
                ? 'var(--accent-soft)'
                : isPartial
                  ? 'var(--warn-soft)'
                  : `color-mix(in srgb, ${cycleColor} 11%, var(--paper))`;

              return (
                <span
                  key={`${tok.index}-${tok.hex}`}
                  role="listitem"
                  title={`Token #${tok.index + 1} · ${tok.bytes.length} byte(s) UTF-8 · hex: ${tok.hex}${isNew ? ' · criado nesta fusão' : ''}${isPartial ? ' · byte UTF-8 parcial' : ''}`}
                  style={{
                    display: 'inline-flex',
                    alignItems: 'baseline',
                    gap: '4px',
                    padding: '3px 7px',
                    borderRadius: 'var(--radius-xs)',
                    border: `${isNew ? '2px' : '1px'} ${isPartial ? 'dashed' : 'solid'} ${borderColor}`,
                    backgroundColor: bgColor,
                    color: 'var(--ink)',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.82rem',
                    fontWeight: isNew ? 700 : 500,
                    lineHeight: 1.35,
                  }}
                >
                  <span>{tok.display}</span>
                  {showByteBadges && (
                    <span
                      aria-hidden="true"
                      style={{
                        fontSize: '0.68rem',
                        fontWeight: 600,
                        color: isPartial ? 'var(--warn)' : 'var(--muted)',
                        fontVariantNumeric: 'tabular-nums',
                      }}
                    >
                      {tok.bytes.length}B
                    </span>
                  )}
                </span>
              );
            })}
          </div>
        )}
      </VizPanel>

      {/* Painel 2: Tabela de fusões aplicadas + Comparação PT-BR vs. EN */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
          gap: '14px',
          alignItems: 'start',
        }}
      >
        {/* Tabela de fusões aplicadas */}
        <VizPanel
          title={`Tabela de fusões aplicadas (${appliedRules.length})`}
          subtitle="Ordem determinística: par de maior frequência (desempate lexicográfico por bytes)."
        >
          {appliedRules.length === 0 ? (
            <p style={{ margin: '6px 0', fontSize: '0.82rem', color: 'var(--muted)' }}>
              Nenhuma fusão aplicada no passo 0. Clique em <strong>+1 passo</strong> para fundir o
              primeiro par
              {snapshot.nextCandidate
                ? ` (“${snapshot.nextCandidate.leftDisplay}” + “${snapshot.nextCandidate.rightDisplay}”, ${snapshot.nextCandidate.frequency}×).`
                : '.'}
            </p>
          ) : (
            <div style={{ maxHeight: '264px', overflowY: 'auto' }}>
              <table
                style={{
                  width: '100%',
                  borderCollapse: 'collapse',
                  fontVariantNumeric: 'tabular-nums',
                }}
              >
                <thead>
                  <tr
                    style={{
                      textAlign: 'left',
                      color: 'var(--muted)',
                      borderBottom: '1px solid var(--border-strong)',
                    }}
                  >
                    <th style={{ ...COMPACT_TABLE_CELL_STYLE, fontWeight: 700 }}>#</th>
                    <th style={{ ...COMPACT_TABLE_CELL_STYLE, fontWeight: 700 }}>Par fundido</th>
                    <th style={{ ...COMPACT_TABLE_CELL_STYLE, fontWeight: 700 }}>Novo token</th>
                    <th
                      style={{
                        ...COMPACT_TABLE_CELL_STYLE,
                        fontWeight: 700,
                        textAlign: 'right',
                      }}
                    >
                      Freq.
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {[...appliedRules].reverse().map((rule) => {
                    const isCurrent = rule.step === effectiveStep;
                    return (
                      <tr
                        key={rule.step}
                        style={{
                          backgroundColor: isCurrent ? 'var(--accent-soft)' : 'transparent',
                          fontWeight: isCurrent ? 700 : 400,
                        }}
                      >
                        <td
                          style={{
                            ...COMPACT_TABLE_CELL_STYLE,
                            fontFamily: 'var(--font-mono)',
                            color: isCurrent ? 'var(--accent)' : 'var(--muted)',
                          }}
                        >
                          {rule.step}
                        </td>
                        <td
                          style={{
                            ...COMPACT_TABLE_CELL_STYLE,
                            fontFamily: 'var(--font-mono)',
                          }}
                        >
                          {rule.leftDisplay} <span style={{ color: 'var(--muted)' }}>+</span>{' '}
                          {rule.rightDisplay}
                        </td>
                        <td
                          style={{
                            ...COMPACT_TABLE_CELL_STYLE,
                            fontFamily: 'var(--font-mono)',
                            color: isCurrent ? 'var(--accent)' : 'var(--ink)',
                          }}
                        >
                          {rule.mergedDisplay}{' '}
                          <span style={{ color: 'var(--muted)', fontSize: '0.7rem' }}>
                            ({rule.mergedBytes.length}B)
                          </span>
                        </td>
                        <td
                          style={{
                            ...COMPACT_TABLE_CELL_STYLE,
                            fontFamily: 'var(--font-mono)',
                            textAlign: 'right',
                          }}
                        >
                          {rule.frequency}×
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </VizPanel>

        {/* Comparação instantânea PT-BR vs. EN + Curva de compressão SVG */}
        <VizPanel
          title={`Comparação PT-BR vs. EN (com ${effectiveStep} fusões)`}
          subtitle="Mesma frase técnica sob vocabulário nativo e sob transferência de regras treinadas só em inglês."
          legend={
            <>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                <svg width={18} height={10} viewBox="0 0 18 10" aria-hidden="true">
                  <line
                    x1={1}
                    y1={5}
                    x2={17}
                    y2={5}
                    stroke={CHART_COLORS[0]}
                    strokeWidth={2.2}
                  />
                </svg>
                PT-BR nativo
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                <svg width={18} height={10} viewBox="0 0 18 10" aria-hidden="true">
                  <line
                    x1={1}
                    y1={5}
                    x2={17}
                    y2={5}
                    stroke={CHART_COLORS[1]}
                    strokeWidth={2.2}
                    strokeDasharray={CHART_DASH_PATTERNS[1]}
                  />
                </svg>
                EN nativo
              </span>
              {isCustomOrCode && (
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                  <svg width={18} height={10} viewBox="0 0 18 10" aria-hidden="true">
                    <line
                      x1={1}
                      y1={5}
                      x2={17}
                      y2={5}
                      stroke={CHART_COLORS[2]}
                      strokeWidth={2.2}
                      strokeDasharray={CHART_DASH_PATTERNS[2]}
                    />
                  </svg>
                  Texto ativo
                </span>
              )}
            </>
          }
        >
          {/* Mini-tabela comparativa direta PT-BR vs EN */}
          <table
            style={{
              width: '100%',
              borderCollapse: 'collapse',
              fontVariantNumeric: 'tabular-nums',
              marginBottom: '8px',
            }}
          >
            <thead>
              <tr
                style={{
                  textAlign: 'left',
                  color: 'var(--muted)',
                  borderBottom: '1px solid var(--border-strong)',
                }}
              >
                <th style={{ ...COMPACT_TABLE_CELL_STYLE, fontWeight: 700 }}>Cenário</th>
                <th
                  style={{ ...COMPACT_TABLE_CELL_STYLE, fontWeight: 700, textAlign: 'right' }}
                >
                  Tokens
                </th>
                <th
                  style={{ ...COMPACT_TABLE_CELL_STYLE, fontWeight: 700, textAlign: 'right' }}
                >
                  Fertil.
                </th>
                <th
                  style={{ ...COMPACT_TABLE_CELL_STYLE, fontWeight: 700, textAlign: 'right' }}
                >
                  B/tok
                </th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td style={COMPACT_TABLE_CELL_STYLE}>
                  <strong>EN</strong> (regras EN)
                </td>
                <td
                  style={{
                    ...COMPACT_TABLE_CELL_STYLE,
                    fontFamily: 'var(--font-mono)',
                    textAlign: 'right',
                  }}
                >
                  {comparison.enNative.tokens}
                </td>
                <td
                  style={{
                    ...COMPACT_TABLE_CELL_STYLE,
                    fontFamily: 'var(--font-mono)',
                    textAlign: 'right',
                  }}
                >
                  {formatPt(comparison.enNative.fertility, 2)}
                </td>
                <td
                  style={{
                    ...COMPACT_TABLE_CELL_STYLE,
                    fontFamily: 'var(--font-mono)',
                    textAlign: 'right',
                  }}
                >
                  {formatPt(comparison.enNative.compressionRatio, 2)}
                </td>
              </tr>
              <tr>
                <td style={COMPACT_TABLE_CELL_STYLE}>
                  <strong>PT-BR</strong> (regras PT-BR)
                </td>
                <td
                  style={{
                    ...COMPACT_TABLE_CELL_STYLE,
                    fontFamily: 'var(--font-mono)',
                    textAlign: 'right',
                  }}
                >
                  {comparison.ptNative.tokens}
                </td>
                <td
                  style={{
                    ...COMPACT_TABLE_CELL_STYLE,
                    fontFamily: 'var(--font-mono)',
                    textAlign: 'right',
                  }}
                >
                  {formatPt(comparison.ptNative.fertility, 2)}
                </td>
                <td
                  style={{
                    ...COMPACT_TABLE_CELL_STYLE,
                    fontFamily: 'var(--font-mono)',
                    textAlign: 'right',
                  }}
                >
                  {formatPt(comparison.ptNative.compressionRatio, 2)}
                </td>
              </tr>
              <tr style={{ backgroundColor: 'var(--warn-soft)' }}>
                <td style={COMPACT_TABLE_CELL_STYLE}>
                  <strong>PT-BR</strong> sob vocab. EN
                </td>
                <td
                  style={{
                    ...COMPACT_TABLE_CELL_STYLE,
                    fontFamily: 'var(--font-mono)',
                    fontWeight: 700,
                    color: 'var(--warn)',
                    textAlign: 'right',
                  }}
                >
                  {comparison.ptUnderEnVocab.tokens}
                </td>
                <td
                  style={{
                    ...COMPACT_TABLE_CELL_STYLE,
                    fontFamily: 'var(--font-mono)',
                    fontWeight: 700,
                    color: 'var(--warn)',
                    textAlign: 'right',
                  }}
                >
                  {formatPt(comparison.ptUnderEnVocab.fertility, 2)}
                </td>
                <td
                  style={{
                    ...COMPACT_TABLE_CELL_STYLE,
                    fontFamily: 'var(--font-mono)',
                    textAlign: 'right',
                  }}
                >
                  {formatPt(comparison.ptUnderEnVocab.compressionRatio, 2)}
                </td>
              </tr>
            </tbody>
          </table>

          {/* Curva SVG de tokens restantes ao longo das fusões */}
          <SvgPlotFrame
            width={420}
            height={176}
            margin={{ top: 14, right: 16, bottom: 40, left: 48 }}
            xDomain={[0, Math.max(1, state.maxMerges)]}
            yDomain={[0, maxChartY]}
            xTicks={[0, Math.round(Math.max(1, state.maxMerges) / 2), Math.max(1, state.maxMerges)]}
            yTicks={[0, Math.round(maxChartY / 2), maxChartY]}
            xLabel="Fusões BPE aplicadas"
            yLabel="Tokens"
            showZeroLines={false}
            ariaLabel="Curva de redução do número de tokens em função das fusões BPE para português e inglês"
          >
            {({ innerHeight, xScale, yScale }) => {
              const toPath = (tTrace: BpeTrace): string =>
                tTrace.steps
                  .map(
                    (snap, i) =>
                      `${i === 0 ? 'M' : 'L'} ${xScale(snap.step).toFixed(1)} ${yScale(snap.tokenCount).toFixed(1)}`,
                  )
                  .join(' ');

              const activeX = xScale(effectiveStep);
              const ptCurSnap =
                ptCurveTrace.steps[Math.min(effectiveStep, ptCurveTrace.steps.length - 1)];
              const enCurSnap =
                enCurveTrace.steps[Math.min(effectiveStep, enCurveTrace.steps.length - 1)];

              return (
                <>
                  {/* Marcador vertical do passo atual */}
                  <line
                    x1={activeX}
                    y1={0}
                    x2={activeX}
                    y2={innerHeight}
                    stroke={SVG_TOKENS.accent}
                    strokeWidth={1.2}
                    strokeDasharray="3 3"
                  />

                  {/* Curvas PT-BR, EN e (se diferente) texto ativo */}
                  <path
                    d={toPath(ptCurveTrace)}
                    fill="none"
                    stroke={CHART_COLORS[0]}
                    strokeWidth={2.1}
                  />
                  <path
                    d={toPath(enCurveTrace)}
                    fill="none"
                    stroke={CHART_COLORS[1]}
                    strokeWidth={2.1}
                    strokeDasharray={CHART_DASH_PATTERNS[1]}
                  />
                  {isCustomOrCode && (
                    <path
                      d={toPath(trace)}
                      fill="none"
                      stroke={CHART_COLORS[2]}
                      strokeWidth={2.1}
                      strokeDasharray={CHART_DASH_PATTERNS[2]}
                    />
                  )}

                  {/* Pontos no passo atual */}
                  <circle
                    cx={xScale(ptCurSnap.step)}
                    cy={yScale(ptCurSnap.tokenCount)}
                    r={3.8}
                    fill={CHART_COLORS[0]}
                    stroke={SVG_TOKENS.paper}
                    strokeWidth={1.2}
                  />
                  <circle
                    cx={xScale(enCurSnap.step)}
                    cy={yScale(enCurSnap.tokenCount)}
                    r={3.8}
                    fill={CHART_COLORS[1]}
                    stroke={SVG_TOKENS.paper}
                    strokeWidth={1.2}
                  />
                  {isCustomOrCode && (
                    <circle
                      cx={xScale(snapshot.step)}
                      cy={yScale(snapshot.tokenCount)}
                      r={3.8}
                      fill={CHART_COLORS[2]}
                      stroke={SVG_TOKENS.paper}
                      strokeWidth={1.2}
                    />
                  )}
                </>
              );
            }}
          </SvgPlotFrame>

          <p className="wlab-viz-caption" style={{ marginTop: '4px' }}>
            Sob regras treinadas apenas em inglês ({effectiveStep} fusões), o trecho paralelo em
            PT-BR exige{' '}
            <strong>
              {comparison.ptUnderEnVocab.tokens} tokens ({formatPt(comparison.ptUnderEnVocab.overheadPctVsEn, 1)}%{' '}
              {comparison.ptUnderEnVocab.overheadPctVsEn >= 0 ? 'a mais' : 'a menos'} que o EN)
            </strong>
            .
          </p>
        </VizPanel>
      </div>
    </LabShell>
  );
}

export const bpeTokenizerLabWidget: WidgetDefinition<BpeTokenizerLabProps> = {
  id: 'bpe-tokenizer-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Laboratório Interativo de Tokenização BPE',
  propsSchema: bpeTokenizerLabPropsSchema,
  defaultProps: DEFAULT_BPE_TOKENIZER_PROPS,
  Component: BpeTokenizerLab,
};
