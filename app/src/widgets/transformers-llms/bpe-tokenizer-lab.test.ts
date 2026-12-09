// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  BPE_PRESETS,
  DEFAULT_BPE_TOKENIZER_PROPS,
  bpeTokenizerLabPropsSchema,
  bpeTokenizerLabWidget,
  comparePtBrVsEn,
  encodeUtf8Bytes,
  encodeWithBpeRules,
  formatBytesDisplay,
  getBpePreset,
  resolveInitialBpeState,
  runDeterministicBpe,
} from './bpe-tokenizer-lab';

describe('bpe-tokenizer-lab widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com id, bookSlug e kind corretos', () => {
    expect(isWidgetDefinition(bpeTokenizerLabWidget)).toBe(true);
    expect(bpeTokenizerLabWidget.id).toBe('bpe-tokenizer-lab');
    expect(bpeTokenizerLabWidget.bookSlug).toBe('transformers-llms');
    expect(bpeTokenizerLabWidget.kind).toBe('interactive_lab');
  });

  it('valida defaultProps, objeto vazio e combinações válidas no propsSchema', () => {
    expect(bpeTokenizerLabPropsSchema.safeParse(DEFAULT_BPE_TOKENIZER_PROPS).success).toBe(true);
    expect(bpeTokenizerLabPropsSchema.safeParse({}).success).toBe(true);
    expect(bpeTokenizerLabPropsSchema.safeParse({ preset: 'en-tech' }).success).toBe(true);
    expect(
      bpeTokenizerLabPropsSchema.safeParse({ preset: 'codigo-py', maxMerges: 24 }).success,
    ).toBe(true);
  });

  it('rejeita entradas inválidas e propriedades extras (Zod strict)', () => {
    expect(bpeTokenizerLabPropsSchema.safeParse({ preset: 'espanhol' }).success).toBe(false);
    expect(bpeTokenizerLabPropsSchema.safeParse({ maxMerges: 0 }).success).toBe(false);
    expect(bpeTokenizerLabPropsSchema.safeParse({ maxMerges: 3.5 }).success).toBe(false);
    expect(bpeTokenizerLabPropsSchema.safeParse({ maxMerges: 999 }).success).toBe(false);
    expect(bpeTokenizerLabPropsSchema.safeParse({ extra: true }).success).toBe(false);
  });

  it('resolve estado inicial coerente para todos os presets', () => {
    for (const preset of BPE_PRESETS) {
      const state = resolveInitialBpeState({ preset: preset.id, maxMerges: 16 });
      expect(state.preset).toBe(preset.id);
      expect(state.text).toBe(preset.text);
      expect(state.step).toBeGreaterThan(0);
      expect(state.step).toBeLessThanOrEqual(16);
    }
  });
});

describe('runDeterministicBpe — invariantes matemáticos e semânticos', () => {
  it('conserva exatamente a sequência original de bytes UTF-8 em todos os passos (lossless)', () => {
    for (const preset of BPE_PRESETS) {
      const expectedBytes = encodeUtf8Bytes(preset.text);
      const trace = runDeterministicBpe(preset.text, 20);
      expect(trace.initialByteCount).toBe(expectedBytes.length);
      expect(trace.steps[0].tokenCount).toBe(expectedBytes.length);
      expect(trace.steps[0].compressionRatio).toBeCloseTo(1, 12);

      for (const snap of trace.steps) {
        const reconstructed = snap.tokens.flatMap((t) => [...t.bytes]);
        expect(reconstructed).toEqual(expectedBytes);
        expect(snap.vocabSize).toBe(256 + snap.step);
      }
    }
  });

  it('é estritamente monotônico: cada fusão reduz o número de tokens e eleva bytes/token', () => {
    const trace = runDeterministicBpe(getBpePreset('pt-br').text, 16);
    expect(trace.maxAchievableMerges).toBeGreaterThanOrEqual(12);

    for (let i = 1; i < trace.steps.length; i += 1) {
      const prev = trace.steps[i - 1];
      const curr = trace.steps[i];
      const rule = curr.appliedRule!;
      expect(rule.frequency).toBeGreaterThanOrEqual(2);
      expect(curr.tokenCount).toBeLessThan(prev.tokenCount);
      expect(curr.compressionRatio).toBeGreaterThan(prev.compressionRatio);
      expect(curr.fertility).toBeLessThan(prev.fertility);
    }
  });

  it('é 100% determinístico entre chamadas repetidas e trata entradas vazias ou sem pares repetidos', () => {
    const text = getBpePreset('codigo-py').text;
    const t1 = runDeterministicBpe(text, 14);
    const t2 = runDeterministicBpe(text, 14);
    expect(t1.rules).toEqual(t2.rules);
    expect(t1.steps[t1.steps.length - 1].tokens).toEqual(t2.steps[t2.steps.length - 1].tokens);

    const empty = runDeterministicBpe('', 10);
    expect(empty.initialByteCount).toBe(0);
    expect(empty.maxAchievableMerges).toBe(0);
    expect(empty.steps[0].tokenCount).toBe(0);
    expect(empty.steps[0].fertility).toBe(0);

    const unique = runDeterministicBpe('abcdef', 10);
    expect(unique.maxAchievableMerges).toBe(0);
    expect(unique.steps[0].tokenCount).toBe(6);
  });

  it('evidencia bytes UTF-8 parciais em PT-BR no passo 0 e penalidade sob vocabulário EN', () => {
    const ptText = getBpePreset('pt-br').text;
    const ptTrace = runDeterministicBpe(ptText, 16);

    // No passo 0, diacríticos multi-byte ("ç", "ã") aparecem como bytes UTF-8 incompletos
    const partialAtZero = ptTrace.steps[0].tokens.filter((t) => !t.isValidUtf8);
    expect(partialAtZero.length).toBeGreaterThan(0);
    expect(formatBytesDisplay([0xc3]).isValidUtf8).toBe(false);
    expect(formatBytesDisplay([0xc3, 0xa7])).toEqual({ display: 'ç', isValidUtf8: true });

    // Sob vocabulário treinado apenas em EN (16 fusões), PT-BR exige significativamente mais tokens que EN
    const cmp = comparePtBrVsEn(16, 16);
    expect(cmp.ptUnderEnVocab.tokens).toBeGreaterThan(cmp.enNative.tokens);
    expect(cmp.ptUnderEnVocab.fertility).toBeGreaterThan(cmp.enNative.fertility);
    expect(cmp.ptUnderEnVocab.overheadPctVsEn).toBeGreaterThan(20);

    // encodeWithBpeRules preserva lossless round-trip
    const enTrace = runDeterministicBpe(getBpePreset('en-tech').text, 16);
    const encoded = encodeWithBpeRules(ptText, enTrace.rules);
    expect(encoded.tokens.flatMap((t) => [...t.bytes])).toEqual(encodeUtf8Bytes(ptText));
  });
});
