// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_SENTENCE_SURGERY_PROPS,
  SENTENCE_SURGERY_PRESETS,
  SENTENCE_SURGERY_PRESET_IDS,
  SENTENCE_SURGERY_STAGES,
  computeAllStageMetrics,
  computeSurgeryMetrics,
  countWords,
  getSurgeryPreset,
  resolveInitialState,
  sentenceSurgeryLabPropsSchema,
  sentenceSurgeryLabWidget,
} from './sentence-surgery-lab';

describe('sentence-surgery-lab — contrato WidgetDefinition e propsSchema', () => {
  it('satisfaz WidgetDefinition com metadados e rótulos exatos em PT-BR', () => {
    expect(isWidgetDefinition(sentenceSurgeryLabWidget)).toBe(true);
    expect(sentenceSurgeryLabWidget.id).toBe('sentence-surgery-lab');
    expect(sentenceSurgeryLabWidget.bookSlug).toBe('escrita-argumentacao');
    expect(sentenceSurgeryLabWidget.kind).toBe('interactive_lab');
    expect(sentenceSurgeryLabWidget.defaultProps).toEqual({
      preset: 'memo-burocratico',
      stage: 0,
    });

    expect(SENTENCE_SURGERY_PRESETS.map((p) => p.label)).toEqual([
      'Memo Burocrático',
      'Passiva Oculta',
      'Nominalização Acadêmica',
      'Cláusulas Empilhadas',
    ]);

    expect(SENTENCE_SURGERY_STAGES.map((s) => s.label)).toEqual([
      'Original',
      '1. Recuperar sujeito',
      '2. Desnominalizar verbo',
      '3. Cortar gordura',
    ]);
  });

  it('valida defaultProps, objeto vazio e combinações válidas de preset e stage', () => {
    expect(
      sentenceSurgeryLabPropsSchema.safeParse(DEFAULT_SENTENCE_SURGERY_PROPS).success,
    ).toBe(true);
    expect(sentenceSurgeryLabPropsSchema.safeParse({}).success).toBe(true);

    for (const preset of SENTENCE_SURGERY_PRESET_IDS) {
      for (const stage of [0, 1, 2, 3] as const) {
        expect(
          sentenceSurgeryLabPropsSchema.safeParse({ preset, stage }).success,
        ).toBe(true);
      }
    }
  });

  it('rejeita presets inválidos, estágios fora de 0..3 e propriedades extras (.strict())', () => {
    expect(
      sentenceSurgeryLabPropsSchema.safeParse({ preset: 'inexistente' }).success,
    ).toBe(false);
    expect(sentenceSurgeryLabPropsSchema.safeParse({ stage: -1 }).success).toBe(false);
    expect(sentenceSurgeryLabPropsSchema.safeParse({ stage: 4 }).success).toBe(false);
    expect(sentenceSurgeryLabPropsSchema.safeParse({ stage: 1.5 }).success).toBe(false);
    expect(sentenceSurgeryLabPropsSchema.safeParse({ stage: '2' }).success).toBe(false);
    expect(
      sentenceSurgeryLabPropsSchema.safeParse({ preset: 'memo-burocratico', extra: 1 })
        .success,
    ).toBe(false);
  });

  it('resolveInitialState aplica padrões e respeita sobrescritas explícitas', () => {
    expect(resolveInitialState({})).toEqual({
      preset: 'memo-burocratico',
      stage: 0,
    });
    expect(resolveInitialState({ preset: 'passiva-oculta' })).toEqual({
      preset: 'passiva-oculta',
      stage: 0,
    });
    expect(resolveInitialState({ stage: 3 })).toEqual({
      preset: 'memo-burocratico',
      stage: 3,
    });
    expect(
      resolveInitialState({ preset: 'clausula-empilhada', stage: 2 }),
    ).toEqual({
      preset: 'clausula-empilhada',
      stage: 2,
    });
  });
});

describe('sentence-surgery-lab — invariantes de monotonicidade nos 4 presets', () => {
  it('countWords conta palavras reais sem depender de espaços extras', () => {
    expect(countWords('')).toBe(0);
    expect(countWords('   ')).toBe(0);
    expect(countWords('A diretoria flexibilizará o regime.')).toBe(5);
  });

  it.each(SENTENCE_SURGERY_PRESET_IDS)(
    'preset "%s": wordCount cai estritamente, nominalizações zeram e distância sujeito–verbo diminui',
    (presetId) => {
      const preset = getSurgeryPreset(presetId);
      expect(preset.id).toBe(presetId);
      expect(preset.stages).toHaveLength(4);

      const metrics = computeAllStageMetrics(presetId);
      expect(metrics).toHaveLength(4);

      // Verificação de formatação limpa em cada estágio
      for (const m of metrics) {
        expect(m.plainText.length).toBeGreaterThan(20);
        expect(m.plainText).not.toMatch(/\s{2,}/);
        expect(m.plainText.endsWith('.')).toBe(true);
        expect(m.wordCount).toBe(countWords(m.plainText));
      }

      const [m0, m1, m2, m3] = metrics;

      // Baseline (estágio 0) tem problemas reais a corrigir
      expect(m0.wordsRemoved).toBe(0);
      expect(m0.reductionRatio).toBe(0);
      expect(m0.nominalizations).toBeGreaterThanOrEqual(4);
      expect(m0.subjectVerbDistance).toBeGreaterThanOrEqual(6);

      // Monotonicidade estrita de wordCount em cada passada: 0 > 1 > 2 > 3
      expect(m0.wordCount).toBeGreaterThan(m1.wordCount);
      expect(m1.wordCount).toBeGreaterThan(m2.wordCount);
      expect(m2.wordCount).toBeGreaterThan(m3.wordCount);

      // Nominalizações não-crescentes e zeradas no estágio final (e já no estágio 2)
      expect(m0.nominalizations).toBeGreaterThanOrEqual(m1.nominalizations);
      expect(m1.nominalizations).toBeGreaterThanOrEqual(m2.nominalizations);
      expect(m2.nominalizations).toBe(0);
      expect(m3.nominalizations).toBe(0);

      // Distância sujeito–verbo não-crescente e estritamente menor no estágio 3
      expect(m0.subjectVerbDistance).toBeGreaterThanOrEqual(m1.subjectVerbDistance);
      expect(m1.subjectVerbDistance).toBeGreaterThanOrEqual(m2.subjectVerbDistance);
      expect(m2.subjectVerbDistance).toBeGreaterThanOrEqual(m3.subjectVerbDistance);
      expect(m3.subjectVerbDistance).toBeLessThan(m0.subjectVerbDistance);
      expect(m3.subjectVerbDistance).toBeLessThanOrEqual(1);

      // Redução substantiva de palavras (>= 40%) preservando a coerência
      expect(m3.wordsRemoved).toBe(m0.wordCount - m3.wordCount);
      expect(m3.reductionRatio).toBeGreaterThanOrEqual(0.4);
      expect(m3.reductionRatio).toBeLessThan(0.75);
    },
  );

  it('computeSurgeryMetrics retorna valores exatos para clausula-empilhada (18 palavras intercaladas -> 0)', () => {
    const stage0 = computeSurgeryMetrics('clausula-empilhada', 0);
    const stage3 = computeSurgeryMetrics('clausula-empilhada', 3);

    expect(stage0.subjectVerbDistance).toBe(18);
    expect(stage3.subjectVerbDistance).toBe(0);
    expect(stage3.nominalizations).toBe(0);
    expect(stage3.wordCount).toBeLessThan(stage0.wordCount);
  });
});
