// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_FALLACY_STEELMAN_PROPS,
  FALLACY_PRESETS,
  FALLACY_PRESET_IDS,
  RESPONSE_MODES,
  RESPONSE_MODE_IDS,
  analyzeFallacyState,
  fallacySteelmanLabPropsSchema,
  fallacySteelmanLabWidget,
  getFallacyPreset,
  getResponseModeMeta,
  getStrawmanRiskLevel,
  joinStatementSegments,
  resolveInitialState,
} from './fallacy-steelman-lab';

describe('fallacy-steelman-lab — contrato WidgetDefinition, rótulos e propsSchema', () => {
  it('satisfaz WidgetDefinition com metadados e rótulos PT-BR congelados', () => {
    expect(isWidgetDefinition(fallacySteelmanLabWidget)).toBe(true);
    expect(fallacySteelmanLabWidget.id).toBe('fallacy-steelman-lab');
    expect(fallacySteelmanLabWidget.bookSlug).toBe('escrita-argumentacao');
    expect(fallacySteelmanLabWidget.kind).toBe('interactive_lab');
    expect(fallacySteelmanLabWidget.defaultProps).toEqual({
      preset: 'motte-bailey',
      responseMode: 'fraca',
    });

    expect(FALLACY_PRESETS.map((p) => p.label)).toEqual([
      'Motte-and-Bailey (IA na Escola)',
      'Falso Dilema (Trabalho Remoto)',
      'Espantalho (Mobilidade Urbana)',
      'Correlação vs. Causa',
    ]);

    expect(RESPONSE_MODES.map((m) => m.label)).toEqual([
      'Rótulo rápido (em latim)',
      'Desmontagem lógica',
      'Reconstrução steelman + refutação',
    ]);
  });

  it('aplica defaults do propsSchema e valida todas as 12 combinações preset × responseMode', () => {
    const emptyParsed = fallacySteelmanLabPropsSchema.safeParse({});
    expect(emptyParsed.success).toBe(true);
    if (emptyParsed.success) {
      expect(emptyParsed.data).toEqual(DEFAULT_FALLACY_STEELMAN_PROPS);
    }

    const partialPreset = fallacySteelmanLabPropsSchema.safeParse({
      preset: 'espantalho',
    });
    expect(partialPreset.success).toBe(true);
    if (partialPreset.success) {
      expect(partialPreset.data).toEqual({
        preset: 'espantalho',
        responseMode: 'fraca',
      });
    }

    const partialMode = fallacySteelmanLabPropsSchema.safeParse({
      responseMode: 'steelman',
    });
    expect(partialMode.success).toBe(true);
    if (partialMode.success) {
      expect(partialMode.data).toEqual({
        preset: 'motte-bailey',
        responseMode: 'steelman',
      });
    }

    for (const preset of FALLACY_PRESET_IDS) {
      for (const responseMode of RESPONSE_MODE_IDS) {
        const parsed = fallacySteelmanLabPropsSchema.safeParse({
          preset,
          responseMode,
        });
        expect(parsed.success).toBe(true);
      }
    }
  });

  it('rejeita presets/modos inválidos, tipos errados e campos extras (.strict())', () => {
    expect(
      fallacySteelmanLabPropsSchema.safeParse({ preset: 'ad-hominem' }).success,
    ).toBe(false);
    expect(
      fallacySteelmanLabPropsSchema.safeParse({ responseMode: 'forte' }).success,
    ).toBe(false);
    expect(
      fallacySteelmanLabPropsSchema.safeParse({ preset: 42 }).success,
    ).toBe(false);
    expect(
      fallacySteelmanLabPropsSchema.safeParse({
        preset: 'motte-bailey',
        responseMode: 'fraca',
        extraField: true,
      }).success,
    ).toBe(false);
  });

  it('resolveInitialState aplica padrões e respeita sobrescritas', () => {
    expect(resolveInitialState({})).toEqual({
      preset: 'motte-bailey',
      responseMode: 'fraca',
    });
    expect(resolveInitialState({ preset: 'falso-dilema' })).toEqual({
      preset: 'falso-dilema',
      responseMode: 'fraca',
    });
    expect(
      resolveInitialState({ preset: 'correlacao-causal', responseMode: 'steelman' }),
    ).toEqual({
      preset: 'correlacao-causal',
      responseMode: 'steelman',
    });
  });
});

describe('fallacy-steelman-lab — integridade dos 4 presets × 3 modos e invariantes dialógicos', () => {
  it.each(FALLACY_PRESET_IDS)(
    'preset "%s": integridade estrutural, pontuação em [0, 100] e monotonicidade fraca → técnica → steelman',
    (presetId) => {
      const preset = getFallacyPreset(presetId);
      expect(preset.id).toBe(presetId);
      expect(preset.mechanismName.length).toBeGreaterThan(5);
      expect(preset.mechanismSummary.length).toBeGreaterThan(30);
      expect(preset.burdenShift.length).toBeGreaterThan(30);
      expect(preset.charitableCore.length).toBeGreaterThan(25);

      const originalText = joinStatementSegments(preset.statementSegments);
      expect(originalText.length).toBeGreaterThan(40);
      expect(originalText).not.toMatch(/\s{2,}/);
      expect(
        preset.statementSegments.some((s) => s.role === 'distortion'),
      ).toBe(true);
      expect(
        preset.statementSegments.some((s) => s.role === 'retreat'),
      ).toBe(true);

      const fraca = analyzeFallacyState({ preset: presetId, responseMode: 'fraca' });
      const tecnica = analyzeFallacyState({ preset: presetId, responseMode: 'tecnica' });
      const steelman = analyzeFallacyState({
        preset: presetId,
        responseMode: 'steelman',
      });

      // Todos os 3 modos devem estar presentes em allModes com conteúdo completo
      expect(fraca.allModes).toHaveLength(3);
      for (const item of [fraca, tecnica, steelman]) {
        const r = item.response;
        expect(r.replyText.length).toBeGreaterThan(40);
        expect(r.skepticEffect.length).toBeGreaterThan(40);
        expect(r.burdenQuestion.length).toBeGreaterThan(25);
        expect(r.dialogicStrength).toBeGreaterThanOrEqual(0);
        expect(r.dialogicStrength).toBeLessThanOrEqual(100);
        expect(r.skepticPersuasion).toBeGreaterThanOrEqual(0);
        expect(r.skepticPersuasion).toBeLessThanOrEqual(100);
        expect(r.strawmanRisk).toBeGreaterThanOrEqual(0);
        expect(r.strawmanRisk).toBeLessThanOrEqual(100);
      }

      // Apenas o modo steelman possui etapa explícita de reconstrução caridosa
      expect(fraca.response.steelmanStep).toBeUndefined();
      expect(tecnica.response.steelmanStep).toBeUndefined();
      expect(steelman.response.steelmanStep).toBeDefined();
      expect((steelman.response.steelmanStep ?? '').length).toBeGreaterThan(40);

      // Monotonicidade estrita: força dialógica e persuasão cética sobem
      expect(fraca.response.dialogicStrength).toBeLessThan(
        tecnica.response.dialogicStrength,
      );
      expect(tecnica.response.dialogicStrength).toBeLessThan(
        steelman.response.dialogicStrength,
      );

      expect(fraca.response.skepticPersuasion).toBeLessThan(
        tecnica.response.skepticPersuasion,
      );
      expect(tecnica.response.skepticPersuasion).toBeLessThan(
        steelman.response.skepticPersuasion,
      );

      // Monotonicidade estrita inversa: risco de espantalho cai
      expect(fraca.response.strawmanRisk).toBeGreaterThan(
        tecnica.response.strawmanRisk,
      );
      expect(tecnica.response.strawmanRisk).toBeGreaterThan(
        steelman.response.strawmanRisk,
      );

      // Deltas contra baseline (fraca)
      expect(fraca.dialogicGainVsFraca).toBe(0);
      expect(fraca.persuasionGainVsFraca).toBe(0);
      expect(fraca.strawmanReductionVsFraca).toBe(0);

      expect(tecnica.dialogicGainVsFraca).toBeGreaterThan(0);
      expect(steelman.dialogicGainVsFraca).toBeGreaterThan(
        tecnica.dialogicGainVsFraca,
      );
      expect(steelman.persuasionGainVsFraca).toBeGreaterThan(
        tecnica.persuasionGainVsFraca,
      );
      expect(steelman.strawmanReductionVsFraca).toBeGreaterThan(
        tecnica.strawmanReductionVsFraca,
      );

      // Tons semânticos consistentes por modo
      expect(getResponseModeMeta('fraca').tone).toBe('warn');
      expect(getResponseModeMeta('tecnica').tone).toBe('info');
      expect(getResponseModeMeta('steelman').tone).toBe('ok');
    },
  );

  it('getStrawmanRiskLevel classifica corretamente os limiares de risco', () => {
    expect(getStrawmanRiskLevel(76)).toBe('risco elevado');
    expect(getStrawmanRiskLevel(60)).toBe('risco elevado');
    expect(getStrawmanRiskLevel(32)).toBe('risco moderado');
    expect(getStrawmanRiskLevel(20)).toBe('risco moderado');
    expect(getStrawmanRiskLevel(8)).toBe('risco mínimo');
  });

  it('não confunde a lei válida do terceiro excluído (tertium non datur) com a falácia do falso dilema', () => {
    for (const preset of FALLACY_PRESETS) {
      for (const modeId of RESPONSE_MODE_IDS) {
        const variant = preset.responses[modeId];
        const combined = `${variant.replyText} ${variant.regimeText} ${variant.skepticEffect}`.toLowerCase();
        expect(combined).not.toContain('tertium non datur');
      }
    }

    const falsoDilemaFraca = analyzeFallacyState({
      preset: 'falso-dilema',
      responseMode: 'fraca',
    }).response;
    expect(falsoDilemaFraca.replyText).toContain('falsum dilemma');
    expect(falsoDilemaFraca.regimeText).toContain('falsum dilemma');
  });
});
