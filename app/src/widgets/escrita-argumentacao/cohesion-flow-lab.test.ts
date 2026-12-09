// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  COHESION_MODES,
  COHESION_PRESETS,
  COHESION_PRESET_IDS,
  DEFAULT_COHESION_FLOW_PROPS,
  analyzeCohesionState,
  cohesionFlowLabPropsSchema,
  cohesionFlowLabWidget,
  countWords,
  getCohesionPreset,
  resolveInitialState,
} from './cohesion-flow-lab';

describe('cohesion-flow-lab widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com metadados exatos, 3 presets e 3 modos em PT-BR', () => {
    expect(isWidgetDefinition(cohesionFlowLabWidget)).toBe(true);
    expect(cohesionFlowLabWidget.id).toBe('cohesion-flow-lab');
    expect(cohesionFlowLabWidget.bookSlug).toBe('escrita-argumentacao');
    expect(cohesionFlowLabWidget.kind).toBe('interactive_lab');

    expect(COHESION_PRESETS.map((p) => p.label)).toEqual([
      'Política de Trabalho Remoto',
      'IA em Sala de Aula',
      'Corredor de Transporte Urbano',
    ]);

    expect(COHESION_MODES.map((m) => m.label)).toEqual([
      'Parágrafo travado',
      'Cadeia conhecido → novo',
      'Ênfase no final',
    ]);
  });

  it('valida defaultProps, objeto vazio e combinações válidas', () => {
    expect(cohesionFlowLabPropsSchema.safeParse(DEFAULT_COHESION_FLOW_PROPS).success).toBe(true);
    expect(cohesionFlowLabPropsSchema.safeParse({}).success).toBe(true);

    for (const preset of COHESION_PRESET_IDS) {
      expect(
        cohesionFlowLabPropsSchema.safeParse({ preset, mode: 'travado' }).success,
      ).toBe(true);
      expect(
        cohesionFlowLabPropsSchema.safeParse({ preset, mode: 'conhecido-novo' }).success,
      ).toBe(true);
      expect(
        cohesionFlowLabPropsSchema.safeParse({ preset, mode: 'enfase-final' }).success,
      ).toBe(true);
    }
  });

  it('rejeita presets/modos inválidos e propriedades extras (.strict())', () => {
    expect(cohesionFlowLabPropsSchema.safeParse({ preset: 'outro' }).success).toBe(false);
    expect(cohesionFlowLabPropsSchema.safeParse({ mode: 'ativo' }).success).toBe(false);
    expect(cohesionFlowLabPropsSchema.safeParse({ preset: 123 }).success).toBe(false);
    expect(
      cohesionFlowLabPropsSchema.safeParse({
        preset: 'trabalho-remoto',
        mode: 'travado',
        extraProp: true,
      }).success,
    ).toBe(false);
  });

  it('resolveInitialState aplica defaults e respeita sobrescritas explícitas', () => {
    expect(resolveInitialState({})).toEqual({
      preset: 'trabalho-remoto',
      mode: 'travado',
    });

    expect(resolveInitialState({ preset: 'ia-sala-aula' })).toEqual({
      preset: 'ia-sala-aula',
      mode: 'travado',
    });

    expect(
      resolveInitialState({ preset: 'transporte-urbano', mode: 'enfase-final' }),
    ).toEqual({
      preset: 'transporte-urbano',
      mode: 'enfase-final',
    });
  });

  it('getCohesionPreset retorna a definição correta para cada debate do Dossiê', () => {
    for (const presetId of COHESION_PRESET_IDS) {
      const def = getCohesionPreset(presetId);
      expect(def.id).toBe(presetId);
      expect(def.variants.travado.sentences).toHaveLength(4);
      expect(def.variants['conhecido-novo'].sentences).toHaveLength(4);
      expect(def.variants['enfase-final'].sentences).toHaveLength(4);
    }
  });
});

describe('invariantes analíticos — cadeia conhecido → novo, voz passiva e ênfase final', () => {
  it('countWords contabiliza corretamente palavras acentuadas e ignora pontuação isolada', () => {
    expect(countWords('Cadeia conhecido → novo, ritmo e ênfase.')).toBe(6);
    expect(countWords('   ')).toBe(0);
  });

  it('em TODOS os 3 presets: travado quebra >= 2 elos, conhecido-novo zera quebras com passiva legítima, e enfase-final enxuga palavras e crava 4/4 finais fortes', () => {
    for (const preset of COHESION_PRESET_IDS) {
      const travado = analyzeCohesionState({ preset, mode: 'travado' });
      const conhecidoNovo = analyzeCohesionState({ preset, mode: 'conhecido-novo' });
      const enfaseFinal = analyzeCohesionState({ preset, mode: 'enfase-final' });

      // Modo travado: >= 2 rupturas de tópico
      expect(travado.brokenLinks).toBeGreaterThanOrEqual(2);
      expect(travado.continuousLinks + travado.brokenLinks).toBe(3);
      expect(travado.strongEndings).toBeLessThan(4);
      expect(travado.wordDelta).toBe(0);
      expect(travado.regime.tone).toBe('warn');

      // Modo conhecido-novo: 0 rupturas (3/3 elos contínuos) + passiva legítima em F₂
      expect(conhecidoNovo.brokenLinks).toBe(0);
      expect(conhecidoNovo.continuousLinks).toBe(3);
      expect(conhecidoNovo.passiveLegitCount).toBeGreaterThanOrEqual(1);
      expect(conhecidoNovo.sentences[1].passiveVoiceLegit).toBe(true);
      expect(conhecidoNovo.regime.tone).toBe('info');

      // Modo enfase-final: 0 rupturas, 4/4 finais fortes e menos palavras que travado
      expect(enfaseFinal.brokenLinks).toBe(0);
      expect(enfaseFinal.continuousLinks).toBe(3);
      expect(enfaseFinal.strongEndings).toBe(4);
      expect(enfaseFinal.wordCount).toBeLessThan(travado.wordCount);
      expect(enfaseFinal.wordCount).toBeLessThan(conhecidoNovo.wordCount);
      expect(enfaseFinal.wordDelta).toBeLessThan(0);
      expect(enfaseFinal.reductionPct).toBeGreaterThan(0);
      expect(enfaseFinal.regime.tone).toBe('ok');
    }
  });
});
