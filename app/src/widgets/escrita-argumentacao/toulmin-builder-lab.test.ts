// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_TOULMIN_BUILDER_PROPS,
  TOULMIN_COMPONENT_IDS,
  TOULMIN_COMPONENT_META,
  TOULMIN_PRESETS,
  TOULMIN_PRESET_IDS,
  TOULMIN_STRESS_TESTS,
  TOULMIN_STRESS_TEST_IDS,
  computeComponentStatuses,
  evaluateToulminState,
  getStressTestMeta,
  getToulminPreset,
  resolveInitialState,
  toulminBuilderLabPropsSchema,
  toulminBuilderLabWidget,
} from './toulmin-builder-lab';

describe('toulmin-builder-lab — contrato WidgetDefinition, rótulos PT-BR e propsSchema', () => {
  it('satisfaz WidgetDefinition com metadados congelados e rótulos exatos em PT-BR', () => {
    expect(isWidgetDefinition(toulminBuilderLabWidget)).toBe(true);
    expect(toulminBuilderLabWidget.id).toBe('toulmin-builder-lab');
    expect(toulminBuilderLabWidget.bookSlug).toBe('escrita-argumentacao');
    expect(toulminBuilderLabWidget.kind).toBe('interactive_lab');
    expect(toulminBuilderLabWidget.defaultProps).toEqual({
      preset: 'trabalho-remoto',
      stressTest: 'none',
    });

    expect(TOULMIN_PRESETS.map((p) => p.id)).toEqual([
      'trabalho-remoto',
      'ia-ensino',
      'faixa-onibus',
      'salario-minimo',
    ]);

    expect(TOULMIN_PRESETS.map((p) => p.label)).toEqual([
      'Trabalho Remoto Híbrido',
      'IA em Sala de Aula',
      'Corredor de Ônibus',
      'Reajuste do Piso Salarial',
    ]);

    expect(TOULMIN_STRESS_TESTS.map((s) => s.id)).toEqual([
      'none',
      'atacar-garantia',
      'enfraquecer-dado',
      'ativar-excecao',
    ]);

    expect(TOULMIN_STRESS_TESTS.map((s) => s.label)).toEqual([
      'Argumento íntegro',
      'Atacar a garantia',
      'Enfraquecer a evidência',
      'Ativar exceção (refutação)',
    ]);
  });

  it('aplica defaults em objeto vazio e valida todas as 16 combinações de preset × stressTest', () => {
    const parsedEmpty = toulminBuilderLabPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(DEFAULT_TOULMIN_BUILDER_PROPS);
    }

    const parsedPartialPreset = toulminBuilderLabPropsSchema.safeParse({
      preset: 'ia-ensino',
    });
    expect(parsedPartialPreset.success).toBe(true);
    if (parsedPartialPreset.success) {
      expect(parsedPartialPreset.data).toEqual({
        preset: 'ia-ensino',
        stressTest: 'none',
      });
    }

    const parsedPartialStress = toulminBuilderLabPropsSchema.safeParse({
      stressTest: 'ativar-excecao',
    });
    expect(parsedPartialStress.success).toBe(true);
    if (parsedPartialStress.success) {
      expect(parsedPartialStress.data).toEqual({
        preset: 'trabalho-remoto',
        stressTest: 'ativar-excecao',
      });
    }

    for (const preset of TOULMIN_PRESET_IDS) {
      for (const stressTest of TOULMIN_STRESS_TEST_IDS) {
        const res = toulminBuilderLabPropsSchema.safeParse({ preset, stressTest });
        expect(res.success).toBe(true);
      }
    }
  });

  it('rejeita presets/testes inválidos, tipos errados e propriedades extras (.strict())', () => {
    expect(
      toulminBuilderLabPropsSchema.safeParse({ preset: 'debate-inexistente' }).success,
    ).toBe(false);
    expect(
      toulminBuilderLabPropsSchema.safeParse({ stressTest: 'atacar-tese' }).success,
    ).toBe(false);
    expect(
      toulminBuilderLabPropsSchema.safeParse({ preset: 42 }).success,
    ).toBe(false);
    expect(
      toulminBuilderLabPropsSchema.safeParse({
        preset: 'trabalho-remoto',
        stressTest: 'none',
        extraProp: true,
      }).success,
    ).toBe(false);
  });

  it('resolveInitialState aplica padrões e preserva sobrescritas explícitas', () => {
    expect(resolveInitialState({})).toEqual({
      preset: 'trabalho-remoto',
      stressTest: 'none',
    });
    expect(resolveInitialState({ preset: 'faixa-onibus' })).toEqual({
      preset: 'faixa-onibus',
      stressTest: 'none',
    });
    expect(
      resolveInitialState({ preset: 'salario-minimo', stressTest: 'atacar-garantia' }),
    ).toEqual({
      preset: 'salario-minimo',
      stressTest: 'atacar-garantia',
    });
  });
});

describe('toulmin-builder-lab — integridade estrutural dos 6 componentes e 4 × 4 cenários', () => {
  it('define todos os 6 componentes de Toulmin com metadados e conteúdo conciso para SVG nos 4 presets', () => {
    expect(TOULMIN_COMPONENT_IDS).toHaveLength(6);
    for (const compId of TOULMIN_COMPONENT_IDS) {
      const meta = TOULMIN_COMPONENT_META[compId];
      expect(meta.label.length).toBeGreaterThan(3);
      expect(meta.question.endsWith('?')).toBe(true);
      expect(meta.roleSummary.length).toBeGreaterThan(20);
    }

    for (const presetId of TOULMIN_PRESET_IDS) {
      const preset = getToulminPreset(presetId);
      expect(preset.id).toBe(presetId);
      expect(preset.integratedProse.length).toBeGreaterThan(80);

      for (const compId of TOULMIN_COMPONENT_IDS) {
        const comp = preset.components[compId];
        expect(comp.fullText.trim().length).toBeGreaterThan(20);
        expect(comp.svgLines).toHaveLength(2);
        // Garante que as linhas curtas cabem dentro das caixas do SVG sem estourar
        const maxChars = compId === 'qualifier' ? 24 : compId === 'warrant' || compId === 'backing' ? 38 : 30;
        expect(comp.svgLines[0].length).toBeGreaterThan(4);
        expect(comp.svgLines[1].length).toBeGreaterThan(4);
        expect(comp.svgLines[0].length).toBeLessThanOrEqual(maxChars);
        expect(comp.svgLines[1].length).toBeLessThanOrEqual(maxChars);
      }
    }
  });

  it('mapeia com precisão qual elo cede, quais sofrem tensão e quais ficam íntegros em cada teste de estresse', () => {
    // Argumento íntegro
    expect(computeComponentStatuses('none')).toEqual({
      data: 'intact',
      qualifier: 'intact',
      claim: 'intact',
      warrant: 'intact',
      backing: 'intact',
      rebuttal: 'intact',
    });

    // Atacar a garantia: dados intactos, garantia cede, sustento e tese sob tensão
    expect(computeComponentStatuses('atacar-garantia')).toEqual({
      data: 'intact',
      qualifier: 'intact',
      claim: 'strained',
      warrant: 'broken',
      backing: 'strained',
      rebuttal: 'intact',
    });

    // Enfraquecer a evidência: garantia/sustento intactos, evidência cede, qualificador e tese sob tensão
    expect(computeComponentStatuses('enfraquecer-dado')).toEqual({
      data: 'broken',
      qualifier: 'strained',
      claim: 'strained',
      warrant: 'intact',
      backing: 'intact',
      rebuttal: 'intact',
    });

    // Ativar exceção: evidência/garantia/sustento intactos, exceção ativada, qualificador e tese sob tensão
    expect(computeComponentStatuses('ativar-excecao')).toEqual({
      data: 'intact',
      qualifier: 'strained',
      claim: 'strained',
      warrant: 'intact',
      backing: 'intact',
      rebuttal: 'triggered',
    });
  });

  it.each(TOULMIN_PRESET_IDS)(
    'preset "%s": avalia corretamente os 4 estados de estresse com objeções, diagnósticos e reparos únicos',
    (presetId) => {
      const intact = evaluateToulminState({ preset: presetId, stressTest: 'none' });
      expect(intact.intactCount).toBe(6);
      expect(intact.primaryTarget).toBeNull();
      expect(intact.affectedComponents).toHaveLength(0);
      expect(intact.activeScenario).toBeNull();
      expect(intact.regime.tone).toBe('ok');
      expect(intact.kpis.tensionLink.value).toBe('Nenhum');

      const warrantAttack = evaluateToulminState({
        preset: presetId,
        stressTest: 'atacar-garantia',
      });
      const dataWeak = evaluateToulminState({
        preset: presetId,
        stressTest: 'enfraquecer-dado',
      });
      const rebuttalActive = evaluateToulminState({
        preset: presetId,
        stressTest: 'ativar-excecao',
      });

      expect(warrantAttack.primaryTarget).toBe('warrant');
      expect(warrantAttack.regime.tone).toBe('danger');
      expect(warrantAttack.componentStatuses.data).toBe('intact');
      expect(warrantAttack.componentStatuses.warrant).toBe('broken');

      expect(dataWeak.primaryTarget).toBe('data');
      expect(dataWeak.regime.tone).toBe('warn');
      expect(dataWeak.componentStatuses.warrant).toBe('intact');
      expect(dataWeak.componentStatuses.data).toBe('broken');

      expect(rebuttalActive.primaryTarget).toBe('rebuttal');
      expect(rebuttalActive.regime.tone).toBe('info');
      expect(rebuttalActive.componentStatuses.data).toBe('intact');
      expect(rebuttalActive.componentStatuses.warrant).toBe('intact');
      expect(rebuttalActive.componentStatuses.rebuttal).toBe('triggered');

      const stressedEvaluations = [warrantAttack, dataWeak, rebuttalActive];
      const objections = new Set<string>();
      const repairs = new Set<string>();

      for (const ev of stressedEvaluations) {
        expect(ev.intactCount).toBe(3);
        expect(ev.affectedComponents).toHaveLength(3);
        expect(ev.intactComponents.length + ev.affectedComponents.length).toBe(6);
        expect(ev.activeScenario).not.toBeNull();

        if (ev.activeScenario) {
          expect(ev.activeScenario.objectionTitle.length).toBeGreaterThan(10);
          expect(ev.activeScenario.skepticObjection.length).toBeGreaterThan(40);
          expect(ev.activeScenario.diagnosis.length).toBeGreaterThan(40);
          expect(ev.activeScenario.repairStrategy.length).toBeGreaterThan(15);
          expect(ev.activeScenario.repairSteps).toHaveLength(3);
          for (const step of ev.activeScenario.repairSteps) {
            expect(step.trim().length).toBeGreaterThan(20);
          }
          expect(ev.activeScenario.repairedFormulation.length).toBeGreaterThan(40);

          objections.add(ev.activeScenario.skepticObjection);
          repairs.add(ev.activeScenario.repairedFormulation);
        }
      }

      // Nenhuma objeção ou reparo duplicado entre testes de estresse do mesmo preset
      expect(objections.size).toBe(3);
      expect(repairs.size).toBe(3);
    },
  );

  it('getStressTestMeta retorna o alvo primário esperado para cada modo', () => {
    expect(getStressTestMeta('none').primaryTarget).toBeNull();
    expect(getStressTestMeta('atacar-garantia').primaryTarget).toBe('warrant');
    expect(getStressTestMeta('enfraquecer-dado').primaryTarget).toBe('data');
    expect(getStressTestMeta('ativar-excecao').primaryTarget).toBe('rebuttal');
  });
});
