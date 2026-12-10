// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  ARGUMENT_BLOCK_IDS,
  ARGUMENT_BLOCK_META,
  DEFAULT_STRUCTURE_ARCHITECT_PROPS,
  STRUCTURE_BLUEPRINTS,
  STRUCTURE_BLUEPRINT_IDS,
  STRUCTURE_PRESETS,
  STRUCTURE_PRESET_IDS,
  THESIS_BLOCK_ID,
  buildOrderedBlocks,
  evaluateStructureState,
  getBlueprintMeta,
  getStructurePreset,
  getThesisPosition,
  resolveInitialState,
  structureArchitectLabPropsSchema,
  structureArchitectLabWidget,
} from './structure-architect-lab';

describe('structure-architect-lab — contrato WidgetDefinition, rótulos PT-BR e propsSchema', () => {
  it('satisfaz WidgetDefinition com metadados e rótulos PT-BR congelados', () => {
    expect(isWidgetDefinition(structureArchitectLabWidget)).toBe(true);
    expect(structureArchitectLabWidget.id).toBe('structure-architect-lab');
    expect(structureArchitectLabWidget.bookSlug).toBe('escrita-argumentacao');
    expect(structureArchitectLabWidget.kind).toBe('interactive_lab');
    expect(structureArchitectLabWidget.defaultProps).toEqual({
      preset: 'memo-remoto',
      blueprint: 'caotico',
    });

    expect(STRUCTURE_PRESETS.map((p) => p.label)).toEqual([
      'Memo sobre Trabalho Remoto',
      'Ensaio sobre IA na Escola',
      'Proposta de Mobilidade Urbana',
    ]);

    expect(STRUCTURE_BLUEPRINTS.map((b) => b.label)).toEqual([
      'Ordem cronológica (rascunho)',
      'Pirâmide SCQA (conclusão primeiro)',
      'Arco ensaístico (tensão → virada)',
    ]);
  });

  it('aplica defaults do propsSchema e valida todas as 9 combinações preset × blueprint', () => {
    const emptyParsed = structureArchitectLabPropsSchema.safeParse({});
    expect(emptyParsed.success).toBe(true);
    if (emptyParsed.success) {
      expect(emptyParsed.data).toEqual(DEFAULT_STRUCTURE_ARCHITECT_PROPS);
    }

    const partialPreset = structureArchitectLabPropsSchema.safeParse({
      preset: 'ensaio-ia',
    });
    expect(partialPreset.success).toBe(true);
    if (partialPreset.success) {
      expect(partialPreset.data).toEqual({
        preset: 'ensaio-ia',
        blueprint: 'caotico',
      });
    }

    const partialBlueprint = structureArchitectLabPropsSchema.safeParse({
      blueprint: 'piramide-scqa',
    });
    expect(partialBlueprint.success).toBe(true);
    if (partialBlueprint.success) {
      expect(partialBlueprint.data).toEqual({
        preset: 'memo-remoto',
        blueprint: 'piramide-scqa',
      });
    }

    for (const preset of STRUCTURE_PRESET_IDS) {
      for (const blueprint of STRUCTURE_BLUEPRINT_IDS) {
        const parsed = structureArchitectLabPropsSchema.safeParse({
          preset,
          blueprint,
        });
        expect(parsed.success).toBe(true);
      }
    }
  });

  it('rejeita presets/blueprints inválidos, tipos errados e campos extras (.strict())', () => {
    expect(
      structureArchitectLabPropsSchema.safeParse({ preset: 'artigo-livre' })
        .success,
    ).toBe(false);
    expect(
      structureArchitectLabPropsSchema.safeParse({ blueprint: 'dedutivo' })
        .success,
    ).toBe(false);
    expect(
      structureArchitectLabPropsSchema.safeParse({ preset: 123 }).success,
    ).toBe(false);
    expect(
      structureArchitectLabPropsSchema.safeParse({
        preset: 'memo-remoto',
        blueprint: 'piramide-scqa',
        extraProp: true,
      }).success,
    ).toBe(false);
  });

  it('resolveInitialState aplica padrões e respeita sobrescritas', () => {
    expect(resolveInitialState({})).toEqual({
      preset: 'memo-remoto',
      blueprint: 'caotico',
    });
    expect(resolveInitialState({ preset: 'proposta-urbana' })).toEqual({
      preset: 'proposta-urbana',
      blueprint: 'caotico',
    });
    expect(
      resolveInitialState({ preset: 'ensaio-ia', blueprint: 'arco-ensaio' }),
    ).toEqual({
      preset: 'ensaio-ia',
      blueprint: 'arco-ensaio',
    });
  });
});

describe('structure-architect-lab — permutação bijetiva dos 6 blocos A–F', () => {
  it('cada blueprint define uma permutação bijetiva distinta de A..F sem duplicatas ou perdas', () => {
    const serializedOrders = new Set<string>();

    for (const blueprintId of STRUCTURE_BLUEPRINT_IDS) {
      const meta = getBlueprintMeta(blueprintId);
      expect(meta.order).toHaveLength(6);

      const uniqueIds = new Set(meta.order);
      expect(uniqueIds.size).toBe(6);
      expect([...meta.order].sort()).toEqual([...ARGUMENT_BLOCK_IDS]);

      serializedOrders.add(meta.order.join('-'));
    }

    // As 3 macroestruturas devem produzir 3 ordenações distintas
    expect(serializedOrders.size).toBe(3);

    // Posições esperadas da tese [C]
    expect(getThesisPosition('piramide-scqa')).toBe(1);
    expect(getThesisPosition('arco-ensaio')).toBe(5);
    expect(getThesisPosition('caotico')).toBe(6);
  });

  it.each(STRUCTURE_PRESET_IDS)(
    'preset "%s": reordenar blocos preserva integralmente os mesmos 6 textos A–F',
    (presetId) => {
      const presetDef = getStructurePreset(presetId);

      // Todos os 6 blocos têm metadados e conteúdo não vazio
      for (const blockId of ARGUMENT_BLOCK_IDS) {
        expect(ARGUMENT_BLOCK_META[blockId].roleLabel.length).toBeGreaterThan(5);
        expect(presetDef.blocks[blockId].headline.length).toBeGreaterThan(10);
        expect(presetDef.blocks[blockId].excerpt.length).toBeGreaterThan(40);
      }

      for (const blueprintId of STRUCTURE_BLUEPRINT_IDS) {
        const ordered = buildOrderedBlocks(presetId, blueprintId);
        expect(ordered).toHaveLength(6);
        expect(ordered.map((b) => b.position)).toEqual([1, 2, 3, 4, 5, 6]);
        expect([...ordered.map((b) => b.id)].sort()).toEqual([
          ...ARGUMENT_BLOCK_IDS,
        ]);

        // Apenas o bloco C é marcado como tese
        const thesisBlocks = ordered.filter((b) => b.isThesis);
        expect(thesisBlocks).toHaveLength(1);
        expect(thesisBlocks[0].id).toBe(THESIS_BLOCK_ID);
        expect(thesisBlocks[0].position).toBe(getThesisPosition(blueprintId));

        // Cada bloco reordenado mantém exatamente o texto original do preset
        for (const item of ordered) {
          expect(item.content).toEqual(presetDef.blocks[item.id]);
          expect(item.slotTag.length).toBeGreaterThan(3);
          expect(item.positionEffect.length).toBeGreaterThan(25);
        }
      }
    },
  );
});

describe('structure-architect-lab — curvas de clareza e aderência ao gênero (3 presets × 3 blueprints)', () => {
  it.each(STRUCTURE_PRESET_IDS)(
    'preset "%s": curvas de clareza são monotônicas em [0, 100] e SCQA lidera no 1.º minuto',
    (presetId) => {
      const caotico = evaluateStructureState({
        preset: presetId,
        blueprint: 'caotico',
      });
      const scqa = evaluateStructureState({
        preset: presetId,
        blueprint: 'piramide-scqa',
      });
      const arco = evaluateStructureState({
        preset: presetId,
        blueprint: 'arco-ensaio',
      });

      for (const evalItem of [caotico, scqa, arco]) {
        const { executiveCurve, reflectiveCurve } = evalItem.assessment;
        expect(executiveCurve).toHaveLength(6);
        expect(reflectiveCurve).toHaveLength(6);

        for (let i = 0; i < 6; i += 1) {
          expect(executiveCurve[i]).toBeGreaterThanOrEqual(0);
          expect(executiveCurve[i]).toBeLessThanOrEqual(100);
          expect(reflectiveCurve[i]).toBeGreaterThanOrEqual(0);
          expect(reflectiveCurve[i]).toBeLessThanOrEqual(100);
          if (i > 0) {
            expect(executiveCurve[i]).toBeGreaterThanOrEqual(
              executiveCurve[i - 1],
            );
            expect(reflectiveCurve[i]).toBeGreaterThanOrEqual(
              reflectiveCurve[i - 1],
            );
          }
        }

        expect(evalItem.assessment.whyItWorksOrFails.length).toBeGreaterThan(40);
        expect(evalItem.assessment.executiveImpact.length).toBeGreaterThan(30);
        expect(evalItem.assessment.reflectiveImpact.length).toBeGreaterThan(30);
        expect(evalItem.assessment.editorialVerdict.length).toBeGreaterThan(30);
      }

      // No 1.º minuto (§1 e §2), SCQA supera Arco, que supera Caótico para o leitor executivo
      expect(scqa.assessment.executiveCurve[0]).toBeGreaterThan(
        arco.assessment.executiveCurve[0],
      );
      expect(arco.assessment.executiveCurve[0]).toBeGreaterThan(
        caotico.assessment.executiveCurve[0],
      );

      expect(scqa.firstMinuteExecutiveClarity).toBeGreaterThan(
        arco.firstMinuteExecutiveClarity,
      );
      expect(arco.firstMinuteExecutiveClarity).toBeGreaterThan(
        caotico.firstMinuteExecutiveClarity,
      );

      // Deltas contra baseline caótico
      expect(caotico.firstMinuteDeltaVsCaotico).toBe(0);
      expect(scqa.firstMinuteDeltaVsCaotico).toBeGreaterThan(
        arco.firstMinuteDeltaVsCaotico,
      );
      expect(arco.firstMinuteDeltaVsCaotico).toBeGreaterThan(0);
    },
  );

  it('reflete os incentivos de gênero: memo favorece SCQA, ensaio brilha no Arco e proposta urbana explicita trade-off', () => {
    const memoScqa = evaluateStructureState({
      preset: 'memo-remoto',
      blueprint: 'piramide-scqa',
    });
    const memoArco = evaluateStructureState({
      preset: 'memo-remoto',
      blueprint: 'arco-ensaio',
    });
    const memoCaotico = evaluateStructureState({
      preset: 'memo-remoto',
      blueprint: 'caotico',
    });
    expect(memoScqa.assessment.genreFitScore).toBeGreaterThan(
      memoArco.assessment.genreFitScore,
    );
    expect(memoArco.assessment.genreFitScore).toBeGreaterThan(
      memoCaotico.assessment.genreFitScore,
    );

    const ensaioScqa = evaluateStructureState({
      preset: 'ensaio-ia',
      blueprint: 'piramide-scqa',
    });
    const ensaioArco = evaluateStructureState({
      preset: 'ensaio-ia',
      blueprint: 'arco-ensaio',
    });
    const ensaioCaotico = evaluateStructureState({
      preset: 'ensaio-ia',
      blueprint: 'caotico',
    });
    expect(ensaioArco.assessment.genreFitScore).toBeGreaterThan(
      ensaioScqa.assessment.genreFitScore,
    );
    expect(ensaioScqa.assessment.genreFitScore).toBeGreaterThan(
      ensaioCaotico.assessment.genreFitScore,
    );
    expect(ensaioArco.finalReflectiveClarity).toBeGreaterThan(
      ensaioScqa.finalReflectiveClarity,
    );

    const urbanaScqa = evaluateStructureState({
      preset: 'proposta-urbana',
      blueprint: 'piramide-scqa',
    });
    const urbanaArco = evaluateStructureState({
      preset: 'proposta-urbana',
      blueprint: 'arco-ensaio',
    });
    const urbanaCaotico = evaluateStructureState({
      preset: 'proposta-urbana',
      blueprint: 'caotico',
    });
    expect(urbanaScqa.assessment.genreFitScore).toBeGreaterThan(
      urbanaCaotico.assessment.genreFitScore + 40,
    );
    expect(urbanaArco.assessment.genreFitScore).toBeGreaterThan(
      urbanaCaotico.assessment.genreFitScore + 40,
    );
    // Trade-off genuíno: SCQA domina no 1.º minuto executivo; Arco domina na clareza reflexiva final
    expect(urbanaScqa.firstMinuteExecutiveClarity).toBeGreaterThan(
      urbanaArco.firstMinuteExecutiveClarity + 30,
    );
    expect(urbanaArco.finalReflectiveClarity).toBeGreaterThan(
      urbanaScqa.finalReflectiveClarity,
    );
  });

  it('explicita que piramide-scqa ilustra a variante Resposta-primeiro de Minto complementar a S → C → Q → A', () => {
    const scqaMeta = getBlueprintMeta('piramide-scqa');
    expect(scqaMeta.order).toEqual(['C', 'A', 'B', 'D', 'E', 'F']);
    expect(scqaMeta.tagline).toContain('Resposta-primeiro');
    expect(scqaMeta.tagline).toContain('S → C → Q → A');
  });
});
