import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  GEOECONOMIC_CHOKEPOINT_DEFAULT_PROPS,
  GEOECONOMIC_CHOKEPOINT_PRESETS,
  geoeconomicChokepointLabWidget,
  geoeconomicChokepointPropsSchema,
  simulateGeoeconomicChokepoint,
} from './geoeconomic-chokepoint-lab';

describe('geoeconomic-chokepoint-lab widget definition & schema', () => {
  it('exporta uma WidgetDefinition válida com metadados congelados do SPEC.md', () => {
    expect(isWidgetDefinition(geoeconomicChokepointLabWidget)).toBe(true);
    expect(geoeconomicChokepointLabWidget.id).toBe('geoeconomic-chokepoint-lab');
    expect(geoeconomicChokepointLabWidget.bookSlug).toBe('china-moderna');
    expect(geoeconomicChokepointLabWidget.kind).toBe('interactive_lab');
  });

  it('valida defaultProps e aplica defaults corretos para objeto vazio', () => {
    const parsedDefault = geoeconomicChokepointPropsSchema.safeParse(
      GEOECONOMIC_CHOKEPOINT_DEFAULT_PROPS,
    );
    expect(parsedDefault.success).toBe(true);
    if (parsedDefault.success) {
      expect(parsedDefault.data).toEqual({
        lithographyRestriction: 75,
        edaRestriction: 60,
        rareEarthRestriction: 30,
        domesticSubsidy: 65,
      });
    }

    const parsedEmpty = geoeconomicChokepointPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(GEOECONOMIC_CHOKEPOINT_DEFAULT_PROPS);
    }
  });

  it('aceita extremos válidos (0 e 100) e os 3 presets geoeconômicos', () => {
    expect(
      geoeconomicChokepointPropsSchema.safeParse({
        lithographyRestriction: 0,
        edaRestriction: 0,
        rareEarthRestriction: 0,
        domesticSubsidy: 0,
      }).success,
    ).toBe(true);

    expect(
      geoeconomicChokepointPropsSchema.safeParse({
        lithographyRestriction: 100,
        edaRestriction: 100,
        rareEarthRestriction: 100,
        domesticSubsidy: 100,
      }).success,
    ).toBe(true);

    expect(GEOECONOMIC_CHOKEPOINT_PRESETS).toHaveLength(3);
    for (const preset of GEOECONOMIC_CHOKEPOINT_PRESETS) {
      expect(geoeconomicChokepointPropsSchema.safeParse(preset.params).success).toBe(true);
    }
  });

  it('rejeita valores fora de [0, 100], tipos inválidos e propriedades extras (.strict())', () => {
    expect(
      geoeconomicChokepointPropsSchema.safeParse({ lithographyRestriction: -1 }).success,
    ).toBe(false);
    expect(
      geoeconomicChokepointPropsSchema.safeParse({ lithographyRestriction: 101 }).success,
    ).toBe(false);
    expect(geoeconomicChokepointPropsSchema.safeParse({ edaRestriction: -0.5 }).success).toBe(
      false,
    );
    expect(geoeconomicChokepointPropsSchema.safeParse({ edaRestriction: 100.1 }).success).toBe(
      false,
    );
    expect(
      geoeconomicChokepointPropsSchema.safeParse({ rareEarthRestriction: 120 }).success,
    ).toBe(false);
    expect(geoeconomicChokepointPropsSchema.safeParse({ domesticSubsidy: -5 }).success).toBe(false);
    expect(
      geoeconomicChokepointPropsSchema.safeParse({ domesticSubsidy: '65' }).success,
    ).toBe(false);
    expect(
      geoeconomicChokepointPropsSchema.safeParse({
        ...GEOECONOMIC_CHOKEPOINT_DEFAULT_PROPS,
        unexpectedField: 42,
      }).success,
    ).toBe(false);
  });
});

describe('geoeconomic-chokepoint-lab modelo de interdependência armada', () => {
  it('mantém todos os índices de vulnerabilidade e substituição dentro de [0, 100] em todos os cenários', () => {
    const cases = [
      GEOECONOMIC_CHOKEPOINT_DEFAULT_PROPS,
      ...GEOECONOMIC_CHOKEPOINT_PRESETS.map((p) => p.params),
      {
        lithographyRestriction: 0,
        edaRestriction: 0,
        rareEarthRestriction: 0,
        domesticSubsidy: 0,
      },
      {
        lithographyRestriction: 100,
        edaRestriction: 100,
        rareEarthRestriction: 100,
        domesticSubsidy: 100,
      },
    ];

    for (const c of cases) {
      const sim = simulateGeoeconomicChokepoint(c);
      expect(sim.actors).toHaveLength(3);
      expect(sim.sweepCurve).toHaveLength(11);

      for (const actor of sim.actors) {
        expect(actor.shortTerm).toBeGreaterThanOrEqual(0);
        expect(actor.shortTerm).toBeLessThanOrEqual(100);
        expect(actor.mediumTerm).toBeGreaterThanOrEqual(0);
        expect(actor.mediumTerm).toBeLessThanOrEqual(100);
        expect(actor.delta).toBeCloseTo(actor.mediumTerm - actor.shortTerm, 5);
      }

      expect(sim.domesticSubstitutionIndex).toBeGreaterThanOrEqual(0);
      expect(sim.domesticSubstitutionIndex).toBeLessThanOrEqual(100);
      expect(sim.globalCostPremiumPct).toBeGreaterThanOrEqual(0);
      expect(sim.globalCostPremiumPct).toBeLessThanOrEqual(55);
    }
  });

  it('reproduz o paradoxo da interdependência armada (predict_prompt): restrição severa em litografia eleva gargalo imediato, mas acelera substituição doméstica em 5–10 anos', () => {
    const mild = simulateGeoeconomicChokepoint({
      lithographyRestriction: 20,
      edaRestriction: 60,
      rareEarthRestriction: 30,
      domesticSubsidy: 65,
    });
    const severe = simulateGeoeconomicChokepoint({
      lithographyRestriction: 95,
      edaRestriction: 60,
      rareEarthRestriction: 30,
      domesticSubsidy: 65,
    });

    // Gargalo imediato na China sobe drasticamente
    expect(severe.china.shortTerm).toBeGreaterThan(mild.china.shortTerm + 35);
    // Paradoxo: substituição doméstica chinesa em 5–10 anos também cresce sob restrição severa
    expect(severe.domesticSubstitutionIndex).toBeGreaterThan(mild.domesticSubstitutionIndex + 8);
    // Erosão do gargalo no médio prazo é maior sob restrição severa
    expect(severe.chokepointErosionPts).toBeGreaterThan(mild.chokepointErosionPts);
    expect(severe.china.mediumTerm).toBeLessThan(severe.china.shortTerm);
  });

  it('evidencia o custo assimétrico da retaliação em terras raras e o fogo cruzado sobre aliados', () => {
    const statusQuo = simulateGeoeconomicChokepoint(GEOECONOMIC_CHOKEPOINT_PRESETS[0].params);
    const totalBlockade = simulateGeoeconomicChokepoint(GEOECONOMIC_CHOKEPOINT_PRESETS[1].params);
    const symmetricRetaliation = simulateGeoeconomicChokepoint(
      GEOECONOMIC_CHOKEPOINT_PRESETS[2].params,
    );

    // Bloqueio total gera maior choque imediato na China e maior substituição em 5–10a
    expect(totalBlockade.china.shortTerm).toBeGreaterThan(statusQuo.china.shortTerm);
    expect(totalBlockade.domesticSubstitutionIndex).toBeGreaterThan(
      statusQuo.domesticSubstitutionIndex,
    );

    // Retaliação simétrica em terras raras dispara choque imediato em EUA, Aliados e sobrecusto global
    expect(symmetricRetaliation.us.shortTerm).toBeGreaterThan(statusQuo.us.shortTerm + 30);
    expect(symmetricRetaliation.allies.shortTerm).toBeGreaterThan(statusQuo.allies.shortTerm + 25);
    expect(symmetricRetaliation.globalCostPremiumPct).toBeGreaterThan(
      statusQuo.globalCostPremiumPct + 12,
    );

    // Assimetria temporal: vulnerabilidade dos EUA em minerais recua fortemente em 5–10 anos por diversificação
    expect(symmetricRetaliation.us.mediumTerm).toBeLessThan(symmetricRetaliation.us.shortTerm - 20);
  });
});
