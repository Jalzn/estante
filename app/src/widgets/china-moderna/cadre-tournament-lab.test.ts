import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  CADRE_TOURNAMENT_DEFAULT_PROPS,
  CADRE_TOURNAMENT_PRESETS,
  cadreTournamentLabWidget,
  cadreTournamentPropsSchema,
  simulateCadreTournament,
} from './cadre-tournament-lab';

describe('cadre-tournament-lab widget definition & schema', () => {
  it('exporta uma WidgetDefinition válida com metadados congelados do SPEC.md', () => {
    expect(isWidgetDefinition(cadreTournamentLabWidget)).toBe(true);
    expect(cadreTournamentLabWidget.id).toBe('cadre-tournament-lab');
    expect(cadreTournamentLabWidget.bookSlug).toBe('china-moderna');
    expect(cadreTournamentLabWidget.kind).toBe('interactive_lab');
  });

  it('valida defaultProps e aplica defaults corretos para objeto vazio', () => {
    const parsedDefault = cadreTournamentPropsSchema.safeParse(CADRE_TOURNAMENT_DEFAULT_PROPS);
    expect(parsedDefault.success).toBe(true);
    if (parsedDefault.success) {
      expect(parsedDefault.data).toEqual({
        gdpWeight: 65,
        debtPenalty: 15,
        greenWeight: 20,
        fiscalAutonomy: 70,
      });
    }

    const parsedEmpty = cadreTournamentPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(CADRE_TOURNAMENT_DEFAULT_PROPS);
    }
  });

  it('aceita valores nos extremos válidos [0, 100] e todos os presets', () => {
    expect(
      cadreTournamentPropsSchema.safeParse({
        gdpWeight: 0,
        debtPenalty: 100,
        greenWeight: 0,
        fiscalAutonomy: 100,
      }).success,
    ).toBe(true);

    for (const preset of CADRE_TOURNAMENT_PRESETS) {
      expect(cadreTournamentPropsSchema.safeParse(preset.params).success).toBe(true);
    }
  });

  it('rejeita valores fora de faixa, tipos inválidos e propriedades extras (.strict())', () => {
    expect(
      cadreTournamentPropsSchema.safeParse({ gdpWeight: 101 }).success,
    ).toBe(false);
    expect(
      cadreTournamentPropsSchema.safeParse({ debtPenalty: -1 }).success,
    ).toBe(false);
    expect(
      cadreTournamentPropsSchema.safeParse({ greenWeight: '20' }).success,
    ).toBe(false);
    expect(
      cadreTournamentPropsSchema.safeParse({
        ...CADRE_TOURNAMENT_DEFAULT_PROPS,
        extraField: 42,
      }).success,
    ).toBe(false);
  });
});

describe('cadre-tournament-lab modelo analítico', () => {
  it('mantém soma de alocação igual a 100% em todos os cenários', () => {
    const scenarios = [
      CADRE_TOURNAMENT_DEFAULT_PROPS,
      CADRE_TOURNAMENT_PRESETS[0].params,
      CADRE_TOURNAMENT_PRESETS[1].params,
      { gdpWeight: 0, debtPenalty: 0, greenWeight: 0, fiscalAutonomy: 0 },
      { gdpWeight: 100, debtPenalty: 100, greenWeight: 100, fiscalAutonomy: 100 },
    ];

    for (const params of scenarios) {
      const res = simulateCadreTournament(params);
      const sum = res.infraShare + res.socialShare + res.greenShare;
      expect(sum).toBeCloseTo(100, 5);
      expect(res.infraShare).toBeGreaterThanOrEqual(0);
      expect(res.socialShare).toBeGreaterThanOrEqual(0);
      expect(res.greenShare).toBeGreaterThanOrEqual(0);
    }
  });

  it('reproduz o predict_prompt: elevar peso do PIB (70%) e zerar penalidade de dívida eleva dívida/PIB e comprime gasto social', () => {
    const balanced = simulateCadreTournament({
      gdpWeight: 40,
      debtPenalty: 65,
      greenWeight: 45,
      fiscalAutonomy: 60,
    });
    const gdpRace = simulateCadreTournament({
      gdpWeight: 70,
      debtPenalty: 0,
      greenWeight: 15,
      fiscalAutonomy: 75,
    });

    expect(gdpRace.debtDeltaPp).toBeGreaterThan(balanced.debtDeltaPp + 3);
    expect(gdpRace.socialShare).toBeLessThan(balanced.socialShare);
    expect(gdpRace.infraShare).toBeGreaterThan(balanced.infraShare);
    expect(gdpRace.gdpGrowthPct).toBeGreaterThan(balanced.gdpGrowthPct);
  });

  it('contrasta Era Jiang–Hu (maior PIB, dívida e emissões) com Era Xi Pós-2017 (menor dívida e emissões, maior peso verde)', () => {
    const jiangHu = simulateCadreTournament(CADRE_TOURNAMENT_PRESETS[0].params);
    const xiPost2017 = simulateCadreTournament(CADRE_TOURNAMENT_PRESETS[1].params);

    expect(jiangHu.gdpGrowthPct).toBeGreaterThan(xiPost2017.gdpGrowthPct);
    expect(jiangHu.debtDeltaPp).toBeGreaterThan(xiPost2017.debtDeltaPp);
    expect(jiangHu.emissionIndex).toBeGreaterThan(xiPost2017.emissionIndex);
    expect(xiPost2017.greenShare).toBeGreaterThan(jiangHu.greenShare);
  });
});
