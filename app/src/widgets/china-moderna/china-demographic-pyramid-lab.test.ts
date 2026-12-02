import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  CHINA_DEMOGRAPHIC_PYRAMID_DEFAULT_PROPS,
  DEMOGRAPHIC_MILESTONE_YEARS,
  FERTILITY_SCENARIO_OPTIONS,
  chinaDemographicPyramidLabWidget,
  chinaDemographicPyramidPropsSchema,
  simulateChinaDemographics,
} from './china-demographic-pyramid-lab';

describe('china-demographic-pyramid-lab widget definition & schema', () => {
  it('exporta uma WidgetDefinition válida com metadados congelados do SPEC.md', () => {
    expect(isWidgetDefinition(chinaDemographicPyramidLabWidget)).toBe(true);
    expect(chinaDemographicPyramidLabWidget.id).toBe('china-demographic-pyramid-lab');
    expect(chinaDemographicPyramidLabWidget.bookSlug).toBe('china-moderna');
    expect(chinaDemographicPyramidLabWidget.kind).toBe('interactive_lab');
  });

  it('valida defaultProps e aplica defaults corretos para objeto vazio', () => {
    const parsedDefault = chinaDemographicPyramidPropsSchema.safeParse(
      CHINA_DEMOGRAPHIC_PYRAMID_DEFAULT_PROPS,
    );
    expect(parsedDefault.success).toBe(true);
    if (parsedDefault.success) {
      expect(parsedDefault.data).toEqual({
        year: 2025,
        fertilityScenario: 'medium',
        retirementAge: 60,
      });
    }

    const parsedEmpty = chinaDemographicPyramidPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(CHINA_DEMOGRAPHIC_PYRAMID_DEFAULT_PROPS);
    }
  });

  it('aceita extremos válidos, marcos históricos e os 3 cenários de fecundidade', () => {
    expect(
      chinaDemographicPyramidPropsSchema.safeParse({
        year: 1950,
        fertilityScenario: 'low',
        retirementAge: 55,
      }).success,
    ).toBe(true);

    expect(
      chinaDemographicPyramidPropsSchema.safeParse({
        year: 2060,
        fertilityScenario: 'rebound',
        retirementAge: 67,
      }).success,
    ).toBe(true);

    expect(DEMOGRAPHIC_MILESTONE_YEARS).toEqual([1965, 1980, 2010, 2025, 2050]);
    expect(FERTILITY_SCENARIO_OPTIONS).toHaveLength(3);
    for (const opt of FERTILITY_SCENARIO_OPTIONS) {
      expect(
        chinaDemographicPyramidPropsSchema.safeParse({
          year: 2050,
          fertilityScenario: opt.id,
          retirementAge: 62,
        }).success,
      ).toBe(true);
    }
  });

  it('rejeita valores fora de faixa, não inteiros, enum inválido e campos extras (.strict())', () => {
    expect(chinaDemographicPyramidPropsSchema.safeParse({ year: 1949 }).success).toBe(false);
    expect(chinaDemographicPyramidPropsSchema.safeParse({ year: 2061 }).success).toBe(false);
    expect(chinaDemographicPyramidPropsSchema.safeParse({ year: 2025.5 }).success).toBe(false);
    expect(chinaDemographicPyramidPropsSchema.safeParse({ retirementAge: 54 }).success).toBe(false);
    expect(chinaDemographicPyramidPropsSchema.safeParse({ retirementAge: 68 }).success).toBe(false);
    expect(chinaDemographicPyramidPropsSchema.safeParse({ retirementAge: 60.5 }).success).toBe(
      false,
    );
    expect(
      chinaDemographicPyramidPropsSchema.safeParse({ fertilityScenario: 'high' }).success,
    ).toBe(false);
    expect(chinaDemographicPyramidPropsSchema.safeParse({ year: '2025' }).success).toBe(false);
    expect(
      chinaDemographicPyramidPropsSchema.safeParse({
        ...CHINA_DEMOGRAPHIC_PYRAMID_DEFAULT_PROPS,
        extraProp: 123,
      }).success,
    ).toBe(false);
  });
});

describe('china-demographic-pyramid-lab modelo demográfico de coortes (1950–2060)', () => {
  it('produz exatamente 17 faixas quinquenais consistentes com a população total em todos os marcos', () => {
    for (const year of [1950, 1965, 1980, 2010, 2025, 2050, 2060]) {
      const sim = simulateChinaDemographics({
        year,
        fertilityScenario: 'medium',
        retirementAge: 60,
      });

      expect(sim.snapshot.bands).toHaveLength(17);
      expect(sim.snapshot.bands[0].label).toBe('0–4');
      expect(sim.snapshot.bands[16].label).toBe('80+');

      const sumBands = sim.snapshot.bands.reduce((acc, b) => acc + b.totalMillions, 0);
      expect(sumBands).toBeCloseTo(sim.snapshot.totalMillions, 3);
      expect(sim.snapshot.totalMillions).toBeGreaterThan(500);
      expect(sim.snapshot.workersPerRetiree).toBeGreaterThan(0.5);
    }
  });

  it('captura marcos da UN DESA WPP 2024: Grande Fome (1959–61), desequilíbrio sexual (1990–2010) e pico populacional (~2021)', () => {
    const sim1965 = simulateChinaDemographics({
      year: 1965,
      fertilityScenario: 'medium',
      retirementAge: 60,
    });
    // Dente da Grande Fome em 1965: faixa 5–9 menor do que 0–4 (baby boom pós-1962) e 10–14
    expect(sim1965.snapshot.bands[1].totalMillions).toBeLessThan(
      sim1965.snapshot.bands[0].totalMillions,
    );
    expect(sim1965.snapshot.bands[1].totalMillions).toBeLessThan(
      sim1965.snapshot.bands[2].totalMillions,
    );

    const sim2010 = simulateChinaDemographics({
      year: 2010,
      fertilityScenario: 'medium',
      retirementAge: 60,
    });
    // Auge do bônus demográfico e razão sexual masculina elevada nas coortes infantis
    expect(sim2010.snapshot.workingAge15To64SharePct).toBeGreaterThan(69);
    expect(sim2010.snapshot.bands[0].sexRatio).toBeGreaterThan(115);

    const sim2025 = simulateChinaDemographics({
      year: 2025,
      fertilityScenario: 'medium',
      retirementAge: 60,
    });
    // Pico populacional em ~2021 (~1,42–1,43 bilhão) e início de declínio em 2025
    expect(sim2025.peakYear).toBeGreaterThanOrEqual(2020);
    expect(sim2025.peakYear).toBeLessThanOrEqual(2022);
    expect(sim2025.peakPopulationMillions).toBeGreaterThan(1400);
    expect(sim2025.peakPopulationMillions).toBeLessThan(1460);
    expect(sim2025.snapshot.totalMillions).toBeLessThan(sim2025.peakPopulationMillions);
  });

  it('reproduz o predict_prompt: elevar aposentadoria de 60 para 67 anos em 2050 (TFR baixo) alivia apenas parcialmente a queda face a 2025', () => {
    const base2025 = simulateChinaDemographics({
      year: 2025,
      fertilityScenario: 'low',
      retirementAge: 60,
    });
    const low2050Ret60 = simulateChinaDemographics({
      year: 2050,
      fertilityScenario: 'low',
      retirementAge: 60,
    });
    const low2050Ret67 = simulateChinaDemographics({
      year: 2050,
      fertilityScenario: 'low',
      retirementAge: 67,
    });

    // Colapso da razão entre 2025 e 2050 mantendo aposentadoria aos 60
    expect(low2050Ret60.snapshot.workersPerRetiree).toBeLessThan(1.6);
    expect(low2050Ret60.snapshot.workersPerRetiree).toBeLessThan(
      base2025.snapshot.workersPerRetiree * 0.55,
    );

    // Elevar aposentadoria para 67 melhora a razão, mas ainda permanece abaixo de 2025 (corte 60)
    expect(low2050Ret67.snapshot.workersPerRetiree).toBeGreaterThan(
      low2050Ret60.snapshot.workersPerRetiree + 0.8,
    );
    expect(low2050Ret67.snapshot.workersPerRetiree).toBeLessThan(
      base2025.snapshot.workersPerRetiree,
    );
  });

  it('ordena corretamente os 3 cenários de fecundidade no horizonte de 2050–2060', () => {
    const low2060 = simulateChinaDemographics({
      year: 2060,
      fertilityScenario: 'low',
      retirementAge: 60,
    });
    const med2060 = simulateChinaDemographics({
      year: 2060,
      fertilityScenario: 'medium',
      retirementAge: 60,
    });
    const reb2060 = simulateChinaDemographics({
      year: 2060,
      fertilityScenario: 'rebound',
      retirementAge: 60,
    });

    expect(reb2060.snapshot.totalMillions).toBeGreaterThan(med2060.snapshot.totalMillions);
    expect(med2060.snapshot.totalMillions).toBeGreaterThan(low2060.snapshot.totalMillions);
    expect(reb2060.snapshot.workersPerRetiree).toBeGreaterThan(med2060.snapshot.workersPerRetiree);
    expect(med2060.snapshot.workersPerRetiree).toBeGreaterThan(low2060.snapshot.workersPerRetiree);
  });
});
