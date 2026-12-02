import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const chinaDemographicPyramidPropsSchema = z
  .object({
    year: z.number().int().min(1950).max(2060).default(2025),
    fertilityScenario: z.enum(['low', 'medium', 'rebound']).default('medium'),
    retirementAge: z.number().int().min(55).max(67).default(60),
  })
  .strict();

export type ChinaDemographicPyramidProps = z.infer<typeof chinaDemographicPyramidPropsSchema>;
export type FertilityScenario = ChinaDemographicPyramidProps['fertilityScenario'];

export const CHINA_DEMOGRAPHIC_PYRAMID_DEFAULT_PROPS: ChinaDemographicPyramidProps = {
  year: 2025,
  fertilityScenario: 'medium',
  retirementAge: 60,
};

export const DEMOGRAPHIC_MILESTONE_YEARS = [1965, 1980, 2010, 2025, 2050] as const;

export interface FertilityScenarioOption {
  id: FertilityScenario;
  label: string;
  shortLabel: string;
  targetTfr: number;
  description: string;
}

export const FERTILITY_SCENARIO_OPTIONS: readonly FertilityScenarioOption[] = [
  {
    id: 'low',
    label: 'Baixa (TFR = 1,0)',
    shortLabel: 'TFR 1,0',
    targetTfr: 1.0,
    description: 'Fecundidade permanece em patamar ultrabaixo pós-2025.',
  },
  {
    id: 'medium',
    label: 'Média (TFR = 1,2)',
    shortLabel: 'TFR 1,2',
    targetTfr: 1.2,
    description: 'Estabilização moderada próxima à variante média da UN DESA WPP 2024.',
  },
  {
    id: 'rebound',
    label: 'Recuperação (TFR = 1,7)',
    shortLabel: 'TFR 1,7',
    targetTfr: 1.7,
    description: 'Recuperação gradual com políticas pró-natalidade e redução do custo de criação.',
  },
] as const;

export interface AgeCohortBand {
  index: number;
  label: string;
  ageStart: number;
  ageEnd: number; // 100 for 80+
  maleMillions: number;
  femaleMillions: number;
  totalMillions: number;
  sexRatio: number; // homens por 100 mulheres
  retiredFraction: number; // 0 a 1 conforme retirementAge
}

export interface DemographicYearSummary {
  year: number;
  totalMillions: number;
  workingAge15To64Millions: number;
  workingAge15To64SharePct: number;
  activeWorkersMillions: number; // 15 .. (retirementAge - 1)
  retiredPopulationMillions: number; // >= retirementAge
  retiredSharePct: number;
  elderly65PlusMillions: number;
  elderly65PlusSharePct: number;
  workersPerRetiree: number;
  oadr65Pct: number; // (65+ / 15-64) * 100
  medianAge: number;
  tfr: number;
  birthSexRatio: number;
  bands: AgeCohortBand[];
}

export interface RatioTrajectoryPoint {
  year: number;
  low: number;
  medium: number;
  rebound: number;
  baselineRet60: number;
}

export interface ChinaDemographicSimulationResult {
  snapshot: DemographicYearSummary;
  trajectory: RatioTrajectoryPoint[];
  peakYear: number;
  peakPopulationMillions: number;
  phaseLabel: string;
  diagnosis: string;
}

const MIN_YEAR = 1950;
const MAX_YEAR = 2060;
const MAX_AGE = 100;
const PYRAMID_AXIS_MAX_MILLIONS = 85;

// Séries-âncora calibradas às tendências oficiais da UN DESA WPP 2024 / NBS
const BIRTH_KNOTS: ReadonlyArray<readonly [number, number]> = [
  [1950, 21.5],
  [1953, 22.8],
  [1957, 23.8],
  [1958, 21.2],
  [1959, 16.5],
  [1960, 13.5],
  [1961, 11.6],
  [1962, 24.8],
  [1963, 29.8],
  [1965, 27.6],
  [1968, 28.0],
  [1970, 27.6],
  [1973, 24.8],
  [1975, 21.3],
  [1977, 18.2],
  [1979, 17.5],
  [1980, 18.0],
  [1982, 22.4],
  [1985, 22.2],
  [1987, 25.3],
  [1990, 24.0],
  [1992, 21.3],
  [1995, 20.6],
  [1998, 19.4],
  [2000, 17.8],
  [2005, 16.3],
  [2010, 16.1],
  [2012, 16.5],
  [2016, 17.9],
  [2018, 15.2],
  [2019, 14.6],
  [2020, 12.0],
  [2021, 10.6],
  [2022, 9.56],
  [2023, 9.02],
  [2024, 9.54],
];

const TFR_HIST_KNOTS: ReadonlyArray<readonly [number, number]> = [
  [1950, 5.8],
  [1957, 6.2],
  [1959, 4.3],
  [1960, 3.9],
  [1961, 3.25],
  [1963, 7.5],
  [1965, 6.08],
  [1970, 5.75],
  [1975, 3.58],
  [1979, 2.75],
  [1980, 2.61],
  [1987, 2.65],
  [1990, 2.31],
  [1995, 1.65],
  [2000, 1.5],
  [2010, 1.69],
  [2016, 1.77],
  [2020, 1.28],
  [2022, 1.07],
  [2024, 1.02],
];

const SRB_KNOTS: ReadonlyArray<readonly [number, number]> = [
  [1950, 106.0],
  [1980, 107.0],
  [1985, 109.5],
  [1990, 111.5],
  [1995, 115.5],
  [2000, 117.5],
  [2005, 119.5],
  [2008, 120.2],
  [2012, 117.5],
  [2016, 113.5],
  [2020, 111.5],
  [2025, 110.0],
  [2035, 107.5],
  [2050, 106.5],
  [2060, 106.0],
];

const LIFE_EXPECTANCY_KNOTS: ReadonlyArray<readonly [number, number]> = [
  [1950, 44.0],
  [1957, 51.0],
  [1959, 42.0],
  [1960, 34.0],
  [1961, 40.0],
  [1963, 55.0],
  [1970, 60.0],
  [1980, 66.8],
  [1990, 69.5],
  [2000, 72.5],
  [2010, 75.8],
  [2020, 78.2],
  [2025, 79.2],
  [2040, 81.8],
  [2060, 84.0],
];

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function formatPt(value: number, digits = 1): string {
  return value.toFixed(digits).replace('.', ',');
}

function formatPopMillionsPt(millions: number): string {
  if (millions >= 1000) {
    return `${formatPt(millions / 1000, 2)} bi`;
  }
  return `${formatPt(millions, 0)} mi`;
}

function interpKnots(year: number, knots: ReadonlyArray<readonly [number, number]>): number {
  if (year <= knots[0][0]) return knots[0][1];
  if (year >= knots[knots.length - 1][0]) return knots[knots.length - 1][1];
  for (let i = 0; i < knots.length - 1; i += 1) {
    const [y0, v0] = knots[i];
    const [y1, v1] = knots[i + 1];
    if (year >= y0 && year <= y1) {
      const t = (year - y0) / (y1 - y0);
      return v0 + t * (v1 - v0);
    }
  }
  return knots[knots.length - 1][1];
}

function getTfrForYear(year: number, scenario: FertilityScenario): number {
  if (year <= 2024) {
    return interpKnots(year, TFR_HIST_KNOTS);
  }
  if (scenario === 'low') {
    return 1.02 + (1.0 - 1.02) * Math.min(1, (year - 2024) / 4);
  }
  if (scenario === 'medium') {
    return 1.02 + (1.2 - 1.02) * Math.min(1, (year - 2024) / 10);
  }
  return 1.02 + (1.7 - 1.02) * Math.min(1, (year - 2024) / 12);
}

function getAsfrWeights(year: number): number[] {
  const progress = clamp((year - 1975) / 50, 0, 1);
  const meanAge = 27.0 + 2.8 * progress;
  const sigma = 4.9 - 0.5 * progress;
  const weights = new Array<number>(MAX_AGE + 1).fill(0);
  let total = 0;
  for (let age = 15; age <= 49; age += 1) {
    const zVal = (age - meanAge) / sigma;
    const w = Math.exp(-0.5 * zVal * zVal);
    weights[age] = w;
    total += w;
  }
  for (let age = 15; age <= 49; age += 1) {
    weights[age] /= total;
  }
  return weights;
}

function getSurvivalProb(age: number, year: number, isMale: boolean): number {
  const e0 = interpKnots(year, LIFE_EXPECTANCY_KNOTS) + (isMale ? -2.2 : 2.2);
  const q0 = Math.max(0.0032, 0.14 * Math.exp(-0.088 * (e0 - 42.0)));
  let famineMult = 1.0;
  if (year === 1959) famineMult = 1.55;
  else if (year === 1960) famineMult = 2.45;
  else if (year === 1961) famineMult = 1.65;

  let qx: number;
  if (age === 0) {
    qx = Math.min(0.32, q0 * famineMult);
  } else if (age < 5) {
    qx = Math.min(0.12, q0 * 0.22 * Math.exp(-0.45 * age) * famineMult);
  } else {
    const baseAdult = 0.00028 + 0.003 * Math.exp(-0.085 * (e0 - 42.0));
    const shift = (e0 - 77.0) * 0.42;
    const gomp = 0.000034 * Math.exp(0.092 * (age - shift));
    qx = baseAdult + gomp;
    if (famineMult > 1.0) {
      if (age >= 60 || age <= 8) {
        qx *= 1.0 + 0.85 * (famineMult - 1.0);
      } else {
        qx *= 1.0 + 0.35 * (famineMult - 1.0);
      }
    }
    qx = clamp(qx, 0.00018, 0.42);
  }
  return 1.0 - qx;
}

interface RawYearAgeTable {
  male: number[];
  female: number[];
}

function buildInitial1950(): RawYearAgeTable {
  const male = new Array<number>(MAX_AGE + 1).fill(0);
  const female = new Array<number>(MAX_AGE + 1).fill(0);
  let total = 0;

  for (let age = 0; age <= MAX_AGE; age += 1) {
    let base = Math.exp(-0.0225 * age) * (1.0 / (1.0 + Math.exp((age - 71.0) / 7.5)));
    if (age >= 5 && age <= 14) {
      base *= 0.9; // Queda de natalidade durante guerra sino-japonesa e guerra civil
    }
    const maleFrac = 0.518 - 0.0009 * age;
    male[age] = base * maleFrac;
    female[age] = base * (1.0 - maleFrac);
    total += male[age] + female[age];
  }

  const scale = 544.0 / total;
  for (let age = 0; age <= MAX_AGE; age += 1) {
    male[age] *= scale;
    female[age] *= scale;
  }
  return { male, female };
}

function buildScenarioCache(scenario: FertilityScenario): Map<number, RawYearAgeTable> {
  const cache = new Map<number, RawYearAgeTable>();
  let { male, female } = buildInitial1950();

  for (let yr = MIN_YEAR; yr <= MAX_YEAR; yr += 1) {
    cache.set(yr, { male: male.slice(), female: female.slice() });
    if (yr === MAX_YEAR) break;

    const srb = interpKnots(yr, SRB_KNOTS);
    let births: number;
    if (yr <= 2024) {
      births = interpKnots(yr, BIRTH_KNOTS);
    } else {
      const tfr = getTfrForYear(yr, scenario);
      const asfr = getAsfrWeights(yr);
      births = 0;
      for (let age = 15; age <= 49; age += 1) {
        births += female[age] * tfr * asfr[age];
      }
    }

    const maleFrac = srb / (100.0 + srb);
    const nextMale = new Array<number>(MAX_AGE + 1).fill(0);
    const nextFemale = new Array<number>(MAX_AGE + 1).fill(0);

    nextMale[0] = births * maleFrac * getSurvivalProb(0, yr, true);
    nextFemale[0] = births * (1.0 - maleFrac) * getSurvivalProb(0, yr, false);

    for (let age = 1; age < MAX_AGE; age += 1) {
      nextMale[age] = male[age - 1] * getSurvivalProb(age, yr, true);
      nextFemale[age] = female[age - 1] * getSurvivalProb(age, yr, false);
    }

    nextMale[MAX_AGE] =
      (male[MAX_AGE - 1] + male[MAX_AGE] * 0.65) * getSurvivalProb(MAX_AGE, yr, true);
    nextFemale[MAX_AGE] =
      (female[MAX_AGE - 1] + female[MAX_AGE] * 0.65) * getSurvivalProb(MAX_AGE, yr, false);

    if (yr >= 1990) {
      for (let age = 20; age < 40; age += 1) {
        nextMale[age] = Math.max(0, nextMale[age] - 0.007);
        nextFemale[age] = Math.max(0, nextFemale[age] - 0.007);
      }
    }

    male = nextMale;
    female = nextFemale;
  }

  return cache;
}

const SCENARIO_CACHES: Record<FertilityScenario, Map<number, RawYearAgeTable>> = {
  low: buildScenarioCache('low'),
  medium: buildScenarioCache('medium'),
  rebound: buildScenarioCache('rebound'),
};

function computeRatioFromTable(table: RawYearAgeTable, retirementAge: number): number {
  let active = 0;
  let retired = 0;
  for (let age = 15; age < retirementAge; age += 1) {
    active += table.male[age] + table.female[age];
  }
  for (let age = retirementAge; age <= MAX_AGE; age += 1) {
    retired += table.male[age] + table.female[age];
  }
  return retired > 0 ? active / retired : 0;
}

function summarizeYear(
  year: number,
  scenario: FertilityScenario,
  retirementAge: number,
): DemographicYearSummary {
  const safeYear = clamp(Math.round(year), MIN_YEAR, MAX_YEAR);
  const safeRet = clamp(Math.round(retirementAge), 55, 67);
  const table = SCENARIO_CACHES[scenario].get(safeYear)!;

  let total = 0;
  let w15To64 = 0;
  let activeWorkers = 0;
  let retiredPop = 0;
  let elderly65 = 0;

  for (let age = 0; age <= MAX_AGE; age += 1) {
    const pop = table.male[age] + table.female[age];
    total += pop;
    if (age >= 15 && age <= 64) w15To64 += pop;
    if (age >= 15 && age < safeRet) activeWorkers += pop;
    if (age >= safeRet) retiredPop += pop;
    if (age >= 65) elderly65 += pop;
  }

  // Idade mediana
  let cumulative = 0;
  let medianAge = 0;
  const half = total / 2;
  for (let age = 0; age <= MAX_AGE; age += 1) {
    const pop = table.male[age] + table.female[age];
    if (cumulative + pop >= half) {
      medianAge = age + (half - cumulative) / Math.max(pop, 1e-9);
      break;
    }
    cumulative += pop;
  }

  // 17 faixas quinquenais: 0–4 até 75–79 e 80+
  const bands: AgeCohortBand[] = [];
  for (let b = 0; b < 17; b += 1) {
    const ageStart = b * 5;
    const ageEnd = b < 16 ? ageStart + 4 : MAX_AGE;
    let maleMillions = 0;
    let femaleMillions = 0;
    let retiredInBand = 0;

    for (let age = ageStart; age <= ageEnd; age += 1) {
      maleMillions += table.male[age];
      femaleMillions += table.female[age];
      if (age >= safeRet) {
        retiredInBand += table.male[age] + table.female[age];
      }
    }

    const totalMillions = maleMillions + femaleMillions;
    bands.push({
      index: b,
      label: b < 16 ? `${ageStart}–${ageEnd}` : '80+',
      ageStart,
      ageEnd,
      maleMillions,
      femaleMillions,
      totalMillions,
      sexRatio: femaleMillions > 0 ? (maleMillions / femaleMillions) * 100 : 100,
      retiredFraction: totalMillions > 0 ? retiredInBand / totalMillions : 0,
    });
  }

  return {
    year: safeYear,
    totalMillions: total,
    workingAge15To64Millions: w15To64,
    workingAge15To64SharePct: total > 0 ? (w15To64 / total) * 100 : 0,
    activeWorkersMillions: activeWorkers,
    retiredPopulationMillions: retiredPop,
    retiredSharePct: total > 0 ? (retiredPop / total) * 100 : 0,
    elderly65PlusMillions: elderly65,
    elderly65PlusSharePct: total > 0 ? (elderly65 / total) * 100 : 0,
    workersPerRetiree: retiredPop > 0 ? activeWorkers / retiredPop : 0,
    oadr65Pct: w15To64 > 0 ? (elderly65 / w15To64) * 100 : 0,
    medianAge,
    tfr: getTfrForYear(safeYear, scenario),
    birthSexRatio: interpKnots(safeYear, SRB_KNOTS),
    bands,
  };
}

export function simulateChinaDemographics(
  params: ChinaDemographicPyramidProps,
): ChinaDemographicSimulationResult {
  const safeYear = clamp(Math.round(params.year), MIN_YEAR, MAX_YEAR);
  const safeRet = clamp(Math.round(params.retirementAge), 55, 67);
  const scenario = params.fertilityScenario;

  const snapshot = summarizeYear(safeYear, scenario, safeRet);

  // Série completa de 1950 a 2060 (a cada 2 anos + 2025 + 2060 + ano ativo)
  const trajectory: RatioTrajectoryPoint[] = [];
  for (let yr = MIN_YEAR; yr <= MAX_YEAR; yr += 2) {
    trajectory.push({
      year: yr,
      low: computeRatioFromTable(SCENARIO_CACHES.low.get(yr)!, safeRet),
      medium: computeRatioFromTable(SCENARIO_CACHES.medium.get(yr)!, safeRet),
      rebound: computeRatioFromTable(SCENARIO_CACHES.rebound.get(yr)!, safeRet),
      baselineRet60: computeRatioFromTable(SCENARIO_CACHES[scenario].get(yr)!, 60),
    });
  }

  // Pico populacional no cenário selecionado
  let peakYear = MIN_YEAR;
  let peakPopulationMillions = 0;
  for (let yr = MIN_YEAR; yr <= MAX_YEAR; yr += 1) {
    const tbl = SCENARIO_CACHES[scenario].get(yr)!;
    let tot = 0;
    for (let a = 0; a <= MAX_AGE; a += 1) tot += tbl.male[a] + tbl.female[a];
    if (tot > peakPopulationMillions) {
      peakPopulationMillions = tot;
      peakYear = yr;
    }
  }

  let phaseLabel: string;
  let diagnosis: string;

  if (safeYear <= 1968) {
    phaseLabel = 'Transição precoce, Grande Fome e baby boom';
    diagnosis =
      'A pirâmide de base larga reflete fecundidade elevada (acima de 5 filhos por mulher) e população jovem. O recorte visível na coorte nascida em 1959–1961 registra o choque da Grande Fome, imediatamente seguido pelo baby boom de 1962–1973 — a maior geração da história chinesa.';
  } else if (safeYear <= 1990) {
    phaseLabel = 'Abertura da janela do bônus demográfico';
    diagnosis =
      'A campanha de planejamento familiar dos anos 1970 e a Política do Filho Único (1979) estreitam a base enquanto o baby boom de 1962–1973 entra em idade ativa. A razão de trabalhadores ativos por idoso permanece altíssima, criando mão de obra abundante para a industrialização das reformas.';
  } else if (safeYear <= 2018) {
    phaseLabel = 'Auge do bônus demográfico e ponto de virada de Lewis';
    diagnosis =
      'A população em idade ativa (15–64 anos) supera 70% do total, impulsionando poupança e crescimento acelerado. Ao mesmo tempo, a base encolhe com a queda persistente da fecundidade e o desequilíbrio na razão sexual ao nascer (até ~120 meninos por 100 meninas) torna-se evidente nas faixas mais jovens.';
  } else if (safeYear <= 2029) {
    phaseLabel = 'Pós-pico populacional e aposentadoria do baby boom';
    diagnosis = `Após atingir o pico de ~${formatPopMillionsPt(peakPopulationMillions)} em ${peakYear}, a população total inicia declínio estrutural. A enorme coorte nascida em 1962–1973 alcança agora o corte de ${safeRet} anos, derrubando a razão para ${formatPt(snapshot.workersPerRetiree, 2)} ativos por idoso e elevando a urgência de reformas previdenciárias.`;
  } else {
    const ret2025 = computeRatioFromTable(SCENARIO_CACHES[scenario].get(2025)!, 60);
    const scenName =
      scenario === 'low'
        ? 'fecundidade baixa (TFR 1,0)'
        : scenario === 'medium'
          ? 'fecundidade média (TFR 1,2)'
          : 'recuperação da fecundidade (TFR 1,7)';
    if (safeRet >= 65) {
      diagnosis = `Em ${safeYear}, sob ${scenName}, elevar a idade efetiva de aposentadoria para ${safeRet} anos amortece a pressão fiscal (razão de ${formatPt(snapshot.workersPerRetiree, 2)} ativos por idoso), mas ainda fica abaixo dos ${formatPt(ret2025, 2)} ativos por idoso de 2025 (com corte aos 60 anos). Isso mostra por que a reforma etária compensa apenas parcialmente o envelhecimento já contratado pela inércia demográfica.`;
    } else {
      diagnosis = `Em ${safeYear}, sob ${scenName}, a pirâmide inverte-se em formato de urna: ${formatPt(snapshot.retiredSharePct, 1)}% da população está acima dos ${safeRet} anos e restam apenas ${formatPt(snapshot.workersPerRetiree, 2)} trabalhadores ativos por idoso. Mesmo um repique da natalidade após 2025 leva mais de duas décadas para ampliar de forma relevante a força de trabalho.`;
    }
    phaseLabel =
      safeYear >= 2045 ? 'Sociedade superenvelhecida (inversão da pirâmide)' : 'Envelhecimento acelerado pós-2030';
  }

  return {
    snapshot,
    trajectory,
    peakYear,
    peakPopulationMillions,
    phaseLabel,
    diagnosis,
  };
}

function ChinaDemographicPyramidLabComponent(props: ChinaDemographicPyramidProps) {
  const uid = useId();
  const [year, setYear] = useState<number>(props.year);
  const [fertilityScenario, setFertilityScenario] = useState<FertilityScenario>(
    props.fertilityScenario,
  );
  const [retirementAge, setRetirementAge] = useState<number>(props.retirementAge);

  useEffect(() => {
    setYear(props.year);
  }, [props.year]);

  useEffect(() => {
    setFertilityScenario(props.fertilityScenario);
  }, [props.fertilityScenario]);

  useEffect(() => {
    setRetirementAge(props.retirementAge);
  }, [props.retirementAge]);

  const currentParams = useMemo<ChinaDemographicPyramidProps>(
    () => ({ year, fertilityScenario, retirementAge }),
    [year, fertilityScenario, retirementAge],
  );

  const sim = useMemo(() => simulateChinaDemographics(currentParams), [currentParams]);
  const snap = sim.snapshot;

  const handleReset = () => {
    setYear(props.year);
    setFertilityScenario(props.fertilityScenario);
    setRetirementAge(props.retirementAge);
  };

  // --- Geometria do Painel ①: Pirâmide Etária (17 faixas) ---
  const pyrW = 416;
  const pyrH = 294;
  const pyrTop = 26;
  const pyrBottom = 248;
  const pyrCenter = 208;
  const pyrHalfLabelGap = 20; // largura reservada no centro para rótulos de faixa etária
  const pyrMaxBarW = 134; // cada lado: 0..85 milhões com margem lateral para anotações
  const bandCount = 17;
  const bandStepH = (pyrBottom - pyrTop) / bandCount;
  const barH = bandStepH - 2.4;

  // Índice 0 (0-4) na base; índice 16 (80+) no topo
  const bandY = (bandIndex: number) => pyrBottom - (bandIndex + 1) * bandStepH + 1.2;
  const scaleMillions = (m: number) =>
    (clamp(m, 0, PYRAMID_AXIS_MAX_MILLIONS) / PYRAMID_AXIS_MAX_MILLIONS) * pyrMaxBarW;

  // Posição Y exata da linha de corte de aposentadoria (idade 55..67)
  // Cada faixa cobre 5 anos; idade a corresponde à altura proporcional desde a base (0 anos = pyrBottom)
  const retirementLineY = pyrBottom - (retirementAge / 5) * bandStepH;

  // Faixas-chave históricas no ano corrente (para anotações integradas sem sobreposição)
  const famineAge = year - 1960; // nascidos em 1959-1961
  const boomerAge = year - 1968; // pico baby boom 1962-1973
  const famineBand = famineAge >= 2 && famineAge <= 78 ? Math.floor(famineAge / 5) : null;
  const boomerBand = boomerAge >= 2 && boomerAge <= 78 ? Math.floor(boomerAge / 5) : null;

  // --- Geometria do Painel ②: Razão de trabalhadores ativos por idoso (1950–2060) ---
  const trLeft = 46;
  const trRight = 350;
  const trTop = 28;
  const trBottom = 232;
  const trW = trRight - trLeft;
  const trH = trBottom - trTop;

  const maxRatioPlot = useMemo(() => {
    let maxV = 10;
    for (const pt of sim.trajectory) {
      const m = Math.max(pt.low, pt.medium, pt.rebound, pt.baselineRet60);
      if (m > maxV) maxV = m;
    }
    // Limita teto visual em escala limpa para preservar leitura detalhada de 2010–2060
    return Math.min(18, Math.max(10, Math.ceil(maxV / 2) * 2));
  }, [sim.trajectory]);

  const mapYearX = (yr: number) => trLeft + ((yr - MIN_YEAR) / (MAX_YEAR - MIN_YEAR)) * trW;
  const mapRatioY = (ratio: number) =>
    trBottom - (clamp(ratio, 0, maxRatioPlot) / maxRatioPlot) * trH;

  const buildPath = (getter: (pt: RatioTrajectoryPoint) => number, fromYear = MIN_YEAR) => {
    const pts = sim.trajectory.filter((pt) => pt.year >= fromYear);
    return pts
      .map(
        (pt, idx) =>
          `${idx === 0 ? 'M' : 'L'} ${mapYearX(pt.year).toFixed(1)} ${mapRatioY(getter(pt)).toFixed(1)}`,
      )
      .join(' ');
  };

  const activePath = buildPath((pt) => pt[fertilityScenario]);
  const lowPost2024Path = buildPath((pt) => pt.low, 2024);
  const mediumPost2024Path = buildPath((pt) => pt.medium, 2024);
  const reboundPost2024Path = buildPath((pt) => pt.rebound, 2024);
  const baselineRet60Path = buildPath((pt) => pt.baselineRet60);

  const curYearX = mapYearX(year);
  const curRatioY = mapRatioY(snap.workersPerRetiree);
  const threshold2Y = mapRatioY(2.0);
  const year2025X = mapYearX(2025);

  const ratioTicks = [
    0,
    Math.round(maxRatioPlot * 0.25),
    Math.round(maxRatioPlot * 0.5),
    Math.round(maxRatioPlot * 0.75),
    maxRatioPlot,
  ];

  const lastPt = sim.trajectory[sim.trajectory.length - 1];
  const endLowY = mapRatioY(lastPt.low);
  const endReboundY = mapRatioY(lastPt.rebound);

  return (
    <div
      className="cdp-root"
      role="region"
      aria-label="Laboratório interativo da pirâmide etária da China, cenários de fecundidade e reforma da aposentadoria de 1950 a 2060"
    >
      <style>{`
        .cdp-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .cdp-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .cdp-milestones {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.35rem;
        }
        .cdp-group-label {
          font-size: 0.72rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.2rem;
        }
        .cdp-btn {
          min-height: 38px;
          padding: 0.32rem 0.68rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 0.8rem;
          font-weight: 600;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .cdp-btn--mono {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
        }
        .cdp-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .cdp-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .cdp-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .cdp-btn--reset:hover {
          color: var(--ink);
        }
        .cdp-btn:focus-visible,
        .cdp-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .cdp-controls-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.8rem 1.4rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .cdp-control {
          min-width: 0;
        }
        .cdp-control--wide {
          grid-column: 1 / -1;
        }
        .cdp-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.5rem;
          margin-bottom: 0.22rem;
        }
        .cdp-label {
          font-size: 0.82rem;
          font-weight: 600;
          color: var(--ink);
        }
        .cdp-control-hint {
          font-size: 0.71rem;
          color: var(--muted);
          margin-top: 0.14rem;
          line-height: 1.32;
        }
        .cdp-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.08rem 0.48rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .cdp-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .cdp-scenarios {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
          margin-top: 0.25rem;
        }
        .cdp-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.5rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .cdp-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.55rem 0.65rem;
          min-width: 0;
        }
        .cdp-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .cdp-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.03rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .cdp-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .cdp-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .cdp-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.15rem;
          line-height: 1.25;
        }
        .cdp-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .cdp-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.65rem 0.7rem 0.55rem;
          min-width: 0;
        }
        .cdp-panel-title {
          font-size: 0.78rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.18rem;
          line-height: 1.3;
        }
        .cdp-panel-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin: 0 0 0.35rem;
          line-height: 1.3;
        }
        .cdp-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .cdp-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.65rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .cdp-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.2rem;
        }
        .cdp-diagnosis p {
          margin: 0;
        }
        @media (max-width: 740px) {
          .cdp-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .cdp-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .cdp-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.7rem;
          }
          .cdp-btn {
            min-height: 44px;
            padding: 0.45rem 0.78rem;
          }
          .cdp-range {
            height: 36px;
          }
        }
      `}</style>

      <div className="cdp-header">
        <div className="cdp-milestones" role="group" aria-label="Marcos históricos da transição demográfica">
          <span className="cdp-group-label">Marcos:</span>
          {DEMOGRAPHIC_MILESTONE_YEARS.map((milestone) => {
            const active = year === milestone;
            return (
              <button
                key={milestone}
                type="button"
                className="cdp-btn cdp-btn--mono"
                data-active={active}
                aria-pressed={active}
                onClick={() => setYear(milestone)}
              >
                {milestone}
              </button>
            );
          })}
        </div>
        <button type="button" className="cdp-btn cdp-btn--reset" onClick={handleReset}>
          Resetar
        </button>
      </div>

      <div className="cdp-controls-grid">
        <div className="cdp-control">
          <div className="cdp-control-top">
            <label className="cdp-label" htmlFor={`${uid}-year`}>
              Ano da pirâmide etária
            </label>
            <span className="cdp-pill">{year}</span>
          </div>
          <input
            id={`${uid}-year`}
            className="cdp-range"
            type="range"
            min={MIN_YEAR}
            max={MAX_YEAR}
            step={1}
            value={year}
            onChange={(e) => setYear(Number(e.target.value))}
          />
          <div className="cdp-control-hint">
            Fase: {sim.phaseLabel}. Série 1950–2024 histórica; 2025–2060 conforme cenário de fecundidade.
          </div>
        </div>

        <div className="cdp-control">
          <div className="cdp-control-top">
            <label className="cdp-label" htmlFor={`${uid}-ret`}>
              Idade efetiva de aposentadoria
            </label>
            <span className="cdp-pill">{retirementAge} anos</span>
          </div>
          <input
            id={`${uid}-ret`}
            className="cdp-range"
            type="range"
            min={55}
            max={67}
            step={1}
            value={retirementAge}
            onChange={(e) => setRetirementAge(Number(e.target.value))}
          />
          <div className="cdp-control-hint">
            Ativos: 15–{retirementAge - 1} anos · Idosos/aposentados: {retirementAge}+ anos.
          </div>
        </div>

        <div className="cdp-control cdp-control--wide">
          <div className="cdp-control-top">
            <span className="cdp-label" id={`${uid}-scen-label`}>
              Cenário de fecundidade pós-2025 (Taxa de Fecundidade Total — TFR)
            </span>
            <span className="cdp-pill">TFR em {year}: {formatPt(snap.tfr, 2)}</span>
          </div>
          <div
            className="cdp-scenarios"
            role="group"
            aria-labelledby={`${uid}-scen-label`}
          >
            {FERTILITY_SCENARIO_OPTIONS.map((opt) => {
              const active = fertilityScenario === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  className="cdp-btn"
                  data-active={active}
                  aria-pressed={active}
                  onClick={() => setFertilityScenario(opt.id)}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      <div className="cdp-metrics" aria-live="polite">
        <div className="cdp-metric">
          <div className="cdp-metric-label">População total ({year})</div>
          <div className="cdp-metric-value">{formatPopMillionsPt(snap.totalMillions)}</div>
          <div className="cdp-metric-sub">
            Pico: {formatPopMillionsPt(sim.peakPopulationMillions)} ({sim.peakYear})
          </div>
        </div>

        <div className="cdp-metric">
          <div className="cdp-metric-label">Idade ativa (15–64 anos)</div>
          <div
            className="cdp-metric-value"
            data-tone={
              snap.workingAge15To64SharePct >= 68
                ? 'ok'
                : snap.workingAge15To64SharePct < 60
                  ? 'warn'
                  : undefined
            }
          >
            {formatPopMillionsPt(snap.workingAge15To64Millions)}
          </div>
          <div className="cdp-metric-sub">
            {formatPt(snap.workingAge15To64SharePct, 1)}% da população total
          </div>
        </div>

        <div className="cdp-metric">
          <div className="cdp-metric-label">
            Ativos por idoso (15–{retirementAge - 1} / {retirementAge}+)
          </div>
          <div
            className="cdp-metric-value"
            data-tone={
              snap.workersPerRetiree >= 3.0
                ? 'ok'
                : snap.workersPerRetiree < 2.0
                  ? 'warn'
                  : undefined
            }
          >
            {formatPt(snap.workersPerRetiree, 2)} : 1
          </div>
          <div className="cdp-metric-sub">
            OADR (65+ / 15–64): {formatPt(snap.oadr65Pct, 1)}%
          </div>
        </div>

        <div className="cdp-metric">
          <div className="cdp-metric-label">Idade mediana · Faixa {retirementAge}+</div>
          <div
            className="cdp-metric-value"
            data-tone={snap.retiredSharePct >= 32 ? 'warn' : undefined}
          >
            {formatPt(snap.medianAge, 1)} anos
          </div>
          <div className="cdp-metric-sub">
            {retirementAge}+: {formatPt(snap.retiredSharePct, 1)}% ({formatPopMillionsPt(snap.retiredPopulationMillions)})
          </div>
        </div>
      </div>

      <div className="cdp-viz-grid">
        {/* Painel ①: Pirâmide Etária SVG */}
        <div className="cdp-panel">
          <h4 className="cdp-panel-title">① Pirâmide etária em {year} (17 faixas quinquenais)</h4>
          <p className="cdp-panel-sub">
            Homens (esq.) · Mulheres (dir.) em milhões · Hachurado acima do corte ({retirementAge}+ anos).
          </p>
          <svg
            className="cdp-svg"
            viewBox={`0 0 ${pyrW} ${pyrH}`}
            role="img"
            aria-label={`Pirâmide etária da China em ${year}: população total de ${formatPopMillionsPt(snap.totalMillions)}, idade mediana de ${formatPt(snap.medianAge, 1)} anos, ${formatPt(snap.retiredSharePct, 1)} por cento com ${retirementAge} anos ou mais e razão de ${formatPt(snap.workersPerRetiree, 2)} trabalhadores ativos por idoso.`}
          >
            <defs>
              <pattern
                id={`${uid}-ret-hatch`}
                width="5"
                height="5"
                patternUnits="userSpaceOnUse"
                patternTransform="rotate(45)"
              >
                <line
                  x1="0"
                  y1="0"
                  x2="0"
                  y2="5"
                  stroke="var(--surface)"
                  strokeWidth="1.5"
                  strokeOpacity="0.55"
                />
              </pattern>
            </defs>

            {/* Cabeçalhos Homens / Mulheres integrados */}
            <text
              x={pyrCenter - pyrHalfLabelGap - 6}
              y={15}
              textAnchor="end"
              fontSize="10"
              fontWeight="700"
              fill="var(--chart-1, #006ba4)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              ◀ Homens
            </text>
            <text
              x={pyrCenter}
              y={15}
              textAnchor="middle"
              fontSize="8.8"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Idade
            </text>
            <text
              x={pyrCenter + pyrHalfLabelGap + 6}
              y={15}
              textAnchor="start"
              fontSize="10"
              fontWeight="700"
              fill="var(--chart-4, #9c3a70)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Mulheres ▶
            </text>

            {/* Grades verticais simétricas (20, 40, 60, 80 milhões) */}
            {[20, 40, 60, 80].map((mVal) => {
              const dx = scaleMillions(mVal);
              const xL = pyrCenter - pyrHalfLabelGap - dx;
              const xR = pyrCenter + pyrHalfLabelGap + dx;
              return (
                <g key={`pgrid-${mVal}`}>
                  <line
                    x1={xL}
                    y1={pyrTop}
                    x2={xL}
                    y2={pyrBottom}
                    stroke="var(--line)"
                    strokeWidth="0.9"
                  />
                  <line
                    x1={xR}
                    y1={pyrTop}
                    x2={xR}
                    y2={pyrBottom}
                    stroke="var(--line)"
                    strokeWidth="0.9"
                  />
                  <text
                    x={xL}
                    y={pyrBottom + 13}
                    textAnchor="middle"
                    fontSize="8.8"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {mVal}
                  </text>
                  <text
                    x={xR}
                    y={pyrBottom + 13}
                    textAnchor="middle"
                    fontSize="8.8"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {mVal}
                  </text>
                </g>
              );
            })}

            {/* Faixa sombreada acima da idade de aposentadoria */}
            <rect
              x={pyrCenter - pyrHalfLabelGap - pyrMaxBarW}
              y={pyrTop}
              width={(pyrHalfLabelGap + pyrMaxBarW) * 2}
              height={Math.max(0, retirementLineY - pyrTop)}
              fill="var(--warn)"
              fillOpacity="0.06"
            />

            {/* Barras das 17 faixas etárias */}
            {snap.bands.map((band) => {
              const y = bandY(band.index);
              const mW = scaleMillions(band.maleMillions);
              const fW = scaleMillions(band.femaleMillions);
              const isRetiredBand = band.retiredFraction >= 0.5;
              const maleFill = isRetiredBand
                ? 'var(--chart-2, #b85000)'
                : 'var(--chart-1, #006ba4)';
              const femaleFill = isRetiredBand
                ? 'var(--warn, #9e4d34)'
                : 'var(--chart-4, #9c3a70)';

              return (
                <g key={band.label}>
                  {/* Barra masculina (esquerda) */}
                  <rect
                    x={pyrCenter - pyrHalfLabelGap - mW}
                    y={y}
                    width={Math.max(0.8, mW)}
                    height={barH}
                    rx="1.5"
                    fill={maleFill}
                    fillOpacity={isRetiredBand ? 0.9 : 0.85}
                  />
                  {isRetiredBand && mW > 2 && (
                    <rect
                      x={pyrCenter - pyrHalfLabelGap - mW}
                      y={y}
                      width={mW}
                      height={barH}
                      rx="1.5"
                      fill={`url(#${uid}-ret-hatch)`}
                    />
                  )}

                  {/* Rótulo central da faixa etária */}
                  <text
                    x={pyrCenter}
                    y={y + barH * 0.78}
                    textAnchor="middle"
                    fontSize="8.2"
                    fontWeight={isRetiredBand ? '700' : '500'}
                    fill={isRetiredBand ? 'var(--warn)' : 'var(--muted)'}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {band.label}
                  </text>

                  {/* Barra feminina (direita) */}
                  <rect
                    x={pyrCenter + pyrHalfLabelGap}
                    y={y}
                    width={Math.max(0.8, fW)}
                    height={barH}
                    rx="1.5"
                    fill={femaleFill}
                    fillOpacity={isRetiredBand ? 0.9 : 0.85}
                  />
                  {isRetiredBand && fW > 2 && (
                    <rect
                      x={pyrCenter + pyrHalfLabelGap}
                      y={y}
                      width={fW}
                      height={barH}
                      rx="1.5"
                      fill={`url(#${uid}-ret-hatch)`}
                    />
                  )}
                </g>
              );
            })}

            {/* Linha horizontal de corte da idade de aposentadoria */}
            <line
              x1={pyrCenter - pyrHalfLabelGap - pyrMaxBarW}
              y1={retirementLineY}
              x2={pyrCenter + pyrHalfLabelGap + pyrMaxBarW}
              y2={retirementLineY}
              stroke="var(--warn)"
              strokeWidth="1.4"
              strokeDasharray="4 3"
            />
            <rect
              x={pyrCenter + pyrHalfLabelGap + pyrMaxBarW - 96}
              y={Math.max(pyrTop + 2, retirementLineY - 15)}
              width="95"
              height="13"
              rx="3"
              fill="var(--surface)"
              fillOpacity="0.92"
              stroke="var(--warn)"
              strokeWidth="0.7"
            />
            <text
              x={pyrCenter + pyrHalfLabelGap + pyrMaxBarW - 4}
              y={Math.max(pyrTop + 11.5, retirementLineY - 5.5)}
              textAnchor="end"
              fontSize="8.3"
              fontWeight="700"
              fill="var(--warn)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Corte: {retirementAge}+ anos
            </text>

            {/* Anotação dinâmica da Grande Fome (1959–61) ou Baby Boom (1962–73) */}
            {famineBand !== null && (() => {
              const fy = clamp(bandY(famineBand) + barH * 0.8, pyrTop + 12, pyrBottom - 6);
              return (
                <g>
                  <circle
                    cx={pyrCenter - pyrHalfLabelGap - scaleMillions(snap.bands[famineBand].maleMillions) - 4}
                    cy={bandY(famineBand) + barH / 2}
                    r="2.4"
                    fill="var(--warn)"
                  />
                  <rect
                    x={2}
                    y={fy - 9}
                    width="50"
                    height="12"
                    rx="3"
                    fill="var(--paper)"
                    fillOpacity="0.92"
                  />
                  <text
                    x={5}
                    y={fy}
                    textAnchor="start"
                    fontSize="7.7"
                    fontWeight="700"
                    fill="var(--warn)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    Fome 59–61
                  </text>
                </g>
              );
            })()}

            {boomerBand !== null && boomerBand !== famineBand && (() => {
              const by = clamp(
                bandY(boomerBand) + barH * 0.8,
                Math.max(pyrTop + 26, retirementLineY + 12),
                pyrBottom - 6,
              );
              const tipX = pyrCenter + pyrHalfLabelGap + scaleMillions(snap.bands[boomerBand].femaleMillions);
              return (
                <g>
                  <circle
                    cx={tipX + 4}
                    cy={bandY(boomerBand) + barH / 2}
                    r="2.4"
                    fill="var(--accent)"
                  />
                  <rect
                    x={pyrW - 56}
                    y={by - 9}
                    width="54"
                    height="12"
                    rx="3"
                    fill="var(--paper)"
                    fillOpacity="0.92"
                  />
                  <text
                    x={pyrW - 5}
                    y={by}
                    textAnchor="end"
                    fontSize="7.7"
                    fontWeight="700"
                    fill="var(--accent)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    Boom 62–73
                  </text>
                </g>
              );
            })()}

            {/* Eixo base */}
            <line
              x1={pyrCenter - pyrHalfLabelGap - pyrMaxBarW}
              y1={pyrBottom}
              x2={pyrCenter + pyrHalfLabelGap + pyrMaxBarW}
              y2={pyrBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.2"
            />
            <text
              x={pyrCenter}
              y={pyrBottom + 13}
              textAnchor="middle"
              fontSize="8.8"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              0
            </text>
            <text
              x={pyrCenter}
              y={pyrH - 10}
              textAnchor="middle"
              fontSize="9.1"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              População por faixa etária (milhões) · Razão sexual ao nascer em {year}:{' '}
              {formatPt(snap.birthSexRatio, 1)} M / 100 F
            </text>
          </svg>
        </div>

        {/* Painel ②: Evolução da razão de trabalhadores ativos por idoso (1950–2060) */}
        <div className="cdp-panel">
          <h4 className="cdp-panel-title">
            ② Trabalhadores ativos por idoso (15–{retirementAge - 1} / {retirementAge}+)
          </h4>
          <p className="cdp-panel-sub">
            Trajetória 1950–2060 para aposentadoria aos {retirementAge} anos · Cenários de TFR após 2025.
          </p>
          <svg
            className="cdp-svg"
            viewBox="0 0 392 294"
            role="img"
            aria-label={`Evolução da razão de trabalhadores ativos por idoso de 1950 a 2060 com aposentadoria aos ${retirementAge} anos: em ${year}, a razão é de ${formatPt(snap.workersPerRetiree, 2)} trabalhadores ativos por idoso.`}
          >
            {/* Zona de pressão previdenciária severa (< 2,0 ativos por idoso) */}
            <rect
              x={trLeft}
              y={threshold2Y}
              width={trW}
              height={Math.max(0, trBottom - threshold2Y)}
              fill="var(--warn)"
              fillOpacity="0.08"
            />

            {/* Grade horizontal */}
            {ratioTicks.map((tick) => {
              const ty = mapRatioY(tick);
              return (
                <g key={`rt-${tick}`}>
                  <line
                    x1={trLeft}
                    y1={ty}
                    x2={trRight}
                    y2={ty}
                    stroke="var(--line)"
                    strokeWidth="0.95"
                  />
                  <text
                    x={trLeft - 6}
                    y={ty + 3.5}
                    textAnchor="end"
                    fontSize="9.2"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}:1
                  </text>
                </g>
              );
            })}

            {/* Limiar de 2,0 ativos por idoso */}
            <line
              x1={trLeft}
              y1={threshold2Y}
              x2={trRight}
              y2={threshold2Y}
              stroke="var(--warn)"
              strokeWidth="1.15"
              strokeDasharray="3 3"
              strokeOpacity="0.8"
            />
            <text
              x={trLeft + 5}
              y={threshold2Y - 4}
              fontSize="8.6"
              fontWeight="700"
              fill="var(--warn)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Pressão crítica (&lt; 2,0 : 1)
            </text>

            {/* Divisor vertical 2025 (Histórico vs. Projeção) */}
            <line
              x1={year2025X}
              y1={trTop}
              x2={year2025X}
              y2={trBottom}
              stroke="var(--border-strong)"
              strokeWidth="1"
              strokeDasharray="2 3"
              strokeOpacity="0.65"
            />
            <text
              x={year2025X}
              y={trTop - 8}
              textAnchor="middle"
              fontSize="8.6"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              2025 · Projeções ▶
            </text>

            {/* Eixos */}
            <line
              x1={trLeft}
              y1={trBottom}
              x2={trRight}
              y2={trBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />
            <line
              x1={trLeft}
              y1={trTop}
              x2={trLeft}
              y2={trBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />

            {/* Ticks do eixo X */}
            {[1950, 1975, 2000, 2025, 2050].map((yr) => (
              <text
                key={`tx-${yr}`}
                x={mapYearX(yr)}
                y={trBottom + 15}
                textAnchor="middle"
                fontSize="9.2"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                {yr}
              </text>
            ))}

            {/* Linha de referência da idade padrão (60 anos) quando retirementAge !== 60 */}
            {retirementAge !== 60 && (
              <g>
                <path
                  d={baselineRet60Path}
                  fill="none"
                  stroke="var(--muted)"
                  strokeWidth="1.4"
                  strokeDasharray="2 3"
                  strokeOpacity="0.7"
                />
                <text
                  x={trLeft + 6}
                  y={clamp(mapRatioY(sim.trajectory[12].baselineRet60) + 12, trTop + 14, trBottom - 16)}
                  fontSize="8.4"
                  fontWeight="600"
                  fill="var(--muted)"
                  fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                >
                  Ref. corte 60 anos
                </text>
              </g>
            )}

            {/* Curvas secundárias dos cenários alternativos pós-2025 */}
            {fertilityScenario !== 'low' && (
              <path
                d={lowPost2024Path}
                fill="none"
                stroke="var(--chart-2, #b85000)"
                strokeWidth="1.5"
                strokeDasharray="4 3"
                strokeOpacity="0.75"
              />
            )}
            {fertilityScenario !== 'medium' && (
              <path
                d={mediumPost2024Path}
                fill="none"
                stroke="var(--chart-1, #006ba4)"
                strokeWidth="1.5"
                strokeDasharray="4 3"
                strokeOpacity="0.75"
              />
            )}
            {fertilityScenario !== 'rebound' && (
              <path
                d={reboundPost2024Path}
                fill="none"
                stroke="var(--chart-3, #007556)"
                strokeWidth="1.5"
                strokeDasharray="4 3"
                strokeOpacity="0.75"
              />
            )}

            {/* Curva principal do cenário selecionado */}
            <path
              d={activePath}
              fill="none"
              stroke="var(--accent)"
              strokeWidth="2.6"
              strokeLinejoin="round"
            />

            {/* Rótulos diretos no horizonte 2060 */}
            <text
              x={trRight + 4}
              y={clamp(endReboundY - 4, trTop + 10, trBottom - 16)}
              textAnchor="start"
              fontSize="8.2"
              fontWeight={fertilityScenario === 'rebound' ? '700' : '500'}
              fill={fertilityScenario === 'rebound' ? 'var(--accent)' : 'var(--chart-3, #007556)'}
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              1,7
            </text>
            <text
              x={trRight + 4}
              y={clamp(endLowY + 10, trTop + 22, trBottom - 2)}
              textAnchor="start"
              fontSize="8.2"
              fontWeight={fertilityScenario === 'low' ? '700' : '500'}
              fill={fertilityScenario === 'low' ? 'var(--accent)' : 'var(--chart-2, #b85000)'}
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              1,0
            </text>

            {/* Cursor vertical do ano selecionado */}
            <line
              x1={curYearX}
              y1={trTop}
              x2={curYearX}
              y2={trBottom}
              stroke="var(--accent)"
              strokeWidth="1.25"
              strokeOpacity="0.6"
            />
            <circle
              cx={curYearX}
              cy={curRatioY}
              r="4.6"
              fill="var(--surface)"
              stroke="var(--accent)"
              strokeWidth="2.4"
            />
            <rect
              x={clamp(curYearX - 44, trLeft + 2, trRight - 88)}
              y={clamp(curRatioY - 24, trTop + 2, trBottom - 24)}
              width="88"
              height="16"
              rx="4"
              fill="var(--accent)"
            />
            <text
              x={clamp(curYearX, trLeft + 46, trRight - 44)}
              y={clamp(curRatioY - 12.5, trTop + 13.5, trBottom - 12.5)}
              textAnchor="middle"
              fontSize="8.8"
              fontWeight="700"
              fill="var(--accent-ink, var(--paper))"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {year}: {formatPt(snap.workersPerRetiree, 2)} : 1
            </text>

            {/* Rótulo do eixo Y e nota integrada */}
            <text
              x={13}
              y={(trTop + trBottom) / 2}
              textAnchor="middle"
              fontSize="9.4"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 13 ${(trTop + trBottom) / 2})`}
            >
              Ativos por idoso
            </text>
            <text
              x={(trLeft + trRight) / 2}
              y={268}
              textAnchor="middle"
              fontSize="9.1"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Em 2050 ({fertilityScenario === 'low' ? 'TFR 1,0' : fertilityScenario === 'medium' ? 'TFR 1,2' : 'TFR 1,7'}):{' '}
              {formatPt(
                computeRatioFromTable(SCENARIO_CACHES[fertilityScenario].get(2050)!, retirementAge),
                2,
              )}{' '}
              ativos/idoso (corte {retirementAge}a)
            </text>
            <text
              x={(trLeft + trRight) / 2}
              y={284}
              textAnchor="middle"
              fontSize="8.6"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Calibração estilizada por coortes anuais · Ref.: UN DESA WPP 2024
            </text>
          </svg>
        </div>
      </div>

      <div className="cdp-diagnosis" aria-live="polite">
        <div className="cdp-diagnosis-tag">Diagnóstico demográfico · {sim.phaseLabel}</div>
        <p>{sim.diagnosis}</p>
      </div>
    </div>
  );
}

export const chinaDemographicPyramidLabWidget: WidgetDefinition<ChinaDemographicPyramidProps> = {
  id: 'china-demographic-pyramid-lab',
  bookSlug: 'china-moderna',
  kind: 'interactive_lab',
  title: 'Pirâmide etária da China, fecundidade e reforma da aposentadoria (1950–2060)',
  propsSchema: chinaDemographicPyramidPropsSchema,
  defaultProps: CHINA_DEMOGRAPHIC_PYRAMID_DEFAULT_PROPS,
  Component: ChinaDemographicPyramidLabComponent,
};

export default chinaDemographicPyramidLabWidget;
