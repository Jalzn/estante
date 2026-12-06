import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const brazilFertilityScenarioSchema = z.enum(['low', 'ibge_base', 'recovery']);
export type BrazilFertilityScenario = z.infer<typeof brazilFertilityScenarioSchema>;

export const brazilDemographicPensionPropsSchema = z
  .object({
    year: z.number().int().min(1980).max(2070).default(2025),
    fertilityScenario: brazilFertilityScenarioSchema.default('ibge_base'),
    effectiveRetirementAge: z.number().int().min(55).max(68).default(62),
    formalityRatePct: z.number().min(45).max(85).default(61),
  })
  .strict();

export type BrazilDemographicPensionProps = z.infer<typeof brazilDemographicPensionPropsSchema>;

export const BRAZIL_DEMOGRAPHIC_PENSION_DEFAULT_PROPS: BrazilDemographicPensionProps = {
  year: 2025,
  fertilityScenario: 'ibge_base',
  effectiveRetirementAge: 62,
  formalityRatePct: 61,
};

export interface DemographicPreset {
  id: string;
  label: string;
  params: BrazilDemographicPensionProps;
}

export const BRAZIL_DEMOGRAPHIC_PRESETS: readonly DemographicPreset[] = [
  {
    id: '1980-jovem',
    label: '1980 · Base jovem',
    params: {
      year: 1980,
      fertilityScenario: 'ibge_base',
      effectiveRetirementAge: 58,
      formalityRatePct: 50,
    },
  },
  {
    id: '2025-fim-bonus',
    label: '2025 · Fim do bônus',
    params: {
      year: 2025,
      fertilityScenario: 'ibge_base',
      effectiveRetirementAge: 62,
      formalityRatePct: 61,
    },
  },
  {
    id: '2041-pico',
    label: '2041 · Pico populacional',
    params: {
      year: 2041,
      fertilityScenario: 'ibge_base',
      effectiveRetirementAge: 62,
      formalityRatePct: 61,
    },
  },
  {
    id: '2070-base',
    label: '2070 · Envelhecido',
    params: {
      year: 2070,
      fertilityScenario: 'ibge_base',
      effectiveRetirementAge: 62,
      formalityRatePct: 61,
    },
  },
  {
    id: '2070-reformas',
    label: '2070 · Com reformas',
    params: {
      year: 2070,
      fertilityScenario: 'ibge_base',
      effectiveRetirementAge: 66,
      formalityRatePct: 76,
    },
  },
] as const;

export const FERTILITY_SCENARIO_OPTIONS: readonly {
  id: BrazilFertilityScenario;
  label: string;
  tfr2070Label: string;
}[] = [
  { id: 'low', label: 'Fecundidade baixa', tfr2070Label: '1,25 filhos' },
  { id: 'ibge_base', label: 'Base IBGE (2024)', tfr2070Label: '1,50 filhos' },
  { id: 'recovery', label: 'Recuperação moderada', tfr2070Label: '1,85 filhos' },
] as const;

export interface AgeCohortBar {
  index: number;
  label: string;
  minAge: number;
  maxAge: number;
  group: 'youth' | 'working' | 'elderly';
  totalPct: number;
  malePct: number;
  femalePct: number;
}

export interface DemographicYearPoint {
  year: number;
  populationMillions: number;
  youthPct: number;
  workingPct: number;
  elderlyPct: number;
  medianAge: number;
  oldAgeDependencyPct: number;
  contributorsPerBeneficiary: number;
  pensionSpendingGdpPct: number;
  baselinePensionGdpPct: number;
}

export interface BrazilDemographicSnapshot extends DemographicYearPoint {
  cohorts: AgeCohortBar[];
  peakYear: number;
  peakPopulationMillions: number;
  regimeTag: string;
  diagnosis: string;
}

interface AnchorYearData {
  year: number;
  popMillions: number;
  // 16 faixas quinquenais (0–4 até 75+), soma exata = 100%
  shares: readonly number[];
}

const COHORT_LABELS: readonly string[] = [
  '0–4',
  '5–9',
  '10–14',
  '15–19',
  '20–24',
  '25–29',
  '30–34',
  '35–39',
  '40–44',
  '45–49',
  '50–54',
  '55–59',
  '60–64',
  '65–69',
  '70–74',
  '75+',
];

// Proporção masculina por faixa etária (ligeiro superávit masculino ao nascer, inversão por sobrevida feminina após 55 anos)
const MALE_SHARE_BY_COHORT: readonly number[] = [
  0.511, 0.511, 0.51, 0.508, 0.505, 0.501, 0.497, 0.493, 0.489, 0.484, 0.478, 0.471, 0.462,
  0.451, 0.438, 0.405,
];

// Âncoras calibradas ao IBGE (Censo 2022: 203,1 mi e mediana 35,0; pico 220,4 mi em 2041; 199,2 mi e mediana 48,4 em 2070)
const IBGE_ANCHORS: readonly AnchorYearData[] = [
  {
    year: 1980,
    popMillions: 119.0,
    shares: [13.8, 12.4, 12.0, 11.4, 9.7, 8.0, 6.5, 5.4, 4.7, 4.0, 3.4, 2.7, 2.0, 1.6, 1.1, 1.3],
  },
  {
    year: 2000,
    popMillions: 169.8,
    shares: [9.6, 9.8, 10.2, 10.6, 9.5, 8.2, 7.7, 7.2, 6.2, 5.1, 4.2, 3.2, 2.7, 2.1, 1.6, 2.1],
  },
  {
    year: 2010,
    popMillions: 190.8,
    shares: [7.2, 7.9, 9.0, 8.9, 9.0, 9.0, 8.3, 7.3, 6.8, 6.2, 5.3, 4.3, 3.4, 2.5, 2.0, 2.9],
  },
  {
    year: 2022,
    popMillions: 203.1,
    shares: [6.3, 6.7, 6.8, 7.0, 7.5, 7.8, 7.9, 7.9, 7.6, 6.7, 6.2, 5.8, 4.9, 3.9, 2.9, 4.1],
  },
  {
    year: 2030,
    popMillions: 215.4,
    shares: [5.5, 5.9, 6.2, 6.4, 6.6, 7.1, 7.5, 7.6, 7.6, 7.4, 6.6, 5.9, 5.4, 4.7, 3.7, 5.9],
  },
  {
    year: 2041,
    popMillions: 220.4,
    shares: [4.8, 5.1, 5.4, 5.7, 6.0, 6.2, 6.6, 6.9, 7.2, 7.3, 7.3, 7.0, 6.2, 5.4, 4.5, 8.4],
  },
  {
    year: 2050,
    popMillions: 217.6,
    shares: [4.5, 4.7, 5.0, 5.3, 5.6, 5.9, 6.2, 6.5, 6.8, 7.0, 7.2, 7.1, 6.8, 6.2, 5.2, 10.0],
  },
  {
    year: 2060,
    popMillions: 209.6,
    shares: [4.3, 4.5, 4.7, 5.0, 5.3, 5.6, 5.9, 6.2, 6.5, 6.7, 6.9, 7.0, 6.9, 6.6, 5.9, 12.0],
  },
  {
    year: 2070,
    popMillions: 199.2,
    shares: [4.1, 4.3, 4.5, 4.7, 5.0, 5.3, 5.6, 5.9, 6.2, 6.5, 6.7, 6.8, 6.7, 6.7, 6.4, 14.6],
  },
];

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function formatPt(value: number, digits = 1): string {
  return value.toFixed(digits).replace('.', ',');
}

function interpolateIbgeBase(year: number): { popMillions: number; shares: number[] } {
  const safeYear = clamp(year, 1980, 2070);
  let idx = 0;
  while (idx < IBGE_ANCHORS.length - 2 && IBGE_ANCHORS[idx + 1].year < safeYear) {
    idx += 1;
  }
  const a0 = IBGE_ANCHORS[idx];
  const a1 = IBGE_ANCHORS[idx + 1];
  const span = Math.max(1, a1.year - a0.year);
  const t = clamp((safeYear - a0.year) / span, 0, 1);

  const popMillions = a0.popMillions + t * (a1.popMillions - a0.popMillions);
  const shares = a0.shares.map((s0, k) => s0 + t * (a1.shares[k] - s0));
  return { popMillions, shares };
}

/**
 * Aplica desvios pós-2022 sobre coortes nascidas após 2022 conforme o cenário de fecundidade.
 */
function applyFertilityScenario(
  year: number,
  scenario: BrazilFertilityScenario,
): { popMillions: number; shares: number[] } {
  const base = interpolateIbgeBase(year);
  if (year <= 2022 || scenario === 'ibge_base') {
    return base;
  }

  const yearsSince2022 = year - 2022;
  const fertilityFactor = scenario === 'low' ? 0.81 : 1.24;

  const absCohorts = base.shares.map((sharePct, idx) => {
    const absPop = (base.popMillions * sharePct) / 100;
    const minAge = idx * 5;
    const maxAge = idx === 15 ? 90 : minAge + 5;
    if (minAge >= yearsSince2022) {
      // Coorte já nascida em 2022 não se altera pela fecundidade posterior
      return absPop;
    }
    const postFraction = clamp((yearsSince2022 - minAge) / Math.max(1, maxAge - minAge), 0, 1);
    const mult = 1 + postFraction * (fertilityFactor - 1);
    return absPop * mult;
  });

  const totalPop = absCohorts.reduce((acc, v) => acc + v, 0);
  const shares = absCohorts.map((v) => (v / Math.max(1e-9, totalPop)) * 100);
  return { popMillions: totalPop, shares };
}

function shareAtOrAboveAge(sharesPct: readonly number[], targetAge: number): number {
  let sum = 0;
  for (let i = 0; i < 16; i += 1) {
    const low = i * 5;
    const high = i === 15 ? 90 : low + 5;
    if (high <= targetAge) {
      continue;
    }
    if (low >= targetAge) {
      sum += sharesPct[i];
    } else {
      const frac = (high - targetAge) / (high - low);
      sum += sharesPct[i] * frac;
    }
  }
  return sum / 100;
}

function shareBetweenAges(sharesPct: readonly number[], minAge: number, maxAge: number): number {
  return Math.max(
    0.01,
    shareAtOrAboveAge(sharesPct, minAge) - shareAtOrAboveAge(sharesPct, maxAge),
  );
}

function computeMedianAge(sharesPct: readonly number[]): number {
  let cum = 0;
  for (let i = 0; i < 16; i += 1) {
    const prev = cum;
    cum += sharesPct[i];
    if (cum >= 50) {
      const width = i === 15 ? 15 : 5;
      return i * 5 + ((50 - prev) / Math.max(1e-9, sharesPct[i])) * width;
    }
  }
  return 50;
}

function computePensionMetrics(
  sharesPct: readonly number[],
  effectiveRetirementAge: number,
  formalityRatePct: number,
): { contributorsPerBeneficiary: number; pensionSpendingGdpPct: number } {
  const formality = clamp(formalityRatePct, 45, 85) / 100;
  const retireAge = clamp(effectiveRetirementAge, 55, 68);

  const elderlyEligible = shareAtOrAboveAge(sharesPct, retireAge);
  const beneficiaryPopShare = elderlyEligible * 0.86 + 0.024;

  const workingPopShare = shareBetweenAges(sharesPct, 18, retireAge);
  const participation = 0.72 + Math.max(0, retireAge - 62) * 0.004;
  const contributorPopShare = workingPopShare * participation * formality;

  const contributorsPerBeneficiary = contributorPopShare / Math.max(0.01, beneficiaryPopShare);

  // Formalização maior amplia produtividade média e base contributiva do PIB
  const effectiveLaborOutputShare = workingPopShare * participation * (0.82 + 0.3 * formality);
  const effectiveReplacement = 0.355;
  const pensionSpendingGdpPct = clamp(
    (beneficiaryPopShare / Math.max(0.15, effectiveLaborOutputShare)) * effectiveReplacement * 100,
    3.0,
    32.0,
  );

  return { contributorsPerBeneficiary, pensionSpendingGdpPct };
}

function evaluateYearPoint(
  year: number,
  fertilityScenario: BrazilFertilityScenario,
  effectiveRetirementAge: number,
  formalityRatePct: number,
): { point: DemographicYearPoint; shares: number[] } {
  const { popMillions, shares } = applyFertilityScenario(year, fertilityScenario);
  const youthPct = shares.slice(0, 3).reduce((acc, v) => acc + v, 0);
  const workingPct = shares.slice(3, 13).reduce((acc, v) => acc + v, 0);
  const elderlyPct = shares.slice(13).reduce((acc, v) => acc + v, 0);
  const medianAge = computeMedianAge(shares);
  const oldAgeDependencyPct = (elderlyPct / Math.max(1, workingPct)) * 100;

  const activePension = computePensionMetrics(shares, effectiveRetirementAge, formalityRatePct);
  const basePension = computePensionMetrics(shares, 62, 61);

  return {
    shares,
    point: {
      year,
      populationMillions: popMillions,
      youthPct,
      workingPct,
      elderlyPct,
      medianAge,
      oldAgeDependencyPct,
      contributorsPerBeneficiary: activePension.contributorsPerBeneficiary,
      pensionSpendingGdpPct: activePension.pensionSpendingGdpPct,
      baselinePensionGdpPct: basePension.pensionSpendingGdpPct,
    },
  };
}

export function simulateBrazilDemographics(
  params: BrazilDemographicPensionProps,
): { snapshot: BrazilDemographicSnapshot; series: DemographicYearPoint[] } {
  const safeYear = Math.round(clamp(params.year, 1980, 2070));
  const safeAge = Math.round(clamp(params.effectiveRetirementAge, 55, 68));
  const safeFormality = clamp(params.formalityRatePct, 45, 85);

  const series: DemographicYearPoint[] = [];
  let peakYear = 2041;
  let peakPopulationMillions = 0;

  for (let yr = 1980; yr <= 2070; yr += 2) {
    const { point } = evaluateYearPoint(yr, params.fertilityScenario, safeAge, safeFormality);
    series.push(point);
    if (point.populationMillions > peakPopulationMillions) {
      peakPopulationMillions = point.populationMillions;
      peakYear = yr;
    }
  }
  // Garante captura exata de 2041 na detecção do pico
  const pt2041 = evaluateYearPoint(2041, params.fertilityScenario, safeAge, safeFormality).point;
  if (pt2041.populationMillions >= peakPopulationMillions) {
    peakPopulationMillions = pt2041.populationMillions;
    peakYear = 2041;
  }

  const currentEval = evaluateYearPoint(safeYear, params.fertilityScenario, safeAge, safeFormality);
  const cohorts: AgeCohortBar[] = currentEval.shares.map((totalPct, idx) => {
    const maleShare = MALE_SHARE_BY_COHORT[idx];
    const minAge = idx * 5;
    const maxAge = idx === 15 ? 90 : minAge + 4;
    const group: AgeCohortBar['group'] = idx < 3 ? 'youth' : idx < 13 ? 'working' : 'elderly';
    return {
      index: idx,
      label: COHORT_LABELS[idx],
      minAge,
      maxAge,
      group,
      totalPct,
      malePct: totalPct * maleShare,
      femalePct: totalPct * (1 - maleShare),
    };
  });

  let regimeTag: string;
  let diagnosis: string;
  const pt = currentEval.point;

  if (safeYear <= 2005) {
    regimeTag = 'Pirâmide jovem e abertura do bônus demográfico';
    diagnosis =
      'Com base larga de crianças e jovens e poucos idosos acima de 65 anos, a razão de dependência idosa permanece abaixo de 10%. O desafio prioritário dessa fase é escolarizar e absorver produtivamente grandes coortes entrando no mercado de trabalho.';
  } else if (safeYear <= 2032) {
    regimeTag = 'Encerramento da janela do bônus demográfico';
    diagnosis =
      'A parcela da População em Idade Ativa (15–64 anos) atinge seu máximo histórico próximo de 69% e começa a recuar. A idade mediana salta de 35 anos no Censo 2022 para quase 40 anos no fim da década, elevando gradualmente o custo fiscal da previdência.';
  } else if (pt.pensionSpendingGdpPct >= 17.5) {
    regimeTag = 'Alta pressão previdenciária em sociedade envelhecida';
    diagnosis =
      'Com o estreitamento rápido da base e a expansão do topo (65+ anos), a razão contribuintes/beneficiário cai para perto de 1 para 1 e o gasto previdenciário estilizado ultrapassa 17% do PIB. Testar idades efetivas mais altas (65–66 anos) e maior formalização mostra quanto espaço fiscal pode ser recuperado.';
  } else if (safeAge >= 65 && safeFormality >= 70 && safeYear >= 2040) {
    regimeTag = 'Envelhecimento absorvido por reformas e formalização';
    diagnosis =
      'Mesmo em um Brasil com idade mediana acima de 42 anos, a combinação de aposentadoria efetiva mais tardia com ampliação do mercado formal preserva a relação contribuintes/beneficiário e contém em vários pontos percentuais do PIB a trajetória estilizada do gasto previdenciário.';
  } else {
    regimeTag = 'Transição acelerada rumo ao pico e declínio populacional';
    diagnosis =
      'Após o pico populacional em torno de 220,4 milhões em 2041 (projeção base do IBGE), o Brasil passa a encolher em população total enquanto o grupo de 65+ anos se aproxima de um terço dos habitantes — tornando produtividade, educação e formalização indispensáveis para sustentar o pacto intergeracional.';
  }

  return {
    series,
    snapshot: {
      ...pt,
      cohorts,
      peakYear,
      peakPopulationMillions,
      regimeTag,
      diagnosis,
    },
  };
}

function isPresetActive(
  current: BrazilDemographicPensionProps,
  preset: BrazilDemographicPensionProps,
): boolean {
  return (
    current.year === preset.year &&
    current.fertilityScenario === preset.fertilityScenario &&
    current.effectiveRetirementAge === preset.effectiveRetirementAge &&
    Math.abs(current.formalityRatePct - preset.formalityRatePct) < 0.5
  );
}

function BrazilDemographicPensionLabComponent(props: BrazilDemographicPensionProps) {
  const uid = useId();
  const [year, setYear] = useState<number>(props.year);
  const [fertilityScenario, setFertilityScenario] = useState<BrazilFertilityScenario>(
    props.fertilityScenario,
  );
  const [effectiveRetirementAge, setEffectiveRetirementAge] = useState<number>(
    props.effectiveRetirementAge,
  );
  const [formalityRatePct, setFormalityRatePct] = useState<number>(props.formalityRatePct);

  useEffect(() => {
    setYear(props.year);
  }, [props.year]);

  useEffect(() => {
    setFertilityScenario(props.fertilityScenario);
  }, [props.fertilityScenario]);

  useEffect(() => {
    setEffectiveRetirementAge(props.effectiveRetirementAge);
  }, [props.effectiveRetirementAge]);

  useEffect(() => {
    setFormalityRatePct(props.formalityRatePct);
  }, [props.formalityRatePct]);

  const currentParams = useMemo<BrazilDemographicPensionProps>(
    () => ({
      year,
      fertilityScenario,
      effectiveRetirementAge,
      formalityRatePct,
    }),
    [year, fertilityScenario, effectiveRetirementAge, formalityRatePct],
  );

  const { snapshot, series } = useMemo(
    () => simulateBrazilDemographics(currentParams),
    [currentParams],
  );

  const applyPreset = (preset: DemographicPreset) => {
    setYear(preset.params.year);
    setFertilityScenario(preset.params.fertilityScenario);
    setEffectiveRetirementAge(preset.params.effectiveRetirementAge);
    setFormalityRatePct(preset.params.formalityRatePct);
  };

  const handleReset = () => {
    setYear(props.year);
    setFertilityScenario(props.fertilityScenario);
    setEffectiveRetirementAge(props.effectiveRetirementAge);
    setFormalityRatePct(props.formalityRatePct);
  };

  // --- Geometria Painel ①: Pirâmide etária (16 faixas quinquenais) ---
  const pCenterLeft = 158;
  const pCenterRight = 202;
  const pHalfW = 138;
  const pTop = 22;
  const pRowH = 12.2;
  const pBottom = pTop + 16 * pRowH;
  const maxHalfPct = 9.0; // Escala fixa para evidenciar encolhimento da base e alargamento do topo

  const mapHalfBar = (pct: number) => (clamp(pct, 0, maxHalfPct) / maxHalfPct) * pHalfW;
  const cohortY = (idx: number) => pBottom - (idx + 1) * pRowH;

  // Linha horizontal marcando a idade efetiva de aposentadoria na pirâmide
  const retireCohortPos = clamp(effectiveRetirementAge / 5, 0, 15.6);
  const retireLineY = pBottom - retireCohortPos * pRowH;

  // --- Geometria Painel ②: Subpainel Superior (RDI 1980–2070) + Subpainel Inferior (Previdência % PIB) ---
  const cLeft = 40;
  const cRight = 344;
  const cW = cRight - cLeft;
  const mapCX = (yr: number) => cLeft + ((clamp(yr, 1980, 2070) - 1980) / 90) * cW;

  // Subpainel RDI
  const rTop = 20;
  const rBottom = 104;
  const rH = rBottom - rTop;
  const maxRdi = Math.max(60, Math.ceil(Math.max(...series.map((s) => s.oldAgeDependencyPct)) / 10) * 10);
  const mapRY = (rdi: number) => rBottom - (clamp(rdi, 0, maxRdi) / maxRdi) * rH;

  const rdiPath = series
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${mapCX(pt.year).toFixed(1)} ${mapRY(pt.oldAgeDependencyPct).toFixed(1)}`)
    .join(' ');

  // Subpainel Previdência (% PIB)
  const gTop = 144;
  const gBottom = 226;
  const gH = gBottom - gTop;
  const peakGdp = Math.max(
    ...series.map((s) => Math.max(s.pensionSpendingGdpPct, s.baselinePensionGdpPct)),
  );
  const maxGdp = Math.max(30, Math.ceil((peakGdp + 6) / 10) * 10);
  const mapGY = (pct: number) => gBottom - (clamp(pct, 0, maxGdp) / maxGdp) * gH;

  const pensionActivePath = series
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${mapCX(pt.year).toFixed(1)} ${mapGY(pt.pensionSpendingGdpPct).toFixed(1)}`)
    .join(' ');
  const pensionBasePath = series
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${mapCX(pt.year).toFixed(1)} ${mapGY(pt.baselinePensionGdpPct).toFixed(1)}`)
    .join(' ');

  const curCX = mapCX(year);
  const curRY = mapRY(snapshot.oldAgeDependencyPct);
  const curGY = mapGY(snapshot.pensionSpendingGdpPct);

  const cohortColor = (group: AgeCohortBar['group']) => {
    if (group === 'youth') return 'var(--chart-1, #006ba4)';
    if (group === 'working') return 'var(--chart-3, #007556)';
    return 'var(--chart-2, #b85000)';
  };

  return (
    <div
      className="bdp-root"
      role="region"
      aria-label="Laboratório interativo de transição demográfica e previdência no Brasil de 1980 a 2070"
    >
      <style>{`
        .bdp-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .bdp-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .bdp-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.38rem;
        }
        .bdp-btn {
          min-height: 36px;
          padding: 0.32rem 0.65rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 0.78rem;
          font-weight: 600;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .bdp-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .bdp-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .bdp-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .bdp-btn--reset:hover {
          color: var(--ink);
        }
        .bdp-btn:focus-visible,
        .bdp-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .bdp-scenario-row {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding: 0.65rem 0;
          border-bottom: 1px solid var(--line);
        }
        .bdp-scenario-label {
          font-size: 0.79rem;
          font-weight: 600;
          color: var(--ink);
        }
        .bdp-segmented {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
        }
        .bdp-controls-grid {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.8rem 1.15rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .bdp-control {
          min-width: 0;
        }
        .bdp-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.2rem;
        }
        .bdp-label {
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--ink);
        }
        .bdp-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.08rem 0.44rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .bdp-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .bdp-control-hint {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.3;
        }
        .bdp-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.5rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .bdp-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.55rem 0.65rem;
          min-width: 0;
        }
        .bdp-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .bdp-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.02rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .bdp-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .bdp-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .bdp-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.15rem;
          line-height: 1.25;
        }
        .bdp-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .bdp-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.65rem 0.7rem 0.55rem;
          min-width: 0;
        }
        .bdp-panel-title {
          font-size: 0.78rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.16rem;
          line-height: 1.3;
        }
        .bdp-panel-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin: 0 0 0.3rem;
          line-height: 1.3;
        }
        .bdp-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.75rem;
          margin: 0.2rem 0 0.32rem;
          font-size: 0.69rem;
          color: var(--muted);
        }
        .bdp-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.3rem;
          white-space: nowrap;
        }
        .bdp-swatch {
          width: 10px;
          height: 10px;
          border-radius: 2px;
          flex-shrink: 0;
          display: inline-block;
        }
        .bdp-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .bdp-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.65rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .bdp-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.2rem;
        }
        .bdp-diagnosis p {
          margin: 0;
        }
        @media (max-width: 780px) {
          .bdp-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.7rem;
          }
          .bdp-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .bdp-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .bdp-btn {
            min-height: 44px;
            padding: 0.45rem 0.75rem;
          }
          .bdp-range {
            height: 36px;
          }
        }
      `}</style>

      <div className="bdp-header">
        <div className="bdp-presets" role="group" aria-label="Marcos demográficos do Brasil">
          {BRAZIL_DEMOGRAPHIC_PRESETS.map((preset) => {
            const active = isPresetActive(currentParams, preset.params);
            return (
              <button
                key={preset.id}
                type="button"
                className="bdp-btn"
                data-active={active}
                aria-pressed={active}
                onClick={() => applyPreset(preset)}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
        <button type="button" className="bdp-btn bdp-btn--reset" onClick={handleReset}>
          Resetar
        </button>
      </div>

      <div className="bdp-scenario-row">
        <span className="bdp-scenario-label">Trajetória de fecundidade pós-2022:</span>
        <div className="bdp-segmented" role="group" aria-label="Cenário de fecundidade">
          {FERTILITY_SCENARIO_OPTIONS.map((opt) => {
            const active = fertilityScenario === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                className="bdp-btn"
                data-active={active}
                aria-pressed={active}
                onClick={() => setFertilityScenario(opt.id)}
              >
                {opt.label} ({opt.tfr2070Label})
              </button>
            );
          })}
        </div>
      </div>

      <div className="bdp-controls-grid">
        <div className="bdp-control">
          <div className="bdp-control-top">
            <label className="bdp-label" htmlFor={`${uid}-year`}>
              Ano selecionado
            </label>
            <span className="bdp-pill">{year}</span>
          </div>
          <input
            id={`${uid}-year`}
            className="bdp-range"
            type="range"
            min={1980}
            max={2070}
            step={1}
            value={year}
            onChange={(e) => setYear(Number(e.target.value))}
          />
          <div className="bdp-control-hint">
            Calibrado ao IBGE (Censo 2022: 203,1 mi; pico em {snapshot.peakYear}: {formatPt(snapshot.peakPopulationMillions, 1)} mi).
          </div>
        </div>

        <div className="bdp-control">
          <div className="bdp-control-top">
            <label className="bdp-label" htmlFor={`${uid}-retire`}>
              Idade efetiva de aposentadoria
            </label>
            <span className="bdp-pill">{effectiveRetirementAge} anos</span>
          </div>
          <input
            id={`${uid}-retire`}
            className="bdp-range"
            type="range"
            min={55}
            max={68}
            step={1}
            value={effectiveRetirementAge}
            onChange={(e) => setEffectiveRetirementAge(Number(e.target.value))}
          />
          <div className="bdp-control-hint">
            Desloca o corte entre contribuintes ativos e beneficiários na pirâmide etária.
          </div>
        </div>

        <div className="bdp-control">
          <div className="bdp-control-top">
            <label className="bdp-label" htmlFor={`${uid}-formality`}>
              Taxa de formalização
            </label>
            <span className="bdp-pill">{formatPt(formalityRatePct, 0)}%</span>
          </div>
          <input
            id={`${uid}-formality`}
            className="bdp-range"
            type="range"
            min={45}
            max={85}
            step={1}
            value={formalityRatePct}
            onChange={(e) => setFormalityRatePct(Number(e.target.value))}
          />
          <div className="bdp-control-hint">
            Parcela dos ocupados contribuindo regularmente para a previdência (Brasil ~61%).
          </div>
        </div>
      </div>

      <div className="bdp-metrics" aria-live="polite">
        <div className="bdp-metric">
          <div className="bdp-metric-label">População e idade mediana</div>
          <div className="bdp-metric-value">{formatPt(snapshot.populationMillions, 1)} mi</div>
          <div className="bdp-metric-sub">
            Idade mediana: {formatPt(snapshot.medianAge, 1)} anos
          </div>
        </div>

        <div className="bdp-metric">
          <div className="bdp-metric-label">Razão de dependência idosa</div>
          <div
            className="bdp-metric-value"
            data-tone={
              snapshot.oldAgeDependencyPct >= 35
                ? 'warn'
                : snapshot.oldAgeDependencyPct <= 16
                  ? 'ok'
                  : undefined
            }
          >
            {formatPt(snapshot.oldAgeDependencyPct, 1)}%
          </div>
          <div className="bdp-metric-sub">
            65+: {formatPt(snapshot.elderlyPct, 1)}% · 15–64: {formatPt(snapshot.workingPct, 1)}%
          </div>
        </div>

        <div className="bdp-metric">
          <div className="bdp-metric-label">Contribuintes / beneficiário</div>
          <div
            className="bdp-metric-value"
            data-tone={
              snapshot.contributorsPerBeneficiary < 1.2
                ? 'warn'
                : snapshot.contributorsPerBeneficiary >= 2.0
                  ? 'ok'
                  : undefined
            }
          >
            {formatPt(snapshot.contributorsPerBeneficiary, 2)}×
          </div>
          <div className="bdp-metric-sub">
            Corte {effectiveRetirementAge} anos · formalidade {formatPt(formalityRatePct, 0)}%
          </div>
        </div>

        <div className="bdp-metric">
          <div className="bdp-metric-label">Pressão previdenciária estilizada</div>
          <div
            className="bdp-metric-value"
            data-tone={
              snapshot.pensionSpendingGdpPct >= 16.5
                ? 'warn'
                : snapshot.pensionSpendingGdpPct <= 12.0
                  ? 'ok'
                  : undefined
            }
          >
            {formatPt(snapshot.pensionSpendingGdpPct, 1)}% PIB
          </div>
          <div className="bdp-metric-sub">
            Sem reforma (62a / 61%): {formatPt(snapshot.baselinePensionGdpPct, 1)}% PIB
          </div>
        </div>
      </div>

      <div className="bdp-viz-grid">
        {/* Painel ①: Pirâmide etária interativa */}
        <div className="bdp-panel">
          <h4 className="bdp-panel-title">① Pirâmide etária do Brasil em {year}</h4>
          <p className="bdp-panel-sub">
            Fatia da população total por sexo e faixa quinquenal (escala fixa 0–9% por lado).
          </p>
          <div className="bdp-legend">
            <span className="bdp-legend-item">
              <span className="bdp-swatch" style={{ background: 'var(--chart-1, #006ba4)' }} />
              0–14 ({formatPt(snapshot.youthPct, 1)}%)
            </span>
            <span className="bdp-legend-item">
              <span className="bdp-swatch" style={{ background: 'var(--chart-3, #007556)' }} />
              15–64 ({formatPt(snapshot.workingPct, 1)}%)
            </span>
            <span className="bdp-legend-item">
              <span className="bdp-swatch" style={{ background: 'var(--chart-2, #b85000)' }} />
              65+ ({formatPt(snapshot.elderlyPct, 1)}%)
            </span>
          </div>
          <svg
            className="bdp-svg"
            viewBox="0 0 360 246"
            role="img"
            aria-label={`Pirâmide etária do Brasil em ${year}: população de ${formatPt(snapshot.populationMillions, 1)} milhões, idade mediana de ${formatPt(snapshot.medianAge, 1)} anos, jovens de 0 a 14 anos representam ${formatPt(snapshot.youthPct, 1)} por cento, adultos de 15 a 64 anos representam ${formatPt(snapshot.workingPct, 1)} por cento e idosos com 65 anos ou mais representam ${formatPt(snapshot.elderlyPct, 1)} por cento.`}
          >
            <title>Pirâmide etária do Brasil em {year} por faixa quinquenal</title>

            {/* Cabeçalhos Homens / Mulheres */}
            <text
              x={pCenterLeft - 8}
              y="13"
              textAnchor="end"
              fontSize="9.2"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Homens (%)
            </text>
            <text
              x={(pCenterLeft + pCenterRight) / 2}
              y="13"
              textAnchor="middle"
              fontSize="8.6"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Idade
            </text>
            <text
              x={pCenterRight + 8}
              y="13"
              textAnchor="start"
              fontSize="9.2"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Mulheres (%)
            </text>

            {/* Grade vertical simétrica */}
            {[0, 3, 6, 9].map((pct) => {
              const offset = mapHalfBar(pct);
              const lx = pCenterLeft - offset;
              const rx = pCenterRight + offset;
              return (
                <g key={`pg-${pct}`}>
                  <line
                    x1={lx}
                    y1={pTop}
                    x2={lx}
                    y2={pBottom}
                    stroke={pct === 0 ? 'var(--border-strong)' : 'var(--line)'}
                    strokeWidth={pct === 0 ? '1.1' : '1'}
                  />
                  <line
                    x1={rx}
                    y1={pTop}
                    x2={rx}
                    y2={pBottom}
                    stroke={pct === 0 ? 'var(--border-strong)' : 'var(--line)'}
                    strokeWidth={pct === 0 ? '1.1' : '1'}
                  />
                  <text
                    x={lx}
                    y={pBottom + 13}
                    textAnchor="middle"
                    fontSize="8.6"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {pct}%
                  </text>
                  {pct > 0 && (
                    <text
                      x={rx}
                      y={pBottom + 13}
                      textAnchor="middle"
                      fontSize="8.6"
                      fill="var(--muted)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      {pct}%
                    </text>
                  )}
                </g>
              );
            })}

            {/* Barras das 16 coortes */}
            {snapshot.cohorts.map((cohort) => {
              const y = cohortY(cohort.index);
              const mW = mapHalfBar(cohort.malePct);
              const fW = mapHalfBar(cohort.femalePct);
              const fill = cohortColor(cohort.group);
              return (
                <g key={cohort.label}>
                  <rect
                    x={pCenterLeft - mW}
                    y={y + 1.2}
                    width={mW}
                    height={pRowH - 2.4}
                    rx="1.5"
                    fill={fill}
                    fillOpacity="0.86"
                  />
                  <rect
                    x={pCenterRight}
                    y={y + 1.2}
                    width={fW}
                    height={pRowH - 2.4}
                    rx="1.5"
                    fill={fill}
                    fillOpacity="0.72"
                  />
                  <text
                    x={(pCenterLeft + pCenterRight) / 2}
                    y={y + pRowH - 2.8}
                    textAnchor="middle"
                    fontSize="7.8"
                    fontWeight={cohort.index === 13 || cohort.index === 3 ? '700' : '500'}
                    fill="var(--ink)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {cohort.label}
                  </text>
                </g>
              );
            })}

            {/* Linha de corte da idade efetiva de aposentadoria */}
            <line
              x1={pCenterLeft - pHalfW}
              y1={retireLineY}
              x2={pCenterRight + pHalfW}
              y2={retireLineY}
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth="1.6"
              strokeDasharray="4 2.5"
            />
            <text
              x={pCenterRight + pHalfW}
              y={Math.max(pTop + 9, retireLineY - 3.5)}
              textAnchor="end"
              fontSize="8.4"
              fontWeight="700"
              fill="var(--chart-4, #9c3a70)"
              stroke="var(--surface)"
              strokeWidth="2.8"
              paintOrder="stroke"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Aposentadoria ({effectiveRetirementAge}a)
            </text>

            <text
              x={(pCenterLeft + pCenterRight) / 2}
              y={241}
              textAnchor="middle"
              fontSize="8.8"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              % da população total em cada faixa etária
            </text>
          </svg>
        </div>

        {/* Painel ②: Razão de Dependência Idosa + Pressão previdenciária (% PIB) */}
        <div className="bdp-panel">
          <h4 className="bdp-panel-title">② Dependência idosa e pressão previdenciária (1980–2070)</h4>
          <p className="bdp-panel-sub">
            Trajetórias calibradas ao IBGE com marcador no ano selecionado ({year}).
          </p>
          <svg
            className="bdp-svg"
            viewBox="0 0 360 252"
            role="img"
            aria-label={`Trajetórias de 1980 a 2070: em ${year}, a Razão de Dependência Idosa atinge ${formatPt(snapshot.oldAgeDependencyPct, 1)} por cento e a pressão previdenciária estilizada atinge ${formatPt(snapshot.pensionSpendingGdpPct, 1)} por cento do PIB, frente a ${formatPt(snapshot.baselinePensionGdpPct, 1)} por cento sem reformas.`}
          >
            <title>Razão de Dependência Idosa e pressão previdenciária estilizada no Brasil (1980–2070)</title>

            {/* --- Subpainel Superior: RDI (65+ / 15–64) --- */}
            <text
              x={cLeft}
              y="12"
              fontSize="9.2"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Razão de Dependência Idosa (65+ / 15–64, %)
            </text>

            {[0, Math.round(maxRdi / 2), maxRdi].map((tick) => {
              const ty = mapRY(tick);
              return (
                <g key={`rt-${tick}`}>
                  <line x1={cLeft} y1={ty} x2={cRight} y2={ty} stroke="var(--line)" strokeWidth="1" />
                  <text
                    x={cLeft - 5}
                    y={ty + 3}
                    textAnchor="end"
                    fontSize="8.4"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}%
                  </text>
                </g>
              );
            })}

            {/* Marcador do pico populacional */}
            <line
              x1={mapCX(snapshot.peakYear)}
              y1={rTop}
              x2={mapCX(snapshot.peakYear)}
              y2={rBottom}
              stroke="var(--chart-5, #7d6200)"
              strokeWidth="1"
              strokeDasharray="2 2"
              strokeOpacity="0.8"
            />
            <text
              x={mapCX(snapshot.peakYear)}
              y={rTop + 9}
              textAnchor="middle"
              fontSize="7.8"
              fontWeight="700"
              fill="var(--chart-5, #7d6200)"
              stroke="var(--surface)"
              strokeWidth="2.5"
              paintOrder="stroke"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Pico {snapshot.peakYear}
            </text>

            {/* Eixos RDI */}
            <line x1={cLeft} y1={rBottom} x2={cRight} y2={rBottom} stroke="var(--border-strong)" strokeWidth="1.1" />
            <line x1={cLeft} y1={rTop} x2={cLeft} y2={rBottom} stroke="var(--border-strong)" strokeWidth="1.1" />

            <path
              d={rdiPath}
              fill="none"
              stroke="var(--chart-2, #b85000)"
              strokeWidth="2.4"
              strokeLinejoin="round"
            />
            <line
              x1={curCX}
              y1={rTop}
              x2={curCX}
              y2={rBottom}
              stroke="var(--accent)"
              strokeWidth="1.1"
              strokeDasharray="2 2"
            />
            <circle
              cx={curCX}
              cy={curRY}
              r="4.2"
              fill="var(--chart-2, #b85000)"
              stroke="var(--paper)"
              strokeWidth="1.6"
            />
            <text
              x={curCX > cLeft + cW * 0.68 ? curCX - 8 : curCX + 8}
              y={clamp(curRY - 6, rTop + 12, rBottom - 6)}
              textAnchor={curCX > cLeft + cW * 0.68 ? 'end' : 'start'}
              fontSize="8.8"
              fontWeight="700"
              fill="var(--ink)"
              stroke="var(--surface)"
              strokeWidth="2.8"
              paintOrder="stroke"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {formatPt(snapshot.oldAgeDependencyPct, 1)}%
            </text>

            {/* Divisória entre subpainéis */}
            <line x1={8} y1="119" x2={352} y2="119" stroke="var(--line)" strokeWidth="1" />

            {/* --- Subpainel Inferior: Pressão previdenciária (% PIB) --- */}
            <text
              x={cLeft}
              y="135"
              fontSize="9.2"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Pressão previdenciária estilizada (% PIB)
            </text>
            <text
              x={cRight}
              y="135"
              textAnchor="end"
              fontSize="8.1"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Tracejado: base 62a / 61%
            </text>

            {[0, Math.round(maxGdp / 2), maxGdp].map((tick) => {
              const ty = mapGY(tick);
              return (
                <g key={`gt-${tick}`}>
                  <line x1={cLeft} y1={ty} x2={cRight} y2={ty} stroke="var(--line)" strokeWidth="1" />
                  <text
                    x={cLeft - 5}
                    y={ty + 3}
                    textAnchor="end"
                    fontSize="8.4"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}%
                  </text>
                </g>
              );
            })}

            {/* Grade vertical de anos no eixo inferior */}
            {[1980, 2000, 2022, 2041, 2070].map((yr) => {
              const tx = mapCX(yr);
              return (
                <g key={`yr-${yr}`}>
                  <line x1={tx} y1={gTop} x2={tx} y2={gBottom} stroke="var(--line)" strokeWidth="1" />
                  <text
                    x={tx}
                    y={gBottom + 13}
                    textAnchor="middle"
                    fontSize="8.5"
                    fontWeight={yr === 2022 || yr === 2041 ? '700' : '500'}
                    fill={yr === 2022 || yr === 2041 ? 'var(--ink)' : 'var(--muted)'}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {yr}
                  </text>
                </g>
              );
            })}

            {/* Eixos Previdência */}
            <line x1={cLeft} y1={gBottom} x2={cRight} y2={gBottom} stroke="var(--border-strong)" strokeWidth="1.1" />
            <line x1={cLeft} y1={gTop} x2={cLeft} y2={gBottom} stroke="var(--border-strong)" strokeWidth="1.1" />

            {/* Curva base sem reforma vs. curva ativa */}
            <path
              d={pensionBasePath}
              fill="none"
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth="1.7"
              strokeDasharray="4 3"
              strokeLinejoin="round"
            />
            <path
              d={pensionActivePath}
              fill="none"
              stroke="var(--accent)"
              strokeWidth="2.5"
              strokeLinejoin="round"
            />

            <line
              x1={curCX}
              y1={gTop}
              x2={curCX}
              y2={gBottom}
              stroke="var(--accent)"
              strokeWidth="1.1"
              strokeDasharray="2 2"
            />
            <circle
              cx={curCX}
              cy={curGY}
              r="4.2"
              fill="var(--accent)"
              stroke="var(--paper)"
              strokeWidth="1.6"
            />
            <text
              x={curCX < cLeft + 74 ? curCX + 6 : curCX - 6}
              y={clamp(curGY - 11, gTop + 6, gBottom - 10)}
              textAnchor={curCX < cLeft + 74 ? 'start' : 'end'}
              fontSize="8.8"
              fontWeight="700"
              fill="var(--accent)"
              stroke="var(--surface, #efede6)"
              strokeWidth="4"
              paintOrder="stroke"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {formatPt(snapshot.pensionSpendingGdpPct, 1)}% PIB
            </text>
          </svg>
        </div>
      </div>

      <div className="bdp-diagnosis" aria-live="polite">
        <div className="bdp-diagnosis-tag">Diagnóstico demográfico · {snapshot.regimeTag}</div>
        <p>{snapshot.diagnosis}</p>
      </div>
    </div>
  );
}

export const brazilDemographicPensionLabWidget: WidgetDefinition<BrazilDemographicPensionProps> = {
  id: 'brazil-demographic-pension-lab',
  bookSlug: 'brasil-moderno',
  kind: 'interactive_lab',
  title: 'Transição demográfica e pressão previdenciária no Brasil (1980–2070)',
  propsSchema: brazilDemographicPensionPropsSchema,
  defaultProps: BRAZIL_DEMOGRAPHIC_PENSION_DEFAULT_PROPS,
  Component: BrazilDemographicPensionLabComponent,
};

export default brazilDemographicPensionLabWidget;
