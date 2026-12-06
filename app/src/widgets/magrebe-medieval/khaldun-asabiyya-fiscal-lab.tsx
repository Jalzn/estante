import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const khaldunAsabiyyaFiscalPropsSchema = z
  .object({
    initialAsabiyya: z.number().min(50).max(100).default(90),
    luxuryDrift: z.number().min(10).max(80).default(35),
    taxRatePct: z.number().min(5).max(65).default(20),
    externalShock: z.boolean().default(false),
  })
  .strict();

export type KhaldunAsabiyyaFiscalProps = z.infer<
  typeof khaldunAsabiyyaFiscalPropsSchema
>;

export const KHALDUN_ASABIYYA_FISCAL_DEFAULT_PROPS: KhaldunAsabiyyaFiscalProps = {
  initialAsabiyya: 90,
  luxuryDrift: 35,
  taxRatePct: 20,
  externalShock: false,
};

export interface KhaldunPreset {
  id: 'gen1_foundation' | 'gen3_luxury_court' | 'overtax_plague_1348';
  label: string;
  params: KhaldunAsabiyyaFiscalProps;
}

export const KHALDUN_PRESETS: readonly KhaldunPreset[] = [
  {
    id: 'gen1_foundation',
    label: 'Geração 1 (Fundação)',
    params: {
      initialAsabiyya: 95,
      luxuryDrift: 20,
      taxRatePct: 18,
      externalShock: false,
    },
  },
  {
    id: 'gen3_luxury_court',
    label: 'Geração 3 (Corte suntuária)',
    params: {
      initialAsabiyya: 80,
      luxuryDrift: 60,
      taxRatePct: 36,
      externalShock: false,
    },
  },
  {
    id: 'overtax_plague_1348',
    label: 'Sobretributação + Peste (1348)',
    params: {
      initialAsabiyya: 75,
      luxuryDrift: 72,
      taxRatePct: 48,
      externalShock: true,
    },
  },
] as const;

export interface CycleTimePoint {
  year: number;
  asabiyya: number;
  fiscalCapacity: number;
  courtSpending: number;
}

export interface FiscalCurvePoint {
  taxRatePct: number;
  highCohesionRev: number;
  lowCohesionRev: number;
  dynamicRev: number;
}

export interface KhaldunSimulationResult {
  cohesionIndex: number;
  dynamicBasePotential: number;
  dynamicExhaustionTaxPct: number;
  dynamicOptimalTaxPct: number;
  dynamicMaxRevenue: number;
  currentBase: number;
  currentRevenue: number;
  highRefAtCurrentTax: number;
  lowRefAtCurrentTax: number;
  inContractionZone: boolean;
  overshootPctPoints: number;
  asabiyyaAtYear90: number;
  fiscalDeficitStartYear: number | null;
  cycleSeries: CycleTimePoint[];
  fiscalSeries: FiscalCurvePoint[];
  regimeTag: string;
  diagnosis: string;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function formatPt(value: number, digits = 2): string {
  const factor = Math.pow(10, digits);
  const rounded = Math.round((value + Math.sign(value) * 1e-12) * factor) / factor;
  const safe = Object.is(rounded, -0) ? 0 : rounded;
  const parts = safe.toFixed(digits).split('.');
  parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, '.');
  return digits > 0 ? `${parts[0]},${parts[1]}` : parts[0];
}

// --- Fórmulas congeladas da Curva Fiscal de Ibn Khaldun (sincronizadas com cap19_verify.py) ---

export function computeHighCohesionBase(tauPct: number): number {
  return 100 * Math.max(0, 1 - tauPct / 70);
}

export function computeHighCohesionRevenue(tauPct: number): number {
  return (tauPct / 100) * computeHighCohesionBase(tauPct);
}

export function computeLowCohesionBase(tauPct: number): number {
  return 75 * Math.max(0, 1 - tauPct / 50);
}

export function computeLowCohesionRevenue(tauPct: number): number {
  return (tauPct / 100) * computeLowCohesionBase(tauPct);
}

export function computeDynamicFiscal(
  tauPct: number,
  cohesionIndex: number,
): { base: number; revenue: number; basePotential: number; exhaustionTaxPct: number } {
  const w = clamp(cohesionIndex, 0, 1);
  const basePotential = 75 + 25 * w;
  const exhaustionTaxPct = 50 + 20 * w;
  const base = basePotential * Math.max(0, 1 - tauPct / exhaustionTaxPct);
  const revenue = (tauPct / 100) * base;
  return { base, revenue, basePotential, exhaustionTaxPct };
}

export function simulateKhaldunCycle(
  params: KhaldunAsabiyyaFiscalProps,
): KhaldunSimulationResult {
  const aInit = clamp(params.initialAsabiyya, 50, 100);
  const lux = clamp(params.luxuryDrift, 10, 80);
  const tau = clamp(params.taxRatePct, 5, 65);
  const shock = Boolean(params.externalShock);

  const aNorm = (aInit - 50) / 50;
  const luxNorm = (lux - 10) / 70;
  const shockPenalty = shock ? 0.22 : 0;
  const cohesionIndex = clamp(
    0.45 * aNorm + 0.55 * (1 - luxNorm) - shockPenalty,
    0,
    1,
  );

  const dynCurrent = computeDynamicFiscal(tau, cohesionIndex);
  const dynamicOptimalTaxPct = dynCurrent.exhaustionTaxPct / 2;
  const dynOptimal = computeDynamicFiscal(dynamicOptimalTaxPct, cohesionIndex);

  const highRefAtCurrentTax = computeHighCohesionRevenue(tau);
  const lowRefAtCurrentTax = computeLowCohesionRevenue(tau);

  const inContractionZone = tau > dynamicOptimalTaxPct + 1e-9;
  const overshootPctPoints = Math.max(0, tau - dynamicOptimalTaxPct);

  // Série da curva fiscal (τ de 0% a 70%, passo de 1%)
  const fiscalSeries: FiscalCurvePoint[] = [];
  for (let t = 0; t <= 70; t += 1) {
    fiscalSeries.push({
      taxRatePct: t,
      highCohesionRev: computeHighCohesionRevenue(t),
      lowCohesionRev: computeLowCohesionRevenue(t),
      dynamicRev: computeDynamicFiscal(t, cohesionIndex).revenue,
    });
  }

  // Série do ciclo de 4 gerações (0 a 120 anos, passo de 2 anos)
  const decayRate = 0.0042 + 0.00018 * lux;
  const fiscalEff = clamp(
    dynCurrent.revenue / Math.max(0.01, dynOptimal.revenue),
    0.18,
    1,
  );

  const cycleSeries: CycleTimePoint[] = [];
  let fiscalDeficitStartYear: number | null = null;

  for (let year = 0; year <= 120; year += 2) {
    const shockStepA = shock && year >= 75 ? 16 : 0;
    const asabiyya = clamp(aInit * Math.exp(-decayRate * year) - shockStepA, 4, 100);

    const bureaucracyBuild = 0.58 + 0.42 * (1 - Math.exp(-year / 18));
    const overtaxDrag = inContractionZone
      ? (overshootPctPoints / 28) * (year / 120) * 28
      : 0;
    const shockStepF = shock && year >= 75 ? 14 : 0;

    const fiscalCapacity = clamp(
      (0.66 * asabiyya + 34 * bureaucracyBuild) * (0.52 + 0.48 * fiscalEff) -
        overtaxDrag -
        shockStepF,
      4,
      100,
    );

    const courtSpending = clamp(
      11 +
        0.1 * lux +
        (0.76 * lux + 12) * (1 / (1 + Math.exp(-(year - 52) / 17))),
      8,
      96,
    );

    if (fiscalDeficitStartYear === null && courtSpending > fiscalCapacity) {
      fiscalDeficitStartYear = year;
    }

    cycleSeries.push({
      year,
      asabiyya,
      fiscalCapacity,
      courtSpending,
    });
  }

  const pointYear90 =
    cycleSeries.find((p) => p.year === 90) ?? cycleSeries[cycleSeries.length - 1];
  const asabiyyaAtYear90 = pointYear90.asabiyya;

  let regimeTag: string;
  let diagnosis: string;

  if (inContractionZone && shock) {
    regimeTag = 'Zona de contração produtiva agravada por choque exógeno';
    diagnosis = `Alerta fiscal: a alíquota de ${formatPt(tau, 0)}% ultrapassa em ${formatPt(overshootPctPoints, 1)} p.p. o pico dinâmico (τ* = ${formatPt(dynamicOptimalTaxPct, 1)}%), enquanto o choque exógeno no ano 75 (como a Peste Negra de 1348 ou o desvio de rotas comerciais) comprime a base produtiva para ${formatPt(dynCurrent.base, 1)}. A receita cai para ${formatPt(dynCurrent.revenue, 2)} (contra pico de ${formatPt(dynOptimal.revenue, 2)}). Como adverte Ibn Khaldun no Capítulo III, Seção 36 da Muqaddimah, tributos confiscatórios desestimulam camponeses e artesãos, encolhendo exatamente a fonte de que o Estado depende.`;
  } else if (inContractionZone) {
    regimeTag = 'Zona de contração produtiva (tributação acima de τ*)';
    diagnosis = `Você entrou na zona descendente da curva fiscal de Ibn Khaldun: a alíquota de ${formatPt(tau, 0)}% excede o ponto ótimo dinâmico (τ* = ${formatPt(dynamicOptimalTaxPct, 1)}%) em ${formatPt(overshootPctPoints, 1)} p.p., reduzindo a receita para ${formatPt(dynCurrent.revenue, 2)} (abaixo do máximo de ${formatPt(dynOptimal.revenue, 2)}). Quando a corte eleva impostos extraordinários para sustentar gastos suntuários e mercenários (G3–G4), a atividade produtiva retrai e o erário arrecada menos com alíquotas mais altas.`;
  } else if (fiscalDeficitStartYear !== null && fiscalDeficitStartYear <= 76) {
    regimeTag = 'Tesoura fiscal precoce (luxo supera capacidade estatal)';
    diagnosis = `Mesmo com alíquota na faixa crescente (${formatPt(tau, 0)}% ≤ τ* = ${formatPt(dynamicOptimalTaxPct, 1)}%), o ritmo elevado de gasto suntuário (${formatPt(lux, 0)}/80) faz a despesa da corte ultrapassar a capacidade fiscal já por volta do ano ${fiscalDeficitStartYear} (G3). Na dinâmica da Muqaddimah, é exatamente essa brecha orçamentária que empurra os soberanos da 3.ª geração a criar impostos extraordinários e cruzar o limiar de contração produtiva.`;
  } else if (cohesionIndex >= 0.72) {
    regimeTag = 'Fundação vigorosa (alta ’asabiyya e impostos moderados)';
    diagnosis = `Alta coesão inicial (${formatPt(aInit, 0)}/100), baixo gasto suntuário (${formatPt(lux, 0)}/80) e tributação moderada (${formatPt(tau, 0)}% frente a τ* = ${formatPt(dynamicOptimalTaxPct, 1)}%) aproximam a dinastia da curva de referência G1–G2 (pico em 35% com R = 17,50). A base produtiva permanece robusta (${formatPt(dynCurrent.base, 1)}), preservando o excedente fiscal sem corroer a base camponesa e mercantil.`;
  } else {
    regimeTag = 'Consolidação urbana em transição (G2–G3)';
    diagnosis = `A alíquota de ${formatPt(tau, 0)}% ainda permanece na zona crescente (abaixo do pico τ* = ${formatPt(dynamicOptimalTaxPct, 1)}%), gerando receita de ${formatPt(dynCurrent.revenue, 2)}. Contudo, a erosão gradual da ’asabiyya (atingindo ${formatPt(asabiyyaAtYear90, 0)}/100 no ano 90) e a ascensão do gasto suntuário estreitam a margem de manobra fiscal do Estado na virada para a 4.ª geração.`;
  }

  return {
    cohesionIndex,
    dynamicBasePotential: dynCurrent.basePotential,
    dynamicExhaustionTaxPct: dynCurrent.exhaustionTaxPct,
    dynamicOptimalTaxPct,
    dynamicMaxRevenue: dynOptimal.revenue,
    currentBase: dynCurrent.base,
    currentRevenue: dynCurrent.revenue,
    highRefAtCurrentTax,
    lowRefAtCurrentTax,
    inContractionZone,
    overshootPctPoints,
    asabiyyaAtYear90,
    fiscalDeficitStartYear,
    cycleSeries,
    fiscalSeries,
    regimeTag,
    diagnosis,
  };
}

function isPresetActive(
  current: KhaldunAsabiyyaFiscalProps,
  preset: KhaldunAsabiyyaFiscalProps,
): boolean {
  return (
    Math.abs(current.initialAsabiyya - preset.initialAsabiyya) < 1 &&
    Math.abs(current.luxuryDrift - preset.luxuryDrift) < 1 &&
    Math.abs(current.taxRatePct - preset.taxRatePct) < 1 &&
    current.externalShock === preset.externalShock
  );
}

function KhaldunAsabiyyaFiscalLabComponent(props: KhaldunAsabiyyaFiscalProps) {
  const uid = useId();
  const [initialAsabiyya, setInitialAsabiyya] = useState<number>(
    props.initialAsabiyya,
  );
  const [luxuryDrift, setLuxuryDrift] = useState<number>(props.luxuryDrift);
  const [taxRatePct, setTaxRatePct] = useState<number>(props.taxRatePct);
  const [externalShock, setExternalShock] = useState<boolean>(
    props.externalShock,
  );

  useEffect(() => {
    setInitialAsabiyya(props.initialAsabiyya);
  }, [props.initialAsabiyya]);

  useEffect(() => {
    setLuxuryDrift(props.luxuryDrift);
  }, [props.luxuryDrift]);

  useEffect(() => {
    setTaxRatePct(props.taxRatePct);
  }, [props.taxRatePct]);

  useEffect(() => {
    setExternalShock(props.externalShock);
  }, [props.externalShock]);

  const currentParams = useMemo<KhaldunAsabiyyaFiscalProps>(
    () => ({ initialAsabiyya, luxuryDrift, taxRatePct, externalShock }),
    [initialAsabiyya, luxuryDrift, taxRatePct, externalShock],
  );

  const sim = useMemo(() => simulateKhaldunCycle(currentParams), [currentParams]);

  const applyPreset = (preset: KhaldunPreset) => {
    setInitialAsabiyya(preset.params.initialAsabiyya);
    setLuxuryDrift(preset.params.luxuryDrift);
    setTaxRatePct(preset.params.taxRatePct);
    setExternalShock(preset.params.externalShock);
  };

  const handleReset = () => {
    setInitialAsabiyya(props.initialAsabiyya);
    setLuxuryDrift(props.luxuryDrift);
    setTaxRatePct(props.taxRatePct);
    setExternalShock(props.externalShock);
  };

  // --- Geometria Painel A: Ciclo de 4 gerações (0–120 anos) ---
  const aLeft = 48;
  const aRight = 402;
  const aTop = 40;
  const aBottom = 204;
  const aW = aRight - aLeft;
  const aH = aBottom - aTop;

  const mapYearX = (year: number) => aLeft + (year / 120) * aW;
  const mapIdxY = (val: number) => aBottom - (clamp(val, 0, 100) / 100) * aH;

  const asabiyyaPath = sim.cycleSeries
    .map(
      (pt, i) =>
        `${i === 0 ? 'M' : 'L'} ${mapYearX(pt.year).toFixed(1)} ${mapIdxY(pt.asabiyya).toFixed(1)}`,
    )
    .join(' ');
  const fiscalCapPath = sim.cycleSeries
    .map(
      (pt, i) =>
        `${i === 0 ? 'M' : 'L'} ${mapYearX(pt.year).toFixed(1)} ${mapIdxY(pt.fiscalCapacity).toFixed(1)}`,
    )
    .join(' ');
  const courtPath = sim.cycleSeries
    .map(
      (pt, i) =>
        `${i === 0 ? 'M' : 'L'} ${mapYearX(pt.year).toFixed(1)} ${mapIdxY(pt.courtSpending).toFixed(1)}`,
    )
    .join(' ');

  const shockX = mapYearX(75);
  const stages = [
    { id: 'g1', x0: 0, x1: 30, tag: 'G1', label: 'Conquista' },
    { id: 'g2', x0: 30, x1: 60, tag: 'G2', label: 'Consolidação' },
    { id: 'g3', x0: 60, x1: 90, tag: 'G3', label: 'Apogeu' },
    { id: 'g4', x0: 90, x1: 120, tag: 'G4', label: 'Fragilidade' },
  ] as const;

  // --- Geometria Painel B: Curva Fiscal de Ibn Khaldun (τ ∈ [0%, 70%]) ---
  const fLeft = 50;
  const fRight = 402;
  const fTop = 40;
  const fBottom = 204;
  const fW = fRight - fLeft;
  const fH = fBottom - fTop;
  const fYMax = 20;

  const mapTaxX = (t: number) => fLeft + (clamp(t, 0, 70) / 70) * fW;
  const mapRevY = (r: number) => fBottom - (clamp(r, 0, fYMax) / fYMax) * fH;

  const highRevPath = sim.fiscalSeries
    .map(
      (pt, i) =>
        `${i === 0 ? 'M' : 'L'} ${mapTaxX(pt.taxRatePct).toFixed(1)} ${mapRevY(pt.highCohesionRev).toFixed(1)}`,
    )
    .join(' ');
  const lowRevPath = sim.fiscalSeries
    .map(
      (pt, i) =>
        `${i === 0 ? 'M' : 'L'} ${mapTaxX(pt.taxRatePct).toFixed(1)} ${mapRevY(pt.lowCohesionRev).toFixed(1)}`,
    )
    .join(' ');
  const dynRevPath = sim.fiscalSeries
    .map(
      (pt, i) =>
        `${i === 0 ? 'M' : 'L'} ${mapTaxX(pt.taxRatePct).toFixed(1)} ${mapRevY(pt.dynamicRev).toFixed(1)}`,
    )
    .join(' ');

  const optTaxX = mapTaxX(sim.dynamicOptimalTaxPct);
  const optRevY = mapRevY(sim.dynamicMaxRevenue);
  const curTaxX = mapTaxX(taxRatePct);
  const curRevY = mapRevY(sim.currentRevenue);

  const dynStroke = sim.inContractionZone
    ? 'var(--warn)'
    : 'var(--chart-1, #006ba4)';

  // Callout pill do ponto atual na Curva Fiscal — posicionado sem colidir com curvas, eixos ou selos
  const fPillW = 134;
  const fPillH = 34;
  const placePillLeft = taxRatePct >= 34;
  const fPillX = clamp(
    placePillLeft ? curTaxX - fPillW - 10 : curTaxX + 10,
    fLeft + 4,
    fRight - fPillW - 4,
  );
  const fPillY = clamp(
    curRevY < fTop + 54 ? curRevY + 12 : curRevY - fPillH - 10,
    fTop + 6,
    fBottom - fPillH - 6,
  );

  return (
    <div
      className="kafl-root"
      role="region"
      aria-label="Laboratório interativo do ciclo dinástico e da curva fiscal de Ibn Khaldun"
    >
      <style>{`
        .kafl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .kafl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .kafl-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem;
        }
        .kafl-btn {
          min-height: 44px;
          padding: 0.42rem 0.78rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 0.81rem;
          font-weight: 600;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .kafl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .kafl-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .kafl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .kafl-btn--reset:hover {
          color: var(--ink);
        }
        .kafl-btn:focus-visible,
        .kafl-toggle:focus-visible,
        .kafl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .kafl-controls-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem 1.35rem;
          padding: 0.85rem 0;
          border-bottom: 1px solid var(--line);
        }
        .kafl-control {
          min-width: 0;
        }
        .kafl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.5rem;
          margin-bottom: 0.3rem;
        }
        .kafl-label {
          font-size: 0.82rem;
          font-weight: 600;
          color: var(--ink);
        }
        .kafl-control-hint {
          font-size: 0.72rem;
          color: var(--muted);
          margin-top: 0.22rem;
          line-height: 1.35;
        }
        .kafl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.1rem 0.5rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .kafl-pill[data-tone="warn"] {
          color: var(--warn);
          background: var(--warn-soft);
        }
        .kafl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          min-height: 44px;
          display: block;
        }
        .kafl-toggle-row {
          display: flex;
          gap: 0.45rem;
        }
        .kafl-toggle {
          flex: 1 1 auto;
          min-height: 44px;
          padding: 0.4rem 0.72rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: var(--surface);
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 0.8rem;
          font-weight: 600;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .kafl-toggle:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .kafl-toggle[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .kafl-toggle[data-active="true"][data-tone="warn"] {
          background: var(--warn);
          border-color: var(--warn);
          color: var(--paper);
        }
        .kafl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.55rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .kafl-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.58rem 0.68rem;
          min-width: 0;
        }
        .kafl-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .kafl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.02rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .kafl-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .kafl-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .kafl-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.18rem;
          line-height: 1.25;
        }
        .kafl-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .kafl-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.68rem 0.72rem 0.58rem;
          min-width: 0;
        }
        .kafl-panel-title {
          font-size: 0.79rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.16rem;
          line-height: 1.3;
        }
        .kafl-panel-sub {
          font-size: 0.71rem;
          color: var(--muted);
          margin: 0 0 0.42rem;
          line-height: 1.35;
        }
        .kafl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem 0.75rem;
          margin: 0 0 0.35rem;
          font-size: 0.69rem;
          color: var(--muted);
        }
        .kafl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.3rem;
        }
        .kafl-line-solid {
          width: 15px;
          height: 3px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .kafl-line-dashed {
          width: 15px;
          height: 0;
          border-top-width: 2px;
          border-top-style: dashed;
          flex-shrink: 0;
        }
        .kafl-line-dotted {
          width: 15px;
          height: 0;
          border-top-width: 2.2px;
          border-top-style: dotted;
          flex-shrink: 0;
        }
        .kafl-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .kafl-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.68rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .kafl-diagnosis[data-tone="warn"] {
          border-left-color: var(--warn);
          background: var(--warn-soft);
        }
        .kafl-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.22rem;
        }
        .kafl-diagnosis[data-tone="warn"] .kafl-diagnosis-tag {
          color: var(--warn);
        }
        .kafl-diagnosis p {
          margin: 0;
        }
        .kafl-footnote {
          margin: 0.55rem 0 0;
          font-size: 0.72rem;
          line-height: 1.45;
          color: var(--muted);
        }
        @media (max-width: 740px) {
          .kafl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .kafl-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .kafl-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.75rem;
          }
        }
      `}</style>

      <div className="kafl-header">
        <div
          className="kafl-presets"
          role="group"
          aria-label="Cenários da Muqaddimah de Ibn Khaldun"
        >
          {KHALDUN_PRESETS.map((preset) => {
            const active = isPresetActive(currentParams, preset.params);
            return (
              <button
                key={preset.id}
                type="button"
                className="kafl-btn"
                data-active={active}
                aria-pressed={active}
                onClick={() => applyPreset(preset)}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
        <button
          type="button"
          className="kafl-btn kafl-btn--reset"
          onClick={handleReset}
          aria-label="Restaurar parâmetros iniciais do laboratório khalduniano"
        >
          Resetar
        </button>
      </div>

      <div className="kafl-controls-grid">
        <div className="kafl-control">
          <div className="kafl-control-top">
            <label className="kafl-label" htmlFor={`${uid}-asabiyya`}>
              Coesão inicial (<em>’asabiyya</em> A₀)
            </label>
            <span className="kafl-pill">{formatPt(initialAsabiyya, 0)} / 100</span>
          </div>
          <input
            id={`${uid}-asabiyya`}
            className="kafl-range"
            type="range"
            min={50}
            max={100}
            step={1}
            value={initialAsabiyya}
            aria-label="Coesão grupal inicial asabiyya de cinquenta a cem"
            onChange={(e) => setInitialAsabiyya(Number(e.target.value))}
          />
          <div className="kafl-control-hint">
            Força solidária da coalizão fundadora (<em>’umran badawi</em>) no ano 0.
          </div>
        </div>

        <div className="kafl-control">
          <div className="kafl-control-top">
            <label className="kafl-label" htmlFor={`${uid}-luxury`}>
              Ritmo de luxo e corte suntuária
            </label>
            <span className="kafl-pill">{formatPt(luxuryDrift, 0)} / 80</span>
          </div>
          <input
            id={`${uid}-luxury`}
            className="kafl-range"
            type="range"
            min={10}
            max={80}
            step={1}
            value={luxuryDrift}
            aria-label="Intensidade da deriva suntuária da corte de dez a oitenta"
            onChange={(e) => setLuxuryDrift(Number(e.target.value))}
          />
          <div className="kafl-control-hint">
            Acelera a erosão da <em>’asabiyya</em> e eleva o gasto palaciano e de mercenários.
          </div>
        </div>

        <div className="kafl-control">
          <div className="kafl-control-top">
            <label className="kafl-label" htmlFor={`${uid}-tax`}>
              Alíquota tributária efetiva (τ)
            </label>
            <span
              className="kafl-pill"
              data-tone={sim.inContractionZone ? 'warn' : undefined}
            >
              {formatPt(taxRatePct, 0)}%
            </span>
          </div>
          <input
            id={`${uid}-tax`}
            className="kafl-range"
            type="range"
            min={5}
            max={65}
            step={1}
            value={taxRatePct}
            aria-label="Alíquota tributária percentual de cinco a sessenta e cinco por cento"
            onChange={(e) => setTaxRatePct(Number(e.target.value))}
          />
          <div className="kafl-control-hint">
            Pico ótimo dinâmico em τ* = {formatPt(sim.dynamicOptimalTaxPct, 1)}% (acima disso
            a receita cai).
          </div>
        </div>

        <div className="kafl-control">
          <div className="kafl-control-top">
            <span className="kafl-label" id={`${uid}-shock-lbl`}>
              Choque exógeno (ano 75 · ex.: Peste 1348)
            </span>
            <span
              className="kafl-pill"
              data-tone={externalShock ? 'warn' : undefined}
            >
              {externalShock ? 'Ativo' : 'Ausente'}
            </span>
          </div>
          <div
            className="kafl-toggle-row"
            role="group"
            aria-labelledby={`${uid}-shock-lbl`}
          >
            <button
              type="button"
              className="kafl-toggle"
              data-active={!externalShock}
              aria-pressed={!externalShock}
              onClick={() => setExternalShock(false)}
            >
              Sem choque externo
            </button>
            <button
              type="button"
              className="kafl-toggle"
              data-active={externalShock}
              data-tone="warn"
              aria-pressed={externalShock}
              onClick={() => setExternalShock(true)}
            >
              Peste / desvio de rota
            </button>
          </div>
          <div className="kafl-control-hint">
            Simula ruptura demográfica ou comercial independente da alíquota fiscal.
          </div>
        </div>
      </div>

      <div className="kafl-metrics" aria-live="polite">
        <div className="kafl-metric">
          <div className="kafl-metric-label">Receita tributária R(τ)</div>
          <div
            className="kafl-metric-value"
            data-tone={
              sim.inContractionZone
                ? 'warn'
                : sim.currentRevenue >= sim.dynamicMaxRevenue * 0.85
                  ? 'ok'
                  : undefined
            }
          >
            {formatPt(sim.currentRevenue, 2)}
          </div>
          <div className="kafl-metric-sub">
            Base produtiva B(τ) = {formatPt(sim.currentBase, 1)}
          </div>
        </div>

        <div className="kafl-metric">
          <div className="kafl-metric-label">Ponto ótimo dinâmico (τ*)</div>
          <div className="kafl-metric-value">
            {formatPt(sim.dynamicOptimalTaxPct, 1)}%
          </div>
          <div className="kafl-metric-sub">
            Pico R_máx = {formatPt(sim.dynamicMaxRevenue, 2)} (Ref.: 35% / 25%)
          </div>
        </div>

        <div className="kafl-metric">
          <div className="kafl-metric-label">Regime da curva fiscal</div>
          <div
            className="kafl-metric-value"
            data-tone={sim.inContractionZone ? 'warn' : 'ok'}
          >
            {sim.inContractionZone ? 'Contração' : 'Expansão'}
          </div>
          <div className="kafl-metric-sub">
            {sim.inContractionZone
              ? `+${formatPt(sim.overshootPctPoints, 1)} p.p. acima de τ*`
              : `${formatPt(sim.dynamicOptimalTaxPct - taxRatePct, 1)} p.p. abaixo de τ*`}
          </div>
        </div>

        <div className="kafl-metric">
          <div className="kafl-metric-label">
            <em>’Asabiyya</em> no ano 90 (G4)
          </div>
          <div
            className="kafl-metric-value"
            data-tone={
              sim.asabiyyaAtYear90 <= 28
                ? 'warn'
                : sim.asabiyyaAtYear90 >= 48
                  ? 'ok'
                  : undefined
            }
          >
            {formatPt(sim.asabiyyaAtYear90, 0)} / 100
          </div>
          <div className="kafl-metric-sub">
            {sim.fiscalDeficitStartYear !== null
              ? `Corte supera receita no ano ${sim.fiscalDeficitStartYear}`
              : 'Sem cruzamento deficitário até ano 120'}
          </div>
        </div>
      </div>

      <div className="kafl-viz-grid">
        {/* Painel A: Ciclo dinástico de 4 gerações (0–120 anos) */}
        <div className="kafl-panel">
          <h4 className="kafl-panel-title">
            ① Ciclo dinástico de 4 gerações (0 a 120 anos)
          </h4>
          <p className="kafl-panel-sub">
            Trajetórias de <em>’asabiyya</em>, capacidade estatal e gasto suntuário por geração
            (30 anos).
          </p>
          <div className="kafl-legend">
            <span className="kafl-legend-item">
              <span
                className="kafl-line-solid"
                style={{ background: 'var(--chart-1, #006ba4)' }}
              />
              Coesão <em>’asabiyya</em>
            </span>
            <span className="kafl-legend-item">
              <span
                className="kafl-line-dashed"
                style={{ borderTopColor: 'var(--chart-3, #007556)' }}
              />
              Capacidade fiscal
            </span>
            <span className="kafl-legend-item">
              <span
                className="kafl-line-dotted"
                style={{ borderTopColor: 'var(--chart-2, #b85000)' }}
              />
              Gasto suntuário
            </span>
          </div>
          <svg
            className="kafl-svg"
            viewBox="0 0 420 250"
            role="img"
            aria-label={`Gráfico do ciclo dinástico de 120 anos dividido em quatro gerações de 30 anos. A coesão asabiyya parte de ${formatPt(initialAsabiyya, 0)} no ano 0 e cai para ${formatPt(sim.asabiyyaAtYear90, 0)} no ano 90, enquanto o gasto suntuário cresce ao longo da segunda e terceira gerações.`}
          >
            {/* Faixas verticais alternadas das 4 gerações */}
            {stages.map((st, idx) => {
              const x0 = mapYearX(st.x0);
              const x1 = mapYearX(st.x1);
              return (
                <g key={st.id}>
                  {idx % 2 === 1 && (
                    <rect
                      x={x0}
                      y={aTop}
                      width={x1 - x0}
                      height={aH}
                      fill="var(--accent-soft)"
                      fillOpacity="0.45"
                    />
                  )}
                  <text
                    x={(x0 + x1) / 2}
                    y={17}
                    textAnchor="middle"
                    fontSize="8.5"
                    fontWeight="700"
                    fill="var(--ink)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {st.tag}
                  </text>
                  <text
                    x={(x0 + x1) / 2}
                    y={29}
                    textAnchor="middle"
                    fontSize="7.9"
                    fill="var(--muted)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {st.label}
                  </text>
                </g>
              );
            })}

            {/* Grade horizontal e eixo Y */}
            {[0, 25, 50, 75, 100].map((tick) => {
              const ty = mapIdxY(tick);
              return (
                <g key={`ay-${tick}`}>
                  <line
                    x1={aLeft}
                    y1={ty}
                    x2={aRight}
                    y2={ty}
                    stroke="var(--line)"
                    strokeWidth="1"
                  />
                  <text
                    x={aLeft - 8}
                    y={ty + 3.2}
                    textAnchor="end"
                    fontSize="9"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}
                  </text>
                </g>
              );
            })}

            {/* Divisórias de geração e ticks X */}
            {[0, 30, 60, 90, 120].map((yr) => {
              const tx = mapYearX(yr);
              return (
                <g key={`ax-${yr}`}>
                  {yr > 0 && yr < 120 && (
                    <line
                      x1={tx}
                      y1={aTop}
                      x2={tx}
                      y2={aBottom}
                      stroke="var(--border-strong)"
                      strokeWidth="0.8"
                      strokeDasharray="3 3"
                      strokeOpacity="0.55"
                    />
                  )}
                  <text
                    x={tx}
                    y={aBottom + 16}
                    textAnchor="middle"
                    fontSize="9"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {yr}
                  </text>
                </g>
              );
            })}

            {/* Eixos principais */}
            <line
              x1={aLeft}
              y1={aBottom}
              x2={aRight}
              y2={aBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />
            <line
              x1={aLeft}
              y1={aTop}
              x2={aLeft}
              y2={aBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />

            {/* Marcador de choque exógeno no ano 75 */}
            {externalShock && (
              <g>
                <line
                  x1={shockX}
                  y1={aTop}
                  x2={shockX}
                  y2={aBottom}
                  stroke="var(--warn)"
                  strokeWidth="1.6"
                  strokeDasharray="4 3"
                />
                <rect
                  x={shockX + 4}
                  y={aTop + 5}
                  width="86"
                  height="18"
                  rx="4"
                  fill="var(--warn-soft)"
                  stroke="var(--warn)"
                  strokeWidth="1"
                />
                <text
                  x={shockX + 47}
                  y={aTop + 17}
                  textAnchor="middle"
                  fontSize="8"
                  fontWeight="700"
                  fill="var(--warn)"
                  fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                >
                  Choque (ano 75)
                </text>
              </g>
            )}

            {/* Curva 2: Capacidade fiscal (tracejada) */}
            <path
              d={fiscalCapPath}
              fill="none"
              stroke="var(--chart-3, #007556)"
              strokeWidth="2.1"
              strokeDasharray="6 3.5"
            />

            {/* Curva 3: Gasto suntuário (pontilhada) */}
            <path
              d={courtPath}
              fill="none"
              stroke="var(--chart-2, #b85000)"
              strokeWidth="2.2"
              strokeDasharray="2.5 3"
            />

            {/* Curva 1: Coesão 'asabiyya (sólida principal) */}
            <path
              d={asabiyyaPath}
              fill="none"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="2.6"
              strokeLinecap="round"
            />

            <text
              x={(aLeft + aRight) / 2}
              y={238}
              textAnchor="middle"
              fontSize="8.9"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Tempo desde a fundação dinástica (anos · 4 gerações de 30 anos)
            </text>
          </svg>
        </div>

        {/* Painel B: Curva Fiscal de Ibn Khaldun (Muqaddimah III.36) */}
        <div className="kafl-panel">
          <h4 className="kafl-panel-title">
            ② Curva fiscal de Ibn Khaldun (<em>Muqaddimah</em>, III.36)
          </h4>
          <p className="kafl-panel-sub">
            Receita R(τ) normalizada sob alta coesão (G1–G2), baixa coesão (G3–G4) e estado
            atual.
          </p>
          <div className="kafl-legend">
            <span className="kafl-legend-item">
              <span
                className="kafl-line-solid"
                style={{ background: dynStroke }}
              />
              Curva atual
            </span>
            <span className="kafl-legend-item">
              <span
                className="kafl-line-dashed"
                style={{ borderTopColor: 'var(--chart-3, #007556)' }}
              />
              Alta coesão (pico 17,50)
            </span>
            <span className="kafl-legend-item">
              <span
                className="kafl-line-dotted"
                style={{ borderTopColor: 'var(--chart-4, #9c3a70)' }}
              />
              Baixa coesão (pico 9,38)
            </span>
          </div>
          <svg
            className="kafl-svg"
            viewBox="0 0 420 250"
            role="img"
            aria-label={`Curva fiscal de Ibn Khaldun para alíquotas de 0 a 70 por cento. A curva de referência de alta coesão atinge pico de 17,50 em 35 por cento; a de baixa coesão atinge 9,38 em 25 por cento e zera em 50 por cento. No estado atual com alíquota de ${formatPt(taxRatePct, 0)} por cento, a receita é ${formatPt(sim.currentRevenue, 2)} e o ótimo dinâmico está em ${formatPt(sim.dynamicOptimalTaxPct, 1)} por cento.`}
          >
            {/* Zona sombreada de contração produtiva (τ > τ* dinâmico) */}
            <rect
              x={optTaxX}
              y={fTop}
              width={fRight - optTaxX}
              height={fH}
              fill="var(--warn-soft)"
              fillOpacity="0.55"
            />
            <text
              x={fRight - 6}
              y={fTop + 14}
              textAnchor="end"
              fontSize="8.1"
              fontWeight="700"
              fill="var(--warn)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Contração produtiva
            </text>

            {/* Grade horizontal e eixo Y */}
            {[0, 5, 10, 15, 20].map((tick) => {
              const ty = mapRevY(tick);
              return (
                <g key={`fy-${tick}`}>
                  <line
                    x1={fLeft}
                    y1={ty}
                    x2={fRight}
                    y2={ty}
                    stroke="var(--line)"
                    strokeWidth="1"
                  />
                  <text
                    x={fLeft - 8}
                    y={ty + 3.2}
                    textAnchor="end"
                    fontSize="9"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}
                  </text>
                </g>
              );
            })}

            <text
              x={fLeft - 4}
              y={16}
              textAnchor="start"
              fontSize="8.7"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Receita R(τ) (índice)
            </text>

            {/* Grade vertical e eixo X */}
            {[0, 10, 20, 30, 40, 50, 60, 70].map((tVal) => {
              const tx = mapTaxX(tVal);
              return (
                <g key={`fx-${tVal}`}>
                  <line
                    x1={tx}
                    y1={fTop}
                    x2={tx}
                    y2={fBottom}
                    stroke="var(--line)"
                    strokeWidth="0.7"
                    strokeOpacity="0.5"
                  />
                  <text
                    x={tx}
                    y={fBottom + 16}
                    textAnchor="middle"
                    fontSize="8.9"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tVal}%
                  </text>
                </g>
              );
            })}

            {/* Eixos principais */}
            <line
              x1={fLeft}
              y1={fBottom}
              x2={fRight}
              y2={fBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />
            <line
              x1={fLeft}
              y1={fTop}
              x2={fLeft}
              y2={fBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />

            {/* Linha vertical do ponto ótimo dinâmico τ* */}
            <line
              x1={optTaxX}
              y1={fTop - 4}
              x2={optTaxX}
              y2={fBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.1"
              strokeDasharray="3 3"
            />
            <text
              x={optTaxX}
              y={fTop - 9}
              textAnchor="middle"
              fontSize="8.4"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              τ* = {formatPt(sim.dynamicOptimalTaxPct, 1)}%
            </text>

            {/* Curva de referência: Alta coesão (G1–G2) */}
            <path
              d={highRevPath}
              fill="none"
              stroke="var(--chart-3, #007556)"
              strokeWidth="1.8"
              strokeDasharray="5 3.5"
              strokeOpacity="0.9"
            />
            <circle
              cx={mapTaxX(35)}
              cy={mapRevY(17.5)}
              r="3"
              fill="var(--chart-3, #007556)"
            />

            {/* Curva de referência: Baixa coesão (G3–G4) */}
            <path
              d={lowRevPath}
              fill="none"
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth="1.9"
              strokeDasharray="2.5 3"
              strokeOpacity="0.9"
            />
            <circle
              cx={mapTaxX(25)}
              cy={mapRevY(9.375)}
              r="3"
              fill="var(--chart-4, #9c3a70)"
            />

            {/* Curva dinâmica interpolada */}
            <path
              d={dynRevPath}
              fill="none"
              stroke={dynStroke}
              strokeWidth="2.6"
              strokeLinecap="round"
            />

            {/* Marcador do pico ótimo dinâmico */}
            <circle
              cx={optTaxX}
              cy={optRevY}
              r="4"
              fill="var(--surface)"
              stroke={dynStroke}
              strokeWidth="2"
            />

            {/* Linha vertical e marcador da alíquota atual */}
            <line
              x1={curTaxX}
              y1={curRevY}
              x2={curTaxX}
              y2={fBottom}
              stroke={dynStroke}
              strokeWidth="1.2"
              strokeDasharray="3 3"
            />
            <circle
              cx={curTaxX}
              cy={curRevY}
              r="7.5"
              fill={dynStroke}
              fillOpacity="0.2"
            />
            <circle
              cx={curTaxX}
              cy={curRevY}
              r="4.8"
              fill={dynStroke}
              stroke="var(--surface)"
              strokeWidth="1.8"
            />

            {/* Callout pill do ponto atual */}
            <rect
              x={fPillX}
              y={fPillY}
              width={fPillW}
              height={fPillH}
              rx="6"
              fill="var(--surface-elevated, var(--paper))"
              stroke={dynStroke}
              strokeWidth="1.2"
            />
            <text
              x={fPillX + 8}
              y={fPillY + 13.5}
              fontSize="8.3"
              fontWeight="600"
              fill={sim.inContractionZone ? 'var(--warn)' : 'var(--muted)'}
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              {sim.inContractionZone ? 'Contração · ' : 'Atual · '}τ ={' '}
              {formatPt(taxRatePct, 0)}%
            </text>
            <text
              x={fPillX + 8}
              y={fPillY + 27}
              fontSize="9.8"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              R(τ) = {formatPt(sim.currentRevenue, 2)}
            </text>

            <text
              x={(fLeft + fRight) / 2}
              y={238}
              textAnchor="middle"
              fontSize="8.9"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Alíquota tributária τ (%) · Refs.: Alta (35% → 17,50) · Baixa (25% → 9,38)
            </text>
          </svg>
        </div>
      </div>

      <div
        className="kafl-diagnosis"
        data-tone={sim.inContractionZone ? 'warn' : undefined}
        aria-live="polite"
      >
        <div className="kafl-diagnosis-tag">
          Diagnóstico khalduniano · {sim.regimeTag}
        </div>
        <p>{sim.diagnosis}</p>
      </div>

      <p className="kafl-footnote">
        Modelo analítico pedagógico sincronizado com o gráfico da curva fiscal do
        capítulo a partir da <em>Muqaddimah</em> de
        Ibn Khaldun (1377, Capítulo III, Seção 36): a curva de referência de alta coesão
        (G1–G2) usa <em>B</em>
        <sub>alta</sub>(τ) = 100 · max(0, 1 − τ/70) (pico em τ* = 35% com{' '}
        <em>R</em> = 17,50), e a de baixa coesão (G3–G4) usa <em>B</em>
        <sub>baixa</sub>(τ) = 75 · max(0, 1 − τ/50) (pico em τ* = 25% com{' '}
        <em>R</em> = 9,38, caindo a 3,38 em 45% e 0 a partir de 50%). Trata-se de uma
        formalização didática do mecanismo causal descrito por Ibn Khaldun, e não de
        estatística fiscal medieval direta.
      </p>
    </div>
  );
}

export const khaldunAsabiyyaFiscalLabWidget: WidgetDefinition<KhaldunAsabiyyaFiscalProps> =
  {
    id: 'khaldun-asabiyya-fiscal-lab',
    bookSlug: 'magrebe-medieval',
    kind: 'interactive_lab',
    title: 'Ciclo de 4 gerações (’asabiyya) e curva fiscal de Ibn Khaldun',
    propsSchema: khaldunAsabiyyaFiscalPropsSchema,
    defaultProps: KHALDUN_ASABIYYA_FISCAL_DEFAULT_PROPS,
    Component: KhaldunAsabiyyaFiscalLabComponent,
  };

export default khaldunAsabiyyaFiscalLabWidget;
