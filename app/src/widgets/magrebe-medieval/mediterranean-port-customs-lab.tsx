import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const mediterraneanPortCustomsPropsSchema = z
  .object({
    port: z.enum(['bejaia', 'tunis']).default('bejaia'),
    tariffPct: z.number().min(2).max(15).default(10),
    corsairIntensity: z.number().min(0).max(100).default(20),
    treatyPartner: z.enum(['pisa_genoa', 'aragon', 'none']).default('pisa_genoa'),
  })
  .strict();

export type MediterraneanPortCustomsProps = z.infer<
  typeof mediterraneanPortCustomsPropsSchema
>;

export const MEDITERRANEAN_PORT_CUSTOMS_DEFAULT_PROPS: MediterraneanPortCustomsProps = {
  port: 'bejaia',
  tariffPct: 10,
  corsairIntensity: 20,
  treatyPartner: 'pisa_genoa',
};

export interface PortCustomsPreset {
  id: 'bejaia_pisan_xiii' | 'tunis_hafsid_stable' | 'corsair_crisis_xv';
  label: string;
  params: MediterraneanPortCustomsProps;
}

export const PORT_CUSTOMS_PRESETS: readonly PortCustomsPreset[] = [
  {
    id: 'bejaia_pisan_xiii',
    label: 'Bugia sob tratado pisano (c = 20)',
    params: {
      port: 'bejaia',
      tariffPct: 10,
      corsairIntensity: 20,
      treatyPartner: 'pisa_genoa',
    },
  },
  {
    id: 'tunis_hafsid_stable',
    label: 'Túnis háfsida estável',
    params: {
      port: 'tunis',
      tariffPct: 10,
      corsairIntensity: 20,
      treatyPartner: 'aragon',
    },
  },
  {
    id: 'corsair_crisis_xv',
    label: 'Escalada de corso (c = 70)',
    params: {
      port: 'bejaia',
      tariffPct: 10,
      corsairIntensity: 70,
      treatyPartner: 'pisa_genoa',
    },
  },
] as const;

export interface CustomsCurvePoint {
  tariffPct: number;
  revenueK: number;
  baselineRevenueK: number;
  ships: number;
}

export interface TradeCommodityBar {
  id: string;
  label: string;
  direction: 'export' | 'import';
  valueK: number;
  sharePct: number;
}

export interface PortCustomsSimulationResult {
  portLabel: string;
  portSubtitle: string;
  treatyLabel: string;
  effectiveCorsair: number;
  demandFactor: number;
  effectiveV0K: number;
  shipsPerYear: number;
  totalVolumeK: number;
  exportsK: number;
  importsK: number;
  tradeBalanceK: number;
  customsRevenueK: number;
  goldEquivKg: number;
  baselineRevenueAtCurrentTauK: number;
  optimalTariffPct: number;
  maxRevenueK: number;
  riskPremiumPct: number;
  curve: CustomsCurvePoint[];
  exportBars: TradeCommodityBar[];
  importBars: TradeCommodityBar[];
  regimeTag: string;
  diagnosis: string;
}

const ALPHA_TARIFF_SENSITIVITY = 0.03;
const BETA_CORSAIR_SENSITIVITY = 0.005;
const MITHQAL_GRAMS = 4.25;

interface PortProfile {
  label: string;
  shortLabel: string;
  subtitle: string;
  baseVolumeK: number;
  cargoPerShipK: number;
  exportShareBase: number;
  exportWeights: {
    wool: number;
    wax: number;
    hides: number;
    coralGold: number;
  };
  importWeights: {
    textiles: number;
    grain: number;
    silver: number;
  };
}

const PORT_PROFILES: Record<MediterraneanPortCustomsProps['port'], PortProfile> = {
  bejaia: {
    label: 'Bugia (Béjaïa)',
    shortLabel: 'Bugia',
    subtitle: 'Entreposto da Cabília e dos funduqs pisanos/genoveses (V₀ = 200 mil din.)',
    baseVolumeK: 200,
    cargoPerShipK: 1.6,
    exportShareBase: 0.525,
    exportWeights: {
      wool: 0.33,
      wax: 0.29,
      hides: 0.22,
      coralGold: 0.16,
    },
    importWeights: {
      textiles: 0.44,
      grain: 0.27,
      silver: 0.29,
    },
  },
  tunis: {
    label: 'Túnis (Háfsida)',
    shortLabel: 'Túnis',
    subtitle: 'Capital háfsida (La Goulette) e eixo Sicília–Aragão (V₀ = 260 mil din.)',
    baseVolumeK: 260,
    cargoPerShipK: 1.8,
    exportShareBase: 0.535,
    exportWeights: {
      wool: 0.29,
      wax: 0.19,
      hides: 0.26,
      coralGold: 0.26,
    },
    importWeights: {
      textiles: 0.41,
      grain: 0.33,
      silver: 0.26,
    },
  },
};

interface TreatyProfile {
  label: string;
  shortLabel: string;
  volumeMult: number;
  noTreatyPremiumPct: number;
}

const TREATY_PROFILES: Record<
  MediterraneanPortCustomsProps['treatyPartner'],
  TreatyProfile
> = {
  pisa_genoa: {
    label: 'Pisa & Gênova',
    shortLabel: 'Pisa & Gênova (1,00×)',
    volumeMult: 1.0,
    noTreatyPremiumPct: 0,
  },
  aragon: {
    label: 'Coroa de Aragão',
    shortLabel: 'Aragão (0,95×)',
    volumeMult: 0.95,
    noTreatyPremiumPct: 0,
  },
  none: {
    label: 'Sem tratado consular',
    shortLabel: 'Sem tratado (0,75×)',
    volumeMult: 0.75,
    noTreatyPremiumPct: 3.5,
  },
};

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function formatPt(value: number, digits = 1): string {
  const factor = Math.pow(10, digits);
  const rounded = Math.round((value + Math.sign(value) * 1e-12) * factor) / factor;
  const safe = Object.is(rounded, -0) ? 0 : rounded;
  const parts = safe.toFixed(digits).split('.');
  parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, '.');
  return digits > 0 ? `${parts[0]},${parts[1]}` : parts[0];
}

function formatRevK(value: number): string {
  const scaled = value * 100;
  const hasThirdDecimal = Math.abs(scaled - Math.round(scaled)) > 0.05;
  return formatPt(value, hasThirdDecimal ? 3 : 2);
}

function formatSignedK(value: number): string {
  const rounded = Math.round(value * 10) / 10;
  const safe = Object.is(rounded, -0) ? 0 : rounded;
  const prefix = safe > 0.04 ? '+' : safe < -0.04 ? '−' : '';
  return `${prefix}${formatPt(Math.abs(safe), 1)} mil din.`;
}

function computeShipsAndRevenue(
  port: MediterraneanPortCustomsProps['port'],
  tariffPct: number,
  corsairIntensity: number,
  treatyPartner: MediterraneanPortCustomsProps['treatyPartner'],
): {
  ships: number;
  volumeK: number;
  revenueK: number;
  demandFactor: number;
  effectiveV0K: number;
  goldEquivKg: number;
} {
  const portProf = PORT_PROFILES[port];
  const treatyProf = TREATY_PROFILES[treatyPartner];
  const tau = clamp(tariffPct, 2, 15);
  const c = clamp(corsairIntensity, 0, 100);

  // Modelo linear-parabólico do Cap. 18 (cap18_verify.py e apendice-c):
  // V(tau, c) = V_0 * max(0, 1 - 0,03 * tau - 0,005 * c)
  // R_alf(tau, c) = (tau / 100) * V(tau, c)
  const effectiveV0K = portProf.baseVolumeK * treatyProf.volumeMult;
  const demandFactor = Math.max(
    0,
    1 - ALPHA_TARIFF_SENSITIVITY * tau - BETA_CORSAIR_SENSITIVITY * c,
  );
  const volumeK = effectiveV0K * demandFactor;
  const revenueK = (tau / 100) * volumeK;
  const ships = volumeK / portProf.cargoPerShipK;
  const goldEquivKg = revenueK * MITHQAL_GRAMS;

  return { ships, volumeK, revenueK, demandFactor, effectiveV0K, goldEquivKg };
}

export function simulatePortCustoms(
  params: MediterraneanPortCustomsProps,
): PortCustomsSimulationResult {
  const portProf = PORT_PROFILES[params.port];
  const treatyProf = TREATY_PROFILES[params.treatyPartner];
  const tau = clamp(params.tariffPct, 2, 15);
  const corsair = clamp(params.corsairIntensity, 0, 100);

  const current = computeShipsAndRevenue(
    params.port,
    tau,
    corsair,
    params.treatyPartner,
  );

  // Referência estável do mesmo porto (Cenário A do Cap. 18): tratado Pisa & Gênova (1,00x) e corso c = 20
  const baselineAtCurrent = computeShipsAndRevenue(
    params.port,
    tau,
    20,
    'pisa_genoa',
  );

  // Ótimo analítico: tau*(c) = (1 - 0,005 * c) / 0,06, recortado ao intervalo [2%, 15%]
  const analyticalOptimal = Math.max(
    0,
    (1 - BETA_CORSAIR_SENSITIVITY * corsair) / (2 * ALPHA_TARIFF_SENSITIVITY),
  );
  const optimalTariffPct = clamp(analyticalOptimal, 2, 15);
  const optimalPoint = computeShipsAndRevenue(
    params.port,
    optimalTariffPct,
    corsair,
    params.treatyPartner,
  );

  const riskPremiumPct = 2.4 + 0.175 * corsair + treatyProf.noTreatyPremiumPct;

  const curve: CustomsCurvePoint[] = [];
  for (let step = 0; step <= 26; step += 1) {
    const tVal = 2 + step * 0.5;
    const pt = computeShipsAndRevenue(
      params.port,
      tVal,
      corsair,
      params.treatyPartner,
    );
    const basePt = computeShipsAndRevenue(params.port, tVal, 20, 'pisa_genoa');
    curve.push({
      tariffPct: tVal,
      revenueK: pt.revenueK,
      baselineRevenueK: basePt.revenueK,
      ships: pt.ships,
    });
  }

  // Decomposição estilizada da pauta comercial (exportações magrebinas vs. importações europeias)
  const aragonGrainShift = params.treatyPartner === 'aragon' ? -0.015 : 0;
  const corsairExportShift = -0.00025 * corsair;
  const exportShare = clamp(
    portProf.exportShareBase + aragonGrainShift + corsairExportShift,
    0.45,
    0.58,
  );
  const exportsK = current.volumeK * exportShare;
  const importsK = current.volumeK * (1 - exportShare);
  const tradeBalanceK = exportsK - importsK;

  const exportBars: TradeCommodityBar[] = [
    {
      id: 'wool',
      label: 'Lã (suf)',
      direction: 'export',
      valueK: exportsK * portProf.exportWeights.wool,
      sharePct: portProf.exportWeights.wool * 100,
    },
    {
      id: 'wax',
      label: 'Cera (sham’)',
      direction: 'export',
      valueK: exportsK * portProf.exportWeights.wax,
      sharePct: portProf.exportWeights.wax * 100,
    },
    {
      id: 'hides',
      label: 'Couros e peles',
      direction: 'export',
      valueK: exportsK * portProf.exportWeights.hides,
      sharePct: portProf.exportWeights.hides * 100,
    },
    {
      id: 'coral_gold',
      label: 'Coral e ouro',
      direction: 'export',
      valueK: exportsK * portProf.exportWeights.coralGold,
      sharePct: portProf.exportWeights.coralGold * 100,
    },
  ];

  const importBars: TradeCommodityBar[] = [
    {
      id: 'textiles',
      label: 'Tecidos europeus',
      direction: 'import',
      valueK: importsK * portProf.importWeights.textiles,
      sharePct: portProf.importWeights.textiles * 100,
    },
    {
      id: 'grain',
      label: 'Cereais e víveres',
      direction: 'import',
      valueK: importsK * portProf.importWeights.grain,
      sharePct: portProf.importWeights.grain * 100,
    },
    {
      id: 'silver',
      label: 'Prata e metais',
      direction: 'import',
      valueK: importsK * portProf.importWeights.silver,
      sharePct: portProf.importWeights.silver * 100,
    },
  ];

  let regimeTag: string;
  let diagnosis: string;

  if (corsair >= 60 && params.treatyPartner === 'none') {
    regimeTag = 'Ruptura diplomática e retração por corso';
    diagnosis = `Sem tratado consular (escala 0,75×) e sob corso intenso (c = ${formatPt(corsair, 0)}), o volume tributável em ${portProf.label} retrai para ${formatPt(current.volumeK, 1)} mil dinares/ano (~${formatPt(current.ships, 0)} navios). Mesmo cobrando ${formatPt(tau, 1)}%, o diwan al-bahr arrecada apenas ${formatRevK(current.revenueK)} mil dinares — queda severa frente aos ${formatRevK(baselineAtCurrent.revenueK)} mil dinares do cenário de paz contratual (c = 20).`;
  } else if (corsair >= 60) {
    const dropPct =
      baselineAtCurrent.revenueK > 0
        ? (1 - current.revenueK / baselineAtCurrent.revenueK) * 100
        : 0;
    regimeTag = 'Pressão de corso sobre a navegação regular';
    diagnosis = `A escalada do corso (c = ${formatPt(corsair, 0)}) contrai a demanda mercantil para ${formatPt(current.volumeK, 1)} mil dinares e derruba a receita do diwan al-bahr para ${formatRevK(current.revenueK)} mil dinares/ano (variação de −${formatPt(Math.max(0, dropPct), 2)}% frente ao cenário base c = 20 com mesma tarifa). O ótimo fiscal recua para τ* = ${formatPt(optimalTariffPct, 1)}% (teto de ${formatRevK(optimalPoint.revenueK)} mil dinares): forçar tarifas maiores acelera o desvio de comboios.`;
  } else if (params.treatyPartner === 'none') {
    regimeTag = 'Vulnerabilidade sem funduq nem salvo-conduto';
    diagnosis = `Sem acordo formal de funduq e jurisdição consular, a base potencial encolhe para 75% (V₀ efetivo = ${formatPt(current.effectiveV0K, 0)} mil dinares) e o prêmio de risco sobe para ${formatPt(riskPremiumPct, 1)}%. Mesmo mantendo a tarifa em ${formatPt(tau, 1)}%, a arrecadação recua para ${formatRevK(current.revenueK)} mil dinares — explicando por que sultões háfsidas e governadores de Bugia renovavam continuamente tratados de paz marítima.`;
  } else if (tau > optimalTariffPct + 0.8) {
    regimeTag = 'Tarifa acima do ótimo alfandegário (desvio de rotas)';
    diagnosis = `A alíquota de ${formatPt(tau, 1)}% supera o ótimo analítico (τ* = ${formatPt(optimalTariffPct, 1)}%) para c = ${formatPt(corsair, 0)}. O ganho marginal por navio não compensa a retração do volume (${formatPt(current.volumeK, 1)} mil dinares), derrubando a receita de ${formatRevK(optimalPoint.revenueK)} para ${formatRevK(current.revenueK)} mil dinares/ano.`;
  } else if (tau < 8.5) {
    regimeTag = 'Tarifa preferencial ampliando o movimento portuário';
    diagnosis = `Com tarifa reduzida (${formatPt(tau, 1)}%) sob tratado com ${treatyProf.label}, ${portProf.label} expande o volume comercial para ${formatPt(current.volumeK, 1)} mil dinares (~${formatPt(current.ships, 0)} navios/ano), arrecadando ${formatRevK(current.revenueK)} mil dinares (pico de ${formatRevK(optimalPoint.revenueK)} mil em τ* = ${formatPt(optimalTariffPct, 1)}%). Isenções parciais eram aplicadas na prática a cereais em carestias e a lingotes de prata.`;
  } else {
    regimeTag = 'Equilíbrio diplomático do ’ushr e dos funduqs';
    diagnosis = `Em ${portProf.label} sob tratado com ${treatyProf.label}, com corso moderado (c = ${formatPt(corsair, 0)}) e tarifa de ${formatPt(tau, 1)}%, o volume tributável atinge ${formatPt(current.volumeK, 1)} mil dinares/ano e a receita do diwan al-bahr soma ${formatRevK(current.revenueK)} mil dinares (≈ ${formatPt(current.goldEquivKg, 1)} kg de ouro; ótimo τ* = ${formatPt(optimalTariffPct, 1)}% com teto de ${formatRevK(optimalPoint.revenueK)} mil). É nesse arranjo estável que mercadores pisanos — como o círculo de Leonardo Fibonacci em Bugia — integraram o Magrebe ao Mediterrâneo latino.`;
  }

  return {
    portLabel: portProf.label,
    portSubtitle: portProf.subtitle,
    treatyLabel: treatyProf.label,
    effectiveCorsair: corsair,
    demandFactor: current.demandFactor,
    effectiveV0K: current.effectiveV0K,
    shipsPerYear: current.ships,
    totalVolumeK: current.volumeK,
    exportsK,
    importsK,
    tradeBalanceK,
    customsRevenueK: current.revenueK,
    goldEquivKg: current.goldEquivKg,
    baselineRevenueAtCurrentTauK: baselineAtCurrent.revenueK,
    optimalTariffPct,
    maxRevenueK: optimalPoint.revenueK,
    riskPremiumPct,
    curve,
    exportBars,
    importBars,
    regimeTag,
    diagnosis,
  };
}

function isPresetActive(
  current: MediterraneanPortCustomsProps,
  preset: MediterraneanPortCustomsProps,
): boolean {
  return (
    current.port === preset.port &&
    current.treatyPartner === preset.treatyPartner &&
    Math.abs(current.tariffPct - preset.tariffPct) < 0.25 &&
    Math.abs(current.corsairIntensity - preset.corsairIntensity) < 1
  );
}

function MediterraneanPortCustomsLabComponent(
  props: MediterraneanPortCustomsProps,
) {
  const uid = useId();
  const [port, setPort] = useState<MediterraneanPortCustomsProps['port']>(
    props.port,
  );
  const [tariffPct, setTariffPct] = useState<number>(props.tariffPct);
  const [corsairIntensity, setCorsairIntensity] = useState<number>(
    props.corsairIntensity,
  );
  const [treatyPartner, setTreatyPartner] = useState<
    MediterraneanPortCustomsProps['treatyPartner']
  >(props.treatyPartner);

  useEffect(() => {
    setPort(props.port);
  }, [props.port]);

  useEffect(() => {
    setTariffPct(props.tariffPct);
  }, [props.tariffPct]);

  useEffect(() => {
    setCorsairIntensity(props.corsairIntensity);
  }, [props.corsairIntensity]);

  useEffect(() => {
    setTreatyPartner(props.treatyPartner);
  }, [props.treatyPartner]);

  const currentParams = useMemo<MediterraneanPortCustomsProps>(
    () => ({ port, tariffPct, corsairIntensity, treatyPartner }),
    [port, tariffPct, corsairIntensity, treatyPartner],
  );

  const sim = useMemo(() => simulatePortCustoms(currentParams), [currentParams]);

  const applyPreset = (preset: PortCustomsPreset) => {
    setPort(preset.params.port);
    setTariffPct(preset.params.tariffPct);
    setCorsairIntensity(preset.params.corsairIntensity);
    setTreatyPartner(preset.params.treatyPartner);
  };

  const handleReset = () => {
    setPort(props.port);
    setTariffPct(props.tariffPct);
    setCorsairIntensity(props.corsairIntensity);
    setTreatyPartner(props.treatyPartner);
  };

  // --- Geometria Painel ①: Curva de Receita Alfandegária R_alf(τ) ---
  const cLeft = 56;
  const cRight = 400;
  const cTop = 36;
  const cBottom = 204;
  const cW = cRight - cLeft;
  const cH = cBottom - cTop;

  const maxCurveRev = Math.max(
    ...sim.curve.map((pt) => Math.max(pt.revenueK, pt.baselineRevenueK)),
    10,
  );
  const yMax = Math.ceil((maxCurveRev * 1.15) / 5) * 5;
  const yTicks = [0, yMax * 0.25, yMax * 0.5, yMax * 0.75, yMax];
  const xTicks = [2, 5, 8, 10, 12, 15];

  const mapX = (tauVal: number) => cLeft + ((tauVal - 2) / 13) * cW;
  const mapY = (revK: number) => cBottom - (clamp(revK, 0, yMax) / yMax) * cH;

  const activePathD = sim.curve
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapX(pt.tariffPct).toFixed(1)} ${mapY(pt.revenueK).toFixed(1)}`,
    )
    .join(' ');

  const baselinePathD = sim.curve
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapX(pt.tariffPct).toFixed(1)} ${mapY(pt.baselineRevenueK).toFixed(1)}`,
    )
    .join(' ');

  const curX = mapX(tariffPct);
  const curY = mapY(sim.customsRevenueK);
  const optX = mapX(sim.optimalTariffPct);
  const optY = mapY(sim.maxRevenueK);
  const ushrX = mapX(10);

  // Posição segura do callout pill sem sobrepor curva nem bordas
  const pillW = 132;
  const pillH = 32;
  const pillPlaceLeft = tariffPct > 9.5;
  const pillX = clamp(
    pillPlaceLeft ? curX - pillW - 10 : curX + 10,
    cLeft + 4,
    cRight - pillW - 4,
  );
  const pillY = clamp(
    curY < cTop + 50 ? curY + 12 : curY - pillH - 10,
    cTop + 6,
    cBottom - pillH - 6,
  );

  const curveColor =
    corsairIntensity >= 60 ? 'var(--warn)' : 'var(--chart-1, #006ba4)';

  // --- Geometria Painel ②: Barras horizontais de pauta comercial ---
  const barLabelX = 114;
  const barStartX = 122;
  const barMaxW = 204;
  const maxItemVal = Math.max(
    ...sim.exportBars.map((b) => b.valueK),
    ...sim.importBars.map((b) => b.valueK),
    1,
  );

  return (
    <div
      className="mpcl-root"
      role="region"
      aria-label="Laboratório interativo da alfândega marítima e dos funduqs em Bugia e Túnis"
    >
      <style>{`
        .mpcl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .mpcl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .mpcl-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem;
        }
        .mpcl-btn {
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
        .mpcl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .mpcl-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .mpcl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .mpcl-btn--reset:hover {
          color: var(--ink);
        }
        .mpcl-btn:focus-visible,
        .mpcl-seg-btn:focus-visible,
        .mpcl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .mpcl-controls-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem 1.35rem;
          padding: 0.85rem 0;
          border-bottom: 1px solid var(--line);
        }
        .mpcl-control {
          min-width: 0;
        }
        .mpcl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.5rem;
          margin-bottom: 0.3rem;
        }
        .mpcl-label {
          font-size: 0.82rem;
          font-weight: 600;
          color: var(--ink);
        }
        .mpcl-control-hint {
          font-size: 0.72rem;
          color: var(--muted);
          margin-top: 0.22rem;
          line-height: 1.35;
        }
        .mpcl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.1rem 0.5rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .mpcl-segmented {
          display: flex;
          flex-wrap: wrap;
          gap: 0.38rem;
        }
        .mpcl-seg-btn {
          flex: 1 1 auto;
          min-height: 44px;
          padding: 0.4rem 0.62rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: var(--surface);
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 0.78rem;
          font-weight: 600;
          cursor: pointer;
          text-align: center;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .mpcl-seg-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .mpcl-seg-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .mpcl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          min-height: 44px;
          display: block;
        }
        .mpcl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.55rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .mpcl-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.58rem 0.68rem;
          min-width: 0;
        }
        .mpcl-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .mpcl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.02rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .mpcl-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .mpcl-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .mpcl-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.18rem;
          line-height: 1.25;
        }
        .mpcl-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .mpcl-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.68rem 0.72rem 0.58rem;
          min-width: 0;
        }
        .mpcl-panel-title {
          font-size: 0.79rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.16rem;
          line-height: 1.3;
        }
        .mpcl-panel-sub {
          font-size: 0.71rem;
          color: var(--muted);
          margin: 0 0 0.42rem;
          line-height: 1.35;
        }
        .mpcl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.8rem;
          margin: 0 0 0.35rem;
          font-size: 0.7rem;
          color: var(--muted);
        }
        .mpcl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.32rem;
        }
        .mpcl-swatch-line {
          width: 16px;
          height: 3px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .mpcl-swatch-dashed {
          width: 16px;
          height: 0;
          border-top: 2px dashed var(--muted);
          flex-shrink: 0;
        }
        .mpcl-swatch-box {
          width: 10px;
          height: 10px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .mpcl-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .mpcl-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.68rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .mpcl-diagnosis[data-tone="warn"] {
          border-left-color: var(--warn);
          background: var(--warn-soft);
        }
        .mpcl-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.22rem;
        }
        .mpcl-diagnosis[data-tone="warn"] .mpcl-diagnosis-tag {
          color: var(--warn);
        }
        .mpcl-diagnosis p {
          margin: 0;
        }
        .mpcl-footnote {
          margin: 0.55rem 0 0;
          font-size: 0.72rem;
          line-height: 1.45;
          color: var(--muted);
        }
        @media (max-width: 740px) {
          .mpcl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .mpcl-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .mpcl-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.75rem;
          }
        }
      `}</style>

      <div className="mpcl-header">
        <div
          className="mpcl-presets"
          role="group"
          aria-label="Cenários históricos de portos e tratados"
        >
          {PORT_CUSTOMS_PRESETS.map((preset) => {
            const active = isPresetActive(currentParams, preset.params);
            return (
              <button
                key={preset.id}
                type="button"
                className="mpcl-btn"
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
          className="mpcl-btn mpcl-btn--reset"
          onClick={handleReset}
          aria-label="Restaurar parâmetros iniciais do laboratório portuário"
        >
          Resetar
        </button>
      </div>

      <div className="mpcl-controls-grid">
        <div className="mpcl-control">
          <div className="mpcl-control-top">
            <span className="mpcl-label" id={`${uid}-port-lbl`}>
              Porto magrebino
            </span>
            <span className="mpcl-pill">{sim.portLabel}</span>
          </div>
          <div
            className="mpcl-segmented"
            role="group"
            aria-labelledby={`${uid}-port-lbl`}
          >
            <button
              type="button"
              className="mpcl-seg-btn"
              data-active={port === 'bejaia'}
              aria-pressed={port === 'bejaia'}
              onClick={() => setPort('bejaia')}
            >
              Bugia (Béjaïa)
            </button>
            <button
              type="button"
              className="mpcl-seg-btn"
              data-active={port === 'tunis'}
              aria-pressed={port === 'tunis'}
              onClick={() => setPort('tunis')}
            >
              Túnis (Háfsida)
            </button>
          </div>
          <div className="mpcl-control-hint">{sim.portSubtitle}.</div>
        </div>

        <div className="mpcl-control">
          <div className="mpcl-control-top">
            <span className="mpcl-label" id={`${uid}-treaty-lbl`}>
              Tratado diplomático e <em>funduq</em>
            </span>
            <span className="mpcl-pill">{TREATY_PROFILES[treatyPartner].shortLabel}</span>
          </div>
          <div
            className="mpcl-segmented"
            role="group"
            aria-labelledby={`${uid}-treaty-lbl`}
          >
            {(
              [
                ['pisa_genoa', 'Pisa & Gênova'],
                ['aragon', 'Coroa de Aragão'],
                ['none', 'Sem tratado'],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                className="mpcl-seg-btn"
                data-active={treatyPartner === key}
                aria-pressed={treatyPartner === key}
                onClick={() => setTreatyPartner(key)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="mpcl-control-hint">
            Tratados garantiam salvo-conduto, cônsul e <em>funduq</em> murado contra represálias.
          </div>
        </div>

        <div className="mpcl-control">
          <div className="mpcl-control-top">
            <label className="mpcl-label" htmlFor={`${uid}-tariff`}>
              Tarifa alfandegária (τ)
            </label>
            <span className="mpcl-pill">{formatPt(tariffPct, 1)}%</span>
          </div>
          <input
            id={`${uid}-tariff`}
            className="mpcl-range"
            type="range"
            min={2}
            max={15}
            step={0.5}
            value={tariffPct}
            aria-label="Tarifa alfandegária percentual cobrada pelo diwan al-bahr"
            onChange={(e) => setTariffPct(Number(e.target.value))}
          />
          <div className="mpcl-control-hint">
            Padrão clássico: 10,0% (<em>’ushr</em>); ótimo estimado neste cenário: τ* ={' '}
            {formatPt(sim.optimalTariffPct, 1)}%.
          </div>
        </div>

        <div className="mpcl-control">
          <div className="mpcl-control-top">
            <label className="mpcl-label" htmlFor={`${uid}-corsair`}>
              Intensidade de corso marítimo (c)
            </label>
            <span className="mpcl-pill">{formatPt(corsairIntensity, 0)} / 100</span>
          </div>
          <input
            id={`${uid}-corsair`}
            className="mpcl-range"
            type="range"
            min={0}
            max={100}
            step={5}
            value={corsairIntensity}
            aria-label="Intensidade de corso marítimo de zero a cem"
            onChange={(e) => setCorsairIntensity(Number(e.target.value))}
          />
          <div className="mpcl-control-hint">
            Índice de insegurança marítima c ∈ [0, 100]: fator de demanda atual ={' '}
            {formatPt(sim.demandFactor * 100, 1)}% de V₀ efetivo ({formatPt(sim.effectiveV0K, 0)}{' '}
            mil din.).
          </div>
        </div>
      </div>

      <div className="mpcl-metrics" aria-live="polite">
        <div className="mpcl-metric">
          <div className="mpcl-metric-label">Navios europeus / ano</div>
          <div
            className="mpcl-metric-value"
            data-tone={
              sim.shipsPerYear >= 90
                ? 'ok'
                : sim.shipsPerYear < 45
                  ? 'warn'
                  : undefined
            }
          >
            {formatPt(sim.shipsPerYear, 0)} navios
          </div>
          <div className="mpcl-metric-sub">
            {PORT_PROFILES[port].shortLabel} · {TREATY_PROFILES[treatyPartner].shortLabel}
          </div>
        </div>

        <div className="mpcl-metric">
          <div className="mpcl-metric-label">Volume comercial anual</div>
          <div className="mpcl-metric-value">
            {formatPt(sim.totalVolumeK, 1)} mil din.
          </div>
          <div className="mpcl-metric-sub">
            Saldo magrebino: {formatSignedK(sim.tradeBalanceK)}
          </div>
        </div>

        <div className="mpcl-metric">
          <div className="mpcl-metric-label">
            Receita do <em>diwan al-bahr</em>
          </div>
          <div
            className="mpcl-metric-value"
            data-tone={
              sim.customsRevenueK >= sim.maxRevenueK * 0.85 && corsairIntensity < 55
                ? 'ok'
                : sim.customsRevenueK < sim.baselineRevenueAtCurrentTauK * 0.65
                  ? 'warn'
                  : undefined
            }
          >
            {formatRevK(sim.customsRevenueK)} mil din.
          </div>
          <div className="mpcl-metric-sub">
            Pico: {formatRevK(sim.maxRevenueK)} mil (τ* = {formatPt(sim.optimalTariffPct, 1)}%) ·{' '}
            {formatPt(sim.goldEquivKg, 1)} kg ouro
          </div>
        </div>

        <div className="mpcl-metric">
          <div className="mpcl-metric-label">Prêmio de risco marítimo</div>
          <div
            className="mpcl-metric-value"
            data-tone={
              sim.riskPremiumPct <= 6.5
                ? 'ok'
                : sim.riskPremiumPct >= 13
                  ? 'warn'
                  : undefined
            }
          >
            {formatPt(sim.riskPremiumPct, 1)}%
          </div>
          <div className="mpcl-metric-sub">
            Sobrecusto sobre carga (seguro e escolta)
          </div>
        </div>
      </div>

      <div className="mpcl-viz-grid">
        {/* Painel ①: Receita alfandegária R_alf(τ) vs. Tarifa τ */}
        <div className="mpcl-panel">
          <h4 className="mpcl-panel-title">
            ① Receita do <em>diwan al-bahr</em> vs. tarifa alfandegária (τ)
          </h4>
          <p className="mpcl-panel-sub">
            Deslocamento da curva fiscal sob tratados diplomáticos e surtos de corso.
          </p>
          <div className="mpcl-legend">
            <span className="mpcl-legend-item">
              <span
                className="mpcl-swatch-line"
                style={{ background: curveColor }}
              />
              Cenário atual
            </span>
            <span className="mpcl-legend-item">
              <span className="mpcl-swatch-dashed" />
              Referência estável (Pisa &amp; Gênova + c = 20)
            </span>
          </div>
          <svg
            className="mpcl-svg"
            viewBox="0 0 420 250"
            role="img"
            aria-label={`Gráfico da receita alfandegária de ${sim.portLabel} entre 2 por cento e 15 por cento de tarifa. Na tarifa atual de ${formatPt(tariffPct, 1)} por cento, a receita estimada é de ${formatPt(sim.customsRevenueK, 2)} mil dinares por ano, com ponto ótimo em ${formatPt(sim.optimalTariffPct, 1)} por cento.`}
          >
            {/* Grade horizontal e eixo Y */}
            {yTicks.map((tick) => {
              const ty = mapY(tick);
              return (
                <g key={`yt-${tick}`}>
                  <line
                    x1={cLeft}
                    y1={ty}
                    x2={cRight}
                    y2={ty}
                    stroke="var(--line)"
                    strokeWidth="1"
                  />
                  <text
                    x={cLeft - 8}
                    y={ty + 3.5}
                    textAnchor="end"
                    fontSize="9.2"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(tick, 0)}
                  </text>
                </g>
              );
            })}

            {/* Rótulo do eixo Y (no topo esquerdo, fora das barras/curvas) */}
            <text
              x={cLeft - 4}
              y={16}
              textAnchor="start"
              fontSize="8.8"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Receita (mil dinares/ano)
            </text>

            {/* Grade vertical e eixo X */}
            {xTicks.map((tVal) => {
              const tx = mapX(tVal);
              return (
                <g key={`xt-${tVal}`}>
                  <line
                    x1={tx}
                    y1={cTop}
                    x2={tx}
                    y2={cBottom}
                    stroke="var(--line)"
                    strokeWidth="0.8"
                    strokeDasharray={tVal === 10 ? '3 3' : undefined}
                    strokeOpacity={tVal === 10 ? 0.9 : 0.45}
                  />
                  <text
                    x={tx}
                    y={cBottom + 16}
                    textAnchor="middle"
                    fontSize="9.2"
                    fontWeight={tVal === 10 ? '700' : '500'}
                    fill={tVal === 10 ? 'var(--ink)' : 'var(--muted)'}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tVal}%
                  </text>
                </g>
              );
            })}

            {/* Marcação do 'ushr clássico (10%) no topo */}
            <text
              x={ushrX}
              y={cTop - 8}
              textAnchor="middle"
              fontSize="8.4"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              ’ushr (10%)
            </text>

            {/* Eixos principais */}
            <line
              x1={cLeft}
              y1={cBottom}
              x2={cRight}
              y2={cBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />
            <line
              x1={cLeft}
              y1={cTop}
              x2={cLeft}
              y2={cBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />

            {/* Curva de referência estável */}
            <path
              d={baselinePathD}
              fill="none"
              stroke="var(--muted)"
              strokeWidth="1.6"
              strokeDasharray="5 4"
              strokeOpacity="0.8"
            />

            {/* Curva ativa R_alf(τ) */}
            <path
              d={activePathD}
              fill="none"
              stroke={curveColor}
              strokeWidth="2.6"
              strokeLinecap="round"
            />

            {/* Marcador do ótimo τ* da curva ativa */}
            <circle
              cx={optX}
              cy={optY}
              r="4.2"
              fill="var(--surface)"
              stroke={curveColor}
              strokeWidth="2"
            />

            {/* Linha guia vertical até o estado atual */}
            <line
              x1={curX}
              y1={curY}
              x2={curX}
              y2={cBottom}
              stroke={curveColor}
              strokeWidth="1.2"
              strokeDasharray="3 3"
              strokeOpacity="0.85"
            />

            {/* Ponto do estado atual */}
            <circle
              cx={curX}
              cy={curY}
              r="7.5"
              fill={curveColor}
              fillOpacity="0.2"
            />
            <circle
              cx={curX}
              cy={curY}
              r="4.8"
              fill={curveColor}
              stroke="var(--surface)"
              strokeWidth="1.8"
            />

            {/* Callout pill do ponto atual */}
            <rect
              x={pillX}
              y={pillY}
              width={pillW}
              height={pillH}
              rx="6"
              fill="var(--surface-elevated, var(--paper))"
              stroke={curveColor}
              strokeWidth="1.2"
            />
            <text
              x={pillX + 8}
              y={pillY + 13}
              fontSize="8.4"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Tarifa τ = {formatPt(tariffPct, 1)}%
            </text>
            <text
              x={pillX + 8}
              y={pillY + 26}
              fontSize="9.8"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {formatRevK(sim.customsRevenueK)} mil din.
            </text>

            {/* Rótulo do eixo X */}
            <text
              x={(cLeft + cRight) / 2}
              y={238}
              textAnchor="middle"
              fontSize="9"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Alíquota alfandegária τ (%) · Ótimo atual τ* ={' '}
              {formatPt(sim.optimalTariffPct, 1)}%
            </text>
          </svg>
        </div>

        {/* Painel ②: Pauta comercial comparativa */}
        <div className="mpcl-panel">
          <h4 className="mpcl-panel-title">
            ② Pauta comercial anual de {PORT_PROFILES[port].shortLabel}
          </h4>
          <p className="mpcl-panel-sub">
            Exportações magrebinas ({formatPt(sim.exportsK, 1)} mil) vs. importações
            europeias ({formatPt(sim.importsK, 1)} mil din.).
          </p>
          <div className="mpcl-legend">
            <span className="mpcl-legend-item">
              <span
                className="mpcl-swatch-box"
                style={{ background: 'var(--chart-3, #007556)' }}
              />
              Exportações magrebinas
            </span>
            <span className="mpcl-legend-item">
              <span
                className="mpcl-swatch-box"
                style={{ background: 'var(--chart-2, #b85000)' }}
              />
              Importações europeias
            </span>
          </div>
          <svg
            className="mpcl-svg"
            viewBox="0 0 420 250"
            role="img"
            aria-label={`Barras horizontais da pauta comercial anual de ${sim.portLabel}: exportações magrebinas somam ${formatPt(sim.exportsK, 1)} mil dinares (lã, cera, couros e coral/ouro) e importações europeias somam ${formatPt(sim.importsK, 1)} mil dinares (tecidos, cereais e prata).`}
          >
            {/* Cabeçalho Exportações */}
            <text
              x={10}
              y={18}
              fontSize="9.2"
              fontWeight="700"
              fill="var(--chart-3, #007556)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              EXPORTAÇÕES MAGREBINAS
            </text>

            {sim.exportBars.map((bar, idx) => {
              const rowY = 28 + idx * 24;
              const width = Math.max(4, (bar.valueK / maxItemVal) * barMaxW);
              return (
                <g key={bar.id}>
                  <text
                    x={barLabelX}
                    y={rowY + 11.5}
                    textAnchor="end"
                    fontSize="9.3"
                    fontWeight="600"
                    fill="var(--ink)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {bar.label}
                  </text>
                  <rect
                    x={barStartX}
                    y={rowY}
                    width={barMaxW}
                    height="15"
                    rx="3"
                    fill="var(--line)"
                    fillOpacity="0.4"
                  />
                  <rect
                    x={barStartX}
                    y={rowY}
                    width={width}
                    height="15"
                    rx="3"
                    fill="var(--chart-3, #007556)"
                    fillOpacity="0.88"
                  />
                  <text
                    x={barStartX + barMaxW + 8}
                    y={rowY + 11.5}
                    textAnchor="start"
                    fontSize="9.1"
                    fontWeight="600"
                    fill="var(--ink)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(bar.valueK, 1)} mil
                  </text>
                </g>
              );
            })}

            {/* Divisória entre exportações e importações */}
            <line
              x1={10}
              y1={131}
              x2={410}
              y2={131}
              stroke="var(--line)"
              strokeWidth="1"
              strokeDasharray="4 3"
            />

            {/* Cabeçalho Importações */}
            <text
              x={10}
              y={149}
              fontSize="9.2"
              fontWeight="700"
              fill="var(--chart-2, #b85000)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              IMPORTAÇÕES EUROPEIAS
            </text>

            {sim.importBars.map((bar, idx) => {
              const rowY = 159 + idx * 24;
              const width = Math.max(4, (bar.valueK / maxItemVal) * barMaxW);
              return (
                <g key={bar.id}>
                  <text
                    x={barLabelX}
                    y={rowY + 11.5}
                    textAnchor="end"
                    fontSize="9.3"
                    fontWeight="600"
                    fill="var(--ink)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {bar.label}
                  </text>
                  <rect
                    x={barStartX}
                    y={rowY}
                    width={barMaxW}
                    height="15"
                    rx="3"
                    fill="var(--line)"
                    fillOpacity="0.4"
                  />
                  <rect
                    x={barStartX}
                    y={rowY}
                    width={width}
                    height="15"
                    rx="3"
                    fill="var(--chart-2, #b85000)"
                    fillOpacity="0.88"
                  />
                  <text
                    x={barStartX + barMaxW + 8}
                    y={rowY + 11.5}
                    textAnchor="start"
                    fontSize="9.1"
                    fontWeight="600"
                    fill="var(--ink)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(bar.valueK, 1)} mil
                  </text>
                </g>
              );
            })}

            {/* Rodapé interno limpo com valores em milhares de dinares */}
            <text
              x={210}
              y={241}
              textAnchor="middle"
              fontSize="8.7"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Valores estimados em milhares de dinares/ano · Saldo:{' '}
              {formatSignedK(sim.tradeBalanceK)}
            </text>
          </svg>
        </div>
      </div>

      <div
        className="mpcl-diagnosis"
        data-tone={
          corsairIntensity >= 60 || treatyPartner === 'none' ? 'warn' : undefined
        }
        aria-live="polite"
      >
        <div className="mpcl-diagnosis-tag">
          Leitura histórico-institucional · {sim.regimeTag}
        </div>
        <p>{sim.diagnosis}</p>
      </div>

      <p className="mpcl-footnote">
        Modelo analítico estilizado sincronizado com o Capítulo 18 e o Apêndice C a partir
        dos estudos documentais de Dominique Valérian (<em>Bougie, port maghrébin</em>,
        2006) e Robert Brunschvig (<em>La Berbérie orientale sous les Hafsides</em>, 1940).
        Usa V(τ, c) = V₀ · max(0, 1 − 0,03·τ − 0,005·c) e R<sub>alf</sub>(τ, c) = (τ/100) ·
        V(τ, c), com V₀ = 200 mil dinares em Bugia (260 mil em Túnis), escalas de tratado
        (1,00× Pisa &amp; Gênova; 0,95× Aragão; 0,75× sem tratado) e ótimo analítico τ*(c) =
        (1 − 0,005·c) / 0,06 recortado a [2%, 15%].
      </p>
    </div>
  );
}

export const mediterraneanPortCustomsLabWidget: WidgetDefinition<MediterraneanPortCustomsProps> =
  {
    id: 'mediterranean-port-customs-lab',
    bookSlug: 'magrebe-medieval',
    kind: 'interactive_lab',
    title: 'Alfândega marítima (diwan al-bahr) e funduqs em Bugia e Túnis',
    propsSchema: mediterraneanPortCustomsPropsSchema,
    defaultProps: MEDITERRANEAN_PORT_CUSTOMS_DEFAULT_PROPS,
    Component: MediterraneanPortCustomsLabComponent,
  };

export default mediterraneanPortCustomsLabWidget;
