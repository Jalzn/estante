import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const transsaharanCaravanPropsSchema = z
  .object({
    numCamels: z.number().int().min(50).max(1000).default(200),
    route: z.enum(['western_taghaza', 'central_ghadames']).default('western_taghaza'),
    saltSharePct: z.number().min(20).max(80).default(55),
    customsRatePct: z.number().min(2).max(15).default(10),
  })
  .strict();

export type TranssaharanCaravanProps = z.infer<typeof transsaharanCaravanPropsSchema>;

export const TRANSSAHARAN_CARAVAN_DEFAULT_PROPS: TranssaharanCaravanProps = {
  numCamels: 200,
  route: 'western_taghaza',
  saltSharePct: 55,
  customsRatePct: 10,
};

export interface CaravanPreset {
  id: 'medium_caravan' | 'large_convoy' | 'central_ghadames';
  label: string;
  params: TranssaharanCaravanProps;
}

export const TRANSSAHARAN_CARAVAN_PRESETS: readonly CaravanPreset[] = [
  {
    id: 'medium_caravan',
    label: 'Caravana média (200)',
    params: {
      numCamels: 200,
      route: 'western_taghaza',
      saltSharePct: 55,
      customsRatePct: 10,
    },
  },
  {
    id: 'large_convoy',
    label: 'Grande comboio (600)',
    params: {
      numCamels: 600,
      route: 'western_taghaza',
      saltSharePct: 65,
      customsRatePct: 10,
    },
  },
  {
    id: 'central_ghadames',
    label: 'Rota centro-oriental (Ghadames)',
    params: {
      numCamels: 300,
      route: 'central_ghadames',
      saltSharePct: 35,
      customsRatePct: 8,
    },
  },
] as const;

export interface RouteStage {
  fromLabel: string;
  toLabel: string;
  days: number;
  km: number;
}

export interface RouteSpec {
  id: TranssaharanCaravanProps['route'];
  name: string;
  shortName: string;
  northNode: string;
  northSub: string;
  midNode: string;
  midSub: string;
  southNode: string;
  southSub: string;
  totalDays: number;
  totalKm: number;
  stages: [RouteStage, RouteStage];
  waterSharePct: number;
  baseLossPct: number;
  saltGoldGramsPerKg: number;
  textileGoldGramsPerKg: number;
  customsHub: string;
}

export const CARAVAN_ROUTE_SPECS: Record<TranssaharanCaravanProps['route'], RouteSpec> = {
  western_taghaza: {
    id: 'western_taghaza',
    name: 'Rota ocidental: Sijilmasa → Taghaza → Awdaghust',
    shortName: 'Ocidental (Taghaza)',
    northNode: 'Sijilmasa',
    northSub: 'Oásis do Tafilalt',
    midNode: 'Taghaza',
    midSub: 'Minas de sal-gema',
    southNode: 'Awdaghust',
    southSub: 'Entreposto do Sahel',
    totalDays: 55,
    totalKm: 1800,
    stages: [
      { fromLabel: 'Sijilmasa', toLabel: 'Taghaza', days: 25, km: 820 },
      { fromLabel: 'Taghaza', toLabel: 'Awdaghust', days: 30, km: 980 },
    ],
    // Alinhado ao Cap. 10, cap10_verify.py e apendice-c-code-caravana: alpha = 20%, eta = 95%, 4,0 e 6,0 g/kg
    waterSharePct: 20,
    baseLossPct: 5,
    saltGoldGramsPerKg: 4.0,
    textileGoldGramsPerKg: 6.0,
    customsHub: 'Sijilmasa',
  },
  central_ghadames: {
    id: 'central_ghadames',
    name: 'Rota centro-oriental (Ghadames): Kairouan/Trípoli → Ghadames → Gao',
    shortName: 'Centro-oriental (Ghadames)',
    northNode: 'Kairouan / Trípoli',
    northSub: 'Polos da Ifriqiya',
    midNode: 'Ghadames',
    midSub: 'Oásis e salinas',
    southNode: 'Gao',
    southSub: 'Curva do Níger',
    totalDays: 65,
    totalKm: 2150,
    stages: [
      { fromLabel: 'Ifriqiya', toLabel: 'Ghadames', days: 22, km: 720 },
      { fromLabel: 'Ghadames', toLabel: 'Gao', days: 43, km: 1430 },
    ],
    // Travessia mais longa (65 dias, ~2.150 km): maior reserva de água/provisões (alpha = 24%) e sobrevivência eta = 93%
    waterSharePct: 24,
    baseLossPct: 7,
    saltGoldGramsPerKg: 4.0,
    textileGoldGramsPerKg: 6.0,
    customsHub: 'Kairouan / Trípoli',
  },
};

export const DINAR_WEIGHT_GRAMS = 4.25;
export const CAPACITY_KG_PER_CAMEL = 180;
export const SALT_SLAB_KG = 45;

export interface CaravanSimulationResult {
  routeSpec: RouteSpec;
  totalCapacityTonnes: number;
  waterTonnes: number;
  commercialPayloadTonnes: number;
  saltTonnes: number;
  saltSlabs: number;
  textilesTonnes: number;
  waterShareOfTotalPct: number;
  saltShareOfTotalPct: number;
  textilesShareOfTotalPct: number;
  lossRatePct: number;
  survivingCamels: number;
  deliveredPayloadTonnes: number;
  potentialGoldKg: number;
  grossGoldKg: number;
  grossDinars: number;
  customsGoldKg: number;
  customsDinars: number;
  netCaravanDinars: number;
  lostGoldKg: number;
  lostDinars: number;
  returnCamelsNeeded: number;
  regimeTag: string;
  diagnosis: string;
}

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

export function simulateTranssaharanCaravan(
  params: TranssaharanCaravanProps,
): CaravanSimulationResult {
  const camels = Math.round(clamp(params.numCamels, 50, 1000));
  const spec = CARAVAN_ROUTE_SPECS[params.route];
  const saltShare = clamp(params.saltSharePct, 20, 80) / 100;
  const customsRate = clamp(params.customsRatePct, 2, 15) / 100;

  const totalCapacityKg = camels * CAPACITY_KG_PER_CAMEL;
  const waterShare = spec.waterSharePct / 100;
  const commercialShare = 1 - waterShare;

  const waterKg = totalCapacityKg * waterShare;
  const commercialPayloadKg = totalCapacityKg * commercialShare;
  const saltKg = commercialPayloadKg * saltShare;
  const saltSlabs = saltKg / SALT_SLAB_KG;
  const textilesKg = commercialPayloadKg * (1 - saltShare);

  // Sobrevivência comercial fixa por rota (sem termo não linear em numCamels, preservando linearidade exata em escala)
  const lossRatePct = spec.baseLossPct;
  const survivalFactor = 1 - lossRatePct / 100;
  const survivingCamels = Math.round(camels * survivalFactor);

  const deliveredPayloadKg = commercialPayloadKg * survivalFactor;
  const potentialGoldGrams =
    saltKg * spec.saltGoldGramsPerKg + textilesKg * spec.textileGoldGramsPerKg;
  const grossGoldGrams = potentialGoldGrams * survivalFactor;
  const lostGoldGrams = potentialGoldGrams - grossGoldGrams;

  const grossGoldKg = grossGoldGrams / 1000;
  const grossDinars = grossGoldGrams / DINAR_WEIGHT_GRAMS;
  const lostDinars = lostGoldGrams / DINAR_WEIGHT_GRAMS;
  const customsGoldGrams = grossGoldGrams * customsRate;
  const customsDinars = grossDinars * customsRate;
  const netCaravanDinars = grossDinars - customsDinars;
  const returnCamelsNeeded = grossGoldKg / CAPACITY_KG_PER_CAMEL;

  let regimeTag: string;
  let diagnosis: string;

  if (customsRate >= 0.13) {
    regimeTag = 'Pressão fiscal elevada sobre o oásis alfandegário';
    diagnosis = `Uma tarifa de ${formatPt(customsRate * 100, 1)}% em ${spec.customsHub} rende ${formatPt(customsDinars, 0)} dinares por comboio, mas excede o dízimo canônico ('ushr de 10%). Como registram as crônicas magrebinas, sobretaxas persistentes incentivavam os mercadores a desviar caravanas para oásis rivais — erodindo a base fiscal do Estado.`;
  } else if (camels >= 500 && params.route === 'western_taghaza') {
    regimeTag = 'Grande comboio sazonal e centralidade fiscal de Sijilmasa';
    diagnosis = `Um comboio de ${formatPt(camels, 0)} dromedários movimenta ${formatPt(commercialPayloadKg / 1000, 2)} t úteis (${formatPt(saltSlabs, 0)} placas de sal) e gera ${formatPt(grossGoldKg, 1)} kg de ouro (${formatPt(grossDinars, 0)} dinares de 4,25 g), transportáveis na volta por apenas ${formatPt(returnCamelsNeeded, 2)} dromedários. Com tarifa de ${formatPt(customsRate * 100, 1)}%, apenas esta travessia rende ${formatPt(customsDinars, 0)} dinares à alfândega de Sijilmasa.`;
  } else if (params.route === 'central_ghadames') {
    regimeTag = 'Rota centro-oriental de longa distância (Ifriqiya–Ghadames–Gao)';
    diagnosis = `Os 65 dias e ~2.150 km da Rota centro-oriental (Ghadames) exigem reserva mais alta de água e provisões (24% da capacidade contra 20% na rota ocidental) e acarretam perdas maiores (${formatPt(lossRatePct, 0)}%). Por isso, mercadores de Kairouan e Trípoli tendiam a priorizar carga de maior valor específico por quilo (tecidos finos e cobre a 6,0 g/kg) para compensar o custo logístico da travessia mais extensa.`;
  } else if (params.saltSharePct >= 65) {
    regimeTag = 'Comboio especializado em sal-gema de Taghaza';
    diagnosis = `Dedicar ${formatPt(params.saltSharePct, 0)}% da carga útil a placas de sal-gema de Taghaza (${formatPt(saltSlabs, 0)} placas de 45 kg) garante liquidez imediata no Sahel (onde o sal mineral era escasso e indispensável), embora produza retorno por quilo inferior ao de tecidos finos e cobre (4,0 vs. 6,0 g/kg). Na prática histórica, as caravanas combinavam ambos para equilibrar capital inicial e demanda certa.`;
  } else {
    regimeTag = 'Equilíbrio logístico clássico do eixo transaariano';
    diagnosis = `Com ${formatPt(camels, 0)} dromedários em ${spec.totalDays} dias de marcha (~${formatPt(spec.totalKm, 0)} km), ${formatPt(spec.waterSharePct, 0)}% da capacidade sustenta água e provisões, restando ${formatPt(commercialPayloadKg / 1000, 2)} t comerciais (${formatPt(saltSlabs, 0)} placas de sal). Os ${formatPt(deliveredPayloadKg / 1000, 2)} t entregues em ${spec.southNode} convertem-se em ${formatPt(grossGoldKg, 1)} kg de ouro (${formatPt(grossDinars, 0)} dinares de 4,25 g, exigindo só ${formatPt(returnCamelsNeeded, 2)} dromedário na volta), dos quais ${formatPt(customsDinars, 0)} dinares financiam a alfândega.`;
  }

  return {
    routeSpec: spec,
    totalCapacityTonnes: totalCapacityKg / 1000,
    waterTonnes: waterKg / 1000,
    commercialPayloadTonnes: commercialPayloadKg / 1000,
    saltTonnes: saltKg / 1000,
    saltSlabs,
    textilesTonnes: textilesKg / 1000,
    waterShareOfTotalPct: spec.waterSharePct,
    saltShareOfTotalPct: commercialShare * saltShare * 100,
    textilesShareOfTotalPct: commercialShare * (1 - saltShare) * 100,
    lossRatePct,
    survivingCamels,
    deliveredPayloadTonnes: deliveredPayloadKg / 1000,
    potentialGoldKg: potentialGoldGrams / 1000,
    grossGoldKg,
    grossDinars,
    customsGoldKg: customsGoldGrams / 1000,
    customsDinars,
    netCaravanDinars,
    lostGoldKg: lostGoldGrams / 1000,
    lostDinars,
    returnCamelsNeeded,
    regimeTag,
    diagnosis,
  };
}

function isPresetActive(
  current: TranssaharanCaravanProps,
  preset: TranssaharanCaravanProps,
): boolean {
  return (
    current.numCamels === preset.numCamels &&
    current.route === preset.route &&
    Math.abs(current.saltSharePct - preset.saltSharePct) < 0.5 &&
    Math.abs(current.customsRatePct - preset.customsRatePct) < 0.25
  );
}

function TranssaharanCaravanLabComponent(props: TranssaharanCaravanProps) {
  const uid = useId();
  const [numCamels, setNumCamels] = useState<number>(props.numCamels);
  const [route, setRoute] = useState<TranssaharanCaravanProps['route']>(props.route);
  const [saltSharePct, setSaltSharePct] = useState<number>(props.saltSharePct);
  const [customsRatePct, setCustomsRatePct] = useState<number>(props.customsRatePct);

  useEffect(() => {
    setNumCamels(props.numCamels);
  }, [props.numCamels]);

  useEffect(() => {
    setRoute(props.route);
  }, [props.route]);

  useEffect(() => {
    setSaltSharePct(props.saltSharePct);
  }, [props.saltSharePct]);

  useEffect(() => {
    setCustomsRatePct(props.customsRatePct);
  }, [props.customsRatePct]);

  const currentParams = useMemo<TranssaharanCaravanProps>(
    () => ({ numCamels, route, saltSharePct, customsRatePct }),
    [numCamels, route, saltSharePct, customsRatePct],
  );

  const sim = useMemo(() => simulateTranssaharanCaravan(currentParams), [currentParams]);

  const applyPreset = (preset: CaravanPreset) => {
    setNumCamels(preset.params.numCamels);
    setRoute(preset.params.route);
    setSaltSharePct(preset.params.saltSharePct);
    setCustomsRatePct(preset.params.customsRatePct);
  };

  const handleReset = () => {
    setNumCamels(props.numCamels);
    setRoute(props.route);
    setSaltSharePct(props.saltSharePct);
    setCustomsRatePct(props.customsRatePct);
  };

  // --- Geometria da barra empilhada (Painel 2) ---
  const barX = 16;
  const barW = 348;
  const barH = 32;

  const waterW = (sim.waterShareOfTotalPct / 100) * barW;
  const saltW = (sim.saltShareOfTotalPct / 100) * barW;
  const textilesW = Math.max(0, barW - waterW - saltW);

  const totalPotDinars = sim.grossDinars + sim.lostDinars;
  const netW = totalPotDinars > 0 ? (sim.netCaravanDinars / totalPotDinars) * barW : 0;
  const custW = totalPotDinars > 0 ? (sim.customsDinars / totalPotDinars) * barW : 0;
  const lostW = Math.max(0, barW - netW - custW);

  const stage1 = sim.routeSpec.stages[0];
  const stage2 = sim.routeSpec.stages[1];

  return (
    <div
      className="tscl-root"
      role="region"
      aria-label="Laboratório interativo de logística e economia de caravanas transaarianas"
    >
      <style>{`
        .tscl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .tscl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .tscl-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem;
        }
        .tscl-btn {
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
        .tscl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .tscl-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .tscl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .tscl-btn--reset:hover {
          color: var(--ink);
        }
        .tscl-btn:focus-visible,
        .tscl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .tscl-controls-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem 1.35rem;
          padding: 0.85rem 0;
          border-bottom: 1px solid var(--line);
        }
        .tscl-control {
          min-width: 0;
        }
        .tscl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.5rem;
          margin-bottom: 0.25rem;
        }
        .tscl-label {
          font-size: 0.82rem;
          font-weight: 600;
          color: var(--ink);
        }
        .tscl-control-hint {
          font-size: 0.72rem;
          color: var(--muted);
          margin-top: 0.18rem;
          line-height: 1.35;
        }
        .tscl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.1rem 0.5rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .tscl-segmented {
          display: flex;
          flex-wrap: wrap;
          gap: 0.38rem;
        }
        .tscl-seg-btn {
          flex: 1 1 auto;
          min-height: 44px;
          padding: 0.42rem 0.65rem;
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
        .tscl-seg-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .tscl-seg-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .tscl-seg-btn:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .tscl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          min-height: 44px;
          display: block;
        }
        .tscl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.55rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .tscl-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.58rem 0.68rem;
          min-width: 0;
        }
        .tscl-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .tscl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.02rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .tscl-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .tscl-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .tscl-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.18rem;
          line-height: 1.25;
        }
        .tscl-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .tscl-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.68rem 0.72rem 0.58rem;
          min-width: 0;
        }
        .tscl-panel-title {
          font-size: 0.79rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.16rem;
          line-height: 1.3;
        }
        .tscl-panel-sub {
          font-size: 0.71rem;
          color: var(--muted);
          margin: 0 0 0.42rem;
          line-height: 1.3;
        }
        .tscl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.78rem;
          margin: 0 0 0.38rem;
          font-size: 0.7rem;
          color: var(--muted);
        }
        .tscl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.3rem;
        }
        .tscl-swatch {
          width: 10px;
          height: 10px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .tscl-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .tscl-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.68rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .tscl-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.22rem;
        }
        .tscl-diagnosis p {
          margin: 0;
        }
        .tscl-footnote {
          margin: 0.55rem 0 0;
          font-size: 0.72rem;
          line-height: 1.45;
          color: var(--muted);
        }
        @media (max-width: 740px) {
          .tscl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .tscl-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .tscl-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.75rem;
          }
        }
      `}</style>

      <div className="tscl-header">
        <div
          className="tscl-presets"
          role="group"
          aria-label="Cenários de caravana transaariana"
        >
          {TRANSSAHARAN_CARAVAN_PRESETS.map((preset) => {
            const active = isPresetActive(currentParams, preset.params);
            return (
              <button
                key={preset.id}
                type="button"
                className="tscl-btn"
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
          className="tscl-btn tscl-btn--reset"
          onClick={handleReset}
          aria-label="Restaurar parâmetros iniciais do laboratório"
        >
          Resetar
        </button>
      </div>

      <div className="tscl-controls-grid">
        <div className="tscl-control">
          <div className="tscl-control-top">
            <span className="tscl-label" id={`${uid}-route-lbl`}>
              Corredor caravaneiro
            </span>
            <span className="tscl-pill">
              ~{sim.routeSpec.totalDays} dias · {formatPt(sim.routeSpec.totalKm, 0)} km
            </span>
          </div>
          <div
            className="tscl-segmented"
            role="group"
            aria-labelledby={`${uid}-route-lbl`}
          >
            <button
              type="button"
              className="tscl-seg-btn"
              data-active={route === 'western_taghaza'}
              aria-pressed={route === 'western_taghaza'}
              onClick={() => setRoute('western_taghaza')}
            >
              Rota ocidental (Taghaza)
            </button>
            <button
              type="button"
              className="tscl-seg-btn"
              data-active={route === 'central_ghadames'}
              aria-pressed={route === 'central_ghadames'}
              onClick={() => setRoute('central_ghadames')}
            >
              Rota centro-oriental (Ghadames)
            </button>
          </div>
          <div className="tscl-control-hint">
            {sim.routeSpec.name} — reserva de água/provisões: {sim.routeSpec.waterSharePct}% (
            {route === 'central_ghadames'
              ? 'mais alta na travessia longa de 65 dias'
              : '144 kg úteis/dromedário'}
            ; sobrevivência fixa η = {100 - sim.routeSpec.baseLossPct}%).
          </div>
        </div>

        <div className="tscl-control">
          <div className="tscl-control-top">
            <label className="tscl-label" htmlFor={`${uid}-camels`}>
              Tamanho do comboio (dromedários)
            </label>
            <span className="tscl-pill">{formatPt(numCamels, 0)} dromedários</span>
          </div>
          <input
            id={`${uid}-camels`}
            className="tscl-range"
            type="range"
            min={50}
            max={1000}
            step={10}
            value={numCamels}
            aria-label="Número de dromedários na caravana"
            onChange={(e) => setNumCamels(Number(e.target.value))}
          />
          <div className="tscl-control-hint">
            Capacidade bruta a {CAPACITY_KG_PER_CAMEL} kg/animal:{' '}
            {formatPt(sim.totalCapacityTonnes, 1)} t ({formatPt(sim.survivingCamels, 0)}{' '}
            animais chegam ao destino).
          </div>
        </div>

        <div className="tscl-control">
          <div className="tscl-control-top">
            <label className="tscl-label" htmlFor={`${uid}-salt`}>
              Fração de sal-gema na carga comercial
            </label>
            <span className="tscl-pill">
              {formatPt(saltSharePct, 0)}% sal · {formatPt(100 - saltSharePct, 0)}% tec./cobre
            </span>
          </div>
          <input
            id={`${uid}-salt`}
            className="tscl-range"
            type="range"
            min={20}
            max={80}
            step={1}
            value={saltSharePct}
            aria-label="Proporção percentual de sal-gema na carga comercial"
            onChange={(e) => setSaltSharePct(Number(e.target.value))}
          />
          <div className="tscl-control-hint">
            Sal-gema de {sim.routeSpec.midNode} ({formatPt(sim.saltTonnes, 2)} t ≈{' '}
            {formatPt(sim.saltSlabs, 0)} placas de 45 kg) vs. tecidos/cobre do Norte (
            {formatPt(sim.textilesTonnes, 2)} t).
          </div>
        </div>

        <div className="tscl-control">
          <div className="tscl-control-top">
            <label className="tscl-label" htmlFor={`${uid}-customs`}>
              Tarifa alfandegária ({sim.routeSpec.customsHub})
            </label>
            <span className="tscl-pill">
              {formatPt(customsRatePct, 1)}%{Math.abs(customsRatePct - 10) < 0.1 ? " ('ushr)" : ''}
            </span>
          </div>
          <input
            id={`${uid}-customs`}
            className="tscl-range"
            type="range"
            min={2}
            max={15}
            step={0.5}
            value={customsRatePct}
            aria-label="Tarifa alfandegária percentual"
            onChange={(e) => setCustomsRatePct(Number(e.target.value))}
          />
          <div className="tscl-control-hint">
            Padrão fiscal canônico: dízimo de 10,0% (<em>&apos;ushr</em>) cobrado nos entrepostos
            oasianos do Magrebe.
          </div>
        </div>
      </div>

      <div className="tscl-metrics" aria-live="polite">
        <div className="tscl-metric">
          <div className="tscl-metric-label">Carga comercial útil</div>
          <div className="tscl-metric-value">
            {formatPt(sim.commercialPayloadTonnes, 2)} t
          </div>
          <div className="tscl-metric-sub">
            Entregue no Sahel: {formatPt(sim.deliveredPayloadTonnes, 2)} t (perda{' '}
            {formatPt(sim.lossRatePct, 1)}%)
          </div>
        </div>

        <div className="tscl-metric">
          <div className="tscl-metric-label">Receita bruta estimada em ouro</div>
          <div className="tscl-metric-value" data-tone="ok">
            {formatPt(sim.grossGoldKg, 1)} kg
          </div>
          <div className="tscl-metric-sub">
            ≈ {formatPt(sim.grossDinars, 0)} dinares (4,25 g) · volta:{' '}
            {formatPt(sim.returnCamelsNeeded, 2)} drom.
          </div>
        </div>

        <div className="tscl-metric">
          <div className="tscl-metric-label">Arrecadação alfandegária</div>
          <div
            className="tscl-metric-value"
            data-tone={customsRatePct >= 13 ? 'warn' : undefined}
          >
            {formatPt(sim.customsDinars, 0)} din.
          </div>
          <div className="tscl-metric-sub">
            {formatPt(sim.customsGoldKg, 2)} kg de ouro · taxa {formatPt(customsRatePct, 1)}%
          </div>
        </div>

        <div className="tscl-metric">
          <div className="tscl-metric-label">Saldo da caravana (pós-alfândega)</div>
          <div className="tscl-metric-value">
            {formatPt(sim.netCaravanDinars, 0)} din.
          </div>
          <div className="tscl-metric-sub">
            {sim.routeSpec.totalDays} dias · {formatPt(sim.routeSpec.totalKm, 0)} km
          </div>
        </div>
      </div>

      <div className="tscl-viz-grid">
        {/* Painel 1: Perfil esquemático das etapas da travessia */}
        <div className="tscl-panel">
          <h4 className="tscl-panel-title">① Etapas da travessia e risco logístico</h4>
          <p className="tscl-panel-sub">
            Oásis do Norte → Salinas do Saara → Entreposto do Sahel.
          </p>
          <svg
            className="tscl-svg"
            viewBox="0 0 380 218"
            role="img"
            aria-label={`Perfil esquemático da rota ${sim.routeSpec.name}: primeira etapa de ${stage1.days} dias e ${stage1.km} quilômetros, segunda etapa de ${stage2.days} dias e ${stage2.km} quilômetros, totalizando ${sim.routeSpec.totalDays} dias e ${sim.routeSpec.totalKm} quilômetros com taxa estimada de perdas de ${formatPt(sim.lossRatePct, 1)} por cento.`}
          >
            {/* Fundo de terreno saariano esquemático */}
            <rect
              x="8"
              y="10"
              width="364"
              height="198"
              rx="8"
              fill="var(--surface-elevated, var(--paper))"
              stroke="var(--line)"
              strokeWidth="1"
            />
            {/* Dunas sutis ao fundo */}
            <path
              d="M 8 154 Q 78 134 148 152 Q 222 170 296 144 Q 338 132 372 148 L 372 208 L 8 208 Z"
              fill="var(--accent-soft)"
              fillOpacity="0.58"
            />

            {/* Faixas de zona ecológica */}
            <text
              x="54"
              y="30"
              textAnchor="middle"
              fontSize="8.3"
              fontWeight="700"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              PRÉ-SAARA
            </text>
            <text
              x="190"
              y="30"
              textAnchor="middle"
              fontSize="8.3"
              fontWeight="700"
              fill="var(--warn)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              DESERTO CENTRAL (TANEZROUFT / ERG)
            </text>
            <text
              x="328"
              y="30"
              textAnchor="middle"
              fontSize="8.3"
              fontWeight="700"
              fill="var(--ok)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              SAHEL
            </text>

            {/* Trilha etapa 1 */}
            <path
              d="M 68 118 Q 128 92 184 118"
              fill="none"
              stroke="var(--chart-2, #b85000)"
              strokeWidth="2.6"
              strokeDasharray="6 3"
            />
            {/* Trilha etapa 2 */}
            <path
              d="M 196 118 Q 256 92 312 118"
              fill="none"
              stroke="var(--chart-5, #7d6200)"
              strokeWidth="2.6"
              strokeDasharray="6 3"
            />

            {/* Rótulos da etapa 1 */}
            <rect
              x="84"
              y="56"
              width="78"
              height="32"
              rx="5"
              fill="var(--surface)"
              stroke="var(--line)"
              strokeWidth="1"
            />
            <text
              x="123"
              y="70"
              textAnchor="middle"
              fontSize="9.2"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {stage1.days} dias
            </text>
            <text
              x="123"
              y="82"
              textAnchor="middle"
              fontSize="8.2"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              ~{formatPt(stage1.km, 0)} km
            </text>

            {/* Rótulos da etapa 2 */}
            <rect
              x="218"
              y="56"
              width="78"
              height="32"
              rx="5"
              fill="var(--surface)"
              stroke="var(--line)"
              strokeWidth="1"
            />
            <text
              x="257"
              y="70"
              textAnchor="middle"
              fontSize="9.2"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {stage2.days} dias
            </text>
            <text
              x="257"
              y="82"
              textAnchor="middle"
              fontSize="8.2"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              ~{formatPt(stage2.km, 0)} km
            </text>

            {/* Nó Norte */}
            <circle
              cx="64"
              cy="118"
              r="7.5"
              fill="var(--chart-1, #006ba4)"
              stroke="var(--paper)"
              strokeWidth="2"
            />
            <text
              x="64"
              y="141"
              textAnchor="middle"
              fontSize="9.1"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              {sim.routeSpec.northNode}
            </text>
            <text
              x="64"
              y="153"
              textAnchor="middle"
              fontSize="7.9"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              {sim.routeSpec.northSub}
            </text>

            {/* Nó Meio (Minas de Sal) */}
            <circle
              cx="190"
              cy="118"
              r="7.5"
              fill="var(--chart-5, #7d6200)"
              stroke="var(--paper)"
              strokeWidth="2"
            />
            <text
              x="190"
              y="141"
              textAnchor="middle"
              fontSize="9.1"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              {sim.routeSpec.midNode}
            </text>
            <text
              x="190"
              y="153"
              textAnchor="middle"
              fontSize="7.9"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              {sim.routeSpec.midSub}
            </text>

            {/* Nó Sul (Sahel / Ouro) */}
            <circle
              cx="316"
              cy="118"
              r="7.5"
              fill="var(--chart-3, #007556)"
              stroke="var(--paper)"
              strokeWidth="2"
            />
            <text
              x="316"
              y="141"
              textAnchor="middle"
              fontSize="9.1"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              {sim.routeSpec.southNode}
            </text>
            <text
              x="316"
              y="153"
              textAnchor="middle"
              fontSize="7.9"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              {sim.routeSpec.southSub}
            </text>

            {/* Faixa inferior de resumo de risco */}
            <rect
              x="20"
              y="170"
              width="340"
              height="28"
              rx="6"
              fill="var(--surface)"
              stroke="var(--line)"
              strokeWidth="1"
            />
            <text
              x="190"
              y="188"
              textAnchor="middle"
              fontSize="8.8"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Perdas na travessia: {formatPt(sim.lossRatePct, 1)}% · Sobrevivem{' '}
              {formatPt(sim.survivingCamels, 0)}/{formatPt(numCamels, 0)} dromedários
            </text>
          </svg>
        </div>

        {/* Painel 2: Decomposição da carga e do valor gerado em ouro */}
        <div className="tscl-panel">
          <h4 className="tscl-panel-title">
            ② Composição da carga ({formatPt(sim.totalCapacityTonnes, 1)} t) e destino do ouro
          </h4>
          <p className="tscl-panel-sub">
            180 kg/dromedário divididos entre sobrevivência logística e mercadorias.
          </p>
          <div className="tscl-legend">
            <span className="tscl-legend-item">
              <span
                className="tscl-swatch"
                style={{ background: 'var(--chart-1, #006ba4)' }}
              />
              Água/provisões
            </span>
            <span className="tscl-legend-item">
              <span
                className="tscl-swatch"
                style={{ background: 'var(--chart-5, #7d6200)' }}
              />
              Sal-gema
            </span>
            <span className="tscl-legend-item">
              <span
                className="tscl-swatch"
                style={{ background: 'var(--chart-2, #b85000)' }}
              />
              Tecidos/cobre
            </span>
          </div>

          <svg
            className="tscl-svg"
            viewBox="0 0 380 198"
            role="img"
            aria-label={`Barra empilhada da carga total de ${formatPt(sim.totalCapacityTonnes, 1)} toneladas: ${formatPt(sim.waterTonnes, 1)} toneladas de água e provisões, ${formatPt(sim.saltTonnes, 1)} toneladas de sal-gema e ${formatPt(sim.textilesTonnes, 1)} toneladas de tecidos e cobre. Segunda barra mostra partilha do valor potencial em ouro: ${formatPt(sim.netCaravanDinars, 0)} dinares para a caravana, ${formatPt(sim.customsDinars, 0)} dinares para a alfândega e ${formatPt(sim.lostDinars, 0)} dinares perdidos no deserto.`}
          >
            {/* Título Barra 1 */}
            <text
              x={barX}
              y="18"
              fontSize="9.4"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              A. Capacidade total da caravana ({formatPt(sim.totalCapacityTonnes, 1)} t)
            </text>

            {/* Segmentos da Barra 1 */}
            <rect
              x={barX}
              y="26"
              width={waterW}
              height={barH}
              rx="4"
              fill="var(--chart-1, #006ba4)"
              fillOpacity="0.9"
            />
            <rect
              x={barX + waterW}
              y="26"
              width={saltW}
              height={barH}
              fill="var(--chart-5, #7d6200)"
              fillOpacity="0.9"
            />
            <rect
              x={barX + waterW + saltW}
              y="26"
              width={textilesW}
              height={barH}
              rx="4"
              fill="var(--chart-2, #b85000)"
              fillOpacity="0.9"
            />
            {/* Moldura limpa sobre a barra */}
            <rect
              x={barX}
              y="26"
              width={barW}
              height={barH}
              rx="4"
              fill="none"
              stroke="var(--border-strong)"
              strokeWidth="1"
            />

            {/* Valores sob a Barra 1 */}
            <text
              x={barX}
              y="74"
              fontSize="8.6"
              fontWeight="600"
              fill="var(--chart-1, #006ba4)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Água: {formatPt(sim.waterTonnes, 1)} t ({formatPt(sim.waterShareOfTotalPct, 0)}%)
            </text>
            <text
              x={barX + barW * 0.5}
              y="74"
              textAnchor="middle"
              fontSize="8.6"
              fontWeight="600"
              fill="var(--chart-5, #7d6200)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Sal: {formatPt(sim.saltTonnes, 1)} t
            </text>
            <text
              x={barX + barW}
              y="74"
              textAnchor="end"
              fontSize="8.6"
              fontWeight="600"
              fill="var(--chart-2, #b85000)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Tec./cobre: {formatPt(sim.textilesTonnes, 1)} t
            </text>

            {/* Separador */}
            <line
              x1={barX}
              y1="92"
              x2={barX + barW}
              y2="92"
              stroke="var(--line)"
              strokeWidth="1"
            />

            {/* Título Barra 2 */}
            <text
              x={barX}
              y="112"
              fontSize="9.4"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              B. Partilha do valor potencial em dinares de ouro (4,25 g)
            </text>

            {/* Segmentos da Barra 2 */}
            <rect
              x={barX}
              y="120"
              width={netW}
              height={barH}
              rx="4"
              fill="var(--chart-3, #007556)"
              fillOpacity="0.9"
            />
            <rect
              x={barX + netW}
              y="120"
              width={custW}
              height={barH}
              fill="var(--chart-4, #9c3a70)"
              fillOpacity="0.9"
            />
            <rect
              x={barX + netW + custW}
              y="120"
              width={lostW}
              height={barH}
              rx="4"
              fill="var(--warn)"
              fillOpacity="0.88"
            />
            <rect
              x={barX}
              y="120"
              width={barW}
              height={barH}
              rx="4"
              fill="none"
              stroke="var(--border-strong)"
              strokeWidth="1"
            />

            {/* Legenda/valores sob a Barra 2 */}
            <text
              x={barX}
              y="168"
              fontSize="8.6"
              fontWeight="600"
              fill="var(--chart-3, #007556)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Caravana: {formatPt(sim.netCaravanDinars, 0)} din.
            </text>
            <text
              x={barX + barW * 0.54}
              y="168"
              textAnchor="middle"
              fontSize="8.6"
              fontWeight="600"
              fill="var(--chart-4, #9c3a70)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Alfândega: {formatPt(sim.customsDinars, 0)} din.
            </text>
            <text
              x={barX + barW}
              y="168"
              textAnchor="end"
              fontSize="8.6"
              fontWeight="600"
              fill="var(--warn)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Perdas: {formatPt(sim.lostDinars, 0)} din.
            </text>

            <text
              x={barX + barW / 2}
              y="189"
              textAnchor="middle"
              fontSize="8.4"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Equivalência monetária: 1 mithqal / dinar clássico = 4,25 g de ouro fino
            </text>
          </svg>
        </div>
      </div>

      <div className="tscl-diagnosis" aria-live="polite">
        <div className="tscl-diagnosis-tag">Interpretação econômica · {sim.regimeTag}</div>
        <p>{sim.diagnosis}</p>
      </div>

      <p className="tscl-footnote">
        Modelo estilizado sincronizado com o Capítulo 10 e o Apêndice C, combinando
        constantes historicamente atestadas — peso do <em>mithqal</em>/dinar clássico
        (4,25 g), dízimo alfandegário (<em>&apos;ushr</em> de 10%), capacidade média de carga
        do dromedário (180 kg), placas de sal de 45 kg e itinerários de al-Bakri (século XI)
        e Ibn Battuta (século XIV) — com coeficientes didáticos lineares de reserva logística
        (20% na rota ocidental de 55 dias; 24% na rota centro-oriental de 65 dias),
        sobrevivência comercial fixa (95% e 93%) e taxas de troca (4,0 g/kg para sal-gema e
        6,0 g/kg para tecidos/cobre).
      </p>
    </div>
  );
}

export const transsaharanCaravanLabWidget: WidgetDefinition<TranssaharanCaravanProps> = {
  id: 'transsaharan-caravan-lab',
  bookSlug: 'magrebe-medieval',
  kind: 'interactive_lab',
  title: 'Economia política das caravanas transaarianas: carga, sal, ouro e alfândega',
  propsSchema: transsaharanCaravanPropsSchema,
  defaultProps: TRANSSAHARAN_CARAVAN_DEFAULT_PROPS,
  Component: TranssaharanCaravanLabComponent,
};

export default transsaharanCaravanLabWidget;
