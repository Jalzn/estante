import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const maghrebImperialReachPropsSchema = z
  .object({
    polity: z
      .enum(['aghlabid', 'fatimid', 'almoravid', 'almohad', 'tripartite'])
      .default('almohad'),
    showTradeRoutes: z.boolean().default(true),
    showAndalusLink: z.boolean().default(true),
  })
  .strict();

export type MaghrebImperialReachProps = z.infer<typeof maghrebImperialReachPropsSchema>;

export const MAGHREB_IMPERIAL_REACH_DEFAULT_PROPS: MaghrebImperialReachProps = {
  polity: 'almohad',
  showTradeRoutes: true,
  showAndalusLink: true,
};

export type PolityKey = MaghrebImperialReachProps['polity'];

export type RegionKey =
  | 'andalus'
  | 'sicily'
  | 'far_maghreb'
  | 'central_maghreb'
  | 'ifriqiya'
  | 'tripolitania'
  | 'sahara_sijilmasa';

export type ControlLevel =
  | 'none'
  | 'tributary'
  | 'direct'
  | 'direct_marinid'
  | 'direct_ziyanid'
  | 'direct_hafsid';

export interface CapitalMarker {
  id: string;
  label: string;
  sublabel?: string;
  x: number;
  y: number;
  labelDx: number;
  labelDy: number;
  anchor: 'start' | 'middle' | 'end';
  primary?: boolean;
  overseas?: boolean;
}

export interface PolityProfile {
  id: PolityKey;
  buttonLabel: string;
  period: string;
  phaseNote?: string;
  fullTitle: string;
  reachKm: number;
  reachLabel: string;
  messengerTime: string;
  campaignTime: string;
  scopeBadge: string;
  capitalsSummary: string;
  socialDoctrinalBase: string;
  geopoliticalVulnerability: string;
  axisCoords: { x1: number; y1: number; x2: number; y2: number; labelX: number; labelY: number };
  regions: Record<RegionKey, ControlLevel>;
  capitals: CapitalMarker[];
  andalusArcActive: boolean;
  sicilyArcActive: boolean;
}

export const MAGHREB_POLITIES: Record<PolityKey, PolityProfile> = {
  aghlabid: {
    id: 'aghlabid',
    buttonLabel: 'Aglábidas (800–909)',
    period: '800–909',
    fullTitle: 'Emirado Aglábida de Ifriqiya',
    reachKm: 1050,
    reachLabel: '~1.050 km',
    messengerTime: '12–18 dias (terra) · 4–7 dias (mar)',
    campaignTime: '20–30 dias no eixo Ifriqiya–Trípoli',
    scopeBadge: 'Núcleo oriental + expansão naval na Sicília',
    capitalsSummary: 'Kairouan · Palermo (a partir de 831)',
    socialDoctrinalBase:
      'Emirado militar hereditário sob suserania nominal abássida, apoiado no jund árabe e em tropas servis; em Kairouan consolidou-se a hegemonia jurídica da escola maliquita (Sahnun e al-Mudawwana).',
    geopoliticalVulnerability:
      'Clivagem entre a corte militar, os juristas maliquitas urbanos e populações amazigh marginalizadas — especialmente os Kutama da Cabília, que sustentaram a insurreição fatímida em 909.',
    axisCoords: { x1: 452, y1: 222, x2: 664, y2: 222, labelX: 558, labelY: 244 },
    regions: {
      andalus: 'none',
      sicily: 'direct',
      far_maghreb: 'none',
      central_maghreb: 'tributary',
      ifriqiya: 'direct',
      tripolitania: 'direct',
      sahara_sijilmasa: 'none',
    },
    capitals: [
      {
        id: 'kairouan',
        label: 'Kairouan',
        x: 502,
        y: 158,
        labelDx: -10,
        labelDy: 4,
        anchor: 'end',
        primary: true,
      },
      {
        id: 'palermo',
        label: 'Palermo',
        x: 530,
        y: 58,
        labelDx: 44,
        labelDy: 3,
        anchor: 'start',
        overseas: true,
      },
    ],
    andalusArcActive: false,
    sicilyArcActive: true,
  },
  fatimid: {
    id: 'fatimid',
    buttonLabel: 'Fatímidas (909–973)',
    period: '909–973',
    fullTitle: 'Califado Fatímida na Ifriqiya',
    reachKm: 1750,
    reachLabel: '~1.750 km',
    messengerTime: '22–32 dias entre extremos',
    campaignTime: '40–60 dias até Sijilmasa/Fez',
    scopeBadge: 'Ifriqiya, Sicília e guerra por procuração no Oeste',
    capitalsSummary: 'al-Mahdiyya · Kairouan · Palermo',
    socialDoctrinalBase:
      'Califado xiita ismailita estruturado pela missão (da‘wa) entre a confederação amazigh dos Kutama da Pequena Cabília, combinando marinha estatal em al-Mahdiyya e ambição imperial mediterrânea.',
    geopoliticalVulnerability:
      'Atrito entre a elite dirigente ismailita e a maioria sunita maliquita e carijita (grande revolta de Abu Yazid, 943–947), somado à disputa com os Omíadas de Córdoba e ao deslocamento da corte para o Cairo (969–973).',
    axisCoords: { x1: 256, y1: 222, x2: 664, y2: 222, labelX: 460, labelY: 244 },
    regions: {
      andalus: 'none',
      sicily: 'direct',
      far_maghreb: 'tributary',
      central_maghreb: 'direct',
      ifriqiya: 'direct',
      tripolitania: 'direct',
      sahara_sijilmasa: 'tributary',
    },
    capitals: [
      {
        id: 'mahdiyya',
        label: 'al-Mahdiyya',
        x: 536,
        y: 152,
        labelDx: 10,
        labelDy: -6,
        anchor: 'start',
        primary: true,
      },
      {
        id: 'kairouan',
        label: 'Kairouan',
        x: 492,
        y: 168,
        labelDx: -10,
        labelDy: 4,
        anchor: 'end',
      },
      {
        id: 'palermo',
        label: 'Palermo',
        x: 530,
        y: 58,
        labelDx: 44,
        labelDy: 3,
        anchor: 'start',
        overseas: true,
      },
    ],
    andalusArcActive: false,
    sicilyArcActive: true,
  },
  almoravid: {
    id: 'almoravid',
    buttonLabel: 'Almorávidas (1056–1147)',
    period: '1056–1147',
    phaseNote: 'Fase imperial (1056–1147); movimento iniciado em 1040',
    fullTitle: 'Império Almorávida (al-Murabitun)',
    reachKm: 2200,
    reachLabel: '~2.200 km (N–S)',
    messengerTime: '28–40 dias (Al-Andalus ↔ Saara)',
    campaignTime: '45–65 dias entre frentes ibérica e saariana',
    scopeBadge: 'Eixo Saara–Magrebe Ocidental–Al-Andalus',
    capitalsSummary: 'Marrakesh · Sijilmasa · Córdoba / Sevilha',
    socialDoctrinalBase:
      'Confederação amazigh Sanhaja do Saara ocidental (Lamtuna, Gudala, Massufa) mobilizada pela reforma jurídica maliquita estrita de Ibn Yasin e consolidada sob Yusuf ibn Tashfin com o padrão-ouro do morabitino.',
    geopoliticalVulnerability:
      'Guerra simultânea em duas frentes (avanço cristão na Ibéria vs. revolução almóada no Alto Atlas) e perda de legitimidade fiscal ao reintroduzir tributos não canônicos (magharim) para custear campanhas.',
    axisCoords: { x1: 118, y1: 68, x2: 118, y2: 276, labelX: 355, labelY: 266 },
    regions: {
      andalus: 'direct',
      sicily: 'none',
      far_maghreb: 'direct',
      central_maghreb: 'tributary',
      ifriqiya: 'none',
      tripolitania: 'none',
      sahara_sijilmasa: 'direct',
    },
    capitals: [
      {
        id: 'marrakesh',
        label: 'Marrakesh',
        x: 146,
        y: 186,
        labelDx: 10,
        labelDy: 4,
        anchor: 'start',
        primary: true,
      },
      {
        id: 'fez',
        label: 'Fez',
        x: 196,
        y: 158,
        labelDx: 9,
        labelDy: 4,
        anchor: 'start',
      },
      {
        id: 'sijilmasa',
        label: 'Sijilmasa',
        x: 198,
        y: 258,
        labelDx: 10,
        labelDy: 4,
        anchor: 'start',
      },
      {
        id: 'cordoba',
        label: 'Córdoba / Sevilha',
        x: 180,
        y: 58,
        labelDx: 0,
        labelDy: 15,
        anchor: 'middle',
        overseas: true,
      },
    ],
    andalusArcActive: true,
    sicilyArcActive: false,
  },
  almohad: {
    id: 'almohad',
    buttonLabel: 'Almóadas (1147–1269)',
    period: '1147–1269',
    phaseNote: 'Fase imperial (1147–1269); movimento iniciado em 1121',
    fullTitle: 'Califado Almóada (al-Muwahhidun)',
    reachKm: 2800,
    reachLabel: '~2.800 km (Atlântico–Trípoli)',
    messengerTime: '25–35 dias (correio rápido)',
    campaignTime: '55–75 dias em marcha militar integral',
    scopeBadge: 'Única unificação integral do Magrebe medieval',
    capitalsSummary: 'Marrakesh · Sevilha · Túnis',
    socialDoctrinalBase:
      'Confederação Masmuda do Alto Atlas (Tinmal) organizada em torno da doutrina unitária (tawhid) e do messianismo mahdista de Ibn Tumart, institucionalizada como califado hereditário por ‘Abd al-Mu’min.',
    geopoliticalVulnerability:
      'Distensão logística extrema sobre ~2.800 km com guerras simultâneas em Al-Andalus (derrota em Las Navas de Tolosa, 1212) e rebeliões na Ifriqiya (Banu Ghaniya), culminando no colapso do dogma mahdista (1229).',
    axisCoords: { x1: 112, y1: 222, x2: 668, y2: 222, labelX: 390, labelY: 244 },
    regions: {
      andalus: 'direct',
      sicily: 'none',
      far_maghreb: 'direct',
      central_maghreb: 'direct',
      ifriqiya: 'direct',
      tripolitania: 'direct',
      sahara_sijilmasa: 'direct',
    },
    capitals: [
      {
        id: 'marrakesh',
        label: 'Marrakesh',
        x: 146,
        y: 182,
        labelDx: 10,
        labelDy: 4,
        anchor: 'start',
        primary: true,
      },
      {
        id: 'tunis',
        label: 'Túnis',
        x: 506,
        y: 142,
        labelDx: 10,
        labelDy: 4,
        anchor: 'start',
      },
      {
        id: 'seville',
        label: 'Sevilha',
        x: 180,
        y: 58,
        labelDx: 0,
        labelDy: 15,
        anchor: 'middle',
        overseas: true,
      },
    ],
    andalusArcActive: true,
    sicilyArcActive: false,
  },
  tripartite: {
    id: 'tripartite',
    buttonLabel: 'Tripartido (sécs. XIII–XV)',
    period: '1229–1492',
    fullTitle: 'Magrebe Tripartido: Merínidas, Zianidas e Háfsidas',
    reachKm: 950,
    reachLabel: '~700–1.050 km por reino',
    messengerTime: '14–22 dias dentro de cada Estado',
    campaignTime: 'Campanhas hegemônicas colapsavam fora da base fiscal',
    scopeBadge: 'Três Estados sucessores (Fez · Tremecém · Túnis)',
    capitalsSummary: 'Fez (Merínidas) · Tremecém (Zianidas) · Túnis (Háfsidas)',
    socialDoctrinalBase:
      'Dinastias amazigh Zanata no Oeste e Centro (Merínidas e Zianidas) e herdeiros da burocracia almóada na Ifriqiya (Háfsidas), legitimados por madrassas estatais, waqf, elites andalusis e confrarias sufis (zawiyas).',
    geopoliticalVulnerability:
      'Guerras recorrentes entre Fez, Tremecém e Túnis por Bugia e Sijilmasa, choque demográfico da Peste Negra (1348–1350) e cerco naval ibérico (Ceuta 1415, desvio atlântico do ouro).',
    axisCoords: { x1: 146, y1: 222, x2: 516, y2: 222, labelX: 332, labelY: 244 },
    regions: {
      andalus: 'tributary',
      sicily: 'none',
      far_maghreb: 'direct_marinid',
      central_maghreb: 'direct_ziyanid',
      ifriqiya: 'direct_hafsid',
      tripolitania: 'direct_hafsid',
      sahara_sijilmasa: 'tributary',
    },
    capitals: [
      {
        id: 'fez',
        label: 'Fez',
        sublabel: 'Merínidas',
        x: 192,
        y: 162,
        labelDx: -10,
        labelDy: 3,
        anchor: 'end',
        primary: true,
      },
      {
        id: 'tlemcen',
        label: 'Tremecém',
        sublabel: 'Zianidas',
        x: 294,
        y: 166,
        labelDx: 10,
        labelDy: 3,
        anchor: 'start',
        primary: true,
      },
      {
        id: 'tunis',
        label: 'Túnis',
        sublabel: 'Háfsidas',
        x: 504,
        y: 144,
        labelDx: -10,
        labelDy: 3,
        anchor: 'end',
        primary: true,
      },
      {
        id: 'granada',
        label: 'Granada',
        x: 204,
        y: 60,
        labelDx: 10,
        labelDy: 4,
        anchor: 'start',
        overseas: true,
      },
    ],
    andalusArcActive: true,
    sicilyArcActive: false,
  },
};

export const POLITY_ORDER: readonly PolityKey[] = [
  'aghlabid',
  'fatimid',
  'almoravid',
  'almohad',
  'tripartite',
] as const;

export function getPolitySummary(params: MaghrebImperialReachProps) {
  const profile = MAGHREB_POLITIES[params.polity];
  const directRegionsCount = Object.values(profile.regions).filter(
    (status) =>
      status === 'direct' ||
      status === 'direct_marinid' ||
      status === 'direct_ziyanid' ||
      status === 'direct_hafsid',
  ).length;
  const tributaryRegionsCount = Object.values(profile.regions).filter(
    (status) => status === 'tributary',
  ).length;

  return {
    profile,
    directRegionsCount,
    tributaryRegionsCount,
    isFullMaghrebUnified: params.polity === 'almohad',
  };
}

function getRegionVisual(
  level: ControlLevel,
  hatchId: string,
): { fill: string; fillOpacity: number; stroke: string; strokeDasharray?: string; strokeWidth: number } {
  switch (level) {
    case 'direct':
      return {
        fill: 'var(--accent)',
        fillOpacity: 0.24,
        stroke: 'var(--accent)',
        strokeWidth: 2,
      };
    case 'direct_marinid':
      return {
        fill: 'var(--chart-2, #b85000)',
        fillOpacity: 0.24,
        stroke: 'var(--chart-2, #b85000)',
        strokeWidth: 2,
      };
    case 'direct_ziyanid':
      return {
        fill: 'var(--chart-1, #006ba4)',
        fillOpacity: 0.24,
        stroke: 'var(--chart-1, #006ba4)',
        strokeWidth: 2,
      };
    case 'direct_hafsid':
      return {
        fill: 'var(--chart-3, #007556)',
        fillOpacity: 0.24,
        stroke: 'var(--chart-3, #007556)',
        strokeWidth: 2,
      };
    case 'tributary':
      return {
        fill: `url(#${hatchId})`,
        fillOpacity: 1,
        stroke: 'var(--border-strong)',
        strokeDasharray: '5 3',
        strokeWidth: 1.6,
      };
    case 'none':
    default:
      return {
        fill: 'var(--surface)',
        fillOpacity: 0.9,
        stroke: 'var(--line)',
        strokeWidth: 1.2,
      };
  }
}

function MaghrebImperialReachLabComponent(props: MaghrebImperialReachProps) {
  const rawUid = useId();
  const safeUid = rawUid.replace(/[^a-zA-Z0-9_-]/g, '');
  const hatchId = `mirl-hatch-${safeUid}`;

  const [polity, setPolity] = useState<PolityKey>(props.polity);
  const [showTradeRoutes, setShowTradeRoutes] = useState<boolean>(props.showTradeRoutes);
  const [showAndalusLink, setShowAndalusLink] = useState<boolean>(props.showAndalusLink);

  useEffect(() => {
    setPolity(props.polity);
  }, [props.polity]);

  useEffect(() => {
    setShowTradeRoutes(props.showTradeRoutes);
  }, [props.showTradeRoutes]);

  useEffect(() => {
    setShowAndalusLink(props.showAndalusLink);
  }, [props.showAndalusLink]);

  const currentParams = useMemo<MaghrebImperialReachProps>(
    () => ({ polity, showTradeRoutes, showAndalusLink }),
    [polity, showTradeRoutes, showAndalusLink],
  );

  const summary = useMemo(() => getPolitySummary(currentParams), [currentParams]);
  const active = summary.profile;

  const handleReset = () => {
    setPolity(props.polity);
    setShowTradeRoutes(props.showTradeRoutes);
    setShowAndalusLink(props.showAndalusLink);
  };

  // Se o vínculo ultramarino estiver oculto, regiões ultramarinas ficam em modo neutro para destacar apenas o bloco magrebino
  const effectiveRegionLevel = (region: RegionKey): ControlLevel => {
    if (!showAndalusLink && (region === 'andalus' || region === 'sicily')) {
      return 'none';
    }
    return active.regions[region];
  };

  const regionStyles = {
    andalus: getRegionVisual(effectiveRegionLevel('andalus'), hatchId),
    sicily: getRegionVisual(effectiveRegionLevel('sicily'), hatchId),
    far_maghreb: getRegionVisual(effectiveRegionLevel('far_maghreb'), hatchId),
    central_maghreb: getRegionVisual(effectiveRegionLevel('central_maghreb'), hatchId),
    ifriqiya: getRegionVisual(effectiveRegionLevel('ifriqiya'), hatchId),
    tripolitania: getRegionVisual(effectiveRegionLevel('tripolitania'), hatchId),
    sahara_sijilmasa: getRegionVisual(effectiveRegionLevel('sahara_sijilmasa'), hatchId),
  };

  const visibleCapitals = active.capitals.filter(
    (c) => showAndalusLink || !c.overseas,
  );

  const axisLabelText = `Eixo: ${active.reachLabel}`;
  const axisPillWidth = Math.max(176, Math.ceil(axisLabelText.length * 6.9 + 24));
  const axisPillX = Math.min(
    706 - axisPillWidth,
    Math.max(14, active.axisCoords.labelX - axisPillWidth / 2),
  );

  return (
    <div
      className="mirl-root"
      role="region"
      aria-label="Explorador comparativo do alcance imperial no Magrebe medieval"
    >
      <style>{`
        .mirl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .mirl-top-bar {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .mirl-polities {
          display: flex;
          flex-wrap: wrap;
          gap: 0.42rem;
        }
        .mirl-btn {
          min-height: 44px;
          padding: 0.42rem 0.76rem;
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
        .mirl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .mirl-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .mirl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .mirl-btn--reset:hover {
          color: var(--ink);
        }
        .mirl-btn:focus-visible,
        .mirl-toggle:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .mirl-toggles-row {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem 0.85rem;
          padding: 0.65rem 0;
          border-bottom: 1px solid var(--line);
        }
        .mirl-toggles {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem;
        }
        .mirl-toggle {
          min-height: 44px;
          display: inline-flex;
          align-items: center;
          gap: 0.48rem;
          padding: 0.38rem 0.74rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: var(--surface);
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 0.79rem;
          font-weight: 600;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease;
        }
        .mirl-toggle:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .mirl-toggle[data-active="true"] {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .mirl-check-dot {
          width: 12px;
          height: 12px;
          border-radius: 3px;
          border: 1.5px solid var(--border-strong);
          background: transparent;
          display: inline-block;
          flex-shrink: 0;
        }
        .mirl-toggle[data-active="true"] .mirl-check-dot {
          border-color: var(--accent);
          background: var(--accent);
        }
        .mirl-map-card {
          margin: 0.8rem 0 0.75rem;
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.7rem 0.75rem 0.6rem;
        }
        .mirl-map-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem 0.75rem;
          margin-bottom: 0.4rem;
        }
        .mirl-map-title {
          font-size: 0.84rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0;
        }
        .mirl-map-badge {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.73rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.12rem 0.5rem;
          border-radius: 999px;
        }
        .mirl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.9rem;
          margin-bottom: 0.45rem;
          font-size: 0.71rem;
          color: var(--muted);
        }
        .mirl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.34rem;
        }
        .mirl-swatch {
          width: 12px;
          height: 10px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .mirl-swatch--hatch {
          background: repeating-linear-gradient(
            -45deg,
            var(--accent-soft),
            var(--accent-soft) 2px,
            var(--border-strong) 2px,
            var(--border-strong) 3.2px
          );
          border: 1px dashed var(--border-strong);
        }
        .mirl-swatch--line-sahara {
          width: 16px;
          height: 0;
          border-top: 2px dashed var(--chart-5, #7d6200);
        }
        .mirl-swatch--line-sea {
          width: 16px;
          height: 0;
          border-top: 2px dotted var(--chart-1, #006ba4);
        }
        .mirl-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .mirl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.55rem;
          padding: 0 0 0.75rem;
        }
        .mirl-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.58rem 0.68rem;
          min-width: 0;
        }
        .mirl-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .mirl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.98rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.25;
        }
        .mirl-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .mirl-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.16rem;
          line-height: 1.25;
        }
        .mirl-analysis-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.65rem;
        }
        .mirl-analysis-box {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.64rem 0.82rem;
          font-size: 0.82rem;
          line-height: 1.48;
          color: var(--ink);
        }
        .mirl-analysis-box--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft);
        }
        .mirl-analysis-tag {
          display: block;
          font-size: 0.71rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.22rem;
        }
        .mirl-analysis-box--warn .mirl-analysis-tag {
          color: var(--warn);
        }
        .mirl-analysis-box p {
          margin: 0;
        }
        .mirl-footnote {
          margin: 0.58rem 0 0;
          font-size: 0.72rem;
          line-height: 1.45;
          color: var(--muted);
        }
        @media (max-width: 740px) {
          .mirl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .mirl-analysis-grid {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      <div className="mirl-top-bar">
        <div
          className="mirl-polities"
          role="group"
          aria-label="Selecionar formação política do Magrebe medieval"
        >
          {POLITY_ORDER.map((key) => {
            const item = MAGHREB_POLITIES[key];
            const isSelected = polity === key;
            return (
              <button
                key={key}
                type="button"
                className="mirl-btn"
                data-active={isSelected}
                aria-pressed={isSelected}
                onClick={() => setPolity(key)}
              >
                {item.buttonLabel}
              </button>
            );
          })}
        </div>
        <button
          type="button"
          className="mirl-btn mirl-btn--reset"
          onClick={handleReset}
          aria-label="Restaurar configuração inicial do explorador"
        >
          Resetar
        </button>
      </div>

      <div className="mirl-toggles-row">
        <div className="mirl-toggles" role="group" aria-label="Camadas do mapa geopolítico">
          <button
            type="button"
            className="mirl-toggle"
            data-active={showTradeRoutes}
            aria-pressed={showTradeRoutes}
            onClick={() => setShowTradeRoutes((v) => !v)}
          >
            <span className="mirl-check-dot" aria-hidden="true" />
            Rotas transaarianas e marítimas
          </button>
          <button
            type="button"
            className="mirl-toggle"
            data-active={showAndalusLink}
            aria-pressed={showAndalusLink}
            onClick={() => setShowAndalusLink((v) => !v)}
          >
            <span className="mirl-check-dot" aria-hidden="true" />
            Vínculo com Al-Andalus / Sicília
          </button>
        </div>
      </div>

      <div className="mirl-map-card">
        <div className="mirl-map-head">
          <h4 className="mirl-map-title">
            {active.fullTitle} ({active.period})
          </h4>
          <span className="mirl-map-badge">{active.scopeBadge}</span>
        </div>

        <div className="mirl-legend">
          {polity === 'tripartite' ? (
            <>
              <span className="mirl-legend-item">
                <span
                  className="mirl-swatch"
                  style={{
                    background: 'var(--chart-2, #b85000)',
                    opacity: 0.78,
                  }}
                />
                Merínidas (Fez)
              </span>
              <span className="mirl-legend-item">
                <span
                  className="mirl-swatch"
                  style={{
                    background: 'var(--chart-1, #006ba4)',
                    opacity: 0.78,
                  }}
                />
                Zianidas (Tremecém)
              </span>
              <span className="mirl-legend-item">
                <span
                  className="mirl-swatch"
                  style={{
                    background: 'var(--chart-3, #007556)',
                    opacity: 0.78,
                  }}
                />
                Háfsidas (Túnis)
              </span>
            </>
          ) : (
            <span className="mirl-legend-item">
              <span
                className="mirl-swatch"
                style={{
                  background: 'var(--accent)',
                  opacity: 0.75,
                }}
              />
              Controle direto
            </span>
          )}
          <span className="mirl-legend-item">
            <span className="mirl-swatch mirl-swatch--hatch" />
            Influência tributária / disputada
          </span>
          {showTradeRoutes && (
            <>
              <span className="mirl-legend-item">
                <span className="mirl-swatch--line-sahara" />
                Eixos transaarianos
              </span>
              <span className="mirl-legend-item">
                <span className="mirl-swatch--line-sea" />
                Rotas mediterrâneas
              </span>
            </>
          )}
        </div>

        <svg
          className="mirl-svg"
          viewBox="0 0 720 330"
          role="img"
          aria-label={`Mapa esquemático do Ocidente Islâmico sob ${active.fullTitle} (${active.period}): alcance máximo de ${active.reachLabel}, capitais ${active.capitalsSummary}, com ${summary.directRegionsCount} zonas em controle direto e ${summary.tributaryRegionsCount} zonas de influência tributária ou disputada.`}
        >
          <defs>
            <pattern
              id={hatchId}
              width="8"
              height="8"
              patternTransform="rotate(45 0 0)"
              patternUnits="userSpaceOnUse"
            >
              <rect width="8" height="8" fill="var(--surface)" />
              <line
                x1="0"
                y1="0"
                x2="0"
                y2="8"
                stroke="var(--border-strong)"
                strokeWidth="2.2"
                strokeOpacity="0.55"
              />
            </pattern>
          </defs>

          {/* Fundo marítimo */}
          <rect
            x="6"
            y="6"
            width="708"
            height="318"
            rx="10"
            fill="var(--surface-elevated, var(--paper))"
            stroke="var(--line)"
            strokeWidth="1"
          />

          {/* Rótulos oceânicos / marítimos */}
          <text
            x="44"
            y="148"
            textAnchor="middle"
            fontSize="9.5"
            fontStyle="italic"
            fill="var(--muted)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            transform="rotate(-90 44 148)"
          >
            Oceano Atlântico
          </text>
          <text
            x="366"
            y="62"
            textAnchor="middle"
            fontSize="10.2"
            fontStyle="italic"
            fill="var(--muted)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Mar Mediterrâneo
          </text>

          {/* Bloco 1: Al-Andalus (Norte-Oeste) */}
          <path
            d="M 102 22 L 258 22 L 268 70 L 214 90 L 142 92 L 106 72 Z"
            fill={regionStyles.andalus.fill}
            fillOpacity={regionStyles.andalus.fillOpacity}
            stroke={regionStyles.andalus.stroke}
            strokeWidth={regionStyles.andalus.strokeWidth}
            strokeDasharray={regionStyles.andalus.strokeDasharray}
          />
          <text
            x="180"
            y="36"
            textAnchor="middle"
            fontSize="10"
            fontWeight="700"
            fill="var(--ink)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Al-Andalus
          </text>
          <text
            x="130"
            y="105"
            textAnchor="middle"
            fontSize="8.2"
            fill="var(--muted)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Estreito de Gibraltar
          </text>

          {/* Bloco 2: Sicília (Norte-Leste) */}
          <path
            d="M 498 42 L 568 38 L 558 80 L 508 74 Z"
            fill={regionStyles.sicily.fill}
            fillOpacity={regionStyles.sicily.fillOpacity}
            stroke={regionStyles.sicily.stroke}
            strokeWidth={regionStyles.sicily.strokeWidth}
            strokeDasharray={regionStyles.sicily.strokeDasharray}
          />
          <text
            x="533"
            y="31"
            textAnchor="middle"
            fontSize="9.8"
            fontWeight="700"
            fill="var(--ink)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Sicília
          </text>

          {/* Bloco 3: Magrebe Extremo (al-Maghrib al-Aqsa) */}
          <path
            d="M 104 114 L 246 114 L 246 218 L 102 218 L 88 168 Z"
            fill={regionStyles.far_maghreb.fill}
            fillOpacity={regionStyles.far_maghreb.fillOpacity}
            stroke={regionStyles.far_maghreb.stroke}
            strokeWidth={regionStyles.far_maghreb.strokeWidth}
            strokeDasharray={regionStyles.far_maghreb.strokeDasharray}
          />
          <text
            x="170"
            y="129"
            textAnchor="middle"
            fontSize="9.8"
            fontWeight="700"
            fill="var(--ink)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Magrebe Extremo
          </text>
          <text
            x="170"
            y="140"
            textAnchor="middle"
            fontSize="8"
            fill="var(--muted)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            (al-Maghrib al-Aqsa)
          </text>

          {/* Bloco 4: Magrebe Central (al-Maghrib al-Awsat) */}
          <path
            d="M 252 114 L 444 114 L 444 218 L 252 218 Z"
            fill={regionStyles.central_maghreb.fill}
            fillOpacity={regionStyles.central_maghreb.fillOpacity}
            stroke={regionStyles.central_maghreb.stroke}
            strokeWidth={regionStyles.central_maghreb.strokeWidth}
            strokeDasharray={regionStyles.central_maghreb.strokeDasharray}
          />
          <text
            x="348"
            y="129"
            textAnchor="middle"
            fontSize="9.8"
            fontWeight="700"
            fill="var(--ink)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Magrebe Central
          </text>
          <text
            x="348"
            y="140"
            textAnchor="middle"
            fontSize="8"
            fill="var(--muted)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            (al-Maghrib al-Awsat)
          </text>

          {/* Bloco 5: Ifriqiya */}
          <path
            d="M 450 108 L 552 108 L 560 218 L 450 218 Z"
            fill={regionStyles.ifriqiya.fill}
            fillOpacity={regionStyles.ifriqiya.fillOpacity}
            stroke={regionStyles.ifriqiya.stroke}
            strokeWidth={regionStyles.ifriqiya.strokeWidth}
            strokeDasharray={regionStyles.ifriqiya.strokeDasharray}
          />
          <text
            x="504"
            y="204"
            textAnchor="middle"
            fontSize="10"
            fontWeight="700"
            fontStyle="italic"
            fill="var(--ink)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Ifriqiya
          </text>

          {/* Bloco 6: Tripolitânia */}
          <path
            d="M 566 146 L 686 154 L 686 226 L 566 226 Z"
            fill={regionStyles.tripolitania.fill}
            fillOpacity={regionStyles.tripolitania.fillOpacity}
            stroke={regionStyles.tripolitania.stroke}
            strokeWidth={regionStyles.tripolitania.strokeWidth}
            strokeDasharray={regionStyles.tripolitania.strokeDasharray}
          />
          <text
            x="626"
            y="174"
            textAnchor="middle"
            fontSize="9.6"
            fontWeight="700"
            fill="var(--ink)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Tripolitânia
          </text>
          <circle
            cx="638"
            cy="155"
            r="3.2"
            fill="var(--ink)"
          />
          <text
            x="638"
            y="146"
            textAnchor="middle"
            fontSize="8.3"
            fontWeight="600"
            fill="var(--muted)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Trípoli
          </text>

          {/* Bloco 7: Faixa Saariana / Sijilmasa */}
          <path
            d="M 108 230 L 678 232 L 678 312 L 108 312 Z"
            fill={regionStyles.sahara_sijilmasa.fill}
            fillOpacity={regionStyles.sahara_sijilmasa.fillOpacity}
            stroke={regionStyles.sahara_sijilmasa.stroke}
            strokeWidth={regionStyles.sahara_sijilmasa.strokeWidth}
            strokeDasharray={regionStyles.sahara_sijilmasa.strokeDasharray}
          />
          <text
            x="358"
            y="300"
            textAnchor="middle"
            fontSize="8.8"
            fontWeight="600"
            fill="var(--muted)"
            paintOrder="stroke"
            stroke="var(--surface-elevated, var(--paper))"
            strokeWidth="3"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Corredor Pré-Saariano e Rotas do Ouro (Sijilmasa · Ghadames → Sahel)
          </text>

          {/* Camada opcional: Rotas transaarianas e marítimas */}
          {showTradeRoutes && (
            <g>
              {/* Eixo transaariano ocidental: Fez/Marrakesh -> Sijilmasa -> Sul */}
              <path
                d="M 164 186 L 198 258 L 176 310"
                fill="none"
                stroke="var(--chart-5, #7d6200)"
                strokeWidth="2.1"
                strokeDasharray="5 3"
              />
              {/* Eixo transaariano central: Kairouan/Trípoli -> Ghadames -> Sul */}
              <path
                d="M 504 162 L 552 268 L 542 310"
                fill="none"
                stroke="var(--chart-5, #7d6200)"
                strokeWidth="2.1"
                strokeDasharray="5 3"
              />
              <circle cx="552" cy="268" r="3.4" fill="var(--chart-5, #7d6200)" />
              <text
                x="562"
                y="271"
                fontSize="8.4"
                fontWeight="600"
                fill="var(--ink)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                Ghadames
              </text>

              {/* Rotas marítimas mediterrâneas */}
              <path
                d="M 224 114 Q 340 82 504 112"
                fill="none"
                stroke="var(--chart-1, #006ba4)"
                strokeWidth="1.9"
                strokeDasharray="2.5 3.5"
              />
              <path
                d="M 532 108 Q 618 82 692 94"
                fill="none"
                stroke="var(--chart-1, #006ba4)"
                strokeWidth="1.9"
                strokeDasharray="2.5 3.5"
              />
              <text
                x="644"
                y="84"
                textAnchor="middle"
                fontSize="8.2"
                fill="var(--chart-1, #006ba4)"
                fontWeight="600"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                → Alexandria / Levante
              </text>
            </g>
          )}

          {/* Camada opcional: Vínculo Al-Andalus / Sicília */}
          {showAndalusLink && active.andalusArcActive && (
            <path
              d="M 186 114 Q 178 96 180 78"
              fill="none"
              stroke="var(--accent)"
              strokeWidth="2.5"
              strokeDasharray="4 2"
            />
          )}
          {showAndalusLink && active.sicilyArcActive && (
            <path
              d="M 518 112 Q 528 92 528 70"
              fill="none"
              stroke="var(--accent)"
              strokeWidth="2.5"
              strokeDasharray="4 2"
            />
          )}

          {/* Cota de alcance máximo (linha com terminais discretos) */}
          <g>
            <line
              x1={active.axisCoords.x1}
              y1={active.axisCoords.y1}
              x2={active.axisCoords.x2}
              y2={active.axisCoords.y2}
              stroke="var(--warn)"
              strokeWidth="2"
              strokeDasharray="6 3"
            />
            <circle cx={active.axisCoords.x1} cy={active.axisCoords.y1} r="3.5" fill="var(--warn)" />
            <circle cx={active.axisCoords.x2} cy={active.axisCoords.y2} r="3.5" fill="var(--warn)" />
            <rect
              x={axisPillX}
              y={active.axisCoords.labelY - 10}
              width={axisPillWidth}
              height="18"
              rx="4"
              fill="var(--surface)"
              stroke="var(--warn)"
              strokeOpacity="0.65"
              strokeWidth="1"
            />
            <text
              x={axisPillX + axisPillWidth / 2}
              y={active.axisCoords.labelY + 2.5}
              textAnchor="middle"
              fontSize="8.6"
              fontWeight="700"
              fill="var(--warn)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {axisLabelText}
            </text>
          </g>

          {/* Marcadores de capitais */}
          {visibleCapitals.map((cap) => (
            <g key={cap.id}>
              <circle
                cx={cap.x}
                cy={cap.y}
                r={cap.primary ? 6 : 4.6}
                fill={cap.primary ? 'var(--accent)' : 'var(--ink)'}
                stroke="var(--paper)"
                strokeWidth="2"
              />
              <text
                x={cap.x + cap.labelDx}
                y={cap.y + cap.labelDy}
                textAnchor={cap.anchor}
                fontSize={cap.primary ? '9.8' : '9'}
                fontWeight="700"
                fill="var(--ink)"
                paintOrder="stroke"
                stroke="var(--surface-elevated, var(--paper))"
                strokeWidth="3.2"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                {cap.label}
              </text>
              {cap.sublabel && (
                <text
                  x={cap.x + cap.labelDx}
                  y={cap.y + cap.labelDy + 10.5}
                  textAnchor={cap.anchor}
                  fontSize="7.9"
                  fontWeight="600"
                  fill="var(--muted)"
                  paintOrder="stroke"
                  stroke="var(--surface-elevated, var(--paper))"
                  strokeWidth="2.8"
                  fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                >
                  ({cap.sublabel})
                </text>
              )}
            </g>
          ))}
        </svg>
      </div>

      <div className="mirl-metrics" aria-live="polite">
        <div className="mirl-metric">
          <div className="mirl-metric-label">Alcance geopolítico máximo</div>
          <div
            className="mirl-metric-value"
            data-tone={polity === 'almohad' ? 'ok' : undefined}
          >
            {active.reachLabel}
          </div>
          <div className="mirl-metric-sub">
            {active.phaseNote ?? `Período histórico: ${active.period}`}
          </div>
        </div>

        <div className="mirl-metric">
          <div className="mirl-metric-label">Tempo de mensageiro</div>
          <div className="mirl-metric-value">{active.messengerTime}</div>
          <div className="mirl-metric-sub">Comunicação entre extremos ativos</div>
        </div>

        <div className="mirl-metric">
          <div className="mirl-metric-label">Mobilização de campanha</div>
          <div className="mirl-metric-value">{active.campaignTime}</div>
          <div className="mirl-metric-sub">Restrição logística de exércitos pré-modernos</div>
        </div>

        <div className="mirl-metric">
          <div className="mirl-metric-label">Capitais e sedes</div>
          <div className="mirl-metric-value">{active.capitalsSummary}</div>
          <div className="mirl-metric-sub">
            {summary.directRegionsCount}{' '}
            {summary.directRegionsCount === 1 ? 'zona direta' : 'zonas diretas'} ·{' '}
            {summary.tributaryRegionsCount} tributária(s)
          </div>
        </div>
      </div>

      <div className="mirl-analysis-grid" aria-live="polite">
        <div className="mirl-analysis-box">
          <span className="mirl-analysis-tag">Base social e doutrinária</span>
          <p>{active.socialDoctrinalBase}</p>
        </div>
        <div className="mirl-analysis-box mirl-analysis-box--warn">
          <span className="mirl-analysis-tag">Principal vulnerabilidade geopolítica</span>
          <p>{active.geopoliticalVulnerability}</p>
        </div>
      </div>

      <p className="mirl-footnote">
        Mapa esquemático comparativo das zonas de autoridade política medieval (fronteiras
        fluidas e tributárias, não Estados-nação modernos). Os intervalos nos botões de
        Almorávidas (1056–1147) e Almóadas (1147–1269) referem-se à <em>fase imperial</em> de
        domínio magrebino-andalusi; seus movimentos iniciaram-se respectivamente em 1040 (Ibn
        Yasin no Saara) e 1121 (Ibn Tumart em Tinmal), em harmonia com a cronologia integral
        do Capítulo 20 e do Apêndice A. Alcances em quilômetros e tempos de deslocamento
        expressam ordens de grandeza sintetizadas de Abun-Nasr (1987), Fromherz (2010),
        Rouighi (2011) e Bennison (2016).
      </p>
    </div>
  );
}

export const maghrebImperialReachLabWidget: WidgetDefinition<MaghrebImperialReachProps> = {
  id: 'maghreb-imperial-reach-lab',
  bookSlug: 'magrebe-medieval',
  kind: 'interactive_lab',
  title: 'Alcance imperial no Magrebe medieval: território, logística e vulnerabilidades',
  propsSchema: maghrebImperialReachPropsSchema,
  defaultProps: MAGHREB_IMPERIAL_REACH_DEFAULT_PROPS,
  Component: MaghrebImperialReachLabComponent,
};

export default maghrebImperialReachLabWidget;
