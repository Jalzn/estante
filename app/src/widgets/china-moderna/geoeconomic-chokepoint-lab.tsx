import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const geoeconomicChokepointPropsSchema = z
  .object({
    lithographyRestriction: z.number().min(0).max(100).default(75),
    edaRestriction: z.number().min(0).max(100).default(60),
    rareEarthRestriction: z.number().min(0).max(100).default(30),
    domesticSubsidy: z.number().min(0).max(100).default(65),
  })
  .strict();

export type GeoeconomicChokepointProps = z.infer<typeof geoeconomicChokepointPropsSchema>;

export const GEOECONOMIC_CHOKEPOINT_DEFAULT_PROPS: GeoeconomicChokepointProps = {
  lithographyRestriction: 75,
  edaRestriction: 60,
  rareEarthRestriction: 30,
  domesticSubsidy: 65,
};

export interface ChokepointPreset {
  id: 'status_quo' | 'total_tech_blockade' | 'symmetric_mineral_retaliation';
  label: string;
  params: GeoeconomicChokepointProps;
}

export const GEOECONOMIC_CHOKEPOINT_PRESETS: readonly ChokepointPreset[] = [
  {
    id: 'status_quo',
    label: 'Status Quo 2024–25',
    params: {
      lithographyRestriction: 75,
      edaRestriction: 60,
      rareEarthRestriction: 30,
      domesticSubsidy: 65,
    },
  },
  {
    id: 'total_tech_blockade',
    label: 'Bloqueio Tecnológico Total',
    params: {
      lithographyRestriction: 98,
      edaRestriction: 95,
      rareEarthRestriction: 35,
      domesticSubsidy: 90,
    },
  },
  {
    id: 'symmetric_mineral_retaliation',
    label: 'Retaliação Simétrica em Minerais',
    params: {
      lithographyRestriction: 85,
      edaRestriction: 75,
      rareEarthRestriction: 90,
      domesticSubsidy: 80,
    },
  },
] as const;

export interface ActorVulnerability {
  id: 'china' | 'us' | 'allies';
  label: string;
  shortLabel: string;
  shortTerm: number; // 0..100 (1–3 anos)
  mediumTerm: number; // 0..100 (5–10 anos)
  delta: number; // mediumTerm - shortTerm
}

export interface LithographySweepPoint {
  lithographyRestriction: number;
  chinaShortTerm: number;
  chinaMediumTerm: number;
  domesticSubstitution: number;
}

export interface GeoeconomicChokepointResult {
  actors: readonly ActorVulnerability[];
  china: ActorVulnerability;
  us: ActorVulnerability;
  allies: ActorVulnerability;
  domesticSubstitutionIndex: number; // 0..100 (5–10 anos)
  lithographySubstitution: number; // 0..100
  edaSubstitution: number; // 0..100
  globalCostPremiumPct: number; // % sobrecusto na cadeia global
  chokepointErosionPts: number; // china.shortTerm - china.mediumTerm
  mineralErosionPts: number; // alívio de EUA em minerais em 5–10 anos
  sweepCurve: LithographySweepPoint[];
  regimeTag: string;
  diagnosis: string;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function formatPt(value: number, digits = 1): string {
  return value.toFixed(digits).replace('.', ',');
}

function formatSignedPt(value: number, digits = 0): string {
  const prefix = value > 0.04 ? '+' : value < -0.04 ? '−' : '';
  return `${prefix}${Math.abs(value).toFixed(digits).replace('.', ',')}`;
}

function evaluateCoreState(params: GeoeconomicChokepointProps) {
  const L = clamp(params.lithographyRestriction, 0, 100) / 100;
  const E = clamp(params.edaRestriction, 0, 100) / 100;
  const R = clamp(params.rareEarthRestriction, 0, 100) / 100;
  const S = clamp(params.domesticSubsidy, 0, 100) / 100;

  // 1. Substituição doméstica chinesa no horizonte de 5–10 anos (paradoxo da interdependência armada):
  // Restrições severas eliminam alternativas comerciais e criam mercado cativo doméstico;
  // combinadas a subsídios (Big Fund / compras públicas), aceleram a curva de aprendizado local.
  // EDA substitui mais rápido do que litografia EUV de fronteira física.
  const edaSubstitution = clamp(18 + 38 * S + 28 * E + 12 * E * S, 0, 92);
  const lithographySubstitution = clamp(
    12 + 30 * S + 20 * L + 12 * L * S - 6 * Math.max(0, L - 0.8),
    0,
    76,
  );
  const domesticSubstitutionIndex = clamp(
    0.58 * lithographySubstitution + 0.42 * edaSubstitution,
    0,
    100,
  );

  // 2. Vulnerabilidade da China: Curto prazo (1–3a) vs. Médio prazo (5–10a)
  const chinaShortTerm = clamp(8 + 56 * L + 28 * E + 10 * L * E - 7 * S + 4 * R, 0, 100);
  const erosionFactor = 0.56 * (domesticSubstitutionIndex / 100);
  const chinaMediumTerm = clamp(
    chinaShortTerm * (1 - erosionFactor) + 6 * Math.max(0, L - 0.7) + 3 * R,
    0,
    100,
  );

  // 3. Vulnerabilidade dos EUA: Curto prazo (exposição a refino de minerais + perda de receita em chips)
  // vs. Médio prazo (diversificação mais rápida do refino mineral ~52%, porém perda permanente de escala na China)
  const usShortTerm = clamp(6 + 52 * R + 16 * E + 10 * L + 8 * R * L, 0, 100);
  const mineralDiversificationShare = 0.52;
  const usMediumTerm = clamp(
    6 +
      52 * R * (1 - mineralDiversificationShare) +
      22 * (domesticSubstitutionIndex / 100) * (0.4 + 0.6 * Math.max(L, E)) +
      5 * L,
    0,
    100,
  );

  // 4. Vulnerabilidade de Aliados e Países Terceiros (ASML/Países Baixos, Japão, Coreia do Sul, Taiwan, Europa, Sul Global)
  const alliesShortTerm = clamp(10 + 28 * L + 16 * E + 42 * R + 8 * L * R, 0, 100);
  const alliesMediumTerm = clamp(
    10 +
      20 * L +
      10 * E +
      22 * R +
      14 * (domesticSubstitutionIndex / 100) * Math.max(L, E),
    0,
    100,
  );

  // 5. Sobrecusto estimado na cadeia global (%) por duplicação fabril, licenciamento e friend-shoring
  const globalCostPremiumPct = clamp(
    2.0 + 14.0 * L + 8.5 * E + 13.5 * R + 7.0 * L * R + 4.5 * S * Math.max(L, E),
    0,
    55,
  );

  return {
    chinaShortTerm,
    chinaMediumTerm,
    usShortTerm,
    usMediumTerm,
    alliesShortTerm,
    alliesMediumTerm,
    domesticSubstitutionIndex,
    lithographySubstitution,
    edaSubstitution,
    globalCostPremiumPct,
  };
}

export function simulateGeoeconomicChokepoint(
  params: GeoeconomicChokepointProps,
): GeoeconomicChokepointResult {
  const core = evaluateCoreState(params);

  const china: ActorVulnerability = {
    id: 'china',
    label: 'China',
    shortLabel: 'China',
    shortTerm: core.chinaShortTerm,
    mediumTerm: core.chinaMediumTerm,
    delta: core.chinaMediumTerm - core.chinaShortTerm,
  };
  const us: ActorVulnerability = {
    id: 'us',
    label: 'Estados Unidos',
    shortLabel: 'EUA',
    shortTerm: core.usShortTerm,
    mediumTerm: core.usMediumTerm,
    delta: core.usMediumTerm - core.usShortTerm,
  };
  const allies: ActorVulnerability = {
    id: 'allies',
    label: 'Aliados / Terceiros',
    shortLabel: 'Aliados',
    shortTerm: core.alliesShortTerm,
    mediumTerm: core.alliesMediumTerm,
    delta: core.alliesMediumTerm - core.alliesShortTerm,
  };

  // Curva de varredura sobre lithographyRestriction (0..100) mantendo demais controles constantes
  const sweepCurve: LithographySweepPoint[] = [];
  for (let litho = 0; litho <= 100; litho += 10) {
    const pt = evaluateCoreState({
      ...params,
      lithographyRestriction: litho,
    });
    sweepCurve.push({
      lithographyRestriction: litho,
      chinaShortTerm: pt.chinaShortTerm,
      chinaMediumTerm: pt.chinaMediumTerm,
      domesticSubstitution: pt.domesticSubstitutionIndex,
    });
  }

  const chokepointErosionPts = Math.max(0, china.shortTerm - china.mediumTerm);
  const mineralErosionPts = Math.max(0, us.shortTerm - us.mediumTerm);

  let regimeTag: string;
  let diagnosis: string;

  if (params.rareEarthRestriction >= 70 && params.lithographyRestriction >= 70) {
    regimeTag = 'Escalada simétrica e bifurcação custosa';
    diagnosis = `A combinação de controles rígidos em semicondutores com retaliação chinesa em terras raras e grafite eleva o sobrecusto global para +${formatPt(core.globalCostPremiumPct, 1)}% e penaliza desproporcionalmente aliados e países terceiros (vulnerabilidade imediata de ${formatPt(allies.shortTerm, 0)}). Contudo, a assimetria temporal prevalece: o refino mineral fora da China diversifica-se mais rápido em 5–10 anos (alívio de ${formatPt(mineralErosionPts, 0)} pts nos EUA), ao passo que o bloqueio de chips impulsiona a substituição doméstica chinesa para ${formatPt(core.domesticSubstitutionIndex, 0)}%.`;
  } else if (params.lithographyRestriction >= 85 && params.edaRestriction >= 75) {
    regimeTag = 'Paradoxo da interdependência armada (bloqueio máximo)';
    diagnosis = `O bloqueio quase total em litografia EUV/DUV e software EDA impõe um choque imediato severo à China (${formatPt(china.shortTerm, 0)}/100 em 1–3 anos). Paradoxalmente, ao fechar alternativas comerciais, ele cria um mercado cativo doméstico: somado a subsídios elevados, o índice de substituição chinesa sobe para ${formatPt(core.domesticSubstitutionIndex, 0)}% em 5–10 anos, reduzindo o poder do gargalo em ${formatPt(chokepointErosionPts, 0)} pontos e retirando receita de P&D das empresas ocidentais.`;
  } else if (params.lithographyRestriction <= 30 && params.edaRestriction <= 30 && params.rareEarthRestriction <= 30) {
    regimeTag = 'Interdependência aberta de baixo atrito';
    diagnosis = `Com controles moderados em ambos os lados, o sobrecusto da cadeia global permanece contido (+${formatPt(core.globalCostPremiumPct, 1)}%) e a vulnerabilidade imediata de todos os atores é reduzida. Empresas chinesas mantêm acesso a ferramentas globais de fronteira, o que reduz o incentivo econômico urgente para duplicar integralmente a cadeia doméstica (${formatPt(core.domesticSubstitutionIndex, 0)}%).`;
  } else {
    regimeTag = 'Contenção seletiva (“pequeno quintal, cerca alta”)';
    diagnosis = `No equilíbrio de contenção seletiva (próximo ao status quo 2024–25), a China enfrenta gargalo agudo nos nós mais avançados no curto prazo (${formatPt(china.shortTerm, 0)}/100), mas dilui parte dessa exposição para ${formatPt(china.mediumTerm, 0)}/100 em 5–10 anos via substituição em EDA (${formatPt(core.edaSubstitution, 0)}%) e litografia madura (${formatPt(core.lithographySubstitution, 0)}%). Aliados industriais (Países Baixos, Japão, Coreia do Sul e Taiwan) arcam com o fogo cruzado entre perda de vendas e risco mineral.`;
  }

  return {
    actors: [china, us, allies],
    china,
    us,
    allies,
    domesticSubstitutionIndex: core.domesticSubstitutionIndex,
    lithographySubstitution: core.lithographySubstitution,
    edaSubstitution: core.edaSubstitution,
    globalCostPremiumPct: core.globalCostPremiumPct,
    chokepointErosionPts,
    mineralErosionPts,
    sweepCurve,
    regimeTag,
    diagnosis,
  };
}

function isPresetActive(
  current: GeoeconomicChokepointProps,
  preset: GeoeconomicChokepointProps,
): boolean {
  return (
    Math.abs(current.lithographyRestriction - preset.lithographyRestriction) <= 1 &&
    Math.abs(current.edaRestriction - preset.edaRestriction) <= 1 &&
    Math.abs(current.rareEarthRestriction - preset.rareEarthRestriction) <= 1 &&
    Math.abs(current.domesticSubsidy - preset.domesticSubsidy) <= 1
  );
}

function GeoeconomicChokepointLabComponent(props: GeoeconomicChokepointProps) {
  const uid = useId();
  const [lithographyRestriction, setLithographyRestriction] = useState<number>(
    props.lithographyRestriction,
  );
  const [edaRestriction, setEdaRestriction] = useState<number>(props.edaRestriction);
  const [rareEarthRestriction, setRareEarthRestriction] = useState<number>(
    props.rareEarthRestriction,
  );
  const [domesticSubsidy, setDomesticSubsidy] = useState<number>(props.domesticSubsidy);

  useEffect(() => {
    setLithographyRestriction(props.lithographyRestriction);
  }, [props.lithographyRestriction]);

  useEffect(() => {
    setEdaRestriction(props.edaRestriction);
  }, [props.edaRestriction]);

  useEffect(() => {
    setRareEarthRestriction(props.rareEarthRestriction);
  }, [props.rareEarthRestriction]);

  useEffect(() => {
    setDomesticSubsidy(props.domesticSubsidy);
  }, [props.domesticSubsidy]);

  const currentParams = useMemo<GeoeconomicChokepointProps>(
    () => ({
      lithographyRestriction,
      edaRestriction,
      rareEarthRestriction,
      domesticSubsidy,
    }),
    [lithographyRestriction, edaRestriction, rareEarthRestriction, domesticSubsidy],
  );

  const sim = useMemo(() => simulateGeoeconomicChokepoint(currentParams), [currentParams]);

  const applyPreset = (preset: ChokepointPreset) => {
    setLithographyRestriction(preset.params.lithographyRestriction);
    setEdaRestriction(preset.params.edaRestriction);
    setRareEarthRestriction(preset.params.rareEarthRestriction);
    setDomesticSubsidy(preset.params.domesticSubsidy);
  };

  const handleReset = () => {
    setLithographyRestriction(props.lithographyRestriction);
    setEdaRestriction(props.edaRestriction);
    setRareEarthRestriction(props.rareEarthRestriction);
    setDomesticSubsidy(props.domesticSubsidy);
  };

  // --- Geometria do Painel ①: Matriz de Vulnerabilidade (CP vs. MP) ---
  const mLeft = 78;
  const mRight = 342;
  const mTop = 34;
  const mBottom = 192;
  const mW = mRight - mLeft;

  const mapVulnX = (v: number) => mLeft + (clamp(v, 0, 100) / 100) * mW;
  const stress60X = mapVulnX(60);

  // --- Geometria do Painel ②: Paradoxo da Interdependência Armada ---
  const pLeft = 44;
  const pRight = 352;
  const pTop = 28;
  const pBottom = 186;
  const pW = pRight - pLeft;
  const pH = pBottom - pTop;

  const mapLithoX = (val: number) => pLeft + (clamp(val, 0, 100) / 100) * pW;
  const mapPctY = (val: number) => pBottom - (clamp(val, 0, 100) / 100) * pH;

  const stSweepPath = sim.sweepCurve
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapLithoX(pt.lithographyRestriction).toFixed(1)} ${mapPctY(pt.chinaShortTerm).toFixed(1)}`,
    )
    .join(' ');
  const mtSweepPath = sim.sweepCurve
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapLithoX(pt.lithographyRestriction).toFixed(1)} ${mapPctY(pt.chinaMediumTerm).toFixed(1)}`,
    )
    .join(' ');
  const subSweepPath = sim.sweepCurve
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapLithoX(pt.lithographyRestriction).toFixed(1)} ${mapPctY(pt.domesticSubstitution).toFixed(1)}`,
    )
    .join(' ');

  const curLithoX = mapLithoX(lithographyRestriction);
  const curChinaStY = mapPctY(sim.china.shortTerm);
  const curChinaMtY = mapPctY(sim.china.mediumTerm);
  const curSubY = mapPctY(sim.domesticSubstitutionIndex);

  const endPt = sim.sweepCurve[sim.sweepCurve.length - 1];
  const endStY = mapPctY(endPt.chinaShortTerm);
  const endSubY = mapPctY(endPt.domesticSubstitution);
  const endMtY = mapPctY(endPt.chinaMediumTerm);

  return (
    <div
      className="gcl-root"
      role="region"
      aria-label="Laboratório interativo de interdependência armada, gargalos em semicondutores e retaliação em minerais críticos"
    >
      <style>{`
        .gcl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .gcl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .gcl-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
        }
        .gcl-btn {
          min-height: 38px;
          padding: 0.35rem 0.72rem;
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
        .gcl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .gcl-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .gcl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .gcl-btn--reset:hover {
          color: var(--ink);
        }
        .gcl-btn:focus-visible,
        .gcl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .gcl-controls-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.8rem 1.4rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .gcl-control {
          min-width: 0;
        }
        .gcl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.5rem;
          margin-bottom: 0.2rem;
        }
        .gcl-label {
          font-size: 0.82rem;
          font-weight: 600;
          color: var(--ink);
        }
        .gcl-control-hint {
          font-size: 0.71rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.3;
        }
        .gcl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.08rem 0.46rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .gcl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .gcl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.5rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .gcl-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.55rem 0.65rem;
          min-width: 0;
        }
        .gcl-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .gcl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.03rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .gcl-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .gcl-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .gcl-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.15rem;
          line-height: 1.25;
        }
        .gcl-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .gcl-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.65rem 0.7rem 0.55rem;
          min-width: 0;
        }
        .gcl-panel-title {
          font-size: 0.78rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.18rem;
          line-height: 1.3;
        }
        .gcl-panel-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin: 0 0 0.35rem;
          line-height: 1.3;
        }
        .gcl-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .gcl-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.65rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .gcl-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.2rem;
        }
        .gcl-diagnosis p {
          margin: 0;
        }
        @media (max-width: 740px) {
          .gcl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .gcl-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .gcl-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.7rem;
          }
          .gcl-btn {
            min-height: 44px;
            padding: 0.45rem 0.78rem;
          }
          .gcl-range {
            height: 36px;
          }
        }
      `}</style>

      <div className="gcl-header">
        <div className="gcl-presets" role="group" aria-label="Cenários geoeconômicos de referência">
          {GEOECONOMIC_CHOKEPOINT_PRESETS.map((preset) => {
            const active = isPresetActive(currentParams, preset.params);
            return (
              <button
                key={preset.id}
                type="button"
                className="gcl-btn"
                data-active={active}
                aria-pressed={active}
                onClick={() => applyPreset(preset)}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
        <button type="button" className="gcl-btn gcl-btn--reset" onClick={handleReset}>
          Resetar
        </button>
      </div>

      <div className="gcl-controls-grid">
        <div className="gcl-control">
          <div className="gcl-control-top">
            <label className="gcl-label" htmlFor={`${uid}-litho`}>
              Restrição em litografia avançada (EUV/DUV)
            </label>
            <span className="gcl-pill">{formatPt(lithographyRestriction, 0)}%</span>
          </div>
          <input
            id={`${uid}-litho`}
            className="gcl-range"
            type="range"
            min={0}
            max={100}
            step={1}
            value={lithographyRestriction}
            onChange={(e) => setLithographyRestriction(Number(e.target.value))}
          />
          <div className="gcl-control-hint">
            Gargalo de máquinas e óptica (EUA, Países Baixos/ASML e Japão) para nós avançados.
          </div>
        </div>

        <div className="gcl-control">
          <div className="gcl-control-top">
            <label className="gcl-label" htmlFor={`${uid}-eda`}>
              Restrição em software EDA / design de chips
            </label>
            <span className="gcl-pill">{formatPt(edaRestriction, 0)}%</span>
          </div>
          <input
            id={`${uid}-eda`}
            className="gcl-range"
            type="range"
            min={0}
            max={100}
            step={1}
            value={edaRestriction}
            onChange={(e) => setEdaRestriction(Number(e.target.value))}
          />
          <div className="gcl-control-hint">
            Licenças de automação de projeto eletrônico (Synopsys, Cadence) e propriedade intelectual.
          </div>
        </div>

        <div className="gcl-control">
          <div className="gcl-control-top">
            <label className="gcl-label" htmlFor={`${uid}-rare`}>
              Contra-restrição em terras raras e grafite
            </label>
            <span className="gcl-pill">{formatPt(rareEarthRestriction, 0)}%</span>
          </div>
          <input
            id={`${uid}-rare`}
            className="gcl-range"
            type="range"
            min={0}
            max={100}
            step={1}
            value={rareEarthRestriction}
            onChange={(e) => setRareEarthRestriction(Number(e.target.value))}
          />
          <div className="gcl-control-hint">
            Controles chineses sobre refino de terras raras, gálio, germânio e grafite para baterias/defesa.
          </div>
        </div>

        <div className="gcl-control">
          <div className="gcl-control-top">
            <label className="gcl-label" htmlFor={`${uid}-sub`}>
              Subsídio doméstico chinês (Big Fund / P&amp;D)
            </label>
            <span className="gcl-pill">{formatPt(domesticSubsidy, 0)}%</span>
          </div>
          <input
            id={`${uid}-sub`}
            className="gcl-range"
            type="range"
            min={0}
            max={100}
            step={1}
            value={domesticSubsidy}
            onChange={(e) => setDomesticSubsidy(Number(e.target.value))}
          />
          <div className="gcl-control-hint">
            Apoio estatal em capital, compras públicas garantidas e P&amp;D para substituição de importações.
          </div>
        </div>
      </div>

      <div className="gcl-metrics" aria-live="polite">
        <div className="gcl-metric">
          <div className="gcl-metric-label">Vulnerabilidade China (CP → MP)</div>
          <div
            className="gcl-metric-value"
            data-tone={sim.china.shortTerm >= 70 ? 'warn' : sim.china.mediumTerm <= 35 ? 'ok' : undefined}
          >
            {formatPt(sim.china.shortTerm, 0)} → {formatPt(sim.china.mediumTerm, 0)}
          </div>
          <div className="gcl-metric-sub">
            Erosão em 5–10 anos: {formatSignedPt(sim.china.delta, 0)} pts
          </div>
        </div>

        <div className="gcl-metric">
          <div className="gcl-metric-label">Vulnerabilidade EUA (CP → MP)</div>
          <div
            className="gcl-metric-value"
            data-tone={sim.us.shortTerm >= 65 ? 'warn' : sim.us.mediumTerm <= 30 ? 'ok' : undefined}
          >
            {formatPt(sim.us.shortTerm, 0)} → {formatPt(sim.us.mediumTerm, 0)}
          </div>
          <div className="gcl-metric-sub">
            Aliados: {formatPt(sim.allies.shortTerm, 0)} → {formatPt(sim.allies.mediumTerm, 0)}
          </div>
        </div>

        <div className="gcl-metric">
          <div className="gcl-metric-label">Substituição doméstica (5–10a)</div>
          <div
            className="gcl-metric-value"
            data-tone={sim.domesticSubstitutionIndex >= 65 ? 'ok' : undefined}
          >
            {formatPt(sim.domesticSubstitutionIndex, 0)}%
          </div>
          <div className="gcl-metric-sub">
            Litog.: {formatPt(sim.lithographySubstitution, 0)}% · EDA: {formatPt(sim.edaSubstitution, 0)}%
          </div>
        </div>

        <div className="gcl-metric">
          <div className="gcl-metric-label">Sobrecusto na cadeia global</div>
          <div
            className="gcl-metric-value"
            data-tone={
              sim.globalCostPremiumPct >= 30
                ? 'warn'
                : sim.globalCostPremiumPct <= 12
                  ? 'ok'
                  : undefined
            }
          >
            +{formatPt(sim.globalCostPremiumPct, 1)}%
          </div>
          <div className="gcl-metric-sub">
            Duplicação fabril, licenças e friend-shoring
          </div>
        </div>
      </div>

      <div className="gcl-viz-grid">
        {/* Painel ①: Matriz de Vulnerabilidade Curto Prazo vs. Médio Prazo */}
        <div className="gcl-panel">
          <h4 className="gcl-panel-title">① Matriz de vulnerabilidade: curto vs. médio prazo</h4>
          <p className="gcl-panel-sub">
            Índice 0–100: barra cheia = curto prazo (1–3 anos) · hachurada = médio prazo (5–10 anos).
          </p>
          <svg
            className="gcl-svg"
            viewBox="0 0 388 238"
            role="img"
            aria-label={`Matriz de vulnerabilidade geoeconômica: China vai de ${formatPt(sim.china.shortTerm, 0)} no curto prazo para ${formatPt(sim.china.mediumTerm, 0)} no médio prazo; EUA vão de ${formatPt(sim.us.shortTerm, 0)} para ${formatPt(sim.us.mediumTerm, 0)}; Aliados e países terceiros vão de ${formatPt(sim.allies.shortTerm, 0)} para ${formatPt(sim.allies.mediumTerm, 0)}.`}
          >
            <defs>
              <pattern
                id={`${uid}-mt-hatch`}
                width="6"
                height="6"
                patternUnits="userSpaceOnUse"
                patternTransform="rotate(45)"
              >
                <line
                  x1="0"
                  y1="0"
                  x2="0"
                  y2="6"
                  stroke="var(--surface)"
                  strokeWidth="2"
                  strokeOpacity="0.65"
                />
              </pattern>
            </defs>

            {/* Zona de estresse crítico (>= 60) */}
            <rect
              x={stress60X}
              y={mTop}
              width={mRight - stress60X}
              height={mBottom - mTop}
              fill="var(--warn)"
              fillOpacity="0.07"
            />

            {/* Grade vertical 0..100 */}
            {[0, 20, 40, 60, 80, 100].map((tick) => {
              const tx = mapVulnX(tick);
              return (
                <g key={`vx-${tick}`}>
                  <line
                    x1={tx}
                    y1={mTop}
                    x2={tx}
                    y2={mBottom}
                    stroke={tick === 60 ? 'var(--warn)' : 'var(--line)'}
                    strokeWidth={tick === 60 ? '1.15' : '0.9'}
                    strokeDasharray={tick === 60 ? '3 3' : undefined}
                    strokeOpacity={tick === 60 ? '0.75' : '1'}
                  />
                  <text
                    x={tx}
                    y={mBottom + 14}
                    textAnchor="middle"
                    fontSize="9.2"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}
                  </text>
                </g>
              );
            })}

            <text
              x={stress60X + 4}
              y={mTop - 6}
              fontSize="8.6"
              fontWeight="700"
              fill="var(--warn)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Estresse crítico (≥ 60)
            </text>

            {/* Legenda integrada no topo esquerdo */}
            <g transform={`translate(${mLeft}, 10)`}>
              <rect x="0" y="0" width="11" height="9" rx="2" fill="var(--chart-2, #b85000)" />
              <text
                x="15"
                y="8"
                fontSize="8.8"
                fontWeight="600"
                fill="var(--ink)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                1–3a (CP)
              </text>
              <rect x="68" y="0" width="11" height="9" rx="2" fill="var(--chart-1, #006ba4)" />
              <rect x="68" y="0" width="11" height="9" rx="2" fill={`url(#${uid}-mt-hatch)`} />
              <text
                x="83"
                y="8"
                fontSize="8.8"
                fontWeight="600"
                fill="var(--ink)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                5–10a (MP)
              </text>
            </g>

            {/* Barras agrupadas por ator */}
            {sim.actors.map((actor, idx) => {
              const rowTop = mTop + 10 + idx * 50;
              const stW = Math.max(2, mapVulnX(actor.shortTerm) - mLeft);
              const mtW = Math.max(2, mapVulnX(actor.mediumTerm) - mLeft);
              return (
                <g key={actor.id}>
                  {/* Nome do ator */}
                  <text
                    x={mLeft - 8}
                    y={rowTop + 15}
                    textAnchor="end"
                    fontSize="10"
                    fontWeight="700"
                    fill="var(--ink)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {actor.shortLabel}
                  </text>
                  <text
                    x={mLeft - 8}
                    y={rowTop + 28}
                    textAnchor="end"
                    fontSize="8.4"
                    fontWeight="600"
                    fill={actor.delta < -10 ? 'var(--ok)' : 'var(--muted)'}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    Δ {formatSignedPt(actor.delta, 0)} pts
                  </text>

                  {/* Barra Curto Prazo (1–3a) */}
                  <rect
                    x={mLeft}
                    y={rowTop}
                    width={stW}
                    height="15"
                    rx="2.5"
                    fill="var(--chart-2, #b85000)"
                    fillOpacity="0.9"
                  />
                  <text
                    x={mLeft + stW + 5}
                    y={rowTop + 11}
                    textAnchor="start"
                    fontSize="9.2"
                    fontWeight="700"
                    fill="var(--chart-2, #b85000)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(actor.shortTerm, 0)}
                  </text>

                  {/* Barra Médio Prazo (5–10a) com hachura */}
                  <rect
                    x={mLeft}
                    y={rowTop + 18}
                    width={mtW}
                    height="15"
                    rx="2.5"
                    fill="var(--chart-1, #006ba4)"
                    fillOpacity="0.88"
                  />
                  <rect
                    x={mLeft}
                    y={rowTop + 18}
                    width={mtW}
                    height="15"
                    rx="2.5"
                    fill={`url(#${uid}-mt-hatch)`}
                  />
                  <text
                    x={mLeft + mtW + 5}
                    y={rowTop + 29}
                    textAnchor="start"
                    fontSize="9.2"
                    fontWeight="700"
                    fill="var(--chart-1, #006ba4)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(actor.mediumTerm, 0)}
                  </text>
                </g>
              );
            })}

            {/* Eixos */}
            <line
              x1={mLeft}
              y1={mTop}
              x2={mLeft}
              y2={mBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />
            <line
              x1={mLeft}
              y1={mBottom}
              x2={mRight}
              y2={mBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />

            <text
              x={(mLeft + mRight) / 2}
              y={224}
              textAnchor="middle"
              fontSize="9.1"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Índice analítico de vulnerabilidade (0 = baixa · 100 = ruptura aguda)
            </text>
          </svg>
        </div>

        {/* Painel ②: Paradoxo da Interdependência Armada (Restrição vs. Substituição) */}
        <div className="gcl-panel">
          <h4 className="gcl-panel-title">② Paradoxo do gargalo: choque imediato vs. substituição</h4>
          <p className="gcl-panel-sub">
            Efeito da restrição de litografia (0–100%) mantendo demais controles atuais fixos.
          </p>
          <svg
            className="gcl-svg"
            viewBox="0 0 388 238"
            role="img"
            aria-label={`Curvas de sensibilidade à restrição de litografia: com restrição atual em ${formatPt(lithographyRestriction, 0)} por cento, o gargalo imediato da China atinge ${formatPt(sim.china.shortTerm, 0)}, mas o índice de substituição doméstica em 5 a 10 anos sobe para ${formatPt(sim.domesticSubstitutionIndex, 0)} por cento e a vulnerabilidade chinesa recua para ${formatPt(sim.china.mediumTerm, 0)}.`}
          >
            {/* Grade horizontal 0..100 */}
            {[0, 25, 50, 75, 100].map((tick) => {
              const ty = mapPctY(tick);
              return (
                <g key={`py-${tick}`}>
                  <line
                    x1={pLeft}
                    y1={ty}
                    x2={pRight}
                    y2={ty}
                    stroke="var(--line)"
                    strokeWidth="0.9"
                  />
                  <text
                    x={pLeft - 6}
                    y={ty + 3.5}
                    textAnchor="end"
                    fontSize="9.2"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}
                  </text>
                </g>
              );
            })}

            {/* Eixos */}
            <line
              x1={pLeft}
              y1={pBottom}
              x2={pRight}
              y2={pBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />
            <line
              x1={pLeft}
              y1={pTop}
              x2={pLeft}
              y2={pBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.3"
            />

            {/* Ticks do eixo X */}
            {[0, 25, 50, 75, 100].map((tick) => (
              <text
                key={`px-${tick}`}
                x={mapLithoX(tick)}
                y={pBottom + 14}
                textAnchor="middle"
                fontSize="9.2"
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                {tick}%
              </text>
            ))}

            {/* Cursor vertical na restrição atual de litografia */}
            <line
              x1={curLithoX}
              y1={pTop}
              x2={curLithoX}
              y2={pBottom}
              stroke="var(--accent)"
              strokeWidth="1.25"
              strokeDasharray="3 2"
              strokeOpacity="0.7"
            />
            <text
              x={clamp(curLithoX, pLeft + 36, pRight - 36)}
              y={pTop - 8}
              textAnchor="middle"
              fontSize="8.8"
              fontWeight="700"
              fill="var(--accent)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Litog. atual: {formatPt(lithographyRestriction, 0)}%
            </text>

            {/* Curva 1: Gargalo China Curto Prazo (contínua + círculo) */}
            <path
              d={stSweepPath}
              fill="none"
              stroke="var(--chart-2, #b85000)"
              strokeWidth="2.5"
              strokeLinejoin="round"
            />
            <circle
              cx={curLithoX}
              cy={curChinaStY}
              r="4.2"
              fill="var(--surface)"
              stroke="var(--chart-2, #b85000)"
              strokeWidth="2.2"
            />

            {/* Curva 2: Substituição doméstica 5–10 anos (tracejada + losango) */}
            <path
              d={subSweepPath}
              fill="none"
              stroke="var(--chart-3, #007556)"
              strokeWidth="2.3"
              strokeDasharray="6 3"
              strokeLinejoin="round"
            />
            <polygon
              points={`${curLithoX},${curSubY - 4.5} ${curLithoX + 4.5},${curSubY} ${curLithoX},${curSubY + 4.5} ${curLithoX - 4.5},${curSubY}`}
              fill="var(--surface)"
              stroke="var(--chart-3, #007556)"
              strokeWidth="2"
            />

            {/* Curva 3: Vulnerabilidade China Médio Prazo 5–10a (pontilhada + quadrado) */}
            <path
              d={mtSweepPath}
              fill="none"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="2.1"
              strokeDasharray="2 3"
              strokeLinejoin="round"
            />
            <rect
              x={curLithoX - 3.6}
              y={curChinaMtY - 3.6}
              width="7.2"
              height="7.2"
              fill="var(--surface)"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="1.9"
            />

            {/* Rótulos diretos no fim das curvas (com afastamento anti-sobreposição) */}
            <text
              x={pRight + 4}
              y={clamp(endStY + 3, pTop + 10, pBottom - 26)}
              textAnchor="start"
              fontSize="8.3"
              fontWeight="700"
              fill="var(--chart-2, #b85000)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              CP
            </text>
            <text
              x={pRight + 4}
              y={clamp(
                Math.abs(endSubY - endStY) < 13 ? endStY + 15 : endSubY + 3,
                pTop + 20,
                pBottom - 14,
              )}
              textAnchor="start"
              fontSize="8.3"
              fontWeight="700"
              fill="var(--chart-3, #007556)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Subst.
            </text>
            <text
              x={pRight + 4}
              y={clamp(
                Math.abs(endMtY - endSubY) < 13 ? Math.max(endSubY, endMtY) + 14 : endMtY + 3,
                pTop + 32,
                pBottom - 2,
              )}
              textAnchor="start"
              fontSize="8.3"
              fontWeight="700"
              fill="var(--chart-1, #006ba4)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              MP
            </text>

            {/* Legenda compacta integrada no rodapé do gráfico */}
            <text
              x={13}
              y={(pTop + pBottom) / 2}
              textAnchor="middle"
              fontSize="9.4"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 13 ${(pTop + pBottom) / 2})`}
            >
              Índice (0–100)
            </text>
            <text
              x={(pLeft + pRight) / 2}
              y={214}
              textAnchor="middle"
              fontSize="8.9"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Restrição em litografia avançada EUV/DUV (%)
            </text>
            <text
              x={(pLeft + pRight) / 2}
              y={229}
              textAnchor="middle"
              fontSize="8.3"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Contínua: China CP (1–3a) · Tracejada: Substituição (5–10a) · Pontilhada: China MP (5–10a)
            </text>
          </svg>
        </div>
      </div>

      <div className="gcl-diagnosis" aria-live="polite">
        <div className="gcl-diagnosis-tag">Diagnóstico geoeconômico · {sim.regimeTag}</div>
        <p>{sim.diagnosis}</p>
      </div>
    </div>
  );
}

export const geoeconomicChokepointLabWidget: WidgetDefinition<GeoeconomicChokepointProps> = {
  id: 'geoeconomic-chokepoint-lab',
  bookSlug: 'china-moderna',
  kind: 'interactive_lab',
  title: 'Interdependência armada, gargalos em semicondutores e minerais críticos',
  propsSchema: geoeconomicChokepointPropsSchema,
  defaultProps: GEOECONOMIC_CHOKEPOINT_DEFAULT_PROPS,
  Component: GeoeconomicChokepointLabComponent,
};

export default geoeconomicChokepointLabWidget;
