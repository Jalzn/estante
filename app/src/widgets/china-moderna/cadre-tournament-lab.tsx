import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const cadreTournamentPropsSchema = z
  .object({
    gdpWeight: z.number().min(0).max(100).default(65),
    debtPenalty: z.number().min(0).max(100).default(15),
    greenWeight: z.number().min(0).max(100).default(20),
    fiscalAutonomy: z.number().min(0).max(100).default(70),
  })
  .strict();

export type CadreTournamentProps = z.infer<typeof cadreTournamentPropsSchema>;

export const CADRE_TOURNAMENT_DEFAULT_PROPS: CadreTournamentProps = {
  gdpWeight: 65,
  debtPenalty: 15,
  greenWeight: 20,
  fiscalAutonomy: 70,
};

export interface CadrePreset {
  id: 'jiang_hu' | 'xi_post_2017';
  label: string;
  shortLabel: string;
  params: CadreTournamentProps;
}

export const CADRE_TOURNAMENT_PRESETS: readonly CadrePreset[] = [
  {
    id: 'jiang_hu',
    label: 'Era Jiang–Hu (2000–2012)',
    shortLabel: 'Jiang–Hu (2000–12)',
    params: {
      gdpWeight: 78,
      debtPenalty: 8,
      greenWeight: 14,
      fiscalAutonomy: 82,
    },
  },
  {
    id: 'xi_post_2017',
    label: 'Era Xi Pós-2017',
    shortLabel: 'Xi Pós-2017',
    params: {
      gdpWeight: 42,
      debtPenalty: 72,
      greenWeight: 58,
      fiscalAutonomy: 38,
    },
  },
] as const;

export interface CadreSimulationResult {
  infraShare: number;
  socialShare: number;
  greenShare: number;
  gdpGrowthPct: number;
  debtDeltaPp: number;
  emissionIndex: number;
  experimentationIndex: number;
  regimeTag: string;
  diagnosis: string;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function formatPt(value: number, digits = 1): string {
  return value.toFixed(digits).replace('.', ',');
}

function formatSignedPt(value: number, digits = 1): string {
  const prefix = value > 0.04 ? '+' : value < -0.04 ? '−' : '';
  return `${prefix}${Math.abs(value).toFixed(digits).replace('.', ',')}`;
}

export function simulateCadreTournament(params: CadreTournamentProps): CadreSimulationResult {
  const g = clamp(params.gdpWeight, 0, 100) / 100;
  const d = clamp(params.debtPenalty, 0, 100) / 100;
  const e = clamp(params.greenWeight, 0, 100) / 100;
  const f = clamp(params.fiscalAutonomy, 0, 100) / 100;

  // Preferências efetivas do prefeito sob a matriz de avaliação (ganbu kaohe)
  const rawInfra =
    18 +
    74 * g * (0.62 + 0.52 * f) * (1 - 0.34 * d) +
    12 * (1 - d) * f;

  const rawSocial =
    13 +
    28 * (1 - 0.72 * g) +
    22 * d * (0.5 + 0.5 * (1 - 0.35 * g)) +
    11 * e * (0.6 + 0.4 * (1 - g));

  const rawGreen =
    6 +
    56 * e * (0.72 + 0.28 * (1 - 0.45 * g)) +
    9 * d * (0.25 + 0.75 * e);

  const totalRaw = rawInfra + rawSocial + rawGreen;
  const infraShare = (rawInfra / totalRaw) * 100;
  const socialShare = (rawSocial / totalRaw) * 100;
  const greenShare = Math.max(0, 100 - infraShare - socialShare);

  // Crescimento anual projetado do PIB local (% a.a.)
  // Combina impulso de capital físico (com rendimentos marginais decrescentes),
  // experimentação local adaptativa (Xu; Ang) e base de capital humano.
  const infraBoost = 6.2 * Math.pow(infraShare / 100, 0.76);
  const duplicatePenalty = Math.max(0, (infraShare - 56) / 100) * (1 - d) * 1.15;
  const experimentationIndex = clamp(
    100 * (0.18 + 0.82 * f * (1 - 0.42 * d * (1 - g))),
    8,
    100,
  );
  const experimentBoost = 2.05 * Math.pow(f, 0.75) * (0.52 + 0.48 * g) - duplicatePenalty;
  const humanAndGreenBase =
    2.15 + 2.25 * (socialShare / 100) + 1.05 * (greenShare / 100);
  const consolidationDrag = 1.05 * d * (0.35 + 0.65 * g) + 0.45 * (1 - f) * (1 - g);
  const gdpGrowthPct = clamp(
    humanAndGreenBase + infraBoost + experimentBoost - consolidationDrag,
    2.4,
    11.4,
  );

  // Variação anual da razão dívida local ampliada / PIB (p.p.)
  // Captura o uso de LGFVs e finanças da terra quando há forte pressão de PIB e baixa penalidade.
  const lgfvImpulse =
    (infraShare / 100) * (0.58 + 0.88 * f) * (1.24 - 0.88 * d) * 8.4;
  const fiscalRestraint = 2.35 * d + 0.65 * (1 - g) + 0.4 * (1 - f);
  const debtDeltaPp = clamp(lgfvImpulse - fiscalRestraint, -2.6, 9.6);

  // Índice de emissão relativa (100 = referência de transição industrial)
  const emissionIndex = clamp(
    72 + 0.86 * infraShare - 1.12 * greenShare - 15 * e + 10 * (1 - d) * g,
    32,
    148,
  );

  let regimeTag: string;
  let diagnosis: string;

  if (g >= 0.65 && d <= 0.25) {
    regimeTag = 'Corrida de PIB e alavancagem local';
    diagnosis =
      'Com peso elevado para o PIB e baixa penalidade de dívida, prefeitos concentram orçamento e veículos extraorçamentários (LGFVs) em infraestrutura visível no curto prazo (Li & Zhou). O crescimento local acelera, mas os gastos em saúde e educação ficam comprimidos, a dívida local/PIB sobe rapidamente e a pressão ambiental se intensifica.';
  } else if (d >= 0.6 && f <= 0.45) {
    regimeTag = 'Disciplina central e cautela burocrática';
    diagnosis =
      'Penalidade severa de dívida combinada a baixa autonomia fiscal contém o avanço dos LGFVs e reduz emissões quando acompanhada de metas ambientais. Em contrapartida, a iniciativa experimental dos governos locais encolhe (Ang; Xu), moderando o ritmo de crescimento do PIB local.';
  } else if (e >= 0.5 && g <= 0.55) {
    regimeTag = 'Transição verde e qualidade do crescimento';
    diagnosis =
      'O peso expressivo de metas ambientais desloca recursos da construção intensiva em carbono para fiscalização, energia limpa e serviços públicos. O PIB cresce de forma mais moderada, mas com menor intensidade de emissões e perfil fiscal mais equilibrado.';
  } else if (f >= 0.65 && d >= 0.4 && g >= 0.4) {
    regimeTag = 'Improvisação dirigida sob restrição fiscal';
    diagnosis =
      'A combinação de autonomia local preservada com disciplina de endividamento cria espaço para experimentação adaptativa (Ang) sem detonar uma espiral de dívida oculta. Ainda assim, prefeitos continuam sujeitos a trade-offs entre obras rápidas e investimentos sociais de retorno mais lento.';
  } else {
    regimeTag = 'Equilíbrio híbrido de metas concorrentes';
    diagnosis =
      'Quando Pequim atribui pesos intermediários a crescimento, dívida e metas ambientais, os governos locais dividem esforço entre infraestrutura, serviços sociais e regulação. O resultado depende de quanta autonomia fiscal resta para adaptar diretrizes centrais às condições de cada município.';
  }

  return {
    infraShare,
    socialShare,
    greenShare,
    gdpGrowthPct,
    debtDeltaPp,
    emissionIndex,
    experimentationIndex,
    regimeTag,
    diagnosis,
  };
}

function isPresetActive(current: CadreTournamentProps, preset: CadreTournamentProps): boolean {
  return (
    Math.abs(current.gdpWeight - preset.gdpWeight) < 0.5 &&
    Math.abs(current.debtPenalty - preset.debtPenalty) < 0.5 &&
    Math.abs(current.greenWeight - preset.greenWeight) < 0.5 &&
    Math.abs(current.fiscalAutonomy - preset.fiscalAutonomy) < 0.5
  );
}

function CadreTournamentLabComponent(props: CadreTournamentProps) {
  const uid = useId();
  const [gdpWeight, setGdpWeight] = useState<number>(props.gdpWeight);
  const [debtPenalty, setDebtPenalty] = useState<number>(props.debtPenalty);
  const [greenWeight, setGreenWeight] = useState<number>(props.greenWeight);
  const [fiscalAutonomy, setFiscalAutonomy] = useState<number>(props.fiscalAutonomy);

  useEffect(() => {
    setGdpWeight(props.gdpWeight);
  }, [props.gdpWeight]);

  useEffect(() => {
    setDebtPenalty(props.debtPenalty);
  }, [props.debtPenalty]);

  useEffect(() => {
    setGreenWeight(props.greenWeight);
  }, [props.greenWeight]);

  useEffect(() => {
    setFiscalAutonomy(props.fiscalAutonomy);
  }, [props.fiscalAutonomy]);

  const currentParams = useMemo<CadreTournamentProps>(
    () => ({ gdpWeight, debtPenalty, greenWeight, fiscalAutonomy }),
    [gdpWeight, debtPenalty, greenWeight, fiscalAutonomy],
  );

  const sim = useMemo(() => simulateCadreTournament(currentParams), [currentParams]);

  const presetRefs = useMemo(
    () =>
      CADRE_TOURNAMENT_PRESETS.map((preset) => ({
        ...preset,
        result: simulateCadreTournament(preset.params),
      })),
    [],
  );

  const applyPreset = (preset: CadrePreset) => {
    setGdpWeight(preset.params.gdpWeight);
    setDebtPenalty(preset.params.debtPenalty);
    setGreenWeight(preset.params.greenWeight);
    setFiscalAutonomy(preset.params.fiscalAutonomy);
  };

  const handleReset = () => {
    setGdpWeight(props.gdpWeight);
    setDebtPenalty(props.debtPenalty);
    setGreenWeight(props.greenWeight);
    setFiscalAutonomy(props.fiscalAutonomy);
  };

  // Coordenadas do plano de trade-off (SVG Painel B)
  // X: Crescimento PIB local (2% a 11%) | Y: Variação Dívida/PIB (-3 a +10 p.p.)
  const plotLeft = 56;
  const plotRight = 342;
  const plotTop = 34;
  const plotBottom = 198;
  const plotW = plotRight - plotLeft;
  const plotH = plotBottom - plotTop;

  const mapX = (gdp: number) => plotLeft + ((clamp(gdp, 2, 11) - 2) / 9) * plotW;
  const mapY = (debtPp: number) => plotBottom - ((clamp(debtPp, -3, 10) + 3) / 13) * plotH;

  const curX = mapX(sim.gdpGrowthPct);
  const curY = mapY(sim.debtDeltaPp);
  const zeroDebtY = mapY(0);

  // Coordenadas da barra composta (SVG Painel A)
  const barX = 16;
  const barY = 46;
  const barW = 312;
  const barH = 34;
  const infraW = (sim.infraShare / 100) * barW;
  const socialW = (sim.socialShare / 100) * barW;
  const greenW = Math.max(0, barW - infraW - socialW);

  const jiangRef = presetRefs[0].result;
  const xiRef = presetRefs[1].result;

  return (
    <div
      className="ctl-root"
      role="region"
      aria-label="Laboratório interativo do torneio de promoção de quadros e incentivos locais"
    >
      <style>{`
        .ctl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .ctl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .ctl-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
        }
        .ctl-btn {
          min-height: 38px;
          padding: 0.35rem 0.75rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 0.82rem;
          font-weight: 600;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .ctl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .ctl-btn[data-active="true"] {
          background: var(--accent);
          border-color: var(--accent);
          color: var(--accent-ink, var(--paper));
        }
        .ctl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .ctl-btn--reset:hover {
          color: var(--ink);
        }
        .ctl-btn:focus-visible,
        .ctl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .ctl-controls-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.8rem 1.4rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
        }
        .ctl-control {
          min-width: 0;
        }
        .ctl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.5rem;
          margin-bottom: 0.2rem;
        }
        .ctl-label {
          font-size: 0.82rem;
          font-weight: 600;
          color: var(--ink);
        }
        .ctl-control-hint {
          font-size: 0.71rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.3;
        }
        .ctl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.08rem 0.46rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .ctl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .ctl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.5rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .ctl-metric {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.55rem 0.65rem;
          min-width: 0;
        }
        .ctl-metric-label {
          font-size: 0.7rem;
          font-weight: 600;
          color: var(--muted);
          line-height: 1.25;
        }
        .ctl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.05rem;
          font-weight: 700;
          color: var(--ink);
          margin-top: 0.18rem;
          line-height: 1.2;
        }
        .ctl-metric-value[data-tone="warn"] {
          color: var(--warn);
        }
        .ctl-metric-value[data-tone="ok"] {
          color: var(--ok);
        }
        .ctl-metric-sub {
          font-size: 0.69rem;
          color: var(--muted);
          margin-top: 0.15rem;
          line-height: 1.25;
        }
        .ctl-viz-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.85rem;
          padding: 0.85rem 0 0.75rem;
        }
        .ctl-panel {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.65rem 0.7rem 0.55rem;
          min-width: 0;
        }
        .ctl-panel-title {
          font-size: 0.78rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.2rem;
          line-height: 1.3;
        }
        .ctl-panel-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin: 0 0 0.4rem;
          line-height: 1.3;
        }
        .ctl-panel-strong {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-weight: 700;
          color: var(--ink);
        }
        .ctl-svg {
          width: 100%;
          height: auto;
          display: block;
          overflow: visible;
        }
        .ctl-diagnosis {
          border-left: 3px solid var(--accent);
          background: var(--accent-soft);
          border-radius: 0 8px 8px 0;
          padding: 0.65rem 0.85rem;
          font-size: 0.83rem;
          line-height: 1.5;
          color: var(--ink);
        }
        .ctl-diagnosis-tag {
          display: inline-block;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          color: var(--accent);
          margin-bottom: 0.2rem;
        }
        .ctl-diagnosis p {
          margin: 0;
        }
        @media (max-width: 720px) {
          .ctl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .ctl-viz-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 640px) {
          .ctl-controls-grid {
            grid-template-columns: 1fr;
            gap: 0.7rem;
          }
          .ctl-btn {
            min-height: 44px;
            padding: 0.45rem 0.8rem;
          }
          .ctl-range {
            height: 36px;
          }
        }
      `}</style>

      <div className="ctl-header">
        <div className="ctl-presets" role="group" aria-label="Perfis históricos da matriz de avaliação">
          {CADRE_TOURNAMENT_PRESETS.map((preset) => {
            const active = isPresetActive(currentParams, preset.params);
            return (
              <button
                key={preset.id}
                type="button"
                className="ctl-btn"
                data-active={active}
                aria-pressed={active}
                onClick={() => applyPreset(preset)}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
        <button type="button" className="ctl-btn ctl-btn--reset" onClick={handleReset}>
          Resetar
        </button>
      </div>

      <div className="ctl-controls-grid">
        <div className="ctl-control">
          <div className="ctl-control-top">
            <label className="ctl-label" htmlFor={`${uid}-gdp`}>
              Peso do crescimento do PIB
            </label>
            <span className="ctl-pill">{formatPt(gdpWeight, 0)}%</span>
          </div>
          <input
            id={`${uid}-gdp`}
            className="ctl-range"
            type="range"
            min={0}
            max={100}
            step={1}
            value={gdpWeight}
            onChange={(e) => setGdpWeight(Number(e.target.value))}
          />
          <div className="ctl-control-hint">
            Quanto o desempenho econômico local pesa na promoção de carreira.
          </div>
        </div>

        <div className="ctl-control">
          <div className="ctl-control-top">
            <label className="ctl-label" htmlFor={`${uid}-debt`}>
              Penalidade de endividamento local
            </label>
            <span className="ctl-pill">{formatPt(debtPenalty, 0)}%</span>
          </div>
          <input
            id={`${uid}-debt`}
            className="ctl-range"
            type="range"
            min={0}
            max={100}
            step={1}
            value={debtPenalty}
            onChange={(e) => setDebtPenalty(Number(e.target.value))}
          />
          <div className="ctl-control-hint">
            Rigor de tetos fiscais e responsabilização por dívida oculta (LGFVs).
          </div>
        </div>

        <div className="ctl-control">
          <div className="ctl-control-top">
            <label className="ctl-label" htmlFor={`${uid}-green`}>
              Peso de metas ambientais
            </label>
            <span className="ctl-pill">{formatPt(greenWeight, 0)}%</span>
          </div>
          <input
            id={`${uid}-green`}
            className="ctl-range"
            type="range"
            min={0}
            max={100}
            step={1}
            value={greenWeight}
            onChange={(e) => setGreenWeight(Number(e.target.value))}
          />
          <div className="ctl-control-hint">
            Força de metas vinculantes de qualidade do ar, água e descarbonização.
          </div>
        </div>

        <div className="ctl-control">
          <div className="ctl-control-top">
            <label className="ctl-label" htmlFor={`${uid}-fiscal`}>
              Autonomia fiscal local
            </label>
            <span className="ctl-pill">{formatPt(fiscalAutonomy, 0)}%</span>
          </div>
          <input
            id={`${uid}-fiscal`}
            className="ctl-range"
            type="range"
            min={0}
            max={100}
            step={1}
            value={fiscalAutonomy}
            onChange={(e) => setFiscalAutonomy(Number(e.target.value))}
          />
          <div className="ctl-control-hint">
            Margem local para estruturar projetos, pilotos e financiamento próprio.
          </div>
        </div>
      </div>

      <div className="ctl-metrics" aria-live="polite">
        <div className="ctl-metric">
          <div className="ctl-metric-label">PIB local projetado</div>
          <div className="ctl-metric-value">+{formatPt(sim.gdpGrowthPct, 1)}%</div>
          <div className="ctl-metric-sub">Crescimento anual real</div>
        </div>

        <div className="ctl-metric">
          <div className="ctl-metric-label">Dívida local / PIB</div>
          <div
            className="ctl-metric-value"
            data-tone={sim.debtDeltaPp >= 4.0 ? 'warn' : sim.debtDeltaPp <= 1.2 ? 'ok' : undefined}
          >
            {formatSignedPt(sim.debtDeltaPp, 1)} p.p.
          </div>
          <div className="ctl-metric-sub">Variação anual ampliada</div>
        </div>

        <div className="ctl-metric">
          <div className="ctl-metric-label">Emissão relativa</div>
          <div
            className="ctl-metric-value"
            data-tone={sim.emissionIndex >= 105 ? 'warn' : sim.emissionIndex <= 75 ? 'ok' : undefined}
          >
            {formatPt(sim.emissionIndex, 0)}
          </div>
          <div className="ctl-metric-sub">Índice (100 = referência)</div>
        </div>

        <div className="ctl-metric">
          <div className="ctl-metric-label">Iniciativa experimental</div>
          <div className="ctl-metric-value">{formatPt(sim.experimentationIndex, 0)}/100</div>
          <div className="ctl-metric-sub">Capacidade de pilotos locais</div>
        </div>
      </div>

      <div className="ctl-viz-grid">
        {/* Painel A: Alocação Ótima do Prefeito */}
        <div className="ctl-panel">
          <h4 className="ctl-panel-title">① Alocação simulada do governo local</h4>
          <p className="ctl-panel-sub">
            Como o prefeito distribui orçamento e esforço político (soma = 100%).
          </p>
          <svg
            className="ctl-svg"
            viewBox="0 0 344 218"
            role="img"
            aria-label={`Alocação local: infraestrutura pesada ${formatPt(sim.infraShare, 1)} por cento, serviços sociais ${formatPt(sim.socialShare, 1)} por cento e fiscalização ambiental ${formatPt(sim.greenShare, 1)} por cento.`}
          >
            <defs>
              <pattern
                id={`${uid}-pat-infra`}
                width="7"
                height="7"
                patternUnits="userSpaceOnUse"
                patternTransform="rotate(45)"
              >
                <rect width="7" height="7" fill="var(--chart-2, #b85000)" />
                <line
                  x1="0"
                  y1="0"
                  x2="0"
                  y2="7"
                  stroke="var(--paper)"
                  strokeOpacity="0.28"
                  strokeWidth="2.2"
                />
              </pattern>
              <pattern
                id={`${uid}-pat-green`}
                width="6"
                height="6"
                patternUnits="userSpaceOnUse"
              >
                <rect width="6" height="6" fill="var(--chart-3, #007556)" />
                <circle cx="3" cy="3" r="1.1" fill="var(--paper)" fillOpacity="0.34" />
              </pattern>
            </defs>

            {/* Barra composta principal */}
            <text
              x={barX}
              y={24}
              fontSize="11"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Composição do esforço municipal
            </text>
            <text
              x={barX + barW}
              y={24}
              textAnchor="end"
              fontSize="10.5"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Total: 100%
            </text>

            <rect
              x={barX}
              y={barY}
              width={barW}
              height={barH}
              rx="6"
              fill="var(--paper)"
              stroke="var(--border-strong)"
              strokeWidth="1"
            />
            <clipPath id={`${uid}-bar-clip`}>
              <rect x={barX} y={barY} width={barW} height={barH} rx="5" />
            </clipPath>
            <g clipPath={`url(#${uid}-bar-clip)`}>
              <rect
                x={barX}
                y={barY}
                width={infraW}
                height={barH}
                fill={`url(#${uid}-pat-infra)`}
              />
              <rect
                x={barX + infraW}
                y={barY}
                width={socialW}
                height={barH}
                fill="var(--chart-1, #006ba4)"
              />
              <rect
                x={barX + infraW + socialW}
                y={barY}
                width={greenW}
                height={barH}
                fill={`url(#${uid}-pat-green)`}
              />
            </g>

            {/* Detalhamento direto com barras individuais e referência histórica */}
            {[
              {
                key: 'infra',
                label: 'Infraestrutura pesada',
                value: sim.infraShare,
                jiang: jiangRef.infraShare,
                xi: xiRef.infraShare,
                fill: `url(#${uid}-pat-infra)`,
                solid: 'var(--chart-2, #b85000)',
                y: 110,
              },
              {
                key: 'social',
                label: 'Saúde, educação e social',
                value: sim.socialShare,
                jiang: jiangRef.socialShare,
                xi: xiRef.socialShare,
                fill: 'var(--chart-1, #006ba4)',
                solid: 'var(--chart-1, #006ba4)',
                y: 148,
              },
              {
                key: 'green',
                label: 'Fiscalização ambiental',
                value: sim.greenShare,
                jiang: jiangRef.greenShare,
                xi: xiRef.greenShare,
                fill: `url(#${uid}-pat-green)`,
                solid: 'var(--chart-3, #007556)',
                y: 186,
              },
            ].map((row) => {
              const rowW = 246;
              const fillW = (row.value / 100) * rowW;
              const jiangX = barX + (row.jiang / 100) * rowW;
              const xiX = barX + (row.xi / 100) * rowW;
              return (
                <g key={row.key}>
                  <rect x={barX} y={row.y - 12} width="10" height="10" rx="2" fill={row.fill} />
                  <text
                    x={barX + 16}
                    y={row.y - 3}
                    fontSize="11.2"
                    fontWeight="600"
                    fill="var(--ink)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {row.label}
                  </text>
                  <text
                    x={barX + barW}
                    y={row.y - 3}
                    textAnchor="end"
                    fontSize="11.5"
                    fontWeight="700"
                    fill={row.solid}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(row.value, 1)}%
                  </text>
                  <rect
                    x={barX}
                    y={row.y + 4}
                    width={rowW}
                    height="10"
                    rx="5"
                    fill="var(--paper)"
                    stroke="var(--line)"
                    strokeWidth="1"
                  />
                  <rect x={barX} y={row.y + 4} width={fillW} height="10" rx="5" fill={row.fill} />
                  {/* Marcadores sutis de Jiang-Hu (círculo) e Xi (losango) */}
                  <line
                    x1={jiangX}
                    y1={row.y + 2}
                    x2={jiangX}
                    y2={row.y + 16}
                    stroke="var(--ink)"
                    strokeOpacity="0.5"
                    strokeWidth="1.2"
                    strokeDasharray="2 1.5"
                  />
                  <line
                    x1={xiX}
                    y1={row.y + 2}
                    x2={xiX}
                    y2={row.y + 16}
                    stroke="var(--accent)"
                    strokeWidth="1.4"
                  />
                </g>
              );
            })}

            <text
              x={barX}
              y={214}
              fontSize="9.8"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Traços nas barras: tracejado = Jiang–Hu · contínuo = Xi Pós-2017
            </text>
          </svg>
        </div>

        {/* Painel B: Fronteira de Trade-offs (PIB vs. Dívida Local) */}
        <div className="ctl-panel">
          <h4 className="ctl-panel-title">② Fronteira PIB local × Pressão de dívida</h4>
          <p className="ctl-panel-sub">
            Atual:{' '}
            <strong className="ctl-panel-strong">
              +{formatPt(sim.gdpGrowthPct, 1)}% PIB · {formatSignedPt(sim.debtDeltaPp, 1)} p.p. dívida
            </strong>{' '}
            (halo = emissões).
          </p>
          <svg
            className="ctl-svg"
            viewBox="0 0 364 232"
            role="img"
            aria-label={`Gráfico de dispersão mostrando crescimento projetado de ${formatPt(sim.gdpGrowthPct, 1)} por cento e variação da dívida local de ${formatSignedPt(sim.debtDeltaPp, 1)} pontos percentuais, com índice de emissões em ${formatPt(sim.emissionIndex, 0)}.`}
          >
            {/* Grade e eixos */}
            {[3, 5, 7, 9, 11].map((tick) => {
              const tx = mapX(tick);
              return (
                <g key={`gx-${tick}`}>
                  <line
                    x1={tx}
                    y1={plotTop}
                    x2={tx}
                    y2={plotBottom}
                    stroke="var(--line)"
                    strokeWidth="1"
                  />
                  <text
                    x={tx}
                    y={plotBottom + 15}
                    textAnchor="middle"
                    fontSize="10"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}%
                  </text>
                </g>
              );
            })}

            {[-2, 0, 2, 4, 6, 8, 10].map((tick) => {
              const ty = mapY(tick);
              return (
                <g key={`gy-${tick}`}>
                  <line
                    x1={plotLeft}
                    y1={ty}
                    x2={plotRight}
                    y2={ty}
                    stroke={tick === 0 ? 'var(--border-strong)' : 'var(--line)'}
                    strokeWidth={tick === 0 ? '1.3' : '1'}
                    strokeDasharray={tick === 0 ? '4 3' : undefined}
                  />
                  <text
                    x={plotLeft - 7}
                    y={ty + 3.5}
                    textAnchor="end"
                    fontSize="10"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick > 0 ? `+${tick}` : tick}
                  </text>
                </g>
              );
            })}

            {/* Zona de alerta de alavancagem */}
            <rect
              x={plotLeft}
              y={plotTop}
              width={plotW}
              height={Math.max(0, mapY(4) - plotTop)}
              fill="var(--warn)"
              fillOpacity="0.07"
            />
            <text
              x={plotLeft + 6}
              y={plotTop + 13}
              fontSize="9.6"
              fontWeight="600"
              fill="var(--warn)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Zona de alta alavancagem (LGFVs)
            </text>

            {/* Eixos principais */}
            <line
              x1={plotLeft}
              y1={plotBottom}
              x2={plotRight}
              y2={plotBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.4"
            />
            <line
              x1={plotLeft}
              y1={plotTop}
              x2={plotLeft}
              y2={plotBottom}
              stroke="var(--border-strong)"
              strokeWidth="1.4"
            />

            {/* Linha de referência zero */}
            <text
              x={plotRight - 4}
              y={zeroDebtY + 12}
              textAnchor="end"
              fontSize="9.2"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Dívida/PIB estável
            </text>

            {/* Referência: Era Jiang-Hu (quadrado) */}
            {(() => {
              const rx = mapX(jiangRef.gdpGrowthPct);
              const ry = mapY(jiangRef.debtDeltaPp);
              return (
                <g>
                  <rect
                    x={rx - 5}
                    y={ry - 5}
                    width="10"
                    height="10"
                    fill="var(--surface)"
                    stroke="var(--chart-2, #b85000)"
                    strokeWidth="2"
                  />
                  <text
                    x={Math.min(plotRight - 4, rx + 9)}
                    y={ry + 3.5}
                    textAnchor="start"
                    fontSize="9.8"
                    fontWeight="600"
                    fill="var(--chart-2, #b85000)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    Jiang–Hu
                  </text>
                </g>
              );
            })()}

            {/* Referência: Era Xi Pós-2017 (losango) */}
            {(() => {
              const rx = mapX(xiRef.gdpGrowthPct);
              const ry = mapY(xiRef.debtDeltaPp);
              return (
                <g>
                  <polygon
                    points={`${rx},${ry - 6.5} ${rx + 6.5},${ry} ${rx},${ry + 6.5} ${rx - 6.5},${ry}`}
                    fill="var(--surface)"
                    stroke="var(--chart-3, #007556)"
                    strokeWidth="2"
                  />
                  <text
                    x={Math.max(plotLeft + 4, rx - 10)}
                    y={ry + 3.5}
                    textAnchor="end"
                    fontSize="9.8"
                    fontWeight="600"
                    fill="var(--chart-3, #007556)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    Xi Pós-2017
                  </text>
                </g>
              );
            })()}

            {/* Linhas guias até o ponto simulado */}
            <line
              x1={curX}
              y1={curY}
              x2={curX}
              y2={plotBottom}
              stroke="var(--accent)"
              strokeWidth="1.2"
              strokeDasharray="3 3"
            />
            <line
              x1={plotLeft}
              y1={curY}
              x2={curX}
              y2={curY}
              stroke="var(--accent)"
              strokeWidth="1.2"
              strokeDasharray="3 3"
            />

            {/* Halo proporcional ao índice de emissões */}
            <circle
              cx={curX}
              cy={curY}
              r={clamp(8 + (sim.emissionIndex - 40) * 0.14, 9, 23)}
              fill="var(--accent)"
              fillOpacity="0.18"
              stroke="var(--accent)"
              strokeOpacity="0.5"
              strokeWidth="1"
            />
            {/* Ponto atual */}
            <circle
              cx={curX}
              cy={curY}
              r="6"
              fill="var(--accent)"
              stroke="var(--paper)"
              strokeWidth="2"
            />
            {(() => {
              const pillW = 44;
              const pillH = 16;
              const minX = plotLeft + 4;
              const maxX = plotRight - 4 - pillW;
              const minY = plotTop + 18;
              const maxY = plotBottom - 4 - pillH;
              const preferLeft = curX > plotLeft + plotW * 0.55;
              const preferBelow = curY < plotTop + 36;

              const leftX = clamp(curX - 10 - pillW, minX, maxX);
              const rightX = clamp(curX + 10, minX, maxX);
              const aboveY = clamp(curY - 9 - pillH, minY, maxY);
              const belowY = clamp(curY + 10, minY, maxY);

              const jx = mapX(jiangRef.gdpGrowthPct);
              const jy = mapY(jiangRef.debtDeltaPp);
              const xx = mapX(xiRef.gdpGrowthPct);
              const xy = mapY(xiRef.debtDeltaPp);

              const obstacles: ReadonlyArray<readonly [number, number, number, number]> = [
                [jx + 6, jy - 8, jx + 62, jy + 8], // Rótulo Jiang–Hu
                [xx - 68, xy - 8, xx - 6, xy + 8], // Rótulo Xi Pós-2017
                [plotRight - 92, zeroDebtY + 1, plotRight - 2, zeroDebtY + 16], // Dívida/PIB estável
              ];

              const overlaps = (bx: number, by: number) =>
                obstacles.some(
                  ([ox1, oy1, ox2, oy2]) =>
                    bx < ox2 && bx + pillW > ox1 && by < oy2 && by + pillH > oy1,
                );

              const candidates: ReadonlyArray<readonly [number, number]> = preferLeft
                ? preferBelow
                  ? [
                      [leftX, belowY],
                      [leftX, aboveY],
                      [rightX, belowY],
                      [rightX, aboveY],
                    ]
                  : [
                      [leftX, aboveY],
                      [leftX, belowY],
                      [rightX, aboveY],
                      [rightX, belowY],
                    ]
                : preferBelow
                  ? [
                      [rightX, belowY],
                      [rightX, aboveY],
                      [leftX, belowY],
                      [leftX, aboveY],
                    ]
                  : [
                      [rightX, aboveY],
                      [rightX, belowY],
                      [leftX, aboveY],
                      [leftX, belowY],
                    ];

              const [pillX, pillY] =
                candidates.find(([cx, cy]) => !overlaps(cx, cy)) ?? candidates[0];

              return (
                <g>
                  <rect
                    x={pillX}
                    y={pillY}
                    width={pillW}
                    height={pillH}
                    rx="4"
                    fill="var(--paper)"
                    fillOpacity="0.94"
                    stroke="var(--accent)"
                    strokeWidth="1"
                  />
                  <text
                    x={pillX + pillW / 2}
                    y={pillY + 11.5}
                    textAnchor="middle"
                    fontSize="9.6"
                    fontWeight="700"
                    fill="var(--ink)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    Atual
                  </text>
                </g>
              );
            })()}

            {/* Rótulos dos eixos */}
            <text
              x={(plotLeft + plotRight) / 2}
              y={226}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Crescimento anual projetado do PIB local (% a.a.)
            </text>
            <text
              x={16}
              y={(plotTop + plotBottom) / 2}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 16 ${(plotTop + plotBottom) / 2})`}
            >
              Δ Dívida local / PIB (p.p.)
            </text>
          </svg>
        </div>
      </div>

      <div className="ctl-diagnosis" aria-live="polite">
        <div className="ctl-diagnosis-tag">Diagnóstico institucional · {sim.regimeTag}</div>
        <p>{sim.diagnosis}</p>
      </div>
    </div>
  );
}

export const cadreTournamentLabWidget: WidgetDefinition<CadreTournamentProps> = {
  id: 'cadre-tournament-lab',
  bookSlug: 'china-moderna',
  kind: 'interactive_lab',
  title: 'Torneio de promoção de quadros (ganbu kaohe) e incentivos locais',
  propsSchema: cadreTournamentPropsSchema,
  defaultProps: CADRE_TOURNAMENT_DEFAULT_PROPS,
  Component: CadreTournamentLabComponent,
};

export default cadreTournamentLabWidget;
