import { useEffect, useId, useMemo, useState } from 'react';
import type { KeyboardEvent } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const openEconomyTrilemmaPropsSchema = z
  .object({
    regime: z
      .enum(['flutuante', 'cambio_fixo', 'controle_capitais'])
      .default('flutuante'),
    fedShock: z.number().min(-2).max(4).default(2.0),
  })
  .strict();

export type OpenEconomyTrilemmaProps = z.infer<typeof openEconomyTrilemmaPropsSchema>;

export const OPEN_ECONOMY_TRILEMMA_DEFAULT_PROPS: OpenEconomyTrilemmaProps = {
  regime: 'flutuante',
  fedShock: 2.0,
};

type RegimeKey = OpenEconomyTrilemmaProps['regime'];

interface RegimeInfo {
  id: RegimeKey;
  label: string;
  shortLabel: string;
  activeVertices: [VertexId, VertexId];
  sacrificedVertex: VertexId;
  sacrificedLabel: string;
  keepsSummary: string;
  examples: string;
  uipNote: string;
}

type VertexId = 'autonomia' | 'cambio' | 'mobilidade';

const REGIMES: Record<RegimeKey, RegimeInfo> = {
  flutuante: {
    id: 'flutuante',
    label: 'Câmbio flutuante',
    shortLabel: 'Câmbio flutuante',
    activeVertices: ['autonomia', 'mobilidade'],
    sacrificedVertex: 'cambio',
    sacrificedLabel: 'Câmbio fixo',
    keepsSummary: 'Autonomia monetária + Livre mobilidade de capitais',
    examples: 'Brasil, EUA, Zona do Euro (como bloco), Reino Unido, Chile',
    uipNote:
      'A taxa de câmbio absorve o diferencial de juros via UIP, preservando a taxa doméstica i e as reservas internacionais.',
  },
  cambio_fixo: {
    id: 'cambio_fixo',
    label: 'Câmbio fixo (paridade)',
    shortLabel: 'Câmbio fixo',
    activeVertices: ['cambio', 'mobilidade'],
    sacrificedVertex: 'autonomia',
    sacrificedLabel: 'Autonomia monetária',
    keepsSummary: 'Câmbio fixo + Livre mobilidade de capitais',
    examples: 'Hong Kong (currency board), Dinamarca (ERM II), Argentina (1991–2001)',
    uipNote:
      'Sob livre mobilidade, a arbitragem impõe i = i*: o banco central abdica da política monetária própria e usa reservas para sustentar a paridade.',
  },
  controle_capitais: {
    id: 'controle_capitais',
    label: 'Controle de capitais',
    shortLabel: 'Controle de capitais',
    activeVertices: ['autonomia', 'cambio'],
    sacrificedVertex: 'mobilidade',
    sacrificedLabel: 'Livre mobilidade',
    keepsSummary: 'Autonomia monetária + Câmbio fixo (ou administrado)',
    examples: 'Sistema de Bretton Woods (1944–1971), China contemporânea',
    uipNote:
      'Restrições à conta financeira criam uma cunha na UIP, permitindo isolar i de i* sob câmbio estável, embora persistam vazamentos moderados em reservas.',
  },
};

const REGIME_ORDER: RegimeKey[] = ['flutuante', 'cambio_fixo', 'controle_capitais'];

const BASE_RATE = 4.0;

function formatPt(value: number, digits = 1): string {
  if (!Number.isFinite(value)) return '—';
  const safe = Math.abs(value) < 1e-9 ? 0 : value;
  const formatted = Math.abs(safe).toFixed(digits).replace('.', ',');
  return safe < 0 ? `−${formatted}` : formatted;
}

function formatSignedPt(value: number, digits = 1): string {
  if (!Number.isFinite(value)) return '—';
  const safe = Math.abs(value) < 1e-9 ? 0 : value;
  const formatted = Math.abs(safe).toFixed(digits).replace('.', ',');
  if (safe > 0) return `+${formatted}`;
  if (safe < 0) return `−${formatted}`;
  return formatted;
}

interface MacroResponse {
  iStar: number;
  iDom: number;
  spread: number;
  deltaE: number; // % variação cambial (cotação direta: + = depreciação)
  deltaR: number; // % do PIB em fluxo de reservas internacionais
  deltaY: number; // % impacto no produto no curto prazo
  narrative: string;
}

function computeTrilemmaResponse(regime: RegimeKey, fedShock: number): MacroResponse {
  const iStar = BASE_RATE + fedShock;

  if (regime === 'flutuante') {
    const iDom = BASE_RATE;
    const spread = iDom - iStar;
    const deltaE = 4.0 * fedShock;
    const deltaR = 0.0;
    const deltaY = 0.45 * fedShock;

    let narrative: string;
    if (Math.abs(fedShock) < 0.05) {
      narrative =
        'Sem choque externo (Δi* = 0), câmbio, juros domésticos, reservas e produto permanecem em equilíbrio inicial.';
    } else if (fedShock > 0) {
      narrative = `O aperto do Fed eleva i* para ${formatPt(iStar, 2)}%. Mantendo i estável em ${formatPt(iDom, 2)}%, a saída de capitais deprecia o câmbio em ${formatSignedPt(deltaE, 1)}%, estimulando exportações líquidas (+${formatPt(deltaY, 2)}% no produto no modelo Mundell–Fleming básico, sem descasamento cambial).`;
    } else {
      narrative = `O corte do Fed reduz i* para ${formatPt(iStar, 2)}%. Com i autônoma em ${formatPt(iDom, 2)}%, a entrada de capitais aprecia o câmbio em ${formatPt(Math.abs(deltaE), 1)}%, enxugando exportações líquidas (${formatSignedPt(deltaY, 2)}% no produto).`;
    }
    return { iStar, iDom, spread, deltaE, deltaR, deltaY, narrative };
  }

  if (regime === 'cambio_fixo') {
    const iDom = iStar;
    const spread = 0.0;
    const deltaE = 0.0;
    const deltaR = -1.8 * fedShock;
    const deltaY = -0.8 * fedShock;

    let narrative: string;
    if (Math.abs(fedShock) < 0.05) {
      narrative =
        'Sem choque externo, a paridade cambial sustenta-se sem variação de juros nem intervenção em reservas.';
    } else if (fedShock > 0) {
      narrative = `Para defender o câmbio fixo sob livre mobilidade, o banco central é forçado a acompanhar o Fed e elevar i para ${formatPt(iDom, 2)}%, perdendo ${formatPt(Math.abs(deltaR), 1)}% do PIB em reservas durante a defesa da paridade e importando contração de ${formatSignedPt(deltaY, 2)}% no produto.`;
    } else {
      narrative = `O corte do Fed obriga o banco central a reduzir i para ${formatPt(iDom, 2)}% para evitar apreciação cambial, acumulando +${formatPt(deltaR, 1)}% do PIB em reservas e importando expansão de +${formatPt(deltaY, 2)}% no produto.`;
    }
    return { iStar, iDom, spread, deltaE, deltaR, deltaY, narrative };
  }

  // controle_capitais
  const iDom = BASE_RATE;
  const spread = iDom - iStar;
  const deltaE = 0.0;
  const deltaR = -0.5 * fedShock;
  const deltaY = -0.2 * fedShock;

  let narrative: string;
  if (Math.abs(fedShock) < 0.05) {
    narrative =
      'Sem choque externo, controles de capital permanecem inativos na margem e todas as variáveis ficam no equilíbrio base.';
  } else if (fedShock > 0) {
    narrative = `Os controles de capital bloqueiam a arbitragem direta, mantendo i em ${formatPt(iDom, 2)}% e o câmbio fixo mesmo com i* em ${formatPt(iStar, 2)}%. Ainda assim, vazamentos comerciais e maior custo de financiamento externo geram perda moderada de reservas (${formatSignedPt(deltaR, 1)}% do PIB) e leve desaceleração (${formatSignedPt(deltaY, 2)}% no produto).`;
  } else {
    narrative = `Com controles sobre entradas especulativas, o banco central preserva i em ${formatPt(iDom, 2)}% e mantém o câmbio fixo sob queda de i* para ${formatPt(iStar, 2)}%, absorvendo entrada moderada de reservas (+${formatPt(deltaR, 1)}% do PIB) e leve impulso no produto (+${formatPt(deltaY, 2)}%).`;
  }
  return { iStar, iDom, spread, deltaE, deltaR, deltaY, narrative };
}

const SHOCK_PRESETS = [
  { label: 'Corte (−1,5 p.p.)', value: -1.5 },
  { label: 'Neutro (0,0)', value: 0.0 },
  { label: 'Aperto (+2,0 p.p.)', value: 2.0 },
  { label: 'Choque (+4,0 p.p.)', value: 4.0 },
];

function OpenEconomyTrilemmaLabComponent(props: OpenEconomyTrilemmaProps) {
  const uid = useId();
  const [regime, setRegime] = useState<RegimeKey>(props.regime);
  const [fedShock, setFedShock] = useState<number>(props.fedShock);

  useEffect(() => {
    setRegime(props.regime);
    setFedShock(props.fedShock);
  }, [props.regime, props.fedShock]);

  const info = REGIMES[regime];
  const resp = useMemo(() => computeTrilemmaResponse(regime, fedShock), [regime, fedShock]);

  const isVertexActive = (v: VertexId) => info.activeVertices.includes(v);

  const handleEdgeKeyDown = (key: RegimeKey) => (e: KeyboardEvent<SVGGElement>) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      setRegime(key);
    }
  };

  const handleReset = () => {
    setRegime(props.regime);
    setFedShock(props.fedShock);
  };

  // Coordenadas do triângulo SVG (viewBox 0 0 400 296)
  const V_TOP = { x: 200, y: 62 };
  const V_LEFT = { x: 86, y: 224 };
  const V_RIGHT = { x: 314, y: 224 };

  // Coordenadas do gráfico de respostas (viewBox 0 0 400 296)
  const rateX0 = 114;
  const rateW = 224;
  const rateMax = 9.0;
  const rateToX = (val: number) => rateX0 + (Math.max(0, Math.min(rateMax, val)) / rateMax) * rateW;

  const divZeroX = 214;
  const divHalfW = 84;

  const responseRows = [
    {
      id: 'fx',
      label: 'Câmbio Δe/e',
      value: resp.deltaE,
      maxAbs: 16,
      unit: '%',
      digits: 1,
      color: 'var(--chart-4, #9c3a70)',
      tag:
        Math.abs(resp.deltaE) < 0.05
          ? 'fixo'
          : resp.deltaE > 0
            ? 'depreciação'
            : 'apreciação',
    },
    {
      id: 'res',
      label: 'Reservas ΔR',
      value: resp.deltaR,
      maxAbs: 8,
      unit: '% PIB',
      digits: 1,
      color: 'var(--chart-3, #007556)',
      tag:
        Math.abs(resp.deltaR) < 0.05
          ? 'sem intervenção'
          : resp.deltaR > 0
            ? 'acúmulo'
            : 'perda',
    },
    {
      id: 'gdp',
      label: 'Produto ΔY',
      value: resp.deltaY,
      maxAbs: 4,
      unit: '%',
      digits: 2,
      color: resp.deltaY < -0.01 ? 'var(--warn, #9e4d34)' : 'var(--ok, #1e6647)',
      tag:
        Math.abs(resp.deltaY) < 0.01
          ? 'neutro'
          : resp.deltaY > 0
            ? 'expansão'
            : 'contração',
    },
  ];

  return (
    <div
      className="otl-root"
      role="region"
      aria-label="Laboratório interativo do Trilema de Economia Aberta e respostas a choque de juros do Fed"
    >
      <style>{`
        .otl-root {
          background: transparent;
          color: var(--ink, #1f2421);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .otl-root sub,
        .otl-root sup {
          line-height: 0;
          font-size: 0.72em;
        }
        .otl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line, #dcdad2);
        }
        .otl-regime-group {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
          align-items: center;
        }
        .otl-btn {
          min-height: 38px;
          padding: 0.35rem 0.72rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong, #707772);
          background: transparent;
          color: var(--ink, #1f2421);
          font-family: inherit;
          font-size: 0.78rem;
          font-weight: 500;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .otl-btn:hover {
          background: var(--accent-soft, #e5efea);
          border-color: var(--accent, #214c42);
        }
        .otl-btn[data-active="true"] {
          background: var(--accent, #214c42);
          color: var(--accent-ink, var(--paper, #f8f7f3));
          border-color: var(--accent, #214c42);
          font-weight: 600;
        }
        .otl-btn--chip {
          min-height: 32px;
          padding: 0.22rem 0.55rem;
          font-size: 0.73rem;
        }
        .otl-btn--reset {
          border-color: var(--line, #dcdad2);
          color: var(--muted, #555c57);
        }
        .otl-btn:focus-visible {
          outline: 2px solid var(--focus-ring, #214c42);
          outline-offset: 2px;
        }
        .otl-shock-bar {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line, #dcdad2);
        }
        .otl-shock-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.4rem;
          font-size: 0.82rem;
        }
        .otl-shock-label {
          font-weight: 600;
          color: var(--ink, #1f2421);
        }
        .otl-shock-val {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-weight: 700;
          font-size: 0.84rem;
          color: var(--chart-2, #b85000);
        }
        .otl-range {
          width: 100%;
          height: 24px;
          accent-color: var(--accent, #214c42);
          cursor: pointer;
          margin: 0;
        }
        .otl-range:focus-visible {
          outline: 2px solid var(--focus-ring, #214c42);
          outline-offset: 2px;
          border-radius: 4px;
        }
        .otl-shock-chips {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .otl-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.75rem;
          margin: 0.8rem 0 0.7rem;
        }
        .otl-panel {
          background: var(--paper, #f8f7f3);
          border: 1px solid var(--line, #dcdad2);
          border-radius: 10px;
          padding: 0.7rem 0.72rem 0.55rem;
          display: flex;
          flex-direction: column;
          gap: 0.4rem;
          min-width: 0;
        }
        .otl-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .otl-panel-title {
          font-size: 0.8rem;
          font-weight: 700;
          color: var(--ink, #1f2421);
        }
        .otl-panel-sub {
          font-size: 0.71rem;
          color: var(--muted, #555c57);
        }
        .otl-svg {
          display: block;
          width: 100%;
          height: auto;
        }
        .otl-edge-btn {
          cursor: pointer;
          outline: none;
        }
        .otl-edge-btn:focus-visible rect {
          stroke: var(--focus-ring, #214c42);
          stroke-width: 2.5;
        }
        .otl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.65rem;
          font-size: 0.72rem;
          color: var(--muted, #555c57);
        }
        .otl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.3rem;
        }
        .otl-swatch {
          width: 10px;
          height: 10px;
          border-radius: 999px;
          flex-shrink: 0;
        }
        .otl-info-card {
          background: var(--surface, #efede6);
          border: 1px solid var(--line, #dcdad2);
          border-left: 3.5px solid var(--accent, #214c42);
          border-radius: 8px;
          padding: 0.65rem 0.8rem;
          display: flex;
          flex-direction: column;
          gap: 0.35rem;
          font-size: 0.8rem;
          line-height: 1.48;
        }
        .otl-info-badges {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
          align-items: center;
        }
        .otl-badge {
          display: inline-flex;
          align-items: center;
          padding: 0.14rem 0.5rem;
          border-radius: 999px;
          font-size: 0.71rem;
          font-weight: 700;
        }
        .otl-badge--ok {
          background: var(--ok-soft, var(--accent-soft, #e5efea));
          color: var(--ok, #1e6647);
        }
        .otl-badge--warn {
          background: var(--warn-soft, var(--surface, #efede6));
          color: var(--warn, #9e4d34);
          border: 1px solid var(--warn, #9e4d34);
        }
        .otl-info-meta {
          font-size: 0.74rem;
          color: var(--muted, #555c57);
        }
        @media (max-width: 760px) {
          .otl-grid {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 520px) {
          .otl-btn {
            min-height: 44px;
            flex: 1 1 auto;
            text-align: center;
          }
          .otl-btn--chip {
            min-height: 36px;
          }
        }
      `}</style>

      <div className="otl-header">
        <div className="otl-regime-group" role="group" aria-label="Escolha o lado ativo do Trilema">
          {REGIME_ORDER.map((key) => (
            <button
              key={key}
              type="button"
              className="otl-btn"
              data-active={regime === key ? 'true' : 'false'}
              aria-pressed={regime === key}
              onClick={() => setRegime(key)}
            >
              {REGIMES[key].label}
            </button>
          ))}
        </div>
        <button type="button" className="otl-btn otl-btn--reset" onClick={handleReset}>
          Restaurar padrão
        </button>
      </div>

      <div className="otl-shock-bar">
        <div className="otl-shock-head">
          <label className="otl-shock-label" htmlFor={`${uid}-fed`}>
            Choque de taxa de juros externa do Fed (Δi*, em p.p.)
          </label>
          <span className="otl-shock-val">
            Δi* = {formatSignedPt(fedShock, 2)} p.p. · i* = {formatPt(resp.iStar, 2)}% a.a.
          </span>
        </div>
        <input
          id={`${uid}-fed`}
          className="otl-range"
          type="range"
          min={-2}
          max={4}
          step={0.25}
          value={fedShock}
          onChange={(e) => setFedShock(Number(e.target.value))}
        />
        <div className="otl-shock-chips" role="group" aria-label="Atalhos de choque de juros do Fed">
          {SHOCK_PRESETS.map((sp) => (
            <button
              key={sp.label}
              type="button"
              className="otl-btn otl-btn--chip"
              data-active={Math.abs(fedShock - sp.value) < 0.01 ? 'true' : 'false'}
              aria-pressed={Math.abs(fedShock - sp.value) < 0.01}
              onClick={() => setFedShock(sp.value)}
            >
              {sp.label}
            </button>
          ))}
        </div>
      </div>

      <div className="otl-grid">
        {/* Painel (a): Triângulo interativo do Trilema */}
        <div className="otl-panel">
          <div className="otl-panel-head">
            <span className="otl-panel-title">Triângulo do Trilema (clique em um lado)</span>
            <div className="otl-legend">
              <span className="otl-legend-item">
                <span
                  className="otl-swatch"
                  style={{ backgroundColor: 'var(--ok, #1e6647)', flexShrink: 0 }}
                  aria-hidden="true"
                />
                Ativo
              </span>
              <span className="otl-legend-item">
                <span
                  className="otl-swatch"
                  style={{ backgroundColor: 'var(--warn, #9e4d34)', flexShrink: 0 }}
                  aria-hidden="true"
                />
                Sacrificado
              </span>
            </div>
          </div>

          <svg
            className="otl-svg"
            viewBox="0 0 400 296"
            role="img"
            aria-label={`Triângulo do Trilema de Economia Aberta. Regime ativo: ${info.label}. Mantém ${info.keepsSummary} e abdica de ${info.sacrificedLabel}.`}
          >
            <title>Triângulo interativo do Trilema de Economia Aberta</title>

            {/* Interior suave do triângulo */}
            <polygon
              points={`${V_TOP.x},${V_TOP.y} ${V_LEFT.x},${V_LEFT.y} ${V_RIGHT.x},${V_RIGHT.y}`}
              fill="var(--surface, #efede6)"
              fillOpacity={0.65}
              stroke="none"
            />

            {/* Lado esquerdo: Controle de capitais (Autonomia + Câmbio fixo) */}
            <g
              className="otl-edge-btn"
              role="button"
              tabIndex={0}
              aria-label="Selecionar regime de controle de capitais: mantém autonomia monetária e câmbio fixo"
              aria-pressed={regime === 'controle_capitais'}
              onClick={() => setRegime('controle_capitais')}
              onKeyDown={handleEdgeKeyDown('controle_capitais')}
            >
              <line
                x1={V_TOP.x}
                y1={V_TOP.y}
                x2={V_LEFT.x}
                y2={V_LEFT.y}
                stroke="transparent"
                strokeWidth={24}
              />
              <line
                x1={V_TOP.x}
                y1={V_TOP.y}
                x2={V_LEFT.x}
                y2={V_LEFT.y}
                stroke={
                  regime === 'controle_capitais'
                    ? 'var(--accent, #214c42)'
                    : 'var(--border-strong, #707772)'
                }
                strokeWidth={regime === 'controle_capitais' ? 4.5 : 1.75}
                strokeDasharray={regime === 'controle_capitais' ? undefined : '5 4'}
                strokeLinecap="round"
              />
              <rect
                x={30}
                y={128}
                width={126}
                height={28}
                rx={14}
                fill={
                  regime === 'controle_capitais'
                    ? 'var(--accent, #214c42)'
                    : 'var(--paper, #f8f7f3)'
                }
                stroke={
                  regime === 'controle_capitais'
                    ? 'var(--accent, #214c42)'
                    : 'var(--border-strong, #707772)'
                }
                strokeWidth={1.3}
              />
              <text
                x={93}
                y={146}
                textAnchor="middle"
                fontSize="11"
                fontWeight="700"
                fill={
                  regime === 'controle_capitais'
                    ? 'var(--accent-ink, var(--paper, #f8f7f3))'
                    : 'var(--ink, #1f2421)'
                }
              >
                Controle de capitais
              </text>
            </g>

            {/* Lado direito: Câmbio flutuante (Autonomia + Livre mobilidade) */}
            <g
              className="otl-edge-btn"
              role="button"
              tabIndex={0}
              aria-label="Selecionar regime de câmbio flutuante: mantém autonomia monetária e livre mobilidade de capitais"
              aria-pressed={regime === 'flutuante'}
              onClick={() => setRegime('flutuante')}
              onKeyDown={handleEdgeKeyDown('flutuante')}
            >
              <line
                x1={V_TOP.x}
                y1={V_TOP.y}
                x2={V_RIGHT.x}
                y2={V_RIGHT.y}
                stroke="transparent"
                strokeWidth={24}
              />
              <line
                x1={V_TOP.x}
                y1={V_TOP.y}
                x2={V_RIGHT.x}
                y2={V_RIGHT.y}
                stroke={
                  regime === 'flutuante'
                    ? 'var(--accent, #214c42)'
                    : 'var(--border-strong, #707772)'
                }
                strokeWidth={regime === 'flutuante' ? 4.5 : 1.75}
                strokeDasharray={regime === 'flutuante' ? undefined : '5 4'}
                strokeLinecap="round"
              />
              <rect
                x={248}
                y={128}
                width={122}
                height={28}
                rx={14}
                fill={
                  regime === 'flutuante'
                    ? 'var(--accent, #214c42)'
                    : 'var(--paper, #f8f7f3)'
                }
                stroke={
                  regime === 'flutuante'
                    ? 'var(--accent, #214c42)'
                    : 'var(--border-strong, #707772)'
                }
                strokeWidth={1.3}
              />
              <text
                x={309}
                y={146}
                textAnchor="middle"
                fontSize="11"
                fontWeight="700"
                fill={
                  regime === 'flutuante'
                    ? 'var(--accent-ink, var(--paper, #f8f7f3))'
                    : 'var(--ink, #1f2421)'
                }
              >
                Câmbio flutuante
              </text>
            </g>

            {/* Lado inferior: Câmbio fixo (Câmbio fixo + Livre mobilidade) */}
            <g
              className="otl-edge-btn"
              role="button"
              tabIndex={0}
              aria-label="Selecionar regime de câmbio fixo: mantém câmbio fixo e livre mobilidade de capitais"
              aria-pressed={regime === 'cambio_fixo'}
              onClick={() => setRegime('cambio_fixo')}
              onKeyDown={handleEdgeKeyDown('cambio_fixo')}
            >
              <line
                x1={V_LEFT.x}
                y1={V_LEFT.y}
                x2={V_RIGHT.x}
                y2={V_RIGHT.y}
                stroke="transparent"
                strokeWidth={24}
              />
              <line
                x1={V_LEFT.x}
                y1={V_LEFT.y}
                x2={V_RIGHT.x}
                y2={V_RIGHT.y}
                stroke={
                  regime === 'cambio_fixo'
                    ? 'var(--accent, #214c42)'
                    : 'var(--border-strong, #707772)'
                }
                strokeWidth={regime === 'cambio_fixo' ? 4.5 : 1.75}
                strokeDasharray={regime === 'cambio_fixo' ? undefined : '5 4'}
                strokeLinecap="round"
              />
              <rect
                x={145}
                y={210}
                width={110}
                height={28}
                rx={14}
                fill={
                  regime === 'cambio_fixo'
                    ? 'var(--accent, #214c42)'
                    : 'var(--paper, #f8f7f3)'
                }
                stroke={
                  regime === 'cambio_fixo'
                    ? 'var(--accent, #214c42)'
                    : 'var(--border-strong, #707772)'
                }
                strokeWidth={1.3}
              />
              <text
                x={200}
                y={228}
                textAnchor="middle"
                fontSize="11"
                fontWeight="700"
                fill={
                  regime === 'cambio_fixo'
                    ? 'var(--accent-ink, var(--paper, #f8f7f3))'
                    : 'var(--ink, #1f2421)'
                }
              >
                Câmbio fixo
              </text>
            </g>

            {/* Centro do triângulo */}
            <text
              x={200}
              y={168}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="700"
              fill="var(--muted, #555c57)"
            >
              Escolha 2 de 3
            </text>
            <text
              x={200}
              y={184}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="700"
              fill="var(--warn, #9e4d34)"
            >
              Abdica: {info.sacrificedLabel}
            </text>

            {/* Vértice Superior: Autonomia monetária */}
            <g>
              <circle
                cx={V_TOP.x}
                cy={V_TOP.y}
                r={10}
                fill={isVertexActive('autonomia') ? 'var(--ok, #1e6647)' : 'var(--paper, #f8f7f3)'}
                stroke={
                  isVertexActive('autonomia') ? 'var(--ok, #1e6647)' : 'var(--warn, #9e4d34)'
                }
                strokeWidth={2.5}
              />
              <text
                x={V_TOP.x}
                y={V_TOP.y + 4}
                textAnchor="middle"
                fontSize="11"
                fontWeight="700"
                fill={
                  isVertexActive('autonomia')
                    ? 'var(--paper, #f8f7f3)'
                    : 'var(--warn, #9e4d34)'
                }
              >
                {isVertexActive('autonomia') ? '✓' : '×'}
              </text>
              <rect
                x={116}
                y={14}
                width={168}
                height={28}
                rx={6}
                fill={
                  isVertexActive('autonomia')
                    ? 'var(--ok-soft, var(--accent-soft, #e5efea))'
                    : 'var(--warn-soft, var(--surface, #efede6))'
                }
                stroke={
                  isVertexActive('autonomia') ? 'var(--ok, #1e6647)' : 'var(--warn, #9e4d34)'
                }
                strokeWidth={1.2}
              />
              <text
                x={200}
                y={32}
                textAnchor="middle"
                fontSize="11.5"
                fontWeight="700"
                fill={
                  isVertexActive('autonomia') ? 'var(--ok, #1e6647)' : 'var(--warn, #9e4d34)'
                }
              >
                Autonomia monetária
              </text>
            </g>

            {/* Vértice Inferior Esquerdo: Câmbio fixo */}
            <g>
              <circle
                cx={V_LEFT.x}
                cy={V_LEFT.y}
                r={10}
                fill={isVertexActive('cambio') ? 'var(--ok, #1e6647)' : 'var(--paper, #f8f7f3)'}
                stroke={isVertexActive('cambio') ? 'var(--ok, #1e6647)' : 'var(--warn, #9e4d34)'}
                strokeWidth={2.5}
              />
              <text
                x={V_LEFT.x}
                y={V_LEFT.y + 4}
                textAnchor="middle"
                fontSize="11"
                fontWeight="700"
                fill={
                  isVertexActive('cambio') ? 'var(--paper, #f8f7f3)' : 'var(--warn, #9e4d34)'
                }
              >
                {isVertexActive('cambio') ? '✓' : '×'}
              </text>
              <rect
                x={24}
                y={252}
                width={124}
                height={28}
                rx={6}
                fill={
                  isVertexActive('cambio')
                    ? 'var(--ok-soft, var(--accent-soft, #e5efea))'
                    : 'var(--warn-soft, var(--surface, #efede6))'
                }
                stroke={isVertexActive('cambio') ? 'var(--ok, #1e6647)' : 'var(--warn, #9e4d34)'}
                strokeWidth={1.2}
              />
              <text
                x={86}
                y={270}
                textAnchor="middle"
                fontSize="11.5"
                fontWeight="700"
                fill={isVertexActive('cambio') ? 'var(--ok, #1e6647)' : 'var(--warn, #9e4d34)'}
              >
                Câmbio fixo
              </text>
            </g>

            {/* Vértice Inferior Direito: Livre mobilidade de capitais */}
            <g>
              <circle
                cx={V_RIGHT.x}
                cy={V_RIGHT.y}
                r={10}
                fill={
                  isVertexActive('mobilidade') ? 'var(--ok, #1e6647)' : 'var(--paper, #f8f7f3)'
                }
                stroke={
                  isVertexActive('mobilidade') ? 'var(--ok, #1e6647)' : 'var(--warn, #9e4d34)'
                }
                strokeWidth={2.5}
              />
              <text
                x={V_RIGHT.x}
                y={V_RIGHT.y + 4}
                textAnchor="middle"
                fontSize="11"
                fontWeight="700"
                fill={
                  isVertexActive('mobilidade')
                    ? 'var(--paper, #f8f7f3)'
                    : 'var(--warn, #9e4d34)'
                }
              >
                {isVertexActive('mobilidade') ? '✓' : '×'}
              </text>
              <rect
                x={234}
                y={252}
                width={152}
                height={28}
                rx={6}
                fill={
                  isVertexActive('mobilidade')
                    ? 'var(--ok-soft, var(--accent-soft, #e5efea))'
                    : 'var(--warn-soft, var(--surface, #efede6))'
                }
                stroke={
                  isVertexActive('mobilidade') ? 'var(--ok, #1e6647)' : 'var(--warn, #9e4d34)'
                }
                strokeWidth={1.2}
              />
              <text
                x={310}
                y={270}
                textAnchor="middle"
                fontSize="11.5"
                fontWeight="700"
                fill={
                  isVertexActive('mobilidade') ? 'var(--ok, #1e6647)' : 'var(--warn, #9e4d34)'
                }
              >
                Livre mobilidade
              </text>
            </g>
          </svg>
        </div>

        {/* Painel (b): Respostas macroeconômicas comparativas */}
        <div className="otl-panel">
          <div className="otl-panel-head">
            <span className="otl-panel-title">Respostas macroeconômicas (Mundell–Fleming / UIP)</span>
            <span className="otl-panel-sub">Base: i₀ = i₀* = 4,0%</span>
          </div>

          <svg
            className="otl-svg"
            viewBox="0 0 400 296"
            role="img"
            aria-label={`Gráfico de respostas macroeconômicas sob ${info.label}. Taxa externa i estrela igual a ${formatPt(resp.iStar, 2)} por cento, taxa doméstica i igual a ${formatPt(resp.iDom, 2)} por cento, variação cambial ${formatSignedPt(resp.deltaE, 1)} por cento, fluxo de reservas ${formatSignedPt(resp.deltaR, 1)} por cento do PIB e impacto no produto ${formatSignedPt(resp.deltaY, 2)} por cento.`}
          >
            <title>Respostas de juros, câmbio, reservas e produto ao choque externo</title>

            {/* Subseção 1: Taxas de juros */}
            <text
              x={10}
              y={20}
              fontSize="11"
              fontWeight="700"
              fill="var(--muted, #555c57)"
            >
              TAXAS DE JUROS (% a.a.)
            </text>
            <text
              x={388}
              y={20}
              textAnchor="end"
              fontSize="10.5"
              fontWeight="600"
              fill="var(--muted, #555c57)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              i − i* = {formatSignedPt(resp.spread, 2)} p.p.
            </text>

            {/* Grade das taxas */}
            {[0, 2, 4, 6, 8].map((tick) => {
              const x = rateToX(tick);
              const isBase = tick === BASE_RATE;
              return (
                <g key={`rt-${tick}`}>
                  <line
                    x1={x}
                    y1={30}
                    x2={x}
                    y2={98}
                    stroke={isBase ? 'var(--border-strong, #707772)' : 'var(--line, #dcdad2)'}
                    strokeWidth={isBase ? 1.4 : 0.9}
                    strokeDasharray={isBase ? '4 3' : undefined}
                  />
                  <text
                    x={x}
                    y={112}
                    textAnchor="middle"
                    fontSize="10"
                    fill="var(--muted, #555c57)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}%
                  </text>
                </g>
              );
            })}

            {/* Barra i* (Fed) */}
            <text
              x={106}
              y={52}
              textAnchor="end"
              fontSize="11.5"
              fontWeight="600"
              fill="var(--ink, #1f2421)"
            >
              Externa i*
            </text>
            <rect
              x={rateX0}
              y={36}
              width={Math.max(4, rateToX(resp.iStar) - rateX0)}
              height={22}
              rx={4}
              fill="var(--chart-2, #b85000)"
            />
            <text
              x={rateToX(resp.iStar) + 7}
              y={51}
              textAnchor="start"
              fontSize="11.5"
              fontWeight="700"
              fill="var(--chart-2, #b85000)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              paintOrder="stroke"
              stroke="var(--paper, #f8f7f3)"
              strokeWidth={3}
            >
              {formatPt(resp.iStar, 2)}%
            </text>

            {/* Barra i (doméstica) */}
            <text
              x={106}
              y={84}
              textAnchor="end"
              fontSize="11.5"
              fontWeight="600"
              fill="var(--ink, #1f2421)"
            >
              Doméstica i
            </text>
            <rect
              x={rateX0}
              y={68}
              width={Math.max(4, rateToX(resp.iDom) - rateX0)}
              height={22}
              rx={4}
              fill="var(--chart-1, #006ba4)"
            />
            <text
              x={rateToX(resp.iDom) + 7}
              y={83}
              textAnchor="start"
              fontSize="11.5"
              fontWeight="700"
              fill="var(--chart-1, #006ba4)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              paintOrder="stroke"
              stroke="var(--paper, #f8f7f3)"
              strokeWidth={3}
            >
              {formatPt(resp.iDom, 2)}%
            </text>

            {/* Divisória horizontal */}
            <line
              x1={10}
              y1={126}
              x2={390}
              y2={126}
              stroke="var(--line, #dcdad2)"
              strokeWidth={1}
            />

            {/* Subseção 2: Ajustes divergentes */}
            <text
              x={10}
              y={145}
              fontSize="11"
              fontWeight="700"
              fill="var(--muted, #555c57)"
            >
              CANAL DE AJUSTE NO CURTO PRAZO
            </text>
            <text
              x={divZeroX}
              y={159}
              textAnchor="middle"
              fontSize="10"
              fill="var(--muted, #555c57)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              0
            </text>
            <line
              x1={divZeroX}
              y1={164}
              x2={divZeroX}
              y2={284}
              stroke="var(--border-strong, #707772)"
              strokeWidth={1.5}
            />

            {responseRows.map((row, idx) => {
              const rowY = 172 + idx * 38;
              const barH = 20;
              const norm = Math.max(-1, Math.min(1, row.value / row.maxAbs));
              const pxLen = Math.abs(norm) * divHalfW;
              const isZero = Math.abs(row.value) < 0.01;
              const barX = norm >= 0 ? divZeroX : divZeroX - pxLen;
              const labelStr = `${formatSignedPt(row.value, row.digits)}${row.unit}`;

              return (
                <g key={row.id}>
                  <text
                    x={120}
                    y={rowY + 11}
                    textAnchor="end"
                    fontSize="11.2"
                    fontWeight="600"
                    fill="var(--ink, #1f2421)"
                  >
                    {row.label}
                  </text>
                  <text
                    x={120}
                    y={rowY + 23}
                    textAnchor="end"
                    fontSize="9.8"
                    fill="var(--muted, #555c57)"
                  >
                    {row.tag}
                  </text>

                  {/* Trilha de referência */}
                  <rect
                    x={divZeroX - divHalfW}
                    y={rowY + 2}
                    width={divHalfW * 2}
                    height={barH}
                    rx={4}
                    fill="var(--surface, #efede6)"
                  />

                  {!isZero ? (
                    <rect
                      x={barX}
                      y={rowY + 2}
                      width={Math.max(4, pxLen)}
                      height={barH}
                      rx={3}
                      fill={row.color}
                    />
                  ) : (
                    <circle
                      cx={divZeroX}
                      cy={rowY + 12}
                      r={3.5}
                      fill="var(--muted, #555c57)"
                    />
                  )}

                  <text
                    x={392}
                    y={rowY + 16}
                    textAnchor="end"
                    fontSize="11"
                    fontWeight="700"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    fill={isZero ? 'var(--muted, #555c57)' : row.color}
                    paintOrder="stroke"
                    stroke="var(--paper, #f8f7f3)"
                    strokeWidth={3}
                  >
                    {labelStr}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      </div>

      <div className="otl-info-card">
        <div className="otl-info-badges">
          <span className="otl-badge otl-badge--ok">Mantém: {info.keepsSummary}</span>
          <span className="otl-badge otl-badge--warn">Abdica de: {info.sacrificedLabel}</span>
        </div>
        <div>
          <strong>Mecanismo sob Δi* = {formatSignedPt(fedShock, 2)} p.p.:</strong> {resp.narrative}
        </div>
        <div className="otl-info-meta">
          <strong>Paridade descoberta (UIP):</strong> {info.uipNote} ·{' '}
          <strong>Exemplos históricos:</strong> {info.examples}.
        </div>
      </div>
    </div>
  );
}

export const openEconomyTrilemmaLabWidget: WidgetDefinition<OpenEconomyTrilemmaProps> = {
  id: 'open-economy-trilemma-lab',
  bookSlug: 'macroeconomia-bancos-centrais',
  kind: 'interactive_lab',
  title: 'Trilema de Economia Aberta e choque de juros externo (Mundell–Fleming / UIP)',
  propsSchema: openEconomyTrilemmaPropsSchema,
  defaultProps: OPEN_ECONOMY_TRILEMMA_DEFAULT_PROPS,
  Component: OpenEconomyTrilemmaLabComponent,
};

export default openEconomyTrilemmaLabWidget;
