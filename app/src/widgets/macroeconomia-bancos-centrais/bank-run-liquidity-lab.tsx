import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const bankRunLiquidityPropsSchema = z
  .object({
    withdrawFrac: z.number().min(0.05).max(1.0).default(0.35),
    liquidationDiscount: z.number().min(0.1).max(0.7).default(0.45),
    depositInsurance: z.boolean().default(false),
    lolr: z.boolean().default(false),
  })
  .strict();

export type BankRunLiquidityProps = z.infer<typeof bankRunLiquidityPropsSchema>;

export const BANK_RUN_LIQUIDITY_DEFAULT_PROPS: BankRunLiquidityProps = {
  withdrawFrac: 0.35,
  liquidationDiscount: 0.45,
  depositInsurance: false,
  lolr: false,
};

// Parâmetros estruturais do banco (depósitos iniciais normalizados em 100)
const L_RESERVES = 0.2; // 20% em reservas líquidas
const I_ILLIQUID = 0.8; // 80% em ativos ilíquidos de longo prazo
const R_MATURITY = 1.4; // retorno bruto dos ativos ilíquidos mantidos até t = 2
const C2_PROMISED = 1.25; // pagamento contratual prometido ao depositante paciente em t = 2
const C2_INSURED_FLOOR = 1.1; // piso garantido pelo seguro-depósito ao depositante paciente
const R_PENALTY_CB = 1.1; // taxa punitiva do BC sob Regra de Bagehot (10% a.p.)

function formatPt(value: number, digits = 2): string {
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

function computeBasePayoff(f: number, discount: number): number {
  const recovery = 1 - discount;
  if (f <= L_RESERVES) {
    const v2 = L_RESERVES - f + I_ILLIQUID * R_MATURITY;
    return Math.min(C2_PROMISED, v2 / Math.max(1e-6, 1 - f));
  }
  const maxCash = L_RESERVES + I_ILLIQUID * recovery;
  if (f >= maxCash || f >= 0.999) {
    return 0;
  }
  const xLiq = (f - L_RESERVES) / recovery;
  const iRem = Math.max(0, I_ILLIQUID - xLiq);
  const v2 = iRem * R_MATURITY;
  return Math.min(C2_PROMISED, Math.max(0, v2 / Math.max(1e-6, 1 - f)));
}

function computeLolrPayoff(f: number): number {
  if (f <= L_RESERVES) {
    const v2 = L_RESERVES - f + I_ILLIQUID * R_MATURITY;
    return Math.min(C2_PROMISED, v2 / Math.max(1e-6, 1 - f));
  }
  const cbLoan = f - L_RESERVES;
  const v2Net = I_ILLIQUID * R_MATURITY - cbLoan * R_PENALTY_CB;
  if (f >= 0.999) {
    return v2Net > 0 ? C2_PROMISED : 0;
  }
  return Math.min(C2_PROMISED, Math.max(0, v2Net / (1 - f)));
}

function computeCriticalFraction(discount: number): number {
  const recovery = 1 - discount;
  const num = R_MATURITY * I_ILLIQUID * recovery + R_MATURITY * L_RESERVES - recovery;
  const den = R_MATURITY - recovery;
  return Math.max(0, Math.min(1, num / den));
}

interface BankRunState {
  fCritBase: number;
  fBankruptBase: number;
  c2Base: number;
  c2Effective: number;
  reservesUsedPct: number;
  reservesLeftPct: number;
  illiquidLiquidatedPct: number;
  fireSaleCashPct: number;
  fireSaleLossPct: number;
  cbLinePct: number;
  netEquityPct: number;
  fgcFiscalCostPct: number;
  regimeLabel: string;
  regimeTone: 'ok' | 'warn' | 'neutral';
  narrative: string;
}

function evaluateBankRun(
  f: number,
  discount: number,
  depositInsurance: boolean,
  lolr: boolean,
): BankRunState {
  const recovery = 1 - discount;
  const fCritBase = computeCriticalFraction(discount);
  const fBankruptBase = L_RESERVES + I_ILLIQUID * recovery;

  const c2Base = computeBasePayoff(f, discount);
  const c2Bank = lolr ? computeLolrPayoff(f) : c2Base;
  const c2Effective = depositInsurance ? Math.max(c2Bank, C2_INSURED_FLOOR) : c2Bank;

  const reservesUsed = Math.min(f, L_RESERVES);
  const reservesLeft = Math.max(0, L_RESERVES - f);
  const shortfall = Math.max(0, f - L_RESERVES);

  let illiquidLiquidated = 0;
  let fireSaleCash = 0;
  let fireSaleLoss = 0;
  let cbLine = 0;
  let v2Net = 0;
  let unpaidT1 = 0;

  if (lolr) {
    cbLine = shortfall;
    v2Net = reservesLeft + I_ILLIQUID * R_MATURITY - cbLine * R_PENALTY_CB;
  } else {
    illiquidLiquidated = Math.min(I_ILLIQUID, shortfall / recovery);
    fireSaleCash = illiquidLiquidated * recovery;
    fireSaleLoss = illiquidLiquidated * discount;
    unpaidT1 = Math.max(0, shortfall - fireSaleCash);
    const iRem = Math.max(0, I_ILLIQUID - illiquidLiquidated);
    v2Net = reservesLeft + iRem * R_MATURITY;
  }

  // Patrimônio remanescente acima do principal dos depositantes (0 exatamente em f_crít)
  const netEquity = v2Net - (1 - f) - unpaidT1;
  const fgcFiscalCost = depositInsurance && !lolr ? Math.max(0, -netEquity) : 0;

  let regimeLabel: string;
  let regimeTone: 'ok' | 'warn' | 'neutral';
  let narrative: string;

  if (lolr) {
    regimeLabel = depositInsurance
      ? 'Dupla proteção (Bagehot + Seguro)'
      : 'Estabilizado via Bagehot';
    regimeTone = 'ok';
    narrative =
      shortfall > 0
        ? `O Banco Central empresta ${formatPt(cbLine * 100, 1)}% dos depósitos contra colateral ilíquido à taxa punitiva de 10%, evitando liquidação com deságio. O pagamento em t = 2 mantém-se em ${formatPt(c2Effective, 2)} (> 1,00) e o patrimônio remanescente permanece positivo (+${formatPt(netEquity * 100, 1)}).`
        : `Os saques (${formatPt(f * 100, 0)}%) cabem integralmente nas reservas líquidas (20%); a linha de Bagehot fica disponível como retaguarda, mantendo c₂ = ${formatPt(c2Effective, 2)}.`;
  } else if (depositInsurance) {
    if (f > fCritBase) {
      regimeLabel = 'Depositante protegido (custo ao fundo)';
      regimeTone = 'neutral';
      narrative = `O seguro-depósito garante ao paciente c₂ = ${formatPt(c2Effective, 2)} (> 1,00), removendo o incentivo racional à corrida. Contudo, sob saques forçados de ${formatPt(f * 100, 0)}% sem Bagehot, o banco ainda queima ${formatPt(fireSaleLoss * 100, 1)} em deságio e transfere déficit de ${formatPt(fgcFiscalCost * 100, 1)} ao fundo garantidor.`;
    } else {
      regimeLabel = 'Equilíbrio estável (seguro crível)';
      regimeTone = 'ok';
      narrative = `O seguro-depósito assegura piso acima de 1,00 em qualquer cenário, eliminando o equilíbrio de pânico. Em f = ${formatPt(f * 100, 0)}% (< fcrít = ${formatPt(fCritBase * 100, 1)}%), o próprio banco permanece solvente com patrimônio remanescente de +${formatPt(netEquity * 100, 1)}.`;
    }
  } else if (f > fCritBase) {
    regimeLabel = 'Corrida autorrealizável (insolvente)';
    regimeTone = 'warn';
    narrative =
      f >= fBankruptBase
        ? `Os saques (${formatPt(f * 100, 0)}%) esgotam 100% dos ativos do banco após deságio de ${formatPt(discount * 100, 0)}% (perda de ${formatPt(fireSaleLoss * 100, 1)}). Quem espera até t = 2 recebe 0,00: correr torna-se estritamente dominante.`
        : `Acima do ponto crítico fcrít = ${formatPt(fCritBase * 100, 1)}%, a liquidação com deságio destrói ${formatPt(fireSaleLoss * 100, 1)} dos ativos e derruba c₂ para ${formatPt(c2Effective, 2)} (< 1,00). Esperar gera prejuízo, realimentando a corrida.`;
  } else {
    regimeLabel = 'Sem corrida (solvente)';
    regimeTone = 'ok';
    narrative = `Abaixo de fcrít = ${formatPt(fCritBase * 100, 1)}%, o depositante paciente ainda recebe c₂ = ${formatPt(c2Effective, 2)} (> 1,00), preservando incentivo para esperar. Ainda assim, a fragilidade permanece: basta f cruzar ${formatPt(fCritBase * 100, 1)}% para disparar a corrida.`;
  }

  return {
    fCritBase,
    fBankruptBase,
    c2Base,
    c2Effective,
    reservesUsedPct: reservesUsed * 100,
    reservesLeftPct: reservesLeft * 100,
    illiquidLiquidatedPct: illiquidLiquidated * 100,
    fireSaleCashPct: fireSaleCash * 100,
    fireSaleLossPct: fireSaleLoss * 100,
    cbLinePct: cbLine * 100,
    netEquityPct: netEquity * 100,
    fgcFiscalCostPct: fgcFiscalCost * 100,
    regimeLabel,
    regimeTone,
    narrative,
  };
}

function BankRunLiquidityLabComponent(props: BankRunLiquidityProps) {
  const uid = useId();
  const [withdrawFrac, setWithdrawFrac] = useState<number>(props.withdrawFrac);
  const [liquidationDiscount, setLiquidationDiscount] = useState<number>(
    props.liquidationDiscount,
  );
  const [depositInsurance, setDepositInsurance] = useState<boolean>(props.depositInsurance);
  const [lolr, setLolr] = useState<boolean>(props.lolr);

  useEffect(() => {
    setWithdrawFrac(props.withdrawFrac);
    setLiquidationDiscount(props.liquidationDiscount);
    setDepositInsurance(props.depositInsurance);
    setLolr(props.lolr);
  }, [props.withdrawFrac, props.liquidationDiscount, props.depositInsurance, props.lolr]);

  const state = useMemo(
    () => evaluateBankRun(withdrawFrac, liquidationDiscount, depositInsurance, lolr),
    [withdrawFrac, liquidationDiscount, depositInsurance, lolr],
  );

  const handleReset = () => {
    setWithdrawFrac(props.withdrawFrac);
    setLiquidationDiscount(props.liquidationDiscount);
    setDepositInsurance(props.depositInsurance);
    setLolr(props.lolr);
  };

  // Geometria do Painel (a): Curva c2(f)
  const svgW = 420;
  const svgH = 296;
  const padL = 56;
  const padR = 16;
  const padT = 26;
  const padB = 42;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;
  const yMax = 1.45;

  const fxToX = (frac: number) => padL + frac * plotW;
  const c2ToY = (val: number) => padT + ((yMax - Math.max(0, Math.min(yMax, val))) / yMax) * plotH;

  const { basePath, effectivePath } = useMemo(() => {
    const steps = 120;
    const basePts: string[] = [];
    const effPts: string[] = [];
    for (let i = 0; i <= steps; i += 1) {
      const f = 0.02 + (i / steps) * 0.975;
      const bVal = computeBasePayoff(f, liquidationDiscount);
      const bankVal = lolr ? computeLolrPayoff(f) : bVal;
      const effVal = depositInsurance ? Math.max(bankVal, C2_INSURED_FLOOR) : bankVal;
      basePts.push(`${i === 0 ? 'M' : 'L'} ${fxToX(f).toFixed(2)} ${c2ToY(bVal).toFixed(2)}`);
      effPts.push(`${i === 0 ? 'M' : 'L'} ${fxToX(f).toFixed(2)} ${c2ToY(effVal).toFixed(2)}`);
    }
    return { basePath: basePts.join(' '), effectivePath: effPts.join(' ') };
  }, [liquidationDiscount, depositInsurance, lolr]);

  const hasProtection = depositInsurance || lolr;
  const yOne = c2ToY(1.0);
  const fCritX = fxToX(state.fCritBase);
  const curX = fxToX(withdrawFrac);
  const curY = c2ToY(state.c2Effective);

  // Evita colisão entre rótulo de f_crít e o marcador atual f
  const fCritLabelAnchor = state.fCritBase > 0.72 ? 'end' : 'start';
  const fCritLabelX = fCritLabelAnchor === 'end' ? fCritX - 7 : fCritX + 7;

  // Caixa da Zona de corrida posicionada no quadrante vazio longe de f_crít e da curva azul
  const runZoneBoxW = 132;
  const runZoneBoxH = 31;
  const runZoneOnRight = !lolr && svgW - padR - fCritX > fCritX - padL;
  const runZoneBoxX = runZoneOnRight ? svgW - padR - runZoneBoxW - 6 : padL + 8;
  const runZoneBoxY = runZoneOnRight ? yOne + 12 : svgH - padB - runZoneBoxH - 12;

  // Geometria do Painel (b): Barras de balanço em t = 1
  const balBarX = 140;
  const balBarW = 188;
  const balToW = (pct: number) => (Math.max(0, Math.min(100, pct)) / 100) * balBarW;

  // Para patrimônio remanescente (divergente: −50 a +50)
  const eqZeroX = balBarX + balBarW * 0.5;
  const eqHalfW = balBarW * 0.5;
  const eqNorm = Math.max(-1, Math.min(1, state.netEquityPct / 50));
  const eqPx = Math.abs(eqNorm) * eqHalfW;
  const eqBarX = eqNorm >= 0 ? eqZeroX : eqZeroX - eqPx;

  return (
    <div
      className="brl-root"
      role="region"
      aria-label="Simulador interativo de corrida bancária de Diamond–Dybvig, liquidação com deságio, seguro-depósito e Regra de Bagehot"
    >
      <style>{`
        .brl-root {
          background: transparent;
          color: var(--ink, #1f2421);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .brl-root sub,
        .brl-root sup {
          line-height: 0;
          font-size: 0.72em;
        }
        .brl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line, #dcdad2);
        }
        .brl-presets {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .brl-btn {
          min-height: 36px;
          padding: 0.32rem 0.68rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong, #707772);
          background: transparent;
          color: var(--ink, #1f2421);
          font-family: inherit;
          font-size: 0.77rem;
          font-weight: 500;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .brl-btn:hover {
          background: var(--accent-soft, #e5efea);
          border-color: var(--accent, #214c42);
        }
        .brl-btn--reset {
          border-color: var(--line, #dcdad2);
          color: var(--muted, #555c57);
        }
        .brl-btn:focus-visible {
          outline: 2px solid var(--focus-ring, #214c42);
          outline-offset: 2px;
        }
        .brl-controls {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.75rem 1.1rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line, #dcdad2);
        }
        .brl-slider-group {
          display: flex;
          flex-direction: column;
          gap: 0.28rem;
          min-width: 0;
        }
        .brl-slider-head {
          display: flex;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.4rem;
          font-size: 0.81rem;
        }
        .brl-slider-label {
          font-weight: 600;
          color: var(--ink, #1f2421);
        }
        .brl-slider-val {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-weight: 700;
          font-size: 0.82rem;
          color: var(--accent, #214c42);
          white-space: nowrap;
        }
        .brl-range {
          width: 100%;
          height: 24px;
          accent-color: var(--accent, #214c42);
          cursor: pointer;
          margin: 0;
        }
        .brl-range:focus-visible {
          outline: 2px solid var(--focus-ring, #214c42);
          outline-offset: 2px;
          border-radius: 4px;
        }
        .brl-slider-hint {
          font-size: 0.72rem;
          color: var(--muted, #555c57);
        }
        .brl-toggles {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.6rem;
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line, #dcdad2);
        }
        .brl-toggle {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 0.65rem;
          min-height: 48px;
          padding: 0.5rem 0.72rem;
          border-radius: 8px;
          border: 1px solid var(--border-strong, #707772);
          background: var(--surface, #efede6);
          color: var(--ink, #1f2421);
          font-family: inherit;
          text-align: left;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease;
        }
        .brl-toggle:hover {
          border-color: var(--accent, #214c42);
        }
        .brl-toggle[aria-checked="true"] {
          background: var(--ok-soft, var(--accent-soft, #e5efea));
          border-color: var(--ok, #1e6647);
        }
        .brl-toggle:focus-visible {
          outline: 2px solid var(--focus-ring, #214c42);
          outline-offset: 2px;
        }
        .brl-toggle-text {
          display: flex;
          flex-direction: column;
          gap: 0.12rem;
          min-width: 0;
        }
        .brl-toggle-title {
          font-size: 0.8rem;
          font-weight: 700;
          color: var(--ink, #1f2421);
        }
        .brl-toggle-sub {
          font-size: 0.71rem;
          color: var(--muted, #555c57);
        }
        .brl-pill-switch {
          flex-shrink: 0;
          width: 40px;
          height: 22px;
          border-radius: 999px;
          background: var(--border-strong, #707772);
          position: relative;
          transition: background-color 150ms ease;
        }
        .brl-toggle[aria-checked="true"] .brl-pill-switch {
          background: var(--ok, #1e6647);
        }
        .brl-pill-thumb {
          position: absolute;
          top: 3px;
          left: 3px;
          width: 16px;
          height: 16px;
          border-radius: 999px;
          background: var(--paper, #f8f7f3);
          transition: transform 150ms ease;
        }
        .brl-toggle[aria-checked="true"] .brl-pill-thumb {
          transform: translateX(18px);
        }
        .brl-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.75rem;
          margin: 0.8rem 0 0.7rem;
        }
        .brl-panel {
          background: var(--paper, #f8f7f3);
          border: 1px solid var(--line, #dcdad2);
          border-radius: 10px;
          padding: 0.7rem 0.72rem 0.55rem;
          display: flex;
          flex-direction: column;
          gap: 0.4rem;
          min-width: 0;
        }
        .brl-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .brl-panel-title {
          font-size: 0.8rem;
          font-weight: 700;
          color: var(--ink, #1f2421);
        }
        .brl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.6rem;
          font-size: 0.71rem;
          color: var(--muted, #555c57);
        }
        .brl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.3rem;
        }
        .brl-swatch {
          width: 16px;
          height: 3px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .brl-swatch--dashed {
          height: 0;
          border-top: 2px dashed var(--muted, #555c57);
          background: transparent;
        }
        .brl-svg {
          display: block;
          width: 100%;
          height: auto;
        }
        .brl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.55rem;
        }
        .brl-metric {
          background: var(--surface, #efede6);
          border: 1px solid var(--line, #dcdad2);
          border-radius: 8px;
          padding: 0.58rem 0.68rem;
          display: flex;
          flex-direction: column;
          gap: 0.2rem;
          min-width: 0;
        }
        .brl-metric-label {
          font-size: 0.72rem;
          color: var(--muted, #555c57);
          font-weight: 500;
        }
        .brl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.94rem;
          font-weight: 700;
          color: var(--ink, #1f2421);
          word-break: break-word;
        }
        .brl-metric-value--ok {
          color: var(--ok, #1e6647);
        }
        .brl-metric-value--warn {
          color: var(--warn, #9e4d34);
        }
        .brl-metric-value--diag {
          font-family: inherit;
          font-size: 0.82rem;
          line-height: 1.28;
        }
        .brl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted, #555c57);
          line-height: 1.35;
        }
        .brl-summary {
          margin-top: 0.65rem;
          padding: 0.6rem 0.78rem;
          border-radius: 8px;
          background: var(--surface, #efede6);
          border: 1px solid var(--line, #dcdad2);
          border-left: 3.5px solid var(--accent, #214c42);
          font-size: 0.8rem;
          line-height: 1.48;
          color: var(--ink, #1f2421);
        }
        .brl-summary--warn {
          border-left-color: var(--warn, #9e4d34);
          background: var(--warn-soft, var(--surface, #efede6));
        }
        .brl-summary--ok {
          border-left-color: var(--ok, #1e6647);
        }
        @media (max-width: 760px) {
          .brl-grid {
            grid-template-columns: 1fr;
          }
          .brl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
        }
        @media (max-width: 560px) {
          .brl-controls,
          .brl-toggles {
            grid-template-columns: 1fr;
          }
          .brl-btn {
            min-height: 44px;
            flex: 1 1 auto;
            text-align: center;
          }
        }
      `}</style>

      <div className="brl-header">
        <div className="brl-presets" role="group" aria-label="Cenários de estresse bancário">
          <button
            type="button"
            className="brl-btn"
            onClick={() => {
              setWithdrawFrac(0.2);
              setLiquidationDiscount(0.45);
              setDepositInsurance(false);
              setLolr(false);
            }}
          >
            Normal (f = 20%)
          </button>
          <button
            type="button"
            className="brl-btn"
            onClick={() => {
              setWithdrawFrac(0.55);
              setLiquidationDiscount(0.5);
              setDepositInsurance(false);
              setLolr(false);
            }}
          >
            Corrida sem proteção
          </button>
          <button
            type="button"
            className="brl-btn"
            onClick={() => {
              setWithdrawFrac(0.65);
              setLiquidationDiscount(0.5);
              setDepositInsurance(false);
              setLolr(true);
            }}
          >
            Corrida + Regra de Bagehot
          </button>
        </div>
        <button type="button" className="brl-btn brl-btn--reset" onClick={handleReset}>
          Restaurar padrão
        </button>
      </div>

      <div className="brl-controls">
        <div className="brl-slider-group">
          <div className="brl-slider-head">
            <label className="brl-slider-label" htmlFor={`${uid}-f`}>
              Fração de saques em t = 1 (f)
            </label>
            <span className="brl-slider-val">{formatPt(withdrawFrac * 100, 0)}%</span>
          </div>
          <input
            id={`${uid}-f`}
            className="brl-range"
            type="range"
            min={0.05}
            max={1.0}
            step={0.01}
            value={withdrawFrac}
            onChange={(e) => setWithdrawFrac(Number(e.target.value))}
          />
          <span className="brl-slider-hint">
            Reservas líquidas cobrem até 20% sem vender ativos ilíquidos
          </span>
        </div>

        <div className="brl-slider-group">
          <div className="brl-slider-head">
            <label className="brl-slider-label" htmlFor={`${uid}-d`}>
              Desconto de liquidação antecipada (haircut)
            </label>
            <span className="brl-slider-val">{formatPt(liquidationDiscount * 100, 0)}%</span>
          </div>
          <input
            id={`${uid}-d`}
            className="brl-range"
            type="range"
            min={0.1}
            max={0.7}
            step={0.01}
            value={liquidationDiscount}
            onChange={(e) => setLiquidationDiscount(Number(e.target.value))}
          />
          <span className="brl-slider-hint">
            Cada unidade vendida em t = 1 recupera {formatPt(1 - liquidationDiscount, 2)} (vs. 1,40 em t = 2)
          </span>
        </div>
      </div>

      <div className="brl-toggles" role="group" aria-label="Salvaguardas institucionais">
        <button
          type="button"
          role="switch"
          aria-checked={depositInsurance}
          className="brl-toggle"
          onClick={() => setDepositInsurance((prev) => !prev)}
        >
          <span className="brl-toggle-text">
            <span className="brl-toggle-title">Seguro-depósito (FGC / FDIC)</span>
            <span className="brl-toggle-sub">
              Garante piso c₂ ≥ 1,10 ao depositante paciente
            </span>
          </span>
          <span className="brl-pill-switch" aria-hidden="true">
            <span className="brl-pill-thumb" />
          </span>
        </button>

        <button
          type="button"
          role="switch"
          aria-checked={lolr}
          className="brl-toggle"
          onClick={() => setLolr((prev) => !prev)}
        >
          <span className="brl-toggle-text">
            <span className="brl-toggle-title">Emprestador de última instância (Bagehot)</span>
            <span className="brl-toggle-sub">
              BC empresta contra colateral à taxa punitiva (10%), evitando deságio
            </span>
          </span>
          <span className="brl-pill-switch" aria-hidden="true">
            <span className="brl-pill-thumb" />
          </span>
        </button>
      </div>

      <div className="brl-grid">
        {/* Painel (a): Curva de pagamento esperado em t = 2 */}
        <div className="brl-panel">
          <div className="brl-panel-head">
            <span className="brl-panel-title">
              Pagamento ao depositante paciente c<sub>2</sub>(f)
            </span>
            <div className="brl-legend">
              <span className="brl-legend-item">
                <span
                  className="brl-swatch"
                  style={{
                    backgroundColor: hasProtection
                      ? 'var(--ok, #1e6647)'
                      : 'var(--chart-1, #006ba4)',
                    flexShrink: 0,
                  }}
                  aria-hidden="true"
                />
                {hasProtection ? 'Com proteção' : 'Sem proteção'}
              </span>
              {hasProtection && (
                <span className="brl-legend-item">
                  <span
                    className="brl-swatch brl-swatch--dashed"
                    style={{ flexShrink: 0 }}
                    aria-hidden="true"
                  />
                  Base sem rede
                </span>
              )}
            </div>
          </div>

          <svg
            className="brl-svg"
            viewBox={`0 0 ${svgW} ${svgH}`}
            role="img"
            aria-label={`Curva do pagamento esperado c2 ao depositante paciente em função da fração f de saques em t igual a 1. Para f igual a ${formatPt(withdrawFrac * 100, 0)} por cento, c2 vale ${formatPt(state.c2Effective, 2)}. Ponto crítico base de insolvência: ${formatPt(state.fCritBase * 100, 1)} por cento.`}
          >
            <title>Curva de pagamento esperado em t = 2 e ponto crítico de corrida bancária</title>

            {/* Zona de corrida autorrealizável (c2 < 1,00) */}
            <rect
              x={padL}
              y={yOne}
              width={plotW}
              height={svgH - padB - yOne}
              fill="var(--warn, #9e4d34)"
              fillOpacity={0.09}
            />

            {/* Grade horizontal */}
            {[0, 0.5, 1.0, 1.25].map((tick) => {
              const y = c2ToY(tick);
              const isThresh = Math.abs(tick - 1.0) < 1e-6;
              return (
                <g key={`cy-${tick}`}>
                  <line
                    x1={padL}
                    y1={y}
                    x2={svgW - padR}
                    y2={y}
                    stroke={
                      isThresh ? 'var(--warn, #9e4d34)' : 'var(--line, #dcdad2)'
                    }
                    strokeWidth={isThresh ? 1.5 : 0.9}
                    strokeDasharray={isThresh ? '5 4' : '3 3'}
                  />
                  <text
                    x={padL - 7}
                    y={y + 4}
                    textAnchor="end"
                    fontSize="10.5"
                    fontWeight={isThresh ? '700' : '400'}
                    fill={
                      isThresh ? 'var(--warn, #9e4d34)' : 'var(--muted, #555c57)'
                    }
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(tick, 2)}
                  </text>
                </g>
              );
            })}

            {/* Grade vertical */}
            {[0, 0.2, 0.4, 0.6, 0.8, 1.0].map((frac) => {
              const x = fxToX(frac);
              return (
                <g key={`cx-${frac}`}>
                  <line
                    x1={x}
                    y1={padT}
                    x2={x}
                    y2={svgH - padB}
                    stroke="var(--line, #dcdad2)"
                    strokeWidth={frac === 0 ? 1.25 : 0.85}
                  />
                  <text
                    x={x}
                    y={svgH - padB + 16}
                    textAnchor="middle"
                    fontSize="10.5"
                    fill="var(--muted, #555c57)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {Math.round(frac * 100)}%
                  </text>
                </g>
              );
            })}

            {/* Rótulos dos eixos */}
            <text
              x={padL + plotW / 2}
              y={svgH - 7}
              textAnchor="middle"
              fontSize="11"
              fontWeight="600"
              fill="var(--muted, #555c57)"
            >
              Fração de saques em t = 1 (f)
            </text>
            <text
              x={12}
              y={padT + plotH / 2}
              textAnchor="middle"
              fontSize="11"
              fontWeight="600"
              fill="var(--muted, #555c57)"
              transform={`rotate(-90 12 ${padT + plotH / 2})`}
            >
              Pagamento em t = 2
            </text>

            {/* Curva base (tracejada quando há proteção ativa) */}
            {hasProtection && (
              <path
                d={basePath}
                fill="none"
                stroke="var(--muted, #555c57)"
                strokeWidth={1.75}
                strokeDasharray="5 4"
              />
            )}

            {/* Curva efetiva */}
            <path
              d={effectivePath}
              fill="none"
              stroke={
                hasProtection ? 'var(--ok, #1e6647)' : 'var(--chart-1, #006ba4)'
              }
              strokeWidth={3}
              strokeLinecap="round"
              strokeLinejoin="round"
            />

            {/* Marcação explícita do ponto crítico f_crít */}
            {!lolr ? (
              <g>
                <line
                  x1={fCritX}
                  y1={padT}
                  x2={fCritX}
                  y2={svgH - padB}
                  stroke="var(--warn, #9e4d34)"
                  strokeWidth={1.4}
                  strokeDasharray="3 3"
                />
                <circle
                  cx={fCritX}
                  cy={yOne}
                  r={4.8}
                  fill="var(--paper, #f8f7f3)"
                  stroke="var(--warn, #9e4d34)"
                  strokeWidth={2.4}
                />
                <text
                  x={fCritLabelX}
                  y={yOne - 10}
                  textAnchor={fCritLabelAnchor}
                  fontSize="10.8"
                  fontWeight="700"
                  fill="var(--warn, #9e4d34)"
                  paintOrder="stroke"
                  stroke="var(--paper, #f8f7f3)"
                  strokeWidth={3.5}
                  strokeLinejoin="round"
                >
                  f<tspan dy="3" fontSize="8.5">crít</tspan>
                  <tspan dy="-3"> = {formatPt(state.fCritBase * 100, 1)}%</tspan>
                </text>
              </g>
            ) : (
              <g>
                <rect
                  x={padL + 8}
                  y={padT + 4}
                  width={236}
                  height={22}
                  rx={11}
                  fill="var(--ok-soft, var(--accent-soft, #e5efea))"
                  stroke="var(--ok, #1e6647)"
                  strokeWidth={1}
                />
                <text
                  x={padL + 126}
                  y={padT + 19}
                  textAnchor="middle"
                  fontSize="10.3"
                  fontWeight="700"
                  fill="var(--ok, #1e6647)"
                >
                  Bagehot elimina f<tspan dy="2.5" fontSize="8">crít</tspan>
                  <tspan dy="-2.5"> (sem venda forçada)</tspan>
                </text>
              </g>
            )}

            {/* Rótulo da zona de corrida em área limpa com caixa semitransparente */}
            <g>
              <rect
                x={runZoneBoxX}
                y={runZoneBoxY}
                width={runZoneBoxW}
                height={runZoneBoxH}
                rx={6}
                fill="var(--paper, #f8f7f3)"
                fillOpacity={0.94}
                stroke="var(--warn, #9e4d34)"
                strokeOpacity={0.45}
                strokeWidth={1}
              />
              <text
                x={runZoneBoxX + runZoneBoxW / 2}
                y={runZoneBoxY + 13}
                textAnchor="middle"
                fontSize="9.1"
                fontWeight="700"
                fill="var(--warn, #9e4d34)"
              >
                Zona de corrida (c₂ &lt; 1,00)
              </text>
              <text
                x={runZoneBoxX + runZoneBoxW / 2}
                y={runZoneBoxY + 25}
                textAnchor="middle"
                fontSize="8.5"
                fontWeight="500"
                fill="var(--warn, #9e4d34)"
              >
                melhor sacar em t = 1
              </text>
            </g>

            {/* Marcador da fração atual f */}
            <line
              x1={curX}
              y1={curY}
              x2={curX}
              y2={svgH - padB}
              stroke="var(--accent, #214c42)"
              strokeWidth={1.3}
              strokeDasharray="2 3"
            />
            <circle
              cx={curX}
              cy={curY}
              r={5.5}
              fill={
                state.c2Effective < 1.0
                  ? 'var(--warn, #9e4d34)'
                  : 'var(--ok, #1e6647)'
              }
              stroke="var(--paper, #f8f7f3)"
              strokeWidth={2}
            />
            <text
              x={withdrawFrac > 0.7 ? curX - 9 : curX + 9}
              y={curY < padT + 38 ? curY + 18 : curY - 9}
              textAnchor={withdrawFrac > 0.7 ? 'end' : 'start'}
              fontSize="10.8"
              fontWeight="700"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              fill={
                state.c2Effective < 1.0
                  ? 'var(--warn, #9e4d34)'
                  : 'var(--ok, #1e6647)'
              }
              paintOrder="stroke"
              stroke="var(--paper, #f8f7f3)"
              strokeWidth={3.5}
              strokeLinejoin="round"
            >
              c₂ = {formatPt(state.c2Effective, 2)}
            </text>
          </svg>
        </div>

        {/* Painel (b): Barras de balanço do banco em t = 1 */}
        <div className="brl-panel">
          <div className="brl-panel-head">
            <span className="brl-panel-title">Balanço do banco em t = 1 (% dos depósitos)</span>
          </div>

          <svg
            className="brl-svg"
            viewBox={`0 0 ${svgW} ${svgH}`}
            role="img"
            aria-label={`Balanço do banco em t igual a 1 em percentual dos depósitos iniciais. Reservas líquidas usadas: ${formatPt(state.reservesUsedPct, 1)}. Ativos ilíquidos liquidados: ${formatPt(state.illiquidLiquidatedPct, 1)} com perda por deságio de ${formatPt(state.fireSaleLossPct, 1)}. Linha de liquidez do Banco Central: ${formatPt(state.cbLinePct, 1)}. Patrimônio remanescente: ${formatSignedPt(state.netEquityPct, 1)}.`}
          >
            <title>Composição do balanço bancário em t = 1 e patrimônio remanescente</title>

            {/* Cabeçalho de escala 0 a 100 */}
            <text
              x={balBarX}
              y={18}
              fontSize="10"
              fill="var(--muted, #555c57)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              0
            </text>
            <text
              x={balBarX + balBarW * 0.5}
              y={18}
              textAnchor="middle"
              fontSize="10"
              fill="var(--muted, #555c57)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              50
            </text>
            <text
              x={balBarX + balBarW}
              y={18}
              textAnchor="end"
              fontSize="10"
              fill="var(--muted, #555c57)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              100
            </text>

            {/* Linha 1: Reservas líquidas */}
            <g transform="translate(0, 34)">
              <text
                x={130}
                y={13}
                textAnchor="end"
                fontSize="11.2"
                fontWeight="700"
                fill="var(--ink, #1f2421)"
              >
                Reservas líquidas
              </text>
              <text
                x={130}
                y={26}
                textAnchor="end"
                fontSize="9.8"
                fill="var(--muted, #555c57)"
              >
                restam {formatPt(state.reservesLeftPct, 1)} de 20,0
              </text>
              <rect
                x={balBarX}
                y={4}
                width={balBarW}
                height={20}
                rx={4}
                fill="var(--surface, #efede6)"
              />
              {/* Teto estrutural das reservas (20) */}
              <rect
                x={balBarX}
                y={4}
                width={balToW(20)}
                height={20}
                rx={4}
                fill="var(--chart-1, #006ba4)"
                fillOpacity={0.22}
              />
              <rect
                x={balBarX}
                y={4}
                width={Math.max(3, balToW(state.reservesUsedPct))}
                height={20}
                rx={3}
                fill="var(--chart-1, #006ba4)"
              />
              <text
                x={410}
                y={18}
                textAnchor="end"
                fontSize="11"
                fontWeight="700"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                fill="var(--chart-1, #006ba4)"
              >
                {formatPt(state.reservesUsedPct, 1)}
              </text>
            </g>

            {/* Linha 2: Ativos ilíquidos liquidados com deságio */}
            <g transform="translate(0, 92)">
              <text
                x={130}
                y={13}
                textAnchor="end"
                fontSize="11.2"
                fontWeight="700"
                fill="var(--ink, #1f2421)"
              >
                Ativos liquidados
              </text>
              <text
                x={130}
                y={26}
                textAnchor="end"
                fontSize="9.8"
                fill={
                  state.fireSaleLossPct > 0.05
                    ? 'var(--warn, #9e4d34)'
                    : 'var(--muted, #555c57)'
                }
              >
                {state.illiquidLiquidatedPct > 0.05
                  ? `caixa ${formatPt(state.fireSaleCashPct, 1)} · perda −${formatPt(state.fireSaleLossPct, 1)}`
                  : 'nenhuma venda forçada'}
              </text>
              <rect
                x={balBarX}
                y={4}
                width={balBarW}
                height={20}
                rx={4}
                fill="var(--surface, #efede6)"
              />
              {state.illiquidLiquidatedPct > 0.05 ? (
                <>
                  {/* Parcela recuperada em caixa */}
                  <rect
                    x={balBarX}
                    y={4}
                    width={Math.max(2, balToW(state.fireSaleCashPct))}
                    height={20}
                    rx={3}
                    fill="var(--chart-2, #b85000)"
                  />
                  {/* Parcela destruída pelo deságio (haircut) */}
                  <rect
                    x={balBarX + balToW(state.fireSaleCashPct)}
                    y={4}
                    width={Math.max(2, balToW(state.fireSaleLossPct))}
                    height={20}
                    rx={3}
                    fill="var(--warn, #9e4d34)"
                    fillOpacity={0.78}
                  />
                </>
              ) : (
                <circle cx={balBarX + 4} cy={14} r={3} fill="var(--muted, #555c57)" />
              )}
              <text
                x={410}
                y={18}
                textAnchor="end"
                fontSize="11"
                fontWeight="700"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                fill={
                  state.illiquidLiquidatedPct > 0.05
                    ? 'var(--warn, #9e4d34)'
                    : 'var(--muted, #555c57)'
                }
              >
                {formatPt(state.illiquidLiquidatedPct, 1)}
              </text>
            </g>

            {/* Linha 3: Linha de liquidez do Banco Central (Bagehot) */}
            <g transform="translate(0, 150)">
              <text
                x={130}
                y={13}
                textAnchor="end"
                fontSize="11.2"
                fontWeight="700"
                fill="var(--ink, #1f2421)"
              >
                Linha do BC
              </text>
              <text
                x={130}
                y={26}
                textAnchor="end"
                fontSize="9.8"
                fill="var(--muted, #555c57)"
              >
                {lolr
                  ? state.cbLinePct > 0.05
                    ? 'colateral ilíquido · 10%'
                    : 'disponível (não sacada)'
                  : 'Bagehot desativada'}
              </text>
              <rect
                x={balBarX}
                y={4}
                width={balBarW}
                height={20}
                rx={4}
                fill="var(--surface, #efede6)"
              />
              {state.cbLinePct > 0.05 ? (
                <rect
                  x={balBarX}
                  y={4}
                  width={Math.max(4, balToW(state.cbLinePct))}
                  height={20}
                  rx={3}
                  fill="var(--chart-3, #007556)"
                />
              ) : (
                <circle cx={balBarX + 4} cy={14} r={3} fill="var(--muted, #555c57)" />
              )}
              <text
                x={410}
                y={18}
                textAnchor="end"
                fontSize="11"
                fontWeight="700"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                fill={
                  state.cbLinePct > 0.05
                    ? 'var(--chart-3, #007556)'
                    : 'var(--muted, #555c57)'
                }
              >
                {formatPt(state.cbLinePct, 1)}
              </text>
            </g>

            {/* Divisória antes do patrimônio líquido divergente */}
            <line
              x1={10}
              y1={202}
              x2={410}
              y2={202}
              stroke="var(--line, #dcdad2)"
              strokeWidth={1}
            />

            {/* Linha 4: Patrimônio remanescente (divergente −50 a +50) */}
            <g transform="translate(0, 224)">
              <text
                x={balBarX}
                y={-6}
                fontSize="9.5"
                fill="var(--muted, #555c57)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                −50
              </text>
              <text
                x={eqZeroX}
                y={-6}
                textAnchor="middle"
                fontSize="9.5"
                fontWeight="700"
                fill="var(--muted, #555c57)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                0 (solvência)
              </text>
              <text
                x={balBarX + balBarW}
                y={-6}
                textAnchor="end"
                fontSize="9.5"
                fill="var(--muted, #555c57)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                +50
              </text>

              <text
                x={130}
                y={17}
                textAnchor="end"
                fontSize="11.2"
                fontWeight="700"
                fill="var(--ink, #1f2421)"
              >
                Patrimônio líquido
              </text>
              <text
                x={130}
                y={30}
                textAnchor="end"
                fontSize="9.8"
                fill={
                  state.netEquityPct < -0.05
                    ? 'var(--warn, #9e4d34)'
                    : 'var(--ok, #1e6647)'
                }
              >
                {state.netEquityPct >= -0.05
                  ? 'banco solvente'
                  : depositInsurance
                    ? 'déficit coberto pelo fundo'
                    : 'insolvente (perda ao cliente)'}
              </text>

              <rect
                x={balBarX}
                y={8}
                width={balBarW}
                height={20}
                rx={4}
                fill="var(--surface, #efede6)"
              />
              {Math.abs(state.netEquityPct) > 0.05 ? (
                <rect
                  x={eqBarX}
                  y={8}
                  width={Math.max(4, eqPx)}
                  height={20}
                  rx={3}
                  fill={
                    state.netEquityPct >= 0
                      ? 'var(--ok, #1e6647)'
                      : 'var(--warn, #9e4d34)'
                  }
                />
              ) : (
                <circle cx={eqZeroX} cy={18} r={3.5} fill="var(--muted, #555c57)" />
              )}
              <line
                x1={eqZeroX}
                y1={4}
                x2={eqZeroX}
                y2={32}
                stroke="var(--border-strong, #707772)"
                strokeWidth={1.5}
              />

              <text
                x={410}
                y={22}
                textAnchor="end"
                fontSize="11"
                fontWeight="700"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                fill={
                  state.netEquityPct < -0.05
                    ? 'var(--warn, #9e4d34)'
                    : 'var(--ok, #1e6647)'
                }
              >
                {formatSignedPt(state.netEquityPct, 1)}
              </text>
            </g>
          </svg>
        </div>
      </div>

      <div className="brl-metrics">
        <div className="brl-metric">
          <div className="brl-metric-label">
            Pagamento paciente c<sub>2</sub>(f)
          </div>
          <div
            className={`brl-metric-value ${
              state.c2Effective < 1.0 ? 'brl-metric-value--warn' : 'brl-metric-value--ok'
            }`}
          >
            {formatPt(state.c2Effective, 2)}
          </div>
          <div className="brl-metric-sub">
            {state.c2Effective >= 1.0
              ? 'Acima do saque em t = 1 (1,00)'
              : 'Abaixo de 1,00: incentiva corrida'}
          </div>
        </div>

        <div className="brl-metric">
          <div className="brl-metric-label">
            Ponto crítico f<sub>crít</sub>
          </div>
          <div
            className={`brl-metric-value ${
              lolr ? 'brl-metric-value--ok' : 'brl-metric-value--warn'
            }`}
          >
            {lolr ? 'Eliminado' : `${formatPt(state.fCritBase * 100, 1)}%`}
          </div>
          <div className="brl-metric-sub">
            {lolr
              ? 'Sem venda forçada com deságio'
              : `Falência total em ${formatPt(state.fBankruptBase * 100, 1)}%`}
          </div>
        </div>

        <div className="brl-metric">
          <div className="brl-metric-label">Perda por deságio (t = 1)</div>
          <div
            className={`brl-metric-value ${
              state.fireSaleLossPct > 0.05 ? 'brl-metric-value--warn' : 'brl-metric-value--ok'
            }`}
          >
            {formatPt(state.fireSaleLossPct, 1)}%
          </div>
          <div className="brl-metric-sub">
            {state.fireSaleLossPct > 0.05
              ? 'Valor destruído na venda forçada'
              : 'Sem destruição de ativos'}
          </div>
        </div>

        <div className="brl-metric">
          <div className="brl-metric-label">Equilíbrio resultante</div>
          <div
            className={`brl-metric-value brl-metric-value--diag ${
              state.regimeTone === 'warn'
                ? 'brl-metric-value--warn'
                : state.regimeTone === 'ok'
                  ? 'brl-metric-value--ok'
                  : ''
            }`}
          >
            {state.regimeLabel}
          </div>
          <div className="brl-metric-sub">
            {depositInsurance && state.fgcFiscalCostPct > 0.05
              ? `Custo ao fundo: ${formatPt(state.fgcFiscalCostPct, 1)}%`
              : `Patrimônio: ${formatSignedPt(state.netEquityPct, 1)}%`}
          </div>
        </div>
      </div>

      <div
        className={`brl-summary ${
          state.regimeTone === 'warn'
            ? 'brl-summary--warn'
            : state.regimeTone === 'ok'
              ? 'brl-summary--ok'
              : ''
        }`}
      >
        <strong>Diagnóstico de Diamond–Dybvig:</strong> {state.narrative}
      </div>
    </div>
  );
}

export const bankRunLiquidityLabWidget: WidgetDefinition<BankRunLiquidityProps> = {
  id: 'bank-run-liquidity-lab',
  bookSlug: 'macroeconomia-bancos-centrais',
  kind: 'interactive_lab',
  title: 'Corrida bancária (Diamond–Dybvig), deságio de liquidez, seguro-depósito e Regra de Bagehot',
  propsSchema: bankRunLiquidityPropsSchema,
  defaultProps: BANK_RUN_LIQUIDITY_DEFAULT_PROPS,
  Component: BankRunLiquidityLabComponent,
};

export default bankRunLiquidityLabWidget;
