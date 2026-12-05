import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const luEliminationPropsSchema = z
  .object({
    preset: z.enum(['padrao', 'pivoteamento', 'singular']).default('padrao'),
  })
  .strict();

export type LuEliminationProps = z.infer<typeof luEliminationPropsSchema>;

export const LU_ELIMINATION_DEFAULT_PROPS: LuEliminationProps = {
  preset: 'padrao',
};

type PresetKey = LuEliminationProps['preset'];
type Mat3 = [
  [number, number, number],
  [number, number, number],
  [number, number, number],
];
type Vec3 = [number, number, number];

interface LuPresetDef {
  id: PresetKey;
  label: string;
  shortDesc: string;
  ariaLabel: string;
  A: Mat3;
  b: Vec3;
}

const PRESETS: Record<PresetKey, LuPresetDef> = {
  padrao: {
    id: 'padrao',
    label: 'Padrão (bem-posta)',
    shortDesc: 'Pivôs inteiros positivos; solução exata x = (1; 1; 1)ᵀ',
    ariaLabel: 'Sistema 3 por 3 padrão bem-posto com pivôs não nulos',
    A: [
      [2, 1, 1],
      [4, 3, 3],
      [8, 7, 9],
    ],
    b: [4, 10, 24],
  },
  pivoteamento: {
    id: 'pivoteamento',
    label: 'Pivô 10⁻⁶ (troca crítica)',
    shortDesc: 'u₁₁ = 10⁻⁶ provoca multiplicadores ~ 10⁶ sem pivoteamento',
    ariaLabel: 'Sistema 3 por 3 com pivô inicial 10 elevado a menos 6 exigindo troca de linhas',
    A: [
      [1e-6, 1, 1],
      [1, 1, 2],
      [2, 1, 1],
    ],
    b: [2 + 1e-6, 4, 4],
  },
  singular: {
    id: 'singular',
    label: 'Singular (posto 2)',
    shortDesc: 'Linha 2 = 2 · Linha 1; revela u₃₃ = 0 e espaço-nulo não trivial',
    ariaLabel: 'Sistema 3 por 3 singular de posto 2',
    A: [
      [1, 2, 3],
      [2, 4, 6],
      [1, 3, 5],
    ],
    b: [6, 12, 9],
  },
};

const PRESET_ORDER: PresetKey[] = ['padrao', 'pivoteamento', 'singular'];

export interface LuStepSnapshot {
  stepIndex: number;
  shortTitle: string;
  badge: 'Início' | 'Permutação' | 'Eliminação' | 'Fatoração' | 'Resolução' | 'Falha';
  formula: string;
  explanation: string;
  P: Mat3;
  L: Mat3;
  U: Mat3;
  Pb: Vec3;
  y: Vec3 | null;
  x: Vec3 | null;
  pivotCell: [number, number] | null;
  eliminatedCell: [number, number] | null;
  swappedRows: [number, number] | null;
  activeMultiplier: { i: number; j: number; value: number } | null;
  failedNoPivot: boolean;
  isSingular: boolean;
}

export interface LuSimulationResult {
  steps: LuStepSnapshot[];
  finalP: Mat3;
  finalL: Mat3;
  finalU: Mat3;
  reconErrorFrob: number;
  maxAbsMultiplier: number;
  numericRank: number;
  residualNorm: number | null;
  failedNoPivot: boolean;
  isSingular: boolean;
  swapsCount: number;
}

function cloneMat3(m: Mat3): Mat3 {
  return [
    [m[0][0], m[0][1], m[0][2]],
    [m[1][0], m[1][1], m[1][2]],
    [m[2][0], m[2][1], m[2][2]],
  ];
}

function eye3(): Mat3 {
  return [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
}

function matMul3(X: Mat3, Y: Mat3): Mat3 {
  const out: Mat3 = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let i = 0; i < 3; i += 1) {
    for (let j = 0; j < 3; j += 1) {
      let s = 0;
      for (let k = 0; k < 3; k += 1) {
        s += X[i][k] * Y[k][j];
      }
      out[i][j] = s;
    }
  }
  return out;
}

function matVec3(M: Mat3, v: Vec3): Vec3 {
  return [
    M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2],
    M[1][0] * v[0] + M[1][1] * v[1] + M[1][2] * v[2],
    M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2],
  ];
}

function frobDiff3(X: Mat3, Y: Mat3): number {
  let s = 0;
  for (let i = 0; i < 3; i += 1) {
    for (let j = 0; j < 3; j += 1) {
      const d = X[i][j] - Y[i][j];
      s += d * d;
    }
  }
  return Math.sqrt(s);
}

const SUPERSCRIPT_DIGITS: Record<string, string> = {
  '0': '⁰',
  '1': '¹',
  '2': '²',
  '3': '³',
  '4': '⁴',
  '5': '⁵',
  '6': '⁶',
  '7': '⁷',
  '8': '⁸',
  '9': '⁹',
  '-': '⁻',
};

function toSuperscript(n: number): string {
  return String(n)
    .split('')
    .map((ch) => SUPERSCRIPT_DIGITS[ch] ?? ch)
    .join('');
}

function formatPt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return '—';
  const safe = Math.abs(value) < 1e-14 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatSciPt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return '—';
  if (Math.abs(value) === 0) return '0,00';
  const absVal = Math.abs(value);
  if (absVal >= 1e-3 && absVal < 1e4) {
    return formatPt(value, digits);
  }
  const exp = Math.floor(Math.log10(absVal));
  const mant = value / Math.pow(10, exp);
  return `${mant.toFixed(digits).replace('.', ',')} × 10${toSuperscript(exp)}`;
}

function formatEntryPt(value: number): string {
  if (!Number.isFinite(value)) return '—';
  const absVal = Math.abs(value);
  if (absVal < 1e-13) return '0';
  if (absVal >= 1e4 || (absVal > 0 && absVal < 1e-3)) {
    const exp = Math.floor(Math.log10(absVal));
    const mant = value / Math.pow(10, exp);
    if (Math.abs(Math.abs(mant) - 1) < 1e-2) {
      return `${mant < 0 ? '−' : ''}10${toSuperscript(exp)}`;
    }
    return `${mant.toFixed(1).replace('.', ',')}·10${toSuperscript(exp)}`;
  }
  if (Math.abs(value - Math.round(value)) < 1e-9) {
    return String(Math.round(value)).replace('-', '−');
  }
  return value.toFixed(2).replace('.', ',').replace('-', '−');
}

const SUBSCRIPTS = ['₁', '₂', '₃'] as const;

export function runLuSimulation(A: Mat3, b: Vec3, partialPivoting: boolean): LuSimulationResult {
  const P = eye3();
  const L = eye3();
  const U = cloneMat3(A);
  const steps: LuStepSnapshot[] = [];
  let maxAbsMultiplier = 0;
  let swapsCount = 0;
  let failedNoPivot = false;

  steps.push({
    stepIndex: 0,
    shortTitle: 'Estado inicial',
    badge: 'Início',
    formula: 'P = I₃,  L = I₃,  U = A',
    explanation: partialPivoting
      ? 'Inicializamos P = I₃, L = I₃ e U = A. Com pivoteamento parcial ligado, em cada coluna escolhemos o pivô de maior módulo abaixo ou na diagonal.'
      : 'Inicializamos P = I₃, L = I₃ e U = A. Com pivoteamento parcial desligado, usamos sempre a entrada diagonal uₖₖ sem trocar linhas.',
    P: cloneMat3(P),
    L: cloneMat3(L),
    U: cloneMat3(U),
    Pb: matVec3(P, b),
    y: null,
    x: null,
    pivotCell: [0, 0],
    eliminatedCell: null,
    swappedRows: null,
    activeMultiplier: null,
    failedNoPivot: false,
    isSingular: false,
  });

  const ZERO_TOL = 1e-13;

  for (let k = 0; k < 2; k += 1) {
    if (partialPivoting) {
      let bestRow = k;
      let bestAbs = Math.abs(U[k][k]);
      for (let r = k + 1; r < 3; r += 1) {
        if (Math.abs(U[r][k]) > bestAbs) {
          bestAbs = Math.abs(U[r][k]);
          bestRow = r;
        }
      }
      if (bestRow !== k && bestAbs > ZERO_TOL) {
        // Troca linhas k e bestRow em U, P e parte já preenchida de L (colunas < k)
        const tmpU = U[k];
        U[k] = U[bestRow];
        U[bestRow] = tmpU;

        const tmpP = P[k];
        P[k] = P[bestRow];
        P[bestRow] = tmpP;

        for (let c = 0; c < k; c += 1) {
          const tmpL = L[k][c];
          L[k][c] = L[bestRow][c];
          L[bestRow][c] = tmpL;
        }
        swapsCount += 1;

        steps.push({
          stepIndex: steps.length,
          shortTitle: `Troca L${SUBSCRIPTS[k]} ↔ L${SUBSCRIPTS[bestRow]}`,
          badge: 'Permutação',
          formula: `L${SUBSCRIPTS[k]} ↔ L${SUBSCRIPTS[bestRow]}  (pivô u${SUBSCRIPTS[k]}${SUBSCRIPTS[k]} = ${formatEntryPt(U[k][k])})`,
          explanation: `Na coluna ${k + 1}, o maior candidato em módulo está na linha ${bestRow + 1} (${formatEntryPt(U[k][k])}). Trocamos as linhas ${k + 1} e ${bestRow + 1} em U, P e nos multiplicadores já gravados em L, garantindo |ℓᵢⱼ| ≤ 1.`,
          P: cloneMat3(P),
          L: cloneMat3(L),
          U: cloneMat3(U),
          Pb: matVec3(P, b),
          y: null,
          x: null,
          pivotCell: [k, k],
          eliminatedCell: null,
          swappedRows: [k, bestRow],
          activeMultiplier: null,
          failedNoPivot: false,
          isSingular: false,
        });
      }
    }

    const pivot = U[k][k];
    if (Math.abs(pivot) <= ZERO_TOL) {
      let hasNonZeroBelow = false;
      for (let r = k + 1; r < 3; r += 1) {
        if (Math.abs(U[r][k]) > ZERO_TOL) {
          hasNonZeroBelow = true;
        }
      }
      if (!partialPivoting && hasNonZeroBelow) {
        failedNoPivot = true;
        steps.push({
          stepIndex: steps.length,
          shortTitle: `Pivô nulo u${SUBSCRIPTS[k]}${SUBSCRIPTS[k]} = 0`,
          badge: 'Falha',
          formula: `u${SUBSCRIPTS[k]}${SUBSCRIPTS[k]} = 0  ⇒  divisão impossível sem troca de linhas`,
          explanation: `A entrada diagonal u${SUBSCRIPTS[k]}${SUBSCRIPTS[k]} zerou, mas há entrada não nula abaixo na coluna ${k + 1}. Sem pivoteamento parcial, a fatoração A = LU simples falha — ligue o pivoteamento para trocar linhas.`,
          P: cloneMat3(P),
          L: cloneMat3(L),
          U: cloneMat3(U),
          Pb: matVec3(P, b),
          y: null,
          x: null,
          pivotCell: [k, k],
          eliminatedCell: null,
          swappedRows: null,
          activeMultiplier: null,
          failedNoPivot: true,
          isSingular: true,
        });
        break;
      }
      continue;
    }

    for (let i = k + 1; i < 3; i += 1) {
      const mult = U[i][k] / pivot;
      L[i][k] = mult;
      if (Math.abs(mult) > maxAbsMultiplier) {
        maxAbsMultiplier = Math.abs(mult);
      }
      U[i][k] = 0;
      for (let j = k + 1; j < 3; j += 1) {
        U[i][j] -= mult * U[k][j];
      }

      const multStr = formatEntryPt(mult);
      steps.push({
        stepIndex: steps.length,
        shortTitle: `Zera u${SUBSCRIPTS[i]}${SUBSCRIPTS[k]}`,
        badge: 'Eliminação',
        formula: `ℓ${SUBSCRIPTS[i]}${SUBSCRIPTS[k]} = ${multStr};   L${SUBSCRIPTS[i]} ← L${SUBSCRIPTS[i]} − (${multStr})·L${SUBSCRIPTS[k]}`,
        explanation:
          Math.abs(mult) > 100
            ? `Eliminamos a entrada (${i + 1}, ${k + 1}) dividindo pelo pivô minúsculo u${SUBSCRIPTS[k]}${SUBSCRIPTS[k]} = ${formatEntryPt(pivot)}. O multiplicador gigante ℓ${SUBSCRIPTS[i]}${SUBSCRIPTS[k]} = ${multStr} amplifica erros de arredondamento nas demais entradas de U.`
            : `Usamos o pivô u${SUBSCRIPTS[k]}${SUBSCRIPTS[k]} = ${formatEntryPt(pivot)} para zerar a entrada (${i + 1}, ${k + 1}). O multiplicador ℓ${SUBSCRIPTS[i]}${SUBSCRIPTS[k]} = ${multStr} é armazenado na posição correspondente de L.`,
        P: cloneMat3(P),
        L: cloneMat3(L),
        U: cloneMat3(U),
        Pb: matVec3(P, b),
        y: null,
        x: null,
        pivotCell: [k, k],
        eliminatedCell: [i, k],
        swappedRows: null,
        activeMultiplier: { i, j: k, value: mult },
        failedNoPivot: false,
        isSingular: false,
      });
    }
  }

  let numericRank = 0;
  for (let r = 0; r < 3; r += 1) {
    const rowNorm = Math.hypot(U[r][0], U[r][1], U[r][2]);
    if (rowNorm > 1e-10 && Math.abs(U[r][r]) > 1e-10) {
      numericRank += 1;
    }
  }
  const isSingular = failedNoPivot || Math.abs(U[2][2]) <= 1e-10 || numericRank < 3;
  const PbFinal = matVec3(P, b);
  const PA = matMul3(P, A);
  const LU = matMul3(L, U);
  const reconErrorFrob = frobDiff3(PA, LU);

  if (!failedNoPivot) {
    steps.push({
      stepIndex: steps.length,
      shortTitle: isSingular ? 'Fatoração (singular)' : 'Fatoração PA = LU',
      badge: 'Fatoração',
      formula: isSingular
        ? `PA = LU concluída com u₃₃ = 0  (posto = ${numericRank})`
        : `PA = LU concluída  (‖PA − LU‖_F = ${formatSciPt(reconErrorFrob, 2)})`,
      explanation: isSingular
        ? `A eliminação produz uma matriz triangular superior U com último pivô u₃₃ = 0, revelando que A é singular (posto ${numericRank} < 3). Mesmo assim, a identidade PA = LU permanece válida.`
        : `Todas as entradas abaixo da diagonal de U foram zeradas. A fatoração PA = LU está pronta: L guarda os multiplicadores e U é triangular superior invertível.`,
      P: cloneMat3(P),
      L: cloneMat3(L),
      U: cloneMat3(U),
      Pb: PbFinal,
      y: null,
      x: null,
      pivotCell: [2, 2],
      eliminatedCell: null,
      swappedRows: null,
      activeMultiplier: null,
      failedNoPivot: false,
      isSingular,
    });

    // Substituição progressiva Ly = Pb
    const y: Vec3 = [0, 0, 0];
    y[0] = PbFinal[0];
    y[1] = PbFinal[1] - L[1][0] * y[0];
    y[2] = PbFinal[2] - L[2][0] * y[0] - L[2][1] * y[1];

    if (!isSingular) {
      // Substituição retroativa Ux = y
      const x: Vec3 = [0, 0, 0];
      x[2] = y[2] / U[2][2];
      x[1] = (y[1] - U[1][2] * x[2]) / U[1][1];
      x[0] = (y[0] - U[0][1] * x[1] - U[0][2] * x[2]) / U[0][0];

      const Ax = matVec3(A, x);
      const residualNorm = Math.hypot(Ax[0] - b[0], Ax[1] - b[1], Ax[2] - b[2]);

      steps.push({
        stepIndex: steps.length,
        shortTitle: 'Substituição retroativa',
        badge: 'Resolução',
        formula: `Ly = Pb  →  Ux = y  ⇒  x̂ = (${formatPt(x[0], 3)}; ${formatPt(x[1], 3)}; ${formatPt(x[2], 3)})ᵀ`,
        explanation: `Resolvemos primeiro o sistema triangular inferior Ly = Pb por substituição progressiva e, em seguida, o sistema triangular superior Ux = y por substituição retroativa. O resíduo final é ‖Ax̂ − b‖₂ = ${formatSciPt(residualNorm, 2)}.`,
        P: cloneMat3(P),
        L: cloneMat3(L),
        U: cloneMat3(U),
        Pb: PbFinal,
        y,
        x,
        pivotCell: null,
        eliminatedCell: null,
        swappedRows: null,
        activeMultiplier: null,
        failedNoPivot: false,
        isSingular: false,
      });

      return {
        steps,
        finalP: P,
        finalL: L,
        finalU: U,
        reconErrorFrob,
        maxAbsMultiplier,
        numericRank,
        residualNorm,
        failedNoPivot: false,
        isSingular: false,
        swapsCount,
      };
    }

    steps.push({
      stepIndex: steps.length,
      shortTitle: 'Análise de singularidade',
      badge: 'Resolução',
      formula: `Ly = Pb ⇒ y₃ = ${formatPt(y[2], 2)},  equação final: 0·x₃ = ${formatPt(y[2], 2)}`,
      explanation:
        Math.abs(y[2]) < 1e-10
          ? `Na substituição progressiva obtemos y = (${formatPt(y[0], 2)}; ${formatPt(y[1], 2)}; 0,00)ᵀ. A última linha de Ux = y é 0·x₃ = 0: o sistema é compatível indeterminado com variável livre x₃ = t (ex.: x = (t; 3 − 2t; t)ᵀ).`
          : `Na substituição progressiva obtemos y₃ = ${formatPt(y[2], 2)} ≠ 0 enquanto a última linha de U é nula: o sistema é incompatível (sem solução).`,
      P: cloneMat3(P),
      L: cloneMat3(L),
      U: cloneMat3(U),
      Pb: PbFinal,
      y,
      x: null,
      pivotCell: [2, 2],
      eliminatedCell: null,
      swappedRows: null,
      activeMultiplier: null,
      failedNoPivot: false,
      isSingular: true,
    });
  }

  return {
    steps,
    finalP: P,
    finalL: L,
    finalU: U,
    reconErrorFrob,
    maxAbsMultiplier,
    numericRank,
    residualNorm: null,
    failedNoPivot,
    isSingular,
    swapsCount,
  };
}

function LuEliminationLabComponent(props: LuEliminationProps) {
  const uid = useId();
  const [presetKey, setPresetKey] = useState<PresetKey>(props.preset);
  const [partialPivoting, setPartialPivoting] = useState<boolean>(true);
  const [stepIdx, setStepIdx] = useState<number>(0);

  useEffect(() => {
    setPresetKey(props.preset);
    setStepIdx(0);
  }, [props.preset]);

  const preset = PRESETS[presetKey];

  const sim = useMemo(
    () => runLuSimulation(preset.A, preset.b, partialPivoting),
    [preset, partialPivoting],
  );

  // Comparativo paralelo com e sem pivoteamento para o gráfico de diagnóstico
  const compWith = useMemo(() => runLuSimulation(preset.A, preset.b, true), [preset]);
  const compWithout = useMemo(() => runLuSimulation(preset.A, preset.b, false), [preset]);

  const safeStepIdx = Math.min(stepIdx, sim.steps.length - 1);
  const currentStep = sim.steps[safeStepIdx];

  const handleSelectPreset = (key: PresetKey) => {
    setPresetKey(key);
    setStepIdx(0);
  };

  const handleTogglePivoting = () => {
    setPartialPivoting((prev) => !prev);
    setStepIdx(0);
  };

  const handleReset = () => {
    setPresetKey(props.preset);
    setPartialPivoting(true);
    setStepIdx(0);
  };

  // Barras comparativas em escala logarítmica para max|ℓᵢⱼ| e ‖PA − LU‖_F
  const barChartWidth = 520;
  const barChartHeight = 132;

  const logScaleBar = (val: number, minExp: number, maxExp: number, maxPx: number): number => {
    const clamped = Math.max(Math.pow(10, minExp), Math.min(Math.pow(10, maxExp), val));
    const t = (Math.log10(clamped) - minExp) / (maxExp - minExp);
    return Math.max(4, t * maxPx);
  };

  const errWith = Math.max(compWith.reconErrorFrob, 1e-17);
  const errWithout = compWithout.failedNoPivot ? 1 : Math.max(compWithout.reconErrorFrob, 1e-17);
  const maxBarPx = 225;

  return (
    <div
      className="lul-root"
      role="region"
      aria-label="Laboratório interativo de eliminação gaussiana 3 por 3 e fatoração PA igual a LU"
    >
      <style>{`
        .lul-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .lul-root sub,
        .lul-root sup {
          line-height: 0;
          font-size: 0.72em;
        }
        .lul-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .lul-presets,
        .lul-actions {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .lul-btn {
          min-height: 36px;
          padding: 0.32rem 0.68rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.78rem;
          font-weight: 500;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .lul-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .lul-btn:hover:not(:disabled) {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .lul-btn:disabled {
          opacity: 0.42;
          cursor: not-allowed;
        }
        .lul-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .lul-btn[data-warn="true"] {
          background: var(--warn-soft, var(--surface));
          color: var(--warn);
          border-color: var(--warn);
        }
        .lul-btn:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .lul-stepper {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding: 0.65rem 0;
          border-bottom: 1px solid var(--line);
        }
        .lul-step-pills {
          display: flex;
          flex-wrap: wrap;
          gap: 0.3rem;
          align-items: center;
        }
        .lul-pill-btn {
          min-width: 32px;
          min-height: 32px;
          padding: 0.2rem 0.5rem;
          border-radius: 999px;
          border: 1px solid var(--border-strong);
          background: var(--surface);
          color: var(--ink);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 600;
          cursor: pointer;
        }
        .lul-pill-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .lul-pill-btn:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .lul-step-card {
          margin: 0.7rem 0;
          padding: 0.7rem 0.85rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          border-left: 3.5px solid var(--accent);
          display: flex;
          flex-direction: column;
          gap: 0.35rem;
        }
        .lul-step-card--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .lul-step-head {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.45rem;
        }
        .lul-badge {
          font-size: 0.7rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
          padding: 0.14rem 0.48rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
        }
        .lul-badge--warn {
          background: var(--paper);
          color: var(--warn);
          border: 1px solid var(--warn);
        }
        .lul-badge--ok {
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ok);
        }
        .lul-step-title {
          font-size: 0.86rem;
          font-weight: 700;
          color: var(--ink);
        }
        .lul-step-formula {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--ink);
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 6px;
          padding: 0.3rem 0.55rem;
          overflow-x: auto;
          max-width: 100%;
        }
        .lul-step-desc {
          font-size: 0.81rem;
          line-height: 1.48;
          color: var(--muted);
          margin: 0;
        }
        .lul-matrices-grid {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.65rem;
          padding-bottom: 0.75rem;
          border-bottom: 1px solid var(--line);
        }
        .lul-mat-card {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 10px;
          padding: 0.6rem 0.65rem;
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          min-width: 0;
        }
        .lul-mat-head {
          display: flex;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .lul-mat-name {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .lul-mat-sub {
          font-size: 0.7rem;
          color: var(--muted);
        }
        .lul-bracket-wrap {
          display: flex;
          justify-content: center;
          overflow-x: auto;
          max-width: 100%;
        }
        .lul-mat3 {
          display: grid;
          grid-template-columns: repeat(3, minmax(2.45rem, 1fr));
          gap: 0.22rem;
          padding: 0.28rem 0.4rem;
          border-left: 2px solid var(--border-strong);
          border-right: 2px solid var(--border-strong);
          border-radius: 4px;
          background: var(--paper);
          width: 100%;
          box-sizing: border-box;
        }
        .lul-cell {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          text-align: center;
          padding: 0.24rem 0.14rem;
          border-radius: 4px;
          color: var(--ink);
          border: 1px solid transparent;
          white-space: nowrap;
        }
        .lul-cell--zero {
          color: var(--muted);
          opacity: 0.7;
        }
        .lul-cell--pivot {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--accent);
          font-weight: 700;
        }
        .lul-cell--pivot-zero {
          background: var(--warn-soft, var(--surface));
          border-color: var(--warn);
          color: var(--warn);
          font-weight: 700;
        }
        .lul-cell--elim {
          background: color-mix(in srgb, var(--chart-2, #b85000) 15%, var(--paper));
          border-color: var(--chart-2, #b85000);
          color: var(--chart-2, #b85000);
          font-weight: 700;
        }
        .lul-cell--mult {
          background: color-mix(in srgb, var(--chart-1, #006ba4) 14%, var(--paper));
          border-color: var(--chart-1, #006ba4);
          color: var(--chart-1, #006ba4);
          font-weight: 700;
        }
        .lul-cell--swap {
          background: color-mix(in srgb, var(--chart-3, #007556) 13%, var(--paper));
        }
        .lul-vecs {
          display: flex;
          flex-wrap: wrap;
          justify-content: center;
          gap: 0.45rem;
        }
        .lul-vec-col {
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 0.2rem;
        }
        .lul-vec-label {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.71rem;
          font-weight: 700;
          color: var(--muted);
        }
        .lul-vec3 {
          display: grid;
          grid-template-columns: minmax(2.8rem, auto);
          gap: 0.2rem;
          padding: 0.24rem 0.35rem;
          border-left: 2px solid var(--border-strong);
          border-right: 2px solid var(--border-strong);
          border-radius: 4px;
          background: var(--paper);
        }
        .lul-diag-card {
          margin-top: 0.7rem;
          padding: 0.65rem 0.75rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
        }
        .lul-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .lul-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.85rem;
          font-size: 0.73rem;
          color: var(--muted);
        }
        .lul-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .lul-swatch {
          flex-shrink: 0;
          min-width: 18px;
          width: 18px;
          height: 10px;
          border-radius: 3px;
          display: inline-block;
        }
        .lul-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding-top: 0.7rem;
          gap: 0.5rem 0;
        }
        .lul-metric {
          padding: 0 0.65rem;
          min-width: 0;
        }
        .lul-metric:first-child { padding-left: 0; }
        .lul-metric:last-child { padding-right: 0; }
        .lul-metric + .lul-metric { border-left: 1px solid var(--line); }
        .lul-metric-label {
          font-size: 0.72rem;
          font-weight: 500;
          color: var(--muted);
          margin-bottom: 0.12rem;
        }
        .lul-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.94rem;
          font-weight: 700;
          color: var(--ink);
          word-break: break-word;
        }
        .lul-metric-value--ok { color: var(--ok); }
        .lul-metric-value--warn { color: var(--warn); }
        .lul-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.1rem;
        }
        @media (max-width: 860px) {
          .lul-matrices-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
        }
        @media (max-width: 560px) {
          .lul-matrices-grid {
            grid-template-columns: 1fr;
          }
          .lul-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .lul-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
        }
        @media (max-width: 480px) {
          .lul-btn,
          .lul-pill-btn {
            min-height: 44px;
          }
        }
      `}</style>

      {/* Cabeçalho: presets e toggle de pivoteamento */}
      <div className="lul-header">
        <div className="lul-presets" role="group" aria-label="Sistemas lineares pré-definidos">
          {PRESET_ORDER.map((key) => (
            <button
              key={key}
              type="button"
              className="lul-btn"
              data-active={presetKey === key}
              aria-label={PRESETS[key].ariaLabel}
              onClick={() => handleSelectPreset(key)}
            >
              {PRESETS[key].label}
            </button>
          ))}
        </div>
        <div className="lul-actions">
          <button
            type="button"
            className="lul-btn"
            data-active={partialPivoting}
            data-warn={!partialPivoting}
            aria-pressed={partialPivoting}
            aria-label="Alternar pivoteamento parcial na eliminação gaussiana"
            onClick={handleTogglePivoting}
          >
            Pivoteamento parcial: {partialPivoting ? 'Ligado' : 'Desligado'}
          </button>
          <button type="button" className="lul-btn lul-btn--reset" onClick={handleReset}>
            Resetar
          </button>
        </div>
      </div>

      {/* Navegação passo a passo */}
      <div className="lul-stepper">
        <div className="lul-actions">
          <button
            type="button"
            className="lul-btn"
            disabled={safeStepIdx === 0}
            aria-label="Voltar ao passo anterior da eliminação"
            onClick={() => setStepIdx((s) => Math.max(0, s - 1))}
          >
            ← Anterior
          </button>
          <button
            type="button"
            className="lul-btn"
            disabled={safeStepIdx >= sim.steps.length - 1}
            aria-label="Avançar para o próximo passo da eliminação"
            onClick={() => setStepIdx((s) => Math.min(sim.steps.length - 1, s + 1))}
          >
            Próximo →
          </button>
        </div>

        <div className="lul-step-pills" role="group" aria-label="Passos da eliminação gaussiana">
          {sim.steps.map((st) => (
            <button
              key={st.stepIndex}
              type="button"
              className="lul-pill-btn"
              data-active={st.stepIndex === safeStepIdx}
              aria-label={`Passo ${st.stepIndex}: ${st.shortTitle}`}
              aria-current={st.stepIndex === safeStepIdx ? 'step' : undefined}
              onClick={() => setStepIdx(st.stepIndex)}
            >
              {st.stepIndex}
            </button>
          ))}
        </div>
      </div>

      {/* Explicação do passo ativo */}
      <div
        className={`lul-step-card ${currentStep.failedNoPivot || currentStep.isSingular ? 'lul-step-card--warn' : ''}`}
        aria-live="polite"
      >
        <div className="lul-step-head">
          <span
            className={`lul-badge ${
              currentStep.badge === 'Falha'
                ? 'lul-badge--warn'
                : currentStep.badge === 'Resolução' && !currentStep.isSingular
                  ? 'lul-badge--ok'
                  : ''
            }`}
          >
            Passo {currentStep.stepIndex}/{sim.steps.length - 1} · {currentStep.badge}
          </span>
          <span className="lul-step-title">{currentStep.shortTitle}</span>
        </div>
        <div className="lul-step-formula">
          {currentStep.formula.includes('‖PA − LU‖_F')
            ? currentStep.formula.split('‖PA − LU‖_F').map((part, idx, arr) => (
                <span key={idx}>
                  {part}
                  {idx < arr.length - 1 && (
                    <>
                      ‖PA − LU‖<sub>F</sub>
                    </>
                  )}
                </span>
              ))
            : currentStep.formula}
        </div>
        <p className="lul-step-desc">{currentStep.explanation}</p>
      </div>

      {/* Grade de matrizes P, L, U e vetores Pb, y, x */}
      <div className="lul-matrices-grid">
        {/* Matriz P */}
        <div className="lul-mat-card">
          <div className="lul-mat-head">
            <span className="lul-mat-name">Permutação P</span>
            <span className="lul-mat-sub">{sim.swapsCount} troca(s)</span>
          </div>
          <div className="lul-bracket-wrap">
            <div className="lul-mat3" role="table" aria-label="Matriz de permutação P">
              {currentStep.P.map((row, r) =>
                row.map((val, c) => {
                  const isSwapped =
                    currentStep.swappedRows !== null &&
                    (r === currentStep.swappedRows[0] || r === currentStep.swappedRows[1]);
                  return (
                    <span
                      key={`p-${r}-${c}`}
                      className={`lul-cell ${val === 0 ? 'lul-cell--zero' : ''} ${isSwapped ? 'lul-cell--swap' : ''}`}
                    >
                      {formatEntryPt(val)}
                    </span>
                  );
                }),
              )}
            </div>
          </div>
        </div>

        {/* Matriz L */}
        <div className="lul-mat-card">
          <div className="lul-mat-head">
            <span className="lul-mat-name">Fator L</span>
            <span className="lul-mat-sub">multiplicadores ℓᵢⱼ</span>
          </div>
          <div className="lul-bracket-wrap">
            <div className="lul-mat3" role="table" aria-label="Matriz triangular inferior L">
              {currentStep.L.map((row, r) =>
                row.map((val, c) => {
                  const isActiveMult =
                    currentStep.activeMultiplier !== null &&
                    currentStep.activeMultiplier.i === r &&
                    currentStep.activeMultiplier.j === c;
                  const isStoredMult = r > c && Math.abs(val) > 1e-13;
                  return (
                    <span
                      key={`l-${r}-${c}`}
                      className={`lul-cell ${Math.abs(val) < 1e-13 ? 'lul-cell--zero' : ''} ${
                        isActiveMult ? 'lul-cell--mult' : ''
                      }`}
                      style={
                        isStoredMult && !isActiveMult
                          ? { color: 'var(--chart-1, #006ba4)', fontWeight: 600 }
                          : undefined
                      }
                    >
                      {formatEntryPt(val)}
                    </span>
                  );
                }),
              )}
            </div>
          </div>
        </div>

        {/* Matriz U */}
        <div className="lul-mat-card">
          <div className="lul-mat-head">
            <span className="lul-mat-name">Fator U</span>
            <span className="lul-mat-sub">triangular superior</span>
          </div>
          <div className="lul-bracket-wrap">
            <div className="lul-mat3" role="table" aria-label="Matriz triangular superior U">
              {currentStep.U.map((row, r) =>
                row.map((val, c) => {
                  const isPivot =
                    currentStep.pivotCell !== null &&
                    currentStep.pivotCell[0] === r &&
                    currentStep.pivotCell[1] === c;
                  const isElim =
                    currentStep.eliminatedCell !== null &&
                    currentStep.eliminatedCell[0] === r &&
                    currentStep.eliminatedCell[1] === c;
                  const isSwapped =
                    currentStep.swappedRows !== null &&
                    (r === currentStep.swappedRows[0] || r === currentStep.swappedRows[1]);
                  const pivotZero = isPivot && Math.abs(val) < 1e-10;
                  return (
                    <span
                      key={`u-${r}-${c}`}
                      className={`lul-cell ${Math.abs(val) < 1e-13 && !isElim && !pivotZero ? 'lul-cell--zero' : ''} ${
                        pivotZero
                          ? 'lul-cell--pivot-zero'
                          : isPivot
                            ? 'lul-cell--pivot'
                            : isElim
                              ? 'lul-cell--elim'
                              : isSwapped
                                ? 'lul-cell--swap'
                                : ''
                      }`}
                    >
                      {formatEntryPt(val)}
                    </span>
                  );
                }),
              )}
            </div>
          </div>
        </div>

        {/* Vetores Pb, y, x */}
        <div className="lul-mat-card">
          <div className="lul-mat-head">
            <span className="lul-mat-name">Sistema Ax = b</span>
            <span className="lul-mat-sub">Pb → y → x̂</span>
          </div>
          <div className="lul-vecs">
            <div className="lul-vec-col">
              <span className="lul-vec-label">Pb</span>
              <div className="lul-vec3">
                {currentStep.Pb.map((val, idx) => (
                  <span key={`pb-${idx}`} className="lul-cell">
                    {formatEntryPt(val)}
                  </span>
                ))}
              </div>
            </div>
            {currentStep.y && (
              <div className="lul-vec-col">
                <span className="lul-vec-label">y</span>
                <div className="lul-vec3">
                  {currentStep.y.map((val, idx) => (
                    <span key={`y-${idx}`} className="lul-cell" style={{ color: 'var(--chart-1, #006ba4)', fontWeight: 600 }}>
                      {formatEntryPt(val)}
                    </span>
                  ))}
                </div>
              </div>
            )}
            {currentStep.x && (
              <div className="lul-vec-col">
                <span className="lul-vec-label">x̂</span>
                <div className="lul-vec3">
                  {currentStep.x.map((val, idx) => (
                    <span key={`x-${idx}`} className="lul-cell" style={{ color: 'var(--ok)', fontWeight: 700 }}>
                      {formatPt(val, 3)}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Diagnóstico visual comparativo em escala logarítmica */}
      <div className="lul-diag-card">
        <div className="lul-mat-head">
          <span className="lul-mat-name">
            Impacto do pivoteamento parcial em ‖PA − LU‖<sub>F</sub> (escala log₁₀)
          </span>
          <span className="lul-mat-sub">{preset.shortDesc}</span>
        </div>

        <svg
          className="lul-svg"
          viewBox={`0 0 ${barChartWidth} ${barChartHeight}`}
          role="img"
          aria-label={`Comparação de erro de reconstrução PA menos LU: com pivoteamento parcial ${formatSciPt(compWith.reconErrorFrob, 2)}, sem pivoteamento ${compWithout.failedNoPivot ? 'falha por pivô nulo' : formatSciPt(compWithout.reconErrorFrob, 2)}`}
        >
          {/* Grade vertical de referência logarítmica: 10^-16, 10^-12, 10^-8, 10^-4, 10^0 */}
          {[-16, -12, -8, -4, 0].map((exp) => {
            const xPos = 152 + ((exp - -17) / (0 - -17)) * maxBarPx;
            return (
              <g key={`grid-${exp}`}>
                <line
                  x1={xPos}
                  y1={16}
                  x2={xPos}
                  y2={106}
                  stroke="var(--line)"
                  strokeWidth="1"
                  strokeDasharray={exp === -16 ? '3 3' : undefined}
                />
                <text
                  x={xPos}
                  y={122}
                  textAnchor="middle"
                  fontSize="9.5"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  10{toSuperscript(exp)}
                </text>
              </g>
            );
          })}

          {/* Barra 1: Com pivoteamento parcial */}
          <text
            x={142}
            y={44}
            textAnchor="end"
            fontSize="11"
            fontWeight="600"
            fill="var(--ink)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Com pivoteamento
          </text>
          <rect
            x={152}
            y={28}
            width={logScaleBar(errWith, -17, 0, maxBarPx)}
            height={24}
            rx={4}
            fill="var(--chart-3, #007556)"
            opacity={partialPivoting ? 0.92 : 0.45}
          />
          <text
            x={152 + logScaleBar(errWith, -17, 0, maxBarPx) + 8}
            y={44}
            fontSize="10.5"
            fontWeight="700"
            fill="var(--chart-3, #007556)"
            stroke="var(--paper)"
            strokeWidth={3.5}
            strokeLinejoin="round"
            paintOrder="stroke"
            fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
          >
            {formatSciPt(compWith.reconErrorFrob, 2)} (max|ℓ|={formatEntryPt(compWith.maxAbsMultiplier)})
          </text>

          {/* Barra 2: Sem pivoteamento */}
          <text
            x={142}
            y={86}
            textAnchor="end"
            fontSize="11"
            fontWeight="600"
            fill="var(--ink)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Sem pivoteamento
          </text>
          <rect
            x={152}
            y={70}
            width={logScaleBar(errWithout, -17, 0, maxBarPx)}
            height={24}
            rx={4}
            fill={compWithout.failedNoPivot || compWithout.reconErrorFrob > 1e-12 ? 'var(--chart-2, #b85000)' : 'var(--chart-1, #006ba4)'}
            opacity={!partialPivoting ? 0.92 : 0.45}
          />
          <text
            x={
              Math.min(
                barChartWidth - 12,
                152 + logScaleBar(errWithout, -17, 0, maxBarPx) + (compWithout.failedNoPivot ? -6 : 8),
              )
            }
            y={86}
            textAnchor={compWithout.failedNoPivot ? 'end' : 'start'}
            fontSize="10.5"
            fontWeight="700"
            fill={compWithout.failedNoPivot ? 'var(--paper)' : 'var(--chart-2, #b85000)'}
            stroke={compWithout.failedNoPivot ? 'var(--chart-2, #b85000)' : 'var(--paper)'}
            strokeWidth={3.5}
            strokeLinejoin="round"
            paintOrder="stroke"
            fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
          >
            {compWithout.failedNoPivot
              ? 'Falha (pivô nulo u₂₂ = 0)'
              : `${formatSciPt(compWithout.reconErrorFrob, 2)} (max|ℓ|=${formatEntryPt(compWithout.maxAbsMultiplier)})`}
          </text>
        </svg>

        <div className="lul-legend" id={`${uid}-legend`}>
          <span className="lul-legend-item">
            <span
              className="lul-swatch"
              style={{ background: 'var(--accent-soft)', border: '1.5px solid var(--accent)' }}
              aria-hidden="true"
            />
            <span>Pivô atual em U</span>
          </span>
          <span className="lul-legend-item">
            <span
              className="lul-swatch"
              style={{
                background: 'color-mix(in srgb, var(--chart-1, #006ba4) 18%, var(--paper))',
                border: '1.5px solid var(--chart-1, #006ba4)',
              }}
              aria-hidden="true"
            />
            <span>Multiplicador ℓᵢⱼ em L</span>
          </span>
          <span className="lul-legend-item">
            <span
              className="lul-swatch"
              style={{
                background: 'color-mix(in srgb, var(--chart-2, #b85000) 18%, var(--paper))',
                border: '1.5px solid var(--chart-2, #b85000)',
              }}
              aria-hidden="true"
            />
            <span>Entrada zerada em U</span>
          </span>
          <span className="lul-legend-item">
            <span
              className="lul-swatch"
              style={{
                background: 'color-mix(in srgb, var(--chart-3, #007556) 18%, var(--paper))',
                border: '1.5px solid var(--chart-3, #007556)',
              }}
              aria-hidden="true"
            />
            <span>Linhas permutadas</span>
          </span>
        </div>
      </div>

      {/* Faixa de métricas ao vivo */}
      <div className="lul-metrics" aria-live="polite">
        <div className="lul-metric">
          <div className="lul-metric-label">
            Reconstrução ‖PA − LU‖<sub>F</sub>
          </div>
          <div
            className={`lul-metric-value ${
              sim.failedNoPivot || sim.reconErrorFrob > 1e-12
                ? 'lul-metric-value--warn'
                : 'lul-metric-value--ok'
            }`}
          >
            {sim.failedNoPivot ? 'Incompleta' : formatSciPt(sim.reconErrorFrob, 2)}
          </div>
          <div className="lul-metric-sub">
            {sim.failedNoPivot ? 'Bloqueio por pivô nulo' : 'Norma de Frobenius'}
          </div>
        </div>

        <div className="lul-metric">
          <div className="lul-metric-label">Maior multiplicador max|ℓᵢⱼ|</div>
          <div
            className={`lul-metric-value ${
              sim.maxAbsMultiplier > 10 ? 'lul-metric-value--warn' : 'lul-metric-value--ok'
            }`}
          >
            {formatSciPt(sim.maxAbsMultiplier, 2)}
          </div>
          <div className="lul-metric-sub">
            {partialPivoting ? 'Garantido ≤ 1,00' : 'Sem cota superior'}
          </div>
        </div>

        <div className="lul-metric">
          <div className="lul-metric-label">Posto numérico</div>
          <div className={`lul-metric-value ${sim.isSingular ? 'lul-metric-value--warn' : ''}`}>
            {sim.numericRank} / 3
          </div>
          <div className="lul-metric-sub">
            {sim.isSingular ? 'Matriz singular' : 'Invertível (posto pleno)'}
          </div>
        </div>

        <div className="lul-metric">
          <div className="lul-metric-label">Resíduo ‖Ax̂ − b‖₂</div>
          <div
            className={`lul-metric-value ${
              sim.residualNorm === null
                ? 'lul-metric-value--warn'
                : sim.residualNorm > 1e-12
                  ? 'lul-metric-value--warn'
                  : 'lul-metric-value--ok'
            }`}
          >
            {sim.residualNorm === null ? 'Indeterminado' : formatSciPt(sim.residualNorm, 2)}
          </div>
          <div className="lul-metric-sub">
            {sim.residualNorm === null ? 'Requer posto pleno' : 'Solução por substituição'}
          </div>
        </div>
      </div>
    </div>
  );
}

export const luEliminationLabWidget: WidgetDefinition<LuEliminationProps> = {
  id: 'lu-elimination-lab',
  bookSlug: 'algebra-linear',
  kind: 'interactive_lab',
  title: 'Eliminação gaussiana 3×3 e fatoração PA = LU com pivoteamento parcial',
  propsSchema: luEliminationPropsSchema,
  defaultProps: LU_ELIMINATION_DEFAULT_PROPS,
  Component: LuEliminationLabComponent,
};

export default luEliminationLabWidget;
