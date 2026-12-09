import { type JSX, type KeyboardEvent, useMemo } from 'react';
import { z } from 'zod';
import {
  CHART_COLORS,
  KpiCard,
  KpiStrip,
  type KpiTone,
  type LabPresetItem,
  LabShell,
  RegimeBanner,
  type RegimeTone,
  SVG_TOKENS,
  VizPanel,
  formatPctPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const TRUTH_TABLE_SAT_PRESET_IDS = [
  'implicacao-contrapositiva',
  'de-morgan',
  'sat-3cnf',
  'falacia-reciproca',
] as const;

export type TruthTableSatPresetId = (typeof TRUTH_TABLE_SAT_PRESET_IDS)[number];

export const truthTableSatPresetSchema = z.enum(TRUTH_TABLE_SAT_PRESET_IDS);

export const truthTableSatPropsSchema = z
  .object({
    preset: truthTableSatPresetSchema.optional(),
    p: z.boolean().optional(),
    q: z.boolean().optional(),
    r: z.boolean().optional(),
  })
  .strict();

export type TruthTableSatProps = z.infer<typeof truthTableSatPropsSchema>;

export type PropositionalVar = 'p' | 'q' | 'r';

export interface TruthAssignment {
  p: boolean;
  q: boolean;
  r: boolean;
}

export interface TruthTableSatState extends TruthAssignment {
  preset: TruthTableSatPresetId;
}

export type FormulaClassification = 'Tautologia' | 'Satisfatível' | 'Contradição';

export interface SatLiteral {
  variable: PropositionalVar;
  negated: boolean;
  label: string;
}

export interface SatClauseDefinition {
  id: 'C1' | 'C2' | 'C3' | 'C4';
  label: string;
  formula: string;
  literals: readonly [SatLiteral, SatLiteral, SatLiteral];
}

export interface SatLiteralEvaluation extends SatLiteral {
  variableValue: boolean;
  value: boolean;
}

export interface SatClauseEvaluation {
  id: SatClauseDefinition['id'];
  label: string;
  formula: string;
  literals: readonly [SatLiteralEvaluation, SatLiteralEvaluation, SatLiteralEvaluation];
  satisfied: boolean;
}

export interface SatEvaluation {
  clauses: readonly SatClauseEvaluation[];
  satisfiedCount: number;
  totalClauses: number;
  isSatisfied: boolean;
  violatedLabels: string[];
}

export interface TruthTableSatPresetDefinition extends LabPresetItem {
  id: TruthTableSatPresetId;
  mode: 'equivalence' | 'sat';
  variables: readonly PropositionalVar[];
  formulaSummary: string;
  f1Label?: string;
  f2Label?: string;
  defaultAssignment: TruthAssignment;
}

export const DEFAULT_TRUTH_TABLE_SAT_PROPS: TruthTableSatProps = {
  preset: 'implicacao-contrapositiva',
  p: true,
  q: false,
  r: true,
};

export const VAR_METADATA: Record<
  PropositionalVar,
  { symbol: 'P' | 'Q' | 'R'; networkRole: string }
> = {
  p: { symbol: 'P', networkRole: 'Certificado válido' },
  q: { symbol: 'Q', networkRole: 'Acesso liberado' },
  r: { symbol: 'R', networkRole: 'Canal cifrado' },
};

export const SAT_3CNF_CLAUSES: readonly SatClauseDefinition[] = [
  {
    id: 'C1',
    label: 'C₁',
    formula: '(P ∨ ¬Q ∨ R)',
    literals: [
      { variable: 'p', negated: false, label: 'P' },
      { variable: 'q', negated: true, label: '¬Q' },
      { variable: 'r', negated: false, label: 'R' },
    ],
  },
  {
    id: 'C2',
    label: 'C₂',
    formula: '(¬P ∨ Q ∨ ¬R)',
    literals: [
      { variable: 'p', negated: true, label: '¬P' },
      { variable: 'q', negated: false, label: 'Q' },
      { variable: 'r', negated: true, label: '¬R' },
    ],
  },
  {
    id: 'C3',
    label: 'C₃',
    formula: '(¬P ∨ ¬Q ∨ R)',
    literals: [
      { variable: 'p', negated: true, label: '¬P' },
      { variable: 'q', negated: true, label: '¬Q' },
      { variable: 'r', negated: false, label: 'R' },
    ],
  },
  {
    id: 'C4',
    label: 'C₄',
    formula: '(P ∨ Q ∨ ¬R)',
    literals: [
      { variable: 'p', negated: false, label: 'P' },
      { variable: 'q', negated: false, label: 'Q' },
      { variable: 'r', negated: true, label: '¬R' },
    ],
  },
] as const;

export const SAT_3CNF_FORMULA_TEXT =
  'Φ = (P ∨ ¬Q ∨ R) ∧ (¬P ∨ Q ∨ ¬R) ∧ (¬P ∨ ¬Q ∨ R) ∧ (P ∨ Q ∨ ¬R)';

export const TRUTH_TABLE_SAT_PRESETS: readonly TruthTableSatPresetDefinition[] = [
  {
    id: 'implicacao-contrapositiva',
    label: 'Implicação vs. Contrapositiva',
    title: 'Compara F₁ = P → Q e F₂ = ¬Q → ¬P (100% equivalentes — tautologia F₁ ↔ F₂)',
    mode: 'equivalence',
    variables: ['p', 'q'],
    formulaSummary: 'F₁ = P → Q  vs.  F₂ = ¬Q → ¬P',
    f1Label: 'P → Q',
    f2Label: '¬Q → ¬P',
    defaultAssignment: { p: true, q: false, r: true },
  },
  {
    id: 'de-morgan',
    label: 'Leis de De Morgan',
    title: 'Compara F₁ = ¬(P ∨ Q) e F₂ = ¬P ∧ ¬Q (100% equivalentes)',
    mode: 'equivalence',
    variables: ['p', 'q'],
    formulaSummary: 'F₁ = ¬(P ∨ Q)  vs.  F₂ = ¬P ∧ ¬Q',
    f1Label: '¬(P ∨ Q)',
    f2Label: '¬P ∧ ¬Q',
    defaultAssignment: { p: false, q: false, r: true },
  },
  {
    id: 'sat-3cnf',
    label: 'Instância 3-CNF (SAT)',
    title: 'Política de rede em 3 variáveis (4 cláusulas em Forma Normal Conjuntiva)',
    mode: 'sat',
    variables: ['p', 'q', 'r'],
    formulaSummary: SAT_3CNF_FORMULA_TEXT,
    defaultAssignment: { p: true, q: false, r: true },
  },
  {
    id: 'falacia-reciproca',
    label: 'Falácia da Recíproca',
    title: 'Compara F₁ = P → Q e F₂ = Q → P (não equivalentes — exibe os contraexemplos)',
    mode: 'equivalence',
    variables: ['p', 'q'],
    formulaSummary: 'F₁ = P → Q  vs.  F₂ = Q → P',
    f1Label: 'P → Q',
    f2Label: 'Q → P',
    defaultAssignment: { p: true, q: false, r: true },
  },
] as const;

export function implies(antecedent: boolean, consequent: boolean): boolean {
  return !antecedent || consequent;
}

export function iff(a: boolean, b: boolean): boolean {
  return a === b;
}

export function boolLabel(value: boolean): 'V' | 'F' {
  return value ? 'V' : 'F';
}

export function classifyFormula(
  trueCount: number,
  totalRows: number,
): FormulaClassification {
  if (totalRows <= 0 || trueCount <= 0) return 'Contradição';
  if (trueCount >= totalRows) return 'Tautologia';
  return 'Satisfatível';
}

export function getPresetConfig(
  id: TruthTableSatPresetId,
): TruthTableSatPresetDefinition {
  return (
    TRUTH_TABLE_SAT_PRESETS.find((item) => item.id === id) ??
    TRUTH_TABLE_SAT_PRESETS[0]
  );
}

export function resolveInitialState(props: TruthTableSatProps): TruthTableSatState {
  const presetId: TruthTableSatPresetId =
    props.preset ?? DEFAULT_TRUTH_TABLE_SAT_PROPS.preset ?? 'implicacao-contrapositiva';
  const presetDef = getPresetConfig(presetId);
  return {
    preset: presetId,
    p: props.p ?? presetDef.defaultAssignment.p,
    q: props.q ?? presetDef.defaultAssignment.q,
    r: props.r ?? presetDef.defaultAssignment.r,
  };
}

export function statesEqual(a: TruthTableSatState, b: TruthTableSatState): boolean {
  return a.preset === b.preset && a.p === b.p && a.q === b.q && a.r === b.r;
}

export function evaluateSatClause(
  clause: SatClauseDefinition,
  assignment: TruthAssignment,
): SatClauseEvaluation {
  const literals = clause.literals.map((lit) => {
    const variableValue = assignment[lit.variable];
    const value = lit.negated ? !variableValue : variableValue;
    return {
      ...lit,
      variableValue,
      value,
    };
  }) as unknown as readonly [
    SatLiteralEvaluation,
    SatLiteralEvaluation,
    SatLiteralEvaluation,
  ];

  const satisfied = literals[0].value || literals[1].value || literals[2].value;

  return {
    id: clause.id,
    label: clause.label,
    formula: clause.formula,
    literals,
    satisfied,
  };
}

export function evaluateSatFormula(assignment: TruthAssignment): SatEvaluation {
  const clauses = SAT_3CNF_CLAUSES.map((clause) =>
    evaluateSatClause(clause, assignment),
  );
  const satisfiedCount = clauses.filter((c) => c.satisfied).length;
  const violatedLabels = clauses.filter((c) => !c.satisfied).map((c) => c.label);

  return {
    clauses,
    satisfiedCount,
    totalClauses: clauses.length,
    isSatisfied: satisfiedCount === clauses.length,
    violatedLabels,
  };
}

export interface EquivalenceRow {
  kind: 'equivalence';
  key: string;
  p: boolean;
  q: boolean;
  f1: boolean;
  f2: boolean;
  equivalent: boolean;
  isCounterexample: boolean;
  isVacuousImplication: boolean;
}

export interface SatRow {
  kind: 'sat';
  key: string;
  p: boolean;
  q: boolean;
  r: boolean;
  clauseValues: readonly [boolean, boolean, boolean, boolean];
  satisfiedClauses: number;
  value: boolean;
}

export type TruthTableRow = EquivalenceRow | SatRow;

const ASSIGNMENTS_2: readonly { p: boolean; q: boolean }[] = [
  { p: true, q: true },
  { p: true, q: false },
  { p: false, q: true },
  { p: false, q: false },
];

const ASSIGNMENTS_3: readonly TruthAssignment[] = [
  { p: true, q: true, r: true },
  { p: true, q: true, r: false },
  { p: true, q: false, r: true },
  { p: true, q: false, r: false },
  { p: false, q: true, r: true },
  { p: false, q: true, r: false },
  { p: false, q: false, r: true },
  { p: false, q: false, r: false },
];

export function evaluateEquivalencePair(
  preset: Exclude<TruthTableSatPresetId, 'sat-3cnf'>,
  p: boolean,
  q: boolean,
): { f1: boolean; f2: boolean } {
  switch (preset) {
    case 'implicacao-contrapositiva':
      return {
        f1: implies(p, q),
        f2: implies(!q, !p),
      };
    case 'de-morgan':
      return {
        f1: !(p || q),
        f2: !p && !q,
      };
    case 'falacia-reciproca':
      return {
        f1: implies(p, q),
        f2: implies(q, p),
      };
  }
}

export function buildTruthTable(preset: TruthTableSatPresetId): TruthTableRow[] {
  if (preset === 'sat-3cnf') {
    return ASSIGNMENTS_3.map((assignment) => {
      const evalSat = evaluateSatFormula(assignment);
      const clauseValues = evalSat.clauses.map((c) => c.satisfied) as unknown as readonly [
        boolean,
        boolean,
        boolean,
        boolean,
      ];
      return {
        kind: 'sat',
        key: `${boolLabel(assignment.p)}${boolLabel(assignment.q)}${boolLabel(assignment.r)}`,
        p: assignment.p,
        q: assignment.q,
        r: assignment.r,
        clauseValues,
        satisfiedClauses: evalSat.satisfiedCount,
        value: evalSat.isSatisfied,
      };
    });
  }

  return ASSIGNMENTS_2.map(({ p, q }) => {
    const { f1, f2 } = evaluateEquivalencePair(preset, p, q);
    const equivalent = iff(f1, f2);
    const isVacuousImplication =
      (preset === 'implicacao-contrapositiva' || preset === 'falacia-reciproca') && !p;
    return {
      kind: 'equivalence',
      key: `${boolLabel(p)}${boolLabel(q)}`,
      p,
      q,
      f1,
      f2,
      equivalent,
      isCounterexample: !equivalent,
      isVacuousImplication,
    };
  });
}

export interface TruthTableSatAnalysis {
  presetDef: TruthTableSatPresetDefinition;
  rows: TruthTableRow[];
  totalRows: number;
  activeRowIndex: number;
  activeRow: TruthTableRow;
  /** Número de valorações verdadeiras da fórmula principal (F₁ ↔ F₂ ou Φ). */
  trueCount: number;
  /** Classificação da fórmula principal (F₁ ↔ F₂ nos modos de equivalência; Φ no SAT). */
  classification: FormulaClassification;
  /** Nos modos de equivalência: se F₁ ≡ F₂ em 100% das linhas. */
  isGloballyEquivalent: boolean | null;
  /** Linhas de contraexemplo (apenas para modos de equivalência). */
  counterexampleRows: EquivalenceRow[];
  /** Contagens individuais de F₁ e F₂ (apenas para modos de equivalência). */
  f1TrueCount: number | null;
  f2TrueCount: number | null;
  /** Avaliação cláusula a cláusula (apenas em `sat-3cnf`). */
  satEvaluation: SatEvaluation | null;
  /** Apresentação do RegimeBanner. */
  regime: {
    tone: RegimeTone;
    tag: string;
    text: string;
    meta: string;
  };
}

function buildEquivalenceSteps(
  preset: Exclude<TruthTableSatPresetId, 'sat-3cnf'>,
  p: boolean,
  q: boolean,
  f1: boolean,
  f2: boolean,
): {
  f1Expression: string;
  f1Substitution: string;
  f2Expression: string;
  f2Substitution: string;
} {
  const pv = boolLabel(p);
  const qv = boolLabel(q);
  const np = boolLabel(!p);
  const nq = boolLabel(!q);

  switch (preset) {
    case 'implicacao-contrapositiva':
      return {
        f1Expression: 'P → Q',
        f1Substitution: `${pv} → ${qv} = ${boolLabel(f1)}`,
        f2Expression: '¬Q → ¬P',
        f2Substitution: `¬${qv} → ¬${pv} = ${nq} → ${np} = ${boolLabel(f2)}`,
      };
    case 'de-morgan':
      return {
        f1Expression: '¬(P ∨ Q)',
        f1Substitution: `¬(${pv} ∨ ${qv}) = ¬(${boolLabel(p || q)}) = ${boolLabel(f1)}`,
        f2Expression: '¬P ∧ ¬Q',
        f2Substitution: `¬${pv} ∧ ¬${qv} = ${np} ∧ ${nq} = ${boolLabel(f2)}`,
      };
    case 'falacia-reciproca':
      return {
        f1Expression: 'P → Q',
        f1Substitution: `${pv} → ${qv} = ${boolLabel(f1)}`,
        f2Expression: 'Q → P',
        f2Substitution: `${qv} → ${pv} = ${boolLabel(f2)}`,
      };
  }
}

export function analyzeTruthTableSat(
  state: TruthTableSatState,
): TruthTableSatAnalysis {
  const presetDef = getPresetConfig(state.preset);
  const rows = buildTruthTable(state.preset);
  const totalRows = rows.length;

  if (state.preset === 'sat-3cnf') {
    const satRows = rows as SatRow[];
    const activeRowIndex = Math.max(
      0,
      satRows.findIndex(
        (row) => row.p === state.p && row.q === state.q && row.r === state.r,
      ),
    );
    const activeRow = satRows[activeRowIndex];
    const trueCount = satRows.filter((row) => row.value).length;
    const classification = classifyFormula(trueCount, totalRows);
    const satEvaluation = evaluateSatFormula(state);

    const assignmentText = `(P=${boolLabel(state.p)}, Q=${boolLabel(state.q)}, R=${boolLabel(state.r)})`;
    const regime = satEvaluation.isSatisfied
      ? {
          tone: 'ok' as RegimeTone,
          tag: 'Fórmula satisfeita · Modelo SAT',
          text: `A atribuição ${assignmentText} torna ao menos um literal verdadeiro em cada uma das 4 cláusulas, satisfazendo simultaneamente toda a política 3-CNF.`,
          meta: `4 / 4 cláusulas ✓ · Φ = V`,
        }
      : {
          tone: 'warn' as RegimeTone,
          tag: 'Cláusula violada · Φ = F',
          text: `Sob ${assignmentText}, a cláusula ${satEvaluation.violatedLabels.join(', ')} tem todos os literais falsos. Alterne P, Q ou R — ou clique em uma linha ✓ da tabela — para buscar um modelo.`,
          meta: `${satEvaluation.satisfiedCount} / 4 cláusulas ✓ · violada: ${satEvaluation.violatedLabels.join(', ')}`,
        };

    return {
      presetDef,
      rows,
      totalRows,
      activeRowIndex,
      activeRow,
      trueCount,
      classification,
      isGloballyEquivalent: null,
      counterexampleRows: [],
      f1TrueCount: null,
      f2TrueCount: null,
      satEvaluation,
      regime,
    };
  }

  const eqRows = rows as EquivalenceRow[];
  const activeRowIndex = Math.max(
    0,
    eqRows.findIndex((row) => row.p === state.p && row.q === state.q),
  );
  const activeRow = eqRows[activeRowIndex];
  const trueCount = eqRows.filter((row) => row.equivalent).length;
  const f1TrueCount = eqRows.filter((row) => row.f1).length;
  const f2TrueCount = eqRows.filter((row) => row.f2).length;
  const counterexampleRows = eqRows.filter((row) => row.isCounterexample);
  const isGloballyEquivalent = counterexampleRows.length === 0;
  const classification = classifyFormula(trueCount, totalRows);

  const pairText = `(P=${boolLabel(state.p)}, Q=${boolLabel(state.q)})`;
  let regime: TruthTableSatAnalysis['regime'];

  if (state.preset === 'implicacao-contrapositiva') {
    if (!state.p) {
      regime = {
        tone: 'info',
        tag: 'Verdadeira por vacuidade · F₁ ≡ F₂',
        text: `Como a premissa P é falsa em ${pairText}, o contrato condicional P → Q não é quebrado (verdadeiro por vacuidade), e a contrapositiva ¬Q → ¬P também resulta em V.`,
        meta: `F₁ = V · F₂ = V · F₁ ↔ F₂ = V`,
      };
    } else if (!state.q) {
      regime = {
        tone: 'ok',
        tag: 'Equivalência confirmada · F₁ ≡ F₂',
        text: `Em ${pairText}, o contrato condicional é violado (P → Q = F) e a contrapositiva ¬Q → ¬P = (V → F) também resulta em F — as duas colunas coincidem em 100% das 4 linhas.`,
        meta: `F₁ = F · F₂ = F · F₁ ↔ F₂ = V`,
      };
    } else {
      regime = {
        tone: 'ok',
        tag: 'Equivalência confirmada · F₁ ≡ F₂',
        text: `Em ${pairText}, tanto a implicação P → Q quanto a contrapositiva ¬Q → ¬P avaliam como V. A bicondicional F₁ ↔ F₂ é uma tautologia (4 / 4 linhas verdadeiras).`,
        meta: `F₁ = V · F₂ = V · F₁ ↔ F₂ = V`,
      };
    }
  } else if (state.preset === 'de-morgan') {
    regime = {
      tone: 'ok',
      tag: 'Lei de De Morgan · F₁ ≡ F₂',
      text: activeRow.f1
        ? `Em ${pairText}, a disjunção P ∨ Q é falsa, logo sua negação ¬(P ∨ Q) é V — coincidindo com ¬P ∧ ¬Q = V na única linha verdadeira das duas fórmulas.`
        : `Em ${pairText}, ao menos uma proposição é verdadeira, tornando ¬(P ∨ Q) e ¬P ∧ ¬Q igualmente falsas. Negar uma disjunção sempre equivale a conjungir as negações.`,
      meta: `F₁ = ${boolLabel(activeRow.f1)} · F₂ = ${boolLabel(activeRow.f2)} · F₁ ↔ F₂ = V`,
    };
  } else {
    // falacia-reciproca
    if (activeRow.isCounterexample) {
      regime = {
        tone: 'warn',
        tag: 'Contraexemplo ativo · Falácia da Recíproca',
        text: state.p
          ? `Em ${pairText}, a implicação P → Q falha (F), mas a recíproca Q → P é verdadeira por vacuidade (V). Um único contraexemplo já refuta a equivalência lógica.`
          : `Em ${pairText}, P → Q é verdadeira por vacuidade (V), mas a recíproca Q → P falha (F). Portanto, implicação e recíproca NÃO são equivalentes.`,
        meta: `F₁ = ${boolLabel(activeRow.f1)} ≠ F₂ = ${boolLabel(activeRow.f2)} · 2 contraexemplos`,
      };
    } else if (!state.p) {
      regime = {
        tone: 'info',
        tag: 'Vacuidade em ambos · mas F₁ ≢ F₂',
        text: `Em ${pairText}, P → Q e Q → P são ambas verdadeiras por vacuidade (V), o que pode mascarar a diferença. Teste (P=V, Q=F) ou (P=F, Q=V) para ver a equivalência ruir.`,
        meta: `F₁ = V · F₂ = V · atenção: 2 contraexemplos`,
      };
    } else {
      regime = {
        tone: 'warn',
        tag: 'Coincidência local · F₁ ≢ F₂',
        text: `Em ${pairText}, F₁ e F₂ coincidem em V, mas concordância em parte da tabela não prova equivalência. Clique em (V, F) ou (F, V) para expor os dois contraexemplos.`,
        meta: `F₁ = V · F₂ = V · 2 contraexemplos na tabela`,
      };
    }
  }

  return {
    presetDef,
    rows,
    totalRows,
    activeRowIndex,
    activeRow,
    trueCount,
    classification,
    isGloballyEquivalent,
    counterexampleRows,
    f1TrueCount,
    f2TrueCount,
    satEvaluation: null,
    regime,
  };
}

interface VariableSwitchProps {
  variable: PropositionalVar;
  checked: boolean;
  disabled: boolean;
  onToggle: () => void;
}

function VariableSwitch({
  variable,
  checked,
  disabled,
  onToggle,
}: VariableSwitchProps): JSX.Element {
  const meta = VAR_METADATA[variable];

  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-disabled={disabled || undefined}
      disabled={disabled}
      aria-label={`Proposição ${meta.symbol} (${meta.networkRole}): ${
        disabled ? 'inativa neste cenário de 2 variáveis' : checked ? 'Verdadeiro' : 'Falso'
      }`}
      onClick={onToggle}
      className="wlab-preset-btn"
      style={{
        minHeight: '44px',
        padding: '8px 12px',
        justifyContent: 'space-between',
        width: '100%',
        opacity: disabled ? 0.55 : 1,
        cursor: disabled ? 'not-allowed' : 'pointer',
        backgroundColor: disabled
          ? 'var(--surface)'
          : checked
            ? 'var(--accent-soft)'
            : 'var(--paper)',
        borderColor: disabled
          ? 'var(--line)'
          : checked
            ? 'var(--accent)'
            : 'var(--border-strong)',
        color: disabled ? 'var(--muted)' : 'var(--ink)',
      }}
    >
      <span
        style={{
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'flex-start',
          textAlign: 'left',
          gap: '1px',
          minWidth: 0,
        }}
      >
        <span
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '6px',
            fontFamily: 'var(--font-mono)',
            fontWeight: 700,
            fontSize: '0.88rem',
            color: disabled ? 'var(--muted)' : checked ? 'var(--accent)' : 'var(--ink)',
          }}
        >
          <span>{meta.symbol}</span>
          <span
            style={{
              fontFamily: 'var(--font-sans)',
              fontWeight: 500,
              fontSize: '0.74rem',
              color: 'var(--muted)',
            }}
          >
            {disabled ? 'inativa (2 var.)' : meta.networkRole}
          </span>
        </span>
      </span>

      <span
        style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: '7px',
          flexShrink: 0,
        }}
      >
        <span
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '0.78rem',
            fontWeight: 700,
            fontVariantNumeric: 'tabular-nums',
            padding: '1px 7px',
            borderRadius: 'var(--radius-pill)',
            backgroundColor: disabled
              ? 'var(--paper)'
              : checked
                ? 'var(--ok-soft)'
                : 'var(--surface)',
            color: disabled
              ? 'var(--muted)'
              : checked
                ? 'var(--ok)'
                : 'var(--muted)',
            border: `1px solid ${
              disabled
                ? 'var(--line)'
                : checked
                  ? 'var(--ok)'
                  : 'var(--border-strong)'
            }`,
          }}
        >
          {disabled ? '—' : boolLabel(checked)}
        </span>

        <svg width={30} height={18} viewBox="0 0 30 18" aria-hidden="true">
          <rect
            x={1}
            y={1}
            width={28}
            height={16}
            rx={8}
            fill={
              disabled
                ? SVG_TOKENS.surface
                : checked
                  ? SVG_TOKENS.accent
                  : SVG_TOKENS.surface
            }
            stroke={
              disabled
                ? SVG_TOKENS.line
                : checked
                  ? SVG_TOKENS.accent
                  : SVG_TOKENS.borderStrong
            }
            strokeWidth={1.3}
          />
          <circle
            cx={checked && !disabled ? 21 : 9}
            cy={9}
            r={5}
            fill={
              disabled
                ? SVG_TOKENS.muted
                : checked
                  ? SVG_TOKENS.accentInk
                  : SVG_TOKENS.muted
            }
          />
        </svg>
      </span>
    </button>
  );
}

function TruthBadge({
  value,
  emphasize = false,
  mark,
}: {
  value: boolean;
  emphasize?: boolean;
  mark?: 'ok' | 'warn';
}): JSX.Element {
  const color =
    mark === 'warn'
      ? 'var(--warn)'
      : mark === 'ok'
        ? 'var(--ok)'
        : value
          ? 'var(--ok)'
          : 'var(--muted)';

  return (
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        justifyContent: 'center',
        gap: '3px',
        fontFamily: 'var(--font-mono)',
        fontWeight: emphasize || value || mark ? 700 : 500,
        fontVariantNumeric: 'tabular-nums',
        color,
      }}
    >
      <span>{boolLabel(value)}</span>
      {mark === 'ok' && <span aria-hidden="true">✓</span>}
      {mark === 'warn' && <span aria-hidden="true">✗</span>}
    </span>
  );
}

function EquivalenceComparisonSvg({
  rows,
  activeRowIndex,
  f1Label,
  f2Label,
  onSelectRow,
}: {
  rows: readonly EquivalenceRow[];
  activeRowIndex: number;
  f1Label: string;
  f2Label: string;
  onSelectRow: (row: EquivalenceRow) => void;
}): JSX.Element {
  const width = 360;
  const height = 122;
  const startX = 76;
  const colW = 66;
  const yF1 = 44;
  const yF2 = 76;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="wlab-viz-svg"
      role="img"
      aria-label={`Comparação visual entre ${f1Label} e ${f2Label} nas 4 valorações`}
    >
      {/* Rótulos das duas fórmulas */}
      <text
        x={66}
        y={yF1 + 4}
        textAnchor="end"
        fill={CHART_COLORS[0]}
        fontSize={11}
        fontWeight={700}
        fontFamily={SVG_TOKENS.fontMono}
      >
        F₁
      </text>
      <text
        x={66}
        y={yF2 + 4}
        textAnchor="end"
        fill={CHART_COLORS[1]}
        fontSize={11}
        fontWeight={700}
        fontFamily={SVG_TOKENS.fontMono}
      >
        F₂
      </text>

      {rows.map((row, idx) => {
        const cx = startX + idx * colW + colW / 2;
        const isActive = idx === activeRowIndex;
        const cellX = startX + idx * colW + 6;
        const cellW = colW - 12;

        return (
          <g
            key={row.key}
            style={{ cursor: 'pointer' }}
            onClick={() => onSelectRow(row)}
          >
            {/* Fundo de destaque da coluna ativa ou contraexemplo */}
            <rect
              x={cellX}
              y={8}
              width={cellW}
              height={106}
              rx={6}
              fill={
                isActive
                  ? row.isCounterexample
                    ? SVG_TOKENS.warnSoft
                    : SVG_TOKENS.accentSoft
                  : row.isCounterexample
                    ? SVG_TOKENS.warnSoft
                    : 'transparent'
              }
              fillOpacity={isActive ? 1 : row.isCounterexample ? 0.5 : 0}
              stroke={
                isActive
                  ? row.isCounterexample
                    ? SVG_TOKENS.warn
                    : SVG_TOKENS.accent
                  : row.isCounterexample
                    ? SVG_TOKENS.warn
                    : SVG_TOKENS.line
              }
              strokeWidth={isActive ? 1.8 : 1}
              strokeDasharray={
                row.isCounterexample && !isActive ? '4 2.5' : undefined
              }
            />

            {/* Cabeçalho da valoração (P, Q) */}
            <text
              x={cx}
              y={23}
              textAnchor="middle"
              fill={isActive ? SVG_TOKENS.ink : SVG_TOKENS.muted}
              fontSize={10.5}
              fontWeight={isActive ? 700 : 600}
              fontFamily={SVG_TOKENS.fontMono}
            >
              ({boolLabel(row.p)},{boolLabel(row.q)})
            </text>

            {/* Valor F₁ */}
            <rect
              x={cx - 17}
              y={yF1 - 11}
              width={34}
              height={22}
              rx={4}
              fill={row.f1 ? SVG_TOKENS.okSoft : SVG_TOKENS.surface}
              stroke={row.f1 ? CHART_COLORS[0] : SVG_TOKENS.borderStrong}
              strokeWidth={1.2}
            />
            <text
              x={cx}
              y={yF1 + 4}
              textAnchor="middle"
              fill={row.f1 ? CHART_COLORS[0] : SVG_TOKENS.muted}
              fontSize={11.5}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontMono}
            >
              {boolLabel(row.f1)}
            </text>

            {/* Valor F₂ */}
            <rect
              x={cx - 17}
              y={yF2 - 11}
              width={34}
              height={22}
              rx={4}
              fill={row.f2 ? SVG_TOKENS.okSoft : SVG_TOKENS.surface}
              stroke={row.f2 ? CHART_COLORS[1] : SVG_TOKENS.borderStrong}
              strokeWidth={1.2}
              strokeDasharray={row.isCounterexample ? '3 2' : undefined}
            />
            <text
              x={cx}
              y={yF2 + 4}
              textAnchor="middle"
              fill={row.f2 ? CHART_COLORS[1] : SVG_TOKENS.muted}
              fontSize={11.5}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontMono}
            >
              {boolLabel(row.f2)}
            </text>

            {/* Indicador de igualdade / contraexemplo */}
            <text
              x={cx}
              y={106}
              textAnchor="middle"
              fill={row.isCounterexample ? SVG_TOKENS.warn : SVG_TOKENS.ok}
              fontSize={10.5}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontMono}
            >
              {row.isCounterexample ? '≠ ✗' : '= ✓'}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function SatSpaceStripSvg({
  rows,
  activeRowIndex,
  onSelectRow,
}: {
  rows: readonly SatRow[];
  activeRowIndex: number;
  onSelectRow: (row: SatRow) => void;
}): JSX.Element {
  const width = 360;
  const height = 74;
  const padX = 12;
  const cellW = (width - padX * 2) / rows.length;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="wlab-viz-svg"
      role="img"
      aria-label="Mapa das 8 valorações de (P, Q, R) indicando quais satisfazem a fórmula 3-CNF"
    >
      {rows.map((row, idx) => {
        const x = padX + idx * cellW + 2;
        const w = cellW - 4;
        const cx = x + w / 2;
        const isActive = idx === activeRowIndex;

        return (
          <g
            key={row.key}
            style={{ cursor: 'pointer' }}
            onClick={() => onSelectRow(row)}
          >
            <rect
              x={x}
              y={10}
              width={w}
              height={54}
              rx={5}
              fill={row.value ? SVG_TOKENS.okSoft : SVG_TOKENS.warnSoft}
              fillOpacity={isActive ? 1 : 0.55}
              stroke={
                isActive
                  ? SVG_TOKENS.accent
                  : row.value
                    ? SVG_TOKENS.ok
                    : SVG_TOKENS.warn
              }
              strokeWidth={isActive ? 2 : 1}
              strokeDasharray={!row.value && !isActive ? '3 2' : undefined}
            />
            <text
              x={cx}
              y={26}
              textAnchor="middle"
              fill={SVG_TOKENS.ink}
              fontSize={10}
              fontWeight={isActive ? 700 : 600}
              fontFamily={SVG_TOKENS.fontMono}
            >
              {row.key}
            </text>
            <text
              x={cx}
              y={45}
              textAnchor="middle"
              fill={row.value ? SVG_TOKENS.ok : SVG_TOKENS.warn}
              fontSize={12}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontMono}
            >
              {row.value ? 'V ✓' : 'F ✗'}
            </text>
            {isActive && (
              <circle cx={cx} cy={57} r={2.8} fill={SVG_TOKENS.accent} />
            )}
          </g>
        );
      })}
    </svg>
  );
}

function TruthTableSatLab(props: TruthTableSatProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialState(props), [props]);
  const [state, setState, resetState] =
    useSyncedProps<TruthTableSatState>(initialState);

  const analysis = useMemo(() => analyzeTruthTableSat(state), [state]);
  const isDefaultState = useMemo(
    () => statesEqual(state, initialState),
    [state, initialState],
  );

  const usesThreeVars = analysis.presetDef.variables.includes('r');

  const handleSelectPreset = (presetId: string) => {
    const parsed = truthTableSatPresetSchema.safeParse(presetId);
    if (!parsed.success) return;
    const presetDef = getPresetConfig(parsed.data);
    setState({
      preset: parsed.data,
      p: presetDef.defaultAssignment.p,
      q: presetDef.defaultAssignment.q,
      r: presetDef.defaultAssignment.r,
    });
  };

  const handleToggleVar = (variable: PropositionalVar) => {
    if (variable === 'r' && !usesThreeVars) return;
    setState((prev) => ({ ...prev, [variable]: !prev[variable] }));
  };

  const handleSelectRow = (row: TruthTableRow) => {
    if (row.kind === 'sat') {
      setState((prev) => ({ ...prev, p: row.p, q: row.q, r: row.r }));
    } else {
      setState((prev) => ({ ...prev, p: row.p, q: row.q }));
    }
  };

  const handleRowKeyDown = (
    event: KeyboardEvent<HTMLTableRowElement>,
    row: TruthTableRow,
  ) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      handleSelectRow(row);
    }
  };

  // KPI 1: Valor atual
  const currentValKpi = useMemo((): {
    value: string;
    sublabel: string;
    tone: KpiTone;
  } => {
    if (analysis.activeRow.kind === 'sat') {
      const row = analysis.activeRow;
      return {
        value: boolLabel(row.value),
        sublabel: `Φ(${boolLabel(row.p)}, ${boolLabel(row.q)}, ${boolLabel(row.r)})`,
        tone: row.value ? 'ok' : 'warn',
      };
    }

    const row = analysis.activeRow;
    const eqTone: KpiTone = row.isCounterexample
      ? 'warn'
      : row.isVacuousImplication
        ? 'info'
        : row.f1
          ? 'ok'
          : 'neutral';

    return {
      value: `${boolLabel(row.f1)} / ${boolLabel(row.f2)}`,
      sublabel: `F₁ = ${boolLabel(row.f1)} · F₂ = ${boolLabel(row.f2)}`,
      tone: eqTone,
    };
  }, [analysis.activeRow]);

  // KPI 2: Classificação
  const classificationTone: KpiTone =
    analysis.classification === 'Tautologia'
      ? 'ok'
      : analysis.classification === 'Contradição'
        ? 'danger'
        : 'info';

  const classificationSublabel =
    state.preset === 'sat-3cnf'
      ? 'fórmula 3-CNF Φ'
      : analysis.classification === 'Tautologia'
        ? 'F₁ ↔ F₂ sempre V'
        : 'F₁ ↔ F₂ contingente';

  // KPI 3: Valorações V
  const trueCountSublabel =
    state.preset === 'sat-3cnf'
      ? `${formatPctPt(analysis.trueCount / analysis.totalRows, 0)} são modelos`
      : `F₁: ${analysis.f1TrueCount}/${analysis.totalRows} · F₂: ${analysis.f2TrueCount}/${analysis.totalRows}`;

  // KPI 4: Equivalência F₁ ≡ F₂ ou Cláusulas V (em SAT)
  const fourthKpi = useMemo((): {
    label: string;
    value: string;
    sublabel: string;
    tone: KpiTone;
  } => {
    if (analysis.satEvaluation) {
      const sat = analysis.satEvaluation;
      return {
        label: 'Cláusulas V',
        value: `${sat.satisfiedCount} / ${sat.totalClauses}`,
        sublabel: sat.isSatisfied
          ? 'todas satisfeitas ✓'
          : `violada: ${sat.violatedLabels.join(', ')} ✗`,
        tone: sat.isSatisfied ? 'ok' : 'warn',
      };
    }

    const eq = Boolean(analysis.isGloballyEquivalent);
    return {
      label: 'Equivalência F₁ ≡ F₂',
      value: eq ? 'Sim' : 'Não (contraexemplo)',
      sublabel: eq
        ? '0 contraexemplos'
        : `${analysis.counterexampleRows.length} linhas divergem`,
      tone: eq ? 'ok' : 'warn',
    };
  }, [
    analysis.counterexampleRows.length,
    analysis.isGloballyEquivalent,
    analysis.satEvaluation,
  ]);

  const equivalenceSteps =
    state.preset !== 'sat-3cnf' && analysis.activeRow.kind === 'equivalence'
      ? buildEquivalenceSteps(
          state.preset,
          state.p,
          state.q,
          analysis.activeRow.f1,
          analysis.activeRow.f2,
        )
      : null;

  return (
    <LabShell
      ariaLabel="Laboratório interativo de tabelas-verdade, equivalências lógicas e satisfatibilidade 3-CNF"
      title="Tabelas-Verdade, Equivalências e Satisfatibilidade (SAT)"
      subtitle={`Cenário ativo: ${analysis.presetDef.formulaSummary}`}
      presets={TRUTH_TABLE_SAT_PRESETS}
      activePresetId={state.preset}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetDisabled={isDefaultState}
      footer={
        <>
          Dica experimental: alterne <strong>P = F</strong> em{' '}
          <strong>Implicação vs. Contrapositiva</strong> para observar a verdade por vacuidade;
          depois abra <strong>Falácia da Recíproca</strong> para localizar os contraexemplos e{' '}
          <strong>Instância 3-CNF (SAT)</strong> para encontrar uma atribuição da política da rede
          que satisfaça as 4 cláusulas.
        </>
      }
    >
      {/* Interruptores acessíveis (role="switch", altura >= 44px) para P, Q, R */}
      <div
        role="group"
        aria-label="Atribuição de valores-verdade às proposições P, Q e R"
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 185px), 1fr))',
          gap: '10px',
          paddingBottom: '12px',
          borderBottom: '1px solid var(--line)',
        }}
      >
        <VariableSwitch
          variable="p"
          checked={state.p}
          disabled={false}
          onToggle={() => handleToggleVar('p')}
        />
        <VariableSwitch
          variable="q"
          checked={state.q}
          disabled={false}
          onToggle={() => handleToggleVar('q')}
        />
        <VariableSwitch
          variable="r"
          checked={state.r}
          disabled={!usesThreeVars}
          onToggle={() => handleToggleVar('r')}
        />
      </div>

      <RegimeBanner
        tone={analysis.regime.tone}
        tag={analysis.regime.tag}
        meta={analysis.regime.meta}
      >
        {analysis.regime.text}
      </RegimeBanner>

      {/* KpiStrip SEM prop columns fixa: colapso responsivo 2×2 limpo em 390px */}
      <KpiStrip ariaLabel="Indicadores lógicos da valoração e da tabela-verdade">
        <KpiCard
          label={state.preset === 'sat-3cnf' ? 'Valor atual' : 'Valor atual (F₁ / F₂)'}
          value={currentValKpi.value}
          sublabel={currentValKpi.sublabel}
          tone={currentValKpi.tone}
        />
        <KpiCard
          label="Classificação"
          value={analysis.classification}
          sublabel={classificationSublabel}
          tone={classificationTone}
        />
        <KpiCard
          label="Valorações V"
          value={`${analysis.trueCount} / ${analysis.totalRows}`}
          sublabel={trueCountSublabel}
          tone={analysis.trueCount === analysis.totalRows ? 'ok' : 'accent'}
        />
        <KpiCard
          label={fourthKpi.label}
          value={fourthKpi.value}
          sublabel={fourthKpi.sublabel}
          tone={fourthKpi.tone}
        />
      </KpiStrip>

      {/* Grade responsiva: Tabela-Verdade Interativa + Painel Estrutural */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 300px), 1fr))',
          gap: '14px',
        }}
      >
        {/* Painel 1 — Tabela-Verdade Interativa */}
        <VizPanel
          title="Tabela-Verdade Interativa"
          subtitle="Clique em qualquer linha para selecionar aquela valoração"
          caption={
            state.preset === 'sat-3cnf'
              ? 'As 4 linhas marcadas com ✓ satisfazem todas as cláusulas C₁–C₄ simultaneamente (modelos da política da rede).'
              : analysis.isGloballyEquivalent
                ? 'As colunas F₁ e F₂ são idênticas linha a linha: F₁ ↔ F₂ é tautologia.'
                : 'As linhas destacadas com ✗ são contraexemplos onde F₁ e F₂ assumem valores opostos.'
          }
        >
          <table
            aria-label={`Tabela-verdade de ${analysis.presetDef.label}`}
            style={{
              width: '100%',
              borderCollapse: 'collapse',
              fontFamily: 'var(--font-mono)',
              fontSize: state.preset === 'sat-3cnf' ? '0.8rem' : '0.84rem',
              fontVariantNumeric: 'tabular-nums',
            }}
          >
            <thead>
              <tr
                style={{
                  borderBottom: '2px solid var(--border-strong)',
                  color: 'var(--muted)',
                  fontSize: '0.75rem',
                }}
              >
                <th
                  scope="col"
                  style={{
                    padding: '7px 4px',
                    textAlign: 'center',
                    fontWeight: 700,
                    width: '20px',
                  }}
                  aria-label="Linha selecionada"
                />
                <th scope="col" style={{ padding: '7px 6px', textAlign: 'center' }}>
                  P
                </th>
                <th scope="col" style={{ padding: '7px 6px', textAlign: 'center' }}>
                  Q
                </th>
                {state.preset === 'sat-3cnf' ? (
                  <>
                    <th scope="col" style={{ padding: '7px 6px', textAlign: 'center' }}>
                      R
                    </th>
                    <th scope="col" style={{ padding: '7px 4px', textAlign: 'center' }}>
                      C₁
                    </th>
                    <th scope="col" style={{ padding: '7px 4px', textAlign: 'center' }}>
                      C₂
                    </th>
                    <th scope="col" style={{ padding: '7px 4px', textAlign: 'center' }}>
                      C₃
                    </th>
                    <th scope="col" style={{ padding: '7px 4px', textAlign: 'center' }}>
                      C₄
                    </th>
                    <th
                      scope="col"
                      style={{
                        padding: '7px 6px',
                        textAlign: 'center',
                        color: 'var(--ink)',
                      }}
                    >
                      Φ
                    </th>
                  </>
                ) : (
                  <>
                    <th
                      scope="col"
                      style={{
                        padding: '7px 6px',
                        textAlign: 'center',
                        color: CHART_COLORS[0],
                      }}
                    >
                      {analysis.presetDef.f1Label}
                    </th>
                    <th
                      scope="col"
                      style={{
                        padding: '7px 6px',
                        textAlign: 'center',
                        color: CHART_COLORS[1],
                      }}
                    >
                      {analysis.presetDef.f2Label}
                    </th>
                    <th
                      scope="col"
                      style={{
                        padding: '7px 6px',
                        textAlign: 'center',
                        color: 'var(--ink)',
                      }}
                    >
                      F₁ ↔ F₂
                    </th>
                  </>
                )}
              </tr>
            </thead>
            <tbody>
              {analysis.rows.map((row, idx) => {
                const isActive = idx === analysis.activeRowIndex;
                const isWarnRow =
                  row.kind === 'equivalence' ? row.isCounterexample : false;
                const rowBg = isActive
                  ? isWarnRow
                    ? 'var(--warn-soft)'
                    : 'var(--accent-soft)'
                  : isWarnRow
                    ? 'color-mix(in srgb, var(--warn-soft) 52%, transparent)'
                    : 'transparent';

                const rowLabel =
                  row.kind === 'sat'
                    ? `Selecionar valoração P=${boolLabel(row.p)}, Q=${boolLabel(row.q)}, R=${boolLabel(row.r)}: Φ é ${row.value ? 'verdadeira' : 'falsa'}`
                    : `Selecionar valoração P=${boolLabel(row.p)}, Q=${boolLabel(row.q)}: F₁=${boolLabel(row.f1)}, F₂=${boolLabel(row.f2)}`;

                return (
                  <tr
                    key={row.key}
                    tabIndex={0}
                    role="button"
                    aria-pressed={isActive}
                    aria-label={rowLabel}
                    onClick={() => handleSelectRow(row)}
                    onKeyDown={(e) => handleRowKeyDown(e, row)}
                    style={{
                      cursor: 'pointer',
                      backgroundColor: rowBg,
                      borderBottom: '1px solid var(--line)',
                      boxShadow: isActive
                        ? `inset 3px 0 0 ${isWarnRow ? 'var(--warn)' : 'var(--accent)'}`
                        : undefined,
                    }}
                  >
                    <td
                      style={{
                        padding: '9px 4px',
                        textAlign: 'center',
                        color: isActive
                          ? isWarnRow
                            ? 'var(--warn)'
                            : 'var(--accent)'
                          : 'transparent',
                        fontWeight: 700,
                      }}
                      aria-hidden="true"
                    >
                      ▸
                    </td>
                    <td
                      style={{
                        padding: '9px 6px',
                        textAlign: 'center',
                        fontWeight: isActive ? 700 : 500,
                        color: row.p ? 'var(--ink)' : 'var(--muted)',
                      }}
                    >
                      {boolLabel(row.p)}
                    </td>
                    <td
                      style={{
                        padding: '9px 6px',
                        textAlign: 'center',
                        fontWeight: isActive ? 700 : 500,
                        color: row.q ? 'var(--ink)' : 'var(--muted)',
                      }}
                    >
                      {boolLabel(row.q)}
                    </td>

                    {row.kind === 'sat' ? (
                      <>
                        <td
                          style={{
                            padding: '9px 6px',
                            textAlign: 'center',
                            fontWeight: isActive ? 700 : 500,
                            color: row.r ? 'var(--ink)' : 'var(--muted)',
                          }}
                        >
                          {boolLabel(row.r)}
                        </td>
                        {row.clauseValues.map((cVal, cIdx) => (
                          <td
                            key={cIdx}
                            style={{
                              padding: '9px 4px',
                              textAlign: 'center',
                              color: cVal ? 'var(--ok)' : 'var(--warn)',
                              fontWeight: cVal ? 500 : 700,
                            }}
                          >
                            {boolLabel(cVal)}
                          </td>
                        ))}
                        <td style={{ padding: '9px 6px', textAlign: 'center' }}>
                          <TruthBadge
                            value={row.value}
                            emphasize
                            mark={row.value ? 'ok' : 'warn'}
                          />
                        </td>
                      </>
                    ) : (
                      <>
                        <td style={{ padding: '9px 6px', textAlign: 'center' }}>
                          <TruthBadge value={row.f1} emphasize={isActive} />
                        </td>
                        <td style={{ padding: '9px 6px', textAlign: 'center' }}>
                          <TruthBadge value={row.f2} emphasize={isActive} />
                        </td>
                        <td style={{ padding: '9px 6px', textAlign: 'center' }}>
                          <TruthBadge
                            value={row.equivalent}
                            emphasize
                            mark={row.equivalent ? 'ok' : 'warn'}
                          />
                        </td>
                      </>
                    )}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </VizPanel>

        {/* Painel 2 — Decomposição Cláusula a Cláusula (SAT) ou Avaliação Passo a Passo (Equivalência) */}
        {state.preset === 'sat-3cnf' && analysis.satEvaluation ? (
          <VizPanel
            title="Decomposição Cláusula a Cláusula (3-CNF)"
            subtitle={`Valoração atual: (P=${boolLabel(state.p)}, Q=${boolLabel(state.q)}, R=${boolLabel(state.r)})`}
            caption="Em Forma Normal Conjuntiva (CNF), a fórmula global Φ é verdadeira se e somente se TODAS as cláusulas forem satisfeitas (ao menos 1 literal V por cláusula)."
          >
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              {analysis.satEvaluation.clauses.map((clause) => (
                <div
                  key={clause.id}
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: '6px 10px',
                    padding: '8px 10px',
                    borderRadius: 'var(--radius-sm)',
                    borderLeft: `3px solid ${clause.satisfied ? 'var(--ok)' : 'var(--warn)'}`,
                    backgroundColor: clause.satisfied
                      ? 'color-mix(in srgb, var(--ok-soft) 55%, transparent)'
                      : 'var(--warn-soft)',
                  }}
                >
                  <div
                    style={{
                      display: 'inline-flex',
                      flexWrap: 'wrap',
                      alignItems: 'center',
                      gap: '6px',
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.82rem',
                    }}
                  >
                    <strong style={{ color: 'var(--ink)' }}>{clause.label}:</strong>
                    <span style={{ color: 'var(--muted)' }}>(</span>
                    {clause.literals.map((lit, lIdx) => (
                      <span
                        key={`${clause.id}-${lit.variable}`}
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: '5px',
                        }}
                      >
                        <span
                          style={{
                            padding: '1px 6px',
                            borderRadius: 'var(--radius-xs)',
                            fontWeight: lit.value ? 700 : 500,
                            backgroundColor: lit.value
                              ? 'var(--ok-soft)'
                              : 'var(--paper)',
                            color: lit.value
                              ? 'var(--ok)'
                              : clause.satisfied
                                ? 'var(--muted)'
                                : 'var(--warn)',
                            border: `1px solid ${
                              lit.value
                                ? 'var(--ok)'
                                : clause.satisfied
                                  ? 'var(--line)'
                                  : 'var(--warn)'
                            }`,
                          }}
                        >
                          {lit.label}={boolLabel(lit.value)}
                        </span>
                        {lIdx < 2 && (
                          <span style={{ color: 'var(--muted)' }}>∨</span>
                        )}
                      </span>
                    ))}
                    <span style={{ color: 'var(--muted)' }}>)</span>
                  </div>

                  <span
                    style={{
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.76rem',
                      fontWeight: 700,
                      color: clause.satisfied ? 'var(--ok)' : 'var(--warn)',
                    }}
                  >
                    {clause.satisfied ? 'Satisfeita ✓' : 'Violada ✗'}
                  </span>
                </div>
              ))}

              <div
                style={{
                  paddingTop: '8px',
                  borderTop: '1px solid var(--line)',
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'baseline',
                    marginBottom: '4px',
                    fontSize: '0.75rem',
                    color: 'var(--muted)',
                  }}
                >
                  <span>Espaço das 2³ = 8 valorações (clique para saltar)</span>
                  <strong
                    style={{
                      fontFamily: 'var(--font-mono)',
                      color: 'var(--ink)',
                      fontVariantNumeric: 'tabular-nums',
                    }}
                  >
                    {analysis.trueCount} / 8 modelos
                  </strong>
                </div>
                <SatSpaceStripSvg
                  rows={analysis.rows as SatRow[]}
                  activeRowIndex={analysis.activeRowIndex}
                  onSelectRow={handleSelectRow}
                />
              </div>
            </div>
          </VizPanel>
        ) : (
          <VizPanel
            title="Avaliação Passo a Passo e Perfil de Verdade"
            subtitle={`Substituição direta em (P=${boolLabel(state.p)}, Q=${boolLabel(state.q)})`}
            caption={
              analysis.isGloballyEquivalent
                ? 'Clique em qualquer coluna do diagrama acima para inspecionar a coincidência de F₁ e F₂ nas 4 valorações.'
                : 'Colunas tracejadas em laranja/terracota sinalizam os contraexemplos (V, F) e (F, V) onde F₁ ≠ F₂.'
            }
          >
            {equivalenceSteps && analysis.activeRow.kind === 'equivalence' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                <div
                  style={{
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '6px',
                    paddingBottom: '10px',
                    borderBottom: '1px solid var(--line)',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.82rem',
                    fontVariantNumeric: 'tabular-nums',
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      flexWrap: 'wrap',
                      justifyContent: 'space-between',
                      gap: '4px 10px',
                      paddingLeft: '8px',
                      borderLeft: `3px solid ${CHART_COLORS[0]}`,
                    }}
                  >
                    <span style={{ color: 'var(--muted)' }}>
                      F₁ = {equivalenceSteps.f1Expression}
                    </span>
                    <strong style={{ color: 'var(--ink)' }}>
                      {equivalenceSteps.f1Substitution}
                    </strong>
                  </div>

                  <div
                    style={{
                      display: 'flex',
                      flexWrap: 'wrap',
                      justifyContent: 'space-between',
                      gap: '4px 10px',
                      paddingLeft: '8px',
                      borderLeft: `3px solid ${CHART_COLORS[1]}`,
                    }}
                  >
                    <span style={{ color: 'var(--muted)' }}>
                      F₂ = {equivalenceSteps.f2Expression}
                    </span>
                    <strong style={{ color: 'var(--ink)' }}>
                      {equivalenceSteps.f2Substitution}
                    </strong>
                  </div>

                  <div
                    style={{
                      display: 'flex',
                      flexWrap: 'wrap',
                      justifyContent: 'space-between',
                      gap: '4px 10px',
                      paddingLeft: '8px',
                      borderLeft: `3px solid ${
                        analysis.activeRow.equivalent ? 'var(--ok)' : 'var(--warn)'
                      }`,
                    }}
                  >
                    <span style={{ color: 'var(--muted)' }}>Comparação F₁ ↔ F₂</span>
                    <strong
                      style={{
                        color: analysis.activeRow.equivalent
                          ? 'var(--ok)'
                          : 'var(--warn)',
                      }}
                    >
                      {boolLabel(analysis.activeRow.f1)} ↔{' '}
                      {boolLabel(analysis.activeRow.f2)} ={' '}
                      {boolLabel(analysis.activeRow.equivalent)}{' '}
                      {analysis.activeRow.equivalent
                        ? '(coincidem ✓)'
                        : '(contraexemplo ✗)'}
                    </strong>
                  </div>
                </div>

                <EquivalenceComparisonSvg
                  rows={analysis.rows as EquivalenceRow[]}
                  activeRowIndex={analysis.activeRowIndex}
                  f1Label={analysis.presetDef.f1Label ?? 'F₁'}
                  f2Label={analysis.presetDef.f2Label ?? 'F₂'}
                  onSelectRow={handleSelectRow}
                />
              </div>
            )}
          </VizPanel>
        )}
      </div>
    </LabShell>
  );
}

export const truthTableSatWidget: WidgetDefinition<TruthTableSatProps> = {
  id: 'truth-table-sat',
  bookSlug: 'matematica-discreta',
  kind: 'interactive_lab',
  title: 'Tabelas-Verdade, Equivalências e Satisfatibilidade (SAT)',
  propsSchema: truthTableSatPropsSchema,
  defaultProps: DEFAULT_TRUTH_TABLE_SAT_PROPS,
  Component: TruthTableSatLab,
};
