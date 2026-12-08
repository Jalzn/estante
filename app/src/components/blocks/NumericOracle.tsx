import {
  useEffect,
  useId,
  useMemo,
  useState,
  type FormEvent,
  type JSX,
} from 'react';
import type { NumericCheck } from '../../schema';
import {
  evaluateMathExpression,
  evaluateNumericCheck,
  normalizeMathInput,
  type NumericCheckResult,
} from '../../lib/mathEval';
import { InlineRenderer } from '../InlineRenderer';
import type { BlockRenderContext } from './types';

export interface NumericOracleProps {
  itemId: string;
  spec: NumericCheck;
  context: BlockRenderContext;
}

const PLAIN_NUMBER_RE = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$/;

function formatNumberPt(value: number): string {
  if (!Number.isFinite(value)) return String(value);
  if (value === 0) return '0';
  const abs = Math.abs(value);
  if (abs >= 1e6 || (abs > 0 && abs < 1e-4)) {
    return value.toExponential(4).replace('.', ',');
  }
  return new Intl.NumberFormat('pt-BR', {
    maximumSignificantDigits: 6,
    useGrouping: false,
  }).format(value);
}

export function NumericOracle({
  itemId,
  spec,
  context,
}: NumericOracleProps): JSX.Element {
  const instanceId = useId();
  const inputId = `${instanceId}-oracle-input`;

  const [raw, setRaw] = useState('');
  const [result, setResult] = useState<NumericCheckResult | null>(null);

  useEffect(() => {
    setRaw('');
    setResult(null);
  }, [itemId]);

  const symbolicPreview = useMemo(() => {
    const trimmed = raw.trim();
    if (!trimmed) return null;
    const normalized = normalizeMathInput(trimmed);
    if (PLAIN_NUMBER_RE.test(normalized)) return null;
    const evaluated = evaluateMathExpression(trimmed);
    if (!evaluated.ok) return null;
    return evaluated.value;
  }, [raw]);

  const handleInputChange = (nextValue: string) => {
    setRaw(nextValue);
    if (result !== null) {
      setResult(null);
    }
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (raw.trim().length === 0) return;
    setResult(evaluateNumericCheck(raw, spec));
  };

  return (
    <form
      className="numeric-oracle"
      onSubmit={handleSubmit}
      noValidate
      aria-label="Conferir valor final"
    >
      <label htmlFor={inputId} className="numeric-oracle-label">
        Conferir valor final (opcional)
      </label>

      <div className="numeric-oracle-row">
        <div className="numeric-oracle-input-wrap">
          <input
            id={inputId}
            type="text"
            inputMode="decimal"
            autoComplete="off"
            spellCheck={false}
            className="numeric-oracle-input"
            value={raw}
            placeholder={spec.placeholder ?? 'Ex.: 0,707 ou 1/sqrt(2)'}
            onChange={(event) => handleInputChange(event.target.value)}
          />
          {spec.unit && (
            <span
              className="numeric-oracle-unit"
              aria-label={`Unidade: ${spec.unit}`}
            >
              {spec.unit}
            </span>
          )}
        </div>

        <button
          type="submit"
          className="numeric-oracle-btn"
          disabled={raw.trim().length === 0}
        >
          Conferir
        </button>
      </div>

      {symbolicPreview !== null && (
        <div className="numeric-oracle-preview" aria-live="polite">
          Valor interpretado:{' '}
          <strong className="numeric-oracle-value tabular-nums">
            ≈ {formatNumberPt(symbolicPreview)}
            {spec.unit ? ` ${spec.unit}` : ''}
          </strong>
        </div>
      )}

      {result && (
        <div
          className={`numeric-oracle-feedback numeric-oracle-feedback--${result.kind}`}
          role="status"
          aria-live="polite"
        >
          {result.kind === 'correct' && (
            <p className="numeric-oracle-status">
              ✓ Confere com o gabarito
              {spec.unit ? ` (${formatNumberPt(result.parsedValue)} ${spec.unit})` : ''}
            </p>
          )}

          {result.kind === 'trap' && (
            <>
              <p className="numeric-oracle-status">
                Não confere — armadilha comum identificada:
              </p>
              <p className="numeric-oracle-body">
                <InlineRenderer text={result.feedback} context={context} />
              </p>
            </>
          )}

          {result.kind === 'incorrect' && (
            <p className="numeric-oracle-body">
              Não confere — revise a conta no papel ou consulte uma dica.
            </p>
          )}

          {result.kind === 'invalid' && (
            <p className="numeric-oracle-body">{result.error}</p>
          )}
        </div>
      )}
    </form>
  );
}
