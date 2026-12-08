import { type JSX, type ReactNode, useId } from 'react';
import { formatPt } from './format';

export interface ControlsGridProps {
  cols?: 2 | 3;
  className?: string;
  children: ReactNode;
}

/**
 * Grade responsiva para agrupar controles de parâmetros (2 ou 3 colunas em Desktop,
 * 1 coluna em Mobile).
 */
export function ControlsGrid({
  cols = 2,
  className,
  children,
}: ControlsGridProps): JSX.Element {
  const baseClass = `wlab-controls-grid wlab-controls-grid--${cols}`;
  return (
    <div className={className ? `${baseClass} ${className}` : baseClass}>
      {children}
    </div>
  );
}

export interface ParamSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (value: number) => void;
  formatValue?: (value: number) => string;
  unit?: string;
  decimals?: number;
  hint?: string;
  showBounds?: boolean;
  disabled?: boolean;
  id?: string;
  className?: string;
}

/**
 * Controle deslizante acessível com `useId()`, pill monoespaçada (`tabular-nums`)
 * e alvo tátil nativo de 44px em dispositivos móveis.
 */
export function ParamSlider({
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
  formatValue,
  unit,
  decimals,
  hint,
  showBounds = false,
  disabled = false,
  id,
  className,
}: ParamSliderProps): JSX.Element {
  const autoId = useId();
  const inputId = id ?? autoId;
  const hintId = hint ? `${inputId}-hint` : undefined;

  const inferredDecimals =
    decimals !== undefined
      ? decimals
      : Number.isInteger(step)
        ? 0
        : Math.min(4, String(step).split('.')[1]?.length ?? 2);

  const renderVal = (v: number): string => {
    if (formatValue) {
      return formatValue(v);
    }
    const base = formatPt(v, inferredDecimals);
    return unit ? `${base} ${unit}` : base;
  };

  const formattedCurrent = renderVal(value);

  return (
    <div className={className ? `wlab-slider ${className}` : 'wlab-slider'}>
      <div className="wlab-slider-header">
        <label htmlFor={inputId} className="wlab-slider-label">
          {label}
        </label>
        <span className="wlab-slider-pill" aria-hidden="true">
          {formattedCurrent}
        </span>
      </div>

      <div className="wlab-slider-track-wrap">
        <input
          id={inputId}
          type="range"
          className="wlab-slider-input"
          min={min}
          max={max}
          step={step}
          value={value}
          disabled={disabled}
          aria-valuetext={formattedCurrent}
          aria-describedby={hintId}
          onChange={(e) => {
            const next = Number(e.target.value);
            if (!Number.isNaN(next)) {
              onChange(next);
            }
          }}
        />
      </div>

      {showBounds && (
        <div className="wlab-slider-bounds" aria-hidden="true">
          <span>{renderVal(min)}</span>
          <span>{renderVal(max)}</span>
        </div>
      )}

      {hint && (
        <p id={hintId} className="wlab-slider-hint">
          {hint}
        </p>
      )}
    </div>
  );
}
