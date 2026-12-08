import {
  type Dispatch,
  type JSX,
  type ReactNode,
  type SetStateAction,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';

export interface LabPresetItem {
  id: string;
  label: string;
  title?: string;
}

export interface LabShellProps {
  ariaLabel: string;
  title?: string;
  subtitle?: string;
  presets?: readonly LabPresetItem[];
  activePresetId?: string | null;
  onSelectPreset?: (presetId: string) => void;
  onReset?: () => void;
  resetLabel?: string;
  resetDisabled?: boolean;
  headerExtra?: ReactNode;
  footer?: ReactNode;
  className?: string;
  children: ReactNode;
}

/**
 * Sincroniza estado interno de um widget com `props` externas (ex.: edição JSON
 * no Sandbox ou mudança de capítulo) sem sobrescrever edições locais em re-renders
 * com valores equivalentes.
 */
export function useSyncedProps<T>(
  externalProps: T,
): [T, Dispatch<SetStateAction<T>>, () => void] {
  const serialized = useMemo(() => JSON.stringify(externalProps), [externalProps]);
  const latestExternalRef = useRef<T>(externalProps);
  latestExternalRef.current = externalProps;

  const [state, setState] = useState<T>(externalProps);
  const lastSyncedSerializedRef = useRef<string>(serialized);

  useEffect(() => {
    if (lastSyncedSerializedRef.current !== serialized) {
      lastSyncedSerializedRef.current = serialized;
      setState(latestExternalRef.current);
    }
  }, [serialized]);

  const reset = useCallback(() => {
    setState(latestExternalRef.current);
  }, []);

  return [state, setState, reset];
}

/**
 * Contêiner principal (palco único Nível 3) para laboratórios interativos.
 * Oferece barra de presets com `aria-pressed` e botão único `"Restaurar padrão"`.
 */
export function LabShell({
  ariaLabel,
  title,
  subtitle,
  presets,
  activePresetId = null,
  onSelectPreset,
  onReset,
  resetLabel = 'Restaurar padrão',
  resetDisabled = false,
  headerExtra,
  footer,
  className,
  children,
}: LabShellProps): JSX.Element {
  const hasPresets = Boolean(presets && presets.length > 0 && onSelectPreset);
  const showToolbar = hasPresets || Boolean(onReset);

  return (
    <div
      className={className ? `wlab-shell ${className}` : 'wlab-shell'}
      role="region"
      aria-label={ariaLabel}
    >
      {(title || subtitle || headerExtra) && (
        <div className="wlab-header">
          {(title || subtitle) && (
            <div>
              {title && <h4 className="wlab-title">{title}</h4>}
              {subtitle && <p className="wlab-subtitle">{subtitle}</p>}
            </div>
          )}
          {headerExtra}
        </div>
      )}

      {showToolbar && (
        <div className="wlab-toolbar" role="toolbar" aria-label="Cenários e restauração">
          {hasPresets && presets && onSelectPreset && (
            <div className="wlab-presets" role="group" aria-label="Cenários pré-definidos">
              {presets.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  className="wlab-preset-btn"
                  aria-pressed={activePresetId === preset.id}
                  title={preset.title}
                  onClick={() => onSelectPreset(preset.id)}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          )}

          {onReset && (
            <button
              type="button"
              className="wlab-reset-btn"
              disabled={resetDisabled}
              onClick={onReset}
            >
              {resetLabel}
            </button>
          )}
        </div>
      )}

      {children}

      {footer && <div className="wlab-footer">{footer}</div>}
    </div>
  );
}
