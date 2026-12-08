import {
  Component,
  type ErrorInfo,
  type JSX,
  type ReactNode,
  useEffect,
  useState,
} from 'react';
import { hasWidget, loadWidget } from '../../widgets/registry';
import type { WidgetDefinition } from '../../widgets/types';

interface ErrorBoundaryProps {
  widgetId: string;
  fallbackSummary?: string;
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class WidgetErrorBoundary extends Component<
  ErrorBoundaryProps,
  ErrorBoundaryState
> {
  public override state: ErrorBoundaryState = {
    hasError: false,
    errorMessage: '',
  };

  public static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error.message || 'Erro desconhecido ao renderizar o componente.',
    };
  }

  public override componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Falha contida no ErrorBoundary para não comprometer o restante do capítulo.
  }

  public override render(): ReactNode {
    if (this.state.hasError) {
      return (
        <div
          className="widget-host-error"
          role="alert"
          style={{
            padding: '16px 18px',
            borderRadius: 'var(--radius-md)',
            border: '1px solid var(--danger)',
            backgroundColor: 'var(--danger-soft)',
            color: 'var(--ink)',
            fontFamily: 'var(--font-sans)',
            fontSize: '0.88rem',
          }}
        >
          <strong>
            Não foi possível renderizar o componente “{this.props.widgetId}”.
          </strong>
          {this.props.fallbackSummary && (
            <p style={{ margin: '8px 0 0', color: 'var(--muted)' }}>
              {this.props.fallbackSummary}
            </p>
          )}
          <p
            style={{
              margin: '8px 0 0',
              fontFamily: 'var(--font-mono)',
              fontSize: '0.78rem',
              color: 'var(--danger)',
            }}
          >
            {this.state.errorMessage}
          </p>
        </div>
      );
    }

    return this.props.children;
  }
}

export interface WidgetHostProps {
  widgetId: string;
  props?: Record<string, unknown>;
  extraProps?: Record<string, unknown>;
  fallbackSummary?: string;
  /** Alias retrocompatível para `fallbackSummary`. */
  fallbackLabel?: string;
}

type WidgetLoadState =
  | { status: 'loading'; widgetId: string }
  | { status: 'ready'; widgetId: string; definition: WidgetDefinition<any> }
  | { status: 'not-found'; widgetId: string }
  | { status: 'error'; widgetId: string; message: string };

/**
 * Carrega sob demanda um widget registrado em `widgetManifest`, valida suas props
 * com Zod e o renderiza dentro de um `WidgetErrorBoundary`.
 */
export function WidgetHost({
  widgetId,
  props,
  extraProps,
  fallbackSummary,
  fallbackLabel,
}: WidgetHostProps): JSX.Element {
  const effectiveFallback = fallbackSummary ?? fallbackLabel;
  const [retryTick, setRetryTick] = useState(0);
  const [loadState, setLoadState] = useState<WidgetLoadState>(() =>
    hasWidget(widgetId)
      ? { status: 'loading', widgetId }
      : { status: 'not-found', widgetId },
  );

  useEffect(() => {
    let cancelled = false;

    if (!hasWidget(widgetId)) {
      setLoadState({ status: 'not-found', widgetId });
      return () => {
        cancelled = true;
      };
    }

    setLoadState((prev) =>
      prev.status === 'ready' && prev.widgetId === widgetId
        ? prev
        : { status: 'loading', widgetId },
    );

    loadWidget(widgetId)
      .then((definition) => {
        if (cancelled) {
          return;
        }
        if (!definition) {
          setLoadState({ status: 'not-found', widgetId });
          return;
        }
        setLoadState({ status: 'ready', widgetId, definition });
      })
      .catch((err: unknown) => {
        if (cancelled) {
          return;
        }
        const message =
          err instanceof Error
            ? err.message
            : 'Falha ao carregar o módulo do componente interativo.';
        setLoadState({ status: 'error', widgetId, message });
      });

    return () => {
      cancelled = true;
    };
  }, [widgetId, retryTick]);

  if (loadState.status === 'not-found') {
    return (
      <div
        className="widget-host-not-found"
        role="alert"
        style={{
          padding: '16px 18px',
          borderRadius: 'var(--radius-md)',
          border: '1px dashed var(--border-strong)',
          backgroundColor: 'var(--surface)',
          color: 'var(--ink)',
          fontFamily: 'var(--font-sans)',
          fontSize: '0.88rem',
        }}
      >
        <strong>Componente não registrado:</strong> <code>{widgetId}</code>
        {effectiveFallback && (
          <p style={{ margin: '8px 0 0', color: 'var(--muted)' }}>
            {effectiveFallback}
          </p>
        )}
      </div>
    );
  }

  if (loadState.status === 'error') {
    return (
      <div
        className="widget-host-error"
        role="alert"
        style={{
          padding: '16px 18px',
          borderRadius: 'var(--radius-md)',
          border: '1px solid var(--danger)',
          backgroundColor: 'var(--danger-soft)',
          color: 'var(--ink)',
          fontFamily: 'var(--font-sans)',
          fontSize: '0.88rem',
        }}
      >
        <strong>Não foi possível carregar o componente “{widgetId}”.</strong>
        {effectiveFallback && (
          <p style={{ margin: '8px 0 0', color: 'var(--muted)' }}>
            {effectiveFallback}
          </p>
        )}
        <p
          style={{
            margin: '8px 0 0',
            fontFamily: 'var(--font-mono)',
            fontSize: '0.78rem',
            color: 'var(--danger)',
          }}
        >
          {loadState.message}
        </p>
        <button
          type="button"
          className="widget-host-retry-btn"
          onClick={() => setRetryTick((tick) => tick + 1)}
          style={{
            marginTop: '12px',
            minHeight: '36px',
            padding: '6px 12px',
            borderRadius: 'var(--radius-sm)',
            border: '1px solid var(--border-strong)',
            backgroundColor: 'var(--paper)',
            color: 'var(--ink)',
            fontFamily: 'var(--font-sans)',
            fontSize: '0.82rem',
            fontWeight: 600,
            cursor: 'pointer',
          }}
        >
          Tentar novamente
        </button>
      </div>
    );
  }

  if (loadState.status === 'loading' || loadState.widgetId !== widgetId) {
    return (
      <div
        className="widget-host-skeleton"
        role="status"
        aria-busy="true"
        aria-label={`Carregando componente interativo ${widgetId}`}
      >
        <div className="widget-host-skeleton-bar" aria-hidden="true" />
        <div className="widget-host-skeleton-stage" aria-hidden="true" />
        <span className="widget-host-skeleton-label">
          Carregando laboratório interativo…
        </span>
      </div>
    );
  }

  const def = loadState.definition;
  const parsed = def.propsSchema.safeParse(props ?? {});
  const resolvedProps: Record<string, unknown> = parsed.success
    ? { ...(parsed.data as Record<string, unknown>), ...(extraProps ?? {}) }
    : {
        ...(def.defaultProps as Record<string, unknown>),
        ...(props ?? {}),
        ...(extraProps ?? {}),
      };

  const WidgetComponent = def.Component;

  return (
    <WidgetErrorBoundary
      key={widgetId}
      widgetId={widgetId}
      fallbackSummary={effectiveFallback}
    >
      <WidgetComponent {...resolvedProps} />
    </WidgetErrorBoundary>
  );
}
