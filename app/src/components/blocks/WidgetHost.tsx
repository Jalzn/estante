import { Component, type ErrorInfo, type JSX, type ReactNode } from 'react';
import { getWidget } from '../../widgets/registry';

interface ErrorBoundaryProps {
  widgetId: string;
  fallbackLabel?: string;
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
            Não foi possível carregar o componente “{this.props.widgetId}”.
          </strong>
          {this.props.fallbackLabel && (
            <p style={{ margin: '8px 0 0', color: 'var(--muted)' }}>
              {this.props.fallbackLabel}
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
  fallbackLabel?: string;
}

/**
 * Localiza um widget registrado em `widgetRegistry`, valida suas props com Zod
 * e o renderiza dentro de um `WidgetErrorBoundary`.
 */
export function WidgetHost({
  widgetId,
  props,
  extraProps,
  fallbackLabel,
}: WidgetHostProps): JSX.Element {
  const widget = getWidget(widgetId);

  if (!widget) {
    return (
      <div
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
        {fallbackLabel && (
          <p style={{ margin: '8px 0 0', color: 'var(--muted)' }}>
            {fallbackLabel}
          </p>
        )}
      </div>
    );
  }

  const parsed = widget.propsSchema.safeParse(props ?? {});
  const resolvedProps: Record<string, unknown> = parsed.success
    ? { ...(parsed.data as Record<string, unknown>), ...(extraProps ?? {}) }
    : {
        ...(widget.defaultProps as Record<string, unknown>),
        ...(props ?? {}),
        ...(extraProps ?? {}),
      };

  const WidgetComponent = widget.Component;

  return (
    <WidgetErrorBoundary widgetId={widgetId} fallbackLabel={fallbackLabel}>
      <WidgetComponent {...resolvedProps} />
    </WidgetErrorBoundary>
  );
}
