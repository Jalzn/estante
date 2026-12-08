import type { CSSProperties, JSX, ReactNode } from 'react';

export type KpiTone = 'neutral' | 'ok' | 'warn' | 'accent' | 'danger' | 'info';

export interface KpiCardProps {
  label: string;
  value: ReactNode;
  sublabel?: ReactNode;
  tone?: KpiTone;
  className?: string;
}

export function KpiCard({
  label,
  value,
  sublabel,
  tone = 'neutral',
  className,
}: KpiCardProps): JSX.Element {
  const classes = `wlab-kpi-card wlab-kpi-card--${tone}${className ? ` ${className}` : ''}`;
  return (
    <div className={classes}>
      <span className="wlab-kpi-label">{label}</span>
      <span className="wlab-kpi-value">{value}</span>
      {sublabel !== undefined && sublabel !== null && (
        <span className="wlab-kpi-sublabel">{sublabel}</span>
      )}
    </div>
  );
}

export interface KpiStripProps {
  ariaLabel?: string;
  columns?: number;
  className?: string;
  children: ReactNode;
}

/**
 * Faixa horizontal plana de métricas em tempo real (`aria-live="polite"`, `tabular-nums`).
 */
export function KpiStrip({
  ariaLabel = 'Indicadores calculados',
  columns,
  className,
  children,
}: KpiStripProps): JSX.Element {
  const style: CSSProperties | undefined = columns
    ? { gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }
    : undefined;

  return (
    <div
      className={className ? `wlab-kpi-strip ${className}` : 'wlab-kpi-strip'}
      role="group"
      aria-label={ariaLabel}
      aria-live="polite"
      style={style}
    >
      {children}
    </div>
  );
}
