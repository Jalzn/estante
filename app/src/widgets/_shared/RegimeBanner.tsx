import type { JSX, ReactNode } from 'react';

export type RegimeTone = 'neutral' | 'ok' | 'warn' | 'danger' | 'info' | 'accent';

export interface RegimeBannerProps {
  tone?: RegimeTone;
  tag: string;
  meta?: ReactNode;
  className?: string;
  children: ReactNode;
}

/**
 * Faixa semântica discreta (`role="status"`, `aria-live="polite"`) para anunciar
 * mudanças qualitativas de regime ao ajustar parâmetros do laboratório.
 */
export function RegimeBanner({
  tone = 'neutral',
  tag,
  meta,
  className,
  children,
}: RegimeBannerProps): JSX.Element {
  const classes = `wlab-regime-banner wlab-regime-banner--${tone}${
    className ? ` ${className}` : ''
  }`;

  return (
    <div className={classes} role="status" aria-live="polite">
      <div className="wlab-regime-main">
        <span className="wlab-regime-tag">{tag}</span>
        <span className="wlab-regime-text">{children}</span>
      </div>
      {meta !== undefined && meta !== null && (
        <span className="wlab-regime-meta">{meta}</span>
      )}
    </div>
  );
}
