import type { ComponentType } from 'react';
import type { z } from 'zod';

export type WidgetKind = 'interactive_lab' | 'diagram' | 'animation';

export interface WidgetDefinition<TProps = Record<string, unknown>> {
  id: string;
  bookSlug: string;
  kind: WidgetKind;
  title: string;
  propsSchema: z.ZodType<TProps, z.ZodTypeDef, unknown>;
  defaultProps: TProps;
  Component: ComponentType<TProps>;
}

export interface AnimationStepSyncProps {
  activeStepIndex?: number;
}

export function isWidgetDefinition(value: unknown): value is WidgetDefinition<any> {
  if (!value || typeof value !== 'object') {
    return false;
  }
  const candidate = value as Record<string, unknown>;
  return (
    typeof candidate.id === 'string' &&
    typeof candidate.bookSlug === 'string' &&
    (candidate.kind === 'interactive_lab' ||
      candidate.kind === 'diagram' ||
      candidate.kind === 'animation') &&
    typeof candidate.title === 'string' &&
    typeof candidate.Component === 'function' &&
    typeof candidate.propsSchema === 'object' &&
    candidate.propsSchema !== null &&
    'safeParse' in candidate.propsSchema &&
    typeof (candidate.propsSchema as { safeParse?: unknown }).safeParse === 'function' &&
    typeof candidate.defaultProps === 'object' &&
    candidate.defaultProps !== null
  );
}
