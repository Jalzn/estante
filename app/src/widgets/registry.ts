import type { z } from 'zod';
import { doubleDescentLabWidget } from './fundamentos-dl-mlp/double-descent-lab';
import { initVarianceLabWidget } from './fundamentos-dl-mlp/init-variance-lab';
import { klDivergenceLabWidget } from './fundamentos-dl-mlp/kl-divergence-lab';
import { linearTransformLabWidget } from './fundamentos-dl-mlp/linear-transform-lab';
import { optimizerContourLabWidget } from './fundamentos-dl-mlp/optimizer-contour-lab';
import { reluFoldingLabWidget } from './fundamentos-dl-mlp/relu-folding-lab';
import { svdGeometryLabWidget } from './fundamentos-dl-mlp/svd-geometry-lab';
import { taylorHessianLabWidget } from './fundamentos-dl-mlp/taylor-hessian-lab';
import { universalApproxLabWidget } from './fundamentos-dl-mlp/universal-approx-lab';
import { cadreTournamentLabWidget } from './china-moderna/cadre-tournament-lab';
import { chinaDemographicPyramidLabWidget } from './china-moderna/china-demographic-pyramid-lab';
import { chinaInequalityLabWidget } from './china-moderna/china-inequality-lab';
import { chinaMacroRebalanceLabWidget } from './china-moderna/china-macro-rebalance-lab';
import { dualTrackPriceLabWidget } from './china-moderna/dual-track-price-lab';
import { geoeconomicChokepointLabWidget } from './china-moderna/geoeconomic-chokepoint-lab';
import type { WidgetDefinition } from './types';

export const widgetRegistry: Record<string, WidgetDefinition<any>> = {
  [linearTransformLabWidget.id]: linearTransformLabWidget,
  [svdGeometryLabWidget.id]: svdGeometryLabWidget,
  [taylorHessianLabWidget.id]: taylorHessianLabWidget,
  [klDivergenceLabWidget.id]: klDivergenceLabWidget,
  [reluFoldingLabWidget.id]: reluFoldingLabWidget,
  [universalApproxLabWidget.id]: universalApproxLabWidget,
  [initVarianceLabWidget.id]: initVarianceLabWidget,
  [optimizerContourLabWidget.id]: optimizerContourLabWidget,
  [doubleDescentLabWidget.id]: doubleDescentLabWidget,
  [cadreTournamentLabWidget.id]: cadreTournamentLabWidget,
  [dualTrackPriceLabWidget.id]: dualTrackPriceLabWidget,
  [chinaMacroRebalanceLabWidget.id]: chinaMacroRebalanceLabWidget,
  [chinaInequalityLabWidget.id]: chinaInequalityLabWidget,
  [chinaDemographicPyramidLabWidget.id]: chinaDemographicPyramidLabWidget,
  [geoeconomicChokepointLabWidget.id]: geoeconomicChokepointLabWidget,
};

export function getWidget(id: string): WidgetDefinition<any> | undefined {
  return widgetRegistry[id];
}

export function listWidgets(): WidgetDefinition<any>[] {
  return Object.values(widgetRegistry);
}

export type WidgetPropsValidationResult =
  | { success: true; data: unknown }
  | { success: false; error: string; issues: z.ZodIssue[] };

export function validateWidgetProps(
  id: string,
  props: unknown,
): WidgetPropsValidationResult {
  const widget = getWidget(id);
  if (!widget) {
    return {
      success: false,
      error: `Widget "${id}" não encontrado no widgetRegistry.`,
      issues: [],
    };
  }

  const candidate = props === undefined ? {} : props;
  const parsed = widget.propsSchema.safeParse(candidate);
  if (!parsed.success) {
    const details = parsed.error.issues
      .map((issue) => {
        const path = issue.path.length > 0 ? issue.path.join('.') : '(raiz)';
        return `${path}: ${issue.message}`;
      })
      .join('; ');
    return {
      success: false,
      error: `Props inválidas para o widget "${id}": ${details}`,
      issues: parsed.error.issues,
    };
  }

  return {
    success: true,
    data: parsed.data,
  };
}
