/**
 * Registro SÍNCRONO de widgets — uso exclusivo de scripts CLI em Node
 * (ex.: `scripts/validate-book.ts`).
 *
 * IMPORTANTE: Nenhum arquivo alcançável a partir de `app/src/main.tsx` deve
 * importar este módulo; o bundle do navegador utiliza o registro 100% lazy
 * em `app/src/widgets/registry.ts`.
 */
import type { z } from 'zod';
import type { WidgetDefinition } from './types';
import { linearSystemGeometryWidget } from './algebra-linear/linear-system-geometry';
import { linearTransform2dWidget } from './algebra-linear/linear-transform-2d';
import { eigenExplorer2dWidget } from './algebra-linear/eigen-explorer-2d';
import { quadraticFormSpectrumWidget } from './algebra-linear/quadratic-form-spectrum';
import { leastSquaresProjWidget } from './algebra-linear/least-squares-proj';
import { svdGeometryLabWidget } from './algebra-linear/svd-geometry-lab';
import { dualTrackReformWidget } from './china-moderna/dual-track-reform';
import { chinaMacroRebalanceWidget } from './china-moderna/china-macro-rebalance';
import { bpeTokenizerLabWidget } from './transformers-llms/bpe-tokenizer-lab';
import { attentionMatrixLabWidget } from './transformers-llms/attention-matrix-lab';
import { ropeRotationLabWidget } from './transformers-llms/rope-rotation-lab';
import { scalingBudgetLabWidget } from './transformers-llms/scaling-budget-lab';
import { preferenceAlignmentLabWidget } from './transformers-llms/preference-alignment-lab';
import { samplingKvLabWidget } from './transformers-llms/sampling-kv-lab';
import { truthTableSatWidget } from './matematica-discreta/truth-table-sat';
import { relationClosureLabWidget } from './matematica-discreta/relation-closure-lab';
import { euclidRsaLabWidget } from './matematica-discreta/euclid-rsa-lab';
import { recurrenceGrowthLabWidget } from './matematica-discreta/recurrence-growth-lab';
import { graphTraversalLabWidget } from './matematica-discreta/graph-traversal-lab';
import { maxflowMincutLabWidget } from './matematica-discreta/maxflow-mincut-lab';
import { centralBankTaylorWidget } from './macroeconomia-moeda/central-bank-taylor';
import { debtDynamicsLabWidget } from './macroeconomia-moeda/debt-dynamics-lab';
import { openEconomyTrilemmaWidget } from './macroeconomia-moeda/open-economy-trilemma';
import { macroPolicyCockpitWidget } from './macroeconomia-moeda/macro-policy-cockpit';
import { sentenceSurgeryLabWidget } from './escrita-argumentacao/sentence-surgery-lab';
import { cohesionFlowLabWidget } from './escrita-argumentacao/cohesion-flow-lab';
import { toulminBuilderLabWidget } from './escrita-argumentacao/toulmin-builder-lab';
import { fallacySteelmanLabWidget } from './escrita-argumentacao/fallacy-steelman-lab';
import { structureArchitectLabWidget } from './escrita-argumentacao/structure-architect-lab';
import { patchResolutionLabWidget } from './visao-linguagem-vlms/patch-resolution-lab';
import { contrastiveClipLabWidget } from './visao-linguagem-vlms/contrastive-clip-lab';
import { connectorBudgetLabWidget } from './visao-linguagem-vlms/connector-budget-lab';
import { visualPreferenceLabWidget } from './visao-linguagem-vlms/visual-preference-lab';
import { videoTokenBudgetLabWidget } from './visao-linguagem-vlms/video-token-budget-lab';
import { vlmInferencePruningLabWidget } from './visao-linguagem-vlms/vlm-inference-pruning-lab';

export const widgetRegistry: Record<string, WidgetDefinition<any>> = {
  [linearSystemGeometryWidget.id]: linearSystemGeometryWidget,
  [linearTransform2dWidget.id]: linearTransform2dWidget,
  [eigenExplorer2dWidget.id]: eigenExplorer2dWidget,
  [quadraticFormSpectrumWidget.id]: quadraticFormSpectrumWidget,
  [leastSquaresProjWidget.id]: leastSquaresProjWidget,
  [svdGeometryLabWidget.id]: svdGeometryLabWidget,
  [dualTrackReformWidget.id]: dualTrackReformWidget,
  [chinaMacroRebalanceWidget.id]: chinaMacroRebalanceWidget,
  [bpeTokenizerLabWidget.id]: bpeTokenizerLabWidget,
  [attentionMatrixLabWidget.id]: attentionMatrixLabWidget,
  [ropeRotationLabWidget.id]: ropeRotationLabWidget,
  [scalingBudgetLabWidget.id]: scalingBudgetLabWidget,
  [preferenceAlignmentLabWidget.id]: preferenceAlignmentLabWidget,
  [samplingKvLabWidget.id]: samplingKvLabWidget,
  [truthTableSatWidget.id]: truthTableSatWidget,
  [relationClosureLabWidget.id]: relationClosureLabWidget,
  [euclidRsaLabWidget.id]: euclidRsaLabWidget,
  [recurrenceGrowthLabWidget.id]: recurrenceGrowthLabWidget,
  [graphTraversalLabWidget.id]: graphTraversalLabWidget,
  [maxflowMincutLabWidget.id]: maxflowMincutLabWidget,
  [centralBankTaylorWidget.id]: centralBankTaylorWidget,
  [debtDynamicsLabWidget.id]: debtDynamicsLabWidget,
  [openEconomyTrilemmaWidget.id]: openEconomyTrilemmaWidget,
  [macroPolicyCockpitWidget.id]: macroPolicyCockpitWidget,
  [sentenceSurgeryLabWidget.id]: sentenceSurgeryLabWidget,
  [cohesionFlowLabWidget.id]: cohesionFlowLabWidget,
  [toulminBuilderLabWidget.id]: toulminBuilderLabWidget,
  [fallacySteelmanLabWidget.id]: fallacySteelmanLabWidget,
  [structureArchitectLabWidget.id]: structureArchitectLabWidget,
  [patchResolutionLabWidget.id]: patchResolutionLabWidget,
  [contrastiveClipLabWidget.id]: contrastiveClipLabWidget,
  [connectorBudgetLabWidget.id]: connectorBudgetLabWidget,
  [visualPreferenceLabWidget.id]: visualPreferenceLabWidget,
  [videoTokenBudgetLabWidget.id]: videoTokenBudgetLabWidget,
  [vlmInferencePruningLabWidget.id]: vlmInferencePruningLabWidget,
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
