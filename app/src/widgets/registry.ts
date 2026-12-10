import type { WidgetDefinition, WidgetKind } from './types';

export interface LazyWidgetEntry {
  id: string;
  bookSlug: string;
  kind: WidgetKind;
  loader: () => Promise<WidgetDefinition<any>>;
}

/**
 * Manifesto 100% lazy de widgets por livro.
 * Ao criar um widget em `app/src/widgets/<slug>/<widget-id>.tsx`,
 * registre-o aqui com `loader: () => import('./<slug>/<widget-id>').then((m) => m.<export>)`
 * e também em `app/src/widgets/registry.node.ts` (paridade 1:1 verificada por `registry.contract.test.ts`).
 */
export const widgetManifest: Record<string, LazyWidgetEntry> = {
  'linear-system-geometry': {
    id: 'linear-system-geometry',
    bookSlug: 'algebra-linear',
    kind: 'interactive_lab',
    loader: () =>
      import('./algebra-linear/linear-system-geometry').then(
        (m) => m.linearSystemGeometryWidget,
      ),
  },
  'linear-transform-2d': {
    id: 'linear-transform-2d',
    bookSlug: 'algebra-linear',
    kind: 'interactive_lab',
    loader: () =>
      import('./algebra-linear/linear-transform-2d').then(
        (m) => m.linearTransform2dWidget,
      ),
  },
  'eigen-explorer-2d': {
    id: 'eigen-explorer-2d',
    bookSlug: 'algebra-linear',
    kind: 'interactive_lab',
    loader: () =>
      import('./algebra-linear/eigen-explorer-2d').then(
        (m) => m.eigenExplorer2dWidget,
      ),
  },
  'quadratic-form-spectrum': {
    id: 'quadratic-form-spectrum',
    bookSlug: 'algebra-linear',
    kind: 'interactive_lab',
    loader: () =>
      import('./algebra-linear/quadratic-form-spectrum').then(
        (m) => m.quadraticFormSpectrumWidget,
      ),
  },
  'least-squares-proj': {
    id: 'least-squares-proj',
    bookSlug: 'algebra-linear',
    kind: 'interactive_lab',
    loader: () =>
      import('./algebra-linear/least-squares-proj').then(
        (m) => m.leastSquaresProjWidget,
      ),
  },
  'svd-geometry-lab': {
    id: 'svd-geometry-lab',
    bookSlug: 'algebra-linear',
    kind: 'interactive_lab',
    loader: () =>
      import('./algebra-linear/svd-geometry-lab').then(
        (m) => m.svdGeometryLabWidget,
      ),
  },
  'dual-track-reform': {
    id: 'dual-track-reform',
    bookSlug: 'china-moderna',
    kind: 'interactive_lab',
    loader: () =>
      import('./china-moderna/dual-track-reform').then(
        (m) => m.dualTrackReformWidget,
      ),
  },
  'china-macro-rebalance': {
    id: 'china-macro-rebalance',
    bookSlug: 'china-moderna',
    kind: 'interactive_lab',
    loader: () =>
      import('./china-moderna/china-macro-rebalance').then(
        (m) => m.chinaMacroRebalanceWidget,
      ),
  },
  'bpe-tokenizer-lab': {
    id: 'bpe-tokenizer-lab',
    bookSlug: 'transformers-llms',
    kind: 'interactive_lab',
    loader: () =>
      import('./transformers-llms/bpe-tokenizer-lab').then(
        (m) => m.bpeTokenizerLabWidget,
      ),
  },
  'attention-matrix-lab': {
    id: 'attention-matrix-lab',
    bookSlug: 'transformers-llms',
    kind: 'interactive_lab',
    loader: () =>
      import('./transformers-llms/attention-matrix-lab').then(
        (m) => m.attentionMatrixLabWidget,
      ),
  },
  'rope-rotation-lab': {
    id: 'rope-rotation-lab',
    bookSlug: 'transformers-llms',
    kind: 'interactive_lab',
    loader: () =>
      import('./transformers-llms/rope-rotation-lab').then(
        (m) => m.ropeRotationLabWidget,
      ),
  },
  'scaling-budget-lab': {
    id: 'scaling-budget-lab',
    bookSlug: 'transformers-llms',
    kind: 'interactive_lab',
    loader: () =>
      import('./transformers-llms/scaling-budget-lab').then(
        (m) => m.scalingBudgetLabWidget,
      ),
  },
  'preference-alignment-lab': {
    id: 'preference-alignment-lab',
    bookSlug: 'transformers-llms',
    kind: 'interactive_lab',
    loader: () =>
      import('./transformers-llms/preference-alignment-lab').then(
        (m) => m.preferenceAlignmentLabWidget,
      ),
  },
  'sampling-kv-lab': {
    id: 'sampling-kv-lab',
    bookSlug: 'transformers-llms',
    kind: 'interactive_lab',
    loader: () =>
      import('./transformers-llms/sampling-kv-lab').then(
        (m) => m.samplingKvLabWidget,
      ),
  },
  'truth-table-sat': {
    id: 'truth-table-sat',
    bookSlug: 'matematica-discreta',
    kind: 'interactive_lab',
    loader: () =>
      import('./matematica-discreta/truth-table-sat').then(
        (m) => m.truthTableSatWidget,
      ),
  },
  'relation-closure-lab': {
    id: 'relation-closure-lab',
    bookSlug: 'matematica-discreta',
    kind: 'interactive_lab',
    loader: () =>
      import('./matematica-discreta/relation-closure-lab').then(
        (m) => m.relationClosureLabWidget,
      ),
  },
  'euclid-rsa-lab': {
    id: 'euclid-rsa-lab',
    bookSlug: 'matematica-discreta',
    kind: 'interactive_lab',
    loader: () =>
      import('./matematica-discreta/euclid-rsa-lab').then(
        (m) => m.euclidRsaLabWidget,
      ),
  },
  'recurrence-growth-lab': {
    id: 'recurrence-growth-lab',
    bookSlug: 'matematica-discreta',
    kind: 'interactive_lab',
    loader: () =>
      import('./matematica-discreta/recurrence-growth-lab').then(
        (m) => m.recurrenceGrowthLabWidget,
      ),
  },
  'graph-traversal-lab': {
    id: 'graph-traversal-lab',
    bookSlug: 'matematica-discreta',
    kind: 'interactive_lab',
    loader: () =>
      import('./matematica-discreta/graph-traversal-lab').then(
        (m) => m.graphTraversalLabWidget,
      ),
  },
  'maxflow-mincut-lab': {
    id: 'maxflow-mincut-lab',
    bookSlug: 'matematica-discreta',
    kind: 'interactive_lab',
    loader: () =>
      import('./matematica-discreta/maxflow-mincut-lab').then(
        (m) => m.maxflowMincutLabWidget,
      ),
  },
  'central-bank-taylor': {
    id: 'central-bank-taylor',
    bookSlug: 'macroeconomia-moeda',
    kind: 'interactive_lab',
    loader: () =>
      import('./macroeconomia-moeda/central-bank-taylor').then(
        (m) => m.centralBankTaylorWidget,
      ),
  },
  'debt-dynamics-lab': {
    id: 'debt-dynamics-lab',
    bookSlug: 'macroeconomia-moeda',
    kind: 'interactive_lab',
    loader: () =>
      import('./macroeconomia-moeda/debt-dynamics-lab').then(
        (m) => m.debtDynamicsLabWidget,
      ),
  },
  'open-economy-trilemma': {
    id: 'open-economy-trilemma',
    bookSlug: 'macroeconomia-moeda',
    kind: 'interactive_lab',
    loader: () =>
      import('./macroeconomia-moeda/open-economy-trilemma').then(
        (m) => m.openEconomyTrilemmaWidget,
      ),
  },
  'macro-policy-cockpit': {
    id: 'macro-policy-cockpit',
    bookSlug: 'macroeconomia-moeda',
    kind: 'interactive_lab',
    loader: () =>
      import('./macroeconomia-moeda/macro-policy-cockpit').then(
        (m) => m.macroPolicyCockpitWidget,
      ),
  },
  'sentence-surgery-lab': {
    id: 'sentence-surgery-lab',
    bookSlug: 'escrita-argumentacao',
    kind: 'interactive_lab',
    loader: () =>
      import('./escrita-argumentacao/sentence-surgery-lab').then(
        (m) => m.sentenceSurgeryLabWidget,
      ),
  },
  'cohesion-flow-lab': {
    id: 'cohesion-flow-lab',
    bookSlug: 'escrita-argumentacao',
    kind: 'interactive_lab',
    loader: () =>
      import('./escrita-argumentacao/cohesion-flow-lab').then(
        (m) => m.cohesionFlowLabWidget,
      ),
  },
  'toulmin-builder-lab': {
    id: 'toulmin-builder-lab',
    bookSlug: 'escrita-argumentacao',
    kind: 'interactive_lab',
    loader: () =>
      import('./escrita-argumentacao/toulmin-builder-lab').then(
        (m) => m.toulminBuilderLabWidget,
      ),
  },
  'fallacy-steelman-lab': {
    id: 'fallacy-steelman-lab',
    bookSlug: 'escrita-argumentacao',
    kind: 'interactive_lab',
    loader: () =>
      import('./escrita-argumentacao/fallacy-steelman-lab').then(
        (m) => m.fallacySteelmanLabWidget,
      ),
  },
  'structure-architect-lab': {
    id: 'structure-architect-lab',
    bookSlug: 'escrita-argumentacao',
    kind: 'interactive_lab',
    loader: () =>
      import('./escrita-argumentacao/structure-architect-lab').then(
        (m) => m.structureArchitectLabWidget,
      ),
  },
  'patch-resolution-lab': {
    id: 'patch-resolution-lab',
    bookSlug: 'visao-linguagem-vlms',
    kind: 'interactive_lab',
    loader: () =>
      import('./visao-linguagem-vlms/patch-resolution-lab').then(
        (m) => m.patchResolutionLabWidget,
      ),
  },
  'contrastive-clip-lab': {
    id: 'contrastive-clip-lab',
    bookSlug: 'visao-linguagem-vlms',
    kind: 'interactive_lab',
    loader: () =>
      import('./visao-linguagem-vlms/contrastive-clip-lab').then(
        (m) => m.contrastiveClipLabWidget,
      ),
  },
  'connector-budget-lab': {
    id: 'connector-budget-lab',
    bookSlug: 'visao-linguagem-vlms',
    kind: 'interactive_lab',
    loader: () =>
      import('./visao-linguagem-vlms/connector-budget-lab').then(
        (m) => m.connectorBudgetLabWidget,
      ),
  },
  'visual-preference-lab': {
    id: 'visual-preference-lab',
    bookSlug: 'visao-linguagem-vlms',
    kind: 'interactive_lab',
    loader: () =>
      import('./visao-linguagem-vlms/visual-preference-lab').then(
        (m) => m.visualPreferenceLabWidget,
      ),
  },
  'video-token-budget-lab': {
    id: 'video-token-budget-lab',
    bookSlug: 'visao-linguagem-vlms',
    kind: 'interactive_lab',
    loader: () =>
      import('./visao-linguagem-vlms/video-token-budget-lab').then(
        (m) => m.videoTokenBudgetLabWidget,
      ),
  },
  'vlm-inference-pruning-lab': {
    id: 'vlm-inference-pruning-lab',
    bookSlug: 'visao-linguagem-vlms',
    kind: 'interactive_lab',
    loader: () =>
      import('./visao-linguagem-vlms/vlm-inference-pruning-lab').then(
        (m) => m.vlmInferencePruningLabWidget,
      ),
  },
};

const widgetPromiseCache = new Map<string, Promise<WidgetDefinition<any>>>();

export function hasWidget(id: string): boolean {
  return Object.prototype.hasOwnProperty.call(widgetManifest, id);
}

export function getWidgetMeta(id: string): LazyWidgetEntry | undefined {
  return hasWidget(id) ? widgetManifest[id] : undefined;
}

export function listWidgetMetas(): LazyWidgetEntry[] {
  return Object.values(widgetManifest);
}

export function loadWidget(
  id: string,
): Promise<WidgetDefinition<any> | undefined> {
  const entry = getWidgetMeta(id);
  if (!entry) {
    return Promise.resolve(undefined);
  }

  const cached = widgetPromiseCache.get(id);
  if (cached) {
    return cached;
  }

  const pending = entry.loader().catch((err) => {
    widgetPromiseCache.delete(id);
    throw err;
  });
  widgetPromiseCache.set(id, pending);
  return pending;
}
