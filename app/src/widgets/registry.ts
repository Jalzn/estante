import type { WidgetDefinition, WidgetKind } from './types';

export interface LazyWidgetEntry {
  id: string;
  bookSlug: string;
  kind: WidgetKind;
  loader: () => Promise<WidgetDefinition<any>>;
}

export const widgetManifest: Record<string, LazyWidgetEntry> = {
  // fundamentos-dl-mlp (9)
  'linear-transform-lab': {
    id: 'linear-transform-lab',
    bookSlug: 'fundamentos-dl-mlp',
    kind: 'interactive_lab',
    loader: () =>
      import('./fundamentos-dl-mlp/linear-transform-lab').then(
        (m) => m.linearTransformLabWidget,
      ),
  },
  'svd-geometry-lab': {
    id: 'svd-geometry-lab',
    bookSlug: 'fundamentos-dl-mlp',
    kind: 'interactive_lab',
    loader: () =>
      import('./fundamentos-dl-mlp/svd-geometry-lab').then(
        (m) => m.svdGeometryLabWidget,
      ),
  },
  'taylor-hessian-lab': {
    id: 'taylor-hessian-lab',
    bookSlug: 'fundamentos-dl-mlp',
    kind: 'interactive_lab',
    loader: () =>
      import('./fundamentos-dl-mlp/taylor-hessian-lab').then(
        (m) => m.taylorHessianLabWidget,
      ),
  },
  'kl-divergence-lab': {
    id: 'kl-divergence-lab',
    bookSlug: 'fundamentos-dl-mlp',
    kind: 'interactive_lab',
    loader: () =>
      import('./fundamentos-dl-mlp/kl-divergence-lab').then(
        (m) => m.klDivergenceLabWidget,
      ),
  },
  'relu-folding-lab': {
    id: 'relu-folding-lab',
    bookSlug: 'fundamentos-dl-mlp',
    kind: 'interactive_lab',
    loader: () =>
      import('./fundamentos-dl-mlp/relu-folding-lab').then(
        (m) => m.reluFoldingLabWidget,
      ),
  },
  'universal-approx-lab': {
    id: 'universal-approx-lab',
    bookSlug: 'fundamentos-dl-mlp',
    kind: 'interactive_lab',
    loader: () =>
      import('./fundamentos-dl-mlp/universal-approx-lab').then(
        (m) => m.universalApproxLabWidget,
      ),
  },
  'init-variance-lab': {
    id: 'init-variance-lab',
    bookSlug: 'fundamentos-dl-mlp',
    kind: 'interactive_lab',
    loader: () =>
      import('./fundamentos-dl-mlp/init-variance-lab').then(
        (m) => m.initVarianceLabWidget,
      ),
  },
  'optimizer-contour-lab': {
    id: 'optimizer-contour-lab',
    bookSlug: 'fundamentos-dl-mlp',
    kind: 'interactive_lab',
    loader: () =>
      import('./fundamentos-dl-mlp/optimizer-contour-lab').then(
        (m) => m.optimizerContourLabWidget,
      ),
  },
  'double-descent-lab': {
    id: 'double-descent-lab',
    bookSlug: 'fundamentos-dl-mlp',
    kind: 'interactive_lab',
    loader: () =>
      import('./fundamentos-dl-mlp/double-descent-lab').then(
        (m) => m.doubleDescentLabWidget,
      ),
  },

  // china-moderna (6)
  'cadre-tournament-lab': {
    id: 'cadre-tournament-lab',
    bookSlug: 'china-moderna',
    kind: 'interactive_lab',
    loader: () =>
      import('./china-moderna/cadre-tournament-lab').then(
        (m) => m.cadreTournamentLabWidget,
      ),
  },
  'dual-track-price-lab': {
    id: 'dual-track-price-lab',
    bookSlug: 'china-moderna',
    kind: 'interactive_lab',
    loader: () =>
      import('./china-moderna/dual-track-price-lab').then(
        (m) => m.dualTrackPriceLabWidget,
      ),
  },
  'china-macro-rebalance-lab': {
    id: 'china-macro-rebalance-lab',
    bookSlug: 'china-moderna',
    kind: 'interactive_lab',
    loader: () =>
      import('./china-moderna/china-macro-rebalance-lab').then(
        (m) => m.chinaMacroRebalanceLabWidget,
      ),
  },
  'china-inequality-lab': {
    id: 'china-inequality-lab',
    bookSlug: 'china-moderna',
    kind: 'interactive_lab',
    loader: () =>
      import('./china-moderna/china-inequality-lab').then(
        (m) => m.chinaInequalityLabWidget,
      ),
  },
  'china-demographic-pyramid-lab': {
    id: 'china-demographic-pyramid-lab',
    bookSlug: 'china-moderna',
    kind: 'interactive_lab',
    loader: () =>
      import('./china-moderna/china-demographic-pyramid-lab').then(
        (m) => m.chinaDemographicPyramidLabWidget,
      ),
  },
  'geoeconomic-chokepoint-lab': {
    id: 'geoeconomic-chokepoint-lab',
    bookSlug: 'china-moderna',
    kind: 'interactive_lab',
    loader: () =>
      import('./china-moderna/geoeconomic-chokepoint-lab').then(
        (m) => m.geoeconomicChokepointLabWidget,
      ),
  },

  // transformers-llms (10)
  'bpe-tokenizer-lab': {
    id: 'bpe-tokenizer-lab',
    bookSlug: 'transformers-llms',
    kind: 'interactive_lab',
    loader: () =>
      import('./transformers-llms/bpe-tokenizer-lab').then(
        (m) => m.bpeTokenizerLabWidget,
      ),
  },
  'unigram-viterbi-lab': {
    id: 'unigram-viterbi-lab',
    bookSlug: 'transformers-llms',
    kind: 'interactive_lab',
    loader: () =>
      import('./transformers-llms/unigram-viterbi-lab').then(
        (m) => m.unigramViterbiLabWidget,
      ),
  },
  'sdpa-scale-lab': {
    id: 'sdpa-scale-lab',
    bookSlug: 'transformers-llms',
    kind: 'interactive_lab',
    loader: () =>
      import('./transformers-llms/sdpa-scale-lab').then(
        (m) => m.sdpaScaleLabWidget,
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
  'attention-circuit-lab': {
    id: 'attention-circuit-lab',
    bookSlug: 'transformers-llms',
    kind: 'interactive_lab',
    loader: () =>
      import('./transformers-llms/attention-circuit-lab').then(
        (m) => m.attentionCircuitLabWidget,
      ),
  },
  'scaling-laws-lab': {
    id: 'scaling-laws-lab',
    bookSlug: 'transformers-llms',
    kind: 'interactive_lab',
    loader: () =>
      import('./transformers-llms/scaling-laws-lab').then(
        (m) => m.scalingLawsLabWidget,
      ),
  },
  'decoding-sampling-lab': {
    id: 'decoding-sampling-lab',
    bookSlug: 'transformers-llms',
    kind: 'interactive_lab',
    loader: () =>
      import('./transformers-llms/decoding-sampling-lab').then(
        (m) => m.decodingSamplingLabWidget,
      ),
  },
  'kv-cache-roofline-lab': {
    id: 'kv-cache-roofline-lab',
    bookSlug: 'transformers-llms',
    kind: 'interactive_lab',
    loader: () =>
      import('./transformers-llms/kv-cache-roofline-lab').then(
        (m) => m.kvCacheRooflineLabWidget,
      ),
  },
  'lora-rank-lab': {
    id: 'lora-rank-lab',
    bookSlug: 'transformers-llms',
    kind: 'interactive_lab',
    loader: () =>
      import('./transformers-llms/lora-rank-lab').then(
        (m) => m.loraRankLabWidget,
      ),
  },
  'dpo-alignment-lab': {
    id: 'dpo-alignment-lab',
    bookSlug: 'transformers-llms',
    kind: 'interactive_lab',
    loader: () =>
      import('./transformers-llms/dpo-alignment-lab').then(
        (m) => m.dpoAlignmentLabWidget,
      ),
  },

  // vlms-multimodal (10)
  'vit-patch-grid-lab': {
    id: 'vit-patch-grid-lab',
    bookSlug: 'vlms-multimodal',
    kind: 'interactive_lab',
    loader: () =>
      import('./vlms-multimodal/vit-patch-grid-lab').then(
        (m) => m.vitPatchGridLabWidget,
      ),
  },
  'contrastive-sphere-lab': {
    id: 'contrastive-sphere-lab',
    bookSlug: 'vlms-multimodal',
    kind: 'interactive_lab',
    loader: () =>
      import('./vlms-multimodal/contrastive-sphere-lab').then(
        (m) => m.contrastiveSphereLabWidget,
      ),
  },
  'modality-gap-lab': {
    id: 'modality-gap-lab',
    bookSlug: 'vlms-multimodal',
    kind: 'interactive_lab',
    loader: () =>
      import('./vlms-multimodal/modality-gap-lab').then(
        (m) => m.modalityGapLabWidget,
      ),
  },
  'anyres-tiling-lab': {
    id: 'anyres-tiling-lab',
    bookSlug: 'vlms-multimodal',
    kind: 'interactive_lab',
    loader: () =>
      import('./vlms-multimodal/anyres-tiling-lab').then(
        (m) => m.anyresTilingLabWidget,
      ),
  },
  'mrope-2d-lab': {
    id: 'mrope-2d-lab',
    bookSlug: 'vlms-multimodal',
    kind: 'interactive_lab',
    loader: () =>
      import('./vlms-multimodal/mrope-2d-lab').then((m) => m.mrope2dLabWidget),
  },
  'vq-fsq-lab': {
    id: 'vq-fsq-lab',
    bookSlug: 'vlms-multimodal',
    kind: 'interactive_lab',
    loader: () =>
      import('./vlms-multimodal/vq-fsq-lab').then((m) => m.vqFsqLabWidget),
  },
  'vlm-alignment-lab': {
    id: 'vlm-alignment-lab',
    bookSlug: 'vlms-multimodal',
    kind: 'interactive_lab',
    loader: () =>
      import('./vlms-multimodal/vlm-alignment-lab').then(
        (m) => m.vlmAlignmentLabWidget,
      ),
  },
  'spatial-grounding-lab': {
    id: 'spatial-grounding-lab',
    bookSlug: 'vlms-multimodal',
    kind: 'interactive_lab',
    loader: () =>
      import('./vlms-multimodal/spatial-grounding-lab').then(
        (m) => m.spatialGroundingLabWidget,
      ),
  },
  'vcd-hallucination-lab': {
    id: 'vcd-hallucination-lab',
    bookSlug: 'vlms-multimodal',
    kind: 'interactive_lab',
    loader: () =>
      import('./vlms-multimodal/vcd-hallucination-lab').then(
        (m) => m.vcdHallucinationLabWidget,
      ),
  },
  'vlm-token-budget-lab': {
    id: 'vlm-token-budget-lab',
    bookSlug: 'vlms-multimodal',
    kind: 'interactive_lab',
    loader: () =>
      import('./vlms-multimodal/vlm-token-budget-lab').then(
        (m) => m.vlmTokenBudgetLabWidget,
      ),
  },

  // algebra-linear (7)
  'lu-elimination-lab': {
    id: 'lu-elimination-lab',
    bookSlug: 'algebra-linear',
    kind: 'interactive_lab',
    loader: () =>
      import('./algebra-linear/lu-elimination-lab').then(
        (m) => m.luEliminationLabWidget,
      ),
  },
  'change-of-basis-lab': {
    id: 'change-of-basis-lab',
    bookSlug: 'algebra-linear',
    kind: 'interactive_lab',
    loader: () =>
      import('./algebra-linear/change-of-basis-lab').then(
        (m) => m.changeOfBasisLabWidget,
      ),
  },
  'least-squares-projection-lab': {
    id: 'least-squares-projection-lab',
    bookSlug: 'algebra-linear',
    kind: 'interactive_lab',
    loader: () =>
      import('./algebra-linear/least-squares-projection-lab').then(
        (m) => m.leastSquaresProjectionLabWidget,
      ),
  },
  'qr-stability-lab': {
    id: 'qr-stability-lab',
    bookSlug: 'algebra-linear',
    kind: 'interactive_lab',
    loader: () =>
      import('./algebra-linear/qr-stability-lab').then(
        (m) => m.qrStabilityLabWidget,
      ),
  },
  'determinant-volume-lab': {
    id: 'determinant-volume-lab',
    bookSlug: 'algebra-linear',
    kind: 'interactive_lab',
    loader: () =>
      import('./algebra-linear/determinant-volume-lab').then(
        (m) => m.determinantVolumeLabWidget,
      ),
  },
  'quadratic-forms-conics-lab': {
    id: 'quadratic-forms-conics-lab',
    bookSlug: 'algebra-linear',
    kind: 'interactive_lab',
    loader: () =>
      import('./algebra-linear/quadratic-forms-conics-lab').then(
        (m) => m.quadraticFormsConicsLabWidget,
      ),
  },
  'eigen-dynamics-markov-lab': {
    id: 'eigen-dynamics-markov-lab',
    bookSlug: 'algebra-linear',
    kind: 'interactive_lab',
    loader: () =>
      import('./algebra-linear/eigen-dynamics-markov-lab').then(
        (m) => m.eigenDynamicsMarkovLabWidget,
      ),
  },

  // brasil-moderno (6)
  'coffee-valorization-lab': {
    id: 'coffee-valorization-lab',
    bookSlug: 'brasil-moderno',
    kind: 'interactive_lab',
    loader: () =>
      import('./brasil-moderno/coffee-valorization-lab').then(
        (m) => m.coffeeValorizationLabWidget,
      ),
  },
  'inertial-inflation-urv-lab': {
    id: 'inertial-inflation-urv-lab',
    bookSlug: 'brasil-moderno',
    kind: 'interactive_lab',
    loader: () =>
      import('./brasil-moderno/inertial-inflation-urv-lab').then(
        (m) => m.inertialInflationUrvLabWidget,
      ),
  },
  'brazil-fiscal-debt-lab': {
    id: 'brazil-fiscal-debt-lab',
    bookSlug: 'brasil-moderno',
    kind: 'interactive_lab',
    loader: () =>
      import('./brasil-moderno/brazil-fiscal-debt-lab').then(
        (m) => m.brazilFiscalDebtLabWidget,
      ),
  },
  'brazil-inequality-tax-lab': {
    id: 'brazil-inequality-tax-lab',
    bookSlug: 'brasil-moderno',
    kind: 'interactive_lab',
    loader: () =>
      import('./brasil-moderno/brazil-inequality-tax-lab').then(
        (m) => m.brazilInequalityTaxLabWidget,
      ),
  },
  'brazil-productivity-tfp-lab': {
    id: 'brazil-productivity-tfp-lab',
    bookSlug: 'brasil-moderno',
    kind: 'interactive_lab',
    loader: () =>
      import('./brasil-moderno/brazil-productivity-tfp-lab').then(
        (m) => m.brazilProductivityTfpLabWidget,
      ),
  },
  'brazil-demographic-pension-lab': {
    id: 'brazil-demographic-pension-lab',
    bookSlug: 'brasil-moderno',
    kind: 'interactive_lab',
    loader: () =>
      import('./brasil-moderno/brazil-demographic-pension-lab').then(
        (m) => m.brazilDemographicPensionLabWidget,
      ),
  },

  // macroeconomia-bancos-centrais (7)
  'solow-growth-lab': {
    id: 'solow-growth-lab',
    bookSlug: 'macroeconomia-bancos-centrais',
    kind: 'interactive_lab',
    loader: () =>
      import('./macroeconomia-bancos-centrais/solow-growth-lab').then(
        (m) => m.solowGrowthLabWidget,
      ),
  },
  'is-mp-phillips-lab': {
    id: 'is-mp-phillips-lab',
    bookSlug: 'macroeconomia-bancos-centrais',
    kind: 'interactive_lab',
    loader: () =>
      import('./macroeconomia-bancos-centrais/is-mp-phillips-lab').then(
        (m) => m.isMpPhillipsLabWidget,
      ),
  },
  'taylor-rule-cb-simulator': {
    id: 'taylor-rule-cb-simulator',
    bookSlug: 'macroeconomia-bancos-centrais',
    kind: 'interactive_lab',
    loader: () =>
      import('./macroeconomia-bancos-centrais/taylor-rule-cb-simulator').then(
        (m) => m.taylorRuleCbSimulatorWidget,
      ),
  },
  'yield-curve-transmission-lab': {
    id: 'yield-curve-transmission-lab',
    bookSlug: 'macroeconomia-bancos-centrais',
    kind: 'interactive_lab',
    loader: () =>
      import('./macroeconomia-bancos-centrais/yield-curve-transmission-lab').then(
        (m) => m.yieldCurveTransmissionLabWidget,
      ),
  },
  'public-debt-r-minus-g-lab': {
    id: 'public-debt-r-minus-g-lab',
    bookSlug: 'macroeconomia-bancos-centrais',
    kind: 'interactive_lab',
    loader: () =>
      import('./macroeconomia-bancos-centrais/public-debt-r-minus-g-lab').then(
        (m) => m.publicDebtRMinusGLabWidget,
      ),
  },
  'open-economy-trilemma-lab': {
    id: 'open-economy-trilemma-lab',
    bookSlug: 'macroeconomia-bancos-centrais',
    kind: 'interactive_lab',
    loader: () =>
      import('./macroeconomia-bancos-centrais/open-economy-trilemma-lab').then(
        (m) => m.openEconomyTrilemmaLabWidget,
      ),
  },
  'bank-run-liquidity-lab': {
    id: 'bank-run-liquidity-lab',
    bookSlug: 'macroeconomia-bancos-centrais',
    kind: 'interactive_lab',
    loader: () =>
      import('./macroeconomia-bancos-centrais/bank-run-liquidity-lab').then(
        (m) => m.bankRunLiquidityLabWidget,
      ),
  },

  // magrebe-medieval (5)
  'geniza-mediterranean-trade-lab': {
    id: 'geniza-mediterranean-trade-lab',
    bookSlug: 'magrebe-medieval',
    kind: 'interactive_lab',
    loader: () =>
      import('./magrebe-medieval/geniza-mediterranean-trade-lab').then(
        (m) => m.genizaMediterraneanTradeLabWidget,
      ),
  },
  'transsaharan-caravan-lab': {
    id: 'transsaharan-caravan-lab',
    bookSlug: 'magrebe-medieval',
    kind: 'interactive_lab',
    loader: () =>
      import('./magrebe-medieval/transsaharan-caravan-lab').then(
        (m) => m.transsaharanCaravanLabWidget,
      ),
  },
  'maghreb-imperial-reach-lab': {
    id: 'maghreb-imperial-reach-lab',
    bookSlug: 'magrebe-medieval',
    kind: 'interactive_lab',
    loader: () =>
      import('./magrebe-medieval/maghreb-imperial-reach-lab').then(
        (m) => m.maghrebImperialReachLabWidget,
      ),
  },
  'mediterranean-port-customs-lab': {
    id: 'mediterranean-port-customs-lab',
    bookSlug: 'magrebe-medieval',
    kind: 'interactive_lab',
    loader: () =>
      import('./magrebe-medieval/mediterranean-port-customs-lab').then(
        (m) => m.mediterraneanPortCustomsLabWidget,
      ),
  },
  'khaldun-asabiyya-fiscal-lab': {
    id: 'khaldun-asabiyya-fiscal-lab',
    bookSlug: 'magrebe-medieval',
    kind: 'interactive_lab',
    loader: () =>
      import('./magrebe-medieval/khaldun-asabiyya-fiscal-lab').then(
        (m) => m.khaldunAsabiyyaFiscalLabWidget,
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
