/**
 * Registro SÍNCRONO de widgets — uso exclusivo de scripts CLI em Node
 * (ex.: `scripts/validate-book.ts`).
 *
 * IMPORTANTE: Nenhum arquivo alcançável a partir de `app/src/main.tsx` deve
 * importar este módulo; o bundle do navegador utiliza o registro 100% lazy
 * em `app/src/widgets/registry.ts`.
 */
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
import { attentionCircuitLabWidget } from './transformers-llms/attention-circuit-lab';
import { bpeTokenizerLabWidget } from './transformers-llms/bpe-tokenizer-lab';
import { decodingSamplingLabWidget } from './transformers-llms/decoding-sampling-lab';
import { dpoAlignmentLabWidget } from './transformers-llms/dpo-alignment-lab';
import { kvCacheRooflineLabWidget } from './transformers-llms/kv-cache-roofline-lab';
import { loraRankLabWidget } from './transformers-llms/lora-rank-lab';
import { ropeRotationLabWidget } from './transformers-llms/rope-rotation-lab';
import { scalingLawsLabWidget } from './transformers-llms/scaling-laws-lab';
import { sdpaScaleLabWidget } from './transformers-llms/sdpa-scale-lab';
import { unigramViterbiLabWidget } from './transformers-llms/unigram-viterbi-lab';
import { anyresTilingLabWidget } from './vlms-multimodal/anyres-tiling-lab';
import { contrastiveSphereLabWidget } from './vlms-multimodal/contrastive-sphere-lab';
import { modalityGapLabWidget } from './vlms-multimodal/modality-gap-lab';
import { mrope2dLabWidget } from './vlms-multimodal/mrope-2d-lab';
import { spatialGroundingLabWidget } from './vlms-multimodal/spatial-grounding-lab';
import { vcdHallucinationLabWidget } from './vlms-multimodal/vcd-hallucination-lab';
import { vitPatchGridLabWidget } from './vlms-multimodal/vit-patch-grid-lab';
import { vlmAlignmentLabWidget } from './vlms-multimodal/vlm-alignment-lab';
import { vlmTokenBudgetLabWidget } from './vlms-multimodal/vlm-token-budget-lab';
import { vqFsqLabWidget } from './vlms-multimodal/vq-fsq-lab';
import { changeOfBasisLabWidget } from './algebra-linear/change-of-basis-lab';
import { determinantVolumeLabWidget } from './algebra-linear/determinant-volume-lab';
import { eigenDynamicsMarkovLabWidget } from './algebra-linear/eigen-dynamics-markov-lab';
import { leastSquaresProjectionLabWidget } from './algebra-linear/least-squares-projection-lab';
import { luEliminationLabWidget } from './algebra-linear/lu-elimination-lab';
import { qrStabilityLabWidget } from './algebra-linear/qr-stability-lab';
import { quadraticFormsConicsLabWidget } from './algebra-linear/quadratic-forms-conics-lab';
import { brazilDemographicPensionLabWidget } from './brasil-moderno/brazil-demographic-pension-lab';
import { brazilFiscalDebtLabWidget } from './brasil-moderno/brazil-fiscal-debt-lab';
import { brazilInequalityTaxLabWidget } from './brasil-moderno/brazil-inequality-tax-lab';
import { brazilProductivityTfpLabWidget } from './brasil-moderno/brazil-productivity-tfp-lab';
import { coffeeValorizationLabWidget } from './brasil-moderno/coffee-valorization-lab';
import { inertialInflationUrvLabWidget } from './brasil-moderno/inertial-inflation-urv-lab';
import { bankRunLiquidityLabWidget } from './macroeconomia-bancos-centrais/bank-run-liquidity-lab';
import { isMpPhillipsLabWidget } from './macroeconomia-bancos-centrais/is-mp-phillips-lab';
import { openEconomyTrilemmaLabWidget } from './macroeconomia-bancos-centrais/open-economy-trilemma-lab';
import { publicDebtRMinusGLabWidget } from './macroeconomia-bancos-centrais/public-debt-r-minus-g-lab';
import { solowGrowthLabWidget } from './macroeconomia-bancos-centrais/solow-growth-lab';
import { taylorRuleCbSimulatorWidget } from './macroeconomia-bancos-centrais/taylor-rule-cb-simulator';
import { yieldCurveTransmissionLabWidget } from './macroeconomia-bancos-centrais/yield-curve-transmission-lab';
import { genizaMediterraneanTradeLabWidget } from './magrebe-medieval/geniza-mediterranean-trade-lab';
import { khaldunAsabiyyaFiscalLabWidget } from './magrebe-medieval/khaldun-asabiyya-fiscal-lab';
import { maghrebImperialReachLabWidget } from './magrebe-medieval/maghreb-imperial-reach-lab';
import { mediterraneanPortCustomsLabWidget } from './magrebe-medieval/mediterranean-port-customs-lab';
import { transsaharanCaravanLabWidget } from './magrebe-medieval/transsaharan-caravan-lab';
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
  [bpeTokenizerLabWidget.id]: bpeTokenizerLabWidget,
  [unigramViterbiLabWidget.id]: unigramViterbiLabWidget,
  [sdpaScaleLabWidget.id]: sdpaScaleLabWidget,
  [ropeRotationLabWidget.id]: ropeRotationLabWidget,
  [attentionCircuitLabWidget.id]: attentionCircuitLabWidget,
  [scalingLawsLabWidget.id]: scalingLawsLabWidget,
  [decodingSamplingLabWidget.id]: decodingSamplingLabWidget,
  [kvCacheRooflineLabWidget.id]: kvCacheRooflineLabWidget,
  [loraRankLabWidget.id]: loraRankLabWidget,
  [dpoAlignmentLabWidget.id]: dpoAlignmentLabWidget,
  [vitPatchGridLabWidget.id]: vitPatchGridLabWidget,
  [contrastiveSphereLabWidget.id]: contrastiveSphereLabWidget,
  [modalityGapLabWidget.id]: modalityGapLabWidget,
  [anyresTilingLabWidget.id]: anyresTilingLabWidget,
  [mrope2dLabWidget.id]: mrope2dLabWidget,
  [vqFsqLabWidget.id]: vqFsqLabWidget,
  [vlmAlignmentLabWidget.id]: vlmAlignmentLabWidget,
  [spatialGroundingLabWidget.id]: spatialGroundingLabWidget,
  [vcdHallucinationLabWidget.id]: vcdHallucinationLabWidget,
  [vlmTokenBudgetLabWidget.id]: vlmTokenBudgetLabWidget,
  [luEliminationLabWidget.id]: luEliminationLabWidget,
  [changeOfBasisLabWidget.id]: changeOfBasisLabWidget,
  [leastSquaresProjectionLabWidget.id]: leastSquaresProjectionLabWidget,
  [qrStabilityLabWidget.id]: qrStabilityLabWidget,
  [determinantVolumeLabWidget.id]: determinantVolumeLabWidget,
  [quadraticFormsConicsLabWidget.id]: quadraticFormsConicsLabWidget,
  [eigenDynamicsMarkovLabWidget.id]: eigenDynamicsMarkovLabWidget,
  [coffeeValorizationLabWidget.id]: coffeeValorizationLabWidget,
  [inertialInflationUrvLabWidget.id]: inertialInflationUrvLabWidget,
  [brazilFiscalDebtLabWidget.id]: brazilFiscalDebtLabWidget,
  [brazilInequalityTaxLabWidget.id]: brazilInequalityTaxLabWidget,
  [brazilProductivityTfpLabWidget.id]: brazilProductivityTfpLabWidget,
  [brazilDemographicPensionLabWidget.id]: brazilDemographicPensionLabWidget,
  [solowGrowthLabWidget.id]: solowGrowthLabWidget,
  [isMpPhillipsLabWidget.id]: isMpPhillipsLabWidget,
  [taylorRuleCbSimulatorWidget.id]: taylorRuleCbSimulatorWidget,
  [yieldCurveTransmissionLabWidget.id]: yieldCurveTransmissionLabWidget,
  [publicDebtRMinusGLabWidget.id]: publicDebtRMinusGLabWidget,
  [openEconomyTrilemmaLabWidget.id]: openEconomyTrilemmaLabWidget,
  [bankRunLiquidityLabWidget.id]: bankRunLiquidityLabWidget,
  [genizaMediterraneanTradeLabWidget.id]: genizaMediterraneanTradeLabWidget,
  [transsaharanCaravanLabWidget.id]: transsaharanCaravanLabWidget,
  [maghrebImperialReachLabWidget.id]: maghrebImperialReachLabWidget,
  [mediterraneanPortCustomsLabWidget.id]: mediterraneanPortCustomsLabWidget,
  [khaldunAsabiyyaFiscalLabWidget.id]: khaldunAsabiyyaFiscalLabWidget,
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
