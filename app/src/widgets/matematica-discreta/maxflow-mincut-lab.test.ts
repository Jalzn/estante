// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_MAXFLOW_MINCUT_LAB_PROPS,
  MAXFLOW_MINCUT_PRESETS,
  buildPresetTrace,
  computeCutCapacity,
  computeEdmondsKarpTrace,
  computeReachableInResidual,
  enumerateMinCuts,
  getPresetConfig,
  maxflowMincutLabPropsSchema,
  maxflowMincutLabWidget,
  resolveInitialState,
  verifyFlowConservation,
} from './maxflow-mincut-lab';

describe('maxflow-mincut-lab widget — contrato, propsSchema e resolveInitialState', () => {
  it('satisfaz WidgetDefinition com metadados e rótulos exatos dos 4 presets em PT-BR', () => {
    expect(isWidgetDefinition(maxflowMincutLabWidget)).toBe(true);
    expect(maxflowMincutLabWidget.id).toBe('maxflow-mincut-lab');
    expect(maxflowMincutLabWidget.bookSlug).toBe('matematica-discreta');
    expect(maxflowMincutLabWidget.kind).toBe('interactive_lab');
    expect(maxflowMincutLabWidget.defaultProps).toEqual({
      preset: 'gargalo-reverso',
      step: 0,
    });

    expect(MAXFLOW_MINCUT_PRESETS.map((p) => p.id)).toEqual([
      'rede-base',
      'gargalo-reverso',
      'bipartido-hall',
      'multiplos-cortes',
    ]);

    expect(MAXFLOW_MINCUT_PRESETS.map((p) => p.label)).toEqual([
      'Rede Base (6 Nós)',
      'Gargalo Reverso (Aresta de Volta)',
      'Emparelhamento Bipartido (Hall)',
      'Múltiplos Cortes Mínimos',
    ]);
  });

  it('valida defaultProps, objeto vazio e entradas válidas em propsSchema', () => {
    expect(
      maxflowMincutLabPropsSchema.safeParse(DEFAULT_MAXFLOW_MINCUT_LAB_PROPS)
        .success,
    ).toBe(true);
    expect(maxflowMincutLabPropsSchema.safeParse({}).success).toBe(true);

    for (const preset of MAXFLOW_MINCUT_PRESETS) {
      expect(
        maxflowMincutLabPropsSchema.safeParse({ preset: preset.id, step: 0 })
          .success,
      ).toBe(true);
      expect(
        maxflowMincutLabPropsSchema.safeParse({ preset: preset.id, step: 20 })
          .success,
      ).toBe(true);
    }
  });

  it('rejeita valores fora do domínio e propriedades extras (.strict())', () => {
    expect(
      maxflowMincutLabPropsSchema.safeParse({ preset: 'inexistente' }).success,
    ).toBe(false);
    expect(
      maxflowMincutLabPropsSchema.safeParse({ step: -1 }).success,
    ).toBe(false);
    expect(
      maxflowMincutLabPropsSchema.safeParse({ step: 21 }).success,
    ).toBe(false);
    expect(
      maxflowMincutLabPropsSchema.safeParse({ step: 1.5 }).success,
    ).toBe(false);
    expect(
      maxflowMincutLabPropsSchema.safeParse({ extraProp: true }).success,
    ).toBe(false);
  });

  it('resolveInitialState aplica defaults e limita step ao maxStep do preset', () => {
    const def = resolveInitialState({});
    expect(def).toEqual({
      preset: 'gargalo-reverso',
      step: 0,
      showResidual: false,
    });

    const clamped = resolveInitialState({ preset: 'gargalo-reverso', step: 15 });
    const trace = buildPresetTrace('gargalo-reverso');
    expect(clamped.step).toBe(trace.maxStep);
    expect(clamped.preset).toBe('gargalo-reverso');
  });
});

describe('invariantes universais de fluxo em todas as etapas dos 4 presets', () => {
  it('preserva conservação de fluxo, restrição 0 <= f <= c, monotonicidade e dualidade forte |f*| = c(S, T)', () => {
    for (const preset of MAXFLOW_MINCUT_PRESETS) {
      const trace = buildPresetTrace(preset.id);
      expect(trace.steps.length).toBeGreaterThanOrEqual(2);
      expect(trace.maxStep).toBe(trace.steps.length - 1);

      let previousFlow = -1;

      for (const snap of trace.steps) {
        // Conservação e capacidade em toda etapa
        const validation = verifyFlowConservation(trace.network, snap.flows);
        expect(validation.valid).toBe(true);
        expect(validation.capacityValid).toBe(true);
        expect(validation.conservationValid).toBe(true);
        expect(validation.violations).toEqual([]);
        expect(validation.flowValue).toBe(snap.flowValue);

        // Capacidades inteiras produzem fluxos inteiros (Teorema da Integralidade)
        for (const edge of trace.network.edges) {
          const f = snap.flows[edge.id];
          expect(Number.isInteger(f)).toBe(true);
          expect(f).toBeGreaterThanOrEqual(0);
          expect(f).toBeLessThanOrEqual(edge.capacity);
        }

        // Crescimento estrito do fluxo a cada aumento
        expect(snap.flowValue).toBeGreaterThan(previousFlow);
        previousFlow = snap.flowValue;

        // Dualidade fraca em toda etapa: |f| <= c(S, T)
        const cutCheck = computeCutCapacity(trace.network, snap.cutS);
        expect(cutCheck.isValidSTCut).toBe(true);
        expect(cutCheck.capacity).toBe(snap.cutCapacity);
        expect(snap.flowValue).toBeLessThanOrEqual(snap.cutCapacity);
      }

      // Dualidade forte na etapa final: t ∉ reachableS e |f*| === c(S, T)
      const finalSnap = trace.steps[trace.maxStep];
      expect(finalSnap.isOptimal).toBe(true);
      expect(finalSnap.reachableS).not.toContain(trace.network.sink);
      expect(finalSnap.reachableS).toContain(trace.network.source);
      expect(trace.maxFlow).toBe(trace.minCutCapacity);
      expect(finalSnap.flowValue).toBe(finalSnap.cutCapacity);

      // Toda aresta cruzando S -> T no corte mínimo está saturada; T -> S tem fluxo 0
      const sSet = new Set(trace.minCutS);
      for (const edge of trace.network.edges) {
        const uInS = sSet.has(edge.from);
        const vInS = sSet.has(edge.to);
        if (uInS && !vInS) {
          expect(finalSnap.flows[edge.id]).toBe(edge.capacity);
        } else if (!uInS && vInS) {
          expect(finalSnap.flows[edge.id]).toBe(0);
        }
      }
    }
  });
});

describe('propriedades específicas de cada um dos 4 presets canônicos', () => {
  it('gargalo-reverso: 1.º passo usa ponte u → v e 2.º passo cancela u → v pela aresta reversa v → u atingindo |f*| = 20', () => {
    const trace = buildPresetTrace('gargalo-reverso');
    expect(trace.maxStep).toBe(2);
    expect(trace.maxFlow).toBe(20);
    expect(trace.minCutCapacity).toBe(20);

    // Etapa 1: caminho guloso pela ponte u → v
    const step1 = trace.steps[1];
    expect(step1.pathNodes).toEqual(['s', 'u', 'v', 't']);
    expect(step1.bottleneck).toBe(10);
    expect(step1.flowValue).toBe(10);
    expect(step1.usesReverseEdge).toBe(false);
    expect(step1.flows['u->v']).toBe(10);
    expect(step1.isOptimal).toBe(false);

    // Etapa 2: desbloqueia explicitamente via aresta reversa v → u
    const step2 = trace.steps[2];
    expect(step2.usesReverseEdge).toBe(true);
    expect(step2.reverseEdgesUsed).toEqual([
      { from: 'v', to: 'u', originalEdgeId: 'u->v' },
    ]);
    expect(step2.pathNodes).toEqual(['s', 'a', 'v', 'u', 'b', 't']);
    expect(step2.bottleneck).toBe(10);
    expect(step2.flowValue).toBe(20);
    expect(step2.flows['u->v']).toBe(0); // fluxo na ponte cancelado!
    expect(step2.isOptimal).toBe(true);
    expect(step2.cutS).toEqual(['s']);
    expect(step2.cutCapacity).toBe(20);
  });

  it('rede-base: rede clássica de 6 nós alcança |f*| = 23 = c(S, T) em 3 etapas com S = {s, a, b, d}', () => {
    const trace = buildPresetTrace('rede-base');
    expect(trace.maxStep).toBe(3);
    expect(trace.steps.map((s) => s.bottleneck)).toEqual([0, 12, 4, 7]);
    expect(trace.steps.map((s) => s.flowValue)).toEqual([0, 12, 16, 23]);
    expect(trace.maxFlow).toBe(23);
    expect(trace.minCutS).toEqual(['s', 'a', 'b', 'd']);
    expect(trace.minCutT).toEqual(['c', 't']);
    expect(trace.minCutCapacity).toBe(23);
  });

  it('bipartido-hall: capacidades unitárias, emparelhamento perfeito de tamanho 3 e caminho alternante residual', () => {
    const trace = buildPresetTrace('bipartido-hall');
    expect(trace.maxFlow).toBe(3);
    expect(trace.minCutCapacity).toBe(3);
    expect(trace.maxStep).toBe(3);

    // A etapa 3 é um caminho alternante que usa arestas reversas y3 → x2 e y2 → x1
    const step3 = trace.steps[3];
    expect(step3.usesReverseEdge).toBe(true);
    expect(step3.flows['x1->y1']).toBe(1);
    expect(step3.flows['x2->y2']).toBe(1);
    expect(step3.flows['x3->y3']).toBe(1);
    expect(step3.flows['x1->y2']).toBe(0);
    expect(step3.flows['x2->y3']).toBe(0);
  });

  it('multiplos-cortes: possui exatamente 2 cortes mínimos distintos com capacidade 9 igual a |f*|', () => {
    const trace = buildPresetTrace('multiplos-cortes');
    expect(trace.maxFlow).toBe(9);
    expect(trace.minCutCapacity).toBe(9);
    expect(trace.minCutS).toEqual(['s', 'a']);

    const allCuts = enumerateMinCuts(trace.network, trace.maxFlow);
    expect(allCuts).toHaveLength(2);
    expect(allCuts).toEqual([
      ['s', 'a'],
      ['s', 'a', 'b', 'c', 'd'],
    ]);
  });
});

describe('funções auxiliares puras (verifyFlowConservation, computeCutCapacity, computeReachableInResidual)', () => {
  it('detecta violações de capacidade e de conservação de fluxo', () => {
    const { network } = getPresetConfig('gargalo-reverso');

    // Fluxo acima da capacidade em s->u
    const overCap = verifyFlowConservation(network, {
      's->u': 12,
      'u->v': 12,
      'v->t': 12,
    });
    expect(overCap.valid).toBe(false);
    expect(overCap.capacityValid).toBe(false);

    // Violação de conservação no nó interno u
    const brokenCons = verifyFlowConservation(network, {
      's->u': 5,
      'u->v': 3,
      'v->t': 3,
    });
    expect(brokenCons.valid).toBe(false);
    expect(brokenCons.conservationValid).toBe(false);
  });

  it('computeReachableInResidual atravessa corretamente aresta reversa quando f(u,v) > 0', () => {
    const { network } = getPresetConfig('gargalo-reverso');
    const trace = computeEdmondsKarpTrace(network);
    const afterStep1 = trace.steps[1].flows;

    // Após etapa 1, s->a->v alcança v, e v->u (reversa com f=10) alcança u -> b -> t!
    const reachable = computeReachableInResidual(network, afterStep1);
    expect(reachable).toContain('u');
    expect(reachable).toContain('t');

    // Após etapa 2 (ótimo), apenas s é alcançável em G_f
    const reachableFinal = computeReachableInResidual(
      network,
      trace.steps[2].flows,
    );
    expect(reachableFinal).toEqual(['s']);
  });
});
