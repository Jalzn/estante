import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const attentionCircuitPropsSchema = z
  .object({
    pattern: z.enum(['ab_ab', 'copy_var', 'few_shot']).default('ab_ab'),
    showLayer1: z.boolean().default(true),
    showLayer2: z.boolean().default(true),
  })
  .strict();

export type AttentionCircuitProps = z.infer<typeof attentionCircuitPropsSchema>;
export type PatternId = AttentionCircuitProps['pattern'];

export const ATTENTION_CIRCUIT_DEFAULT_PROPS: AttentionCircuitProps = {
  pattern: 'ab_ab',
  showLayer1: true,
  showLayer2: true,
};

interface PatternConfig {
  id: PatternId;
  shortLabel: string;
  title: string;
  contextPreview: string;
  tokens: readonly string[];
  /** Posições j* cuja informação de token anterior casa com a consulta final */
  targetSourceIndices: readonly number[];
  /** Índice do token imediatamente anterior ao alvo principal (para destaque da Camada 1) */
  prevKeyIndex: number;
  /** Token alvo esperado na continuação */
  targetToken: string;
  /** Vocabulário de saída exibido na distribuição de previsão */
  vocab: readonly string[];
  /** Identificadores simbólicos dos tokens para construção vetorial Q/K/V */
  symbolIds: readonly string[];
  /** Símbolo de consulta lido pela Camada 2 na última posição */
  queryMatchSymbol: string;
  /** Mapeamento de qual token do vocabulário cada posição escreve via OV da Camada 2 */
  ovCopyToken: readonly (string | null)[];
  /** Logits de base (caminho direto 0-camadas / bigrama local) sobre vocab */
  baselineLogits: readonly number[];
  /** Bônus de logit quando a Camada 2 combina formato few-shot + prev da última posição */
  ovBoostScale: number;
  explanationL1: string;
  explanationL2: string;
}

const PATTERNS: Record<PatternId, PatternConfig> = {
  ab_ab: {
    id: 'ab_ab',
    shortLabel: '[A][B]…[A] → B',
    title: 'Sequência repetida [A][B]…[A] → ?',
    contextPreview: '<bos> A B C D A → ?',
    tokens: ['<bos>', 'A', 'B', 'C', 'D', 'A'],
    targetSourceIndices: [2],
    prevKeyIndex: 1,
    targetToken: 'B',
    vocab: ['B', 'C', 'D', 'A', 'E'],
    symbolIds: ['BOS', 'A', 'B', 'C', 'D', 'A'],
    queryMatchSymbol: 'A',
    ovCopyToken: [null, 'A', 'B', 'C', 'D', 'A'],
    baselineLogits: [0.35, 0.55, 0.4, 0.25, 0.1],
    ovBoostScale: 4.3,
    explanationL1:
      'A Camada 1 (previous-token head) copia a identidade de “A” (pos. 1) para o subespaço prev da posição 2 (“B”).',
    explanationL2:
      'Na posição 5 (“A”), a Camada 2 faz composição K: sua consulta (“procuro quem sucedeu A”) casa com prev=A na pos. 2 e o circuito OV copia “B” para os logits.',
  },
  copy_var: {
    id: 'copy_var',
    shortLabel: 'Cópia de variável',
    title: 'Cópia de variável: x = 7; y = 3; print(x) → ?',
    contextPreview: 'x = 7; y = 3; print(x) → 7',
    tokens: ['<bos>', 'x=', '7', 'y=', '3', 'x='],
    targetSourceIndices: [2],
    prevKeyIndex: 1,
    targetToken: '7',
    vocab: ['7', '3', '0', 'x=', 'y='],
    symbolIds: ['BOS', 'XEQ', 'V7', 'YEQ', 'V3', 'XEQ'],
    queryMatchSymbol: 'XEQ',
    ovCopyToken: [null, 'x=', '7', 'y=', '3', 'x='],
    baselineLogits: [0.25, 0.45, 0.5, 0.15, 0.1],
    ovBoostScale: 4.4,
    explanationL1:
      'A Camada 1 grava o rótulo de atribuição prev=“x=” na posição 2 (“7”) e prev=“y=” na posição 4 (“3”).',
    explanationL2:
      'Ao ler a segunda ocorrência de “x=” (pos. 5), a Camada 2 encontra a posição 2 via composição K e copia o valor “7” para os logits finais.',
  },
  few_shot: {
    id: 'few_shot',
    shortLabel: 'Few-shot EN',
    title: 'Aprendizado em contexto: gato→cat; cão→dog; lobo→?',
    contextPreview: 'gato → cat; cão → dog; lobo → wolf',
    tokens: ['gato', '→', 'cat', 'cão', '→', 'dog', 'lobo', '→'],
    targetSourceIndices: [2, 5],
    prevKeyIndex: 1,
    targetToken: 'wolf',
    vocab: ['wolf', 'cat', 'dog', 'lobo', '→'],
    symbolIds: ['GATO', 'ARR', 'CAT', 'CAO', 'ARR', 'DOG', 'LOBO', 'ARR'],
    queryMatchSymbol: 'ARR',
    ovCopyToken: ['lobo', '→', 'wolf', 'lobo', '→', 'wolf', 'lobo', '→'],
    baselineLogits: [0.1, 0.45, 0.4, 0.65, 0.3],
    ovBoostScale: 4.5,
    explanationL1:
      'A Camada 1 marca prev=“→” nas traduções (“cat” na pos. 2 e “dog” na pos. 5) e grava prev=“lobo” na posição final 7.',
    explanationL2:
      'Na posição 7 (“→”), a cabeça de indução generalizada atende às posições precedidas por “→” (pos. 2 e 5), extrai o subespaço de tradução PT→EN e projeta “lobo” em “wolf”.',
  },
};

const PATTERN_ORDER: readonly PatternId[] = ['ab_ab', 'copy_var', 'few_shot'];

export interface PredictionEntry {
  token: string;
  prob: number;
  baselineProb: number;
  isTarget: boolean;
}

export interface CircuitComputation {
  config: PatternConfig;
  showLayer1: boolean;
  showLayer2: boolean;
  attnL1: number[][];
  attnL2: number[][];
  prevTagWritten: (string | null)[];
  lastQueryAttnL2: number[];
  l1KeyToValWeight: number;
  l2QueryToTargetWeight: number;
  predictions: PredictionEntry[];
  targetProb: number;
  baselineTargetProb: number;
  predEntropy: number;
  circuitIntact: boolean;
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function softmaxRow(scores: number[]): number[] {
  let maxScore = -Infinity;
  for (let i = 0; i < scores.length; i += 1) {
    if (Number.isFinite(scores[i]) && scores[i] > maxScore) {
      maxScore = scores[i];
    }
  }
  const exps = new Array<number>(scores.length).fill(0);
  let sum = 0;
  for (let i = 0; i < scores.length; i += 1) {
    if (Number.isFinite(scores[i])) {
      const e = Math.exp(scores[i] - maxScore);
      exps[i] = e;
      sum += e;
    }
  }
  return exps.map((e) => (sum > 0 ? e / sum : 0));
}

function entropyNats(probs: number[]): number {
  let h = 0;
  for (let i = 0; i < probs.length; i += 1) {
    if (probs[i] > 1e-15) {
      h -= probs[i] * Math.log(probs[i]);
    }
  }
  return h;
}

export function computeInductionCircuit(
  pattern: PatternId,
  showLayer1: boolean,
  showLayer2: boolean,
): CircuitComputation {
  const config = PATTERNS[pattern];
  const T = config.tokens.length;

  // 1. Matriz de atenção da Camada 1 (Previous-Token Head)
  // Construída com escores causais reais que privilegiam j = i - 1.
  const attnL1: number[][] = [];
  for (let i = 0; i < T; i += 1) {
    const scores = new Array<number>(T).fill(-Infinity);
    for (let j = 0; j <= i; j += 1) {
      if (i === 0) {
        scores[j] = 0;
      } else if (j === i - 1) {
        scores[j] = 4.6; // Forte foco no token imediatamente anterior
      } else if (j === 0) {
        scores[j] = 0.25; // Pequeno sink residual em <bos>/pos 0
      } else {
        scores[j] = -0.35 - 0.1 * Math.abs(i - 1 - j);
      }
    }
    attnL1.push(softmaxRow(scores));
  }

  // 2. Estado do subespaço "prev" no fluxo residual após Camada 1
  // Quando showLayer1=true, cada posição i >= 1 armazena uma mistura ponderada por A^(1)
  // dos símbolos anteriores (dominada por symbolIds[i - 1]).
  // Quando showLayer1=false, o subespaço prev fica zerado (nenhuma composição K possível).
  const uniqueSymbols = Array.from(new Set(config.symbolIds));
  const symIdx = new Map<string, number>();
  uniqueSymbols.forEach((s, idx) => symIdx.set(s, idx));
  const D = uniqueSymbols.length;

  const prevVectors: number[][] = Array.from({ length: T }, () => new Array<number>(D).fill(0));
  const currVectors: number[][] = Array.from({ length: T }, (_, i) => {
    const vec = new Array<number>(D).fill(0);
    vec[symIdx.get(config.symbolIds[i]) ?? 0] = 1;
    return vec;
  });

  if (showLayer1) {
    for (let i = 0; i < T; i += 1) {
      for (let j = 0; j <= i; j += 1) {
        const w = attnL1[i][j];
        const sIndex = symIdx.get(config.symbolIds[j]) ?? 0;
        prevVectors[i][sIndex] += w;
      }
    }
  }

  const prevTagWritten: (string | null)[] = config.tokens.map((_, i) => {
    if (!showLayer1) return null;
    if (i === 0) return '∅';
    return config.tokens[i - 1];
  });

  // 3. Matriz de atenção da Camada 2 (Induction Head via composição K)
  // Consulta q_i lê o subespaço "curr" de h^(1)_i; chave k_j lê o subespaço "prev" de h^(1)_j.
  // Se showLayer1=false, prevVectors[j] == 0, logo o produto interno QK de composição K colapsa a 0,
  // restando apenas um pequeno ruído posicional / atração fraca por tokens idênticos (cópia errada de A em vez de B).
  const attnL2: number[][] = [];
  const kScale = 5.2;
  for (let i = 0; i < T; i += 1) {
    const scores = new Array<number>(T).fill(-Infinity);
    for (let j = 0; j <= i; j += 1) {
      let dotKComp = 0;
      for (let d = 0; d < D; d += 1) {
        dotKComp += currVectors[i][d] * prevVectors[j][d];
      }
      // Pequeno viés de ruído residual quando não há sinal K-comp (ex.: sink em pos 0 e leve afinidade direta)
      const sameCurrLeak =
        i > j && config.symbolIds[i] === config.symbolIds[j] ? 0.55 : 0;
      const sinkBias = j === 0 ? 0.35 : 0;
      if (showLayer1) {
        scores[j] = kScale * dotKComp + sinkBias * 0.4;
      } else {
        // Sem Camada 1: dotKComp == 0, atenção colapsa em massa difusa + leve vazamento para o próprio token A
        scores[j] = sinkBias + sameCurrLeak - 0.08 * (i - j);
      }
    }
    attnL2.push(softmaxRow(scores));
  }

  // 4. Distribuição de saída via caminho direto + circuito OV da Camada 2
  const baselineProbs = softmaxRow([...config.baselineLogits]);
  const finalLogits = [...config.baselineLogits];
  const lastRowL2 = attnL2[T - 1];

  if (showLayer2) {
    for (let j = 0; j < T; j += 1) {
      const w = lastRowL2[j];
      const copied = config.ovCopyToken[j];
      if (!copied) continue;
      const vIdx = config.vocab.indexOf(copied);
      if (vIdx >= 0) {
        // Em few-shot, a projeção OV de tradução para "wolf" depende também de prev="lobo" escrito pela Camada 1 na pos. final
        if (pattern === 'few_shot' && !showLayer1 && copied === 'wolf') {
          // Sem a Camada 1, a cabeça só enxerga tokens literais ("cat"/"dog") em vez da transformação de "lobo"
          const rawTok = config.tokens[j];
          const rawIdx = config.vocab.indexOf(rawTok);
          if (rawIdx >= 0) {
            finalLogits[rawIdx] += w * 1.45;
          }
        } else {
          finalLogits[vIdx] += w * config.ovBoostScale;
        }
      }
    }
  }

  const finalProbs = softmaxRow(finalLogits);
  const predictions: PredictionEntry[] = config.vocab.map((tok, idx) => ({
    token: tok,
    prob: finalProbs[idx],
    baselineProb: baselineProbs[idx],
    isTarget: tok === config.targetToken,
  }));

  const targetEntry = predictions.find((p) => p.isTarget) ?? predictions[0];
  const firstTargetIdx = config.targetSourceIndices[0];
  const l1KeyToValWeight = showLayer1 ? attnL1[firstTargetIdx][config.prevKeyIndex] : 0;
  const l2QueryToTargetWeight = showLayer2
    ? config.targetSourceIndices.reduce((acc, idx) => acc + lastRowL2[idx], 0)
    : 0;

  return {
    config,
    showLayer1,
    showLayer2,
    attnL1,
    attnL2,
    prevTagWritten,
    lastQueryAttnL2: lastRowL2,
    l1KeyToValWeight,
    l2QueryToTargetWeight,
    predictions,
    targetProb: targetEntry.prob,
    baselineTargetProb: targetEntry.baselineProb,
    predEntropy: entropyNats(finalProbs),
    circuitIntact: showLayer1 && showLayer2,
  };
}

function AttentionCircuitLabComponent(props: AttentionCircuitProps) {
  const uid = useId();
  const [pattern, setPattern] = useState<PatternId>(props.pattern);
  const [showLayer1, setShowLayer1] = useState<boolean>(props.showLayer1);
  const [showLayer2, setShowLayer2] = useState<boolean>(props.showLayer2);
  const [matrixTab, setMatrixTab] = useState<'l1' | 'l2'>('l2');

  useEffect(() => {
    setPattern(props.pattern);
    setShowLayer1(props.showLayer1);
    setShowLayer2(props.showLayer2);
  }, [props.pattern, props.showLayer1, props.showLayer2]);

  const data = useMemo(
    () => computeInductionCircuit(pattern, showLayer1, showLayer2),
    [pattern, showLayer1, showLayer2],
  );

  const handleReset = () => {
    setPattern(props.pattern);
    setShowLayer1(props.showLayer1);
    setShowLayer2(props.showLayer2);
    setMatrixTab('l2');
  };

  const T = data.config.tokens.length;
  const lastIdx = T - 1;
  const targetSet = new Set(data.config.targetSourceIndices);

  // Geometria do diagrama SVG principal de arcos e fluxo residual
  const flowW = 700;
  const flowH = 338;
  const padX = 56;
  const stepX = T > 1 ? (flowW - padX * 2) / (T - 1) : 0;
  const colX = (i: number) => padX + i * stepX;

  const yL1ArcBase = 88;
  const yTokenBox = 98;
  const yResidualBox = 148;
  const yL2ArcBase = 212;

  // Geometria da matriz selecionada (A^(1) ou A^(2))
  const activeMatrix = matrixTab === 'l1' ? data.attnL1 : data.attnL2;
  const isActiveMatrixEnabled = matrixTab === 'l1' ? showLayer1 : showLayer2;
  const matW = 340;
  const matH = 290;
  const matLeft = 56;
  const matTop = 44;
  const matAvailW = matW - matLeft - 14;
  const matAvailH = matH - matTop - 28;
  const cellGap = 2.5;
  const cellW = (matAvailW - cellGap * (T - 1)) / T;
  const cellH = (matAvailH - cellGap * (T - 1)) / T;

  // Geometria do gráfico de distribuição de saída
  const distW = 340;
  const distH = 264;

  // Mensagem de diagnóstico conforme o estado das 2 camadas
  const statusBanner = (() => {
    if (showLayer1 && showLayer2) {
      return {
        isWarn: false,
        title: 'Circuito de indução completo (L1 + L2 ativos):',
        body: `${data.config.explanationL1} ${data.config.explanationL2}`,
      };
    }
    if (!showLayer1 && showLayer2) {
      return {
        isWarn: true,
        title: 'Composição K quebrada (Camada 1 desligada):',
        body: `Sem a Camada 1 gravando o token anterior no fluxo residual, a Camada 2 não encontra a chave de endereço na posição de “${data.config.targetToken}”. A atenção se dispersa e P(“${data.config.targetToken}”) cai para ${formatPt(data.targetProb * 100, 1)}%.`,
      };
    }
    if (showLayer1 && !showLayer2) {
      return {
        isWarn: true,
        title: 'Leitura ausente (Camada 2 desligada):',
        body: `A Camada 1 ainda grava corretamente o subespaço prev no fluxo residual, mas sem a Camada 2 para ler esse endereço e copiar o valor via circuito OV, a saída regride ao caminho direto (P(“${data.config.targetToken}”) = ${formatPt(data.targetProb * 100, 1)}%).`,
      };
    }
    return {
      isWarn: true,
      title: 'Ambas as camadas desligadas (caminho direto 0-camadas):',
      body: `Restam apenas os logits de base do token atual, sem memória de contexto nem composição entre cabeças. P(“${data.config.targetToken}”) = ${formatPt(data.targetProb * 100, 1)}%.`,
    };
  })();

  return (
    <div
      className="acl-root"
      role="region"
      aria-label="Laboratório interativo do circuito de cabeças de indução em duas camadas"
    >
      <style>{`
        .acl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .acl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .acl-presets {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.38rem;
        }
        .acl-group-label {
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .acl-btn {
          min-height: 44px;
          padding: 0.35rem 0.78rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.8rem;
          font-weight: 600;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .acl-btn--mono {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.78rem;
        }
        .acl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .acl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .acl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .acl-btn:focus-visible,
        .acl-switch:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .acl-controls {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.6rem 0.9rem;
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
        }
        .acl-toggles {
          display: flex;
          flex-wrap: wrap;
          gap: 0.5rem;
        }
        .acl-switch {
          min-height: 44px;
          padding: 0.35rem 0.8rem;
          border-radius: 8px;
          border: 1.5px solid var(--border-strong);
          background: var(--surface);
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.8rem;
          font-weight: 600;
          display: inline-flex;
          align-items: center;
          gap: 0.52rem;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease;
        }
        .acl-switch[aria-checked="true"] {
          border-color: var(--accent);
          background: var(--accent-soft);
        }
        .acl-switch-track {
          width: 34px;
          height: 19px;
          border-radius: 999px;
          background: var(--border-strong);
          position: relative;
          flex-shrink: 0;
          transition: background-color 140ms ease;
        }
        .acl-switch[aria-checked="true"] .acl-switch-track {
          background: var(--accent);
        }
        .acl-switch-thumb {
          position: absolute;
          top: 2px;
          left: 2px;
          width: 15px;
          height: 15px;
          border-radius: 50%;
          background: var(--paper);
          transition: transform 140ms ease;
        }
        .acl-switch[aria-checked="true"] .acl-switch-thumb {
          transform: translateX(15px);
        }
        .acl-dot {
          width: 9px;
          height: 9px;
          border-radius: 50%;
          flex-shrink: 0;
        }
        .acl-context-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.77rem;
          font-weight: 600;
          padding: 0.28rem 0.6rem;
          border-radius: 999px;
          background: var(--surface);
          border: 1px solid var(--line);
          color: var(--ink);
        }
        .acl-banner {
          margin-top: 0.7rem;
          padding: 0.52rem 0.78rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.42;
          border-left: 3.5px solid var(--ok);
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ink);
        }
        .acl-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .acl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .acl-metric {
          padding: 0 0.72rem;
          min-width: 0;
        }
        .acl-metric:first-child {
          padding-left: 0;
        }
        .acl-metric:last-child {
          padding-right: 0;
        }
        .acl-metric + .acl-metric {
          border-left: 1px solid var(--line);
        }
        .acl-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .acl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.98rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .acl-metric-value--ok {
          color: var(--ok);
        }
        .acl-metric-value--warn {
          color: var(--warn);
        }
        .acl-metric-value--c1 {
          color: var(--chart-1, #006ba4);
        }
        .acl-metric-value--c2 {
          color: var(--chart-2, #b85000);
        }
        .acl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .acl-flow-panel {
          margin-top: 0.8rem;
          padding: 0.72rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
        }
        .acl-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .acl-panel {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.7rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .acl-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.35rem;
          margin-bottom: 0.35rem;
        }
        .acl-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .acl-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .acl-tab-group {
          display: inline-flex;
          gap: 0.3rem;
        }
        .acl-tab-btn {
          min-height: 44px;
          padding: 0.25rem 0.6rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: var(--paper);
          color: var(--ink);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 600;
          cursor: pointer;
        }
        .acl-tab-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .acl-tab-btn:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .acl-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .acl-panel-note {
          margin: 0.1rem 0 0;
          font-size: 0.75rem;
          line-height: 1.4;
          color: var(--muted);
        }
        @media (max-width: 720px) {
          .acl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .acl-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .acl-panels {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      {/* Cabeçalho: seletor de padrão + reset */}
      <div className="acl-header">
        <div className="acl-presets" role="group" aria-label="Padrões de sequência para o circuito de indução">
          <span className="acl-group-label">Padrão:</span>
          {PATTERN_ORDER.map((pid) => (
            <button
              key={pid}
              type="button"
              className={`acl-btn${pid === 'ab_ab' ? ' acl-btn--mono' : ''}`}
              data-active={pattern === pid}
              aria-label={`Selecionar padrão ${PATTERNS[pid].title}`}
              onClick={() => setPattern(pid)}
            >
              {PATTERNS[pid].shortLabel}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="acl-btn acl-btn--reset"
          aria-label="Resetar o laboratório de circuito de indução"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      {/* Toggles independentes das Camadas 1 e 2 */}
      <div className="acl-controls">
        <div className="acl-toggles">
          <button
            type="button"
            role="switch"
            aria-checked={showLayer1}
            className="acl-switch"
            aria-label="Alternar Camada 1 — cabeça de token anterior"
            onClick={() => setShowLayer1((v) => !v)}
          >
            <span className="acl-switch-track" aria-hidden="true">
              <span className="acl-switch-thumb" />
            </span>
            <span
              className="acl-dot"
              style={{ background: 'var(--chart-1, #006ba4)' }}
              aria-hidden="true"
            />
            <span>Camada 1 · Previous-token</span>
          </button>

          <button
            type="button"
            role="switch"
            aria-checked={showLayer2}
            className="acl-switch"
            aria-label="Alternar Camada 2 — cabeça de indução"
            onClick={() => setShowLayer2((v) => !v)}
          >
            <span className="acl-switch-track" aria-hidden="true">
              <span className="acl-switch-thumb" />
            </span>
            <span
              className="acl-dot"
              style={{ background: 'var(--chart-2, #b85000)' }}
              aria-hidden="true"
            />
            <span>Camada 2 · Induction head</span>
          </button>
        </div>

        <span className="acl-context-pill" aria-label="Sequência de entrada atual">
          {data.config.contextPreview}
        </span>
      </div>

      {/* Banner de diagnóstico mecânico */}
      <div
        className={`acl-banner${statusBanner.isWarn ? ' acl-banner--warn' : ''}`}
        aria-live="polite"
      >
        <strong>{statusBanner.title}</strong> {statusBanner.body}
      </div>

      {/* Painel de 4 métricas-chave */}
      <div className="acl-metrics">
        <div className="acl-metric">
          <div className="acl-metric-label">Probabilidade do alvo (“{data.config.targetToken}”)</div>
          <div
            className={`acl-metric-value ${
              data.targetProb >= 0.65 ? 'acl-metric-value--ok' : 'acl-metric-value--warn'
            }`}
          >
            {formatPt(data.targetProb * 100, 1)}%
          </div>
          <div className="acl-metric-sub">
            Base 0-camadas: {formatPt(data.baselineTargetProb * 100, 1)}%
          </div>
        </div>

        <div className="acl-metric">
          <div className="acl-metric-label">Camada 1 (pos. alvo ← anterior)</div>
          <div
            className={`acl-metric-value ${
              showLayer1 ? 'acl-metric-value--c1' : 'acl-metric-value--warn'
            }`}
          >
            {showLayer1 ? `${formatPt(data.l1KeyToValWeight * 100, 1)}%` : '0,0% (off)'}
          </div>
          <div className="acl-metric-sub">
            {showLayer1
              ? `Grava prev=“${data.config.tokens[data.config.prevKeyIndex]}”`
              : 'Subespaço prev vazio'}
          </div>
        </div>

        <div className="acl-metric">
          <div className="acl-metric-label">Camada 2 (consulta → alvo)</div>
          <div
            className={`acl-metric-value ${
              data.circuitIntact ? 'acl-metric-value--c2' : 'acl-metric-value--warn'
            }`}
          >
            {showLayer2 ? `${formatPt(data.l2QueryToTargetWeight * 100, 1)}%` : '0,0% (off)'}
          </div>
          <div className="acl-metric-sub">
            {data.circuitIntact
              ? 'Composição K ativa'
              : showLayer2
                ? 'Sem chave prev — colapsada'
                : 'Cópia OV desligada'}
          </div>
        </div>

        <div className="acl-metric">
          <div className="acl-metric-label">Entropia da previsão H</div>
          <div
            className={`acl-metric-value ${
              data.predEntropy < 0.7 ? 'acl-metric-value--ok' : 'acl-metric-value--warn'
            }`}
          >
            {formatPt(data.predEntropy, 2)} nats
          </div>
          <div className="acl-metric-sub">
            Máx. uniforme: {formatPt(Math.log(data.config.vocab.length), 2)} nats
          </div>
        </div>
      </div>

      {/* Painel principal SVG: Fluxo residual + arcos das Camadas 1 e 2 */}
      <div className="acl-flow-panel">
        <div className="acl-panel-head">
          <span className="acl-panel-title">
            Fluxo residual e arcos de atenção — Composição K (Camada 1 → Camada 2)
          </span>
          <span className="acl-panel-sub">
            ① L1 grava prev no fluxo · ② L2 consulta prev e copia valor
          </span>
        </div>

        <svg
          className="acl-svg"
          viewBox={`0 0 ${flowW} ${flowH}`}
          role="img"
          aria-label={`Diagrama interativo de arcos de atenção e fluxo residual para o padrão ${data.config.title}, com Camada 1 ${showLayer1 ? 'ativada' : 'desativada'} e Camada 2 ${showLayer2 ? 'ativada' : 'desativada'}. Probabilidade de prever ${data.config.targetToken}: ${formatPt(data.targetProb * 100, 1)} por cento.`}
        >
          <defs>
            <marker
              id={`${uid}-arrow-c1`}
              viewBox="0 0 10 10"
              refX="7"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--chart-1, #006ba4)" />
            </marker>
            <marker
              id={`${uid}-arrow-c2`}
              viewBox="0 0 10 10"
              refX="7"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--chart-2, #b85000)" />
            </marker>
            <marker
              id={`${uid}-arrow-muted`}
              viewBox="0 0 10 10"
              refX="7"
              refY="5"
              markerWidth="5.5"
              markerHeight="5.5"
              orient="auto-start-reverse"
            >
              <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--muted)" />
            </marker>
          </defs>

          {/* Faixa superior: Camada 1 (Previous-Token Head) */}
          <text
            x={14}
            y={20}
            fontSize="11"
            fontWeight="700"
            fill={showLayer1 ? 'var(--chart-1, #006ba4)' : 'var(--muted)'}
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            ① Camada 1 — Previous-token head {showLayer1 ? '(ativa)' : '(DESLIGADA)'}
          </text>
          <text
            x={flowW - 14}
            y={20}
            textAnchor="end"
            fontSize="10"
            fill="var(--muted)"
            fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
          >
            {showLayer1
              ? `A⁽¹⁾[i, i−1] ≈ ${formatPt(data.l1KeyToValWeight, 2)}`
              : 'h⁽¹⁾ sem escrita prev'}
          </text>

          {/* Arcos da Camada 1: de j = i - 1 para i */}
          {data.config.tokens.map((_, i) => {
            if (i === 0) return null;
            const xFrom = colX(i - 1);
            const xTo = colX(i);
            const midX = (xFrom + xTo) / 2;
            const isHighlighted = targetSet.has(i);
            const w = data.attnL1[i][i - 1];
            const arcTop = isHighlighted ? 34 : 50;
            const strokeColor = showLayer1
              ? isHighlighted
                ? 'var(--chart-1, #006ba4)'
                : 'var(--border-strong)'
              : 'var(--line)';
            return (
              <g key={`l1-arc-${i}`}>
                <path
                  d={`M ${xFrom.toFixed(1)} ${yL1ArcBase} Q ${midX.toFixed(1)} ${arcTop} ${xTo.toFixed(1)} ${yL1ArcBase}`}
                  fill="none"
                  stroke={strokeColor}
                  strokeWidth={showLayer1 ? (isHighlighted ? 3.2 : 1.5) : 1.2}
                  strokeDasharray={showLayer1 ? (isHighlighted ? undefined : '3 2.5') : '4 4'}
                  strokeOpacity={showLayer1 ? (isHighlighted ? 0.95 : 0.65) : 0.45}
                  markerEnd={
                    showLayer1 && isHighlighted
                      ? `url(#${uid}-arrow-c1)`
                      : showLayer1
                        ? `url(#${uid}-arrow-muted)`
                        : undefined
                  }
                />
                {showLayer1 && isHighlighted && (
                  <g>
                    <rect
                      x={midX - 28}
                      y={arcTop - 4}
                      width={56}
                      height={16}
                      rx="4"
                      fill="var(--paper)"
                      stroke="var(--chart-1, #006ba4)"
                      strokeWidth="1"
                    />
                    <text
                      x={midX}
                      y={arcTop + 8}
                      textAnchor="middle"
                      fontSize="9.5"
                      fontWeight="700"
                      fill="var(--chart-1, #006ba4)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      {formatPt(w, 2)}
                    </text>
                  </g>
                )}
              </g>
            );
          })}

          {/* Faixa central: Tokens + Fluxo residual h^(1) */}
          <line
            x1={18}
            y1={141}
            x2={flowW - 18}
            y2={141}
            stroke="var(--line)"
            strokeWidth="1"
            strokeDasharray="2 3"
          />
          <text
            x={14}
            y={136}
            fontSize="9.5"
            fontWeight="600"
            fill="var(--muted)"
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            Fluxo residual h⁽¹⁾ (atual ⊕ prev)
          </text>

          {data.config.tokens.map((tok, i) => {
            const cx = colX(i);
            const boxW = Math.min(76, stepX - 10);
            const isTargetSrc = targetSet.has(i);
            const isFinalQuery = i === lastIdx;
            const prevTag = data.prevTagWritten[i];

            const tokenBorder = isFinalQuery
              ? 'var(--chart-2, #b85000)'
              : isTargetSrc
                ? 'var(--chart-1, #006ba4)'
                : 'var(--border-strong)';

            const resFill =
              showLayer1 && isTargetSrc
                ? 'var(--accent-soft)'
                : 'var(--surface)';

            return (
              <g key={`tok-col-${i}`}>
                {/* Linha vertical do barramento residual */}
                <line
                  x1={cx}
                  y1={yTokenBox + 28}
                  x2={cx}
                  y2={yL2ArcBase}
                  stroke={isTargetSrc || isFinalQuery ? tokenBorder : 'var(--line)'}
                  strokeWidth={isTargetSrc || isFinalQuery ? 1.8 : 1.1}
                />

                {/* Caixa do token de entrada */}
                <rect
                  x={cx - boxW / 2}
                  y={yTokenBox}
                  width={boxW}
                  height={28}
                  rx="6"
                  fill={isFinalQuery ? 'var(--warn-soft, var(--surface))' : 'var(--surface)'}
                  stroke={tokenBorder}
                  strokeWidth={isFinalQuery || isTargetSrc ? 1.8 : 1.1}
                />
                <text
                  x={cx}
                  y={yTokenBox + 17.5}
                  textAnchor="middle"
                  fontSize="11.5"
                  fontWeight="700"
                  fill="var(--ink)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {tok}
                </text>

                {/* Índice de posição discreto */}
                <text
                  x={cx}
                  y={yTokenBox - 4}
                  textAnchor="middle"
                  fontSize="8.8"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  t={i}
                </text>

                {/* Bloco de estado residual pós-Camada 1 */}
                <rect
                  x={cx - boxW / 2 - 2}
                  y={yResidualBox}
                  width={boxW + 4}
                  height={44}
                  rx="6"
                  fill={resFill}
                  stroke={
                    showLayer1 && isTargetSrc
                      ? 'var(--chart-1, #006ba4)'
                      : isFinalQuery
                        ? 'var(--chart-2, #b85000)'
                        : 'var(--line)'
                  }
                  strokeWidth={showLayer1 && isTargetSrc ? 1.8 : 1.1}
                />
                <text
                  x={cx}
                  y={yResidualBox + 16}
                  textAnchor="middle"
                  fontSize="9.2"
                  fontWeight="600"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  curr:{tok}
                </text>
                <text
                  x={cx}
                  y={yResidualBox + 33}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontWeight="700"
                  fill={
                    !showLayer1
                      ? 'var(--warn)'
                      : isTargetSrc
                        ? 'var(--chart-1, #006ba4)'
                        : 'var(--ink)'
                  }
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {showLayer1 ? `prev:${prevTag}` : 'prev:—'}
                </text>
              </g>
            );
          })}

          {/* Faixa inferior: Camada 2 (Induction Head — composição K) */}
          <text
            x={14}
            y={flowH - 12}
            fontSize="11"
            fontWeight="700"
            fill={
              data.circuitIntact
                ? 'var(--chart-2, #b85000)'
                : showLayer2
                  ? 'var(--warn)'
                  : 'var(--muted)'
            }
            fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
          >
            ② Camada 2 — Induction head{' '}
            {!showLayer2
              ? '(DESLIGADA)'
              : showLayer1
                ? `(K-comp → copia “${data.config.targetToken}”)`
                : '(sem chave prev — atenção difusa)'}
          </text>

          {/* Arcos da Camada 2 da última posição de consulta para todas as posições j */}
          {data.lastQueryAttnL2.map((w, j) => {
            if (!showLayer2) {
              // Apenas mostra arco fantasma tracejado para o alvo principal
              if (!targetSet.has(j)) return null;
              const xSrc = colX(j);
              const xDst = colX(lastIdx);
              const midX = (xSrc + xDst) / 2;
              const arcBottom = 296;
              return (
                <path
                  key={`l2-off-${j}`}
                  d={`M ${xSrc.toFixed(1)} ${yL2ArcBase} Q ${midX.toFixed(1)} ${arcBottom} ${xDst.toFixed(1)} ${yL2ArcBase}`}
                  fill="none"
                  stroke="var(--line)"
                  strokeWidth="1.5"
                  strokeDasharray="5 4"
                />
              );
            }

            if (w < 0.08 && !targetSet.has(j)) return null;
            const xSrc = colX(j);
            const xDst = colX(lastIdx);
            const span = Math.max(1, lastIdx - j);
            const midX = (xSrc + xDst) / 2;
            const depth = j === lastIdx ? 256 : Math.min(316, 240 + span * 16);
            const isTargetArc = targetSet.has(j);
            const strokeColor =
              showLayer1 && isTargetArc
                ? 'var(--chart-2, #b85000)'
                : !showLayer1
                  ? 'var(--warn)'
                  : 'var(--border-strong)';

            const dPath =
              j === lastIdx
                ? `M ${(xDst - 10).toFixed(1)} ${yL2ArcBase} C ${(xDst - 22).toFixed(1)} 258, ${(xDst + 22).toFixed(1)} 258, ${(xDst + 10).toFixed(1)} ${yL2ArcBase}`
                : `M ${xSrc.toFixed(1)} ${yL2ArcBase} Q ${midX.toFixed(1)} ${depth} ${xDst.toFixed(1)} ${yL2ArcBase}`;

            return (
              <g key={`l2-arc-${j}`}>
                <path
                  d={dPath}
                  fill="none"
                  stroke={strokeColor}
                  strokeWidth={Math.max(1.2, w * 5.2)}
                  strokeOpacity={showLayer1 ? Math.max(0.25, Math.min(0.96, w * 1.15)) : 0.65}
                  strokeDasharray={showLayer1 && isTargetArc ? undefined : '4 3'}
                  markerEnd={
                    showLayer1 && isTargetArc
                      ? `url(#${uid}-arrow-c2)`
                      : `url(#${uid}-arrow-muted)`
                  }
                />
                {((showLayer1 && isTargetArc) || (!showLayer1 && w >= 0.22)) && j !== lastIdx && (
                  <g>
                    <rect
                      x={midX - 38}
                      y={depth - 20}
                      width={76}
                      height={17}
                      rx="4"
                      fill="var(--paper)"
                      stroke={strokeColor}
                      strokeWidth="1.1"
                    />
                    <text
                      x={midX}
                      y={depth - 8}
                      textAnchor="middle"
                      fontSize="9.5"
                      fontWeight="700"
                      fill={strokeColor}
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      A⁽²⁾={formatPt(w, 2)}
                    </text>
                  </g>
                )}
              </g>
            );
          })}

          {/* Badge de saída no canto inferior direito */}
          <g>
            <rect
              x={flowW - 188}
              y={flowH - 30}
              width={176}
              height={22}
              rx="5"
              fill={data.circuitIntact ? 'var(--ok-soft, var(--accent-soft))' : 'var(--warn-soft, var(--surface))'}
              stroke={data.circuitIntact ? 'var(--ok)' : 'var(--warn)'}
              strokeWidth="1.1"
            />
            <text
              x={flowW - 100}
              y={flowH - 15.5}
              textAnchor="middle"
              fontSize="10"
              fontWeight="700"
              fill={data.circuitIntact ? 'var(--ok)' : 'var(--warn)'}
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              P(“{data.config.targetToken}”) = {formatPt(data.targetProb * 100, 1)}%
            </text>
          </g>
        </svg>
      </div>

      {/* Dois painéis inferiores: Matriz de atenção (L1/L2) + Distribuição de saída */}
      <div className="acl-panels">
        {/* Painel esquerdo: Matriz de atenção causal A^(1) ou A^(2) */}
        <div className="acl-panel">
          <div className="acl-panel-head">
            <span className="acl-panel-title">
              Matriz {matrixTab === 'l1' ? 'A⁽¹⁾ (Camada 1)' : 'A⁽²⁾ (Camada 2)'}
            </span>
            <div className="acl-tab-group" role="group" aria-label="Selecionar matriz de atenção">
              <button
                type="button"
                className="acl-tab-btn"
                data-active={matrixTab === 'l1'}
                aria-label="Exibir matriz de atenção da Camada 1"
                onClick={() => setMatrixTab('l1')}
              >
                A⁽¹⁾
              </button>
              <button
                type="button"
                className="acl-tab-btn"
                data-active={matrixTab === 'l2'}
                aria-label="Exibir matriz de atenção da Camada 2"
                onClick={() => setMatrixTab('l2')}
              >
                A⁽²⁾
              </button>
            </div>
          </div>

          <svg
            className="acl-svg"
            viewBox={`0 0 ${matW} ${matH}`}
            role="img"
            aria-label={`Mapa de calor da matriz de atenção ${matrixTab === 'l1' ? 'da Camada 1 (token anterior)' : 'da Camada 2 (cabeça de indução)'}`}
          >
            <defs>
              <pattern
                id={`${uid}-causal-hatch`}
                width="6"
                height="6"
                patternUnits="userSpaceOnUse"
                patternTransform="rotate(45)"
              >
                <rect width="6" height="6" fill="var(--surface)" />
                <line x1="0" y1="0" x2="0" y2="6" stroke="var(--line)" strokeWidth="1.8" />
              </pattern>
            </defs>

            <text
              x={matLeft + matAvailW / 2}
              y={15}
              textAnchor="middle"
              fontSize="10"
              fontWeight="700"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Chaves (posições j) {!isActiveMatrixEnabled ? '— CAMADA DESLIGADA' : ''}
            </text>

            {/* Cabeçalhos de coluna */}
            {data.config.tokens.map((tok, j) => {
              const x = matLeft + j * (cellW + cellGap) + cellW / 2;
              return (
                <text
                  key={`mc-${j}`}
                  x={x}
                  y={matTop - 9}
                  textAnchor="middle"
                  fontSize={T > 6 ? '9.2' : '10'}
                  fontWeight="600"
                  fill={targetSet.has(j) ? 'var(--accent)' : 'var(--ink)'}
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {tok}
                </text>
              );
            })}

            {/* Linhas e células */}
            {data.config.tokens.map((tok, i) => {
              const y = matTop + i * (cellH + cellGap);
              return (
                <g key={`mr-${i}`}>
                  <text
                    x={matLeft - 6}
                    y={y + cellH / 2 + 3.5}
                    textAnchor="end"
                    fontSize={T > 6 ? '9.2' : '10'}
                    fontWeight={i === lastIdx ? '700' : '600'}
                    fill={i === lastIdx ? 'var(--chart-2, #b85000)' : 'var(--ink)'}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tok}
                  </text>

                  {data.config.tokens.map((_, j) => {
                    const x = matLeft + j * (cellW + cellGap);
                    if (j > i) {
                      return (
                        <rect
                          key={`cell-${i}-${j}`}
                          x={x}
                          y={y}
                          width={cellW}
                          height={cellH}
                          rx="3"
                          fill={`url(#${uid}-causal-hatch)`}
                          stroke="var(--line)"
                          strokeWidth="0.7"
                        />
                      );
                    }

                    const val = isActiveMatrixEnabled ? activeMatrix[i][j] : 0;
                    const fillVar =
                      matrixTab === 'l1'
                        ? 'var(--chart-1, #006ba4)'
                        : 'var(--chart-2, #b85000)';
                    const isKeyCell =
                      isActiveMatrixEnabled &&
                      ((matrixTab === 'l1' && targetSet.has(i) && j === i - 1) ||
                        (matrixTab === 'l2' && i === lastIdx && targetSet.has(j) && showLayer1));

                    const txtFill = val >= 0.5 ? 'var(--paper)' : 'var(--ink)';

                    return (
                      <g key={`cell-${i}-${j}`}>
                        <rect
                          x={x}
                          y={y}
                          width={cellW}
                          height={cellH}
                          rx="3"
                          fill="var(--paper)"
                          stroke={isKeyCell ? fillVar : 'var(--line)'}
                          strokeWidth={isKeyCell ? 1.8 : 0.8}
                        />
                        <rect
                          x={x}
                          y={y}
                          width={cellW}
                          height={cellH}
                          rx="3"
                          fill={fillVar}
                          fillOpacity={isActiveMatrixEnabled ? Math.min(0.92, 0.04 + val * 0.88) : 0.03}
                        />
                        <text
                          x={x + cellW / 2}
                          y={y + cellH / 2 + 3.5}
                          textAnchor="middle"
                          fontSize={T > 6 ? '8.5' : '9.8'}
                          fontWeight={val >= 0.35 ? '700' : '500'}
                          fill={isActiveMatrixEnabled ? txtFill : 'var(--muted)'}
                          fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                        >
                          {isActiveMatrixEnabled ? formatPt(val, 2) : '—'}
                        </text>
                      </g>
                    );
                  })}
                </g>
              );
            })}

            <text
              x={matLeft}
              y={matH - 8}
              fontSize="9.5"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              {matrixTab === 'l1'
                ? 'Subdiagonal (j = i − 1) concentra a cópia do token anterior.'
                : showLayer1
                  ? 'Última linha foca na posição precedida pela chave.'
                  : 'Sem Camada 1, a última linha perde o pico de indução.'}
            </text>
          </svg>
        </div>

        {/* Painel direito: Distribuição de previsão ao vivo */}
        <div className="acl-panel">
          <div className="acl-panel-head">
            <span className="acl-panel-title">Distribuição de previsão P(xₜ₊₁ | contexto)</span>
            <span className="acl-panel-sub">alvo: “{data.config.targetToken}”</span>
          </div>

          <svg
            className="acl-svg"
            viewBox={`0 0 ${distW} ${distH}`}
            role="img"
            aria-label={`Distribuição de probabilidade prevista para o próximo token. O token alvo ${data.config.targetToken} tem probabilidade ${formatPt(data.targetProb * 100, 1)} por cento.`}
          >
            <text
              x={14}
              y={22}
              fontSize="9.5"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Logits finais → softmax (tracejado = base 0-camadas)
            </text>

            {(() => {
              const topY = 44;
              const rowH = 42;
              const barLeft = 66;
              const barMaxW = 204;

              return data.predictions.map((entry, idx) => {
                const y = topY + idx * rowH;
                const w = Math.max(2, entry.prob * barMaxW);
                const baseX = barLeft + entry.baselineProb * barMaxW;
                const barFill = entry.isTarget
                  ? data.circuitIntact
                    ? 'var(--ok)'
                    : 'var(--warn)'
                  : 'var(--chart-1, #006ba4)';

                return (
                  <g key={`pred-${entry.token}`}>
                    <text
                      x={barLeft - 8}
                      y={y + 17}
                      textAnchor="end"
                      fontSize="11.5"
                      fontWeight={entry.isTarget ? '700' : '600'}
                      fill={entry.isTarget ? barFill : 'var(--ink)'}
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      {entry.token}
                    </text>

                    {/* Trilho de fundo */}
                    <rect
                      x={barLeft}
                      y={y + 4}
                      width={barMaxW}
                      height={18}
                      rx="4"
                      fill="var(--surface)"
                      stroke="var(--line)"
                      strokeWidth="0.9"
                    />

                    {/* Barra principal */}
                    <rect
                      x={barLeft}
                      y={y + 4}
                      width={w}
                      height={18}
                      rx="4"
                      fill={barFill}
                      fillOpacity={entry.isTarget ? 0.92 : 0.55}
                    />

                    {/* Marcador da base 0-camadas */}
                    <line
                      x1={baseX}
                      y1={y + 1}
                      x2={baseX}
                      y2={y + 25}
                      stroke="var(--ink)"
                      strokeWidth="1.5"
                      strokeDasharray="2.5 2"
                    />

                    {/* Percentual à direita */}
                    <text
                      x={distW - 12}
                      y={y + 17}
                      textAnchor="end"
                      fontSize="11"
                      fontWeight="700"
                      fill={entry.isTarget ? barFill : 'var(--ink)'}
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      {formatPt(entry.prob * 100, 1)}%
                    </text>

                    {/* Tag discreta no alvo */}
                    {entry.isTarget && (
                      <text
                        x={barLeft}
                        y={y + 34}
                        fontSize="9.3"
                        fontWeight="600"
                        fill={barFill}
                        fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                      >
                        {data.circuitIntact
                          ? '★ Alvo promovido pelo circuito de indução'
                          : '⚠ Alvo sem reforço de indução (colapsado)'}
                      </text>
                    )}
                  </g>
                );
              });
            })()}

          </svg>
          <p className="acl-panel-note">
            Teste desligar a Camada 1 mantendo a Camada 2 ligada para ver o colapso.
          </p>
        </div>
      </div>
    </div>
  );
}

export const attentionCircuitLabWidget: WidgetDefinition<AttentionCircuitProps> = {
  id: 'attention-circuit-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Circuito de cabeças de indução (composição K em duas camadas)',
  propsSchema: attentionCircuitPropsSchema,
  defaultProps: ATTENTION_CIRCUIT_DEFAULT_PROPS,
  Component: AttentionCircuitLabComponent,
};

export default attentionCircuitLabWidget;
