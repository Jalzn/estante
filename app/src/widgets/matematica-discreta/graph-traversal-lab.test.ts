// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_GRAPH_TRAVERSAL_LAB_PROPS,
  GRAPH_TRAVERSAL_MODE_OPTIONS,
  GRAPH_TRAVERSAL_PRESETS,
  adjacencyMatrix,
  analyzeGraphTraversalState,
  checkBipartite,
  classifyEulerian,
  computeDegrees,
  countTrianglesFromA3,
  findBridges,
  getGraphPresetConfig,
  graphTraversalLabPropsSchema,
  graphTraversalLabWidget,
  matrixPower,
  matrixTrace,
  resolveInitialState,
  runBfs,
  runDfs,
} from './graph-traversal-lab';

describe('graph-traversal-lab widget — contrato, rótulos PT-BR e propsSchema', () => {
  it('satisfaz WidgetDefinition com metadados, presets e modos exatos em PT-BR', () => {
    expect(isWidgetDefinition(graphTraversalLabWidget)).toBe(true);
    expect(graphTraversalLabWidget.id).toBe('graph-traversal-lab');
    expect(graphTraversalLabWidget.bookSlug).toBe('matematica-discreta');
    expect(graphTraversalLabWidget.kind).toBe('interactive_lab');
    expect(graphTraversalLabWidget.defaultProps).toEqual({
      preset: 'euleriano-konigsberg',
      mode: 'bfs',
      powerK: 2,
    });

    expect(GRAPH_TRAVERSAL_PRESETS.map((p) => p.label)).toEqual([
      'Pontes de Königsberg (Euleriano)',
      'Cubo Bipartido (Q₃)',
      'Ciclo Ímpar (C₅ + Corda)',
      'Ponte Crítica (Rede)',
    ]);

    expect(GRAPH_TRAVERSAL_MODE_OPTIONS.map((m) => m.label)).toEqual([
      'Busca em Largura (BFS)',
      'Busca em Profundidade (DFS)',
      'Potência Aᵏ (Passeios)',
    ]);
  });

  it('valida defaultProps, objeto vazio e combinações válidas em propsSchema', () => {
    expect(
      graphTraversalLabPropsSchema.safeParse(DEFAULT_GRAPH_TRAVERSAL_LAB_PROPS)
        .success,
    ).toBe(true);
    expect(graphTraversalLabPropsSchema.safeParse({}).success).toBe(true);

    for (const preset of GRAPH_TRAVERSAL_PRESETS) {
      for (const mode of GRAPH_TRAVERSAL_MODE_OPTIONS) {
        for (const powerK of [1, 2, 3, 4, 5]) {
          expect(
            graphTraversalLabPropsSchema.safeParse({
              preset: preset.id,
              mode: mode.id,
              powerK,
            }).success,
          ).toBe(true);
        }
      }
    }
  });

  it('rejeita valores fora do domínio e propriedades extras (.strict())', () => {
    expect(
      graphTraversalLabPropsSchema.safeParse({ preset: 'desconhecido' }).success,
    ).toBe(false);
    expect(
      graphTraversalLabPropsSchema.safeParse({ mode: 'dijkstra' }).success,
    ).toBe(false);
    expect(
      graphTraversalLabPropsSchema.safeParse({ powerK: 0 }).success,
    ).toBe(false);
    expect(
      graphTraversalLabPropsSchema.safeParse({ powerK: 6 }).success,
    ).toBe(false);
    expect(
      graphTraversalLabPropsSchema.safeParse({ powerK: 2.5 }).success,
    ).toBe(false);
    expect(
      graphTraversalLabPropsSchema.safeParse({ extraProp: true }).success,
    ).toBe(false);
  });

  it('resolveInitialState aplica defaults e carrega origem/destino coerentes', () => {
    const def = resolveInitialState({});
    expect(def.preset).toBe('euleriano-konigsberg');
    expect(def.mode).toBe('bfs');
    expect(def.powerK).toBe(2);
    expect(def.source).toBe(0);
    expect(def.target).toBe(5);

    const custom = resolveInitialState({
      preset: 'bipartido-cubo',
      mode: 'paths-k',
      powerK: 3,
    });
    expect(custom.preset).toBe('bipartido-cubo');
    expect(custom.mode).toBe('paths-k');
    expect(custom.powerK).toBe(3);
    expect(custom.source).toBe(0);
    expect(custom.target).toBe(7);
  });
});

describe('invariantes matemáticos dos 4 presets canônicos', () => {
  it('verifica o Lema do Aperto de Mãos (∑ deg(v) = 2|E|), simetria de A e diagonal de A² em todos os 4 presets', () => {
    for (const preset of GRAPH_TRAVERSAL_PRESETS) {
      const n = preset.nodes.length;
      const e = preset.edges.length;
      const adj = adjacencyMatrix(n, preset.edges);
      const degrees = computeDegrees(adj);
      const degreeSum = degrees.reduce((acc, d) => acc + d, 0);

      expect(degreeSum).toBe(2 * e);

      // Matriz de adjacência simétrica com diagonal nula (grafo simples)
      for (let i = 0; i < n; i += 1) {
        expect(adj[i][i]).toBe(0);
        for (let j = 0; j < n; j += 1) {
          expect(adj[i][j]).toBe(adj[j][i]);
        }
      }

      // Em grafo simples, (A²)_{v,v} = deg(v) e tr(A²) = 2|E|
      const a2 = matrixPower(adj, 2);
      for (let v = 0; v < n; v += 1) {
        expect(a2[v][v]).toBe(degrees[v]);
      }
      expect(matrixTrace(a2)).toBe(2 * e);

      // Partição exata das arestas em BFS e DFS
      const bfs = runBfs(n, preset.edges, preset.defaultSource);
      expect(bfs.isConnected).toBe(true);
      expect(bfs.order).toHaveLength(n);
      expect(bfs.treeEdges).toHaveLength(n - 1);
      expect(bfs.treeEdges.length + bfs.nonTreeEdges.length).toBe(e);

      const dfs = runDfs(n, preset.edges, preset.defaultSource);
      expect(dfs.isConnected).toBe(true);
      expect(dfs.order).toHaveLength(n);
      expect(dfs.treeEdges).toHaveLength(n - 1);
      expect(dfs.treeEdges.length + dfs.backEdges.length).toBe(e);
    }
  });

  it('euleriano-konigsberg: 6 vértices, 9 arestas, 0 vértices de grau ímpar (circuito)', () => {
    const preset = getGraphPresetConfig('euleriano-konigsberg');
    const adj = adjacencyMatrix(preset.nodes.length, preset.edges);
    const euler = classifyEulerian(preset.nodes.length, preset.edges);
    const bipartite = checkBipartite(preset.nodes.length, preset.edges);

    expect(preset.nodes).toHaveLength(6);
    expect(preset.edges).toHaveLength(9);
    expect(euler.oddCount).toBe(0);
    expect(euler.oddVertices).toEqual([]);
    expect(euler.kind).toBe('circuito');
    expect(euler.degreeSum).toBe(18);
    expect(countTrianglesFromA3(adj)).toBe(4);
    expect(bipartite.isBipartite).toBe(false);
    expect(findBridges(preset.nodes.length, preset.edges)).toEqual([]);
  });

  it('bipartido-cubo (Q₃): 8 vértices, 12 arestas, 3-regular, 0 triângulos e distância máxima BFS = 3', () => {
    const preset = getGraphPresetConfig('bipartido-cubo');
    const adj = adjacencyMatrix(preset.nodes.length, preset.edges);
    const euler = classifyEulerian(preset.nodes.length, preset.edges);
    const bfs = runBfs(preset.nodes.length, preset.edges, 0);
    const bipartite = checkBipartite(preset.nodes.length, preset.edges);

    expect(preset.nodes).toHaveLength(8);
    expect(preset.edges).toHaveLength(12);
    expect(euler.degrees).toEqual([3, 3, 3, 3, 3, 3, 3, 3]);
    expect(euler.oddCount).toBe(8);
    expect(euler.kind).toBe('nenhum');
    expect(countTrianglesFromA3(adj)).toBe(0);
    expect(bfs.maxDistance).toBe(3);
    expect(bfs.distances[7]).toBe(3);
    expect(bipartite.isBipartite).toBe(true);
    expect(bipartite.partitionA).toHaveLength(4);
    expect(bipartite.partitionB).toHaveLength(4);

    // Passeios em Q₃ entre vértices opostos 000 (0) e 111 (7): 0 em 2 passos, 3! = 6 em 3 passos
    const a2 = matrixPower(adj, 2);
    const a3 = matrixPower(adj, 3);
    expect(a2[0][7]).toBe(0);
    expect(a3[0][7]).toBe(6);
    expect(matrixTrace(a3)).toBe(0);
  });

  it('ciclo-impar (C₅ + Corda): 5 vértices, exatamente 2 graus ímpares (trilha), 1 triângulo e não bipartido', () => {
    const preset = getGraphPresetConfig('ciclo-impar');
    const adj = adjacencyMatrix(preset.nodes.length, preset.edges);
    const euler = classifyEulerian(preset.nodes.length, preset.edges);
    const bipartite = checkBipartite(preset.nodes.length, preset.edges);

    expect(preset.nodes).toHaveLength(5);
    expect(preset.edges).toHaveLength(6);
    expect(euler.oddCount).toBe(2);
    expect(euler.oddVertices).toEqual([1, 4]);
    expect(euler.kind).toBe('trilha');
    expect(countTrianglesFromA3(adj)).toBe(1);
    expect(bipartite.isBipartite).toBe(false);
  });

  it('ponte-critica: 6 vértices, 2 triângulos (tr(A³)/6 = 2), 2 graus ímpares e ponte única C–D', () => {
    const preset = getGraphPresetConfig('ponte-critica');
    const adj = adjacencyMatrix(preset.nodes.length, preset.edges);
    const euler = classifyEulerian(preset.nodes.length, preset.edges);
    const bridges = findBridges(preset.nodes.length, preset.edges);
    const bfs = runBfs(preset.nodes.length, preset.edges, 0);

    expect(preset.nodes).toHaveLength(6);
    expect(preset.edges).toHaveLength(7);
    expect(countTrianglesFromA3(adj)).toBe(2);
    expect(euler.oddCount).toBe(2);
    expect(euler.oddVertices).toEqual([2, 3]);
    expect(euler.kind).toBe('trilha');
    expect(bridges).toEqual([[2, 3]]);
    expect(bfs.distances[5]).toBe(3);
  });

  it('trata casos limite: A⁰ = I, grafo desconexo em classifyEulerian e análise completa de estado', () => {
    const triAdj = adjacencyMatrix(3, [
      [0, 1],
      [1, 2],
      [2, 0],
    ]);
    expect(matrixPower(triAdj, 0)).toEqual([
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ]);
    expect(matrixPower(triAdj, 1)).toEqual(triAdj);
    expect(countTrianglesFromA3(triAdj)).toBe(1);

    // Dois triângulos desconexos: todos os graus são pares (2), mas não é conexo -> 'nenhum'
    const disconnected = classifyEulerian(6, [
      [0, 1],
      [1, 2],
      [2, 0],
      [3, 4],
      [4, 5],
      [5, 3],
    ]);
    expect(disconnected.oddCount).toBe(0);
    expect(disconnected.isConnected).toBe(false);
    expect(disconnected.kind).toBe('nenhum');

    const analysis = analyzeGraphTraversalState(
      resolveInitialState({
        preset: 'ponte-critica',
        mode: 'paths-k',
        powerK: 3,
      }),
    );
    expect(analysis.triangles).toBe(2);
    expect(analysis.a3Trace).toBe(12);
    expect(analysis.regime.tone).toBe('ok');
  });
});
