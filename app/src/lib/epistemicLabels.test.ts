import { describe, expect, it } from 'vitest';
import type { EpistemicMode, ExerciseLevel } from '../schema/blocks';
import {
  ALL_EXERCISE_ARCHETYPES,
  DIFFICULTY_LABELS,
  getArchetypeLabel,
  getHintRoleLabel,
  getProblemsSectionTitle,
  getSolutionLabels,
  mapLegacyLevelToArchetype,
  resolveExerciseBadge,
  type ExerciseArchetype,
  type ExerciseDifficulty,
  type HintRole,
  type SolutionLabels,
} from './epistemicLabels';

const ALL_MODES: readonly EpistemicMode[] = [
  'formal',
  'construtivo',
  'empirico',
  'interpretativo',
  'argumentativo',
  'projetual',
];

const ALL_HINT_ROLES: readonly HintRole[] = [
  'orientation',
  'tool',
  'key_idea',
];

describe('DIFFICULTY_LABELS e ALL_EXERCISE_ARCHETYPES', () => {
  it('expõe os 5 rótulos canônicos de dificuldade', () => {
    const expected: Record<ExerciseDifficulty, string> = {
      1: 'Aquecimento',
      2: 'Padrão',
      3: 'Síntese',
      4: 'Desafio',
      5: 'Fronteira',
    };
    expect(DIFFICULTY_LABELS).toEqual(expected);
  });

  it('expõe os 6 arquétipos na ordem canônica', () => {
    expect(ALL_EXERCISE_ARCHETYPES).toEqual([
      'apply',
      'variation_chain',
      'claim_eval',
      'construct',
      'critique',
      'synthesis',
    ]);
  });
});

describe('getProblemsSectionTitle', () => {
  it('retorna o título editorial correto para todos os 6 modos e fallback undefined', () => {
    expect(getProblemsSectionTitle(undefined)).toBe('Caderno de Problemas');
    expect(getProblemsSectionTitle('formal')).toBe('Caderno de Problemas');
    expect(getProblemsSectionTitle('construtivo')).toBe('Caderno de Problemas');
    expect(getProblemsSectionTitle('empirico')).toBe('Caderno de Problemas');
    expect(getProblemsSectionTitle('interpretativo')).toBe(
      'Caderno de Questões & Fontes',
    );
    expect(getProblemsSectionTitle('argumentativo')).toBe(
      'Caderno de Argumentação',
    );
    expect(getProblemsSectionTitle('projetual')).toBe(
      'Caderno de Projeto & Crítica',
    );
  });
});

describe('getArchetypeLabel (6 modos × 6 arquétipos)', () => {
  const EXPECTED_MATRIX: Record<
    ExerciseArchetype,
    Record<EpistemicMode, string>
  > = {
    apply: {
      formal: 'Aplicação & Cálculo',
      construtivo: 'Aplicação & Implementação',
      empirico: 'Estudo de Caso & Cálculo',
      interpretativo: 'Análise de Fonte / Caso',
      argumentativo: 'Análise Conceitual',
      projetual: 'Aplicação de Princípio',
    },
    variation_chain: {
      formal: 'Cadeia de Variação',
      construtivo: 'Variação de Arquitetura',
      empirico: 'Estática Comparativa',
      interpretativo: 'Contraste de Fontes',
      argumentativo: 'Variação de Premissas',
      projetual: 'Variação de Escala',
    },
    claim_eval: {
      formal: 'Verdadeiro ou Falso',
      construtivo: 'Verdadeiro ou Falso',
      empirico: 'Avaliação de Afirmação',
      interpretativo: 'Exame de Tese',
      argumentativo: 'Avaliação de Tese',
      projetual: 'Avaliação de Princípio',
    },
    construct: {
      formal: 'Construção & Prova',
      construtivo: 'Projeto & Implementação',
      empirico: 'Modelagem',
      interpretativo: 'Reconstrução Histórica',
      argumentativo: 'Construção de Argumento',
      projetual: 'Prototipagem & Projeto',
    },
    critique: {
      formal: 'Caça à Falha',
      construtivo: 'Diagnóstico de Sistema',
      empirico: 'Crítica de Modelo / Dado',
      interpretativo: 'Crítica Documental',
      argumentativo: 'Refutação & Objeção',
      projetual: 'Crítica de Artefato',
    },
    synthesis: {
      formal: 'Síntese',
      construtivo: 'Integração de Sistemas',
      empirico: 'Síntese Empírica',
      interpretativo: 'Debate Historiográfico',
      argumentativo: 'Síntese Filosófica',
      projetual: 'Síntese Projetual',
    },
  };

  it('mapeia exatamente todas as 36 combinações de arquétipo × modo epistêmico', () => {
    for (const archetype of ALL_EXERCISE_ARCHETYPES) {
      for (const mode of ALL_MODES) {
        expect(getArchetypeLabel(archetype, mode)).toBe(
          EXPECTED_MATRIX[archetype][mode],
        );
      }
    }
  });

  it('usa "formal" como fallback quando mode é undefined', () => {
    for (const archetype of ALL_EXERCISE_ARCHETYPES) {
      expect(getArchetypeLabel(archetype, undefined)).toBe(
        getArchetypeLabel(archetype, 'formal'),
      );
    }
  });
});

describe('mapLegacyLevelToArchetype e resolveExerciseBadge', () => {
  it('mapeia todos os níveis legados corretamente', () => {
    const expected: Record<ExerciseLevel, ExerciseArchetype | undefined> = {
      warmup: 'apply',
      fading: 'apply',
      application: 'apply',
      engineering: 'construct',
      proof: 'construct',
      diagnosis: 'critique',
      interleaved: 'synthesis',
      guiding: undefined,
    };

    for (const [level, archetype] of Object.entries(expected)) {
      expect(mapLegacyLevelToArchetype(level as ExerciseLevel)).toBe(archetype);
    }
    expect(mapLegacyLevelToArchetype(undefined)).toBeUndefined();
  });

  it('converte level: proof em modo interpretativo para "Reconstrução Histórica" (nunca "Demonstração")', () => {
    const badge = resolveExerciseBadge({ level: 'proof' }, 'interpretativo');
    expect(badge).toEqual({
      key: 'construct',
      label: 'Reconstrução Histórica',
    });
    expect(badge.label).not.toBe('Demonstração');
  });

  it('adapta level: proof para cada modo epistêmico sem vazar rótulo de Matemática para Humanas', () => {
    expect(resolveExerciseBadge({ level: 'proof' }, 'formal')).toEqual({
      key: 'construct',
      label: 'Construção & Prova',
    });
    expect(resolveExerciseBadge({ level: 'proof' }, 'construtivo')).toEqual({
      key: 'construct',
      label: 'Projeto & Implementação',
    });
    expect(resolveExerciseBadge({ level: 'proof' }, 'empirico')).toEqual({
      key: 'construct',
      label: 'Modelagem',
    });
    expect(resolveExerciseBadge({ level: 'proof' }, 'argumentativo')).toEqual({
      key: 'construct',
      label: 'Construção de Argumento',
    });
    expect(resolveExerciseBadge({ level: 'proof' }, 'projetual')).toEqual({
      key: 'construct',
      label: 'Prototipagem & Projeto',
    });
  });

  it('prioriza level: guiding como "Pergunta orientadora" em todos os modos', () => {
    for (const mode of ALL_MODES) {
      expect(
        resolveExerciseBadge(
          { level: 'guiding', archetype: 'synthesis' },
          mode,
        ),
      ).toEqual({
        key: 'guiding',
        label: 'Pergunta orientadora',
      });
    }
  });

  it('prioriza archetype explícito sobre level legado e usa apply quando ambos ausentes', () => {
    expect(
      resolveExerciseBadge(
        { archetype: 'claim_eval', level: 'warmup' },
        'interpretativo',
      ),
    ).toEqual({
      key: 'claim_eval',
      label: 'Exame de Tese',
    });

    expect(resolveExerciseBadge({}, 'empirico')).toEqual({
      key: 'apply',
      label: 'Estudo de Caso & Cálculo',
    });

    expect(resolveExerciseBadge({})).toEqual({
      key: 'apply',
      label: 'Aplicação & Cálculo',
    });
  });
});

describe('getHintRoleLabel (6 modos × 3 papéis)', () => {
  const EXPECTED_HINTS: Record<EpistemicMode, Record<HintRole, string>> = {
    formal: {
      orientation: 'Direção',
      tool: 'Ferramenta',
      key_idea: 'Ideia-chave',
    },
    construtivo: {
      orientation: 'Direção',
      tool: 'Ferramenta',
      key_idea: 'Ideia-chave',
    },
    empirico: {
      orientation: 'Enquadramento',
      tool: 'Mecanismo / Dado',
      key_idea: 'Ponto decisivo',
    },
    interpretativo: {
      orientation: 'Pista de leitura',
      tool: 'Fonte / Contexto',
      key_idea: 'Chave interpretativa',
    },
    argumentativo: {
      orientation: 'Foco conceitual',
      tool: 'Distinção / Premissa',
      key_idea: 'Núcleo do argumento',
    },
    projetual: {
      orientation: 'Restrição-chave',
      tool: 'Princípio / Critério',
      key_idea: 'Pivô de projeto',
    },
  };

  it('retorna os 18 rótulos canônicos de papel de dica', () => {
    for (const mode of ALL_MODES) {
      for (const role of ALL_HINT_ROLES) {
        expect(getHintRoleLabel(role, mode)).toBe(EXPECTED_HINTS[mode][role]);
      }
    }
  });

  it('usa "formal" como fallback quando mode é undefined', () => {
    for (const role of ALL_HINT_ROLES) {
      expect(getHintRoleLabel(role, undefined)).toBe(
        getHintRoleLabel(role, 'formal'),
      );
    }
  });
});

describe('getSolutionLabels (6 modos × 8 rótulos)', () => {
  const EXPECTED_SOLUTIONS: Record<EpistemicMode, SolutionLabels> = {
    formal: {
      verdict: 'Veredito',
      strategy: 'Estratégia',
      steps: 'Resolução passo a passo',
      auditPoints: 'Pontos de auditoria',
      commonPitfall: 'Armadilha comum',
      alternativeApproach: 'Caminho alternativo',
      sanityCheck: 'Verificação de sanidade',
      insight: 'Lição-chave',
    },
    construtivo: {
      verdict: 'Veredito',
      strategy: 'Estratégia',
      steps: 'Resolução passo a passo',
      auditPoints: 'Pontos de auditoria',
      commonPitfall: 'Erro típico de engenharia',
      alternativeApproach: 'Abordagem alternativa',
      sanityCheck: 'Teste de invariante',
      insight: 'Lição-chave',
    },
    empirico: {
      verdict: 'Avaliação',
      strategy: 'Estratégia de análise',
      steps: 'Desenvolvimento',
      auditPoints: 'Critérios essenciais',
      commonPitfall: 'Equívoco frequente',
      alternativeApproach: 'Modelo / leitura alternativa',
      sanityCheck: 'Checagem de consistência',
      insight: 'Lição-chave',
    },
    interpretativo: {
      verdict: 'Avaliação da tese',
      strategy: 'Caminho analítico',
      steps: 'Análise fundamentada',
      auditPoints: 'Critérios de rigor historiográfico',
      commonPitfall: 'Leitura rasa / anacronismo',
      alternativeApproach: 'Interpretação alternativa',
      sanityCheck: 'Teste de coerência documental',
      insight: 'Síntese interpretativa',
    },
    argumentativo: {
      verdict: 'Posição / avaliação',
      strategy: 'Estrutura do argumento',
      steps: 'Reconstrução e análise',
      auditPoints: 'Critérios argumentativos',
      commonPitfall: 'Falácia ou objeção ignorada',
      alternativeApproach: 'Tradição / réplica alternativa',
      sanityCheck: 'Teste de consistência lógica',
      insight: 'Distinção-chave',
    },
    projetual: {
      verdict: 'Avaliação de projeto',
      strategy: 'Abordagem de projeto',
      steps: 'Desenvolvimento e crítica',
      auditPoints: 'Critérios de qualidade',
      commonPitfall: 'Antipadrão comum',
      alternativeApproach: 'Solução alternativa',
      sanityCheck: 'Teste de restrições',
      insight: 'Princípio-chave',
    },
  };

  it('retorna os 8 rótulos de solução para todos os 6 modos', () => {
    for (const mode of ALL_MODES) {
      expect(getSolutionLabels(mode)).toEqual(EXPECTED_SOLUTIONS[mode]);
    }
  });

  it('usa "formal" como fallback quando mode é undefined e retorna cópia isolada', () => {
    const labels = getSolutionLabels(undefined);
    expect(labels).toEqual(EXPECTED_SOLUTIONS.formal);

    labels.verdict = 'Modificado';
    expect(getSolutionLabels('formal').verdict).toBe('Veredito');
  });
});
