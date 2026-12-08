import type { EpistemicMode, ExerciseLevel } from '../schema/blocks';

export type ExerciseArchetype =
  | 'apply'
  | 'variation_chain'
  | 'claim_eval'
  | 'construct'
  | 'critique'
  | 'synthesis';

export type HintRole = 'orientation' | 'tool' | 'key_idea';
export type ExerciseDifficulty = 1 | 2 | 3 | 4 | 5;

export interface ExerciseBadge {
  key: ExerciseArchetype | 'guiding';
  label: string;
}

export interface SolutionLabels {
  verdict: string;
  strategy: string;
  steps: string;
  auditPoints: string;
  commonPitfall: string;
  alternativeApproach: string;
  sanityCheck: string;
  insight: string;
}

export const ALL_EXERCISE_ARCHETYPES: readonly ExerciseArchetype[] = [
  'apply',
  'variation_chain',
  'claim_eval',
  'construct',
  'critique',
  'synthesis',
] as const;

export const DIFFICULTY_LABELS: Record<ExerciseDifficulty, string> = {
  1: 'Aquecimento',
  2: 'Padrão',
  3: 'Síntese',
  4: 'Desafio',
  5: 'Fronteira',
};

const PROBLEMS_SECTION_TITLES: Record<EpistemicMode, string> = {
  formal: 'Caderno de Problemas',
  construtivo: 'Caderno de Problemas',
  empirico: 'Caderno de Problemas',
  interpretativo: 'Caderno de Questões & Fontes',
  argumentativo: 'Caderno de Argumentação',
  projetual: 'Caderno de Projeto & Crítica',
};

const ARCHETYPE_LABELS: Record<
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

const HINT_ROLE_LABELS: Record<EpistemicMode, Record<HintRole, string>> = {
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

const SOLUTION_LABELS: Record<EpistemicMode, SolutionLabels> = {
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

function resolveMode(mode?: EpistemicMode): EpistemicMode {
  return mode ?? 'formal';
}

export function getProblemsSectionTitle(mode?: EpistemicMode): string {
  return PROBLEMS_SECTION_TITLES[resolveMode(mode)];
}

export function getArchetypeLabel(
  archetype: ExerciseArchetype,
  mode?: EpistemicMode,
): string {
  return ARCHETYPE_LABELS[archetype][resolveMode(mode)];
}

export function mapLegacyLevelToArchetype(
  level?: ExerciseLevel,
): ExerciseArchetype | undefined {
  switch (level) {
    case 'warmup':
    case 'fading':
    case 'application':
      return 'apply';
    case 'engineering':
    case 'proof':
      return 'construct';
    case 'diagnosis':
      return 'critique';
    case 'interleaved':
      return 'synthesis';
    case 'guiding':
    case undefined:
      return undefined;
  }
}

export function resolveExerciseBadge(
  input: { archetype?: ExerciseArchetype; level?: ExerciseLevel },
  mode?: EpistemicMode,
): ExerciseBadge {
  if (input.level === 'guiding') {
    return { key: 'guiding', label: 'Pergunta orientadora' };
  }
  const effective =
    input.archetype ?? mapLegacyLevelToArchetype(input.level) ?? 'apply';
  return {
    key: effective,
    label: getArchetypeLabel(effective, mode),
  };
}

export function getHintRoleLabel(
  role: HintRole,
  mode?: EpistemicMode,
): string {
  return HINT_ROLE_LABELS[resolveMode(mode)][role];
}

export function getSolutionLabels(mode?: EpistemicMode): SolutionLabels {
  return { ...SOLUTION_LABELS[resolveMode(mode)] };
}
