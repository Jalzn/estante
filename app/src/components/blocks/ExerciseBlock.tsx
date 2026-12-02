import type { JSX } from 'react';
import {
  stripInlineMarkup,
  type ExerciseBlock as ExerciseBlockData,
  type ExerciseLevel,
} from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import { SubBlockRenderer } from './SubBlockRenderer';
import type { BlockRenderContext } from './types';

export interface ExerciseBlockProps {
  block: ExerciseBlockData;
  context: BlockRenderContext;
}

const EXERCISE_LEVEL_LABELS: Record<ExerciseLevel, string> = {
  warmup: 'Aquecimento',
  fading: 'Passo guiado',
  application: 'Aplicação',
  engineering: 'Engenharia',
  diagnosis: 'Diagnóstico',
  proof: 'Demonstração',
  interleaved: 'Intercalado',
  guiding: 'Pergunta orientadora',
};

export function ExerciseBlock({
  block,
  context,
}: ExerciseBlockProps): JSX.Element {
  const levelLabel = EXERCISE_LEVEL_LABELS[block.level];
  const plainTitle = stripInlineMarkup(block.title);
  const headingAria =
    block.number !== undefined
      ? `Exercício ${block.number}: ${plainTitle}`
      : `${levelLabel}: ${plainTitle}`;

  return (
    <section
      id={block.id}
      className="block-exercise"
      aria-label={headingAria}
    >
      <header className="exercise-header">
        <div className="exercise-heading-group">
          {block.number !== undefined && (
            <span className="exercise-number">Exercício {block.number}</span>
          )}
          <div className="exercise-title">
            <InlineRenderer text={block.title} context={context} />
          </div>
        </div>
        <span
          className={`exercise-level exercise-level--${block.level}`}
          data-level={block.level}
        >
          {levelLabel}
        </span>
      </header>

      <div className="exercise-prompt subblocks">
        <SubBlockRenderer blocks={block.prompt} context={context} />
      </div>

      {block.level !== 'guiding' && (block.hint || block.solution) && (
        <div className="exercise-disclosures">
          {block.hint && block.hint.length > 0 && (
            <details className="exercise-hint">
              <summary>Dica</summary>
              <div className="exercise-hint-body subblocks">
                <SubBlockRenderer blocks={block.hint} context={context} />
              </div>
            </details>
          )}

          {block.solution && (
            <details className="exercise-solution">
              <summary>Solução completa</summary>
              <div className="exercise-solution-body">
                <div className="solution-part solution-strategy">
                  <span className="solution-part-label">Estratégia</span>
                  <InlineRenderer
                    text={block.solution.strategy}
                    context={context}
                  />
                </div>

                <div className="solution-part solution-steps subblocks">
                  <span className="solution-part-label">
                    Resolução passo a passo
                  </span>
                  <SubBlockRenderer
                    blocks={block.solution.steps}
                    context={context}
                  />
                </div>

                {block.solution.sanity_check && (
                  <div className="solution-part solution-sanity">
                    <span className="solution-part-label">
                      Verificação de sanidade
                    </span>
                    <InlineRenderer
                      text={block.solution.sanity_check}
                      context={context}
                    />
                  </div>
                )}

                {block.solution.insight && (
                  <div className="solution-part solution-insight">
                    <span className="solution-part-label">Insight</span>
                    <InlineRenderer
                      text={block.solution.insight}
                      context={context}
                    />
                  </div>
                )}

                {block.solution.verified_by && (
                  <div className="solution-verified">
                    ✓ Verificado por {block.solution.verified_by}
                  </div>
                )}
              </div>
            </details>
          )}
        </div>
      )}
    </section>
  );
}
