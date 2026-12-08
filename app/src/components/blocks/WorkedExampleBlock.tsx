import { useState, type JSX } from 'react';
import {
  stripInlineMarkup,
  type WorkedExampleBlock as WorkedExampleBlockData,
  type WorkedExampleKind,
} from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import { renderKatex } from './katex';
import { SubBlockRenderer } from './SubBlockRenderer';
import type { BlockRenderContext } from './types';

export interface WorkedExampleBlockProps {
  block: WorkedExampleBlockData;
  context: BlockRenderContext;
}

const WORKED_KIND_LABELS: Record<WorkedExampleKind, string> = {
  worked_example: 'Exemplo resolvido',
  source_analysis: 'Análise de fonte',
  case_study: 'Estudo de caso',
  argument_analysis: 'Desmontagem de argumento',
  design_critique: 'Crítica e redesign',
};

function cleanStepLabel(label: string): string {
  const withoutNumericPrefix = label
    .replace(/^\s*\d+[.)]\s+/, '')
    .replace(/^\s*Passo\s+\d+\s*[—–:\-.]\s*/i, '')
    .trim();
  return withoutNumericPrefix.length > 0 ? withoutNumericPrefix : label.trim();
}

export function WorkedExampleBlock({
  block,
  context,
}: WorkedExampleBlockProps): JSX.Element {
  const [revealedSteps, setRevealedSteps] = useState<Record<number, boolean>>(
    {},
  );

  const kind: WorkedExampleKind = block.kind ?? 'worked_example';
  const eyebrow = WORKED_KIND_LABELS[kind];

  const toggleStep = (idx: number): void => {
    setRevealedSteps((prev) => ({
      ...prev,
      [idx]: !prev[idx],
    }));
  };

  return (
    <section
      id={block.id}
      className="block-worked-example"
      data-kind={kind}
      aria-label={`${eyebrow}: ${stripInlineMarkup(block.title)}`}
    >
      <header className="worked-header">
        <div className="worked-header-meta">
          <div className="worked-eyebrow">{eyebrow}</div>
          {block.verified_by && (
            <span
              className="worked-verified"
              title={`Validado computacionalmente por ${block.verified_by}`}
              aria-label={`Validado computacionalmente por ${block.verified_by}`}
            >
              ✓ Verificado
            </span>
          )}
        </div>
        <div className="worked-title">
          <InlineRenderer text={block.title} context={context} />
        </div>
      </header>

      <div className="worked-body">
        <div className="worked-setup">
          <InlineRenderer text={block.setup} context={context} />
        </div>

        <ol className="worked-steps">
          {block.steps.map((step, idx) => {
            const isFaded = step.faded === true;
            const isRevealed = Boolean(revealedSteps[idx]);
            const cleanedLabel = cleanStepLabel(step.label);
            const stepNumber = String(idx + 1).padStart(2, '0');
            const prevSubgoal = idx > 0 ? block.steps[idx - 1]?.subgoal : undefined;
            const showSubgoal = Boolean(
              step.subgoal && step.subgoal !== prevSubgoal,
            );

            return (
              <li
                key={idx}
                className={
                  showSubgoal
                    ? 'worked-step worked-step--has-subgoal'
                    : 'worked-step'
                }
              >
                {showSubgoal && step.subgoal && (
                  <div className="worked-subgoal">
                    <InlineRenderer text={step.subgoal} context={context} />
                  </div>
                )}

                <span
                  className="worked-step-num"
                  aria-label={`Passo ${idx + 1}`}
                >
                  {stepNumber}
                </span>

                <div className="worked-step-content">
                  <div className="worked-step-label">
                    <InlineRenderer text={cleanedLabel} context={context} />
                    {isFaded && (
                      <span className="worked-faded-badge">Sua vez</span>
                    )}
                  </div>

                  {isFaded ? (
                    <div className="faded-step">
                      {step.prompt && (
                        <p className="faded-step-prompt">
                          <InlineRenderer text={step.prompt} context={context} />
                        </p>
                      )}
                      <button
                        type="button"
                        className="faded-step-btn"
                        aria-expanded={isRevealed}
                        onClick={() => toggleStep(idx)}
                      >
                        {isRevealed ? 'Ocultar passo' : 'Conferir passo'}
                      </button>

                      {isRevealed && (
                        <div className="faded-step-reveal">
                          <p className="worked-step-text">
                            <InlineRenderer text={step.text} context={context} />
                          </p>
                          {step.formula && (
                            <div
                              className="worked-step-formula"
                              dangerouslySetInnerHTML={{
                                __html: renderKatex(step.formula, true),
                              }}
                            />
                          )}
                          {step.blocks && step.blocks.length > 0 && (
                            <div className="worked-step-blocks subblocks">
                              <SubBlockRenderer
                                blocks={step.blocks}
                                context={context}
                              />
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  ) : (
                    <>
                      <p className="worked-step-text">
                        <InlineRenderer text={step.text} context={context} />
                      </p>
                      {step.formula && (
                        <div
                          className="worked-step-formula"
                          dangerouslySetInnerHTML={{
                            __html: renderKatex(step.formula, true),
                          }}
                        />
                      )}
                      {step.blocks && step.blocks.length > 0 && (
                        <div className="worked-step-blocks subblocks">
                          <SubBlockRenderer
                            blocks={step.blocks}
                            context={context}
                          />
                        </div>
                      )}
                    </>
                  )}
                </div>
              </li>
            );
          })}
        </ol>

        {block.takeaway && (
          <div className="worked-takeaway">
            <strong>Lição:</strong>{' '}
            <InlineRenderer text={block.takeaway} context={context} />
          </div>
        )}
      </div>
    </section>
  );
}
