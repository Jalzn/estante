import { useState, type JSX } from 'react';
import {
  stripInlineMarkup,
  type WorkedExampleBlock as WorkedExampleBlockData,
} from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import { renderKatex } from './katex';
import type { BlockRenderContext } from './types';

export interface WorkedExampleBlockProps {
  block: WorkedExampleBlockData;
  context: BlockRenderContext;
}

export function WorkedExampleBlock({
  block,
  context,
}: WorkedExampleBlockProps): JSX.Element {
  const [revealedSteps, setRevealedSteps] = useState<Record<number, boolean>>(
    {},
  );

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
      aria-label={`Exemplo trabalhado: ${stripInlineMarkup(block.title)}`}
    >
      <header className="worked-header">
        <div>
          <div className="worked-eyebrow">Exemplo trabalhado</div>
          <div className="worked-title">
            <InlineRenderer text={block.title} context={context} />
          </div>
        </div>
        {block.verified_by && (
          <span
            className="worked-verified"
            title={`Validado computacionalmente por ${block.verified_by}`}
          >
            ✓ {block.verified_by}
          </span>
        )}
      </header>

      <div className="worked-body">
        <div className="worked-setup">
          <InlineRenderer text={block.setup} context={context} />
        </div>

        <ol className="worked-steps">
          {block.steps.map((step, idx) => {
            const isFaded = step.faded === true;
            const isRevealed = Boolean(revealedSteps[idx]);

            return (
              <li key={idx} className="worked-step">
                <span
                  className="worked-step-num"
                  aria-label={`Passo ${idx + 1}`}
                >
                  {idx + 1}
                </span>

                <div className="worked-step-content">
                  <div className="worked-step-label">{step.label}</div>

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
