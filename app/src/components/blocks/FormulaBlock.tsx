import type { JSX } from 'react';
import type { FormulaBlock as FormulaBlockData } from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import { renderKatex } from './katex';
import type { BlockRenderContext } from './types';

export interface FormulaBlockProps {
  block: FormulaBlockData;
  context: BlockRenderContext;
}

export function FormulaBlock({
  block,
  context,
}: FormulaBlockProps): JSX.Element {
  const autoNumber = block.numbered ?? Boolean(block.id);
  const displayLabel =
    block.label ??
    (autoNumber && block.id ? context.formulaLabels?.[block.id] : undefined);

  const formulaHtml = renderKatex(block.latex, true);

  return (
    <figure
      id={block.id}
      className="block-formula"
      aria-label={displayLabel ? `Equação ${displayLabel}` : 'Equação matemática'}
    >
      <div className="formula-row">
        <div
          className="formula-display"
          dangerouslySetInnerHTML={{ __html: formulaHtml }}
        />
        {displayLabel && <span className="formula-label">{displayLabel}</span>}
      </div>

      {block.annotations && block.annotations.length > 0 && (
        <dl className="formula-annotations">
          {block.annotations.map((ann, idx) => (
            <div key={idx} className="formula-annotation-item">
              <dt
                className="formula-annotation-symbol"
                dangerouslySetInnerHTML={{
                  __html: renderKatex(ann.symbol, false),
                }}
              />
              <dd className="formula-annotation-meaning" style={{ margin: 0 }}>
                <InlineRenderer text={ann.meaning} context={context} />
              </dd>
            </div>
          ))}
        </dl>
      )}
    </figure>
  );
}
