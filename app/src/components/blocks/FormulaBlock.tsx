import { useEffect, useRef, useState, type JSX } from 'react';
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
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const handleCopyLatex = (): void => {
    if (typeof navigator === 'undefined' || !navigator.clipboard) return;
    void navigator.clipboard
      .writeText(block.latex)
      .then(() => {
        setCopied(true);
        if (copyTimerRef.current !== null) {
          window.clearTimeout(copyTimerRef.current);
        }
        copyTimerRef.current = window.setTimeout(() => {
          copyTimerRef.current = null;
          setCopied(false);
        }, 1800);
      })
      .catch(() => {
        // Ignora erro de permissão de clipboard
      });
  };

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
        <div className="formula-actions">
          {displayLabel &&
            (block.id ? (
              <a
                className="formula-label formula-label--link"
                href={`#${block.id}`}
                aria-label={`Link direto para a equação ${displayLabel}`}
              >
                {displayLabel}
              </a>
            ) : (
              <span className="formula-label">{displayLabel}</span>
            ))}
          <button
            type="button"
            className="formula-copy-btn"
            onClick={handleCopyLatex}
            aria-label={copied ? 'LaTeX copiado' : 'Copiar LaTeX da equação'}
            title="Copiar LaTeX"
          >
            {copied ? 'Copiado ✓' : 'LaTeX'}
          </button>
        </div>
      </div>

      {block.intuition && (
        <p className="formula-intuition">
          <InlineRenderer text={block.intuition} context={context} />
        </p>
      )}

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
