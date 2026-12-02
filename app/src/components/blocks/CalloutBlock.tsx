import type { JSX } from 'react';
import {
  stripInlineMarkup,
  type CalloutBlock as CalloutBlockData,
  type CalloutVariant,
} from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import { SubBlockRenderer } from './SubBlockRenderer';
import type { BlockRenderContext } from './types';

export interface CalloutBlockProps {
  block: CalloutBlockData;
  context: BlockRenderContext;
}

const VARIANT_LABELS: Record<CalloutVariant, string> = {
  intuition: 'Intuição',
  pitfall: 'Armadilha',
  note: 'Nota',
  definition: 'Definição',
  theorem: 'Teorema',
  proposition: 'Proposição',
};

export function CalloutBlock({
  block,
  context,
}: CalloutBlockProps): JSX.Element {
  const numberedLabel =
    block.id !== undefined ? context.calloutLabels?.[block.id] : undefined;
  const label = numberedLabel ?? VARIANT_LABELS[block.variant];
  const plainTitle = stripInlineMarkup(block.title);

  const isProofCollapsible =
    block.proof !== undefined
      ? (block.proof.collapsible ?? context.profile !== 'academico')
      : true;

  return (
    <aside
      id={block.id}
      className={`block-callout block-callout--${block.variant}`}
      data-variant={block.variant}
      aria-label={`${label}: ${plainTitle}`}
    >
      <div className="callout-header">
        <span className="callout-label">{label}</span>
        <div className="callout-title">
          <InlineRenderer text={block.title} context={context} />
        </div>
      </div>

      <div className="callout-body subblocks">
        <SubBlockRenderer blocks={block.blocks} context={context} />
      </div>

      {block.proof &&
        (isProofCollapsible ? (
          <details className="callout-proof">
            <summary>Ver demonstração</summary>
            <div className="callout-proof-body subblocks">
              <SubBlockRenderer blocks={block.proof.blocks} context={context} />
              <span className="proof-qed" aria-hidden="true">
                ∎
              </span>
            </div>
          </details>
        ) : (
          <div className="callout-proof">
            <p className="callout-proof-heading">Demonstração.</p>
            <div className="callout-proof-body subblocks">
              <SubBlockRenderer blocks={block.proof.blocks} context={context} />
              <span className="proof-qed" aria-hidden="true">
                ∎
              </span>
            </div>
          </div>
        ))}
    </aside>
  );
}
