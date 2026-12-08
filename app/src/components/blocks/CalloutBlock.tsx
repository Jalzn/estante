import { useEffect, useState, type JSX } from 'react';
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

const FORMAL_VARIANTS = new Set<CalloutVariant>([
  'definition',
  'theorem',
  'proposition',
]);

export function CalloutBlock({
  block,
  context,
}: CalloutBlockProps): JSX.Element {
  const numberedLabel =
    block.id !== undefined ? context.calloutLabels?.[block.id] : undefined;
  const label = numberedLabel ?? VARIANT_LABELS[block.variant];
  const plainTitle = stripInlineMarkup(block.title);
  const isFormal = FORMAL_VARIANTS.has(block.variant);
  const Container = isFormal ? 'section' : 'aside';
  const roleClass = isFormal ? 'block-callout--formal' : 'block-callout--aside';

  const [isOpen, setIsOpen] = useState<boolean>(
    () => context.proofsDefaultOpen ?? false,
  );

  useEffect(() => {
    setIsOpen(Boolean(context.proofsDefaultOpen));
  }, [context.proofsDefaultOpen]);

  return (
    <Container
      id={block.id}
      className={`block-callout block-callout--${block.variant} ${roleClass}`}
      data-variant={block.variant}
      aria-label={`${label}: ${plainTitle}`}
    >
      <div className="callout-header">
        <span className="callout-label">{label}</span>
        <div className="callout-title">
          <InlineRenderer text={block.title} context={context} />
        </div>
        {isFormal && block.id && (
          <a
            className="callout-anchor"
            href={`#${block.id}`}
            aria-label="Link direto"
          >
            #
          </a>
        )}
      </div>

      <div className="callout-body subblocks">
        <SubBlockRenderer blocks={block.blocks} context={context} />
      </div>

      {block.proof && (
        <>
          {block.proof.idea && (
            <div className="callout-proof-idea">
              <span className="callout-proof-idea-label">Ideia da prova</span>
              <InlineRenderer text={block.proof.idea} context={context} />
            </div>
          )}
          <details
            className="callout-proof"
            open={isOpen}
            onToggle={(event) => setIsOpen(event.currentTarget.open)}
          >
            <summary>
              {block.proof.idea
                ? 'Ver demonstração completa'
                : 'Ver demonstração'}
            </summary>
            <div className="callout-proof-body subblocks">
              <SubBlockRenderer blocks={block.proof.blocks} context={context} />
              <span className="proof-qed" aria-hidden="true">
                ∎
              </span>
            </div>
          </details>
        </>
      )}
    </Container>
  );
}
