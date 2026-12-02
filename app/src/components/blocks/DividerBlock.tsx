import type { JSX } from 'react';
import type { DividerBlock as DividerBlockData } from '../../schema';

export interface DividerBlockProps {
  block: DividerBlockData;
}

export function DividerBlock({ block }: DividerBlockProps): JSX.Element {
  if (block.label) {
    return (
      <div className="block-divider" role="separator" aria-label={block.label}>
        <hr className="sr-only" />
        <span className="divider-label">{block.label}</span>
      </div>
    );
  }

  return (
    <div className="block-divider block-divider--plain">
      <hr className="sr-only" />
    </div>
  );
}
