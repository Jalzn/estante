import type { JSX } from 'react';
import type { ListBlock as ListBlockData } from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import type { BlockRenderContext } from './types';

export interface ListBlockProps {
  block: ListBlockData;
  context: BlockRenderContext;
}

function titleSeparator(title: string): string {
  const trimmed = title.trim();
  if (/[.:;!?]$/.test(trimmed)) {
    return ' ';
  }
  return ': ';
}

export function ListBlock({ block, context }: ListBlockProps): JSX.Element {
  if (block.style === 'definition') {
    return (
      <dl className="block-list block-list--definition">
        {block.items.map((item, idx) => (
          <div key={idx} className="definition-item">
            <dt>
              {item.title ? (
                <InlineRenderer text={item.title} context={context} />
              ) : (
                '—'
              )}
            </dt>
            <dd>
              <InlineRenderer text={item.text} context={context} />
            </dd>
          </div>
        ))}
      </dl>
    );
  }

  const ListTag = block.style === 'numbered' ? 'ol' : 'ul';

  return (
    <ListTag className="block-list">
      {block.items.map((item, idx) => (
        <li key={idx}>
          {item.title && (
            <>
              <strong className="block-list-item-title">
                <InlineRenderer text={item.title} context={context} />
              </strong>
              {titleSeparator(item.title)}
            </>
          )}
          <InlineRenderer text={item.text} context={context} />
        </li>
      ))}
    </ListTag>
  );
}
