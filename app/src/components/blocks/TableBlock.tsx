import type { JSX } from 'react';
import type { TableBlock as TableBlockData } from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import type { BlockRenderContext } from './types';

export interface TableBlockProps {
  block: TableBlockData;
  context: BlockRenderContext;
}

export function TableBlock({ block, context }: TableBlockProps): JSX.Element {
  return (
    <figure id={block.id} className="block-table">
      <figcaption className="table-caption" aria-hidden="true">
        <InlineRenderer text={block.caption} context={context} />
      </figcaption>
      <div className="table-wrap" tabIndex={0}>
        <table>
          <caption className="sr-only">
            <InlineRenderer text={block.caption} context={context} />
          </caption>
          <thead>
            <tr>
              {block.columns.map((col, colIdx) => (
                <th
                  key={colIdx}
                  scope="col"
                  data-align={block.align?.[colIdx] ?? 'left'}
                >
                  <InlineRenderer text={col} context={context} />
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {block.rows.map((row, rowIdx) => (
              <tr key={rowIdx}>
                {row.map((cell, colIdx) => (
                  <td
                    key={colIdx}
                    data-align={block.align?.[colIdx] ?? 'left'}
                  >
                    {cell.length > 0 ? (
                      <InlineRenderer text={cell} context={context} />
                    ) : null}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </figure>
  );
}
