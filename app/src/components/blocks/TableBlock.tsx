import type { JSX } from 'react';
import type { TableBlock as TableBlockData } from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import type { BlockRenderContext } from './types';

export interface TableBlockProps {
  block: TableBlockData;
  context: BlockRenderContext;
}

export function TableBlock({ block, context }: TableBlockProps): JSX.Element {
  const isComparison = block.variant === 'comparison';
  const useRowHeaders = block.row_headers ?? isComparison;

  return (
    <figure
      id={block.id}
      className={
        isComparison ? 'block-table block-table--comparison' : 'block-table'
      }
      data-variant={block.variant ?? 'data'}
    >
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
                {row.map((cell, colIdx) => {
                  const align = block.align?.[colIdx] ?? 'left';
                  const content =
                    cell.length > 0 ? (
                      <InlineRenderer text={cell} context={context} />
                    ) : null;

                  if (useRowHeaders && colIdx === 0) {
                    return (
                      <th
                        key={colIdx}
                        scope="row"
                        className="table-row-header"
                        data-align={align}
                      >
                        {content}
                      </th>
                    );
                  }

                  return (
                    <td key={colIdx} data-align={align}>
                      {content}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {block.source && (
        <p className="table-source">
          <InlineRenderer text={block.source} context={context} />
        </p>
      )}
    </figure>
  );
}
