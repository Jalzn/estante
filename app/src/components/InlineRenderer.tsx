import {
  Fragment,
  useCallback,
  useState,
  type JSX,
  type MouseEvent,
  type ReactNode,
} from 'react';
import { Link } from 'react-router-dom';
import {
  parseInlineText,
  type CiteItem,
  type InlineToken,
  type ReferenceItem,
} from '../schema';
import { renderKatex } from './blocks/katex';
import type { BlockRenderContext } from './blocks/types';
import {
  CitationPopoverContent,
  CrossRefPopoverContent,
  extractCrossRefPreview,
  InlineHoverPopover,
  scrollToElementById,
  useHoverPopover,
  type CrossRefPreviewData,
} from './reader/InlineHoverPopover';

function extractSurname(rawAuthor: string): string {
  const cleaned = rawAuthor.replace(/\s+et\s+al\.?$/i, '').trim();
  if (!cleaned) {
    return rawAuthor.trim();
  }
  const parts = cleaned.split(/\s+/);
  return parts[parts.length - 1] ?? cleaned;
}

export function formatShortCitation(
  ref: ReferenceItem | undefined,
  key: string,
  locator?: string,
): string {
  if (!ref) {
    return locator ? `${key}, ${locator}` : key;
  }

  const rawAuthors = ref.authors.trim();
  const hasEtAl = /\bet\s+al\.?$/i.test(rawAuthors);
  const withoutEtAl = rawAuthors.replace(/\s*\bet\s+al\.?$/i, '').trim();
  const authorParts = withoutEtAl
    .split(/\s*,\s*|\s+&\s+|\s+and\s+|\s+e\s+/i)
    .map((s) => s.trim())
    .filter((s) => s.length > 0);

  let shortAuthor: string;
  if (authorParts.length === 0) {
    shortAuthor = rawAuthors;
  } else if (hasEtAl || authorParts.length > 2) {
    shortAuthor = `${extractSurname(authorParts[0] ?? rawAuthors)} et al.`;
  } else if (authorParts.length === 2) {
    shortAuthor = `${extractSurname(authorParts[0] ?? '')} & ${extractSurname(authorParts[1] ?? '')}`;
  } else {
    const single = authorParts[0] ?? rawAuthors;
    const words = single.split(/\s+/);
    shortAuthor = words.length <= 2 ? extractSurname(single) : single;
  }

  const base = `${shortAuthor}, ${String(ref.year)}`;
  return locator ? `${base}, ${locator}` : base;
}

export function formatCitationTooltip(
  ref: ReferenceItem | undefined,
  key: string,
): string {
  if (!ref) {
    return key;
  }
  const parts = [`${ref.authors} (${String(ref.year)}). ${ref.title}.`];
  if (ref.venue) {
    parts.push(ref.venue);
  }
  return parts.join(' ');
}

export function CiteLink({
  item,
  context,
}: {
  item: CiteItem;
  context: BlockRenderContext;
}): JSX.Element {
  const ref = context.references[item.key];
  const label = formatShortCitation(ref, item.key, item.locator);
  const fallbackTitle = formatCitationTooltip(ref, item.key);
  const {
    popoverId,
    open,
    triggerRef,
    popoverRef,
    closeNow,
    triggerHandlers,
    popoverHandlers,
  } = useHoverPopover<HTMLAnchorElement>();

  if (!ref) {
    return (
      <a className="inline-cite" href={`#ref-${item.key}`} title={fallbackTitle}>
        {label}
      </a>
    );
  }

  const handleClick = (event: MouseEvent<HTMLAnchorElement>) => {
    closeNow();
    if (scrollToElementById(`ref-${item.key}`, 'center')) {
      event.preventDefault();
    }
  };

  return (
    <>
      <a
        ref={triggerRef}
        className="inline-cite"
        href={`#ref-${item.key}`}
        aria-describedby={open ? popoverId : undefined}
        onClick={handleClick}
        {...triggerHandlers}
      >
        {label}
      </a>

      <InlineHoverPopover
        id={popoverId}
        open={open}
        anchorEl={triggerRef.current}
        popoverRef={popoverRef}
        ariaLabel="Referência bibliográfica"
        {...popoverHandlers}
      >
        <CitationPopoverContent
          citationKey={item.key}
          reference={ref}
          onClose={closeNow}
        />
      </InlineHoverPopover>
    </>
  );
}

export function InternalRefLink({
  href,
  children,
  className,
}: {
  href: string;
  children: ReactNode;
  className?: string;
}): JSX.Element {
  const [preview, setPreview] = useState<CrossRefPreviewData | null>(null);

  const handleBeforeOpen = useCallback(() => {
    if (typeof document === 'undefined') {
      return false;
    }
    const id = decodeURIComponent(href.slice(1));
    if (!id) {
      return false;
    }
    const target = document.getElementById(id);
    if (!target) {
      return false;
    }
    setPreview(extractCrossRefPreview(target));
    return true;
  }, [href]);

  const {
    popoverId,
    open,
    triggerRef,
    popoverRef,
    closeNow,
    triggerHandlers,
    popoverHandlers,
  } = useHoverPopover<HTMLAnchorElement>({
    onBeforeOpen: handleBeforeOpen,
  });

  const handleClick = (event: MouseEvent<HTMLAnchorElement>) => {
    closeNow();
    const id = decodeURIComponent(href.slice(1));
    if (id && scrollToElementById(id, 'center')) {
      event.preventDefault();
    }
  };

  return (
    <>
      <a
        ref={triggerRef}
        className={className ?? 'inline-crossref'}
        href={href}
        aria-describedby={open && preview ? popoverId : undefined}
        onClick={handleClick}
        {...triggerHandlers}
      >
        {children}
      </a>

      <InlineHoverPopover
        id={popoverId}
        open={open && preview !== null}
        anchorEl={triggerRef.current}
        popoverRef={popoverRef}
        ariaLabel="Pré-visualização de referência cruzada"
        {...popoverHandlers}
      >
        {preview && (
          <CrossRefPopoverContent
            href={href}
            preview={preview}
            onClose={closeNow}
          />
        )}
      </InlineHoverPopover>
    </>
  );
}

function renderTokens(
  tokens: readonly InlineToken[],
  context: BlockRenderContext,
  keyPrefix: string,
): ReactNode[] {
  return tokens.map((token, idx) => {
    const key = `${keyPrefix}-${idx}`;

    switch (token.type) {
      case 'text':
        return <Fragment key={key}>{token.value}</Fragment>;

      case 'code':
        return (
          <code key={key} className="inline-code">
            {token.value}
          </code>
        );

      case 'math':
        return (
          <span
            key={key}
            className="inline-math"
            dangerouslySetInnerHTML={{
              __html: renderKatex(token.latex, false),
            }}
          />
        );

      case 'bold':
        return (
          <strong key={key}>
            {renderTokens(token.children, context, key)}
          </strong>
        );

      case 'italic':
        return (
          <em key={key}>{renderTokens(token.children, context, key)}</em>
        );

      case 'link': {
        const children = renderTokens(token.label, context, key);
        if (
          token.href.startsWith('http://') ||
          token.href.startsWith('https://')
        ) {
          return (
            <a
              key={key}
              href={token.href}
              target="_blank"
              rel="noopener noreferrer"
            >
              {children}
            </a>
          );
        }
        if (token.href.startsWith('#')) {
          if (token.href === '#') {
            return (
              <a key={key} href={token.href}>
                {children}
              </a>
            );
          }
          return (
            <InternalRefLink key={key} href={token.href}>
              {children}
            </InternalRefLink>
          );
        }
        return (
          <Link key={key} to={context.resolveInternalLink(token.href)}>
            {children}
          </Link>
        );
      }

      case 'cite':
        return (
          <Fragment key={key}>
            {token.items.map((item, citeIdx) => (
              <Fragment key={`${key}-cite-${citeIdx}`}>
                {citeIdx > 0 ? ' ' : null}
                <CiteLink item={item} context={context} />
              </Fragment>
            ))}
          </Fragment>
        );
    }
  });
}

export interface InlineRendererProps {
  text: string;
  context: BlockRenderContext;
}

export function InlineRenderer({
  text,
  context,
}: InlineRendererProps): JSX.Element {
  const tokens = parseInlineText(text);
  return <>{renderTokens(tokens, context, 'in')}</>;
}
