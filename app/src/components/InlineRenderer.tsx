import {
  Fragment,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type JSX,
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

interface UsePopoverControllerResult {
  open: boolean;
  setOpen: (next: boolean) => void;
  close: () => void;
  shiftX: number;
  anchorRef: React.RefObject<HTMLSpanElement | null>;
  popoverRef: React.RefObject<HTMLSpanElement | null>;
}

function usePopoverController(): UsePopoverControllerResult {
  const [open, setOpen] = useState<boolean>(false);
  const [shiftX, setShiftX] = useState<number>(0);
  const anchorRef = useRef<HTMLSpanElement | null>(null);
  const popoverRef = useRef<HTMLSpanElement | null>(null);

  const close = useCallback(() => setOpen(false), []);

  useEffect(() => {
    if (!open || typeof document === 'undefined') {
      return;
    }

    const handleMouseDown = (event: MouseEvent) => {
      if (
        anchorRef.current &&
        event.target instanceof Node &&
        !anchorRef.current.contains(event.target)
      ) {
        setOpen(false);
      }
    };

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setOpen(false);
      }
    };

    document.addEventListener('mousedown', handleMouseDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handleMouseDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [open]);

  useLayoutEffect(() => {
    if (!open) {
      setShiftX(0);
      return;
    }

    const el = popoverRef.current;
    if (!el || typeof window === 'undefined') {
      return;
    }

    el.style.transform = '';
    const rect = el.getBoundingClientRect();
    const pad = 12;
    let delta = 0;

    if (rect.left < pad) {
      delta = pad - rect.left;
    } else if (rect.right > window.innerWidth - pad) {
      delta = window.innerWidth - pad - rect.right;
    }

    setShiftX(Math.round(delta));
  }, [open]);

  return { open, setOpen, close, shiftX, anchorRef, popoverRef };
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
  const title = formatCitationTooltip(ref, item.key);
  const { open, setOpen, close, shiftX, anchorRef, popoverRef } =
    usePopoverController();

  if (!ref) {
    return (
      <a className="inline-cite" href={`#ref-${item.key}`} title={title}>
        {label}
      </a>
    );
  }

  const venueParts = [ref.venue, ref.edition].filter(
    (v): v is string => Boolean(v && v.trim().length > 0),
  );

  return (
    <span ref={anchorRef} className="inline-popover-anchor">
      <button
        type="button"
        className="inline-cite"
        title={title}
        aria-expanded={open}
        aria-haspopup="dialog"
        onClick={() => setOpen(!open)}
      >
        {label}
      </button>

      {open && (
        <span
          ref={popoverRef}
          role="dialog"
          aria-label="Referência bibliográfica"
          className="inline-popover"
          style={
            shiftX !== 0 ? { transform: `translateX(${shiftX}px)` } : undefined
          }
        >
          <span className="inline-popover__header">
            <span className="inline-popover__kicker">Referência</span>
            <button
              type="button"
              className="inline-popover__close"
              onClick={close}
              aria-label="Fechar"
            >
              ×
            </button>
          </span>

          <span className="inline-popover__title">{ref.title}</span>
          <span className="inline-popover__authors">
            {ref.authors} ({String(ref.year)})
          </span>

          {venueParts.length > 0 && (
            <span className="inline-popover__venue">
              {venueParts.join(' · ')}
            </span>
          )}

          {ref.note && <span className="inline-popover__note">{ref.note}</span>}

          <span className="inline-popover__actions">
            {ref.url && (
              <a
                href={ref.url}
                target="_blank"
                rel="noopener noreferrer"
              >
                Abrir fonte ↗
              </a>
            )}
            <a href={`#ref-${item.key}`} onClick={close}>
              Ir para referências ↓
            </a>
          </span>
        </span>
      )}
    </span>
  );
}

interface RefPreviewData {
  title: string | null;
  katexHtml: string | null;
  excerpt: string | null;
}

function normalizeWhitespace(raw: string | null | undefined): string {
  return (raw ?? '').replace(/\s+/g, ' ').trim();
}

function truncateText(text: string, maxLen: number): string {
  if (text.length <= maxLen) {
    return text;
  }
  const clipped = text.slice(0, maxLen).replace(/\s+\S*$/, '').trim();
  return `${clipped || text.slice(0, maxLen)}…`;
}

function extractElementPreview(target: HTMLElement): RefPreviewData {
  const isHeading = /^H[1-6]$/.test(target.tagName);

  let title: string | null = null;
  if (isHeading) {
    title = normalizeWhitespace(target.textContent) || null;
  } else {
    const titleEl = target.querySelector<HTMLElement>(
      '.callout-title, .formula-label, .diagram-title, .figure-title, .chart-title, .timeline-title, .gallery-title, .example-title, .exercise-title, .checkpoint-title, .codewalk-title, h1, h2, h3, h4',
    );
    title = normalizeWhitespace(titleEl?.textContent) || null;
  }

  let katexHtml: string | null = null;
  if (target.classList.contains('block-formula')) {
    const katexEl = target.querySelector('.katex-display');
    if (katexEl) {
      katexHtml = katexEl.outerHTML;
    }
  }

  let rawExcerpt = '';
  if (isHeading) {
    const next = target.nextElementSibling;
    if (next) {
      rawExcerpt = normalizeWhitespace(next.textContent);
    }
  } else if (!katexHtml) {
    const bodyEl = target.querySelector<HTMLElement>(
      '.callout-body, .figure-caption__text, .diagram-caption, .chart-caption__text, .timeline-summary, p',
    );
    rawExcerpt = normalizeWhitespace(bodyEl?.textContent ?? target.textContent);
  } else {
    const noteEl = target.querySelector<HTMLElement>(
      '.formula-caption, .formula-note, p',
    );
    rawExcerpt = normalizeWhitespace(noteEl?.textContent);
  }

  if (title && rawExcerpt.startsWith(title)) {
    rawExcerpt = rawExcerpt.slice(title.length).replace(/^[:.\-—\s]+/, '');
  }

  const excerpt = rawExcerpt ? truncateText(rawExcerpt, 220) : null;

  return { title, katexHtml, excerpt };
}

function InternalRefLink({
  href,
  children,
}: {
  href: string;
  children: ReactNode;
}): JSX.Element {
  const { open, setOpen, close, shiftX, anchorRef, popoverRef } =
    usePopoverController();
  const [preview, setPreview] = useState<RefPreviewData | null>(null);
  const targetRef = useRef<HTMLElement | null>(null);

  const handleClick = () => {
    if (open) {
      close();
      return;
    }

    const id = href.slice(1);
    const target =
      typeof document !== 'undefined' ? document.getElementById(id) : null;

    if (!target) {
      if (typeof window !== 'undefined') {
        window.location.hash = href;
      }
      return;
    }

    targetRef.current = target;
    setPreview(extractElementPreview(target));
    setOpen(true);
  };

  const handleJump = (event: React.MouseEvent<HTMLAnchorElement>) => {
    event.preventDefault();
    close();
    const target = targetRef.current;
    if (typeof window !== 'undefined') {
      window.history.replaceState(null, '', href);
    }
    target?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  };

  return (
    <span ref={anchorRef} className="inline-popover-anchor">
      <button
        type="button"
        className="inline-ref-trigger"
        aria-expanded={open}
        aria-haspopup="dialog"
        onClick={handleClick}
      >
        {children}
      </button>

      {open && preview && (
        <span
          ref={popoverRef}
          role="dialog"
          aria-label="Prévia de referência interna"
          className="inline-popover inline-popover--ref"
          style={
            shiftX !== 0 ? { transform: `translateX(${shiftX}px)` } : undefined
          }
        >
          <span className="inline-popover__header">
            <span className="inline-popover__kicker">Referência interna</span>
            <button
              type="button"
              className="inline-popover__close"
              onClick={close}
              aria-label="Fechar"
            >
              ×
            </button>
          </span>

          {preview.title && (
            <span className="inline-popover__title">{preview.title}</span>
          )}

          {preview.katexHtml && (
            <span
              className="inline-popover__formula"
              dangerouslySetInnerHTML={{ __html: preview.katexHtml }}
            />
          )}

          {preview.excerpt && (
            <span className="inline-popover__note">{preview.excerpt}</span>
          )}

          <span className="inline-popover__actions">
            <a href={href} onClick={handleJump}>
              Ir até o trecho →
            </a>
          </span>
        </span>
      )}
    </span>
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
