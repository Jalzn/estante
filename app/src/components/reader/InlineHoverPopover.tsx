import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type FocusEvent,
  type JSX,
  type MouseEvent,
  type ReactNode,
  type RefObject,
} from 'react';
import { createPortal } from 'react-dom';
import type { ReferenceItem } from '../../schema';

const OPEN_DELAY_MS = 160;
const CLOSE_GRACE_MS = 140;
const VIEWPORT_MARGIN = 16;
const POPOVER_GAP = 10;

export function prefersReducedMotion(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

export function scrollToElementById(
  id: string,
  block: ScrollLogicalPosition = 'start',
): boolean {
  if (typeof document === 'undefined') {
    return false;
  }
  const target = document.getElementById(id);
  if (!target) {
    return false;
  }
  if (typeof window !== 'undefined') {
    const nextHash = `#${id}`;
    if (window.location.hash !== nextHash) {
      window.history.replaceState(null, '', nextHash);
    }
  }
  target.scrollIntoView({
    behavior: prefersReducedMotion() ? 'auto' : 'smooth',
    block,
  });
  return true;
}

export interface UseHoverPopoverOptions {
  openDelayMs?: number;
  closeDelayMs?: number;
  onBeforeOpen?: () => boolean;
}

export interface UseHoverPopoverResult<T extends HTMLElement = HTMLElement> {
  popoverId: string;
  open: boolean;
  triggerRef: RefObject<T | null>;
  popoverRef: RefObject<HTMLDivElement | null>;
  closeNow: () => void;
  triggerHandlers: {
    onMouseEnter: () => void;
    onMouseLeave: () => void;
    onFocus: () => void;
    onBlur: (event: FocusEvent<T>) => void;
  };
  popoverHandlers: {
    onMouseEnter: () => void;
    onMouseLeave: () => void;
    onFocus: () => void;
    onBlur: (event: FocusEvent<HTMLDivElement>) => void;
  };
}

export function useHoverPopover<T extends HTMLElement = HTMLElement>(
  options: UseHoverPopoverOptions = {},
): UseHoverPopoverResult<T> {
  const {
    openDelayMs = OPEN_DELAY_MS,
    closeDelayMs = CLOSE_GRACE_MS,
    onBeforeOpen,
  } = options;

  const popoverId = useId();
  const [open, setOpen] = useState(false);
  const triggerRef = useRef<T | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const openTimerRef = useRef<number | null>(null);
  const closeTimerRef = useRef<number | null>(null);
  const onBeforeOpenRef = useRef(onBeforeOpen);
  onBeforeOpenRef.current = onBeforeOpen;

  const clearTimers = useCallback(() => {
    if (openTimerRef.current !== null) {
      window.clearTimeout(openTimerRef.current);
      openTimerRef.current = null;
    }
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const closeNow = useCallback(() => {
    clearTimers();
    setOpen(false);
  }, [clearTimers]);

  const scheduleOpen = useCallback(() => {
    if (typeof window === 'undefined') return;
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
    if (open) return;
    if (openTimerRef.current !== null) return;

    openTimerRef.current = window.setTimeout(() => {
      openTimerRef.current = null;
      if (onBeforeOpenRef.current && !onBeforeOpenRef.current()) {
        return;
      }
      setOpen(true);
    }, openDelayMs);
  }, [open, openDelayMs]);

  const scheduleClose = useCallback(() => {
    if (typeof window === 'undefined') return;
    if (openTimerRef.current !== null) {
      window.clearTimeout(openTimerRef.current);
      openTimerRef.current = null;
    }
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
    }
    closeTimerRef.current = window.setTimeout(() => {
      closeTimerRef.current = null;
      setOpen(false);
    }, closeDelayMs);
  }, [closeDelayMs]);

  const cancelClose = useCallback(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      clearTimers();
    };
  }, [clearTimers]);

  useEffect(() => {
    if (!open || typeof window === 'undefined') return;

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        const focusWasInsidePopover =
          popoverRef.current !== null &&
          document.activeElement instanceof Node &&
          popoverRef.current.contains(document.activeElement);
        closeNow();
        if (focusWasInsidePopover) {
          triggerRef.current?.focus();
        }
      }
    };

    const handleScroll = (event: Event) => {
      // Ignore internal scroll inside the popover itself (e.g. wide formula)
      if (
        popoverRef.current &&
        event.target instanceof Node &&
        popoverRef.current.contains(event.target)
      ) {
        return;
      }
      closeNow();
    };

    window.addEventListener('keydown', handleKeyDown);
    window.addEventListener('scroll', handleScroll, {
      passive: true,
      capture: true,
    });

    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('scroll', handleScroll, { capture: true });
    };
  }, [open, closeNow]);

  const handleTriggerBlur = useCallback(
    (event: FocusEvent<T>) => {
      const next = event.relatedTarget;
      if (
        next instanceof Node &&
        (popoverRef.current?.contains(next) || triggerRef.current?.contains(next))
      ) {
        cancelClose();
        return;
      }
      scheduleClose();
    },
    [cancelClose, scheduleClose],
  );

  const handlePopoverBlur = useCallback(
    (event: FocusEvent<HTMLDivElement>) => {
      const next = event.relatedTarget;
      if (
        next instanceof Node &&
        (popoverRef.current?.contains(next) || triggerRef.current?.contains(next))
      ) {
        cancelClose();
        return;
      }
      scheduleClose();
    },
    [cancelClose, scheduleClose],
  );

  return {
    popoverId,
    open,
    triggerRef,
    popoverRef,
    closeNow,
    triggerHandlers: {
      onMouseEnter: scheduleOpen,
      onMouseLeave: scheduleClose,
      onFocus: scheduleOpen,
      onBlur: handleTriggerBlur,
    },
    popoverHandlers: {
      onMouseEnter: cancelClose,
      onMouseLeave: scheduleClose,
      onFocus: cancelClose,
      onBlur: handlePopoverBlur,
    },
  };
}

export interface InlineHoverPopoverProps {
  id: string;
  open: boolean;
  anchorEl: HTMLElement | null;
  popoverRef: RefObject<HTMLDivElement | null>;
  ariaLabel: string;
  onMouseEnter: () => void;
  onMouseLeave: () => void;
  onFocus: () => void;
  onBlur: (event: FocusEvent<HTMLDivElement>) => void;
  children: ReactNode;
}

interface PopoverCoords {
  top: number;
  left: number;
  placement: 'top' | 'bottom';
  ready: boolean;
}

export function InlineHoverPopover({
  id,
  open,
  anchorEl,
  popoverRef,
  ariaLabel,
  onMouseEnter,
  onMouseLeave,
  onFocus,
  onBlur,
  children,
}: InlineHoverPopoverProps): JSX.Element | null {
  const [coords, setCoords] = useState<PopoverCoords>({
    top: -9999,
    left: -9999,
    placement: 'bottom',
    ready: false,
  });

  const reposition = useCallback(() => {
    if (!anchorEl || !popoverRef.current || typeof window === 'undefined') {
      return;
    }

    const triggerRect = anchorEl.getBoundingClientRect();
    const popRect = popoverRef.current.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    const spaceBelow = vh - triggerRect.bottom - VIEWPORT_MARGIN;
    const spaceAbove = triggerRect.top - VIEWPORT_MARGIN;

    let placement: 'top' | 'bottom';
    let rawTop: number;

    if (spaceBelow >= popRect.height + POPOVER_GAP) {
      placement = 'bottom';
      rawTop = triggerRect.bottom + POPOVER_GAP;
    } else if (spaceAbove >= popRect.height + POPOVER_GAP) {
      placement = 'top';
      rawTop = triggerRect.top - POPOVER_GAP - popRect.height;
    } else if (spaceAbove > spaceBelow) {
      placement = 'top';
      rawTop = triggerRect.top - POPOVER_GAP - popRect.height;
    } else {
      placement = 'bottom';
      rawTop = triggerRect.bottom + POPOVER_GAP;
    }

    const maxTop = Math.max(VIEWPORT_MARGIN, vh - popRect.height - VIEWPORT_MARGIN);
    const top = Math.round(Math.max(VIEWPORT_MARGIN, Math.min(maxTop, rawTop)));

    const idealLeft =
      triggerRect.left + triggerRect.width / 2 - popRect.width / 2;
    const maxLeft = Math.max(VIEWPORT_MARGIN, vw - popRect.width - VIEWPORT_MARGIN);
    const left = Math.round(
      Math.max(VIEWPORT_MARGIN, Math.min(maxLeft, idealLeft)),
    );

    setCoords({ top, left, placement, ready: true });
  }, [anchorEl, popoverRef]);

  useLayoutEffect(() => {
    if (!open) {
      setCoords((prev) => (prev.ready ? { ...prev, ready: false } : prev));
      return;
    }
    reposition();
  }, [open, reposition, children]);

  useEffect(() => {
    if (!open || typeof window === 'undefined') return;
    window.addEventListener('resize', reposition, { passive: true });
    return () => {
      window.removeEventListener('resize', reposition);
    };
  }, [open, reposition]);

  if (!open || typeof document === 'undefined') {
    return null;
  }

  return createPortal(
    <div
      id={id}
      ref={popoverRef}
      role="tooltip"
      aria-live="polite"
      aria-label={ariaLabel}
      className={`inline-hover-popover inline-hover-popover--${coords.placement}${coords.ready ? ' is-ready' : ''}`}
      style={{
        top: `${coords.top}px`,
        left: `${coords.left}px`,
      }}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
      onFocus={onFocus}
      onBlur={onBlur}
    >
      {children}
    </div>,
    document.body,
  );
}

/* ============================================================================
   Citation Popover Content
   ============================================================================ */

export interface CitationPopoverContentProps {
  citationKey: string;
  reference: ReferenceItem;
  onClose: () => void;
}

export function CitationPopoverContent({
  citationKey,
  reference,
  onClose,
}: CitationPopoverContentProps): JSX.Element {
  const venueParts = [reference.venue, reference.edition].filter(
    (part): part is string => Boolean(part && part.trim().length > 0),
  );

  const handleJumpToRef = (event: MouseEvent<HTMLAnchorElement>) => {
    const targetId = `ref-${citationKey}`;
    if (scrollToElementById(targetId, 'center')) {
      event.preventDefault();
    }
    onClose();
  };

  return (
    <div className="inline-hover-popover__body">
      <div className="inline-hover-popover__meta">
        <span className="inline-hover-popover__authors">{reference.authors}</span>
        <span className="inline-hover-popover__year">({String(reference.year)})</span>
      </div>

      <em className="inline-hover-popover__cite-title">{reference.title}</em>

      {venueParts.length > 0 && (
        <div className="inline-hover-popover__venue">
          {venueParts.join(' · ')}
        </div>
      )}

      {reference.note && (
        <p className="inline-hover-popover__note">{reference.note}</p>
      )}

      <div className="inline-hover-popover__footer">
        <a
          href={`#ref-${citationKey}`}
          className="inline-hover-popover__action"
          onClick={handleJumpToRef}
        >
          Ver fonte →
        </a>

        {reference.url && (
          <a
            href={reference.url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-hover-popover__action"
          >
            Abrir link externo ↗
          </a>
        )}
      </div>
    </div>
  );
}

/* ============================================================================
   Cross-Reference DOM Extraction & Popover Content
   ============================================================================ */

export type CrossRefPreviewKind = 'formula' | 'callout' | 'generic';

export interface CrossRefPreviewData {
  kind: CrossRefPreviewKind;
  kicker: string | null;
  title: string | null;
  katexHtml: string | null;
  excerpt: string | null;
  excerptBeforeFormula?: boolean;
}

function normalizeWhitespace(raw: string | null | undefined): string {
  return (raw ?? '').replace(/\s+/g, ' ').trim();
}

function truncateAtWord(text: string, maxLen: number): string {
  if (text.length <= maxLen) {
    return text;
  }
  const sliced = text.slice(0, maxLen).replace(/\s+\S*$/, '').trim();
  return `${sliced || text.slice(0, maxLen)}…`;
}

const BLOCK_TEXT_SEPARATORS =
  'p, div, li, dt, dd, figure, figcaption, blockquote, tr, td, th, h1, h2, h3, h4, h5, h6, .katex-display, .formula-display, .formula-intuition, .formula-caption, .formula-note, .formula-annotations, .formula-annotation-item';

function extractCleanText(element: Element | null | undefined): string {
  if (!element) return '';
  const clone = element.cloneNode(true) as Element;
  clone
    .querySelectorAll(
      '.katex-mathml, .heading-anchor, .callout-anchor, .formula-actions, .formula-copy-btn, .formula-label, .sr-only, button, script, style',
    )
    .forEach((node) => node.remove());

  const doc = clone.ownerDocument;
  if (doc) {
    clone.querySelectorAll('br').forEach((br) => {
      br.replaceWith(doc.createTextNode(' '));
    });
    clone.querySelectorAll(BLOCK_TEXT_SEPARATORS).forEach((el) => {
      el.prepend(doc.createTextNode(' '));
      el.append(doc.createTextNode(' '));
    });
  }

  return normalizeWhitespace(clone.textContent);
}

function sanitizeKatexClone(source: Element): string | null {
  const clone = source.cloneNode(true) as HTMLElement;
  clone
    .querySelectorAll('script, iframe, object, embed, link, style')
    .forEach((node) => node.remove());

  const stripUnsafeAttrs = (el: Element) => {
    el.removeAttribute('id');
    for (const attr of Array.from(el.attributes)) {
      const name = attr.name.toLowerCase();
      if (name.startsWith('on') || attr.value.trim().toLowerCase().startsWith('javascript:')) {
        el.removeAttribute(attr.name);
      }
    }
  };

  stripUnsafeAttrs(clone);
  clone.querySelectorAll('*').forEach(stripUnsafeAttrs);

  return clone.outerHTML || null;
}

function resolveGenericKicker(target: HTMLElement): string {
  if (/^H[1-6]$/.test(target.tagName)) return 'Seção';
  if (target.classList.contains('block-worked-example')) {
    const eyebrow = extractCleanText(target.querySelector('.worked-eyebrow'));
    return eyebrow || 'Exemplo resolvido';
  }
  if (target.classList.contains('block-quote')) {
    return target.classList.contains('block-quote--primary-source')
      ? 'Fonte primária'
      : 'Citação';
  }
  if (target.classList.contains('block-table')) return 'Tabela';
  if (target.classList.contains('block-figure')) return 'Figura';
  if (target.classList.contains('block-diagram')) return 'Diagrama';
  if (target.classList.contains('block-chart')) return 'Gráfico';
  if (target.classList.contains('block-gallery')) return 'Galeria';
  if (target.classList.contains('block-timeline')) return 'Linha do tempo';
  if (target.classList.contains('block-codewalk')) return 'Código comentado';
  if (target.classList.contains('block-exercise')) return 'Exercício';
  if (target.classList.contains('block-checkpoint')) return 'Verificação';
  if (target.classList.contains('reference-item')) return 'Referência';
  return 'Referência interna';
}

export function extractCrossRefPreview(target: HTMLElement): CrossRefPreviewData {
  // 1. Formula block (.block-formula)
  if (target.classList.contains('block-formula')) {
    const labelEl = target.querySelector('.formula-label');
    const rawLabel = normalizeWhitespace(labelEl?.textContent);
    const ariaLabel = normalizeWhitespace(target.getAttribute('aria-label'));
    const kicker = rawLabel
      ? `Equação ${rawLabel}`
      : ariaLabel || 'Equação';

    const katexEl =
      target.querySelector('.katex-display') ?? target.querySelector('.katex');
    const katexHtml = katexEl ? sanitizeKatexClone(katexEl) : null;

    const noteEl = target.querySelector(
      '.formula-intuition, .formula-caption, .formula-note',
    );
    let noteText = extractCleanText(noteEl);
    if (!noteText) {
      const annotationItems = Array.from(
        target.querySelectorAll('.formula-annotations .formula-annotation-item'),
      ).slice(0, 3);
      if (annotationItems.length > 0) {
        const parts = annotationItems
          .map((item) => {
            const sym = extractCleanText(
              item.querySelector('.formula-annotation-symbol'),
            );
            const meaning = extractCleanText(
              item.querySelector('.formula-annotation-meaning'),
            );
            if (sym && meaning) return `${sym}: ${meaning}`;
            return meaning || sym;
          })
          .filter(Boolean);
        noteText = parts.join(' · ');
      }
    }
    const excerpt = noteText ? truncateAtWord(noteText, 180) : null;

    return {
      kind: 'formula',
      kicker,
      title: null,
      katexHtml,
      excerpt,
    };
  }

  // 2. Callout block (.block-callout — Definição, Teorema, Proposição, etc.)
  if (target.classList.contains('block-callout')) {
    const label = extractCleanText(target.querySelector('.callout-label')) || null;
    const title = extractCleanText(target.querySelector('.callout-title')) || null;
    const bodyEl = target.querySelector('.callout-body');
    const bodyChildren = bodyEl ? Array.from(bodyEl.children) : [];
    const directParagraph =
      bodyChildren.find((el) => el.tagName === 'P') ?? null;
    const directFormula =
      bodyChildren.find((el) => el.classList.contains('block-formula')) ?? null;
    const katexEl = directFormula
      ? (directFormula.querySelector('.katex-display') ??
        directFormula.querySelector('.katex'))
      : null;
    const katexHtml = katexEl ? sanitizeKatexClone(katexEl) : null;

    let rawBody = '';
    if (directParagraph) {
      rawBody = extractCleanText(directParagraph);
    } else if (directFormula) {
      const noteEl = directFormula.querySelector(
        '.formula-intuition, .formula-caption, .formula-note',
      );
      rawBody = extractCleanText(noteEl);
    } else {
      rawBody = extractCleanText(bodyEl);
    }
    const excerpt = rawBody ? truncateAtWord(rawBody, 280) : null;

    return {
      kind: 'callout',
      kicker: label,
      title,
      katexHtml,
      excerpt,
      excerptBeforeFormula: Boolean(directParagraph && katexHtml),
    };
  }

  // 3. Heading, worked example, table, figure, or any other block
  const isHeading = /^H[1-6]$/.test(target.tagName);
  const kicker = resolveGenericKicker(target);

  let title: string | null = null;
  if (isHeading) {
    title = extractCleanText(target) || null;
  } else {
    const titleEl = target.querySelector(
      '.worked-title, .worked-example-title, .example-title, .table-title, caption, .figure-title, .diagram-title, .chart-title, .timeline-title, .gallery-title, .exercise-title, .checkpoint-title, .codewalk-title, .ref-title, h1, h2, h3, h4',
    );
    title = extractCleanText(titleEl) || null;
  }

  let rawExcerpt = '';
  if (isHeading) {
    let sibling = target.nextElementSibling;
    while (sibling && !rawExcerpt) {
      if (sibling.matches('h2, h3, h4, .block-heading')) break;
      const text = extractCleanText(sibling);
      if (text) {
        rawExcerpt = text;
        break;
      }
      sibling = sibling.nextElementSibling;
    }
  } else if (target.classList.contains('block-table')) {
    const captionEl = target.querySelector('.table-caption, figcaption');
    rawExcerpt = extractCleanText(captionEl);
    if (!rawExcerpt) {
      const headers = Array.from(target.querySelectorAll('thead th'))
        .map((th) => extractCleanText(th))
        .filter(Boolean);
      if (headers.length > 0) {
        rawExcerpt = `Colunas: ${headers.join(' · ')}`;
      }
    }
  } else {
    const bodyEl = target.querySelector(
      '.worked-setup, .worked-example-setup, .figure-caption__text, .diagram-caption, .chart-caption__text, .timeline-summary, .checkpoint-prompt, .exercise-prompt, blockquote, p',
    );
    rawExcerpt = extractCleanText(bodyEl ?? target);
  }

  if (title && rawExcerpt.startsWith(title)) {
    rawExcerpt = rawExcerpt.slice(title.length).replace(/^[:.\-—\s]+/, '');
  }

  const excerpt = rawExcerpt ? truncateAtWord(rawExcerpt, 220) : null;

  return {
    kind: 'generic',
    kicker,
    title,
    katexHtml: null,
    excerpt,
  };
}

export interface CrossRefPopoverContentProps {
  href: string;
  preview: CrossRefPreviewData;
  onClose: () => void;
}

export function CrossRefPopoverContent({
  href,
  preview,
  onClose,
}: CrossRefPopoverContentProps): JSX.Element {
  const handleJump = (event: MouseEvent<HTMLAnchorElement>) => {
    const targetId = href.startsWith('#') ? href.slice(1) : href;
    if (targetId && scrollToElementById(targetId, 'center')) {
      event.preventDefault();
    }
    onClose();
  };

  return (
    <div className="inline-hover-popover__body">
      {preview.kicker && (
        <span className="inline-hover-popover__kicker">{preview.kicker}</span>
      )}

      {preview.title && (
        <span className="inline-hover-popover__title">{preview.title}</span>
      )}

      {preview.excerptBeforeFormula && preview.excerpt && (
        <p className="inline-hover-popover__excerpt">{preview.excerpt}</p>
      )}

      {preview.katexHtml && (
        <div
          className="inline-hover-popover__formula"
          dangerouslySetInnerHTML={{ __html: preview.katexHtml }}
        />
      )}

      {!preview.excerptBeforeFormula && preview.excerpt && (
        <p className="inline-hover-popover__excerpt">{preview.excerpt}</p>
      )}

      <div className="inline-hover-popover__footer">
        <a
          href={href}
          className="inline-hover-popover__action"
          onClick={handleJump}
        >
          Ir para o trecho ↵
        </a>
      </div>
    </div>
  );
}
