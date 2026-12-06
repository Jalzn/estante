import { useEffect, useMemo, useState, type JSX, type MouseEvent } from 'react';
import { renderInlineSimple, type DocHeading } from '../../lib/books';
import { prefersReducedMotion } from './InlineHoverPopover';

export interface MarginMiniTocProps {
  headings: readonly DocHeading[];
  docId?: string;
}

const ACTIVE_TOP_OFFSET_PX = 136;

export function MarginMiniToc({
  headings,
  docId,
}: MarginMiniTocProps): JSX.Element | null {
  const h2Headings = useMemo(
    () => headings.filter((heading) => heading.level === 2),
    [headings],
  );

  const [activeId, setActiveId] = useState<string | null>(
    () => h2Headings[0]?.id ?? null,
  );

  useEffect(() => {
    setActiveId(h2Headings[0]?.id ?? null);
  }, [docId, h2Headings]);

  useEffect(() => {
    if (
      h2Headings.length < 2 ||
      typeof document === 'undefined' ||
      typeof window === 'undefined'
    ) {
      return;
    }

    let observer: IntersectionObserver | null = null;
    let rafId = 0;
    const intersectingIds = new Set<string>();

    const computeActiveId = (): string | null => {
      for (const heading of h2Headings) {
        if (intersectingIds.has(heading.id)) {
          return heading.id;
        }
      }

      let current: string | null = h2Headings[0]?.id ?? null;
      for (const heading of h2Headings) {
        const el = document.getElementById(heading.id);
        if (!el) continue;
        if (el.getBoundingClientRect().top <= ACTIVE_TOP_OFFSET_PX) {
          current = heading.id;
        } else {
          break;
        }
      }
      return current;
    };

    const setupObserver = () => {
      const elements = h2Headings
        .map((heading) => document.getElementById(heading.id))
        .filter((el): el is HTMLElement => el !== null);

      if (elements.length === 0) {
        return false;
      }

      if (typeof IntersectionObserver !== 'undefined') {
        observer = new IntersectionObserver(
          (entries) => {
            for (const entry of entries) {
              if (entry.isIntersecting) {
                intersectingIds.add(entry.target.id);
              } else {
                intersectingIds.delete(entry.target.id);
              }
            }
            const next = computeActiveId();
            if (next) {
              setActiveId(next);
            }
          },
          {
            rootMargin: '-84px 0px -65% 0px',
            threshold: 0,
          },
        );

        for (const el of elements) {
          observer.observe(el);
        }
      }

      const initial = computeActiveId();
      if (initial) {
        setActiveId(initial);
      }

      return true;
    };

    if (!setupObserver()) {
      rafId = window.requestAnimationFrame(() => {
        rafId = 0;
        setupObserver();
      });
    }

    return () => {
      if (rafId !== 0) {
        window.cancelAnimationFrame(rafId);
      }
      observer?.disconnect();
    };
  }, [docId, h2Headings]);

  if (h2Headings.length < 2) {
    return null;
  }

  const handleHeadingClick = (
    event: MouseEvent<HTMLAnchorElement>,
    headingId: string,
  ) => {
    const target =
      typeof document !== 'undefined'
        ? document.getElementById(headingId)
        : null;
    if (!target) {
      return;
    }
    event.preventDefault();
    setActiveId(headingId);
    if (typeof window !== 'undefined') {
      const nextHash = `#${headingId}`;
      if (window.location.hash !== nextHash) {
        window.history.replaceState(null, '', nextHash);
      }
    }
    target.scrollIntoView({
      behavior: prefersReducedMotion() ? 'auto' : 'smooth',
      block: 'start',
    });
  };

  return (
    <aside className="margin-mini-toc" aria-label="Neste capítulo">
      <p className="margin-mini-toc__label" aria-hidden="true">
        Neste capítulo
      </p>
      <nav aria-label="Seções deste capítulo">
        <ul className="margin-mini-toc__list">
          {h2Headings.map((heading) => {
            const isActive = heading.id === activeId;
            return (
              <li key={heading.id} className="margin-mini-toc__item">
                <a
                  href={`#${heading.id}`}
                  className={`margin-mini-toc__link${isActive ? ' is-active' : ''}`}
                  aria-current={isActive ? 'location' : undefined}
                  onClick={(event) => handleHeadingClick(event, heading.id)}
                >
                  {renderInlineSimple(heading.rawText)}
                </a>
              </li>
            );
          })}
        </ul>
      </nav>
    </aside>
  );
}
