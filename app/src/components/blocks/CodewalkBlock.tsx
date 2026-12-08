import { useEffect, useMemo, useRef, useState, type JSX } from 'react';
import { Link } from 'react-router-dom';
import { codeToHtml } from 'shiki';
import type { CodewalkBlock as CodewalkBlockData } from '../../schema';
import { InlineRenderer, InternalRefLink } from '../InlineRenderer';
import type { BlockRenderContext } from './types';
import { useTheme, type EstanteTheme } from './useTheme';

export interface CodewalkBlockProps {
  block: CodewalkBlockData;
  context: BlockRenderContext;
}

const SHIKI_THEMES: Record<EstanteTheme, string> = {
  light: 'github-light',
  sepia: 'github-light',
  dark: 'github-dark-dimmed',
};

const SURFACE_BG_HEX: Record<EstanteTheme, string> = {
  light: '#efede6',
  sepia: '#e8dac1',
  dark: '#1f2120',
};

function parseHexColor(hex: string): [number, number, number] | null {
  const clean = hex.replace('#', '').trim();
  if (clean.length === 3) {
    return [
      parseInt(clean[0] + clean[0], 16),
      parseInt(clean[1] + clean[1], 16),
      parseInt(clean[2] + clean[2], 16),
    ];
  }
  if (clean.length === 6) {
    return [
      parseInt(clean.slice(0, 2), 16),
      parseInt(clean.slice(2, 4), 16),
      parseInt(clean.slice(4, 6), 16),
    ];
  }
  return null;
}

function relativeLuminance([r, g, b]: [number, number, number]): number {
  const linear = (c: number) => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  };
  return 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b);
}

function contrastRatio(
  fg: [number, number, number],
  bg: [number, number, number],
): number {
  const l1 = relativeLuminance(fg);
  const l2 = relativeLuminance(bg);
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
}

function enforceTokenContrast(
  hex: string,
  bg: [number, number, number],
  isDarkTheme: boolean,
  minContrast = 4.9,
): string {
  const rgb = parseHexColor(hex);
  if (!rgb) return hex;
  if (contrastRatio(rgb, bg) >= minContrast) return hex;

  const target: [number, number, number] = isDarkTheme
    ? [242, 241, 236]
    : [26, 23, 19];
  let lo = 0;
  let hi = 1;
  let best = target;

  for (let i = 0; i < 14; i += 1) {
    const mid = (lo + hi) / 2;
    const cand: [number, number, number] = [
      Math.round(rgb[0] + (target[0] - rgb[0]) * mid),
      Math.round(rgb[1] + (target[1] - rgb[1]) * mid),
      Math.round(rgb[2] + (target[2] - rgb[2]) * mid),
    ];
    if (contrastRatio(cand, bg) >= minContrast) {
      best = cand;
      hi = mid;
    } else {
      lo = mid;
    }
  }

  const toHex = (n: number) => n.toString(16).padStart(2, '0');
  return `#${toHex(best[0])}${toHex(best[1])}${toHex(best[2])}`;
}

function enforceShikiContrast(html: string, theme: EstanteTheme): string {
  const bg = parseHexColor(SURFACE_BG_HEX[theme]);
  if (!bg) return html;
  const isDark = theme === 'dark';
  const cache = new Map<string, string>();
  return html.replace(/color:(#[0-9a-fA-F]{3,6})/g, (_match, hex: string) => {
    const key = hex.toLowerCase();
    let adjusted = cache.get(key);
    if (!adjusted) {
      adjusted = enforceTokenContrast(key, bg, isDark);
      cache.set(key, adjusted);
    }
    return `color:${adjusted}`;
  });
}

function parseLineSpec(spec: string): Set<number> {
  const lines = new Set<number>();
  for (const part of spec.split(',')) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const [startStr, endStr] = trimmed.split('-');
    const start = Number(startStr);
    const end = endStr !== undefined ? Number(endStr) : start;
    if (!Number.isFinite(start) || !Number.isFinite(end)) continue;
    for (let line = start; line <= end; line += 1) {
      lines.add(line);
    }
  }
  return lines;
}

function formatLineBadge(spec: string): string {
  const isSingle = /^\d+$/.test(spec.trim());
  return isSingle ? `L${spec.trim()}` : `L${spec.trim().replace(/-/g, '–')}`;
}

export function CodewalkBlock({
  block,
  context,
}: CodewalkBlockProps): JSX.Element {
  const theme = useTheme();
  const [highlightedHtml, setHighlightedHtml] = useState<string | null>(null);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [pinnedIdx, setPinnedIdx] = useState<number | null>(null);
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef<number | null>(null);
  const preWrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const normalizedCode = useMemo(
    () => block.code.replace(/\r?\n$/, ''),
    [block.code],
  );
  const fallbackLines = useMemo(
    () => normalizedCode.split(/\r?\n/),
    [normalizedCode],
  );

  useEffect(() => {
    let cancelled = false;
    const shikiTheme = SHIKI_THEMES[theme];
    const requestedLang =
      block.language.trim().toLowerCase() === 'pseudocode'
        ? 'text'
        : block.language.trim().toLowerCase();

    async function highlight(): Promise<void> {
      try {
        const html = await codeToHtml(normalizedCode, {
          lang: requestedLang,
          theme: shikiTheme,
        });
        if (!cancelled) {
          setHighlightedHtml(enforceShikiContrast(html, theme));
        }
      } catch {
        try {
          const fallbackHtml = await codeToHtml(normalizedCode, {
            lang: 'text',
            theme: shikiTheme,
          });
          if (!cancelled) {
            setHighlightedHtml(enforceShikiContrast(fallbackHtml, theme));
          }
        } catch {
          if (!cancelled) {
            setHighlightedHtml(null);
          }
        }
      }
    }

    void highlight();

    return () => {
      cancelled = true;
    };
  }, [normalizedCode, block.language, theme]);

  const activeAnnotationIdx = hoveredIdx ?? pinnedIdx;
  const activeLines = useMemo(() => {
    if (
      activeAnnotationIdx === null ||
      !block.annotations ||
      !block.annotations[activeAnnotationIdx]
    ) {
      return new Set<number>();
    }
    return parseLineSpec(block.annotations[activeAnnotationIdx].lines);
  }, [activeAnnotationIdx, block.annotations]);

  useEffect(() => {
    const container = preWrapRef.current;
    if (!container) return;
    const lineNodes = container.querySelectorAll('.line');
    lineNodes.forEach((node, idx) => {
      const isHighlighted = activeLines.has(idx + 1);
      node.classList.toggle('is-highlighted', isHighlighted);
      if (isHighlighted) {
        node.setAttribute('data-highlighted', 'true');
      } else {
        node.removeAttribute('data-highlighted');
      }
    });
  }, [activeLines, highlightedHtml]);

  const handleCopyCode = (): void => {
    if (typeof navigator === 'undefined' || !navigator.clipboard) return;
    void navigator.clipboard
      .writeText(normalizedCode)
      .then(() => {
        setCopied(true);
        if (copyTimerRef.current !== null) {
          window.clearTimeout(copyTimerRef.current);
        }
        copyTimerRef.current = window.setTimeout(() => {
          copyTimerRef.current = null;
          setCopied(false);
        }, 1800);
      })
      .catch(() => {
        // Ignora erro de permissão de clipboard
      });
  };

  const renderEqRef = (eqRef: string): JSX.Element => {
    if (eqRef.startsWith('#')) {
      const targetId = eqRef.slice(1);
      const label = context.formulaLabels?.[targetId];
      return (
        <InternalRefLink className="eq-ref-link" href={eqRef}>
          {label ? `Eq. ${label}` : `Equação ${eqRef}`}
        </InternalRefLink>
      );
    }
    const hashIdx = eqRef.indexOf('#');
    const targetId = hashIdx !== -1 ? eqRef.slice(hashIdx + 1) : eqRef;
    const label = context.formulaLabels?.[targetId];
    return (
      <Link className="eq-ref-link" to={context.resolveInternalLink(eqRef)}>
        {label ? `Eq. ${label}` : 'Ver equação'}
      </Link>
    );
  };

  return (
    <figure id={block.id} className="block-codewalk">
      <figcaption className="codewalk-header">
        <span className="codewalk-title">
          <InlineRenderer text={block.title} context={context} />
        </span>
        <div className="codewalk-badges">
          <span className="codewalk-lang-badge">{block.language}</span>
          <span
            className={`codewalk-exec-badge codewalk-exec-badge--${String(block.executable)}`}
            data-executable={String(block.executable)}
          >
            {block.executable ? 'executável' : 'pseudocódigo'}
          </span>
          <button
            type="button"
            className="codewalk-copy-btn"
            onClick={handleCopyCode}
            aria-label={copied ? 'Código copiado' : 'Copiar código'}
          >
            {copied ? 'Copiado ✓' : 'Copiar'}
          </button>
        </div>
      </figcaption>

      <div className="codewalk-pre-wrap" ref={preWrapRef} tabIndex={0}>
        {highlightedHtml ? (
          <div dangerouslySetInnerHTML={{ __html: highlightedHtml }} />
        ) : (
          <pre>
            <code>
              {fallbackLines.map((line, idx) => (
                <span
                  key={idx}
                  className={
                    activeLines.has(idx + 1) ? 'line is-highlighted' : 'line'
                  }
                >
                  {line.length > 0 ? line : ' '}
                </span>
              ))}
            </code>
          </pre>
        )}
      </div>

      {block.annotations && block.annotations.length > 0 && (
        <div
          className="code-annotations"
          aria-label="Anotações por linha de código"
        >
          {block.annotations.map((ann, idx) => {
            const isActive = activeAnnotationIdx === idx;
            const isPinned = pinnedIdx === idx;
            return (
              <div
                key={idx}
                role="button"
                tabIndex={0}
                aria-pressed={isPinned}
                className={
                  isActive
                    ? 'code-annotation-item is-active'
                    : 'code-annotation-item'
                }
                onMouseEnter={() => setHoveredIdx(idx)}
                onMouseLeave={() => setHoveredIdx(null)}
                onFocus={() => setHoveredIdx(idx)}
                onBlur={() => setHoveredIdx(null)}
                onClick={(event) => {
                  if (
                    event.target instanceof Element &&
                    event.target.closest('a')
                  ) {
                    return;
                  }
                  setPinnedIdx((prev) => (prev === idx ? null : idx));
                }}
                onKeyDown={(event) => {
                  if (event.target !== event.currentTarget) return;
                  if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    setPinnedIdx((prev) => (prev === idx ? null : idx));
                  }
                }}
              >
                <span className="code-annotation-lines">
                  {formatLineBadge(ann.lines)}
                </span>
                <span className="code-annotation-note">
                  <InlineRenderer text={ann.note} context={context} />
                </span>
                {(ann.shape || ann.eq_ref) && (
                  <span className="code-annotation-meta">
                    {ann.shape && (
                      <span className="shape-pill" title="Dimensão / formato">
                        {ann.shape}
                      </span>
                    )}
                    {ann.eq_ref && renderEqRef(ann.eq_ref)}
                  </span>
                )}
              </div>
            );
          })}
        </div>
      )}
    </figure>
  );
}
