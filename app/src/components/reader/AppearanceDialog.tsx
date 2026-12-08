import { useEffect, useRef, type MouseEvent } from 'react';
import {
  VALID_FONT_SIZES,
  resetReadingPreferences,
  useFontSize,
  useProofsDefaultOpen,
  useReadingFont,
  useReadingWidth,
  useTheme,
  type ReaderFontFamily,
  type ReaderTheme,
  type ReaderWidth,
} from '../../lib/theme';

export interface AppearanceDialogProps {
  open: boolean;
  onClose: () => void;
}

const THEME_OPTIONS: ReadonlyArray<{
  value: ReaderTheme;
  label: string;
  swatchClass: string;
}> = [
  { value: 'light', label: 'Claro', swatchClass: 'theme-swatch--light' },
  { value: 'sepia', label: 'Sépia', swatchClass: 'theme-swatch--sepia' },
  { value: 'dark', label: 'Escuro', swatchClass: 'theme-swatch--dark' },
];

const WIDTH_OPTIONS: ReadonlyArray<{
  value: ReaderWidth;
  label: string;
  barWidth: number;
}> = [
  { value: 'narrow', label: 'Estreita', barWidth: 10 },
  { value: 'default', label: 'Padrão', barWidth: 15 },
  { value: 'wide', label: 'Ampla', barWidth: 20 },
];

const FONT_FAMILY_OPTIONS: ReadonlyArray<{
  value: ReaderFontFamily;
  label: string;
  sample: string;
  fontVar: string;
}> = [
  {
    value: 'serif',
    label: 'Serifada',
    sample: 'Source Serif',
    fontVar: 'var(--font-serif)',
  },
  {
    value: 'sans',
    label: 'Sem serifa',
    sample: 'DM Sans',
    fontVar: 'var(--font-sans)',
  },
];

export function AppearanceDialog({ open, onClose }: AppearanceDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const { theme, setTheme } = useTheme();
  const { fontSize, setFontSize } = useFontSize();
  const { width, setWidth } = useReadingWidth();
  const { fontFamily, setFontFamily } = useReadingFont();
  const { proofsDefaultOpen, setProofsDefaultOpen } = useProofsDefaultOpen();

  const currentSizeIndex = Math.max(0, VALID_FONT_SIZES.indexOf(fontSize));
  const canDecrease = currentSizeIndex > 0;
  const canIncrease = currentSizeIndex < VALID_FONT_SIZES.length - 1;
  const isCustomReading =
    fontSize !== '20' ||
    width !== 'default' ||
    fontFamily !== 'serif' ||
    proofsDefaultOpen !== false;

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      if (!dialog.open) {
        dialog.showModal();
      }
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  const handleBackdropClick = (event: MouseEvent<HTMLDialogElement>) => {
    if (event.target === dialogRef.current) {
      onClose();
    }
  };

  return (
    <dialog
      ref={dialogRef}
      className="reader-dialog reader-dialog--appearance"
      data-dialog="appearance"
      aria-labelledby="appearance-dialog-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={handleBackdropClick}
    >
      <div className="dialog-header">
        <h2 id="appearance-dialog-title" className="dialog-title">
          Aparência da leitura
        </h2>
        <button
          type="button"
          className="dialog-close"
          onClick={onClose}
          aria-label="Fechar configurações de aparência"
        >
          <svg
            width="20"
            height="20"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            aria-hidden="true"
          >
            <line x1="18" y1="6" x2="6" y2="18" />
            <line x1="6" y1="6" x2="18" y2="18" />
          </svg>
        </button>
      </div>

      <div className="dialog-body">
        <div className="appearance-group">
          <span className="appearance-label" id="appearance-theme-label">
            Tema de papel
          </span>
          <div
            className="segmented-control"
            role="group"
            aria-labelledby="appearance-theme-label"
          >
            {THEME_OPTIONS.map((option) => (
              <button
                key={option.value}
                type="button"
                className="appearance-btn"
                aria-pressed={theme === option.value}
                onClick={() => setTheme(option.value)}
              >
                <span
                  className={`theme-swatch ${option.swatchClass}`}
                  aria-hidden="true"
                />
                <span>{option.label}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="appearance-group">
          <span className="appearance-label" id="appearance-size-label">
            Tamanho do texto
          </span>
          <div
            className="font-size-stepper"
            role="group"
            aria-labelledby="appearance-size-label"
          >
            <button
              type="button"
              className="font-size-step-btn"
              disabled={!canDecrease}
              aria-label="Diminuir tamanho do texto"
              onClick={() => {
                const prev = VALID_FONT_SIZES[currentSizeIndex - 1];
                if (prev) setFontSize(prev);
              }}
            >
              A−
            </button>

            <div className="font-size-readout">
              <span className="font-size-value tabular-nums">{fontSize} px</span>
              <span className="font-size-dots" aria-hidden="true">
                {VALID_FONT_SIZES.map((sz, idx) => (
                  <span
                    key={sz}
                    className={
                      idx <= currentSizeIndex
                        ? 'font-size-dot is-filled'
                        : 'font-size-dot'
                    }
                  />
                ))}
              </span>
            </div>

            <button
              type="button"
              className="font-size-step-btn"
              disabled={!canIncrease}
              aria-label="Aumentar tamanho do texto"
              onClick={() => {
                const next = VALID_FONT_SIZES[currentSizeIndex + 1];
                if (next) setFontSize(next);
              }}
            >
              A+
            </button>
          </div>
        </div>

        <div className="appearance-group">
          <span className="appearance-label" id="appearance-width-label">
            Largura da página
          </span>
          <div
            className="segmented-control"
            role="group"
            aria-labelledby="appearance-width-label"
          >
            {WIDTH_OPTIONS.map((option) => {
              const x = (24 - option.barWidth) / 2;
              return (
                <button
                  key={option.value}
                  type="button"
                  className="appearance-btn"
                  aria-pressed={width === option.value}
                  onClick={() => setWidth(option.value)}
                >
                  <svg
                    width="24"
                    height="18"
                    viewBox="0 0 24 18"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                    aria-hidden="true"
                  >
                    <line x1={x} y1="4" x2={x + option.barWidth} y2="4" />
                    <line x1={x} y1="9" x2={x + option.barWidth} y2="9" />
                    <line
                      x1={x}
                      y1="14"
                      x2={x + Math.max(6, option.barWidth - 4)}
                      y2="14"
                    />
                  </svg>
                  <span>{option.label}</span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="appearance-group">
          <span className="appearance-label" id="appearance-font-label">
            Fonte da leitura
          </span>
          <div
            className="segmented-control segmented-control--two"
            role="group"
            aria-labelledby="appearance-font-label"
          >
            {FONT_FAMILY_OPTIONS.map((option) => (
              <button
                key={option.value}
                type="button"
                className="appearance-btn"
                aria-pressed={fontFamily === option.value}
                onClick={() => setFontFamily(option.value)}
              >
                <span
                  className="appearance-font-preview"
                  style={{ fontFamily: option.fontVar }}
                  aria-hidden="true"
                >
                  Aa
                </span>
                <span>{option.label}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="appearance-group">
          <span className="appearance-label" id="appearance-proofs-label">
            Demonstrações
          </span>
          <div
            className="segmented-control segmented-control--two"
            role="group"
            aria-labelledby="appearance-proofs-label"
          >
            <button
              type="button"
              className="appearance-btn"
              aria-pressed={!proofsDefaultOpen}
              onClick={() => setProofsDefaultOpen(false)}
            >
              <span>Recolhidas</span>
            </button>
            <button
              type="button"
              className="appearance-btn"
              aria-pressed={proofsDefaultOpen}
              onClick={() => setProofsDefaultOpen(true)}
            >
              <span>Expandidas</span>
            </button>
          </div>
        </div>

        {isCustomReading && (
          <div className="appearance-footer">
            <button
              type="button"
              className="appearance-reset-btn"
              onClick={resetReadingPreferences}
            >
              Restaurar leitura padrão
            </button>
          </div>
        )}
      </div>
    </dialog>
  );
}
