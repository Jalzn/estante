import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type JSX,
  type ReactNode,
} from 'react';

export type ProblemSheetMode = 'study' | 'clean_sheet';
export type ProblemPrintMode = 'prompts' | 'prompts_hints' | 'full';

export interface ProblemSheetContextValue {
  isProblemSet: boolean;
  sheetMode: ProblemSheetMode;
  setSheetMode: (mode: ProblemSheetMode) => void;
  hideSourceChapters: boolean;
  setHideSourceChapters: (hide: boolean) => void;
  printMode: ProblemPrintMode;
  isPrinting: boolean;
  triggerPrint: (mode: ProblemPrintMode) => void;
}

const DEFAULT_CONTEXT: ProblemSheetContextValue = {
  isProblemSet: false,
  sheetMode: 'study',
  setSheetMode: () => {},
  hideSourceChapters: false,
  setHideSourceChapters: () => {},
  printMode: 'prompts',
  isPrinting: false,
  triggerPrint: () => {},
};

const ProblemSheetContext =
  createContext<ProblemSheetContextValue>(DEFAULT_CONTEXT);

export interface ProblemSheetProviderProps {
  docId: string;
  coversChaptersCount?: number;
  children: ReactNode;
}

export function ProblemSheetProvider({
  docId,
  coversChaptersCount = 0,
  children,
}: ProblemSheetProviderProps): JSX.Element {
  const defaultHideSources = coversChaptersCount >= 2;
  const [sheetMode, setSheetMode] = useState<ProblemSheetMode>('study');
  const [hideSourceChapters, setHideSourceChapters] =
    useState<boolean>(defaultHideSources);
  const [printMode, setPrintMode] = useState<ProblemPrintMode>('prompts');
  const [isPrinting, setIsPrinting] = useState<boolean>(false);
  const [printRequestId, setPrintRequestId] = useState<number>(0);

  useEffect(() => {
    setSheetMode('study');
    setHideSourceChapters(coversChaptersCount >= 2);
    setPrintMode('prompts');
    setIsPrinting(false);
  }, [docId, coversChaptersCount]);

  const triggerPrint = useCallback((mode: ProblemPrintMode) => {
    setPrintMode(mode);
    setIsPrinting(true);
    setPrintRequestId((prev) => prev + 1);
  }, []);

  useEffect(() => {
    if (!isPrinting || printRequestId === 0) return undefined;

    const handleAfterPrint = () => {
      setIsPrinting(false);
    };

    window.addEventListener('afterprint', handleAfterPrint);

    let innerRaf = 0;
    const outerRaf = window.requestAnimationFrame(() => {
      innerRaf = window.requestAnimationFrame(() => {
        window.print();
      });
    });

    return () => {
      window.cancelAnimationFrame(outerRaf);
      if (innerRaf !== 0) {
        window.cancelAnimationFrame(innerRaf);
      }
      window.removeEventListener('afterprint', handleAfterPrint);
    };
  }, [isPrinting, printRequestId]);

  const value = useMemo<ProblemSheetContextValue>(
    () => ({
      isProblemSet: true,
      sheetMode,
      setSheetMode,
      hideSourceChapters,
      setHideSourceChapters,
      printMode,
      isPrinting,
      triggerPrint,
    }),
    [sheetMode, hideSourceChapters, printMode, isPrinting, triggerPrint],
  );

  return (
    <ProblemSheetContext.Provider value={value}>
      {children}
    </ProblemSheetContext.Provider>
  );
}

export function useProblemSheet(): ProblemSheetContextValue {
  return useContext(ProblemSheetContext);
}
