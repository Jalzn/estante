/// <reference types="vite/client" />

declare module 'virtual:estante-catalog' {
  import type {
    BookSummary,
    EstanteCatalog,
    LoadedBook,
    LoadedBookPractice,
  } from '../plugins/vite-plugin-books';
  import type { CollectionItem } from './schema/blocks';

  export type BookLoader = () => Promise<{ default: LoadedBook | undefined }>;
  export type PracticeLoader = () => Promise<{
    default: LoadedBookPractice | undefined;
  }>;

  export const books: BookSummary[];
  export const collections: CollectionItem[];
  export const bookLoaders: Record<string, BookLoader>;
  export const practiceLoaders: Record<string, PracticeLoader>;
  const catalog: EstanteCatalog & {
    bookLoaders: Record<string, BookLoader>;
    practiceLoaders: Record<string, PracticeLoader>;
  };
  export default catalog;
}

declare module 'virtual:estante-book:*' {
  import type { LoadedBook } from '../plugins/vite-plugin-books';

  const book: LoadedBook | undefined;
  export default book;
}

declare module 'virtual:estante-practice:*' {
  import type { LoadedBookPractice } from '../plugins/vite-plugin-books';

  const practice: LoadedBookPractice | undefined;
  export default practice;
}
