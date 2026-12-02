/// <reference types="vite/client" />

declare module 'virtual:estante-catalog' {
  import type {
    BookSummary,
    EstanteCatalog,
    LoadedBook,
  } from '../plugins/vite-plugin-books';
  import type { CollectionItem } from './schema/blocks';

  export type BookLoader = () => Promise<{ default: LoadedBook | undefined }>;

  export const books: BookSummary[];
  export const collections: CollectionItem[];
  export const bookLoaders: Record<string, BookLoader>;
  const catalog: EstanteCatalog & {
    bookLoaders: Record<string, BookLoader>;
  };
  export default catalog;
}

declare module 'virtual:estante-book:*' {
  import type { LoadedBook } from '../plugins/vite-plugin-books';

  const book: LoadedBook | undefined;
  export default book;
}
