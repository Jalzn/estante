import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  BOOKMARKS_STORE_VERSION,
  exportBookmarksJson,
  getBookBookmarks,
  getBookmarksStorageKey,
  importBookmarksJson,
  isProblemBookmarked,
  MAX_BOOKMARK_NOTE_CHARS,
  removeProblemBookmark,
  setProblemBookmarkNote,
  subscribeBookBookmarks,
  toggleProblemBookmark,
  type BookBookmarksStore,
} from './bookmarks';

class MemoryStorage implements Storage {
  private readonly map = new Map<string, string>();

  get length(): number {
    return this.map.size;
  }

  clear(): void {
    this.map.clear();
  }

  getItem(key: string): string | null {
    return this.map.has(key) ? (this.map.get(key) ?? null) : null;
  }

  key(index: number): string | null {
    return Array.from(this.map.keys())[index] ?? null;
  }

  removeItem(key: string): void {
    this.map.delete(key);
  }

  setItem(key: string, value: string): void {
    this.map.set(key, String(value));
  }
}

const originalLocalStorage = Object.getOwnPropertyDescriptor(
  globalThis,
  'localStorage',
);

function installMockStorage(): MemoryStorage {
  const storage = new MemoryStorage();
  Object.defineProperty(globalThis, 'localStorage', {
    value: storage,
    configurable: true,
    writable: true,
  });
  return storage;
}

function restoreStorage(): void {
  if (originalLocalStorage) {
    Object.defineProperty(globalThis, 'localStorage', originalLocalStorage);
  } else {
    delete (globalThis as { localStorage?: Storage }).localStorage;
  }
}

describe('bookmarks (Caderno de Erros / Marcar para Refazer)', () => {
  let storage: MemoryStorage;

  beforeEach(() => {
    storage = installMockStorage();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    restoreStorage();
  });

  it('retorna store vazio quando não há dados salvos ou quando o JSON armazenado está corrompido', () => {
    expect(getBookBookmarks('algebra-linear')).toEqual({
      version: BOOKMARKS_STORE_VERSION,
      slug: 'algebra-linear',
      items: {},
    });

    storage.setItem(getBookmarksStorageKey('algebra-linear'), '{corrompido');
    expect(getBookBookmarks('algebra-linear')).toEqual({
      version: BOOKMARKS_STORE_VERSION,
      slug: 'algebra-linear',
      items: {},
    });

    storage.setItem(
      getBookmarksStorageKey('algebra-linear'),
      JSON.stringify({ version: 99, slug: 'algebra-linear', items: {} }),
    );
    expect(getBookBookmarks('algebra-linear').items).toEqual({});
  });

  it('faz toggle de marcação e persiste sob estante-bookmarks:<slug>', () => {
    vi.spyOn(Date, 'now').mockReturnValue(1_700_000_001_000);

    expect(isProblemBookmarked('calculo', 'cap01-ex-01')).toBe(false);

    const added = toggleProblemBookmark('calculo', {
      itemId: 'cap01-ex-01',
      docId: 'cap01',
      note: '  Rever regra da cadeia  ',
    });
    expect(added).toBe(true);
    expect(isProblemBookmarked('calculo', 'cap01-ex-01')).toBe(true);

    const raw = storage.getItem('estante-bookmarks:calculo');
    expect(raw).not.toBeNull();
    const store = getBookBookmarks('calculo');
    expect(store).toEqual({
      version: 1,
      slug: 'calculo',
      items: {
        'cap01-ex-01': {
          itemId: 'cap01-ex-01',
          docId: 'cap01',
          savedAt: 1_700_000_001_000,
          note: 'Rever regra da cadeia',
        },
      },
    });

    const removed = toggleProblemBookmark('calculo', {
      itemId: 'cap01-ex-01',
      docId: 'cap01',
    });
    expect(removed).toBe(false);
    expect(isProblemBookmarked('calculo', 'cap01-ex-01')).toBe(false);
    expect(getBookBookmarks('calculo').items).toEqual({});
  });

  it('cria bookmark ao definir nota, faz trim e trunca em 280 caracteres', () => {
    vi.spyOn(Date, 'now').mockReturnValue(1_700_000_002_000);

    const longNote = `   ${'x'.repeat(350)}   `;
    setProblemBookmarkNote('historia', 'cap02-ex-04', 'cap02', longNote);

    const saved = getBookBookmarks('historia').items['cap02-ex-04'];
    expect(saved).toBeDefined();
    expect(saved.docId).toBe('cap02');
    expect(saved.savedAt).toBe(1_700_000_002_000);
    expect(saved.note).toBe('x'.repeat(MAX_BOOKMARK_NOTE_CHARS));
    expect(saved.note?.length).toBe(280);

    // Atualizar a nota preserva savedAt e limpa a propriedade note se vazia
    vi.spyOn(Date, 'now').mockReturnValue(1_700_000_099_000);
    setProblemBookmarkNote('historia', 'cap02-ex-04', 'cap02', '   ');

    const cleared = getBookBookmarks('historia').items['cap02-ex-04'];
    expect(cleared).toEqual({
      itemId: 'cap02-ex-04',
      docId: 'cap02',
      savedAt: 1_700_000_002_000,
    });
    expect('note' in cleared).toBe(false);
  });

  it('remove marcação existente e ignora remoção de item inexistente', () => {
    const listener = vi.fn();
    const unsub = subscribeBookBookmarks('fisica', listener);

    removeProblemBookmark('fisica', 'inexistente');
    expect(listener).not.toHaveBeenCalled();

    toggleProblemBookmark('fisica', { itemId: 'cap01-ex-02', docId: 'cap01' });
    expect(listener).toHaveBeenCalledTimes(1);

    removeProblemBookmark('fisica', 'cap01-ex-02');
    expect(isProblemBookmarked('fisica', 'cap01-ex-02')).toBe(false);
    expect(listener).toHaveBeenCalledTimes(2);

    unsub();
  });

  it('exporta e importa JSON válido com merge seguro preservando dados existentes', () => {
    vi.spyOn(Date, 'now').mockReturnValue(1_700_000_010_000);
    toggleProblemBookmark('economia', {
      itemId: 'cap01-ex-01',
      docId: 'cap01',
      note: 'Versão local antiga',
    });
    toggleProblemBookmark('economia', {
      itemId: 'cap01-ex-local',
      docId: 'cap01',
      note: 'Somente local',
    });
    vi.spyOn(Date, 'now').mockReturnValue(1_700_000_050_000);
    toggleProblemBookmark('economia', {
      itemId: 'cap02-ex-newer-local',
      docId: 'cap02',
      note: 'Mais recente localmente',
    });

    const exported = exportBookmarksJson('economia');
    const parsedExport = JSON.parse(exported) as BookBookmarksStore;
    expect(parsedExport.version).toBe(1);
    expect(parsedExport.slug).toBe('economia');
    expect(Object.keys(parsedExport.items)).toHaveLength(3);

    const incomingBackup: BookBookmarksStore = {
      version: 1,
      slug: 'economia',
      items: {
        'cap01-ex-01': {
          itemId: 'cap01-ex-01',
          docId: 'cap01',
          savedAt: 1_700_000_020_000,
          note: `  ${'a'.repeat(300)}  `,
        },
        'cap02-ex-newer-local': {
          itemId: 'cap02-ex-newer-local',
          docId: 'cap02',
          savedAt: 1_700_000_005_000,
          note: 'Backup antigo não deve sobrescrever',
        },
        'cap03-ex-novo': {
          itemId: 'cap03-ex-novo',
          docId: 'cap03',
          savedAt: 1_700_000_030_000,
          note: 'Importado do backup',
        },
      },
    };

    const result = importBookmarksJson(
      'economia',
      JSON.stringify(incomingBackup),
    );
    expect(result).toEqual({ ok: true, importedCount: 3 });

    const merged = getBookBookmarks('economia').items;
    expect(Object.keys(merged).sort()).toEqual([
      'cap01-ex-01',
      'cap01-ex-local',
      'cap02-ex-newer-local',
      'cap03-ex-novo',
    ]);
    // Preserva item somente local
    expect(merged['cap01-ex-local'].note).toBe('Somente local');
    // Atualiza quando backup é mais recente e trunca nota em 280 chars
    expect(merged['cap01-ex-01'].savedAt).toBe(1_700_000_020_000);
    expect(merged['cap01-ex-01'].note).toBe('a'.repeat(280));
    // Não sobrescreve item local mais recente
    expect(merged['cap02-ex-newer-local'].note).toBe('Mais recente localmente');
    // Adiciona item novo do backup
    expect(merged['cap03-ex-novo'].note).toBe('Importado do backup');
  });

  it('rejeita JSON malformado ou inválido sem corromper o localStorage existente', () => {
    vi.spyOn(Date, 'now').mockReturnValue(1_700_000_000_000);
    toggleProblemBookmark('filosofia', {
      itemId: 'cap01-ex-01',
      docId: 'cap01',
      note: 'Intacto',
    });
    const snapshotBefore = storage.getItem(getBookmarksStorageKey('filosofia'));

    const invalidPayloads = [
      '{json quebrado',
      '[]',
      'null',
      JSON.stringify({ version: 2, slug: 'filosofia', items: {} }),
      JSON.stringify({ version: 1, slug: '', items: {} }),
      JSON.stringify({ version: 1, slug: 'outro-livro', items: {} }),
      JSON.stringify({ version: 1, slug: 'filosofia', items: [] }),
      JSON.stringify({
        version: 1,
        slug: 'filosofia',
        items: {
          'cap01-ex-02': {
            itemId: 'id-diferente-da-chave',
            docId: 'cap01',
            savedAt: 100,
          },
        },
      }),
      JSON.stringify({
        version: 1,
        slug: 'filosofia',
        items: {
          'cap01-ex-02': {
            itemId: 'cap01-ex-02',
            docId: 'cap01',
            savedAt: -10,
          },
        },
      }),
      JSON.stringify({
        version: 1,
        slug: 'filosofia',
        items: {
          'cap01-ex-02': {
            itemId: 'cap01-ex-02',
            docId: 'cap01',
            savedAt: 100,
            note: 12345,
          },
        },
      }),
    ];

    for (const payload of invalidPayloads) {
      const res = importBookmarksJson('filosofia', payload);
      expect(res.ok).toBe(false);
      if (!res.ok) {
        expect(res.error.length).toBeGreaterThan(0);
      }
      expect(storage.getItem(getBookmarksStorageKey('filosofia'))).toBe(
        snapshotBefore,
      );
    }
  });

  it('isola completamente dados e notificações por slug', () => {
    const listenerA = vi.fn();
    const listenerB = vi.fn();
    const unsubA = subscribeBookBookmarks('livro-a', listenerA);
    const unsubB = subscribeBookBookmarks('livro-b', listenerB);

    toggleProblemBookmark('livro-a', {
      itemId: 'cap01-ex-01',
      docId: 'cap01',
      note: 'Anotação A',
    });
    toggleProblemBookmark('livro-b', {
      itemId: 'cap01-ex-01',
      docId: 'cap01',
      note: 'Anotação B',
    });

    expect(listenerA).toHaveBeenCalledTimes(1);
    expect(listenerB).toHaveBeenCalledTimes(1);

    expect(getBookBookmarks('livro-a').items['cap01-ex-01'].note).toBe(
      'Anotação A',
    );
    expect(getBookBookmarks('livro-b').items['cap01-ex-01'].note).toBe(
      'Anotação B',
    );

    // Remover em A não afeta B
    removeProblemBookmark('livro-a', 'cap01-ex-01');
    expect(isProblemBookmarked('livro-a', 'cap01-ex-01')).toBe(false);
    expect(isProblemBookmarked('livro-b', 'cap01-ex-01')).toBe(true);
    expect(listenerA).toHaveBeenCalledTimes(2);
    expect(listenerB).toHaveBeenCalledTimes(1);

    // Exportar de B e tentar importar em A deve falhar por slug divergente
    const exportB = exportBookmarksJson('livro-b');
    const crossImport = importBookmarksJson('livro-a', exportB);
    expect(crossImport.ok).toBe(false);
    expect(isProblemBookmarked('livro-a', 'cap01-ex-01')).toBe(false);

    unsubA();
    unsubB();
  });
});
