import { lazy, Suspense } from 'react';
import { BrowserRouter, Link, Route, Routes } from 'react-router-dom';
import { BookProblemsPage } from './pages/BookProblemsPage';
import { BookTocPage } from './pages/BookTocPage';
import { CollectionPage } from './pages/CollectionPage';
import { ReaderPage } from './pages/ReaderPage';
import { ShelfPage } from './pages/ShelfPage';

const LazySandboxPage = import.meta.env.DEV
  ? lazy(() =>
      import('./pages/SandboxPage').then((mod) => ({
        default: mod.SandboxPage,
      })),
    )
  : null;

function NotFoundPage() {
  return (
    <div className="shelf-page">
      <header className="site-header">
        <Link to="/" className="brand">
          <span className="brand-dot" aria-hidden="true" />
          Estante.
        </Link>
      </header>
      <main className="shelf-main">
        <section className="shelf-empty">
          <span className="eyebrow">Erro 404</span>
          <h1 style={{ marginTop: '10px' }}>Página não encontrada</h1>
          <p>
            O endereço solicitado não corresponde a nenhum volume ou capítulo
            disponível na Estante.
          </p>
          <Link to="/" className="read-button">
            Voltar para a Estante
          </Link>
        </section>
      </main>
    </div>
  );
}

export function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<ShelfPage />} />
        <Route path="/coletaneas/:slug" element={<CollectionPage />} />
        <Route path="/livros/:slug" element={<BookTocPage />} />
        <Route path="/livros/:slug/problemas" element={<BookProblemsPage />} />
        <Route path="/livros/:slug/:docId" element={<ReaderPage />} />
        {import.meta.env.DEV && LazySandboxPage && (
          <>
            <Route
              path="/sandbox"
              element={
                <Suspense fallback={null}>
                  <LazySandboxPage />
                </Suspense>
              }
            />
            <Route
              path="/sandbox/:slug/:widgetId"
              element={
                <Suspense fallback={null}>
                  <LazySandboxPage />
                </Suspense>
              }
            />
          </>
        )}
        <Route path="*" element={<NotFoundPage />} />
      </Routes>
    </BrowserRouter>
  );
}

export default App;
