import { lazy, Suspense, useEffect, type ComponentType, type ReactNode } from 'react';
import { createBrowserRouter, Navigate, RouterProvider, useLocation, useParams } from 'react-router-dom';
import Layout from './components/layout/Layout';
import Home from './pages/Home';
import StoryEntry from './pages/StoryEntry';
import { useFolkloreVersion } from './services/folkloreService';
import { fetchCurrentUser } from './services/authService';

const CHUNK_RELOAD_KEY = 'roots-chunk-reload';

function isChunkLoadError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /Failed to fetch dynamically imported module|Importing a module script failed|error loading dynamically imported module/i.test(msg);
}

function lazyWithReload<T extends ComponentType>(loader: () => Promise<{ default: T }>) {
  return lazy(async () => {
    try {
      const mod = await loader();
      try { sessionStorage.removeItem(CHUNK_RELOAD_KEY); } catch {}
      return mod;
    } catch (err) {
      if (isChunkLoadError(err)) {
        let alreadyReloaded = false;
        try {
          alreadyReloaded = sessionStorage.getItem(CHUNK_RELOAD_KEY) === window.location.href;
          if (!alreadyReloaded) sessionStorage.setItem(CHUNK_RELOAD_KEY, window.location.href);
        } catch {}
        if (!alreadyReloaded) {
          window.location.reload();
          return new Promise<never>(() => {});
        }
      }
      throw err;
    }
  });
}

const Explore = lazyWithReload(() => import('./pages/Explore'));
const Libraries = lazyWithReload(() => import('./pages/Libraries'));
const Contribute = lazyWithReload(() => import('./pages/Contribute'));
const SignIn = lazyWithReload(() => import('./pages/SignIn'));
const SignUp = lazyWithReload(() => import('./pages/SignUp'));
const NotFound = lazyWithReload(() => import('./pages/NotFound'));
const ForgotPassword = lazyWithReload(() => import('./pages/InfoPages').then((m) => ({ default: m.ForgotPassword })));
const PrivacyPage = lazyWithReload(() => import('./pages/InfoPages').then((m) => ({ default: m.PrivacyPage })));
const TermsPage = lazyWithReload(() => import('./pages/InfoPages').then((m) => ({ default: m.TermsPage })));

function lazyPage(node: ReactNode) {
  return <Suspense fallback={null}>{node}</Suspense>;
}

function InventoryRedirect() {
  const { categoryId } = useParams();
  const params = new URLSearchParams(useLocation().search);
  if (categoryId) params.set('category', categoryId);
  return <Navigate replace to={{ pathname: '/libraries', search: params.toString(), hash: '#lib-shelves' }} />;
}

function SearchRedirect() {
  const { search } = useLocation();
  return <Navigate replace to={{ pathname: '/explore', search }} />;
}

function CorroborateRedirect() {
  const params = new URLSearchParams(useLocation().search);
  const id = params.get('id');
  if (id && !params.get('story')) {
    params.set('story', id);
    params.delete('id');
  }
  const search = params.toString();
  return <Navigate replace to={{ pathname: '/explore', search: search ? `?${search}` : '' }} />;
}

const router = createBrowserRouter([
  {
    path: '/',
    element: <Layout />,
    children: [
      { index: true, element: <Home /> },
      { path: 'explore', element: lazyPage(<Explore />) },
      { path: 'search', element: <SearchRedirect /> },
      { path: 'inventory', element: <InventoryRedirect /> },
      { path: 'inventory/:categoryId', element: <InventoryRedirect /> },
      { path: 'corroborate', element: <CorroborateRedirect /> },
      { path: 'libraries', element: lazyPage(<Libraries />) },
      { path: 'contribute', element: lazyPage(<Contribute />) },
      { path: 'sign-in', element: lazyPage(<SignIn />) },
      { path: 'sign-up', element: lazyPage(<SignUp />) },
      { path: 'story/:id', element: <StoryEntry /> },
      { path: 'forgot-password', element: lazyPage(<ForgotPassword />) },
      { path: 'terms', element: lazyPage(<TermsPage />) },
      { path: 'privacy', element: lazyPage(<PrivacyPage />) },
      { path: '*', element: lazyPage(<NotFound />) },
    ],
  },
]);

/** Application root: mounts the single-page router. */
export default function App() {
  // Data loading only (no visual effect): when a backend is configured,
  // swap the folklore facade to backend records and restore any session cookie.
  useFolkloreVersion();
  useEffect(() => {
    void fetchCurrentUser().catch(() => {});
  }, []);
  return <RouterProvider router={router} />;
}
