import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { AuthProvider } from './context/AuthContext';
import { useAuth } from './context/session';
import Navbar from './components/Navbar';
import DashboardPage from './pages/DashboardPage';
import './pages.css';
import './motion.css';

const AuthPage = lazy(() => import('./pages/AuthPage'));
const AssessmentPage = lazy(() => import('./pages/AssessmentPage'));
const ResultPage = lazy(() => import('./pages/ResultPage'));
const ExplanationPage = lazy(() => import('./pages/ExplanationPage'));
const HistoryPage = lazy(() => import('./pages/HistoryPage'));
const ImagingPage = lazy(() => import('./pages/ImagingPage'));
const pages = ['dashboard', 'assessment', 'result', 'explanation', 'history', 'auth', 'imaging'];
const titles = {
  dashboard: 'Overview',
  assessment: 'Mood screening',
  result: 'Screening result',
  explanation: 'Model explanation',
  history: 'Screening history',
  auth: 'Account',
  imaging: 'Brain imaging',
};
function readPage() {
  const key = window.location.hash.slice(1);
  return pages.includes(key) ? key : 'dashboard';
}

function Workspace() {
  const { sessionError, retrySession } = useAuth();
  const [page, setPage] = useState(readPage);
  const [draft, setDraft] = useState({ answers: {}, model: 'xgboost', journal: '', step: 0 });
  const [screen, setScreen] = useState(null);
  const [authReturn, setAuthReturn] = useState('dashboard');
  const main = useRef(null);
  const previousPage = useRef(page);
  useEffect(() => {
    const changePage = () => setPage(readPage());
    window.addEventListener('hashchange', changePage);
    return () => window.removeEventListener('hashchange', changePage);
  }, []);
  useEffect(() => {
    document.title = titles[page] + ' | MindScreen';
    if (previousPage.current !== page) {
      main.current?.focus({ preventScroll: true });
      window.scrollTo({ top: 0, behavior: 'instant' });
      previousPage.current = page;
    }
  }, [page]);

  function requireLogin() {
    setAuthReturn(page);
    window.location.hash = 'auth';
  }

  function complete(result) {
    setScreen({ result, journal: draft.journal, saved: false });
    window.location.hash = 'result';
  }

  function retake() {
    setDraft({ answers: {}, model: 'xgboost', journal: '', step: 0 });
    window.location.hash = 'assessment';
  }

  return (
    <>
      <a
        href="#main-content"
        className="screen-skip"
        onClick={(e) => {
          e.preventDefault();
          main.current?.focus();
        }}
      >
        Skip to content
      </a>
      <Navbar activePage={page} />
      <main ref={main} id="main-content" tabIndex={-1}>
        {sessionError && !['auth', 'history'].includes(page) && (
          <div className="session-notice" role="alert">
            Your account connection could not be checked. Your current work is still here.
            <button type="button" onClick={retrySession}>
              Retry session
            </button>
          </div>
        )}
        <Suspense
          fallback={
            <p className="screen-page" role="status">
              Opening {titles[page].toLowerCase()}…
            </p>
          }
        >
          {page === 'dashboard' && <DashboardPage />}
          {page === 'assessment' && (
            <AssessmentPage draft={draft} setDraft={setDraft} onComplete={complete} />
          )}
          {page === 'auth' && (
            <AuthPage
              onSuccess={() => {
                window.location.hash = authReturn;
                setAuthReturn('dashboard');
              }}
            />
          )}
          {page === 'imaging' && <ImagingPage />}
          {page === 'history' && <HistoryPage onRequireLogin={requireLogin} />}
          {page === 'result' && screen && (
            <ResultPage
              screen={screen}
              onSaved={() =>
                setScreen((current) =>
                  current?.result.save_token === screen.result.save_token
                    ? { ...current, saved: true }
                    : current
                )
              }
              onRetake={retake}
              onRequireLogin={requireLogin}
            />
          )}
          {page === 'explanation' && screen && <ExplanationPage result={screen.result} />}
          {['result', 'explanation'].includes(page) && !screen && (
            <section className="screen-page">
              <h1>No current result</h1>
              <p>Take a screening or open your saved history.</p>
              <div className="screen-actions">
                <a className="screen-primary" href="#assessment">
                  Start screening
                </a>
                <a className="screen-secondary" href="#history">
                  View history
                </a>
              </div>
            </section>
          )}
        </Suspense>
      </main>
    </>
  );
}

function SessionWorkspace() {
  const { sessionVersion } = useAuth();
  return <Workspace key={sessionVersion} />;
}

export default function App() {
  return (
    <AuthProvider>
      <SessionWorkspace />
    </AuthProvider>
  );
}
