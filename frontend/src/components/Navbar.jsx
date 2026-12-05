import { Activity, ArrowUpRight, LogOut } from 'lucide-react';
import { useAuth } from '../context/session';

const links = [
  ['dashboard', 'Overview'],
  ['assessment', 'Screening'],
  ['history', 'History'],
  ['imaging', 'Imaging'],
];

export default function Navbar({ activePage }) {
  const { user, loading, logout } = useAuth();
  return (
    <header className="site-header">
      <a className="site-brand" href="#dashboard" aria-label="MindScreen home">
        <span className="brand-mark" aria-hidden="true">
          <Activity size={21} />
        </span>
        <span>MindScreen</span>
      </a>
      <nav className="site-nav" aria-label="Main navigation">
        {links.map(([page, label]) => (
          <a
            key={page}
            href={'#' + page}
            className="nav-link"
            aria-current={activePage === page ? 'page' : undefined}
          >
            {label}
          </a>
        ))}
      </nav>
      {user ? (
        <button
          type="button"
          className="session-control"
          onClick={logout}
          title={'Sign out of ' + user.email}
        >
          Sign out <LogOut size={15} aria-hidden="true" />
        </button>
      ) : (
        <a className="session-control" href="#auth" aria-current={activePage === 'auth' ? 'page' : undefined}>
          {loading ? 'Account' : 'Sign in'} <ArrowUpRight size={15} aria-hidden="true" />
        </a>
      )}
    </header>
  );
}
