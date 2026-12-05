import { useState } from 'react';
import { ArrowRight, LoaderCircle } from 'lucide-react';
import { useAuth } from '../context/session';
import { messageFor } from '../api/client';

export default function AuthPage({ onSuccess }) {
  const { authenticate, user, loading, sessionError, retrySession } = useAuth();
  const [register, setRegister] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  async function submit(event) {
    event.preventDefault();
    const values = new FormData(event.currentTarget);
    const credentials = { email: values.get('email').trim(), password: values.get('password') };
    if (register && new TextEncoder().encode(credentials.password).length > 72) {
      setError('Your password must fit within 72 UTF-8 bytes. Shorten it and try again.');
      return;
    }
    if (register) credentials.full_name = values.get('name').trim();
    setBusy(true);
    setError('');
    try {
      await authenticate(register ? 'register' : 'login', credentials);
      onSuccess();
    } catch (err) {
      setError(messageFor(err, 'Unable to sign in. Check your details and try again.'));
    } finally {
      setBusy(false);
    }
  }
  if (loading)
    return (
      <section className="screen-page">
        <p role="status">Checking your session…</p>
      </section>
    );
  if (sessionError)
    return (
      <section className="screen-page">
        <h1>Check your connection</h1>
        <p role="alert">Your existing session could not be checked.</p>
        <button type="button" className="screen-secondary" onClick={retrySession}>
          Retry session
        </button>
      </section>
    );
  if (user)
    return (
      <section className="screen-page">
        <h1>Your account</h1>
        <p>Signed in as {user.email}.</p>
        <a className="screen-primary" href="#history">
          View history
        </a>
      </section>
    );
  return (
    <section className="screen-page auth-page">
      <div className="auth-copy">
        <h1 key={register}>{register ? 'Keep your screenings together.' : 'Welcome back.'}</h1>
        <p>Sign in to save a screening and revisit the results over time.</p>
      </div>
      <form className="auth-form" onSubmit={submit}>
        <h2 key={register}>{register ? 'Create an account' : 'Sign in'}</h2>
        {register && (
          <div className="input-block">
            <label htmlFor="name">Full name</label>
            <input id="name" name="name" autoComplete="name" required maxLength={255} />
          </div>
        )}
        <div className="input-block">
          <label htmlFor="email">Email address</label>
          <input id="email" type="email" name="email" autoComplete="email" required maxLength={255} />
        </div>
        <div className="input-block">
          <label htmlFor="password">Password</label>
          <input
            id="password"
            type="password"
            name="password"
            autoComplete={register ? 'new-password' : 'current-password'}
            minLength={register ? 6 : undefined}
            required
          />
          {register && <p className="screen-small">Use at least six characters.</p>}
        </div>
        {error && (
          <p className="screen-error" role="alert">
            {error}
          </p>
        )}
        <button type="submit" disabled={busy} aria-busy={busy} className="screen-primary">
          {busy ? 'Please wait…' : register ? 'Create account' : 'Sign in'}{' '}
          {busy ? <LoaderCircle size={16} aria-hidden="true" /> : <ArrowRight size={16} aria-hidden="true" />}
        </button>
        <p className="auth-switch">
          {register ? 'Already have an account?' : 'New to MindScreen?'}{' '}
          <button
            type="button"
            disabled={busy}
            className="screen-text"
            onClick={() => {
              setRegister(!register);
              setError('');
            }}
          >
            {register ? 'Sign in' : 'Create an account'}
          </button>
        </p>
      </form>
    </section>
  );
}
