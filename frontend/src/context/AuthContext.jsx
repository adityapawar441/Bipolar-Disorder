import { useCallback, useEffect, useState } from 'react';
import api from '../api/client';
import { Session } from './session';

const storageKey = 'mindscreen_token';

export function AuthProvider({ children }) {
  const [token, setToken] = useState(() => localStorage.getItem(storageKey));
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(() => Boolean(localStorage.getItem(storageKey)));
  const [sessionError, setSessionError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [sessionVersion, setSessionVersion] = useState(0);

  const endSession = useCallback(() => {
    setToken(null);
    setUser(null);
    setLoading(false);
    setSessionError(false);
    setSessionVersion((version) => version + 1);
  }, []);

  useEffect(() => {
    function storageChanged(event) {
      if ((event.key === storageKey || event.key === null) && localStorage.getItem(storageKey) !== token)
        endSession();
    }
    window.addEventListener('storage', storageChanged);
    return () => window.removeEventListener('storage', storageChanged);
  }, [token, endSession]);

  useEffect(() => {
    if (!token || user) return;
    const controller = new AbortController();
    api
      .get('/auth/me', { headers: { Authorization: 'Bearer ' + token }, signal: controller.signal })
      .then(({ data }) => {
        if (!controller.signal.aborted && localStorage.getItem(storageKey) === token) {
          setUser(data);
          setLoading(false);
        }
      })
      .catch((error) => {
        if (controller.signal.aborted) return;
        if (error.response?.status === 401) {
          if (localStorage.getItem(storageKey) === token) localStorage.removeItem(storageKey);
          endSession();
        } else setSessionError(true);
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [token, user, endSession, attempt]);

  async function authenticate(mode, credentials) {
    const { data } = await api.post('/auth/' + mode, credentials);
    localStorage.setItem(storageKey, data.access_token);
    setToken(data.access_token);
    setUser(data.user);
    setLoading(false);
  }

  const request = useCallback(
    async (config) => {
      // Bind writes to the account displayed in this tab, including before a storage event arrives.
      if (!user || !token || localStorage.getItem(storageKey) !== token) {
        endSession();
        throw new Error('Session changed');
      }
      try {
        return await api.request({
          ...config,
          headers: { ...config.headers, Authorization: 'Bearer ' + token },
        });
      } catch (error) {
        if (error.response?.status === 401 && localStorage.getItem(storageKey) === token) {
          localStorage.removeItem(storageKey);
          endSession();
        }
        throw error;
      }
    },
    [user, token, endSession]
  );

  function logout() {
    if (localStorage.getItem(storageKey) === token) localStorage.removeItem(storageKey);
    endSession();
    window.location.hash = 'dashboard';
  }

  function retrySession() {
    setSessionError(false);
    setLoading(true);
    setAttempt((value) => value + 1);
  }
  return (
    <Session.Provider
      value={{ user, loading, sessionError, sessionVersion, authenticate, request, logout, retrySession }}
    >
      {children}
    </Session.Provider>
  );
}
