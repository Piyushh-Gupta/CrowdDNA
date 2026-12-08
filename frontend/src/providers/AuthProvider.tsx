import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from 'react';
import { apiClient } from '../api/client';
import { setCsrf } from '../api/interceptors';

export interface Account {
  username: string;
  role: 'admin' | 'operator' | 'viewer';
  expires_at: number;
  csrf: string;
}

interface AuthContextType {
  account: Account | null;
  loading: boolean;
  login: (username: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthContextType | null>(null);
const fallback: AuthContextType = {
  account: null, loading: false,
  login: async () => { throw new Error('Authentication is unavailable.'); },
  logout: async () => { throw new Error('Authentication is unavailable.'); },
};

export function AuthProvider({ children }: { children: ReactNode }) {
  const [account, setAccount] = useState<Account | null>(null);
  const [loading, setLoading] = useState(true);
  const hadSession = useRef(false);

  const clearSession = useCallback(() => {
    if (hadSession.current) window.history.replaceState(null, '', '/');
    hadSession.current = false;
    setCsrf(null);
    setAccount(null);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    try {
      window.localStorage.removeItem('crowd_dna_token');
      window.localStorage.removeItem('crowddna_recent_jobs');
    } catch {
      // Sign-in continues when browser storage is disabled.
    }
    window.addEventListener('crowddna:session-expired', clearSession);
    apiClient.get<Account>('/api/auth/session', controller.signal)
      .then((value) => { if (!controller.signal.aborted) {
        hadSession.current = true;
        setCsrf(value.csrf);
        setAccount(value);
      } })
      .catch(() => { if (!controller.signal.aborted) clearSession(); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => {
      controller.abort();
      window.removeEventListener('crowddna:session-expired', clearSession);
    };
  }, [clearSession]);

  useEffect(() => {
    if (!account) return;
    const timer = window.setTimeout(clearSession, Math.max(0, account.expires_at * 1000 - Date.now()));
    return () => window.clearTimeout(timer);
  }, [account, clearSession]);

  const login = async (username: string, password: string) => {
    const value = await apiClient.post<Account>('/api/auth/login', { username, password });
    hadSession.current = true;
    setCsrf(value.csrf);
    setAccount(value);
  };

  const logout = async () => {
    await apiClient.post<void>('/api/auth/logout');
    clearSession();
  };

  return <AuthContext.Provider value={{ account, loading, login, logout }}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  return useContext(AuthContext) ?? fallback;
}
