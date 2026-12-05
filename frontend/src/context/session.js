import { createContext, useContext } from 'react';

export const Session = createContext(null);

export function useAuth() {
  return useContext(Session);
}
