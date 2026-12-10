
import React, { createContext, useContext, useState, useEffect } from 'react';

const ThemeContext = createContext<{ dark: boolean; toggle: () => void } | null>(null);

export const ThemeProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [dark, setDark] = useState(() => window.localStorage.getItem('crowddna-theme') === 'dark');

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', dark ? 'dark' : 'light');
    window.localStorage.setItem('crowddna-theme', dark ? 'dark' : 'light');
  }, [dark]);

  return <ThemeContext.Provider value={{ dark, toggle: () => setDark(value => !value) }}>{children}</ThemeContext.Provider>;
};

export const useTheme = () => useContext(ThemeContext) ?? { dark: false, toggle: () => {} };
