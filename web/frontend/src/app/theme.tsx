import { useLayoutEffect, useState } from "react";

const themeKey = "pfas.theme";
const themes = ["light", "system", "dark"] as const;
type Theme = (typeof themes)[number];

function isTheme(value: string | null): value is Theme {
  return themes.some((theme) => theme === value);
}

function savedTheme(): Theme {
  try {
    const value = localStorage.getItem(themeKey);
    if (isTheme(value)) return value;
  } catch {
    // Browser storage can be disabled.
  }
  return "light";
}

export function ThemeControl(): JSX.Element {
  const [theme, setTheme] = useState(savedTheme);
  useLayoutEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(themeKey, theme);
    } catch {
      // The active document still uses the chosen theme.
    }
  }, [theme]);

  return (
    <label className="theme-control">
      Theme
      <select
        value={theme}
        onChange={(event) => {
          const value = event.target.value;
          if (isTheme(value)) setTheme(value);
        }}
      >
        <option value="light">Light</option>
        <option value="system">System</option>
        <option value="dark">Dark</option>
      </select>
    </label>
  );
}
