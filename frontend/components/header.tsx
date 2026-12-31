"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Moon, Scale, Sun } from "lucide-react";
import { useEffect, useState } from "react";
import { cn } from "@/lib/utils";

export function Header() {
  const pathname = usePathname();
  const [dark, setDark] = useState(true);
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
    setDark(document.documentElement.classList.contains("dark"));
  }, []);

  const toggleTheme = () => {
    const next = !dark;
    setDark(next);
    document.documentElement.classList.toggle("dark", next);
    try {
      window.localStorage.setItem("modelmatch_theme", next ? "dark" : "light");
    } catch {
      // ignore
    }
  };

  return (
    <header className="sticky top-0 z-40 border-b border-[var(--border)] bg-[var(--bg)]/90 backdrop-blur-md">
      <div className="mx-auto flex h-13 max-w-[1240px] items-center justify-between px-4 sm:px-6">
        <Link
          href="/"
          className="flex items-center gap-2.5 text-sm font-semibold tracking-tight text-[var(--fg)]"
        >
          <span className="flex h-6 w-6 items-center justify-center rounded-md bg-[var(--primary)] text-[var(--primary-fg)]">
            <Scale className="h-3.5 w-3.5" />
          </span>
          <span>ModelMatch AI</span>
          <span className="hidden rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0.5 font-mono-num text-[10px] font-normal text-[var(--fg-muted)] sm:inline-block">
            evidence engine
          </span>
        </Link>

        <nav className="flex items-center gap-2" aria-label="Primary navigation">
          {/* Segmented control matching reference Steps | Messages | Raw switcher */}
          <div className="flex items-center rounded-lg border border-[var(--border)] bg-[var(--surface)] p-0.5">
            <Link
              href="/"
              className={cn(
                "rounded-md px-3 py-1 text-xs font-medium transition-colors",
                pathname === "/"
                  ? "bg-[var(--surface-muted)] text-[var(--fg)] shadow-[inset_0_0_0_1px_var(--border-strong)]"
                  : "text-[var(--fg-muted)] hover:text-[var(--fg)]"
              )}
            >
              Compare
            </Link>
            <Link
              href="/how-it-works"
              className={cn(
                "rounded-md px-3 py-1 text-xs font-medium transition-colors",
                pathname === "/how-it-works"
                  ? "bg-[var(--surface-muted)] text-[var(--fg)] shadow-[inset_0_0_0_1px_var(--border-strong)]"
                  : "text-[var(--fg-muted)] hover:text-[var(--fg)]"
              )}
            >
              How it works
            </Link>
          </div>
          <button
            type="button"
            onClick={toggleTheme}
            aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--border)] bg-[var(--surface)] text-[var(--fg-muted)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
          >
            {mounted && dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
          </button>
        </nav>
      </div>
    </header>
  );
}
