import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import { Header } from "@/components/header";
import "./globals.css";

const inter = Inter({ subsets: ["latin"], variable: "--font-inter", display: "swap" });
const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "ModelMatch AI — Find the best AI model for your work",
  description:
    "Describe your requirements, paste any 2 to 10 AI model names, and get an evidence-based personalized comparison without accounts or fabricated scores.",
};

// Default to the signature dark graphite theme unless user explicitly chose light
const THEME_SCRIPT = `
(function() {
  try {
    var t = localStorage.getItem('modelmatch_theme');
    if (t !== 'light') {
      document.documentElement.classList.add('dark');
    }
  } catch (e) {
    document.documentElement.classList.add('dark');
  }
})();
`;

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html
      lang="en"
      className={`${inter.variable} ${jetbrainsMono.variable}`}
      suppressHydrationWarning
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body className="canvas-grid min-h-screen bg-[var(--bg)] text-[var(--fg)] antialiased">
        <Header />
        {children}
        <footer className="no-print mt-16 border-t border-[var(--border)] bg-[var(--surface)]/80 py-5 backdrop-blur">
          <div className="mx-auto flex max-w-[1240px] flex-wrap items-center justify-between gap-3 px-4 text-xs text-[var(--fg-muted)] sm:px-6">
            <span className="flex items-center gap-2">
              <span className="inline-block h-1.5 w-1.5 rounded-full bg-[var(--success)]" />
              <span className="font-medium text-[var(--fg-secondary)]">ModelMatch AI</span>
              <span>— Evidence-based AI model comparison.</span>
            </span>
            <span className="font-mono-num text-[11px]">
              No accounts · No ads · No fabricated benchmarks
            </span>
          </div>
        </footer>
      </body>
    </html>
  );
}
