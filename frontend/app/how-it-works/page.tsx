import type { Metadata } from "next";
import Link from "next/link";
import { ArrowLeft, CheckCircle2, Database, Scale, ShieldCheck } from "lucide-react";

export const metadata: Metadata = {
  title: "How it works — ModelMatch AI",
  description:
    "How ModelMatch AI understands requirements, identifies arbitrary model names, gathers verified specs, and computes transparent rankings.",
};

export default function HowItWorksPage() {
  const steps = [
    {
      index: "01",
      icon: Scale,
      accent: "text-[var(--accent-blue)] bg-[var(--accent-blue-soft)] border-[var(--accent-blue-border)]",
      title: "Natural-language requirement extraction",
      body: "A deterministic parser extracts structured requirements, numeric thresholds, use cases (coding, math, research, agents, writing, vision), priorities, negations, and conflicts — fully functional without external LLM API keys.",
    },
    {
      index: "02",
      icon: Database,
      accent: "text-[var(--accent-teal)] bg-[var(--accent-teal-soft)] border-[var(--accent-teal-border)]",
      title: "Automatic model identification & caching",
      body: "Entered model names are normalized and matched against the PostgreSQL catalog (exact names, aliases, fuzzy matching). Unknown identifiers query the public OpenRouter catalog and Hugging Face model cards safely — never fetching arbitrary user URLs.",
    },
    {
      index: "03",
      icon: CheckCircle2,
      accent: "text-[var(--success)] bg-[var(--success-soft)] border-[var(--success-border)]",
      title: "3-state eligibility & evidence-based ranking",
      body: "Mandatory constraints evaluate as PASS, FAIL, or UNKNOWN before scoring. Dynamic weights apply strictly to relevant criteria, and missing evidence remains unverified (hatched / N/A) rather than receiving fabricated scores.",
    },
    {
      index: "04",
      icon: ShieldCheck,
      accent: "text-[var(--accent-violet)] bg-[var(--accent-violet-soft)] border-[var(--accent-violet-border)]",
      title: "Privacy by default",
      body: "No login, no accounts, and no ads. Your requirement text is analyzed on the fly and is not permanently stored on the server. Recent comparisons live solely in your browser localStorage, and share links omit your raw free-text prompt.",
    },
  ];

  return (
    <main className="mx-auto max-w-3xl px-4 py-12 sm:px-6">
      <Link
        href="/"
        className="mb-6 inline-flex items-center gap-1.5 rounded-md border border-[var(--border)] bg-[var(--surface)] px-2.5 py-1 text-xs font-medium text-[var(--fg-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
      >
        <ArrowLeft className="h-3.5 w-3.5" />
        Back to Compare
      </Link>

      <div className="mb-8 space-y-2.5">
        <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--success-border)] bg-[var(--success-soft)] px-2.5 py-0.5 font-mono-num text-[11px] font-medium text-[var(--success)]">
          <span className="h-1.5 w-1.5 rounded-full bg-[var(--success)]" />
          Methodology &amp; Guarantees
        </span>
        <h1 className="text-3xl font-semibold tracking-tight text-[var(--fg)]">
          How ModelMatch AI works
        </h1>
        <p className="text-sm leading-relaxed text-[var(--fg-secondary)]">
          ModelMatch AI evaluates the exact AI models you enter against your specific requirements — using verified public data, strict eligibility gates, and transparent deterministic formulas.
        </p>
      </div>

      <div className="space-y-3">
        {steps.map(({ index, icon: Icon, accent, title, body }) => (
          <div
            key={title}
            className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5"
          >
            <div className="flex items-start gap-3.5">
              <span
                className={`mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border ${accent}`}
              >
                <Icon className="h-4 w-4" />
              </span>
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2">
                  <span className="font-mono-num text-[11px] text-[var(--fg-muted)]">{index}</span>
                  <h2 className="text-sm font-semibold text-[var(--fg)]">{title}</h2>
                </div>
                <p className="mt-1.5 text-sm leading-relaxed text-[var(--fg-secondary)]">{body}</p>
              </div>
            </div>
          </div>
        ))}
      </div>

      <section className="mt-8 rounded-xl border border-[var(--border)] bg-[var(--surface-well)] p-5">
        <h2 className="font-mono-num text-[11px] font-medium uppercase tracking-wider text-[var(--fg-muted)]">
          Data quality guarantees
        </h2>
        <ul className="mt-3 space-y-2 text-sm text-[var(--fg-secondary)]">
          {[
            "No artificial or randomly generated benchmark scores or response speeds.",
            "Incompatible benchmarks stay on separate rows and are never mixed numerically.",
            "Official vendor-reported benchmarks are labeled alongside evaluation notes and source links.",
            "When evidence is insufficient or every model fails mandatory constraints, ModelMatch declines to declare a winner.",
          ].map((line) => (
            <li key={line} className="flex items-start gap-2.5">
              <span className="mt-2 h-1 w-1 shrink-0 rounded-full bg-[var(--accent-blue)]" />
              <span>{line}</span>
            </li>
          ))}
        </ul>
      </section>
    </main>
  );
}
