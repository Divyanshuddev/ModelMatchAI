"use client";

import {
  AlertCircle,
  Check,
  CheckCircle2,
  ClipboardPaste,
  Clock,
  Loader2,
  Plus,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { ResultsView } from "@/components/results-view";
import {
  cn,
  loadRecentComparisons,
  normModelKey,
  saveRecentComparison,
  splitPastedModels,
} from "@/lib/utils";
import { analyzeRequirementsApi, compareModelsApi, identifyModelsApi } from "@/services/api";
import type { CompareResponse, ExtractedRequirement, RecentComparison } from "@/types/api";

const EXAMPLES: { label: string; text: string }[] = [
  {
    label: "Coding",
    text: "I am a Python developer building AI applications with FastAPI and Next.js. I need a model that understands large repositories, debugs complex errors, uses tools, and keeps API costs low.",
  },
  {
    label: "Research",
    text: "I need a model for academic and scientific research with strong logical reasoning, long context for PDFs, and high factual accuracy.",
  },
  {
    label: "Mathematics",
    text: "I need the strongest model for mathematics, calculus proofs, step-by-step logical reasoning, and high accuracy.",
  },
  {
    label: "Content writing",
    text: "I need a fast, low-cost model for daily content writing, drafting articles, and multilingual translation.",
  },
  {
    label: "Data analysis",
    text: "I work on data analysis, Python scripts, CSV spreadsheets, and structured reports with low cost.",
  },
  {
    label: "AI agents",
    text: "I am building autonomous AI agents that require reliable tool calling, function calling, structured output, and multi-step reasoning.",
  },
  {
    label: "Image understanding",
    text: "I need a model that must support image understanding, screenshots, diagrams, and vision analysis.",
  },
  {
    label: "General purpose",
    text: "I want a balanced general-purpose AI model with low cost, fast response speed, and reliable instruction following.",
  },
  {
    label: "Reasoning",
    text: "Prioritize deep logical reasoning and complex problem solving over speed or ultra-low price.",
  },
  {
    label: "Business automation",
    text: "I need an affordable model for business automation workflows, API tool calling, and structured JSON output.",
  },
];

const PROGRESS_LABELS = [
  "Understanding your requirements",
  "Identifying AI models",
  "Retrieving verified specifications",
  "Comparing relevant capabilities",
  "Preparing your recommendation",
];

export function CompareApp() {
  const [requirements, setRequirements] = useState("");
  const [models, setModels] = useState<string[]>(["", ""]);
  const [pasteOpen, setPasteOpen] = useState(false);
  const [bulkText, setBulkText] = useState("");
  const [loading, setLoading] = useState(false);
  const [isRecalculating, setIsRecalculating] = useState(false);
  const [progressStep, setProgressStep] = useState(-1);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<CompareResponse | null>(null);
  const [recent, setRecent] = useState<RecentComparison[]>([]);
  const [autoNotice, setAutoNotice] = useState<string | null>(null);

  const formRef = useRef<HTMLFormElement>(null);
  const resultsRef = useRef<HTMLDivElement>(null);
  const activeRequestRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      activeRequestRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    setRecent(loadRecentComparisons());
    // Support shareable URLs (?models=...&tags=...) without private raw text
    const params = new URLSearchParams(window.location.search);
    const sharedModels = params.get("models");
    if (sharedModels) {
      const parsed = splitPastedModels(sharedModels).slice(0, 10);
      if (parsed.length >= 2) {
        setModels(parsed);
      }
    }
    const sharedTags = params.get("tags");
    if (sharedTags && !requirements) {
      setRequirements(sharedTags.split(",").map((t) => t.replace(/_/g, " ")).join(", "));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const duplicateKeys = useMemo(() => {
    const counts = new Map<string, number>();
    for (const raw of models) {
      const k = normModelKey(raw);
      if (!k) continue;
      counts.set(k, (counts.get(k) ?? 0) + 1);
    }
    return new Set(
      Array.from(counts.entries())
        .filter(([, c]) => c > 1)
        .map(([k]) => k)
    );
  }, [models]);

  const cleanedUniqueModels = useMemo(() => {
    const seen = new Set<string>();
    const out: string[] = [];
    for (const raw of models) {
      const t = raw.trim();
      const k = normModelKey(t);
      if (!k || seen.has(k)) continue;
      seen.add(k);
      out.push(t);
    }
    return out.slice(0, 10);
  }, [models]);

  const updateModel = (idx: number, val: string) => {
    setModels((prev) => prev.map((m, i) => (i === idx ? val : m)));
  };

  const handleInputPaste = (idx: number, e: React.ClipboardEvent<HTMLInputElement>) => {
    const text = e.clipboardData.getData("text");
    if (!/[\r\n]/.test(text)) return;
    e.preventDefault();
    const parts = splitPastedModels(text);
    if (parts.length === 0) return;
    setModels((prev) => {
      const next = [...prev];
      next.splice(idx, 1, ...parts);
      return next.slice(0, 10);
    });
    setAutoNotice(`Detected and split ${Math.min(parts.length, 10)} pasted model names.`);
    setTimeout(() => setAutoNotice(null), 3000);
  };

  const applyBulkPaste = () => {
    const parsed = splitPastedModels(bulkText);
    if (parsed.length === 0) {
      setPasteOpen(false);
      return;
    }
    const existing = models.map((m) => m.trim()).filter(Boolean);
    const merged: string[] = [];
    const seen = new Set<string>();
    let removedDupes = 0;
    for (const item of [...existing, ...parsed]) {
      const k = normModelKey(item);
      if (seen.has(k)) {
        removedDupes += 1;
        continue;
      }
      seen.add(k);
      merged.push(item);
    }
    const finalArr = merged.slice(0, 10);
    while (finalArr.length < 2) finalArr.push("");
    setModels(finalArr);
    setBulkText("");
    setPasteOpen(false);
    setAutoNotice(
      removedDupes > 0
        ? `Added models (${removedDupes} duplicate${removedDupes === 1 ? "" : "s"} skipped, max 10).`
        : "Models pasted and trimmed."
    );
    setTimeout(() => setAutoNotice(null), 3500);
  };

  const addModelField = () => {
    if (models.length >= 10) return;
    setModels((prev) => [...prev, ""]);
  };

  const removeModelField = (idx: number) => {
    if (models.length <= 2) return;
    setModels((prev) => prev.filter((_, i) => i !== idx));
  };

  const clearAll = () => {
    setRequirements("");
    setModels(["", ""]);
    setResult(null);
    setError(null);
    setProgressStep(-1);
  };

  const runComparison = async (
    overrideModels?: string[],
    overrideTags?: ExtractedRequirement[],
    allowLive = true
  ) => {
    const targetList = (overrideModels ?? models).map((m) => m.trim()).filter(Boolean);
    const seen = new Set<string>();
    const unique: string[] = [];
    for (const item of targetList) {
      const k = normModelKey(item);
      if (!seen.has(k)) {
        seen.add(k);
        unique.push(item);
      }
    }
    if (unique.length < 2) {
      setError("Please enter at least 2 distinct AI model names to compare.");
      return;
    }

    setError(null);
    if (overrideTags) {
      setIsRecalculating(true);
    } else {
      setLoading(true);
      setProgressStep(0);
    }

    activeRequestRef.current?.abort();
    const controller = new AbortController();
    activeRequestRef.current = controller;

    try {
      const reqText = requirements.trim() || "General purpose AI model comparison";
      let tags = overrideTags;
      if (!overrideTags) {
        const analyzed = await analyzeRequirementsApi(reqText, { signal: controller.signal });
        tags = analyzed.tags;
        setProgressStep(1);

        await identifyModelsApi(unique.slice(0, 10), allowLive, { signal: controller.signal });
        setProgressStep(2);
      }

      if (!overrideTags) setProgressStep(3);
      const cmp = await compareModelsApi(
        {
          requirements: reqText,
          models: targetList,
          editable_tags: tags,
          allow_live_lookup: allowLive,
        },
        { signal: controller.signal }
      );
      if (controller.signal.aborted) return;
      if (!overrideTags) setProgressStep(4);
      setResult(cmp);
      saveRecentComparison({
        models: unique.slice(0, 10),
        useCases: cmp.analyzed_requirements.use_cases,
        recommendedName: cmp.recommended?.model?.name ?? null,
      });
      setRecent(loadRecentComparisons());
      if (!overrideTags) {
        setTimeout(() => {
          resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
        }, 80);
      }
    } catch (err) {
      if (controller.signal.aborted) return;
      setError(err instanceof Error ? err.message : "Could not complete comparison.");
    } finally {
      if (activeRequestRef.current === controller) {
        activeRequestRef.current = null;
        setLoading(false);
        setIsRecalculating(false);
        setProgressStep(-1);
      }
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void runComparison();
  };

  const handlePickCandidate = (inputName: string, canonicalId: string) => {
    const next = models.map((m) => (m.trim() === inputName.trim() ? canonicalId : m));
    setModels(next);
    void runComparison(next, result?.analyzed_requirements.tags, true);
  };

  const handleRemoveFromResult = (inputName: string) => {
    const next = models.filter((m) => m.trim() !== inputName.trim());
    if (next.length < 2) return;
    setModels(next);
    void runComparison(next, result?.analyzed_requirements.tags, false);
  };

  const handleLoadRecent = (item: RecentComparison) => {
    setModels(item.models);
    setRequirements(item.useCases.join(", "));
    void runComparison(item.models, undefined, true);
  };

  return (
    <main className="mx-auto max-w-[1240px] px-4 py-7 sm:px-6 sm:py-8">
      {/* Minimal Observability-Grade Hero */}
      <section className="mx-auto mb-6 max-w-2xl text-center">
        <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-[var(--border)] bg-[var(--surface)] px-3 py-1 font-mono-num text-[11px] text-[var(--fg-muted)]">
          <span className="h-1.5 w-1.5 rounded-full bg-[var(--success)]" />
          <span>Deterministic</span>
          <span className="text-[var(--border-strong)]">·</span>
          <span>Verified specs</span>
          <span className="text-[var(--border-strong)]">·</span>
          <span>No fabricated scores</span>
        </div>
        <h1 className="text-3xl font-semibold tracking-tight text-[var(--fg)] sm:text-5xl">
          Find the best AI model for your work.
        </h1>
        <p className="mt-3 text-sm text-[var(--fg-secondary)] sm:text-base">
          Tell us what you need, paste your model names, and trace exactly which model qualifies with verified evidence.
        </p>
      </section>

      {/* Precision Graphite 3-Step Workbench Card */}
      <form
        ref={formRef}
        onSubmit={handleSubmit}
        className="mx-auto max-w-3xl overflow-hidden rounded-2xl border border-[var(--border)] bg-[var(--surface)]"
      >
        {/* Top bar strip */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--surface-well)]/60 px-5 py-2.5 text-[11px] text-[var(--fg-muted)] sm:px-7">
          <span className="flex items-center gap-2 font-mono-num">
            <span className="inline-block h-2 w-2 rounded-full bg-[var(--accent-blue)]" />
            comparison.run
          </span>
          <span className="font-mono-num">
            {cleanedUniqueModels.length}/10 models queued
          </span>
        </div>

        <div className="space-y-6 p-5 sm:p-7">
          {/* SECTION A: USER REQUIREMENTS */}
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <label htmlFor="requirements" className="text-sm font-semibold text-[var(--fg)]">
                What do you want to use AI for?
              </label>
              <span className="rounded border border-[var(--border)] bg-[var(--surface-well)] px-2 py-0.5 font-mono-num text-[10px] text-[var(--fg-muted)]">
                Step 1 of 3
              </span>
            </div>
            <textarea
              id="requirements"
              value={requirements}
              onChange={(e) => setRequirements(e.target.value)}
              rows={4}
              placeholder="Describe your work, preferred programming languages, budget, speed, accuracy, reasoning requirements or anything else that matters to you..."
              className="w-full resize-y rounded-xl border border-[var(--border)] bg-[var(--surface-well)] px-3.5 py-3 text-sm leading-relaxed text-[var(--fg)] placeholder:text-[var(--fg-muted)] focus:border-[var(--border-strong)] focus:outline-none focus:ring-1 focus:ring-[var(--accent-blue)]/50"
            />
            <div className="flex flex-wrap gap-1.5">
              {EXAMPLES.map((ex) => (
                <button
                  key={ex.label}
                  type="button"
                  onClick={() => setRequirements(ex.text)}
                  className="rounded-md border border-[var(--border)] bg-[var(--surface-elevated)]/70 px-2.5 py-1 text-[11px] font-medium text-[var(--fg-secondary)] transition-colors hover:border-[var(--border-strong)] hover:bg-[var(--surface-muted)] hover:text-[var(--fg)]"
                >
                  {ex.label}
                </button>
              ))}
            </div>
          </div>

          {/* SECTION B: MODEL INPUT */}
          <div className="space-y-3 border-t border-[var(--border)] pt-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-[var(--fg)]">
                  Which models do you want to compare?
                </h2>
                <p className="mt-0.5 text-xs text-[var(--fg-muted)]">
                  Type or paste 2 to 10 model IDs (e.g.{" "}
                  <code className="rounded bg-[var(--surface-well)] px-1 py-0.5 font-mono-num text-[11px] text-[var(--fg-secondary)]">
                    GPT-4.1
                  </code>
                  ,{" "}
                  <code className="rounded bg-[var(--surface-well)] px-1 py-0.5 font-mono-num text-[11px] text-[var(--fg-secondary)]">
                    qwen2.5-coder:1.5b
                  </code>
                  ,{" "}
                  <code className="rounded bg-[var(--surface-well)] px-1 py-0.5 font-mono-num text-[11px] text-[var(--fg-secondary)]">
                    deepseek/deepseek-chat
                  </code>
                  ).
                </p>
              </div>
              <button
                type="button"
                onClick={() => setPasteOpen((o) => !o)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface-elevated)] px-2.5 py-1.5 text-xs font-medium text-[var(--fg-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
              >
                <ClipboardPaste className="h-3.5 w-3.5" />
                Paste multiple
              </button>
            </div>

            {pasteOpen && (
              <div className="space-y-2.5 rounded-xl border border-[var(--border-strong)] bg-[var(--surface-well)] p-3.5">
                <textarea
                  value={bulkText}
                  onChange={(e) => setBulkText(e.target.value)}
                  rows={4}
                  placeholder={"Paste one model per line or comma-separated:\nGPT-4.1\nClaude Sonnet 4.5\nDeepSeek V3"}
                  className="w-full rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-2 font-mono-num text-xs text-[var(--fg)] placeholder:text-[var(--fg-muted)] focus:border-[var(--border-strong)] focus:outline-none"
                />
                <div className="flex items-center justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => setPasteOpen(false)}
                    className="rounded-lg px-3 py-1.5 text-xs text-[var(--fg-muted)] hover:text-[var(--fg)]"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    onClick={applyBulkPaste}
                    className="rounded-lg bg-[var(--primary)] px-3 py-1.5 text-xs font-medium text-[var(--primary-fg)] hover:bg-[var(--primary-hover)]"
                  >
                    Add pasted models
                  </button>
                </div>
              </div>
            )}

            <div className="space-y-2">
              {models.map((val, idx) => {
                const isDupe = val.trim() !== "" && duplicateKeys.has(normModelKey(val));
                return (
                  <div key={idx} className="flex items-center gap-2">
                    <div className="relative flex-1">
                      <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--fg-muted)]" />
                      <input
                        type="text"
                        value={val}
                        onChange={(e) => updateModel(idx, e.target.value)}
                        onPaste={(e) => handleInputPaste(idx, e)}
                        aria-label={`Model ${idx + 1}`}
                        placeholder={`Model ${idx + 1}: Enter or paste model name`}
                        className={cn(
                          "w-full rounded-lg border bg-[var(--surface-well)] py-2.5 pl-9 pr-3 font-mono-num text-[13px] text-[var(--fg)] placeholder:font-sans placeholder:text-[var(--fg-muted)] focus:outline-none focus:ring-1",
                          isDupe
                            ? "border-[var(--warning-border)] focus:border-[var(--warning)] focus:ring-[var(--warning)]/30"
                            : "border-[var(--border)] focus:border-[var(--border-strong)] focus:ring-[var(--accent-blue)]/40"
                        )}
                      />
                      {isDupe && (
                        <span className="absolute right-3 top-1/2 -translate-y-1/2 rounded border border-[var(--warning-border)] bg-[var(--warning-soft)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--warning)]">
                          Duplicate
                        </span>
                      )}
                    </div>
                    {models.length > 2 && (
                      <button
                        type="button"
                        onClick={() => removeModelField(idx)}
                        aria-label={`Remove model ${idx + 1}`}
                        className="inline-flex h-10 w-10 items-center justify-center rounded-lg border border-[var(--border)] bg-[var(--surface-well)] text-[var(--fg-muted)] transition-colors hover:border-[var(--danger-border)] hover:text-[var(--danger)]"
                      >
                        <X className="h-4 w-4" />
                      </button>
                    )}
                  </div>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={addModelField}
                  disabled={models.length >= 10}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--fg-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--fg)] disabled:cursor-not-allowed disabled:opacity-45"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Add another model ({models.length}/10)
                </button>
                <button
                  type="button"
                  onClick={clearAll}
                  className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium text-[var(--fg-muted)] transition-colors hover:bg-[var(--surface-muted)] hover:text-[var(--fg)]"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Clear all
                </button>
              </div>
              {autoNotice && (
                <span className="inline-flex items-center gap-1 text-xs font-medium text-[var(--success)]">
                  <Check className="h-3.5 w-3.5" />
                  {autoNotice}
                </span>
              )}
            </div>
          </div>

          {/* Error banner */}
          {error && (
            <div className="flex items-start gap-2 rounded-lg border border-[var(--danger-border)] bg-[var(--danger-soft)] px-3.5 py-2.5 text-xs text-[var(--danger)]">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {/* SECTION C: PRIMARY ACTION (Reference high-contrast white Approve button) */}
          <div className="space-y-3 border-t border-[var(--border)] pt-5">
            <button
              type="submit"
              disabled={loading || cleanedUniqueModels.length < 2}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-[var(--primary)] px-5 py-2.5 text-sm font-semibold text-[var(--primary-fg)] transition-colors hover:bg-[var(--primary-hover)] disabled:cursor-not-allowed disabled:border disabled:border-[var(--border-strong)] disabled:bg-[var(--surface-muted)] disabled:text-[var(--fg-muted)]"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Analyzing &amp; Comparing...
                </>
              ) : (
                <>
                  <Check className="h-4 w-4" />
                  Analyze &amp; Compare
                </>
              )}
            </button>

            {loading && (
              <ol className="space-y-2 rounded-xl border border-[var(--border)] bg-[var(--surface-well)] p-3.5 font-mono-num text-[11px]">
                {PROGRESS_LABELS.map((label, idx) => {
                  const done = idx < progressStep;
                  const active = idx === progressStep;
                  return (
                    <li
                      key={label}
                      className={cn(
                        "flex items-center justify-between gap-2",
                        done
                          ? "text-[var(--success)]"
                          : active
                            ? "text-[var(--fg)]"
                            : "text-[var(--fg-muted)]"
                      )}
                    >
                      <span className="flex items-center gap-2">
                        {done ? (
                          <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                        ) : active ? (
                          <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[var(--accent-blue)]" />
                        ) : (
                          <span className="inline-block h-3 w-3 rounded-full border border-[var(--border-strong)]" />
                        )}
                        <span>{label}</span>
                      </span>
                      <span className="text-[10px] opacity-75">
                        {done ? "done" : active ? "running" : "queued"}
                      </span>
                    </li>
                  );
                })}
              </ol>
            )}
          </div>
        </div>
      </form>

      {/* Recent Comparisons stored locally */}
      {!result && recent.length > 0 && (
        <section className="mx-auto mt-8 max-w-3xl">
          <div className="mb-2.5 flex items-center gap-1.5 font-mono-num text-[11px] text-[var(--fg-muted)]">
            <Clock className="h-3.5 w-3.5" />
            <span>Recent comparisons (local browser only)</span>
          </div>
          <div className="grid gap-2.5 sm:grid-cols-2">
            {recent.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => handleLoadRecent(item)}
                className="flex flex-col items-start rounded-xl border border-[var(--border)] bg-[var(--surface)] px-4 py-3 text-left transition-colors hover:border-[var(--border-strong)] hover:bg-[var(--surface-elevated)]"
              >
                <span className="w-full truncate font-mono-num text-xs font-medium text-[var(--fg)]">
                  {item.models.join(" vs ")}
                </span>
                <span className="mt-1 text-[11px] text-[var(--fg-muted)]">
                  {item.useCases.join(", ")}
                  {item.recommendedName ? ` · Winner: ${item.recommendedName}` : ""}
                </span>
              </button>
            ))}
          </div>
        </section>
      )}

      {/* Results View */}
      {result && (
        <div ref={resultsRef} className="mt-10 scroll-mt-18">
          <ResultsView
            result={result}
            modelsInput={models.map((m) => m.trim()).filter(Boolean)}
            isRecalculating={isRecalculating}
            onUpdateTagsAndRecalculate={(nextTags) => void runComparison(models, nextTags, false)}
            onPickCandidate={handlePickCandidate}
            onRemoveModel={handleRemoveFromResult}
            onAddModelClick={() => {
              if (models.length < 10) setModels((p) => [...p, ""]);
              formRef.current?.scrollIntoView({ behavior: "smooth" });
            }}
            onEditRequirements={() => formRef.current?.scrollIntoView({ behavior: "smooth" })}
            onStartNew={() => {
              clearAll();
              window.scrollTo({ top: 0, behavior: "smooth" });
            }}
          />
        </div>
      )}
    </main>
  );
}
