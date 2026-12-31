"use client";

import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  ExternalLink,
  Printer,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { buildShareUrl, cn, formatCriterionLabel, formatPricing } from "@/lib/utils";
import type { CompareResponse, ExtractedRequirement, PriorityLevel, RankedModel } from "@/types/api";

interface ResultsViewProps {
  result: CompareResponse;
  modelsInput: string[];
  isRecalculating: boolean;
  onUpdateTagsAndRecalculate: (nextTags: ExtractedRequirement[]) => void;
  onPickCandidate: (inputName: string, canonicalId: string) => void;
  onRemoveModel: (name: string) => void;
  onAddModelClick: () => void;
  onEditRequirements: () => void;
  onStartNew: () => void;
}

const PRIORITY_CYCLE: PriorityLevel[] = ["preferred", "high", "must_have", "excluded"];

const PRIORITY_LABEL: Record<PriorityLevel, string> = {
  must_have: "Must have",
  high: "High",
  preferred: "Preferred",
  excluded: "Excluded",
};

const CONFIDENCE_STYLE: Record<string, string> = {
  high: "bg-[var(--success-soft)] text-[var(--success)] border-[var(--success-border)]",
  medium: "bg-[var(--warning-soft)] text-[var(--warning)] border-[var(--warning-border)]",
  low: "bg-[var(--warning-soft)] text-[var(--warning)] border-[var(--warning-border)]",
  insufficient: "bg-[var(--danger-soft)] text-[var(--danger)] border-[var(--danger-border)]",
};

const EVIDENCE_BADGE: Record<string, { label: string; cls: string }> = {
  comparable_benchmark: {
    label: "Comparable bench",
    cls: "bg-[var(--success-soft)] text-[var(--success)] border-[var(--success-border)]",
  },
  published_benchmark_single: {
    label: "Single-model bench",
    cls: "bg-[var(--accent-blue-soft)] text-[var(--accent-blue)] border-[var(--accent-blue-border)]",
  },
  measured_telemetry: {
    label: "Measured",
    cls: "bg-[var(--success-soft)] text-[var(--success)] border-[var(--success-border)]",
  },
  pricing_formula: {
    label: "Workload formula",
    cls: "bg-[var(--accent-teal-soft)] text-[var(--accent-teal)] border-[var(--accent-teal-border)]",
  },
  spec_value: {
    label: "Verified spec",
    cls: "bg-[var(--surface-muted)] text-[var(--fg-secondary)] border-[var(--border-strong)]",
  },
  feature_availability_only: {
    label: "Feature flag only",
    cls: "bg-[var(--warning-soft)] text-[var(--warning)] border-[var(--warning-border)]",
  },
  capability_only_unbenchmarked: {
    label: "Eligible — unbenchmarked",
    cls: "bg-[var(--warning-soft)] text-[var(--warning)] border-[var(--warning-border)]",
  },
  unsupported_ineligible: {
    label: "N/A (ineligible)",
    cls: "bg-[var(--danger-soft)] text-[var(--danger)] border-[var(--danger-border)]",
  },
};

// Reference screenshot tile & timeline palette (lavender, teal, amber, sky, royal blue, emerald, rose)
const TELEMETRY_COLORS = [
  "#6aa3f5", // Tool call blue
  "#26b385", // Completed emerald
  "#b0a3f5", // Cached lavender
  "#dc8c35", // Files amber
  "#58c9bc", // Tools teal
  "#d4657a", // Failed rose
];

const TILE_PALETTE = [
  "#b0a3f5", // System lavender
  "#4ac2b4", // Tools teal
  "#dc8c35", // Files amber
  "#7eb8e8", // Summary sky
  "#5e9bf2", // Messages blue
  "#26b385", // Emerald
  "#d4657a", // Rose
  "#a3a3a3", // Neutral
];

function EvidenceTileMatrix({
  activeCriteria,
  targetModel,
  rankings,
  resultState,
}: {
  activeCriteria: [string, number][];
  targetModel: RankedModel | null;
  rankings: RankedModel[];
  resultState: string;
}) {
  // Mode 1: When active weighted criteria exist (even if evidence gate triggered)
  if (activeCriteria.length > 0) {
    const TOTAL_TILES = 80; // crisp 16x5 tile matrix
    const scoreMap = targetModel?.criterion_scores ?? {};
    const evMap = targetModel?.criterion_evidence ?? {};
    const tiles: { color: string; verified: boolean; title: string }[] = [];
    const legend: { key: string; label: string; color: string; weight: number; verified: boolean }[] = [];

    let allocated = 0;
    activeCriteria.forEach(([key, weight], idx) => {
      const color = TILE_PALETTE[idx % TILE_PALETTE.length];
      const count = Math.max(1, Math.round((weight / 100) * TOTAL_TILES));
      const isVerified = scoreMap[key] != null;
      const isFlag = evMap[key] === "feature_availability_only" || evMap[key] === "capability_only_unbenchmarked";
      legend.push({
        key,
        label: formatCriterionLabel(key),
        color,
        weight,
        verified: isVerified,
      });
      for (let i = 0; i < count && tiles.length < TOTAL_TILES; i++) {
        tiles.push({
          color: isVerified ? color : isFlag ? `${color}80` : "var(--tile-empty)",
          verified: isVerified,
          title: `${formatCriterionLabel(key)}: ${weight.toFixed(1)}% weight (${isVerified ? `${scoreMap[key]?.toFixed(1)} score` : "unverified"})`,
        });
        allocated += 1;
      }
    });
    while (tiles.length < TOTAL_TILES && allocated >= 0) {
      tiles.push({ color: "var(--tile-empty)", verified: false, title: "Remaining / unverified" });
    }

    const cov = targetModel?.evidence_coverage ?? 0;
    const obs = targetModel?.observed_compatibility;

    return (
      <div className="flex h-full flex-col justify-between rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4 sm:p-5">
        <div>
          <div className="mb-3 flex items-baseline justify-between gap-2">
            <h3 className="text-sm font-semibold text-[var(--fg)]">Evidence window</h3>
            <span className="font-mono-num text-xs text-[var(--fg-muted)]">
              <strong className="font-medium text-[var(--fg)]">{cov.toFixed(0)}%</strong> of 100% covered
            </span>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-[1fr_auto] sm:items-start">
            <div>
              <div className="grid gap-1" style={{ gridTemplateColumns: "repeat(16, minmax(0, 1fr))" }}>
                {tiles.slice(0, TOTAL_TILES).map((t, i) => (
                  <span
                    key={i}
                    title={t.title}
                    className="aspect-square w-full rounded-[3px] transition-opacity hover:opacity-80"
                    style={{
                      backgroundColor: t.color,
                      boxShadow: t.verified ? "inset 0 0 0 1px rgba(255,255,255,0.08)" : "inset 0 0 0 1px var(--border)",
                    }}
                  />
                ))}
              </div>
              <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-[var(--fg-muted)]">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-[2px] bg-[var(--accent-blue)]" />
                  Verified weight
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-[2px] border border-[var(--border-strong)] bg-[var(--tile-empty)]" />
                  Unverified
                </span>
                {obs != null && (
                  <span className="font-mono-num text-[var(--fg-secondary)]">
                    obs {obs.toFixed(1)}%
                  </span>
                )}
              </div>
            </div>

            <div className="min-w-[148px] space-y-1.5 font-mono-num text-[11px]">
              {legend.slice(0, 6).map((item) => (
                <div key={item.key} className="flex items-center justify-between gap-3">
                  <span className="flex min-w-0 items-center gap-1.5 text-[var(--fg-secondary)]">
                    <span
                      className="h-2 w-2 shrink-0 rounded-[2px]"
                      style={{ backgroundColor: item.verified ? item.color : "var(--border-strong)" }}
                    />
                    <span className="truncate font-sans">{item.label}</span>
                  </span>
                  <span className={item.verified ? "text-[var(--fg)]" : "text-[var(--fg-muted)]"}>
                    {item.weight.toFixed(1)}%
                  </span>
                </div>
              ))}
              {legend.length > 6 && (
                <div className="pt-0.5 text-[10px] text-[var(--fg-muted)]">
                  +{legend.length - 6} more weighted criteria
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border)] pt-3 text-[11px] text-[var(--fg-muted)]">
          <span>
            {targetModel?.model
              ? `Showing active weights for ${targetModel.model.name}`
              : "Awaiting verified task benchmarks"}
          </span>
          <span className="font-mono-num">
            {resultState === "insufficient_performance_evidence"
              ? "Gate active"
              : `${(targetModel?.shared_evidence_coverage ?? 0).toFixed(0)}% shared`}
          </span>
        </div>
      </div>
    );
  }

  // Mode 2: Mandatory-only / zero_eligible constraint matrix (PASS / FAIL / UNKNOWN tiles!)
  const allChecks = rankings.flatMap((r) =>
    (r.constraint_checks ?? []).map((c) => ({
      model: r.model?.name ?? r.input_name,
      req: c.requirement,
      status: c.status,
    }))
  );
  const passCount = allChecks.filter((c) => c.status === "PASS").length;
  const failCount = allChecks.filter((c) => c.status === "FAIL").length;
  const unkCount = allChecks.filter((c) => c.status === "UNKNOWN").length;

  return (
    <div className="flex h-full flex-col justify-between rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4 sm:p-5">
      <div>
        <div className="mb-3 flex items-baseline justify-between gap-2">
          <h3 className="text-sm font-semibold text-[var(--fg)]">Constraint matrix</h3>
          <span className="font-mono-num text-xs text-[var(--fg-muted)]">
            <strong className="font-medium text-[var(--fg)]">{allChecks.length}</strong> checks run
          </span>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-[1fr_auto] sm:items-start">
          <div className="space-y-2.5">
            {rankings.filter((r) => r.model != null && (r.constraint_checks?.length ?? 0) > 0).map((r) => (
              <div key={r.input_name} className="space-y-1">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="truncate pr-2 font-medium text-[var(--fg-secondary)]">{r.model!.name}</span>
                  <span className="font-mono-num text-[10px] text-[var(--fg-muted)]">
                    {(r.constraint_checks ?? []).filter((c) => c.status === "PASS").length}/{(r.constraint_checks ?? []).length} pass
                  </span>
                </div>
                <div className="flex flex-wrap gap-1">
                  {(r.constraint_checks ?? []).map((c, idx) => (
                    <span
                      key={idx}
                      title={`${c.requirement}: ${c.status}`}
                      className="h-4 w-4 rounded-[3px]"
                      style={{
                        backgroundColor:
                          c.status === "PASS"
                            ? "var(--success)"
                            : c.status === "FAIL"
                              ? "var(--danger)"
                              : "var(--warning)",
                        opacity: c.status === "PASS" ? 0.92 : 0.85,
                      }}
                    />
                  ))}
                </div>
              </div>
            ))}
          </div>
          <div className="min-w-[116px] space-y-1.5 font-mono-num text-[11px]">
            <div className="flex items-center justify-between gap-3">
              <span className="flex items-center gap-1.5 font-sans text-[var(--fg-secondary)]">
                <span className="h-2 w-2 rounded-[2px] bg-[var(--success)]" /> PASS
              </span>
              <span className="text-[var(--fg)]">{passCount}</span>
            </div>
            <div className="flex items-center justify-between gap-3">
              <span className="flex items-center gap-1.5 font-sans text-[var(--fg-secondary)]">
                <span className="h-2 w-2 rounded-[2px] bg-[var(--danger)]" /> FAIL
              </span>
              <span className="text-[var(--danger)]">{failCount}</span>
            </div>
            <div className="flex items-center justify-between gap-3">
              <span className="flex items-center gap-1.5 font-sans text-[var(--fg-secondary)]">
                <span className="h-2 w-2 rounded-[2px] bg-[var(--warning)]" /> UNKNOWN
              </span>
              <span className="text-[var(--warning)]">{unkCount}</span>
            </div>
          </div>
        </div>
      </div>
      <div className="mt-4 border-t border-[var(--border)] pt-3 text-[11px] text-[var(--fg-muted)]">
        No performance weights invented — mandatory gates evaluated first.
      </div>
    </div>
  );
}

export function ResultsView({
  result,
  modelsInput,
  isRecalculating,
  onUpdateTagsAndRecalculate,
  onPickCandidate,
  onRemoveModel,
  onAddModelClick,
  onEditRequirements,
  onStartNew,
}: ResultsViewProps) {
  const [diffOnly, setDiffOnly] = useState(false);
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({});
  const [copied, setCopied] = useState(false);
  const [showWeights, setShowWeights] = useState(false);
  const [showCalcDrawer, setShowCalcDrawer] = useState(false);

  const activeCriteria = useMemo(() => {
    return Object.entries(result.weights_used)
      .filter(([, w]) => w > 0)
      .sort((a, b) => b[1] - a[1]);
  }, [result.weights_used]);

  const eligibleRankings = useMemo(
    () =>
      result.rankings.filter((r) =>
        r.model != null && (r.eligibility_status ? r.eligibility_status === "eligible" : r.eligible !== false)
      ),
    [result.rankings]
  );

  const needsVerificationRankings = useMemo(
    () => result.rankings.filter((r) => r.model != null && r.eligibility_status === "needs_verification"),
    [result.rankings]
  );

  const ineligibleRankings = useMemo(
    () =>
      result.rankings.filter((r) =>
        r.model != null && (r.eligibility_status ? r.eligibility_status === "ineligible" : r.eligible === false)
      ),
    [result.rankings]
  );

  const chartData = useMemo(() => {
    return eligibleRankings
      .filter((r) => (r.confirmed_satisfaction ?? r.match_score) != null && r.evidence_coverage > 0)
      .map((r) => ({
        name: r.model!.name,
        confirmed: Number((r.confirmed_satisfaction ?? r.match_score ?? 0).toFixed(1)),
        observed: Number((r.observed_compatibility ?? r.confirmed_satisfaction ?? r.match_score ?? 0).toFixed(1)),
        coverage: Number(r.evidence_coverage.toFixed(1)),
      }));
  }, [eligibleRankings]);

  const hasAnyCriterionScore = useMemo(() => {
    return activeCriteria.some(([critKey]) =>
      eligibleRankings.some((r) => r.criterion_scores[critKey] != null)
    );
  }, [activeCriteria, eligibleRankings]);

  const identified = result.identified_models;
  const unresolvedOrAmbiguous = identified.filter((m) => m.status !== "identified");
  const allSources = useMemo(() => {
    const map = new Map<string, { title: string; url: string; model: string }>();
    for (const item of identified) {
      if (!item.model) continue;
      for (const s of item.model.sources) {
        if (!map.has(s.url)) {
          map.set(s.url, { title: s.title, url: s.url, model: item.model.name });
        }
      }
    }
    return Array.from(map.values());
  }, [identified]);

  const cycleTagPriority = (key: string) => {
    const next = result.analyzed_requirements.tags.map((t) => {
      if (t.key !== key) return t;
      const idx = PRIORITY_CYCLE.indexOf(t.priority);
      return { ...t, priority: PRIORITY_CYCLE[(idx + 1) % PRIORITY_CYCLE.length] };
    });
    onUpdateTagsAndRecalculate(next);
  };

  const removeTag = (key: string) => {
    const next = result.analyzed_requirements.tags.filter((t) => t.key !== key);
    onUpdateTagsAndRecalculate(next);
  };

  const handleShare = async () => {
    const tagKeys = result.analyzed_requirements.tags
      .filter((t) => t.priority !== "excluded")
      .map((t) => t.key);
    const url = buildShareUrl(modelsInput, tagKeys);
    try {
      await navigator.clipboard.writeText(url);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      window.prompt("Copy shareable comparison URL:", url);
    }
  };

  const toggleSection = (id: string) => {
    setCollapsed((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const rec = result.recommended;
  const recConfirmed = rec?.confirmed_satisfaction ?? rec?.match_score ?? null;
  const recObserved = rec?.observed_compatibility ?? null;
  const recCoverage = rec?.evidence_coverage ?? 0;
  const workload = result.analyzed_requirements.workload_profile;

  const statusPill =
    result.result_state === "zero_eligible"
      ? { label: "× No eligible", cls: "border-[var(--danger-border)] bg-[var(--danger-soft)] text-[var(--danger)]" }
      : result.result_state === "insufficient_verification"
        ? { label: "Needs verification", cls: "border-[var(--warning-border)] bg-[var(--warning-soft)] text-[var(--warning)]" }
        : result.evidence_gate_triggered
          ? { label: "Insufficient evidence", cls: "border-[var(--warning-border)] bg-[var(--warning-soft)] text-[var(--warning)]" }
          : result.only_eligible_model
            ? { label: "✓ Only eligible", cls: "border-[var(--warning-border)] bg-[var(--warning-soft)] text-[var(--warning)]" }
            : result.recommendation_status === "provisional"
              ? { label: "Provisional", cls: "border-[var(--warning-border)] bg-[var(--warning-soft)] text-[var(--warning)]" }
              : { label: "✓ Completed", cls: "border-[var(--success-border)] bg-[var(--success-soft)] text-[var(--success)]" };

  const matrixTarget = rec ?? eligibleRankings[0] ?? null;

  return (
    <div className="space-y-5 pt-2">
      {/* TOP RUN HEADER & ACTION BAR (mirrors reference latency-spike header strip) */}
      <div className="no-print flex flex-col gap-4 rounded-xl border border-[var(--border)] bg-[var(--surface)] px-5 py-4 lg:flex-row lg:items-center lg:justify-between">
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-semibold tracking-tight text-[var(--fg)]">
              {rec?.model?.name ??
                (result.result_state === "zero_eligible"
                  ? "No eligible models"
                  : result.result_state === "insufficient_verification"
                    ? "Verification required"
                    : "Comparison trace")}
            </h2>
            <span className={cn("inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium", statusPill.cls)}>
              {statusPill.label}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono-num text-[11px] text-[var(--fg-muted)]">
            <span>
              Compared <strong className="font-medium text-[var(--fg-secondary)]">{identified.length}</strong> model{identified.length === 1 ? "" : "s"}
            </span>
            {result.comparable_benchmarks && result.comparable_benchmarks.length > 0 && (
              <>
                <span className="text-[var(--border-strong)]">·</span>
                <span className="text-[var(--success)]">
                  {result.comparable_benchmarks.length} comparable benchmark{result.comparable_benchmarks.length === 1 ? "" : "s"}
                </span>
              </>
            )}
            <span className="text-[var(--border-strong)]">·</span>
            <span>
              {eligibleRankings.length} eligible / {ineligibleRankings.length} excluded
            </span>
            {result.duplicates_removed.length > 0 && (
              <>
                <span className="text-[var(--border-strong)]">·</span>
                <span className="text-[var(--warning)]">
                  removed {result.duplicates_removed.join(", ")}
                </span>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={onEditRequirements}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--fg-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
          >
            Edit requirements
          </button>
          {modelsInput.length < 10 && (
            <button
              type="button"
              onClick={onAddModelClick}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--fg-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
            >
              Add model
            </button>
          )}
          <button
            type="button"
            onClick={handleShare}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--fg-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
          >
            {copied ? <Check className="h-3.5 w-3.5 text-[var(--success)]" /> : <Copy className="h-3.5 w-3.5" />}
            {copied ? "Link copied" : "Share"}
          </button>
          <button
            type="button"
            onClick={() => window.print()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--fg-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
          >
            <Printer className="h-3.5 w-3.5" />
            Export PDF
          </button>
          <button
            type="button"
            onClick={onStartNew}
            className="inline-flex items-center gap-1.5 rounded-lg border border-transparent px-2.5 py-1.5 text-xs font-medium text-[var(--fg-muted)] transition-colors hover:bg-[var(--surface-muted)] hover:text-[var(--fg)]"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            New comparison
          </button>
        </div>
      </div>

      {/* Warnings: ambiguous / unknown / conflicts / provisional */}
      {(unresolvedOrAmbiguous.length > 0 ||
        result.analyzed_requirements.conflicting_notes.length > 0 ||
        (rec && result.insufficient_evidence_warning)) && (
        <div className="space-y-2 print-break-inside-avoid">
          {rec && result.insufficient_evidence_warning && (
            <div className="flex items-start gap-2.5 rounded-xl border border-[var(--warning-border)] bg-[var(--warning-soft)] px-4 py-3 text-xs leading-relaxed text-[var(--warning)]">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{result.insufficient_evidence_warning}</span>
            </div>
          )}

          {result.analyzed_requirements.conflicting_notes.map((note, idx) => (
            <div
              key={idx}
              className="flex items-start gap-2.5 rounded-xl border border-[var(--warning-border)] bg-[var(--warning-soft)] px-4 py-3 text-xs text-[var(--warning)]"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{note}</span>
            </div>
          ))}

          {unresolvedOrAmbiguous.map((item) => (
            <div
              key={item.input_name}
              className="rounded-xl border border-[var(--warning-border)] bg-[var(--warning-soft)] px-4 py-3 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-start gap-2 text-[var(--warning)]">
                  <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
                  <div>
                    <span className="font-semibold">{item.input_name}:</span>{" "}
                    {item.notice || "Insufficient verified information for this model."}
                  </div>
                </div>
                {modelsInput.length > 2 && (
                  <button
                    type="button"
                    onClick={() => onRemoveModel(item.input_name)}
                    className="no-print inline-flex items-center gap-1 rounded-md border border-[var(--warning-border)] px-2 py-0.5 text-[11px] font-medium text-[var(--warning)] hover:bg-[var(--surface)]/40"
                  >
                    <Trash2 className="h-3 w-3" />
                    Remove
                  </button>
                )}
              </div>
              {item.candidates.length > 0 && (
                <div className="no-print mt-2.5 flex flex-wrap items-center gap-2 pl-6">
                  <span className="text-[11px] text-[var(--warning)]">Did you mean:</span>
                  {item.candidates.map((cand) => (
                    <button
                      key={cand.canonical_id}
                      type="button"
                      onClick={() => onPickCandidate(item.input_name, cand.canonical_id)}
                      className="rounded-md border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--fg)] hover:border-[var(--accent-blue)]"
                    >
                      {cand.name}{" "}
                      <span className="font-mono-num text-[var(--fg-muted)]">({cand.canonical_id})</span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      )}

      {/* SECTION 1: BENTO RECOMMENDATION + EVIDENCE WINDOW MATRIX */}
      <section className="print-break-inside-avoid space-y-4">
        <div className="grid gap-4 lg:grid-cols-12">
          <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5 sm:p-6 lg:col-span-7">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono-num text-[11px] font-medium uppercase tracking-wider text-[var(--fg-muted)]">
                1.{" "}
                {result.result_state === "zero_eligible"
                  ? "No Eligible Models"
                  : result.result_state === "insufficient_verification"
                    ? "Needs Verification"
                    : result.evidence_gate_triggered
                      ? "Insufficient Comparable Evidence"
                      : result.only_eligible_model
                        ? "Only Eligible Model Among Your Selections"
                        : result.recommendation_status === "provisional"
                          ? "Provisional Recommendation"
                          : "Best Model For You"}
              </span>
              {rec && (
                <div className="flex flex-wrap items-center gap-1.5">
                  <span
                    className={cn(
                      "inline-block rounded-full border px-2 py-0.5 text-[11px] font-medium capitalize",
                      CONFIDENCE_STYLE[rec.eligibility_confidence ?? rec.confidence] ?? CONFIDENCE_STYLE.insufficient
                    )}
                  >
                    Elig: {rec.eligibility_confidence ?? rec.confidence}
                  </span>
                  <span
                    className={cn(
                      "inline-block rounded-full border px-2 py-0.5 text-[11px] font-medium capitalize",
                      CONFIDENCE_STYLE[rec.performance_confidence ?? rec.confidence] ?? CONFIDENCE_STYLE.insufficient
                    )}
                  >
                    Perf: {rec.performance_confidence ?? rec.confidence}
                  </span>
                </div>
              )}
            </div>

            {rec && rec.model ? (
              <div className="space-y-4">
                <div>
                  {result.only_eligible_model && (
                    <p className="mb-1 text-xs font-medium text-[var(--warning)]">
                      Only eligible model among your selections.
                    </p>
                  )}
                  <h2 className="text-2xl font-semibold tracking-tight text-[var(--fg)] sm:text-[26px]">
                    {rec.model.name}
                  </h2>
                  <p className="mt-1 text-xs text-[var(--fg-muted)]">
                    {rec.model.developer ?? "Unknown developer"} ·{" "}
                    <code className="rounded bg-[var(--surface-well)] px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--fg-secondary)]">
                      {rec.model.canonical_id}
                    </code>
                  </p>
                </div>

                {/* Reference-style KPI strip + segmented allocation bar */}
                <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-well)] p-4">
                  <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                    <div>
                      <div className="text-[11px] text-[var(--fg-muted)]">Confirmed</div>
                      <div className="mt-0.5 font-mono-num text-xl font-semibold text-[var(--fg)]">
                        {recConfirmed != null ? `${recConfirmed.toFixed(1)}%` : "N/A"}
                      </div>
                    </div>
                    <div>
                      <div className="text-[11px] text-[var(--fg-muted)]">Observed</div>
                      <div className="mt-0.5 font-mono-num text-xl font-semibold text-[var(--fg)]">
                        {recObserved != null ? `${recObserved.toFixed(1)}%` : "N/A"}
                      </div>
                    </div>
                    <div>
                      <div className="text-[11px] text-[var(--fg-muted)]">Evidence</div>
                      <div className="mt-0.5 font-mono-num text-xl font-semibold text-[var(--fg)]">
                        {recCoverage.toFixed(0)}%
                      </div>
                    </div>
                    <div>
                      <div className="text-[11px] text-[var(--fg-muted)]">Input / Out</div>
                      <div className="mt-0.5 truncate font-mono-num text-sm font-semibold text-[var(--fg)] sm:text-base">
                        {rec.model.free_tier
                          ? "$0 API"
                          : rec.model.input_cost_per_m != null && rec.model.output_cost_per_m != null
                            ? `$${Number(rec.model.input_cost_per_m.toFixed(4))}/$${Number(rec.model.output_cost_per_m.toFixed(4))}`
                            : "—"}
                      </div>
                    </div>
                  </div>

                  {recConfirmed != null && (
                    <>
                      <div className="mt-3.5 flex h-2 w-full overflow-hidden rounded-full bg-[var(--tile-empty)]">
                        <div
                          className="h-full bg-[var(--accent-blue)]"
                          style={{ width: `${Math.max(0, Math.min(100, recConfirmed))}%` }}
                          title={`Confirmed satisfaction: ${recConfirmed.toFixed(1)}%`}
                        />
                        <div
                          className="h-full bg-[var(--accent-violet)]"
                          style={{ width: `${Math.max(0, Math.min(100 - recConfirmed, Math.max(0, recCoverage - recConfirmed)))}%` }}
                          title={`Verified gap: ${Math.max(0, recCoverage - recConfirmed).toFixed(1)}%`}
                        />
                        <div
                          className="h-full bar-hatched flex-1 border-0"
                          title={`Unverified weight: ${Math.max(0, 100 - recCoverage).toFixed(1)}%`}
                        />
                      </div>
                      <div className="mt-2.5 flex flex-wrap items-center gap-x-4 gap-y-1 font-mono-num text-[11px] text-[var(--fg-muted)]">
                        <span className="inline-flex items-center gap-1.5">
                          <span className="h-2 w-2 rounded-[2px] bg-[var(--accent-blue)]" />
                          Confirmed {recConfirmed.toFixed(1)}%
                        </span>
                        <span className="inline-flex items-center gap-1.5">
                          <span className="h-2 w-2 rounded-[2px] bg-[var(--accent-violet)]" />
                          Gap {Math.max(0, recCoverage - recConfirmed).toFixed(1)}%
                        </span>
                        <span className="inline-flex items-center gap-1.5">
                          <span className="h-2 w-2 rounded-[2px] bg-[var(--border-strong)]" />
                          Unverified {Math.max(0, 100 - recCoverage).toFixed(1)}%
                        </span>
                      </div>
                    </>
                  )}
                </div>

                <p className="text-sm leading-relaxed text-[var(--fg-secondary)]">
                  {result.recommendation_summary}
                </p>
              </div>
            ) : (
              <div className="space-y-3">
                <h2 className="text-xl font-semibold tracking-tight text-[var(--fg)]">
                  {result.result_state === "zero_eligible"
                    ? "No AI model satisfies all your mandatory requirements."
                    : result.result_state === "insufficient_verification"
                      ? "No model could be fully verified against your mandatory requirements."
                      : result.evidence_gate_message || "No unambiguous winner yet"}
                </h2>
                <p className="text-sm leading-relaxed text-[var(--fg-secondary)]">
                  {result.recommendation_summary || result.insufficient_evidence_warning}
                </p>
                {result.recommended_benchmarks && result.recommended_benchmarks.length > 0 && (
                  <p className="rounded-lg border border-[var(--border)] bg-[var(--surface-well)] px-3 py-2 text-xs text-[var(--fg-secondary)]">
                    <strong className="text-[var(--fg)]">Compatible benchmarks needed:</strong>{" "}
                    <span className="font-mono-num">{result.recommended_benchmarks.join(", ")}</span>
                  </p>
                )}
              </div>
            )}
          </div>

          {/* Right Bento Tile Matrix */}
          <div className="lg:col-span-5">
            <EvidenceTileMatrix
              activeCriteria={activeCriteria}
              targetModel={matrixTarget}
              rankings={result.rankings}
              resultState={result.result_state ?? "multiple_eligible"}
            />
          </div>
        </div>

        {/* Full-width Advantages & Limitations row (keeps bento heights perfectly balanced!) */}
        {rec && rec.model && (
          <div className="grid gap-4 md:grid-cols-2">
            <div className="rounded-xl border border-[var(--success-border)] bg-[var(--success-soft)]/50 p-4">
              <h3 className="mb-2 font-mono-num text-[10px] font-semibold uppercase tracking-wider text-[var(--success)]">
                Main advantages
              </h3>
              <ul className="space-y-1.5 text-xs leading-relaxed text-[var(--fg)]">
                {rec.advantages.slice(0, 4).map((a, i) => (
                  <li key={i} className="flex items-start gap-2">
                    <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--success)]" />
                    <span>{a}</span>
                  </li>
                ))}
              </ul>
            </div>
            <div className="rounded-xl border border-[var(--warning-border)] bg-[var(--warning-soft)]/50 p-4">
              <h3 className="mb-2 font-mono-num text-[10px] font-semibold uppercase tracking-wider text-[var(--warning)]">
                Main limitation &amp; pricing
              </h3>
              <p className="text-xs leading-relaxed text-[var(--fg)]">{rec.main_weakness}</p>
              <p className="mt-2 font-mono-num text-[11px] text-[var(--fg-muted)]">
                {formatPricing(rec.model)}
              </p>
              {rec.model.official_url && (
                <a
                  href={rec.model.official_url}
                  target="_blank"
                  rel="noreferrer"
                  className="mt-2 inline-flex items-center gap-1 text-[11px] font-medium text-[var(--accent-blue)] hover:underline"
                >
                  Official model page <ExternalLink className="h-3 w-3" />
                </a>
              )}
            </div>
          </div>
        )}

        {/* Full-width Zero-Eligible Failed Requirement Table */}
        {!rec &&
          result.result_state === "zero_eligible" &&
          result.failed_requirement_details &&
          result.failed_requirement_details.length > 0 && (
            <div className="overflow-x-auto rounded-xl border border-[var(--danger-border)] bg-[var(--surface)] p-4">
              <h3 className="mb-2.5 font-mono-num text-[10px] font-semibold uppercase tracking-wider text-[var(--danger)]">
                Failed Mandatory Requirements ({result.failed_requirement_details.length})
              </h3>
              <table className="w-full min-w-[640px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--border)] font-mono-num text-[10px] uppercase tracking-wider text-[var(--fg-muted)]">
                    <th className="py-1.5 pr-3">Model</th>
                    <th className="py-1.5 pr-3">Requirement</th>
                    <th className="py-1.5 pr-3">Required</th>
                    <th className="py-1.5 pr-3">Actual</th>
                    <th className="py-1.5 pr-3">Difference</th>
                    <th className="py-1.5">Source</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border)]/70">
                  {result.failed_requirement_details.map((f, idx) => (
                    <tr key={`${f.canonical_id}-${f.requirement}-${idx}`}>
                      <td className="py-2 pr-3 font-medium text-[var(--fg)]">{f.model_name}</td>
                      <td className="py-2 pr-3 text-[var(--fg-secondary)]">{f.requirement}</td>
                      <td className="py-2 pr-3 font-mono-num text-[var(--fg-muted)]">{String(f.required_value)}</td>
                      <td className="py-2 pr-3 font-mono-num text-[var(--danger)]">{String(f.actual_value)}</td>
                      <td className="py-2 pr-3 font-mono-num text-[var(--fg-muted)]">{f.difference ?? "—"}</td>
                      <td className="py-2">
                        {f.source && f.source.startsWith("http") ? (
                          <a href={f.source} target="_blank" rel="noreferrer" className="text-[var(--accent-blue)] hover:underline">
                            Source
                          </a>
                        ) : (
                          <span className="text-[var(--fg-muted)]">{f.source ?? "Catalog"}</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
      </section>

      {/* SECTION 2: PERSONALIZED RANKINGS */}
      <section className="print-break-inside-avoid rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5 sm:p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-semibold text-[var(--fg)]">2. Personalized Rankings</h2>
          <button
            type="button"
            onClick={() => setShowWeights((w) => !w)}
            className="no-print rounded-md border border-[var(--border)] bg-[var(--surface-elevated)] px-2.5 py-1 text-[11px] font-medium text-[var(--fg-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
          >
            {showWeights ? "Hide scoring weights & workload" : "Show scoring weights & workload"}
          </button>
        </div>

        {showWeights && (
          <div className="mb-4 space-y-2.5 rounded-xl border border-[var(--border)] bg-[var(--surface-well)] p-3.5 text-xs">
            <div className="flex flex-wrap gap-1.5">
              {activeCriteria.map(([k, w]) => (
                <span
                  key={k}
                  className="rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-0.5 font-mono-num text-[11px] text-[var(--fg-secondary)]"
                >
                  {formatCriterionLabel(k)}: <strong className="text-[var(--fg)]">{w.toFixed(1)}%</strong>
                </span>
              ))}
            </div>
            {workload?.name && (
              <p className="text-[11px] text-[var(--fg-muted)]">
                <strong className="text-[var(--fg-secondary)]">Cost workload model:</strong> {workload.name} —{" "}
                <span className="font-mono-num">
                  {workload.input_tokens_m}M in ({Math.round((workload.cached_input_share ?? 0) * 100)}% cached), {workload.output_tokens_m}M out
                </span>
                . {workload.rationale}
              </p>
            )}
            <p className="font-mono-num text-[11px] text-[var(--fg-muted)]">
              confirmed_satisfaction = observed_compatibility × evidence_coverage / 100 · feature flags = 0.5× evidence
            </p>
            {result.rankings.filter((r) => r.model && r.score_contributions?.length).map((r) => (
              <div key={r.input_name} className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-2.5 font-mono-num text-[11px]">
                <div className="mb-1 flex flex-wrap items-center justify-between gap-2 font-sans font-medium text-[var(--fg)]">
                  <span>{r.model!.name}</span>
                  <span className="font-mono-num text-[var(--fg-muted)]">
                    {(r.observed_compatibility ?? 0).toFixed(2)}% × {r.evidence_coverage.toFixed(2)}% = {(r.confirmed_satisfaction ?? 0).toFixed(2)}%
                    {r.eligible === false ? " (Ineligible)" : ""}
                  </span>
                </div>
                <div className="flex flex-wrap gap-x-3 gap-y-1 text-[var(--fg-muted)]">
                  {r.score_contributions!.map((c) => (
                    <span key={c.criterion}>
                      {formatCriterionLabel(c.criterion)}: {c.raw_score != null ? `${c.raw_score.toFixed(1)}` : "N/A"} × {c.weight.toFixed(1)}% × {c.evidence_multiplier} = <strong className="text-[var(--fg)]">+{c.contribution_to_confirmed.toFixed(2)}</strong>
                    </span>
                  ))}
                </div>
                {r.indirect_evidence_notes && r.indirect_evidence_notes.length > 0 && (
                  <p className="mt-1 font-sans text-[var(--warning)]">
                    {r.indirect_evidence_notes.join(" ")}
                  </p>
                )}
              </div>
            ))}
          </div>
        )}

        {(eligibleRankings.length > 0 || result.rankings.some((r) => r.model == null)) && (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[840px] border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-[var(--border)] font-mono-num text-[10px] font-medium uppercase tracking-wider text-[var(--fg-muted)]">
                  <th className="py-2.5 pr-3">Rank</th>
                  <th className="py-2.5 pr-3">Model</th>
                  <th className="py-2.5 pr-3">Confirmed</th>
                  <th className="py-2.5 pr-3">Shared Perf.</th>
                  <th className="py-2.5 pr-3">Observed</th>
                  <th className="py-2.5 pr-3">Overall / Shared Ev.</th>
                  <th className="py-2.5 pr-3">Elig. / Perf. Conf.</th>
                  <th className="py-2.5 pr-3">Best Use Case</th>
                  <th className="py-2.5">Main Gap / Weakness</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border)]/70">
                {(eligibleRankings.length > 0 ? eligibleRankings : result.rankings.filter((r) => r.model == null)).map((r) => (
                  <tr key={`${r.rank}-${r.input_name}`} className="align-top transition-colors hover:bg-[var(--surface-elevated)]/60">
                    <td className="py-3 pr-3 font-mono-num text-xs text-[var(--fg-muted)]">#{r.rank}</td>
                    <td className="py-3 pr-3 font-medium text-[var(--fg)]">
                      {r.model ? r.model.name : r.input_name}
                    </td>
                    <td className="py-3 pr-3 font-mono-num text-xs font-semibold text-[var(--accent-blue)]">
                      {(r.confirmed_satisfaction ?? r.match_score) != null
                        ? `${(r.confirmed_satisfaction ?? r.match_score)!.toFixed(1)}%`
                        : "Unverified"}
                    </td>
                    <td className="py-3 pr-3 font-mono-num text-xs text-[var(--fg)]">
                      {r.shared_metrics_performance != null
                        ? `${r.shared_metrics_performance.toFixed(1)}%`
                        : "—"}
                    </td>
                    <td className="py-3 pr-3 font-mono-num text-xs text-[var(--accent-violet)]">
                      {r.observed_compatibility != null
                        ? `${r.observed_compatibility.toFixed(1)}%`
                        : "—"}
                    </td>
                    <td className="py-3 pr-3 font-mono-num text-xs text-[var(--fg-muted)]">
                      {r.evidence_coverage.toFixed(0)}% / {(r.shared_evidence_coverage ?? 0).toFixed(0)}%
                    </td>
                    <td className="py-3 pr-3">
                      <div className="flex flex-wrap gap-1">
                        <span
                          title="Eligibility confidence"
                          className={cn(
                            "inline-block rounded-full border px-2 py-0.5 text-[10px] font-medium capitalize",
                            CONFIDENCE_STYLE[r.eligibility_confidence ?? r.confidence] ?? CONFIDENCE_STYLE.insufficient
                          )}
                        >
                          E: {r.eligibility_confidence ?? r.confidence}
                        </span>
                        <span
                          title="Performance confidence"
                          className={cn(
                            "inline-block rounded-full border px-2 py-0.5 text-[10px] font-medium capitalize",
                            CONFIDENCE_STYLE[r.performance_confidence ?? r.confidence] ?? CONFIDENCE_STYLE.insufficient
                          )}
                        >
                          P: {r.performance_confidence ?? r.confidence}
                        </span>
                      </div>
                    </td>
                    <td className="max-w-[170px] py-3 pr-3 text-xs text-[var(--fg-secondary)]">
                      {r.best_use_case}
                    </td>
                    <td className="max-w-[240px] py-3 text-xs text-[var(--fg-muted)]">
                      {r.main_weakness}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {needsVerificationRankings.length > 0 && (
          <div className="mt-4 rounded-xl border border-[var(--warning-border)] bg-[var(--warning-soft)]/60 p-4">
            <h3 className="mb-1.5 font-mono-num text-[11px] font-semibold uppercase tracking-wider text-[var(--warning)]">
              Models Needing Verification ({needsVerificationRankings.length})
            </h3>
            <p className="mb-3 text-xs text-[var(--fg-secondary)]">
              No mandatory requirement failed, but one or more mandatory specifications are UNKNOWN and cannot be treated as satisfied.
            </p>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[560px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--warning-border)] font-mono-num text-[10px] uppercase tracking-wider text-[var(--fg-muted)]">
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 pr-3">Status</th>
                    <th className="py-2 pr-3">Elig. Conf.</th>
                    <th className="py-2">Unverified Mandatory Constraints</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--warning-border)]/50">
                  {needsVerificationRankings.map((r) => (
                    <tr key={r.input_name}>
                      <td className="py-2.5 pr-3 font-medium text-[var(--fg)]">{r.model?.name ?? r.input_name}</td>
                      <td className="py-2.5 pr-3">
                        <span className="rounded-full border border-[var(--warning-border)] bg-[var(--warning-soft)] px-2 py-0.5 text-[10px] font-medium text-[var(--warning)]">
                          Needs Verification
                        </span>
                      </td>
                      <td className="py-2.5 pr-3 capitalize text-[var(--fg-muted)]">
                        {r.eligibility_confidence ?? r.confidence}
                      </td>
                      <td className="py-2.5 text-[var(--fg-secondary)]">
                        {(r.unknown_constraints ?? []).map((c) => c.requirement).join("; ") || r.eligibility_note}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {ineligibleRankings.length > 0 && (
          <div className="mt-4 rounded-xl border border-[var(--danger-border)] bg-[var(--danger-soft)]/50 p-4">
            <h3 className="mb-1.5 font-mono-num text-[11px] font-semibold uppercase tracking-wider text-[var(--danger)]">
              Excluded / Ineligible Models ({ineligibleRankings.length})
            </h3>
            <p className="mb-3 text-xs text-[var(--fg-secondary)]">
              Excluded from performance ranking because mandatory or prohibited requirements failed (shown as Ineligible / N/A rather than 0%).
            </p>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[600px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--danger-border)] font-mono-num text-[10px] uppercase tracking-wider text-[var(--fg-muted)]">
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 pr-3">Status</th>
                    <th className="py-2 pr-3">Task Score</th>
                    <th className="py-2 pr-3">Elig. Conf.</th>
                    <th className="py-2">Exclusion Reason</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--danger-border)]/50">
                  {ineligibleRankings.map((r) => (
                    <tr key={r.input_name}>
                      <td className="py-2.5 pr-3 font-medium text-[var(--fg)]">{r.model?.name ?? r.input_name}</td>
                      <td className="py-2.5 pr-3">
                        <span className="rounded-full border border-[var(--danger-border)] bg-[var(--danger-soft)] px-2 py-0.5 text-[10px] font-medium text-[var(--danger)]">
                          Ineligible
                        </span>
                      </td>
                      <td className="py-2.5 pr-3 font-mono-num italic text-[var(--fg-muted)]">N/A</td>
                      <td className="py-2.5 pr-3 capitalize text-[var(--fg-muted)]">
                        {r.eligibility_confidence ?? r.confidence}
                      </td>
                      <td className="py-2.5 text-[var(--fg-secondary)]">
                        {r.mandatory_failures.join("; ") || r.main_weakness}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      {/* SECTION 3: VISUAL COMPARISON (Reference Trace-Lane Timeline + Hatched Unverified Bars) */}
      {(chartData.length >= 2 || hasAnyCriterionScore) && (
        <section className="print-break-inside-avoid rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5 sm:p-6">
          <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-[var(--fg)]">3. Visual Comparison</h2>
              <p className="mt-0.5 text-xs text-[var(--fg-muted)]">
                Verified metrics across eligible models on a 0–100 scale. Hatched lanes indicate unverified or missing benchmarks.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-[var(--fg-muted)]">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-[2px] bg-[var(--accent-blue)]" /> Confirmed
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-[2px] bg-[var(--accent-violet)]" /> Observed
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="bar-hatched h-2.5 w-3.5 rounded-[2px]" /> Unverified
              </span>
            </div>
          </div>

          {chartData.length >= 2 && (
            <div className="mb-6 rounded-xl border border-[var(--border)] bg-[var(--surface-well)] p-3 pt-4 sm:p-4">
              <div className="h-60 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={chartData}
                    layout="vertical"
                    margin={{ top: 4, right: 20, left: 12, bottom: 4 }}
                  >
                    <CartesianGrid strokeDasharray="2 3" stroke="var(--border)" horizontal={false} />
                    <XAxis
                      type="number"
                      domain={[0, 100]}
                      ticks={[0, 25, 50, 75, 100]}
                      tick={{ fontSize: 11, fill: "var(--fg-muted)" }}
                      axisLine={{ stroke: "var(--border)" }}
                      tickLine={false}
                    />
                    <YAxis
                      type="category"
                      dataKey="name"
                      width={165}
                      tick={{ fontSize: 12, fill: "var(--fg)" }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      cursor={{ fill: "rgba(255,255,255,0.03)" }}
                      contentStyle={{
                        background: "var(--surface-elevated)",
                        borderColor: "var(--border-strong)",
                        borderRadius: 10,
                        fontSize: 12,
                        color: "var(--fg)",
                        boxShadow: "0 12px 32px rgba(0,0,0,0.45)",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11, color: "var(--fg-muted)" }} />
                    <Bar
                      dataKey="confirmed"
                      name="Confirmed Satisfaction (%)"
                      fill="#6aa3f5"
                      radius={[0, 4, 4, 0]}
                      isAnimationActive={false}
                    />
                    <Bar
                      dataKey="observed"
                      name="Observed Compatibility (%)"
                      fill="#b0a3f5"
                      radius={[0, 4, 4, 0]}
                      isAnimationActive={false}
                    />
                    <Bar
                      dataKey="coverage"
                      name="Evidence Coverage (%)"
                      fill="#4b4b4b"
                      radius={[0, 4, 4, 0]}
                      isAnimationActive={false}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* Trace-lane criterion breakdown */}
          <div className="space-y-3 rounded-xl border border-[var(--border)] bg-[var(--surface-well)] p-4">
            {activeCriteria.map(([critKey, weight]) => {
              const rows = eligibleRankings;
              if (rows.length === 0) return null;
              return (
                <div key={critKey} className="space-y-1.5 border-b border-[var(--border)]/60 pb-3 last:border-b-0 last:pb-0">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-[var(--fg)]">{formatCriterionLabel(critKey)}</span>
                    <span className="font-mono-num text-[11px] text-[var(--fg-muted)]">
                      weight {weight.toFixed(1)}%
                    </span>
                  </div>
                  <div className="space-y-1.5">
                    {rows.map((r, idx) => {
                      const val = r.criterion_scores[critKey];
                      const evType = r.criterion_evidence?.[critKey] ?? "unverified";
                      const badge = EVIDENCE_BADGE[evType];
                      const note = r.criterion_notes?.[critKey];
                      return (
                        <div
                          key={r.input_name}
                          title={note}
                          className="grid grid-cols-[128px_1fr_auto_44px] items-center gap-3 text-xs sm:grid-cols-[165px_1fr_auto_46px]"
                        >
                          <span className="truncate text-[var(--fg-secondary)]">{r.model?.name}</span>
                          {val != null ? (
                            <div className="h-3 overflow-hidden rounded-[4px] bg-[var(--tile-empty)]">
                              <div
                                className="h-full rounded-[4px]"
                                style={{
                                  width: `${Math.max(val > 0 ? 2 : 0, Math.min(100, val))}%`,
                                  backgroundColor: TELEMETRY_COLORS[idx % TELEMETRY_COLORS.length],
                                }}
                              />
                            </div>
                          ) : (
                            <div className="bar-hatched flex h-3 items-center rounded-[4px] px-2">
                              <span className="truncate font-mono-num text-[9px] text-[var(--fg-muted)]">
                                {evType === "capability_only_unbenchmarked"
                                  ? "supported · unbenchmarked"
                                  : evType === "unsupported_ineligible"
                                    ? "n/a (ineligible)"
                                    : "unverified"}
                              </span>
                            </div>
                          )}
                          <span className="hidden sm:inline-flex">
                            {badge ? (
                              <span className={cn("rounded border px-1.5 py-0.5 text-[10px] font-medium", badge.cls)}>
                                {badge.label}
                              </span>
                            ) : null}
                          </span>
                          <span className="text-right font-mono-num text-xs text-[var(--fg)]">
                            {val != null ? val.toFixed(1) : evType === "unsupported_ineligible" ? "N/A" : "—"}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* SECTION 4: DETAILED COMPARISON TABLE */}
      <section className="overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--surface)]">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border)] px-5 py-4 sm:px-6">
          <div>
            <h2 className="text-base font-semibold text-[var(--fg)]">4. Detailed Comparison Table</h2>
            <p className="mt-0.5 text-xs text-[var(--fg-muted)]">
              Emerald cells highlight the best verified value when at least 2 models report comparable data.
            </p>
          </div>
          <label className="no-print flex cursor-pointer items-center gap-2 rounded-lg border border-[var(--border)] bg-[var(--surface-elevated)] px-2.5 py-1.5 text-xs font-medium text-[var(--fg-secondary)]">
            <input
              type="checkbox"
              checked={diffOnly}
              onChange={(e) => setDiffOnly(e.target.checked)}
              className="h-3.5 w-3.5 rounded accent-[var(--accent-blue)]"
            />
            Show differences only
          </label>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-[var(--border-strong)] bg-[var(--surface)]">
                <th className="sticky left-0 top-13 z-20 min-w-[210px] border-r border-[var(--border)] bg-[var(--surface)] px-4 py-3 font-mono-num text-[10px] font-medium uppercase tracking-wider text-[var(--fg-muted)]">
                  Specification
                </th>
                {identified.map((item) => (
                  <th
                    key={item.input_name}
                    className="sticky top-13 z-10 min-w-[210px] bg-[var(--surface)] px-4 py-3 align-top"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="text-xs font-semibold text-[var(--fg)]">
                          {item.model ? item.model.name : item.input_name}
                        </div>
                        <div className="mt-0.5 font-mono-num text-[10px] font-normal text-[var(--fg-muted)]">
                          {item.model ? `${item.model.developer ?? "Unknown"} · ${item.model.canonical_id}` : "Unverified"}
                        </div>
                      </div>
                      {modelsInput.length > 2 && (
                        <button
                          type="button"
                          onClick={() => onRemoveModel(item.input_name)}
                          aria-label={`Remove ${item.input_name}`}
                          className="no-print rounded p-0.5 text-[var(--fg-muted)] hover:bg-[var(--surface-muted)] hover:text-[var(--danger)]"
                        >
                          <X className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </div>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {result.comparison_sections.map((section) => {
                const visibleRows = diffOnly ? section.rows.filter((r) => r.is_different) : section.rows;
                if (visibleRows.length === 0) return null;
                const isClosed = Boolean(collapsed[section.id]);
                return (
                  <SectionBlock
                    key={section.id}
                    title={section.title}
                    count={visibleRows.length}
                    colSpan={identified.length + 1}
                    isClosed={isClosed}
                    onToggle={() => toggleSection(section.id)}
                    rows={visibleRows}
                  />
                );
              })}
            </tbody>
          </table>
        </div>

        {allSources.length > 0 && (
          <div className="border-t border-[var(--border)] bg-[var(--surface-well)]/60 px-5 py-3.5 sm:px-6">
            <h3 className="mb-1.5 font-mono-num text-[10px] font-medium uppercase tracking-wider text-[var(--fg-muted)]">
              Verified sources
            </h3>
            <div className="flex flex-wrap gap-x-4 gap-y-1.5 text-xs">
              {allSources.map((s) => (
                <a
                  key={s.url}
                  href={s.url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-[var(--accent-blue)] hover:underline"
                >
                  {s.title} <ExternalLink className="h-3 w-3" />
                </a>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* SECTION 5: WHY THIS MODEL? + INTERACTIVE CHIPS */}
      <section className="print-break-inside-avoid rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5 sm:p-6">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-semibold text-[var(--fg)]">5. Why This Model?</h2>
          {isRecalculating && (
            <span className="inline-flex items-center gap-1.5 font-mono-num text-[11px] text-[var(--accent-blue)]">
              <RefreshCw className="h-3.5 w-3.5 animate-spin" />
              Recalculating...
            </span>
          )}
        </div>

        {result.analyzed_requirements.tags.length > 0 && (
          <div className="mb-5">
            <p className="mb-2 text-xs text-[var(--fg-muted)]">
              Interpreted requirements — click a chip to cycle priority (Preferred → High → Must have → Excluded) and recalculate:
            </p>
            <div className="flex flex-wrap gap-1.5">
              {result.analyzed_requirements.tags.map((tag) => (
                <span
                  key={tag.key}
                  title={tag.source_phrase ? `Matched phrase: "${tag.source_phrase}"` : undefined}
                  className={cn(
                    "inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-[11px] font-medium",
                    tag.priority === "must_have"
                      ? "border-[var(--accent-blue-border)] bg-[var(--accent-blue-soft)] text-[var(--accent-blue)]"
                      : tag.priority === "excluded"
                        ? "border-[var(--danger-border)] bg-[var(--danger-soft)] text-[var(--danger)] line-through"
                        : tag.priority === "high"
                          ? "border-[var(--success-border)] bg-[var(--success-soft)] text-[var(--success)]"
                          : "border-[var(--border)] bg-[var(--surface-elevated)] text-[var(--fg-secondary)]"
                  )}
                >
                  <button
                    type="button"
                    onClick={() => cycleTagPriority(tag.key)}
                    title="Click to change priority"
                    className="inline-flex items-center gap-1"
                  >
                    <span>{tag.label}</span>
                    <span className="font-mono-num text-[10px] opacity-75">
                      ({tag.state
                        ? tag.state.replace("_", " ")
                        : tag.disposition && tag.disposition !== tag.priority
                          ? tag.disposition.replace("_", " ")
                          : PRIORITY_LABEL[tag.priority]})
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => removeTag(tag.key)}
                    aria-label={`Remove ${tag.label}`}
                    className="no-print ml-0.5 rounded p-0.5 opacity-60 hover:opacity-100"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </span>
              ))}
            </div>
          </div>
        )}

        <div className="space-y-3 text-sm">
          <p className="leading-relaxed text-[var(--fg-secondary)]">{result.recommendation_summary}</p>
          {result.rankings.slice(1).some((r) => r.why_lower) && (
            <div className="space-y-2 rounded-xl border border-[var(--border)] bg-[var(--surface-well)] p-4">
              <h3 className="font-mono-num text-[10px] font-medium uppercase tracking-wider text-[var(--fg-muted)]">
                Why other models ranked lower
              </h3>
              <ul className="divide-y divide-[var(--border)]/60 text-xs text-[var(--fg-secondary)]">
                {result.rankings.slice(1).map((r) =>
                  r.why_lower ? (
                    <li key={r.input_name} className="py-2 first:pt-0 last:pb-0">
                      <strong className="text-[var(--fg)]">{r.model ? r.model.name : r.input_name}:</strong>{" "}
                      {r.why_lower}
                    </li>
                  ) : null
                )}
              </ul>
            </div>
          )}
          {rec && rec.unverified_requirements.length > 0 && (
            <p className="text-xs text-[var(--fg-muted)]">
              <strong className="text-[var(--fg-secondary)]">Unverified requirements for {rec.model?.name}:</strong>{" "}
              {rec.unverified_requirements.join(", ")}.
            </p>
          )}
        </div>
      </section>

      {/* SECTION 6: ALTERNATIVE WINNERS */}
      {result.alternative_winners.length > 0 && (
        <section className="print-break-inside-avoid rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5 sm:p-6">
          <h2 className="mb-4 text-base font-semibold text-[var(--fg)]">6. Alternative Winners</h2>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {result.alternative_winners.map((w) => (
              <div
                key={w.category}
                className="rounded-xl border border-[var(--border)] bg-[var(--surface-well)] p-4 transition-colors hover:border-[var(--border-strong)]"
              >
                <div className="flex items-center gap-1.5 font-mono-num text-[10px] font-medium uppercase tracking-wider text-[var(--accent-teal)]">
                  <Sparkles className="h-3 w-3" />
                  <span>{w.label}</span>
                </div>
                <div className="mt-1.5 text-sm font-semibold text-[var(--fg)]">
                  {w.model_name}
                </div>
                <div className="mt-1 text-xs leading-relaxed text-[var(--fg-muted)]">{w.reason}</div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* EXPANDABLE AUDIT DRAWER: How was this recommendation calculated? */}
      <section className="print-break-inside-avoid overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--surface)]">
        <button
          type="button"
          onClick={() => setShowCalcDrawer((o) => !o)}
          className="flex w-full items-center justify-between px-5 py-4 text-left text-sm font-semibold text-[var(--fg)] transition-colors hover:bg-[var(--surface-elevated)]/60 sm:px-6"
        >
          <span className="flex items-center gap-2">
            {showCalcDrawer ? <ChevronDown className="h-4 w-4 text-[var(--fg-muted)]" /> : <ChevronRight className="h-4 w-4 text-[var(--fg-muted)]" />}
            How was this recommendation calculated?
          </span>
          <span className="font-mono-num text-[11px] font-normal text-[var(--fg-muted)]">
            {showCalcDrawer ? "hide trace" : "structured reqs · weights · math"}
          </span>
        </button>

        {showCalcDrawer && (
          <div className="space-y-4 border-t border-[var(--border)] bg-[var(--surface-well)] p-5 text-xs sm:p-6">
            {result.analyzed_requirements.structured_requirements &&
              result.analyzed_requirements.structured_requirements.length > 0 && (
                <div>
                  <h3 className="mb-2 font-mono-num text-[10px] font-medium uppercase tracking-wider text-[var(--fg-muted)]">
                    Extracted structured requirements
                  </h3>
                  <div className="overflow-x-auto rounded-lg border border-[var(--border)] bg-[var(--surface)]">
                    <table className="w-full min-w-[540px] border-collapse text-left">
                      <thead>
                        <tr className="border-b border-[var(--border)] font-mono-num text-[10px] uppercase tracking-wider text-[var(--fg-muted)]">
                          <th className="px-3 py-2">Field</th>
                          <th className="px-3 py-2">Constraint</th>
                          <th className="px-3 py-2">State</th>
                          <th className="px-3 py-2">Original text</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--border)]/60">
                        {result.analyzed_requirements.structured_requirements.map((sr, i) => (
                          <tr key={`${sr.field}-${i}`}>
                            <td className="px-3 py-2 font-mono-num font-medium text-[var(--fg)]">{sr.field}</td>
                            <td className="px-3 py-2 font-mono-num text-[var(--accent-blue)]">
                              {sr.operator} {JSON.stringify(sr.value)} {sr.unit !== "boolean" ? sr.unit : ""}
                            </td>
                            <td className="px-3 py-2 capitalize text-[var(--fg-secondary)]">{sr.priority.replace("_", " ")}</td>
                            <td className="px-3 py-2 italic text-[var(--fg-muted)]">{sr.original_text}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

            <div className="grid gap-3 md:grid-cols-2">
              <div className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-3.5">
                <h3 className="mb-2 font-mono-num text-[10px] font-medium uppercase tracking-wider text-[var(--fg-muted)]">
                  Final scoring weights ({Object.values(result.weights_used).reduce((a, b) => a + b, 0).toFixed(1)}%)
                </h3>
                {activeCriteria.length > 0 ? (
                  <div className="flex flex-wrap gap-1.5">
                    {activeCriteria.map(([k, w]) => (
                      <span key={k} className="rounded border border-[var(--border)] bg-[var(--surface-well)] px-2 py-0.5 font-mono-num text-[11px] text-[var(--fg-secondary)]">
                        {formatCriterionLabel(k)}: <strong className="text-[var(--fg)]">{w.toFixed(1)}%</strong>
                      </span>
                    ))}
                  </div>
                ) : (
                  <p className="text-[var(--fg-muted)]">None (mandatory eligibility gates only — no performance weights invented).</p>
                )}
              </div>
              <div className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-3.5">
                <h3 className="mb-2 font-mono-num text-[10px] font-medium uppercase tracking-wider text-[var(--fg-muted)]">
                  Excluded / irrelevant criteria
                </h3>
                <p className="text-[var(--fg-secondary)]">
                  {Array.isArray((result.analyzed_requirements.constraints as Record<string, unknown>)?.excluded) &&
                  ((result.analyzed_requirements.constraints as Record<string, unknown>).excluded as string[]).length > 0
                    ? ((result.analyzed_requirements.constraints as Record<string, unknown>).excluded as string[]).join(", ")
                    : "None explicitly excluded."}
                </p>
              </div>
            </div>

            {result.rankings.filter((r) => r.model).map((r) => (
              <div key={`calc-${r.input_name}`} className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-3.5">
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2 font-medium text-[var(--fg)]">
                  <span>
                    {r.model!.name}{" "}
                    <span className="font-mono-num text-[11px] font-normal text-[var(--fg-muted)]">
                      ({r.eligibility_status ?? (r.eligible ? "eligible" : "ineligible")})
                    </span>
                  </span>
                  {r.possible_satisfaction_range && (
                    <span className="font-mono-num text-[11px] font-normal text-[var(--fg-muted)]" title={r.possible_satisfaction_range.label}>
                      range {r.possible_satisfaction_range.min_pct.toFixed(1)}%–{r.possible_satisfaction_range.max_pct.toFixed(1)}% (not a statistical CI)
                    </span>
                  )}
                </div>
                {r.constraint_checks && r.constraint_checks.length > 0 && (
                  <div className="mb-2 flex flex-wrap gap-1.5">
                    {r.constraint_checks.map((c, idx) => (
                      <span
                        key={`${c.field}-${idx}`}
                        className={cn(
                          "rounded border px-1.5 py-0.5 font-mono-num text-[10px] font-medium",
                          c.status === "PASS"
                            ? "border-[var(--success-border)] bg-[var(--success-soft)] text-[var(--success)]"
                            : c.status === "FAIL"
                              ? "border-[var(--danger-border)] bg-[var(--danger-soft)] text-[var(--danger)]"
                              : "border-[var(--warning-border)] bg-[var(--warning-soft)] text-[var(--warning)]"
                        )}
                      >
                        {c.status}: {c.requirement}
                      </span>
                    ))}
                  </div>
                )}
                {r.score_contributions && r.score_contributions.length > 0 && (
                  <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono-num text-[11px] text-[var(--fg-muted)]">
                    {r.score_contributions.map((c) => (
                      <span key={c.criterion}>
                        {formatCriterionLabel(c.criterion)}: {c.raw_score != null ? `${c.raw_score.toFixed(1)}` : "N/A"} × {c.weight.toFixed(1)}% × {c.evidence_multiplier} = <strong className="text-[var(--fg)]">+{c.contribution_to_confirmed.toFixed(2)}</strong>
                      </span>
                    ))}
                  </div>
                )}
              </div>
            ))}

            {allSources.length > 0 && (
              <p className="text-[11px] text-[var(--fg-muted)]">
                <strong className="text-[var(--fg-secondary)]">Sources:</strong>{" "}
                {allSources.map((s) => s.title).join(" · ")}
              </p>
            )}
          </div>
        )}
      </section>

      {/* SECTION 7: FINAL VERDICT */}
      <section className="print-break-inside-avoid rounded-xl border border-[var(--border-strong)] bg-[var(--surface)] p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-semibold text-[var(--fg)]">7. Final Verdict</h2>
          <span className="font-mono-num text-[10px] uppercase tracking-wider text-[var(--fg-muted)]">
            {new Date(result.generated_at).toLocaleString()}
          </span>
        </div>
        <p className="mt-2 text-sm leading-relaxed text-[var(--fg-secondary)]">{result.final_verdict}</p>
        <p className="mt-3 font-mono-num text-[11px] text-[var(--fg-muted)]">
          Deterministic evidence-based scoring · Feature flags are never treated as measured performance · Missing data is never guessed.
        </p>
      </section>
    </div>
  );
}

function renderCellValue(label: string, val: string) {
  if (label === "Hugging Face Repo" && val !== "Unknown" && /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(val)) {
    return (
      <a
        href={`https://huggingface.co/${val}`}
        target="_blank"
        rel="noreferrer"
        className="inline-flex items-center gap-1 font-mono-num text-[11px] text-[var(--accent-blue)] hover:underline"
      >
        {val} <ExternalLink className="h-3 w-3 shrink-0" />
      </a>
    );
  }
  return val;
}

function renderRowLabel(raw: string) {
  const compMatch = raw.match(/^(.*?)\s*\[(Comparable|Single model)\]$/);
  if (!compMatch) return raw;
  const [, name, tag] = compMatch;
  const isComp = tag === "Comparable";
  return (
    <div className="flex flex-col gap-1">
      <span>{name}</span>
      <span
        className={cn(
          "inline-flex w-fit rounded border px-1.5 py-0.5 font-mono-num text-[9px] font-medium",
          isComp
            ? "border-[var(--success-border)] bg-[var(--success-soft)] text-[var(--success)]"
            : "border-[var(--border-strong)] bg-[var(--surface-muted)] text-[var(--fg-muted)]"
        )}
      >
        {tag}
      </span>
    </div>
  );
}

function SectionBlock({
  title,
  count,
  colSpan,
  isClosed,
  onToggle,
  rows,
}: {
  title: string;
  count: number;
  colSpan: number;
  isClosed: boolean;
  onToggle: () => void;
  rows: { label: string; values: string[]; best_indices: number[]; is_different: boolean }[];
}) {
  return (
    <>
      <tr className="border-y border-[var(--border)] bg-[var(--surface-well)]">
        <td colSpan={colSpan} className="px-4 py-2">
          <button
            type="button"
            onClick={onToggle}
            className="flex w-full items-center justify-between text-left font-mono-num text-[11px] font-medium uppercase tracking-wider text-[var(--fg-secondary)] hover:text-[var(--fg)]"
          >
            <span className="flex items-center gap-1.5">
              {isClosed ? <ChevronRight className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
              {title}
            </span>
            <span className="text-[10px] font-normal text-[var(--fg-muted)]">
              {count} row{count === 1 ? "" : "s"}
            </span>
          </button>
        </td>
      </tr>
      {!isClosed &&
        rows.map((row, rIdx) => (
          <tr
            key={row.label}
            className={cn(
              "border-b border-[var(--border)]/60 transition-colors hover:bg-[var(--surface-elevated)]/60",
              rIdx % 2 === 1 ? "bg-[var(--surface-well)]/35" : ""
            )}
          >
            <td className="sticky left-0 z-10 border-r border-[var(--border)] bg-[var(--surface)] px-4 py-2.5 align-top text-xs font-medium text-[var(--fg-muted)]">
              {renderRowLabel(row.label)}
            </td>
            {row.values.map((val, idx) => {
              const isBest = row.best_indices.includes(idx);
              const low = val.toLowerCase();
              const isUnknown = low.includes("unknown") || low.includes("unavailable") || low === "none reported";
              const isNotSupported = low === "not supported";
              return (
                <td
                  key={idx}
                  className={cn(
                    "px-4 py-2.5 align-top font-mono-num text-[11px] leading-relaxed sm:text-xs",
                    isBest
                      ? "bg-[var(--success-soft)]/70 font-semibold text-[var(--success)]"
                      : isUnknown
                        ? "font-sans italic text-[var(--fg-muted)]"
                        : isNotSupported
                          ? "font-sans text-[var(--danger)]"
                          : "font-sans text-[var(--fg-secondary)]"
                  )}
                >
                  {renderCellValue(row.label, val)}
                </td>
              );
            })}
          </tr>
        ))}
    </>
  );
}
