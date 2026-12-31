import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import type { ModelData, RecentComparison } from "@/types/api";

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

export function normModelKey(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/_/g, "-")
    .replace(/\s+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "");
}

export function splitPastedModels(raw: string): string[] {
  return raw
    .split(/[\r\n,;]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

export function formatPricing(model?: ModelData | null): string {
  if (!model) return "Unknown";
  if (model.free_tier || (model.input_cost_per_m === 0 && model.output_cost_per_m === 0)) {
    return "$0 API (free/local)";
  }
  if (model.input_cost_per_m != null && model.output_cost_per_m != null) {
    return `$${model.input_cost_per_m} in / $${model.output_cost_per_m} out per 1M`;
  }
  return "Unknown";
}

export function formatCriterionLabel(key: string): string {
  const map: Record<string, string> = {
    coding: "Coding",
    debugging: "Debugging",
    reasoning: "Reasoning",
    math: "Mathematics",
    context: "Context Handling",
    tool_calling: "Tool Calling",
    cost_efficiency: "Cost Efficiency",
    local_execution: "Local Execution",
    vision: "Vision / Images",
    speed: "Response Speed",
  };
  return map[key] ?? key.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

const RECENT_KEY = "modelmatch_recent_comparisons_v1";

export function loadRecentComparisons(): RecentComparison[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(RECENT_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.slice(0, 6) : [];
  } catch {
    return [];
  }
}

export function saveRecentComparison(entry: Omit<RecentComparison, "id" | "createdAt">): void {
  if (typeof window === "undefined") return;
  try {
    const existing = loadRecentComparisons();
    const sig = entry.models.map(normModelKey).sort().join("|");
    const filtered = existing.filter((e) => e.models.map(normModelKey).sort().join("|") !== sig);
    const next: RecentComparison[] = [
      {
        ...entry,
        id: `${Date.now()}`,
        createdAt: new Date().toISOString(),
      },
      ...filtered,
    ].slice(0, 6);
    window.localStorage.setItem(RECENT_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage quota errors cleanly
  }
}

export function buildShareUrl(models: string[], tagKeys: string[]): string {
  if (typeof window === "undefined") return "";
  const url = new URL(window.location.href);
  url.search = "";
  url.searchParams.set("models", models.join(","));
  // Do NOT leak private free-text requirements in shared URLs by default; share interpreted tags only.
  if (tagKeys.length > 0) {
    url.searchParams.set("tags", tagKeys.join(","));
  }
  return url.toString();
}
