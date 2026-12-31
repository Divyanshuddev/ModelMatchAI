import type {
  CompareResponse,
  ExtractedRequirement,
  RequirementAnalysis,
  ResolvedModel,
} from "@/types/api";

const API_PREFIX = "/api/v1";
const REQUEST_TIMEOUT_MS = 65_000; // Tolerates Render free-tier cold starts cleanly
const COLD_START_RETRY_DELAY_MS = 2_000;

/**
 * Resolve and normalize NEXT_PUBLIC_API_URL without duplicate /api/v1 prefixes.
 * Production builds NEVER fall back to localhost.
 */
export function resolveApiBaseUrl(rawUrl = process.env.NEXT_PUBLIC_API_URL): string {
  const cleaned = (rawUrl ?? "").trim().replace(/\/+$/, "");
  if (!cleaned) {
    if (process.env.NODE_ENV === "production") {
      throw new Error(
        "Missing NEXT_PUBLIC_API_URL environment variable. Configure it in Vercel project settings to point to your deployed Render backend."
      );
    }
    return `http://localhost:8000${API_PREFIX}`;
  }

  // Upgrade http -> https warning avoided; simply preserve explicit scheme and dedupe /api/v1
  if (cleaned.endsWith(API_PREFIX)) {
    return cleaned;
  }
  return `${cleaned}${API_PREFIX}`;
}

export interface ApiRequestOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
  retries?: number;
}

function linkAbortSignals(outer: AbortSignal | undefined, timeoutMs: number): {
  signal: AbortSignal;
  cleanup: () => void;
  didTimeout: () => boolean;
} {
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const onOuterAbort = () => controller.abort();
  if (outer) {
    if (outer.aborted) {
      controller.abort();
    } else {
      outer.addEventListener("abort", onOuterAbort, { once: true });
    }
  }

  return {
    signal: controller.signal,
    didTimeout: () => timedOut,
    cleanup: () => {
      clearTimeout(timer);
      if (outer) outer.removeEventListener("abort", onOuterAbort);
    },
  };
}

async function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  await new Promise<void>((resolve, reject) => {
    const id = setTimeout(() => {
      if (signal) signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(id);
      reject(new DOMException("Request cancelled", "AbortError"));
    };
    if (signal) {
      if (signal.aborted) {
        onAbort();
      } else {
        signal.addEventListener("abort", onAbort, { once: true });
      }
    }
  });
}

async function postJson<T>(
  path: string,
  body: unknown,
  options: ApiRequestOptions = {}
): Promise<T> {
  const apiBase = resolveApiBaseUrl();
  const maxRetries = options.retries ?? 1;
  const timeoutMs = options.timeoutMs ?? REQUEST_TIMEOUT_MS;
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;

  let lastError: Error | null = null;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    const { signal, cleanup, didTimeout } = linkAbortSignals(options.signal, timeoutMs);
    try {
      const res = await fetch(`${apiBase}${normalizedPath}`, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(body),
        signal,
      });

      if (res.ok) {
        return (await res.json()) as T;
      }

      // Retry transient cold-start / gateway responses once
      if ([502, 503, 504].includes(res.status) && attempt < maxRetries) {
        cleanup();
        await sleep(COLD_START_RETRY_DELAY_MS, options.signal);
        continue;
      }

      let msg = `Request failed (${res.status})`;
      try {
        const data = (await res.json()) as { detail?: string };
        if (data.detail) msg = data.detail;
      } catch {
        // keep default status message
      }
      throw new Error(msg);
    } catch (err) {
      if (options.signal?.aborted) {
        throw new Error("Request cancelled.");
      }
      if (didTimeout()) {
        lastError = new Error(
          "The backend is taking longer than expected (it may be waking up from a cold start). Please retry in a few seconds."
        );
      } else if (err instanceof TypeError) {
        lastError = new Error(
          "Unable to reach the comparison API. Check that the backend service is running and NEXT_PUBLIC_API_URL / CORS are configured."
        );
      } else if (err instanceof Error) {
        throw err;
      } else {
        lastError = new Error("Network error occurred.");
      }

      if (attempt < maxRetries) {
        cleanup();
        await sleep(COLD_START_RETRY_DELAY_MS, options.signal);
        continue;
      }
    } finally {
      cleanup();
    }
  }

  throw lastError ?? new Error("Unable to complete API request.");
}

export function analyzeRequirementsApi(
  text: string,
  options?: ApiRequestOptions
): Promise<RequirementAnalysis> {
  return postJson<RequirementAnalysis>("/requirements/analyze", { text }, options);
}

export function identifyModelsApi(
  models: string[],
  allowLiveLookup = true,
  options?: ApiRequestOptions
): Promise<ResolvedModel[]> {
  return postJson<ResolvedModel[]>(
    "/models/identify",
    {
      models,
      allow_live_lookup: allowLiveLookup,
    },
    options
  );
}

export function compareModelsApi(
  params: {
    requirements: string;
    models: string[];
    editable_tags?: ExtractedRequirement[];
    allow_live_lookup?: boolean;
  },
  options?: ApiRequestOptions
): Promise<CompareResponse> {
  return postJson<CompareResponse>(
    "/models/compare",
    {
      requirements: params.requirements,
      models: params.models,
      editable_tags: params.editable_tags,
      allow_live_lookup: params.allow_live_lookup ?? true,
    },
    options
  );
}
