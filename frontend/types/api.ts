export type PriorityLevel = "must_have" | "high" | "preferred" | "excluded";
export type DispositionLevel =
  | "required"
  | "high"
  | "preferred"
  | "conditional"
  | "low"
  | "irrelevant"
  | "prohibited";

export type RequirementState =
  | "mandatory"
  | "high_priority"
  | "preferred"
  | "low_priority"
  | "irrelevant"
  | "prohibited"
  | "unspecified";

export interface ExtractedRequirement {
  key: string;
  label: string;
  category: string;
  priority: PriorityLevel;
  disposition?: DispositionLevel;
  state?: RequirementState;
  weight_multiplier?: number;
  source_phrase?: string | null;
  reason?: string | null;
}

export interface WorkloadProfile {
  name?: string;
  input_tokens_m?: number;
  cached_input_share?: number;
  output_tokens_m?: number;
  rationale?: string;
}

export interface StructuredRequirement {
  field: string;
  operator: string;
  value: unknown;
  unit: string;
  priority: RequirementState;
  category: string;
  original_text: string;
  confidence: number;
  source: "explicit" | "inferred" | "llm_validated";
}

export interface ConstraintCheck {
  field: string;
  requirement: string;
  operator: string;
  required_value: unknown;
  actual_value: unknown;
  difference?: string | null;
  status: "PASS" | "FAIL" | "UNKNOWN";
  source?: string | null;
  reason?: string | null;
}

export interface RequirementAnalysis {
  original_text: string;
  use_cases: string[];
  tags: ExtractedRequirement[];
  structured_requirements?: StructuredRequirement[];
  requirement_states?: Record<string, RequirementState>;
  exclusive_focus?: boolean;
  all_mandatory?: boolean;
  interpretation_confidence?: number;
  dynamic_weights: Record<string, number>;
  constraints: Record<string, unknown>;
  detected_ram_gb?: number | null;
  requires_local: boolean;
  requires_free_only: boolean;
  requires_low_cost: boolean;
  requires_vision: boolean;
  requires_tool_calling: boolean;
  requires_long_context: boolean;
  requires_math_reasoning: boolean;
  requires_speed: boolean;
  primary_criteria?: string[];
  workload_profile?: WorkloadProfile;
  detected_preferences?: Record<string, unknown>;
  conflicting_notes: string[];
  mode: "deterministic" | "deterministic_plus_llm";
}

export interface ModelProviderInfo {
  slug: string;
  name: string;
  provider_model_id: string | null;
  supports_tool_calling: string;
  supports_streaming: string;
  is_local: boolean;
}

export interface ModelBenchmarkInfo {
  name: string;
  slug?: string;
  category: string;
  score: number;
  unit: string;
  source_type: string;
  eval_notes?: string | null;
  test_date?: string | null;
  source_url?: string | null;
}

export interface ModelSourceInfo {
  url: string;
  type: string;
  title: string;
  last_checked_at?: string | null;
}

export interface PricingOverrideInfo {
  utc_days?: string[];
  utc_start?: number | null;
  utc_end?: number | null;
  input_cost_per_m?: number | null;
  output_cost_per_m?: number | null;
  cached_input_cost_per_m?: number | null;
}

export interface ModelData {
  slug: string;
  name: string;
  canonical_id: string;
  developer?: string | null;
  family?: string | null;
  release_date?: string | null;
  version?: string | null;
  license_name?: string | null;
  open_weight: string;
  parameter_count_billions?: number | null;
  parameter_count_label?: string | null;
  architecture?: string | null;
  tokenizer?: string | null;
  knowledge_cutoff?: string | null;
  hugging_face_id?: string | null;
  reasoning_config?: Record<string, unknown>;
  context_window?: number | null;
  max_output_tokens?: number | null;
  input_modalities: string[];
  output_modalities: string[];
  local_available: string;
  quantization_options: string[];
  estimated_ram_gb?: number | null;
  estimated_vram_gb?: number | null;
  cpu_compatible: string;
  gpu_required: string;
  inference_engines: string[];
  measured_tokens_per_sec?: number | null;
  capabilities: Record<string, string>;
  input_cost_per_m?: number | null;
  output_cost_per_m?: number | null;
  cached_input_cost_per_m?: number | null;
  pricing_overrides?: PricingOverrideInfo[];
  pricing_type?: string;
  field_evidence?: Record<string, Record<string, unknown>>;
  stale_data?: boolean;
  free_tier: boolean;
  providers: ModelProviderInfo[];
  benchmarks: ModelBenchmarkInfo[];
  sources: ModelSourceInfo[];
  limitations: string[];
  best_use_case?: string | null;
  description?: string | null;
  official_url?: string | null;
  source_origin: string;
  verification_status: string;
  last_verified_at?: string | null;
}

export interface ModelCandidate {
  slug: string;
  name: string;
  canonical_id: string;
  developer?: string | null;
  score: number;
}

export interface ResolvedModel {
  input_name: string;
  normalized_name: string;
  status: "identified" | "ambiguous" | "insufficient_info";
  model?: ModelData | null;
  candidates: ModelCandidate[];
  notice?: string | null;
}

export interface ScoreContribution {
  criterion: string;
  weight: number;
  evidence_type: string;
  evidence_multiplier: number;
  effective_evidence_weight: number;
  raw_score?: number | null;
  contribution_to_confirmed: number;
  note: string;
}

export interface RankedModel {
  rank: number;
  input_name: string;
  resolved_status: string;
  model?: ModelData | null;
  match_score?: number | null;
  observed_compatibility?: number | null;
  confirmed_satisfaction?: number | null;
  evidence_coverage: number;
  overall_evidence_coverage?: number;
  shared_evidence_coverage?: number;
  shared_metrics_performance?: number | null;
  missing_primary_evidence?: string[];
  confidence: "high" | "medium" | "low" | "insufficient";
  eligibility_confidence?: "high" | "medium" | "low" | "insufficient";
  performance_confidence?: "high" | "medium" | "low" | "insufficient";
  eligibility_status?: "eligible" | "needs_verification" | "ineligible";
  eligible?: boolean;
  eligibility_note?: string | null;
  constraint_checks?: ConstraintCheck[];
  failed_constraints?: ConstraintCheck[];
  unknown_constraints?: ConstraintCheck[];
  possible_satisfaction_range?: { min_pct: number; max_pct: number; label: string } | null;
  criterion_scores: Record<string, number | null>;
  criterion_evidence?: Record<string, string>;
  criterion_notes?: Record<string, string>;
  score_contributions?: ScoreContribution[];
  benchmark_mappings?: Record<string, Record<string, unknown>[]>;
  indirect_evidence_notes?: string[];
  calculation_breakdown?: Record<string, unknown>;
  effective_cost_per_workload?: number | null;
  cost_per_1m_equivalent?: number | null;
  offpeak_cost_per_workload?: number | null;
  cost_calculation_notes?: string | null;
  advantages: string[];
  limitations: string[];
  unverified_requirements: string[];
  unverified_primary_requirements?: string[];
  mandatory_failures: string[];
  best_use_case: string;
  main_weakness: string;
  why_lower?: string | null;
}

export interface ComparisonRow {
  label: string;
  values: string[];
  best_indices: number[];
  is_different: boolean;
}

export interface ComparisonSection {
  id: string;
  title: string;
  rows: ComparisonRow[];
}

export interface AlternativeWinner {
  category: string;
  label: string;
  model_name: string;
  reason: string;
}

export interface CompareResponse {
  analyzed_requirements: RequirementAnalysis;
  identified_models: ResolvedModel[];
  rankings: RankedModel[];
  recommended?: RankedModel | null;
  recommendation_status?: "definitive" | "provisional" | "single_eligible" | "insufficient" | "insufficient_evidence";
  result_state?:
    | "multiple_eligible"
    | "single_eligible"
    | "zero_eligible"
    | "insufficient_verification"
    | "insufficient_performance_evidence"
    | "conflicting_requirements"
    | "unknown_model";
  only_eligible_model?: boolean;
  eligible_count?: number;
  needs_verification_count?: number;
  ineligible_count?: number;
  failed_requirement_details?: {
    model_name: string;
    canonical_id: string;
    requirement: string;
    required_value: unknown;
    actual_value: unknown;
    difference?: string | null;
    source?: string | null;
  }[];
  explanation_details?: Record<string, unknown>;
  evidence_gate_triggered?: boolean;
  evidence_gate_message?: string | null;
  recommended_benchmarks?: string[];
  recommendation_summary: string;
  final_verdict: string;
  alternative_winners: AlternativeWinner[];
  comparison_sections: ComparisonSection[];
  weights_used: Record<string, number>;
  comparable_benchmarks?: string[];
  scoring_methodology?: Record<string, unknown>;
  duplicates_removed: string[];
  insufficient_evidence_warning?: string | null;
  progress_steps: string[];
  generated_at: string;
}

export interface RecentComparison {
  id: string;
  models: string[];
  useCases: string[];
  recommendedName: string | null;
  createdAt: string;
}
