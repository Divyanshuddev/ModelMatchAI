"""Idempotent seed script for ModelMatch AI."""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import selectinload

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database.session import SessionLocal  # noqa: E402
from app.models import (  # noqa: E402
    Benchmark,
    BenchmarkResult,
    Model,
    ModelAlias,
    ModelCapability,
    ModelPricing,
    ModelProviderLink,
    ModelSource,
    ModelVersion,
    Provider,
    VerificationHistory,
)


def norm(val: str) -> str:
    return " ".join(val.lower().strip().replace("_", "-").split())


def main() -> None:
    now = datetime.now(UTC)
    data: dict[str, Any] = json.loads((ROOT_DIR / "data" / "models_seed.json").read_text(encoding="utf-8"))

    with SessionLocal() as db:
        provs = {p.slug: p for p in db.scalars(select(Provider)).all()}
        for item in data["providers"]:
            p = provs.get(item["slug"])
            if p is None:
                p = Provider(slug=item["slug"])
                db.add(p)
                provs[item["slug"]] = p
            p.name = item["name"]
            p.website_url = item.get("website_url")
            p.is_local = item.get("is_local", False)

        benches = {b.slug: b for b in db.scalars(select(Benchmark)).all()}
        for item in data["benchmarks"]:
            b = benches.get(item["slug"])
            if b is None:
                b = Benchmark(slug=item["slug"])
                db.add(b)
                benches[item["slug"]] = b
            b.name = item["name"]
            b.category = item["category"]
            b.metric_unit = item.get("metric_unit", "%")
            b.higher_is_better = item.get("higher_is_better", True)
            b.official_url = item.get("official_url")
            b.description = item.get("description")
        db.flush()

        existing = {
            m.slug: m
            for m in db.scalars(
                select(Model).options(
                    selectinload(Model.aliases),
                    selectinload(Model.versions),
                    selectinload(Model.provider_links),
                    selectinload(Model.capabilities),
                    selectinload(Model.pricing_entries),
                    selectinload(Model.benchmark_results),
                    selectinload(Model.sources),
                )
            ).unique().all()
        }

        for rec in data["models"]:
            m = existing.get(rec["slug"])
            is_new = m is None
            if m is None:
                m = Model(slug=rec["slug"])
                db.add(m)
                existing[rec["slug"]] = m
            m.name = rec["name"]
            m.canonical_id = rec["canonical_id"]
            m.developer = rec.get("developer")
            m.family = rec.get("family")
            m.version = rec.get("version")
            m.license_name = rec.get("license_name")
            m.open_weight = rec.get("open_weight", "unknown")
            m.parameter_count_billions = rec.get("parameter_count_billions")
            m.parameter_count_label = rec.get("parameter_count_label")
            m.architecture = rec.get("architecture")
            m.context_window = rec.get("context_window")
            m.max_output_tokens = rec.get("max_output_tokens")
            m.input_modalities = rec.get("input_modalities", [])
            m.output_modalities = rec.get("output_modalities", [])
            m.local_available = rec.get("local_available", "unknown")
            m.quantization_options = rec.get("quantization_options", [])
            m.estimated_ram_gb = rec.get("estimated_ram_gb")
            m.estimated_vram_gb = rec.get("estimated_vram_gb")
            m.cpu_compatible = rec.get("cpu_compatible", "unknown")
            m.gpu_required = rec.get("gpu_required", "unknown")
            m.inference_engines = rec.get("inference_engines", [])
            m.limitations = rec.get("limitations", [])
            m.best_use_case = rec.get("best_use_case")
            m.description = rec.get("description")
            m.official_url = rec.get("official_url")
            m.source_origin = "curated_seed"
            m.verification_status = "verified" if rec.get("context_window") else "partial"
            m.last_verified_at = now
            m.cache_expires_at = now + timedelta(days=7)

            alias_set = set() if is_new else {a.normalized_alias for a in m.aliases}
            for al in rec.get("aliases", []):
                na = norm(al)
                if na not in alias_set:
                    m.aliases.append(ModelAlias(alias=al, normalized_alias=na, alias_type="common"))
                    alias_set.add(na)

            if m.version and (is_new or not any(v.version_label == m.version for v in m.versions)):
                m.versions.append(ModelVersion(version_label=m.version, is_latest=True))

            cap_map = {} if is_new else {c.capability_key: c for c in m.capabilities}
            for ck, cv in rec.get("capabilities", {}).items():
                if ck in cap_map:
                    cap_map[ck].status = cv
                else:
                    m.capabilities.append(ModelCapability(capability_key=ck, status=cv))

            plink_map = {} if is_new else {pl.provider_id: pl for pl in m.provider_links}
            for pl in rec.get("providers", []):
                p = provs.get(pl["slug"])
                if not p:
                    continue
                row = plink_map.get(p.id)
                if row is None:
                    row = ModelProviderLink(provider_id=p.id)
                    m.provider_links.append(row)
                    plink_map[p.id] = row
                row.provider_model_id = pl.get("id")
                row.supports_tool_calling = pl.get("tools", "unknown")
                row.supports_streaming = pl.get("streaming", "unknown")

            pr_map = {} if is_new else {p.provider_label: p for p in m.pricing_entries}
            for pr in rec.get("pricing", []):
                row = pr_map.get(pr["label"])
                if row is None:
                    row = ModelPricing(provider_label=pr["label"])
                    m.pricing_entries.append(row)
                    pr_map[pr["label"]] = row
                row.input_cost_per_m = pr.get("input")
                row.output_cost_per_m = pr.get("output")
                row.cached_input_cost_per_m = pr.get("cached")
                row.free_tier = pr.get("free_tier", False)
                row.source_url = pr.get("url")
                row.notes = pr.get("notes")

            b_map = {} if is_new else {(br.benchmark_id, br.source_type): br for br in m.benchmark_results}
            for b in rec.get("benchmarks", []):
                bobj = benches.get(b["slug"])
                if not bobj:
                    continue
                key = (bobj.id, b.get("source_type", "official_vendor"))
                if key not in b_map:
                    m.benchmark_results.append(
                        BenchmarkResult(
                            benchmark_id=bobj.id,
                            score=b["score"],
                            source_type=key[1],
                            eval_notes=b.get("eval_notes"),
                            test_date=date.fromisoformat(b["test_date"]) if b.get("test_date") else None,
                            source_url=b.get("url"),
                        )
                    )

            s_map = {} if is_new else {s.source_url: s for s in m.sources}
            for s in rec.get("sources", []):
                row = s_map.get(s["url"])
                if row is None:
                    m.sources.append(ModelSource(source_url=s["url"], source_type=s["type"], title=s["title"], last_checked_at=now))
                else:
                    row.last_checked_at = now

            db.add(VerificationHistory(model=m, checked_at=now, checked_by="seed", summary=f"Seeded {m.name}."))

        db.commit()
        print(f"Seeded {len(data['models'])} models, {len(data['providers'])} providers, {len(data['benchmarks'])} benchmarks.")


if __name__ == "__main__":
    main()
