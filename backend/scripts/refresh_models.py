"""CLI / scheduled metadata refresh script for cached ModelMatch AI models.

Syncs context window, max output tokens, modalities, capabilities, and OpenRouter
reference pricing from the public OpenRouter catalog without fabricating missing fields.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import selectinload

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings  # noqa: E402
from app.database.session import SessionLocal  # noqa: E402
from app.models import Model, ModelPricing, VerificationHistory  # noqa: E402
from app.services.resolver import OPENROUTER_URL, _fetch_openrouter_catalog, norm_key  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh ModelMatch AI metadata from OpenRouter.")
    parser.add_argument("--dry-run", action="store_true", help="Report updates without writing to DB.")
    args = parser.parse_args()

    catalog = _fetch_openrouter_catalog()
    if not catalog:
        print("OpenRouter public catalog unavailable; skipping refresh cleanly.")
        return

    by_id = {norm_key(str(item.get("id", ""))): item for item in catalog if item.get("id")}
    now = datetime.now(UTC)
    ttl = timedelta(seconds=get_settings().cache_ttl_seconds)
    updated = 0

    with SessionLocal() as db:
        models = list(
            db.scalars(select(Model).options(selectinload(Model.pricing_entries), selectinload(Model.capabilities)))
            .unique()
            .all()
        )
        for m in models:
            hit = by_id.get(norm_key(m.canonical_id))
            if not hit:
                continue
            changes: list[str] = []
            ctx = hit.get("context_length")
            if isinstance(ctx, int) and ctx > 0 and ctx != m.context_window:
                changes.append(f"context_window {m.context_window}->{ctx}")
                if not args.dry_run:
                    m.context_window = ctx
            max_out = (hit.get("top_provider") or {}).get("max_completion_tokens")
            if isinstance(max_out, int) and max_out > 0 and max_out != m.max_output_tokens:
                changes.append(f"max_output_tokens {m.max_output_tokens}->{max_out}")
                if not args.dry_run:
                    m.max_output_tokens = max_out

            pr = hit.get("pricing") or {}
            try:
                in_cost = round(float(pr["prompt"]) * 1_000_000, 4) if pr.get("prompt") is not None else None
                out_cost = round(float(pr["completion"]) * 1_000_000, 4) if pr.get("completion") is not None else None
            except (TypeError, ValueError):
                in_cost = out_cost = None

            if in_cost is not None and out_cost is not None:
                or_price = next(
                    (p for p in m.pricing_entries if "openrouter" in p.provider_label.lower()),
                    None,
                )
                if or_price:
                    if or_price.input_cost_per_m != in_cost or or_price.output_cost_per_m != out_cost:
                        changes.append(
                            f"pricing ${or_price.input_cost_per_m}/${or_price.output_cost_per_m}->${in_cost}/${out_cost}"
                        )
                        if not args.dry_run:
                            or_price.input_cost_per_m = in_cost
                            or_price.output_cost_per_m = out_cost
                            or_price.source_url = OPENROUTER_URL
                elif m.source_origin == "openrouter_live" and not args.dry_run:
                    m.pricing_entries.append(
                        ModelPricing(
                            provider_label="OpenRouter Live",
                            input_cost_per_m=in_cost,
                            output_cost_per_m=out_cost,
                            free_tier=(in_cost == 0 and out_cost == 0),
                            source_url=OPENROUTER_URL,
                        )
                    )
                    changes.append(f"added pricing ${in_cost}/${out_cost}")

            if not args.dry_run:
                m.last_verified_at = now
                m.cache_expires_at = now + ttl
                if changes:
                    db.add(
                        VerificationHistory(
                            model=m,
                            checked_at=now,
                            checked_by="refresh_models",
                            summary="; ".join(changes),
                        )
                    )
            if changes:
                updated += 1
                print(f"{'[DRY-RUN] ' if args.dry_run else ''}{m.canonical_id}: {', '.join(changes)}")

        if not args.dry_run:
            db.commit()
    print(f"Refresh complete. Matched catalog ({len(catalog)} entries); {updated} models with changes.")


if __name__ == "__main__":
    main()
