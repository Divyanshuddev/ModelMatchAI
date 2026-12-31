import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base

JSONType = JSON().with_variant(JSONB(), "postgresql")

STATUS_VALUES = "'supported','partial','not_supported','config_dependent','unknown','not_applicable'"


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class Model(Base, TimestampMixin):
    __tablename__ = "models"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    slug: Mapped[str] = mapped_column(String(160), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    canonical_id: Mapped[str] = mapped_column(String(220), unique=True, nullable=False, index=True)
    developer: Mapped[str | None] = mapped_column(String(140), index=True)
    family: Mapped[str | None] = mapped_column(String(140))
    release_date: Mapped[date | None] = mapped_column(Date)
    version: Mapped[str | None] = mapped_column(String(80))
    license_name: Mapped[str | None] = mapped_column(String(160))
    open_weight: Mapped[str] = mapped_column(String(24), default="unknown", nullable=False)
    parameter_count_billions: Mapped[float | None] = mapped_column(Float)
    parameter_count_label: Mapped[str | None] = mapped_column(String(80))
    architecture: Mapped[str | None] = mapped_column(String(160))
    context_window: Mapped[int | None] = mapped_column(Integer)
    max_output_tokens: Mapped[int | None] = mapped_column(Integer)
    input_modalities: Mapped[list[str]] = mapped_column(JSONType, default=list, nullable=False)
    output_modalities: Mapped[list[str]] = mapped_column(JSONType, default=list, nullable=False)
    local_available: Mapped[str] = mapped_column(String(24), default="unknown", nullable=False)
    quantization_options: Mapped[list[str]] = mapped_column(JSONType, default=list, nullable=False)
    estimated_ram_gb: Mapped[float | None] = mapped_column(Float)
    estimated_vram_gb: Mapped[float | None] = mapped_column(Float)
    cpu_compatible: Mapped[str] = mapped_column(String(24), default="unknown", nullable=False)
    gpu_required: Mapped[str] = mapped_column(String(24), default="unknown", nullable=False)
    inference_engines: Mapped[list[str]] = mapped_column(JSONType, default=list, nullable=False)
    measured_tokens_per_sec: Mapped[float | None] = mapped_column(Float)
    limitations: Mapped[list[str]] = mapped_column(JSONType, default=list, nullable=False)
    best_use_case: Mapped[str | None] = mapped_column(String(240))
    description: Mapped[str | None] = mapped_column(Text)
    official_url: Mapped[str | None] = mapped_column(String(500))
    source_origin: Mapped[str] = mapped_column(String(40), default="curated_seed", nullable=False)
    verification_status: Mapped[str] = mapped_column(String(30), default="partial", nullable=False)
    cache_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    extra: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)

    aliases: Mapped[list["ModelAlias"]] = relationship(back_populates="model", cascade="all, delete-orphan")
    versions: Mapped[list["ModelVersion"]] = relationship(back_populates="model", cascade="all, delete-orphan")
    provider_links: Mapped[list["ModelProviderLink"]] = relationship(back_populates="model", cascade="all, delete-orphan")
    capabilities: Mapped[list["ModelCapability"]] = relationship(back_populates="model", cascade="all, delete-orphan")
    pricing_entries: Mapped[list["ModelPricing"]] = relationship(back_populates="model", cascade="all, delete-orphan")
    benchmark_results: Mapped[list["BenchmarkResult"]] = relationship(back_populates="model", cascade="all, delete-orphan")
    sources: Mapped[list["ModelSource"]] = relationship(back_populates="model", cascade="all, delete-orphan")
    verification_history: Mapped[list["VerificationHistory"]] = relationship(back_populates="model", cascade="all, delete-orphan")


class ModelAlias(Base):
    __tablename__ = "model_aliases"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("models.id", ondelete="CASCADE"), nullable=False, index=True)
    alias: Mapped[str] = mapped_column(String(220), nullable=False)
    normalized_alias: Mapped[str] = mapped_column(String(220), nullable=False, index=True)
    alias_type: Mapped[str] = mapped_column(String(40), default="common", nullable=False)

    model: Mapped["Model"] = relationship(back_populates="aliases")
    __table_args__ = (UniqueConstraint("model_id", "normalized_alias", name="uq_mm_model_alias"),)


class ModelVersion(Base, TimestampMixin):
    __tablename__ = "model_versions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("models.id", ondelete="CASCADE"), nullable=False, index=True)
    version_label: Mapped[str] = mapped_column(String(100), nullable=False)
    release_date: Mapped[date | None] = mapped_column(Date)
    notes: Mapped[str | None] = mapped_column(Text)
    is_latest: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    model: Mapped["Model"] = relationship(back_populates="versions")
    __table_args__ = (UniqueConstraint("model_id", "version_label", name="uq_mm_model_version"),)


class Provider(Base, TimestampMixin):
    __tablename__ = "providers"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    slug: Mapped[str] = mapped_column(String(80), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    website_url: Mapped[str | None] = mapped_column(String(500))
    is_local: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)


class ModelProviderLink(Base, TimestampMixin):
    __tablename__ = "model_providers"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("models.id", ondelete="CASCADE"), nullable=False, index=True)
    provider_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("providers.id", ondelete="CASCADE"), nullable=False, index=True)
    provider_model_id: Mapped[str | None] = mapped_column(String(220))
    supports_tool_calling: Mapped[str] = mapped_column(String(24), default="unknown", nullable=False)
    supports_streaming: Mapped[str] = mapped_column(String(24), default="unknown", nullable=False)
    notes: Mapped[str | None] = mapped_column(Text)

    model: Mapped["Model"] = relationship(back_populates="provider_links")
    provider: Mapped["Provider"] = relationship()
    __table_args__ = (UniqueConstraint("model_id", "provider_id", name="uq_mm_model_provider"),)


class ModelCapability(Base):
    __tablename__ = "model_capabilities"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("models.id", ondelete="CASCADE"), nullable=False, index=True)
    capability_key: Mapped[str] = mapped_column(String(60), nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="unknown", nullable=False)
    notes: Mapped[str | None] = mapped_column(Text)

    model: Mapped["Model"] = relationship(back_populates="capabilities")
    __table_args__ = (
        UniqueConstraint("model_id", "capability_key", name="uq_mm_model_cap"),
        CheckConstraint(f"status IN ({STATUS_VALUES})", name="ck_mm_model_cap_status"),
    )


class ModelPricing(Base, TimestampMixin):
    __tablename__ = "model_pricing"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("models.id", ondelete="CASCADE"), nullable=False, index=True)
    provider_label: Mapped[str] = mapped_column(String(120), default="Reference API", nullable=False)
    input_cost_per_m: Mapped[float | None] = mapped_column(Float)
    output_cost_per_m: Mapped[float | None] = mapped_column(Float)
    cached_input_cost_per_m: Mapped[float | None] = mapped_column(Float)
    free_tier: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    source_url: Mapped[str | None] = mapped_column(String(600))
    notes: Mapped[str | None] = mapped_column(Text)

    model: Mapped["Model"] = relationship(back_populates="pricing_entries")
    __table_args__ = (UniqueConstraint("model_id", "provider_label", name="uq_mm_model_pricing"),)


class Benchmark(Base, TimestampMixin):
    __tablename__ = "benchmarks"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    slug: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    category: Mapped[str] = mapped_column(String(60), nullable=False, index=True)
    metric_unit: Mapped[str] = mapped_column(String(20), default="%", nullable=False)
    higher_is_better: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    official_url: Mapped[str | None] = mapped_column(String(500))
    description: Mapped[str | None] = mapped_column(Text)


class BenchmarkResult(Base, TimestampMixin):
    __tablename__ = "benchmark_results"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    benchmark_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("benchmarks.id", ondelete="CASCADE"), nullable=False, index=True)
    model_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("models.id", ondelete="CASCADE"), nullable=False, index=True)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    unit: Mapped[str] = mapped_column(String(20), default="%", nullable=False)
    source_type: Mapped[str] = mapped_column(String(40), default="independent", nullable=False)
    eval_notes: Mapped[str | None] = mapped_column(Text)
    test_date: Mapped[date | None] = mapped_column(Date)
    source_url: Mapped[str | None] = mapped_column(String(600))

    benchmark: Mapped["Benchmark"] = relationship()
    model: Mapped["Model"] = relationship(back_populates="benchmark_results")
    __table_args__ = (UniqueConstraint("benchmark_id", "model_id", "source_type", name="uq_mm_bench_model_src"),)


class ModelSource(Base, TimestampMixin):
    __tablename__ = "model_sources"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("models.id", ondelete="CASCADE"), nullable=False, index=True)
    source_url: Mapped[str] = mapped_column(String(600), nullable=False)
    source_type: Mapped[str] = mapped_column(String(40), nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    last_checked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    model: Mapped["Model"] = relationship(back_populates="sources")
    __table_args__ = (UniqueConstraint("model_id", "source_url", name="uq_mm_model_source"),)


class VerificationHistory(Base):
    __tablename__ = "verification_history"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("models.id", ondelete="CASCADE"), nullable=False, index=True)
    checked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    checked_by: Mapped[str] = mapped_column(String(80), default="seed", nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)

    model: Mapped["Model"] = relationship(back_populates="verification_history")
