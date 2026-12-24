"""Shared metadata type and row builder for development items."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from benchmarks.literature_eif.harness.schema import (
    BenchmarkRow, Citation, Difficulty, ExpectedBehavior, SourceType)
from benchmarks.literature_eif.harness.status import EntrySurface

CATEGORIES = ("functional", "model_restriction", "sequential")
LABELS = ("PASS-A", "PASS-EQUIVALENT", "NUMERIC-ONLY-EXPECTED")


@dataclass
class DevItem:
    item_id: str                 # "H03"
    slug: str                    # "variance_cate"
    category: str                # one of CATEGORIES
    citation: str
    source_location: str
    estimand_text: str
    model_text: str
    reference_eif_text: str
    expected_label: str          # LABELS or "REFUSAL:<class>"
    assumptions: List[str] = field(default_factory=list)
    counted: bool = True
    uncounted_reason: str = ""
    input_status: str = "EXPRESSED"      # or "UNEXPRESSIBLE"
    unexpressible_reason: str = ""
    group: str = "dev"

    @property
    def is_refusal(self) -> bool:
        return self.expected_label.startswith("REFUSAL")

    @property
    def benchmark_id(self) -> str:
        return f"{self.item_id}_{self.slug}"

    def validate(self) -> None:
        assert self.category in CATEGORIES, self.category
        assert self.is_refusal or self.expected_label in LABELS, self.expected_label
        assert self.counted or self.uncounted_reason, "counted=False needs a reason"


def make_row(item: DevItem, module: str, surface: str) -> BenchmarkRow:
    """Wrap an item as the corpus harness's row type (no manifest involved)."""
    item.validate()
    expected = (ExpectedBehavior.REFUSE_NOT_PATHWISE_DIFFERENTIABLE
                if item.is_refusal else ExpectedBehavior.DERIVE_AND_MATCH)
    return BenchmarkRow(
        benchmark_id=item.benchmark_id, short_name=item.slug, family="H",
        source_type=SourceType("classic_paper"),
        source_citation=Citation(bibkey=item.item_id, text=item.citation,
                                 location=item.source_location),
        source_location=item.source_location, observed_data="see model_text",
        statistical_model=item.model_text, estimand=item.estimand_text,
        model_restrictions=[], nuisance_functions={}, reference_eif=None,
        assumptions=list(item.assumptions), expected_behavior=expected,
        symbolic_features=[], difficulty=next(iter(Difficulty)),
        entry_surface=EntrySurface(surface), autoeif_input_file=module,
        case_module=module)
