"""Generic statistical-analysis primitives for evaluation workflows.

Tool-agnostic, domain-agnostic building blocks for reporting benchmark results
with statistical rigor — clustered (grouped) bootstrap confidence intervals and
paired model comparisons. A "cluster" is any grouping id (e.g. a patient), so
the glucose/recipe policy (which column is the cluster, which metric, which
subgroups) lives in the experiment, not here.

Current surface:

- :func:`cluster_bootstrap`, :func:`intraclass_correlation`,
  :func:`design_effect` — clustered resampling and clustering diagnostics.
- :func:`paired_cluster_bootstrap` — paired model comparison with a bootstrap
  CI and p-value.

Planned additions (rank / critical-difference diagrams, subgroup analysis) are
tracked in the stats-module umbrella issue.
"""

from .comparisons import ComparisonResult, paired_cluster_bootstrap
from .resampling import (
    BootstrapResult,
    cluster_bootstrap,
    design_effect,
    intraclass_correlation,
)

__all__ = [
    "BootstrapResult",
    "ComparisonResult",
    "cluster_bootstrap",
    "design_effect",
    "intraclass_correlation",
    "paired_cluster_bootstrap",
]
