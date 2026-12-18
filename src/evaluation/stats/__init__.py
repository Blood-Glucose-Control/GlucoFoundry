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
- :func:`cluster_ratio_bootstrap`, :func:`paired_cluster_ratio_bootstrap` —
  clustered CIs and paired comparisons for ratios of sums (e.g. step-weighted
  errors).
- :func:`critical_difference`, :func:`plot_critical_difference`,
  :func:`spearman_rank_corr` — rank aggregation across datasets (Friedman +
  Nemenyi) and ranking agreement.
- :func:`stratified_metrics`, :func:`subgroup_comparison` — per-subgroup metrics
  and unpaired clustered comparison against a reference subgroup.
- :func:`score_matrix_from_runs` — build a datasets-by-methods score table from
  run manifests for :func:`critical_difference`.
"""

from .adapters import score_matrix_from_runs
from .comparisons import (
    ComparisonResult,
    paired_cluster_bootstrap,
    paired_cluster_ratio_bootstrap,
)
from .ranking import (
    CriticalDifferenceResult,
    critical_difference,
    plot_critical_difference,
    spearman_rank_corr,
)
from .resampling import (
    BootstrapResult,
    cluster_bootstrap,
    cluster_ratio_bootstrap,
    design_effect,
    intraclass_correlation,
)
from .subgroups import (
    SubgroupComparison,
    stratified_metrics,
    subgroup_comparison,
)

__all__ = [
    "BootstrapResult",
    "ComparisonResult",
    "CriticalDifferenceResult",
    "SubgroupComparison",
    "cluster_bootstrap",
    "cluster_ratio_bootstrap",
    "critical_difference",
    "design_effect",
    "intraclass_correlation",
    "paired_cluster_bootstrap",
    "paired_cluster_ratio_bootstrap",
    "plot_critical_difference",
    "score_matrix_from_runs",
    "spearman_rank_corr",
    "stratified_metrics",
    "subgroup_comparison",
]
