"""Optional experiment-tracking adapters for the canonical run manifest.

The run manifest (:mod:`src.workflows.runtime.manifest`) is the tool-agnostic
source of truth. Adapters in this package *project* manifest fields into
external tracking backends; they are optional sync targets and never the
contract.

Importing this package does **not** import any tracking backend. Each adapter
imports its backend lazily so ``src.workflows.tracking`` stays importable
without the optional extras installed.
"""

from .mlflow_adapter import sync_manifest_to_mlflow

__all__ = ["sync_manifest_to_mlflow"]
