"""Layer 2 opt-in experiment store, 3-level hashing, and lineage queries."""

from spellbook.store.cache import (
    CacheState,
    detect_checkpoint_step,
    evaluate_manifest_cache,
    find_cached_state,
)
from spellbook.store.dag import build_dag, format_html, format_mermaid
from spellbook.store.hashing import HashSet, Strictness, canonicalize, compute_hashes
from spellbook.store.manifest import (
    PreparedRun,
    ResolvedRef,
    Run,
    Store,
    default_store_root,
    rerun_run,
    snapshot_source_file,
)
from spellbook.store.query import (
    diff_runs,
    format_diff,
    format_tree,
    lineage_tree,
    list_runs,
    show_run,
)
from spellbook.store.watcher import (
    detect_latest_step,
    render_watcher_script,
    watch_check,
    watch_list,
    watch_start,
    watch_stop,
)

__all__ = [
    "CacheState",
    "HashSet",
    "PreparedRun",
    "ResolvedRef",
    "Run",
    "Store",
    "Strictness",
    "build_dag",
    "canonicalize",
    "compute_hashes",
    "default_store_root",
    "detect_checkpoint_step",
    "detect_latest_step",
    "diff_runs",
    "evaluate_manifest_cache",
    "find_cached_state",
    "format_diff",
    "format_html",
    "format_mermaid",
    "format_tree",
    "lineage_tree",
    "list_runs",
    "render_watcher_script",
    "rerun_run",
    "show_run",
    "snapshot_source_file",
    "watch_check",
    "watch_list",
    "watch_start",
    "watch_stop",
]
