"""Tests for the on-disk eigenvalue / subcluster cache."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time

import pytest

from qed_nlce.core import (
    EDOptions,
    EigenvalueCache,
    SubclusterCache,
    cache_stats,
    canonical_cluster_hash,
    clear_cache,
    default_cache_dir,
    prune_cache,
    scan_cache,
)


# ----- fixtures ------------------------------------------------------------


@pytest.fixture
def tmp_cluster_file(tmp_path):
    """A minimal triangular-cluster .dat with a 3-site triangle adjacency."""
    p = tmp_path / "cluster_42.dat"
    p.write_text(
        "# Cluster ID: 42\n"
        "# Order (number of sites): 3\n"
        "# Multiplicity: 2.0\n"
        "0 0.0 0.0 0.0\n"
        "1 1.0 0.0 0.0\n"
        "2 0.5 0.866 0.0\n"
        "# Edges:\n"
        "0 1\n0 2\n1 2\n"
        "# Adjacency Matrix:\n"
        "0 1 1\n"
        "1 0 1\n"
        "1 1 0\n"
        "# Node Mapping:\n"
        "0 0\n1 1\n2 2\n"
    )
    return str(p)


@pytest.fixture
def tmp_cluster_file_relabeled(tmp_path):
    """Same triangle topology, vertices relabeled (2,0,1) -> still K_3."""
    p = tmp_path / "cluster_99_relabeled.dat"
    # Adjacency is still all-ones-off-diag, just permuted.
    p.write_text(
        "# Cluster ID: 99\n"
        "# Order (number of sites): 3\n"
        "# Multiplicity: 1.0\n"
        "0 0.5 0.866 0.0\n"
        "1 0.0 0.0 0.0\n"
        "2 1.0 0.0 0.0\n"
        "# Adjacency Matrix:\n"
        "0 1 1\n"
        "1 0 1\n"
        "1 1 0\n"
    )
    return str(p)


@pytest.fixture
def tmp_cluster_file_path(tmp_path):
    """3-site path graph 0-1-2 (different topology from the triangle)."""
    p = tmp_path / "cluster_path.dat"
    p.write_text(
        "# Cluster ID: 7\n"
        "# Order (number of sites): 3\n"
        "# Adjacency Matrix:\n"
        "0 1 0\n"
        "1 0 1\n"
        "0 1 0\n"
    )
    return str(p)


def _make_options() -> EDOptions:
    return EDOptions(
        method="FULL",
        eigenvalues="FULL",
        thermo=True,
        temp_min=0.1,
        temp_max=10.0,
        temp_bins=50,
    )


def _make_ham_dir(root: str, suffix: str = "") -> str:
    """Plant a minimal Hamiltonian directory with a couple of files."""
    d = os.path.join(root, "ham")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "InterAll.dat"), "w") as f:
        f.write("3\n0 0 1 0 1.0 0.0\n1 0 2 0 1.0 0.0\n0 0 2 0 1.0 0.0\n")
    with open(os.path.join(d, "Trans.dat"), "w") as f:
        f.write(f"0\n# suffix={suffix}\n")
    return d


# ----- canonical hash ------------------------------------------------------


def test_canonical_hash_invariant_under_relabel(
    tmp_cluster_file, tmp_cluster_file_relabeled
):
    h1 = canonical_cluster_hash(tmp_cluster_file)
    h2 = canonical_cluster_hash(tmp_cluster_file_relabeled)
    assert h1 == h2, "K_3 hashes must match under vertex relabeling"


def test_canonical_hash_distinguishes_topologies(
    tmp_cluster_file, tmp_cluster_file_path
):
    h_triangle = canonical_cluster_hash(tmp_cluster_file)
    h_path = canonical_cluster_hash(tmp_cluster_file_path)
    assert h_triangle != h_path


def test_canonical_hash_stable_length():
    # Hash format / length should not regress.
    fake_path = "/nonexistent/cluster.dat"
    h = canonical_cluster_hash(fake_path)
    assert len(h) == 32 and all(c in "0123456789abcdef" for c in h)


# ----- key + digest --------------------------------------------------------


def test_eigenvalue_cache_key_digest_is_deterministic(tmp_path, tmp_cluster_file):
    ham = _make_ham_dir(str(tmp_path))
    opts = _make_options()
    cache = EigenvalueCache(str(tmp_path / "cache"), enabled=True)
    k1 = cache.compute_key("triangular_triangle", ham, tmp_cluster_file, opts, num_sites=3)
    k2 = cache.compute_key("triangular_triangle", ham, tmp_cluster_file, opts, num_sites=3)
    assert k1.digest() == k2.digest()


def test_eigenvalue_cache_key_changes_with_method(tmp_path, tmp_cluster_file):
    ham = _make_ham_dir(str(tmp_path))
    cache = EigenvalueCache(str(tmp_path / "cache"), enabled=True)
    k_full = cache.compute_key("triangular_triangle", ham, tmp_cluster_file,
                               _make_options(), num_sites=3)
    opts2 = _make_options()
    opts2.method = "LANCZOS"
    k_lan = cache.compute_key("triangular_triangle", ham, tmp_cluster_file,
                              opts2, num_sites=3)
    assert k_full.digest() != k_lan.digest()


def test_eigenvalue_cache_key_changes_with_oftlm_knobs(tmp_path, tmp_cluster_file):
    """Retuning --oftlm_cutoff/--oftlm_num_exact/etc must bust the cache --
    these knobs decide which solver tier ran (exact qed.full_spectrum vs
    stochastic OFTLM) and OFTLM's statistical accuracy, so a stale hit
    would silently replay a result from the OTHER tier or a less accurate
    OFTLM configuration."""
    ham = _make_ham_dir(str(tmp_path))
    cache = EigenvalueCache(str(tmp_path / "cache"), enabled=True)
    k_base = cache.compute_key("triangular_triangle", ham, tmp_cluster_file,
                               _make_options(), num_sites=3)
    for field, value in [
        ("oftlm_cutoff", 1 << 20),
        ("oftlm_num_exact", 32),
        ("oftlm_num_samples", 40),
        ("oftlm_krylov_dim", 200),
        ("device", "gpu"),
    ]:
        opts = _make_options()
        setattr(opts, field, value)
        k_changed = cache.compute_key("triangular_triangle", ham, tmp_cluster_file,
                                      opts, num_sites=3)
        assert k_base.digest() != k_changed.digest(), (
            f"changing {field} must change the cache digest"
        )


def test_eigenvalue_cache_key_changes_with_hamiltonian(tmp_path, tmp_cluster_file):
    ham_a = _make_ham_dir(str(tmp_path / "a"), suffix="A")
    ham_b = _make_ham_dir(str(tmp_path / "b"), suffix="B")
    cache = EigenvalueCache(str(tmp_path / "cache"), enabled=True)
    k_a = cache.compute_key("triangular_triangle", ham_a, tmp_cluster_file,
                            _make_options(), num_sites=3)
    k_b = cache.compute_key("triangular_triangle", ham_b, tmp_cluster_file,
                            _make_options(), num_sites=3)
    assert k_a.digest() != k_b.digest()


# ----- store + lookup roundtrip -------------------------------------------


def test_eigenvalue_cache_roundtrip(tmp_path, tmp_cluster_file):
    ham = _make_ham_dir(str(tmp_path))
    cache = EigenvalueCache(str(tmp_path / "cache"), enabled=True)
    key = cache.compute_key("triangular_triangle", ham, tmp_cluster_file,
                            _make_options(), num_sites=3)

    # Plant a fake ED output.
    src = tmp_path / "run1"
    out = src / "output"
    out.mkdir(parents=True)
    h5 = out / "ed_results.h5"
    h5.write_bytes(b"\x89HDF\r\n\x1a\nFAKE-PAYLOAD")
    thermo = out / "thermo"
    thermo.mkdir()
    (thermo / "thermo_data.txt").write_text("# T E\n0.1 -1.0\n")

    # Cold lookup -> miss.
    assert cache.lookup(key, str(src / "_cold_target")) is False
    cache.store(key, str(src))
    assert cache.stats.stores == 1

    # Warm lookup into a fresh dir -> hit.
    target = tmp_path / "run2"
    assert cache.lookup(key, str(target)) is True
    assert (target / "output" / "ed_results.h5").is_file()
    assert (target / "output" / "thermo" / "thermo_data.txt").is_file()
    assert cache.stats.hits == 1


def test_eigenvalue_cache_disabled_is_noop(tmp_path, tmp_cluster_file):
    ham = _make_ham_dir(str(tmp_path))
    cache = EigenvalueCache(str(tmp_path / "cache"), enabled=False)
    key = cache.compute_key("triangular_triangle", ham, tmp_cluster_file,
                            _make_options(), num_sites=3)
    src = tmp_path / "run1" / "output"
    src.mkdir(parents=True)
    (src / "ed_results.h5").write_bytes(b"x")
    cache.store(key, str(tmp_path / "run1"))
    assert cache.lookup(key, str(tmp_path / "run2")) is False
    # No writes should have happened anywhere under the cache root.
    if (tmp_path / "cache" / "eigenvalues").exists():
        for _, _, files in os.walk(tmp_path / "cache" / "eigenvalues"):
            assert not files


# ----- subcluster cache ----------------------------------------------------


def test_subcluster_cache_roundtrip(tmp_path):
    info_a = tmp_path / "info_a"
    info_a.mkdir()
    # Two distinct clusters: a triangle + a path.
    (info_a / "cluster_1.dat").write_text(
        "# Adjacency Matrix:\n0 1 1\n1 0 1\n1 1 0\n"
    )
    (info_a / "cluster_2.dat").write_text(
        "# Adjacency Matrix:\n0 1 0\n1 0 1\n0 1 0\n"
    )
    (info_a / "subclusters_info.txt").write_text(
        "Cluster 1 (Order 3): Subclusters: (0,1)\n"
        "Cluster 2 (Order 3): Subclusters: (0,1)\n"
    )

    cache = SubclusterCache(str(tmp_path / "cache"), enabled=True)
    cache.store("triangular_triangle", 3, str(info_a))
    assert cache.stats.stores == 1

    # Fresh dir with the same cluster set but no subclusters_info.txt.
    info_b = tmp_path / "info_b"
    info_b.mkdir()
    shutil.copy(info_a / "cluster_1.dat", info_b / "cluster_1.dat")
    shutil.copy(info_a / "cluster_2.dat", info_b / "cluster_2.dat")
    assert not (info_b / "subclusters_info.txt").exists()

    assert cache.lookup("triangular_triangle", 3, str(info_b)) is True
    assert (info_b / "subclusters_info.txt").is_file()
    assert (info_b / "subclusters_info.txt").read_text() == \
        (info_a / "subclusters_info.txt").read_text()


# ----- default cache dir ---------------------------------------------------


def test_default_cache_dir_respects_env(monkeypatch, tmp_path):
    monkeypatch.setenv("QED_NLCE_CACHE", str(tmp_path / "explicit"))
    assert default_cache_dir() == str(tmp_path / "explicit")
    monkeypatch.delenv("QED_NLCE_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert default_cache_dir() == os.path.join(str(tmp_path / "xdg"), "qed_nlce")


# ----- maintenance: stats and pruning --------------------------------------


def _make_entry(root, shard, key, *, size=1024, age_days=0.0):
    """Write one eigenvalue entry (payload + sidecar) with a set age."""
    d = os.path.join(root, "eigenvalues", shard)
    os.makedirs(d, exist_ok=True)
    h5 = os.path.join(d, f"{key}.h5")
    meta = os.path.join(d, f"{key}.meta.json")
    with open(h5, "wb") as f:
        f.write(b"\0" * size)
    with open(meta, "w") as f:
        json.dump({"num_sites": 4}, f)
    when = time.time() - age_days * 86400.0
    for p in (h5, meta):
        os.utime(p, (when, when))
    return h5, meta


def test_scan_groups_payload_with_sidecar(tmp_path):
    root = str(tmp_path / "cache")
    _make_entry(root, "ab", "ab" + "0" * 30)
    entries = scan_cache(root)
    assert len(entries) == 1
    assert entries[0].kind == "eigenvalues"
    # The .h5 and its .meta.json must be one entry, evicted together.
    assert len(entries[0].paths) == 2


def test_stats_counts_entries_and_bytes(tmp_path):
    root = str(tmp_path / "cache")
    _make_entry(root, "ab", "ab" + "0" * 30, size=2048)
    _make_entry(root, "cd", "cd" + "0" * 30, size=4096)
    st = cache_stats(root)
    assert st["total_entries"] == 2
    assert st["by_kind"]["eigenvalues"]["entries"] == 2
    # Sidecars are small but counted; payload bytes dominate.
    assert st["total_bytes"] >= 2048 + 4096


def test_stats_on_missing_dir_is_empty_not_an_error(tmp_path):
    st = cache_stats(str(tmp_path / "nope"))
    assert st["exists"] is False
    assert st["total_entries"] == 0


def test_prune_by_age_removes_only_the_stale(tmp_path):
    root = str(tmp_path / "cache")
    _make_entry(root, "ab", "ab" + "0" * 30, age_days=100.0)
    fresh, _ = _make_entry(root, "cd", "cd" + "0" * 30, age_days=1.0)
    r = prune_cache(root, max_age_days=30.0)
    assert r["entries_removed"] == 1
    assert os.path.exists(fresh)
    assert cache_stats(root)["total_entries"] == 1


def test_prune_by_size_evicts_coldest_first(tmp_path):
    root = str(tmp_path / "cache")
    _make_entry(root, "ab", "ab" + "0" * 30, size=4096, age_days=50.0)
    warm, _ = _make_entry(root, "cd", "cd" + "0" * 30, size=4096, age_days=1.0)
    # Budget fits roughly one entry, so the 50-day-old one goes first.
    r = prune_cache(root, max_bytes=5000)
    assert r["entries_removed"] == 1
    assert os.path.exists(warm)


def test_prune_dry_run_deletes_nothing(tmp_path):
    root = str(tmp_path / "cache")
    h5, meta = _make_entry(root, "ab", "ab" + "0" * 30, age_days=100.0)
    r = prune_cache(root, max_age_days=1.0, dry_run=True)
    assert r["entries_removed"] == 1
    assert r["dry_run"] is True
    assert os.path.exists(h5) and os.path.exists(meta)


def test_prune_without_a_policy_is_a_no_op(tmp_path):
    root = str(tmp_path / "cache")
    _make_entry(root, "ab", "ab" + "0" * 30, age_days=999.0)
    r = prune_cache(root)
    assert r["entries_removed"] == 0
    assert cache_stats(root)["total_entries"] == 1


def test_clear_removes_everything(tmp_path):
    root = str(tmp_path / "cache")
    _make_entry(root, "ab", "ab" + "0" * 30)
    _make_entry(root, "cd", "cd" + "0" * 30, age_days=0.0)
    r = clear_cache(root)
    assert r["entries_removed"] == 2
    assert cache_stats(root)["total_entries"] == 0


def test_subcluster_entries_are_scanned_and_pruned(tmp_path):
    root = str(tmp_path / "cache")
    d = os.path.join(root, "subclusters", "triangular_site")
    os.makedirs(d)
    p = os.path.join(d, "a" * 32 + ".txt")
    with open(p, "w") as f:
        f.write("1 2 3\n")
    old = time.time() - 200 * 86400.0
    os.utime(p, (old, old))
    assert cache_stats(root)["by_kind"]["subclusters"]["entries"] == 1
    r = prune_cache(root, max_age_days=30.0)
    assert r["entries_removed"] == 1
    assert not os.path.exists(p)


def test_prune_cleans_up_emptied_shard_dirs(tmp_path):
    root = str(tmp_path / "cache")
    _make_entry(root, "ab", "ab" + "0" * 30, age_days=100.0)
    shard = os.path.join(root, "eigenvalues", "ab")
    assert os.path.isdir(shard)
    prune_cache(root, max_age_days=1.0)
    assert not os.path.isdir(shard)


# ----- automatic, budget-driven eviction -----------------------------------


def _make_full_entry(root, key, *, h5=4096, thermo=2048):
    """An eigenvalue entry with all three parts: .h5, .meta.json, .thermo/."""
    sh = os.path.join(root, "eigenvalues", key[:2])
    os.makedirs(sh, exist_ok=True)
    with open(os.path.join(sh, key + ".h5"), "wb") as f:
        f.write(b"\0" * h5)
    with open(os.path.join(sh, key + ".meta.json"), "w") as f:
        json.dump({"k": key}, f)
    td = os.path.join(sh, key + ".thermo")
    os.makedirs(td, exist_ok=True)
    with open(os.path.join(td, "block.dat"), "wb") as f:
        f.write(b"\0" * thermo)
    return sh, td


def test_scan_includes_the_thermo_directory(tmp_path):
    root = str(tmp_path / "cache")
    _make_full_entry(root, "aa" + "0" * 30, h5=4096, thermo=2048)
    entries = scan_cache(root)
    assert len(entries) == 1
    # .h5 + .meta.json + .thermo/ -- the thermo block is a directory and
    # would otherwise be invisible to os.walk's filenames.
    assert len(entries[0].paths) == 3
    assert entries[0].size >= 4096 + 2048


def test_prune_removes_the_thermo_directory_too(tmp_path):
    root = str(tmp_path / "cache")
    _sh, td = _make_full_entry(root, "aa" + "0" * 30)
    assert os.path.isdir(td)
    prune_cache(root, max_age_days=-1.0)
    assert not os.path.isdir(td), "thermo block left orphaned after eviction"
    assert cache_stats(root)["total_entries"] == 0


def test_budget_env_parsing(monkeypatch):
    from qed_nlce.core.cache import cache_budget_from_env
    monkeypatch.delenv("QED_NLCE_CACHE_MAX_ENTRIES", raising=False)
    monkeypatch.setenv("QED_NLCE_CACHE_MAX_GB", "2")
    monkeypatch.setenv("QED_NLCE_CACHE_MAX_AGE_DAYS", "7")
    assert cache_budget_from_env() == (2 * 1024 ** 3, 7.0, None)
    monkeypatch.setenv("QED_NLCE_CACHE_MAX_ENTRIES", "1500")
    assert cache_budget_from_env() == (2 * 1024 ** 3, 7.0, 1500)
    # Garbage must not take down a run mid-job.
    monkeypatch.setenv("QED_NLCE_CACHE_MAX_GB", "not-a-number")
    assert cache_budget_from_env()[0] is None
    monkeypatch.setenv("QED_NLCE_CACHE_MAX_ENTRIES", "not-a-number")
    assert cache_budget_from_env()[2] is None
    monkeypatch.setenv("QED_NLCE_CACHE_MAX_ENTRIES", "-5")
    assert cache_budget_from_env()[2] is None


def test_prune_by_entry_count_evicts_coldest_first(tmp_path):
    """The inode counterpart of the size budget.

    A cluster cache is many SMALL files, so a byte budget alone can sit far
    under quota while the file quota is exhausted -- observed 2026-09-09 with
    1.17e6 files on /scratch against a 1e6 limit, which made unrelated jobs
    fail at submission with EDQUOT.
    """
    root = str(tmp_path / "cache")
    _make_entry(root, "ab", "ab" + "0" * 30, size=64, age_days=90.0)
    _make_entry(root, "cd", "cd" + "0" * 30, size=64, age_days=60.0)
    warm, _ = _make_entry(root, "ef", "ef" + "0" * 30, size=64, age_days=1.0)
    # Tiny entries: a byte budget would never fire here.
    r = prune_cache(root, max_bytes=10 * 1024 ** 3, max_entries=1)
    assert r["entries_removed"] == 2
    assert cache_stats(root)["total_entries"] == 1
    assert os.path.exists(warm)         # the most recently used one survives


def test_prune_entry_count_is_a_noop_when_already_under(tmp_path):
    root = str(tmp_path / "cache")
    _make_entry(root, "ab", "ab" + "0" * 30, age_days=5.0)
    r = prune_cache(root, max_entries=10)
    assert r["entries_removed"] == 0
    assert cache_stats(root)["total_entries"] == 1


def test_no_budget_means_no_automatic_eviction(tmp_path, monkeypatch):
    monkeypatch.delenv("QED_NLCE_CACHE_MAX_GB", raising=False)
    monkeypatch.delenv("QED_NLCE_CACHE_MAX_AGE_DAYS", raising=False)
    root = str(tmp_path / "cache")
    c = EigenvalueCache(cache_dir=root)
    for i in range(40):
        _make_full_entry(root, f"{i:032x}")
        c._maybe_enforce_budget(6144)
    assert cache_stats(root)["total_entries"] == 40


def test_automatic_eviction_keeps_the_cache_bounded(tmp_path, monkeypatch):
    budget = 200 * 1024
    monkeypatch.setenv("QED_NLCE_CACHE_MAX_GB", str(budget / 1024 ** 3))
    root = str(tmp_path / "cache")
    c = EigenvalueCache(cache_dir=root)
    for i in range(80):
        _make_full_entry(root, f"{i:032x}", h5=20480, thermo=10240)
        c._maybe_enforce_budget(30720)
    total = cache_stats(root)["total_bytes"]
    # Enforcement is periodic, so allow slack -- but 80 x 30 KB = 2.4 MB
    # unbounded, and it must land near the budget, not near that.
    assert total <= budget * 1.5, f"cache grew to {total} against {budget}"


def test_large_entries_do_not_overshoot_before_the_first_check(tmp_path, monkeypatch):
    """Byte-aware interval: a few big entries must trigger a check early.

    With a count-only interval (every 32 stores) a handful of large
    entries would blow far past the budget before anything fired.
    """
    budget = 300 * 1024
    monkeypatch.setenv("QED_NLCE_CACHE_MAX_GB", str(budget / 1024 ** 3))
    root = str(tmp_path / "cache")
    c = EigenvalueCache(cache_dir=root)
    for i in range(8):                      # well under _check_every
        _make_full_entry(root, f"{i:032x}", h5=100 * 1024, thermo=0)
        c._maybe_enforce_budget(100 * 1024)
    total = cache_stats(root)["total_bytes"]
    assert total <= budget * 1.5, f"overshot: {total} against {budget}"
