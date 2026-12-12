"""Bounded process rendering, verified persistent cache, and resumable output.

Only the parent process writes publication files or cache entries. Workers
receive private copies of previously verified evidence via a local spool.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import importlib.metadata as metadata
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sqlite3
import sys
import tempfile

from orchestration.reproducibility import canonical_hash

MAX_PAIR = 32_000_000
MAX_RECEIPT = 16_000_000
_SCHEMA = "atlas-runtime-1"
_WORKER_DATA = None


def digest_file(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def encode(obj):
    return json.dumps(
        obj,
        sort_keys=True,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Named temporary file on the same volume, closed before replacement on Windows.
    fd, tmp = tempfile.mkstemp(prefix=".atlas-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def software_identity(backend):
    """Fingerprint actual checked-out implementation and rendering dependencies."""
    from matplotlib import font_manager, ft2font
    from matplotlib.font_manager import FontProperties

    root = Path(__file__).resolve().parents[2]
    h = sha256()
    for dirname in (
        "intelligence",
        "geometry",
        "analysis",
        "terrain",
        "cartography",
        "jobs",
        "scripts",
    ):
        for path in sorted((root / dirname).rglob("*.py")):
            h.update(path.relative_to(root).as_posix().encode() + b"\0")
            h.update(bytes.fromhex(digest_file(path)))
    versions = {}
    for name in (
        "numpy",
        "scipy",
        "matplotlib",
        "pillow",
        "pyproj",
        "rasterio",
        "shapely",
        "numba",
        "scikit-learn",
        "numba-cuda",
        "cuda-python",
    ):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    font = font_manager.findfont(FontProperties(family="DejaVu Sans"))
    from intelligence.research_figure_style import PROFILE

    gpu = None
    native = None
    if backend in ("cpp", "cpp-cuda"):
        from geometry.figure_native import identity

        native = identity(backend)
    if backend == "cuda":
        from intelligence.research_figure_acceleration import cuda_identity

        gpu = cuda_identity()
    return {
        "schema": _SCHEMA,
        "source_sha256": h.hexdigest(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "dependencies": versions,
        "font_sha256": digest_file(font),
        "freetype": ft2font.__freetype_version__,
        "profile": PROFILE,
        "numerical_backend": backend,
        "gpu": gpu,
        "native": native,
    }


class CheckpointError(ValueError):
    """A recovery invariant was violated; never finalize a partial manifest."""


@contextmanager
def output_lease(output):
    """Cross-process exclusive lease released by the OS even after a crash."""
    path = Path(str(Path(output).resolve()) + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        if f.seek(0, os.SEEK_END) == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise CheckpointError(
                "Another atlas export owns this output"
            ) from e
        try:
            yield
        finally:
            f.seek(0)
            if os.name == "nt":
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def admitted_workers(requested, backend):
    import psutil
    from terrain.compute_resources import _cgroup_memory, _cgroup_cpus

    host = psutil.virtual_memory()
    _, free = _cgroup_memory(int(host.total), int(host.available))
    # Admission estimate, not an operating-system hard memory limit.
    try:
        cpus = len(psutil.Process().cpu_affinity())
    except (AttributeError, OSError, psutil.Error):
        cpus = os.cpu_count() or 1
    capacity = max(1, min(8, _cgroup_cpus(cpus), int(free // (2 * 1024**3))))
    if type(requested) is not int or not 0 <= requested <= 8:
        raise ValueError("Worker count must be 0–8")
    if backend in ("cuda", "cpp-cuda"):
        if requested > 1:
            raise ValueError(
                "CUDA numerical rendering uses one process per device"
            )
        return 1
    return min(requested or capacity, capacity)


def task_identity(label, report, step, kind, software):
    section = next(s for s in report["sections"] if s["step"] == step)
    return {
        "schema": _SCHEMA,
        "software_sha256": canonical_hash(software),
        "source_label": label,
        "report_sha256": report["report_sha256"],
        "plan_sha256": report["plan_sha256"],
        "run_id": report["run_id"],
        "source_step": step,
        "source_output_sha256": section["output_sha256"],
        "kind": kind,
    }


def check_pair(identity, receipt, png, svg, hashes):
    if len(png) + len(svg) > MAX_PAIR or not png or not svg:
        raise ValueError("Invalid cached image budget")
    for k in ("kind", "source_step", "source_output_sha256"):
        if receipt.get(k) != identity[k]:
            raise ValueError("Cached figure identity differs")
    if receipt.get("status") != "rendered":
        raise ValueError("Cached figure was not rendered")
    if hashes != {
        "png": sha256(png).hexdigest(),
        "svg": sha256(svg).hexdigest(),
    }:
        raise ValueError("Cached figure checksum differs")
    # Verify actual file formats in addition to their byte identity.
    from intelligence.research_figure_style import validate_artifacts

    validate_artifacts(png, svg)
    return {receipt["png"]: png, receipt["svg"]: svg}, [receipt]


class Cache:
    """Optional local SQLite cache. Transactions commit complete figure pairs."""

    def __init__(self, folder, budget):
        self.budget = budget
        self.conn = None
        if folder is None:
            return
        p = Path(folder)
        p.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(p / "atlas-cache.sqlite3", timeout=15)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS figures (key TEXT PRIMARY KEY, record BLOB NOT NULL, png BLOB NOT NULL, svg BLOB NOT NULL, bytes INTEGER NOT NULL)"
        )
        self.conn.commit()

    def get(self, identity):
        if self.conn is None:
            return None
        key = canonical_hash(identity)
        row = self.conn.execute(
            "SELECT record,png,svg FROM figures WHERE key=?", (key,)
        ).fetchone()
        if row is None:
            return None
        try:
            raw, png, svg = row
            if len(raw) > MAX_RECEIPT:
                raise ValueError("Cache receipt exceeds budget")
            d = json.loads(raw)
            if d["identity"] != identity or d[
                "receipt_sha256"
            ] != canonical_hash(d["receipt"]):
                raise ValueError("Cache identity differs")
            return check_pair(identity, d["receipt"], png, svg, d["hashes"])
        except (ValueError, KeyError, TypeError, OSError, SyntaxError):
            with self.conn:
                self.conn.execute("DELETE FROM figures WHERE key=?", (key,))
            return None

    def put(self, identity, receipt, png, svg):
        if self.conn is None:
            return False
        hashes = {
            "png": sha256(png).hexdigest(),
            "svg": sha256(svg).hexdigest(),
        }
        record = encode(
            {
                "identity": identity,
                "receipt": receipt,
                "receipt_sha256": canonical_hash(receipt),
                "hashes": hashes,
            }
        )
        size = len(record) + len(png) + len(svg)
        if len(record) > MAX_RECEIPT or size > self.budget:
            return False
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            used = self.conn.execute(
                "SELECT COALESCE(SUM(bytes),0) FROM figures"
            ).fetchone()[0]
            if used + size > self.budget:
                return False
            self.conn.execute(
                "INSERT OR IGNORE INTO figures VALUES (?,?,?,?,?)",
                (canonical_hash(identity), record, png, svg, size),
            )
        return True

    def close(self):
        if self.conn is not None:
            self.conn.close()


class Checkpoint:
    """Sibling state directory; one atomic journal entry per completed pair."""

    def __init__(self, output, identity, resume, budget=None):
        self.root = Path(str(output) + ".checkpoint")
        self.output = Path(output)
        self.identity = identity
        self.enabled = identity is not None
        if not self.enabled:
            if resume:
                raise ValueError("Resume requires a source archive")
            return
        if resume:
            if not self.output.is_dir() or not self.root.is_dir():
                raise CheckpointError(
                    "Resume requires existing output and checkpoint"
                )
            if (
                json.loads((self.root / "identity.json").read_bytes())
                != identity
            ):
                raise CheckpointError(
                    "Checkpoint source, renderer or export options differ"
                )
            if budget is not None:
                previous = json.loads((self.root / "budget.json").read_bytes())
                if budget < previous:
                    raise CheckpointError(
                        "Resume cannot reduce the original output budget"
                    )
            # Only remove private incomplete atomic-write temporary files.
            for tmp in self.output.rglob(".atlas-*.tmp"):
                if tmp.is_file() and not tmp.is_symlink():
                    tmp.unlink()
        else:
            self.root.mkdir(parents=True, exist_ok=False)
            atomic(self.root / "identity.json", encode(identity))
        if budget is not None:
            atomic(self.root / "budget.json", encode(budget))

    def path(self, identity):
        return self.root / "figures" / (canonical_hash(identity) + ".json")

    def get(self, identity, stem):
        if not self.enabled:
            return None
        path = self.path(identity)
        if not path.is_file():
            return None
        try:
            if path.stat().st_size > MAX_RECEIPT:
                raise ValueError("Checkpoint receipt exceeds budget")
            d = json.loads(path.read_bytes())
            if (
                d["identity"] != identity
                or d["receipt_sha256"] != canonical_hash(d["receipt"])
                or d["stem"] != stem
            ):
                raise ValueError("Checkpoint identity differs")
            png = self.output / (stem + ".png")
            svg = self.output / (stem + ".svg")
            if png.stat().st_size + svg.stat().st_size > MAX_PAIR:
                raise ValueError("Checkpoint image budget exceeded")
            return check_pair(
                identity,
                d["receipt"],
                png.read_bytes(),
                svg.read_bytes(),
                d["hashes"],
            )
        except (ValueError, OSError, KeyError, TypeError, SyntaxError) as e:
            raise CheckpointError(
                "Invalid completed figure checkpoint: " + str(e)
            ) from e

    def put(self, identity, stem, receipt, png, svg):
        if not self.enabled:
            return
        d = {
            "identity": identity,
            "stem": stem,
            "receipt": receipt,
            "receipt_sha256": canonical_hash(receipt),
            "hashes": {
                "png": sha256(png).hexdigest(),
                "svg": sha256(svg).hexdigest(),
            },
        }
        raw = encode(d)
        if len(raw) > MAX_RECEIPT:
            raise ValueError("Checkpoint receipt exceeds budget")
        atomic(self.path(identity), raw)

    def composition_get(self):
        p = self.root / "composition.json"
        if not self.enabled or not p.is_file():
            return None
        d = json.loads(p.read_bytes())
        root = self.output / "composition"
        if not root.exists():
            return None  # journal committed immediately before atomic directory move
        if not root.is_dir():
            raise CheckpointError("Invalid composition directory")
        actual = {
            x.relative_to(self.output).as_posix(): digest_file(x)
            for x in root.rglob("*")
            if x.is_file()
        }
        if actual != d["manifest"]:
            raise CheckpointError("Checkpoint composition checksum differs")
        return d

    def composition_put(self, summary, manifest, size):
        if self.enabled:
            atomic(
                self.root / "composition.json",
                encode(
                    {"summary": summary, "manifest": manifest, "size": size}
                ),
            )


def _worker_init(backend):
    global _WORKER_DATA
    _WORKER_DATA = None
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["GEOFATHOM_ATLAS_NUMERIC_BACKEND"] = backend
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1)


def _worker(path, step, kind):
    global _WORKER_DATA
    if _WORKER_DATA is None or _WORKER_DATA[0] != path:
        with open(path, "rb") as f:
            doc, evidence = json.load(f)
        _WORKER_DATA = (path, doc, evidence)
    _, doc, evidence = _WORKER_DATA
    from intelligence.research_figures import render

    return render(view(doc, step, kind), evidence)


def view(report, step, kind):
    return {
        **report,
        "plan": {
            **report["plan"],
            "figure_policy": "selected",
            "figures": [{"kind": kind, "source_step": step}],
        },
    }


@contextmanager
def pool(workers, backend):
    if workers == 1:
        yield None
        return
    # Spawn avoids inheriting unsafe GDAL, CUDA or Matplotlib process state.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_worker_init,
        initargs=(backend,),
    ) as executor:
        yield executor


def ordered_jobs(
    executor, workers, report, evidence, step, kinds, lookup, serial, stats=None
):
    """Bound in-flight image pairs to worker count; preserve source order."""
    stats = {} if stats is None else stats

    def count(key):
        stats[key] = stats.get(key, 0) + 1

    if executor is None:
        for kind in kinds:
            try:
                hit = lookup(kind)
                if hit is None:
                    count("submitted")
                yield kind, hit if hit is not None else (
                    "rendered",
                    serial(view(report, step, kind), evidence),
                ), None
            except Exception as e:
                yield kind, None, e
        return
    with tempfile.TemporaryDirectory(prefix="geofathom-atlas-spool-") as folder:
        path = str(Path(folder) / "source.json")
        # A single verified step is sufficient for every selected recipe.
        atomic(path, encode([report, {step: evidence[step]}]))
        todo = iter(kinds)
        pending = deque()

        def schedule():
            try:
                kind = next(todo)
            except StopIteration:
                return False
            try:
                hit = lookup(kind)
                if hit is None:
                    future = executor.submit(_worker, path, step, kind)
                    count("submitted")
                else:
                    future = None
                pending.append((kind, hit, future, None))
            except Exception as e:
                pending.append((kind, None, None, e))
            return True

        for _ in range(workers):
            if not schedule():
                break
        try:
            while pending:
                kind, hit, future, error = pending.popleft()
                try:
                    result = (
                        hit if future is None else ("rendered", future.result())
                    )
                except Exception as e:
                    result = None
                    error = e
                yield kind, result, error
                schedule()
        finally:
            for _, _, future, _ in pending:
                if future is not None:
                    count("abandoned_prefetch")
                    if future.cancel():
                        count("cancelled_prefetch")
            # Running tasks must finish before the spool is removed.
            for _, _, future, _ in pending:
                if future is not None and not future.cancelled():
                    try:
                        future.result()
                    except Exception:
                        pass
