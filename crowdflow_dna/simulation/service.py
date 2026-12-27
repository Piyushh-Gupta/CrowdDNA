"""Supervise isolated, time-limited synthetic simulation processes."""

from __future__ import annotations

from collections.abc import Callable
from importlib.util import find_spec
import logging
import multiprocessing
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
import time
from typing import TYPE_CHECKING, BinaryIO, ParamSpec, TypeVar
from uuid import UUID

from .schemas import SimulationResult
from .store import MAX_RESULT_BYTES, RunRequest, SimulationRun, SimulationStore, SweepRequest

if TYPE_CHECKING:
    from crowdflow_dna.api.security import Identity

_log = logging.getLogger(__name__)
_RUN_TIMEOUT_SECONDS = 45.0
_POLL_SECONDS = 0.1
_P = ParamSpec("_P")
_Result = TypeVar("_Result")


class SimulationUnavailable(RuntimeError):
    """The simulation worker or its optional solver is unavailable."""


def _lease(path: Path) -> BinaryIO | None:
    """Keep one supervising service per local SQLite database."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        handle = path.open("a+b")
    except OSError:
        return None
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def _child_deadline(timeout: float) -> None:
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join(timeout)
        os._exit(1)


def _solve_in_child(config_json: str, output: Path, timeout: float) -> None:
    """Run the solver with one numerical thread and a bounded result file."""
    logging.disable(logging.CRITICAL)
    for variable in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    Thread(target=_child_deadline, args=(timeout,), daemon=True).start()
    try:
        # PySocialForce opens a relative log when first imported.
        os.chdir(output.parent)
        from .engine import run_simulation
        from .schemas import SimulationConfig

        config = SimulationConfig.model_validate_json(config_json)
        body = run_simulation(config).model_dump_json().encode("utf-8")
        if len(body) > MAX_RESULT_BYTES:
            raise SystemExit(2)
        output.write_bytes(body)
    except Exception:
        raise SystemExit(1) from None


def _retry_db(action: Callable[_P, _Result], *args: _P.args, **kwargs: _P.kwargs) -> _Result:
    for _ in range(2):
        try:
            return action(*args, **kwargs)
        except sqlite3.OperationalError:
            time.sleep(_POLL_SECONDS)
    return action(*args, **kwargs)


class SimulationService:
    """Track the one local solver process and its persisted work queue."""

    def __init__(self, store: SimulationStore, lock_path: Path, timeout: float = _RUN_TIMEOUT_SECONDS) -> None:
        self.store = store
        self._timeout = timeout
        self._lease = _lease(lock_path)
        self._guard = Lock()
        self._wake = Event()
        self._stop = Event()
        self._cancel = Event()
        self._active: UUID | None = None
        self._thread: Thread | None = None
        if self._lease is not None:
            try:
                _retry_db(self.store.interrupt, restarting=True)
            except sqlite3.Error:
                _log.warning("Simulation queue initialization failed")
                self._lease.close()
                self._lease = None

    def _require_worker(self) -> None:
        if self._lease is None or self._stop.is_set():
            raise SimulationUnavailable("The local simulation worker is unavailable.")

    def submit(self, identity: Identity, payload: RunRequest, *, sweep: SweepRequest | None = None) -> list[SimulationRun]:
        """Freeze an authorized request and start the scheduler if needed."""
        with self._guard:
            self._require_worker()
            if find_spec("pysocialforce") is None:
                raise SimulationUnavailable("PySocialForce is unavailable in the local simulation runtime.")
            runs = self.store.enqueue(identity, payload, sweep=sweep)
            if self._thread is None:
                self._thread = Thread(target=self._schedule, name="crowddna-simulation", daemon=True)
                self._thread.start()
            self._wake.set()
            return runs

    def cancel(self, identity: Identity, run_id: UUID) -> SimulationRun:
        """Persist cancellation before waking the supervisor for the active process."""
        with self._guard:
            run = self.store.cancel(identity, run_id)
            if run.id == self._active:
                self._cancel.set()
            return run

    def _schedule(self) -> None:
        while not self._stop.is_set():
            self._wake.wait()
            self._wake.clear()
            while not self._stop.is_set():
                try:
                    with self._guard:
                        run = _retry_db(self.store.claim_next)
                        if run is None:
                            break
                        self._active = run.id
                        self._cancel.clear()
                    result, error = self._execute(run)
                    if not self._stop.is_set():
                        _retry_db(self.store.finish, run.id, result, error)
                except (sqlite3.Error, SimulationUnavailable):
                    _log.warning("Simulation queue transaction failed")
                    with self._guard:
                        try:
                            _retry_db(self.store.interrupt, restarting=False, failure="The local simulation worker stopped.")
                        except sqlite3.Error:
                            _log.warning("Simulation queue reconciliation failed")
                        finally:
                            self._stop.set()
                finally:
                    with self._guard:
                        self._active = None

    def _execute(self, run: SimulationRun) -> tuple[SimulationResult | None, str | None]:
        if self._stop.is_set() or self._cancel.is_set():
            return None, None
        try:
            with TemporaryDirectory(prefix="crowddna-simulation-") as directory:
                output = Path(directory) / "result.json"
                context = multiprocessing.get_context("spawn")
                process = context.Process(target=_solve_in_child, args=(run.config.model_dump_json(), output, self._timeout),
                                          name="crowddna-simulation-solver", daemon=True)
                deadline = time.monotonic() + self._timeout
                process.start()
                try:
                    next_status_check = time.monotonic() + 0.25
                    while process.is_alive() and not (self._stop.is_set() or self._cancel.is_set()):
                        now = time.monotonic()
                        remaining = deadline - now
                        if remaining <= 0:
                            break
                        if now >= next_status_check:
                            try:
                                if not self.store.is_running(run.id):
                                    return None, None
                            except sqlite3.OperationalError:
                                pass
                            next_status_check = time.monotonic() + 0.25
                        process.join(min(_POLL_SECONDS, remaining))
                    if self._stop.is_set() or self._cancel.is_set():
                        return None, None
                    if time.monotonic() >= deadline:
                        return None, "Simulation exceeded its runtime limit."
                    if process.exitcode == 2:
                        return None, "Simulation result exceeded its storage limit."
                    if process.exitcode != 0:
                        return None, "The synthetic solver could not complete this run."
                    with output.open("rb") as stream:
                        body = stream.read(MAX_RESULT_BYTES + 1)
                    if len(body) > MAX_RESULT_BYTES:
                        return None, "Simulation result exceeded its storage limit."
                    return SimulationResult.model_validate_json(body), None
                finally:
                    if process.is_alive():
                        process.terminate()
                        process.join(1)
                    if process.is_alive():
                        process.kill()
                        process.join(1)
                    if process.is_alive():
                        raise SimulationUnavailable("The local simulation process could not be stopped.")
                    else:
                        process.close()
        except SimulationUnavailable:
            raise
        except (OSError, RuntimeError, ValueError):
            _log.warning("Synthetic solver execution failed")
            return None, "The synthetic solver could not complete this run."

    def stop(self) -> None:
        """Stop the local scheduler and interrupt queued work before releasing the lease."""
        with self._guard:
            self._stop.set()
            self._wake.set()
            thread = self._thread
        if thread is not None:
            thread.join(5)
        if self._lease is not None and (thread is None or not thread.is_alive()):
            try:
                _retry_db(self.store.interrupt, restarting=False)
            except sqlite3.Error:
                _log.warning("Simulation queue shutdown reconciliation failed")
            finally:
                self._lease.close()
                self._lease = None


def make_simulation_service() -> SimulationService:
    """Reconcile interrupted simulation jobs for the local application lifespan."""
    from crowdflow_dna.api.security import security_store

    security = security_store()
    lock_path = security.path.with_name(security.path.name + ".simulation.lock")
    return SimulationService(SimulationStore(security._connect, security._audit), lock_path)
