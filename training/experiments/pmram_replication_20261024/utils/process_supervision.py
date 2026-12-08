"""Bounded atomic JSON I/O and child supervision for active experiment tools.

The retry policy addresses transient Windows sharing/permission failures. It
does not change training, checkpoints, selection rules, or historical metadata.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
_WINDOWS = sys.platform == "win32"
_REPLACE_RETRY_DELAYS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8)
_TRANSIENT_WINERRORS = frozenset((5, 32, 33))


def _transient_windows_error(error: OSError) -> bool:
    if not _WINDOWS:
        return False
    winerror = getattr(error, "winerror", None)
    if winerror is not None:
        return winerror in _TRANSIENT_WINERRORS
    return isinstance(error, PermissionError)


def _retry_windows_operation(operation) -> None:
    """At most seven attempts / 1.57 seconds of backoff; errors stay visible."""
    delays = iter(_REPLACE_RETRY_DELAYS)
    while True:
        try:
            operation()
            return
        except OSError as error:
            if not _transient_windows_error(error):
                raise
            delay = next(delays, None)
            if delay is None:
                raise
            time.sleep(delay)


def atomic_json_dump(value, path) -> None:
    """Replace a JSON file atomically, with bounded Windows sharing retries.

    The temporary file is on the destination filesystem. On failure the old
    destination remains intact; there is no delete-first or in-place fallback.
    JSON formatting matches the historical helper (indent=2, sort_keys=True).
    """
    serialized = json.dumps(value, indent=2, sort_keys=True)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    primary_error = None
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(serialized)
        _retry_windows_operation(lambda: os.replace(temporary, destination))
    except BaseException as error:
        primary_error = error
        raise
    finally:
        try:
            _retry_windows_operation(lambda: temporary.unlink(missing_ok=True))
        except OSError as cleanup_error:
            if primary_error is None:
                raise
            primary_error.add_note(
                f"Temporary JSON cleanup also failed: {temporary}: {cleanup_error}"
            )


def _terminate_and_reap(child, timeout: float) -> None:
    if child.poll() is None:
        try:
            child.terminate()
        except OSError:
            # A process can exit between poll() and terminate(). An error for
            # a still-live child must remain visible to the caller.
            if child.poll() is None:
                raise
    try:
        child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=timeout)


def run_child(command, log_path, state, state_path, *, heartbeat_seconds=5.0,
              stop_timeout_seconds=10.0) -> None:
    """Run one worker with protected initial/heartbeat writes and bounded reap.

    A supervision failure terminates this worker and propagates the original
    error. The caller owns final queue status and lock release. Existing logs
    are never overwritten. Optional timing arguments are for CPU-only tests.
    """
    if heartbeat_seconds <= 0 or stop_timeout_seconds <= 0:
        raise ValueError("Child supervision intervals must be positive")
    log_path = Path(log_path).resolve()
    relative_log = log_path.relative_to(ROOT.resolve()).as_posix()
    child = None
    with log_path.open("x", encoding="utf-8") as log:
        try:
            child = subprocess.Popen(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED": "1",
                     "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8",
                     "MSLKNET_BRISC_OUTPUT_ROOT": str(ROOT / "outputs/brisc2025")},
            )
            state.update(child_pid=child.pid, current_log=relative_log)
            # This write belongs inside the cleanup boundary too: a failure
            # immediately after Popen must not leave an orphan worker.
            atomic_json_dump(state, state_path)
            while child.poll() is None:
                state["heartbeat_utc"] = datetime.now(timezone.utc).isoformat()
                atomic_json_dump(state, state_path)
                time.sleep(heartbeat_seconds)
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, command)
        except BaseException as error:
            if child is not None:
                try:
                    _terminate_and_reap(child, stop_timeout_seconds)
                except BaseException as cleanup_error:
                    state["child_cleanup_error"] = (
                        f"{type(cleanup_error).__name__}: {cleanup_error}"
                    )
                    error.add_note(f"Child cleanup also failed: {cleanup_error}")
            raise
        finally:
            # Retain a PID when cleanup failed and the worker is still alive;
            # never make the controller falsely report that no child exists.
            if child is None or child.poll() is not None:
                state["child_pid"] = None



def finalize_state_and_lock(state, state_path, lock_path, owner) -> None:
    """Save final status and release only an owned lock after confirmed child exit.

    run_child clears child_pid only after the process is reaped. A retained PID
    therefore keeps the GPU lock for inspection, including cleanup failures.
    """
    state_path, lock_path = Path(state_path), Path(lock_path)
    safe_to_release = state.get("child_pid") is None
    if not safe_to_release:
        state["locks_retained_for_child_inspection"] = True
    write_error = None
    try:
        if state_path.parent.is_dir():
            atomic_json_dump(state, state_path)
    except BaseException as error:
        write_error = error
        raise
    finally:
        if safe_to_release:
            try:
                if lock_path.is_file():
                    record = json.loads(lock_path.read_text(encoding="utf-8"))
                    if record == owner:
                        lock_path.unlink()
            except BaseException as cleanup_error:
                if write_error is None:
                    raise
                write_error.add_note(
                    f"Owned-lock cleanup also failed; inspect retained lock: {cleanup_error}"
                )
