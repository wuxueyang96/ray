import hashlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest

import ray
from ray._common.test_utils import wait_for_condition
from ray.exceptions import ObjectStoreFullError

MIB = 1024 * 1024

pytestmark = [
    pytest.mark.skipif(
        sys.platform != "linux",
        reason="Plasma physical page reclamation is Linux tmpfs only.",
    )
]


def _get_dir_available_bytes(path: str) -> int:
    vfs = os.statvfs(path)
    return vfs.f_bavail * vfs.f_frsize


def _get_dir_total_bytes(path: str) -> int:
    vfs = os.statvfs(path)
    return vfs.f_blocks * vfs.f_frsize


def _select_reclaim_tmpfs_dir(min_avail_bytes: int) -> str:
    """Picks a tmpfs directory with at least `min_avail_bytes` free for the E2E
    reclaim test. Prefers `RAY_PLASMA_TEST_TMPFS_DIR` when explicitly configured,
    falling back to `/dev/shm` if present with sufficient free space."""
    override_dir = os.environ.get("RAY_PLASMA_TEST_TMPFS_DIR")
    if override_dir:
        if not os.path.isdir(override_dir):
            pytest.skip(f"RAY_PLASMA_TEST_TMPFS_DIR does not exist: {override_dir}")
        avail = _get_dir_available_bytes(override_dir)
        if avail < min_avail_bytes:
            pytest.skip(
                f"RAY_PLASMA_TEST_TMPFS_DIR ({override_dir}) has only "
                f"{avail // MIB} MiB free (< {min_avail_bytes // MIB} MiB required)"
            )
        return os.path.abspath(override_dir)

    if not os.path.isdir("/dev/shm"):
        pytest.skip("/dev/shm is not available")
    avail = _get_dir_available_bytes("/dev/shm")
    if avail < min_avail_bytes:
        pytest.skip(
            f"/dev/shm has only {avail // MIB} MiB available "
            f"(< {min_avail_bytes // MIB} MiB required); set "
            "RAY_PLASMA_TEST_TMPFS_DIR to a larger tmpfs mount"
        )
    return "/dev/shm"


def _acquire_small_tmpfs_dir(min_bytes: int = 96 * MIB, max_bytes: int = 512 * MIB):
    """Returns `(path, mounted_here)` for a size-capped tmpfs directory."""
    small_tmpfs = os.environ.get("RAY_PLASMA_TEST_SMALL_TMPFS_DIR")
    mounted_here = False
    if not small_tmpfs:
        small_tmpfs = tempfile.mkdtemp(prefix="ray_small_tmpfs_")
        proc = subprocess.run(
            ["mount", "-t", "tmpfs", "-o", "size=96m", "tmpfs", small_tmpfs],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            os.rmdir(small_tmpfs)
            pytest.skip(
                "Requires CAP_SYS_ADMIN or RAY_PLASMA_TEST_SMALL_TMPFS_DIR "
                f"for constrained tmpfs test: {proc.stderr.strip()}"
            )
        mounted_here = True

    total_bytes = _get_dir_total_bytes(small_tmpfs)
    if total_bytes < min_bytes or total_bytes > max_bytes:
        if mounted_here:
            subprocess.run(["umount", small_tmpfs], check=False)
            os.rmdir(small_tmpfs)
        pytest.skip(
            f"RAY_PLASMA_TEST_SMALL_TMPFS_DIR ({small_tmpfs}) size "
            f"{total_bytes // MIB} MiB must be between "
            f"{min_bytes // MIB} MiB and {max_bytes // MIB} MiB"
        )
    return os.path.abspath(small_tmpfs), mounted_here


def _release_small_tmpfs_dir(small_tmpfs: str, mounted_here: bool) -> None:
    if mounted_here:
        subprocess.run(["umount", small_tmpfs], check=False)
        os.rmdir(small_tmpfs)


def _find_raylet_primary_plasma_backing_bytes(
    plasma_dir_prefix: str = "/dev/shm",
) -> int:
    """Returns `st_blocks * 512` for the raylet's primary unlinked tmpfs arena fd."""
    node = ray._private.worker._global_node
    assert node is not None
    raylet_proc = node.all_processes["raylet"][0].process
    fd_dir = f"/proc/{raylet_proc.pid}/fd"
    expected_prefix = os.path.join(plasma_dir_prefix, "plasma")
    best_size = -1
    best_backing = -1
    for entry in os.listdir(fd_dir):
        fd_path = os.path.join(fd_dir, entry)
        try:
            target = os.readlink(fd_path)
        except OSError:
            continue
        if target.startswith(expected_prefix):
            try:
                st = os.stat(fd_path)
            except OSError:
                continue
            # Pick the largest matching unlinked tmpfs arena file (the primary
            # arena has st_size ~= object_store_memory).
            if st.st_size > best_size:
                best_size = st.st_size
                best_backing = st.st_blocks * 512
    assert (
        best_backing >= 0
    ), f"Could not locate raylet plasma fd matching {expected_prefix} in {fd_dir}"
    return best_backing


def _make_payload(size_bytes: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=size_bytes, dtype=np.uint8).tobytes()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_disabled_dlfree_keeps_backing_while_enabled_reclaims_and_reuses():
    """Linux E2E:
    1) With trimming disabled (default), releasing/freeing objects does NOT
       materially reduce the primary tmpfs fd's `st_blocks`.
    2) With trimming enabled, backing drops below the pre-trim level, checksums
       of neighboring live objects survive intact, and the removed range can be
       admitted, written, read, and freed again across reuse cycles.
    """
    plasma_dir = _select_reclaim_tmpfs_dir(min_avail_bytes=160 * MIB)

    # Control run: trimming disabled (default).
    try:
        ray.init(
            num_cpus=1,
            object_store_memory=128 * MIB,
            _plasma_directory=plasma_dir,
            _system_config={
                "plasma_physical_trim_enabled": False,
                "automatic_object_spilling_enabled": False,
            },
        )
        live_ref = ray.put(_make_payload(2 * MIB, seed=1))
        disposable = [ray.put(_make_payload(8 * MIB, seed=10 + i)) for i in range(6)]
        backing_while_live = _find_raylet_primary_plasma_backing_bytes(plasma_dir)
        assert backing_while_live >= 48 * MIB

        del disposable
        # Trigger local GC and give raylet time to free chunks.
        ray._private.internal_api.global_gc()
        time.sleep(2.0)
        backing_after_free_disabled = _find_raylet_primary_plasma_backing_bytes(
            plasma_dir
        )
        # dlfree alone does not punch holes in tmpfs.
        assert backing_after_free_disabled >= backing_while_live - 4 * MIB
        assert len(ray.get(live_ref)) == 2 * MIB
    finally:
        ray.shutdown()

    # Enabled run: trimming reclaims physical tmpfs backing, preserves live
    # neighbor checksums, and supports full recommit/reuse.
    try:
        ray.init(
            num_cpus=1,
            object_store_memory=128 * MIB,
            _plasma_directory=plasma_dir,
            _system_config={
                "plasma_physical_trim_enabled": True,
                "plasma_physical_trim_start_ratio": 0.50,
                "plasma_physical_trim_stop_ratio": 0.60,
                "plasma_physical_trim_low_ratio_grace_ms": 500,
                "plasma_physical_trim_check_interval_ms": 200,
                "plasma_physical_trim_quantum_bytes": 16 * MIB,
                "plasma_physical_trim_syscall_bytes": 4 * MIB,
                "automatic_object_spilling_enabled": False,
            },
        )
        live_a_bytes = _make_payload(2 * MIB, seed=101)
        live_b_bytes = _make_payload(2 * MIB, seed=202)
        live_a_hash = _sha256(live_a_bytes)
        live_b_hash = _sha256(live_b_bytes)

        live_a = ray.put(live_a_bytes)
        disposable = [ray.put(_make_payload(8 * MIB, seed=300 + i)) for i in range(6)]
        live_b = ray.put(live_b_bytes)

        backing_peak = _find_raylet_primary_plasma_backing_bytes(plasma_dir)
        assert backing_peak >= 48 * MIB

        # Release disposable objects; trigger GC so dlmalloc frees them.
        del disposable
        ray._private.internal_api.global_gc()

        # Wait for PhysicalPageTrimmer to reclaim tmpfs blocks.
        wait_for_condition(
            lambda: _find_raylet_primary_plasma_backing_bytes(plasma_dir)
            < backing_peak - 24 * MIB,
            timeout=20,
            retry_interval_ms=200,
        )

        # Neighboring live objects must remain byte-for-byte intact.
        assert _sha256(ray.get(live_a)) == live_a_hash
        assert _sha256(ray.get(live_b)) == live_b_hash

        # Re-allocate, write, read, verify checksum, and free again in the
        # previously removed range.
        reuse_bytes = _make_payload(32 * MIB, seed=999)
        reuse_hash = _sha256(reuse_bytes)
        reused = ray.put(reuse_bytes)
        assert _sha256(ray.get(reused)) == reuse_hash
        assert _sha256(ray.get(live_a)) == live_a_hash
        assert _sha256(ray.get(live_b)) == live_b_hash

        backing_reused = _find_raylet_primary_plasma_backing_bytes(plasma_dir)
        assert backing_reused >= 32 * MIB

        del reused
        ray._private.internal_api.global_gc()
        wait_for_condition(
            lambda: _find_raylet_primary_plasma_backing_bytes(plasma_dir)
            < backing_reused - 16 * MIB,
            timeout=20,
            retry_interval_ms=200,
        )
        assert _sha256(ray.get(live_a)) == live_a_hash
        assert _sha256(ray.get(live_b)) == live_b_hash
    finally:
        ray.shutdown()


def test_capacity_exhaustion_returns_object_store_full_instead_of_sigbus():
    """Linux E2E: when a size-capped tmpfs backing directory is exhausted after
    trimming, `ray.put` returns ObjectStoreFullError rather than raising SIGBUS.

    Uses a pre-mounted small tmpfs directory via `RAY_PLASMA_TEST_SMALL_TMPFS_DIR`
    when provided (must be >= 96 MiB and <= 512 MiB so Ray's 75 MiB minimum
    object_store_memory is satisfied), or attempts a temporary 96 MiB tmpfs
    mount when running with CAP_SYS_ADMIN; otherwise skips cleanly.
    """
    small_tmpfs, mounted_here = _acquire_small_tmpfs_dir()
    tmpfs_total_bytes = _get_dir_total_bytes(small_tmpfs)

    filler_path = os.path.join(small_tmpfs, "external_pressure.bin")
    try:
        ray.init(
            num_cpus=1,
            object_store_memory=80 * MIB,
            _plasma_directory=small_tmpfs,
            _system_config={
                "plasma_physical_trim_enabled": True,
                "plasma_physical_trim_start_ratio": 0.50,
                "plasma_physical_trim_stop_ratio": 0.60,
                "plasma_physical_trim_low_ratio_grace_ms": 200,
                "plasma_physical_trim_check_interval_ms": 100,
                "plasma_physical_trim_quantum_bytes": 16 * MIB,
                "plasma_physical_trim_syscall_bytes": 4 * MIB,
                "automatic_object_spilling_enabled": False,
            },
        )
        # Allocate, free, and wait for trimming to return backing to tmpfs.
        ref = ray.put(_make_payload(32 * MIB, seed=7))
        assert _find_raylet_primary_plasma_backing_bytes(small_tmpfs) >= 32 * MIB
        del ref
        ray._private.internal_api.global_gc()
        wait_for_condition(
            lambda: _find_raylet_primary_plasma_backing_bytes(small_tmpfs) < 8 * MIB,
            timeout=20,
            retry_interval_ms=100,
        )

        # Consume remaining tmpfs space from an unrelated file so recommit hits ENOSPC.
        max_chunks = int(tmpfs_total_bytes // MIB) + 16
        with open(filler_path, "wb") as f:
            chunk = b"\x55" * MIB
            for _ in range(max_chunks):
                try:
                    f.write(chunk)
                    f.flush()
                except OSError:
                    break

        # Re-allocating into the removed range must fail cleanly with
        # ObjectStoreFullError (no SIGBUS crash of raylet or worker).
        with pytest.raises(ObjectStoreFullError):
            ray.put(_make_payload(32 * MIB, seed=8))

        # Releasing external tmpfs pressure must allow subsequent puts to succeed,
        # confirming raylet and worker stayed healthy after backing exhaustion.
        os.remove(filler_path)
        recovered_bytes = _make_payload(16 * MIB, seed=9)
        recovered_hash = _sha256(recovered_bytes)
        recovered_ref = ray.put(recovered_bytes)
        assert _sha256(ray.get(recovered_ref)) == recovered_hash
    finally:
        if os.path.exists(filler_path):
            os.remove(filler_path)
        ray.shutdown()
        _release_small_tmpfs_dir(small_tmpfs, mounted_here)


def test_constrained_tmpfs_startup_never_triggers_sigbus():
    """Linux E2E: when a size-capped tmpfs has almost no free space at startup
    (only 4 KiB remaining, enough for the 1-page capability probe, far below
    the 80 MiB object store request), starting Ray with trimming enabled must
    fail closed cleanly via sparse bootstrap ENOSPC and NEVER crash the raylet
    with SIGBUS.
    """
    small_tmpfs, mounted_here = _acquire_small_tmpfs_dir()
    filler_path = os.path.join(small_tmpfs, "startup_pressure.bin")
    # Keep the session temp dir path short so AF_UNIX socket paths stay well
    # under the 107-byte Linux limit even when TMPDIR is a long workspace path.
    base_tmp_dir = (
        os.environ.get("RAY_TMPDIR")
        if os.environ.get("RAY_TMPDIR")
        and len(os.environ["RAY_TMPDIR"]) <= 32
        and os.path.isdir(os.environ["RAY_TMPDIR"])
        else "/tmp"
    )
    session_tmp_dir = tempfile.mkdtemp(prefix="ray_pt_", dir=base_tmp_dir)
    proc = None
    try:
        # Exhaust tmpfs down to the page boundary using unbuffered OS writes,
        # then leave exactly 1 page (4 KiB) free so no buffered write remains
        # pending when truncating.
        page_size = os.sysconf("SC_PAGE_SIZE")
        fd = os.open(filler_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        try:
            filled = 0
            for chunk_size in (MIB, page_size):
                chunk = b"\xAA" * chunk_size
                while True:
                    try:
                        written = os.write(fd, chunk)
                        if written <= 0:
                            break
                        filled += written
                    except OSError:
                        break
            assert filled > page_size
            os.ftruncate(fd, filled - page_size)
        finally:
            os.close(fd)

        # Run startup in a dedicated subprocess placed in its own process group
        # (start_new_session=True) so cleanup can terminate ONLY this test's
        # process tree without ever affecting unrelated Ray instances on the
        # same host.
        script = f"""
import ray
ray.init(
    num_cpus=1,
    object_store_memory={80 * MIB},
    _plasma_directory={small_tmpfs!r},
    _temp_dir={session_tmp_dir!r},
    _system_config={{
        "plasma_physical_trim_enabled": True,
        "automatic_object_spilling_enabled": False,
    }},
)
ray.shutdown()
"""
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        stdout, stderr = proc.communicate(timeout=90)

        # Collect raylet logs produced during this startup attempt.
        raylet_logs = []
        for root, _, files in os.walk(session_tmp_dir):
            for name in files:
                if name in ("raylet.err", "raylet.out"):
                    with open(
                        os.path.join(root, name), "r", encoding="utf-8", errors="replace"
                    ) as log_file:
                        raylet_logs.append(log_file.read())
        combined_raylet_log = "\n".join(raylet_logs)
        assert "SIGBUS" not in combined_raylet_log, combined_raylet_log

        # With only 1 page (4 KiB) free in the tmpfs, the 1-page probe passes
        # and sparse bootstrap MUST fail closed with ENOSPC (never succeed
        # silently, and never crash with SIGBUS / signal 7).
        assert proc.returncode != 0, (
            "Expected constrained tmpfs startup to fail closed, but it succeeded.\n"
            f"stdout:\n{stdout}\n"
            f"stderr:\n{stderr}\n"
            f"raylet_logs:\n{combined_raylet_log}"
        )
        assert proc.returncode not in (
            -signal.SIGBUS,
            128 + signal.SIGBUS,
        ), f"Startup subprocess exited with SIGBUS (code={proc.returncode})"
        assert (
            "Aborting PlasmaStore startup after sparse bootstrap failure"
            in combined_raylet_log
            and "No space left on device" in combined_raylet_log
        ), (
            "Expected fail-closed sparse bootstrap ENOSPC log in raylet logs.\n"
            f"returncode={proc.returncode}\n"
            f"raylet_logs:\n{combined_raylet_log}\n"
            f"stderr:\n{stderr}"
        )
    finally:
        # Clean up ONLY this test's own subprocess group (never run global
        # `ray stop`, which scans all Ray processes across the host).
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        if os.path.exists(filler_path):
            os.remove(filler_path)
        shutil.rmtree(session_tmp_dir, ignore_errors=True)
        _release_small_tmpfs_dir(small_tmpfs, mounted_here)


if __name__ == "__main__":
    sys.exit(pytest.main(["-sv", __file__]))
