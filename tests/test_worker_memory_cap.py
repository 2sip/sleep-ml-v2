"""
MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import os
import unittest
from unittest.mock import mock_open, patch

import team_code
from team_code import (
    _collect_patient_data,
    _container_memory_limit_bytes,
    _safe_worker_count,
)


def _routed_open(routes):
    """Build a builtins.open side_effect that routes by path substring.

    routes maps a path substring -> either a string (file contents) or an
    Exception instance/class to raise. Any unmatched path raises
    FileNotFoundError, mirroring an absent cgroup file.
    """
    def side_effect(path, *args, **kwargs):
        for needle, value in routes.items():
            if needle in str(path):
                if isinstance(value, BaseException) or (
                        isinstance(value, type) and
                        issubclass(value, BaseException)):
                    raise value
                return mock_open(read_data=value)()
        raise FileNotFoundError(path)
    return side_effect


def _sysconf(page_size, phys_pages):
    """os.sysconf side_effect returning a controlled physical-RAM product."""
    def side_effect(name):
        if name == 'SC_PAGE_SIZE':
            return page_size
        if name == 'SC_PHYS_PAGES':
            return phys_pages
        raise ValueError(name)
    return side_effect


class TestSafeWorkerCount(unittest.TestCase):
    """The load-bearing min(cpu_quota, memory_budget) worker selection."""

    # ── memory-bound: many/enough cpus, memory is the binding constraint ──────

    def test_memory_bound_8cpu_16gb(self):
        """floor((16 - 2) / 5) = 2, below the 8-cpu cap -> 2."""
        with patch('team_code._container_cpu_count', return_value=8), \
             patch('team_code._container_memory_limit_bytes',
                   return_value=int(16e9)):
            self.assertEqual(_safe_worker_count(), 2)

    def test_memory_bound_10cpu_17gb(self):
        """floor((17.18 - 2) / 5) = 3, below the 10-cpu cap -> 3."""
        with patch('team_code._container_cpu_count', return_value=10), \
             patch('team_code._container_memory_limit_bytes',
                   return_value=int(17.18e9)):
            self.assertEqual(_safe_worker_count(), 3)

    def test_memory_bound_competition_96cpu_16gb(self):
        """The OOM scenario: 96 host cores capped to the 16 GB memory budget."""
        with patch('team_code._container_cpu_count', return_value=96), \
             patch('team_code._container_memory_limit_bytes',
                   return_value=int(16e9)):
            self.assertEqual(_safe_worker_count(), 2)

    # ── cpu-bound: memory allows more workers than there are cpus ──────────────

    def test_cpu_bound_4cpu_64gb(self):
        """Memory budget allows 12 but only 4 cpus -> 4."""
        with patch('team_code._container_cpu_count', return_value=4), \
             patch('team_code._container_memory_limit_bytes',
                   return_value=int(64e9)):
            self.assertEqual(_safe_worker_count(), 4)

    # ── memory undeterminable: keep the CPU-only behaviour ────────────────────

    def test_mem_none_falls_back_to_cpus(self):
        """mem is None -> returns the cpu count unchanged."""
        with patch('team_code._container_cpu_count', return_value=7), \
             patch('team_code._container_memory_limit_bytes',
                   return_value=None):
            self.assertEqual(_safe_worker_count(), 7)

    # ── env overrides (restored via patch.dict) ───────────────────────────────

    def test_env_per_worker_override(self):
        """SLEEP_ML_MEM_PER_WORKER_GB=3 -> floor((16 - 2) / 3) = 4."""
        with patch.dict(os.environ, {'SLEEP_ML_MEM_PER_WORKER_GB': '3'}), \
             patch('team_code._container_cpu_count', return_value=8), \
             patch('team_code._container_memory_limit_bytes',
                   return_value=int(16e9)):
            self.assertEqual(_safe_worker_count(), 4)

    def test_env_reserve_override(self):
        """SLEEP_ML_MEM_RESERVE_GB=4 -> floor((16 - 4) / 5) = 2."""
        with patch.dict(os.environ, {'SLEEP_ML_MEM_RESERVE_GB': '4'}), \
             patch('team_code._container_cpu_count', return_value=8), \
             patch('team_code._container_memory_limit_bytes',
                   return_value=int(16e9)):
            self.assertEqual(_safe_worker_count(), 2)

    # ── floor invariant: never below 1 ────────────────────────────────────────

    def test_floor_never_below_one_tiny_memory(self):
        """3 GB memory yields a zero budget, but the floor keeps it at 1."""
        with patch('team_code._container_cpu_count', return_value=8), \
             patch('team_code._container_memory_limit_bytes',
                   return_value=int(3e9)):
            self.assertEqual(_safe_worker_count(), 1)

    def test_floor_single_cpu(self):
        """A single cpu caps workers at 1 regardless of ample memory."""
        with patch('team_code._container_cpu_count', return_value=1), \
             patch('team_code._container_memory_limit_bytes',
                   return_value=int(64e9)):
            self.assertEqual(_safe_worker_count(), 1)

    # ── anti-OOM regression property ──────────────────────────────────────────

    def test_anti_oom_property_holds(self):
        """chosen_workers * per_worker_gb must stay within (mem_gb - reserve).

        This is THE property that prevents the OOM: on the competition host
        (96 cores, 16 GB, default 5 GB/worker, 2 GB reserve) the memory
        footprint of the chosen workers must fit the 14 GB budget.
        """
        mem_bytes = int(16e9)
        with patch('team_code._container_cpu_count', return_value=96), \
             patch('team_code._container_memory_limit_bytes',
                   return_value=mem_bytes):
            workers = _safe_worker_count()
        per_worker_gb, reserve_gb = 5, 2
        mem_gb = mem_bytes / 1e9
        self.assertLessEqual(workers * per_worker_gb, mem_gb - reserve_gb)
        self.assertEqual(workers, 2)


class TestContainerMemoryLimitBytes(unittest.TestCase):
    """cgroup v2 -> v1 (with sentinel / >=phys guards) -> physical RAM parsing."""

    # ── cgroup v2 ─────────────────────────────────────────────────────────────

    def test_cgroupv2_numeric_limit(self):
        """A numeric memory.max is returned verbatim."""
        with patch('builtins.open',
                   side_effect=_routed_open({'memory.max': '16000000000'})):
            self.assertEqual(_container_memory_limit_bytes(), 16000000000)

    def test_cgroupv2_max_falls_through(self):
        """memory.max == 'max' means no limit -> must NOT return that value.

        v1 is absent and os.sysconf is suppressed, so the only way the result
        is None is if 'max' correctly fell through both later branches.
        """
        with patch('builtins.open',
                   side_effect=_routed_open({'memory.max': 'max'})), \
             patch('os.sysconf', side_effect=ValueError):
            self.assertIsNone(_container_memory_limit_bytes())

    # ── cgroup v1 ─────────────────────────────────────────────────────────────

    def test_cgroupv1_numeric_limit(self):
        """v2 absent -> read v1 memory.limit_in_bytes; below phys -> returned."""
        routes = {
            'memory.max': FileNotFoundError,
            'memory.limit_in_bytes': '8000000000',
        }
        with patch('builtins.open', side_effect=_routed_open(routes)), \
             patch('os.sysconf', side_effect=_sysconf(1, int(64e9))):
            self.assertEqual(_container_memory_limit_bytes(), 8000000000)

    def test_cgroupv1_huge_sentinel_falls_through(self):
        """The 0x7FFFFFFFFFFFF000 'unlimited' sentinel is treated as no limit.

        os.sysconf is suppressed so a correct fall-through yields None (the
        sentinel value itself must never be returned).
        """
        sentinel = 9223372036854771712  # 0x7FFFFFFFFFFFF000
        routes = {
            'memory.max': FileNotFoundError,
            'memory.limit_in_bytes': str(sentinel),
        }
        with patch('builtins.open', side_effect=_routed_open(routes)), \
             patch('os.sysconf', side_effect=ValueError):
            result = _container_memory_limit_bytes()
        self.assertIsNone(result)
        self.assertNotEqual(result, sentinel)

    def test_cgroupv1_at_or_above_physical_falls_through(self):
        """A v1 limit >= physical RAM is 'no limit' -> falls to physical RAM.

        phys is mocked to 16 GB and the v1 limit is 64 GB, so the branch must
        reject the limit and return the physical fallback (16 GB), not 64 GB.
        """
        phys = int(16e9)
        routes = {
            'memory.max': FileNotFoundError,
            'memory.limit_in_bytes': '64000000000',
        }
        with patch('builtins.open', side_effect=_routed_open(routes)), \
             patch('os.sysconf', side_effect=_sysconf(1, phys)):
            result = _container_memory_limit_bytes()
        self.assertEqual(result, phys)
        self.assertNotEqual(result, 64000000000)

    # ── physical-RAM fallback ─────────────────────────────────────────────────

    def test_no_cgroup_falls_back_to_physical(self):
        """Both cgroup files absent -> physical RAM via os.sysconf."""
        with patch('builtins.open', side_effect=FileNotFoundError), \
             patch('os.sysconf', side_effect=_sysconf(4096, 4_000_000)):
            self.assertEqual(_container_memory_limit_bytes(), 4096 * 4_000_000)

    def test_no_cgroup_no_sysconf_returns_none(self):
        """Everything undeterminable -> None (and does not crash)."""
        with patch('builtins.open', side_effect=FileNotFoundError), \
             patch('os.sysconf', side_effect=ValueError):
            self.assertIsNone(_container_memory_limit_bytes())

    def test_real_host_does_not_crash(self):
        """On the real (unmocked) host it returns a positive int or None."""
        result = _container_memory_limit_bytes()
        self.assertTrue(result is None or (isinstance(result, int) and result > 0))


class _RecordingExecutor:
    """A ProcessPoolExecutor stand-in that records max_workers and no-ops map."""

    last_max_workers = None

    def __init__(self, max_workers=None):
        _RecordingExecutor.last_max_workers = max_workers

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, *iterables):
        return iter(())


class TestCollectPatientDataWorkerPrecedence(unittest.TestCase):
    """SLEEP_ML_MAX_WORKERS override wins verbatim; else _safe_worker_count()."""

    def setUp(self):
        _RecordingExecutor.last_max_workers = None

    def _run_collect(self):
        # Empty patient list -> executor.map iterates nothing; we only care
        # about the max_workers the executor was constructed with.
        with patch('concurrent.futures.ProcessPoolExecutor',
                   _RecordingExecutor):
            _collect_patient_data(
                data_folder='/nonexistent',
                patients=[],
                label_demo_lookup={},
                verbose=False,
            )
        return _RecordingExecutor.last_max_workers

    def test_env_override_used_verbatim(self):
        """SLEEP_ML_MAX_WORKERS=7 is passed straight through, no memory math."""
        with patch.dict(os.environ, {'SLEEP_ML_MAX_WORKERS': '7'}), \
             patch('team_code._safe_worker_count',
                   side_effect=AssertionError('must not be called')):
            self.assertEqual(self._run_collect(), 7)

    def test_no_override_uses_safe_worker_count(self):
        """Unset override -> the memory-aware _safe_worker_count() is used."""
        env = dict(os.environ)
        env.pop('SLEEP_ML_MAX_WORKERS', None)
        with patch.dict(os.environ, env, clear=True), \
             patch('team_code._safe_worker_count', return_value=3) as sw:
            result = self._run_collect()
        sw.assert_called_once()
        self.assertEqual(result, 3)


if __name__ == '__main__':
    unittest.main()
