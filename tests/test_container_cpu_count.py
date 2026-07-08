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

import unittest
from unittest.mock import mock_open, patch

from team_code import _container_cpu_count


class TestContainerCpuCount(unittest.TestCase):

    # ── cgroup v2 ────────────────────────────────────────────────────────────

    def test_cgroupv2_quota_set(self):
        """Reads quota/period from /sys/fs/cgroup/cpu.max and computes ratio."""
        m = mock_open(read_data='400000 100000')
        with patch('builtins.open', m):
            self.assertEqual(_container_cpu_count(), 4)

    def test_cgroupv2_quota_rounds(self):
        """Fractional CPU counts are rounded to nearest int."""
        m = mock_open(read_data='150000 100000')
        with patch('builtins.open', m):
            self.assertEqual(_container_cpu_count(), 2)  # round(1.5) = 2

    def test_cgroupv2_max_falls_through(self):
        """'max' quota means no limit — must fall through to os.cpu_count().

        sched_getaffinity is also suppressed: on Linux it exists and would
        intercept the fallback before os.cpu_count() is reached.
        """
        v2_open = mock_open(read_data='max 100000')
        def side_effect(path, *a, **kw):
            if 'cpu.max' in path:
                return v2_open()
            raise FileNotFoundError(path)
        with patch('builtins.open', side_effect=side_effect), \
             patch('os.sched_getaffinity', side_effect=AttributeError, create=True), \
             patch('os.cpu_count', return_value=8):
            result = _container_cpu_count()
        self.assertEqual(result, 8)

    def test_cgroupv2_minimum_one(self):
        """Even a tiny quota never returns less than 1."""
        m = mock_open(read_data='10000 100000')
        with patch('builtins.open', m):
            self.assertGreaterEqual(_container_cpu_count(), 1)

    # ── cgroup v1 ────────────────────────────────────────────────────────────

    def test_cgroupv1_quota_set(self):
        """Falls through from v2 FileNotFoundError and reads cgroup v1 files."""
        call_count = {'n': 0}
        quota_data = '200000'
        period_data = '100000'

        def side_effect(path, *a, **kw):
            if 'cpu.max' in path:
                raise FileNotFoundError(path)
            if 'quota' in path:
                return mock_open(read_data=quota_data)()
            if 'period' in path:
                return mock_open(read_data=period_data)()
            raise FileNotFoundError(path)

        with patch('builtins.open', side_effect=side_effect):
            result = _container_cpu_count()
        self.assertEqual(result, 2)

    def test_cgroupv1_negative_quota_falls_through(self):
        """-1 quota (unlimited) must fall through to os.cpu_count().

        sched_getaffinity is also suppressed: on Linux it exists and would
        intercept the fallback before os.cpu_count() is reached.
        """
        def side_effect(path, *a, **kw):
            if 'cpu.max' in path:
                raise FileNotFoundError(path)
            if 'quota' in path:
                return mock_open(read_data='-1')()
            if 'period' in path:
                return mock_open(read_data='100000')()
            raise FileNotFoundError(path)

        with patch('builtins.open', side_effect=side_effect), \
             patch('os.sched_getaffinity', side_effect=AttributeError, create=True), \
             patch('os.cpu_count', return_value=6):
            result = _container_cpu_count()
        self.assertEqual(result, 6)

    # ── sched_getaffinity fallback ────────────────────────────────────────────

    def test_affinity_fallback(self):
        """When cgroup files are absent, falls back to sched_getaffinity."""
        with patch('builtins.open', side_effect=FileNotFoundError):
            with patch('os.sched_getaffinity', return_value={0, 1, 2, 3}, create=True):
                result = _container_cpu_count()
        self.assertEqual(result, 4)

    # ── os.cpu_count() last-resort fallback ──────────────────────────────────

    def test_cpu_count_fallback(self):
        """When all cgroup paths fail and sched_getaffinity is absent, uses os.cpu_count()."""
        with patch('builtins.open', side_effect=FileNotFoundError):
            with patch('os.sched_getaffinity', side_effect=AttributeError, create=True):
                with patch('os.cpu_count', return_value=12):
                    result = _container_cpu_count()
        self.assertEqual(result, 12)

    def test_cpu_count_none_returns_one(self):
        """os.cpu_count() can return None on some platforms — must not return 0."""
        with patch('builtins.open', side_effect=FileNotFoundError):
            with patch('os.sched_getaffinity', side_effect=AttributeError, create=True):
                with patch('os.cpu_count', return_value=None):
                    result = _container_cpu_count()
        self.assertEqual(result, 1)

    # ── always-positive invariant ─────────────────────────────────────────────

    def test_always_returns_at_least_one(self):
        """Return value is always >= 1 regardless of cgroup content."""
        with patch('builtins.open', mock_open(read_data='0 100000')):
            result = _container_cpu_count()
        self.assertGreaterEqual(result, 1)


if __name__ == '__main__':
    unittest.main()
