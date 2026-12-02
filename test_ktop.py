#!/usr/bin/env python3
"""
Tests for ktop. Standard library only, like ktop itself:

    python3 test_ktop.py

These cover the things that break silently: the column arithmetic (a row
that is one character wide breaks the whole box), the classifier's
verdict table, the parsers that read nvidia-smi and DCGM output, and the
log's shape. They do not need a GPU.
"""

import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import re
import tempfile
import time
import unittest

ANSI = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")
HERE = os.path.dirname(os.path.abspath(__file__))


def load_ktop():
    """Import ktop, which has no .py extension."""
    loader = importlib.machinery.SourceFileLoader("ktop", os.path.join(HERE, "ktop"))
    spec = importlib.util.spec_from_loader("ktop", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)

    return module


k = load_ktop()


def plain(text):
    return ANSI.sub("", text)


def render(**kwargs):
    """Draw one frame and return its lines, stripped of colour."""
    frame = io.StringIO()

    with contextlib.redirect_stdout(frame):
        k.draw(**kwargs)

    return plain(frame.getvalue()).splitlines()


GPU = {
    "name": "A100",
    "util": 97.0,
    "mem_used": 8900.0,
    "mem_total": 40960.0,
    "power": 365.0,
    "power_limit": 400.0,
    "temp": 68.0,
    "clock": 1410.0,
    "throttle": {"thermal": False, "power": False},
}

DCGM = {"smact": 88.6, "smocc": 35.4, "tensor": 3.2, "dram": 19.5, "fp32": 53.4}


def frame_args(**overrides):
    args = {
        "cpu": 150.0,
        "threads": 12,
        "ram": (10.1, 83.5),
        "gpu": dict(GPU),
        "dcgm": dict(DCGM),
        "io": (0, 519500),
        "index": 0,
        "interval": 1.0,
        "cpu_max": 70.0,
        "cpu_pegged": 0,
        "procs": [],
        "history": {"cpu": [150.0] * 40, "smact": [88.6] * 40},
        "wide": False,
    }
    args.update(overrides)

    return args


class TestLayout(unittest.TestCase):
    """Every bordered row must be exactly as wide as the layout claims."""

    def widths(self, **overrides):
        lines = render(**frame_args(**overrides))
        return {len(line) for line in lines if line.startswith(("|", "+"))}

    def test_compact_rows_are_uniform(self):
        self.assertEqual(self.widths(wide=False), {k.COMPACT_WIDTH})

    def test_wide_rows_are_uniform(self):
        self.assertEqual(self.widths(wide=True), {k.WIDE_WIDTH})

    def test_worst_case_values_do_not_overflow(self):
        """Biggest plausible numbers in every field, both layouts."""
        gpu = dict(GPU, mem_used=40959.0, power=400.0, temp=100.0)
        worst = dict(
            cpu=9600.0,
            threads=96,
            ram=(999.9, 999.9),
            gpu=gpu,
            dcgm={"smact": 100.0, "smocc": 100.0, "tensor": 100.0,
                  "dram": 100.0, "fp32": 100.0},
            io=(1023.0 * 1024, 1023.0 * 1024),
            cpu_max=100.0,
            cpu_pegged=96,
            procs=[
                (123456, 40959.0, "python3.12 " + "x" * 200, 100.0),
                (2, 1.0, "b", 50.0),
                (3, 1.0, "c", 50.0),
                (4, 1.0, "d", 50.0),
            ],
        )

        for wide in (False, True):
            expected = k.WIDE_WIDTH if wide else k.COMPACT_WIDTH
            self.assertEqual(self.widths(wide=wide, **worst), {expected})

    def test_session_summary_never_overflows(self):
        """Longest verdict names plus churn must still fit the wide row."""
        session = {
            "start": k.time.monotonic() - 3600,
            "fed": 100.0 * 900,
            "total": 900,
            "verdicts": {"occupancy-limited": 900},
            "pids": set(range(1000, 1132)),
        }
        self.assertEqual(
            self.widths(wide=True, session=session), {k.WIDE_WIDTH}
        )

    def test_missing_gpu_and_dcgm_still_render(self):
        for wide in (False, True):
            expected = k.WIDE_WIDTH if wide else k.COMPACT_WIDTH
            self.assertEqual(
                self.widths(wide=wide, gpu=None, dcgm=None), {expected}
            )

    def test_proc_rows_appear_only_when_processes_exist(self):
        without = render(**frame_args())
        self.assertFalse(any("PROC" in line for line in without))

        with_proc = render(**frame_args(procs=[(1, 1024.0, "train.py", 50.0)]))
        self.assertTrue(any("PROC" in line for line in with_proc))

    def test_sm_percent_omitted_when_unavailable(self):
        """pmon reports '-' for some processes; show VRAM alone, not 0%."""
        lines = render(**frame_args(procs=[(1, 1024.0, "train.py", None)]))
        proc = next(line for line in lines if "PROC" in line)
        self.assertIn("1.0G", proc)
        self.assertNotIn("%", proc)


class TestMultiGpu(unittest.TestCase):
    """Four cards: the layout, the verdicts, and the session shares."""

    def gpus(self):
        return {
            i: dict(GPU, uuid=f"GPU-{i}", mem_used=used, mem_total=81920.0,
                    temp=temp)
            for i, used, temp in (
                (0, 39000.0, 71.0), (1, 39100.0, 69.0),
                (2, 0.0, 34.0), (3, 39050.0, 52.0),
            )
        }

    def dcgms(self):
        return {
            0: dict(DCGM, smact=95.7), 1: dict(DCGM, smact=94.8),
            2: dict(DCGM, smact=0.0, smocc=0.0, tensor=0.0, dram=0.0,
                    fp32=0.0),
            3: dict(DCGM, smact=54.5),
        }

    def render_multi(self, wide, session=None, procs=None):
        frame = io.StringIO()

        with contextlib.redirect_stdout(frame):
            verdicts = k.draw_multi(
                cpu=150.0, threads=12, ram=(10.1, 83.5), gpus=self.gpus(),
                dcgms=self.dcgms(), io=(0, 0), interval=1.0,
                procs=procs if procs is not None else {
                    0: [(1, 39000.0, "train.py", 99.0)],
                    1: [(2, 39100.0, "train.py", 98.0)],
                    2: [],
                    3: [(4, 39050.0, "train.py", 54.0)],
                },
                history={}, wide=wide, cpu_max=100.0, cpu_pegged=1,
                session=session,
            )

        lines = plain(frame.getvalue()).splitlines()

        return lines, verdicts

    def test_every_row_is_exactly_the_layout_width(self):
        for wide in (False, True):
            lines, _ = self.render_multi(wide)
            expected = k.WIDE_WIDTH if wide else k.COMPACT_WIDTH
            widths = {len(l) for l in lines if l.startswith(("|", "+"))}
            self.assertEqual(widths, {expected})

    def test_one_row_per_card(self):
        lines, _ = self.render_multi(wide=False)

        for i in range(4):
            self.assertTrue(any(l.startswith(f"| GPU{i} ") for l in lines))

    def test_unused_card_is_idle_not_the_hosts_verdict(self):
        """GPU2 has no process; a pegged host core is not its problem."""
        _, verdicts = self.render_multi(wide=False)
        self.assertEqual(verdicts[2], "idle")
        self.assertEqual(verdicts[0], "gpu-compute")

    def test_busy_count_shows_imbalance(self):
        session = {"start": k.time.monotonic(), "fed": 0.0, "total": 0,
                   "verdicts": {}, "pids": set()}
        self.render_multi(wide=False, session=session)
        lines, _ = self.render_multi(wide=False, session=session)
        row = next(l for l in lines if "SESSION" in l)
        self.assertIn("busy 3/4", row)

    def test_shares_are_of_card_samples_not_ticks(self):
        """Four cards agreeing must not read as 400%."""
        session = {"start": k.time.monotonic(), "fed": 0.0, "total": 0,
                   "verdicts": {}, "pids": set()}

        for _ in range(3):
            self.render_multi(wide=False, session=session)

        diagnosis = k.session_summary(session)
        self.assertLessEqual(diagnosis["limit_pct"], 100.0)
        self.assertEqual(diagnosis["limit"], "gpu-compute")
        self.assertEqual(diagnosis["limit_pct"], 50.0)   # 2 of 4 cards

    def test_dmon_rows_are_keyed_by_gpu(self):
        rows = [
            "GPU 0     0.957        0.671        0.046        0.468  0.076",
            "GPU 3     0.545        0.169        0.001        0.084  0.078",
        ]
        parsed = dict(k.parse_dmon_line(r) for r in rows)
        self.assertEqual(sorted(parsed), [0, 3])
        self.assertAlmostEqual(parsed[3]["smact"], 54.5, places=1)

    def test_gpu_row_parsing(self):
        row = ("0, GPU-abc, NVIDIA A100-SXM4-80GB, 99, 39000, 81920, "
               "382.00, 400.00, 71, 1410")
        index, stats = k.parse_gpu_row(row)
        self.assertEqual(index, 0)
        self.assertEqual(stats["uuid"], "GPU-abc")
        self.assertEqual(stats["name"], "A100")      # trimmed for display
        self.assertEqual(stats["mem_total"], 81920.0)


class TestClassify(unittest.TestCase):
    """The verdict table: inputs chosen so each branch is reachable."""

    def verdict(self, **overrides):
        args = {
            "gpu": dict(GPU),
            "dcgm": dict(DCGM),
            "cpu": 150.0,
            "threads": 12,
            "io": (0, 0),
            "cpu_max": 50.0,
            "cpu_pegged": 0,
        }
        args.update(overrides)

        return k.classify(**args)[0]

    def test_no_dcgm_is_unavailable(self):
        self.assertEqual(self.verdict(dcgm=None), "unavailable")

    def test_idle(self):
        quiet = dict(DCGM, smact=0.0, fp32=0.0)
        self.assertEqual(
            self.verdict(dcgm=quiet, cpu=12.0, cpu_max=5.0), "idle"
        )

    def test_memory_bandwidth_outranks_compute(self):
        self.assertEqual(
            self.verdict(dcgm=dict(DCGM, smact=96.0, dram=81.7)),
            "vram-bandwidth",
        )

    def test_tensor_bound(self):
        self.assertEqual(
            self.verdict(dcgm=dict(DCGM, smact=95.0, tensor=55.0)),
            "tensor-bound",
        )

    def test_occupancy_limited(self):
        self.assertEqual(
            self.verdict(dcgm=dict(DCGM, smact=95.0, smocc=5.0)),
            "occupancy-limited",
        )

    def test_gpu_compute_names_the_slow_path(self):
        """High FP32 with idle tensor cores is the actionable case."""
        verdict, detail, _ = k.classify(
            gpu=dict(GPU), dcgm=dict(DCGM, smact=95.0), cpu=150.0,
            threads=12, io=(0, 0), cpu_max=50.0, cpu_pegged=0,
        )
        self.assertEqual(verdict, "gpu-compute")
        self.assertIn("FP32 53%", detail)

        # When FP32 has its own column, the detail must not repeat it.
        _, wide_detail, _ = k.classify(
            gpu=dict(GPU), dcgm=dict(DCGM, smact=95.0), cpu=150.0,
            threads=12, io=(0, 0), cpu_max=50.0, cpu_pegged=0,
            fp32_shown=True,
        )
        self.assertNotIn("FP32", wide_detail)

    def test_one_pegged_core_is_serial_not_cpu_bound(self):
        """150% means two cores at 75% or one pegged. Only one is serial."""
        busy = dict(DCGM, smact=20.0)
        self.assertEqual(
            self.verdict(dcgm=busy, cpu=150.0, cpu_max=75.0, cpu_pegged=0),
            "sync-bound",
        )
        self.assertEqual(
            self.verdict(dcgm=busy, cpu=150.0, cpu_max=100.0, cpu_pegged=1),
            "serial-bound",
        )

    def test_several_pegged_cores_on_a_box_with_spare_cpu_are_serial(self):
        """
        Nine cores pegged out of 48 is nine processes that cannot use more
        than one each, not a machine out of CPU. Calling it "cpu-bound" sent
        a real campaign looking for more cores while 36 sat idle; the fix was
        to put more work on each card.
        """
        verdict, detail, _ = k.classify(
            gpu=dict(GPU), dcgm=dict(DCGM, smact=20.0), cpu=900.0,
            threads=40, io=(0, 0), cpu_max=100.0, cpu_pegged=9)

        self.assertEqual(verdict, "serial-bound")
        self.assertIn("9 processes", detail)

    def test_a_box_actually_out_of_cpu_is_still_cpu_bound(self):
        """Machine-wide saturation is tested first and still wins."""
        self.assertEqual(
            self.verdict(
                dcgm=dict(DCGM, smact=20.0),
                cpu=4600.0, cpu_max=100.0, cpu_pegged=46,
            ),
            "cpu-bound",
        )

    def test_saturated_host(self):
        self.assertEqual(
            self.verdict(
                dcgm=dict(DCGM, smact=20.0),
                cpu=1190.0, cpu_max=100.0, cpu_pegged=12,
            ),
            "cpu-bound",
        )

    def test_io_bound(self):
        self.assertEqual(
            self.verdict(
                dcgm=dict(DCGM, smact=20.0), io=(300 * 1024**2, 0)
            ),
            "io-bound",
        )

    def test_throttling_outranks_pipe_verdicts(self):
        hot = dict(GPU, throttle={"thermal": True, "power": False})
        self.assertEqual(
            self.verdict(gpu=hot, dcgm=dict(DCGM, smact=95.0)),
            "thermal-throttled",
        )

        capped = dict(GPU, throttle={"thermal": False, "power": True})
        self.assertEqual(
            self.verdict(gpu=capped, dcgm=dict(DCGM, smact=95.0)),
            "power-capped",
        )

    def test_unknown_throttle_fires_nothing(self):
        """Drivers that renamed the fields must not produce a verdict."""
        unknown = dict(GPU, throttle=None)
        self.assertEqual(
            self.verdict(gpu=unknown, dcgm=dict(DCGM, smact=95.0)),
            "gpu-compute",
        )

    def test_held_vram_is_named_when_gpu_is_unused(self):
        parked = dict(GPU, mem_used=39000.0)
        verdict, detail, _ = k.classify(
            gpu=parked, dcgm=dict(DCGM, smact=0.0, fp32=0.0), cpu=160.0,
            threads=12, io=(0, 0), cpu_max=70.0, cpu_pegged=0,
        )
        self.assertEqual(verdict, "underutilized")
        self.assertIn("38.1G held", detail)


class TestParsers(unittest.TestCase):

    def test_dmon_line(self):
        line = "GPU 0     0.969        0.826        0.006        0.208   0.534"
        sample = k.parse_dmon_line(line, 0)
        self.assertAlmostEqual(sample["smact"], 96.9, places=1)
        self.assertAlmostEqual(sample["fp32"], 53.4, places=1)

    def test_dmon_line_without_fp32_column(self):
        """Older DCGM reports four fields; the rest must still work."""
        line = "GPU 0     0.969        0.826        0.006        0.208"
        sample = k.parse_dmon_line(line, 0)
        self.assertAlmostEqual(sample["smact"], 96.9, places=1)
        self.assertIsNone(sample["fp32"])

    def test_dmon_ignores_headers_and_other_gpus(self):
        self.assertIsNone(k.parse_dmon_line("#Entity   SMACT", 0))
        self.assertIsNone(
            k.parse_dmon_line("GPU 1  0.1  0.1  0.1  0.1  0.1", 0)
        )

    def test_throttle(self):
        self.assertIsNone(k.parse_throttle([]))
        self.assertEqual(
            k.parse_throttle(["Not Active"] * 4),
            {"thermal": False, "power": False},
        )
        self.assertEqual(
            k.parse_throttle(["Active", "Not Active", "Not Active", "Not Active"]),
            {"thermal": True, "power": False},
        )
        self.assertEqual(
            k.parse_throttle(["Not Active", "Not Active", "Active", "Not Active"]),
            {"thermal": False, "power": True},
        )

    def test_busy_percent(self):
        # One window: 100 jiffies total, 25 idle.
        self.assertAlmostEqual(k.busy_percent((0, 0), (25, 100)), 75.0)
        # A counter that did not move must not divide by zero.
        self.assertEqual(k.busy_percent((5, 10), (5, 10)), 0.0)

    def test_format_rate_stays_within_its_column(self):
        for value in (0, 999, 1024, 1024**2, 1023.0 * 1024**3):
            self.assertLessEqual(len(k.format_rate(value)), 11)

    def test_clip_preserves_colour_codes(self):
        coloured = k.c("abcdef", k.GREEN)
        self.assertEqual(k.visible_len(k.clip(coloured, 3)), 3)


class TestSparkline(unittest.TestCase):

    def test_fills_left_to_right(self):
        self.assertEqual(len(k.sparkline([50.0] * 3, 100, 8)), 8)
        self.assertTrue(k.sparkline([50.0] * 3, 100, 8).endswith("  "))

    def test_scales_to_top(self):
        self.assertEqual(k.sparkline([100.0], 100, 1), k.SPARK[-1])
        self.assertEqual(k.sparkline([0.0], 100, 1), k.SPARK[0])

    def test_zero_top_does_not_divide_by_zero(self):
        self.assertEqual(k.sparkline([5.0], 0, 1), k.SPARK[0])

    def test_buckets_average_and_extend_the_span(self):
        """With bucket=5 each glyph is the mean of five samples."""
        values = [0.0] * 5 + [100.0] * 5
        bars = k.sparkline(values, 100, length=2, bucket=5)
        self.assertEqual(bars, k.SPARK[0] + k.SPARK[-1])

    def test_history_holds_the_longest_span(self):
        widest = 2 * k.SPARK_LEN * k.SPARK_BUCKETS[-1]
        self.assertGreaterEqual(k.HISTORY_LEN, widest)


class TestSampleLog(unittest.TestCase):

    def record(self, **overrides):
        args = {
            "when": "2026-11-30T06:00:00+0000",
            "index": 0,
            "gpu": dict(GPU),
            "dcgm": dict(DCGM),
            "cpu": 150.0,
            "cpu_max": 70.0,
            "cpu_pegged": 0,
            "threads": 12,
            "ram": (10.1, 83.5),
            "io": (0, 1024),
            "procs": [],
            "verdict": "gpu-compute",
            "detail": "GPU SMs saturated",
            "session": None,
        }
        args.update(overrides)

        return k.sample_record(**args)

    def test_record_carries_every_classifier_input(self):
        """Thresholds can only be re-tuned offline if the inputs are kept."""
        record = self.record()

        for field in ("smact", "smocc", "tensor", "dram", "fp32",
                      "cpu_pct", "cpu_max_pct", "cpu_pegged", "threads",
                      "read_bps", "write_bps", "vram_used_mib",
                      "throttle_thermal", "verdict"):
            self.assertIn(field, record)

    def test_record_survives_missing_gpu_and_dcgm(self):
        record = self.record(gpu=None, dcgm=None)
        self.assertEqual(record["verdict"], "gpu-compute")
        self.assertNotIn("smact", record)

    def test_constants_are_written_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "log.jsonl")
            log = k.SampleLog(path, 0).start()
            log.write_sample(self.record())
            log.write_sample(self.record())
            log.close()

            with open(path) as handle:
                lines = [json.loads(line) for line in handle]

        self.assertEqual(lines[0]["event"], "start")
        self.assertEqual(lines[0]["threads"], 12)

        for sample in lines[1:]:
            self.assertNotIn("threads", sample)
            self.assertIn("smact", sample)
            # Per-card, so it must survive on every line: a multi-GPU
            # log interleaves records from every GPU.
            self.assertIn("gpu", sample)
            self.assertIn("vram_total_mib", sample)

    def test_process_events_only_on_change(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "log.jsonl")
            log = k.SampleLog(path, 0).start()
            log.note_processes([(1, 10.0, "a", 5.0)], "T1")
            log.note_processes([(1, 10.0, "a", 6.0)], "T2")   # same pid
            log.note_processes([(2, 10.0, "b", 7.0)], "T3")   # churn
            log.close()

            with open(path) as handle:
                lines = [json.loads(line) for line in handle]

        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[1]["procs"][0]["pid"], 2)

    def test_only_one_sampler_may_hold_a_log(self):
        """
        Two ktops appending to one file interleave records from
        different instants, and a reader cannot tell them apart.

        Uses a real second process: POSIX record locks are held per
        process, so two SampleLogs inside this one would not conflict
        and the test would pass while proving nothing.
        """
        import subprocess
        import sys

        holder_code = (
            "import fcntl,sys,time\n"
            "f=open(sys.argv[1],'a')\n"
            "fcntl.lockf(f, fcntl.LOCK_EX|fcntl.LOCK_NB)\n"
            "sys.stdout.write('held'); sys.stdout.flush()\n"
            "time.sleep(30)\n"
        )

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "session.jsonl")
            holder = subprocess.Popen(
                [sys.executable, "-c", holder_code, path],
                stdout=subprocess.PIPE, text=True,
            )

            try:
                self.assertEqual(holder.stdout.read(4), "held")

                blocked = k.SampleLog(path, 0).start()
                self.assertIsNotNone(blocked.failed)
                self.assertIn("in use", blocked.failed)
                blocked.write_sample(self.record())      # must not raise
            finally:
                holder.terminate()
                holder.wait(timeout=5)
                holder.stdout.close()

            # Released with the holder: the next sampler may take it.
            freed = k.SampleLog(path, 0).start()
            self.assertIsNone(freed.failed)
            freed.close()

    def test_start_record_names_the_writing_process(self):
        """So an already-interleaved log can still be untangled."""
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "log.jsonl")
            log = k.SampleLog(path, 0).start()
            log.write_sample(self.record())
            log.close()

            with open(path) as handle:
                start = json.loads(handle.readline())

        self.assertEqual(start["pid"], os.getpid())

    def test_unwritable_path_disables_logging_quietly(self):
        log = k.SampleLog("/proc/nonexistent/log.jsonl", 0).start()
        self.assertIsNotNone(log.failed)
        log.write_sample(self.record())      # must not raise

    def test_prune_removes_only_old_ktop_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            old = os.path.join(directory, k.LOG_PREFIX + "old" + k.LOG_SUFFIX)
            new = os.path.join(directory, k.LOG_PREFIX + "new" + k.LOG_SUFFIX)
            other = os.path.join(directory, "notes.txt")

            for path in (old, new, other):
                open(path, "w").close()

            ancient = k.time.time() - 30 * 86400
            os.utime(old, (ancient, ancient))

            k.prune_logs(directory, keep_days=7)

            self.assertFalse(os.path.exists(old))
            self.assertTrue(os.path.exists(new))
            self.assertTrue(os.path.exists(other))


class TestSummary(unittest.TestCase):
    """The session line beside the live verdict (wide layout only)."""

    def summary(self, verdicts, total, runs=1):
        session = {
            "start": k.time.monotonic() - 720,
            "fed": 71.0 * total,
            "total": total,
            "verdicts": dict(verdicts),
            "pids": set(range(runs)),
        }
        lines = render(**frame_args(wide=True, session=session))
        row = next(line for line in lines if "BOTTLENECK" in line)

        self.assertEqual(len(row), k.WIDE_WIDTH)      # never overflow

        return row

    def test_names_the_runner_up_when_it_is_a_real_share(self):
        """An alternating job has no single answer; the split is it."""
        row = self.summary({"sync-bound": 400, "gpu-compute": 314}, 714)
        self.assertIn("limit sync-bound 56% / GPU 44%", row)

    def test_omits_a_marginal_runner_up(self):
        row = self.summary({"serial-bound": 600, "gpu-compute": 60}, 1000)
        self.assertIn("limit serial-bound 60%", row)
        self.assertNotIn("/", row.split("limit")[1])

    def test_runner_up_uses_the_resource_not_the_verdict(self):
        """Verdict names are long enough to push the line over budget."""
        row = self.summary({"serial-bound": 1581, "gpu-compute": 1169}, 2750)
        self.assertIn("/ GPU", row)
        self.assertNotIn("gpu-compute", row.split("limit")[1])

    def test_siblings_group_instead_of_splitting_the_vote(self):
        """serial-bound 13% and cpu-bound 12% are both the host."""
        row = self.summary(
            {"serial-bound": 86, "cpu-bound": 79, "underutilized": 400}, 660
        )
        self.assertIn("limit host 25%", row)

    def test_churn_is_dropped_before_the_runner_up(self):
        """Both are dim context; the split is worth more than the count."""
        row = self.summary(
            {"sync-bound": 450, "occupancy-limited": 400}, 900, runs=132
        )
        self.assertIn("/", row)
        self.assertNotIn("132 runs", row)

    def test_no_summary_in_the_compact_layout(self):
        session = {
            "start": k.time.monotonic() - 720, "fed": 100.0, "total": 2,
            "verdicts": {"gpu-compute": 2}, "pids": {1},
        }
        lines = render(**frame_args(wide=False, session=session))
        row = next(line for line in lines if "BOTTLENECK" in line)
        self.assertNotIn("limit", row)


class TestDiagnosisReachesTheLog(unittest.TestCase):
    """
    The dashboard and the log must say the same thing.

    The session verdict used to be computed inside the drawing code, so
    a headless run never produced it and a script had to reimplement
    four rules to get a weaker version. Both now read session_summary().
    """

    def session(self, verdicts, total, runs=1):
        return {
            "start": k.time.monotonic() - 720,
            "fed": 71.0 * total,
            "total": total,
            "verdicts": dict(verdicts),
            "pids": set(range(runs)),
        }

    def logged(self, session):
        return k.sample_record(
            when="2026-11-30T06:00:00+0000", index=0, gpu=dict(GPU),
            dcgm=dict(DCGM), cpu=150.0, cpu_max=70.0, cpu_pegged=0,
            threads=12, ram=(10.1, 83.5), io=(0, 0), procs=[],
            verdict="gpu-compute", detail="GPU SMs saturated",
            session=session,
        )

    def test_logged_diagnosis_matches_the_rendered_one(self):
        session = self.session(
            {"serial-bound": 1581, "gpu-compute": 1169}, 2750, runs=7
        )
        # Order matters and mirrors main(): draw() advances the session
        # totals, then the record is written from the same state.
        row = next(
            line for line in render(**frame_args(wide=True, session=session))
            if "BOTTLENECK" in line
        )
        record = self.logged(session)

        self.assertIn(
            f"limit {record['limit']} {record['limit_pct']:.0f}%", row
        )
        self.assertIn(
            f"/ {record['runner']} {record['runner_pct']:.0f}%", row
        )

    def test_diagnosis_is_logged_without_a_wide_layout(self):
        """Headless runs draw nothing, and still have to produce it."""
        record = self.logged(
            self.session({"serial-bound": 600, "gpu-compute": 400}, 1000)
        )
        self.assertEqual(record["limit"], "serial-bound")
        self.assertEqual(record["runner"], "GPU")

    def test_marginal_runner_up_is_null_not_omitted(self):
        """A reader should not have to tell 'absent' from 'too small'."""
        record = self.logged(
            self.session({"serial-bound": 600, "gpu-compute": 60}, 1000)
        )
        self.assertIn("runner", record)
        self.assertIsNone(record["runner"])

    def test_symptom_only_session_has_no_limit(self):
        record = self.logged(self.session({"idle": 100}, 100))
        self.assertIsNone(record["limit"])
        self.assertEqual(record["smact_mean"], 71.0)

    def test_summary_of_empty_session(self):
        self.assertIsNone(k.session_summary(None))
        self.assertIsNone(k.session_summary(
            {"start": 0.0, "fed": 0.0, "total": 0,
             "verdicts": {}, "pids": set()}
        ))


class TestSession(unittest.TestCase):
    """Headless runs must keep the same running totals as drawn ones."""

    def test_update_session_tracks_fed_pids_and_verdicts(self):
        session = {"start": 0.0, "fed": 0.0, "total": 0,
                   "verdicts": {}, "pids": set()}

        k.update_session(session, dict(DCGM), "gpu-compute",
                         [(1, 10.0, "a", 5.0)])
        k.update_session(session, dict(DCGM, smact=0.0), "idle",
                         [(2, 10.0, "b", 0.0)])

        self.assertEqual(session["total"], 2)
        self.assertEqual(session["pids"], {1, 2})
        self.assertEqual(session["verdicts"],
                         {"gpu-compute": 1, "idle": 1})
        self.assertAlmostEqual(session["fed"], DCGM["smact"])

    def test_update_session_tolerates_no_session(self):
        k.update_session(None, dict(DCGM), "idle", [])


class TestCli(unittest.TestCase):

    def test_rejects_nonsense_intervals(self):
        for bad in (["--interval", "0"], ["--interval", "-1"], ["--gpu", "-1"]):
            with self.assertRaises(SystemExit):
                with contextlib.redirect_stderr(io.StringIO()):
                    k.parse_args(bad)

    def test_gpu_accepts_an_index_or_all(self):
        self.assertEqual(k.parse_args(["--gpu", "2"]).gpu, 2)
        self.assertEqual(k.parse_args(["--gpu", "all"]).gpu, "all")

        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()):
                k.parse_args(["--gpu", "left"])

    def test_headless_flag_exists(self):
        """An agent with no terminal must be able to ask for sampling."""
        self.assertTrue(k.parse_args(["--headless"]).headless)
        self.assertFalse(k.parse_args([]).headless)

    def test_defaults(self):
        args = k.parse_args([])
        self.assertEqual(args.interval, k.DEFAULT_INTERVAL)
        self.assertIsNone(args.gpu)          # auto: all cards, or the only one
        self.assertFalse(args.no_log)
        self.assertFalse(args.headless)



class TestDcgmAppearsLater(unittest.TestCase):
    """DCGM installed after ktop started must still be picked up."""

    def test_stream_starts_without_dcgmi_and_finds_it_later(self):
        found = []
        real_which = k.shutil.which
        real_absent = k.DCGM_ABSENT_RETRY
        present = {"dcgmi": False}

        k.shutil.which = lambda name: (
            "/usr/bin/dcgmi" if name == "dcgmi" and present["dcgmi"] else None)
        k.DCGM_ABSENT_RETRY = 0.1

        stream = k.DcgmStream(0, 1.0)
        stream._reachable = lambda: (found.append(True), False)[1]
        stream._try_start_hostengine = lambda: None

        try:
            stream.start()
            time.sleep(0.3)
            self.assertEqual(stream.latest()[1], "dcgmi not installed")
            self.assertEqual(found, [])

            present["dcgmi"] = True
            time.sleep(0.5)
            self.assertTrue(found, "never looked for the host engine")
        finally:
            stream.stop()
            stream.thread.join(timeout=2)
            k.shutil.which = real_which
            k.DCGM_ABSENT_RETRY = real_absent

if __name__ == "__main__":
    unittest.main(verbosity=2)
