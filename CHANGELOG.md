# Changelog

Notable changes per release. **Changed** entries are behaviour that differs
from the previous version — read those before updating, since the one-line
installer tracks `main`.

## 0.4.0 — 2026-12-02

### Changed
- **Many pegged cores on a box with spare CPU now read `serial-bound`, not
  `cpu-bound`**, with the count in the detail
  (`10 processes each pegging one core`). The machine-wide saturation test
  runs first, so reaching this branch already means the box has CPU to
  spare — cores pegged anyway are processes that cannot use more than one
  each, not a shortage. The old label pointed at the wrong fix: a real
  campaign read `cpu-bound` with 12 of 48 cores busy and went looking for
  more CPU, when each of its 10 Boltz processes was pinned on a single host
  thread and the actual fix was to put more work on each card. Measured on
  that box: one process reached SMACT 32% / SMOCC 9%, two reached 76% / 44%.

## 0.3.2 — 2026-12-01

### Fixed
- **DCGM installed after ktop started is picked up.** If `dcgmi` was missing
  at start, ktop gave up on DCGM for the life of the process, so a headless
  sampler started on a fresh VM before DCGM went in logged no SMACT, SMOCC,
  TENSOR or DRAM until restarted. It now looks for `dcgmi` every 30 s.
- Stopping no longer waits out a DCGM retry sleep.

## 0.3.1 — 2026-11-30

### Fixed
- `ktop` sets its own process name, so `pgrep -x ktop` and `pkill ktop`
  work. It runs as `python3 /usr/local/bin/ktop`, so the kernel recorded
  it as `python3` and a watchdog built on `pgrep -x` reported a dead
  sampler while it was sampling fine.
- A headless run whose log could not be opened ran forever producing
  nothing. It now exits non-zero with the reason.

### Changed
- **A log is held by one sampler.** A second `ktop` pointed at the same
  `--log` no longer writes to it: the dashboard carries on and the footer
  reads `log off: in use by pid N`, and a headless run refuses to start.
  Two samplers appending to one file interleave records from different
  instants, which reads as the telemetry contradicting itself. Instances
  started without `--log` were never affected — the default path contains
  the pid.
- Log `start` records carry the writing process id.

## 0.3.0 — 2026-11-30

### Added
- **Multi-GPU.** A row per card with its own verdict, the host rows once,
  and `busy N/M` in the session line — the common multi-GPU failure is an
  idle card beside working ones, which an average across cards hides. The
  wide layout adds SMOCC, TENSOR, DRAM, FP32 and power per card.
- Logs carry one record per card per sample, keyed by `gpu`.

### Changed
- **`--gpu` defaults to every card** on a host with more than one. `--gpu N`
  keeps the single-card detail panel; `--gpu all` forces the multi view on a
  single-GPU host.
- A card with no process on it reads `idle` rather than inheriting the
  host's verdict.
- `gpu`, `vram_total_mib` and `power_limit_w` are written on every log
  record rather than once in the `start` record: they are per-card, and a
  multi-GPU log interleaves cards.

### Notes
- Developed against a simulated four-card host and covered by unit tests,
  but not yet run on real multi-GPU hardware.

## 0.2.1 — 2026-11-30

### Added
- **Headless runs.** With no terminal attached, `ktop` samples and logs
  instead of refusing to start, so a script or agent can leave it over a
  job. `--headless` forces it when a terminal is attached.
- The session line names the runner-up limit when a run alternates:
  `limit serial-bound 46% / GPU 33%`.
- The session diagnosis (`limit`, `limit_pct`, `runner`, `runner_pct`) is
  written to the log, not only drawn, so a script reaches the same
  conclusion rather than re-deriving a weaker one.

### Changed
- **`ktop` no longer exits when stdout is not a terminal.** It refuses only
  when there would be no output at all (`--headless --no-log`).

## 0.2.0 — 2026-11-30

### Added
- **Sample log, on by default**, to `~/.local/state/ktop/`, with
  `latest.jsonl` pointing at the current run. Each record holds every input
  the classifier saw plus the verdict it reached, so a run can be replayed
  and thresholds re-tuned without re-running the job. Runs older than 7 days
  are pruned at startup; `--no-log` disables it.
- Full-screen display on the alternate screen, redrawn in place, like
  `htop`. Keystrokes and the scroll wheel no longer echo over it. `q` quits;
  `h` widens the history each sparkline glyph covers.
- A 120-column layout that folds POWER/CLOCK onto the GPU row and I/O onto
  the CPU row; narrow terminals clip rather than wrap.
- `PROC`: pid, command, SM% and VRAM per GPU process.
- `MAXCORE`: busiest core, with `xN` when several are pegged.
- FP32 pipe activity, and thermal/power throttle detection.
- `serial-bound` verdict: one core flat out beside idle ones is a different
  problem from a busy machine.
- `test_ktop.py` and `calibrate.py`.

### Changed
- **`ktop` writes files by default** (the sample log, above).
- The `cpu-bound` verdict split: one pinned core is now `serial-bound`.
  The previous rule inferred it from the aggregate falling in an 85–135%
  band, which never fired on a 12-core box.
- `FP32_BUSY` moved from 30 to 20 after measurement: it sat on the leading
  edge of a mode, so the verdict flickered.

### Fixed
- **Startup took 20 s to several minutes** and could wedge the DCGM host
  engine. `ktop` spawned `dcgmi dmon -c 1` every refresh, each opening a new
  connection and re-arming the profiling watches. It now holds one streaming
  `dcgmi` process for the session and times out every one-shot call.

## 0.1.2 — 2026-08-31

### Added
- `BOTTLENECK` row: a heuristic verdict naming the likely limit.

## 0.1.1 — 2026-08-31

### Added
- `--interval`, `--gpu`, `--version`.
- Runs without DCGM, with the profiling row marked unavailable.

## 0.1.0 — 2026-08-31

Initial release: GPU, DCGM, CPU/RAM and disk I/O in one terminal view.
