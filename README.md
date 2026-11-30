# ktop

A lightweight terminal dashboard for NVIDIA compute jobs.

`ktop` combines the metrics I normally needed three terminals to monitor — `nvidia-smi`, DCGM, CPU/RAM monitoring, and disk I/O — into one compact view.

```text
+------------------------------------------------------------------------+
| GPU    A100            UTIL   68%    VRAM   5.2/40.0G    TEMP   55C    |
| POWER  214/400W        CLOCK  1410MHz                                  |
| PROC   345656  python3.11 boltz predict seed3 --out_dir _   67%   5.2G |
+------------------------------------------------------------------------+
| SMACT  55.4% ████▆▅▅▅  SMOCC  16.9%   TENSOR  0.1%    DRAM   8.4%      |
+------------------------------------------------------------------------+
| CPU    129% / 1200% ▂▂▂▂▂▂▂▂  MAXCORE 100%     RAM    9.3/83.5G        |
+------------------------------------------------------------------------+
| I/O    READ   0 B/s           WRITE   187.8 KB/s                       |
+------------------------------------------------------------------------+
| BOTTLENECK  serial-bound      GIL or single-threaded host code         |
+------------------------------------------------------------------------+
q  quit    h  history 8s    gpu 0    1s
```

That frame is the reason `ktop` exists, and every number in it is real.
`nvidia-smi` would report **68% utilization** and stop there. `ktop` adds
that the SMs were actually active **55.4%** of the time, that `TENSOR` is
0.1% so none of it is on the fast path, and — in the row that matters —
that one core is pinned at **100%** while the other eleven idle. The
verdict names the cause rather than the symptom: single-threaded host
code, not a GPU problem.

On a terminal 120 columns or wider it folds into a shorter, denser layout
and adds FP32 pipe activity plus a running session summary:

```text
| GPU    A100            UTIL   100%   VRAM   5.2/40.0G    TEMP   59C   POWER  321/400W        CLOCK  1410MHz          |
| PROC   345656  python3.11 boltz predict seed3 --out_dir _batch_seed3 --recycling_steps 3 --sampling_ste   99%   5.2G |
+----------------------------------------------------------------------------------------------------------------------+
| SMACT  95.7% ▅▅▅▅▅▅▅███████    SMOCC  67.3%   TENSOR  4.6%    DRAM   46.8%   FP32   7.6%                             |
+----------------------------------------------------------------------------------------------------------------------+
| CPU    140% / 1200% ▂▂▂▂▂▂▂▂▂▂▂▂▂▂    MAXCORE 100%     RAM  9.3/83.5G     I/O  READ  0 B/s       WRITE  187.8 KB/s   |
+----------------------------------------------------------------------------------------------------------------------+
| BOTTLENECK  gpu-compute       GPU SMs saturated                    13s  smact 75%  limit serial-bound 50% / GPU 50%  |
```

Same job, seconds later: the GPU is saturated now, and the session line
says it has been that way for only half the run.

## Install

One-line install:

```bash
curl -fsSL https://raw.githubusercontent.com/kiavash17/ktop/main/ktop -o /tmp/ktop && sudo install -m 755 /tmp/ktop /usr/local/bin/ktop
```

Then run:

```bash
ktop
```

To uninstall:

```bash
sudo rm /usr/local/bin/ktop
```

`ktop` itself is a single file with no dependencies, so that is all it
takes to run it. The repository also carries `test_ktop.py` and
`calibrate.py`; clone it if you want those.

The installer tracks `main`, so an update brings whatever has landed since.
[CHANGELOG.md](CHANGELOG.md) lists what changed per release, with behaviour
changes called out separately.

## Usage

```text
usage: ktop [-h] [-v] [-i SECONDS] [-g INDEX] [--log PATH] [--headless]
            [--no-log]

A lightweight terminal dashboard for NVIDIA compute jobs.

options:
  -h, --help            show this help message and exit
  -v, --version         show program's version number and exit
  -i SECONDS, --interval SECONDS
                        refresh interval in seconds (default: 1.0)
  -g INDEX, --gpu INDEX
                        index of one GPU to monitor in detail, or 'all'
                        (default: all when the host has more than one)
  --log PATH            write one JSON record per sample here (default: ~/.local/state/ktop/ktop-<time>-<pid>.jsonl)
  --headless            sample and log without drawing; implied when stdout is
                        not a terminal, so ktop can be run from a script or an
                        agent
  --no-log              do not write a sample log

Press q or Ctrl-C to quit.
```

```bash
ktop                  # defaults: GPU 0, refresh every second
ktop --interval 0.5   # faster refresh
ktop --gpu 1          # monitor the second GPU
```

Like `htop`, `ktop` runs full-screen on the terminal's alternate screen
and redraws in place, so refreshes don't pile up in your scrollback.
It follows the window size: at 120+ columns it switches to a wider,
shorter layout (POWER/CLOCK join the GPU row, I/O joins the CPU row,
longer sparklines); below 74 columns lines are cut at the edge instead of
wrapping. Keystrokes and the scroll wheel are ignored rather than echoed over the
dashboard. Press `q` (or `Ctrl-C`) to quit; your previous terminal
contents come back.

Press `h` to widen the history each sparkline glyph covers -- 1s, 5s then
15s per glyph, so the same line spans 16s, 80s or 4 minutes. Useful when a
pipeline cycles more slowly than the default window can show. The footer
says which span you are on.

Or install manually:

```bash
git clone https://github.com/kiavash17/ktop.git
cd ktop
sudo install -m 755 ktop /usr/local/bin/ktop
```

## Why?

`nvidia-smi` GPU utilization alone can be misleading when diagnosing compute workloads.

`ktop` adds DCGM profiling metrics, which NVML-based tools cannot read at
all:

- **SMACT** — fraction of time the SMs were active
- **SMOCC** — SM occupancy
- **TENSOR** — Tensor Core activity
- **DRAM** — GPU memory-interface activity
- **FP32** — FP32 pipe activity, which separates "working on the slow
  path" from "stalled"

alongside what it takes to find the cause on the host: which processes
hold the GPU and how much of it they use, the busiest single core (two
cores at 75% and one pinned core both read 150% in aggregate), whether
clocks are being cut by heat or a power cap, and disk throughput.

It then goes one step further and names the likely bottleneck — see
[Bottleneck classification](#bottleneck-classification).

## Requirements

Required:

- Linux
- Python 3
- NVIDIA GPU and driver
- `nvidia-smi`

Optional:

- NVIDIA DCGM (`dcgmi`) — for the SMACT / SMOCC / TENSOR / DRAM / FP32 row

Without DCGM, `ktop` still runs; the profiling row reads `unavailable`
along with a hint about what to do:

```text
| DCGM   unavailable — run: sudo nv-hostengine                           |
```

`ktop` tries to start the host engine itself, but never asks for
privileges. If it can't, start it yourself:

```bash
sudo nv-hostengine
```

Verify DCGM can see your GPU:

```bash
dcgmi discovery -l
```

There is no flag to turn DCGM on. `ktop` connects in the background and
uses DCGM whenever `dcgmi` can reach the host engine; the dashboard draws
immediately either way and never waits on DCGM. If you start
`nv-hostengine` while `ktop` is running, the DCGM row fills in within a
few seconds — no restart needed.

`ktop` holds a single `dcgmi dmon` stream open for the whole session
(one host-engine connection), rather than spawning a new `dcgmi` per
refresh. If samples stop arriving, the row reads
`unavailable — no sample from DCGM — host engine stalled?`; if that
persists with no `ktop` running, the host engine itself is hung:

```bash
dcgmi discovery -l                 # hangs or times out → engine is wedged
sudo pkill -9 nv-hostengine && sudo nv-hostengine
```

To confirm the exact metrics `ktop` reads are available:

```bash
dcgmi dmon -e 1002,1003,1004,1005 -c 1   # SMACT, SMOCC, TENSOR, DRAM
```

`sudo nv-hostengine` does not survive a reboot. To start DCGM on boot,
enable its systemd service (the unit name varies by DCGM version; check
with `systemctl list-unit-files | grep -i dcgm`):

```bash
sudo systemctl enable --now nvidia-dcgm
```

## Metrics

| Metric | Meaning |
|---|---|
| UTIL | Standard NVIDIA GPU utilization |
| VRAM | GPU memory used / total |
| POWER | GPU power draw / limit |
| TEMP | GPU temperature |
| CLOCK | SM clock |
| PROC | Processes on the GPU: PID, command, SM%, VRAM (top 3; hidden when idle) |
| SMACT | Fraction of time SMs are active; the dim `▁▃▇` trail is recent history |
| SMOCC | Average SM occupancy |
| TENSOR | Tensor Core activity |
| DRAM | GPU memory-interface activity |
| FP32 | FP32 pipe activity (wide layout; otherwise quoted in the verdict when it decides one) |
| CPU | Aggregate CPU utilization; 1200% = all 12 logical CPUs busy; dim trail = recent history |
| MAXCORE | Busiest single core, and `xN` when N cores are pegged (>=90%) |
| RAM | Host memory used / total |
| I/O | Aggregate block-device read/write throughput |
| BOTTLENECK | Heuristic guess at what is limiting throughput |

**The wide layout summarises the session.** The live verdict is deliberately
per-sample — a multi-phase job really is memory-bound in one phase and
compute-bound in the next — so beside it the wide layout adds
`18m  smact 71%  14 runs  limit serial-bound 46% / GPU 33%`: how long ktop has been
watching, mean SMACT over the session (the number you are trying to move),
how many distinct GPU processes it has seen, and what was limiting it --
with the runner-up beside it when the session genuinely alternated. A job
that is half-fed has no single answer, and `serial-bound 46% / GPU 33%` is
the sentence you want: the host was the limit for just under half of it,
and the GPU was properly busy for a third. `14 runs` appears only when more than one process has come and
gone -- a pipeline that shells out per unit of work pays its model load every
time, which shows up as a low `fed` with nothing else obviously wrong.

`limit` names the **resource**, not the verdict: `GPU`, `VRAM`, `host`, `disk`,
`clocks` or `launch gaps`. Over minutes the useful question is where to look,
and grouping stops two siblings that mean the same thing at this level
(`serial-bound` and `cpu-bound` are both the host) from splitting the vote and
reporting a 13% plurality as if it were the limit. Which flavour it is stays
on the live verdict beside it. `limit` skips `idle` and `underutilized`, because
"the GPU was idle" is a symptom you can already see, but its share is always
of the whole session, so a rare cause never reads as the common case.

Counted over the session rather than a rolling window on purpose: `fed 0%`
for 18 minutes is a reason to go change something, where the same figure
over 30 seconds might be one quiet phase.

**Why `MAXCORE` is separate from `CPU`.** Two cores at 75% and one pegged core
beside a half-idle one both read `150%`, but only the second is a serial
section — a Python loop, the GIL, a single-threaded collate. `MAXCORE` shows the
busiest core, so those two cases are one glance apart, and `BOTTLENECK` uses
it rather than guessing from the total. `xN` counts cores at >=90% in the
sample window, so a process the scheduler migrates between cores can read
lower than the number of busy threads.

## More than one GPU

On a host with several cards `ktop` gives each one a row, with its own
verdict, and shows the host rows once:

```text
+------------------------------------------------------------------------+
|       SMACT           VRAM         TEMP  LIMIT                         |
| GPU0  95.7% ████████  38.1/80.0G   71C   gpu-compute                   |
|       41000   python3.11 train.py                          99%   38.1G |
| GPU1  94.8% ████████  38.2/80.0G   69C   gpu-compute                   |
|       41001   python3.11 train.py                          98%   38.2G |
| GPU2  0.0% ▁▁▁▁▁▁▁▁   0.0/80.0G    34C   idle                          |
| GPU3  54.5% ▅▅▅▅▅▅▅▅  38.1/80.0G   52C   serial-bound                  |
+------------------------------------------------------------------------+
| CPU    144% / 1200% ▂▂▂▂▂▂▂▂   MAXCORE 100%     RAM  9.4/83.5G         |
| I/O    READ   0 B/s           WRITE   1.6 MB/s                         |
+------------------------------------------------------------------------+
| SESSION  9s  smact 61%  busy 3/4  limit gpu-compute 50% / host 25%     |
+------------------------------------------------------------------------+
```

`busy 3/4` is the number to watch: the common multi-GPU failure is not a
slow card but an idle one, and an average across cards hides it. The wide
layout adds SMOCC, TENSOR, DRAM, FP32 and power per card.

A card with no process on it reads `idle` rather than inheriting the
host's verdict -- otherwise every spare GPU on a busy box reports
`serial-bound` and looks broken.

This is the default when the host has more than one GPU. `--gpu 2` gives
the single-card detail panel for one of them, and `--gpu all` forces the
multi view on a single-GPU host.

Logs carry one record per card per sample, keyed by `gpu`, so a four-card
run produces four records a second.

## Logs

`ktop` writes one JSON record per sample, on by default:

```text
~/.local/state/ktop/ktop-<date>-<time>-gpu<N>-<pid>.jsonl
~/.local/state/ktop/latest.jsonl -> the current run
```

Each line carries every input the classifier saw plus the verdict it reached,
so a run can be replayed afterwards -- including asking what a different
threshold would have said, without re-running the job.

It also carries the same session-level diagnosis the wide layout shows, so a
script gets the conclusion rather than re-deriving a weaker one:

```json
{"session_s": 720.0, "smact_mean": 71.0, "runs": 7,
 "limit": "serial-bound", "limit_pct": 46.0, "runner": "GPU", "runner_pct": 33.0}
```

`limit` is `null` when nothing but symptoms were seen, and `runner` is `null`
when the runner-up was below the floor for naming it -- distinguishable from
a field that was simply absent. Command lines are
written once per process change rather than on every sample, as `{"event":
"procs", ...}` lines.

```bash
ktop --log run.jsonl     # somewhere specific
ktop --no-log            # off
```

### Unattended runs

With no terminal attached there is no dashboard to draw, so `ktop` samples
and logs instead of refusing to start. A script or an agent can leave it
running over a job:

```bash
ktop --log run.jsonl &          # headless: no dashboard, just the log
BOLTZ_PID=$!
tail -f run.jsonl | jq -rc 'select(.smact) | {t, verdict, smact, runs}'
```

`--headless` forces the same behaviour when a terminal is attached. Alerting
is left to whatever reads the stream, since the log already carries the
verdict:

```bash
tail -f run.jsonl \
  | jq -r 'select(.verdict == "thermal-throttled" or .smact < 5) | .t + " " + .verdict'
```

About 45 MB per day at the default 1 s interval (measured, not estimated).
Constants -- core count, VRAM and RAM totals, power limit -- are written once
in a `{"event": "start"}` record rather than on every line. Runs older than 7 days are
pruned at startup, and a single run stops at 256 MB. A log that cannot be
written never interrupts the dashboard -- the footer says `log off: <reason>`
and `ktop` carries on.

Note that records include the command lines of processes using the GPU, which
contain whatever paths and arguments they were launched with.

Only one `ktop` may write a given log. A second one pointed at the same path
leaves it alone and says so -- `log off: in use by pid 1234` in the footer,
or a refusal to start if it is headless and would otherwise produce nothing.
Two samplers appending to one file interleave records from different
instants, which reads as a sampler contradicting itself. The default path
contains the pid, so instances started without `--log` never collide, and
every log's `start` record names the writing process.

### Watching ktop itself

`ktop` sets its process name, so `pgrep -x ktop` and `pkill ktop` work even
though it runs as `python3 /usr/local/bin/ktop`. Prefer liveness checks on
the log rather than on the process -- a sampler that is running but no
longer writing is the failure that matters:

```bash
# stale if the log has not grown since the last check
wc -l < run.jsonl
```

## Bottleneck classification

The bottom row is a guess at what is actually limiting throughput,
derived from the numbers above it:

| Verdict | Meaning |
|---|---|
| `unavailable` | DCGM is not reachable, so there is nothing to classify from |
| `idle` | Nothing is running |
| `gpu-compute` | GPU SMs saturated; this is the good case |
| `tensor-bound` | Saturating tensor cores; also the good case |
| `vram-bandwidth` | GPU memory *bandwidth* is the limit (not capacity) |
| `occupancy-limited` | SMs busy but starved of warps — kernels too small |
| `cpu-bound` | Host cannot keep the GPU fed — every core busy, or several pegged |
| `serial-bound` | One core flat out beside idle ones: a serial section, not a CPU shortage |
| `thermal-throttled` | Clocks cut by temperature — the limit is cooling, not code |
| `power-capped` | Clocks cut by the power limit |
| `io-bound` | Disk cannot keep the GPU fed |
| `underutilized` | GPU has no work — names where the time went, and flags VRAM held by a process that is not using it |
| `sync-bound` | Nothing is saturated — the dependency chain is the limit |

`sync-bound` is the interesting one. A bottleneck does not have to appear
as 100% of any resource. When the shape of the work is:

```text
host prepares a chunk
      ↓
GPU runs briefly
      ↓
wait / synchronize
      ↓
host prepares the next chunk
```

then neither the CPU nor the GPU is saturated, yet throughput is still
capped by the sequence. That shows up as middling SMACT with low DRAM,
idle disk, and unsaturated CPU — which is exactly what the classifier
looks for. Usual suspects are small batches, many short kernels,
host-device synchronization, or an algorithm without much parallelism to
expose.

**This is a heuristic, not a profiler.** It reads the same one-second
samples shown above it and points at a suspect. For the kernel-level
answer, reach for Nsight Systems or Nsight Compute.

The thresholds live at the top of the classifier section in the script.
Five of them -- `SMACT_IDLE`, `SMACT_LOW`, `SMACT_BUSY`, `SMOCC_LOW` and
`CORE_PINNED` -- have been measured against recorded runs and sit in
distribution valleys; `FP32_BUSY` was moved after the data showed it on
the edge of a mode. Four are still unmeasured because no recorded
workload crossed them. See
[Calibrating the thresholds](#calibrating-the-thresholds) for which, and
for how to check them against your own runs.

Note that `TENSOR` near zero is not itself a problem: an fp32 or
non-matmul workload will sit near zero there while running perfectly
well. The classifier treats tensor activity as a descriptor of the
workload, not as evidence of a bottleneck.

## Color semantics

`ktop` uses consistent colors so the display becomes readable at a glance:

- **Green** — GPU compute activity
- **Magenta** — memory
- **Yellow** — CPU
- **Blue** — disk I/O
- **Cyan** — labels and neutral hardware information
- **Red** — warning conditions

The goal is to make bottlenecks visually obvious without needing to read every number.

## Tests

```bash
python3 test_ktop.py
```

40 tests, standard library only, no GPU required. They cover the parts that
break silently: row widths in both layouts under worst-case values (one
character too wide breaks the whole box), the classifier's verdict table,
the `nvidia-smi` and DCGM parsers, and the log's shape.

## Calibrating the thresholds

```bash
python3 calibrate.py ~/.local/state/ktop/*.jsonl
```

Reads sample logs and reports, for each threshold, whether recorded samples
actually fall on both sides of it and how many sit close enough that nudging
it would flip verdicts. A threshold crowded with samples is a flickering
verdict; one that is never crossed is an untested guess.

Against ~48 minutes of recorded runs, `SMACT_IDLE`, `SMACT_LOW`,
`SMACT_BUSY`, `SMOCC_LOW` and `CORE_PINNED` all sit in distribution valleys
with <=1% of samples within +/-2. `FP32_BUSY` did not -- it sat on the edge
of a 769-sample mode with 22% of samples within +/-2 -- and moved from 30 to
20, the middle of the valley. `TENSOR_BOUND`, `DRAM_BOUND`, `IO_BOUND` and
the throttle verdicts remain guesses: no recorded workload crossed them.

## Status

Usable, and used daily on the machine it was written for. 49 tests, no
dependencies beyond the standard library.

Known limits, in the order they are likely to matter to you:

- **Multi-GPU is new and unproven on real hardware.** It is covered by
  unit tests and was developed against a simulated four-card host, but
  has not yet run on a real multi-GPU machine.
- **Tested on one configuration**: a single A100, driver 535, DCGM 3.3.9,
  12 cores. The fallbacks for missing DCGM fields, older drivers and
  unusual terminals exist and are unit-tested, but have not been run
  against real alternative hardware.
- **Four classifier thresholds are still unmeasured** -- see
  [Calibrating the thresholds](#calibrating-the-thresholds).

`ktop` is intentionally focused on Linux systems with NVIDIA GPUs and
DCGM. It is not meant to replace `htop` or `btop` for host monitoring,
`nvitop` for per-process GPU detail, or Nsight for kernel-level work.

## License

MIT
