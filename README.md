# ktop

A lightweight terminal dashboard for NVIDIA compute jobs.

`ktop` combines the metrics I normally needed three terminals to monitor — `nvidia-smi`, DCGM, CPU/RAM monitoring, and disk I/O — into one compact view.

```text
+------------------------------------------------------------------------+
| GPU    A100            UTIL   98%    VRAM   25.3/40.0G   TEMP   51C    |
| POWER  162/400W        CLOCK  1410MHz                                  |
+------------------------------------------------------------------------+
| SMACT  47.5%           SMOCC  4.1%    TENSOR  12.2%   DRAM   39.7%     |
+------------------------------------------------------------------------+
| CPU    286% / 1200%    RAM    7.2/83.5G                                |
+------------------------------------------------------------------------+
| I/O    READ   0 B/s           WRITE   31.6 MB/s                        |
+------------------------------------------------------------------------+
| BOTTLENECK  sync-bound          gaps between kernel launches           |
+------------------------------------------------------------------------+
```

That frame is the reason `ktop` exists. `nvidia-smi` reports **98%
utilization**, but SMACT says the SMs were actually active **47.5%** of
the time — the GPU spent half the interval waiting.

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

## Usage

```text
usage: ktop [-h] [-v] [-i SECONDS] [-g INDEX]

options:
  -h, --help            show this help message and exit
  -v, --version         show program's version number and exit
  -i SECONDS, --interval SECONDS
                        refresh interval in seconds (default: 1.0)
  -g INDEX, --gpu INDEX
                        index of the GPU to monitor (default: 0)
```

```bash
ktop                  # defaults: GPU 0, refresh every second
ktop --interval 0.5   # faster refresh
ktop --gpu 1          # monitor the second GPU
```

Press `Ctrl-C` to quit.

Or install manually:

```bash
git clone https://github.com/kiavash17/ktop.git
cd ktop
sudo install -m 755 ktop /usr/local/bin/ktop
```

## Why?

`nvidia-smi` GPU utilization alone can be misleading when diagnosing compute workloads.

`ktop` adds DCGM profiling metrics such as:

- **SMACT** — SM activity
- **SMOCC** — SM occupancy
- **TENSOR** — Tensor Core activity
- **DRAM** — GPU memory activity

alongside the basic system metrics needed to quickly see whether a workload is GPU-, CPU-, memory-, or I/O-heavy.

It then goes one step further and names the likely bottleneck — see
[Bottleneck classification](#bottleneck-classification).

## Requirements

Required:

- Linux
- Python 3
- NVIDIA GPU and driver
- `nvidia-smi`

Optional:

- NVIDIA DCGM (`dcgmi`) — for the SMACT / SMOCC / TENSOR / DRAM row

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
| SMACT | Fraction of time SMs are active |
| SMOCC | Average SM occupancy |
| TENSOR | Tensor Core activity |
| DRAM | GPU memory-interface activity |
| CPU | Aggregate CPU utilization; 1200% = all 12 logical CPUs busy |
| RAM | Host memory used / total |
| I/O | Aggregate block-device read/write throughput |
| BOTTLENECK | Heuristic guess at what is limiting throughput |

## Bottleneck classification

The bottom row is a guess at what is actually limiting throughput,
derived from the numbers above it:

| Verdict | Meaning |
|---|---|
| `idle` | Nothing is running |
| `gpu-compute` | GPU SMs saturated; this is the good case |
| `tensor-bound` | Saturating tensor cores; also the good case |
| `vram-bandwidth` | GPU memory *bandwidth* is the limit (not capacity) |
| `occupancy-limited` | SMs busy but starved of warps — kernels too small |
| `cpu-bound` | Host cannot keep the GPU fed (all cores, or one pinned core) |
| `io-bound` | Disk cannot keep the GPU fed |
| `underutilized` | GPU is mostly idle |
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
samples shown above it and points at a suspect. The thresholds live at
the top of the classifier section in the script and are meant to be tuned
against real runs. For a real answer, reach for Nsight Systems.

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

## Status

Early release.

`ktop` is intentionally focused on Linux systems with NVIDIA GPUs and DCGM. It is not intended to be a general-purpose replacement for `htop` or `btop`.

It shows one GPU at a time; use `--gpu` to pick which one.

## License

MIT
