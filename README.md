# ktop

A lightweight terminal dashboard for NVIDIA compute jobs.

`ktop` combines the metrics I normally needed three terminals to monitor — `nvidia-smi`, DCGM, CPU/RAM monitoring, and disk I/O — into one compact view.

```text
+------------------------------------------------------------------------+
| GPU    A100            UTIL   37%    VRAM   7.2/40.0G    TEMP   46C    |
| POWER  96/400W         CLOCK  1215MHz                                  |
+------------------------------------------------------------------------+
| SMACT  5.9%            SMOCC  0.4%    TENSOR  1.9%    DRAM   4.4%      |
+------------------------------------------------------------------------+
| CPU    169% / 1200%    RAM    5.7/83.5G                                |
+------------------------------------------------------------------------+
| I/O    READ   0 B/s           WRITE   0 B/s                            |
+------------------------------------------------------------------------+
```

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
