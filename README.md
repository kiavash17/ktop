# ktop

A lightweight terminal dashboard for NVIDIA compute jobs.

`ktop` combines the metrics I normally needed three terminals to monitor — `nvidia-smi`, DCGM, CPU/RAM monitoring, and disk I/O — into one compact view.

```text
+------------------------------------------------------------------------+
| GPU  A100      UTIL  29%   VRAM  12.3/40.0G   TEMP  40C               |
| POWER  102/400W        CLOCK  1410MHz                                  |
+------------------------------------------------------------------------+
| SMACT  8.6%    SMOCC  1.7%    TENSOR  0.0%    DRAM  3.5%             |
+------------------------------------------------------------------------+
| CPU    195% / 1200%          RAM    5.9/83.5G                          |
+------------------------------------------------------------------------+
| I/O    READ   0 B/s          WRITE   303.8 KB/s                        |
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

- Linux
- Python 3
- NVIDIA GPU and driver
- `nvidia-smi`
- NVIDIA DCGM (`dcgmi`)

DCGM's host engine must be running:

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

## License

MIT
