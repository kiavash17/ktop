# TODO

- **Keep looking for DCGM after start.** If `dcgmi` is missing when ktop
  starts, it gives up on DCGM for the life of the process. On a new VM where
  DCGM is installed after the sampler is started, the headless sampler then
  logs no SMACT/SMOCC/TENSOR/DRAM until someone restarts it (happened on
  bbd-a100-2, 2026-11-30). Re-check for `dcgmi` / the host engine on the same
  retry interval the stream already uses.
