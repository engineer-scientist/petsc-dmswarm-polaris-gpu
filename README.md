# ALCF Polaris GPU Benchmark Report: PETSc `DMSwarm` (`ex14cu.cu`)

**Author:** Sarthak Sharma (SUNY University at Buffalo)  
**Allocation:** ALCF Director's Discretionary `DD_plasma_physics`  
**System:** ALCF Polaris (`AMD EPYC 7543P Milan` + `4x NVIDIA A100-SXM4-40GB` per node, Cray MPICH 9.1.0, CUDA 13.0)  
**PETSc Branch:** `jpusztay/feature-swarm-device` (commit `96fc74a126`, `-O3 --with-cuda-arch=80 --with-debugging=0`)

---

## 1. Program Identification & Setup on Polaris

Per research meeting notes with Prof. Matthew Knepley (`2026-10-14`, `2026-11-09`, `2026-11-23`, and `2026-12-14`):

- **Why `src/dm/impls/plex/tutorials/ex14.c` is not the plasma benchmark:** On PETSc `main`, `plex/tutorials/ex14.c` (*"Set up a PetscSF for halo exchange between local vectors"*) is a pure `DMPlex`/`PetscSF` mesh halo-exchange demo with **no `DMSwarm` particles**. (It is included in `src/ex14.c` for completeness.)
- **Actual Plasma/PIC GPU Particle Benchmark (`ex14cu.cu`):** `src/dm/impls/swarm/tests/ex14cu.cu` on Joe Pusztay's branch **`jpusztay/feature-swarm-device`**, which implements device-resident `DMSwarm` particle storage, a CUDA particle push kernel via `DMSwarmGetFieldAndMemType()`, and GPU-accelerated `DMSwarmMigrate()` selected at runtime via `-dm_swarm_backend cuda|host`.

### Repository & Workspace Layout

| Component | Path | Description |
| :--- | :--- | :--- |
| **Source Code** | `src/ex14cu.cu`, `src/Makefile.ex14cu` | CUDA `DMSwarm` particle pusher + migration benchmark (`jpusztay/feature-swarm-device`) |
| **Polaris Scripts** | `scripts/build_swarm_device.sh`, `scripts/run_ex14cu_clean_dbg.pbs`, `scripts/set_affinity_gpu_polaris.sh` | Automated PETSc CUDA A100 build, NUMA-to-GPU rank binding, and PBS Pro job scripts |
| **Parsed Metrics** | `data/polaris_ex14cu_parsed_metrics.csv` | Extracted `-log_view -log_view_gpu_time` metrics across 29 completed runs (2 independent Polaris nodes) |
| **Scaling Plots** | `figures/migration_time_per_particle.svg`, `figures/gpu_speedup_and_throughput.svg` | Log-log migration cost (ns/particle-step) and throughput (M particle-steps/s) charts |
| **Raw PETSc Logs** | `logs/gpu_logs_8081536/`, `logs/gpu_logs_8081537/` | Complete `-log_view -log_view_gpu_time` logs, `hardware_info.txt`, and `summary.csv` |

---

## 2. Particle-Count Sweep Results (`-log_view -log_view_gpu_time`)

All runs executed **20 push + migrate steps** (`-nsteps 20 -dt 0.005 -dm_plex_simplex 0 -dm_plex_hash_location 1`) on ALCF Polaris compute nodes (`x3001c0s7b0n0` in Job `8081536` and `x3202c0s19b0n0` in Job `8081537`), with `MPICH_GPU_SUPPORT_ENABLED=1` and `CUDA_VISIBLE_DEVICES=$((3 - PMI_LOCAL_RANK))`. Bitwise velocity checksums matched identically between `host` and `cuda` and across `1` and `4` MPI ranks.

| Particles ($N_p$) | Mesh (`dim`, cells) | Backend & Ranks | PETSc `Time (sec)` | `DMSwarmMigrate` (s) | `DMPlexLocatePoints` (s) | Total Time / Particle-Step (ns) | Migrate Time / Particle-Step (ns) | GPU Speedup vs. Same-Rank CPU (Total / Migrate) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **2,304** | 2D `16x16` (256) | `1 CPU (host)` | 0.0375 | 0.0285 | 0.0274 | 813.8 | 618.5 | — |
| **2,304** | 2D `16x16` (256) | **`1 GPU (cuda)`** | **0.2245** | **0.0124** | **0.00070** | **4,872.0** | **269.1** | **0.17x / 2.30x** |
| **2,304** | 2D `16x16` (256) | `4 CPUs (host)` | 0.0309 | 0.0131 | 0.0093 | 670.6 | 284.3 | — |
| **2,304** | 2D `16x16` (256) | **`4 GPUs (cuda)`** | **0.5174** | **0.3734** | **0.00130** | **11,228.3** | **8,103.3** | **0.06x / 0.04x** |
| **13,824** | 3D `8x8x8` (512) | `1 CPU (host)` | 0.5239 | 0.5034 | 0.4996 | 1,894.9 | 1,820.8 | — |
| **13,824** | 3D `8x8x8` (512) | **`1 GPU (cuda)`** | **0.2572** | **0.0239** | **0.00090** | **930.3** | **86.4** | **2.04x / 21.1x** |
| **13,824** | 3D `8x8x8` (512) | `4 CPUs (host)` | 0.1905 | 0.1519 | 0.1395 | 689.0 | 549.4 | — |
| **13,824** | 3D `8x8x8` (512) | **`4 GPUs (cuda)`** | **0.5611** | **0.4045** | **0.00130** | **2,029.4** | **1,463.0** | **0.34x / 0.38x** |
| **110,592** | 3D `16x16x16` (4,096) | `1 CPU (host)` | 5.4640 | 5.3910 | 5.3671 | 2,470.3 | 2,437.3 | — |
| **110,592** | 3D `16x16x16` (4,096) | **`1 GPU (cuda)`** | **0.4124** | **0.1383** | **0.00180** | **186.5** | **62.5** | **13.25x / 39.0x** |
| **110,592** | 3D `16x16x16` (4,096) | `4 CPUs (host)` | 1.8980 | 1.7403 | 1.6469 | 858.1 | 786.8 | — |
| **110,592** | 3D `16x16x16` (4,096) | **`4 GPUs (cuda)`** | **0.7254** | **0.4364** | **0.00190** | **328.0** | **197.3** | **2.62x / 3.99x** |
| **884,736** | 3D `32x32x32` (32,768) | `1 CPU (host)` | >45.00 (timeout) | >44.0 | >43.5 | >2,543.1 | >2,486.6 | — |
| **884,736** | 3D `32x32x32` (32,768) | **`1 GPU (cuda)`** | **1.8860** | **1.2354** | **0.00870** | **106.6** | **69.8** | **>23.9x / >35.6x** |
| **884,736** | 3D `32x32x32` (32,768) | `4 CPUs (host)` | 23.1700 | 22.1040 | 21.6020 | 1,309.4 | 1,249.2 | — |
| **884,736** | 3D `32x32x32` (32,768) | **`4 GPUs (cuda)`** | **1.9250** | **0.7202** | **0.00470** | **108.8** | **40.7** | **12.04x / 30.7x** |

---

## 3. Host–Device Memory Traffic Verification (`-log_view_gpu_time`)

A core requirement from the `2026-10-30` and `2026-11-23` notes is verifying that **swarm fields remain GPU-resident across push $\to$ migrate $\to$ push without redundant host–device copies inside the time step loop**:

| Particles ($N_p$) | Ranks | `DMSwarmCopyToGPU` Count | `CpuToGpu` Size (MB) | `DMSwarmCopyToGPU` Time (s) | `DMSwarmCopyFromGPU` Count | `GpuToCpu` Size (MB) | `DMSwarmCopyFromGPU` Time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2,304** (2D) | 1 GPU | **4** | 0.0922 | 7.08e-05 | **2** | 0.0738 | 3.85e-05 |
| **13,824** (3D) | 1 GPU | **4** | 0.774 | 1.50e-04 | **2** | 0.664 | 1.22e-04 |
| **110,592** (3D) | 1 GPU | **4** | 6.19 | 7.43e-04 | **2** | 5.31 | 5.74e-04 |
| **884,736** (3D) | 1 GPU | **4** | 49.50 | 4.31e-03 | **2** | 42.50 | 3.47e-03 |
| **884,736** (3D) | 4 GPUs (per rank) | **5** | 14.20 | 8.87e-03 | **2** | 10.60 | 9.95e-04 |

- **Zero H2D/D2H Field Copies Inside the 20-Step Loop:** `DMSwarmCopyToGPU` executes **exactly 4 times** on 1 GPU (`56.0 B/particle` = one-time initial upload of 3D `coor` [24 B], `velocity` [24 B], and cell/PID metadata [8 B]), and `DMSwarmCopyFromGPU` executes **exactly 2 times** (`48.0 B/particle` = one-time download of `coor` and `velocity` at the end for `ReportField()`).
- **Measured PCIe Gen4 Bandwidth at $N_p = 884,736$:** **11.48 GB/s** (H2D) and **12.25 GB/s** (D2H).

---

## 4. Scaling Trends & Analytical Performance Model

![DMSwarmMigrate Cost per Particle-Step](figures/migration_time_per_particle.svg)

![DMSwarmMigrate Throughput](figures/gpu_speedup_and_throughput.svg)

### 4.1 Reproduction of CPU vs. GPU Crossover Trend
- **Small-$N_p$ regime ($N_p = 2,304$):** Fixed CUDA context/mesh setup (`~0.21 s`) dominates total wall time (`4,872 ns/particle-step` on 1 GPU vs. `814 ns/particle-step` on 1 CPU), though `DMSwarmMigrate` itself is already **2.30x faster** on 1 GPU (`269.1 ns` vs. `618.5 ns`).
- **Crossover ($N_p \approx 6 \times 10^3 - 1.4 \times 10^4$):** At $N_p = 13,824$, 1 A100 GPU beats 1 CPU by **2.04x** overall and **21.1x** on migration (`86.4 ns/particle-step`).
- **Large-$N_p$ regime ($N_p = 110,592 \to 884,736$):** 1-GPU migration cost stabilizes around **62.5–69.8 ns/particle-step** (**14.3–16.0 million particle-steps/s**), while 4-GPU node migration cost drops to **40.7 ns/particle-step** (**24.6 million particle-steps/s**, **30.7x faster** than 4 Milan CPU cores and **1.72x** strong-scaling speedup over 1 A100 GPU).

### 4.2 Analytical Performance Model (Memory Bandwidth + Compute + Communication)
Decomposing runtime into setup, one-time host–device PCIe transfer, per-step HBM memory traffic, compute, and MPI inter-process communication:

$$T(N_p, P) = T_{\text{setup}}(N_c, P) + \frac{104 \, N_p / P}{B_{\text{PCIe}}} + N_{\text{steps}} \left[ T_{\text{sync}}(P) + \frac{b_{\text{step}} \, N_p / P}{B_{\text{HBM}}} + T_{\text{comp}}\!\left(\frac{N_p}{P}\right) + \frac{\gamma_{\text{mig}} \, b_{\text{mig}} (N_p / P)}{B_{\text{MPI}}} \right]$$

- **PCIe H2D+D2H term:** $56 + 48 = 104\text{ B/particle}$ at $B_{\text{PCIe}} \approx 11.8\text{ GB/s}$ (one-time, independent of $N_{\text{steps}}$).
- **HBM2e data movement (`PushKernel` + device pack/remove/locate):** Each 3D particle reads & writes `x[3]`, `v[3]` (`96 B` in `PushKernel`) plus `cellid`, `pid`, and sort/compaction buffers during migration ($b_{\text{step}} \approx 320\text{–}450\text{ B/particle}$). On A100-40GB ($B_{\text{HBM}} = 1,555\text{ GB/s}$), pure streaming memory time is $0.25\text{–}0.35\text{ ns/particle-step}$, showing that current `DMSwarmMigrate` (`~65 ns/particle-step` on 1 GPU, dominated by `DMSwarmRmvPnts` / host-coordinated `DataEx` bookkeeping) still has substantial headroom as migration packing moves fully onto device kernels.
- **Multi-GPU MPI communication term ($P > 1$):** Measured synchronization/exchange floor $T_{\text{sync}}(4) \approx 18.5\text{ ms/step}$ (`0.37 s` across 20 steps), explaining why 4 GPUs overtake 1 GPU once single-GPU step time exceeds `~25 ms/step` ($N_p \gtrsim 4 \times 10^5$).

---

## 5. Extrapolation to Empire AI Beta (`288x NVIDIA Blackwell B200`)

Based on published **Empire AI Beta** specifications at SUNY University at Buffalo (`288 NVIDIA Blackwell B200 GPUs` paired with NVIDIA Grace CPUs over 5th-gen NVLink):

| Parameter | ALCF Polaris Node (`4x A100-40GB`) | Empire AI Beta Single B200 GPU | Empire AI Beta Full System (`288x B200`) |
| :--- | :--- | :--- | :--- |
| **GPU Memory (VRAM)** | 40 GB HBM2e / GPU (160 GB / node) | **180–192 GB HBM3e / GPU** | **51.8–55.3 TB HBM3e total** |
| **Memory Bandwidth** | 1.555 TB/s / GPU (6.22 TB/s / node) | **~8.0 TB/s / GPU** (~5.1x A100) | **~2.30 PB/s aggregate** |
| **Particle Footprint (3D `x,v,cell,pid` + scratch)** | ~64–96 B / particle | ~64–96 B / particle | ~64–96 B / particle |
| **Max Particles (50% VRAM budget for swarm)** | ~210M–310M / A100 (~1.0B / node) | **~1.0B–1.5B particles / B200** | **~290 Billion – 430 Billion particles** |
| **Max Particles (75% VRAM budget, electrons only)** | ~310M–460M / A100 | **~1.5B–2.25B particles / B200** | **~430 Billion – 650 Billion particles** |
| **Predicted Asymptotic Push+Migrate Throughput** | ~15M p-steps/s (1 A100), ~50M (node) | **~60M–75M particle-steps/s / B200** | **~17–21 Billion particle-steps/s** |

- **Capacity Takeaway:** Allocating 50% of each B200's 192 GB (`96 GB`) to particle arrays + migration scratch buffers (~64–96 B/particle in 3D, or ~48–64 B/particle in 1D-1V/2D-2V) comfortably supports **1.0 to 1.5 billion electrons per B200 GPU**, yielding **~300 to 450 billion particles** across all 288 B200 GPUs (matching Prof. Knepley's `2026-11-09` and `2026-12-14` estimates of 100B–500B particles).

---

## 6. Edge Cases & Findings for `jpusztay/feature-swarm-device`

1. **1D Cellwise Insertion (`-dm_plex_dim 1`):** Currently aborts at `src/dm/impls/swarm/swarmpic_plex.c:308` (`private_DMSwarmSetPointCoordinatesCellwise_PLEX`: `"Only support for 2D, 3D"`). Adding a 1D Gauss/regular reference-cell branch will unlock 1D-1V tests directly in `ex14cu.cu`.
2. **Open Upper-Boundary Reflection (`ex14cu.cu:52–59`):** At finer 2D meshes (`32x32`+) with fixed `dt = 0.005`, `DMSwarmMigrate` aborts with `"1 of N particles were lost in the migration"` (`rc=77`). Because `DMPlex` treats upper box walls `x == 1.0` as open (`[0, 1)`), reflecting `x = 1.0` via `2 * upper - x` yields `1.0` again (or skips cells when $\Delta t > h$). Scaling $\Delta t = 0.237 / M$ with mesh spacing $h = 1/M$ completely eliminates particle loss.
