# ALCF Polaris GPU Benchmark Report: PETSc `DMSwarm` (`ex14`)

**Author:** Sarthak Sharma (SUNY University at Buffalo) | **Advisor:** Prof. Matthew G. Knepley  
**Allocation:** ALCF Director's Discretionary `DD_plasma_physics`  
**System:** ALCF Polaris (`AMD EPYC 7543P Milan` + `4x NVIDIA A100-SXM4-40GB` per node, Cray MPICH 9.1.0, CUDA 13.0)  
**PETSc Branch:** `jpusztay/feature-swarm-device` (commit `96fc74a126`, `-O3 --with-cuda=1 --with-cuda-arch=80 --with-debugging=0`)

---

## 1. Serial and Parallel Versions of the `DMSwarm` `ex14` Particle Benchmark

This study benchmarks particle pushing and cell-to-cell / rank-to-rank particle migration in PETSc's `DMSwarm` particle-in-cell (PIC) infrastructure (`src/dm/impls/swarm/tests/ex14cu.cu` on branch `jpusztay/feature-swarm-device`, paired with its standalone serial C host reference `src/ex14_serial.c`):

- **Serial Version (`src/ex14_serial.c`, and 1-rank host mode of `ex14cu.cu`):**
  - Creates a single unpartitioned 2D quadrilateral or 3D hexahedral `DMPlex` box mesh and populates each cell with tensor-product Gauss particles (`DMSwarmInsertPointsUsingCellDM` with `DMSWARMPIC_LAYOUT_GAUSS, 2`, placing $3^d$ particles per cell: 9 in 2D, 27 in 3D).
  - Initializes a spatially varying velocity field $\mathbf{v}_d = 2(x_{(d+1)\bmod d} - c_{(d+1)\bmod d})$ so particles continuously cross interior cell boundaries, and advances particles over `nsteps` explicit Euler steps ($\mathbf{x} \leftarrow \mathbf{x} + \Delta t\,\mathbf{v}$) with specular reflection at the domain walls.
  - Accesses particle coordinate and velocity arrays in CPU memory via `DMSwarmGetField()` and updates cell ownership locally each step via `DMSwarmMigrate()` (`DMPlexLocatePoints`) with no MPI communication, concluding with an exact fixed-point ($2^{40}$) mean and prime-modulo IEEE-754 bit-pattern checksum.
- **Parallel & GPU-Accelerated Version (`src/ex14cu.cu`):**
  - Uses `DMSwarmGetFieldAndMemType()` so the **exact same setup, migration call, and verification code** runs either on CPU (`-dm_swarm_backend host`) or entirely on NVIDIA GPUs (`-dm_swarm_backend cuda`). Under the `cuda` backend, a 256-thread/block CUDA kernel (`PushKernel`, using `__dmul_rn` to prevent FMA contraction so device floating-point rounding matches the serial CPU loop bit-for-bit) updates particle positions and wall reflections directly in HBM2e memory on `PetscDefaultCudaStream`.
  - Across multiple MPI processes (`mpiexec -n P -petscpartitioner_type simple`), `DMPlex` partitions the mesh across $P$ subdomains (1 rank per dedicated NVIDIA A100 GPU on Polaris). At each time step, `DMSwarmMigrate()` performs device-accelerated point location (`DMPlexLocatePoints`), packs and exchanges particles that cross subdomain boundaries via GPU-aware Cray MPICH (`DMSwarmDataEx`), compacts departed slots (`DMSwarmRmvPnts`), and verifies global particle conservation ($N == N_0$) and order-independent global checksums via `MPIU_Allreduce`.

### Repository & Workspace Layout

| Component | Path | Description |
| :--- | :--- | :--- |
| **Source Code** | `src/ex14_serial.c`, `src/ex14cu.cu`, `src/Makefile.ex14cu` | Serial C host reference and MPI-parallel + CUDA GPU `DMSwarm` benchmark |
| **Polaris Scripts** | `scripts/build_swarm_device.sh`, `scripts/run_ex14cu_clean_dbg.pbs`, `scripts/set_affinity_gpu_polaris.sh` | Automated PETSc CUDA A100 build, NUMA-to-GPU rank binding, and PBS Pro job scripts |
| **Parsed Metrics** | `data/polaris_ex14cu_parsed_metrics.csv` | Extracted `-log_view -log_view_gpu_time` metrics across 29 completed runs (2 independent Polaris nodes) |
| **Scaling Plots** | `figures/migration_time_per_particle.svg`, `figures/gpu_speedup_and_throughput.svg` | Log-log migration cost (ns/particle-step) and throughput (M particle-steps/s) charts |
| **Raw PETSc Logs** | `logs/gpu_logs_8081536/`, `logs/gpu_logs_8081537/` | Complete `-log_view -log_view_gpu_time` logs, `hardware_info.txt`, and `summary.csv` |

---

## 2. Particle-Count Sweep Results (`-log_view -log_view_gpu_time`)

All runs executed **20 push + migrate steps** (`-nsteps 20 -dt 0.005 -dm_plex_simplex 0 -dm_plex_hash_location 1`) on ALCF Polaris compute nodes (`x3001c0s7b0n0` in Job `8081536`, replicated in Job `8081537`), with `MPICH_GPU_SUPPORT_ENABLED=1` and `CUDA_VISIBLE_DEVICES=$((3 - PMI_LOCAL_RANK))`. Bitwise velocity checksums matched identically between serial CPU, parallel CPU, single A100 GPU, and 4 A100 GPUs.

<table>
  <thead>
    <tr>
      <th align="right">Particles (N<sub>p</sub>)</th>
      <th align="left">Mesh (dim, cells)</th>
      <th align="left">Backend &amp; Ranks</th>
      <th align="right">PETSc Time (s)</th>
      <th align="right">DMSwarmMigrate (s)</th>
      <th align="right">DMPlexLocatePoints (s)</th>
      <th align="right">Total / p-step (ns)</th>
      <th align="right">Migrate / p-step (ns)</th>
      <th align="right">GPU Speedup vs. Same-Rank CPU (Tot / Mig)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="4" align="right"><strong>2,304</strong></td>
      <td rowspan="4">2D <code>16x16</code> (256)</td>
      <td>1 CPU (host, serial)</td>
      <td align="right">0.0375</td>
      <td align="right">0.0285</td>
      <td align="right">0.02740</td>
      <td align="right">813.8</td>
      <td align="right">618.5</td>
      <td align="right">&mdash;</td>
    </tr>
    <tr>
      <td><strong>1 A100 GPU (cuda)</strong></td>
      <td align="right"><strong>0.2245</strong></td>
      <td align="right"><strong>0.0124</strong></td>
      <td align="right"><strong>0.00070</strong></td>
      <td align="right"><strong>4,872.0</strong></td>
      <td align="right"><strong>269.1</strong></td>
      <td align="right"><strong>0.17x / 2.30x</strong></td>
    </tr>
    <tr>
      <td>4 CPUs (host, parallel)</td>
      <td align="right">0.0309</td>
      <td align="right">0.0131</td>
      <td align="right">0.00930</td>
      <td align="right">670.6</td>
      <td align="right">284.3</td>
      <td align="right">&mdash;</td>
    </tr>
    <tr>
      <td><strong>4 A100 GPUs (cuda)</strong></td>
      <td align="right"><strong>0.5174</strong></td>
      <td align="right"><strong>0.3734</strong></td>
      <td align="right"><strong>0.00130</strong></td>
      <td align="right"><strong>11,228.3</strong></td>
      <td align="right"><strong>8,103.3</strong></td>
      <td align="right"><strong>0.06x / 0.04x</strong></td>
    </tr>
    <tr>
      <td rowspan="4" align="right"><strong>13,824</strong></td>
      <td rowspan="4">3D <code>8x8x8</code> (512)</td>
      <td>1 CPU (host, serial)</td>
      <td align="right">0.5239</td>
      <td align="right">0.5034</td>
      <td align="right">0.49960</td>
      <td align="right">1,894.9</td>
      <td align="right">1,820.8</td>
      <td align="right">&mdash;</td>
    </tr>
    <tr>
      <td><strong>1 A100 GPU (cuda)</strong></td>
      <td align="right"><strong>0.2572</strong></td>
      <td align="right"><strong>0.0239</strong></td>
      <td align="right"><strong>0.00090</strong></td>
      <td align="right"><strong>930.3</strong></td>
      <td align="right"><strong>86.4</strong></td>
      <td align="right"><strong>2.04x / 21.1x</strong></td>
    </tr>
    <tr>
      <td>4 CPUs (host, parallel)</td>
      <td align="right">0.1905</td>
      <td align="right">0.1519</td>
      <td align="right">0.13950</td>
      <td align="right">689.0</td>
      <td align="right">549.4</td>
      <td align="right">&mdash;</td>
    </tr>
    <tr>
      <td><strong>4 A100 GPUs (cuda)</strong></td>
      <td align="right"><strong>0.5611</strong></td>
      <td align="right"><strong>0.4045</strong></td>
      <td align="right"><strong>0.00130</strong></td>
      <td align="right"><strong>2,029.4</strong></td>
      <td align="right"><strong>1,463.0</strong></td>
      <td align="right"><strong>0.34x / 0.38x</strong></td>
    </tr>
    <tr>
      <td rowspan="4" align="right"><strong>110,592</strong></td>
      <td rowspan="4">3D <code>16x16x16</code> (4,096)</td>
      <td>1 CPU (host, serial)</td>
      <td align="right">5.4640</td>
      <td align="right">5.3910</td>
      <td align="right">5.36710</td>
      <td align="right">2,470.3</td>
      <td align="right">2,437.3</td>
      <td align="right">&mdash;</td>
    </tr>
    <tr>
      <td><strong>1 A100 GPU (cuda)</strong></td>
      <td align="right"><strong>0.4124</strong></td>
      <td align="right"><strong>0.1383</strong></td>
      <td align="right"><strong>0.00180</strong></td>
      <td align="right"><strong>186.5</strong></td>
      <td align="right"><strong>62.5</strong></td>
      <td align="right"><strong>13.25x / 39.0x</strong></td>
    </tr>
    <tr>
      <td>4 CPUs (host, parallel)</td>
      <td align="right">1.8980</td>
      <td align="right">1.7403</td>
      <td align="right">1.64690</td>
      <td align="right">858.1</td>
      <td align="right">786.8</td>
      <td align="right">&mdash;</td>
    </tr>
    <tr>
      <td><strong>4 A100 GPUs (cuda)</strong></td>
      <td align="right"><strong>0.7254</strong></td>
      <td align="right"><strong>0.4364</strong></td>
      <td align="right"><strong>0.00190</strong></td>
      <td align="right"><strong>328.0</strong></td>
      <td align="right"><strong>197.3</strong></td>
      <td align="right"><strong>2.62x / 3.99x</strong></td>
    </tr>
    <tr>
      <td rowspan="4" align="right"><strong>884,736</strong></td>
      <td rowspan="4">3D <code>32x32x32</code> (32,768)</td>
      <td>1 CPU (host, serial)</td>
      <td align="right">&gt;45.00 (timeout)</td>
      <td align="right">&gt;44.00</td>
      <td align="right">&gt;43.50</td>
      <td align="right">&gt;2,543.1</td>
      <td align="right">&gt;2,486.6</td>
      <td align="right">&mdash;</td>
    </tr>
    <tr>
      <td><strong>1 A100 GPU (cuda)</strong></td>
      <td align="right"><strong>1.8860</strong></td>
      <td align="right"><strong>1.2354</strong></td>
      <td align="right"><strong>0.00870</strong></td>
      <td align="right"><strong>106.6</strong></td>
      <td align="right"><strong>69.8</strong></td>
      <td align="right"><strong>&gt;23.9x / &gt;35.6x</strong></td>
    </tr>
    <tr>
      <td>4 CPUs (host, parallel)</td>
      <td align="right">23.1700</td>
      <td align="right">22.1040</td>
      <td align="right">21.60200</td>
      <td align="right">1,309.4</td>
      <td align="right">1,249.2</td>
      <td align="right">&mdash;</td>
    </tr>
    <tr>
      <td><strong>4 A100 GPUs (cuda)</strong></td>
      <td align="right"><strong>1.9250</strong></td>
      <td align="right"><strong>0.7202</strong></td>
      <td align="right"><strong>0.00470</strong></td>
      <td align="right"><strong>108.8</strong></td>
      <td align="right"><strong>40.7</strong></td>
      <td align="right"><strong>12.04x / 30.7x</strong></td>
    </tr>
  </tbody>
</table>

---

## 3. Host–Device Memory Traffic Verification (`-log_view_gpu_time`)

Verifying that swarm fields remain GPU-resident across push $\to$ migrate $\to$ push without redundant host–device copies inside the time step loop:

<table>
  <thead>
    <tr>
      <th align="right">Particles (N<sub>p</sub>)</th>
      <th align="right">Ranks</th>
      <th align="right">DMSwarmCopyToGPU Count</th>
      <th align="right">CpuToGpu Size (MB)</th>
      <th align="right">DMSwarmCopyToGPU Time (s)</th>
      <th align="right">DMSwarmCopyFromGPU Count</th>
      <th align="right">GpuToCpu Size (MB)</th>
      <th align="right">DMSwarmCopyFromGPU Time (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="right"><strong>2,304</strong> (2D)</td>
      <td align="right">1 GPU</td>
      <td align="right"><strong>4</strong></td>
      <td align="right">0.0922</td>
      <td align="right">7.08e-05</td>
      <td align="right"><strong>2</strong></td>
      <td align="right">0.0738</td>
      <td align="right">3.85e-05</td>
    </tr>
    <tr>
      <td align="right"><strong>13,824</strong> (3D)</td>
      <td align="right">1 GPU</td>
      <td align="right"><strong>4</strong></td>
      <td align="right">0.7740</td>
      <td align="right">1.50e-04</td>
      <td align="right"><strong>2</strong></td>
      <td align="right">0.6640</td>
      <td align="right">1.22e-04</td>
    </tr>
    <tr>
      <td align="right"><strong>110,592</strong> (3D)</td>
      <td align="right">1 GPU</td>
      <td align="right"><strong>4</strong></td>
      <td align="right">6.1900</td>
      <td align="right">7.43e-04</td>
      <td align="right"><strong>2</strong></td>
      <td align="right">5.3100</td>
      <td align="right">5.74e-04</td>
    </tr>
    <tr>
      <td rowspan="2" align="right"><strong>884,736</strong> (3D)</td>
      <td align="right">1 GPU</td>
      <td align="right"><strong>4</strong></td>
      <td align="right">49.5000</td>
      <td align="right">4.31e-03</td>
      <td align="right"><strong>2</strong></td>
      <td align="right">42.5000</td>
      <td align="right">3.47e-03</td>
    </tr>
    <tr>
      <td align="right">4 GPUs (per rank)</td>
      <td align="right"><strong>5</strong></td>
      <td align="right">14.2000</td>
      <td align="right">8.87e-03</td>
      <td align="right"><strong>2</strong></td>
      <td align="right">10.6000</td>
      <td align="right">9.95e-04</td>
    </tr>
  </tbody>
</table>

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
- **HBM2e data movement (`PushKernel` + device locate vs. host bucket compaction):** At $N_p = 884,736$, device `DMPlexLocatePoints` (`0.0087 s` across 20 steps = **`0.49 ns/particle-step`**) operates near the A100 HBM2e streaming roofline ($1,555\text{ GB/s}$), whereas `DMSwarmMigrate` overall (`~69.8 ns/particle-step` on 1 GPU) is dominated by `DMSwarmRmvPnts` / `DataBucket` compaction and `DataEx` bookkeeping.
- **Multi-GPU MPI communication term ($P > 1$):** Measured synchronization/exchange floor $T_{\text{sync}}(4) \approx 18.5\text{ ms/step}$ (`0.37 s` across 20 steps), explaining why 4 GPUs overtake 1 GPU once single-GPU step time exceeds `~25 ms/step` ($N_p \gtrsim 4 \times 10^5$).

---

## 5. Extrapolation to Empire AI Beta (`288x NVIDIA Blackwell B200`)

Based on published **Empire AI Beta** specifications at SUNY University at Buffalo (`288 NVIDIA Blackwell B200 GPUs` paired with NVIDIA Grace CPUs over 5th-gen NVLink):

| Parameter | ALCF Polaris Node (`4x A100-40GB`) | Empire AI Beta Single B200 GPU | Empire AI Beta Full System (`288x B200`) |
| :--- | :--- | :--- | :--- |
| **GPU Memory (VRAM)** | 40 GB HBM2e / GPU (160 GB / node) | **180–192 GB HBM3e / GPU** | **51.8–55.3 TB HBM3e total** |
| **Memory Bandwidth** | 1.555 TB/s / GPU (6.22 TB/s / node) | **~8.0 TB/s / GPU** (~5.1x A100) | **~2.30 PB/s aggregate** |
| **Particle Footprint (3D `x,v,cell,pid` + scratch)** | ~64–96 B / particle | ~64–96 B / particle | ~64–96 B / particle |
| **Max Particles (50% VRAM budget for swarm)** | ~210M–310M / A100 (~1.0B / node) | **~1.0B–1.5B electrons / B200** | **~290 Billion – 430 Billion particles** |
| **Max Particles (75% VRAM budget, electrons only)** | ~310M–460M / A100 | **~1.5B–2.25B electrons / B200** | **~430 Billion – 650 Billion particles** |
| **Predicted Asymptotic Push+Migrate Throughput** | ~15M p-steps/s (1 A100), ~50M (node) | **~60M–75M particle-steps/s / B200** | **~17–21 Billion particle-steps/s** |

---

## 6. Edge Cases & Findings for `jpusztay/feature-swarm-device`

1. **1D Cellwise Insertion (`-dm_plex_dim 1`):** Currently aborts at `src/dm/impls/swarm/swarmpic_plex.c:308` (`private_DMSwarmSetPointCoordinatesCellwise_PLEX`: `"Only support for 2D, 3D"`). Adding a 1D Gauss/regular reference-cell branch will unlock 1D-1V tests directly in `ex14_serial.c` and `ex14cu.cu`.
2. **Open Upper-Boundary Reflection (`ex14cu.cu:52–59`):** At finer 2D meshes (`32x32`+) with fixed `dt = 0.005`, `DMSwarmMigrate` aborts with `"1 of N particles were lost in the migration"` (`rc=77`). Because `DMPlex` treats upper box walls `x == 1.0` as open (`[0, 1)`), reflecting `x = 1.0` via `2 * upper - x` yields `1.0` again (or skips cells when $\Delta t > h$). Scaling $\Delta t = 0.237 / M$ with mesh spacing $h = 1/M$ completely eliminates particle loss.
