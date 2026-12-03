# reseact.esm — ReSEACT: a differentiable regional chemical-transport model

ReSEACT is a 3-D chemical-transport model written as an **esm document** (`reseact.esm`,
esm 2.0.0): GEOS-FP meteorology, monotone flux-form PPM transport, the SuperFast
gas-phase mechanism with Fast-JX photolysis, PBL mixing, dry and wet deposition, and
NEI2016 emissions, on a native slice of the GEOS-FP 4°×5° grid (CONUS by default:
13×7×72 cells, 85,176 states). The model is compiled by EarthSciAST either to native
Julia or, through Reactant/XLA, to a StableHLO program that Enzyme differentiates.

The headline result (2026-09-05): the gradient of mean surface O₃ over 48 h of CONUS
with respect to all 160 runtime scalars of the model, in 47 min of loop time on one
40-core CPU node, exact to 1.3e-11 against the single-process reference. Five days is
the runner's default and projects to about 2 h of loop.

## Layout

| Path | What it is |
|---|---|
| `reseact.esm` | The model. Imports rules and components BY REFERENCE from sibling repos (see below). |
| `reseact.run.json` | EarthSciIntegrator schedule for the CONUS week. Each 300 s Lie step advances transport with SSPRK43, then chemistry with Rosenbrock23 and a symbolic block Jacobian. |
| `run_reseact_integrator.jl` | Native Julia forward runner using the libraries pinned in `integrator-jl`. See [running with EarthSciIntegrator](#running-with-earthsciintegrator). |
| `run_reseact.jl` | Native runner: SciML operator splitting on the CPU. The reference. |
| `run_reseact_reactant.jl` | Compiled runner: the same split through Reactant/XLA. |
| `run_reseact_adjoint.jl` | **The gradient runner.** Defaults to the 5-day CONUS adjoint. Its header is the authoritative record of what has been run, what it cost, and what is still unproven. |
| `tools/adjoint_gradient.jl` | The adjoint driver the runner wraps: host-lifted adaptive loops, per-macro-step checkpoints, replay, Enzyme VJPs, chemistry sharding. |
| `tools/shard_chem.jl`, `tools/shard_kernel.jl`, `tools/shard_exec.jl`, `tools/shard_worker.jl`, `tools/capacity_chem.jl` | Chemistry sharding (`RESEACT_ADJ_SHARDS`). `shard_chem.jl` owns the DECOMPOSITION, `shard_kernel.jl` the per-shard program, `shard_exec.jl` the EXECUTOR seam (`RESEACT_SHARD_EXEC=process`, the default, or `inprocess`), `shard_worker.jl` the Distributed worker end of the process executor. |
| `tools/frozen_device_loop.jl` | The differentiated map as ONE device program per macro-step half (`RESEACT_ADJ_DEVLOOP`, default off). A portability change for accelerators; slower on CPU. |
| `tools/rx_rhs.jl` | The compiled-RHS seam: every program in the repository is built here. |
| `tools/reactant_handoff/` | Traced integrator (`rx_traced_integrator.jl`), operator-split loop, symbolic block-Jacobian gather. |
| `prototypes/reseact_3d_chem/` | Split/build machinery shared by the runners (`split_common.jl`), block Jacobian, hybrid-coordinate coefficients. |
| `prototypes/reseact_3d_chem/geosfp_grids.jl` | The GEOS-FP **resolution table** — URL tokens, cell spacings, native extents, per-resolution CONUS box. Dependency-free, so the launcher and the drivers read the same rows. |
| `tools/diag/` | ~130 measurement probes and their sbatch files. Each probe's header records its measured result; they are the provenance for every number in the docs. |
| `tools/diag/README-retired.md` | The probes deleted with the emitter they measured, and which document each was the provenance for. |
| `run-model-jl/` | The Julia environment (Project + Manifest). |
| `DIFFERENTIABILITY_PLAN.md` | The adjoint plan, blockers, and §6: the wall-time campaign toward the 30-minute target, with every measured lever and negative result. |
| `HELPERS.md` | What each runner depends on and where the helpers should eventually live upstream. |
| `INDEX_RANGE_READS.md` | Plan for reading only the model's window out of the GEOS-FP files — what the pushdown seam already provides, the one missing reader capability, and what each step buys. |
| `tools/diag/README-nondet.md` | The XLA:CPU nondeterminism (race) and its workaround, on by default. |

## Prerequisites

* **Julia 1.12** (developed on 1.12.6). Linux x86-64; everything runs on CPU
  (XLA:CPU). The GPU backend is deliberately not used.
* **Sibling repositories**, checked out next to this one so that `../EarthSciDiscretizations/...`
  and `../EarthSciModels/...` resolve from `reseact.esm`, and so the Julia environment can
  `develop` the packages. State used for the 2026-09-05 results (all on GitHub under
  `EarthSciML/`):

  | Repo | State the 2026-09-05 results ran on | Role |
  |---|---|---|
  | `EarthSciAST` (`pkg/EarthSciAST.jl`) | branch `oop-delete` — the direct StableHLO emitter is the compiled backend and the out-of-place runtime walk is gone. Use `main` once it merges. | compiler: the `:oop` build product (compiled tree-walk IR) and `EarthSciASTReactantExt`'s direct emitter |
  | `EarthSciASTDiff` (`pkg/EarthSciASTDiff.jl`) | `main` `7f83c11` — REQUIRED: the driver calls `prepare_jacobian(; source_layout)`, which this commit adds | symbolic block Jacobian (`jac=:sym`) |
  | `EarthSciASTSplitter.jl` | `main` `35902c6` | transport / chemistry split |
  | `EarthSciIO` (`julia/`) | `main` `d109951` (v0.1.3) | GEOS-FP / NEI providers, on-disk cache |
  | `EarthSciDiscretizations` | `main` (`grids/latlon3d/`, `regridding/`, `reprojection/` identical on `main` and the `a9a7c3d` branch the runs used) | PPM stencil rules referenced by the model |
  | `EarthSciModels` | `main` ≥ `8a25818` (runs used `bf9a7e3`, which contains it) | GEOS-FP, NEI2016, SuperFast, Fast-JX, deposition components |

  The runner's provenance block prints exactly these for any run, so compare against
  it rather than this table when in doubt. `tools/diag/provenance/` keeps the patch
  that was uncommitted in EarthSciASTDiff at the time of the 48 h runs (now `7f83c11`, compat widened in `0bd517f`).

  The Manifest pins Reactant v0.2.280 and Enzyme v0.13.199. It still RECORDS
  EarthSciAST as v0.1.1 while the checkout's Project.toml says 0.2.0; path-developed
  packages load from the path regardless, and the `Pkg.develop` step below re-resolves
  the record. (EarthSciASTDiff's compat was widened to `0.1, 0.2` for the same reason.) Other Reactant versions
  have not been validated; 0.2.274–0.2.284 have all shown the checkpointing bug noted
  in the plan, and the race workaround is required on every one of them.

## Setting up on another machine

1. Clone this repo and the six siblings into one directory.
2. Re-point the environment's development paths. `run-model-jl/Manifest.toml` records
   them as absolute paths (`path = "/projects/.../EarthSciAST/pkg/EarthSciAST.jl"` etc.).
   From the repo root:
   ```bash
   julia --project=run-model-jl -e '
     using Pkg
     Pkg.develop(path="../EarthSciAST/pkg/EarthSciAST.jl")
     Pkg.develop(path="../EarthSciASTDiff/pkg/EarthSciASTDiff.jl")
     Pkg.develop(path="../EarthSciASTSplitter.jl")
     Pkg.develop(path="../EarthSciIO/julia")
     Pkg.instantiate(); Pkg.precompile()'
   ```
3. Data. EarthSciIO caches GEOS-FP and NEI slices under `$EARTHSCIDATADIR`
   (default `/scratch.local/$USER/earthsci-cache`; never a home directory with an inode
   quota). Set it, and make the NEI2016 mirror resolvable: the component
   `EarthSciModels/components/earthsci_data/nei2016_monthly.esm` points at
   `../../data/...`, so create `EarthSciModels/data -> $EARTHSCIDATADIR` (gitignored).
   `EARTHSCI_OFFLINE=1` forbids downloads. The 48 h CONUS gradient needs three days of
   GEOS-FP files (the forcing window plus the day its final bracket lands in) and the
   NEI2016 monthly files for the month.
4. `export RESEACT_RXENV=$PWD/run-model-jl` (the probes and sbatch files read it).

## Running

### Running with EarthSciIntegrator

Place `EarthSciModels` and `EarthSciDiscretizations` beside this repository so the planner can resolve the model imports. The `integrator-jl` environment pins the EarthSciIntegrator and EarthSciAST review commits used together here. The benchmark environment uses Julia 1.13.3. Julia's package manager installs both libraries. The runner uses their native initial-condition evaluation, forcing cache and solver workspaces.

Set `EARTHSCIDATADIR` to your GEOS-FP and NEI2016 cache. The runner accepts both a shared `v1` cache from the native runner and EarthSciIntegrator's per-source directories. With all files present, set `EARTHSCI_OFFLINE=1` to reuse them offline.

Run from the dedicated Julia environment.

```bash
julia --project=integrator-jl -e 'using Pkg; Pkg.instantiate()'
OPENBLAS_NUM_THREADS=1 julia --project=integrator-jl -t 16 --gcthreads=1 run_reseact_integrator.jl
```

The default run covers seven days from 2016-01-01 01:30 UTC on the 13 × 7 × 72 CONUS grid. It evaluates the model's initial conditions with GEOS-FP data, including the pressure-dependent air mass in each column. Set `RESEACT_CSV` to write the ozone, OH, NO₂ and air-mass diagnostics at every 300 s macro-step boundary. The returned Julia `run` contains the full state at each boundary in `run.checkpoints` and the final state in `run.u`. Set `RESEACT_CHECKPOINT_DIR` to an existing scratch directory to keep the checkpoint history in a temporary file for the lifetime of the Julia process. Indexed access, CSV output and replay work with either storage mode.

For repeated runs, save a plan once. The following commands write the full-week diagnostics. The CPU runs used 16 compute threads, one BLAS thread and one GC marking thread.

```bash
julia --project=integrator-jl -O0 -t 2 run_reseact_integrator.jl plan logs/conus-week
RESEACT_CSV=logs/conus-week.csv OPENBLAS_NUM_THREADS=1 julia --project=integrator-jl -t 16 --gcthreads=1 run_reseact_integrator.jl run logs/conus-week
```

The plan fixes the interval, model and numerical settings. At planning time, `RESEACT_T0` and `RESEACT_SOLVE_SECS` select the start and duration in model seconds, and `RESEACT_CONFIG` selects an alternate run config. Plan again after changing the run config, the model or any imported component. To repeat a solve in the same Julia session, call `forward!(run)` on the run returned by `run_reseact(dir)` after including the script.

#### Forward performance

The chemistry terms are cell-local. The schedule gives 32 groups of cells independent adaptive Rosenbrock23 controllers, so a difficult cell limits the step size only within its group. Shard controllers step through the wet-deposition rain threshold. The global controller also locates threshold crossings. Transport advances the entire grid with SSPRK43. For a global-controller baseline, set the chemistry leaf's `control.dt_scope` to `"global"`, remove its `partition` entry and plan the same interval with both configurations.

The timings cover the same 85,176 initial values, forcing and tolerances. The 300 s and one-hour measurements are warm repeats. The week includes first-solve Julia compilation and excludes planning and model construction. The allocation had 20 Xeon Gold 6248 cores, each sharded case used 16 chemistry workers, and some benchmarks shared the allocation. The global baseline spent much of its time evaluating both sides of the rain threshold for 5,302 initially dry cells.

| EarthSciIntegrator configuration | First 300 model seconds | First model hour | Full seven-day solve |
|---|---:|---:|---:|
| Global chemistry, unmodified 0.4.0 | 1,759.61 s | — | — |
| 32 shards × 128 lanes, unmodified 0.4.0 | 5.80 s | 47.53 s | 2 h 54 min 26 s |
| 32 shards × 128 lanes, specialized SSPRK and Rosenbrock stages | 1.19 s | 15.99 s | 2 h 30 min 19 s |
| 32 shards × 205 lanes, specialized stages | 5.12 s | 35.62 s | 2 h 12 min 2 s |
| **32 shards × 205 lanes, specialized stages and reused forcing inputs** | **0.675 s** | **10.58 s** | **40 min 3 s** |

For the specialized-stage and reused-forcing configurations, the 205-lane short repeats ran immediately after the seven-day simulation in the same process. The 128-lane short repeats ran in a separate benchmark process. In that benchmark, planning took 12 min 19 s at `-O0` and building the saved plan took 9 min 30 s. The four weekly diagnostic CSVs were byte-identical across all 2,017 checkpoints. The three optimized final vectors also matched bit for bit across all 85,176 entries. Final mean O₃ was 37.99382172 ppb.

Passing the SSPRK stage accumulator as an argument avoids boxing its elements. Specializing the Rosenbrock context on the Jacobian structure lets Julia compile the chemistry stage arithmetic for the concrete solver. At fixed shard and lane counts, the optimized and original libraries produced bit-identical values for every state at all 13 checkpoints of the first hour.

At 32 shards, 205 lanes fit the largest shard in one batch. In a daylight hour with specialized stages, 32 shards on 16 workers took 15.8 s. Testing 40 shards on 20 workers gave 15.4 s and 64 shards on 16 workers gave 15.8 s. Allocation profiling identified repeated gathers of cell-local forcing data in the chemistry stages. Reusing EarthSciAST's pre-gathered inputs while the forcing set and cell list match cut cumulative allocations for the warm first hour from 219.7 GB to 4.61 GB. Each stage still evaluates the current time, parameters and state.

The starting air masses matched an independent calculation from the raw GEOS-FP surface pressures in all 6,552 cells. After seven days the integrated layer thickness differed from the hydrostatic calculation by at most 0.069 Pa, with a maximum relative error of 1.98 × 10⁻⁵. After the first 300 s, the largest cellwise differences from the global EarthSciIntegrator run were 1.81 × 10⁻⁶ ppb for O₃ and 2.83 × 10⁻⁸ ppb for OH. The air masses matched exactly between the two runs. In a separate daylight-hour test, the largest endpoint differences from a Rodas4 run with 100× tighter transport and chemistry tolerances were 0.000981 ppb for O₃ and 3.66 × 10⁻⁸ ppb for OH.

### Reactant and adjoint runs

Everything of production size is a **batch job**: it wants a whole 40-core node with
160 GB. Never run a CONUS build in a shared interactive cgroup (page-fault thrash for
hours; see the plan's operational note).

```bash
mkdir -p logs
sbatch tools/diag/adjoint_conus_5d.sbatch          # 5-day CONUS gradient (the default)
sbatch --export=ALL,RESEACT_ADJ_NMACRO=576 tools/diag/adjoint_conus_5d.sbatch   # 48 h
```

### Resolution

`RESEACT_RES` selects the GEOS-FP grid; the row carries the URL, the cell
spacings, the native extent and the **CONUS index box**, so the same geography
(lon −125..−65, lat 26..50) is simulated at whichever resolution is asked for:

| `RESEACT_RES` | native grid | CONUS columns | A3dyn per day |
|---|---|---|---|
| `4x5` (default) | 72 × 46 × 72 | 13 × 7 = 91 | 28 MB |
| `2x2.5` | 144 × 91 × 72 | 25 × 13 = 325 | 111 MB |
| `0.25x0.3125` | 1152 × 721 × 72 | 193 × 97 = 18,721 | 3.8 GB |
| `0.25x0.3125_CH` | 225 × 161 × 72 | (China domain) | — |

The vertical is 72 hybrid levels in all of them, so `NLEV` and the `dA`/`dB`/
`Ap`/`Bp` tables never change with the horizontal.

**Measured scaling** (2026-09-06, one whole node per arm, 8 chemistry shards):

| arm | forward | backward | loop | all in |
|---|---|---|---|---|
| 4x5, 48 h | 1.160 s/window | 3.657 s/window | 46 min | 1 h 11 m |
| 4x5, 5 day | 1.147 s/window | 3.647 s/window | 1 h 55 m | 2 h 21 m |
| 2x2.5, 48 h | 4.088 s/window | 12.419 s/window | 2 h 38 m | 3 h 21 m |
| 2x2.5, 5 day | 4.185 s/window | 12.509 s/window | 6 h 41 m | 7 h 25 m |

Cost is **linear in cells, slightly sublinear**: 2x2.5 has 3.57× the columns and
costs 3.43× the 48 h loop and 3.48× the five-day loop. The window is linear too
— each five-day arm is 2.5× its own 48 h, with no degradation over 120 h. Halving the cell width did *not* force more substeps — the
adaptive controller took 28,384 inner steps against 27,973, because at 300 s
macro steps the substep count is set by accuracy, not CFL. Setup scales
sublinearly too (build 226 → 330 s). Full breakdown, including which per-window
line grew by how much, in `tools/diag/adjoint_res_scaling.sbatch`'s header. The nested North-America,
Europe and Asia domains are **not** offered: both mirrors carry only their
`soil` files, no meteorology, at every year sampled — high resolution over CONUS
means slicing the global 0.25° files, which the whole-file reader cannot yet do
economically (see `INDEX_RANGE_READS.md`).

```bash
sbatch --job-name=adjres-2x25-48h --time=12:00:00 \
       --export=ALL,RESEACT_RES=2x2.5,RESEACT_ADJ_NMACRO=576 \
       tools/diag/adjoint_res_scaling.sbatch
```

Small demonstration (minutes, any machine, all four validation stages):

```bash
RESEACT_NLON=6 RESEACT_NLAT=6 RESEACT_NLEV=8 RESEACT_ADJ_NMACRO=3 \
RESEACT_ADJ_CLAMP=0 RESEACT_ADJ_UJITTER=1e-1 RESEACT_ADJ_STAGES=fwd,adj,ref,fdtape \
julia --project=run-model-jl run_reseact_adjoint.jl
```

### The compiled right-hand side

Every compiled program in this repository — the two operator-split halves, the
symbolic Jacobian band model, and the capacity build inside each chemistry
shard — is built through one seam, `tools/rx_rhs.jl`, and that seam builds one
thing:

```julia
rx_rhs(f; var_map) == EarthSciASTReactantExt.direct_rhs_with_buffers(f; var_map)
```

`build_evaluator(doc; form = :oop)` returns the compiled tree-walk IR, and
EarthSciAST's direct emitter lowers that IR to StableHLO operation by operation:
no Julia broadcast trace in between, no fallback, and a construct it cannot
lower is a `EarthSciAST.DirectEmitError` naming the construct and the rule it
came from. Every driver prints what it compiled through on its first line, and
so does every chemistry shard worker.

The `:oop` build product is not callable on host arrays — it is IR, and calling
it raises `E_TREEWALK_OOP_NOT_EVALUABLE`. The checks OF THE BUILD (the
base-point finiteness guards and `validate_plan`) therefore evaluate the
compiled program once at the point being checked, through `rx_host_eval`: one
`@compile` of the program under test plus a host→device→host round trip. Host
evaluation of a model outside the compiled lane is `build_evaluator(form =
:inplace)`'s `f!`.

`RESEACT_RHS` is no longer a switch. A stale `RESEACT_RHS=traced` in an
environment or an sbatch file is refused by name rather than falling through to
the emitter that remains.

### The Julia environment

`run-model-jl` pins Reactant v0.2.280 and develops the released siblings from
the main checkouts. Three things needed by the compiled lane are on branches:
EarthSciAST's direct emitter, and the `faq`-node-tag fixes in
EarthSciASTSplitter and EarthSciASTDiff, without which the operator split copies
the whole tendency into both halves and the symbolic Jacobian comes back empty
(AGREEMENT.md section 2). Until those merge, run out of a hand-built project:

```bash
export JULIA_DEPOT_PATH=/scratch/$USER/oopretire-depot:/projects/illinois/eng/cee/ctessum/ctessum/.julia
export RESEACT_RXENV=/scratch/$USER/directonly-env      # Reactant 0.2.285 + the three branches
julia --project=$RESEACT_RXENV run_reseact_adjoint.jl
sbatch tools/diag/adjoint_conus_48h_direct.sbatch        # the 48 h CONUS gradient
```

**After those three branches merge**, `run-model-jl` needs two changes and no
others — it is not edited here because until the merge it would stop resolving:

```bash
julia --project=run-model-jl -e 'using Pkg; Pkg.add(name="Reactant", version="0.2.285")'
julia --project=run-model-jl -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
```

Reactant 0.2.285 is not optional: it is the version every number recorded since
2026-09-14 was measured on. Other versions have not been validated; 0.2.274–
0.2.284 have all shown the checkpointing bug noted in the plan, and the XLA:CPU
race workaround is required on every one of them.

What the compiled lane costs at 6x6x8 and what remains unproven is in
`run_reseact_adjoint.jl`'s header; where its compile time goes is
[COMPILE_COST.md](COMPILE_COST.md); that it computes the same thing as the
measurements it replaced is [AGREEMENT.md](AGREEMENT.md).

Every default in the runner is a `get!`, so the environment wins. The knobs that
matter: `RESEACT_RES` (GEOS-FP resolution), `RESEACT_NLON/NLAT/NLEV` and
`RESEACT_LON0/LAT0` (grid box, defaulting to the resolution's CONUS footprint),
`RESEACT_ADJ_NMACRO` (300 s macro steps),
`RESEACT_ADJ_SHARDS` (chemistry worker processes, default 8, 0 = single process),
`RESEACT_ADJ_JAC` (`sym`), `RESEACT_ADJ_STAGES` (`fwd,adj[,ref,fdtape]`),
`RESEACT_ADJ_OBJ` (objective, default `SuperFast.O3:surf`), `RESEACT_LABEL`,
`RESEACT_ADJ_CSV` (gradient output). The runner prints a **provenance block** at
start — the git HEAD and dirty state of this repo and of every developed sibling — so
a logged result can be tied to commits.

The forward-only runners: `julia --project=run-model-jl -t 8 run_reseact.jl` (native) and
`run_reseact_reactant.jl` (compiled); see `HELPERS.md` for their cost and agreement.

## What to expect (CONUS 13×7×72, 40-core node, 2026-09-05)

| | |
|---|---|
| setup (build ~4 min, Jacobian prep ~1 min, four compiles ~10 min, 8 shards ~10 min) | ~20 min |
| 48 h loop: forward 1.16 s/window, backward 3.66 s/window | 46 min (1 h 11 m all in) |
| **5-day loop: forward 1.15 s/window, backward 3.65 s/window** | **1 h 55 m (2 h 21 m all in)** |
| memory | ~3.5 GB per worker, driver peak ~45 GB |
| gradient checks | replay lands 0.0 at every one of 1,440 checkpoints, 0 retries over 70,401 VJP calls, J to 13 digits vs the 48 h runs |

The five-day window **has now been run end to end** (slurm 10386110, 2026-09-06):
1,440 macro steps, 70,401 accepted inner steps, J = 27.0756235696808 ppb. Days
3–5 are no longer unpaid-for. The same run at 2x2.5 is in
`tools/diag/adjoint_res_scaling.sbatch`, whose header carries the resolution
scaling.

The per-window budget, the remaining levers toward the 30-minute target, and the
measured negatives (including why the transport VJP costs 22x its step and what would
fix it) are in `DIFFERENTIABILITY_PLAN.md` §6.

## Rules learned the hard way

* No caches that grow with grid × run length (forcing-epoch cache, kept inner tapes):
  the model has to run far larger than CONUS.
* CPU only. The Quadro nodes' FP64 rate rules the GPU backend out.
* Measure in place; two "in-driver is 10x slower" inferences were wrong.
* The XLA:CPU race workaround (`sync=true`, vector width 128) stays on: it costs ~6%
  and buys 525x on O₃ agreement.
* `/tmp` is RAM and counts against the cgroup; the scratchpad is node-local and
  invisible to batch jobs. Write results under `logs/` (gitignored).
