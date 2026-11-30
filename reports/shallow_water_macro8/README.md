# A conservative neural network for eight-step shallow-water prediction

Given the current water depth (*h*) and discharge per unit width (*hu*) in 256 cells, the network predicts both fields eight time steps ahead. When the guard accepts a prediction, the solver advances the entire block without a Riemann solve. When the guard rejects it, the solver restarts from the block's input and takes eight Godunov steps. On one CPU core, this approach took less time than eight standard Godunov steps, including the cost of the guard and any recomputation. When the comparison also required matching accuracy in both variables against analytical or fine-grid references, classical approximate solvers were faster.

## Design choices from prior work

- Keppler et al. trained a model to predict two-dimensional dam-break flows at several times from the initial field. They observed that the model smoothed sharp wavefronts. Here, the grid is fixed and one-dimensional, and the evaluation measures errors in depth, discharge, and shock position separately. [Water Resources Research](https://doi.org/10.1029/2025WR042156)
- Chen, Gelb, and Lee learned a flux shared by adjacent cells for hyperbolic conservation laws, including the one-dimensional shallow-water equations. Here, the network estimates the **time-averaged flux over a block**. The difference between the fluxes at a cell's two faces determines its final state. [Designing Neural Networks for Hyperbolic Conservation Laws](https://arxiv.org/abs/2211.14375)
- Brandstetter, Worrall, and Welling studied temporal bundling, which predicts several future states in one call. Here, the network predicts **one endpoint, after eight steps**. The experiment measures the time saved by skipping solver calls, the cost of checking predictions, and how often the guard accepts a prediction that exceeds the error tolerance. [ICLR 2022](https://openreview.net/forum?id=vSix3HPYKSU)

## Model and reference data

The domain is 1 m long, with a flat bed, positive water depth, open boundaries at both ends, and gravity of 9.81 m/s². The fixed reference step uses Δt/Δx = 0.07 s/m, so one block spans 0.0021875 s. At each cell face, eight ReLU units encode six features derived from the depths and velocities on either side and the differences between the states. A spatial convolution combines information from 15 neighboring faces to predict the flux. All positions share the same 596 learned parameters. Adjacent cells use the same flux at their common face, so mass and momentum transferred through an interior face cancel in the sum over cells. At each end of the domain, the solver uses the physical flux of the boundary cell. [Training code](../../shallow_water/macro8_model.py) · [C inference kernel](../../shallow_water/macro8_predict.c)

The input families include smooth waves, dam breaks with varying locations and orientations, approaching waves, and fields already advanced by a classical solver. Independent sets contain 256 training cases, 256 candidates for additional training, 96 development cases, and 256 cases for calibrating the guard threshold. Starting from the initial model, two variants received the same amount of additional training. One used 64 randomly sampled trajectories. The other used the 32 candidates with the largest relative errors and 32 more sampled at random. All 256 candidates already met the original mean-error tolerances. This first comparison therefore measures **the effect of prioritizing large errors even when all candidates pass**. Two additional evaluation sets each contain 128 cases. One follows the training distribution. The other changes the ranges of depth contrast, velocity, and spatial wave frequency. [Data generation](../../shallow_water/macro8_data.py) · [Training records by model](training.json)

## What the guard checks

1. Check that all outputs are finite and all predicted depths are positive.
2. Check the total mass and momentum balances, including inflow and outflow at the two ends. Computing the boundary-flux history requires a constant state across at least eight cells at each end of the input. If this condition fails, use Godunov.
3. On short intervals spanning two cells, compare the predicted change with the change implied by fluxes approximated from the start and end of the block. Accept scores up to a threshold chosen on the calibration set, where low scores were associated with small endpoint errors.

The default tolerances require **mean absolute errors (MAEs) across the 256 cells of each field to be at most 0.01 m for depth and 0.04 m²/s for discharge**. The reference is eight Godunov steps from the same input on the same grid. The guard is empirical. A test constructs a positive, conservative prediction with a near-zero local residual and a depth MAE of 0.0208 m. The mathematical guarantee from the earlier interface-depth experiment applies only to that interface problem. [C guard and fallback](../../shallow_water/macro8_guard.c) · [Calibration results](guard.json) · [Counterexample test](../../tests/shallow_water/test_macro8_guard.py)

## Accuracy and runtime for one block

The benchmark ran optimized FP64 C kernels on one AMD EPYC 9V74 core. Each timing is the median of 13 measurements. Each measurement processes 128 fields sequentially and divides the total elapsed time by 128. The timings include model calls, guard checks, memory allocation, and eight-step recomputation after rejection where applicable. The comparison includes Godunov with a strict check on the intermediate water depth, Godunov with a standard Newton stopping criterion, and classical methods that take larger CFL-limited steps to the same physical time.

| Runtime per field or case count | In-distribution | Shifted |
| --- | ---: | ---: |
| Eight Godunov steps with the standard Newton stopping criterion | 40.69 µs | 43.97 µs |
| One neural prediction, trained with priority on large errors | 5.86 µs | 6.21 µs |
| Same network with guard and fallback | 6.78 µs | 10.26 µs |
| Accepted / total | 128 / 128 | 109 / 128 |
| Accepted above tolerance / all accepted | 0 / 128 | 8 / 109 |
| Final outputs within tolerance | 128 / 128 | 120 / 128 |
| Inputs already within tolerance if returned unchanged | 35 / 128 | 7 / 128 |

An independent accuracy check used analytical cell averages for dam breaks. For other cases, the reference copied the same initial cell averages onto a four-times-finer grid, advanced them with Godunov, and averaged the solution back onto the coarse grid. To qualify as accuracy-matched on a given input set, a method's depth and discharge MAEs both had to be at most 1.05 times the corresponding MAE of strict Godunov. The fastest qualifying methods were Rusanov for in-distribution inputs (6.03 µs) and HLLE for shifted inputs (9.40 µs). The guarded network's discharge MAEs were 0.00962 and 0.02357 m²/s, above the respective targets of 0.00843 and 0.01547 m²/s, so it did not achieve a speedup at matched accuracy. For one-block dam breaks, its mean shock-position errors were 0.098 and 0.214 cells, respectively. [Timings and errors in depth, discharge, and wave position](benchmark.json)

After all training and calibration cases passed at the default tolerances, a second experiment tightened both limits tenfold, to 0.001 m and 0.004 m²/s. The weights stayed fixed, and the score threshold was recalibrated using only the calibration data. The guard accepted 38/128 in-distribution cases, all within tolerance. It accepted 5/128 shifted cases, one of which exceeded both error limits. The guarded method took 27.60 µs per in-distribution field and 65.43 µs per shifted field. Whether it saved time over eight standard steps depended on both the input distribution and the tolerance. [Tighter-tolerance results](strict.json)

## 64-step rollouts

Each method advanced 48 initial fields from each evaluation set through eight consecutive blocks, using its own output as the input to the next block. For each trajectory, the endpoint error was measured against a reference trajectory starting from the same initial field. To measure the local error of each accepted block, the reference solver was also run from the field that the guard received at the start of that block. The reported runtimes exclude these retrospective checks.

| Eight-block outcome | In-distribution | Shifted |
| --- | ---: | ---: |
| Unguarded neural trajectories that maintained positive depth | 48 / 48 | 33 / 48 |
| Trajectories completed with the guard and fallback | 48 / 48 | 48 / 48 |
| Accepted blocks exceeding tolerance / all accepted blocks | 24 / 315 | 64 / 263 |
| Guarded endpoint depth MAE against the 4× finer grid | 0.00713 m | 0.01135 m |
| Guarded endpoint discharge MAE against the 4× finer grid | 0.03745 m²/s | 0.06352 m²/s |

The guard and fallback prevented all 15 observed negative-depth failures. Even for in-distribution inputs, repeated predictions produced above-tolerance errors that the single-block evaluation had missed. These results come from one hardware platform and one initial training seed. The 48 fields in each rollout set were drawn from the corresponding single-block evaluation set. [Block-level results](trajectory.json)

Over all eight blocks, the guarded neural solver took 360.07 µs in-distribution and 444.26 µs on shifted inputs. On the same trajectories, Godunov with the standard Newton stopping criterion and a CFL-based time step took 217.23 and 267.31 µs, respectively. CFL-based HLLE took 71.14 and 86.25 µs. Extrapolating the single-block speedup would miss this change in relative performance. [End-to-end 64-step timings](trajectory_timing.json)

![Depth and discharge after 64 steps for a dam break with initial depths of 4 m and 1 m](dam_break.png)

## Retraining on states visited by the neural solver

Repeated predictions in the first experiment exposed errors that the single-block evaluation had not exposed. In the follow-up, the original model advanced 128 training-only initial fields for up to eight blocks. At each block, the classical solver took eight steps from **the state reached by the model itself** to produce a target for the next prediction. Of the 1,023 intermediate states with reference targets, 103 produced errors above the original model's default tolerance. One additional state violated the reference solver's CFL condition and could not be labeled. Both replay models started from the original weights and trained on 96 states for the same number of updates. Uniform replay sampled six states where the original model exceeded tolerance. Prioritized replay sampled 55 such states.

After freezing the weights, the models were tested on IDs 256–287 in each distribution, which had been excluded from the earlier evaluation. The first two rows count unguarded 64-step trajectories whose endpoint depth and discharge both matched the same-grid Godunov trajectory within the default tolerances. The denominator includes runs that stopped at a negative depth.

| Outcome out of 32 trajectories | Before retraining | Uniform replay | Prioritized replay |
| --- | ---: | ---: | ---: |
| In-distribution endpoints within tolerance | 18 | 32 | 32 |
| Shifted endpoints within tolerance | 4 | 15 | 15 |
| Shifted trajectories completed with positive depth | 23 | 30 | 27 |

Both replay methods improved endpoint accuracy by training on states visited during rollout. Prioritizing difficult states showed no consistent advantage over uniform replay in this comparison. [Retraining results and failure records](replay.json) · [Experiment code](../../shallow_water/macro8_rollout_replay.py)

## Held-out evaluation of the retrained models

The default solver uses the uniform-replay model with the guard. It was selected before evaluation on fresh fields that had been held out of both training and model selection (IDs 320–383, 64 per distribution). Each set of weights received its own guard threshold, fitted on the independent calibration set. The original, uniform-replay, and prioritized-replay models share the same inference architecture and C code. Only the weights change.

| One eight-step block, default replay model | In-distribution | Shifted |
| --- | ---: | ---: |
| Eight Godunov steps with the standard Newton stopping criterion | 44.77 µs | 46.21 µs |
| Neural prediction, guard, and fallback | 6.95 µs | 9.38 µs |
| Blocks accepted / recomputed | 64 / 0 | 57 / 7 |
| Accepted blocks exceeding tolerance / all accepted blocks | 0 / 64 | 2 / 57 |
| Fastest method meeting the matched-accuracy target against the independent reference | 6.21 µs, Rusanov | 10.00 µs, HLLE |

On shifted inputs the guarded neural solver was faster than HLLE, but its mean discharge error against the independent reference was 0.02066 m²/s, above the target of 0.01338 m²/s. Its in-distribution discharge error of 0.00945 m²/s also exceeded the target of 0.00880 m²/s. The solver emulated first-order Godunov quickly. These results did not establish a speedup at matched accuracy against the independent PDE reference. [Held-out single-block evaluation](replay_evaluation.json) · [Frozen guard thresholds](replay_guard.json)

For each distribution, 32 of the same fresh fields (IDs 320–351) were advanced through eight consecutive blocks. Each block received a separate reference solution from its own input state to count incorrect acceptances. The ratios below give **accepted blocks exceeding tolerance / all accepted blocks**. The 64-step timing includes recomputation after rejection.

| 64-step method | Incorrect acceptances, in-distribution | Incorrect acceptances, shifted | Runtime, shifted | Endpoint depth and discharge MAE against the 4× finer grid, shifted |
| --- | ---: | ---: | ---: | --- |
| Original model with guard | 22 / 208 | 39 / 181 | 443.1 µs | 0.01167 m, 0.06483 m²/s |
| Uniform replay with guard | 0 / 213 | 19 / 203 | 382.3 µs | 0.01006 m, 0.05076 m²/s |
| Prioritized replay with guard | 0 / 214 | 12 / 205 | 393.2 µs | 0.01048 m, 0.04836 m²/s |
| CFL-based HLLE | N/A | N/A | 89.6 µs | 0.00580 m, 0.02268 m²/s |

All three guarded models completed all 64 trajectories. On the shifted evaluation set, prioritized replay had the lowest fraction of incorrect acceptances, while uniform replay was the fastest neural method. HLLE was faster and more accurate than all three. The observed counts provide no probabilistic guarantee, and acceptances within each trajectory are dependent. [Held-out 64-step evaluation](replay_trajectory.json)

![Depth and discharge after 64 steps for the same 4 m and 1 m dam break following retraining on visited states](dam_break_retrained.png)

## Spatial coupling for dam breaks drawn from the training distribution

The following command compares fixed-step Godunov, the neural solver alone, and the spatially coupled solver. It uses the same single-dam sampling rule as training. All three methods advance the same 256-cell grid to the time reached after 64 reference steps. Each prediction is compared with cell averages of the analytical solution.

```bash
python -m shallow_water.macro8_spatial_dam
```

The original 16 dam cases have IDs from `test-000321` through `test-000381`, and the 128 new cases run from `test-000385` through `test-000893`, both in increments of four. Both sets use the original test seed and generator. The shallow-side depth ranges from 0.65 to 1.45 m, the deep-to-shallow depth ratio from 1.25 to 2.90, and the initial velocity, common to both sides, from −0.70 to 0.70 m/s. The deeper water is equally likely to lie on either side of the gate. The generator places the gate at a cell face between 0.25 and 0.75 m. All cases use the same pretrained model with no additional training.

The coupling interface stays at the initial gate position. In each block, the spatially coupled solver uses the neural model trained with uniform replay on the deep side and Godunov on the shallow side. The two cells adjoining the interface share the same flux integrated over eight Godunov steps. Each solver reads eight cells across the interface. The coupled run uses neither the whole-field guard nor fallback. If a method fails, the program records the first failed block and its status code.

All three methods completed all 128 new cases. Averaged over cases, Godunov's depth and discharge MAEs were 0.00768 m and 0.03130 m²/s, respectively. The corresponding values for the spatially coupled solver were 0.00731 m and 0.03012 m²/s. The coupled solver had lower depth MAE in 62 cases, lower discharge MAE in 52, and lower MAE in both variables in 51. Godunov had smaller mean errors in peak discharge magnitude and shock position on this set.

For each set, the program prints the number of completed cases, MAE, shock-position error in cells, error in peak discharge magnitude in m²/s, and runtime. MAE reductions and counts of cases with lower error use cases completed by both methods. After one warmup, the benchmark times repeated native calls for the full 64-step trajectory and reports the mean of the per-case medians. The Godunov baseline uses the reference kernel (mode 6, intermediate-depth tolerance 1e−8 m). Use `--cases` to set the number of new cases, `--repeats` to set the number of timing repetitions, and `--out` to set the output path. [Per-case inputs, errors, timings, and summary statistics](spatial_dam.json)

## Running the experiments

Run the commands from the repository root with Python 3.12, NumPy, and GCC. Generating plots also requires Matplotlib. The first command uses the saved weights and thresholds. With no input file, the solver starts from a dam break with water initially at rest, 4 m deep on the left and 1 m deep on the right.

```bash
python -m shallow_water.macro8 --blocks 1
python -m shallow_water.macro8 --blocks 8 --plot dam_break_retrained.png
python -m shallow_water.macro8 --weights offline-hard --blocks 8 --plot dam_break.png
python -m shallow_water.macro8 --input state.npy --blocks 8 --out predicted.npy
python -m unittest discover -s tests/shallow_water -v
```

An input file contains a numeric array with 256 rows and two columns, depth (m) followed by discharge per unit width (m²/s). Use `--method neural` to run the neural solver without the guard, or `--method hlle` to run the classical HLLE solver to the same physical time. The command-line program compiles the native code at startup. The timings above cover the compiled kernels and exclude Python startup, compilation, training, and subsequent reference-solution calculations. When processing several fields in one program, load the library once with `build_replay_native` and reuse it. [Command-line interface](../../shallow_water/macro8.py) · [Loader for the released weights](../../shallow_water/macro8_replay_native.py)

To reproduce the experiments from training onward, run the commands in the order below. Each command overwrites the results for its experiment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m shallow_water.macro8_model
python -m shallow_water.macro8_guard
python -m shallow_water.macro8_benchmark
python -m shallow_water.macro8_strict
python -m shallow_water.macro8_trajectory
python -m shallow_water.macro8_trajectory_timing
python -m shallow_water.macro8_rollout_replay
python -m shallow_water.macro8_replay_evaluation
python -m shallow_water.macro8_replay_trajectory
```
