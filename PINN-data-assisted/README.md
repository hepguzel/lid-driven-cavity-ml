# A data-assisted physics-informed neural network for lid-driven cavity flow at Re = 100

## Summary

The [data-free PINN](../PINN-data-free/README.md) reproduced the flow at Re = 100 from the equations alone, but underpredicted the peaks of v along the horizontal centreline by about 10%. Here, a small number of CFD points was added to its loss. With 25 points, 0.4% of the 6,400 CFD cell centres, the relative L2 errors away from the top corners fall from 6.1% (u), 11.2% (v) and 12.4% (p) to 0.4%, 0.8% and 1.0%, and both v-peaks are reproduced to within 1%. Using 50, 100 or 200 points brings no further improvement. Pressure improves as much as the velocity, although no pressure data are used: it follows from the momentum equations once the velocity is right.

Lesson: a few CFD points can correct what the equations alone could not. Beyond that, more data does not help, which suggests that the remaining error has another source.

---

## 1. The question

The data-free PINN satisfies the Navier–Stokes equations and the boundary conditions, but its solution is not accurate enough: the peaks of v are about 10% too small, and a better optimiser did not remove this error. A data-assisted PINN adds a third source of information, a small number of points from the CFD solution, to the equations and the boundary conditions.

The questions in this study:

> 1. How much does a small number of CFD points improve the solution?
> 2. How many points are needed?

---

## 2. Notation

| Notation | Meaning |
|---|---|
| **CFD** | OpenFOAM solution at Re = 100 on the 80 × 80 mesh. Used as the reference |
| **N_D** | Number of CFD points used for training |
| **PINN-free** | The data-free PINN (Adam 10,000 epochs → L-BFGS) from the previous study, N_D = 0 |
| **PINN-data(N_D)** | The same PINN, trained with N_D CFD points added to the loss |
| **L2 error** | Relative L2 error, ‖prediction − CFD‖ / ‖CFD‖, top corners excluded unless stated otherwise |
| **v-peak error** | (\|v_peak, PINN\| − \|v_peak, CFD\|) / \|v_peak, CFD\| along the horizontal centreline; negative = peak too small |

All models share the network, initial weights, collocation and boundary points, and training procedure of PINN-free. They differ only in the data term.

---

## 3. Method

### 3.1 What stays the same

The network, the training points, the PDE residuals and the training procedure are those of PINN-free (see [Section 4 of the data-free report](../PINN-data-free/README.md#4-method)):

- network: 2 → 5 × 50 (tanh) → 3, outputs u, v, p;
- 2,000 collocation points, 100 boundary points per wall (top corners excluded) and the pressure reference p(0, 0) = 0, all with the same fixed seeds;
- training: Adam for 10,000 epochs (learning rate 10⁻³), then L-BFGS for 10 steps of up to 500 iterations.

### 3.2 CFD data points

The data points are CFD cell centres chosen at random. The 6,400 cell centres are shuffled once,with a fixed seed, and the first N_D of them are used for training, with N_D = 10, 25, 50, 100 and 200. The point sets are therefore nested: the 10 points of N_D = 10 are also part of N_D = 25, and so on. Differences between the runs come from the number of points, not from a different random draw.

The shuffle uses a separate NumPy random generator, so the random state of PyTorch, and with it the collocation and boundary points, is the same as in PINN-free.

### 3.3 Loss function

$$\mathcal{L} = \mathcal{L}_{PDE} + \mathcal{L}_{BC} + \mathcal{L}_{p} + \mathcal{L}_{data},
\qquad
\mathcal{L}_{data} = \text{mean}\left[(u - u_{CFD})^2 + (v - v_{CFD})^2\right]$$

The data term is evaluated at the N_D CFD points. All four terms have weight 1.

Only u and v are fitted, not p. The pressure is defined up to a constant, and the CFD solution fixes this constant differently from the PINN, which uses p(0, 0) = 0. Fitting the CFD pressure directly could therefore conflict with the pressure reference. The pressure is left to the momentum equations, which also makes it a test: if p improves, the improvement comes from the physics, not from the data.

### 3.4 Evaluation

The errors are computed only at cell centres that were **not** used for training. In each training notebook, this leaves 6,400 − N_D points. For the comparison across N_D (Sections 4.2 and 4.3), all models, including PINN-free, are evaluated on the same 6,200 points: those not used by any model. Since the point sets are nested, these are the points after the first 200 of the shuffle.

As in the data-free report, the errors are given with the top corners excluded (points within r = 0.1 of (0, 1) and (1, 1)), and the mean is subtracted from both pressure fields before comparison. The v-peaks are taken along the row of cell centres closest to y = 0.5 (y = 0.49375).

### 3.5 Reproducibility check

Before training, every notebook prints the initial loss terms. For all N_D, L_PDE, L_BC and L_p are identical to those of PINN-free (5.564325 × 10⁻⁴, 8.436881 × 10⁻¹ and 8.352193 × 10⁻⁴), which confirms that the data term is the only difference. PINN-free, re-evaluated in the sweep, also reproduces its published errors (6.1%, 11.2% and 12.4% for u, v and p).

---

## 4. Results

### 4.1 One example: N_D = 10

<img src="PINN_data_Nd10_difference.png" alt="Error maps, PINN-free and PINN-data(10)" width="900">

Top row: PINN-free; bottom row: PINN-data(10), with the 10 CFD training points marked by crosses. The white gaps in the top row are the same 10 points, which are left out of the evaluation. Both rows use the same colour scale. With 10 points, the error spread over the interior of the cavity in PINN-free disappears; only the two top corners remain, where the singularity cannot be corrected by data.

<img src="PINN_data_Nd10_centerline.png" alt="Centreline profiles, PINN-free and PINN-data(10)" width="800">

| | v_max | error | v_min | error |
|---|---|---|---|---|
| CFD | 0.1756 | | −0.2468 | |
| PINN-free | 0.1569 | −10.7% | −0.2203 | −10.7% |
| PINN-data(10) | 0.1737 | −1.1% | −0.2376 | −3.8% |

Along the vertical centreline, PINN-data(10) follows the CFD profile closely, including the lower half, where PINN-free deviated. Along the horizontal centreline, the positive peak of v is now within 1.1% of the CFD value; the negative peak is still 3.8% too small.

### 4.2 Error vs. number of CFD points

<img src="PINN_data_sweep_L2.png" alt="L2 error vs. N_D" width="600">

Relative L2 error, top corners excluded, on the common evaluation set of 6,200 points. Dashed lines: PINN-free.

| N_D | u | v | p |
|---|---|---|---|
| 0 (PINN-free) | 6.11% | 11.19% | 12.39% |
| 10 | 2.25% | 4.41% | 4.62% |
| 25 | 0.42% | 0.75% | 0.98% |
| 50 | 0.44% | 0.88% | 1.08% |
| 100 | 0.39% | 0.66% | 0.90% |
| 200 | 0.43% | 0.67% | 1.17% |

- **10 points** reduce the errors by a factor of about 2.5 for u and v, and about 3 for p.
- **25 points** reduce them by another factor of about 5, to 0.4% (u), 0.8% (v) and 1.0% (p).
- **From 25 to 200 points**, the errors stay at the same level. The small differences between these runs (e.g. 0.75% and 0.88% for v) are within the run-to-run scatter observed in the data-free study (Section 5.4).

### 4.3 v-peaks vs. number of CFD points

<img src="PINN_data_sweep_vpeaks.png" alt="v-peak errors vs. N_D" width="600">

| N_D | v_max error | v_min error |
|---|---|---|
| 0 (PINN-free) | −10.65% | −10.73% |
| 10 | −1.13% | −3.75% |
| 25 | +0.22% | −0.71% |
| 50 | +0.04% | −0.90% |
| 100 | +0.13% | −0.40% |
| 200 | +0.14% | −0.59% |

PINN-free underpredicts both peaks by almost exactly the same amount, 10.7%. With 10 points the positive peak is already within about 1%; from 25 points on, both peaks are within 1%. The underprediction of the peaks, the main limitation of PINN-free, is removed with 25 CFD points.

---

## 5. Discussion and limitations

### 5.1 Why does the error stop decreasing at about 25 points?

From 25 to 200 points, the errors stay at about 0.4% (u), 0.7–0.9% (v) and 1% (p). Adding data no longer helps, so the remaining error must come from elsewhere. Possible sources, not tested here:

- **The reference itself.** The CFD solution is a discretised solution on an 80 × 80 mesh and has its own discretisation error. The PINN satisfies the continuous equations and, at the data points, the CFD values. At some level, the two cannot agree exactly, and the "error" measured against CFD is partly the error of the CFD solution. A finer CFD mesh would test this.
- **The network and the training.** The size of the network, the number of collocation points and the training budget are the same in every run. More data gives the network more information, but not more capacity to represent the flow or more points where the equations are enforced. Once the data has corrected the large error of PINN-free, these fixed limits may set the remaining error.

### 5.2 Pressure without pressure data

No pressure values are used in training, yet the pressure error falls from 12.4% to about 1%, as much as the velocity errors. Here it follows from the momentum equations once the velocity field is right. This is the clearest sign in this study that the physics term contributes something the data alone does not.

### 5.3 The top corners

The data cannot correct the corners: there is no smooth solution there to fit. With the corners included, the errors are higher and do not decrease steadily with N_D:

| | u | v | p |
|---|---|---|---|
| PINN-free | 8.0% | 13.4% | 28.9% |
| PINN-data(N_D), N_D = 10–200 | 1.3–3.8% | 2.1–6.4% | 12.5–19.4% |

Within the data-assisted runs, the full-domain errors depend mainly on how each model behaves at the two corner singularities, which varies from run to run. The corners-excluded errors are therefore used as the main result.

### 5.4 One random draw per N_D

Each N_D was run once, with one set of random CFD points. In the data-free study, changing only the random training points changed the errors by about 20% at the same loss. The differences between the runs on the plateau (for example 0.66% and 0.88% for v) are within this scatter and should not be read as a trend. The nested point sets remove one source of variation, the different draws, but the result of each run still depends on where its points happen to lie. A more robust study would repeat each N_D with several random seeds.

### 5.5 Other limitations

- The data points are placed uniformly at random. Placing them where the error of PINN-free is largest, for example near the v-peaks, might need even fewer points; this was not tested.
- The weight of the data term is 1, as for the other terms, and was not tuned.
- A pure interpolation of the CFD points, without a model, was not tested as a baseline.
- As in the data-free study: one Reynolds number, one network architecture, one set of collocation points.

---

## 6. Reproducibility

### How to run

1. Run `pinn_data_assisted_Nd10.ipynb`, `…Nd25`, `…Nd50`, `…Nd100` and `…Nd200`. Each trains one model and saves `pinn_re100_data_Nd<N_D>.pt` and its figures. The five notebooks are identical except for the value of `N_D` in the data cell. For the comparison with PINN-free, they read the trained data-free model from `../PINN-data-free/pinn_re100_adam10k_lbfgs.pt`.
2. Run `pinn_data_assisted_sweep.ipynb`. It loads the six trained models, evaluates them on the common evaluation set and produces the sweep figures and `PINN_data_sweep_results.csv`. It does not train and runs in a few seconds.

All notebooks read the CFD data from [`../CFD/cavity_data.csv`](../CFD/).

### Check values

Before training, each notebook prints its initial loss terms. L_PDE, L_BC and L_p must be identical to those of PINN-free (5.564325 × 10⁻⁴, 8.436881 × 10⁻¹, 8.352193 × 10⁻⁴); only L_data differs.

### Run times

| Stage | Typical time per run |
|---|---|
| Adam, 10,000 epochs | about 16–19 min |
| L-BFGS, 10 steps | about 11 min |

Run times measured on an Intel Core i5-1235U (12 threads), 16 GB RAM, Ubuntu 24.04, CPU only, Python 3.12, PyTorch 2.15. They vary with the load of the computer: the N_D = 25 run, for example, took about twice as long as the others.

---

## 7. Next step

Possible directions:

- **Several random seeds per N_D,** to measure the scatter and confirm the plateau.
- **A finer CFD mesh,** to test whether the plateau comes from the discretisation error of the reference (Section 5.1).
- **Re as an input:** a PINN trained with data at several Reynolds numbers, tested at an unseen  one. This would allow a direct comparison with the [MLP](../NN/README.md) on the same test  cases.

---

## Files

| File | Contents |
|---|---|
| `pinn_data_assisted_Nd<N_D>.ipynb` | Training and evaluation for one N_D (10, 25, 50, 100, 200) |
| `pinn_data_assisted_sweep.ipynb` | Comparison of all models on the common evaluation set |
| `pinn_re100_data_Nd<N_D>.pt` | Trained weights, one file per N_D |
| `PINN_data_Nd<N_D>_loss.png` | Training loss, one per N_D |
| `PINN_data_Nd<N_D>_difference.png` | Error maps, PINN-free and PINN-data(N_D) |
| `PINN_data_Nd<N_D>_centerline.png` | Centreline profiles, PINN-free and PINN-data(N_D) |
| `PINN_data_sweep_L2.png` | L2 error vs. N_D |
| `PINN_data_sweep_vpeaks.png` | v-peak errors vs. N_D |
| `PINN_data_sweep_results.csv` | Errors of all models on the common evaluation set |

The CFD data (`cavity_data.csv`) are in [`CFD/`](../CFD/). The PINN-free model is in
[`PINN-data-free/`](../PINN-data-free/).