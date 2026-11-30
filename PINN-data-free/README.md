# A data-free physics-informed neural network for lid-driven cavity flow at Re = 100

## Summary

A physics-informed neural network (PINN) was trained on the steady Navier–Stokes equations and the boundary conditions alone, without any CFD data, and compared with the OpenFOAM solution at Re = 100. The best model, trained with Adam followed by L-BFGS, reproduces the flow with relative L2 errors of 8.0% for u and 13.4% for v (RMSE ≈ 0.017 and 0.020). Compared with Adam alone, it reduces the errors by about 20% in less than half the training time. Both models capture the primary vortex, but underpredict the peaks of v along the horizontal centreline by about 10%.

Two further observations: L-BFGS lowered the final training loss by a factor of about five, but the L2 errors by only about 20%; and repeating the training with a different random set of training points, with all else unchanged, changed the errors by about 20% at almost the same final loss.

Lesson: in a PINN, the training loss measures how well the equations are satisfied at the training points, not how close the solution is to the true flow. Accuracy has to be checked against an independent reference.

---

## 1. The question

Unlike the [Random Forest](../RF/README.md) and the [neural network](../NN/README.md), which learn from CFD solutions, a PINN can learn from the governing equations: the network is penalised for violating continuity, momentum and the boundary conditions. In the data-free form used here, it never sees the CFD solution; OpenFOAM is used only to check the result.

The questions in this study:

> 1. Can a PINN, trained without any CFD data, reproduce the lid-driven cavity flow at Re = 100?
> 2. How much does the choice of optimiser matter?

The study answers a different question from the RF and NN reports, so its errors should not be compared with theirs. Its main purpose is to build, verify and understand a PINN from scratch on a well-known problem.

---

## 2. Notation

| Notation | Meaning |
|---|---|
| **CFD** | OpenFOAM solution at Re = 100 on the 80 × 80 mesh. Used as the reference |
| **Ghia** | Benchmark data of Ghia et al. (1982) at Re = 100 |
| **PINN-Adam** | PINN trained with Adam for 40,000 epochs, with a step learning-rate schedule |
| **PINN-Adam+L-BFGS** | PINN trained with Adam for 10,000 epochs, then with L-BFGS |
| **L2 error** | Relative L2 error, ‖prediction − CFD‖ / ‖CFD‖, over the 6,400 cell centres |
| **RMSE** | Root-mean-square error, in units of the lid velocity |

Both PINNs start from the same initial weights and use the same training points; their first 10,000 Adam epochs are identical. The difference between them comes only from the optimiser.

---

## 3. Problem

### Geometry and boundary conditions

The same lid-driven cavity as in the [CFD study](../CFD/README.md): a unit square whose top lid moves to the right while the other three walls are stationary.

| Boundary | Condition |
|---|---|
| Lid, y = 1 | u = 1, v = 0 |
| Left (x = 0), right (x = 1) and bottom (y = 0) walls | u = v = 0 (no-slip) |

At the two top corners the moving lid meets a stationary wall, so the velocity is discontinuous there. These two points were left out of the training points (Section 4.2).

### Governing equations

The flow is steady, incompressible and two-dimensional. Lengths are scaled with the cavity size L, velocities with the lid velocity U, and pressure with ρU². With L = 1 m and U = 1 m/s, the scaled variables are equal to the OpenFOAM values (OpenFOAM's `icoFoam` solves for the kinematic pressure p/ρ). The equations, written as residuals that the PINN drives to zero, are:

$$f_c = u_x + v_y = 0$$

$$f_u = u\,u_x + v\,u_y + p_x - \frac{1}{Re}\left(u_{xx} + u_{yy}\right) = 0$$

$$f_v = u\,v_x + v\,v_y + p_y - \frac{1}{Re}\left(v_{xx} + v_{yy}\right) = 0$$

with Re = UL/ν = 100. Subscripts denote partial derivatives.

### Assumptions

- **Gravity is neglected.** In an incompressible flow without a free surface, gravity only adds a hydrostatic pressure and does not affect the velocity field.
- **Pressure is fixed at one point.** Only pressure gradients appear in the equations, so the pressure is determined up to a constant. The PINN fixes it with p(0, 0) = 0.

---

## 4. Method

### 4.1 Network

A fully connected network maps a point (x, y) to the flow variables (u, v, p):

- **Architecture:** 2 inputs → 5 hidden layers of 50 neurons → 3 outputs (10,503 parameters).
- **Activation:** tanh. The residuals contain second derivatives, so the activation must be smooth; with ReLU, the second derivatives would be zero almost everywhere.
- **Derivatives:** computed exactly by automatic differentiation (`torch.autograd`), with no discretisation.
- **Initial weights:** fixed random seed (42).

### 4.2 Training points

| Points | Number | Used for |
|---|---|---|
| Collocation points, uniformly random inside the cavity | 2,000 | PDE residuals f_c, f_u, f_v |
| Boundary points, uniformly random along each wall | 100 per wall | Boundary conditions |
| Pressure reference point (0, 0) | 1 | p(0, 0) = 0 |

The points are generated once with a fixed random seed (0) and kept fixed during training. The boundary coordinates are sampled from the open interval (0, 1), so the two top corners, where the lid velocity is discontinuous, are excluded.

### 4.3 Loss function

$$\mathcal{L} = \mathcal{L}_{PDE} + \mathcal{L}_{BC} + \mathcal{L}_{p}$$

- **L_PDE:** mean squared residuals f_c, f_u, f_v at the collocation points.
- **L_BC:** mean squared error of u and v on each wall, summed over the four walls.
- **L_p:** squared value of p at the reference point.

All three terms have weight 1. The equations are dimensionless, so the terms are of comparable magnitude.

The untrained network returns small, nearly constant values everywhere. A constant field satisfies the Navier–Stokes equations (fluid at rest), so the initial loss is dominated by the boundary term: L_BC ≈ 0.84, L_PDE ≈ 6 × 10⁻⁴. The moving lid is the only thing that drives the flow; training has to propagate this information into the cavity through the equations.

### 4.4 Verification of the residuals

Before training, the residual function was tested with an analytical velocity field, u = sin(πx) cos(πy), v = −cos(πx) sin(πy), p = 0. For this field, f_c = 0 exactly, and f_u and f_v were derived by hand. At the 2,000 collocation points, the autograd residuals agree with the hand-derived ones to 3.6 × 10⁻⁷, the precision of 32-bit floating-point arithmetic. This confirms that the derivatives, signs and coefficients in the residuals are correct.

### 4.5 Training: two experiments

Both experiments start from the same initial weights and use the same training points. In every epoch, the loss is computed over all training points (full batch).

| | PINN-Adam | PINN-Adam+L-BFGS |
|---|---|---|
| Stage 1 | Adam, 40,000 epochs; learning rate 10⁻³, multiplied by 0.3 every 10,000 epochs | Adam, 10,000 epochs; learning rate 10⁻³ |
| Stage 2 | — | L-BFGS, 10 steps of up to 500 iterations each |

**L-BFGS** is a quasi-Newton optimiser: it estimates the curvature of the loss from the recent history of gradients and uses it to choose both the direction and the length of each step (strong Wolfe line search; history size 50). It works best close to a minimum and with a deterministic loss, which is the case here: the training points are fixed and the loss is computed over all of them. Adam is therefore used first, to bring the network close to the solution, and L-BFGS to refine it.

---

## 5. Results

### 5.1 Training loss

<img src="PINN_adam_loss.png" alt="Training loss, PINN-Adam" width="600">

**PINN-Adam.** At the start, almost all of the loss comes from the boundary term: the untrained network returns nearly zero velocity everywhere, which satisfies the equations but not the lid velocity. In the first 1,000 epochs the network learns the lid velocity and starts to produce a flow; this flow does not yet satisfy the equations, so L_PDE *increases* while L_BC falls. Between about 5,000 and 8,000 epochs both terms fall together, probably as the primary vortex takes shape. The jumps at 10,000 and 15,000 epochs occur while the learning rate is still too large for the narrowing minimum; after the second learning-rate reduction they become much smaller. The final loss is 1.4 × 10⁻⁴.

<img src="PINN_adam_lbfgs_loss.png" alt="Training loss, PINN-Adam+L-BFGS" width="800">

**PINN-Adam+L-BFGS.** The Adam stage is identical to the first 10,000 epochs of PINN-Adam. The first L-BFGS step (up to 500 iterations) reduces the loss from 6.5 × 10⁻³ to 9.5 × 10⁻⁴; PINN-Adam needed about 6,500 more epochs to reach the same value. The loss keeps falling to 2.8 × 10⁻⁵; the last step stops early, a sign that L-BFGS is approaching the limit of this set-up.

### 5.2 Predicted fields

<img src="PINN_adam_lbfgs_fields.png" alt="Predicted u, v, p fields, PINN-Adam+L-BFGS" width="900">

The fields predicted by PINN-Adam+L-BFGS show the expected features of the flow at Re = 100: a single clockwise vortex with its centre shifted towards the lid and the right wall, a narrow, fast downward flow along the right wall, a low-pressure region at the vortex centre near (0.6, 0.78), and high pressure in the top-right corner, where the flow meets the wall. The pressure colour scale is limited to [−0.2, 0.2]: near the top corners the pressure becomes very large, and on a full scale the interior would appear as a single colour. The fields of PINN-Adam look the same at this scale (`PINN_adam_fields.png`).

### 5.3 Comparison with CFD

The PINN was evaluated at the 6,400 cell centres of the CFD mesh. Since the pressure is defined only up to a constant, the mean was subtracted from both pressure fields before comparison.

| | | u | v | p |
|---|---|---|---|---|
| **L2 error, full domain** | PINN-Adam | 10.4% | 17.1% | 34.6% |
| | PINN-Adam+L-BFGS | 8.0% | 13.4% | 28.9% |
| **L2 error, top corners excluded** | PINN-Adam | 8.0% | 14.7% | 16.0% |
| | PINN-Adam+L-BFGS | 6.1% | 11.2% | 12.3% |
| **RMSE, full domain** | PINN-Adam | 0.022 | 0.026 | 0.030 |
| | PINN-Adam+L-BFGS | 0.017 | 0.020 | 0.025 |

"Top corners excluded" leaves out the 104 cell centres within a distance of 0.1 from (0, 1) and (1, 1), where the velocity is discontinuous and the pressure singular. There, neither the PINN nor the CFD solution is reliable.

- **L-BFGS** reduces all errors by about 20–25%.
- **Pressure:** half of the full-domain error comes from the two corners.
- **u and v:** the corners account for only a small part of the error. Most of it is spread over the interior.
- **v vs. u:** the relative error in v is about twice that in u (see Section 6.2).

<img src="PINN_adam_lbfgs_difference.png" alt="Error maps, PINN-Adam+L-BFGS" width="900">

In the error maps of PINN-Adam+L-BFGS, the largest errors are at the two top corners. Away from the corners, the error in u is highest around the vortex core, and the error in v along the regions of strongest vertical flow, near the left and right walls.

### 5.4 Centreline profiles

<img src="PINN_comparison_centerline.png" alt="Centreline profiles: CFD, Ghia, both PINNs" width="800">

The CFD solution agrees with the benchmark of Ghia et al. (1982) on both centrelines, which
validates it as the reference.
The CFD solution agrees with the benchmark of Ghia et al. (1982) on both centrelines, which
validates it as the reference. (The u-values of Ghia et al. were taken from a published copy of
their Table I; the v-values were transcribed from a secondary source.)

- **u along the vertical centreline:** both PINNs follow the reference closely. L-BFGS improves the agreement in the lower half, where the flow returns to the left.
- **v along the horizontal centreline:** both PINNs underpredict the peaks. The reference values are 0.175 and −0.245; PINN-Adam reaches about 0.149 and −0.213, PINN-Adam+L-BFGS about 0.157 and −0.220. L-BFGS reduces the shortfall from about 15% to about 10%, but does not remove it. The error has the same shape for both optimisers, which suggests that it comes from the set-up rather than from the training.
  
---

## 6. Discussion and limitations

### 6.1 The training loss is not a measure of accuracy

Two observations show that a lower loss does not mean a proportionally better solution:

- **Optimiser:** L-BFGS lowered the final loss by a factor of about five (1.4 × 10⁻⁴ → 2.8 × 10⁻⁵), but the L2 errors by only about 20–25%.
- **Training points:** PINN-Adam was also trained once with a different random set of training points; everything else (network, initial weights, optimiser, number of epochs) was the same. Both runs ended at almost the same loss (1.3 × 10⁻⁴ and 1.4 × 10⁻⁴), but the L2 error in u was 8.4% in that run and 10.4% in the one reported here. This earlier run is not included in the repository.

The loss only measures how well the equations and boundary conditions are satisfied at the 2,000 training points. It does not show how well the solution is resolved between them, or how far the corner singularities disturb it. The accuracy has to be checked against an independent reference, here the CFD solution.

The second observation also means that the errors in Section 5 belong to one set of training points and would change by roughly ±20% with another. The improvement from L-BFGS, however, was about 20–25% on both sets of points, so the comparison between the two optimisers is more reliable than the absolute values. A more robust study would repeat each experiment with several random seeds and report the mean and spread.

### 6.2 Relative and absolute errors

v is predicted noticeably worse than u: its relative L2 error is about twice as large, and its peaks along the centreline are underpredicted by about 10%, while u shows no such loss. The absolute errors (RMSE) of the two components are, however, similar (0.017 and 0.020): the same absolute error is simply a larger fraction of the smaller v-field. The relative error therefore describes better how well the structure of each field is captured; the RMSE shows the size of the error in units of the lid velocity.

### 6.3 Underpredicted velocity peaks

Both PINNs underpredict the peaks of v in the same way, at the same locations. L-BFGS makes the error smaller, but does not remove it. If the error came from the optimiser, a better optimiser should remove it; since it does not, the error is more likely caused by the set-up itself (the network, the training points or the way the boundary conditions are imposed).

One known reason is that neural networks learn smooth variations more easily than sharp ones, so they tend to flatten peaks ("spectral bias"). Possible ways to reduce the error, not tested here, are: more training points, or more points where the error is large; loss weights that adapt during training; and boundary conditions built into the network so that they are satisfied exactly.

### 6.4 The top corners

At the two top corners, the velocity jumps from 1 to 0 and the pressure is singular. The corners were left out of the training points, and the errors are reported both with and without them. They account for about half of the pressure error, but only a small part of the velocity error.

The singularity could be avoided by using a smooth lid velocity that falls to zero at the
corners, for example u = 16x²(1 − x)². This was not done here, so that the PINN solves the same
problem as the OpenFOAM case. Since the CFD solution is not reliable at the corners either, the
errors there compare two approximate solutions rather than measuring the error of the PINN alone.

### 6.5 Scope

- One Reynolds number (Re = 100), one network architecture and one set of training points.
- A vanilla PINN: soft boundary conditions, fixed loss weights, fixed uniformly random training
  points. The improvements listed in Section 6.3 are left for later work.
- As noted in Section 1, the errors are not comparable with those of the RF and NN reports,
  which address a different question.

---

## 7. Reproducibility

### How to run

1. Run `pinn_data_free_adam.ipynb`. It trains PINN-Adam and saves `pinn_re100_adam40k.pt`.
2. Run `pinn_data_free_adam_lbfgs.ipynb`. It trains PINN-Adam+L-BFGS and, in its last section, loads `pinn_re100_adam40k.pt` to compare the two models.

Both notebooks read the CFD data from [`../CFD/cavity_data.csv`](../CFD/). Each runs from top to bottom in one pass. To skip training, load the saved weights (`.pt` files) after defining the model, and run only the evaluation cells.

### Same starting point

The two notebooks share all cells except the training cells. The initial weights and the training points are generated with fixed random seeds (42 and 0). Before training, both notebooks print two check values, which must be identical:

- first collocation point: x = 0.81974…
- initial loss: 8.450798 × 10⁻¹

The Adam stage of PINN-Adam+L-BFGS also reproduces the first 10,000 epochs of PINN-Adam exactly (loss at epoch 9,000: 6.5279 × 10⁻³). On the same machine and software, all results in this report are reproduced exactly; on other hardware or library versions, small differences are possible.

### Run times

| | Training time |
|---|---|
| PINN-Adam (40,000 Adam epochs) | about 42 min |
| PINN-Adam+L-BFGS (10,000 Adam epochs + L-BFGS) | about 11 + 8 min |

Run times measured on an Intel Core i5-1235U (12 threads), 16 GB RAM, Ubuntu 24.04, CPU only, Python 3.12, PyTorch 2.15.

---

## 8. Next step: data-assisted PINN

The data-free PINN learns the flow from the equations alone and underpredicts the peaks of v. The next study adds a small number of CFD points to the loss, as a data term next to the equations and the boundary conditions. The questions:

- How many CFD points are needed to correct the underpredicted peaks?
- How does the accuracy change compared with the data-free PINN?

---

## Files

| File | Contents |
|---|---|
| `pinn_data_free_adam.ipynb` | PINN-Adam: model, training points, verification, training, evaluation, figures |
| `pinn_data_free_adam_lbfgs.ipynb` | PINN-Adam+L-BFGS: the same, plus the comparison of the two models |
| `pinn_re100_adam40k.pt` | Trained weights, PINN-Adam |
| `pinn_re100_adam10k_lbfgs.pt` | Trained weights, PINN-Adam+L-BFGS |
| `PINN_adam_loss.png`, `PINN_adam_lbfgs_loss.png` | Training loss |
| `PINN_adam_fields.png`, `PINN_adam_lbfgs_fields.png` | Predicted u, v, p fields |
| `PINN_adam_difference.png`, `PINN_adam_lbfgs_difference.png` | Error maps, PINN − CFD |
| `PINN_adam_centerline.png`, `PINN_adam_lbfgs_centerline.png` | Centreline profiles, one model |
| `PINN_comparison_centerline.png` | Centreline profiles, both models |

The CFD data (`cavity_data.csv`) are in [`CFD/`](../CFD/).

---

## References

Ghia, U., Ghia, K. N., & Shin, C. T. (1982). High-Re solutions for incompressible flow using the
Navier-Stokes equations and a multigrid method. *Journal of Computational Physics*, 48(3),
387–411.
