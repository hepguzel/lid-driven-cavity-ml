# lid-driven-cavity-ml

Machine-learning surrogate models for 2D lid-driven cavity flow. The CFD data are generated with OpenFOAM. Every model is trained on the same data and tested on the same unseen cases, so the results can be compared directly.

Machine-learning models for 2D lid-driven cavity flow. The CFD data are generated with OpenFOAM.
The repository addresses two different questions:

1. **Data-driven surrogates (Random Forest, neural network):** can a model trained on CFD solutions at a few Reynolds numbers predict the flow at a Reynolds number it has never seen?
2. **Physics-informed neural networks (PINNs):** can a neural network solve the flow from the governing equations, with little or no CFD data?

The two groups answer different questions, so their results should not be compared directly.

## Data-driven surrogates

### The test

The models are trained on CFD solutions at Re = 100, 400, 1000 and 2000, and asked to predict the flow at **Re = 700**, which they never see during training. The neural network is also tested at **Re = 1500**. Both models are trained on the same data and tested on the same unseen cases, so their results can be compared directly.

Each model is compared against simple baselines that need no model at all:

- **copying** the nearest training solution, CFD(400) or CFD(1000),
- **averaging** the two neighbouring training solutions, which is the same as linear interpolation in Re.

### Results

- The **Random Forest** does not beat the copy baseline: at Re = 700 it returns the Re = 400 solution almost unchanged. See the [RF report](RF/README.md).
- The **neural network** interpolates: at the unseen Re = 700 its prediction matches the CFD solution with an RMSE of about 0.005, i.e. 0.5% of the lid velocity, and at Re = 1500 with about 0.006. Its largest errors are in the top corners of the cavity. Compared with the averaging baseline (the average of CFD(400) and CFD(1000)), its RMSE is about half at Re = 700, but no better at Re = 1500. See the [NN report](NN/README.md).

## Physics-informed neural networks

A PINN is trained by minimising the residuals of the Navier–Stokes equations and the boundary conditions, instead of (or in addition to) the error against data. Here, the CFD solution is used only to validate the result.

- The **data-free PINN** solves the flow at Re = 100 without any CFD data. Its prediction matches the CFD solution with relative L2 errors of about 8% for u and 13% for v (RMSE ≈ 0.017 and 0.020). Training with Adam followed by L-BFGS reduces the errors by about 20% compared with Adam alone, in less than half the training time. Both models underpredict the peaks of v along the horizontal centreline by about 10%.
  See the [data-free PINN report](PINN-data-free/README.md).
- The **data-assisted PINN** adds a small number of CFD points to the loss. With 25 points (0.4% of the CFD cells), the errors away from the top corners fall to about 0.4% (u), 0.8% (v) and 1% (p), and the underpredicted peaks of v are corrected. More points bring no further improvement. See the [data-assisted PINN report](PINN-data-assisted/README.md).


## Repository structure

| Folder | Contents |
|---|---|
| [`CFD/`](CFD/) | OpenFOAM cases (Re sweep and mesh independence study), the extracted dataset and its [description](CFD/README.md) |
| [`RF/`](RF/) | Random Forest model, report and figures |
| [`NN/`](NN/) | Neural network (MLP) model, report and figures |
| [`PINN-data-free/`](PINN-data-free/) | Data-free PINN at Re = 100: notebooks,trained models, report and figures |
| [`PINN-data-assisted/`](PINN-data-assisted/) | Data-assisted PINN at Re = 100: notebooks, trained models, report and figures |

Each model folder contains its own code, report (`README.md`) and figures.

## License

[MIT](LICENSE)
