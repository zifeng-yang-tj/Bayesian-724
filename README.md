# Bayesian Mixture Regression for Diabetes Progression

## Models

- OLS baseline: one global linear regression.
- Model A: Gaussian mixture regression with independent priors on subgroup-specific coefficients.
- Model B: hierarchical Gaussian mixture regression with partial pooling across subgroup-specific coefficients.
- Student-t extension: Model B hierarchical prior with Student-t errors and a Metropolis-Hastings update for the degrees-of-freedom parameter.

## Code Structure

- `src/data.py`: loads the diabetes dataset and creates data summaries.
- `src/preprocess.py`: prepares the design matrix, response vector, intercept, and processed outputs.
- `src/models/mixture_regression.py`: Model A Gibbs sampler.
- `src/models/hierarchical_mixture.py`: Model B Gibbs sampler.
- `src/models/student_t_mixture.py`: hierarchical Student-t sampler with MH update for `nu`.
- `src/evaluation.py`: posterior membership probabilities, hard assignments, posterior predictive means, RMSE, MAE, and subgroup summaries.
- `src/diagnostics.py`: autocorrelation and effective sample size helpers.
- `src/plots.py`: EDA, trace, membership, coefficient, and diagnostics figures.
- `src/project_pipeline.py`: shared workflow for saving summaries, chains, tables, and figures.
- `src/comparison.py`: combines model summaries into the comparison table.
- `scripts/preprocess_data.py`: preprocessing and EDA outputs.
- `scripts/run_ols_baseline.py`: OLS baseline.
- `scripts/run_model_a.py`: Model A.
- `scripts/run_model_b.py`: Model B.
- `scripts/run_student_t_extension.py`: hierarchical Student-t extension.
- `scripts/run_model_b_prior_sensitivity.py`: Model B prior sensitivity analysis.
- `scripts/run_all.py`: preprocessing plus Model A, Model B, and optional Student-t fits for multiple `K`.

## Environment

Required packages:

- `numpy`
- `pandas`
- `scipy`
- `matplotlib`
- `seaborn`
- `scikit-learn`

## Final Run Configuration

Final reported MCMC fits used:

```bash
n_iter=5000
burn_in=2000
thin=1
seed=123
K=2,3
```

The main full-model run was:

```bash
python scripts/run_all.py --k_list 2 3 --n_iter 5000 --burn_in 2000 --include_student_t
```

Additional baseline and sensitivity runs were:

```bash
python scripts/run_ols_baseline.py
python scripts/run_model_b_prior_sensitivity.py
```

This produces:

- preprocessing summaries and EDA figures
- OLS baseline summary
- Model A results for `K=2,3`
- Model B results for `K=2,3`
- hierarchical Student-t results for `K=2,3`
- Model B prior sensitivity results for `K=2`
- model comparison tables
- posterior diagnostics and coefficient figures
