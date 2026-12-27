# EEG and clinical predictors of antidepressant response

A Python reconstruction of Jaworska, de la Salle, Ibrahim, Blier and Knott (2019), [Leveraging Machine Learning Approaches for Predicting Antidepressant Treatment Response Using Electroencephalography (EEG) and Clinical Data](https://doi.org/10.3389/fpsyt.2018.00768), *Frontiers in Psychiatry* 9, 768.

**Synthetic demonstration only.** The repository contains no patient records. It starts at the analytical base tables. No BrainVision, eLORETA inverse solution or UCLA cordance software is required. It cannot recover the original EEG traces, patient predictions or clinical performance. Do not use it for treatment decisions.

## Interactive dashboard

After installing requirements in a Python 3.12 virtual environment, run these commands from the folder containing dashboard.py in Windows PowerShell.

```powershell
.\.venv\Scripts\python.exe test_dashboard.py
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

On macOS or Linux use .venv/bin/python instead. On Windows you can also double-click Start_Dashboard.bat after installation. Open the local URL shown in the terminal. Stop with Ctrl+C. The first screen displays published results for D and RF. Click **Run** to evaluate the selected classifier with synthetic data only. Changes to the training controls hide stale outputs until Run is clicked again. The threshold slider changes synthetic decisions without retraining. The ZIP download includes CSVs, applied settings, warnings and standalone interactive HTML figures. Use the camera on an interactive chart for a PNG. Use Back to paper to leave the simulation. The fixed panel is separate from adaptive E.

Use the command-line workflow below for all combinations, resumable checkpoints and paper-style tables. The dashboard runs one configuration in memory. Keep .streamlit/config.toml with the project for the local theme and loopback binding.

## Run locally

Extract the ZIP first. In VS Code open the folder containing this README and config.yaml. Use Python 3.12 (64-bit). The environment tested here was Python 3.12.16 with scikit-learn 1.8.0. The requirements file supersedes the candidate pins in BLUEPRINT.md. No GPU or external dataset is required.

### Windows PowerShell

These commands invoke the virtual environment directly so PowerShell script activation is unnecessary.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_pipeline.py
.\.venv\Scripts\python.exe -m src.train --out runs/full
.\.venv\Scripts\python.exe -m src.evaluate --out runs/full
```

If the Python launcher is missing, install Python 3.12 with the Windows launcher, reopen VS Code and verify with `py -3.12 --version`. Select the .venv interpreter in VS Code. After an interrupted run, repeat the training command with `--resume` appended. Use a fresh output directory if changing settings.

### Linux or macOS

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python test_pipeline.py
.venv/bin/python -m src.train --out runs/full
.venv/bin/python -m src.evaluate --out runs/full
```

### Quick checks and optional experiments

The test script uses a temporary directory, all 51 rows, ten folds, six classifiers and smaller ensembles. It checks dimensions, a missing-data case, the response boundary, fold isolation, confusion counts, predictions, checkpoint reload and figure creation. A successful test ends with OK. To retain a quick run, use the same commands with `--out runs/quick` and add `--smoke` only to training.

To evaluate the reported RF tree-count grid, add `--sweep` to training and use a new output folder for both steps. Extra forest sizes appear in means.csv. To use a different YAML file pass `--config other.yaml` to training. Evaluation reads the saved configuration. For a null simulation set data.signal to 0 before training into a new folder. Avoid selecting random seeds to match published metrics.

To regenerate the packaged figures and tables without retraining, run the evaluation command with `--out example_results`. The example omits fitted binary checkpoints for portability. A new training run creates its own checkpoints. Only load trusted, locally generated joblib files.

## How the reconstruction works

1. **Data** — src/dataset.py constructs 27 responders and 24 non-responders. The 1,157 predictors comprise 840 log source features, 280 log scalp features, 35 demographic and MADRS variables and two frontal cordance means. A shared synthetic latent factor affects selected Table 6 EEG variables and symptom trajectories. The fixed panel therefore has an intentional advantage in the generator. Its score is not independent evidence for the biomarkers. Week 12 scores define labels only.
2. **Selection** — src/model.py scales and fits extremely randomized trees inside each training fold. A and B each run five band-specific models. C uses clinical and demographic data. D combines the selected columns plus cordance. E reselects named D columns before kernel PCA. E_fixed independently uses the twelve reported Table 6 columns. Learned counts vary by fold.
3. **Training** — src/train.py applies RBF kernel PCA and fits RF, AdaBoost, sigmoid-calibrated SVM, CART, MLP and Gaussian NB. The SVM calibration uses only the outer training fold. Each fold saves the scaler, masks, KPCA transforms and estimators. The same folds are used across models. The main run comprises 780 primary classifier fits and 60 fixed-panel fits.
4. **Evaluation** — src/evaluate.py computes responder F1 and AUC per fold, then averages equally. RF uses strict majority voting with ties classified negative. The separate probability rows use mean leaf probabilities. Pooled scores differ from fold means. Undefined ratios are blank and means.csv reports valid fold counts. Figures show fold curves and the interpolated mean with one pointwise standard deviation. The legend and title use fold AUCs. The integral of the mean curve is recorded separately.

## Inspect results

| File in the output folder | Content |
|---|---|
| table1.csv | Synthetic cohort summaries including sample SD |
| table2.csv and table3.csv | Band-specific F1 and RF AUC for A and B |
| table4.csv and table5.csv | Clinical C and combined D |
| table6.csv and ranking_all.csv | Highest-ranked selected features and all E candidates, counting absence as zero importance across folds |
| table7.csv and tableE_fixed.csv | Adaptive E and fixed-panel comparison |
| figure1.png, figure2.png, fixed_panel.png | Random forest ROC curves |
| predictions.csv | One held-out prediction per participant, model and input configuration |
| fold_metrics.csv, means.csv, pooled.csv | Confusion counts, F1, macro-F1, sensitivity, specificity, PPV, NPV, accuracy and AUC |
| dimensions.csv, features.csv | Per-fold widths, fallback flags, selected columns and importance |
| manifest.json, warnings_*.txt | Seed, settings, environment, test IDs, fingerprints and training warnings |

The reference_results folder holds published quantities for side-by-side review. No score is copied into fitted outputs. The supplemental settings were unavailable. Consult BLUEPRINT.md for assumptions, local equation labels and unresolved discrepancies. Smaller smoke runs may hit the MLP iteration cap. Review the warning files before interpreting any fit.

## Verified default run

All four tests passed. The 4,284 held-out predictions include the fixed panel. No feature selection fallback was triggered. RF mean fold F1 / AUC was 0.740 / 0.689 for D, 0.720 / 0.700 for adaptive E and 0.614 / 0.683 for fixed E. These values describe one synthetic cohort only.

Of 140 MLP fits, 118 reached epoch 1,000 and 117 emitted a convergence warning. Treat the MLP comparison as iteration-limited. The recorded per-fold counts and losses are in verification/mlp_iterations.csv. To investigate, increase models.MLP.max_iter in a copy of config.yaml and use a different output directory. The original results remain in example_results.

Run `python verification/check_run.py example_results` for prediction checks. Run it without arguments after local full training to also audit the local MLP checkpoints. The default full run and smoke test were executed on Linux. Windows commands are provided for local use.
