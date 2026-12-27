# Predicting Antidepressant Treatment Response

**Hamza AI Lab** · Mohamed Hamza Ibrahim

## Overview & Abstract

[Leveraging Machine Learning Approaches for Predicting Antidepressant Treatment Response Using Electroencephalography (EEG) and Clinical Data](https://doi.org/10.3389/fpsyt.2018.00768), published in *Frontiers in Psychiatry*, 9, 768 (2019), reports research at the Institute of Mental Health Research, University of Ottawa, Ottawa, Canada.

**Abstract**

Can EEG and clinical measurements taken before treatment and one week later help predict antidepressant response at week 12? Jaworska and colleagues studied 51 adults with major depressive disorder. They classified 27 as responders based on a reduction of at least 50% in their Montgomery–Åsberg Depression Rating Scale score. The researchers used extremely randomized trees to select features, mapped them with kernel principal component analysis and compared six classifiers. Random Forest achieved its highest F1 score when the model combined scalp EEG power, source-localized activity, clinical variables and prefrontal theta cordance.

**Data privacy and scope.** This reconstruction contains no patient records. The dashboard opens with published results. Clicking **Run** trains on synthetic data. The simulation illustrates the method and cannot establish clinical validity. See [BLUEPRINT.md](BLUEPRINT.md) for assumptions about unavailable settings.

## Experimental Results & Key Figures

Tables 2–5 and 7 of the [article](https://doi.org/10.3389/fpsyt.2018.00768) report the following Random Forest results. For A and B, the table shows the alpha2 band. [All five bands and six classifiers](reference_results/published_metrics.csv) are available separately.

| Experiment | Predictors | Published F1 | Published AUC ± SD |
|---|---|---:|---:|
| A | Source-localized EEG, alpha2 | 0.803 | 0.74 ± 0.20 |
| B | Scalp EEG, alpha2 | 0.783 | 0.80 ± 0.23 |
| C | Clinical and demographic variables | 0.737 | 0.74 ± 0.23 |
| D | Combined features and cordance | **0.901** | **0.90 ± 0.14** |
| E | Twelve selected features | 0.827 | 0.83 ± 0.23 |

<table>
<thead><tr><th>Published figure</th><th>Interpretation</th></tr></thead>
<tbody>
<tr>
<td width="55%" align="center"><strong>Figure 1</strong><br><a href="docs/published-figure-1.jpg"><img src="docs/published-figure-1.jpg" alt="Random Forest ROC curves for combined features" width="450"></a></td>
<td><strong>Experiment D</strong><br>The combined model used 171 features. Its mean AUC across ten folds was 0.90. The individual curves show how discrimination varied across folds.</td>
</tr>
<tr>
<td width="55%" align="center"><strong>Figure 2</strong><br><a href="docs/published-figure-2.jpg"><img src="docs/published-figure-2.jpg" alt="Random Forest ROC curves for the twelve selected predictors" width="450"></a></td>
<td><strong>Experiment E</strong><br>Reducing the model to twelve predictors lowered the mean AUC to 0.83. Baseline theta power at Fp2 ranked first in <a href="reference_results/published_panel.csv">Table 6</a>.</td>
</tr>
</tbody>
</table>

Original figures reproduced unchanged from pp. 9–10 of [Jaworska et al. (2019)](https://doi.org/10.3389/fpsyt.2018.00768), © the authors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Click a figure for full resolution.

## Running the Dashboard

Use Python 3.12. Download and extract the repository or clone it with Git. Run these commands from the folder containing `dashboard.py`.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

**Linux or macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run dashboard.py
```

![HAMZA AI dashboard showing published results for Experiment D](docs/paper.png)

Choose an experiment, frequency band where applicable and classifier. Click **Run** to fit ten folds and inspect the [synthetic results view](docs/live.png). Adjust the threshold to explore classification errors. Download predictions, settings and interactive figures. Keep the terminal open while using the dashboard. Press **Ctrl+C** to stop it.

See [DASHBOARD.md](DASHBOARD.md) and the [Windows and VS Code guide](docs/EEG_Windows_VSCode_Guide.docx). For GitHub downloads, open the extracted repository folder in place of the archive name in the guide.

## Experiments & Reproducibility

With the virtual environment active, run the commands below. On Windows you can replace `python` with `.\.venv\Scripts\python.exe` without activating the environment.

```bash
python test_pipeline.py
python test_dashboard.py
python -m src.train --out runs/full
python -m src.evaluate --out runs/full
python verification/check_run.py runs/full
```

The [synthetic example](example_results/means.csv) produced Random Forest F1 scores of 0.740 for D and 0.720 for adaptive E. Feature selection runs inside each training fold. The fixed Table 6 panel is evaluated separately. The generator intentionally gives some panel features a shared signal. The example logged 117 MLP convergence warnings in 140 fits. See the [iteration audit](verification/mlp_iterations.csv) before interpreting MLP scores.

## How to Cite

Jaworska, N., de la Salle, S., Ibrahim, M.-H., Blier, P., & Knott, V. (2019). Leveraging machine learning approaches for predicting antidepressant treatment response using electroencephalography (EEG) and clinical data. *Frontiers in Psychiatry, 9*, 768. https://doi.org/10.3389/fpsyt.2018.00768

```bibtex
@article{jaworska2019antidepressant,
  author  = {Jaworska, Natalia and de la Salle, Sara and Ibrahim, Mohamed-Hamza and Blier, Pierre and Knott, Verner},
  title   = {Leveraging Machine Learning Approaches for Predicting Antidepressant Treatment Response Using Electroencephalography ({EEG}) and Clinical Data},
  journal = {Frontiers in Psychiatry},
  year    = {2019},
  volume  = {9},
  pages   = {768},
  doi     = {10.3389/fpsyt.2018.00768},
  url     = {https://doi.org/10.3389/fpsyt.2018.00768}
}
```
