# Predicting week 12 antidepressant response from EEG and clinical data

**Methodology and implementation assumptions**

Source throughout — Jaworska N, de la Salle S, Ibrahim M-H, Blier P, Knott V. [Leveraging Machine Learning Approaches for Predicting Antidepressant Treatment Response Using Electroencephalography (EEG) and Clinical Data](https://doi.org/10.3389/fpsyt.2018.00768). *Frontiers in Psychiatry* 9, 768 (2019). Page numbers refer to the supplied 16-page PDF. The paper links to [separate supplementary material](https://www.frontiersin.org/journals/psychiatry/articles/10.3389/fpsyt.2018.00768/full#supplementary-material) on p. 13. There is no appended technical appendix in the PDF. Supplementary Tables 1–6 and Figures 1–4 could not be verified. Tables 5–6 of the supplement are especially important for parameter values and matrix sizes (p. 6).

**Scope.** Reconstruct the ML workflow starting from synthetic analytical base tables (ABTs). Keep published reference values in a separate, read-only comparison table. Every fitted output will carry a synthetic-data label. No patient records, raw clinical EEG, or clinical validation are required or implied. The equations in the article are unnumbered. Labels below are local documentation anchors. “Proposed” identifies engineering choices and “derived” identifies arithmetic or mathematical expansions.

## 1. Computing environment

| Component | Reported, pp. 4–6 | Proposed reconstruction |
|---|---|---|
| ML | Python, scikit-learn, versions unspecified | Python 3.11, scikit-learn 1.5.2 |
| Numerical and reporting stack | Unspecified | NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.3, Matplotlib 3.9.2 |
| Configuration and persistence | Unspecified | PyYAML 6.0.2, joblib 1.4.2, standard logging and unittest |
| Hardware | Windows 10, Intel Core i7-2600 at 3.20 GHz, 16 GB RAM | CPU, single worker by default, Windows-compatible, no GPU |
| Upstream acquisition | Brain Vision Quickamp, BrainVision Recorder and Analyzer, eLORETA v. 2081104 as printed, UCLA cordance algorithm | Document provenance. Generate equivalent feature schemas without requiring those tools. |

These were proposed versions. See requirements.txt for the versions tested with Python 3.12.

## 2. Cohort, transformations and input contracts

### 2.1 Participants and target (pp. 3–4, Table 1)

Adults aged 18–60 with MDD, enrollment MADRS ≥22. The trial randomized escitalopram plus bupropion, escitalopram plus placebo, or bupropion plus placebo. Pool arms as in the ML analysis. Two missing week 1 records were excluded. The reported final cohort contains 51 participants, 27 responders and 24 non-responders. Use one row per participant and join all modalities by unique synthetic ID. Keep both visits in that row.

**D1 · Derived score definitions.** For item $j=1,\ldots,10$ and visit $t$, let $m_{ijt}$ be `madrs_item`, $M_{it}=\sum_j m_{ijt}$ be `madrs_total`, and $\Delta m_{ij}=m_{ij1}-m_{ij0}$ be `item_change`. Define $\Delta M_i=M_{i1}-M_{i0}$ as `total_change`. Table 1 uses signed percentage change $100(M_{it}-M_{i0})/M_{i0}$. The positive reduction and binary outcome are

$$
r_i=100\frac{M_{i0}-M_{i12}}{M_{i0}},\qquad y_i=\mathbf 1[r_i\ge 50].
$$

Use `reduction_pct` and `y`. Compare $2M_{i12}\le M_{i0}$ directly to avoid rounding. The Methods say <49% for non-response, leaving a gap. Use the complement of the abstract’s ≥50% rule. Exclude IDs, week 12 values, reduction, class and treatment assignment from predictors. Store outcomes separately.

### 2.2 EEG provenance (p. 4)

1. Three minutes eyes closed, 32 sites, 10–20 placement, average scalp reference, AFz ground, additional vertical and horizontal EOG, 500 Hz, 0.1–80 Hz amplifier, impedance ≤5 kΩ. Derived nominal shape per visit is 32 × 90,000 before EOG.
2. Re-reference to averaged TP9/TP10, filter 0.1–30 Hz, segment into 2 s (1,000 samples), apply Gratton–Coles ocular correction, reject epochs exceeding ±75 µV. Retain ≥100 s (≥50 non-overlapping epochs).
3. FFT with reported Hanning window and 5% cosine taper. Extract absolute power in µV² at 28 sites. Band order for storage is delta 1–4, theta 4–8, alpha1 8–10.5, alpha2 10.5–13, beta 13–30 Hz. Apply natural log once, $X=\ln P$ for positive `power`. Reject nonpositive input. Exact filter design, FFT normalization, endpoint bins and taper implementation are unavailable.
4. eLORETA uses the MNI-152 template and 6,239 gray matter voxels (size printed as 5 mm³). The paper describes a weighted linear projection followed by squaring, schematically $J_v=\|\sum_e W_{ve}V_e\|^2$ for voxel `v`, electrode potentials `V` and unspecified inverse weights `W`. Extract one centroid per Brodmann area, 42 per hemisphere. Use the final ln-normalized ABT representation. The paper gives no reproducible inverse operator.
5. Theta cordance uses 19 electrodes, 30 bipolar pairs and spatially normalized absolute and relative theta power. Use the Fp1/Fp2 average at each visit, $c_t=(c_{Fp1,t}+c_{Fp2,t})/2$. No change feature (p. 12). Pair list and normalization details are unavailable. Generate cordance separately from spectral power.

### 2.3 Derived shapes before selection

| Input | Axes or fields | Flattened shape |
|---|---|---|
| `source` | participant × visit × band × hemisphere × BA index, 51 × 2 × 5 × 2 × 42 | 51 × 840, each band 51 × 168 |
| `scalp` | participant × visit × band × site, 51 × 2 × 5 × 28 | 51 × 280, each band 51 × 56 |
| `clinical` | age, binary sex, 20 item scores, 2 totals, 10 item changes, 1 total change | 51 × 35 |
| `cordance` | two frontal means, baseline and week 1 | 51 × 2 |
| `y` | integer response indicator | (51,) |

Default raw width is 1,157. The Methods enumerate 34 clinical columns. Results on p. 7 also describe total-score change, supporting 35. Offer a 34-column switch. Separate Fp1/Fp2 values would yield four cordance columns. The mean interpretation reconciles the published counts below. Preserve actual Table 6 site and BA names, using explicitly synthetic identifiers for unknown slots.

### 2.4 Proposed synthetic generator

Use seed 42 with separate reproducible random streams for data, folds and estimators. Draw a continuous latent improvement factor and independent noise. Generate bounded ages, 24 male and 27 female assignments overall (Table 1), baseline integer totals around 30.6 (SD 5.2), constrained to 22–60, and week 1 totals around 26.2 (SD 8.7) with a noisy improvement component. Allocate totals across ten bounded integer items (0–6) using randomized allocation with capacity checks. Recompute totals and differences.

Generate week 12 totals from noisy latent improvement, retaining complete synthetic draws until the two outcome quotas are filled. Derive labels only via D1. Generate correlated log powers from subject, band, visit and site factors plus independent noise. Add a configurable shared latent contribution to a subset of named features, with a zero-signal option. Never use week 12 data or the computed label to construct predictors. Generate two optional incomplete rows solely to test exclusion. Shuffle rows together. Report descriptive deviations from Table 1 without searching for a seed or effect size that reproduces reported scores.

## 3. Learning pipeline

All transformations below are fitted anew within each training fold. Use the same participant folds for every model. Preserve names and rankings before KPCA so Table 6 can be interpreted.

**M1 · Min–max scaling (pp. 4–5).**

$$
x_{norm}=\left(\frac{x-x_{min}}{x_{max}-x_{min}}\right)(x'_{max}-x'_{min})+x'_{min}.
$$

Map $x$ to `X_raw`, extrema to `train_min` and `train_max`, new bounds to `feature_range=(0,1)`, output to `X_scaled`. Proposed handling maps constant training columns to zero throughout. Allow held-out values beyond training bounds.

**M2 · Extremely randomized trees (p. 5).** Fit unpruned ExtraTreesClassifier separately per band and modality and once for clinical variables. With $K=2$ and node class fractions $p_i$ (`class_fraction`), the article gives

$$
G(ABT)=\sum_{i=1}^{K}p_i(1-p_i).
$$

The following expands its weighted impurity description. For node $u$, children $L,R$, node counts $n_u$ and training size $N$,

$$
d_u=\frac{n_uG(u)-n_LG(L)-n_RG(R)}{N},\quad
a_{tj}=\sum_{u:\,split(u)=j}d_u,\quad
I_j=\frac1T\sum_{t=1}^T\frac{a_{tj}}{\sum_k a_{tk}}.
$$

Use estimator `feature_importances_` as `importance`, excluding unsplit trees from normalization. Retain `selected_names` where $I_j\ge\tau$. Proposed fallback for an empty mask with nonzero importance is the highest-ranked column, flagged per fold. If all importances vanish, report a degenerate fit and use a training-prior baseline. Never select by looking at held-out data.

**M3 · Kernel PCA (p. 5).** The printed mapping expression is incomplete. The intended inner product and explicit Gaussian kernel are

$$
\kappa(x_i,x_j)=\langle\phi(x_i),\phi(x_j)\rangle
=\exp\left(-\frac{\|x_i-x_j\|^2}{2\sigma^2}\right),\qquad
\gamma=1/(2\sigma^2).
$$

Map $x_i$ to a row of `X_selected`, $\sigma$ to `sigma`, $\gamma$ to `kpca_gamma`. Proposed expansion for $n$ training samples is $H=I_n-\mathbf1\mathbf1^\top/n$, $K_c=HKH$, $K_cU=U\Lambda$, $Z=U\Lambda^{1/2}$. Here `gram`, `centered_gram`, `eigenvectors`, `eigenvalues`, `X_mapped` correspond to $K,K_c,U,\Lambda,Z$. Project centered test-to-training kernels using $K_{*,c}U\Lambda^{-1/2}$ with training centering statistics. Keep positive modes only. No supervised loss at this stage.

**M4 · Random Forest (pp. 5–6).** Fit Gini trees on $Z$. For individual tree predictions $h_t$, the stated mode vote gives $s=\sum_t\mathbf1[h_t(Z)=1]/T$ and $\hat y=\mathbf1[s>0.5]$. Use `vote_fraction`, `n_estimators`, `y_pred`. Ties predict non-response. Also log mean leaf probability as a sensitivity analysis because the paper discusses probabilities and mode voting. Do not mix the two score conventions within a metric table.

### Proposed settings where the article is silent

These objectives specify the planned implementations. The main article provides no explicit comparator loss functions or MLP layer sizes. Let $p$ denote selected width, $q$ mapped width, $b_i=2y_i-1$, $s_i$ responder probability, and $w$ trainable weights.

| Stage | Article | Proposed configuration and criterion |
|---|---|---|
| Extra Trees | Gini, unpruned | 100 trees, square-root feature sampling, no bootstrap, split/leaf minima 2/1 |
| KPCA | RBF | $\gamma=1/p$, $q=\min(10,p,n-1,\mathrm{rank}(K_c))$, dense solver |
| RF | Tried 10, 50, 100, 500 trees, chose about 100. Gini, minimum impurity split 0, depth and feature restrictions | 100 trees, bootstrap, depth 5, square-root feature sampling, minima 2/1, minimum impurity decrease 0 as a modern approximation. Log optional tree-count sweep separately. |
| CART | Pruned/depth restricted | Gini reduction, depth 5, square-root features, minima 2/1 |
| SVM | L2 regularization | RBF, gamma scale, $C=1$, calibrated probabilities using training data only. Minimize $\tfrac12\|w\|^2+C\sum_i\max(0,1-b_if_i)$, $f_i$ decision score. |
| AdaBoost | Classifier named | SAMME, 50 depth-1 trees, learning rate 1, binary exponential criterion $\sum_i\exp(-b_iF_i)$ with ensemble margin score $F_i$ |
| MLP | Classifier named | $q\to16\to1$, $h=\max(0,Z W_1+b_1)$, $s=1/(1+\exp(-(hW_2+b_2)))$. Adam, learning rate 0.001, batch size min(16,n), up to 1,000 epochs, tolerance 0.0001, L2 coefficient 0.0001. |
| Gaussian NB | Classifier named | Empirical priors, variance smoothing $10^{-9}$, log score $\log\pi_c+\sum_j\log\mathcal N(z_j;\mu_{cj},v_{cj})$, normalize across classes. |

MLP proposed loss is $-\frac1n\sum_i[y_i\log s_i+(1-y_i)\log(1-s_i)]+\frac{\alpha}{2n}\sum_\ell\|W_\ell\|_F^2$. Map weights and biases to `coefs_` and `intercepts_`, $\alpha$ to `alpha`, Gaussian prior, mean and variance to `class_prior_`, `theta_`, `var_`. Log convergence warnings. Epochs, batches and gradient optimizers do not apply to the primary forest.

## 4. Experiments and verification targets

### 4.1 Training and evaluation design (pp. 6–10)

The paper uses ten-fold cross-validation, nine folds for training and one for testing, with no separate validation or external test cohort specified. Proposed shuffled stratified folds give nine 46/5 and one 45/6 train/test splits. Store fold indices once. Fit scaling, selection, mapping and classifier inside each training fold. No hyperparameter search by default. If tuning is enabled, use an inner stratified split restricted to the outer training data. Retain one out-of-fold score per person per model and experiment.

| Experiment | Inputs and selection | Paper reference |
|---|---|---|
| A | Five separate eLORETA band models, $\tau=0.01$ | 6, 10, 13, 9, 12 retained in storage order, total 50. Table 2 |
| B | Five separate scalp band models, $\tau=0.02$ | 17, 20, 14, 20, 17 retained, total 88. Table 3 |
| C | Clinical and demographic model, $\tau=0.02$ | 31 retained. Table 4 |
| D | Join selected A, B and C columns and two scaled cordance means without first-stage cordance selection. Fit a new joint KPCA. | $50+88+31+2=171$. Table 5, Figure 1 |
| E | Apply a second Extra Trees selector to D’s original named columns, $\tau=0.01$, then refit KPCA | 12 retained. Tables 6–7, Figure 2 |

The default runs 13 input configurations × 6 classifiers × 10 folds = 780 outer fits, excluding selectors. Selection counts are recorded outcomes. The proposed D/E order preserves named features. Concatenating only KPCA coordinates would lose those identities. Add a **separate fixed-panel E analysis** with exactly the published 12 inputs. Never substitute it for adaptive E or force the adaptive counts.

**Table 6 fixed panel in printed order (p. 9)**

| Rank | Proposed column | Meaning |
|---|---|---|
| 1 | scalp_bl_theta_Fp2 | Baseline Fp2 theta |
| 2 | scalp_bl_alpha2_P8 | Baseline P8 alpha2 |
| 3 | scalp_bl_alpha1_Fp2 | Baseline Fp2 alpha1 |
| 4 | source_bl_alpha1_R_BA25 | Right subcallosal gyrus |
| 5 | madrs_w1_06 | Concentration difficulty |
| 6 | scalp_w1_theta_P8 | Week 1 P8 theta |
| 7 | source_w1_alpha1_L_BA21 | Left middle temporal gyrus |
| 8 | source_w1_alpha1_L_BA41 | Left transverse temporal gyrus |
| 9 | scalp_w1_delta_P8 | Week 1 P8 delta |
| 10 | madrs_change_02 | Reported sadness, week 1 minus baseline |
| 11 | scalp_bl_alpha1_Fp1 | Baseline Fp1 alpha1 |
| 12 | source_w1_theta_L_BA41 | Left transverse temporal gyrus |

Use Table 6 for rank 4. The Experiment E narrative on p. 8 describes baseline alpha2 in the ACC instead. Keep this discrepancy visible.

### 4.2 Metrics (p. 6 and Figures 1–2)

**V1.** Positive class is response. Define $TP,FP,TN,FN$ by predicted class first and correctness, so FP is a non-responder predicted positive and FN is a missed responder. Persist confusion matrices in order $[[TN,FP],[FN,TP]]$. The prose on p. 6 interchanges the two error labels. The printed ratios support the conventional interpretation.

$$
\mathrm{TPR}=\frac{TP}{TP+FN},\quad \mathrm{TNR}=\frac{TN}{TN+FP},\quad
\mathrm{PPV}=\frac{TP}{TP+FP},\quad \mathrm{NPV}=\frac{TN}{FN+TN},\quad
\mathrm{accuracy}=\frac{TP+TN}{TP+TN+FP+FN}.
$$

Map to `recall`, `specificity`, `precision`, `npv`, `accuracy`. Derived from the stated harmonic mean,

$$
F_1=\frac{2\,\mathrm{PPV}\,\mathrm{TPR}}{\mathrm{PPV}+\mathrm{TPR}}
=\frac{2TP}{2TP+FP+FN}.
$$

Thus FN affects F1 despite the statement on p. 6. Use the count form, report undefined ratios as missing and record valid-fold counts. Use strict score >0.5 for class predictions. Report unweighted mean of responder F1 across folds as primary, with pooled out-of-fold F1 and mean macro-F1 separately because “average” is unspecified.

**V2.** Plot $\mathrm{TPR}$ against $\mathrm{FPR}=1-\mathrm{TNR}$ using continuous scores as in the figures. The prose names TNR as the horizontal axis. Compute $AUC=\int_0^1\mathrm{TPR}(u)\,du$ by trapezoids on each fold’s ROC. For fold values $a_k$, use $\bar a=\sum_{k=1}^{10}a_k/10$ and $SD=\sqrt{\sum_k(a_k-\bar a)^2/10}$ (proposed). Export `fold_auc`, `mean_auc`, `std_auc` and area of the mean ROC separately. Plot the ten curves, chance diagonal, interpolated mean on 100 FPR points and pointwise ±1 SD clipped to [0,1]. Save pooled confusion metrics separately from ROC operating points. The paper does not specify how its reported operating points were chosen.

### 4.3 Published values for comparison only

Transcribed from Tables 2–5 and 7, pp. 7–9. Classifier columns are F1. The last column is RF AUC ± SD. Display order follows the article.

| Input | RF | AdaBoost | SVM | CART | MLP | GNB | RF AUC |
|---|---:|---:|---:|---:|---:|---:|---|
| A alpha1 | .752 | .694 | .757 | .635 | .749 | .756 | .75 ± .22 |
| A alpha2 | .803 | .748 | .695 | .638 | .585 | .619 | .74 ± .20 |
| A beta | .674 | .648 | .507 | .591 | .536 | .497 | .62 ± .19 |
| A delta | .682 | .661 | .659 | .569 | .672 | .718 | .69 ± .25 |
| A theta | .692 | .725 | .690 | .659 | .771 | .629 | .77 ± .21 |
| B alpha1 | .721 | .674 | .612 | .624 | .653 | .719 | .70 ± .20 |
| B alpha2 | .783 | .775 | .768 | .757 | .689 | .697 | .80 ± .23 |
| B beta | .701 | .643 | .521 | .595 | .533 | .599 | .67 ± .29 |
| B delta | .676 | .576 | .657 | .560 | .589 | .646 | .72 ± .22 |
| B theta | .727 | .752 | .691 | .680 | .664 | .718 | .71 ± .34 |
| C | .737 | .715 | .620 | .652 | .544 | .534 | .74 ± .23 |
| D | .901 | .838 | .716 | .791 | .687 | .775 | .90 ± .14 |
| E | .827 | .815 | .730 | .762 | .625 | .731 | .83 ± .23 |

Reported operating points (p. 8) in sensitivity, specificity, PPV, NPV, accuracy order are D (0.77, 0.99, 0.99, 0.81, 0.88) and E (0.65, 0.99, 0.98, 0.74, 0.78). Specificity 0.99 cannot be a single empirical proportion with 24 negatives. Do not infer exact confusion counts from these values.

## 5. Decisions requiring verification

| Unresolved detail | Proposed decision and consequence |
|---|---|
| Supplementary Tables 2–4, 5 and 6 unavailable | Preserve known feature identities. Keep missing rankings, best settings and mapped dimensions explicitly unverified. Replace provisional settings if the supplement becomes available. |
| Table 1 reports 24/27 M/F overall, but 12/15 and 11/13 by group | Use the overall split only. Recalculate all subgroup summaries and signed changes from synthetic scores. |
| Clinical changes and cordance aggregation | Default to 35 clinical columns and two cordance means. Keep alternatives configurable. |
| Randomization, scaling and selection timing | Use fixed stratified folds and training-only transforms. Original fold membership and possible preprocessing outside CV are unknown. |
| Forest feature penalty, depth and old impurity stopping rule | Restrict depth and candidate features as approximations. No undocumented penalty coefficient will be attributed to the authors. |
| Learned E versus published panel | Report both, with selection frequencies and mean importances. A synthetic fixed-panel run cannot establish clinical predictive validity. |
| Loss, convergence, thresholds and averaging | Use Section 3 proposed settings and Section 4 scoring conventions, record all effective parameters and warnings. |
| Unavailable raw data and software outputs | Reproduce the statistical workflow and presentation. Exact patient-level findings, fitted models and original ROC paths cannot be recovered from aggregate tables. |

## 6. Implementation and verification

- `requirements.txt`, `config.yaml` and `README.md` will document versions, paper settings, proposed choices, seeds and smoke/full-run commands.
- `src/dataset.py` will generate synthetic inputs, validate shapes and joins, derive labels and remove incomplete rows. `src/model.py` will implement M1–M4 and the six classifiers.
- `src/train.py` will save fold manifests, settings, fitted pipelines, selected columns, warnings, predictions and resumable per-fold checkpoints. Reject a resume if inputs or configuration differ.
- `src/evaluate.py` will rebuild Table 1 summaries, Tables 2–5 and 7 scores, Table 6 rankings and Figures 1–2 from synthetic runs. Save CSV and PNG outputs separately from published reference values.
- `test_pipeline.py` will use all 51 rows and full feature widths with smaller ensembles for speed. Exercise A–E, all six models and fixed E. Verify class counts, 50% boundary, exclusion of incomplete rows, disjoint folds, one prediction per participant, no week 12 predictors, 12 named columns, finite projections, repeatability and output shapes. Check metrics on a hand-counted confusion matrix. Perturb held-out values to confirm fitted transforms remain unchanged. Verify checkpoint reload and plot generation. No assertion will require matching published clinical scores.

