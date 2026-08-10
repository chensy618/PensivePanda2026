# Uncertainty Summer School

**Notation:** $x$ = input, $y$ = true label, $\hat{y}$ = predicted label, $\hat{s}$ = predicted probability score (confidence), $\hat{s}_k$ = predicted score for class $k$, $K$ = number of classes, $z$ = logits (pre-softmax outputs), $\theta$ = model parameters, $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^{N}$ = training dataset.

## 1. Speaker: Lisa Koch

### Sources of Uncertainty

- **Label uncertainty** — "I don't know, both options are valid and it's not possible to say which is correct."
  → **aleatoric uncertainty**
- **Distribution shifts and limited training data** — "I don't know, I've never seen this in my training data."
  → **epistemic uncertainty**

### Well-calibrated probabilities

Setting: probabilistic classifier.

Take the group of samples assigned score $\hat{s} = 0.8$: in reality most are truly positive, but some are negative. Calibration requires that exactly 80% of them are positive — i.e. out of all predictions with score 0.8, 80% are actually positive:

$$p(y = 1 \mid \hat{s} = 0.8) = 0.8$$

- **Class-wise calibration:** $p(y = k \mid \hat{s}_k = p) = p$ for every class $k$
- **Top-level calibration:** $p(y = \hat{y} \mid \hat{s}_{\max} = p) = p$, where $\hat{s}_{\max}$ is the score of the predicted class

Overconfident → miscalibrated. Underconfident → miscalibrated.

### Reliability diagrams

- Split predicted scores into bins
- Plot actual frequency of the positive class per bin
- Diagonal = perfect calibration

Paper: "Neural networks are often overconfident" (Guo et al. 2017, *On Calibration of Modern Neural Networks*)

### Measuring calibration: ECE (Expected Calibration Error)

Weighted average of the calibration gap in each bin:

$$\mathrm{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \, \bigl| \mathrm{acc}(B_m) - \mathrm{conf}(B_m) \bigr|$$

where $B_m$ = set of samples in bin $m$, $n$ = total number of samples, $\mathrm{acc}(B_m)$ = actual accuracy (observed frequency) in the bin, $\mathrm{conf}(B_m)$ = mean predicted score in the bin.

- (−) sensitive to bin choices
- (−) does not capture resolution and clinical utility

### Measuring calibration: Proper scoring rules

Scoring rule: a measure of how well a predicted probability score $s$ explains the label $y$, which is drawn from the true probability $p$.

Strictly proper scoring rule: the expected score is optimized **only** when $s = p$ (unique optimum), so it rewards honest, calibrated predictions.

- **Log loss** (negative log-likelihood / cross-entropy):
  $$\mathrm{LL} = -\sum_{k=1}^{K} y_k \log \hat{s}_k \qquad \text{binary: } -\bigl[\, y \log \hat{s} + (1 - y) \log(1 - \hat{s}) \,\bigr]$$
- **Brier score:**
  $$\mathrm{BS} = \sum_{k=1}^{K} (\hat{s}_k - y_k)^2 \qquad \text{binary: } (\hat{s} - y)^2$$

Here $y_k$ is the one-hot encoding of the true label ($y_k = 1$ for the true class, else $0$).

Pros:
- (+) not sensitive to binning choices
- (+) measures quality of prediction
- (+) corresponds to common losses for training neural networks

Cons:
- (−) less intuitively interpretable
- (−) less useful for communication

## Methods for uncertainty quantification

Families of uncertainty quantification approaches:

- **Baselines:** use model confidence directly
- **Post-hoc techniques:** recalibrate after model training (e.g. temperature scaling)
- **In-training calibration:** modify the training loss so predictions are better calibrated (e.g. label smoothing)
- **Ensemble approaches:** combine predictions of multiple models (Bayesian approximation)

### Post-hoc calibration: temperature scaling

Softmax:
$$\hat{s}_k = \mathrm{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

→ Softmax with temperature $T$:
$$\hat{s}_k = \frac{e^{z_k / T}}{\sum_{j=1}^{K} e^{z_j / T}}$$

Decrease temperature ($T < 1$) → we would get extreme predictions → overconfident. Increase temperature ($T > 1$) → softer, less confident predictions.

Use a validation set to find the best calibration: optimize the negative log-likelihood (NLL).

Procedure:
1. Train NN
2. Hold out a validation set / calibration set
3. Introduce temperature parameter $T$
4. Find $T$ that minimizes NLL on the validation set
5. Apply learned $T$ at test time

- (+) post-hoc
- (−) global rescaling: same confidence values get rescaled to the same values
- (−) requires calibration set

### In-training calibration

Modify the loss function for model training so that predictions are less overconfident.

ML cross-entropy (one-hot targets):
$$\mathcal{L} = -\sum_{k=1}^{K} y_k \log \hat{s}_k$$

→ Label smoothing: replace the one-hot targets with softened targets ($\alpha$ = smoothing strength):
$$y_k^{LS} = (1 - \alpha)\, y_k + \frac{\alpha}{K}, \qquad \mathcal{L}^{LS} = -\sum_{k=1}^{K} y_k^{LS} \log \hat{s}_k$$

Make the ground truth less confident.

- (+) not post-hoc
- (+) no held-out calibration set necessary
- (+) additional positive regularization effects
- (−) cannot be applied to an already trained model
- (−) requires hyperparameters
- (−) calibration effect is indirect
- (−) not widely used for uncertainty quantification

### Ensemble approach: probabilistic approach

Empirical risk minimization (ERM):
$$\hat{\theta} = \arg\min_{\theta} \frac{1}{N} \sum_{i=1}^{N} \ell\bigl(f_\theta(x_i), y_i\bigr)$$

Standard empirical risk minimization gives us a single point estimate of the best model parameters for a given training dataset — but different parameters could also be plausible, and different parameters could lead to different model predictions.

Could we use this for uncertainty prediction?

Bayes rule (posterior over parameters):
$$p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta)\, p(\theta)}{p(\mathcal{D})}$$

Find parameters that best fit our data → maximize the posterior. Maximum likelihood corresponds to ERM:
$$\theta_{\mathrm{MLE}} = \arg\max_{\theta} p(\mathcal{D} \mid \theta) = \arg\min_{\theta} -\sum_{i=1}^{N} \log p(y_i \mid x_i, \theta)$$

Probability perspective — inference / forward pass / prediction:
1. Find model parameters: $\theta_{\mathrm{MLE}} = \arg\max_{\theta} p(\mathcal{D} \mid \theta)$
2. Inference on a new test datapoint: $p(y \mid x) = p(y \mid x, \theta_{\mathrm{MLE}})$

### Bayesian neural network

- Treat parameters $\theta$ as random variables (RV)
- Model the posterior parameter distribution $p(\theta \mid \mathcal{D})$
- True full posterior is intractable to compute → approximate
- In practice → multiple samples of $\theta$

### Ensemble approaches as Bayesian approximations

- **Deep ensembles:** train multiple independent models from different random initialisations; get a prediction from each model. Caveat: loose theoretical connection to Bayesian neural networks.
- **Monte Carlo dropout:** train with dropout; dropout enabled at test time; multiple forward passes = multiple predictions.
- many more <3

### Predictive uncertainty

Multiple predictions $p(y \mid x, \theta)$ — marginalize over the posterior:

$$p(y \mid x, \mathcal{D}) = \int p(y \mid x, \theta)\, p(\theta \mid \mathcal{D})\, d\theta \;\approx\; \frac{1}{M} \sum_{m=1}^{M} p(y \mid x, \theta_m), \qquad \theta_m \sim p(\theta \mid \mathcal{D})$$

where $M$ = number of ensemble members / posterior samples.

### Ensembles for uncertainty quantification

In practice:
- Train a model ensemble
- Average the model predictions

Characteristics:
- No explicit calibration objective, but empirically deep ensembles excel at calibration
- Theoretical connection to epistemic uncertainty → with infinite data, the posterior collapses to a point estimate
- Simple but expensive :(

## Evaluating uncertainty quantification

### Evaluation approach: error detection

Core idea: a good uncertainty score correlates with model error — highly uncertain → model more likely to be wrong.

1. Uncertainty score is used as an error detector: treat error detection as a binary classification problem (correct vs. incorrect predictions), with the uncertainty score as the classifier score.
2. Evaluate with standard classification metrics over this correct/incorrect labelling.

Uncertainty metric: AUROC (area under the ROC curve — probability that a randomly chosen error receives a higher uncertainty score than a randomly chosen correct prediction).

### Selective prediction

The model only predicts where it is confident: the most uncertain samples are deferred (e.g. to a human expert), and accuracy is measured on the retained samples as a function of the deferral rate.

"Oracle" version → defer using the true errors (perfect uncertainty ordering: misclassified samples are deferred first) — an upper bound to compare against.

### Selective prediction: metrics

- **Area under the deferral curve** — plot accuracy on the retained samples against the deferral rate; the area summarizes performance across all deferral rates.
- **Accuracy at fixed deferral rate** — accuracy on the retained samples after deferring a fixed fraction of the most uncertain samples.
- **Deferral rate at fixed accuracy** — the fraction of samples that must be deferred to reach a target accuracy.

### Evaluation approach: out-of-distribution detection

Core idea: a good uncertainty score should detect distribution shifts — high uncertainty → data point is likely out of distribution (OOD).

Uncertainty score is used as an OOD detector: treat OOD detection as a classification problem (in-distribution vs. OOD).

OOD metrics:
- Area under the ROC curve (AUROC)
- Also common: AUPRC (area under the precision–recall curve) and FPR@95%TPR (false-positive rate at the threshold where the true-positive rate is 95%)

### Evaluation approach: alignment with human uncertainty

Core idea: a good uncertainty score should reflect human uncertainty — high uncertainty → humans are also unsure.

Requires multiple annotators or soft ground truth → practical limitation. In practice, most work is in segmentation.

### Evaluation gaps

- Risk-based decision making:
  - Segmentation uncertainty could affect margins (e.g. safety margins around a segmented structure in treatment planning)
  - Uncertainty-based triage: 1. immediate action, 2. order further test, 3. monitoring only
- Uncertainty quantification techniques are usually not evaluated on risk-based decision-making ability → evaluation gap.

### Evaluation approaches — summary

- Calibration
- Error detection
- Out-of-distribution detection
- Alignment with human uncertainty
- Underexplored: evaluation in risk-based decision making