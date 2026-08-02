# Speech Emotion Recognition

*Course project, IIT Delhi — joint work with Niraj Agarwal.*

Classifying six emotions — anger, disgust, fear, happiness, neutrality, sadness —
from short speech clips, comparing **unsupervised clustering**, **self-supervised
speech embeddings**, and a **CNN with learned attention pooling** on the same data.

The question the project asks is how much emotion structure is recoverable at each
level of supervision, and where the jump actually comes from.

## Results

Adjusted Rand Index on a held-out validation split. Six architectures were
benchmarked against an unsupervised floor.

| Approach | Supervision | Val ARI |
| --- | --- | --- |
| DBSCAN (from scratch) on PCA features | none | 0.014 |
| K-Means on PCA features | none | 0.071 |
| Conv1D on statistical features | supervised | 0.19 |
| Transformer on mel-spectrogram chunks | supervised | 0.20 |
| Wav2Vec2 (frozen) + transformer encoder | supervised head | 0.26 |
| CNN + BiLSTM + attention (chunked) | supervised | 0.30 |
| Random Forest, Bayesian-optimised | supervised | 0.34 |
| **CNN + attention pooling, full-length spectrograms** | supervised | **0.43** |

Two things are worth reading off this table.

**Unsupervised clustering recovers almost nothing.** ARI 0.07 against a chance
baseline of 0.0, even though the same summary features visibly separate the emotions
when you plot their per-class means and variances. The structure is present; it just
is not what dominates distance in an 80-dimensional space, where speaker identity and
recording conditions vary far more than emotion does.

**More architecture did not mean more accuracy.** The transformer variants
underperformed a plain CNN with attention pooling, and Random Forest on summary
features beat both. Chunking each clip into 7 segments with majority-vote inference
helped the recurrent model but did not rescue the transformers — the winning
configuration ran on full-length spectrograms with no chunking at all.

> **Reproducibility note.** The clustering figures are reproduced by the code here and
> by `notebooks/02`. The remaining figures are as recorded in the project report; the
> committed notebooks cover the clustering baselines, the frozen-Wav2Vec2 head, and an
> earlier 79-channel variant of the attention CNN that reached 0.295. The 0.43 model
> used full-length 128-band mel spectrograms and is not among the committed notebooks.

## Why attention pooling

Emotional cues in speech are not spread evenly across a clip. A raised pitch or a
sharp onset may occupy a handful of frames inside two seconds of otherwise neutral
audio, and average pooling dilutes exactly that signal with silence and filler.

The model scores every time step, softmaxes over time, and takes a weighted sum, so
the classifier can concentrate on the frames carrying the emotion.
`model(x, return_attention=True)` returns those weights, which makes the model's
focus inspectable rather than a black box.

## Approaches

### 1. Clustering baselines — `src/cluster_baseline.py`

Each clip collapses to an 80-dimensional summary vector: MFCC means and variances,
delta and delta-delta means, pitch mean/variance, RMS energy mean/variance, and
chroma means and variances. Variance matters as much as mean here — two emotions can
share an average pitch while differing sharply in how much the pitch moves.

Features are standardised, reduced with PCA (50 components retain ~95% of variance),
then clustered with K-Means and with a **DBSCAN implemented from scratch**
(`src/dbscan.py` — region queries, core-point tests, BFS expansion, no scikit-learn).

### 2. Wav2Vec2 + transformer — `src/train_transformer.py`

Wav2Vec2 stays **frozen** and acts purely as a feature extractor, producing a
(time, 768) sequence per clip; a small transformer encoder attends over it and
mean-pools to a prediction. Freezing is the point: it asks whether representations
from large-scale self-supervised speech pretraining transfer to emotion with no
task-specific fine-tuning of the backbone.

### 3. CNN + attention pooling — `src/train.py`

Frame-level features — 13 MFCCs, 13 deltas, 13 delta-deltas, 40 log-mel bands over
122 frames — through two conv blocks, then attention pooling over time.

```
input (1, 79, 122)
  |- Conv2d(1->16, 3x3) + BatchNorm + ReLU + MaxPool(2)
  |- Conv2d(16->32, 3x3) + BatchNorm + ReLU + MaxPool(2)
  |- adaptive average pool over frequency      -> (32, time/4)
  |- AttentionPooling(32)                      -> (32,)
  `- Linear(32->64) + ReLU + Dropout(0.3) + Linear(64->6)
```

The 122-frame length is the 95th percentile of clip lengths, so most clips pass
through untouched and only the long tail is truncated.

## Repository layout

```
src/
  features.py            frame-level features for the CNN
  features_summary.py    clip-level summary vectors for clustering
  dataset.py             torch Dataset and train-fitted standardisation
  model.py               attention pooling and CNN classifier
  dbscan.py              DBSCAN from scratch
  cluster_baseline.py    PCA + K-Means + DBSCAN pipeline
  train.py               CNN training with metrics and checkpointing
  train_transformer.py   frozen Wav2Vec2 + transformer encoder
  predict.py             batch inference over a directory
notebooks/
  00-initial-cnn-kaggle.ipynb           first pass, no validation split
  01-cnn-attention-kaggle.ipynb         adds held-out split and per-epoch metrics
  02-clustering-baselines-kaggle.ipynb  EDA, PCA, K-Means, scratch DBSCAN
  03-wav2vec2-transformer-kaggle.ipynb  frozen Wav2Vec2 + transformer head
```

## Usage

```bash
pip install -r requirements.txt

# unsupervised baselines
python -m src.cluster_baseline --data-dir data/train --seed 42

# CNN + attention pooling
python -m src.train --data-dir data/train --epochs 30 --seed 0

# frozen Wav2Vec2 + transformer
python -m src.train_transformer --data-dir data/train --epochs 20

# inference
python -m src.predict --data-dir data/test \
    --checkpoint results/best_model.pt --out predictions.csv
```

Audio filenames are expected as `<speaker>_<EMOTION>.wav`, with the emotion code one
of `ANG`, `DIS`, `FEA`, `HAP`, `NEU`, `SAD` — for example `1001_ANG.wav`.

## Metrics

Accuracy and macro-F1 are reported for the supervised models as the natural metrics.
**Adjusted Rand Index** is reported for everything because it is the one metric
defined for both clustering and classification: it ignores label identity and scores
only whether the same clips end up grouped together. That makes a cluster assignment
and a supervised prediction directly comparable, which is what the results table
above requires.

Reading ARI in isolation for a supervised model would be unusual. It is here
specifically to make the cross-approach comparison valid.

Clustering results also report cluster count, noise fraction and largest-cluster
share, because ARI alone hides the common DBSCAN failure where nearly everything
lands in a single cluster — that scores near zero, indistinguishable from a genuinely
poor partition unless the cluster sizes are shown.

## Not yet ported

The report covers three models whose code is not in this repository: the Conv1D
statistical-feature baseline, the CNN + BiLSTM + attention model, and the
Bayesian-optimised Random Forest. The chunking pipeline — splitting each clip into 7
segments and combining per-chunk predictions by majority vote — is likewise described
in the report but not implemented here.

## Notes on this port

The code began as Kaggle notebooks. Substantive changes:

- **PCA, scaler and K-Means are fitted on train only.** The clustering notebook
  re-fitted each of them on the test split separately, so the two sets of components
  lived in different bases and the scores described two unrelated models rather than
  one model evaluated twice.
- **Seeded, stratified splits** throughout. The CNN notebook used `random_split`
  without a seed, so results moved between runs and class balance was not guaranteed.
- **Feature standardisation** for the CNN, fitted on the training split — absent from
  the notebook entirely, despite log-mel energies (in dB, tens) and MFCC deltas (near
  zero) sharing an input tensor.
- **DBSCAN corrected.** The original re-queried already-visited points, so run cost
  grew far beyond what the algorithm requires; border-point assignment now follows
  the standard formulation. Verified to match scikit-learn's implementation across a
  grid of `eps` and `min_samples`.
- **Wav2Vec2 embeddings extracted once** instead of every epoch. The backbone is
  frozen, so the embeddings are identical each pass — recomputing them dominated the
  original epoch time for no benefit.
- **Class weights computed on the training split** rather than the full dataset.
- **Deterministic file ordering** — `os.listdir` returns arbitrary order, so feature
  arrays could not be reproduced run to run.
- **Accuracy and macro-F1** reported alongside ARI.
- **Paths are CLI arguments** rather than hard-coded `/kaggle/input/...`.

Original notebooks are kept under `notebooks/` with image outputs stripped and metric
outputs retained.
