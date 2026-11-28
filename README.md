# Pipeline Incident Cause Classification Using NLP

**ARTI 404 – Natural Language Processing | Section A02 | Group 6**  
Imam Abdulrahman Bin Faisal University · Academic Year 2026–2027  
Instructor: Hayat Alfagham

## Team Members

- Zainab Almousa
- Alreem Alsadiq
- Fatimah Alalawi

## Overview and Research Question

This project classifies English hazardous-liquid pipeline accident narratives into six PHMSA apparent-cause categories. It supports analysts reviewing completed incident reports; it does not establish an accident's cause before investigation.

**Which method better distinguishes pipeline incident causes when different cause categories share overlapping technical vocabulary: TF-IDF with Logistic Regression or pretrained sentence embeddings with a classifier?**

## Dataset

Source: [PHMSA pipeline accident and incident data](https://www.phmsa.dot.gov/data-and-statistics/pipeline/distribution-transmission-gathering-lng-and-liquid-accident-and-incident-data). The only prediction input is `NARRATIVE`; the target is `CAUSE`. Structured cause fields and identifiers are excluded from features.

| Apparent-cause category | Records |
|---|---:|
| Equipment Failure | 2,660 |
| Corrosion Failure | 1,255 |
| Incorrect Operation | 814 |
| Material Failure of Pipe or Weld | 396 |
| Natural Force Damage | 253 |
| Excavation Damage | 191 |
| **Total** | **5,569** |

| Partition | Records | Approximate share |
|---|---:|---:|
| Training | 3,898 | 70% |
| Validation | 836 | 15% |
| Historical Test | 835 | 15% |

Report IDs, declared incident groups and normalized exact-copy narratives are checked for overlap across partitions. The earlier raw snapshot contains 6,052 reports, of which 5,762 have nonblank narratives in the six categories. Excluding 193 nonfinal filings yields 5,569 in that snapshot, but it is not identical in membership to the later benchmark. Historical test narratives were recovered by report ID and checked against the recorded labels; the original test CSV is not claimed to have been reconstructed byte-for-byte. See `data/data_info.json` for provenance.

## Methods

### Method 1 — TF-IDF + Logistic Regression

The selected configuration (`wordchar_C10`) combines word unigrams/bigrams and character word-boundary 3–5 grams, capped at 12,000 and 20,000 features respectively. Minimum document frequency is 3, character feature weight is 0.5, and the pipeline uses sublinear TF, L2 normalization and balanced class weights. The selected regularization is C = 1.0. Seven configurations are compared using validation results.

### Method 2 — Adapted MiniLM + Logistic Regression

The model uses `sentence-transformers/all-MiniLM-L6-v2` with a fixed 256-token head–tail input rule. The embeddings and first five Transformer blocks remain frozen; the last block is adapted using a temporary classification head. Masked mean pooling and L2 normalization yield 384-dimensional embeddings. StandardScaler and Logistic Regression are fitted on training embeddings only.

| Selected training setting | Value |
|---|---|
| Encoder / temporary head learning rates | 2e-5 / 5e-4 |
| Batch size | 24 |
| Dropout / weight decay / label smoothing | 0.30 / 0.05 / 0.05 |
| Maximum epochs / early-stopping patience | 8 / 2 |
| Selected checkpoint | Epoch 8 |
| Selected LR C | 0.01 |
| Recorded training device | CUDA |
| Seed | 42 |

Both methods use the same validation-based selection heuristic: configurations within 0.005 of the best validation Macro F1 and within 0.02 of its accuracy are compared by their nonnegative training–validation Macro F1 gap. This is a practical trade-off, not a statistical equivalence test. Historical test scores are not used by the training selection code.

## Submitted Results

The table below describes the saved GPU-trained run supplied with this repository (`results/metrics.csv`).

| Metric | TF-IDF + LR | MiniLM + LR |
|---|---:|---:|
| Training Accuracy | 91.79% | 85.97% |
| Training Macro F1 | 91.63% | 83.27% |
| Validation Accuracy | 80.62% | 78.95% |
| Validation Macro F1 | 75.59% | 72.65% |
| Historical Test Accuracy | 83.47% | 80.96% |
| Historical Test Macro F1 | 79.91% | 75.78% |
| Train–Validation Accuracy Gap | 11.17 pp | 7.02 pp |
| Train–Validation Macro F1 Gap | 16.04 pp | 10.62 pp |

TF-IDF obtains higher observed accuracy and Macro F1 on validation and the historical test. MiniLM has smaller training–validation gaps; neither model eliminates overfitting.

### Shared Technical Vocabulary

| Historical test subset | Records | TF-IDF Macro F1 | MiniLM Macro F1 |
|---|---:|---:|---:|
| Shared vocabulary | 513 | 77.41% | 73.14% |
| Remaining narratives | 322 | 81.59% | 77.11% |

This training-defined vocabulary proxy is exploratory; differing class composition limits causal interpretation. The notebook also presents confusion matrices, per-class metrics, explicit-cause wording analysis and three real prediction errors.

## Repository Structure

```text
.
├── PHMSA_Project.ipynb
├── pipeline.py
├── requirements.txt
├── README.md
├── data/
│   ├── train.csv
│   ├── validation.csv
│   ├── test.csv
│   └── data_info.json
├── models/
│   ├── base_minilm/        # public tokenizer, configuration, license
│   ├── tfidf/              # fitted model.joblib
│   └── minilm/             # adapted last layer and fitted classifier
└── results/
    ├── metrics.csv
    ├── class_metrics.csv
    ├── predictions.csv
    ├── overlap_metrics.csv
    ├── validation_search.csv
    ├── training_history.csv
    └── run_info.json
```

## Running the Notebook

### Kaggle (recommended)

1. Download the repository and extract it. Upload the project folder as a Kaggle Dataset and attach that dataset to a notebook using **Add Input**.
2. Open `PHMSA_Project.ipynb`. Use a fresh session and attach only the intended project version to avoid stale copied files.
3. Enable Internet for missing dependencies and the first public MiniLM weight download. A GPU is recommended; keep Kaggle's existing CUDA-enabled PyTorch installation.
4. Keep `RUN_TRAINING = False` (default) to reproduce the submitted run with the saved model artifacts. Run all cells in order.

Set `RUN_TRAINING = True` explicitly only if you intend to retrain both methods. Retraining may produce different results. The public base encoder weight file is omitted from the compact GitHub package; `ensure_base_weights()` retrieves it from a pinned Hugging Face revision and verifies its SHA-256 before use.

### Local Jupyter

Install dependencies from the repository directory:

```bash
pip install -r requirements.txt
```

Open `PHMSA_Project.ipynb` from that directory and run cells in order. Internet access is required for missing packages and the first download of the public encoder weights.

## New Narrative Prediction

The **Try it** section accepts a new English narrative and returns a predicted cause and six uncalibrated probability scores without retraining. Empty input returns a helpful message.

Example: “An excavator operated by a contractor struck the buried pipeline while digging a utility trench.” Both saved models returned **Excavation Damage** in the recorded Kaggle run.

Six AI-assisted synthetic demonstration narratives, spanning all six categories and three illustrative difficulty levels, were selected for demonstration. Both methods classified all six correctly in the recorded run. These are not a random or independent test set and are not included in benchmark accuracy. They do not substitute for the original labelled examples and individual contributions required in the team appendix.

## Reproducibility and Limitations

- Fixed partitions, fitted models, predictions, validation search, training history and artifact checksums are supplied. Package and training settings are recorded in `results/run_info.json`.
- The historical test records had prior project exposure and were recovered from an earlier source snapshot. Results are descriptive benchmark scores, not a newly independent test of generalization.
- An exploratory external evaluation was previously executed and is archived separately; it is not included in the submitted comparison. The final scope is the historical PHMSA benchmark.
- Cause categories are imbalanced, technical vocabulary overlaps, and explicit cause wording can simplify some predictions. Some reports lack decisive causal detail.
- Training–validation gaps remain. Probability scores are not calibrated.
- The recorded Kaggle outputs used the saved GPU-trained artifacts. The repackaged repository was checked against the archived hashes and predictions; a new end-to-end execution after packaging is still required to confirm fresh-session reproducibility of the compact GitHub version.

## Conclusion

TF-IDF with Logistic Regression performs better on the evaluated historical benchmark, including the shared-vocabulary subset. MiniLM exhibits smaller training–validation performance gaps but lower observed classification performance. Future work could investigate domain-adapted representations and a genuinely independent evaluation cohort.

## Sources and Acknowledgments

- [PHMSA data](https://www.phmsa.dot.gov/data-and-statistics/pipeline/distribution-transmission-gathering-lng-and-liquid-accident-and-incident-data)
- [Sentence Transformers – all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [scikit-learn](https://scikit-learn.org/stable/)
- [PyTorch](https://pytorch.org/docs/stable/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)

ChatGPT and Codex assisted with implementation, experimental verification, documentation and synthetic demonstration drafts. The team is responsible for reviewing the work and documenting individual contributions. Public data, pretrained weights and open-source libraries are acknowledged; the public model license is supplied with the tokenizer and configuration.
