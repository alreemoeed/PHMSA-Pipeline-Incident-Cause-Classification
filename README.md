# Pipeline Incident Cause Classification Using NLP

## Project Overview

This project investigates the application of Natural Language Processing (NLP) techniques to classify pipeline accident narratives into six apparent-cause categories using publicly available data from the Pipeline and Hazardous Materials Safety Administration (PHMSA).

The study compares traditional lexical representations with pretrained semantic representations, focusing on classification performance when different incident categories share overlapping technical vocabulary.

**Course:** ARTI 404 – Natural Language Processing  
**Section:** A02  
**Group:** 6  
**University:** Imam Abdulrahman Bin Faisal University  
**Academic Year:** 2026–2027  
**Instructor:** Hayat Alfagham

## Team Members

- Zainab Almousa
- Alreem Alsadiq
- Fatimah Alalawi

## Research Question

Which method better distinguishes pipeline incident causes when different cause categories share overlapping technical vocabulary: TF-IDF with Logistic Regression or pretrained sentence embeddings with a classifier?

## Project Objectives

- Develop an NLP system for pipeline incident cause classification.
- Compare traditional and pretrained NLP methods under a common evaluation framework.
- Investigate the effect of overlapping technical vocabulary on classification performance.
- Analyze classification errors and training–validation performance gaps.
- Provide a reusable notebook capable of classifying new accident narratives without retraining.

## Dataset

The project uses English accident narratives from the PHMSA Hazardous Liquid Accident Dataset.

- **Input:** NARRATIVE
- **Target:** CAUSE
- **Total records:** 5,569
- **Number of classes:** 6

### Class Distribution

| Cause Category | Records |
|---|---:|
| Equipment Failure | 2,660 |
| Corrosion Failure | 1,255 |
| Incorrect Operation | 814 |
| Material Failure of Pipe or Weld | 396 |
| Natural Force Damage | 253 |
| Excavation Damage | 191 |
| **Total** | **5,569** |

### Dataset Partitions

| Partition | Records | Percentage |
|---|---:|---:|
| Training | 3,898 | 70% |
| Validation | 836 | 15% |
| Historical Test | 835 | 15% |

Report identifiers, declared incident groups, and normalized exact-copy narratives were checked for overlap across the packaged partitions. Only narrative text is used as model input.

## Methodology

### Method 1: TF-IDF + Logistic Regression

The traditional approach combines word-level and character-level TF-IDF features with a regularized Logistic Regression classifier.

Key components:

- Word unigrams and bigrams
- Character n-grams
- Sublinear term frequency
- L2 normalization
- Balanced class weights
- Validation-based configuration selection
- L2 regularization

### Method 2: MiniLM + Logistic Regression

The pretrained approach uses `sentence-transformers/all-MiniLM-L6-v2` to generate 384-dimensional semantic representations.

The final Transformer block is adapted using supervised training, while the remaining encoder layers are frozen. The resulting sentence embeddings are standardized and classified using Logistic Regression.

Regularization techniques include dropout, weight decay, label smoothing, and validation-based checkpoint selection with early stopping.

## Experimental Results

The following results correspond to the saved training run included in this repository.

| Metric | TF-IDF + LR | MiniLM + LR |
|---|---:|---:|
| Training Accuracy | 91.69% | 86.28% |
| Validation Accuracy | 81.10% | 77.99% |
| Historical Test Accuracy | **83.23%** | 79.40% |
| Training Macro F1 | 91.53% | 84.18% |
| Validation Macro F1 | 76.33% | 71.39% |
| Historical Test Macro F1 | **79.73%** | 73.75% |
| Train–Validation Accuracy Gap | 10.59 pp | 8.28 pp |
| Train–Validation Macro F1 Gap | 15.21 pp | 12.79 pp |

TF-IDF with Logistic Regression achieved higher accuracy and Macro F1 on both validation and historical test partitions, while MiniLM demonstrated smaller training–validation performance gaps.

The notebook also includes:

- Confusion matrices
- Per-class precision, recall, and F1-score
- Technical vocabulary overlap analysis
- Explicit cause wording analysis
- Classification error analysis
- Validation configuration comparisons
- New narrative prediction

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
│   ├── base_minilm/
│   ├── tfidf/
│   └── minilm/
└── results/
    ├── metrics.csv
    ├── class_metrics.csv
    ├── predictions.csv
    ├── overlap_metrics.csv
    ├── validation_search.csv
    ├── training_history.csv
    └── run_info.json
```

## Technologies and Libraries

- Python
- Jupyter Notebook
- Kaggle
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- NumPy
- Pandas
- Matplotlib
- Joblib
- Safetensors

## Installation and Execution

### Running on Kaggle

1. Download the repository.
2. Upload the project files as a Kaggle Dataset.
3. Open `PHMSA_Project.ipynb` in a Kaggle Notebook.
4. Attach the uploaded dataset using **Add Input**.
5. Enable Internet access for dependency installation and the initial download of the public MiniLM encoder weights.
6. Configure the execution mode in the notebook settings cell.
7. Select **Run All**.

### Execution Modes

The notebook supports two execution modes:

- **Saved-model evaluation:** Set `RUN_TRAINING = False` to load the bundled trained models and reproduce their evaluation without retraining.
- **Model training:** Set `RUN_TRAINING = True` to train and evaluate both methods. GPU acceleration is recommended.

The included training run used CPU execution with four MiniLM epochs. The notebook's default GPU configuration allows up to eight epochs with early stopping. Retraining under different configurations may produce different results.

The public MiniLM encoder weights are downloaded automatically from a pinned model revision and verified using SHA-256. The pretrained tokenizer, model configuration, adapted layer, and fitted classifiers are included in the repository.

### Running Locally

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Open `PHMSA_Project.ipynb` using Jupyter from the repository directory and execute the cells in order.

## New Text Prediction

The notebook includes a **Try It** section that accepts a new accident narrative and returns a predicted apparent-cause category without retraining the models.

Example input:

> An excavator operated by a contractor struck the buried pipeline while digging a utility trench.

Predicted category:

**Excavation Damage**

The prediction interface also handles empty input and displays model probability scores.

## Reproducibility

The repository includes the fixed dataset partitions, fitted model artifacts, validation search results, training history, prediction records, package information, random seed, and model checksums.

The saved experimental results are available in `results/metrics.csv`, with additional execution details documented in `results/run_info.json`.

The included CPU run was checked for metric consistency, model loading, and notebook execution. Live Kaggle GPU execution and the compact package's live weight download were not independently verified in the recorded validation environment.

## Limitations

- The dataset contains imbalanced cause categories.
- Different incident causes may share similar technical vocabulary.
- Explicit cause descriptions within accident narratives may simplify some predictions.
- Some narratives provide insufficient evidence to distinguish the recorded cause.
- Training–validation performance gaps remain for both methods.
- The historical test records were previously exposed during project development and recovered from an earlier data snapshot. Their results are therefore descriptive benchmark results rather than evidence from a newly independent test.
- No additional external test dataset was evaluated.
- The system is intended to support classification of completed accident reports, not to establish accident causes before investigation.

## Conclusion

The experimental findings favor TF-IDF with Logistic Regression on the evaluated PHMSA benchmark. Although the pretrained MiniLM approach exhibited smaller training–validation gaps, it did not achieve higher classification performance.

Future improvements may investigate domain-adapted language models, alternative text representations, and stronger independent evaluation protocols.

## References and Resources

- [PHMSA Pipeline Accident and Incident Data](https://www.phmsa.dot.gov/data-and-statistics/pipeline/distribution-transmission-gathering-lng-and-liquid-accident-and-incident-data)
- [Sentence Transformers – all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/)

## Acknowledgments

This repository was developed for the ARTI 404 Natural Language Processing course project.

Public datasets, pretrained model weights, and open-source software libraries are acknowledged. ChatGPT and Codex were used to assist with code development, implementation, and experimental verification.

This project is intended for academic and research purposes.

