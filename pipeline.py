"""Group 6: clean training, evaluation and saved-model inference.

Inputs: English NARRATIVE only. Both methods end in Logistic Regression.
All selection uses Train and Validation; Test is read only by evaluate_test().
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import random
import re
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from threadpoolctl import threadpool_limits
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
LABELS = ("CORROSION FAILURE", "EQUIPMENT FAILURE", "EXCAVATION DAMAGE",
          "INCORRECT OPERATION", "MATERIAL FAILURE OF PIPE OR WELD", "NATURAL FORCE DAMAGE")
QUESTION = "Which method better distinguishes pipeline incident causes when different cause categories share overlapping technical vocabulary: TF-IDF with Logistic Regression or pretrained sentence embeddings with a classifier?"
SEED = 42
MAX_LENGTH = 256
PUBLIC_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
PUBLIC_WEIGHT_SHA256 = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def checksum(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def read_data(split, root=ROOT):
    if split not in ("train", "validation", "test"):
        raise ValueError("Choose train, validation or test.")
    frame = pd.read_csv(Path(root) / "data" / f"{split}.csv", dtype=str, keep_default_na=False)
    required = {"REPORT_NUMBER", "GROUP_ID", "NARRATIVE", "CAUSE"}
    if not required.issubset(frame):
        raise ValueError(f"{split}: required columns are {sorted(required)}.")
    if not frame.REPORT_NUMBER.is_unique or frame.NARRATIVE.str.strip().eq("").any():
        raise ValueError(f"{split}: duplicate IDs or empty narrative.")
    if not set(frame.CAUSE).issubset(LABELS) or set(frame.CAUSE) != set(LABELS):
        raise ValueError(f"{split}: expected all six selected classes.")
    return frame


def check_boundaries(*frames):
    """Check IDs, declared incident groups and normalized exact-copy narratives."""
    for i, a in enumerate(frames):
        for b in frames[i+1:]:
            if set(a.REPORT_NUMBER) & set(b.REPORT_NUMBER):
                raise ValueError("A report ID occurs in more than one partition.")
            if set(a.GROUP_ID) & set(b.GROUP_ID):
                raise ValueError("A declared incident group crosses partitions.")
            normalize = lambda s: re.sub(r"\s+", " ", s.casefold()).strip()
            if set(a.NARRATIVE.map(normalize)) & set(b.NARRATIVE.map(normalize)):
                raise ValueError("An exact-copy narrative crosses partitions; reconcile the split before training.")


def scores(y, prediction):
    return {"accuracy": float(accuracy_score(y, prediction)),
            "macro_f1": float(f1_score(y, prediction, labels=LABELS, average="macro", zero_division=0))}


def class_weights(y, exponent=1.0):
    counts = pd.Series(y).value_counts()
    weight = (counts.max() / counts) ** exponent
    return (weight / weight.mean()).to_dict()


def choose_candidate(table, f1_tolerance=.005, accuracy_tolerance=.02):
    """Explicit practical tie rule, not a statistical equivalence test.

Stay within .005 of the best validation Macro F1 and within .02 of its
accuracy, then prefer a smaller fit/validation Macro-F1 gap. This avoids
choosing a weak model solely because its training score is low.
"""
    best = table.sort_values(["validation_macro_f1", "validation_accuracy"], ascending=False).iloc[0]
    eligible = table[(table.validation_macro_f1 >= best.validation_macro_f1 - f1_tolerance) &
                     (table.validation_accuracy >= best.validation_accuracy - accuracy_tolerance)].copy()
    eligible["positive_gap"] = eligible.gap_macro_f1.clip(lower=0)
    return str(eligible.sort_values(["positive_gap", "validation_macro_f1", "C"],
                                   ascending=[True, False, True]).iloc[0].candidate)


TFIDF_CONFIGS = (
    {"name": "word_C025", "C": .25, "char": False, "features": 12000, "min_df": 3},
    {"name": "word_C075", "C": .75, "char": False, "features": 12000, "min_df": 3},
    {"name": "word_C20", "C": 2., "char": False, "features": 12000, "min_df": 3},
    {"name": "compact_C075", "C": .75, "char": False, "features": 5000, "min_df": 5},
    {"name": "wordchar_C03", "C": .3, "char": True, "features": 12000, "min_df": 3},
    {"name": "wordchar_C10", "C": 1., "char": True, "features": 12000, "min_df": 3},
    {"name": "wordchar_C30", "C": 3., "char": True, "features": 12000, "min_df": 3},
)


def tfidf_model(config):
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=config["min_df"],
                           max_features=config["features"], sublinear_tf=True,
                           strip_accents="unicode", dtype=np.float32)
    features = word
    if config["char"]:
        character = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                    max_features=20000, sublinear_tf=True, dtype=np.float32)
        features = FeatureUnion([("word", word), ("character", character)],
                                transformer_weights={"word": 1., "character": .5})
    return Pipeline([("tfidf", features), ("normalize", Normalizer()),
                     ("classifier", LogisticRegression(C=config["C"], class_weight="balanced",
                         max_iter=2000, solver="lbfgs", random_state=SEED))])


def train_tfidf(train, validation, root=ROOT):
    folder = Path(root) / "models" / "tfidf"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for config in TFIDF_CONFIGS:
        started = perf_counter()
        model = tfidf_model(config)
        with threadpool_limits(1):
            model.fit(train.NARRATIVE, train.CAUSE)
            fit = scores(train.CAUSE, model.predict(train.NARRATIVE))
            held = scores(validation.CAUSE, model.predict(validation.NARRATIVE))
        rows.append({"method": "TF-IDF", "candidate": config["name"], "C": config["C"],
                     "train_accuracy": fit["accuracy"], "train_macro_f1": fit["macro_f1"],
                     "validation_accuracy": held["accuracy"], "validation_macro_f1": held["macro_f1"],
                     "gap_accuracy": fit["accuracy"] - held["accuracy"],
                     "gap_macro_f1": fit["macro_f1"] - held["macro_f1"], "seconds": perf_counter()-started})
        print("TF-IDF", json.dumps(rows[-1]), flush=True)
    table = pd.DataFrame(rows)
    selected = choose_candidate(table)
    config = next(c for c in TFIDF_CONFIGS if c["name"] == selected)
    model = tfidf_model(config)
    with threadpool_limits(1):
        model.fit(train.NARRATIVE, train.CAUSE)
    joblib.dump(model, folder / "model.joblib", compress=3)
    return table, config


def ensure_base_weights(root=ROOT):
    """Download the exact original public weights once for the compact package."""
    path = Path(root) / "models" / "base_minilm"
    weights = path / "model.safetensors"
    if not weights.is_file():
        from huggingface_hub import hf_hub_download
        print("Downloading public MiniLM weights once; Kaggle Internet must be enabled.", flush=True)
        hf_hub_download(repo_id="sentence-transformers/all-MiniLM-L6-v2",
                        filename="model.safetensors", revision=PUBLIC_REVISION,
                        local_dir=str(path))
    if checksum(weights) != PUBLIC_WEIGHT_SHA256:
        raise ValueError("Public MiniLM weights differ from the pinned model. Check the downloaded file.")
    return weights


def public_encoder(root=ROOT):
    ensure_base_weights(root)
    path = Path(root) / "models" / "base_minilm"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True, add_pooling_layer=False).eval()
    return tokenizer, model


def tokenize_documents(tokenizer, texts):
    raw = tokenizer(list(texts), truncation=False, add_special_tokens=False, verbose=False)["input_ids"]
    # Preserve both report opening and closing findings for longer narratives.
    return [tokenizer.build_inputs_with_special_tokens(
        row if len(row) <= MAX_LENGTH-2 else row[:126]+[tokenizer.sep_token_id]+row[-127:]) for row in raw]


def batches(indices, lengths, batch_size, rng=None):
    indices = list(indices)
    if rng is None:
        ordered = sorted(indices, key=lambda i: lengths[i])
        return [ordered[i:i+batch_size] for i in range(0, len(ordered), batch_size)]
    indices = rng.permutation(indices).tolist()
    result = []
    for i in range(0, len(indices), batch_size*8):
        bucket = sorted(indices[i:i+batch_size*8], key=lambda j: lengths[j])
        result.extend(bucket[j:j+batch_size] for j in range(0, len(bucket), batch_size))
    return [result[i] for i in rng.permutation(len(result))]


def input_batch(ids, selected, pad_id, device):
    size = [len(ids[i]) for i in selected]
    width = max(size)
    values = torch.tensor([ids[i]+[pad_id]*(width-len(ids[i])) for i in selected], device=device)
    mask = torch.arange(width, device=device)[None, :] < torch.tensor(size, device=device)[:, None]
    return values, mask


def attention_mask(mask, dtype):
    return (~mask[:, None, None, :]).to(dtype) * torch.finfo(dtype).min


def frozen_prefix(model, inputs, mask):
    values = model.embeddings(input_ids=inputs)
    extended = attention_mask(mask, values.dtype)
    for layer in model.encoder.layer[:-1]:
        values = layer(values, attention_mask=extended)[0]
    return values


class AdaptedSentenceEncoder(torch.nn.Module):
    """Train one final MiniLM block; use normalized masked mean pooling."""
    def __init__(self, base):
        super().__init__()
        self.layer = base.encoder.layer[-1]

    def forward(self, prefix, mask):
        values = self.layer(prefix, attention_mask=attention_mask(mask, prefix.dtype))[0]
        mean = (values * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        return torch.nn.functional.normalize(mean.float(), p=2, dim=1)


class PrefixCache:
    """Transient public-weight cache: no vocabulary/statistics/labels are fitted."""
    def __init__(self, folder, device):
        self.values = np.load(Path(folder) / "prefix.npy", mmap_mode="r")
        self.offsets = np.load(Path(folder) / "offsets.npy")
        self.lengths = np.diff(self.offsets)
        self.device = device

    def batch(self, selected):
        lengths = self.lengths[selected]
        width = int(max(lengths))
        values = np.zeros((len(selected), width, 384), dtype=np.float32)
        for j, i in enumerate(selected):
            values[j, :lengths[j]] = self.values[self.offsets[i]:self.offsets[i+1]]
        mask = np.arange(width)[None, :] < lengths[:, None]
        return torch.from_numpy(values).to(self.device), torch.from_numpy(mask).to(self.device)


def prepare_cache(texts, folder, root=ROOT, device="cpu", batch_size=32):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tokenizer, model = public_encoder(root)
    model.to(device)
    ids = tokenize_documents(tokenizer, texts)
    lengths = [len(row) for row in ids]
    offsets = np.r_[0, np.cumsum(lengths)]
    values = np.lib.format.open_memmap(folder / "prefix.npy", mode="w+", dtype=np.float32,
                                     shape=(int(offsets[-1]), 384))
    with torch.inference_mode():
        for number, selected in enumerate(batches(range(len(ids)), lengths, batch_size)):
            incoming, mask = input_batch(ids, selected, tokenizer.pad_token_id, device)
            hidden = frozen_prefix(model, incoming, mask).float().cpu().numpy()
            for index, vector in zip(selected, hidden):
                values[offsets[index]:offsets[index+1]] = vector[:lengths[index]]
            if number % 30 == 0:
                print("Frozen public-prefix batch", number, flush=True)
    values.flush()
    del values, model
    np.save(folder / "offsets.npy", offsets)
    return PrefixCache(folder, device)


def encoded_cache(encoder, cache, selected, batch_size=32):
    output = np.empty((len(selected), 384), dtype=np.float32)
    position = {int(index): j for j, index in enumerate(selected)}
    encoder.eval()
    with torch.inference_mode():
        for batch in batches(selected, cache.lengths, batch_size):
            result = encoder(*cache.batch(batch)).cpu().numpy()
            output[[position[int(index)] for index in batch]] = result
    return output


def train_minilm(train, validation, root=ROOT, max_epochs=8, patience=2,
                  encoder_lr=2e-5, dropout=.30, weight_decay=.05, batch_size=24):
    root = Path(root)
    folder = root / "models" / "minilm"
    folder.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4 if device == "cpu" else 2)
    seed_everything()
    all_text = pd.concat([train.NARRATIVE, validation.NARRATIVE], ignore_index=True)
    cache = prepare_cache(all_text, root / ".work" / "prefix", root, device)
    _, base = public_encoder(root)
    encoder = AdaptedSentenceEncoder(base).to(device)
    del base
    # This head trains the sentence representation, then LR replaces it.
    head = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(384, len(LABELS))).to(device)
    y = np.array([LABELS.index(label) for label in pd.concat([train.CAUSE, validation.CAUSE])])
    fit, held = np.arange(len(train)), np.arange(len(train), len(all_text))
    weights = class_weights(train.CAUSE, .35)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([weights[label] for label in LABELS],
                                          dtype=torch.float32, device=device), label_smoothing=.05)
    optimizer = torch.optim.AdamW([{"params": encoder.parameters(), "lr": encoder_lr},
                                  {"params": head.parameters(), "lr": 5e-4}], weight_decay=weight_decay)
    rng = np.random.default_rng(SEED)
    history, best_f1, best_loss, stale = [], -np.inf, np.inf, 0
    for epoch in range(1, max_epochs+1):
        started = perf_counter()
        encoder.train()
        head.train()
        total_loss, count = 0., 0
        for number, batch in enumerate(batches(fit, cache.lengths, batch_size, rng)):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(encoder(*cache.batch(batch))), torch.as_tensor(y[batch], device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters())+list(head.parameters()), 1.)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
            count += len(batch)
            if number % 60 == 0:
                print("MiniLM epoch", epoch, "batch", number, flush=True)
        matrix = encoded_cache(encoder, cache, held)
        head.eval()
        with torch.inference_mode():
            probability = head(torch.from_numpy(matrix).to(device)).softmax(dim=1).cpu().numpy()
        predicted = np.asarray(LABELS)[probability.argmax(axis=1)]
        metric = scores(validation.CAUSE, predicted)
        val_loss = float(log_loss(validation.CAUSE, probability, labels=LABELS))
        row = {"epoch": epoch, "train_loss": total_loss/count,
               "validation_accuracy": metric["accuracy"], "validation_macro_f1": metric["macro_f1"],
               "validation_log_loss": val_loss, "seconds": perf_counter()-started}
        history.append(row)
        print("MiniLM epoch result", json.dumps(row), flush=True)
        improved = metric["macro_f1"] > best_f1 + .001
        tied_better_loss = abs(metric["macro_f1"]-best_f1) <= .001 and val_loss < best_loss
        if improved or tied_better_loss:
            best_f1, best_loss, stale = metric["macro_f1"], val_loss, 0
            best_epoch = epoch
            save_file({k: v.detach().cpu().contiguous() for k, v in encoder.state_dict().items()},
                      folder / "last_layer.safetensors")
        else:
            stale += 1
        pd.DataFrame(history).to_csv(root / "results" / "training_history.csv", index=False)
        if stale >= patience:
            break
    encoder.load_state_dict(load_file(folder / "last_layer.safetensors"))
    fit_matrix, val_matrix = encoded_cache(encoder, cache, fit), encoded_cache(encoder, cache, held)
    table, chosen = train_semantic_classifier(fit_matrix, val_matrix, train.CAUSE, validation.CAUSE, root)
    config = {"candidate": chosen, "C": float(table.set_index("candidate").loc[chosen, "C"]),
              "trained_layers": 1, "pooling": "masked_mean_l2", "max_length": MAX_LENGTH,
              "best_epoch": best_epoch, "max_epochs": max_epochs, "patience": patience,
              "encoder_lr": encoder_lr, "head_lr": 5e-4, "dropout": dropout,
              "weight_decay": weight_decay, "label_smoothing": .05, "class_weight_exponent": .35,
              "batch_size": batch_size, "device": device}
    return table, config, fit_matrix, val_matrix


def train_semantic_classifier(train_features, validation_features, train_labels, validation_labels, root=ROOT):
    folder = Path(root) / "models" / "minilm"
    weights = class_weights(train_labels, .35)
    # Every scaler and LR head is trained on Train only.
    rows, models = [], {}
    for c in (.001, .003, .01, .03):
        name = f"minilm_C{c}"
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight=weights,
                              max_iter=2500, random_state=SEED))
        with threadpool_limits(1):
            model.fit(train_features, train_labels)
            fit_score = scores(train_labels, model.predict(train_features))
            val_score = scores(validation_labels, model.predict(validation_features))
        rows.append({"method": "MiniLM", "candidate": name, "C": c,
                     "train_accuracy": fit_score["accuracy"], "train_macro_f1": fit_score["macro_f1"],
                     "validation_accuracy": val_score["accuracy"], "validation_macro_f1": val_score["macro_f1"],
                     "gap_accuracy": fit_score["accuracy"]-val_score["accuracy"],
                     "gap_macro_f1": fit_score["macro_f1"]-val_score["macro_f1"]})
        models[name] = model
    table = pd.DataFrame(rows)
    chosen = choose_candidate(table)
    joblib.dump(models[chosen], folder / "classifier.joblib", compress=3)
    return table, chosen


def embed_new(texts, root=ROOT):
    root = Path(root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4 if device == "cpu" else 2)
    tokenizer, base = public_encoder(root)
    base.to(device).eval()
    encoder = AdaptedSentenceEncoder(base).to(device)
    encoder.load_state_dict(load_file(root / "models/minilm/last_layer.safetensors"))
    encoder.eval()
    ids = tokenize_documents(tokenizer, texts)
    lengths = [len(row) for row in ids]
    matrix = np.empty((len(ids), 384), dtype=np.float32)
    with torch.inference_mode():
        for batch in batches(range(len(ids)), lengths, 32):
            incoming, mask = input_batch(ids, batch, tokenizer.pad_token_id, device)
            matrix[batch] = encoder(frozen_prefix(base, incoming, mask), mask).cpu().numpy()
    return matrix


def predict(texts, method="tfidf", root=ROOT):
    text = [texts] if isinstance(texts, str) else list(texts)
    if not text or any(not isinstance(t, str) or not t.strip() for t in text):
        raise ValueError("Please enter a non-empty English pipeline incident narrative.")
    root = Path(root)
    if method == "tfidf":
        model = joblib.load(root / "models/tfidf/model.joblib")
        features = text
    elif method == "minilm":
        model = joblib.load(root / "models/minilm/classifier.joblib")
        features = embed_new(text, root)
    else:
        raise ValueError("Choose tfidf or minilm.")
    with threadpool_limits(1):
        probabilities = model.predict_proba(features)
    assert tuple(model.classes_) == LABELS
    return [{"label": LABELS[int(row.argmax())],
             "scores": {label: float(value) for label, value in zip(LABELS, row)}} for row in probabilities]


def try_it(text, method="tfidf", root=ROOT):
    try:
        return predict(text, method, root)[0]
    except ValueError as error:
        return {"message": str(error)}


def append_evaluation(frame, method, split, prediction, metrics, classes, predictions):
    labels = [row["label"] for row in prediction]
    metrics.append({"method": method, "split": split, "n": len(frame), **scores(frame.CAUSE, labels)})
    report = classification_report(frame.CAUSE, labels, labels=LABELS, output_dict=True, zero_division=0)
    for label in LABELS:
        classes.append({"method": method, "split": split, "cause": label, **report[label]})
    for record, output in zip(frame.to_dict("records"), prediction):
        predictions.append({"method": method, "split": split, "REPORT_NUMBER": record["REPORT_NUMBER"],
                            "GROUP_ID": record["GROUP_ID"], "actual": record["CAUSE"],
                            "predicted": output["label"],
                            **{f"score_{i}": output["scores"][label] for i, label in enumerate(LABELS)}})


def output_rows(probability):
    return [{"label": LABELS[int(row.argmax())], "scores": dict(zip(LABELS, map(float, row)))}
            for row in probability]


def train_project(root=ROOT, max_epochs=8):
    root = Path(root)
    seed_everything()
    (root / "results").mkdir(exist_ok=True)
    train, validation = read_data("train", root), read_data("validation", root)
    check_boundaries(train, validation)
    started = perf_counter()
    tfidf_search, tfidf_config = train_tfidf(train, validation, root)
    semantic_search, semantic_config, x, v = train_minilm(train, validation, root, max_epochs=max_epochs)
    return export_run(train, validation, tfidf_search, tfidf_config, semantic_search, semantic_config, x, v, root, perf_counter()-started)


def export_run(train, validation, tfidf_search, tfidf_config, semantic_search, semantic_config, x, v, root=ROOT, elapsed=0.):
    root = Path(root)
    pd.concat([tfidf_search, semantic_search], ignore_index=True).to_csv(root / "results/validation_search.csv", index=False)
    metrics, classes, predictions = [], [], []
    model = joblib.load(root / "models/minilm/classifier.joblib")
    for split, frame, matrix in (("train", train, x), ("validation", validation, v)):
        append_evaluation(frame, "TF-IDF", split, predict(frame.NARRATIVE.tolist(), "tfidf", root), metrics, classes, predictions)
        with threadpool_limits(1):
            semantic_prediction = output_rows(model.predict_proba(matrix))
        append_evaluation(frame, "MiniLM", split, semantic_prediction, metrics, classes, predictions)
    pd.DataFrame(metrics).to_csv(root / "results/metrics.csv", index=False)
    pd.DataFrame(classes).to_csv(root / "results/class_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(root / "results/predictions.csv", index=False)
    files = ["models/tfidf/model.joblib", "models/minilm/classifier.joblib", "models/minilm/last_layer.safetensors",
             "models/base_minilm/model.safetensors", "models/base_minilm/config.json", "models/base_minilm/tokenizer.json",
             "pipeline.py", "data/train.csv", "data/validation.csv"]
    write_json(root / "results/run_info.json", {
        "question": QUESTION, "seed": SEED, "tfidf": tfidf_config, "minilm": semantic_config,
        "selection_rule": "Within .005 of best validation Macro F1 and .02 of its accuracy, choose the smallest nonnegative train-validation Macro-F1 gap; practical heuristic, not equivalence testing",
        "label_order": list(LABELS), "seconds": elapsed,
        "versions": {name: importlib.metadata.version(name) for name in
                     ("numpy", "pandas", "scikit-learn", "torch", "transformers", "safetensors", "joblib")},
        "sha256": {file: checksum(root / file) for file in files},
        "test_scored": False, "test_status": "Not opened during training or model selection",
        "data_history": "Train/Validation and historical Test have prior project exposure; new implementation does not reset that history",
    })
    print("Training complete; models and settings frozen before Test.", flush=True)
    return pd.DataFrame(metrics)


def evaluate_test(root=ROOT):
    root = Path(root)
    receipt = json.loads((root / "results/run_info.json").read_text())
    for file, digest in receipt["sha256"].items():
        if checksum(root / file) != digest:
            raise ValueError(f"Frozen training artifact changed: {file}")
    test = read_data("test", root)
    check_boundaries(read_data("train", root), read_data("validation", root), test)
    tables = {name: pd.read_csv(root / f"results/{name}.csv", dtype={"REPORT_NUMBER": str, "GROUP_ID": str})
              for name in ("metrics", "class_metrics", "predictions")}
    metrics, classes, predictions = [], [], []
    for method, key in (("TF-IDF", "tfidf"), ("MiniLM", "minilm")):
        append_evaluation(test, method, "historical_test", predict(test.NARRATIVE.tolist(), key, root), metrics, classes, predictions)
    for name, rows in (("metrics", metrics), ("class_metrics", classes), ("predictions", predictions)):
        previous = tables[name]
        previous = previous[previous.split != "historical_test"]
        pd.concat([previous, pd.DataFrame(rows)], ignore_index=True).to_csv(root / f"results/{name}.csv", index=False)
    receipt.update({"test_scored": True, "test_rows": len(test), "test_sha256": checksum(root / "data/test.csv"),
                    "test_status": "Recovered historical Test, previously exposed in the project; descriptive final scoring for this frozen run, not independent new-cohort evidence"})
    write_json(root / "results/run_info.json", receipt)
    return pd.DataFrame(metrics)


TECH_TERMS = ("pipe", "pipeline", "leak", "pressure", "failure", "pump", "valve", "corrosion",
              "crack", "weld", "excavation", "rupture", "seal", "equipment", "coating", "flange")


def overlap_analysis(root=ROOT):
    root = Path(root)
    train = read_data("train", root)
    train_matrix = np.column_stack([train.NARRATIVE.str.contains(r"\b"+term+r"s?\b", case=False)
                                    for term in TECH_TERMS])
    support = np.stack([train_matrix[train.CAUSE.to_numpy() == label].sum(axis=0) for label in LABELS])
    shared = np.asarray(TECH_TERMS)[(support >= 2).sum(axis=0) >= 3]
    pred = pd.read_csv(root / "results/predictions.csv", dtype={"REPORT_NUMBER": str})
    records = []
    for split, file in (("validation", "validation"), ("historical_test", "test")):
        frame = read_data(file, root)
        count = sum(frame.NARRATIVE.str.contains(r"\b"+term+r"s?\b", case=False).astype(int) for term in shared)
        membership = pd.Series((count >= 3).to_numpy(), index=frame.REPORT_NUMBER)
        for method, group in pred[pred.split == split].groupby("method"):
            group = group.copy()
            group["overlap"] = group.REPORT_NUMBER.map(membership)
            for flag, part in group.groupby("overlap"):
                records.append({"method": method, "split": split, "overlap": bool(flag), "n": len(part),
                                **scores(part.actual, part.predicted)})
    result = pd.DataFrame(records)
    result.to_csv(root / "results/overlap_metrics.csv", index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "test", "overlap", "predict"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--method", choices=["tfidf", "minilm"], default="tfidf")
    parser.add_argument("--text", default="")
    args = parser.parse_args()
    if args.action == "train":
        print(train_project(max_epochs=args.epochs).to_string(index=False))
    elif args.action == "test":
        print(evaluate_test().to_string(index=False))
    elif args.action == "overlap":
        print(overlap_analysis().to_string(index=False))
    else:
        print(json.dumps(try_it(args.text, args.method), indent=2))
