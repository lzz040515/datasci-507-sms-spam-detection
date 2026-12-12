"""Train and evaluate two SMS classifiers on one grouped holdout."""

import argparse
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO, TextIOWrapper
import json
import os
from pathlib import Path
import platform
import re
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits


DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms%2Bspam%2Bcollection.zip"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SEED = 507
PRECISION_TARGET = 0.95
METHODS = ("Majority", "Character TF-IDF", "MiniLM")


def read_data(archive):
    with ZipFile(archive) as zipped:
        raw = zipped.read("SMSSpamCollection")
    records = []
    empty_lines = 0
    for number, line in enumerate(TextIOWrapper(BytesIO(raw), encoding="utf-8"), 1):
        line = line.rstrip("\r\n")
        if not line:
            empty_lines += 1
            continue
        label, separator, message = line.partition("\t")
        if not separator or label not in {"ham", "spam"}:
            raise ValueError(f"Invalid record on source line {number}")
        records.append((label, message))

    rows = pd.DataFrame(records, columns=["label", "message"])
    blank = rows.message.str.strip().eq("")
    clean = rows.loc[~blank].drop_duplicates().reset_index(drop=True)
    clean["group"] = clean.message.str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()
    conflicts = int(clean.groupby("group").label.nunique().gt(1).sum())
    if conflicts:
        raise ValueError(f"Inspect {conflicts} normalized groups with conflicting labels before splitting")
    clean["target"] = clean.label.eq("spam").astype(int)
    audit = {
        "source_sha256": sha256(raw).hexdigest(),
        "raw_rows": len(rows),
        "raw_labels": rows.label.value_counts().to_dict(),
        "empty_physical_lines": empty_lines,
        "blank_messages": int(blank.sum()),
        "exact_duplicate_rows_beyond_first": int(rows.duplicated().sum()),
        "clean_rows": len(clean),
        "clean_labels": clean.label.value_counts().to_dict(),
        "normalized_groups": int(clean.group.nunique()),
        "conflicting_normalized_groups": conflicts,
    }
    return clean, audit


def split_data(rows):
    groups = rows.drop_duplicates("group")[["group", "target"]]
    train, holdout = train_test_split(groups, test_size=0.4, stratify=groups.target, random_state=SEED)
    validation, test = train_test_split(holdout, test_size=0.5, stratify=holdout.target, random_state=SEED)
    partitions = {
        name: rows.index[rows.group.isin(part.group)].to_numpy()
        for name, part in zip(("train", "validation", "test"), (train, validation, test), strict=True)
    }
    assigned = np.concatenate(list(partitions.values()))
    if not np.array_equal(np.sort(assigned), rows.index.to_numpy()):
        raise RuntimeError("Partitions must contain each row once")
    group_counts = sum(rows.loc[ids, "group"].nunique() for ids in partitions.values())
    if group_counts != rows.group.nunique():
        raise RuntimeError("A normalized text group crossed partitions")
    return partitions


class MiniLM:
    def __init__(self, model_dir):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if model_dir is None:
            from huggingface_hub import hf_hub_download

            def model_file(name):
                return Path(hf_hub_download(MODEL, name, revision=REVISION))
        else:
            def model_file(name):
                return model_dir / name

        self.tokenizer = Tokenizer.from_file(str(model_file("tokenizer.json")))
        config = json.loads(model_file("sentence_bert_config.json").read_text(encoding="utf-8"))
        self.tokenizer.enable_truncation(max_length=config["max_seq_length"])
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_file("onnx/model.onnx")), options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {entry.name for entry in self.session.get_inputs()}

    def encode(self, messages, batch_size=64):
        vectors = []
        for start in range(0, len(messages), batch_size):
            batch = self.tokenizer.encode_batch([text.strip() for text in messages[start:start + batch_size]])
            inputs = {
                "input_ids": np.asarray([entry.ids for entry in batch], dtype=np.int64),
                "attention_mask": np.asarray([entry.attention_mask for entry in batch], dtype=np.int64),
                "token_type_ids": np.asarray([entry.type_ids for entry in batch], dtype=np.int64),
            }
            (tokens,) = self.session.run(["last_hidden_state"], {key: inputs[key] for key in self.inputs})
            mask = inputs["attention_mask"][..., None]
            pooled = (tokens * mask).sum(axis=1) / mask.sum(axis=1)
            vectors.append((pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype(np.float32))
        return np.concatenate(vectors)


def select_threshold(target, score):
    precision, recall, thresholds = precision_recall_curve(target, score)
    eligible = np.flatnonzero((precision[:-1] >= PRECISION_TARGET) & (recall[:-1] > 0))
    if not eligible.size:
        return 0.5, False
    best = max(eligible, key=lambda i: (recall[i], precision[i], thresholds[i]))
    return float(thresholds[best]), True


def measure(target, score, threshold):
    tn, fp, fn, tp = map(int, confusion_matrix(target, score >= threshold, labels=[0, 1]).ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    return {
        "threshold": threshold, "precision": precision, "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn), "accuracy": (tn + tp) / len(target),
        "average_precision": float(average_precision_score(target, score)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def latency(predict, messages):
    for message in messages[:10]:
        predict([message])
    durations = []
    for message in messages:
        start = perf_counter()
        predict([message])
        durations.append((perf_counter() - start) * 1_000)
    return {"messages": len(durations), "median_ms": float(np.median(durations)),
            "p95_ms": float(np.percentile(durations, 95))}


def error_counts(messages, target, predictions):
    text = pd.Series(messages, dtype="string")
    slices = {
        "all": np.ones(len(text), dtype=bool),
        "up_to_40_characters": text.str.len().le(40).to_numpy(dtype=bool),
        "numeric_run_5plus": text.str.contains(r"\d{5,}").to_numpy(dtype=bool),
        "link_like_text": text.str.contains(r"(?i)https?://|www\.").to_numpy(dtype=bool),
    }
    result = {}
    for name, mask in slices.items():
        item = {"ham": int((mask & (target == 0)).sum()), "spam": int((mask & (target == 1)).sum())}
        for model, predicted in predictions.items():
            item[model] = {"fp": int((mask & (target == 0) & predicted).sum()),
                           "fn": int((mask & (target == 1) & ~predicted).sum())}
        result[name] = item
    if len(predictions) == 2:
        character, minilm = predictions.values()
        result["paired_errors"] = {
            label: {"both_wrong": int((mask & (character != target) & (minilm != target)).sum()),
                    "character_only_wrong": int((mask & (character != target) & (minilm == target)).sum()),
                    "minilm_only_wrong": int((mask & (character == target) & (minilm != target)).sum())}
            for label, mask in (("ham", target == 0), ("spam", target == 1))
        }
    return result


def save_figures(output, target, scores, results):
    colors = ("#17669a", "#91412c")
    # Export at final print size so figure lettering stays at 8 pt in IEEEtran.
    figure_width = 3.35
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(figure_width, 2.15), layout="constrained")
    ax.axhline(target.mean(), color="0.45", linestyle=":", label="Spam prevalence")
    for (name, score), color, style in zip(scores.items(), colors, ("-", "--")):
        precision, recall, _ = precision_recall_curve(target, score)
        ax.step(recall, precision, where="post", label=name, color=color, linestyle=style)
        point = results[name]["selected_test"]
        ax.plot(point["recall"], point["precision"], "o", color=color, markersize=4)
    ax.set(xlabel="Spam recall", ylabel="Spam precision", xlim=(0, 1.02), ylim=(0, 1.04))
    ax.legend(loc="center left", frameon=False)
    fig.savefig(output / "precision_recall.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(scores), squeeze=False, figsize=(figure_width, 1.85), layout="constrained")
    for ax, name, color in zip(axes[0], scores, colors):
        values = results[name]["selected_test"]
        counts = np.array([[values["tn"], values["fp"]], [values["fn"], values["tp"]]])
        ax.imshow(counts / counts.sum(axis=1, keepdims=True), cmap="Greys", vmin=0, vmax=1)
        for actual, predicted in np.ndindex(counts.shape):
            shade = "white" if counts[actual, predicted] / counts[actual].sum() > 0.55 else "black"
            ax.text(predicted, actual, str(counts[actual, predicted]), ha="center", va="center", color=shade)
        ax.set(title=name, xticks=[0, 1], yticks=[0, 1], xticklabels=["Ham", "Spam"],
               yticklabels=["Ham", "Spam"], xlabel="Predicted")
        ax.title.set_color(color)
    axes[0, 0].set_ylabel("Actual")
    fig.savefig(output / "confusion_matrices.pdf")
    plt.close(fig)


def run(archive, model_dir, output, cache_embeddings, baseline_only):
    rows, audit = read_data(archive)
    split = split_data(rows)
    train, validation, test = (split[name] for name in ("train", "validation", "test"))
    messages = rows.message.tolist()
    target = rows.target.to_numpy()
    test_messages = rows.loc[test, "message"].tolist()
    timing_messages = [test_messages[i] for i in np.random.default_rng(SEED).permutation(len(test))[:200]]
    results = {METHODS[0]: {"default_test": measure(target[test], np.zeros(len(test)), 0.5)}}

    start = perf_counter()
    tfidf = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
                          LogisticRegression(solver="lbfgs", C=1.0, max_iter=1_000))
    tfidf.fit(rows.loc[train, "message"], target[train])
    tfidf_seconds = perf_counter() - start
    validation_scores = {METHODS[1]: tfidf.predict_proba(rows.loc[validation, "message"])[:, 1]}
    predictors = {METHODS[1]: lambda batch: tfidf.predict_proba(batch)[:, 1]}
    test_scores = {METHODS[1]: predictors[METHODS[1]](test_messages)}
    resources = {METHODS[1]: {"fit_seconds": tfidf_seconds,
                             "features": len(tfidf[0].vocabulary_)}}
    print("Character TF-IDF trained", flush=True)

    if not baseline_only:
        encoder = MiniLM(model_dir)
        start = perf_counter()
        cache = None
        if cache_embeddings:
            cache_key = {"dataset": audit["source_sha256"], "revision": REVISION,
                         "code": sha256(Path(__file__).read_bytes()).hexdigest()}
            cache = output / ("embeddings-" + sha256(json.dumps(cache_key).encode()).hexdigest()[:16] + ".npy")
        cache_hit = cache is not None and cache.is_file()
        vectors = np.load(cache, allow_pickle=False) if cache_hit else encoder.encode(messages)
        if vectors.shape != (len(rows), 384) or not np.isfinite(vectors).all():
            raise ValueError("Unexpected MiniLM embedding array")
        encode_seconds = perf_counter() - start
        if cache is not None and not cache_hit:
            with cache.with_suffix(".tmp").open("wb") as handle:
                np.save(handle, vectors, allow_pickle=False)
            cache.with_suffix(".tmp").replace(cache)
        print(f"MiniLM features ready in {encode_seconds:.1f} seconds", flush=True)

        start = perf_counter()
        dense = LogisticRegression(solver="lbfgs", C=1.0, max_iter=1_000).fit(vectors[train], target[train])
        fit_seconds = perf_counter() - start
        validation_scores[METHODS[2]] = dense.predict_proba(vectors[validation])[:, 1]
        test_scores[METHODS[2]] = dense.predict_proba(vectors[test])[:, 1]
        predictors[METHODS[2]] = lambda batch: dense.predict_proba(encoder.encode(batch))[:, 1]
        resources[METHODS[2]] = {"fit_seconds": fit_seconds, "features": vectors.shape[1],
                                 "feature_seconds": encode_seconds, "cache_hit": cache_hit,
                                 "feature_array_bytes": vectors.nbytes}

    predictions = {}
    for name, validation_score in validation_scores.items():
        threshold, feasible = select_threshold(target[validation], validation_score)
        score = test_scores[name]
        predictions[name] = score >= threshold
        results[name] = {"precision_target_feasible": feasible,
                         "selected_validation": measure(target[validation], validation_score, threshold),
                         "selected_test": measure(target[test], score, threshold),
                         "default_test": measure(target[test], score, 0.5),
                         "latency": latency(predictors[name], timing_messages), "resources": resources[name]}
    save_figures(output, target[test], test_scores, results)

    summary = {
        "data": audit, "seed": SEED, "validation_precision_target": PRECISION_TARGET,
        "splits": {name: {"rows": len(ids), "spam": int(target[ids].sum()),
                          "groups": int(rows.loc[ids, "group"].nunique())} for name, ids in split.items()},
        "methods": results, "error_counts": error_counts(test_messages, target[test], predictions),
        "environment": {"platform": platform.platform(), "cpu": platform.processor(), "threads": 1,
                        "python": platform.python_version(), "model_revision": REVISION,
                        "packages": {name: version(name) for name in (
                            "numpy", "pandas", "scikit-learn", "matplotlib", "onnxruntime", "tokenizers")}},
    }
    (output / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output / 'results.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Path to an existing UCI ZIP; defaults to downloading it")
    parser.add_argument("--model-dir", type=Path, help="Local directory containing the pinned MiniLM model files")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--cache-embeddings", action="store_true")
    parser.add_argument("--baseline-only", action="store_true", help="Run a quick character baseline without MiniLM")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.archive
    if archive is None:
        archive = BytesIO()
        with urlopen(DATA_URL, timeout=30) as response:
            archive.write(response.read())
        archive.seek(0)
    with threadpool_limits(limits=1):
        run(archive, args.model_dir, args.output, args.cache_embeddings, args.baseline_only)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
