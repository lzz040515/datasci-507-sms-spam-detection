# Comparing Features for SMS Spam Detection

DATASCI 507 final project. An all-ham reference, a character TF-IDF classifier, and a frozen MiniLM classifier are evaluated on a shared holdout from the public [UCI SMS Spam Collection](https://doi.org/10.24432/C5CC84). Both trained models use L2-regularized logistic regression. The project measures spam detection, classification errors, and single-message CPU latency.

[Read the final IEEE conference report (PDF).](report/report.pdf)

## Reproduce the experiment

Use Python 3.12. Run these commands from the repository root. The first full run downloads the UCI ZIP and the pinned Hugging Face ONNX checkpoint and tokenizer. CPU inference runs locally and can take several minutes.

```sh
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in a POSIX shell, then run:

```sh
python -m pip install -r requirements.txt
python experiment.py --cache-embeddings
```

Use `--archive PATH` for a local copy of the original UCI ZIP. Use `--model-dir PATH` for a local copy of `tokenizer.json`, `sentence_bert_config.json`, and `onnx/model.onnx` from Hugging Face revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The `--baseline-only --output baseline-results` option runs the character model without downloading the encoder and keeps its output separate.

## Evaluation protocol

- Remove whitespace-only messages and exact `(label, raw text)` repeats beyond the first. Assign case-folded, whitespace-normalized text groups to an approximately 60/20/20 stratified train/validation/test split (seed 507). The script checks partition coverage and group disjointness.
- Fit the TF-IDF vocabulary and both classifier heads on training rows. MiniLM remains frozen. The encoder uses masked mean pooling and L2 normalization. The local embedding cache is optional.
- Select the threshold with the highest validation spam recall among operating points with at least 95% precision and a positive alert count. Break ties by higher precision, then higher threshold. Use 0.5 if the requirement is infeasible. Test scores never select the threshold.
- Report precision, recall, F1, accuracy, average precision, and confusion counts. Report metrics at both the selected threshold and 0.5. Latency includes feature extraction and scoring after warmup for the same 200 held-out messages, one message at a time, on one CPU thread. Timing varies across runs and hosts.

`results/results.json` contains the audit, split counts, metrics, timing, environment, and aggregate error counts. `results/precision_recall.pdf` and `results/confusion_matrices.pdf` contain the test figures. The published figures use Times New Roman at 8 pt. Install Times New Roman to reproduce their typography. When it is unavailable, Matplotlib uses an installed serif fallback. See `report/` for the IEEE conference report and its LaTeX source. Build the source from `report/` with `pdflatex report.tex` twice using a TeX distribution with IEEEtran installed.

## Sources and assistance

- [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms%2Bspam%2Bcollection) by Tiago Almeida and José María Gómez Hidalgo, distributed by UCI under CC BY 4.0. The experiment records the SHA-256 of the text file inside the ZIP. The repo contains aggregate results only.
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache 2.0. The model files are fetched separately.
- The [AI use disclosure](AI_USE.md) explains where Codex helped with implementation, data checks, and report writing, and how the experiment produced the results.
