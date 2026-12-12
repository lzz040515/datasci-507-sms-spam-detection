# Generative AI assistance

OpenAI Codex was used as a coding and writing assistant during project development.

- Drafting the Python experiment, README, and initial report text.
- Helping check the UCI dataset for blank messages, unexpected labels, and repeated label/text pairs.
- Reviewing whether normalized message groups stayed in a single partition and whether score thresholds were selected using only validation data.
- Organizing the measured results and aggregate error patterns for the report.

The project requests focused on organizing and checking the data, documenting the audited row, blank-text, and duplicate counts, and carrying out the revised proposal. The Python experiment loads the public UCI data, applies the TF-IDF and frozen MiniLM pipelines, and generates the predictions, metrics, and figures. The report's quantitative results come from those runs. The repository includes aggregate error counts and the steps to reproduce the analysis.
