# Generative AI assistance

OpenAI Codex assisted with planning, writing the experiment and its documentation, reviewing the data split and threshold logic, organizing the measured results, and drafting the report. The checkpoint used for classification is a frozen text encoder. All spam predictions were computed by the local Python evaluation pipeline.

The project followed the proposal's plan for AI-supported data preparation and review. The data audit checked missing text and duplicate label/text pairs. The split check verified row coverage and disjoint normalized-text groups. Model metrics came from the local UCI dataset and test predictions. Error summaries use counts and simple text patterns and omit message contents.

The relevant requests in this project chat were to use AI for help organizing and checking data, to record the audited row, blank-text and duplicate counts in the proposal, and to start the final project from the revised proposal. The resulting code uses a pinned public ONNX export for CPU inference, and the report discloses the scope of the AI assistance.
