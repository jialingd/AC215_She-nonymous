# notebooks/

Interactive notebooks for the **data-scientist** part of the workflow (exploration and experiments).
Production code lives in the containers under `src/`; notebooks only read data and never write
pipeline outputs.

| Notebook | What it covers |
|---|---|
| [`eda.ipynb`](eda.ipynb) | exploratory data analysis of the **real** pipeline data: what ingestion collected per source, schema and missing values, what preprocessing rejected and why, text length vs RAG chunk size, HN popularity tiers and the AI/ML filter rules, volume over time and the weekday cycle, authors and link types, vocabulary vs `extra_stopwords`, topics and their daily series, the LSTM vs baseline backtest, Google Trends (once collected), and takeaways for the pipeline |

There is no synthetic data: the notebook reads `data/raw/`, `data/processed/`, `data/warehouse/`,
`data/topics/` and `data/trends/`, so **run the pipeline first** (`just run` or `just pipeline`). Each
section checks that its input exists and prints a hint otherwise. Sections for arXiv, Hugging Face and
Google Trends fill in automatically once those collectors write data.

After a pipeline run, execute all cells and commit the notebook **with its outputs**, so the figures and
tables are visible on GitHub without running it.

## Run it

```bash
just notebook
# or
cd notebooks && uv run --with jupyterlab --with pandas --with pyarrow --with matplotlib \
  --with scikit-learn --with pyyaml jupyter lab eda.ipynb
```

The data lives in the shared bucket: on a laptop run `just gcs-pull` first (copies `DATA_BUCKET` into `data/`),
or run Jupyter on the VM through the SSH tunnel.
