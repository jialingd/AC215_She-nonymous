# notebooks/

Interactive notebooks for the **data-scientist** part of the workflow (exploration and experiments).
Production code lives in the containers under `services/`; notebooks only read data and never write
pipeline outputs.

| Notebook | What it covers |
|---|---|
| [`eda.ipynb`](eda.ipynb) | exploratory data analysis: schema and coverage, data quality (duplicates, length, language), text length vs RAG chunk size, topic volume over time, popularity vs growth baselines, author and community signals, engagement, c-TF-IDF keywords and stop words, embedding separability (KMeans vs ground truth), and takeaways for the pipeline |

The notebook is committed **with its outputs**, so the figures and tables are visible on GitHub without
running it. By default it uses the synthetic sample in `data/sample/` (HN, arXiv, Kaggle, Hugging Face, Google Trends). After a pipeline run, Section 11
also profiles the real cleaned warehouse (`data/warehouse/posts.parquet`).

## Run it

```bash
just notebook
# or
cd notebooks && uv run --with jupyterlab --with pandas --with pyarrow --with matplotlib \
  --with scikit-learn --with langdetect --with pyyaml jupyter lab eda.ipynb
```

It also runs on Colab: upload the repo's `data/sample/` and `configs/` folders next to the notebook.
