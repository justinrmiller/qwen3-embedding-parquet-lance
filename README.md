Qwen3 Embedding → Parquet & Lance
----

This repository contains a lightweight pipeline to compute dense embeddings for Wikipedia (or other text) using the Qwen3 embedding model and save them to Parquet and/or Lance format. The output is suitable for offline storage and ingestion into vector databases or search indices. Lance format includes built-in vector indexing for efficient similarity search.

Overview
--------

- Entry point: `main.py` — processes a dataset, computes embeddings, and writes to Parquet and/or Lance format.
- Default model: `Qwen/Qwen3-Embedding-0.6B` (Hugging Face).
- Default dataset: `wikimedia/wikipedia` with config `20231101.en`.
- Output formats:
  - **Parquet**: Files containing `id`, `title`, `text`, and `embedding` columns.
  - **Lance**: Columnar format with automatic vector indexing on embeddings for fast similarity search.

Key features
------------

- Multiple output formats: Parquet, Lance, or both (configurable with `--output-format`).
- **Lance format** includes automatic vector indexing (IVF-PQ) on embeddings for efficient similarity search.
- Streaming dataset support to reduce memory usage.
- Batch processing with configurable `--batch-size`.
- Chunked output (`--chunk-size`) to keep files manageable.
- Auto device detection: CUDA → MPS → CPU (can be overridden with `--device`).
- Optional instruction prefixing (`--add-instruction`) to improve semantic alignment for some use cases.

Requirements
------------

This project uses the repository lockfile `uv.lock` to pin dependencies. The lockfile requires Python >= 3.13 (see `uv.lock`).

Install dependencies using `uv` and the lockfile (example commands — use the one appropriate for your `uv` version):

```bash
# Sync the environment from the lockfile
uv sync
```

Note: If you want to run on Apple Silicon (MPS) or CUDA, ensure you have a PyTorch build compatible with your hardware (installable via `uv` if the lockfile contains a prebuilt wheel for your platform).

Quick start
-----------

Run a small smoke test and write outputs to `./output/test`:

```bash
uv run python main.py --output-dir ./output/test --max-samples 200 --batch-size 4 --chunk-size 50
```

Common CLI options
------------------

- `--output-dir` (required): Directory for output files.
- `--output-format`: Output format - `parquet` (default), `lance`, or `both`.
- `--dataset-name`: Hugging Face dataset (default `wikimedia/wikipedia`).
- `--dataset-config`: Dataset configuration (default `20231101.en`).
- `--max-samples`: Limit the number of samples (useful for testing).
- `--batch-size`: Number of samples per model forward pass (default 1).
- `--chunk-size`: Number of processed samples per output file/batch (default 100).
- `--max-length`: Tokenizer truncation length (default 4096).
- `--add-instruction`: Prepend an instruction to each text.
- `--use-flash-attention`: Try to enable flash attention on CUDA (and use float16 weights).
- `--streaming`: Load dataset in streaming mode to reduce memory footprint (default true).
- `--device`: Force device (e.g. `cuda`, `mps`, `cpu`).

Output format
-------------

### Parquet format

Parquet files are written to `--output-dir` with names like:

```
wikipedia_embeddings_chunk_0000.parquet
wikipedia_embeddings_chunk_0001.parquet
```

Each file contains rows with the following columns:

- `id`: Document id (string or numeric).
- `title`: Document title (string; may be empty).
- `text`: Original input text used for the embedding.
- `embedding`: Array / list of floats containing the L2-normalized vector.

These files can be read with pandas and imported into vector stores that accept ndarray-like fields.

### Lance format

When using `--output-format lance` or `--output-format both`, data is written to a Lance database in `--output-dir`. Lance provides:

- **Columnar storage** optimized for analytical queries
- **Automatic vector indexing** on the `embedding` column using IVF-PQ (Inverted File Index with Product Quantization)
- **Fast similarity search** with configurable distance metrics (cosine, L2, dot product)
- **Incremental updates** - data is appended to a single table named `wikipedia_embeddings`

The Lance database contains a single table with the same schema as Parquet files. Vector indices are created automatically when the table reaches 256+ rows (configurable).

To query the Lance database:

```python
import lancedb

db = lancedb.connect("./output/lance")
table = db.open_table("wikipedia_embeddings")

# Perform similarity search
results = table.search(query_vector).limit(10).to_pandas()
```

Examples
--------

CPU quick run with Parquet output (good for development):

```bash
uv run python main.py --output-dir ./output/dev --max-samples 500 --batch-size 2 --chunk-size 100 --device cpu
```

Lance format with vector indexing:

```bash
uv run python main.py --output-dir ./output/lance --output-format lance --max-samples 1000 --batch-size 4
```

Both Parquet and Lance formats:

```bash
uv run python main.py --output-dir ./output/both --output-format both --max-samples 500 --batch-size 2
```

macOS (MPS) run:

```bash
uv run python main.py --output-dir ./output/mps --max-samples 200 --device mps --output-format lance
```

GPU/CUDA with flash attention and Lance output:

```bash
uv run python main.py --output-dir ./output/gpu --max-samples 1000 --use-flash-attention --device cuda --output-format lance
```

Troubleshooting and tips
------------------------

- Model download: The model is fetched from Hugging Face on first run. Expect a sizable download.
- Out of memory: Lower `--batch-size` and `--chunk-size`, or run in streaming mode.
- Float16 / Flash attention: Only enable `--use-flash-attention` if running on a CUDA GPU with the required CUDA and library support.
- Parquet engine: The code uses `pyarrow` to write Parquet files. If you prefer `fastparquet`, modify the `_save_chunk` method in `main.py`.
- Logs: See `wikipedia_embedding.log` for detailed run information and errors.

Development
-----------

- Add tests: Use `--max-samples` with small numbers for unit/smoke tests.
- Linting/typing: Integrate `flake8`, `black`, or `mypy` as desired.

License
-------

See the `LICENSE` file in the repository root for license details.

Contact
-------

Open an issue if you need help or want to propose improvements.

