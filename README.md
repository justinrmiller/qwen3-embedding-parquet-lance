Qwen3 Embedding → Parquet
----

This repository contains a lightweight pipeline to compute dense embeddings for Wikipedia (or other text) using the Qwen3 embedding model and save them to Parquet files. The produced Parquet chunks are suitable for offline storage and ingestion into vector databases or search indices.

Overview
--------

- Entry point: `main.py` — processes a dataset, computes embeddings, and writes Parquet files.
- Default model: `Qwen/Qwen3-Embedding-0.6B` (Hugging Face).
- Default dataset: `wikimedia/wikipedia` with config `20231101.en`.
- Output: Parquet files containing `id`, `title`, `text`, and `embedding` columns.

Key features
------------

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

- `--output-dir` (required): Directory for Parquet output.
- `--dataset-name`: Hugging Face dataset (default `wikimedia/wikipedia`).
- `--dataset-config`: Dataset configuration (default `20231101.en`).
- `--max-samples`: Limit the number of samples (useful for testing).
- `--batch-size`: Number of samples per model forward pass (default 1).
- `--chunk-size`: Number of processed samples per Parquet file (default 100).
- `--max-length`: Tokenizer truncation length (default 4096).
- `--add-instruction`: Prepend an instruction to each text.
- `--use-flash-attention`: Try to enable flash attention on CUDA (and use float16 weights).
- `--streaming`: Load dataset in streaming mode to reduce memory footprint (default true).
- `--device`: Force device (e.g. `cuda`, `mps`, `cpu`).

Output format
-------------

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

Examples
--------

CPU quick run (good for development):

```bash
uv run python main.py --output-dir ./output/dev --max-samples 500 --batch-size 2 --chunk-size 100 --device cpu
```

macOS (MPS) run:

```bash
uv run python main.py --output-dir ./output/mps --max-samples 200 --device mps
```

GPU/CUDA with flash attention (CUDA build required):

```bash
uv run python main.py --output-dir ./output/gpu --max-samples 1000 --use-flash-attention --device cuda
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

