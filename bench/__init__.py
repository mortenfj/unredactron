"""Synthetic ground-truth benchmark (roadmap 0.4).

    uv run python -m bench.synth --n 250          # write data/bench/pdfs + truth.parquet
    uv run python -m bench.ingest                 # run the real ingest pipeline into data/bench/bench.db
    uv run python -m bench.run                    # evaluate baseline methods on the dev split

All text, names and addresses are invented (bench/names.py); nothing comes from the corpus.
"""
