"""CLI: `uv run python -m askncu.ingest` indexes everything in the sources folder."""

import logging

from askncu.ingest.run import ingest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for noisy in ("httpx", "huggingface_hub", "sentence_transformers", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    report = ingest()
    print(report)
    for err in report.errors:
        print("  error:", err)
    for w in report.warnings:
        print("  warning:", w)


if __name__ == "__main__":
    main()
