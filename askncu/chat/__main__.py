"""CLI for quick testing: `uv run python -m askncu.chat "your question"`."""

import logging
import sys

from askncu.chat.answer import answer


def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('usage: python -m askncu.chat "your question"')
        raise SystemExit(2)

    for event in answer(question):
        if event["type"] == "delta":
            print(event["text"], end="", flush=True)
        elif event["type"] == "error":
            print(f"\n[error] {event['message']}")
        elif event["type"] == "done":
            print("\n")
            if event["sources"]:
                print("Sources:")
                for s in event["sources"]:
                    print(f"  [{s['n']}] {s['label']}")
            flags = [k for k in ("truncated", "no_match") if event[k]]
            if not event["verified"] and not event["no_match"]:
                flags.append("not verified")
            if flags:
                print("Flags:", ", ".join(flags))


if __name__ == "__main__":
    main()
