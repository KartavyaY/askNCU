"""CLI for quick testing: `uv run python -m askncu.chat "your question"`.

Needs the chat service (and so the search and llm services) running; see CHAT_URL."""

import logging
import sys

from askncu import clients
from askncu.config import get_settings
from askncu_core.chat import ERROR_MESSAGE


def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('usage: python -m askncu.chat "your question"')
        raise SystemExit(2)

    chat_url = get_settings().chat_url
    for event in clients.get_chat_client().events(question):
        if event["type"] == "delta":
            print(event["text"], end="", flush=True)
        elif event["type"] == "error":
            print(f"\n[error] {event['message']}")
            if event["message"] == ERROR_MESSAGE:
                print(f"(is the chat service running at {chat_url}? see CHAT_URL in .env)")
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
