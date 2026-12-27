"""Unified CLI dispatcher for Carousel-25M: `carousel serve`, `carousel chat`, `carousel index`, `carousel benchmark`."""

from __future__ import annotations

import sys


def main() -> None:
    subcommands = {
        "serve": "scripts.serve",
        "chat": "scripts.chat",
        "index": "scripts.index_docs",
        "benchmark": "scripts.benchmark_public",
    }

    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: carousel <command> [options]\n")
        print("Commands:")
        print("  serve      Start the persistent OpenAI-compatible Carousel-25M + SQLite RAG server")
        print("  chat       Interactive or one-shot terminal chat with a Carousel-25M checkpoint")
        print("  index      Index DevDocs or a local repo into Carousel's domain-routed SQLite RAG")
        print("  benchmark  Run public benchmarks (WikiText-2 BPB, ARC-Easy, BoolQ, HotpotQA, SQuAD v2)")
        print("\nRun `carousel <command> --help` for command-specific options.")
        sys.exit(0)

    cmd = sys.argv[1]
    if cmd not in subcommands:
        print(f"Unknown command: {cmd!r}. Expected one of: {', '.join(subcommands)}", file=sys.stderr)
        sys.exit(2)

    # Strip the subcommand so the target script's argparse parses the remaining flags cleanly
    sys.argv = [f"carousel {cmd}", *sys.argv[2:]]
    mod = __import__(subcommands[cmd], fromlist=["main"])
    mod.main()


if __name__ == "__main__":
    main()
