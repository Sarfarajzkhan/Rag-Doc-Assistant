"""Command-line interface.

  python cli.py ingest data/sample          # build and save the index
  python cli.py ask "How many leave days?"  # retrieve + answer with citations
  python cli.py eval eval/questions.jsonl   # retrieval hit-rate / MRR
"""

import argparse
import sys

from rag.evaluate import evaluate
from rag.pipeline import RAGPipeline
from rag.prompt import source_label


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG Document Assistant")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="index files or folders")
    p_ing.add_argument("paths", nargs="+")
    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--retrieve-only", action="store_true", help="show retrieved chunks without calling the LLM")
    p_eval = sub.add_parser("eval", help="evaluate retrieval quality")
    p_eval.add_argument("questions_file")
    p_eval.add_argument("-k", type=int, default=4)
    args = parser.parse_args()

    rag = RAGPipeline()
    if args.cmd == "ingest":
        n = rag.ingest(args.paths)
        rag.save()
        print(f"Indexed {n} chunks into '{rag.cfg.index_dir}/'")
        return 0

    rag.load()
    if args.cmd == "eval":
        print(evaluate(rag, args.questions_file, k=args.k))
        return 0

    if args.retrieve_only:
        for n, hit in enumerate(rag.retrieve(args.question), start=1):
            print(f"[{n}] {source_label(hit)}  (score {hit.score:.2f})\n{hit.document.page_content[:300]}\n")
        return 0
    hits, answer = rag.ask(args.question)
    for chunk in answer:
        print(chunk, end="", flush=True)
    print("\n\nSources:")
    for n, hit in enumerate(hits, start=1):
        print(f"  [{n}] {source_label(hit)}  (score {hit.score:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
