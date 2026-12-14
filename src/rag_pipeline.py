import sys
from pathlib import Path

from src.embedding_generator import load_model
from src.ingest import IngestError, build_knowledge_base
from src.llm import NOT_COVERED_MESSAGE, build_messages, friendly_error, get_client, stream_answer
from src.retrieval import retrieve

EXIT_COMMANDS = {"exit", "quit"}


def load_folder(folder: Path) -> list[tuple[str, bytes]]:
    return [(path.name, path.read_bytes()) for path in sorted(folder.iterdir()) if path.is_file()]


def chat(folder: Path) -> None:
    model = load_model()
    try:
        knowledge_base = build_knowledge_base(load_folder(folder), model)
    except IngestError as error:
        print(error)
        return
    print(f"Loaded {len(knowledge_base.chunks)} chunks from {folder}. Type 'exit' to quit.")

    history: list[tuple[str, str]] = []
    client = None
    for line in sys.stdin if not sys.stdin.isatty() else iter(lambda: input("\nYou: "), None):
        question = line.strip()
        if question.lower() in EXIT_COMMANDS:
            break
        if not question:
            continue
        previous = history[-1][0] if history else None
        chunks = retrieve(question, previous, knowledge_base, model)
        if not chunks:
            answer = NOT_COVERED_MESSAGE
            print(f"\nAssistant: {answer}")
        else:
            try:
                client = client or get_client()
                print("\nAssistant: ", end="", flush=True)
                answer = ""
                for piece in stream_answer(client, build_messages(question, chunks, history)):
                    answer += piece
                    print(piece, end="", flush=True)
                print()
            except Exception as error:
                answer = friendly_error(error)
                print(answer)
        history.append((question, answer))


if __name__ == "__main__":
    try:
        chat(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
    except (EOFError, KeyboardInterrupt):
        print()
