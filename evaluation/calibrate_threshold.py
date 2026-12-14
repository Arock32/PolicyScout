import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.off_topic import OFF_TOPIC_QUESTIONS
from src.embedding_generator import embed_query, load_model
from src.ingest import build_knowledge_base
from src.vector_store import search

DATA_DIR = PROJECT_ROOT / "data"
QUESTIONS_FILE = PROJECT_ROOT / "evaluation" / "evaluation_questions.json"


def top_score(question, knowledge_base, model):
    hits = search(knowledge_base.index, embed_query(model, question), 1)
    return hits[0][1] if hits else 0.0


def main():
    model = load_model()
    files = [(path.name, path.read_bytes()) for path in sorted(DATA_DIR.iterdir()) if path.is_file()]
    knowledge_base = build_knowledge_base(files, model)
    questions = [item["question"] for item in json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))["questions"]]

    relevant = [(top_score(q, knowledge_base, model), q) for q in questions]
    off_topic = [(top_score(q, knowledge_base, model), q) for q in OFF_TOPIC_QUESTIONS]
    for label, rows in (("RELEVANT", relevant), ("OFF-TOPIC", off_topic)):
        print(f"\n{label}")
        for score, question in sorted(rows):
            print(f"  {score:.3f}  {question[:70]}")

    lowest_relevant = min(score for score, _ in relevant)
    highest_off_topic = max(score for score, _ in off_topic)
    print(f"\nlowest relevant   {lowest_relevant:.3f}")
    print(f"highest off-topic {highest_off_topic:.3f}")
    if lowest_relevant <= highest_off_topic:
        print("OVERLAP: no threshold separates the two groups.")
    else:
        print(f"midpoint          {(lowest_relevant + highest_off_topic) / 2:.2f}")


if __name__ == "__main__":
    main()
