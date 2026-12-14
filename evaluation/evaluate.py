import argparse
import csv
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import openai

from evaluation.metrics import cites_expected_document, is_refusal, key_fact_hits
from evaluation.off_topic import OFF_TOPIC_QUESTIONS
from src.config import LLM_MODEL
from src.embedding_generator import load_model
from src.ingest import build_knowledge_base
from src.llm import CITATION, NOT_COVERED_MESSAGE, build_messages, cited_chunks, generate_answer, get_client
from src.retrieval import retrieve

DATA_DIR = PROJECT_ROOT / "data"
QUESTIONS_FILE = PROJECT_ROOT / "evaluation" / "evaluation_questions.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation" / "evaluation_results.json"
# Free OpenRouter models are rate-limited per minute; pacing avoids most 429s.
SECONDS_BETWEEN_CALLS = 4
RATE_LIMIT_BACKOFF_SECONDS = 30


def section_labels(chunks):
    return [" > ".join(part for part in (c["document_name"], c["section"]) if part) for c in chunks]


def answer_with_backoff(client, messages, model):
    try:
        return generate_answer(client, messages, model)
    except openai.RateLimitError:
        print(f"  rate limited, waiting {RATE_LIMIT_BACKOFF_SECONDS}s")
        time.sleep(RATE_LIMIT_BACKOFF_SECONDS)
        return generate_answer(client, messages, model)


def evaluate_question(item, knowledge_base, embedding_model, client, model):
    chunks = retrieve(item["question"], None, knowledge_base, embedding_model)
    result = {
        "question_id": item["id"],
        "kind": item["kind"],
        "question": item["question"],
        "expected_answer": item.get("expected_answer", ""),
        "expected_sources": item.get("expected_sources", []),
        "key_facts": item.get("key_facts", []),
        "retrieved_sections": section_labels(chunks),
        "model": model,
        "llm_called": bool(chunks),
    }
    try:
        if chunks:
            answer = answer_with_backoff(client, build_messages(item["question"], chunks, []), model)
            time.sleep(SECONDS_BETWEEN_CALLS)
        else:
            answer = NOT_COVERED_MESSAGE
        cited = section_labels(cited_chunks(answer, chunks)) if chunks else []
        result.update(
            generated_answer=answer,
            cited_sections=cited,
            key_facts_found=key_fact_hits(answer, result["key_facts"]),
            cites_expected_document=cites_expected_document(cited, result["expected_sources"]),
            refused=is_refusal(answer),
        )
    except Exception as error:
        result.update(generated_answer=None, cited_sections=[], key_facts_found=[],
                      cites_expected_document=False, refused=False, error=f"{type(error).__name__}: {error}")
    return result


def summarize(results):
    relevant = [r for r in results if r["kind"] == "relevant"]
    off_topic = [r for r in results if r["kind"] == "off_topic"]
    facts_total = sum(len(r["key_facts"]) for r in relevant)
    return {
        "answered_with_citations": sum(1 for r in relevant if CITATION.search(r["generated_answer"] or "")),
        "relevant_total": len(relevant),
        "key_facts_found": sum(len(r["key_facts_found"]) for r in relevant),
        "key_facts_total": facts_total,
        "cites_expected_document": sum(
            1 for r in relevant
            if r["cites_expected_document"] and CITATION.search(r["generated_answer"] or "")
        ),
        "off_topic_refused": sum(1 for r in off_topic if r["refused"]),
        "off_topic_total": len(off_topic),
        "off_topic_llm_calls": sum(1 for r in off_topic if r["llm_called"]),
        "errors": sum(1 for r in results if r.get("error")),
    }


def rescore(path):
    results = json.loads(path.read_text(encoding="utf-8"))
    for result in results:
        answer = result["generated_answer"] or ""
        result.update(
            key_facts_found=key_fact_hits(answer, result["key_facts"]),
            cites_expected_document=cites_expected_document(result["cited_sections"], result["expected_sources"]),
            refused=is_refusal(answer),
        )
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


def write_csv(results, path):
    columns = ["question_id", "kind", "question", "generated_answer", "key_facts_found",
               "cited_sections", "cites_expected_document", "refused", "error"]
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for result in results:
            writer.writerow({**result, "key_facts_found": " | ".join(result["key_facts_found"]),
                             "cited_sections": " | ".join(result["cited_sections"])})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=LLM_MODEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--rescore", type=Path, help="recompute metrics on a saved results file, no API calls")
    args = parser.parse_args()

    if args.rescore:
        results = rescore(args.rescore)
        write_csv(results, args.rescore.with_suffix(".csv"))
        print(json.dumps({"model": results[0]["model"], **summarize(results)}, indent=2))
        return

    questions = [{**q, "kind": "relevant"}
                 for q in json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))["questions"]]
    questions += [{"id": f"OFF{n:02d}", "question": q, "kind": "off_topic"}
                  for n, q in enumerate(OFF_TOPIC_QUESTIONS, start=1)]

    embedding_model = load_model()
    files = [(path.name, path.read_bytes()) for path in sorted(DATA_DIR.iterdir()) if path.is_file()]
    knowledge_base = build_knowledge_base(files, embedding_model)
    client = get_client()

    results = []
    for number, item in enumerate(questions, start=1):
        print(f"[{number}/{len(questions)}] {item['id']} {item['question'][:60]}")
        results.append(evaluate_question(item, knowledge_base, embedding_model, client, args.model))
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    write_csv(results, args.out.with_suffix(".csv"))
    summary = summarize(results)
    print(json.dumps({"model": args.model, **summary}, indent=2))


if __name__ == "__main__":
    main()
