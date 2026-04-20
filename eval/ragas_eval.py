"""
RAGAS Evaluation Script

Measures RAG pipeline quality using 3 key metrics:
- Faithfulness     : Is the answer grounded in retrieved context?
- Answer Relevancy : Is the answer relevant to the question?
- Context Precision: Were the right chunks retrieved?

Usage:
    python eval/ragas_eval.py
"""

import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.services.hybrid_search import HybridSearchService
from app.services.reranker import ReRanker
from app.core.config import get_settings
from app.core.logging import logger, setup_logger

setup_logger(debug=False)
settings = get_settings()

# ─── Eval Dataset ─────────────────────────────────────────────────────────────
# Replace these with real Q&A pairs from your domain

EVAL_QUESTIONS = [
    "What is the main purpose of this document?",
    "What are the key findings mentioned?",
    "What recommendations are provided?",
    "Who is the intended audience?",
    "What methodology was used?",
]

# Ground truth answers (fill these in for your domain)
GROUND_TRUTHS = [
    "The document describes...",
    "The key findings include...",
    "The recommendations are...",
    "The intended audience is...",
    "The methodology used was...",
]


# ─── Run Eval ─────────────────────────────────────────────────────────────────

def run_evaluation():
    hybrid_search = HybridSearchService()
    reranker = ReRanker()

    questions = []
    answers = []
    contexts = []
    ground_truths_list = []

    logger.info("Running pipeline on eval questions...")

    for question, gt in zip(EVAL_QUESTIONS, GROUND_TRUTHS):
        # Retrieve
        candidates = hybrid_search.search(question, top_k=20)
        top_docs = reranker.rerank(question, candidates, top_n=5)

        # Build context list
        context = [doc["content"] for doc in top_docs]

        # Generate answer using OpenAI directly (not agent, for eval speed)
        from openai import OpenAI
        client = OpenAI(api_key=settings.openai_api_key)

        context_str = "\n\n".join(context)
        prompt = f"Answer the question based only on this context:\n\n{context_str}\n\nQuestion: {question}"

        response = client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        answer = response.choices[0].message.content

        questions.append(question)
        answers.append(answer)
        contexts.append(context)
        ground_truths_list.append(gt)

        logger.info(f"✅ Processed: {question[:50]}...")

    # ─── Build RAGAS Dataset ──────────────────────────────────────────────────

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths_list,
    })

    # ─── Evaluate ─────────────────────────────────────────────────────────────

    logger.info("Running RAGAS evaluation...")

    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=ChatOpenAI(model="gpt-4o-mini", api_key=settings.openai_api_key),
        embeddings=OpenAIEmbeddings(api_key=settings.openai_api_key),
    )

    # ─── Print Results ────────────────────────────────────────────────────────

    print("\n" + "="*50)
    print("📊 RAGAS EVALUATION RESULTS")
    print("="*50)
    print(f"Faithfulness      : {result['faithfulness']:.4f}")
    print(f"Answer Relevancy  : {result['answer_relevancy']:.4f}")
    print(f"Context Precision : {result['context_precision']:.4f}")
    print("="*50)

    # Save results
    output_path = Path("eval/results.json")
    with open(output_path, "w") as f:
        json.dump({
            "faithfulness": result["faithfulness"],
            "answer_relevancy": result["answer_relevancy"],
            "context_precision": result["context_precision"],
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "rerank_top_n": settings.rerank_top_n,
        }, f, indent=2)

    logger.info(f"Results saved to {output_path}")
    return result


if __name__ == "__main__":
    run_evaluation()
