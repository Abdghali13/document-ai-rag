import os
from typing import Dict, Any, List
import time

from dotenv import load_dotenv
from langsmith import Client
from langsmith.evaluation import evaluate, EvaluationResult
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from openai import RateLimitError


load_dotenv()


def build_retriever_from_pdf(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = splitter.split_documents(documents)
    vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())
    return vectorstore.as_retriever(search_kwargs={"k": 3})


def build_rag_bot(pdf_path: str):
    retriever = build_retriever_from_pdf(pdf_path)
    llm = ChatOpenAI(
        model=os.getenv("EVAL_ANSWER_MODEL", "gpt-4o-mini"),
        temperature=0,
        timeout=60,
        max_retries=3,
    )

    def rag_bot(question: str) -> Dict[str, Any]:
        try:
            docs = retriever.invoke(question)
        except Exception:
            docs = retriever.get_relevant_documents(question)
        docs_text = "\n\n".join(d.page_content for d in docs)
        system = (
            "You are a helpful assistant that answers questions using the provided context.\n"
            "If the answer is not in the context, say you don't know."
        )
        user = f"Question: {question}\n\nContext:\n{docs_text}"
        # Simple backoff for rate limits
        for attempt in range(4):
            try:
                answer_msg = llm.invoke([
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}
                ])
                break
            except RateLimitError:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        answer = getattr(answer_msg, "content", "") or ""
        return {"answer": answer, "documents": docs}

    return rag_bot


def make_correctness_evaluator():
    instructions = (
        "You are a teacher grading a quiz.\n\n"
        "You will be given a QUESTION, the GROUND TRUTH (correct) ANSWER, and the STUDENT ANSWER.\n\n"
        "Criteria:\n"
        "1) Grade factual accuracy relative to the ground truth only.\n"
        "2) Ensure no conflicting statements.\n"
        "3) Extra correct info is fine."
    )
    import json
    judge = ChatOpenAI(
        model=os.getenv("EVAL_JUDGE_MODEL", "gpt-4o-mini"),
        temperature=0,
        timeout=60,
        max_retries=3,
    )

    def evaluator(
        *, inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any] | None = None
    ) -> EvaluationResult:
        metric_key = "correctness"
        question = inputs.get("question", "")
        reference = (reference_outputs or {}).get("answer", "")
        student = outputs.get("answer", "")
        prompt = (
            f"QUESTION: {question}\n"
            f"GROUND TRUTH ANSWER: {reference}\n"
            f"STUDENT ANSWER: {student}"
        )
        json_instruction = (
            "Return a strict JSON object with keys 'explanation' (string) and 'correct' (boolean)."
        )
        # Backoff on judge calls, too
        for attempt in range(4):
            try:
                resp = judge.invoke(
                    [
                        {"role": "system", "content": instructions + "\n" + json_instruction},
                        {"role": "user", "content": prompt},
                    ]
                )
                break
            except RateLimitError:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        resp_text = getattr(resp, "content", "") or ""
        try:
            result = json.loads(resp_text)
            return EvaluationResult(
                key=metric_key,
                score=1.0 if bool(result.get("correct")) else 0.0,
                reasoning=str(result.get("explanation", "")),
            )
        except Exception:
            return EvaluationResult(key=metric_key, score=0.0, reasoning="Malformed judge output: " + str(resp_text))

    return evaluator


def make_relevance_evaluator():
    instructions = (
        "You are a teacher grading a quiz.\n\n"
        "You will be given a QUESTION and a STUDENT ANSWER.\n\n"
        "Criteria:\n"
        "1) The answer must be concise and relevant to the QUESTION.\n"
        "2) The answer should help answer the QUESTION."
    )
    import json
    judge = ChatOpenAI(
        model=os.getenv("EVAL_JUDGE_MODEL", "gpt-4o-mini"),
        temperature=0,
        timeout=60,
        max_retries=3,
    )

    def evaluator(*, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> EvaluationResult:
        metric_key = "relevance"
        question = inputs.get("question", "")
        student = outputs.get("answer", "")
        prompt = f"QUESTION: {question}\nSTUDENT ANSWER: {student}"
        json_instruction = (
            "Return a strict JSON object with keys 'explanation' (string) and 'relevant' (boolean)."
        )
        for attempt in range(4):
            try:
                resp = judge.invoke(
                    [
                        {"role": "system", "content": instructions + "\n" + json_instruction},
                        {"role": "user", "content": prompt},
                    ]
                )
                break
            except RateLimitError:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        resp_text = getattr(resp, "content", "") or ""
        try:
            result = json.loads(resp_text)
            return EvaluationResult(
                key=metric_key,
                score=1.0 if bool(result.get("relevant")) else 0.0,
                reasoning=str(result.get("explanation", "")),
            )
        except Exception:
            return EvaluationResult(key=metric_key, score=0.0, reasoning="Malformed judge output: " + str(resp_text))

    return evaluator


def make_groundedness_evaluator():
    instructions = (
        "You are a teacher grading a quiz.\n\n"
        "You will be given FACTS and a STUDENT ANSWER.\n\n"
        "Criteria:\n"
        "1) The STUDENT ANSWER must be grounded in the FACTS.\n"
        "2) The STUDENT ANSWER must not hallucinate outside the FACTS."
    )
    import json
    judge = ChatOpenAI(
        model=os.getenv("EVAL_JUDGE_MODEL", "gpt-4o-mini"),
        temperature=0,
        timeout=60,
        max_retries=3,
    )

    def evaluator(*, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> EvaluationResult:
        metric_key = "groundedness"
        docs: List[Any] = outputs.get("documents", [])
        facts = "\n\n".join(getattr(d, "page_content", "") for d in docs)
        student = outputs.get("answer", "")
        prompt = f"FACTS: {facts}\n\nSTUDENT ANSWER: {student}"
        json_instruction = (
            "Return a strict JSON object with keys 'explanation' (string) and 'grounded' (boolean)."
        )
        for attempt in range(4):
            try:
                resp = judge.invoke(
                    [
                        {"role": "system", "content": instructions + "\n" + json_instruction},
                        {"role": "user", "content": prompt},
                    ]
                )
                break
            except RateLimitError:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        resp_text = getattr(resp, "content", "") or ""
        try:
            result = json.loads(resp_text)
            return EvaluationResult(
                key=metric_key,
                score=1.0 if bool(result.get("grounded")) else 0.0,
                reasoning=str(result.get("explanation", "")),
            )
        except Exception:
            return EvaluationResult(key=metric_key, score=0.0, reasoning="Malformed judge output: " + str(resp_text))

    return evaluator


def make_retrieval_relevance_evaluator():
    instructions = (
        "You are a teacher grading a quiz.\n\n"
        "You will be given a QUESTION and a set of FACTS provided by the student.\n\n"
        "Criteria:\n"
        "1) Identify FACTS that are completely unrelated to the QUESTION.\n"
        "2) If the FACTS contain ANY keywords or semantic meaning related to the QUESTION, consider them relevant.\n"
        "3) SOME unrelated info is OK as long as (2) is met."
    )
    import json
    judge = ChatOpenAI(
        model=os.getenv("EVAL_JUDGE_MODEL", "gpt-4o-mini"),
        temperature=0,
        timeout=60,
        max_retries=3,
    )

    def evaluator(*, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> EvaluationResult:
        metric_key = "retrieval_relevance"
        docs: List[Any] = outputs.get("documents", [])
        facts = "\n\n".join(getattr(d, "page_content", "") for d in docs)
        question = inputs.get("question", "")
        prompt = f"FACTS: {facts}\n\nQUESTION: {question}"
        json_instruction = (
            "Return a strict JSON object with keys 'explanation' (string) and 'relevant' (boolean)."
        )
        for attempt in range(4):
            try:
                resp = judge.invoke(
                    [
                        {"role": "system", "content": instructions + "\n" + json_instruction},
                        {"role": "user", "content": prompt},
                    ]
                )
                break
            except RateLimitError:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        resp_text = getattr(resp, "content", "") or ""
        try:
            result = json.loads(resp_text)
            return EvaluationResult(
                key=metric_key,
                score=1.0 if bool(result.get("relevant")) else 0.0,
                reasoning=str(result.get("explanation", "")),
            )
        except Exception:
            return EvaluationResult(key=metric_key, score=0.0, reasoning="Malformed judge output: " + str(resp_text))

    return evaluator


def main():
    # Ensure env is set for LangSmith
    os.environ.setdefault("LANGSMITH_TRACING", "true")

    dataset_name = os.environ.get("RAG_EVAL_DATASET", "RAG Eval Q&A")
    pdf_path = os.environ.get("RAG_EVAL_PDF", "uploads/sample.pdf")

    rag_bot = build_rag_bot(pdf_path)

    # Prepare dataset (create minimal sample dataset if missing)
    client = Client()
    try:
        dataset = client.read_dataset(dataset_name=dataset_name)
    except Exception:
        dataset = client.create_dataset(dataset_name)
        client.create_examples(
            inputs=[{"question": "What is the document about?"}],
            outputs=[{"answer": "Summary of the document"}],
            dataset_id=dataset.id,
        )

    def target_func(input_row: Dict[str, Any]):
        return rag_bot(input_row["question"])  # returns {answer, documents}

    results = evaluate(
        target=target_func,
        data=dataset_name,
        evaluators=[
            make_correctness_evaluator(),
            make_relevance_evaluator(),
            make_groundedness_evaluator(),
            make_retrieval_relevance_evaluator(),
        ],
        experiment_prefix="rag-doc-evals",
        metadata={"version": "baseline-gpt-4o"},
    )

    print("Evaluation complete. View results in LangSmith UI.")
    return results


if __name__ == "__main__":
    main()


