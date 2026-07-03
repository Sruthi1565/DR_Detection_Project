import requests
from flask import current_app

from .llm_service import generate_with_hosted_api, generate_with_ollama
from .retriever import get_retriever


def _build_prompt(question, scan_context, documents):
    if scan_context:
        scan_block = (
            f"Predicted stage: {scan_context['stage']}\n"
            f"Model confidence: {scan_context['confidence']:.2f}%\n"
            f"Model used: {scan_context['model']}"
        )
    else:
        scan_block = "No scan result was supplied. Answer as a general educational question."

    references = "\n\n".join(
        f"[{index}] {document['title']}\n{document['text']}"
        for index, document in enumerate(documents, start=1)
    )
    return (
        f"SCAN CONTEXT\n{scan_block}\n\n"
        f"REFERENCE MATERIAL\n{references}\n\n"
        f"USER QUESTION\n{question}"
    )


def _retrieval_only_answer(documents):
    statements = " ".join(
        f"[{index}] {document['text']}"
        for index, document in enumerate(documents, start=1)
    )
    return (
        "The language model is currently unavailable. Here is the most relevant "
        f"information retrieved from the approved knowledge base: {statements} "
        "This screening output is educational and is not a confirmed diagnosis."
    )


def answer_question(question, scan_context=None):
    top_k = current_app.config.get("RAG_TOP_K", 3)
    retriever = get_retriever(
        semantic_model_name=current_app.config.get(
            "RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        enable_semantic=current_app.config.get("RAG_SEMANTIC_ENABLED", True),
    )
    documents = retriever.search(
        question,
        top_k=top_k,
        stage=scan_context.get("stage_key") if scan_context else None,
        min_score=current_app.config.get("RAG_MIN_SCORE", 0.10),
    )
    if not documents:
        raise ValueError("No relevant reference material was found")

    prompt = _build_prompt(question, scan_context, documents)
    provider = current_app.config.get("LLM_PROVIDER", "hosted").lower()
    mode = provider
    warning = None
    try:
        if provider == "hosted":
            answer = generate_with_hosted_api(
                prompt=prompt,
                api_url=current_app.config.get("LLM_API_URL", ""),
                api_key=current_app.config.get("LLM_API_KEY", ""),
                model=current_app.config.get("LLM_MODEL", ""),
                timeout=current_app.config.get("LLM_TIMEOUT", 60),
            )
        elif provider == "ollama":
            answer = generate_with_ollama(
                prompt=prompt,
                base_url=current_app.config["OLLAMA_BASE_URL"],
                model=current_app.config["OLLAMA_MODEL"],
                timeout=current_app.config["OLLAMA_TIMEOUT"],
            )
        else:
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{provider}'. Use 'hosted' or 'ollama'."
            )
    except (requests.RequestException, ValueError, KeyError) as error:
        current_app.logger.warning("LLM generation unavailable: %s", error)
        answer = _retrieval_only_answer(documents)
        mode = "retrieval_only"
        warning = (
            "The language model is unavailable, so this response contains retrieved "
            "reference text without LLM summarization."
        )

    sources = [
        {
            "number": index,
            "title": document["title"],
            "source": document["source"],
            "url": document.get("url", ""),
        }
        for index, document in enumerate(documents, start=1)
    ]
    retrieval_mode = documents[0].get("retrieval_mode", "keyword_fallback")
    return {
        "answer": answer,
        "sources": sources,
        "mode": mode,
        "retrieval_mode": retrieval_mode,
        "warning": warning,
    }
