import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable
from urllib.parse import parse_qs, quote_plus, unquote, urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    import trafilatura
except ImportError:
    trafilatura = None


COLLECTION_NAME = "learning_ML"
QDRANT_URL = "http://localhost:6333"
INTERNAL_TOP_K = 8
WEB_SEARCH_TOP_K = 5
WEB_FETCH_TOP_K = 3
FINAL_CONTEXT_TOP_K = 10
MIN_INTERNAL_CONTEXTS = 3
LOW_CONFIDENCE_THRESHOLD = 0.35

RECENCY_KEYWORDS = {
    "latest",
    "today",
    "current",
    "recent",
    "news",
    "now",
    "pricing",
    "price",
    "version",
    "release",
    "update",
    "2024",
    "2025",
    "2026",
}

TRUSTED_DOMAINS = (
    ".gov",
    ".edu",
    "arxiv.org",
    "docs.",
    "developer.",
    "github.com",
    "stackoverflow.com",
    "microsoft.com",
    "openai.com",
    "python.org",
    "qdrant.tech",
    "langchain.com",
)


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    timestamp: str = ""


@dataclass
class RankedContext:
    content: str
    source_type: str
    title: str
    url: str
    score: float


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def query_needs_web(query: str, internal_score: float | None) -> bool:
    lowered = query.lower()
    has_recency_signal = any(keyword in lowered for keyword in RECENCY_KEYWORDS)
    low_internal_confidence = internal_score is None or internal_score < LOW_CONFIDENCE_THRESHOLD
    return has_recency_signal or low_internal_confidence


def connect_vector_db(embedding_model: OpenAIEmbeddings) -> QdrantVectorStore:
    return QdrantVectorStore.from_existing_collection(
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
        embedding=embedding_model,
    )


def retrieve_internal_context(vector_db: QdrantVectorStore, query: str) -> list[RankedContext]:
    try:
        results = vector_db.similarity_search_with_score(query=query, k=INTERNAL_TOP_K)
    except Exception as exc:
        print(f"Internal vector search failed: {exc}")
        return []

    contexts = []
    for doc, score in results:
        source = doc.metadata.get("source", "Internal vector database")
        page = doc.metadata.get("page")
        title = f"{source}" + (f", page {page + 1}" if isinstance(page, int) else "")
        contexts.append(
            RankedContext(
                content=doc.page_content,
                source_type="internal",
                title=title,
                url=source,
                score=float(score),
            )
        )
    return contexts


def tavily_search(query: str) -> list[SearchResult]:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return []

    response = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": WEB_SEARCH_TOP_K,
            "include_answer": False,
        },
        timeout=15,
    )
    response.raise_for_status()
    data = response.json()
    return [
        SearchResult(
            title=item.get("title", "Untitled"),
            url=item.get("url", ""),
            snippet=item.get("content", ""),
            timestamp=item.get("published_date", ""),
        )
        for item in data.get("results", [])
        if item.get("url")
    ]


def brave_search(query: str) -> list[SearchResult]:
    api_key = os.getenv("BRAVE_API_KEY")
    if not api_key:
        return []

    response = requests.get(
        "https://api.search.brave.com/res/v1/web/search",
        params={"q": query, "count": WEB_SEARCH_TOP_K},
        headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
        timeout=15,
    )
    response.raise_for_status()
    data = response.json()
    return [
        SearchResult(
            title=item.get("title", "Untitled"),
            url=item.get("url", ""),
            snippet=item.get("description", ""),
            timestamp=item.get("age", ""),
        )
        for item in data.get("web", {}).get("results", [])
        if item.get("url")
    ]


def serpapi_search(query: str) -> list[SearchResult]:
    api_key = os.getenv("SERPAPI_API_KEY")
    if not api_key:
        return []

    response = requests.get(
        "https://serpapi.com/search.json",
        params={"q": query, "api_key": api_key, "num": WEB_SEARCH_TOP_K},
        timeout=15,
    )
    response.raise_for_status()
    data = response.json()
    return [
        SearchResult(
            title=item.get("title", "Untitled"),
            url=item.get("link", ""),
            snippet=item.get("snippet", ""),
            timestamp=item.get("date", ""),
        )
        for item in data.get("organic_results", [])
        if item.get("link")
    ]


def duckduckgo_search(query: str) -> list[SearchResult]:
    response = requests.get(
        f"https://duckduckgo.com/html/?q={quote_plus(query)}",
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=15,
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    results = []

    for item in soup.select(".result")[:WEB_SEARCH_TOP_K]:
        link = item.select_one(".result__a")
        snippet = item.select_one(".result__snippet")
        if not link:
            continue

        url = clean_duckduckgo_url(link.get("href", ""))
        results.append(
            SearchResult(
                title=normalize_space(link.get_text(" ")),
                url=url,
                snippet=normalize_space(snippet.get_text(" ")) if snippet else "",
            )
        )
    return results


def clean_duckduckgo_url(url: str) -> str:
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    if "uddg" in query:
        return unquote(query["uddg"][0])
    return url


def search_web(query: str) -> list[SearchResult]:
    optimized_query = f"{query} authoritative source"
    providers = (tavily_search, brave_search, serpapi_search, duckduckgo_search)

    for provider in providers:
        try:
            results = provider(optimized_query)
            if results:
                return prioritize_sources(results)
        except Exception as exc:
            print(f"{provider.__name__} failed: {exc}")

    return []


def prioritize_sources(results: Iterable[SearchResult]) -> list[SearchResult]:
    unique = {}
    for result in results:
        if not result.url or result.url in unique:
            continue
        unique[result.url] = result

    def score(result: SearchResult) -> int:
        domain = urlparse(result.url).netloc.lower()
        return 1 if any(trusted in domain for trusted in TRUSTED_DOMAINS) else 0

    return sorted(unique.values(), key=score, reverse=True)[:WEB_SEARCH_TOP_K]


def fetch_webpage_text(url: str) -> str:
    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20,
    )
    response.raise_for_status()

    if trafilatura:
        extracted = trafilatura.extract(
            response.text,
            include_comments=False,
            include_tables=True,
            include_links=False,
            output_format="txt",
        )
        if extracted:
            return normalize_space(extracted)

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()
    return normalize_space(soup.get_text(" "))


def build_web_context(query: str, embedding_model: OpenAIEmbeddings) -> tuple[list[RankedContext], list[SearchResult]]:
    results = search_web(query)
    if not results:
        return [], []

    splitter = RecursiveCharacterTextSplitter(chunk_size=2500, chunk_overlap=300)
    documents = []

    for result in results[:WEB_FETCH_TOP_K]:
        try:
            text = fetch_webpage_text(result.url)
        except Exception as exc:
            print(f"Could not fetch {result.url}: {exc}")
            text = result.snippet

        if not text:
            continue

        chunks = splitter.split_text(text)
        for chunk in chunks[:5]:
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "title": result.title,
                        "url": result.url,
                        "timestamp": result.timestamp,
                    },
                )
            )

    if not documents:
        return [], results

    ranked_docs = semantic_rerank(query, documents, embedding_model)
    contexts = [
        RankedContext(
            content=doc.page_content,
            source_type="web",
            title=doc.metadata.get("title", "Web source"),
            url=doc.metadata.get("url", ""),
            score=score,
        )
        for doc, score in ranked_docs[:FINAL_CONTEXT_TOP_K]
    ]
    return contexts, results


def cosine_similarity(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = sum(a * a for a in left) ** 0.5
    right_norm = sum(b * b for b in right) ** 0.5
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def semantic_rerank(
    query: str,
    documents: list[Document],
    embedding_model: OpenAIEmbeddings,
) -> list[tuple[Document, float]]:
    query_embedding = embedding_model.embed_query(query)
    doc_embeddings = embedding_model.embed_documents([doc.page_content for doc in documents])
    scored = [
        (doc, cosine_similarity(query_embedding, doc_embedding))
        for doc, doc_embedding in zip(documents, doc_embeddings)
    ]
    return sorted(scored, key=lambda item: item[1], reverse=True)


def merge_and_rerank_contexts(
    query: str,
    contexts: list[RankedContext],
    embedding_model: OpenAIEmbeddings,
) -> list[RankedContext]:
    if not contexts:
        return []

    docs = [
        Document(
            page_content=context.content,
            metadata={
                "source_type": context.source_type,
                "title": context.title,
                "url": context.url,
            },
        )
        for context in contexts
    ]
    reranked = semantic_rerank(query, docs, embedding_model)
    reranked_contexts = [
        RankedContext(
            content=doc.page_content,
            source_type=doc.metadata["source_type"],
            title=doc.metadata["title"],
            url=doc.metadata["url"],
            score=score,
        )
        for doc, score in reranked[:FINAL_CONTEXT_TOP_K]
    ]

    internal_candidates = [
        RankedContext(
            content=doc.page_content,
            source_type=doc.metadata["source_type"],
            title=doc.metadata["title"],
            url=doc.metadata["url"],
            score=score,
        )
        for doc, score in reranked
        if doc.metadata["source_type"] == "internal"
    ]
    required_internal_count = min(MIN_INTERNAL_CONTEXTS, len(internal_candidates))
    selected = list(reranked_contexts)

    def context_key(context: RankedContext) -> tuple[str, str]:
        return context.title, context.content[:120]

    selected_keys = {context_key(context) for context in selected}
    selected_internal_count = sum(1 for context in selected if context.source_type == "internal")

    for internal_context in internal_candidates:
        if selected_internal_count >= required_internal_count:
            break
        if context_key(internal_context) in selected_keys:
            continue

        if len(selected) >= FINAL_CONTEXT_TOP_K:
            web_indexes = [index for index, context in enumerate(selected) if context.source_type == "web"]
            if not web_indexes:
                break
            selected.pop(web_indexes[-1])

        selected.append(internal_context)
        selected_keys.add(context_key(internal_context))
        selected_internal_count += 1

    return sorted(selected, key=lambda context: context.score, reverse=True)[:FINAL_CONTEXT_TOP_K]


def format_context(contexts: list[RankedContext]) -> str:
    blocks = []
    for index, context in enumerate(contexts, start=1):
        blocks.append(
            "\n".join(
                [
                    f"[Source {index}]",
                    f"Type: {context.source_type}",
                    f"Title: {context.title}",
                    f"URL: {context.url}",
                    f"Relevance: {context.score:.3f}",
                    f"Content: {context.content}",
                ]
            )
        )
    return "\n\n".join(blocks)


def build_sources(contexts: list[RankedContext], search_results: list[SearchResult]) -> list[tuple[str, str]]:
    sources = []
    seen = set()

    for context in contexts:
        key = context.url or context.title
        if key and key not in seen:
            seen.add(key)
            sources.append((context.title, context.url))

    for result in search_results:
        if result.url not in seen:
            seen.add(result.url)
            sources.append((result.title, result.url))

    return sources[:8]


def answer_query(query: str) -> str:
    load_dotenv()

    embedding_model = OpenAIEmbeddings(model="text-embedding-3-large")
    chat_model = ChatOpenAI(model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini"), temperature=0)

    internal_contexts = retrieve_internal_context(connect_vector_db(embedding_model), query)
    best_internal_score = max((context.score for context in internal_contexts), default=None)
    should_search_web = query_needs_web(query, best_internal_score)

    web_contexts = []
    search_results = []
    if should_search_web:
        web_contexts, search_results = build_web_context(query, embedding_model)

    final_contexts = merge_and_rerank_contexts(query, internal_contexts + web_contexts, embedding_model)

    if not final_contexts:
        return "I could not find reliable information."

    prompt = f"""
You are an advanced RAG + Web Search AI Assistant.

Use only the supplied retrieved context. If the context does not contain the answer,
say "I could not find reliable information."

Rules:
- Give the direct answer first.
- Then provide a concise explanation.
- Cite facts using source numbers like [Source 1].
- If sources conflict, explain the conflict and prefer the latest authoritative source.
- Current UTC date: {datetime.now(timezone.utc).date().isoformat()}

User question:
{query}

Retrieved context:
{format_context(final_contexts)}
"""

    response = chat_model.invoke(prompt)
    answer = response.content

    sources = build_sources(final_contexts, search_results)
    if sources:
        answer += "\n\nSources:\n"
        for index, (title, url) in enumerate(sources, start=1):
            answer += f"{index}. [{title}] - {url}\n"

    if should_search_web and not web_contexts:
        answer += "\nNote: Web search was triggered, but no reliable webpage content could be fetched.\n"

    return answer.strip()


if __name__ == "__main__":
    query = input("> ").strip()
    if not query:
        print("Please enter a question.")
    else:
        print(answer_query(query))
