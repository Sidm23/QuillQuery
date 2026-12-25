import os

# Force the PyTorch backend before any Hugging Face/Transformers import so
# environments with TensorFlow installed do not trigger the unsupported
# "Keras 3" backend (fixes Windows startup failure).
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import json
import re
import time
from collections import OrderedDict

from dotenv import load_dotenv
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from ingestion import load_documents, split_documents


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
)


# --------------------------------------------------
# GENERIC QUERY UNDERSTANDING
# --------------------------------------------------

_NUMBER_WORDS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
    "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
]
_TEEN_ORDINALS = [w + "th" if not w.endswith("e") else w + "th"
                  for w in _NUMBER_WORDS[1:]]
# explicit irregulars
_TEEN_ORDINALS[0] = "first"
_TEEN_ORDINALS[1] = "second"
_TEEN_ORDINALS[2] = "third"
_TEEN_ORDINALS[4] = "fifth"
_TEEN_ORDINALS[7] = "eighth"
_TEEN_ORDINALS[8] = "ninth"
_TEEN_ORDINALS[11] = "twelfth"

_TENS_WORDS = {
    20: "twenty", 30: "thirty", 40: "forty", 50: "fifty",
    60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety",
}
_TENS_ORDINALS = {
    20: "twentieth", 30: "thirtieth", 40: "fortieth", 50: "fiftieth",
    60: "sixtieth", 70: "seventieth", 80: "eightieth", 90: "ninetieth",
}

_WORD_TO_NUM = {
    **{w: i for i, w in enumerate(_NUMBER_WORDS)},
    **{w: i for i, w in enumerate(_TEEN_ORDINALS, start=1)},
    **{w: n for n, w in _TENS_WORDS.items()},
    **{w: n for n, w in _TENS_ORDINALS.items()},
}
_ORDINAL_BY_NUM = {
    **{i: w for i, w in enumerate(_TEEN_ORDINALS, start=1)},
    **_TENS_ORDINALS,
}
_NUM_TO_WORD = {
    **{i: w for i, w in enumerate(_NUMBER_WORDS)},
    **{n: w for n, w in _TENS_WORDS.items()},
}

_ROMAN_PAIRS = [
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"),
    (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"),
    (5, "V"), (4, "IV"), (1, "I"),
]
_ROMAN_VALUES = {
    "I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000,
}


def _to_roman(number):
    result = []
    for value, numeral in _ROMAN_PAIRS:
        while number >= value:
            result.append(numeral)
            number -= value
    return "".join(result)


def _from_roman(token):
    total = 0
    previous = 0
    for char in reversed(token.upper()):
        value = _ROMAN_VALUES.get(char)
        if value is None:
            return None
        if value < previous:
            total -= value
        else:
            total += value
            previous = value
    return total if 0 < total <= 200 else None


def _num_surface_forms(number):
    """All common written forms of a small integer."""
    forms = {str(number)}
    word = _NUM_TO_WORD.get(number)
    if word:
        forms.add(word)
    ordinal = _ORDINAL_BY_NUM.get(number)
    if ordinal:
        forms.add(ordinal)
    forms.add(_to_roman(number))
    return {f for f in forms if f}


_ORDINAL_PATTERN = r"\b\d{1,3}(?:st|nd|rd|th)\b"
_CARDINAL_PATTERN = r"\b\d{1,3}\b"
_ROMAN_PATTERN = r"\b[IVXLC]{2,7}\b"


def _numeral_form_groups(query):
    """Groups of equivalent written forms for each numeral in a query.

    e.g. "6th" -> {"6th", "6", "six", "sixth", "vi"}. Used to rerank
    retrieved chunks by whether they literally contain any equivalent
    form of a queried quantity.
    """
    groups = []

    word_pattern = re.compile(
        r"\b(?:" + "|".join(
            sorted(_WORD_TO_NUM, key=len, reverse=True)
        ) + r")\b",
        re.IGNORECASE,
    )
    matchers = [
        (re.compile(_ORDINAL_PATTERN, re.IGNORECASE),
         lambda m: int(m.group(0)[:-2])),
        (re.compile(_CARDINAL_PATTERN, re.IGNORECASE),
         lambda m: int(m.group(0))),
        (re.compile(_ROMAN_PATTERN),
         lambda m: _from_roman(m.group(0))),
        (word_pattern,
         lambda m: _WORD_TO_NUM[m.group(0).lower()]),
    ]

    seen_spans = set()
    for pattern, to_number in matchers:
        for match in pattern.finditer(query):
            span = match.span()
            if span in seen_spans:
                continue
            number = to_number(match)
            if number is None:
                continue
            seen_spans.add(span)
            forms = {f.lower() for f in _num_surface_forms(number)}
            forms.add(match.group(0).lower())
            if len(forms) > 1:
                groups.append(forms)

    return groups


def _rerank_salient_groups(docs, groups):
    """Float chunks containing equivalent forms of queried numerals.

    Stable sort: chunks matching more numeral groups rank first while
    preserving reciprocal-rank order within each group count.
    """
    if not groups:
        return docs

    def score(doc):
        tokens = set(
            re.findall(r"[a-z0-9]+", doc.page_content.lower())
        )
        total = 0.0
        for group in groups:
            weights = [
                0.25 if form.isdigit() else 1.0
                for form in group
                if form in tokens
            ]
            if weights:
                total += max(weights)
        return total

    return sorted(docs, key=score, reverse=True)


def _numeral_variants(query):
    """Expand ordinals/cardinals/number-words/Roman numerals into each other.

    Documents variously write the same quantity as "6th", "sixth",
    "VI", or "6". Each detected numeral produces query variants with
    every equivalent surface form substituted in place, plus a
    word-order variant for patterns like "6th semester" ->
    "semester VI".
    """
    variants = []
    period_words = (
        "semester", "sem", "term", "year", "class", "standard",
        "grade", "level", "quarter", "phase", "stage", "week",
    )
    period_pattern = re.compile(
        r"\s+(" + "|".join(period_words) + r")\b", re.IGNORECASE
    )

    def add_replacements(pattern, forms_for_match):
        for match in re.finditer(pattern, query, flags=re.IGNORECASE):
            surface = match.group(0)
            for form in forms_for_match(match):
                if not form or form.lower() == surface.lower():
                    continue
                variant = (
                    query[: match.start()] + form + query[match.end():]
                )
                variants.append(variant)

                # "6th semester" -> "semester VI"
                period_match = period_pattern.match(
                    query, match.end()
                )
                if period_match:
                    swapped = (
                        query[: match.start()].rstrip()
                        + " "
                        + period_match.group(1)
                        + " "
                        + form
                        + query[period_match.end():]
                    )
                    variants.append(swapped)

    # "6th", "3rd", "21st" ...
    add_replacements(
        r"\b\d{1,3}(?:st|nd|rd|th)\b",
        lambda m: _num_surface_forms(int(m.group(0)[:-2])),
    )
    # standalone cardinals "6", "42"
    add_replacements(
        r"\b\d{1,3}\b",
        lambda m: _num_surface_forms(int(m.group(0))),
    )
    # Roman numerals "VI", "IV", "III" (2+ chars to avoid noise)
    add_replacements(
        r"\b[IVXLC]{2,7}\b",
        lambda m: (
            form
            for n in [_from_roman(m.group(0))]
            if n is not None
            for form in _num_surface_forms(n)
        ),
    )
    # number/ordinal words "sixth", "twenty", "first"
    word_pattern = (
        r"\b(?:" + "|".join(
            sorted(_WORD_TO_NUM, key=len, reverse=True)
        ) + r")\b"
    )
    add_replacements(
        word_pattern,
        lambda m: _num_surface_forms(_WORD_TO_NUM[m.group(0).lower()]),
    )

    return variants


def extract_identifiers(query):
    """Extract code-like identifiers without assuming a specific document domain."""
    matches = re.findall(
        r"\b[A-Z]{2,8}\s*[- ]?\s*\d{2,6}\s*[A-Z]{0,3}\b",
        query.upper(),
    )
    return list(OrderedDict.fromkeys(re.sub(r"[\s-]+", "", item) for item in matches))


def expand_query(query):
    """Create a small set of generic query variants while retaining the original."""
    variants = [query.strip()]

    for identifier in extract_identifiers(query):
        spaced = re.sub(r"(\D+)(\d+)([A-Z]{0,3})$", r"\1 \2\3", identifier)
        variants.extend([identifier, spaced, f"{identifier} {query}"])

    variants.extend(_numeral_variants(query))

    # Naive singular variant: "subjects" -> "subject" helps exact-match
    # column headers and singular phrasing in structured documents.
    singular = re.sub(
        r"\b([a-zA-Z]{4,})(?<!s)s\b", r"\1", query
    )
    if singular != query:
        variants.append(singular)

    return list(
        OrderedDict.fromkeys(item for item in variants if item)
    )[:24]


# --------------------------------------------------
# BUILD RETRIEVAL SYSTEMS
# --------------------------------------------------

def create_vector_store(documents):
    chunks = split_documents(documents)

    if not chunks:
        raise ValueError("No text available to create vector database.")

    vector_store = FAISS.from_documents(chunks, embeddings)
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 16

    return vector_store, bm25_retriever, len(chunks)


# --------------------------------------------------
# RETRIEVAL HELPERS
# --------------------------------------------------

def _document_key(doc):
    metadata = doc.metadata or {}
    return (
        metadata.get("source", ""),
        metadata.get("page", 0),
        doc.page_content,
    )


def _doc_brief(doc, chars=160):
    metadata = doc.metadata or {}
    preview = " ".join(doc.page_content.split())[:chars]
    return {
        "source": metadata.get("source", "Unknown"),
        "page": metadata.get("page", "Unknown"),
        "preview": preview,
    }


def _retrieve_hybrid(vector_store, bm25_retriever, query, k=16, trace=None):
    """Merge semantic and keyword results using reciprocal-rank fusion.

    When ``trace`` is a dict it is populated with per-stage retrieval
    details for diagnostics (expanded queries, per-variant results,
    fused ranking).
    """
    scores = {}
    documents_by_key = {}
    search_queries = expand_query(query)

    if trace is not None:
        trace["expanded_queries"] = search_queries
        trace["per_query"] = {}

    for search_query in search_queries:
        try:
            semantic_docs = vector_store.similarity_search(search_query, k=k)
        except Exception:
            semantic_docs = []

        try:
            keyword_docs = bm25_retriever.invoke(search_query)[:k]
        except Exception:
            keyword_docs = []

        if trace is not None:
            trace["per_query"][search_query] = {
                "semantic": [_doc_brief(d) for d in semantic_docs],
                "keyword": [_doc_brief(d) for d in keyword_docs],
            }

        # Reciprocal-rank fusion balances semantic and exact-keyword matches.
        for ranked_docs in (semantic_docs, keyword_docs):
            for rank, doc in enumerate(ranked_docs, start=1):
                key = _document_key(doc)
                documents_by_key[key] = doc
                scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)

    ranked_keys = sorted(scores, key=scores.get, reverse=True)
    fused = [(documents_by_key[key], scores[key]) for key in ranked_keys]

    if trace is not None:
        trace["fused"] = [
            {**_doc_brief(doc), "rrf": round(score, 5)}
            for doc, score in fused
        ]

    return [doc for doc, _ in fused]


def _rerank_identifier_matches(docs, identifiers):
    """Prioritize exact identifier matches when a query contains one."""
    if not identifiers:
        return docs

    def score(doc):
        normalized_text = re.sub(r"[^A-Z0-9]", "", doc.page_content.upper())
        return max(
            (1 if identifier in normalized_text else 0 for identifier in identifiers),
            default=0,
        )

    return sorted(docs, key=score, reverse=True)


def _format_context(docs, max_chars=12000):
    """Keep source metadata attached to every retrieved text segment."""
    parts = []
    used = 0

    for doc in docs:
        metadata = doc.metadata or {}
        part = (
            f"[Source: {metadata.get('source', 'Unknown')} | "
            f"Page: {metadata.get('page', 'Unknown')}]\n"
            f"{doc.page_content.strip()}"
        )

        remaining = max_chars - used
        if remaining <= 0:
            break
        if len(part) > remaining:
            part = part[:remaining]

        parts.append(part)
        used += len(part) + 2

    return "\n\n".join(parts)


# --------------------------------------------------
# EVIDENCE MATCHING
# --------------------------------------------------

_MATCH_TRANSLATION = str.maketrans({
    "‘": "'", "’": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "″": '"',
    "-": " ", "‐": " ", "‑": " ", "‒": " ",
    "–": " ", "—": " ", "―": " ", "−": " ",
    " ": " ", " ": " ", " ": " ",
    "​": "", "‌": "", "‍": "", "﻿": "",
})

_ELLIPSIS_PATTERN = re.compile(r"\.\.\.|…|\.\s\.")


def _match_text(text):
    """Normalize text for evidence comparison only.

    Unifies quote characters, dashes and whitespace so that formatting
    differences do not affect matching. Content is compared lowercase.
    """
    return " ".join(
        str(text).translate(_MATCH_TRANSLATION).lower().split()
    )


def _evidence_fragments(evidence):
    """Split a quotation on ellipses into individually verifiable fragments."""
    fragments = [
        fragment
        for fragment in (
            _match_text(part)
            for part in _ELLIPSIS_PATTERN.split(str(evidence))
        )
        if len(fragment) >= 15
    ]

    # Very short quotations cannot be split into 15-char fragments.
    # Keep the whole quotation as a single fragment when it is long
    # enough to be meaningful on its own.
    if not fragments:
        whole = _match_text(evidence)
        if len(whole) >= 8:
            fragments = [whole]

    return fragments


def _evidence_matches(evidence, doc):
    """Verify that a quotation genuinely appears in a retrieved chunk.

    Formatting differences (case, quotes, dashes, whitespace, ellipses)
    are tolerated, but every ellipsis-separated fragment must appear
    verbatim in the chunk and together they must cover at least half of
    the quotation. Paraphrased or fabricated evidence fails.
    """
    if not isinstance(evidence, str) or not evidence.strip():
        return False

    fragments = _evidence_fragments(evidence)
    if not fragments:
        return False

    chunk_text = _match_text(doc.page_content)
    matched_chars = 0
    for fragment in fragments:
        if fragment not in chunk_text:
            return False
        matched_chars += len(fragment)

    evidence_length = len(_match_text(evidence))
    return matched_chars / max(evidence_length, 1) >= 0.5


# --------------------------------------------------
# DOCUMENT QUESTION ANSWERING
# --------------------------------------------------

def answer_question(vector_store, bm25_retriever, query,
                    return_trace=False):
    identifiers = extract_identifiers(query)
    trace = {} if return_trace else None
    results = _retrieve_hybrid(
        vector_store, bm25_retriever, query, trace=trace
    )
    results = _rerank_identifier_matches(results, identifiers)
    results = _rerank_salient_groups(
        results, _numeral_form_groups(query)
    )
    results = results[:10]

    if trace is not None:
        trace["identifiers"] = identifiers
        trace["final_chunks"] = [
            _doc_brief(doc) for doc in results
        ]

    print("\n===== HYBRID RETRIEVAL RESULTS =====")
    for index, doc in enumerate(results, start=1):
        metadata = doc.metadata or {}
        print(f"\nRESULT {index}")
        print("Source:", metadata.get("source", "Unknown"))
        print("Page:", metadata.get("page", "Unknown"))
        print("-" * 40)
        print(doc.page_content[:1200])

    if not results:
        answer = "The provided documents do not contain this information."
        if return_trace:
            trace["context_chars"] = 0
            trace["answer"] = answer
            return answer, [], trace
        return answer, []

    context = _format_context(results, max_chars=16000)

    if trace is not None:
        trace["context_chars"] = len(context)

    prompt = f"""
You are QuillQuery, an AI-powered document intelligence assistant.

Answer the user's question using ONLY the document context below.

STRICT SOURCE-GROUNDING RULES:
1. Never invent, assume, or supplement missing information with outside knowledge.
2. If the context does not contain enough evidence, say:
   "The provided documents do not contain this information."
3. Match evidence to the actual subject, identifier, section, or entity asked about.
   A chunk that merely mentions a related topic is not sufficient evidence.
4. Preserve names, identifiers, numbers, dates, units, and terminology exactly.
5. Do not calculate or claim totals unless the source explicitly states them.
   If the user asks for a calculation, label it clearly as a calculation and show it.
6. If retrieved chunks disagree, state the discrepancy rather than silently choosing.
7. Cite factual claims using only source names and page numbers present in context.
8. Never create fake source names or page numbers.

TABLE AND STRUCTURED-DATA RULES:
9. When answering from a table, first identify the column headers and their order.
10. Map each row's values to those headers strictly by position. Do not infer a value's
    meaning from nearby values or from general knowledge.
11. Keep adjacent numeric columns separate, even when their values look similar.
12. Do not shift values between columns, omit columns, or combine columns.
13. If the extracted text makes the row-to-column alignment genuinely ambiguous,
    say which values cannot be assigned confidently instead of guessing.
14. When listing table rows, preserve the source's row order and include the relevant
    headers so each value's meaning is clear.

FORMATTING:
- Use a concise table for tabular questions and bullets for explanatory questions.
- For "how many" or "list" questions, enumerate the relevant items from the
  context first, then give the count or list. Count only items that
  genuinely belong to the asked-about group.
- Include source citations beside the relevant answer or at the end.
- Do not include unsupported details.

CITATION FORMAT:
[Source: filename, Page: number]

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{query}

ANSWER:
"""

    response = llm.invoke(
        prompt,
        max_tokens=8192,
        reasoning_effort="low",
    )
    answer = response.content

    sources = []
    seen_sources = set()
    for doc in results:
        metadata = doc.metadata or {}
        source = (
            metadata.get("source", "Unknown"),
            metadata.get("page", "Unknown"),
        )
        if source not in seen_sources:
            seen_sources.add(source)
            sources.append(source)

    if return_trace:
        trace["answer"] = answer
        trace["sources"] = sources
        return answer, sources, trace

    return answer, sources


# --------------------------------------------------
# MCQ GENERATION
# --------------------------------------------------


# --------------------------------------------------
# QUIZ RETRIEVAL
# --------------------------------------------------

_QUIZ_POOL_K = 24
_QUIZ_FINAL_K = 14
_QUIZ_CONTEXT_CHARS = 14000

_QUIZ_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for",
    "with", "by", "is", "are", "was", "were", "be", "been", "what",
    "which", "who", "how", "why", "when", "where", "that", "this",
    "it", "its", "as", "at", "from", "into", "about", "their", "they",
    "them", "you", "your", "we", "our", "i", "me", "my", "do", "does",
    "did", "can", "could", "should", "would", "will", "shall", "may",
})


def _content_tokens(text):
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(text).lower())
        if token not in _QUIZ_STOPWORDS and len(token) > 1
    }


def _retrieve_scored(vector_store, bm25_retriever, query, k):
    """Hybrid retrieval returning (document, rrf_score) pairs."""
    scores = {}
    documents_by_key = {}

    for search_query in expand_query(query):
        try:
            semantic_docs = vector_store.similarity_search(search_query, k=k)
        except Exception:
            semantic_docs = []

        try:
            keyword_docs = bm25_retriever.invoke(search_query)[:k]
        except Exception:
            keyword_docs = []

        for ranked_docs in (semantic_docs, keyword_docs):
            for rank, doc in enumerate(ranked_docs, start=1):
                key = _document_key(doc)
                documents_by_key[key] = doc
                scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)

    return [
        (documents_by_key[key], score)
        for key, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)
    ]


def _topic_coverage(query, doc):
    """Fraction of the query's content tokens present in the chunk."""
    query_tokens = _content_tokens(query)
    if not query_tokens:
        return 0.0
    doc_tokens = _content_tokens(doc.page_content)
    return len(query_tokens & doc_tokens) / len(query_tokens)


def _token_jaccard(doc_a, doc_b):
    tokens_a = _content_tokens(doc_a.page_content)
    tokens_b = _content_tokens(doc_b.page_content)
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _retrieve_quiz_docs(vector_store, bm25_retriever, topic):
    """Broad hybrid candidate pool, relevance rerank, near-deduplication.

    Returns (docs, scores) where scores[i] is the combined relevance
    score used for ranking. Domain-agnostic: uses only token overlap
    between the topic and each chunk plus the hybrid rank signal.
    """
    # Broaden the BM25 pool for this call only, then restore.
    previous_k = getattr(bm25_retriever, "k", None)
    try:
        bm25_retriever.k = _QUIZ_POOL_K
        candidates = _retrieve_scored(
            vector_store, bm25_retriever, topic, k=_QUIZ_POOL_K
        )
    finally:
        if previous_k is not None:
            bm25_retriever.k = previous_k

    if not candidates:
        return [], []

    # Keep the strongest hybrid candidates, then rerank by topical relevance.
    shortlist = candidates[: _QUIZ_FINAL_K * 3]
    max_rrf = max(score for _, score in shortlist) or 1.0

    reranked = []
    for doc, rrf_score in shortlist:
        coverage = _topic_coverage(topic, doc)
        phrase_bonus = 0.5 if _match_text(topic) in _match_text(doc.page_content) else 0.0
        relevance = min(coverage + phrase_bonus, 1.5)
        combined = 0.5 * (rrf_score / max_rrf) + 0.5 * (relevance / 1.5)
        reranked.append((doc, combined, rrf_score, relevance))

    reranked.sort(key=lambda item: item[1], reverse=True)

    # Greedy near-dedup: skip chunks that are near-identical to an
    # already-selected chunk (overlapping splitter output, repeated text).
    selected = []
    for doc, combined, rrf_score, relevance in reranked:
        if any(_token_jaccard(doc, kept[0]) > 0.8 for kept in selected):
            continue
        selected.append((doc, combined))
        if len(selected) >= _QUIZ_FINAL_K:
            break

    docs = [item[0] for item in selected]
    scores = [item[1] for item in selected]

    print("\n===== QUIZ RETRIEVAL =====")
    print("Topic:", topic)
    print("Hybrid candidates scored:", len(candidates))
    print("Final chunks:", len(docs))
    for index, (doc, score) in enumerate(zip(docs, scores), start=1):
        metadata = doc.metadata or {}
        preview = " ".join(doc.page_content.split())[:90]
        print(
            f"  #{index:02d} score={score:.3f} "
            f"{metadata.get('source', 'Unknown')} p{metadata.get('page', '?')} "
            f"| {preview}"
        )
    print("==========================\n")

    return docs, scores


def _build_quiz_context(docs, max_chars=_QUIZ_CONTEXT_CHARS):
    """Format chunks with stable CHUNK-NN ids for citation mapping."""
    parts = []
    chunk_map = {}
    used = 0

    for index, doc in enumerate(docs, start=1):
        chunk_id = f"CHUNK-{index:02d}"
        metadata = doc.metadata or {}
        part = (
            f"[{chunk_id} | Source: {metadata.get('source', 'Unknown')} | "
            f"Page: {metadata.get('page', 'Unknown')}]\n"
            f"{doc.page_content.strip()}"
        )

        remaining = max_chars - used
        if remaining <= 0:
            break
        if len(part) > remaining:
            part = part[:remaining]

        chunk_map[chunk_id] = doc
        parts.append(part)
        used += len(part) + 2

    return "\n\n".join(parts), chunk_map


# --------------------------------------------------
# LLM JSON INVOCATION
# --------------------------------------------------

def _content_to_text(content):
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts).strip()
    if isinstance(content, str):
        return content.strip()
    return str(content).strip() if content is not None else ""


def _parse_json_response(response, stage):
    """Parse a ChatGroq response and provide useful diagnostics on failure."""
    raw_text = _content_to_text(getattr(response, "content", ""))

    cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("The JSON root must be an object.")
        return parsed
    except json.JSONDecodeError:
        # Tolerate harmless text surrounding a JSON object, if present.
        first = cleaned.find("{")
        last = cleaned.rfind("}")
        if first >= 0 and last > first:
            try:
                parsed = json.loads(cleaned[first:last + 1])
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass

    finish_reason = getattr(response, "response_metadata", {}).get(
        "finish_reason", "unknown"
    )
    preview = repr(raw_text[:1200]) if raw_text else "<empty response content>"
    print(f"\n===== {stage.upper()} RESPONSE DEBUG =====")
    print("Finish reason:", finish_reason)
    print("Response content:", preview)
    raise ValueError(
        f"{stage} did not return a JSON object. "
        f"Finish reason: {finish_reason}. Response preview: {preview}"
    )


def _is_retryable_api_error(exc):
    """True only for recoverable generation failures worth one retry:
    Groq JSON-mode validation failures and per-minute rate limiting."""
    message = str(exc)
    if (
        "json_validate_failed" in message
        or "Failed to validate JSON" in message
    ) and type(exc).__name__ in {"BadRequestError", "APIStatusError"}:
        return True
    if (
        "rate_limit_exceeded" in message
        or "Rate limit" in message
        or "Error code: 429" in message
    ):
        return True
    return False


def _invoke_json_llm(prompt, stage, max_tokens=8192):
    """Invoke the LLM in JSON mode with diagnostics and one safe retry.

    max_tokens is raised because gpt-oss-120b is a reasoning model that
    consumes thousands of reasoning tokens before emitting JSON; the
    provider default truncates responses into invalid/empty output
    (surfacing as json_validate_failed 400s). reasoning_effort="low"
    keeps generation inside the account's tokens-per-minute budget while
    the independent verification pass preserves quality control.
    """
    for attempt in (1, 2):
        try:
            response = llm.invoke(
                prompt,
                response_format={"type": "json_object"},
                max_tokens=max_tokens,
                reasoning_effort="low",
            )
        except Exception as exc:
            if attempt == 1 and _is_retryable_api_error(exc):
                wait = 65 if "rate_limit" in str(exc) or "429" in str(exc) or "413" in str(exc) else 0
                if wait:
                    print(f"{stage}: rate limited; waiting {wait}s before one retry.")
                    time.sleep(wait)
                else:
                    print(
                        f"{stage}: recoverable JSON-mode API error "
                        f"({type(exc).__name__}: {str(exc)[:160]}); retrying once."
                    )
                continue
            raise

        metadata = getattr(response, "response_metadata", {}) or {}
        usage = getattr(response, "usage_metadata", None)
        print(
            f"{stage}: finish_reason={metadata.get('finish_reason', 'unknown')} "
            f"usage={usage}"
        )
        return _parse_json_response(response, stage)

    raise RuntimeError(f"{stage} failed after retry")


# --------------------------------------------------
# MCQ GENERATION
# --------------------------------------------------

_QUIZ_VALID_DIFFICULTIES = {"intermediate", "advanced", "challenging"}


def _difficulty_plan(count):
    """Difficulty balance. For five questions: 1 intermediate, 3 advanced,
    and 1 challenging question."""
    if count == 1:
        return {"intermediate": 1}
    if count == 2:
        return {"intermediate": 1, "advanced": 1}
    intermediate = max(1, int(count * 0.30))
    challenging = max(1, int(count * 0.20))
    advanced = count - intermediate - challenging
    return {
        "intermediate": intermediate,
        "advanced": advanced,
        "challenging": challenging,
    }


def _validate_quiz_candidates(questions, chunk_map, excluded_keys):
    """Structural + chunk-id + evidence validation for raw candidates.

    Returns (valid_questions, rejection_counts). Each valid question keeps
    the chunk_id and resolved source/page from the actual document chunk.
    """
    valid_questions = []
    rejection_counts = {}

    def reject(reason):
        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1

    for question in questions:
        if not isinstance(question, dict):
            reject("not_a_dict")
            continue

        options = question.get("options")
        if not isinstance(options, dict) or set(options.keys()) != {"A", "B", "C", "D"}:
            reject("bad_options")
            continue
        if not all(
            isinstance(options[key], str) and options[key].strip()
            for key in ("A", "B", "C", "D")
        ):
            reject("empty_option")
            continue
        if question.get("answer") not in {"A", "B", "C", "D"}:
            reject("bad_answer_key")
            continue
        if question.get("difficulty") not in _QUIZ_VALID_DIFFICULTIES:
            reject("bad_difficulty")
            continue
        if not isinstance(question.get("question"), str) or not question["question"].strip():
            reject("empty_question")
            continue
        if not isinstance(question.get("explanation"), str) or not question["explanation"].strip():
            reject("empty_explanation")
            continue

        chunk_id = question.get("chunk_id")
        evidence = question.get("evidence")
        if not isinstance(chunk_id, str) or chunk_id not in chunk_map:
            reject("bad_chunk_id")
            continue
        if not isinstance(evidence, str) or not evidence.strip():
            reject("missing_evidence")
            continue

        doc = chunk_map[chunk_id]
        metadata = doc.metadata or {}
        if not _evidence_matches(evidence, doc):
            reject("evidence_not_in_chunk")
            continue

        normalized_question = _match_text(question["question"])
        evidence_key = (
            chunk_id,
            _match_text(evidence),
            question["answer"],
        )
        if normalized_question in excluded_keys["questions"] or evidence_key in excluded_keys["evidence"]:
            reject("duplicate")
            continue

        excluded_keys["questions"].add(normalized_question)
        excluded_keys["evidence"].add(evidence_key)

        valid_questions.append({
            "question": question["question"].strip(),
            "options": {key: options[key].strip() for key in ("A", "B", "C", "D")},
            "answer": question["answer"],
            "difficulty": question["difficulty"],
            "explanation": question["explanation"].strip(),
            "evidence": evidence.strip(),
            "source": metadata.get("source", "Unknown"),
            "page": metadata.get("page", "Unknown"),
            "chunk_id": chunk_id,
        })

    return valid_questions, rejection_counts


def _verification_prompt(verify_context, slim_candidates):
    return f"""
You are an independent examination-question reviewer.

Review EVERY candidate MCQ using ONLY the document context.
Inspect each of the four options individually against the context.

For each candidate, decide accept or reject. Reject a question if:
1. Its marked answer is not directly supported by the context.
2. More than one option could reasonably be correct.
3. Its evidence does not support the marked answer.
4. It requires outside knowledge or undocumented assumptions.
5. Its wording is ambiguous or misleading.
6. Its difficulty label does not match the reasoning required.
7. It is simple fact recall labelled advanced or challenging.
8. Any distractor is implausible, off-category, or trivially eliminable.

Return ONLY a valid JSON object, with no markdown or extra prose:
{{
  "decisions": [
    {{
      "index": 0,
      "accepted": true,
      "answer_correct": true,
      "single_correct_option": true,
      "evidence_supported": true,
      "distractor_quality": "good",
      "clarity": "clear",
      "actual_difficulty": "advanced",
      "reason": "Brief justification."
    }}
  ]
}}

Use zero-based indices from the candidate list. Include one decision for
every candidate. Do not accept a question just to fill the requested count.

DOCUMENT CONTEXT:
{verify_context}

CANDIDATE QUESTIONS:
{json.dumps(slim_candidates, ensure_ascii=False)}
"""


def _verify_quiz_candidates(chunk_map, candidates):
    """Independent per-question verification with structured decisions.

    The verifier only receives the chunks actually cited by the candidates,
    which keeps the request small enough for the provider's token limits.
    """
    cited_ids = []
    for candidate in candidates:
        chunk_id = candidate.get("chunk_id")
        if chunk_id in chunk_map and chunk_id not in cited_ids:
            cited_ids.append(chunk_id)

    parts = []
    for chunk_id in cited_ids:
        doc = chunk_map[chunk_id]
        metadata = doc.metadata or {}
        parts.append(
            f"[{chunk_id} | Source: {metadata.get('source', 'Unknown')} | "
            f"Page: {metadata.get('page', 'Unknown')}]\n"
            f"{doc.page_content.strip()}"
        )
    verify_context = "\n\n".join(parts)[:_QUIZ_CONTEXT_CHARS]

    # Verify in batches so each request stays within provider token limits.
    accepted = set()
    batch_size = 10
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start:start + batch_size]
        slim_candidates = [
            {
                "question": c["question"],
                "options": c["options"],
                "answer": c["answer"],
                "difficulty": c["difficulty"],
                "chunk_id": c["chunk_id"],
                "evidence": c["evidence"],
            }
            for c in batch
        ]
        # Rebuild the prompt per batch (indices are batch-local).
        batch_prompt = _verification_prompt(verify_context, slim_candidates)
        verification = _invoke_json_llm(
            batch_prompt, f"Quiz verification (batch {start // batch_size + 1})"
        )

        decisions = verification.get("decisions")
        if not isinstance(decisions, list):
            raise ValueError("Quiz verification returned an invalid decisions list.")

        print(f"Verification decisions (batch starting at {start}):")
        for decision in decisions:
            if not isinstance(decision, dict):
                continue
            local_index = decision.get("index")
            if (
                isinstance(local_index, int)
                and not isinstance(local_index, bool)
                and 0 <= local_index < len(batch)
            ):
                ok = decision.get("accepted") is True
                print(
                    f"  [{start + local_index}] {'ACCEPT' if ok else 'REJECT'} "
                    f"| reason: {decision.get('reason', '')} "
                    f"| actual_difficulty: {decision.get('actual_difficulty', '?')}"
                )
                if ok:
                    accepted.add(start + local_index)

    return [candidates[i] for i in sorted(accepted)]


def _generation_prompt(topic, candidate_target, difficulty_plan, context,
                       excluded_questions=None, unused_only=False):
    excluded_block = ""
    if excluded_questions:
        excluded_block = (
            "\nALREADY GENERATED — do NOT repeat these questions, facts, "
            "or knowledge targets:\n"
            + json.dumps(excluded_questions, ensure_ascii=False)
            + "\n"
        )

    scope_line = (
        "Use ONLY the supplied document context."
        if not unused_only
        else "The context below contains ONLY previously unused document "
             "chunks. Every question MUST draw its evidence from these "
             "chunks."
    )

    return f"""
You are QuillQuery, an expert assessment designer.

Generate up to {candidate_target} high-quality multiple-choice question
candidates {scope_line}
Do not return more than {candidate_target} questions.

TOPIC: {topic}

DIFFICULTY DISTRIBUTION (approximate, across all candidates):
{json.dumps(difficulty_plan)}
{excluded_block}
QUESTION QUALITY REQUIREMENTS:

INTERMEDIATE:
- Test understanding of concepts, principles, and relationships.
- Avoid simple definition-recall questions wherever possible.

ADVANCED:
- Test application, comparison, reasoning, and interpretation.
- Ask learners to apply a documented concept to a new situation.
- Include plausible distractors based on common conceptual mistakes.
- Must require genuine reasoning, not simple recall with an advanced label.

CHALLENGING:
- Require multiple reasoning steps, analysis of conditions, or careful
  interpretation of document details.
- Use edge cases only when the document provides enough information.
- Do not introduce assumptions or facts absent from the document.

GENERAL RULES:
- Every question must be answerable from the supplied context.
- Each question must have exactly four options: A, B, C, and D.
- Exactly one option must be unambiguously correct.
- All four options must be plausible and from the same conceptual category.
- Avoid trivial wording tricks, vague questions, and ambiguous negatives.
- Do not ask which fact is NOT mentioned unless the supplied context is
  sufficiently comprehensive to establish that absence.
- Do not treat related topics as belonging to the same category unless the
  document explicitly establishes that relationship.
- Do not invent algorithms, examples, values, conditions, or terminology.
- Base different questions on DIFFERENT chunks or different facts wherever
  possible. Do not generate several questions from the same sentence.
- Avoid duplicate questions and questions testing the same fact.
- Generate fewer questions rather than lowering quality.

EVIDENCE REQUIREMENTS:
- For every question, copy the CHUNK-NN identifier of the chunk that
  contains your evidence.
- Provide a short, exact, CONTINUOUS quotation copied verbatim from that
  chunk. Do not join text from different places with ellipses.
- The quotation must directly support the correct answer.
- Do not invent, paraphrase, or fabricate quotations.
- Explain why the correct answer is correct.

Return ONLY a valid JSON object. Do not include markdown fences or prose.
Use this exact structure:
{{
  "questions": [
    {{
      "question": "Question text",
      "options": {{
        "A": "Option A",
        "B": "Option B",
        "C": "Option C",
        "D": "Option D"
      }},
      "answer": "A",
      "difficulty": "advanced",
      "explanation": "Reasoning supporting the correct answer.",
      "chunk_id": "CHUNK-03",
      "evidence": "Exact quotation copied from that chunk."
    }}
  ]
}}

DOCUMENT CONTEXT:
{context}
"""


def generate_mcqs(vector_store, bm25_retriever, topic, number_of_questions=5):
    """Generate, validate, and independently review document-grounded MCQs."""
    number_of_questions = max(1, min(int(number_of_questions), 20))

    docs, _scores = _retrieve_quiz_docs(vector_store, bm25_retriever, topic)
    if not docs:
        return []

    context, chunk_map = _build_quiz_context(docs)

    print("\n===== QUIZ PIPELINE DIAGNOSTICS =====")
    print("Topic:", topic)
    print("Retrieved chunks:", len(docs))
    print("Context chars:", len(context))

    difficulty_plan = _difficulty_plan(number_of_questions)
    candidate_target = min(2 * number_of_questions, 20)

    excluded = {"questions": set(), "evidence": set()}
    all_candidates = []

    def run_generation(context_text, excluded_questions,
                       candidate_count, label):
        prompt = _generation_prompt(
            topic,
            candidate_count,
            _difficulty_plan(candidate_count),
            context_text,
            excluded_questions=excluded_questions,
            unused_only=(label == "recovery"),
        )
        result = _invoke_json_llm(prompt, f"Quiz generation ({label})")
        questions = result.get("questions", [])
        print(
            f"{label}: raw candidates returned by model:",
            len(questions) if isinstance(questions, list) else "invalid list",
        )
        if not isinstance(questions, list):
            raise ValueError("Quiz generation returned an invalid questions list.")
        return questions

    # ---- primary generation ----
    raw_questions = run_generation(
        context, None, candidate_target, "primary"
    )
    valid_questions, rejection_counts = _validate_quiz_candidates(
        raw_questions, chunk_map, excluded
    )
    print("Primary structural+evidence rejections:", rejection_counts)
    print("Primary evidence-validated candidates:", len(valid_questions))

    verified_questions = (
        _verify_quiz_candidates(chunk_map, valid_questions[:candidate_target])
        if valid_questions
        else []
    )
    print("Primary verified questions:", len(verified_questions))
    all_candidates.extend(verified_questions)

    # ---- single controlled recovery attempt ----
    if len(all_candidates) < number_of_questions:
        used_chunk_ids = {q["chunk_id"] for q in valid_questions}
        unused_docs = [
            doc for index, doc in enumerate(docs, start=1)
            if f"CHUNK-{index:02d}" not in used_chunk_ids
        ]

        if unused_docs:
            recovery_context, recovery_map = _build_quiz_context(unused_docs)
            missing = number_of_questions - len(all_candidates)
            recovery_target = min(2 * missing, 12)
            print(
                f"Recovery: {len(unused_docs)} unused chunks, "
                f"requesting up to {recovery_target} replacements"
            )
            recovery_raw = run_generation(
                recovery_context,
                [q["question"] for q in all_candidates],
                recovery_target,
                "recovery",
            )
            recovery_valid, recovery_rejections = _validate_quiz_candidates(
                recovery_raw, recovery_map, excluded
            )
            print("Recovery structural+evidence rejections:", recovery_rejections)
            print("Recovery evidence-validated candidates:", len(recovery_valid))
            if recovery_valid:
                recovery_verified = _verify_quiz_candidates(
                    recovery_map, recovery_valid[:recovery_target]
                )
                print("Recovery verified questions:", len(recovery_verified))
                all_candidates.extend(recovery_verified)
        else:
            print(
                "Recovery skipped: no unused chunks with supporting evidence; "
                "returning fewer questions."
            )

    # ---- difficulty-balanced selection ----
    selected = []
    for difficulty, count in difficulty_plan.items():
        matching = [q for q in all_candidates if q["difficulty"] == difficulty]
        selected.extend(matching[:count])

    for question in all_candidates:
        if question not in selected and len(selected) < number_of_questions:
            selected.append(question)

    final_questions = selected[:number_of_questions]
    print("Final questions returned:", len(final_questions))
    print("===== END QUIZ PIPELINE DIAGNOSTICS =====\n")
    return final_questions


# --------------------------------------------------
# LOCAL BACKEND TEST
# --------------------------------------------------

if __name__ == "__main__":
    documents = load_documents("documents")
    vector_store, bm25_retriever, total_chunks = create_vector_store(documents)

    print("Documents loaded:", len(documents))
    print("Chunks created:", total_chunks)

    while True:
        query = input("\nAsk QuillQuery (or type 'exit'): ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        answer, sources = answer_question(vector_store, bm25_retriever, query)

        print("\n===== ANSWER =====")
        print(answer)

        print("\n===== SOURCES =====")
        for source, page in sources:
            print(f"{source} | Page {page}")
