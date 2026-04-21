import os
import re
import math
import hashlib
from collections import Counter
from functools import lru_cache
from typing import Optional, TypedDict

import ollama


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_PATH = os.path.join(BASE_DIR, "data", "my_document.txt")

CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "tinyllama")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

# TinyLlama first defaults
PARENT_CHUNK_TOKENS = int(os.getenv("RAG_PARENT_CHUNK_TOKENS", "850"))
PARENT_CHUNK_OVERLAP = int(os.getenv("RAG_PARENT_CHUNK_OVERLAP", "100"))
CHILD_CHUNK_TOKENS = int(os.getenv("RAG_CHILD_CHUNK_TOKENS", "180"))
CHILD_CHUNK_OVERLAP = int(os.getenv("RAG_CHILD_CHUNK_OVERLAP", "35"))
SENTENCE_WINDOW_SIZE = int(os.getenv("RAG_SENTENCE_WINDOW_SIZE", "1"))

MAX_QUERY_VARIANTS = int(os.getenv("RAG_MAX_QUERY_VARIANTS", "4"))
LEXICAL_TOP_K = int(os.getenv("RAG_LEXICAL_TOP_K", "40"))
DENSE_TOP_K = int(os.getenv("RAG_DENSE_TOP_K", "40"))
FUSED_TOP_K = int(os.getenv("RAG_FUSED_TOP_K", "18"))
FINAL_TOP_K = int(os.getenv("RAG_FINAL_TOP_K", "3"))
MMR_FETCH_K = int(os.getenv("RAG_MMR_FETCH_K", "10"))
RRF_K = int(os.getenv("RAG_RRF_K", "60"))
MMR_LAMBDA = float(os.getenv("RAG_MMR_LAMBDA", "0.82"))
MAX_SUPPORT_SENTENCES = int(os.getenv("RAG_MAX_SUPPORT_SENTENCES", "4"))
MAX_PARENT_EXPANSION_RADIUS = int(os.getenv("RAG_PARENT_EXPANSION_RADIUS", "1"))

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "how", "i", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or", "our",
    "that", "the", "their", "them", "there", "these", "they", "this", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "why", "with", "would",
    "you", "your", "about", "into", "than", "then", "can", "could", "should", "do",
    "does", "did", "explain", "tell", "show", "give", "please", "want", "need",
    "know", "find", "understand", "question", "answer", "facts", "details", "detailed",
    "information", "info", "key", "role", "important", "mentioned", "mention",
    "document",
    "define", "defined", "definition", "period"
}

BAD_SUPPORT_PREFIXES = (
    "interestingly",
    "in conclusion",
    "overall",
    "to summarize",
    "summary",
)

WEAK_SENTENCE_PREFIXES = (
    "interestingly",
    "another factor",
    "a paradox emerges",
    "conflicting observations",
    "a critical misunderstanding",
    "finally",
    "in reality",
)

ANSWER_BEARING_MARKERS = (
    "because",
    "due to",
    "if ",
    "thus",
    "however",
    "which",
    "acts as",
    "require",
    "lead to",
    "rely primarily",
    "do not provide",
    "can partially compensate",
    "such as",
)

MONTH_WORDS = {
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
}

NUMBER_WORDS = {
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
}

SUPPORT_NOISE_TOKENS = {
    "always",
    "never",
    "guarantee",
    "guarantees",
    "guaranteed",
    "necessarily",
    "worth",
    "better",
    "best",
    "worse",
    "worst",
    "outcome",
    "outcomes",
    "exactly",
    "really",
}

ABSOLUTE_QUERY_TOKENS = {
    "always",
    "never",
    "guarantee",
    "guarantees",
    "guaranteed",
    "necessarily",
    "only",
    "all",
    "every",
    "completely",
    "entirely",
    "worth",
}

NEGATION_PATTERNS = (
    "does not",
    "do not",
    "did not",
    "is not",
    "are not",
    "cannot",
    "can't",
    "never",
    "fails to",
    "fail to",
    "without",
    "lack",
    "lacks",
    "insufficient",
    "less common",
    "rather than",
    "exceeds",
    "decline",
    "collapse",
)

HEDGE_PATTERNS = (
    "not necessarily",
    "may ",
    "might ",
    "often ",
    "sometimes ",
    "depending on",
    "either ",
    " while ",
    "however",
    "though",
    "although",
    "temporarily",
    "partially",
)

GENERIC_ENTITY_MODIFIERS = {
    "certain",
    "some",
    "several",
    "various",
    "many",
    "multiple",
    "different",
    "other",
    "local",
    "localized",
    "specific",
}

ENTITY_CLASS_TOKENS = {
    "species",
    "type",
    "types",
    "kind",
    "kinds",
    "region",
    "regions",
    "country",
    "countries",
    "city",
    "cities",
    "state",
    "states",
    "location",
    "locations",
    "population",
    "populations",
    "name",
    "names",
}

DISCOURSE_PREFIXES = (
    "however",
    "thus",
    "therefore",
    "overall",
    "indeed",
    "in reality",
    "moreover",
    "furthermore",
    "additionally",
)


class ParentChunk(TypedDict):
    parent_id: str
    text: str
    digest: str
    order: int


class ChildChunk(TypedDict):
    child_id: str
    parent_id: str
    text: str
    digest: str
    embedding: Optional[list[float]]
    tokens: list[str]
    term_freq: dict[str, int]
    length: int
    parent_order: int
    child_order: int


class RetrievalUnit(TypedDict):
    unit_id: str
    child_id: str
    parent_id: str
    level: str
    text: str
    embedding: Optional[list[float]]
    tokens: list[str]
    term_freq: dict[str, int]
    length: int


class DocumentIndex(TypedDict):
    file_id: str
    file_path: str
    file_mtime: float
    parents: list[ParentChunk]
    children: list[ChildChunk]
    units: list[RetrievalUnit]
    units_by_id: dict[str, RetrievalUnit]
    children_by_id: dict[str, ChildChunk]
    children_by_parent: dict[str, list[str]]
    parent_by_id: dict[str, ParentChunk]
    df: dict[str, int]
    num_docs: int
    avgdl: float


_DOC_INDEX: Optional[DocumentIndex] = None
_EMBED_CACHE: dict[str, Optional[list[float]]] = {}


# ---------- BASIC TEXT ----------
def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\b[a-zA-Z0-9']+\b", text.lower()) if len(t) > 1]


def normalize_token(token: str) -> str:
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("es") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and len(token) > 3:
        return token[:-1]
    return token


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"\n+|(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def estimate_token_count(text: str) -> int:
    return max(1, len(re.findall(r"\S+", text)))


def generate_digest(text: str) -> str:
    return hashlib.md5(text.encode("utf-8", "ignore")).hexdigest()


def dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.strip()
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def sentence_windows(sentences: list[str], window_size: int = 1) -> list[str]:
    if not sentences:
        return []

    windows: list[str] = []
    for i in range(len(sentences)):
        block = " ".join(sentences[i:i + window_size]).strip()
        if block:
            windows.append(block)
    return dedupe_keep_order(windows)


def chunk_text_by_tokens(
    text: str,
    target_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    sentences = split_sentences(text)
    if not sentences:
        return [text.strip()] if text.strip() else []

    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for sent in sentences:
        sent_tokens = estimate_token_count(sent)

        if current and current_tokens + sent_tokens > target_tokens:
            chunks.append("\n".join(current).strip())

            if overlap_tokens > 0:
                overlap: list[str] = []
                overlap_count = 0
                for prev in reversed(current):
                    prev_tokens = estimate_token_count(prev)
                    if overlap and overlap_count + prev_tokens > overlap_tokens:
                        break
                    overlap.insert(0, prev)
                    overlap_count += prev_tokens
                current = overlap
                current_tokens = sum(estimate_token_count(s) for s in current)
            else:
                current = []
                current_tokens = 0

        current.append(sent)
        current_tokens += sent_tokens

    if current:
        chunks.append("\n".join(current).strip())

    return [c for c in chunks if c]


# ---------- VECTOR ----------
def cosine(a: Optional[list[float]], b: Optional[list[float]]) -> float:
    if a is None or b is None or len(a) != len(b):
        return 0.0

    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))

    if na == 0.0 or nb == 0.0:
        return 0.0

    return dot / (na * nb)


# ---------- EMBEDDINGS ----------
def embed_text(text: str) -> Optional[list[float]]:
    if text in _EMBED_CACHE:
        return _EMBED_CACHE[text]

    try:
        resp = ollama.embed(model=EMBED_MODEL, input=text)

        vec: Optional[list[float]]
        embeddings = resp.get("embeddings")
        if isinstance(embeddings, list) and embeddings:
            first = embeddings[0]
            vec = first if isinstance(first, list) else None
        else:
            embedding = resp.get("embedding")
            vec = embedding if isinstance(embedding, list) else None
    except Exception:
        vec = None

    _EMBED_CACHE[text] = vec
    return vec


@lru_cache(maxsize=256)
def get_cached_query_embedding(query: str) -> Optional[list[float]]:
    return embed_text(query)


# ---------- BM25 ----------
def build_bm25_stats(units: list[RetrievalUnit]) -> tuple[dict[str, int], int, float]:
    df: Counter[str] = Counter()
    total_len = 0

    for unit in units:
        total_len += unit["length"]
        df.update(set(unit["tokens"]))

    num_docs = len(units)
    avgdl = (total_len / num_docs) if num_docs else 0.0
    return dict(df), num_docs, avgdl


def bm25_score(
    query: str,
    unit: RetrievalUnit,
    df: dict[str, int],
    num_docs: int,
    avgdl: float,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    q_tokens = tokenize(query)
    if not q_tokens or unit["length"] == 0 or num_docs == 0 or avgdl == 0:
        return 0.0

    score = 0.0
    tf = unit["term_freq"]
    doc_len = unit["length"]

    for term in q_tokens:
        freq = tf.get(term, 0)
        if freq == 0:
            continue

        term_df = df.get(term, 0)
        idf = math.log(1.0 + ((num_docs - term_df + 0.5) / (term_df + 0.5)))
        denom = freq + k1 * (1.0 - b + b * (doc_len / avgdl))
        score += idf * ((freq * (k1 + 1.0)) / denom)

    return score


# ---------- QUERY VARIANTS ----------
def keyword_fallback_variant(query: str) -> str:
    keywords = [t for t in tokenize(query) if t not in STOPWORDS]
    if not keywords:
        return query.strip()
    return " ".join(keywords[:8])


def generate_query_variants(query: str, max_variants: int = 4) -> list[str]:
    base = query.strip()
    tokens = tokenize(base)
    keywords = [t for t in tokens if t not in STOPWORDS]

    variants: list[str] = [base]

    if keywords:
        variants.append(" ".join(keywords[:8]))

    if len(keywords) >= 2:
        variants.append(" ".join(keywords[:4]) + " facts")

    if len(keywords) >= 3:
        variants.append(" ".join(keywords[:5]) + " explanation")

    if not keywords and base:
        variants.append(keyword_fallback_variant(base))

    return dedupe_keep_order([v for v in variants if v])[:max_variants]


# ---------- HIERARCHICAL INDEX ----------
def build_document_index(file_path: str) -> DocumentIndex:
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    file_id = os.path.basename(file_path)
    file_mtime = os.path.getmtime(file_path)

    parent_texts = chunk_text_by_tokens(
        text=text,
        target_tokens=PARENT_CHUNK_TOKENS,
        overlap_tokens=PARENT_CHUNK_OVERLAP,
    )

    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []
    units: list[RetrievalUnit] = []

    children_by_parent: dict[str, list[str]] = {}

    for parent_idx, parent_text in enumerate(parent_texts):
        parent_id = f"{file_id}::parent::{parent_idx}"
        parents.append(
            {
                "parent_id": parent_id,
                "text": parent_text,
                "digest": generate_digest(parent_text),
                "order": parent_idx,
            }
        )

        child_texts = chunk_text_by_tokens(
            text=parent_text,
            target_tokens=CHILD_CHUNK_TOKENS,
            overlap_tokens=CHILD_CHUNK_OVERLAP,
        )

        children_by_parent[parent_id] = []

        for child_idx, child_text in enumerate(child_texts):
            child_id = f"{parent_id}::child::{child_idx}"
            child_tokens = tokenize(child_text)
            child_tf = Counter(child_tokens)
            child_embedding = embed_text(child_text)

            children.append(
                {
                    "child_id": child_id,
                    "parent_id": parent_id,
                    "text": child_text,
                    "digest": generate_digest(child_text),
                    "embedding": child_embedding,
                    "tokens": child_tokens,
                    "term_freq": dict(child_tf),
                    "length": len(child_tokens),
                    "parent_order": parent_idx,
                    "child_order": child_idx,
                }
            )
            children_by_parent[parent_id].append(child_id)

            units.append(
                {
                    "unit_id": child_id,
                    "child_id": child_id,
                    "parent_id": parent_id,
                    "level": "child",
                    "text": child_text,
                    "embedding": child_embedding,
                    "tokens": child_tokens,
                    "term_freq": dict(child_tf),
                    "length": len(child_tokens),
                }
            )

            sents = split_sentences(child_text)
            for win_idx, win_text in enumerate(sentence_windows(sents, SENTENCE_WINDOW_SIZE)):
                win_tokens = tokenize(win_text)
                if not win_tokens:
                    continue

                units.append(
                    {
                        "unit_id": f"{child_id}::sentwin::{win_idx}",
                        "child_id": child_id,
                        "parent_id": parent_id,
                        "level": "sentence_window",
                        "text": win_text,
                        "embedding": embed_text(win_text),
                        "tokens": win_tokens,
                        "term_freq": dict(Counter(win_tokens)),
                        "length": len(win_tokens),
                    }
                )

    df, num_docs, avgdl = build_bm25_stats(units)

    parent_by_id = {p["parent_id"]: p for p in parents}
    children_by_id = {c["child_id"]: c for c in children}
    units_by_id = {u["unit_id"]: u for u in units}

    return {
        "file_id": file_id,
        "file_path": file_path,
        "file_mtime": file_mtime,
        "parents": parents,
        "children": children,
        "units": units,
        "units_by_id": units_by_id,
        "children_by_id": children_by_id,
        "children_by_parent": children_by_parent,
        "parent_by_id": parent_by_id,
        "df": df,
        "num_docs": num_docs,
        "avgdl": avgdl,
    }


def get_document_index() -> DocumentIndex:
    global _DOC_INDEX

    current_mtime = os.path.getmtime(FILE_PATH)

    if _DOC_INDEX is None or _DOC_INDEX["file_mtime"] != current_mtime:
        _DOC_INDEX = build_document_index(FILE_PATH)

    return _DOC_INDEX


# ---------- RETRIEVAL ----------
def lexical_rank(query: str, index: DocumentIndex) -> list[str]:
    scored: list[tuple[str, float]] = []
    for unit in index["units"]:
        score = bm25_score(
            query=query,
            unit=unit,
            df=index["df"],
            num_docs=index["num_docs"],
            avgdl=index["avgdl"],
        )
        if score > 0:
            scored.append((unit["unit_id"], score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [unit_id for unit_id, _ in scored[:LEXICAL_TOP_K]]


def dense_rank(query: str, index: DocumentIndex) -> list[str]:
    qvec = get_cached_query_embedding(query)
    if qvec is None:
        return []

    scored: list[tuple[str, float]] = []
    for unit in index["units"]:
        if unit["embedding"] is None:
            continue
        score = cosine(qvec, unit["embedding"])
        if score > 0:
            scored.append((unit["unit_id"], score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [unit_id for unit_id, _ in scored[:DENSE_TOP_K]]


def reciprocal_rank_fusion(rank_lists: list[list[str]], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rank_lists:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank))
    return scores


def fused_child_candidates(query: str, index: DocumentIndex) -> list[tuple[str, float]]:
    queries = generate_query_variants(query, MAX_QUERY_VARIANTS)

    rank_lists: list[list[str]] = []
    for q in queries:
        lex = lexical_rank(q, index)
        dense = dense_rank(q, index)
        if lex:
            rank_lists.append(lex)
        if dense:
            rank_lists.append(dense)

    if not rank_lists:
        return []

    fused_units = reciprocal_rank_fusion(rank_lists, k=RRF_K)

    child_scores: dict[str, float] = {}
    for unit_id, score in fused_units.items():
        unit = index["units_by_id"].get(unit_id)
        if unit is None:
            continue
        child_id = unit["child_id"]
        child_scores[child_id] = max(child_scores.get(child_id, 0.0), score)

    ranked_children = sorted(child_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked_children[:FUSED_TOP_K]


# ---------- DETERMINISTIC RERANK ----------
def child_overlap_features(query: str, text: str) -> tuple[float, float, float]:
    q_tokens = tokenize(query)
    t_tokens = tokenize(text)

    if not q_tokens or not t_tokens:
        return 0.0, 0.0, 0.0

    qset = set(q_tokens)
    tset = set(t_tokens)
    overlap = len(qset & tset) / max(1, len(qset))

    phrase_bonus = 0.0
    q_string = " ".join(q_tokens)
    t_string = " ".join(t_tokens)
    if q_string and q_string in t_string:
        phrase_bonus = 1.0

    keyword_tokens = [t for t in q_tokens if t not in STOPWORDS]
    keyword_hits = sum(1 for t in keyword_tokens if t in tset)
    keyword_coverage = keyword_hits / max(1, len(set(keyword_tokens)))

    return overlap, phrase_bonus, keyword_coverage


def deterministic_rerank_candidates(
    query: str,
    child_candidates: list[tuple[str, float]],
    index: DocumentIndex,
) -> dict[str, float]:
    qvec = get_cached_query_embedding(query)
    out: dict[str, float] = {}

    for child_id, fused_score in child_candidates:
        chunk = index["children_by_id"][child_id]

        overlap, phrase_bonus, keyword_coverage = child_overlap_features(query, chunk["text"])
        dense = cosine(qvec, chunk["embedding"]) if qvec is not None else 0.0

        score = (
            0.42 * fused_score +
            0.23 * overlap +
            0.20 * keyword_coverage +
            0.10 * dense +
            0.05 * phrase_bonus
        )
        out[child_id] = score

    return out


# ---------- DIVERSITY ----------
def mmr_select_children(
    child_scores: dict[str, float],
    index: DocumentIndex,
    k: int = 3,
    fetch_k: int = 10,
    lambda_param: float = 0.82,
) -> list[str]:
    ranked = sorted(child_scores.items(), key=lambda x: x[1], reverse=True)
    candidates = [child_id for child_id, _ in ranked[:fetch_k]]

    selected: list[str] = []
    remaining = candidates[:]

    while remaining and len(selected) < k:
        best_child_id: Optional[str] = None
        best_val = -1e9

        for child_id in remaining:
            score = child_scores.get(child_id, 0.0)
            child_vec = index["children_by_id"][child_id]["embedding"]

            if not selected:
                diversity_penalty = 0.0
            else:
                sims = []
                for chosen_id in selected:
                    chosen_vec = index["children_by_id"][chosen_id]["embedding"]
                    sims.append(cosine(child_vec, chosen_vec))
                diversity_penalty = max(sims) if sims else 0.0

            val = lambda_param * score - (1.0 - lambda_param) * diversity_penalty
            if val > best_val:
                best_val = val
                best_child_id = child_id

        if best_child_id is None:
            break

        selected.append(best_child_id)
        remaining.remove(best_child_id)

    return selected


# ---------- CONTEXT BUILDING ----------
def expand_child_context(index: DocumentIndex, child_id: str, radius: int = 1) -> str:
    child = index["children_by_id"][child_id]
    parent_id = child["parent_id"]
    ordered_ids = index["children_by_parent"].get(parent_id, [])
    if not ordered_ids:
        return child["text"]

    try:
        pos = ordered_ids.index(child_id)
    except ValueError:
        return child["text"]

    lo = max(0, pos - radius)
    hi = min(len(ordered_ids), pos + radius + 1)
    texts = [index["children_by_id"][cid]["text"] for cid in ordered_ids[lo:hi]]
    return "\n".join(texts).strip()


def build_evidence_blocks(index: DocumentIndex, selected_child_ids: list[str]) -> list[str]:
    blocks: list[str] = []
    for child_id in selected_child_ids:
        context_text = expand_child_context(index, child_id, radius=MAX_PARENT_EXPANSION_RADIUS)
        if context_text:
            blocks.append(context_text)
    return blocks


def build_sentence_bm25_stats(sentences: list[str]) -> tuple[dict[str, int], int, float]:
    units: list[RetrievalUnit] = []
    for i, s in enumerate(sentences):
        toks = tokenize(s)
        if not toks:
            continue
        units.append(
            {
                "unit_id": f"sent::{i}",
                "child_id": f"sent::{i}",
                "parent_id": f"sent::{i}",
                "level": "sentence",
                "text": s,
                "embedding": None,
                "tokens": toks,
                "term_freq": dict(Counter(toks)),
                "length": len(toks),
            }
        )
    return build_bm25_stats(units)


def is_weak_sentence(sent: str) -> bool:
    s = sent.strip()
    low = s.lower()
    toks = tokenize(s)

    if not s:
        return True

    # Reject likely document titles / headers.
    if s == s.title() and (len(toks) <= 12 or ":" in s):
        return True

    if low.startswith(BAD_SUPPORT_PREFIXES):
        return True

    if low.startswith(WEAK_SENTENCE_PREFIXES):
        # Keep detailed claim sentences even if they use discourse markers.
        if ":" in s and len(toks) >= 9:
            return False
        if any(marker in low for marker in ANSWER_BEARING_MARKERS):
            return False
        return True

    if len(toks) < 6:
        return True

    return False


def classify_query(query: str) -> str:
    q = query.strip().lower()

    if (
        query_requests_months(q)
        or query_requests_explicit_value(q)
        or query_requests_named_entity_detail(q)
        or any(
            phrase in q
            for phrase in (
                "what is the exact",
                "which exact",
                "what exact",
                "how far",
                "how many",
                "how much",
                "what percentage",
                "which percentage",
                "what rate",
                "which rate",
                "what average",
                "which average",
            )
        )
    ):
        return "specific_fact"

    if q.startswith(("does ", "do ", "did ", "is ", "are ", "can ", "has ", "have ", "was ", "were ")):
        return "yes_no"

    if q.startswith("why ") or q.startswith("how "):
        return "explanation"

    return "fact"


def parse_evidence_entries(evidence: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for raw in evidence.splitlines():
        line = raw.strip()
        if not line:
            continue

        match = re.match(r"^\[(\d+)\]\s*(.*)$", line)
        if match:
            citation = f"[{match.group(1)}]"
            text = match.group(2).strip()
        else:
            citation = f"[{len(entries) + 1}]"
            text = line

        if text:
            entries.append((citation, text))

    return entries


def query_content_token_list(query: str, include_support_noise: bool = False) -> list[str]:
    ignored = set() if include_support_noise else SUPPORT_NOISE_TOKENS
    ignored_norm = {normalize_token(t) for t in ignored}
    return [
        normalize_token(t)
        for t in tokenize(query)
        if t not in STOPWORDS and normalize_token(t) not in ignored_norm
    ]


def query_content_tokens(query: str, include_support_noise: bool = False) -> set[str]:
    return set(query_content_token_list(query, include_support_noise=include_support_noise))


def evidence_support_score(query: str, evidence_lines: list[str]) -> float:
    if not evidence_lines:
        return 0.0

    q_keywords = query_content_tokens(query)
    if not q_keywords:
        return 0.0

    joined_tokens = {
        normalize_token(t)
        for t in tokenize(" ".join(evidence_lines))
    }
    covered = sum(1 for t in q_keywords if t in joined_tokens)
    return covered / max(1, len(q_keywords))


def dense_evidence_support_score(query: str, evidence_lines: list[str]) -> float:
    if not evidence_lines:
        return 0.0

    qvec = get_cached_query_embedding(query)
    if qvec is None:
        return 0.0

    best = 0.0
    for line in evidence_lines:
        best = max(best, cosine(qvec, embed_text(line)))
    return best


def combined_evidence_support_score(query: str, evidence_lines: list[str]) -> float:
    lexical = evidence_support_score(query, evidence_lines)
    dense = dense_evidence_support_score(query, evidence_lines)
    return max(lexical, 0.65 * lexical + 0.35 * dense)


def query_content_bigrams(query: str) -> set[tuple[str, str]]:
    tokens = query_content_token_list(query)
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def query_focus_bigram(query: str) -> Optional[tuple[str, str]]:
    tokens = query_content_token_list(query)
    if len(tokens) < 2:
        return None
    return tokens[0], tokens[1]


def line_bigram_hits(query: str, line: str) -> int:
    q_bigrams = query_content_bigrams(query)
    if not q_bigrams:
        return 0

    line_tokens = [normalize_token(t) for t in tokenize(line)]
    line_bigrams = {(line_tokens[i], line_tokens[i + 1]) for i in range(len(line_tokens) - 1)}
    return len(q_bigrams & line_bigrams)


def line_has_focus_bigram(query: str, line: str) -> bool:
    focus = query_focus_bigram(query)
    if focus is None:
        return False

    line_tokens = [normalize_token(t) for t in tokenize(line)]
    line_bigrams = {(line_tokens[i], line_tokens[i + 1]) for i in range(len(line_tokens) - 1)}
    return focus in line_bigrams


def line_has_focus_terms(query: str, line: str) -> bool:
    focus = query_focus_bigram(query)
    if focus is None:
        return False

    line_tokens = {normalize_token(t) for t in tokenize(line)}
    return focus[0] in line_tokens and focus[1] in line_tokens


def has_explicit_numeric_value(text: str) -> bool:
    low = text.lower()
    if re.search(r"\d", low):
        return True
    if any(re.search(rf"\b{word}\b", low) for word in NUMBER_WORDS):
        return True
    return False


def has_explicit_month_value(text: str) -> bool:
    low = text.lower()
    words = set(re.findall(r"\b[a-z]+\b", low))

    if any(month in words for month in (MONTH_WORDS - {"may"})):
        return True

    if "may" not in words:
        return False

    may_month_patterns = (
        r"\b(?:in|during|through|throughout|from|until|by|before|after)\s+may\b",
        r"\b(?:early|mid|late)[-\s]+may\b",
        r"\bmay\s+\d{1,2}\b",
        r"\bmay(?:\s+\d{4}|,\s+\d{4})\b",
        r"\bmay\s+(?:to|through|until)\s+(?:june|july|august|september|october|november|december)\b",
    )
    return any(re.search(pattern, low) for pattern in may_month_patterns)


def query_requests_months(query: str) -> bool:
    q = query.lower()
    triggers = (
        "what months",
        "which months",
        "what month",
        "which month",
        "during what months",
        "in which months",
        "calendar month",
    )
    return any(trigger in q for trigger in triggers)


def query_requests_explicit_value(query: str) -> bool:
    q = query.lower()
    q_tokens = set(tokenize(q))

    if any(
        phrase in q
        for phrase in (
            "exact value",
            "what value",
            "which value",
            "what rate",
            "which rate",
            "what percentage",
            "which percentage",
            "what exact",
            "which exact",
        )
    ):
        return True

    return bool(q_tokens & {"exact", "rate", "average", "months", "value", "percentage"})


def query_requests_named_entity_detail(query: str) -> bool:
    q = query.lower()
    q_tokens = {normalize_token(t) for t in tokenize(q)}

    if any(
        phrase in q
        for phrase in (
            "which species",
            "what species",
            "which region",
            "what region",
            "which country",
            "what country",
            "which city",
            "what city",
            "which state",
            "what state",
            "which location",
            "what location",
            "what exact",
            "which exact",
        )
    ):
        return True

    return bool({"which", "what"} & q_tokens and q_tokens & ENTITY_CLASS_TOKENS)


def extract_entity_focus(query: str) -> tuple[Optional[str], Optional[str]]:
    q = query.lower()
    q_tokens = [normalize_token(t) for t in tokenize(q)]
    entity_class = next((t for t in q_tokens if t in ENTITY_CLASS_TOKENS), None)

    target_object: Optional[str] = None
    match = re.search(r"\b(?:species|type|types|kind|kinds)\s+of\s+([a-zA-Z]+)", q)
    if match:
        target_object = normalize_token(match.group(1))

    return entity_class, target_object


def evidence_has_specific_entity_detail(query: str, evidence_lines: list[str]) -> bool:
    entity_class, target_object = extract_entity_focus(query)
    q_tokens = query_content_tokens(query, include_support_noise=True)
    generic_tokens = {normalize_token(t) for t in GENERIC_ENTITY_MODIFIERS}

    for line in evidence_lines:
        if re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", line):
            return True

        line_tokens = [normalize_token(t) for t in tokenize(line)]
        if not line_tokens:
            continue

        targets: set[str] = set()
        if entity_class is not None:
            targets.add(entity_class)
            if entity_class.endswith("s"):
                targets.add(entity_class[:-1])
            else:
                targets.add(entity_class + "s")
        if target_object is not None:
            targets.add(target_object)
            if target_object.endswith("s"):
                targets.add(target_object[:-1])
            else:
                targets.add(target_object + "s")

        for idx, token in enumerate(line_tokens):
            if token not in targets:
                continue

            leading = [
                tok for tok in line_tokens[max(0, idx - 2):idx]
                if tok not in STOPWORDS
            ]
            if any(
                tok not in q_tokens and tok not in generic_tokens and tok not in ENTITY_CLASS_TOKENS
                for tok in leading
            ):
                return True

    return False


def is_question_unsupported(query: str, evidence_lines: list[str]) -> bool:
    qtype = classify_query(query)
    lexical_score = evidence_support_score(query, evidence_lines)
    support_score = combined_evidence_support_score(query, evidence_lines)
    joined = " ".join(evidence_lines).lower()

    if qtype == "specific_fact":
        if lexical_score < 0.70:
            return True
    elif qtype == "explanation":
        if support_score < 0.42:
            return True
    elif qtype == "yes_no":
        if support_score < 0.44:
            return True
    elif support_score < 0.48:
        return True

    if query_requests_months(query):
        if not has_explicit_month_value(joined):
            return True
    elif query_requests_explicit_value(query):
        if not has_explicit_numeric_value(joined):
            return True

    if query_requests_named_entity_detail(query):
        if not evidence_has_specific_entity_detail(query, evidence_lines):
            return True

    return False


def line_has_negation(text: str) -> bool:
    low = text.lower()
    return any(pattern in low for pattern in NEGATION_PATTERNS)


def line_has_hedge(text: str) -> bool:
    low = f" {text.lower()} "
    return any(pattern in low for pattern in HEDGE_PATTERNS)


def query_has_absolute_frame(query: str) -> bool:
    q_tokens = {normalize_token(t) for t in tokenize(query)}
    absolute_norm = {normalize_token(t) for t in ABSOLUTE_QUERY_TOKENS}
    return bool(q_tokens & absolute_norm)


def clean_sentence_for_answer(text: str) -> str:
    cleaned = text.strip()
    prefix_pattern = "|".join(re.escape(prefix) for prefix in DISCOURSE_PREFIXES)
    cleaned = re.sub(rf"^(?:{prefix_pattern})\s*,\s*", "", cleaned, flags=re.IGNORECASE)
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned.strip()


def score_evidence_entry(query: str, line: str, qtype: str) -> float:
    lexical = evidence_support_score(query, [line])
    dense = dense_evidence_support_score(query, [line])
    bigram_hits = line_bigram_hits(query, line)
    focus_bigram = line_has_focus_bigram(query, line)
    low = line.lower()
    bonus = 0.0

    if any(marker in low for marker in ANSWER_BEARING_MARKERS):
        bonus += 0.08
    if bigram_hits:
        bonus += min(0.16, 0.08 * bigram_hits)
    if focus_bigram:
        bonus += 0.12
    if qtype == "explanation" and any(marker in low for marker in ANSWER_BEARING_MARKERS):
        bonus += 0.10
    if qtype == "explanation" and ":" in line:
        bonus += 0.08
    if qtype == "yes_no" and (line_has_negation(low) or line_has_hedge(low)):
        bonus += 0.10

    return 0.55 * lexical + 0.25 * dense + bonus


def rank_evidence_entries(
    query: str,
    evidence_entries: list[tuple[str, str]],
) -> list[tuple[str, str, float]]:
    qtype = classify_query(query)
    scored: list[tuple[str, str, float]] = []
    for citation, line in evidence_entries:
        scored.append((citation, line, score_evidence_entry(query, line, qtype)))
    scored.sort(key=lambda item: item[2], reverse=True)
    return scored


def synthesize_yes_no_answer(
    query: str,
    ranked_entries: list[tuple[str, str, float]],
) -> Optional[str]:
    if not ranked_entries:
        return None

    citation, line, score = ranked_entries[0]
    if score < 0.48:
        return None

    cleaned = clean_sentence_for_answer(line)
    low = cleaned.lower()
    query_tokens = tokenize(query)
    starter = query_tokens[0] if query_tokens else ""

    if line_has_negation(low) or (query_has_absolute_frame(query) and line_has_hedge(low)):
        return f"No. {cleaned} {citation}"

    if starter == "can" and re.search(r"\bcan\b", low) and not line_has_negation(low):
        return f"Yes. {cleaned} {citation}"

    if not line_has_hedge(low) and not line_has_negation(low):
        return f"Yes. {cleaned} {citation}"

    return None


def synthesize_statement_answer(
    query: str,
    ranked_entries: list[tuple[str, str, float]],
) -> Optional[str]:
    if not ranked_entries:
        return None

    qtype = classify_query(query)
    citation, line, score = ranked_entries[0]

    if qtype in {"fact", "explanation"}:
        focus_entries = [
            entry for entry in ranked_entries
            if line_has_focus_bigram(query, entry[1]) or line_has_focus_terms(query, entry[1])
        ]
        if focus_entries:
            focus_best = max(focus_entries, key=lambda item: item[2])
            if focus_best[2] >= score - 0.08:
                citation, line, score = focus_best

    min_score = 0.40 if qtype == "explanation" else 0.44
    if score < min_score:
        return None

    cleaned = clean_sentence_for_answer(line)
    if not cleaned:
        return None

    return f"{cleaned} {citation}"


def try_grounded_answer(query: str, evidence_entries: list[tuple[str, str]]) -> Optional[str]:
    if not evidence_entries:
        return None

    ranked_entries = rank_evidence_entries(query, evidence_entries)
    qtype = classify_query(query)

    if qtype == "yes_no":
        return synthesize_yes_no_answer(query, ranked_entries)

    return synthesize_statement_answer(query, ranked_entries)


def extract_best_sentences(query: str, blocks: list[str], max_sentences: int = 4) -> list[str]:
    sentences: list[str] = []
    for block in blocks:
        sentences.extend(split_sentences(block))

    cleaned: list[str] = []
    seen: set[str] = set()
    q_keywords = query_content_tokens(query)

    for sent in sentences:
        s = sent.strip()
        low = s.lower()

        if not s:
            continue
        if low in seen:
            continue
        if is_weak_sentence(s):
            continue

        sent_terms = {normalize_token(t) for t in tokenize(s)}
        min_matches = 1 if len(q_keywords) <= 3 else 2
        if q_keywords and len(q_keywords & sent_terms) < min_matches:
            continue

        seen.add(low)
        cleaned.append(s)

    if not cleaned:
        return []

    df, num_docs, avgdl = build_sentence_bm25_stats(cleaned)

    scored: list[tuple[str, float]] = []
    query_vec = get_cached_query_embedding(query)

    for i, sent in enumerate(cleaned):
        toks = tokenize(sent)
        tf = dict(Counter(toks))
        unit: RetrievalUnit = {
            "unit_id": f"sent::{i}",
            "child_id": f"sent::{i}",
            "parent_id": f"sent::{i}",
            "level": "sentence",
            "text": sent,
            "embedding": None,
            "tokens": toks,
            "term_freq": tf,
            "length": len(toks),
        }

        bm25 = bm25_score(query, unit, df, num_docs, avgdl)
        overlap, phrase_bonus, keyword_coverage = child_overlap_features(query, sent)
        dense = cosine(query_vec, embed_text(sent)) if query_vec is not None else 0.0
        answer_bonus = 0.0
        low = sent.lower()
        if any(marker in low for marker in ANSWER_BEARING_MARKERS):
            answer_bonus = 0.12

        score = (
            0.38 * bm25 +
            0.18 * overlap +
            0.18 * keyword_coverage +
            0.12 * dense +
            0.08 * phrase_bonus +
            0.06 * answer_bonus
        )
        scored.append((sent, score))

    scored.sort(key=lambda x: x[1], reverse=True)

    selected: list[str] = []
    used_terms: set[str] = set()

    for sent, _ in scored:
        sent_terms = set(tokenize(sent))
        overlap_count = len(sent_terms & used_terms)

        # keep diversity across evidence lines
        if selected and overlap_count >= max(4, len(sent_terms) // 2):
            continue

        selected.append(sent)
        used_terms.update(sent_terms)

        if len(selected) >= max_sentences:
            break

    if not selected:
        selected = [s for s, _ in scored[:max_sentences]]

    return selected


def build_compact_evidence(query: str, index: DocumentIndex, selected_child_ids: list[str]) -> str:
    blocks = build_evidence_blocks(index, selected_child_ids)
    support = extract_best_sentences(query, blocks, max_sentences=MAX_SUPPORT_SENTENCES)

    if not support:
        return ""

    return "\n".join(f"[{i+1}] {s}" for i, s in enumerate(support))


# ---------- FINAL ----------
async def get_rag_response(query: str) -> str:
    index = get_document_index()

    if not index["children"]:
        return "I could not find useful evidence for that."

    fused = fused_child_candidates(query, index)
    if not fused:
        return "I could not find useful evidence for that."

    reranked_scores = deterministic_rerank_candidates(query, fused, index)
    if not reranked_scores:
        return "I could not find useful evidence for that."

    selected_child_ids = mmr_select_children(
        child_scores=reranked_scores,
        index=index,
        k=FINAL_TOP_K,
        fetch_k=min(MMR_FETCH_K, len(reranked_scores)),
        lambda_param=MMR_LAMBDA,
    )

    if not selected_child_ids:
        return "I could not find useful evidence for that."

    evidence = build_compact_evidence(query, index, selected_child_ids)
    if not evidence.strip():
        return "The document does not specify that."

    support_entries = parse_evidence_entries(evidence)
    support_lines = [line for _, line in support_entries]

    if is_question_unsupported(query, support_lines):
        return "The document does not specify that."

    grounded = try_grounded_answer(query, support_entries)
    if grounded:
        return grounded

    prompt = f"""Answer only from the evidence.

Rules:
Use exactly 1 or 2 short sentences.
If the evidence does not answer the question, reply exactly: The document does not specify that.
Do not restate the title.
Do not copy unrelated evidence.
Prefer direct wording.
Cite only the most relevant lines like [1] or [1][2].

Evidence:
{evidence}

Question:
{query}

Answer:
"""

    try:
        response = ollama.chat(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0},
        )
        message = response.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str):
                content = content.strip()
                if content:
                    if "does not specify" in content.lower():
                        return "The document does not specify that."
                    return content
    except Exception:
        pass

    if support_entries:
        citation, line = support_entries[0]
        return f"{line} {citation}"

    return "I could not produce an answer."


# ---------- OPTIONAL DEBUG ----------
def debug_retrieve(query: str) -> dict:
    index = get_document_index()
    fused = fused_child_candidates(query, index)
    reranked = deterministic_rerank_candidates(query, fused, index)
    selected = mmr_select_children(
        child_scores=reranked,
        index=index,
        k=FINAL_TOP_K,
        fetch_k=min(MMR_FETCH_K, len(reranked)),
        lambda_param=MMR_LAMBDA,
    )

    return {
        "query_variants": generate_query_variants(query, MAX_QUERY_VARIANTS),
        "fused": fused,
        "reranked": sorted(reranked.items(), key=lambda x: x[1], reverse=True),
        "selected": selected,
        "evidence": build_compact_evidence(query, index, selected),
    }
