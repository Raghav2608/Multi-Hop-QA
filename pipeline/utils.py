from typing import Any, List, Optional, Tuple
from wikidump_loader.index_wikidump import WikiIndex, WikiRecord, normalize_title


def _get_lead_sentences(rec: WikiRecord) -> List[str]:
    """
    Returns the cleaned 0-based lead-paragraph sentences for a WikiRecord,
    skipping any empty paragraphs or leading duplicate title line.
    """
    if not rec.text:
        return []

    for para in rec.text:
        if not para:
            continue
        cleaned = [s.strip() for s in para if isinstance(s, str) and s.strip()]
        if cleaned and normalize_title(cleaned[0]) == normalize_title(rec.title):
            cleaned = cleaned[1:]
        if cleaned:
            return cleaned

    return []


def get_supporting_fact_texts(
    supporting_facts: List[List[Any]],
    records: List[WikiRecord],
    wiki_index: Optional[WikiIndex] = None,
) -> List[Tuple[str, int, str]]:
    """
    Maps HotpotQA supporting_facts ([[title, sent_id], ...]) to their actual text.

    Returns a list of (title, sent_id, sentence_text) tuples in order.
    Falls back to `wiki_index` if a referenced title isn't in `records`.
    """
    # Fast lookup over already-retrieved WikiRecords
    by_title = {normalize_title(r.title): r for r in records}
    resolved_facts: List[Tuple[str, int, str]] = []

    for title, sent_id in supporting_facts:
        norm_t = normalize_title(title)
        sid = int(sent_id)
        rec = by_title.get(norm_t)

        # Optional fallback to WikiIndex if not found in the passed records
        if rec is None and wiki_index is not None:
            pid = wiki_index.titles.get(norm_t)
            if pid is not None:
                rec = wiki_index.get_by_id(int(pid))

        if rec is None:
            continue

        lead_sents = _get_lead_sentences(rec)
        if 0 <= sid < len(lead_sents):
            resolved_facts.append((rec.title, sid, lead_sents[sid]))

    return resolved_facts


def format_facts_for_answerer(
    supporting_facts: List[List[Any]],
    records: List[WikiRecord],
    wiki_index: Optional[WikiIndex] = None,
) -> str:
    """
    Formats resolved supporting facts into a clean context block for the answerer LLM.
    """
    facts = get_supporting_fact_texts(supporting_facts, records, wiki_index=wiki_index)
    if not facts:
        return "None"

    return "\n".join(f"[{title} | sent {sid}] {text}" for title, sid, text in facts)