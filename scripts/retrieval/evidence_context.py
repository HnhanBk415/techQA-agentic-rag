import re
from collections import defaultdict

from psycopg.rows import dict_row

from scripts.db import connect_db


CONTEXT_TOKEN_BUDGET = 1800
NEIGHBOR_RADIUS = 3
RESOLUTION_SCAN_RADIUS = 12
SUPPLEMENTS_PER_DOCUMENT = 2
RESOLUTION_SECTION = re.compile(
    r"^\s*(?:ANSWER|RESOLUTION|RESOLVING THE PROBLEM|WORKAROUND|LOCAL FIX|PROBLEM CONCLUSION)\s*:?[ \t]*$",
    re.MULTILINE,
)
NUMBERED_STEP = re.compile(r"^\s*\d+[.)]\s+\w", re.MULTILINE)


def fetch_chunks(chunk_ids):
    with connect_db() as connection, connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            "SELECT chunk_id, doc_id, content AS text FROM techqa_chunks WHERE chunk_id = ANY(%s)",
            (list(chunk_ids),),
        )
        return cursor.fetchall()


def expand_contexts(anchors, tokenizer, *, fetch=fetch_chunks, token_budget=CONTEXT_TOKEN_BUDGET):
    """Keep ranked anchors and attach at most two nearby chunks per document."""
    contexts = []
    anchor_texts = []
    token_lengths = []
    used_tokens = 0
    slots = defaultdict(list)
    seen = set()

    def count_tokens(value):
        return len(tokenizer.encode(value, add_special_tokens=False, verbose=False))

    for anchor in anchors:
        anchor_id = anchor["chunk_id"]
        token_count = count_tokens(anchor["text"])
        if anchor_id in seen or used_tokens + token_count > token_budget:
            continue
        index = len(contexts)
        contexts.append({**anchor, "chunk_ids": [anchor_id]})
        anchor_texts.append(anchor["text"])
        token_lengths.append(token_count)
        used_tokens += token_count
        seen.add(anchor_id)
        prefix, _, ordinal = anchor_id.rpartition("_")
        if prefix == anchor["doc_id"] and ordinal.isascii() and ordinal.isdecimal():
            slots[prefix].append((index, int(ordinal)))

    wanted = {
        f"{doc_id}_{nearby}"
        for doc_id, positions in slots.items()
        for _, ordinal in positions
        for nearby in range(max(0, ordinal - NEIGHBOR_RADIUS), ordinal + RESOLUTION_SCAN_RADIUS + 1)
    } - seen
    if not wanted or used_tokens >= token_budget:
        return contexts

    proposals = defaultdict(list)
    for chunk in fetch(wanted):
        doc_id = chunk["doc_id"]
        chunk_id = chunk["chunk_id"]
        if not chunk["text"].strip() or doc_id not in slots or chunk_id not in wanted:
            continue
        prefix, _, ordinal = chunk_id.rpartition("_")
        if prefix != doc_id:
            continue
        position = int(ordinal)
        index, anchor_position = min(slots[doc_id], key=lambda slot: (abs(slot[1] - position), slot[0]))
        heading = RESOLUTION_SECTION.search(chunk["text"])
        has_resolution = heading is not None and len(chunk["text"][heading.end():].split()) >= 6
        distance = abs(anchor_position - position)
        if distance > NEIGHBOR_RADIUS and not (
            has_resolution and position > anchor_position and position - anchor_position <= RESOLUTION_SCAN_RADIUS
        ):
            continue
        priority = 0 if has_resolution else 1 if NUMBERED_STEP.search(chunk["text"]) else 2
        order = (priority, distance, position < anchor_position, position)
        proposals[doc_id].append((order, index, anchor_position, chunk))

    for options in proposals.values():
        options.sort(key=lambda proposal: proposal[0])

    supplements = defaultdict(list)
    for _ in range(SUPPLEMENTS_PER_DOCUMENT):
        for doc_id in slots:
            for _, index, anchor_position, chunk in proposals[doc_id]:
                chunk_id = chunk["chunk_id"]
                if chunk_id in seen:
                    continue
                anchor = contexts[index]
                ordered = sorted([
                    (anchor_position, anchor["chunk_id"], anchor_texts[index]),
                    *supplements[index],
                    (int(chunk_id.rsplit("_", 1)[-1]), chunk_id, chunk["text"]),
                ])
                combined = "\n\n".join(part[2] for part in ordered)
                token_count = count_tokens(combined)
                new_total = used_tokens - token_lengths[index] + token_count
                if new_total > token_budget:
                    continue
                anchor["text"] = combined
                anchor["chunk_ids"] = [part[1] for part in ordered]
                supplements[index] = [part for part in ordered if part[1] != anchor["chunk_id"]]
                seen.add(chunk_id)
                token_lengths[index] = token_count
                used_tokens = new_total
                break
    return contexts
