import argparse
import json
import logging
import random
import time
from collections import defaultdict
from pathlib import Path

from lexrag.config import EVAL_DIR, GENERATOR_MODEL, PROCESSED_DIR
from lexrag.llm import generate_text
from lexrag.types import Section

logger = logging.getLogger(__name__)

TYPE_TARGETS = {
    "lookup": 50,
    "definition": 20,
    "multi_section": 24,
    "cross_act": 12,
    "procedural": 20,
    "unanswerable": 24,
    "paraphrased": 10,
}

CROSS_ACT_PAIRS = [
    ("it_2000", "dpdp_2023"),
    ("consumer_2019", "rera_2016"),
    ("bns_2023", "bnss_2023"),
    ("bns_2023", "bsa_2023"),
    ("contract_1872", "ni_1881"),
    ("rte_2009", "pocso_2012"),
    ("rti_2005", "dpdp_2023"),
    ("pwdva_2005", "bnss_2023"),
    ("mv_1988", "bns_2023"),
    ("consumer_2019", "contract_1872"),
    ("it_2000", "bsa_2023"),
    ("rera_2016", "contract_1872"),
]

SYSTEM_PROMPT = (
    "You are drafting candidate evaluation questions for an Indian statute Q&A benchmark. "
    "Phrase every question the way an ordinary person would ask it in plain English, "
    "WITHOUT copying the statute's wording or section numbers. "
    "Provide a short, factual proposed answer (1-3 sentences) grounded strictly in the excerpt(s). "
    "Return valid JSON only."
)


def _is_eligible(s: Section) -> bool:
    if s.is_repealed:
        return False
    txt = s.text.strip()
    if len(txt) >= 150:
        return True
    title_l = (s.section_title or "").lower()
    head_l = txt[:80].lower()
    return "definition" in title_l or "interpretation" in title_l or "defined" in title_l or "definition" in head_l


def _load_eligible_sections() -> tuple[list[Section], dict[tuple[str, str], Section]]:
    path = PROCESSED_DIR / "sections.jsonl"
    all_secs = [Section.model_validate_json(line) for line in path.open("r", encoding="utf-8")]
    lookup = {(s.doc_id, s.section_no): s for s in all_secs}
    eligible = [s for s in all_secs if _is_eligible(s)]
    return eligible, lookup


def _stratified_sample(
    pool: list[Section],
    n: int,
    rng: random.Random,
    used_keys: set[tuple[str, str]],
) -> list[Section]:
    """Sample n sections stratified across Acts and short/medium/long lengths."""
    by_doc: dict[str, list[Section]] = defaultdict(list)
    for s in pool:
        if (s.doc_id, s.section_no) not in used_keys:
            by_doc[s.doc_id].append(s)

    docs = sorted(by_doc.keys())
    rng.shuffle(docs)
    picked: list[Section] = []
    bucket_idx = 0
    while len(picked) < n and any(by_doc.values()):
        for d in docs:
            if len(picked) >= n:
                break
            lst = by_doc[d]
            if not lst:
                continue
            lst_sorted = sorted(lst, key=lambda x: len(x.text))
            third = max(1, len(lst_sorted) // 3)
            buckets = [lst_sorted[:third], lst_sorted[third : 2 * third], lst_sorted[2 * third :]]
            b = buckets[bucket_idx % 3] or lst_sorted
            choice = rng.choice(b)
            picked.append(choice)
            used_keys.add((choice.doc_id, choice.section_no))
            by_doc[d].remove(choice)
        bucket_idx += 1
    return picked


UNANSWERABLE_TOPICS = [
    "Indian family/personal law (Hindu Marriage Act, Indian Succession Act, Special Marriage Act)",
    "Indian corporate & tax law (Companies Act 2013, Income-tax Act 1961, CGST Act)",
    "Foreign law (US federal/state law, UK statutes, EU GDPR/AI Act)",
    "Indian property, rent control, and labour law (Transfer of Property Act, Industrial Disputes Act, Minimum Wages Act)",
    "Personal legal advice, strategy, or predicting how a judge will rule in a specific case",
]


def _draft_batch(
    items: list[dict],
    qtype: str,
    batch_idx: int = 0,
) -> list[dict]:
    """Call Gemini to draft natural-language questions and proposed answers for a batch."""
    if qtype == "unanswerable":
        topic = UNANSWERABLE_TOPICS[batch_idx % len(UNANSWERABLE_TOPICS)]
        prompt = (
            "Generate {n} distinct UNANSWERABLE candidate questions for an Indian statute Q&A system "
            "that only covers these 14 Acts: RTI 2005, Consumer Protection 2019, IT Act 2000, DPDP 2023, "
            "PWDVA 2005, BNS 2023, BNSS 2023, BSA 2023, Motor Vehicles 1988, Negotiable Instruments 1881, "
            "Indian Contract Act 1872, RTE 2009, POCSO 2012, RERA 2016.\n"
            "Focus this batch specifically on: {topic}.\n"
            "Return a JSON array of {n} objects with keys: "
            "\"question\" (string), \"proposed_answer\" (string starting with \"INSUFFICIENT_EVIDENCE: \")."
        ).format(n=len(items), topic=topic)
    else:
        excerpts = []
        for idx, it in enumerate(items, 1):
            excerpts.append(f"ITEM {idx} ({it['label']}):\n{it['source_text'][:3500]}")
        type_hint = {
            "lookup": "a concrete factual/rule lookup question",
            "definition": "a question asking what a legal term or concept means under the Act",
            "multi_section": "a question that requires combining BOTH excerpts provided",
            "cross_act": "a question that requires comparing or combining BOTH Acts provided",
            "procedural": "a question about procedure, timelines, filing, or process",
            "paraphrased": "a question phrased with everyday synonyms and zero technical/statute phrasing",
        }[qtype]
        prompt = (
            f"For each of the {len(items)} items below, draft {type_hint}.\n"
            "Do NOT copy exact phrases from the statute and do NOT mention section numbers in the question.\n"
            "Return a JSON array of objects in the same order, each with keys:\n"
            '  "item": int (1-based), "question": string, "proposed_answer": string (1-3 sentences).\n\n'
            + "\n\n---\n\n".join(excerpts)
        )

    res = generate_text(
        model=GENERATOR_MODEL,
        prompt=prompt,
        system=SYSTEM_PROMPT,
        temperature=0.4,
        response_mime_type="application/json",
    )
    if not res.get("cache_hit"):
        time.sleep(0.5)
    parsed = json.loads(res["text"])
    if isinstance(parsed, dict):
        parsed = parsed.get("items") or parsed.get("questions") or list(parsed.values())[0]
    return parsed


def generate_candidates(seed: int = 42, batch_size: int = 5) -> list[dict]:
    rng = random.Random(seed)
    eligible, lookup = _load_eligible_sections()
    used_keys: set[tuple[str, str]] = set()

    by_doc: dict[str, list[Section]] = defaultdict(list)
    for s in eligible:
        by_doc[s.doc_id].append(s)

    draft_specs: list[tuple[str, list[dict]]] = []

    # 1. Definition
    def_pool = [
        s for s in eligible
        if "definition" in (s.section_title or "").lower()
        or "interpretation" in (s.section_title or "").lower()
        or "defined" in (s.section_title or "").lower()
    ]
    def_secs = _stratified_sample(def_pool, TYPE_TARGETS["definition"], rng, used_keys)
    draft_specs.append((
        "definition",
        [{"gold": [{"doc_id": s.doc_id, "section_no": s.section_no}], "label": f"{s.doc_id} §{s.section_no}", "source_text": s.text} for s in def_secs],
    ))

    # 2. Procedural
    proc_pool = [
        s for s in eligible
        if any(k in s.text.lower() for k in ["within ", "days", "appeal", "application", "procedure", "shall file", "notice"])
    ]
    proc_secs = _stratified_sample(proc_pool, TYPE_TARGETS["procedural"], rng, used_keys)
    draft_specs.append((
        "procedural",
        [{"gold": [{"doc_id": s.doc_id, "section_no": s.section_no}], "label": f"{s.doc_id} §{s.section_no}", "source_text": s.text} for s in proc_secs],
    ))

    # 3. Lookup
    lookup_secs = _stratified_sample(eligible, TYPE_TARGETS["lookup"], rng, used_keys)
    draft_specs.append((
        "lookup",
        [{"gold": [{"doc_id": s.doc_id, "section_no": s.section_no}], "label": f"{s.doc_id} §{s.section_no}", "source_text": s.text} for s in lookup_secs],
    ))

    # 4. Paraphrased
    para_secs = _stratified_sample(eligible, TYPE_TARGETS["paraphrased"], rng, used_keys)
    draft_specs.append((
        "paraphrased",
        [{"gold": [{"doc_id": s.doc_id, "section_no": s.section_no}], "label": f"{s.doc_id} §{s.section_no}", "source_text": s.text} for s in para_secs],
    ))

    # 5. Multi-section (adjacent/same-Act pairs)
    multi_items: list[dict] = []
    docs = sorted(by_doc.keys())
    rng.shuffle(docs)
    idx_doc = 0
    while len(multi_items) < TYPE_TARGETS["multi_section"]:
        d = docs[idx_doc % len(docs)]
        idx_doc += 1
        lst = [s for s in by_doc[d] if (s.doc_id, s.section_no) not in used_keys]
        if len(lst) < 2:
            continue
        i = rng.randrange(0, len(lst) - 1)
        s1, s2 = lst[i], lst[i + 1]
        used_keys.add((s1.doc_id, s1.section_no))
        used_keys.add((s2.doc_id, s2.section_no))
        multi_items.append({
            "gold": [
                {"doc_id": s1.doc_id, "section_no": s1.section_no},
                {"doc_id": s2.doc_id, "section_no": s2.section_no},
            ],
            "label": f"{s1.doc_id} §{s1.section_no} & §{s2.section_no}",
            "source_text": f"[{s1.doc_id} §{s1.section_no}]\n{s1.text[:1600]}\n\n[{s2.doc_id} §{s2.section_no}]\n{s2.text[:1600]}",
        })
    draft_specs.append(("multi_section", multi_items))

    # 6. Cross-act
    cross_items: list[dict] = []
    for d1, d2 in CROSS_ACT_PAIRS[: TYPE_TARGETS["cross_act"]]:
        s1 = rng.choice([s for s in by_doc[d1] if (s.doc_id, s.section_no) not in used_keys] or by_doc[d1])
        s2 = rng.choice([s for s in by_doc[d2] if (s.doc_id, s.section_no) not in used_keys] or by_doc[d2])
        used_keys.add((s1.doc_id, s1.section_no))
        used_keys.add((s2.doc_id, s2.section_no))
        cross_items.append({
            "gold": [
                {"doc_id": s1.doc_id, "section_no": s1.section_no},
                {"doc_id": s2.doc_id, "section_no": s2.section_no},
            ],
            "label": f"{s1.doc_id} §{s1.section_no} + {s2.doc_id} §{s2.section_no}",
            "source_text": f"[{s1.doc_id} §{s1.section_no}]\n{s1.text[:1600]}\n\n[{s2.doc_id} §{s2.section_no}]\n{s2.text[:1600]}",
        })
    draft_specs.append(("cross_act", cross_items))

    # 7. Unanswerable
    unans_items = [{"gold": [], "label": "unanswerable", "source_text": ""} for _ in range(TYPE_TARGETS["unanswerable"])]
    draft_specs.append(("unanswerable", unans_items))

    candidates: list[dict] = []
    q_counter = 1
    for qtype, items in draft_specs:
        for batch_idx, start in enumerate(range(0, len(items), batch_size)):
            batch = items[start : start + batch_size]
            logger.info("Drafting %s batch %d-%d/%d", qtype, start + 1, start + len(batch), len(items))
            generated = _draft_batch(batch, qtype, batch_idx=batch_idx)
            for meta, gen in zip(batch, generated):
                for g in meta["gold"]:
                    assert (g["doc_id"], g["section_no"]) in lookup, f"Invalid gold section {g}"
                candidates.append({
                    "id": f"cand_{q_counter:03d}",
                    "question": gen["question"].strip(),
                    "type": qtype,
                    "proposed_gold_sections": meta["gold"],
                    "proposed_answer": gen["proposed_answer"].strip(),
                    "source_text": meta["source_text"],
                })
                q_counter += 1

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVAL_DIR / "candidates.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    return candidates


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Draft candidate eval questions (T05)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cands = generate_candidates(seed=args.seed)
    by_type = defaultdict(int)
    for c in cands:
        by_type[c["type"]] += 1
    print(f"Wrote {len(cands)} candidates to data/eval/candidates.jsonl")
    print("Breakdown by type:", dict(by_type))
