#!/usr/bin/env python3
"""
Corpus builder for TemporalRAG.

Downloads versioned documents from:
  1. Federal Register API (regulations with amendments)
  2. Wikipedia revision history API
  3. Synthetic policy documents via phi3:mini (Ollama)

Target: 35 documents x 3-5 versions spanning 2015-2024.
Output: data/corpus/doc_NNN/{v1_DATE.txt, v2_DATE.txt, ...}, metadata.json
"""

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import requests

BASE = Path(__file__).parent
CORPUS_DIR = BASE / "data" / "corpus"
OLLAMA_BASE = "http://localhost:11434"

# ─── helpers ─────────────────────────────────────────────────────────────────

def _slug(text: str, maxlen: int = 60) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower())[:maxlen].strip("_")


def _save_version(doc_dir: Path, version_id: str, date_str: str, content: str) -> str:
    fname = f"{version_id}_{date_str}.txt"
    (doc_dir / fname).write_text(content, encoding="utf-8")
    return fname


def _write_metadata(doc_dir: Path, meta: dict) -> None:
    (doc_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _ollama_generate(prompt: str, model: str = "phi3:mini", max_tokens: int = 800) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": 0.7},
    }
    r = requests.post(f"{OLLAMA_BASE}/api/generate", json=payload, timeout=300)
    r.raise_for_status()
    return r.json()["response"].strip()


# ─── Source 1: Federal Register ───────────────────────────────────────────────

FEDREGISTER_SEARCHES = [
    "privacy policy",
    "environmental protection",
    "food safety standards",
    "workplace safety regulations",
    "financial disclosure requirements",
]

def fetch_federal_register(doc_counter: int) -> list[dict]:
    """Fetch regulations with multiple versions from the Federal Register API."""
    docs = []
    seen_numbers = set()

    for term in FEDREGISTER_SEARCHES:
        if len(docs) >= 5:
            break
        print(f"  Fetching Federal Register: '{term}'")
        url = "https://www.federalregister.gov/api/v1/documents"
        params = {
            "fields[]": ["abstract", "body_html_url", "publication_date",
                         "document_number", "title", "action"],
            "per_page": 20,
            "order": "oldest",
            "conditions[term]": term,
        }
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            results = r.json().get("results", [])
        except Exception as e:
            print(f"    Federal Register API error for '{term}': {e}")
            continue

        for item in results:
            if len(docs) >= 5:
                break
            num = item.get("document_number", "")
            if not num or num in seen_numbers:
                continue
            seen_numbers.add(num)

            title = item.get("title", f"Regulation {num}") or f"Regulation {num}"
            abstract = item.get("abstract") or ""
            pub_date = item.get("publication_date", "2020-01-01") or "2020-01-01"
            action = item.get("action", "") or ""

            # Build content from available fields
            content = f"TITLE: {title}\n\nACTION: {action}\n\nABSTRACT:\n{abstract}\n\nDOCUMENT NUMBER: {num}\nPUBLICATION DATE: {pub_date}"

            if len(content.strip()) < 100:
                continue

            docs.append({
                "title": title,
                "doc_number": num,
                "content_v1": content,
                "date_v1": pub_date,
                "term": term,
            })
            print(f"    Got: {num} | {title[:60]}")
            time.sleep(0.5)

    # Now for each doc, generate synthetic amendment versions using phi3:mini
    results_out = []
    for i, doc in enumerate(docs):
        doc_id = f"doc_{doc_counter + i:03d}"
        doc_dir = CORPUS_DIR / doc_id
        doc_dir.mkdir(exist_ok=True)

        print(f"  Building versions for {doc_id}: {doc['title'][:50]}")
        versions = []

        # v1: original
        fname1 = _save_version(doc_dir, "v1", doc["date_v1"], doc["content_v1"])
        versions.append({
            "version_id": "v1",
            "timestamp": doc["date_v1"],
            "filename": fname1,
            "supersedes": None,
            "change_summary": "Original publication",
        })

        # v2: amendment 2–3 years later (generated)
        y1 = int(doc["date_v1"][:4])
        date_v2 = f"{y1 + 2}-06-15"
        prompt_v2 = (
            f"You are a federal regulation editor. Below is an excerpt of a government regulation.\n\n"
            f"ORIGINAL ({doc['date_v1']}):\n{doc['content_v1'][:600]}\n\n"
            f"Write a realistic AMENDMENT to this regulation dated {date_v2}. "
            f"Change specific details: update fee amounts, revise deadlines, add a new requirement, "
            f"or modify an existing procedure. Keep the same format. Write the full amended document text."
        )
        try:
            content_v2 = _ollama_generate(prompt_v2)
        except Exception as e:
            print(f"    v2 generation error: {e}")
            content_v2 = doc["content_v1"] + f"\n\nAMENDMENT ({date_v2}): Minor procedural updates applied."

        fname2 = _save_version(doc_dir, "v2", date_v2, content_v2)
        versions.append({
            "version_id": "v2",
            "timestamp": date_v2,
            "filename": fname2,
            "supersedes": "v1",
            "change_summary": "Regulatory amendment with updated requirements",
        })

        # v3: further amendment 2 years after v2
        date_v3 = f"{y1 + 4}-11-01"
        prompt_v3 = (
            f"You are a federal regulation editor. Below is a government regulation amendment.\n\n"
            f"PREVIOUS VERSION ({date_v2}):\n{content_v2[:600]}\n\n"
            f"Write a second AMENDMENT dated {date_v3}. Make substantive changes: "
            f"increase penalties, expand scope, add a new section, or revise compliance timelines. "
            f"Write the full updated document text."
        )
        try:
            content_v3 = _ollama_generate(prompt_v3)
        except Exception as e:
            print(f"    v3 generation error: {e}")
            content_v3 = content_v2 + f"\n\nFURTHER AMENDMENT ({date_v3}): Scope expanded."

        fname3 = _save_version(doc_dir, "v3", date_v3, content_v3)
        versions.append({
            "version_id": "v3",
            "timestamp": date_v3,
            "filename": fname3,
            "supersedes": "v2",
            "change_summary": "Second amendment with expanded requirements",
        })

        meta = {
            "doc_id": doc_id,
            "title": doc["title"],
            "source": "federal_register",
            "doc_number": doc["doc_number"],
            "search_term": doc["term"],
            "versions": versions,
        }
        _write_metadata(doc_dir, meta)
        results_out.append(doc_id)
        print(f"    Saved {doc_id} with {len(versions)} versions")

    return results_out


# ─── Source 2: Wikipedia revision history ─────────────────────────────────────

WIKI_ARTICLES = [
    "Artificial_intelligence",
    "Climate_change_policy",
    "COVID-19_pandemic",
    "General_Data_Protection_Regulation",
    "Net_neutrality_in_the_United_States",
    "Facial_recognition_system",
    "Carbon_tax",
    "Autonomous_vehicle",
    "Electronic_health_record",
    "Cryptocurrency_regulation",
]


def fetch_wikipedia(doc_counter: int) -> list[str]:
    """Fetch Wikipedia articles with their revision history."""
    results_out = []

    for i, article in enumerate(WIKI_ARTICLES):
        doc_id = f"doc_{doc_counter + i:03d}"
        doc_dir = CORPUS_DIR / doc_id
        doc_dir.mkdir(exist_ok=True)

        print(f"  Fetching Wikipedia: {article} → {doc_id}")

        url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "prop": "revisions",
            "titles": article,
            "rvlimit": 8,
            "rvprop": "timestamp|content|ids",
            "rvslots": "main",
            "format": "json",
            "formatversion": "2",
        }
        try:
            r = requests.get(url, params=params, timeout=30, headers={"User-Agent": "TemporalRAG/1.0"})
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            print(f"    Wikipedia API error for {article}: {e}")
            continue

        pages = data.get("query", {}).get("pages", [])
        if not pages:
            continue

        page = pages[0]
        title = page.get("title", article)
        revisions = page.get("revisions", [])

        if not revisions:
            print(f"    No revisions found for {article}")
            continue

        # Take up to 5 revisions, spread across the list (oldest first)
        if len(revisions) > 5:
            step = len(revisions) // 5
            selected = [revisions[j] for j in range(0, len(revisions), step)][:5]
        else:
            selected = revisions[:5]
        selected = list(reversed(selected))  # oldest first

        versions = []
        for j, rev in enumerate(selected):
            version_id = f"v{j+1}"
            ts = rev.get("timestamp", "2020-01-01T00:00:00Z")
            date_str = ts[:10]

            # Extract wikitext content
            content_raw = ""
            slots = rev.get("slots", {})
            if "main" in slots:
                content_raw = slots["main"].get("content", "")
            elif "content" in rev:
                content_raw = rev.get("content", "")

            # Strip wikitext markup (basic)
            content = _strip_wikitext(content_raw)
            if len(content) < 100:
                content = f"Wikipedia article: {title}\nRevision date: {date_str}\n\n[Content not available for this revision]"

            # Truncate to reasonable size
            content = content[:8000]

            fname = _save_version(doc_dir, version_id, date_str, content)
            versions.append({
                "version_id": version_id,
                "timestamp": date_str,
                "filename": fname,
                "supersedes": f"v{j}" if j > 0 else None,
                "change_summary": f"Wikipedia revision {rev.get('revid', 'unknown')}",
            })

        if not versions:
            continue

        meta = {
            "doc_id": doc_id,
            "title": title,
            "source": "wikipedia",
            "article": article,
            "versions": versions,
        }
        _write_metadata(doc_dir, meta)
        results_out.append(doc_id)
        print(f"    Saved {doc_id}: {title} with {len(versions)} versions")
        time.sleep(1.0)  # Wikipedia rate limit

    return results_out


def _strip_wikitext(text: str) -> str:
    """Basic wikitext → plain text stripping."""
    # Remove templates {{...}}
    depth = 0
    result = []
    i = 0
    while i < len(text):
        if text[i:i+2] == "{{":
            depth += 1
            i += 2
        elif text[i:i+2] == "}}":
            depth = max(0, depth - 1)
            i += 2
        elif depth == 0:
            result.append(text[i])
            i += 1
        else:
            i += 1
    text = "".join(result)

    # Remove [[File:...]] and [[Image:...]]
    text = re.sub(r"\[\[(File|Image):[^\]]*\]\]", "", text, flags=re.IGNORECASE)
    # [[link|text]] → text, [[link]] → link
    text = re.sub(r"\[\[([^|\]]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    # [url text] → text
    text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\]", "", text)
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", "", text)
    # Remove references
    text = re.sub(r"<ref[^/]*/?>.*?</ref>", "", text, flags=re.DOTALL)
    text = re.sub(r"<ref[^>]*/?>", "", text)
    # Headers
    text = re.sub(r"={2,6}([^=]+)={2,6}", r"\n\n\1\n", text)
    # Bold/italic
    text = re.sub(r"'{2,3}", "", text)
    # Clean up whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ─── Source 3: Synthetic policy documents ────────────────────────────────────

POLICY_TEMPLATES = [
    ("Student Financial Aid Policy", "tuition fee reimbursement and scholarship requirements"),
    ("Remote Work Policy", "telecommuting eligibility and equipment allowances"),
    ("Data Retention Policy", "document storage periods and deletion procedures"),
    ("Travel Reimbursement Policy", "business travel expense limits and submission deadlines"),
    ("Open Records Request Policy", "OPRA request processing timelines and fee schedules"),
    ("Cybersecurity Incident Response Policy", "breach notification timelines and reporting requirements"),
    ("Procurement and Vendor Policy", "vendor selection criteria and contract thresholds"),
    ("Employee Leave Policy", "sick leave accrual rates and FMLA procedures"),
    ("Research Grant Policy", "indirect cost rates and eligibility criteria"),
    ("Intellectual Property Policy", "patent filing deadlines and revenue sharing percentages"),
    ("Building Access Policy", "security badge procedures and visitor registration"),
    ("Social Media Policy", "official account management and content approval"),
    ("Laboratory Safety Policy", "chemical storage limits and incident reporting"),
    ("Environmental Compliance Policy", "emissions reporting thresholds and inspection schedules"),
    ("Student Privacy Policy", "FERPA data sharing restrictions and audit procedures"),
    ("Health Insurance Benefits Policy", "premium contribution rates and enrollment deadlines"),
    ("Vehicle Fleet Policy", "mileage reimbursement rates and maintenance schedules"),
    ("Software Licensing Policy", "approved vendor list and audit compliance requirements"),
    ("Conflict of Interest Policy", "disclosure thresholds and review committee procedures"),
    ("Whistleblower Protection Policy", "reporting channels and retaliation prohibitions"),
]


def generate_synthetic(doc_counter: int) -> list[str]:
    """Generate 20 synthetic institutional policy documents, each with 3 versions."""
    results_out = []

    for i, (policy_name, policy_focus) in enumerate(POLICY_TEMPLATES):
        doc_id = f"doc_{doc_counter + i:03d}"
        doc_dir = CORPUS_DIR / doc_id
        doc_dir.mkdir(exist_ok=True)

        print(f"  Generating synthetic: {policy_name} → {doc_id}")

        # Generate v1 (circa 2018)
        date_v1 = f"201{8 + (i % 3)}-{1 + (i % 12):02d}-15"
        prompt_v1 = (
            f"Write a formal institutional policy document titled '{policy_name}'.\n"
            f"Focus on: {policy_focus}.\n"
            f"Date: {date_v1}. Include: purpose statement, scope, specific dollar amounts or deadlines, "
            f"procedures section with numbered steps, compliance requirements, and contact information.\n"
            f"Write 400-600 words. Use formal policy language."
        )
        try:
            content_v1 = _ollama_generate(prompt_v1, max_tokens=700)
        except Exception as e:
            print(f"    v1 generation error: {e}")
            content_v1 = f"POLICY: {policy_name}\nDATE: {date_v1}\nFOCUS: {policy_focus}\n\n[Generation failed]"

        fname1 = _save_version(doc_dir, "v1", date_v1, content_v1)
        versions = [{
            "version_id": "v1",
            "timestamp": date_v1,
            "filename": fname1,
            "supersedes": None,
            "change_summary": "Original policy adopted",
        }]

        # Generate v2 (2 years later — amendment)
        y1 = int(date_v1[:4])
        date_v2 = f"{y1 + 2}-{6 + (i % 6):02d}-01"
        prompt_v2 = (
            f"Below is the original '{policy_name}' dated {date_v1}:\n\n{content_v1[:500]}\n\n"
            f"Write a REVISED version of this policy dated {date_v2}. "
            f"Make realistic changes: increase or decrease specific dollar amounts by 10-25%, "
            f"change a deadline, add a new requirement or remove an old one, "
            f"expand the scope or add an exception. "
            f"Write the complete revised policy document (400-600 words)."
        )
        try:
            content_v2 = _ollama_generate(prompt_v2, max_tokens=700)
        except Exception as e:
            print(f"    v2 generation error: {e}")
            content_v2 = content_v1 + f"\n\nREVISION ({date_v2}): Updated per annual review."

        fname2 = _save_version(doc_dir, "v2", date_v2, content_v2)
        versions.append({
            "version_id": "v2",
            "timestamp": date_v2,
            "filename": fname2,
            "supersedes": "v1",
            "change_summary": "Annual policy revision with updated rates and requirements",
        })

        # Generate v3 (2 more years — major update)
        date_v3 = f"{y1 + 4}-{3 + (i % 9):02d}-01"
        prompt_v3 = (
            f"Below is a revised '{policy_name}' dated {date_v2}:\n\n{content_v2[:500]}\n\n"
            f"Write a MAJOR UPDATE to this policy dated {date_v3}. "
            f"Significant changes: restructure a section, change multiple dollar amounts, "
            f"add a new compliance requirement driven by regulatory change, "
            f"update the procedure steps, modify penalties for non-compliance. "
            f"Write the complete updated policy document (500-700 words)."
        )
        try:
            content_v3 = _ollama_generate(prompt_v3, max_tokens=750)
        except Exception as e:
            print(f"    v3 generation error: {e}")
            content_v3 = content_v2 + f"\n\nMAJOR UPDATE ({date_v3}): Comprehensive revision."

        fname3 = _save_version(doc_dir, "v3", date_v3, content_v3)
        versions.append({
            "version_id": "v3",
            "timestamp": date_v3,
            "filename": fname3,
            "supersedes": "v2",
            "change_summary": "Major policy overhaul with regulatory-driven changes",
        })

        meta = {
            "doc_id": doc_id,
            "title": policy_name,
            "source": "synthetic",
            "policy_focus": policy_focus,
            "versions": versions,
        }
        _write_metadata(doc_dir, meta)
        results_out.append(doc_id)
        print(f"    Saved {doc_id}: {policy_name} ({len(versions)} versions)")

    return results_out


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("TemporalRAG Corpus Builder")
    print("=" * 60)

    all_docs = []

    # Source 1: Federal Register (5 docs)
    print("\n[1/3] Federal Register documents...")
    try:
        fed_docs = fetch_federal_register(doc_counter=1)
        all_docs.extend(fed_docs)
        print(f"  Federal Register: {len(fed_docs)} documents")
    except Exception as e:
        print(f"  Federal Register failed: {e} — skipping")
        fed_docs = []

    # Source 2: Wikipedia (10 docs)
    print("\n[2/3] Wikipedia revision history...")
    wiki_docs = fetch_wikipedia(doc_counter=len(all_docs) + 1)
    all_docs.extend(wiki_docs)
    print(f"  Wikipedia: {len(wiki_docs)} documents")

    # Source 3: Synthetic (20 docs)
    print("\n[3/3] Synthetic policy documents (phi3:mini)...")
    synth_docs = generate_synthetic(doc_counter=len(all_docs) + 1)
    all_docs.extend(synth_docs)
    print(f"  Synthetic: {len(synth_docs)} documents")

    # Summary
    print("\n" + "=" * 60)
    print("CORPUS STATISTICS")
    print("=" * 60)
    total_versions = 0
    total_chars = 0
    source_counts = {}

    for doc_dir in sorted(CORPUS_DIR.iterdir()):
        if not doc_dir.is_dir():
            continue
        meta_file = doc_dir / "metadata.json"
        if not meta_file.exists():
            continue
        meta = json.loads(meta_file.read_text())
        n_versions = len(meta["versions"])
        total_versions += n_versions
        src = meta["source"]
        source_counts[src] = source_counts.get(src, 0) + 1

        for ver in meta["versions"]:
            fpath = doc_dir / ver["filename"]
            if fpath.exists():
                total_chars += len(fpath.read_text(encoding="utf-8"))

    n_docs = len(list(d for d in CORPUS_DIR.iterdir() if d.is_dir()))
    print(f"Total documents:    {n_docs}")
    print(f"Total versions:     {total_versions}")
    print(f"Avg versions/doc:   {total_versions/max(n_docs,1):.1f}")
    print(f"Total characters:   {total_chars:,}")
    print(f"Avg chars/version:  {total_chars//max(total_versions,1):,}")
    print(f"By source:          {source_counts}")
    print(f"\nCorpus saved to:    {CORPUS_DIR}")

    # Save corpus index
    index = {"documents": all_docs, "stats": {
        "n_docs": n_docs,
        "n_versions": total_versions,
        "source_counts": source_counts,
        "built_at": datetime.now().isoformat(),
    }}
    (BASE / "data" / "corpus_index.json").write_text(json.dumps(index, indent=2))
    print("Corpus index saved to data/corpus_index.json")


if __name__ == "__main__":
    main()
