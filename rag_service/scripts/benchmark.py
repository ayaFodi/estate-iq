"""Benchmark the RAG retrieval prompt against the 10 documented queries.

Runs the full pipeline (Chroma retrieval + Llama.cpp insight) for each benchmark query
and reports, per case:
  - the retrieved listing IDs,
  - precision@3,
  - whether at least 2 accepted matches came from the expected 4-listing ID group,
  - whether the returned insight cites at least one retrieved ID (the citation rule),
  - whether the deterministic fallback was used,
  - end-to-end latency.

Requires a populated Chroma store (scripts/populate_chroma.py) and a GGUF model
configured in config/settings.yml.

    cd rag_service
    python scripts/benchmark.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import rag  # noqa: E402

CASES = [
    ("3 bedroom apartment in Tel Aviv with a balcony and parking", {"L101", "L102", "L103", "L104"}),
    ("Haifa 2 room sea-view apartment with balcony and parking", {"L201", "L202", "L203", "L204"}),
    ("Detached family house with garden garage and schools nearby", {"L301", "L302", "L303", "L304"}),
    ("Luxury villa with pool sea view garden and smart home", {"L401", "L402", "L403", "L404"}),
    ("Office space for lease in Tel Aviv open plan around 120 sqm", {"L501", "L502", "L503", "L504"}),
    ("Retail unit with street frontage high foot traffic suitable for cafe", {"L601", "L602", "L603", "L604"}),
    ("Industrial warehouse with loading dock high ceiling near port", {"L701", "L702", "L703", "L704"}),
    ("Affordable student apartment near university in Beer Sheva", {"L801", "L802", "L803", "L804"}),
    ("Older Jerusalem apartment needs renovation old kitchen bathroom", {"L901", "L902", "L903", "L904"}),
    ("Furnished short-term rental apartment near Eilat beach with permit", {"L1001", "L1002", "L1003", "L1004"}),
]

FALLBACK_MARKER = "The closest retrieved comparable is"


def main() -> None:
    contract_passed = 0
    retrieval_passed = 0
    full_passed = 0
    fallback_count = 0
    latencies_ms = []
    precision_sum = 0.0
    print(f"Running {len(CASES)} grouped-ID benchmark queries...\n")
    for i, (query, expected_ids) in enumerate(CASES, start=1):
        start = time.perf_counter()
        listings = rag.retrieve(query)
        insight = rag.generate_insight(query, listings)
        latency_ms = (time.perf_counter() - start) * 1000
        latencies_ms.append(latency_ms)
        ids = [item.id for item in listings]
        cites = rag._has_listing_citation(insight, listings)
        used_fallback = insight.startswith(FALLBACK_MARKER)
        fallback_count += int(used_fallback)
        precision_at_3 = sum(1 for listing_id in ids if listing_id in expected_ids) / 3
        precision_sum += precision_at_3
        retrieval_ok = len(listings) >= 2 and precision_at_3 >= 2 / 3
        contract_ok = cites and bool(insight.strip())
        ok = retrieval_ok and contract_ok

        retrieval_passed += int(retrieval_ok)
        contract_passed += int(contract_ok)
        full_passed += int(ok)

        print(f"[{i:02d}] {'PASS' if ok else 'FAIL'}  query: {query}")
        print(f"     retrieved: {ids}")
        print(f"     expected_id_group: {sorted(expected_ids)}")
        print(
            f"     precision@3: {precision_at_3:.2f}  retrieval_ok: {retrieval_ok}  "
            f"cites_id: {cites}  fallback_used: {used_fallback}  latency_ms: {latency_ms:.0f}"
        )
        print(f"     insight: {insight.strip()[:200]}")
        print()

    total = len(CASES)
    avg_latency_ms = sum(latencies_ms) / total
    avg_precision_at_3 = precision_sum / total
    print(f"Retrieval pass rate (>=2 relevant accepted matches): {retrieval_passed}/{total} = {100 * retrieval_passed // total}%")
    print(f"Precision@3: {avg_precision_at_3:.2f}")
    print(f"Insight contract pass rate: {contract_passed}/{total} = {100 * contract_passed // total}%")
    print(f"Fallback rate: {fallback_count}/{total} = {100 * fallback_count // total}%")
    print(f"Average latency: {avg_latency_ms:.0f} ms")
    print(f"Full pass rate: {full_passed}/{total} = {100 * full_passed // total}%")


if __name__ == "__main__":
    main()
