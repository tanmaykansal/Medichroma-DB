"""
examples/medical_articles_demo.py
----------------------------------
End-to-end demo: ingesting and querying a small corpus of (synthetic)
medical/research articles using MedChroma's dynamic indexing features.

Run with:
    python examples/medical_articles_demo.py
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pprint
import medchroma
from medchroma import Client, EphemeralClient

# ---------------------------------------------------------------------------
# Sample corpus (synthetic research articles)
# ---------------------------------------------------------------------------

ARTICLES = [
    {
        "id":  "art001",
        "doc": (
            "This randomised controlled trial compared aspirin 100 mg/day versus "
            "placebo in 1,200 post-myocardial infarction patients over 24 months. "
            "Primary endpoint: major adverse cardiac events (MACE). Results showed "
            "a 28% relative risk reduction in MACE (p<0.001) with aspirin. "
            "[1] Smith et al., NEJM 2021. [2] Jones et al., Lancet 2020."
        ),
        "meta": {
            "article_type":    "clinical_trial",
            "evidence_level":  "II",
            "domain":          "cardiology",
            "year":            2022,
            "journal_impact":  42.0,
            "citation_count":  85,
            "doi":             "10.1000/ctr001",
            "pmid":            "12345678",
            "citation_density":"dense",
            "cites":           ["art004", "art005"],
        },
    },
    {
        "id":  "art002",
        "doc": (
            "Systematic review and meta-analysis of 23 RCTs (n=45,000) examining "
            "statin therapy in primary prevention of cardiovascular disease. "
            "Pooled relative risk for MI: 0.74 (95% CI 0.68–0.81). NNT=71 over "
            "5 years. Heterogeneity I²=34%. MeSH: statins; primary prevention; "
            "cardiovascular diseases."
        ),
        "meta": {
            "article_type":   "systematic_review",
            "evidence_level": "I",
            "domain":         "cardiology",
            "year":           2023,
            "journal_impact": 38.5,
            "citation_count": 220,
            "doi":            "10.1000/sr002",
            "mesh_terms":     ["statins", "primary prevention", "cardiovascular"],
            "citation_density":"moderate",
        },
    },
    {
        "id":  "art003",
        "doc": (
            "Case report: A 67-year-old male with recurrent glioblastoma treated "
            "with chimeric antigen receptor T-cell (CAR-T) therapy targeting "
            "EGFRvIII. Complete radiological response at 6 months. Cytokine "
            "release syndrome grade 2 observed. Follow-up 18 months; no recurrence."
        ),
        "meta": {
            "article_type":   "case_report",
            "evidence_level": "IV",
            "domain":         "oncology",
            "year":           2021,
            "journal_impact": 8.2,
            "citation_count": 15,
            "doi":            "10.1000/cr003",
            "citation_density":"sparse",
        },
    },
    {
        "id":  "art004",
        "doc": (
            "Preprint: Deep learning model for early detection of atrial fibrillation "
            "from 12-lead ECG achieves AUC 0.97 on a held-out validation set of "
            "50,000 ECGs. Model architecture: ResNet-50 with attention. MeSH: "
            "atrial fibrillation; electrocardiography; deep learning."
        ),
        "meta": {
            "article_type":   "preprint",
            "evidence_level": "III",
            "domain":         "cardiology",
            "year":           2024,
            "journal_impact": 0.0,
            "citation_count": 4,
            "doi":            "10.1101/pre004",
            "mesh_terms":     ["atrial fibrillation", "deep learning", "ECG"],
            "citation_density":"sparse",
        },
    },
    {
        "id":  "art005",
        "doc": (
            "Phase III trial: Pembrolizumab + chemotherapy versus chemotherapy alone "
            "in advanced non-small-cell lung cancer (NSCLC). OS median 22.8 vs 16.7 "
            "months (HR 0.73, p<0.0001). PFS 9.0 vs 4.9 months. Grade ≥3 AEs: 67% "
            "vs 66%. MeSH: lung neoplasms; pembrolizumab; immunotherapy."
        ),
        "meta": {
            "article_type":   "clinical_trial",
            "evidence_level": "II",
            "domain":         "oncology",
            "year":           2023,
            "journal_impact": 35.2,
            "citation_count": 310,
            "doi":            "10.1000/ctr005",
            "mesh_terms":     ["NSCLC", "pembrolizumab", "immunotherapy"],
            "citation_density":"moderate",
            "cited_by":       ["art001"],
        },
    },
    {
        "id":  "art006",
        "doc": (
            "Review of neuroplasticity mechanisms in adult hippocampal neurogenesis. "
            "Topics: BDNF signalling, synaptic potentiation, adult stem cells. "
            "Evidence from rodent models and human post-mortem studies. Implications "
            "for treatment of major depressive disorder and Alzheimer's disease."
        ),
        "meta": {
            "article_type":   "review_article",
            "evidence_level": "V",
            "domain":         "neuroscience",
            "year":           2020,
            "journal_impact": 12.4,
            "citation_count": 98,
            "doi":            "10.1000/rev006",
            "citation_density":"moderate",
        },
    },
]


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def hr(title: str = "") -> None:
    print("\n" + "=" * 60)
    if title:
        print(f"  {title}")
        print("=" * 60)


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

def main() -> None:
    hr("MedChroma — Medical Research Articles Demo")

    # --- 1. Create client (ephemeral for this demo) ----------------------
    client = EphemeralClient()
    print(f"\nClient:  {client}")

    # --- 2. Create collection --------------------------------------------
    col = client.create_collection(
        name="medical_research",
        metadata={"description": "Synthetic clinical research corpus"},
    )
    print(f"Collection created: {col}")

    # --- 3. Ingest with dynamic_index_params ----------------------------
    hr("Ingesting articles with dynamic indexing parameters")

    ids       = [a["id"]   for a in ARTICLES]
    docs      = [a["doc"]  for a in ARTICLES]
    metadatas = [a["meta"] for a in ARTICLES]

    col.add(
        ids=ids,
        documents=docs,
        metadatas=metadatas,
        dynamic_index_params={
            # These are collection-wide defaults; per-item routing_meta
            # is also inferred from the metadata dicts above.
            "embedding_strategy": "tfidf",
            "chunking_mode":      "adaptive",
        },
    )

    print(f"\nIngested {col.count()} articles.")
    print("\nPeek at first 2 items:")
    pprint.pprint(col.peek(limit=2))

    # --- 4. Basic query --------------------------------------------------
    hr("Query 1: Basic similarity search")
    q1 = col.query(
        query_texts=["statin therapy cardiovascular risk reduction"],
        n_results=3,
    )
    print("\nTop-3 results for 'statin therapy cardiovascular risk reduction':")
    for i, (id_, dist) in enumerate(zip(q1["ids"][0], q1["distances"][0])):
        print(f"  {i+1}. {id_}  (distance={dist:.4f})")
        print(f"      {q1['documents'][0][i][:80]}...")

    # --- 5. Query with metadata filter -----------------------------------
    hr("Query 2: Filter by domain=cardiology")
    q2 = col.query(
        query_texts=["atrial fibrillation detection"],
        n_results=5,
        where={"domain": "cardiology"},
    )
    print("\nResults filtered to cardiology domain:")
    for id_, dist in zip(q2["ids"][0], q2["distances"][0]):
        meta = next(a["meta"] for a in ARTICLES if a["id"] == id_)
        print(f"  {id_}  domain={meta['domain']}  type={meta['article_type']}  dist={dist:.4f}")

    # --- 6. Query with evidence-level boost + recency boost --------------
    hr("Query 3: dynamic_retrieval_params — evidence + recency boosting")
    q3 = col.query(
        query_texts=["lung cancer immunotherapy outcomes"],
        n_results=4,
        dynamic_retrieval_params={
            "prioritize_high_evidence": True,   # up-weight I/II evidence
            "boost_recent":             True,   # up-weight 2022–2024 papers
            "recency_window_years":     3,
            "hybrid_weight":            0.4,    # 40% metadata, 60% vector sim
            "expand_citation_context":  True,   # pull in cited articles
            "citation_depth":           1,
        },
    )
    print("\nRe-ranked results (evidence + recency + citation expansion):")
    for id_, dist in zip(q3["ids"][0], q3["distances"][0]):
        meta = next((a["meta"] for a in ARTICLES if a["id"] == id_), {})
        print(
            f"  {id_}  ev={meta.get('evidence_level','?')}  "
            f"year={meta.get('year','?')}  dist={dist:.4f}"
        )

    # --- 7. Where-document filter ----------------------------------------
    hr("Query 4: where_document filter (must contain 'MACE')")
    q4 = col.query(
        query_texts=["cardiac events aspirin"],
        n_results=3,
        where_document={"$contains": "MACE"},
    )
    print("\nResults whose document contains 'MACE':")
    for id_ in q4["ids"][0]:
        print(f"  {id_}")

    # --- 8. Advanced metadata filter with operators ----------------------
    hr("Query 5: evidence_level in [I, II] AND year >= 2022")
    q5 = col.query(
        query_texts=["clinical trial outcomes"],
        n_results=5,
        where={
            "$and": [
                {"evidence_level": {"$in": ["I", "II"]}},
                {"year": {"$gte": 2022}},
            ]
        },
    )
    print("\nFiltered results (evidence I/II, year≥2022):")
    for id_, dist in zip(q5["ids"][0], q5["distances"][0]):
        meta = next(a["meta"] for a in ARTICLES if a["id"] == id_)
        print(f"  {id_}  ev={meta['evidence_level']}  year={meta['year']}  dist={dist:.4f}")

    # --- 9. get() / update() / delete() ---------------------------------
    hr("CRUD operations")

    # get by ids
    rec = col.get(ids=["art001", "art003"], include=["metadatas", "documents"])
    print(f"\nget(['art001','art003']) — {len(rec['ids'])} records returned")

    # update metadata
    col.update(
        ids=["art004"],
        metadatas=[{"article_type": "preprint", "evidence_level": "II",
                    "domain": "cardiology", "year": 2024,
                    "journal_impact": 0.0, "citation_count": 4,
                    "doi": "10.1101/pre004", "version": 2}],
    )
    print("Updated art004 metadata (version=2)")

    # delete one
    col.delete(ids=["art006"])
    print(f"Deleted art006. Collection count: {col.count()}")

    # --- 10. Collection management ---------------------------------------
    hr("Collection management")

    col2 = client.create_collection("pharmacology_db")
    print(f"Created second collection: {col2}")
    print(f"All collections: {[c.name for c in client.list_collections()]}")

    client.delete_collection("pharmacology_db")
    print(f"After delete: {[c.name for c in client.list_collections()]}")

    hr("Demo complete ✓")


if __name__ == "__main__":
    main()
