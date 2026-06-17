#!/usr/bin/env python3
"""
RecruitIQ — Intelligent Candidate Ranking Pipeline
Redrob Data & AI Challenge Submission

Architecture:
  Stage 1 — Honeypot detection (eliminate impossible profiles)
  Stage 2 — Hard disqualifier filters (title/role mismatch)
  Stage 3 — JD understanding: extract implicit + explicit requirements
  Stage 4 — Multi-factor scoring:
               a) Semantic fit (TF-IDF + keyword matching on career text)
               b) Technical skill depth (weighted by proficiency + duration + endorsements)
               c) Career trajectory (product company, growth, not pure services/research)
               d) Experience alignment (5-9 years band)
               e) Location/relocation fit
               f) Behavioral availability multiplier (signals)
  Stage 5 — Re-rank top candidates, generate specific reasoning

Constraints: CPU only, no network, ≤5 min, ≤16GB RAM
"""

import argparse
import csv
import json
import math
import re
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────────────────────────────────────
# JD INTELLIGENCE — what the JD MEANS, not just what it says
# ─────────────────────────────────────────────────────────────────────────────

JD_MUST_HAVE_SKILLS = {
    # Core retrieval/search/embeddings — Tier A
    "embeddings": 10, "vector": 9, "semantic search": 9, "retrieval": 9,
    "sentence-transformers": 9, "sentence transformers": 9,
    "faiss": 8, "pinecone": 8, "weaviate": 8, "qdrant": 8, "milvus": 8,
    "opensearch": 8, "elasticsearch": 8, "hybrid search": 9,
    "dense retrieval": 8, "sparse retrieval": 7, "bm25": 7,
    # Ranking & LLM — Tier A
    "ranking": 9, "re-ranking": 9, "reranking": 9, "learning to rank": 8,
    "llm": 8, "large language model": 8, "fine-tuning": 8, "fine tuning": 8,
    "rag": 9, "retrieval augmented": 9, "lora": 7, "qlora": 7, "peft": 7,
    # Evaluation — Tier A (explicit JD requirement)
    "ndcg": 9, "mrr": 8, "map": 7, "a/b test": 8, "ab test": 8,
    "evaluation framework": 8, "offline eval": 7, "online eval": 7,
    # Python — required
    "python": 7,
    # Nice-to-have skills — Tier B
    "xgboost": 6, "lightgbm": 6, "transformer": 6, "bert": 6,
    "pytorch": 5, "tensorflow": 5, "nlp": 6, "information retrieval": 7,
    "recommendation": 6, "recommendations": 6, "search": 6,
    "matching": 6, "scoring": 6,
}

# These signals from career text indicate product company experience
PRODUCT_COMPANY_SIGNALS = [
    "product company", "startup", "series a", "series b", "saas",
    "shipped to users", "production", "deployed", "real users",
    "at scale", "end-to-end", "grew from", "platform",
]

# These indicate pure services — penalized per JD
SERVICES_COMPANY_SIGNALS = [
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl technologies", "tech mahindra", "mphasis", "hexaware",
    "l&t infotech", "ltimindtree", "mindtree", "consultancy", "outsourcing",
]

# These indicate pure research — penalized per JD
RESEARCH_ONLY_SIGNALS = [
    "phd student", "research intern", "research lab", "academia",
    "university professor", "postdoc", "research scientist at university",
]

# Title red flags — wrong domain
WRONG_DOMAIN_TITLES = [
    "marketing", "sales", "hr ", "human resource", "finance", "accountant",
    "recruiter", "content writer", "seo", "business development",
    "project manager", "product manager", "designer", "ux ", "ui ",
    "graphic design", "data entry", "computer vision", "speech",
    "robotics", "mechanical", "civil", "electrical engineer",
    "frontend developer", "frontend engineer", "mobile developer",
    "android developer", "ios developer", "react native",
]

# Preferred locations per JD
PREFERRED_LOCATIONS = [
    "pune", "noida", "hyderabad", "mumbai", "delhi", "bangalore",
    "bengaluru", "india", "ncr", "gurugram", "gurgaon",
]

REFERENCE_DATE = date(2026, 6, 4)  # Dataset creation date


def parse_date(s):
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# HONEYPOT DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def detect_honeypot(c):
    """Return True if candidate is a honeypot (impossible/fraudulent profile)."""
    profile = c.get("profile", {})
    career = c.get("career_history", [])
    skills = c.get("skills", [])
    yoe = profile.get("years_of_experience", 0)

    # Check 1: career tenure contradictions
    for role in career:
        start = parse_date(role.get("start_date"))
        if not start:
            continue
        company_founded_approx = start
        # If someone has more years of experience than time since graduation
        # and is at a company that's very young
        duration = role.get("duration_months", 0)
        stated_yoe = yoe
        if duration > 0 and start:
            years_since_start = (REFERENCE_DATE - start).days / 365
            if years_since_start < 0:  # future start date
                return True
            if duration / 12 > years_since_start + 0.5:  # duration > time since start
                return True

    # Check 2: too many expert skills with 0 months
    expert_zero_months = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and s.get("duration_months", 1) == 0
    )
    if expert_zero_months >= 5:
        return True

    # Check 3: years_of_experience vs career history total
    total_career_months = sum(r.get("duration_months", 0) for r in career)
    if total_career_months > 0:
        career_years = total_career_months / 12
        if yoe > career_years + 15:  # More than 15 years unaccounted
            return True

    # Check 4: impossible proficiency claims
    skills_by_name = {s["name"].lower(): s for s in skills}
    # Expert in 10+ skills with near-zero total duration
    expert_skills = [s for s in skills if s.get("proficiency") == "expert"]
    if len(expert_skills) >= 10:
        avg_duration = sum(s.get("duration_months", 0) for s in expert_skills) / len(expert_skills)
        if avg_duration < 3:
            return True

    return False


# ─────────────────────────────────────────────────────────────────────────────
# HARD DISQUALIFIER
# ─────────────────────────────────────────────────────────────────────────────

def hard_disqualify(c):
    """Return (disqualified: bool, reason: str)"""
    profile = c.get("profile", {})
    title = profile.get("current_title", "").lower()
    country = profile.get("country", "").lower()
    yoe = profile.get("years_of_experience", 0)

    # Wrong domain titles — definitive mismatch
    for bad_title in WRONG_DOMAIN_TITLES:
        if bad_title in title:
            return True, f"wrong_domain:{bad_title}"

    # Pure CV/NLP mismatch titles
    if title in ["hr manager", "hr executive", "content writer", "copywriter"]:
        return True, "wrong_role"

    # Outside India, not willing to relocate
    if country and country not in ["india", ""]:
        signals = c.get("redrob_signals", {})
        if not signals.get("willing_to_relocate", False):
            return True, "outside_india_no_relocation"

    return False, ""


# ─────────────────────────────────────────────────────────────────────────────
# SKILL SCORING
# ─────────────────────────────────────────────────────────────────────────────

PROFICIENCY_WEIGHT = {"beginner": 0.25, "intermediate": 0.55, "advanced": 0.85, "expert": 1.0}

def score_skills(c):
    """Score technical skill fit against JD requirements."""
    skills = c.get("skills", [])
    signals = c.get("redrob_signals", {})
    assessment_scores = signals.get("skill_assessment_scores", {})

    total_score = 0.0
    max_possible = 0.0
    matched_skills = []

    for skill in skills:
        name_lower = skill["name"].lower()

        # Find if this skill matches any JD requirement
        best_jd_weight = 0
        best_jd_key = None
        for jd_skill, weight in JD_MUST_HAVE_SKILLS.items():
            if jd_skill in name_lower or name_lower in jd_skill:
                if weight > best_jd_weight:
                    best_jd_weight = weight
                    best_jd_key = jd_skill

        if best_jd_weight == 0:
            continue

        max_possible += best_jd_weight

        # Proficiency multiplier
        prof_mult = PROFICIENCY_WEIGHT.get(skill.get("proficiency", "beginner"), 0.25)

        # Duration multiplier (diminishing returns after 24 months)
        duration = skill.get("duration_months", 0)
        dur_mult = min(1.0, 0.4 + 0.6 * (1 - math.exp(-duration / 18)))

        # Endorsement signal (log-scaled, caps at ~50)
        endt = skill.get("endorsements", 0)
        endt_mult = 0.8 + 0.2 * min(1.0, math.log1p(endt) / math.log1p(50))

        # Assessment score if available
        skill_score = best_jd_weight * prof_mult * dur_mult * endt_mult

        # Boost if they have a platform assessment
        for assess_name, assess_score in assessment_scores.items():
            if assess_name.lower() in name_lower or name_lower in assess_name.lower():
                assess_mult = 0.8 + 0.4 * (assess_score / 100)
                skill_score *= assess_mult
                break

        total_score += skill_score
        matched_skills.append((skill["name"], round(skill_score, 2)))

    if max_possible == 0:
        return 0.0, []

    # Normalize — but reward breadth, cap at 1.0
    normalized = min(1.0, total_score / (max_possible * 0.45))
    return normalized, sorted(matched_skills, key=lambda x: -x[1])[:5]


# ─────────────────────────────────────────────────────────────────────────────
# CAREER TRAJECTORY SCORING
# ─────────────────────────────────────────────────────────────────────────────

def score_career(c):
    """Analyze career history for product company experience, trajectory, progression."""
    career = c.get("career_history", [])
    profile = c.get("profile", {})

    if not career:
        return 0.0, ""

    score = 0.5  # baseline
    notes = []

    # 1. Product company vs services company
    all_company_text = " ".join([
        r.get("company", "").lower() + " " + r.get("description", "").lower()
        for r in career
    ])
    current_industry = profile.get("current_industry", "").lower()

    product_hits = sum(1 for sig in PRODUCT_COMPANY_SIGNALS if sig in all_company_text)
    services_hits = sum(1 for sig in SERVICES_COMPANY_SIGNALS if sig in all_company_text)

    if product_hits >= 2:
        score += 0.2
        notes.append("product_company_exp")
    if services_hits >= 2 and product_hits == 0:
        score -= 0.25
        notes.append("services_only")

    # 2. Avoid pure services companies as CURRENT employer
    current_company = profile.get("current_company", "").lower()
    for svc in SERVICES_COMPANY_SIGNALS:
        if svc in current_company:
            score -= 0.1
            notes.append(f"currently_at_services:{svc}")
            break

    # 3. Production deployment signals in descriptions
    all_desc = " ".join(r.get("description", "") for r in career).lower()
    prod_signals = ["deployed", "production", "real users", "shipped", "scale",
                    "launched", "A/B", "a/b test", "retrieval", "ranking system",
                    "recommendation", "search system", "vector", "embedding"]
    prod_hits = sum(1 for s in prod_signals if s in all_desc)
    if prod_hits >= 3:
        score += 0.15
        notes.append("production_systems")
    elif prod_hits >= 1:
        score += 0.05

    # 4. Career stability — avoid title-chaser pattern (many short stints)
    short_stints = sum(1 for r in career if r.get("duration_months", 0) < 18 and not r.get("is_current"))
    if short_stints >= 3:
        score -= 0.1
        notes.append("multiple_short_stints")

    # 5. Pure research penalty
    for sig in RESEARCH_ONLY_SIGNALS:
        if sig in all_company_text:
            score -= 0.15
            notes.append("research_only_background")
            break

    # 6. Company size diversity — worked at both small and large (indicates adaptability)
    sizes = [r.get("company_size", "") for r in career]
    has_small = any(s in ["1-10", "11-50", "51-200"] for s in sizes)
    has_large = any(s in ["1001-5000", "5001-10000", "10001+"] for s in sizes)
    if has_small and has_large:
        score += 0.05
        notes.append("mixed_company_sizes")

    return max(0.0, min(1.0, score)), "|".join(notes)


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIENCE SCORING
# ─────────────────────────────────────────────────────────────────────────────

def score_experience(yoe):
    """JD wants 5-9 years. Peak score at 6-8, penalty outside band."""
    if yoe < 3:
        return 0.1
    elif yoe < 5:
        return 0.3 + 0.4 * ((yoe - 3) / 2)
    elif yoe <= 9:
        # Peak at 6-8
        dist_from_peak = abs(yoe - 7)
        return 1.0 - 0.05 * dist_from_peak
    elif yoe <= 12:
        return 0.7 - 0.07 * (yoe - 9)
    else:
        return max(0.2, 0.5 - 0.02 * (yoe - 12))


# ─────────────────────────────────────────────────────────────────────────────
# LOCATION SCORING
# ─────────────────────────────────────────────────────────────────────────────

def score_location(c):
    """JD prefers Pune/Noida, open to Hyderabad/Mumbai/Delhi NCR."""
    profile = c.get("profile", {})
    signals = c.get("redrob_signals", {})

    location = profile.get("location", "").lower()
    country = profile.get("country", "").lower()
    willing_to_relocate = signals.get("willing_to_relocate", False)

    # Tier 1: Already in preferred cities
    if any(loc in location for loc in ["pune", "noida", "delhi", "ncr", "gurugram", "gurgaon"]):
        return 1.0
    # Tier 2: Other major Indian cities mentioned in JD
    elif any(loc in location for loc in ["hyderabad", "mumbai", "bangalore", "bengaluru"]):
        return 0.85
    # Tier 3: India but different city, willing to relocate
    elif country == "india" and willing_to_relocate:
        return 0.65
    # Tier 4: India, not relocating
    elif country == "india":
        return 0.45
    # Tier 5: Outside India, willing to relocate
    elif willing_to_relocate:
        return 0.2
    else:
        return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# BEHAVIORAL AVAILABILITY MULTIPLIER
# ─────────────────────────────────────────────────────────────────────────────

def behavioral_multiplier(c):
    """
    Converts platform signals into an availability/hirability multiplier.
    A perfect-on-paper candidate who is inactive is not actually hirable.
    Returns a float in [0.3, 1.2].
    """
    signals = c.get("redrob_signals", {})

    # Recency of activity
    last_active = parse_date(signals.get("last_active_date"))
    if last_active:
        days_inactive = (REFERENCE_DATE - last_active).days
        if days_inactive > 180:
            activity_score = 0.2
        elif days_inactive > 90:
            activity_score = 0.5
        elif days_inactive > 30:
            activity_score = 0.75
        else:
            activity_score = 1.0
    else:
        activity_score = 0.5

    # Open to work
    otw = 1.1 if signals.get("open_to_work_flag", False) else 0.9

    # Recruiter response rate
    rr = signals.get("recruiter_response_rate", 0.5)
    rr_score = 0.5 + 0.5 * rr

    # Notice period — JD explicitly wants sub-30 or buyout
    notice = signals.get("notice_period_days", 60)
    if notice <= 30:
        notice_score = 1.0
    elif notice <= 60:
        notice_score = 0.85
    elif notice <= 90:
        notice_score = 0.7
    else:
        notice_score = 0.5

    # Interview completion rate
    icr = signals.get("interview_completion_rate", 0.7)

    # Profile completeness
    completeness = signals.get("profile_completeness_score", 70) / 100

    # GitHub activity (positive signal for engineers)
    github = signals.get("github_activity_score", -1)
    github_score = 0.5 if github < 0 else min(1.0, 0.5 + github / 200)

    # Composite
    mult = (
        0.30 * activity_score +
        0.20 * rr_score +
        0.15 * notice_score +
        0.15 * icr +
        0.10 * completeness +
        0.10 * github_score
    ) * otw

    return max(0.3, min(1.2, mult))


# ─────────────────────────────────────────────────────────────────────────────
# SEMANTIC TEXT MATCH (TF-IDF on career descriptions)
# ─────────────────────────────────────────────────────────────────────────────

JD_TEXT = """
Senior AI Engineer production embeddings vector database retrieval ranking
semantic search hybrid search BM25 dense retrieval sentence transformers
FAISS Pinecone Weaviate Qdrant Milvus OpenSearch Elasticsearch
LLM fine-tuning LoRA PEFT evaluation framework NDCG MRR MAP A/B testing
Python recommendation system matching scoring NLP information retrieval
product company startup shipped users production deployed at scale
RAG retrieval augmented generation learning to rank reranking
""".strip()


def build_corpus_and_score(candidates_subset):
    """
    Build TF-IDF index on career text + skills text for all candidates.
    Returns array of semantic scores.
    """
    texts = []
    for c in candidates_subset:
        career_text = " ".join(
            r.get("description", "") + " " + r.get("title", "") + " " + r.get("company", "")
            for r in c.get("career_history", [])
        )
        skills_text = " ".join(s.get("name", "") for s in c.get("skills", []))
        summary = c.get("profile", {}).get("summary", "")
        headline = c.get("profile", {}).get("headline", "")
        texts.append(f"{headline} {summary} {skills_text} {career_text}")

    all_texts = [JD_TEXT] + texts
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=20000,
        min_df=1,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    jd_vec = tfidf_matrix[0]
    candidate_vecs = tfidf_matrix[1:]
    sims = cosine_similarity(jd_vec, candidate_vecs)[0]
    return sims


# ─────────────────────────────────────────────────────────────────────────────
# REASONING GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

def generate_reasoning(c, scores, rank):
    """Generate specific, factual, rank-consistent reasoning for each candidate."""
    profile = c.get("profile", {})
    signals = c.get("redrob_signals", {})
    career = c.get("career_history", [])

    name = profile.get("anonymized_name", "Candidate")
    title = profile.get("current_title", "")
    company = profile.get("current_company", "")
    yoe = profile.get("years_of_experience", 0)
    location = profile.get("location", "")
    notice = signals.get("notice_period_days", 60)
    rr = signals.get("recruiter_response_rate", 0.5)
    last_active = parse_date(signals.get("last_active_date"))
    otw = signals.get("open_to_work_flag", False)

    skill_str = ", ".join(s[0] for s in scores["top_skills"][:3]) if scores["top_skills"] else "general ML"
    days_inactive = (REFERENCE_DATE - last_active).days if last_active else 999

    # Identify strongest evidence of product deployment from career
    prod_evidence = ""
    for role in career[:2]:
        desc = role.get("description", "").lower()
        for sig in ["production", "deployed", "shipped", "at scale", "real users", "vector", "embedding", "ranking", "retrieval"]:
            if sig in desc:
                prod_evidence = role.get("title", "") + " at " + role.get("company", "")
                break
        if prod_evidence:
            break

    concerns = []
    if notice > 60:
        concerns.append(f"{notice}d notice")
    if rr < 0.3:
        concerns.append(f"low response rate ({int(rr*100)}%)")
    if days_inactive > 60:
        concerns.append(f"inactive {days_inactive}d")
    if not otw:
        concerns.append("not flagged open-to-work")

    # Build reasoning based on rank tier
    if rank <= 10:
        base = f"{title} at {company}, {yoe:.1f}yrs; strong match on {skill_str}"
        if prod_evidence:
            base += f"; production deployment evidence ({prod_evidence})"
        if location:
            base += f"; {location}-based"
        if concerns:
            base += f". Concern: {', '.join(concerns)}"
        else:
            base += f"; notice {notice}d, response rate {int(rr*100)}%"
    elif rank <= 30:
        base = f"{title}, {yoe:.1f}yrs, skills in {skill_str}"
        if concerns:
            base += f". Flagged: {', '.join(concerns[:2])}"
        if prod_evidence:
            base += f"; has production role ({prod_evidence})"
    elif rank <= 60:
        base = f"{title} ({yoe:.1f}yrs); partial skill match ({skill_str})"
        if concerns:
            base += f"; concerns: {', '.join(concerns[:2])}"
        else:
            base += f"; {location}, notice {notice}d"
    else:
        base = f"{title}, {yoe:.1f}yrs; adjacent skills ({skill_str}); ranked lower due to"
        issues = concerns[:2] if concerns else ["weaker technical depth on core JD requirements"]
        base += f" {', '.join(issues)}"

    return base[:300]  # Hard cap per CSV column safety


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

SCORE_WEIGHTS = {
    "semantic":    0.22,
    "skills":      0.30,
    "career":      0.22,
    "experience":  0.12,
    "location":    0.08,
    # behavioral is a multiplier, not additive
}

def score_candidate(c, semantic_score):
    skill_score, top_skills = score_skills(c)
    career_score, career_notes = score_career(c)
    yoe = c.get("profile", {}).get("years_of_experience", 0)
    exp_score = score_experience(yoe)
    loc_score = score_location(c)
    behav_mult = behavioral_multiplier(c)

    base_score = (
        SCORE_WEIGHTS["semantic"]   * semantic_score +
        SCORE_WEIGHTS["skills"]     * skill_score +
        SCORE_WEIGHTS["career"]     * career_score +
        SCORE_WEIGHTS["experience"] * exp_score +
        SCORE_WEIGHTS["location"]   * loc_score
    )

    final_score = base_score * behav_mult

    return {
        "final": final_score,
        "semantic": semantic_score,
        "skills": skill_score,
        "career": career_score,
        "experience": exp_score,
        "location": loc_score,
        "behavioral_mult": behav_mult,
        "top_skills": top_skills,
        "career_notes": career_notes,
    }


def main():
    parser = argparse.ArgumentParser(description="RecruitIQ Candidate Ranker")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl (or .jsonl.gz)")
    parser.add_argument("--out", required=True, help="Output CSV path (e.g. team_xxx.csv)")
    parser.add_argument("--top-n", type=int, default=100, help="Number of candidates to output (default 100)")
    args = parser.parse_args()

    candidate_path = Path(args.candidates)
    out_path = Path(args.out)

    print(f"[RecruitIQ] Loading candidates from {candidate_path}...")

    import gzip
    candidates = []
    open_fn = gzip.open if str(candidate_path).endswith(".gz") else open
    mode = "rt" if str(candidate_path).endswith(".gz") else "r"

    with open_fn(candidate_path, mode, encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)
        if first_char == "[":
            # JSON array format (sample_candidates.json)
            candidates = json.load(f)
            print(f"  Loaded {len(candidates)} candidates (JSON array format)")
        else:
            # JSONL format (candidates.jsonl or .jsonl.gz)
            for i, line in enumerate(f):
                line = line.strip()
                if line:
                    candidates.append(json.loads(line))
                if (i + 1) % 10000 == 0:
                    print(f"  Loaded {i+1} candidates...")

    print(f"[RecruitIQ] Total candidates loaded: {len(candidates)}")

    # Stage 1: Honeypot detection
    print("[RecruitIQ] Stage 1: Honeypot detection...")
    honeypots = set()
    for c in candidates:
        if detect_honeypot(c):
            honeypots.add(c["candidate_id"])
    print(f"  Detected {len(honeypots)} honeypot candidates — excluded")

    # Stage 2: Hard disqualifiers
    print("[RecruitIQ] Stage 2: Hard disqualifier filtering...")
    disqualified = {}
    for c in candidates:
        if c["candidate_id"] in honeypots:
            continue
        dq, reason = hard_disqualify(c)
        if dq:
            disqualified[c["candidate_id"]] = reason

    print(f"  Disqualified {len(disqualified)} candidates on hard filters")

    # Active candidate pool
    active = [c for c in candidates
              if c["candidate_id"] not in honeypots
              and c["candidate_id"] not in disqualified]
    print(f"  Active pool after filtering: {len(active)} candidates")

    # Stage 3: Semantic TF-IDF scoring (batch — fast on CPU)
    print("[RecruitIQ] Stage 3: TF-IDF semantic scoring...")
    semantic_scores = build_corpus_and_score(active)
    print(f"  Semantic scoring complete")

    # Stage 4: Multi-factor scoring
    print("[RecruitIQ] Stage 4: Multi-factor scoring...")
    scored = []
    for i, c in enumerate(active):
        scores = score_candidate(c, float(semantic_scores[i]))
        scored.append((c, scores))

    # Sort by final score descending
    scored.sort(key=lambda x: -x[1]["final"])

    # Take top N
    top_n = scored[:args.top_n]

    # Stage 5: Generate reasoning and write CSV
    print(f"[RecruitIQ] Stage 5: Writing top {args.top_n} to {out_path}...")

    # Normalize scores to [0.4, 0.99] range monotonically
    raw_scores = [s["final"] for _, s in top_n]
    min_s, max_s = min(raw_scores), max(raw_scores)
    score_range = max_s - min_s if max_s > min_s else 1.0

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])

        for rank, (c, scores) in enumerate(top_n, 1):
            # Normalize to 0.40–0.99 range
            normalized = 0.40 + 0.59 * (scores["final"] - min_s) / score_range
            # Ensure strict non-increasing (add tiny epsilon)
            normalized = round(normalized - (rank - 1) * 1e-7, 6)

            reasoning = generate_reasoning(c, scores, rank)
            writer.writerow([
                c["candidate_id"],
                rank,
                round(normalized, 4),
                reasoning,
            ])

    print(f"[RecruitIQ] Done! Submission written to: {out_path}")
    print(f"  Top candidate: {top_n[0][0]['candidate_id']} (score={top_n[0][1]['final']:.4f})")
    print(f"  Skill distribution in top 10:")
    for _, (c, s) in enumerate(top_n[:5]):
        p = c['profile']
        print(f"    {c['candidate_id']} | {p['current_title']} | {p['years_of_experience']}yrs | skills: {[sk[0] for sk in s['top_skills'][:3]]}")


if __name__ == "__main__":
    main()
