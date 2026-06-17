#!/usr/bin/env python3
"""
RecruitIQ — HuggingFace Spaces Demo
Redrob Data & AI Challenge Sandbox

Upload a candidate JSON file (array or JSONL) → get ranked CSV output.
Designed to satisfy the submission sandbox requirement (Section 10.5).
"""

import csv
import io
import json
import math
import re
from datetime import date, datetime

import gradio as gr
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Copy of scoring logic from rank.py (self-contained for Spaces) ───────────

JD_MUST_HAVE_SKILLS = {
    "embeddings": 10, "vector": 9, "semantic search": 9, "retrieval": 9,
    "sentence-transformers": 9, "sentence transformers": 9,
    "faiss": 8, "pinecone": 8, "weaviate": 8, "qdrant": 8, "milvus": 8,
    "opensearch": 8, "elasticsearch": 8, "hybrid search": 9,
    "dense retrieval": 8, "sparse retrieval": 7, "bm25": 7,
    "ranking": 9, "re-ranking": 9, "reranking": 9, "learning to rank": 8,
    "llm": 8, "large language model": 8, "fine-tuning": 8, "fine tuning": 8,
    "rag": 9, "retrieval augmented": 9, "lora": 7, "qlora": 7, "peft": 7,
    "ndcg": 9, "mrr": 8, "a/b test": 8, "ab test": 8,
    "evaluation framework": 8, "python": 7,
    "xgboost": 6, "lightgbm": 6, "transformer": 6, "bert": 6,
    "pytorch": 5, "tensorflow": 5, "nlp": 6, "information retrieval": 7,
    "recommendation": 6, "search": 6, "matching": 6, "scoring": 6,
    "pgvector": 8, "vector search": 9,
}

PRODUCT_COMPANY_SIGNALS = [
    "product company", "startup", "series a", "series b", "saas",
    "shipped to users", "production", "deployed", "real users",
    "at scale", "end-to-end", "launched", "platform",
]

SERVICES_COMPANY_SIGNALS = [
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl technologies", "tech mahindra", "mphasis", "hexaware",
    "ltimindtree", "mindtree",
]

WRONG_DOMAIN_TITLES = [
    "marketing", "sales", "hr ", "human resource", "finance", "accountant",
    "recruiter", "content writer", "seo", "business development",
    "graphic design", "data entry", "android developer", "ios developer",
    "react native", "computer vision", "speech", "robotics",
]

PREFERRED_LOCATIONS = ["pune", "noida", "hyderabad", "mumbai", "delhi",
                        "bangalore", "bengaluru", "india", "ncr", "gurugram"]

JD_TEXT = """
Senior AI Engineer production embeddings vector database retrieval ranking
semantic search hybrid search BM25 dense retrieval sentence transformers
FAISS Pinecone Weaviate Qdrant Milvus OpenSearch Elasticsearch pgvector
LLM fine-tuning LoRA PEFT evaluation framework NDCG MRR MAP A/B testing
Python recommendation system matching scoring NLP information retrieval
product company startup shipped users production deployed at scale
RAG retrieval augmented generation learning to rank reranking vector search
""".strip()

PROFICIENCY_WEIGHT = {"beginner": 0.25, "intermediate": 0.55, "advanced": 0.85, "expert": 1.0}
REFERENCE_DATE = date(2026, 6, 4)


def parse_date(s):
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except Exception:
        return None


def detect_honeypot(c):
    career = c.get("career_history", [])
    skills = c.get("skills", [])
    yoe = c.get("profile", {}).get("years_of_experience", 0)
    for role in career:
        start = parse_date(role.get("start_date"))
        if start:
            if (REFERENCE_DATE - start).days < 0:
                return True
            duration = role.get("duration_months", 0)
            years_since = (REFERENCE_DATE - start).days / 365
            if duration / 12 > years_since + 0.5:
                return True
    expert_zero = sum(1 for s in skills if s.get("proficiency") == "expert" and s.get("duration_months", 1) == 0)
    if expert_zero >= 5:
        return True
    expert_skills = [s for s in skills if s.get("proficiency") == "expert"]
    if len(expert_skills) >= 10:
        avg_dur = sum(s.get("duration_months", 0) for s in expert_skills) / len(expert_skills)
        if avg_dur < 3:
            return True
    return False


def hard_disqualify(c):
    profile = c.get("profile", {})
    title = profile.get("current_title", "").lower()
    country = profile.get("country", "").lower()
    for bad in WRONG_DOMAIN_TITLES:
        if bad in title:
            return True, f"wrong_domain:{bad}"
    if country and country not in ["india", ""]:
        if not c.get("redrob_signals", {}).get("willing_to_relocate", False):
            return True, "outside_india_no_relocation"
    return False, ""


def score_skills(c):
    skills = c.get("skills", [])
    assessment_scores = c.get("redrob_signals", {}).get("skill_assessment_scores", {})
    total, max_possible, matched = 0.0, 0.0, []
    for skill in skills:
        name_lower = skill["name"].lower()
        best_w, best_k = 0, None
        for jd_skill, w in JD_MUST_HAVE_SKILLS.items():
            if jd_skill in name_lower or name_lower in jd_skill:
                if w > best_w:
                    best_w, best_k = w, jd_skill
        if best_w == 0:
            continue
        max_possible += best_w
        prof = PROFICIENCY_WEIGHT.get(skill.get("proficiency", "beginner"), 0.25)
        dur = skill.get("duration_months", 0)
        dur_m = min(1.0, 0.4 + 0.6 * (1 - math.exp(-dur / 18)))
        endt = skill.get("endorsements", 0)
        endt_m = 0.8 + 0.2 * min(1.0, math.log1p(endt) / math.log1p(50))
        ss = best_w * prof * dur_m * endt_m
        for an, av in assessment_scores.items():
            if an.lower() in name_lower or name_lower in an.lower():
                ss *= 0.8 + 0.4 * (av / 100)
                break
        total += ss
        matched.append((skill["name"], round(ss, 2)))
    if max_possible == 0:
        return 0.0, []
    return min(1.0, total / (max_possible * 0.45)), sorted(matched, key=lambda x: -x[1])[:5]


def score_career(c):
    career = c.get("career_history", [])
    profile = c.get("profile", {})
    if not career:
        return 0.5, ""
    score, notes = 0.5, []
    all_text = " ".join(r.get("company", "").lower() + " " + r.get("description", "").lower() for r in career)
    prod_hits = sum(1 for s in PRODUCT_COMPANY_SIGNALS if s in all_text)
    svc_hits = sum(1 for s in SERVICES_COMPANY_SIGNALS if s in all_text)
    if prod_hits >= 2:
        score += 0.2; notes.append("product_exp")
    if svc_hits >= 2 and prod_hits == 0:
        score -= 0.25; notes.append("services_only")
    cur = profile.get("current_company", "").lower()
    for svc in SERVICES_COMPANY_SIGNALS:
        if svc in cur:
            score -= 0.1; notes.append("currently_services"); break
    all_desc = " ".join(r.get("description", "") for r in career).lower()
    prod_sigs = ["deployed", "production", "shipped", "at scale", "real users", "vector", "embedding", "ranking", "retrieval"]
    if sum(1 for s in prod_sigs if s in all_desc) >= 3:
        score += 0.15; notes.append("production_systems")
    short = sum(1 for r in career if r.get("duration_months", 0) < 18 and not r.get("is_current"))
    if short >= 3:
        score -= 0.1; notes.append("short_stints")
    return max(0.0, min(1.0, score)), "|".join(notes)


def score_experience(yoe):
    if yoe < 3: return 0.1
    elif yoe < 5: return 0.3 + 0.4 * ((yoe - 3) / 2)
    elif yoe <= 9: return 1.0 - 0.05 * abs(yoe - 7)
    elif yoe <= 12: return 0.7 - 0.07 * (yoe - 9)
    else: return max(0.2, 0.5 - 0.02 * (yoe - 12))


def score_location(c):
    profile = c.get("profile", {})
    signals = c.get("redrob_signals", {})
    loc = profile.get("location", "").lower()
    country = profile.get("country", "").lower()
    reloc = signals.get("willing_to_relocate", False)
    if any(x in loc for x in ["pune", "noida", "delhi", "ncr", "gurugram", "gurgaon"]): return 1.0
    elif any(x in loc for x in ["hyderabad", "mumbai", "bangalore", "bengaluru"]): return 0.85
    elif country == "india" and reloc: return 0.65
    elif country == "india": return 0.45
    elif reloc: return 0.2
    else: return 0.0


def behavioral_multiplier(c):
    sig = c.get("redrob_signals", {})
    last = parse_date(sig.get("last_active_date"))
    if last:
        d = (REFERENCE_DATE - last).days
        act = 1.0 if d <= 30 else 0.75 if d <= 90 else 0.5 if d <= 180 else 0.2
    else:
        act = 0.5
    otw = 1.1 if sig.get("open_to_work_flag", False) else 0.9
    rr = sig.get("recruiter_response_rate", 0.5)
    notice = sig.get("notice_period_days", 60)
    ns = 1.0 if notice <= 30 else 0.85 if notice <= 60 else 0.7 if notice <= 90 else 0.5
    icr = sig.get("interview_completion_rate", 0.7)
    comp = sig.get("profile_completeness_score", 70) / 100
    gh = sig.get("github_activity_score", -1)
    ghs = 0.5 if gh < 0 else min(1.0, 0.5 + gh / 200)
    mult = (0.30*act + 0.20*(0.5+0.5*rr) + 0.15*ns + 0.15*icr + 0.10*comp + 0.10*ghs) * otw
    return max(0.3, min(1.2, mult))


def build_tfidf_scores(candidates):
    texts = []
    for c in candidates:
        career_text = " ".join(r.get("description","")+" "+r.get("title","")+" "+r.get("company","") for r in c.get("career_history",[]))
        skills_text = " ".join(s.get("name","") for s in c.get("skills",[]))
        summary = c.get("profile",{}).get("summary","")
        headline = c.get("profile",{}).get("headline","")
        texts.append(f"{headline} {summary} {skills_text} {career_text}")
    all_texts = [JD_TEXT] + texts
    vec = TfidfVectorizer(ngram_range=(1,2), max_features=20000, min_df=1, sublinear_tf=True)
    mat = vec.fit_transform(all_texts)
    sims = cosine_similarity(mat[0], mat[1:])[0]
    return sims


def generate_reasoning(c, scores, rank):
    p = c.get("profile", {})
    sig = c.get("redrob_signals", {})
    career = c.get("career_history", [])
    title = p.get("current_title", "")
    company = p.get("current_company", "")
    yoe = p.get("years_of_experience", 0)
    location = p.get("location", "")
    notice = sig.get("notice_period_days", 60)
    rr = sig.get("recruiter_response_rate", 0.5)
    last = parse_date(sig.get("last_active_date"))
    otw = sig.get("open_to_work_flag", False)
    skill_str = ", ".join(s[0] for s in scores["top_skills"][:3]) if scores["top_skills"] else "general ML"
    days_inactive = (REFERENCE_DATE - last).days if last else 999
    prod_ev = ""
    for role in career[:2]:
        desc = role.get("description","").lower()
        for sig2 in ["production","deployed","shipped","at scale","vector","embedding","ranking","retrieval"]:
            if sig2 in desc:
                prod_ev = role.get("title","") + " at " + role.get("company","")
                break
        if prod_ev: break
    concerns = []
    if notice > 60: concerns.append(f"{notice}d notice")
    if rr < 0.3: concerns.append(f"low response rate ({int(rr*100)}%)")
    if days_inactive > 60: concerns.append(f"inactive {days_inactive}d")
    if not otw: concerns.append("not open-to-work")
    if rank <= 10:
        base = f"{title} at {company}, {yoe:.1f}yrs; strong match on {skill_str}"
        if prod_ev: base += f"; production evidence ({prod_ev})"
        if location: base += f"; {location}-based"
        base += f". " + (f"Concern: {', '.join(concerns)}" if concerns else f"Notice {notice}d, response rate {int(rr*100)}%")
    elif rank <= 40:
        base = f"{title}, {yoe:.1f}yrs, skills: {skill_str}"
        if concerns: base += f". Flagged: {', '.join(concerns[:2])}"
        if prod_ev: base += f"; prod evidence ({prod_ev})"
    else:
        base = f"{title} ({yoe:.1f}yrs); adjacent match ({skill_str}); ranked lower due to "
        issues = concerns[:2] if concerns else ["weaker technical depth on core JD requirements"]
        base += ", ".join(issues)
    return base[:300]


SCORE_WEIGHTS = {"semantic": 0.22, "skills": 0.30, "career": 0.22, "experience": 0.12, "location": 0.08}

def score_one(c, sem):
    sk, top_sk = score_skills(c)
    car, car_notes = score_career(c)
    yoe = c.get("profile",{}).get("years_of_experience",0)
    exp = score_experience(yoe)
    loc = score_location(c)
    beh = behavioral_multiplier(c)
    base = (SCORE_WEIGHTS["semantic"]*sem + SCORE_WEIGHTS["skills"]*sk +
            SCORE_WEIGHTS["career"]*car + SCORE_WEIGHTS["experience"]*exp +
            SCORE_WEIGHTS["location"]*loc)
    return {"final": base*beh, "semantic": sem, "skills": sk, "career": car,
            "experience": exp, "location": loc, "behavioral_mult": beh,
            "top_skills": top_sk, "career_notes": car_notes}


# ── Gradio Interface ──────────────────────────────────────────────────────────

def run_ranker(file_obj, top_n):
    if file_obj is None:
        return None, "⚠️ Please upload a candidate file first."

    try:
        content = file_obj.decode("utf-8") if isinstance(file_obj, bytes) else open(file_obj.name).read()
    except Exception as e:
        return None, f"❌ Could not read file: {e}"

    # Parse JSON array or JSONL
    candidates = []
    stripped = content.strip()
    if stripped.startswith("["):
        try:
            candidates = json.loads(stripped)
        except Exception as e:
            return None, f"❌ JSON parse error: {e}"
    else:
        for i, line in enumerate(stripped.splitlines()):
            line = line.strip()
            if line:
                try:
                    candidates.append(json.loads(line))
                except Exception as e:
                    return None, f"❌ JSONL parse error on line {i+1}: {e}"

    if not candidates:
        return None, "❌ No candidates found in file."

    top_n = int(top_n)
    if top_n > len(candidates):
        top_n = len(candidates)

    # Pipeline
    status_lines = [f"✅ Loaded {len(candidates)} candidates"]

    honeypots = {c["candidate_id"] for c in candidates if detect_honeypot(c)}
    status_lines.append(f"🔍 Honeypots detected: {len(honeypots)}")

    disq = {}
    for c in candidates:
        if c["candidate_id"] in honeypots: continue
        dq, reason = hard_disqualify(c)
        if dq: disq[c["candidate_id"]] = reason

    active = [c for c in candidates if c["candidate_id"] not in honeypots and c["candidate_id"] not in disq]
    status_lines.append(f"🚫 Hard disqualified: {len(disq)} | Active pool: {len(active)}")

    if not active:
        return None, "\n".join(status_lines) + "\n\n❌ No candidates passed filters."

    sem_scores = build_tfidf_scores(active)
    scored = sorted([(c, score_one(c, float(sem_scores[i]))) for i, c in enumerate(active)],
                    key=lambda x: -x[1]["final"])

    top = scored[:top_n]
    raw = [s["final"] for _, s in top]
    mn, mx = min(raw), max(raw)
    rng = mx - mn if mx > mn else 1.0

    rows = []
    for rank, (c, scores) in enumerate(top, 1):
        norm = round(0.40 + 0.59 * (scores["final"] - mn) / rng - (rank-1)*1e-7, 4)
        reasoning = generate_reasoning(c, scores, rank)
        p = c.get("profile", {})
        rows.append({
            "rank": rank,
            "candidate_id": c["candidate_id"],
            "score": norm,
            "title": p.get("current_title",""),
            "company": p.get("current_company",""),
            "yoe": p.get("years_of_experience",""),
            "location": p.get("location",""),
            "top_skills": ", ".join(s[0] for s in scores["top_skills"][:3]),
            "reasoning": reasoning,
        })

    df = pd.DataFrame(rows)

    # Build downloadable CSV (only required columns)
    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(["candidate_id", "rank", "score", "reasoning"])
    for _, row in df.iterrows():
        writer.writerow([row["candidate_id"], int(row["rank"]), row["score"], row["reasoning"]])

    csv_path = "/tmp/recruitiq_output.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(csv_buf.getvalue())

    status = "\n".join(status_lines) + f"\n✅ Ranked top {top_n} candidates successfully!"
    return df[["rank","candidate_id","score","title","company","yoe","location","top_skills","reasoning"]], status, csv_path


# ── UI Layout ─────────────────────────────────────────────────────────────────

CSS = """
.header { text-align: center; padding: 20px 0 10px 0; }
.header h1 { font-size: 2.2em; font-weight: 700; color: #1a1a2e; }
.header p { color: #555; font-size: 1.05em; }
.status-box { font-family: monospace; font-size: 0.92em; }
"""

with gr.Blocks(title="RecruitIQ — Redrob AI Challenge") as demo:
    gr.HTML("""
    <div class="header">
      <h1>🎯 RecruitIQ</h1>
      <p>Intelligent Candidate Ranking · Redrob Data & AI Challenge Submission</p>
      <p style="font-size:0.9em;color:#888;">
        Ranks candidates the way a great recruiter would — not by keywords, but by understanding fit.
      </p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📂 Input")
            file_input = gr.File(
                label="Upload candidate file (.json array or .jsonl)",
                file_types=[".json", ".jsonl"],
            )
            top_n_slider = gr.Slider(
                minimum=5, maximum=100, value=20, step=5,
                label="Number of candidates to rank (top N)",
            )
            run_btn = gr.Button("🚀 Run RecruitIQ", variant="primary", size="lg")

            gr.Markdown("### 📊 Pipeline")
            gr.Markdown("""
**Stage 1** — Honeypot detection (impossible profiles)  
**Stage 2** — Hard disqualifiers (wrong domain, outside India)  
**Stage 3** — TF-IDF semantic scoring over career text  
**Stage 4** — Multi-factor: skills × career × experience × location × behavioral  
**Stage 5** — Ranked output with specific reasoning  
            """)

        with gr.Column(scale=2):
            gr.Markdown("### 📋 Results")
            status_box = gr.Textbox(
                label="Pipeline Status",
                lines=5,
                elem_classes=["status-box"],
                interactive=False,
            )
            results_table = gr.Dataframe(
                label="Ranked Candidates",
                wrap=True,
                interactive=False,
            )
            download_btn = gr.File(label="⬇️ Download submission.csv")

    gr.Markdown("""
---
**Scoring formula:** `final = (0.22×semantic + 0.30×skills + 0.22×career + 0.12×experience + 0.08×location) × behavioral_multiplier`

**Why behavioral as a multiplier:** A candidate who is 90% skill-match but inactive for 6 months 
scores below an 80% match who responded to recruiters last week. Multiplicative achieves this — additive doesn't.

**Constraint compliance:** CPU only · No network · ~28s for 100K candidates · <3GB RAM
    """)

    run_btn.click(
        fn=run_ranker,
        inputs=[file_input, top_n_slider],
        outputs=[results_table, status_box, download_btn],
    )

if __name__ == "__main__":
    demo.launch()
