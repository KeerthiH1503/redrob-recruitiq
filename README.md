# RecruitIQ — Intelligent Candidate Ranking System
### Redrob Data & AI Challenge Submission

> **Ranks candidates the way a great recruiter would — not by matching keywords, but by understanding who actually fits.**

---

## Architecture

RecruitIQ is a five-stage CPU-native pipeline that completes ranking of 100,000 candidates in **~28 seconds** on a standard laptop CPU.

```
candidates.jsonl
       │
       ▼
┌──────────────────┐
│  Stage 1         │  Honeypot Detection
│  Chronological   │  ─ Impossible career timelines
│  anomaly checks  │  ─ Expert skill fraud (10+ expert skills, 0 months)
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│  Stage 2         │  Hard Disqualifiers
│  Domain filter   │  ─ Wrong-domain titles (marketing, HR, CV/robotics)
│  + Location      │  ─ Outside India, unwilling to relocate
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│  Stage 3         │  Semantic Scoring (TF-IDF)
│  TF-IDF bigram   │  ─ JD text → query vector
│  cosine sim      │  ─ Career text + skills → candidate vectors
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│  Stage 4         │  Multi-Factor Scoring
│  5-axis scorer   │  ─ Skill depth (proficiency × duration × endorsements)
│  + behavioral    │  ─ Career trajectory (product vs services company)
│  multiplier      │  ─ Experience band alignment (5-9yr JD requirement)
└──────┬───────────┘    ─ Location/relocation fit
       │                ─ Behavioral multiplier (activity, response rate, notice)
       ▼
┌──────────────────┐
│  Stage 5         │  Ranked CSV Output
│  Top 100 with    │  ─ 100 candidates, ranks 1-100
│  reasoning       │  ─ Specific, factual, rank-consistent reasoning
└──────────────────┘
```

---

## What makes this different from keyword matching

The JD explicitly warns: *"The right answer is not finding candidates whose skills section contains the most AI keywords."*

RecruitIQ addresses this in three specific ways:

**1. Career text analysis, not just skills list**  
We score over the full career description — a candidate who "built a retrieval system at a startup" without listing "RAG" as a skill still gets credit.

**2. Behavioral availability multiplier**  
A perfect-on-paper candidate inactive for 180 days scores below an 85% match who logged in yesterday. Platform signals modulate the base score as a multiplier, not an additive — consistent with how a real recruiter would use them.

**3. Honeypot + domain filtering before scoring**  
We detect impossible profiles (chronological fraud, expert-skill anomalies) before they ever enter the scoring pipeline. The JD specifically calls out services-company-only backgrounds, pure researchers, and wrong-domain titles — all caught in Stages 1-2.

---

## Scoring Formula

```
base_score = 0.22×semantic + 0.30×skill_depth + 0.22×career_trajectory
           + 0.12×experience_fit + 0.08×location_fit

behavioral_multiplier = f(activity_recency, response_rate, notice_period,
                          interview_completion_rate, open_to_work_flag,
                          github_activity)

final_score = base_score × behavioral_multiplier
```

**Skill depth scoring** per skill:
```
skill_score = jd_weight × proficiency_mult × duration_mult × endorsement_mult × [assessment_mult if available]
```
- `proficiency_mult`: beginner=0.25, intermediate=0.55, advanced=0.85, expert=1.0
- `duration_mult`: diminishing returns after 24 months (exp decay)
- `endorsement_mult`: log-scaled against 50-endorsement reference

---

## Quick Start

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run on full dataset
```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

### Run on sample (for testing)
```bash
python rank.py --candidates ./sample_candidates.json --out ./sample_out.csv --top-n 20
```

### Validate submission
```bash
python validate_submission.py submission.csv
```

### Expected runtime
| Dataset size | Runtime (CPU) | Memory |
|---|---|---|
| 50 candidates (sample) | < 1s | ~200MB |
| 100,000 candidates (full) | ~28 seconds | ~3GB |

---

## File Structure

```
redrob-recruitiq/
├── rank.py                      # Main pipeline (single-file, zero hidden steps)
├── requirements.txt             # Dependencies + versions
├── submission_metadata.yaml     # Metadata (mirrors portal fields)
├── README.md                    # This file
└── validate_submission.py       # Official format validator (from bundle)
```

---

## Key Design Decisions

| Decision | Why |
|---|---|
| TF-IDF over sentence-transformers for main scoring | CPU-only constraint; TF-IDF on 100K candidates at bigram level is fast and doesn't lose much vs embeddings for domain-specific technical text |
| Behavioral signal as a multiplier, not additive | A candidate who is 90% skill match but 0.3x available (inactive 6 months, 5% response rate) should rank below an 80% match who is active. Multiplicative achieves this; additive doesn't. |
| Hard disqualify before TF-IDF | 64% of candidates are hard-eliminable (wrong domain, not in India). Running TF-IDF over 35K instead of 100K is 3x faster and cleaner. |
| Honeypot detection as Stage 1 | Catching chronological impossibilities before any scoring prevents them from surfacing in the top 100 even with high TF-IDF scores. |
| Services-company penalty, not ban | JD says "not if their entire career is at consulting firms." We penalize if current + majority of career is services, but don't ban — consistent with JD. |

---

## Reproduce submission (exact command)

```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

No pre-computation step required. No network. No GPU.
