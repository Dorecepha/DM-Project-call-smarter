# Meetings

Copy the template for each meeting, newest at the top.

<!--
## YYYY-MM-DD — <title>

**Attendees:** Tin, Nhi, Nhu

**Decisions**
- …  (if it is a Step 1 data decision, also record it in decisions.md)

**Action items**
| Item | Owner | Due |
|---|---|---|
| … | … | YYYY-MM-DD |
-->

## 2026-10-18 — Kick-off (M1 briefing)

**Attendees:** Tin, Nhi, Nhu

**Agenda**
- Walk through README (ownership, workflow, milestones) and the leakage rule
- Tin presents the M1 analysis (`docs/m1-briefing.md`, slides `slides/m1-kickoff/`, figures `report/figures/m1_*`)
- Go through the PROPOSED rows in `decisions.md` (#2–#12): agree, change or reject each; mark agreed rows DECIDED
- Agree the cleaned schema in `data-contract.md` (Nhu's evaluation code depends on it)
- Agree the cost numbers for the business evaluation / cost-sensitive model

**Decisions**
- `decisions.md` #2–#12 **agreed as proposed** → all Step 1 rows (#1–#12) are DECIDED. Nhi implements them in M2.
- Cleaned schema in `data-contract.md` **agreed and frozen** (41,176 rows × 20 attributes; `pdays` 999 → `?`).
- M1 is closed by Tin so that Nhi and Nhu start M2 on Oct 19:
  - Nhu's M1 items (five-classifier screening + Java CV spike) are **reassigned to Tin** → `docs/screening.md`, `spikes/CvSpike.java`.
  - Nhi's guided worksheet `eda/01_eda.ipynb` becomes **optional self-study**; the worked analysis is `eda/02_m1_analysis.ipynb`.
- **Deferred:** cost numbers (cost of a call, value of a subscription) → cost meeting in M3, led by Tin. Until then the
  Step 3 cost config uses placeholder numbers.

**Action items** (details, steps and "done when" checks: `docs/plan.md`)
| Item | Owner | Due |
|---|---|---|
| Close M1: commit the analysis, screening and spike; merge the M1 PR | Tin | 2026-10-18 |
| N0 — read the briefing + run `02_m1_analysis.ipynb`; read-through comment on the M1 PR | Nhi | 2026-10-19 |
| U0 — run the CV spike, read `docs/screening.md` | Nhu | 2026-10-19 |
| M2 tasks N1–N3 (Preprocessor rules) | Nhi | 2026-10-25 |
| M2 tasks U1–U3 (Evaluator, J48 options, before/after screening) | Nhu | 2026-10-25 |
| Step 3 model + cost-sensitive + cost config (placeholder numbers) | Tin | 2026-10-23 |
