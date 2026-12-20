# RSI phase 1: overview

**Status (2026-11-10):** two 10-round searches done, one confirmed on unused questions; a third edit mode (whole-team edits) implemented, not yet run.
**Code:** `feat/mass-rsi` ([PR #37](https://github.com/azywot/msc-thesis/pull/37)); team edits on `feat/rsi-team-mode`.
**More detail:** `docs/pipelines/rsi.md` (how to run it),
`docs/superpowers/specs/2026-11-04-recursive-self-improvement-design.md` (design).

## 1. Goal

Recursive self-improvement (RSI) adapts MASS (Lee et al., arXiv:2610.12176) to
CoSMAS. One cycle has two steps:

1. **Search:** the model, acting as a *reflector*, rewrites the prompts of its
   own agent team.
2. **Internalise:** the model generates trajectories under the improved prompts
   and is fine-tuned on them, with the prompts swapped back to the originals.

Question: can a small multi-agent system improve itself from its own outputs and
a verifier, and how does that compare with the other fine-tuning directions?

**Phase 1 is the search step only, on the base model.** Qwen3-8B plays every
role: orchestrator, both sub-agents (`web_search`, `code_generator`) and
reflector. No weights change. Phase 2 (fine-tuning) starts only after Phase 1
has been inspected.

## 2. How the search works

The search keeps one current best prompt set, the *champion*, starting from
today's prompts (the *seed*). Each round:

1. The champion answers 16 questions; the reflector reads these trajectories,
   including sub-agent inputs and outputs and the gold answers.
2. The reflector proposes 3 candidate edits. Each edits **one unit**: the
   orchestrator prompt, the `web_search` template or the `code_generator`
   template.
3. Candidates that change protected parts (tool signatures, call format, answer
   format) or leak training data are rejected.
4. The rest are scored on 16 screening questions. The best one, if it is at
   least as good as the champion, is scored on 50 held-out questions and replaces
   the champion only if it is **strictly better**.

There are two domains, each with its own prompt set: **search** (HotpotQA + NQ)
and **math** (DeepMath). Only the training set is used, 900 questions per
domain, split into 300 shown, 200 screening, 50 held-out and 350 unused (kept
for confirmation). A run is 10 rounds on one H100, about 5 minutes per round.

## 3. Differences from MASS

| MASS | Here | Why |
|---|---|---|
| The model judges its own outputs | A verifier with gold answers | Our tasks have ground truth |
| One workflow per task | One prompt set per domain | 1,800 short questions, not 8 long tasks |
| 27B optimiser, rewrites everything | 8B reflector, one unit per candidate | A smaller model gets a smaller job |
| Optimiser sees final outputs only | Reflector also sees sub-agent I/O and gold answers | Needed to improve sub-agent prompts; leakage is blocked by checks |

## 4. Safeguards

- **Leakage:** a candidate is rejected if it copies an 8-word sequence from any
  training question, or a gold answer it was shown.
- **Overfitting:** separate pools for showing, screening and promotion.
- **Winner's curse:** the champion is selected and scored on the same 50
  held-out questions, so its gain is optimistic. A confirmation run re-scores
  seed and champion on the 200 unused questions; only that number is reported.
- **Weak reflector:** a control with Qwen3-32B as reflector (same 8B team, same
  budget) separates "the method fails" from "the 8B reflector fails".

## 5. What was built

- **Editable prompts:** the orchestrator prompt is split into named parts, and
  the sub-agent templates can be swapped at runtime. With no edits the prompts
  are byte-identical to today's, so existing experiments are unaffected.
- **The search loop** (`src/rsi/`, entry point `scripts/run_prompt_search.py`):
  resumable round by round, saves every reflector input, proposal and score,
  and writes a markdown report per run.
- **Edit modes:** a candidate edits one unit (the reflector's choice, or fixed
  per candidate slot, with the orchestrator prompt rewritable as a whole), or
  the whole team at once.
- **Jobs:** configs and SLURM jobs for the 8B search, the 32B control, the
  confirmation run and a section ablation of the champion.
- **Optional:** any benchmark can be run under a searched prompt set
  (`prompt_bundle_path`).

All 1,231 tests pass. The two unit-edit modes have run 10 rounds on GPU in both domains.

## 6. Results so far

All runs use Qwen3-8B in every role, reflector included. Held-out: 50
questions. Confirmation: 200 unused questions.

| Setup | Domain | Seed held-out | Champion held-out | Confirmation, seed vs champion |
|---|---|---|---|---|
| Reflector picks one unit | search | 38% | 42% | not run |
| | math | 54% | 54% (no promotion) | |
| One unit per candidate slot, orchestrator rewritable as a whole | search | 38% | 46% | 42.0% vs 46.5% (p = 0.19) |
| | math | 54% | 60% | 62.0% vs 63.5% (p = 0.78) |

- When the reflector picked the unit, all 60 proposals edited a sub-agent
  template and none the orchestrator.
- With a fixed unit per slot, both promotions were orchestrator rewrites: in
  search, rules to search precisely and verify with a second source; in math,
  rules to compute with code. The champions use tools more (search 1.1 to 1.6
  calls per question, math 0.3 to 0.9).
- Neither confirmed gain is significant. The seed's 50-question held-out score
  was 4 to 8 points off its confirmation score, so 50 questions are too few to
  decide promotions.

## 7. Next steps

1. **Team edits** (implemented): each candidate rewrites the orchestrator and
   both sub-agents together, in plain text, as MASS does. A coordinated change,
   such as a sub-agent reporting how sure it is and the orchestrator searching
   again when it is not, becomes one edit. The held-out pool is raised to 150.
   After the run, an ablation reverts each changed section to see which carried
   the gain.
2. If a confirmed champion beats the seed: start Phase 2 (self-RSI plus a
   no-search control that fine-tunes on the model's own correct trajectories).
3. If not: run the 32B-reflector search. If that also fails, revisit the search
   design before any fine-tuning.

## 8. Open questions

- **How much should one candidate change?** Tested by the team-edit run. So far
  the orchestrator was edited only when forced, and only orchestrator edits were
  promoted.
- **Is a 150-question held-out pool enough,** or should promotion also require a
  paired significance test?
