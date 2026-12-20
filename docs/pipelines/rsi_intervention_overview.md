# Tool-call intervention: pipeline overview

A one-page map of the whole pipeline: what each stage does, how many samples go through
it, and where it stands. Commands are in the runbook (`docs/pipelines/rsi_intervention.md`),
numbers and their reading in the results log (`docs/pipelines/rsi_intervention_results.md`),
and the method in the spec
(`docs/superpowers/specs/2026-11-17-tool-call-intervention-design.md`).

**Question.** Does fixing one orchestrator tool call in Qwen3-8B's failed runs give better
fine-tuning data than training on its correct runs alone?

**Models.** Qwen3-8B everywhere: orchestrator, sub-agents (`web_search`, `code_generator`)
and reflector, thinking off except in the reflector. A Qwen3-32B reflector was run once as a
control; the current plan stays in the 8B family.

Last updated: 2026-12-20.

## The flow

```
1800 training questions (900 math, 900 search)
  │  1. Collection: Qwen3-8B, up to 3 tries per question
  ├──────────────► correct runs ──► 2. Arm C (SFT data)
  │
  └─ questions wrong in all 3 tries (592)
       │  3. Rescue: reflector fixes one tool call, run continues;
       │     paired no-fix control continues from the same point
       ▼
     4. Gate: fix beats control by >= 10 points in a domain?
       │  yes
       ▼
     5. Blind check (fix without the gold answer)
     6. Arm I = arm C + rescued runs
       │
       ▼
     7. Train a LoRA adapter per arm
     8. Evaluate both on 5 benchmarks; arm I mean > arm C mean = success
```

## Stages at a glance

| # | Stage | Input | Output (rough size) | Status |
| --- | --- | --- | --- | --- |
| 1 | Collection (job 004) | 1800 questions | 3336 runs; 1208 questions solved at least once | done |
| 2 | Arm C | correct runs | 1002 runs, 2378 train + 261 val rows | done |
| 3 | Rescue (jobs 005, 006) | 592 questions (210 math, 382 search) | about 1200 fix rows + 1200 control draws per reflector | done (8B, 32B) |
| 4 | Gate | rescue rows | pass or fail per domain | 8B fail, 32B pass (search) |
| 5 | Blind check | rescued questions | blind rescue rate vs control | not run |
| 6 | Arm I | arm C + rescued runs | arm C rows + an estimated 300 to 450 new rows | not built |
| 7 | Training | each arm | one LoRA adapter per arm | not started |
| 8 | Evaluation | 2 adapters | 823 questions per arm (5 benchmarks) | not started |

## 1. Collection (job 004)

- **Input:** `data/training/train/combined_train.parquet`, 1800 questions: 900 math
  (deepmath) and 900 search (765 HotpotQA, 135 NQ).
- **What happens:** Qwen3-8B answers each question with the AgentFlow loop (planning turn,
  then up to 7 turns of tool calls). Tries 2 and 3 rerun only the questions still unsolved,
  each with a new seed. Every run is saved with enough state to restart it at any step,
  including each sub-agent call's input and output.
- **Size:** 3336 runs (1800 + 853 + 683). Math: 538 correct on the first try, 690 solved in
  at least one try. Search: 409 and 518.
- **Cost:** one H100, about 5 h 20 min.

## 2. Arm C

- **What happens:** the correct runs become folded SFT rows (one row per orchestrator
  turn), balanced 50/50 between math and search. Runs where the orchestrator wrote a fake
  tool result instead of calling the tool are dropped (`--drop-fabricated-actions`).
- **Size:** 1190 questions solved, 501 runs per domain after balancing, 902 train and
  100 validation runs, which give 2378 train and 261 validation rows.

## 3. Rescue (jobs 005 and 006)

- **Input:** the 592 questions wrong in all three tries (210 math, 382 search).
- **What happens, per question:**
  1. The reflector reads the failed run and returns one fixed tool call: it rewrites a call,
     adds a follow-up call, or inserts a call where none was made. A guard rejects fixes
     that contain the gold answer.
  2. The run restarts at that step with the fix and continues to an answer.
  3. A no-fix control restarts from the same step with the same seed and nothing injected.
  4. Up to two attempts per question; the second sees the first fix and its wrong answer.
     Two control draws per question either way.
- **Size:** about 1200 rows per reflector (592 questions x 2 attempts), of which about
  1000 are executed fixes; the rest are parse errors, leakage rejections or questions
  already rescued.
- **Cost:** one H100 for about 4 h (8B reflector); three H100s for about 9.5 h (32B).

## 4. Gate

- **Rule:** in at least one domain, the share of 0-of-3 questions the fix solves minus the
  share the control solves is at least 10 points.
- **Results:**

| Reflector | Math: fix vs control | Search: fix vs control | Gate |
| --- | --- | --- | --- |
| Qwen3-8B | 50 vs 46 (+1.9 points) | 76 vs 41 (+9.2) | fail |
| Qwen3-32B | 59 vs 50 (+4.3) | 94 vs 37 (+14.9) | pass |

## 5. Blind check

Reruns the reflector on the rescued questions without the gold answer, to measure how much
of the gain depends on hindsight. Compared with the control rate, not with zero. Not run.

## 6. Arm I

- **What happens:** arm C's rows plus new rows from each rescued run, starting at the fixed
  call. The same fabricated-action filter applies, and the build refuses an unfiltered
  arm C. The validation file is arm C's, unchanged.
- **Size:** not built. From the 32B rescue (153 rescued questions) at two to three rows per
  run, roughly 300 to 450 new rows on top of 2378.

## 7. Training

One LoRA adapter per arm on Qwen3-8B (`jobs/fine_tuning/007_train_sft_folded.job`): rank 64,
alpha 64, learning rate 2e-5, 2 epochs, sequences up to 16384 tokens. Everything except the
training file is the same for both arms.

## 8. Evaluation and comparison

- **Benchmarks:** GAIA (165), HLE (200), GPQA diamond (198), AIME (60), MuSiQue (200):
  823 questions per arm. Orchestrator with the arm's adapter, Qwen3-8B sub-agents, thinking
  off. One SLURM job per benchmark and arm, two GPUs each.
- **Comparison:** `scripts/compare_arms.py` reports accuracy per benchmark for base, arm C and
  arm I, a paired McNemar test of arm I against arm C, and behaviour shares (code calls on
  AIME, repeated searches on GAIA and MuSiQue).
- **Success:** arm I's mean accuracy over the five benchmarks is above arm C's. The behaviour
  shares should move the targeted way for the gain to be trusted.

## Revision under way: math triage and recovery flags

Math gained little in the rescue with either reflector (8B +1.9, 32B +4.3 points). The
revision stays in the 8B family. It has four parts: triage, flags, smoke test, pilot.

### 1. Triage (done, CPU only)

How: the `rsi-failure-triage` skill (`.claude/skills/rsi-failure-triage/SKILL.md`) on the
job 004 math records.
- `scripts/failure_modes/rsi/triage_code_calls.py` puts every math `code_generator` call in a
  bucket (empty, "(No output)", error note, ok), extracts its code with the tool's own regex
  and joins the calls with the rescue outcomes.
- `scripts/failure_modes/rsi/replay_code_calls.py` re-runs the extracted code on CPU (60 s
  timeout, memory cap) to see why each empty call failed and which fix would help.
- About 10 runs per bucket were read by the `trajectory-reader` agent (Haiku), with a manual
  spot check of its labels.

Findings (details in `rsi_intervention_results.md`, section "Math triage"):
- **Code calls that return nothing:** 112 of 431 math code calls. The replay matched every
  one: 91 crashes, 14 timeouts, 7 silent. The tool puts the reason in `ToolResult.error`, which
  the orchestrator never reads, so it gets `""` and usually repeats the same task (34 of 59).
  Runs with an empty result score 30.8%, against 42.1% for runs with none. The fixes hit the
  same wall: 88 of 301 code calls after a fix returned nothing. Passing the error back would
  inform 105 of the 112; adding a print to silent code would help none.
- **Runs with no answer:** 98 math runs end without a `\boxed{}` answer: 32 announce a
  computation and stop, 13 make a tool call whose JSON is broken by LaTeX backslashes, 53
  end in prose. 50 of the 210 math candidates have at least one such run.

### 2. Two opt-in flags (done, tested)

Both are off by default and drop out of `config_fingerprint` while off, so every earlier run
and config hash is unchanged.

- `tools.code_error_feedback` (`src/agent_engine/tools/code_generator.py`). On a crash the
  orchestrator now sees `[Code execution failed]` and the last 8 traceback lines, with the
  temp file shown as `solution.py`. On a timeout it sees what was printed before the timeout
  (the code runs unbuffered) plus `[Code execution timed out after N seconds]`. Empty code and
  syntax errors get a one-line message.
- `answer_recovery` (`src/agent_engine/core/orchestrator.py`, `utils/parsing.py`). When a turn
  has neither a parseable tool call nor an answer: first a lenient parse that escapes stray
  backslashes in the tool-call JSON; failing that, one nudge prompt ("Your last reply made no
  tool call and gave no final answer...") for the next turn only. At most one nudge per run;
  the nudge is not saved in the trajectory. Records carry `answer_nudges`,
  `recovered_tool_calls` and `nudged_reply`, so arm C can report how many runs were nudged.
- Wired into the experiment runner, the collector (`scripts/collect_sft_data.py`) and the
  rescue (`scripts/run_call_intervention.py`, both fix and control runs).
- Tests: `tests/unit/test_code_feedback_and_answer_recovery.py` (29, including pinned
  fingerprints), `tests/rsi/test_collect_records.py`, `tests/unit/test_rsi_subset_jobs.py`.

### 3. Smoke test (done)

How: job 007 with `SUBSET=20` (first 20 math questions, 3 passes, about 7 min).
- First run (SLURM 30759184): answer recovery worked (1 nudge, 1 recovered call, both runs
  correct), but a crashed code call still returned `""`. Cause: the collector builds its own
  `CodeGeneratorTool` instead of using the tool factory, so it ignored the flag. Fixed, with
  a test. The rescue uses the factory and was not affected.
- Rerun (SLURM 30759700): 6 code calls, none empty; the crash returned its traceback and the
  next call worked. The traceback still showed the absolute repo path (the collector's temp
  dir is relative, Python prints it absolute); fixed, with a test.
- Pairing: prompts match job 004 exactly, but 17 of 20 planning turns drift after a shared
  prefix. vLLM numerics depend on batch composition, so a seed fixes the random stream, not
  the logits. The pilot is therefore compared with job 004 per question, not per run.

### 4. Math pilot and next steps

| Step | What | Size | Status |
| --- | --- | --- | --- |
| a | Smoke test of job 007 | first 20 math questions | done (SLURM 30759184, rerun 30759700) |
| b | Math pilot (job 007, `collect_qwen3_8b_recovery.yaml`, `--data-sources deepmath`) | 900 questions, about 1500 runs, about 3 h on one H100 | running (SLURM 30759879) |
| c | Compare with job 004 math per question: McNemar on first-try correctness and on solved in 3 tries; triage script on the new records | baselines: 59.8% first try, 690 solved, 112 empty code results, 98 runs with no answer | after b |
| d | If math improves: stages 1 to 4 again with the flags | 1800 questions, then the new 0-of-3 set | open |
| e | Then stages 5 to 8 | as above | open |

A gain of a few points is close to the noise of two independent samples of 900 questions, so
step c reports the per-question discordant counts, not only the totals.

The flags must stay on in every later stage (collection, rescue and evaluation of both
arms), so that arm C and arm I differ only by the rescued rows.
