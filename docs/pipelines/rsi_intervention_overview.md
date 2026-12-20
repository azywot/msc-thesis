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

## Examples

All examples are real runs with the Qwen3-8B orchestrator: the rescue examples come from the
8B reflector rescue (`experiments/results/rsi/phase2/rescue_8b/rescue.jsonl`), the last three
from the math smoke test. Tool calls are written as `tool("argument")` for readability; in the
runs they are JSON inside `<tool_call>` tags. The text after `->` is what the tool returned.

### What a fix can be

In the 8B rescue, the attempts (rows) where the fix solved the question and the control did
not were:

| Fix type | Search | Math |
| --- | --- | --- |
| rewrite (replace an existing call) | 46 | 5 |
| insert (add a call where the run answered from memory) | 8 | 29 |
| follow_up (add a call after the last one) | 1 | 0 |

The opposite also happens (control right, fix wrong): 29 search rewrites, 25 math inserts
and 8 math rewrites. The gate counts the net difference per question, not per row.

### Rewrite, search: a better query (question 51)

**Question:** a song from the 1966 Broadway musical by Cy Coleman, Dorothy Fields and Neil
Simon, in which Charity reflects on her marvellous luck. **Gold:** "If My Friends Could See Me
Now".

The failed run searched with every name in the question:

```
web_search("1966 Broadway musical Cy Coleman Dorothy Fields Neil Simon Bob Fosse
            Gwen Verdon John McMartin Charity song")
```

The search sub-agent found *Sweet Charity* and mentioned only its best-known song, so the run
answered "Big Spender". The reflector kept the sub-goal and rewrote the query (step 0):

```
web_search("Sweet Charity Charity song reflecting marvellous luck")
```

The result named "If My Friends Could See Me Now" and the run answered it. The no-fix control
from the same step answered "I'm a Brass Band".

### Follow-up, search: the missing half (question 797)

**Question:** who is older, Vincent Walker or David Usher? **Gold:** David Usher.

The failed run made one search for both birth dates, found only Vincent Walker's (1977), and
answered "Uncertain". The reflector added a second call after it (step 1):

```
web_search("birth date of David Usher")
```

The result gave 24 April 1966 and the run answered David Usher. The control again answered
that it could not tell.

### Insert, math: compute instead of guessing (question 159)

**Question:** $\lim_{x\to 3} \frac{xe^x-3e^x-xe^3+3e^3}{\ln^2(x^2+x-11)}$. **Gold:** $e^3/49$.

The failed run did the algebra by hand in its first reply, made no tool call and answered
$-2e^3$. The reflector inserted a code call before that answer (step 0):

```
code_generator(task="Factor the expression xe^x - 3e^x - xe^3 + 3e^3")
  -> -(x - 3)*(-exp(x) + exp(3))
```

With the factored numerator the orchestrator made a second code call itself (L'Hopital's
rule), got `exp(3)/49` and answered $e^3/49$. The control answered 2.5625.

### Rewrite, math: a precise task for the code tool (question 710)

**Question:** how many elements of order 10 are in $S_{10}$? **Gold:** 514080.

The failed run reasoned about two cycle types, then sent a vague task to the code tool:

```
code_generator(task="Calculate the total number of elements of order 10 in S_10 as described.")
  -> 1440
```

The code sub-agent does not see the orchestrator's reasoning, so "as described" meant
nothing to it. The reflector rewrote the call with the cycle types and the formula spelled out:

```
code_generator(task="Calculate 9! + (10 choose 5)*(5 choose 2)*(4!)*(1)
                     + (10! / (5*2*2*1*2!)) to get the total number of elements of order 10 in S_10.")
  -> 514080
```

The run answered 514080. The control answered 423360.

### The recovery flags in the math smoke test (job 007, `SUBSET=20`)

These come from the revision, not from the rescue: they change what the orchestrator sees in
every run, before any reflector is involved.

**Error feedback (question 28, pass 1).** The first code call crashed while converting a
symbolic expression to a float. Before, the orchestrator received `""`. Now it receives:

```
[Code execution failed]
Traceback (most recent call last):
  File "solution.py", line 33, in <module>
    norm_bp = math.hypot(px - bx, py - by)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File ".../site-packages/sympy/core/expr.py", line 375, in __float__
    raise TypeError("Cannot convert expression to float")
TypeError: Cannot convert expression to float
```

Its next code call asked for a symbolic solution and ran without error (it returned an
expression, not the angle); the run then answered 150 (gold 150 degrees, correct).

**Nudge (question 15, pass 1).** The orchestrator's reply was just "No." with no tool call and
no `\boxed{}`, so no answer could be extracted. Before, the run ended with an empty
prediction. With `answer_recovery` it gets one extra prompt ("Your last reply made no tool
call and gave no final answer. If you meant to use a tool, make that tool call now. Otherwise
give your final answer as \boxed{...}.") and replies `\boxed{No}`, which is correct.

**Lenient tool-call parse (question 3, pass 2).** The code call's task contained LaTeX such as
`\sum` inside the JSON string. `\s` is not a valid JSON escape, so the strict
parser rejected the whole call and the turn counted as having no tool call. The lenient parse
escapes such backslashes, the call ran, and the run answered 1/2 (correct).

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
| b | Math pilot (job 007, `collect_qwen3_8b_recovery.yaml`, `--data-sources deepmath`) | 900 questions, 1473 runs, 1 h 16 min on one H100 | done (SLURM 30759879) |
| c | Compare with job 004 math per question: McNemar on first-try correctness and on solved in 3 tries; triage script on the new records | first try 59.8% to 62.2% (net +2.4, p = 0.11); solved 690 to 701 (p = 0.32); empty code results 105 to 0; runs with no answer 98 to 11 | done |
| d | Math rescue with the flags (job 008, `rescue_qwen3_8b_recovery.yaml`): the 8B reflector on the pilot's 0-of-3 math questions; compare the math gate with job 005's +1.9 | 199 questions, 398 rows, 1 h 34 min on one H100 | done (SLURM 30761279): gate FAIL, math +2.5 (-3.7 to +8.8), job 005 +1.9 |
| e | Decision (2026-12-20): build the training data entirely with the fixes on, 8B reflector only. The +10 gate is no longer the criterion; the question is whether the rescued rows are sensible training data, reported with their uplift over the control | | decided |

### 5. Training data with the fixes on

The math half already exists (jobs 007 and 008). Arm C, arm I and the evaluation all use the
fixes, so the arms still differ only by the rescued rows. Both keep the two system prompts
(math and general): they are the templates the benchmarks use at evaluation (general for GAIA,
HLE and MuSiQue, math for AIME; GPQA has its own).

| Step | What | Size | Status |
| --- | --- | --- | --- |
| 1 | Search collection with the fixes (job 009, `--data-sources hotpotqa nq`, same ids as job 004) | 900 questions, about 3 h on one H100 | running (SLURM 30763866) |
| 2 | Uplift from the fixes on search: job 004 search vs job 009, per question | | after 1 |
| 3 | Arm C from job 007 (math) + job 009 (search), `build_sft_parquet.py` as in stage 2 | about 2400 rows | after 1 |
| 4 | Search rescue with the fixes (job 010, `rescue_qwen3_8b_recovery.yaml`) | about 380 questions, about 2.5 h on one H100 | after 1 |
| 5 | Arm I from the new arm C + rescue rows of job 008 and job 010 (`build_arm_i_parquet.py --rescue <math> <search>`) | | after 3 and 4 |
| 6 | Train both arms (`007_train_sft_folded.job`, experiment names `qwen3-8b-rsi-arm-c-recovery` and `qwen3-8b-rsi-arm-i-recovery`) | | after 5 |
| 7 | Evaluate both with the fixes on (suites `rsi_arm_c_recovery_inference`, `rsi_arm_i_recovery_inference`; results under `experiments/results/rsi_inference_recovery/`), then `compare_arms.py` | 823 questions per arm | after 6 |
| 8 | Results section and one-page summary: training data, uplift from the fixes, reflector recovery (rescued minus control), uplift from training | | after 7 |

A gain of a few points is close to the noise of two independent samples of 900 questions, so
step c reports the per-question discordant counts, not only the totals.

The flags must stay on in every later stage (collection, rescue and evaluation of both
arms), so that arm C and arm I differ only by the rescued rows.
