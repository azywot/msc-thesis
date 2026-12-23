# Tool-call intervention: results log

A running record of what each step of the tool-call intervention produced, newest
status first, then one section per step in run order. The method is in the spec,
`docs/superpowers/specs/2026-11-17-tool-call-intervention-design.md` (Section 12 has the
decisions made while building it). Commands, output paths and logs are in the runbook,
`docs/pipelines/rsi_intervention.md`. This file records numbers and what they mean; it
does not repeat the method.

## Status

Last updated: 2026-12-23.

| Step | State | Where |
| --- | --- | --- |
| 1. Collection (job 004) | done 2026-11-27 | `data/training/rsi_phase2/collect_8b/` |
| 2. Arm C build | done 2026-11-29 | `data/training/rsi_phase2/arm_c/` |
| 3. Rescue, 8B reflector (job 005) | done 2026-11-30 (job 29836914) | `experiments/results/rsi/phase2/rescue_8b/` |
| 4. Go/no-go gate, 8B | **fail** (search +9.2, math +1.9 points; needs +10) | `gate.md` in the rescue folder |
| 3b. Rescue, 32B reflector (job 006) | done 2026-12-01 (job 29896501) | `experiments/results/rsi/phase2/rescue_32b/` |
| 4b. Go/no-go gate, 32B | **pass** in search (+14.9 points); math +4.3 | `gate.md` in the rescue folder; figures in `report_32b/` |
| Blind check, 32B (runbook step 5) | not run | |
| 5. Arm I build, training, evaluation | not started; build from `rescue_32b` | |
| Math triage, 8B (code calls, missing answers) | done 2026-12-20; no GPU used | `experiments/results/rsi/triage/2026-12-20_math/` |
| Math pilot with both fixes (job 007) | done (SLURM 30759879): mechanisms fixed, accuracy +2.4 pass 1 (p=0.11) | `data/training/rsi_phase2/collect_8b_math_recovery/` |
| Math rescue with both fixes (job 008) | done (SLURM 30761279): gate FAIL, math +2.5 (job 005: +1.9) | `experiments/results/rsi/phase2/rescue_8b_math_recovery/` |
| Search collection with both fixes (job 009) | done (SLURM 30763866, timed out at 12 h; finished by resume 30820046 on A100): accuracy unchanged, 515 vs 518 within 3 tries (p=0.83) | `data/training/rsi_phase2/collect_8b_search_recovery/` |
| Search rescue with both fixes (job 010) | done (SLURM 30820047, A100, 2 h 22 min): search +13.5 (+9.2 to +17.9) | `experiments/results/rsi/phase2/rescue_8b_search_recovery/`, figures in `report_8b_search_recovery/` |
| Fixes-on arm C and arm I | done 2026-12-23: arm C 2385 train rows, arm I 2641 (+112 rescued questions); format check passes | `data/training/rsi_phase2/arm_{c,i}_recovery/` |
| Fixes-on release bundle | done 2026-12-23 | `data/training/rsi_phase2/release_fixes_on/` (README with all numbers) |
| Training and evaluation, fixes-on arms | not started; needs a go-ahead | |

## 1. Collection

Job 29734634, 2026-11-27 14:41 to 20:00 (5 h 20 min), exit 0. Qwen3-8B in every role,
seed prompts, team thinking off, three passes over the 1800 training questions (900 math,
900 search). Passes 2 and 3 rerun only the questions still unsolved, so the file holds
3336 records (1800 + 853 + 683). No error records. 310 records (98 math, 212 search) have an
empty prediction because the final turn holds no extractable answer; the math cases are
analysed in the math triage section below.

| | Math (900) | Search (900) |
| --- | --- | --- |
| Correct on pass 1 | 538 (59.8%) | 409 (45.4%) |
| Solved in at least one of 3 passes | 690 (76.7%) | 518 (57.6%) |
| Wrong in all 3 passes (rescue candidates) | 210 | 382 |
| Pass 1 with no tool call | 748 (83.1%) | 88 (9.8%) |
| Pass 1 with exactly one `web_search` | n/a | 665 (73.9%) |
| Pass 1 answered in the planning turn | 1 | 0 |

By source: deepmath 690 of 900 solved, hotpotqa 445 of 765, nq 73 of 135.

**Reading.** The failures look like the Phase 1 ones that motivated the design: math
mostly answers without calling `code_generator`, search mostly makes one search and
answers. Almost no run answers in the planning turn, so almost no candidate is skipped
for that reason.

## 2. Arm C

Built on 2026-11-29 with `build_sft_parquet.py --format folded --max-length 16384
--drop-fabricated-actions` (runbook step 2).

**Finding: fabricated action steps.** The first build failed the folded format check on
one row. Looking into it showed a wider problem: in 18 correct runs (17 hotpotqa,
1 deepmath), an orchestrator turn made no tool call and instead wrote its own
`Action Step N: ... - Result: ...` block, copying the format of its memory prompt with an
invented result, and then answered. Example: it "searched" for a singer and wrote a
made-up biography, then gave the right answer by luck. The grader only checks the answer,
so these runs count as correct, and the format check caught only the one that left a stray
`</think>`. Training on them would teach the model to invent tool results. The new
`--drop-fabricated-actions` flag removes them (spec Section 12.6); the arm I build applies
the same rule to rescued runs and refuses an arm C built without it.

| | Before the filter | After |
| --- | --- | --- |
| Questions solved at least once | 1208 | 1190 |
| Runs per domain after the 50/50 balance | 518 | 501 |
| Train / validation runs | 932 / 104 | 902 / 100 |
| Train / validation rows | 2478 / 271 | 2378 / 261 |
| Rows with a fabricated step | 17 | 0 |

Both splits pass the format check (longest row 3441 tokens, well under 16384).

**Tool use in arm C.** 81 of the 501 math runs call `code_generator`; 451 of the 501
search runs call `web_search`. Arm C therefore mostly teaches math without tools, which is
the behaviour arm I is meant to shift.

## 3. Rescue (8B reflector)

Job 29836914, 2026-11-29 21:36 to 2026-11-30 01:32 (3 h 56 min), exit 0, no errors in the
log. 592 candidates (210 math, 382 search); none skipped for errors or planning-turn
answers. Every candidate got attempt 1; the 516 not rescued by it got attempt 2. The
no-fix control also ran on every candidate in both attempts, so fix and control each had
two chances per question. The blind check (runbook step 5) was not run.

| | Math (210) | Search (382) |
| --- | --- | --- |
| Rescued by the fix, either attempt | 50 (23.8%) | 76 (19.9%) |
| of which in attempt 1 / attempt 2 | 25 / 25 | 51 / 25 |
| Solved by the no-fix control, either attempt | 46 (21.9%) | 41 (10.7%) |
| Solved by both | 22 | 25 |
| **Net, fix minus control** | **+1.9 points** | **+9.2 points** |
| Net, 95% Newcombe paired interval | -4.9 to +8.7 | +5.0 to +13.4 |
| Attempt 1 only: fix / control | 25 / 28 | 51 / 38 |
| Fixes rejected for leakage | 9 | 59 |
| Fixes rejected for parse errors | 9 | 22 |
| Kinds of the rescuing fixes | 40 insert, 10 rewrite | 67 rewrite, 8 insert, 1 follow-up |

**Reading.**

- *Math: no effect.* Most rescues insert a call into a run that made none (40 of 50), but
  only 29 of the 50 use `code_generator`; the other 21 call `web_search`. A plain retry
  from the same step solves almost as many questions, and nearly half of the rescued
  questions are also solved by the control. Adding a tool call written by the 8B reflector
  does not help the 8B orchestrator more than resampling does.
- *Search: a real but small effect.* The fix beats the control by 9.2 points, just under
  the 10-point bar. Almost all rescues rewrite the single search query. Retrying search
  without a fix gains little from a second try (control 38 to 41), probably because the
  orchestrator reissues a similar query and gets similar results, while a second
  reflector attempt adds 25 rescues. So the rewritten queries do something resampling
  does not.
- *Leakage is a search problem.* 59 search fixes (about one in six attempts) were
  rejected for putting a gold answer in the query: the reflector sees the answer and
  searches for it. These count as failures, which lowers the search rescue rate. Some
  accepted fixes may still lean on the answer in ways the string check misses; only the
  blind check can measure that.
- Only one fix in the whole run added a follow-up second search, although "searched once
  and answered" is the main search failure.

## 4. Go/no-go gate

**8B reflector: fail.** The gate needs a net of at least 10 points in at least one domain,
measured over the 0-of-3 questions. Search reached +9.2 and math +1.9, so no domain passed
(`gate.md` in the rescue folder). The search interval excludes zero but includes 10, so
the miss is close; intervals and figures are in
`experiments/results/rsi/phase2/report_8b/report.md`. Following the runbook, arm I is not built from this run;
the next step is the same rescue with the 32B reflector (job 006).

**32B reflector: pass.** Search reached +14.9 points (95% interval +10.7 to +19.3), so the
gate passes in search; math reached +4.3 and does not pass (section 3b). Arm I is built
from `rescue_32b`.

## 3b. Rescue (32B reflector)

Job 29896501, 2026-11-30 20:46 to 2026-12-01 06:15 (9 h 29 min), exit 0. Same 592
candidates, settings and seeds as the 8B run; only the reflector changed (Qwen3-32B over a
separate server). The orchestrator and sub-agents are still Qwen3-8B. Every candidate got
attempt 1; the 490 not rescued by it got attempt 2. The no-fix control ran on every
candidate in both attempts. The blind check was not run.

| | Math (210) | Search (382) |
| --- | --- | --- |
| Rescued by the fix, either attempt | 59 (28.1%) | 94 (24.6%) |
| of which in attempt 1 / attempt 2 | 40 / 19 | 62 / 32 |
| Solved by the no-fix control, either attempt | 50 (23.8%) | 37 (9.7%) |
| Solved by both | 28 | 27 |
| **Net, fix minus control** | **+4.3 points** | **+14.9 points** |
| Net, 95% Newcombe paired interval | -2.6 to +11.1 | +10.7 to +19.3 |
| Attempt 1 only: fix / control | 40 / 28 | 62 / 32 |
| Fixes rejected for leakage | 8 | 56 |
| Fixes rejected for parse errors | 6 | 15 |
| Kinds of the rescuing fixes | 48 insert, 10 rewrite, 1 follow-up | 81 rewrite, 7 insert, 6 follow-up |

The control numbers differ slightly from the 8B run (math 46 to 50, search 41 to 37)
although the seeds are the same: the control resumes at the step the fix names, and the
32B reflector names different steps.

**Reading.**

- *Search: the effect clears the bar.* The 32B reflector rescues 18 more search questions
  than the 8B (94 against 76) with a similar control, and the whole interval lies above
  10 points. Almost all rescues still rewrite the single search query; follow-up searches
  rose from 1 to 6 rescues but remain rare.
- *Math: still no clear effect.* Most rescues insert a call into a run that made none
  (48 of 59), and 32 of the 59 rescuing fixes use `code_generator` (29 of 50 with the 8B).
  The control solves almost as many questions and nearly half of the rescued questions
  are also solved by the control. The interval includes zero.
- *Leakage is about as frequent as with the 8B* (56 search rejections against 59). The
  blind check is still needed to tell how much of the search gain leans on the answer.
- The per-reason leakage tally in `gate.md` used to count a reason twice when the gold
  answer and an alias normalise to the same string (55 of the 64 leakage rows). Fixed on
  2026-12-20 and both gates regenerated with `--report-only`; the verdicts and every
  other number are unchanged.

## 5. Arm I, training and evaluation

Pending.

## Math triage: code calls and missing answers (2026-12-20)

Why math gains so little in the rescue (+1.9 points with the 8B reflector, +4.3 with
32B). Run with the `rsi-failure-triage` skill on the job 004 collection and the 8B rescue;
CPU only. Scripts: `scripts/failure_modes/rsi/triage_code_calls.py` (counts) and
`replay_code_calls.py` (re-runs the saved code). Outputs, labels and samples are in the
triage folder above.

**Code calls that return nothing.** 112 of the 431 `code_generator` calls in math runs
(26%) gave the orchestrator nothing: 105 an empty string, 7 "(No output)". The cause is in
the tool: on a crash or a timeout `CodeGeneratorTool` puts the reason in
`ToolResult.error` and returns `output=""`, and the orchestrator only reads `output`.
The code the tool ran was recovered exactly (all 431 calls match the executed files in
`cache/code_temp/29734634/`) and re-run:

| Replay outcome | Calls |
| --- | --- |
| Crash (TypeError 28, ValueError 21, NameError 12, AttributeError 7, EOFError 7, other 16) | 91 |
| Timeout at 60 s, nothing printed | 11 |
| Timeout at 60 s, printed partial results | 3 |
| Ran cleanly, printed nothing (the search found no match) | 7 |

The replay agrees with the original result for every call (every empty string was a crash
or a timeout, every "(No output)" ran cleanly). Typical crashes are small bugs the
sub-agent could fix if it saw the message, for example indexing a list with a sympy symbol
or calling `input()`.

- After an empty result the orchestrator repeats the same task in 34 of 59 follow-up
  calls, so it retries blind.
- Runs with at least one empty result: 65, accuracy 30.8%; runs whose code calls all
  returned output: 228, accuracy 42.1%.
- 22 of the 210 math rescue candidates have such a call (56 calls). The 8B fix rescued 1
  of them, the control 8.
- The fixes walk into the same problem: 216 of the 377 executed math fixes are themselves
  a `code_generator` call, and 88 of the 301 code calls after a fix returned nothing.

Offline fixes, counted on the 112 calls: passing the error text to the orchestrator turns
105 into a message it can act on (50 of the 56 in candidate runs); keeping stdout printed
before a timeout helps 3; printing the last expression helps none (the 7 silent runs print
only on a match, and nothing matched). Sampled labels (10 crashes, 10 timeouts, 7 silent
runs, read by a Haiku agent and spot-checked) agree: every crash is an ordinary runtime
error, timeouts split into 6 unbounded loops and 4 slow symbolic or numeric computations,
and 6 of the 7 silent runs are one question whose search stops at 1000 while the answer is
1905. The labels' "would change the answer" field is not reliable and is not used.

**Final turns with no answer.** 98 math runs (66 of the 630 candidate runs, 50 of the 210
candidate questions) end with no extractable answer: no `\boxed{}` and no "Answer:".

- 13 end in a tool call that never ran: the JSON has a LaTeX backslash such as `\cos`
  that is not a valid escape, the parser fails, and the turn counts as a final answer.
  Escaping stray backslashes would parse 9 of them. 4 candidate questions.
- 32 announce a computation ("we now proceed to compute ... using the code generator")
  and stop without the call. 20 candidate questions.
- 53 end in prose with no answer marker.

**Decision.** No GPU run yet. The lever is in the tool and the orchestrator loop, not the
reflector: a better fix cannot help a run whose code result comes back blank. Proposed,
behind config flags that are off by default so earlier runs stay comparable:

1. Code error feedback: on a crash return the error line and the last traceback lines; on
   a timeout return "timed out after 60 s" plus any stdout printed before it (run with
   `python -u`).
2. Missing answer: when the final turn has no extractable answer, escape stray
   backslashes and retry the tool-call parse, and otherwise give the orchestrator one more
   turn asking for the call it announced or a `\boxed{}` answer.

Both are implemented on `feat/math-code-triage` as `tools.code_error_feedback` and
`answer_recovery` (tests in `tests/unit/test_code_feedback_and_answer_recovery.py`); no run
uses them yet. With recovery on, a nudged run that then makes the call is recorded without
the nudge, so whether arm C keeps such runs is decided at build time from the
`answer_nudges` field. The flags must be on for collection, rescue and evaluation of both
arms alike. The
cheapest check is a math-only collection with both flags (900 questions, about half of
job 004's 5 h 20 min), compared against 690 of 900 solved at least once and 59.8% on
pass 1, before rebuilding arm C and rescuing again with the 8B reflector.

The pilot is job 007 (`jobs/rsi/007_collect_8b_math_recovery.job`, config
`collect_qwen3_8b_recovery.yaml`, `collect_sft_data.py --data-sources deepmath`). Its question
ids are the job 004 ids and the same seeds are used, but the runs are not paired run by run.

Smoke test (SLURM 30759184, first 20 math questions, 7 min, completed without errors):
- Prompts match job 004 exactly, yet 17 of 20 planning turns differ from job 004 after a
  shared prefix (52 to 1358 characters). vLLM numerics depend on batch composition, so the
  seed fixes the random stream but not the logits. The pilot is a fresh sample of the same
  900 questions: compare it with job 004 per question (McNemar on pass-1 correctness and on
  solved within 3), not per run. An effect of a few points is near the noise floor.
- `answer_recovery` works: 1 nudge (qid 15, answered correctly after it, nudge absent from
  the saved messages) and 1 recovered tool call (qid 3, pass 2, solved).
- `code_error_feedback` did not reach the tool: `collect_sft_data.py` builds its own
  `CodeGeneratorTool` instead of using the tool factory, so a crashed call (qid 28) still
  returned `""`. Fixed in `_setup_tools` with a test; `run_call_intervention.py` uses the
  factory and was not affected.
- Rerun after the fix (SLURM 30759700, 6 min, no errors): 6 code calls, none empty; the one
  crash (qid 28) returned its traceback, the next code call ran and the run was correct.
  Same nudge and recovery as before. The traceback still showed the absolute repo path
  because the collector's temp dir is relative; `_traceback_tail` now replaces both forms.
- Solved 18 of 20 (job 004: 15 of 20), pass 1 15 of 20 (job 004: 13). Too few questions to
  read anything into.

## Math pilot results (job 007, 2026-12-20)

SLURM 30759879, 1 h 16 min on one H100, no errors. 900 math questions, both flags on,
compared with job 004 math per question (the runs are independent samples, see above).

| | Job 004 | Pilot | Per question |
| --- | --- | --- | --- |
| Correct on pass 1 | 538 (59.8%) | 560 (62.2%) | 98 pilot only, 76 job 004 only: net +22 (+2.4 points), McNemar exact p = 0.11 |
| Solved within 3 tries | 690 | 701 | 56 pilot only, 45 job 004 only: net +11 (+1.2 points), p = 0.32 |
| Runs | 1521 | 1473 | |
| Code calls | 431 in 293 runs | 526 in 317 runs | |
| Code calls returning nothing | 105 | 0 (120 error texts, 11 timeout texts) | |
| After a failed code call, next code call runs | 13 of 54 (24%) | 38 of 95 (40%) | |
| Runs with a failed code call that end correct | 19 of 64 (29.7%) | 21 of 60 (35.0%) | |
| Runs with no answer | 98 | 11 | |
| Nudged runs | n/a | 77 (25 correct; 41 on pass 1, 20 correct) | |
| Runs with a recovered tool call | n/a | 10 (4 correct) | |

Reading:
- Both flags do what they were built for: no empty code results, and 98 answerless runs
  down to 11. After an error the model fixes its code more often (40% against 24%).
- The accuracy gain is small and not significant. The 20 pass-1 runs that are correct after
  a nudge account for almost all of the +22 net; the runs with a failed code call gain only
  2 correct runs, so error feedback itself moves accuracy very little.
- The 0-of-3 set churns: of job 004's 210 math candidates the pilot solves 56, while 45
  questions job 004 solved are now 0 of 3 (199 candidates). Most of the boundary is sampling
  noise, which matches the rescue controls (46 of 210 solved with no fix, 8B reflector).
- Implication for the rescue: the flags remove junk failures (empty code results, answerless
  runs) from the candidates and from arm C, but they do not create a larger pool of fixable
  math failures. A math rescue on the new candidates is the direct test of whether the gate
  moves; a large change is not expected.

## Math rescue with both fixes (job 008, 2026-12-20)

SLURM 30761279, 1 h 34 min on one H100, no errors. The 8B reflector on the 199 0-of-3 math
questions of the job 007 pilot, with `rescue_qwen3_8b_recovery.yaml` (job 005's config plus
both flags, so fix and control runs see the same tools as the collection). Report with
figures: `experiments/results/rsi/phase2/report_8b_math_recovery/report.md`.

| Math | Job 005 (flags off) | Job 008 (flags on) |
| --- | --- | --- |
| 0-of-3 questions | 210 | 199 |
| Rescued by the fix | 50 (23.8%) | 41 (20.6%) |
| Solved by the no-fix control | 46 (21.9%) | 36 (18.1%) |
| Net, 95% Newcombe paired interval | +1.9 (-4.9 to +8.7) | +2.5 (-3.7 to +8.8) |
| Gate (at least +10) | FAIL | FAIL |
| Executed fixes (rows) | 377 | 342 |
| Code-call fixes: continuation correct / control correct | 29 / 31 of 216 | 25 / 18 of 191 |
| Search-call fixes: continuation correct / control correct | 21 / 18 of 161 | 16 / 13 of 151 |
| The fix's own code call failed | 53 of 216 (returned `""`) | 31 of 191 (returned the error) |
| Code calls from the fix on that failed | 83 of 304 (27%) | 56 of 269 (21%) |
| After a failed code call, the next one ran | 9 of 31 | 11 of 32 |
| Empty predictions: fix / control rows | 23 / 37 | 5 / 5 |

Reading:
- The math gate does not move: +2.5 against +1.9, with intervals that overlap almost
  entirely. With both flags on, the 8B reflector still rescues math only at about the rate
  of a plain resample.
- Code-call fixes look slightly better (25 against 18 control rows, where job 005 had 29
  against 31), but on about 200 rows this is within noise and is not separable from the
  nudge or the changed question set.
- After a failed code call the model repairs its code no more often than before (about one
  time in three), so in the rescue the traceback rarely turns into a working call.
- Fix rows whose continuation hit a failed code call end correct as often as the other fix
  rows, in both runs: job 005 8 of 60 (13.3%) against 42 of 317 (13.2%); job 008 4 of 34
  (11.8%) against 37 of 308 (12.0%). Seeing the error does not change the outcome of a fix.
- The flags do remove the junk endings (empty predictions 23 and 37 down to 5 and 5).
- Conclusion: empty code results were not what limited the math rescue. The remaining math
  failures are mostly reasoning errors that one fixed tool call does not repair. The flags
  are worth keeping on for clean data, but they do not make math a rescue domain; search
  (which passed with the 32B reflector) remains the domain that carries arm I.

## Fixes-on training data (jobs 007 to 010)

Built 2026-12-22 and 23 with `tools.code_error_feedback` and `answer_recovery` on in every
job. The full write-up, with all tables, is the README of the release bundle,
`data/training/rsi_phase2/release_fixes_on/README.md`; the headline numbers:

- Fixes on vs off, same 900 questions per domain, per question (exact McNemar;
  `scripts/failure_modes/rsi/compare_collections.py`, output in
  `experiments/results/rsi/phase2/fixes_uplift/`): math solved within 3 tries 690 to 701
  (+1.2 points, p=0.32; within 2 tries +2.9, p=0.03), search 518 to 515 (-0.3, p=0.83).
  Runs ending with no answer: math 98 to 11, search 212 to 61. Empty code results on math:
  105 of 431 calls to 0 of 526.
- Reflector recovery, 8B, fixes on: math 41 vs 36 control of 199 (+2.5, -3.7 to +8.8);
  search 81 vs 29 control of 385 (+13.5, +9.2 to +17.9). With the fixes off the 8B search
  net was +9.2; the gain comes mostly from a weaker control (29 vs 41 solved).
- Arm C: 980 questions (490 math, 490 search), 2385 train and 257 val rows. Arm I: plus 112
  rescued questions (41 math, 71 search; 10 search rescues dropped as fabricated), 2641
  train rows, same val split.

Infrastructure found on the way: job 009 ran about 3 times slower than job 004 because
charset detection on large PDFs (6.1 of 12 h) and rewriting the 11.6 GB URL cache after
every batch (2.6 h) dominated; both are fixed (see CHANGELOG). `collect_sft_data.py
--resume` was added to finish a timed-out collection.

