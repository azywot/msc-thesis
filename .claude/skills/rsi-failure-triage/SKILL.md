---
name: rsi-failure-triage
description: Use when investigating why RSI tool-call intervention runs fail or why a rescue gains little (for example math code_generator calls that return nothing), before proposing a tool, prompt or post-processing fix, and before spending GPU time on another collection or rescue pass.
---

# RSI failure triage

A fixed order for finding out why runs fail and whether a fix is worth a GPU run. Each
step is cheaper than the next, and a step only runs when the one before it says it is
worth it. Stay in the Qwen3-8B family (orchestrator, sub-agents and reflector) unless the
user says otherwise.

## Inputs

| What | Where |
| --- | --- |
| Collection (job 004), 3 passes, 1800 questions | `data/training/rsi_phase2/collect_8b/collected_*.jsonl` |
| Rescue rows, 8B reflector | `experiments/results/rsi/phase2/rescue_8b/rescue.jsonl` |
| Rescue candidates and gate | `experiments/results/rsi/phase2/rescue_8b/{candidates.json,gate.json}` |
| Results log (write findings here) | `docs/pipelines/rsi_intervention_results.md` |

A collected record has `question_id`, `data_source` (`deepmath` is math), `pass`,
`correct`, `prediction`, `ground_truth`, `messages`, `action_history` and
`subagent_calls`. Each sub-agent call has `tool`, `action_index`, `inputs` (`task`,
`context`), `response` (the sub-agent's text, with the code in a fenced block) and
`output` (what the orchestrator received).

**Known blind spot.** `code_generator` sets `output=""` on a crash or timeout and puts the
reason in `ToolResult.error`, which neither the orchestrator nor `subagent_record` keeps.
An empty `output` in old records therefore cannot be split into crash and timeout without
step 2.

## Steps

### 1. Count with a script

Run `scripts/failure_modes/rsi/triage_code_calls.py` (create it on first use; keep it
general enough for `web_search` later). It must:

- Put every call of the chosen tool and domain into one bucket. Buckets for
  `code_generator`: `empty`, `no_output_msg` ("(No output)"), `error_note` (stdout plus
  the error note), `ok`. Sub-buckets from the code: `no_code_block`, `while_true`,
  `no_print`, `has_print`.
- Join each call with run outcome (`correct`, `pass`) and with rescue status (candidate or
  not, rescued, control solved), keyed by `question_id`.
- Write `bucket_table.csv`, `calls.jsonl` (one row per call, with the extracted code) and
  a short `summary.md` to a dated folder under `experiments/results/rsi/triage/`.

Every number quoted later comes from these files, never from reading trajectories.

### 2. Replay on CPU

Run `scripts/failure_modes/rsi/replay_code_calls.py` (create it on first use) on the
non-`ok` buckets. It re-executes the saved code with the tool's own settings (60 s
timeout, subprocess, process-group kill) and records `returncode`, `stdout`, `stderr` and
`timed_out`. That splits `empty` into crash and timeout and gives the real error text.

Then replay each candidate fix offline and count how many calls change from no usable
output to usable output. Typical candidates:

- error passthrough: the orchestrator would see the traceback or timeout message;
- auto-print: print the value of the last expression when nothing was printed;
- loop guard: a shorter step budget for `while True` searches that print progress.

Replays run from the scratchpad, in parallel with a small worker cap, never inside the
repo. Model-written code can loop, allocate memory or write files.

**Stop here** if the best fix turns fewer than about 10% of the domain's rescue
candidates' failed calls into usable output. Report that instead of moving on.

### 3. Read samples, not everything

Sample about 10 calls per bucket (stratified, fixed seed) into a rendered JSONL file: the
question, ground truth, final prediction, the orchestrator's task text, the code, the
recorded output and the replay result. Hand each bucket to the `trajectory-reader` agent
(one agent per bucket, run in parallel) and merge its JSON records into
`labels.jsonl`. Spot-check three labels per bucket against the raw record; if more than
one is wrong, rerun that bucket with `model: sonnet`.

The labels explain the counts from steps 1 and 2. They never replace them.

A skill or agent file created during a session is not registered until the next session.
If `trajectory-reader` is missing, run a `general-purpose` agent with `model: haiku`, have
it read the body of `.claude/agents/trajectory-reader.md` as its instructions, and allow
only reads. Trust the `cause` labels after the spot check; treat `would_change_answer` as
a hint (it was wrong on already-correct runs in the first math triage).

### 4. Decide, then use GPUs

Write a proposal before any GPU job. It should say which fix, the expected change in
usable outputs (from step 2), and which runs it requires. Soundness rules:

- A tool change goes behind a config flag that is off by default, so earlier experiments
  and `raw_results.json` stay as they were.
- The tool must behave the same in collection, rescue and evaluation of both arms.
  Changing it only in the rescue confounds arm I against arm C. The default plan is to
  rerun collection with the flag on, rebuild arm C, then rescue.
- The rescue keeps its paired no-fix control and the same gate (net rescue of at least
  10 points over the 0-of-3 questions in one domain).
- A math-only rescue pass (210 candidates) is the cheapest GPU check. Run it through
  `run_call_intervention.py`, not a new pipeline. The script has no domain option yet
  (only `--subset N`); add a `--domain` flag that filters candidates before the rescue.

Get the user's go-ahead before submitting any SLURM job.

Also check the final turns, not just tool calls: runs with an empty `prediction` (no
`\boxed{}` or "Answer:") were as large a failure source as blank code results in the
first math triage.

### 5. Record

Add a dated section to `docs/pipelines/rsi_intervention_results.md` with the bucket table,
the replay counts per fix, the decision and its reason. Link the triage folder. No em
dashes; name the activity, not thesis chapters.

## Cost rules

- Scripts count, agents label, the main session decides. Raw trajectories stay out of the
  main context; read `summary.md` and the merged labels instead.
- One `trajectory-reader` per bucket, not per run. About 10 samples per bucket is enough
  to name a cause; more samples only make sense when two causes are close in size.
- CPU replay before any GPU job, every time a fix is proposed.
