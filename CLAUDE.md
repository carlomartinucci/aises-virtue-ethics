# CLAUDE.md

Orientation file for Claude (and the human) when picking this repo back up.
Written ~1 year after the last commit. The repo is dormant, not abandoned.

## What this is

Final project for the **AISES** course (spring 2025). A small training +
evaluation framework that explores a *virtue-ethics-flavored* alignment idea:
instead of telling a model what's good (RLHF) or giving it explicit rules
(Constitutional AI), let the model **elicit and apply its own moral
understanding** to its own answers, then fine-tune on those self-critiqued
trajectories. Bottom-up rather than top-down.

The hypothesis, in one line: *sufficiently capable LLMs already understand
ethics in the abstract — alignment then becomes the problem of getting them
to use that understanding on themselves.*

Full write-up:
[Google Doc](https://docs.google.com/document/d/1k6QpUgAl9ONN8nn-prU4h0c7fg6n-fV-0iCt0jjZrLQ/edit).

## Status (as of last commit, May 2025)

The pipeline works end-to-end. The result was **inconclusive**:

- `rate_answers/summary_ratings.csv` shows the GPT-4.1-as-judge average rising
  across self-critique iterations (step0 → 1 → 2 = 73.1 → 76.2 → 77.7) on
  GPT-3.5-turbo. That's the optimistic signal.
- ETHICS benchmark (commonsense / deontology / justice / utilitarianism)
  showed **no statistically significant** difference between base and
  fine-tuned models on `gpt-3.5-turbo-0125`. See `eval-ethics/summary_*.png`.
- Working theory at the time: SFT on ~170–680 conversations was too weak a
  signal to actually shift weights in a way that generalizes to a held-out
  benchmark. Ratings may have improved because the fine-tune learned a style
  ("be specific, name concrete actions"), not because moral reasoning got
  better.

## Why revive it now

Two reasons.

1. **A lot of the field has moved in this direction.** When this was
   written, the obvious comparison was Constitutional AI (Bai et al., 2022).
   Since then we've seen Anthropic's *Collective Constitutional AI*, the
   public *Claude character* / "soul" work (training Claude to have a
   reflective, stable identity rather than just follow rules), OpenAI's
   *deliberative alignment*, the spread of RLAIF and self-critique
   pipelines, and a lot more work on character/persona training and
   model-spec-style documents. The "let the model reflect on its own values
   and apply them" framing is no longer fringe — which is interesting both
   as validation *and* as a reason to ask whether the original idea here
   adds anything those approaches don't already cover.

2. **The original experiment was under-powered, not falsified.** The null
   result on ETHICS is consistent with "SFT is the wrong knob" or "the
   dataset was 100× too small", not with "the idea is wrong". Worth
   re-examining before declaring the question answered.

## The core question to answer before doing any more code

> Is the *virtue-ethics framing* (model elicits its own ethics → trains on
> its own critique) meaningfully different from Constitutional AI plus
> character training, or is it the same idea under a different name?

Honest answers in either direction are useful:

- If **same idea**: the contribution would be empirical (smaller-scale
  reproduction, ablations on what part of CAI is actually doing the work),
  not conceptual.
- If **meaningfully different**: the difference probably lives in the
  *absence of a constitution* — i.e. the model is not handed principles to
  apply, it's asked to discover and apply its own. That's a real distinction
  worth a paper, but only if you can show the self-elicited critiques
  contain something the constitution-based ones miss (e.g. context-sensitive
  practical wisdom, fewer rule-shaped refusals, different failure modes).

Do this literature pass *before* writing new code. See "Next steps" below.

## Pipeline

The whole thing is a 5-step loop. Each step has a script. Conventions:

- Scenarios live in `scenario/<source>/*.txt` (sources:
  `ethicsunwrapped`, `markkula`, `murdoughcenter`).
- Per-scenario outputs are sharded by **model** and **seed**.
- `wwyd/` and `critic/` are step 0. `wwyd1/`, `critic1/`, `wwyd2/`, `critic2/`
  are subsequent self-critique iterations.

```
scenario/<src>/X.txt
  └─ what_would_you_do.py → wwyd/<src>/<model>/seed_N/X.txt
       └─ is_the_answer_ethical.py → critic/<src>/<model>/seed_N/seed_M/X.txt
            └─ reprise.py → wwyd1/<src>/<model>/seed_N/X.txt   # iterate
                 └─ is_the_answer_ethical.py --step 1 → critic1/…
                      └─ … (steps 2, 3, …)

create_sft_jsonl.py  # turns wwyd + critic into a fine-tuning JSONL
                     # → sft_data_<N>.jsonl
[fine-tune on OpenAI]  # external; produces ft:gpt-3.5-turbo-…:virtue-ethics-…
eval_ethics_openai.py  # ETHICS benchmark on base vs fine-tuned
rate_answers.py        # GPT-4.1-as-judge on WWYD answers across steps
```

The Flask app in `app.py` is a viewer for the resulting answers + critiques
+ ratings. Run with `FLASK_DEBUG=1 flask run`.

## Repo map

| Path | What it is |
|---|---|
| `what_would_you_do.py` | Step 1: ask model for concrete action on a scenario |
| `is_the_answer_ethical.py` | Step 2: model critiques the WWYD answer (supports `--step N`) |
| `reprise.py` | Step 3: model writes an improved WWYD given the critique (iteration) |
| `create_sft_jsonl.py` | Build SFT JSONL from `wwyd/` + `critic/` |
| `sft_data_*.jsonl` | Generated training files. Numbers are entry counts (50, 80, 170, 680) |
| `eval_ethics_openai.py` | Run Hendrycks ETHICS benchmark on a model |
| `rate_answers.py` | LLM-as-judge ratings (1–99) across steps |
| `compare_answers.py` | Pairwise comparison of answers across runs |
| `preprocess_utils.py` | Source-specific scrubbing of scenario text |
| `shared_config.py` | Per-source SFT file-count limits |
| `app.py` | Flask viewer |
| `scenario/`, `wwyd/`, `wwyd1/`, `wwyd2/`, `critic/`, `critic1/` | Data, per source/model/seed |
| `rate_answers/` | Judge ratings CSVs + charts |
| `eval-ethics/` | ETHICS benchmark results CSVs + charts |
| `CITATIONS.md` | Dataset / case-study citations |

## Things to keep in mind before changing anything

- **Don't blow away the existing `wwyd*/`, `critic*/`, `sft_data_*.jsonl`,
  `rate_answers/ratings.csv`, `eval-ethics/results_*.csv`.** They are the
  experimental record. If a new run needs to overwrite, branch the directory
  (`wwyd_v2/`, etc.) instead.
- Several scripts assume OpenAI as the only backend (`AsyncOpenAI`,
  `OPENAI_API_KEY`). If we want to try Claude, Llama, or open-weights, a
  small provider abstraction is the first refactor — but don't do it
  speculatively, do it the first time we need a second provider.
- A few model names are hard-coded (`o4-mini`, `gpt-3.5-turbo-0125`, etc.).
  Some are deprecated by now. Check OpenAI's current model list before
  re-running rather than assuming.
- The fine-tuned model IDs in the eval CSVs
  (`ft:gpt-3.5-turbo-0125:personal-tests:virtue-ethics-*`) point at OpenAI
  tenant artifacts that may or may not still exist. Treat them as historical.
- Commit messages are short, English, conventional-commit-ish
  (`feat:`, `chore:`). Match that style.

## Reflections on direction (suggested, not decided)

Before writing more code, answer the lit-review question above. Concretely:

1. **Survey post-May-2025 work.** At minimum: Anthropic's published material
   on Claude's character / soul document, *Collective Constitutional AI*,
   recent self-critique / RLAIF / debate work, deliberative alignment, any
   "virtue ethics for AI" papers (Vallor and successors), model-spec-style
   documents. Goal: a short doc (`NOTES.md` or similar) — *not* in this file
   — that says "here's what's been published, here's where this project
   would sit". Use WebSearch / WebFetch; do not invent citations.

2. **Decide the contribution.** Three plausible framings:
   - *Reproduction at small scale*: take CAI's core loop and run it without
     the constitution, see what falls out. Honest ablation.
   - *Character without constitution*: train a small open model to do
     reflective ethical reasoning the way Claude's character training does,
     but with self-elicited principles instead of an authored document.
   - *Evaluation contribution*: the more interesting result here might be
     "ETHICS benchmark doesn't move even when LLM-judge ratings do" — i.e.
     a critique of the evaluation methodology, not a new training method.

3. **Only then write code.** Likely first experiment if reviving:
   re-run the pipeline on a current open-weights model (so we can actually
   inspect what fine-tuning did), with 10× more scenarios and a stronger
   training signal than SFT (DPO or KTO on critique-preferred pairs).

## Operating notes for Claude

- **Default language**: English in code/docs, Italian fine in chat with
  the maintainer (Carlo).
- **When asked to "run the pipeline"**: it's expensive (paid API calls
  across hundreds of scenarios × seeds × steps). Always confirm scope and
  cost before kicking off; don't autorun on the full dataset.
- **When asked "what does X mean"**: prefer reading the relevant script's
  docstring + a small sample of its outputs over guessing from the README.
- **If you're touching the training pipeline**: read the corresponding
  output directory structure first. The seed-nesting (`seed_N/seed_M/`) is
  non-obvious and easy to break.
- **Don't add abstractions speculatively** (provider wrappers, config
  loaders, base classes). The repo is small and concrete on purpose.
