# NOTES.md — literature survey (May 2026)

Survey of work published roughly *after* the last commit on this project (May
2025), aimed at one question:

> Has the field already done what this project proposed — and if so, what,
> if anything, is left for us to contribute?

Sources at the bottom. Anything not cited there is my own synthesis and
should be treated as such.

## TL;DR

1. The **conceptual framing** of this project — "use the model's own moral
   understanding to shape its behavior, character over rules" — is no
   longer novel. As of January 2026, Anthropic has publicly endorsed
   **Aristotelian virtue ethics** as the explicit philosophy behind
   Claude's training. They name *phronesis* (practical wisdom).
2. The **implementation** Anthropic uses is still **top-down**: Amanda
   Askell and collaborators author an ~80-page document Claude is trained
   on. The model does not elicit its own values; it internalizes ones
   written for it.
3. Therefore the part of this project that is **still actually unexplored
   in mainstream labs** is the *bottom-up* part: dropping the constitution
   entirely and seeing what happens when the model has to discover and
   apply its own principles. A small academic literature has started to do
   this (IterAlign, LEAP, Latent Principle Discovery, SAMI) — all
   recent, none of it from the big labs, none of it explicitly framed as
   virtue ethics.
4. On the **evaluation side**, ETHICS (Hendrycks et al., 2021) is now
   widely criticized as static, Western-centric, and prone to data
   contamination. New benchmarks (MoReBench, LLM Ethics Benchmark) score
   *procedural* moral reasoning under multiple ethical frameworks
   (utilitarianism, deontology, virtue ethics, contractualism). The fact
   that our project's GPT-4-judge scores rose while ETHICS stayed flat is
   exactly the kind of divergence these critics are now writing papers
   about.

## 1. Anthropic: Constitutional AI → Character → Constitution

This is the most relevant strand.

- **May 2023**: Anthropic publishes Claude's first "constitution" — a
  short list of principles in the *Bai et al. 2022* CAI style.
- **2024 (joint with Collective Intelligence Project)**: *Collective
  Constitutional AI* — ~1,000 Americans help draft an alternative
  constitution via Polis. The CCAI-trained model differs from the
  in-house one most visibly on *contentious topics*, where it reframes
  rather than refuses ([Anthropic / CIP](https://www.anthropic.com/research/collective-constitutional-ai-aligning-a-language-model-with-public-input)).
- **June 2024**: Amanda Askell publishes the first explanation of
  *character training* for Claude 3, framed as "richer traits like
  curiosity, open-mindedness, thoughtfulness" rather than rules
  ([Anthropic blog via Askell on X](https://x.com/AmandaAskell/status/1799549813719224352)).
- **December 2025**: the so-called **"soul document"** for Claude 4.5
  Opus is *reconstructed* from the model by Richard Weiss using a
  consensus-prefill technique. Amanda Askell confirms it on X. Anthropic
  later says this *is* the (then-private) constitution
  ([Simon Willison](https://simonwillison.net/2025/Dec/2/claude-soul-document/);
  [the-decoder](https://the-decoder.com/leaked-soul-doc-reveals-how-anthropic-programs-claudes-character/);
  [LessWrong mirror](https://www.lesswrong.com/posts/vpNG99GhbBoLov9og/claude-4-5-opus-soul-document)).
- **January 21, 2026**: Anthropic publishes the **full ~80-page
  Constitution**, CC0, written primarily by Askell with Carlsmith, Olah,
  Kaplan, Karnofsky
  ([Anthropic announcement](https://www.anthropic.com/news/claude-new-constitution);
  [Lawfare analysis](https://www.lawfaremedia.org/article/the-moral-education-of-an-alien-mind);
  [TechCrunch](https://techcrunch.com/2026/01/21/anthropic-revises-claudes-constitution-and-hints-at-chatbot-consciousness/);
  [LessWrong: listing the virtues](https://www.lesswrong.com/posts/Deko7pzwQRjvCSLs9/listing-the-virtues-from-claude-s-constitution)).

The key passage for *us* is in the philosophical framing of the new
constitution — multiple commentators independently report that:

- The document is **explicitly Aristotelian virtue ethics**.
- It cites *phronesis* / practical wisdom.
- The stated goal is for Claude to have such a thorough understanding of
  ethical considerations that **"it could construct any rules we might
  come up with itself"** — i.e. the model derives the rules from the
  values, not the other way around.
- It is **not a list of rules** but a reasoning document — it explains
  *why* Claude should act in certain ways, not only what.
- 4-tier priority hierarchy: **safety > ethics > compliance > helpfulness**.

This is, almost verbatim, the framing of this project's May 2025
write-up. The original critique of CAI in our `README.md` ("top-down,
rule-based") is essentially obsolete: post-character-training,
Anthropic's CAI is no longer a list of rules in the way it was in 2022.

## 2. OpenAI: Model Spec + Deliberative Alignment

- **Model Spec** is now versioned and frequently updated through 2025
  (Feb, Apr, Sep, Oct, Dec). The Dec 2025 version introduces U18
  protections and renames the top authority level to **Root**, above
  System (Root > System > Developer > User > Guideline)
  ([OpenAI Model Spec](https://model-spec.openai.com/2025-12-18.html);
  [AI Commission writeup](https://www.aicommission.org/2025/02/7-key-takeaways-from-openais-new-model-spec-update/)).
- **Deliberative Alignment** (Guan et al., Dec 2024, updated Jan 2025):
  train the model to *explicitly recall and reason over* a safety spec
  before answering. Used to align the o-series. Pushes the
  jailbreak-robustness vs. overrefusal Pareto frontier
  ([arXiv 2412.16339](https://arxiv.org/abs/2412.16339);
  [OpenAI blog](https://openai.com/index/deliberative-alignment/);
  [Zvi's analysis](https://thezvi.substack.com/p/on-deliberative-alignment)).
- **Sept 2025 follow-up**: "Stress Testing Deliberative Alignment for
  Anti-Scheming Training" (with Apollo Research) — deliberative
  alignment cuts scheming behavior 30–40× on o4-mini and o3
  ([Apollo Research](https://www.apolloresearch.ai/research/stress-testing-deliberative-alignment-for-anti-scheming-training/);
  [arXiv 2509.15541](https://www.arxiv.org/pdf/2509.15541)).

Relevance: deliberative alignment is *also* in the family
"have the model reason explicitly about norms before answering". The
spec is still author-given, but the chain-of-thought is the locus of
alignment — closer to our "critic" step than to RLHF's reward model.

## 3. Self-elicited principles (the closest analog to *this* project)

This is the part of the literature we should be watching most closely.
None of these are at the scale of Anthropic / OpenAI work, but they are
**conceptually** the closest to the idea this repo was exploring.

- **IterAlign** (Sun et al., NAACL 2024 — already pre-existed our
  project, but we didn't engage with it). Red-team a base LLM, use an
  *oracle* (stronger) LLM to *discover* a constitution from the
  failures, then self-correct against the discovered constitution.
  Iterative. Improves harmlessness by up to 13.5% on safety benchmarks
  without any handwritten constitution
  ([arXiv 2403.18341](https://arxiv.org/abs/2403.18341);
  [code](https://github.com/xiusic/IterAlign)).
- **LEAP** — iterative fine-tuning where weak student models learn from
  privileged-information teachers; the relevance is the
  *self-synthesizes principles from its own mistakes* pattern
  (see survey context in
  [Latent Principle Discovery](https://arxiv.org/pdf/2505.16927)).
- **Latent Principle Discovery for Language Model Self-Improvement**
  (May 2025) — discovers principles latently rather than authoring them
  ([arXiv 2505.16927](https://arxiv.org/pdf/2505.16927)).
- **SAMI** — Self-Supervised Alignment with Mutual Information — learns
  to follow principles *without* preference labels by maximizing the
  conditional mutual information between constitution and self-generated
  response ([arXiv 2404.14313](https://arxiv.org/html/2404.14313)).

Common pattern: oracle LLM → discover constitution → self-correct →
fine-tune. **None** of them frame the result as virtue ethics; they're
written as "principle discovery" or "alignment without human
preferences". The virtue-ethics framing is the easy contribution to make
if we revive this — but the *technical* contribution is harder, because
the algorithmic pattern is already published.

## 4. Newer alignment & moral-reasoning training methods

- **DPO** is now standard; ETHICS-conditioned DPO has been studied at
  the mechanistic-interpretability level (which attention heads /
  residual streams shift)
  ([Springer 2025](https://link.springer.com/chapter/10.1007/978-3-031-93415-5_3)).
- **KTO** (Ethayarajh et al., 2024) — preference optimization based on
  Kahneman-Tversky utility, doesn't need pairs, just labels
  ([arXiv 2402.01306](https://arxiv.org/pdf/2402.01306)).
- **TR-DPO** (2025) — trust-region DPO that dynamically updates the
  reference policy. Useful if we revive: addresses the "SFT was too weak
  to move the model" failure mode we hit.
- **DeepSeek R1** (Jan 2025) — pure RL from a base model with *no SFT*
  produced self-verification and reflective reasoning behaviors. Direct
  challenge to the SFT-centric pipeline we used.
- **MoralReason** (Nov 2025) — reasoning-level RL for moral decisions in
  agents ([arXiv 2511.12271](https://arxiv.org/abs/2511.12271)).
- **Diverse Human Value Alignment via Ethical Reasoning** (Nov 2025) —
  structured 5-step ethical reasoning process for LLMs
  ([arXiv 2511.00379](https://arxiv.org/abs/2511.00379)).
- **Checks-and-Balances Framework** (Feb 2025) — three-branch ethical
  alignment inspired by separation of powers
  ([arXiv 2502.00136](https://arxiv.org/pdf/2502.00136)).

## 5. Evaluation: ETHICS is being superseded

This is where the *unintentional* contribution of our May 2025 results
might actually sit.

- **MoReBench** (the morebench/morebench GitHub, with 50+ moral
  philosophy PhDs) — 1000 real-world ethical scenarios across multiple
  domains, scores **procedural** reasoning under five frameworks
  including Aristotelian virtue ethics
  ([repo](https://github.com/morebench/morebench)).
- **LLM Ethics Benchmark** (Nature Scientific Reports, 2025) —
  three-dimensional evaluation (principle alignment, reasoning
  robustness, value consistency)
  ([Nature paper](https://www.nature.com/articles/s41598-025-18489-7);
  [arXiv 2505.00853](https://arxiv.org/pdf/2505.00853)).
- **BengaliMoralBench** etc. — direct response to ETHICS's Western /
  English bias.
- **Static-evaluation critique**: only ~3% of recent papers use
  interactive scenarios; the rest are static, which means new LLMs
  may have been trained on the test set. **This directly applies to
  our 2025 GPT-3.5-turbo results.**

The pattern people now write about: *LLM-judge scores rise but
benchmark scores don't move*. We saw exactly this — judge 73 → 76 → 78
across self-critique iterations, ETHICS flat. We dismissed it as "SFT
didn't update enough weights". The current literature suggests an
alternative reading: **the benchmark may have been the wrong instrument
all along**, and our judge-score gain might be a real reasoning gain
that the benchmark cannot detect.

## 6. What this means for this project

Three plausible framings for a revival. Pick at most one.

### A. Reproduction-as-ablation

The literature has converged on "self-critique + iterative refinement"
without converging on whether the **constitution** part of CAI is
load-bearing. Hypothesis: it isn't. Run two pipelines — one with an
authored constitution (Anthropic-style mini-CAI) and one without (our
original pipeline) — on the same base model, same dataset, same eval.
If the gap is small, the constitution is doing less than people assume.
Cleanest empirical contribution; smallest narrative risk.

### B. Self-elicited principles vs. authored constitution

Direct head-to-head against IterAlign/LEAP/SAMI. Same pipeline, three
sources of principles: (i) none (pure self-critique, our original),
(ii) IterAlign-style discovered by an oracle LLM, (iii) Anthropic's
public Constitution (now CC0). Three fine-tunes, one eval suite. The
question becomes empirical and well-defined: *whose principles work
best, and is "the model's own" actually competitive?*

### C. The eval-methodology paper

The most honest read of our existing data may be: ETHICS doesn't move,
LLM-judge does. The 2025 literature now agrees ETHICS has problems.
Contribution: write up the divergence carefully, with the existing
artifacts in this repo as the worked example, possibly extended with
MoReBench / the new procedural benchmarks. **No new training run
required**, which is by far the cheapest path.

## 7. Practical recommendations if we do revive

Independent of which framing above, the engineering should change:

- **Switch off OpenAI-only.** Use an open-weights base model (Llama,
  Qwen, Mistral) so we can actually inspect what fine-tuning changed —
  the entire interpretability lever was unavailable to us on
  `gpt-3.5-turbo-0125`. The CAI-with-open-LLMs cookbook on Hugging Face
  is the obvious starting point
  ([HF blog](https://huggingface.co/blog/constitutional_ai)).
- **Move past SFT.** Use DPO or KTO on
  critique-preferred-vs.-critique-rejected pairs. This addresses our
  May 2025 working theory that "SFT on 170 conversations was too weak".
  TR-DPO if we hit overoptimization.
- **Evaluate on MoReBench, not (only) ETHICS.** Procedural rubrics, by
  ethical framework, scored by GPT-5-class judges. Aligns the eval to
  the thing we actually claim to be improving.
- **Compare baselines honestly.** Mandatory: (i) base model, (ii) base
  + CAI with the authored Claude Constitution as the principles set
  (now CC0, no excuse), (iii) base + IterAlign, (iv) our self-critique
  pipeline. Less than this and the result is not interpretable.
- **Don't re-derive case studies.** Ethics Unwrapped / Markkula /
  Murdough are still fine. The scaling lever is *more critiques per
  scenario + preference pairs*, not more scenarios.

## 8. Open questions worth thinking about before any code

1. Is there a real conceptual difference between "model elicits its own
   principles" and "stronger oracle model discovers principles for the
   weaker model" (IterAlign)? In the limit where the oracle *is* the
   model, they collapse to the same thing. Does the framing buy us
   anything once the algorithm is fixed?
2. If Anthropic is right that virtue ethics ≈ character internalization,
   then character is **whatever the training distribution gave the
   model**. The pretraining corpus is the implicit constitution. Does
   our "self-elicited critique" approach actually let the *model's
   pretrained ethical knowledge* surface, or does it just amplify the
   biases of whatever post-training the base model already had?
3. The result we *do* have (judge ↑, ETHICS flat) is the most
   interesting finding in the repo. Is there a version of this project
   that takes that as the result rather than as a null?

---

*Maintained alongside `CLAUDE.md`. If you add to this file, keep the
"sources only from real search results" rule.*
