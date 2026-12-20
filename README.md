# modelcheck

Fast, one-shot cross-provider LLM model lookup. Kills the *"wrongly assumed a
model unavailable / wrong price / wrong context window"* failure class by
merging several authoritative no-key catalogs into one answer.

```
modelcheck gemini-3.5-flash
modelcheck claude-opus-4-8
modelcheck opus --all      # every per-provider variant (Bedrock regions, resellers…)
modelcheck opus --json     # machine output
modelcheck jev             # decision models too: Jev, SubQ Snap, Drex, d1, …
modelcheck --check-facts   # do the source pages still say what data/facts.json quotes?
```

## What it does

Fans out **concurrently** (tokio + reqwest) to the catalogues and merges them
into one row per model:

| Source | Contributes | Key needed |
|---|---|---|
| [models.dev](https://models.dev) `api.json` | pricing (in/out/cache, per-million USD) + context + capabilities + status | no |
| models.dev `models.json` | published benchmark results, from the maker or others, each with its page and date | no |
| [OpenRouter](https://openrouter.ai) `/api/v1/models` | cross-provider availability + context + pricing, decision models, and [Artificial Analysis](https://artificialanalysis.ai)'s indexes | no |
| `data/facts.json`, compiled in | what no catalogue publishes (below) | no |
| Artificial Analysis free API | tok/s, TTFT, intelligence index | opt-in: `AA_API_KEY` |

- **Default view**: one canonical row per model, first-party provider preferred
  (Anthropic/OpenAI/Google over resellers). Shows `sold by <provider> and N others`.
  The model you named sorts first, then first-party rows, then the rest;
  reseller-prefixed ids (`databricks-gemini-3-5-flash`) fold into the canonical
  row, and an OpenRouter `-preview` id attaches to the models.dev row when that
  one carries no suffix (`gemini-3-1-pro` ⇐ `google/gemini-3.1-pro-preview`).
- **`--all`**: every per-provider variant (Bedrock regional profiles, gateways).
- **Failure-tolerant**: each source is independently timed out (8s); a dead
  source is named at the end and never stops the others. A model with a price in
  `data/facts.json` (SubQ Savant, SubQ Snap) is answered even then, and a catalogue
  that gave no answer is named, never reported as not listing the model.
- **`--json`**: structured output for scripting.

## Decision models

A decision model takes a JSON state and yes/no, pick-one or score questions and
returns a probability per option, no text. OpenRouter lists them only when asked
(`output_modalities=decisions`), so the lookup asks. The ones only their vendor
lists (SubQ Snap, GLiDE, Mercury Decide, Celeris, newer Drex and d1 models, Solon)
are answered from `data/facts.json`.

## Benchmarks and limits

Every answer prints both, with the source and when it was read: `today` (`live` in
`--json`) for a catalogue asked just now, otherwise the date the page was opened (or a result was
published). A fact read more than 45 days ago also shows its age. The text view
shortens the benchmark list; `--json` has all of it. Where nothing is known it says
so, since a silent gap would read as "no limits".

A promotion is printed with its last day and the price that follows, and is gone the
day after. A model its vendor has switched off, or answers with another model, says so
first among its limits: the catalogues keep listing such models at their old price.

**Your own test results** can stand beside them, under *own tests*. Put them in
`~/.config/modelcheck/facts.json` (or the file `MODELCHECK_FACTS` names), which never
leaves your machine:

```json
{"facts": [{"models": ["jev-1.14"], "kind": "test", "text": "Sorts 46 of 50 tickets right",
  "source": {"url": "~/notes/tickets.md", "read": "2026-12-01", "quote": "46 of 50"}}]}
```

`read` is the day of the test, `on` (optional) the version it ran on if the model has
moved on since. `--check-facts` looks for the `quote` in your note as it does on a page.

`data/facts.json` holds the facts no catalogue has: weak spots vendors document
(Jev can't count reliably), request limits, shutdown dates, and a few benchmark places. To add or
correct one, open the page, write the fact with `url`, `read` and a short `quote`
of the sentence that carries it, then run `modelcheck --check-facts`. The check
opens every quoted page and lists the facts whose sentence is gone; run it monthly.
Where a program may not or can't read the page, the source says why in `by_hand`
instead of carrying a quote: Artificial Analysis's terms forbid scripts, and Nace.AI
lets only browsers in. Those are never fetched, and are listed for reading by hand.

## What an answer looks like

```
claude-opus-5-5   LLM, released 22 Sep 2026
  $4 in / $20 out per M tokens, cached $0.20 ($5 to write)      models.dev, today
  reads 1M tokens, text, images and PDF; writes up to 128k;
    reasons; calls tools
  sold by anthropic and 75 others, and on OpenRouter
  benchmarks
    59    Intelligence Index                                    Artificial Analysis, today
          engineering 65, legal 58, security 29, 4 more
    66.4  Terminal-Bench 4.0                                    Anthropic's own, 22 Sep
          8 more of Anthropic's own, in --json
  limits
    On long unattended tasks it can end its turn with a
      progress report before the work is done                   Anthropic, read 12 Dec
    Its safety filters can refuse biology, security and
      code-breaking questions, some harmless maths included     Anthropic, read 12 Dec
    Temperature can't be set                                    models.dev, today
    Knowledge ends Jun 2026                                     models.dev, today
    Reasoning can't be turned off                               OpenRouter, today
```

Ids are printed as the vendor writes them (`jev-1.14`), in the text and in `--json`.

## Install

```
cargo install --path . --root ~/.local
```

## Caveats

- Aggregators can trail a provider's own announcement by hours-to-days at a
  brand-new model's release. For a budget-critical decision on a just-released
  model, confirm against the provider's own pricing page.
- **These aggregators tell you a model *exists*; only a provider-native list
  (`GET /v1/models` on your key) tells you it's callable on *your* key/tier/
  region.** modelcheck deliberately does not touch your keys.
- The 150+ catalogs name the same model differently (`claude-opus-4-6` vs
  `claude-4-6-opus` vs dated `-20251101` variants). An exact-id query gives a
  clean answer; a broad substring shows the naming variants honestly rather
  than risk merging genuinely-distinct models.

Prior art (none does the merged one-shot lookup): `llm-pricing`
(OpenRouter-only), `llmkit` (baked-in registry client), `llm-cost-cap` (a
library).
