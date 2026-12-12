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
| models.dev `models.json` | benchmark results vendors publish, each with its page and date | no |
| [OpenRouter](https://openrouter.ai) `/api/v1/models` | cross-provider availability + context + pricing, decision models, and [Artificial Analysis](https://artificialanalysis.ai)'s indexes | no |
| `data/facts.json`, compiled in | what no catalogue publishes (below) | no |
| Artificial Analysis free API | tok/s, TTFT, intelligence index | opt-in: `AA_API_KEY` |

- **Default view**: one canonical row per model, first-party provider preferred
  (Anthropic/OpenAI/Google over resellers). Shows `via <provider> +N more`.
  The model you named sorts first, then first-party rows, then the rest;
  reseller-prefixed ids (`databricks-gemini-3-5-flash`) fold into the canonical
  row, and an OpenRouter `-preview` id attaches to the models.dev row when that
  one carries no suffix (`gemini-3-1-pro` ⇐ `google/gemini-3.1-pro-preview`).
- **`--all`**: every per-provider variant (Bedrock regional profiles, gateways).
- **Failure-tolerant**: each source is independently timed out (8s); a dead
  source shows `n/a`, never crashes the command.
- **`--json`**: structured output for scripting.

## Decision models

A decision model takes a JSON state and yes/no, pick-one or score questions and
returns a probability per option, no text. OpenRouter lists them only when asked
(`output_modalities=decisions`), so the lookup asks. The ones only their vendor
lists (SubQ Snap, GLiDE, Mercury Decide, Celeris, newer Drex and d1 models, Solon)
are answered from `data/facts.json`.

## Benchmarks and limits

In `--json`, every model carries `benchmarks` and `limits`. Each entry names its
source and when it was read: `live` for a catalogue asked just now, otherwise the
date the page was opened (or, for a vendor's own result, published). An empty list
means nothing is on file, not that the model has no limits.

`data/facts.json` holds the facts no catalogue has: weak spots vendors document
(Jev can't count reliably), request limits, and a few benchmark places. To add or
correct one, open the page, write the fact with `url`, `read` and a short `quote`
of the sentence that carries it, then run `modelcheck --check-facts`. The check
opens every quoted page and lists the facts whose sentence is gone; run it monthly.
Artificial Analysis's terms don't allow automated reading of its site, so facts
from there carry no quote, are never fetched, and are listed for reading by hand.

## Output fields

```
claude-opus-4-8  (Claude Opus 4.8)
  models.dev ✓   openrouter ✓   via anthropic +29 more
  ctx 1M   max-out 128k
  in $5 / out $25   cache-read $0.5  cache-write $6.25  [models.dev]
  reasoning   tools   in: text+image+pdf   released 2026-05-28
```

## Install

```
cargo build --release
cp target/release/modelcheck ~/.local/bin/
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
