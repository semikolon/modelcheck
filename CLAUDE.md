# modelcheck

A command-line lookup of AI models: price, context, where they are sold, benchmarks and limits, for LLMs and
decision models. What it does and where each figure comes from: `README.md`.

- `src/main.rs`: fetches the catalogues and merges them into one `ModelRow` per model; `--json`.
- `src/view.rs`: the text answer.
- `src/facts.rs` + `data/facts.json`: facts no catalogue publishes, and `--check-facts`.

```
cargo test --release
cargo install --path . --root ~/.local --force
```

`data/facts.json` is compiled in: after editing it, install again, or the command keeps answering with the old facts.

## This repository is public

Facts come from pages anyone can open. Measurements made with someone's own data, names, keys and paths from a
private machine stay out of the code, the facts, the tests and the commit messages. Someone's own results go in
`~/.config/modelcheck/facts.json`, which the command reads beside the facts here (`kind` `test`).

## Adding or correcting a fact

1. Open the page now. Never write a figure from memory, a search summary or another tool's answer.
2. Write what the model does in plain words, with `url`, `read` (today) and `quote`: the shortest piece of the page
   that carries the fact.
3. Run `cargo run --release -- --check-facts`. `CHANGED` means the page no longer says it: read the page again and
   correct the fact itself, not only its quote.

**Artificial Analysis's site is read in a browser, never by a program** (`curl`, a fetch tool, code in this repo): its
terms forbid scripts. Its indexes reach the tool through OpenRouter's catalogue. A page a program may not or can't
read gets `by_hand` with the reason in place of a `quote`; a browser check is a no, never something to get around.

Something looked for and not published is a fact too: `"kind": "unknown"`, printed as *Not known*. A model with
nothing on file says so; silence would read as "no limits".

## What the catalogues do that surprises

- OpenRouter returns only text models unless `output_modalities` names more; decision models are missing without it.
- OpenRouter's `-1` is not a price: the price depends on the model a router picks. Its context `0` means unknown.
- `:free` and `:batch` rows carry their own price, so plain ids are merged first.
- On models.dev a reseller can list a paid model at $0. The maker's own row wins (`provider_rank`).
- Both keep listing a model its vendor has switched off, at its old price. Shutdown dates and silent rerouting
  (a call to one model answered by another) come from the vendors' deprecation pages, as facts.
- models.dev takes benchmark results from rivals' and testers' pages too; `is_makers_page` decides whose they are.

## Tests

Test rows are copied from the live catalogues into `tests/fixtures/`, never typed. When a source changes shape, copy
the real row again. Tests don't touch the network.

The look of the text answer is the owner's decision, pinned whole in `a_decision_model_answer_reads_like_this` and
`an_llm_answer_reads_like_this`. Show a changed answer on real data and get a yes before changing those two.

`canonical_id` is for matching (`jev-1-14`); `shown_id` is what people read and paste into a call (`jev-1.14`).
