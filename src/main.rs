//! modelcheck — fast one-shot cross-provider LLM model info lookup.
//!
//! Fans out concurrently to no-key public catalogs and merges the results:
//!   - models.dev      → pricing (in/out/cache) + context + capabilities (per-million USD),
//!     and the benchmark results vendors publish
//!   - OpenRouter      → cross-provider availability + context + pricing (per-token),
//!     decision models, and Artificial Analysis's indexes
//!   - Artificial Analysis (opt-in via AA_API_KEY) → tok/s, TTFT, intelligence index
//!   - data/facts.json (compiled in, see facts.rs) → what no catalogue publishes
//!
//! Each source is independently timed-out and failure-tolerant: a dead source shows
//! "n/a" and never crashes the whole command.
//!
//! Usage:  modelcheck <name-substring> [--json]
//!   e.g.  modelcheck gemini-3.5-flash
//!         modelcheck opus --json

mod facts;
mod view;

use facts::{CuratedModel, Facts, Promo};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

const MODELS_DEV_URL: &str = "https://models.dev/api.json";
const MODELS_DEV_MODELS_URL: &str = "https://models.dev/models.json";
// Without the filter OpenRouter returns text models only and hides every
// decision model (documented under "output_modalities").
const OPENROUTER_URL: &str =
    "https://openrouter.ai/api/v1/models?output_modalities=text,decisions";
const AA_URL: &str = "https://artificialanalysis.ai/api/v2/language/models/free";
const TIMEOUT_SECS: u64 = 8;

// ---------- ANSI (only when stdout is a TTY) ----------
struct Style {
    on: bool,
}
impl Style {
    fn new() -> Self {
        // std::io::IsTerminal is stable since 1.70
        use std::io::IsTerminal;
        Style {
            on: std::io::stdout().is_terminal(),
        }
    }
    fn bold(&self, s: &str) -> String {
        if self.on {
            format!("\x1b[1m{s}\x1b[0m")
        } else {
            s.to_string()
        }
    }
    fn cyan(&self, s: &str) -> String {
        if self.on {
            format!("\x1b[36m{s}\x1b[0m")
        } else {
            s.to_string()
        }
    }
    fn dim(&self, s: &str) -> String {
        if self.on {
            format!("\x1b[2m{s}\x1b[0m")
        } else {
            s.to_string()
        }
    }
    fn yellow(&self, s: &str) -> String {
        if self.on {
            format!("\x1b[33m{s}\x1b[0m")
        } else {
            s.to_string()
        }
    }
}

// First-party / primary providers — preferred as the canonical source of a
// model's metadata over resellers/gateways (aihubmix, cortecs, digitalocean…).
const FIRST_PARTY: &[&str] = &[
    "anthropic",
    "openai",
    "google",
    "google-ai-studio",
    "google-vertex",
    "xai",
    "mistral",
    "meta",
    "deepseek",
    "amazon-bedrock",
    "azure",
    "subq", // SubQ's own API; models.dev names the vendor "subquadratic"
];

fn first_party_rank(provider: &str) -> usize {
    // lower = more canonical
    FIRST_PARTY
        .iter()
        .position(|p| *p == provider)
        .unwrap_or(usize::MAX)
}

// The list above, then any provider models.dev itself names as the model's
// maker ("moonshotai" serving "moonshotai/kimi-k3"), then resellers.
fn provider_rank(provider: &str, m: &Value) -> usize {
    let maker = m
        .get("canonical_model_id")
        .and_then(|v| v.as_str())
        .and_then(|c| c.split('/').next());
    match first_party_rank(provider) {
        usize::MAX if maker == Some(provider) => FIRST_PARTY.len(),
        rank => rank,
    }
}

// Collapse a model id to a canonical identity for deduping:
// strip provider prefix, drop region/mode/format suffixes, normalize "." → "-".
// The id as its vendor writes it ("jev-1.14"), which is what a call needs;
// the canonical form ("jev-1-14") where the raw one carries a reseller's additions.
fn shown_id(raw: &str) -> String {
    let bare = raw.rsplit('/').next().unwrap_or(raw);
    let bare = bare.split(':').next().unwrap_or(bare);
    let canonical = canonical_id(raw);
    if bare.to_lowercase().replace('.', "-") == canonical {
        bare.to_string()
    } else {
        canonical
    }
}

fn canonical_id(raw: &str) -> String {
    let bare = raw.rsplit('/').next().unwrap_or(raw);
    // strip common bedrock/vertex region and reseller decorations
    let bare = bare
        .trim_start_matches("us.")
        .trim_start_matches("eu.")
        .trim_start_matches("jp.")
        .trim_start_matches("au.")
        .trim_start_matches("global.")
        .trim_start_matches("anthropic.")
        .trim_start_matches("amazon.");
    // drop trailing decorations after @ or :
    let bare = bare.split(['@', ':']).next().unwrap_or(bare);
    let mut c = bare.replace('.', "-").to_lowercase();
    // strip a provider name embedded as a prefix in the id itself
    // (e.g. digitalocean "anthropic-claude-opus-4-8", SAP "anthropic--claude-3-opus")
    for p in [
        "anthropic",
        "google",
        "openai",
        "amazon",
        "meta",
        "mistralai",
        "databricks",
    ] {
        if let Some(rest) = c.strip_prefix(p) {
            // only when a separator follows, so "openai-o3" strips but "meta-llama" is intact-ish
            let rest = rest.trim_start_matches('-');
            if !rest.is_empty() && rest != c {
                c = rest.to_string();
                break;
            }
        }
    }
    c.trim_matches('-').to_string()
}

// ---------- Benchmarks and limits, each with its source ----------
// `read` is "live" when a catalogue was asked just now, else the ISO date the
// page was read or the result was published.
#[derive(Clone, Debug, PartialEq)]
struct Benchmark {
    name: String,
    score: String,
    by: String, // who measured or published it
    own: bool,  // the model's maker reporting on its own model
    detail: Option<String>,
    source: String,
    read: String,
}

#[derive(Clone, Debug, PartialEq)]
struct Limit {
    text: String,
    source: String,
    read: String,
}

// A result of the user's own, from their own facts file.
#[derive(Clone, Debug, PartialEq)]
struct OwnTest {
    text: String,
    on: Option<String>,
    source: String,
    date: String,
}

const LIVE: &str = "live";

// ---------- Merged per-model record ----------
#[derive(Default, Clone)]
struct ModelRow {
    // identity
    id: String,           // canonical-ish id for the row header
    display_name: String, // human name (best available)
    // availability
    on_models_dev: bool,
    md_provider: String,      // best (most-canonical) models.dev provider seen
    md_provider_rank: usize,  // rank of md_provider (lower = more canonical)
    md_provider_count: usize, // how many models.dev providers carry this model
    on_openrouter: bool,
    // context / limits
    context: Option<u64>,
    context_note: Option<String>,
    max_output: Option<u64>,
    // pricing (per-million USD) — preferred from models.dev, fallback OpenRouter
    price_in: Option<f64>,
    price_out: Option<f64>,
    price_cache_read: Option<f64>,
    price_cache_write: Option<f64>,
    price_source: String, // "models.dev" | "openrouter" | vendor page | ""
    price_varies: bool,   // a router: the price is that of the model it picks
    price_note: Option<String>,
    promo: Option<Promo>, // only while it runs
    // decision models return probabilities for given options, no text
    decision: bool,
    endpoints: Vec<String>,
    aliases: Vec<String>, // names that point at this model
    retired: Vec<String>, // retired names answered by this model
    status: Vec<String>,
    vendor_page: Option<(String, String)>, // (url, read) when a curated entry exists
    benchmarks: Vec<Benchmark>,
    limits: Vec<Limit>,
    own_tests: Vec<OwnTest>,
    unknown: Option<String>, // what was looked for and is not published
    silent: Vec<&'static str>, // catalogues that gave no answer this time
    // capabilities
    reasoning: Option<bool>,
    tool_call: Option<bool>,
    modalities_in: Vec<String>,
    release_date: Option<String>,
    // stats (Artificial Analysis, opt-in)
    tokens_per_sec: Option<f64>,
    ttft: Option<f64>,
    intelligence: Option<f64>,
}

impl ModelRow {
    // Deterministic ordering key: the id that IS the query first, then
    // first-party rows before resellers, then alphabetical.
    fn sort_key(&self, needle: &str) -> (bool, usize, String) {
        let id = self.id.to_lowercase();
        let bare = norm(&id);
        let bare = bare.strip_suffix(" preview").unwrap_or(&bare);
        (bare != needle, self.md_provider_rank, id)
    }
}

fn pt_to_per_m(s: &str) -> Option<f64> {
    // OpenRouter pricing values are per-token strings; ×1e6 → per-million.
    // A negative value is its marker for "depends on the model picked", not a price.
    let v = s.parse::<f64>().ok().filter(|v| *v >= 0.0)?;
    // ×1e6 leaves binary dust (0.000000042 → 0.041999999999999996)
    Some((v * 1e12).round() / 1e6)
}

fn is_variable_price(pricing: &Value) -> bool {
    ["prompt", "completion"].iter().any(|k| {
        pricing
            .get(k)
            .and_then(as_f64_or_str)
            .is_some_and(|v| v < 0.0)
    })
}

fn as_u64(v: &Value) -> Option<u64> {
    v.as_u64().or_else(|| v.as_f64().map(|f| f as u64))
}

fn as_f64_or_str(v: &Value) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
}

// ---------- fetchers (each returns Result so a failure is isolated) ----------
async fn fetch_json(
    client: &reqwest::Client,
    url: &str,
    aa_key: Option<&str>,
) -> Result<Value, String> {
    let mut req = client.get(url).timeout(Duration::from_secs(TIMEOUT_SECS));
    if let Some(k) = aa_key {
        req = req.header("x-api-key", k);
    }
    let resp = req.send().await.map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status().as_u16()));
    }
    resp.json::<Value>().await.map_err(|e| e.to_string())
}

// Substring match, normalizing separators so "gemini-3.5-flash" matches
// "gemini-3.5-flash", "google/gemini-3.5-flash", "gemini_3_5_flash", etc.
fn norm(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .map(|c| {
            if matches!(c, '-' | '_' | '/' | '.' | ':' | '(' | ')') {
                ' '
            } else {
                c
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}
fn matches(haystack: &str, needle_norm: &str) -> bool {
    norm(haystack).contains(needle_norm)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let json_mode = args.iter().any(|a| a == "--json");
    let all_mode = args.iter().any(|a| a == "--all" || a == "-a");
    let query: Vec<&str> = args
        .iter()
        .filter(|a| !a.starts_with("--") && *a != "-a")
        .map(|s| s.as_str())
        .collect();

    if args.iter().any(|a| a == "--check-facts") {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        std::process::exit(rt.block_on(async { facts::check(&http_client()).await }));
    }

    if query.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!(
            "modelcheck — one-shot cross-provider LLM model lookup\n\
             \nUSAGE:\n  modelcheck <name-substring> [--all] [--json]\n\
             \nEXAMPLES:\n  modelcheck gemini-3.5-flash\n  modelcheck opus\n  modelcheck claude-opus-4-8 --json\n  modelcheck opus --all      # every per-provider variant (bedrock regions, resellers…)\n  modelcheck snap            # decision models too (Jev, SubQ Snap, …)\n\
             \nMAINTENANCE:\n  modelcheck --check-facts   # do the source pages still say what the curated facts quote?\n\
             \nBy default one canonical row per model (first-party provider preferred).\n\
             \nSOURCES (no key needed):\n  models.dev   pricing + context + capabilities\n  openrouter   cross-provider availability + pricing\n  artificial-analysis  tok/s + TTFT + intelligence (opt-in: set AA_API_KEY)\n"
        );
        std::process::exit(if query.is_empty() { 2 } else { 0 });
    }
    let needle = norm(&query.join(" "));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    let exit = rt.block_on(run(needle, json_mode, all_mode));
    std::process::exit(exit);
}

fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent(concat!(
            "modelcheck/",
            env!("CARGO_PKG_VERSION"),
            " (+https://github.com/semikolon/modelcheck)"
        ))
        .build()
        .expect("http client")
}

async fn run(needle: String, json_mode: bool, all_mode: bool) -> i32 {
    let client = http_client();
    let (curated, own_problem) = facts::load_with_own();
    let aa_key = std::env::var("AA_API_KEY").ok().filter(|k| !k.is_empty());

    // Fan out concurrently.
    let md_fut = fetch_json(&client, MODELS_DEV_URL, None);
    let mm_fut = fetch_json(&client, MODELS_DEV_MODELS_URL, None);
    let or_fut = fetch_json(&client, OPENROUTER_URL, None);
    let aa_fut = async {
        match &aa_key {
            Some(k) => Some(fetch_aa(&client, k).await),
            None => None,
        }
    };
    let (md_res, mm_res, or_res, aa_res) = tokio::join!(md_fut, mm_fut, or_fut, aa_fut);

    let style = Style::new();
    let mut source_errors: Vec<String> = own_problem.into_iter().collect();

    // Default: rows keyed by canonical model identity (dedup across providers,
    // first-party preferred). --all: keyed by raw id (every per-provider variant).
    let mut rows: BTreeMap<String, ModelRow> = BTreeMap::new();
    // A curated entry can know a name the catalogues lack ("Bison 31B" for
    // "baseten/bison-1"), so its ids are looked for as well.
    let q = Query::new(&needle, &curated);

    // ---- models.dev ----
    match &md_res {
        Ok(v) => merge_models_dev(v, &q, all_mode, &mut rows),
        Err(e) => source_errors.push(format!("models.dev: {e}")),
    }
    // ---- OpenRouter ----
    match &or_res {
        Ok(v) => merge_openrouter(v, &q, all_mode, &mut rows),
        Err(e) => source_errors.push(format!("openrouter: {e}")),
    }
    // ---- Artificial Analysis (opt-in) ----
    match &aa_res {
        Some(Ok(v)) => merge_aa(v, &needle, &mut rows),
        Some(Err(e)) => source_errors.push(format!("artificial-analysis: {e}")),
        None => {}
    }

    if !all_mode {
        fold_preview_twins(&mut rows);
    }
    let today = facts::today();
    merge_curated_models(&curated, &q, today, &mut rows);
    match &mm_res {
        Ok(v) => merge_vendor_benchmarks(v, &mut rows),
        Err(e) => source_errors.push(format!("models.dev benchmarks: {e}")),
    }
    attach_curated_facts(&curated, &mut rows);
    let silent: Vec<&'static str> = [("models.dev", md_res.is_err()), ("OpenRouter", or_res.is_err())]
        .into_iter()
        .filter_map(|(name, failed)| failed.then_some(name))
        .collect();
    let mut list: Vec<ModelRow> = rows.into_values().collect();
    for row in &mut list {
        row.silent = silent.clone();
    }
    list.sort_by_key(|a| a.sort_key(&needle));

    if json_mode {
        print_json(&list, &source_errors, aa_key.is_some());
        return if list.is_empty() { 1 } else { 0 };
    }

    if list.is_empty() {
        eprintln!("{} no models matched \"{}\"", style.yellow("✗"), needle);
        if !source_errors.is_empty() {
            eprintln!(
                "{} it may still exist, since some sources did not answer: {}",
                style.dim("·"),
                source_errors.join(", ")
            );
        } else {
            eprintln!(
                "{} try a shorter substring, e.g. `modelcheck opus`",
                style.dim("·")
            );
        }
        return 1;
    }

    for row in &list {
        println!("{}", view::render(row, today, &style));
    }

    if !source_errors.is_empty() {
        eprintln!(
            "\n{} some sources failed: {}",
            style.yellow("⚠"),
            source_errors.join(", ")
        );
    }
    if aa_key.is_none() {
        eprintln!(
            "{}",
            style.dim("· speed not shown; set AA_API_KEY for Artificial Analysis")
        );
    }
    0
}

struct Query<'a> {
    needle: &'a str,
    curated_ids: BTreeSet<String>,
}

impl<'a> Query<'a> {
    fn new(needle: &'a str, curated: &Facts) -> Self {
        let curated_ids = curated
            .models
            .iter()
            .filter(|m| curated_matches(m, needle))
            .map(|m| canonical_id(&m.id))
            .collect();
        Query { needle, curated_ids }
    }
    fn hit(&self, id: &str, names: &[&str]) -> bool {
        matches(id, self.needle)
            || names.iter().any(|n| matches(n, self.needle))
            || self.curated_ids.contains(&canonical_id(id))
    }
}

fn curated_matches(m: &CuratedModel, needle: &str) -> bool {
    [&m.id, &m.name]
        .into_iter()
        .chain(&m.also)
        .chain(&m.retired)
        .any(|n| matches(n, needle) || loose(n).contains(&loose(needle)))
        || matches(&format!("{} {}", m.vendor, m.name), needle)
}

// "drex-v2.0" and "Drex 2.0" are one name.
fn loose(s: &str) -> String {
    norm(s)
        .split(' ')
        .map(|t| match t.strip_prefix('v') {
            Some(n) if n.starts_with(|c: char| c.is_ascii_digit()) => n,
            _ => t,
        })
        .collect::<Vec<_>>()
        .join(" ")
}

// A models.dev id often lacks the "-preview" suffix that OpenRouter carries
// ("gemini-3-1-pro" vs "google/gemini-3.1-pro-preview"). When the exact key is
// absent but the suffix-stripped one already exists, attach to that row.
fn attach_key(key: String, all_mode: bool, rows: &BTreeMap<String, ModelRow>) -> String {
    if all_mode || rows.contains_key(&key) {
        return key;
    }
    match key.strip_suffix("-preview") {
        Some(base) if rows.contains_key(base) => base.to_string(),
        _ => key,
    }
}

// A reseller lists "gemini-3-1-pro" while Google lists "gemini-3-1-pro-preview":
// one model under two keys. Fold the reseller-only key into the first-party
// preview row so one row answers the query.
fn fold_preview_twins(rows: &mut BTreeMap<String, ModelRow>) {
    let keys: Vec<String> = rows.keys().cloned().collect();
    for k in keys {
        let twin = format!("{k}-preview");
        let reseller_only = rows
            .get(&k)
            .map(|r| r.md_provider_rank == usize::MAX)
            .unwrap_or(false);
        if reseller_only && rows.contains_key(&twin) {
            if let Some(r) = rows.remove(&k) {
                let t = rows.get_mut(&twin).expect("twin exists");
                t.md_provider_count += r.md_provider_count;
                t.on_openrouter |= r.on_openrouter;
            }
        }
    }
}

// ---------- merge: models.dev ----------
fn merge_models_dev(
    root: &Value,
    q: &Query,
    all_mode: bool,
    rows: &mut BTreeMap<String, ModelRow>,
) {
    let Some(providers) = root.as_object() else {
        return;
    };
    for (prov_key, prov) in providers {
        let Some(models) = prov.get("models").and_then(|m| m.as_object()) else {
            continue;
        };
        for (model_id, m) in models {
            let name = m.get("name").and_then(|n| n.as_str()).unwrap_or("");
            if !q.hit(model_id, &[name]) {
                continue;
            }
            // Default view: one row per canonical model. --all: one row per raw id.
            let key = if all_mode {
                format!("{prov_key}/{model_id}").to_lowercase()
            } else {
                canonical_id(model_id)
            };
            let rank = provider_rank(prov_key, m);
            let row = rows.entry(key).or_insert_with(|| ModelRow {
                md_provider_rank: usize::MAX,
                ..Default::default()
            });
            row.on_models_dev = true;
            row.md_provider_count += 1;

            // In default mode, keep metadata from the MOST-canonical provider.
            // First provider for this key, or a strictly more-canonical one, wins.
            let more_canonical = rank < row.md_provider_rank;
            let first_fill = row.md_provider.is_empty();
            if first_fill || more_canonical || all_mode {
                row.id = if all_mode {
                    model_id.clone()
                } else {
                    shown_id(model_id)
                };
                row.display_name = name.to_string();
                row.md_provider = prov_key.clone();
                row.md_provider_rank = rank;
                if let Some(limit) = m.get("limit") {
                    row.context = limit.get("context").and_then(as_u64);
                    row.max_output = limit.get("output").and_then(as_u64);
                }
                if let Some(cost) = m.get("cost") {
                    row.price_in = cost.get("input").and_then(|v| v.as_f64());
                    row.price_out = cost.get("output").and_then(|v| v.as_f64());
                    row.price_cache_read = cost.get("cache_read").and_then(|v| v.as_f64());
                    row.price_cache_write = cost.get("cache_write").and_then(|v| v.as_f64());
                    if row.price_in.is_some() || row.price_out.is_some() {
                        row.price_source = "models.dev".to_string();
                    } else {
                        row.price_source.clear();
                    }
                }
                row.reasoning = m.get("reasoning").and_then(|v| v.as_bool());
                row.tool_call = m.get("tool_call").and_then(|v| v.as_bool());
                row.modalities_in = m
                    .get("modalities")
                    .and_then(|x| x.get("input"))
                    .and_then(|x| x.as_array())
                    .map(|mods| {
                        mods.iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                row.release_date = m
                    .get("release_date")
                    .and_then(|v| v.as_str())
                    .map(String::from);
                row.status = m
                    .get("status")
                    .and_then(|v| v.as_str())
                    .map(|s| vec![s.to_string()])
                    .unwrap_or_default();
                row.limits = models_dev_limits(m);
            }
        }
    }
}

fn live_limit(text: String, source: &str) -> Limit {
    Limit {
        text,
        source: source.to_string(),
        read: LIVE.to_string(),
    }
}

// What a models.dev row says a model can't do.
fn models_dev_limits(m: &Value) -> Vec<Limit> {
    let mut out = Vec::new();
    let mut add = |t: String| out.push(live_limit(t, "models.dev"));
    let limit = |k: &str| m.get("limit").and_then(|l| l.get(k)).and_then(as_u64);
    if let (Some(input), Some(ctx)) = (limit("input"), limit("context")) {
        if input < ctx {
            add(format!(
                "At most {} of the {} context can be input",
                fmt_ctx(Some(input)),
                fmt_ctx(Some(ctx))
            ));
        }
    }
    for t in m
        .get("cost")
        .and_then(|c| c.get("tiers"))
        .and_then(|t| t.as_array())
        .into_iter()
        .flatten()
    {
        let size = t.get("tier").and_then(|x| x.get("size")).and_then(as_u64);
        let price = |k: &str| t.get(k).and_then(|v| v.as_f64());
        if let (Some(size), Some(i), Some(o)) = (size, price("input"), price("output")) {
            add(format!(
                "Costs more above {} input tokens: {} in / {} out",
                fmt_ctx(Some(size)),
                fmt_price(Some(i)),
                fmt_price(Some(o))
            ));
        }
    }
    let flag = |k: &str| m.get(k).and_then(|v| v.as_bool());
    if flag("tool_call") == Some(false) {
        add("No tool calls".into());
    }
    if flag("temperature") == Some(false) {
        add("Temperature can't be set".into());
    }
    if let Some(k) = m.get("knowledge").and_then(|v| v.as_str()) {
        add(format!("Knowledge ends {}", view::long_date(k)));
    }
    out
}

// ---------- merge: OpenRouter ----------
fn merge_openrouter(
    root: &Value,
    q: &Query,
    all_mode: bool,
    rows: &mut BTreeMap<String, ModelRow>,
) {
    let Some(data) = root.get("data").and_then(|d| d.as_array()) else {
        return;
    };
    let id_of = |m: &Value| m.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
    // Plain ids first, so a ":free" or ":batch" variant never sets the price of
    // a model that is also sold at its ordinary price; aliases ("~vendor/x-latest") last.
    let mut data: Vec<&Value> = data.iter().collect();
    data.sort_by_key(|m| {
        let id = id_of(m);
        (id.starts_with('~'), id.contains(':'))
    });
    for m in data {
        let id = m.get("id").and_then(|v| v.as_str()).unwrap_or("");
        let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let canonical = m
            .get("canonical_slug")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !q.hit(id, &[name, canonical]) {
            continue;
        }
        if let Some(target) = m
            .get("alias_target")
            .and_then(|t| t.get("slug"))
            .and_then(|v| v.as_str())
        {
            if !all_mode {
                if let Some(row) = rows.get_mut(&canonical_id(target)) {
                    push_new(&mut row.aliases, shown_id(id));
                    continue;
                }
            }
        }
        // Key by canonical model identity so OR availability attaches to the
        // models.dev row for the same model. In --all mode keep the raw OR id.
        let key = if all_mode {
            id.to_lowercase()
        } else {
            canonical_id(id)
        };
        let key = attach_key(key, all_mode, rows);
        let row = rows.entry(key).or_insert_with(|| ModelRow {
            md_provider_rank: usize::MAX,
            ..Default::default()
        });
        if row.id.is_empty() {
            row.id = if all_mode {
                id.to_string()
            } else {
                shown_id(id)
            };
        }
        if row.display_name.is_empty() {
            row.display_name = name.to_string();
        }
        row.on_openrouter = true;
        if row.context.is_none() {
            // OpenRouter writes 0 where it does not know
            row.context = m
                .get("context_length")
                .and_then(as_u64)
                .filter(|c| *c > 0);
        }
        row.decision |= has_decision_output(m);
        if row.decision {
            for e in m
                .get("endpoints")
                .and_then(|x| x.as_array())
                .into_iter()
                .flatten()
                .filter_map(|e| e.as_str())
            {
                push_new(&mut row.endpoints, format!("POST https://openrouter.ai{e}"));
            }
        }
        if let Some(t) = m
            .get("alias_target")
            .and_then(|t| t.get("slug"))
            .and_then(|v| v.as_str())
        {
            push_new(&mut row.status, format!("points at {t}"));
        }
        if let Some(d) = m.get("expiration_date").and_then(|v| v.as_str()) {
            if !id.contains(':') {
                push_new(&mut row.status, format!("leaves OpenRouter {d}"));
            }
        }
        if m.get("reasoning")
            .and_then(|x| x.get("mandatory"))
            .and_then(|v| v.as_bool())
            == Some(true)
        {
            let l = live_limit("Reasoning can't be turned off".into(), "OpenRouter");
            push_new(&mut row.limits, l);
        }
        if row.benchmarks.is_empty() {
            row.benchmarks = openrouter_benchmarks(m);
        }
        if row.max_output.is_none() {
            row.max_output = m
                .get("top_provider")
                .and_then(|t| t.get("max_completion_tokens"))
                .and_then(as_u64);
        }
        // Only fill pricing from OR if models.dev didn't provide it.
        if row.price_source.is_empty() {
            if let Some(p) = m.get("pricing") {
                row.price_in = p
                    .get("prompt")
                    .and_then(|v| v.as_str())
                    .and_then(pt_to_per_m);
                row.price_out = p
                    .get("completion")
                    .and_then(|v| v.as_str())
                    .and_then(pt_to_per_m);
                row.price_cache_read = p
                    .get("input_cache_read")
                    .and_then(|v| v.as_str())
                    .and_then(pt_to_per_m);
                row.price_cache_write = p
                    .get("input_cache_write")
                    .and_then(|v| v.as_str())
                    .and_then(pt_to_per_m);
                if row.price_in.is_some() || row.price_out.is_some() {
                    row.price_source = "openrouter".to_string();
                    if let Some((_, variant)) = id.rsplit('/').next().and_then(|b| b.split_once(':')) {
                        row.price_note =
                            Some(format!("only the \":{variant}\" variant is listed"));
                    }
                } else if is_variable_price(p) {
                    row.price_varies = true;
                    row.price_source = "openrouter".to_string();
                }
            }
        }
        if row.modalities_in.is_empty() {
            if let Some(mods) = m
                .get("architecture")
                .and_then(|a| a.get("input_modalities"))
                .and_then(|x| x.as_array())
            {
                row.modalities_in = mods
                    .iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect();
            }
        }
    }
}

fn push_new<T: PartialEq>(v: &mut Vec<T>, x: T) {
    if !v.contains(&x) {
        v.push(x);
    }
}

fn has_decision_output(m: &Value) -> bool {
    m.get("architecture")
        .and_then(|a| a.get("output_modalities"))
        .and_then(|x| x.as_array())
        .is_some_and(|o| o.iter().any(|v| v.as_str() == Some("decisions")))
}

// OpenRouter passes on Artificial Analysis's indexes (0-100, higher is better).
const AA_INDEXES: &[(&str, &str)] = &[
    ("decision_index", "Decision Index"),
    ("intelligence_index", "Intelligence Index"),
    ("engineering_index", "engineering"),
    ("strategy_and_ops_index", "strategy and operations"),
    ("finance_and_accounting_index", "finance and accounting"),
    ("economics_index", "economics"),
    ("legal_index", "legal"),
    ("healthcare_and_medical_index", "health"),
    ("cyber_index", "security"),
    ("multilingual_index", "multilingual"),
    ("openness_index", "openness"),
];

fn openrouter_benchmarks(m: &Value) -> Vec<Benchmark> {
    let Some(aa) = m
        .get("benchmarks")
        .and_then(|b| b.get("artificial_analysis"))
    else {
        return Vec::new();
    };
    AA_INDEXES
        .iter()
        .filter_map(|(key, label)| {
            let score = aa.get(key).and_then(|v| v.as_f64())?;
            Some(Benchmark {
                name: label.to_string(),
                score: fmt_num(score),
                by: "Artificial Analysis".into(),
                own: false,
                detail: None,
                source: "OpenRouter".into(),
                read: LIVE.into(),
            })
        })
        .collect()
}

fn fmt_num(v: f64) -> String {
    let s = format!("{v:.2}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

// ---------- merge: published results (models.dev models.json) ----------
// models.dev takes results from the maker's page, a rival's or a tester's, so
// whose they are is read off the page's address.
fn is_makers_page(maker: &str, url: &str) -> bool {
    let h = host(url);
    let org = url.split("huggingface.co/").nth(1).and_then(|p| p.split('/').next());
    let known: &[&str] = match maker {
        "xai" => &["x.ai"],
        "subquadratic" => &["subq.ai"],
        "zhipuai" => &["z.ai", "zai-org"],
        "alibaba" => &["qwen.ai", "alibabacloud.com", "qwen"],
        "moonshotai" => &["kimi.com", "moonshot.ai"],
        "google" => &["blog.google", "deepmind.google", "google.com", "google.dev"],
        "deepseek" => &["deepseek.com"],
        _ => &[],
    };
    let at = |d: &str| h == d || h.ends_with(&format!(".{d}"));
    known.iter().any(|d| at(d) || org.is_some_and(|o| o.eq_ignore_ascii_case(d)))
        || org.is_some_and(|o| o.to_lowercase().starts_with(maker)) // "deepseek-ai", "XiaomiMiMo"
        || h.split('.').any(|part| part == maker)
}

fn merge_vendor_benchmarks(root: &Value, rows: &mut BTreeMap<String, ModelRow>) {
    let Some(models) = root.as_object() else {
        return;
    };
    let mut by_id: BTreeMap<String, (&str, &Value)> = BTreeMap::new();
    for (id, m) in models {
        if let Some(b) = m.get("benchmarks") {
            by_id.insert(canonical_id(id), (id.split('/').next().unwrap_or(""), b));
        }
    }
    for row in rows.values_mut() {
        let Some((maker, list)) = by_id
            .get(&canonical_id(&row.id))
            .and_then(|(maker, b)| Some((*maker, b.as_array()?)))
        else {
            continue;
        };
        for b in list {
            let text = |k: &str| b.get(k).and_then(|v| v.as_str());
            let (Some(name), Some(score)) = (text("name"), b.get("score").and_then(|v| v.as_f64()))
            else {
                continue;
            };
            let url = text("source").unwrap_or("models.dev").to_string();
            let name = [Some(name), text("dataset"), text("version")]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
                .join(" ");
            row.benchmarks.push(Benchmark {
                name,
                score: fmt_num(score),
                by: host(&url),
                own: is_makers_page(maker, &url),
                detail: text("variant").map(String::from),
                source: url,
                read: text("date").unwrap_or("unknown").to_string(),
            });
        }
    }
}

fn host(url: &str) -> String {
    let h = url.split("://").nth(1).unwrap_or(url);
    h.split('/')
        .next()
        .unwrap_or(h)
        .trim_start_matches("www.")
        .to_string()
}

// ---------- merge: curated facts ----------
fn merge_curated_models(
    curated: &Facts,
    q: &Query,
    today: i64,
    rows: &mut BTreeMap<String, ModelRow>,
) {
    for c in &curated.models {
        let id = canonical_id(&c.id);
        if !q.curated_ids.contains(&id) {
            continue;
        }
        // --all can hold several rows for one model; all of them get the facts.
        let mut keys: Vec<String> = rows
            .iter()
            .filter(|(_, r)| canonical_id(&r.id) == id)
            .map(|(k, _)| k.clone())
            .collect();
        if keys.is_empty() {
            let sold = c.price_in.is_some();
            if !sold {
                continue; // a note on a catalogue row, and the catalogue did not answer
            }
            rows.insert(
                id.clone(),
                ModelRow {
                    id: c.id.clone(),
                    md_provider_rank: FIRST_PARTY.len(),
                    ..Default::default()
                },
            );
            keys.push(id);
        }
        for k in keys {
            let row = rows.get_mut(&k).expect("key just listed");
            row.decision |= c.kind == "decision";
            if row.display_name.is_empty() {
                row.display_name = c.name.clone();
            } else if !norm(&row.display_name).contains(&norm(&c.name)) {
                push_new(&mut row.aliases, c.name.clone());
            }
            if row.context.is_none() {
                row.context = c.context;
            }
            row.context_note = c.context_note.clone();
            if row.modalities_in.is_empty() {
                row.modalities_in = c.input.clone();
            }
            if row.release_date.is_none() {
                row.release_date = c.released.clone();
            }
            if row.price_source.is_empty() && c.price_in.is_some() {
                row.price_in = c.price_in;
                row.price_out = c.price_out;
                row.price_cache_read = c.price_cache_read;
                row.price_source = host(&c.source.url);
            }
            let promo = c.promo.as_ref().filter(|p| facts::promo_active(p, today));
            if row.price_note.is_none() {
                row.price_note = promo.and_then(|p| p.note.clone()).or_else(|| c.price_note.clone());
            }
            row.promo = promo.cloned();
            if let Some(e) = &c.endpoint {
                // the vendor's own endpoint goes before a gateway's
                if !row.endpoints.contains(e) {
                    row.endpoints.insert(0, e.clone());
                }
            }
            for a in &c.also {
                push_new(&mut row.aliases, shown_id(a));
            }
            row.retired = c.retired.clone();
            if let Some(s) = &c.status {
                // the maker's word replaces a catalogue's ("beta")
                row.status.retain(|x| x.contains(' '));
                row.status.insert(0, s.clone());
            }
            row.vendor_page = Some((c.source.url.clone(), c.source.read.clone()));
        }
    }
}

fn attach_curated_facts(curated: &Facts, rows: &mut BTreeMap<String, ModelRow>) {
    for row in rows.values_mut() {
        let id = canonical_id(&row.id);
        for f in &curated.facts {
            if !f.models.iter().any(|m| canonical_id(m) == id) {
                continue;
            }
            let (source, read) = (f.source.url.clone(), f.source.read.clone());
            match (f.kind.as_str(), &f.text, &f.name, &f.score, &f.by) {
                ("limit", Some(text), ..) => row.limits.push(Limit {
                    text: text.clone(),
                    source,
                    read,
                }),
                ("benchmark", _, Some(name), Some(score), Some(by)) => {
                    row.benchmarks.push(Benchmark {
                        name: name.clone(),
                        score: score.clone(),
                        by: by.clone(),
                        own: false,
                        detail: f.note.clone(),
                        source,
                        read,
                    })
                }
                ("test", Some(text), ..) => row.own_tests.push(OwnTest {
                    text: text.clone(),
                    on: f.on.clone(),
                    source,
                    date: read,
                }),
                ("unknown", Some(text), ..) => row.unknown = Some(text.clone()),
                _ => {} // facts.rs pins every entry's shape in a test
            }
        }
    }
}

// ---------- merge: Artificial Analysis (opt-in) ----------
// The list comes 200 to a page.
async fn fetch_aa(client: &reqwest::Client, key: &str) -> Result<Value, String> {
    let mut first = fetch_json(client, AA_URL, Some(key)).await?;
    let pages = first
        .get("pagination")
        .and_then(|p| p.get("total_pages"))
        .and_then(as_u64)
        .unwrap_or(1)
        .min(5);
    for page in 2..=pages {
        let more = fetch_json(client, &format!("{AA_URL}?page={page}"), Some(key)).await?;
        if let (Some(a), Some(b)) = (
            first.get_mut("data").and_then(|d| d.as_array_mut()),
            more.get("data").and_then(|d| d.as_array()),
        ) {
            a.extend(b.iter().cloned());
        }
    }
    Ok(first)
}

// Speed moved to `performance_v3` on 2026-12-10; the old fields return null.
fn aa_speed(m: &Value, v3: &str, old: &str) -> Option<f64> {
    let at = |block: &str, k: &str| m.get(block).and_then(|b| b.get(k)).and_then(as_f64_or_str);
    at("performance_v3", v3).or_else(|| at("performance", old))
}

fn set_aa(row: &mut ModelRow, tps: Option<f64>, ttft: Option<f64>, intel: Option<f64>) {
    row.tokens_per_sec = tps;
    row.ttft = ttft;
    row.intelligence = intel;
    let name = "Intelligence Index";
    if let (Some(i), false) = (intel, row.benchmarks.iter().any(|b| b.name == name)) {
        row.benchmarks.push(Benchmark {
            name: name.into(),
            score: fmt_num(i),
            by: "Artificial Analysis".into(),
            own: false,
            detail: None,
            source: "Artificial Analysis".into(),
            read: LIVE.into(),
        });
    }
}

fn merge_aa(root: &Value, needle: &str, rows: &mut BTreeMap<String, ModelRow>) {
    // AA free endpoint returns { "data": [ {...} ] } (or a bare array on some tiers).
    let arr = root
        .get("data")
        .and_then(|d| d.as_array())
        .cloned()
        .or_else(|| root.as_array().cloned())
        .unwrap_or_default();
    for m in &arr {
        let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let slug = m.get("slug").and_then(|v| v.as_str()).unwrap_or("");
        let id = m.get("id").and_then(|v| v.as_str()).unwrap_or("");
        if !(matches(name, needle) || matches(slug, needle) || matches(id, needle)) {
            continue;
        }
        // Attach stats to any already-known row whose id/name matches this AA entry.
        let tps = aa_speed(
            m,
            "mean_output_tokens_per_second",
            "median_output_tokens_per_second",
        );
        let ttft = aa_speed(
            m,
            "mean_time_to_first_token_seconds",
            "median_time_to_first_token_seconds",
        );
        let intel = m
            .get("evaluations")
            .and_then(|e| e.get("artificial_analysis_intelligence_index"))
            .and_then(as_f64_or_str)
            .or_else(|| {
                m.get("artificial_analysis_intelligence_index")
                    .and_then(as_f64_or_str)
            });

        let mut attached = false;
        for row in rows.values_mut() {
            if matches(&row.id, &norm(name))
                || matches(name, &norm(&row.id))
                || (!slug.is_empty() && matches(&row.id, &norm(slug)))
            {
                set_aa(row, tps, ttft, intel);
                attached = true;
            }
        }
        if !attached {
            // Own row so the stats aren't lost.
            let key = format!("aa:{}", slug.to_lowercase());
            let row = rows.entry(key).or_default();
            if row.id.is_empty() {
                row.id = if !slug.is_empty() {
                    slug.to_string()
                } else {
                    name.to_string()
                };
            }
            if row.display_name.is_empty() {
                row.display_name = name.to_string();
            }
            set_aa(row, tps, ttft, intel);
        }
    }
}

// ---------- output ----------
fn fmt_price(p: Option<f64>) -> String {
    match p {
        Some(v) => {
            // trim trailing zeros for readability
            let s = format!("{:.4}", v);
            let s = s.trim_end_matches('0').trim_end_matches('.').to_string();
            format!("${s}")
        }
        None => "n/a".to_string(),
    }
}
fn fmt_ctx(c: Option<u64>) -> String {
    match c {
        // 1,050,000 is 1.05M; 1,048,576 is the round binary million vendors call 1M
        Some(v) if v >= 1_000_000 && v % 1_048_576 == 0 => format!("{}M", v / 1_048_576),
        Some(v) if v >= 1_000_000 => format!("{}M", fmt_num(v as f64 / 1e6)),
        Some(v) if v >= 1_000 => format!("{}k", v / 1_000),
        Some(v) => v.to_string(),
        None => "n/a".to_string(),
    }
}
fn print_json(list: &[ModelRow], errors: &[String], aa_enabled: bool) {
    let arr: Vec<Value> = list
        .iter()
        .map(|r| {
            serde_json::json!({
                "id": r.id,
                "display_name": r.display_name,
                "availability": {
                    "models_dev": r.on_models_dev,
                    "openrouter": r.on_openrouter,
                    "models_dev_provider": r.md_provider,
                    "models_dev_provider_count": r.md_provider_count,
                },
                "context": r.context,
                "context_note": r.context_note,
                "max_output": r.max_output,
                "pricing_per_million_usd": {
                    "input": r.price_in,
                    "output": r.price_out,
                    "cache_read": r.price_cache_read,
                    "cache_write": r.price_cache_write,
                    "source": r.price_source,
                    "varies_by_routed_model": r.price_varies,
                    "promotion": r.promo.as_ref().map(|p| serde_json::json!({"text": p.text, "until": p.until})),
                    "note": r.price_note,
                },
                "kind": if r.decision { "decision" } else { "llm" },
                "endpoints": r.endpoints,
                "also_called": r.aliases,
                "replaces_retired": r.retired,
                "status": r.status,
                "vendor_page": r.vendor_page.as_ref().map(|(url, read)| serde_json::json!({"url": url, "read": read})),
                "benchmarks": r.benchmarks.iter().map(|b| serde_json::json!({
                    "name": b.name, "score": b.score, "by": b.by, "own_result": b.own, "detail": b.detail,
                    "source": b.source, "read": b.read,
                })).collect::<Vec<_>>(),
                "limits": r.limits.iter().map(|l| serde_json::json!({
                    "text": l.text, "source": l.source, "read": l.read,
                })).collect::<Vec<_>>(),
                "not_known": r.unknown,
                "own_tests": r.own_tests.iter().map(|t| serde_json::json!({
                    "text": t.text, "on": t.on, "source": t.source, "date": t.date,
                })).collect::<Vec<_>>(),
                "capabilities": {
                    "reasoning": r.reasoning,
                    "tool_call": r.tool_call,
                    "input_modalities": r.modalities_in,
                    "release_date": r.release_date,
                },
                "stats": {
                    "tokens_per_sec": r.tokens_per_sec,
                    "ttft_seconds": r.ttft,
                    "intelligence_index": r.intelligence,
                }
            })
        })
        .collect();
    let out = serde_json::json!({
        "query_matched": list.len(),
        "aa_enabled": aa_enabled,
        "source_errors": errors,
        "models": arr,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reseller_prefix_folds_into_the_canonical_id() {
        assert_eq!(canonical_id("databricks-gemini-3-5-flash"), "gemini-3-5-flash");
        assert_eq!(canonical_id("google/gemini-3.5-flash"), "gemini-3-5-flash");
    }

    #[test]
    fn the_queried_model_sorts_before_lookalikes_and_resellers() {
        let needle = norm("gemini-3.5-flash");
        let row = |id: &str, rank: usize| ModelRow {
            id: id.to_string(),
            md_provider_rank: rank,
            ..Default::default()
        };
        let mut v = vec![
            row("aihubmix-gemini-3-5-flash", usize::MAX),
            row("gemini-3-5-flash-lite", 2),
            row("gemini-3-5-flash", 2),
        ];
        v.sort_by_key(|r| r.sort_key(&needle));
        let ids: Vec<&str> = v.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["gemini-3-5-flash", "gemini-3-5-flash-lite", "aihubmix-gemini-3-5-flash"]
        );
    }

    #[test]
    fn a_reseller_only_key_folds_into_the_first_party_preview_row() {
        let mut rows: BTreeMap<String, ModelRow> = BTreeMap::new();
        rows.insert("gemini-3-1-pro".into(), ModelRow { md_provider_rank: usize::MAX, md_provider_count: 3, ..Default::default() });
        rows.insert("gemini-3-1-pro-preview".into(), ModelRow { md_provider_rank: 2, md_provider_count: 1, ..Default::default() });
        fold_preview_twins(&mut rows);
        assert!(!rows.contains_key("gemini-3-1-pro"));
        assert_eq!(rows["gemini-3-1-pro-preview"].md_provider_count, 4);
        // the query "gemini-3.1-pro" still counts the preview row as the exact hit
        let needle = norm("gemini-3.1-pro");
        let row = ModelRow { id: "gemini-3-1-pro-preview".into(), md_provider_rank: 2, ..Default::default() };
        assert!(!row.sort_key(&needle).0);
    }

    #[test]
    fn an_openrouter_preview_id_attaches_to_the_suffixless_row() {
        let mut rows: BTreeMap<String, ModelRow> = BTreeMap::new();
        rows.insert("gemini-3-1-pro".into(), ModelRow::default());
        assert_eq!(attach_key("gemini-3-1-pro-preview".into(), false, &rows), "gemini-3-1-pro");
        // a preview that models.dev also lists stays its own row
        rows.insert("gemini-3-flash-preview".into(), ModelRow::default());
        assert_eq!(attach_key("gemini-3-flash-preview".into(), false, &rows), "gemini-3-flash-preview");
        // --all keeps every raw id apart
        assert_eq!(attach_key("gemini-3-1-pro-preview".into(), true, &rows), "gemini-3-1-pro-preview");
    }

    // ---------- real rows, copied 2026-12-12 from the live catalogues ----------
    fn fixture(name: &str) -> Value {
        let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn lookup_on(query: &str, today: &str, all: bool) -> BTreeMap<String, ModelRow> {
        let needle = norm(query);
        let curated = facts::load();
        let q = Query::new(&needle, &curated);
        let mut rows = BTreeMap::new();
        merge_models_dev(&fixture("models_dev_api.json"), &q, all, &mut rows);
        merge_openrouter(&fixture("openrouter_models.json"), &q, all, &mut rows);
        let today = facts::day_number(today).unwrap();
        merge_curated_models(&curated, &q, today, &mut rows);
        merge_vendor_benchmarks(&fixture("models_dev_models.json"), &mut rows);
        attach_curated_facts(&curated, &mut rows);
        rows
    }
    fn lookup(query: &str) -> BTreeMap<String, ModelRow> {
        lookup_on(query, "2026-12-12", false)
    }
    fn has_limit(r: &ModelRow, part: &str) -> bool {
        r.limits.iter().any(|l| l.text.contains(part))
    }

    #[test]
    fn a_routers_minus_one_is_a_varying_price_not_a_million_dollars() {
        let rows = lookup("jev-router");
        let r = &rows["jev-router"];
        assert!(r.price_varies);
        assert_eq!((r.price_in, r.price_out), (None, None));
        assert!(!r.decision, "the router returns text");
    }

    #[test]
    fn jev_is_a_decision_model_with_price_endpoint_index_and_limits() {
        let rows = lookup("jev");
        let r = &rows["jev-1-14"];
        assert!(r.decision);
        assert_eq!((r.price_in, r.price_out), (Some(0.042), Some(0.0)));
        assert_eq!(r.modalities_in, ["text", "image"]);
        assert_eq!(
            r.endpoints,
            [
                "POST https://api.typesafe.ai/v1/systemone",
                "POST https://openrouter.ai/api/alpha/decisions"
            ]
        );
        assert_eq!(r.aliases, ["jev-latest"]);
        assert!(!rows.contains_key("jev-latest"), "the alias folds into its target");
        assert_eq!(r.benchmarks[0].name, "Decision Index");
        assert_eq!(r.benchmarks[0].score, "66");
        assert!(has_limit(r, "64k tokens a request"));
    }

    #[test]
    fn a_decision_model_no_catalogue_lists_is_answered_from_its_vendors_page() {
        let rows = lookup("snap");
        assert_eq!(rows.len(), 1);
        let r = rows.values().next().unwrap();
        assert_eq!(r.id, "subq-snap-1.3");
        assert!(!r.on_openrouter && !r.on_models_dev && r.decision);
        assert_eq!((r.context, r.price_in), (Some(384_000), Some(0.04)));
        assert_eq!(r.price_source, "docs.subq.ai");
        assert_eq!(r.vendor_page.as_ref().unwrap().1, "2026-12-21");
        assert_eq!(r.promo.as_ref().map(|p| p.until.as_str()), Some("2026-12-27"));
        // a retired name finds the model that answers for it now
        assert_eq!(lookup("subq-snap-1.2").values().next().unwrap().id, "subq-snap-1.3");
        // and the promotion is over the day after it ends
        let later = lookup_on("snap", "2026-12-28", false);
        let r = later.values().next().unwrap();
        assert!(r.promo.is_none());
        // and the remark about the discounted images goes with it
        assert_eq!(r.price_note.as_deref(), Some("images $0.08 per M tokens"));
    }

    #[test]
    fn a_resellers_promo_row_does_not_replace_the_vendors_price() {
        // kilo and vercel list Savant at $0; SubQ's own row says $0.10 / $0.50
        let rows = lookup("savant");
        let r = &rows["subq-savant-1-4"];
        assert_eq!(r.md_provider, "subq");
        assert_eq!((r.price_in, r.price_out), (Some(0.1), Some(0.5)));
        assert_eq!(r.promo.as_ref().map(|p| p.until.as_str()), Some("2026-12-27"));
        assert_eq!(r.status, ["preview"], "the maker's word, not the catalogue's \"beta\"");
        assert!(!r.decision);
    }

    // what the answer is built from when both catalogues fail
    fn without_catalogues(query: &str, today: &str) -> BTreeMap<String, ModelRow> {
        let needle = norm(query);
        let curated = facts::load();
        let mut rows = BTreeMap::new();
        let day = facts::day_number(today).unwrap();
        merge_curated_models(&curated, &Query::new(&needle, &curated), day, &mut rows);
        attach_curated_facts(&curated, &mut rows);
        rows
    }

    #[test]
    fn savant_is_answered_from_its_vendors_pages_when_no_catalogue_answers() {
        let rows = without_catalogues("savant", "2026-12-21");
        let r = &rows["subq-savant-1-4"];
        assert_eq!(
            (r.context, r.price_in, r.price_out, r.price_cache_read),
            (Some(4_000_000), Some(0.1), Some(0.5), Some(0.01))
        );
        assert_eq!(r.price_source, "docs.subq.ai");
        // the half price runs through 27 December and is silent after it
        let shown = view::render(r, facts::day_number("2026-12-21").unwrap(), &Style { on: false });
        // the line wraps, so read it with its line breaks folded
        let shown = shown.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            shown.contains("half price, $0.05 in / $0.25 out per M tokens, cached $0.005 until 27 Dec, then $0.10 in / $0.50 out per M tokens, cached $0.01"),
            "{shown}"
        );
        let after = without_catalogues("savant", "2026-12-28");
        let later = view::render(&after["subq-savant-1-4"], facts::day_number("2026-12-28").unwrap(), &Style { on: false });
        assert!(!later.contains("half price"), "{later}");
        assert_eq!(r.status, ["preview"]);
        assert_eq!(r.modalities_in, ["text", "image"]);
        assert!(has_limit(r, "temperature 1 only"));
        assert!(has_limit(r, "250 requests"));
        assert_eq!(without_catalogues("subq-1p2-medium", "2026-12-21").len(), 1);
    }

    #[test]
    fn a_catalogue_that_did_not_answer_is_not_said_to_lack_the_model() {
        let day = facts::day_number("2026-12-20").unwrap();
        let listing = |silent: &[&'static str]| {
            let mut r = without_catalogues("savant", "2026-12-20")["subq-savant-1-4"].clone();
            r.silent = silent.to_vec();
            view::render(&r, day, &Style { on: false })
        };
        let one = listing(&["models.dev"]);
        assert!(one.contains("  not on OpenRouter, models.dev did not answer\n"), "{one}");
        let both = listing(&["models.dev", "OpenRouter"]);
        assert!(both.contains("  models.dev and OpenRouter did not answer\n"), "{both}");
        assert!(!both.contains("not on"), "{both}");
        let none = listing(&[]);
        assert!(none.contains("not on OpenRouter or models.dev, only the vendor's own API"), "{none}");
    }

    #[test]
    fn a_maker_models_dev_names_outranks_resellers() {
        let kimi = serde_json::json!({"canonical_model_id": "moonshotai/kimi-k3"});
        assert_eq!(provider_rank("moonshotai", &kimi), FIRST_PARTY.len());
        assert_eq!(provider_rank("302ai", &kimi), usize::MAX);
    }

    #[test]
    fn a_curated_name_finds_the_catalogue_row_it_belongs_to() {
        let rows = lookup("Bison 31B");
        let r = &rows["bison-1"];
        assert_eq!(r.price_in, Some(0.1)); // OpenRouter's
        assert!(r.benchmarks.iter().any(|b| b.score == "76"));
    }

    #[test]
    fn zero_context_is_unknown_and_free_variants_say_so() {
        assert_eq!(lookup("span-01")["span-01"].context, None);
        let rows = lookup("decider-v1.3");
        let r = &rows["pplx-decider-v1-3"];
        assert_eq!(r.price_in, Some(0.0));
        assert!(r.price_note.as_ref().unwrap().contains(":free"));
    }

    #[test]
    fn a_retirement_date_is_shown() {
        assert_eq!(lookup("drex-v2.0")["drex-v2-0"].status, ["leaves OpenRouter 2026-12-15"]);
    }

    #[test]
    fn an_llm_carries_independent_and_vendor_benchmarks_with_dates() {
        let rows = lookup("opus-5.5");
        let r = &rows["claude-opus-5-5"];
        let find = |n: &str| r.benchmarks.iter().find(|b| b.name == n).unwrap();
        let aa = find("Intelligence Index");
        assert_eq!((aa.score.as_str(), aa.read.as_str()), ("59", LIVE));
        let tb = find("Terminal-Bench 4.0");
        assert_eq!((tb.score.as_str(), tb.by.as_str()), ("66.4", "anthropic.com"));
        assert_eq!(tb.read, "2026-09-22");
        // an index the source leaves null is absent, never zero
        assert!(r.benchmarks.iter().all(|b| b.name != "Decision Index"));
        assert!(has_limit(r, "Reasoning can't be turned off"));
        assert!(has_limit(r, "progress report"));
    }

    #[test]
    fn the_price_step_for_long_prompts_is_a_limit() {
        let rows = lookup("gpt-6.1-sol");
        let r = &rows["gpt-6-1-sol"];
        assert!(has_limit(r, "Costs more above 272k input tokens: $4 in / $15 out"));
        assert!(has_limit(r, "At most 922k of the 1.05M context"));
    }

    #[test]
    fn a_batch_variant_does_not_set_the_ordinary_price() {
        // OpenRouter alone, so models.dev can't cover for it
        let needle = norm("opus-5.5");
        let curated = facts::load();
        let mut rows = BTreeMap::new();
        merge_openrouter(
            &fixture("openrouter_models.json"),
            &Query::new(&needle, &curated),
            false,
            &mut rows,
        );
        assert_eq!(rows["claude-opus-5-5"].price_in, Some(4.0));
        assert_eq!(rows["claude-opus-5-5"].price_note, None);
    }

    #[test]
    fn speed_is_read_from_the_fields_that_still_carry_it() {
        // the example response in Artificial Analysis's own API specification
        let mut rows = BTreeMap::new();
        merge_aa(&fixture("aa_free_spec_example.json"), &norm("glm-5.3"), &mut rows);
        let r = rows.values().next().unwrap();
        assert_eq!((r.tokens_per_sec, r.ttft), (Some(62.0), Some(3.45)));
        assert_eq!(r.intelligence, Some(32.0));
    }

    #[test]
    fn every_curated_fact_names_a_curated_model_or_a_catalogue_style_id() {
        // a typo in `models` would make the fact silently unreachable
        let curated = facts::load();
        let known: BTreeSet<String> =
            curated.models.iter().map(|m| canonical_id(&m.id)).collect();
        for f in &curated.facts {
            for m in &f.models {
                let id = canonical_id(m);
                let vendor_id = ["claude-", "gpt-", "gemini-", "o3"].iter().any(|p| id.starts_with(p));
                assert!(known.contains(&id) || vendor_id, "{m}");
            }
        }
    }

    // ---------- the text answer, as approved ----------
    fn text(query: &str, id: &str, today: &str) -> String {
        let rows = lookup_on(query, today, false);
        let r = rows.values().find(|r| r.id == id).expect(id);
        let plain = Style { on: false };
        view::render(r, facts::day_number(today).unwrap(), &plain)
    }

    #[test]
    fn a_decision_model_answer_reads_like_this() {
        assert_eq!(
            text("snap", "subq-snap-1.3", "2026-12-12"),
            "\
subq-snap-1.3   decision model, released 7 Dec 2026
  half price, $0.02 per M tokens in, output free until 27
    Dec, then $0.04 per M tokens in, output free                docs.subq.ai, read 21 Dec
  images $0.08 per M tokens, $0.04 at half price
  reads 384k tokens, text and images
  POST https://api.subq.ai/v1/systemone
  not on OpenRouter or models.dev, only the vendor's own API
  also called subq-snap-latest; replaces subq-snap-1.2,
    subq-snap-1.1, subq-snap-preview
  benchmarks
    77    Decision Index v2.1, first of 29 decision models      Artificial Analysis, read 12 Dec
  limits
    Skips hard questions: answers 22% of Humanity's Last
      Exam's multiple-choice questions, 2% of them all right    Artificial Analysis, read 12 Dec
    At most 16 images, 256 questions and 2,500 options per
      choice in one request                                     docs.subq.ai, read 12 Dec
    Takes no files, only text and images                        docs.subq.ai, read 21 Dec
    Keeps what you send up to 60 days unless zero retention
      is on                                                     docs.subq.ai, read 12 Dec
    Not known: SubQ publishes no list of weak spots
"
        );
    }

    #[test]
    fn an_llm_answer_reads_like_this() {
        assert_eq!(
            text("opus-5.5", "claude-opus-5-5", "2026-12-12"),
            "\
claude-opus-5-5   LLM, released 22 Sep 2026
  $4 in / $20 out per M tokens, cached $0.20 ($5 to write)      models.dev, today
  reads 1M tokens, text, images and PDF; writes up to 128k;
    reasons; calls tools
  sold by anthropic, and on OpenRouter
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
"
        );
    }

    #[test]
    fn a_fact_that_missed_the_monthly_check_shows_its_age() {
        // read 2026-12-12; 45 days is the limit
        let on_time = text("snap", "subq-snap-1.3", "2027-01-26");
        assert!(on_time.contains("read 12 Dec\n"), "{on_time}");
        let late = text("snap", "subq-snap-1.3", "2027-01-27");
        assert!(late.contains("docs.subq.ai, read 12 Dec, 46 days ago"), "{late}");
        assert!(!late.contains("half price"));
    }

    #[test]
    fn own_tests_stand_between_the_benchmarks_and_the_limits() {
        let mut curated = facts::load();
        facts::add_own(
            &mut curated,
            r#"{"facts":[
              {"models":["subq-snap-1.3"],"kind":"test","on":"Snap 1.2","text":"Sorts 9 of 10 tickets right (Jev 8)",
               "source":{"url":"~/notes/tickets.md","read":"2026-11-23"}},
              {"models":["subq-snap-1.3"],"kind":"test","text":"Answers in 0.5 s",
               "source":{"url":"~/notes/tickets.md","read":"2026-12-10"}}]}"#,
        )
        .unwrap();
        let needle = norm("snap");
        let today = facts::day_number("2026-12-12").unwrap();
        let mut rows = BTreeMap::new();
        merge_curated_models(&curated, &Query::new(&needle, &curated), today, &mut rows);
        attach_curated_facts(&curated, &mut rows);
        let t = view::render(rows.values().next().unwrap(), today, &Style { on: false });
        assert!(
            t.contains(
                "\
  own tests
    Sorts 9 of 10 tickets right (Jev 8)                         on Snap 1.2, 23 Nov
    Answers in 0.5 s                                            10 Dec
  limits
"
            ),
            "{t}"
        );
        // without such a file the section is not there at all
        assert!(!text("snap", "subq-snap-1.3", "2026-12-12").contains("own tests"));
    }

    #[test]
    fn nothing_known_is_said_out_loud() {
        let t = text("bison-1", "bison-1", "2026-12-12");
        assert!(t.contains("Not known: no weak spots on file for this model"), "{t}");
        assert!(text("span-01", "span-01", "2026-12-12").contains("context size not known"));
        assert!(text("span-01", "span-01", "2026-12-12").contains("benchmarks: none on file"));
        assert!(text("solon", "solon-1.0", "2026-12-12").contains("endpoint not known"));
    }

    #[test]
    fn a_model_on_its_way_out_says_so_and_a_retired_name_finds_its_successor() {
        let t = text("drex-v2.0", "drex-v2.0", "2026-12-12");
        assert!(t.contains("leaves OpenRouter 15 Dec 2026"), "{t}");
        assert!(t.contains("Retired at Nace.AI"), "{t}");
        // once the catalogue drops it, the name leads to the model that answers
        let curated = facts::load();
        let needle = norm("Drex 2.0");
        let mut rows = BTreeMap::new();
        merge_curated_models(&curated, &Query::new(&needle, &curated), 0, &mut rows);
        let ids: Vec<&str> = rows.values().map(|r| r.id.as_str()).collect();
        assert_eq!(ids, ["drex-max-v1.2"]);
        // a switched-off model is listed by the catalogues as if it were for sale
        let off = facts::load();
        let nano = off.facts.iter().find(|f| f.models == ["gpt-5-nano"]).unwrap();
        assert!(nano.text.as_ref().unwrap().starts_with("Switched off at OpenAI"));
    }

    #[test]
    fn a_result_is_the_makers_own_only_on_the_makers_page() {
        // addresses as models.dev gives them
        let hf = "https://huggingface.co";
        assert!(is_makers_page("anthropic", "https://www.anthropic.com/claude-opus-5-5"));
        assert!(!is_makers_page("anthropic", "https://openai.com/index/introducing-gpt-5-5/"));
        assert!(!is_makers_page("openai", "https://labs.scale.com/leaderboard/swe_bench_pro_public"));
        assert!(is_makers_page("xai", "https://x.ai/news/grok-4-7"));
        // models.dev names SubQ "subquadratic"; its pages are on subq.ai
        assert!(is_makers_page("subquadratic", "https://subq.ai/introducing-subq-savant"));
        assert!(is_makers_page("google", "https://deepmind.google/models/model-cards/gemini-3-7-flash/"));
        assert!(is_makers_page("zhipuai", &format!("{hf}/zai-org/GLM-4.7")));
        assert!(is_makers_page("alibaba", &format!("{hf}/Qwen/Qwen3.6-35B-A3B")));
        assert!(is_makers_page("xiaomi", &format!("{hf}/XiaomiMiMo/MiMo-V2.5")));
        assert!(!is_makers_page("deepseek", &format!("{hf}/Qwen/Qwen3.6-35B-A3B")));
    }

    #[test]
    fn an_id_is_shown_as_a_call_needs_it() {
        assert_eq!(shown_id("typesafe/jev-1.14"), "jev-1.14");
        assert_eq!(shown_id("perplexity/pplx-decider-v1.3:free"), "pplx-decider-v1.3");
        assert_eq!(shown_id("databricks-gemini-3-5-flash"), "gemini-3-5-flash");
    }
}
