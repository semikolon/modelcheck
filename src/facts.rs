//! Facts no catalogue publishes: decision models only their vendor lists, the
//! limits vendors document, and benchmark results quoted from the page that
//! reports them. They live in `data/facts.json`, compiled into the binary.
//!
//! Every fact carries the page it came from, the day that page was read and,
//! where the site allows automated reading, the sentence that carries it, so
//! `modelcheck --check-facts` can tell which ones the page no longer says.

use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const FACTS_JSON: &str = include_str!("../data/facts.json");
/// The check is monthly; a fact older than this has missed one.
pub const STALE_DAYS: i64 = 45;

#[derive(Deserialize, Clone, Debug)]
pub struct Source {
    pub url: String,
    pub read: String,
    /// The sentence that carries the fact, looked for by `--check-facts`.
    pub quote: Option<String>,
    /// Why a person has to read this one, where there is no quote.
    pub by_hand: Option<String>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Promo {
    pub text: String,
    pub until: String,
    /// The page that announces it, checked like every other source: a
    /// promotion that runs out or gets extended is a fact that goes stale.
    pub source: Option<Source>,
    /// Stands in for the model's price note while the promotion runs, so a
    /// remark about the discounted price goes with it.
    pub note: Option<String>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct CuratedModel {
    pub id: String,
    pub name: String,
    pub vendor: String,
    /// Names that point at this model today.
    #[serde(default)]
    pub also: Vec<String>,
    /// Retired names the vendor now answers with this model.
    #[serde(default)]
    pub retired: Vec<String>,
    pub kind: String,
    /// The maker's word for the release stage ("preview").
    pub status: Option<String>,
    pub context: Option<u64>,
    pub context_note: Option<String>,
    #[serde(default)]
    pub input: Vec<String>,
    pub price_in: Option<f64>,
    pub price_out: Option<f64>,
    pub price_cache_read: Option<f64>,
    pub price_note: Option<String>,
    pub promo: Option<Promo>,
    pub endpoint: Option<String>,
    pub released: Option<String>,
    pub source: Source,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Fact {
    pub models: Vec<String>,
    /// "limit", "unknown" or "benchmark"; "test" only in someone's own file.
    pub kind: String,
    /// The version a test ran on, where the model has moved on since.
    pub on: Option<String>,
    pub text: Option<String>,
    pub name: Option<String>,
    pub score: Option<String>,
    pub by: Option<String>,
    pub note: Option<String>,
    pub source: Source,
}

#[derive(Deserialize, Debug)]
pub struct Facts {
    #[serde(default)]
    pub models: Vec<CuratedModel>,
    #[serde(default)]
    pub facts: Vec<Fact>,
}

/// The facts compiled in, and nothing else.
pub fn load() -> Facts {
    serde_json::from_str(FACTS_JSON).expect("data/facts.json is valid (pinned by a test)")
}

fn home(path: &str) -> PathBuf {
    match (path.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(h)) => PathBuf::from(h).join(rest),
        _ => PathBuf::from(path),
    }
}

/// The compiled-in facts and the user's own, from `MODELCHECK_FACTS` or
/// `~/.config/modelcheck/facts.json`. No such file is the ordinary case; one
/// that can't be read is said out loud and leaves the rest of the answer whole.
pub fn load_with_own() -> (Facts, Option<String>) {
    let given = std::env::var("MODELCHECK_FACTS").ok().filter(|p| !p.is_empty());
    let shown = given.clone().unwrap_or("~/.config/modelcheck/facts.json".into());
    let mut all = load();
    let text = match std::fs::read_to_string(home(&shown)) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && given.is_none() => return (all, None),
        Err(e) => return (all, Some(format!("own facts {shown}: {e}"))),
    };
    match add_own(&mut all, &text) {
        Ok(()) => (all, None),
        Err(e) => (all, Some(format!("own facts {shown}: {e}"))),
    }
}

pub fn add_own(all: &mut Facts, text: &str) -> Result<(), String> {
    let own: Facts = serde_json::from_str(text).map_err(|e| e.to_string())?;
    if let Some(f) = own.facts.iter().find(|f| f.kind == "test" && f.text.is_none()) {
        return Err(format!("a test of {} has no text", f.models.join(", ")));
    }
    all.models.extend(own.models);
    all.facts.extend(own.facts);
    Ok(())
}

// ---------- dates (ISO strings, no date crate needed) ----------
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

pub fn day_number(iso: &str) -> Option<i64> {
    let mut p = iso.splitn(3, '-').map(|x| x.parse::<i64>().ok());
    let (y, m, d) = (p.next()??, p.next()??, p.next()??);
    ((1..=12).contains(&m) && (1..=31).contains(&d)).then(|| days_from_civil(y, m, d))
}

pub fn today() -> i64 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    secs / 86_400
}

pub fn age_days(read: &str, today: i64) -> Option<i64> {
    day_number(read).map(|d| today - d)
}

/// A promotion counts through its last day and is silent afterwards.
pub fn promo_active(p: &Promo, today: i64) -> bool {
    day_number(&p.until).is_some_and(|d| today <= d)
}

// ---------- the monthly check ----------
/// What a page's markup adds around a sentence and no reader sees: the `>` that
/// starts each line of a quoted block, and the `<a id="…"></a>` anchors some
/// pages put in front of a table's first cell.
fn without_page_marks(s: &str) -> String {
    let mut lines = String::with_capacity(s.len());
    for line in s.lines() {
        let mut l = line.trim_start();
        while let Some(r) = l.strip_prefix('>') {
            l = r.trim_start();
        }
        lines.push_str(l);
        lines.push('\n');
    }
    let mut out = String::with_capacity(lines.len());
    let mut rest = lines.as_str();
    while let Some(open) = rest.find("<a id=\"") {
        out.push_str(&rest[..open]);
        match rest[open..].find('>') {
            Some(end) => rest = &rest[open + end + 1..],
            None => {
                rest = &rest[open..];
                break;
            }
        }
    }
    out.push_str(rest);
    out.replace("</a>", "")
}

/// Text as the quotes are compared: quote marks and anchors dropped, links
/// reduced to their label, emphasis, code marks and escapes dropped,
/// whitespace collapsed.
pub fn plain(s: &str) -> String {
    let s = without_page_marks(s);
    let mut out = String::with_capacity(s.len());
    let mut rest = s.as_str();
    while let Some(open) = rest.find('[') {
        let (before, from) = rest.split_at(open);
        out.push_str(before);
        let link = from.find("](").and_then(|mid| {
            let end = from[mid..].find(')')? + mid;
            (!from[1..mid].contains('[')).then_some((mid, end))
        });
        match link {
            Some((mid, end)) => {
                out.push_str(&from[1..mid]);
                rest = &from[end + 1..];
            }
            None => {
                out.push('[');
                rest = &from[1..];
            }
        }
    }
    out.push_str(rest);
    out.replace(['*', '`', '\\'], "")
        .replace('’', "'")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub struct CheckItem {
    pub label: String,
    pub source: Source,
}

impl Facts {
    pub fn check_items(&self) -> Vec<CheckItem> {
        let models = self.models.iter().map(|m| CheckItem {
            label: format!("{}: price and endpoint", m.name),
            source: m.source.clone(),
        });
        let facts = self.facts.iter().map(|f| CheckItem {
            label: format!(
                "{}: {}",
                f.models.join(", "),
                f.text.clone().unwrap_or_else(|| format!(
                    "{} {}",
                    f.name.as_deref().unwrap_or(""),
                    f.score.as_deref().unwrap_or("")
                ))
            ),
            source: f.source.clone(),
        });
        let promos = self.models.iter().filter_map(|m| {
            let p = m.promo.as_ref()?;
            Some(CheckItem {
                label: format!("{}: promotion until {}", m.name, p.until),
                source: p.source.clone()?,
            })
        });
        models.chain(promos).chain(facts).collect()
    }
}

/// Opens every page that allows it, and every note of the user's own that a
/// test quotes, and reports the facts they no longer state.
/// Exit 0 = all still there, 1 = something to look at.
pub async fn check(client: &reqwest::Client) -> i32 {
    let (all, problem) = load_with_own();
    if let Some(p) = &problem {
        println!("NOT READ  {p}");
    }
    let items = all.check_items();
    let mut pages: BTreeMap<String, Result<String, String>> = BTreeMap::new();
    for it in items.iter().filter(|i| i.source.quote.is_some()) {
        pages.entry(it.source.url.clone()).or_insert(Err("no answer".into()));
    }
    let mut set = tokio::task::JoinSet::new();
    for url in pages.keys().cloned().collect::<Vec<_>>() {
        if !url.starts_with("http") {
            let note = std::fs::read_to_string(home(&url));
            let note = note.map(|t| plain(&t)).map_err(|e| e.to_string());
            pages.insert(url, note);
            continue;
        }
        let c = client.clone();
        set.spawn(async move {
            let body = async {
                let r = c.get(&url).timeout(Duration::from_secs(20)).send().await;
                let r = r.map_err(|_| "no answer".to_string())?;
                if !r.status().is_success() {
                    return Err(format!("HTTP {}", r.status().as_u16()));
                }
                r.text().await.map_err(|_| "cut off".to_string())
            }
            .await;
            (url, body)
        });
    }
    while let Some(Ok((url, body))) = set.join_next().await {
        pages.insert(url, body.map(|b| plain(&b)));
    }

    let (mut same, mut gone, mut unread) = (0, Vec::new(), Vec::new());
    let mut by_hand: BTreeMap<&str, Vec<&CheckItem>> = BTreeMap::new();
    for it in &items {
        match &it.source.quote {
            None => by_hand.entry(it.source.url.as_str()).or_default().push(it),
            Some(q) => match &pages[&it.source.url] {
                Err(why) => unread.push((it, why)),
                Ok(p) if p.contains(&plain(q)) => same += 1,
                Ok(_) => gone.push(it),
            },
        }
    }
    println!("{same} facts: the page still says the same.");
    for it in &gone {
        println!("CHANGED  {}\n         {}", it.label, it.source.url);
    }
    for (it, why) in &unread {
        println!("NO PAGE  {}\n         {} ({why})", it.label, it.source.url);
    }
    if !by_hand.is_empty() {
        println!("Read these in a browser:");
        let now = today();
        for (url, its) in &by_hand {
            let age = its.iter().filter_map(|i| age_days(&i.source.read, now)).max();
            let age = age.unwrap_or(i64::MAX);
            let late = if age > STALE_DAYS { "  OVERDUE" } else { "" };
            let why = its[0].source.by_hand.as_deref().unwrap_or("no quote");
            let n = its.len();
            let facts = if n == 1 { "fact" } else { "facts" };
            println!("  {url}\n    {n} {facts}, read {age} days ago{late}; {why}");
        }
    }
    i32::from(!gone.is_empty() || !unread.is_empty() || problem.is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_curated_fact_has_a_source_a_date_and_something_to_say() {
        let f = load();
        for it in f.check_items() {
            assert!(it.source.url.starts_with("https://"), "{}", it.label);
            assert!(day_number(&it.source.read).is_some(), "{}", it.label);
            // a quote to look for, or the reason a person has to look: never neither
            assert!(it.source.quote.is_some() != it.source.by_hand.is_some(), "{}", it.label);
            // Artificial Analysis forbids scripts, so nothing there is ever fetched
            if it.source.url.contains("artificialanalysis.ai") {
                assert!(it.source.quote.is_none(), "{}", it.label);
            }
        }
        for x in &f.facts {
            match x.kind.as_str() {
                "limit" | "unknown" => assert!(x.text.is_some()),
                "benchmark" => assert!(x.name.is_some() && x.score.is_some() && x.by.is_some()),
                k => panic!("unknown kind {k}"),
            }
        }
    }

    #[test]
    fn own_facts_join_the_compiled_ones_and_a_broken_file_changes_nothing() {
        let mut all = load();
        let (models, facts) = (all.models.len(), all.facts.len());
        for broken in ["{", r#"{"facts":[{"models":["jev-1.14"],"kind":"test","source":{"url":"~/n.md","read":"2026-12-01"}}]}"#] {
            assert!(add_own(&mut all, broken).is_err());
            assert_eq!((all.models.len(), all.facts.len()), (models, facts));
        }
        add_own(&mut all, r#"{"facts":[{"models":["jev-1.14"],"kind":"test","text":"Sorts 9 of 10 tickets right","source":{"url":"~/n.md","read":"2026-12-01"}}]}"#).unwrap();
        assert_eq!(all.facts.len(), facts + 1);
    }

    #[test]
    fn a_promotion_is_gone_the_day_after_it_ends() {
        let p = Promo { text: "free".into(), until: "2026-12-13".into(), source: None, note: None };
        assert!(promo_active(&p, day_number("2026-12-12").unwrap()));
        assert!(promo_active(&p, day_number("2026-12-13").unwrap()));
        assert!(!promo_active(&p, day_number("2026-12-14").unwrap()));
    }

    #[test]
    fn dates_count_days_across_months_and_leap_years() {
        assert_eq!(day_number("1970-01-01"), Some(0));
        assert_eq!(day_number("2024-03-01").unwrap() - day_number("2024-02-28").unwrap(), 2);
        assert_eq!(day_number("not a date"), None);
    }

    #[test]
    fn quotes_compare_past_quote_marks_and_anchors() {
        // copied from Google's and OpenAI's deprecation pages, read 21 Dec 2026
        let google = "\
> `gemini-2.5-pro` is deprecated and is no longer available to select in Google AI
> Studio. API requests to `gemini-2.5-pro` automatically route to the replacement
> model, [`gemini-3.8-flash`](/docs/models/gemini-3.8-flash), at
> [Gemini 3.8 Flash rates](/docs/pricing#gemini-3.8-flash).";
        assert!(plain(google).contains(&plain(
            "API requests to gemini-2.5-pro automatically route to the replacement model, gemini-3.8-flash, at Gemini 3.8 Flash rates."
        )));
        let openai = "| **Dec 11, 2026** | <a id=\"2026-06-11-gpt-5-and-o3-model-deprecations\"></a>`gpt-5`, `gpt-5-2025-08-07` | `gpt-6.2-sol` | Jun 11, 2026 |";
        assert!(plain(openai).contains(&plain("| Dec 11, 2026 | gpt-5, gpt-5-2025-08-07 | gpt-6.2-sol | Jun 11, 2026 |")));
        // a greater-than sign inside a line is a sign, not a quote mark
        assert!(plain("a > b and\nc >= d").contains("a > b and c >= d"));
    }

    #[test]
    fn a_promotion_is_checked_against_its_own_page() {
        let mut f = load();
        let before = f.check_items().len();
        let src = Source {
            url: "https://example.test/models.md".into(),
            read: "2026-12-21".into(),
            quote: Some("50% off until December 27".into()),
            by_hand: None,
        };
        // a model that has no promotion of its own in the facts
        let m = f.models.iter_mut().find(|m| m.id == "fastino/GLiDE").unwrap();
        assert!(m.promo.is_none());
        m.promo = Some(Promo { text: "half price".into(), until: "2026-12-27".into(), source: Some(src), note: None });
        let after = f.check_items();
        assert_eq!(after.len(), before + 1);
        assert!(after.iter().any(|i| i.label.contains("promotion") && i.source.url.contains("example.test")));
    }

    #[test]
    fn quotes_compare_past_markdown() {
        // both lines copied from the vendors' pages
        assert!(plain("Mercury Decide costs **\\$0.02 per million input tokens** (50% off the regular \\$0.04 price).")
            .contains(&plain("$0.02 per million input tokens (50% off the regular $0.04 price)")));
        assert!(plain("Inputs and outputs from [Chat Completions](/endpoints/chat-completions-api/)\nand [Decisions](/endpoints/decisions-api/) requests are deleted within 60 days\nof processing.")
            .contains("Decisions requests are deleted within 60 days of processing."));
    }
}
