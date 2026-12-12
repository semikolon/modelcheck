//! Facts no catalogue publishes: decision models only their vendor lists, the
//! limits vendors document, and benchmark results quoted from the page that
//! reports them. They live in `data/facts.json`, compiled into the binary.
//!
//! Every fact carries the page it came from, the day that page was read and,
//! where the site allows automated reading, the sentence that carries it, so
//! `modelcheck --check-facts` can tell which ones the page no longer says.

use serde::Deserialize;
use std::collections::BTreeMap;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const FACTS_JSON: &str = include_str!("../data/facts.json");
/// The check is monthly; a fact older than this has missed one.
pub const STALE_DAYS: i64 = 45;

#[derive(Deserialize, Clone, Debug)]
pub struct Source {
    pub url: String,
    pub read: String,
    pub quote: Option<String>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Promo {
    pub text: String,
    pub until: String,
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
    pub context: Option<u64>,
    pub context_note: Option<String>,
    #[serde(default)]
    pub input: Vec<String>,
    pub price_in: Option<f64>,
    pub price_out: Option<f64>,
    pub price_note: Option<String>,
    pub promo: Option<Promo>,
    pub endpoint: Option<String>,
    pub released: Option<String>,
    pub source: Source,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Fact {
    pub models: Vec<String>,
    pub kind: String,
    pub text: Option<String>,
    pub name: Option<String>,
    pub score: Option<String>,
    pub by: Option<String>,
    pub note: Option<String>,
    pub source: Source,
}

#[derive(Deserialize, Debug)]
pub struct Facts {
    pub models: Vec<CuratedModel>,
    pub facts: Vec<Fact>,
}

pub fn load() -> Facts {
    serde_json::from_str(FACTS_JSON).expect("data/facts.json is valid (pinned by a test)")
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
/// Text as the quotes are compared: links reduced to their label, emphasis,
/// code marks and escapes dropped, whitespace collapsed.
pub fn plain(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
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
        models.chain(facts).collect()
    }
}

/// Opens every page that allows it and reports the facts it no longer states.
/// Exit 0 = all still there, 1 = something to look at.
pub async fn check(client: &reqwest::Client) -> i32 {
    let items = load().check_items();
    let mut pages: BTreeMap<String, Option<String>> = BTreeMap::new();
    for it in items.iter().filter(|i| i.source.quote.is_some()) {
        pages.entry(it.source.url.clone()).or_insert(None);
    }
    let mut set = tokio::task::JoinSet::new();
    for url in pages.keys().cloned() {
        let c = client.clone();
        set.spawn(async move {
            let body = async {
                let r = c.get(&url).timeout(Duration::from_secs(20)).send().await.ok()?;
                if !r.status().is_success() {
                    return None;
                }
                r.text().await.ok()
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
            Some(q) => match pages.get(&it.source.url).and_then(|p| p.as_ref()) {
                None => unread.push(it),
                Some(p) if p.contains(&plain(q)) => same += 1,
                Some(_) => gone.push(it),
            },
        }
    }
    println!("{same} facts: the page still says the same.");
    for it in &gone {
        println!("CHANGED  {}\n         {}", it.label, it.source.url);
    }
    for it in &unread {
        println!("NO PAGE  {}\n         {}", it.label, it.source.url);
    }
    if !by_hand.is_empty() {
        println!(
            "Read these yourself (no automated reading allowed there, or nothing published to quote):"
        );
        let now = today();
        for (url, its) in &by_hand {
            let age = its.iter().filter_map(|i| age_days(&i.source.read, now)).max();
            let age = age.unwrap_or(i64::MAX);
            let late = if age > STALE_DAYS { "  OVERDUE" } else { "" };
            println!("  {url}\n    {} facts, read {age} days ago{late}", its.len());
        }
    }
    i32::from(!gone.is_empty() || !unread.is_empty())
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
            // Artificial Analysis forbids automated reading: never a quote to fetch.
            if it.source.url.contains("artificialanalysis.ai") {
                assert!(it.source.quote.is_none(), "{}", it.label);
            } else if !it.label.contains("publishes no") {
                assert!(it.source.quote.is_some(), "{}", it.label);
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
    fn a_promotion_is_gone_the_day_after_it_ends() {
        let p = Promo { text: "free".into(), until: "2026-12-13".into() };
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
    fn quotes_compare_past_markdown() {
        // both lines copied from the vendors' pages
        assert!(plain("Mercury Decide costs **\\$0.02 per million input tokens** (50% off the regular \\$0.04 price).")
            .contains(&plain("$0.02 per million input tokens (50% off the regular $0.04 price)")));
        assert!(plain("Inputs and outputs from [Chat Completions](/endpoints/chat-completions-api/)\nand [Decisions](/endpoints/decisions-api/) requests are deleted within 60 days\nof processing.")
            .contains("Decisions requests are deleted within 60 days of processing."));
    }
}
