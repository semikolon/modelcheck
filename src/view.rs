//! The text answer: one block per model, every fact with who says it and when.

use crate::facts::{self, STALE_DAYS};
use crate::{canonical_id, fmt_ctx, host, norm, Benchmark, Limit, ModelRow, Style, LIVE};

/// Facts wrap here; their source starts two columns further right.
const TEXT_COL: usize = 62;

// ---------- words ----------
const MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

/// "2026-12-07" → "7 Dec 2026"; a shape it does not know is passed through.
pub fn long_date(iso: &str) -> String {
    let p: Vec<&str> = iso.split('-').collect();
    let month = |m: &str| m.parse::<usize>().ok().and_then(|m| MONTHS.get(m.wrapping_sub(1)));
    match p.as_slice() {
        [y, m, d] => match (month(m), d.parse::<u32>()) {
            (Some(m), Ok(d)) => format!("{d} {m} {y}"),
            _ => iso.to_string(),
        },
        [y, m] => month(m).map_or(iso.to_string(), |m| format!("{m} {y}")),
        _ => iso.to_string(),
    }
}

/// The year only when the date is more than half a year from today.
fn short_date(iso: &str, today: i64) -> String {
    let long = long_date(iso);
    match facts::age_days(iso, today) {
        Some(a) if a.abs() < 183 => long.rsplit_once(' ').map_or(long.clone(), |x| x.0.into()),
        _ => long,
    }
}

fn join_and(v: &[String]) -> String {
    match v {
        [] => String::new(),
        [one] => one.clone(),
        [init @ .., last] => format!("{} and {last}", init.join(", ")),
    }
}

/// $4, $0.20, $0.042
fn money(v: f64) -> String {
    let s = format!("{v:.4}");
    let s = s.trim_end_matches('0');
    match s.split_once('.') {
        Some((whole, "")) => format!("${whole}"),
        Some((whole, cents)) => format!("${whole}.{cents:0<2}"),
        None => format!("${s}"),
    }
}

fn publisher(url: &str) -> String {
    if url.starts_with("~/") || url.starts_with('/') {
        return "own notes".into();
    }
    let h = host(url);
    let is = |d: &str| h == d || h.ends_with(&format!(".{d}"));
    if is("artificialanalysis.ai") {
        "Artificial Analysis".into()
    } else if is("anthropic.com") || is("claude.com") {
        "Anthropic".into()
    } else if is("openai.com") {
        "OpenAI".into()
    } else if is("google.com") || is("deepmind.google") || is("blog.google") {
        "Google".into()
    } else {
        h
    }
}

fn seen(source: &str, read: &str, today: i64) -> String {
    if read == LIVE {
        return format!("{source}, today");
    }
    let age = facts::age_days(read, today).unwrap_or(0);
    let late = if age > STALE_DAYS {
        format!(", {age} days ago")
    } else {
        String::new()
    };
    format!("{}, read {}{late}", publisher(source), short_date(read, today))
}

// ---------- layout ----------
fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut lines = vec![String::new()];
    for w in text.split_whitespace() {
        let last = lines.last_mut().expect("never empty");
        if !last.is_empty() && last.chars().count() + 1 + w.chars().count() > width {
            lines.push(w.to_string());
        } else {
            if !last.is_empty() {
                last.push(' ');
            }
            last.push_str(w);
        }
    }
    lines
}

/// `text` from column `indent`, its source to the right of its last line.
fn fact(out: &mut String, indent: usize, hang: usize, text: &str, source: &str, style: &Style) {
    let lines = wrap(text, TEXT_COL - indent - hang);
    let n = lines.len();
    for (i, l) in lines.iter().enumerate() {
        let pad = indent + if i > 0 { hang } else { 0 };
        out.push_str(&" ".repeat(pad));
        out.push_str(l);
        if i + 1 == n && !source.is_empty() {
            let gap = (TEXT_COL + 2).saturating_sub(pad + l.chars().count()).max(2);
            out.push_str(&" ".repeat(gap));
            out.push_str(&style.dim(source));
        }
        out.push('\n');
    }
}

pub fn render(r: &ModelRow, today: i64, style: &Style) -> String {
    let mut out = String::new();
    title(&mut out, r, today, style);
    price(&mut out, r, today, style);
    reads(&mut out, r, style);
    for e in &r.endpoints {
        fact(&mut out, 2, 2, e, "", style);
    }
    if r.decision && r.endpoints.is_empty() {
        out.push_str("  endpoint not known\n");
    }
    listed(&mut out, r, style);
    benchmarks(&mut out, r, today, style);
    own_tests(&mut out, r, today, style);
    limits(&mut out, r, today, style);
    out
}

fn title(out: &mut String, r: &ModelRow, today: i64, style: &Style) {
    let mut about = Vec::new();
    // The name only where it says more than the id does.
    let name = r.display_name.split_once(": ").map_or(r.display_name.as_str(), |x| x.1);
    let name = name.trim_end_matches("(latest)").trim();
    if !name.is_empty() && norm(name) != norm(&canonical_id(&r.id)) {
        about.push(name.to_string());
    }
    about.push(if r.decision { "decision model" } else { "LLM" }.into());
    let (word, sentence): (Vec<&String>, Vec<&String>) =
        r.status.iter().partition(|s| !s.contains(' '));
    about.extend(word.into_iter().cloned());
    if let Some(d) = &r.release_date {
        let verb = if facts::age_days(d, today).is_some_and(|a| a < 0) { "due" } else { "released" };
        about.push(format!("{verb} {}", long_date(d)));
    }
    out.push_str(&style.bold(&style.cyan(&r.id)));
    out.push_str(&format!("   {}\n", about.join(", ")));
    for s in sentence {
        let s = match s.rsplit_once(' ') {
            Some((head, d)) if facts::day_number(d).is_some() => format!("{head} {}", long_date(d)),
            _ => s.clone(),
        };
        out.push_str(&format!("  {}\n", style.yellow(&s)));
    }
}

fn price(out: &mut String, r: &ModelRow, today: i64, style: &Style) {
    let source = match r.price_source.as_str() {
        "" => String::new(),
        "openrouter" => seen("OpenRouter", LIVE, today),
        "models.dev" => seen("models.dev", LIVE, today),
        _ => r
            .vendor_page
            .as_ref()
            .map(|(url, read)| seen(url, read, today))
            .unwrap_or_default(),
    };
    let mut text = if r.price_varies {
        "price varies with the model it picks".to_string()
    } else {
        match (r.price_in, r.price_out) {
            (None, None) => "price not known".to_string(),
            // $0 in a catalogue can be a promotion or a subscription's share
            (Some(i), Some(o)) if i == 0.0 && o == 0.0 => "listed at $0".to_string(),
            (Some(i), Some(0.0)) => format!("{} per M tokens in, output free", money(i)),
            (i, o) => {
                let side = |p: Option<f64>| p.map_or("not known".into(), money);
                format!("{} in / {} out per M tokens", side(i), side(o))
            }
        }
    };
    match (r.price_cache_read, r.price_cache_write) {
        (Some(c), Some(w)) if c > 0.0 => {
            text.push_str(&format!(", cached {} ({} to write)", money(c), money(w)))
        }
        (Some(c), _) if c > 0.0 => text.push_str(&format!(", cached {}", money(c))),
        _ => {}
    }
    if let Some(p) = &r.promo {
        text = format!("{} until {}, then {text}", p.text, short_date(&p.until, today));
    }
    fact(out, 2, 2, &text, &source, style);
    if let Some(n) = &r.price_note {
        fact(out, 2, 2, n, "", style);
    }
}

fn reads(out: &mut String, r: &ModelRow, style: &Style) {
    const ORDER: [&str; 6] = ["text", "image", "pdf", "file", "audio", "video"];
    let mut given: Vec<&String> = r.modalities_in.iter().collect();
    given.sort_by_key(|m| ORDER.iter().position(|o| o == m).unwrap_or(ORDER.len()));
    let kinds: Vec<String> = given
        .into_iter()
        .map(|m| match m.as_str() {
            "image" => "images".to_string(),
            "pdf" => "PDF".to_string(),
            "file" => "files".to_string(),
            other => other.to_string(),
        })
        .collect();
    let mut text = match r.context {
        Some(_) => format!("reads {} tokens", fmt_ctx(r.context)),
        None => "context size not known".to_string(),
    };
    if let Some(n) = &r.context_note {
        text.push_str(&format!(" ({n})"));
    }
    if !kinds.is_empty() {
        text.push_str(&format!(", {}", join_and(&kinds)));
    }
    if !r.decision {
        if r.max_output.is_some_and(|m| m > 0) {
            text.push_str(&format!("; writes up to {}", fmt_ctx(r.max_output)));
        }
        if r.reasoning == Some(true) {
            text.push_str("; reasons");
        }
        if r.tool_call == Some(true) {
            text.push_str("; calls tools");
        }
    }
    fact(out, 2, 2, &text, "", style);
}

fn listed(out: &mut String, r: &ModelRow, style: &Style) {
    let mut at = Vec::new();
    if r.on_models_dev {
        at.push(match r.md_provider_count {
            0 | 1 => format!("sold by {}", r.md_provider),
            2 => format!("sold by {} and 1 other", r.md_provider),
            n => format!("sold by {} and {} others", r.md_provider, n - 1),
        });
    }
    if r.on_openrouter {
        at.push(if at.is_empty() { "sold on OpenRouter" } else { "and on OpenRouter" }.into());
    }
    // A catalogue that gave no answer says nothing about the model.
    let silent = |name: &str| r.silent.contains(&name);
    let mut absent = Vec::new();
    if !r.on_openrouter && !silent("OpenRouter") {
        absent.push("OpenRouter");
    }
    if !r.on_openrouter && !r.on_models_dev && !silent("models.dev") {
        absent.push("models.dev");
    }
    if !absent.is_empty() {
        let only = absent.len() == 2 && !r.endpoints.is_empty();
        let only = if only { ", only the vendor's own API" } else { "" };
        at.push(format!("not on {}{only}", absent.join(" or ")));
    }
    if !r.silent.is_empty() {
        at.push(format!("{} did not answer", r.silent.join(" and ")));
    }
    fact(out, 2, 2, &at.join(", "), "", style);
    let mut names = Vec::new();
    if !r.aliases.is_empty() {
        names.push(format!("also called {}", r.aliases.join(", ")));
    }
    if !r.retired.is_empty() {
        names.push(format!("replaces {}", r.retired.join(", ")));
    }
    if !names.is_empty() {
        fact(out, 2, 2, &names.join("; "), "", style);
    }
}

fn benchmarks(out: &mut String, r: &ModelRow, today: i64, style: &Style) {
    if r.benchmarks.is_empty() && r.tokens_per_sec.is_none() && r.ttft.is_none() {
        out.push_str(&format!("  {}\n", style.dim("benchmarks: none on file")));
        return;
    }
    out.push_str(&format!("  {}\n", style.dim("benchmarks")));
    let line = |out: &mut String, b: &Benchmark, source: &str| {
        let note = b.detail.as_deref().filter(|_| b.by == "Artificial Analysis");
        let text = match note {
            Some(n) => format!("{:<6}{}, {n}", b.score, b.name),
            None => format!("{:<6}{}", b.score, b.name),
        };
        // the score column survives the wrapping of a long name
        let (score, rest) = text.split_at(text.find(|c: char| c == ' ').unwrap_or(0));
        let mut block = String::new();
        fact(&mut block, 10, 0, rest.trim_start(), source, style);
        out.push_str(&format!("    {score:<6}{}", block.trim_start()));
    };

    // Artificial Analysis: the overall index, then what it is made up of
    let (aa, published): (Vec<&Benchmark>, Vec<&Benchmark>) = r
        .benchmarks
        .iter()
        .partition(|b| b.by == "Artificial Analysis");
    let (overall, parts): (Vec<&Benchmark>, Vec<&Benchmark>) =
        aa.into_iter().partition(|b| b.name.contains("Index"));
    for b in &overall {
        let src = if b.read == LIVE {
            seen("Artificial Analysis", LIVE, today)
        } else {
            seen(&b.source, &b.read, today)
        };
        line(out, b, &src);
    }
    if !parts.is_empty() {
        let lead = ["engineering", "legal", "security"];
        let mut shown: Vec<&&Benchmark> = parts.iter().filter(|b| lead.contains(&b.name.as_str())).collect();
        if shown.is_empty() {
            shown = parts.iter().take(3).collect();
        }
        let mut text = shown
            .iter()
            .map(|b| format!("{} {}", b.name, b.score))
            .collect::<Vec<_>>()
            .join(", ");
        if parts.len() > shown.len() {
            text.push_str(&format!(", {} more", parts.len() - shown.len()));
        }
        fact(out, 10, 0, &text, "", style);
    }

    // Published results: the maker's own apart from everyone else's
    let (own, others): (Vec<&Benchmark>, Vec<&Benchmark>) =
        published.into_iter().partition(|b| b.own);
    for (group, is_own) in [(own, true), (others, false)] {
        let Some(first) = group.first() else { continue };
        let who = publisher(&first.source);
        let who = match (is_own, who.contains('.')) {
            (true, false) => format!("{who}'s own"),
            (true, true) => "the maker's own".to_string(), // a model card on a shared host
            _ => who,
        };
        line(out, first, &format!("{who}, {}", short_date(&first.read, today)));
        if group.len() > 1 {
            let n = group.len() - 1;
            let of = if is_own { format!("of {who}") } else { "from other publishers".into() };
            fact(out, 10, 0, &format!("{n} more {of}, in --json"), "", style);
        }
    }

    if r.tokens_per_sec.is_some() || r.ttft.is_some() {
        let mut s = Vec::new();
        if let Some(t) = r.tokens_per_sec {
            s.push(format!("{t:.0} tokens a second"));
        }
        if let Some(t) = r.ttft {
            s.push(format!("first token after {t:.1} s"));
        }
        fact(out, 4, 2, &s.join(", "), &seen("Artificial Analysis", LIVE, today), style);
    }
}

fn own_tests(out: &mut String, r: &ModelRow, today: i64, style: &Style) {
    if r.own_tests.is_empty() {
        return;
    }
    out.push_str(&format!("  {}\n", style.dim("own tests")));
    for t in &r.own_tests {
        let day = short_date(&t.date, today);
        let when = t.on.as_ref().map_or(day.clone(), |v| format!("on {v}, {day}"));
        fact(out, 4, 2, &t.text, &when, style);
    }
}

fn limits(out: &mut String, r: &ModelRow, today: i64, style: &Style) {
    out.push_str(&format!("  {}\n", style.dim("limits")));
    // What a vendor or a tester found comes before what a catalogue's flags say.
    let (live, read): (Vec<&Limit>, Vec<&Limit>) = r.limits.iter().partition(|l| l.read == LIVE);
    for l in read.iter().chain(&live) {
        fact(out, 4, 2, &l.text, &seen(&l.source, &l.read, today), style);
    }
    if let Some(u) = &r.unknown {
        fact(out, 4, 2, &format!("Not known: {u}"), "", style);
    } else if read.is_empty() {
        fact(out, 4, 2, "Not known: no weak spots on file for this model", "", style);
    }
}
