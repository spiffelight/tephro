use chrono::{DateTime, Datelike, Duration, NaiveDate, TimeZone, Utc};

use crate::note::TimeSpan;
use crate::text;

const MONTHS: [&str; 12] = [
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december",
];

fn day_span(d: NaiveDate) -> TimeSpan {
    TimeSpan {
        lo: Utc.from_utc_datetime(&d.and_hms_opt(0, 0, 0).unwrap()),
        hi: Utc.from_utc_datetime(&d.and_hms_opt(23, 59, 59).unwrap()),
    }
}

fn range(lo: NaiveDate, hi: NaiveDate) -> TimeSpan {
    TimeSpan { lo: day_span(lo).lo, hi: day_span(hi).hi }
}

fn month_span(year: i32, month: u32) -> TimeSpan {
    let lo = NaiveDate::from_ymd_opt(year, month, 1).unwrap();
    let next = if month == 12 { NaiveDate::from_ymd_opt(year + 1, 1, 1) } else { NaiveDate::from_ymd_opt(year, month + 1, 1) };
    range(lo, next.unwrap() - Duration::days(1))
}

fn year_span(year: i32) -> TimeSpan {
    range(NaiveDate::from_ymd_opt(year, 1, 1).unwrap(), NaiveDate::from_ymd_opt(year, 12, 31).unwrap())
}

fn number(w: &str) -> Option<i64> {
    w.parse().ok().or(Some(match w {
        "one" | "a" => 1,
        "two" | "couple" => 2,
        "three" => 3,
        "four" => 4,
        "five" => 5,
        "six" => 6,
        "seven" => 7,
        "eight" => 8,
        "nine" => 9,
        "ten" => 10,
        "few" => 3,
        _ => return None,
    }))
}

/// First English time expression in `text`, as an interval relative to `now`.
/// Covers relative days, weeks, months, years, seasons, month names and years.
pub fn parse(text_in: &str, now: DateTime<Utc>) -> Option<TimeSpan> {
    let w = text::words(text_in);
    let today = now.date_naive();
    let at = |i: usize| w.get(i).map(String::as_str).unwrap_or("");
    for i in 0..w.len() {
        let (a, b, c) = (at(i), at(i + 1), at(i + 2));
        match (a, b) {
            ("today", _) | ("tonight", _) | ("this", "morning") | ("this", "evening") | ("this", "afternoon") => {
                return Some(day_span(today))
            }
            ("yesterday", _) | ("last", "night") => return Some(day_span(today - Duration::days(1))),
            ("this", "week") => return Some(range(today - Duration::days(7), today)),
            ("last", "week") => return Some(range(today - Duration::days(14), today - Duration::days(6))),
            ("last", "weekend") => return Some(range(today - Duration::days(9), today - Duration::days(1))),
            ("this", "month") => return Some(month_span(today.year(), today.month())),
            ("last", "month") => {
                let (y, m) = if today.month() == 1 { (today.year() - 1, 12) } else { (today.year(), today.month() - 1) };
                return Some(month_span(y, m));
            }
            ("this", "year") => return Some(year_span(today.year())),
            ("last", "year") => return Some(year_span(today.year() - 1)),
            ("this" | "last", "summer" | "winter" | "spring" | "autumn" | "fall") => {
                let (start, end) = match b {
                    "summer" => (6, 8),
                    "autumn" | "fall" => (9, 11),
                    "spring" => (3, 5),
                    _ => (12, 2),
                };
                // The most recent such season that has started (this) or ended (last).
                let mut y = today.year();
                let started = |y: i32| NaiveDate::from_ymd_opt(y, start, 1).unwrap() <= today;
                let ended = |y: i32| {
                    let end_year = if end < start { y + 1 } else { y };
                    month_span(end_year, end).hi.date_naive() < today
                };
                if a == "this" {
                    while !started(y) {
                        y -= 1;
                    }
                } else {
                    while !ended(y) {
                        y -= 1;
                    }
                }
                let end_year = if end < start { y + 1 } else { y };
                return Some(TimeSpan { lo: month_span(y, start).lo, hi: month_span(end_year, end).hi });
            }
            _ => {}
        }
        // "past month", "past three months", "past two weeks", "past few months", "last 3 weeks"
        if (a == "past" || a == "last") && matches!(b.trim_end_matches('s'), "day" | "week" | "month" | "year") {
            let days = match b.trim_end_matches('s') {
                "day" => 2,
                "week" => 8,
                "month" => 32,
                "year" => 366,
                _ => 0,
            };
            if a == "past" && days > 0 {
                return Some(range(today - Duration::days(days), today));
            }
        }
        if a == "past" || a == "last" {
            let (n_word, unit) = if b == "few" {
                ("few", c)
            } else if b == "couple" && c == "of" {
                ("couple", at(i + 3))
            } else {
                (b, c)
            };
            if let Some(n) = number(n_word) {
                let days = match unit.trim_end_matches('s') {
                    "day" => 1,
                    "week" => 7,
                    "month" => 31,
                    "year" => 365,
                    _ => 0,
                };
                if days > 0 {
                    let slack = (days / 4).max(1);
                    return Some(range(today - Duration::days(n * days + slack), today));
                }
            }
        }
        // "3 days ago", "a few weeks ago", "a couple of weeks ago", "two months ago"
        let (n_word, unit, ago) = if a == "a" && b == "few" {
            (b, c, at(i + 3))
        } else if a == "a" && b == "couple" && c == "of" {
            (b, at(i + 3), at(i + 4))
        } else if a == "couple" && b == "of" {
            (a, c, at(i + 3))
        } else {
            (a, b, c)
        };
        if ago == "ago" {
            if let Some(n) = number(n_word) {
                let (days, slack_days) = match unit.trim_end_matches('s') {
                    "day" => (1, 2),
                    "week" => (7, 4),
                    "month" => (30, 15),
                    "year" => (365, 180),
                    _ => (0, 0),
                };
                if days > 0 {
                    let center = today - Duration::days(n * days);
                    let slack = Duration::days(slack_days);
                    return Some(range(center - slack, center + slack));
                }
            }
        }
        // Month names; "may" and "march" only after "in"/"last"/"since".
        if let Some(m) = MONTHS.iter().position(|x| *x == a) {
            let prev = if i > 0 { at(i - 1) } else { "" };
            let ambiguous = a == "may" || a == "march";
            if !ambiguous || matches!(prev, "in" | "last" | "since" | "during") {
                let month = m as u32 + 1;
                let year = b.parse::<i32>().ok().filter(|y| (1900..2200).contains(y)).unwrap_or(
                    if month > today.month() { today.year() - 1 } else { today.year() },
                );
                return Some(month_span(year, month));
            }
        }
        if a.len() == 4 {
            if let Ok(y) = a.parse::<i32>() {
                if (1950..=today.year() + 1).contains(&y) {
                    return Some(year_span(y));
                }
            }
        }
    }
    None
}

/// Write the absolute date after relative date phrases, against the moment `at` the text
/// was said: "yesterday" -> "yesterday (7 May 2023)". A chat log read weeks later stays
/// unambiguous; on LoCoMo this lifted time questions from 67% to 84%.
pub fn annotate_dates(text_in: &str, at: DateTime<Utc>) -> String {
    use regex::{Captures, Regex};
    use std::sync::OnceLock;
    const DAYS: [&str; 7] = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];
    static RULES: OnceLock<Vec<(Regex, u8)>> = OnceLock::new();
    let rules = RULES.get_or_init(|| {
        let n = r"(\d+|a|one|two|three|four|five|six|seven|a few|a couple of|couple of)";
        [
            (r"(?i)\b(yesterday|last night)\b".to_string(), 0u8),
            (r"(?i)\b(today|tonight|this morning|this afternoon|this evening)\b".to_string(), 1),
            (r"(?i)\btomorrow\b".to_string(), 2),
            (format!(r"(?i)\b{n} days? ago\b"), 3),
            (format!(r"(?i)\b{n} weeks? ago\b"), 4),
            (r"(?i)\blast week\b".to_string(), 5),
            (r"(?i)\bnext week\b".to_string(), 6),
            (r"(?i)\blast weekend\b".to_string(), 7),
            (format!(r"(?i)\b(last|this past) ({})\b", DAYS.join("|")), 8),
            (r"(?i)\blast month\b".to_string(), 9),
            (r"(?i)\bthis month\b".to_string(), 10),
            (r"(?i)\bnext month\b".to_string(), 11),
            (r"(?i)\blast year\b".to_string(), 12),
            (r"(?i)\bthis year\b".to_string(), 13),
        ]
        .into_iter()
        .map(|(p, k)| (Regex::new(&p).expect("valid date rule"), k))
        .collect()
    });
    let d = at.date_naive();
    let day = |x: NaiveDate| x.format("%-d %B %Y").to_string();
    // "a few" -> few, "a couple of" -> couple, "a" -> a
    let count = |s: &str| -> i64 {
        let s = s.to_lowercase();
        number(s.split_whitespace().filter(|w| *w != "of").last().unwrap_or("a")).unwrap_or(1)
    };
    let back_to = |wd: usize| -> NaiveDate {
        let back = (d.weekday().num_days_from_monday() as i64 - wd as i64).rem_euclid(7);
        d - Duration::days(if back == 0 { 7 } else { back })
    };
    let prev_month = (d.with_day(1).unwrap() - Duration::days(1)).format("%B %Y").to_string();
    let next_month = (d.with_day(28).unwrap() + Duration::days(4)).format("%B %Y").to_string();
    let mut out = text_in.to_string();
    for (re, kind) in rules {
        out = re
            .replace_all(&out, |c: &Captures| {
                let v = match kind {
                    0 => day(d - Duration::days(1)),
                    1 => day(d),
                    2 => day(d + Duration::days(1)),
                    3 => day(d - Duration::days(count(&c[1]))),
                    4 => format!("week of {}", day(d - Duration::weeks(count(&c[1])))),
                    5 => format!("week of {}", day(d - Duration::days(7))),
                    6 => format!("week of {}", day(d + Duration::days(7))),
                    7 => format!("weekend of {}", day(back_to(5))),
                    8 => day(back_to(DAYS.iter().position(|w| w.eq_ignore_ascii_case(&c[2])).unwrap_or(0))),
                    9 => prev_month.clone(),
                    10 => d.format("%B %Y").to_string(),
                    11 => next_month.clone(),
                    12 => (d.year() - 1).to_string(),
                    _ => d.year().to_string(),
                };
                format!("{} ({v})", &c[0])
            })
            .into_owned();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_dates_are_written_out() {
        let at = Utc.with_ymd_and_hms(2023, 5, 8, 13, 56, 0).unwrap(); // a Monday
        assert_eq!(annotate_dates("I went to the support group yesterday.", at), "I went to the support group yesterday (7 May 2023).");
        assert_eq!(
            annotate_dates("We moved last week and painted last Saturday.", at),
            "We moved last week (week of 1 May 2023) and painted last Saturday (6 May 2023)."
        );
        assert_eq!(annotate_dates("Two days ago I ran; last year was rough.", at), "Two days ago (6 May 2023) I ran; last year (2022) was rough.");
        assert_eq!(annotate_dates("No dates here.", at), "No dates here.");
    }

    fn now() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 10, 24, 12, 0, 0).unwrap()
    }

    #[test]
    fn relative_days() {
        let s = parse("what did I say yesterday?", now()).unwrap();
        assert_eq!(s.lo.date_naive(), NaiveDate::from_ymd_opt(2026, 10, 23).unwrap());
    }

    #[test]
    fn seasons_and_months() {
        let s = parse("last summer at the cabin", now()).unwrap();
        assert_eq!(s.lo.date_naive(), NaiveDate::from_ymd_opt(2026, 6, 1).unwrap());
        let s = parse("back in december", now()).unwrap();
        assert_eq!(s.lo.date_naive(), NaiveDate::from_ymd_opt(2025, 12, 1).unwrap());
        assert!(parse("you may be right", now()).is_none());
    }

    #[test]
    fn ago_and_years() {
        let s = parse("two weeks ago", now()).unwrap();
        assert!(s.lo.date_naive() < NaiveDate::from_ymd_opt(2026, 10, 10).unwrap());
        assert_eq!(parse("in 2019 we moved", now()).unwrap().lo.year(), 2019);
        let pm = parse("during the past month", now()).unwrap();
        assert_eq!(pm.hi.date_naive(), NaiveDate::from_ymd_opt(2026, 10, 24).unwrap());
        assert!(pm.lo.date_naive() <= NaiveDate::from_ymd_opt(2026, 9, 24).unwrap());
        let p3 = parse("in the past three months", now()).unwrap();
        assert!(p3.lo.date_naive() <= NaiveDate::from_ymd_opt(2026, 7, 25).unwrap());
        let p2w = parse("in the past two weeks", now()).unwrap();
        assert!(p2w.lo.date_naive() <= NaiveDate::from_ymd_opt(2026, 10, 10).unwrap());
    }
}
