//! How many pages are looked at, and which (HARNESS.md §4.3, §4.5, §8).
//!
//! The leak-rate bound: pages of a group below the risk threshold are
//! sampled at random, 700 pages first, grown to 1,150 after a leak and
//! 1,550 after two; three are a pattern. The group passes once the pages
//! drawn reach the size for the leaks found. The sizes are set so that a
//! group whose leak rate is 0.5% passes at most 5% of the time, the whole
//! sequence counted (4.7%; the binomial sum is in the tests), and a higher
//! rate less often. Each stage alone would bound the rate with fewer pages
//! (Poisson: 3.00/600, 4.74/950, 6.30/1,260), but growing the sample after
//! a leak gives a group three chances to pass: those sizes let 9.3% of
//! groups leaking at 0.5% through. A group of 700 pages or fewer is
//! reviewed whole.
//!
//! Where every page is reviewed (the default, `vision_review: every_page`)
//! nothing is left to estimate: a group of 800 pages or more passes if the
//! pages found leaking, each fixed, are at most 0.5% of it (the owner's
//! decision of 22 December 2026). A smaller group keeps the rule above.
//!
//! Samples are spread over a group's folders in proportion to their size,
//! and drawn with Python's `random.sample` from a recorded seed, so anyone
//! can draw the same ones.

use std::collections::BTreeMap;

use crate::pyrand::PyRandom;

/// The leak rate a group's sample must bound.
pub const LEAK_RATE: f64 = 0.005;

/// The upper 95% bound on the expected number of leaks, after finding 0,
/// 1 or 2 (Poisson), each count taken alone: what the report shows.
pub const UPPER_95: [f64; 3] = [2.9957, 4.7439, 6.2958];

/// Pages reviewed at random after finding 0, 1 or 2 leaks: sized so that
/// the whole sequence passes a group leaking at `LEAK_RATE` at most 5% of
/// the time (`pass_probability`).
pub const SAMPLE: [usize; 3] = [700, 1150, 1550];

/// Confirmed leaks of one kind in a group that make a pattern.
pub const PATTERN: usize = 3;

/// Pages from which a group reviewed whole is held to a share of its pages
/// (one in `LEAK_ONE_IN`, `LEAK_RATE`) and not to `PATTERN` leaks.
pub const WHOLE: usize = 800;
const LEAK_ONE_IN: usize = 200;

/// Whether a group of `n` pages is held to a share of them.
pub fn by_share(n: usize, every_page: bool) -> bool {
    every_page && n >= WHOLE
}

/// The most leaking pages a group of `n` may have: 0.5% of them where every
/// page of a group of `WHOLE` or more is reviewed, else fewer than a pattern.
pub fn most_leaks(n: usize, every_page: bool) -> usize {
    if by_share(n, every_page) { n / LEAK_ONE_IN } else { PATTERN - 1 }
}

/// The most leaking pages of one kind among `looked` pilot pages that a
/// group held to a share of its pages may have: more, and a rate of 0.5%
/// would give so many less than 5% of the time (Poisson), so the group is
/// unlikely to pass and the pilot says so first. 2 in up to 163 pages, 5 in
/// 500.
pub fn most_in_pilot(looked: usize) -> usize {
    let mean = looked as f64 * LEAK_RATE;
    let (mut term, mut k) = ((-mean).exp(), 0);
    let mut upto = term;
    while k < PATTERN - 1 || 1.0 - upto >= 0.05 {
        k += 1;
        term *= mean / k as f64;
        upto += term;
    }
    k
}

/// Pages of a group of `n` to review at random, after `leaks` leaks found
/// in its sample: all of them if the group has 700 or fewer, else 700,
/// 1,150 or 1,550. None once the leaks are a pattern.
pub fn sample_size(n: usize, leaks: usize) -> Option<usize> {
    let k = *SAMPLE.get(leaks)?;
    Some(if n <= SAMPLE[0] { n } else { k.min(n) })
}

/// The bound on the leak rate that `reviewed` random pages with `leaks`
/// leaks give, that count taken alone (it doesn't allow for the sample
/// having grown after a leak; `bounded` does); None for a pattern.
pub fn bound(reviewed: usize, leaks: usize) -> Option<f64> {
    Some(UPPER_95.get(leaks)? / reviewed.max(1) as f64)
}

/// Whether reviewing `reviewed` of `n` pages at random, `leaks` of them
/// leaking (each fixed), bounds the group's leak rate: every page was
/// looked at, or the sample reached the size for the leaks found. With
/// `every_page`, a group of `WHOLE` or more must have been looked at whole,
/// and no more than `most_leaks` of its pages leaking.
pub fn bounded(n: usize, reviewed: usize, leaks: usize, every_page: bool) -> bool {
    leaks <= most_leaks(n, every_page) && (reviewed >= n || !by_share(n, every_page) && SAMPLE.get(leaks).is_some_and(|&k| reviewed >= k))
}

/// Pilot pages per group of the sizes given: 2% of each, at least 20 (or
/// all of a smaller group), at most 500 in all (shared in proportion).
pub fn pilot_sizes(groups: &[usize]) -> Vec<usize> {
    let want: Vec<usize> = groups.iter().map(|&n| (n as f64 * 0.02).ceil().max(20.0).min(n as f64) as usize).collect();
    let total: usize = want.iter().sum();
    if total <= 500 {
        return want;
    }
    want.iter().map(|&w| (w * 500 / total).max(1)).collect()
}

/// Pages of a group of `n` re-run from their manifests: 1%, at least 5 (or
/// all of a smaller group).
pub fn rerun_size(n: usize) -> usize {
    ((n as f64 * 0.01).ceil() as usize).max(5).min(n)
}

/// A seed for one draw: the job's, mixed with what is drawn and from where.
pub fn seed(job: u64, what: &str) -> u64 {
    let h = crate::proof::sha256(format!("{}|{}", job, what).as_bytes());
    u64::from_str_radix(&h[..15], 16).unwrap_or(0)
}

/// `k` of `items` (each with its folder) at random, spread over the folders
/// in proportion to their size (largest remainders); in the order given.
pub fn spread<T: Clone>(items: &[(String, T)], k: usize, seed: u64) -> Vec<T> {
    let n = items.len();
    if k >= n {
        return items.iter().map(|(_, t)| t.clone()).collect();
    }
    let mut folders: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, (f, _)) in items.iter().enumerate() {
        folders.entry(f.as_str()).or_default().push(i);
    }
    let mut quota: Vec<(&str, usize, f64)> = folders.iter().map(|(f, v)| {
        let exact = k as f64 * v.len() as f64 / n as f64;
        (*f, exact.floor() as usize, exact - exact.floor())
    }).collect();
    let short = k - quota.iter().map(|q| q.1).sum::<usize>();
    let mut order: Vec<usize> = (0..quota.len()).collect();
    order.sort_by(|&a, &b| quota[b].2.partial_cmp(&quota[a].2).unwrap().then(a.cmp(&b)));
    for &i in order.iter().take(short) {
        quota[i].1 += 1;
    }
    let mut picked: Vec<usize> = Vec::new();
    for (f, q, _) in quota {
        let idx = &folders[f];
        let mut rng = PyRandom::new(self::seed(seed, f));
        picked.extend(rng.sample_range(idx.len(), q.min(idx.len())).into_iter().map(|j| idx[j]));
    }
    picked.sort_unstable();
    picked.into_iter().map(|i| items[i].1.clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// P(k leaks in n pages) for a leak rate `p` (binomial), in logs.
    fn binomial(n: usize, k: usize, p: f64) -> f64 {
        if k > n {
            return 0.0;
        }
        let ln_choose: f64 = (0..k).map(|i| ((n - i) as f64).ln() - ((i + 1) as f64).ln()).sum();
        (ln_choose + k as f64 * p.ln() + (n - k) as f64 * (1.0 - p).ln()).exp()
    }

    /// The probability that a group of `n` pages (sampled with replacement:
    /// the binomial bound, which a finite group only tightens) leaking at
    /// rate `p` passes, walking the sample as `run.rs` draws it: the size
    /// for the leaks found so far (`sample_size`), more pages drawn while
    /// it is larger than what was drawn, then `bounded`.
    fn pass_probability(n: usize, p: f64, sizes: &dyn Fn(usize, usize) -> Option<usize>, ok: &dyn Fn(usize, usize, usize) -> bool) -> f64 {
        fn walk(n: usize, p: f64, drawn: usize, leaks: usize, sizes: &dyn Fn(usize, usize) -> Option<usize>, ok: &dyn Fn(usize, usize, usize) -> bool) -> f64 {
            match sizes(n, leaks).filter(|&k| k > drawn) {
                None => if ok(n, drawn, leaks) { 1.0 } else { 0.0 },
                Some(k) => (0..=PATTERN).map(|j| {
                    // three leaks or more end the sample alike
                    let pj = if j < PATTERN { binomial(k - drawn, j, p) } else { 1.0 - (0..PATTERN).map(|i| binomial(k - drawn, i, p)).sum::<f64>() };
                    pj * walk(n, p, k, leaks + j, sizes, ok)
                }).sum(),
            }
        }
        walk(n, p, 0, 0, sizes, ok)
    }

    #[test]
    fn a_group_leaking_at_half_a_percent_passes_at_most_5_percent_of_the_time() {
        let pass = |p: f64| pass_probability(1_000_000, p, &sample_size, &|n, k, leaks| bounded(n, k, leaks, false));
        let at = pass(LEAK_RATE);
        assert!(at <= 0.05, "{}", at);
        assert!((at - 0.0469).abs() < 0.0005, "{}", at);
        // a higher rate passes less often, a lower one more
        assert!(pass(0.006) < at && pass(0.004) > at);
        // the sizes before, each stage's own Poisson bound below 0.5%: the
        // sequence let 9.3% of such groups through
        let old = [600, 950, 1260];
        let old_size = |n: usize, leaks: usize| old.get(leaks).map(|&k| if n <= old[0] { n } else { k.min(n) });
        let old_ok = |n: usize, reviewed: usize, leaks: usize| leaks < PATTERN && (reviewed >= n || bound(reviewed, leaks).is_some_and(|b| b < LEAK_RATE));
        let before = pass_probability(1_000_000, LEAK_RATE, &old_size, &old_ok);
        assert!((before - 0.093).abs() < 0.0005, "{}", before);
    }

    #[test]
    fn the_sample_sizes_bound_the_leak_rate_below_half_a_percent() {
        // the rule of three, and the Poisson bounds for one and two leaks
        for (leaks, &n) in SAMPLE.iter().enumerate() {
            assert!(bound(n, leaks).unwrap() < LEAK_RATE, "{} leaks in {}", leaks, n);
            assert_eq!(sample_size(50_000, leaks), Some(n));
        }
        assert!((bound(600, 0).unwrap() - 3.0 / 600.0).abs() < 1e-5);
        // three leaks are a pattern: no sample size bounds that
        assert_eq!(sample_size(50_000, 3), None);
        assert!(!bounded(50_000, 50_000, 3, false));
        // a group of 700 pages or fewer is reviewed whole
        assert_eq!(sample_size(700, 0), Some(700));
        assert_eq!(sample_size(450, 2), Some(450));
        assert!(bounded(450, 450, 2, false) && !bounded(450, 449, 0, false));
        assert_eq!(sample_size(800, 2), Some(800));
        // a stage's own bound below 0.5% is not enough: the size is
        assert!(!bounded(6608, 600, 0, false) && bounded(6608, 700, 0, false));
        assert!(!bounded(6608, 700, 1, false) && !bounded(6608, 950, 1, false) && bounded(6608, 1150, 1, false));
        assert!(!bounded(6608, 1260, 2, false) && bounded(6608, 1550, 2, false));
    }

    #[test]
    fn a_group_reviewed_whole_is_held_to_half_a_percent_of_its_pages() {
        // from 800 pages: at most 0.5% leaking, and no page left out
        assert_eq!((most_leaks(800, true), most_leaks(6608, true), most_leaks(50_000, true)), (4, 33, 250));
        assert!(bounded(50_000, 50_000, 250, true) && !bounded(50_000, 50_000, 251, true));
        assert!(!bounded(50_000, 49_999, 0, true) && !bounded(50_000, 1550, 0, true));
        assert!(bounded(800, 800, 4, true) && !bounded(800, 800, 5, true));
        // a smaller group keeps the limit of a sampled one: three leaks fail
        assert_eq!(most_leaks(799, true), PATTERN - 1);
        assert!(bounded(799, 799, 2, true) && !bounded(799, 799, 3, true));
        // the pilot's: about what 0.5% gives, never under a pattern's
        assert_eq!([0, 20, 163, 164, 500].map(most_in_pilot), [2, 2, 2, 3, 5]);
    }

    #[test]
    fn pilots_and_reruns_have_floors_and_a_ceiling() {
        assert_eq!(pilot_sizes(&[6984]), vec![140]);
        assert_eq!(pilot_sizes(&[10, 100]), vec![10, 20]);
        let big = pilot_sizes(&[50_000, 20_000]);
        assert!(big.iter().sum::<usize>() <= 500 && big[0] > big[1]);
        assert_eq!((rerun_size(3), rerun_size(100), rerun_size(6608)), (3, 5, 67));
    }

    #[test]
    fn samples_are_spread_over_folders_and_drawn_again_alike() {
        let items: Vec<(String, usize)> = (0..100).map(|i| (if i < 75 { "A" } else { "B" }.to_string(), i)).collect();
        let s = spread(&items, 20, 7);
        assert_eq!(s.len(), 20);
        assert_eq!((s.iter().filter(|&&i| i < 75).count(), s.iter().filter(|&&i| i >= 75).count()), (15, 5));
        assert_eq!(s, spread(&items, 20, 7));
        assert_ne!(s, spread(&items, 20, 8));
        assert_eq!(spread(&items, 200, 7).len(), 100);
    }
}
