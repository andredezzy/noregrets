//! Tracker vs model at rooted training's roots: rooted training (patch.rs `train_root`) deals opponents' holes from
//! the blueprint's tracker and has them act by the Brasa model, so an opponent may hold, on its line, hands the model
//! would not have played that way. At each root the hero jams all in (the trained 100 bb hand); every opponent still
//! in answers first (the players between fold), and its chance to continue under the model comes out two ways:
//! - own: holes weighed by the model's own move chances along the opponent's line ([`preflop_move_chances`], 1,326
//!   combos), the range the model itself implies;
//! - tracker: holes weighed by the blueprint's tracker at the root (its range for that seat), as training deals them;
//! - dealt: holes weighed by `patch::model_ranges` (what rooted training deals with `--holes model`, rt3), exactly, and
//!   sampled jointly (`sample_holes`, card removal against the other seats) as a smoke of the sampler.
//! By the opponent's line (opened, 3-bet+, called, fresh), pooled by each root's live junk decisions (its `junk`) and
//! per opponent. Pass/fail meaning: noregrets-scratch pt/jamline/TRACKER-VS-MODEL.md. Run on a machine with the map:
//! Both ranges leave out card removal against the other seats alike. Run:
//! `TVM_BLUEPRINT=<map> TVM_ROOTS=<roots.json> WSTAR_MODEL=<model> [TVM_OUT=<jsonl>]
//!  cargo test --release --test tracker_vs_model -- --ignored --nocapture`
use std::collections::BTreeMap;
use std::io::Write;

use pluribus::abstraction::Abstraction;
use pluribus::brasa::{invested_preflop, preflop_move_chances, preflop_rank, Model};
use pluribus::cards::Card;
use pluribus::cfr::Blueprint;
use pluribus::engine::{Hand, HandConfig, PlayerAction};
use pluribus::patch::{model_ranges, replay_moves, PreflopRoot, TRAINED_STACK};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use serde_json::Value;

fn concrete(action: &str, raise_to: Option<u32>) -> PlayerAction {
    match action {
        "fold" => PlayerAction::Fold,
        "check" | "call" => PlayerAction::CheckCall,
        _ => PlayerAction::RaiseTo(raise_to.unwrap_or(0)),
    }
}

/// The move index of [`preflop_move_chances`] for `a` at `h`: fold, call, a sized raise, all in; a raise the player
/// cannot make is a call.
fn move_of(h: &Hand, a: PlayerAction) -> usize {
    let p = h.to_act();
    match a {
        PlayerAction::Fold => 0,
        PlayerAction::CheckCall => 1,
        PlayerAction::RaiseTo(_) if h.raise_bounds().is_none() => 1,
        PlayerAction::RaiseTo(to) if to >= h.stack(p) + h.street_commit(p) => 3,
        PlayerAction::RaiseTo(_) => 2,
    }
}

#[test]
#[ignore]
fn opponents_continue_against_our_jam_with_the_trackers_holes_and_the_models_own() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let bp = Blueprint::load(&var("TVM_BLUEPRINT")).expect("blueprint");
    let abs = Abstraction::with_centroids(bp.abs_cfg.clone(), bp.centroids.clone());
    let m: Model = serde_json::from_str(&std::fs::read_to_string(var("WSTAR_MODEL")).unwrap()).unwrap();
    let raw: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(var("TVM_ROOTS")).unwrap()).unwrap();
    let mut out = std::env::var("TVM_OUT").ok().map(|p| std::fs::File::create(p).unwrap());
    let combos: Vec<([Card; 2], f64)> =
        (0..52u8).flat_map(|a| ((a + 1)..52u8).map(move |b| [a, b])).map(|c| (c, preflop_rank(c))).collect();
    // line -> (opponents, junk weight, own x weight, tracker x weight, own summed, tracker summed, dealt x weight,
    // dealt summed, sampled summed)
    let mut rows: BTreeMap<String, [f64; 9]> = BTreeMap::new();
    let mut rng = SmallRng::seed_from_u64(12);
    let (mut skipped, mut roots_done) = (0usize, 0usize);
    for v in &raw {
        let root: PreflopRoot = serde_json::from_value(v.clone()).unwrap();
        let junk = v["junk"].as_f64().unwrap_or(1.0);
        let Ok((_, _, tracker, moves)) = replay_moves(&bp, &abs, &root) else {
            skipped += 1;
            continue;
        };
        let dealt_ranges = model_ranges(&m, &tracker, &moves, root.hero, root.stacks.len()).expect("model ranges");
        // the line on the trained stacks with the root's own sizes: each opponent's states and moves
        let n = root.stacks.len();
        let cfg = HandConfig { num_players: n, stack: TRAINED_STACK, sb: 50, bb: 100 };
        let mut h = Hand::new(&cfg, root.button, std::array::from_fn(|i| i as Card));
        let mut line: Vec<Vec<(Hand, usize)>> = vec![Vec::new(); n];
        let mut ok = true;
        for a in &root.actions {
            let c = concrete(&a.action, a.raise_to);
            if h.is_terminal() || h.to_act() != a.player || matches!(c, PlayerAction::RaiseTo(to) if to > TRAINED_STACK) {
                ok = false;
                break;
            }
            line[a.player].push((h.clone(), move_of(&h, c)));
            h.apply(c);
        }
        if !ok || h.to_act() != root.hero || h.raise_bounds().is_none() {
            skipped += 1;
            continue;
        }
        let before = h.clone();
        let (_, all_in) = h.raise_bounds().unwrap();
        h.apply(PlayerAction::RaiseTo(all_in));
        roots_done += 1;
        for k in 1..n {
            let p = (root.hero + k) % n;
            if h.folded(p) || h.all_in(p) {
                continue;
            }
            // p answers first: the players between fold
            let mut hp = h.clone();
            while !hp.is_terminal() && hp.to_act() != p {
                hp.apply(PlayerAction::Fold);
            }
            if hp.is_terminal() {
                continue;
            }
            let kind = match line[p].iter().rev().find(|(_, mv)| *mv >= 2) {
                Some((s, _)) if s.n_raises() == 0 => "opened",
                Some(_) => "3-bet+",
                None if invested_preflop(&before, p) => "called",
                None => "fresh",
            };
            let cont = |rank: f64| 1.0 - preflop_move_chances(&m, &hp, rank, root.hero)[0];
            let (mut num, mut den) = (0.0, 0.0);
            for &(_, rank) in &combos {
                let w: f64 = line[p].iter().map(|(s, mv)| preflop_move_chances(&m, s, rank, root.hero)[*mv]).product();
                den += w;
                num += w * cont(rank);
            }
            let own = if den > 0.0 { num / den } else { f64::NAN };
            let (mut tn, mut td) = (0.0, 0.0);
            for (c, w) in tracker.range(p) {
                if w > 0.0 {
                    td += w;
                    tn += w * cont(preflop_rank(c));
                }
            }
            let tracked = tn / td;
            if own.is_nan() || td <= 0.0 {
                continue;
            }
            let (mut dn, mut dd) = (0.0, 0.0);
            for (c, x) in dealt_ranges.range(p) {
                dd += x;
                dn += x * cont(preflop_rank(c));
            }
            let dealt = dn / dd;
            let draws = 400;
            let sampled = (0..draws).map(|_| cont(preflop_rank(dealt_ranges.sample_holes(&hp, &mut rng)[p].expect("dealt")))).sum::<f64>() / f64::from(draws);
            for key in [kind, "all"] {
                let r = rows.entry(key.to_string()).or_default();
                r[0] += 1.0;
                r[1] += junk;
                r[2] += junk * own;
                r[3] += junk * tracked;
                r[4] += own;
                r[5] += tracked;
                r[6] += junk * dealt;
                r[7] += dealt;
                r[8] += sampled;
            }
            if let Some(f) = out.as_mut() {
                writeln!(f, "{}", serde_json::json!({"root": root.name, "junk": junk, "seat": p, "line": kind, "own": own, "tracker": tracked, "dealt": dealt, "sampled": sampled})).unwrap();
            }
        }
    }
    println!("tracker vs model: {roots_done} roots, {skipped} skipped; continue facing our all-in jam at 100 bb, W* own range vs s3 tracker holes");
    println!(
        "  {:8} {:>6} {:>8}  {:>30}  {:>30}  {:>17}",
        "line", "opps", "junk w", "by junk: own / tracker / dealt", "per opp: own / tracker / dealt", "dealt sampled"
    );
    for (key, r) in &rows {
        println!(
            "  {key:8} {:6} {:8.0}  {:6.1}% / {:5.1}% / {:5.1}% ({:+5.1})  {:6.1}% / {:5.1}% / {:5.1}% ({:+5.1})  {:6.1}% ({:+5.1})",
            r[0],
            r[1],
            100.0 * r[2] / r[1],
            100.0 * r[3] / r[1],
            100.0 * r[6] / r[1],
            100.0 * (r[6] - r[2]) / r[1],
            100.0 * r[4] / r[0],
            100.0 * r[5] / r[0],
            100.0 * r[7] / r[0],
            100.0 * (r[7] - r[4]) / r[0],
            100.0 * r[8] / r[0],
            100.0 * (r[8] - r[4]) / r[0]
        );
    }
    println!("  (gap in brackets: dealt minus own; the rt3 smoke passes when it is within 1 point on every line)");
    assert!(roots_done > 0, "no root replayed");
}
