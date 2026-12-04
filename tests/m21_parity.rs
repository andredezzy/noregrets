//! The m21 parity check before rooted training against an m21 model: for every live seat that faced our preflop jam,
//! the engine's chance that it continues, given its line before, against the offline reading
//! (noregrets-scratch pt/ranges-m21/jamcal21.py --export, jamcheck21.py's model code with the seat-share-by-depth
//! prior the engine draws types by). Each line of `M21_PARITY`:
//! `{"row": "60-100 bb", "line": [[option, raises, bet_bb, chips_bb, invested, vs_bot, move], ...],
//!   "jam": [option, raises, bet_bb, chips_bb, invested, vs_bot], "pc": the reading's chance}`,
//! moves indexed as [`PreflopTypes::moves`] returns them. Passes when every row's mean continue chance sits within
//! 0.5 point of the reading's. Run on the training machine:
//! `M21_MODEL=<engine model> M21_PARITY=<file> cargo test --release --test m21_parity -- --ignored --nocapture`
use std::collections::BTreeMap;

use pluribus::brasa::Model;
use pluribus::brasa_types::{PreflopTypes, Spot};
use serde_json::Value;

fn spot(a: &Value) -> Spot {
    Spot {
        option: a[0].as_bool().unwrap(),
        raises: a[1].as_u64().unwrap() as usize,
        bet_bb: a[2].as_f64().unwrap(),
        chips_bb: a[3].as_f64().unwrap(),
        invested: a[4].as_bool().unwrap(),
        vs_bot: a[5].as_bool().unwrap(),
    }
}

/// The chance the seat continues at `jam` after the moves of `line`: each type at the seat's depth share, each hand
/// class at its combos, weighted by the line's move chances.
fn continue_chance(pt: &PreflopTypes, count: &[usize], line: &[Value], jam: &Spot) -> f64 {
    let shares = pt.shares_at(jam.chips_bb);
    let (mut num, mut den) = (0.0, 0.0);
    for (t, share) in shares.iter().enumerate() {
        for (c, &n) in count.iter().enumerate() {
            let rank = pt.jam_ranks[c].0;
            let mut w = share * n as f64;
            for d in line {
                w *= pt.moves(t, &spot(d), rank)[d[6].as_u64().unwrap() as usize];
            }
            den += w;
            num += w * (1.0 - pt.moves(t, jam, rank)[0]);
        }
    }
    num / den
}

#[test]
#[ignore]
fn continue_share_facing_our_jams_matches_the_reading() {
    let (Ok(model), Ok(parity)) = (std::env::var("M21_MODEL"), std::env::var("M21_PARITY")) else {
        panic!("set M21_MODEL and M21_PARITY");
    };
    let model: Model = serde_json::from_str(&std::fs::read_to_string(&model).unwrap()).unwrap();
    let pt = model.preflop_types.as_ref().expect("an m21 model: preflop_types");
    let count = pt.class_counts();
    // row -> (seats, engine's chances summed, the reading's summed)
    let mut rows: BTreeMap<String, (usize, f64, f64)> = BTreeMap::new();
    let mut worst = 0.0f64;
    for line in std::fs::read_to_string(&parity).unwrap().lines() {
        let v: Value = serde_json::from_str(line).unwrap();
        let engine = continue_chance(pt, &count, v["line"].as_array().unwrap(), &spot(&v["jam"]));
        let reading = v["pc"].as_f64().unwrap();
        worst = worst.max((engine - reading).abs());
        for key in [v["row"].as_str().unwrap(), "all"] {
            let r = rows.entry(key.to_string()).or_default();
            *r = (r.0 + 1, r.1 + engine, r.2 + reading);
        }
    }
    println!("continue facing our jams, engine vs reading (worst seat gap {worst:.2e}):");
    let mut failed = Vec::new();
    for (key, (n, engine, reading)) in &rows {
        let (e, r) = (100.0 * engine / *n as f64, 100.0 * reading / *n as f64);
        println!("  {key:10} n {n:5}  engine {e:6.2}%  reading {r:6.2}%  gap {:+.3} point", e - r);
        if (e - r).abs() > 0.5 {
            failed.push(key.clone());
        }
    }
    assert!(rows.get("all").is_some_and(|r| r.0 > 0), "no seats in {parity}");
    assert!(failed.is_empty(), "rows off by more than 0.5 point: {failed:?}");
}
