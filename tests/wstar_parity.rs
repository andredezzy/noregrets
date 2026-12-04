//! The W* v1.1 check before rooted training against a W* world model: the engine that trains (its opponents act by
//! [`intent_by`] through `brasa::action`) plays the model's preflop moves at exactly the chances the jam check scored
//! the model by. The jam check (noregrets-scratch allin-reply/jam-check.sh, `noregrets-server ranges`) weighs each live
//! all-in's line by [`preflop_move_chances`]; this draws [`intent_by`] at random hands in every cell of
//! [`Model::shoves`] (unopened, facing one raise, facing two or more; chips under 25, 60, 100 bb and above), at the
//! big blind's option and, for a model with [`Model::facing_raise_lines`] (W* v1.2), in every line x size x chips
//! cell of it a decision can reach (a fresh player, a limper, an opener and a 3-bettor, each facing a small raise
//! and a 150 bb jam, so the jam's effective depth spans every band), and asks each move's sampled share to sit within
//! 5 standard errors of the computed chance, hand by hand, and within 0.3 point pooled by cell. With
//! `cont_bot` set (W* v1.2c) every raise faced is drawn twice: our bot at no seat, then our bot the raiser. It also asks that the model sets none of the parts
//! [`preflop_move_chances`] leaves out (m21 types, a guessed read, a read power, raises faced after chips in), so the
//! check covers every preflop move the file makes. Run on the training machine:
//! `WSTAR_MODEL=<model file> cargo test --release --test wstar_parity -- --ignored --nocapture`
use pluribus::brasa::{intent_by, preflop_line, preflop_move_chances, preflop_rank, Intent, Model, SHOVE_BANDS_BB};
use pluribus::cards::Card;
use pluribus::engine::{Hand, HandConfig, PlayerAction};
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

const BB: u32 = 100;
/// The chips the player to act holds in each depth band of [`Model::shoves`].
const BAND_CHIPS_BB: [u32; 4] = [15, 40, 80, 150];
const DECKS: usize = 60;
const DRAWS: usize = 20_000;

/// The move [`preflop_move_chances`] indexes: fold, call, a sized raise, all in; a raise the player cannot make is a
/// call, as it counts them.
fn move_of(h: &Hand, i: Intent) -> usize {
    match i {
        Intent::Fold => 0,
        Intent::CheckCall => 1,
        Intent::RaiseTo(_) if h.raise_bounds().is_none() => 1,
        Intent::RaiseTo(u32::MAX) => 3,
        Intent::RaiseTo(_) => 2,
    }
}

#[test]
#[ignore]
fn intent_by_plays_the_move_chances_the_jam_check_scored() {
    let Ok(path) = std::env::var("WSTAR_MODEL") else {
        panic!("set WSTAR_MODEL");
    };
    let m: Model = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert!(m.shoves.is_some(), "a W* model: shoves");
    assert!(m.preflop_types.is_none(), "m21 types: not a W* model");
    assert!(m.preflop_guess == 0.0 && m.preflop_power == 1.0, "a guessed or powered read: left out of the move chances");
    assert!(m.facing_raise_invested.is_none(), "raises faced after chips in: left out of the move chances");

    let cfg = HandConfig { num_players: 6, stack: 20_000, sb: BB / 2, bb: BB };
    let (f, c) = (PlayerAction::Fold, PlayerAction::CheckCall);
    let raise = PlayerAction::RaiseTo;
    // (situation, the moves before the player to act, the cell's row in `shoves`, or none at the big blind's option)
    let situations: [(&str, Vec<PlayerAction>, Option<usize>); 12] = [
        ("unopened", vec![], Some(0)),
        ("facing an open", vec![raise(250)], Some(1)),
        ("facing an open jam", vec![raise(15_000)], Some(1)),
        ("facing a 3-bet", vec![raise(250), raise(800)], Some(2)),
        ("facing a 4-bet", vec![raise(250), raise(800), raise(1_900)], Some(2)),
        ("the big blind's option", vec![c, f, f, f, c], None),
        ("a limper facing an iso-raise", vec![c, raise(500), f, f, f, f], Some(1)),
        ("a limper facing a jam", vec![c, raise(15_000), f, f, f, f], Some(1)),
        ("an opener facing a 3-bet", vec![raise(250), raise(800), f, f, f, f], Some(2)),
        ("an opener facing a 3-bet jam", vec![raise(250), raise(15_000), f, f, f, f], Some(2)),
        ("a 3-bettor facing a 4-bet", vec![raise(250), raise(800), f, f, f, f, raise(2_000)], Some(2)),
        ("a 3-bettor facing a 4-bet jam", vec![raise(250), raise(800), f, f, f, f, raise(15_000)], Some(2)),
    ];
    let mut lines_covered = [[[false; 4]; 2]; 4];
    let mut bot_covered = [[[false; 4]; 2]; 4];
    let with_bot = m.facing_raise_lines.as_ref().is_some_and(|fl| fl.cont_bot.is_some());
    let mut rng = SmallRng::seed_from_u64(11);
    let mut deck: [Card; 52] = std::array::from_fn(|i| i as Card);
    let mut failed = Vec::new();
    let mut covered = [[false; 4]; 3];
    println!("W* model {path}: pooled over {DECKS} random hands × {DRAWS} draws per cell, computed vs sampled");
    println!("  {:24} {:>6}  {:>34}  {:>34}", "situation", "chips", "computed fold/call/sized/all in %", "sampled");
    for (name, before, row) in &situations {
        for &chips_bb in &BAND_CHIPS_BB {
            let (mut want, mut got) = ([0.0f64; 4], [0.0f64; 4]);
            for _ in 0..DECKS {
                deck.shuffle(&mut rng);
                // the seat to act after `before`, given that stack and the rest deep
                let seat = {
                    let mut h = Hand::new(&cfg, 0, deck);
                    before.iter().for_each(|&a| h.apply(a));
                    h.to_act()
                };
                let mut stacks = [cfg.stack; 6];
                stacks[seat] = chips_bb * BB;
                let mut h = Hand::new_with_stacks(&cfg, 0, deck, &stacks);
                before.iter().for_each(|&a| h.apply(a));
                assert_eq!(h.to_act(), seat);
                let chips = h.stack(seat) + h.hand_commit(seat);
                let band = SHOVE_BANDS_BB.iter().position(|&b| chips < b * BB).unwrap_or(SHOVE_BANDS_BB.len());
                if let Some(r) = row {
                    covered[*r][band] = true;
                }
                let facing = h.n_raises() > 0 && !h.can_check();
                let cell = facing.then(|| {
                    let depth = chips.min(h.current_bet());
                    let eff = SHOVE_BANDS_BB.iter().position(|&b| depth < b * BB).unwrap_or(SHOVE_BANDS_BB.len());
                    (preflop_line(&h, seat), usize::from(h.current_bet() >= 25 * BB), eff)
                });
                if let Some((l, s, b)) = cell {
                    lines_covered[l][s][b] = true;
                }
                // our bot at no seat (9), then, facing a raise with the bot multipliers set, our bot the raiser
                let bots: Vec<usize> = std::iter::once(9).chain(h.aggressor().filter(|_| with_bot && facing)).collect();
                for &bot in &bots {
                    if let (true, Some((l, s, b))) = (bot != 9, cell) {
                        bot_covered[l][s][b] = true;
                    }
                    let chances = preflop_move_chances(&m, &h, preflop_rank(h.hole(seat)), bot);
                    assert!((chances.iter().sum::<f64>() - 1.0).abs() < 1e-9, "{name} {chips_bb} bb: {chances:?}");
                    let mut seen = [0usize; 4];
                    for _ in 0..DRAWS {
                        seen[move_of(&h, intent_by(&m, &h, bot, &mut rng))] += 1;
                    }
                    for j in 0..4 {
                        let p = chances[j];
                        let share = seen[j] as f64 / DRAWS as f64;
                        let se = (p * (1.0 - p) / DRAWS as f64).sqrt();
                        if (share - p).abs() > 5.0 * se + 1e-4 {
                            failed.push(format!("{name} {chips_bb} bb bot {bot} move {j}: sampled {share:.4}, computed {p:.4}"));
                        }
                        want[j] += p / (DECKS * bots.len()) as f64;
                        got[j] += share / (DECKS * bots.len()) as f64;
                    }
                }
            }
            let pct = |v: [f64; 4]| v.map(|x| format!("{:7.3}", 100.0 * x)).join(" ");
            println!("  {name:24} {chips_bb:4} bb  {}  {}", pct(want), pct(got));
            for j in 0..4 {
                if (want[j] - got[j]).abs() > 0.003 {
                    failed.push(format!("{name} {chips_bb} bb move {j} pooled: sampled {:.4}, computed {:.4}", got[j], want[j]));
                }
            }
        }
    }
    assert!(covered.iter().flatten().all(|&x| x), "a shoves cell left unchecked: {covered:?}");
    if m.facing_raise_lines.is_some() {
        // every cell a decision can reach: facing under 25 bb the effective depth is under 25 bb too
        let reachable = |size: usize, band: usize| size == 1 || band == 0;
        let missed = (0..4).flat_map(|l| (0..2).flat_map(move |s| (0..4).map(move |b| (l, s, b))));
        let missed: Vec<_> = missed.filter(|&(l, s, b)| reachable(s, b) && !lines_covered[l][s][b]).collect();
        assert!(missed.is_empty(), "line cells (line, size, band) left unchecked: {missed:?}");
        if with_bot {
            let missed: Vec<_> = (0..4)
                .flat_map(|l| (0..2).flat_map(move |s| (0..4).map(move |b| (l, s, b))))
                .filter(|&(l, s, b)| reachable(s, b) && !bot_covered[l][s][b])
                .collect();
            assert!(missed.is_empty(), "facing-our-bot cells (line, size, band) left unchecked: {missed:?}");
        }
    }
    assert!(failed.is_empty(), "the engine strays from the move chances:\n{}", failed.join("\n"));
}
