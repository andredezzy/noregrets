//! Brasa players as a fixed opponent model, for restricted Nash response training
//! (`train --rnr-model brasa`) and evaluation. Measured on the hands of three accounts at Brasa's
//! 0.05/0.10 tables (Nov 2026, about 21k preflop and 30k postflop actions of opponents): they
//! limp two thirds of their hands, call two thirds of small raises and fold most of large ones.
//! A player reads its hand strength with noise; the strongest share of the read raises, the next
//! share continues, at the rates Brasa players raise, call and fold by street, players in the
//! hand and size faced. The raise lands on the abstract size nearest to theirs.

use crate::abstraction::{preflop_bucket, AbsAction, Abstraction};
use crate::cards::{rank, suit, Card};
use crate::engine::{Hand, PlayerAction, Street};
use crate::eval::{eval7, eval_hole_board};
use crate::search::{all_combos, combo_index, NUM_COMBOS};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::sync::OnceLock;

/// The rates and read noises a Brasa player acts by. Preflop, they are moment-matched in the simulator: a simulated
/// table's raise, call and fold shares by position and raise faced sit within a point of those of Brasa's players.
/// Postflop, they are fitted on Brasa's live hands read through the model (4,714 hands of account1, account2 and
/// account3 with an opponent past the flop, 2026-11-16 to 26): each opponent's possible holes are weighted by the
/// model's chance of the actions it took. Every context's thresholds (street, heads-up or multiway, unbet or the size
/// faced) are set so the model's chance of each action, given what each player did before in the hand, averages the
/// live share there; a context with under 30 live decisions takes its size's shares. The read's noise, power, share
/// of random reads and what a hand is ranked against are those under which the 5,350 holes the players showed are
/// likeliest. Brasa's players read their hands far more loosely than a pure strength order: they check and call with
/// strong hands and bet with nothing; facing a bet up to 3 pots, a tenth to a fifth of them continue whatever they
/// hold, and above 0.8 pots the rest judge their hand against hands that make a pair. Facing 3 pots or more, the read
/// is the one under which the callers' shown hands come closest to the live ones: sharp (noise 0.05), with a
/// twentieth calling 3 to 6 pots whatever they hold and a fiftieth calling more: the smallest share that takes most of
/// the likelihood random callers add (62% of it) while moving their callers' strength by a point. No one raises on a
/// guess. Their callers there hold two pairs or better in 32% of the model's hands against 37% of 141 shown, and their
/// raisers 83% against 93% of 15. Facing the bot's own bets of up to 3 pots they continue more than facing each
/// other's: those spots have thresholds of their own (`facing_bot`), fitted on the 3,101 decisions facing them, each pulled toward the share facing anyone else with the weight of 3 decisions.
/// Bigger bets of the bot are faced as anyone else's: 84 decisions cannot tell both how often and with what players
/// call them. Raise thresholds below zero let a strong hand
/// raise only when its read strays low. The trainer (`train --rnr-model brasa`) and the server's simulator play the
/// same model through [`intent`]; `BRASA_MODEL`, a JSON file of this shape, replaces the defaults in both.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Model {
    /// Unopened: (open, open or limp), as shares of hands.
    pub unopened: (f64, f64),
    /// Facing one raise, then two or more, by the raise's size (up to 3, 6, 12, 25, 50 big
    /// blinds and above): (re-raise, continue).
    pub facing_raise: [[(f64, f64); 6]; 2],
    /// The big blind's raise share when the pot comes to it unraised.
    pub bb_raise: f64,
    /// Postflop, unbet: the read thresholds of the bet sizes (s, m, l); heads-up then multiway, by street.
    pub unbet: [[[f64; 3]; 3]; 2],
    /// Postflop, facing a bet, by the call it takes (no more than the player's stack) against the pot before the bet
    /// ([`size_bucket`]: up to 0.4, 0.8, 1.5, 3 and 6 pots, and above): the read thresholds (raise, continue); heads-up
    /// then multiway, by street.
    pub facing: [[[(f64, f64); 6]; 3]; 2],
    /// The same, facing a bet the bot made (the seat the model plays against): Brasa's players continue more against
    /// the bot's bets of up to 3 pots than against each other's; above that the thresholds are `facing`'s.
    pub facing_bot: [[[(f64, f64); 6]; 3]; 2],
    /// The same, facing a raise after putting chips in on the street (a bet, a raise or a call before), whoever
    /// raised; None faces it as any bet. Live a flop bettor re-raised by up to 0.4 pots folded 4% of 312 times, by
    /// 0.4 to 0.8 pots 14% of 128 and by 0.8 to 1.5 pots 18% of 77, where `facing`'s thresholds for those sizes
    /// made it 17%, 31% and 36%: the search saw folds no one makes.
    #[serde(default)]
    pub facing_reraised: Option<[[[(f64, f64); 6]; 3]; 2]>,
    /// How far a read strays (0 strongest, 1 weakest), as the sd of a normal noise: preflop; postflop unbet; postflop
    /// facing each of the six sizes.
    pub preflop_noise: f64,
    pub unbet_noise: f64,
    pub facing_noise: [f64; 6],
    /// A postflop read is the hand's rank raised to this power before its noise: below 1, the strongest hands' reads
    /// spread apart and the middling ones' crowd together, as if a player knew a monster but not a medium hand.
    pub postflop_power: f64,
    /// The share of players who, facing a postflop bet of each of the six sizes, read their hand at random.
    pub facing_guess: [f64; 6],
    /// From this size faced on, a player ranks its hand against the hands that make a pair or better, the ones that
    /// bet that big, instead of against any hand.
    pub range_from: usize,
    /// From this size faced on, the players who read at random only call or fold: none raises a bet of 3 pots or
    /// more on a guess.
    pub guess_calls_from: usize,
    /// Preflop, facing a raise with an effective stack under [`SHORT_STACK_BB`]: the share who shove whatever they
    /// hold. Live (24-26/11) such stacks re-raise as often as deep ones, about 7%, but the 64 who showed held hands of
    /// median rank 0.24 against 0.10: about half their shoves are any two cards.
    #[serde(default = "short_shove_default")]
    pub short_shove: f64,
    /// Facing a bet that players ahead called on the street, size it against the pot before their calls (as the bet's
    /// first facer did) instead of the pot their calls grew. Live (25,578 hands to 2026-11-30) a player behind a
    /// caller continued about as often as the first facer of the same bet (3-6 pots 19% against 20%, 1.5-3 pots 31%
    /// against 28%), where m16, sizing it against the grown pot, read a 3-pot bet behind one caller as 0.75 pots and
    /// continued it 39% (41% at 1.5-3 pots). Off it stays out of the model's JSON, so the models before it keep their
    /// hashes.
    #[serde(default, skip_serializing_if = "is_false")]
    pub size_before_calls: bool,
    /// Preflop as a population of player types, each player one type for the whole hand (m21; see
    /// [`crate::brasa_types`]): when set, it replaces `unopened`, `facing_raise`, `bb_raise`, `preflop_noise` and
    /// `short_shove`; postflop stays this model's. Absent it stays out of the JSON, so earlier models keep their hashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preflop_types: Option<crate::brasa_types::PreflopTypes>,
    /// Preflop shoves by situation (unopened, facing one raise, facing two or more) and by the player's own chips
    /// ([`SHOVE_BANDS_BB`]: under 25, 60 and 100 big blinds, and above): (range, share, any), a read under `range`
    /// shoving with the chance `share` and any hand with the chance `any`. Set, it owns every preflop all in: no
    /// [`Model::short_shove`], and re-raises are sized, never all in. Live (11-30 to 12-03) players shove unopened
    /// at every depth (8.8% of decisions under 25 bb, 1.4% at 25-60 bb), 30-43% of 1,095 shown jams from the
    /// weakest 65% of hands, where the opens of 2-7 bb never shoved; and they shove over one raise at 60 bb or more
    /// 0.2-0.4% of the time against the re-raises' 1.0-1.25%. Off it stays out of the model's JSON, so the models
    /// before it keep their hashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shoves: Option<[[(f64, f64, f64); 4]; 3]>,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Below this effective stack (the player's chips against the raiser's, in big blinds) a Brasa player facing a raise
/// may shove any two cards ([`Model::short_shove`]).
pub const SHORT_STACK_BB: u32 = 25;

/// The depth bands of [`Model::shoves`]: the player's chips (its stack and what it put in the hand) under 25, 60 and
/// 100 big blinds, and above.
pub const SHOVE_BANDS_BB: [u32; 3] = [25, 60, 100];

fn short_shove_default() -> f64 {
    0.03
}

impl Default for Model {
    fn default() -> Self {
        Model {
            unopened: (0.13, 0.783),
            facing_raise: [
                [(0.083, 0.753), (0.068, 0.685), (0.059, 0.534), (0.01, 0.33), (0.01, 0.27), (0.0, 0.248)],
                [(0.21, 0.93), (0.032, 0.688), (0.012, 0.543), (0.011, 0.424), (0.001, 0.313), (0.001, 0.186)],
            ],
            bb_raise: 0.145,
            unbet: [
                [[0.104, 0.116, 0.173], [0.182, 0.15, 0.069], [0.158, 0.13, 0.155]],
                [[0.106, 0.082, 0.067], [0.126, 0.077, 0.057], [0.129, 0.081, 0.108]],
            ],
            facing: [
                [
                    [(0.174, 0.799), (0.153, 0.626), (0.256, 0.765), (0.189, 0.703), (-0.017, 0.675), (0.187, 0.488)],
                    [(0.161, 0.85), (0.042, 0.608), (0.121, 0.731), (0.052, 0.724), (0.215, 0.803), (0.139, 0.498)],
                    [(0.17, 0.737), (0.041, 0.606), (0.098, 0.667), (-0.129, 0.493), (0.212, 0.657), (0.151, 0.472)],
                ],
                [
                    [(0.147, 0.69), (0.053, 0.545), (0.159, 0.73), (0.035, 0.619), (0.225, 0.65), (-0.022, 0.602)],
                    [(0.083, 0.727), (0.039, 0.514), (0.096, 0.645), (0.098, 0.624), (0.301, 0.715), (0.199, 0.668)],
                    [(0.12, 0.597), (0.044, 0.417), (0.142, 0.518), (0.133, 0.54), (0.001, 0.436), (0.273, 0.581)],
                ],
            ],
            facing_bot: [
                [
                    [(-0.006, 0.974), (0.135, 0.621), (0.106, 0.742), (0.215, 0.747), (-0.017, 0.675), (0.187, 0.488)],
                    [(-0.194, 0.914), (0.135, 0.731), (0.223, 0.729), (-0.251, 0.762), (0.215, 0.803), (0.139, 0.498)],
                    [(-0.216, 0.79), (0.11, 0.672), (0.205, 0.701), (-0.348, 0.396), (0.212, 0.657), (0.151, 0.472)],
                ],
                [
                    [(0.059, 0.593), (0.061, 0.547), (0.121, 0.719), (0.224, 0.701), (0.225, 0.65), (-0.022, 0.602)],
                    [(0.034, 0.67), (0.082, 0.544), (0.058, 0.676), (0.018, 0.725), (0.301, 0.715), (0.199, 0.668)],
                    [(0.095, 0.527), (0.03, 0.399), (-0.248, 0.515), (-0.069, 0.264), (0.001, 0.436), (0.273, 0.581)],
                ],
            ],
            facing_reraised: None,
            preflop_noise: 0.08,
            unbet_noise: 0.3,
            facing_noise: [0.2, 0.2, 0.2, 0.2, 0.05, 0.05],
            postflop_power: 0.7,
            facing_guess: [0.2, 0.2, 0.1, 0.1, 0.05, 0.02],
            range_from: 2,
            guess_calls_from: 4,
            short_shove: short_shove_default(),
            size_before_calls: false,
            preflop_types: None,
            shoves: None,
        }
    }
}

/// The model in play: `BRASA_MODEL`'s, else the defaults.
pub fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| match std::env::var("BRASA_MODEL") {
        Ok(path) => {
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("BRASA_MODEL {path}: {e}"));
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("BRASA_MODEL {path}: {e}"))
        }
        Err(_) => Model::default(),
    })
}

pub const RAISE_SIZES_BB: [u32; 5] = [3, 6, 12, 25, 50];

/// The pot fractions their bets of size s, m and l stand for, and their opens in big blinds.
pub const BET_POTS: [f64; 3] = [0.33, 0.6, 1.0];
pub const OPEN_BB: [u32; 5] = [2, 3, 4, 5, 7];

// WARNING: with every re-raise past the 3-bet an all-in, the model never made the min-raise wars Brasa's players make
// (7.3% of live hands hold two or more of their raises preflop, 1.1% three or more: 3, 11.5, 20, 30, 42 bb), so the
// training never met those lines (2026-11-26).
/// Brasa's 3-bets (612 live, 24-26/11): the share that goes all in, then the others as multiples of the bet they
/// raise, at their 10th, 25th, 50th, 75th and 90th percentiles.
pub const THREE_BET_ALL_IN: f64 = 0.18;
pub const THREE_BET_X: [f64; 5] = [1.57, 1.67, 2.5, 3.5, 5.0];
/// The same for their 4-bets and later re-raises (183 live): mostly min-raises.
pub const FOUR_BET_ALL_IN: f64 = 0.22;
pub const FOUR_BET_X: [f64; 5] = [1.2, 1.33, 1.6, 2.5, 4.0];

/// The share of live re-raises below each of the `xs` percentiles.
const RERAISE_QUANTILES: [f64; 5] = [0.1, 0.25, 0.5, 0.75, 0.9];

/// One Brasa re-raise of the street's bet: all in with the chance `all_in`, else a multiple of the bet drawn from the
/// live percentiles `xs` (linear between them, flat beyond).
pub(crate) fn reraise(h: &Hand, all_in: f64, xs: &[f64; 5], rng: &mut SmallRng) -> Intent {
    if rng.random::<f64>() < all_in {
        return Intent::RaiseTo(u32::MAX);
    }
    let u = rng.random::<f64>();
    let q = RERAISE_QUANTILES;
    let x = if u <= q[0] {
        xs[0]
    } else if u >= q[4] {
        xs[4]
    } else {
        let i = (0..4).find(|&i| u <= q[i + 1]).unwrap_or(3);
        xs[i] + (xs[i + 1] - xs[i]) * (u - q[i]) / (q[i + 1] - q[i])
    };
    Intent::RaiseTo((f64::from(h.current_bet()) * x).round() as u32)
}

/// The runouts a postflop strength is estimated over ([`postflop_rank`]).
pub const STRENGTH_RUNOUTS: usize = 16;

// WARNING: with every bet above 0.8 pots one size, a model player continued against a 17-pot shove
// as often as against a pot bet, and the search shoved 130 bb into 7.5 with top pair, weak kicker
// (account1, 2026-11-24 03:02Z); Brasa's players fold 53% of pot bets and 79% of bets above 6 pots.
// And with a strict read, a model player who checked held almost no strong hand, so a shove into
// checks looked safe: it still shoved 94 bb into 4 with top pair, weak kicker, into a four-way
// limped pot (account2, 2026-11-23), where real players who check still hold two pairs and better.
/// The upper bounds of the sizes a bet is faced at, in pots before it; a bet above the last is
/// the sixth size.
pub const FACING_POTS: [f64; 5] = [0.4, 0.8, 1.5, 3.0, 6.0];

/// Brasa players' stacks at the start of a hand, in big blinds: every twentieth quantile of the 7,101 stacks of
/// account1, account2 and account3's opponents (2026-11-24 to 26), the lowest raised from 0.1 to 5. Median 122;
/// 4% under 40 and 27% over 200, so against our 100 the effective stack is ours in most hands, and a raiser
/// we face holds under 40 in 9% of our preflop decisions.
pub const STACK_QUANTILES_BB: [f64; 21] = [
    5.0, 32.0, 42.9, 52.1, 63.2, 73.5, 83.6, 94.0, 100.0, 107.2, 121.8, 137.9, 154.5, 168.4, 190.3, 213.0, 247.6,
    300.1, 387.2, 531.9, 1317.2,
];

/// A Brasa player's stack in chips at `bb` chips a big blind, at the share `u` (in [0, 1)) of
/// [`STACK_QUANTILES_BB`], linearly between its quantiles.
pub fn stack_at(u: f64, bb: u32) -> u32 {
    let steps = (STACK_QUANTILES_BB.len() - 1) as f64;
    let at = (u.clamp(0.0, 1.0) * steps).min(steps - 1e-9);
    let i = at.floor() as usize;
    let (lo, hi) = (STACK_QUANTILES_BB[i], STACK_QUANTILES_BB[i + 1]);
    ((lo + (hi - lo) * (at - i as f64)) * f64::from(bb)).round() as u32
}

/// A bet's size against the pot before it, as the index of the first [`FACING_POTS`] bound it is
/// within (5 above them all).
pub fn size_bucket(pots: f64) -> usize {
    FACING_POTS.iter().position(|&b| pots <= b).unwrap_or(FACING_POTS.len())
}

/// Share of preflop hands stronger than `hole` (by equity against one random hand).
pub fn preflop_rank(hole: [Card; 2]) -> f64 {
    static RANKS: OnceLock<Vec<f64>> = OnceLock::new();
    let ranks = RANKS.get_or_init(|| {
        let mut rng = SmallRng::seed_from_u64(0xB5A5_A000);
        let mut equity = vec![None; 169];
        let mut count = vec![0usize; 169];
        for a in 0..52u8 {
            for b in (a + 1)..52u8 {
                let class = preflop_bucket([a, b]) as usize;
                count[class] += 1;
                if equity[class].is_none() {
                    equity[class] = Some(equity_vs_random([a, b], &[], 4000, &mut rng));
                }
            }
        }
        let mut classes: Vec<usize> = (0..169).filter(|&c| count[c] > 0).collect();
        classes.sort_by(|&x, &y| equity[y].unwrap_or(0.0).total_cmp(&equity[x].unwrap_or(0.0)));
        let total: usize = count.iter().sum();
        let mut rank = vec![0.0; 169];
        let mut seen = 0usize;
        for c in classes {
            rank[c] = (seen as f64 + count[c] as f64 / 2.0) / total as f64;
            seen += count[c];
        }
        rank
    });
    ranks[preflop_bucket(hole) as usize]
}

/// Equity of `hole` on `board` against one random hand, over `runouts` random completions.
/// Stack-allocated; preserves the exact RNG draw sequence (used by `preflop_rank` and as the
/// reference implementation in tests).
fn equity_vs_random(hole: [Card; 2], board: &[Card], runouts: usize, rng: &mut SmallRng) -> f64 {
    let mut used = [false; 52];
    for &c in hole.iter().chain(board) {
        used[c as usize] = true;
    }
    let mut live = [0 as Card; 52];
    let mut live_len = 0usize;
    for c in 0..52u8 {
        if !used[c as usize] {
            live[live_len] = c;
            live_len += 1;
        }
    }
    let mut won = 0.0;
    let mut pick = [0 as Card; 7];
    let need = 2 + 5 - board.len();
    for _ in 0..runouts {
        let mut drawn = [0 as Card; 7];
        let mut dlen = 0usize;
        while dlen < need {
            let c = live[rng.random_range(0..live_len)];
            if !drawn[..dlen].contains(&c) {
                drawn[dlen] = c;
                dlen += 1;
            }
        }
        let opp = [drawn[0], drawn[1]];
        let mut full = [0 as Card; 5];
        full[..board.len()].copy_from_slice(board);
        full[board.len()..].copy_from_slice(&drawn[2..need]);
        pick[..5].copy_from_slice(&full);
        pick[5..].copy_from_slice(&hole);
        let ours = eval7(&pick);
        pick[5..].copy_from_slice(&opp);
        let theirs = eval7(&pick);
        won += match ours.cmp(&theirs) {
            std::cmp::Ordering::Greater => 1.0,
            std::cmp::Ordering::Equal => 0.5,
            std::cmp::Ordering::Less => 0.0,
        };
    }
    won / runouts as f64
}

/// A noisy read of `rank` (0 strongest, 1 weakest).
pub fn read(rank: f64, noise: f64, rng: &mut SmallRng) -> f64 {
    let (u, v): (f64, f64) = (rng.random::<f64>().max(1e-12), rng.random());
    rank + noise * (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// Exact single-rollout showdown probabilities for one hole combo on a fixed board.
#[derive(Clone, Copy, Default)]
struct ComboStrength {
    /// Exact P(ours > opp) against a uniform non-overlapping opponent hand and runout.
    w_any: f32,
    /// Exact P(ours >= opp) = w_any + t_any against any hand.
    wt_any: f32,
    /// Exact P(ours > opp | makes_a_pair(opp, board)).
    w_pair: f32,
    /// Exact P(ours >= opp | makes_a_pair(opp, board)).
    wt_pair: f32,
    /// Exact number of non-overlapping opponent combos satisfying `makes_a_pair(opp, board)`.
    pair_count: u16,
}

struct BoardStrengthTable {
    entries: Box<[ComboStrength; NUM_COMBOS]>,
}

#[derive(Clone, Copy, Default)]
struct SweepAcc {
    w_any: u32,
    t_any: u32,
    w_pair: u32,
    t_pair: u32,
}

/// Exact O(N log N) showdown sweep for all 1,081 legal combos on 5-card `board5`.
/// `is_pair[ci]` is evaluated on the root board (flop, turn, or river), matching the exact
/// conditioning of `postflop_rank_vs_pairs`.
fn sweep_river_5(board5: &[Card; 5], is_pair: &[bool; NUM_COMBOS], acc: &mut [SweepAcc; NUM_COMBOS]) {
    let combos = all_combos();
    let mut on_board = [false; 52];
    for &c in board5 {
        on_board[c as usize] = true;
    }
    let mut active = [(0u32, 0u16); 1081];
    let mut n_active = 0usize;
    for (ci, c) in combos.iter().enumerate() {
        if on_board[c[0] as usize] || on_board[c[1] as usize] {
            continue;
        }
        active[n_active] = (eval_hole_board(c, board5), ci as u16);
        n_active += 1;
    }
    debug_assert_eq!(n_active, 1081);
    active.sort_unstable_by_key(|&(v, _)| v);

    let mut below_total = 0u32;
    let mut card_below = [0u32; 52];
    let mut pair_below_total = 0u32;
    let mut pair_card_below = [0u32; 52];

    let mut card_group = [0u32; 52];
    let mut pair_card_group = [0u32; 52];

    let mut g_lo = 0usize;
    while g_lo < n_active {
        let val = active[g_lo].0;
        let mut g_hi = g_lo + 1;
        while g_hi < n_active && active[g_hi].0 == val {
            g_hi += 1;
        }
        let group_total = (g_hi - g_lo) as u32;
        let mut pair_group_total = 0u32;
        for &(_, ci_u16) in &active[g_lo..g_hi] {
            let ci = ci_u16 as usize;
            let c = combos[ci];
            card_group[c[0] as usize] += 1;
            card_group[c[1] as usize] += 1;
            if is_pair[ci] {
                pair_group_total += 1;
                pair_card_group[c[0] as usize] += 1;
                pair_card_group[c[1] as usize] += 1;
            }
        }
        for &(_, ci_u16) in &active[g_lo..g_hi] {
            let ci = ci_u16 as usize;
            let c = combos[ci];
            let (c0, c1) = (c[0] as usize, c[1] as usize);
            let a = &mut acc[ci];
            a.w_any += below_total - card_below[c0] - card_below[c1];
            a.t_any += group_total + 1 - card_group[c0] - card_group[c1];
            a.w_pair += pair_below_total - pair_card_below[c0] - pair_card_below[c1];
            a.t_pair += pair_group_total + u32::from(is_pair[ci]) - pair_card_group[c0] - pair_card_group[c1];
        }
        below_total += group_total;
        pair_below_total += pair_group_total;
        for &(_, ci_u16) in &active[g_lo..g_hi] {
            let ci = ci_u16 as usize;
            let c = combos[ci];
            let (c0, c1) = (c[0] as usize, c[1] as usize);
            card_below[c0] += 1;
            card_below[c1] += 1;
            card_group[c0] = 0;
            card_group[c1] = 0;
            if is_pair[ci] {
                pair_card_below[c0] += 1;
                pair_card_below[c1] += 1;
                pair_card_group[c0] = 0;
                pair_card_group[c1] = 0;
            }
        }
        g_lo = g_hi;
    }
}

fn root_pair_info(board: &[Card]) -> ([bool; NUM_COMBOS], [u16; NUM_COMBOS]) {
    let combos = all_combos();
    let mut on_board = [false; 52];
    for &c in board {
        on_board[c as usize] = true;
    }
    let board_cat = category(board);
    let mut is_pair = [false; NUM_COMBOS];
    let mut pair_total = 0u16;
    let mut pair_card = [0u16; 52];
    for (ci, &c) in combos.iter().enumerate() {
        if on_board[c[0] as usize] || on_board[c[1] as usize] {
            continue;
        }
        if makes_a_pair_with_cat(c, board, board_cat) {
            is_pair[ci] = true;
            pair_total += 1;
            pair_card[c[0] as usize] += 1;
            pair_card[c[1] as usize] += 1;
        }
    }
    let mut pair_count = [0u16; NUM_COMBOS];
    for (ci, &c) in combos.iter().enumerate() {
        if on_board[c[0] as usize] || on_board[c[1] as usize] {
            continue;
        }
        pair_count[ci] = pair_total + u16::from(is_pair[ci]) - pair_card[c[0] as usize] - pair_card[c[1] as usize];
    }
    (is_pair, pair_count)
}

fn finalize_table(
    acc: &[SweepAcc; NUM_COMBOS],
    pair_count: &[u16; NUM_COMBOS],
    any_denom: f64,
    pair_runouts_per_opp: f64,
) -> BoardStrengthTable {
    let mut entries = Box::new([ComboStrength::default(); NUM_COMBOS]);
    for ci in 0..NUM_COMBOS {
        let a = acc[ci];
        let pc = pair_count[ci];
        let w_any = (f64::from(a.w_any) / any_denom) as f32;
        let wt_any = (f64::from(a.w_any + a.t_any) / any_denom).min(1.0) as f32;
        let (w_pair, wt_pair) = if pc > 0 {
            let pd = f64::from(pc) * pair_runouts_per_opp;
            ((f64::from(a.w_pair) / pd) as f32, (f64::from(a.w_pair + a.t_pair) / pd).min(1.0) as f32)
        } else {
            (w_any, wt_any)
        };
        entries[ci] = ComboStrength { w_any, wt_any: wt_any.max(w_any), w_pair, wt_pair: wt_pair.max(w_pair), pair_count: pc };
    }
    BoardStrengthTable { entries }
}

fn build_river_strength_table(board5: &[Card; 5]) -> BoardStrengthTable {
    let (is_pair, pair_count) = root_pair_info(board5);
    let mut acc = [SweepAcc::default(); NUM_COMBOS];
    sweep_river_5(board5, &is_pair, &mut acc);
    // C(45, 2) = 990 non-overlapping opponent combos, 1 runout.
    finalize_table(&acc, &pair_count, 990.0, 1.0)
}

fn build_turn_strength_table(board4: &[Card; 4], parallel: bool) -> BoardStrengthTable {
    let (is_pair, pair_count) = root_pair_info(board4);
    let mut on_board = [false; 52];
    for &c in board4 {
        on_board[c as usize] = true;
    }
    let mut rem = [0 as Card; 48];
    let mut n = 0;
    for c in 0..52u8 {
        if !on_board[c as usize] {
            rem[n] = c;
            n += 1;
        }
    }
    debug_assert_eq!(n, 48);
    let acc = if parallel {
        rem.par_iter()
            .fold(
                || Box::new([SweepAcc::default(); NUM_COMBOS]),
                |mut local, &r| {
                    let b5 = [board4[0], board4[1], board4[2], board4[3], r];
                    sweep_river_5(&b5, &is_pair, &mut local);
                    local
                },
            )
            .reduce(
                || Box::new([SweepAcc::default(); NUM_COMBOS]),
                |mut a, b| {
                    for i in 0..NUM_COMBOS {
                        a[i].w_any += b[i].w_any;
                        a[i].t_any += b[i].t_any;
                        a[i].w_pair += b[i].w_pair;
                        a[i].t_pair += b[i].t_pair;
                    }
                    a
                },
            )
    } else {
        let mut local = Box::new([SweepAcc::default(); NUM_COMBOS]);
        for &r in &rem {
            let b5 = [board4[0], board4[1], board4[2], board4[3], r];
            sweep_river_5(&b5, &is_pair, &mut local);
        }
        local
    };
    // 46 river cards avoid hole * 990 opponent combos = 45,540; 44 river cards avoid hole U opp.
    finalize_table(&acc, &pair_count, 45_540.0, 44.0)
}

fn build_flop_strength_table(board3: &[Card; 3], parallel: bool) -> BoardStrengthTable {
    let (is_pair, pair_count) = root_pair_info(board3);
    let mut on_board = [false; 52];
    for &c in board3 {
        on_board[c as usize] = true;
    }
    let mut rem = [0 as Card; 49];
    let mut n = 0;
    for c in 0..52u8 {
        if !on_board[c as usize] {
            rem[n] = c;
            n += 1;
        }
    }
    debug_assert_eq!(n, 49);
    let acc = if parallel {
        (0..49usize)
            .into_par_iter()
            .fold(
                || Box::new([SweepAcc::default(); NUM_COMBOS]),
                |mut local, i| {
                    let t = rem[i];
                    for &r in &rem[i + 1..] {
                        let b5 = [board3[0], board3[1], board3[2], t, r];
                        sweep_river_5(&b5, &is_pair, &mut local);
                    }
                    local
                },
            )
            .reduce(
                || Box::new([SweepAcc::default(); NUM_COMBOS]),
                |mut a, b| {
                    for i in 0..NUM_COMBOS {
                        a[i].w_any += b[i].w_any;
                        a[i].t_any += b[i].t_any;
                        a[i].w_pair += b[i].w_pair;
                        a[i].t_pair += b[i].t_pair;
                    }
                    a
                },
            )
    } else {
        let mut local = Box::new([SweepAcc::default(); NUM_COMBOS]);
        for i in 0..49usize {
            let t = rem[i];
            for &r in &rem[i + 1..] {
                let b5 = [board3[0], board3[1], board3[2], t, r];
                sweep_river_5(&b5, &is_pair, &mut local);
            }
        }
        local
    };
    // C(47,2)=1081 opponent combos * C(45,2)=990 unordered (t,r) pairs = 1,070,190; 990 pairs avoid hole U opp.
    finalize_table(&acc, &pair_count, 1_070_190.0, 990.0)
}

/// Per-resolve exact board strength cache rooted at one postflop board.
///
/// Direct O(1) array indexing by dealt turn/river card with zero global locks, zero hashing, zero
/// suit canonicalization on lookup, and zero eviction thrashing across concurrent resolves or sims.
/// Freed immediately when the resolve returns.
pub struct SubgameBoardCache {
    inner: SubgameCacheInner,
}

enum SubgameCacheInner {
    River {
        board: [Card; 5],
        table: Box<BoardStrengthTable>,
    },
    Turn {
        board4: [Card; 4],
        turn_table: Box<BoardStrengthTable>,
        rivers: Box<[OnceLock<Box<BoardStrengthTable>>]>,
    },
    Flop {
        board3: [Card; 3],
        flop_table: Box<BoardStrengthTable>,
        turns: Box<[OnceLock<Box<BoardStrengthTable>>]>,
        rivers: Box<[OnceLock<Box<BoardStrengthTable>>]>,
    },
}

impl SubgameBoardCache {
    /// Build a cache rooted at `root_board` (flop, turn, or river), pre-warming the root board
    /// table (in parallel when `parallel` is true). Returns `None` for preflop boards.
    pub fn new(root_board: &[Card], parallel: bool) -> Option<Self> {
        let inner = match root_board.len() {
            5 => {
                let board = [root_board[0], root_board[1], root_board[2], root_board[3], root_board[4]];
                SubgameCacheInner::River {
                    board,
                    table: Box::new(build_river_strength_table(&board)),
                }
            }
            4 => {
                let board4 = [root_board[0], root_board[1], root_board[2], root_board[3]];
                let turn_table = Box::new(build_turn_strength_table(&board4, parallel));
                let rivers = (0..52).map(|_| OnceLock::new()).collect();
                SubgameCacheInner::Turn { board4, turn_table, rivers }
            }
            3 => {
                let board3 = [root_board[0], root_board[1], root_board[2]];
                let flop_table = Box::new(build_flop_strength_table(&board3, parallel));
                let turns = (0..52).map(|_| OnceLock::new()).collect();
                let rivers = (0..NUM_COMBOS).map(|_| OnceLock::new()).collect();
                SubgameCacheInner::Flop { board3, flop_table, turns, rivers }
            }
            _ => return None,
        };
        Some(SubgameBoardCache { inner })
    }

    #[inline]
    fn lookup(&self, hole: [Card; 2], board: &[Card]) -> Option<ComboStrength> {
        let ci = combo_index(hole[0], hole[1]);
        match &self.inner {
            SubgameCacheInner::River { board: b5, table } => {
                (board.len() == 5 && board == b5).then(|| table.entries[ci])
            }
            SubgameCacheInner::Turn { board4, turn_table, rivers } => match board.len() {
                4 if board == board4 => Some(turn_table.entries[ci]),
                5 if &board[..4] == board4 => {
                    let r = board[4];
                    let tbl = rivers[r as usize].get_or_init(|| {
                        let b5 = [board4[0], board4[1], board4[2], board4[3], r];
                        Box::new(build_river_strength_table(&b5))
                    });
                    Some(tbl.entries[ci])
                }
                _ => None,
            },
            SubgameCacheInner::Flop { board3, flop_table, turns, rivers } => match board.len() {
                3 if board == board3 => Some(flop_table.entries[ci]),
                4 if &board[..3] == board3 => {
                    let t = board[3];
                    let tbl = turns[t as usize].get_or_init(|| {
                        let b4 = [board3[0], board3[1], board3[2], t];
                        Box::new(build_turn_strength_table(&b4, false))
                    });
                    Some(tbl.entries[ci])
                }
                5 if &board[..3] == board3 => {
                    let tr = combo_index(board[3], board[4]);
                    let tbl = rivers[tr].get_or_init(|| {
                        let b5 = [board3[0], board3[1], board3[2], board[3], board[4]];
                        Box::new(build_river_strength_table(&b5))
                    });
                    Some(tbl.entries[ci])
                }
                _ => None,
            },
        }
    }
}

thread_local! {
    static ACTIVE_SUBGAME: Cell<*const SubgameBoardCache> = const { Cell::new(std::ptr::null()) };
}

struct ActiveSubgameGuard {
    prev: *const SubgameBoardCache,
}

impl Drop for ActiveSubgameGuard {
    fn drop(&mut self) {
        ACTIVE_SUBGAME.with(|c| c.set(self.prev));
    }
}

/// Bind `cache` on the current thread for the duration of `f` (panic-safe RAII guard).
#[inline]
pub fn with_subgame_cache<R>(cache: Option<&SubgameBoardCache>, f: impl FnOnce() -> R) -> R {
    let ptr = cache.map_or(std::ptr::null(), |c| c as *const SubgameBoardCache);
    let prev = ACTIVE_SUBGAME.with(|c| c.replace(ptr));
    let _guard = ActiveSubgameGuard { prev };
    f()
}

#[inline]
fn active_board_strength(hole: [Card; 2], board: &[Card]) -> Option<ComboStrength> {
    ACTIVE_SUBGAME.with(|cell| {
        let ptr = cell.get();
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `with_subgame_cache` binds a live `&SubgameBoardCache` for the exact dynamic
        // scope of its closure and restores the previous pointer on drop (even during unwind).
        unsafe { (*ptr).lookup(hole, board) }
    })
}

#[inline]
fn sample_trinomial(w: f32, wt: f32, rng: &mut SmallRng) -> f64 {
    let mut won = 0.0f64;
    for _ in 0..STRENGTH_RUNOUTS {
        let u: f32 = rng.random();
        if u < w {
            won += 1.0;
        } else if u < wt {
            won += 0.5;
        }
    }
    1.0 - won / STRENGTH_RUNOUTS as f64
}

/// A postflop hand's strength as a rank: 1 minus its equity against one random hand, over
/// [`STRENGTH_RUNOUTS`] i.i.d. completions (sampled from the exact per-board showdown table inside
/// a subgame resolve, or direct stack-only MC for one-off calls outside a resolve).
pub fn postflop_rank(hole: [Card; 2], board: &[Card], rng: &mut SmallRng) -> f64 {
    if (3..=5).contains(&board.len()) {
        if let Some(entry) = active_board_strength(hole, board) {
            return sample_trinomial(entry.w_any, entry.wt_any, rng);
        }
    }
    1.0 - equity_vs_random(hole, board, STRENGTH_RUNOUTS, rng)
}

/// A hand category (`eval`'s: 0 high card to 8 straight flush) of 3 to 7 cards.
fn category(cards: &[Card]) -> u32 {
    if let Ok(seven) = <[Card; 7]>::try_from(cards) {
        return eval7(&seven) >> 20;
    }
    let mut counts = [0u8; 13];
    let mut suits = [0u8; 4];
    let mut mask = 0u16;
    for &c in cards {
        counts[usize::from(rank(c))] += 1;
        suits[usize::from(suit(c))] += 1;
        mask |= 1 << rank(c);
    }
    let flush = suits.iter().any(|&n| n >= 5);
    let straight = mask & 0b1_0000_0000_1111 == 0b1_0000_0000_1111 || (0..=8).any(|lo| (mask >> lo) & 0b11111 == 0b11111);
    let trips = counts.iter().filter(|&&n| n == 3).count();
    let pairs = counts.iter().filter(|&&n| n == 2).count();
    match () {
        _ if straight && flush => 8,
        _ if counts.contains(&4) => 7,
        _ if trips >= 1 && (pairs >= 1 || trips >= 2) => 6,
        _ if flush => 5,
        _ if straight => 4,
        _ if trips >= 1 => 3,
        _ if pairs >= 2 => 2,
        _ if pairs == 1 => 1,
        _ => 0,
    }
}

/// Whether `hole` makes a pair or better of its own on `board`, given precomputed `board_cat = category(board)`.
#[inline]
fn makes_a_pair_with_cat(hole: [Card; 2], board: &[Card], board_cat: u32) -> bool {
    let mut all = [0 as Card; 7];
    all[..board.len()].copy_from_slice(board);
    all[board.len()..board.len() + 2].copy_from_slice(&hole);
    let cat = category(&all[..board.len() + 2]);
    let pocket = rank(hole[0]) == rank(hole[1]);
    let hits = hole.iter().any(|&c| board.iter().any(|&b| rank(b) == rank(c)));
    match cat {
        0 => false,
        1 | 2 => pocket || hits || board_cat == 0,
        3 => pocket || hits,
        _ => !(board.len() == 5 && board_cat >= 4 && cat == board_cat),
    }
}

/// Whether `hole` makes a pair or better of its own on `board`: the board's own pairs, trips, straight or flush don't
/// count.
pub fn makes_a_pair(hole: [Card; 2], board: &[Card]) -> bool {
    makes_a_pair_with_cat(hole, board, category(board))
}

/// Random holes drawn for one that makes a pair before [`postflop_rank_vs_pairs`] gives up on the board.
pub const PAIR_DRAWS: usize = 400;

/// Direct stack-only Monte Carlo `postflop_rank_vs_pairs` for one-off calls outside a subgame resolve
/// (and as the reference implementation in equivalence tests).
fn postflop_rank_vs_pairs_mc(hole: [Card; 2], board: &[Card], rng: &mut SmallRng) -> f64 {
    let mut used = [false; 52];
    for &c in hole.iter().chain(board) {
        used[c as usize] = true;
    }
    let mut live = [0 as Card; 52];
    let mut live_len = 0usize;
    for c in 0..52u8 {
        if !used[c as usize] {
            live[live_len] = c;
            live_len += 1;
        }
    }
    let board_cat = category(board);
    let mut won = 0.0;
    let mut pick = [0 as Card; 7];
    for _ in 0..STRENGTH_RUNOUTS {
        let drawn = (0..PAIR_DRAWS).find_map(|_| {
            let (a, b) = (live[rng.random_range(0..live_len)], live[rng.random_range(0..live_len)]);
            (a != b && makes_a_pair_with_cat([a, b], board, board_cat)).then_some([a, b])
        });
        let Some(opp) = drawn else {
            return 1.0 - equity_vs_random(hole, board, STRENGTH_RUNOUTS, rng);
        };
        let mut full = [0 as Card; 5];
        full[..board.len()].copy_from_slice(board);
        let mut n = board.len();
        while n < 5 {
            let c = live[rng.random_range(0..live_len)];
            if !opp.contains(&c) && !full[board.len()..n].contains(&c) {
                full[n] = c;
                n += 1;
            }
        }
        pick[..5].copy_from_slice(&full);
        pick[5..].copy_from_slice(&hole);
        let ours = eval7(&pick);
        pick[5..].copy_from_slice(&opp);
        let theirs = eval7(&pick);
        won += match ours.cmp(&theirs) {
            std::cmp::Ordering::Greater => 1.0,
            std::cmp::Ordering::Equal => 0.5,
            std::cmp::Ordering::Less => 0.0,
        };
    }
    1.0 - won / STRENGTH_RUNOUTS as f64
}

/// [`postflop_rank`] against a hand that makes a pair or better on the board instead of any hand; against any hand
/// on a board where hardly any does (a straight or flush on the board that few holes beat with a better category).
/// Uses the exact per-board showdown distribution inside a subgame resolve (matching the exact [`PAIR_DRAWS`]
/// fallback probability) and direct stack-only MC outside a resolve.
pub fn postflop_rank_vs_pairs(hole: [Card; 2], board: &[Card], rng: &mut SmallRng) -> f64 {
    debug_assert!((3..=5).contains(&board.len()));
    let Some(entry) = active_board_strength(hole, board) else {
        return postflop_rank_vs_pairs_mc(hole, board, rng);
    };
    if entry.pair_count == 0 {
        return sample_trinomial(entry.w_any, entry.wt_any, rng);
    }
    if entry.pair_count <= 48 {
        let live_len = (52 - 2 - board.len()) as f64;
        let q = (2.0 * f64::from(entry.pair_count)) / (live_len * live_len);
        let p_fail = (1.0 - q).powi(PAIR_DRAWS as i32);
        if p_fail > 1e-12 {
            let mut won = 0.0f64;
            for _ in 0..STRENGTH_RUNOUTS {
                if rng.random::<f64>() < p_fail {
                    return sample_trinomial(entry.w_any, entry.wt_any, rng);
                }
                let u: f32 = rng.random();
                if u < entry.w_pair {
                    won += 1.0;
                } else if u < entry.wt_pair {
                    won += 0.5;
                }
            }
            return 1.0 - won / STRENGTH_RUNOUTS as f64;
        }
    }
    sample_trinomial(entry.w_pair, entry.wt_pair, rng)
}

/// What a Brasa player at `h` (its seat `h.to_act()`) means to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Intent {
    /// Fold facing a bet, check when it can.
    Fold,
    CheckCall,
    /// Raise or bet to this street total, in chips (`u32::MAX` all in).
    RaiseTo(u32),
}

/// The decision of a Brasa player at `h`: the strongest share of its noisy read raises, the next
/// share continues, at the model's rates for the street, the players in the hand, the size faced
/// and whether the bet faced is the bot's (`bot`, the seat the model plays against).
pub fn intent(h: &Hand, bot: usize, rng: &mut SmallRng) -> Intent {
    intent_by(model(), h, bot, rng)
}

/// [`intent`] by the rates of `m`: a player who acts unlike the model in play (the simulator's
/// opponents, to test what the model's errors cost).
pub fn intent_by(m: &Model, h: &Hand, bot: usize, rng: &mut SmallRng) -> Intent {
    let p = h.to_act();
    let bb = h.big_blind();
    if h.street() == Street::Preflop {
        if let Some(types) = &m.preflop_types {
            return types.intent(h, bot, rng);
        }
        let r = read(preflop_rank(h.hole(p)), m.preflop_noise, rng);
        if h.can_check() {
            return if r < m.bb_raise {
                Intent::RaiseTo(OPEN_BB[rng.random_range(0..OPEN_BB.len())] * bb + h.current_bet())
            } else {
                Intent::CheckCall
            };
        }
        let raises = usize::from(h.n_raises());
        let chips = |s: usize| h.stack(s) + h.hand_commit(s);
        if let Some(shoves) = &m.shoves {
            let band = SHOVE_BANDS_BB.iter().position(|&b| chips(p) < b * bb).unwrap_or(SHOVE_BANDS_BB.len());
            let (range, share, any) = shoves[raises.min(2)][band];
            if rng.random::<f64>() < any || (r < range && rng.random::<f64>() < share) {
                return Intent::RaiseTo(u32::MAX);
            }
        } else if let Some(a) = h.aggressor().filter(|_| raises > 0) {
            if chips(p).min(chips(a)) < SHORT_STACK_BB * bb && rng.random::<f64>() < m.short_shove {
                return Intent::RaiseTo(u32::MAX);
            }
        }
        let sized = m.shoves.is_some();
        let (raise, cont) = if raises == 0 {
            m.unopened
        } else {
            let size = h.current_bet() / bb;
            let z = RAISE_SIZES_BB.iter().position(|&b| size < b).unwrap_or(RAISE_SIZES_BB.len());
            m.facing_raise[(raises - 1).min(1)][z]
        };
        return if r >= cont {
            Intent::Fold
        } else if r >= raise {
            Intent::CheckCall
        } else if raises == 0 {
            Intent::RaiseTo(OPEN_BB[rng.random_range(0..OPEN_BB.len())] * bb)
        } else if raises == 1 {
            reraise(h, if sized { 0.0 } else { THREE_BET_ALL_IN }, &THREE_BET_X, rng)
        } else {
            reraise(h, if sized { 0.0 } else { FOUR_BET_ALL_IN }, &FOUR_BET_X, rng)
        };
    }
    match postflop_read(m, h, bot) {
        PostflopRead::Unbet { rates, noise, bets } => {
            let r = read(postflop_rank(h.hole(p), h.board(), rng).max(0.0).powf(m.postflop_power), noise, rng);
            if r >= rates.iter().sum::<f64>() {
                return Intent::CheckCall;
            }
            let z = if r < rates[2] {
                2
            } else if r < rates[2] + rates[1] {
                1
            } else {
                0
            };
            Intent::RaiseTo(bets[z])
        }
        PostflopRead::Facing { raise, cont, noise, guess, guess_calls, vs_pairs, raise_to } => {
            let guess = rng.random::<f64>() < guess;
            let r = if guess {
                rng.random::<f64>()
            } else {
                let strength = if vs_pairs { postflop_rank_vs_pairs } else { postflop_rank };
                read(strength(h.hole(p), h.board(), rng).max(0.0).powf(m.postflop_power), noise, rng)
            };
            if r >= cont {
                Intent::Fold
            } else if r >= raise || (guess && guess_calls) {
                Intent::CheckCall
            } else {
                Intent::RaiseTo(raise_to)
            }
        }
    }
}

/// Everything a Brasa player's postflop decision at a spot sets before it draws: the thresholds its read is compared
/// with, the read's noise, and the sizes it would bet. [`intent_by`] draws from it; [`unbet_shares`] and
/// [`facing_shares`] give the chances of what it draws exactly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PostflopRead {
    /// Nothing to call: a read below `rates[2]` bets large, below `rates[2] + rates[1]` medium, below the three's sum
    /// small, and checks above it. `bets` are the street totals of the small, medium and large bets.
    Unbet { rates: [f64; 3], noise: f64, bets: [u32; 3] },
    /// Facing a bet: a read below `raise` raises to `raise_to`, below `cont` continues, and folds above it. A share
    /// `guess` of players read at random, and only call or fold then when `guess_calls`; `vs_pairs` ranks the hand
    /// against the hands that make a pair ([`postflop_rank_vs_pairs`]) instead of any hand.
    Facing { raise: f64, cont: f64, noise: f64, guess: f64, guess_calls: bool, vs_pairs: bool, raise_to: u32 },
}

/// The read a Brasa player of model `m` makes postflop at `h` (its seat `h.to_act()`), facing the bot's seat `bot`.
pub fn postflop_read(m: &Model, h: &Hand, bot: usize) -> PostflopRead {
    let p = h.to_act();
    let table = usize::from(h.live_count() > 2);
    let st = match h.street() {
        Street::Flop => 0,
        Street::Turn => 1,
        _ => 2,
    };
    let pot = f64::from(h.pot());
    if h.to_call() == 0 {
        return PostflopRead::Unbet {
            rates: m.unbet[table][st],
            noise: m.unbet_noise,
            bets: std::array::from_fn(|z| (BET_POTS[z] * pot).round() as u32),
        };
    }
    // WARNING: a short stack facing a shove risks only what it holds: account2's 140 bb shove into 15.7 with king high
    // was a 2.9-pot call to the 50 bb stack that called it with bottom pair (2026-11-26 00:41Z), and every called
    // K3-kind shove live had come from such a stack. Sized by the whole bet, the model folded them as if facing 9 pots.
    let bet = f64::from(h.to_call());
    let call = bet.min(f64::from(h.stack(p)));
    let called = if m.size_before_calls { f64::from(h.called()) } else { 0.0 };
    let size = size_bucket(call / (pot - bet - called).max(1.0));
    let facing = match &m.facing_reraised {
        Some(reraised) if h.street_commit(p) > 0 => reraised,
        _ if h.aggressor() == Some(bot) => &m.facing_bot,
        _ => &m.facing,
    };
    let (raise, cont) = facing[table][st][size];
    PostflopRead::Facing {
        raise,
        cont,
        noise: m.facing_noise[size],
        guess: m.facing_guess[size],
        guess_calls: size >= m.guess_calls_from,
        vs_pairs: size >= m.range_from,
        raise_to: h.current_bet().saturating_mul(3),
    }
}

/// The chance of each preflop move of the player to act at `h` (fold, check or call, raise) with a hand of preflop
/// rank `rank`, under [`intent_by`]'s rates for `m`: its read is the rank plus a normal noise, so each move is the
/// normal chance of the read falling between the move's thresholds, and a short stack's shove whatever it holds is
/// added to the raise. A raise the player cannot make is a call, as the engine plays it; the raise's size is left
/// out, as it does not depend on the hand. With it, the hands a player holds given what it did are weighed exactly,
/// where the simulator would sample them ([`preflop_move_chances`] with the sized raise and the all in summed).
pub fn preflop_likelihood(m: &Model, h: &Hand, rank: f64) -> [f64; 3] {
    let [fold, call, sized, all_in] = preflop_move_chances(m, h, rank);
    [fold, call, sized + all_in]
}

/// [`preflop_likelihood`] with the raise split in two: (fold, call, a sized raise, all in). All in: a short stack's
/// shove ([`Model::short_shove`]) and a re-raise's all-in share ([`THREE_BET_ALL_IN`], [`FOUR_BET_ALL_IN`]), or, when
/// the model sets them, [`Model::shoves`] alone; a sized raise that happens to cover the stack counts as sized. A raise
/// the player cannot make is a call.
pub fn preflop_move_chances(m: &Model, h: &Hand, rank: f64) -> [f64; 4] {
    let below = |t: f64| normal_below(t - rank, m.preflop_noise);
    let can_raise = h.raise_bounds().is_some();
    let moves = |fold: f64, call: f64, sized: f64, all_in: f64| {
        if can_raise { [fold, call, sized, all_in] } else { [fold, call + sized + all_in, 0.0, 0.0] }
    };
    if h.can_check() {
        let raise = below(m.bb_raise);
        return moves(0.0, 1.0 - raise, raise, 0.0);
    }
    let p = h.to_act();
    let bb = h.big_blind();
    let raises = usize::from(h.n_raises());
    let chips = |s: usize| h.stack(s) + h.hand_commit(s);
    // (any, share, range): a shove of any hand, and of a read under `range` with the chance `share`
    let (any, share, range) = match &m.shoves {
        Some(cells) => {
            let band = SHOVE_BANDS_BB.iter().position(|&b| chips(p) < b * bb).unwrap_or(SHOVE_BANDS_BB.len());
            let (range, share, any) = cells[raises.min(2)][band];
            (any, share, range)
        }
        None => {
            let short = h.aggressor().filter(|_| raises > 0).is_some_and(|a| chips(p).min(chips(a)) < SHORT_STACK_BB * bb);
            (if short { m.short_shove } else { 0.0 }, 0.0, 0.0)
        }
    };
    let (raise, cont) = if raises == 0 {
        m.unopened
    } else {
        let size = h.current_bet() / bb;
        let z = RAISE_SIZES_BB.iter().position(|&b| size < b).unwrap_or(RAISE_SIZES_BB.len());
        m.facing_raise[(raises - 1).min(1)][z]
    };
    let raise = raise.min(cont);
    // the chance the read lands in [lo, hi) and no ranged shove takes it
    let kept = |lo: f64, hi: f64| (below(hi) - below(lo)) - share * (below(hi.min(range)) - below(lo.min(range)));
    let rest = 1.0 - any;
    let raised = rest * kept(f64::NEG_INFINITY, raise);
    let all_in_share = if m.shoves.is_some() || raises == 0 {
        0.0
    } else if raises == 1 {
        THREE_BET_ALL_IN
    } else {
        FOUR_BET_ALL_IN
    };
    moves(
        rest * kept(cont, f64::INFINITY),
        rest * kept(raise, cont),
        raised * (1.0 - all_in_share),
        any + rest * share * below(range) + raised * all_in_share,
    )
}

/// The chance a normal of mean 0 and deviation `sd` falls below `x` (a step at 0 when `sd` is 0).
fn normal_below(x: f64, sd: f64) -> f64 {
    if sd <= 0.0 {
        return if x > 0.0 { 1.0 } else { 0.0 };
    }
    0.5 * erfc(-x / (sd * std::f64::consts::SQRT_2))
}

/// The complementary error function, to a relative error under 1.2e-7 (Numerical Recipes' Chebyshev fit).
fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07 + t * (-1.135_203_98 + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let r = t * poly.exp();
    if x >= 0.0 {
        r
    } else {
        2.0 - r
    }
}

/// The outcomes of [`STRENGTH_RUNOUTS`] runouts, each won `2` half-points, tied `1` or lost `0`: entry `j` is the chance
/// they sum to `j` half-points, the rank `1 - j / RANK_OUTCOMES - 1` of [`postflop_rank`].
pub const RANK_OUTCOMES: usize = 2 * STRENGTH_RUNOUTS + 1;

/// The chance of each strength [`postflop_rank`] (or [`postflop_rank_vs_pairs`]) estimates for a hand whose runouts
/// each win with `win` and tie with `tie`: the runouts are independent draws, so the estimate is their trinomial sum.
pub fn rank_outcomes(win: f64, tie: f64) -> [f64; RANK_OUTCOMES] {
    let lose = (1.0 - win - tie).max(0.0);
    let mut dist = [0.0; RANK_OUTCOMES];
    dist[0] = 1.0;
    for n in 0..STRENGTH_RUNOUTS {
        for j in (0..=2 * (n + 1)).rev() {
            let mut p = dist[j] * lose;
            if j >= 1 {
                p += dist[j - 1] * tie;
            }
            if j >= 2 {
                p += dist[j - 2] * win;
            }
            dist[j] = p;
        }
    }
    dist
}

/// The rank behind each entry of [`rank_outcomes`], raised to `power` as the read raises it.
pub fn outcome_strengths(power: f64) -> [f64; RANK_OUTCOMES] {
    let half_points = (RANK_OUTCOMES - 1) as f64;
    std::array::from_fn(|j| (1.0 - j as f64 / half_points).max(0.0).powf(power))
}

/// The chance a read of noise `noise` falls below `x`, over a strength drawn from `outcomes` at `strengths`.
fn read_below(outcomes: &[f64; RANK_OUTCOMES], strengths: &[f64; RANK_OUTCOMES], noise: f64, x: f64) -> f64 {
    outcomes
        .iter()
        .zip(strengths)
        .filter(|(&p, _)| p > 0.0)
        .map(|(&p, &y)| p * if noise > 0.0 { normal_cdf((x - y) / noise) } else { f64::from(u8::from(y < x)) })
        .sum()
}

/// The standard normal's distribution function: W. J. Cody's rational erfc (`erfc_cody`), within 1e-15.
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * erfc_cody(-z / std::f64::consts::SQRT_2)
}

/// erfc by W. J. Cody's rational Chebyshev approximations (Math. Comp. 23, 1969), as in his CALERF.
fn erfc_cody(x: f64) -> f64 {
    const A: [f64; 5] = [3.161_123_743_870_565_6, 113.864_154_151_050_16, 377.485_237_685_302_0, 3_209.377_589_138_469_5, 0.185_777_706_184_603_15];
    const B: [f64; 4] = [23.601_290_952_344_122, 244.024_637_934_444_17, 1_282.616_526_077_372_3, 2_844.236_833_439_170_6];
    const C: [f64; 9] = [
        0.564_188_496_988_670_1,
        8.883_149_794_388_376,
        66.119_190_637_141_63,
        298.635_138_197_400_1,
        881.952_221_241_769_1,
        1_712.047_612_634_070_7,
        2_051.078_377_826_071_5,
        1_230.339_354_797_997_2,
        2.153_115_354_744_038_3e-8,
    ];
    const D: [f64; 8] = [
        15.744_926_110_709_835,
        117.693_950_891_312_5,
        537.181_101_862_009_9,
        1_621.389_574_566_690_2,
        3_290.799_235_733_459_7,
        4_362.619_090_143_247,
        3_439.367_674_143_721_6,
        1_230.339_354_803_749_4,
    ];
    const P: [f64; 6] = [0.305_326_634_961_232_36, 0.360_344_899_949_804_4, 0.125_781_726_111_229_25, 0.016_083_785_148_742_275, 6.587_491_615_298_378e-4, 0.016_315_387_137_302_097];
    const Q: [f64; 5] = [2.568_520_192_289_822, 1.872_952_849_923_460_4, 0.527_905_102_951_428_4, 0.060_518_341_312_441_32, 0.002_335_204_976_268_691_8];
    const SQRPI: f64 = 0.564_189_583_547_756_3;
    let y = x.abs();
    let r = if y <= 0.468_75 {
        let z = if y > 1.11e-16 { y * y } else { 0.0 };
        let mut num = A[4] * z;
        let mut den = z;
        for i in 0..3 {
            num = (num + A[i]) * z;
            den = (den + B[i]) * z;
        }
        let erf = x * (num + A[3]) / (den + B[3]);
        return 1.0 - erf;
    } else if y <= 4.0 {
        let mut num = C[8] * y;
        let mut den = y;
        for i in 0..7 {
            num = (num + C[i]) * y;
            den = (den + D[i]) * y;
        }
        let r = (num + C[7]) / (den + D[7]);
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        (-ysq * ysq).exp() * (-del).exp() * r
    } else if y < 26.543 {
        let z = 1.0 / (y * y);
        let mut num = P[5] * z;
        let mut den = z;
        for i in 0..4 {
            num = (num + P[i]) * z;
            den = (den + Q[i]) * z;
        }
        let r = z * (num + P[4]) / (den + Q[4]);
        let r = (SQRPI - r) / y;
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        (-ysq * ysq).exp() * (-del).exp() * r
    } else {
        0.0
    };
    if x < 0.0 {
        2.0 - r
    } else {
        r
    }
}

/// The exact chances of what [`intent_by`] draws at an unbet spot of `read` (a [`PostflopRead::Unbet`]) for a hand
/// whose strength estimate falls on `outcomes` ([`rank_outcomes`] of [`postflop_rank`]'s runouts), the read's strength
/// raised to `power`: [check, small bet, medium bet, large bet].
pub fn unbet_shares(rates: [f64; 3], noise: f64, power: f64, outcomes: &[f64; RANK_OUTCOMES]) -> [f64; 4] {
    let strengths = outcome_strengths(power);
    let below = |x: f64| read_below(outcomes, &strengths, noise, x);
    let sum = rates.iter().sum::<f64>();
    let (large, medium) = (rates[2], rates[2] + rates[1]);
    let all = below(sum);
    [
        1.0 - all,
        (all - below(large.max(medium))).max(0.0),
        (below(sum.min(medium)) - below(large)).max(0.0),
        below(sum.min(large)),
    ]
}

/// The exact chances of what [`intent_by`] draws facing a bet with thresholds `raise` and `cont`, the read's `noise`,
/// a share `guess` of random reads that only call or fold when `guess_calls`, for a hand whose strength estimate falls
/// on `outcomes` (of [`postflop_rank_vs_pairs`] when the read is `vs_pairs`), raised to `power`: [fold, call, raise].
#[allow(clippy::too_many_arguments)]
pub fn facing_shares(
    raise: f64,
    cont: f64,
    noise: f64,
    guess: f64,
    guess_calls: bool,
    power: f64,
    outcomes: &[f64; RANK_OUTCOMES],
) -> [f64; 3] {
    let strengths = outcome_strengths(power);
    let below = |x: f64| read_below(outcomes, &strengths, noise, x);
    let read_raise = below(raise.min(cont));
    let read_cont = below(cont);
    let read_call = (read_cont - below(raise)).max(0.0);
    let uniform = |x: f64| x.clamp(0.0, 1.0);
    let (guess_raise, guess_call) = if guess_calls {
        (0.0, uniform(cont))
    } else {
        (uniform(raise.min(cont)), (uniform(cont) - uniform(raise)).max(0.0))
    };
    let guess_fold = 1.0 - uniform(cont);
    [
        (1.0 - guess) * (1.0 - read_cont) + guess * guess_fold,
        (1.0 - guess) * read_call + guess * guess_call,
        (1.0 - guess) * read_raise + guess * guess_raise,
    ]
}

/// The abstract raise on `acts` whose concrete total lands nearest `target`, or check/call when
/// the menu has none.
fn nearest_raise(h: &Hand, acts: &[AbsAction], abs: &Abstraction, target: u32) -> AbsAction {
    acts.iter()
        .filter_map(|&a| match abs.concrete(h, a) {
            PlayerAction::RaiseTo(to) => Some((a, to.abs_diff(target))),
            _ => None,
        })
        .min_by_key(|&(_, d)| d)
        .map_or(AbsAction::CheckCall, |(a, _)| a)
}

fn fold_or_check(h: &Hand, acts: &[AbsAction]) -> AbsAction {
    if h.can_check() || !acts.contains(&AbsAction::Fold) {
        AbsAction::CheckCall
    } else {
        AbsAction::Fold
    }
}

/// The action a Brasa player takes at `h` on the abstraction's menu: its [`intent`], a raise
/// landing on the abstract size nearest to its own.
pub fn action(h: &Hand, bot: usize, abs: &Abstraction, rng: &mut SmallRng) -> AbsAction {
    action_by(model(), h, bot, abs, rng)
}

/// [`action`] by the rates of `m`: a server's second model, which a request names, instead of the one in play.
pub fn action_by(m: &Model, h: &Hand, bot: usize, abs: &Abstraction, rng: &mut SmallRng) -> AbsAction {
    let acts = abs.abstract_actions(h);
    action_by_acts(m, h, bot, abs, &acts, rng)
}

/// [`action_by`] when the caller already computed `acts = abs.abstract_actions(h)`.
pub fn action_by_acts(
    m: &Model,
    h: &Hand,
    bot: usize,
    abs: &Abstraction,
    acts: &[AbsAction],
    rng: &mut SmallRng,
) -> AbsAction {
    match intent_by(m, h, bot, rng) {
        Intent::Fold => fold_or_check(h, acts),
        Intent::CheckCall => AbsAction::CheckCall,
        Intent::RaiseTo(target) => nearest_raise(h, acts, abs, target),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abstraction::AbsConfig;
    use crate::cards::parse_cards;
    use crate::engine::HandConfig;

    #[test]
    fn the_preflop_likelihood_is_the_chance_intent_by_makes_each_move() {
        let cfg = HandConfig { num_players: 6, stack: 10_000, sb: 50, bb: 100 };
        let deck: [Card; 52] = std::array::from_fn(|c| c as Card);
        let at = |stacks: &[u32], moves: &[PlayerAction]| {
            let mut h = Hand::new_with_stacks(&cfg, 0, deck, stacks);
            for &a in moves {
                h.apply(a);
            }
            h
        };
        let deep = [10_000; 6];
        let short = [10_000, 10_000, 10_000, 1_500, 10_000, 10_000];
        let (f, c) = (PlayerAction::Fold, PlayerAction::CheckCall);
        let spots = [
            ("unopened", at(&deep, &[])),
            ("facing an open", at(&deep, &[PlayerAction::RaiseTo(300)])),
            ("facing a 3-bet", at(&deep, &[PlayerAction::RaiseTo(300), PlayerAction::RaiseTo(1_000)])),
            ("a short stack facing an open", at(&short, &[PlayerAction::RaiseTo(400)])),
            ("the big blind unraised", at(&deep, &[c, f, f, f, c])),
        ];
        let m = Model::default();
        let mut rng = SmallRng::seed_from_u64(3);
        for (name, h) in &spots {
            let p = h.to_act();
            let rank = preflop_rank(h.hole(p));
            let want = preflop_likelihood(&m, h, rank);
            assert!((want.iter().sum::<f64>() - 1.0).abs() < 1e-9, "{name}: {want:?}");
            let draws = 40_000;
            let mut seen = [0usize; 3];
            for _ in 0..draws {
                seen[match intent_by(&m, h, 9, &mut rng) {
                    Intent::Fold => 0,
                    Intent::CheckCall => 1,
                    Intent::RaiseTo(_) => 2,
                }] += 1;
            }
            for k in 0..3 {
                let got = seen[k] as f64 / f64::from(draws);
                assert!((got - want[k]).abs() < 0.01, "{name} move {k}: sampled {got:.4}, computed {:.4}", want[k]);
            }
        }
        assert!((normal_below(0.0, 1.0) - 0.5).abs() < 1e-7);
        assert!((normal_below(1.959_964, 1.0) - 0.975).abs() < 1e-6);
        assert!((normal_below(-1.0, 0.5) - 0.022_750_13).abs() < 1e-6);
    }

    #[test]
    fn the_preflop_move_chances_split_the_raise_into_sized_and_all_in_as_intent_by_plays_them() {
        let cfg = HandConfig { num_players: 6, stack: 10_000, sb: 50, bb: 100 };
        let (f, c) = (PlayerAction::Fold, PlayerAction::CheckCall);
        let mut cells = [[(0.0, 0.0, 0.0); 4]; 3];
        cells[0] = [(0.3, 0.2, 0.05); 4];
        cells[1] = [(0.5, 0.1, 0.03), (0.2, 0.05, 0.01), (0.1, 0.03, 0.0), (0.05, 0.04, 0.0)];
        cells[2] = [(0.2, 0.3, 0.02); 4];
        let shoving = Model { shoves: Some(cells), ..Model::default() };
        let mut rng = SmallRng::seed_from_u64(7);
        for m in [&Model::default(), &shoving] {
            for k in [0usize, 9, 23, 40] {
                // the deck turned by k: each spot's player holds other cards
                let deck: [Card; 52] = std::array::from_fn(|i| ((i + k) % 52) as Card);
                let at = |stacks: &[u32], moves: &[PlayerAction]| {
                    let mut h = Hand::new_with_stacks(&cfg, 0, deck, stacks);
                    for &a in moves {
                        h.apply(a);
                    }
                    h
                };
                let deep = [10_000; 6];
                let short = [10_000, 10_000, 10_000, 1_500, 10_000, 10_000];
                let spots = [
                    ("unopened", at(&deep, &[])),
                    ("unopened short", at(&short, &[f, f])),
                    ("facing an open", at(&deep, &[PlayerAction::RaiseTo(300)])),
                    ("facing a 3-bet", at(&deep, &[PlayerAction::RaiseTo(300), PlayerAction::RaiseTo(1_000)])),
                    ("a short stack facing an open", at(&short, &[PlayerAction::RaiseTo(400)])),
                    ("the big blind unraised", at(&deep, &[c, f, f, f, c])),
                ];
                for (name, h) in &spots {
                    let p = h.to_act();
                    let want = preflop_move_chances(m, h, preflop_rank(h.hole(p)));
                    assert!((want.iter().sum::<f64>() - 1.0).abs() < 1e-9, "{name}: {want:?}");
                    let draws = 40_000;
                    let mut seen = [0usize; 4];
                    for _ in 0..draws {
                        seen[match intent_by(m, h, 9, &mut rng) {
                            Intent::Fold => 0,
                            Intent::CheckCall => 1,
                            Intent::RaiseTo(_) if h.raise_bounds().is_none() => 1,
                            Intent::RaiseTo(u32::MAX) => 3,
                            Intent::RaiseTo(_) => 2,
                        }] += 1;
                    }
                    for j in 0..4 {
                        let got = seen[j] as f64 / f64::from(draws);
                        assert!((got - want[j]).abs() < 0.01, "{name} deck +{k} move {j}: sampled {got:.4}, computed {:.4}", want[j]);
                    }
                }
            }
        }
    }

    /// A bot seat no one at these tables holds: every bet faced is another player's.
    const NO_BOT: usize = usize::MAX;

    fn abs() -> Abstraction {
        Abstraction::new(AbsConfig {
            postflop_buckets: 6,
            equity_rollouts: 50,
            cache_cap: 100_000,
            ..AbsConfig::default()
        })
    }

    /// A six-max deal where seat 3 (first to act preflop) holds `hole`.
    fn deal(hole: &str) -> Hand {
        let h = parse_cards(hole).expect("hole parses");
        let mut deck: Vec<u8> = (0..52u8).filter(|c| !h.contains(c)).collect();
        deck.insert(6, h[0]);
        deck.insert(7, h[1]);
        let deck: [u8; 52] = deck.try_into().expect("52 cards");
        Hand::new(&HandConfig::default(), 0, deck)
    }

    fn shares(h: &Hand, n: usize) -> (f64, f64, f64) {
        let abs = abs();
        let mut rng = SmallRng::seed_from_u64(7);
        let (mut fold, mut call, mut raise) = (0, 0, 0);
        for _ in 0..n {
            match action(h, NO_BOT, &abs, &mut rng) {
                AbsAction::Fold => fold += 1,
                AbsAction::CheckCall => call += 1,
                _ => raise += 1,
            }
        }
        let n = n as f64;
        (f64::from(fold) / n, f64::from(call) / n, f64::from(raise) / n)
    }

    #[test]
    fn the_normal_distribution_function_is_exact() {
        for (z, p) in [
            (0.0, 0.5),
            (0.3, 0.617_911_422_188_952_6),
            (1.0, 0.841_344_746_068_542_9),
            (-1.96, 0.024_997_895_148_220_435),
            (3.0, 0.998_650_101_968_369_9),
            (-5.0, 2.866_515_718_791_939e-7),
        ] {
            assert!((normal_cdf(z) - p).abs() < 1e-12_f64.max(1e-9 * p), "{z}: {} vs {p}", normal_cdf(z));
        }
    }

    #[test]
    fn the_runouts_outcomes_are_a_trinomial() {
        let d = rank_outcomes(0.5, 0.2);
        assert!((d.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // Mean half-points: 16 runouts of 2 × 0.5 + 1 × 0.2.
        let mean: f64 = d.iter().enumerate().map(|(j, p)| j as f64 * p).sum();
        assert!((mean - 16.0 * 1.2).abs() < 1e-9);
        assert!((d[32] - 0.5f64.powi(16)).abs() < 1e-18);
    }

    #[test]
    fn brasa_stacks_are_drawn_between_their_quantiles() {
        assert_eq!(stack_at(0.0, 100), 500);
        assert_eq!(stack_at(0.4, 100), 10_000);
        assert_eq!(stack_at(0.425, 100), 10_360);
        assert_eq!(stack_at(1.0, 100), 131_720);
        let mut rng = SmallRng::seed_from_u64(7);
        let drawn: Vec<u32> = (0..20_000).map(|_| stack_at(rng.random(), 100)).collect();
        let under_40 = drawn.iter().filter(|&&s| s < 4_000).count() as f64 / drawn.len() as f64;
        assert!((0.06..0.12).contains(&under_40), "{under_40}");
    }

    #[test]
    fn aces_raise_and_seven_deuce_folds_unopened_as_brasa_players_do() {
        let aces = deal("As Ah");
        assert_eq!(aces.to_act(), 3);
        let (_, _, raise) = shares(&aces, 400);
        assert!(raise > 0.8, "aces raise {raise}");
        let (fold, call, _) = shares(&deal("7d 2c"), 400);
        assert!(fold > 0.6, "72o folds {fold}");
        assert!(call < 0.4);
    }

    /// A heads-up flop K-9-2 where the big blind (seat 1) bets `bet` into the 200-chip pot and the
    /// button (seat 0, 9-8: middle pair) faces it, 1000 big blinds deep.
    fn facing_flop_bet(bet: u32) -> Hand {
        facing_flop_bet_with("9h 8h", bet)
    }

    /// [`facing_flop_bet`] with the button holding `hole`.
    fn facing_flop_bet_with(hole: &str, bet: u32) -> Hand {
        facing_flop_bet_behind(hole, bet, 100_000)
    }

    /// [`facing_flop_bet_with`] with the button starting the hand on `stack`.
    fn facing_flop_bet_behind(hole: &str, bet: u32, stack: u32) -> Hand {
        let cards = parse_cards(&format!("{hole} Ad Qd Kc 9c 2d")).expect("cards parse");
        let mut deck: Vec<u8> = (0..52u8).filter(|c| !cards.contains(c)).collect();
        for (i, &c) in cards.iter().enumerate() {
            deck.insert(i, c);
        }
        let deck: [u8; 52] = deck.try_into().expect("52 cards");
        let cfg = HandConfig { num_players: 2, stack: 100_000, ..HandConfig::default() };
        let mut h = Hand::new_with_stacks(&cfg, 0, deck, &[stack, 100_000]);
        h.apply(PlayerAction::CheckCall);
        h.apply(PlayerAction::CheckCall);
        assert_eq!((h.street(), h.to_act(), h.pot()), (Street::Flop, 1, 200));
        h.apply(PlayerAction::RaiseTo(bet));
        h
    }

    /// The model's re-raises facing `raises` preflop raises, 2,000 draws: (all-in share, the others' multiples of the bet).
    fn reraises(raises: usize) -> (f64, Vec<f64>) {
        let cfg = HandConfig { num_players: 6, stack: 100_000, ..HandConfig::default() };
        let deck: [u8; 52] = std::array::from_fn(|i| i as u8);
        let mut h = Hand::new(&cfg, 0, deck);
        let mut to = 300;
        for _ in 0..raises {
            h.apply(PlayerAction::RaiseTo(to));
            to *= 3;
        }
        let bet = h.current_bet();
        let mut rng = SmallRng::seed_from_u64(5);
        let (xs, all_in) = if raises == 1 { (&THREE_BET_X, THREE_BET_ALL_IN) } else { (&FOUR_BET_X, FOUR_BET_ALL_IN) };
        let draws: Vec<Intent> = (0..2000).map(|_| reraise(&h, all_in, xs, &mut rng)).collect();
        let shoves = draws.iter().filter(|&&i| i == Intent::RaiseTo(u32::MAX)).count();
        let others = draws.iter().filter_map(|&i| match i { Intent::RaiseTo(t) if t != u32::MAX => Some(f64::from(t) / f64::from(bet)), _ => None }).collect();
        (shoves as f64 / 2000.0, others)
    }

    /// How often the button with 7-2 offsuit and `stack` chips shoves over a 3 bb open, 4,000 draws.
    fn shoves_over_an_open(stack: u32) -> f64 {
        shoves_over_an_open_by(&Model::default(), stack)
    }

    /// [`shoves_over_an_open`] by the rates of `m`.
    fn shoves_over_an_open_by(m: &Model, stack: u32) -> f64 {
        let cards = parse_cards("7c 2d").expect("cards parse");
        let mut deck: Vec<u8> = (0..52u8).filter(|c| !cards.contains(c)).collect();
        // seat 3 (the button of a 6-max hand with the button at seat 3) holds the cards
        deck.insert(6, cards[0]);
        deck.insert(7, cards[1]);
        let deck: [u8; 52] = deck.try_into().expect("52 cards");
        let cfg = HandConfig { num_players: 6, stack: 100_000, ..HandConfig::default() };
        let mut h = Hand::new_with_stacks(&cfg, 3, deck, &[10_000, 10_000, 10_000, stack, 10_000, 10_000]);
        while h.to_act() != 0 {
            h.apply(PlayerAction::Fold);
        }
        h.apply(PlayerAction::RaiseTo(300));
        while h.to_act() != 3 {
            h.apply(PlayerAction::Fold);
        }
        let mut rng = SmallRng::seed_from_u64(3);
        (0..4000).filter(|_| intent_by(m, &h, NO_BOT, &mut rng) == Intent::RaiseTo(u32::MAX)).count() as f64 / 4000.0
    }

    /// The first player of a 6-max hand with `hole` and `stack` chips, unopened: its intents over 4,000 draws.
    fn unopened_intents(m: &Model, hole: &str, stack: u32) -> Vec<Intent> {
        let cards = parse_cards(hole).expect("cards parse");
        let mut deck: Vec<u8> = (0..52u8).filter(|c| !cards.contains(c)).collect();
        // seat 0 (under the gun with the button at seat 3) holds the cards
        deck.insert(0, cards[0]);
        deck.insert(1, cards[1]);
        let deck: [u8; 52] = deck.try_into().expect("52 cards");
        let cfg = HandConfig { num_players: 6, stack: 100_000, ..HandConfig::default() };
        let h = Hand::new_with_stacks(&cfg, 3, deck, &[stack, 10_000, 10_000, 10_000, 10_000, 10_000]);
        assert_eq!((h.to_act(), h.n_raises()), (0, 0));
        let mut rng = SmallRng::seed_from_u64(4);
        (0..4000).map(|_| intent_by(m, &h, NO_BOT, &mut rng)).collect()
    }

    #[test]
    fn shoves_by_depth_stay_out_of_the_json_unset_and_set_own_every_preflop_all_in() {
        assert!(!serde_json::to_string(&Model::default()).expect("json").contains("shoves"), "unset, old hashes hold");
        // unopened under 25 bb: any hand 10%, the strongest 20% of reads half the time; 25-60 bb nothing
        let mut cells = [[(0.0, 0.0, 0.0); 4]; 3];
        cells[0][0] = (0.2, 0.5, 0.1);
        cells[1][0] = (0.0, 0.0, 0.05);
        let m = Model { shoves: Some(cells), ..Model::default() };
        let all_in = |v: &[Intent]| v.iter().filter(|&&i| i == Intent::RaiseTo(u32::MAX)).count() as f64 / v.len() as f64;
        let junk = all_in(&unopened_intents(&m, "7c 2d", 2_000));
        let aces = all_in(&unopened_intents(&m, "Ac Ad", 2_000));
        let deep = all_in(&unopened_intents(&m, "Ac Ad", 3_000));
        assert!((junk - 0.1).abs() < 0.015, "20 bb 7-2 unopened shoves {junk}");
        assert!((aces - 0.55).abs() < 0.03, "20 bb aces unopened shove {aces}");
        assert_eq!(deep, 0.0, "30 bb aces never shove unopened in this model");
        // over an open: the cell's 5% at 20 bb (not short_shove's 3%); at 100 bb none, re-raises sized
        let short = shoves_over_an_open_by(&m, 2_000);
        let deep = shoves_over_an_open_by(&m, 10_000);
        assert!((short - 0.05).abs() < 0.012, "20 bb 7-2 shoves over an open {short}");
        assert_eq!(deep, 0.0, "100 bb 7-2 never shoves over an open in this model");
    }

    #[test]
    fn a_short_stack_shoves_any_two_cards_over_a_raise_now_and_then_and_a_deep_one_does_not() {
        let short = shoves_over_an_open(2_000);
        let deep = shoves_over_an_open(10_000);
        assert!((short - Model::default().short_shove).abs() < 0.015, "20 bb with 7-2 shoves {short}");
        assert!(deep < 0.005, "100 bb with 7-2 shoves {deep}");
    }

    #[test]
    fn re_raises_past_the_three_bet_are_mostly_min_raises_as_at_brasa() {
        let (shove3, x3) = reraises(1);
        let (shove4, x4) = reraises(2);
        let median = |v: &[f64]| { let mut s = v.to_vec(); s.sort_by(f64::total_cmp); s[s.len() / 2] };
        assert!((shove3 - THREE_BET_ALL_IN).abs() < 0.03 && (shove4 - FOUR_BET_ALL_IN).abs() < 0.03, "{shove3} {shove4}");
        assert!((median(&x3) - 2.5).abs() < 0.15, "3-bets {}", median(&x3));
        assert!((median(&x4) - 1.6).abs() < 0.15, "4-bets {}", median(&x4));
        assert!(x4.iter().all(|&x| (1.19..=4.01).contains(&x)), "4-bets stay between a min-raise and 4 times the bet");
    }

    #[test]
    fn account2_a_short_stack_faces_a_shove_as_the_call_it_can_make() {
        // 2026-11-26 00:41Z: 140 bb into 15.7 with king high, called for the 50 bb behind with bottom pair.
        let m = Model::default();
        let short = facing_flop_bet_behind("3h 2c", 20_000, 600);
        assert_eq!(short.stack(0), 500);
        let shove_deep = continue_share(&m, &facing_flop_bet_with("3h 2c", 20_000), 4000);
        let shove_short = continue_share(&m, &short, 4000);
        let its_call = continue_share(&m, &facing_flop_bet_with("3h 2c", 500), 4000);
        assert!((shove_short - its_call).abs() < 0.03, "short stack {shove_short} against a 2.5-pot bet {its_call}");
        assert!(shove_short > shove_deep + 0.05, "short stack {shove_short} against a deep stack {shove_deep}");
    }

    fn fold_share(h: &Hand, n: usize) -> f64 {
        let mut rng = SmallRng::seed_from_u64(11);
        let folds = (0..n).filter(|_| intent(h, NO_BOT, &mut rng) == Intent::Fold).count();
        folds as f64 / n as f64
    }

    #[test]
    fn a_middle_pair_folds_a_ten_pot_shove_more_often_than_a_pot_bet() {
        let pot_bet = fold_share(&facing_flop_bet(200), 2000);
        let shove = fold_share(&facing_flop_bet(2000), 2000);
        assert!(shove > pot_bet + 0.1, "folds a pot bet {pot_bet}, a ten-pot shove {shove}");
    }

    fn continue_share(m: &Model, h: &Hand, n: usize) -> f64 {
        let mut rng = SmallRng::seed_from_u64(13);
        let goes_on = (0..n).filter(|_| intent_by(m, h, NO_BOT, &mut rng) != Intent::Fold).count();
        goes_on as f64 / n as f64
    }

    #[test]
    fn each_size_faced_is_read_with_its_own_noise() {
        // 7-3 offsuit on K-9-2: no pair and no draw.
        let quiet = Model { facing_noise: [0.0; 6], facing_guess: [0.0; 6], ..Model::default() };
        let loose = Model { facing_noise: [0.0, 0.0, 0.0, 0.6, 0.0, 0.0], ..quiet.clone() };
        let half_pot = facing_flop_bet_with("7s 3h", 100);
        let two_pots = facing_flop_bet_with("7s 3h", 400);
        assert_eq!(continue_share(&loose, &half_pot, 2000), continue_share(&quiet, &half_pot, 2000));
        let (q, l) = (continue_share(&quiet, &two_pots, 2000), continue_share(&loose, &two_pots, 2000));
        assert!(l > q + 0.1, "continues two pots read quietly {q}, loosely {l}");
    }

    #[test]
    fn a_share_of_players_facing_a_bet_continue_whatever_they_hold() {
        let quiet = Model { facing_noise: [0.0; 6], facing_guess: [0.0; 6], ..Model::default() };
        let guessing = Model { facing_guess: [0.5; 6], ..quiet.clone() };
        let shove = facing_flop_bet_with("7s 3h", 2000);
        let (q, g) = (continue_share(&quiet, &shove, 2000), continue_share(&guessing, &shove, 2000));
        assert!(q < 0.02 && g > 0.1, "continues a ten-pot shove with air read strictly {q}, half at random {g}");
    }

    #[test]
    fn a_player_acts_by_the_model_it_is_given() {
        // One model has everyone continue a flop bet, the other no one; a baseline holding either plays it.
        let goes_on: &'static Model = Box::leak(Box::new(Model { facing: [[[(-1.0, 2.0); 6]; 3]; 2], facing_bot: [[[(-1.0, 2.0); 6]; 3]; 2], facing_guess: [0.0; 6], ..Model::default() }));
        let folds: &'static Model = Box::leak(Box::new(Model { facing: [[[(-1.0, -1.0); 6]; 3]; 2], facing_bot: [[[(-1.0, -1.0); 6]; 3]; 2], facing_guess: [0.0; 6], ..Model::default() }));
        let h = facing_flop_bet_with("7s 3h", 200);
        let abs = Abstraction::new(AbsConfig { postflop_buckets: 4, equity_rollouts: 20, dist_runouts: 4, runout_rollouts: 8, cache_cap: 1000, ..AbsConfig::default() });
        let mut rng = SmallRng::seed_from_u64(41);
        let folded = |b: crate::table::Baseline, rng: &mut SmallRng| (0..100).filter(|_| crate::table::baseline_action(b, &h, NO_BOT, &abs, rng) == AbsAction::Fold).count();
        assert_eq!(folded(crate::table::Baseline::BrasaBy(goes_on), &mut rng), 0);
        assert_eq!(folded(crate::table::Baseline::BrasaBy(folds), &mut rng), 100);
        assert_eq!(crate::table::Baseline::BrasaBy(goes_on), crate::table::Baseline::BrasaBy(goes_on));
        assert_ne!(crate::table::Baseline::BrasaBy(goes_on), crate::table::Baseline::BrasaBy(folds));
        assert_ne!(crate::table::Baseline::BrasaBy(goes_on), crate::table::Baseline::Brasa);
    }

    /// A three-handed flop K-9-2 (pot 300) where the small blind bets `bet` and the big blind calls: the button, with
    /// `hole`, faces it behind a caller.
    fn facing_flop_bet_behind_a_caller(hole: &str, bet: u32) -> Hand {
        let cards = parse_cards(&format!("{hole} Ah Qh Jd Td Kc 9c 2d")).expect("cards parse");
        let mut deck: Vec<u8> = (0..52u8).filter(|c| !cards.contains(c)).collect();
        for (i, &c) in cards.iter().enumerate() {
            deck.insert(i, c);
        }
        let deck: [u8; 52] = deck.try_into().expect("52 cards");
        let cfg = HandConfig { num_players: 3, stack: 100_000, ..HandConfig::default() };
        let mut h = Hand::new(&cfg, 0, deck);
        for _ in 0..3 {
            h.apply(PlayerAction::CheckCall);
        }
        assert_eq!((h.street(), h.to_act(), h.pot()), (Street::Flop, 1, 300));
        h.apply(PlayerAction::RaiseTo(bet));
        h.apply(PlayerAction::CheckCall);
        assert_eq!(h.to_act(), 0);
        h
    }

    #[test]
    fn a_player_behind_a_caller_sizes_the_bet_against_the_pot_before_the_calls_when_the_model_says_so() {
        // Multiway flop thresholds: everyone continues a bet of up to 0.8 pots, no one one of 3 to 6 pots. A 4-pot bet
        // (1200 into 300) behind a caller is 0.8 pots of the pot the call grew (1200 against 1500), 4 of the one before.
        let mut quiet = Model { facing_noise: [0.0; 6], facing_guess: [0.0; 6], ..Model::default() };
        quiet.facing[1][0][1] = (-1.0, 2.0);
        quiet.facing[1][0][4] = (-1.0, -1.0);
        let before = Model { size_before_calls: true, ..quiet.clone() };
        let h = facing_flop_bet_behind_a_caller("7s 3h", 1200);
        assert_eq!((continue_share(&quiet, &h, 200), continue_share(&before, &h, 200)), (1.0, 0.0));
        // Off, the field stays out of the model's JSON: the defaults' hash is the one production has.
        let json = serde_json::to_value(Model::default()).expect("serializes");
        assert!(json.get("size_before_calls").is_none());
        assert!(serde_json::to_value(&before).expect("serializes")["size_before_calls"].as_bool() == Some(true));
    }

    #[test]
    fn a_bet_of_the_bot_is_faced_by_its_own_thresholds() {
        // Facing the bot, everyone continues; facing anyone else, no one does.
        let m = Model { facing: [[[(-1.0, -1.0); 6]; 3]; 2], facing_bot: [[[(-1.0, 2.0); 6]; 3]; 2], facing_guess: [0.0; 6], ..Model::default() };
        let shove = facing_flop_bet_with("7s 3h", 2000);
        let bettor = shove.aggressor().expect("someone bet");
        let goes_on = |bot: usize| {
            let mut rng = SmallRng::seed_from_u64(29);
            (0..200).filter(|_| intent_by(&m, &shove, bot, &mut rng) != Intent::Fold).count()
        };
        assert_eq!((goes_on(bettor), goes_on(NO_BOT)), (200, 0));
    }

    #[test]
    fn a_player_re_raised_after_betting_faces_the_raise_by_its_own_thresholds() {
        // Re-raised after its own bet, everyone continues; facing a first bet, no one does.
        let m = Model {
            facing: [[[(-1.0, -1.0); 6]; 3]; 2],
            facing_bot: [[[(-1.0, -1.0); 6]; 3]; 2],
            facing_reraised: Some([[[(-1.0, 2.0); 6]; 3]; 2]),
            facing_guess: [0.0; 6],
            ..Model::default()
        };
        let first = facing_flop_bet_with("7s 3h", 100);
        let mut reraised = first.clone();
        reraised.apply(PlayerAction::RaiseTo(300));
        assert!(reraised.street_commit(reraised.to_act()) > 0);
        let goes_on = |m: &Model, h: &Hand| {
            let mut rng = SmallRng::seed_from_u64(31);
            (0..200).filter(|_| intent_by(m, h, NO_BOT, &mut rng) != Intent::Fold).count()
        };
        assert_eq!((goes_on(&m, &reraised), goes_on(&m, &first)), (200, 0));
        // without thresholds of its own, the raise is faced as any bet
        let without = Model { facing_reraised: None, ..m };
        assert_eq!(goes_on(&without, &reraised), 0);
    }

    #[test]
    fn no_one_raises_a_bet_of_three_pots_or_more_on_a_guess() {
        let guessing = Model { facing_guess: [1.0; 6], ..Model::default() };
        let raises = |h: &Hand| {
            let mut rng = SmallRng::seed_from_u64(23);
            (0..2000).filter(|_| matches!(intent_by(&guessing, h, NO_BOT, &mut rng), Intent::RaiseTo(_))).count()
        };
        // 7-3 offsuit on A-Q-K: a random read raises a pot bet now and then, never a ten-pot shove.
        assert!(raises(&facing_flop_bet_with("7s 3h", 200)) > 0);
        assert_eq!(raises(&facing_flop_bet_with("7s 3h", 2000)), 0);
    }

    #[test]
    fn top_pair_weak_kicker_ranks_lower_against_hands_that_make_a_pair() {
        let cards = parse_cards("Ah 3s As Js 2d").expect("cards parse");
        let (hole, board) = ([cards[0], cards[1]], &cards[2..]);
        let mut rng = SmallRng::seed_from_u64(17);
        let mean = |f: fn([Card; 2], &[Card], &mut SmallRng) -> f64, rng: &mut SmallRng| (0..400).map(|_| f(hole, board, rng)).sum::<f64>() / 400.0;
        let (any, pairs) = (mean(postflop_rank, &mut rng), mean(postflop_rank_vs_pairs, &mut rng));
        assert!(any < 0.2 && pairs > any + 0.1, "A3 on A-J-2 ranks {any} against any hand, {pairs} against a pair");
        let set = parse_cards("2h 2s").expect("cards parse");
        assert!(makes_a_pair([set[0], set[1]], board) && !makes_a_pair([cards[1], parse_cards("Kd").expect("card")[0]], board));
    }

    // WARNING: on 5-6-7-8-9 offsuit no hole makes a pair of its own, and drawing until one did never
    // ended: a 20,000-hand simulation hung at hand 13,800 (2026-11-24 22:52).
    #[test]
    fn a_board_no_hole_pairs_ranks_against_any_hand() {
        let cards = parse_cards("Ah Kd 5s 6h 7d 8c 9s").expect("cards parse");
        let mut rng = SmallRng::seed_from_u64(19);
        let r = postflop_rank_vs_pairs([cards[0], cards[1]], &cards[2..], &mut rng);
        assert!((0.0..=1.0).contains(&r));
    }

    #[test]
    fn bets_are_faced_at_six_sizes_by_their_share_of_the_pot() {
        let sizes: Vec<usize> = [0.3, 0.5, 1.0, 2.0, 4.0, 17.0].iter().map(|&p| size_bucket(p)).collect();
        assert_eq!(sizes, [0, 1, 2, 3, 4, 5]);
        assert_eq!((size_bucket(0.8), size_bucket(1.5), size_bucket(6.0)), (1, 2, 4));
    }

    #[test]
    fn a_middling_hand_limps_a_small_raise_and_folds_a_huge_one() {
        let mut small = deal("Ts 8d");
        small.apply(PlayerAction::RaiseTo(250));
        for _ in 0..2 {
            small.apply(PlayerAction::Fold);
        }
        let (_, call, _) = shares(&small, 400);
        let mut huge = deal("Ts 8d");
        huge.apply(PlayerAction::RaiseTo(6000));
        for _ in 0..2 {
            huge.apply(PlayerAction::Fold);
        }
        let (fold, _, _) = shares(&huge, 400);
        assert!(call > 0.5, "calls a 2.5 bb raise {call}");
        assert!(fold > 0.8, "folds a 60 bb raise {fold}");
    }

    #[test]
    fn exact_board_strength_tables_conserve_probability_and_match_suit_isomorphism() {
        let boards = [
            "As Js 2d",
            "7c 9s 9c",
            "2h 6h Th",
            "As Js 2d 9h",
            "2s 5s 8s Js",
            "As Js 2d 9h 4c",
            "7c 7d 7s 2h Kc",
            "5s 6h 7d 8c 9s",
            "2s 5s 8s Js Ks",
        ];
        let perm = [2u8, 3, 0, 1];
        let map = |c: Card| (c & !3) | perm[(c & 3) as usize];
        let combos = all_combos();
        for bstr in boards {
            let board = parse_cards(bstr).expect("board parses");
            let mapped_board: Vec<Card> = board.iter().map(|&c| map(c)).collect();
            let cache = SubgameBoardCache::new(&board, true).expect("postflop cache");
            let mapped_cache = SubgameBoardCache::new(&mapped_board, false).expect("mapped cache");
            let mut on_board = [false; 52];
            for &c in &board {
                on_board[c as usize] = true;
            }
            for &hole in combos.iter().step_by(17) {
                if on_board[hole[0] as usize] || on_board[hole[1] as usize] {
                    continue;
                }
                let e = cache.lookup(hole, &board).expect("hit");
                let em = mapped_cache.lookup([map(hole[0]), map(hole[1])], &mapped_board).expect("mapped hit");
                assert!((0.0..=1.0).contains(&e.w_any) && e.w_any <= e.wt_any && e.wt_any <= 1.0);
                assert!((0.0..=1.0).contains(&e.w_pair) && e.w_pair <= e.wt_pair && e.wt_pair <= 1.0);
                assert_eq!(e.pair_count, em.pair_count, "board {bstr}");
                assert!((e.w_any - em.w_any).abs() < 1e-6 && (e.wt_any - em.wt_any).abs() < 1e-6);
                assert!((e.w_pair - em.w_pair).abs() < 1e-6 && (e.wt_pair - em.wt_pair).abs() < 1e-6);

                // Brute-force pair_count verification.
                let expected_pc = combos
                    .iter()
                    .filter(|c| {
                        !on_board[c[0] as usize]
                            && !on_board[c[1] as usize]
                            && c[0] != hole[0]
                            && c[0] != hole[1]
                            && c[1] != hole[0]
                            && c[1] != hole[1]
                            && makes_a_pair(**c, &board)
                    })
                    .count();
                assert_eq!(usize::from(e.pair_count), expected_pc, "pair_count mismatch on {bstr}");
            }
        }
    }

    #[test]
    fn exact_strength_matches_over_one_million_mc_draws_across_boards() {
        // 10 diverse spots across flop, turn, and river (including paired, monotone, trips,
        // 5-straight where pair_count == 0, and 5-flush where pair_count is tiny and exercises
        // the exact PAIR_DRAWS = 400 fallback probability).
        // 8,000 calls x 16 rollouts = 128,000 single rollouts per spot x 10 spots = 1,280,000 rollouts
        // each for `postflop_rank` and `postflop_rank_vs_pairs` (2,560,000 total MC rollouts).
        let spots = [
            ("Ah 3s", "As Js 2d"),
            ("Kh 8c", "7c 9s 9c"),
            ("Qd Jd", "2h 6h Th"),
            ("Ah 3s", "As Js 2d 9h"),
            ("Kc Tc", "7c 7d 2s 9s"),
            ("As 4d", "2s 5s 8s Js"),
            ("Ah 3s", "As Js 2d 9h 4c"),
            ("Kd Qs", "7c 7d 7s 2h 9c"),
            ("Ah Kd", "5s 6h 7d 8c 9s"),
            ("As 9d", "2s 5s 8s Js Ks"),
        ];
        const CALLS: usize = 8_000;
        let mut rng_mc = SmallRng::seed_from_u64(0xB1A5_A101);
        let mut rng_fast = SmallRng::seed_from_u64(0xB1A5_A202);
        let mut total_rollouts = 0usize;

        for &(hstr, bstr) in &spots {
            let h = parse_cards(hstr).expect("hole");
            let hole = [h[0], h[1]];
            let board = parse_cards(bstr).expect("board");
            let cache = SubgameBoardCache::new(&board, false).expect("postflop cache");
            let entry = cache.lookup(hole, &board).expect("hit");

            with_subgame_cache(Some(&cache), || {
                // 1) postflop_rank: exact vs MC reference vs fast sampler (mean & variance).
                let mut sum_mc = 0.0;
                let mut sq_mc = 0.0;
                let mut sum_fast = 0.0;
                let mut sq_fast = 0.0;
                for _ in 0..CALLS {
                    let x = 1.0 - equity_vs_random(hole, &board, STRENGTH_RUNOUTS, &mut rng_mc);
                    let y = postflop_rank(hole, &board, &mut rng_fast);
                    sum_mc += x;
                    sq_mc += x * x;
                    sum_fast += y;
                    sq_fast += y * y;
                }
                total_rollouts += CALLS * STRENGTH_RUNOUTS;
                let mean_mc = sum_mc / CALLS as f64;
                let mean_fast = sum_fast / CALLS as f64;
                let var_mc = (sq_mc / CALLS as f64 - mean_mc * mean_mc).max(1e-9);
                let var_fast = (sq_fast / CALLS as f64 - mean_fast * mean_fast).max(1e-9);
                let exact_any = 1.0 - (f64::from(entry.w_any) + 0.5 * f64::from(entry.wt_any - entry.w_any));
                let se_mc = (var_mc / CALLS as f64).sqrt();
                let se_diff = ((var_mc + var_fast) / CALLS as f64).sqrt();
                assert!(
                    (exact_any - mean_mc).abs() <= 4.5 * se_mc + 1e-4,
                    "any exact vs MC on {hstr} | {bstr}: exact={exact_any:.5} mc={mean_mc:.5} se={se_mc:.5}"
                );
                assert!(
                    (mean_fast - mean_mc).abs() <= 4.5 * se_diff + 1e-4,
                    "any fast vs MC on {hstr} | {bstr}: fast={mean_fast:.5} mc={mean_mc:.5} se={se_diff:.5}"
                );
                assert!(
                    (var_fast.sqrt() - var_mc.sqrt()).abs() < 0.008,
                    "any sd mismatch on {hstr} | {bstr}: fast_sd={:.5} mc_sd={:.5}",
                    var_fast.sqrt(),
                    var_mc.sqrt()
                );

                // 2) postflop_rank_vs_pairs: MC reference vs fast sampler (mean & variance, including fallback).
                let mut sum_mc_p = 0.0;
                let mut sq_mc_p = 0.0;
                let mut sum_fast_p = 0.0;
                let mut sq_fast_p = 0.0;
                for _ in 0..CALLS {
                    let x = postflop_rank_vs_pairs_mc(hole, &board, &mut rng_mc);
                    let y = postflop_rank_vs_pairs(hole, &board, &mut rng_fast);
                    sum_mc_p += x;
                    sq_mc_p += x * x;
                    sum_fast_p += y;
                    sq_fast_p += y * y;
                }
                total_rollouts += CALLS * STRENGTH_RUNOUTS;
                let mean_mc_p = sum_mc_p / CALLS as f64;
                let mean_fast_p = sum_fast_p / CALLS as f64;
                let var_mc_p = (sq_mc_p / CALLS as f64 - mean_mc_p * mean_mc_p).max(1e-9);
                let var_fast_p = (sq_fast_p / CALLS as f64 - mean_fast_p * mean_fast_p).max(1e-9);
                let se_diff_p = ((var_mc_p + var_fast_p) / CALLS as f64).sqrt();
                assert!(
                    (mean_fast_p - mean_mc_p).abs() <= 4.5 * se_diff_p + 1e-4,
                    "vs_pairs fast vs MC on {hstr} | {bstr} (pc={}): fast={mean_fast_p:.5} mc={mean_mc_p:.5} se={se_diff_p:.5}",
                    entry.pair_count
                );
                assert!(
                    (var_fast_p.sqrt() - var_mc_p.sqrt()).abs() < 0.008,
                    "vs_pairs sd mismatch on {hstr} | {bstr} (pc={}): fast_sd={:.5} mc_sd={:.5}",
                    entry.pair_count,
                    var_fast_p.sqrt(),
                    var_mc_p.sqrt()
                );
                if entry.pair_count > 48 {
                    let exact_pair = 1.0 - (f64::from(entry.w_pair) + 0.5 * f64::from(entry.wt_pair - entry.w_pair));
                    let se_mc_p = (var_mc_p / CALLS as f64).sqrt();
                    assert!(
                        (exact_pair - mean_mc_p).abs() <= 4.5 * se_mc_p + 1e-4,
                        "vs_pairs exact vs MC on {hstr} | {bstr}: exact={exact_pair:.5} mc={mean_mc_p:.5} se={se_mc_p:.5}"
                    );
                }
            });
        }
        assert!(total_rollouts >= 2_000_000, "ran {total_rollouts} rollouts");
    }
}
