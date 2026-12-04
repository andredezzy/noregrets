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
use crate::eval::eval7;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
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
/// same model through [`intent`]; `BRASA_MODEL`, a JSON file of this shape, replaces the defaults in both. A file
/// with a field this code does not know is refused: a binary older than a model's fields would otherwise play it
/// without them under the same file hash (m19c's `facing_noise_mw` and `facing_table_at_bet_from`, 2026-12-03).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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
    /// The same facing each size with three or more players in; None reads them as heads-up (`facing_noise`). m18's
    /// noise of 0.3 facing 3+ pots fit live but, multiway, had every player fold strong hands now and then, so the
    /// search jammed one pair into three players for fold equity no table gives (2026-12-03 sims).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facing_noise_mw: Option<[f64; 6]>,
    /// From this size faced on, a player reads a bet by the players in when it was made, not by those left at its
    /// turn: the last of three facing it after the other folded uses the multiway thresholds and noise. None reads
    /// every bet by the players left. Live, such last facers continued our and everyone's 3+ pot bets 15% of 2,692
    /// times, as the first of three or more (17%, 5,435), not as a heads-up player (21%, 2,580): read heads-up with
    /// m19b's noise, they folded every one-pair jam into three in the sims (2026-12-03).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facing_table_at_bet_from: Option<usize>,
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
    /// Preflop, facing raises after putting chips in by choice on the street (a limp, a call or a raise; a blind
    /// posted is not one): (re-raise, continue) by the raises faced and their size, as `facing_raise`. None faces
    /// them as `facing_raise`. Live (305,529 R$0.10 decisions to 2026-12-02 19:30Z) a limper facing an iso-raise
    /// under 3 bb continued far more than a player facing it fresh, and a 3-bettor facing a jam continued about
    /// twice as often: on the next day's hands the split read actions 456 nats better [310, 653] than one table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facing_raise_invested: Option<[[(f64, f64); 6]; 2]>,
    /// The share of preflop decisions read at random: the hole's rank is replaced by a uniform draw, without noise.
    /// Live, players continuing our preflop jams held more of the top 2% of holes AND more of the bottom 65% than any
    /// single read noise gives (2026-12-03): most read their hole closely, some play any two. 0 keeps the models
    /// before it as they were, the random draws included.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub preflop_guess: f64,
    /// A preflop read is the hole's rank raised to this power before its noise (a random read's uniform draw too):
    /// below 1 the strongest holes' reads spread apart and the middling ones' crowd together, so a player folds a
    /// middling hand to a jam now and then but aces almost never. 1 keeps the models before it as they were.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub preflop_power: f64,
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
    /// Preflop, facing a raise (not at the option): the thresholds of `facing_raise` scaled by the player's own line
    /// before ([`preflop_line`]: fresh, called, opened, 3-bet+), the size faced (under 25 big blinds, or more) and,
    /// for the continue, the player's chips ([`SHOVE_BANDS_BB`]). Live (R$0.10 to 12-04), facing our preflop jams
    /// openers continued 41.7% and short callers 53% where W* v1.1 read 57.6% and 15%, and an opener facing a
    /// 3-bet under 25 bb continued 77% where W* read 98%: one table by raises and size cannot tell those players
    /// apart. Off it stays out of the model's JSON, so the models before it keep their hashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facing_raise_lines: Option<FacingRaiseLines>,
}

/// [`Model::facing_raise_lines`]: multipliers of `facing_raise`'s thresholds, `cont[line][size][band]` on the
/// continue threshold and `raise[line][size]` on the raise threshold; line as [`preflop_line`], size 0 under 25 big
/// blinds and 1 from 25, band the effective depth of the bet faced (the player's chips, capped at the bet to match)
/// under 25, 60, 100 big blinds or more: facing under 25 big blinds the band is always the first, so
/// `cont[line][0][1..]` never apply. `cont_bot` and `raise_bot` (W* v1.2c), when set, multiply them again when the
/// raise faced is our bot's (`h.aggressor() == Some(bot)`, as `facing_bot` postflop): live players facing a 40 bb+ jam
/// continued far less against ours than against another player's at the same line and depth (an opener at 100+ bb
/// 24% vs 49%, 2026-12-04).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FacingRaiseLines {
    pub cont: [[[f64; 4]; 2]; 4],
    pub raise: [[f64; 2]; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cont_bot: Option<[[[f64; 4]; 2]; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raise_bot: Option<[[f64; 2]; 4]>,
}

/// The player's own preflop line before its decision: 0 fresh (no chips in by choice), 1 called (a limp or a call,
/// never a raise), 2 opened (raised, never a pot already raised), 3 re-raised (a 3-bet or more).
pub fn preflop_line(h: &Hand, p: usize) -> usize {
    if h.reraised_preflop(p) {
        3
    } else if h.raised_preflop(p) {
        2
    } else if h.invested_preflop(p) {
        1
    } else {
        0
    }
}

/// `(raise, cont)` facing a raise scaled by [`Model::facing_raise_lines`] for the player to act at `h`, when set; `bot`
/// our seat, for the multipliers facing our raise.
fn by_line(m: &Model, h: &Hand, bot: usize, (raise, cont): (f64, f64)) -> (f64, f64) {
    let Some(fl) = &m.facing_raise_lines else {
        return (raise, cont);
    };
    let p = h.to_act();
    let bb = h.big_blind();
    let line = preflop_line(h, p);
    let size = usize::from(f64::from(h.current_bet()) >= 25.0 * f64::from(bb));
    // effective depth of the bet faced: the player's chips at the hand's start, capped at the bet to match
    let depth = (h.stack(p) + h.hand_commit(p)).min(h.current_bet());
    let band = SHOVE_BANDS_BB.iter().position(|&b| depth < b * bb).unwrap_or(SHOVE_BANDS_BB.len());
    let (raise, cont) = (raise * fl.raise[line][size], cont * fl.cont[line][size][band]);
    match (&fl.raise_bot, &fl.cont_bot) {
        (Some(rb), Some(cb)) if h.aggressor() == Some(bot) => (raise * rb[line][size], cont * cb[line][size][band]),
        _ => (raise, cont),
    }
}

fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

fn one() -> f64 {
    1.0
}

fn is_one(x: &f64) -> bool {
    *x == 1.0
}

/// Preflop, whether `p` put chips in by choice on the street: a limp, a call or a raise. The blinds' posts are not
/// one: the big blind has put more than its blind in, anyone else at least a big blind.
pub fn invested_preflop(h: &Hand, p: usize) -> bool {
    let n = h.num_players();
    let bb_seat = if n == 2 { (h.button() + 1) % n } else { (h.button() + 2) % n };
    let commit = h.street_commit(p);
    if p == bb_seat {
        commit > h.big_blind()
    } else {
        commit >= h.big_blind()
    }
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
            facing_noise_mw: None,
            facing_table_at_bet_from: None,
            postflop_power: 0.7,
            facing_guess: [0.2, 0.2, 0.1, 0.1, 0.05, 0.02],
            range_from: 2,
            guess_calls_from: 4,
            short_shove: short_shove_default(),
            size_before_calls: false,
            facing_raise_invested: None,
            preflop_guess: 0.0,
            preflop_power: 1.0,
            preflop_types: None,
            shoves: None,
            facing_raise_lines: None,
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

const STRENGTH_RUNOUTS: usize = 16;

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
fn equity_vs_random(hole: [Card; 2], board: &[Card], runouts: usize, rng: &mut SmallRng) -> f64 {
    let mut used = [false; 52];
    for &c in hole.iter().chain(board) {
        used[c as usize] = true;
    }
    let live: Vec<Card> = (0..52u8).filter(|&c| !used[c as usize]).collect();
    let mut won = 0.0;
    let mut pick = [0 as Card; 7];
    for _ in 0..runouts {
        let need = 2 + 5 - board.len();
        let mut drawn: Vec<Card> = Vec::with_capacity(need);
        while drawn.len() < need {
            let c = live[rng.random_range(0..live.len())];
            if !drawn.contains(&c) {
                drawn.push(c);
            }
        }
        let opp = [drawn[0], drawn[1]];
        let mut full = [0 as Card; 5];
        full[..board.len()].copy_from_slice(board);
        full[board.len()..].copy_from_slice(&drawn[2..]);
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

/// A postflop hand's strength as a rank: 1 minus its equity against one random hand, over a few
/// random completions.
pub fn postflop_rank(hole: [Card; 2], board: &[Card], rng: &mut SmallRng) -> f64 {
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

/// Whether `hole` makes a pair or better of its own on `board`: the board's own pairs, trips, straight or flush don't
/// count.
fn makes_a_pair(hole: [Card; 2], board: &[Card]) -> bool {
    let mut all = [0 as Card; 7];
    all[..board.len()].copy_from_slice(board);
    all[board.len()..board.len() + 2].copy_from_slice(&hole);
    let cat = category(&all[..board.len() + 2]);
    let board_cat = category(board);
    let pocket = rank(hole[0]) == rank(hole[1]);
    let hits = hole.iter().any(|&c| board.iter().any(|&b| rank(b) == rank(c)));
    match cat {
        0 => false,
        1 | 2 => pocket || hits || board_cat == 0,
        3 => pocket || hits,
        _ => !(board.len() == 5 && board_cat >= 4 && cat == board_cat),
    }
}

/// Random holes drawn for one that makes a pair before [`postflop_rank_vs_pairs`] gives up on the board.
const PAIR_DRAWS: usize = 400;

/// [`postflop_rank`] against a hand that makes a pair or better on the board instead of any hand; against any hand
/// on a board where hardly any does (a straight or flush on the board that few holes beat with a better category).
pub fn postflop_rank_vs_pairs(hole: [Card; 2], board: &[Card], rng: &mut SmallRng) -> f64 {
    let mut used = [false; 52];
    for &c in hole.iter().chain(board) {
        used[c as usize] = true;
    }
    let live: Vec<Card> = (0..52u8).filter(|&c| !used[c as usize]).collect();
    let mut won = 0.0;
    let mut pick = [0 as Card; 7];
    for _ in 0..STRENGTH_RUNOUTS {
        let drawn = (0..PAIR_DRAWS).find_map(|_| {
            let (a, b) = (live[rng.random_range(0..live.len())], live[rng.random_range(0..live.len())]);
            (a != b && makes_a_pair([a, b], board)).then_some([a, b])
        });
        let Some(opp) = drawn else {
            return postflop_rank(hole, board, rng);
        };
        let mut full = [0 as Card; 5];
        full[..board.len()].copy_from_slice(board);
        let mut n = board.len();
        while n < 5 {
            let c = live[rng.random_range(0..live.len())];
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
        let r = if m.preflop_guess > 0.0 && rng.random::<f64>() < m.preflop_guess {
            rng.random::<f64>().powf(m.preflop_power)
        } else {
            read(preflop_rank(h.hole(p)).powf(m.preflop_power), m.preflop_noise, rng)
        };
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
            by_line(
                m,
                h,
                bot,
                match &m.facing_raise_invested {
                    Some(invested) if invested_preflop(h, p) => invested[(raises - 1).min(1)][z],
                    _ => m.facing_raise[(raises - 1).min(1)][z],
                },
            )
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
    let table = usize::from(h.live_count() > 2);
    let st = match h.street() {
        Street::Flop => 0,
        Street::Turn => 1,
        _ => 2,
    };
    let pot = f64::from(h.pot());
    if h.to_call() == 0 {
        let r = read(postflop_rank(h.hole(p), h.board(), rng).max(0.0).powf(m.postflop_power), m.unbet_noise, rng);
        let rates = m.unbet[table][st];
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
        return Intent::RaiseTo((BET_POTS[z] * pot).round() as u32);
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
    let table = match m.facing_table_at_bet_from {
        Some(from) if size >= from => usize::from(h.live_at_bet() > 2),
        _ => table,
    };
    let (raise, cont) = facing[table][st][size];
    let guess = rng.random::<f64>() < m.facing_guess[size];
    let r = if guess {
        rng.random::<f64>()
    } else {
        let strength = if size >= m.range_from { postflop_rank_vs_pairs } else { postflop_rank };
        let noise = match m.facing_noise_mw {
            Some(mw) if table == 1 => mw[size],
            _ => m.facing_noise[size],
        };
        read(strength(h.hole(p), h.board(), rng).max(0.0).powf(m.postflop_power), noise, rng)
    };
    if r >= cont {
        Intent::Fold
    } else if r >= raise || (guess && size >= m.guess_calls_from) {
        Intent::CheckCall
    } else {
        Intent::RaiseTo(h.current_bet() * 3)
    }
}

/// The chance of each preflop move of the player to act at `h` (fold, check or call, raise) with a hand of preflop
/// rank `rank`, under [`intent_by`]'s rates for `m`: its read is the rank plus a normal noise, so each move is the
/// normal chance of the read falling between the move's thresholds, and a short stack's shove whatever it holds is
/// added to the raise. A raise the player cannot make is a call, as the engine plays it; the raise's size is left
/// out, as it does not depend on the hand. With it, the hands a player holds given what it did are weighed exactly,
/// where the simulator would sample them ([`preflop_move_chances`] with the sized raise and the all in summed).
pub fn preflop_likelihood(m: &Model, h: &Hand, rank: f64, bot: usize) -> [f64; 3] {
    let [fold, call, sized, all_in] = preflop_move_chances(m, h, rank, bot);
    [fold, call, sized + all_in]
}

/// [`preflop_likelihood`] with the raise split in two: (fold, call, a sized raise, all in). All in: a short stack's
/// shove ([`Model::short_shove`]) and a re-raise's all-in share ([`THREE_BET_ALL_IN`], [`FOUR_BET_ALL_IN`]), or, when
/// the model sets them, [`Model::shoves`] alone; a sized raise that happens to cover the stack counts as sized. A raise
/// the player cannot make is a call. `bot` is our seat, as [`intent_by`] takes it (a seat past the table's: none).
pub fn preflop_move_chances(m: &Model, h: &Hand, rank: f64, bot: usize) -> [f64; 4] {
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
        by_line(m, h, bot, m.facing_raise[(raises - 1).min(1)][z])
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
    match intent_by(m, h, bot, rng) {
        Intent::Fold => fold_or_check(h, &acts),
        Intent::CheckCall => AbsAction::CheckCall,
        Intent::RaiseTo(target) => nearest_raise(h, &acts, abs, target),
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
            let want = preflop_likelihood(&m, h, rank, 9);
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
                    let want = preflop_move_chances(m, h, preflop_rank(h.hole(p)), 9);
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

    /// A six-max hand, the button at seat 3 (small blind 4, big blind 5, seat 0 first to act), after `acts`.
    fn preflop_after(acts: &[PlayerAction]) -> Hand {
        let cfg = HandConfig { num_players: 6, stack: 10_000, ..HandConfig::default() };
        let mut h = Hand::new(&cfg, 3, std::array::from_fn(|i| i as u8));
        for &a in acts {
            h.apply(a);
        }
        h
    }

    #[test]
    fn a_limper_facing_a_raise_reads_it_by_the_invested_thresholds_when_the_model_has_them() {
        use PlayerAction::{CheckCall, Fold, RaiseTo};
        let folds = Model { preflop_noise: 1e-9, facing_raise: [[(-1.0, 0.0); 6]; 2], ..Model::default() };
        let calls = Model { facing_raise_invested: Some([[(-1.0, 2.0); 6]; 2]), ..folds.clone() };
        // seat 0 limps, the button raises to 3 bb, the blinds fold: seat 0 faces the raise with a limp in
        let limper = preflop_after(&[CheckCall, Fold, Fold, RaiseTo(300), Fold, Fold]);
        // seat 1 raises to 3 bb, everyone folds to the big blind, which has only its blind in
        let fresh = preflop_after(&[Fold, RaiseTo(300), Fold, Fold, Fold]);
        assert_eq!((limper.to_act(), fresh.to_act()), (0, 5));
        assert!(invested_preflop(&limper, 0) && !invested_preflop(&fresh, 5));
        let mut rng = SmallRng::seed_from_u64(5);
        assert_eq!(intent_by(&calls, &limper, NO_BOT, &mut rng), Intent::CheckCall);
        assert_eq!(intent_by(&folds, &limper, NO_BOT, &mut rng), Intent::Fold);
        assert_eq!(intent_by(&calls, &fresh, NO_BOT, &mut rng), Intent::Fold);
        // the small blind that completed has put chips in by choice; one that only posted has not
        let completed = preflop_after(&[Fold, Fold, Fold, Fold, CheckCall, RaiseTo(400)]);
        assert!(invested_preflop(&completed, 4));
        let posted = preflop_after(&[Fold, Fold, Fold, RaiseTo(300)]);
        assert!(!invested_preflop(&posted, 4) && posted.to_act() == 4);
        assert!(serde_json::to_value(Model::default()).expect("serializes").get("facing_raise_invested").is_none());
    }

    #[test]
    fn a_share_of_preflop_players_read_their_hole_at_random_and_a_power_keeps_aces_in_when_the_model_says_so() {
        // seat 0, first to act, holds aces: a close read never folds them unopened; at random they fold as any hand
        let cfg = HandConfig { num_players: 6, stack: 10_000, ..HandConfig::default() };
        let cards = parse_cards("As Ah").expect("cards parse");
        let mut deck: Vec<u8> = (0..52u8).filter(|c| !cards.contains(c)).collect();
        deck.insert(0, cards[0]);
        deck.insert(1, cards[1]);
        let h = Hand::new(&cfg, 3, deck.try_into().expect("52 cards"));
        assert_eq!(h.to_act(), 0);
        let close = Model { preflop_noise: 0.01, unopened: (0.1, 0.3), ..Model::default() };
        let random = Model { preflop_guess: 0.5, ..close.clone() };
        let folds = |m: &Model| {
            let mut rng = SmallRng::seed_from_u64(11);
            (0..20_000).filter(|_| intent_by(m, &h, NO_BOT, &mut rng) == Intent::Fold).count() as f64 / 20_000.0
        };
        assert_eq!(folds(&close), 0.0);
        let f = folds(&random);
        assert!((f - 0.5 * 0.7).abs() < 0.015, "aces fold {f}, a random read folds 70% of the time");
        assert!(serde_json::to_value(Model::default()).expect("serializes").get("preflop_guess").is_none());
        // a power below 1 spreads the strongest reads apart: with the threshold where the same share of holes
        // continues (0.3^0.5 for 30%), aces cross it far less often under the same noise
        let flat = Model { preflop_noise: 0.3, ..close.clone() };
        let spread = Model { preflop_power: 0.5, unopened: (0.1f64.sqrt(), 0.3f64.sqrt()), ..flat.clone() };
        let (f1, f2) = (folds(&flat), folds(&spread));
        assert!(f2 < f1 / 2.0, "aces fold {f1} flat, {f2} spread");
        assert!(serde_json::to_value(Model::default()).expect("serializes").get("preflop_power").is_none());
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
    fn three_players_in_read_a_bet_with_the_multiway_noise_when_the_model_has_one() {
        // 7-3 offsuit on a flop it missed, facing a big bet: read quietly, it folds. Noise of 0.6 multiway only leaves
        // heads-up alone and has the player behind a caller continue now and then.
        let quiet = Model { facing_noise: [0.0; 6], facing_guess: [0.0; 6], ..Model::default() };
        let mw = Model { facing_noise_mw: Some([0.6; 6]), ..quiet.clone() };
        let heads_up = facing_flop_bet_with("7s 3h", 800);
        let behind = facing_flop_bet_behind_a_caller("7s 3h", 1200);
        assert_eq!(continue_share(&mw, &heads_up, 2000), continue_share(&quiet, &heads_up, 2000));
        let (q, l) = (continue_share(&quiet, &behind, 2000), continue_share(&mw, &behind, 2000));
        assert!(l > q + 0.1, "continues behind a caller read quietly {q}, with multiway noise {l}");
        // Off, the field stays out of the model's JSON.
        assert!(serde_json::to_value(Model::default()).expect("serializes").get("facing_noise_mw").is_none());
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

    /// A three-handed flop K-9-2 (pot 300) where the small blind bets `bet` and the big blind folds: the button, with
    /// `hole`, faces it alone, two players left of the three it was bet into.
    fn facing_flop_bet_after_a_fold(hole: &str, bet: u32) -> Hand {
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
        assert_eq!(h.live_at_bet(), 0);
        h.apply(PlayerAction::RaiseTo(bet));
        h.apply(PlayerAction::Fold);
        assert_eq!((h.to_act(), h.live_count(), h.live_at_bet()), (0, 2, 3));
        h
    }

    #[test]
    fn the_last_of_three_facing_a_big_bet_after_a_fold_reads_it_multiway_when_the_model_says_so() {
        // Heads-up thresholds continue every 3-6 pot flop bet, multiway ones none. A 4-pot bet (1200 into 300) into
        // three, the big blind folding: by the players left the button reads it heads-up, by those it was bet into
        // multiway. Smaller sizes stay by the players left.
        let mut quiet = Model { facing_noise: [0.0; 6], facing_guess: [0.0; 6], ..Model::default() };
        quiet.facing[0][0][4] = (-1.0, 2.0);
        quiet.facing[1][0][4] = (-1.0, -1.0);
        quiet.facing[0][0][1] = (-1.0, 2.0);
        quiet.facing[1][0][1] = (-1.0, -1.0);
        let at_bet = Model { facing_table_at_bet_from: Some(4), ..quiet.clone() };
        let big = facing_flop_bet_after_a_fold("7s 3h", 1200);
        assert_eq!(continue_share(&quiet, &big, 500), 1.0);
        assert_eq!(continue_share(&at_bet, &big, 500), 0.0);
        let small = facing_flop_bet_after_a_fold("7s 3h", 200);
        assert_eq!(continue_share(&at_bet, &small, 500), 1.0);
        // A new street starts with no bet made.
        let mut called = big.clone();
        called.apply(PlayerAction::CheckCall);
        assert_eq!((called.street(), called.live_at_bet()), (Street::Turn, 0));
        assert!(serde_json::to_value(Model::default()).expect("serializes").get("facing_table_at_bet_from").is_none());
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
    fn a_model_file_with_a_field_this_code_does_not_know_is_refused() {
        let mut json = serde_json::to_value(Model::default()).expect("serializes");
        assert!(serde_json::from_value::<Model>(json.clone()).is_ok());
        json["facing_noise_later"] = serde_json::json!([0.1, 0.1, 0.1, 0.1, 0.1, 0.1]);
        let refused = serde_json::from_value::<Model>(json).expect_err("an unknown field is refused");
        assert!(refused.to_string().contains("facing_noise_later"), "{refused}");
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
}
