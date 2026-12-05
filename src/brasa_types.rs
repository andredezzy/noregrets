//! Brasa's players preflop as a population of player types (m21): each player is one type for all its hands, and
//! each type reads its hand by thresholds of its own. Fitted by EM on the preflop decisions at our R$0.10 tables
//! (callers-check/preflop/m21fit.py; the type file is m21/FORMAT.md), a type's chance of each move is:
//!
//! - its read: the log of the hand's preflop rank plus a normal noise, under the spot's raise threshold a raise and
//!   under its continue threshold a call. Facing 25 bb or more the hand is ranked against the top 20% of hands (the
//!   hands that bet that big) with a noise of its own, and a share of players calls whatever they hold;
//! - its jams: in each stack depth and spot (unraised or facing a raise) a type jams any two cards with a chance of
//!   its own; the rest act by the read, a raise of which is all in a share of the time (`jam_share`), or (with
//!   `jam_threshold`) a hand whose plain read falls under the jam threshold jams and the read's raises are not all in;
//! - a player who can't cover the bet faced continues all in whatever move its read makes.
//!
//! The spots are the fit's: the big blind's option; unopened; facing one, then two or more raises, by the raise's
//! size (the call it takes, no more than the player's chips at the hand's start, up to 3, 6, 12, 25, 50 big blinds
//! and above) and whether the player put chips in by choice before on the street. A seat's type for the hand is the
//! one [`Hand::set_seat_type`] set, else drawn from the deal by each type's share of the seat-hands at our tables: a
//! seat keeps it for the whole hand.

use crate::brasa::{preflop_rank, reraise, Intent, FOUR_BET_X, OPEN_BB, THREE_BET_X};
use crate::engine::{Hand, PlayerAction};
use rand::rngs::SmallRng;
use rand::Rng;
use serde::{Deserialize, Serialize};

/// From this raise faced (the call it takes, in big blinds), a hand is read against strong hands with its own noise.
pub const BIG_BB: f64 = 25.0;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreflopTypes {
    /// The raise-size buckets' upper bounds, in big blinds of the call it takes (no more than the player's chips at
    /// the hand's start): [3, 6, 12, 25, 50].
    pub sizes_bb: Vec<f64>,
    /// The jam terms' stack-depth bands, as the lower bounds of all but the first in big blinds of the player's chips
    /// at the hand's start: [25, 60] is under 25, 25 to 60 and 60 and more.
    pub depths_bb: Vec<f64>,
    /// Each hand class's preflop rank ([`preflop_rank`]) and its rank against the top 20% of hands, the rank read
    /// facing 25 bb or more; sorted by the first.
    pub jam_ranks: Vec<(f64, f64)>,
    /// Each type's share of the seat-hands at our tables: the type a seat nothing is known about plays.
    pub seat_share: Vec<f64>,
    /// The same by the seat's chips at the hand's start, in bands whose lower bounds (all but the first's) are
    /// `seat_share_depths_bb`: regulars sit deep (R$0.10: 19% of the seat-hands under 25 bb, 43% at 60-100 bb).
    /// Empty: `seat_share` at every depth.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seat_share_depths_bb: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seat_share_by_depth: Vec<Vec<f64>>,
    /// The temper of a known player's evidence across hands, fit on held-out hands: its type prior is each type's
    /// `weight` times exp(tau x the log chance the type gave the player's actions in its earlier hands). Below 1, a
    /// player's few hands move the belief less than at face value. 1 when the file has none.
    #[serde(default = "untempered")]
    pub tau: f64,
    /// The jam terms facing a raise split by whose raise it is: three groups a depth band (unraised, facing another
    /// player's raise, facing the bot's), not two. Brasa's players respect our bots' re-raises.
    #[serde(default)]
    pub jam_vs_bot: bool,
    /// With no legal raise ([`Spot::no_raise`]: none is legal, or every other seat folded or is all in), a player can only
    /// call or fold: a covering player there acts as one who can't cover (its continue is the read's call and raise
    /// bands). Fit files with `jamcall`; false reads as before.
    #[serde(default)]
    pub allin_calls: bool,
    /// Facing 3+ raises at a call of [`BIG_BB`] or more ([`PreflopTypes::reraised`]): the read's own tables
    /// ([`PlayerType::facing_reraised`]) and a jam group of its own, the last of each depth band. Live, a player who
    /// 3-bet and jams over a 4-bet does so with about its whole range, so the fit's jams there are any two cards (the
    /// file's `jam_share` is 0 in that group). Fit files with `reraise`; false reads as before.
    #[serde(default)]
    pub reraise: bool,
    pub types: Vec<PlayerType>,
}

fn untempered() -> f64 {
    1.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlayerType {
    pub name: String,
    /// The type's share of players: the prior of a player never seen.
    pub weight: f64,
    /// The read's noise, and its noise facing 25 bb or more.
    pub noise: f64,
    pub noise_25bb: f64,
    /// Facing 25 bb or more, the share who call whatever they hold.
    pub call_any_25bb: f64,
    /// The raise threshold at the big blind's option.
    pub option: f64,
    /// Unopened: (raise, continue) thresholds.
    pub unopened: (f64, f64),
    /// Facing one, then two or more raises: by size bucket, then not invested / invested on the street before,
    /// (raise, continue) thresholds.
    pub facing: [Vec<[(f64, f64); 2]>; 2],
    /// The same facing the bot's raise (the bot: the seat the model plays against), when the fit split them: facing
    /// a 2nd raise of 12 bb or more, Brasa's players continue 9-14 points less often against our bots' than others'.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facing_vs_bot: Option<[Vec<[(f64, f64); 2]>; 2]>,
    /// With `reraise`, facing 3+ raises at a call of [`BIG_BB`] or more: by size bucket, then not invested / invested,
    /// (raise, continue) thresholds; the `_vs_bot` twin for the bot's raises when the fit split them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facing_reraised: Option<Vec<[(f64, f64); 2]>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facing_reraised_vs_bot: Option<Vec<[(f64, f64); 2]>>,
    /// By jam group (depth band x unraised, facing a raise): the chance of jamming any two cards.
    pub jam_any: Vec<f64>,
    /// By jam group: the share of the read's raises that are all in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jam_share: Option<Vec<f64>>,
    /// By jam group: the plain read's jam threshold (the read's own raises are then never all in).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jam_threshold: Option<Vec<f64>>,
}

/// What a typed player reads at its preflop decision: the fit's features.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot {
    /// The big blind's option: nothing to call.
    pub option: bool,
    pub raises: usize,
    /// The bet to match and the player's chips at the hand's start, in big blinds.
    pub bet_bb: f64,
    pub chips_bb: f64,
    /// Put chips in by choice before on the street.
    pub invested: bool,
    /// The raise faced is the bot's (`bot` in [`Spot::of`]).
    pub vs_bot: bool,
    /// Facing a raise, no raise is possible: none is legal, or every other seat has folded or is all in.
    pub no_raise: bool,
}

impl Spot {
    /// Seat `p`'s spot at `h`; `bot` is the seat the model plays against (none: no seat is the bot).
    pub fn of(h: &Hand, p: usize, bot: Option<usize>) -> Spot {
        let bb = f64::from(h.big_blind());
        let raises = usize::from(h.n_raises());
        Spot {
            option: h.to_call() == 0,
            raises,
            bet_bb: f64::from(h.current_bet()) / bb,
            chips_bb: f64::from(h.stack(p) + h.hand_commit(p)) / bb,
            invested: h.invested_preflop(p),
            vs_bot: raises > 0 && bot.is_some() && h.aggressor() == bot,
            // facing a raise, no legal raise (a short all-in didn't reopen it, or the bet can't be covered) or no one left
            // who could answer one: every other seat folded or all in
            no_raise: raises > 0
                && (h.raise_bounds().is_none() || (0..h.num_players()).all(|q| q == p || h.folded(q) || h.stack(q) == 0)),
        }
    }

    /// The player's chips cover the bet, so it can raise (unraised spots always count).
    pub fn covers(&self) -> bool {
        self.raises == 0 || self.chips_bb > self.bet_bb + 1e-9
    }
}

/// The chance a standard normal falls below `x`, to a relative error near 1e-15: a series for the error function
/// near the middle, a continued fraction in the tails.
pub fn ndtr(x: f64) -> f64 {
    let z = x.abs() / std::f64::consts::SQRT_2;
    let erfc = if z < 2.5 {
        // erf(z) = 2z/sqrt(pi) e^(-z^2) sum (2z^2)^n / (1*3*...*(2n+1)): positive terms, no cancellation
        let (mut term, mut sum, mut n) = (1.0f64, 1.0f64, 0.0f64);
        while term > sum * 1e-17 {
            n += 1.0;
            term *= 2.0 * z * z / (2.0 * n + 1.0);
            sum += term;
        }
        1.0 - 2.0 * z / std::f64::consts::PI.sqrt() * (-z * z).exp() * sum
    } else {
        // erfc(z) = e^(-z^2)/sqrt(pi) / (z + (1/2)/(z + 1/(z + (3/2)/(z + ...)))), by Lentz's method
        let tiny = 1e-300;
        let mut f = z;
        let (mut c, mut d) = (z, 0.0f64);
        for k in 1..300 {
            let a = f64::from(k) / 2.0;
            d = z + a * d;
            d = if d.abs() < tiny { tiny } else { d };
            c = z + a / c;
            c = if c.abs() < tiny { tiny } else { c };
            d = 1.0 / d;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        (-z * z).exp() / std::f64::consts::PI.sqrt() / f
    };
    if x < 0.0 {
        0.5 * erfc
    } else {
        1.0 - 0.5 * erfc
    }
}

impl PreflopTypes {
    /// A hand class's rank against the top 20% (the read facing 25 bb or more), by its [`preflop_rank`].
    pub fn jam_rank(&self, rank: f64) -> f64 {
        self.jam_ranks[self.class_of(rank)].1
    }

    /// A hand class's index in [`PreflopTypes::jam_ranks`], by its [`preflop_rank`].
    pub fn class_of(&self, rank: f64) -> usize {
        let i = self.jam_ranks.partition_point(|&(r, _)| r < rank - 1e-9);
        match self.jam_ranks.get(i) {
            Some(&(r, _)) if (r - rank).abs() <= 1e-9 => i,
            _ => panic!("preflop rank {rank} is not a hand class of the type file's jam ranks"),
        }
    }

    /// Each hand class's number of combos (in [`PreflopTypes::jam_ranks`]' order): 6 a pair, 4 suited, 12 offsuit.
    pub fn class_counts(&self) -> Vec<usize> {
        let mut count = vec![0usize; self.jam_ranks.len()];
        for c in crate::search::all_combos() {
            count[self.class_of(preflop_rank(c))] += 1;
        }
        count
    }

    /// With `reraise`: the spot faces 3+ raises at a call of [`BIG_BB`] or more (the call capped at the player's chips).
    pub fn reraised(&self, s: &Spot) -> bool {
        self.reraise && s.raises >= 3 && s.bet_bb.min(s.chips_bb) >= BIG_BB
    }

    /// The jam group of a spot: its depth band, then unraised or facing a raise (with `jam_vs_bot`: facing another
    /// player's raise or the bot's; with `reraise`: last, facing 3+ raises at a 25 bb+ call).
    pub fn group(&self, s: &Spot) -> usize {
        let band = self.depths_bb.iter().filter(|&&d| s.chips_bb >= d).count();
        let kinds = 2 + usize::from(self.jam_vs_bot) + usize::from(self.reraise);
        let facing = if s.raises == 0 {
            0
        } else if self.reraised(s) {
            kinds - 1
        } else if self.jam_vs_bot && s.vs_bot {
            2
        } else {
            1
        };
        band * kinds + facing
    }

    /// Type `t`'s read at spot `s` for a hand of preflop rank `rank`: (fold, call, raise), each floored at 1e-12 as
    /// the fit scores them.
    pub fn read(&self, t: usize, s: &Spot, rank: f64) -> [f64; 3] {
        let ty = &self.types[t];
        let (raise, cont, big) = if s.option {
            (ty.option, None, false)
        } else if s.raises == 0 {
            (ty.unopened.0, Some(ty.unopened.1), false)
        } else {
            let call = s.bet_bb.min(s.chips_bb);
            let z = self.sizes_bb.iter().position(|&b| call < b).unwrap_or(self.sizes_bb.len());
            let (r, c) = match (self.reraised(s), &ty.facing_reraised) {
                (true, Some(f)) => {
                    ty.facing_reraised_vs_bot.as_ref().filter(|_| s.vs_bot).unwrap_or(f)[z][usize::from(s.invested)]
                }
                _ => {
                    let facing = ty.facing_vs_bot.as_ref().filter(|_| s.vs_bot).unwrap_or(&ty.facing);
                    facing[(s.raises - 1).min(1)][z][usize::from(s.invested)]
                }
            };
            (r, Some(c), call >= BIG_BB)
        };
        let (at, sd, guess) =
            if big { (self.jam_rank(rank).ln(), ty.noise_25bb, ty.call_any_25bb) } else { (rank.ln(), ty.noise, 0.0) };
        let raises = ndtr((raise - at) / sd);
        let continues = cont.map_or(1.0, |c| ndtr((c - at) / sd));
        [
            ((1.0 - guess) * (1.0 - continues)).max(1e-12),
            (guess + (1.0 - guess) * (continues - raises)).max(1e-12),
            ((1.0 - guess) * raises).max(1e-12),
        ]
    }

    /// Type `t`'s chance of each move at spot `s` with a hand of preflop rank `rank`: fold, call, a raise that is
    /// not all in, an all-in raise. A player who can't cover the bet only folds or calls (all in).
    pub fn moves(&self, t: usize, s: &Spot, rank: f64) -> [f64; 4] {
        let ty = &self.types[t];
        let p = self.read(t, s, rank);
        let g = self.group(s);
        let j = ty.jam_any[g];
        if let Some(th) = &ty.jam_threshold {
            let jams = ndtr((th[g] - rank.ln()) / ty.noise);
            let rest = (1.0 - j) * (1.0 - jams);
            let jam = j + (1.0 - j) * jams;
            return if self.covers(s) {
                [rest * p[0], rest * p[1], rest * p[2], jam]
            } else {
                [rest * p[0], jam + rest * (p[1] + p[2]), 0.0, 0.0]
            };
        }
        let all_in = ty.jam_share.as_ref().map_or(0.0, |m| m[g]);
        if self.covers(s) {
            [(1.0 - j) * p[0], (1.0 - j) * p[1], (1.0 - j) * (1.0 - all_in) * p[2], j + (1.0 - j) * all_in * p[2]]
        } else {
            [(1.0 - j) * p[0], j + (1.0 - j) * (p[1] + p[2]), 0.0, 0.0]
        }
    }

    /// Whether the player at `s` can put in a raise as the fit reads it: [`Spot::covers`], and with `allin_calls` not
    /// when no raise is possible ([`Spot::no_raise`]).
    pub fn covers(&self, s: &Spot) -> bool {
        s.covers() && !(self.allin_calls && s.no_raise)
    }

    /// The type prior of a known player: `history` holds, per type, the summed log chance of the player's actions in
    /// its earlier hands, tempered by `tau`. Empty for a player never seen, whose prior is the types' `weight`s at the
    /// file's stake (not the seat shares: those are for a seat whose player is unknown). Sums to 1.
    pub fn player_prior(&self, history: &[f64]) -> Vec<f64> {
        assert!(history.is_empty() || history.len() == self.types.len(), "one log chance per type");
        let logs: Vec<f64> = (self.types.iter().enumerate())
            .map(|(k, t)| t.weight.ln() + self.tau * history.get(k).copied().unwrap_or(0.0))
            .collect();
        let top = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = logs.iter().map(|x| (x - top).exp()).collect();
        let total: f64 = w.iter().sum();
        w.into_iter().map(|x| x / total).collect()
    }

    /// The type shares a seat with `chips_bb` at the hand's start is drawn by.
    pub fn shares_at(&self, chips_bb: f64) -> &[f64] {
        if self.seat_share_by_depth.is_empty() {
            return &self.seat_share;
        }
        &self.seat_share_by_depth[self.seat_share_depths_bb.iter().filter(|&&d| chips_bb >= d).count()]
    }

    /// The type seat `p` plays this hand: the one set on the hand, else drawn from the deal (every seat's holes and
    /// `p`) by the seat-hand shares at its chips ([`PreflopTypes::shares_at`]), so a seat keeps it for every decision
    /// of the hand.
    pub fn seat_type(&self, h: &Hand, p: usize) -> usize {
        if let Some(t) = h.seat_type(p).filter(|&t| t < self.types.len()) {
            return t;
        }
        let chips_bb = f64::from(h.stack(p) + h.hand_commit(p)) / f64::from(h.big_blind());
        let shares = self.shares_at(chips_bb);
        let mut x = 0x6d32_315f_7479_7065u64 ^ p as u64;
        for q in 0..h.num_players() {
            let c = h.hole(q);
            x = splitmix64(x ^ (u64::from(c[0]) << 8 | u64::from(c[1])));
        }
        let u = (splitmix64(x) >> 11) as f64 / (1u64 << 53) as f64;
        let mut acc = 0.0;
        let total: f64 = shares.iter().sum();
        for (t, &w) in shares.iter().enumerate() {
            acc += w / total;
            if u < acc {
                return t;
            }
        }
        self.types.len() - 1
    }

    /// The preflop decision of the player to act at `h`, by its type's chances of each move; a raise that is not all
    /// in is sized as Brasa's players size theirs (opens, 3-bets and later re-raises).
    pub fn intent(&self, h: &Hand, bot: usize, rng: &mut SmallRng) -> Intent {
        let p = h.to_act();
        let s = Spot::of(h, p, Some(bot));
        let mv = self.moves(self.seat_type(h, p), &s, preflop_rank(h.hole(p)));
        let total: f64 = mv.iter().sum();
        let mut r = rng.random::<f64>() * total;
        let mut k = 0;
        while k < 3 && r >= mv[k] {
            r -= mv[k];
            k += 1;
        }
        let bb = h.big_blind();
        match k {
            0 => Intent::Fold,
            1 => Intent::CheckCall,
            2 if s.option => Intent::RaiseTo(OPEN_BB[rng.random_range(0..OPEN_BB.len())] * bb + h.current_bet()),
            2 if s.raises == 0 => Intent::RaiseTo(OPEN_BB[rng.random_range(0..OPEN_BB.len())] * bb),
            2 if s.raises == 1 => reraise(h, 0.0, &THREE_BET_X, rng),
            2 => reraise(h, 0.0, &FOUR_BET_X, rng),
            _ => Intent::RaiseTo(u32::MAX),
        }
    }
}

/// Which of [`PreflopTypes::moves`]'s moves the concrete action `a` of the player to act at `h` is: 0 fold, 1 call
/// (or check, or any continue by a player who can't cover the bet; a fold at the option is its check), 2 a raise that
/// is not all in, 3 an all-in raise (to the player's chips at the hand's start or more).
pub fn move_of(h: &Hand, a: PlayerAction) -> usize {
    let p = h.to_act();
    let s = Spot::of(h, p, None);
    match a {
        PlayerAction::Fold if !s.option => 0,
        PlayerAction::Fold | PlayerAction::CheckCall => 1,
        PlayerAction::RaiseTo(_) if !s.covers() => 1,
        PlayerAction::RaiseTo(to) if to >= h.stack(p) + h.hand_commit(p) => 3,
        PlayerAction::RaiseTo(_) => 2,
    }
}

/// One seat's belief over its type and hand class through a hand's preflop: per type, the type's prior times its
/// chance of the seat's moves so far for each of the 169 classes (in [`PreflopTypes::jam_ranks`]' order). Its
/// hand-class posterior (types mixed) and type posterior given a hand follow; the hand classes start at their counts
/// of combos.
#[derive(Clone, Debug)]
pub struct SeatBelief {
    /// weight[type][class], unnormalized.
    weight: Vec<Vec<f64>>,
}

impl SeatBelief {
    /// A seat with `chips_bb` at the hand's start, nothing seen yet: the seat-hand shares at its depth, or `prior`.
    pub fn new(pt: &PreflopTypes, chips_bb: f64, prior: Option<&[f64]>) -> SeatBelief {
        let shares = prior.unwrap_or_else(|| pt.shares_at(chips_bb));
        let total: f64 = shares.iter().sum();
        let count = pt.class_counts();
        let combos: usize = count.iter().sum();
        let classes: Vec<f64> = count.iter().map(|&c| c as f64 / combos as f64).collect();
        SeatBelief { weight: shares.iter().map(|&w| classes.iter().map(|&c| w / total * c).collect()).collect() }
    }

    /// The seat to act at `h` takes the concrete action `a`: every type's weight of every class times its chance of
    /// that move. `bot` is the seat the model plays against (the hero whose opponents these are).
    pub fn observe(&mut self, pt: &PreflopTypes, h: &Hand, a: PlayerAction, bot: Option<usize>) {
        let s = Spot::of(h, h.to_act(), bot);
        // with `allin_calls`, any continue with no legal raise is the non-covering continue (move 1)
        let k = match move_of(h, a) {
            k if k >= 2 && !pt.covers(&s) => 1,
            k => k,
        };
        for (t, w) in self.weight.iter_mut().enumerate() {
            for (c, x) in w.iter_mut().enumerate() {
                *x *= pt.moves(t, &s, pt.jam_ranks[c].0)[k];
            }
        }
    }

    /// The hand-class posterior, types mixed, summing to one over the 169 classes (weights per class, not per combo).
    pub fn classes(&self) -> Vec<f64> {
        let n = self.weight[0].len();
        let mix: Vec<f64> = (0..n).map(|c| self.weight.iter().map(|w| w[c]).sum()).collect();
        let total: f64 = mix.iter().sum();
        mix.iter().map(|x| x / total).collect()
    }

    /// Each combo's weight (indexed like [`crate::search::all_combos`]): its class's posterior over the class's combo
    /// count, so the combos of a class share its weight.
    pub fn combo_weights(&self, pt: &PreflopTypes) -> Vec<f64> {
        let class_of: Vec<usize> = crate::search::all_combos().iter().map(|&c| pt.class_of(preflop_rank(c))).collect();
        let count = pt.class_counts();
        let classes = self.classes();
        class_of.iter().map(|&c| classes[c] / count[c] as f64).collect()
    }

    /// The type posterior of a seat holding a hand of preflop rank `rank`.
    pub fn types_given(&self, pt: &PreflopTypes, rank: f64) -> Vec<f64> {
        let c = pt.class_of(rank);
        let total: f64 = self.weight.iter().map(|w| w[c]).sum();
        self.weight.iter().map(|w| w[c] / total).collect()
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brasa::Model;
    use crate::engine::HandConfig;
    use rand::SeedableRng;

    /// An m21 engine model (callers-check/preflop/make21model.py) named by `M21_MODEL`.
    fn model_from_env() -> Option<Model> {
        let path = std::env::var("M21_MODEL").ok()?;
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        Some(serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}")))
    }

    fn hand(stacks: &[u32], button: usize, sb: u32, bb: u32) -> Hand {
        let deck: [u8; 52] = std::array::from_fn(|i| i as u8);
        let cfg = HandConfig { num_players: stacks.len(), stack: stacks.iter().copied().max().unwrap_or(0), sb, bb };
        Hand::new_with_stacks(&cfg, button, deck, stacks)
    }


    /// A covering player facing an all-in with every other seat folded or all in has no raise to make; one more seat
    /// still holding chips keeps a raise possible.
    #[test]
    fn a_jam_no_one_can_answer_leaves_no_raise() {
        let mut h = hand(&[1000, 200, 1000], 0, 5, 10);
        h.apply(PlayerAction::Fold);
        h.apply(PlayerAction::RaiseTo(200));
        assert_eq!(h.to_act(), 2);
        let s = Spot::of(&h, 2, None);
        assert!(s.covers() && s.no_raise);
        let mut h = hand(&[1000, 200, 1000], 0, 5, 10);
        h.apply(PlayerAction::CheckCall);
        h.apply(PlayerAction::RaiseTo(200));
        assert_eq!(h.to_act(), 2);
        assert!(!Spot::of(&h, 2, None).no_raise);
    }

    /// The engine's chance of each move matches the fit's (golden21.py, jamcheck21.py's formulas) at every preflop
    /// decision of the allin lane's shown spots, for every type and 12 hand classes. Run with M21_MODEL and
    /// M21_GOLDEN (golden21.py's output for the same type file): cargo test --lib golden -- --ignored
    #[test]
    #[ignore]
    fn golden_moves_match_the_fit() {
        let (Some(m), Ok(golden)) = (model_from_env(), std::env::var("M21_GOLDEN")) else {
            panic!("set M21_MODEL and M21_GOLDEN");
        };
        let pt = m.preflop_types.as_ref().expect("the model has preflop types");
        let (mut checked, mut off_order, mut worst) = (0usize, 0usize, 0.0f64);
        for line in std::fs::read_to_string(&golden).unwrap().lines() {
            let g: serde_json::Value = serde_json::from_str(line).unwrap();
            let stacks: Vec<u32> = g["stacks"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
            let get = |k: &str| g[k].as_u64().unwrap() as u32;
            let mut h = hand(&stacks, get("button") as usize, get("small_blind"), get("big_blind"));
            let mut in_order = true;
            for a in g["actions"].as_array().unwrap() {
                let p = a["player"].as_u64().unwrap() as usize;
                if h.is_terminal() || h.to_act() != p {
                    in_order = false;
                    break;
                }
                h.apply(match a["action"].as_str().unwrap() {
                    "fold" => PlayerAction::Fold,
                    "call" => PlayerAction::CheckCall,
                    _ => PlayerAction::RaiseTo(a["raise_to"].as_u64().unwrap() as u32),
                });
            }
            let p = g["player"].as_u64().unwrap() as usize;
            if !in_order || h.is_terminal() || h.to_act() != p {
                off_order += 1;
                continue;
            }
            // the seat the model plays against: the spot's hero (our bot), when the fixture names it
            let bot = g["hero"].as_u64().map(|x| x as usize);
            let s = Spot::of(&h, p, bot);
            let f = &g["features"];
            if let Some(vb) = f["vs_bot"].as_bool() {
                assert_eq!(s.vs_bot, vb, "{line}");
            }
            if let Some(nr) = f["no_raise"].as_bool() {
                assert_eq!(s.no_raise, nr, "{line}");
            }
            assert_eq!(s.option, f["option"].as_bool().unwrap(), "{line}");
            assert_eq!(s.raises, f["raises"].as_u64().unwrap() as usize, "{line}");
            assert!((s.bet_bb - f["cur"].as_f64().unwrap()).abs() < 1e-9, "{line}");
            assert!((s.chips_bb - f["stack"].as_f64().unwrap()).abs() < 1e-9, "{line}");
            assert_eq!(s.invested, f["invested"].as_bool().unwrap(), "{line}");
            assert_eq!(s.covers(), f["cover"].as_bool().unwrap() || s.raises == 0, "{line}");
            let ranks: Vec<f64> = g["ranks"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
            for (t, by_rank) in g["moves"].as_array().unwrap().iter().enumerate() {
                for (r, want) in ranks.iter().zip(by_rank.as_array().unwrap()) {
                    let got = pt.moves(t, &s, *r);
                    for (k, w) in want.as_array().unwrap().iter().enumerate() {
                        let d = (got[k] - w.as_f64().unwrap()).abs();
                        worst = worst.max(d);
                        assert!(d < 1e-9, "type {t} rank {r} move {k}: engine {got:?}, fit {want}; {line}");
                    }
                }
            }
            checked += 1;
        }
        eprintln!("golden: {checked} decisions checked, {off_order} out of the engine's order, worst gap {worst:e}");
        assert!(checked * 10 >= (checked + off_order) * 9, "under 90% of the decisions replayed in the engine's order");
    }

    /// A seat's hand-class posterior through its preflop line matches the jam check's (posterior21.py, jamcheck21.py's
    /// Model with the seat-hand shares by depth) for every opponent of the allin lane's preflop shown spots. Run with
    /// M21_MODEL and M21_BELIEFS: cargo test --lib golden -- --ignored
    #[test]
    #[ignore]
    fn golden_beliefs_match_the_jam_check() {
        let (Some(m), Ok(golden)) = (model_from_env(), std::env::var("M21_BELIEFS")) else {
            panic!("set M21_MODEL and M21_BELIEFS");
        };
        let pt = m.preflop_types.as_ref().expect("the model has preflop types");
        let (mut checked, mut off_order, mut worst) = (0usize, 0usize, 0.0f64);
        for line in std::fs::read_to_string(&golden).unwrap().lines() {
            let g: serde_json::Value = serde_json::from_str(line).unwrap();
            let stacks: Vec<u32> = g["stacks"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
            let get = |k: &str| g[k].as_u64().unwrap() as u32;
            let (bb, who) = (get("big_blind"), get("player") as usize);
            let mut h = hand(&stacks, get("button") as usize, get("small_blind"), bb);
            // "depth": the seat-hand shares at the seat's chips (the world's draw); "weight": a never-seen player
            let never_seen = pt.player_prior(&[]);
            let prior = (g["prior"].as_str() == Some("weight")).then_some(never_seen.as_slice());
            let mut belief = SeatBelief::new(pt, f64::from(stacks[who]) / f64::from(bb), prior);
            let mut in_order = true;
            for a in g["actions"].as_array().unwrap() {
                let p = a["player"].as_u64().unwrap() as usize;
                if h.is_terminal() || h.to_act() != p {
                    in_order = false;
                    break;
                }
                let act = match a["action"].as_str().unwrap() {
                    "fold" => PlayerAction::Fold,
                    "call" => PlayerAction::CheckCall,
                    _ => PlayerAction::RaiseTo(a["raise_to"].as_u64().unwrap() as u32),
                };
                if p == who {
                    belief.observe(pt, &h, act, g["hero"].as_u64().map(|x| x as usize));
                }
                h.apply(act);
            }
            if !in_order {
                off_order += 1;
                continue;
            }
            for (got, want) in belief.classes().iter().zip(g["classes"].as_array().unwrap()) {
                let d = (got - want.as_f64().unwrap()).abs();
                worst = worst.max(d);
                assert!(d < 1e-9, "class posterior {got} vs {want}: {line}");
            }
            checked += 1;
        }
        eprintln!("beliefs: {checked} seats checked, {off_order} out of the engine's order, worst gap {worst:e}");
        assert!(checked * 10 >= (checked + off_order) * 9, "under 90% of the seats replayed in the engine's order");
    }

    /// Every hand class's engine rank has a jam rank in the type file (the file's ranks are the engine's).
    #[test]
    #[ignore]
    fn every_hand_class_has_a_jam_rank() {
        let m = model_from_env().expect("set M21_MODEL");
        let pt = m.preflop_types.as_ref().unwrap();
        for a in 0..52u8 {
            for b in (a + 1)..52u8 {
                assert!(pt.jam_rank(preflop_rank([a, b])) > 0.0);
            }
        }
    }

    /// A seat keeps its drawn type for the hand, and the draws follow the seat-hand shares at its depth.
    #[test]
    #[ignore]
    fn seat_types_follow_the_shares_at_each_depth_and_hold_for_the_hand() {
        let m = model_from_env().expect("set M21_MODEL");
        let pt = m.preflop_types.as_ref().unwrap();
        let mut rng = SmallRng::seed_from_u64(7);
        for chips in [1_500u32, 4_000, 8_000, 15_000] {
            let mut counts = vec![0usize; pt.types.len()];
            let n = 40_000;
            for _ in 0..n {
                let mut deck: [u8; 52] = std::array::from_fn(|i| i as u8);
                for i in (1..52).rev() {
                    deck.swap(i, rng.random_range(0..=i));
                }
                let cfg = HandConfig { num_players: 6, stack: chips, sb: 50, bb: 100 };
                let mut h = Hand::new_with_stacks(&cfg, 0, deck, &[chips; 6]);
                let p = h.to_act();
                let t = pt.seat_type(&h, p);
                h.apply(PlayerAction::CheckCall);
                assert_eq!(pt.seat_type(&h, p), t, "a seat keeps its type through the hand");
                counts[t] += 1;
            }
            let shares = pt.shares_at(f64::from(chips) / 100.0);
            let total: f64 = shares.iter().sum();
            for (t, &c) in counts.iter().enumerate() {
                let want = shares[t] / total;
                let got = c as f64 / n as f64;
                assert!((got - want).abs() < 4.0 * (want * (1.0 - want) / n as f64).sqrt() + 1e-3, "{chips}: type {t} {got} vs {want}");
            }
        }
    }

    /// The moves a typed player makes follow its chances: a set type facing a 30 bb raise at 100 bb.
    #[test]
    #[ignore]
    fn intents_follow_the_move_chances() {
        let m = model_from_env().expect("set M21_MODEL");
        let pt = m.preflop_types.as_ref().unwrap();
        let mut h = hand(&[10_000; 6], 0, 50, 100);
        h.apply(PlayerAction::RaiseTo(3_000));
        let p = h.to_act();
        let raiser = h.aggressor().expect("a raise was made");
        for (t, bot) in (0..pt.types.len()).flat_map(|t| [(t, raiser), (t, p)]) {
            h.set_seat_type(p, Some(t));
            let want = pt.moves(t, &Spot::of(&h, p, Some(bot)), preflop_rank(h.hole(p)));
            let total: f64 = want.iter().sum();
            let mut counts = [0usize; 4];
            let mut rng = SmallRng::seed_from_u64(11 + t as u64);
            let n = 200_000;
            for _ in 0..n {
                let k = match pt.intent(&h, bot, &mut rng) {
                    Intent::Fold => 0,
                    Intent::CheckCall => 1,
                    Intent::RaiseTo(u32::MAX) => 3,
                    Intent::RaiseTo(_) => 2,
                };
                counts[k] += 1;
            }
            for k in 0..4 {
                let w = want[k] / total;
                let got = counts[k] as f64 / n as f64;
                assert!((got - w).abs() < 4.0 * (w * (1.0 - w) / n as f64).sqrt() + 1e-4, "type {t} move {k}: {got} vs {w}");
            }
        }
    }

    /// With `jam_vs_bot` a depth band has three jam groups (unraised, facing another player's raise, facing the
    /// bot's), and a type with `facing_vs_bot` reads its thresholds for the bot's raises from it.
    #[test]
    fn the_bots_raise_has_its_own_jam_group_and_thresholds() {
        let facing = |x: f64| serde_json::json!([vec![[[x, x], [x, x]]; 6], vec![[[x, x], [x, x]]; 6]]);
        let pt: PreflopTypes = serde_json::from_value(serde_json::json!({"sizes_bb": [3, 6, 12, 25, 50],
            "depths_bb": [25, 60], "jam_ranks": [[0.5, 0.5]], "seat_share": [1.0], "jam_vs_bot": true,
            "types": [{"name": "t", "weight": 1.0, "noise": 1.0, "noise_25bb": 1.0, "call_any_25bb": 0.0,
                       "option": 0.0, "unopened": [0.0, 0.0], "facing": facing(-1.0), "facing_vs_bot": facing(1.0),
                       "jam_any": vec![0.0; 9]}]}))
        .unwrap();
        let spot = |raises: usize, chips_bb: f64, vs_bot: bool| Spot {
            option: false, raises, bet_bb: 3.0, chips_bb, invested: false, vs_bot, no_raise: false,
        };
        assert_eq!(pt.group(&spot(0, 30.0, false)), 3);
        assert_eq!(pt.group(&spot(1, 30.0, false)), 4);
        assert_eq!(pt.group(&spot(1, 30.0, true)), 5);
        assert_eq!(pt.group(&spot(1, 80.0, true)), 8);
        // thresholds -1 against others, +1 against the bot: a hand of rank 0.5 (ln -0.69) raises more against the bot
        let others = pt.read(0, &spot(1, 30.0, false), 0.5);
        let bots = pt.read(0, &spot(1, 30.0, true), 0.5);
        assert!(bots[2] > others[2] + 0.3, "{bots:?} vs {others:?}");
    }

    /// With `reraise`, 3+ raises at a 25 bb+ call read their own tables and jam group; a jam there is any two cards.
    #[test]
    fn a_reraised_spot_reads_its_own_tables_and_jams_any_two() {
        let facing = |x: f64| serde_json::json!([vec![[[x, x], [x, x]]; 6], vec![[[x, x], [x, x]]; 6]]);
        let pt: PreflopTypes = serde_json::from_value(serde_json::json!({"sizes_bb": [3, 6, 12, 25, 50],
            "depths_bb": [25, 60], "jam_ranks": [[0.1, 0.1], [0.9, 0.9]], "seat_share": [1.0], "reraise": true,
            "types": [{"name": "t", "weight": 1.0, "noise": 1.0, "noise_25bb": 1.0, "call_any_25bb": 0.0,
                       "option": 0.0, "unopened": [0.0, 0.0], "facing": facing(-1.0),
                       "facing_reraised": vec![[[-20.0, 0.0], [-20.0, 0.0]]; 6],
                       "jam_any": [0.0, 0.0, 0.2, 0.0, 0.0, 0.3, 0.0, 0.0, 0.4],
                       "jam_share": [0.5, 0.5, 0.0, 0.5, 0.5, 0.0, 0.5, 0.5, 0.0]}]}))
        .unwrap();
        let spot = |raises: usize, bet_bb: f64, chips_bb: f64| Spot {
            option: false, raises, bet_bb, chips_bb, invested: true, vs_bot: false, no_raise: false,
        };
        assert!(pt.reraised(&spot(3, 30.0, 40.0)) && pt.reraised(&spot(4, 60.0, 80.0)));
        assert!(!pt.reraised(&spot(2, 30.0, 40.0)) && !pt.reraised(&spot(3, 20.0, 40.0)) && !pt.reraised(&spot(3, 30.0, 20.0)));
        assert_eq!(pt.group(&spot(3, 30.0, 40.0)), 5);
        assert_eq!(pt.group(&spot(2, 30.0, 40.0)), 4);
        assert_eq!(pt.group(&spot(3, 20.0, 80.0)), 7);
        assert_eq!(pt.group(&spot(3, 30.0, 80.0)), 8);
        // its own table (raise -20: the read never raises; continue 0) and jam_share 0: the jam is J whatever the hand
        let (strong, weak) = (pt.moves(0, &spot(3, 30.0, 40.0), 0.1), pt.moves(0, &spot(3, 30.0, 40.0), 0.9));
        assert!((strong[3] - 0.3).abs() < 1e-12 && (weak[3] - 0.3).abs() < 1e-12, "{strong:?} {weak:?}");
        assert!(strong[2] < 1e-9 && strong[1] > weak[1], "{strong:?} {weak:?}");
        // two raises at the same call read the shared table (thresholds -1)
        let two = pt.read(0, &spot(2, 30.0, 40.0), 0.1);
        let three = pt.read(0, &spot(3, 30.0, 40.0), 0.1);
        assert!(two[2] > 0.5 && three[2] < 1e-9, "{two:?} {three:?}");
    }

    /// A never-seen player's prior is the types' weights; a known one's weighs its history by tau.
    #[test]
    fn a_player_prior_starts_at_the_weights_and_tempers_the_history() {
        let ty = |w: f64| {
            serde_json::json!({"name": "t", "weight": w, "noise": 1.0, "noise_25bb": 1.0, "call_any_25bb": 0.0,
                               "option": 0.0, "unopened": [0.0, 0.0], "facing": [[], []], "jam_any": []})
        };
        let mut pt: PreflopTypes = serde_json::from_value(serde_json::json!({"sizes_bb": [], "depths_bb": [],
            "jam_ranks": [], "seat_share": [0.5, 0.5], "types": [ty(0.2), ty(0.8)]}))
        .unwrap();
        assert_eq!(pt.tau, 1.0, "a file without tau is untempered");
        let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12);
        assert!(close(&pt.player_prior(&[]), &[0.2, 0.8]));
        // the first type gave the history 4 times the second's chance: at face value 0.8 / 0.8 = 1:1, at tau 0.5
        // 0.4 : 0.8
        assert!(close(&pt.player_prior(&[4f64.ln(), 0.0]), &[0.5, 0.5]));
        pt.tau = 0.5;
        assert!(close(&pt.player_prior(&[4f64.ln(), 0.0]), &[1.0 / 3.0, 2.0 / 3.0]));
    }

    #[test]
    fn ndtr_matches_known_values() {
        let cases = [
            (0.0, 0.5),
            (1.0, 0.841_344_746_068_542_9),
            (-1.0, 0.158_655_253_931_457_05),
            (2.0, 0.977_249_868_051_820_8),
            (-3.0, 0.001_349_898_031_630_094_6),
            (-5.0, 2.866_515_718_791_939e-7),
            (-8.0, 6.220_960_574_271_785e-16),
            (3.5, 0.999_767_370_920_964_2),
        ];
        for (x, want) in cases {
            let got = ndtr(x);
            assert!(((got - want) / want).abs() < 1e-13, "ndtr({x}) = {got}, want {want}");
        }
    }
}
