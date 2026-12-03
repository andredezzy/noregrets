//! Range tracking for online subgame resolving.
//!
//! Each seat gets a probability weight over all 1326 hole-card combos,
//! updated by Bayes' rule after every observed action: the weight of a combo
//! is multiplied by the blueprint probability of the observed action at that
//! combo's infoset (with a floor, so no hand is ever ruled out entirely —
//! humans do things the blueprint wouldn't). Board cards zero out conflicting
//! combos. The subgame resolver then samples opponents' hidden cards from
//! these tracked ranges instead of uniformly — Pluribus's key search
//! ingredient.

use crate::abstraction::{AbsAction, Abstraction};
use crate::cards::Card;
use crate::cfr::Blueprint;
use crate::engine::{Hand, MAX_PLAYERS};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

pub const NUM_COMBOS: usize = 1326;

/// Bayes-update floor: minimum per-action probability so observed actions
/// never fully exclude a combo.
const OBS_FLOOR: f64 = 0.02;

#[inline]
pub fn combo_index(a: Card, b: Card) -> usize {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    hi as usize * (hi as usize - 1) / 2 + lo as usize
}

/// All 1326 combos, indexed by `combo_index`.
pub fn all_combos() -> Vec<[Card; 2]> {
    let mut v = Vec::with_capacity(NUM_COMBOS);
    for hi in 1..52u8 {
        for lo in 0..hi {
            v.push([lo, hi]);
        }
    }
    v
}

/// Target likelihood for belief widening (distinct knob from OBS_FLOOR,
/// which floors per-combo action probabilities).
const WIDEN_TARGET: f64 = 0.02;

pub struct RangeTracker {
    n: usize,
    combos: Vec<[Card; 2]>,
    /// weights[seat][combo]; unnormalized.
    weights: Vec<Vec<f64>>,
    /// Belief widening for opponents NOT known to play the blueprint
    /// (live/external play). Off by default: self-play harnesses
    /// (valuenet, distill, eval) face literal blueprint opponents where
    /// hard Bayes is exact.
    widen: bool,
    /// Weights as they stood when the current betting round began (the
    /// snapshot taken at the last `exclude`, i.e. the last street
    /// change): the beliefs a round-rooted subgame starts from, since the
    /// round's own actions are solved inside it.
    round_start: Vec<Vec<f64>>,
}

impl RangeTracker {
    pub fn new(n: usize) -> Self {
        RangeTracker {
            n,
            combos: all_combos(),
            weights: vec![vec![1.0; NUM_COMBOS]; n],
            widen: false,
            round_start: vec![vec![1.0; NUM_COMBOS]; n],
        }
    }

    /// A tracker holding every seat's range as it was at the start of the
    /// current betting round.
    pub fn at_round_start(&self) -> RangeTracker {
        RangeTracker {
            n: self.n,
            combos: self.combos.clone(),
            weights: self.round_start.clone(),
            widen: self.widen,
            round_start: self.round_start.clone(),
        }
    }

    /// Enable belief widening (live play vs unknown opponents).
    pub fn with_widening(mut self) -> Self {
        self.widen = true;
        self
    }

    /// Zero out combos containing any of `cards` (e.g. newly dealt board
    /// cards) for every seat.
    pub fn exclude(&mut self, cards: &[Card]) {
        for (i, combo) in self.combos.iter().enumerate() {
            if combo.iter().any(|c| cards.contains(c)) {
                for w in &mut self.weights {
                    w[i] = 0.0;
                }
            }
        }
        // New board cards mean a new betting round: snapshot the beliefs
        // the round starts from.
        self.round_start = self.weights.clone();
    }

    /// Overwrite every combo weight for a seat (belief injection: rigged
    /// ranges in tests, learned ranges from a belief model).
    pub fn set_all(&mut self, seat: usize, w: f64) {
        self.weights[seat].fill(w);
    }

    /// Overwrite one combo's weight for a seat.
    pub fn set_weight(&mut self, seat: usize, hole: [Card; 2], w: f64) {
        self.weights[seat][combo_index(hole[0], hole[1])] = w;
    }

    /// Raw (unnormalized) weights over all 1326 combos for a seat, indexed
    /// by `combo_index`. Feeds the river range-vector solver.
    pub fn seat_weights(&self, seat: usize) -> &[f64] {
        &self.weights[seat]
    }

    #[allow(dead_code)]
    pub fn weight(&self, seat: usize, hole: [Card; 2]) -> f64 {
        self.weights[seat][combo_index(hole[0], hole[1])]
    }

    /// Normalized probability of `hole` in `seat`'s tracked range.
    #[allow(dead_code)]
    pub fn prob(&self, seat: usize, hole: [Card; 2]) -> f64 {
        let total: f64 = self.weights[seat].iter().sum();
        if total <= 0.0 {
            return 0.0;
        }
        self.weight(seat, hole) / total
    }

    /// Bayes-update `seat`'s range after observing it take `taken` at the
    /// decision point `h` (pre-action state) with history `hist`: for every
    /// combo, multiply by the blueprint's probability of that action.
    pub fn observe(
        &mut self,
        seat: usize,
        taken: AbsAction,
        h: &Hand,
        hist: &[u8],
        bp: &Blueprint,
        abs: &Abstraction,
    ) {
        let acts = abs.abstract_actions(h);
        let Some(idx) = acts.iter().position(|&a| a == taken) else {
            return; // off-menu action (shouldn't happen): no update
        };
        let combos = &self.combos;
        let updates: Vec<f64> = self.weights[seat]
            .par_iter()
            .enumerate()
            .map(|(ci, &w)| {
                if w <= 0.0 {
                    return w;
                }
                let mut rng = SmallRng::seed_from_u64(0xB0B0 ^ ci as u64);
                let bucket = abs.key_bucket(h, combos[ci], &mut rng);
                let p = match bp.get(bucket, hist) {
                    Some(s) if s.len() == acts.len() => (s[idx] as f64).max(OBS_FLOOR),
                    _ => 1.0, // unseen infoset: no information
                };
                w * p
            })
            .collect();
        // Belief widening: when the observed action is UNLIKELY under the
        // blueprint model of this seat (low range-mass retention), the
        // model just proved wrong for this opponent — partially undo the
        // sharpening instead of concentrating on a fiction. Measured live:
        // hard-Bayes beliefs made search lose ~2× faster vs Slumbot than
        // no search at all (see BASELINES.md, 4 Jul).
        if !self.widen {
            self.weights[seat] = updates;
            return;
        }
        let before: f64 = self.weights[seat].iter().sum();
        let after: f64 = updates.iter().sum();
        let like = if before > 0.0 { after / before } else { 1.0 };
        let beta = (WIDEN_TARGET / like.max(1e-9)).min(0.75);
        let old = &self.weights[seat];
        self.weights[seat] = updates
            .iter()
            .zip(old)
            .map(|(&u, &o)| (1.0 - beta) * u + beta * o * like)
            .collect();
    }

    /// Bayes-update `seat`'s range by a per-combo likelihood of its action
    /// (indexed like `all_combos`) from a model other than the blueprint.
    pub fn observe_likelihood(&mut self, seat: usize, likelihood: &[f64]) {
        for (w, &l) in self.weights[seat].iter_mut().zip(likelihood) {
            *w *= l;
        }
    }

    /// Sample hole cards for every non-folded seat from the tracked ranges,
    /// avoiding the board and each other. Folded seats stay `None` (their
    /// dead cards are drawn uniformly by the engine). Falls back to `None`
    /// (uniform) for a seat whose range has no compatible combo left.
    pub fn sample_holes(
        &self,
        h: &Hand,
        rng: &mut SmallRng,
    ) -> [Option<[Card; 2]>; MAX_PLAYERS] {
        let mut out: [Option<[Card; 2]>; MAX_PLAYERS] = [None; MAX_PLAYERS];
        let mut used = [false; 52];
        for &c in h.board() {
            used[c as usize] = true;
        }
        for (seat, slot) in out.iter_mut().enumerate().take(self.n) {
            if h.folded(seat) {
                continue;
            }
            let w = &self.weights[seat];
            let mut total = 0.0;
            for (ci, combo) in self.combos.iter().enumerate() {
                if w[ci] > 0.0 && !used[combo[0] as usize] && !used[combo[1] as usize] {
                    total += w[ci];
                }
            }
            if total <= 0.0 {
                continue; // uniform fallback for this seat
            }
            let mut r = rng.random::<f64>() * total;
            for (ci, combo) in self.combos.iter().enumerate() {
                if w[ci] > 0.0 && !used[combo[0] as usize] && !used[combo[1] as usize] {
                    r -= w[ci];
                    if r <= 0.0 {
                        *slot = Some(*combo);
                        used[combo[0] as usize] = true;
                        used[combo[1] as usize] = true;
                        break;
                    }
                }
            }
        }
        out
    }

    /// Precompute O(1) Walker/Vose alias samplers for all live seats on `root`'s fixed board.
    /// Produces the exact same joint hole-card distribution as [`Self::sample_holes`] (O(1) alias
    /// draws with bitmask rejection for seat-to-seat card collisions, falling back to an exact
    /// linear scan only if 16 consecutive draws collide).
    pub fn prepare_sampler(&self, root: &Hand) -> PreparedRangeSampler {
        let mut board_mask = 0u64;
        for &c in root.board() {
            board_mask |= 1u64 << c;
        }
        let mut seats: [Option<PreparedSeatSampler>; MAX_PLAYERS] = Default::default();
        for seat in 0..self.n.min(MAX_PLAYERS) {
            if root.folded(seat) {
                continue;
            }
            seats[seat] = PreparedSeatSampler::build(&self.combos, &self.weights[seat], board_mask);
        }
        PreparedRangeSampler { n: self.n, seats }
    }
}

/// Precomputed Walker/Vose O(1) alias sampler for one seat's range on a fixed root board.
struct PreparedSeatSampler {
    combos: Vec<[Card; 2]>,
    masks: Vec<u64>,
    weights: Vec<f64>,
    prob: Vec<f64>,
    alias: Vec<u16>,
}

impl PreparedSeatSampler {
    fn build(all_combos: &[[Card; 2]], all_weights: &[f64], board_mask: u64) -> Option<Self> {
        let mut combos = Vec::new();
        let mut masks = Vec::new();
        let mut weights = Vec::new();
        let mut total = 0.0f64;
        for (&combo, &w) in all_combos.iter().zip(all_weights) {
            if w > 0.0 {
                let mask = (1u64 << combo[0]) | (1u64 << combo[1]);
                if (mask & board_mask) == 0 {
                    combos.push(combo);
                    masks.push(mask);
                    weights.push(w);
                    total += w;
                }
            }
        }
        if combos.is_empty() || total <= 0.0 {
            return None;
        }
        let m = combos.len();
        let scale = m as f64 / total;
        let mut scaled: Vec<f64> = weights.iter().map(|&w| w * scale).collect();
        let mut small = Vec::with_capacity(m);
        let mut large = Vec::with_capacity(m);
        for (i, &s) in scaled.iter().enumerate() {
            if s < 1.0 {
                small.push(i);
            } else {
                large.push(i);
            }
        }
        let mut prob = vec![1.0f64; m];
        let mut alias = vec![0u16; m];
        while let (Some(s), Some(l)) = (small.pop(), large.pop()) {
            prob[s] = scaled[s];
            alias[s] = l as u16;
            scaled[l] = (scaled[l] + scaled[s]) - 1.0;
            if scaled[l] < 1.0 {
                small.push(l);
            } else {
                large.push(l);
            }
        }
        for i in large.into_iter().chain(small) {
            prob[i] = 1.0;
            alias[i] = i as u16;
        }
        Some(PreparedSeatSampler { combos, masks, weights, prob, alias })
    }

    #[inline]
    fn sample_avoiding(&self, used_mask: u64, rng: &mut SmallRng) -> Option<([Card; 2], u64)> {
        let m = self.combos.len();
        let mf = m as f64;
        for _ in 0..16 {
            let x = rng.random::<f64>() * mf;
            let idx = (x as usize).min(m - 1);
            let frac = x - idx as f64;
            let pick = if frac < self.prob[idx] { idx } else { self.alias[idx] as usize };
            let mask = self.masks[pick];
            if (mask & used_mask) == 0 {
                return Some((self.combos[pick], mask));
            }
        }
        // Exact fallback when almost all weight is blocked by earlier seats' cards.
        let mut total = 0.0f64;
        for (&mask, &w) in self.masks.iter().zip(&self.weights) {
            if (mask & used_mask) == 0 {
                total += w;
            }
        }
        if total <= 0.0 {
            return None;
        }
        let mut r = rng.random::<f64>() * total;
        for i in 0..m {
            let mask = self.masks[i];
            if (mask & used_mask) == 0 {
                r -= self.weights[i];
                if r <= 0.0 {
                    return Some((self.combos[i], mask));
                }
            }
        }
        // Floating-point tail guard: return the last unblocked combo.
        for i in (0..m).rev() {
            let mask = self.masks[i];
            if (mask & used_mask) == 0 {
                return Some((self.combos[i], mask));
            }
        }
        None
    }
}

/// Precomputed per-resolve sampler for [`RangeTracker::sample_holes`].
pub struct PreparedRangeSampler {
    n: usize,
    seats: [Option<PreparedSeatSampler>; MAX_PLAYERS],
}

impl PreparedRangeSampler {
    #[inline]
    pub fn sample_holes(&self, rng: &mut SmallRng) -> [Option<[Card; 2]>; MAX_PLAYERS] {
        let mut out: [Option<[Card; 2]>; MAX_PLAYERS] = [None; MAX_PLAYERS];
        let mut used_mask = 0u64;
        for seat in 0..self.n.min(MAX_PLAYERS) {
            if let Some(ref sampler) = self.seats[seat] {
                if let Some((combo, mask)) = sampler.sample_avoiding(used_mask, rng) {
                    out[seat] = Some(combo);
                    used_mask |= mask;
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Tests (written first, TDD)
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use crate::abstraction::{preflop_bucket, AbsConfig};
    use crate::cards::{fresh_deck, parse_cards};
    use crate::cfr::make_key;
    use crate::engine::HandConfig;
    use std::collections::{HashMap, HashSet};

    /// Off-model actions must WIDEN the posterior instead of concentrating
    /// it: with a blueprint where only AA raises, observing a raise still
    /// favors AA, but far less than hard Bayes' floor ratio (1/0.02 = 50×),
    /// because a raise from this opponent is evidence the model is wrong.
    #[test]
    fn off_model_actions_widen_instead_of_concentrating() {
        use crate::abstraction::{preflop_bucket, AbsConfig, Abstraction};
        use crate::cfr::Blueprint;
        let abs = Abstraction::new(AbsConfig {
            postflop_buckets: 6,
            equity_rollouts: 30,
            cache_cap: 100_000,
            ..AbsConfig::default()
        });
        let h = crate::engine::Hand::new(&HandConfig::default(), 0, fresh_deck());
        let acts = abs.abstract_actions(&h);
        let aa = preflop_bucket([51, 50]);
        let raise_idx = acts
            .iter()
            .position(|a| matches!(a, crate::abstraction::AbsAction::Bet(_)))
            .unwrap();
        let mut strategies = crate::cfr::StrategyMap::default();
        for bucket in 0..169u16 {
            let mut s = vec![0.0f32; acts.len()];
            if bucket == aa {
                s[raise_idx] = 1.0;
            } else {
                s[1] = 1.0; // check/call
            }
            strategies.insert(&make_key(bucket, &[]), &s);
        }
        let bp = Blueprint {
            strategies,
            iterations: 1,
            num_players: 6,
            abs_cfg: AbsConfig::default(),
            centroids: None,
        };
        let mut t = RangeTracker::new(6).with_widening();
        let seat = 3;
        let taken = acts[raise_idx];
        t.observe(seat, taken, &h, &[], &bp, &abs);
        let aa_w = t.weight(seat, parse_cards("As Ah").map(|c| [c[0], c[1]]).unwrap());
        let junk_w = t.weight(seat, parse_cards("7c 2d").map(|c| [c[0], c[1]]).unwrap());
        let ratio = aa_w / junk_w;
        assert!(ratio > 1.5, "AA must still be favored, got ratio {ratio}");
        assert!(
            ratio < 15.0,
            "off-model raise must widen, not hit the hard-Bayes 50×: {ratio}"
        );
    }

    #[test]
    fn combo_index_is_a_bijection() {
        let combos = all_combos();
        assert_eq!(combos.len(), NUM_COMBOS);
        let mut seen = HashSet::new();
        for (i, c) in combos.iter().enumerate() {
            assert_eq!(combo_index(c[0], c[1]), i);
            assert_eq!(combo_index(c[1], c[0]), i);
            assert!(seen.insert(i));
        }
    }

    #[test]
    fn exclude_zeroes_conflicting_combos() {
        let mut t = RangeTracker::new(2);
        let board = parse_cards("As Kd 2c").unwrap();
        t.exclude(&board);
        let ak = parse_cards("As Qh").unwrap();
        assert_eq!(t.weight(0, [ak[0], ak[1]]), 0.0);
        let ok = parse_cards("Ah Qh").unwrap();
        assert!(t.weight(1, [ok[0], ok[1]]) > 0.0);
    }

    /// After watching a seat take the "raise" action under a blueprint where
    /// only AA raises, the tracked range must concentrate on AA.
    #[test]
    fn observe_concentrates_range_on_raising_hands() {
        let abs = Abstraction::new(AbsConfig::default());
        let h = Hand::new(&HandConfig::default(), 0, fresh_deck());
        let acts = abs.abstract_actions(&h); // UTG: [Fold, CheckCall, bets..., AllIn]
        let n_acts = acts.len();
        let aa = preflop_bucket([51, 50]); // any two aces
        let raise_idx = acts
            .iter()
            .position(|a| matches!(a, AbsAction::Bet(_)))
            .unwrap();

        let mut strategies = crate::cfr::StrategyMap::default();
        for bucket in 0..169u16 {
            let mut s = vec![0.0f32; n_acts];
            if bucket == aa {
                s[raise_idx] = 1.0;
            } else {
                s[0] = 1.0; // everything else folds
            }
            strategies.insert(&make_key(bucket, &[]), &s);
        }
        let bp = Blueprint {
            strategies,
            iterations: 1,
            num_players: 6,
            abs_cfg: AbsConfig::default(),
            centroids: None,
        };

        let mut t = RangeTracker::new(6);
        let raise = acts[raise_idx];
        t.observe(3, raise, &h, &[], &bp, &abs);

        let aa_combo = parse_cards("As Ah").unwrap();
        let junk = parse_cards("7c 2d").unwrap();
        let p_aa = t.prob(3, [aa_combo[0], aa_combo[1]]);
        let p_junk = t.prob(3, [junk[0], junk[1]]);
        // Widening is off by default (self-play trackers face literal
        // blueprint opponents), so hard Bayes concentration holds here.
        assert!(
            p_aa > 40.0 * p_junk,
            "AA must dominate after a raise: p_aa={p_aa:.5} p_junk={p_junk:.5}"
        );
        // Unobserved seat stays uniform.
        assert!((t.prob(4, [aa_combo[0], aa_combo[1]]) - 1.0 / NUM_COMBOS as f64).abs() < 1e-9);
    }

    #[test]
    fn sample_holes_respects_weights_and_conflicts() {
        let mut rng = SmallRng::seed_from_u64(31);
        let h = Hand::new(
            &HandConfig {
                num_players: 3,
                ..HandConfig::default()
            },
            0,
            fresh_deck(),
        );
        let mut t = RangeTracker::new(3);
        // Force seat 0 and seat 1 onto the SAME single combo; only one can get it.
        let combo = parse_cards("As Ah").unwrap();
        let target = combo_index(combo[0], combo[1]);
        for seat in 0..2 {
            for ci in 0..NUM_COMBOS {
                t.weights[seat][ci] = if ci == target { 1.0 } else { 0.0 };
            }
        }
        for _ in 0..20 {
            let holes = t.sample_holes(&h, &mut rng);
            // Exactly one of the two seats gets the combo; the other falls back.
            let got: Vec<bool> = (0..2)
                .map(|s| holes[s].map(|w| combo_index(w[0], w[1])) == Some(target))
                .collect();
            assert_eq!(got.iter().filter(|&&g| g).count(), 1);
            // Seat 2 (uniform) gets some combo not colliding with seat 0/1.
            if let (Some(a), Some(b)) = (holes[0].or(holes[1]), holes[2]) {
                assert!(a[0] != b[0] && a[0] != b[1] && a[1] != b[0] && a[1] != b[1]);
            }
        }
    }

    #[test]
    fn prepared_range_sampler_matches_exact_conditional_distribution() {
        // 3 live seats on a flop, with strongly skewed non-uniform weights and seat-to-seat card overlap
        // (including a concentrated seat that exercises both the alias fast path and collision fallback).
        let board = parse_cards("As Kd 7h").unwrap();
        let mut deck = fresh_deck();
        // Put the 3 flop cards at indices 6, 7, 8 (after 3*2=6 hole cards) and ensure no duplicates.
        let mut used = [false; 52];
        for &b in &board {
            used[b as usize] = true;
        }
        let mut rest = (0..52u8).filter(|&c| !used[c as usize]);
        for i in 0..6 {
            deck[i] = rest.next().unwrap();
        }
        deck[6..9].copy_from_slice(&board);
        for i in 9..52 {
            deck[i] = rest.next().unwrap();
        }
        let mut h = Hand::new(&HandConfig { num_players: 3, ..HandConfig::default() }, 0, deck);
        // Advance to flop.
        h.apply(crate::engine::PlayerAction::CheckCall);
        h.apply(crate::engine::PlayerAction::CheckCall);
        h.apply(crate::engine::PlayerAction::CheckCall);
        assert_eq!(h.board().len(), 3);

        let mut t = RangeTracker::new(3);
        // Seat 0: only 4 combos with weights [1, 3, 6, 10] (sharing Ah and Kh across combos).
        let s0_combos = ["Ah Ac", "Ah Qh", "Kh Kc", "Qc Qd"]
            .map(|s| parse_cards(s).unwrap())
            .map(|v| [v[0], v[1]]);
        let s0_w = [1.0, 3.0, 6.0, 10.0];
        // Seat 1: 3 combos overlapping with seat 0's Ah/Kh/Qc, weights [50, 49, 1].
        let s1_combos = ["Ah Ac", "Kh Kc", "2c 2d"]
            .map(|s| parse_cards(s).unwrap())
            .map(|v| [v[0], v[1]]);
        let s1_w = [50.0, 49.0, 1.0];

        t.weights[0].fill(0.0);
        for (c, w) in s0_combos.iter().zip(s0_w) {
            t.weights[0][combo_index(c[0], c[1])] = w;
        }
        t.weights[1].fill(0.0);
        for (c, w) in s1_combos.iter().zip(s1_w) {
            t.weights[1][combo_index(c[0], c[1])] = w;
        }
        // Seat 2: smooth skewed weights over all combos.
        for ci in 0..NUM_COMBOS {
            t.weights[2][ci] = 1.0 + ((ci * 17) % 13) as f64;
        }

        let prepared = t.prepare_sampler(&h);
        let mut rng_ref = SmallRng::seed_from_u64(101);
        let mut rng_fast = SmallRng::seed_from_u64(202);
        const DRAWS: usize = 400_000;
        let mut ref_joint = [[0u64; 3]; 4];
        let mut fast_joint = [[0u64; 3]; 4];
        let idx0 = |c: [Card; 2]| s0_combos.iter().position(|&x| combo_index(x[0], x[1]) == combo_index(c[0], c[1])).unwrap();
        let idx1 = |c: [Card; 2]| s1_combos.iter().position(|&x| combo_index(x[0], x[1]) == combo_index(c[0], c[1])).unwrap();
        for _ in 0..DRAWS {
            let hr = t.sample_holes(&h, &mut rng_ref);
            ref_joint[idx0(hr[0].unwrap())][idx1(hr[1].unwrap())] += 1;

            let hf = prepared.sample_holes(&mut rng_fast);
            // Verify zero collisions with board or between seats.
            let mut seen = [false; 52];
            for &b in h.board() {
                seen[b as usize] = true;
            }
            for s in 0..3 {
                let c = hf[s].unwrap();
                assert!(!seen[c[0] as usize] && !seen[c[1] as usize]);
                seen[c[0] as usize] = true;
                seen[c[1] as usize] = true;
            }
            fast_joint[idx0(hf[0].unwrap())][idx1(hf[1].unwrap())] += 1;
        }
        for i in 0..4 {
            for j in 0..3 {
                let p_ref = ref_joint[i][j] as f64 / DRAWS as f64;
                let p_fast = fast_joint[i][j] as f64 / DRAWS as f64;
                if p_ref == 0.0 {
                    assert_eq!(fast_joint[i][j], 0, "forbidden colliding pair ({i},{j}) sampled");
                } else {
                    let se = (2.0 * p_ref * (1.0 - p_ref) / DRAWS as f64).sqrt();
                    assert!(
                        (p_ref - p_fast).abs() < 4.5 * se + 1e-4,
                        "joint ({i},{j}): ref={p_ref:.5}, fast={p_fast:.5}, se={se:.5}"
                    );
                }
            }
        }
    }
}
