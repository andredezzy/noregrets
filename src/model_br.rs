//! The exact best response to a Brasa model in a heads-up spot after the flop is dealt.
//!
//! In the search's model mode (`SearchParams::model_p` = 1) the opponents play the Brasa model and only the hero
//! learns: the MCCFR resolve converges toward the hero's best response to the model. It gets there by sampling: every
//! traversal draws the hero's hole from its tracked range, the opponent's from its own and the model's dice, and the
//! hero's strategy is learned per card bucket (12 on the river, by equity against one random hand), so the hero plays
//! its bucket's average hand, not its own, and keeps whatever mass the samples left.
//!
//! Heads-up, that best response can be computed exactly instead. The model's chance of each action is a closed form
//! for every opponent hole ([`crate::brasa::unbet_shares`], [`crate::brasa::facing_shares`]): its noisy read is a
//! normal (or, for its random readers, uniform) draw around a strength it estimates over 16 runouts, and the chances of
//! that estimate's outcomes follow from each hole's exact chance to win or tie a runout (enumerated here over the
//! remaining cards). With the opponent fixed, the hero's value of each action at its own hole is an expectimax over the
//! hand's remaining tree: every opponent hole weighted by its tracked range and the model's chance of each action it
//! takes, every card to come enumerated, the hero's later decisions each its best given what reaches them. No buckets,
//! no samples: the hero plays the action of highest value at its exact hand.
//!
//! The opponent bets the model's own sizes (a third, three fifths and a whole pot, raises to three times the bet), as
//! the simulator's players do; the hero chooses from the search's menu.

use crate::abstraction::{AbsAction, Abstraction};
use crate::brasa::{self, Model, PostflopRead, PAIR_DRAWS, STRENGTH_RUNOUTS};
use crate::cards::Card;
use crate::engine::{Hand, PlayerAction};
use crate::eval::eval_hole_board;
use crate::search::{all_combos, NUM_COMBOS};
use dashmap::DashMap;
use rayon::prelude::*;
use std::sync::{Arc, OnceLock};

/// The hero's best response at a spot: the value of each of its actions, and the action played.
#[derive(Clone, Debug)]
pub struct BestResponse {
    pub acts: Vec<AbsAction>,
    /// The hero's expected result of each action, in chips, from the hand's start (its fold included).
    pub values: Vec<f64>,
    /// The action played: the one of highest value, its share split evenly among actions tied with it.
    pub probs: Vec<f64>,
}

/// Values within this many chips of the best are a tie.
const TIE: f64 = 1e-9;

/// The best response of the player to act at `h` (the flop, the turn or the river, exactly two players in the hand) to
/// an opponent playing model `m`, whose hole is weighted by `range` (indexed like [`all_combos`]). The hero chooses from
/// `abs`'s menu; `bot`, the seat the model plays against, is the hero's. None when the spot does not qualify or no
/// opponent hole is left.
pub fn best_response(h: &Hand, abs: &Abstraction, m: &Model, range: &[f64]) -> Option<BestResponse> {
    if h.is_terminal() || h.live_count() != 2 || h.board().len() < 3 {
        return None;
    }
    let hero = h.to_act();
    let villain = (0..h.num_players()).find(|&p| p != hero && !h.folded(p))?;
    let solver = Solver::new(h, abs, m, villain);
    let combos = &solver.combos;
    let mut reach = vec![0.0; NUM_COMBOS];
    for (ci, c) in combos.iter().enumerate() {
        if !solver.blocked(c, h.board()) {
            reach[ci] = range[ci].max(0.0);
        }
    }
    if reach.iter().sum::<f64>() <= 0.0 {
        return None;
    }
    let acts = abs.abstract_actions(h);
    let values: Vec<f64> = acts
        .par_iter()
        .map(|&a| {
            let mut child = h.clone();
            child.apply(abs.concrete(h, a));
            let u = solver.value(&child, &reach, h.board().len());
            weighted_mean(&u, &reach)
        })
        .collect();
    let best = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let tied: Vec<bool> = values.iter().map(|&v| v >= best - TIE * best.abs().max(1.0)).collect();
    let n = tied.iter().filter(|&&t| t).count() as f64;
    let probs = tied.iter().map(|&t| if t { 1.0 / n } else { 0.0 }).collect();
    Some(BestResponse { acts, values, probs })
}

fn weighted_mean(u: &[f64], w: &[f64]) -> f64 {
    let total: f64 = w.iter().sum();
    u.iter().zip(w).map(|(x, y)| x * y).sum::<f64>() / total
}

/// A set of cards as a bit mask.
fn mask(cards: &[Card]) -> u64 {
    cards.iter().fold(0, |m, &c| m | 1 << c)
}

struct Solver<'a> {
    abs: &'a Abstraction,
    model: &'a Model,
    hero: usize,
    villain: usize,
    hole: [Card; 2],
    combos: Vec<[Card; 2]>,
    /// Each board's strengths and the model's shares at it, by its cards.
    boards: DashMap<u64, Arc<Board>, ahash::RandomState>,
    /// The hero's chance to win and tie against each opponent hole over the runouts of a board, by its cards.
    showdowns: DashMap<u64, Arc<Showdown>, ahash::RandomState>,
}

impl<'a> Solver<'a> {
    fn new(h: &Hand, abs: &'a Abstraction, model: &'a Model, villain: usize) -> Solver<'a> {
        let hero = h.to_act();
        Solver {
            abs,
            model,
            hero,
            villain,
            hole: h.hole(hero),
            combos: all_combos(),
            boards: DashMap::default(),
            showdowns: DashMap::default(),
        }
    }

    /// Whether an opponent hole `c` shares a card with the hero's hole or `board`.
    fn blocked(&self, c: &[Card; 2], board: &[Card]) -> bool {
        let m = mask(board) | mask(&self.hole);
        m & mask(c) != 0
    }

    /// The hero's expected result at `h`, for each opponent hole, under the hero's best play from here: `reach` weighs
    /// each hole by its range and the model's chance of the actions it took; the first `known` board cards are dealt,
    /// the others to come.
    fn value(&self, h: &Hand, reach: &[f64], known: usize) -> Vec<f64> {
        if h.is_terminal() {
            return self.terminal(h, known);
        }
        if h.board().len() > known {
            return self.deal(h, reach, known);
        }
        if h.to_act() == self.hero {
            let acts = self.abs.abstract_actions(h);
            let mut best: Option<(f64, Vec<f64>)> = None;
            for a in acts {
                let mut child = h.clone();
                child.apply(self.abs.concrete(h, a));
                let u = self.value(&child, reach, known);
                let v: f64 = u.iter().zip(reach).map(|(x, w)| x * w).sum();
                if best.as_ref().is_none_or(|(b, _)| v > *b) {
                    best = Some((v, u));
                }
            }
            return best.map(|(_, u)| u).expect("a decision has an action");
        }
        debug_assert_eq!(h.to_act(), self.villain);
        let mut out = vec![0.0; NUM_COMBOS];
        for (action, shares) in self.model_moves(h, known) {
            let child_reach: Vec<f64> = reach.iter().zip(shares.iter()).map(|(r, s)| r * s).collect();
            if child_reach.iter().all(|&r| r <= 0.0) {
                continue;
            }
            let mut child = h.clone();
            child.apply(action);
            let u = self.value(&child, &child_reach, known);
            for ((o, x), s) in out.iter_mut().zip(&u).zip(shares.iter()) {
                *o += s * x;
            }
        }
        out
    }

    /// Every card the next street can bring, alike likely among the cards no one holds that are not on the board.
    fn deal(&self, h: &Hand, reach: &[f64], known: usize) -> Vec<f64> {
        let dealt = mask(&h.board()[..known]) | mask(&self.hole);
        let cards: Vec<Card> = (0..52u8).filter(|&c| dealt & 1 << c == 0).collect();
        // Given the opponent's hole, the card is one of those left beside it: 52 - board - 4.
        let left = (52 - known - 4) as f64;
        let parts: Vec<Vec<f64>> = cards
            .par_iter()
            .map(|&c| {
                let mut child = h.clone();
                child.force_board_card(known, c);
                let child_reach: Vec<f64> = reach
                    .iter()
                    .zip(&self.combos)
                    .map(|(&r, combo)| if combo.contains(&c) { 0.0 } else { r })
                    .collect();
                let mut u = if child_reach.iter().all(|&r| r <= 0.0) {
                    vec![0.0; NUM_COMBOS]
                } else {
                    self.value(&child, &child_reach, known + 1)
                };
                for (x, combo) in u.iter_mut().zip(&self.combos) {
                    if combo.contains(&c) {
                        *x = 0.0;
                    }
                }
                u
            })
            .collect();
        let mut out = vec![0.0; NUM_COMBOS];
        for u in parts {
            for (o, x) in out.iter_mut().zip(u) {
                *o += x / left;
            }
        }
        out
    }

    fn terminal(&self, h: &Hand, known: usize) -> Vec<f64> {
        if h.live_count() == 1 {
            return vec![h.utilities()[self.hero] as f64; NUM_COMBOS];
        }
        let (c0, c1) = (f64::from(h.hand_commit(self.hero)), f64::from(h.hand_commit(self.villain)));
        let matched = c0.min(c1);
        let dead = f64::from(h.pot()) - c0 - c1;
        // WARNING: the rake on a showdown pot comes off the money the winner takes beyond its own, so it reads as less dead money.
        let dead = dead - h.rake_of(2.0 * matched + dead);
        let board = &h.board()[..known];
        let sd = self.showdown(board);
        sd.win
            .iter()
            .zip(&sd.tie)
            .map(|(&w, &t)| w * (matched + dead) + t * dead / 2.0 - (1.0 - w - t) * matched)
            .collect()
    }

    fn showdown(&self, board: &[Card]) -> Arc<Showdown> {
        let key = mask(board);
        if let Some(s) = self.showdowns.get(&key) {
            return s.clone();
        }
        let s = Arc::new(Showdown::new(board, self.hole, &self.combos));
        self.showdowns.insert(key, s.clone());
        s
    }

    fn board(&self, board: &[Card]) -> Arc<Board> {
        let key = mask(board);
        if let Some(b) = self.boards.get(&key) {
            return b.clone();
        }
        let b = self.boards.entry(key).or_insert_with(|| Arc::new(Board::new(board, self.hole))).clone();
        b
    }

    /// The model's moves at `h`, each with its chance for every opponent hole; moves that come to the same action are
    /// one.
    fn model_moves(&self, h: &Hand, known: usize) -> Vec<(PlayerAction, Arc<Vec<f64>>)> {
        let read = brasa::postflop_read(self.model, h, self.hero);
        let board = self.board(&h.board()[..known]);
        let shares = board.shares(&read, self.model.postflop_power, &self.combos);
        let p = h.to_act();
        let raise = |total: u32| match h.raise_bounds() {
            None => PlayerAction::CheckCall,
            Some((lo, hi)) => PlayerAction::RaiseTo(total.min(h.street_commit(p) + h.stack(p)).clamp(lo, hi)),
        };
        let moves: Vec<PlayerAction> = match read {
            PostflopRead::Unbet { bets, .. } => vec![PlayerAction::CheckCall, raise(bets[0]), raise(bets[1]), raise(bets[2])],
            PostflopRead::Facing { raise_to, .. } => vec![PlayerAction::Fold, PlayerAction::CheckCall, raise(raise_to)],
        };
        let mut merged: Vec<(PlayerAction, Vec<f64>)> = Vec::new();
        for (k, &action) in moves.iter().enumerate() {
            let column = shares.iter().map(|s| s[k]);
            match merged.iter_mut().find(|(a, _)| *a == action) {
                Some((_, acc)) => acc.iter_mut().zip(column).for_each(|(a, s)| *a += s),
                None => merged.push((action, column.collect())),
            }
        }
        merged.into_iter().map(|(a, s)| (a, Arc::new(s))).collect()
    }
}

/// The hero's chance to win and to tie against each opponent hole, over the runouts of a board.
struct Showdown {
    win: Vec<f64>,
    tie: Vec<f64>,
}

impl Showdown {
    fn new(board: &[Card], hole: [Card; 2], combos: &[[Card; 2]]) -> Showdown {
        let taken = mask(board) | mask(&hole);
        let runouts = runouts(taken, 5 - board.len());
        let mut win = vec![0.0; NUM_COMBOS];
        let mut tie = vec![0.0; NUM_COMBOS];
        let mut count = vec![0.0; NUM_COMBOS];
        let mut full = [0 as Card; 5];
        full[..board.len()].copy_from_slice(board);
        for run in &runouts {
            full[board.len()..].copy_from_slice(run);
            let ours = eval_hole_board(&hole, &full);
            let dealt = taken | mask(run);
            for (ci, c) in combos.iter().enumerate() {
                if dealt & mask(c) != 0 {
                    continue;
                }
                let theirs = eval_hole_board(c, &full);
                count[ci] += 1.0;
                match ours.cmp(&theirs) {
                    std::cmp::Ordering::Greater => win[ci] += 1.0,
                    std::cmp::Ordering::Equal => tie[ci] += 1.0,
                    std::cmp::Ordering::Less => {}
                }
            }
        }
        for ci in 0..NUM_COMBOS {
            if count[ci] > 0.0 {
                win[ci] /= count[ci];
                tie[ci] /= count[ci];
            }
        }
        Showdown { win, tie }
    }
}

/// Every set of `k` cards (0, 1 or 2) outside `taken`.
fn runouts(taken: u64, k: usize) -> Vec<Vec<Card>> {
    let free: Vec<Card> = (0..52u8).filter(|&c| taken & 1 << c == 0).collect();
    match k {
        0 => vec![vec![]],
        1 => free.iter().map(|&c| vec![c]).collect(),
        2 => free.iter().enumerate().flat_map(|(i, &a)| free[i + 1..].iter().map(move |&b| vec![a, b])).collect(),
        _ => panic!("runouts of {k} cards"),
    }
}

/// A board as the model's players read it: each opponent hole's chance to win and tie a runout against any hand and
/// against the hands that make a pair, and the model's shares at each read met on it.
struct Board {
    cards: Vec<Card>,
    hero: u64,
    strengths: OnceLock<Strengths>,
    shares: DashMap<ReadKey, Arc<Vec<[f64; 4]>>, ahash::RandomState>,
}

/// A read's parameters as bits, the key of its shares on a board (the sizes it bets do not change them).
type ReadKey = [u64; 6];

fn read_key(read: &PostflopRead, power: f64) -> ReadKey {
    match *read {
        PostflopRead::Unbet { rates, noise, .. } => {
            [0, rates[0].to_bits(), rates[1].to_bits(), rates[2].to_bits(), noise.to_bits(), power.to_bits()]
        }
        PostflopRead::Facing { raise, cont, noise, guess, guess_calls, vs_pairs, .. } => [
            1 + 2 * u64::from(guess_calls) + 4 * u64::from(vs_pairs),
            raise.to_bits(),
            cont.to_bits(),
            noise.to_bits(),
            guess.to_bits(),
            power.to_bits(),
        ],
    }
}

struct Strengths {
    /// Per opponent hole: (win, tie) of one runout against any hand.
    any: Vec<(f64, f64)>,
    /// The same against a hand that makes a pair on the board.
    pairs: Vec<(f64, f64)>,
    /// The chance [`brasa::postflop_rank_vs_pairs`] finds no hand making a pair in one of its runouts and reads the
    /// hand against any hand instead.
    fallback: Vec<f64>,
}

impl Board {
    fn new(cards: &[Card], hole: [Card; 2]) -> Board {
        Board { cards: cards.to_vec(), hero: mask(&hole), strengths: OnceLock::new(), shares: DashMap::default() }
    }

    /// The model's shares at `read` for every opponent hole: [check, small, medium, large] unbet, [fold, call, raise,
    /// 0] facing a bet. Holes the hero's cards or the board block get zeros.
    fn shares(&self, read: &PostflopRead, power: f64, combos: &[[Card; 2]]) -> Arc<Vec<[f64; 4]>> {
        let key = read_key(read, power);
        if let Some(s) = self.shares.get(&key) {
            return s.clone();
        }
        let st = self.strengths.get_or_init(|| Strengths::new(&self.cards, combos));
        let taken = mask(&self.cards) | self.hero;
        let shares: Vec<[f64; 4]> = combos
            .iter()
            .enumerate()
            .map(|(ci, c)| {
                if taken & mask(c) != 0 {
                    return [0.0; 4];
                }
                match *read {
                    PostflopRead::Unbet { rates, noise, .. } => {
                        let (w, t) = st.any[ci];
                        brasa::unbet_shares(rates, noise, power, &brasa::rank_outcomes(w, t))
                    }
                    PostflopRead::Facing { raise, cont, noise, guess, guess_calls, vs_pairs, .. } => {
                        let outcomes = if vs_pairs {
                            let (w, t) = st.pairs[ci];
                            let (aw, at) = st.any[ci];
                            let fb = st.fallback[ci];
                            let (p, a) = (brasa::rank_outcomes(w, t), brasa::rank_outcomes(aw, at));
                            std::array::from_fn(|j| (1.0 - fb) * p[j] + fb * a[j])
                        } else {
                            let (w, t) = st.any[ci];
                            brasa::rank_outcomes(w, t)
                        };
                        let [f, c, r] = brasa::facing_shares(raise, cont, noise, guess, guess_calls, power, &outcomes);
                        [f, c, r, 0.0]
                    }
                }
            })
            .collect();
        let shares = Arc::new(shares);
        self.shares.insert(key, shares.clone());
        shares
    }
}

impl Strengths {
    /// Each hole's chance to win and tie one runout of [`brasa::postflop_rank`] (an opponent hole drawn from the cards
    /// no one else holds, then the rest of the board) and of [`brasa::postflop_rank_vs_pairs`] (an opponent hole that
    /// makes a pair on `board`), by enumerating every runout and sweeping the holes in hand order on each.
    fn new(board: &[Card], combos: &[[Card; 2]]) -> Strengths {
        let on_board = mask(board);
        let pair: Vec<f64> = combos
            .iter()
            .map(|c| f64::from(u8::from(on_board & mask(c) == 0 && brasa::makes_a_pair(*c, board))))
            .collect();
        let any: Vec<f64> = combos.iter().map(|c| f64::from(u8::from(on_board & mask(c) == 0))).collect();
        // WARNING: sequential on purpose: it runs inside a OnceLock's initializer, and a rayon join there could steal a
        // task of the same search that waits on that same lock.
        let mut tally = Tally::new();
        for run in runouts(on_board, 5 - board.len()) {
            {
                let t = &mut tally;
                let mut full = [0 as Card; 5];
                full[..board.len()].copy_from_slice(board);
                full[board.len()..].copy_from_slice(&run);
                let dealt = on_board | mask(&run);
                let mut sorted: Vec<(u32, usize)> = combos
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| dealt & mask(&c[..]) == 0)
                    .map(|(ci, c)| (eval_hole_board(c, &full), ci))
                    .collect();
                sorted.sort_unstable();
                t.sweep(&sorted, combos, &any, 0);
                t.sweep(&sorted, combos, &pair, 1);
            }
        }
        let per = |k: usize| -> Vec<(f64, f64)> {
            (0..NUM_COMBOS)
                .map(|ci| {
                    let n = tally.n[k][ci];
                    if n > 0.0 {
                        (tally.w[k][ci] / n, tally.t[k][ci] / n)
                    } else {
                        (0.0, 0.0)
                    }
                })
                .collect()
        };
        // The pair-makers beside a hole, out of the ordered draws of two live cards a runout tries PAIR_DRAWS times.
        let live = (52 - board.len() - 2) as f64;
        let (total, card) = card_mass(combos, &pair);
        let fallback = combos
            .iter()
            .enumerate()
            .map(|(ci, c)| {
                let beside = total - card[c[0] as usize] - card[c[1] as usize] + pair[ci];
                let found = 2.0 * beside / (live * live);
                let miss = (1.0 - found).powi(PAIR_DRAWS as i32);
                1.0 - (1.0 - miss).powi(STRENGTH_RUNOUTS as i32)
            })
            .collect();
        Strengths { any: per(0), pairs: per(1), fallback }
    }
}

fn card_mass(combos: &[[Card; 2]], w: &[f64]) -> (f64, [f64; 52]) {
    let mut total = 0.0;
    let mut card = [0.0; 52];
    for (c, &x) in combos.iter().zip(w) {
        total += x;
        card[c[0] as usize] += x;
        card[c[1] as usize] += x;
    }
    (total, card)
}

/// Runouts won, tied and counted per hole, against any hand (0) and against pair-makers (1).
struct Tally {
    w: [Vec<f64>; 2],
    t: [Vec<f64>; 2],
    n: [Vec<f64>; 2],
}

impl Tally {
    fn new() -> Tally {
        let z = || [vec![0.0; NUM_COMBOS], vec![0.0; NUM_COMBOS]];
        Tally { w: z(), t: z(), n: z() }
    }

    /// One runout's holes in hand order (`sorted`, (rank, hole) ascending): each hole's opponents weaker, tied and in
    /// all among those `weight` marks, none sharing a card with it.
    fn sweep(&mut self, sorted: &[(u32, usize)], combos: &[[Card; 2]], weight: &[f64], k: usize) {
        let mut total = 0.0;
        let mut card = [0.0f64; 52];
        for &(_, ci) in sorted {
            let w = weight[ci];
            total += w;
            card[combos[ci][0] as usize] += w;
            card[combos[ci][1] as usize] += w;
        }
        let mut below = 0.0;
        let mut below_card = [0.0f64; 52];
        let mut i = 0;
        while i < sorted.len() {
            let rank = sorted[i].0;
            let mut j = i;
            let mut group = 0.0;
            let mut group_card = [0.0f64; 52];
            while j < sorted.len() && sorted[j].0 == rank {
                let ci = sorted[j].1;
                let w = weight[ci];
                group += w;
                group_card[combos[ci][0] as usize] += w;
                group_card[combos[ci][1] as usize] += w;
                j += 1;
            }
            for &(_, ci) in &sorted[i..j] {
                let [a, b] = combos[ci];
                let (a, b) = (a as usize, b as usize);
                let w = weight[ci];
                self.w[k][ci] += below - below_card[a] - below_card[b];
                self.t[k][ci] += group - group_card[a] - group_card[b] + w;
                self.n[k][ci] += total - card[a] - card[b] + w;
            }
            below += group;
            for c in 0..52 {
                below_card[c] += group_card[c];
            }
            i = j;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::combo_index;
    use crate::abstraction::{AbsConfig, MenuShape};
    use crate::cards::parse_cards;
    use crate::engine::HandConfig;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    fn abs() -> Abstraction {
        Abstraction::new(AbsConfig {
            postflop_buckets: 6,
            equity_rollouts: 50,
            cache_cap: 100_000,
            menu: MenuShape::PluribusOverbet,
            ..AbsConfig::default()
        })
    }

    /// A three-handed hand where seat 0 folds preflop and the blinds see `board` (dealt in order), seat `1`
    /// holding `hero`, seat 2 `villain`.
    fn heads_up(hero: &str, villain: &str, board: &str) -> Hand {
        let hero = parse_cards(hero).unwrap();
        let villain = parse_cards(villain).unwrap();
        let board = parse_cards(board).unwrap();
        let mut front: Vec<Card> = vec![];
        let mut used = [false; 52];
        let seat0: Vec<Card> = (0..52u8).filter(|c| !hero.contains(c) && !villain.contains(c) && !board.contains(c)).take(2).collect();
        for c in seat0.iter().chain(&hero).chain(&villain).chain(&board) {
            front.push(*c);
            used[*c as usize] = true;
        }
        let mut deck = [0u8; 52];
        deck[..front.len()].copy_from_slice(&front);
        let rest: Vec<Card> = (0..52u8).filter(|&c| !used[c as usize]).collect();
        deck[front.len()..].copy_from_slice(&rest);
        let cfg = HandConfig { num_players: 3, ..HandConfig::default() };
        let mut h = Hand::new(&cfg, 0, deck);
        h.apply(PlayerAction::Fold); // button
        h.apply(PlayerAction::CheckCall); // small blind completes
        h.apply(PlayerAction::CheckCall); // big blind checks
        h
    }

    #[test]
    fn the_strengths_count_every_runout_against_every_opponent_hole() {
        // On the river, against any hand: the nut hole wins every runout it can meet.
        let board = parse_cards("As Ks Qs Js 2d").unwrap();
        let combos = all_combos();
        let st = Strengths::new(&board, &combos);
        let royal = combo_index(parse_cards("Ts").unwrap()[0], parse_cards("3c").unwrap()[0]);
        assert!((st.any[royal].0 - 1.0).abs() < 1e-12, "{:?}", st.any[royal]);
        // A hole's win, tie and lose chances sum to one wherever it can be held.
        for (ci, c) in combos.iter().enumerate() {
            if mask(&board) & mask(c) == 0 {
                let (w, t) = st.any[ci];
                assert!((0.0..=1.0).contains(&(w + t)), "{w} {t}");
            }
        }
    }

    #[test]
    fn the_exact_strengths_match_the_models_own_estimate_on_average() {
        // postflop_rank's mean over its runouts is 1 - (win + tie / 2): the exact chances must give that mean.
        let mut rng = SmallRng::seed_from_u64(3);
        for (hole, board) in [("Ah Kd", "Kc 7h 2s 9d"), ("8c 7c", "9c 6d 2c Ah"), ("Qh Qd", "Jc Tc 2d 3s 9h")] {
            let hole = parse_cards(hole).unwrap();
            let board = parse_cards(board).unwrap();
            let st = Strengths::new(&board, &all_combos());
            let ci = combo_index(hole[0], hole[1]);
            let (w, t) = st.any[ci];
            let n = 20_000;
            let mean: f64 = (0..n).map(|_| brasa::postflop_rank([hole[0], hole[1]], &board, &mut rng)).sum::<f64>() / n as f64;
            let exact = 1.0 - (w + t / 2.0);
            assert!((mean - exact).abs() < 0.004, "{hole:?} {board:?}: sampled {mean}, exact {exact}");
            let (pw, pt) = st.pairs[ci];
            let mean: f64 =
                (0..n).map(|_| brasa::postflop_rank_vs_pairs([hole[0], hole[1]], &board, &mut rng)).sum::<f64>() / n as f64;
            let exact = 1.0 - (pw + pt / 2.0);
            assert!((mean - exact).abs() < 0.004, "{hole:?} {board:?} vs pairs: sampled {mean}, exact {exact}");
        }
    }

    #[test]
    fn calling_a_shove_is_worth_its_showdown_against_the_range() {
        // The hero faces the opponent's shove on the river: calling ends the hand, so its value is the showdown against
        // the range, computed here by hand.
        let mut h = heads_up("Ah Kd", "7c 7d", "Kc 7h 2s 9d 3c");
        // Flop, turn checked through; river: small blind (hero, seat 1) checks, big blind shoves.
        for _ in 0..4 {
            h.apply(PlayerAction::CheckCall);
        }
        h.apply(PlayerAction::CheckCall);
        h.apply(PlayerAction::RaiseTo(u32::MAX));
        assert_eq!(h.to_act(), 1);
        let range = vec![1.0; NUM_COMBOS];
        let br = best_response(&h, &abs(), brasa::model(), &range).expect("a river spot");
        let call = br.acts.iter().position(|&a| a == AbsAction::CheckCall).unwrap();
        let hole = h.hole(1);
        let board: Vec<Card> = h.board().to_vec();
        let ours = eval_hole_board(&hole, &board);
        let (mut total, mut sum) = (0.0, 0.0);
        let (c0, c1) = (f64::from(h.hand_commit(1)), f64::from(h.hand_commit(2)));
        // Calling puts the hero in for the villain's whole stack.
        let matched = c1.min(c0 + f64::from(h.to_call()).min(f64::from(h.stack(1))));
        let dead = f64::from(h.pot()) - c0 - c1;
        for c in all_combos() {
            if mask(&c) & (mask(&board) | mask(&hole)) != 0 {
                continue;
            }
            let theirs = eval_hole_board(&c, &board);
            total += 1.0;
            sum += match ours.cmp(&theirs) {
                std::cmp::Ordering::Greater => matched + dead,
                std::cmp::Ordering::Equal => dead / 2.0,
                std::cmp::Ordering::Less => -matched,
            };
        }
        let expected = sum / total;
        assert!((br.values[call] - expected).abs() < 1e-6, "call {} vs {expected}", br.values[call]);
        let fold = br.acts.iter().position(|&a| a == AbsAction::Fold).unwrap();
        assert!((br.values[fold] - (-c0)).abs() < 1e-9);
    }

    #[test]
    fn a_shove_is_worth_what_the_models_players_fold_and_call_with() {
        // The hero shoves the river first; the model's players fold or call (none can raise an all in). Its value,
        // sampled from brasa::intent_by against holes drawn from the range, matches the exact one.
        let mut h = heads_up("Ah Kd", "7c 7d", "Kc 7h 2s 9d 3c");
        for _ in 0..4 {
            h.apply(PlayerAction::CheckCall);
        }
        assert_eq!(h.to_act(), 1);
        let range = vec![1.0; NUM_COMBOS];
        let abs = abs();
        let br = best_response(&h, &abs, brasa::model(), &range).expect("a river spot");
        let shove = br.acts.iter().position(|&a| a == AbsAction::AllIn).unwrap();
        let mut shoved = h.clone();
        shoved.apply(abs.concrete(&h, AbsAction::AllIn));
        let hole = h.hole(1);
        let board: Vec<Card> = h.board().to_vec();
        let holes: Vec<[Card; 2]> =
            all_combos().into_iter().filter(|c| mask(c) & (mask(&board) | mask(&hole)) == 0).collect();
        let mut rng = SmallRng::seed_from_u64(11);
        let n = 400_000;
        let (mut sum, mut squares) = (0.0, 0.0);
        for i in 0..n {
            let c = holes[i % holes.len()];
            let used = mask(&board) | mask(&hole) | mask(&c);
            let spare: Vec<Card> = (0..52u8).filter(|&x| used & 1 << x == 0).take(2).collect();
            let mut g = shoved.clone();
            g.resample_hidden_with(&[Some([spare[0], spare[1]]), Some(hole), Some(c), None, None, None], &mut rng);
            let a = match brasa::intent_by(brasa::model(), &g, 1, &mut rng) {
                brasa::Intent::Fold => PlayerAction::Fold,
                brasa::Intent::CheckCall => PlayerAction::CheckCall,
                brasa::Intent::RaiseTo(_) => PlayerAction::CheckCall,
            };
            g.apply(a);
            assert!(g.is_terminal());
            let u = g.utilities()[1] as f64;
            sum += u;
            squares += u * u;
        }
        let sampled = sum / n as f64;
        let se = ((squares / n as f64 - sampled * sampled) / n as f64).sqrt();
        assert!((sampled - br.values[shove]).abs() < 4.0 * se, "sampled {sampled} ±{se}, exact {}", br.values[shove]);
    }

    /// The model's exact shares at `h` (the opponent, seat 2, to act against seat 1) against the frequencies of
    /// `brasa::intent_by`'s draws there.
    fn shares_match_draws(h: &Hand) {
        let m = brasa::model();
        let read = brasa::postflop_read(m, h, 1);
        let board = Board::new(h.board(), h.hole(1));
        let combos = all_combos();
        let hole = h.hole(2);
        let exact = board.shares(&read, m.postflop_power, &combos)[combo_index(hole[0], hole[1])];
        let mut rng = SmallRng::seed_from_u64(5);
        let n = 200_000;
        let mut counts = [0.0f64; 4];
        for _ in 0..n {
            let k = match (brasa::intent_by(m, h, 1, &mut rng), read) {
                (brasa::Intent::CheckCall, PostflopRead::Unbet { .. }) => 0,
                (brasa::Intent::RaiseTo(to), PostflopRead::Unbet { bets, .. }) => 1 + bets.iter().position(|&b| b == to).unwrap(),
                (brasa::Intent::Fold, _) => 0,
                (brasa::Intent::CheckCall, _) => 1,
                (brasa::Intent::RaiseTo(_), _) => 2,
            };
            counts[k] += 1.0;
        }
        for k in 0..4 {
            let f = counts[k] / n as f64;
            let se = (exact[k] * (1.0 - exact[k]) / n as f64).sqrt().max(1e-4);
            assert!((f - exact[k]).abs() < 5.0 * se, "{:?} on {:?}: drawn {:?}, exact {exact:?}", hole, h.board(), counts.map(|c| c / n as f64));
        }
    }

    #[test]
    fn the_exact_shares_are_the_models_own_draws() {
        for (villain, board) in [("7c 7d", "Kc 7h 2s 9d 3c"), ("Qc Jc", "Kc 7h 2s 9d 3c"), ("6h 5h", "Kc 7h 2s 9d"), ("As 3s", "Kc 7h 2s")] {
            let streets = parse_cards(board).unwrap().len() - 2;
            // Unbet: the hero checks to the opponent.
            let mut h = heads_up("Ah Kd", villain, "Kc 7h 2s 9d 3c");
            for _ in 1..streets {
                h.apply(PlayerAction::CheckCall);
                h.apply(PlayerAction::CheckCall);
            }
            let mut unbet = h.clone();
            unbet.apply(PlayerAction::CheckCall);
            shares_match_draws(&unbet);
            // Facing the hero's bets of half a pot, a pot and a half and five pots (read against pair-makers).
            for pots in [0.5, 1.5, 5.0] {
                let mut facing = h.clone();
                let to = (f64::from(h.pot()) * pots) as u32;
                facing.apply(PlayerAction::RaiseTo(to));
                shares_match_draws(&facing);
            }
        }
    }

    #[test]
    fn calling_a_flop_shove_is_worth_its_showdown_over_every_turn_and_river() {
        // The hero faces the opponent's shove on the flop: calling deals the turn and the river, so its value is the
        // showdown against the range over every two cards to come, computed here by hand.
        let mut h = heads_up("Ah Kd", "7c 7d", "Kc 7h 2s 9d 3c");
        h.apply(PlayerAction::CheckCall);
        h.apply(PlayerAction::RaiseTo(u32::MAX));
        assert_eq!((h.to_act(), h.board().len()), (1, 3));
        let range = vec![1.0; NUM_COMBOS];
        let br = best_response(&h, &abs(), brasa::model(), &range).expect("a flop spot");
        let call = br.acts.iter().position(|&a| a == AbsAction::CheckCall).unwrap();
        let hole = h.hole(1);
        let flop: Vec<Card> = h.board().to_vec();
        let (c0, c1) = (f64::from(h.hand_commit(1)), f64::from(h.hand_commit(2)));
        let matched = c1.min(c0 + f64::from(h.to_call()).min(f64::from(h.stack(1))));
        let dead = f64::from(h.pot()) - c0 - c1;
        let (mut total, mut sum) = (0.0, 0.0);
        for c in all_combos() {
            if mask(&c) & (mask(&flop) | mask(&hole)) != 0 {
                continue;
            }
            for run in runouts(mask(&flop) | mask(&hole) | mask(&c), 2) {
                let board = [flop[0], flop[1], flop[2], run[0], run[1]];
                total += 1.0;
                sum += match eval_hole_board(&hole, &board).cmp(&eval_hole_board(&c, &board)) {
                    std::cmp::Ordering::Greater => matched + dead,
                    std::cmp::Ordering::Equal => dead / 2.0,
                    std::cmp::Ordering::Less => -matched,
                };
            }
        }
        let expected = sum / total;
        assert!((br.values[call] - expected).abs() < 1e-6, "call {} vs {expected}", br.values[call]);
    }

    #[test]
    fn the_turn_is_solved_through_every_river_card() {
        let mut h = heads_up("Ah Kd", "7c 7d", "Kc 7h 2s 9d 3c");
        h.apply(PlayerAction::CheckCall);
        h.apply(PlayerAction::CheckCall);
        // Turn: hero (seat 1) to act.
        assert_eq!(h.board().len(), 4);
        let range = vec![1.0; NUM_COMBOS];
        let br = best_response(&h, &abs(), brasa::model(), &range).expect("a turn spot");
        let total: f64 = br.probs.iter().sum();
        assert!((total - 1.0).abs() < 1e-12);
        assert!(br.values.iter().all(|v| v.is_finite()));
    }
}
