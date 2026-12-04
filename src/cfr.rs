//! External-sampling Monte Carlo CFR with linear weighting (Linear CFR)
//! and Pluribus-style negative-regret pruning.
//!
//! Training always uses button = 0; play mode rotates seats so the button is
//! seat 0 before building infoset keys, which keeps the infoset space aligned.
//!
//! Infoset key layout: [bucket_lo, bucket_hi, history tokens...].
//! History tokens come from AbsAction::token(), with TOKEN_STREET_SEP between
//! streets. Node action order == Abstraction::abstract_actions() order.

use crate::abstraction::{AbsAction, AbsConfig, Abstraction, Centroids, TOKEN_LEAF, TOKEN_STREET_SEP};
use crate::cards::fresh_deck;
use crate::engine::{Hand, HandConfig, PlayerAction, Street, MAX_PLAYERS};
use crate::record::{Arena, Record};
use dashmap::DashMap;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use hashbrown::HashTable;
use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

pub type InfoKey = Box<[u8]>;

/// An infoset's regrets and strategy sums as a checkpoint stores them.
#[derive(Clone, Serialize, Deserialize)]
pub struct Node {
    pub regret: Vec<f64>,
    pub strat: Vec<f64>,
}

/// Regrets and strategy sums by infoset, each node one [`Record`] with its key. A regret keeps
/// f32: in all but 0.002% of the 1.87B-iteration 6-max tree's 205M nodes, a next update of one big
/// blind stands over 1,000 times above f32's resolution of the regret it lands on. A strategy sum
/// keeps f64: in the most visited nodes, which hold 70% of preflop's and 35% of postflop's visits,
/// an update is 1 to 100 times f32's resolution of the sum, and later ones would round away. As a
/// boxed key beside two `Vec<f64>` that tree took ~150 B a node, past what a 48 GB machine holds
/// beside the live server.
pub struct Nodes {
    shards: Box<[RwLock<Shard>]>,
    hasher: ahash::RandomState,
}

/// A shard's table and the arena its records live in.
struct Shard {
    table: HashTable<NodeRecord>,
    arena: Arena,
}

/// `Nodes` has 2^SHARD_BITS shards.
const SHARD_BITS: u32 = 10;

fn is_postflop(key: &[u8]) -> bool {
    key.len() > 2 && key[2..].contains(&TOKEN_STREET_SEP)
}

/// A trainer node's values: its regrets as f32, then its strategy sums as f64.
type NodeRecord = Record<12>;

impl NodeRecord {
    fn node(arena: &mut Arena, key: &[u8], regret: &[f64], strat: &[f64]) -> NodeRecord {
        let mut r = Record::new_in(arena, key, regret.len());
        let values: Vec<f64> = regret.iter().chain(strat).copied().collect();
        r.write(&values);
        r
    }

    /// The regrets then the strategy sums into `out` (twice the action count long).
    fn read(&self, out: &mut [f64]) {
        let n = self.actions();
        let (regret, strat) = self.values().split_at(4 * n);
        let (regret_out, strat_out) = out.split_at_mut(n);
        for (o, c) in regret_out.iter_mut().zip(regret.as_chunks::<4>().0) {
            *o = f32::from_ne_bytes(*c) as f64;
        }
        for (o, c) in strat_out.iter_mut().zip(strat.as_chunks::<8>().0) {
            *o = f64::from_ne_bytes(*c);
        }
    }

    fn write(&mut self, values: &[f64]) {
        let n = self.actions();
        let (regret, strat) = values.split_at(n);
        let (regret_out, strat_out) = self.values_mut().split_at_mut(4 * n);
        for (c, &x) in regret_out.as_chunks_mut::<4>().0.iter_mut().zip(regret) {
            *c = (x as f32).to_ne_bytes();
        }
        for (c, &x) in strat_out.as_chunks_mut::<8>().0.iter_mut().zip(strat) {
            *c = x.to_ne_bytes();
        }
    }
}

impl Nodes {
    fn new() -> Self {
        Nodes {
            shards: (0..1usize << SHARD_BITS)
                .map(|_| RwLock::new(Shard { table: HashTable::new(), arena: Arena::new() }))
                .collect(),
            hasher: ahash::RandomState::new(),
        }
    }

    fn hash(&self, key: &[u8]) -> u64 {
        self.hasher.hash_one(key)
    }

    /// The shard below the hash's top 7 bits, which the table keeps for its control bytes.
    fn shard(&self, hash: u64) -> &RwLock<Shard> {
        &self.shards[((hash << 7) >> (64 - SHARD_BITS)) as usize]
    }

    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| s.read().unwrap().table.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Room for `n` nodes without a rehash (a checkpoint about to load).
    fn reserve(&self, n: usize) {
        let per_shard = n >> SHARD_BITS;
        for shard in self.shards.iter() {
            let mut s = shard.write().unwrap();
            s.table.reserve(per_shard + per_shard / 32 + 64, |r| self.hash(r.key()));
        }
    }

    /// `key`'s regrets into `out` (as long as its action count), the node created at zero on its
    /// first visit.
    fn regrets(&self, key: &[u8], out: &mut [f64]) {
        let n = out.len();
        let hash = self.hash(key);
        let shard = self.shard(hash);
        let mut values = [0.0f64; 2 * MAX_ACTS];
        if let Some(r) = shard.read().unwrap().table.find(hash, |r| r.key() == key) {
            if r.actions() == n {
                r.read(&mut values[..2 * n]);
                out.copy_from_slice(&values[..n]);
                return;
            }
        }
        let mut s = shard.write().unwrap();
        let Shard { table, arena } = &mut *s;
        let zero = [0.0f64; MAX_ACTS];
        match table.find_mut(hash, |r| r.key() == key) {
            Some(r) if r.actions() == n => {
                r.read(&mut values[..2 * n]);
                out.copy_from_slice(&values[..n]);
            }
            // WARNING: a node of another action count comes from a checkpoint whose engine offered other actions at
            // this spot (a rules fix, a new menu). Its values split at its own count would hand this spot another
            // spot's regrets and strategy sums, silently: it starts over at zero.
            Some(r) => {
                *r = NodeRecord::node(arena, key, &zero[..n], &zero[..n]);
                out.fill(0.0);
            }
            None => {
                let fresh = NodeRecord::node(arena, key, &zero[..n], &zero[..n]);
                table.insert_unique(hash, fresh, |r| self.hash(r.key()));
                out.fill(0.0);
            }
        }
    }

    /// Runs `f` on `key`'s regrets and strategy sums, when the node exists.
    fn update(&self, key: &[u8], f: impl FnOnce(&mut [f64], &mut [f64])) {
        let hash = self.hash(key);
        let mut s = self.shard(hash).write().unwrap();
        if let Some(r) = s.table.find_mut(hash, |r| r.key() == key) {
            let n = r.actions();
            let mut values = [0.0f64; 2 * MAX_ACTS];
            r.read(&mut values[..2 * n]);
            let (regret, strat) = values[..2 * n].split_at_mut(n);
            f(regret, strat);
            r.write(&values[..2 * n]);
        }
    }

    fn insert(&self, key: &[u8], regret: &[f64], strat: &[f64]) {
        let hash = self.hash(key);
        let mut s = self.shard(hash).write().unwrap();
        let Shard { table, arena } = &mut *s;
        let fresh = NodeRecord::node(arena, key, regret, strat);
        match table.find_mut(hash, |r| r.key() == key) {
            Some(r) => *r = fresh,
            None => {
                table.insert_unique(hash, fresh, |r| self.hash(r.key()));
            }
        }
    }

    /// `key`'s strategy sums, if visited.
    fn strat(&self, key: &[u8]) -> Option<Vec<f64>> {
        let hash = self.hash(key);
        let s = self.shard(hash).read().unwrap();
        let r = s.table.find(hash, |r| r.key() == key)?;
        let mut values = vec![0.0; 2 * r.actions()];
        r.read(&mut values);
        Some(values.split_off(r.actions()))
    }

    /// A visited node's regrets.
    fn regret_sums(&self, key: &[u8]) -> Option<Vec<f64>> {
        let hash = self.hash(key);
        let s = self.shard(hash).read().unwrap();
        let r = s.table.find(hash, |r| r.key() == key)?;
        let mut values = vec![0.0; 2 * r.actions()];
        r.read(&mut values);
        values.truncate(r.actions());
        Some(values)
    }

    /// Every node's key, regrets and strategy sums, until `f` fails.
    fn try_for_each<E>(&self, mut f: impl FnMut(&[u8], &[f64], &[f64]) -> Result<(), E>) -> Result<(), E> {
        let mut values = [0.0f64; 2 * MAX_ACTS];
        for shard in self.shards.iter() {
            for r in shard.read().unwrap().table.iter() {
                let n = r.actions();
                r.read(&mut values[..2 * n]);
                let (regret, strat) = values[..2 * n].split_at(n);
                f(r.key(), regret, strat)?;
            }
        }
        Ok(())
    }

    pub fn for_each(&self, mut f: impl FnMut(&[u8], &[f64], &[f64])) {
        let _ = self.try_for_each(|key, regret, strat| {
            f(key, regret, strat);
            Ok::<(), std::convert::Infallible>(())
        });
    }

    /// Every node's regrets and strategy sums, for `f` to change.
    fn for_each_mut(&self, f: impl FnMut(&mut [f64], &mut [f64])) {
        self.for_each_mut_where(|_| true, f);
    }

    /// Every node whose key passes `keep`, its regrets and strategy sums for `f` to change.
    fn for_each_mut_where(&self, keep: impl Fn(&[u8]) -> bool, mut f: impl FnMut(&mut [f64], &mut [f64])) {
        let mut values = [0.0f64; 2 * MAX_ACTS];
        for shard in self.shards.iter() {
            for r in shard.write().unwrap().table.iter_mut() {
                if !keep(r.key()) {
                    continue;
                }
                let n = r.actions();
                r.read(&mut values[..2 * n]);
                let (regret, strat) = values[..2 * n].split_at_mut(n);
                f(regret, strat);
                r.write(&values[..2 * n]);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub hand: HandConfig,
    /// Regret below which an action may be skipped (chips, linearly weighted).
    pub prune_threshold: f64,
    /// Probability a prunable action is actually skipped.
    pub prune_prob: f64,
    /// Iterations before pruning activates.
    pub prune_after: u64,
    /// Traversal RNG seed — distinct seeds give independent self-play runs
    /// (equilibrium-selection studies).
    pub seed: u64,
    /// Pluribus's pruning rules (Science 2019 supplement, Algorithm 1):
    /// whether to prune is decided once per traversal (95% of traversals
    /// prune, 5% explore everything) rather than per action, and pruning
    /// never applies on the final betting round or to actions that lead
    /// directly to a terminal node — the river gains nothing from the
    /// abstraction-refining side effect of pruning, and terminal payoffs
    /// are cheap to examine. Default on: measured to halve the BR
    /// exploitability bound at equal iterations (BASELINES.md, Aug 2026).
    /// `false` restores per-action pruning everywhere.
    pub pluribus_prune: bool,
    /// Pluribus's postflop blueprint: no running average strategy after
    /// the first betting round. Instead `snapshot_strategy` periodically
    /// adds the current regret-matching strategy of every postflop infoset
    /// into `strat`, and the blueprint is the mean of those snapshots. The
    /// average has no convergence guarantee in 6-player poker anyway, and
    /// the current strategy has already zeroed actions the average still
    /// carries residual mass on.
    pub snapshot_avg: bool,
    /// Multiway-focused sampling: at a non-traverser's preflop node the
    /// action is drawn from (1-f)*sigma + f*(sigma renormalised over
    /// non-fold actions) and every update is importance-weighted by
    /// sigma/q, so multiway lines are reached more often while the
    /// fixed point is unchanged. 0 = plain external sampling.
    pub multiway_focus: f64,
    /// Linear CFR weight cap: the iteration weight is min(t, cap).
    /// Pluribus applied linear weighting only for the first 400 minutes;
    /// with an uncapped weight regrets grow ~t^2 over a long run and the
    /// fixed pruning threshold turns over-aggressive. u64::MAX = uncapped.
    pub linear_cap: u64,
    /// The house's cut of every contested pot, in basis points (0 = rake free).
    pub rake_bp: u32,
    /// Deal the traverser `hand.stack` and every other seat a Brasa player's stack
    /// ([`crate::brasa::stack_at`]) instead of `hand.stack` to everyone: the stacks the bot meets.
    pub brasa_stacks: bool,
    /// `prune_threshold` is in chips per unit of the iteration's weight: an action is skipped once its regret is below
    /// `prune_threshold` times the weight, and regrets are floored at twice that. Off, both are absolute, and with each
    /// iteration weighing its index a regret of -3e8 is a single visit's loss of 0.15 chips at 2B iterations: the one
    /// visit a rare infoset gets locks it on that sample's best action, and the traverser's own actions with any
    /// negative regret are skipped in 95% of traversals, starving every line below them (BASELINES.md, 50 card
    /// buckets at 1B; the squeezes r3 jammed with junk sat at 1 to 100 visits).
    pub prune_per_weight: bool,
    /// The iteration counted as the first: each iteration weighs `t - weight_from` (capped at `linear_cap`), and
    /// pruning starts `prune_after` iterations past it. A run resumed under a new objective with `weight_from` at the
    /// checkpoint's count restarts linear CFR there, the checkpoint's regrets and sums a prior: weighed by its absolute
    /// index, the new run's first iteration counts as much as its last.
    pub weight_from: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            hand: HandConfig::default(),
            prune_threshold: -3.0e8,
            prune_prob: 0.95,
            prune_after: 200_000,
            seed: 0,
            pluribus_prune: true,
            snapshot_avg: false,
            multiway_focus: 0.0,
            linear_cap: u64::MAX,
            rake_bp: 0,
            brasa_stacks: false,
            prune_per_weight: false,
            weight_from: 0,
        }
    }
}

/// Depth-limited search: streets beyond `limit` are not solved; instead each
/// player picks one of four continuation strategies (blueprint as-is, or
/// fold-/call-/raise-biased) and the leaf is valued by a blueprint rollout.
/// This is Pluribus's guard against the blueprint's leaf values being
/// exploitable by a single fixed continuation.
pub struct LeafCfg {
    pub blueprint: Arc<Blueprint>,
    /// The blueprint's own abstraction (rollouts look infosets up in it;
    /// the solver's abstraction may be finer).
    pub abs: Arc<Abstraction>,
    pub limit: Street,
    /// The subgame's root and its history's length (`resolve_subgame` sets
    /// them): a solver whose menu differs from the blueprint's replays its
    /// line from there to look the blueprint up (`Trainer::blueprint_hist`).
    pub root: Option<(Hand, usize)>,
    /// Past the limit every player follows the blueprint as it is, with no continuation strategy to choose (against
    /// the model, the opponents play it): the rest of the hand frozen, for training the nodes above it alone.
    pub frozen: bool,
}

const LEAF_BIASES: usize = 4; // 0 = blueprint, 1 = fold-, 2 = call-, 3 = raise-biased
const BIAS_MULT: f64 = 5.0;

/// Re-randomizes hidden cards at a subgame root before each traversal.
pub type RootSampler<'a> = dyn Fn(&mut Hand, &mut SmallRng) + Sync + 'a;

/// The wall time the subgame searches of one process share, and the slots they run in. With no limit,
/// over every interval in which `n` searches run each accrues `1/n` of it: a search's share is the time it
/// would have had the machine to itself. With `k` slots, at most `k` run at once and the others wait for one
/// in the order they asked; a running search accrues the wall time itself, or `k/n` of it while `n > k` run
/// (a search that waited as long as its budget allows runs beside the `k`). Either way its budget buys the
/// same traversals however many searches the server holds.
pub struct ShareClock(std::sync::Mutex<ShareState>, std::sync::Condvar);

/// The process's subgame searches, on one clock.
pub static SEARCHES: ShareClock = ShareClock::new();

/// The least a search runs once it has its slot, however long it waited: a wait shortens a search, never
/// refuses it.
const MIN_RUN: Duration = Duration::from_secs(1);

/// A [`ShareClock`]'s searches: those running, those waiting for a slot, and the share each running one has
/// accrued since it began.
#[derive(Debug, Default)]
struct ShareState {
    running: u32,
    /// The searches that may run at once; none is no limit.
    slots: Option<std::num::NonZeroU32>,
    /// The tickets of the searches waiting for a slot, the first to ask first.
    waiting: std::collections::VecDeque<u64>,
    next_ticket: u64,
    /// The sum, over the clock's life, of each interval at the pace of the searches running in it.
    accrued: Duration,
    /// When `accrued` was last brought up to date; none before the first search.
    since: Option<Instant>,
}

impl ShareState {
    fn pace(&self) -> Pace {
        Pace { running: self.running, per: self.slots.map_or(1, std::num::NonZeroU32::get) }
    }

    /// `accrued` as of `now`, with the searches running unchanged since `since`.
    fn at(&self, now: Instant) -> Duration {
        match self.since {
            Some(since) if self.running > 0 => self.accrued + self.pace().share_of(now.saturating_duration_since(since)),
            _ => self.accrued,
        }
    }

    /// Brings `accrued` up to `now` and counts `delta` searches more (or fewer) from then on.
    fn count(&mut self, now: Instant, delta: i32) {
        self.accrued = self.at(now);
        self.since = Some(self.since.map_or(now, |since| since.max(now)));
        self.running = self.running.saturating_add_signed(delta);
    }

    fn free_slot_for(&self, ticket: u64) -> bool {
        self.waiting.front() == Some(&ticket) && self.slots.is_none_or(|k| self.running < k.get())
    }
}

/// How fast a running search's share accrues: of `running` searches, `per` at the wall's own pace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pace {
    pub running: u32,
    pub per: u32,
}

impl Pace {
    /// The share a running search accrues over `wall`.
    pub fn share_of(&self, wall: Duration) -> Duration {
        if self.running > self.per { wall * self.per / self.running } else { wall }
    }

    /// The wall time a running search takes to accrue `share`.
    pub fn wall_for(&self, share: Duration) -> Duration {
        if self.running > self.per {
            share.checked_mul(self.running).map_or(Duration::MAX, |d| d / self.per)
        } else {
            share
        }
    }
}

impl ShareClock {
    pub const fn new() -> Self {
        ShareClock(
            std::sync::Mutex::new(ShareState {
                running: 0,
                slots: None,
                waiting: std::collections::VecDeque::new(),
                next_ticket: 0,
                accrued: Duration::ZERO,
                since: None,
            }),
            std::sync::Condvar::new(),
        )
    }

    fn state(&self) -> std::sync::MutexGuard<'_, ShareState> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The tickets handed out so far: one per search that has asked for a slot.
    #[cfg(test)]
    fn tickets(&self) -> u64 {
        self.state().next_ticket
    }

    /// Lets at most `slots` searches run at once from now on; none lifts the limit.
    pub fn limit(&self, slots: Option<std::num::NonZeroU32>) {
        let mut state = self.state();
        state.count(Instant::now(), 0);
        state.slots = slots;
        self.1.notify_all();
    }

    /// Counts a search until the returned guard drops, from the moment it has a slot: when one is free and
    /// every search that asked before it has one, or, once its wait reaches `budget.latest_start()`, at once
    /// beside the searches running, so it still runs.
    pub fn enter(&self, budget: &Budget) -> SharedSearch<'_> {
        // WARNING: the wait blocks the calling thread: a search entered from a worker of the pool its traversals and the others' run on can be taken up by a worker of a running search's batch, which then cannot end before the wait's latest start.
        let mut state = self.state();
        let arrived = Instant::now();
        let latest = arrived + budget.latest_start();
        let ticket = state.next_ticket;
        state.next_ticket += 1;
        state.waiting.push_back(ticket);
        let mut now = arrived;
        while !state.free_slot_for(ticket) && now < latest {
            state = self.1.wait_timeout(state, latest - now).unwrap_or_else(std::sync::PoisonError::into_inner).0;
            now = Instant::now();
        }
        state.waiting.retain(|&t| t != ticket);
        state.count(now, 1);
        self.1.notify_all();
        SharedSearch { clock: self, arrived, start: now, mark: state.accrued }
    }
}

impl Default for ShareClock {
    fn default() -> Self {
        Self::new()
    }
}

/// One search counted on a [`ShareClock`], from [`ShareClock::enter`] until it drops.
pub struct SharedSearch<'c> {
    clock: &'c ShareClock,
    /// When it asked for a slot.
    arrived: Instant,
    /// When it had one.
    start: Instant,
    /// The clock's accrued share when the search began.
    mark: Duration,
}

impl SharedSearch<'_> {
    /// What the search has spent and the pace its share accrues at now, read at one instant.
    pub fn elapsed(&self) -> (Spent, Pace) {
        let state = self.clock.state();
        let now = Instant::now();
        let spent = Spent {
            wall: now.saturating_duration_since(self.arrived),
            waited: self.waited(),
            share: state.at(now).saturating_sub(self.mark),
        };
        (spent, state.pace())
    }

    /// How long it waited for a slot.
    pub fn waited(&self) -> Duration {
        self.start.saturating_duration_since(self.arrived)
    }
}

impl Drop for SharedSearch<'_> {
    fn drop(&mut self) {
        let mut state = self.clock.state();
        state.count(Instant::now(), -1);
        self.clock.1.notify_all();
    }
}

/// The traversals of a subgame search's batch: one iteration of its discounted CFR.
const SUBGAME_BATCH: u64 = 1024;

/// Discounted CFR (Brown & Sandholm 2019): after its `t`-th iteration a solve multiplies its positive regrets by
/// t^alpha / (t^alpha + 1), its negative ones by t^beta / (t^beta + 1) and its strategy sums by (t / (t + 1))^gamma, each
/// iteration's own updates unweighted. Old negative regrets fade fast, so an action that turns good recovers, while the
/// average forgets the first iterations, which carry what the solve has since unlearned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dcfr {
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
}

impl Dcfr {
    /// The parameters the paper recommends.
    pub const PAPER: Dcfr = Dcfr { alpha: 1.5, beta: 0.5, gamma: 2.0 };

    /// The factors after iteration `t` (from 1): of positive regrets, of negative regrets, of strategy sums.
    pub fn factors(&self, t: u64) -> (f64, f64, f64) {
        let t = t as f64;
        let (a, b) = (t.powf(self.alpha), t.powf(self.beta));
        (a / (a + 1.0), b / (b + 1.0), (t / (t + 1.0)).powf(self.gamma))
    }
}

/// What a search has spent: its wall time since it asked for a slot, the part of it spent waiting for one,
/// and its share of the rest (never more than the rest).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spent {
    pub wall: Duration,
    pub waited: Duration,
    pub share: Duration,
}

/// What a subgame search may spend. It stops at its share, at its wall cap once it has run `min_run`, or at
/// its traversals, whichever comes first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// Its share of the wall time on the [`ShareClock`]: alone, the wall time itself.
    pub share: Duration,
    /// The wall time it never passes, counted from when it asks for a slot, unless a wait left it less than
    /// `min_run`.
    pub wall: Duration,
    /// The least it runs once it has a slot.
    pub min_run: Duration,
    /// The most traversals.
    pub iters: u64,
}

impl Budget {
    /// A share of `share_ms` within `wall_ms` of wall time. With no `wall_ms` the wall is capped at `share_ms`:
    /// a share never outruns the wall time it accrues in, so every search then stops at `share_ms` of wall
    /// time, alone or beside others, as before the share clock.
    pub fn new(share_ms: u64, wall_ms: Option<u64>, iters: u64) -> Self {
        let wall = Duration::from_millis(wall_ms.unwrap_or(share_ms));
        Budget { share: Duration::from_millis(share_ms), wall, min_run: MIN_RUN.min(wall), iters }
    }

    /// The longest a search waits for a slot: past it, it runs beside the searches running, `min_run` before its
    /// cap.
    pub fn latest_start(&self) -> Duration {
        self.wall.saturating_sub(self.min_run)
    }

    pub fn spent(&self, spent: Spent) -> bool {
        spent.share >= self.share || (spent.wall >= self.wall && spent.wall.saturating_sub(spent.waited) >= self.min_run)
    }

    /// The wall time, since the search asked for a slot, at which a search that has spent `spent` reaches its
    /// share at `pace`, or its cap first. A traversal reads its clock against this, with no lock; a search that
    /// starts or ends beside it moves it only at the next batch. With no wait and no cap of its own it is the
    /// share itself: a share never outruns the wall time it accrues in.
    pub fn stop_after(&self, spent: Spent, pace: Pace) -> Duration {
        let cap = self.wall.max(spent.waited.saturating_add(self.min_run));
        cap.min(spent.wall.saturating_add(pace.wall_for(self.share.saturating_sub(spent.share))))
    }
}

/// Round-start rooting for online search (Pluribus): the subgame is rooted
/// at the start of the current betting round and the actions actually
/// taken since form the "spine". The hero's spine actions are held fixed
/// (already taken); every other player's strategy in the round is
/// re-solved, so their ranges at the hero's current decision are the
/// resolved reach-weighted ones rather than blueprint Bayes. Along the
/// spine the tree uses the real concrete actions (an off-tree bet is
/// solved at its actual size, replacing the nearest abstract size at
/// that node).
pub struct Spine {
    pub hero: usize,
    /// `hist` length at the round's start.
    pub base_len: usize,
    /// (seat, real action) for each step taken in the round so far.
    pub steps: Vec<(usize, PlayerAction)>,
    /// The abstract token recorded for each step (shadow mapping).
    pub tokens: Vec<u8>,
}

/// Mixture weight for spine-targeted sampling: at a non-traverser spine
/// node the actor's action is drawn from eps*spine + (1-eps)*sigma, with
/// the sample importance-weighted by sigma/q so regrets stay unbiased,
/// concentrating traversals on the line actually being played.
const SPINE_EPS: f64 = 0.5;

impl Spine {
    /// If the node (`hist` after `h`'s history, menu `acts`) lies on the
    /// spine: (index of the spine action in `acts`, its real concrete
    /// action, whether the actor is the hero).
    fn step_at(&self, hist: &[u8], h: &Hand, acts: &[AbsAction]) -> Option<(usize, PlayerAction, bool)> {
        let k = hist.len().checked_sub(self.base_len)?;
        if k >= self.steps.len() || hist[self.base_len..] != self.tokens[..k] {
            return None;
        }
        let (seat, act) = self.steps[k];
        if h.to_act() != seat {
            return None;
        }
        let si = acts.iter().position(|a| a.token() == self.tokens[k])?;
        Some((si, act, seat == self.hero))
    }
}

/// Restricted Nash response training (Johanson et al. 2008): with
/// probability `p`, decided once per traversal, every opponent plays the
/// fixed `model` for the whole hand (and contributes nothing to the average
/// strategy); otherwise the traversal is ordinary self-play. The learned
/// strategy maximally exploits the model subject to staying an equilibrium
/// against rational play with weight (1 − p) — an exploitation dial with a
/// bounded-exploitability knob.
#[derive(Debug, Clone, Copy)]
pub struct RnrCfg {
    pub model: crate::table::Baseline,
    pub p: f64,
}

pub struct Trainer {
    pub abs: Arc<Abstraction>,
    pub cfg: TrainConfig,
    nodes: Nodes,
    iters_done: AtomicU64,
    leaf: Option<LeafCfg>,
    /// CFR+ mode (regrets floored at 0). Used for online subgame solves;
    /// blueprint training keeps Pluribus's negative-regret scheme, which the
    /// pruning depends on.
    plus: bool,
    /// The history length of the one infoset whose regrets keep their negatives though `plus` floors the others:
    /// a resolve's root (`bot::Regrets::NegativeAtRoot`).
    keep_negative_at: Option<usize>,
    /// Discounted CFR in a subgame search, one iteration a batch of traversals (`run_subgame`).
    dcfr: Option<Dcfr>,
    /// Model opponents as lambda-rational (logit QRE) instead of
    /// regret-matching at their nodes. Subgame-only exploitation knob.
    qre_lambda: Option<f64>,
    /// Restricted Nash response mixture: blueprint training, and resolves in
    /// the search's model mode (`SearchParams::model_p`).
    rnr: Option<RnrCfg>,
    /// Round-start rooting for subgame solves.
    spine: Option<Spine>,
    /// RNR opponent model as a fixed blueprint (e.g. a cloned static
    /// opponent). When set, model-opponent traversals sample from this
    /// strategy instead of `rnr.model`'s baseline. Must share this trainer's
    /// abstraction so its (bucket, history) keys line up.
    rnr_opp: Option<Arc<Blueprint>>,
    /// VR-MCCFR (Schmid et al. 2019): control-variate baselines at sampled
    /// opponent nodes. The sampled child's value is replaced by
    /// sum_a sigma(a) b(a) + (v_sampled - b(a_sampled)); unbiased for any
    /// b, and the variance of the traverser's regret updates shrinks as b
    /// learns the expected value. Baselines are keyed by the opponent's
    /// infoset plus the traverser's seat and card bucket (the traverser's
    /// hand drives most of the value's variance), learned as an
    /// exponential average with alpha = 0.5. Not checkpointed: a resumed
    /// run relearns them from zero, which costs variance, not bias.
    vr: bool,
    baselines: DashMap<InfoKey, Vec<f32>, ahash::RandomState>,
    /// Each preflop infoset's visits (traverser, opponent) when counted ([`Trainer::with_preflop_visits`]).
    preflop_visits: Option<DashMap<Vec<u8>, [u64; 2], ahash::RandomState>>,
    /// The leaf rollouts' blueprint reads, and those that found no strategy for the spot and played uniformly.
    leaf_reads: [AtomicU64; 2],
}

const BASELINE_ALPHA: f32 = 0.5;

/// Baseline key: opponent infoset key, then the traverser's seat and bucket.
fn baseline_key(key: &[u8], traverser: usize, bucket: u16) -> InfoKey {
    let mut k = Vec::with_capacity(key.len() + 3);
    k.extend_from_slice(key);
    k.push(traverser as u8);
    k.extend_from_slice(&bucket.to_le_bytes());
    k.into_boxed_slice()
}

/// Approximate logit quantal-response distribution over a node's actions:
/// softmax of cumulative regrets normalized to [-1, 1]. lambda = 0 is
/// uniform random; lambda -> infinity approaches the argmax (fully
/// rational). Used to model boundedly rational opponents in search.
pub(crate) fn qre_distribution(regrets: &[f64], lambda: f64, out: &mut Vec<f64>) {
    out.clear();
    let scale = regrets.iter().fold(0.0f64, |m, &r| m.max(r.abs()));
    if scale <= 0.0 || lambda <= 0.0 {
        out.extend(std::iter::repeat_n(
            1.0 / regrets.len() as f64,
            regrets.len(),
        ));
        return;
    }
    let logits: Vec<f64> = regrets.iter().map(|&r| lambda * r / scale).collect();
    let mx = logits.iter().cloned().fold(f64::MIN, f64::max);
    out.extend(logits.iter().map(|&l| (l - mx).exp()));
    let total: f64 = out.iter().sum();
    out.iter_mut().for_each(|p| *p /= total);
}

/// sigma = positive-regret matching; uniform when no positive regret.
pub fn regret_matching(regrets: &[f64], out: &mut Vec<f64>) {
    out.clear();
    out.resize(regrets.len(), 0.0);
    regret_matching_into(regrets, out);
}

/// Regret matching into a caller-provided slice (no allocation).
fn regret_matching_into(regrets: &[f64], out: &mut [f64]) {
    let total: f64 = regrets.iter().map(|&r| r.max(0.0)).sum();
    if total > 0.0 {
        for (o, &r) in out.iter_mut().zip(regrets) {
            *o = r.max(0.0) / total;
        }
    } else {
        out.fill(1.0 / regrets.len() as f64);
    }
}

/// Upper bound on the action menu size, for stack buffers in the
/// traversal (fold, check/call, up to 8 bet sizes, all-in).
const MAX_ACTS: usize = 16;
/// Stack buffer for an infoset key; histories longer than this fall back
/// to a heap key.
const KEY_BUF: usize = 96;

pub fn make_key(bucket: u16, hist: &[u8]) -> InfoKey {
    let mut k = Vec::with_capacity(2 + hist.len());
    k.push(bucket as u8);
    k.push((bucket >> 8) as u8);
    k.extend_from_slice(hist);
    k.into_boxed_slice()
}

impl Trainer {
    pub fn new(abs: Arc<Abstraction>, cfg: TrainConfig) -> Self {
        Trainer {
            abs,
            cfg,
            nodes: Nodes::new(),
            iters_done: AtomicU64::new(0),
            leaf: None,
            plus: false,
            keep_negative_at: None,
            dcfr: None,
            qre_lambda: None,
            rnr: None,
            spine: None,
            rnr_opp: None,
            vr: false,
            baselines: DashMap::with_hasher(ahash::RandomState::new()),
            preflop_visits: None,
            leaf_reads: [AtomicU64::new(0), AtomicU64::new(0)],
        }
    }

    pub fn with_qre(mut self, lambda: Option<f64>) -> Self {
        self.qre_lambda = lambda;
        self
    }

    pub fn with_rnr(mut self, rnr: Option<RnrCfg>) -> Self {
        self.rnr = rnr;
        self
    }

    /// Exploit a fixed opponent given as a blueprint (e.g. a cloned static
    /// bot). The opponent must have been built with this trainer's
    /// abstraction so bucket/history keys align.
    pub fn with_vr(mut self, vr: bool) -> Self {
        self.vr = vr;
        self
    }

    pub fn with_rnr_opponent(mut self, opp: Option<Arc<Blueprint>>) -> Self {
        self.rnr_opp = opp;
        self
    }

    pub fn with_leaf(mut self, leaf: Option<LeafCfg>) -> Self {
        self.leaf = leaf;
        self
    }

    pub fn with_spine(mut self, spine: Option<Spine>) -> Self {
        self.spine = spine;
        self
    }

    /// Concrete action for child `i` of `h`: the real action on the spine
    /// step, the abstract mapping elsewhere.
    fn child_action(&self, h: &Hand, a: AbsAction, i: usize, step: Option<(usize, PlayerAction, bool)>) -> PlayerAction {
        match step {
            Some((si, real, _)) if si == i => real,
            _ => self.abs.concrete(h, a),
        }
    }

    pub fn with_plus(mut self, plus: bool) -> Self {
        self.plus = plus;
        self
    }

    /// The root's regrets keep their negatives at `depth` (the root's history length), as with `plus` off.
    pub fn with_negative_root(mut self, depth: Option<usize>) -> Self {
        self.keep_negative_at = depth;
        self
    }

    pub fn with_dcfr(mut self, dcfr: Option<Dcfr>) -> Self {
        self.dcfr = dcfr;
        self
    }

    /// The regret below which an action may be skipped, in an iteration of weight `weight`.
    fn prune_threshold_at(&self, weight: f64) -> f64 {
        if self.cfg.prune_per_weight {
            self.cfg.prune_threshold * weight
        } else {
            self.cfg.prune_threshold
        }
    }

    /// The floor of the regrets of an infoset whose history is `depth` long, in an iteration of weight `weight`.
    fn regret_floor(&self, depth: usize, weight: f64) -> f64 {
        if self.plus && self.keep_negative_at != Some(depth) {
            0.0
        } else {
            2.0 * self.prune_threshold_at(weight)
        }
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn iterations(&self) -> u64 {
        self.iters_done.load(Ordering::Relaxed)
    }

    /// Run `iterations` external-sampling traversals in parallel.
    /// `progress` is called periodically with total completed iterations.
    pub fn run(&self, iterations: u64, progress: &(dyn Fn(u64) + Sync)) {
        let start = self.iters_done.load(Ordering::Relaxed);
        let n = self.cfg.hand.num_players;
        // Traversals are batched per rayon task: hundreds of millions of
        // one-traversal tasks pay measurable scheduler overhead. Each
        // traversal keeps its own t-derived rng, so results are identical
        // to unbatched scheduling.
        const BATCH: u64 = 256;
        let chunks = iterations.div_ceil(BATCH);
        (0..chunks).into_par_iter().for_each(|c| {
            let lo = c * BATCH;
            let hi = ((c + 1) * BATCH).min(iterations);
            for i in lo..hi {
                let t = start + i + 1;
                let mut rng =
                    SmallRng::seed_from_u64(t.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ self.cfg.seed);
                let traverser = (t % n as u64) as usize;
                let mut deck = fresh_deck();
                deck.shuffle(&mut rng);
                let mut hand = if self.cfg.brasa_stacks {
                    let hc = &self.cfg.hand;
                    let stacks: Vec<u32> = (0..n)
                        .map(|p| if p == traverser { hc.stack } else { crate::brasa::stack_at(rng.random(), hc.bb) })
                        .collect();
                    let cfg = HandConfig { stack: stacks.iter().copied().max().unwrap_or(hc.stack), ..hc.clone() };
                    Hand::new_with_stacks(&cfg, 0, deck, &stacks)
                } else {
                    Hand::new(&self.cfg.hand, 0, deck)
                };
                if hand.is_terminal() {
                    continue; // degenerate deal (e.g. blinds all-in, tiny stacks)
                }
                hand.set_rake(self.cfg.rake_bp);
                let since = t.saturating_sub(self.cfg.weight_from);
                let weight = since.min(self.cfg.linear_cap) as f64;
                // Pluribus mode decides pruning once per traversal; the
                // per-action mode keeps prune_ok on and rolls per action.
                let prune_ok = since > self.cfg.prune_after
                    && (!self.cfg.pluribus_prune || rng.random::<f64>() < self.cfg.prune_prob);
                let model_opp = self
                    .rnr
                    .as_ref()
                    .is_some_and(|r| rng.random::<f64>() < r.p);
                let mut hist = Vec::with_capacity(32);
                self.traverse(&hand, &mut hist, traverser, weight, 1.0, prune_ok, model_opp, &mut rng);
                let done = self.iters_done.fetch_add(1, Ordering::Relaxed) + 1;
                if done.is_multiple_of(4096) {
                    progress(done - start);
                }
            }
        });
        // Make the final count exact even for the skipped terminal deals.
        self.iters_done.store(start + iterations, Ordering::Relaxed);
        progress(iterations);
    }

    /// Train a subgame rooted at `root` until `budget` is spent, counted on
    /// `clock` from start to end beside the other searches it runs with, once
    /// it has one of the clock's slots; returns how long it waited for one.
    /// Hidden cards are resampled every traversal — uniformly by default, or
    /// by `sampler` (range-weighted sampling from a RangeTracker) — so the
    /// solver learns strategies for every bucket; callers query the bucket
    /// they actually hold afterwards.
    pub fn run_subgame(
        &self,
        root: &Hand,
        root_hist: &[u8],
        budget: Budget,
        clock: &ShareClock,
        sampler: Option<&RootSampler<'_>>,
    ) -> Duration {
        self.run_subgame_with(root, root_hist, budget, clock, sampler, None)
    }

    /// [`Self::run_subgame`], the hidden cards of a traversal against the RNR model dealt by `model_sampler` when
    /// given (rooted training deals the model's opponents from the model's own range: `patch::Holes::Model`), every
    /// other traversal's by `sampler`.
    pub fn run_subgame_with(
        &self,
        root: &Hand,
        root_hist: &[u8],
        budget: Budget,
        clock: &ShareClock,
        sampler: Option<&RootSampler<'_>>,
        model_sampler: Option<&RootSampler<'_>>,
    ) -> Duration {
        let search = clock.enter(&budget);
        let n = root.num_players();
        let hero = self.spine.as_ref().map_or(root.to_act(), |s| s.hero);
        while self.iterations() < budget.iters {
            let (spent, pace) = search.elapsed();
            if budget.spent(spent) {
                break;
            }
            let stop = search.arrived + budget.stop_after(spent, pace);
            let t0 = self.iters_done.load(Ordering::Relaxed);
            let batch = SUBGAME_BATCH.min(budget.iters - t0);
            let ran = AtomicU64::new(0);
            (0..batch).into_par_iter().for_each(|j| {
                // WARNING: the clock was read only between batches, and one batch of a four-way flop, reading cold pages of
                // the mapped blueprint, ran a 5 s search to 7.25 s, past the bot's deadline (account1, 2026-11-27 16:12Z).
                // Each traversal reads it now, so a search ends within one traversal of its wall cap.
                if Instant::now() >= stop {
                    return;
                }
                ran.fetch_add(1, Ordering::Relaxed);
                let t = t0 + j + 1;
                // the training seed (0 for the search) sets apart independent runs of one subgame
                let mut rng =
                    SmallRng::seed_from_u64(t.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xACE ^ self.cfg.seed);
                // RNR subgame: against the model only the hero learns, so the hero traverses.
                let model_opp = self.rnr.as_ref().is_some_and(|r| rng.random::<f64>() < r.p);
                let traverser = if model_opp { hero } else { (t % n as u64) as usize };
                if root.folded(traverser) {
                    return;
                }
                let mut h = root.clone();
                match model_sampler.filter(|_| model_opp).or(sampler) {
                    Some(f) => f(&mut h, &mut rng),
                    None => h.resample_hidden(None, &mut rng),
                }
                let mut hist = root_hist.to_vec();
                let weight = if self.dcfr.is_some() { 1.0 } else { t as f64 };
                self.traverse(&h, &mut hist, traverser, weight, 1.0, false, model_opp, &mut rng);
            });
            self.iters_done.fetch_add(ran.into_inner(), Ordering::Relaxed);
            if let Some(d) = self.dcfr {
                self.discount(d.factors(self.iterations().div_ceil(SUBGAME_BATCH)));
            }
        }
        search.waited()
    }

    /// One external-sampling traversal. Returns utility (chips) for `traverser`.
    /// `model_opp`: this traversal's opponents play the fixed RNR model.
    #[allow(clippy::too_many_arguments)]
    /// `own_reach`: the traverser's own probability of the path so far, which weighs its average
    /// strategy in an RNR traversal against the model.
    #[allow(clippy::too_many_arguments)]
    fn traverse(
        &self,
        h: &Hand,
        hist: &mut Vec<u8>,
        traverser: usize,
        weight: f64,
        own_reach: f64,
        prune_ok: bool,
        model_opp: bool,
        rng: &mut SmallRng,
    ) -> f64 {
        if h.is_terminal() {
            return h.utilities()[traverser] as f64;
        }
        if let Some(lc) = &self.leaf {
            if h.street() > lc.limit {
                return self.leaf_value(h, hist, traverser, weight, lc, model_opp, rng);
            }
        }
        let p = h.to_act();
        let acts = self.abs.abstract_actions(h);
        let n = acts.len();
        debug_assert!(n <= MAX_ACTS);
        let bucket = self.abs.key_bucket(h, h.hole(p), rng);
        // Key built on the stack; the map is queried by slice and a heap
        // key is allocated only on the infoset's first visit.
        let mut kbuf = [0u8; KEY_BUF];
        let heap_key;
        let key: &[u8] = if hist.len() + 2 <= KEY_BUF {
            kbuf[0] = bucket as u8;
            kbuf[1] = (bucket >> 8) as u8;
            kbuf[2..2 + hist.len()].copy_from_slice(hist);
            &kbuf[..2 + hist.len()]
        } else {
            heap_key = make_key(bucket, hist);
            &heap_key
        };

        if let Some(visits) = &self.preflop_visits {
            if h.street() == Street::Preflop {
                let i = usize::from(p != traverser);
                match visits.get_mut(key) {
                    Some(mut v) => v[i] += 1,
                    None => visits.entry(key.to_vec()).or_insert([0, 0])[i] += 1,
                }
            }
        }

        // Snapshot sigma without holding the shard lock during recursion.
        let mut sigma_buf = [0.0f64; MAX_ACTS];
        let mut regrets_buf = [0.0f64; MAX_ACTS];
        self.nodes.regrets(key, &mut regrets_buf[..n]);
        regret_matching_into(&regrets_buf[..n], &mut sigma_buf[..n]);
        let sigma = &sigma_buf[..n];
        let regrets = &regrets_buf[..n];

        let step = self.spine.as_ref().and_then(|sp| sp.step_at(hist, h, &acts));
        if let Some((si, real, true)) = step {
            // The hero's already-taken action this round: fixed, no
            // learning at this node.
            let mut child = h.clone();
            child.apply(real);
            let depth = hist.len();
            hist.push(acts[si].token());
            if !child.is_terminal() && child.street() != h.street() {
                hist.push(TOKEN_STREET_SEP);
            }
            let v = self.traverse(&child, hist, traverser, weight, own_reach, prune_ok, model_opp, rng);
            hist.truncate(depth);
            return v;
        }

        if p == traverser {
            // RNR (Johanson et al. 2008): the strategy kept is the average over every iteration,
            // those against the model included. Against the model no opponent is a learner to
            // accumulate it at its own node, so the traverser adds its strategy here, weighted by
            // its own reach. Self-play updates each seat at five nodes of every six traversals
            // (as a non-traverser), the model only in the one where it traverses: (players - 1)
            // keeps the two at the RNR mixture's p : 1 - p.
            if model_opp && !(self.cfg.snapshot_avg && h.street() != Street::Preflop) {
                let scale = weight * own_reach * (h.num_players() - 1) as f64;
                self.nodes.update(key, |_, strat| {
                    for (st, &s) in strat.iter_mut().zip(sigma) {
                        *st += scale * s;
                    }
                });
            }
            // Full-width over own actions, with negative-regret pruning.
            let pluribus = self.cfg.pluribus_prune;
            let mut explore = [true; MAX_ACTS];
            if prune_ok && !(pluribus && h.street() == Street::River) {
                let threshold = self.prune_threshold_at(weight);
                for (e, &r) in explore.iter_mut().zip(regrets) {
                    *e = r >= threshold
                        || (!pluribus && rng.random::<f64>() >= self.cfg.prune_prob);
                }
            }
            let explore = &mut explore[..n];
            let mut children: Vec<Hand> = Vec::with_capacity(acts.len());
            for (i, &a) in acts.iter().enumerate() {
                let mut child = h.clone();
                child.apply(self.child_action(h, a, i, step));
                if pluribus && child.is_terminal() {
                    explore[i] = true; // terminal payoffs are never pruned
                }
                children.push(child);
            }
            if !explore.iter().any(|&e| e) {
                explore.iter_mut().for_each(|e| *e = true);
            }

            let mut utils = [0.0f64; MAX_ACTS];
            let mut node_util = 0.0;
            for (i, &a) in acts.iter().enumerate() {
                if !explore[i] {
                    continue;
                }
                let child = &children[i];
                let depth = hist.len();
                hist.push(a.token());
                if !child.is_terminal() && child.street() != h.street() {
                    hist.push(TOKEN_STREET_SEP);
                }
                utils[i] = self.traverse(child, hist, traverser, weight, own_reach * sigma[i], prune_ok, model_opp, rng);
                hist.truncate(depth);
                node_util += sigma[i] * utils[i];
            }

            let floor = self.regret_floor(hist.len(), weight);
            self.nodes.update(key, |regret, _| {
                for i in 0..acts.len() {
                    if explore[i] {
                        regret[i] = (regret[i] + weight * (utils[i] - node_util)).max(floor);
                    }
                }
            });
            node_util
        } else if model_opp {
            // RNR model traversal: the opponent plays the fixed model and
            // contributes nothing to the learned average strategy. A cloned
            // blueprint opponent (rnr_opp) takes precedence over the baseline
            // model; both are fixed, not learned.
            let a = if let Some(opp) = &self.rnr_opp {
                let p = h.to_act();
                let bucket = self.abs.key_bucket(h, h.hole(p), rng);
                match opp.get(bucket, hist) {
                    Some(s) if s.len() == acts.len() && s.iter().sum::<f32>() > 0.0 => {
                        let probs: Vec<f64> = s.iter().map(|&x| x as f64).collect();
                        acts[sample_index(&probs, rng)]
                    }
                    // Unseen/mismatched: the clone's fallback is check/call.
                    _ => AbsAction::CheckCall,
                }
            } else {
                let model = self.rnr.as_ref().expect("model_opp without rnr").model;
                let a = crate::table::baseline_action(model, h, traverser, &self.abs, rng);
                if acts.contains(&a) {
                    a
                } else {
                    acts[0]
                }
            };
            let mut child = h.clone();
            child.apply(self.abs.concrete(h, a));
            hist.push(a.token());
            if !child.is_terminal() && child.street() != h.street() {
                hist.push(TOKEN_STREET_SEP);
            }
            self.traverse(&child, hist, traverser, weight, own_reach, prune_ok, model_opp, rng)
        } else {
            // Sample one opponent action from their modeled strategy
            // (regret matching, or logit QRE when exploiting) and
            // accumulate it into their average strategy.
            let qre_buf;
            let dist: &[f64] = match self.qre_lambda {
                Some(l) => {
                    let mut q = Vec::with_capacity(regrets.len());
                    qre_distribution(regrets, l, &mut q);
                    qre_buf = q;
                    &qre_buf
                }
                None => sigma,
            };
            if !(self.cfg.snapshot_avg && h.street() != Street::Preflop) {
                self.nodes.update(key, |_, strat| {
                    for (st, &d) in strat.iter_mut().zip(dist) {
                        *st += weight * d;
                    }
                });
            }
            // Spine-targeted sampling at an opponent's spine node.
            // Off-policy sampling (spine targeting, multiway focus) draws
            // the action from q instead of sigma. Two corrections keep
            // every update unbiased: descendants' updates carry the reach
            // ratio sigma/q in `weight`, and the value returned to the
            // ancestors is scaled by the same ratio (E_q[ratio * v] =
            // E_sigma[v]).
            let (idx, ratio) = match step {
                Some((si, _, false)) => {
                    let idx = if rng.random::<f64>() < SPINE_EPS {
                        si
                    } else {
                        sample_index(dist, rng)
                    };
                    let q = (1.0 - SPINE_EPS) * dist[idx] + if idx == si { SPINE_EPS } else { 0.0 };
                    (idx, dist[idx] / q)
                }
                _ if self.cfg.multiway_focus > 0.0
                    && h.street() == Street::Preflop
                    && acts[0] == AbsAction::Fold
                    && dist[0] < 1.0 =>
                {
                    // Multiway focus (fold suppression): q = (1-f)*sigma +
                    // f*sigma_nonfold, where sigma_nonfold is sigma
                    // renormalised over the non-fold actions. Never samples
                    // an action sigma gives zero mass (no wasted
                    // traversals) and keeps sigma/q within
                    // [1/(1-f+f/(1-p_fold)), 1/(1-f)]. Fold is always
                    // index 0 when legal.
                    let f = self.cfg.multiway_focus;
                    let z = 1.0 - dist[0];
                    let q: Vec<f64> = dist
                        .iter()
                        .enumerate()
                        .map(|(i, &d)| (1.0 - f) * d + if i == 0 { 0.0 } else { f * d / z })
                        .collect();
                    let idx = sample_index(&q, rng);
                    (idx, dist[idx] / q[idx])
                }
                _ => (sample_index(dist, rng), 1.0),
            };
            let weight = weight * ratio;
            let a = acts[idx];
            let mut child = h.clone();
            child.apply(self.child_action(h, a, idx, step));
            hist.push(a.token());
            if !child.is_terminal() && child.street() != h.street() {
                hist.push(TOKEN_STREET_SEP);
            }
            // No truncation needed: the nearest traverser ancestor restores hist.
            let v = ratio * self.traverse(&child, hist, traverser, weight, own_reach, prune_ok, model_opp, rng);
            if !self.vr {
                return v;
            }
            let tb = self.abs.bucket(h.hole(traverser), h.board(), rng);
            let bkey = baseline_key(&key, traverser, tb);
            let mut b = self
                .baselines
                .entry(bkey)
                .or_insert_with(|| vec![0.0f32; acts.len()]);
            let expected: f64 = b.iter().zip(dist).map(|(&bi, &d)| bi as f64 * d).sum();
            let corrected = expected + (v - b[idx] as f64);
            b[idx] += BASELINE_ALPHA * (v as f32 - b[idx]);
            corrected
        }
    }

    /// Value of a depth-limit leaf: every live player simultaneously picks
    /// one of four continuation strategies (an extra 4-action infoset keyed
    /// by bucket + history + TOKEN_LEAF); the traverser explores all four
    /// with regret updates, opponents sample theirs; the outcome is a
    /// blueprint rollout to the end of the hand under the chosen biases.
    fn leaf_value(
        &self,
        h: &Hand,
        hist: &[u8],
        traverser: usize,
        weight: f64,
        lc: &LeafCfg,
        model_opp: bool,
        rng: &mut SmallRng,
    ) -> f64 {
        // Against the model, the opponents play it out in the rollout: no continuation to choose.
        let model = if model_opp { self.rnr.as_ref().map(|r| r.model) } else { None };
        if lc.frozen {
            // a folded traverser has lost what it put in, however the others play on
            if h.folded(traverser) {
                return -f64::from(h.hand_commit(traverser));
            }
            let bp_hist = self.blueprint_hist(lc, hist);
            return self.leaf_rollout(h, &bp_hist, &[0; MAX_PLAYERS], traverser, lc, model, rng);
        }
        let mut biases = [0usize; MAX_PLAYERS];
        for (p, bias) in biases.iter_mut().enumerate().take(h.num_players()) {
            if p == traverser || h.folded(p) || h.all_in(p) || model.is_some() {
                continue;
            }
            let bucket = self.abs.bucket(h.hole(p), h.board(), rng);
            let key = leaf_key(bucket, hist);
            let mut regret = [0.0f64; LEAF_BIASES];
            self.nodes.regrets(&key, &mut regret);
            let mut sigma = [0.0f64; LEAF_BIASES];
            regret_matching_into(&regret, &mut sigma);
            *bias = sample_index(&sigma, rng);
        }

        let bp_hist = self.blueprint_hist(lc, hist);
        if h.folded(traverser) || h.all_in(traverser) {
            return self.leaf_rollout(h, &bp_hist, &biases, traverser, lc, model, rng);
        }

        let bucket = self.abs.bucket(h.hole(traverser), h.board(), rng);
        let key = leaf_key(bucket, hist);
        let mut regret = [0.0f64; LEAF_BIASES];
        self.nodes.regrets(&key, &mut regret);
        let mut sigma = [0.0f64; LEAF_BIASES];
        regret_matching_into(&regret, &mut sigma);
        let mut utils = [0.0f64; LEAF_BIASES];
        let mut node_util = 0.0;
        for (b, u) in utils.iter_mut().enumerate() {
            let mut bs = biases;
            bs[traverser] = b;
            *u = self.leaf_rollout(h, &bp_hist, &bs, traverser, lc, model, rng);
            node_util += sigma[b] * *u;
        }
        let floor = self.regret_floor(hist.len(), weight);
        self.nodes.update(&key, |regret, _| {
            for (r, &u) in regret.iter_mut().zip(&utils) {
                *r = (*r + weight * (u - node_util)).max(floor);
            }
        });
        node_util
    }

    /// `hist` as the leaf blueprint's menu would have recorded it: a bet in
    /// the solver's menu and not in the blueprint's (a search's overbet)
    /// becomes the blueprint's nearest raise, as the table maps an off-tree
    /// bet, so the rollout finds the blueprint's strategy after it instead
    /// of playing uniformly at random. Replayed from the subgame's root, at
    /// the real actions along the round's spine.
    fn blueprint_hist<'a>(&self, lc: &LeafCfg, hist: &'a [u8]) -> Cow<'a, [u8]> {
        if lc.abs.cfg.menu == self.abs.cfg.menu {
            return Cow::Borrowed(hist);
        }
        let (root, root_len) = lc
            .root
            .as_ref()
            .expect("a leaf whose blueprint has another menu than the solver's needs the subgame's root");
        let mut h = root.clone();
        let mut out = hist[..*root_len].to_vec();
        let line = &hist[*root_len..];
        for (k, &t) in line.iter().enumerate() {
            let Some(a) = AbsAction::from_token(t) else {
                out.push(t);
                continue;
            };
            let spine_step = self
                .spine
                .as_ref()
                .filter(|sp| k < sp.steps.len() && line[..=k] == sp.tokens[..=k])
                .map(|sp| sp.steps[k].1);
            let act = spine_step.unwrap_or_else(|| self.abs.concrete(&h, a));
            let mapped = match act {
                PlayerAction::RaiseTo(to) if spine_step.is_none() && !lc.abs.abstract_actions(&h).contains(&a) => {
                    lc.abs.map_raise(&h, to)
                }
                _ => a,
            };
            out.push(mapped.token());
            h.apply(act);
        }
        Cow::Owned(out)
    }

    /// Play the hand out from `h` with every player following the blueprint
    /// under their continuation bias, or, given a `model`, the opponents
    /// playing it; returns the traverser's chip utility.
    #[allow(clippy::too_many_arguments)]
    fn leaf_rollout(
        &self,
        h: &Hand,
        hist: &[u8],
        biases: &[usize; MAX_PLAYERS],
        traverser: usize,
        lc: &LeafCfg,
        model: Option<crate::table::Baseline>,
        rng: &mut SmallRng,
    ) -> f64 {
        let mut h = h.clone();
        let mut hist = hist.to_vec();
        let (mut reads, mut unseen) = (0u64, 0u64);
        while !h.is_terminal() {
            let p = h.to_act();
            let acts = lc.abs.abstract_actions(&h);
            let a = match model {
                Some(m) if p != traverser => {
                    let a = crate::table::baseline_action(m, &h, traverser, &lc.abs, rng);
                    if acts.contains(&a) { a } else { acts[0] }
                }
                _ => {
                    let bucket = lc.abs.key_bucket(&h, h.hole(p), rng);
                    reads += 1;
                    let mut probs: Vec<f64> = match lc.blueprint.get(bucket, &hist) {
                        Some(s) if s.len() == acts.len() => s.iter().map(|&x| x as f64).collect(),
                        _ => {
                            unseen += 1;
                            vec![1.0 / acts.len() as f64; acts.len()]
                        }
                    };
                    apply_bias(&mut probs, &acts, biases[p]);
                    acts[sample_index(&probs, rng)]
                }
            };
            let street_before = h.street();
            h.apply(lc.abs.concrete(&h, a));
            hist.push(a.token());
            if !h.is_terminal() && h.street() != street_before {
                hist.push(TOKEN_STREET_SEP);
            }
        }
        // Counted once a rollout, so the search's threads don't contend on every read.
        self.leaf_reads[0].fetch_add(reads, Ordering::Relaxed);
        self.leaf_reads[1].fetch_add(unseen, Ordering::Relaxed);
        h.utilities()[traverser] as f64
    }

    /// Multiplies every infoset's positive regrets by `pos`, its negative ones by `neg` and its strategy sums by `sums`.
    fn discount(&self, (pos, neg, sums): (f64, f64, f64)) {
        self.nodes.for_each_mut(|regret, strat| {
            regret.iter_mut().for_each(|r| *r *= if *r > 0.0 { pos } else { neg });
            strat.iter_mut().for_each(|s| *s *= sums);
        });
    }

    /// Scales every infoset's strategy sums by `factor` (see `train --strat-discount`).
    pub fn discount_strategy(&self, factor: f64) {
        self.nodes.for_each_mut(|_, strat| strat.iter_mut().for_each(|s| *s *= factor));
    }

    /// Scales every infoset's regrets by `factor` (see `train --regret-discount`): the current strategies stay, and
    /// the iterations to come move them that much sooner.
    pub fn discount_regrets(&self, factor: f64) {
        self.nodes.for_each_mut(|regret, _| regret.iter_mut().for_each(|r| *r *= factor));
    }

    /// Counts, from here on, each preflop infoset's visits: as the traverser, and as an opponent ([`Trainer::preflop_visits`]).
    pub fn with_preflop_visits(mut self, count: bool) -> Self {
        self.preflop_visits = count.then(|| DashMap::with_hasher(ahash::RandomState::new()));
        self
    }

    /// Each preflop infoset's visits since [`Trainer::with_preflop_visits`]: its key, then its visits as the traverser
    /// (each one a regret update of every action explored) and as an opponent (one action sampled, the strategy sums
    /// updated outside a traversal against the model).
    pub fn preflop_visits(&self) -> Vec<(Vec<u8>, [u64; 2])> {
        self.preflop_visits.as_ref().map_or_else(Vec::new, |m| m.iter().map(|e| (e.key().clone(), *e.value())).collect())
    }

    /// The leaf rollouts' blueprint reads so far, and how many found no strategy for their spot (an infoset the
    /// blueprint never trained, or one with another menu) and played it uniformly at random.
    pub fn leaf_reads(&self) -> (u64, u64) {
        (self.leaf_reads[0].load(Ordering::Relaxed), self.leaf_reads[1].load(Ordering::Relaxed))
    }

    /// Snapshot mode: add every postflop infoset's current regret-matching
    /// strategy into its `strat` accumulator. Called periodically after a
    /// warm-up; the exported blueprint is the mean of the snapshots.
    /// Returns the number of infosets snapshotted.
    pub fn snapshot_strategy(&self) -> usize {
        let mut n = 0;
        let mut s = [0.0f64; MAX_ACTS];
        self.nodes.for_each_mut_where(is_postflop, |regret, strat| {
            regret_matching_into(regret, &mut s[..regret.len()]);
            for (st, &p) in strat.iter_mut().zip(&s) {
                *st += p;
            }
            n += 1;
        });
        n
    }

    /// Every visited infoset's key and strategy sums.
    pub fn for_each_strategy_sum(&self, mut f: impl FnMut(&[u8], &[f64])) {
        self.nodes.for_each(|key, _, strat| f(key, strat));
    }

    /// Normalized average strategy for an infoset, if visited.
    pub fn avg_strategy(&self, bucket: u16, hist: &[u8]) -> Option<Vec<f64>> {
        normalize(&self.nodes.strat(&make_key(bucket, hist))?)
    }

    /// The strategy of the final iteration for an infoset (regret matching on its regrets), if visited and some
    /// action's regret is positive.
    pub fn current_strategy(&self, bucket: u16, hist: &[u8]) -> Option<Vec<f64>> {
        let regrets = self.nodes.regret_sums(&make_key(bucket, hist))?;
        if !regrets.iter().any(|&r| r > 0.0) {
            return None;
        }
        let mut s = Vec::new();
        regret_matching(&regrets, &mut s);
        Some(s)
    }

    /// Export the (much smaller) normalized average strategy for play.
    pub fn to_blueprint(&self) -> Blueprint {
        let mut strategies = StrategyMap::with_capacity(self.nodes.len());
        self.nodes.for_each(|key, _, strat| {
            if let Some(s) = normalize(strat) {
                strategies.insert(key, &s.iter().map(|&x| x as f32).collect::<Vec<f32>>());
            }
        });
        strategies.freeze();
        Blueprint {
            strategies,
            iterations: self.iterations(),
            num_players: self.cfg.hand.num_players,
            abs_cfg: self.abs.cfg.clone(),
            centroids: self.abs.centroids.clone(),
        }
    }

    /// Full checkpoint (regrets + strategy sums) for resuming training.
    ///
    /// The nodes stream straight from the table (a copy of a 1.5B-iteration
    /// tree doubles its memory, and the system killed the 2B run at 1.475B),
    /// into a temporary file renamed over `path` only once it is complete.
    pub fn save_checkpoint(&self, path: &str) -> std::io::Result<()> {
        use std::io::Write;
        let ckpt = CheckpointRef {
            iterations: self.iterations(),
            abs_cfg: &self.abs.cfg,
            centroids: &self.abs.centroids,
            nodes: NodesRef(&self.nodes),
        };
        let tmp = format!("{path}.tmp");
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        bincode::serialize_into(&mut f, &ckpt).map_err(std::io::Error::other)?;
        f.flush()?;
        drop(f);
        std::fs::rename(&tmp, path)
    }

    /// Resume from a checkpoint. The card abstraction (config + k-means
    /// centroids) is restored from the file so bucketing matches exactly.
    /// The nodes stream into the table one by one: the whole list in memory
    /// beside the table would double the peak.
    pub fn load_checkpoint(path: &str, cfg: TrainConfig) -> std::io::Result<Trainer> {
        fn next<T: serde::de::DeserializeOwned>(f: impl std::io::Read) -> std::io::Result<T> {
            bincode::deserialize_from(f).map_err(std::io::Error::other)
        }
        let mut f = std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(path)?);
        let iterations: u64 = next(&mut f)?;
        let abs_cfg: AbsConfig = next(&mut f)?;
        let centroids: Option<Centroids> = next(&mut f)?;
        let len: u64 = next(&mut f)?;
        let t = Trainer::new(Arc::new(Abstraction::with_centroids(abs_cfg, centroids)), cfg);
        t.nodes.reserve(len as usize);
        for _ in 0..len {
            let (key, node): (Vec<u8>, Node) = next(&mut f)?;
            t.nodes.insert(&key, &node.regret, &node.strat);
        }
        t.iters_done.store(iterations, Ordering::Relaxed);
        Ok(t)
    }

    /// Writes the blueprint [`Trainer::to_blueprint`] builds, streamed from
    /// the nodes: built in memory, a 205M-infoset blueprint takes ~20 GB on
    /// top of the trainer. Returns the number of strategies.
    pub fn save_blueprint(&self, path: &str) -> std::io::Result<usize> {
        use std::io::Write;
        let mut strategies = 0;
        self.nodes.for_each(|_, _, strat| strategies += usize::from(strat.iter().sum::<f64>() > 0.0));
        let bp = BlueprintRef {
            strategies: StrategiesRef { nodes: &self.nodes, len: strategies },
            iterations: self.iterations(),
            num_players: self.cfg.hand.num_players,
            abs_cfg: &self.abs.cfg,
            centroids: &self.abs.centroids,
        };
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        bincode::serialize_into(&mut f, &bp).map_err(std::io::Error::other)?;
        f.flush()?;
        Ok(strategies)
    }
}

/// On-disk layout of blueprints written before `AbsConfig::menu`.
#[derive(Deserialize)]
struct LegacyAbsConfig {
    postflop_buckets: u16,
    equity_rollouts: u32,
    dist_runouts: u32,
    runout_rollouts: u32,
    cache_cap: usize,
}

/// A mapped blueprint file's tail: everything but the strategies.
#[derive(Deserialize)]
struct BlueprintMeta {
    iterations: u64,
    num_players: usize,
    abs_cfg: AbsConfig,
    centroids: Option<Centroids>,
}

#[derive(Serialize)]
struct BlueprintMetaRef<'a> {
    iterations: u64,
    num_players: usize,
    abs_cfg: &'a AbsConfig,
    centroids: &'a Option<Centroids>,
}

#[derive(Deserialize)]
struct LegacyBlueprint {
    strategies: StrategyMap,
    iterations: u64,
    num_players: usize,
    abs_cfg: LegacyAbsConfig,
    centroids: Option<Centroids>,
}

/// Writes the blueprint of a checkpoint's nodes to `out`, reading the checkpoint twice instead of
/// loading it: a 1.92B-iteration RNR checkpoint holds ~480M nodes, past what the machine that
/// trained it holds in memory. With `fill_current`, a node with no strategy sums plays its current
/// strategy (regret matching) when some regret is positive: RNR traversals against the model add
/// to no average, so the lines only the model's opponents reach (300M of those nodes, against
/// Brasa's) have regrets alone. Returns the number of strategies.
pub fn blueprint_from_checkpoint(
    checkpoint: &str,
    num_players: usize,
    fill_current: bool,
    out: &str,
) -> std::io::Result<usize> {
    use std::io::Write;
    fn next<T: serde::de::DeserializeOwned>(f: impl std::io::Read) -> std::io::Result<T> {
        bincode::deserialize_from(f).map_err(std::io::Error::other)
    }
    fn put<T: Serialize + ?Sized>(f: impl Write, value: &T) -> std::io::Result<()> {
        bincode::serialize_into(f, value).map_err(std::io::Error::other)
    }
    let open = || -> std::io::Result<_> {
        let mut f = std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(checkpoint)?);
        let iterations: u64 = next(&mut f)?;
        let abs_cfg: AbsConfig = next(&mut f)?;
        let centroids: Option<Centroids> = next(&mut f)?;
        let len: u64 = next(&mut f)?;
        Ok((f, iterations, abs_cfg, centroids, len))
    };
    let strategy = |node: &Node| -> Option<Vec<f64>> {
        normalize(&node.strat).or_else(|| {
            let positive = fill_current && node.regret.iter().any(|&r| r > 0.0);
            positive.then(|| {
                let mut s = Vec::new();
                regret_matching(&node.regret, &mut s);
                s
            })
        })
    };
    let (mut f, _, _, _, len) = open()?;
    let mut strategies = 0usize;
    for _ in 0..len {
        let (_, node): (Vec<u8>, Node) = next(&mut f)?;
        strategies += usize::from(strategy(&node).is_some());
    }
    let (mut f, iterations, abs_cfg, centroids, len) = open()?;
    let mut w = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(out)?);
    put(&mut w, &(strategies as u64))?;
    for _ in 0..len {
        let (key, node): (Vec<u8>, Node) = next(&mut f)?;
        if let Some(p) = strategy(&node) {
            put(&mut w, &key)?;
            put(&mut w, &p.iter().map(|&x| x as f32).collect::<Vec<f32>>())?;
        }
    }
    put(&mut w, &iterations)?;
    put(&mut w, &num_players)?;
    put(&mut w, &abs_cfg)?;
    put(&mut w, &centroids)?;
    w.flush()?;
    Ok(strategies)
}

/// A checkpoint on disk: the iterations, the abstraction, then the nodes as a
/// list of (key, [`Node`]) pairs, every value f64 whatever the table holds.
#[derive(Serialize)]
struct CheckpointRef<'a> {
    iterations: u64,
    abs_cfg: &'a AbsConfig,
    centroids: &'a Option<Centroids>,
    nodes: NodesRef<'a>,
}

/// The node table as the list of (key, [`Node`]) pairs a checkpoint stores.
struct NodesRef<'a>(&'a Nodes);

impl Serialize for NodesRef<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = s.serialize_seq(Some(self.0.len()))?;
        self.0.try_for_each(|key, regret, strat| seq.serialize_element(&(key, (regret, strat))))?;
        seq.end()
    }
}

/// Serializes exactly like [`Blueprint`], its strategies read off a trainer's nodes.
#[derive(Serialize)]
struct BlueprintRef<'a> {
    strategies: StrategiesRef<'a>,
    iterations: u64,
    num_players: usize,
    abs_cfg: &'a AbsConfig,
    centroids: &'a Option<Centroids>,
}

/// The [`StrategyMap`] of the `len` nodes with a strategy.
struct StrategiesRef<'a> {
    nodes: &'a Nodes,
    len: usize,
}

impl Serialize for StrategiesRef<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = s.serialize_map(Some(self.len))?;
        self.nodes.try_for_each(|key, _, strat| match normalize(strat) {
            Some(p) => map.serialize_entry(key, &p.iter().map(|&x| x as f32).collect::<Vec<f32>>()),
            None => Ok(()),
        })?;
        map.end()
    }
}

fn leaf_key(bucket: u16, hist: &[u8]) -> InfoKey {
    let mut k = Vec::with_capacity(3 + hist.len());
    k.push(bucket as u8);
    k.push((bucket >> 8) as u8);
    k.extend_from_slice(hist);
    k.push(TOKEN_LEAF);
    k.into_boxed_slice()
}

/// Reweight a strategy toward folding / calling / raising (bias 1/2/3) by
/// multiplying the matching actions' probabilities by BIAS_MULT, then
/// renormalizing. Bias 0 leaves the blueprint strategy as-is.
pub(crate) fn apply_bias(probs: &mut [f64], acts: &[AbsAction], bias: usize) {
    for (p, a) in probs.iter_mut().zip(acts) {
        let boosted = match bias {
            1 => matches!(a, AbsAction::Fold),
            2 => matches!(a, AbsAction::CheckCall),
            3 => matches!(a, AbsAction::Bet(_) | AbsAction::AllIn),
            _ => false,
        };
        if boosted {
            *p *= BIAS_MULT;
        }
    }
    let total: f64 = probs.iter().sum();
    if total > 0.0 {
        for p in probs.iter_mut() {
            *p /= total;
        }
    } else {
        let u = 1.0 / probs.len() as f64;
        probs.iter_mut().for_each(|p| *p = u);
    }
}

fn normalize(v: &[f64]) -> Option<Vec<f64>> {
    let total: f64 = v.iter().sum();
    if total <= 0.0 {
        return None;
    }
    Some(v.iter().map(|&x| x / total).collect())
}

pub fn sample_index(probs: &[f64], rng: &mut SmallRng) -> usize {
    let mut r: f64 = rng.random();
    for (i, &p) in probs.iter().enumerate() {
        r -= p;
        if r <= 0.0 {
            return i;
        }
    }
    probs.len() - 1
}

pub use crate::strategies::StrategyMap;

/// The trained average strategy used at the table, together with the card
/// abstraction it was trained under (config + k-means centroids), so play
/// and benchmarking bucket cards exactly as training did.
#[derive(Clone, Serialize, Deserialize)]
pub struct Blueprint {
    pub strategies: StrategyMap,
    pub iterations: u64,
    pub num_players: usize,
    pub abs_cfg: AbsConfig,
    pub centroids: Option<Centroids>,
}

impl Blueprint {
    pub fn get(&self, bucket: u16, hist: &[u8]) -> Option<&[f32]> {
        self.strategies.get(&make_key(bucket, hist))
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let f = std::io::BufWriter::new(std::fs::File::create(path)?);
        bincode::serialize_into(f, self).map_err(std::io::Error::other)
    }

    /// Writes the blueprint as a file [`Blueprint::load`] maps in place: every process that loads
    /// it shares one copy of its strategies in memory, and a load takes no time. Every insert into
    /// its strategies must be frozen in.
    pub fn save_mapped(&self, path: &str) -> std::io::Result<()> {
        use std::io::Write;
        let tail = bincode::serialize(&BlueprintMetaRef {
            iterations: self.iterations,
            num_players: self.num_players,
            abs_cfg: &self.abs_cfg,
            centroids: &self.centroids,
        })
        .map_err(std::io::Error::other)?;
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        self.strategies.write_mapped(&mut f, &tail)?;
        f.flush()
    }

    pub fn load(path: &str) -> std::io::Result<Blueprint> {
        if StrategyMap::is_mapped_file(path)? {
            let (strategies, tail) = StrategyMap::map(path)?;
            let meta: BlueprintMeta = bincode::deserialize(&tail).map_err(std::io::Error::other)?;
            return Ok(Blueprint { strategies, iterations: meta.iterations, num_players: meta.num_players, abs_cfg: meta.abs_cfg, centroids: meta.centroids });
        }
        let f = std::io::BufReader::new(std::fs::File::open(path)?);
        match bincode::deserialize_from(f) {
            Ok(bp) => Ok(bp),
            Err(e) => {
                // Blueprints written before AbsConfig::menu existed (all
                // 2026-07/08 artifacts) were trained with the Wide menu.
                let f = std::io::BufReader::new(std::fs::File::open(path)?);
                let legacy: LegacyBlueprint =
                    bincode::deserialize_from(f).map_err(|_| std::io::Error::other(e))?;
                Ok(Blueprint {
                    strategies: legacy.strategies,
                    iterations: legacy.iterations,
                    num_players: legacy.num_players,
                    abs_cfg: AbsConfig {
                        postflop_buckets: legacy.abs_cfg.postflop_buckets,
                        menu: crate::abstraction::MenuShape::Wide,
                        equity_rollouts: legacy.abs_cfg.equity_rollouts,
                        dist_runouts: legacy.abs_cfg.dist_runouts,
                        runout_rollouts: legacy.abs_cfg.runout_rollouts,
                        cache_cap: legacy.abs_cfg.cache_cap,
                    },
                    centroids: legacy.centroids,
                })
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests (written first, TDD)
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use crate::abstraction::{preflop_bucket, AbsAction, AbsConfig};
    use crate::cards::make_card;

    fn push_fold_trainer() -> Trainer {
        // 10bb heads-up: near push/fold; converges fast and has known properties.
        let abs_cfg = AbsConfig {
            postflop_buckets: 6,
            equity_rollouts: 50,
            dist_runouts: 12,
            runout_rollouts: 25,
            cache_cap: 1_000_000,
            menu: crate::abstraction::MenuShape::Wide,
        };
        let cents = Centroids::train(&abs_cfg, 400, 99);
        let abs = Abstraction::with_centroids(abs_cfg, Some(cents));
        let cfg = TrainConfig {
            hand: HandConfig {
                num_players: 2,
                stack: 1_000,
                sb: 50,
                bb: 100,
            },
            prune_after: u64::MAX, // no pruning in this small test
            ..TrainConfig::default()
        };
        Trainer::new(Arc::new(abs), cfg)
    }

    /// Random 3-handed deals on Brasa's stacks and random lines under `menu`: how many infoset keys
    /// they meet, and how many of those meet more than one menu.
    fn keys_meeting_several_menus(menu: crate::abstraction::MenuShape) -> (usize, usize) {
        let abs = Abstraction::new(AbsConfig { postflop_buckets: 6, equity_rollouts: 20, cache_cap: 100_000, menu, ..AbsConfig::default() });
        let mut menus: std::collections::HashMap<InfoKey, Vec<AbsAction>> = std::collections::HashMap::new();
        let mut several = std::collections::HashSet::new();
        let mut rng = SmallRng::seed_from_u64(5);
        for _ in 0..3_000 {
            let mut deck = fresh_deck();
            deck.shuffle(&mut rng);
            let stacks: Vec<u32> = (0..3).map(|p| if p == 0 { 10_000 } else { crate::brasa::stack_at(rng.random(), 100) }).collect();
            let hc = HandConfig { num_players: 3, stack: *stacks.iter().max().unwrap(), ..HandConfig::default() };
            let mut h = Hand::new_with_stacks(&hc, 0, deck, &stacks);
            let mut hist = Vec::new();
            while !h.is_terminal() && h.street() == Street::Preflop {
                let acts = abs.abstract_actions(&h);
                let key = make_key(abs.key_bucket(&h, h.hole(h.to_act()), &mut rng), &hist);
                if menus.entry(key.clone()).or_insert_with(|| acts.clone()) != &acts {
                    several.insert(key);
                }
                let a = acts[rng.random_range(0..acts.len())];
                h.apply(abs.concrete(&h, a));
                hist.push(a.token());
            }
        }
        (menus.len(), several.len())
    }

    #[test]
    fn brasa_pre_keys_meet_one_menu_each_on_brasa_stacks_where_pluribus_keys_meet_several() {
        let (keys, several) = keys_meeting_several_menus(crate::abstraction::MenuShape::BrasaPre);
        assert!(keys > 1_000, "{keys} keys met");
        assert_eq!(several, 0, "{several} of {keys} BrasaPre keys met more than one menu");
        let (keys, several) = keys_meeting_several_menus(crate::abstraction::MenuShape::Pluribus);
        assert!(several > 0, "Pluribus keys on Brasa's stacks: {several} of {keys} met more than one menu");
    }

    #[test]
    fn brasa_pre_trains_on_brasa_stacks() {
        let abs = Arc::new(Abstraction::new(AbsConfig {
            postflop_buckets: 6,
            equity_rollouts: 20,
            dist_runouts: 4,
            runout_rollouts: 10,
            cache_cap: 100_000,
            menu: crate::abstraction::MenuShape::BrasaPre,
        }));
        let cfg = TrainConfig {
            hand: HandConfig { num_players: 3, ..HandConfig::default() },
            brasa_stacks: true,
            prune_after: u64::MAX,
            ..TrainConfig::default()
        };
        let t = Trainer::new(abs, cfg);
        t.run(2_000, &|_| {});
        assert!(t.node_count() > 1_000, "{} nodes", t.node_count());
    }

    #[test]
    fn regret_matching_math() {
        let mut out = Vec::new();
        regret_matching(&[300.0, 100.0, -50.0], &mut out);
        assert_eq!(out, vec![0.75, 0.25, 0.0]);
        regret_matching(&[-5.0, -10.0], &mut out);
        assert_eq!(out, vec![0.5, 0.5]);
    }

    #[test]
    fn qre_distribution_interpolates_rationality() {
        let regrets = [900.0, 300.0, -600.0];
        let mut q = Vec::new();

        qre_distribution(&regrets, 0.0, &mut q);
        for &p in &q {
            assert!((p - 1.0 / 3.0).abs() < 1e-12, "lambda=0 must be uniform");
        }

        qre_distribution(&regrets, 2.0, &mut q);
        assert!(q[0] > q[1] && q[1] > q[2], "must order by regret: {:?}", q);
        assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        qre_distribution(&regrets, 50.0, &mut q);
        assert!(q[0] > 0.99, "large lambda approaches argmax: {:?}", q);

        // Degenerate all-zero regrets: uniform.
        qre_distribution(&[0.0, 0.0], 3.0, &mut q);
        assert_eq!(q, vec![0.5, 0.5]);
    }

    #[test]
    fn apply_bias_shifts_mass() {
        let acts = [
            AbsAction::Fold,
            AbsAction::CheckCall,
            AbsAction::Bet(2),
            AbsAction::AllIn,
        ];
        let base = [0.25f64, 0.25, 0.25, 0.25];

        let mut p = base;
        apply_bias(&mut p, &acts, 0);
        assert_eq!(p, base, "bias 0 is the blueprint as-is");

        let mut p = base;
        apply_bias(&mut p, &acts, 1);
        assert!(p[0] > 0.6, "fold bias must boost fold: {:?}", p);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        let mut p = base;
        apply_bias(&mut p, &acts, 3);
        assert!(p[2] > 0.3 && p[3] > 0.3, "raise bias boosts bets+allin: {:?}", p);
        assert!(p[0] < 0.1);
    }

    /// RNR against an always-caller model: with no fold equity to exploit,
    /// the near-pure best response must beat a calling station by clearly
    /// more than the equilibrium strategy does at the same training budget.
    #[test]
    fn rnr_exploits_the_modeled_opponent() {
        use crate::bot::Policy;
        use crate::table::{run_eval, Baseline};

        let train = |rnr: Option<RnrCfg>| {
            let t = push_fold_trainer().with_rnr(rnr);
            t.run(120_000, &|_| {});
            let bp = t.to_blueprint();
            let abs = Abstraction::with_centroids(bp.abs_cfg.clone(), bp.centroids.clone());
            Policy::new(bp, Arc::new(abs))
        };
        let cfg = HandConfig {
            num_players: 2,
            stack: 1_000,
            sb: 50,
            bb: 100,
        };
        let nash = train(None);
        let rnr = train(Some(RnrCfg {
            model: Baseline::Caller,
            p: 0.9,
        }));
        let w_nash = run_eval(&nash, &cfg, Baseline::Caller, 40_000, 5);
        let w_rnr = run_eval(&rnr, &cfg, Baseline::Caller, 40_000, 5);
        assert!(
            w_rnr.mbb_per_hand > w_nash.mbb_per_hand + 50.0,
            "RNR(caller, 0.9) must exploit a caller more than equilibrium: \
             rnr {:+.0}±{:.0} vs nash {:+.0}±{:.0}",
            w_rnr.mbb_per_hand,
            w_rnr.ci95,
            w_nash.mbb_per_hand,
            w_nash.ci95
        );
    }

    /// RNR against a blueprint opponent: an empty-strategy blueprint plays
    /// pure check/call by fallback (a calling station), so exploiting it via
    /// the blueprint-opponent path must beat equilibrium by clearly more —
    /// the same result as exploiting Baseline::Caller, validating that the
    /// clone-opponent traversal drives the exploit.
    #[test]
    fn rnr_exploits_a_blueprint_opponent() {
        use crate::bot::Policy;
        use crate::table::{run_eval, Baseline};

        let policy_from = |t: Trainer| {
            t.run(120_000, &|_| {});
            let bp = t.to_blueprint();
            let abs = Abstraction::with_centroids(bp.abs_cfg.clone(), bp.centroids.clone());
            Policy::new(bp, Arc::new(abs))
        };
        let empty_opp = Arc::new(Blueprint {
            strategies: Default::default(),
            iterations: 0,
            num_players: 2,
            abs_cfg: AbsConfig::default(),
            centroids: None,
        });
        let nash = policy_from(push_fold_trainer());
        let rnr = policy_from(
            push_fold_trainer()
                .with_rnr(Some(RnrCfg {
                    model: Baseline::Caller, // ignored when rnr_opp is set
                    p: 0.9,
                }))
                .with_rnr_opponent(Some(empty_opp)),
        );
        let cfg = HandConfig {
            num_players: 2,
            stack: 1_000,
            sb: 50,
            bb: 100,
        };
        let w_nash = run_eval(&nash, &cfg, Baseline::Caller, 40_000, 5);
        let w_rnr = run_eval(&rnr, &cfg, Baseline::Caller, 40_000, 5);
        assert!(
            w_rnr.mbb_per_hand > w_nash.mbb_per_hand + 50.0,
            "RNR vs a check/call blueprint must exploit more than equilibrium: \
             rnr {:+.0}±{:.0} vs nash {:+.0}±{:.0}",
            w_rnr.mbb_per_hand,
            w_rnr.ci95,
            w_nash.mbb_per_hand,
            w_nash.ci95
        );
    }

    #[test]
    fn key_roundtrip_bucket_encoding() {
        let k = make_key(168, &[2, 15, 1]);
        assert_eq!(&*k, &[168, 0, 2, 15, 1]);
        let k = make_key(300, &[]);
        assert_eq!(&*k, &[300u16 as u8, 1]);
    }

    /// After training 10bb heads-up:
    /// - BB with AA facing an all-in must mostly call.
    /// - BB with 32o facing an all-in must mostly fold.
    /// - The button must not be folding AA.
    #[test]
    fn push_fold_convergence() {
        let t = push_fold_trainer();
        t.run(80_000, &|_| {});
        assert!(t.node_count() > 100);

        let aa = preflop_bucket([make_card(12, 0), make_card(12, 1)]);
        let junk = preflop_bucket([make_card(1, 0), make_card(0, 1)]); // 32o

        // Facing an all-in: history = [AllIn token]. Actions: [Fold, CheckCall].
        let shove_hist = [AbsAction::AllIn.token()];
        let aa_call = t.avg_strategy(aa, &shove_hist).expect("AA-vs-shove visited");
        assert_eq!(aa_call.len(), 2);
        assert!(
            aa_call[1] > 0.8,
            "AA should call a 10bb shove, got call prob {:.3}",
            aa_call[1]
        );
        let junk_call = t.avg_strategy(junk, &shove_hist).expect("32o-vs-shove visited");
        assert!(
            junk_call[0] > 0.6,
            "32o should fold to a 10bb shove, got fold prob {:.3}",
            junk_call[0]
        );

        // Button root with AA: actions [Fold, CheckCall, Bet, AllIn] (or without Bet
        // if deduped). Fold must be near zero.
        let btn_aa = t.avg_strategy(aa, &[]).expect("root AA visited");
        assert!(
            btn_aa[0] < 0.1,
            "button must not fold AA, got fold prob {:.3}",
            btn_aa[0]
        );
    }

    /// VR-MCCFR baselines are a control variate: they must be populated and
    /// finite after training, and must not move the fixed point. The
    /// push/fold checks that are stable across seeds at this budget (AA
    /// calls a shove, the button never folds AA) must still hold.
    #[test]
    fn vr_baselines_are_learned_and_unbiased() {
        let t = push_fold_trainer().with_vr(true);
        t.run(80_000, &|_| {});
        assert!(!t.baselines.is_empty(), "baselines never populated");
        assert!(t
            .baselines
            .iter()
            .all(|e| e.value().iter().all(|v| v.is_finite())));
        // Some baseline must have learned a non-zero value: the sampled
        // child values feeding the EMA are chip utilities.
        assert!(t.baselines.iter().any(|e| e.value().iter().any(|&v| v != 0.0)));

        let aa = preflop_bucket([make_card(12, 0), make_card(12, 1)]);
        let shove_hist = [AbsAction::AllIn.token()];
        let aa_call = t.avg_strategy(aa, &shove_hist).expect("AA-vs-shove visited");
        assert!(aa_call[1] > 0.8, "AA should call a shove, got {:.3}", aa_call[1]);
        let btn_aa = t.avg_strategy(aa, &[]).expect("root AA visited");
        assert!(btn_aa[0] < 0.1, "button must not fold AA, got {:.3}", btn_aa[0]);
    }

    /// A search's overbet, a size its blueprint never trained, reaches the
    /// depth-limit rollouts as the blueprint's nearest raise, the way the
    /// table maps an off-tree bet; the actions both menus share pass as they
    /// are, and a solver on the blueprint's own menu keeps its history.
    #[test]
    fn leaf_rollouts_see_a_search_overbet_as_the_blueprints_nearest_raise() {
        let bp_abs = Arc::new(Abstraction::new(AbsConfig::default()));
        let search_abs = Arc::new(bp_abs.with_menu(crate::abstraction::MenuShape::PluribusOverbet));
        let cfg = HandConfig::default();
        let mut root = Hand::new(&cfg, 0, fresh_deck());
        for _ in 0..cfg.num_players {
            root.apply(PlayerAction::CheckCall);
        }
        let mut root_hist = vec![AbsAction::CheckCall.token(); cfg.num_players];
        root_hist.push(TOKEN_STREET_SEP);
        let blueprint = Arc::new(Trainer::new(bp_abs.clone(), TrainConfig::default()).to_blueprint());
        let leaf = LeafCfg {
            blueprint,
            abs: bp_abs.clone(),
            limit: Street::Flop,
            root: Some((root.clone(), root_hist.len())),
            frozen: false,
        };
        let solver = Trainer::new(search_abs.clone(), TrainConfig::default());
        let line = |acts: &[AbsAction]| -> Vec<u8> {
            root_hist.iter().copied().chain(acts.iter().map(|a| a.token())).collect()
        };
        let overbet = line(&[AbsAction::Bet(5), AbsAction::CheckCall]);
        let to = match search_abs.concrete(&root, AbsAction::Bet(5)) {
            PlayerAction::RaiseTo(to) => to,
            other => panic!("a bet, got {other:?}"),
        };
        let nearest = bp_abs.map_raise(&root, to);
        assert_eq!(nearest, AbsAction::Bet(4), "1.5 pots is nearest a pot at 100 big blinds");
        assert_eq!(
            solver.blueprint_hist(&leaf, &overbet).as_ref(),
            line(&[nearest, AbsAction::CheckCall]).as_slice()
        );
        let pot = line(&[AbsAction::Bet(4), AbsAction::CheckCall]);
        assert_eq!(solver.blueprint_hist(&leaf, &pot).as_ref(), pot.as_slice());
        let same_menu = Trainer::new(bp_abs.clone(), TrainConfig::default());
        assert!(matches!(same_menu.blueprint_hist(&leaf, &overbet), Cow::Borrowed(_)));
    }

    /// A node a checkpoint stored with another action count (an engine whose rules offered other actions there)
    /// starts over at zero when the spot reads it, instead of handing it values split at the old count; a node of
    /// the spot's count keeps its values.
    #[test]
    fn a_node_stored_with_another_action_count_starts_over_at_zero() {
        let nodes = Nodes::new();
        nodes.insert(b"spot", &[1.0, -2.0, 3.0], &[4.0, 5.0, 6.0]);
        let mut same = [0.0; 3];
        nodes.regrets(b"spot", &mut same);
        assert_eq!(same, [1.0, -2.0, 3.0]);
        let mut fewer = [9.0; 2];
        nodes.regrets(b"spot", &mut fewer);
        assert_eq!(fewer, [0.0, 0.0]);
        assert_eq!(nodes.strat(b"spot"), Some(vec![0.0, 0.0]));
        assert_eq!(nodes.len(), 1);
        nodes.update(b"spot", |regret, strat| {
            assert_eq!((regret.len(), strat.len()), (2, 2));
            regret[1] = 7.0;
        });
        let mut after = [0.0; 2];
        nodes.regrets(b"spot", &mut after);
        assert_eq!(after, [0.0, 7.0]);
    }

    /// A leaf rollout counts each blueprint read, and as unseen the reads that found no strategy and played uniformly:
    /// all of them against an empty blueprint, few against one trained on the same game.
    #[test]
    fn leaf_rollouts_count_the_blueprint_reads_that_found_no_strategy() {
        let trained = push_fold_trainer();
        trained.run(20_000, &|_| {});
        let abs = trained.abs.clone();
        let reads_against = |blueprint: Blueprint| {
            let leaf = LeafCfg { blueprint: Arc::new(blueprint), abs: abs.clone(), limit: Street::Flop, root: None, frozen: false };
            let solver = Trainer::new(abs.clone(), trained.cfg.clone());
            let mut rng = SmallRng::seed_from_u64(7);
            for _ in 0..500 {
                let mut deck = fresh_deck();
                deck.shuffle(&mut rng);
                let h = Hand::new(&trained.cfg.hand, 0, deck);
                solver.leaf_rollout(&h, &[], &[0; MAX_PLAYERS], 0, &leaf, None, &mut rng);
            }
            solver.leaf_reads()
        };
        let (reads, unseen) = reads_against(Trainer::new(abs.clone(), trained.cfg.clone()).to_blueprint());
        assert!(reads >= 500, "every rollout reads the blueprint at least once, got {reads}");
        assert_eq!(unseen, reads, "an empty blueprint has no strategy anywhere");
        let (reads, unseen) = reads_against(trained.to_blueprint());
        assert!(reads >= 500 && (unseen as f64) < 0.05 * reads as f64, "{unseen} of {reads} reads unseen");
    }

    /// Spine bookkeeping: a node is on the spine only while the history
    /// since the round start matches the recorded tokens and the recorded
    /// seat is the one to act; the hero flag follows the seat.
    #[test]
    fn spine_step_matches_history_and_seat() {
        let abs = Abstraction::new(AbsConfig::default());
        let cfg = HandConfig {
            num_players: 3,
            ..HandConfig::default()
        };
        let h0 = Hand::new(&cfg, 0, fresh_deck()); // p0 to act preflop
        let acts0 = abs.abstract_actions(&h0);
        let mut h1 = h0.clone();
        h1.apply(PlayerAction::CheckCall); // p1 to act
        let acts1 = abs.abstract_actions(&h1);
        let base = vec![7u8, 7, TOKEN_STREET_SEP];
        let bet = *acts1.iter().find(|a| matches!(a, AbsAction::Bet(_))).unwrap();
        let spine = Spine {
            hero: 1,
            base_len: base.len(),
            steps: vec![(0, PlayerAction::CheckCall), (1, PlayerAction::RaiseTo(333))],
            tokens: vec![AbsAction::CheckCall.token(), bet.token()],
        };
        let mut hist = base.clone();
        let (si, act, hero) = spine.step_at(&hist, &h0, &acts0).expect("root is on the spine");
        assert_eq!(acts0[si], AbsAction::CheckCall);
        assert_eq!(act, PlayerAction::CheckCall);
        assert!(!hero);
        hist.push(AbsAction::CheckCall.token());
        let (si, act, hero) = spine.step_at(&hist, &h1, &acts1).expect("second step");
        assert_eq!(acts1[si], bet);
        assert_eq!(act, PlayerAction::RaiseTo(333));
        assert!(hero, "seat 1 is the hero");
        // Wrong seat to act for the recorded step: off the spine.
        assert!(spine.step_at(&hist, &h0, &acts0).is_none());
        // Deviated history: off the spine.
        let mut dev = base.clone();
        dev.push(AbsAction::Fold.token());
        assert!(spine.step_at(&dev, &h1, &acts1).is_none());
        // Past the last step: off the spine (the current decision).
        hist.push(bet.token());
        let mut h2 = h1.clone();
        h2.apply(PlayerAction::RaiseTo(333));
        assert!(spine.step_at(&hist, &h2, &abs.abstract_actions(&h2)).is_none());
        // Shorter than the base: off the spine.
        assert!(spine.step_at(&base[..1], &h0, &acts0).is_none());
    }

    /// Pluribus pruning rules (per-traversal decision, river and terminal
    /// exemptions) must keep the push/fold fixed point under aggressive
    /// pruning.
    #[test]
    fn pluribus_prune_keeps_the_fixed_point() {
        let mut t = push_fold_trainer();
        t.cfg.prune_after = 1_000; // prune almost from the start
        t.cfg.prune_threshold = -1.0; // ...anything with negative regret
        t.cfg.pluribus_prune = true;
        // One thread and 200k iterations. The traversals share the regret tables, so with several threads the run
        // depends on how their updates interleave: at 60k iterations 2-12% of runs on a loaded machine ended with AA
        // calling a shove 0.70-0.80 of the time (some 0.10). One thread at 60k was reproducible but still seed luck
        // (3 of 16 seeds failed: AA call 0.64, button AA fold 0.14 and 0.45); one thread at 200k passes every one of
        // 16 seeds with AA calling 0.90-0.98 and the button folding AA at most 0.063.
        rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| t.run(200_000, &|_| {}));
        let aa = preflop_bucket([make_card(12, 0), make_card(12, 1)]);
        let shove_hist = [AbsAction::AllIn.token()];
        let aa_call = t.avg_strategy(aa, &shove_hist).expect("AA-vs-shove visited");
        assert!(aa_call[1] > 0.8, "AA should call a shove, got {:.3}", aa_call[1]);
        let btn_aa = t.avg_strategy(aa, &[]).expect("root AA visited");
        assert!(btn_aa[0] < 0.1, "button must not fold AA, got {:.3}", btn_aa[0]);
    }

    /// The share of infosets holding an action the next traverser visit would skip, after `iters` iterations run
    /// from `at` iterations, under `prune_per_weight` with the threshold `threshold`.
    fn prunable_share_late(prune_per_weight: bool, threshold: f64, weight_from: u64, iters: u64) -> f64 {
        let mut t = push_fold_trainer();
        t.cfg.prune_after = 0;
        t.cfg.pluribus_prune = true;
        t.cfg.prune_per_weight = prune_per_weight;
        t.cfg.prune_threshold = threshold;
        t.cfg.weight_from = weight_from;
        let at = 1_500_000_000;
        t.iters_done.store(at, Ordering::Relaxed);
        t.run(iters, &|_| {});
        let cut = if prune_per_weight { threshold * (at + iters - weight_from) as f64 } else { threshold };
        let (mut prunable, mut all) = (0usize, 0usize);
        t.nodes.for_each(|_, regret, _| {
            if regret.iter().any(|&r| r != 0.0) {
                all += 1;
                prunable += usize::from(regret.iter().any(|&r| r < cut));
            }
        });
        prunable as f64 / all as f64
    }

    /// Late in a long run each iteration weighs ~1.5e9: an absolute threshold of -3e8 chips is crossed by one visit's
    /// loss of a fifth of a chip, so most infosets a few hundred iterations meet already skip an action at their next
    /// visit. Read per unit of weight, with the weights restarted, a threshold of ten stacks takes many visits' losses.
    #[test]
    fn late_in_a_run_one_visit_crosses_an_absolute_prune_threshold_and_not_one_per_unit_of_weight() {
        let absolute = prunable_share_late(false, -3.0e8, 0, 300);
        let per_weight = prunable_share_late(true, -1.0e4, 1_500_000_000, 300);
        assert!(absolute > 0.5, "absolute threshold: {absolute:.2} of infosets prunable");
        assert!(per_weight < 0.05, "per-weight threshold: {per_weight:.2} of infosets prunable");
    }

    /// Multiway-focused sampling is importance-weighted, so it must keep
    /// the push/fold fixed point (AA calls a shove, the button never
    /// folds AA) even at a strong focus weight.
    #[test]
    fn multiway_focus_keeps_the_fixed_point() {
        let mut t = push_fold_trainer();
        t.cfg.multiway_focus = 0.6;
        // importance weights add variance: extra margin. One thread: the traversals share the regret tables, so with
        // several the run depends on how their updates interleave (on a loaded machine 1 of 3 runs failed; over 12
        // seeds 1 failed, 72o calling 0.48). On one thread the run is reproducible and 12 of 12 seeds pass (72o calls
        // at most 0.17, AA calls 0.999+). More iterations don't settle 72o: at 300k one seed of 12 calls 0.26.
        rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| t.run(120_000, &|_| {}));
        let aa = preflop_bucket([make_card(12, 0), make_card(12, 1)]);
        let shove_hist = [AbsAction::AllIn.token()];
        let aa_call = t.avg_strategy(aa, &shove_hist).expect("AA-vs-shove visited");
        assert!(aa_call[1] > 0.8, "AA should call a shove, got {:.3}", aa_call[1]);
        let btn_aa = t.avg_strategy(aa, &[]).expect("root AA visited");
        assert!(btn_aa[0] < 0.1, "button must not fold AA, got {:.3}", btn_aa[0]);
        // Junk must still fold to a shove: the focus changes which lines
        // are sampled, not what is learned on them.
        let junk = preflop_bucket([make_card(0, 0), make_card(5, 1)]);
        let junk_call = t.avg_strategy(junk, &shove_hist).expect("junk-vs-shove visited");
        assert!(junk_call[1] < 0.2, "72o must fold to a shove, got {:.3}", junk_call[1]);
    }

    /// Snapshot averaging: postflop strategies come only from snapshots
    /// (zero before the first one), preflop keeps the running average.
    #[test]
    fn snapshot_avg_fills_postflop_only_from_snapshots() {
        let mut t = push_fold_trainer();
        t.cfg.snapshot_avg = true;
        t.run(20_000, &|_| {});
        let mut postflop_before = 0;
        t.nodes.for_each(|key, _, strat| {
            postflop_before += usize::from(is_postflop(key) && strat.iter().any(|&x| x != 0.0));
        });
        assert_eq!(postflop_before, 0, "postflop strat accumulated without a snapshot");
        let aa = preflop_bucket([make_card(12, 0), make_card(12, 1)]);
        assert!(t.avg_strategy(aa, &[]).is_some(), "preflop running average missing");
        let n = t.snapshot_strategy();
        assert!(n > 0);
        let mut postflop_after = 0;
        t.nodes.for_each(|key, _, strat| {
            postflop_after += usize::from(is_postflop(key) && normalize(strat).is_some());
        });
        assert_eq!(postflop_after, n);
    }

    /// `run_subgame_with` deals a traversal against the model by the model sampler and every other one by the
    /// plain sampler, at the RNR share: none of p 0, all of p 1, about half of p 0.5.
    #[test]
    fn model_traversals_take_the_model_sampler_and_the_rest_the_other() {
        use std::sync::atomic::AtomicUsize;
        for (p, lo, hi) in [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.5, 0.4, 0.6)] {
            let t = push_fold_trainer().with_rnr(Some(RnrCfg { model: crate::table::Baseline::Caller, p }));
            let h = Hand::new(&t.cfg.hand, 0, fresh_deck());
            let (plain, model) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let a = |h: &mut Hand, rng: &mut SmallRng| {
                plain.fetch_add(1, Ordering::Relaxed);
                h.resample_hidden(None, rng);
            };
            let b = |h: &mut Hand, rng: &mut SmallRng| {
                model.fetch_add(1, Ordering::Relaxed);
                h.resample_hidden(None, rng);
            };
            t.run_subgame_with(&h, &[], Budget::new(3_600_000, None, 2_000), &SEARCHES, Some(&a), Some(&b));
            let (plain, model) = (plain.into_inner() as f64, model.into_inner() as f64);
            let share = model / (plain + model);
            assert!(plain + model >= 2_000.0 && share >= lo && share <= hi, "p {p}: model {model}, plain {plain}");
        }
    }

    /// Subgame solving uses CFR+ (regret matching+): cumulative regrets are
    /// floored at zero, which converges faster on small trees.
    #[test]
    fn subgame_solver_keeps_regrets_nonnegative() {
        let t = push_fold_trainer().with_plus(true);
        let h = Hand::new(&t.cfg.hand, 0, fresh_deck());
        t.run_subgame(&h, &[], Budget::new(3_600_000, None, 2_000), &SEARCHES, None);
        assert!(t.node_count() > 0);
        t.nodes.for_each(|_, regret, _| {
            assert!(regret.iter().all(|&r| r >= 0.0), "CFR+ regrets must be nonnegative, got {regret:?}");
        });
    }


    /// Linear CFR, as Pluribus searched: without CFR+'s floor at zero, an action that loses keeps its negative regret.
    #[test]
    fn a_subgame_solver_without_cfr_plus_keeps_negative_regrets() {
        let t = push_fold_trainer().with_plus(false);
        let h = Hand::new(&t.cfg.hand, 0, fresh_deck());
        t.run_subgame(&h, &[], Budget::new(3_600_000, None, 2_000), &SEARCHES, None);
        let mut negative = 0;
        t.nodes.for_each(|_, regret, _| negative += regret.iter().filter(|&&r| r < 0.0).count());
        assert!(negative > 0, "some regret went negative and stayed there");
    }

    #[test]
    fn discounted_cfr_keeps_positive_regrets_longer_than_negative_ones_and_forgets_early_strategy_sums() {
        let (pos, neg, sums) = Dcfr::PAPER.factors(1);
        assert_eq!((pos, neg, sums), (0.5, 0.5, 0.25));
        let (pos, neg, sums) = Dcfr::PAPER.factors(4);
        assert!((pos - 8.0 / 9.0).abs() < 1e-12 && (neg - 2.0 / 3.0).abs() < 1e-12 && (sums - 0.64).abs() < 1e-12);
        let (pos, neg, _) = Dcfr::PAPER.factors(100);
        assert!(pos > 0.999 && neg < 0.91, "at 100 iterations a positive regret keeps {pos}, a negative one {neg}");
    }

    /// The root alone keeps its negative regrets: every other infoset stays floored at zero, as CFR+.
    #[test]
    fn a_subgame_solver_with_negative_regrets_at_the_root_floors_every_other_infoset() {
        let t = push_fold_trainer().with_plus(true).with_negative_root(Some(0));
        let h = Hand::new(&t.cfg.hand, 0, fresh_deck());
        t.run_subgame(&h, &[], Budget::new(3_600_000, None, 2_000), &SEARCHES, None);
        let (mut at_root, mut elsewhere) = (0, 0);
        t.nodes.for_each(|key, regret, _| {
            let negative = regret.iter().filter(|&&r| r < 0.0).count();
            if key.len() == 2 { at_root += negative } else { elsewhere += negative }
        });
        assert!(at_root > 0 && elsewhere == 0, "{at_root} negative regrets at the root, {elsewhere} elsewhere");
    }

    #[test]
    fn a_discounted_subgame_search_keeps_negative_regrets_and_a_strategy() {
        let t = push_fold_trainer().with_dcfr(Some(Dcfr::PAPER));
        let h = Hand::new(&t.cfg.hand, 0, fresh_deck());
        t.run_subgame(&h, &[], Budget::new(3_600_000, None, 4_096), &SEARCHES, None);
        let mut negative = 0;
        t.nodes.for_each(|_, regret, _| negative += regret.iter().filter(|&&r| r < 0.0).count());
        assert!(negative > 0, "some regret went negative and stayed there");
        let aa = preflop_bucket([make_card(12, 0), make_card(12, 1)]);
        let root = t.avg_strategy(aa, &[]).expect("the root's average");
        assert!((root.iter().sum::<f64>() - 1.0).abs() < 1e-9, "{root:?}");
    }

    fn ms(ms: u64) -> Duration {
        Duration::from_millis(ms)
    }

    #[test]
    fn a_search_alone_accrues_its_wall_time_and_each_of_three_together_a_third_of_it() {
        let t0 = Instant::now();
        let mut clock = ShareState::default();
        clock.count(t0, 1);
        let a = clock.accrued;
        assert_eq!(clock.at(t0 + ms(900)) - a, ms(900));
        clock.count(t0 + ms(1_000), 1);
        clock.count(t0 + ms(1_000), 1);
        assert_eq!(clock.at(t0 + ms(4_000)) - a, ms(2_000), "1 s alone, then 3 s of three");
    }

    #[test]
    fn a_search_accrues_each_interval_divided_by_the_searches_running_in_it() {
        let t0 = Instant::now();
        let mut clock = ShareState::default();
        clock.count(t0, 1);
        let a = clock.accrued;
        clock.count(t0 + ms(1_000), 1);
        let b = clock.accrued;
        clock.count(t0 + ms(2_000), 1);
        let c = clock.accrued;
        clock.count(t0 + ms(4_000), -1);
        assert_eq!(clock.accrued - b, ms(500) + ms(2_000) / 3, "B, from 1 s to its end at 4 s");
        let at = clock.at(t0 + ms(5_000));
        assert_eq!(at - a, ms(1_000) + ms(500) + ms(2_000) / 3 + ms(500));
        assert_eq!(at - c, ms(2_000) / 3 + ms(500));
        clock.count(t0 + ms(5_000), -1);
        clock.count(t0 + ms(5_000), -1);
        assert_eq!((clock.running, clock.at(t0 + ms(9_000))), (0, at), "nothing accrues with no search running");
    }

    /// The unchanged default: a share never outruns the wall time it accrued in, so a budget whose
    /// wall cap is its share stops a search at that wall time exactly, whatever ran beside it.
    #[test]
    fn with_no_wall_cap_a_search_stops_at_its_share_of_wall_time_whatever_runs_beside_it() {
        let budget = Budget::new(5_000, None, 1_000);
        assert_eq!((budget.share, budget.wall), (ms(5_000), ms(5_000)));
        let mut rng = SmallRng::seed_from_u64(11);
        for _ in 0..200 {
            let t0 = Instant::now();
            let mut clock = ShareState::default();
            clock.count(t0, 1);
            let mark = clock.accrued;
            let mut now = t0;
            for _ in 0..40 {
                now += Duration::from_micros(rng.random_range(0..400_000));
                let delta = if clock.running > 1 && rng.random::<bool>() { -1 } else { 1 };
                clock.count(now, delta);
                let spent = Spent { wall: now - t0, waited: Duration::ZERO, share: clock.at(now) - mark };
                assert!(spent.share <= spent.wall, "{spent:?}");
                assert_eq!(budget.spent(spent), spent.wall >= ms(5_000), "{spent:?}");
                assert_eq!(budget.stop_after(spent, clock.pace()), ms(5_000), "{spent:?} beside {}", clock.running);
            }
        }
    }

    #[test]
    fn a_traversal_stops_where_the_share_would_reach_its_budget_with_the_searches_running_as_they_are_or_at_the_cap() {
        let budget = Budget::new(5_000, Some(10_000), u64::MAX);
        let spent = Spent { wall: ms(2_000), waited: Duration::ZERO, share: ms(1_000) };
        let beside = |running| Pace { running, per: 1 };
        assert_eq!(budget.stop_after(spent, beside(1)), ms(6_000));
        assert_eq!(budget.stop_after(spent, beside(2)), ms(10_000));
        assert_eq!(budget.stop_after(spent, beside(3)), ms(10_000), "the cap");
        assert_eq!(Budget::new(5_000, Some(20_000), u64::MAX).stop_after(spent, beside(3)), ms(14_000));
        assert_eq!(budget.stop_after(spent, Pace { running: 3, per: 2 }), ms(8_000), "4 s of share at 2 of 3");
    }

    #[test]
    fn with_k_slots_a_running_search_accrues_the_wall_time_itself_and_k_of_n_of_it_while_n_over_k_run() {
        let t0 = Instant::now();
        let mut clock = ShareState { slots: std::num::NonZeroU32::new(2), ..ShareState::default() };
        clock.count(t0, 1);
        let a = clock.accrued;
        clock.count(t0, 1);
        assert_eq!(clock.at(t0 + ms(1_000)) - a, ms(1_000), "two in two slots");
        clock.count(t0 + ms(1_000), 1);
        assert_eq!(clock.at(t0 + ms(4_000)) - a, ms(1_000) + ms(3_000) * 2 / 3, "a third let in beside them");
    }

    /// A wait shortens a search, never refuses it: it runs at least `min_run` once it has a slot, past its cap
    /// if the wait left less.
    #[test]
    fn a_search_whose_wait_left_less_than_its_minimum_run_still_runs_it_past_the_cap() {
        let budget = Budget::new(5_000, Some(9_000), u64::MAX);
        assert_eq!((budget.min_run, budget.latest_start()), (ms(1_000), ms(8_000)));
        let late = |wall| Spent { wall, waited: ms(8_500), share: wall - ms(8_500) };
        assert!(!budget.spent(late(ms(9_000))));
        assert!(budget.spent(late(ms(9_500))));
        assert_eq!(budget.stop_after(late(ms(8_600)), Pace { running: 2, per: 2 }), ms(9_500));
        assert!(budget.spent(Spent { wall: ms(9_000), waited: ms(3_000), share: ms(4_000) }), "a wait that left 6 s");
        assert_eq!(Budget::new(300, None, 1).min_run, ms(300), "never more than the cap");
    }

    /// `k` searches of `budget` started together on a simulated machine that runs `rate` traversals a ms,
    /// split evenly among the searches running, as a CPU-bound resolve shares the server's threads: each
    /// one's traversals and wall time.
    fn on_a_shared_machine(k: usize, budget: Budget, rate: f64) -> Vec<(f64, Duration)> {
        let t0 = Instant::now();
        let mut clock = ShareState::default();
        let marks: Vec<Duration> = (0..k)
            .map(|_| {
                clock.count(t0, 1);
                clock.accrued
            })
            .collect();
        let mut runs: Vec<(f64, Option<Duration>)> = vec![(0.0, None); k];
        let mut now = t0;
        while runs.iter().any(|r| r.1.is_none()) {
            let running = runs.iter().filter(|r| r.1.is_none()).count();
            now += ms(1);
            for (run, &mark) in runs.iter_mut().zip(&marks).filter(|(r, _)| r.1.is_none()) {
                run.0 += rate / running as f64;
                let spent = Spent { wall: now - t0, waited: Duration::ZERO, share: clock.at(now) - mark };
                if budget.spent(spent) {
                    clock.count(now, -1);
                    run.1 = Some(spent.wall);
                }
            }
        }
        runs.into_iter().map(|(n, wall)| (n, wall.expect("every search ends"))).collect()
    }

    #[test]
    fn on_a_shared_machine_searches_together_each_run_the_traversals_of_one_alone_over_longer_wall_time_until_the_cap() {
        let close = |n: f64, want: f64| (n - want).abs() <= 0.002 * want;
        let fair = Budget::new(5_000, Some(16_000), u64::MAX);
        for k in 1..=3 {
            for (n, wall) in on_a_shared_machine(k, fair, 100.0) {
                assert!(close(n, 500_000.0) && wall == ms(5_000 * k as u64), "{k} together: {n} in {wall:?}");
            }
        }
        for (n, wall) in on_a_shared_machine(3, Budget::new(5_000, Some(10_000), u64::MAX), 100.0) {
            assert!(close(n, 1_000_000.0 / 3.0) && wall == ms(10_000), "3 together, capped at 10 s: {n} in {wall:?}");
        }
        for (n, wall) in on_a_shared_machine(3, Budget::new(5_000, None, u64::MAX), 100.0) {
            assert!(close(n, 500_000.0 / 3.0) && wall == ms(5_000), "3 together, no cap: {n} in {wall:?}");
        }
    }

    /// `k` searches of `budget` on a clock of `slots`, each on a thread pool of its own, started together from `k`
    /// threads as the server's requests start them: each one's wall time and wait, shortest first. On the global
    /// pool a batch would wait behind other tests' work, and on one pool shared by the searches a worker in one
    /// search's batch could take up another's wait.
    fn searches_together(k: usize, budget: Budget, slots: Option<u32>) -> Vec<(Duration, Duration)> {
        let abs = Arc::new(Abstraction::new(AbsConfig {
            postflop_buckets: 2,
            equity_rollouts: 1,
            dist_runouts: 1,
            runout_rollouts: 1,
            cache_cap: 1_000_000,
            menu: crate::abstraction::MenuShape::Wide,
        }));
        let cfg = TrainConfig {
            hand: HandConfig { num_players: 2, stack: 1_000, sb: 50, bb: 100 },
            prune_after: u64::MAX,
            ..TrainConfig::default()
        };
        let clock = ShareClock::new();
        clock.limit(slots.and_then(std::num::NonZeroU32::new));
        let root = Hand::new(&cfg.hand, 0, fresh_deck());
        let ready = std::sync::Barrier::new(k);
        std::thread::scope(|s| {
            let runs: Vec<_> = (0..k)
                .map(|_| {
                    s.spawn(|| {
                        let t = Trainer::new(abs.clone(), cfg.clone()).with_plus(true);
                        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("a thread pool");
                        ready.wait();
                        let start = Instant::now();
                        let waited = pool.install(|| t.run_subgame(&root, &[], budget, &clock, None));
                        (start.elapsed(), waited)
                    })
                })
                .collect();
            let mut runs: Vec<_> = runs.into_iter().map(|r| r.join().expect("a search")).collect();
            runs.sort();
            runs
        })
    }

    /// The share clock in the search itself: the wall time grows with the searches running beside it, up to
    /// the cap, and with no cap every search stops at its budget in wall time. Traversals are left to the
    /// simulated machine above: on a test runner's few or busy cores they measure the scheduler.
    #[test]
    fn a_search_beside_others_runs_longer_in_wall_time_up_to_its_cap_and_with_no_cap_stops_at_its_budget() {
        let share = 300;
        let slack = ms(1_000);
        let fair = Budget::new(share, Some(10_000), u64::MAX);
        for k in 1..=3u64 {
            let runs = searches_together(k as usize, fair, None);
            assert!(runs.iter().all(|&(w, _)| w >= ms(share * k * 8 / 10) && w < ms(share * k) + slack), "{k} together: {runs:?}");
        }
        let capped = searches_together(3, Budget::new(share, Some(450), u64::MAX), None);
        assert!(capped.iter().all(|&(w, _)| w >= ms(450) && w < ms(450) + slack), "3 together, capped at 450 ms: {capped:?}");
        let uncapped = searches_together(3, Budget::new(share, None, u64::MAX), None);
        assert!(uncapped.iter().all(|&(w, _)| w >= ms(share) && w < ms(share) + slack), "3 together, no cap: {uncapped:?}");
        assert!(capped.iter().chain(&uncapped).all(|&(_, waited)| waited == Duration::ZERO), "no slots, no wait");
    }

    /// With one slot three searches run one after another, each its whole share at the wall's pace, the later
    /// ones waiting for the earlier: the third waits two shares and ends at three.
    #[test]
    fn with_one_slot_searches_together_run_one_after_another_each_its_whole_share() {
        let share = 300;
        let slack = ms(1_000);
        let runs = searches_together(3, Budget::new(share, Some(10_000), u64::MAX), Some(1));
        for (i, &(wall, waited)) in runs.iter().enumerate() {
            let i = i as u64;
            assert!(waited >= ms(share * i * 8 / 10) && waited < ms(share * i) + slack, "{runs:?}");
            assert!(wall >= ms(share * (i + 1) * 8 / 10) && wall < ms(share * (i + 1)) + slack, "{runs:?}");
        }
    }

    /// `n` searches asking `clock` for a slot in turn, each only once the one before holds its ticket, and each keeping
    /// its slot until `release` (shown the order they got one in so far) says so: that order, and each one's wait.
    fn holding_slots(
        clock: &ShareClock,
        budget: Budget,
        n: usize,
        release: impl Fn(&[usize]) -> bool + Sync,
    ) -> (Vec<usize>, Vec<Duration>) {
        let order = std::sync::Mutex::new(Vec::new());
        let waits = std::thread::scope(|s| {
            let mut runs = Vec::new();
            for i in 0..n {
                let (order, release) = (&order, &release);
                runs.push(s.spawn(move || {
                    let search = clock.enter(&budget);
                    order.lock().expect("the order").push(i);
                    while !release(&order.lock().expect("the order")) {
                        std::thread::sleep(ms(1));
                    }
                    search.waited()
                }));
                while clock.tickets() <= i as u64 {
                    std::thread::yield_now();
                }
            }
            runs.into_iter().map(|r| r.join().expect("a search")).collect::<Vec<_>>()
        });
        (order.into_inner().expect("the order"), waits)
    }

    #[test]
    fn searches_get_a_slot_in_the_order_they_asked_for_one() {
        let budget = Budget::new(5_000, Some(9_000), 1);
        let one = ShareClock::new();
        one.limit(std::num::NonZeroU32::new(1));
        let (order, waits) = holding_slots(&one, budget, 5, |_| one.tickets() == 5);
        assert_eq!(order, [0, 1, 2, 3, 4], "{waits:?}");
        let two = ShareClock::new();
        two.limit(std::num::NonZeroU32::new(2));
        let (_, waits) = holding_slots(&two, budget, 5, |_| two.tickets() == 5);
        assert!(waits[..2].iter().all(Duration::is_zero), "two slots free: {waits:?}");
        assert!(!waits[2..].iter().any(Duration::is_zero), "the rest wait for one: {waits:?}");
    }

    /// The first search keeps the only slot until the second has one: only its latest start can let the second in.
    #[test]
    fn a_search_that_waited_as_long_as_its_budget_allows_runs_beside_the_slots_taken() {
        let clock = ShareClock::new();
        clock.limit(std::num::NonZeroU32::new(1));
        let short = Budget::new(5_000, Some(1_500), 1);
        let (order, waits) = holding_slots(&clock, short, 2, |order| order.len() == 2);
        assert_eq!(order, [0, 1]);
        assert!(waits[0].is_zero() && waits[1] >= short.latest_start(), "let in at its latest start, 500 ms: {waits:?}");
    }

    #[test]
    fn blueprint_and_checkpoint_roundtrip() {
        let t = push_fold_trainer();
        t.run(2_000, &|_| {});
        let n_before = t.node_count();
        let iters_before = t.iterations();
        assert!(n_before > 0);

        let dir = std::env::temp_dir();
        let ckpt = dir.join("pluribus_test_ckpt.bin");
        let bp_path = dir.join("pluribus_test_bp.bin");
        let ckpt_s = ckpt.to_str().unwrap();
        let bp_s = bp_path.to_str().unwrap();

        t.save_checkpoint(ckpt_s).unwrap();
        let t2 = Trainer::load_checkpoint(ckpt_s, t.cfg.clone()).unwrap();
        assert_eq!(t2.node_count(), n_before);
        assert_eq!(t2.iterations(), iters_before);
        // Abstraction restored from the checkpoint, not from caller flags.
        assert_eq!(t2.abs.cfg.postflop_buckets, 6);
        assert_eq!(t2.abs.centroids, t.abs.centroids);
        // Resumed trainer can keep training.
        t2.run(500, &|_| {});
        assert_eq!(t2.iterations(), iters_before + 500);

        let bp = t.to_blueprint();
        assert_eq!(t.save_blueprint(bp_s).unwrap(), bp.strategies.len());
        let bp2 = Blueprint::load(bp_s).unwrap();
        assert_eq!(bp.strategies, bp2.strategies);
        assert_eq!(blueprint_from_checkpoint(ckpt_s, 2, false, bp_s).unwrap(), bp.strategies.len());
        let bp3 = Blueprint::load(bp_s).unwrap();
        assert_eq!((&bp3.strategies, bp3.iterations, bp3.num_players), (&bp.strategies, iters_before, 2));
        // the same blueprint as a mapped file loads to the same strategies, settings and centroids
        let mapped_s = format!("{bp_s}.mapped");
        bp3.save_mapped(&mapped_s).unwrap();
        let bp4 = Blueprint::load(&mapped_s).unwrap();
        assert_eq!((&bp4.strategies, bp4.iterations, bp4.num_players), (&bp3.strategies, bp3.iterations, 2));
        assert_eq!((bp4.abs_cfg.postflop_buckets, &bp4.centroids), (bp3.abs_cfg.postflop_buckets, &bp3.centroids));
        std::fs::remove_file(&mapped_s).unwrap();
        assert_eq!(bp2.num_players, 2);
        assert_eq!(bp2.abs_cfg.postflop_buckets, 6);
        assert_eq!(bp2.centroids, t.abs.centroids);
        // Strategies are normalized distributions.
        for (_, s) in bp2.strategies.iter().take(50) {
            let sum: f32 = s.iter().sum();
            assert!((sum - 1.0).abs() < 1e-3, "unnormalized strategy: {}", sum);
            assert!(s.iter().all(|&p| (0.0..=1.0).contains(&p)));
        }

        let _ = std::fs::remove_file(ckpt);
        let _ = std::fs::remove_file(bp_path);
    }

    #[test]
    fn a_strategy_discount_scales_every_sum_and_keeps_every_average() {
        let t = push_fold_trainer();
        t.run(2_000, &|_| {});
        let mut before = Vec::new();
        t.nodes.for_each(|key, _, strat| before.push((key.to_vec(), strat.to_vec())));
        t.discount_strategy(0.1);
        for (key, strat) in &before {
            let after = t.nodes.strat(key).unwrap();
            for (a, b) in after.iter().zip(strat) {
                assert!((a - 0.1 * b).abs() <= 1e-9 * b.abs().max(1.0), "{a} vs 0.1 x {b}");
            }
        }
    }

    #[test]
    fn rnr_traversals_against_the_model_build_the_traversers_average() {
        use crate::table::Baseline;
        let t = push_fold_trainer().with_rnr(Some(RnrCfg { model: Baseline::Caller, p: 1.0 }));
        t.run(5_000, &|_| {});
        let mut with_average = 0;
        t.nodes.for_each(|_, _, strat| with_average += usize::from(strat.iter().sum::<f64>() > 0.0));
        assert!(with_average > 0, "an all-model RNR run kept no average strategy");
        let aa = preflop_bucket([make_card(12, 0), make_card(12, 1)]);
        assert!(t.avg_strategy(aa, &[]).is_some(), "the root has no average after 5,000 model traversals");
    }

    #[test]
    fn parallel_training_smoke() {
        let t = push_fold_trainer();
        // Runs across rayon's default thread pool without panicking or deadlocking.
        t.run(10_000, &|_| {});
        assert_eq!(t.iterations(), 10_000);
        assert!(t.node_count() > 50);
    }
}
