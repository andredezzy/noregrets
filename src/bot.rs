//! Table policy: act from the trained blueprint, with an optional
//! time-budgeted online subgame resolve for postflop decisions
//! (`play --search`).
//!
//! The resolve samples hidden cards from Bayes-tracked ranges when a
//! RangeTracker is provided (uniformly otherwise). Flop subgames are
//! depth-limited to the end of the street with biased-continuation leaf
//! values; river spots with two live players use the exact range-vs-range
//! CFR+ solver in `river.rs`; everything else solves to the end of the hand
//! with MCCFR.

use crate::abstraction::{AbsAction, AbsConfig, Abstraction};
use crate::cfr::{sample_index, Blueprint, Budget, LeafCfg, Spine, TrainConfig, Trainer, SEARCHES};
use crate::engine::{Hand, Street};
use crate::search::RangeTracker;
use crate::table::RoundRoot;
use crate::valuenet::ValueNet;
use rand::rngs::SmallRng;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

/// Count of blueprint lookups that found an entry whose action-vector length
/// disagreed with the current menu. Nonzero means the blueprint was trained
/// with a different bet abstraction than this binary uses, so play silently
/// falls back to check/call and is badly degraded — surfaced loudly once.
static MENU_MISMATCHES: AtomicU64 = AtomicU64::new(0);
/// Blueprint lookups and unseen-infoset fallbacks (to check/call), per
/// street. Diagnostic for the probes: how much of a bound is a
/// best-responder farming spots the blueprint never visited.
static LOOKUPS: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static FALLBACKS: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// (lookups, unseen fallbacks) per street since process start.
pub fn fallback_stats() -> [(u64, u64); 4] {
    std::array::from_fn(|i| (LOOKUPS[i].load(Ordering::Relaxed), FALLBACKS[i].load(Ordering::Relaxed)))
}

/// Human-readable fallback summary, or None if nothing was looked up.
pub fn fallback_report() -> Option<String> {
    let st = fallback_stats();
    let total: u64 = st.iter().map(|x| x.0).sum();
    if total == 0 {
        return None;
    }
    let names = ["preflop", "flop", "turn", "river"];
    let parts: Vec<String> = st
        .iter()
        .zip(names)
        .filter(|(x, _)| x.0 > 0)
        .map(|(&(l, f), n)| format!("{n} {f}/{l} ({:.1}%)", 100.0 * f as f64 / l as f64))
        .collect();
    let f: u64 = st.iter().map(|x| x.1).sum();
    Some(format!(
        "unseen-infoset fallbacks to check/call: {f}/{total} ({:.1}%): {}",
        100.0 * f as f64 / total as f64,
        parts.join(", ")
    ))
}
static MENU_MISMATCH_WARNED: AtomicBool = AtomicBool::new(false);

/// How many stale-menu blueprint lookups have been seen this process.
pub fn menu_mismatch_count() -> u64 {
    MENU_MISMATCHES.load(Ordering::Relaxed)
}

fn note_menu_mismatch(stored: usize, menu: usize) {
    MENU_MISMATCHES.fetch_add(1, Ordering::Relaxed);
    if !MENU_MISMATCH_WARNED.swap(true, Ordering::Relaxed) {
        eprintln!(
            "warning: blueprint stores {stored}-action strategies but the current menu \
             has {menu} actions — this blueprint was trained with a different bet \
             abstraction. Play falls back to check/call and will be badly degraded. \
             Retrain the blueprint or run it with a matching binary."
        );
    }
}

/// Bet sizes used by the value-net flop solver (33%, 75%, 150% + all-in):
/// richer than the turn solver's data-generation menu, still small enough
/// to keep leaf-refresh network queries affordable.
const FLOP_MENU: [u8; 3] = [1, 3, 5];
/// Bet-size menu for exact turn resolves at the table (75% pot + all-in,
/// matching the value net's training menu): full menus put the turn+river
/// vector tree at tens of GB.
const TURN_MENU: [u8; 1] = [3];
/// Turn cards sampled per leaf refresh (of 49) — bounds net queries per
/// refresh at real-time budgets.
const FLOP_QUERY_TURNS: usize = 16;

pub struct Policy {
    pub blueprint: Arc<Blueprint>,
    pub abs: Arc<Abstraction>,
    /// Belief-state value net: enables ReBeL-style flop solving.
    pub value_net: Option<Arc<ValueNet>>,
    /// Finer card abstraction for the MCCFR subgame solver's own infosets
    /// (Pluribus: lossless on the current street). None = the
    /// blueprint's. Blueprint lookups (leaf rollouts, fallbacks) always
    /// use `abs`.
    pub search_abs: Option<Arc<Abstraction>>,
    /// River-only finer card abstraction (`Street::River`, exact per-board
    /// equity quantiles without touching flop/turn EMD centroids).
    pub river_search_abs: Option<Arc<Abstraction>>,
    /// Per-bucket-count cache for per-request `SearchParams::river_buckets`,
    /// preserving `abs.memo_bound()` and sharing `river_boards` across requests.
    river_abs_cache: Arc<std::sync::Mutex<std::collections::HashMap<u16, Arc<Abstraction>>>>,
}

#[derive(Debug, Clone, Copy)]
pub struct SearchParams {
    /// The MCCFR resolve's share of the wall time (`cfr::ShareClock`): alone,
    /// its wall time; beside other searches, the time it would have had the
    /// machine for. The exact solvers (river, turn, flop net) take it as wall
    /// time.
    pub time_ms: u64,
    /// The wall time an MCCFR resolve never passes, however many searches
    /// run beside it, counted from when it asks for a search slot (a resolve
    /// let in late still runs `cfr::Budget::min_run`). None caps it at
    /// `time_ms`: every resolve then stops at `time_ms` of wall time, as
    /// before the share clock.
    pub max_ms: Option<u64>,
    pub max_iters: u64,
    /// Model opponents as lambda-rational (logit QRE) instead of fully
    /// rational. None = solve toward equilibrium (default).
    pub qre_lambda: Option<f64>,
    /// Safe (gadget) river resolving: the opponent may take a blueprint
    /// safety value instead of entering the subgame, bounding how much
    /// resolving with wrong beliefs can be exploited.
    pub safe_resolve: bool,
    /// Metareasoning: probe with 1/8 of the budget and stop early when the
    /// hero's decision is already near-pure — trivial spots take
    /// milliseconds, the saved time is available to hard ones.
    pub adaptive: bool,
    /// Multiway MCCFR resolves are rooted at the start of the current
    /// betting round (Pluribus) rather than at the current decision.
    pub round_root: bool,
    /// Heads-up flops without a value net run the MCCFR resolve (as Pluribus
    /// searched every postflop decision) instead of acting from the blueprint.
    pub flop_resolve: bool,
    /// Heads-up flops the blueprint holds no strategy for run the MCCFR
    /// resolve instead of acting from the blueprint, to the end of the hand:
    /// past a spot it never trained, the blueprint has no strategy for the
    /// depth-limit leaves to roll out. Its other heads-up flops stay with it
    /// (unless `flop_resolve`).
    pub unseen_flop_resolve: bool,
    /// Restricted Nash response inside the resolve: in this share of its
    /// traversals the hero traverses against opponents playing the Brasa
    /// model (`brasa::action`); the rest are ordinary self-play. None =
    /// solve toward equilibrium. The heads-up vector solvers and the flop
    /// value net solve equilibria, so this mode sends those spots to the
    /// MCCFR resolve (heads-up flops to the blueprint, unless
    /// `flop_resolve`), rooted at the decision.
    pub model_p: Option<f64>,
    /// The MCCFR resolve's own bet menu (None = the blueprint's), over the
    /// blueprint's buckets: `MenuShape::PluribusOverbet` lets it bet 1.5 and
    /// 3 pots first-in where the blueprint knows only half a pot, a pot and
    /// all-in. Its depth-limit rollouts map those bets onto the blueprint's.
    pub menu: Option<crate::abstraction::MenuShape>,
    /// Play the MCCFR resolve's final iteration at the root rather than its average strategy, as Pluribus did:
    /// "Playing according to the final iteration helps Pluribus avoid poor actions that are not completely eliminated
    /// in CFR's weighted average strategy" (Brown & Sandholm 2019, supplement). The average stays the fallback when
    /// no root regret is positive. Off = the average.
    pub final_iteration: bool,
    /// How the MCCFR resolve keeps its regrets: CFR+ by default.
    pub regrets: Regrets,
    /// The Brasa model the search's opponents play in its model share (`model_p`): None the one in play
    /// (`brasa::model`), else this one, a server's second model that a request names.
    pub brasa: Option<&'static crate::brasa::Model>,
    /// River-only finer bucket count (`1..=255`) for MCCFR river resolves (`Street::River` only; flop and turn
    /// keep `Policy::abs` with its potential-aware EMD centroids untouched). None uses `Policy::river_search_abs`
    /// or the blueprint's buckets.
    pub river_buckets: Option<u16>,
}

/// How an MCCFR resolve keeps its regrets. Floored at zero (CFR+), an action that loses in almost every sample regains
/// a share from each sample that favours it: a shove into several opponents revives whenever all of them fold in a
/// sampled deal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Regrets {
    /// CFR+: every regret floored at zero.
    #[default]
    Plus,
    /// CFR+ but at the root, whose regrets keep their negatives: the decision played is the one freed of the floor.
    NegativeAtRoot,
    /// Linear CFR, as Pluribus searched: every regret keeps its negatives.
    Negative,
    /// Discounted CFR (`cfr::Dcfr::PAPER`), one iteration per batch of 1,024 traversals.
    Discounted,
}

/// Which part of the search routing produced a distribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchSource {
    /// No solver claimed the spot: the blueprint (with its check/call
    /// default on unseen infosets).
    Blueprint,
    River,
    Turn,
    FlopNet,
    Resolve,
}

/// What a resolve did for one decision, measured rather than budgeted: under a
/// shared CPU the same time budget buys fewer traversals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SearchWork {
    /// Traversals the resolve whose strategy answered ran.
    pub iterations: u64,
    /// Wall time spent resolving the decision, in ms: a round-rooted resolve
    /// that missed the hero's infoset counts too, and so does a wait for a
    /// search slot.
    pub ms: u64,
    /// The part of `ms` spent waiting for a search slot (`cfr::ShareClock`).
    pub wait_ms: u64,
}

/// A search's action distribution, the routing that produced it, and, for an
/// MCCFR resolve, its work; `work` is None for the blueprint and for the
/// exact solvers (river, turn, flop net).
#[derive(Clone, Debug)]
pub struct SearchDist {
    pub acts: Vec<AbsAction>,
    pub probs: Vec<f64>,
    pub source: SearchSource,
    pub work: Option<SearchWork>,
}

impl Default for SearchParams {
    fn default() -> Self {
        SearchParams {
            time_ms: 2_000,
            max_ms: None,
            max_iters: 2_000_000,
            qre_lambda: None,
            safe_resolve: false,
            adaptive: false,
            round_root: true,
            flop_resolve: false,
            unseen_flop_resolve: false,
            model_p: None,
            menu: None,
            final_iteration: false,
            regrets: Regrets::Plus,
            brasa: None,
            river_buckets: None,
        }
    }
}

/// Early-exit purity threshold for adaptive search.
const ADAPTIVE_PURITY: f64 = 0.97;

/// Per-hand search state for continual resolving: the most recent exact
/// turn resolve's carry (opponent CFVs at river entries) plus where in the
/// action history that resolve was rooted. Reset every hand.
#[derive(Default)]
pub struct SearchSession {
    pub carry: Option<crate::turn::TurnCarry>,
    pub root_hist_len: usize,
}

impl SearchSession {
    pub fn new() -> SearchSession {
        SearchSession::default()
    }

    /// Carried gadget alternatives for a river resolve at `h` given the
    /// full table history: valid when the turn line since the resolve is on
    /// the solve's tree. River actions after the street separator do not
    /// invalidate the carry — the entry CFVs are the opponent's constraint
    /// values, and continual resolving keeps those fixed across the
    /// opponent's own actions (the gadget offers "opt out at river entry"),
    /// so villain-led rivers use them too instead of rollout estimates.
    fn river_alt(&self, h: &Hand, hist: &[u8]) -> Option<Vec<f64>> {
        let carry = self.carry.as_ref()?;
        let suffix = hist.get(self.root_hist_len..)?;
        let mut parts = suffix.split(|&t| t == crate::abstraction::TOKEN_STREET_SEP);
        let line = parts.next()?;
        // Exactly one separator: the turn→river transition.
        parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        carry.alt_for(line, *h.board().get(4)?)
    }
}

impl Policy {
    pub fn new(blueprint: Blueprint, abs: Arc<Abstraction>) -> Self {
        Policy {
            blueprint: Arc::new(blueprint),
            abs,
            value_net: None,
            search_abs: None,
            river_search_abs: None,
            river_abs_cache: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
        }
    }

    /// Build a bounded abstraction for `buckets` postflop buckets inheriting `self.abs.memo_bound()`.
    fn build_search_abs(&self, buckets: u16, cache_cap: usize) -> Arc<Abstraction> {
        assert!(
            (1..=255).contains(&buckets),
            "search buckets must be in 1..=255 (8-bit postflop card bucket encoding), got {buckets}"
        );
        let mut abs = Abstraction::new(AbsConfig {
            postflop_buckets: buckets,
            cache_cap,
            ..self.abs.cfg.clone()
        });
        if let Some(bound) = self.abs.memo_bound() {
            abs = abs.with_memo_bound(bound);
        }
        Arc::new(abs)
    }

    /// Solve multiway subgames over `buckets` postflop card buckets
    /// (equity quantiles; exact per-board on the river) instead of the
    /// blueprint's, inheriting `self.abs.memo_bound()`.
    ///
    /// Note: flop and turn centroids are NOT present on the new abstraction,
    /// so enabling this on flop/turn falls back to raw `equity_vs_random`.
    /// Prefer [`Self::with_river_search_buckets`] for river-only finer buckets
    /// while keeping potential-aware EMD centroids on flop and turn.
    pub fn with_search_buckets(mut self, buckets: Option<u16>) -> Self {
        self.search_abs = buckets.map(|b| self.build_search_abs(b, 4_000_000));
        self
    }

    /// Solve river MCCFR subgames (`Street::River` only) over `buckets` (`1..=255`)
    /// exact per-board strength quantile buckets, inheriting `self.abs.memo_bound()`.
    /// Flop and turn resolves stay on `self.abs`, preserving potential-aware EMD centroids.
    pub fn with_river_search_buckets(mut self, buckets: Option<u16>) -> Self {
        self.river_search_abs = buckets.map(|b| self.river_abstraction(b));
        self
    }

    /// Cached river-only abstraction for `buckets` (`1..=255`), inheriting `self.abs.memo_bound()`.
    pub fn river_abstraction(&self, buckets: u16) -> Arc<Abstraction> {
        assert!(
            (1..=255).contains(&buckets),
            "river_buckets must be in 1..=255 (8-bit postflop card bucket encoding), got {buckets}"
        );
        if buckets == self.abs.cfg.postflop_buckets {
            return self.abs.clone();
        }
        let mut cache = self.river_abs_cache.lock().expect("river_abs_cache lock");
        cache
            .entry(buckets)
            .or_insert_with(|| self.build_search_abs(buckets, 0))
            .clone()
    }

    pub fn with_value_net(mut self, net: Option<Arc<ValueNet>>) -> Self {
        self.value_net = net;
        self
    }

    /// Cheap clone (shared Arcs) with the value net removed — for paired
    /// with-net vs without-net comparisons.
    pub fn clone_without_net(&self) -> Policy {
        Policy {
            blueprint: self.blueprint.clone(),
            abs: self.abs.clone(),
            value_net: None,
            search_abs: self.search_abs.clone(),
            river_search_abs: self.river_search_abs.clone(),
            river_abs_cache: self.river_abs_cache.clone(),
        }
    }

    /// The blueprint's full action distribution at the current infoset —
    /// exactly what `act_blueprint` samples from, including its check/call
    /// fallback on unseen or mismatched infosets.
    pub fn blueprint_dist(&self, h: &Hand, hist: &[u8], rng: &mut SmallRng) -> (Vec<AbsAction>, Vec<f64>) {
        let p = h.to_act();
        let acts = self.abs.abstract_actions(h);
        let bucket = self.abs.key_bucket(h, h.hole(p), rng);
        let street = h.street() as usize;
        LOOKUPS[street].fetch_add(1, Ordering::Relaxed);
        if let Some(s) = self.blueprint.get(bucket, hist) {
            if s.len() == acts.len() {
                let probs: Vec<f64> = s.iter().map(|&x| x as f64).collect();
                let total: f64 = probs.iter().sum();
                if total > 0.0 {
                    let norm: Vec<f64> = probs.iter().map(|x| x / total).collect();
                    return (acts, norm);
                }
            } else {
                // Found the infoset but the stored menu differs: a bet-menu
                // drift between training and this binary, not an unseen spot.
                note_menu_mismatch(s.len(), acts.len());
            }
        }
        FALLBACKS[street].fetch_add(1, Ordering::Relaxed);
        let mut probs = vec![0.0; acts.len()];
        let call = acts
            .iter()
            .position(|&a| a == AbsAction::CheckCall)
            .expect("check/call is always legal");
        probs[call] = 1.0;
        (acts, probs)
    }

    /// Whether the blueprint holds a strategy for the player to act on
    /// `shadow` at `hist`, whatever its menu.
    fn blueprint_holds(&self, shadow: &Hand, hist: &[u8], rng: &mut SmallRng) -> bool {
        let bucket = self.abs.key_bucket(shadow, shadow.hole(shadow.to_act()), rng);
        self.blueprint.get(bucket, hist).is_some()
    }

    /// Pick an abstract action for the player to act on `h` from the
    /// blueprint. `hist` is the abstract action history (tokens).
    /// Falls back to check/call on infosets the blueprint never visited or
    /// whose action menu no longer matches.
    pub fn act_blueprint(&self, h: &Hand, hist: &[u8], rng: &mut SmallRng) -> AbsAction {
        let (acts, probs) = self.blueprint_dist(h, hist, rng);
        acts[sample_index(&probs, rng)]
    }

    /// Resolve the current subgame with MCCFR for a time/iteration budget and
    /// act from the resolved strategy; falls back to the blueprint.
    /// Preflop always plays the blueprint (as Pluribus did). With a
    /// RangeTracker, opponents' hidden cards are sampled from their tracked
    /// ranges; flop subgames are depth-limited to the end of the street with
    /// biased-continuation leaf values.
    ///
    /// Subgames are rooted at `real` — the true table state — so an
    /// opponent's off-tree bet is re-solved at its actual size (nested
    /// re-solving) instead of being priced at the nearest abstract size.
    /// `shadow` (the on-tree mirror) is used only for blueprint infoset
    /// lookups; pass the same hand twice when they cannot diverge.
    pub fn act_with_search(
        &self,
        real: &Hand,
        shadow: &Hand,
        hist: &[u8],
        params: SearchParams,
        train_cfg: &TrainConfig,
        tracker: Option<&RangeTracker>,
        session: Option<&mut SearchSession>,
        round: Option<&RoundRoot>,
        rng: &mut SmallRng,
    ) -> AbsAction {
        let (acts, probs) =
            self.search_dist(real, shadow, hist, params, train_cfg, tracker, session, round, rng);
        acts[sample_index(&probs, rng)]
    }

    /// The full action distribution the search would act from — the routing
    /// behind `act_with_search`, exposed for distillation (the resolved
    /// distribution is the teacher signal, not just a sampled action).
    /// Falls back to the blueprint distribution when no solver claims the
    /// spot.
    pub fn search_dist(
        &self,
        real: &Hand,
        shadow: &Hand,
        hist: &[u8],
        params: SearchParams,
        train_cfg: &TrainConfig,
        tracker: Option<&RangeTracker>,
        session: Option<&mut SearchSession>,
        round: Option<&RoundRoot>,
        rng: &mut SmallRng,
    ) -> (Vec<AbsAction>, Vec<f64>) {
        let (acts, probs, _) = self.search_dist_sourced(
            real, shadow, hist, params, train_cfg, tracker, session, round, rng,
        );
        (acts, probs)
    }

    /// `search_dist`, also naming the part of the routing that answered, so
    /// a caller can tell a solved spot from the blueprint fallback.
    pub fn search_dist_sourced(
        &self,
        real: &Hand,
        shadow: &Hand,
        hist: &[u8],
        params: SearchParams,
        train_cfg: &TrainConfig,
        tracker: Option<&RangeTracker>,
        session: Option<&mut SearchSession>,
        round: Option<&RoundRoot>,
        rng: &mut SmallRng,
    ) -> (Vec<AbsAction>, Vec<f64>, SearchSource) {
        let d = self.search_dist_measured(
            real, shadow, hist, params, train_cfg, tracker, session, round, rng,
        );
        (d.acts, d.probs, d.source)
    }

    /// `search_dist_sourced`, with the resolve's measured work: how many
    /// traversals the resolve that answered ran and how long resolving took.
    /// The distribution is the same; only the measurement is added.
    pub fn search_dist_measured(
        &self,
        real: &Hand,
        shadow: &Hand,
        hist: &[u8],
        params: SearchParams,
        train_cfg: &TrainConfig,
        tracker: Option<&RangeTracker>,
        mut session: Option<&mut SearchSession>,
        round: Option<&RoundRoot>,
        rng: &mut SmallRng,
    ) -> SearchDist {
        let solved = |acts, probs, source| SearchDist { acts, probs, source, work: None };
        let blueprint = |rng: &mut SmallRng| {
            let (a, p) = self.blueprint_dist(shadow, hist, rng);
            solved(a, p, SearchSource::Blueprint)
        };
        if real.street() == Street::Preflop {
            return blueprint(rng);
        }
        let model = params.model_p.is_some();
        // River spots with two live players: exact range-vs-range CFR+
        // (river.rs) instead of sampled MCCFR.
        if real.street() == Street::River && real.live_count() == 2 && !model {
            if let Some(tr) = tracker {
                let sess = session.as_deref();
                if let Some((a, p)) = self.river_dist(real, hist, tr, params, sess, rng) {
                    return solved(a, p, SearchSource::River);
                }
            }
        }
        // Turn spots with two live players: exact turn+river vector solve
        // (slim bet menu), optionally inside the safety gadget. The solve's
        // river-entry CFVs are carried in the session for the river
        // resolve's gadget (continual resolving).
        if real.street() == Street::Turn && real.live_count() == 2 && !model {
            if let Some(tr) = tracker {
                let sess = session.as_deref_mut();
                if let Some((a, p)) = self.turn_dist(real, hist, tr, params, sess, rng) {
                    return solved(a, p, SearchSource::Turn);
                }
            }
        }
        // Flop spots with two live players and a value net: ReBeL-style
        // depth-limited vector solving with learned leaf values.
        let mut unseen = false;
        if real.street() == Street::Flop && real.live_count() == 2 {
            // The net's leaf values are equilibrium values: no use against the model.
            if let (Some(tr), Some(net), false) = (tracker, &self.value_net, model) {
                if let Some((a, p)) = self.flop_net_dist(real, tr, net, params, rng) {
                    return solved(a, p, SearchSource::FlopNet);
                }
            }
            // Without a net, a table-budget MCCFR resolve is worse than the
            // blueprint here (measured: ≈0 in self-play; vs Slumbot it got
            // 200bb in at ~18% equity on 51 flops in 10k hands). The exact
            // turn/river solvers take over on later streets.
            unseen = params.unseen_flop_resolve && !self.blueprint_holds(shadow, hist, rng);
            if !params.flop_resolve && !unseen {
                return blueprint(rng);
            }
        }
        let leaf = || {
            (real.street() == Street::Flop && !unseen).then(|| LeafCfg {
                blueprint: self.blueprint.clone(),
                abs: self.abs.clone(),
                limit: Street::Flop,
                root: None,
            })
        };
        let sabs = if real.street() == Street::River {
            if let Some(b) = params.river_buckets {
                self.river_abstraction(b)
            } else {
                self.river_search_abs
                    .clone()
                    .or_else(|| self.search_abs.clone())
                    .unwrap_or_else(|| self.abs.clone())
            }
        } else {
            self.search_abs.clone().unwrap_or_else(|| self.abs.clone())
        };
        let sabs = match params.menu {
            Some(menu) if menu != sabs.cfg.menu => Arc::new(sabs.with_menu(menu)),
            _ => sabs,
        };
        let p = real.to_act();
        // Round-start rooting: solve from the start of this betting round
        // with the actions taken so far as the spine (see cfr::Spine).
        // Against the model, the opponents' actions on the spine are never theirs to sample, and
        // the hero's infoset would rarely be reached: the model mode roots at the decision.
        let round = round.filter(|r| {
            params.round_root
                && !model
                && !r.actions.is_empty()
                && r.real.street() == real.street()
                && r.hist_len + r.actions.len() == hist.len()
        });
        let bucket = sabs.key_bucket(real, real.hole(p), rng);
        let strategy_at = |solver: &crate::cfr::Trainer| {
            let avg = solver.avg_strategy(bucket, hist)?;
            let s = if params.final_iteration {
                let last = solver.current_strategy(bucket, hist);
                if std::env::var("NOREGRETS_SEARCH_TRACE").is_ok_and(|v| v == "1") {
                    let tv = last.as_ref().map_or(f64::NAN, |l| 0.5 * l.iter().zip(&avg).map(|(a, b)| (a - b).abs()).sum::<f64>());
                    eprintln!("[search] root after {} iterations: average {avg:.3?}, final {last:.3?}, total variation {tv:.3}", solver.iterations());
                }
                last.unwrap_or(avg)
            } else {
                avg
            };
            let acts = solver.abs.abstract_actions(real);
            (s.len() == acts.len()).then_some((acts, s))
        };
        let started = std::time::Instant::now();
        let in_ms = |d: std::time::Duration| u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
        let resolved = |acts, probs, solver: &crate::cfr::Trainer, waited| SearchDist {
            acts,
            probs,
            source: SearchSource::Resolve,
            work: Some(SearchWork {
                iterations: solver.iterations(),
                ms: in_ms(started.elapsed()),
                wait_ms: in_ms(waited),
            }),
        };
        let mut waited = std::time::Duration::ZERO;
        if let Some(r) = round {
            let spine = Spine {
                hero: p,
                base_len: r.hist_len,
                steps: r.actions.clone(),
                tokens: hist[r.hist_len..].to_vec(),
            };
            let start = tracker.map(|t| t.at_round_start());
            let (solver, wait) = resolve_subgame(
                sabs.clone(),
                train_cfg,
                &r.real,
                &hist[..r.hist_len],
                params,
                start.as_ref(),
                leaf(),
                Some(spine),
            );
            waited += wait;
            if let Some((acts, s)) = strategy_at(&solver) {
                return resolved(acts, s, &solver, waited);
            }
        }
        // A round-rooted resolve samples the whole round and can miss the
        // hero's infoset (a 3-way flop facing a shove, live): rooted at the
        // decision itself, every hero iteration passes through it.
        let (solver, wait) = resolve_subgame(sabs, train_cfg, real, hist, params, tracker, leaf(), None);
        if let Some((acts, s)) = strategy_at(&solver) {
            return resolved(acts, s, &solver, waited + wait);
        }
        blueprint(rng)
    }

    /// Depth-limited flop resolve over both players' tracked ranges with
    /// value-net leaves. None when the spot doesn't qualify or the hero's
    /// combo got no strategy weight (caller falls back to MCCFR search).
    fn flop_net_dist(
        &self,
        h: &Hand,
        tracker: &RangeTracker,
        net: &Arc<ValueNet>,
        params: SearchParams,
        _rng: &mut SmallRng,
    ) -> Option<(Vec<AbsAction>, Vec<f64>)> {
        let hero = h.to_act();
        let villain = (0..h.num_players()).find(|&p| p != hero && !h.folded(p))?;
        let net_ref: &ValueNet = net;
        let mut solver = crate::flop::FlopSolver::build_sampled(
            h,
            &self.abs,
            [tracker.seat_weights(hero), tracker.seat_weights(villain)],
            &FLOP_MENU,
            net_ref,
            25,
            FLOP_QUERY_TURNS,
        )?;
        if params.adaptive {
            solver.solve_adaptive(10_000, params.time_ms, h.hole(hero), ADAPTIVE_PURITY);
        } else {
            solver.solve(10_000, params.time_ms);
        }
        Some(solver.root_strategy(h.hole(hero))?)
    }

    /// Exact turn+river resolve over both players' tracked ranges (vector
    /// CFR+ with the slim `TURN_MENU`, so the tree stays table-budget
    /// sized). With `safe_resolve`, runs inside the Burch gadget using
    /// rollout-estimated safety values. None when the spot doesn't qualify
    /// (caller falls back to sampled MCCFR).
    fn turn_dist(
        &self,
        h: &Hand,
        hist: &[u8],
        tracker: &RangeTracker,
        params: SearchParams,
        session: Option<&mut SearchSession>,
        rng: &mut SmallRng,
    ) -> Option<(Vec<AbsAction>, Vec<f64>)> {
        let hero = h.to_act();
        let villain = (0..h.num_players()).find(|&p| p != hero && !h.folded(p))?;
        let mut solver = crate::turn::TurnSolver::build(
            h,
            &self.abs,
            [tracker.seat_weights(hero), tracker.seat_weights(villain)],
            &TURN_MENU,
        )?;
        if params.safe_resolve {
            let alt = self.estimate_alt(h, hist, tracker, villain, rng);
            solver = solver.with_gadget(alt);
        }
        solver.solve(200, params.time_ms);
        let dist = solver.root_strategy(h.hole(hero))?;
        if let Some(sess) = session {
            sess.carry = Some(solver.extract_carry());
            sess.root_hist_len = hist.len();
        }
        Some(dist)
    }

    /// Exact river resolve over both players' tracked ranges. None when the
    /// spot doesn't qualify or the hero's combo got no strategy weight, in
    /// which case the caller falls back to sampled MCCFR. With
    /// `safe_resolve`, the solve runs the Burch resolving gadget using
    /// rollout-estimated blueprint safety values for the opponent.
    fn river_dist(
        &self,
        h: &Hand,
        hist: &[u8],
        tracker: &RangeTracker,
        params: SearchParams,
        session: Option<&SearchSession>,
        rng: &mut SmallRng,
    ) -> Option<(Vec<AbsAction>, Vec<f64>)> {
        let hero = h.to_act();
        let villain = (0..h.num_players()).find(|&p| p != hero && !h.folded(p))?;
        let mut solver = crate::river::RiverSolver::build(
            h,
            &self.abs,
            [tracker.seat_weights(hero), tracker.seat_weights(villain)],
        )?;
        if params.safe_resolve {
            // Continual resolving: prefer the turn resolve's carried CFVs
            // as the gadget alternatives; fall back to rollout estimates
            // when the line left the carry's tree.
            let alt = session
                .and_then(|s| s.river_alt(h, hist))
                .unwrap_or_else(|| self.estimate_alt(h, hist, tracker, villain, rng));
            solver = solver.with_gadget(alt);
        }
        if params.adaptive {
            solver.solve_adaptive(
                10_000,
                params.time_ms,
                params.qre_lambda,
                h.hole(hero),
                ADAPTIVE_PURITY,
            );
        } else {
            solver.solve(10_000, params.time_ms, params.qre_lambda);
        }
        Some(solver.root_strategy(h.hole(hero))?)
    }

    /// Rollout-estimated safety values for the opponent: for each of its
    /// combos, the mean utility of blueprint-vs-blueprint playouts from this
    /// state with the opponent pinned to that combo and everyone else drawn
    /// from the tracked ranges — an estimate of what the combo was worth
    /// before we replaced the blueprint with a resolved strategy.
    /// Street-agnostic: rollouts run from `h` to the end of the hand.
    fn estimate_alt(
        &self,
        h: &Hand,
        hist: &[u8],
        tracker: &RangeTracker,
        villain: usize,
        rng: &mut SmallRng,
    ) -> Vec<f64> {
        use rayon::prelude::*;
        const ROLLOUTS: usize = 6;
        let combos = crate::search::all_combos();
        let base_seed: u64 = rand::Rng::random(rng);
        let board = h.board().to_vec();

        (0..crate::search::NUM_COMBOS)
            .into_par_iter()
            .map(|ci| {
                let c = combos[ci];
                if board.contains(&c[0]) || board.contains(&c[1]) {
                    return 0.0;
                }
                let mut rng = <SmallRng as rand::SeedableRng>::seed_from_u64(
                    base_seed ^ (ci as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                );
                let mut sum = 0.0;
                for _ in 0..ROLLOUTS {
                    let mut sim = h.clone();
                    // Sample everyone from the tracker, then pin the villain
                    // (rejecting samples that collide with the pinned combo).
                    let mut want = tracker.sample_holes(&sim, &mut rng);
                    for _ in 0..10 {
                        let clash = want
                            .iter()
                            .enumerate()
                            .any(|(p, w)| {
                                p != villain
                                    && w.is_some_and(|w| {
                                        w.contains(&c[0]) || w.contains(&c[1])
                                    })
                            });
                        if !clash {
                            break;
                        }
                        want = tracker.sample_holes(&sim, &mut rng);
                    }
                    want[villain] = Some(c);
                    let clash = want.iter().enumerate().any(|(p, w)| {
                        p != villain
                            && w.is_some_and(|w| w.contains(&c[0]) || w.contains(&c[1]))
                    });
                    if clash {
                        for (p, w) in want.iter_mut().enumerate() {
                            if p != villain {
                                *w = None; // uniform fallback
                            }
                        }
                    }
                    sim.resample_hidden_with(&want, &mut rng);

                    let mut hist2 = hist.to_vec();
                    let mut guard = 0;
                    while !sim.is_terminal() {
                        guard += 1;
                        debug_assert!(guard < 100, "alt rollout did not terminate");
                        if guard >= 100 {
                            break;
                        }
                        let a = self.act_blueprint(&sim, &hist2, &mut rng);
                        let street_before = sim.street();
                        sim.apply(self.abs.concrete(&sim, a));
                        hist2.push(a.token());
                        if !sim.is_terminal() && sim.street() != street_before {
                            hist2.push(crate::abstraction::TOKEN_STREET_SEP);
                        }
                    }
                    if sim.is_terminal() {
                        sum += sim.utilities()[villain] as f64;
                    }
                }
                sum / ROLLOUTS as f64
            })
            .collect()
    }
}

/// Build a fresh subgame solver rooted at `root` (hidden cards get resampled
/// every traversal — from tracked ranges when a tracker is given) and train
/// it for the given budget, and how long it waited for a search slot. The
/// abstraction is shared with the caller so equity/bucket caches persist
/// across decisions.
pub fn resolve_subgame(
    abs: Arc<Abstraction>,
    train_cfg: &TrainConfig,
    root: &Hand,
    root_hist: &[u8],
    params: SearchParams,
    tracker: Option<&RangeTracker>,
    leaf: Option<LeafCfg>,
    spine: Option<Spine>,
) -> (Trainer, std::time::Duration) {
    let rnr = params.model_p.map(|p| crate::cfr::RnrCfg {
        model: params.brasa.map_or(crate::table::Baseline::Brasa, crate::table::Baseline::BrasaBy),
        p,
    });
    let leaf = leaf.map(|l| LeafCfg {
        root: Some((root.clone(), root_hist.len())),
        ..l
    });
    let budget = Budget::new(params.time_ms, params.max_ms, params.max_iters);
    let t = Trainer::new(abs, train_cfg.clone())
        .with_leaf(leaf)
        .with_plus(matches!(params.regrets, Regrets::Plus | Regrets::NegativeAtRoot))
        .with_negative_root((params.regrets == Regrets::NegativeAtRoot).then_some(root_hist.len()))
        .with_dcfr((params.regrets == Regrets::Discounted).then_some(crate::cfr::Dcfr::PAPER))
        .with_qre(params.qre_lambda)
        .with_spine(spine)
        .with_rnr(rnr);
    let waited = match tracker {
        Some(tr) => {
            let sampler = move |h: &mut Hand, rng: &mut SmallRng| {
                let holes = tr.sample_holes(h, rng);
                h.resample_hidden_with(&holes, rng);
            };
            t.run_subgame(root, root_hist, budget, &SEARCHES, Some(&sampler))
        }
        None => t.run_subgame(root, root_hist, budget, &SEARCHES, None),
    };
    (t, waited)
}

// ---------------------------------------------------------------------------
// Tests (written first, TDD)
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use crate::abstraction::AbsConfig;
    use crate::cards::{fresh_deck, parse_cards};
    use crate::cfr::make_key;
    use crate::engine::{HandConfig, PlayerAction};
    use rand::SeedableRng;
    use std::collections::HashMap;

    fn abs_small() -> Abstraction {
        Abstraction::new(AbsConfig {
            postflop_buckets: 6,
            equity_rollouts: 50,
            cache_cap: 100_000,
            ..AbsConfig::default()
        })
    }

    #[test]
    fn policy_follows_blueprint_when_available() {
        let abs = abs_small();
        let h = Hand::new(&HandConfig::default(), 0, fresh_deck());
        let acts = abs.abstract_actions(&h);
        let bucket = crate::abstraction::preflop_bucket(h.hole(3));

        // Blueprint that always folds at this exact infoset.
        let mut strategies = crate::cfr::StrategyMap::default();
        let mut probs = vec![0.0f32; acts.len()];
        probs[0] = 1.0; // Fold is always first when facing a bet
        strategies.insert(&make_key(bucket, &[]), &probs);
        let bp = Blueprint {
            strategies,
            iterations: 1,
            num_players: 6,
            abs_cfg: AbsConfig::default(),
            centroids: None,
        };

        let policy = Policy::new(bp, Arc::new(abs));
        let mut rng = SmallRng::seed_from_u64(1);
        for _ in 0..20 {
            assert_eq!(policy.act_blueprint(&h, &[], &mut rng), AbsAction::Fold);
        }
    }

    /// A blueprint whose stored strategy length no longer matches the
    /// current action menu (e.g. loaded under a binary with a different bet
    /// abstraction) must register the mismatch, not silently degrade to a
    /// calling station. The count distinguishes this from a genuinely
    /// unseen infoset (which legitimately falls back to check/call).
    #[test]
    fn stale_menu_blueprint_is_flagged_not_silently_degraded() {
        let abs = abs_small();
        let h = Hand::new(&HandConfig::default(), 0, fresh_deck());
        let acts = abs.abstract_actions(&h);
        let bucket = crate::abstraction::preflop_bucket(h.hole(3));

        // Stored strategy has one FEWER action than the current menu — the
        // signature of a blueprint trained with a narrower bet menu.
        let mut strategies = crate::cfr::StrategyMap::default();
        strategies.insert(&make_key(bucket, &[]), &vec![0.5f32; acts.len() - 1]);
        let bp = Blueprint {
            strategies,
            iterations: 1,
            num_players: 6,
            abs_cfg: AbsConfig::default(),
            centroids: None,
        };
        let policy = Policy::new(bp, Arc::new(abs));
        let mut rng = SmallRng::seed_from_u64(1);

        let before = super::menu_mismatch_count();
        // It still returns a legal action (check/call fallback)...
        assert_eq!(policy.act_blueprint(&h, &[], &mut rng), AbsAction::CheckCall);
        // ...but the mismatch is recorded rather than swallowed.
        assert!(
            super::menu_mismatch_count() > before,
            "a length-mismatched stored strategy must be counted"
        );
    }

    #[test]
    fn policy_falls_back_to_checkcall_when_unseen() {
        let abs = abs_small();
        let h = Hand::new(&HandConfig::default(), 0, fresh_deck());
        let bp = Blueprint {
            strategies: Default::default(),
            iterations: 0,
            num_players: 6,
            abs_cfg: AbsConfig::default(),
            centroids: None,
        };
        let policy = Policy::new(bp, Arc::new(abs));
        let mut rng = SmallRng::seed_from_u64(1);
        assert_eq!(
            policy.act_blueprint(&h, &[], &mut rng),
            AbsAction::CheckCall
        );
    }

    /// Subgame resolving on a rigged river: hero holds the nuts facing an
    /// all-in. The resolved strategy must call nearly always.
    #[test]
    fn search_calls_the_nuts_on_the_river() {
        // Heads-up. p0 (button/SB) has a royal flush by the river.
        let front = parse_cards("As Ks 2c 7d Qs Js Ts 3h 4d").unwrap();
        let mut deck = fresh_deck();
        let mut used = [false; 52];
        for (i, &c) in front.iter().enumerate() {
            deck[i] = c;
            used[c as usize] = true;
        }
        let mut idx = front.len();
        for c in 0..52u8 {
            if !used[c as usize] {
                deck[idx] = c;
                idx += 1;
            }
        }

        let hand_cfg = HandConfig {
            num_players: 2,
            stack: 2_000,
            sb: 50,
            bb: 100,
        };
        let mut h = Hand::new(&hand_cfg, 0, deck);
        let abs = abs_small();
        let mut hist: Vec<u8> = Vec::new();

        // p0 calls, p1 checks -> flop; checks to the river; p1 shoves.
        let do_act = |h: &mut Hand, hist: &mut Vec<u8>, a: AbsAction, abs: &Abstraction| {
            let street_before = h.street();
            h.apply(abs.concrete(h, a));
            hist.push(a.token());
            if !h.is_terminal() && h.street() != street_before {
                hist.push(crate::abstraction::TOKEN_STREET_SEP);
            }
        };
        do_act(&mut h, &mut hist, AbsAction::CheckCall, &abs); // p0 limps
        do_act(&mut h, &mut hist, AbsAction::CheckCall, &abs); // p1 checks
        for _ in 0..2 {
            do_act(&mut h, &mut hist, AbsAction::CheckCall, &abs); // p1 checks
            do_act(&mut h, &mut hist, AbsAction::CheckCall, &abs); // p0 checks
        }
        assert_eq!(h.street(), crate::engine::Street::River);
        assert_eq!(h.to_act(), 1);
        do_act(&mut h, &mut hist, AbsAction::AllIn, &abs); // p1 shoves
        assert_eq!(h.to_act(), 0);
        assert!(!h.is_terminal());

        let train_cfg = TrainConfig {
            hand: hand_cfg,
            prune_after: u64::MAX,
            ..TrainConfig::default()
        };
        let (solver, _) = resolve_subgame(
            Arc::new(Abstraction::new(AbsConfig {
                postflop_buckets: 6,
                equity_rollouts: 50,
                cache_cap: 100_000,
                ..AbsConfig::default()
            })),
            &train_cfg,
            &h,
            &hist,
            SearchParams {
                time_ms: 60_000, // generous: survives CPU contention in CI
                max_ms: None,
                max_iters: 20_000,
                qre_lambda: None,
                safe_resolve: false,
                adaptive: false,
                round_root: true,
                flop_resolve: false,
                unseen_flop_resolve: false,
                model_p: None,
                menu: None,
                final_iteration: false,
                regrets: Regrets::Plus,
                brasa: None,
                river_buckets: None,
            },
            None,
            None,
        None,
        );

        let mut rng = SmallRng::seed_from_u64(2);
        let bucket = solver.abs.bucket(h.hole(0), h.board(), &mut rng);
        assert_eq!(bucket, 5, "royal flush must be in the top bucket");
        let strat = solver
            .avg_strategy(bucket, &hist)
            .expect("root infoset must be trained");
        // Actions facing a shove: [Fold, CheckCall].
        assert!(
            strat[1] > 0.9,
            "must call all-in with the nuts, got {:?}",
            strat
        );
        // The final iteration, as Pluribus played it, puts next to nothing on the fold the average still carries from
        // the first iterations: the top bucket holds hands that lose too, so a sampled solve leaves the fold a trace.
        let last = solver.current_strategy(bucket, &hist).expect("the call's regret is positive");
        assert_eq!(last.len(), strat.len());
        assert!((last.iter().sum::<f64>() - 1.0).abs() < 1e-9 && last[0] < 0.01 && last[0] < strat[0], "final iteration {last:?} against average {strat:?}");
        // Sanity: engine agrees calling ends the hand with hero winning.
        let mut done = h.clone();
        done.apply(PlayerAction::CheckCall);
        assert!(done.is_terminal());
        assert!(done.utilities()[0] > 0);
    }

    /// Round-rooted three-way river resolve: the subgame is rooted at the
    /// start of the river with the two opponents' actions (shove, call)
    /// as the spine; the hero holding the nuts must still call.
    #[test]
    fn round_rooted_search_calls_the_nuts_three_way() {
        use crate::table::Table;
        let front = parse_cards("As Ks 2c 7d 8h 9c Qs Js Ts 3h 4d").unwrap();
        let mut deck = fresh_deck();
        let mut used = [false; 52];
        for (i, &c) in front.iter().enumerate() {
            deck[i] = c;
            used[c as usize] = true;
        }
        let mut idx = front.len();
        for c in 0..52u8 {
            if !used[c as usize] {
                deck[idx] = c;
                idx += 1;
            }
        }
        let hand_cfg = HandConfig {
            num_players: 3,
            stack: 2_000,
            sb: 50,
            bb: 100,
        };
        // The blueprint's 6 river buckets are too coarse here: against
        // the resolved (strong) shoving range the top bucket mixes the
        // nuts with hands that correctly fold (~18% fold measured), so
        // the solver gets its own finer abstraction (Pluribus: lossless
        // on the current street).
        let abs = Arc::new(Abstraction::new(AbsConfig {
            postflop_buckets: 6,
            equity_rollouts: 50,
            cache_cap: 100_000,
            ..AbsConfig::default()
        }));
        let policy = Policy::new(
            Blueprint {
                strategies: Default::default(),
                iterations: 0,
                num_players: 3,
                abs_cfg: AbsConfig::default(),
                centroids: None,
            },
            abs.clone(),
        )
        .with_search_buckets(Some(30));
        let mut table = Table::new(&hand_cfg, 0, deck);
        let mut tracker = RangeTracker::new(3);
        // p0 calls, p1 calls, p2 checks; checked around to the river.
        for _ in 0..3 {
            table.apply_abs(AbsAction::CheckCall, &abs);
        }
        tracker.exclude(table.real.board());
        for _ in 0..2 {
            for _ in 0..3 {
                table.apply_abs(AbsAction::CheckCall, &abs);
            }
            tracker.exclude(table.real.board());
        }
        assert_eq!(table.real.street(), Street::River);
        assert_eq!(table.real.to_act(), 1);
        table.apply_abs(AbsAction::AllIn, &abs); // p1 shoves
        table.apply_abs(AbsAction::CheckCall, &abs); // p2 calls
        assert_eq!(table.real.to_act(), 0);
        assert_eq!(table.real.live_count(), 3);
        assert_eq!(table.round.actions.len(), 2);

        let train_cfg = TrainConfig {
            hand: hand_cfg,
            prune_after: u64::MAX,
            ..TrainConfig::default()
        };
        let params = SearchParams {
            time_ms: 60_000,
            max_iters: 40_000,
            ..SearchParams::default()
        };
        let mut rng = SmallRng::seed_from_u64(3);
        let (acts, probs) = policy.search_dist(
            &table.real,
            &table.shadow,
            &table.hist,
            params,
            &train_cfg,
            Some(&tracker),
            None,
            Some(&table.round),
            &mut rng,
        );
        assert_eq!(acts, vec![AbsAction::Fold, AbsAction::CheckCall]);
        assert!(probs[1] > 0.9, "must call with the nuts three-way, got {probs:?}");
    }

    /// A deck that deals `front` first, then every other card in order.
    fn deck_with(front: &str) -> [u8; 52] {
        let front = parse_cards(front).unwrap();
        let mut deck = fresh_deck();
        let mut used = [false; 52];
        for (i, &c) in front.iter().enumerate() {
            deck[i] = c;
            used[c as usize] = true;
        }
        let mut idx = front.len();
        for c in 0..52u8 {
            if !used[c as usize] {
                deck[idx] = c;
                idx += 1;
            }
        }
        deck
    }

    fn empty_policy(abs: &Arc<Abstraction>, num_players: usize) -> Policy {
        Policy::new(
            Blueprint {
                strategies: Default::default(),
                iterations: 0,
                num_players,
                abs_cfg: AbsConfig::default(),
                centroids: None,
            },
            abs.clone(),
        )
    }

    /// A three-way river facing a shove and a call is the MCCFR resolve's:
    /// it reports the traversals it ran (all `max_iters` of them, well inside
    /// the time budget) and the time it took, not the budget.
    #[test]
    fn a_resolve_reports_the_traversals_it_ran_and_how_long_it_took() {
        use crate::table::Table;
        let hand_cfg = HandConfig {
            num_players: 3,
            stack: 2_000,
            sb: 50,
            bb: 100,
        };
        let abs = Arc::new(abs_small());
        let policy = empty_policy(&abs, 3);
        let mut table = Table::new(&hand_cfg, 0, deck_with("As Ks 2c 7d 8h 9c Qs Js Ts 3h 4d"));
        let mut tracker = RangeTracker::new(3);
        for _ in 0..3 {
            table.apply_abs(AbsAction::CheckCall, &abs);
        }
        tracker.exclude(table.real.board());
        for _ in 0..2 {
            for _ in 0..3 {
                table.apply_abs(AbsAction::CheckCall, &abs);
            }
            tracker.exclude(table.real.board());
        }
        table.apply_abs(AbsAction::AllIn, &abs);
        table.apply_abs(AbsAction::CheckCall, &abs);
        assert_eq!((table.real.street(), table.real.live_count()), (Street::River, 3));
        let train_cfg = TrainConfig {
            hand: hand_cfg,
            prune_after: u64::MAX,
            ..TrainConfig::default()
        };
        let params = SearchParams {
            time_ms: 60_000,
            max_iters: 2_000,
            ..SearchParams::default()
        };
        let mut rng = SmallRng::seed_from_u64(3);
        let d = policy.search_dist_measured(
            &table.real,
            &table.shadow,
            &table.hist,
            params,
            &train_cfg,
            Some(&tracker),
            None,
            Some(&table.round),
            &mut rng,
        );
        assert_eq!(d.source, SearchSource::Resolve);
        let work = d.work.expect("a resolve reports its work");
        assert_eq!(work.iterations, 2_000, "{work:?}");
        assert!(work.ms < 60_000, "the time taken, not the budget: {work:?}");
    }

    /// The blueprint (preflop) and the exact river solver (heads-up river
    /// shove) run no MCCFR resolve: they report no resolve work.
    #[test]
    fn the_blueprint_and_the_exact_river_solver_report_no_resolve_work() {
        let hand_cfg = HandConfig {
            num_players: 2,
            stack: 2_000,
            sb: 50,
            bb: 100,
        };
        let abs = Arc::new(abs_small());
        let policy = empty_policy(&abs, 2);
        let train_cfg = TrainConfig {
            hand: hand_cfg.clone(),
            prune_after: u64::MAX,
            ..TrainConfig::default()
        };
        let params = SearchParams {
            time_ms: 5_000,
            max_iters: 300,
            ..SearchParams::default()
        };
        let mut rng = SmallRng::seed_from_u64(5);
        let mut h = Hand::new(&hand_cfg, 0, deck_with("As Ks 2c 7d Qs Js Ts 3h 4d"));
        let preflop = policy.search_dist_measured(&h, &h, &[], params, &train_cfg, None, None, None, &mut rng);
        assert_eq!((preflop.source, preflop.work), (SearchSource::Blueprint, None));

        let mut hist: Vec<u8> = Vec::new();
        let act = |h: &mut Hand, hist: &mut Vec<u8>, a: AbsAction| {
            let street_before = h.street();
            h.apply(abs.concrete(h, a));
            hist.push(a.token());
            if !h.is_terminal() && h.street() != street_before {
                hist.push(crate::abstraction::TOKEN_STREET_SEP);
            }
        };
        for _ in 0..3 {
            act(&mut h, &mut hist, AbsAction::CheckCall);
            act(&mut h, &mut hist, AbsAction::CheckCall);
        }
        act(&mut h, &mut hist, AbsAction::AllIn);
        assert_eq!((h.street(), h.to_act()), (Street::River, 0));
        let mut tracker = RangeTracker::new(2);
        tracker.exclude(h.board());
        let river = policy.search_dist_measured(&h, &h, &hist, params, &train_cfg, Some(&tracker), None, None, &mut rng);
        assert_eq!((river.source, river.work), (SearchSource::River, None));
    }

    /// A heads-up flop the blueprint never trained is the MCCFR resolve's under
    /// `unseen_flop_resolve`, the blueprint's (and its check/call default)
    /// without it; a flop the blueprint holds stays with the blueprint.
    #[test]
    fn an_unseen_heads_up_flop_is_resolved_only_under_unseen_flop_resolve() {
        let hand_cfg = HandConfig {
            num_players: 2,
            stack: 2_000,
            sb: 50,
            bb: 100,
        };
        let abs = Arc::new(abs_small());
        let train_cfg = TrainConfig {
            hand: hand_cfg.clone(),
            prune_after: u64::MAX,
            ..TrainConfig::default()
        };
        let mut h = Hand::new(&hand_cfg, 0, deck_with("As Ks 2c 7d Qs Js Ts 3h 4d"));
        let mut hist: Vec<u8> = Vec::new();
        for _ in 0..2 {
            h.apply(abs.concrete(&h, AbsAction::CheckCall));
            hist.push(AbsAction::CheckCall.token());
        }
        hist.push(crate::abstraction::TOKEN_STREET_SEP);
        assert_eq!((h.street(), h.live_count()), (Street::Flop, 2));
        let mut tracker = RangeTracker::new(2);
        tracker.exclude(h.board());
        let search = |policy: &Policy, unseen_flop_resolve: bool| {
            let params = SearchParams {
                time_ms: 60_000,
                max_iters: 300,
                unseen_flop_resolve,
                ..SearchParams::default()
            };
            let mut rng = SmallRng::seed_from_u64(5);
            policy.search_dist_measured(&h, &h, &hist, params, &train_cfg, Some(&tracker), None, None, &mut rng)
        };

        let empty = empty_policy(&abs, 2);
        let off = search(&empty, false);
        assert_eq!((off.source, off.work), (SearchSource::Blueprint, None));
        let on = search(&empty, true);
        assert_eq!(on.source, SearchSource::Resolve);
        assert_eq!(on.work.map(|w| w.iterations), Some(300));

        let mut rng = SmallRng::seed_from_u64(1);
        let bucket = abs.key_bucket(&h, h.hole(h.to_act()), &mut rng);
        let acts = abs.abstract_actions(&h);
        let mut strategies = crate::cfr::StrategyMap::default();
        strategies.insert(&make_key(bucket, &hist), &vec![1.0 / acts.len() as f32; acts.len()]);
        let held = Policy::new(
            Blueprint {
                strategies,
                iterations: 0,
                num_players: 2,
                abs_cfg: AbsConfig::default(),
                centroids: None,
            },
            abs.clone(),
        );
        let kept = search(&held, true);
        assert_eq!((kept.source, kept.work), (SearchSource::Blueprint, None));
    }

    /// Safe (gadget) river resolving end to end through act_with_search:
    /// rollout-estimated safety values + gadget solve must still call the
    /// shove with the nuts.
    #[test]
    fn safe_resolve_calls_the_nuts_on_the_river() {
        use crate::search::RangeTracker;
        let front = parse_cards("As Ks 2c 7d Qs Js Ts 3h 4d").unwrap();
        let mut deck = fresh_deck();
        let mut used = [false; 52];
        for (i, &c) in front.iter().enumerate() {
            deck[i] = c;
            used[c as usize] = true;
        }
        let mut idx = front.len();
        for c in 0..52u8 {
            if !used[c as usize] {
                deck[idx] = c;
                idx += 1;
            }
        }
        let hand_cfg = HandConfig {
            num_players: 2,
            stack: 2_000,
            sb: 50,
            bb: 100,
        };
        let mut h = Hand::new(&hand_cfg, 0, deck);
        let abs = Arc::new(abs_small());
        let policy = Policy::new(
            Blueprint {
                strategies: Default::default(),
                iterations: 0,
                num_players: 2,
                abs_cfg: AbsConfig::default(),
                centroids: None,
            },
            abs.clone(),
        );
        let mut hist: Vec<u8> = Vec::new();
        let mut tracker = RangeTracker::new(2);
        let mut act = |h: &mut Hand, hist: &mut Vec<u8>, a: AbsAction| {
            let street_before = h.street();
            h.apply(abs.concrete(h, a));
            hist.push(a.token());
            if !h.is_terminal() && h.street() != street_before {
                hist.push(crate::abstraction::TOKEN_STREET_SEP);
            }
        };
        for _ in 0..3 {
            act(&mut h, &mut hist, AbsAction::CheckCall);
            act(&mut h, &mut hist, AbsAction::CheckCall);
        }
        assert_eq!(h.street(), Street::River);
        act(&mut h, &mut hist, AbsAction::AllIn); // p1 shoves
        assert_eq!(h.to_act(), 0);
        tracker.exclude(h.board());

        let train_cfg = TrainConfig {
            hand: hand_cfg,
            prune_after: u64::MAX,
            ..TrainConfig::default()
        };
        let mut rng = SmallRng::seed_from_u64(5);
        let a = policy.act_with_search(
            &h,
            &h,
            &hist,
            SearchParams {
                time_ms: 5_000,
                max_ms: None,
                max_iters: 300,
                qre_lambda: None,
                safe_resolve: true,
                adaptive: false,
                round_root: true,
                flop_resolve: false,
                unseen_flop_resolve: false,
                model_p: None,
                menu: None,
                final_iteration: false,
                regrets: Regrets::Plus,
                brasa: None,
                river_buckets: None,
            },
            &train_cfg,
            Some(&tracker),
            None,
            None,
            &mut rng,
        );
        assert_eq!(a, AbsAction::CheckCall, "royal must call even with the gadget");
    }

    /// Turn decisions with two live players route to the exact turn+river
    /// vector solver: a made royal facing a turn shove must call, in both
    /// plain and gadget (safe) resolving modes.
    #[test]
    fn exact_turn_resolve_calls_the_nuts_facing_a_shove() {
        use crate::search::RangeTracker;
        use crate::table::Table;
        let front = parse_cards("As Ks 2c 7d Qs Js Ts 3h 4d").unwrap();
        let mut deck = fresh_deck();
        let mut used = [false; 52];
        for (i, &c) in front.iter().enumerate() {
            deck[i] = c;
            used[c as usize] = true;
        }
        let mut idx = front.len();
        for c in 0..52u8 {
            if !used[c as usize] {
                deck[idx] = c;
                idx += 1;
            }
        }
        let hand_cfg = HandConfig {
            num_players: 2,
            stack: 2_000,
            sb: 50,
            bb: 100,
        };
        let abs = Arc::new(abs_small());
        let policy = Policy::new(
            Blueprint {
                strategies: Default::default(),
                iterations: 0,
                num_players: 2,
                abs_cfg: AbsConfig::default(),
                centroids: None,
            },
            abs.clone(),
        );
        let train_cfg = TrainConfig {
            hand: hand_cfg.clone(),
            prune_after: u64::MAX,
            ..TrainConfig::default()
        };
        for safe in [false, true] {
            let mut table = Table::new(&hand_cfg, 0, deck);
            for _ in 0..4 {
                table.apply_abs(AbsAction::CheckCall, &abs);
            }
            assert_eq!(table.real.street(), Street::Turn);
            table.apply_abs(AbsAction::AllIn, &abs); // p1 shoves the turn
            assert_eq!(table.real.to_act(), 0);
            let mut tracker = RangeTracker::new(2);
            tracker.exclude(table.real.board());

            let mut rng = SmallRng::seed_from_u64(11);
            let a = policy.act_with_search(
                &table.real,
                &table.shadow,
                &table.hist,
                SearchParams {
                    time_ms: 30_000,
                    max_ms: None,
                    max_iters: 20_000,
                    qre_lambda: None,
                    safe_resolve: safe,
                    adaptive: false,
                    round_root: true,
                    flop_resolve: false,
                    unseen_flop_resolve: false,
                    model_p: None,
                    menu: None,
                    final_iteration: false,
                    regrets: Regrets::Plus,
                    brasa: None,
                    river_buckets: None,
                },
                &train_cfg,
                Some(&tracker),
                None,
                None,
                &mut rng,
            );
            assert_eq!(
                a,
                AbsAction::CheckCall,
                "made royal must call the turn shove (safe_resolve={safe})"
            );
        }
    }

    /// Continual resolving end to end: the bot's exact turn resolve must
    /// populate the session carry, and its river decision must be able to
    /// consume the carried CFVs as gadget alternatives (the line/river
    /// lookup succeeds on the play path actually taken).
    #[test]
    fn turn_resolve_carries_cfvs_into_the_river_gadget() {
        use crate::search::RangeTracker;
        use crate::table::Table;
        // Bot is p1 (first to act postflop) with a medium hand; we are p0.
        let front = parse_cards("2c 7d Ah Kd Qs Js Ts 3h 4d").unwrap();
        let mut deck = fresh_deck();
        let mut used = [false; 52];
        for (i, &c) in front.iter().enumerate() {
            deck[i] = c;
            used[c as usize] = true;
        }
        let mut idx = front.len();
        for c in 0..52u8 {
            if !used[c as usize] {
                deck[idx] = c;
                idx += 1;
            }
        }
        let hand_cfg = HandConfig {
            num_players: 2,
            stack: 2_000,
            sb: 50,
            bb: 100,
        };
        let abs = Arc::new(abs_small());
        let policy = Policy::new(
            Blueprint {
                strategies: Default::default(),
                iterations: 0,
                num_players: 2,
                abs_cfg: AbsConfig::default(),
                centroids: None,
            },
            abs.clone(),
        );
        let train_cfg = TrainConfig {
            hand: hand_cfg.clone(),
            prune_after: u64::MAX,
            ..TrainConfig::default()
        };
        let params = SearchParams {
            time_ms: 30_000,
            max_ms: None,
            max_iters: 20_000,
            qre_lambda: None,
            safe_resolve: true,
            adaptive: false,
            round_root: true,
            flop_resolve: false,
            unseen_flop_resolve: false,
            model_p: None,
            menu: None,
            final_iteration: false,
            regrets: Regrets::Plus,
            brasa: None,
            river_buckets: None,
        };
        let mut table = Table::new(&hand_cfg, 0, deck);
        for _ in 0..4 {
            table.apply_abs(AbsAction::CheckCall, &abs);
        }
        assert_eq!(table.real.street(), Street::Turn);
        assert_eq!(table.real.to_act(), 1, "bot (p1) opens the turn");

        let mut tracker = RangeTracker::new(2);
        tracker.exclude(table.real.board());
        let mut session = SearchSession::new();
        let mut rng = SmallRng::seed_from_u64(3);

        // Bot's turn decision: must populate the carry.
        let a1 = policy.act_with_search(
            &table.real,
            &table.shadow,
            &table.hist,
            params,
            &train_cfg,
            Some(&tracker),
            Some(&mut session),
            None,
            &mut rng,
        );
        assert!(session.carry.is_some(), "turn resolve must store the carry");
        let root_len = session.root_hist_len;
        assert_eq!(root_len, table.hist.len());
        table.apply_abs(a1, &abs);
        if table.real.street() == Street::Turn && table.real.to_act() == 0 {
            // We call/check behind to close the turn.
            table.apply_abs(AbsAction::CheckCall, &abs);
        }
        if table.real.is_terminal() || table.real.street() != Street::River {
            panic!("rig must reach the river, bot chose {a1:?}");
        }
        assert_eq!(table.real.to_act(), 1, "bot opens the river");

        // The exact lookup the river resolve performs must succeed on this
        // line: the carried alternatives exist for the realized river card.
        let alt = session
            .river_alt(&table.real, &table.hist)
            .expect("carried CFVs must cover the line actually played");
        assert_eq!(alt.len(), crate::search::NUM_COMBOS);
        assert!(alt.iter().all(|v| v.is_finite()));

        // Villain river actions must not invalidate the carry: the entry
        // CFVs are the opponent's constraint values and those are unchanged
        // by the opponent's own actions (continual resolving). A villain
        // check and a villain bet ahead of us must both still match, and
        // must return the same entry values as the unled lookup.
        for tok in [AbsAction::CheckCall.token(), AbsAction::Bet(3).token()] {
            let mut led = table.hist.clone();
            led.push(tok);
            let led_alt = session
                .river_alt(&table.real, &led)
                .expect("villain-led river must still use the carried CFVs");
            assert_eq!(led_alt, alt);
        }
        // A second street separator can never occur after a turn resolve;
        // such a line is off the carry and must miss cleanly.
        let mut two_seps = table.hist.clone();
        two_seps.push(crate::abstraction::TOKEN_STREET_SEP);
        assert!(session.river_alt(&table.real, &two_seps).is_none());

        // And the river decision itself completes through the gadget path.
        let a2 = policy.act_with_search(
            &table.real,
            &table.shadow,
            &table.hist,
            params,
            &train_cfg,
            Some(&tracker),
            Some(&mut session),
            None,
            &mut rng,
        );
        let menu = abs.abstract_actions(&table.real);
        assert!(menu.contains(&a2), "river action must be legal, got {a2:?}");
    }

    /// Heads-up flop with no value net: search must play the blueprint, not
    /// an 800ms MCCFR resolve. Measured twice: no-net flop resolves ≈ 0 vs
    /// blueprint in self-play (+30±129), and vs Slumbot they produced 51
    /// flop all-ins at ~18% average equity (−6600 bb / 10k hands).
    #[test]
    fn no_net_flop_search_falls_back_to_the_blueprint() {
        use crate::search::RangeTracker;
        use crate::table::Table;
        let front = parse_cards("2c 7d Ah Kd Qs Js Ts").unwrap();
        let mut deck = fresh_deck();
        let mut used = [false; 52];
        for (i, &c) in front.iter().enumerate() {
            deck[i] = c;
            used[c as usize] = true;
        }
        let mut idx = front.len();
        for c in 0..52u8 {
            if !used[c as usize] {
                deck[idx] = c;
                idx += 1;
            }
        }
        let hand_cfg = HandConfig {
            num_players: 2,
            stack: 2_000,
            sb: 50,
            bb: 100,
        };
        let abs = Arc::new(abs_small());
        let policy = Policy::new(
            Blueprint {
                strategies: Default::default(),
                iterations: 0,
                num_players: 2,
                abs_cfg: AbsConfig::default(),
                centroids: None,
            },
            abs.clone(),
        );
        let train_cfg = TrainConfig {
            hand: hand_cfg.clone(),
            prune_after: u64::MAX,
            ..TrainConfig::default()
        };
        let params = SearchParams {
            time_ms: 100,
            max_ms: None,
            max_iters: 5_000,
            qre_lambda: None,
            safe_resolve: true,
            adaptive: false,
            round_root: true,
            flop_resolve: false,
            unseen_flop_resolve: false,
            model_p: None,
            menu: None,
            final_iteration: false,
            regrets: Regrets::Plus,
            brasa: None,
            river_buckets: None,
        };
        let mut table = Table::new(&hand_cfg, 0, deck);
        table.apply_abs(AbsAction::CheckCall, &abs);
        table.apply_abs(AbsAction::CheckCall, &abs);
        assert_eq!(table.real.street(), Street::Flop);
        let tracker = RangeTracker::new(2);
        let mut rng = SmallRng::seed_from_u64(3);
        let (acts, probs) = policy.search_dist(
            &table.real,
            &table.shadow,
            &table.hist,
            params,
            &train_cfg,
            Some(&tracker),
            None,
            None,
            &mut rng,
        );
        let mut rng2 = SmallRng::seed_from_u64(3);
        let (bp_acts, bp_probs) = policy.blueprint_dist(&table.shadow, &table.hist, &mut rng2);
        assert_eq!(acts, bp_acts);
        assert_eq!(probs, bp_probs, "no-net flop must be pure blueprint");
    }

    /// Nested re-solving of off-tree bets: the bot must price an off-tree
    /// bet at its REAL amount, not the nearest abstract size. Villain bets
    /// a real 800 into a 200 pot, which log-maps to the 400 abstract bet.
    /// Hero's bluff-catcher has 42% equity against the tracked range: a
    /// call at the mapped price (needs 40%) but a fold at the real price
    /// (needs 44.4%). Solving from the real state must fold; the control
    /// (solving from the shadow, the old behavior) must call — which also
    /// validates that the pricing window is set up correctly.
    #[test]
    fn search_prices_off_tree_bets_from_the_real_state() {
        use crate::search::RangeTracker;
        use crate::table::Table;
        let front = parse_cards("Ah 3c Kd 9c Qs Js Ts 3h 4d").unwrap();
        let mut deck = fresh_deck();
        let mut used = [false; 52];
        for (i, &c) in front.iter().enumerate() {
            deck[i] = c;
            used[c as usize] = true;
        }
        let mut idx = front.len();
        for c in 0..52u8 {
            if !used[c as usize] {
                deck[idx] = c;
                idx += 1;
            }
        }
        let hand_cfg = HandConfig {
            num_players: 2,
            stack: 2_000,
            sb: 50,
            bb: 100,
        };
        // The 800-into-200 off-tree bet maps to the callable 400 size only on
        // the wide menu; the test is about pricing, so pin that menu.
        let mut cfg = abs_small().cfg.clone();
        cfg.menu = crate::abstraction::MenuShape::Wide;
        let abs = Arc::new(Abstraction::new(cfg));
        let policy = Policy::new(
            Blueprint {
                strategies: Default::default(),
                iterations: 0,
                num_players: 2,
                abs_cfg: AbsConfig::default(),
                centroids: None,
            },
            abs.clone(),
        );
        let mut table = Table::new(&hand_cfg, 0, deck);
        // Check down to the river.
        for _ in 0..6 {
            table.apply_abs(AbsAction::CheckCall, &abs);
        }
        assert_eq!(table.real.street(), Street::River);
        assert_eq!(table.real.to_act(), 1);
        // Villain bets an OFF-TREE 800 into the 200 pot.
        table.apply_concrete(PlayerAction::RaiseTo(800), &abs);
        assert_eq!(table.real.to_act(), 0);
        assert_eq!(table.real.to_call(), 800, "real price is the off-tree bet");
        assert_eq!(
            table.shadow.to_call(),
            400,
            "shadow must have mapped the bet to the 200%-pot abstract size"
        );

        // Villain's tracked range: 42% a bluff hero beats (pair of twos),
        // 58% the nuts (royal). Hero (Ah 3c, pair of threes) has 42% equity.
        let mut tracker = RangeTracker::new(2);
        tracker.set_all(1, 0.0);
        let bluff = parse_cards("2c 2h").unwrap();
        let nuts = parse_cards("As Ks").unwrap();
        tracker.set_weight(1, [bluff[0], bluff[1]], 0.42);
        tracker.set_weight(1, [nuts[0], nuts[1]], 0.58);

        let train_cfg = TrainConfig {
            hand: hand_cfg,
            prune_after: u64::MAX,
            ..TrainConfig::default()
        };
        let params = SearchParams {
            time_ms: 10_000,
            max_ms: None,
            max_iters: 20_000,
            qre_lambda: None,
            safe_resolve: false,
            adaptive: false,
            round_root: true,
            flop_resolve: false,
            unseen_flop_resolve: false,
            model_p: None,
            menu: None,
            final_iteration: false,
            regrets: Regrets::Plus,
            brasa: None,
            river_buckets: None,
        };
        // EV of calling 800 real: .42(+900) - .58(900) = -144 < fold -100.
        let mut rng = SmallRng::seed_from_u64(9);
        let a = policy.act_with_search(
            &table.real,
            &table.shadow,
            &table.hist,
            params,
            &train_cfg,
            Some(&tracker),
            None,
            None,
            &mut rng,
        );
        assert_eq!(a, AbsAction::Fold, "must fold at the real 800 price");

        // Control (old behavior): priced at the mapped 400, calling is
        // correct: .42(+500) - .58(500) = -80 > fold -100.
        let mut rng = SmallRng::seed_from_u64(9);
        let a = policy.act_with_search(
            &table.shadow,
            &table.shadow,
            &table.hist,
            params,
            &train_cfg,
            Some(&tracker),
            None,
            None,
            &mut rng,
        );
        assert_eq!(
            a,
            AbsAction::CheckCall,
            "at the mapped price the same spot is a call — pricing window sanity"
        );
    }

    /// Depth-limited, range-tracked flop resolve: must produce a trained
    /// root strategy (leaf rollouts + range sampling wired end to end).
    #[test]
    fn range_tracked_depth_limited_flop_search_smoke() {
        use crate::search::RangeTracker;
        let abs = Arc::new(abs_small());
        let hand_cfg = HandConfig {
            num_players: 2,
            ..HandConfig::default()
        };
        let train_cfg = TrainConfig {
            hand: hand_cfg.clone(),
            prune_after: u64::MAX,
            ..TrainConfig::default()
        };

        // Tiny blueprint so leaf rollouts and range updates have something
        // to look up (missing infosets fall back to uniform anyway).
        let trainer = Trainer::new(abs.clone(), train_cfg.clone());
        trainer.run(2_000, &|_| {});
        let bp = Arc::new(trainer.to_blueprint());

        // Play to the flop: button calls, BB checks.
        let mut rng = SmallRng::seed_from_u64(77);
        let mut h = Hand::new(&hand_cfg, 0, fresh_deck());
        let mut hist: Vec<u8> = Vec::new();
        let mut tracker = RangeTracker::new(2);
        for a in [AbsAction::CheckCall, AbsAction::CheckCall] {
            tracker.observe(h.to_act(), a, &h, &hist, &bp, &abs);
            let street_before = h.street();
            h.apply(abs.concrete(&h, a));
            hist.push(a.token());
            if h.street() != street_before {
                hist.push(crate::abstraction::TOKEN_STREET_SEP);
                tracker.exclude(h.board());
            }
        }
        assert_eq!(h.street(), Street::Flop);

        let (solver, _) = resolve_subgame(
            abs.clone(),
            &train_cfg,
            &h,
            &hist,
            SearchParams {
                time_ms: 5_000,
                max_ms: None,
                max_iters: 3_000,
                qre_lambda: None,
                safe_resolve: false,
                adaptive: false,
                round_root: true,
                flop_resolve: false,
                unseen_flop_resolve: false,
                model_p: None,
                menu: None,
                final_iteration: false,
                regrets: Regrets::Plus,
                brasa: None,
                river_buckets: None,
            },
            Some(&tracker),
            Some(LeafCfg {
                blueprint: bp.clone(),
                abs: abs.clone(),
                limit: Street::Flop,
                root: None,
            }),
        None,
        );
        assert!(solver.node_count() > 0, "search must create infosets");
        let p = h.to_act();
        let bucket = solver.abs.bucket(h.hole(p), h.board(), &mut rng);
        let strat = solver
            .avg_strategy(bucket, &hist)
            .expect("root infoset must be trained");
        let acts = abs.abstract_actions(&h);
        assert_eq!(strat.len(), acts.len());
        assert!((strat.iter().sum::<f64>() - 1.0).abs() < 1e-6);
    }

    /// The search's model mode (`model_p`): against opponents playing the Brasa model only the
    /// hero traverses, so a resolve learns the hero's strategy and none of the opponent's.
    #[test]
    fn a_resolve_against_the_model_learns_only_the_heros_strategy() {
        let hand_cfg = HandConfig {
            num_players: 2,
            stack: 2_000,
            sb: 50,
            bb: 100,
        };
        let abs = Arc::new(abs_small());
        let mut h = Hand::new(&hand_cfg, 0, fresh_deck());
        let mut hist: Vec<u8> = Vec::new();
        let do_act = |h: &mut Hand, hist: &mut Vec<u8>, a: AbsAction| {
            let street_before = h.street();
            h.apply(abs.concrete(h, a));
            hist.push(a.token());
            if !h.is_terminal() && h.street() != street_before {
                hist.push(crate::abstraction::TOKEN_STREET_SEP);
            }
        };
        for _ in 0..4 {
            do_act(&mut h, &mut hist, AbsAction::CheckCall); // limp, check, then checks to the turn
        }
        assert_eq!(h.street(), Street::Turn);
        let hero = h.to_act();
        let train_cfg = TrainConfig {
            hand: hand_cfg,
            prune_after: u64::MAX,
            ..TrainConfig::default()
        };
        let resolve = |model_p| {
            let params = SearchParams {
                time_ms: 60_000,
                max_iters: 3_000,
                model_p,
                ..SearchParams::default()
            };
            resolve_subgame(abs.clone(), &train_cfg, &h, &hist, params, None, None, None).0
        };
        // The opponent's infosets once the hero checks.
        let mut after = hist.clone();
        after.push(AbsAction::CheckCall.token());
        let opponent_strategies = |solver: &crate::cfr::Trainer| {
            (0..abs.cfg.postflop_buckets as u16)
                .filter(|&b| solver.avg_strategy(b, &after).is_some())
                .count()
        };

        let equilibrium = resolve(None);
        assert!(opponent_strategies(&equilibrium) > 0, "an equilibrium resolve learns the opponent's strategy");
        let model = resolve(Some(1.0));
        assert_eq!(opponent_strategies(&model), 0, "against the model the opponent learns nothing");
        let mut rng = SmallRng::seed_from_u64(3);
        let bucket = model.abs.bucket(h.hole(hero), h.board(), &mut rng);
        assert!(model.avg_strategy(bucket, &hist).is_some(), "the hero's strategy is learned");
    }

    #[test]
    fn with_search_buckets_and_river_search_buckets_inherit_memo_bound() {
        use crate::abstraction::MemoBound;
        let bound = MemoBound { buckets: 1234, river_boards: 567 };
        let abs = Arc::new(
            Abstraction::new(AbsConfig { postflop_buckets: 12, ..AbsConfig::default() })
                .with_memo_bound(bound),
        );
        let bp = Blueprint {
            strategies: crate::cfr::StrategyMap::default(),
            iterations: 0,
            num_players: 6,
            abs_cfg: abs.cfg.clone(),
            centroids: None,
        };
        let policy = Policy::new(bp, abs)
            .with_search_buckets(Some(32))
            .with_river_search_buckets(Some(128));
        assert_eq!(policy.search_abs.as_ref().unwrap().memo_bound(), Some(bound));
        assert_eq!(policy.river_search_abs.as_ref().unwrap().memo_bound(), Some(bound));
        assert_eq!(policy.river_search_abs.as_ref().unwrap().cfg.postflop_buckets, 128);
        // Cached per-request river_abstraction also inherits memo_bound and shares Arc across calls.
        let r64_a = policy.river_abstraction(64);
        let r64_b = policy.river_abstraction(64);
        assert!(Arc::ptr_eq(&r64_a, &r64_b));
        assert_eq!(r64_a.memo_bound(), Some(bound));
        assert_eq!(r64_a.cfg.postflop_buckets, 64);
        // Out-of-range bucket counts are rejected.
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| policy.river_abstraction(0))).is_err());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| policy.river_abstraction(256))).is_err());
    }

    #[test]
    fn river_search_buckets_refines_only_river_and_leaves_flop_and_turn_on_blueprint_abs() {
        let abs = Arc::new(Abstraction::new(AbsConfig { postflop_buckets: 12, ..AbsConfig::default() }));
        let bp = Blueprint {
            strategies: crate::cfr::StrategyMap::default(),
            iterations: 0,
            num_players: 2,
            abs_cfg: abs.cfg.clone(),
            centroids: None,
        };
        let policy = Policy::new(bp, abs.clone()).with_river_search_buckets(Some(128));
        assert!(policy.search_abs.is_none(), "flop/turn search_abs stays unset");
        let rabs = policy.river_abstraction(128);
        // On a flush-possible river, nut flush vs low flush vs top pair are lumped in 12 buckets,
        // but cleanly separated in 128 river buckets.
        let board = crate::cards::parse_cards("Kh 9h 4h 2c 7d").unwrap();
        let nut_flush = crate::cards::parse_cards("Ah Qh").unwrap();
        let low_flush = crate::cards::parse_cards("5h 3h").unwrap();
        let mut rng = SmallRng::seed_from_u64(11);
        let b12_nut = abs.bucket([nut_flush[0], nut_flush[1]], &board, &mut rng);
        let b12_low = abs.bucket([low_flush[0], low_flush[1]], &board, &mut rng);
        assert_eq!(b12_nut, b12_low, "12 buckets lumps nut flush and low flush into bucket {b12_nut}");
        let b128_nut = rabs.bucket([nut_flush[0], nut_flush[1]], &board, &mut rng);
        let b128_low = rabs.bucket([low_flush[0], low_flush[1]], &board, &mut rng);
        assert!(b128_nut > b128_low, "128 river buckets separates nut flush ({b128_nut}) from low flush ({b128_low})");
    }
}
