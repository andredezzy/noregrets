//! The blueprint's strategies, keyed by (bucket, history) bytes as [`crate::cfr::make_key`] builds
//! them, held by history: the infosets of one betting history sit together, their buckets
//! ascending beside their probabilities, so a history's bytes are kept once instead of once per
//! bucket. r3's 273M infosets average 18.6 key bytes and 2.4 actions: one record per key took ~45
//! bytes an infoset (12.3 GB). They fall in 57.8M histories, 4.7 infosets each: by history r3 holds
//! 5.9 GB resident after its load (peak 6.6 GB), ~22 bytes an infoset, of which 40 are each
//! history's [`Head`]. The probabilities are the f32s stored, bit for bit: bpcheck read all 273M
//! back from r3's file (2026-11-27).
//!
//! A map read from a file or collected is held by history at once. Inserts into it go to a table
//! of their own, which lookups read first, until [`StrategyMap::freeze`] folds them in.
//!
//! [`StrategyMap::write_mapped`] writes that layout (`NRSTRAT1`) as a file and
//! [`StrategyMap::map`] reads it in place: every process that maps one file shares one copy in
//! memory, the system's file cache, and a map is ready at once instead of after a load of minutes.
//!
//! [`StrategyMap::write_nrstrat2`] writes a read-only compact mapped layout (`NRSTRAT2-Flat16B-f32`)
//! that is 100% bit-for-bit identical (`to_bits()`) to `NRSTRAT1` while cutting mapped wired RAM
//! from ~6.505 GiB down to ~2.007 GiB: exact nibble-packed keys for preflop, flat 16-byte
//! 16-byte-aligned Robin-Hood slots with two genuinely independent 64-bit SipHash-2-4 hashes
//! `(h1, h2)` and a stored global `max_psl` for postflop, exact `to_bits()` uniform/pure elision,
//! and an `f32` mixed value pool.

use crate::abstraction::TOKEN_STREET_SEP;
use crate::record::{Arena, Record};
use hashbrown::HashTable;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Instant;

#[cfg(not(target_endian = "little"))]
compile_error!("a mapped strategies file is little-endian, as the machines that write and read it are");

/// Strategy store keyed by (bucket, history) bytes. It serializes as a map of keys to
/// probabilities (len + entries), so every .bin file loads as it is.
pub struct StrategyMap {
    groups: Groups,
    loose: Loose,
    /// Keys in `loose` that `groups` lacks.
    added: usize,
}

impl StrategyMap {
    pub fn with_capacity(n: usize) -> Self {
        StrategyMap { groups: Groups::default(), loose: Loose::with_capacity(n), added: 0 }
    }

    pub fn len(&self) -> usize {
        self.groups.len() + self.added
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True when backed by a read-only `NRSTRAT2` mapping.
    pub fn is_v2(&self) -> bool {
        matches!(self.groups, Groups::V2(_))
    }

    /// Summary metadata for an `NRSTRAT2` mapping, or `None` for `NRSTRAT1`/in-memory maps.
    pub fn nrstrat2_info(&self) -> Option<NrStrat2Info> {
        match &self.groups {
            Groups::V1(_) => None,
            Groups::V2(g) => Some(NrStrat2Info {
                total_infosets: g.total_infosets,
                pf_infosets: g.pf_infosets,
                post_infosets: g.post_infosets,
                pf_heads: g.pf_heads.len() as u64,
                pf_index_len: g.pf_index.len() as u64,
                post_slots_len: g.post_slots.len() as u64,
                pf_vals_len: g.pf_vals.len() as u64,
                post_vals_len: g.post_vals.len() as u64,
                pf_max_psl: g.pf_max_psl,
                max_psl: g.max_psl,
            }),
        }
    }

    pub fn get(&self, key: &[u8]) -> Option<&[f32]> {
        if !self.loose.is_empty() {
            if let Some(probs) = self.loose.get(key) {
                return Some(probs);
            }
        }
        let (bucket, hist) = split(key)?;
        self.groups.get_split(bucket, hist, &[])
    }

    /// Zero-allocation lookup by split history `(prefix || suffix)` and card `bucket`.
    /// Equivalent to `get(&make_key(bucket, &[prefix, suffix].concat()))` without heap allocation.
    pub fn get_split(&self, prefix: &[u8], suffix: &[u8], bucket: u16) -> Option<&[f32]> {
        if !self.loose.is_empty() {
            let total = 2 + prefix.len() + suffix.len();
            if total <= 64 {
                let mut stack = [0u8; 64];
                stack[0..2].copy_from_slice(&bucket.to_le_bytes());
                stack[2..2 + prefix.len()].copy_from_slice(prefix);
                stack[2 + prefix.len()..total].copy_from_slice(suffix);
                if let Some(probs) = self.loose.get(&stack[..total]) {
                    return Some(probs);
                }
            } else {
                let mut buf = Vec::with_capacity(total);
                buf.extend_from_slice(&bucket.to_le_bytes());
                buf.extend_from_slice(prefix);
                buf.extend_from_slice(suffix);
                if let Some(probs) = self.loose.get(&buf) {
                    return Some(probs);
                }
            }
        }
        self.groups.get_split(bucket, prefix, suffix)
    }

    /// `key`'s probabilities, in place of any it had.
    pub fn insert(&mut self, key: &[u8], probs: &[f32]) {
        if self.is_v2() {
            unimplemented!("NRSTRAT2 is read-only");
        }
        let fresh = self.loose.insert(key, probs);
        if fresh && split(key).is_none_or(|(bucket, hist)| self.groups.get_split(bucket, hist, &[]).is_none()) {
            self.added += 1;
        }
    }

    /// Folds every insert since the last freeze into the infosets held by history.
    pub fn freeze(&mut self) {
        if self.is_v2() {
            unimplemented!("NRSTRAT2 is read-only");
        }
        if self.loose.iter().all(|(key, _)| split(key).is_none()) {
            return;
        }
        let mut build = Builder::with_capacity(self.len());
        let mut short = Loose::with_capacity(0);
        for (key, probs) in self.loose.iter() {
            match split(key) {
                Some(_) => build.push(key, probs),
                None => {
                    short.insert(key, probs);
                }
            }
        }
        for (key, probs) in self.groups.iter() {
            if self.loose.get(&key).is_none() {
                build.push(&key, probs);
            }
        }
        self.added = short.len();
        self.loose = short;
        self.groups = Groups::V1(build.finish());
    }

    /// Every infoset, in no set order. Panics on read-only `NRSTRAT2` maps.
    pub fn iter(&self) -> impl Iterator<Item = (Vec<u8>, &[f32])> {
        let shadowed = |key: &[u8]| !self.loose.is_empty() && self.loose.get(key).is_some();
        self.loose
            .iter()
            .map(|(key, probs)| (key.to_vec(), probs))
            .chain(self.groups.iter().filter(move |(key, _)| !shadowed(key.as_slice())))
    }

    pub fn keys(&self) -> impl Iterator<Item = Vec<u8>> + '_ {
        self.iter().map(|(key, _)| key)
    }

    pub fn values(&self) -> impl Iterator<Item = &[f32]> {
        self.iter().map(|(_, probs)| probs)
    }
}

/// A key's bucket and history; None for a key too short to hold a bucket.
fn split(key: &[u8]) -> Option<(u16, &[u8])> {
    let (bucket, hist) = key.split_at_checked(2)?;
    Some((u16::from_le_bytes([bucket[0], bucket[1]]), hist))
}

fn key_of(bucket: u16, hist: &[u8]) -> Vec<u8> {
    let mut key = Vec::with_capacity(2 + hist.len());
    key.extend_from_slice(&bucket.to_le_bytes());
    key.extend_from_slice(hist);
    key
}

impl Default for StrategyMap {
    fn default() -> Self {
        StrategyMap::with_capacity(0)
    }
}

impl Clone for StrategyMap {
    fn clone(&self) -> Self {
        let mut loose = Loose::with_capacity(self.loose.len());
        for (key, probs) in self.loose.iter() {
            loose.insert(key, probs);
        }
        StrategyMap { groups: self.groups.clone(), loose, added: self.added }
    }
}

impl PartialEq for StrategyMap {
    fn eq(&self, other: &Self) -> bool {
        if self.is_v2() || other.is_v2() {
            unimplemented!("NRSTRAT2 is read-only");
        }
        self.len() == other.len() && self.iter().all(|(key, probs)| other.get(&key) == Some(probs))
    }
}

impl std::fmt::Debug for StrategyMap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.groups {
            Groups::V1(_) => write!(f, "StrategyMap({} infosets)", self.len()),
            Groups::V2(_) => write!(f, "StrategyMap::NRSTRAT2({} infosets)", self.len()),
        }
    }
}

impl FromIterator<(Vec<u8>, Vec<f32>)> for StrategyMap {
    fn from_iter<I: IntoIterator<Item = (Vec<u8>, Vec<f32>)>>(entries: I) -> Self {
        let mut map = StrategyMap::default();
        for (key, probs) in entries {
            map.insert(&key, &probs);
        }
        map.freeze();
        map
    }
}

impl Serialize for StrategyMap {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        if self.is_v2() {
            unimplemented!("NRSTRAT2 is read-only");
        }
        use serde::ser::SerializeMap;
        let mut map = s.serialize_map(Some(self.len()))?;
        for (key, probs) in self.iter() {
            map.serialize_entry(&key[..], probs)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for StrategyMap {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Entries;
        impl<'de> serde::de::Visitor<'de> for Entries {
            type Value = StrategyMap;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a map of infoset keys to probabilities")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut entries: A) -> Result<StrategyMap, A::Error> {
                let mut build = Builder::with_capacity(entries.size_hint().unwrap_or(0));
                let mut short = Loose::with_capacity(0);
                while let Some((key, probs)) = entries.next_entry::<Vec<u8>, Vec<f32>>()? {
                    match split(&key) {
                        Some(_) => build.push(&key, &probs),
                        None => {
                            short.insert(&key, &probs);
                        }
                    }
                }
                Ok(StrategyMap { groups: Groups::V1(build.finish()), added: short.len(), loose: short })
            }
        }
        d.deserialize_map(Entries)
    }
}

/// One history's infosets in `NRSTRAT1` ([`NrStrat1Groups`]). Its bytes are a mapped file's own, field by field.
#[derive(Clone, Copy)]
#[repr(C)]
struct Head {
    /// The history's bytes from here in `NrStrat1Groups::hists`.
    hist: u64,
    /// Its infosets' buckets from here in `NrStrat1Groups::buckets`, ascending.
    first: u64,
    /// Their probabilities from here in `NrStrat1Groups::floats`, in their buckets' order.
    floats: u64,
    /// With `actions` 0, each infoset's first probability after `floats`, then one past the
    /// last, from here in `NrStrat1Groups::starts`.
    starts: u64,
    count: u32,
    hist_len: u16,
    /// Every infoset's action count, or 0 when they differ.
    actions: u8,
    pad: u8,
}

const _: () = assert!(std::mem::size_of::<Head>() == 40);

/// An array the groups own, or one inside the mapped file they keep open.
enum Store<T: 'static> {
    Owned(Vec<T>),
    /// It lives as long as the owning `Mmap`: the groups never hand it out longer than they live.
    Mapped(&'static [T]),
}

impl<T> std::ops::Deref for Store<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match self {
            Store::Owned(v) => v,
            Store::Mapped(s) => s,
        }
    }
}

impl<T: Clone> Clone for Store<T> {
    fn clone(&self) -> Self {
        match self {
            Store::Owned(v) => Store::Owned(v.clone()),
            Store::Mapped(s) => Store::Mapped(s),
        }
    }
}

impl<T> Default for Store<T> {
    fn default() -> Self {
        Store::Owned(Vec::new())
    }
}

/// A history's place in the `NRSTRAT1` index: the same in every process and on every machine,
/// unlike a seeded hasher's.
fn fixed_hash(bytes: &[u8]) -> u64 {
    fixed_hash_split(bytes, &[])
}

#[inline]
fn fixed_hash_split(prefix: &[u8], suffix: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in prefix.iter().chain(suffix.iter()) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    // splitmix64's finalizer: histories one token apart land far apart
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[inline]
fn slot(hash: u64, n: usize) -> usize {
    ((u128::from(hash) * n as u128) >> 64) as usize
}

/// The index of `heads`: a head's number plus one at its history's slot, or the next free one
/// after it; 0 is free. A quarter of the slots stay free.
fn index_of(heads: &[Head], hists: &[u8]) -> Vec<u32> {
    let n = heads.len() + heads.len() / 3 + 1;
    let mut index = vec![0u32; n];
    for (k, h) in heads.iter().enumerate() {
        let hist = &hists[h.hist as usize..h.hist as usize + h.hist_len as usize];
        let mut s = slot(fixed_hash(hist), n);
        while index[s] != 0 {
            s = if s + 1 == n { 0 } else { s + 1 };
        }
        index[s] = u32::try_from(k + 1).expect("fewer than 2^32 - 1 histories");
    }
    index
}

/// Dispatch between `NRSTRAT1` (full read/write/iter/serialize) and `NRSTRAT2-Flat16B-f32`
/// (read-only compact serving layout).
#[derive(Clone)]
enum Groups {
    V1(NrStrat1Groups),
    V2(NrStrat2Groups),
}

impl Default for Groups {
    fn default() -> Self {
        Groups::V1(NrStrat1Groups::default())
    }
}

impl Groups {
    fn len(&self) -> usize {
        match self {
            Groups::V1(g) => g.len(),
            Groups::V2(g) => g.total_infosets as usize,
        }
    }

    #[inline]
    fn get_split(&self, bucket: u16, prefix: &[u8], suffix: &[u8]) -> Option<&[f32]> {
        match self {
            Groups::V1(g) => g.get_split(bucket, prefix, suffix),
            Groups::V2(g) => g.get_split(bucket, prefix, suffix),
        }
    }

    fn iter(&self) -> impl Iterator<Item = (Vec<u8>, &[f32])> {
        match self {
            Groups::V1(g) => g.iter(),
            Groups::V2(_) => unimplemented!("NRSTRAT2 is read-only"),
        }
    }

    fn lock_in_ram(&self) -> std::io::Result<bool> {
        match self {
            Groups::V1(g) => match &g.map {
                Some(map) => map.lock().map(|()| true),
                None => Ok(false),
            },
            Groups::V2(g) => match &g.map {
                Some(map) => map.lock().map(|()| true),
                None => Ok(false),
            },
        }
    }

    #[cfg(test)]
    fn is_mapped(&self) -> bool {
        match self {
            Groups::V1(g) => g.map.is_some(),
            Groups::V2(g) => g.map.is_some(),
        }
    }
}

/// The infosets held by history (`NRSTRAT1`).
#[derive(Clone, Default)]
struct NrStrat1Groups {
    /// [`index_of`] the heads.
    index: Store<u32>,
    heads: Store<Head>,
    hists: Store<u8>,
    buckets: Store<u16>,
    floats: Store<f32>,
    starts: Store<u32>,
    /// The file the stores are mapped from, when they are.
    map: Option<Arc<memmap2::Mmap>>,
}

impl NrStrat1Groups {
    fn len(&self) -> usize {
        self.buckets.len()
    }

    #[inline]
    fn hist(&self, h: &Head) -> &[u8] {
        &self.hists[h.hist as usize..h.hist as usize + h.hist_len as usize]
    }

    #[inline]
    fn head_split(&self, prefix: &[u8], suffix: &[u8]) -> Option<&Head> {
        let n = self.index.len();
        if n == 0 {
            return None;
        }
        let total_len = prefix.len() + suffix.len();
        let mut s = slot(fixed_hash_split(prefix, suffix), n);
        loop {
            let v = self.index[s];
            if v == 0 {
                return None;
            }
            let h = &self.heads[(v - 1) as usize];
            if h.hist_len as usize == total_len {
                let stored = self.hist(h);
                if &stored[..prefix.len()] == prefix && &stored[prefix.len()..] == suffix {
                    return Some(h);
                }
            }
            s = if s + 1 == n { 0 } else { s + 1 };
        }
    }

    /// The probabilities of `h`'s `i`th infoset.
    #[inline]
    fn probs(&self, h: &Head, i: usize) -> &[f32] {
        let (from, to) = if h.actions > 0 {
            let n = h.actions as usize;
            (i * n, (i + 1) * n)
        } else {
            let s = h.starts as usize + i;
            (self.starts[s] as usize, self.starts[s + 1] as usize)
        };
        &self.floats[h.floats as usize + from..h.floats as usize + to]
    }

    #[inline]
    fn get_split(&self, bucket: u16, prefix: &[u8], suffix: &[u8]) -> Option<&[f32]> {
        let h = self.head_split(prefix, suffix)?;
        let buckets = &self.buckets[h.first as usize..h.first as usize + h.count as usize];
        let i = buckets.binary_search(&bucket).ok()?;
        Some(self.probs(h, i))
    }

    fn iter(&self) -> impl Iterator<Item = (Vec<u8>, &[f32])> {
        self.heads.iter().flat_map(move |h| {
            (0..h.count as usize).map(move |i| (key_of(self.buckets[h.first as usize + i], self.hist(h)), self.probs(h, i)))
        })
    }
}

// ===========================================================================
// NRSTRAT2-Flat16B-f32: Read-Only Compact Mapped Strategy Store
// ===========================================================================

/// Magic bytes for `NRSTRAT2-Flat16B-f32`.
const MAGIC_V2: [u8; 8] = *b"NRSTRAT2";
/// On-disk format version for `NRSTRAT2`.
const NRSTRAT2_VERSION: u32 = 1;
/// Flags: bit 0 = 0 (little-endian), bits 1..3 = 0 (exact `f32` mixed value pool).
const NRSTRAT2_FLAGS_F32_LE: u32 = 0;
/// Fixed 16-byte-aligned header size:
/// - `[0..8]`: `magic` (`b"NRSTRAT2"`)
/// - `[8..12]`: `version` (`u32`)
/// - `[12..16]`: `flags` (`u32`)
/// - `[16..24]`: `total_infosets` (`u64`)
/// - `[24..32]`: `pf_infosets` (`u64`)
/// - `[32..40]`: `post_infosets` (`u64`)
/// - `[40..44]`: `max_psl` (`u32`, postflop Robin-Hood max probe sequence length)
/// - `[44..48]`: `pf_max_psl` (`u32`, preflop Robin-Hood max probe sequence length)
/// - `[48..112]`: `lens` (`[u64; 8]`)
/// - `[112..184]`: `offsets` (`[u64; 9]`, last is tail offset, all 16-byte aligned)
/// - `[184..192]`: `tail_len` (`u64`)
const NRSTRAT2_HEADER: usize = 192;
const _: () = assert!(NRSTRAT2_HEADER % 16 == 0);

/// Mask for the 12 × 3-bit bucket codes in `PostSlot::lo` (bits `0..36`).
const POST_CODES_MASK: u64 = (1u64 << 36) - 1;
/// Bit 0 of each of the 12 3-bit lanes (`0o1111_1111_1111` = `0x0000_0002_4924_9249`).
const POST_MIXED_LANE_MASK: u64 = 0x0000_0002_4924_9249;
/// Strict upper bound on `post_vals` element count (28-bit offset field).
const POST_VAL_OFF_LIMIT: u64 = 1u64 << 28;

const PF_CODE_UNIFORM: u8 = 0;
const PF_CODE_MIXED: u8 = 7;

const POST_CODE_ABSENT: u8 = 0;
const POST_CODE_UNIFORM: u8 = 1;
const POST_CODE_MIXED: u8 = 6;

/// Independent nothing-up-my-sleeve 128-bit SipHash-2-4 keys (distinct from `fixed_hash` and
/// from each other):
/// - `H1`: fractional hex digits of pi
/// - `H2`: fractional hex digits of e
/// - `PF`: SHA-256 initial state (fractional hex digits of sqrt(2), sqrt(3))
const H1_K0: u64 = 0x243f_6a88_85a3_08d3;
const H1_K1: u64 = 0x1319_8a2e_0370_7344;
const H2_K0: u64 = 0xb7e1_5162_8aed_2a6a;
const H2_K1: u64 = 0xbf71_5880_9cf4_f3c7;
const PF_K0: u64 = 0x6a09_e667_f3bc_c908;
const PF_K1: u64 = 0xbb67_ae85_84ca_a73b;

// Exact static slices for uniform (k in 2..=6) and pure (k in 2..=6, best in 0..k).
// Returned directly as `&[f32]` with zero heap allocation and exact `to_bits()` parity.
const UNIFORM_2: [f32; 2] = [1.0f32 / 2.0; 2];
const UNIFORM_3: [f32; 3] = [1.0f32 / 3.0; 3];
const UNIFORM_4: [f32; 4] = [1.0f32 / 4.0; 4];
const UNIFORM_5: [f32; 5] = [1.0f32 / 5.0; 5];
const UNIFORM_6: [f32; 6] = [1.0f32 / 6.0; 6];

static UNIFORM_SLICES: [&[f32]; 7] = [
    &[],
    &[],
    &UNIFORM_2,
    &UNIFORM_3,
    &UNIFORM_4,
    &UNIFORM_5,
    &UNIFORM_6,
];

const fn make_pure<const K: usize>(idx: usize) -> [f32; K] {
    let mut a = [0.0f32; K];
    a[idx] = 1.0f32;
    a
}

const PURE_2: [[f32; 2]; 2] = [make_pure(0), make_pure(1)];
const PURE_3: [[f32; 3]; 3] = [make_pure(0), make_pure(1), make_pure(2)];
const PURE_4: [[f32; 4]; 4] = [make_pure(0), make_pure(1), make_pure(2), make_pure(3)];
const PURE_5: [[f32; 5]; 5] = [make_pure(0), make_pure(1), make_pure(2), make_pure(3), make_pure(4)];
const PURE_6: [[f32; 6]; 6] = [
    make_pure(0),
    make_pure(1),
    make_pure(2),
    make_pure(3),
    make_pure(4),
    make_pure(5),
];

static PURE_SLICES: [[&[f32]; 6]; 7] = [
    [&[], &[], &[], &[], &[], &[]],
    [&[], &[], &[], &[], &[], &[]],
    [&PURE_2[0], &PURE_2[1], &[], &[], &[], &[]],
    [&PURE_3[0], &PURE_3[1], &PURE_3[2], &[], &[], &[]],
    [&PURE_4[0], &PURE_4[1], &PURE_4[2], &PURE_4[3], &[], &[]],
    [&PURE_5[0], &PURE_5[1], &PURE_5[2], &PURE_5[3], &PURE_5[4], &[]],
    [&PURE_6[0], &PURE_6[1], &PURE_6[2], &PURE_6[3], &PURE_6[4], &PURE_6[5]],
];

#[inline]
fn is_exact_uniform(probs: &[f32]) -> bool {
    let k = probs.len();
    if !(2..=6).contains(&k) {
        return false;
    }
    let u_bits = (1.0f32 / k as f32).to_bits();
    probs.iter().all(|&p| p.to_bits() == u_bits)
}

/// Returns `Some(best_idx)` ONLY when `probs[best_idx].to_bits() == 1.0f32.to_bits()` and every
/// other element has `p.to_bits() == 0.0f32.to_bits()` (strictly `+0.0f32`, excluding `-0.0f32`).
#[inline]
fn exact_pure_index(probs: &[f32]) -> Option<usize> {
    let k = probs.len();
    if !(2..=6).contains(&k) {
        return None;
    }
    let one_bits = 1.0f32.to_bits();
    let pos_zero_bits = 0.0f32.to_bits();
    let mut best: Option<usize> = None;
    for (i, &p) in probs.iter().enumerate() {
        let bits = p.to_bits();
        if bits == one_bits {
            if best.is_some() {
                return None;
            }
            best = Some(i);
        } else if bits != pos_zero_bits {
            return None;
        }
    }
    best
}

#[inline]
fn sip_round(v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64) {
    *v0 = v0.wrapping_add(*v1);
    *v1 = v1.rotate_left(13);
    *v1 ^= *v0;
    *v0 = v0.rotate_left(32);
    *v2 = v2.wrapping_add(*v3);
    *v3 = v3.rotate_left(16);
    *v3 ^= *v2;
    *v0 = v0.wrapping_add(*v3);
    *v3 = v3.rotate_left(21);
    *v3 ^= *v0;
    *v2 = v2.wrapping_add(*v1);
    *v1 = v1.rotate_left(17);
    *v1 ^= *v2;
    *v2 = v2.rotate_left(32);
}

#[inline]
fn sip_compress(v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64, m: u64) {
    *v3 ^= m;
    sip_round(v0, v1, v2, v3);
    sip_round(v0, v1, v2, v3);
    *v0 ^= m;
}

/// Deterministic keyed SipHash-2-4 over `(total_len, prefix || suffix)`.
/// Zero-allocation and strictly invariant to where `prefix` and `suffix` split.
#[inline]
fn siphash24_split(k0: u64, k1: u64, prefix: &[u8], suffix: &[u8]) -> u64 {
    let mut v0 = k0 ^ 0x736f_6d65_7073_6575;
    let mut v1 = k1 ^ 0x646f_7261_6e64_6f6d;
    let mut v2 = k0 ^ 0x6c79_6765_6e65_7261;
    let mut v3 = k1 ^ 0x7465_6462_7974_6573;

    let total_len = prefix.len() + suffix.len();
    // Mix the full 64-bit token length upfront so distinct lengths (including trailing Fold=0)
    // never alias even above 255 bytes.
    sip_compress(&mut v0, &mut v1, &mut v2, &mut v3, total_len as u64);

    let mut p_chunks = prefix.chunks_exact(8);
    for chunk in &mut p_chunks {
        let m = u64::from_le_bytes(chunk.try_into().expect("8 bytes"));
        sip_compress(&mut v0, &mut v1, &mut v2, &mut v3, m);
    }
    let p_rem = p_chunks.remainder();

    let mut word: u64 = 0;
    let mut shift: u32 = 0;
    if p_rem.is_empty() {
        let mut s_chunks = suffix.chunks_exact(8);
        for chunk in &mut s_chunks {
            let m = u64::from_le_bytes(chunk.try_into().expect("8 bytes"));
            sip_compress(&mut v0, &mut v1, &mut v2, &mut v3, m);
        }
        for &b in s_chunks.remainder() {
            word |= u64::from(b) << shift;
            shift += 8;
        }
    } else {
        for &b in p_rem.iter().chain(suffix.iter()) {
            word |= u64::from(b) << shift;
            shift += 8;
            if shift == 64 {
                sip_compress(&mut v0, &mut v1, &mut v2, &mut v3, word);
                word = 0;
                shift = 0;
            }
        }
    }

    let last = word | ((total_len as u64 & 0xff) << 56);
    sip_compress(&mut v0, &mut v1, &mut v2, &mut v3, last);

    v2 ^= 0xff;
    sip_round(&mut v0, &mut v1, &mut v2, &mut v3);
    sip_round(&mut v0, &mut v1, &mut v2, &mut v3);
    sip_round(&mut v0, &mut v1, &mut v2, &mut v3);
    sip_round(&mut v0, &mut v1, &mut v2, &mut v3);

    v0 ^ v1 ^ v2 ^ v3
}

/// Two genuinely independent 64-bit hashes `(h1, h2)` over `(hist_len, prefix || suffix)`.
#[inline]
fn postflop_hashes_split(prefix: &[u8], suffix: &[u8]) -> (u64, u64) {
    (
        siphash24_split(H1_K0, H1_K1, prefix, suffix),
        siphash24_split(H2_K0, H2_K1, prefix, suffix),
    )
}

#[inline]
fn pf_hash_split(prefix: &[u8], suffix: &[u8]) -> u64 {
    siphash24_split(PF_K0, PF_K1, prefix, suffix)
}

/// 16-byte preflop head in `NRSTRAT2` (`#[repr(C, align(16))]`, zero padding bytes).
#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
struct PfHead {
    /// Byte offset into `pf_hists` (4-bit nibbles, 2 tokens/byte).
    hist_off: u32,
    /// Element offset into `pf_buckets` (`u8`) and nibble index into `pf_codes`.
    first: u32,
    /// Element offset into `pf_vals` (`f32`) for this history's mixed infosets.
    val_off: u32,
    /// `count - 1`, encoding `1..=256` buckets cleanly in one byte.
    count_minus_1: u8,
    /// Exact token count of the history (`0..=255`), preventing trailing-0 nibble vs `Fold = 0` collisions.
    hist_len: u8,
    /// Number of actions `k` (`2..=6`).
    actions: u8,
    /// Always 0.
    pad: u8,
}

const _: () = assert!(std::mem::size_of::<PfHead>() == 16);
const _: () = assert!(std::mem::align_of::<PfHead>() == 16);

/// Flat 16-byte postflop Robin-Hood slot (`#[repr(C, align(16))]`, two `u64` words — zero `&[u128]` UB).
///
/// Bit layout:
/// - `lo[0..36]`  (`36 bits`): `12 × 3-bit` bucket codes (`0=absent`, `1=exact_uniform`, `2..=5=exact_pure(0..3)`, `6=mixed`).
///                             `lo & POST_CODES_MASK == 0` is the empty-slot sentinel.
/// - `lo[36..38]` (`2 bits`):  `actions - 2` (`0 -> 2`, `1 -> 3`, `2 -> 4`).
/// - `lo[38..64]` (`26 bits`) + `hi[0..2]` (`2 bits`) = `28 bits`: `val_off` into `post_vals` (`< 2^28`).
/// - `hi[2..64]`  (`62 bits`): independent 62-bit hash tag (`h2 >> 2`).
#[derive(Clone, Copy, Default, PartialEq, Eq)]
#[repr(C, align(16))]
struct PostSlot {
    lo: u64,
    hi: u64,
}

const _: () = assert!(std::mem::size_of::<PostSlot>() == 16);
const _: () = assert!(std::mem::align_of::<PostSlot>() == 16);

impl PostSlot {
    #[inline]
    fn new(codes36: u64, actions: usize, val_off: u64, tag62: u64) -> Self {
        debug_assert!(codes36 != 0 && (codes36 & !POST_CODES_MASK) == 0);
        debug_assert!((2..=4).contains(&actions));
        debug_assert!(val_off < POST_VAL_OFF_LIMIT);
        debug_assert!(tag62 < (1u64 << 62));
        let lo = codes36 | (((actions - 2) as u64) << 36) | ((val_off & 0x03ff_ffff) << 38);
        let hi = (val_off >> 26) | (tag62 << 2);
        PostSlot { lo, hi }
    }

    #[inline]
    fn is_empty(self) -> bool {
        (self.lo & POST_CODES_MASK) == 0
    }

    #[inline]
    fn tag(self) -> u64 {
        self.hi >> 2
    }

    #[inline]
    fn val_off(self) -> usize {
        ((self.lo >> 38) | ((self.hi & 0x3) << 26)) as usize
    }

    #[inline]
    fn bucket_code(self, bucket: u16) -> u8 {
        ((self.lo >> (u32::from(bucket) * 3)) & 0x7) as u8
    }

    #[inline]
    fn resolve<'a>(self, bucket: u16, post_vals: &'a [f32]) -> Option<&'a [f32]> {
        let code = self.bucket_code(bucket);
        if code == POST_CODE_ABSENT {
            return None;
        }
        let k_enc = ((self.lo >> 36) & 0x3) as usize;
        if k_enc > 2 {
            return None;
        }
        let k = k_enc + 2;
        match code {
            POST_CODE_UNIFORM => Some(UNIFORM_SLICES[k]),
            2..=5 => {
                let best = (code - 2) as usize;
                (best < k).then(|| PURE_SLICES[k][best])
            }
            POST_CODE_MIXED => {
                let below_mask = (1u64 << (u32::from(bucket) * 3)) - 1;
                let mixed_idx = ((self.lo >> 2) & (self.lo >> 1) & (!self.lo) & POST_MIXED_LANE_MASK & below_mask)
                    .count_ones() as usize;
                let off = self.val_off() + mixed_idx * k;
                post_vals.get(off..off + k)
            }
            _ => None,
        }
    }
}

#[inline]
fn pf_code(pf_codes: &[u8], idx: usize) -> u8 {
    let byte = pf_codes[idx >> 1];
    if (idx & 1) == 0 {
        byte & 0x0f
    } else {
        byte >> 4
    }
}

#[inline]
fn eq_nibbles_split(pf_hists: &[u8], hist_off: usize, hist_len: usize, prefix: &[u8], suffix: &[u8]) -> bool {
    debug_assert_eq!(hist_len, prefix.len() + suffix.len());
    let packed = &pf_hists[hist_off..hist_off + hist_len.div_ceil(2)];
    for (j, &tok) in prefix.iter().chain(suffix.iter()).enumerate() {
        let byte = packed[j >> 1];
        let nib = if (j & 1) == 0 { byte & 0x0f } else { byte >> 4 };
        if nib != tok {
            return false;
        }
    }
    true
}

/// Read-only compact `NRSTRAT2-Flat16B-f32` store.
#[derive(Clone)]
struct NrStrat2Groups {
    pf_index: Store<u32>,
    pf_heads: Store<PfHead>,
    pf_hists: Store<u8>,
    pf_buckets: Store<u8>,
    pf_codes: Store<u8>,
    pf_vals: Store<f32>,
    post_slots: Store<PostSlot>,
    post_vals: Store<f32>,
    total_infosets: u64,
    pf_infosets: u64,
    post_infosets: u64,
    pf_max_psl: u32,
    max_psl: u32,
    map: Option<Arc<memmap2::Mmap>>,
}

impl NrStrat2Groups {
    #[inline]
    fn get_split(&self, bucket: u16, prefix: &[u8], suffix: &[u8]) -> Option<&[f32]> {
        if prefix.contains(&TOKEN_STREET_SEP) || suffix.contains(&TOKEN_STREET_SEP) {
            self.get_postflop_split(bucket, prefix, suffix)
        } else {
            self.get_preflop_split(bucket, prefix, suffix)
        }
    }

    #[inline]
    fn get_preflop_split(&self, bucket: u16, prefix: &[u8], suffix: &[u8]) -> Option<&[f32]> {
        if bucket > 255 || self.pf_index.is_empty() {
            return None;
        }
        let n = self.pf_index.len();
        let target_len = prefix.len() + suffix.len();
        let mut s = slot(pf_hash_split(prefix, suffix), n);
        for _ in 0..=self.pf_max_psl {
            let v = self.pf_index[s];
            if v == 0 {
                return None;
            }
            let h = &self.pf_heads[(v - 1) as usize];
            if h.hist_len as usize == target_len
                && eq_nibbles_split(&self.pf_hists, h.hist_off as usize, target_len, prefix, suffix)
            {
                let first = h.first as usize;
                let count = h.count_minus_1 as usize + 1;
                let buckets = &self.pf_buckets[first..first + count];
                let i = buckets.binary_search(&(bucket as u8)).ok()?;
                let k = h.actions as usize;
                let code = pf_code(&self.pf_codes, first + i);
                return match code {
                    PF_CODE_UNIFORM if k <= 6 => Some(UNIFORM_SLICES[k]),
                    1..=6 if k <= 6 => {
                        let best = (code - 1) as usize;
                        (best < k).then(|| PURE_SLICES[k][best])
                    }
                    PF_CODE_MIXED => {
                        let mut mixed_idx = 0usize;
                        for j in 0..i {
                            if pf_code(&self.pf_codes, first + j) == PF_CODE_MIXED {
                                mixed_idx += 1;
                            }
                        }
                        let off = h.val_off as usize + mixed_idx * k;
                        self.pf_vals.get(off..off + k)
                    }
                    _ => None,
                };
            }
            s += 1;
            if s == n {
                s = 0;
            }
        }
        None
    }

    #[inline]
    fn get_postflop_split(&self, bucket: u16, prefix: &[u8], suffix: &[u8]) -> Option<&[f32]> {
        if bucket >= 12 || self.post_slots.is_empty() {
            return None;
        }
        let n = self.post_slots.len();
        let (h1, h2) = postflop_hashes_split(prefix, suffix);
        let tag = h2 >> 2;
        let mut s = slot(h1, n);
        for _ in 0..=self.max_psl {
            let entry = self.post_slots[s];
            if entry.is_empty() {
                return None;
            }
            if entry.tag() == tag {
                return entry.resolve(bucket, &self.post_vals);
            }
            s += 1;
            if s == n {
                s = 0;
            }
        }
        None
    }
}

/// Metadata summary of a mapped `NRSTRAT2-Flat16B-f32` file.
#[derive(Debug, Clone, Copy)]
pub struct NrStrat2Info {
    pub total_infosets: u64,
    pub pf_infosets: u64,
    pub post_infosets: u64,
    pub pf_heads: u64,
    pub pf_index_len: u64,
    pub post_slots_len: u64,
    pub pf_vals_len: u64,
    pub post_vals_len: u64,
    pub pf_max_psl: u32,
    pub max_psl: u32,
}

/// Statistics emitted when converting `NRSTRAT1` -> `NRSTRAT2-Flat16B-f32`.
#[derive(Debug, Clone, Copy)]
pub struct NrStrat2Stats {
    pub n_pf_heads: u64,
    pub n_post_heads: u64,
    pub n_pf_infosets: u64,
    pub n_post_infosets: u64,
    pub n_infosets: u64,
    pub pf_uniform: u64,
    pub pf_pure: u64,
    pub pf_mixed: u64,
    pub post_uniform: u64,
    pub post_pure: u64,
    pub post_mixed: u64,
    pub pf_vals_len: u64,
    pub post_vals_len: u64,
    pub pf_index_len: u64,
    pub post_slots_len: u64,
    pub pf_max_psl: u32,
    pub max_psl: u32,
    pub collisions: u64,
    pub bounds_violations: u64,
    pub total_bytes: u64,
}

/// Result of exhaustive `NRSTRAT1` vs `NRSTRAT2` bit-exact verification.
#[derive(Debug, Clone, Copy)]
pub struct VerifyV2Report {
    pub checked_infosets: u64,
    pub total_infosets: u64,
    pub mismatches: u64,
    pub split_checked: u64,
    pub absent_probed: u64,
    pub false_hits: u64,
    pub elapsed_secs: f64,
}

/// Collects infosets in any order and lays them out by history. Each key is pushed once.
struct Builder {
    table: HashTable<u32>,
    /// Each history's bytes in `hists`: (from, length), in the order they first came.
    spans: Vec<(u64, u16)>,
    hists: Vec<u8>,
    hasher: ahash::RandomState,
    /// Every infoset as it came: its history's index in `spans`, bucket and probabilities.
    ids: Vec<u32>,
    buckets: Vec<u16>,
    actions: Vec<u8>,
    floats: Vec<f32>,
}

impl Builder {
    fn with_capacity(n: usize) -> Self {
        Builder {
            table: HashTable::new(),
            spans: Vec::new(),
            hists: Vec::new(),
            hasher: ahash::RandomState::new(),
            ids: Vec::with_capacity(n),
            buckets: Vec::with_capacity(n),
            actions: Vec::with_capacity(n),
            floats: Vec::new(),
        }
    }

    /// `key` must hold a bucket ([`split`]).
    fn push(&mut self, key: &[u8], probs: &[f32]) {
        let (bucket, hist) = split(key).expect("a key with a bucket");
        assert!(hist.len() <= u16::MAX as usize && probs.len() <= u8::MAX as usize);
        let Builder { table, spans, hists, hasher, .. } = self;
        let span = |spans: &[(u64, u16)], i: u32| {
            let (from, len) = spans[i as usize];
            from as usize..from as usize + len as usize
        };
        let hash = hasher.hash_one(hist);
        let found = table.find(hash, |&i| &hists[span(spans, i)] == hist).copied();
        let id = match found {
            Some(i) => i,
            None => {
                let i = u32::try_from(spans.len()).expect("fewer than 2^32 histories");
                spans.push((hists.len() as u64, hist.len() as u16));
                hists.extend_from_slice(hist);
                table.insert_unique(hash, i, |&j| hasher.hash_one(&hists[span(spans, j)]));
                i
            }
        };
        self.ids.push(id);
        self.buckets.push(bucket);
        self.actions.push(probs.len() as u8);
        self.floats.extend_from_slice(probs);
    }

    fn finish(self) -> NrStrat1Groups {
        let Builder { table, spans, hists, hasher, ids, buckets, actions, floats } = self;
        const UNSET: u16 = u16::MAX;
        const MIXED: u16 = u16::MAX - 1;
        let g = spans.len();
        let mut count = vec![0u32; g];
        let mut n_floats = vec![0u64; g];
        let mut acts = vec![UNSET; g];
        for (i, &id) in ids.iter().enumerate() {
            let k = id as usize;
            count[k] += 1;
            n_floats[k] += u64::from(actions[i]);
            let a = u16::from(actions[i]);
            acts[k] = if acts[k] == UNSET || acts[k] == a { a } else { MIXED };
        }
        let mut heads = Vec::with_capacity(g);
        let (mut first, mut at_float, mut at_start) = (0u64, 0u64, 0u64);
        for k in 0..g {
            // WARNING: an infoset with no actions has action count 0, which a head reads as "they
            // differ": its history keeps per-infoset starts.
            let uniform = acts[k] != MIXED && acts[k] != 0;
            heads.push(Head {
                hist: spans[k].0,
                first,
                floats: at_float,
                starts: at_start,
                count: count[k],
                hist_len: spans[k].1,
                actions: if uniform { acts[k] as u8 } else { 0 },
                pad: 0,
            });
            first += u64::from(count[k]);
            at_float += n_floats[k];
            if !uniform {
                at_start += u64::from(count[k]) + 1;
            }
        }
        drop((count, acts));
        let mut out_buckets = vec![0u16; ids.len()];
        let mut out_floats = vec![0f32; floats.len()];
        let mut starts = vec![0u32; at_start as usize];
        let mut placed = vec![0u32; g];
        let mut placed_floats = vec![0u64; g];
        let mut from = 0usize;
        for (i, &id) in ids.iter().enumerate() {
            let (k, n) = (id as usize, actions[i] as usize);
            let h = &heads[k];
            out_buckets[(h.first + u64::from(placed[k])) as usize] = buckets[i];
            let to = (h.floats + placed_floats[k]) as usize;
            out_floats[to..to + n].copy_from_slice(&floats[from..from + n]);
            if h.actions == 0 {
                starts[(h.starts + u64::from(placed[k])) as usize] = placed_floats[k] as u32;
            }
            placed[k] += 1;
            placed_floats[k] += n as u64;
            from += n;
        }
        for (k, h) in heads.iter().enumerate() {
            if h.actions == 0 {
                starts[(h.starts + u64::from(h.count)) as usize] = n_floats[k] as u32;
            }
        }
        drop((ids, buckets, actions, floats, placed, placed_floats, n_floats, table, hasher));
        let (mut buckets, mut floats) = (out_buckets, out_floats);
        sort_buckets(&heads, &mut buckets, &mut floats, &mut starts);
        let index = index_of(&heads, &hists);
        NrStrat1Groups {
            index: Store::Owned(index),
            heads: Store::Owned(heads),
            hists: Store::Owned(hists),
            buckets: Store::Owned(buckets),
            floats: Store::Owned(floats),
            starts: Store::Owned(starts),
            map: None,
        }
    }
}

/// Orders each history's infosets by bucket, their probabilities with them.
fn sort_buckets(heads: &[Head], buckets: &mut [u16], floats: &mut [f32], starts: &mut [u32]) {
    let (mut order, mut sorted_buckets, mut sorted_floats, mut sorted_starts) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for h in heads.iter() {
        let (b0, n) = (h.first as usize, h.count as usize);
        let bs = &mut buckets[b0..b0 + n];
        if bs.windows(2).all(|w| w[0] < w[1]) {
            continue;
        }
        order.clear();
        order.extend(0..n);
        order.sort_unstable_by_key(|&i| bs[i]);
        assert!(order.windows(2).all(|w| bs[w[0]] < bs[w[1]]), "a key pushed twice");
        sorted_buckets.clear();
        sorted_buckets.extend(order.iter().map(|&i| bs[i]));
        bs.copy_from_slice(&sorted_buckets);
        let f0 = h.floats as usize;
        sorted_floats.clear();
        if h.actions > 0 {
            let a = h.actions as usize;
            for &i in &order {
                sorted_floats.extend_from_slice(&floats[f0 + i * a..f0 + (i + 1) * a]);
            }
        } else {
            let s0 = h.starts as usize;
            sorted_starts.clear();
            for &i in &order {
                sorted_starts.push(sorted_floats.len() as u32);
                sorted_floats.extend_from_slice(&floats[f0 + starts[s0 + i] as usize..f0 + starts[s0 + i + 1] as usize]);
            }
            starts[s0..s0 + n].copy_from_slice(&sorted_starts);
        }
        floats[f0..f0 + sorted_floats.len()].copy_from_slice(&sorted_floats);
    }
}

/// A mapped `NRSTRAT1` strategies file's first bytes.
const MAGIC: [u8; 8] = *b"NRSTRAT1";
/// The magic, then the six stores' lengths, their seven offsets (the tail's last) and the tail's length, as u64s.
const HEADER: usize = 8 + 8 * 14;

fn as_bytes<T>(s: &[T]) -> &[u8] {
    // SAFETY: every store holds plain integers, floats, or `#[repr(C)]` structs with zero uninitialized
    // padding (`Head`, `PfHead`, `PostSlot`, all size-asserted), so each byte of the slice is initialized.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

/// SAFETY: `base` must be non-null and 16-byte aligned; `at` must be a multiple of `align_of::<T>()`
/// (checked <= 16) with `at + len * size_of::<T>() <= map.len()`; the owning `Mmap` must stay alive
/// for at least as long as the returned `Store<T>`.
unsafe fn mapped_store<T: 'static>(base: *const u8, at: usize, len: usize) -> Store<T> {
    if len == 0 {
        return Store::Mapped(&[]);
    }
    Store::Mapped(std::slice::from_raw_parts(base.add(at) as *const T, len))
}

impl StrategyMap {
    /// Whether the file at `path` is a mapped strategies file (`NRSTRAT1` or `NRSTRAT2`).
    pub fn is_mapped_file(path: &str) -> std::io::Result<bool> {
        use std::io::Read;
        let mut magic = [0u8; 8];
        let mut f = std::fs::File::open(path)?;
        Ok(f.read_exact(&mut magic).is_ok() && (magic == MAGIC || magic == MAGIC_V2))
    }

    /// Writes the map as an `NRSTRAT1` file [`StrategyMap::map`] reads in place, `tail` after it.
    /// Every insert must be frozen in: a key too short for a bucket has no place in it.
    pub fn write_mapped(&self, w: &mut impl std::io::Write, tail: &[u8]) -> std::io::Result<()> {
        if !self.loose.is_empty() {
            return Err(std::io::Error::other("inserts not frozen in, or keys too short for a bucket"));
        }
        let g = match &self.groups {
            Groups::V1(g) => g,
            Groups::V2(_) => return Err(std::io::Error::other("NRSTRAT2 is read-only")),
        };
        let stores: [(&[u8], usize); 6] = [
            (as_bytes(&g.index), g.index.len()),
            (as_bytes(&g.heads), g.heads.len()),
            (as_bytes(&g.hists), g.hists.len()),
            (as_bytes(&g.buckets), g.buckets.len()),
            (as_bytes(&g.floats), g.floats.len()),
            (as_bytes(&g.starts), g.starts.len()),
        ];
        let mut offsets = [0u64; 7];
        let mut at = HEADER as u64;
        for (i, (bytes, _)) in stores.iter().enumerate() {
            offsets[i] = at;
            at = (at + bytes.len() as u64).div_ceil(8) * 8;
        }
        offsets[6] = at;
        w.write_all(&MAGIC)?;
        for (_, len) in &stores {
            w.write_all(&(*len as u64).to_le_bytes())?;
        }
        for o in offsets {
            w.write_all(&o.to_le_bytes())?;
        }
        w.write_all(&(tail.len() as u64).to_le_bytes())?;
        for (i, (bytes, _)) in stores.iter().enumerate() {
            w.write_all(bytes)?;
            let end = offsets[i] + bytes.len() as u64;
            w.write_all(&vec![0u8; (offsets[i + 1] - end) as usize])?;
        }
        w.write_all(tail)
    }

    /// Converts an `NRSTRAT1` map into the compact, bit-identical `NRSTRAT2-Flat16B-f32` format
    /// and writes it to `w` with `tail` appended.
    ///
    /// Hard-asserts 100% of heads satisfy bounds (`pf_bucket <= 255`, `post_bucket < 12`,
    /// `post_k ∈ 2..=4`, `pf_k ∈ 2..=6`, `post_vals < 2^28`, preflop tokens `< 16`) and proves
    /// `0` internal `(slot, h2)` / probe-path collisions via Robin-Hood reachability verification.
    pub fn write_nrstrat2(&self, w: &mut impl std::io::Write, tail: &[u8]) -> std::io::Result<NrStrat2Stats> {
        if !self.loose.is_empty() {
            return Err(std::io::Error::other("NRSTRAT2 build failed: inserts not frozen in, or keys too short"));
        }
        let g = match &self.groups {
            Groups::V1(g) => g,
            Groups::V2(_) => return Err(std::io::Error::other("NRSTRAT2 is read-only; source must be NRSTRAT1")),
        };
        let fail = |msg: String| std::io::Error::other(format!("NRSTRAT2 build failed: {msg}"));

        // Pass 1: validate 100% of heads against all bounds & compute exact capacities.
        let mut n_pf_heads: u64 = 0;
        let mut n_post_heads: u64 = 0;
        let mut n_pf_infosets: u64 = 0;
        let mut n_post_infosets: u64 = 0;
        let mut n_pf_hist_bytes: u64 = 0;
        let mut n_pf_mixed_vals: u64 = 0;
        let mut n_post_mixed_vals: u64 = 0;
        let mut pf_uniform: u64 = 0;
        let mut pf_pure: u64 = 0;
        let mut pf_mixed: u64 = 0;
        let mut post_uniform: u64 = 0;
        let mut post_pure: u64 = 0;
        let mut post_mixed: u64 = 0;

        for (head_idx, h) in g.heads.iter().enumerate() {
            if h.count == 0 {
                return Err(fail(format!("head {head_idx} has count == 0")));
            }
            if h.actions == 0 {
                return Err(fail(format!("head {head_idx} has variable action counts (h.actions == 0)")));
            }
            let k = h.actions as usize;
            let hist = g.hist(h);
            let is_post = hist.contains(&TOKEN_STREET_SEP);

            if is_post {
                if !(2..=4).contains(&k) {
                    return Err(fail(format!("postflop head {head_idx} has actions={k}, outside 2..=4")));
                }
                if h.count > 12 {
                    return Err(fail(format!("postflop head {head_idx} has count={} > 12", h.count)));
                }
                n_post_heads += 1;
                n_post_infosets += u64::from(h.count);
                let mut prev_b: Option<u16> = None;
                for i in 0..h.count as usize {
                    let b = g.buckets[h.first as usize + i];
                    if b >= 12 {
                        return Err(fail(format!("postflop head {head_idx} has bucket={b} >= 12")));
                    }
                    if let Some(pb) = prev_b {
                        if b <= pb {
                            return Err(fail(format!("postflop head {head_idx} buckets not strictly ascending ({pb} then {b})")));
                        }
                    }
                    prev_b = Some(b);
                    let probs = g.probs(h, i);
                    if probs.len() != k {
                        return Err(fail(format!("postflop head {head_idx} bucket {b} probs len {} != {k}", probs.len())));
                    }
                    if is_exact_uniform(probs) {
                        post_uniform += 1;
                    } else if exact_pure_index(probs).is_some() {
                        post_pure += 1;
                    } else {
                        post_mixed += 1;
                        n_post_mixed_vals += k as u64;
                    }
                }
            } else {
                if !(2..=16).contains(&k) {
                    return Err(fail(format!("preflop head {head_idx} has actions={k}, outside 2..=16")));
                }
                if hist.len() > u8::MAX as usize {
                    return Err(fail(format!("preflop head {head_idx} has hist_len={} > 255", hist.len())));
                }
                if let Some(&bad_tok) = hist.iter().find(|&&t| t >= 16) {
                    return Err(fail(format!("preflop head {head_idx} has token {bad_tok} >= 16 (does not fit in 4-bit nibble)")));
                }
                if h.count > 256 {
                    return Err(fail(format!("preflop head {head_idx} has count={} > 256", h.count)));
                }
                n_pf_heads += 1;
                n_pf_infosets += u64::from(h.count);
                n_pf_hist_bytes += hist.len().div_ceil(2) as u64;
                let mut prev_b: Option<u16> = None;
                for i in 0..h.count as usize {
                    let b = g.buckets[h.first as usize + i];
                    if b > 255 {
                        return Err(fail(format!("preflop head {head_idx} has bucket={b} > 255")));
                    }
                    if let Some(pb) = prev_b {
                        if b <= pb {
                            return Err(fail(format!("preflop head {head_idx} buckets not strictly ascending ({pb} then {b})")));
                        }
                    }
                    prev_b = Some(b);
                    let probs = g.probs(h, i);
                    if probs.len() != k {
                        return Err(fail(format!("preflop head {head_idx} bucket {b} probs len {} != {k}", probs.len())));
                    }
                    if is_exact_uniform(probs) {
                        pf_uniform += 1;
                    } else if exact_pure_index(probs).is_some() {
                        pf_pure += 1;
                    } else {
                        pf_mixed += 1;
                        n_pf_mixed_vals += k as u64;
                    }
                }
            }
        }

        if n_post_mixed_vals >= POST_VAL_OFF_LIMIT {
            return Err(fail(format!("post_vals {n_post_mixed_vals} >= 2^28 ({POST_VAL_OFF_LIMIT})")));
        }
        if n_pf_heads >= u64::from(u32::MAX) {
            return Err(fail(format!("n_pf_heads {n_pf_heads} overflows u32")));
        }
        if n_pf_infosets > u64::from(u32::MAX) {
            return Err(fail(format!("n_pf_infosets {n_pf_infosets} overflows u32")));
        }
        if n_pf_hist_bytes > u64::from(u32::MAX) {
            return Err(fail(format!("n_pf_hist_bytes {n_pf_hist_bytes} overflows u32")));
        }
        if n_pf_mixed_vals > u64::from(u32::MAX) {
            return Err(fail(format!("n_pf_mixed_vals {n_pf_mixed_vals} overflows u32")));
        }
        if g.heads.len() >= u32::MAX as usize {
            return Err(fail(format!("total heads {} overflows u32", g.heads.len())));
        }
        let n_infosets = n_pf_infosets + n_post_infosets;
        if n_infosets != g.len() as u64 {
            return Err(fail(format!("infoset count mismatch: {n_infosets} != {}", g.len())));
        }

        // Pass 2: build preflop (exact nibble-packed keys + Robin-Hood index) and postflop
        // (flat 16B Robin-Hood slots at ~85% load with independent 62-bit h2 tags).
        let pf_cap: usize = if n_pf_heads == 0 {
            0
        } else {
            let n = n_pf_heads as usize;
            n + n / 3 + 1
        };
        let post_cap: usize = if n_post_heads == 0 {
            0
        } else {
            let n = n_post_heads as usize;
            n.checked_mul(20)
                .map(|x| x / 17 + 1)
                .ok_or_else(|| fail("post_cap overflow".to_string()))?
        };

        let mut pf_index = vec![0u32; pf_cap];
        let mut pf_psls = vec![0u32; pf_cap];
        let mut pf_heads: Vec<PfHead> = Vec::with_capacity(n_pf_heads as usize);
        let mut pf_hists: Vec<u8> = Vec::with_capacity(n_pf_hist_bytes as usize);
        let mut pf_buckets: Vec<u8> = Vec::with_capacity(n_pf_infosets as usize);
        let mut pf_codes: Vec<u8> = vec![0u8; (n_pf_infosets as usize).div_ceil(2)];
        let mut pf_vals: Vec<f32> = Vec::with_capacity(n_pf_mixed_vals as usize);

        let mut post_slots: Vec<PostSlot> = vec![PostSlot::default(); post_cap];
        let mut post_psls: Vec<u32> = vec![0u32; post_cap];
        let mut post_owner: Vec<u32> = vec![0u32; post_cap];
        let mut post_vals: Vec<f32> = Vec::with_capacity(n_post_mixed_vals as usize);

        for (head_idx, h) in g.heads.iter().enumerate() {
            let k = h.actions as usize;
            let hist = g.hist(h);
            let is_post = hist.contains(&TOKEN_STREET_SEP);

            if is_post {
                let (h1, h2) = postflop_hashes_split(hist, &[]);
                let home = slot(h1, post_cap);
                let tag62 = h2 >> 2;
                let start_val_off = post_vals.len() as u64;
                let mut codes36: u64 = 0;
                let mut any_mixed = false;
                for i in 0..h.count as usize {
                    let b = g.buckets[h.first as usize + i];
                    let probs = g.probs(h, i);
                    let code: u64 = if is_exact_uniform(probs) {
                        u64::from(POST_CODE_UNIFORM)
                    } else if let Some(best) = exact_pure_index(probs) {
                        2 + best as u64
                    } else {
                        post_vals.extend_from_slice(probs);
                        any_mixed = true;
                        u64::from(POST_CODE_MIXED)
                    };
                    codes36 |= code << (u32::from(b) * 3);
                }
                let val_off = if any_mixed { start_val_off } else { 0 };
                let entry = PostSlot::new(codes36, k, val_off, tag62);

                // Robin-Hood insertion into `post_slots`.
                let mut cur_slot = entry;
                let mut cur_owner = (head_idx + 1) as u32;
                let mut dist: u32 = 0;
                let mut idx = home;
                loop {
                    if post_slots[idx].is_empty() {
                        post_slots[idx] = cur_slot;
                        post_psls[idx] = dist;
                        post_owner[idx] = cur_owner;
                        break;
                    }
                    if post_psls[idx] < dist {
                        std::mem::swap(&mut post_slots[idx], &mut cur_slot);
                        std::mem::swap(&mut post_psls[idx], &mut dist);
                        std::mem::swap(&mut post_owner[idx], &mut cur_owner);
                    }
                    idx += 1;
                    if idx == post_cap {
                        idx = 0;
                    }
                    dist += 1;
                }
            } else {
                let pf_head_idx = pf_heads.len();
                let hist_off = pf_hists.len() as u32;
                // Pack 4-bit nibbles (2 tokens/byte, low nibble first; unused odd high nibble is 0).
                let mut j = 0;
                while j < hist.len() {
                    let lo = hist[j] & 0x0f;
                    let hi = if j + 1 < hist.len() { hist[j + 1] & 0x0f } else { 0 };
                    pf_hists.push(lo | (hi << 4));
                    j += 2;
                }
                let first = pf_buckets.len() as u32;
                let start_val_off = pf_vals.len() as u32;
                let mut any_mixed = false;
                for i in 0..h.count as usize {
                    let b = g.buckets[h.first as usize + i] as u8;
                    let probs = g.probs(h, i);
                    let global_i = pf_buckets.len();
                    pf_buckets.push(b);
                    let code: u8 = if is_exact_uniform(probs) {
                        PF_CODE_UNIFORM
                    } else if let Some(best) = exact_pure_index(probs) {
                        1 + best as u8
                    } else {
                        pf_vals.extend_from_slice(probs);
                        any_mixed = true;
                        PF_CODE_MIXED
                    };
                    if (global_i & 1) == 0 {
                        pf_codes[global_i >> 1] = code & 0x0f;
                    } else {
                        pf_codes[global_i >> 1] |= (code & 0x0f) << 4;
                    }
                }
                pf_heads.push(PfHead {
                    hist_off,
                    first,
                    val_off: if any_mixed { start_val_off } else { 0 },
                    count_minus_1: (h.count - 1) as u8,
                    hist_len: hist.len() as u8,
                    actions: k as u8,
                    pad: 0,
                });

                // Robin-Hood insertion into `pf_index`.
                let home = slot(pf_hash_split(hist, &[]), pf_cap);
                let mut cur_val = (pf_head_idx + 1) as u32;
                let mut dist: u32 = 0;
                let mut idx = home;
                loop {
                    if pf_index[idx] == 0 {
                        pf_index[idx] = cur_val;
                        pf_psls[idx] = dist;
                        break;
                    }
                    if pf_psls[idx] < dist {
                        std::mem::swap(&mut pf_index[idx], &mut cur_val);
                        std::mem::swap(&mut pf_psls[idx], &mut dist);
                    }
                    idx += 1;
                    if idx == pf_cap {
                        idx = 0;
                    }
                    dist += 1;
                }
            }
        }

        debug_assert_eq!(pf_heads.len() as u64, n_pf_heads);
        debug_assert_eq!(pf_buckets.len() as u64, n_pf_infosets);
        debug_assert_eq!(pf_vals.len() as u64, n_pf_mixed_vals);
        debug_assert_eq!(post_vals.len() as u64, n_post_mixed_vals);

        let pf_max_psl: u32 = pf_index
            .iter()
            .zip(&pf_psls)
            .filter(|(&v, _)| v != 0)
            .map(|(_, &d)| d)
            .max()
            .unwrap_or(0);
        let max_psl: u32 = post_slots
            .iter()
            .zip(&post_psls)
            .filter(|(s, _)| !s.is_empty())
            .map(|(_, &d)| d)
            .max()
            .unwrap_or(0);

        // Build-time zero-collision & reachability proof over ALL postflop keys:
        // Every postflop head MUST be the FIRST tag match along its probe sequence within `0..=max_psl`.
        // This proves BOTH 0 `(home, h2)` collisions AND 0 probe-path tag shadows!
        for (head_idx, h) in g.heads.iter().enumerate() {
            let hist = g.hist(h);
            if !hist.contains(&TOKEN_STREET_SEP) {
                continue;
            }
            let expected_owner = (head_idx + 1) as u32;
            let (h1, h2) = postflop_hashes_split(hist, &[]);
            let tag62 = h2 >> 2;
            let mut s = slot(h1, post_cap);
            let mut matched = false;
            for _ in 0..=max_psl {
                let entry = post_slots[s];
                if entry.is_empty() {
                    return Err(fail(format!(
                        "internal error: postflop head {head_idx} hit empty slot before finding itself"
                    )));
                }
                if entry.tag() == tag62 {
                    if post_owner[s] != expected_owner {
                        return Err(fail(format!(
                            "internal (slot, h2) collision detected: head {head_idx} collided with head {}",
                            post_owner[s] - 1
                        )));
                    }
                    matched = true;
                    break;
                }
                s += 1;
                if s == post_cap {
                    s = 0;
                }
            }
            if !matched {
                return Err(fail(format!(
                    "internal error: postflop head {head_idx} not reached within max_psl={max_psl}"
                )));
            }
        }

        // Also verify preflop reachability within `pf_max_psl` (exact keys).
        let mut pf_seen = 0usize;
        for h in g.heads.iter() {
            let hist = g.hist(h);
            if hist.contains(&TOKEN_STREET_SEP) {
                continue;
            }
            let expected_val = (pf_seen + 1) as u32;
            pf_seen += 1;
            let mut s = slot(pf_hash_split(hist, &[]), pf_cap);
            let mut matched = false;
            for _ in 0..=pf_max_psl {
                let v = pf_index[s];
                if v == 0 {
                    return Err(fail(format!(
                        "internal error: preflop head {} hit empty slot",
                        expected_val - 1
                    )));
                }
                let ph = &pf_heads[(v - 1) as usize];
                if ph.hist_len as usize == hist.len()
                    && eq_nibbles_split(&pf_hists, ph.hist_off as usize, hist.len(), hist, &[])
                {
                    if v != expected_val {
                        return Err(fail(format!(
                            "duplicate preflop history detected: {} vs {}",
                            v - 1,
                            expected_val - 1
                        )));
                    }
                    matched = true;
                    break;
                }
                s += 1;
                if s == pf_cap {
                    s = 0;
                }
            }
            if !matched {
                return Err(fail(format!(
                    "internal error: preflop head {} not reached within pf_max_psl={pf_max_psl}",
                    expected_val - 1
                )));
            }
        }

        drop((pf_psls, post_psls, post_owner));

        // Write 192-byte header + 8 stores (every section 16-byte aligned) + tail.
        let stores: [(&[u8], usize); 8] = [
            (as_bytes(&pf_index), pf_index.len()),
            (as_bytes(&pf_heads), pf_heads.len()),
            (as_bytes(&pf_hists), pf_hists.len()),
            (as_bytes(&pf_buckets), pf_buckets.len()),
            (as_bytes(&pf_codes), pf_codes.len()),
            (as_bytes(&pf_vals), pf_vals.len()),
            (as_bytes(&post_slots), post_slots.len()),
            (as_bytes(&post_vals), post_vals.len()),
        ];

        let mut offsets = [0u64; 9];
        let mut at = NRSTRAT2_HEADER as u64;
        for (i, (bytes, _)) in stores.iter().enumerate() {
            offsets[i] = at;
            at = (at + bytes.len() as u64).div_ceil(16) * 16;
        }
        offsets[8] = at;
        let total_bytes = offsets[8] + tail.len() as u64;

        w.write_all(&MAGIC_V2)?;
        w.write_all(&NRSTRAT2_VERSION.to_le_bytes())?;
        w.write_all(&NRSTRAT2_FLAGS_F32_LE.to_le_bytes())?;
        w.write_all(&n_infosets.to_le_bytes())?;
        w.write_all(&n_pf_infosets.to_le_bytes())?;
        w.write_all(&n_post_infosets.to_le_bytes())?;
        w.write_all(&max_psl.to_le_bytes())?;
        w.write_all(&pf_max_psl.to_le_bytes())?;
        for (_, len) in &stores {
            w.write_all(&(*len as u64).to_le_bytes())?;
        }
        for o in offsets {
            w.write_all(&o.to_le_bytes())?;
        }
        w.write_all(&(tail.len() as u64).to_le_bytes())?;

        const PAD16: [u8; 16] = [0u8; 16];
        for (i, (bytes, _)) in stores.iter().enumerate() {
            w.write_all(bytes)?;
            let pad = (offsets[i + 1] - (offsets[i] + bytes.len() as u64)) as usize;
            if pad > 0 {
                w.write_all(&PAD16[..pad])?;
            }
        }
        w.write_all(tail)?;

        Ok(NrStrat2Stats {
            n_pf_heads,
            n_post_heads,
            n_pf_infosets,
            n_post_infosets,
            n_infosets,
            pf_uniform,
            pf_pure,
            pf_mixed,
            post_uniform,
            post_pure,
            post_mixed,
            pf_vals_len: pf_vals.len() as u64,
            post_vals_len: post_vals.len() as u64,
            pf_index_len: pf_index.len() as u64,
            post_slots_len: post_slots.len() as u64,
            pf_max_psl,
            max_psl,
            collisions: 0,
            bounds_violations: 0,
            total_bytes,
        })
    }

    /// Exhaustively verifies EVERY infoset in `self` (`NRSTRAT1`) against `v2` (`NRSTRAT2`) for
    /// exact `to_bits()` equality on every action probability, plus `absent_probes` random
    /// absent-key lookups asserting `None` (0 false hits).
    pub fn verify_v2_exhaustive(
        &self,
        v2: &StrategyMap,
        absent_probes: usize,
        seed: u64,
    ) -> Result<VerifyV2Report, String> {
        let t0 = Instant::now();
        if !self.loose.is_empty() {
            return Err("v1 map has unfrozen loose inserts".to_string());
        }
        let g1 = match &self.groups {
            Groups::V1(g) => g,
            Groups::V2(_) => return Err("source map must be NRSTRAT1, got NRSTRAT2".to_string()),
        };
        let g2 = match &v2.groups {
            Groups::V2(g) => g,
            Groups::V1(_) => return Err("target map must be NRSTRAT2, got NRSTRAT1".to_string()),
        };
        let total_infosets = g1.len() as u64;
        if total_infosets != g2.total_infosets {
            return Err(format!(
                "infoset count mismatch: v1 has {total_infosets}, v2 has {}",
                g2.total_infosets
            ));
        }

        // Parallel exhaustive check of all infosets in v1 against v2 (bit-exact `to_bits()`).
        let (checked_infosets, split_checked, mismatches, first_err) = g1
            .heads
            .par_chunks(16_384)
            .enumerate()
            .map(|(chunk_idx, chunk)| {
                let mut checked = 0u64;
                let mut split_ok = 0u64;
                let mut bad = 0u64;
                let mut err: Option<String> = None;
                for (local_idx, h) in chunk.iter().enumerate() {
                    let hist = g1.hist(h);
                    let check_split = ((chunk_idx * 16_384 + local_idx) & 1023) == 0;
                    let mid = hist.len() / 2;
                    for i in 0..h.count as usize {
                        let bucket = g1.buckets[h.first as usize + i];
                        let expected = g1.probs(h, i);
                        let got = v2.get_split(hist, &[], bucket);
                        let exact = match got {
                            Some(s) if s.len() == expected.len() => {
                                s.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits())
                            }
                            _ => false,
                        };
                        if !exact {
                            bad += 1;
                            if err.is_none() {
                                err = Some(format!(
                                    "mismatch at bucket={bucket} hist={hist:?}: expected={expected:?}, got={got:?}"
                                ));
                            }
                        }
                        if check_split {
                            let got_split = v2.get_split(&hist[..mid], &hist[mid..], bucket);
                            let split_exact = match got_split {
                                Some(s) if s.len() == expected.len() => {
                                    s.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits())
                                }
                                _ => false,
                            };
                            if !split_exact {
                                bad += 1;
                                if err.is_none() {
                                    err = Some(format!(
                                        "get_split mismatch at bucket={bucket} hist={hist:?} mid={mid}"
                                    ));
                                }
                            } else {
                                split_ok += 1;
                            }
                        }
                        checked += 1;
                    }
                }
                (checked, split_ok, bad, err)
            })
            .reduce(
                || (0, 0, 0, None),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3.or(b.3)),
            );

        if mismatches > 0 {
            return Err(format!(
                "exhaustive verification failed: {mismatches} mismatches out of {checked_infosets} infosets (first: {})",
                first_err.unwrap_or_default()
            ));
        }
        if checked_infosets != total_infosets {
            return Err(format!(
                "checked {checked_infosets} infosets, expected {total_infosets}"
            ));
        }

        // Parallel random absent-key probes asserting `v2.get_split(...) == None`.
        let n_tasks = 64usize.min(absent_probes.max(1));
        let base_per_task = absent_probes / n_tasks;
        let rem_tasks = absent_probes % n_tasks;
        let (absent_probed, false_hits, first_fp) = (0..n_tasks)
            .into_par_iter()
            .map(|task_idx| {
                let target = base_per_task + usize::from(task_idx < rem_tasks);
                let mut rng = SmallRng::seed_from_u64(
                    seed ^ (task_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA85E_7700,
                );
                let mut hist = Vec::with_capacity(48);
                let mut probed = 0u64;
                let mut hits = 0u64;
                let mut fp: Option<String> = None;
                while (probed as usize) < target {
                    hist.clear();
                    let kind = rng.random_range(0..100u32);
                    let bucket: u16 = if kind < 25 {
                        // Preflop candidate (no TOKEN_STREET_SEP)
                        let len = rng.random_range(1..=22usize);
                        for _ in 0..len {
                            hist.push(rng.random_range(0..15u8));
                        }
                        if rng.random_range(0..4u32) == 0 {
                            hist.push(0); // explicit trailing Fold=0 probe
                        }
                        rng.random_range(0..169u16)
                    } else if kind < 90 {
                        // Postflop candidate (1..=3 street separators)
                        let streets = rng.random_range(1..=3usize);
                        let len = rng.random_range(4..=39usize);
                        for _ in 0..len {
                            hist.push(rng.random_range(0..12u8));
                        }
                        for _ in 0..streets {
                            let pos = rng.random_range(0..len);
                            hist[pos] = TOKEN_STREET_SEP;
                        }
                        rng.random_range(0..12u16)
                    } else {
                        // Adversarial / boundary shapes (out-of-range buckets, long hists, leaf tokens)
                        let len = rng.random_range(0..=45usize);
                        for _ in 0..len {
                            hist.push(rng.random_range(0..=16u8));
                        }
                        if rng.random_range(0..2u32) == 0 {
                            rng.random_range(12..512u16)
                        } else {
                            rng.random_range(0..12u16)
                        }
                    };
                    if self.get_split(&hist, &[], bucket).is_some() {
                        continue;
                    }
                    probed += 1;
                    if let Some(s) = v2.get_split(&hist, &[], bucket) {
                        hits += 1;
                        if fp.is_none() {
                            fp = Some(format!(
                                "false hit on absent key bucket={bucket} hist={hist:?}: got={s:?}"
                            ));
                        }
                    }
                }
                (probed, hits, fp)
            })
            .reduce(
                || (0, 0, None),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2.or(b.2)),
            );

        if false_hits > 0 {
            return Err(format!(
                "absent-key verification failed: {false_hits} false hits out of {absent_probed} probes (first: {})",
                first_fp.unwrap_or_default()
            ));
        }

        Ok(VerifyV2Report {
            checked_infosets,
            total_infosets,
            mismatches,
            split_checked,
            absent_probed,
            false_hits,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        })
    }

    /// Locks the file this map is read in place from in RAM (`mlock`), so other processes' memory pressure cannot page it
    /// out: true once locked, false for a map read into memory, which has no file to lock. Locking reads every page in,
    /// and a second process that maps the same file shares those pages.
    pub fn lock_in_ram(&self) -> std::io::Result<bool> {
        self.groups.lock_in_ram()
    }

    /// The map in the file at `path`, read in place (`NRSTRAT1` or `NRSTRAT2`), and the tail written
    /// after it. A file that is not a valid mapped strategies file, or is cut short, is an error.
    pub fn map(path: &str) -> std::io::Result<(StrategyMap, Vec<u8>)> {
        let bad = |what: &str| std::io::Error::other(format!("{path}: not a mapped strategies file ({what})"));
        let file = std::fs::File::open(path)?;
        // SAFETY: the file is only read; a blueprint file is written once, then served.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        if map.len() < 8 {
            return Err(bad("magic"));
        }
        if map[..8] == MAGIC {
            map_v1(path, map)
        } else if map[..8] == MAGIC_V2 {
            map_v2(path, map)
        } else {
            Err(bad("magic"))
        }
    }
}

fn map_v1(path: &str, map: memmap2::Mmap) -> std::io::Result<(StrategyMap, Vec<u8>)> {
    let bad = |what: &str| std::io::Error::other(format!("{path}: not a mapped strategies file ({what})"));
    if map.len() < HEADER || map[..8] != MAGIC {
        return Err(bad("magic"));
    }
    let word = |i: usize| u64::from_le_bytes(map[8 + 8 * i..16 + 8 * i].try_into().expect("8 bytes"));
    let lens: Vec<usize> = (0..6).map(|i| word(i) as usize).collect();
    let offsets: Vec<usize> = (6..13).map(|i| word(i) as usize).collect();
    let tail_len = word(13) as usize;
    let sizes = [4, std::mem::size_of::<Head>(), 1, 2, 4, 4];
    for i in 0..6 {
        let end = lens[i].checked_mul(sizes[i]).and_then(|bytes| offsets[i].checked_add(bytes));
        if offsets[i] % 8 != 0 || end.is_none_or(|e| e > map.len()) {
            return Err(bad("a store past the end"));
        }
    }
    if offsets[6].checked_add(tail_len).is_none_or(|end| end > map.len()) {
        return Err(bad("the tail past the end"));
    }
    let base = map.as_ptr();
    let tail = map[offsets[6]..offsets[6] + tail_len].to_vec();
    // SAFETY: each store lies inside the mapping (checked above), starts 8-byte aligned on a page-aligned base, and
    // holds types every bit pattern of which is valid; `NrStrat1Groups::map` keeps the mapping alive as long as the stores.
    let groups = unsafe {
        NrStrat1Groups {
            index: mapped_store(base, offsets[0], lens[0]),
            heads: mapped_store(base, offsets[1], lens[1]),
            hists: mapped_store(base, offsets[2], lens[2]),
            buckets: mapped_store(base, offsets[3], lens[3]),
            floats: mapped_store(base, offsets[4], lens[4]),
            starts: mapped_store(base, offsets[5], lens[5]),
            map: Some(Arc::new(map)),
        }
    };
    if groups.heads.iter().any(|h| (h.first + u64::from(h.count)) as usize > groups.buckets.len()) {
        return Err(bad("a history past its buckets"));
    }
    Ok((StrategyMap { groups: Groups::V1(groups), loose: Loose::with_capacity(0), added: 0 }, tail))
}

fn map_v2(path: &str, map: memmap2::Mmap) -> std::io::Result<(StrategyMap, Vec<u8>)> {
    let bad = |what: &str| std::io::Error::other(format!("{path}: invalid NRSTRAT2 file ({what})"));
    if map.len() < NRSTRAT2_HEADER || map[..8] != MAGIC_V2 {
        return Err(bad("header/magic"));
    }
    let rd_u32 = |at: usize| u32::from_le_bytes(map[at..at + 4].try_into().expect("4 bytes"));
    let rd_u64 = |at: usize| u64::from_le_bytes(map[at..at + 8].try_into().expect("8 bytes"));

    let version = rd_u32(8);
    if version != NRSTRAT2_VERSION {
        return Err(bad("unsupported version"));
    }
    let flags = rd_u32(12);
    if flags != NRSTRAT2_FLAGS_F32_LE {
        return Err(bad("unsupported flags"));
    }
    let total_infosets = rd_u64(16);
    let pf_infosets = rd_u64(24);
    let post_infosets = rd_u64(32);
    let max_psl = rd_u32(40);
    let pf_max_psl = rd_u32(44);

    if pf_infosets.checked_add(post_infosets) != Some(total_infosets) {
        return Err(bad("infoset totals inconsistent"));
    }

    let mut lens = [0usize; 8];
    for i in 0..8 {
        lens[i] = usize::try_from(rd_u64(48 + 8 * i)).map_err(|_| bad("len overflow"))?;
    }
    let mut offsets = [0usize; 9];
    for i in 0..9 {
        offsets[i] = usize::try_from(rd_u64(112 + 8 * i)).map_err(|_| bad("offset overflow"))?;
    }
    let tail_len = usize::try_from(rd_u64(184)).map_err(|_| bad("tail len overflow"))?;

    let sizes = [
        std::mem::size_of::<u32>(),
        std::mem::size_of::<PfHead>(),
        1usize,
        1usize,
        1usize,
        std::mem::size_of::<f32>(),
        std::mem::size_of::<PostSlot>(),
        std::mem::size_of::<f32>(),
    ];
    for i in 0..8 {
        let byte_len = lens[i].checked_mul(sizes[i]).ok_or_else(|| bad("store byte length overflow"))?;
        let end = offsets[i].checked_add(byte_len).ok_or_else(|| bad("store end overflow"))?;
        if offsets[i] < NRSTRAT2_HEADER || offsets[i] % 16 != 0 || end > map.len() {
            return Err(bad("a store misaligned or past the end"));
        }
    }
    let tail_end = offsets[8].checked_add(tail_len).ok_or_else(|| bad("tail end overflow"))?;
    if offsets[8] < NRSTRAT2_HEADER || offsets[8] % 16 != 0 || tail_end > map.len() {
        return Err(bad("the tail misaligned or past the end"));
    }

    if (lens[0] == 0 && pf_max_psl != 0) || (lens[0] > 0 && (pf_max_psl as usize) >= lens[0]) {
        return Err(bad("invalid pf_max_psl"));
    }
    if (lens[6] == 0 && max_psl != 0) || (lens[6] > 0 && (max_psl as usize) >= lens[6]) {
        return Err(bad("invalid max_psl"));
    }
    if lens[3] as u64 != pf_infosets || lens[4] < lens[3].div_ceil(2) {
        return Err(bad("preflop bucket/code store size mismatch"));
    }
    if lens[7] as u64 >= POST_VAL_OFF_LIMIT {
        return Err(bad("post_vals exceeds 28-bit limit"));
    }

    let base = map.as_ptr();
    if (base as usize) % 16 != 0 {
        return Err(bad("mmap base not 16-byte aligned"));
    }
    let tail = map[offsets[8]..tail_end].to_vec();

    // SAFETY: every store lies within the mapping (checked above), starts at an explicit 16-byte-aligned
    // offset from a 16-byte-aligned page base (`align_of::<PfHead>() == 16`, `align_of::<PostSlot>() == 16`),
    // and holds plain integer/float structs where every bit pattern is valid; `NrStrat2Groups::map` keeps
    // the mapping alive for as long as the stores exist.
    let groups = unsafe {
        NrStrat2Groups {
            pf_index: mapped_store(base, offsets[0], lens[0]),
            pf_heads: mapped_store(base, offsets[1], lens[1]),
            pf_hists: mapped_store(base, offsets[2], lens[2]),
            pf_buckets: mapped_store(base, offsets[3], lens[3]),
            pf_codes: mapped_store(base, offsets[4], lens[4]),
            pf_vals: mapped_store(base, offsets[5], lens[5]),
            post_slots: mapped_store(base, offsets[6], lens[6]),
            post_vals: mapped_store(base, offsets[7], lens[7]),
            total_infosets,
            pf_infosets,
            post_infosets,
            pf_max_psl,
            max_psl,
            map: Some(Arc::new(map)),
        }
    };

    // Validate preflop index & heads (tiny: ~1.98M heads, < 3 ms) so lookups cannot go out of bounds.
    let n_pf_heads = groups.pf_heads.len();
    if groups.pf_index.iter().any(|&v| (v as usize) > n_pf_heads) {
        return Err(bad("pf_index references out-of-range head"));
    }
    for h in groups.pf_heads.iter() {
        if !(2..=16).contains(&h.actions) || h.pad != 0 {
            return Err(bad("pf_head invalid actions or pad"));
        }
        let count = h.count_minus_1 as usize + 1;
        if (h.first as usize).checked_add(count).is_none_or(|e| e > groups.pf_buckets.len()) {
            return Err(bad("pf_head past pf_buckets"));
        }
        if h.actions > 6 {
            let first = h.first as usize;
            for j in 0..count {
                if pf_code(&groups.pf_codes, first + j) != PF_CODE_MIXED {
                    return Err(bad("pf_head with actions > 6 must use PF_CODE_MIXED"));
                }
            }
        }
        let nib_bytes = (h.hist_len as usize).div_ceil(2);
        if (h.hist_off as usize).checked_add(nib_bytes).is_none_or(|e| e > groups.pf_hists.len()) {
            return Err(bad("pf_head past pf_hists"));
        }
        if (h.val_off as usize) > groups.pf_vals.len() {
            return Err(bad("pf_head past pf_vals"));
        }
    }

    Ok((StrategyMap { groups: Groups::V2(groups), loose: Loose::with_capacity(0), added: 0 }, tail))
}

/// Infosets one record each in an arena, behind thin pointers: the inserts a map takes after
/// it was laid out by history.
struct Loose {
    table: HashTable<Record<4>>,
    arena: Arena,
    hasher: ahash::RandomState,
}

impl Loose {
    fn with_capacity(n: usize) -> Self {
        Loose { table: HashTable::with_capacity(n), arena: Arena::new(), hasher: ahash::RandomState::new() }
    }

    fn len(&self) -> usize {
        self.table.len()
    }

    fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    fn get(&self, key: &[u8]) -> Option<&[f32]> {
        let hash = self.hasher.hash_one(key);
        self.table.find(hash, |r| r.key() == key).map(|r| r.floats())
    }

    /// `key`'s probabilities, in place of any it had; true when `key` was not there.
    fn insert(&mut self, key: &[u8], probs: &[f32]) -> bool {
        let Loose { table, arena, hasher } = self;
        let hash = hasher.hash_one(key);
        let mut fresh = Record::new_in(arena, key, probs.len());
        fresh.floats_mut().copy_from_slice(probs);
        match table.find_mut(hash, |r| r.key() == key) {
            Some(r) => {
                *r = fresh;
                false
            }
            None => {
                table.insert_unique(hash, fresh, |r| hasher.hash_one(r.key()));
                true
            }
        }
    }

    fn iter(&self) -> impl Iterator<Item = (&[u8], &[f32])> {
        self.table.iter().map(|r| (r.key(), r.floats()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cfr::make_key;

    fn temp_path(tag: &str) -> String {
        std::env::temp_dir()
            .join(format!("strategies-{tag}-{}.map", std::process::id()))
            .to_str()
            .expect("utf-8 temp path")
            .to_string()
    }

    fn entries() -> Vec<(Vec<u8>, Vec<f32>)> {
        let mut out = Vec::new();
        for h in 0..40u8 {
            // the history's first byte tells it apart from every other one
            let hist: Vec<u8> = std::iter::once(h).chain((0..h % 7).map(|t| t.wrapping_mul(h))).collect();
            for bucket in [700u16, 3, 256, 0, 65_535, 41] {
                if (bucket as u32 + h as u32) % 3 == 0 {
                    continue;
                }
                // one history in five has infosets of different action counts
                let n = if h % 5 == 0 { 1 + (bucket % 4) as usize } else { 3 };
                let probs: Vec<f32> = (0..n).map(|a| (a as f32 + 1.0) / (bucket as f32 + h as f32 + 7.0)).collect();
                out.push((make_key(bucket, &hist).into_vec(), probs));
            }
        }
        out
    }

    #[test]
    fn a_map_laid_out_by_history_returns_every_infoset_bit_for_bit() {
        let all = entries();
        let map: StrategyMap = all.clone().into_iter().collect();
        assert!(map.loose.is_empty());
        assert_eq!(map.len(), all.len());
        for (key, probs) in &all {
            assert_eq!(map.get(key), Some(&probs[..]), "key {key:?}");
            let (bucket, hist) = split(key).unwrap();
            let mid = hist.len() / 2;
            assert_eq!(map.get_split(&hist[..mid], &hist[mid..], bucket), Some(&probs[..]));
        }
        assert_eq!(map.get(&make_key(9, &[1, 2, 3])), None);
        assert_eq!(map.iter().count(), all.len());
        assert!(map.iter().all(|(key, probs)| all.iter().any(|(k, p)| *k == key && p[..] == *probs)));
    }

    #[test]
    fn a_map_written_and_read_back_is_the_same_and_keeps_the_old_file_layout() {
        let all = entries();
        let map: StrategyMap = all.clone().into_iter().collect();
        let bytes = bincode::serialize(&map).unwrap();
        let back: StrategyMap = bincode::deserialize(&bytes).unwrap();
        assert_eq!(back, map);
        // what the one-record-per-key map wrote: len, then (key, probabilities) entries
        let as_map: std::collections::HashMap<Vec<u8>, Vec<f32>> = bincode::deserialize(&bytes).unwrap();
        assert_eq!(as_map.len(), all.len());
        let old = bincode::serialize(&all.iter().cloned().collect::<std::collections::BTreeMap<_, _>>()).unwrap();
        let read: StrategyMap = bincode::deserialize(&old).unwrap();
        assert_eq!(read, map);
    }

    #[test]
    fn inserts_after_the_layout_shadow_it_until_a_freeze_folds_them_in() {
        let all = entries();
        let mut map: StrategyMap = all.clone().into_iter().collect();
        let (key, _) = &all[5];
        map.insert(key, &[0.5, 0.5]);
        map.insert(&make_key(12, &[9, 9]), &[1.0]);
        map.insert(&[4u8], &[0.25, 0.75]);
        assert_eq!(map.len(), all.len() + 2);
        assert_eq!(map.get(key), Some(&[0.5, 0.5][..]));
        assert_eq!(map.get(&[4u8]), Some(&[0.25, 0.75][..]));
        assert_eq!(map.get_split(&[9], &[9], 12), Some(&[1.0][..]));
        let before = map.clone();
        map.freeze();
        assert_eq!(map.len(), all.len() + 2);
        assert_eq!(map, before);
        assert_eq!(map.get(key), Some(&[0.5, 0.5][..]));
        assert_eq!(map.get(&make_key(12, &[9, 9])), Some(&[1.0][..]));
        assert_eq!(map.get(&[4u8]), Some(&[0.25, 0.75][..]));
        assert_eq!(map.loose.len(), 1, "a key too short for a bucket stays loose");
    }

    #[test]
    fn a_mapped_file_answers_every_infoset_bit_for_bit_and_keeps_its_tail() {
        let all = entries();
        let map: StrategyMap = all.clone().into_iter().collect();
        let path = temp_path("v1");
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        map.write_mapped(&mut f, b"the blueprint's other fields").unwrap();
        drop(f);
        assert!(StrategyMap::is_mapped_file(&path).unwrap());
        let (mapped, tail) = StrategyMap::map(&path).unwrap();
        assert_eq!(tail, b"the blueprint's other fields");
        assert!(mapped.groups.is_mapped());
        assert!(!mapped.is_v2());
        assert_eq!(mapped.len(), all.len());
        for (key, probs) in &all {
            let got = mapped.get(key).unwrap();
            assert!(got.iter().zip(probs).all(|(a, b)| a.to_bits() == b.to_bits()) && got.len() == probs.len());
        }
        assert_eq!(mapped.get(&make_key(9, &[1, 2, 3])), None);
        assert_eq!(mapped, map);
        assert!(mapped.lock_in_ram().unwrap(), "a mapped file locks in RAM");
        let (second, _) = StrategyMap::map(&path).unwrap();
        assert_eq!(second, map, "a second mapping of a locked file reads the same");
        assert!(!map.lock_in_ram().unwrap(), "a map in memory has no file to lock");
        // an insert into a mapped map shadows it, and a freeze lays both out in memory
        let mut grown = mapped.clone();
        grown.insert(&make_key(12, &[9, 9]), &[1.0]);
        assert_eq!(grown.get(&make_key(12, &[9, 9])), Some(&[1.0][..]));
        grown.freeze();
        assert!(!grown.groups.is_mapped());
        assert_eq!(grown.len(), all.len() + 1);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_file_cut_short_or_of_another_kind_is_refused() {
        let map: StrategyMap = entries().into_iter().collect();
        let mut bytes = Vec::new();
        map.write_mapped(&mut bytes, b"").unwrap();
        let path = temp_path("cut");
        std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
        assert!(StrategyMap::map(&path).is_err());
        std::fs::write(&path, b"not a strategies file at all, only words").unwrap();
        assert!(!StrategyMap::is_mapped_file(&path).unwrap());
        assert!(StrategyMap::map(&path).is_err());
        std::fs::remove_file(&path).unwrap();
        let mut loose = StrategyMap::default();
        loose.insert(&[4u8], &[1.0]);
        assert!(loose.write_mapped(&mut Vec::new(), b"").is_err());
    }

    #[test]
    fn a_map_filled_by_inserts_alone_answers_like_one_laid_out() {
        let all = entries();
        let mut map = StrategyMap::with_capacity(all.len());
        for (key, probs) in &all {
            map.insert(key, probs);
        }
        let laid: StrategyMap = all.into_iter().collect();
        assert_eq!(map, laid);
        map.freeze();
        assert_eq!(map, laid);
    }

    // -----------------------------------------------------------------------
    // NRSTRAT2-Flat16B-f32 Tests
    // -----------------------------------------------------------------------

    #[test]
    fn siphash24_split_is_invariant_across_all_splits_and_h1_h2_are_independent() {
        for len in 0..=48usize {
            let data: Vec<u8> = (0..len).map(|i| ((i * 7 + 3) % 16) as u8).collect();
            let (h1_full, h2_full) = postflop_hashes_split(&data, &[]);
            assert_ne!(h1_full, h2_full, "h1 and h2 must be independent");
            assert_ne!(h1_full, fixed_hash(&data), "h1 must not derive from fixed_hash");
            assert_ne!(h2_full, fixed_hash(&data), "h2 must not derive from fixed_hash");
            let pf_full = pf_hash_split(&data, &[]);
            for mid in 0..=len {
                let (h1, h2) = postflop_hashes_split(&data[..mid], &data[mid..]);
                assert_eq!(h1, h1_full, "h1 split mismatch len={len} mid={mid}");
                assert_eq!(h2, h2_full, "h2 split mismatch len={len} mid={mid}");
                assert_eq!(pf_hash_split(&data[..mid], &data[mid..]), pf_full);
            }
        }
        // Trailing Fold=0 must change both hashes!
        let (a1, a2) = postflop_hashes_split(&[1, 15, 2], &[]);
        let (b1, b2) = postflop_hashes_split(&[1, 15, 2, 0], &[]);
        assert_ne!(a1, b1);
        assert_ne!(a2, b2);
    }

    #[test]
    fn uniform_pure_neg_zero_and_postslot_bit_packing() {
        for k in 2..=6usize {
            assert_eq!(UNIFORM_SLICES[k].len(), k);
            assert_eq!(UNIFORM_SLICES[k][0].to_bits(), (1.0f32 / k as f32).to_bits());
            assert!(is_exact_uniform(UNIFORM_SLICES[k]));
            let mut near = UNIFORM_SLICES[k].to_vec();
            near[0] = f32::from_bits(near[0].to_bits() + 1);
            assert!(!is_exact_uniform(&near), "1 ULP off uniform must NOT encode as uniform");
            for best in 0..k {
                assert_eq!(exact_pure_index(PURE_SLICES[k][best]), Some(best));
                // Replacing any +0.0 with -0.0 MUST fail exact_pure_index!
                let mut neg = PURE_SLICES[k][best].to_vec();
                let other = (best + 1) % k;
                neg[other] = -0.0f32;
                assert_eq!(neg[other].to_bits(), (-0.0f32).to_bits());
                assert_eq!(exact_pure_index(&neg), None, "-0.0f32 must NOT encode as pure");
            }
        }

        // Max boundary test for PostSlot: 28-bit val_off max + 62-bit tag max + all 12 buckets mixed.
        let max_off = POST_VAL_OFF_LIMIT - 1;
        let max_tag = (1u64 << 62) - 1;
        let mut codes36 = 0u64;
        for b in 0..12u32 {
            codes36 |= u64::from(POST_CODE_MIXED) << (b * 3);
        }
        let s = PostSlot::new(codes36, 4, max_off, max_tag);
        assert!(!s.is_empty());
        assert_eq!(s.val_off(), max_off as usize);
        assert_eq!(s.tag(), max_tag);
        for b in 0..12u16 {
            assert_eq!(s.bucket_code(b), POST_CODE_MIXED);
            let below = (1u64 << (u32::from(b) * 3)) - 1;
            let idx = ((s.lo >> 2) & (s.lo >> 1) & (!s.lo) & POST_MIXED_LANE_MASK & below).count_ones();
            assert_eq!(idx, u32::from(b));
        }
    }

    #[test]
    fn nrstrat2_roundtrip_uniform_pure_neg_zero_mixed_and_trailing_fold() {
        let mut v1 = StrategyMap::default();

        // Preflop: empty hist (UTG open), single Fold=0, [1], [1, 0], [1, 0, 0] (nibble length disambiguation!),
        // plus k=2..=6, exact uniform, exact pure, -0.0f32 (must go to mixed pool!), mixed, and bucket 255.
        let pf_cases: Vec<(u16, Vec<u8>, Vec<f32>)> = vec![
            (0, vec![], vec![1.0 / 6.0; 6]),                                        // exact uniform k=6
            (1, vec![], vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),                        // exact pure idx=1
            (2, vec![], vec![-0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),                       // -0.0 MUST stay -0.0!
            (255, vec![], vec![0.1, 0.2, 0.15, 0.25, 0.05, 0.25]),                  // mixed + bucket 255
            (5, vec![0], vec![0.5, 0.5]),                                           // single Fold=0, len=1
            (5, vec![0, 0], vec![1.0, 0.0]),                                        // [Fold, Fold], len=2
            (5, vec![1], vec![0.25, 0.75]),                                         // [1], len=1
            (5, vec![1, 0], vec![0.75, 0.25]),                                      // [1, Fold=0], len=2 (same 1st byte!)
            (5, vec![1, 0, 0], vec![0.0, 1.0]),                                     // [1, 0, 0], len=3
            (10, vec![3, 1, 2, 0, 4], vec![1.0 / 3.0; 3]),                          // uniform k=3
            (11, vec![3, 1, 2, 0, 4], vec![0.0, 0.0, 1.0]),                         // pure idx=2
            (12, vec![3, 1, 2, 0, 4], vec![0.0, -0.0, 1.0]),                        // -0.0 in k=3
            (13, vec![3, 1, 2, 0, 4], vec![f32::from_bits((1.0f32 / 3.0).to_bits() + 1), 1.0 / 3.0, 1.0 / 3.0]), // 1-ULP off uniform
        ];

        // Postflop: k=2, 3, 4; all 12 buckets (0..12); uniform, pure, -0.0f32, mixed, trailing Fold=0!
        let post_cases: Vec<(u16, Vec<u8>, Vec<f32>)> = vec![
            (0, vec![1, 15], vec![0.5, 0.5]),
            (1, vec![1, 15], vec![1.0, 0.0]),
            (2, vec![1, 15], vec![1.0, -0.0]),                                      // -0.0 MUST stay -0.0!
            (3, vec![1, 15], vec![0.3, 0.7]),
            (11, vec![1, 15], vec![0.0, 1.0]),
            (0, vec![1, 15, 0], vec![0.2, 0.8]),                                    // trailing Fold=0 vs [1, 15]
            (0, vec![1, 15, 1, 15, 2], vec![1.0 / 3.0; 3]),                         // turn uniform k=3
            (4, vec![1, 15, 1, 15, 2], vec![0.0, 1.0, 0.0]),                        // turn pure idx=1
            (5, vec![1, 15, 1, 15, 2], vec![-0.0, 1.0, 0.0]),                       // turn -0.0 -> mixed!
            (11, vec![1, 15, 1, 15, 2], vec![0.125, 0.375, 0.5]),                   // turn mixed
            (0, vec![1, 15, 1, 15, 1, 15, 3], vec![0.25, 0.25, 0.25, 0.25]),        // river uniform k=4
            (1, vec![1, 15, 1, 15, 1, 15, 3], vec![0.0, 0.0, 0.0, 1.0]),            // river pure idx=3
            (2, vec![1, 15, 1, 15, 1, 15, 3], vec![0.0, 0.0, -0.0, 1.0]),           // river -0.0 -> mixed!
            (3, vec![1, 15, 1, 15, 1, 15, 3], vec![0.1, 0.2, 0.3, 0.4]),            // river mixed
            (7, vec![1, 15, 1, 15, 1, 15, 3], vec![0.4, 0.3, 0.2, 0.1]),            // river mixed #2
            (11, vec![1, 15, 1, 15, 1, 15, 3], vec![0.05, 0.15, 0.25, 0.55]),       // river mixed #3
        ];

        for (b, h, p) in pf_cases.iter().chain(post_cases.iter()) {
            v1.insert(&make_key(*b, h), p);
        }
        v1.freeze();

        let path = temp_path("v2-rt");
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        let stats = v1.write_nrstrat2(&mut f, b"tail-meta-v2").unwrap();
        drop(f);

        assert_eq!(stats.collisions, 0);
        assert_eq!(stats.bounds_violations, 0);
        assert_eq!(stats.n_infosets, (pf_cases.len() + post_cases.len()) as u64);
        // Verify exact uniform/pure/mixed counts (proving -0.0f32 and 1-ULP off uniform went to mixed!):
        assert_eq!(stats.pf_uniform, 3);
        assert_eq!(stats.pf_pure, 4);
        assert_eq!(stats.pf_mixed, 6);
        assert_eq!(stats.post_uniform, 3);
        assert_eq!(stats.post_pure, 4);
        assert_eq!(stats.post_mixed, 9);

        assert!(StrategyMap::is_mapped_file(&path).unwrap());
        let (v2, tail) = StrategyMap::map(&path).unwrap();
        assert_eq!(tail, b"tail-meta-v2");
        assert!(v2.is_v2());
        assert!(v2.groups.is_mapped());
        assert_eq!(v2.len(), v1.len());
        assert!(v2.lock_in_ram().unwrap(), "NRSTRAT2 mlock must succeed");

        // Exact `to_bits()` equality on EVERY entry (including -0.0f32!) + every split point!
        for (b, h, expected) in pf_cases.iter().chain(post_cases.iter()) {
            let got = v2.get(&make_key(*b, h)).expect("present");
            assert_eq!(got.len(), expected.len());
            for (a, e) in got.iter().zip(expected) {
                assert_eq!(a.to_bits(), e.to_bits(), "bit mismatch at bucket={b} hist={h:?}");
            }
            for mid in 0..=h.len() {
                let got_s = v2.get_split(&h[..mid], &h[mid..], *b).expect("present split");
                assert!(got_s.iter().zip(expected).all(|(a, e)| a.to_bits() == e.to_bits()));
            }
        }

        // Trailing-0 absent checks: [1, 0, 0, 0] is absent, [1, 15, 0, 0] is absent, bucket 12 postflop absent
        assert_eq!(v2.get_split(&[1, 0, 0, 0], &[], 5), None);
        assert_eq!(v2.get_split(&[1, 15, 0, 0], &[], 0), None);
        assert_eq!(v2.get_split(&[1, 15], &[], 12), None);
        assert_eq!(v2.get_split(&[], &[], 256), None);

        // Exhaustive verifier + 10,000 random absent probes
        let rep = v1.verify_v2_exhaustive(&v2, 10_000, 0x1234_5678).unwrap();
        assert_eq!(rep.checked_infosets, v1.len() as u64);
        assert_eq!(rep.mismatches, 0);
        assert_eq!(rep.absent_probed, 10_000);
        assert_eq!(rep.false_hits, 0);

        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn nrstrat2_robin_hood_max_psl_and_miss_termination() {
        // Insert 2,000 postflop histories so load is ~85% and Robin-Hood swaps occur (max_psl >= 1).
        let mut v1 = StrategyMap::default();
        for i in 0..2_000u32 {
            let hist = [
                (i & 0x7) as u8,
                ((i >> 3) & 0x7) as u8,
                TOKEN_STREET_SEP,
                ((i >> 6) & 0x7) as u8,
                ((i >> 9) & 0x7) as u8,
            ];
            let k = 2 + (i % 3) as usize;
            let probs: Vec<f32> = if i % 4 == 0 {
                vec![1.0 / k as f32; k]
            } else if i % 4 == 1 {
                let mut p = vec![0.0; k];
                p[(i as usize) % k] = 1.0;
                p
            } else {
                (0..k).map(|a| (a as f32 + 1.0) / (k as f32 * (k as f32 + 1.0) / 2.0)).collect()
            };
            v1.insert(&make_key((i % 12) as u16, &hist), &probs);
        }
        v1.freeze();

        let path = temp_path("v2-rh");
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        let stats = v1.write_nrstrat2(&mut f, b"").unwrap();
        drop(f);

        assert_eq!(stats.n_post_heads, 2_000);
        assert_eq!(stats.collisions, 0);
        assert!(stats.max_psl >= 1, "expected Robin-Hood displacements, got max_psl={}", stats.max_psl);
        assert!(stats.max_psl < 32, "Robin-Hood max_psl should remain tight, got {}", stats.max_psl);

        let (v2, _) = StrategyMap::map(&path).unwrap();
        let info = v2.nrstrat2_info().unwrap();
        assert_eq!(info.max_psl, stats.max_psl);
        let rep = v1.verify_v2_exhaustive(&v2, 20_000, 0xCAFE_BABE).unwrap();
        assert_eq!(rep.checked_infosets, 2_000);
        assert_eq!(rep.mismatches, 0);
        assert_eq!(rep.false_hits, 0);

        std::fs::remove_file(&path).unwrap();

        // Direct proof that postflop misses terminate strictly at `probes > max_psl`:
        // Place a matching tag at `home + max_psl + 1` with non-empty filler slots in between.
        let target_hist = [1u8, TOKEN_STREET_SEP, 2];
        let cap = 16usize;
        let (h1, h2) = postflop_hashes_split(&target_hist, &[]);
        let home = slot(h1, cap);
        let tag62 = h2 >> 2;
        let filler_tag = tag62 ^ 1;
        let max_psl = 2u32;
        let mut slots = vec![PostSlot::default(); cap];
        for d in 0..=max_psl as usize {
            slots[(home + d) % cap] = PostSlot::new(u64::from(POST_CODE_UNIFORM), 2, 0, filler_tag);
        }
        // Put the matching tag strictly PAST max_psl (distance = max_psl + 1 = 3):
        slots[(home + max_psl as usize + 1) % cap] = PostSlot::new(u64::from(POST_CODE_UNIFORM), 2, 0, tag62);
        let g_bounded = NrStrat2Groups {
            pf_index: Store::Owned(Vec::new()),
            pf_heads: Store::Owned(Vec::new()),
            pf_hists: Store::Owned(Vec::new()),
            pf_buckets: Store::Owned(Vec::new()),
            pf_codes: Store::Owned(Vec::new()),
            pf_vals: Store::Owned(Vec::new()),
            post_slots: Store::Owned(slots),
            post_vals: Store::Owned(Vec::new()),
            total_infosets: 4,
            pf_infosets: 0,
            post_infosets: 4,
            pf_max_psl: 0,
            max_psl,
            map: None,
        };
        assert_eq!(
            g_bounded.get_postflop_split(0, &target_hist, &[]),
            None,
            "miss MUST stop at probes > max_psl without inspecting slot at distance max_psl + 1"
        );
        // Raising max_psl by 1 reaches that exact slot:
        let mut g_wider = g_bounded;
        g_wider.max_psl = max_psl + 1;
        assert_eq!(g_wider.get_postflop_split(0, &target_hist, &[]), Some(&[0.5f32, 0.5][..]));
    }

    #[test]
    fn nrstrat2_is_strictly_read_only() {
        let mut v1 = StrategyMap::default();
        v1.insert(&make_key(0, &[1, 15, 2]), &[0.25, 0.75]);
        v1.freeze();
        let path = temp_path("v2-ro");
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        v1.write_nrstrat2(&mut f, b"").unwrap();
        drop(f);
        let (v2, _) = StrategyMap::map(&path).unwrap();

        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = v2.iter().next();
        }))
        .is_err());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = bincode::serialize(&v2);
        }))
        .is_err());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = v2 == v1;
        }))
        .is_err());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = v1 == v2;
        }))
        .is_err());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut c = v2.clone();
            c.insert(&make_key(1, &[1]), &[0.5, 0.5]);
        }))
        .is_err());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut c = v2.clone();
            c.freeze();
        }))
        .is_err());
        assert!(v2.write_mapped(&mut Vec::new(), b"").is_err());
        assert!(v2.write_nrstrat2(&mut Vec::new(), b"").is_err());

        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn nrstrat2_bounds_and_corruption_guards_fail_loudly() {
        // 1. pf_bucket > 255 rejected
        let mut m = StrategyMap::default();
        m.insert(&make_key(256, &[1]), &[0.5, 0.5]);
        m.freeze();
        assert!(m.write_nrstrat2(&mut Vec::new(), b"").is_err());

        // 2. post_bucket >= 12 rejected
        let mut m = StrategyMap::default();
        m.insert(&make_key(12, &[1, TOKEN_STREET_SEP]), &[0.5, 0.5]);
        m.freeze();
        assert!(m.write_nrstrat2(&mut Vec::new(), b"").is_err());

        // 3. post_k > 4 rejected
        let mut m = StrategyMap::default();
        m.insert(&make_key(0, &[1, TOKEN_STREET_SEP]), &[0.2; 5]);
        m.freeze();
        assert!(m.write_nrstrat2(&mut Vec::new(), b"").is_err());

        // 4. pf_k = 7 (s3 preflop retrained roots) roundtrips bit-identically; pf_k = 17 rejected
        let mut m = StrategyMap::default();
        let p7 = [0.05f32, 0.10, 0.15, 0.20, 0.25, 0.15, 0.10];
        m.insert(&make_key(0, &[1]), &p7);
        m.freeze();
        let p7_path = temp_path("v2-pf7");
        {
            let mut f = std::io::BufWriter::new(std::fs::File::create(&p7_path).unwrap());
            m.write_nrstrat2(&mut f, b"").expect("pf_k=7 writes cleanly");
        }
        let (v2_7, _) = StrategyMap::map(&p7_path).expect("pf_k=7 maps cleanly");
        assert_eq!(v2_7.get(&make_key(0, &[1])), Some(&p7[..]));
        let _ = std::fs::remove_file(&p7_path);

        let mut m = StrategyMap::default();
        m.insert(&make_key(0, &[1]), &[1.0 / 17.0; 17]);
        m.freeze();
        assert!(m.write_nrstrat2(&mut Vec::new(), b"").is_err());

        // 5. preflop token >= 16 rejected (nibble overflow)
        let mut m = StrategyMap::default();
        m.insert(&make_key(0, &[16]), &[0.5, 0.5]);
        m.freeze();
        assert!(m.write_nrstrat2(&mut Vec::new(), b"").is_err());

        // 6. truncated / corrupted NRSTRAT2 file refused by map()
        let mut valid = StrategyMap::default();
        valid.insert(&make_key(0, &[1, TOKEN_STREET_SEP]), &[0.3, 0.7]);
        valid.freeze();
        let mut bytes = Vec::new();
        valid.write_nrstrat2(&mut bytes, b"tail").unwrap();
        let path = temp_path("v2-bad");
        std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
        assert!(StrategyMap::map(&path).is_err());
        // Corrupt version byte
        let mut bad_ver = bytes.clone();
        bad_ver[8] = 99;
        std::fs::write(&path, &bad_ver).unwrap();
        assert!(StrategyMap::map(&path).is_err());
        // Corrupt alignment of pf_index offset
        let mut bad_align = bytes.clone();
        bad_align[112] = 193;
        std::fs::write(&path, &bad_align).unwrap();
        assert!(StrategyMap::map(&path).is_err());
        std::fs::remove_file(&path).unwrap();
    }
}
