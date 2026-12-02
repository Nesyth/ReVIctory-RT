//! Native ray tracing for known trace programs (`VICTORY_RT_NATIVE=1`): the
//! console's ray-query walk compiled into a program (a loop over
//! `image_bvh64_intersect_ray`) is skipped for one host ray query on the
//! host's mirror of the ray's top level (`victory-gpu` `rtmirror.rs`).
//!
//! For each walk of a program this knows: the branch that enters the walk is
//! sent to a stub appended to the code, which
//!
//! 1. puts the top level's address (the walk's own register pair, bits 8 to
//!    39), the ray flags and the instance mask in s48..s51;
//! 2. runs the marker: `image_bvh64_intersect_ray` with `glc` set, addresses
//!    `[tmin, -, tmax, origin x3, direction x3, -, -, -]`, which the emitter
//!    makes a DXR ray query (`emit/intersect.rs` `bvh_query`): result dword 0
//!    the status (0 nothing, 1 a triangle, `0xFFFFFFFF` no mirror of that top
//!    level), dword 1 the hit distance;
//! 3. with no mirror goes to the program's own walk; else moves the status to
//!    the walk's result register and branches to the walk's exit.
//!
//! The walks were worked out from the programs' listings
//! (`cool-fox/rt-native/NOTES.md` in the drafts repo): which registers hold
//! the ray, the top level and the result, and what the code after a walk
//! reads.

const NOP: u32 = 0xBF80_0000;

/// One walk: where it is entered, where its own walk starts, where it leaves
/// to, and its registers.
struct Walk {
    /// The `s_branch` that enters the walk (replaced).
    enter_at: usize,
    /// Its target: the program's own walk.
    walk: usize,
    /// Where the walk leaves to.
    exit: usize,
    /// SGPRs holding the top level's address (low dword with bits 0-7 clear,
    /// high byte).
    tlas: (u8, u8),
    tmin: u8,
    tmax: u8,
    origin: [u8; 3],
    direction: [u8; 3],
    /// Four VGPRs free at the walk's entry for the marker's result.
    scratch: u8,
    /// The VGPR the code after the walk reads its result from.
    result: u8,
    mask: u32,
}

/// A program this knows: its length, words that must be where they were, its
/// walks.
struct Known {
    len: usize,
    words: &'static [(usize, u32)],
    walks: &'static [Walk],
}

/// CS_RaytraceShadows_Mixed (`0873f80dd84a3c5c`, wave32): three walks, each a
/// shadow ray (first hit, opaque, instance mask 0x80); the result register
/// holds 0 for nothing, a triangle hit is written as 1.
const SHADOWS: Known = Known {
    len: 7872,
    words: &[
        (0x6D4, 0xBF82_0002),
        (0x930, 0xF19C_9F07),
        (0xDDC, 0xBF85_FE3E),
        (0xE8C, 0xBF82_01F4),
        (0xF24, 0xBF82_0002),
        (0x1180, 0xF19C_9F07),
        (0x18B0, 0xF19C_9F07),
        (0x1E2C, 0xBF81_0000),
    ],
    walks: &[
        Walk {
            enter_at: 0x6D4,
            walk: 0x6E0,
            exit: 0xDE0,
            tlas: (6, 7),
            tmin: 7,
            tmax: 8,
            origin: [4, 5, 6],
            direction: [9, 10, 11],
            scratch: 39,
            result: 15,
            mask: 0x80,
        },
        Walk {
            enter_at: 0xF24,
            walk: 0xF30,
            exit: 0x1630,
            tlas: (6, 7),
            tmin: 7,
            tmax: 8,
            origin: [4, 5, 6],
            direction: [9, 10, 11],
            scratch: 35,
            result: 14,
            mask: 0x80,
        },
        Walk {
            enter_at: 0xE8C,
            walk: 0x1660,
            exit: 0x1D70,
            tlas: (6, 7),
            tmin: 7,
            tmax: 8,
            origin: [4, 5, 6],
            direction: [9, 10, 11],
            scratch: 35,
            result: 14,
            mask: 0x80,
        },
    ],
};

const KNOWN: &[Known] = &[SHADOWS];

/// `s_branch` or `s_cbranch_*` (`op`) at word `from` to word `to`.
fn branch(op: u32, from: usize, to: usize) -> u32 {
    0xBF80_0000 | op << 16 | u32::from((to as i64 - from as i64 - 1) as i16 as u16)
}

/// The program with its known walks patched, if it is one this knows.
pub fn patch(code: &[u8]) -> Option<Vec<u8>> {
    if !crate::emit::rt_native() || !code.len().is_multiple_of(4) {
        return None;
    }
    let word = |at: usize| code.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let known = KNOWN.iter().find(|k| k.len == code.len() && k.words.iter().all(|&(at, w)| word(at) == Some(w)))?;
    let mut words: Vec<u32> = (0..code.len() / 4).map(|i| word(4 * i).unwrap_or(NOP)).collect();
    for w in known.walks {
        let stub_at = words.len();
        words[w.enter_at / 4] = branch(2, w.enter_at / 4, stub_at);
        let s_mov = |dst: u32, src: u32| 0xBE80_0300 | dst << 16 | src;
        let mut stub = vec![
            s_mov(48, u32::from(w.tlas.0)),
            s_mov(49, u32::from(w.tlas.1)),
            s_mov(50, 0x80), // ray flags 0
            s_mov(51, 0xFF), // the instance mask (a literal)
            w.mask,
        ];
        // The marker: image_bvh64_intersect_ray glc v[scratch:+3], [12 addresses], s[48:51].
        let addresses = [
            w.tmax,
            w.tmax,
            w.origin[0],
            w.origin[1],
            w.origin[2],
            w.direction[0],
            w.direction[1],
            w.direction[2],
            w.tmin,
            w.tmin,
            w.tmin,
        ];
        let packed = |k: usize| addresses[k..(k + 4).min(addresses.len())].iter().enumerate().fold(0u32, |a, (i, &r)| a | u32::from(r) << (8 * i));
        stub.extend([
            0xF19C_BF07,
            12 << 16 | u32::from(w.scratch) << 8 | u32::from(w.tmin),
            packed(0),
            packed(4),
            packed(8),
        ]);
        // v_cmp_eq_u32 vcc_lo, -1, v[scratch]: no mirror of that top level.
        stub.push(0x7C00_0000 | 0xC2 << 17 | u32::from(w.scratch) << 9 | 0xC1);
        let at = stub_at + stub.len();
        stub.push(branch(7, at, w.walk / 4)); // s_cbranch_vccnz: the program's own walk
        // v_mov_b32 v[result], v[scratch]
        stub.push(0x7E00_0200 | u32::from(w.result) << 17 | (256 + u32::from(w.scratch)));
        let at = stub_at + stub.len();
        stub.push(branch(2, at, w.exit / 4));
        words.extend(stub);
    }
    Some(words.iter().flat_map(|w| w.to_le_bytes()).collect())
}
