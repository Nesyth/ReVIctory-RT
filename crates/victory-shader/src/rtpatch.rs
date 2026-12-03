//! Native ray tracing for known trace programs (`VICTORY_RT_NATIVE=1`): the
//! console's ray-query walk compiled into a program (a loop over
//! `image_bvh64_intersect_ray`) is replaced by a host DXR ray query on the
//! host's mirror of the ray's top level (`victory-gpu` `rtmirror.rs`).
//!
//! For each walk of a program this knows, the branch that enters the walk is
//! sent to a stub appended to the code. The stub puts the top level's
//! address (the walk's own register pair, bits 8 to 39), the ray flags and
//! the instance mask in s48..s51 and runs markers: `image_bvh64_intersect_ray`
//! with `glc` set, addresses `[tmin, -, tmax, origin x3, direction x3, -, -,
//! -]`, which the emitter makes DXR ray-query calls (`emit/intersect.rs`
//! `bvh_query`; the marker's `dim` field says which). With no mirror of that
//! top level (status `0xFFFFFFFF`, the same in every lane) the wave goes on
//! to the program's own walk.
//!
//! - **First hit** (shadow rays, every triangle opaque): the status (0
//!   nothing, 1 a triangle) is moved to the walk's result register and the
//!   stub branches to the walk's exit.
//! - **Closest hit**: the stub starts the query and loops: the traversal
//!   runs to its next non-opaque candidate (opaque triangles it commits
//!   itself); the candidate's console values go into the registers the
//!   program's own code for a candidate reads (its any-hit: material table,
//!   alpha test, commit), and a copy of that code runs, its branches moved
//!   into the copy; where it took the candidate (its committed distance is
//!   the candidate's), the query commits it too. When the traversal is done,
//!   the committed hit's console values go into the registers the walk
//!   commits to, and the stub branches to the walk's exit.
//!
//! With `VICTORY_RT_NATIVE_VERIFY=1` closest-hit walks keep the program's
//! result: the stub runs the query as above, puts back the registers the
//! walk starts from, and runs the program's own walk; its exit is sent
//! through a check (marker `dim` 7) that counts where the two differ.
//!
//! The walks were worked out from the programs' listings
//! (`cool-fox/rt-native/NOTES.md` in the drafts repo, `loops.py`): which
//! registers hold the ray, the top level and the results, what the code
//! after a walk reads, and what the code for a candidate reads.

const NOP: u32 = 0xBF80_0000;

/// What a walk hands back.
enum Hand {
    /// First hit: the status (0 nothing, 1 a triangle) in this VGPR.
    First { result: u8 },
    /// Closest hit: the committed hit's console values.
    Closest(Closest),
}

/// A closest-hit walk: the registers it commits to (its commit block), its
/// code for one non-opaque candidate and what that code reads. The
/// committed distance is the walk's extent ([`Walk::tmax`]).
struct Closest {
    i: u8,
    j: u8,
    kind: u8,
    leaf: u8,
    instance: u8,
    /// 0 unless the walk ran out of steps.
    abort: u8,
    /// The host query's ray flags: the walk's compiled-in culling.
    flags: u32,
    /// The program's code for a non-opaque candidate, from its first word to
    /// its only exit (copied into the stub).
    any_hit: (usize, usize),
    /// Where that code takes the candidate: distance, I, J, hit kind, the
    /// leaf pointer and the instance pointer (each in every register named),
    /// and a register that must not be 1 (its opaque test).
    candidate: Candidate,
    /// SGPRs that code expects to hold EXEC at its start.
    exec_saves: &'static [u8],
    /// Registers live at the walk's entry that the stub or the copied code
    /// writes: kept and put back before the check runs the program's walk.
    restore: &'static [u8],
}

struct Candidate {
    t: u8,
    i: u8,
    j: u8,
    kind: u8,
    leaf: &'static [u8],
    instance: &'static [u8],
    not_opaque: u8,
}

/// The ray's instance mask.
enum Mask {
    Literal(u32),
    Sgpr(u8),
}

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
    mask: Mask,
    hand: Hand,
}

/// A program this knows: its container's hash (the first 16 hex digits of
/// its BLAKE3, as logs name programs: the shader cache keys these on the
/// native walks' version), its length, words that must be where they were,
/// its walks.
struct Known {
    hash: &'static str,
    len: usize,
    words: &'static [(usize, u32)],
    walks: &'static [Walk],
}

/// CS_RaytraceShadows_Mixed (`0873f80dd84a3c5c`, wave32): three walks, each a
/// shadow ray (first hit, opaque, instance mask 0x80); the result register
/// holds 0 for nothing, a triangle hit is written as 1.
const SHADOWS: Known = Known {
    hash: "0873f80dd84a3c5c",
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
            mask: Mask::Literal(0x80),
            hand: Hand::First { result: 15 },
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
            mask: Mask::Literal(0x80),
            hand: Hand::First { result: 14 },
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
            mask: Mask::Literal(0x80),
            hand: Hand::First { result: 14 },
        },
    ],
};

/// CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar
/// (`6d7fe7745ab9c6d8`, wave32): seven closest-hit walks; the first is known
/// so far (entered at 0x8F4, the walk at 0xB88..0x1BFC, its node test at
/// 0xDF4). Ray: origin v38 v39 v41, direction v42 v43 v49, tmin v25 (0),
/// extent and committed distance v22 (10000 at the start), instance mask
/// s52, back faces culled. Commit block 0x1A8C..0x1AC0: v29 I, v30 J, v31
/// hit kind, v32 leaf pointer, v37 instance pointer; v33 -1 only for a walk
/// out of steps. EXEC saved in s15 (restored at the exit), live lanes s56.
/// A non-opaque candidate's code: 0x11B4 (its opaque test on v65) to 0x1AC8
/// (material table s[40:43], alpha test, commit), reading t v52, I v60, J
/// v61, hit kind v62, leaf pointer v64 and v25, instance pointer v63 and v35,
/// EXEC in s59.
const VBUFFER: Known = Known {
    hash: "6d7fe7745ab9c6d8",
    len: 57152,
    words: &[(0x8F4, 0xBF82_00A4), (0xDF4, 0xF19C_9F07), (0x11B4, 0x7DAA_8281), (0x1AC8, 0xBEFE_033A), (0x1BFC, 0xBF85_FBE0), (0x1C00, 0xBEFE_030F)],
    walks: &[Walk {
        enter_at: 0x8F4,
        walk: 0xB88,
        exit: 0x1C00,
        tlas: (12, 7),
        tmin: 25,
        tmax: 22,
        origin: [38, 39, 41],
        direction: [42, 43, 49],
        scratch: 200,
        mask: Mask::Sgpr(52),
        hand: Hand::Closest(Closest {
            i: 29,
            j: 30,
            kind: 31,
            leaf: 32,
            instance: 37,
            abort: 33,
            flags: 0x10,
            any_hit: (0x11B4, 0x1AC8),
            candidate: Candidate { t: 52, i: 60, j: 61, kind: 62, leaf: &[64, 25], instance: &[63, 35], not_opaque: 65 },
            exec_saves: &[59, 3, 58],
            restore: &[22, 25, 26, 29, 30, 31, 32, 34, 35, 36, 37, 40, 60, 61, 62, 72, 73],
        }),
    }],
};

const KNOWN: &[Known] = &[SHADOWS, VBUFFER];

/// The container hashes of the programs this patches (16 hex digits).
pub fn known_hashes() -> impl Iterator<Item = &'static str> {
    KNOWN.iter().map(|k| k.hash)
}

/// `s_branch` or `s_cbranch_*` (`op`) at word `from` to word `to`.
fn branch(op: u32, from: usize, to: usize) -> u32 {
    0xBF80_0000 | op << 16 | u32::from((to as i64 - from as i64 - 1) as i16 as u16)
}

const S_BRANCH: u32 = 2;
const S_CBRANCH_VCCZ: u32 = 6;
const S_CBRANCH_VCCNZ: u32 = 7;
const EXEC_LO: u32 = 126;
const VCC_LO: u32 = 106;
/// Inline constants as operands: 0 and -1 (1, 2, 3 are 0x81..0x83).
const ZERO: u32 = 0x80;
const MINUS_ONE: u32 = 0xC1;

fn s_mov(dst: u32, src: u32) -> u32 {
    0xBE80_0300 | dst << 16 | src
}

/// VOPC `op` vcc_lo, `src0`, v[`vsrc1`].
fn v_cmp(op: u32, src0: u32, vsrc1: u8) -> u32 {
    0x7C00_0000 | op << 17 | u32::from(vsrc1) << 9 | src0
}
const V_CMP_EQ_U32: u32 = 0xC2;
const V_CMP_NE_U32: u32 = 0xC5;

/// VOP2 `op` v[`dst`], `src0`, v[`vsrc1`].
fn vop2(op: u32, dst: u8, src0: u32, vsrc1: u8) -> u32 {
    op << 25 | u32::from(dst) << 17 | u32::from(vsrc1) << 9 | src0
}
const V_CNDMASK_B32: u32 = 0x01;

fn vgpr(n: u8) -> u32 {
    256 + u32::from(n)
}

/// `v_mov_b32 v[dst], src`.
fn v_mov(dst: u8, src: u32) -> u32 {
    0x7E00_0200 | u32::from(dst) << 17 | src
}

/// The marker: `image_bvh64_intersect_ray glc v[data:+3], [12 addresses],
/// s[48:51]` with `dim` = `mode`.
fn marker(mode: u32, data: u8, addresses: [u8; 12]) -> [u32; 5] {
    let packed = |k: usize| addresses[k..(k + 4).min(12)].iter().enumerate().fold(0u32, |a, (i, &r)| a | u32::from(r) << (8 * i));
    [
        0xF19C_BF07 | mode << 3,
        12 << 16 | u32::from(data) << 8 | u32::from(addresses[0]),
        packed(1),
        packed(5),
        packed(9),
    ]
}

/// The marker modes (`emit/intersect.rs` `bvh_query`).
const FIRST_HIT: u32 = 0;
const START: u32 = 1;
const PROCEED: u32 = 2;
const CANDIDATE: u32 = 3;
const TAKE: u32 = 4;
const COMMITTED_HIT: u32 = 5;
const COMMITTED: u32 = 6;
const CHECK: u32 = 7;

/// The stub's own registers, none of which the programs use: the markers'
/// results, the taken flag, the kept registers, the check's status and
/// result; the lanes still in the query loop and EXEC at the stub's start.
const P: u8 = 200;
const K: u8 = 204;
const X: u8 = 208;
const SAVED: u8 = 210;
const KEEP: u8 = 240;
const CHECKED: u8 = 244;
const LOOPING: u32 = 96;
const ENTRY_EXEC: u32 = 97;
/// The query loop's turns so far (the wave's), and the most it takes: past
/// them the lanes still in it end as the console's walk ends at its step
/// limit, the abort register -1 (12-03: unbounded, rays through foliage ran
/// one dispatch past the card's timeout).
const TURNS: u32 = 98;
const MOST_TURNS: u32 = 64;

/// `s_add_u32 sdst, sdst, src` and `s_cmp_gt_u32 s, src` (inline constants).
fn s_add(dst: u32, src: u32) -> u32 {
    0x8000_0000 | dst << 16 | src << 8 | dst
}
fn s_cmp_gt_u32(s: u32, src: u32) -> u32 {
    0xBF08_0000 | src << 8 | s
}
const S_CBRANCH_SCC1: u32 = 5;

const V_CMP_EQ_F32: u32 = 0x02;

/// SOPP branches: `s_branch`, `s_cbranch_scc0/scc1/vccz/vccnz/execz/execnz`.
fn is_branch(op: u16) -> bool {
    matches!(op, 2 | 4..=9)
}

/// The words of the program's code in `[from, to)`, to sit at word `at`:
/// its branches moved, inside to the copy, to `to` to the word after the
/// copy. None if some word is not code or a branch leaves another way.
fn copy_code(code: &[u8], from: usize, to: usize, at: usize) -> Option<Vec<u32>> {
    let insts = crate::gfx10::decode(code).ok()?;
    let mut out = Vec::with_capacity((to - from) / 4);
    let end = at + (to - from) / 4;
    for inst in insts.iter().filter(|i| i.offset >= from && i.offset < to) {
        if inst.offset != from + 4 * out.len() {
            return None;
        }
        let mut words = inst.words.clone();
        if inst.encoding == crate::gfx10::Encoding::Sopp && is_branch(inst.opcode) {
            let here = inst.offset / 4;
            let target = (here as i64 + 1 + i64::from(words[0] as u16 as i16)) as usize;
            let moved = if target == to / 4 {
                end
            } else if (from / 4..to / 4).contains(&target) {
                at + target - from / 4
            } else {
                return None;
            };
            words[0] = branch(u32::from(inst.opcode), at + (here - from / 4), moved);
        }
        out.extend(words);
    }
    (out.len() == (to - from) / 4).then_some(out)
}

/// The program with its known walks patched, if it is one this knows.
pub fn patch(code: &[u8]) -> Option<Vec<u8>> {
    if !crate::emit::rt_native() {
        return None;
    }
    patch_with(code, crate::emit::rt_native_verify())
}

fn patch_with(code: &[u8], verify: bool) -> Option<Vec<u8>> {
    if !code.len().is_multiple_of(4) {
        return None;
    }
    let word = |at: usize| code.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let known = KNOWN.iter().find(|k| k.len == code.len() && k.words.iter().all(|&(at, w)| word(at) == Some(w)))?;
    let mut words: Vec<u32> = (0..code.len() / 4).map(|i| word(4 * i).unwrap_or(NOP)).collect();
    for w in known.walks {
        let stub_at = words.len();
        let flags = match &w.hand {
            Hand::Closest(c) => c.flags,
            Hand::First { .. } => 0,
        };
        let mut stub = vec![s_mov(48, u32::from(w.tlas.0)), s_mov(49, u32::from(w.tlas.1))];
        if flags <= 64 {
            stub.push(s_mov(50, 0x80 + flags));
        } else {
            stub.extend([s_mov(50, 0xFF), flags]);
        }
        match w.mask {
            Mask::Literal(m) => stub.extend([s_mov(51, 0xFF), m]),
            Mask::Sgpr(s) => stub.push(s_mov(51, u32::from(s))),
        }
        let ray = [
            w.tmin,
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
        let at = |stub: &Vec<u32>| stub_at + stub.len();
        match &w.hand {
            Hand::First { result } => {
                stub.extend(marker(FIRST_HIT, w.scratch, ray));
                // No mirror of that top level: the program's own walk.
                stub.push(v_cmp(V_CMP_EQ_U32, MINUS_ONE, w.scratch));
                stub.push(branch(S_CBRANCH_VCCNZ, at(&stub), w.walk / 4));
                stub.push(v_mov(*result, vgpr(w.scratch)));
                stub.push(branch(S_BRANCH, at(&stub), w.exit / 4));
            }
            Hand::Closest(c) => {
                stub.push(s_mov(ENTRY_EXEC, EXEC_LO));
                stub.extend(marker(START, P, ray));
                if verify {
                    stub.push(v_mov(KEEP, vgpr(P)));
                }
                stub.push(v_cmp(V_CMP_EQ_U32, MINUS_ONE, P));
                stub.push(branch(S_CBRANCH_VCCNZ, at(&stub), w.walk / 4));
                if verify {
                    for (k, &r) in c.restore.iter().enumerate() {
                        stub.push(v_mov(SAVED + k as u8, vgpr(r)));
                    }
                }
                stub.push(s_mov(LOOPING, EXEC_LO));
                stub.push(s_mov(TURNS, ZERO));
                // The loop: the traversal to its next non-opaque candidate.
                let looping = at(&stub);
                stub.push(s_add(TURNS, 0x81));
                stub.push(s_cmp_gt_u32(TURNS, 0x80 + MOST_TURNS));
                let to_capped = stub.len();
                stub.push(NOP);
                stub.push(s_mov(EXEC_LO, LOOPING));
                stub.extend(marker(PROCEED, P, ray));
                stub.extend(marker(CANDIDATE, K, [P; 12]));
                stub.push(v_cmp(V_CMP_EQ_U32, 0x81, P));
                stub.push(s_mov(LOOPING, VCC_LO));
                let to_done = stub.len();
                stub.push(NOP);
                stub.push(s_mov(EXEC_LO, VCC_LO));
                let d = &c.candidate;
                stub.push(v_mov(d.t, vgpr(P + 1)));
                stub.push(v_mov(d.i, vgpr(P + 2)));
                stub.push(v_mov(d.j, vgpr(P + 3)));
                stub.push(v_mov(d.kind, vgpr(K)));
                for &r in d.leaf {
                    stub.push(v_mov(r, vgpr(K + 1)));
                }
                for &r in d.instance {
                    stub.push(v_mov(r, vgpr(K + 2)));
                }
                stub.push(v_mov(d.not_opaque, 0x82));
                for &s in c.exec_saves {
                    stub.push(s_mov(u32::from(s), EXEC_LO));
                }
                // The program's code for the candidate, then: taken where its
                // committed distance is now the candidate's.
                let copy = copy_code(code, c.any_hit.0, c.any_hit.1, at(&stub))?;
                stub.extend(copy);
                stub.push(v_mov(X, ZERO));
                stub.push(v_cmp(V_CMP_EQ_F32, vgpr(w.tmax), P + 1));
                stub.push(vop2(V_CNDMASK_B32, X, vgpr(X), P));
                stub.extend(marker(TAKE, K, [X; 12]));
                stub.push(branch(S_BRANCH, at(&stub), looping));
                let done = at(&stub);
                stub[to_done] = branch(S_CBRANCH_VCCZ, stub_at + to_done, done);
                stub[to_capped] = branch(S_CBRANCH_SCC1, stub_at + to_capped, done);
                stub.push(s_mov(EXEC_LO, ENTRY_EXEC));
                if verify {
                    // The walk's start put back; the program's walk; at its
                    // exit (its first instruction, then) the check.
                    for (k, &r) in c.restore.iter().enumerate() {
                        stub.push(v_mov(r, vgpr(SAVED + k as u8)));
                    }
                    stub.push(branch(S_BRANCH, at(&stub), w.walk / 4));
                    let check_at = at(&stub);
                    let exit_word = words[w.exit / 4];
                    words[w.exit / 4] = branch(S_BRANCH, w.exit / 4, check_at);
                    stub.push(exit_word);
                    let walk_results = [w.tmax, c.i, c.j, c.kind, c.leaf, c.instance, c.abort, KEEP, KEEP, KEEP, KEEP, KEEP];
                    stub.extend(marker(CHECK, CHECKED, walk_results));
                    stub.push(branch(S_BRANCH, at(&stub), w.exit / 4 + 1));
                } else {
                    stub.extend(marker(COMMITTED_HIT, P, ray));
                    stub.extend(marker(COMMITTED, K, ray));
                    stub.push(v_cmp(V_CMP_NE_U32, ZERO, P));
                    for (dst, src) in [(w.tmax, P + 1), (c.i, P + 2), (c.j, P + 3), (c.kind, K), (c.leaf, K + 1), (c.instance, K + 2)] {
                        stub.push(vop2(V_CNDMASK_B32, dst, vgpr(dst), src));
                    }
                    stub.push(v_mov(c.abort, ZERO));
                    // Lanes still in the loop (none unless it hit its limit):
                    // aborted, as the console's walk past its step limit.
                    stub.push(s_mov(EXEC_LO, LOOPING));
                    stub.push(v_mov(c.abort, MINUS_ONE));
                    stub.push(s_mov(EXEC_LO, ENTRY_EXEC));
                    stub.push(branch(S_BRANCH, at(&stub), w.exit / 4));
                }
            }
        }
        words[w.enter_at / 4] = branch(S_BRANCH, w.enter_at / 4, stub_at);
        words.extend(stub);
    }
    Some(words.iter().flat_map(|w| w.to_le_bytes()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in for a known program: its checked words, the rest `s_nop`,
    /// `s_endpgm` last.
    fn program(k: &Known) -> Vec<u8> {
        let mut words = vec![NOP; k.len / 4];
        words[k.len / 4 - 1] = 0xBF81_0000;
        for &(at, w) in k.words {
            words[at / 4] = w;
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn names(code: &[u8], from: usize) -> Vec<String> {
        crate::gfx10::decode(code)
            .expect("the patched program decodes")
            .iter()
            .filter(|i| i.offset >= from)
            .map(|i| i.name().unwrap_or("?").to_string())
            .collect()
    }

    /// The modes of the markers in the stub, in order.
    fn modes(code: &[u8], from: usize) -> Vec<u32> {
        crate::gfx10::decode(code)
            .expect("the patched program decodes")
            .iter()
            .filter(|i| i.offset >= from && i.name() == Some("image_bvh64_intersect_ray"))
            .map(|i| i.words[0] >> 3 & 7)
            .collect()
    }

    #[test]
    fn vbuffer_stub_decodes() {
        let code = program(&VBUFFER);
        let patched = patch_with(&code, false).expect("known");
        let n = names(&patched, code.len());
        assert_eq!(n[..6], ["s_mov_b32", "s_mov_b32", "s_mov_b32", "s_mov_b32", "s_mov_b32", "image_bvh64_intersect_ray"]);
        assert_eq!(modes(&patched, code.len()), [START, PROCEED, CANDIDATE, TAKE, COMMITTED_HIT, COMMITTED]);
        // The candidate code's copy is in the stub, whole.
        let Hand::Closest(c) = &VBUFFER.walks[0].hand else { unreachable!() };
        let region = (c.any_hit.1 - c.any_hit.0) / 4;
        assert!(n.len() > region);
        // The loop's limit: counted, compared, a branch out.
        let at = n.iter().position(|s| s == "s_add_u32").expect("the turns counted");
        assert_eq!(n[at + 1..at + 3], ["s_cmp_gt_u32", "s_cbranch_scc1"]);
        let insts = crate::gfx10::decode(&patched).unwrap();
        let add = insts.iter().find(|i| i.offset >= code.len() && i.name() == Some("s_add_u32")).unwrap();
        assert_eq!(add.words[0], 0x8000_0000 | TURNS << 16 | 0x81 << 8 | TURNS);
        let verify = patch_with(&code, true).expect("known");
        assert_eq!(modes(&verify, code.len()), [START, PROCEED, CANDIDATE, TAKE, CHECK]);
        // The walk's exit goes through the check.
        let exit = u32::from_le_bytes(verify[0x1C00..0x1C04].try_into().unwrap());
        assert_eq!(exit >> 16, 0xBF82);
    }

    #[test]
    fn copy_moves_branches() {
        // s_nop; s_cbranch_execz +1 (to the word after the next); s_nop; s_branch -4 (to word 0); exit.
        let words = [NOP, 0xBF88_0001, NOP, 0xBF82_FFFC, 0xBF81_0000];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let copy = copy_code(&code, 0, 16, 100).expect("copies");
        assert_eq!(copy[0], NOP);
        assert_eq!(copy[1], branch(8, 101, 103));
        assert_eq!(copy[3], branch(2, 103, 100));
        // To the exit: to the word after the copy.
        let words = [NOP, 0xBF88_0002, NOP, NOP, 0xBF81_0000];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let copy = copy_code(&code, 0, 16, 100).expect("copies");
        assert_eq!(copy[1], branch(8, 101, 104));
    }

    #[test]
    fn shadows_stub_decodes() {
        let code = program(&SHADOWS);
        let patched = patch_with(&code, false).expect("known");
        let markers = patched[code.len()..].chunks(4).filter(|w| w == &0xF19C_BF07u32.to_le_bytes()).count();
        assert_eq!(markers, 3);
        assert!(names(&patched, code.len()).iter().any(|s| s == "image_bvh64_intersect_ray"));
    }
}
