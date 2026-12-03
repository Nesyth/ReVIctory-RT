//! Native ray tracing for known trace programs (`VICTORY_RT_NATIVE=1`): the
//! console's ray-query walk compiled into a program (a loop over
//! `image_bvh64_intersect_ray`) is replaced by a host DXR ray query on the
//! host's mirror of the ray's top level (`victory-gpu` `rtmirror.rs`).
//!
//! For each walk of a program this knows, the branch that enters the walk is
//! sent to a stub appended to the code. The stub puts the top level's
//! address (the walk's own register pair, bits 8 to 39), the ray flags and
//! the instance mask in s100..s103 and runs markers: `image_bvh64_intersect_ray`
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
//! - **Faces** (inside-geometry tests): the same loop with every triangle a
//!   candidate; back faces committed, front faces' nearest distance kept.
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
    /// Faces: every triangle a candidate (the walk forces them all
    /// non-opaque and culls nothing); a back face is taken (the extent shrinks
    /// to it), a front face only lowers [`Faces::front`] to its distance.
    Faces(Faces),
}

/// A faces walk (ScreenProbes walks 4-5, VBuffer walk 7: whether a probe or a
/// point lies inside geometry, from the nearest back face and the nearest
/// front face before it). The extent ([`Walk::tmax`]) ends as the nearest
/// back face's distance.
struct Faces {
    /// The nearest front face's distance (the extent at the start where none).
    front: u8,
    /// The nearest back face's leaf pointer (0 where none).
    leaf: u8,
    /// 0 unless the walk ran out of steps, then -1.
    abort: u8,
}

/// The ray flags of a faces walk: RAY_FLAG_FORCE_NON_OPAQUE.
const FORCE_NON_OPAQUE: u32 = 0x2;
/// `v_min_f32` (VOP2).
const V_MIN_F32: u32 = 0x0F;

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
    words: &[
        (0x8F4, 0xBF82_00A4),
        (0xDF4, 0xF19C_9F07),
        (0x11B4, 0x7DAA_8281),
        (0x1AC8, 0xBEFE_033A),
        (0x1BFC, 0xBF85_FBE0),
        (0x1C00, 0xBEFE_030F),
        (0x2520, 0xBF82_0003),
        (0x2B4C, 0x7DAA_8C81),
        (0x3598, 0xBEFE_0339),
        (0xB7C, 0xBF82_0B26),
        (0x3E44, 0x7DAA_8081),
        (0x4668, 0xBEFE_033B),
        (0x50B8, 0xBF82_0003),
        (0x56E4, 0x7DAA_8A81),
        (0x6028, 0xBEFE_0339),
        (0x3808, 0xBF82_0AA7),
        (0x68C4, 0x7DAA_8881),
        (0x71E8, 0xBEFE_0338),
        (0x6298, 0xBF82_05CF),
        (0x7FF4, 0x7DAA_8681),
        (0x8838, 0xBEFE_0338),
        (0xA32C, 0xBF82_0002),
        (0xA5A4, 0xF19C_9F07),
        (0xAAB8, 0xBEFE_0309),
    ],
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
    },
    // Walks 2-6: the same template (rt-native/walkspec.py, aligned to walk 1). Walks 2 and 4 trace the top level
    // of the table's +0x80 descriptor, the others +0x20's; walks 2, 4, 5, 6 have no abort flag: the code after
    // them compares their step count (v38, v36) with the limit s67, so 0 is a walk within it and -1 one past it.
    Walk {
        enter_at: 0x2520,
        walk: 0x2530,
        exit: 0x36D0,
        tlas: (12, 7),
        tmin: 21,
        tmax: 39,
        origin: [43, 44, 46],
        direction: [47, 48, 55],
        scratch: 200,
        mask: Mask::Sgpr(52),
        hand: Hand::Closest(Closest {
            i: 28,
            j: 29,
            kind: 32,
            leaf: 33,
            instance: 37,
            abort: 38,
            flags: 0x10,
            any_hit: (0x2B4C, 0x3598),
            candidate: Candidate { t: 57, i: 65, j: 66, kind: 67, leaf: &[69, 21], instance: &[68, 41], not_opaque: 70 },
            exec_saves: &[57, 58],
            restore: &[21, 22, 27, 28, 29, 30, 31, 32, 33, 34, 36, 37, 39, 40, 41, 45, 65, 66, 67, 72, 73],
        }),
    },
    Walk {
        enter_at: 0xB7C,
        walk: 0x3818,
        exit: 0x47A0,
        tlas: (12, 7),
        tmin: 25,
        tmax: 22,
        origin: [37, 39, 40],
        direction: [41, 42, 48],
        scratch: 200,
        mask: Mask::Sgpr(52),
        hand: Hand::Closest(Closest {
            i: 28,
            j: 29,
            kind: 30,
            leaf: 31,
            instance: 33,
            abort: 32,
            flags: 0x10,
            any_hit: (0x3E44, 0x4668),
            candidate: Candidate { t: 51, i: 59, j: 60, kind: 61, leaf: &[63, 25], instance: &[62, 35], not_opaque: 64 },
            exec_saves: &[59, 68],
            restore: &[22, 25, 27, 28, 29, 30, 31, 33, 34, 35, 36, 38, 59, 60, 61, 72, 73],
        }),
    },
    Walk {
        enter_at: 0x50B8,
        walk: 0x50C8,
        exit: 0x6160,
        tlas: (12, 7),
        tmin: 21,
        tmax: 38,
        origin: [42, 44, 45],
        direction: [46, 48, 53],
        scratch: 200,
        mask: Mask::Sgpr(52),
        hand: Hand::Closest(Closest {
            i: 28,
            j: 29,
            kind: 32,
            leaf: 33,
            instance: 37,
            abort: 36,
            flags: 0x10,
            any_hit: (0x56E4, 0x6028),
            candidate: Candidate { t: 56, i: 64, j: 65, kind: 66, leaf: &[68, 21], instance: &[67, 40], not_opaque: 69 },
            exec_saves: &[57, 58],
            restore: &[21, 22, 28, 29, 30, 31, 32, 33, 34, 35, 37, 38, 39, 40, 43, 64, 65, 66, 72, 73],
        }),
    },
    Walk {
        enter_at: 0x3808,
        walk: 0x62A8,
        exit: 0x7320,
        tlas: (12, 7),
        tmin: 39,
        tmax: 40,
        origin: [42, 43, 49],
        direction: [50, 51, 52],
        scratch: 200,
        mask: Mask::Sgpr(52),
        hand: Hand::Closest(Closest {
            i: 28,
            j: 29,
            kind: 32,
            leaf: 33,
            instance: 37,
            abort: 38,
            flags: 0x10,
            any_hit: (0x68C4, 0x71E8),
            candidate: Candidate { t: 55, i: 63, j: 64, kind: 65, leaf: &[67, 39], instance: &[66, 41], not_opaque: 68 },
            exec_saves: &[56, 57],
            restore: &[27, 28, 29, 30, 31, 32, 33, 34, 36, 37, 39, 40, 41, 63, 64, 65],
        }),
    },
    Walk {
        enter_at: 0x6298,
        walk: 0x79D8,
        exit: 0x8970,
        tlas: (12, 7),
        tmin: 38,
        tmax: 40,
        origin: [46, 47, 48],
        direction: [49, 50, 51],
        scratch: 200,
        mask: Mask::Sgpr(52),
        hand: Hand::Closest(Closest {
            i: 28,
            j: 29,
            kind: 32,
            leaf: 33,
            instance: 37,
            abort: 36,
            flags: 0x10,
            any_hit: (0x7FF4, 0x8838),
            candidate: Candidate { t: 54, i: 62, j: 63, kind: 64, leaf: &[66, 38], instance: &[65, 41], not_opaque: 67 },
            exec_saves: &[56, 57],
            restore: &[28, 29, 30, 31, 32, 33, 34, 35, 37, 38, 40, 41, 62, 63, 64],
        }),
    },
    // Walk 7: faces (the top level of the table's +0xE0 descriptor, s6/s3; s48-s51 live through it). The ray is
    // the world one the walk copies (origin v8 v10 v11, direction v0 v7 v9); extent v12 and front v13 10000 at the
    // start, leaf v20 and v16 0.
    Walk {
        enter_at: 0xA32C,
        walk: 0xA338,
        exit: 0xAAB8,
        tlas: (6, 3),
        tmin: 16,
        tmax: 12,
        origin: [8, 10, 11],
        direction: [0, 7, 9],
        scratch: 200,
        mask: Mask::Literal(0xFF),
        hand: Hand::Faces(Faces { front: 13, leaf: 20, abort: 52 }),
    }],
};

/// CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar: its first three walks (0x8A8, 0x1730,
/// 0x22E0), the VBuffer walks' template with other registers (rt-native/walkspec.py), instance mask 0xDA; the
/// all cull back faces. Walks 4 and 5 (0x2FE8, 0x39F0) are faces walks (see [`Faces`]); the
/// program's own.
const PROBES: Known = Known {
    hash: "f22a76fcb967ee59",
    len: 20864,
    words: &[
        (0x8A0, 0xBF82_0003),
        (0xB1C, 0xF19C_9F07),
        (0xEDC, 0x7DAA_7481),
        (0x10D8, 0xBEFE_0318),
        (0x1210, 0xBEFE_0317),
        (0x172C, 0xBF82_0002),
        (0x1994, 0xF19C_9F07),
        (0x1D5C, 0x7DAA_8281),
        (0x2078, 0xBEFE_0318),
        (0x21B0, 0xBEFE_0317),
        (0x22DC, 0xBF82_0002),
        (0x2544, 0xF19C_9F07),
        (0x290C, 0x7DAA_7C81),
        (0x2B08, 0xBEFE_0314),
        (0x2C40, 0xBEFE_031B),
        (0x2FE4, 0xBF82_0002),
        (0x329C, 0xF19C_9F07),
        (0x3818, 0xBEFE_0317),
        (0x39EC, 0xBF82_0002),
        (0x3CA4, 0xF19C_9F07),
        (0x4220, 0xBEFE_0311),
    ],
    walks: &[
        Walk {
            enter_at: 0x8A0,
            walk: 0x8B0,
            exit: 0x1210,
            tlas: (6, 3),
            tmin: 20,
            tmax: 28,
            origin: [33, 35, 41],
            direction: [26, 32, 36],
            scratch: 200,
            mask: Mask::Literal(0xDA),
            hand: Hand::Closest(Closest {
                i: 17,
                j: 27,
                kind: 29,
                leaf: 30,
                instance: 31,
                abort: 45,
                flags: 0x10,
                any_hit: (0xEDC, 0x10D8),
                candidate: Candidate { t: 44, i: 53, j: 54, kind: 55, leaf: &[57, 20], instance: &[56, 22], not_opaque: 58 },
                exec_saves: &[24, 25],
                restore: &[17, 20, 21, 22, 24, 25, 27, 28, 29, 30, 31, 53, 54, 55],
            }),
        },
        Walk {
            enter_at: 0x172C,
            walk: 0x1738,
            exit: 0x21B0,
            tlas: (22, 3),
            tmin: 17,
            tmax: 37,
            origin: [29, 42, 43],
            direction: [44, 45, 46],
            scratch: 200,
            mask: Mask::Literal(0xDA),
            hand: Hand::Closest(Closest {
                i: 33,
                j: 34,
                kind: 30,
                leaf: 35,
                instance: 36,
                abort: 25,
                flags: 0x10,
                any_hit: (0x1D5C, 0x2078),
                candidate: Candidate { t: 52, i: 60, j: 61, kind: 62, leaf: &[64, 17], instance: &[63, 26], not_opaque: 65 },
                exec_saves: &[24, 25],
                restore: &[15, 17, 23, 24, 26, 27, 30, 31, 32, 33, 34, 35, 36, 37, 50, 60, 61, 62, 69],
            }),
        },
        Walk {
            enter_at: 0x22DC,
            walk: 0x22E8,
            exit: 0x2C40,
            tlas: (24, 3),
            tmin: 27,
            tmax: 26,
            origin: [29, 37, 43],
            direction: [44, 45, 46],
            scratch: 200,
            mask: Mask::Literal(0xDA),
            hand: Hand::Closest(Closest {
                i: 33,
                j: 34,
                kind: 30,
                leaf: 35,
                instance: 36,
                abort: 25,
                flags: 0x10,
                any_hit: (0x290C, 0x2B08),
                candidate: Candidate { t: 49, i: 57, j: 58, kind: 59, leaf: &[61, 27], instance: &[60, 28], not_opaque: 62 },
                exec_saves: &[20, 21],
                restore: &[23, 24, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 57, 58, 59],
            }),
        },
        // Walks 4 and 5: faces, one top level (s6/s7, from s20/s21), the world ray (origin v10 v12 v13, direction
        // v7 v8 v9); extent and front 10000 at the start, the leaf 0.
        Walk {
            enter_at: 0x2FE4,
            walk: 0x2FF0,
            exit: 0x3818,
            tlas: (6, 7),
            tmin: 31,
            tmax: 16,
            origin: [10, 12, 13],
            direction: [7, 8, 9],
            scratch: 200,
            mask: Mask::Literal(0xFF),
            hand: Hand::Faces(Faces { front: 28, leaf: 31, abort: 49 }),
        },
        Walk {
            enter_at: 0x39EC,
            walk: 0x39F8,
            exit: 0x4220,
            tlas: (6, 7),
            tmin: 33,
            tmax: 28,
            origin: [10, 12, 13],
            direction: [7, 8, 9],
            scratch: 200,
            mask: Mask::Literal(0xFF),
            hand: Hand::Faces(Faces { front: 30, leaf: 33, abort: 51 }),
        },
    ],
};

const KNOWN: &[Known] = &[SHADOWS, VBUFFER, PROBES];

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
/// s[100:103]` with `dim` = `mode` (s100-s103: no known program uses them; s48-s51,
/// first, are live through VBuffer walk 7).
fn marker(mode: u32, data: u8, addresses: [u8; 12]) -> [u32; 5] {
    let packed = |k: usize| addresses[k..(k + 4).min(12)].iter().enumerate().fold(0u32, |a, (i, &r)| a | u32::from(r) << (8 * i));
    [
        0xF19C_BF07 | mode << 3,
        (RSRC / 4) << 16 | u32::from(data) << 8 | u32::from(addresses[0]),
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
const WALK_ID: u8 = 209;
const SAVED: u8 = 210;
const KEEP: u8 = 240;
const CHECKED: u8 = 244;
/// The markers' resource SGPRs (top level low and high, ray flags, mask).
const RSRC: u32 = 100;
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
    let program = KNOWN.iter().position(|k| k.len == code.len() && k.words.iter().all(|&(at, w)| word(at) == Some(w)))?;
    let known = &KNOWN[program];
    let mut words: Vec<u32> = (0..code.len() / 4).map(|i| word(4 * i).unwrap_or(NOP)).collect();
    for (n, w) in known.walks.iter().enumerate() {
        let stub_at = words.len();
        let flags = match &w.hand {
            Hand::Closest(c) => c.flags,
            Hand::First { .. } => 0,
            Hand::Faces(_) => FORCE_NON_OPAQUE,
        };
        let mut stub = vec![s_mov(RSRC, u32::from(w.tlas.0)), s_mov(RSRC + 1, u32::from(w.tlas.1))];
        if flags <= 64 {
            stub.push(s_mov(RSRC + 2, 0x80 + flags));
        } else {
            stub.extend([s_mov(RSRC + 2, 0xFF), flags]);
        }
        match w.mask {
            Mask::Literal(m) => stub.extend([s_mov(RSRC + 3, 0xFF), m]),
            Mask::Sgpr(s) => stub.push(s_mov(RSRC + 3, u32::from(s))),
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
                    // The walk's number for the check's counts per walk: 8 per known program.
                    stub.push(v_mov(WALK_ID, 0x80 + (8 * program + n) as u32));
                    let walk_results = [w.tmax, c.i, c.j, c.kind, c.leaf, c.instance, c.abort, KEEP, WALK_ID, KEEP, KEEP, KEEP];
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
            Hand::Faces(f) => {
                stub.push(s_mov(ENTRY_EXEC, EXEC_LO));
                stub.extend(marker(START, P, ray));
                if verify {
                    stub.push(v_mov(KEEP, vgpr(P)));
                }
                stub.push(v_cmp(V_CMP_EQ_U32, MINUS_ONE, P));
                stub.push(branch(S_CBRANCH_VCCNZ, at(&stub), w.walk / 4));
                if verify {
                    stub.push(v_mov(SAVED, vgpr(f.front)));
                }
                stub.push(s_mov(LOOPING, EXEC_LO));
                stub.push(s_mov(TURNS, ZERO));
                // The loop: the traversal to its next candidate (every
                // triangle is one).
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
                // A front face (hit kind 0xFE): `front` lowered to its
                // distance, not taken; a back face taken.
                stub.push(v_cmp(V_CMP_EQ_U32, 0xFF, K));
                stub.push(0xFE);
                stub.push(vop2(V_MIN_F32, K + 3, vgpr(f.front), P + 1));
                stub.push(vop2(V_CNDMASK_B32, f.front, vgpr(f.front), K + 3));
                stub.push(v_mov(X, ZERO));
                stub.push(vop2(V_CNDMASK_B32, X, 0x81, X));
                stub.extend(marker(TAKE, K, [X; 12]));
                stub.push(branch(S_BRANCH, at(&stub), looping));
                let done = at(&stub);
                stub[to_done] = branch(S_CBRANCH_VCCZ, stub_at + to_done, done);
                stub[to_capped] = branch(S_CBRANCH_SCC1, stub_at + to_capped, done);
                stub.push(s_mov(EXEC_LO, ENTRY_EXEC));
                stub.extend(marker(COMMITTED_HIT, P, ray));
                stub.extend(marker(COMMITTED, K, ray));
                if verify {
                    stub.push(v_mov(f.front, vgpr(SAVED)));
                    stub.push(branch(S_BRANCH, at(&stub), w.walk / 4));
                    let check_at = at(&stub);
                    let exit_word = words[w.exit / 4];
                    words[w.exit / 4] = branch(S_BRANCH, w.exit / 4, check_at);
                    stub.push(exit_word);
                    stub.push(v_mov(WALK_ID, 0x80 + (8 * program + n) as u32));
                    // The walk keeps no I, J, hit kind or instance: the
                    // host's own there; its leaf also where the check looks
                    // for a hit (the instance's place).
                    let walk_results = [w.tmax, P + 2, P + 3, K, f.leaf, f.leaf, f.abort, KEEP, WALK_ID, KEEP, KEEP, KEEP];
                    stub.extend(marker(CHECK, CHECKED, walk_results));
                    stub.push(branch(S_BRANCH, at(&stub), w.exit / 4 + 1));
                } else {
                    stub.push(v_cmp(V_CMP_NE_U32, ZERO, P));
                    stub.push(vop2(V_CNDMASK_B32, w.tmax, vgpr(w.tmax), P + 1));
                    stub.push(vop2(V_CNDMASK_B32, f.leaf, vgpr(f.leaf), K + 1));
                    stub.push(v_mov(f.abort, ZERO));
                    stub.push(s_mov(EXEC_LO, LOOPING));
                    stub.push(v_mov(f.abort, MINUS_ONE));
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
        // The decoder follows the code's flow: conditional branches first
        // to every walk's entry and candidate code, as the program's own
        // branches lead there.
        let mut n = 0;
        for w in k.walks {
            let mut to = vec![w.enter_at];
            if let Hand::Closest(c) = &w.hand {
                to.push(c.any_hit.0);
            }
            for t in to {
                words[n] = branch(4, n, t / 4);
                n += 1;
            }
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

    /// The markers of a known program's stubs, in order.
    fn expected(k: &Known, verify: bool) -> Vec<u32> {
        k.walks
            .iter()
            .flat_map(|w| match (&w.hand, verify) {
                (Hand::First { .. }, _) => vec![FIRST_HIT],
                (Hand::Closest(_), false) | (Hand::Faces(_), false) => vec![START, PROCEED, CANDIDATE, TAKE, COMMITTED_HIT, COMMITTED],
                (Hand::Closest(_), true) => vec![START, PROCEED, CANDIDATE, TAKE, CHECK],
                (Hand::Faces(_), true) => vec![START, PROCEED, CANDIDATE, TAKE, COMMITTED_HIT, COMMITTED, CHECK],
            })
            .collect()
    }

    #[test]
    fn vbuffer_stub_decodes() {
        let code = program(&VBUFFER);
        let patched = patch_with(&code, false).expect("known");
        let n = names(&patched, code.len());
        assert_eq!(n[..6], ["s_mov_b32", "s_mov_b32", "s_mov_b32", "s_mov_b32", "s_mov_b32", "image_bvh64_intersect_ray"]);
        assert_eq!(modes(&patched, code.len()), expected(&VBUFFER, false));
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
        assert_eq!(modes(&verify, code.len()), expected(&VBUFFER, true));
        // The walk's exit goes through the check.
        let exit = u32::from_le_bytes(verify[0x1C00..0x1C04].try_into().unwrap());
        assert_eq!(exit >> 16, 0xBF82);
    }

    /// The real programs, dumped (`VICTORY_RTPATCH_DUMPS`: a folder of `<hash>-0.bin`): every walk patched, the
    /// result decodes, one START marker a closest-hit walk, one marker a first-hit walk.
    #[test]
    #[ignore = "needs the dumped programs"]
    fn real_programs_patch() {
        let dir = std::env::var("VICTORY_RTPATCH_DUMPS").expect("VICTORY_RTPATCH_DUMPS");
        for k in KNOWN {
            let code = std::fs::read(format!("{dir}/{}-0.bin", k.hash)).expect("the dump");
            for verify in [false, true] {
                let patched = patch_with(&code, verify).unwrap_or_else(|| panic!("{} patches", k.hash));
                let m = modes(&patched, code.len());
                assert_eq!(m, expected(k, verify), "{}", k.hash);
                for w in k.walks {
                    let at = u32::from_le_bytes(patched[w.enter_at..w.enter_at + 4].try_into().unwrap());
                    assert_eq!(at >> 16, 0xBF82, "{} {:#x}", k.hash, w.enter_at);
                }
            }
        }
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
