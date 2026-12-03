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
    First {
        result: u8,
        /// The ray flags the loop implies (rt-native/cullscan.py): 0x10 (cull
        /// back faces) where its cull switch is 1, 0x20 (front faces) for -1.
        flags: u32,
    },
    /// Closest hit: the committed hit's console values.
    Closest(Closest),
    /// Faces: every triangle a candidate (the walk forces them all
    /// non-opaque and culls nothing); a back face is taken (the extent shrinks
    /// to it), a front face only lowers [`Faces::front`] to its distance.
    Faces(Faces),
    /// A packet walk: see [`Packet`].
    Packet(Packet),
}

/// A packet walk (the shadow programs' tiled traversals, 32-bit node tests
/// on descriptors): the wave walks one node at a time, the node in an SGPR,
/// each lane testing its own ray; a lane leaves at its first accepted hit.
/// The host's query per lane instead, ending at the first hit taken; the
/// program's candidate code runs for non-opaque triangles once per instance
/// among the lanes (it reads the instance in an SGPR, as the walk had it).
struct Packet {
    /// The SGPR with the walking lanes (a lane mask) where the stub starts.
    lanes: u8,
    /// Where the candidate code reads the candidate's distance and leaf.
    t: u8,
    leaf: u8,
    /// The SGPR the candidate code reads the instance from.
    instance: u8,
    /// The program's one-word instructions that derive other SGPRs from the
    /// instance (copied, in order, after it is set).
    derive: &'static [usize],
    /// The program's candidate code `[from, to)`: it takes a candidate by
    /// setting the extent ([`Walk::tmax`]) to its distance.
    any_hit: (usize, usize),
    /// SGPRs the candidate code reads as EXEC saved before it.
    exec_saves: &'static [u8],
    /// Where the program reads the hit's leaf and instance after the walk
    /// (0 where none; some walks keep no instance).
    leaf_out: u8,
    instance_out: Option<u8>,
    /// The ray flags (0x4: the first hit taken ends the query).
    flags: u32,
    /// What the program's walk starts from that the query and the candidate
    /// code write (put back before it in verify mode): VGPRs, SGPRs.
    restore: &'static [u8],
    restore_s: &'static [u8],
    /// The top level's address >> 8 in `Walk::tlas.0` (`.1` unused), not
    /// the pair.
    tlas_shifted: bool,
    /// The walk's step count: it gives up at 0xFFFF steps (the check counts
    /// those, as aborted walks).
    steps: u8,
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
    /// The `s_branch` that enters the walk (replaced); for a packet walk the
    /// instruction before it (the stub runs it first).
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
/// shadow ray (first hit, opaque); instance mask 0x80 for the first (its loop
/// tests bit 31 of the instance word), 0x40 for the other two (bit 30); the
/// result register holds 0 for nothing, a triangle hit is written as 1 (the
/// walk writes the hit node's pointer; bit 2 of it, a non-triangle node, is
/// all the code after reads besides 0).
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
            hand: Hand::First { result: 15, flags: 0x0 },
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
            mask: Mask::Literal(0x40),
            hand: Hand::First { result: 14, flags: 0x10 },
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
            mask: Mask::Literal(0x40),
            hand: Hand::First { result: 14, flags: 0x10 },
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

/// CS_GatherAlphaVBuffer_WithFar (`36f04a4ed0ad1d9b`, wave32): four walks; 1-3 the ScreenProbes walks' template
/// (rt-native/transfer.py from SP1, SP2, SP3), instance mask 0x48; walk 4 its own (see there), mask 0x58.
const GATHER_ALPHA: Known = Known {
    hash: "36f04a4ed0ad1d9b",
    len: 17728,
    words: &[
        (0x508, 0xBF82_0003),
        (0x780, 0xF19C_9F07),
        (0xB44, 0x7DAA_6681),
        (0xDB8, 0xBEFE_0302),
        (0xEF0, 0xBEFE_030F),
        (0x1408, 0xBF82_0003),
        (0x1670, 0xF19C_9F07),
        (0x1A34, 0x7DAA_7481),
        (0x1DB0, 0xBEFE_0302),
        (0x1EE8, 0xBEFE_0325),
        (0x2014, 0xBF82_0002),
        (0x2278, 0xF19C_9F07),
        (0x263C, 0x7DAA_7481),
        (0x28A8, 0xBEFE_0302),
        (0x29E0, 0xBEFE_0313),
        (0x3A48, 0xBF82_0003),
        (0x3CB8, 0xF19C_9F07),
        (0x4038, 0x7DAA_5C81),
        (0x4210, 0xBEFE_0302),
        (0x4348, 0xBEFE_030B),
    ],
    walks: &[
        Walk {
            enter_at: 0x508,
            walk: 0x518,
            exit: 0xEF0,
            tlas: (8, 9),
            tmin: 19,
            tmax: 11,
            origin: [25, 27, 30],
            direction: [24, 26, 28],
            scratch: 200,
            mask: Mask::Literal(0x48),
            hand: Hand::Closest(Closest {
                i: 6,
                j: 5,
                kind: 16,
                leaf: 18,
                instance: 15,
                abort: 39,
                flags: 0x2,
                any_hit: (0xB44, 0xDB8),
                candidate: Candidate { t: 37, i: 46, j: 47, kind: 48, leaf: &[50, 19], instance: &[49, 21], not_opaque: 51 },
                exec_saves: &[2, 39],
                restore: &[5, 6, 10, 11, 15, 16, 17, 18, 19, 20, 21, 23, 46, 47, 48],
            }),
        },
        Walk {
            enter_at: 0x1408,
            walk: 0x1418,
            exit: 0x1EE8,
            tlas: (14, 15),
            tmin: 10,
            tmax: 28,
            origin: [33, 35, 37],
            direction: [31, 34, 36],
            scratch: 200,
            mask: Mask::Literal(0x48),
            hand: Hand::Closest(Closest {
                i: 6,
                j: 5,
                kind: 20,
                leaf: 22,
                instance: 23,
                abort: 25,
                flags: 0x2,
                any_hit: (0x1A34, 0x1DB0),
                candidate: Candidate { t: 45, i: 53, j: 54, kind: 55, leaf: &[57, 10], instance: &[56, 29], not_opaque: 58 },
                exec_saves: &[2, 40],
                restore: &[5, 6, 10, 11, 15, 16, 17, 20, 21, 22, 23, 24, 26, 28, 29, 32, 53, 54, 55, 61, 63],
            }),
        },
        Walk {
            enter_at: 0x2014,
            walk: 0x2020,
            exit: 0x29E0,
            tlas: (12, 13),
            tmin: 31,
            tmax: 27,
            origin: [37, 38, 39],
            direction: [40, 41, 42],
            scratch: 200,
            mask: Mask::Literal(0x48),
            hand: Hand::Closest(Closest {
                i: 6,
                j: 5,
                kind: 20,
                leaf: 22,
                instance: 23,
                abort: 25,
                flags: 0x2,
                any_hit: (0x263C, 0x28A8),
                candidate: Candidate { t: 45, i: 53, j: 54, kind: 55, leaf: &[57, 31], instance: &[56, 32], not_opaque: 58 },
                exec_saves: &[2, 39],
                restore: &[5, 6, 11, 15, 17, 20, 21, 22, 23, 24, 27, 31, 32, 53, 54, 55],
            }),
        },
        // Walk 4: a ray straight up (direction 0 0 1) that keeps the nearest surface of one material class in v9/v25
        // (its own any-hit code) and the nearest hit's distance in v4; only v4, v9 and v25 are read after it. I, J, hit
        // kind and the instance are not kept: the host's own registers stand there; the leaf (v23) also in the
        // instance's place for the check.
        Walk {
            enter_at: 0x3A48,
            walk: 0x3A58,
            exit: 0x4348,
            tlas: (8, 9),
            tmin: 7,
            tmax: 4,
            origin: [26, 27, 29],
            direction: [13, 8, 28],
            scratch: 200,
            mask: Mask::Literal(0x58),
            hand: Hand::Closest(Closest {
                i: 202,
                j: 203,
                kind: 204,
                leaf: 23,
                instance: 23,
                abort: 38,
                flags: 0x10,
                any_hit: (0x4038, 0x4210),
                candidate: Candidate { t: 37, i: 202, j: 203, kind: 204, leaf: &[7], instance: &[12], not_opaque: 46 },
                exec_saves: &[2, 3],
                restore: &[4, 7, 9, 12, 23, 24, 25, 45, 46, 47],
            }),
        },
    ],
};

/// CS_Primary_GatherVBuffer_WithFar (`3592426e3e9142d8`, wave32): eight walks, seven closest-hit (the ScreenProbes
/// walks' template, rt-native/transfer.py) and one faces walk (0x77E8, VBuffer walk 7's template).
const PRIMARY_GATHER: Known = Known {
    hash: "3592426e3e9142d8",
    len: 39552,
    words: &[
        (0x97C, 0xBF82_0138),
        (0xBD0, 0xBF82_0411),
        (0xDF0, 0xBF82_0E17),
        (0x10C8, 0xF19C_9F07),
        (0x148C, 0x7DAA_7081),
        (0x1808, 0xBEFE_0302),
        (0x1940, 0xBEFE_030D),
        (0x1E80, 0xF19C_9F07),
        (0x2244, 0x7DAA_6881),
        (0x24B8, 0xBEFE_0302),
        (0x25F0, 0xBEFE_030D),
        (0x2B3C, 0xBF82_0002),
        (0x2DB0, 0xF19C_9F07),
        (0x3174, 0x7DAA_7481),
        (0x33E8, 0xBEFE_0302),
        (0x3520, 0xBEFE_030D),
        (0x3A44, 0xBF82_0002),
        (0x3CA8, 0xF19C_9F07),
        (0x406C, 0x7DAA_8481),
        (0x43E8, 0xBEFE_0302),
        (0x4520, 0xBEFE_031B),
        (0x4640, 0xBF82_0305),
        (0x48A8, 0xF19C_9F07),
        (0x4C6C, 0x7DAA_7681),
        (0x4FE8, 0xBEFE_0302),
        (0x5120, 0xBEFE_0311),
        (0x524C, 0xBF82_0EB6),
        (0x54B0, 0xF19C_9F07),
        (0x5874, 0x7DAA_7C81),
        (0x5AE0, 0xBEFE_0302),
        (0x5C18, 0xBEFE_0318),
        (0x77D8, 0xBF82_0003),
        (0x7A50, 0xF19C_9F07),
        (0x7F68, 0xBEFE_030D),
        (0x8F80, 0xF19C_9F07),
        (0x9344, 0x7DAA_7681),
        (0x95B0, 0xBEFE_0302),
        (0x96E8, 0xBEFE_0313),
    ],
    walks: &[
        Walk {
            enter_at: 0x97C,
            walk: 0xE60,
            exit: 0x1940,
            tlas: (6, 7),
            tmin: 10,
            tmax: 20,
            origin: [30, 32, 35],
            direction: [29, 31, 33],
            scratch: 200,
            mask: Mask::Literal(0x58),
            hand: Hand::Closest(Closest {
                i: 13,
                j: 14,
                kind: 12,
                leaf: 22,
                instance: 21,
                abort: 44,
                flags: 0x2,
                any_hit: (0x148C, 0x1808),
                candidate: Candidate { t: 42, i: 51, j: 52, kind: 53, leaf: &[55, 10], instance: &[54, 27], not_opaque: 56 },
                exec_saves: &[2, 19],
                restore: &[10, 11, 12, 13, 14, 15, 16, 19, 20, 21, 22, 23, 24, 26, 27, 28, 51, 52, 53, 59, 61],
            }),
        },
        Walk {
            enter_at: 0xBD0,
            walk: 0x1C18,
            exit: 0x25F0,
            tlas: (6, 7),
            tmin: 19,
            tmax: 20,
            origin: [26, 28, 31],
            direction: [25, 27, 29],
            scratch: 200,
            mask: Mask::Literal(0x58),
            hand: Hand::Closest(Closest {
                i: 13,
                j: 14,
                kind: 12,
                leaf: 11,
                instance: 16,
                abort: 40,
                flags: 0x2,
                any_hit: (0x2244, 0x24B8),
                candidate: Candidate { t: 38, i: 47, j: 48, kind: 49, leaf: &[51, 19], instance: &[50, 22], not_opaque: 52 },
                exec_saves: &[2, 19],
                restore: &[10, 11, 12, 13, 14, 15, 16, 19, 20, 21, 22, 24, 47, 48, 49, 50],
            }),
        },
        Walk {
            enter_at: 0x2B3C,
            walk: 0x2B48,
            exit: 0x3520,
            tlas: (6, 7),
            tmin: 23,
            tmax: 17,
            origin: [32, 34, 41],
            direction: [31, 33, 35],
            scratch: 200,
            mask: Mask::Literal(0x58),
            hand: Hand::Closest(Closest {
                i: 13,
                j: 14,
                kind: 12,
                leaf: 20,
                instance: 21,
                abort: 46,
                flags: 0x2,
                any_hit: (0x3174, 0x33E8),
                candidate: Candidate { t: 44, i: 53, j: 54, kind: 55, leaf: &[57, 23], instance: &[56, 26], not_opaque: 58 },
                exec_saves: &[2, 63],
                restore: &[12, 13, 14, 17, 20, 21, 22, 23, 24, 25, 26, 30, 53, 54, 55],
            }),
        },
        Walk {
            enter_at: 0x3A44,
            walk: 0x3A50,
            exit: 0x4520,
            tlas: (12, 13),
            tmin: 22,
            tmax: 36,
            origin: [40, 43, 46],
            direction: [39, 41, 45],
            scratch: 200,
            mask: Mask::Literal(0x58),
            hand: Hand::Closest(Closest {
                i: 13,
                j: 14,
                kind: 12,
                leaf: 20,
                instance: 30,
                abort: 32,
                flags: 0x2,
                any_hit: (0x406C, 0x43E8),
                candidate: Candidate { t: 53, i: 61, j: 62, kind: 63, leaf: &[65, 22], instance: &[64, 34], not_opaque: 66 },
                exec_saves: &[2, 61],
                restore: &[12, 13, 14, 20, 21, 22, 24, 25, 26, 30, 31, 33, 34, 36, 37, 42, 61, 62, 63, 69, 71],
            }),
        },
        Walk {
            enter_at: 0xDF0,
            walk: 0x4650,
            exit: 0x5120,
            tlas: (12, 13),
            tmin: 10,
            tmax: 28,
            origin: [33, 36, 39],
            direction: [32, 35, 37],
            scratch: 200,
            mask: Mask::Literal(0x58),
            hand: Hand::Closest(Closest {
                i: 13,
                j: 14,
                kind: 12,
                leaf: 20,
                instance: 25,
                abort: 27,
                flags: 0x2,
                any_hit: (0x4C6C, 0x4FE8),
                candidate: Candidate { t: 46, i: 54, j: 55, kind: 56, leaf: &[58, 10], instance: &[57, 30], not_opaque: 59 },
                exec_saves: &[2, 27],
                restore: &[10, 11, 12, 13, 14, 15, 16, 19, 20, 22, 24, 25, 26, 28, 30, 34, 54, 55, 56, 62, 64],
            }),
        },
        Walk {
            enter_at: 0x4640,
            walk: 0x5258,
            exit: 0x5C18,
            tlas: (6, 7),
            tmin: 22,
            tmax: 17,
            origin: [36, 38, 39],
            direction: [40, 41, 42],
            scratch: 200,
            mask: Mask::Literal(0x58),
            hand: Hand::Closest(Closest {
                i: 13,
                j: 14,
                kind: 12,
                leaf: 20,
                instance: 30,
                abort: 32,
                flags: 0x2,
                any_hit: (0x5874, 0x5AE0),
                candidate: Candidate { t: 49, i: 57, j: 58, kind: 59, leaf: &[61, 22], instance: &[60, 35], not_opaque: 62 },
                exec_saves: &[2, 57],
                restore: &[12, 13, 14, 17, 20, 21, 22, 24, 25, 26, 30, 31, 35, 57, 58, 59],
            }),
        },
        Walk {
            enter_at: 0x77D8,
            walk: 0x77E8,
            exit: 0x7F68,
            tlas: (6, 7),
            tmin: 19,
            tmax: 14,
            origin: [7, 8, 9],
            direction: [5, 6, 4],
            scratch: 200,
            mask: Mask::Literal(0xFF),
            hand: Hand::Faces(Faces { front: 17, leaf: 19, abort: 46 }),
        },
        Walk {
            enter_at: 0x524C,
            walk: 0x8D28,
            exit: 0x96E8,
            tlas: (6, 7),
            tmin: 32,
            tmax: 29,
            origin: [34, 35, 36],
            direction: [37, 38, 39],
            scratch: 200,
            mask: Mask::Literal(0x58),
            hand: Hand::Closest(Closest {
                i: 13,
                j: 14,
                kind: 12,
                leaf: 20,
                instance: 25,
                abort: 27,
                flags: 0x2,
                any_hit: (0x9344, 0x95B0),
                candidate: Candidate { t: 46, i: 54, j: 55, kind: 56, leaf: &[58, 32], instance: &[57, 33], not_opaque: 59 },
                exec_saves: &[2, 62],
                restore: &[11, 12, 13, 14, 15, 19, 20, 24, 25, 26, 29, 32, 33, 54, 55, 56],
            }),
        },
    ],
};

/// CS_IrradianceCache_GatherVBuffer_WithFar (`b58eb3ca6ee46427`, wave32): eight walks, as the primary gather's
/// (seven closest-hit, one faces walk at 0x7050).
const IRRADIANCE_GATHER: Known = Known {
    hash: "b58eb3ca6ee46427",
    len: 37440,
    words: &[
        (0x898, 0xBF82_0139),
        (0xAEC, 0xBF82_0412),
        (0xD0C, 0xBF82_0E18),
        (0xFE8, 0xF19C_9F07),
        (0x13AC, 0x7DAA_7281),
        (0x1728, 0xBEFE_0302),
        (0x1860, 0xBEFE_0317),
        (0x1DA0, 0xF19C_9F07),
        (0x2164, 0x7DAA_6A81),
        (0x23D8, 0xBEFE_0302),
        (0x2510, 0xBEFE_0317),
        (0x2A5C, 0xBF82_0002),
        (0x2CD0, 0xF19C_9F07),
        (0x3094, 0x7DAA_7681),
        (0x3308, 0xBEFE_0302),
        (0x3440, 0xBEFE_0315),
        (0x3964, 0xBF82_0002),
        (0x3BC8, 0xF19C_9F07),
        (0x3F8C, 0x7DAA_8681),
        (0x4308, 0xBEFE_0302),
        (0x4440, 0xBEFE_0338),
        (0x4560, 0xBF82_0305),
        (0x47C8, 0xF19C_9F07),
        (0x4B8C, 0x7DAA_7881),
        (0x4F08, 0xBEFE_0302),
        (0x5040, 0xBEFE_0317),
        (0x516C, 0xBF82_0CE0),
        (0x53D0, 0xF19C_9F07),
        (0x5794, 0x7DAA_7E81),
        (0x5A00, 0xBEFE_0302),
        (0x5B38, 0xBEFE_0334),
        (0x7044, 0xBF82_0002),
        (0x72B8, 0xF19C_9F07),
        (0x77D0, 0xBEFE_0315),
        (0x8748, 0xF19C_9F07),
        (0x8B0C, 0x7DAA_7881),
        (0x8D78, 0xBEFE_0302),
        (0x8EB0, 0xBEFE_033B),
    ],
    walks: &[
        Walk {
            enter_at: 0x898,
            walk: 0xD80,
            exit: 0x1860,
            tlas: (20, 7),
            tmin: 15,
            tmax: 21,
            origin: [31, 33, 36],
            direction: [30, 32, 34],
            scratch: 200,
            mask: Mask::Literal(0x58),
            hand: Hand::Closest(Closest {
                i: 13,
                j: 14,
                kind: 12,
                leaf: 23,
                instance: 22,
                abort: 45,
                flags: 0x2,
                any_hit: (0x13AC, 0x1728),
                candidate: Candidate { t: 43, i: 52, j: 53, kind: 54, leaf: &[56, 15], instance: &[55, 28], not_opaque: 57 },
                exec_saves: &[2, 59],
                restore: &[11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 23, 24, 25, 26, 28, 29, 52, 53, 54, 60, 62],
            }),
        },
        Walk {
            enter_at: 0xAEC,
            walk: 0x1B38,
            exit: 0x2510,
            tlas: (20, 7),
            tmin: 20,
            tmax: 21,
            origin: [27, 29, 32],
            direction: [26, 28, 30],
            scratch: 200,
            mask: Mask::Literal(0x58),
            hand: Hand::Closest(Closest {
                i: 13,
                j: 14,
                kind: 12,
                leaf: 15,
                instance: 17,
                abort: 41,
                flags: 0x2,
                any_hit: (0x2164, 0x23D8),
                candidate: Candidate { t: 39, i: 48, j: 49, kind: 50, leaf: &[52, 20], instance: &[51, 24], not_opaque: 53 },
                exec_saves: &[2, 59],
                restore: &[11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 24, 25, 48, 49, 50, 51],
            }),
        },
        Walk {
            enter_at: 0x2A5C,
            walk: 0x2A68,
            exit: 0x3440,
            tlas: (6, 7),
            tmin: 24,
            tmax: 18,
            origin: [33, 35, 42],
            direction: [32, 34, 36],
            scratch: 200,
            mask: Mask::Literal(0x58),
            hand: Hand::Closest(Closest {
                i: 13,
                j: 14,
                kind: 12,
                leaf: 21,
                instance: 22,
                abort: 47,
                flags: 0x2,
                any_hit: (0x3094, 0x3308),
                candidate: Candidate { t: 45, i: 54, j: 55, kind: 56, leaf: &[58, 24], instance: &[57, 27], not_opaque: 59 },
                exec_saves: &[2, 63],
                restore: &[12, 13, 14, 18, 21, 22, 23, 24, 25, 26, 27, 31, 54, 55, 56],
            }),
        },
        Walk {
            enter_at: 0x3964,
            walk: 0x3970,
            exit: 0x4440,
            tlas: (20, 21),
            tmin: 23,
            tmax: 37,
            origin: [41, 43, 47],
            direction: [40, 42, 45],
            scratch: 200,
            mask: Mask::Literal(0x58),
            hand: Hand::Closest(Closest {
                i: 13,
                j: 14,
                kind: 12,
                leaf: 21,
                instance: 31,
                abort: 33,
                flags: 0x2,
                any_hit: (0x3F8C, 0x4308),
                candidate: Candidate { t: 54, i: 62, j: 63, kind: 64, leaf: &[66, 23], instance: &[65, 38], not_opaque: 67 },
                exec_saves: &[2, 61],
                restore: &[12, 13, 14, 21, 22, 23, 25, 26, 27, 31, 32, 34, 35, 37, 38, 44, 62, 63, 64, 70, 71],
            }),
        },
        Walk {
            enter_at: 0xD0C,
            walk: 0x4570,
            exit: 0x5040,
            tlas: (22, 7),
            tmin: 11,
            tmax: 29,
            origin: [34, 37, 40],
            direction: [33, 35, 39],
            scratch: 200,
            mask: Mask::Literal(0x58),
            hand: Hand::Closest(Closest {
                i: 13,
                j: 14,
                kind: 12,
                leaf: 21,
                instance: 26,
                abort: 28,
                flags: 0x2,
                any_hit: (0x4B8C, 0x4F08),
                candidate: Candidate { t: 47, i: 55, j: 56, kind: 57, leaf: &[59, 11], instance: &[58, 17], not_opaque: 60 },
                exec_saves: &[2, 60],
                restore: &[11, 12, 13, 14, 15, 16, 17, 20, 21, 23, 25, 26, 27, 29, 31, 38, 55, 56, 57, 63, 65],
            }),
        },
        Walk {
            enter_at: 0x4560,
            walk: 0x5178,
            exit: 0x5B38,
            tlas: (6, 7),
            tmin: 23,
            tmax: 18,
            origin: [37, 39, 40],
            direction: [41, 42, 43],
            scratch: 200,
            mask: Mask::Literal(0x58),
            hand: Hand::Closest(Closest {
                i: 13,
                j: 14,
                kind: 12,
                leaf: 21,
                instance: 31,
                abort: 33,
                flags: 0x2,
                any_hit: (0x5794, 0x5A00),
                candidate: Candidate { t: 50, i: 58, j: 59, kind: 60, leaf: &[62, 23], instance: &[61, 36], not_opaque: 63 },
                exec_saves: &[2, 60],
                restore: &[12, 13, 14, 18, 21, 22, 23, 25, 26, 27, 31, 32, 36, 58, 59, 60],
            }),
        },
        Walk {
            enter_at: 0x7044,
            walk: 0x7050,
            exit: 0x77D0,
            tlas: (6, 7),
            tmin: 29,
            tmax: 18,
            origin: [9, 8, 10],
            direction: [7, 6, 5],
            scratch: 200,
            mask: Mask::Literal(0xFF),
            hand: Hand::Faces(Faces { front: 19, leaf: 29, abort: 48 }),
        },
        Walk {
            enter_at: 0x516C,
            walk: 0x84F0,
            exit: 0x8EB0,
            tlas: (20, 7),
            tmin: 33,
            tmax: 30,
            origin: [35, 36, 37],
            direction: [38, 39, 40],
            scratch: 200,
            mask: Mask::Literal(0x58),
            hand: Hand::Closest(Closest {
                i: 13,
                j: 14,
                kind: 12,
                leaf: 21,
                instance: 26,
                abort: 28,
                flags: 0x2,
                any_hit: (0x8B0C, 0x8D78),
                candidate: Candidate { t: 47, i: 55, j: 56, kind: 57, leaf: &[59, 33], instance: &[58, 34], not_opaque: 60 },
                exec_saves: &[2, 62],
                restore: &[12, 13, 14, 15, 16, 20, 21, 25, 26, 27, 30, 33, 34, 55, 56, 57],
            }),
        },
    ],
};

/// CS_IrradianceCache_ShadowTrace_WithFar (`f607780aa8e502d0`, wave32): two
/// first-hit shadow rays, the template of CS_RaytraceShadows' walks
/// (rt-native/transfer.py from SH1). Walk 1 on the near top level (s4 s5,
/// extent v14), walk 2 on the far one (s20 s21) from where the first ended
/// (extent v46); tmin v7 (0), which is also the result read after the exit
/// (0 nothing). Instance mask 0x40: the loop's test is bit 30 of the instance
/// word (`v_lshrrev_b32 vX, 30, ...` and 1; CS_RaytraceShadows tests bit 31).
const SHADOW_TRACE: Known = Known {
    hash: "f607780aa8e502d0",
    len: 5120,
    words: &[
        (0x428, 0xBF82_0003),
        (0x688, 0xF19C_9F07),
        (0xB38, 0xBEFE_0307),
        (0xC24, 0xBF82_0002),
        (0xE80, 0xF19C_9F07),
        (0x1340, 0xBEFE_0316),
    ],
    walks: &[
        Walk {
            enter_at: 0x428,
            walk: 0x438,
            exit: 0xB38,
            tlas: (4, 5),
            tmin: 7,
            tmax: 14,
            origin: [45, 2, 4],
            direction: [12, 11, 10],
            scratch: 200,
            mask: Mask::Literal(0x40),
            hand: Hand::First { result: 7, flags: 0x0 },
        },
        Walk {
            enter_at: 0xC24,
            walk: 0xC30,
            exit: 0x1340,
            tlas: (20, 21),
            tmin: 7,
            tmax: 46,
            origin: [45, 2, 4],
            direction: [8, 12, 40],
            scratch: 200,
            mask: Mask::Literal(0x40),
            hand: Hand::First { result: 7, flags: 0x20 },
        },
    ],
};

/// CS_RTDistantShadowTrace32_Tiled (`a1b20bc47e3c9597`, wave32): packet
/// walks of the sun's shadow rays (rt-native/NOTES.md). Walk A (0x908 ..
/// 0x1714): the ray from 4096 units toward the sun (origin v12 v17 v18,
/// direction v14 v15 v16 = s18 s22 s62, from v22 to v27), lanes in s90, the
/// top level at s36 s37 (unmasked: the stub masks it), instance mask 0xA0
/// (the instance word's bits 29 and 31), back faces culled, opacity as the
/// instances say; the candidate code (0x1318) tests alpha by the material
/// and a texture at the hit, reading the instance in s92 and its offset in
/// s40 s41; the hit's leaf and instance are read after the exit (v24 v25,
/// the material looked up from them). Walks C and D (0x2D18, 0x3DB0) are A
/// and B again for the program's other half (origin v17 v18 v19, top levels
/// s80 s81 and s76 s77); specs from rt-native/packetspec.py.
const DISTANT: Known = Known {
    hash: "a1b20bc47e3c9597",
    len: 21952,
    words: &[
        (0x8BC, 0xBF85_0396),
        (0x904, 0xBF80_0000),
        (0x96C, 0xF198_9F07),
        (0x98C, 0x9002_835C),
        (0x990, 0xBE83_0380),
        (0x998, 0x8FA8_8602),
        (0x1050, 0xF198_9F07),
        (0x1544, 0x7E36_032D),
        (0x1720, 0x7E2E_0280),
        (0x1968, 0xBF85_038F),
        (0x199C, 0xBF80_0000),
        (0x1A04, 0xF198_9F07),
        (0x1A24, 0x9002_835D),
        (0x1A28, 0xBE83_0380),
        (0x1A30, 0x8FA8_8602),
        (0x25D8, 0x7E32_032A),
        (0x27A8, 0x361C_3284),
        (0x2D14, 0x7E32_031E),
        (0x2D7C, 0xF198_9F07),
        (0x2D9C, 0x9002_8357),
        (0x2DA0, 0xBE83_0380),
        (0x2DA8, 0x8F90_8602),
        (0x3B30, 0x7E30_0280),
        (0x3DAC, 0xBF80_0000),
        (0x3E14, 0xF198_9F07),
        (0x3E34, 0x9002_8356),
        (0x3E38, 0xBE83_0380),
        (0x3E40, 0x8F90_8602),
        (0x4BB8, 0x7D8A_3480),
    ],
    walks: &[Walk {
        enter_at: 0x904,
        walk: 0x908,
        exit: 0x1720,
        tlas: (36, 37),
        tmin: 22,
        tmax: 27,
        origin: [12, 17, 18],
        direction: [14, 15, 16],
        scratch: 200,
        mask: Mask::Literal(0xA0),
        hand: Hand::Packet(Packet {
            lanes: 90,
            t: 45,
            leaf: 29,
            instance: 92,
            derive: &[0x98C, 0x990, 0x998],
            any_hit: (0x1318, 0x1550),
            exec_saves: &[1],
            leaf_out: 24,
            instance_out: Some(25),
            flags: 0x14,
            restore: &[24, 25, 27],
            restore_s: &[24, 92],
            tlas_shifted: false,
            steps: 26,
        }),
    },
    // Walk B (0x19A0 .. 0x2748): the far top level (s76 s77, in s36 s37),
    // the same ray from v20 to v21, lanes in s91, the instance in s93; only
    // the hit's leaf is read after it (v25).
    Walk {
        enter_at: 0x199C,
        walk: 0x19A0,
        exit: 0x27A8,
        tlas: (36, 37),
        tmin: 20,
        tmax: 21,
        origin: [12, 17, 18],
        direction: [14, 15, 16],
        scratch: 200,
        mask: Mask::Literal(0xA0),
        hand: Hand::Packet(Packet {
            lanes: 91,
            t: 44,
            leaf: 28,
            instance: 93,
            derive: &[0x1A24, 0x1A28, 0x1A30],
            any_hit: (0x23B0, 0x25DC),
            exec_saves: &[1],
            leaf_out: 25,
            instance_out: None,
            flags: 0x14,
            restore: &[21, 25],
            restore_s: &[24, 93],
            tlas_shifted: false,
            steps: 26,
        }),
    },
    // Walk C (0x2D18 .. 0x3B2C): entered by falling through `v_mov_b32 v25,
    // v30` (the stub runs it), lanes in s83, the instance in s87.
    Walk {
        enter_at: 0x2D14,
        walk: 0x2D18,
        exit: 0x3B30,
        tlas: (80, 81),
        tmin: 23,
        tmax: 28,
        origin: [17, 18, 19],
        direction: [14, 15, 16],
        scratch: 200,
        mask: Mask::Literal(0xA0),
        hand: Hand::Packet(Packet {
            lanes: 83,
            t: 46,
            leaf: 30,
            instance: 87,
            derive: &[0x2D9C, 0x2DA0, 0x2DA8],
            any_hit: (0x3728, 0x3960),
            exec_saves: &[1],
            leaf_out: 25,
            instance_out: Some(26),
            flags: 0x14,
            restore: &[25, 26, 28],
            restore_s: &[34, 87],
            tlas_shifted: false,
            steps: 27,
        }),
    },
    // Walk D (0x3DB0 .. 0x4BB4): lanes in s82, the instance in s86; only the
    // leaf read after it (v26).
    Walk {
        enter_at: 0x3DAC,
        walk: 0x3DB0,
        exit: 0x4BB8,
        tlas: (76, 77),
        tmin: 21,
        tmax: 22,
        origin: [17, 18, 19],
        direction: [14, 15, 16],
        scratch: 200,
        mask: Mask::Literal(0xA0),
        hand: Hand::Packet(Packet {
            lanes: 82,
            t: 45,
            leaf: 29,
            instance: 86,
            derive: &[0x3E34, 0x3E38, 0x3E40],
            any_hit: (0x47C0, 0x49EC),
            exec_saves: &[1],
            leaf_out: 26,
            instance_out: None,
            flags: 0x14,
            restore: &[22, 26],
            restore_s: &[35, 86],
            tlas_shifted: false,
            steps: 27,
        }),
    }],
};

/// CS_RTDistantShadowTraceTemporalUpsample4X32_Tiled (`17829ac71aab4e8d`,
/// wave32): the distant program's walks A and B for the upsampled tiles
/// (origin v19 v20 v21, direction v17 v18 v22, the top level in s56 s57);
/// walk 2 entered by falling through `v_mov_b32 v28, v32`. Specs from
/// rt-native/packetspec.py.
const DISTANT_UPSAMPLE: Known = Known {
    hash: "17829ac71aab4e8d",
    len: 19840,
    words: &[
        (0x96C, 0xBF80_0000),
        (0x9D4, 0xF198_9F07),
        (0x9F4, 0x9002_835E),
        (0x9F8, 0xBE83_0380),
        (0xA00, 0x8F8C_8602),
        (0x17D8, 0x7E36_0280),
        (0x1A94, 0x7E38_0320),
        (0x1AFC, 0xF198_9F07),
        (0x1B1C, 0x9002_8351),
        (0x1B20, 0xBE83_0380),
        (0x1B28, 0x8F8C_8602),
        (0x28F0, 0x3622_3884),
    ],
    walks: &[
        Walk {
            enter_at: 0x96C,
            walk: 0x970,
            exit: 0x17D8,
            tlas: (56, 57),
            tmin: 25,
            tmax: 30,
            origin: [19, 20, 21],
            direction: [17, 18, 22],
            scratch: 200,
            mask: Mask::Literal(0xA0),
            hand: Hand::Packet(Packet {
                lanes: 72,
                t: 48,
                leaf: 33,
                instance: 94,
                derive: &[0x9F4, 0x9F8, 0xA00],
                any_hit: (0x13D8, 0x1608),
                exec_saves: &[1],
                leaf_out: 28,
                instance_out: Some(29),
                flags: 0x14,
                restore: &[28, 29, 30],
                restore_s: &[29, 94],
                tlas_shifted: false,
                steps: 31,
            }),
        },
        Walk {
            enter_at: 0x1A94,
            walk: 0x1A98,
            exit: 0x28F0,
            tlas: (56, 57),
            tmin: 24,
            tmax: 26,
            origin: [19, 20, 21],
            direction: [17, 18, 22],
            scratch: 200,
            mask: Mask::Literal(0xA0),
            hand: Hand::Packet(Packet {
                lanes: 73,
                t: 47,
                leaf: 32,
                instance: 81,
                derive: &[0x1B1C, 0x1B20, 0x1B28],
                any_hit: (0x2500, 0x2724),
                exec_saves: &[1],
                leaf_out: 28,
                instance_out: None,
                flags: 0x14,
                restore: &[26, 28],
                restore_s: &[30, 81],
                tlas_shifted: false,
                steps: 30,
            }),
        },
    ],
};

/// CS_TraceShadowRays_Checkerboard (`559d9f0184e15fe3`, wave32): one packet
/// walk (0x14A8 .. 0x2050) of shadow rays, lanes in s38, the node in s40,
/// the top level as its address >> 8 in s8; no candidate code (every
/// triangle taken: FORCE_OPAQUE), back faces culled, a lane ends at its
/// first hit; tmin 0.0 (v27 holds it at the entry), the extent v15 (the
/// hit's distance after it), the hit's leaf pointer in v17 (0: none; bit 2
/// read as the kind), instance mask 0xC0 (the walk takes instances whose
/// word 12 is above 0x3FFFFFFF). rt-native/NOTES.md.
const CHECKER: Known = Known {
    hash: "559d9f0184e15fe3",
    len: 11648,
    words: &[
        (0x1470, 0x7E36_0280),
        (0x14A4, 0xBF80_0000),
        (0x1500, 0xF198_9F07),
        (0x1524, 0x9004_8328),
        (0x1C28, 0xF198_9F07),
        (0x204C, 0xBF84_FD16),
        (0x20B8, 0x3616_2284),
    ],
    walks: &[Walk {
        enter_at: 0x14A4,
        walk: 0x14A8,
        exit: 0x20B8,
        tlas: (8, 9),
        tmin: 27,
        tmax: 15,
        origin: [11, 14, 13],
        direction: [28, 20, 59],
        scratch: 200,
        mask: Mask::Literal(0xC0),
        hand: Hand::Packet(Packet {
            lanes: 38,
            t: 0,
            leaf: 0,
            instance: 40,
            derive: &[],
            any_hit: (0, 0),
            exec_saves: &[],
            leaf_out: 17,
            instance_out: None,
            flags: 0x15,
            restore: &[],
            restore_s: &[],
            tlas_shifted: true,
            steps: 24,
        }),
    }],
};

/// At most 16 (the check counts 128 walks, 8 a program).
const KNOWN: &[Known] = &[
    SHADOWS,
    VBUFFER,
    PROBES,
    GATHER_ALPHA,
    PRIMARY_GATHER,
    IRRADIANCE_GATHER,
    SHADOW_TRACE,
    DISTANT,
    DISTANT_UPSAMPLE,
    CHECKER,
];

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
const V_CMP_GT_U32: u32 = 0xC4;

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
/// The source operand that takes the next dword (the walk's id: past 64 no
/// inline constant holds it).
const LITERAL: u32 = 0xFF;
const SAVED: u8 = 210;
const KEEP: u8 = 240;
const CHECKED: u8 = 244;
/// The first-hit walks' check results: the check (`intersect.rs`) tells a
/// first-hit walk's check by this register.
pub(crate) const FIRST_CHECKED: u8 = 248;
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
/// Packet walks: the candidate lanes not run yet, those of the instance
/// being run, the walking lanes.
const WF_LEFT: u32 = 99;
const WF_GROUP: u32 = 104;
const WALKING: u32 = 105;

/// `s_and_b32 dst, src0, src1` and `s_andn2_b32` (SOP2; 0xFF: a literal
/// follows).
fn s_and(dst: u32, src0: u32, src1: u32) -> u32 {
    0x8700_0000 | dst << 16 | src1 << 8 | src0
}
/// `s_lshl_b32 dst, src0, src1` (SOP2 30).
fn s_lshl_b32(dst: u32, src0: u32, src1: u32) -> u32 {
    0x8F00_0000 | dst << 16 | src1 << 8 | src0
}

/// `s_lshr_b32 dst, src0, src1` (SOP2 32).
fn s_lshr_b32(dst: u32, src0: u32, src1: u32) -> u32 {
    0x9000_0000 | dst << 16 | src1 << 8 | src0
}

fn s_andn2(dst: u32, src0: u32, src1: u32) -> u32 {
    0x8A00_0000 | dst << 16 | src1 << 8 | src0
}
/// `v_readfirstlane_b32 s[dst], v[src]`.
fn v_readfirstlane(dst: u8, src: u8) -> u32 {
    0x7E00_0400 | u32::from(dst) << 17 | vgpr(src)
}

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

/// The walks patched (`VICTORY_RT_NATIVE_WALKS=<program>.<walk>,...`, by
/// the check's numbers, or `-<program>.<walk>,...` for every one but
/// those): every one unless said. In the shader cache's key
/// ([`walks_said`]).
pub fn walks_said() -> Option<String> {
    std::env::var("VICTORY_RT_NATIVE_WALKS").ok()
}

fn walks_only() -> [bool; 128] {
    static ONLY: std::sync::OnceLock<[bool; 128]> = std::sync::OnceLock::new();
    *ONLY.get_or_init(|| {
        let Some(list) = walks_said() else {
            return [true; 128];
        };
        let but = list.trim_start().starts_with('-');
        let mut only = [but; 128];
        for item in list.split(',') {
            if let Some((p, w)) = item.trim().trim_start_matches('-').split_once('.')
                && let (Ok(p), Ok(w)) = (p.parse::<usize>(), w.parse::<usize>())
                && p < 16
                && w < 8
            {
                only[8 * p + w] = !but;
            }
        }
        only
    })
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
    let only = walks_only();
    for (n, w) in known.walks.iter().enumerate() {
        if !only[8 * program + n] {
            continue;
        }
        let stub_at = words.len();
        let flags = match &w.hand {
            Hand::Closest(c) => c.flags,
            Hand::First { flags, .. } => *flags,
            Hand::Faces(_) => FORCE_NON_OPAQUE,
            Hand::Packet(p) => p.flags,
        };
        // A packet walk is entered by falling into it: the instruction
        // before it gives way to the branch, so it runs first in the stub
        // (one dword without a literal: an s_nop or a VOP1 move).
        let entered = words[w.enter_at / 4];
        let mut stub = match &w.hand {
            // Its address >> 8 (the low dword's low byte 0).
            Hand::Packet(p) if p.tlas_shifted => vec![
                s_lshl_b32(RSRC, u32::from(w.tlas.0), 0x88),
                s_lshr_b32(RSRC + 1, u32::from(w.tlas.0), 0x80 + 24),
            ],
            // The packet walks keep the top level's address unmasked.
            Hand::Packet(_) => vec![
                s_and(RSRC, u32::from(w.tlas.0), 0xFF),
                0xFFFF_FF00,
                s_and(RSRC + 1, u32::from(w.tlas.1), 0xFF),
                0xFF,
            ],
            _ => vec![s_mov(RSRC, u32::from(w.tlas.0)), s_mov(RSRC + 1, u32::from(w.tlas.1))],
        };
        if matches!(w.hand, Hand::Packet(_)) && entered != NOP {
            assert!(entered >> 25 == 0x3F && entered & 0x1FF != LITERAL, "{} {:#x}", known.hash, w.enter_at);
            stub.insert(0, entered);
        }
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
            Hand::First { result, .. } if verify => {
                // The host's answer kept; the program's walk; where its loop
                // ends (the loop's branch back, the last word before the
                // exit: other code may branch to the exit itself, skipping
                // the walk) the check on the lanes that entered (the exit's
                // EXEC may be wider: kept and put back).
                stub.push(s_mov(ENTRY_EXEC, EXEC_LO));
                stub.extend(marker(FIRST_HIT, w.scratch, ray));
                stub.push(v_mov(KEEP, vgpr(w.scratch)));
                stub.push(branch(S_BRANCH, at(&stub), w.walk / 4));
                let back = w.exit / 4 - 1;
                let back_word = words[back];
                if back_word >> 23 != 0x17F {
                    return None;
                }
                let back_to = (back as i64 + 1 + i64::from(back_word as u16 as i16)) as usize;
                let check_at = at(&stub);
                words[back] = branch(S_BRANCH, back, check_at);
                stub.push(branch(back_word >> 16 & 0x7F, at(&stub), back_to));
                stub.push(words[w.exit / 4]);
                stub.push(s_mov(LOOPING, EXEC_LO));
                stub.push(s_mov(EXEC_LO, ENTRY_EXEC));
                stub.extend([v_mov(WALK_ID, LITERAL), (8 * program + n) as u32]);
                stub.extend(marker(CHECK, FIRST_CHECKED, [*result, KEEP, WALK_ID, KEEP, KEEP, KEEP, KEEP, KEEP, KEEP, KEEP, KEEP, KEEP]));
                stub.push(s_mov(EXEC_LO, LOOPING));
                stub.push(branch(S_BRANCH, at(&stub), w.exit / 4 + 1));
            }
            Hand::First { result, .. } => {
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
                    stub.extend([v_mov(WALK_ID, LITERAL), (8 * program + n) as u32]);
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
                    stub.extend([v_mov(WALK_ID, LITERAL), (8 * program + n) as u32]);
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
            Hand::Packet(p) => {
                stub.push(s_mov(ENTRY_EXEC, EXEC_LO));
                stub.push(s_and(EXEC_LO, EXEC_LO, u32::from(p.lanes)));
                stub.push(s_mov(WALKING, EXEC_LO));
                stub.extend(marker(START, P, ray));
                if verify {
                    stub.push(v_mov(KEEP, vgpr(P)));
                }
                // No mirror of that top level: the program's own walk, from
                // EXEC as it was.
                stub.push(v_cmp(V_CMP_EQ_U32, MINUS_ONE, P));
                let to_query = stub.len();
                stub.push(NOP);
                stub.push(s_mov(EXEC_LO, ENTRY_EXEC));
                stub.push(branch(S_BRANCH, at(&stub), w.walk / 4));
                stub[to_query] = branch(S_CBRANCH_VCCZ, stub_at + to_query, at(&stub));
                if verify {
                    for (k, &r) in p.restore.iter().enumerate() {
                        stub.push(v_mov(SAVED + k as u8, vgpr(r)));
                    }
                    for (k, &r) in p.restore_s.iter().enumerate() {
                        stub.push(v_mov(SAVED + (p.restore.len() + k) as u8, u32::from(r)));
                    }
                }
                stub.push(s_mov(LOOPING, EXEC_LO));
                stub.push(s_mov(TURNS, ZERO));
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
                let candidates = p.any_hit.0 != p.any_hit.1;
                if candidates {
                    stub.push(v_mov(p.t, vgpr(P + 1)));
                    stub.push(v_mov(p.leaf, vgpr(K + 1)));
                    // The candidate code once per instance among the lanes.
                    stub.push(s_mov(WF_LEFT, EXEC_LO));
                    let each = at(&stub);
                    stub.push(v_readfirstlane(p.instance, K + 2));
                    stub.push(v_cmp(V_CMP_EQ_U32, u32::from(p.instance), K + 2));
                    stub.push(s_and(EXEC_LO, WF_LEFT, VCC_LO));
                    stub.push(s_mov(WF_GROUP, EXEC_LO));
                    for &d in p.derive {
                        stub.push(word(d)?);
                    }
                    for &e in p.exec_saves {
                        stub.push(s_mov(u32::from(e), EXEC_LO));
                    }
                    let copy = copy_code(code, p.any_hit.0, p.any_hit.1, at(&stub))?;
                    stub.extend(copy);
                    stub.push(s_andn2(WF_LEFT, WF_LEFT, WF_GROUP));
                    stub.push(s_mov(EXEC_LO, WF_LEFT));
                    stub.push(branch(S_CBRANCH_SCC1, at(&stub), each));
                }
                // Taken where the candidate code set the extent to the
                // candidate's distance (none without candidate code).
                stub.push(s_mov(EXEC_LO, LOOPING));
                stub.push(v_mov(X, ZERO));
                if candidates {
                    stub.push(v_cmp(V_CMP_EQ_F32, vgpr(w.tmax), P + 1));
                    stub.push(vop2(V_CNDMASK_B32, X, vgpr(X), P));
                }
                stub.extend(marker(TAKE, K, [X; 12]));
                stub.push(branch(S_BRANCH, at(&stub), looping));
                let done = at(&stub);
                stub[to_done] = branch(S_CBRANCH_VCCZ, stub_at + to_done, done);
                stub[to_capped] = branch(S_CBRANCH_SCC1, stub_at + to_capped, done);
                stub.push(s_mov(EXEC_LO, WALKING));
                if verify {
                    // The walk's start put back; the program's walk; at its
                    // exit the check, on the lanes that walked (WALKING: 0
                    // after each check, for arrivals that skipped the walk).
                    for (k, &r) in p.restore.iter().enumerate() {
                        stub.push(v_mov(r, vgpr(SAVED + k as u8)));
                    }
                    for (k, &r) in p.restore_s.iter().enumerate() {
                        stub.push(v_readfirstlane(r, SAVED + (p.restore.len() + k) as u8));
                    }
                    stub.push(s_mov(EXEC_LO, ENTRY_EXEC));
                    stub.push(branch(S_BRANCH, at(&stub), w.walk / 4));
                    let check_at = at(&stub);
                    let exit_word = words[w.exit / 4];
                    words[w.exit / 4] = branch(S_BRANCH, w.exit / 4, check_at);
                    stub.push(exit_word);
                    stub.push(s_mov(LOOPING, EXEC_LO));
                    stub.push(s_mov(EXEC_LO, WALKING));
                    stub.extend([v_mov(WALK_ID, LITERAL), (8 * program + n) as u32]);
                    // Aborted (-1) where the walk ran out of steps.
                    stub.push(v_mov(X, ZERO));
                    stub.extend([v_cmp(V_CMP_GT_U32, LITERAL, p.steps), 0xFFFF]);
                    stub.push(vop2(V_CNDMASK_B32, X, MINUS_ONE, X));
                    // No I, J or hit kind from the walk: the host's own
                    // there; without an instance its leaf where the check
                    // looks for a hit.
                    let hit = p.instance_out.unwrap_or(p.leaf_out);
                    let walk_results = [w.tmax, P + 2, P + 3, K, p.leaf_out, hit, X, KEEP, WALK_ID, KEEP, KEEP, KEEP];
                    stub.extend(marker(CHECK, CHECKED, walk_results));
                    stub.push(s_mov(WALKING, ZERO));
                    stub.push(s_mov(EXEC_LO, LOOPING));
                    stub.push(branch(S_BRANCH, at(&stub), w.exit / 4 + 1));
                } else {
                    stub.extend(marker(COMMITTED_HIT, P, ray));
                    stub.extend(marker(COMMITTED, K, ray));
                    stub.push(v_cmp(V_CMP_NE_U32, ZERO, P));
                    for (dst, src) in [(w.tmax, P + 1), (p.leaf_out, K + 1)] {
                        stub.push(vop2(V_CNDMASK_B32, dst, vgpr(dst), src));
                    }
                    if let Some(i) = p.instance_out {
                        stub.push(vop2(V_CNDMASK_B32, i, vgpr(i), K + 2));
                    }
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
            if let Hand::Packet(p) = &w.hand
                && p.any_hit.0 != p.any_hit.1
            {
                to.push(p.any_hit.0);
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
                (Hand::First { .. }, false) => vec![FIRST_HIT],
                (Hand::First { .. }, true) => vec![FIRST_HIT, CHECK],
                (Hand::Closest(_), false) | (Hand::Faces(_), false) => vec![START, PROCEED, CANDIDATE, TAKE, COMMITTED_HIT, COMMITTED],
                (Hand::Closest(_), true) => vec![START, PROCEED, CANDIDATE, TAKE, CHECK],
                (Hand::Faces(_), true) => vec![START, PROCEED, CANDIDATE, TAKE, COMMITTED_HIT, COMMITTED, CHECK],
                (Hand::Packet(_), false) => vec![START, PROCEED, CANDIDATE, TAKE, COMMITTED_HIT, COMMITTED],
                (Hand::Packet(_), true) => vec![START, PROCEED, CANDIDATE, TAKE, CHECK],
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
