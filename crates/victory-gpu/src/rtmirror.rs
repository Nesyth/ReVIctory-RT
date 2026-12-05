//! Host DXR copies of the title's ray-tracing structures
//! (`VICTORY_RT_MIRROR=1`), made from what the title's builder wrote; the
//! structures the host's ray queries trace (`victory-shader` `rtpatch.rs`,
//! `VICTORY_RT_NATIVE`). After Whiplash-AMD's `hwcopy.rs`.
//!
//! - **Bottom levels.** After each bottom-level build, rehydration, update
//!   or copy the title records, a pass of ours copies the structure's 64-byte
//!   header to memory the processor reads. Once it is back (a frame or two
//!   later) it says how many leaves the structure has and where they lie; the
//!   next list the title gives the builder runs a pass that reads every leaf
//!   through the directory of title memory by address (every copy, not only
//!   the arena pool) and writes its triangles out, and the host builder
//!   builds from those (a refit where the title updated and the leaves stayed).
//!   A leaf: 64 bytes, four corners (12 floats), flags in the low byte of
//!   dword 12 (0x80 two triangles, 0x01 opaque), the corners' order in dword
//!   15. Triangle `k` of leaf `i` is host primitive `2 i + k` of geometry 0
//!   (opaque) or 1 (not): a host hit names its leaf.
//! - **Top levels.** After each top-level build a pass turns the console's
//!   instance nodes (128 bytes) into host instance descriptions: the
//!   transform the inverse of the node's world-to-object one, the bottom
//!   level's host copy looked up by its console address in a table, instance
//!   `j` = node `j`. A host hit names the console's: `InstanceID` is where
//!   the bottom level's leaves start (in 8-byte units, so leaf `i` triangle
//!   `k` is pointer `InstanceID + 8 i | k`), `InstanceContributionToHitGroupIndex`
//!   the instance node's pointer (`(offsetToElements + 128 j) >> 3 | 6`).
//!
//! Fresh bottom levels are compacted: their compacted size is written where
//! the processor reads it, and a few frames later they are copied into a
//! buffer of that size (half or less of what a build asks for: two of a
//! leaf's four triangle slots are mostly empty).
//!
//! Bounded: host bottom levels at most [`BUDGET`] bytes, replaced ones let go
//! [`KEEP_FRAMES`] frames later, fixed rings for leaf triangles and scratch,
//! the leaf bytes of a frame at most a third of their ring. Off for the rest
//! of the run when the system's commit headroom falls under
//! [`COMMIT_FLOOR`] (the 12-03 crash: an unbounded first version).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

/// One geometry of a bottom level, as the title describes it (title addresses).
#[derive(Clone, Copy, Debug)]
pub struct RtGeometry {
    pub flags: u32,
    pub transform: u64,
    pub index_format: u32,
    pub vertex_format: u32,
    pub index_count: u32,
    pub vertex_count: u32,
    pub index_buffer: u64,
    pub vertex_start: u64,
    pub vertex_stride: u64,
}

/// One build the title asks for. For a top level, `instances` is the title
/// address of its instance descriptions and `count` their number.
#[derive(Clone, Debug)]
pub struct RtBuild {
    pub dest: u64,
    pub top: bool,
    pub flags: u32,
    pub source: u64,
    pub instances: u64,
    pub count: u32,
    pub layout: u32,
    pub geometries: Vec<RtGeometry>,
    /// A top level the console's builder was not given ([`top_live`]).
    pub live: bool,
}

/// Whether host copies are made (`VICTORY_RT_MIRROR=1`), and not turned off.
/// With the diagnostics build, `VICTORY_AB=<s>,VICTORY_RT_MIRROR_LIVE` turns
/// them off and on in phases (their cost in one run).
pub fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if crate::ab::pick("VICTORY_RT_MIRROR_LIVE") == Some(false) {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_MIRROR").is_some_and(|v| v == "1")) && !OFF.load(Relaxed)
}

/// Turned off for the rest of the run (the bail-out).
static OFF: AtomicBool = AtomicBool::new(false);

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=16, b0), SRV(t0), UAV(u0), UAV(u1), DescriptorTable(UAV(u0, space=1, numDescriptors=4096)), UAV(u2)"
cbuffer C : register(b0) { uint4 c0; uint4 c1; uint4 c2; uint4 c3; };
// The title-memory directory: per 64 KiB page, the copy holding it and the
// page's byte in that copy.
ByteAddressBuffer dir : register(t0);
RWByteAddressBuffer out0 : register(u0);
RWByteAddressBuffer out1 : register(u1);
// Bottom levels in use (12-05): the top level passes put the frame (c2.x; 0: not asked) in dword 6 of each row
// they instance, and the console address of each bottom level they instance without a host copy in a ring (out2:
// dword 0 counts, then c2.y slots of two dwords; c2.y 0: not asked), so that copies no top level names any more can
// go for room and the ones named again be made again (`evict`, `wanted` on the host). The twins passes use out2
// for their counts.
RWByteAddressBuffer out2 : register(u2);
void used(uint row) { if (c2.x != 0) out1.Store(row * 32 + 24, c2.x); }
void wanted(uint2 blas) {
    if (c2.y == 0) return;
    uint k;
    out2.InterlockedAdd(0, 1, k);
    out2.Store2(8 + (k % c2.y) * 8, blas);
}
// Stand-ins (`VICTORY_RT_KEEP`, c2.z frames; 0: off): an instance whose bottom level has no host copy yet (a new
// level of detail, a build not settled, one refused) gets the host bottom level, transform and ID the same
// instance (the same transform words and mask) had in the last c2.z frames, instead of nothing for those frames
// (12-05: shadows under the plane that blink while flying). out2 from c3.y: a count of stand-ins given, then c3.x
// slots of 80 bytes: key, frame, check, ID and mask, the bottom level's address, the three rows.
uint keep_key(uint w[12], uint salt) {
    uint h = 2166136261u ^ salt;
    [unroll] for (uint k = 0; k < 12; k++) h = (h ^ w[k]) * 16777619u;
    return h | 1u;
}
uint keep_check(uint key, uint frame, uint idMask, uint2 pc, float4 r0, float4 r1, float4 r2) {
    uint h = key * 0x9e3779b1u ^ frame * 0x85ebca6bu ^ idMask * 0xc2b2ae35u ^ pc.x ^ pc.y * 0x27d4eb2fu;
    uint4 a = asuint(r0) ^ asuint(r1) * 3u ^ asuint(r2) * 5u;
    return h ^ a.x ^ a.y * 7u ^ a.z * 11u ^ a.w * 13u;
}
void keep_put(uint key, uint idMask, uint2 pc, float4 r0, float4 r1, float4 r2) {
    if (key == 0 || c2.z == 0 || c2.x == 0) return;
    uint at = c3.y + 16 + (key % c3.x) * 80;
    out2.Store4(at + 16, uint4(pc, asuint(r0.xy)));
    out2.Store4(at + 32, uint4(asuint(r0.zw), asuint(r1.xy)));
    out2.Store4(at + 48, uint4(asuint(r1.zw), asuint(r2.xy)));
    out2.Store2(at + 64, asuint(r2.zw));
    out2.Store4(at, uint4(key, c2.x, keep_check(key, c2.x, idMask, pc, r0, r1, r2), idMask));
}
bool keep_get(uint key, out uint idMask, out uint2 pc, out float4 r0, out float4 r1, out float4 r2) {
    idMask = 0; pc = 0; r0 = 0; r1 = 0; r2 = 0;
    if (key == 0 || c2.z == 0 || c2.x == 0) return false;
    uint at = c3.y + 16 + (key % c3.x) * 80;
    uint4 h = out2.Load4(at);
    if (h.x != key || h.y == 0 || h.y > c2.x || c2.x - h.y > c2.z) return false;
    uint4 a = out2.Load4(at + 16), b = out2.Load4(at + 32), c = out2.Load4(at + 48);
    uint2 e = out2.Load2(at + 64);
    pc = a.xy;
    r0 = asfloat(uint4(a.zw, b.xy));
    r1 = asfloat(uint4(b.zw, c.xy));
    r2 = asfloat(uint4(c.zw, e));
    idMask = h.w;
    if ((pc.x | pc.y) == 0 || keep_check(key, h.y, idMask, pc, r0, r1, r2) != h.z) {
        idMask = 0; pc = 0; r0 = 0; r1 = 0; r2 = 0;
        return false;
    }
    out2.InterlockedAdd(c3.y, 1);
    return true;
}
// The copies' views, from the null view on.
RWByteAddressBuffer copies[4096] : register(u0, space1);

uint2 add(uint2 a, uint b) { uint lo = a.x + b; return uint2(lo, a.y + (lo < a.x ? 1u : 0u)); }

// Where title memory at `a` lies: the byte in its copy, the copy (0: none).
uint place(uint2 a, out uint n) {
    uint page = (a.y << 16) | (a.x >> 16);
    n = 0;
    if (page >= (1u << 21)) return 0;
    uint2 e = dir.Load2(page * 8);
    n = e.x & 0xfffu;
    return e.y + (a.x & 0xffffu);
}

// A dword of title memory; 0 where its page has no copy.
uint ld(uint2 a) {
    uint page = (a.y << 16) | (a.x >> 16);
    if (page >= (1u << 21)) return 0;
    uint2 e = dir.Load2(page * 8);
    uint n = e.x & 0xfffu;
    if (n == 0) return 0;
    return copies[NonUniformResourceIndex(n)].Load(e.y + (a.x & 0xfffcu));
}

// c0.xy: the structure's address; c0.z: the byte in out0; c0.w: a number
// that says the header got there.
[RootSignature(RS)]
[numthreads(16, 1, 1)]
void header(uint i : SV_GroupThreadID) {
    out0.Store(c0.z + i * 4, ld(add(c0.xy, i * 4)));
    if (i == 0) out0.Store(c0.z + 64, c0.w);
}

// Triangle k's corners among a node's, before its own order.
static const uint TRI[12] = { 0, 1, 2, 1, 3, 2, 2, 3, 4, 2, 4, 0 };

// c0.xy: the bottom level; c0.z: its leaves; c0.w: offsetToElements.
// c1.x: the bytes of one geometry. out0: two geometries of 2 triangles a
// leaf, 36 bytes a triangle; out1: counts (leaves without a copy, opaque,
// not opaque triangles).
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void leaves(uint i : SV_DispatchThreadID) {
    if (i >= c0.z) return;
    uint2 leaf = add(c0.xy, c0.w + i * 64);
    // A leaf lies in one 64 KiB page: one look in the directory.
    uint n, at = place(leaf, n);
    uint w[16];
    [unroll] for (uint j = 0; j < 4; j++) {
        uint4 q = n != 0 ? copies[NonUniformResourceIndex(n)].Load4(at + j * 16) : uint4(0, 0, 0, 0);
        w[j * 4] = q.x; w[j * 4 + 1] = q.y; w[j * 4 + 2] = q.z; w[j * 4 + 3] = q.w;
    }
    uint flags = w[12] & 0xffu;
    bool valid = w[13] != 0xffffffffu && (w[12] | w[13] | w[14] | w[15]) != 0;
    bool quad = (flags & 0x80u) != 0;
    bool opaque = (flags & 1u) != 0;
    if (!valid) out1.InterlockedAdd(0, 1);
    float nan = asfloat(0x7fc00000u);
    [unroll] for (uint k = 0; k < 2; k++) {
        uint remap = w[15] >> (8 * k);
        uint v1 = remap & 3u, v2 = (remap >> 2) & 3u;
        bool on = valid && (k == 0 || quad) && v1 < 3 && v2 < 3 && v1 != v2;
        uint v0 = on ? 3 - v1 - v2 : 0;
        uint i0 = TRI[k * 3 + v0], i1 = TRI[k * 3 + v1], i2 = TRI[k * 3 + v2];
        float3 p0 = asfloat(uint3(w[i0 * 3], w[i0 * 3 + 1], w[i0 * 3 + 2]));
        float3 p1 = asfloat(uint3(w[i1 * 3], w[i1 * 3 + 1], w[i1 * 3 + 2]));
        float3 p2 = asfloat(uint3(w[i2 * 3], w[i2 * 3 + 1], w[i2 * 3 + 2]));
        float3 off = float3(nan, nan, nan);
        // Corners that are not finite or far out (a leaf read while it was
        // rewritten): the triangle off; such input hangs AMD's builder.
        on = on && all(abs(p0) < 1e7) && all(abs(p1) < 1e7) && all(abs(p2) < 1e7);
        uint at = (2 * i + k) * 36;
        float3 a0 = on && opaque ? p0 : off, a1 = on && opaque ? p1 : off, a2 = on && opaque ? p2 : off;
        float3 b0 = on && !opaque ? p0 : off, b1 = on && !opaque ? p1 : off, b2 = on && !opaque ? p2 : off;
        out0.Store3(at, asuint(a0)); out0.Store3(at + 12, asuint(a1)); out0.Store3(at + 24, asuint(a2));
        uint bt = c1.x + at;
        out0.Store3(bt, asuint(b0)); out0.Store3(bt + 12, asuint(b1)); out0.Store3(bt + 24, asuint(b2));
        if (on) out1.InterlockedAdd(opaque ? 4 : 8, 1);
    }
}

// The check of console instance node `j` (`w`) against the node predicted
// from the title's instance description `j` (D3D12 layout, at c1.yz): the
// object-to-world rows, ID and mask, contribution and flags as given; the
// bottom level's root (its header's dword 12; bit 31 where the transform is
// a translation only) and address >> 8; the world-to-object translation
// (added after the 3x3) and 3x3 (the inverse); the description's index
// (the builder orders nodes its own way: node j is description w[28]),
// 0, the bottom level header's dword 15, 0. From
// byte `at` of out1: per dword nodes other than predicted (bits), the same
// beyond 1e-5 (floats); nodes checked; mismatching nodes; the first of
// those: j, the dwords other, the description, the node, the bottom level's
// header (`VICTORY_RT_TOP_COMPARE=1`, A3.1).
// Whether the object-to-world rows of a title description make an
// instance: finite, not far out, not singular (the title hides instances by
// scaling them to nothing; the console's builder stores the inverse, which is
// then not finite, and its walks never hit them; the host's walk of a
// singular instance is pathological: ab33, 90+ ms). `dropped`: the count
// to add to where it is not one for its determinant.
bool usable(float4 r0, float4 r1, float4 r2, uint dropped) {
    bool fine = all(abs(r0) < 1e7) && all(abs(r1) < 1e7) && all(abs(r2) < 1e7);
    float det = dot(r0.xyz, cross(r1.xyz, r2.xyz));
    bool regular = abs(det) > 1e-30;
    if (fine && !regular) out1.InterlockedAdd(dropped, 1);
    return fine && regular;
}

// A bottom level's scale: its header's dword 15, a biased exponent a byte
// per axis (x low). The console's builder stores the leaves' corners as the
// object's coordinates times 2^(byte - 127) (0x7F: 1), and an instance node's
// world-to-object rows carry the same factor (ab36: 0x808D8B8C, rows x 8192,
// 4096, 16384). Bytes 0 and 255: 1.
float3 scale_of(uint e) {
    uint3 b = uint3(e & 0xffu, (e >> 8) & 0xffu, (e >> 16) & 0xffu);
    return float3(b.x - 1u < 254u ? asfloat(b.x << 23) : 1.0,
                  b.y - 1u < 254u ? asfloat(b.y << 23) : 1.0,
                  b.z - 1u < 254u ? asfloat(b.z << 23) : 1.0);
}

// A bottom level's offset: with bit 30 of its scale dword, on each axis
// whose bounds (header dwords 4-9) leave out 0, the leaves' corners are the
// object's coordinates less the bounds' center (then scaled); 0 on the others
// (ab39: bounds x -8.497 to -0.0059, the node's offset x -4.251465, the
// center; ab38: y alone of three axes).
float3 offset_of(uint h[16]) {
    float3 o = 0;
    if ((h[15] & 0x40000000u) == 0) return o;
    [unroll] for (uint k = 0; k < 3; k++) {
        float lo = asfloat(h[4 + k]), hi = asfloat(h[7 + k]);
        if (lo > 0 || hi < 0) o[k] = (lo + hi) * 0.5;
    }
    return o;
}

// A bottom level's rotation: with header dword 15 bits 24-29 not 0, the
// console's builder turns the leaves by one of 64 rotations before the offset
// and the scale (triangle loader 5062bc7a48e842f8: corner' = A corner, A[i][j]
// = ROT[9 r + 3 j + i]), so the boxes fit geometry that lies at an angle.
// 12-05 15:41: a diagonal bridge deck, rotated, stood at an angle in the host's
// copy of the description path (no rotation there, only scale and offset): a
// pitch-black shade on the deck around the car (spots.txt bridge-black).
static const float ROT[576] = {
    1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,  // 0
    1.0, 0.0, 0.0, 0.0, 0.9238795, -0.38268343, 0.0, 0.38268343, 0.9238795,  // 1
    1.0, 0.0, 0.0, 0.0, 0.70710677, -0.70710677, 0.0, 0.70710677, 0.70710677,  // 2
    1.0, 0.0, 0.0, 0.0, 0.38268343, -0.9238795, 0.0, 0.9238795, 0.38268343,  // 3
    0.9238795, 0.0, 0.38268343, 0.0, 1.0, 0.0, -0.38268343, 0.0, 0.9238795,  // 4
    0.9238795, 0.0, 0.38268343, 0.1464466, 0.9238795, -0.35355338, -0.35355338, 0.38268343, 0.85355335,  // 5
    0.9238795, 0.0, 0.38268343, 0.27059805, 0.70710677, -0.65328145, -0.27059805, 0.70710677, 0.65328145,  // 6
    0.9238795, 0.0, 0.38268343, 0.35355338, 0.38268343, -0.85355335, -0.1464466, 0.9238795, 0.35355338,  // 7
    0.70710677, 0.0, 0.70710677, 0.0, 1.0, 0.0, -0.70710677, 0.0, 0.70710677,  // 8
    0.70710677, 0.0, 0.70710677, 0.27059805, 0.9238795, -0.27059805, -0.65328145, 0.38268343, 0.65328145,  // 9
    0.70710677, 0.0, 0.70710677, 0.49999997, 0.70710677, -0.49999997, -0.49999997, 0.70710677, 0.49999997,  // 10
    0.70710677, 0.0, 0.70710677, 0.65328145, 0.38268343, -0.65328145, -0.27059805, 0.9238795, 0.27059805,  // 11
    0.38268343, 0.0, 0.9238795, 0.0, 1.0, 0.0, -0.9238795, 0.0, 0.38268343,  // 12
    0.38268343, 0.0, 0.9238795, 0.35355338, 0.9238795, -0.1464466, -0.85355335, 0.38268343, 0.35355338,  // 13
    0.38268343, 0.0, 0.9238795, 0.65328145, 0.70710677, -0.27059805, -0.65328145, 0.70710677, 0.27059805,  // 14
    0.38268343, 0.0, 0.9238795, 0.85355335, 0.38268343, -0.35355338, -0.35355338, 0.9238795, 0.1464466,  // 15
    0.9238795, -0.38268343, 0.0, 0.38268343, 0.9238795, 0.0, 0.0, 0.0, 1.0,  // 16
    0.9238795, -0.38268343, 0.0, 0.35355338, 0.85355335, -0.38268343, 0.1464466, 0.35355338, 0.9238795,  // 17
    0.9238795, -0.38268343, 0.0, 0.27059805, 0.65328145, -0.70710677, 0.27059805, 0.65328145, 0.70710677,  // 18
    0.9238795, -0.38268343, 0.0, 0.1464466, 0.35355338, -0.9238795, 0.35355338, 0.85355335, 0.38268343,  // 19
    0.85355335, -0.35355338, 0.38268343, 0.38268343, 0.9238795, 0.0, -0.35355338, 0.1464466, 0.9238795,  // 20
    0.85355335, -0.35355338, 0.38268343, 0.48885238, 0.7975107, -0.35355338, -0.18019412, 0.4888524, 0.85355335,  // 21
    0.85355335, -0.35355338, 0.38268343, 0.52059805, 0.54972804, -0.65328145, 0.020598054, 0.75683486, 0.65328145,  // 22
    0.85355335, -0.35355338, 0.38268343, 0.4730873, 0.21825436, -0.85355335, 0.21825437, 0.909596, 0.35355338,  // 23
    0.65328145, -0.27059805, 0.70710677, 0.38268343, 0.9238795, 0.0, -0.65328145, 0.27059805, 0.70710677,  // 24
    0.65328145, -0.27059805, 0.70710677, 0.6035534, 0.74999994, -0.27059805, -0.45710677, 0.60355335, 0.65328145,  // 25
    0.65328145, -0.27059805, 0.70710677, 0.73253775, 0.46193975, -0.49999997, -0.19134167, 0.84462315, 0.49999997,  // 26
    0.65328145, -0.27059805, 0.70710677, 0.74999994, 0.1035534, -0.65328145, 0.103553385, 0.95710677, 0.27059805,  // 27
    0.35355338, -0.1464466, 0.9238795, 0.38268343, 0.9238795, 0.0, -0.85355335, 0.35355338, 0.38268343,  // 28
    0.35355338, -0.1464466, 0.9238795, 0.68019414, 0.7182543, -0.1464466, -0.6421339, 0.68019414, 0.35355338,  // 29
    0.35355338, -0.1464466, 0.9238795, 0.8741514, 0.40328145, -0.27059805, -0.3329553, 0.90328145, 0.27059805,  // 30
    0.35355338, -0.1464466, 0.9238795, 0.93502706, 0.02691266, -0.35355338, 0.02691266, 0.9888524, 0.1464466,  // 31
    0.70710677, -0.70710677, 0.0, 0.70710677, 0.70710677, 0.0, 0.0, 0.0, 1.0,  // 32
    0.70710677, -0.70710677, 0.0, 0.65328145, 0.65328145, -0.38268343, 0.27059805, 0.27059805, 0.9238795,  // 33
    0.70710677, -0.70710677, 0.0, 0.49999997, 0.49999997, -0.70710677, 0.49999997, 0.49999997, 0.70710677,  // 34
    0.70710677, -0.70710677, 0.0, 0.27059805, 0.27059805, -0.9238795, 0.65328145, 0.65328145, 0.38268343,  // 35
    0.65328145, -0.65328145, 0.38268343, 0.70710677, 0.70710677, 0.0, -0.27059805, 0.27059805, 0.9238795,  // 36
    0.65328145, -0.65328145, 0.38268343, 0.75683486, 0.54972804, -0.35355338, 0.020598069, 0.52059805, 0.85355335,  // 37
    0.65328145, -0.65328145, 0.38268343, 0.6913417, 0.30865824, -0.65328145, 0.30865824, 0.6913417, 0.65328145,  // 38
    0.65328145, -0.65328145, 0.38268343, 0.52059805, 0.020598069, -0.85355335, 0.54972804, 0.75683486, 0.35355338,  // 39
    0.49999997, -0.49999997, 0.70710677, 0.70710677, 0.70710677, 0.0, -0.49999997, 0.49999997, 0.70710677,  // 40
    0.49999997, -0.49999997, 0.70710677, 0.84462315, 0.46193975, -0.27059805, -0.19134167, 0.73253775, 0.65328145,  // 41
    0.49999997, -0.49999997, 0.70710677, 0.8535533, 0.14644662, -0.49999997, 0.14644662, 0.8535533, 0.49999997,  // 42
    0.49999997, -0.49999997, 0.70710677, 0.73253775, -0.19134167, -0.65328145, 0.46193975, 0.84462315, 0.27059805,  // 43
    0.27059805, -0.27059805, 0.9238795, 0.70710677, 0.70710677, 0.0, -0.65328145, 0.65328145, 0.38268343,  // 44
    0.27059805, -0.27059805, 0.9238795, 0.90328145, 0.40328145, -0.1464466, -0.3329553, 0.8741514, 0.35355338,  // 45
    0.27059805, -0.27059805, 0.9238795, 0.9619397, 0.038060248, -0.27059805, 0.038060248, 0.9619397, 0.27059805,  // 46
    0.27059805, -0.27059805, 0.9238795, 0.8741514, -0.3329553, -0.35355338, 0.40328145, 0.90328145, 0.1464466,  // 47
    0.38268343, -0.9238795, 0.0, 0.9238795, 0.38268343, 0.0, 0.0, 0.0, 1.0,  // 48
    0.38268343, -0.9238795, 0.0, 0.85355335, 0.35355338, -0.38268343, 0.35355338, 0.1464466, 0.9238795,  // 49
    0.38268343, -0.9238795, 0.0, 0.65328145, 0.27059805, -0.70710677, 0.65328145, 0.27059805, 0.70710677,  // 50
    0.38268343, -0.9238795, 0.0, 0.35355338, 0.1464466, -0.9238795, 0.85355335, 0.35355338, 0.38268343,  // 51
    0.35355338, -0.85355335, 0.38268343, 0.9238795, 0.38268343, 0.0, -0.1464466, 0.35355338, 0.9238795,  // 52
    0.35355338, -0.85355335, 0.38268343, 0.909596, 0.21825437, -0.35355338, 0.21825436, 0.4730873, 0.85355335,  // 53
    0.35355338, -0.85355335, 0.38268343, 0.75683486, 0.020598054, -0.65328145, 0.54972804, 0.52059805, 0.65328145,  // 54
    0.35355338, -0.85355335, 0.38268343, 0.4888524, -0.18019412, -0.85355335, 0.7975107, 0.48885238, 0.35355338,  // 55
    0.27059805, -0.65328145, 0.70710677, 0.9238795, 0.38268343, 0.0, -0.27059805, 0.65328145, 0.70710677,  // 56
    0.27059805, -0.65328145, 0.70710677, 0.95710677, 0.103553385, -0.27059805, 0.1035534, 0.74999994, 0.65328145,  // 57
    0.27059805, -0.65328145, 0.70710677, 0.84462315, -0.19134167, -0.49999997, 0.46193975, 0.73253775, 0.49999997,  // 58
    0.27059805, -0.65328145, 0.70710677, 0.60355335, -0.45710677, -0.65328145, 0.74999994, 0.6035534, 0.27059805,  // 59
    0.1464466, -0.35355338, 0.9238795, 0.9238795, 0.38268343, 0.0, -0.35355338, 0.85355335, 0.38268343,  // 60
    0.1464466, -0.35355338, 0.9238795, 0.9888524, 0.02691266, -0.1464466, 0.02691266, 0.93502706, 0.35355338,  // 61
    0.1464466, -0.35355338, 0.9238795, 0.90328145, -0.3329553, -0.27059805, 0.40328145, 0.8741514, 0.27059805,  // 62
    0.1464466, -0.35355338, 0.9238795, 0.68019414, -0.6421339, -0.35355338, 0.7182543, 0.68019414, 0.1464466,  // 63
};

uint rot_index(uint e) { return (e >> 24) & 63u; }

float3x3 rot_of(uint e) {
    uint b = rot_index(e) * 9u;
    return float3x3(ROT[b + 0], ROT[b + 3], ROT[b + 6],
                    ROT[b + 1], ROT[b + 4], ROT[b + 7],
                    ROT[b + 2], ROT[b + 5], ROT[b + 8]);
}

// The host's rows of an instance of a bottom level from the title's
// object-to-world rows: the host's bottom level is made from the leaves, so
// leaf corner c maps to the world as the object point A^T (c / scale +
// offset) (A the rotation, the identity for most).
void to_leaves(inout float4 r0, inout float4 r1, inout float4 r2, uint h[16]) {
    float3 sc = scale_of(h[15]), o = offset_of(h);
    if (rot_index(h[15]) != 0) {
        float3x3 a = rot_of(h[15]);
        r0.xyz = mul(a, r0.xyz); r1.xyz = mul(a, r1.xyz); r2.xyz = mul(a, r2.xyz);
    }
    r0.w += dot(r0.xyz, o); r1.w += dot(r1.xyz, o); r2.w += dot(r2.xyz, o);
    r0.xyz /= sc; r1.xyz /= sc; r2.xyz /= sc;
}

void predict(uint di, out uint d[16], out uint h[16], out uint p[32]) {
    uint2 ia = add(c1.yz, di * 64);
    [unroll] for (uint k = 0; k < 16; k++) d[k] = ld(add(ia, k * 4));
    uint2 blas = uint2(d[14], d[15]);
    [unroll] for (uint k = 0; k < 16; k++) h[k] = ld(add(blas, k * 4));
    float3 r0 = asfloat(uint3(d[0], d[1], d[2]));
    float3 r1 = asfloat(uint3(d[4], d[5], d[6]));
    float3 r2 = asfloat(uint3(d[8], d[9], d[10]));
    bool plain = all(r0 == float3(1, 0, 0)) && all(r1 == float3(0, 1, 0)) && all(r2 == float3(0, 0, 1));
    float3 c0r = cross(r1, r2), c1r = cross(r2, r0), c2r = cross(r0, r1);
    float det = dot(r0, c0r);
    float3 i0 = float3(c0r.x, c1r.x, c2r.x) / det;
    float3 i1 = float3(c0r.y, c1r.y, c2r.y) / det;
    float3 i2 = float3(c0r.z, c1r.z, c2r.z) / det;
    // World to object into the leaves' turned and scaled space: the rows
    // turned by the bottom level's rotation (A times them), then row k times
    // scale k (a turned or scaled one is no translation only: that walk skips
    // the rows).
    bool turned = rot_index(h[15]) != 0;
    if (turned) {
        float3x3 a = rot_of(h[15]);
        float3 j0 = a[0].x * i0 + a[0].y * i1 + a[0].z * i2;
        float3 j1 = a[1].x * i0 + a[1].y * i1 + a[1].z * i2;
        float3 j2 = a[2].x * i0 + a[2].y * i1 + a[2].z * i2;
        i0 = j0; i1 = j1; i2 = j2;
    }
    float3 sc = scale_of(h[15]);
    i0 *= sc.x; i1 *= sc.y; i2 *= sc.z;
    [unroll] for (uint k = 0; k < 14; k++) p[k] = d[k];
    p[14] = h[12] | (plain && !turned && all(sc == 1.0) ? 0x80000000u : 0u);
    p[15] = (blas.x >> 8) | (blas.y << 24);
    float3 tw = asfloat(uint3(d[3], d[7], d[11]));
    float3 o = offset_of(h);
    p[16] = asuint(-(dot(i0, tw) + sc.x * o.x));
    p[17] = asuint(-(dot(i1, tw) + sc.y * o.y));
    p[18] = asuint(-(dot(i2, tw) + sc.z * o.z));
    p[19] = asuint(i0.x); p[20] = asuint(i0.y); p[21] = asuint(i0.z);
    p[22] = asuint(i1.x); p[23] = asuint(i1.y); p[24] = asuint(i1.z);
    p[25] = asuint(i2.x); p[26] = asuint(i2.y); p[27] = asuint(i2.z);
    p[28] = di; p[29] = 0; p[30] = h[15]; p[31] = 0;
    if ((blas.x | blas.y) == 0) { p[14] = 0x3fffffffu; p[15] = 0; }
}

void compare(uint j, uint w[32], uint at) {
    uint di = w[28] < c0.z ? w[28] : j;
    uint d[16], h[16], p[32];
    predict(di, d, h, p);
    uint other = 0;
    p[29] = w[29];
    [unroll] for (uint k = 0; k < 32; k++) {
        bool fl = k < 12 || (k >= 16 && k < 28);
        float a = asfloat(p[k]), b = asfloat(w[k]);
        bool exact = p[k] != w[k];
        bool far = fl ? !(abs(a - b) <= 1e-5 * max(abs(a), abs(b)) + 1e-6) : exact;
        if (exact) out1.InterlockedAdd(at + k * 4, 1);
        if (far) { out1.InterlockedAdd(at + 128 + k * 4, 1); other |= 1u << k; }
    }
    out1.InterlockedAdd(at + 256, 1);
    [unroll] for (uint m = 0; m < 2; m++) {
        uint bit = m == 0 ? 14u : 31u;
        uint seen_at = m == 0 ? at + 260 : at + 856;
        uint to = m == 0 ? at + 264 : at + 592;
        if ((other >> bit) & 1u) {
            uint seen;
            out1.InterlockedAdd(seen_at, 1, seen);
            if (seen == 0) {
                out1.Store(to, di);
                out1.Store(to + 4, other);
                [unroll] for (uint k = 0; k < 16; k++) out1.Store(to + 8 + k * 4, d[k]);
                [unroll] for (uint k = 0; k < 32; k++) out1.Store(to + 72 + k * 4, w[k]);
                [unroll] for (uint k = 0; k < 16; k++) out1.Store(to + 200 + k * 4, h[k]);
            }
        }
    }
}

// The table's row of bottom level `blas` (console address), or ~0.
uint row_of(uint2 blas) {
    uint lo = 0, hi = c0.w;
    [loop] while (lo < hi) {
        uint mid = (lo + hi) / 2;
        uint2 a = out1.Load2(mid * 32);
        if (a.y == blas.y && a.x == blas.x) return mid;
        if (a.y < blas.y || (a.y == blas.y && a.x < blas.x)) lo = mid + 1; else hi = mid;
    }
    return 0xffffffffu;
}

// Live top levels ([`top_live`] on the host, A3.1): the console's builder
// does not build them; this writes what the title's programs read of one into
// title memory, from the title's instance descriptions (c1.yz), and the host
// instance descriptions (out0) with the title's transforms as given. The
// header as the console's builder writes one (12-03 dump: 6, 4, 0, the
// instance count, the bounds, 0x100, 0, the root, the nodes' offset, 0x40,
// 0x7F7F7F) with unbounded bounds, the root an empty box node at byte 128
// (a walk that is not a host query finds nothing) and the nodes from 256:
// node j at 256 + 128 j as [`predict`] makes it from description j (the
// host's contribution names it), its parent the empty box. The parent table
// offset (dword 14) is 248, not the console's 0x40: the programs' own walks
// find a node's parent at offset + 4 ((pointer >> 3) - (nodes' offset >> 6)),
// so the root's is the dword at byte 240, -1 (a walk ends there; with 0x40
// it read the header's dword 14 as a parent and wandered). c0, c1.x as for
// [`instances`].
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void top_live(uint j : SV_DispatchThreadID) {
    uint2 tlas = c0.xy;
    if (j == 0) {
        uint n, at = place(tlas, n);
        if (n == 0) out1.InterlockedAdd(c1.x + 8, 1);
        if (n != 0) {
            copies[NonUniformResourceIndex(n)].Store4(at, uint4(6, 4, 0, c0.z));
            copies[NonUniformResourceIndex(n)].Store4(at + 16, uint4(0xff7fffffu, 0xff7fffffu, 0xff7fffffu, 0x7f7fffffu));
            copies[NonUniformResourceIndex(n)].Store4(at + 32, uint4(0x7f7fffffu, 0x7f7fffffu, 0x100, 0));
            copies[NonUniformResourceIndex(n)].Store4(at + 48, uint4((128u >> 3) | 5u, 256u, 248u, 0x7f7f7fu));
            copies[NonUniformResourceIndex(n)].Store4(at + 128, uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu));
            copies[NonUniformResourceIndex(n)].Store4(at + 240, uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu));
            [unroll] for (uint k = 0; k < 4; k++) {
                copies[NonUniformResourceIndex(n)].Store3(at + 144 + k * 24, uint3(0x7f800000u, 0x7f800000u, 0x7f800000u));
                copies[NonUniformResourceIndex(n)].Store3(at + 156 + k * 24, uint3(0xff800000u, 0xff800000u, 0xff800000u));
            }
        }
    }
    if (j >= c0.z) return;
    uint d[16], h[16], p[32];
    predict(j, d, h, p);
    p[29] = (128u >> 3) | 5u;
    uint n, at = place(add(tlas, 256 + j * 128), n);
    if (n == 0) out1.InterlockedAdd(c1.x + 12, 1);
    if (n != 0) {
        [unroll] for (uint k = 0; k < 8; k++)
            copies[NonUniformResourceIndex(n)].Store4(at + k * 16, uint4(p[k * 4], p[k * 4 + 1], p[k * 4 + 2], p[k * 4 + 3]));
    }
    float4 r0 = asfloat(uint4(d[0], d[1], d[2], d[3]));
    float4 r1 = asfloat(uint4(d[4], d[5], d[6], d[7]));
    float4 r2 = asfloat(uint4(d[8], d[9], d[10], d[11]));
    uint row = (d[14] | d[15]) != 0 ? row_of(uint2(d[14], d[15])) : 0xffffffffu;
    if (row != 0xffffffffu) used(row); else if ((d[14] | d[15]) != 0) wanted(uint2(d[14], d[15]));
    uint key = 0;
    if ((d[14] | d[15]) != 0 && c2.z != 0) {
        uint kw[12];
        [unroll] for (uint k = 0; k < 12; k++) kw[k] = d[k];
        key = keep_key(kw, (d[12] & 0xff000000u) | 1u);
    }
    bool fine = usable(r0, r1, r2, c1.x + 24);
    to_leaves(r0, r1, r2, h);
    uint idMask = 0, contribFlags = j;
    uint2 pc = 0;
    if (row != 0xffffffffu && fine) {
        idMask = ((out1.Load(row * 32 + 16) >> 3) & 0xffffffu) | (d[12] & 0xff000000u);
        contribFlags = ((((256 + j * 128) >> 3) | 6u) & 0xffffffu) | (((d[13] >> 24) & 0xfu) << 24);
        pc = out1.Load2(row * 32 + 8);
        out1.InterlockedAdd(c1.x, 1);
        keep_put(key, idMask, pc, r0, r1, r2);
    } else {
        r0 = 0; r1 = 0; r2 = 0;
        if ((d[14] | d[15]) != 0) out1.InterlockedAdd(c1.x + 4, 1);
        if (row == 0xffffffffu && keep_get(key, idMask, pc, r0, r1, r2))
            contribFlags = ((((256 + j * 128) >> 3) | 6u) & 0xffffffu) | (((d[13] >> 24) & 0xfu) << 24);
    }
    // c1.w bit 2 (`VICTORY_RT_TWINS_LATE`): the descriptions in reverse order.
    uint o = ((c1.w & 4u) != 0 ? c0.z - 1 - j : j) * 64;
    out0.Store4(o, asuint(r0));
    out0.Store4(o + 16, asuint(r1));
    out0.Store4(o + 32, asuint(r2));
    out0.Store4(o + 48, uint4(idMask, contribFlags, pc.x, pc.y));
}

// c0.xy: the top level; c0.z: its instances as the title gave them; c0.w:
// rows of the table (out1: 32 bytes a row, console address, host address,
// sorted). out0: host instance descriptions, 64 bytes each. c1.x: the byte
// of the counts in out1 (instances with a host copy, without); c1.yz: the
// title's instance descriptions; c1.w: bit 0 to check the nodes
// ([`compare`]); bit 1 the description check (`VICTORY_RT_TOP_DESCS=1`,
// A3.1): each host description made as [`top_live`] makes it, from the
// title's description the node names, counted where it differs from the
// node's (from c1.x: 16 another bottom level, 20 left out, 24 left out for a
// singular transform, 28 a node with no bottom level whose description names
// one the host has, 32 rows apart beyond 1e-3 (the first: description, node,
// bottom level header from 1160), 36 kept by the description alone, 40 by
// the node alone).
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void instances(uint j : SV_DispatchThreadID) {
    if (j >= c0.z) return;
    uint2 tlas = c0.xy;
    uint elements = ld(add(tlas, 12));
    uint toElements = ld(add(tlas, 52));
    float4 r0 = 0, r1 = 0, r2 = 0;
    uint idMask = 0, contribFlags = j;
    uint2 pc = 0;
    if (j < elements) {
        uint2 node = add(tlas, toElements + j * 128);
        // A node lies in one 64 KiB page (128 bytes on 128): one look.
        uint n, at = place(node, n);
        uint w[32];
        [unroll] for (uint k = 0; k < 8; k++) {
            uint4 q = n != 0 ? copies[NonUniformResourceIndex(n)].Load4(at + k * 16) : uint4(0, 0, 0, 0);
            w[k * 4] = q.x; w[k * 4 + 1] = q.y; w[k * 4 + 2] = q.z; w[k * 4 + 3] = q.w;
        }
        if ((c1.w & 1u) != 0 && n != 0) compare(j, w, c1.x + 64);
        if ((c1.w & 1u) != 0 && j == 0) {
            [unroll] for (uint k = 0; k < 16; k++) out1.Store(c1.x + 64 + 528 + k * 4, ld(add(tlas, k * 4)));
        }
        bool live = (w[14] & 0x3fffffffu) != 0x3fffffffu && w[15] != 0;
        uint2 blas = uint2(w[15] << 8, w[15] >> 24);
        uint lo = 0, hi = c0.w, row = 0xffffffffu;
        [loop] while (live && lo < hi) {
            uint mid = (lo + hi) / 2;
            uint2 a = out1.Load2(mid * 32);
            if (a.y == blas.y && a.x == blas.x) { row = mid; break; }
            if (a.y < blas.y || (a.y == blas.y && a.x < blas.x)) lo = mid + 1; else hi = mid;
        }
        if (row != 0xffffffffu) used(row); else if (live) wanted(blas);
        uint key = 0;
        if (live && c2.z != 0) {
            uint kw[12];
            [unroll] for (uint k = 0; k < 12; k++) kw[k] = w[16 + k];
            key = keep_key(kw, (w[12] & 0xff000000u) | (w[14] & 0x80000000u) | 2u);
        }
        // World to object, as the node stores it (translation first); bit 31
        // of dword 14: translation only (the console's walk skips the matrix).
        bool moved = (w[14] & 0x80000000u) != 0;
        float3 m0 = moved ? float3(1, 0, 0) : asfloat(uint3(w[19], w[20], w[21]));
        float3 m1 = moved ? float3(0, 1, 0) : asfloat(uint3(w[22], w[23], w[24]));
        float3 m2 = moved ? float3(0, 0, 1) : asfloat(uint3(w[25], w[26], w[27]));
        float3 t = asfloat(uint3(w[16], w[17], w[18]));
        float3 c0r = cross(m1, m2), c1r = cross(m2, m0), c2r = cross(m0, m1);
        float det = dot(m0, c0r);
        if (!(abs(det) > 1e-30)) row = 0xffffffffu;
        if (row != 0xffffffffu) {
            float3 i0 = float3(c0r.x, c1r.x, c2r.x) / det;
            float3 i1 = float3(c0r.y, c1r.y, c2r.y) / det;
            float3 i2 = float3(c0r.z, c1r.z, c2r.z) / det;
            r0 = float4(i0, -dot(i0, t));
            r1 = float4(i1, -dot(i1, t));
            r2 = float4(i2, -dot(i2, t));
            // A transform not finite or far out: no instance (it would give
            // the top level's build unbounded boxes).
            if (!(all(abs(r0) < 1e7) && all(abs(r1) < 1e7) && all(abs(r2) < 1e7))) {
                r0 = 0; r1 = 0; r2 = 0;
                row = 0xffffffffu;
            }
        }
        if (row != 0xffffffffu) {
            // InstanceID: the bottom level's leaves in 8-byte units (a hit's
            // leaf pointer from it); the contribution: this node's pointer as
            // the console's walk commits it (8-byte units, kind 6).
            idMask = ((out1.Load(row * 32 + 16) >> 3) & 0xffffffu) | (w[12] & 0xff000000u);
            contribFlags = ((((toElements + j * 128) >> 3) | 6u) & 0xffffffu) | (((w[13] >> 24) & 0xfu) << 24);
            pc = out1.Load2(row * 32 + 8);
            out1.InterlockedAdd(c1.x, 1);
            keep_put(key, idMask, pc, r0, r1, r2);
        } else if (live) {
            out1.InterlockedAdd(c1.x + 4, 1);
            if (keep_get(key, idMask, pc, r0, r1, r2))
                contribFlags = ((((toElements + j * 128) >> 3) | 6u) & 0xffffffu) | (((w[13] >> 24) & 0xfu) << 24);
        }
        if ((c1.w & 2u) != 0 && w[28] < c0.z) {
            float4 n0 = r0, n1 = r1, n2 = r2;
            bool nodeKept = row != 0xffffffffu;
            uint d[16], h[16], p[32];
            predict(w[28], d, h, p);
            r0 = asfloat(uint4(d[0], d[1], d[2], d[3]));
            r1 = asfloat(uint4(d[4], d[5], d[6], d[7]));
            r2 = asfloat(uint4(d[8], d[9], d[10], d[11]));
            uint drow = (d[14] | d[15]) != 0 ? row_of(uint2(d[14], d[15])) : 0xffffffffu;
            bool fine = usable(r0, r1, r2, c1.x + 24);
            to_leaves(r0, r1, r2, h);
            bool descKept = drow != 0xffffffffu && fine;
            if (!live && drow != 0xffffffffu) out1.InterlockedAdd(c1.x + 28, 1);
            if (descKept && nodeKept) {
                bool far = false;
                [unroll] for (uint k = 0; k < 4; k++) {
                    far = far || abs(r0[k] - n0[k]) > 1e-3 * max(abs(r0[k]), abs(n0[k])) + 1e-4;
                    far = far || abs(r1[k] - n1[k]) > 1e-3 * max(abs(r1[k]), abs(n1[k])) + 1e-4;
                    far = far || abs(r2[k] - n2[k]) > 1e-3 * max(abs(r2[k]), abs(n2[k])) + 1e-4;
                }
                if (far) {
                    out1.InterlockedAdd(c1.x + 32, 1);
                    uint seen;
                    out1.InterlockedAdd(c1.x + 1160, 1, seen);
                    if (seen == 0) {
                        uint at = c1.x + 1164;
                        out1.Store(at, w[28]);
                        [unroll] for (uint k = 0; k < 16; k++) out1.Store(at + 4 + k * 4, d[k]);
                        [unroll] for (uint k = 0; k < 32; k++) out1.Store(at + 68 + k * 4, w[k]);
                        [unroll] for (uint k = 0; k < 16; k++) out1.Store(at + 196 + k * 4, h[k]);
                    }
                }
            }
            if (descKept && !nodeKept) out1.InterlockedAdd(c1.x + 36, 1);
            if (!descKept && nodeKept) out1.InterlockedAdd(c1.x + 40, 1);
            if (descKept) {
                idMask = ((out1.Load(drow * 32 + 16) >> 3) & 0xffffffu) | (d[12] & 0xff000000u);
                contribFlags = ((((toElements + j * 128) >> 3) | 6u) & 0xffffffu) | (((d[13] >> 24) & 0xfu) << 24);
                pc = out1.Load2(drow * 32 + 8);
                if (drow != row) out1.InterlockedAdd(c1.x + 16, 1);
            } else {
                r0 = 0; r1 = 0; r2 = 0;
                idMask = 0;
                pc = 0;
                out1.InterlockedAdd(c1.x + 20, 1);
            }
        }
    }
    // c1.w bit 2 (`VICTORY_RT_TWINS_LATE`): the descriptions in reverse
    // order. Of two instances at one place with one geometry (twins: the
    // same leaf at the same distance, often two copies of one bottom level)
    // the console's walk keeps the later node (12-05 verify, 6 of 6), DXR on
    // this card the earlier description; reversed, DXR keeps the later too.
    // Hits name the console's node by the contribution, not by the index.
    uint at = ((c1.w & 4u) != 0 ? c0.z - 1 - j : j) * 64;
    out0.Store4(at, asuint(r0));
    out0.Store4(at + 16, asuint(r1));
    out0.Store4(at + 32, asuint(r2));
    out0.Store4(at + 48, uint4(idMask, contribFlags, pc.x, pc.y));
}
uint2 sub(uint2 a, uint b) { return uint2(a.x - b, a.y - (a.x < b ? 1u : 0u)); }

// A 16-bit value of title memory at a 2-byte aligned address.
uint ld16(uint2 a) {
    uint w = ld(a);
    return (a.x & 2u) != 0 ? w >> 16 : w & 0xffffu;
}

// The leaf check (`VICTORY_RT_LEAF_CHECK=1`, A3.2): the title's geometry
// decoded as the console's builder decodes it (its geometry loader's DXIL,
// `measure/builder1205/5062bc7a48e842f8.ll`), against the leaves it built.
// c2.xy: the index buffer; c2.zw: the vertices; c1.y: the index format;
// c1.z: the vertex format; c1.w: the stride; c3.xy: the transform (3x4) or
// 0; c3.z: the geometry's index; c3.w: its flags.

// The vertex numbers of triangle `p`. Index format 0x35 (R16_TYPELESS) is
// packed: a 12-byte header (dword 0: blocks in its low 17 bits; dword 1:
// triangles), 16 bytes a block (its first vertex's slot in the pool: dword
// 1's low 16 bits and dword 0's bit 14 as bit 16), a dword a triangle (its
// block in bits 21-31, its three corners' slots in the block 7 bits each),
// then the pool of 16-bit vertex numbers.
uint3 tri_of(uint p) {
    uint2 ib = c2.xy;
    if (c1.y == 42) return uint3(ld(add(ib, p * 12)), ld(add(ib, p * 12 + 4)), ld(add(ib, p * 12 + 8)));
    if (c1.y == 57) return uint3(ld16(add(ib, p * 6)), ld16(add(ib, p * 6 + 2)), ld16(add(ib, p * 6 + 4)));
    if (c1.y == 53) {
        uint h0 = ld(ib), h1 = ld(add(ib, 4));
        uint tbl = ((h0 & 0x1ffffu) << 4) | 12u;
        uint t = ld(add(ib, tbl + p * 4));
        uint block = ((t >> 21) << 4) | 12u;
        uint b0 = ld(add(ib, block)), b1 = ld(add(ib, block + 4));
        uint first = (b1 & 0xffffu) | ((b0 << 2) & 0x10000u);
        uint pool = tbl + h1 * 4 + first * 2;
        return uint3(ld16(add(ib, pool + (t & 127u) * 2)),
                     ld16(add(ib, pool + ((t >> 7) & 127u) * 2)),
                     ld16(add(ib, pool + ((t >> 14) & 127u) * 2)));
    }
    return uint3(p * 3, p * 3 + 1, p * 3 + 2);
}

// Vertex `v`. Format 16 with stride 8 is packed: x in bits 8-31 of dword 0,
// y in bits 0-7 of dword 0 and 0-15 of dword 1 (high), z in bits 16-31 of
// dword 1; scaled and biased by the 32 bytes before the vertices (bias xyz,
// the axes' order, scale xyz); order 0: (z, y, x), 1: (y, z, x), else as is.
float3 vertex_of(uint v) {
    uint2 va = add(c2.zw, v * c1.w);
    if (c1.z == 16) {
        uint2 h = sub(c2.zw, 32);
        float3 bias = asfloat(uint3(ld(h), ld(add(h, 4)), ld(add(h, 8))));
        uint order = ld(add(h, 12));
        float3 scale = asfloat(uint3(ld(add(h, 16)), ld(add(h, 20)), ld(add(h, 24))));
        uint d0 = ld(va), d1 = ld(add(va, 4));
        float3 q = float3(d0 >> 8, ((d1 & 0xffffu) << 8) | (d0 & 0xffu), d1 >> 16);
        float3 p = q * scale + bias;
        return order == 0 ? p.zyx : (order == 1 ? float3(p.y, p.z, p.x) : p);
    }
    return asfloat(uint3(ld(va), ld(add(va, 4)), ld(add(va, 8))));
}

float3 transformed(float3 p) {
    if ((c3.x | c3.y) == 0) return p;
    uint2 m = c3.xy;
    float4 r0 = asfloat(uint4(ld(m), ld(add(m, 4)), ld(add(m, 8)), ld(add(m, 12))));
    float4 r1 = asfloat(uint4(ld(add(m, 16)), ld(add(m, 20)), ld(add(m, 24)), ld(add(m, 28))));
    float4 r2 = asfloat(uint4(ld(add(m, 32)), ld(add(m, 36)), ld(add(m, 40)), ld(add(m, 44))));
    return float3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}

// Equal but for rounding: relative to each value and to the triangle's
// largest coordinate `m` (the loader's unfused multiply-add of packed
// positions differs in the last bits; lc1: a 0.009 beside 208).
bool near3(float3 a, float3 b, float m) {
    return all(abs(a - b) <= 1e-4 * max(abs(a), abs(b)) + 1e-5 * m + 1e-6);
}

// A corner's slot in the leaf (as the geometry loader stores them): by its
// two bits of dword 15.
uint slot_of(uint c) { return c == 0 ? 2u : (c == 1 ? 0u : 1u); }

// c0.xy: the bottom level; c0.z: its leaves (at most); c0.w:
// offsetToElements, or ~0 to read it and the leaves from the header (the
// check in the builder's own list, `VICTORY_RT_LEAF_CHECK=2`); c1.x: the
// byte of this class's counts in out1 (see `leaf_check_said`).
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void leaf_check(uint i : SV_DispatchThreadID) {
    uint leaves = c0.z, toElements = c0.w;
    if (toElements == 0xffffffffu) {
        leaves = min(leaves, ld(add(c0.xy, 12)));
        toElements = ld(add(c0.xy, 52));
    }
    if (i >= leaves) return;
    uint b = c1.x;
    uint n, at = place(add(c0.xy, toElements + i * 64), n);
    if (n == 0) return;
    uint w[16];
    [unroll] for (uint j = 0; j < 4; j++) {
        uint4 q = copies[NonUniformResourceIndex(n)].Load4(at + j * 16);
        w[j * 4] = q.x; w[j * 4 + 1] = q.y; w[j * 4 + 2] = q.z; w[j * 4 + 3] = q.w;
    }
    if (w[13] == 0xffffffffu || (w[12] | w[13] | w[14] | w[15]) == 0) return;
    if ((w[12] >> 8) != c3.z) return;
    out1.InterlockedAdd(b, 1);
    uint h[16];
    [unroll] for (uint k = 0; k < 16; k++) h[k] = ld(add(c0.xy, k * 4));
    if (((h[15] >> 24) & 63u) != 0) { out1.InterlockedAdd(b + 16, 1); return; }
    if ((w[12] & 0x80u) != 0) out1.InterlockedAdd(b + 20, 1);
    uint3 ix = tri_of(w[13]);
    float3 sc = scale_of(h[15]), o = offset_of(h);
    float3 e0 = (transformed(vertex_of(ix.x)) - o) * sc;
    float3 e1 = (transformed(vertex_of(ix.y)) - o) * sc;
    float3 e2 = (transformed(vertex_of(ix.z)) - o) * sc;
    uint c = w[15] & 3u, c2b = (w[15] >> 2) & 3u, x = c ^ 3u;
    uint sA = slot_of(c), sB = slot_of(c2b), sC = x == c2b ? 2u : (x - c2b == 1u ? 0u : 1u);
    float3 la = asfloat(uint3(w[sA * 3], w[sA * 3 + 1], w[sA * 3 + 2]));
    float3 lb = asfloat(uint3(w[sB * 3], w[sB * 3 + 1], w[sB * 3 + 2]));
    float3 lc = asfloat(uint3(w[sC * 3], w[sC * 3 + 1], w[sC * 3 + 2]));
    float3 big = max(max(abs(e0), abs(e1)), abs(e2));
    float m = max(max(big.x, big.y), big.z);
    bool same = near3(la, e0, m) && near3(lb, e1, m) && near3(lc, e2, m);
    bool flipped = !same && near3(la, e2, m) && near3(lb, e1, m) && near3(lc, e0, m);
    uint r = same ? 0u : (flipped ? 4u : 8u);
    out1.InterlockedAdd(b + 4 + r, 1);
    if (c1.y == 53) out1.InterlockedAdd(b + 256 + ((ld(c2.xy) >> 29) & 7u) * 12 + r, 1);
    out1.InterlockedAdd(b + 352 + (c3.w & 3u) * 12 + r, 1);
    if (!same && !flipped) {
        uint seen;
        out1.InterlockedAdd(b + 28, 1, seen);
        if (seen == 0) {
            uint d[40];
            d[0] = i; d[1] = w[12]; d[2] = w[13]; d[3] = w[14]; d[4] = w[15];
            d[5] = ix.x; d[6] = ix.y; d[7] = ix.z; d[8] = h[15];
            d[9] = asuint(e0.x); d[10] = asuint(e0.y); d[11] = asuint(e0.z);
            d[12] = asuint(e1.x); d[13] = asuint(e1.y); d[14] = asuint(e1.z);
            d[15] = asuint(e2.x); d[16] = asuint(e2.y); d[17] = asuint(e2.z);
            [unroll] for (uint k = 0; k < 12; k++) d[18 + k] = w[k];
            d[30] = c2.x; d[31] = c2.y; d[32] = c2.z; d[33] = c2.w;
            [unroll] for (uint k = 0; k < 6; k++) d[34 + k] = h[4 + k];
            [unroll] for (uint k = 0; k < 40; k++) out1.Store(b + 32 + k * 4, d[k]);
        }
    }
}

// Twin instances (`VICTORY_RT_DEDUPE`): two instances of one bottom level
// with one transform. At an equal distance the console's walk keeps the
// first instance it meets, which for twins is the later node (12-05 verify
// in the lobby: 6 of 6 samples, 20-42 % of the hits of the main walks
// indoors); DXR keeps either. So the earlier twin loses the mask bits the
// latest has. out0: the host descriptions (64 bytes each: three rows, then
// InstanceID | mask << 24, contribution | flags << 24, bottom level);
// out1: c0.w slots, the latest instance + 1 by key; out2 at c1.x: counts
// (twins masked, slot collisions). c0.z: instances.

// The key: where the bottom level's leaves start (InstanceID: one for two
// copies of one model, whose leaf pointers, relative to their bottom level,
// are the same) and the translation in 1/16 units; the rows are compared
// within rounding, the two bottom levels' headers in title memory (03:51:
// twins of one host bottom level are rare; the twins are copies).
// (04:11: no copies found that way. 04:20: with the translation alone the
// slots fill with other models of one building placed at its origin; the
// InstanceID is back in the key, and the first pair of one InstanceID placed
// alike but not taken, and the first of one InstanceID placed otherwise, are
// kept for the log.)
uint twin_slot(uint4 a, uint4 b, uint4 c, uint4 e) {
    uint h = 2166136261u;
    h = (h ^ (e.x & 0xffffffu)) * 16777619u;
    h = (h ^ (uint)(int)round(asfloat(a.w) * 16.0)) * 16777619u;
    h = (h ^ (uint)(int)round(asfloat(b.w) * 16.0)) * 16777619u;
    h = (h ^ (uint)(int)round(asfloat(c.w) * 16.0)) * 16777619u;
    h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12;
    return h & (c0.w - 1u);
}

// Relative only: the rows' scale can be ~5e-6 (packed positions; 04:16 an
// absolute 1e-5 took a row twice another for near).
bool near4(uint4 x, uint4 y) {
    float4 a = asfloat(x), b = asfloat(y);
    return all(abs(a - b) <= 1e-4 * max(abs(a), abs(b)) + 1e-30);
}

// The console bottom level of instance node `j` (c0.xy the top level; c1.y
// 1: a live top level, nodes from byte 256, else from its offsetToElements).
uint2 twin_blas(uint j) {
    uint base = c1.y != 0 ? 256u : ld(add(c0.xy, 52));
    uint w15 = ld(add(c0.xy, base + j * 128 + 60));
    return uint2(w15 << 8, w15 >> 24);
}

// Two console bottom levels alike: their headers' leaves (dword 3), bounds
// (4-9) and leaves' offset (13).
bool twin_headers(uint2 x, uint2 y) {
    if ((x.x | x.y) == 0 || (y.x | y.y) == 0) return false;
    bool same = ld(add(x, 12)) == ld(add(y, 12)) && ld(add(x, 52)) == ld(add(y, 52));
    [unroll] for (uint q = 4; q < 10; q++) same = same && ld(add(x, q * 4)) == ld(add(y, q * 4));
    return same;
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void twins_clear(uint i : SV_DispatchThreadID) {
    if (i < c0.w) out1.Store(i * 4, 0);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void twins_mark(uint j : SV_DispatchThreadID) {
    if (j >= c0.z) return;
    uint4 a = out0.Load4(j * 64), b = out0.Load4(j * 64 + 16), c = out0.Load4(j * 64 + 32), e = out0.Load4(j * 64 + 48);
    if ((e.x >> 24) == 0 || (e.z | e.w) == 0) return;
    out1.InterlockedMax(twin_slot(a, b, c, e) * 4, j + 1);
}

groupshared uint twins_masked;
groupshared uint twins_collided;
groupshared uint twins_exact;
groupshared uint twins_sample;
groupshared uint twins_other_id;
groupshared uint twins_elsewhere;
groupshared uint twins_sample2;

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void twins_prune(uint j : SV_DispatchThreadID, uint g : SV_GroupIndex) {
    if (g == 0) {
        twins_masked = 0; twins_collided = 0; twins_exact = 0; twins_sample = 0xffffffffu;
        twins_other_id = 0; twins_elsewhere = 0; twins_sample2 = 0xffffffffu;
    }
    GroupMemoryBarrierWithGroupSync();
    if (j < c0.z) {
        uint4 a = out0.Load4(j * 64), b = out0.Load4(j * 64 + 16), c = out0.Load4(j * 64 + 32), e = out0.Load4(j * 64 + 48);
        uint m = e.x >> 24;
        uint top = (m != 0 && (e.z | e.w) != 0) ? out1.Load(twin_slot(a, b, c, e) * 4) : 0u;
        if (top > j + 1) {
            uint k = top - 1;
            uint4 ka = out0.Load4(k * 64), kb = out0.Load4(k * 64 + 16), kc = out0.Load4(k * 64 + 32), ke = out0.Load4(k * 64 + 48);
            bool placed = near4(ka, a) && near4(kb, b) && near4(kc, c);
            bool one_id = ((ke.x ^ e.x) & 0xffffffu) == 0;
            bool same = placed && one_id
                && ((ke.z == e.z && ke.w == e.w) || twin_headers(twin_blas(j), twin_blas(k)));
            if (same) {
                out0.Store(j * 64 + 48, (e.x & 0xffffffu) | ((m & ~(ke.x >> 24)) << 24));
                InterlockedAdd(twins_masked, 1);
                if (ke.z == e.z && ke.w == e.w) InterlockedAdd(twins_exact, 1);
            } else if (placed && one_id) {
                InterlockedAdd(twins_collided, 1);
                InterlockedMin(twins_sample, j);
            } else if (placed) {
                InterlockedAdd(twins_other_id, 1);
            } else if (one_id) {
                InterlockedAdd(twins_elsewhere, 1);
                InterlockedMin(twins_sample2, j);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (g == 0 && twins_masked != 0) out2.InterlockedAdd(c1.x, twins_masked);
    if (g == 0 && twins_collided != 0) out2.InterlockedAdd(c1.x + 4, twins_collided);
    if (g == 0 && twins_exact != 0) out2.InterlockedAdd(c1.x + 8, twins_exact);
    if (g == 0 && twins_other_id != 0) out2.InterlockedAdd(c1.x + 296, twins_other_id);
    if (g == 0 && twins_elsewhere != 0) out2.InterlockedAdd(c1.x + 300, twins_elsewhere);
    // The first pair placed alike but not taken for twins, once: both
    // descriptions (the earlier, the latest) from c1.x + 16, 64 bytes each,
    // then both console bottom levels' headers (64 bytes each).
    if (j == twins_sample) {
        uint seen;
        out2.InterlockedAdd(c1.x + 12, 1, seen);
        if (seen == 0) {
            uint4 a = out0.Load4(j * 64), b = out0.Load4(j * 64 + 16), c = out0.Load4(j * 64 + 32), e = out0.Load4(j * 64 + 48);
            uint k = out1.Load(twin_slot(a, b, c, e) * 4) - 1;
            out2.Store4(c1.x + 16, a); out2.Store4(c1.x + 32, b); out2.Store4(c1.x + 48, c); out2.Store4(c1.x + 64, e);
            [unroll] for (uint q = 0; q < 4; q++) out2.Store4(c1.x + 80 + q * 16, out0.Load4(k * 64 + q * 16));
            uint2 hj = twin_blas(j), hk = twin_blas(k);
            [unroll] for (uint q = 0; q < 16; q++) {
                out2.Store(c1.x + 144 + q * 4, ld(add(hj, q * 4)));
                out2.Store(c1.x + 208 + q * 4, ld(add(hk, q * 4)));
            }
            out2.Store4(c1.x + 272, uint4(j, k, hj.x, hj.y));
            out2.Store2(c1.x + 288, hk);
        }
    }
    // The first pair of one InstanceID placed otherwise, once: from c1.x + 304
    // the same layout as above (descriptions, headers, nodes, bottom levels).
    if (j == twins_sample2) {
        uint seen;
        out2.InterlockedAdd(c1.x + 592, 1, seen);
        if (seen == 0) {
            uint4 a = out0.Load4(j * 64), b = out0.Load4(j * 64 + 16), c = out0.Load4(j * 64 + 32), e = out0.Load4(j * 64 + 48);
            uint k = out1.Load(twin_slot(a, b, c, e) * 4) - 1;
            uint s = c1.x + 304;
            out2.Store4(s, a); out2.Store4(s + 16, b); out2.Store4(s + 32, c); out2.Store4(s + 48, e);
            [unroll] for (uint q = 0; q < 4; q++) out2.Store4(s + 64 + q * 16, out0.Load4(k * 64 + q * 16));
            uint2 hj = twin_blas(j), hk = twin_blas(k);
            [unroll] for (uint q = 0; q < 16; q++) {
                out2.Store(s + 128 + q * 4, ld(add(hj, q * 4)));
                out2.Store(s + 192 + q * 4, ld(add(hk, q * 4)));
            }
            out2.Store4(s + 256, uint4(j, k, hj.x, hj.y));
            out2.Store2(s + 272, hk);
        }
    }
    // (twins_split_mark/twins_split_check below: the nodes past the instance
    // count.)
    // The native walks' check (`VICTORY_RT_NATIVE_VERIFY`) keeps one hit a
    // frame where only the instance differs (counts byte 24576: out2 4096 a
    // count, 4100 the walk's instance pointer, the host's, the leaf, the
    // distance, the top level's title address). Up to four of them, each
    // with both nodes as the title's top level holds them now (raw, 128
    // bytes each) and their bottom levels' headers, from out2 4128, 512
    // bytes apiece; the count of them at 4124. Then a new one is taken.
    if (j == 0 && out2.Load(4096) != 0) {
        uint4 hit = out2.Load4(4100);
        uint2 top = out2.Load2(4116);
        uint taken;
        out2.InterlockedAdd(4124, 1, taken);
        if (taken < 4 && (top.x | top.y) != 0) {
            uint s = 4128 + taken * 512;
            uint ca = (hit.x & ~7u) << 3, ha = (hit.y & ~7u) << 3;
            [unroll] for (uint q = 0; q < 32; q++) {
                out2.Store(s + q * 4, ld(add(top, ca + q * 4)));
                out2.Store(s + 128 + q * 4, ld(add(top, ha + q * 4)));
            }
            out2.Store4(s + 256, hit);
            out2.Store2(s + 272, top);
            out2.Store2(s + 280, c0.xy);
            uint wc = ld(add(top, ca + 60)), wh = ld(add(top, ha + 60));
            uint2 bc = uint2(wc << 8, wc >> 24), bh = uint2(wh << 8, wh >> 24);
            [unroll] for (uint q = 0; q < 16; q++) {
                out2.Store(s + 288 + q * 4, (bc.x | bc.y) != 0 ? ld(add(bc, q * 4)) : 0u);
                out2.Store(s + 352 + q * 4, (bh.x | bh.y) != 0 ? ld(add(bh, q * 4)) : 0u);
            }
            out2.Store4(s + 416, uint4(ld(add(top, 12)), ld(add(top, 52)), c0.z, 0));
        }
        out2.Store(4096, 0);
    }
}

// The console's top level holds more instance nodes than the title gave
// instances (12-05: 3146 for 2378); the nodes past the count name
// descriptions that a node before it names too (dword 28). These two passes
// (after a clear of the slots) put each description's last node before the count in its
// slot, then compare every node past the count with that one, dword by
// dword: counts from out2 6400 (pairs, nodes with no first node, then 32
// counts of a dword other at 6416) and the first two pairs raw from 6560
// (272 bytes each: the later node, the first, then its number, the first's,
// the description). Top levels the console's builder built only (c1.y 0).
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void twins_split_mark(uint j : SV_DispatchThreadID) {
    if (c1.y != 0 || j >= c0.z) return;
    uint elements = ld(add(c0.xy, 12));
    if (j >= elements) return;
    uint base = ld(add(c0.xy, 52));
    uint di = ld(add(c0.xy, base + j * 128 + 112));
    if (di < c0.w) out1.InterlockedMax(di * 4, j + 1);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void twins_split_check(uint k : SV_DispatchThreadID, uint g : SV_GroupIndex) {
    if (c1.y != 0 || k < c0.z) return;
    uint elements = ld(add(c0.xy, 12));
    if (k >= elements) return;
    uint base = ld(add(c0.xy, 52));
    uint2 nk = add(c0.xy, base + k * 128);
    uint di = ld(add(nk, 112));
    uint p1 = di < c0.w ? out1.Load(di * 4) : 0u;
    if (p1 == 0) { out2.InterlockedAdd(6404, 1); return; }
    uint2 np = add(c0.xy, base + (p1 - 1) * 128);
    out2.InterlockedAdd(6400, 1);
    uint a[32], b[32];
    [unroll] for (uint q = 0; q < 32; q++) {
        a[q] = ld(add(nk, q * 4));
        b[q] = ld(add(np, q * 4));
        if (a[q] != b[q]) out2.InterlockedAdd(6416 + q * 4, 1);
    }
    uint seen;
    out2.InterlockedAdd(6544, 1, seen);
    if (seen < 2) {
        uint s = 6560 + seen * 272;
        [unroll] for (uint q = 0; q < 32; q++) { out2.Store(s + q * 4, a[q]); out2.Store(s + 128 + q * 4, b[q]); }
        out2.Store4(s + 256, uint4(k, p1 - 1, di, elements));
    }
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    header: ID3D12PipelineState,
    leaves: ID3D12PipelineState,
    instances: ID3D12PipelineState,
    top_live: ID3D12PipelineState,
    leaf_check: ID3D12PipelineState,
    twins: [ID3D12PipelineState; 5],
}

/// `VICTORY_RT_ROT=0`: the bottom levels' rotations left out (every
/// `rot_index` 0), as before 12-05: the arm to see the bridge's shade again.
fn pass_source() -> std::borrow::Cow<'static, str> {
    if matches!(std::env::var_os("VICTORY_RT_ROT"), Some(v) if v == "0") {
        SOURCE.replace("{ return (e >> 24) & 63u; }", "{ return 0u; }").into()
    } else {
        SOURCE.into()
    }
}

fn make_pass(device: &ID3D12Device) -> windows::core::Result<Pass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let source = pass_source();
    let mut pipeline = |entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(&source, entry, s!("cs_5_1"))?;
        if root.is_none() {
            // SAFETY: a plain creation from the compiled shader.
            root = Some(unsafe { device.CreateRootSignature(0, &code) }?);
        }
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            // SAFETY: borrowed for the call; the root signature outlives it.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        // SAFETY: a plain creation.
        unsafe { device.CreateComputePipelineState(&desc) }
    };
    let (header, leaves, instances) = (pipeline(s!("header"))?, pipeline(s!("leaves"))?, pipeline(s!("instances"))?);
    let top_live = pipeline(s!("top_live"))?;
    let leaf_check = pipeline(s!("leaf_check"))?;
    let twins = [
        pipeline(s!("twins_clear"))?,
        pipeline(s!("twins_mark"))?,
        pipeline(s!("twins_prune"))?,
        pipeline(s!("twins_split_mark"))?,
        pipeline(s!("twins_split_check"))?,
    ];
    Ok(Pass { header, leaves, instances, top_live, leaf_check, twins, root: root.ok_or_else(windows::core::Error::empty)? })
}

/// Header slots in the ring the processor reads (80 bytes each: 64 of
/// header, the number that says it got there, room).
const HEADER_SLOTS: u32 = 4096;
const HEADER_SLOT: u32 = 80;
/// Rows of the table of bottom levels, and the versions of it kept (one per
/// frame the card may be behind by).
const TABLE_ROWS: u32 = 1 << 16;
const TABLE_VERSIONS: u32 = 8;
/// Bytes of the ring the leaves' triangles go to before a build.
const INPUT: u64 = 256 << 20;
/// Bytes of the ring builds' scratch memory comes from.
const SCRATCH: u64 = 512 << 20;
/// Bytes of host bottom levels in all, at most.
const BUDGET_DEFAULT: u64 = 3 << 30;

/// [`BUDGET_DEFAULT`], or `VICTORY_RT_BUDGET_MB` (a test knob: a smaller
/// budget brings the refusals of a long flight over the city into a short one).
#[allow(non_snake_case)]
fn BUDGET() -> u64 {
    static B: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        std::env::var("VICTORY_RT_BUDGET_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| mb >= 256)
            .map_or(BUDGET_DEFAULT, |mb| mb << 20)
    })
}
/// Frames a host bottom level no top level instanced is kept before it may go
/// for room ([`evict`]): ~5 s at 60 frames a second.
const EVICT_AFTER: u64 = 300;
/// Under pressure, after those unused for [`EVICT_AFTER`]: ones unused for
/// this many frames go too, until the table holds six eighths (12-05 flight
/// over the city: 3.2 GB in the table, nothing unused for 300 frames, 45 % of
/// the new builds refused for room).
const EVICT_SOON: u64 = 30;
/// Slots of the ring of console addresses instanced without a host copy
/// ([`wanted`]), and of them made again in one builder list at most, and the
/// frames before one is asked for again.
const WANTED_SLOTS: u32 = 16384;
/// Stand-ins ([`keep_frames`]): the byte of the wanted ring's buffer they
/// start at (a count, then [`KEEP_SLOTS`] slots of 80 bytes).
const KEEP_AT: u64 = (8 + WANTED_SLOTS as u64 * 8 + 15) & !15;
const KEEP_SLOTS: u32 = 32768;
const WANTED_PER_LIST: usize = 32;
const WANTED_AGAIN: u64 = 600;
/// Leaves of one bottom level, at most (the input ring's third).
const MOST_LEAVES: u32 = (INPUT / 3 / 144) as u32;
/// Frames a replaced structure is kept for lists still naming it: top levels
/// are traced up to 8 frames after their last build ([`scenes`]), and the
/// card runs a few frames behind.
const KEEP_FRAMES: u64 = 16;
/// Frames after a structure's first build before ray queries may name it.
const SETTLE_FRAMES: u64 = 3;
/// Compacted-size slots (8 bytes each) in memory the processor reads.
const SIZE_SLOTS: u32 = 8192;
/// Frames after a build before its compacted size is read.
const COMPACT_AFTER: u64 = 3;
/// The system commit headroom under which the copies stop for the run.
const COMMIT_FLOOR: u64 = 6 << 30;
/// The counts buffer: the passes' counts, then (64 bytes in) the native
/// walks' (`SLOT_RT_COUNTS`): 128 walks of 64 bytes from byte 160, the
/// first mismatches' spill at byte 8448; the leaf check's from
/// [`CHECK_AT`].
const COUNTS_BYTES: u64 = 32768;
/// The leaf check's counts: four classes of 512 bytes (see
/// [`leaf_check_said`]).
const CHECK_AT: u32 = 16384;
/// The twin instances' counts in the counts buffer (masked, slot collisions).
const TWINS_AT: u64 = 20480;
/// Slots of the twin instances' table (4 bytes each); top levels of more
/// than half as many instances are left as they are.
const TWIN_SLOTS: u32 = 1 << 18;

struct Blas {
    buffer: ID3D12Resource,
    gpu: u64,
    bytes: u64,
    to_elements: u32,
    leaves: u32,
    updatable: bool,
    /// Its place in [`arena`]'s buffers (none: a buffer of its own).
    range: Option<arena::Range>,
}

impl Drop for Blas {
    fn drop(&mut self) {
        if let Some(range) = self.range.take() {
            // Lists in flight may still trace it: the range is taken again
            // only once every submission sent so far has run.
            crate::host::retire(arena::Freed(range));
        }
    }
}

/// `VICTORY_RT_ARENA=0`: every host bottom level in a buffer of its own, as
/// before 12-05 (two buffers made a structure, build and compacted copy).
fn arena_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_ARENA").map_or(true, |v| v.trim() != "0"))
}

/// The host bottom levels' card memory: ranges of a few large buffers
/// (`CHUNK` each, a larger structure one of its own size) in place of a
/// buffer per structure, in two pools: what is built to be compacted (gone a
/// few frames on) apart from what stays (compacted copies, structures the
/// title updates), so that the short-lived ones do not leave holes between
/// the long-lived (12-05 rta1, one pool: 3.1-4.2 GB of buffers for 1.2-2.3 GB
/// of structures). 12-05: with structures let go and made again
/// (`VICTORY_RT_EVICT`) the route made ~140 k bottom levels in 11 minutes, two
/// committed buffers each, and the builder lists' threads stood 50-85 ms in
/// the slow windows.
mod arena {
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use windows::Win32::Graphics::Direct3D12::*;

    const CHUNK: u64 = 64 << 20;
    /// Bottom levels start on 256 bytes.
    const ALIGN: u64 = 256;
    /// Empty buffers kept for what comes next.
    const SPARE: usize = 2;

    struct Chunk {
        buffer: ID3D12Resource,
        gpu: u64,
        size: u64,
        /// Free ranges: start, length.
        free: BTreeMap<u64, u64>,
        used: u64,
    }

    // SAFETY: D3D12 resources are free-threaded.
    unsafe impl Send for Chunk {}

    /// Pools: built to be compacted, staying.
    pub(super) const BUILT: usize = 0;
    pub(super) const STAYING: usize = 1;
    static CHUNKS: [Mutex<Vec<Option<Chunk>>>; 2] = [Mutex::new(Vec::new()), Mutex::new(Vec::new())];
    /// Bytes of the buffers made, bytes in ranges handed out.
    pub(super) static HELD: AtomicU64 = AtomicU64::new(0);
    pub(super) static USED: AtomicU64 = AtomicU64::new(0);

    pub(super) struct Range {
        pool: usize,
        chunk: usize,
        offset: u64,
        size: u64,
    }

    /// A range given back when dropped (through `crate::host::retire`).
    pub(super) struct Freed(pub(super) Range);

    impl Drop for Freed {
        fn drop(&mut self) {
            give(&self.0);
        }
    }

    /// `VICTORY_RT_ARENA_FIRST_FIT=1`: the first buffer with room, its first
    /// free range that fits (before 12-05 15:00, for A/Bs).
    fn first_fit() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("VICTORY_RT_ARENA_FIRST_FIT").is_ok_and(|v| v.trim() == "1"))
    }

    impl Range {
        /// Its pool and buffer.
        pub(super) fn place(&self) -> (usize, usize) {
            (self.pool, self.chunk)
        }
    }

    /// Bytes the buffers hold past what is handed out.
    pub(super) fn slack() -> u64 {
        HELD.load(Relaxed).saturating_sub(USED.load(Relaxed))
    }

    /// The emptiest shared buffer of `pool` with something in it, at most half
    /// full, not in `skip`: the one to empty ([`super::defrag`]).
    pub(super) fn sparsest(pool: usize, skip: &[usize]) -> Option<usize> {
        let chunks = CHUNKS[pool].lock().unwrap_or_else(|e| e.into_inner());
        chunks
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.as_ref().map(|c| (i, c)))
            .filter(|(i, c)| c.size == CHUNK && c.used > 0 && c.used <= CHUNK / 2 && !skip.contains(i))
            .min_by_key(|(_, c)| c.used)
            .map(|(i, _)| i)
    }

    /// A range of at least `bytes` in `pool`'s buffers there are, not in
    /// buffer `avoid`; no new buffer: room to move a structure into.
    pub(super) fn take_room(bytes: u64, pool: usize, avoid: Option<usize>) -> Option<(ID3D12Resource, u64, Range)> {
        let size = bytes.max(ALIGN).next_multiple_of(ALIGN);
        let mut chunks = CHUNKS[pool].lock().unwrap_or_else(|e| e.into_inner());
        cut(&mut chunks, size, pool, avoid)
    }

    /// The fullest buffer with room, and in it the smallest free range that
    /// fits, cut off (none: no room in the buffers there are).
    fn cut(chunks: &mut [Option<Chunk>], size: u64, pool: usize, avoid: Option<usize>) -> Option<(ID3D12Resource, u64, Range)> {
        // (12-05: first fit kept nearly empty buffers alive with each new
        // structure, 5.3 GB held for 3.35 GB used in the user's flight and the
        // card past its budget, 1-5 fps; filled the fullest first, the sparse
        // ones empty as their structures go and are given back.)
        // `VICTORY_RT_ARENA_FIRST_FIT=1`: as before.
        let mut best: Option<(usize, u64, u64, u64)> = None;
        for (i, c) in chunks.iter().enumerate() {
            let Some(c) = c else { continue };
            if c.size - c.used < size || avoid == Some(i) {
                continue;
            }
            let fit = if first_fit() {
                c.free.iter().find(|(_, s)| **s >= size)
            } else {
                c.free.iter().filter(|(_, s)| **s >= size).min_by_key(|(_, s)| **s)
            };
            let Some((&o, &s)) = fit else { continue };
            if first_fit() {
                best = Some((i, o, s, c.used));
                break;
            }
            if best.is_none_or(|b| c.used > b.3 || (c.used == b.3 && s < b.2)) {
                best = Some((i, o, s, c.used));
            }
        }
        if let Some((i, o, s, _)) = best
            && let Some(Some(c)) = chunks.get_mut(i)
        {
            c.free.remove(&o);
            if s > size {
                c.free.insert(o + size, s - size);
            }
            c.used += size;
            USED.fetch_add(size, Relaxed);
            return Some((c.buffer.clone(), c.gpu + o, Range { pool, chunk: i, offset: o, size }));
        }
        None
    }

    /// A range of at least `bytes` in `pool`: the buffer, the range's card address, the range.
    pub(super) fn take(device: &ID3D12Device, bytes: u64, pool: usize) -> Option<(ID3D12Resource, u64, Range)> {
        let size = bytes.max(ALIGN).next_multiple_of(ALIGN);
        let mut chunks = CHUNKS[pool].lock().unwrap_or_else(|e| e.into_inner());
        if let Some(found) = cut(&mut chunks, size, pool, None) {
            return Some(found);
        }
        let chunk_size = size.max(CHUNK).next_multiple_of(64 << 10);
        let buffer = super::committed(device, chunk_size, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
        crate::host::name(&buffer, || format!("host ray-tracing copies: bottom levels' buffer of {} MB", chunk_size >> 20));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut free = BTreeMap::new();
        if chunk_size > size {
            free.insert(size, chunk_size - size);
        }
        let made = Chunk { buffer: buffer.clone(), gpu, size: chunk_size, free, used: size };
        let i = match chunks.iter().position(Option::is_none) {
            Some(i) => {
                chunks[i] = Some(made);
                i
            }
            None => {
                chunks.push(Some(made));
                chunks.len() - 1
            }
        };
        HELD.fetch_add(chunk_size, Relaxed);
        USED.fetch_add(size, Relaxed);
        Some((buffer, gpu, Range { pool, chunk: i, offset: 0, size }))
    }

    fn give(r: &Range) {
        let mut chunks = CHUNKS[r.pool].lock().unwrap_or_else(|e| e.into_inner());
        let Some(Some(c)) = chunks.get_mut(r.chunk) else { return };
        let (mut o, mut s) = (r.offset, r.size);
        if let Some((po, ps)) = c.free.range(..o).next_back().map(|(a, b)| (*a, *b))
            && po + ps == o
        {
            c.free.remove(&po);
            o = po;
            s += ps;
        }
        if let Some(ns) = c.free.remove(&(o + s)) {
            s += ns;
        }
        c.free.insert(o, s);
        c.used -= r.size;
        USED.fetch_sub(r.size, Relaxed);
        if c.used == 0 && chunks.iter().flatten().filter(|c| c.used == 0).count() > SPARE {
            // Nothing in it any more (every range came back through
            // `retire`); lists that kept the buffer hold their own reference.
            if let Some(gone) = chunks[r.chunk].take() {
                HELD.fetch_sub(gone.size, Relaxed);
            }
        }
    }
}

struct Tlas {
    descs: ID3D12Resource,
    descs_gpu: u64,
    capacity: u32,
    /// The structure's memory.
    structure: ID3D12Resource,
    structure_bytes: u64,
    gpu: u64,
    /// First build's frame, last build's frame, instances.
    first: u64,
    last: u64,
    count: u32,
}

struct Ring {
    buffer: ID3D12Resource,
    gpu: u64,
    size: u64,
    next: u64,
}

impl Ring {
    fn take(&mut self, bytes: u64) -> Option<u64> {
        let bytes = bytes.next_multiple_of(256);
        if bytes > self.size {
            return None;
        }
        if self.next + bytes > self.size {
            self.next = 0;
        }
        let at = self.next;
        self.next += bytes;
        Some(self.gpu + at)
    }
}

struct State {
    pass: Pass,
    headers: (ID3D12Resource, *mut u8),
    next_slot: u32,
    seq: u32,
    /// Header fetches on their way: slot, number, structure, frame, flags.
    pending: Vec<(u32, u32, u64, u64, u32)>,
    /// Headers back, waiting for a list to build in: structure, words, flags.
    ready: Vec<(u64, [u32; 16], u32)>,
    blas: BTreeMap<u64, Arc<Blas>>,
    /// Built or compacted copies whose list may not have run yet: frame,
    /// structure, copy. In the table only [`SETTLE_FRAMES`] later (a top level
    /// built over a bottom level whose build has not run hangs the card).
    fresh: Vec<(u64, u64, Arc<Blas>)>,
    retired: Vec<(u64, Arc<Blas>)>,
    retired_tops: Vec<(u64, Tlas)>,
    live_bytes: u64,
    table: (ID3D12Resource, *mut u8),
    table_version: u32,
    table_dirty: bool,
    counts: (ID3D12Resource, *mut u8),
    input: Ring,
    scratch: Ring,
    tlas: HashMap<u64, Tlas>,
    /// The input ring's bytes this frame, and the frame.
    input_frame: (u64, u64),
    /// The empty top level and the frame from which it may be bound.
    blank: Option<(ID3D12Resource, u64)>,
    /// Compacted sizes the card writes: buffer, mapping, GPU address.
    sizes: (ID3D12Resource, *mut u8, u64),
    next_size: u32,
    /// Builds whose compacted size is on its way: slot, structure, the
    /// built copy, frame.
    compacting: Vec<(u32, u64, Arc<Blas>, u64)>,
    /// The twin instances' slots ([`twins`]): buffer, GPU address.
    twin_slots: (ID3D12Resource, u64),
    /// Rows of each table version, to read the frames they were instanced in.
    version_rows: [u32; TABLE_VERSIONS as usize],
    /// The frame each host bottom level was last instanced in (or settled),
    /// by console address ([`harvest`]).
    last_used: HashMap<u64, u64>,
    /// The ring of console addresses instanced without a host copy: buffer,
    /// mapping, GPU address; and the count read so far ([`wanted`]).
    wanted: (ID3D12Resource, *mut u8, u64),
    wanted_read: u32,
    /// Console addresses asked for again, and the frame they were.
    asked_again: HashMap<u64, u64>,
    /// Arena buffers [`defrag`] leaves alone until a frame: pool and buffer.
    defrag_skip: HashMap<(usize, usize), u64>,
}

// SAFETY: D3D12 objects are free-threaded; the mapped pointers are of
// buffers this state owns, used under its mutex.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Counts since the start.
static COUNTS: [AtomicU64; 32] = [const { AtomicU64::new(0) }; 32];
const FETCHED: usize = 0;
const BUILT: usize = 1;
const LEAVES: usize = 2;
const NOT_A_STRUCTURE: usize = 3;
const DEFERRED: usize = 4;
const TOPS: usize = 5;
const INSTANCES: usize = 6;
const REFUSED: usize = 7;
const ALIASED: usize = 8;
const NO_MEMORY: usize = 9;
const FRESH: usize = 10;
const UPDATES: usize = 11;
const REFITTED: usize = 12;
const NO_LIST: usize = 13;
const COMPACTED: usize = 14;
const SAVED: usize = 15;
const LIVE_TOPS: usize = 16;
const EVICTED: usize = 17;
const AGAIN: usize = 18;
// The processor's time, nanoseconds, since the last line (`say` takes them):
// in `record` in all, waiting for the state's lock, making buffers (and how
// many), in `build_ready`, in `compact`.
const REC_NS: usize = 19;
const LOCK_NS: usize = 20;
const MADE_NS: usize = 21;
const MADE_N: usize = 22;
const BUILD_NS: usize = 23;
const COMPACT_NS: usize = 24;
/// In `evict` and `wanted`.
const EVICT_NS: usize = 25;
/// Copies taken out of the table when the title's new build at their address
/// could not be copied ([`drop_stale`]).
const STALE: usize = 26;
/// Of [`EVICTED`], those let go after [`EVICT_SOON`] frames unused.
const EVICTED_SOON: usize = 27;
/// At the last [`evict`]: MB of the table's copies instanced in the last
/// [`EVICT_SOON`] frames, and in the last [`EVICT_AFTER`].
const SET_SOON: usize = 28;
const SET_AFTER: usize = 29;
/// Bottom levels [`defrag`] moved, and their bytes.
const MOVED: usize = 30;
const MOVED_BYTES: usize = 31;

/// Adds the time since `from` to counter `at`.
fn took(at: usize, from: std::time::Instant) {
    COUNTS[at].fetch_add(from.elapsed().as_nanos() as u64, Relaxed);
}

fn new_state(device: &ID3D12Device) -> Option<State> {
    let host = crate::host::host()?;
    let pass = make_pass(device)
        .inspect_err(|e| tracing::warn!(error = %e, "host ray-tracing copies (VICTORY_RT_MIRROR): no passes"))
        .ok()?;
    let headers = host.shared_buffer(u64::from(HEADER_SLOTS * HEADER_SLOT))?;
    let table = host.shared_buffer(u64::from(TABLE_ROWS) * 32 * u64::from(TABLE_VERSIONS) + 256 * u64::from(TABLE_VERSIONS))?;
    let counts = host.shared_buffer(COUNTS_BYTES)?;
    // SAFETY: fresh mappings of these sizes.
    unsafe {
        std::ptr::write_bytes(headers.1, 0, (HEADER_SLOTS * HEADER_SLOT) as usize);
        std::ptr::write_bytes(counts.1, 0, COUNTS_BYTES as usize);
    }
    let ring = |size: u64, what: &str| -> Option<Ring> {
        let buffer = committed(device, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
        crate::host::name(&buffer, || format!("host ray-tracing copies: {what}"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        Some(Ring { buffer, gpu, size, next: 0 })
    };
    let input = ring(INPUT, "leaf triangles")?;
    let scratch = ring(SCRATCH, "build scratch")?;
    let sizes = readable(device, u64::from(SIZE_SLOTS) * 8)?;
    let twin_slots = committed(device, u64::from(TWIN_SLOTS) * 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let wanted = readable(device, if keep_frames() != 0 { KEEP_AT + 16 + u64::from(KEEP_SLOTS) * 80 } else { 8 + u64::from(WANTED_SLOTS) * 8 })?;
    crate::host::name(&twin_slots, || "host ray-tracing copies: twin instances' slots".to_string());
    // SAFETY: a live buffer.
    let twin_slots_gpu = unsafe { twin_slots.GetGPUVirtualAddress() };
    tracing::info!("host ray-tracing copies (VICTORY_RT_MIRROR): made from the console's structures, at most {} MB", BUDGET() >> 20);
    Some(State {
        pass,
        headers,
        next_slot: 0,
        seq: 0,
        pending: Vec::new(),
        ready: Vec::new(),
        blas: BTreeMap::new(),
        fresh: Vec::new(),
        retired: Vec::new(),
        retired_tops: Vec::new(),
        live_bytes: 0,
        table,
        table_version: 0,
        table_dirty: true,
        counts,
        input,
        scratch,
        tlas: HashMap::new(),
        input_frame: (0, 0),
        blank: None,
        sizes,
        next_size: 0,
        compacting: Vec::new(),
        defrag_skip: HashMap::new(),
        twin_slots: (twin_slots, twin_slots_gpu),
        version_rows: [0; TABLE_VERSIONS as usize],
        last_used: HashMap::new(),
        wanted,
        wanted_read: 0,
        asked_again: HashMap::new(),
    })
}

/// A buffer the card writes (unordered access) and the processor reads, in
/// the processor's write-back memory, zeroed: buffer, mapping, GPU address.
fn readable(device: &ID3D12Device, bytes: u64) -> Option<(ID3D12Resource, *mut u8, u64)> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    let mut at = std::ptr::null_mut();
    // SAFETY: plain creation and mapping.
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None, &mut made).ok()?;
        let made = made?;
        made.Map(0, None, Some(&mut at)).ok()?;
        std::ptr::write_bytes(at.cast::<u8>(), 0, bytes as usize);
        let gpu = made.GetGPUVirtualAddress();
        Some((made, at.cast(), gpu))
    }
}

fn committed(device: &ID3D12Device, bytes: u64, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    let making = std::time::Instant::now();
    // SAFETY: valid descriptions and an out pointer.
    let made = unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out) };
    took(MADE_NS, making);
    COUNTS[MADE_N].fetch_add(1, Relaxed);
    made.ok()?;
    out
}

fn uav_barrier(list: &ID3D12GraphicsCommandList4) {
    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    // SAFETY: an open list; a barrier that names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

fn transition(list: &ID3D12GraphicsCommandList4, resource: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: borrowed for the call.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: from,
                StateAfter: to,
            }),
        },
    };
    // SAFETY: an open list; the resource is in `from` here.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// The bail-out: the copies stop for the run when the system's commit
/// headroom runs low (looked at every half second).
fn headroom_ok() -> bool {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if now < LAST.load(Relaxed) + 500 {
        return true;
    }
    LAST.store(now, Relaxed);
    // SAFETY: a plain structure, zeroed.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return true;
    }
    if m.ullAvailPageFile < COMMIT_FLOOR {
        OFF.store(true, Relaxed);
        tracing::warn!(
            "host ray-tracing copies (VICTORY_RT_MIRROR): turned off for the run: {} MB of commit headroom left, under {} MB",
            m.ullAvailPageFile >> 20,
            COMMIT_FLOOR >> 20
        );
        return false;
    }
    true
}

/// The other bail-out: the frame rate while top levels are built (the
/// world with ray tracing). Under [`SLOW_FPS`] for [`SLOW_SECONDS`] seconds
/// in a row: off for the rest of the run, the host copies and with them the
/// native walks (no scene: the programs' own walks).
fn pace_ok(tops: bool) -> bool {
    static AT: AtomicU64 = AtomicU64::new(0);
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    static SLOW: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let at = AT.load(Relaxed);
    if !tops || now < at + 1000 || AT.compare_exchange(at, now, Relaxed, Relaxed).is_err() {
        return !OFF.load(Relaxed);
    }
    let frames = crate::frames_begun();
    let before = FRAMES.swap(frames, Relaxed);
    if at == 0 || now > at + 5000 {
        // The first second, or a gap of no top levels (a load): start again.
        SLOW.store(0, Relaxed);
        return !OFF.load(Relaxed);
    }
    let fps = frames.saturating_sub(before) * 1000 / (now - at);
    let slow = if fps < SLOW_FPS {
        SLOW.fetch_add(1, Relaxed) + 1
    } else {
        SLOW.store(0, Relaxed);
        0
    };
    if slow >= SLOW_SECONDS && !OFF.swap(true, Relaxed) {
        tracing::warn!(
            "host ray-tracing copies (VICTORY_RT_MIRROR): turned off for the run: under {SLOW_FPS} frames a second for {slow} seconds"
        );
    }
    !OFF.load(Relaxed)
}
const SLOW_FPS: u64 = 5;
const SLOW_SECONDS: u64 = 15;

/// The title had `list` build `builds`.
pub fn build(list: usize, builds: &[RtBuild]) {
    if !on() {
        return;
    }
    let mut bottoms = Vec::new();
    let mut tops = Vec::new();
    for b in builds {
        if b.dest == 0 {
            continue;
        }
        if b.top {
            tops.push((b.dest, b.count, b.instances, b.live));
        } else {
            COUNTS[if b.flags & 0x20 != 0 { UPDATES } else { FRESH }].fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            if b.flags & 0x20 == 0 {
                b.geometries.iter().for_each(sample_indices);
            }
            if b.flags & 0x20 == 0 && leaf_check_on() {
                let mut check = CHECK.lock().unwrap_or_else(|e| e.into_inner());
                let map = check.get_or_insert_with(HashMap::new);
                if map.len() < 4096 {
                    map.insert(b.dest, b.geometries.clone());
                }
            }
            bottoms.push((b.dest, b.flags));
        }
    }
    record_at(list, &bottoms, &tops);
}

/// Diagnostics (A3.2): what a fresh bottom level's index buffer holds, read
/// from title memory as 16-bit indices (32-bit for R32_UINT), the first few
/// geometries of each index format: the largest index against the vertex
/// count, indices past it, degenerate triangles, the first values and the
/// first vertices' bytes. Says whether the console's R16_TYPELESS (0x35) is a
/// plain index list or a packed stream.
#[cfg(feature = "diagnostics")]
fn sample_indices(g: &RtGeometry) {
    static SAID: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    let kind = match g.index_format {
        53 => 0,
        57 => 1,
        42 => 2,
        _ => 3,
    };
    if g.index_buffer == 0 || g.index_count == 0 || g.index_count > 1 << 22 || !(1u64 << 32..1 << 40).contains(&g.index_buffer) {
        return;
    }
    let most = if kind == 0 { 10 } else { 3 };
    if SAID[kind].fetch_add(1, Relaxed) >= most {
        return;
    }
    let size = if g.index_format == 42 { 4 } else { 2 };
    let mut bytes = vec![0u8; g.index_count as usize * size];
    crate::host::copy_mapped(bytes.as_mut_ptr(), g.index_buffer as *const u8, bytes.len(), false);
    let idx: Vec<u32> = if size == 4 {
        bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    } else {
        bytes.chunks_exact(2).map(|c| u32::from(u16::from_le_bytes([c[0], c[1]]))).collect()
    };
    let largest = idx.iter().copied().max().unwrap_or(0);
    let past = idx.iter().filter(|&&i| i >= g.vertex_count).count();
    let degenerate = idx.chunks_exact(3).filter(|t| t[0] == t[1] || t[1] == t[2] || t[0] == t[2]).count();
    let first: Vec<String> = idx.iter().take(24).map(|i| format!("{i}")).collect();
    let mut vb = [0u8; 48];
    if (1u64 << 32..1 << 40).contains(&g.vertex_start) {
        crate::host::copy_mapped(vb.as_mut_ptr(), g.vertex_start as *const u8, 48, false);
    }
    let floats: Vec<String> = vb.chunks_exact(4).map(|c| format!("{:.4}", f32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect();
    tracing::info!(
        "A3.2 index sample: index format {} vertex format {} stride {} flags {:#x}: {} indices, {} vertices; largest {}, past the count {}, \
         degenerate triangles {} of {}; first [{}]; first 48 bytes of vertices as floats [{}]",
        g.index_format,
        g.vertex_format,
        g.vertex_stride,
        g.flags,
        g.index_count,
        g.vertex_count,
        largest,
        past,
        degenerate,
        idx.len() / 3,
        first.join(" "),
        floats.join(" ")
    );
}

/// The leaf check (`VICTORY_RT_LEAF_CHECK`, A3.2): each fresh bottom
/// level's leaves against the title's geometry as decoded by [`SOURCE`]'s
/// `tri_of` and `vertex_of`; counts in the log. Changes nothing. 1: after
/// the leaf pass, when the header is back (a frame or two after the build);
/// 2: in the builder's own list, right after its dispatches (vertices the
/// title rewrites each frame as they were for the build).
fn leaf_check_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_RT_LEAF_CHECK").as_deref().map(str::trim) {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

fn leaf_check_on() -> bool {
    leaf_check_mode() != 0
}

/// The geometry descriptions of fresh bottom levels for the leaf check, by
/// structure.
static CHECK: Mutex<Option<HashMap<u64, Vec<RtGeometry>>>> = Mutex::new(None);

/// The leaf check in the builder's own list (`VICTORY_RT_LEAF_CHECK=2`): the
/// fresh bottom levels just built, their leaves and elements read from their
/// headers by the pass, at most as many leaves as triangles.
fn leaf_check_now(state: &State, rec: &ID3D12GraphicsCommandList4, bottoms: &[(u64, u32)]) {
    let mut check = CHECK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = check.as_mut() else { return };
    // SAFETY: a live buffer.
    let counts_gpu = unsafe { state.counts.0.GetGPUVirtualAddress() };
    let mut set = false;
    for &(dest, flags) in bottoms {
        if flags & 0x20 != 0 {
            continue;
        }
        let Some(gs) = map.remove(&dest) else { continue };
        let triangles: u64 = gs
            .iter()
            .map(|g| u64::from(if g.index_format == 0 { g.vertex_count } else { g.index_count }) / 3)
            .sum();
        let most = triangles.min(u64::from(MOST_LEAVES)) as u32;
        if most == 0 {
            continue;
        }
        if !set {
            set = true;
            // SAFETY: an open list; the pass and the counts outlive it.
            unsafe {
                rec.SetPipelineState(&state.pass.leaf_check);
                rec.SetComputeRootUnorderedAccessView(2, counts_gpu);
                rec.SetComputeRootUnorderedAccessView(3, counts_gpu);
            }
        }
        for (k, g) in gs.iter().enumerate() {
            let words: [u32; 16] = [
                dest as u32,
                (dest >> 32) as u32,
                most,
                0xffff_ffff,
                CHECK_AT + check_class(g) * 512,
                g.index_format,
                g.vertex_format,
                g.vertex_stride as u32,
                g.index_buffer as u32,
                (g.index_buffer >> 32) as u32,
                g.vertex_start as u32,
                (g.vertex_start >> 32) as u32,
                g.transform as u32,
                (g.transform >> 32) as u32,
                k as u32,
                g.flags,
            ];
            // SAFETY: as above.
            unsafe {
                rec.SetComputeRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
                rec.Dispatch(most.div_ceil(64), 1, 1);
            }
        }
    }
}

/// The leaf check's class of a geometry (its counts' place): 0 vertex
/// format 6 with index format 57, 1 format 6 with 53, 2 format 16 with 53,
/// 3 the rest.
fn check_class(g: &RtGeometry) -> u32 {
    match (g.vertex_format, g.index_format) {
        (6, 57) => 0,
        (6, 53) => 1,
        (16, 53) => 2,
        _ => 3,
    }
}

/// The leaf check's counts, a line a class: leaves of the class checked,
/// as decoded, with the first and third corners swapped, other; skipped
/// (the structure's leaves rotated: header dword 15 bits 24-29), paired
/// (two triangles); per top 3 bits of a packed index header and per
/// geometry flags, as decoded / swapped / other; the first other leaf.
fn leaf_check_said(counts: *const u8) {
    const NAMES: [&str; 4] = ["vertices 6 indices 57", "vertices 6 indices 53", "vertices 16 indices 53", "other formats"];
    for (class, name) in NAMES.iter().enumerate() {
        // SAFETY: inside the counts mapping; the card adds to it.
        let r = |k: usize| unsafe { counts.add(CHECK_AT as usize + class * 512 + k * 4).cast::<u32>().read_volatile() };
        if r(0) == 0 {
            continue;
        }
        let triple = |at: usize| format!("{}/{}/{}", r(at), r(at + 1), r(at + 2));
        let headers: Vec<String> = (0..8).map(|k| format!("{k}: {}", triple(64 + k * 3))).collect();
        let flags: Vec<String> = (0..4).map(|k| format!("{k}: {}", triple(88 + k * 3))).collect();
        let f = |k: usize| f32::from_bits(r(8 + k));
        let first = if r(7) > 0 {
            let w: Vec<String> = (0..12).map(|k| format!("{:.4}", f32::from_bits(r(26 + k)))).collect();
            format!(
                "leaf {} dwords 12-15 {:#x} {:#x} {:#x} {:#x}, vertices {} {} {}, scale {:#x}; decoded ({:.4} {:.4} {:.4}) ({:.4} {:.4} {:.4}) ({:.4} {:.4} {:.4});                  leaf corners {}; indices {:#x}{:08x} vertices {:#x}{:08x}; bounds {:.3} {:.3} {:.3} to {:.3} {:.3} {:.3}",
                r(8), r(9), r(10), r(11), r(12), r(13), r(14), r(15), r(16),
                f(9), f(10), f(11), f(12), f(13), f(14), f(15), f(16), f(17),
                w.join(" "),
                r(39), r(38), r(41), r(40),
                f32::from_bits(r(42)), f32::from_bits(r(43)), f32::from_bits(r(44)),
                f32::from_bits(r(45)), f32::from_bits(r(46)), f32::from_bits(r(47)),
            )
        } else {
            "none".to_owned()
        };
        tracing::info!(
            "leaf check (VICTORY_RT_LEAF_CHECK), {name}: {} leaves, {} as decoded, {} first and third corners swapped, {} other; \
             {} skipped (rotated), {} paired; by packed header bits 29-31 (as decoded/swapped/other) {}; by geometry flags {}; first other: {first}",
            r(0), r(1), r(2), r(3), r(4), r(5), headers.join(", "), flags.join(", "),
        );
    }
}

/// The title had `list` rehydrate the packed structures `(address, _)`:
/// their headers are fetched as a build's are.
pub fn rehydrate(list: usize, structures: &[(u64, u64)]) {
    if !on() {
        return;
    }
    let bottoms: Vec<(u64, u32)> = structures.iter().filter(|s| s.0 != 0).map(|s| (s.0, 0)).collect();
    record_at(list, &bottoms, &[]);
}

/// The title had `list` copy (clone or compact) structure `source` to
/// `dest`: `dest` is a structure of its own whose header is fetched; the
/// source's host copy stands for it meanwhile.
pub fn copy(list: usize, dest: u64, source: u64) {
    if !on() || dest == 0 {
        return;
    }
    {
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(state) = guard.as_mut()
            && let Some(b) = state.blas.get(&source).cloned()
        {
            // What stood for `dest` stays alive for top levels built over it.
            if let Some(old) = state.blas.insert(dest, b) {
                state.retired.push((crate::frame::current(), old));
            }
            state.table_dirty = true;
            COUNTS[ALIASED].fetch_add(1, Relaxed);
        }
    }
    record_at(list, &[(dest, 0)], &[]);
}

/// Records into the host list at the title list's current place, when the
/// list's calls before it have been made on the host list (the title's
/// thread does not wait for that).
fn record_at(list: usize, bottoms: &[(u64, u32)], tops: &[(u64, u32, u64, bool)]) {
    if !headroom_ok() || !pace_ok(!tops.is_empty()) {
        return;
    }
    let (bottoms, tops) = (bottoms.to_vec(), tops.to_vec());
    crate::list::thin::host_call(
        list as crate::object::This,
        Box::new(move |back| {
            record(back, &bottoms, &tops);
            say();
        }),
    );
}

fn record(list: crate::object::This, bottoms: &[(u64, u32)], tops: &[(u64, u32, u64, bool)]) {
    let started = std::time::Instant::now();
    struct Took(std::time::Instant);
    impl Drop for Took {
        fn drop(&mut self) {
            took(REC_NS, self.0);
        }
    }
    let _took = Took(started);
    let Some(hl) = crate::list::host_list(list) else {
        COUNTS[NO_LIST].fetch_add(1, Relaxed);
        return;
    };
    let Some(host) = crate::host::host() else { return };
    let Ok(device) = host.device.cast::<ID3D12Device5>() else { return };
    let Ok(rec) = (&*hl.list).cast::<ID3D12GraphicsCommandList4>() else { return };
    // Title memory as this list's shaders find it.
    let mut title = None;
    let written: Vec<u64> = tops.iter().filter(|t| t.3).map(|t| t.0).collect();
    crate::list::with_state(list, |hl, state| title = state.title_memory(hl, &written));
    let Some((memory, heap, table)) = title else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!("host ray-tracing copies (VICTORY_RT_MIRROR): a builder list without a view heap"));
        COUNTS[NO_LIST].fetch_add(1, Relaxed);
        return;
    };
    let locking = std::time::Instant::now();
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    took(LOCK_NS, locking);
    if guard.is_none() {
        *guard = new_state(&host.device);
    }
    let Some(state) = guard.as_mut() else { return };
    let frame = crate::frame::current();
    // Let go of what no list in flight names any more: past [`KEEP_FRAMES`]
    // (lists the title records later may still name it), and then only once
    // every submission running or queued now has finished
    // ([`crate::host::retire`]). Dropped at the frame count alone, a structure
    // the card was still tracing when it ran behind went under it: a GPU page
    // fault and a device reset in a play session driving through the city
    // (play-20261203-214833, 8 minutes, 27 submissions sent ahead).
    for (_, old) in state.retired.extract_if(.., |(f, _)| frame >= *f + KEEP_FRAMES) {
        crate::host::retire(old);
    }
    for (_, old) in state.retired_tops.extract_if(.., |(f, _)| frame >= *f + KEEP_FRAMES) {
        crate::host::retire(old);
    }
    settle(state, frame);
    take_headers(state);
    // The bytes the host bottom levels hold, each buffer once (copies of the
    // title's structures share their source's until built on their own),
    // counted afresh once a second (counted as they come between); with
    // [`stale_on`] every 100 ms, and room made as often (12-05, a 1.25 GB
    // budget over the city: 1049 MB in the table, 248 MB of it instanced in
    // the last 300 frames, and yet 1,029 builds refused: a second of new
    // builds filled the eighth left before the next look).
    static COUNTED: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if now >= COUNTED.load(Relaxed) + if stale_on() { 100 } else { 1000 } {
        COUNTED.store(now, Relaxed);
        state.live_bytes = live_bytes(state);
        if evict_on() {
            let evicting = std::time::Instant::now();
            evict(state, frame);
            took(EVICT_NS, evicting);
        }
    }
    let asking = std::time::Instant::now();
    let again = if evict_on() { wanted(state, frame) } else { Vec::new() };
    took(EVICT_NS, asking);
    let fetch: Vec<(u64, u32)> = bottoms.iter().copied().chain(again).collect();
    // SAFETY: an open list; the pass's objects and the heap outlive it.
    unsafe {
        rec.SetComputeRootSignature(&state.pass.root);
        rec.SetDescriptorHeaps(&[Some(heap.clone())]);
        rec.SetComputeRootShaderResourceView(1, memory.directory);
        rec.SetComputeRootDescriptorTable(4, table);
    }
    // What the title's builder just recorded is done before we read it.
    uav_barrier(&rec);
    // SAFETY: a live buffer.
    let headers_gpu = unsafe { state.headers.0.GetGPUVirtualAddress() };
    if !fetch.is_empty() {
        // SAFETY: as above.
        unsafe {
            rec.SetPipelineState(&state.pass.header);
            rec.SetComputeRootUnorderedAccessView(2, headers_gpu);
            rec.SetComputeRootUnorderedAccessView(3, headers_gpu);
        }
        for &(dest, flags) in &fetch {
            let slot = state.next_slot;
            state.next_slot = (slot + 1) % HEADER_SLOTS;
            state.seq = state.seq.wrapping_add(1).max(1);
            let seq = state.seq;
            state.pending.retain(|p| p.0 != slot);
            state.pending.push((slot, seq, dest, frame, flags));
            let words = [dest as u32, (dest >> 32) as u32, slot * HEADER_SLOT, seq, 0, 0, 0, 0];
            // SAFETY: as above.
            unsafe {
                rec.SetComputeRoot32BitConstants(0, 8, words.as_ptr().cast(), 0);
                rec.Dispatch(1, 1, 1);
            }
            COUNTS[FETCHED].fetch_add(1, Relaxed);
        }
    }
    if leaf_check_mode() == 2 && !bottoms.is_empty() {
        leaf_check_now(state, &rec, bottoms);
    }
    let building = std::time::Instant::now();
    build_ready(state, &device, &rec, frame, hl);
    took(BUILD_NS, building);
    let compacting = std::time::Instant::now();
    compact(state, &device, &rec, frame, hl);
    defrag(state, &rec, frame, hl);
    took(COMPACT_NS, compacting);
    blank(state, &device, &rec, frame);
    for &(dest, n, descs, live) in tops {
        build_top(state, &device, &rec, dest, n, descs, live, frame, hl);
    }
    uav_barrier(&rec);
    drop(guard);
    crate::list::with_state(list, |_, s| s.external_compute());
}

/// Fresh copies whose list has surely run: into the table, what they replace
/// retired.
fn settle(state: &mut State, frame: u64) {
    let mut i = 0;
    while i < state.fresh.len() {
        if frame < state.fresh[i].0 + SETTLE_FRAMES {
            i += 1;
            continue;
        }
        let (_, dest, blas) = state.fresh.remove(i);
        if let Some(old) = state.blas.insert(dest, blas) {
            state.retired.push((frame, old));
        }
        state.last_used.insert(dest, frame);
        state.table_dirty = true;
    }
}

/// The title built anew at `dest` and no copy of that build will come (refused,
/// out of room, no structure there): the copy of what was there before leaves
/// the table, settled or not, since a top level instancing `dest` would trace
/// that other shape (12-05: with 45 % of the builds refused for room, shadows
/// of shapes not there, the dark patches seen from the plane). An instance
/// of `dest` is then without a host copy, and asked for again ([`wanted`]).
fn drop_stale(state: &mut State, dest: u64, frame: u64) {
    if !stale_on() {
        return;
    }
    let mut gone = 0u64;
    if let Some(old) = state.blas.remove(&dest) {
        state.last_used.remove(&dest);
        state.retired.push((frame, old));
        state.table_dirty = true;
        gone += 1;
    }
    for (_, _, old) in state.fresh.extract_if(.., |f| f.1 == dest) {
        state.retired.push((frame, old));
        gone += 1;
    }
    if gone > 0 {
        COUNTS[STALE].fetch_add(1, Relaxed);
    }
}

/// Frames an instance whose bottom level has no host copy yet keeps the one
/// it had (`VICTORY_RT_KEEP=N`, 1 to 6; off by default): the pass's
/// stand-ins. At most 6: a host bottom level that left the table is let go
/// [`KEEP_FRAMES`] (16) frames later, and a top level is traced up to 8
/// frames after its build. Needs [`evict_on`] (the frame stamps).
fn keep_frames() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("VICTORY_RT_KEEP").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0).min(6);
        if evict_on() { n } else { 0 }
    })
}

/// [`drop_stale`] and the shorter age under pressure ([`EVICT_SOON`]), on
/// unless `VICTORY_RT_STALE=0` (as before 12-05 14:00, for A/Bs).
fn stale_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_STALE").map_or(true, |v| v.trim() != "0"))
}

/// The newest copy of `dest`, settled or not.
fn latest(state: &State, dest: u64) -> Option<Arc<Blas>> {
    state.fresh.iter().rev().find(|f| f.1 == dest).map(|f| f.2.clone()).or_else(|| state.blas.get(&dest).cloned())
}

/// The bytes of the host bottom levels in the table and held for lists in
/// flight, each buffer once.
fn live_bytes(state: &State) -> u64 {
    let mut seen = std::collections::HashSet::with_capacity(state.blas.len() + state.retired.len() + state.fresh.len());
    state
        .blas
        .values()
        .chain(state.fresh.iter().map(|f| &f.2))
        .chain(state.retired.iter().map(|r| &r.1))
        .filter(|b| seen.insert(Arc::as_ptr(b) as usize))
        .map(|b| b.bytes)
        .sum()
}

/// `VICTORY_RT_EVICT=0`: host bottom levels are never let go for room nor made
/// again when a top level instances one without a copy (as before 12-05).
fn evict_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_EVICT").map_or(true, |v| v.trim() != "0"))
}

/// The frames table version `version`'s rows were last instanced in (dword 6,
/// written by the top level passes) into [`State::last_used`].
fn harvest(state: &mut State, version: u32) {
    let rows = state.version_rows[version as usize];
    let at = u64::from(version) * u64::from(TABLE_ROWS) * 32;
    for i in 0..u64::from(rows) {
        // SAFETY: inside the mapping (a version's rows); the card writes dword 6.
        let (lo, hi, stamp) = unsafe {
            let r = state.table.1.add((at + i * 32) as usize).cast::<u32>();
            (r.read_volatile(), r.add(1).read_volatile(), r.add(6).read_volatile())
        };
        if stamp != 0 {
            let e = state.last_used.entry(u64::from(lo) | u64::from(hi) << 32).or_insert(0);
            *e = (*e).max(u64::from(stamp));
        }
    }
}

/// Room for new host bottom levels (12-05: the 3 GB filled in two minutes of
/// driving and every new one was refused after, ~45 % of the instances then
/// without a host copy): once the copies hold more than seven eighths of
/// [`BUDGET`], the ones no top level instanced for [`EVICT_AFTER`] frames go,
/// the longest unused first, until those in the table hold five eighths. They
/// are retired as replaced ones are (let go after [`KEEP_FRAMES`], when no
/// submission in flight names them); a top level that names one again gets it
/// made again ([`wanted`]).
fn evict(state: &mut State, frame: u64) {
    if state.live_bytes <= BUDGET() / 8 * 7 {
        return;
    }
    for v in 0..TABLE_VERSIONS {
        harvest(state, v);
    }
    let fresh: std::collections::HashSet<u64> = state.fresh.iter().map(|f| f.1).collect();
    {
        let (mut soon, mut after) = (0u64, 0u64);
        let mut seen = std::collections::HashSet::with_capacity(state.blas.len());
        for (d, b) in &state.blas {
            if !seen.insert(Arc::as_ptr(b) as usize) {
                continue;
            }
            let used = state.last_used.get(d).copied().unwrap_or(0);
            if frame < used + EVICT_SOON {
                soon += b.bytes;
            }
            if frame < used + EVICT_AFTER {
                after += b.bytes;
            }
        }
        COUNTS[SET_SOON].store(soon >> 20, Relaxed);
        COUNTS[SET_AFTER].store(after >> 20, Relaxed);
    }
    let mut unused: Vec<(u64, u64)> = state
        .blas
        .keys()
        .filter(|d| !fresh.contains(d))
        .map(|&d| (state.last_used.get(&d).copied().unwrap_or(0), d))
        .filter(|&(used, _)| frame >= used + if stale_on() { EVICT_SOON } else { EVICT_AFTER })
        .collect();
    unused.sort_unstable();
    // Console addresses per copy: a copy shared with another address (the
    // title's copies) frees nothing until the last one goes.
    let mut names: HashMap<usize, u32> = HashMap::with_capacity(state.blas.len());
    let mut held = 0u64;
    for b in state.blas.values() {
        let n = names.entry(Arc::as_ptr(b) as usize).or_insert(0);
        if *n == 0 {
            held += b.bytes;
        }
        *n += 1;
    }
    let mut gone = 0u64;
    let mut soon = 0u64;
    for (used, dest) in unused {
        // The longest unused first: down to five eighths with those unused for
        // EVICT_AFTER frames, to six eighths with the ones unused for less.
        let long = frame >= used + EVICT_AFTER;
        if held <= BUDGET() / 8 * if long { 5 } else { 6 } {
            break;
        }
        let Some(b) = state.blas.remove(&dest) else { continue };
        state.last_used.remove(&dest);
        // Instanced again, it is asked for at once (not after WANTED_AGAIN).
        state.asked_again.remove(&dest);
        if !long {
            soon += 1;
        }
        if let Some(n) = names.get_mut(&(Arc::as_ptr(&b) as usize)) {
            *n -= 1;
            if *n == 0 {
                held = held.saturating_sub(b.bytes);
            }
        }
        state.retired.push((frame, b));
        gone += 1;
    }
    if gone > 0 {
        state.table_dirty = true;
        COUNTS[EVICTED].fetch_add(gone, Relaxed);
        COUNTS[EVICTED_SOON].fetch_add(soon, Relaxed);
    }
}

/// Console addresses the top levels instanced without a host copy since the
/// last look, made again as after the title's own build (a header fetch: what
/// is no structure there any more is left), each at most every
/// [`WANTED_AGAIN`] frames and [`WANTED_PER_LIST`] in one list.
fn wanted(state: &mut State, frame: u64) -> Vec<(u64, u32)> {
    // SAFETY: inside the mapping; the card adds to the count.
    let written = unsafe { state.wanted.1.cast::<u32>().read_volatile() };
    let n = written.wrapping_sub(state.wanted_read).min(WANTED_SLOTS);
    let start = written.wrapping_sub(n);
    state.wanted_read = written;
    if state.asked_again.len() > 1 << 16 {
        state.asked_again.retain(|_, f| frame < *f + WANTED_AGAIN);
    }
    let mut seen = std::collections::HashSet::new();
    // Addresses fetched, ready or built and not settled: made once, at the
    // first address that gets this far (was three scans per address).
    let mut busy: Option<std::collections::HashSet<u64>> = None;
    let mut out: Vec<(u64, u32)> = Vec::new();
    for i in 0..n {
        let k = start.wrapping_add(i) % WANTED_SLOTS;
        // SAFETY: inside the mapping (slot k of the ring).
        let dest = unsafe {
            let q = state.wanted.1.add(8 + k as usize * 8).cast::<u32>();
            u64::from(q.read_volatile()) | u64::from(q.add(1).read_volatile()) << 32
        };
        if dest == 0 || !seen.insert(dest) || state.blas.contains_key(&dest) {
            continue;
        }
        if state.asked_again.get(&dest).is_some_and(|&f| frame < f + WANTED_AGAIN) {
            continue;
        }
        let on_way = busy.get_or_insert_with(|| {
            state
                .pending
                .iter()
                .map(|p| p.2)
                .chain(state.ready.iter().map(|r| r.0))
                .chain(state.fresh.iter().map(|f| f.1))
                .collect()
        });
        if on_way.contains(&dest) {
            continue;
        }
        state.asked_again.insert(dest, frame);
        out.push((dest, 0));
        if out.len() >= WANTED_PER_LIST {
            break;
        }
    }
    COUNTS[AGAIN].fetch_add(out.len() as u64, Relaxed);
    out
}

/// Headers that came back go to [`State::ready`].
fn take_headers(state: &mut State) {
    let base = state.headers.1;
    let mut i = 0;
    while i < state.pending.len() {
        let (slot, seq, dest, _, flags) = state.pending[i];
        // SAFETY: inside the mapping; the card writes it, we only read.
        let (words, got) = unsafe {
            let at = base.add((slot * HEADER_SLOT) as usize).cast::<u32>();
            let mut w = [0u32; 16];
            for (k, v) in w.iter_mut().enumerate() {
                *v = at.add(k).read_volatile();
            }
            (w, at.add(16).read_volatile())
        };
        if got == seq {
            state.pending.swap_remove(i);
            state.ready.retain(|r| r.0 != dest);
            state.ready.push((dest, words, flags));
        } else {
            i += 1;
        }
    }
    let frame = crate::frame::current();
    state.pending.retain(|p| frame < p.3 + 64);
}

/// A bottom level to build or refit in this list.
struct Job {
    dest: u64,
    gpu: u64,
    buffer: ID3D12Resource,
    range: Option<arena::Range>,
    bytes: u64,
    scratch: u64,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    refit: bool,
    leaves: u32,
    to_elements: u32,
    updatable: bool,
}

/// Host copies of the bottom levels whose headers came back, as many as the
/// input ring takes this frame: every leaf pass first, then every build,
/// with one barrier and one transition of the input ring between (not one
/// each per structure).
fn build_ready(state: &mut State, device: &ID3D12Device5, rec: &ID3D12GraphicsCommandList4, frame: u64, hl: &crate::host::HostList) {
    if state.ready.is_empty() {
        return;
    }
    if state.input_frame.1 != frame {
        state.input_frame = (0, frame);
    }
    let ready = std::mem::take(&mut state.ready);
    let mut later = Vec::new();
    // The geometry descriptions the builds point at: allocated once, never moved.
    let mut geometries: Vec<[D3D12_RAYTRACING_GEOMETRY_DESC; 2]> = Vec::with_capacity(ready.len());
    let mut jobs: Vec<Job> = Vec::with_capacity(ready.len());
    // Scratch taken in this batch: builds without barriers between them
    // must not share scratch, so a batch takes at most half the ring.
    let mut scratch_batch = 0u64;
    // SAFETY: a live buffer.
    let counts_gpu = unsafe { state.counts.0.GetGPUVirtualAddress() };
    for (dest, w, build_flags) in ready {
        let (flags, leaves, to_elements) = (w[0], w[3], w[13]);
        let structure = flags & 0xffff == 6 && flags & (1 << 31) != 0 && flags & (1 << 24) == 0;
        if !structure || leaves == 0 || leaves > MOST_LEAVES {
            COUNTS[NOT_A_STRUCTURE].fetch_add(1, Relaxed);
            if build_flags & 0x20 == 0 {
                drop_stale(state, dest, frame);
            }
            continue;
        }
        let geometry = u64::from(leaves) * 72;
        let input_bytes = geometry * 2;
        if state.input_frame.0 + input_bytes > INPUT / 3 || jobs.len() == geometries.capacity() {
            later.push((dest, w, build_flags));
            COUNTS[DEFERRED].fetch_add(1, Relaxed);
            continue;
        }
        // A structure the title may update is made so ours may be too, and an
        // update of one whose leaves stayed where they were is one of ours.
        // Only what the title never updates is compacted (a refit in place of
        // a compacted copy lost the device, 12-03).
        let updatable = build_flags & 1 != 0;
        let existing = latest(state, dest);
        let refit = build_flags & 0x20 != 0
            && existing.as_ref().is_some_and(|b| b.updatable && b.leaves == leaves && b.to_elements == to_elements);
        let mut flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        if updatable {
            flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
        } else {
            flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION;
        }
        if refit {
            flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        }
        let Some(input) = state.input.take(input_bytes) else { continue };
        let pair = [0u64, geometry].map(|off| D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: if off == 0 { D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE } else { D3D12_RAYTRACING_GEOMETRY_FLAG_NONE },
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: DXGI_FORMAT_UNKNOWN,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: 0,
                    VertexCount: leaves * 6,
                    IndexBuffer: 0,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: input + off, StrideInBytes: 12 },
                },
            },
        });
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: flags,
            NumDescs: 2,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: pair.as_ptr() },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid inputs and an out pointer.
        unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let bytes = info.ResultDataMaxSizeInBytes;
        if bytes == 0 {
            COUNTS[REFUSED].fetch_add(1, Relaxed);
            if !refit {
                drop_stale(state, dest, frame);
            }
            continue;
        }
        let old = existing.as_ref().map_or(0, |b| b.bytes);
        if !refit && state.live_bytes + bytes > BUDGET() + old {
            COUNTS[NO_MEMORY].fetch_add(1, Relaxed);
            drop_stale(state, dest, frame);
            continue;
        }
        let scratch_bytes = (if refit { info.UpdateScratchDataSizeInBytes } else { info.ScratchDataSizeInBytes }).next_multiple_of(256);
        if scratch_batch + scratch_bytes > SCRATCH / 2 {
            later.push((dest, w, build_flags));
            COUNTS[DEFERRED].fetch_add(1, Relaxed);
            continue;
        }
        let Some(scratch) = state.scratch.take(scratch_bytes) else { continue };
        scratch_batch += scratch_bytes;
        let made = match (&existing, refit) {
            (Some(b), true) => Some((b.buffer.clone(), b.gpu, b.bytes, None)),
            _ if arena_on() => {
                let pool = if updatable { arena::STAYING } else { arena::BUILT };
                arena::take(device, bytes, pool).map(|(buffer, gpu, range)| (buffer, gpu, bytes, Some(range)))
            }
            _ => committed(device, bytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE).map(|buffer| {
                crate::host::name(&buffer, || format!("host ray-tracing copies: bottom level {dest:#x}"));
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                (buffer, gpu, bytes, None)
            }),
        };
        let Some((buffer, gpu, bytes, range)) = made else {
            COUNTS[NO_MEMORY].fetch_add(1, Relaxed);
            if !refit {
                drop_stale(state, dest, frame);
            }
            continue;
        };
        state.input_frame.0 += input_bytes;
        let words = [dest as u32, (dest >> 32) as u32, leaves, to_elements, geometry as u32, 0, 0, 0];
        // SAFETY: an open list; the pass and buffers outlive it.
        unsafe {
            if jobs.is_empty() {
                rec.SetPipelineState(&state.pass.leaves);
            }
            rec.SetComputeRootUnorderedAccessView(2, input);
            rec.SetComputeRootUnorderedAccessView(3, counts_gpu);
            rec.SetComputeRoot32BitConstants(0, 8, words.as_ptr().cast(), 0);
            rec.Dispatch(leaves.div_ceil(64), 1, 1);
        }
        geometries.push(pair);
        jobs.push(Job { dest, gpu, buffer, range, bytes, scratch, flags, refit, leaves, to_elements, updatable });
    }
    state.ready.extend(later);
    if jobs.is_empty() {
        return;
    }
    // Every leaf pass done, the ring read as build input.
    uav_barrier(rec);
    transition(rec, &state.input.buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    for (job, pair) in jobs.iter().zip(&geometries) {
        let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: job.gpu,
            Inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: job.flags,
                NumDescs: 2,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: pair.as_ptr() },
            },
            SourceAccelerationStructureData: if job.refit { job.gpu } else { 0 },
            ScratchAccelerationStructureData: job.scratch,
        };
        // SAFETY: an open list; inputs, scratch and destination are live.
        unsafe { rec.BuildRaytracingAccelerationStructure(&build, None) };
        // (Alive at least until the list has run: its build writes it.)
        hl.keep(&job.buffer);
    }
    transition(rec, &state.input.buffer, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    uav_barrier(rec);
    if leaf_check_mode() == 1 {
        let mut check = CHECK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = check.as_mut() {
            // SAFETY: an open list; the pass and the counts outlive it.
            unsafe {
                rec.SetPipelineState(&state.pass.leaf_check);
                rec.SetComputeRootUnorderedAccessView(2, counts_gpu);
                rec.SetComputeRootUnorderedAccessView(3, counts_gpu);
            }
            for job in jobs.iter().filter(|j| !j.refit) {
                let Some(gs) = map.remove(&job.dest) else { continue };
                for (k, g) in gs.iter().enumerate() {
                    let words: [u32; 16] = [
                        job.dest as u32,
                        (job.dest >> 32) as u32,
                        job.leaves,
                        job.to_elements,
                        CHECK_AT + check_class(g) * 512,
                        g.index_format,
                        g.vertex_format,
                        g.vertex_stride as u32,
                        g.index_buffer as u32,
                        (g.index_buffer >> 32) as u32,
                        g.vertex_start as u32,
                        (g.vertex_start >> 32) as u32,
                        g.transform as u32,
                        (g.transform >> 32) as u32,
                        k as u32,
                        g.flags,
                    ];
                    // SAFETY: as above.
                    unsafe {
                        rec.SetComputeRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
                        rec.Dispatch(job.leaves.div_ceil(64), 1, 1);
                    }
                }
            }
        }
    }
    for job in jobs {
        COUNTS[LEAVES].fetch_add(u64::from(job.leaves), Relaxed);
        if job.refit {
            COUNTS[REFITTED].fetch_add(1, Relaxed);
            continue;
        }
        let blas = Arc::new(Blas {
            buffer: job.buffer,
            gpu: job.gpu,
            bytes: job.bytes,
            to_elements: job.to_elements,
            leaves: job.leaves,
            updatable: job.updatable,
            range: job.range,
        });
        // Its compacted size, for a smaller copy a few frames on.
        if !job.updatable {
            let slot = state.next_size;
            state.next_size = (slot + 1) % SIZE_SLOTS;
            state.compacting.retain(|c| c.0 != slot);
            // SAFETY: inside the mapping; the card writes it after this.
            unsafe { state.sizes.1.add(slot as usize * 8).cast::<u64>().write_volatile(0) };
            let post = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: state.sizes.2 + u64::from(slot) * 8,
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            };
            // SAFETY: an open list; the structure and the slot are live.
            unsafe { rec.EmitRaytracingAccelerationStructurePostbuildInfo(&post, &[job.gpu]) };
            state.compacting.push((slot, job.dest, blas.clone(), frame));
        }
        // Named by top levels once its build has surely run (`settle`).
        state.fresh.push((frame, job.dest, blas));
        state.live_bytes += job.bytes;
        COUNTS[BUILT].fetch_add(1, Relaxed);
    }
    // SAFETY: as above.
    unsafe { rec.SetPipelineState(&state.pass.header) };
}

/// Bottom levels whose compacted size came back: copied into a buffer of
/// that size, which takes their place.
fn compact(state: &mut State, device: &ID3D12Device5, rec: &ID3D12GraphicsCommandList4, frame: u64, hl: &crate::host::HostList) {
    let mut i = 0;
    let mut done = 0;
    while i < state.compacting.len() && done < 64 {
        let (slot, dest, ref built, at) = state.compacting[i];
        if frame < at + COMPACT_AFTER {
            i += 1;
            continue;
        }
        let built = built.clone();
        state.compacting.swap_remove(i);
        // Rebuilt or let go meanwhile: nothing to do.
        if !latest(state, dest).is_some_and(|b| Arc::ptr_eq(&b, &built)) {
            continue;
        }
        // SAFETY: inside the mapping; written by the card by now.
        let size = unsafe { state.sizes.1.add(slot as usize * 8).cast::<u64>().read_volatile() };
        if size == 0 || size >= built.bytes {
            continue;
        }
        let (buffer, gpu, range) = if arena_on() {
            let Some((buffer, gpu, range)) = arena::take(device, size, arena::STAYING) else { continue };
            (buffer, gpu, Some(range))
        } else {
            let Some(buffer) = committed(device, size, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE) else { continue };
            crate::host::name(&buffer, || format!("host ray-tracing copies: bottom level {dest:#x}, compacted"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            (buffer, gpu, None)
        };
        // SAFETY: an open list; both structures live.
        unsafe { rec.CopyRaytracingAccelerationStructure(gpu, built.gpu, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT) };
        // Both alive at least until the list has run (12-03: a compacted copy
        // let go before its copy ran faulted the card).
        hl.keep(&buffer);
        hl.keep(&built.buffer);
        let small = Arc::new(Blas {
            buffer,
            gpu,
            bytes: size,
            to_elements: built.to_elements,
            leaves: built.leaves,
            updatable: built.updatable,
            range,
        });
        // Named once its copy has surely run; the built one stands meanwhile.
        state.fresh.push((frame, dest, small));
        state.live_bytes = state.live_bytes.saturating_sub(built.bytes) + size;
        COUNTS[COMPACTED].fetch_add(1, Relaxed);
        COUNTS[SAVED].fetch_add(built.bytes - size, Relaxed);
        done += 1;
    }
    if done > 0 {
        uav_barrier(rec);
    }
}

/// `VICTORY_RT_DEFRAG=0`: no moving of bottom levels out of sparse arena
/// buffers (before 12-05 16:00, for A/Bs).
fn defrag_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_DEFRAG").map_or(true, |v| v.trim() != "0"))
}

/// The arena's sparse buffers emptied. A buffer is given back only once
/// nothing is in it, and a few long-lived structures kept many alive: the
/// user's drive of 12-05 15:32 held 6.6 GB of buffers for 2.7-3.5 GB of
/// structures, the card past its budget, textures squeezed to 2 GB, 10 GB in
/// the shared memory and the RAM full (7-8 fps). With the buffers holding an
/// eighth and 128 MB past what is in them, every other frame the structures
/// of the emptiest buffers (at most 64 MB of them) are copied (clone) into
/// room in fuller ones of the staying pool and take their place as
/// compaction's copies do: named once the copy has surely run, the old range
/// given back after that; the emptied buffer is let go.
fn defrag(state: &mut State, rec: &ID3D12GraphicsCommandList4, frame: u64, hl: &crate::host::HostList) {
    if !arena_on() || !defrag_on() || frame % 2 != 0 {
        return;
    }
    if arena::slack() < arena::USED.load(Relaxed) / 8 + (128 << 20) {
        return;
    }
    state.defrag_skip.retain(|_, until| frame < *until);
    let mut budget: u64 = 64 << 20;
    let mut moved = 0u64;
    // (At most 4 buffers a call: each looks through the whole table.)
    let mut buffers = 0;
    for pool in [arena::STAYING, arena::BUILT] {
        while budget > 0 && buffers < 4 {
            buffers += 1;
            let skip: Vec<usize> = state.defrag_skip.keys().filter(|k| k.0 == pool).map(|k| k.1).collect();
            let Some(chunk) = arena::sparsest(pool, &skip) else { break };
            let movers: Vec<(u64, Arc<Blas>)> = state
                .blas
                .iter()
                .filter(|(_, b)| b.range.as_ref().is_some_and(|r| r.place() == (pool, chunk)))
                .map(|(&d, b)| (d, b.clone()))
                .collect();
            // Left until its moves are named (or a while, when a structure
            // in it found no room elsewhere).
            let mut until = frame + SETTLE_FRAMES + 2;
            for (dest, old) in movers {
                if budget < old.bytes {
                    break;
                }
                // A newer copy on its way (built, compacted or moved): that
                // one takes the place; one waiting for its compacted size is
                // copied smaller soon.
                if !latest(state, dest).is_some_and(|b| Arc::ptr_eq(&b, &old)) || state.compacting.iter().any(|c| Arc::ptr_eq(&c.2, &old)) {
                    continue;
                }
                let avoid = (pool == arena::STAYING).then_some(chunk);
                let Some((buffer, gpu, range)) = arena::take_room(old.bytes, arena::STAYING, avoid) else {
                    until = frame + 300;
                    continue;
                };
                // SAFETY: an open list; both structures live.
                unsafe { rec.CopyRaytracingAccelerationStructure(gpu, old.gpu, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE) };
                // Both alive at least until the list has run.
                hl.keep(&buffer);
                hl.keep(&old.buffer);
                let copy = Arc::new(Blas {
                    buffer,
                    gpu,
                    bytes: old.bytes,
                    to_elements: old.to_elements,
                    leaves: old.leaves,
                    updatable: old.updatable,
                    range: Some(range),
                });
                state.fresh.push((frame, dest, copy));
                budget -= old.bytes;
                moved += 1;
                COUNTS[MOVED].fetch_add(1, Relaxed);
                COUNTS[MOVED_BYTES].fetch_add(old.bytes, Relaxed);
            }
            state.defrag_skip.insert((pool, chunk), until);
        }
    }
    if moved > 0 {
        uav_barrier(rec);
    }
}

/// The table of bottom levels the instances pass reads: a new version when
/// it changed. Its byte in [`State::table`] and its rows.
fn table(state: &mut State) -> (u64, u32) {
    let rows = state.blas.len().min(TABLE_ROWS as usize) as u32;
    let version_bytes = u64::from(TABLE_ROWS) * 32;
    if state.table_dirty {
        state.table_version = (state.table_version + 1) % TABLE_VERSIONS;
        harvest(state, state.table_version);
        state.version_rows[state.table_version as usize] = rows;
        let at = u64::from(state.table_version) * version_bytes;
        // SAFETY: inside the mapping; the card reads versions in turn and
        // this one was last used TABLE_VERSIONS tables ago.
        unsafe {
            let row = state.table.1.add(at as usize).cast::<u32>();
            for (i, (&console, b)) in state.blas.iter().take(rows as usize).enumerate() {
                let r = row.add(i * 8);
                for (k, v) in [console as u32, (console >> 32) as u32, b.gpu as u32, (b.gpu >> 32) as u32, b.to_elements, b.leaves, 0, 0]
                    .into_iter()
                    .enumerate()
                {
                    r.add(k).write(v);
                }
            }
        }
        state.table_dirty = false;
    }
    (u64::from(state.table_version) * version_bytes, rows)
}

/// The empty top level, built once: what a shader that may trace is bound
/// to when there is no top level for it.
fn blank(state: &mut State, device: &ID3D12Device5, rec: &ID3D12GraphicsCommandList4, frame: u64) {
    if let Some((b, from)) = &state.blank {
        if frame >= *from {
            // SAFETY: a live buffer.
            BLANK.store(unsafe { b.GetGPUVirtualAddress() }, Relaxed);
        }
        return;
    }
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE,
        NumDescs: 0,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: 0 },
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: valid inputs and an out pointer.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
    let (Some(b), Some(scratch)) = (
        committed(device, info.ResultDataMaxSizeInBytes.max(256), D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE),
        state.scratch.take(info.ScratchDataSizeInBytes.max(256)),
    ) else {
        return;
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { b.GetGPUVirtualAddress() };
    let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: gpu,
        Inputs: inputs,
        SourceAccelerationStructureData: 0,
        ScratchAccelerationStructureData: scratch,
    };
    // SAFETY: an open list; live buffers.
    unsafe { rec.BuildRaytracingAccelerationStructure(&build, None) };
    uav_barrier(rec);
    state.blank = Some((b, frame + SETTLE_FRAMES));
}

/// The host copy of top level `dest`, of `n` instances.
fn build_top(
    state: &mut State,
    device: &ID3D12Device5,
    rec: &ID3D12GraphicsCommandList4,
    dest: u64,
    n: u32,
    title_descs: u64,
    live: bool,
    frame: u64,
    hl: &crate::host::HostList,
) {
    if n == 0 || n > 1 << 22 {
        return;
    }
    let (table_at, rows) = table(state);
    let inputs_for = |descs: u64| D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        NumDescs: n,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: descs },
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: valid inputs and an out pointer.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs_for(0), &mut info) };
    if info.ResultDataMaxSizeInBytes == 0 {
        COUNTS[REFUSED].fetch_add(1, Relaxed);
        return;
    }
    let fits = state.tlas.get(&dest).is_some_and(|t| t.capacity >= n && t.structure_bytes >= info.ResultDataMaxSizeInBytes);
    if !fits {
        let capacity = n.next_power_of_two().max(1024);
        let Some(descs) = committed(device, u64::from(capacity) * 64, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) else { return };
        let bytes = info.ResultDataMaxSizeInBytes.next_power_of_two();
        let Some(structure) = committed(device, bytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE) else { return };
        crate::host::name(&structure, || format!("host ray-tracing copies: top level {dest:#x}"));
        // SAFETY: live buffers.
        let (descs_gpu, gpu) = unsafe { (descs.GetGPUVirtualAddress(), structure.GetGPUVirtualAddress()) };
        let t = Tlas { descs, descs_gpu, capacity, structure, structure_bytes: bytes, gpu, first: frame, last: frame, count: n };
        if let Some(old) = state.tlas.insert(dest, t) {
            hl.keep(&old.structure);
            hl.keep(&old.descs);
            state.retired_tops.push((frame, old));
        }
    }
    let Some(scratch) = state.scratch.take(info.ScratchDataSizeInBytes) else { return };
    // SAFETY: a live buffer.
    let table_gpu = unsafe { state.table.0.GetGPUVirtualAddress() } + table_at;
    let Some(t) = state.tlas.get_mut(&dest) else { return };
    t.last = frame;
    t.count = n;
    let words = [
        dest as u32,
        (dest >> 32) as u32,
        n,
        rows,
        (u64::from(TABLE_ROWS) * 32 * u64::from(TABLE_VERSIONS) - table_at) as u32,
        title_descs as u32,
        (title_descs >> 32) as u32,
        u32::from(top_compare() && title_descs != 0 && !live)
            | (if !live && title_descs != 0 && split("VICTORY_RT_TOP_DESCS") { 2 } else { 0 })
            | (if twins_late() { 4 } else { 0 }),
        if evict_on() { (frame as u32).max(1) } else { 0 },
        if evict_on() { WANTED_SLOTS } else { 0 },
        keep_frames(),
        0,
        KEEP_SLOTS,
        KEEP_AT as u32,
    ];
    if live {
        COUNTS[LIVE_TOPS].fetch_add(1, Relaxed);
    }
    // The title's instance descriptions, read by the pass: brought up to
    // date with this list (the title writes them from the processor; the
    // builder's own dispatch brought them up before, ab28 read zeros live).
    if title_descs != 0 && (live || top_compare() || words[7] & 2 != 0) {
        crate::memory::ready_range(hl, title_descs, u64::from(n) * 64);
        let (mut a, end) = (title_descs, title_descs + u64::from(n) * 64);
        while a < end {
            let Some(shadow) = crate::shadow::find(a, 1) else { break };
            let len = shadow.left(a).min(end - a);
            if len == 0 {
                break;
            }
            shadow.refresh(hl, a, len);
            a += len;
        }
    }
    // SAFETY: an open list; the pass and buffers outlive it.
    unsafe {
        rec.SetPipelineState(if live { &state.pass.top_live } else { &state.pass.instances });
        rec.SetComputeRootUnorderedAccessView(2, t.descs_gpu);
        rec.SetComputeRootUnorderedAccessView(3, table_gpu);
        rec.SetComputeRootUnorderedAccessView(5, state.wanted.2);
        rec.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        rec.Dispatch(n.div_ceil(64), 1, 1);
    }
    uav_barrier(rec);
    if twins() && n <= TWIN_SLOTS / 2 {
        // SAFETY: live buffers.
        let counts_gpu = unsafe { state.counts.0.GetGPUVirtualAddress() } + TWINS_AT;
        let words = [dest as u32, (dest >> 32) as u32, n, TWIN_SLOTS, 0, u32::from(live), 0, 0];
        // SAFETY: an open list; the passes and buffers outlive it.
        unsafe {
            rec.SetComputeRootUnorderedAccessView(2, t.descs_gpu);
            rec.SetComputeRootUnorderedAccessView(3, state.twin_slots.1);
            rec.SetComputeRootUnorderedAccessView(5, counts_gpu);
            rec.SetComputeRoot32BitConstants(0, 8, words.as_ptr().cast(), 0);
            // Clear, mark, prune; clear again, the split nodes' two passes
            // (over every node a top level may hold, past the count too).
            for (k, groups) in [(0, TWIN_SLOTS / 64), (1, n.div_ceil(64)), (2, n.div_ceil(64)), (0, TWIN_SLOTS / 64), (3, n.div_ceil(64)), (4, TWIN_SLOTS / 64)] {
                rec.SetPipelineState(&state.pass.twins[k]);
                rec.Dispatch(groups, 1, 1);
                uav_barrier(rec);
            }
        }
        hl.keep(&state.twin_slots.0);
    }
    transition(rec, &t.descs, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: t.gpu,
        Inputs: inputs_for(t.descs_gpu),
        SourceAccelerationStructureData: 0,
        ScratchAccelerationStructureData: scratch,
    };
    // SAFETY: an open list; inputs, scratch and destination are live.
    unsafe { rec.BuildRaytracingAccelerationStructure(&build, None) };
    hl.keep(&t.structure);
    hl.keep(&t.descs);
    transition(rec, &t.descs, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    uav_barrier(rec);
    COUNTS[TOPS].fetch_add(1, Relaxed);
    COUNTS[INSTANCES].fetch_add(u64::from(n), Relaxed);
}

/// Whether twin instances (one bottom level, one transform) are told apart
/// as the console's walk does (`VICTORY_RT_DEDUPE=1`; the earlier loses the
/// mask bits of the latest: the twins passes after the instances). With the
/// diagnostics build, `VICTORY_AB=<s>,VICTORY_RT_DEDUPE` in phases.
pub fn twins() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_RT_DEDUPE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_DEDUPE").is_some_and(|v| v == "1"))
}

/// Whether the host's instance descriptions go in reverse order
/// (`VICTORY_RT_TWINS_LATE=1`), so that of twin instances DXR keeps the later
/// node as the console's walk does (see the instances pass). With the
/// diagnostics build, `VICTORY_AB=<s>,VICTORY_RT_TWINS_LATE` in phases.
pub fn twins_late() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_RT_TWINS_LATE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_TWINS_LATE").is_some_and(|v| v == "1"))
}

/// Whether the host alone builds top levels (A3.1; on with the native walks,
/// `VICTORY_RT_TOP_LIVE=0` off):
/// the title's builder is not given those of at least [`LIVE_LEAST`]
/// instances (nor ones whose sizes the title asks for); [`top_live`] (the
/// pass) writes what the title's programs read of them into title memory.
/// With the native walks on and not checked (their check walks the
/// console's structures); off with the host copies (the bail-outs). With the
/// diagnostics build, `VICTORY_AB=<s>,VICTORY_RT_TOP_LIVE` turns it off and on
/// in phases (the title refits no top levels: each build stands alone).
pub fn top_live() -> bool {
    #[cfg(feature = "diagnostics")]
    if crate::ab::pick("VICTORY_RT_TOP_LIVE") == Some(false) || crate::ab::pick("VICTORY_RT_NATIVE_SKIP") == Some(true) {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var_os("VICTORY_RT_TOP_LIVE"), Some(v) if v == "0")
            && victory_shader::emit::rt_native()
            && !victory_shader::emit::rt_native_verify()
    }) && on()
}

/// Diagnostics: whether program `hash` (16 hex digits) is told no mirror now, so its walks are the console's
/// (`VICTORY_AB=<s>,VICTORY_RT_NATIVE_SKIP` with `VICTORY_RT_NATIVE_SKIP_LIST=<hash prefix>,...`; in those phases the
/// top levels are the title's builder's too, [`top_live`]): which program's native walks change the picture.
pub(crate) fn native_skip(hash: &str) -> bool {
    #[cfg(feature = "diagnostics")]
    if crate::ab::pick("VICTORY_RT_NATIVE_SKIP") == Some(true) {
        static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        let list = LIST.get_or_init(|| {
            std::env::var("VICTORY_RT_NATIVE_SKIP_LIST")
                .unwrap_or_default()
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect()
        });
        return list.iter().any(|p| hash.starts_with(p.as_str()));
    }
    let _ = hash;
    false
}

/// Whether top level `dest` may be built live: a native walk traces its host
/// copy now (one of [`scenes`]: settled, of the most instances). Others the
/// title's builder builds, so no walk falls back to the console's walk of a
/// live one.
pub fn top_ready(dest: u64) -> bool {
    scenes().iter().flatten().any(|s| s.0 == dest)
}

/// Top levels of fewer instances stay the title's builder's: its layout of a
/// small one may leave no room for the live one's (header, a box, the nodes).
pub const LIVE_LEAST: u32 = 16;

/// The ceiling of A3.2 (diagnostics, `VICTORY_AB=<s>,VICTORY_RT_SKIP_REFITS`):
/// a bottom level's refit (`flags` with `PERFORM_UPDATE`) whose structure has
/// a host copy is given to neither builder, so both keep the old one (moving
/// things stand still in the rays). Measures what the console's builder and
/// the host's refits cost a frame; never a mode to play in.
pub fn skip_refit(dest: u64, flags: u32) -> bool {
    #[cfg(feature = "diagnostics")]
    if flags & 0x20 != 0 && dest != 0 && crate::ab::pick("VICTORY_RT_SKIP_REFITS") == Some(true) {
        let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        return guard.as_ref().is_some_and(|s| s.blas.contains_key(&dest));
    }
    let _ = (dest, flags);
    false
}

/// A switch of the description check (`VICTORY_RT_TOP_DESCS=1`, with the
/// title's builder on: host descriptions made as the live pass makes them,
/// counted where they differ from the nodes'); with the diagnostics build
/// also `VICTORY_AB=<s>,<switch>`.
fn split(switch: &str) -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick(switch) {
        return on;
    }
    std::env::var_os(switch).is_some_and(|v| v == "1")
}

/// Whether the instance pass checks the console's nodes against the ones
/// predicted from the title's descriptions (`VICTORY_RT_TOP_COMPARE=1`).
fn top_compare() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_TOP_COMPARE").is_some_and(|v| v == "1"))
}

/// The empty top level's GPU address, once built and run.
static BLANK: AtomicU64 = AtomicU64::new(0);

/// The empty top level, once built and run.
pub(crate) fn blank_gpu() -> Option<u64> {
    let gpu = BLANK.load(Relaxed);
    (gpu != 0).then_some(gpu)
}

/// Up to four host top levels a native walk may trace (built within the
/// last frames, their first build surely run), most instances first: the
/// title's address and the host copy's.
pub(crate) fn scenes() -> [Option<(u64, u64)>; 4] {
    if OFF.load(Relaxed) {
        return [None; 4];
    }
    let frame = crate::frame::current();
    let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_ref() else { return [None; 4] };
    let mut lately: Vec<(u64, u64, u32)> = state
        .tlas
        .iter()
        .filter(|(_, t)| frame >= t.first + SETTLE_FRAMES && t.last + 8 >= frame)
        .map(|(&dest, t)| (dest, t.gpu, t.count))
        .collect();
    lately.sort_by(|a, b| b.2.cmp(&a.2));
    std::array::from_fn(|k| lately.get(k).map(|t| (t.0, t.1)))
}

/// The counts the native walks may write (`SLOT_RT_COUNTS`): 64 bytes into
/// the counts buffer.
pub(crate) fn counts_gpu() -> Option<u64> {
    let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: a live buffer.
    guard.as_ref().map(|s| unsafe { s.counts.0.GetGPUVirtualAddress() } + 64)
}

fn say() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now < last + 5_000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    if leaf_check_on() {
        let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = guard.as_ref() {
            leaf_check_said(s.counts.1);
        }
    }
    if twins() {
        let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = guard.as_ref() {
            // SAFETY: inside the mapping; the card adds to it.
            let w: [u32; 149] = unsafe {
                let p = s.counts.1.add(TWINS_AT as usize).cast::<u32>();
                std::array::from_fn(|k| p.add(k).read_volatile())
            };
            let rows = |k: usize| w[k..k + 12].iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>();
            // The check's other-instance hits with both nodes (twins_prune, from byte 4096).
            // SAFETY: inside the mapping (4096 + 3008 bytes past TWINS_AT, under COUNTS_BYTES).
            let d: [u32; 752] = unsafe {
                let p = s.counts.1.add(TWINS_AT as usize + 4096).cast::<u32>();
                std::array::from_fn(|k| p.add(k).read_volatile())
            };
            // The split nodes (twins_split_check, from byte 6400).
            let pair = |n: usize| {
                let b = 616 + 68 * n;
                format!(
                    "node {} (of {}) against {} for description {}: {:x?} against {:x?}",
                    d[b + 64],
                    d[b + 67],
                    d[b + 65],
                    d[b + 66],
                    &d[b..b + 32],
                    &d[b + 32..b + 64]
                )
            };
            tracing::info!(
                "nodes past the instance count (VICTORY_RT_DEDUPE), since the start: {} against an earlier node of their \
                 description, {} with none; dwords other (0-31): {:?}; {}; {}",
                d[576],
                d[577],
                &d[580..612],
                pair(0),
                pair(1),
            );
            for n in 0..(d[7] as usize).min(4) {
                let b = 8 + 128 * n;
                let hex = |a: usize, z: usize| format!("{:x?}", &d[b + a..b + z]);
                tracing::info!(
                    "other-instance hit {n} (VICTORY_RT_NATIVE_VERIFY, of {} taken): walk's instance {:#x} host's {:#x} \
                     leaf {:#x} t {}, top level {:#x} (built then {:#x}, header elements {:#x} offset {:#x}, {} \
                     instances); walk's node {}; header {}; host's node {}; header {}",
                    d[7],
                    d[b + 64],
                    d[b + 65],
                    d[b + 66],
                    f32::from_bits(d[b + 67]),
                    u64::from(d[b + 68]) | u64::from(d[b + 69]) << 32,
                    u64::from(d[b + 70]) | u64::from(d[b + 71]) << 32,
                    d[b + 104],
                    d[b + 105],
                    d[b + 106],
                    hex(0, 32),
                    hex(72, 88),
                    hex(32, 64),
                    hex(88, 104),
                );
            }
            let o = 76;
            tracing::info!(
                "twin instances (VICTORY_RT_DEDUPE), one InstanceID placed otherwise, since the start: {}; the first: \
                 nodes {} and {}, earlier rows {:?} words {:x?} bottom level {:#x} header {:x?}; latest rows {:?} \
                 words {:x?} bottom level {:#x} header {:x?}; placed alike with another InstanceID: {}",
                w[75],
                w[o + 64],
                w[o + 65],
                rows(o),
                &w[o + 12..o + 16],
                u64::from(w[o + 66]) | u64::from(w[o + 67]) << 32,
                &w[o + 32..o + 48],
                rows(o + 16),
                &w[o + 28..o + 32],
                u64::from(w[o + 68]) | u64::from(w[o + 69]) << 32,
                &w[o + 48..o + 64],
                w[74],
            );
            tracing::info!(
                "twin instances (VICTORY_RT_DEDUPE), since the start: {} earlier twins lost the latest's mask bits ({} \
                 of them one host bottom level, the rest copies), {} placed alike but not taken; the first of those: \
                 nodes {} and {}, earlier rows {:?} words {:x?} bottom level {:#x} header {:x?}; latest rows {:?} words \
                 {:x?} bottom level {:#x} header {:x?}",
                w[0],
                w[2],
                w[1],
                w[68],
                w[69],
                rows(4),
                &w[16..20],
                u64::from(w[70]) | u64::from(w[71]) << 32,
                &w[36..52],
                rows(20),
                &w[32..36],
                u64::from(w[72]) | u64::from(w[73]) << 32,
                &w[52..68],
            );
        }
    }
    let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
    let (structures, mb, ready, pending, tops, on_card, inst) = {
        let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some(s) => {
                // SAFETY: inside the mappings; the card adds to them.
                let (cards, inst) = unsafe {
                    let p = s.counts.1.cast::<u32>();
                    let q = s.table.1.add((u64::from(TABLE_ROWS) * 32 * u64::from(TABLE_VERSIONS)) as usize).cast::<u32>();
                    let f = p.add(16 + (victory_shader::emit::FALLBACK_BYTE / 4) as usize).read_volatile();
                    (
                        [p.read_volatile(), p.add(1).read_volatile(), p.add(2).read_volatile()],
                        [
                            q.read_volatile(),
                            q.add(1).read_volatile(),
                            q.add(2).read_volatile(),
                            q.add(3).read_volatile(),
                            f,
                            q.add(4).read_volatile(),
                            q.add(5).read_volatile(),
                            q.add(6).read_volatile(),
                            q.add(7).read_volatile(),
                            q.add(8).read_volatile(),
                            q.add(9).read_volatile(),
                            q.add(10).read_volatile(),
                        ],
                    )
                };
                (s.blas.len(), s.live_bytes >> 20, s.ready.len(), s.pending.len(), s.tlas.len(), cards, inst)
            }
            None => (0, 0, 0, 0, 0, [0; 3], [0; 12]),
        }
    };
    tracing::info!(
        "host ray-tracing copies (VICTORY_RT_MIRROR), since the start: {} builds and {} updates of the title's, {} refitted; \
         {} headers fetched, {} bottom levels built ({} leaves), {} not a structure, {} deferred, {} refused, {} out of memory, \
         {} copies named, {} without a host list; {} compacted ({} MB saved); {} top levels ({} instances); now {structures} bottom levels ({mb} MB of {} MB), \
         {tops} top levels, {ready} waiting, {pending} on their way; leaves skipped {}, opaque triangles {}, other {}; \
         instances with a host copy {}, without {}; top levels built live (VICTORY_RT_TOP_LIVE) {} (headers with no page of title memory \
         on the card {}, nodes {}); lanes of native walks that ran the program's own walk (no host copy of their top level) {}; \
         descriptions left out for a singular transform {}; description check (VICTORY_RT_TOP_DESCS): instances whose \
         description names another bottom level than the node {}, left out {}; nodes with no bottom level whose description \
         names one the host has {}; both kept, rows apart beyond 1e-3 {}; kept by the description alone {}, by the node alone {}",
        c[FRESH],
        c[UPDATES],
        c[REFITTED],
        c[FETCHED],
        c[BUILT],
        c[LEAVES],
        c[NOT_A_STRUCTURE],
        c[DEFERRED],
        c[REFUSED],
        c[NO_MEMORY],
        c[ALIASED],
        c[NO_LIST],
        c[COMPACTED],
        c[SAVED] >> 20,
        c[TOPS],
        c[INSTANCES],
        BUDGET() >> 20,
        on_card[0],
        on_card[1],
        on_card[2],
        inst[0],
        inst[1],
        c[LIVE_TOPS],
        inst[2],
        inst[3],
        inst[4],
        inst[7],
        inst[5],
        inst[6],
        inst[8],
        inst[9],
        inst[10],
        inst[11],
    );
    {
        let ms = |i: usize| COUNTS[i].swap(0, Relaxed) as f64 / 1e6;
        let window = if last == 0 { 5.0 } else { now.saturating_sub(last) as f64 / 1000.0 };
        let (rec, lock, made, made_n, build, comp, ev) = (
            ms(REC_NS),
            ms(LOCK_NS),
            ms(MADE_NS),
            COUNTS[MADE_N].swap(0, Relaxed),
            ms(BUILD_NS),
            ms(COMPACT_NS),
            ms(EVICT_NS),
        );
        tracing::info!(
            "host ray-tracing copies' processor time, ms a second over the last {window:.1} s: in the builder lists {:.1} (waiting \
             for the lock {:.1}; builds {:.1}, compaction {:.1}, letting go and asking again {:.1}); {:.1} buffers made a \
             second in {:.1}; bottom levels' \
             buffers (VICTORY_RT_ARENA) {} MB, {} MB of them in use; moved out of sparse buffers              (VICTORY_RT_DEFRAG) {} ({} MB) since the start",
            rec / window,
            lock / window,
            build / window,
            comp / window,
            ev / window,
            made_n as f64 / window,
            made / window,
            arena::HELD.load(Relaxed) >> 20,
            arena::USED.load(Relaxed) >> 20,
            COUNTS[MOVED].load(Relaxed),
            COUNTS[MOVED_BYTES].load(Relaxed) >> 20,
        );
    }
    if keep_frames() != 0 {
        let given = {
            let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: inside the mapping; the card adds to the count.
            guard.as_ref().map_or(0, |s| unsafe { s.wanted.1.add(KEEP_AT as usize).cast::<u32>().read_volatile() })
        };
        tracing::info!(
            "host ray-tracing copies' stand-ins (VICTORY_RT_KEEP={}): {} instances without a host copy given the bottom level \
             they had (the count wraps at 2^32)",
            keep_frames(),
            given,
        );
    }
    if evict_on() {
        tracing::info!(
            "host bottom levels (VICTORY_RT_EVICT), since the start: {} let go for room (no top level instanced them for {} \
             frames; {} of them for {} to {}), {} asked for again (instanced without a host copy), {} taken out of the table \
             for a new build of the title's not copied (refused, no room); in the table at the last look {} MB instanced in \
             the last {} frames, {} MB in the last {}",
            c[EVICTED],
            EVICT_AFTER,
            c[EVICTED_SOON],
            EVICT_SOON,
            EVICT_AFTER,
            c[AGAIN],
            c[STALE],
            c[SET_SOON],
            EVICT_SOON,
            c[SET_AFTER],
            EVICT_AFTER,
        );
    }
    // The first instance whose rows are apart: description, node, header.
    if inst[9] != 0 {
        let n: [u32; 66] = {
            let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
            match guard.as_ref() {
                // SAFETY: inside the mapping; the card writes it.
                Some(s) => unsafe {
                    let q = s.table.1.add((u64::from(TABLE_ROWS) * 32 * u64::from(TABLE_VERSIONS)) as usize + 1160).cast::<u32>();
                    std::array::from_fn(|k| q.add(k).read_volatile())
                },
                None => [0; 66],
            }
        };
        let hex = |w: &[u32]| w.iter().map(|v| format!("{v:08x}")).collect::<Vec<_>>().join(" ");
        tracing::info!(
            "description check, rows apart: description {}: [{}]; node [{}]; bottom level header [{}]",
            n[1],
            hex(&n[2..18]),
            hex(&n[18..50]),
            hex(&n[50..66])
        );
    }
    // The node check (`VICTORY_RT_TOP_COMPARE`): from byte 64 after the
    // instance counts in the table buffer.
    if top_compare() {
        let n: [u32; 215] = {
            let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
            match guard.as_ref() {
                // SAFETY: inside the mapping; the card adds to it.
                Some(s) => unsafe {
                    let q = s.table.1.add((u64::from(TABLE_ROWS) * 32 * u64::from(TABLE_VERSIONS)) as usize + 64).cast::<u32>();
                    std::array::from_fn(|k| q.add(k).read_volatile())
                },
                None => [0; 215],
            }
        };
        let hex = |w: &[u32]| w.iter().map(|v| format!("{v:08x}")).collect::<Vec<_>>().join(" ");
        tracing::info!(
            "top-level node check (VICTORY_RT_TOP_COMPARE), since the start: {} nodes; per dword bits other: [{}]; beyond 1e-5: [{}]; \
             dword 14 other in {}, the first: description {} dwords {:#010x}; description [{}]; node [{}]; bottom level header [{}]; \
             a top level's header lately [{}]; dword 31 other in {}, the first: description {} dwords {:#010x}; description [{}]; \
             node [{}]; bottom level header [{}]",
            n[64],
            n[..32].iter().map(u32::to_string).collect::<Vec<_>>().join(" "),
            n[32..64].iter().map(u32::to_string).collect::<Vec<_>>().join(" "),
            n[65],
            n[66],
            n[67],
            hex(&n[68..84]),
            hex(&n[84..116]),
            hex(&n[116..132]),
            hex(&n[132..148]),
            n[214],
            n[148],
            n[149],
            hex(&n[150..166]),
            hex(&n[166..198]),
            hex(&n[198..214]),
        );
    }
    // The native walks' check (`VICTORY_RT_NATIVE_VERIFY`): the counts its
    // marker keeps from byte 64 of the counts buffer (`victory-shader`
    // `intersect.rs` `bvh_verify`).
    let v: [u32; 34] = {
        let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            // SAFETY: inside the mapping; the card adds to it.
            Some(s) => unsafe {
                let p = s.counts.1.cast::<u32>().add(16);
                std::array::from_fn(|k| p.add(k).read_volatile())
            },
            None => [0; 34],
        }
    };
    if v[1] != 0 {
        let f = f32::from_bits;
        tracing::info!(
            "native walk check (VICTORY_RT_NATIVE_VERIFY), since the start: {} rays; the host hit {} ({} of them non-opaque), the walk {};              the host nothing but the walk a hit {}, the reverse {}; both a hit: other instance {}, leaf {}, hit kind {}, distance {},              barycentrics {} ({} of them swapped, {} leaves only the triangle bit other, {} other leaves on a non-opaque host hit);              aborted walks {}; mismatches {}, the first: leaf {:#x} host {:#x}, instance {:#x} host {:#x}, kind {:#x} host {:#x},              t {} host {}, I {} host {}, J {} host {}, host geometry {}",
            v[1],
            v[2],
            v[3],
            v[4],
            v[5],
            v[6],
            v[7],
            v[8],
            v[9],
            v[10],
            v[11],
            v[12],
            v[13],
            v[15],
            v[14],
            v[20],
            v[21],
            v[22],
            v[23],
            v[24],
            v[25],
            v[26],
            f(v[27]),
            f(v[28]),
            f(v[29]),
            f(v[30]),
            f(v[31]),
            f(v[32]),
            v[33],
        );
        // Per walk (`rtpatch` numbers them 8 a known program): from dword 40,
        // sixteen a walk, 128 walks (`intersect.rs` `bvh_verify` says them).
        let walks: [u32; 2048] = {
            let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
            match guard.as_ref() {
                // SAFETY: inside the mapping; the card adds to it.
                Some(s) => unsafe {
                    let p = s.counts.1.cast::<u32>().add(16 + 40);
                    std::array::from_fn(|k| p.add(k).read_volatile())
                },
                None => [0; 2048],
            }
        };
        // Walk none by where the host's hit lies (byte 9216 of the check's
        // counts, eight a walk: within 0.05, 1, 64 of the walk's extent,
        // within 64 of its start; aborted walks, of them the host a hit; the
        // host a non-opaque hit).
        let gaps: [u32; 1024] = {
            let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
            match guard.as_ref() {
                // SAFETY: inside the mapping; the card adds to it.
                Some(s) => unsafe {
                    let p = s.counts.1.cast::<u32>().add(16 + 2304);
                    std::array::from_fn(|k| p.add(k).read_volatile())
                },
                None => [0; 1024],
            }
        };
        let f = f32::from_bits;
        let per: Vec<String> = walks
            .chunks(16)
            .enumerate()
            .filter(|(_, w)| w[0] != 0)
            .map(|(id, w)| {
                format!(
                    "{}.{}: {} rays, {} wrong, {} host none, {} walk none (host hit within 0.05 of the end {}, 1 {}, 64 {}, \
                     64 of the start {}; non-opaque {}); walks out of steps {} ({} of them the host a hit); both a hit {} \
                     (instance {}, leaf {}, kind {}, \
                     distance {}), the first: t {} host {}, instance {:#x} host {:#x}, leaf {:#x} host {:#x}, kind {:#x} host {:#x}",
                    id / 8,
                    id % 8,
                    w[0],
                    w[1],
                    w[2],
                    w[3],
                    gaps[8 * id],
                    gaps[8 * id + 1],
                    gaps[8 * id + 2],
                    gaps[8 * id + 3],
                    gaps[8 * id + 6],
                    gaps[8 * id + 4],
                    gaps[8 * id + 5],
                    w[8],
                    w[4],
                    w[5],
                    w[6],
                    w[7],
                    f(w[9]),
                    f(w[10]),
                    w[11],
                    w[12],
                    w[13],
                    w[14],
                    w[15] & 0xFF,
                    w[15] >> 8,
                )
            })
            .collect();
        tracing::info!("native walk check per walk (program.walk): {}", per.join("; "));
    }
}

#[cfg(test)]
mod tests {
    use windows::core::s;

    /// The passes compile (fxc, `cs_5_1`): a run compiles them only when the
    /// host copies start.
    #[test]
    fn passes_compile() {
        for entry in [
            s!("header"),
            s!("leaves"),
            s!("instances"),
            s!("top_live"),
            s!("leaf_check"),
            s!("twins_clear"),
            s!("twins_mark"),
            s!("twins_prune"),
            s!("twins_split_mark"),
            s!("twins_split_check"),
        ] {
            if let Err(e) = crate::host::compile(super::SOURCE, entry, s!("cs_5_1")) {
                panic!("{e}");
            }
        }
    }
}
