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
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), UAV(u0), UAV(u1), DescriptorTable(UAV(u0, space=1, numDescriptors=4096))"
cbuffer C : register(b0) { uint4 c0; uint4 c1; };
// The title-memory directory: per 64 KiB page, the copy holding it and the
// page's byte in that copy.
ByteAddressBuffer dir : register(t0);
RWByteAddressBuffer out0 : register(u0);
RWByteAddressBuffer out1 : register(u1);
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

// c0.xy: the top level; c0.z: its instances as the title gave them; c0.w:
// rows of the table (out1: 32 bytes a row, console address, host address,
// sorted). out0: host instance descriptions, 64 bytes each. c1.x: the byte
// of the counts in out1 (instances with a host copy, without).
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
        bool live = (w[14] & 0x3fffffffu) != 0x3fffffffu && w[15] != 0;
        uint2 blas = uint2(w[15] << 8, w[15] >> 24);
        uint lo = 0, hi = c0.w, row = 0xffffffffu;
        [loop] while (live && lo < hi) {
            uint mid = (lo + hi) / 2;
            uint2 a = out1.Load2(mid * 32);
            if (a.y == blas.y && a.x == blas.x) { row = mid; break; }
            if (a.y < blas.y || (a.y == blas.y && a.x < blas.x)) lo = mid + 1; else hi = mid;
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
        } else if (live) {
            out1.InterlockedAdd(c1.x + 4, 1);
        }
    }
    uint at = j * 64;
    out0.Store4(at, asuint(r0));
    out0.Store4(at + 16, asuint(r1));
    out0.Store4(at + 32, asuint(r2));
    out0.Store4(at + 48, uint4(idMask, contribFlags, pc.x, pc.y));
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    header: ID3D12PipelineState,
    leaves: ID3D12PipelineState,
    instances: ID3D12PipelineState,
}

fn make_pass(device: &ID3D12Device) -> windows::core::Result<Pass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let mut pipeline = |entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(SOURCE, entry, s!("cs_5_1"))?;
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
    Ok(Pass { header, leaves, instances, root: root.ok_or_else(windows::core::Error::empty)? })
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
const BUDGET: u64 = 3 << 30;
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
/// walks' (`SLOT_RT_COUNTS`): 64 walks of 64 bytes from byte 160, the
/// first mismatches' spill at byte 4352.
const COUNTS_BYTES: u64 = 8192;

struct Blas {
    buffer: ID3D12Resource,
    gpu: u64,
    bytes: u64,
    to_elements: u32,
    leaves: u32,
    updatable: bool,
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
}

// SAFETY: D3D12 objects are free-threaded; the mapped pointers are of
// buffers this state owns, used under its mutex.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Counts since the start.
static COUNTS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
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
    tracing::info!("host ray-tracing copies (VICTORY_RT_MIRROR): made from the console's structures, at most {} MB", BUDGET >> 20);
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
    // SAFETY: valid descriptions and an out pointer.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out) }.ok()?;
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
            tops.push((b.dest, b.count));
        } else {
            COUNTS[if b.flags & 0x20 != 0 { UPDATES } else { FRESH }].fetch_add(1, Relaxed);
            bottoms.push((b.dest, b.flags));
        }
    }
    record_at(list, &bottoms, &tops);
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
fn record_at(list: usize, bottoms: &[(u64, u32)], tops: &[(u64, u32)]) {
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

fn record(list: crate::object::This, bottoms: &[(u64, u32)], tops: &[(u64, u32)]) {
    let Some(hl) = crate::list::host_list(list) else {
        COUNTS[NO_LIST].fetch_add(1, Relaxed);
        return;
    };
    let Some(host) = crate::host::host() else { return };
    let Ok(device) = host.device.cast::<ID3D12Device5>() else { return };
    let Ok(rec) = (&*hl.list).cast::<ID3D12GraphicsCommandList4>() else { return };
    // Title memory as this list's shaders find it.
    let mut title = None;
    crate::list::with_state(list, |hl, state| title = state.title_memory(hl));
    let Some((memory, heap, table)) = title else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!("host ray-tracing copies (VICTORY_RT_MIRROR): a builder list without a view heap"));
        COUNTS[NO_LIST].fetch_add(1, Relaxed);
        return;
    };
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = new_state(&host.device);
    }
    let Some(state) = guard.as_mut() else { return };
    let frame = crate::frame::current();
    // Let go of what no list in flight names any more.
    state.retired.retain(|(f, _)| frame < f + KEEP_FRAMES);
    state.retired_tops.retain(|(f, _)| frame < f + KEEP_FRAMES);
    settle(state, frame);
    take_headers(state);
    // The bytes the host bottom levels hold, each buffer once (copies of the
    // title's structures share their source's until built on their own),
    // counted afresh once a second (counted as they come between).
    static COUNTED: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if now >= COUNTED.load(Relaxed) + 1000 {
        COUNTED.store(now, Relaxed);
        state.live_bytes = live_bytes(state);
    }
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
    if !bottoms.is_empty() {
        // SAFETY: as above.
        unsafe {
            rec.SetPipelineState(&state.pass.header);
            rec.SetComputeRootUnorderedAccessView(2, headers_gpu);
            rec.SetComputeRootUnorderedAccessView(3, headers_gpu);
        }
        for &(dest, flags) in bottoms {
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
    build_ready(state, &device, &rec, frame, hl);
    compact(state, &device, &rec, frame, hl);
    blank(state, &device, &rec, frame);
    for &(dest, n) in tops {
        build_top(state, &device, &rec, dest, n, frame, hl);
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
        state.table_dirty = true;
    }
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
            continue;
        }
        let old = existing.as_ref().map_or(0, |b| b.bytes);
        if !refit && state.live_bytes + bytes > BUDGET + old {
            COUNTS[NO_MEMORY].fetch_add(1, Relaxed);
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
            (Some(b), true) => Some((b.buffer.clone(), b.gpu, b.bytes)),
            _ => committed(device, bytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE).map(|buffer| {
                crate::host::name(&buffer, || format!("host ray-tracing copies: bottom level {dest:#x}"));
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                (buffer, gpu, bytes)
            }),
        };
        let Some((buffer, gpu, bytes)) = made else {
            COUNTS[NO_MEMORY].fetch_add(1, Relaxed);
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
        jobs.push(Job { dest, gpu, buffer, bytes, scratch, flags, refit, leaves, to_elements, updatable });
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
        let Some(buffer) = committed(device, size, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE) else { continue };
        crate::host::name(&buffer, || format!("host ray-tracing copies: bottom level {dest:#x}, compacted"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        // SAFETY: an open list; both structures live.
        unsafe { rec.CopyRaytracingAccelerationStructure(gpu, built.gpu, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT) };
        // Both alive at least until the list has run (12-03: a compacted copy
        // let go before its copy ran faulted the card).
        hl.keep(&buffer);
        hl.keep(&built.buffer);
        let small = Arc::new(Blas { buffer, gpu, bytes: size, to_elements: built.to_elements, leaves: built.leaves, updatable: built.updatable });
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

/// The table of bottom levels the instances pass reads: a new version when
/// it changed. Its byte in [`State::table`] and its rows.
fn table(state: &mut State) -> (u64, u32) {
    let rows = state.blas.len().min(TABLE_ROWS as usize) as u32;
    let version_bytes = u64::from(TABLE_ROWS) * 32;
    if state.table_dirty {
        state.table_version = (state.table_version + 1) % TABLE_VERSIONS;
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
    let words = [dest as u32, (dest >> 32) as u32, n, rows, (u64::from(TABLE_ROWS) * 32 * u64::from(TABLE_VERSIONS) - table_at) as u32, 0, 0, 0];
    // SAFETY: an open list; the pass and buffers outlive it.
    unsafe {
        rec.SetPipelineState(&state.pass.instances);
        rec.SetComputeRootUnorderedAccessView(2, t.descs_gpu);
        rec.SetComputeRootUnorderedAccessView(3, table_gpu);
        rec.SetComputeRoot32BitConstants(0, 8, words.as_ptr().cast(), 0);
        rec.Dispatch(n.div_ceil(64), 1, 1);
    }
    uav_barrier(rec);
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
    let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
    let (structures, mb, ready, pending, tops, on_card, inst) = {
        let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some(s) => {
                // SAFETY: inside the mappings; the card adds to them.
                let (cards, inst) = unsafe {
                    let p = s.counts.1.cast::<u32>();
                    let q = s.table.1.add((u64::from(TABLE_ROWS) * 32 * u64::from(TABLE_VERSIONS)) as usize).cast::<u32>();
                    ([p.read_volatile(), p.add(1).read_volatile(), p.add(2).read_volatile()], [q.read_volatile(), q.add(1).read_volatile()])
                };
                (s.blas.len(), s.live_bytes >> 20, s.ready.len(), s.pending.len(), s.tlas.len(), cards, inst)
            }
            None => (0, 0, 0, 0, 0, [0; 3], [0; 2]),
        }
    };
    tracing::info!(
        "host ray-tracing copies (VICTORY_RT_MIRROR), since the start: {} builds and {} updates of the title's, {} refitted; \
         {} headers fetched, {} bottom levels built ({} leaves), {} not a structure, {} deferred, {} refused, {} out of memory, \
         {} copies named, {} without a host list; {} compacted ({} MB saved); {} top levels ({} instances); now {structures} bottom levels ({mb} MB of {} MB), \
         {tops} top levels, {ready} waiting, {pending} on their way; leaves skipped {}, opaque triangles {}, other {}; \
         instances with a host copy {}, without {}",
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
        BUDGET >> 20,
        on_card[0],
        on_card[1],
        on_card[2],
        inst[0],
        inst[1],
    );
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
        // sixteen a walk, 64 walks (`intersect.rs` `bvh_verify` says them).
        let walks: [u32; 1024] = {
            let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
            match guard.as_ref() {
                // SAFETY: inside the mapping; the card adds to it.
                Some(s) => unsafe {
                    let p = s.counts.1.cast::<u32>().add(16 + 40);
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
                    "{}.{}: {} rays, {} wrong, {} host none, {} walk none; both a hit {} (instance {}, leaf {}, kind {}, \
                     distance {}), the first: t {} host {}, instance {:#x} host {:#x}, leaf {:#x} host {:#x}, kind {:#x} host {:#x}",
                    id / 8,
                    id % 8,
                    w[0],
                    w[1],
                    w[2],
                    w[3],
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
