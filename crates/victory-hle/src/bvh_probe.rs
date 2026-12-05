//! What the title asks of its ray-tracing structure builder
//! (`XboxBvhBuilder.dll`), counted per frame (`VICTORY_BVH_PROBE`).
//!
//! The title does not call a ray-tracing API of the runtime: it links the
//! console SDK's builder, a DLL of its package that records compute
//! dispatches into the title's lists (`docs/fork-ray-tracing.md`). Its three
//! entry points take the standard D3D12 descriptions, though: a batch of
//! builds (destination, inputs with their flags and geometry, source and
//! scratch memory), copies by mode (clone, compact, ...) and batches of
//! rehydrations of the structures the title ships packed. The probe binds
//! the title's imports of them to wrappers that count what each call asks
//! and call the DLL as before: nothing it asks is changed.
//!
//! What it tells: how many bottom and top levels are built afresh and how
//! many refitted (`PERFORM_UPDATE`) each frame, with how many geometries,
//! triangles and instances, and the build flags; the copies by mode; the
//! rehydrations. That is how often the title rebuilds and refits, and the
//! first thing a host-side (DXR) build would need: the geometry
//! descriptions of the dynamic structures.
//!
//! On while the builder runs (`VICTORY_BVH_BUILDER=1`) unless
//! `VICTORY_BVH_PROBE=0`; `VICTORY_BVH_PROBE=1` turns it on without the
//! builder.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

/// The builder's exports the probe wraps, in [`ORIGINAL`]'s order.
const NAMES: [&str; 4] = [
    "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
    "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
    "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
    "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
];

/// The DLL's own addresses of [`NAMES`].
static ORIGINAL: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];

/// Whether the probe is on (`VICTORY_BVH_PROBE`, see the module).
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_BVH_PROBE").as_deref().map(str::trim) {
        Ok("0") => false,
        Ok("1") => true,
        _ => std::env::var("VICTORY_BVH_BUILDER").is_ok_and(|v| v.trim() == "1"),
    })
}

// The D3D12 descriptions, as d3d12.h lays them out (the console's header
// has the same ones).

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Inputs {
    kind: u32,
    flags: u32,
    count: u32,
    layout: u32,
    /// Instance descriptions' GPU address (top level), or a pointer to the
    /// geometry descriptions (layout 0) or to pointers to them (layout 1).
    descs: u64,
}

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`.
#[repr(C)]
#[derive(Clone, Copy)]
struct BuildDesc {
    dest: u64,
    inputs: Inputs,
    source: u64,
    scratch: u64,
}

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2`.
#[repr(C)]
#[derive(Clone, Copy)]
struct BatchedDesc2 {
    desc: BuildDesc,
    postbuild_count: u32,
    postbuild: u64,
    extra_size: usize,
    extra: u64,
}

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (triangles; AABBs share the start).
#[repr(C)]
#[derive(Clone, Copy)]
struct GeometryDesc {
    kind: u32,
    flags: u32,
    transform: u64,
    index_format: u32,
    vertex_format: u32,
    index_count: u32,
    vertex_count: u32,
    index_buffer: u64,
    vertex_start: u64,
    vertex_stride: u64,
}

const _: () = assert!(size_of::<Inputs>() == 24);
const _: () = assert!(size_of::<BuildDesc>() == 48);
const _: () = assert!(size_of::<BatchedDesc2>() == 80);
const _: () = assert!(size_of::<GeometryDesc>() == 56);

const TOP: u32 = 0;
const ALLOW_UPDATE: u32 = 0x1;
const ALLOW_COMPACTION: u32 = 0x2;
const FAST_TRACE: u32 = 0x4;
const FAST_BUILD: u32 = 0x8;
const MINIMIZE_MEMORY: u32 = 0x10;
const PERFORM_UPDATE: u32 = 0x20;
const TRIANGLES: u32 = 0;
/// `DXGI_FORMAT_UNKNOWN`: a geometry without indices.
const NO_INDICES: u32 = 0;

/// What the calls asked since the last line.
#[derive(Default, Debug, Clone, PartialEq)]
struct Counts {
    calls: u64,
    /// Bottom levels built afresh, refitted; top levels the same.
    bottom: u64,
    bottom_refits: u64,
    top: u64,
    top_refits: u64,
    /// Refits from another structure (source not the destination).
    refits_elsewhere: u64,
    geometries: u64,
    triangles: u64,
    aabbs: u64,
    instances: u64,
    /// Bottom-level triangles of refits.
    refit_triangles: u64,
    /// Builds with each flag.
    allow_update: u64,
    compaction: u64,
    fast_trace: u64,
    fast_build: u64,
    minimize: u64,
    postbuild: u64,
    /// The largest bottom level's triangles.
    largest: u64,
    /// Copies by mode (clone, compact, the rest).
    copies: [u64; 3],
    rehydrate_calls: u64,
    rehydrated: u64,
}

impl Counts {
    /// Adds one build.
    fn build(&mut self, desc: &BuildDesc, geometries: &[GeometryDesc], postbuild: u32) {
        let i = &desc.inputs;
        let refit = i.flags & PERFORM_UPDATE != 0;
        if i.kind == TOP {
            if refit {
                self.top_refits += 1;
            } else {
                self.top += 1;
            }
            self.instances += u64::from(i.count);
        } else {
            if refit {
                self.bottom_refits += 1;
            } else {
                self.bottom += 1;
            }
            self.geometries += u64::from(i.count);
            let mut triangles = 0;
            for g in geometries {
                if g.kind == TRIANGLES {
                    let n = if g.index_format == NO_INDICES { g.vertex_count } else { g.index_count };
                    triangles += u64::from(n / 3);
                } else {
                    // The AABB count is the first word after the flags.
                    self.aabbs += g.transform;
                }
            }
            self.triangles += triangles;
            if refit {
                self.refit_triangles += triangles;
            }
            self.largest = self.largest.max(triangles);
        }
        if refit && desc.source != 0 && desc.source != desc.dest {
            self.refits_elsewhere += 1;
        }
        let flag = |f: u32| u64::from(i.flags & f != 0);
        self.allow_update += flag(ALLOW_UPDATE);
        self.compaction += flag(ALLOW_COMPACTION);
        self.fast_trace += flag(FAST_TRACE);
        self.fast_build += flag(FAST_BUILD);
        self.minimize += flag(MINIMIZE_MEMORY);
        self.postbuild += u64::from(postbuild);
    }
}

struct State {
    counts: Counts,
    /// When the last line was written, and the frame then.
    since: std::time::Instant,
    frame: u64,
    /// Vertex and index formats seen (each said once).
    formats: Vec<(u32, u32)>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Every so many seconds a line.
const EVERY: std::time::Duration = std::time::Duration::from_secs(5);

/// Runs `f` on the counts, and writes the line when it is time.
fn tally(f: impl FnOnce(&mut Counts, &mut Vec<(u32, u32)>)) {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = state.get_or_insert_with(|| State {
        counts: Counts::default(),
        since: std::time::Instant::now(),
        frame: crate::frames_begun(),
        formats: Vec::new(),
    });
    f(&mut s.counts, &mut s.formats);
    if s.since.elapsed() < EVERY {
        return;
    }
    let frame = crate::frames_begun();
    let frames = frame.saturating_sub(s.frame).max(1) as f64;
    let c = std::mem::take(&mut s.counts);
    s.since = std::time::Instant::now();
    s.frame = frame;
    drop(state);
    tracing::info!("{}", line(&c, frames));
}

/// The line for `c` over `frames` frames.
fn line(c: &Counts, frames: f64) -> String {
    let per = |n: u64| n as f64 / frames;
    let builds = (c.bottom + c.bottom_refits + c.top + c.top_refits).max(1) as f64;
    let share = |n: u64| 100.0 * n as f64 / builds;
    format!(
        "structure builder calls per frame (VICTORY_BVH_PROBE): {:.1} batches; bottom levels {:.1} built and {:.1} refitted, \
         top levels {:.1} built and {:.1} refitted ({:.1} refits from another structure); {:.1} geometries, {:.0} triangles \
         ({:.0} of them refitted, the largest level {} since the last line), {:.1} boxes, {:.0} instances; flags of the builds: \
         allow update {:.0}%, compaction {:.0}%, fast trace {:.0}%, fast build {:.0}%, least memory {:.0}%; {:.1} sizes asked; \
         copies {:.1} clones, {:.1} compactions, {:.1} other; {:.2} rehydration batches of {:.1} structures",
        per(c.calls),
        per(c.bottom),
        per(c.bottom_refits),
        per(c.top),
        per(c.top_refits),
        per(c.refits_elsewhere),
        per(c.geometries),
        per(c.triangles),
        per(c.refit_triangles),
        c.largest,
        per(c.aabbs),
        per(c.instances),
        share(c.allow_update),
        share(c.compaction),
        share(c.fast_trace),
        share(c.fast_build),
        share(c.minimize),
        per(c.postbuild),
        per(c.copies[0]),
        per(c.copies[1]),
        per(c.copies[2]),
        per(c.rehydrate_calls),
        per(c.rehydrated),
    )
}

/// The geometry descriptions of a bottom-level build's inputs.
///
/// # Safety
///
/// `i` is a description the title passes, whose pointers are valid for the
/// call.
unsafe fn geometries(i: &Inputs) -> Vec<GeometryDesc> {
    if i.kind == TOP || i.descs == 0 || i.count > 1 << 20 {
        return Vec::new();
    }
    let n = i.count as usize;
    // SAFETY: per the contract, `count` descriptions or pointers to them.
    unsafe {
        match i.layout {
            0 => std::slice::from_raw_parts(i.descs as *const GeometryDesc, n).to_vec(),
            1 => std::slice::from_raw_parts(i.descs as *const *const GeometryDesc, n)
                .iter()
                .filter(|p| !p.is_null())
                .map(|&p| *p)
                .collect(),
            _ => Vec::new(),
        }
    }
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct PrebuildInfo {
    result: u64,
    scratch: u64,
    update_scratch: u64,
}

type PrebuildFn = extern "system" fn(usize, *const Inputs, *const u8, *mut PrebuildInfo);

/// The sizes the builder gives for a bottom level's memory (the title
/// allocates what it says): the first few said, and the least bytes a
/// triangle over the run, against the 64-byte leaf a triangle of a host
/// build of our own would write (A3.2).
extern "system" fn prebuild(this: usize, inputs: *const Inputs, stream: *const u8, out: *mut PrebuildInfo) {
    let original = ORIGINAL[3].load(Ordering::Relaxed);
    // SAFETY: as in `build`.
    let f: PrebuildFn = unsafe { std::mem::transmute::<usize, PrebuildFn>(original) };
    f(this, inputs, stream, out);
    if inputs.is_null() || out.is_null() {
        return;
    }
    // SAFETY: the title's pointers, valid for the call.
    let (i, o) = unsafe { (*inputs, *out) };
    if i.kind == TOP {
        return;
    }
    // SAFETY: as above.
    let g = unsafe { geometries(&i) };
    let triangles: u64 = g
        .iter()
        .filter(|g| g.kind == TRIANGLES)
        .map(|g| u64::from(if g.index_format == NO_INDICES { g.vertex_count } else { g.index_count }) / 3)
        .sum();
    if triangles == 0 {
        return;
    }
    static SAID: AtomicUsize = AtomicUsize::new(0);
    static LEAST: Mutex<(f64, u64, u64)> = Mutex::new((f64::MAX, 0, 0));
    let per = o.result as f64 / triangles as f64;
    let mut least = LEAST.lock().unwrap_or_else(|e| e.into_inner());
    let new_least = per < least.0;
    if new_least {
        *least = (per, triangles, o.result);
    }
    drop(least);
    if SAID.fetch_add(1, Ordering::Relaxed) < 16 || new_least {
        tracing::info!(
            "structure builder (VICTORY_BVH_PROBE): sizes for a bottom level of {} triangles in {} geometries (flags {:#x}): \
             {} bytes ({per:.1} a triangle; a leaf a triangle needs 64 + a header), scratch {}, update scratch {}{}",
            triangles,
            g.len(),
            i.flags,
            o.result,
            o.scratch,
            o.update_scratch,
            if new_least { " (the least a triangle so far)" } else { "" },
        );
    }
}

type BuildFn = extern "system" fn(usize, usize, u32, *const BatchedDesc2);
type CopyFn = extern "system" fn(usize, usize, u64, u64, u32);
type RehydrateFn = extern "system" fn(usize, usize, u32, *const BuildDesc, *const u64) -> i32;

extern "system" fn build(this: usize, list: usize, count: u32, descs: *const BatchedDesc2) {
    if !descs.is_null() && count < 1 << 20 {
        // SAFETY: the title passes `count` descriptions, valid for the call.
        let all = unsafe { std::slice::from_raw_parts(descs, count as usize) };
        let mut seen = Vec::new();
        let mut each = Vec::with_capacity(all.len());
        for d in all {
            // SAFETY: as above.
            let g = unsafe { geometries(&d.desc.inputs) };
            seen.extend(g.iter().filter(|g| g.kind == TRIANGLES).map(|g| (g.vertex_format, g.index_format)));
            each.push((d.desc, g, d.postbuild_count));
        }
        tally(|c, formats| {
            c.calls += 1;
            for (desc, g, postbuild) in &each {
                c.build(desc, g, *postbuild);
            }
            for f in seen {
                if !formats.contains(&f) && formats.len() < 32 {
                    formats.push(f);
                    tracing::info!(
                        vertex_format = f.0,
                        index_format = f.1,
                        "structure builder (VICTORY_BVH_PROBE): a bottom level's triangles in a format not seen before (DXGI numbers)"
                    );
                }
            }
        });
    }
    let original = ORIGINAL[0].load(Ordering::Relaxed);
    // SAFETY: the DLL's export of this signature, bound before the title ran.
    let f: BuildFn = unsafe { std::mem::transmute::<usize, BuildFn>(original) };
    #[cfg(windows)]
    let live = victory_gpu::rt_top_live() && !descs.is_null() && count < 1 << 20;
    #[cfg(not(windows))]
    let live = false;
    // (Decided once: the builder and the host must agree on each.)
    let mut alone = Vec::new();
    let mut skipped = Vec::new();
    if !descs.is_null() && count < 1 << 20 {
        // SAFETY: as above.
        let all = unsafe { std::slice::from_raw_parts(descs, count as usize) };
        skipped = all.iter().map(skip_refit).collect();
    }
    if live || skipped.iter().any(|s| *s) {
        // The top levels the host builds alone are not the builder's, nor
        // the refits the ceiling test leaves out.
        // SAFETY: as above.
        let all = unsafe { std::slice::from_raw_parts(descs, count as usize) };
        alone = all.iter().map(|d| live && host_alone(d)).collect();
        let kept: Vec<BatchedDesc2> =
            all.iter().zip(alone.iter().zip(&skipped)).filter(|(_, (a, s))| !**a && !**s).map(|(d, _)| *d).collect();
        if !kept.is_empty() {
            f(this, list, kept.len() as u32, kept.as_ptr());
        }
    } else {
        f(this, list, count, descs);
    }
    #[cfg(windows)]
    if victory_gpu::rt_mirror_on() && !descs.is_null() && count < 1 << 20 {
        // SAFETY: as above.
        let all = unsafe { std::slice::from_raw_parts(descs, count as usize) };
        victory_gpu::rt_mirror_build(list, &mirror_builds(all, &alone, &skipped));
    }
}

/// A bottom level's refit the ceiling test of A3.2 leaves out
/// (`VICTORY_AB=<s>,VICTORY_RT_SKIP_REFITS`, diagnostics).
#[cfg(windows)]
fn skip_refit(d: &BatchedDesc2) -> bool {
    d.desc.inputs.kind != TOP && victory_gpu::rt_skip_refit(d.desc.dest, d.desc.inputs.flags)
}

#[cfg(not(windows))]
fn skip_refit(_: &BatchedDesc2) -> bool {
    false
}

/// A top level the host builds alone (`VICTORY_RT_TOP_LIVE`): fresh or
/// refitted, of at least `RT_LIVE_LEAST` instances, its sizes not asked, its
/// host copy one the native walks trace now.
#[cfg(windows)]
fn host_alone(d: &BatchedDesc2) -> bool {
    let i = &d.desc.inputs;
    i.kind == TOP
        && d.desc.dest != 0
        && d.postbuild_count == 0
        && i.count >= victory_gpu::RT_LIVE_LEAST
        && i.count < 1 << 22
        && victory_gpu::rt_top_ready(d.desc.dest)
}

#[cfg(not(windows))]
fn host_alone(_: &BatchedDesc2) -> bool {
    false
}

/// The builds of a batch as the host mirrors take them (`VICTORY_RT_MIRROR`);
/// bottom levels with boxes instead of triangles are left out.
#[cfg(windows)]
fn mirror_builds(all: &[BatchedDesc2], alone: &[bool], skipped: &[bool]) -> Vec<victory_gpu::RtBuild> {
    let mut out = Vec::with_capacity(all.len());
    for (k, d) in all.iter().enumerate() {
        if skipped.get(k).copied().unwrap_or(false) {
            continue;
        }
        let i = &d.desc.inputs;
        // SAFETY: the title's descriptions, valid for the call.
        let g = unsafe { geometries(i) };
        if i.kind != TOP && (g.is_empty() || g.iter().any(|g| g.kind != TRIANGLES)) {
            continue;
        }
        out.push(victory_gpu::RtBuild {
            dest: d.desc.dest,
            top: i.kind == TOP,
            flags: i.flags,
            source: d.desc.source,
            instances: if i.kind == TOP { i.descs } else { 0 },
            count: i.count,
            layout: i.layout,
            geometries: g
                .iter()
                .map(|g| victory_gpu::RtGeometry {
                    flags: g.flags,
                    transform: g.transform,
                    index_format: g.index_format,
                    vertex_format: g.vertex_format,
                    index_count: g.index_count,
                    vertex_count: g.vertex_count,
                    index_buffer: g.index_buffer,
                    vertex_start: g.vertex_start,
                    vertex_stride: g.vertex_stride,
                })
                .collect(),
            live: alone.get(k).copied().unwrap_or(false),
        });
    }
    out
}

extern "system" fn copy(this: usize, list: usize, dest: u64, source: u64, mode: u32) {
    tally(|c, _| c.copies[(mode as usize).min(2)] += 1);
    let original = ORIGINAL[1].load(Ordering::Relaxed);
    // SAFETY: as in `build`.
    let f: CopyFn = unsafe { std::mem::transmute::<usize, CopyFn>(original) };
    f(this, list, dest, source, mode);
    #[cfg(windows)]
    victory_gpu::rt_mirror_copy(list, dest, source);
}

extern "system" fn rehydrate(this: usize, list: usize, count: u32, descs: *const BuildDesc, sizes: *const u64) -> i32 {
    tally(|c, _| {
        c.rehydrate_calls += 1;
        c.rehydrated += u64::from(count);
    });
    let original = ORIGINAL[2].load(Ordering::Relaxed);
    // SAFETY: as in `build`.
    let f: RehydrateFn = unsafe { std::mem::transmute::<usize, RehydrateFn>(original) };
    let result = f(this, list, count, descs, sizes);
    #[cfg(windows)]
    if victory_gpu::rt_mirror_on() && !descs.is_null() && !sizes.is_null() && count < 1 << 20 {
        // SAFETY: the title passes `count` descriptions and sizes, valid for the call.
        let (all, sizes) = unsafe { (std::slice::from_raw_parts(descs, count as usize), std::slice::from_raw_parts(sizes, count as usize)) };
        rehydrations_said(all, sizes);
        // Their vertex and index memory is the packed form (indices past the
        // vertex count): the host walks the unpacked nodes, with room for the
        // triangles the descriptions count.
        let structures: Vec<(u64, u64)> = all
            .iter()
            .map(|d| {
                // SAFETY: the title's descriptions, valid for the call.
                let triangles: u64 = unsafe { geometries(&d.inputs) }
                    .iter()
                    .filter(|g| g.kind == TRIANGLES)
                    .map(|g| u64::from(if g.index_format == NO_INDICES { g.vertex_count } else { g.index_count }) / 3)
                    .sum();
                (d.dest, triangles)
            })
            .collect();
        victory_gpu::rt_mirror_rehydrate(list, &structures);
    }
    result
}

/// The first rehydrations, said once each (what the host mirrors take them
/// for: the structure's address and its size in bytes).
#[cfg(windows)]
fn rehydrations_said(all: &[BuildDesc], sizes: &[u64]) {
    static SAID: AtomicUsize = AtomicUsize::new(0);
    for (d, &size) in all.iter().zip(sizes) {
        if SAID.fetch_add(1, Ordering::Relaxed) >= 12 {
            return;
        }
        let i = &d.inputs;
        // SAFETY: the title's description, valid for the call.
        for g in unsafe { geometries(i) }.iter().take(2) {
            tracing::info!(
                "structure builder (VICTORY_RT_MIRROR): rehydration geometry kind {} flags {:#x} transform {:#x} formats vertex {} index {} counts vertex {} index {} index buffer {:#x} vertices {:#x} stride {}",
                g.kind,
                g.flags,
                g.transform,
                g.vertex_format,
                g.index_format,
                g.vertex_count,
                g.index_count,
                g.index_buffer,
                g.vertex_start,
                g.vertex_stride
            );
        }
        tracing::info!(
            "structure builder (VICTORY_RT_MIRROR): rehydration dest {:#x} size {size} ({:#x}); inputs kind {} flags {:#x} count {} layout {} descs {:#x}; source {:#x} scratch {:#x}",
            d.dest,
            size,
            i.kind,
            i.flags,
            i.count,
            i.layout,
            i.descs,
            d.source,
            d.scratch
        );
    }
}

/// Our wrapper of export `name` of `dll` found at `address`, if the probe
/// wraps it.
fn wrap(dll: &str, name: &str, address: usize) -> usize {
    #[cfg(windows)]
    if dll.eq_ignore_ascii_case("XboxBvhBuilder.dll")
        && victory_gpu::hwrt::requested()
        && let Some(ours) = hw::export(name)
    {
        tracing::info!(export = name, "structure builder (VICTORY_HW_RT): the host builds in its place");
        return ours;
    }
    if !on() || !dll.eq_ignore_ascii_case("XboxBvhBuilder.dll") {
        return address;
    }
    let Some(i) = NAMES.iter().position(|n| *n == name) else {
        return address;
    };
    ORIGINAL[i].store(address, Ordering::Relaxed);
    tracing::info!(export = name, "structure builder (VICTORY_BVH_PROBE): the title's calls of this export are counted");
    match i {
        0 => build as BuildFn as usize,
        1 => copy as CopyFn as usize,
        2 => rehydrate as RehydrateFn as usize,
        _ => prebuild as PrebuildFn as usize,
    }
}

/// Resolves through `inner`, binding the title's imports of the builder's
/// entry points to the wrappers above when the probe is on.
pub struct BuilderProbe<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for BuilderProbe<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        match (self.inner.resolve(dll, symbol), symbol) {
            (
                Resolution::Found {
                    address,
                    provenance: Provenance::Title,
                },
                ImportSymbol::Name { name, .. },
            ) => Resolution::Found {
                address: wrap(dll, name, address),
                provenance: Provenance::Title,
            },
            (found, _) => found,
        }
    }
}

/// The builder's 12 exports answered by the host (`VICTORY_HW_RT=1`): its
/// structures become DXR ones built by `victory_gpu::hwrt`, and the title's
/// own compute builder never runs. Darner's `xboxbvh` module (Leslie-d-a and
/// contributors 61e389e0; original by dakisback2 and contributors ecc49d5b),
/// bound through [`wrap`] in place of the DLL's exports.
#[cfg(windows)]
mod hw {
    use std::ffi::c_void;

    use victory_gpu::hwrt::{XboxBatchedBuildDesc2, XboxBuildDesc, XboxBuildInputs, XboxPostbuildDesc, XboxPrebuildInfo};
    use victory_gpu::object::{HRESULT, Object, S_OK};

    type This = *const Object;

    /// `XboxBvhBuilder::XboxBvhBuilder(ID3D12Device11*, bool)`: a 24-byte
    /// object; the MSVC x64 constructor returns `this`.
    extern "system" fn ctor(this: *mut [usize; 3], _device: This, rehydrate_only: bool) -> *mut [usize; 3] {
        if !this.is_null() {
            // SAFETY: the title's 24-byte object.
            unsafe { *this = [0, 0, 0] };
        }
        tracing::info!(rehydrate_only, "structure builder (VICTORY_HW_RT): made, the host builds");
        this
    }

    extern "system" fn dtor(this: *mut [usize; 3]) {
        if !this.is_null() {
            // SAFETY: the title's 24-byte object.
            unsafe { *this = [0, 0, 0] };
        }
    }

    extern "system" fn set_64bit_morton(_this: *mut c_void, _enable: bool) {}

    extern "system" fn get_prebuild_info(
        _this: *mut c_void,
        inputs: *const XboxBuildInputs,
        stream_desc: *const u8,
        out: *mut XboxPrebuildInfo,
    ) {
        victory_gpu::hwrt::prebuild_info(inputs, stream_desc, out);
    }

    extern "system" fn build_single(
        _this: *mut c_void,
        list: This,
        desc: *const XboxBuildDesc,
        num_postbuild: u32,
        postbuild: *const XboxPostbuildDesc,
    ) {
        victory_gpu::hwrt::build_single(list, desc, num_postbuild, postbuild);
    }

    extern "system" fn build_batched2(_this: *mut c_void, list: This, num_descs: u32, descs: *const XboxBatchedBuildDesc2) {
        victory_gpu::hwrt::build_batched2(list, num_descs, descs);
    }

    extern "system" fn copy_as(_this: *mut c_void, list: This, dest_va: u64, src_va: u64, mode: u32) {
        victory_gpu::hwrt::copy_as(list, dest_va, src_va, mode);
    }

    extern "system" fn rehydrate_batched2(
        _this: *mut c_void,
        list: This,
        num_descs: u32,
        descs: *const XboxBuildDesc,
        src_vas: *const u64,
    ) -> HRESULT {
        victory_gpu::hwrt::rehydrate_batched2(list, num_descs, descs, src_vas)
    }

    extern "system" fn rehydrate_batched(_this: *mut c_void, list: This, num_descs: u32, descs: *const XboxBuildDesc) -> HRESULT {
        victory_gpu::hwrt::rehydrate_batched2(list, num_descs, descs, std::ptr::null())
    }

    extern "system" fn rehydrate_cpu(_this: *mut c_void, _device: This, _desc: *const XboxBuildDesc) -> HRESULT {
        S_OK
    }

    extern "system" fn validate_rehydrate(_this: *mut c_void, _desc: *const XboxBuildDesc) -> HRESULT {
        S_OK
    }

    extern "system" fn cpu_validate(_this: *mut c_void, _list: This, _desc: *const XboxBuildDesc) {}

    /// Our function for the builder's export `name`.
    pub(super) fn export(name: &str) -> Option<usize> {
        Some(match name {
            "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z" => ctor as *const () as usize,
            "??1XboxBvhBuilder@@QEAA@XZ" => dtor as *const () as usize,
            "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z" => set_64bit_morton as *const () as usize,
            "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z" => {
                get_prebuild_info as *const () as usize
            }
            "?BuildRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@IPEBUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC@@@Z" => {
                build_single as *const () as usize
            }
            "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z" => {
                build_batched2 as *const () as usize
            }
            "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z" => {
                copy_as as *const () as usize
            }
            "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z" => {
                rehydrate_batched2 as *const () as usize
            }
            "?RehydrateRaytracingAccelerationStructureBatchedX@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z" => {
                rehydrate_batched as *const () as usize
            }
            "?RehydrateRaytracingAccelerationStructureX@XboxBvhBuilder@@QEAAJPEAUID3D12Device11@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z" => {
                rehydrate_cpu as *const () as usize
            }
            "?ValidateRehydrateAccelerationStructureBuildDesc@XboxBvhBuilder@@QEAAJPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z" => {
                validate_rehydrate as *const () as usize
            }
            "?CpuValidateResultX@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z" => {
                cpu_validate as *const () as usize
            }
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangles(index_format: u32, index_count: u32, vertex_count: u32) -> GeometryDesc {
        GeometryDesc {
            kind: TRIANGLES,
            flags: 0,
            transform: 0,
            index_format,
            vertex_format: 6,
            index_count,
            vertex_count,
            index_buffer: 0,
            vertex_start: 0,
            vertex_stride: 12,
        }
    }

    fn desc(kind: u32, flags: u32, count: u32, dest: u64, source: u64) -> BuildDesc {
        BuildDesc {
            dest,
            inputs: Inputs { kind, flags, count, layout: 0, descs: 0 },
            source,
            scratch: 0,
        }
    }

    #[test]
    fn builds_are_counted_by_level_and_kind() {
        let mut c = Counts::default();
        // A bottom level of two geometries, one indexed (R16), one not.
        let g = [triangles(57, 300, 50), triangles(NO_INDICES, 0, 30)];
        c.build(&desc(1, ALLOW_UPDATE | FAST_TRACE, 2, 0x100, 0), &g, 1);
        // Its refit in place, and one from another structure.
        c.build(&desc(1, ALLOW_UPDATE | PERFORM_UPDATE, 2, 0x100, 0x100), &g, 0);
        c.build(&desc(1, PERFORM_UPDATE | FAST_BUILD, 1, 0x200, 0x300), &g[..1], 0);
        // A top level of 40 instances.
        c.build(&desc(TOP, FAST_BUILD, 40, 0x400, 0), &[], 0);
        assert_eq!((c.bottom, c.bottom_refits, c.top, c.top_refits), (1, 2, 1, 0));
        assert_eq!(c.refits_elsewhere, 1);
        assert_eq!(c.geometries, 5);
        assert_eq!(c.triangles, 110 + 110 + 100);
        assert_eq!(c.refit_triangles, 210);
        assert_eq!(c.instances, 40);
        assert_eq!(c.largest, 110);
        assert_eq!((c.allow_update, c.fast_trace, c.fast_build, c.postbuild), (2, 1, 2, 1));
        let text = line(&c, 2.0);
        assert!(text.contains("bottom levels 0.5 built and 1.0 refitted"), "{text}");
        assert!(text.contains("20 instances"), "{text}");
    }

    #[test]
    fn geometry_descriptions_are_read_in_both_layouts() {
        let g = [triangles(57, 3, 3), triangles(57, 6, 6)];
        let mut i = Inputs { kind: 1, flags: 0, count: 2, layout: 0, descs: g.as_ptr() as u64 };
        // SAFETY: pointers to live descriptions.
        assert_eq!(unsafe { geometries(&i) }.len(), 2);
        let pointers = [&g[1] as *const GeometryDesc, std::ptr::null()];
        i.layout = 1;
        i.descs = pointers.as_ptr() as u64;
        // SAFETY: as above; the null one is skipped.
        let read = unsafe { geometries(&i) };
        assert_eq!(read.len(), 1);
        assert_eq!(read[0].index_count, 6);
        // A top level's are instance descriptions on the card: not read.
        i.kind = TOP;
        // SAFETY: not read.
        assert!(unsafe { geometries(&i) }.is_empty());
    }

    #[test]
    fn only_the_builders_entry_points_are_wrapped() {
        // (The probe is off in tests unless asked: nothing is wrapped.)
        if !on() {
            assert_eq!(wrap("XboxBvhBuilder.dll", NAMES[0], 0x1234), 0x1234);
        }
        assert_eq!(wrap("Other.dll", NAMES[0], 0x1234), 0x1234);
        assert_eq!(wrap("XboxBvhBuilder.dll", "?Other@@", 0x1234), 0x1234);
    }
}
