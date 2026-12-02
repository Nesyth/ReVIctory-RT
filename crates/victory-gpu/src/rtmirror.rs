//! Host ray-tracing structures mirroring the title's (`VICTORY_RT_MIRROR=1`):
//! native ray tracing. The title builds its structures with the console
//! SDK's builder (`XboxBvhBuilder.dll`), whose entry points take the standard
//! D3D12 descriptions (`victory-hle` `bvh_probe.rs` wraps them). Next to each
//! of the title's structures a host DXR structure is built in the same list,
//! at the same place:
//!
//! - a bottom level the title builds: from the host copies of the same
//!   vertex, index and transform memory; a refit refits the mirror; a copy
//!   (clone, compaction) copies it;
//! - a bottom level the title ships packed and rehydrates (the static world:
//!   no geometry is given): after the rehydration, a program of ours walks
//!   the unpacked nodes from the root (the arena pool, through the directory
//!   of title memory by address) and writes their triangles out; the mirror
//!   is built from those;
//! - a top level: its instances are copied with each bottom level's address
//!   swapped for its mirror's (a table of the mirrors by title address); an
//!   instance whose bottom level has no mirror gets a closed box around
//!   everything, so that a ray through it always hits.
//!
//! The mirror of a bottom level holds every triangle of the title's, opaque or
//! not, so a ray the mirrored top level does not hit hits nothing in the
//! title's either: with `VICTORY_RT_SHORTCUT=1` the translated node test asks
//! the host's ray query that at the top level's root and ends such a ray at
//! once (`victory-shader` `intersect.rs`). The host binds the latest mirrored
//! top level ([`scene`]).
//!
//! A log line every five seconds says what was mirrored and what not.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::{Interface, s};

use crate::host::HostList;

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

/// Whether structures are mirrored (`VICTORY_RT_MIRROR=1`).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_MIRROR").is_some_and(|v| v == "1"))
}

/// Which mirrors are made (`VICTORY_RT_MIRROR_PARTS`, a list of `dyn`,
/// `static`, `top`; unset: all): bit 0 bottom levels the title builds, 1
/// static ones (walked), 2 top levels.
fn parts() -> u32 {
    static PARTS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PARTS.get_or_init(|| match std::env::var("VICTORY_RT_MIRROR_PARTS") {
        Ok(v) => v.split(',').map(|p| match p.trim() {
            "dyn" => 1,
            "static" => 2,
            "top" => 4,
            _ => 0,
        }).fold(0, |a, b| a | b),
        Err(_) => 7,
    })
}

const PERFORM_UPDATE: u32 = 0x20;
const ALLOW_UPDATE: u32 = 0x1;
const INSTANCE_BYTES: u64 = 64;
/// The half size of the box that stands in for a bottom level without a
/// mirror (in the instance's own space).
const BOX: f32 = 1.0e6;
/// Bytes of the ring the static levels' triangles are written to.
const SOUP_RING: u64 = 512 << 20;
/// Bytes of a block the static levels' mirrors are placed in.
const POOL_BLOCK: u64 = 256 << 20;
/// Static levels walked and mirrored at most with one call of the builder,
/// and their triangle slots at most.
const WALKS_AT_ONCE: usize = 24;
const WALK_SLOTS_AT_ONCE: u64 = 2 << 20;
/// Bytes of the ring of upload memory (tables, jobs).
const UPLOAD_RING: u64 = 64 << 20;

struct Mirror {
    gpu: u64,
    bytes: u64,
    updatable: bool,
    /// The geometry it was built from (counts and formats), for refits.
    sig: u64,
    /// The vertex count given to DXR per geometry at the full build (past
    /// the title's when its indices reach further): a refit gives the same.
    vertex_counts: Vec<u32>,
    /// The frame from which top levels may name it: its buffer's first
    /// build has surely run by then (a list recorded later may run earlier,
    /// and a top level built over an unbuilt one hangs the card).
    ready: u64,
    /// Its own buffer (a dynamic level's); None in the pool.
    buffer: Option<ID3D12Resource>,
}

struct Top {
    /// The frame of its first build: shaders trace it from a few frames on,
    /// once that build has surely run.
    first: u64,
    tlas: ID3D12Resource,
    tlas_bytes: u64,
    instances: ID3D12Resource,
    instance_count: u64,
}

struct State {
    mirrors: HashMap<u64, Mirror>,
    tops: HashMap<u64, Top>,
    /// Changed whenever a mirror's address changes ([`table`]).
    version: u64,
    /// The table last uploaded: version, frame, GPU address, slot mask.
    table: Option<(u64, u64, u64, u32)>,
    /// Buffers let go of while lists in flight may still name them: kept.
    graveyard: Vec<ID3D12Resource>,
    scratch: Vec<Option<(ID3D12Resource, u64)>>,
    next_scratch: usize,
    /// The pool of static mirrors: blocks, and the fill of the last.
    pool: Vec<(ID3D12Resource, u64)>,
    pool_used: u64,
    soup: Option<(ID3D12Resource, u64)>,
    soup_at: u64,
    upload: Option<(ID3D12Resource, *mut u8, u64)>,
    upload_at: u64,
    /// The closed box's mirror, its vertices, the frame from which top
    /// levels may name it.
    stand_in: Option<(ID3D12Resource, u64, ID3D12Resource, u64)>,
    /// The empty top level, and the frame from which it may be bound.
    blank: Option<(ID3D12Resource, u64)>,
    /// What the walks found (static levels walked whole, given the box,
    /// triangles written), written by the card where the processor reads.
    walked: Option<(ID3D12Resource, *mut u32, u64)>,
    /// Rehydrated static levels waiting for their walk: a few go with each
    /// call of the builder ([`WALKS_AT_ONCE`]), not thousands in one list.
    pending: std::collections::VecDeque<(u64, u64)>,
    pending_set: std::collections::HashSet<u64>,
    programs: Option<Programs>,
    programs_failed: bool,
}

// SAFETY: Direct3D 12 objects are free-threaded; the mapping is ours, used
// under the lock.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// The top level shaders trace (`VICTORY_RT_SHORTCUT`): its title address,
/// its mirror's GPU address, the frame from which it may be traced.
static SCENE: Mutex<Option<(u64, u64, u64)>> = Mutex::new(None);

/// Frames after a top level's first build before shaders trace it.
const SETTLE_FRAMES: u64 = 3;

/// The top levels mirrored lately: title address, mirror, first build's
/// frame, last build's frame, instances.
static TOPS_LATELY: Mutex<Vec<(u64, u64, u64, u64, u64)>> = Mutex::new(Vec::new());

/// Up to four mirrored top levels a native walk may trace (built within the
/// last frames, their first build surely run), most instances first.
pub(crate) fn scenes() -> [Option<(u64, u64)>; 4] {
    let frame = crate::frame::current();
    let mut lately: Vec<(u64, u64, u64)> = TOPS_LATELY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|t| frame >= t.2 + SETTLE_FRAMES && t.3 + 8 >= frame)
        .map(|t| (t.0, t.1, t.4))
        .collect();
    lately.sort_by(|a, b| b.2.cmp(&a.2));
    std::array::from_fn(|k| lately.get(k).map(|t| (t.0, t.1)))
}

/// Dispatches bound with a scene, and without.
static BOUND: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Notes a dispatch that may trace (`scene`, as bound).
pub(crate) fn bound(scene: Option<(u64, u64)>) -> Option<(u64, u64)> {
    BOUND[usize::from(scene.is_none())].fetch_add(1, Ordering::Relaxed);
    scene
}

/// The GPU address of the shortcut's counts (`SLOT_RT_COUNTS`): 64 bytes
/// into the walk counts' buffer.
pub(crate) fn counts_gpu() -> Option<u64> {
    let gpu = COUNTS.load(Ordering::Relaxed);
    (gpu != 0).then_some(gpu)
}
static COUNTS: AtomicU64 = AtomicU64::new(0);

/// An empty top level, bound when there is no scene: a valid structure, so
/// that a ray query can never walk anything else.
static BLANK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The empty top level's GPU address, once built and run.
pub(crate) fn blank() -> Option<u64> {
    let gpu = BLANK.load(Ordering::Relaxed);
    (gpu != 0).then_some(gpu)
}

/// The latest mirrored top level (once its first build has surely run):
/// its title address and its mirror's GPU address. With the diagnostics
/// build, `VICTORY_AB=<s>,VICTORY_RT_SHORTCUT_LIVE` turns it off and on.
pub(crate) fn scene() -> Option<(u64, u64)> {
    #[cfg(feature = "diagnostics")]
    if crate::ab::pick("VICTORY_RT_SHORTCUT_LIVE") == Some(false) {
        return None;
    }
    let (title, gpu, from) = (*SCENE.lock().unwrap_or_else(|e| e.into_inner()))?;
    (crate::frame::current() >= from).then_some((title, gpu))
}

/// What happened since the start: see [`say`].
static STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
const BUILT: usize = 0;
const REFITTED: usize = 1;
const COPIES: usize = 2;
const TOPS: usize = 3;
const NO_COPY: usize = 4;
const REFUSED: usize = 5;
const BYTES: usize = 6;
const TRIANGLES: usize = 7;
const INSTANCES: usize = 8;
const TOPS_SKIPPED: usize = 9;
const STATIC: usize = 10;
const STATIC_SKIPPED: usize = 11;
const STATIC_TRIANGLES: usize = 12;
const STATIC_BYTES: usize = 13;

fn count(at: usize, n: u64) {
    STATS[at].fetch_add(n, Ordering::Relaxed);
}

fn lock() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn state(s: &mut Option<State>) -> &mut State {
    s.get_or_insert_with(|| State {
        mirrors: HashMap::new(),
        tops: HashMap::new(),
        version: 1,
        table: None,
        graveyard: Vec::new(),
        scratch: (0..64).map(|_| None).collect(),
        next_scratch: 0,
        pool: Vec::new(),
        pool_used: 0,
        soup: None,
        soup_at: 0,
        upload: None,
        upload_at: 0,
        stand_in: None,
        blank: None,
        walked: None,
        pending: std::collections::VecDeque::new(),
        pending_set: std::collections::HashSet::new(),
        programs: None,
        programs_failed: false,
    })
}

fn buffer(device: &ID3D12Device, bytes: u64, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let made = make_buffer(device, bytes, state)?;
    let what = if state == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE { "structure" } else { "work" };
    crate::host::name(&made, || format!("rt mirror {what} of {bytes} bytes"));
    Some(made)
}

fn make_buffer(device: &ID3D12Device, bytes: u64, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes.next_multiple_of(65536),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }.ok()?;
    made
}

/// A buffer the card writes and the processor reads (write-back memory of
/// the processor's), zeroed: the buffer, its mapping, its GPU address.
fn readable(device: &ID3D12Device, bytes: u64) -> Option<(ID3D12Resource, *mut u32, u64)> {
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
        Format: DXGI_FORMAT_UNKNOWN,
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
        let gpu = gpu_of(&made);
        Some((made, at.cast(), gpu))
    }
}

/// What the walks of static levels found: walked whole, given the box,
/// triangles written, and why the box: a page not in the pool, too long or
/// deep, not vertices.
fn walked() -> [u32; 28] {
    let guard = lock();
    let Some((_, at, _)) = guard.as_ref().and_then(|st| st.walked.as_ref()) else { return [0; 28] };
    // SAFETY: the mapping of three dwords or more, written by the card.
    std::array::from_fn(|k| unsafe { std::ptr::read_volatile(at.add(k)) })
}

fn gpu_of(b: &ID3D12Resource) -> u64 {
    // SAFETY: a live buffer.
    unsafe { b.GetGPUVirtualAddress() }
}

/// Host GPU address of title memory `[at, at + len)` in its host copy, made
/// current for `list`; None without a copy that holds all of it.
fn host_gpu(list: &HostList, at: u64, len: u64) -> Option<u64> {
    let s = crate::shadow::find_any(at, len.max(2))?;
    if s.left(at) < len {
        return None;
    }
    s.refresh(list, at, len);
    Some(s.gpu(at))
}

/// The index format DXR takes for the title's: the console's builder takes
/// the typeless ones too (R16_TYPELESS 53, R32_TYPELESS 39), DXR only
/// R16_UINT 57 and R32_UINT 42.
fn index_format(format: u32) -> u32 {
    match format {
        53 => 57,
        39 => 42,
        f => f,
    }
}

fn index_bytes(format: u32) -> u64 {
    match index_format(format) {
        57 => 2,
        42 => 4,
        _ => 0,
    }
}

fn uav_barrier(list: &ID3D12GraphicsCommandList4) {
    let all = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
        ..Default::default()
    };
    // SAFETY: an open list.
    unsafe { list.ResourceBarrier(&[all]) };
}

/// Runs `f` on the host list at the current place of title list `list`
/// (with written-down lists, `VICTORY_THIN`, the list ours replays it on,
/// once what came before is replayed); the list's own bindings are made
/// again before its next dispatch.
fn record(list: usize, f: impl FnOnce(&ID3D12GraphicsCommandList4, &HostList)) -> bool {
    let Some(back) = crate::list::thin::for_external(list as crate::object::This) else {
        once(2, "the builder's list has no host list");
        return false;
    };
    let mut done = false;
    crate::list::with_state(back, |host, state| {
        let Ok(list4) = (&*host.list).cast::<ID3D12GraphicsCommandList4>() else {
            once(1, "the host list has no ID3D12GraphicsCommandList4");
            return;
        };
        f(&list4, host);
        state.external_compute();
        done = true;
    });
    done
}

/// Says once why mirroring could not go on.
fn once(reason: usize, what: &str) {
    static SAID: [std::sync::atomic::AtomicBool; 8] = [const { std::sync::atomic::AtomicBool::new(false) }; 8];
    if !SAID[reason].swap(true, Ordering::Relaxed) {
        tracing::warn!("host ray-tracing mirrors (VICTORY_RT_MIRROR): {what}");
    }
}

fn device5() -> Option<(&'static crate::host::Host, ID3D12Device5)> {
    let host = crate::host::host()?;
    let d5 = host.device.cast::<ID3D12Device5>().ok()?;
    Some((host, d5))
}

impl State {
    fn scratch(&mut self, device: &ID3D12Device, bytes: u64) -> Option<u64> {
        let at = self.next_scratch;
        self.next_scratch = (self.next_scratch + 1) % self.scratch.len();
        if self.scratch[at].as_ref().is_none_or(|(_, b)| *b < bytes) {
            let made = buffer(device, bytes.max(256), D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
            if let Some((old, _)) = self.scratch[at].replace((made, bytes.max(256).next_multiple_of(65536))) {
                self.graveyard.push(old);
            }
        }
        self.scratch[at].as_ref().map(|(b, _)| gpu_of(b))
    }

    /// Drops the mirror of `dest` (its title structure was built anew and
    /// the mirror was not).
    fn forget(&mut self, dest: u64) {
        if let Some(old) = self.mirrors.remove(&dest) {
            self.version += 1;
            if let Some(b) = old.buffer {
                self.graveyard.push(b);
            }
        }
    }

    /// Sets the mirror of `dest`, letting go of what it replaces. A new
    /// buffer is named by top levels a few frames on.
    fn set(&mut self, dest: u64, mut m: Mirror) {
        let gpu = m.gpu;
        m.ready = crate::frame::current() + SETTLE_FRAMES;
        if let Some(old) = self.mirrors.insert(dest, m) {
            if old.gpu != gpu {
                self.version += 1;
            }
            if let Some(b) = old.buffer {
                self.graveyard.push(b);
            }
        } else {
            self.version += 1;
        }
    }

    /// `bytes` of the pool of static mirrors, 256-byte aligned.
    fn pool(&mut self, device: &ID3D12Device, bytes: u64) -> Option<u64> {
        let bytes = bytes.next_multiple_of(256);
        if bytes > POOL_BLOCK {
            let own = buffer(device, bytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
            let gpu = gpu_of(&own);
            self.graveyard.push(own);
            return Some(gpu);
        }
        if self.pool.is_empty() || self.pool_used + bytes > POOL_BLOCK {
            let block = buffer(device, POOL_BLOCK, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
            let gpu = gpu_of(&block);
            self.pool.push((block, gpu));
            self.pool_used = 0;
        }
        let (_, base) = self.pool.last()?;
        let at = base + self.pool_used;
        self.pool_used += bytes;
        Some(at)
    }

    /// `bytes` of upload memory, 256-byte aligned: where to write, GPU address.
    fn upload(&mut self, bytes: u64) -> Option<(*mut u8, u64)> {
        let bytes = bytes.next_multiple_of(256);
        if bytes > UPLOAD_RING {
            return None;
        }
        if self.upload.is_none() {
            let (b, at) = crate::host::host()?.later_shared_buffer(UPLOAD_RING)?;
            let gpu = gpu_of(&b);
            self.upload = Some((b, at, gpu));
        }
        if self.upload_at + bytes > UPLOAD_RING {
            self.upload_at = 0;
        }
        let (_, at, gpu) = self.upload.as_ref()?;
        let place = self.upload_at;
        self.upload_at += bytes;
        // SAFETY: inside the mapping.
        Some((unsafe { at.add(place as usize) }, gpu + place))
    }

    /// The table of the bottom levels' mirrors by title address, uploaded
    /// when it changed: its GPU address and slot mask.
    fn table(&mut self) -> Option<(u64, u32)> {
        let frame = crate::frame::current();
        if let Some((version, made, gpu, mask)) = self.table
            && version == self.version
            && (made == frame || self.mirrors.values().all(|m| m.ready <= made))
        {
            return Some((gpu, mask));
        }
        let slots = (self.mirrors.len() * 2).next_power_of_two().max(1024);
        let mut words = vec![0u32; slots * 4];
        let mask = (slots - 1) as u32;
        for (&title, m) in self.mirrors.iter().filter(|(_, m)| m.ready <= frame) {
            let mut slot = hash(title) & mask;
            while words[slot as usize * 4] | words[slot as usize * 4 + 1] != 0 {
                slot = (slot + 1) & mask;
            }
            let at = slot as usize * 4;
            words[at] = title as u32;
            words[at + 1] = (title >> 32) as u32;
            words[at + 2] = m.gpu as u32;
            words[at + 3] = (m.gpu >> 32) as u32;
        }
        let (place, gpu) = self.upload(words.len() as u64 * 4)?;
        // SAFETY: room for the words.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), place, words.len() * 4) };
        self.table = Some((self.version, frame, gpu, mask));
        Some((gpu, mask))
    }

    fn programs(&mut self, device: &ID3D12Device) -> Option<&Programs> {
        if self.programs.is_none() && !self.programs_failed {
            match Programs::new(device) {
                Ok(p) => self.programs = Some(p),
                Err(e) => {
                    self.programs_failed = true;
                    tracing::warn!(error = %e, "host ray-tracing mirrors: the programs of ours did not compile; no top levels or static levels");
                }
            }
        }
        self.programs.as_ref()
    }

    /// The closed box's mirror, built in `list` the first time.
    fn stand_in(&mut self, device: &ID3D12Device, device5: &ID3D12Device5, list: &ID3D12GraphicsCommandList4) -> Option<u64> {
        if let Some((_, gpu, _, ready)) = &self.stand_in {
            return (crate::frame::current() >= *ready).then_some(*gpu);
        }
        let corner = |i: u32| [if i & 1 != 0 { BOX } else { -BOX }, if i & 2 != 0 { BOX } else { -BOX }, if i & 4 != 0 { BOX } else { -BOX }];
        let vertices: Vec<f32> = CUBE.iter().flat_map(|&i| corner(i)).collect();
        let (up, place) = crate::host::host()?.later_shared_buffer(vertices.len() as u64 * 4)?;
        // SAFETY: room for them.
        unsafe { std::ptr::copy_nonoverlapping(vertices.as_ptr().cast::<u8>(), place, vertices.len() * 4) };
        let geometry = triangles(gpu_of(&up), 36, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE);
        let inputs = bottom_inputs(&geometry, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE);
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: descriptions alive for the call.
        unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let tlas = buffer(device, info.ResultDataMaxSizeInBytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
        let scratch = self.scratch(device, info.ScratchDataSizeInBytes)?;
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: gpu_of(&tlas),
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch,
        };
        uav_barrier(list);
        // SAFETY: an open list; live buffers.
        unsafe { list.BuildRaytracingAccelerationStructure(&desc, None) };
        uav_barrier(list);
        let gpu = gpu_of(&tlas);
        self.stand_in = Some((tlas, gpu, up, crate::frame::current() + SETTLE_FRAMES));
        // The empty top level, built here too.
        let empty = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: 0 },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: descriptions alive for the call.
        unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&empty, &mut info) };
        if let (Some(b), Some(scratch)) = (
            buffer(device, info.ResultDataMaxSizeInBytes.max(256), D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE),
            self.scratch(device, info.ScratchDataSizeInBytes),
        ) {
            let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: gpu_of(&b),
                Inputs: empty,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch,
            };
            // SAFETY: an open list; live buffers.
            unsafe { list.BuildRaytracingAccelerationStructure(&desc, None) };
            uav_barrier(list);
            self.blank = Some((b, crate::frame::current() + SETTLE_FRAMES));
        }
        None
    }
}

/// The closed box's 12 triangles by corner (corner `i`: bit 0 x, 1 y, 2 z).
const CUBE: [u32; 36] = [0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3];

/// The table's hash of a title address ([`Programs`]'s `slot_of` does the same).
fn hash(title: u64) -> u32 {
    let (lo, hi) = (title as u32, (title >> 32) as u32);
    let h = (lo >> 8) ^ (hi << 24) ^ (hi >> 8);
    let h = h.wrapping_mul(0x9E37_79B1);
    h ^ (h >> 15)
}

fn triangles(vertices: u64, count: u32, flags: D3D12_RAYTRACING_GEOMETRY_FLAGS) -> D3D12_RAYTRACING_GEOMETRY_DESC {
    D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: flags,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: 0,
                IndexFormat: DXGI_FORMAT_UNKNOWN,
                VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                IndexCount: 0,
                VertexCount: count,
                IndexBuffer: 0,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vertices, StrideInBytes: 12 },
            },
        },
    }
}

fn bottom_inputs(
    geometry: &D3D12_RAYTRACING_GEOMETRY_DESC,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: flags,
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geometry },
    }
}

/// Our three programs, with one root signature: 8 root constants (b0), raw
/// SRVs t0-t2, a raw UAV u0.
struct Programs {
    root: ID3D12RootSignature,
    /// A top level's instances with the mirrors' addresses.
    translate: ID3D12PipelineState,
    /// Fills a range with NaN (triangles that are not there).
    fill: ID3D12PipelineState,
    /// Walks unpacked static levels and writes their triangles.
    walk: ID3D12PipelineState,
}

const COMMON: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), SRV(t1), SRV(t2), UAV(u0), UAV(u1)"
cbuffer C : register(b0) { uint c0; uint c1; uint c2; uint c3; uint c4; uint c5; uint c6; uint c7; };
ByteAddressBuffer t0 : register(t0);
ByteAddressBuffer t1 : register(t1);
ByteAddressBuffer t2 : register(t2);
RWByteAddressBuffer u0 : register(u0);
RWByteAddressBuffer u1 : register(u1);
"#;

/// c0 count, c1 slot mask, c2/c3 the stand-in's address; t0 the title's
/// instances, t1 the table (key low, high, mirror low, high), u0 ours.
const TRANSLATE: &str = r#"
uint slot_of(uint lo, uint hi) {
    uint h = (lo >> 8) ^ (hi << 24) ^ (hi >> 8);
    h *= 0x9E3779B1u;
    return h ^ (h >> 15);
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= c0) return;
    uint4 a = t0.Load4(i * 64);
    uint4 b = t0.Load4(i * 64 + 16);
    uint4 c = t0.Load4(i * 64 + 32);
    uint4 d = t0.Load4(i * 64 + 48);
    uint vlo = 0, vhi = 0;
    if ((d.z | d.w) != 0) {
        vlo = c2; vhi = c3;
        uint slot = slot_of(d.z, d.w) & c1;
        [loop] for (uint n = 0; n <= c1; n++) {
            uint4 e = t1.Load4(slot * 16);
            if (e.x == d.z && e.y == d.w) { vlo = e.z; vhi = e.w; break; }
            if ((e.x | e.y) == 0) break;
            slot = (slot + 1) & c1;
        }
    }
    u0.Store4(i * 64, a);
    u0.Store4(i * 64 + 16, b);
    u0.Store4(i * 64 + 32, c);
    // Only DXR's instance flags (cull off, front counter-clockwise, force opaque, force non-opaque).
    u0.Store4(i * 64 + 48, uint4(d.x, (d.y & 0x00ffffffu) | (d.y & 0x0f000000u), vlo, vhi));
}
"#;

/// c0 first byte, c1 16-byte steps, c2 threads in all.
const FILL: &str = r#"
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    for (uint i = id.x; i < c1; i += c2) {
        u0.Store4(c0 + i * 16, uint4(0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000));
    }
}
"#;

/// c0 jobs; t0 the directory of title memory by address, t1 the arena pool
/// (copy 1), t2 the jobs (base low, high, first byte in u0, triangles at
/// most); u0 the triangles. A level that cannot be walked whole (a page not
/// in the pool, too many triangles, too deep) gets the closed box instead:
/// rays through it always hit.
const WALK: &str = r#"
static const uint CUBE[36] = { 0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3 };
static const uint TRI[12] = { 0, 1, 2, 1, 3, 2, 2, 3, 4, 2, 4, 0 };
// The byte in the pool of title address lo/hi, or ~0 when its page is not there.
uint at_of(uint lo, uint hi) {
    uint page = (lo >> 16) | (hi << 16);
    if (page >= (1u << 21)) return 0xffffffffu;
    uint2 e = t0.Load2(page * 8);
    if ((e.x & 0x7fffffffu) != 1) return 0xffffffffu;
    return e.y + (lo & 0xffffu);
}
void add(uint lo, uint hi, uint by, out uint rlo, out uint rhi) {
    rlo = lo + by;
    rhi = hi + (rlo < lo ? 1 : 0);
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= c0) return;
    uint4 job = t2.Load4(id.x * 16);
    uint blo = job.x, bhi = job.y, out_at = job.z, cap = job.w;
    bool whole = true;
    uint stack[64];
    uint sp = 0;
    uint hlo, hhi;
    add(blo, bhi, 48, hlo, hhi);
    uint h = at_of(hlo, hhi);
    uint why = 0;
    if (h == 0xffffffffu) { whole = false; why = 12; } else { stack[0] = t1.Load(h); sp = 1; }
    uint tris = 0;
    uint steps = 0;
    [loop] while (sp > 0 && whole) {
        steps++;
        if (steps > min(cap * 2 + 1024, 65536u)) { whole = false; why = 16; break; }
        sp--;
        uint p = stack[sp];
        uint kind = p & 7;
        if (kind >= 6) continue;
        uint nlo, nhi;
        add(blo, bhi, (p & ~7u) << 3, nlo, nhi);
        uint n = at_of(nlo, nhi);
        if (n == 0xffffffffu) { whole = false; why = 12; break; }
        if (kind >= 4) {
            uint4 children = t1.Load4(n);
            uint ch[4] = { children.x, children.y, children.z, children.w };
            [unroll] for (uint k = 0; k < 4; k++) {
                if (ch[k] != 0xffffffffu) {
                    if (sp >= 64) { whole = false; why = 16; } else { stack[sp] = ch[k]; sp++; }
                }
            }
        } else {
            if (tris >= cap) { whole = false; why = 16; break; }
            [unroll] for (uint v = 0; v < 3; v++) {
                uint3 xyz = t1.Load3(n + TRI[kind * 3 + v] * 12);
                float3 f = asfloat(xyz);
                // Not a vertex: NaN, infinity or past 1e7.
                if (!(all(abs(f) < 1.0e7))) { whole = false; why = 20; }
                u0.Store3(out_at + (tris * 3 + v) * 12, xyz);
            }
            if (!whole) break;
            tris++;
        }
    }
    uint was;
    u1.InterlockedAdd(whole ? 0 : 4, 1, was);
    if (!whole) u1.InterlockedAdd(why, 1, was);
    u1.InterlockedAdd(8, tris, was);
    if (!whole) {
        // The structure's bounds (header dwords 4-9: minimum, maximum), or
        // everything when they cannot be read.
        float3 lo = float3(-1.0e6, -1.0e6, -1.0e6), hi = float3(1.0e6, 1.0e6, 1.0e6);
        uint b = at_of(blo, bhi);
        if (b != 0xffffffffu) {
            float3 a = asfloat(t1.Load3(b + 16)), z = asfloat(t1.Load3(b + 28));
            if (all(abs(a) < 1.0e7) && all(abs(z) < 1.0e7) && all(a <= z)) { lo = a; hi = z; }
            else u1.InterlockedAdd(24, 1, was);
        }
        for (uint i = 0; i < 36; i++) {
            uint c = CUBE[i];
            float3 p = float3((c & 1) ? hi.x : lo.x, (c & 2) ? hi.y : lo.y, (c & 4) ? hi.z : lo.z);
            u0.Store3(out_at + i * 12, asuint(p));
        }
        // The rest of its slots stay NaN (filled before).
    }
}
"#;

impl Programs {
    fn new(device: &ID3D12Device) -> windows::core::Result<Programs> {
        let compile = |body: &str| -> windows::core::Result<ID3DBlob> {
            let source = format!("{COMMON}{body}");
            let mut code: Option<ID3DBlob> = None;
            let mut errors: Option<ID3DBlob> = None;
            // SAFETY: the source and names live through the call.
            let r = unsafe {
                D3DCompile(source.as_ptr().cast(), source.len(), s!("rtmirror"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, Some(&mut errors))
            };
            if let Err(e) = r {
                if let Some(errors) = errors {
                    // SAFETY: the blob's own bytes.
                    let text = unsafe { std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize()) };
                    tracing::warn!("host ray-tracing mirrors: {}", String::from_utf8_lossy(text));
                }
                return Err(e);
            }
            code.ok_or_else(windows::core::Error::empty)
        };
        let bytes = |b: &ID3DBlob| -> &[u8] {
            // SAFETY: the blob's own bytes, alive as long as it is.
            unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()) }
        };
        let translate = compile(TRANSLATE)?;
        let fill = compile(FILL)?;
        let walk = compile(WALK)?;
        // SAFETY: a root signature the compiler wrote.
        let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, bytes(&translate))? };
        let pso = |b: &ID3DBlob| -> windows::core::Result<ID3D12PipelineState> {
            let code = bytes(b);
            // SAFETY: descriptions alive for the call.
            unsafe {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
            }
        };
        Ok(Programs { translate: pso(&translate)?, fill: pso(&fill)?, walk: pso(&walk)?, root })
    }
}

/// The title asked `list` (a title list) for `builds`: their mirrors are
/// built in it.
pub fn build(list: usize, builds: &[RtBuild]) {
    if !on() {
        return;
    }
    say();
    let Some((host, device5)) = device5() else {
        once(0, "no host device with DXR");
        return;
    };
    record(list, |list4, host_list| {
        for b in builds {
            if b.top {
                if parts() & 4 != 0 {
                    say_instances(b);
                    mirror_top(&host.device, &device5, list4, host_list, b);
                }
            } else if parts() & 1 != 0 {
                mirror_bottom(&host.device, &device5, list4, host_list, b);
            }
        }
    });
    rehydrate(list, &[]);
}

fn mirror_bottom(device: &ID3D12Device, device5: &ID3D12Device5, list4: &ID3D12GraphicsCommandList4, list: &HostList, b: &RtBuild) {
    // One the host walks already is walked again (a refit moves its
    // vertices); one it cannot build from its description is walked.
    let walked = lock().as_ref().is_some_and(|st| st.mirrors.get(&b.dest).is_some_and(|m| m.buffer.is_none()));
    if walked || !build_bottom(device, device5, list4, list, b) {
        let triangles: u64 = b
            .geometries
            .iter()
            .map(|g| u64::from(if g.index_format == 0 { g.vertex_count } else { g.index_count }) / 3)
            .sum();
        let mut guard = lock();
        let st = state(&mut guard);
        if !walked {
            st.forget(b.dest);
        }
        if st.pending_set.insert(b.dest) {
            st.pending.push_back((b.dest, triangles));
        }
    }
}

/// The largest index of a geometry's index buffer, read from title memory
/// (None when it cannot be read).
fn largest_index(at: u64, count: u32, size: u64) -> Option<u32> {
    let bytes = (u64::from(count) * size) as usize;
    if bytes == 0 || bytes > 64 << 20 {
        return None;
    }
    let mut data = vec![0u8; bytes];
    crate::host::copy_mapped(data.as_mut_ptr(), at as *const u8, bytes, false);
    Some(if size == 2 {
        data.chunks_exact(2).map(|c| u32::from(u16::from_le_bytes([c[0], c[1]]))).max()?
    } else {
        data.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).max()?
    })
}

/// Says the first few geometries whose indices reach past what their
/// vertex memory's host copy holds.
fn say_reach(g: &RtGeometry, largest: u32, left: u64) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::info!(
            "host ray-tracing mirrors: a geometry's indices reach vertex {largest} of {} (stride {}): not mirrored{}",
            g.vertex_count,
            g.vertex_stride,
            if left > 0 { format!(" ({left} bytes in its host copy)") } else { String::new() }
        );
    }
}

/// The geometry's counts and formats in one number: a refit needs the same.
fn signature(b: &RtBuild) -> u64 {
    let mut h = b.geometries.len() as u64;
    for g in &b.geometries {
        for v in [u64::from(g.vertex_count), u64::from(g.index_count), u64::from(g.vertex_format), u64::from(g.index_format), g.vertex_stride, u64::from(g.transform != 0), u64::from(g.flags)] {
            h = (h ^ v).wrapping_mul(0x100_0000_01B3);
        }
    }
    h
}

/// Builds or refits the mirror of bottom level `b`; false when it could not.
fn build_bottom(device: &ID3D12Device, device5: &ID3D12Device5, list4: &ID3D12GraphicsCommandList4, list: &HostList, b: &RtBuild) -> bool {
    if b.geometries.is_empty() {
        count(REFUSED, 1);
        return false;
    }
    let sig = signature(b);
    // A refit gives DXR the vertex counts of the full build.
    let refit_counts = (b.flags & PERFORM_UPDATE != 0)
        .then(|| lock().as_ref().and_then(|st| st.mirrors.get(&b.dest).filter(|m| m.sig == sig).map(|m| m.vertex_counts.clone())))
        .flatten();
    let mut vertex_counts = Vec::with_capacity(b.geometries.len());
    let mut geometries = Vec::with_capacity(b.geometries.len());
    let mut tris = 0u64;
    for (k, g) in b.geometries.iter().enumerate() {
        let index_size = index_bytes(g.index_format);
        if g.index_format != 0 && index_size == 0 || g.vertex_count == 0 || g.vertex_stride == 0 {
            count(REFUSED, 1);
            return false;
        }
        // DXR reads the vertex each index names: all of them must be in the
        // host copy (the title's indices may reach past its vertex count).
        let mut vertex_count = g.vertex_count;
        if let Some(counts) = &refit_counts {
            vertex_count = counts.get(k).copied().unwrap_or(vertex_count);
        } else if g.index_format != 0 {
            let Some(largest) = largest_index(g.index_buffer, g.index_count, index_size) else {
                count(REFUSED, 1);
                return false;
            };
            // Indices past the vertex count: not plain vertices and indices
            // (a packed form): not mirrored, its triangles would be garbage.
            if largest >= vertex_count {
                say_reach(g, largest, 0);
                count(REFUSED, 1);
                return false;
            }
        }
        let vertex_bytes = g.vertex_stride * u64::from(vertex_count);
        let Some(vertex) = host_gpu(list, g.vertex_start, vertex_bytes) else {
            count(NO_COPY, 1);
            return false;
        };
        vertex_counts.push(vertex_count);
        let index = if g.index_format == 0 {
            0
        } else {
            match host_gpu(list, g.index_buffer, index_size * u64::from(g.index_count)) {
                Some(a) => a,
                None => {
                    count(NO_COPY, 1);
                    return false;
                }
            }
        };
        let transform = if g.transform == 0 {
            0
        } else {
            match host_gpu(list, g.transform, 48) {
                // DXR takes a transform on 16 bytes only.
                Some(a) if a % 16 == 0 => a,
                Some(_) => {
                    count(REFUSED, 1);
                    return false;
                }
                None => {
                    count(NO_COPY, 1);
                    return false;
                }
            }
        };
        tris += u64::from(if g.index_format == 0 { g.vertex_count } else { g.index_count }) / 3;
        geometries.push(D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(g.flags as i32),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: transform,
                    IndexFormat: DXGI_FORMAT(index_format(g.index_format) as i32),
                    VertexFormat: DXGI_FORMAT(g.vertex_format as i32),
                    IndexCount: g.index_count,
                    VertexCount: vertex_count,
                    IndexBuffer: index,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vertex, StrideInBytes: g.vertex_stride },
                },
            },
        });
    }
    let mut guard = lock();
    let st = state(&mut guard);
    let existing = st.mirrors.get(&b.dest).map(|m| (m.bytes, m.updatable && m.sig == sig));
    // A refit of the mirror in place: only from itself, with the same geometry.
    let from_itself = b.source == 0 || b.source == b.dest;
    let update = b.flags & PERFORM_UPDATE != 0 && from_itself && existing.is_some_and(|(_, u)| u);
    let flags = if update { b.flags } else { b.flags & !PERFORM_UPDATE };
    let mut inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags as i32),
        NumDescs: geometries.len() as u32,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geometries.as_ptr() },
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: descriptions alive for the call.
    unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
    if info.ResultDataMaxSizeInBytes == 0 {
        count(REFUSED, 1);
        return false;
    }
    let mut update = update;
    if existing.is_none_or(|(bytes, _)| bytes < info.ResultDataMaxSizeInBytes) {
        let Some(made) = buffer(device, info.ResultDataMaxSizeInBytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE) else {
            count(REFUSED, 1);
            return false;
        };
        count(BYTES, info.ResultDataMaxSizeInBytes);
        let gpu = gpu_of(&made);
        st.set(
            b.dest,
            Mirror { gpu, bytes: info.ResultDataMaxSizeInBytes, updatable: flags & ALLOW_UPDATE != 0, sig, vertex_counts: vertex_counts.clone(), ready: 0, buffer: Some(made) },
        );
        update = false;
        inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS((flags & !PERFORM_UPDATE) as i32);
    }
    if !update && let Some(m) = st.mirrors.get_mut(&b.dest) {
        m.sig = sig;
        m.updatable = flags & ALLOW_UPDATE != 0;
        m.vertex_counts = vertex_counts;
    }
    let Some(gpu) = st.mirrors.get(&b.dest).map(|m| m.gpu) else { return false };
    let scratch_bytes = if update { info.UpdateScratchDataSizeInBytes } else { info.ScratchDataSizeInBytes };
    let Some(scratch) = st.scratch(device, scratch_bytes) else {
        count(REFUSED, 1);
        return false;
    };
    let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: gpu,
        Inputs: inputs,
        SourceAccelerationStructureData: if update { gpu } else { 0 },
        ScratchAccelerationStructureData: scratch,
    };
    // The title's own dispatches before the build (skinning) write the
    // vertices it reads: all of them done first.
    uav_barrier(list4);
    // SAFETY: an open list; live buffers; descriptions alive for the call.
    unsafe { list4.BuildRaytracingAccelerationStructure(&desc, None) };
    uav_barrier(list4);
    count(if update { REFITTED } else { BUILT }, 1);
    count(TRIANGLES, tris);
    true
}

fn mirror_top(device: &ID3D12Device, device5: &ID3D12Device5, list4: &ID3D12GraphicsCommandList4, list: &HostList, b: &RtBuild) {
    let n = u64::from(b.count);
    if b.layout != 0 || n == 0 || b.instances == 0 {
        count(TOPS_SKIPPED, 1);
        return;
    }
    let Some(source) = host_gpu(list, b.instances, n * INSTANCE_BYTES) else {
        count(TOPS_SKIPPED, 1);
        count(NO_COPY, 1);
        return;
    };
    let mut guard = lock();
    let st = state(&mut guard);
    let Some(stand_in) = st.stand_in(device, device5, list4) else {
        count(TOPS_SKIPPED, 1);
        return;
    };
    if let Some((b, from)) = &st.blank
        && crate::frame::current() >= *from
    {
        BLANK.store(gpu_of(b), Ordering::Relaxed);
    }
    let Some((table, mask)) = st.table() else {
        count(TOPS_SKIPPED, 1);
        return;
    };
    let inputs = |instances: u64| D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS((b.flags & !PERFORM_UPDATE & !ALLOW_UPDATE) as i32),
        NumDescs: b.count,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: instances },
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: descriptions alive for the call.
    unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs(0), &mut info) };
    let fits = st.tops.get(&b.dest).is_some_and(|t| t.tlas_bytes >= info.ResultDataMaxSizeInBytes && t.instance_count >= n);
    if !fits {
        let (Some(tlas), Some(instances)) = (
            buffer(device, info.ResultDataMaxSizeInBytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE),
            buffer(device, n * INSTANCE_BYTES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ) else {
            count(TOPS_SKIPPED, 1);
            return;
        };
        count(BYTES, info.ResultDataMaxSizeInBytes);
        let first = crate::frame::current();
        if let Some(old) = st.tops.insert(b.dest, Top { first, tlas, tlas_bytes: info.ResultDataMaxSizeInBytes, instances, instance_count: n }) {
            st.graveyard.push(old.tlas);
            st.graveyard.push(old.instances);
        }
    }
    let Some(scratch) = st.scratch(device, info.ScratchDataSizeInBytes) else {
        count(TOPS_SKIPPED, 1);
        return;
    };
    let Some(programs) = st.programs(device) else {
        count(TOPS_SKIPPED, 1);
        return;
    };
    let (root, translate) = (programs.root.clone(), programs.translate.clone());
    let Some(top) = st.tops.get(&b.dest) else { return };
    let (tlas, instances, first) = (gpu_of(&top.tlas), gpu_of(&top.instances), top.first);
    let constants = [b.count, mask, stand_in as u32, (stand_in >> 32) as u32, 0, 0, 0, 0];
    uav_barrier(list4);
    // SAFETY: an open list; live buffers; our root signature and program.
    unsafe {
        list4.SetComputeRootSignature(&root);
        list4.SetPipelineState(&translate);
        list4.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
        list4.SetComputeRootShaderResourceView(1, source);
        list4.SetComputeRootShaderResourceView(2, table);
        list4.SetComputeRootShaderResourceView(3, table);
        list4.SetComputeRootUnorderedAccessView(4, instances);
        list4.SetComputeRootUnorderedAccessView(5, instances);
        list4.Dispatch(b.count.div_ceil(64), 1, 1);
    }
    uav_barrier(list4);
    let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: tlas,
        Inputs: inputs(instances),
        SourceAccelerationStructureData: 0,
        ScratchAccelerationStructureData: scratch,
    };
    // SAFETY: an open list; live buffers.
    unsafe { list4.BuildRaytracingAccelerationStructure(&desc, None) };
    uav_barrier(list4);
    drop(guard);
    {
        let frame = crate::frame::current();
        let mut lately = TOPS_LATELY.lock().unwrap_or_else(|e| e.into_inner());
        lately.retain(|t| t.3 + 64 >= frame && t.0 != b.dest || t.0 == b.dest && t.1 == tlas);
        match lately.iter_mut().find(|t| t.0 == b.dest) {
            Some(t) => {
                t.3 = frame;
                t.4 = n;
            }
            None => lately.push((b.dest, tlas, first, frame, n)),
        }
    }
    {
        // The scene: the top level with the most instances built lately (the
        // title builds several a frame; the small ones are not the world).
        static BEST: Mutex<(u64, u64)> = Mutex::new((0, 0));
        let frame = crate::frame::current();
        let mut best = BEST.lock().unwrap_or_else(|e| e.into_inner());
        if frame > best.1 + 2 || n >= best.0 {
            *best = (n, frame);
            *SCENE.lock().unwrap_or_else(|e| e.into_inner()) = Some((b.dest, tlas, first + SETTLE_FRAMES));
        }
    }
    count(TOPS, 1);
    count(INSTANCES, n);
    static SAID: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    if frame > 1500 && SAID.fetch_add(1, Ordering::Relaxed) < 24 {
        tracing::info!("host ray-tracing mirrors: frame {frame}: top level {:#x}, {n} instances, flags {:#x}", b.dest, b.flags);
    }
}

/// The title copies structure `source` to `dest` (`mode`: 0 clone, 1
/// compaction, ...): the mirror follows as a clone.
pub fn copy(list: usize, dest: u64, source: u64) {
    if !on() {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    {
        let guard = lock();
        if guard.as_ref().is_none_or(|s| !s.mirrors.contains_key(&source)) {
            return;
        }
    }
    record(list, |list4, _| {
        let mut guard = lock();
        let st = state(&mut guard);
        let Some((bytes, from, updatable, sig, counts)) =
            st.mirrors.get(&source).map(|m| (m.bytes, m.gpu, m.updatable, m.sig, m.vertex_counts.clone()))
        else {
            return;
        };
        if st.mirrors.get(&dest).is_none_or(|m| m.bytes < bytes || m.buffer.is_none()) {
            let Some(made) = buffer(&host.device, bytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE) else { return };
            count(BYTES, bytes);
            let gpu = gpu_of(&made);
            st.set(dest, Mirror { gpu, bytes, updatable, sig: 0, vertex_counts: Vec::new(), ready: 0, buffer: Some(made) });
        }
        if let Some(m) = st.mirrors.get_mut(&dest) {
            m.sig = sig;
            m.updatable = updatable;
            m.vertex_counts = counts;
        }
        let Some(to) = st.mirrors.get(&dest).map(|m| m.gpu) else { return };
        uav_barrier(list4);
        // SAFETY: an open list; live mirrors.
        unsafe { list4.CopyRaytracingAccelerationStructure(to, from, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE) };
        uav_barrier(list4);
        count(COPIES, 1);
    });
}

/// The title had `list` rehydrate the packed structures `(address,
/// triangles)` (the triangles its geometry descriptions count): after it,
/// their mirrors are made from the unpacked nodes, which hold the vertices
/// themselves (the descriptions' vertex and index memory is the title's
/// packed form, not plain vertices and indices).
pub fn rehydrate(list: usize, structures: &[(u64, u64)]) {
    if !on() || parts() & 2 == 0 && !structures.is_empty() {
        return;
    }
    {
        let mut guard = lock();
        let st = state(&mut guard);
        for &(title, triangles) in structures {
            if st.pending_set.insert(title) {
                st.pending.push_back((title, triangles));
            }
        }
        if st.pending.is_empty() {
            return;
        }
    }
    let structures = &[] as &[(u64, u64)];
    let Some((host, device5)) = device5() else { return };
    let Some((directory, arena)) = crate::memory::directory_and_arena() else {
        count(STATIC_SKIPPED, structures.len() as u64);
        once(3, "static levels not mirrored: no title memory by address yet");
        return;
    };
    if arena == 0 {
        count(STATIC_SKIPPED, structures.len() as u64);
        once(4, "static levels not mirrored: no arena pool (copy 1)");
        return;
    }
    let device = &host.device;
    record(list, |list4, _| {
        let mut guard = lock();
        let st = state(&mut guard);
        let Some(programs) = st.programs(device) else {
            count(STATIC_SKIPPED, structures.len() as u64);
            return;
        };
        let (root, fill, walk) = (programs.root.clone(), programs.fill.clone(), programs.walk.clone());
        if st.soup.is_none() {
            let Some(soup) = buffer(device, SOUP_RING, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) else {
                count(STATIC_SKIPPED, structures.len() as u64);
                return;
            };
            let gpu = gpu_of(&soup);
            st.soup = Some((soup, gpu));
        }
        let Some(soup) = st.soup.as_ref().map(|s| s.1) else { return };
        if st.walked.is_none() {
            let Some(made) = readable(device, 256) else {
                count(STATIC_SKIPPED, structures.len() as u64);
                return;
            };
            COUNTS.store(made.2 + 64, Ordering::Relaxed);
            st.walked = Some(made);
        }
        let Some(walked) = st.walked.as_ref().map(|w| w.2) else { return };
        // Jobs in batches that fit the ring in one run.
        let mut jobs: Vec<(u64, u64, u32)> = Vec::new();
        let mut batch_start = st.soup_at;
        let flush = |st: &mut State, jobs: &mut Vec<(u64, u64, u32)>, batch_start: u64| {
            if jobs.is_empty() {
                return;
            }
            let end = jobs.last().map_or(batch_start, |j| j.1 + (u64::from(j.2) * 36).next_multiple_of(16));
            let mut words = Vec::with_capacity(jobs.len() * 4);
            for &(title, at, cap) in jobs.iter() {
                words.extend([title as u32, (title >> 32) as u32, at as u32, cap]);
            }
            let Some((place, table)) = st.upload(words.len() as u64 * 4) else {
                count(STATIC_SKIPPED, jobs.len() as u64);
                jobs.clear();
                return;
            };
            // SAFETY: room for the words.
            unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), place, words.len() * 4) };
            let quads = ((end - batch_start) / 16) as u32;
            let groups = quads.div_ceil(64).clamp(1, 65535);
            let fill_constants = [batch_start as u32, quads, groups * 64, 0, 0, 0, 0, 0];
            let walk_constants = [jobs.len() as u32, 0, 0, 0, 0, 0, 0, 0];
            uav_barrier(list4);
            // SAFETY: an open list; live buffers; our root signature and programs.
            unsafe {
                list4.SetComputeRootSignature(&root);
                list4.SetPipelineState(&fill);
                list4.SetComputeRoot32BitConstants(0, 8, fill_constants.as_ptr().cast(), 0);
                list4.SetComputeRootShaderResourceView(1, directory);
                list4.SetComputeRootShaderResourceView(2, arena);
                list4.SetComputeRootShaderResourceView(3, table);
                list4.SetComputeRootUnorderedAccessView(4, soup);
                list4.SetComputeRootUnorderedAccessView(5, walked);
                list4.Dispatch(groups, 1, 1);
            }
            uav_barrier(list4);
            // SAFETY: as above.
            unsafe {
                list4.SetPipelineState(&walk);
                list4.SetComputeRoot32BitConstants(0, 8, walk_constants.as_ptr().cast(), 0);
                list4.Dispatch((jobs.len() as u32).div_ceil(64), 1, 1);
            }
            uav_barrier(list4);
            for &(title, at, cap) in jobs.iter() {
                let geometry = triangles(soup + at, cap * 3, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE);
                let inputs = bottom_inputs(&geometry, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE);
                let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                // SAFETY: descriptions alive for the call.
                unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
                let again = st.mirrors.get(&title).filter(|m| m.buffer.is_none() && m.bytes >= info.ResultDataMaxSizeInBytes).map(|m| m.gpu);
                let place = match again {
                    Some(gpu) => Some(gpu),
                    None => st.pool(device, info.ResultDataMaxSizeInBytes),
                };
                let (Some(dest), Some(scratch)) = (place, st.scratch(device, info.ScratchDataSizeInBytes)) else {
                    count(STATIC_SKIPPED, 1);
                    continue;
                };
                let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: dest,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch,
                };
                uav_barrier(list4);
                // SAFETY: an open list; live buffers.
                unsafe { list4.BuildRaytracingAccelerationStructure(&desc, None) };
                if again.is_none() {
                    st.set(title, Mirror { gpu: dest, bytes: info.ResultDataMaxSizeInBytes, updatable: false, sig: 0, vertex_counts: Vec::new(), ready: 0, buffer: None });
                }
                count(STATIC, 1);
                count(STATIC_TRIANGLES, u64::from(cap));
                count(STATIC_BYTES, info.ResultDataMaxSizeInBytes);
            }
            uav_barrier(list4);
            jobs.clear();
        };
        let _ = structures;
        let (mut taken, mut slots) = (0usize, 0u64);
        while taken < WALKS_AT_ONCE && slots < WALK_SLOTS_AT_ONCE {
            let Some((title, triangles)) = st.pending.pop_front() else { break };
            st.pending_set.remove(&title);
            taken += 1;
            if triangles == 0 || title == 0 {
                count(STATIC_SKIPPED, 1);
                continue;
            }
            // Room for the box when a walk fails, and some slack.
            let cap = (triangles + triangles / 8 + 12).clamp(12, 1 << 18) as u32;
            slots += u64::from(cap);
            let bytes = (u64::from(cap) * 36).next_multiple_of(16);
            if bytes > SOUP_RING {
                count(STATIC_SKIPPED, 1);
                continue;
            }
            if st.soup_at + bytes > SOUP_RING {
                flush(st, &mut jobs, batch_start);
                st.soup_at = 0;
                batch_start = 0;
            }
            jobs.push((title, st.soup_at, cap));
            st.soup_at += bytes;
        }
        flush(st, &mut jobs, batch_start);
    });
    say();
}

/// The first top levels' first instances as title memory holds them now.
fn say_instances(b: &RtBuild) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if b.instances == 0 || SAID.fetch_add(1, Ordering::Relaxed) >= 3 {
        return;
    }
    let mut words = [0u32; 32];
    crate::host::copy_mapped(words.as_mut_ptr().cast(), b.instances as *const u8, 128, false);
    let floats: Vec<String> = words[..12].iter().map(|w| format!("{:.3}", f32::from_bits(*w))).collect();
    tracing::info!(
        "host ray-tracing mirrors: top level {:#x}, {} instances at {:#x} (layout {}, flags {:#x}); the first: transform [{}], id/mask {:#x}, flags {:#x}, structure {:#x}; the second's structure {:#x}",
        b.dest,
        b.count,
        b.instances,
        b.layout,
        b.flags,
        floats.join(" "),
        words[12],
        words[13],
        u64::from(words[14]) | u64::from(words[15]) << 32,
        u64::from(words[30]) | u64::from(words[31]) << 32
    );
}

fn say() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    let (structures, tops) = lock().as_ref().map_or((0, 0), |st| (st.mirrors.len(), st.tops.len()));
    let scene = scene().map_or(0, |s| s.0);
    let w = walked();
    let [whole, boxed, walked_triangles, not_pooled, too_long, not_vertices, unbounded] = [w[0], w[1], w[2], w[3], w[4], w[5], w[6]];
    let (queries, misses, in_scene, at_root, root_word, offset) = (w[16], w[17], w[18], w[19], w[20], w[21]);
    let (tests, box_tests, told_low, with_scene_tests, node_high, node_low) = (w[22], w[23], w[24], w[25], w[26], w[27]);
    let [with_scene, without] = [BOUND[0].load(Ordering::Relaxed), BOUND[1].load(Ordering::Relaxed)];
    tracing::info!(
        "host ray-tracing mirrors (VICTORY_RT_MIRROR): {structures} bottom levels, {tops} top levels, {} MB of own buffers; \
         dynamic: built {} refitted {} ({} triangles), copies {}; static: {} mirrored ({} triangle slots, {} MB), {} not, \
         walked whole {whole} ({walked_triangles} triangles), given the box {boxed} ({not_pooled} a page not in the pool, {too_long} too long or deep, {not_vertices} not vertices; {unbounded} of the boxes without bounds); \
         top levels built {} ({} instances), {} not; skipped: {} without a host copy of their memory, {} format or host refusal; \
         scene {scene:#x}; dispatches that may trace bound with a scene {with_scene}, without {without}; \
         shortcut queries {queries}, rays that hit nothing {misses}; box tests in the scene {in_scene}, at its root {at_root} \
         (the last root pointer {root_word:#x}, node offset {offset:#x}); node tests {tests}, box tests {box_tests}, with a scene {with_scene_tests}, the largest scene low word {told_low:#x}, the largest node high word {node_high:#x}, low {node_low:#x}",
        s[BYTES] >> 20,
        s[BUILT],
        s[REFITTED],
        s[TRIANGLES],
        s[COPIES],
        s[STATIC],
        s[STATIC_TRIANGLES],
        s[STATIC_BYTES] >> 20,
        s[STATIC_SKIPPED],
        s[TOPS],
        s[INSTANCES],
        s[TOPS_SKIPPED],
        s[NO_COPY],
        s[REFUSED],
    );
}
