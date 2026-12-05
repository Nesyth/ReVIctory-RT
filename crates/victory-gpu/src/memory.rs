//! Title memory by address, for translated shaders that read and write
//! through raw 40-bit addresses (`victory_shader::emit::SLOT_MEMORY`: the
//! console's ray-tracing structure builder and the programs that walk its
//! structures; the structures themselves lie in plain title memory, in no
//! buffer object).
//!
//! A 64 KiB page in a title buffer that holds all of it is in that buffer's
//! copy ([`crate::shadow`]), which every other access uses. A page outside
//! buffers has a page of its own in an **arena**: memory of ours with a copy
//! on the card ([`crate::shadow::by_address`]). The streamed structures lie
//! anywhere between other data (6.6 GB of title memory in 4 MiB windows, run
//! light-1; 8 GB in windows of 256 KiB, light-2), so a page is what is kept.
//!
//! This module keeps what a shader needs to find the pages:
//!
//! - the **directory**: per 64 KiB page of title address space the number
//!   of the copy that holds the page (0: none) and the page's byte offset
//!   in it; one for all lists, entries only ever go from empty to filled.
//!   The CPU writes it in memory of its own and shaders read a copy of that
//!   on the card, brought up to date as title memory is (over the bus, every
//!   step of every ray waited for it);
//! - per view heap a run of slots with a raw unordered access view of each
//!   numbered copy (slot 0 of the run: a null view, for pages without a
//!   copy);
//! - the **faults**: the page numbers shaders found empty, read back here
//!   once a frame, so the pages are there from the next frame on. A pointer a
//!   shader takes out of memory cannot be known before it runs.
//!
//! **A page that is not there when a shader touches it is a lost access**:
//! the read gives 0, the store is dropped, and the fault note only helps
//! the next frame. For the structure builder that is the same as a dropped
//! stage, so before one of its dispatches the host makes ready what it can
//! see the dispatch name:
//!
//! - 256 KiB from each root view outside buffers, and where title memory has a
//!   packed ("dehydrated") structure there, all of it: the title ships its
//!   structures packed, and the builder's rehydration stages unpack each in
//!   place once it is streamed in;
//! - 4 MiB from each unordered access view outside buffers (structures built);
//! - the page of each pair of root constants that is a title address and of
//!   each root constant that is one in 256-byte units;
//! - the first page of every structure a list's upload memory names
//!   (a top-level build's instances).
//!
//! **What comes back to title memory**: what the builder stores in title
//! buffers of at most [`BACK`] bytes it names (the sizes the title reads to
//! make a structure smaller). Structures and scratch memory stay on the card
//! (the first whole run of the builder wrote garbage over the title's
//! objects). So an arena's page is the only place a structure is whole, and
//! title memory must not go over it: of a page the title wrote only the
//! dwords that changed since they were last taken go up. A packed structure
//! goes up whole when the builder comes to it, whatever is known of it: the
//! same bytes streamed in again do not differ from those last taken, and the
//! card holds them unpacked (run light-3: a quarter of the structures
//! unpacked a second time, into garbage all over their neighbours).
//!
//! **Stores are bounded**: a structure the builder misreads makes it store
//! anywhere. Pages of title buffers take its stores only once one of its
//! dispatches was given that buffer as an unordered access view (its scratch
//! memory, its results); what else a store reaches is an arena's.
//!
//! A packed structure is gone when title memory has no header of it any more
//! (looked at over [`SWEEP`] frames); the pages it alone has are given back.
//!
//! shortcut: a page held for anything else is kept for the rest of the run.
//! shortcut: pages a list does not name are looked at again in turn, over
//! [`SWEEP`] frames.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use victory_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES, MEMORY_READ_ONLY};
use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::host::HostHeap;
use crate::host::{HostList, host};
use crate::shadow::Shadow;

/// Copies that can be numbered (the run of heap slots is one longer).
const COPIES: u32 = (1 << 12) - 1;
/// A directory page.
const PAGE: u64 = 1 << 16;
/// An arena's bytes.
const ARENA: u64 = 64 << 20;
/// Chunks of [`ARENA`] backed into a single reserved buffer (`32 * 64 MiB = 2 GiB`).
/// Keeping all arenas in one descriptor heap slot eliminates AMD's multi-iteration
/// non-uniform descriptor waterfall loop on every ray-tracing node load.
const ARENA_POOL_CHUNKS: usize = 32;
const ARENA_POOL_BYTES: u64 = ARENA * ARENA_POOL_CHUNKS as u64;

/// Whether BVH arenas are mapped as 64 MiB tiles into a shared 2 GiB reserved
/// raw-UAV buffer (`VICTORY_BVH_ONE_ARENA`, on; `0`: one buffer per arena).
fn one_arena() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_ONE_ARENA").is_none_or(|v| v != "0"))
}
/// `VICTORY_MEMORY_EVICT_FRAMES=<n>` (off without it): a page taken for a
/// view that is only read (the builder's input, a reading program's view),
/// that no packed structure has bytes in and no builder was given to write, is
/// given back when no list named it for `n` frames. What it held is the
/// title's own bytes, so it can be taken again; a shader that still finds
/// it by a pointer notes a fault, and the page is back the frame after.
fn evict_frames() -> Option<u64> {
    static FRAMES: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *FRAMES.get_or_init(|| {
        let n = std::env::var("VICTORY_MEMORY_EVICT_FRAMES").ok()?.trim().parse::<u64>().ok().filter(|&n| n > 0)?;
        tracing::info!(frames = n, "title memory by address: pages only read are given back when unnamed that long (VICTORY_MEMORY_EVICT_FRAMES)");
        Some(n)
    })
}
/// `VICTORY_MEMORY_EVICT_ABOVE_MB` (2048): [`evict_frames`] gives pages back
/// only while more than this is held, in pages.
fn evict_above() -> usize {
    static PAGES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGES.get_or_init(|| {
        let mb = std::env::var("VICTORY_MEMORY_EVICT_ABOVE_MB").ok().and_then(|v| v.trim().parse::<usize>().ok());
        (mb.unwrap_or(2048) << 20) / PAGE as usize
    })
}
/// Pages per MiB.
const PAGES_PER_MIB: usize = ((1 << 20) / PAGE) as usize;

/// The card's memory in MiB (`0` when not known).
fn card_mb() -> u64 {
    crate::host::dedicated_vram_mb()
}

/// Pages of title memory by address held at most: `MOST` (3 GiB), or what a
/// small card can spare — 512 MiB up to 6 GiB of card memory, 1,024 MiB up
/// to 9 GiB. `VICTORY_RT_MEMORY_MB` overrides (256 to 3,072 MiB).
fn most_pages() -> usize {
    static PAGES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGES.get_or_init(|| {
        let asked = std::env::var("VICTORY_RT_MEMORY_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        most_pages_for(card_mb(), asked)
    })
}

fn most_pages_for(card_mb: u64, asked_mb: Option<u64>) -> usize {
    let mb = if let Some(mb) = asked_mb {
        mb.clamp(256, 3072)
    } else {
        match card_mb {
            1..=6144 => 512,
            6145..=9216 => 1024,
            _ => (MOST as u64 * PAGE) >> 20,
        }
    };
    mb as usize * PAGES_PER_MIB
}

/// Free pages there are, at least, when a list is recorded: `SPARE` (1,024),
/// or 256 on a card of 9 GiB or less.
fn spare_pages() -> usize {
    spare_pages_for(card_mb())
}

fn spare_pages_for(card_mb: u64) -> usize {
    match card_mb {
        1..=9216 => 256,
        _ => SPARE,
    }
}

/// Pages of arena held from the faults, of one frame and in all, at most:
/// `VICTORY_BVH_FAULTS_ALL` overrides; otherwise 128 MiB up to 6 GiB of card
/// memory, 256 MiB up to 9 GiB, and 512 MiB above.
fn fault_pages_all() -> usize {
    static PAGES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGES.get_or_init(|| {
        let asked = std::env::var("VICTORY_BVH_FAULTS_ALL").ok().and_then(|v| v.trim().parse::<usize>().ok());
        fault_pages_for(card_mb(), asked)
    })
}

fn fault_pages_for(card_mb: u64, asked: Option<usize>) -> usize {
    if let Some(pages) = asked {
        return pages.min(MOST);
    }
    let mb = match card_mb {
        1..=6144 => 128,
        6145..=9216 => 256,
        _ => 512,
    };
    mb * PAGES_PER_MIB
}
/// What is compared at a time.
const PIECE: usize = 4096;
/// Pages held, at most (3 GiB).
const MOST: usize = 3 << 14;
/// Bit 0 of a page's VA table entry: set when `page + 1` is mapped at
/// `va + PAGE` (contiguous in GPU VA space), letting AMD hardware BVH
/// traversal send straddling 64-byte nodes directly to hardware.
const NEXT_PAGE_CONTIGUOUS: u64 = 1;
/// Pages of title memory with small title buffers in them, at most.
const WINDOWS: usize = 512;
/// The biggest packed structure taken for one.
const PACKED: u64 = 64 << 20;
/// For so many frames what a page holds may still be on its way.
const YOUNG: u64 = 4;
/// Free pages there are, at least, when a list is recorded.
const SPARE: usize = 1024;
/// A packed structure not named for so many frames is another one.
const AGAIN: u64 = 8;
/// From a root view; from one that is written (a structure being built).
const VIEW: u64 = 256 << 10;
const BUILT: u64 = 4 << 20;
/// The biggest title buffer whose builder results come back.
const BACK: u64 = 256 << 10;
/// Pages taken from the faults, of one frame and in all, at most: a ray in a
/// structure that is not right goes anywhere, and 2,048 a frame took all the
/// pages there are in the first seconds (run light-4).
const FAULTS: usize = 128;
/// Frames over which every page is looked at once.
const SWEEP: usize = 128;

/// What a draw or dispatch does with title memory by address.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Use {
    Reads,
    /// Stores by address, as the structure builder; `back`: its results in
    /// small title buffers come back.
    Builds { back: bool },
}

/// A page of title memory in an arena.
struct Held {
    /// Where in the arena's CPU memory, its descriptor slot in `views`, its
    /// byte offset inside `views[slot]`, its index in `arena_chunks` (when
    /// pooled), and the arena chunk's `Shadow`.
    at: usize,
    slot: usize,
    gpu_offset: u64,
    chunk: Option<usize>,
    shadow: Arc<Shadow>,
    /// The write-watch asking after which it was last taken (0: never).
    taken: u64,
    /// The frame it was last looked at in, and the one it came in.
    looked: u64,
    born: u64,
    /// Packed structures that have bytes in it, and whether it is held for
    /// them alone.
    owners: u32,
    theirs: bool,
    /// The address of the builder's root view it was first taken for, when
    /// nothing packed was there yet (the title's streaming had not come): if
    /// a packed structure lands at that address the page is theirs after all.
    view: Option<u64>,
    /// Taken for a view that is only read, and nothing since gave a builder
    /// the page to write; the frame a list last named it.
    loose: bool,
    named: u64,
}

/// A shared 2 GiB reserved raw-UAV buffer whose 64 MiB chunks are backed
/// incrementally by default heaps, all sharing one descriptor slot (`slot`).
struct ArenaPool {
    buffer: ID3D12Resource,
    slot: usize,
    next_chunk: usize,
    _heaps: Vec<ID3D12Heap>,
}

/// One 64 MiB chunk inside an [`ArenaPool`], with dirty-frame and free-page
/// tracking so [`Memory::bring_up`] skips `GetWriteWatch` on untouched static
/// BVH chunks.
struct ArenaChunk {
    shadow: Arc<Shadow>,
    dirty_frame: u64,
    free_pages: u32,
}

/// A free arena page ready to assign in [`Memory::map`] / [`Memory::place`].
struct FreePage {
    slot: usize,
    gpu_offset: u64,
    chunk: Option<usize>,
    at: usize,
    shadow: Arc<Shadow>,
}

/// A packed structure the builder came to.
struct Packed {
    /// The frame it last did.
    frame: u64,
    len: u64,
    /// Its first two dwords in title memory.
    header: u64,
}

struct Memory {
    /// The CPU's entries (number, offset), and the copy shaders read.
    directory: (*mut u32, Arc<Shadow>),
    /// Parallel page GPU VA table (low, high) for AMD hardware BVH
    /// (`VICTORY_HW_BVH`), allocated only when active.
    vas: Option<(*mut u32, Arc<Shadow>)>,
    faults: (ID3D12Resource, *mut u32, u64),
    /// GPU-local sink swapped in for `Ready::faults` once `faulted` passes
    /// [`fault_pages_all`]
    /// so unmapped-page fault stores stay in GPU L2 instead of crossing PCIe.
    fault_sink: Option<(ID3D12Resource, u64)>,
    /// Descriptor slot `n` (heap slot `base + 1 + n`): `(resource, byte_len)`.
    views: Vec<(ID3D12Resource, u64)>,
    /// Per descriptor slot: `Some(shadow)` for title buffers, windows, and
    /// standalone arenas; `None` for shared [`ArenaPool`] slots whose chunks
    /// live in `arena_chunks`.
    slot_shadows: Vec<Option<Arc<Shadow>>>,
    /// Shared reserved BVH arena pools (up to 2 GiB each).
    arena_pools: Vec<ArenaPool>,
    /// Chunk shadows backed inside `arena_pools` (refreshed in [`bring_up`]).
    arena_chunks: Vec<ArenaChunk>,
    /// Last frame in which `directory` was modified (`fill`/`close`/`gone`).
    directory_dirty_frame: u64,
    /// Monotonic counter bumped whenever `directory` or an `ArenaChunk`
    /// transitions to dirty in the current frame.
    dirty_epoch: u64,
    /// Places of title buffers' copies among `views`.
    numbers: HashMap<usize, usize>,
    /// Arenas: chunk shadow, CPU address.
    arenas: Vec<(Arc<Shadow>, usize)>,
    /// By title page.
    pages: HashMap<u64, Held>,
    /// Their numbers in the order they came, and where the sweep is.
    order: Vec<u64>,
    sweep: usize,
    /// Windows of title memory itself ([`Memory::map`]).
    windows: usize,
    /// Packed structures the builder came to: the frame it last did.
    packed: HashMap<u64, Packed>,
    /// Their addresses in the order they came, and where the sweep is.
    packed_order: Vec<u64>,
    packed_sweep: usize,
    /// Places of pages that are free.
    free: Vec<FreePage>,
    /// Copies of title buffers the builder may store in.
    open: std::collections::HashSet<usize>,
    /// Numbers of shadows over whole heaps of title memory that is the
    /// card's own (`crate::cardwc`), and each heap's first address.
    card_numbers: Vec<(usize, u64)>,
    /// Pages taken from faults.
    faulted: usize,
    /// Pages given back for being unnamed ([`evict_frames`]).
    evicted: std::collections::HashSet<u64>,
    /// Per host view heap (by address): the first slot of its run, and how
    /// many views have their descriptor there.
    heaps: HashMap<usize, (u32, u32)>,
    /// The frame the faults were last read in.
    frame: u64,
    /// Pages asked for this frame that are not the title's memory.
    refused: std::collections::HashSet<u64>,
    /// Reusable 64 KiB scratch buffer for [`bring`] so each dirty page takes
    /// one `copy_mapped` call instead of 16 separate 4 KiB calls.
    bring_buf: Box<[u8; PAGE as usize]>,
    stats: Stats,
    /// The programs that used memory by address since the faults were last
    /// read (diagnostics builds only).
    #[cfg(feature = "diagnostics")]
    programs: std::collections::BTreeSet<String>,
    #[cfg(feature = "diagnostics")]
    dump: dump::Dump,
    #[cfg(feature = "diagnostics")]
    trace: trace::Trace,
}

/// Since the last report.
#[derive(Default)]
struct Stats {
    from: Option<(std::time::Instant, u64)>,
    uses: [u64; 2],
    faults: u64,
    unknown: u64,
    back: u64,
    /// Pages looked at, bytes that changed, packed structures sent.
    looked: u64,
    changed: u64,
    packed: u64,
    packed_bytes: u64,
    gone: u64,
    /// Pages given back with them.
    given: u64,
    /// Of the pages that came for another view: for a program that only
    /// reads, for a view the builder also writes, for one it only reads; and
    /// those of the builder's that a packed structure landed on after all.
    views: [u64; 3],
    adopted: u64,
    /// Packed structures that gave way to another at their address.
    replaced: u64,
    /// Pages given back for being unnamed, and those of them asked for again.
    let_go: u64,
    again: u64,
    /// Pages that came for an address in constants, a written view, another
    /// view, a structure named in upload memory.
    came: [u64; 4],
    micros: u64,
}

// SAFETY: the mappings are of memory the struct owns; all access is under
// the mutex.
unsafe impl Send for Memory {}

static MEMORY: Mutex<Option<Memory>> = Mutex::new(None);

/// What a draw binds.
pub(crate) struct Ready {
    pub(crate) directory: u64,
    pub(crate) vas: Option<u64>,
    pub(crate) faults: u64,
    /// The view heap slot of the null view; copy `n`'s view is `n` further.
    pub(crate) base: u32,
    /// The GPU address of the BVH arena pool (copy 1), or 0 without one.
    pub(crate) arena: u64,
}

impl Memory {
    fn new() -> Option<Memory> {
        let host = host()?;
        let bytes = u64::from(MEMORY_PAGES) * 8;
        // Zeroed, and watched for writes as the title's memory is.
        let entries = crate::upload::reserve(bytes as usize)?;
        let directory = crate::shadow::by_address(entries as u64, bytes)?;
        crate::host::name(&directory.buffer, || "title memory by address: directory".into());
        crate::vram::keep_first(&host.device, &directory.buffer);
        let vas = if victory_shader::emit::host_hw_bvh_active() {
            let va_entries = crate::upload::reserve(bytes as usize)?;
            let va_shadow = crate::shadow::by_address(va_entries as u64, bytes)?;
            crate::host::name(&va_shadow.buffer, || "title memory by address: page VAs".into());
            crate::vram::keep_first(&host.device, &va_shadow.buffer);
            tracing::info!("title memory by address: page VA table ready for AMD hardware BVH");
            Some((va_entries as *mut u32, va_shadow))
        } else {
            None
        };
        let (faults, data) = host.shared_buffer(u64::from(MEMORY_FAULTS) * 4)?;
        crate::host::name(&faults, || "title memory by address: faults".into());
        // SAFETY: a fresh mapping of at least that many bytes.
        unsafe { std::ptr::write_bytes(data, 0, MEMORY_FAULTS as usize * 4) };
        // SAFETY: a live buffer.
        let gpu = unsafe { faults.GetGPUVirtualAddress() };
        tracing::info!("title memory by address: a shader reads or writes through raw addresses");
        let mut views = Vec::new();
        let mut slot_shadows = Vec::new();
        let mut arena_pools = Vec::new();
        // Reserve descriptor slot 0 (`copy == 1`, heap slot `base + 1`) up front
        // for `ArenaPool 0` so shaders' wave-uniform `copy == 1` fast path always
        // hits the 2 GiB BVH arena pool (0 bytes of VRAM until chunks are mapped).
        if one_arena()
            && let Some(buffer) = host.reserved_uav_buffer(ARENA_POOL_BYTES)
        {
            crate::host::name(&buffer, || "title memory by address: arena pool 0".into());
            views.push((buffer.clone(), ARENA_POOL_BYTES));
            slot_shadows.push(None);
            arena_pools.push(ArenaPool {
                buffer,
                slot: 0,
                next_chunk: 0,
                _heaps: Vec::new(),
            });
            tracing::info!(
                pool = 0,
                slot = 0,
                size_mb = ARENA_POOL_BYTES >> 20,
                // SAFETY: a live buffer.
                gpu = format_args!("{:#x}", unsafe { arena_pools[0].buffer.GetGPUVirtualAddress() }),
                "title memory by address: unified reserved arena pool ready (VICTORY_BVH_ONE_ARENA)"
            );
        }
        Some(Memory {
            directory: (entries as *mut u32, directory),
            vas,
            faults: (faults, data.cast::<u32>(), gpu),
            fault_sink: None,
            views,
            slot_shadows,
            arena_pools,
            arena_chunks: Vec::new(),
            directory_dirty_frame: 0,
            dirty_epoch: 0,
            numbers: HashMap::new(),
            arenas: Vec::new(),
            pages: HashMap::new(),
            order: Vec::new(),
            sweep: 0,
            windows: 0,
            packed: HashMap::new(),
            packed_order: Vec::new(),
            packed_sweep: 0,
            free: Vec::new(),
            open: Default::default(),
            card_numbers: Vec::new(),
            faulted: 0,
            evicted: Default::default(),
            heaps: HashMap::new(),
            frame: u64::MAX,
            refused: Default::default(),
            bring_buf: Box::new([0u8; PAGE as usize]),
            stats: Stats::default(),
            #[cfg(feature = "diagnostics")]
            programs: Default::default(),
            #[cfg(feature = "diagnostics")]
            dump: Default::default(),
            #[cfg(feature = "diagnostics")]
            trace: Default::default(),
        })
    }

    /// GPU virtual address for shader fault writes: switches to a GPU-local
    /// sink once `faulted` passes [`fault_pages_all`], so fault stores stop
    /// crossing PCIe.
    fn faults_gpu(&mut self) -> u64 {
        if self.faulted >= fault_pages_all() && evict_frames().is_none() {
            if self.fault_sink.is_none()
                && let Some(host) = host()
                && let Some(buf) = host.uav_buffer(u64::from(MEMORY_FAULTS) * 4)
            {
                crate::host::name(&buf, || "title memory by address: fault sink".into());
                // SAFETY: a live buffer.
                let gpu = unsafe { buf.GetGPUVirtualAddress() };
                self.fault_sink = Some((buf, gpu));
            }
            if let Some((_, gpu)) = &self.fault_sink {
                return *gpu;
            }
        }
        self.faults.2
    }

    /// The directory's entry of `page`.
    fn entry(&self, page: u64) -> *mut u32 {
        debug_assert!(page < u64::from(MEMORY_PAGES));
        // SAFETY: inside the directory.
        unsafe { self.directory.0.add(page as usize * 2) }
    }

    /// Records the 64-bit host GPU virtual address for `page`, if the VA table
    /// is active, maintaining bit 0 ([`NEXT_PAGE_CONTIGUOUS`]) for `page` and
    /// `page - 1`. Returns `Some(page - 1)` if `page - 1` was also modified.
    fn set_va(&self, page: u64, slot: usize, offset: u64) -> Option<u64> {
        let (entries, _) = self.vas.as_ref()?;
        let (resource, copy_len) = &self.views[slot];
        // SAFETY: live D3D12 buffer owned by `self.views`.
        let base = unsafe { resource.GetGPUVirtualAddress() };
        let va = page_va(base, *copy_len, offset);
        // SAFETY: `entries` holds `MEMORY_PAGES` 8-byte VA entries, under the mutex.
        unsafe { write_va_entry(*entries, u64::from(MEMORY_PAGES), page, va) }
    }

    /// Clears the host GPU virtual address for `page`, if the VA table is
    /// active, and clears [`NEXT_PAGE_CONTIGUOUS`] on `page - 1` if set.
    fn clear_va(&self, page: u64) {
        let Some((entries, _)) = self.vas.as_ref() else {
            return;
        };
        // SAFETY: `entries` holds `MEMORY_PAGES` 8-byte VA entries, under the mutex.
        unsafe {
            write_va_entry(*entries, u64::from(MEMORY_PAGES), page, 0);
        }
    }

    /// Marks `page` (and optionally `prev`) as written in `self.vas` for the
    /// write-watch tracker when updated during submission-time `land` -> `place`.
    fn note_va_wrote(&self, page: u64, prev: Option<u64>) {
        let Some((entries, _)) = self.vas.as_ref() else {
            return;
        };
        // SAFETY: `page < MEMORY_PAGES` and `prev < MEMORY_PAGES`.
        unsafe {
            crate::watch::wrote(entries.add(page as usize * 2) as usize, 8);
            if let Some(p) = prev {
                crate::watch::wrote(entries.add(p as usize * 2) as usize, 8);
            }
        }
    }

    /// The place in `copies` of the copy that holds `page`, if one does.
    fn copy_of(&self, page: u64) -> Option<usize> {
        if page >= u64::from(MEMORY_PAGES) {
            return None;
        }
        // SAFETY: an entry of the directory.
        ((unsafe { self.entry(page).read() } & !MEMORY_READ_ONLY) as usize).checked_sub(1)
    }

    /// Whether `page` can be given a place: in the directory, not turned down
    /// this frame, and the title's GPU memory. (A shader's pointer, or a
    /// constant taken for an address, may be anything.)
    fn possible(&mut self, page: u64) -> bool {
        // Not the last entry: addresses past the directory read it, and it
        // stays empty.
        if page < 0x1_0000 || page >= u64::from(MEMORY_PAGES) - 1 || self.refused.contains(&page) {
            return false;
        }
        let at = (page * PAGE) as usize;
        // Title memory that is the card's own: always there, never asked
        // about (the card's mapping is not write-watched).
        if crate::cardwc::contains(at, at + PAGE as usize) {
            return true;
        }
        let ours = crate::texture::committed(at as *const u8, PAGE as usize)
            && crate::watch::writes(at, at + PAGE as usize, true).is_some();
        if !ours {
            self.refused.insert(page);
            self.stats.unknown += 1;
        }
        ours
    }

    /// Gives a copy a descriptor slot number, if one is left.
    fn number(&mut self, shadow: Arc<Shadow>) -> Option<usize> {
        let key = Arc::as_ptr(&shadow) as usize;
        if let Some(&n) = self.numbers.get(&key) {
            return Some(n);
        }
        if self.views.len() >= COPIES as usize {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(COPIES, "title memory by address: no number left for another copy; its pages read zeros"));
            return None;
        }
        // SAFETY: a live buffer.
        let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
        if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
            return None;
        }
        let len = shadow.span().1;
        self.views.push((shadow.buffer.clone(), len));
        self.slot_shadows.push(Some(shadow));
        let n = self.views.len() - 1;
        self.numbers.insert(key, n);
        Some(n)
    }

    /// Gives `page` a place, if it has none and the memory is the title's;
    /// whether it has one then.
    fn map(&mut self, page: u64) -> bool {
        if self.copy_of(page).is_some() {
            return true;
        }
        if !self.possible(page) {
            return false;
        }
        let start = page * PAGE;
        // Title memory that is the card's own (`crate::cardwc`): the page is
        // the heap's, one number for all of it. Pages of title buffers take
        // stores by address only once the builder names the buffer
        // ([`Memory::opens`]), as copies of title buffers do; other pages
        // take them, as arena pages did (they land in title memory itself).
        if let Some((shadow, base)) = crate::shadow::card_heap_shadow(start) {
            let Some(n) = self.number(shadow) else {
                return false;
            };
            if !self.card_numbers.iter().any(|c| c.0 == n) {
                self.card_numbers.push((n, base));
            }
            if crate::shadow::in_buffer(start, PAGE).is_some() {
                close(self.entry(page), n, start - base);
            } else {
                fill(self.entry(page), n, start - base);
            }
            self.mark_directory_dirty();
            return true;
        }
        if crate::shadow::in_buffer(start, PAGE).is_some() {
            let Some(shadow) = crate::shadow::find(start, PAGE) else {
                return false;
            };
            let fresh = !self.numbers.contains_key(&(Arc::as_ptr(&shadow) as usize));
            let Some(n) = self.number(shadow.clone()) else {
                return false;
            };
            // Every page the copy holds whole, not only the one asked for.
            // shortcut: a page of a title buffer inside this one that has a
            // copy of its own is given this copy too.
            if fresh {
                let (first, len) = shadow.span();
                let mut at = first.next_multiple_of(PAGE);
                let mut wrote = false;
                while at + PAGE <= first + len && at / PAGE < u64::from(MEMORY_PAGES) - 1 {
                    let entry = self.entry(at / PAGE);
                    // SAFETY: an entry of the directory.
                    if unsafe { entry.read() } == 0 {
                        close(entry, n, at - first);
                        self.set_va(at / PAGE, n, at - first);
                        wrote = true;
                    }
                    at += PAGE;
                }
                if wrote {
                    self.mark_directory_dirty();
                }
            }
            // SAFETY: as above.
            if unsafe { self.entry(page).read() } == 0 {
                close(self.entry(page), n, start - shadow.span().0);
                self.set_va(page, n, start - shadow.span().0);
                self.mark_directory_dirty();
            }
            return true;
        }
        // Small title buffers in it: what the builder stores in them comes
        // back, so title memory itself.
        if self.windows < WINDOWS && crate::shadow::small_buffer_in(start, PAGE, BACK) {
            if let Some(shadow) = crate::shadow::by_address(start, PAGE)
                && let Some(n) = self.number(shadow)
            {
                self.windows += 1;
                fill(self.entry(page), n, 0);
                self.set_va(page, n, 0);
                self.mark_directory_dirty();
                return true;
            }
            return false;
        }
        if self.pages.len() >= most_pages() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(most = most_pages(), "title memory by address: no more pages are taken; others read zeros"));
            return false;
        }
        if let Some(fp) = self.pop_free() {
            self.hold(page, fp);
            return true;
        }
        if !self.another() {
            return false;
        }
        let Some(fp) = self.pop_free() else {
            return false;
        };
        self.hold(page, fp);
        true
    }

    /// Marks the directory as modified in the current frame so [`bring_up`]
    /// refreshes it while in-flight lists may still need the new entries.
    fn mark_directory_dirty(&mut self) {
        if self.directory_dirty_frame != self.frame {
            self.directory_dirty_frame = self.frame;
            self.dirty_epoch = self.dirty_epoch.wrapping_add(1);
        }
    }

    /// Marks an [`ArenaChunk`] as modified in the current frame so [`bring_up`]
    /// refreshes it while skipping `GetWriteWatch` on untouched static chunks.
    fn mark_chunk_dirty(&mut self, chunk: Option<usize>) {
        if let Some(ci) = chunk
            && let Some(c) = self.arena_chunks.get_mut(ci)
            && c.dirty_frame != self.frame
        {
            c.dirty_frame = self.frame;
            self.dirty_epoch = self.dirty_epoch.wrapping_add(1);
        }
    }

    /// Pops one free arena page and updates its chunk's `free_pages` count.
    fn pop_free(&mut self) -> Option<FreePage> {
        let fp = self.free.pop()?;
        if let Some(ci) = fp.chunk
            && let Some(c) = self.arena_chunks.get_mut(ci)
        {
            c.free_pages = c.free_pages.saturating_sub(1);
        }
        Some(fp)
    }

    /// Allocates a new 64 MiB arena chunk into a shared 2 GiB reserved buffer
    /// pool when available (`VICTORY_BVH_ONE_ARENA=1`), falling back to a
    /// standalone `by_address` buffer if VRAM budget or tiled resources refuse.
    fn another_pooled(&mut self, at: usize) -> Option<(usize, u64, Option<usize>, Arc<Shadow>)> {
        if !one_arena() {
            return None;
        }
        let pool_idx = match self.arena_pools.iter().position(|p| p.next_chunk < ARENA_POOL_CHUNKS) {
            Some(i) => i,
            None => {
                if self.views.len() >= COPIES as usize {
                    return None;
                }
                let buffer = host()?.reserved_uav_buffer(ARENA_POOL_BYTES)?;
                crate::host::name(&buffer, || format!("title memory by address: arena pool {}", self.arena_pools.len()));
                let slot = self.views.len();
                self.views.push((buffer.clone(), ARENA_POOL_BYTES));
                self.slot_shadows.push(None);
                self.arena_pools.push(ArenaPool {
                    buffer,
                    slot,
                    next_chunk: 0,
                    _heaps: Vec::new(),
                });
                tracing::info!(
                    pool = self.arena_pools.len() - 1,
                    slot,
                    size_mb = ARENA_POOL_BYTES >> 20,
                    "title memory by address: unified reserved arena pool ready (VICTORY_BVH_ONE_ARENA)"
                );
                self.arena_pools.len() - 1
            }
        };
        let (reserved, slot, chunk_offset) = {
            let p = &self.arena_pools[pool_idx];
            (p.buffer.clone(), p.slot, p.next_chunk as u64 * ARENA)
        };
        let (shadow, heap) = crate::shadow::by_address_in(at as u64, ARENA, reserved, chunk_offset)?;
        if let Some(h) = host() {
            crate::vram::keep_first(&h.device, &heap);
        }
        let pool = &mut self.arena_pools[pool_idx];
        pool.next_chunk += 1;
        pool._heaps.push(heap);
        let chunk_idx = self.arena_chunks.len();
        self.arena_chunks.push(ArenaChunk {
            shadow: shadow.clone(),
            dirty_frame: self.frame,
            free_pages: (ARENA / PAGE) as u32,
        });
        self.dirty_epoch = self.dirty_epoch.wrapping_add(1);
        Some((slot, chunk_offset, Some(chunk_idx), shadow))
    }

    /// Another arena's pages.
    fn another(&mut self) -> bool {
        let Some(at) = crate::upload::reserve(ARENA as usize) else {
            return false;
        };
        let (slot, chunk_offset, chunk, shadow) = match self.another_pooled(at) {
            Some(pooled) => pooled,
            None => {
                let Some(shadow) = crate::shadow::by_address(at as u64, ARENA) else {
                    return false;
                };
                if let Some(h) = host() {
                    crate::vram::keep_first(&h.device, &shadow.buffer);
                }
                let Some(slot) = self.number(shadow.clone()) else {
                    return false;
                };
                (slot, 0, None, shadow)
            }
        };
        self.arenas.push((shadow.clone(), at));
        // The lowest first.
        self.free.extend((0..(ARENA / PAGE) as usize).rev().map(|i| FreePage {
            slot,
            gpu_offset: chunk_offset + i as u64 * PAGE,
            chunk,
            at: at + i * PAGE as usize,
            shadow: shadow.clone(),
        }));
        true
    }

    /// `page` is held at `fp` in an arena. Returns `Some(page - 1)` when the VA
    /// table's contiguous bit on `page - 1` was also updated.
    fn hold(&mut self, page: u64, fp: FreePage) -> Option<u64> {
        let (slot, gpu_offset) = (fp.slot, fp.gpu_offset);
        self.pages.insert(
            page,
            Held {
                at: fp.at,
                slot,
                gpu_offset,
                chunk: fp.chunk,
                shadow: fp.shadow,
                taken: 0,
                looked: u64::MAX,
                born: self.frame,
                owners: 0,
                theirs: false,
                view: None,
                loose: false,
                named: self.frame,
            },
        );
        self.order.push(page);
        fill(self.entry(page), slot, gpu_offset);
        let prev_va = self.set_va(page, slot, gpu_offset);
        self.mark_directory_dirty();
        prev_va
    }

    /// `page`'s place in its arena is free again and the directory has no
    /// entry of it (the caller marks the directory dirty).
    fn give_back(&mut self, page: u64) {
        let Some(held) = self.pages.remove(&page) else { return };
        if let Some(ci) = held.chunk
            && let Some(c) = self.arena_chunks.get_mut(ci)
        {
            c.free_pages += 1;
        }
        self.free.push(FreePage {
            slot: held.slot,
            gpu_offset: held.gpu_offset,
            chunk: held.chunk,
            at: held.at,
            shadow: held.shadow,
        });
        self.clear_va(page);
        // SAFETY: an entry of the directory, under the mutex.
        unsafe { self.entry(page).write_volatile(0) };
    }

    /// The packed structure at `address` is gone: the pages it alone had are
    /// given back.
    fn gone(&mut self, address: u64) {
        let Some(packed) = self.packed.remove(&address) else { return };
        let mut cleared = false;
        let last = (address + packed.len - 1) / PAGE;
        // Its own pages, and those past its end that were taken for the
        // builder's view of this address before it was known how long it is.
        for page in address / PAGE..=last.max((address + VIEW - 1) / PAGE) {
            let Some(held) = self.pages.get_mut(&page) else { continue };
            if page <= last {
                held.owners = held.owners.saturating_sub(1);
            } else if held.view != Some(address) {
                continue;
            }
            if held.owners == 0 && held.theirs {
                self.give_back(page);
                self.stats.given += 1;
                cleared = true;
            }
        }
        if cleared {
            self.mark_directory_dirty();
        }
        self.stats.gone += 1;
    }

    /// The packed structure at `address` gave way to another one at the same
    /// address ([`Memory::land`]): as [`Memory::gone`], but its pages stay
    /// where they are, and the new structure takes them as they are.
    ///
    /// Given back and placed again, they would go to other places in the
    /// arenas (the free list hands them out last-in first), while the
    /// submission that lands the new structure has asked the write watch
    /// already: the card's directory would still name the old places when
    /// the builder unpacks the new structure there, and its packed bytes
    /// would go up to the new places, where nothing unpacks them again. Rays
    /// then walk packed bytes as nodes until their iteration limit: frames
    /// of seconds, for as long as such a structure stays in the scene (seen
    /// when streaming in fast, where new structures often reuse the
    /// addresses of ones streamed out). (As Darner has it, `replaced` in its
    /// darner-gpu/src/memory.rs.)
    fn replaced(&mut self, address: u64) {
        let Some(packed) = self.packed.remove(&address) else { return };
        for page in address / PAGE..=(address + packed.len - 1) / PAGE {
            if let Some(held) = self.pages.get_mut(&page) {
                held.owners = held.owners.saturating_sub(1);
            }
        }
        self.stats.gone += 1;
        self.stats.replaced += 1;
    }

    /// Whether the packed structure at `address` is still in title memory.
    fn there(&self, address: u64) -> bool {
        let mut header = [0u8; 8];
        crate::texture::committed(address as *const u8, 8) && {
            crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
            self.packed.get(&address).is_some_and(|p| p.header == u64::from_le_bytes(header))
        }
    }

    /// Looks at some of the pages and packed structures again.
    fn look_again(&mut self) {
        for _ in 0..self.order.len().div_ceil(SWEEP) {
            self.sweep = (self.sweep + 1) % self.order.len();
            let page = self.order[self.sweep];
            let frame = self.frame;
            // Only while the pages held are many: a page given back that rays
            // still reach by a pointer reads zeros for a frame.
            let stale = self.pages.len() >= evict_above()
                && evict_frames().is_some_and(|n| {
                    self.pages.get(&page).is_some_and(|h| h.loose && h.owners == 0 && !h.theirs && h.named + n < frame)
                });
            if stale {
                self.give_back(page);
                self.mark_directory_dirty();
                if self.evicted.len() >= 1 << 18 {
                    self.evicted.clear();
                }
                self.evicted.insert(page);
                self.stats.let_go += 1;
            }
            if self.pages.contains_key(&page) {
                self.bring(page, page + 1);
            } else {
                self.order.swap_remove(self.sweep);
                if self.order.is_empty() {
                    break;
                }
            }
        }
        for _ in 0..self.packed_order.len().div_ceil(SWEEP) {
            self.packed_sweep = (self.packed_sweep + 1) % self.packed_order.len();
            let address = self.packed_order[self.packed_sweep];
            if !self.packed.contains_key(&address) {
                self.packed_order.swap_remove(self.packed_sweep);
                if self.packed_order.is_empty() {
                    break;
                }
            } else if !self.there(address) {
                self.gone(address);
            }
        }
    }

    /// A dispatch of the builder was given `address` to write: if it is in a
    /// title buffer's copy, stores by address reach that from here on.
    fn opens(&mut self, address: u64) {
        let Some(n) = self.map(address / PAGE).then(|| self.copy_of(address / PAGE)).flatten() else {
            return;
        };
        // In a heap that is the card's own: the pages of the title buffer
        // holding `address`, not the whole heap.
        if let Some(&(_, base)) = self.card_numbers.iter().find(|c| c.0 == n) {
            let Some((first, len)) = crate::shadow::in_buffer(address, 1) else {
                return;
            };
            if !self.open.insert(first as usize | 1 << 63) {
                return;
            }
            tracing::info!(
                start = format_args!("{first:#x}"),
                len,
                "title memory by address: the structure builder may store in a title buffer (on the card, VICTORY_WC_CARD)"
            );
            let mut wrote = false;
            for page in first.div_ceil(PAGE)..(first + len) / PAGE {
                if !self.map(page) || self.copy_of(page) != Some(n) {
                    continue;
                }
                fill(self.entry(page), n, page * PAGE - base);
                wrote = true;
            }
            if wrote {
                self.mark_directory_dirty();
            }
            return;
        }
        if self.pages.contains_key(&(address / PAGE)) || !self.open.insert(n) {
            return;
        }
        let Some(shadow) = self.slot_shadows.get(n).and_then(Option::as_ref) else {
            return;
        };
        // (Its pages hold what the CPU writes beside the builder's scratch.)
        shadow.keep_stores();
        let (first, len) = shadow.span();
        tracing::info!(
            start = format_args!("{first:#x}"),
            len,
            "title memory by address: the structure builder may store in a title buffer"
        );
        let mut wrote = false;
        for page in first.div_ceil(PAGE)..(first + len) / PAGE {
            if self.copy_of(page) == Some(n) {
                fill(self.entry(page), n, page * PAGE - first);
                wrote = true;
            }
        }
        if wrote {
            self.mark_directory_dirty();
        }
    }

    /// [`Memory::map`] of the pages of `[address, address + len)`, up to the
    /// first that is not the title's, and what the title wrote there since
    /// they were taken goes into the arenas.
    fn ready(&mut self, address: u64, len: u64) {
        let first = address / PAGE;
        let mut end = first;
        while end * PAGE < address + len && self.map(end) {
            end += 1;
        }
        let frame = self.frame;
        for page in first..end {
            if let Some(held) = self.pages.get_mut(&page) {
                held.named = frame;
            }
        }
        self.bring(first, end);
    }

    /// Takes the pages `[first, end)` that are in arenas from title memory
    /// where it wrote them.
    fn bring(&mut self, first: u64, end: u64) {
        // Once a frame: the builder names the same pages list after list.
        let frame = self.frame;
        if !(first..end).any(|page| self.pages.get(&page).is_some_and(|h| h.looked != frame)) {
            return;
        }
        let started = std::time::Instant::now();
        let answer = crate::watch::writes((first * PAGE) as usize, (end * PAGE) as usize, true);
        for page in first..end {
            let Some(held) = self.pages.get_mut(&page) else {
                continue;
            };
            if held.looked == frame {
                continue;
            }
            held.looked = frame;
            self.stats.looked += 1;
            let wrote = answer
                .as_ref()
                .map(|(_, w)| w.binary_search_by_key(&(page as usize), |w| w.0).map_or(0, |i| w[i].1));
            let now = answer.as_ref().map_or(1, |a| a.0);
            let stale = held.taken == 0 || wrote.is_none_or(|w| w > held.taken);
            if !stale {
                continue;
            }
            let never = std::mem::replace(&mut held.taken, now.max(1)) == 0;
            let base = held.at - held.shadow.span().0 as usize;
            let held_at = held.at;
            let chunk = held.chunk;
            let shadow = held.shadow.clone();
            // Read the whole 64 KiB page in one `copy_mapped` call instead of
            // 16 separate 4 KiB calls (16x fewer soft-page / SEH lookups).
            crate::host::copy_mapped(self.bring_buf.as_mut_ptr(), (page * PAGE) as *const u8, PAGE as usize, false);
            let mut page_changed = 0u64;
            for piece in (0..PAGE as usize).step_by(PIECE) {
                let title: &[u8; PIECE] = self.bring_buf[piece..piece + PIECE].try_into().unwrap();
                // SAFETY: a page of an arena of ours, under the mutex.
                let ours = unsafe { std::slice::from_raw_parts_mut((held_at + piece) as *mut u8, PIECE) };
                page_changed += merge(title, ours, never) as u64;
            }
            self.stats.changed += page_changed * 4;
            if never {
                shadow.resend(base, base + PAGE as usize);
            }
            if never || page_changed > 0 {
                self.mark_chunk_dirty(chunk);
            }
        }
        self.stats.micros += started.elapsed().as_micros() as u64;
    }

    /// The bytes of a packed structure title memory has at `address` by now,
    /// and its first two dwords.
    fn packed_at(&self, address: u64) -> Option<(u64, u64)> {
        if address & 0xFF != 0 {
            return None;
        }
        let mut header = [0u8; 8];
        crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
        let header = u64::from_le_bytes(header);
        Some((packed_len(header)?, header))
    }

    /// At the submission of a list whose builder dispatch was given `address`
    /// outside buffers, in the order of its copies: what title memory has
    /// there now goes up. When the dispatch is recorded it may not be there
    /// yet: the title's queue waits for its streaming. (Nothing is asked of
    /// the write watch here: the submission's asking stands.)
    fn land(&mut self, address: u64) {
        let page = address / PAGE;
        if !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize) {
            return;
        }
        let Some((len, header)) = self.packed_at(address) else {
            // Anything else: what came since its page was first taken.
            for page in page..=(address + VIEW - 1) / PAGE {
                if self.pages.get(&page).is_some_and(|h| h.born + YOUNG >= self.frame) {
                    self.take(page, 0, PAGE as usize, false);
                }
            }
            return;
        };
        if let Some(known) = self.packed.get_mut(&address) {
            let soon = known.frame + AGAIN >= self.frame;
            known.frame = self.frame;
            if known.header == header && soon {
                return;
            }
            if known.header != header {
                self.replaced(address);
            }
        }
        let last = (address + len - 1) / PAGE;
        if !self.packed.contains_key(&address) {
            self.packed.insert(address, Packed { frame: self.frame, len, header });
            self.packed_order.push(address);
            for page in page..=last {
                let new = self.copy_of(page).is_none();
                if new && !self.place(page) {
                    continue;
                }
                if let Some(held) = self.pages.get_mut(&page) {
                    held.owners += 1;
                    held.loose = false;
                    // (A page taken for this address's view while the
                    // structure was still on its way is held for nothing else.)
                    if !new && !held.theirs && held.view == Some(address) {
                        self.stats.adopted += 1;
                    }
                    held.theirs |= new || held.view == Some(address);
                }
            }
            for page in last + 1..=(address + VIEW - 1) / PAGE {
                if let Some(held) = self.pages.get_mut(&page)
                    && held.view == Some(address)
                {
                    if !held.theirs {
                        self.stats.adopted += 1;
                    }
                    held.theirs = true;
                }
            }
            self.stats.packed_bytes += len;
        }
        for page in page..=last {
            let from = address.max(page * PAGE) - page * PAGE;
            let to = (address + len).min((page + 1) * PAGE) - page * PAGE;
            self.take(page, from as usize, to as usize, true);
        }
        self.stats.packed += 1;
    }

    /// A place in an arena for a page of committed title memory, at a
    /// submission: only one there is already (the list brings up the arenas
    /// it knew when it was recorded).
    fn place(&mut self, page: u64) -> bool {
        if page < 0x1_0000
            || page >= u64::from(MEMORY_PAGES) - 1
            || !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize)
            || crate::shadow::in_buffer(page * PAGE, PAGE).is_some()
        {
            return false;
        }
        let Some(fp) = self.pop_free() else {
            return false;
        };
        let prev_va = self.hold(page, fp);
        crate::watch::wrote(self.entry(page) as usize, 8);
        self.note_va_wrote(page, prev_va);
        self.take(page, 0, PAGE as usize, true);
        true
    }

    /// Bytes `from..to` of `page` from title memory into its arena's page, at
    /// a submission; `whole`: sent whether they differ from those last taken
    /// or not.
    fn take(&mut self, page: u64, from: usize, to: usize, whole: bool) {
        let Some(held) = self.pages.get(&page) else { return };
        let shadow = held.shadow.clone();
        let held_at = held.at;
        let chunk = held.chunk;
        let base = held_at - shadow.span().0 as usize;
        let mut title = [0u8; PIECE];
        let mut at = from;
        let mut wrote = whole;
        while at < to {
            let n = (PIECE - at % PIECE).min(to - at);
            crate::host::copy_mapped(title.as_mut_ptr(), (page as usize * PAGE as usize + at) as *const u8, n, false);
            // SAFETY: a page of an arena of ours, under the mutex.
            let ours = unsafe { std::slice::from_raw_parts_mut((held_at + at) as *mut u8, n) };
            if *ours != title[..n] {
                ours.copy_from_slice(&title[..n]);
                crate::watch::wrote(held_at + at, n);
                wrote = true;
            }
            at += n;
        }
        if whole {
            shadow.resend(base + from, base + to);
        }
        if wrote {
            self.mark_chunk_dirty(chunk);
        }
    }

    /// The pages shaders found empty since the last frame.
    fn take_faults(&mut self) {
        // Once the fault cap is reached and shaders write to the GPU-local sink,
        // no more pages can be mapped from faults; skip scanning the shared buffer.
        if self.faulted >= fault_pages_all() && self.fault_sink.is_some() {
            return;
        }
        let mut pages = Vec::new();
        for i in 1..MEMORY_FAULTS as usize {
            // SAFETY: inside the faults' mapping; the GPU may be writing,
            // a number missed now is written again next frame.
            let at = unsafe { self.faults.1.add(i) };
            // SAFETY: as above.
            let page = unsafe { at.read_volatile() };
            if page != 0 {
                pages.push(u64::from(page));
                // SAFETY: as above.
                unsafe { at.write_volatile(0) };
            }
        }
        if pages.is_empty() {
            return;
        }
        pages.sort_unstable();
        let mut made = 0;
        for &page in &pages {
            // (One of ours given back is taken again whatever was taken from
            // faults before.)
            let ours = self.evicted.contains(&page);
            if made < FAULTS && (ours || self.faulted < fault_pages_all()) && self.copy_of(page).is_none() && self.map(page) {
                made += 1;
                if ours {
                    self.evicted.remove(&page);
                    self.stats.again += 1;
                } else {
                    self.faulted += 1;
                }
                self.bring(page, page + 1);
            }
        }
        self.stats.faults += pages.len() as u64;
        // Each is an access that read 0 or was dropped.
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let said = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if said < 40 || said.is_multiple_of(100) {
            let some: Vec<String> = pages
                .iter()
                .step_by(pages.len().div_ceil(12))
                .map(|&p| format!("{:#x}", p * PAGE))
                .collect();
            #[cfg(feature = "diagnostics")]
            let programs = &self.programs;
            #[cfg(not(feature = "diagnostics"))]
            let programs: &[&str] = &[];
            tracing::warn!(
                frame = self.frame,
                pages = pages.len(),
                made,
                held = self.pages.len(),
                ?some,
                ?programs,
                "title memory by address: shaders touched pages that had no copy (those accesses read 0 or were dropped); those that are the title's are there now; 0x1fffff0000 stands for every address from 128 GiB on, which lanes that do not run name too"
            );
        }
    }

    /// The structures named in a list's upload memory around `address`
    /// (instances of a top-level build: a structure's address is their last
    /// 8 bytes): the first page of each.
    fn named_in_upload(&mut self, address: u64) {
        let Some((from, len)) = crate::upload::block(address as usize) else {
            return;
        };
        // SAFETY: the block is handed out and stays mapped; the title wrote
        // it before it recorded the dispatch.
        let words = unsafe { std::slice::from_raw_parts(from as *const u64, len / 8) };
        let frame = self.frame;
        let mut to_check: Vec<u64> = Vec::new();
        for &word in words {
            if word & 0xFF == 0 && (1 << 32..1 << 37).contains(&word) {
                let page = word / PAGE;
                // Skip already-mapped pages that were already looked at this
                // frame with zero heap allocation or hashing.
                if self.copy_of(page).is_none() || self.pages.get(&page).is_some_and(|h| h.looked != frame) {
                    to_check.push(page);
                }
            }
        }
        if to_check.is_empty() {
            return;
        }
        to_check.sort_unstable();
        to_check.dedup();
        for page in to_check {
            if self.map(page) {
                let frame = self.frame;
                if let Some(held) = self.pages.get_mut(&page) {
                    held.named = frame;
                }
                self.bring(page, page + 1);
            }
        }
    }

    /// A small title buffer whose results come back, if its pages are
    /// windows of title memory itself (or a copy of the buffer's own).
    fn small(&mut self, list: &HostList, start: u64, len: u64) {
        let mut at = start;
        while at < start + len {
            let page = at / PAGE;
            let n = ((page + 1) * PAGE).min(start + len) - at;
            self.map(page);
            if let Some(k) = self.copy_of(page)
                && !self.pages.contains_key(&page)
                && let Some(shadow) = self.slot_shadows.get(k).and_then(Option::as_ref)
            {
                shadow.refresh(list, at, n);
                shadow.gpu_writes(list, at, n);
                self.stats.back += 1;
            }
            at += n;
        }
    }

    /// Every copy is brought up to date when `list` is submitted, after what
    /// it deferred so far (once until a copy of the title's intervenes).
    ///
    /// Untouched static BVH arena chunks (and untouched `directory`) skip
    /// `shadow.refresh()` once outside the `DIRTY_WINDOW` frame window so
    /// `victory-submit` does not issue hundreds of 64 MiB `GetWriteWatch`
    /// kernel scans per frame over static unpacked arenas.
    fn bring_up(&self, list: &HostList, has_land: bool) {
        const DIRTY_WINDOW: u64 = YOUNG + 4;
        if has_land || self.frame <= self.directory_dirty_frame.saturating_add(DIRTY_WINDOW) {
            let (start, len) = self.directory.1.span();
            self.directory.1.refresh(list, start, len);
            if let Some((_, vas)) = &self.vas {
                let (vstart, vlen) = vas.span();
                vas.refresh(list, vstart, vlen);
            }
        }
        for shadow in self.slot_shadows.iter().flatten() {
            let (start, len) = shadow.span();
            shadow.refresh(list, start, len);
        }
        for chunk in &self.arena_chunks {
            if (has_land && chunk.free_pages > 0) || self.frame <= chunk.dirty_frame.saturating_add(DIRTY_WINDOW) {
                let (start, len) = chunk.shadow.span();
                chunk.shadow.refresh(list, start, len);
            }
        }
    }

    /// Every ten seconds or so, what was used.
    fn report(&mut self) {
        let now = std::time::Instant::now();
        let (since, frame) = *self.stats.from.get_or_insert((now, self.frame));
        if now.duration_since(since).as_secs_f64() < 10.0 {
            return;
        }
        let frames = self.frame.wrapping_sub(frame).max(1) as f64;
        let s = std::mem::take(&mut self.stats);
        tracing::info!(
            "title memory by address: {} pages ({} MB) in {} arenas ({} pools), {} view slots in all; per frame {:.0} dispatches that read, {:.0} that build, \
             {:.1} pages that had no copy, {:.1} pages turned down, {:.1} results brought back; {:.0} pages looked at, {:.1} KB changed, \
             {:.1} packed structures ({} there), {:.2} ms; {} windows; since the last line {} KB of packed structures came and {} of them went ({} of them for another at their address, {} pages given back, {} free), \
             and pages for constants {}, views written {}, others {} (for programs that read {}, for views the builder writes {}, for views it reads {}; {} of the builder's taken over by a packed structure), upload memory {}, faults in all {}; {} pages only read let go for being unnamed and {} of those asked for again; \
             copies by address {} MB in the card's memory, {} MB in the PC's (VICTORY_MEMORY_CARD_SHARE)",
            self.pages.len(),
            (self.pages.len() as u64 * PAGE) >> 20,
            self.arenas.len(),
            self.arena_pools.len(),
            self.views.len(),
            s.uses[0] as f64 / frames,
            s.uses[1] as f64 / frames,
            s.faults as f64 / frames,
            s.unknown as f64 / frames,
            s.back as f64 / frames,
            s.looked as f64 / frames,
            s.changed as f64 / 1024.0 / frames,
            s.packed as f64 / frames,
            self.packed.len(),
            s.micros as f64 / 1000.0 / frames,
            self.windows,
            s.packed_bytes >> 10,
            s.gone,
            s.replaced,
            s.given,
            self.free.len(),
            s.came[0],
            s.came[1],
            s.came[2],
            s.views[0],
            s.views[1],
            s.views[2],
            s.adopted,
            s.came[3],
            self.faulted,
            s.let_go,
            s.again,
            crate::shadow::by_address_bytes()[0] >> 20,
            crate::shadow::by_address_bytes()[1] >> 20
        );
        self.stats.from = Some((now, self.frame));
    }
}

/// A list with this key ([`HostList::used`]) asks the builder for sizes.
const SIZES: usize = usize::MAX - (9 << 33);

/// Whether a submission that asks for the sizes of structures is waited for,
/// and landed, before the title goes on (`VICTORY_BVH_SIZES_WAIT=1`; off).
///
/// Off: it does not help. In run light-15, with it, 33 of 154 copies had the
/// slot's old size still (all of them recorded one frame after the size was
/// asked for) against 53 of 230 in light-11, 48 of 275 dynamic structures
/// were good, and the title asks in every frame, so every frame waits (109 ms
/// against 90). The title reads the slot before our submission of the asking
/// list is through, or reads it for another purpose; not known.
///
/// The title asks for a new structure's compacted size (a program of one
/// thread stores it into a small buffer), reads it a frame or two later
/// without looking whether it is there, takes memory of that size and copies
/// the structure into it. With submissions that land up to two frames late it
/// read what the slot held before, some other structure's size, and the copy
/// wrote over its neighbours: of 230 such copies of run light-11, 99 were
/// asked for two frames earlier and landed in that frame, none of those with
/// the right size.
fn sizes_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_SIZES_WAIT").is_some_and(|v| v == "1"))
}

/// Whether a dispatch of the builder is its program of a structure's size:
/// one thread, the structure's address and what to store (1: the compacted
/// size) as constants, a small title buffer to store into.
fn asks_size(written: &[u64], constants: &[u32], threads: Option<[u32; 3]>) -> bool {
    threads == Some([1, 1, 1])
        && matches!(*constants, [_, hi, 1..=3, ..] if (1..0x20).contains(&hi))
        && written.first().is_some_and(|&at| crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK))
}

/// Whether one of `lists` asks for sizes.
pub(crate) fn asked_sizes<'a>(lists: impl Iterator<Item = &'a HostList>) -> bool {
    let mut lists = lists;
    let asked = sizes_wait() && lists.any(|l| l.used(SIZES));
    if asked {
        static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() || n.is_multiple_of(100) {
            tracing::info!(n, frame = crate::frame::current(), "submissions that ask for structures' sizes, waited for");
        }
    }
    asked
}

/// [`fill`] of a page stores by address do not reach.
fn close(entry: *mut u32, n: usize, offset: u64) {
    fill(entry, n | MEMORY_READ_ONLY as usize, offset);
}

/// The offset first: a shader that sees the number sees it too.
fn fill(entry: *mut u32, n: usize, offset: u64) {
    // SAFETY: an entry of the directory, under the mutex.
    unsafe {
        entry.add(1).write_volatile(offset as u32);
        entry.write_volatile(n as u32 + 1);
    }
}

/// Reads the raw 64-bit VA table entry (including bit 0) for `page`.
///
/// # Safety
/// `entries` points to at least `(page + 1) * 2` `u32` words under `MEMORY`.
#[inline]
unsafe fn read_va_raw(entries: *const u32, page: u64) -> u64 {
    // SAFETY: caller guarantees `page` is in bounds.
    unsafe {
        let entry = entries.add(page as usize * 2);
        let lo = entry.read_volatile();
        let hi = entry.add(1).read_volatile();
        u64::from(lo) | (u64::from(hi) << 32)
    }
}

/// Writes the raw 64-bit VA table entry (`hi` then `lo`) for `page`.
///
/// # Safety
/// `entries` points to at least `(page + 1) * 2` `u32` words under `MEMORY`.
#[inline]
unsafe fn store_va_raw(entries: *mut u32, page: u64, raw: u64) {
    // SAFETY: caller guarantees `page` is in bounds.
    unsafe {
        let entry = entries.add(page as usize * 2);
        entry.add(1).write_volatile((raw >> 32) as u32);
        entry.write_volatile(raw as u32);
    }
}

/// Updates `page`'s VA table entry to `va` (must be `0` or 64-byte aligned) and
/// maintains bit 0 ([`NEXT_PAGE_CONTIGUOUS`]) on both `page` and `page - 1`.
/// Returns `Some(page - 1)` when `page - 1` was modified.
///
/// # Safety
/// `entries` points to `max_pages * 2` `u32` words and `page < max_pages`.
unsafe fn write_va_entry(entries: *mut u32, max_pages: u64, page: u64, va: u64) -> Option<u64> {
    debug_assert!(page < max_pages);
    debug_assert!(va == 0 || (va & 63) == 0);
    let mut prev_dirty = None;
    if va == 0 {
        // Clear `page - 1`'s contiguous bit BEFORE clearing `page` so a live GPU
        // shader never observes bit 0 pointing at an unmapped next page.
        if page > 0 {
            // SAFETY: `page - 1 < max_pages`.
            let prev_raw = unsafe { read_va_raw(entries, page - 1) };
            if (prev_raw & NEXT_PAGE_CONTIGUOUS) != 0 {
                // SAFETY: `page - 1 < max_pages`.
                unsafe { store_va_raw(entries, page - 1, prev_raw & !NEXT_PAGE_CONTIGUOUS) };
                prev_dirty = Some(page - 1);
            }
        }
        // SAFETY: `page < max_pages`.
        unsafe {
            let entry = entries.add(page as usize * 2);
            entry.write_volatile(0);
            entry.add(1).write_volatile(0);
        }
        return prev_dirty;
    }

    let prev_info = if page > 0 {
        // SAFETY: `page - 1 < max_pages`.
        let prev_raw = unsafe { read_va_raw(entries, page - 1) };
        let prev_va = prev_raw & !NEXT_PAGE_CONTIGUOUS;
        let cont_prev = prev_va != 0 && prev_va.checked_add(PAGE) == Some(va);
        if (prev_raw & NEXT_PAGE_CONTIGUOUS) != 0 && !cont_prev {
            // SAFETY: `page - 1 < max_pages`.
            unsafe { store_va_raw(entries, page - 1, prev_va) };
            prev_dirty = Some(page - 1);
        }
        Some((prev_raw, prev_va, cont_prev))
    } else {
        None
    };

    let cont_next = if page + 1 < max_pages {
        // SAFETY: `page + 1 < max_pages`.
        let next_va = unsafe { read_va_raw(entries, page + 1) } & !NEXT_PAGE_CONTIGUOUS;
        next_va != 0 && va.checked_add(PAGE) == Some(next_va)
    } else {
        false
    };

    // SAFETY: `page < max_pages`.
    unsafe { store_va_raw(entries, page, va | u64::from(cont_next)) };

    // Set `page - 1`'s contiguous bit AFTER `page` has its new VA.
    if let Some((prev_raw, prev_va, true)) = prev_info
        && (prev_raw & NEXT_PAGE_CONTIGUOUS) == 0
    {
        // SAFETY: `page - 1 < max_pages`.
        unsafe { store_va_raw(entries, page - 1, prev_va | NEXT_PAGE_CONTIGUOUS) };
        prev_dirty = Some(page - 1);
    }

    prev_dirty
}

/// Host GPU virtual address of a whole 64 KiB page at `offset` in a copy
/// starting at `copy_gpu_start` of length `copy_len`, or `0` if the page is
/// partial, overflows, is unaligned for 64-byte BVH nodes, or resolves to 0.
fn page_va(copy_gpu_start: u64, copy_len: u64, offset: u64) -> u64 {
    if !offset.checked_add(PAGE).is_some_and(|end| end <= copy_len) {
        return 0;
    }
    let va = copy_gpu_start.wrapping_add(offset);
    if va == 0 || va & 63 != 0 {
        return 0;
    }
    va
}

/// The bytes of a packed structure whose first two dwords these are: the
/// version (6) with the marks of a bottom level and of one that is packed,
/// and its size unpacked in 64-byte nodes.
fn packed_len(header: u64) -> Option<u64> {
    let (version, nodes) = (header as u32, header >> 32);
    let marks = version >> 16;
    // The header counts its nodes of 64 bytes without the last one: the
    // builder's own program of a structure's size stores one more.
    let len = (nodes + 1) * 64;
    (version & 0xFFFF == 6 && marks & 0x8100 == 0x8100 && nodes > 0 && len <= PACKED).then_some(len)
}

/// Puts what `title` holds into `ours` (what was last taken): the dwords that
/// differ. How many.
fn merge(title: &[u8; PIECE], ours: &mut [u8], never: bool) -> usize {
    if never {
        ours.copy_from_slice(title);
        return PIECE / 4;
    }
    if ours == title {
        return 0;
    }
    let mut changed = 0;
    for (t, o) in title.chunks_exact(4).zip(ours.chunks_exact_mut(4)) {
        if t != o {
            o.copy_from_slice(t);
            changed += 1;
        }
    }
    changed
}

/// Whether the index and vertex buffers the builder's leaf unpacking stage
/// reads are made ready before it runs: `VICTORY_BVH_GEOMETRY=1`, off by
/// default (see where [`geometry_records`] is used in [`ready`]). From the
/// Whiplash-AMD fork.
fn geometry_ready() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_GEOMETRY").is_some_and(|v| v == "1"))
}

/// The geometry records at `table` in title memory, while they look like
/// D3D12 triangle records (48 bytes: transform, index format, vertex
/// format, index count, vertex count, index buffer, vertex buffer, stride;
/// the leaf stage's third view): each one's index buffer and its bytes (0
/// without one) and vertex buffer and its bytes.
fn geometry_records(table: u64) -> Vec<(u64, u64, u64, u64)> {
    const RECORD: usize = 48;
    const MOST: usize = 1024;
    const BIGGEST: u64 = 64 << 20;
    let title = |a: u64| (1 << 32..1 << 40).contains(&a);
    let mut out = Vec::new();
    let mut bytes = [0u8; RECORD];
    for i in 0..MOST {
        crate::host::copy_mapped(bytes.as_mut_ptr(), (table as usize + i * RECORD) as *const u8, RECORD, false);
        let d = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        let q = |at: usize| u64::from(d(at)) | u64::from(d(at + 4)) << 32;
        let (index_format, indices, vertices) = (d(8), u64::from(d(16)), u64::from(d(20)));
        let (ib, vb, stride) = (q(24), q(32), q(40));
        // The title's records carry the console's own format codes (0x35 for
        // its 16-bit indices); the program takes 42 (R32_UINT) for 32-bit
        // indices and any other for 16-bit ones. A record past the last has
        // no buffers.
        let index_size = match (index_format, ib) {
            (_, 0) => 0,
            (42, _) => 4,
            _ => 2,
        };
        if !title(vb)
            || !(4..=256).contains(&stride)
            || vertices == 0
            || vertices >= 1 << 24
            || indices >= 1 << 26
            || (index_size > 0 && (!title(ib) || indices == 0))
        {
            break;
        }
        let ib_len = (indices * index_size).min(BIGGEST);
        let vb_len = (vertices * stride).min(BIGGEST);
        out.push((if index_size > 0 { ib } else { 0 }, if index_size > 0 { ib_len } else { 0 }, vb, vb_len));
    }
    out
}

/// The slots the builder was asked structures' compacted sizes into (8-byte
/// aligned addresses), for [`is_size_slot`].
static SIZE_SLOTS: std::sync::RwLock<Option<std::collections::HashSet<u64>>> = std::sync::RwLock::new(None);

fn note_size_slot(slot: u64) {
    let mut set = SIZE_SLOTS.write().unwrap_or_else(|e| e.into_inner());
    let set = set.get_or_insert_with(Default::default);
    if set.len() > 1 << 16 {
        set.clear();
    }
    set.insert(slot & !7);
}

/// Whether `[at, at + len)` holds a slot the builder was asked a
/// structure's compacted size into (only with [`slot_copies_late`]).
///
/// The title copies each answer into read-back memory with a buffer copy
/// behind the dispatch that writes it, and reads it there once told the
/// submission ran. A copy into memory without a host copy is done at
/// submission, on the CPU, before any dispatch of the submission ran: the
/// title read the slot's previous answer, sized the clone's target from it,
/// and the clone (which copies the size the structure has) ran over the
/// structures behind its target. Such copies are made once the list has run.
/// From the Whiplash-AMD fork (its run ring2, 2026-11-28).
pub(crate) fn is_size_slot(at: u64, len: u64) -> bool {
    if len == 0 || len > 4096 || !slot_copies_late() {
        return false;
    }
    let set = SIZE_SLOTS.read().unwrap_or_else(|e| e.into_inner());
    let Some(set) = set.as_ref() else { return false };
    (at & !7..at + len).step_by(8).any(|a| set.contains(&a))
}

/// Whether copies out of size slots are made once their list has run
/// ([`is_size_slot`]): `VICTORY_SLOT_COPY_LATE=1`, off by default (at
/// submission, as before).
fn slot_copies_late() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SLOT_COPY_LATE").is_some_and(|v| v == "1"))
}

/// Before a draw whose shader reads title memory by address: what its
/// root arguments name is made ready (`addresses`: its root views, of them
/// `written` those it writes; `constants`: its root constants, see the
/// module), every numbered copy
/// has its view in `heap`'s run and is brought up to date when `list` is
/// submitted. None if the host cannot hold it; the draw is then dropped.
pub(crate) fn ready(
    list: &HostList,
    heap: &HostHeap,
    addresses: &[u64],
    written: &[u64],
    constants: &[u32],
    use_: Use,
    threads: Option<[u32; 3]>,
) -> Option<Ready> {
    let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Memory::new();
    }
    let m = guard.as_mut()?;
    let frame = crate::frame::current();
    if m.frame != frame {
        m.frame = frame;
        m.refused.clear();
        m.take_faults();
        #[cfg(feature = "diagnostics")]
        m.programs.clear();
        m.look_again();
        m.report();
        #[cfg(feature = "diagnostics")]
        m.trace.look(frame);
    }
    #[cfg(feature = "diagnostics")]
    if use_ != Use::Reads {
        m.trace.dispatch(frame, list, addresses, written, constants, threads);
    }
    let builds = use_ != Use::Reads;
    if builds && sizes_wait() && asks_size(written, constants, threads) {
        list.first_use(SIZES);
    }
    if builds
        && slot_copies_late()
        && asks_size(written, constants, threads)
        && let [_, _, 1, ..] = *constants
        && let Some(&slot) = written.first()
    {
        note_size_slot(slot);
    }
    // The builder's stage that unpacks a streamed structure's leaves (groups
    // of 1,024 threads, 2,048 leaves a group): it reads each triangle's
    // indices and corners from the title's own index and vertex buffers,
    // through 48-byte geometry records. No view names those buffers, so in
    // the builder's first frames, when it unpacks hundreds of structures,
    // most of their pages had no copy: the reads gave 0, the corners came out
    // at one point, and the unpacking is not done again (walls and floors
    // rays went through). The records are the title's CPU's: what they name
    // is made ready here ([`geometry_ready`], from the Whiplash-AMD fork).
    // (Its constants: three zeros, the count, the three axes' scales, 1.)
    if builds
        && threads == Some([1024, 1, 1])
        && geometry_ready()
        && let [0, 0, 0, _, _, _, _, 1, ..] = *constants
    {
        for &table in addresses {
            if !(1 << 32..1 << 40).contains(&table)
                || table & 7 != 0
                || !list.first_use(usize::MAX - (3 << 26) - (table / PAGE) as usize)
            {
                continue;
            }
            for (ib, ib_len, vb, vb_len) in geometry_records(table) {
                if ib_len > 0 {
                    m.ready(ib, ib_len);
                }
                m.ready(vb, vb_len);
            }
        }
    }
    while builds && m.free.len() < spare_pages() && m.pages.len() + m.free.len() < most_pages() && m.another() {}
    m.stats.uses[usize::from(builds)] += 1;
    #[cfg(feature = "diagnostics")]
    if let Some(program) = list.program_now() {
        m.programs.insert(program);
    }
    // Once per list and page named: the builder dispatches hundreds of times
    // a frame with the same arguments.
    const READ: usize = usize::MAX - 0x6d;
    let named = |kind: usize, at: u64| list.first_use(usize::MAX - (kind << 26) - (at / PAGE) as usize);
    // A title address in two constants (low dword, then bits 32 to 39), or
    // in one in 256-byte units (the builder's alone). A constant that only
    // looks like one names memory nothing reads; one that is not the title's
    // memory is refused.
    let held = |m: &Memory| m.pages.len() as u64;
    let before = held(m);
    for (i, &c) in constants.iter().enumerate() {
        if let Some(&high) = constants.get(i + 1)
            && (1..=0x1F).contains(&high)
            && c >= 0x1_0000
        {
            let at = u64::from(c) | u64::from(high) << 32;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
        if builds && (0x0100_0000..0x2000_0000).contains(&c) {
            let at = u64::from(c) << 8;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
    }
    let mut came = [held(m) - before, 0, 0, 0];
    for &at in addresses.iter().filter(|&&a| a >= 1 << 32) {
        let mut in_buf: Option<Option<(u64, u64)>> = None;
        let mut lookup_buf = || *in_buf.get_or_insert_with(|| crate::shadow::in_buffer(at, 1));
        // (Several structures to a page.)
        let mut packed = false;
        if builds
            && list.first_use(usize::MAX - (3 << 33) - (at >> 8) as usize)
            && lookup_buf().is_none()
            && m.possible(at / PAGE)
        {
            // What it needs, as far as it is known now; the rest when the
            // list is submitted ([`Memory::land`]).
            if let Some((len, _)) = m.packed_at(at) {
                packed = true;
                for page in at / PAGE..=(at + len - 1) / PAGE {
                    let new = m.copy_of(page).is_none();
                    if m.map(page)
                        && new
                        && let Some(held) = m.pages.get_mut(&page)
                    {
                        held.theirs = true;
                    }
                }
                m.bring(at / PAGE, (at + len - 1) / PAGE + 1);
            }
            // Mark chunks of any already-mapped pages that `land(at)` may update
            // at submit time so `bring_up(list, true)` covers them.
            let land_end = m.packed.get(&at).map_or(VIEW, |p| p.len);
            for page in at / PAGE..=(at + land_end.saturating_sub(1)) / PAGE {
                if let Some(chunk) = m.pages.get(&page).and_then(|h| h.chunk) {
                    m.mark_chunk_dirty(Some(chunk));
                }
            }
            list.defer_host(move || {
                if let Some(m) = MEMORY.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    m.land(at);
                }
            });
            m.bring_up(list, true);
        }
        if builds && written.contains(&at) && list.first_use(usize::MAX - (4 << 33) - (at >> 2 & 0x7FFF_FFFF) as usize) {
            if let Some((start, len)) = lookup_buf()
                && len <= BACK
                && use_ == (Use::Builds { back: true })
                && list.first_use(usize::MAX - (5 << 33) - (start >> 2 & 0x7FFF_FFFF) as usize)
            {
                m.small(list, start, len);
            }
            m.opens(at);
            if !packed && lookup_buf().is_none() {
                #[cfg(feature = "diagnostics")]
                {
                    let built = m.dump.built.entry(at).or_insert((frame, frame, 0));
                    (built.1, built.2) = (frame, built.2 + 1);
                }
                let before = held(m);
                m.ready(at, BUILT);
                for page in at / PAGE..=(at + BUILT - 1) / PAGE {
                    if let Some(held) = m.pages.get_mut(&page) {
                        held.loose = false;
                    }
                }
                came[1] += held(m).saturating_sub(before);
            }
        }
        if packed || !named(2, at) {
            continue;
        }
        let before = held(m);
        match lookup_buf() {
            Some(_) => {
                m.ready(at, 1);
                m.named_in_upload(at);
                came[3] += held(m).saturating_sub(before);
            }
            None => {
                // Pages the builder's view takes now may turn out to be a
                // packed structure's when the list is submitted
                // ([`Memory::land`]): they are marked, to be given back with it.
                let pages = at / PAGE..=(at + VIEW - 1) / PAGE;
                let fresh: [bool; 8] =
                    std::array::from_fn(|i| (i as u64) < VIEW / PAGE + 1 && m.copy_of(at / PAGE + i as u64).is_none());
                let read_only = !(builds && written.contains(&at));
                m.ready(at, if builds { VIEW } else { PAGE });
                for (i, page) in pages.enumerate() {
                    if fresh[i]
                        && let Some(held) = m.pages.get_mut(&page)
                    {
                        if builds {
                            held.view = Some(at);
                        }
                        held.loose = read_only;
                    }
                }
                let n = held(m).saturating_sub(before);
                came[2] += n;
                m.stats.views[if !builds { 0 } else if written.contains(&at) { 1 } else { 2 }] += n;
            }
        }
    }
    for (sum, n) in m.stats.came.iter_mut().zip(came) {
        *sum += n;
    }
    let key = std::ptr::from_ref(heap) as usize;
    let (base, made, had) = match m.heaps.get(&key) {
        Some(&(base, made)) => (base, made, true),
        None => {
            // Held for the heap's life: not given back with a list's slots.
            let base = heap.dynamic(COPIES + 1)?;
            // Every slot of the run: a number shows no view of another kind.
            for n in 0..=COPIES {
                heap.null_raw_uav_at(base + n);
            }
            (base, 0, false)
        }
    };
    let view_count = m.views.len() as u32;
    if made < view_count {
        for (n, (buffer, len)) in m.views.iter().enumerate().skip(made as usize) {
            heap.raw_uav_at(base + 1 + n as u32, buffer, 0, *len);
        }
    }
    if !had || made < view_count {
        m.heaps.insert(key, (base, view_count));
    }
    // Every copy by every list that has come to by-address memory, whoever
    // numbered it: an arena another list made while this one was being
    // recorded was brought up to date by that list's submission alone, which
    // may run after this one's (structures unpacked from zeros, and then
    // written over by the arena's first upload: in frames that stream much in
    // half of them, run light-8).
    let first_read = list.first_use(READ);
    let bring_key = (m.views.len() + m.arena_chunks.len())
        .wrapping_mul(1_000_003)
        .wrapping_add(m.dirty_epoch as usize)
        & 0x7FFF_FFFF;
    if list.first_use(usize::MAX - (6 << 33) - bring_key) {
        m.bring_up(list, false);
    }
    let faults = m.faults_gpu();
    if first_read {
        if let Some((sink, _)) = &m.fault_sink {
            list.keep(sink);
        } else {
            list.keep(&m.faults.0);
        }
        #[cfg(feature = "diagnostics")]
        m.dump(list, addresses);
    }
    #[cfg(feature = "diagnostics")]
    if use_ == Use::Reads {
        m.dump.walked(addresses);
    }
    let directory = &m.directory.1;
    // SAFETY: a live buffer.
    let arena = m.arena_pools.first().map_or(0, |p| unsafe { p.buffer.GetGPUVirtualAddress() });
    let vas = m.vas.as_ref().map(|(_, v)| v.gpu(v.span().0));
    Some(Ready {
        directory: directory.gpu(directory.span().0),
        vas,
        arena,
        faults,
        base,
    })
}

/// Before a pass of ours reads `[at, at + len)` of title memory by address
/// (`rtmirror.rs`: the instance descriptions a top level is made from, which
/// the title's processor writes): its pages are made ready and what the
/// title wrote there goes up with `list`. (A builder dispatch names 256 KiB
/// of each root view: a top level of 5,800 instances, 370 KB of
/// descriptions, was made from stale ones past that, ab32.)
pub(crate) fn ready_range(list: &HostList, at: u64, len: u64) {
    if len == 0 || !(1 << 32..1 << 40).contains(&at) {
        return;
    }
    let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = guard.as_mut() else { return };
    let len = len.min(BUILT);
    // Looked at again even if already this frame: the title writes them
    // just before it asks for the build.
    for page in at / PAGE..=(at + len - 1) / PAGE {
        if let Some(held) = m.pages.get_mut(&page) {
            held.looked = u64::MAX;
        }
    }
    m.ready(at, len);
    m.bring_up(list, false);
}

/// `VICTORY_BVH_TRACE=1`: the sizes the builder is asked for (its program of
/// one thread that stores a structure's compacted size) and when title memory
/// has them, and the copies to a place of that size.
#[cfg(feature = "diagnostics")]
mod trace {
    use super::*;

    #[derive(Default)]
    pub(super) struct Trace {
        /// Frame, where the size goes, the structure, what title memory had.
        asked: Vec<(u64, u64, u64, u64)>,
        /// By structure, what its size was when last seen to change.
        sizes: HashMap<u64, (u64, u64)>,
        said: u32,
    }

    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_TRACE").is_some_and(|v| v == "1"))
    }

    fn value(at: u64) -> u64 {
        let mut b = [0u8; 8];
        crate::host::copy_mapped(b.as_mut_ptr(), at as *const u8, 8, false);
        u64::from_le_bytes(b)
    }

    impl Trace {
        fn say(&mut self, text: String) {
            self.said += 1;
            if self.said < 6000 {
                tracing::info!("bvh trace: {text}");
            }
        }

        pub(super) fn look(&mut self, frame: u64) {
            if !on() {
                return;
            }
            let mut gone = Vec::new();
            for i in 0..self.asked.len() {
                let (then, at, structure, was) = self.asked[i];
                let now = value(at);
                if now != was {
                    self.sizes.insert(structure, (now, frame));
                    gone.push(i);
                    self.say(format!("frame {frame}: size of {structure:#x} at {at:#x} asked in {then}: {was:#x} -> {now:#x}"));
                } else if frame > then + 60 {
                    gone.push(i);
                    self.say(format!("frame {frame}: size of {structure:#x} at {at:#x} asked in {then}: still {was:#x}"));
                }
            }
            for i in gone.into_iter().rev() {
                self.asked.swap_remove(i);
            }
        }

        pub(super) fn dispatch(
            &mut self,
            frame: u64,
            list: &HostList,
            addresses: &[u64],
            written: &[u64],
            constants: &[u32],
            threads: Option<[u32; 3]>,
        ) {
            if !on() {
                return;
            }
            let _ = addresses;
            let list = std::ptr::from_ref(list) as usize & 0xFFFF_FFFF;
            if threads == Some([1, 1, 1])
                && let [lo, hi, mode, ..] = *constants
                && (1..=3).contains(&mode)
                && hi < 0x20
                && let Some(&at) = written.first()
                && crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK)
            {
                let structure = u64::from(lo) | u64::from(hi) << 32;
                let was = value(at);
                self.say(format!("frame {frame} list {list:x}: asks mode {mode} of {structure:#x} to {at:#x}, there {was:#x}"));
                if mode == 1 {
                    self.asked.push((frame, at, structure, was));
                }
            } else if threads == Some([32, 1, 1])
                && let [from, to] = *written
                && [from, to].iter().all(|&a| a >= 1 << 32 && crate::shadow::in_buffer(a, 1).is_none())
            {
                let known = self.sizes.get(&from).copied();
                self.say(format!("frame {frame} list {list:x}: copies {from:#x} to {to:#x} constants {:x?}, its size was {known:x?}", &constants[..constants.len().min(4)]));
            }
        }
    }
}

/// `VICTORY_MEMORY_DUMP=<folder>`: when a file `go` appears there, the arenas
/// as the card holds them are copied out and written (`arena-<n>.bin`), with
/// `pages.txt` (title page, arena, offset) and the structures the walking
/// programs were given: to look at the structures offline.
#[cfg(feature = "diagnostics")]
mod dump {
    use super::*;

    #[derive(Default)]
    pub(super) struct Dump {
        walked: std::collections::BTreeSet<u64>,
        /// Views the builder was given to write outside buffers: the first
        /// and the last frame, how often.
        pub(super) built: std::collections::BTreeMap<u64, (u64, u64, u64)>,
        /// The frame it is written at, and the copies.
        due: Option<(u64, Vec<(ID3D12Resource, usize)>)>,
        done: bool,
    }

    impl Dump {
        pub(super) fn walked(&mut self, addresses: &[u64]) {
            if !self.done && self.walked.len() < 64 {
                self.walked.extend(addresses);
            }
        }
    }

    fn folder() -> Option<&'static std::path::PathBuf> {
        static FOLDER: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
        FOLDER.get_or_init(|| std::env::var_os("VICTORY_MEMORY_DUMP").map(Into::into)).as_ref()
    }

    fn turn(buffer: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: the same pointer, not counted; the barrier is
                    // used while the buffer lives.
                    pResource: unsafe { std::mem::transmute_copy(buffer) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    }

    impl Memory {
        /// At a list's first use: the copies are recorded into it.
        pub(super) fn dump(&mut self, list: &HostList, _: &[u64]) {
            let Some(folder) = folder() else { return };
            if let Some((due, _)) = &self.dump.due {
                if self.frame < *due {
                    return;
                }
                let copies = self.dump.due.take().map(|d| d.1).unwrap_or_default();
                let mut text = String::new();
                for a in &self.dump.walked {
                    text += &format!("walked {a:#x}\n");
                }
                for (a, (first, last, n)) in &self.dump.built {
                    text += &format!("built {a:#x} {first} {last} {n}\n");
                }
                for (a, p) in &self.packed {
                    text += &format!("packed {a:#x} {} {}\n", p.len, p.frame);
                }
                text += &format!("frame {}\n", self.frame);
                for (page, held) in &self.pages {
                    let arena = self
                        .arenas
                        .iter()
                        .position(|a| a.1 <= held.at && held.at < a.1 + ARENA as usize)
                        .unwrap_or(usize::MAX);
                    let at = held.at - self.arenas[arena].1;
                    text += &format!("{:#x} {arena} {at:#x}\n", page * PAGE);
                }
                let _ = std::fs::write(folder.join("pages.txt"), text);
                for (n, (_, data)) in copies.iter().enumerate() {
                    // SAFETY: a mapping of an arena's bytes; the copies ran
                    // frames ago.
                    let bytes = unsafe { std::slice::from_raw_parts(*data as *const u8, ARENA as usize) };
                    let _ = std::fs::write(folder.join(format!("arena-{n}.bin")), bytes);
                }
                tracing::info!(arenas = copies.len(), "title memory by address: the arenas are written out");
                return;
            }
            if self.dump.done || !folder.join("go").exists() {
                return;
            }
            self.dump.done = true;
            let Some(host) = host() else { return };
            let mut copies = Vec::new();
            for (shadow, _) in &self.arenas {
                let buffer = &shadow.buffer;
                let offset = shadow.card_offset();
                let Some((to, data)) = host.shared_buffer(ARENA) else { break };
                // SAFETY: an open list; live buffers of those sizes. The list
                // has not used the arena yet.
                unsafe {
                    list.list.ResourceBarrier(&[turn(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    list.list.CopyBufferRegion(&to, 0, buffer, offset, ARENA);
                    list.list.ResourceBarrier(&[turn(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                }
                list.keep(&to);
                copies.push((to, data as usize));
            }
            self.dump.due = Some((self.frame + 12, copies));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_takes_what_changed() {
        let mut title = [7u8; PIECE];
        let mut ours = vec![0u8; PIECE];
        assert_eq!(merge(&title, &mut ours, true), PIECE / 4);
        assert_eq!(ours, title);
        assert_eq!(merge(&title, &mut ours, false), 0);
        // A dword of it.
        title[41] = 8;
        assert_eq!(merge(&title, &mut ours, false), 1);
        assert_eq!(ours, title);
    }

    #[test]
    fn a_packed_structure_is_known_by_its_header() {
        let header = |version: u32, nodes: u32| u64::from(version) | u64::from(nodes) << 32;
        assert_eq!(packed_len(header(0x8102_0006, 0x9a1a)), Some(0x9a1b * 64));
        // Unpacked, a top level, another version, no size, too big.
        assert_eq!(packed_len(header(0x8002_0006, 0x9a1a)), None);
        assert_eq!(packed_len(header(0x0000_0006, 5)), None);
        assert_eq!(packed_len(header(0x8102_0007, 5)), None);
        assert_eq!(packed_len(header(0x8102_0006, 0)), None);
        assert_eq!(packed_len(header(0x8102_0006, 1 << 21)), None);
    }

    #[test]
    fn page_va_checks_bounds_and_alignment() {
        let base = 0x1_0000_0000u64;
        assert_eq!(page_va(base, 2 * PAGE, 0), base);
        assert_eq!(page_va(base, 2 * PAGE, PAGE), base + PAGE);
        assert_eq!(page_va(base, PAGE + 64, 128), 0);
        assert_eq!(page_va(base, 2 * PAGE, u64::MAX), 0);
        assert_eq!(page_va(base + 32, 2 * PAGE, 0), 0);
        assert_eq!(page_va(base, 2 * PAGE, 32), 0);
        assert_eq!(page_va(0, PAGE, 0), 0);
    }

    #[test]
    fn next_page_contiguous_bit_updates_neighbors_and_clears() {
        const PAGES: usize = 8;
        let mut table = vec![0u32; PAGES * 2];
        let ptr = table.as_mut_ptr();
        let read = |p: u64| unsafe { read_va_raw(ptr, p) };
        let base = 0x1_0000_0000u64;

        // Forward contiguous insertion: page 1, then page 2 -> page 1 gets bit 0.
        assert_eq!(unsafe { write_va_entry(ptr, PAGES as u64, 1, base) }, None);
        assert_eq!(read(1), base);
        assert_eq!(unsafe { write_va_entry(ptr, PAGES as u64, 2, base + PAGE) }, Some(1));
        assert_eq!(read(1), base | NEXT_PAGE_CONTIGUOUS);
        assert_eq!(read(2), base + PAGE);

        // Reverse contiguous insertion: page 0 before page 1 -> page 0 gets bit 0 immediately.
        assert_eq!(unsafe { write_va_entry(ptr, PAGES as u64, 0, base - PAGE) }, None);
        assert_eq!(read(0), (base - PAGE) | NEXT_PAGE_CONTIGUOUS);
        assert_eq!(read(1), base | NEXT_PAGE_CONTIGUOUS);

        // Non-contiguous page 3: page 2 stays without bit 0.
        assert_eq!(unsafe { write_va_entry(ptr, PAGES as u64, 3, base + 10 * PAGE) }, None);
        assert_eq!(read(2), base + PAGE);
        assert_eq!(read(3), base + 10 * PAGE);

        // Clearing page 2 clears bit 0 on page 1, leaving page 0's bit 0 intact.
        assert_eq!(unsafe { write_va_entry(ptr, PAGES as u64, 2, 0) }, Some(1));
        assert_eq!(read(2), 0);
        assert_eq!(read(1), base);
        assert_eq!(read(0), (base - PAGE) | NEXT_PAGE_CONTIGUOUS);

        // Remapping page 1 to a non-contiguous VA clears bit 0 on page 0.
        assert_eq!(unsafe { write_va_entry(ptr, PAGES as u64, 1, base + 20 * PAGE) }, Some(0));
        assert_eq!(read(0), base - PAGE);
        assert_eq!(read(1), base + 20 * PAGE);

        // Boundary: last page in table (PAGES - 1) handles page + 1 == max_pages cleanly.
        assert_eq!(unsafe { write_va_entry(ptr, PAGES as u64, (PAGES - 1) as u64, base + 30 * PAGE) }, None);
        assert_eq!(read((PAGES - 1) as u64), base + 30 * PAGE);
    }

    #[test]
    fn reserved_arena_pool_maps_chunks_and_copies_roundtrip() {
        use windows::core::Interface;
        let Some(host) = host() else { return };
        let Some(reserved) = host.reserved_uav_buffer(ARENA_POOL_BYTES) else { return };
        // Map chunk 0 (offset 0), chunk 1 (offset 64 MiB), and chunk 20 (offset 1280 MiB)
        // with 64 KiB heaps, then verify both `CopyBufferRegion` and root-UAV scatter writes
        // (`send.rs` style `SetComputeRootUnorderedAccessView(base + card_offset)`).
        let chunk = 64u64 << 10;
        let off0 = 0u64;
        let off1 = ARENA;
        let off20 = 20 * ARENA;
        let heap0 = host.map_buffer_tiles(&reserved, off0, chunk).expect("chunk 0 tiles");
        let heap1 = host.map_buffer_tiles(&reserved, off1, chunk).expect("chunk 1 tiles");
        let heap20 = host.map_buffer_tiles(&reserved, off20, chunk).expect("chunk 20 tiles");
        let (src, src_ptr) = host.shared_buffer(256).expect("upload");
        let (dst, dst_ptr) = host.shared_buffer(256).expect("readback");
        const WRITE_SHADER: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    card.Store(0u, 0xCAFEBABEu);
    card.Store(4u, 0x12345678u);
}
"#;
        let code = crate::host::compile(WRITE_SHADER, windows::core::s!("main"), windows::core::s!("cs_5_1")).expect("compile");
        // SAFETY: fresh 256-byte mappings.
        unsafe {
            std::ptr::write_bytes(src_ptr, 0xA5, 64);
            std::ptr::write_bytes(src_ptr.add(64), 0x5A, 64);
            std::ptr::write_bytes(dst_ptr, 0, 256);
        }
        // SAFETY: live device, queue, and mapped reserved buffer tiles.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).unwrap();
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            list.CopyBufferRegion(&reserved, off0, &src, 0, 64);
            list.CopyBufferRegion(&reserved, off1, &src, 64, 64);
            let make_barrier = |before, after| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(reserved.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            };
            let mut b1 = make_barrier(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            list.ResourceBarrier(&[b1.clone()]);
            std::mem::ManuallyDrop::drop(&mut (*b1.Anonymous.Transition).pResource);
            std::mem::ManuallyDrop::drop(&mut b1.Anonymous.Transition);

            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, reserved.GetGPUVirtualAddress() + off1);
            list.Dispatch(1, 1, 1);
            list.SetComputeRootUnorderedAccessView(0, reserved.GetGPUVirtualAddress() + off20);
            list.Dispatch(1, 1, 1);

            let mut b2 = make_barrier(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list.ResourceBarrier(&[b2.clone()]);
            std::mem::ManuallyDrop::drop(&mut (*b2.Anonymous.Transition).pResource);
            std::mem::ManuallyDrop::drop(&mut b2.Anonymous.Transition);

            list.CopyBufferRegion(&dst, 0, &reserved, off0, 64);
            list.CopyBufferRegion(&dst, 64, &reserved, off1, 64);
            list.CopyBufferRegion(&dst, 128, &reserved, off20, 64);
            list.Close().unwrap();
            let cmd: ID3D12CommandList = list.cast().unwrap();
            host.queue().ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            host.queue().Signal(&fence, 1).unwrap();
            if fence.GetCompletedValue() < 1 {
                fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            }
            let out = std::slice::from_raw_parts(dst_ptr, 192);
            assert!(out[..64].iter().all(|&b| b == 0xA5), "chunk 0 copy mismatch");
            assert_eq!(u32::from_le_bytes(out[64..68].try_into().unwrap()), 0xCAFEBABE, "chunk 1 root UAV scatter word 0");
            assert_eq!(u32::from_le_bytes(out[68..72].try_into().unwrap()), 0x12345678, "chunk 1 root UAV scatter word 1");
            assert!(out[72..128].iter().all(|&b| b == 0x5A), "chunk 1 copy tail mismatch");
            assert_eq!(u32::from_le_bytes(out[128..132].try_into().unwrap()), 0xCAFEBABE, "chunk 20 root UAV scatter word 0");
            assert_eq!(u32::from_le_bytes(out[132..136].try_into().unwrap()), 0x12345678, "chunk 20 root UAV scatter word 1");
        }
        drop((heap0, heap1, heap20, reserved));
    }
}

#[cfg(test)]
mod headroom_tests {
    use super::{MOST, PAGES_PER_MIB, SPARE, fault_pages_for, most_pages_for, spare_pages_for};

    #[test]
    fn small_cards_hold_fewer_pages() {
        // 8 GiB card: 1,024 MiB of pages held, 256 spare, 256 MiB from faults.
        assert_eq!(most_pages_for(8192, None), 1024 * PAGES_PER_MIB);
        assert_eq!(spare_pages_for(8192), 256);
        assert_eq!(fault_pages_for(8192, None), 256 * PAGES_PER_MIB);
        // A big card: the limits as they were, but for the fault budget, which
        // the fork sets at 512 MiB above 9 GiB.
        assert_eq!(most_pages_for(16384, None), MOST);
        assert_eq!(spare_pages_for(16384), SPARE);
        assert_eq!(fault_pages_for(16384, None), 512 * PAGES_PER_MIB);
        // The tier edges: 6 GiB and 9 GiB are in the small tier.
        assert_eq!(most_pages_for(6144, None), 512 * PAGES_PER_MIB);
        assert_eq!(most_pages_for(6145, None), 1024 * PAGES_PER_MIB);
        assert_eq!(most_pages_for(9216, None), 1024 * PAGES_PER_MIB);
        assert_eq!(fault_pages_for(6144, None), 128 * PAGES_PER_MIB);
        assert_eq!(fault_pages_for(6145, None), 256 * PAGES_PER_MIB);
        assert_eq!(spare_pages_for(9216), 256);
        assert_eq!(spare_pages_for(9217), SPARE);
        // Nothing known: the old limits.
        assert_eq!(most_pages_for(0, None), MOST);
        assert_eq!(spare_pages_for(0), SPARE);
        assert_eq!(fault_pages_for(0, None), 512 * PAGES_PER_MIB);
    }

    #[test]
    fn the_switches_clamp_and_cap() {
        assert_eq!(most_pages_for(8192, Some(100)), 256 * PAGES_PER_MIB);
        assert_eq!(most_pages_for(16384, Some(2048)), 2048 * PAGES_PER_MIB);
        assert_eq!(fault_pages_for(8192, Some(usize::MAX)), MOST);
        assert_eq!(fault_pages_for(8192, Some(64)), 64);
    }
}
